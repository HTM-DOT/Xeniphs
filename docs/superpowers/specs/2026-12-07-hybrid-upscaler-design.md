# Xeniphs — Hybrid Upscaler Redesign (Phase 1b v2 — Autonomous Execution Spec)

**Date:** 2026-12-07  
**Status:** Approved for autonomous end-to-end execution  
**Supersedes:** Phase 1 "Auto (FSRCNNX 2x -> downscale)" and "ArtCNN Ultra" defaults in `2026-12-06-xeniphs-design.md` §5 (once all acceptance gates pass)

## Autonomous Execution Contract (Read First)

This document is a complete, self-contained specification designed so an engineering agent can execute from **Milestone M0 through M6 without human intervention**.

- **Do not pause for design approval.** Every architectural trade-off has an explicit, measurable decision rule below.
- **Measure before branching.** Hardware timing on the target Iris Xe GPU decides the Stage 2 path automatically.
- **Hard constraints are non-negotiable:**
  - Total GPU time `<= 8.0 ms` per frame at `1280x720 -> 1920x1080` on Intel Iris Xe (96 EU, SM 6.2).
  - Zero missed vblanks over a 60-second steady run (`60 Hz` locked).
  - Zero visible ghosting trails on moving test patterns.
  - All compute passes use `float16_t` with explicit range/NaN/Inf safety per `CLAUDE.md`.
  - Every new `.hlsl` file lives in `shaders/` and is manually registered in `XENIPHS_SHADERS` in `CMakeLists.txt`.
  - Generated shaders (`shaders/fsrcnnx/*`, `shaders/artcnn/*`) are modified **only** via `tools/transpile_*.py`, never by hand.
  - Legacy modes (`ArtCNN Ultra`, `Direct1x`, `Bypass`, and `FSRCNNX (legacy)`) remain intact and selectable for side-by-side comparison.
- **Stop only if** the toolchain fails to compile, the target GPU is unavailable for `--smoke-test`, or a hard correctness test fails after two targeted fix attempts. Otherwise, run to completion and emit the Final Verification Report (Section 8).

## 1. Intent and Quality Targets

Lossless Scaling (LS1) is the visual and performance baseline. Xeniphs Phase 1b v2 must beat LS1 on all five axes while holding a locked `60 Hz` on Intel Iris Xe:

1. **Zero pixelated look** at arbitrary non-integer scales (`540p`, `720p`, `900p`, `4:3` pillarbox -> `1080p`).
2. **Superior anti-aliasing** on aliased game edges rendered without in-game AA.
3. **Locked 60 Hz frame pacing** (`<= 8.0 ms` total GPU time at `720p -> 1080p`, leaving `< 6 ms` headroom for Phase 2 frame generation inside a `< 14 ms` combined budget).
4. **Crisp, unblurred HUD and text** without ringing or "oil painting" artifacts.
5. **Low shimmer in both static scenes and camera pans**, with zero ghosting trails.

## 2. Root-Cause Diagnosis (Why v1 Needed Structural Fixes)

In addition to the five original Phase 1 bottlenecks (fixed-width 4x4 Catmull-Rom 1.33x minification aliasing, 1.78x wasted pixels in 2x->downscale, video-SR models faithfully reconstructing 720p jaggies, lack of temporal stability, and serial `ExecuteAndWait()` + `Present(1)` pacing), three deeper architectural traps are fixed in this v2 spec:

1. **Iris Xe memory-bandwidth wall:** Iris Xe 96 EU has a small shared L3 (~3.8 MB) and relies on shared system RAM. A single `1280x720` `RGBA16F` texture is ~7.4 MB; running 7 sequential CNN passes (`p0–p6`) thrashes DRAM on every layer and blows the `8.0 ms` budget. Any neural or detail-enhancement stage at 720p must minimize DRAM round-trips via `groupshared` (TGSM) tiling or stay within a strict measured cap.
2. **Magnification vs. minification mismatch & inverted AA order:** Feeding a 2x CNN grid (`2560x1440`) into an EASU-style magnification upscaler to output `1920x1080` is still a `1.33x` minification (reintroducing aliasing). Worse, running a video-SR CNN *before* AA bakes 720p jaggies into crisp 1440p staircases that edge-directed filters preserve instead of smoothing. **AA must run at source resolution BEFORE detail enhancement and upscaling**, protected by a HUD/text mask.
3. **No-MV temporal EMA causes shimmer pumping:** A blind pixel-difference EMA turns off the instant the camera moves, causing jarring pop-in of shimmer during pans. Adding a cheap 1/4-resolution coarse optical flow pass (`~0.8 ms`) stabilizes camera pans **and** produces reusable motion vectors for Phase 2 frame generation.

## 3. Revised Pipeline Architecture (5 Stages, <= 8.0 ms Budget)

All passes operate at source resolution, 1/4 source resolution, or output resolution. No intermediate texture is larger than the output (`1920x1080`) unless the measured Stage 2 fallback path explicitly enables the 2x neural tier for low-res inputs (`<= 540p`).

```text
WGC Capture (src RGB, e.g. 1280x720)
  │
  ├─[Stage 1: Pre-AA + Text/HUD Mask] @ src res (~0.5 ms)
  │     Luma morphological AA (SMAA-1x-style edge detection + directional blend)
  │     High-contrast thin-stroke mask protects 1-2 px text/HUD from AA blur
  │     Outputs: aa_rgb (src res), text_mask (R8/R16F, src res)
  │
  ├─[Stage 2: Detail Enhancement] @ src res (~1.5 - 2.5 ms, budget-gated)
  │     Primary path (1x fused): groupshared (TGSM) residual luma detail enhancer
  │     Outputs: detail_luma (1x src res) — zero 2x intermediate
  │     (Optional low-res tier <= 540p: pretrained 2x CNN -> scaled-support EWA downscale)
  │
  ├─[Stage 3: Direct-to-Target Upscale + Adaptive Sharpen] src -> active_rect (~1.5 ms)
  │     EASU-family anisotropic edge-directed magnification on luma
  │     Smooth Catmull-Rom / bilinear-filtered chroma
  │     Local min/max anti-ringing clamp -> RCAS adaptive sharpen (modulated by text_mask)
  │     Outputs: upscaled_rgb (output res, RGBA16F)
  │
  ├─[Stage 4: Coarse Optical Flow + Temporal Stabilizer] @ 1/4 src + output res (~1.2 ms)
  │     4a. Downsample luma to 1/4 res (e.g. 320x180) + fast SAD block-matching / LK flow
  │         Outputs: coarse_mv (R16G16_FLOAT, 1/4 res — reusable for Phase 2 FG)
  │     4b. Reproject output-res history using coarse_mv
  │         YCoCg 3x3 neighborhood variance/min-max clamp (zero-ghosting guarantee)
  │         Adaptive EMA blend (bypassed on disocclusions/high residual; reset on scene cut)
  │         Outputs: stabilized_rgb (output res, RGBA16F) -> becomes next history
  │
  └─[Stage 0: Paced Presentation] @ 60 Hz (~0.3 ms)
        Waitable swap chain (max latency 1), decoupled from WGC arrival
        If no new WGC frame arrived: re-present cached output ONLY (NEVER re-run Stage 4)
```

### Target GPU Budget Breakdown (`1280x720 -> 1920x1080`, Iris Xe 96 EU)

| Stage | Resolution | Target Budget | Hard Cap |
| :--- | :--- | :--- | :--- |
| Stage 0 (WGC copy + paced present) | Output | `0.3 ms` | `0.5 ms` |
| Stage 1 (Pre-AA + HUD/text mask) | Source (`720p`) | `0.5 ms` | `0.8 ms` |
| Stage 2 (1x fused luma detail pass) | Source (`720p`) | `2.0 ms` | `3.0 ms` |
| Stage 3 (Direct EASU + RCAS) | Output (`1080p`) | `1.5 ms` | `2.0 ms` |
| Stage 4a + 4b (1/4-res MV + temporal) | `1/4 src` + Output | `1.2 ms` | `1.7 ms` |
| **Total Pipeline** | **720p -> 1080p** | **`5.5 ms`** | **`8.0 ms`** |

## 4. Detailed Stage Specifications

### Stage 0: Frame Pacing & Telemetry
- Create the DXGI swap chain with `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` and call `SetMaximumFrameLatency(1)`.
- Replace the serial `ExecuteAndWait()` + blocking `Present(1)` loop in `src/main.cpp` with a paced loop:
  1. Wait on the swap chain's frame-latency waitable handle (`WaitForSingleObjectEx`).
  2. Poll WGC for the latest arrived frame (non-blocking; if multiple frames arrived, consume only the newest and discard stale queued frames to keep input latency `<= 1` frame).
  3. **If a new WGC frame arrived:** dispatch Stages 1 -> 2 -> 3 -> 4 and `Present(1, 0)`.
  4. **If no new WGC frame arrived:** **do NOT re-run Stage 4** (re-running EMA on an identical frame skews temporal weights and wastes GPU). Simply re-present the last completed output buffer (or blit the cached final texture to the back buffer) and `Present(1, 0)`.
- Extend GPU timestamp queries to support per-stage timings (at least 8 slots: `Copy`, `PreAA`, `Detail`, `UpscaleRCAS`, `OpticalFlow`, `Temporal`, `Present`, `Total`).
- Add `missed_vblanks_per_sec` telemetry to the GUI alongside total GPU ms and per-stage breakdown.

### Stage 1: Source-Resolution Pre-AA + Text/HUD Protection Mask
- New shader(s) in `shaders/` (e.g. `shaders/pre_aa_mask.hlsl`), registered in `CMakeLists.txt`.
- **Text/HUD Protection Mask (`text_mask` in `[0.0, 1.0]`):**
  - Compute local `3x3` luma min/max (`contrast = luma_max - luma_min`) and high-frequency sign changes (number of sharp transitions across the `3x3` cross and diagonals).
  - Pixels exhibiting very high local contrast (`contrast > 0.35`) combined with thin `1–2 px` stroke patterns (bimodal local distribution where center pixel is an extreme outlier relative to at least 4 neighbors, or sharp alternating horizontal/vertical transitions typical of glyph stems and UI borders) receive high `text_mask` (`-> 1.0`).
- **Morphological Luma Anti-Aliasing:**
  - Detect local luma discontinuities (horizontal/vertical edge threshold tuned by profile: `0.08` Realistic, `0.06` Stylized).
  - Trace short edge spans (up to `6–8` taps along the edge direction in `groupshared` tile memory to stay L1/TGSM-resident) to estimate sub-pixel edge crossing and blend perpendicular to the edge.
  - Attenuate AA blend factor by `(1.0 - text_mask)` so HUD text and crisp UI lines are never smeared.

### Stage 2: Bandwidth-Safe Detail Enhancement (Measured Decision Tree)
- **Step M0 Benchmark First:** Measure existing `FSRCNNX p0–p6` (without `artcnn_merge` and `downscale_cas`) at `720p` and `540p` on Iris Xe using GPU timestamps. Record the exact numbers in the final report.
- **Autonomous Selection Rule (No Human Input Required):**
  - **Path 2A (Preferred — 1x Fused `groupshared` Detail Enhancer):** Implement `shaders/detail_luma_1x.hlsl` operating at `1x` source resolution using `16x16` thread groups with a 2-pixel halo (`20x20` `groupshared` `float16_t` luma tile).
    - If lightweight `1x` pretrained residual weights (e.g., Anime4K-Restore-S or 2-layer residual kernel) are already present in the repo, transpile/embed them into the fused TGSM pass.
    - If no `1x` pretrained weights exist in the repo, implement a **fused 2-stage TGSM multi-scale structure-aware luma restorer** (unsharp micro-contrast + directional edge-steepening clamped against overshoot and suppressed where `text_mask > 0.5` is already crisp, while boosting faint glyph contrast cleanly).
    - Budget gate: must run in `<= 2.5 ms` at `720p`.
  - **Path 2B (Conditional 2x Neural Tier for Low-Res Inputs):** If `FSRCNNX p0–p6` fits inside the remaining budget at `540p` (i.e. `Stage0 + Stage1 + FSRCNNX_p0_p6 + ScaledDownscale + Stage4 <= 8.0 ms`), enable `FSRCNNX p0–p6` automatically for inputs `<= 540p` (or whatever resolution threshold satisfies `<= 8.0 ms` from the M0 measurement).
  - **Critical Rule for Path 2B:** Whenever Stage 2 outputs a `2x` luma grid (`2W x 2H`), Stage 3 **MUST** use a **scaled-support EWA Lanczos / Catmull-Rom downscaler** (support widened by `src_2x / dst_rect`, e.g. `1.33x` for `1440p -> 1080p`) whenever `2W > dst_w`, and **NEVER** run magnification-only EASU on a downscale ratio.

### Stage 3: Direct-to-Target Edge-Directed Upscale + RCAS
- New shader `shaders/upscale_easu_rcas.hlsl` (or split into `upscale_easu.hlsl` + `sharpen_rcas.hlsl` while tuning, then fused only if bandwidth profiling shows a gain `>= 0.3 ms`).
- **License compliance:** Derive directly from published EASU/RCAS mathematical formulations. If any code is adapted from AMD FidelityFX FSR1 (MIT), include the MIT license header in the shader and add `third_party/FSR1_LICENSE.txt`.
- **Direct-to-target mapping:** Map each output pixel inside `active_rect` directly to source UV coordinates. Handles any non-integer scale (`540p`, `720p`, `900p`, `4:3` pillarbox -> `1080p`) with zero oversized intermediate textures.
- **Luma reconstruction:** 12-tap anisotropic edge-directed Lanczos-like kernel (EASU-family) reading Stage 2's enhanced `1x` luma (or source luma if Stage 2 is bypassed), with local 4-tap min/max anti-ringing clamp.
- **Chroma reconstruction:** Smooth bilinear/Catmull-Rom chroma from Stage 1's `aa_rgb` (prevents color fringing on sharp edges).
- **Adaptive Sharpen (RCAS-family):** Applied at output resolution driven by the user `sharpness` setting. Multiply local sharpen limit by `(1.0 + 0.15 * text_mask)` with strict local min/max clamping so text gains crisp edge definition without halos or ringing.

### Stage 4: Coarse Optical Flow + Motion-Compensated Temporal Stabilizer
- **Stage 4a — 1/4-Res Luma Pyramid & Motion Estimation (`shaders/optical_flow_coarse.hlsl`):**
  - Downsample Stage 1/2 luma `4x` via `4x4` box filter (`1280x720 -> 320x180`, `R16F`), keeping previous frame's `1/4`-res luma.
  - Estimate per-block motion vectors (`R16G16_FLOAT` in output-UV or source-pixel units) using a fast `5x5` or diamond-search SAD block matcher (`radius = 4` blocks at 1/4 res = `±16` source pixels per frame) + sub-pixel parabolic refinement + `3x3` median filter to eliminate outlier vectors.
  - Expose this `coarse_mv` texture cleanly in the pipeline struct so Phase 2 Frame Generation can consume it directly later.
- **Stage 4b — Temporal Stabilizer (`shaders/temporal_stabilize.hlsl`):**
  - Output-resolution history buffer (`RGBA16F`).
  - Bilinearly sample `coarse_mv` at output UV and fetch reprojected history (`history_uv = uv - mv`).
  - **Anti-ghosting (non-negotiable):**
    1. Convert current `3x3` neighborhood and reprojected history to **YCoCg** space.
    2. Compute local `3x3` mean `mu` and standard deviation `sigma`, plus strict `min`/`max` bounds.
    3. Clamp reprojected history to `clamp(hist, max(min_3x3, mu - gamma * sigma), min(max_3x3, mu + gamma * sigma))` (default `gamma = 1.0` Realistic, `1.25` Stylized; tighter `gamma = 0.75` where `text_mask > 0.5`).
  - **Confidence & Motion Gating:**
    - Measure residual `diff = abs(curr_luma - clamped_hist_luma)` and out-of-bounds UV check.
    - Blend weight `alpha` (history contribution): `0.0` (100% current frame) if `history_uv` is out of bounds, residual exceeds disocclusion threshold, or global scene-cut flag is triggered.
    - Otherwise smoothly ramp history weight (`0.0` to `0.65` static, `0.0` to `0.35` in coherent camera pan) so transitions between static and panning never "pop".
  - **Hard Reset:** Reset history (`alpha = 0.0`) on scene cut (mean absolute luma delta across 1/4-res frame `> 0.18`), resolution change, or mode switch.

### Modes, Profiles, and Backward Compatibility
- **Auto mode:** Routes to the new Phase 1b v2 pipeline (Stages 0 + 1 + 2 + 3 + 4). Resolution-based tiering selects Path 2A (`1x` fused detail) for `> 540p` and optionally Path 2B (`2x` neural + scaled-support downscale) for `<= 540p` only if M0 benchmarks confirm total time `<= 8.0 ms`.
- **Legacy modes preserved:** `FSRCNNX (legacy)`, `ArtCNN Ultra`, `Direct1x`, and `Bypass` remain selectable in the GUI/CLI.
- **Profiles (`3D Realistic` / `Stylized`):** Drive Stage 1 edge threshold, Stage 2 detail gain, Stage 3 RCAS sharpness curve, and Stage 4 `gamma`/blend limits via a single constant buffer struct.

## 5. Step-by-Step Autonomous Execution Plan

Execute milestones strictly in order. Do not advance to the next milestone until the current milestone's verification command passes.

| Milestone | Scope | Concrete Deliverables | Automated Gate |
| :--- | :--- | :--- | :--- |
| **M0** | Baseline & Timing | Extend GPU timestamp ring to 8 slots; benchmark `FSRCNNX p0–p6` alone at `720p` and `540p` on Iris Xe; record baseline ms. | `--smoke-test` logs valid per-stage timestamps with zero D3D12/D3D11 validation errors. |
| **M1** | Stage 0 (Frame Pacing) | Implement waitable swap chain (`max latency 1`), non-blocking newest-frame WGC polling, cached re-present on duplicate frames, and `missed_vblanks_per_sec` GUI readout. | 60-second steady-scene run reports `0` missed vblanks/sec and no CPU `ExecuteAndWait()` stall. |
| **M2** | Stage 1 + Stage 3 (Pre-AA + Direct Upscale + RCAS) | Implement `shaders/pre_aa_mask.hlsl` and `shaders/upscale_easu_rcas.hlsl`, wire into `CMakeLists.txt` and `Auto` mode; support `540p`, `720p`, `900p`, and `4:3` pillarbox. | Unit tests pass (exact output dims, zero NaN/Inf in FP16); GPU time `Stage0+1+3 <= 3.5 ms` at `720p->1080p`. |
| **M3** | Stage 2 (1x Fused Detail) | Implement `shaders/detail_luma_1x.hlsl` (TGSM-tiled `1x` luma detail) and conditional Path 2B scaled-support downscaler if M0 qualified `<= 540p`. | Unit tests pass (zero NaN/Inf, detail energy increases on blurry step-edge test without ringing); total `Stage0+1+2+3 <= 6.3 ms`. |
| **M4** | Stage 4 (Optical Flow + Temporal) | Implement `shaders/optical_flow_coarse.hlsl` (`1/4` res) and `shaders/temporal_stabilize.hlsl` (YCoCg variance clamp + scene-cut reset). | Automated temporal tests pass (static convergence, moving-bar zero-trail, scene-cut instant reset); total `<= 8.0 ms`. |
| **M5** | Profile Tuning & Regression Suite | Wire `3D Realistic` and `Stylized` tuning presets; verify all legacy modes still work; run full `tests/test_upscale_pipeline.cpp` and `--smoke-test`. | 100% unit tests green; total Iris Xe GPU time `<= 8.0 ms` at `720p->1080p`; `0` missed vblanks. |
| **M6** | Final Cleanup & Report | Check FP16 precision/range per `CLAUDE.md`, check MIT license notice if applicable, verify clean `git status` and build. | Emit Final Verification Report (Section 8). |

## 6. Automated Verification Suite (`tests/test_upscale_pipeline.cpp`)

The agent must implement and pass all of the following automated tests before declaring completion:

1. **FP16 Numerical Safety:** Feed synthetic frames containing `0.0`, `1.0`, extreme contrast black/white checkerboards, and single-pixel impulses through every new shader pass. Assert zero `NaN`, zero `Inf`, and output clamped to `[0.0, 1.0]`.
2. **Arbitrary Scale & Aspect Ratio Matrix:** Run the full `Auto` pipeline on `960x540`, `1280x720`, `1600x900`, and `1024x768` (`4:3` pillarbox) targeting `1920x1080`. Assert exact active-rect dimensions and clean black pillarbox borders (zero border bleed).
3. **Text/HUD Preservation Test:** Render a synthetic `720p` high-contrast `1 px` stroke glyph pattern (e.g., white `E`/`H`/`#` on dark gray). Assert that `text_mask` activates (`> 0.5`) on glyph edges and that output stroke contrast after Stages 1–3 is `>= 90%` of source contrast without halo overshoot.
4. **Temporal Static Convergence Test:** Feed a static noisy sub-pixel edge pattern for `N = 30` frames. Assert frame-to-frame RMS delta decreases monotonically and stabilizes below `< 0.002` by frame 20.
5. **Temporal Zero-Ghosting (Moving Bar) Test:** Feed a high-contrast vertical bar moving `8 px/frame` horizontally for `20` frames. Assert that pixels more than `1` frame behind the trailing edge match the clean background within `< 0.005` (zero ghosting trail).
6. **Scene-Cut Reset Test:** Feed `10` frames of scene A, then abruptly switch to scene B. Assert that on the first frame of scene B, output matches unblended Stage 3 output of scene B within `< 0.002` (instant history reset).
7. **Duplicate-Frame Invariance Test (Stage 0):** Simulate `5` consecutive vblanks with no new WGC frame. Assert Stage 4 dispatch count is `0` during those vblanks and output buffer checksum is bit-identical.

## 7. Failure & Fallback Guardrails

If any stage exceeds its hard cap on the Iris Xe during `--smoke-test`, apply these automatic optimizations in order without stopping to ask:

1. **If Stage 2 exceeds `3.0 ms`:** Reduce the TGSM kernel radius from `5x5` to `3x3` or halve hidden channels (if neural) / collapse to a single-pass `16x16` TGSM luma detail pass.
2. **If Stage 3 exceeds `2.0 ms`:** Replace 12-tap EASU with an 8-tap directional Lanczos approximation while keeping the `4`-tap anti-ringing clamp and RCAS.
3. **If Stage 4a exceeds `0.9 ms`:** Reduce optical flow search radius from `4` to `3` blocks or drop from `1/4` res to `1/6` res (`214x120`) with `3x3` median smoothing.
4. **If total pipeline still exceeds `8.0 ms`:** Fuse Stage 1 (`Pre-AA`) and Stage 2 (`1x Detail`) into a single TGSM pass to eliminate one full `720p` DRAM round-trip (~`0.6–0.9 ms` savings on Iris Xe).

## 8. Final Verification Report (Required Agent Output)

When Milestone M6 finishes, output a concise summary containing:

1. **Benchmark Table (Iris Xe, `720p -> 1080p` and `540p -> 1080p`):**
   - M0 baseline (`FSRCNNX p0–p6` alone) vs. final Phase 1b v2 per-stage GPU ms and total ms.
   - 60-second steady-run `missed_vblanks_per_sec`.
2. **Stage 2 Path Selected:** Which path (`2A` 1x fused, and whether `2B` low-res tier was enabled + its resolution threshold).
3. **Automated Test Results:** Pass/fail status for all 7 test cases in Section 6.
4. **Files Added / Modified:** Complete list of new `.hlsl` shaders, `CMakeLists.txt` updates, C++ changes, and test additions.
5. **Owner Visual Check Guide:** Exact CLI/GUI steps to capture side-by-side screenshots and short clips against LS1 (static scene, panning scene, HUD text close-up).
