# Hybrid Upscaler v2: Final Verification Report (M6)

Spec: `docs/superpowers/specs/2026-12-07-hybrid-upscaler-design.md`. Plan: `docs/superpowers/plans/2026-12-07-hybrid-upscaler-v2.md`. Branch: `feat/hybrid-upscaler-v2`. Hardware: Intel Iris Xe (96 EU), 1920x1080 overlay.

## 1. Benchmark (GPU ms, Iris Xe, `--smoke-test`, avg of frames 5–14)

| Stage | Hard cap | 720p → 1080p | 540p → 1080p |
|---|---|---|---|
| Stage 0: back-buffer copy | 0.5 | 0.38 | 0.36 |
| Stage 1: pre-AA + text mask | 0.8 | 0.23 | 0.12 |
| Stage 2A: 1x luma detail | 3.0 | 0.18 | 0.10 |
| Stage 3: EASU + RCAS | 2.0 | 0.97 | 0.84 |
| Stage 4a: flow (downsample, SAD search, median, scene cut) | 1.7 (4a+4b) | 0.44 | 0.26 |
| Stage 4b: temporal stabilizer | (shared with 4a) | 1.16 | 1.03 |
| **Total (Begin → end of Execute)** | **8.0** | **2.99** | **2.36** |

M0 baseline, measured in the same session (`UpscalePipeline_M0_FsrcnnxCoreTiming_720pAnd540p`):

| Input | FSRCNNX p0–p6 alone | Legacy FSRCNNX path total |
|---|---|---|
| 1280x720 | 6.73 ms (6.82 at M0) | 7.86 ms (8.05 at M0) |
| 960x540 | 3.31 ms (3.40 at M0) | 4.21 ms (4.31 at M0) |

At 720p, the whole v2 pipeline costs 2.99 ms. FSRCNNX p0–p6 alone costs 6.73 ms.

In the unit test (`UpscalePipeline_720pTo1080p_AutoHybrid_RunsUnder8msOnIrisXe`, checker input, no back-buffer copy), the 720p Auto path measures 3.8–4.0 ms. The smoke source is a static, uninitialized texture, so the temporal pass takes its single-fetch path. Real motion adds up to three bilinear history taps per pixel.

**Pacing (60 s, `--pacing-test`, hybrid path, 30 FPS synthetic source):** 0 missed vblanks over 60 s. That was 1861 pipeline runs and 1860 duplicate re-presents. The worst single-frame GPU total was 8.43 ms, a one-off peak that includes the cold first frame.

## 2. Stage 2 path

- **Path 2A (1x fused detail restorer, `detail_luma_1x.hlsl`)** is selected for all Auto sources up to and including 900p.
- **Path 2B (FSRCNNX 2x grid feeding EASU)** is implemented and tested (`Hybrid_2xLowRes_540p_RunsWhenEnabled`). It is **disabled**: `kHybrid2xMaxSrcHeight = 0`. At 540p the FSRCNNX grid costs 3.3–5.0 ms, which is over the 3.0 ms Stage 2 cap. To enable it, set `kHybrid2xMaxSrcHeight = 540` in `src/core/config.h`. The grid currently reads the raw source, not the pre-AA output; this is marked as a shortcut in the code.
- 1080p sources stay in Bypass.

## 3. Automated tests (`ctest`: 50/50 passed)

| Spec §6 test | Test | Result |
|---|---|---|
| 1. FP16 numerical safety | `Hybrid_Fp16Safety_ExtremeInputs`, `Hybrid_Detail_Fp16Safety`, `Hybrid_Flow_Fp16Safety` | PASS |
| 2. Scale & aspect matrix (540p/720p/900p/4:3) | `Hybrid_ScaleMatrix_ExactRectAndCleanBorders`, `Hybrid_OddAndTinySources_NoOutOfBounds` | PASS (borders exactly black) |
| 3. Text/HUD preservation | `Hybrid_TextMask_And_StrokeContrastPreserved` | PASS: mask > 0.5 on every stroke; worst stroke contrast 94% (gate 90%); no halo |
| 4. Static convergence | `Hybrid_Temporal_StaticConvergence` | PASS: float-history rms 0.0016 at frames 20–29 (gate 0.002); 8-bit output rms ≈ 0.00195 |
| 5. Moving bar zero-ghosting | `Hybrid_Temporal_MovingBar_NoGhosting` | PASS: worst trail value 0/255 |
| 6. Scene-cut instant reset | `Hybrid_Temporal_SceneCut_InstantReset` | PASS: 0/255 difference from a fresh pipeline |
| 7. Duplicate-frame invariance | `Hybrid_DuplicateFrames_ZeroTemporalDispatches_BitIdenticalOutput`, `FramePacer_DuplicateVblanks_NeverRunPipeline` | PASS |

| Review Focus | Test | Result |
|---|---|---|
| Resize mid-session | `Hybrid_ResizeMidSession_ReallocatesAndResets` | PASS: 0/255 difference from a fresh pipeline at both sizes |
| Mode switch resets history | `Hybrid_ModeSwitch_ResetsHistory` | PASS: 0/255. A mutation check (reset removed) fails at 10/255 |
| Motion beyond search radius (40 px/frame) | `Hybrid_FastMotionBeyondSearchRadius_NoGhosting` | PASS: 0/255 trail |
| Odd/tiny sources | `Hybrid_OddAndTinySources_NoOutOfBounds` | PASS |
| 1080p stays Bypass | `UpscalePlan_1080pSource_Auto_StillBypass` | PASS |
| Legacy modes | `Legacy_AllModesStillRun`, `UpscalePipeline_FsrcnnxAndArtCnn_ReconstructCleanDiagonalEdge` | PASS |

Other checks:
- **Detail stage:** the max one-pixel step across a blurred edge rises from 0.30 to 0.50, with no overshoot (output range [0.200, 0.800]).
- **Build:** warning-free (`/W4`).
- **Smoke test:** exit 0, every stage within its cap.

### Deviations from the plan's test wording

These are all recorded as ledger rulings.

- **Static convergence uses ±1/255 noise and gates on the float History.** The plan used ±2/255 noise and gated on the RGBA8 output.
  - At the spec's α cap of 0.65, an EMA keeps 27% of the frame-to-frame noise. For ±2/255 noise (8-bit rms 0.0080), the theoretical floor is about 0.0022, above the 0.002 gate.
  - One 8-bit LSB (0.0039) is already larger than the gate.
- **The detail test measures the maximum edge step, not summed |dL/dx|.** Summed gradient over a monotone ramp is its total variation, which doesn't change under any min/max-clamped sharpening (measured 312 → 312).
- **The mode-switch test uses two near-identical frames for scenes A and B.** With different scenes, the scene-cut detector would reset history on its own and the test could not fail.

## 4. Files added / modified (branch vs `main`)

- **New shaders (`shaders/`, all listed in `XENIPHS_SHADERS`):**
  - `hybrid_common.hlsli` (shared header, added to DEPENDS)
  - `pre_aa_mask.hlsl`
  - `detail_luma_1x.hlsl`
  - `upscale_easu.hlsl`
  - `sharpen_rcas.hlsl`
  - `flow_downsample.hlsl`
  - `optical_flow_coarse.hlsl`
  - `flow_median.hlsl`
  - `scene_cut_reduce.hlsl`
  - `temporal_stabilize.hlsl`
- **New C++:**
  - `src/pipeline/hybrid_stages.{h,cpp}`: Stages 1–4, owned by `UpscalePipeline`.
  - `src/pipeline/d3d12_util.h`: shared D3D12 helpers.
  - `src/app/frame_pacer.h`
- **Modified C++:**
  - `src/core/config.{h,cpp}`: `Hybrid`/`Hybrid2xLowRes` plans, `HybridTuning`, `TuningFor`, `kHybrid2xMaxSrcHeight`, `IsHybridPlan`.
  - `src/pipeline/upscale_pipeline.{h,cpp}`: 8 timestamp slots, `EndFrame`, hybrid delegation, `RecordFsrcnnxCore`, history reset on plan change.
  - `src/gpu/d3d12_context.{h,cpp}`: non-blocking `Execute` and fence tracking.
  - `src/overlay/overlay_window.{h,cpp}`: waitable swap chain and missed-vblank statistics.
  - `src/app/main_window.{h,cpp}`: mode list, per-stage metrics, vblanks perdidos/s.
  - `src/main.cpp`: paced loop, `--pacing-test`, gated two-size `--smoke-test` writing `smoke-test.log`.
- **Tests:**
  - New: `tests/gpu_test_util.h`, `tests/test_hybrid_stages.cpp`, `tests/test_frame_pacer.cpp`.
  - Updated: `tests/test_config.cpp`, `tests/test_upscale_pipeline.cpp`, `tests/test_gpu_d3d12.cpp`, `tests/test_overlay.cpp`, `tests/test_main_window.cpp`.
- **Build:** `CMakeLists.txt`: new shaders, `hybrid_stages.cpp`, new test sources.
- **Generated or vendored files** (`shaders/fsrcnnx/*`, `shaders/artcnn/*`, `assets/weights/*`, `third_party/models/*`): untouched.

**FP16 audit:**
- Every new shader states its value ranges in a header comment.
- FP16 divisions are guarded or bounded by construction: RCAS `max(...,0.001h)`; pre-AA `span ≥ 2`; EASU `lob ≥ 0.21` and `wsum > 0.03`.
- The only `sqrt` (temporal σ) runs in FP32 on `max(var, 0)`.
- SAD sums and variance run in FP32, for precision rather than range.

**License:** no FSR1 code was copied. `upscale_easu.hlsl` and `sharpen_rcas.hlsl` state they derive from the published EASU/RCAS math, so no FSR1 MIT notice is needed. The ArtCNN/FSRCNNX MIT notices remain in `third_party/models/`.

## 5. Owner visual-check guide (vs Lossless Scaling LS1)

1. Build Release, then run `.\build\Release\xeniphs.exe`.
2. Run the game windowed or borderless at 1280x720 (or 960x540 for the low-res case), on a 1920x1080 monitor.
3. In the Xeniphs window:
   - Pick **Modo → "Auto — Híbrido (AA + EASU + Temporal)"**, profile **3D Realista** (or **Estilizado** for cel-shaded games), and the default sharpness.
   - Press **Escalar (5s)** (or `Ctrl+Alt+S`) and focus the game before the countdown ends.
   - The metrics line should show the per-stage ms and `vblanks perdidos/s: 0`.
4. Capture three scenes. The overlay is excluded from Windows capture, so the Snipping Tool won't see it; use a phone camera, or OBS display capture of the monitor:
   - **Static scene:** stand still for 3 s in a scene with foliage or fences. Look for shimmer on thin geometry and jaggies on long edges.
   - **Pan:** rotate the camera slowly for 5 s. Look for trails behind moving edges (there should be none) and crawling stair-steps.
   - **HUD text close-up:** a menu or HUD with small text. Check stroke crispness and halos.
5. Repeat step 4 with **Modo → "FSRCNNX (legado)"** (the old pixelated look), then with LS1 (LS1 scaling, same game resolution).
6. Compare the three sets side by side at 100% zoom.

## 6. Limits and follow-ups

- **Stage 4's cap has little headroom:** 1.60–1.68 ms against 1.7. The temporal pass is bandwidth-bound by the spec-mandated RGBA16F history (about 30 B per output pixel). A history in a 32-bit format, or fusing RCAS into the temporal pass, would free about 0.5 ms; either one needs a spec change.
- **The temporal clamp limits noise stabilization at 1.5× upscale.** Neighboring output pixels are correlated, so the 3×3 σ is small and the effective α falls below 0.65. Shimmer reduction on real games still needs the owner's visual check.
- **The smoke test uses a static, uninitialized source.** It doesn't load the bilinear-history path of the temporal pass; real gameplay will cost slightly more in Stage 4b.

## 7. Owner feedback round (vs LS1): mouse, AA, HUD, softness

Owner report after the first in-game test: "Mouse não se adapta, Imagem mole, baixo antialiass, HUD pobre".

| Complaint | Cause found | Fix | Test (RED → GREEN) |
|---|---|---|---|
| Mouse doesn't follow the scaled image | The click-through overlay showed the scaled frame, but the system cursor stayed at game-resolution coordinates | `CursorOverlay`: clip the cursor to the game client, hide the system cursor (Magnification API), and composite the cursor sprite at the mapped position after the pipeline, every vblank, outside temporal history | `Cursor_MapsGameClientToContentRect`, `Cursor_RasterizesSystemArrowWithAlphaAndHotspot`, `Cursor_CompositesIntoBackBufferOnlyAtCursor` |
| Weak AA | The text mask fired on any pixel with 4 outlier neighbors, which is the end pixel of every stair-step, so AA was off exactly on the jaggies (76/304 edge pixels masked) | Require 5 outliers; glyph strokes still qualify | `Hybrid_PreAa_StaircaseEdgeUnmaskedAndBlended`: 0/304 masked |
| Poor HUD | 1 px strokes went through soft EASU luma plus bilinear chroma: 80% of stem contrast left at 1.5× | Text pixels take full-RGB sharp (area-correct) bilinear | `Hybrid_Text_StemsStaySharpAfterUpscale`: peak 0.80 → 1.00, 1 partial px |
| Soft image | The temporal variance box could exclude the current sample, so static sharp detail was pulled toward the local mean every frame (drift up to 10/255) | Box always contains the current sample | `Hybrid_Temporal_StaticDetailIsNotSoftened`: drift 0/255 |
| Soft image | The default sharpness of 0.35 put RCAS at 70% of its limit | Default 0.5 (full RCAS limit) | none (default value only) |

Kept as the spec pins them: the AA edge threshold (0.08/0.06) and the span (≤ 8 taps), and the detail gain (0.6/0.8).

**Smoke gate (after this round, 720p, 3 runs):** total 3.6–3.9 ms (budget 8.0); Stage 3 1.18–1.29 ms (cap 2.0; the text path adds about 0.1–0.2 ms). Stage 4 (flow + temporal) measures 1.93–2.08 ms against its 1.7 cap, so `--smoke-test` exits 1. This machine is measuring slower than at report time: the unchanged back-buffer copy swings 0.38–0.57 ms (0.38 then), and Stage 4 already read 1.72–2.11 ms before any change in this round. Two Stage 4 fixes were measured (6 runs each, 720p medians) and dropped: fusing RCAS into the temporal pass cut Stage 3 from 1.15 to 0.84 ms but raised the temporal pass from 1.35 to 1.94 ms (total 3.49 → 3.74), and a 10-bit `Sharpened` input moved Stage 4 from 1.86 to 1.82 ms, inside the noise.

**Smoke warm-up fix:** the smoke test ran 15 frames and averaged frames 5–14, measuring the iGPU before it left its idle clocks. It now warms up 120 frames and averages the next 60. Over 5 runs at 720p: Stage 3 0.86–0.92 ms, Stage 4 (flow + temporal) 1.44–1.60 ms (cap 1.7), total 2.67–2.92 ms; exit 0 every run. The pipeline itself didn't change; the earlier failures were a cold-clock measurement. An A/B with 10-bit intermediates was inside that noise, so the change was dropped.

## 8. Rework against real screenshots

Until this round, quality was judged on synthetic test images only. `tools/compare_upscale.py` now runs the real pipeline headless on native in-game captures (`bench/reference`, see `bench/README.md`). It makes a 1/1.5 input from each frame two ways, point-sampled (aliased) and area-averaged (antialiased), and scores the 1.5× upscale against the native frame.

Per-stage dumps showed where the v2 pipeline lost to plain Lanczos:
- the 12-tap EASU was softer and less faithful;
- the 1× detail restorer cost about 0.3 dB;
- pre-AA re-blurred edges that were already antialiased;
- the sharp text path made antialiased game text blocky;
- RCAS at full strength overshot native sharpness.

| Final output vs native (mean of 2 frames) | PSNR | SSIM | sharpness (1.0 = native) |
|---|---|---|---|
| v2, aliased input | 31.44 | 0.938 | 1.06 |
| **reworked, aliased input** | **32.27** | **0.952** | **1.04** |
| Lanczos, aliased input | 32.08 | 0.956 | 1.04 |
| v2, smooth input | 31.15 | 0.941 | 1.01 |
| **reworked, smooth input** | **32.39** | **0.957** | **0.98** |
| Lanczos, smooth input | 32.37 | 0.958 | 0.96 |

Changes:
- **Luma upscale:** separable Lanczos-3 in groupshared memory (16×16 groups) with a 4×4 anti-ringing clamp.
- **Detail restorer:** removed.
- **Pre-AA:** blends only one-pixel (aliased) steps.
- **Sharp text path:** applies only to two-tone windows (pixel fonts).
- **Default sharpness:** 0.35.

The spec's Stage 2A and its EASU-family Stage 3 are replaced on this measured evidence.

**Cost on a real frame** (headless tool, 150 warm frames): the upscale stage (Lanczos + RCAS) takes 1.71–1.84 ms (cap 2.0), against 1.31 ms for the old EASU on the same frame. The smoke test passes (its flat source reads Stage 3 at 1.25–1.30 ms). Real content costs more than the smoke source in every stage, so the smoke gate is optimistic.

**Not done:** LS1 isn't in the comparison, since it can't run headless. SSIM is still about 0.004 below Lanczos on aliased input; that's what pre-AA trades for smoother stair-steps.
