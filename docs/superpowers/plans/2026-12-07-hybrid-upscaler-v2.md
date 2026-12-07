# Hybrid Upscaler v2 (Phase 1b) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Auto path with a 5-stage direct-to-target pipeline (pre-AA + text mask → 1x detail → EASU/RCAS → coarse flow + temporal → paced present) that runs in ≤ 8.0 ms at 720p → 1080p on the Iris Xe with zero missed vblanks.

**Architecture:** A new `HybridStages` class (own root signature, own textures) is owned by `UpscalePipeline` and runs when `SelectUpscalePlan` returns `Hybrid` or `Hybrid2xLowRes`. Legacy plans keep their current code. `src/main.cpp` moves to a waitable-swap-chain loop driven by a small `FramePacer`.

**Tech Stack:** C++20 (MSVC `/W4`), Direct3D 12, HLSL SM 6.2 `float16_t` via DXC, the repo's own `XN_TEST` runner.

**Spec:** `docs/superpowers/specs/2026-12-07-hybrid-upscaler-design.md`

## Global Constraints

- Total GPU time `<= 8.0 ms` per frame at `1280x720 -> 1920x1080` on Intel Iris Xe.
- Zero missed vblanks over a 60-second steady run.
- All compute passes use `float16_t`, with range/NaN/Inf safety per `CLAUDE.md`.
- Every new `.hlsl` lives in `shaders/` and is added by hand to `XENIPHS_SHADERS` in `CMakeLists.txt`. Every shader compiles with `cs_6_2 -enable-16bit-types -O3`.
- `shaders/fsrcnnx/*`, `shaders/artcnn/*`, `assets/weights/*.xnw` and `third_party/models/*` are never hand-edited.
- Legacy modes `FSRCNNX (legacy)`, `ArtCNN Ultra`, `Direct1x` and `Bypass` stay selectable.
- Build warning-free; commits follow Conventional Commits; all work on branch `feat/hybrid-upscaler-v2`.
- Per-stage hard caps (720p → 1080p): Stage 0 `0.5 ms`, Stage 1 `0.8 ms`, Stage 2 `3.0 ms`, Stage 3 `2.0 ms`, Stage 4 `1.7 ms`. On a cap breach, apply spec §7 fallbacks in order without stopping.
- Stop only on toolchain failure, GPU unavailable for `--smoke-test`, or a correctness test still failing after two targeted fixes.

## Decisions this plan makes (spec leaves them open)

- **`text_mask` travels in the alpha channel** of `aa_rgba` (RGBA16F) and of the upscaled/sharpened textures, instead of separate R16F textures. One fewer full-res texture per stage.
- **No EWA downscaler.** Path 2B is allowed only when `2 * srcH <= rectH` (and `2 * srcW <= rectW`), so Stage 3 always magnifies and the spec's "never run EASU on a downscale ratio" rule holds by construction. The M0 threshold is clamped to that.
- **Path 2B reads the FSRCNNX `W×H×4` sub-pixel grid directly** in Stage 3 (inline depth-to-space). No `2W×2H` texture.
- **Stage 2A is the handcrafted restorer.** The repo has no 1x pretrained weights.
- **Stage 4a is four tiny dispatches:** quarter-res downsample, SAD match, 3×3 median + per-group scene-cut sums, single-group reduce. This avoids atomics and UAV clears.
- **Timestamps:** 8 slots: `0 Begin, 1 PreAA, 2 Detail, 3 Upscale(EASU+RCAS), 4 Flow, 5 Temporal, 6 ExecuteEnd, 7 BackBufferCopyEnd`. Slot 7 is written by `EndFrame()` after `CopyOutputToBackBuffer`, which also resolves the queries. "Present" isn't measurable on the GPU queue; slot 7 covers the copy into the back buffer.

## Execution Order

The spec runs the milestones strictly in order (M0 → M6). Task numbers group the code by area, so **execute the tasks in this order: 1, 2, 3 (M0), 6 (M1), 4 (M2), 5 (M3), 7 (M4), 8, 9 (M5), 10 (M6).**

## Review Focus

1. **Window resize mid-session** (720p → 900p → 720p): textures reallocate, history resets, no stale ghost, no crash. Test added in Task 9.
2. **Odd and tiny sources** (`1279x719`, `100x60`): quarter-res sizes round up, no out-of-bounds reads, exact output dims. Test added in Task 4.
3. **Mode switch Auto → Direct1x → Auto with a different scene:** the first Auto frame after the switch has no history blended in. Test added in Task 9.
4. **Motion beyond the search radius** (bar moving 40 px/frame, past ±16 px): history is rejected, no trail. Test added in Task 9.
5. **Source ≥ output in Auto** (1920x1080 source): still `Bypass`, never `Hybrid`. Test added in Task 1.

## File Structure

- `src/core/config.{h,cpp}`: new `UpscalePlan::Hybrid`, `UpscalePlan::Hybrid2xLowRes`, `HybridTuning`, `TuningFor()`, `kHybrid2xMaxSrcHeight`.
- `src/pipeline/hybrid_stages.{h,cpp}` *(new)*: root signature, PSOs, textures and dispatch for Stages 1–4.
- `src/pipeline/upscale_pipeline.{h,cpp}`: owns `HybridStages`, 8-slot timings, `EndFrame()`, FSRCNNX core timestamp.
- `src/app/frame_pacer.h` *(new, header-only)*: vblank decision logic.
- `src/overlay/overlay_window.{h,cpp}`: waitable swap chain, missed-vblank counter.
- `src/gpu/d3d12_context.{h,cpp}`: non-blocking submit.
- `src/main.cpp`: paced loop, `--smoke-test` on the new path, `--pacing-test`.
- `src/app/main_window.cpp`: "FSRCNNX (legado)" entry, per-stage + missed-vblank readout.
- `shaders/pre_aa_mask.hlsl`, `detail_luma_1x.hlsl`, `upscale_easu.hlsl`, `sharpen_rcas.hlsl`, `flow_downsample.hlsl`, `optical_flow_coarse.hlsl`, `flow_median.hlsl`, `scene_cut_reduce.hlsl`, `temporal_stabilize.hlsl` *(new)*.
- `tests/test_config.cpp`, `tests/test_upscale_pipeline.cpp`, `tests/test_hybrid_stages.cpp` *(new)*, `tests/test_frame_pacer.cpp` *(new)*, `tests/gpu_test_util.h` *(new: the texture helpers moved out of `test_upscale_pipeline.cpp` plus an FP16 readback)*.

---

### Task 1: Plan selection, tuning presets, legacy mode entry

**Files:**
- Modify: `src/core/config.h`, `src/core/config.cpp:40-66`, `src/app/main_window.cpp:119-122,237-243`, `src/main.cpp:36-46`
- Test: `tests/test_config.cpp`

**Interfaces:**
- Produces:
  - `enum class UpscalePlan { ..., Hybrid = 5, Hybrid2xLowRes = 6 }`
  - `struct HybridTuning { float edgeThreshold; float detailGain; float temporalGamma; float maxHistoryStatic; };`
  - `HybridTuning TuningFor(UpscaleProfile profile);`
  - `inline uint32_t kHybrid2xMaxSrcHeight = 0;` in `config.h` (0 = Path 2B disabled; Task 3 sets the measured value)
  - `UpscalePlan SelectUpscalePlan(srcW, srcH, dstW, dstH, mode)`: `Auto` returns `Hybrid2xLowRes` when `kHybrid2xMaxSrcHeight > 0 && srcH <= kHybrid2xMaxSrcHeight` and the content rect satisfies `2*srcW <= rect.width && 2*srcH <= rect.height`, otherwise `Hybrid`. `Neural2x` keeps today's Full/Lite logic.

- [ ] **Step 1: Update and add failing tests in `tests/test_config.cpp`**

```cpp
XN_TEST(UpscalePlan_720p_Auto_Hybrid)  { XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid); }
XN_TEST(UpscalePlan_900p_Auto_Hybrid)  { XN_EXPECT(SelectUpscalePlan(1600, 900, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid); }
XN_TEST(UpscalePlan_1080pSource_Auto_StillBypass) { XN_EXPECT(SelectUpscalePlan(1920, 1080, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Bypass); }
XN_TEST(UpscalePlan_Neural2x_KeepsLegacyTiers) {
    XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Neural2x) == UpscalePlan::Neural2xFull);
    XN_EXPECT(SelectUpscalePlan(1600, 900, 1920, 1080, UpscaleMode::Neural2x) == UpscalePlan::Neural2xLite);
}
XN_TEST(UpscalePlan_540p_Hybrid2xOnlyWhenEnabledAndMagnifying) {
    const uint32_t saved = kHybrid2xMaxSrcHeight;
    kHybrid2xMaxSrcHeight = 0;   XN_EXPECT(SelectUpscalePlan(960, 540, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid);
    kHybrid2xMaxSrcHeight = 540; XN_EXPECT(SelectUpscalePlan(960, 540, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid2xLowRes);
    kHybrid2xMaxSrcHeight = 720; XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid); // 2x would minify
    kHybrid2xMaxSrcHeight = saved;
}
XN_TEST(HybridTuning_ProfilesMatchSpec) {
    const auto r = TuningFor(UpscaleProfile::Realistic3D), s = TuningFor(UpscaleProfile::Stylized);
    XN_EXPECT(r.edgeThreshold == 0.08f && s.edgeThreshold == 0.06f);
    XN_EXPECT(r.temporalGamma == 1.0f && s.temporalGamma == 1.25f);
    XN_EXPECT(r.maxHistoryStatic == 0.65f && s.maxHistoryStatic == 0.65f);
}
```

Delete the old `UpscalePlan_720p_Auto_Neural2xFull`, `_900p_Auto_Neural2xLite` and `_Odd720p_Auto_Neural2xFull` (Auto no longer maps there). Keep their `Neural2x` equivalents covered by `UpscalePlan_Neural2x_KeepsLegacyTiers`.

- [ ] **Step 2: Build and run; expect compile failure on `UpscalePlan::Hybrid` / `TuningFor`**

Run: `cmake --build build --config Release; ctest --test-dir build -C Release --output-on-failure`

- [ ] **Step 3: Implement in `config.h`/`config.cpp`** the enum values, `HybridTuning`, `TuningFor()` (detailGain: `0.6f` Realistic, `0.8f` Stylized), `kHybrid2xMaxSrcHeight` and the `Auto` branch above. In `main_window.cpp` append the combo item `L"FSRCNNX (legado)"` as index 4 mapping to `UpscaleMode::Neural2x`, and rename item 0 to `L"Auto — Híbrido (AA + EASU + Temporal)"`. In `ModelDisplayName` (`main.cpp`) add `Hybrid → L"Híbrido v2"`, `Hybrid2xLowRes → L"Híbrido v2 + FSRCNNX 2x"`, and change `Neural2xFull` to `L"FSRCNNX (legado)"`.

Until Task 4 lands, `UpscalePipeline::Execute` must treat `Hybrid`/`Hybrid2xLowRes` as `Neural2xFull` so the app and the existing tests keep working. Add that mapping at the top of `Execute` and `EnsureIntermediateTextures`, with a `// shortcut: until HybridStages lands (Task 4)` comment.

- [ ] **Step 4: Run tests; all pass**

Run: `ctest --test-dir build -C Release --output-on-failure`

- [ ] **Step 5: Commit**: `feat: add hybrid upscale plans, profile tuning and legacy FSRCNNX mode entry`

---

### Task 2: 8-slot timestamps, `EndFrame()`, FSRCNNX core timing (M0)

**Files:**
- Modify: `src/pipeline/upscale_pipeline.h`, `src/pipeline/upscale_pipeline.cpp:354-435,596-622`, `src/main.cpp` (smoke test, main loop), `tests/test_upscale_pipeline.cpp`
- Create: `tests/gpu_test_util.h`
- Test: `tests/test_upscale_pipeline.cpp`

**Interfaces:**
- Produces:
  - `struct PipelineTimings { float precleanMs, cnnMs, downscaleCasMs, totalMs; float preAaMs, detailMs, upscaleMs, flowMs, temporalMs, backBufferCopyMs; float fsrcnnxCoreMs; };` (all default `0.0f`)
  - `static constexpr uint32_t kTsCount = 8;` with slot meanings from "Decisions".
  - `void UpscalePipeline::EndFrame(ID3D12GraphicsCommandList* cmd);` writes slot 7 and calls `ResolveQueryData(…, 0, kTsCount, …)`. `Execute` no longer resolves. Every caller of `Execute` (main loop, smoke test, all tests) calls `EndFrame` after `CopyOutputToBackBuffer` (or right after `Execute` when there is no back buffer).
  - Legacy `Neural2xFull`: a timestamp after p6, before the merge, fills `fsrcnnxCoreMs` (p0–p6 only).
  - `tests/gpu_test_util.h`: the existing `GpuTestTexture`, `CreateTextureWithUpload`, `CreateOutputTexture`, `ReadbackTexture` moved verbatim, plus `std::vector<float> ReadbackRgba16f(D3D12Context&, ID3D12Resource*, uint32_t w, uint32_t h, D3D12_RESOURCE_STATES current)` returning 4 floats per pixel (half → float decode) and leaving the resource in `current`.

- [ ] **Step 1: Write the failing test**

```cpp
XN_TEST(UpscalePipeline_M0_FsrcnnxCoreTiming_720pAnd540p) {
    // For each of 1280x720 and 960x540 (checker pattern) -> 1920x1080, UpscaleMode::Neural2x:
    // run 15 frames (Execute + EndFrame + ExecuteAndWait + ResolveTimings), average frames 5..14.
    XN_EXPECT(avgCore720 > 0.0f && avgCore720 < avgTotal720);
    XN_EXPECT(avgCore540 > 0.0f && avgCore540 < avgCore720);
    std::cout << "[M0] FSRCNNX p0-p6 720p: " << avgCore720 << " ms, 540p: " << avgCore540 << " ms\n";
}
```

- [ ] **Step 2: Run; expect compile failure (`EndFrame`, `fsrcnnxCoreMs`)**
- [ ] **Step 3: Implement** the timing struct, slots, `EndFrame`, the p6 timestamp, the helper move and all caller updates. `--smoke-test` prints every non-zero per-stage field.
- [ ] **Step 4: Run tests and smoke test; all pass and `[M0]` line printed**

Run: `ctest --test-dir build -C Release --output-on-failure -V | Select-String "M0"` and `.\build\Release\xeniphs.exe --smoke-test`

- [ ] **Step 5: Record the `[M0]` numbers** in a new `## Measurements` section at the end of this plan file (they go in the final report).
- [ ] **Step 6: Commit**: `feat: per-stage GPU timestamps and FSRCNNX core timing (M0)`

---

### Task 3: Set the Path 2B threshold from M0

**Files:**
- Modify: `src/core/config.h` (`kHybrid2xMaxSrcHeight`)

- [ ] **Step 1: Apply the rule.** Path 2B is enabled at 540p only if `0.5 (Stage 0) + 0.8 (Stage 1 cap) + fsrcnnxCore540 + 2.0 (Stage 3 cap) + 1.7 (Stage 4 cap) <= 8.0`, i.e. `fsrcnnxCore540 <= 3.0 ms`. If it holds, set `kHybrid2xMaxSrcHeight = 540`, otherwise leave `0`. Never above 540 (the magnification-only constraint caps it there for a 1080p output).
- [ ] **Step 2: Run tests; `UpscalePlan_540p_Hybrid2xOnlyWhenEnabledAndMagnifying` still passes** (it saves and restores the value).
- [ ] **Step 3: Commit**: `chore: set hybrid 2x low-res threshold from M0 measurement`

---

### Task 4: `HybridStages` skeleton + Stage 1 (pre-AA + text mask) + Stage 3 (EASU + RCAS) — M2

**Files:**
- Create: `src/pipeline/hybrid_stages.h`, `src/pipeline/hybrid_stages.cpp`, `shaders/pre_aa_mask.hlsl`, `shaders/upscale_easu.hlsl`, `shaders/sharpen_rcas.hlsl`, `tests/test_hybrid_stages.cpp`
- Modify: `CMakeLists.txt` (shaders, `xeniphs_core` source, test source), `src/pipeline/upscale_pipeline.{h,cpp}` (own and call `HybridStages`, remove the Task 1 shortcut)

**Interfaces:**
- Consumes: `HybridTuning`, `TuningFor`, `UpscalePlan::Hybrid*` (Task 1); timestamp slots (Task 2).
- Produces:
  - Root constants (16 dwords) shared by every hybrid shader:
    ```hlsl
    cbuffer HybridConstants : register(b0) {
        uint SrcW, SrcH, DstW, DstH;
        uint RectX, RectY, RectW, RectH;
        uint Flags;        // bit0 detail present, bit1 luma is FSRCNNX 4-ch grid, bit2 history reset
        float Sharpness;
        float EdgeThreshold, DetailGain, TemporalGamma, MaxHistoryStatic;
        float2 Pad;
    };
    ```
    Root signature: `[0]` 16 constants b0, `[1]` SRV table t0–t3, `[2]` UAV table u0–u1.
  - `class HybridStages { bool Initialize(D3D12Context&, const std::filesystem::path& shaderDir, std::string& outError); void Shutdown(); bool Execute(ID3D12GraphicsCommandList*, ID3D12Resource* srcTex, uint32_t srcW, uint32_t srcH, ID3D12Resource* dstTex, uint32_t dstW, uint32_t dstH, const RectU32& rect, const AppConfig&, UpscalePlan plan, ID3D12Resource* fsrcnnxGrid /*nullable*/, ID3D12QueryHeap* ts); enum class Tex { AaRgba, DetailLuma, Upscaled, Sharpened, History, CoarseMv }; ID3D12Resource* Debug(Tex) const; uint32_t TemporalDispatchCount() const; };`
  - Texture formats: `AaRgba` RGBA16F src-size (rgb = AA color, a = text_mask). `Upscaled`, `Sharpened` RGBA16F dst-size (a = text_mask). Until Task 7, `sharpen_rcas` writes straight to `dstTex` (RGBA8).
  - Descriptor slots start at 64 in the shared heap (legacy uses < 64).
  - Timestamp slots 1 (after pre-AA) and 3 (after RCAS) written here. Slot 2 and slots 4–5 are written as back-to-back markers until Tasks 5/7 fill them.

- [ ] **Step 1: Write failing tests in `tests/test_hybrid_stages.cpp`** (use `gpu_test_util.h`; each runs the full `UpscalePipeline` in `UpscaleMode::Auto`)

```cpp
XN_TEST(Hybrid_Fp16Safety_ExtremeInputs) {
    // Inputs at 1280x720: all-0, all-255, 1px black/white checkerboard, single white impulse on black.
    // For Debug(AaRgba) and Debug(Sharpened): every channel finite (!isnan && !isinf) and within [0,1].
}
XN_TEST(Hybrid_ScaleMatrix_ExactRectAndCleanBorders) {
    // 960x540, 1280x720, 1600x900 -> rect == ComputeContentRect(...) == full 1920x1080.
    // 1024x768 -> rect x=240,w=1440: every pixel with x<240 or x>=1680 is exactly (0,0,0) in the RGBA8 output,
    // and columns 240 and 1679 are not black on a mid-gray input.
}
XN_TEST(Hybrid_TextMask_And_StrokeContrastPreserved) {
    // 1280x720 dark gray (64) with white (255) 1px-stroke "E", "H", "#" glyphs drawn at fixed positions.
    // Debug(AaRgba).a > 0.5 on the glyph stroke pixels.
    // Output stroke contrast (peak glyph luma - background luma, sampled at the mapped centers of the strokes)
    // >= 0.90 * source contrast, and no background pixel adjacent to a stroke darker than background - 0.02 (no halo).
}
XN_TEST(Hybrid_OddAndTinySources_NoOutOfBounds) {
    // 1279x719 and 100x60 -> 1920x1080: Execute succeeds, rect matches ComputeContentRect, output finite.
}
```

- [ ] **Step 2: Run; expect compile/link failure (`HybridStages` missing)**
- [ ] **Step 3: Write `shaders/pre_aa_mask.hlsl`.** `[numthreads(16,16,1)]`, groupshared luma tile with an 8-px halo (span tracing up to 8 taps). Mask: 3×3 luma min/max contrast `> 0.35` AND (center is an outlier vs ≥ 4 neighbors OR alternating H/V transitions). Edge threshold = `EdgeThreshold`. AA blend factor × `(1 - text_mask)`. Output `float4(aa_rgb, text_mask)`.
- [ ] **Step 4: Write `shaders/upscale_easu.hlsl`.** One thread per output pixel. Black outside the rect. Inside: map to source coordinates. Luma comes from `DetailLuma` (Flags bit0), the FSRCNNX grid in 2× coordinates (bit1, inline depth-to-space with the `.xzyw` order already used by `fsrcnnx_p6`), or `AaRgba` luma. 12-tap direction-adaptive Lanczos-like kernel + 4-tap min/max clamp. Chroma: bilinear from `AaRgba` (YCbCr BT.709, as in `artcnn_merge.hlsl`). `a = text_mask` bilinear.
  - License: write from the published EASU math. If any FSR1 code is adapted, add the MIT header and `third_party/FSR1_LICENSE.txt`.
- [ ] **Step 5: Write `shaders/sharpen_rcas.hlsl`.** RCAS-family sharpen driven by `Sharpness`. The local limit is multiplied by `(1 + 0.15 * text_mask)` and clamped to the 4-neighbor min/max.
- [ ] **Step 6: Implement `HybridStages` + wiring.** `UpscalePipeline::Execute` computes `rect = ComputeContentRect(...)` and delegates for `Hybrid*` plans. Add the 3 shaders to `XENIPHS_SHADERS`, `hybrid_stages.cpp` to `xeniphs_core`, `tests/test_hybrid_stages.cpp` to `xeniphs_tests`.
- [ ] **Step 7: Run tests; all pass. Smoke test: `preAaMs + upscaleMs + backBufferCopyMs <= 3.5` at 720p.** If over, apply spec §7 step 2.

Run: `cmake --build build --config Release; ctest --test-dir build -C Release --output-on-failure; .\build\Release\xeniphs.exe --smoke-test`

- [ ] **Step 8: Commit**: `feat: hybrid pre-AA text mask and direct-to-target EASU + RCAS (M2)`

---

### Task 5: Stage 2 — 1x fused detail restorer (+ Path 2B wiring) — M3

**Files:**
- Create: `shaders/detail_luma_1x.hlsl`
- Modify: `CMakeLists.txt`, `src/pipeline/hybrid_stages.cpp`, `src/pipeline/upscale_pipeline.cpp` (for `Hybrid2xLowRes`: run FSRCNNX p0–p6 into `texArtLuma4_` and pass it as `fsrcnnxGrid`), `tests/test_hybrid_stages.cpp`

**Interfaces:**
- Consumes: `HybridStages::Execute(..., fsrcnnxGrid)` (Task 4).
- Produces: `DetailLuma` R16F src-size. Flags bit0 set when it's present. For `Hybrid2xLowRes`, Stage 2A is skipped, Flags bit1 is set and `fsrcnnxGrid` is used.

- [ ] **Step 1: Write failing tests**

```cpp
XN_TEST(Hybrid_Detail_IncreasesEdgeEnergyWithoutRinging) {
    // 1280x720 vertical step edge blurred with a [1,2,1]/4 kernel (3 px ramp).
    // Gradient energy sum |dL/dx| over the edge band in Debug(DetailLuma) > 1.10 * same metric on source luma,
    // and max(DetailLuma) <= max(source luma) + 0.01, min >= min - 0.01 (no overshoot).
}
XN_TEST(Hybrid_Detail_Fp16Safety) { /* same 4 extreme inputs as Task 4: DetailLuma finite and in [0,1] */ }
```

- [ ] **Step 2: Run; expect failure (DetailLuma null or energy unchanged)**
- [ ] **Step 3: Write `shaders/detail_luma_1x.hlsl`.** `[numthreads(16,16,1)]`, `20x20` groupshared `float16_t` luma tile (2-px halo). Two fused stages: unsharp micro-contrast (gain `DetailGain`) then directional edge-steepening. Clamp to the local 3×3 min/max (no overshoot). Suppressed where `text_mask > 0.5`. Write slot 2 after it.
- [ ] **Step 4: Wire Path 2B** as above. Add a test `Hybrid_2xLowRes_540p_RunsWhenEnabled` that sets `kHybrid2xMaxSrcHeight = 540` temporarily, runs 960x540, and checks finite output and the exact rect.
- [ ] **Step 5: Run tests; all pass. Smoke test: `preAaMs + detailMs + upscaleMs + backBufferCopyMs <= 6.3`.** If `detailMs > 3.0`, apply spec §7 step 1.
- [ ] **Step 6: Commit**: `feat: hybrid 1x fused luma detail restorer and low-res FSRCNNX tier (M3)`

---

### Task 6: Non-blocking submit + waitable swap chain + `FramePacer` — M1

**Files:**
- Create: `src/app/frame_pacer.h`, `tests/test_frame_pacer.cpp`
- Modify: `src/gpu/d3d12_context.{h,cpp}`, `src/overlay/overlay_window.{h,cpp}`, `src/main.cpp:209-248`, `src/app/main_window.{h,cpp}` (`UpdateLiveMetrics`), `CMakeLists.txt` (test file)

**Interfaces:**
- Produces:
  - `class FramePacer { public: bool OnVblank(bool hasNewFrame); uint64_t PipelineRuns() const; uint64_t RePresents() const; };`. `OnVblank` returns `true` (run Stages 1–4) only when `hasNewFrame`, and counts both cases.
  - `void D3D12Context::Execute();` submits and signals the fence without waiting. `ResetCommandList()` waits only for the fence value last signaled on the allocator it reuses. `ExecuteAndWait()` stays for tests and the smoke test.
  - `OverlayWindow`: swap chain created with `DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT` and `SetMaximumFrameLatency(1)`. New methods: `bool WaitForNextFrame(DWORD timeoutMs);` (`WaitForSingleObjectEx` on the waitable handle), `uint32_t MissedVblanksLastSecond() const;` (from `GetFrameStatistics`: `ΔPresentRefreshCount − ΔPresentCount` over each 1-s window, clamped ≥ 0). `Present()` uses `Present(1, 0)`.
  - `MainWindow::UpdateLiveMetrics(srcW, srcH, dstW, dstH, const PipelineTimings&, uint32_t missedVblanksPerSec, const std::wstring& modelName)`.
  - Main loop order: `WaitForNextFrame` → `AcquireLatestFrame` (newest only) → if `pacer.OnVblank(hasNew)`: record Execute + `CopyOutputToBackBuffer` + `EndFrame`, else record only `CopyOutputToBackBuffer` (the cached output texture is untouched) → `ctx.Execute()` → `Present`. `ResolveTimings` reads the previous frame's results.

- [ ] **Step 1: Write failing tests**

```cpp
// tests/test_frame_pacer.cpp
XN_TEST(FramePacer_DuplicateVblanks_NeverRunPipeline) {
    FramePacer p;
    XN_EXPECT(p.OnVblank(true));
    for (int i = 0; i < 5; ++i) XN_EXPECT(!p.OnVblank(false));
    XN_EXPECT(p.PipelineRuns() == 1 && p.RePresents() == 5);
}
```

The GPU half of spec test 7 (`Hybrid_DuplicateFrames_ZeroTemporalDispatches_BitIdenticalOutput`) lands in Task 7, once the temporal pass exists.

- [ ] **Step 2: Run; expect compile failure**
- [ ] **Step 3: Implement** the interfaces above and rewrite the main loop. Add `--pacing-test` to `wWinMain`: shows the overlay, runs the paced loop for 60 s over a synthetic 1280x720 source whose content changes every second vblank (a 30 FPS source exercises the duplicate path), prints `[pacing-test] missed vblanks: N over 60 s` and returns 0 only when N == 0.
- [ ] **Step 4: Run tests; all pass. Run `.\build\Release\xeniphs.exe --pacing-test`; expect `missed vblanks: 0`.**
- [ ] **Step 5: Commit**: `feat: paced presentation with waitable swap chain and missed-vblank telemetry (M1)`

---

### Task 7: Stage 4 — coarse optical flow + temporal stabilizer — M4

**Files:**
- Create: `shaders/flow_downsample.hlsl`, `shaders/optical_flow_coarse.hlsl`, `shaders/flow_median.hlsl`, `shaders/scene_cut_reduce.hlsl`, `shaders/temporal_stabilize.hlsl`
- Modify: `CMakeLists.txt`, `src/pipeline/hybrid_stages.{h,cpp}`, `tests/test_hybrid_stages.cpp`

**Interfaces:**
- Consumes: `Sharpened` (Task 4), luma from `DetailLuma` or `AaRgba` (Tasks 4/5), Flags bit2 reset.
- Produces:
  - Quarter-res luma R16F, ping-pong ×2, size `ceil(srcW/4) × ceil(srcH/4)`.
  - `CoarseMv` RG16F quarter-res, in **source-pixel units** (public via `Debug(Tex::CoarseMv)` for Phase 2).
  - Group-sum buffer: `RWStructuredBuffer<uint>`, one entry per 8×8 quarter-res group (abs luma delta × 1024). Scene-cut flag buffer: `uint[1]`, 1 when `mean > 0.18`.
  - History RGBA16F dst-size, ping-pong ×2. `temporal_stabilize` writes RGBA8 `dstTex` (u0) and the next history (u1). `sharpen_rcas` now writes `Sharpened`.
  - Flags bit2 (reset) is set by the CPU on: first frame, src size change, dst size change, plan change. `HybridStages` keeps the last `(srcW, srcH, dstW, dstH, plan)` to detect it.
  - `TemporalDispatchCount()` increments per temporal dispatch.

- [ ] **Step 1: Write failing tests** (each feeds a frame sequence through repeated `Execute` + `ExecuteAndWait` and reads back the RGBA8 output, converting to float)

```cpp
XN_TEST(Hybrid_Temporal_StaticConvergence) {
    // 30 frames: fixed sub-pixel diagonal edge + per-frame deterministic noise (±2/255, seeded LCG).
    // rms[i] = RMS(out[i] - out[i-1]). rms decreases monotonically over frames 2..20 (allow +1e-4 slack)
    // and rms[i] < 0.002 for i >= 20.
}
XN_TEST(Hybrid_Temporal_MovingBar_NoGhosting) {
    // 20 frames: 16px-wide white bar on black moving +8 px/frame at 1280x720.
    // On the last frame, output pixels whose source x is more than 8 px behind the trailing edge
    // (mapped to output coords) are within 0.005 of black.
}
XN_TEST(Hybrid_Temporal_SceneCut_InstantReset) {
    // 10 frames of scene A (checker), then scene B (gradient). First B frame output vs.
    // a fresh pipeline's first-frame output for B (no history): max abs diff < 0.002.
}
XN_TEST(Hybrid_Flow_Fp16Safety) { /* 4 extreme inputs, 2 frames each: Debug(CoarseMv) finite, |mv| <= 16 */ }
XN_TEST(Hybrid_DuplicateFrames_ZeroTemporalDispatches_BitIdenticalOutput) {
    // Run one new frame through FramePacer (Task 6) + pipeline, read back the RGBA8 output (checksum A).
    // Then 5 vblanks with hasNewFrame=false, calling Execute only when OnVblank returns true.
    // TemporalDispatchCount() unchanged across the 5 vblanks; output checksum == A.
}
```

- [ ] **Step 2: Run; expect failures (no temporal yet)**
- [ ] **Step 3: Write the four flow shaders.** `flow_downsample` does a 4×4 box. `optical_flow_coarse` does a 5×5-block SAD search, radius 4 at quarter res (±16 source px), with parabolic sub-pixel refinement. `flow_median` does a 3×3 component median and writes per-group abs-delta sums. `scene_cut_reduce` is one `[numthreads(256,1,1)]` group that sums the group buffer and sets the flag.
  - Write slot 4 after `scene_cut_reduce`.
- [ ] **Step 4: Write `temporal_stabilize.hlsl`.** Bilinear-sample `CoarseMv` at the output pixel's source coordinate. `history_uv = uv - mv / srcSize`. YCoCg 3×3 mean/σ/min/max clamp with `γ = TemporalGamma` (0.75 where `text_mask > 0.5`).
  - `alpha = 0` if the UV is out of bounds, the residual exceeds the disocclusion threshold, the scene-cut flag is set, or Flags bit2 is set.
  - Otherwise ramp `alpha` to `MaxHistoryStatic` for static pixels (`|mv| < 0.5`) or to `0.35` for coherent pans.
  - Outside the rect, write black and reset history. Write slot 5 after it.
- [ ] **Step 5: Run tests; all pass. Smoke test: total `<= 8.0 ms` at 720p.** If `flowMs > 0.9`, apply spec §7 step 3. If the total is over, apply step 4.
- [ ] **Step 6: Commit**: `feat: coarse optical flow and motion-compensated temporal stabilizer (M4)`

---

### Task 8: Smoke test on the new path + GUI readouts — M5 part 1

**Files:**
- Modify: `src/main.cpp` (`RunSmokeTest`), `src/app/main_window.cpp`

- [ ] **Step 1: Change `RunSmokeTest`** to run `UpscaleMode::Auto` at 1280x720 and 960x540 → overlay size. Print each stage field. Return 0 only if the 720p total `<= 8.0` and each stage is within its hard cap (Global Constraints). Print the failing stage otherwise.
- [ ] **Step 2: GUI.** Live metrics show total ms, per-stage ms (PreAA / Detail / EASU+RCAS / Flow / Temporal) and `vblanks perdidos/s`.
- [ ] **Step 3: Run** `.\build\Release\xeniphs.exe --smoke-test` (exit 0) and `--pacing-test` (0 missed).
- [ ] **Step 4: Commit**: `feat: smoke test gates the hybrid path against per-stage caps`

---

### Task 9: Regression suite + Review Focus tests — M5 part 2

**Files:**
- Modify: `tests/test_hybrid_stages.cpp`, `tests/test_upscale_pipeline.cpp`

- [ ] **Step 1: Add tests**

```cpp
XN_TEST(Hybrid_ResizeMidSession_ReallocatesAndResets) {
    // 720p x5 frames, 900p x1, 720p x1: each Execute succeeds; after each size change the output equals
    // a fresh pipeline's first frame for that input within 0.002 (history reset).
}
XN_TEST(Hybrid_ModeSwitch_ResetsHistory) {
    // Auto scene A x10, Direct1x x1, Auto scene B x1: last output equals fresh-pipeline Auto(B) within 0.002.
}
XN_TEST(Hybrid_FastMotionBeyondSearchRadius_NoGhosting) {
    // Same as MovingBar but +40 px/frame: pixels > 40 px behind the trailing edge within 0.005 of black.
}
XN_TEST(Legacy_AllModesStillRun) {
    // Neural2x, ArtCnnUltra (both profiles), Direct1x, Off at 1280x720 -> 1920x1080: Execute succeeds and output finite.
}
```

Update the existing `UpscalePipeline_*` tests that assumed `Auto == FSRCNNX` to use `UpscaleMode::Neural2x` explicitly, so they keep covering the legacy path.

- [ ] **Step 2: Run the full suite; 100 % green**

Run: `ctest --test-dir build -C Release --output-on-failure`

- [ ] **Step 3: Commit**: `test: hybrid regression suite and legacy mode coverage (M5)`

---

### Task 10: Final checks and report — M6

- [ ] **Step 1: FP16 audit.** For each new shader, note in a header comment the value range of every `float16_t` intermediate. Confirm no FP16 division without a `max(x, 1e-4h)` guard and no `sqrt` of a possibly negative value.
- [ ] **Step 2: License check.** If FSR1 code was adapted, confirm the MIT header and `third_party/FSR1_LICENSE.txt` exist. If not, confirm the shaders say they're derived from the published math.
- [ ] **Step 3: Full verification**

Run each and expect success:
```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\xeniphs.exe --smoke-test
.\build\Release\xeniphs.exe --pacing-test
git status --short
```
The build must be warning-free and `git status` clean.

- [ ] **Step 4: Write the Final Verification Report** (spec §8) to `docs/superpowers/reports/2026-12-07-hybrid-upscaler-v2-report.md`:
  - benchmark table (M0 vs final, 720p and 540p, per stage)
  - missed vblanks
  - Stage 2 path selected and the 2B threshold
  - the 7 spec tests plus the Review Focus tests, pass/fail
  - files added/modified
  - owner visual-check guide: GUI steps to pick Auto vs "FSRCNNX (legado)" vs LS1, and to capture a static scene, a pan and a HUD text close-up
- [ ] **Step 5: Commit**: `docs: hybrid upscaler v2 verification report`

## Measurements

M0 (2026-12-07, Iris Xe, `UpscalePipeline_M0_FsrcnnxCoreTiming_720pAnd540p`, avg of frames 5–14):

| Input | FSRCNNX p0–p6 | Legacy path total (p0–p6 + merge + downscale/CAS) |
|---|---|---|
| 1280x720 | 6.82 ms | 8.05 ms |
| 960x540 | 3.40 ms | 4.31 ms |
