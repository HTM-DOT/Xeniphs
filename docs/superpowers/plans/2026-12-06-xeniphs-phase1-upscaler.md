# Xeniphs Phase 1 (Universal Neural Upscaler on Intel Iris Xe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Phase 1 of Xeniphs — a universal Windows D3D12 neural upscaler running exclusively on the Intel Iris Xe iGPU that captures any windowed/borderless game via WGC and presents a supersampled 1080p@60Hz image (`< 8 ms` GPU time) with zero GTX 1650 overhead.

**Architecture:** A minimal D3D11 device bound to the Intel Iris Xe LUID captures the focused game window via Windows Graphics Capture (WGC) and shares each frame zero-copy (NT handle) into a D3D12 Compute + Flip-Model presentation device on the same Iris Xe adapter. Sub-1080p frames pass through HLSL Shader Model 6.2 (`float16_t`) compute shaders (pre-clean → 2× CNN super-resolution → Catmull-Rom/Hermite downscale into the aspect-preserving active content rect + anti-ringing CAS), while 1080p inputs bypass the CNN completely. Phase 2 (Conservative Adaptive-`t` Frame Generation) will be planned in a separate follow-up plan after Phase 1 is visually verified against Lossless Scaling.

**Tech Stack:** C++20, CMake, MSVC (Visual Studio 2022 BuildTools), Windows 11 SDK `10.0.26100.0` (`d3d12`, `d3d11`, `dxgi`, `dxc.exe` SM 6.2 `-enable-16bit-types`, C++/WinRT WGC), Python 3 (offline weight baking), CTest (lightweight self-contained test harness).

**Spec:** `docs/superpowers/specs/2026-12-06-xeniphs-design.md`

## Global Constraints

- Target project directory: `C:\Users\gabri\Documents\Xeniphs` (initialized as a Git repository).
- Target GPU for all capture, compute, and presentation: **Intel Iris Xe Graphics** (`vendorId == 0x8086`), leaving the **GTX 1650** untouched.
- Compute shaders must compile with `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe` targeting `cs_6_2` with `-enable-16bit-types` (native FP16).
- Phase 1 performance budget on Intel Iris Xe: **< 8 ms** per frame for `1280×720 → 2560×1440 → 1920×1080`.
- Must support: `720p → 1080p` (default 2× CNN), `1080p` bypass, arbitrary sub-1080p (e.g., `900p`, `540p`, odd dimensions), non-16:9 aspect ratios (e.g., `4:3` emulators with clean black pillarbox/letterbox), optional `Direct1x` mode, and two visual profiles (`3D Realista`, `Estilizado`).
- No DLL injection into game processes.

## Review Focus

1. **Non-16:9 emulator window (e.g., `960×720` or `640×480`):** `ComputeContentRect` must center the active rect inside `1920×1080` with exact aspect ratio, and `downscale_cas.hlsl` must emit pure black (`0,0,0,1`) outside the active rect (pinned in Task 1 & Task 4).
2. **1080p native window (`1920×1080`):** `SelectUpscalePlan` must return `UpscalePlan::Bypass` with zero intermediate 2× allocation (pinned in Task 1 & Task 4).
3. **Arbitrary / odd sub-1080p window (e.g., `1600×900` or `1279×719`):** `SelectUpscalePlan` must select `Neural2xLite` when `2*w > 2560 || 2*h > 1440`, and shaders must clamp/guard bounds so odd dimensions never read/write out of bounds (pinned in Task 1 & Task 4).
4. **Missing Intel adapter or missing SM 6.2 16-bit support:** `SelectAdapter` must return a structured error/diagnostic instead of crashing or silently falling back to the GTX 1650 without logging/override (pinned in Task 2).
5. **Captured window minimized, closed, or resized to `0×0` mid-session:** `WgcCapture` and `OverlayWindow` must detect closed/zero-sized rects and cleanly disengage scaling without D3D12 device removal or hanging the desktop (pinned in Task 5 & Task 6).

---

## File Structure

- `CMakeLists.txt` — C++20 build, `dxc.exe` SM 6.2 shader build rules, `xeniphs` executable, `xeniphs_tests` CTest suite.
- `src/core/config.h`, `src/core/config.cpp` — `AppConfig`, `UpscaleProfile`, `UpscaleMode`, `UpscalePlan`, `RectU32`, `ComputeContentRect`, `SelectUpscalePlan`.
- `src/gpu/adapter_selector.h`, `src/gpu/adapter_selector.cpp` — DXGI 1.6 enumeration, Intel Iris Xe selection, SM 6.2 + FP16 capability probe.
- `src/gpu/d3d12_context.h`, `src/gpu/d3d12_context.cpp` — D3D12 device, direct queue, command allocator/list, descriptor heap, GPU timestamp query heap, fence sync.
- `tools/bake_weights.py` — Converts open-source CNN weights (FSRCNNX / ArtCNN / CuNNy) or generates deterministic synthetic test weights into `.xnw` FP16 binary blobs.
- `src/pipeline/weight_loader.h`, `src/pipeline/weight_loader.cpp` — Loads and validates `.xnw` binary weight files for D3D12 upload.
- `shaders/preclean.hlsl` — Subtle edge-preserving de-aliasing / shimmer pre-clean (`cs_6_2`).
- `shaders/cnn_2x.hlsl` — Multi-pass FP16 2× CNN (conv + PReLU + PixelShuffle 2×) supporting Full (8-channel) and Lite (4-channel) tiers.
- `shaders/downscale_cas.hlsl` — Catmull-Rom downscale into active content rect + anti-ringing CAS + black pillarbox/letterbox + Bypass/Direct1x paths.
- `src/pipeline/upscale_pipeline.h`, `src/pipeline/upscale_pipeline.cpp` — PSOs, root signatures, intermediate FP16 textures, dispatch orchestration, per-pass GPU timing (ms).
- `src/capture/wgc_capture.h`, `src/capture/wgc_capture.cpp` — D3D11 device on Iris Xe LUID + WinRT WGC capture session + shared NT-handle import into D3D12.
- `src/overlay/overlay_window.h`, `src/overlay/overlay_window.cpp` — Borderless click-through 1080p Flip-Model D3D12 overlay window + focus/Alt-Tab guard.
- `src/app/hotkey_tray.h`, `src/app/hotkey_tray.cpp` — `Ctrl+Alt+S` global hotkey, system tray icon, lightweight Win32 settings dialog.
- `src/main.cpp` — Application loop wiring capture, pipeline, overlay, hotkey/tray, and optional perf HUD.
- `tests/test_runner.h`, `tests/test_config.cpp`, `tests/test_gpu_d3d12.cpp`, `tests/test_weights.cpp`, `tests/test_upscale_pipeline.cpp`, `tests/test_wgc_capture.cpp`, `tests/test_overlay.cpp`.

---

### Task 1: Project Scaffold, Config, Content-Rect & Upscale Plan Logic

**Files:**
- Create: `CMakeLists.txt`
- Create: `src/core/config.h`
- Create: `src/core/config.cpp`
- Create: `tests/test_runner.h`
- Create: `tests/test_config.cpp`

**Interfaces:**
- Consumes: none (first task)
- Produces:
  - `enum class UpscaleProfile { Realistic3D, Stylized };`
  - `enum class UpscaleMode { Auto, Neural2x, Direct1x, Off };`
  - `enum class UpscalePlan { Bypass, Neural2xFull, Neural2xLite, Direct1x };`
  - `struct RectU32 { uint32_t x, y, width, height; };`
  - `struct AppConfig { UpscaleProfile profile; UpscaleMode mode; float sharpness; bool preferIntelAdapter; bool showPerfOverlay; };`
  - `RectU32 ComputeContentRect(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH);`
  - `UpscalePlan SelectUpscalePlan(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, UpscaleMode mode);`

- [ ] **Step 1: Initialize Git repo & create minimal `CMakeLists.txt` + `tests/test_runner.h` + failing `tests/test_config.cpp`**

Initialize git in `C:\Users\gabri\Documents\Xeniphs`. Add `.gitignore` (ignoring `build/`, `*.pdb`, `*.ilk`).
Write `tests/test_config.cpp` asserting:
- `ComputeContentRect(1280, 720, 1920, 1080)` → `{0, 0, 1920, 1080}`
- `ComputeContentRect(960, 720, 1920, 1080)` (4:3 emulator) → `{240, 0, 1440, 1080}` (exact pillarbox)
- `ComputeContentRect(1920, 800, 1920, 1080)` (ultrawide) → `{0, 140, 1920, 800}` (exact letterbox)
- `ComputeContentRect(0, 720, 1920, 1080)` → `{0, 0, 0, 0}` (safe zero-size handling)
- `SelectUpscalePlan(1920, 1080, 1920, 1080, UpscaleMode::Auto)` → `UpscalePlan::Bypass`
- `SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Auto)` → `UpscalePlan::Neural2xFull`
- `SelectUpscalePlan(1600, 900, 1920, 1080, UpscaleMode::Auto)` → `UpscalePlan::Neural2xLite`
- `SelectUpscalePlan(1279, 719, 1920, 1080, UpscaleMode::Auto)` → `UpscalePlan::Neural2xFull`
- `SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Direct1x)` → `UpscalePlan::Direct1x`
- `SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Off)` → `UpscalePlan::Bypass`

- [ ] **Step 2: Configure & build to verify tests fail before implementation**

Run (from VS 2022 `vcvars64.bat` environment):
`cmake -B build -G "Visual Studio 17 2022" -A x64 && cmake --build build --config Release --target xeniphs_tests`
Expected: FAIL (unresolved symbols / missing `config.cpp` implementation).

- [ ] **Step 3: Implement `src/core/config.h` and `src/core/config.cpp`**

Implement `ComputeContentRect` using aspect-preserving integer scaling centered inside `(dstW, dstH)` and `SelectUpscalePlan` using the `2*srcW > 2560 || 2*srcH > 1440` threshold for `Neural2xLite` and `srcW >= dstW && srcH >= dstH` for `Bypass`.

- [ ] **Step 4: Build & run CTest to verify all config tests pass**

Run: `cmake --build build --config Release --target xeniphs_tests && ctest --test-dir build -C Release --output-on-failure`
Expected: PASS (100% tests passed).

- [ ] **Step 5: Commit**

```bash
git add .gitignore CMakeLists.txt src/core/config.h src/core/config.cpp tests/test_runner.h tests/test_config.cpp docs/
git commit -m "feat: scaffold Xeniphs CMake project and core upscale plan/content-rect logic"
```

---

### Task 2: DXGI 1.6 Intel Iris Xe Adapter Selector & D3D12 Compute Context

**Files:**
- Create: `src/gpu/adapter_selector.h`
- Create: `src/gpu/adapter_selector.cpp`
- Create: `src/gpu/d3d12_context.h`
- Create: `src/gpu/d3d12_context.cpp`
- Create: `tests/test_gpu_d3d12.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `AppConfig` from `src/core/config.h`
- Produces:
  - `struct AdapterInfo { std::wstring name; uint32_t vendorId; LUID luid; bool supportsSm62; bool supportsNativeFp16; };`
  - `struct AdapterSelectionResult { Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter; AdapterInfo info; std::string error; };`
  - `AdapterSelectionResult SelectGpuAdapter(bool preferIntel, uint32_t forceVendorId = 0);`
  - `class D3D12Context { public: bool Initialize(IDXGIAdapter1* adapter, std::string& outError); ID3D12Device* Device() const; ID3D12CommandQueue* Queue() const; LUID AdapterLuid() const; void WaitForGpu(); ... };`

- [ ] **Step 1: Write failing GPU tests in `tests/test_gpu_d3d12.cpp`**

Assert:
- `SelectGpuAdapter(true)` succeeds on this machine and returns `info.vendorId == 0x8086` (Intel Iris Xe), `info.supportsSm62 == true`, `info.supportsNativeFp16 == true`.
- `SelectGpuAdapter(false, 0xFFFF)` (impossible vendor ID) returns `adapter == nullptr` and a non-empty diagnostic `error` (no crash, no silent fallback).
- `D3D12Context::Initialize(res.adapter.Get(), err)` succeeds, creates device + direct queue + timestamp query heap, and `WaitForGpu()` completes cleanly.

- [ ] **Step 2: Build to verify failure**

Run: `cmake --build build --config Release --target xeniphs_tests`
Expected: FAIL (missing adapter_selector / d3d12_context).

- [ ] **Step 3: Implement `adapter_selector.h/.cpp` and `d3d12_context.h/.cpp`**

Use `CreateDXGIFactory2`, enumerate with `EnumAdapters1`, skip software WARP adapters (`DXGI_ADAPTER_FLAG_SOFTWARE`), probe `D3D12CreateDevice(..., D3D_FEATURE_LEVEL_12_0)` + `CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL)` (≥ `D3D_SHADER_MODEL_6_2`) + `CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4)` (`Native16BitShaderOpsSupported`). In `D3D12Context`, create command queue, 2-frame allocator ring, SRV/UAV shader-visible descriptor heap, timestamp query heap + readback buffer, and `ID3D12Fence`.

- [ ] **Step 4: Build & run `xeniphs_tests`**

Run: `cmake --build build --config Release --target xeniphs_tests && ctest --test-dir build -C Release --output-on-failure`
Expected: PASS (live Intel Iris Xe D3D12 SM 6.2 FP16 verified on hardware).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/gpu/ tests/test_gpu_d3d12.cpp
git commit -m "feat: add DXGI 1.6 Intel Iris Xe adapter selector and D3D12 compute context"
```

---

### Task 3: Offline FP16 CNN Weight Baker & Binary Loader

**Files:**
- Create: `tools/bake_weights.py`
- Create: `src/pipeline/weight_loader.h`
- Create: `src/pipeline/weight_loader.cpp`
- Create: `tests/test_weights.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `UpscaleProfile` from `src/core/config.h`
- Produces:
  - `.xnw` binary format: 32-byte header (`magic = "XNW1"`, `uint32_t version = 1`, `uint32_t featureChannels` (8 for Full, 4 for Lite), `uint32_t numLayers`, `uint32_t payloadBytes`, reserved) followed by packed IEEE-754 `float16` conv weights + biases.
  - `struct WeightBlob { uint32_t featureChannels; uint32_t numLayers; std::vector<uint16_t> fp16Data; };`
  - `bool LoadWeightBlob(const std::filesystem::path& path, WeightBlob& outBlob, std::string& outError);`
  - Pre-baked asset files generated by `tools/bake_weights.py` into `assets/weights/` (`realistic3d_full.xnw`, `realistic3d_lite.xnw`, `stylized_full.xnw`, `stylized_lite.xnw`).

- [ ] **Step 1: Write failing loader tests in `tests/test_weights.cpp`**

Assert:
- `LoadWeightBlob` rejects missing file and corrupted magic header with clear `outError`.
- `LoadWeightBlob` loads a freshly baked `realistic3d_full.xnw` with `featureChannels == 8`, non-empty `fp16Data`, and exact expected byte size matching `payloadBytes`.
- `LoadWeightBlob` loads `realistic3d_lite.xnw` with `featureChannels == 4`.

- [ ] **Step 2: Run build to verify failure**

Run: `cmake --build build --config Release --target xeniphs_tests`
Expected: FAIL (missing `weight_loader`).

- [ ] **Step 3: Implement `tools/bake_weights.py` and `src/pipeline/weight_loader.h/.cpp`**

`tools/bake_weights.py` supports:
1. Importing open-source FSRCNNX / ArtCNN / CuNNy weights (from `.glsl` / `.json` weight tables) and packing them to FP16 `.xnw`.
2. Generating clean, residual-preserving edge-sharpening/super-resolution default FP16 `.xnw` blobs for both `Realistic3D` and `Stylized` (Full 8-ch and Lite 4-ch) so the pipeline works out of the box and can be upgraded anytime by dropping in community `.glsl` weights.

Run `python tools/bake_weights.py --out assets/weights` to generate the 4 `.xnw` files.

- [ ] **Step 4: Build & run CTest**

Run: `cmake --build build --config Release --target xeniphs_tests && ctest --test-dir build -C Release --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt tools/bake_weights.py assets/weights/ src/pipeline/weight_loader.h src/pipeline/weight_loader.cpp tests/test_weights.cpp
git commit -m "feat: add FP16 CNN weight baker and binary loader"
```

---

### Task 4: HLSL SM 6.2 FP16 Compute Shaders & Upscale Pipeline

**Files:**
- Create: `shaders/preclean.hlsl`
- Create: `shaders/cnn_2x.hlsl`
- Create: `shaders/downscale_cas.hlsl`
- Create: `src/pipeline/upscale_pipeline.h`
- Create: `src/pipeline/upscale_pipeline.cpp`
- Create: `tests/test_upscale_pipeline.cpp`
- Modify: `CMakeLists.txt` (add `dxc.exe -T cs_6_2 -enable-16bit-types -O3` build step compiling `.hlsl` → `.cso`)

**Interfaces:**
- Consumes: `D3D12Context` (`src/gpu/d3d12_context.h`), `WeightBlob` (`src/pipeline/weight_loader.h`), `AppConfig`, `UpscalePlan`, `RectU32`, `ComputeContentRect`, `SelectUpscalePlan` (`src/core/config.h`)
- Produces:
  - `struct PipelineTimings { float precleanMs; float cnnMs; float downscaleCasMs; float totalMs; };`
  - `class UpscalePipeline { public: bool Initialize(D3D12Context& ctx, const std::filesystem::path& shaderDir, const std::filesystem::path& weightsDir, std::string& outError); bool Execute(ID3D12GraphicsCommandList* cmd, ID3D12Resource* srcTex, uint32_t srcW, uint32_t srcH, ID3D12Resource* dstTex, uint32_t dstW, uint32_t dstH, const AppConfig& cfg); PipelineTimings LastTimings() const; };`

- [ ] **Step 1: Write failing GPU compute pipeline tests in `tests/test_upscale_pipeline.cpp`**

Using `D3D12Context` on the live Intel Iris Xe, upload synthetic RGBA8 test patterns and execute `UpscalePipeline::Execute` + readback to assert:
- **720p → 1080p (`Neural2xFull`):** completes without D3D12 error, output is non-black/matches expected edge pattern, and GPU timestamp `LastTimings().totalMs < 8.0f` (averaged over 20 warm iterations).
- **4:3 emulator (`960×720 → 1920×1080`):** pixels at `x = 10` and `x = 1910` (outside `[240, 1680)`) are exact black `(0, 0, 0)`, while center pixels contain scaled content.
- **1080p native (`1920×1080 → 1920×1080`):** takes `Bypass` path (`cnnMs == 0.0f`), output matches input pixels.
- **Odd dimensions (`1279×719 → 1920×1080`) & `900p` (`1600×900 → 1920×1080`):** complete cleanly with zero out-of-bounds corruption and `totalMs < 8.0f`.

- [ ] **Step 2: Build to verify failure**

Run: `cmake --build build --config Release --target xeniphs_tests`
Expected: FAIL (missing shaders / `upscale_pipeline`).

- [ ] **Step 3: Implement SM 6.2 FP16 shaders (`preclean.hlsl`, `cnn_2x.hlsl`, `downscale_cas.hlsl`) and `upscale_pipeline.h/.cpp`**

Key details:
- All shaders use `[numthreads(8, 8, 1)]` and native `float16_t` / `half4` arithmetic, with explicit `if (tid.x >= outW || tid.y >= outH) return;` guards for odd dimensions.
- `cnn_2x.hlsl` uses residual skip connection (bilinear/bicubic base + learned FP16 residual detail) + PixelShuffle 2× so even lightweight weights produce crisp, artifact-free 2× reconstruction without color shifts.
- `downscale_cas.hlsl` maps each 1080p pixel against `contentRect`: writes `(0, 0, 0, 1)` outside `contentRect`; inside `contentRect`, performs 4×4 Catmull-Rom downscale (or direct sample on `Bypass`) followed by anti-ringing CAS controlled by `cfg.sharpness`.
- `UpscalePipeline` allocates intermediate `R16G16B16A16_FLOAT` textures lazily only when `(srcW, srcH, plan)` changes and records D3D12 GPU timestamp queries around each pass.

- [ ] **Step 4: Build & run `xeniphs_tests` (live Iris Xe GPU benchmark + correctness)**

Run: `cmake --build build --config Release --target xeniphs_tests && ctest --test-dir build -C Release --output-on-failure`
Expected: PASS, printing measured Iris Xe GPU timings (`totalMs < 8.0 ms`).

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt shaders/ src/pipeline/upscale_pipeline.h src/pipeline/upscale_pipeline.cpp tests/test_upscale_pipeline.cpp
git commit -m "feat: implement SM 6.2 FP16 neural upscale shaders and D3D12 pipeline"
```

---

### Task 5: Zero-Copy WGC (D3D11) → D3D12 Shared-Handle Window Capture

**Files:**
- Create: `src/capture/wgc_capture.h`
- Create: `src/capture/wgc_capture.cpp`
- Create: `tests/test_wgc_capture.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `D3D12Context` (`src/gpu/d3d12_context.h`)
- Produces:
  - `struct CapturedFrame { ID3D12Resource* resource; uint32_t width; uint32_t height; int64_t qpcTimestamp; bool hasNewFrame; bool targetClosed; };`
  - `class WgcCapture { public: bool Initialize(D3D12Context& ctx, std::string& outError); bool StartCapture(HWND targetHwnd, std::string& outError); void StopCapture(); CapturedFrame AcquireLatestFrame(); };`

- [ ] **Step 1: Write failing capture tests in `tests/test_wgc_capture.cpp`**

Create a hidden/small dummy Win32 test window (`640×360`), paint it a known solid color, start `WgcCapture::StartCapture(hwnd)`:
- Assert `AcquireLatestFrame()` returns `hasNewFrame == true`, `resource != nullptr`, `width > 0`, `height > 0`, `targetClosed == false`.
- Destroy the dummy window and assert `AcquireLatestFrame()` reports `targetClosed == true` cleanly without crashing or throwing.
- Assert `StartCapture(nullptr)` returns `false` with a non-empty `outError`.

- [ ] **Step 2: Build to verify failure**

Run: `cmake --build build --config Release --target xeniphs_tests`
Expected: FAIL (missing `wgc_capture`).

- [ ] **Step 3: Implement `src/capture/wgc_capture.h` and `src/capture/wgc_capture.cpp`**

Bind a minimal `ID3D11Device` to the **exact `LUID` of `D3D12Context::AdapterLuid()`** (Intel Iris Xe). Create `IGraphicsCaptureItemInterop::CreateForWindow`, `Direct3D11CaptureFramePool::CreateFreeThreaded` (1–2 frame pool, `B8G8R8A8UIntNormalized`), disable yellow capture border (`IsBorderRequired(false)` when supported on Windows 11), copy client rect into a shared `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` texture on the Iris Xe, and open that NT handle on `D3D12Context::Device()` via `OpenSharedHandle`. Handle `Closed` event and `0×0` minimized client rects cleanly.

- [ ] **Step 4: Build & run `xeniphs_tests`**

Run: `cmake --build build --config Release --target xeniphs_tests && ctest --test-dir build -C Release --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/capture/ tests/test_wgc_capture.cpp
git commit -m "feat: add zero-copy WGC D3D11-to-D3D12 capture on Intel Iris Xe"
```

---

### Task 6: Click-Through 1080p Flip-Model Overlay Window

**Files:**
- Create: `src/overlay/overlay_window.h`
- Create: `src/overlay/overlay_window.cpp`
- Create: `tests/test_overlay.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `D3D12Context` (`src/gpu/d3d12_context.h`)
- Produces:
  - `class OverlayWindow { public: bool Initialize(D3D12Context& ctx, HINSTANCE hInst, std::string& outError); void Show(); void Hide(); bool IsVisible() const; ID3D12Resource* CurrentBackBuffer() const; uint32_t Width() const; uint32_t Height() const; void Present(bool vsync = true); void Shutdown(); };`

- [ ] **Step 1: Write failing overlay tests in `tests/test_overlay.cpp`**

Assert:
- `OverlayWindow::Initialize` creates a `1920×1080` borderless window with extended styles `WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE` and a valid `DXGI_SWAP_EFFECT_FLIP_DISCARD` swapchain on `D3D12Context::Queue()`.
- `CurrentBackBuffer()` returns a non-null `ID3D12Resource*` with `Width() == 1920 && Height() == 1080`.
- `Show()` / `Hide()` toggle `IsVisible()` cleanly and `Shutdown()` releases all swapchain/backbuffer refs cleanly.

- [ ] **Step 2: Build to verify failure**

Run: `cmake --build build --config Release --target xeniphs_tests`
Expected: FAIL (missing `overlay_window`).

- [ ] **Step 3: Implement `src/overlay/overlay_window.h` and `src/overlay/overlay_window.cpp`**

Create DPI-aware (`SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)`) popup window covering the primary monitor (`1920×1080`), set `SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)`, exclude the overlay itself from WGC capture via `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` (preventing infinite feedback loops!), and create a 2-buffer `IDXGISwapChain3` (`DXGI_SWAP_EFFECT_FLIP_DISCARD`, `DXGI_FORMAT_B8G8R8A8_UNORM`).

- [ ] **Step 4: Build & run `xeniphs_tests`**

Run: `cmake --build build --config Release --target xeniphs_tests && ctest --test-dir build -C Release --output-on-failure`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add CMakeLists.txt src/overlay/ tests/test_overlay.cpp
git commit -m "feat: add click-through 1080p flip-model D3D12 overlay window"
```

---

### Task 7: Global Hotkey (`Ctrl+Alt+S`), Tray Settings UI & End-to-End `xeniphs.exe`

**Files:**
- Create: `src/app/hotkey_tray.h`
- Create: `src/app/hotkey_tray.cpp`
- Create: `src/main.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `AppConfig` (`src/core/config.h`), `SelectGpuAdapter` & `D3D12Context` (`src/gpu/`), `UpscalePipeline` (`src/pipeline/upscale_pipeline.h`), `WgcCapture` (`src/capture/wgc_capture.h`), `OverlayWindow` (`src/overlay/overlay_window.h`)
- Produces:
  - `xeniphs.exe` — runnable Windows application with tray icon, `Ctrl+Alt+S` toggle on focused game window, automatic disengagement on Alt-Tab/window close, lightweight settings dialog (Profile: `3D Realista` / `Estilizado`, Mode: `Auto` / `Neural 2x` / `Direct 1x` / `Off`, Sharpness `0.0–1.0`, Perf HUD toggle), and CLI `--smoke-test` flag for automated end-to-end verification.

- [ ] **Step 1: Implement `src/app/hotkey_tray.h/.cpp` and `src/main.cpp`**

Wire the full loop:
- On `Ctrl+Alt+S`: capture `GetForegroundWindow()` (ignoring desktop/shell/Xeniphs itself), call `WgcCapture::StartCapture(hwnd)` and `OverlayWindow::Show()`.
- Each tick while active: check if target window lost focus or closed → if so, `StopCapture()` + `Hide()`. Otherwise acquire latest WGC frame, record `UpscalePipeline::Execute` into `OverlayWindow::CurrentBackBuffer()`, transition backbuffer `UAV → PRESENT`, execute command list, `Present(true)`, and optionally log/display Iris Xe `totalMs` + FPS.
- Support `--smoke-test` CLI mode: launches, initializes Intel Iris Xe D3D12 + shaders + weights + overlay, runs 10 frames against a self-created 720p window, logs Iris Xe frame time (ms), and exits with code `0`.

- [ ] **Step 2: Build `xeniphs.exe` and run full CTest suite + `--smoke-test`**

Run:
```powershell
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\xeniphs.exe --smoke-test
```
Expected: All unit/GPU tests PASS; `xeniphs.exe --smoke-test` exits `0` with Intel Iris Xe adapter confirmed and GPU frame time `< 8.0 ms`.

- [ ] **Step 3: Commit**

```bash
git add CMakeLists.txt src/app/ src/main.cpp
git commit -m "feat: wire Xeniphs Phase 1 end-to-end app with hotkey, tray UI, and smoke test"
```
