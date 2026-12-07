# Xeniphs

Universal Windows neural upscaler (and planned conservative adaptive Frame Generator) running **exclusively on the Intel Iris Xe iGPU** via **Direct3D 12 Compute (Shader Model 6.2 native FP16)** + zero-copy **Windows Graphics Capture (WGC)**, leaving 100% of the discrete GPU (e.g., GTX 1650 4GB) free for the game.

## Architecture

- **Capture (`src/capture/wgc_capture.*`)**: Minimal D3D11 device bound to the Intel Iris Xe LUID captures the focused game window via WGC, crops to the DPI-aware client rect, and synchronizes zero-copy into D3D12 via a shared NT texture handle + cross-API shared `ID3D12Fence`/`ID3D11Fence`.
- **Compute Pipeline (`src/pipeline/upscale_pipeline.*`, `shaders/`)**:
  - **Auto (`FSRCNNX 8-0-4-1`, 60 FPS)**: 7 fused SM 6.2 `float16_t` compute passes (`5×5` feature extraction → 4× `3×3` mapping → `1×1` residual skip → `3×3` sub-pixel conv) + BT.709 chroma merge + Catmull-Rom anti-ringing downscale + CAS (`~7–12 ms` on Intel Iris Xe 96 EUs for `720p → 1440p → 1080p`).
  - **ArtCNN Ultra (`ArtCNN C4F16` / `ArtCNN C4F16_DS`, 30 FPS)**: 7-pass 16-channel `groupshared` SM 6.2 `float16_t` neural SR (`C4F16` for 3D Realistic; `C4F16_DS` for Stylized/Emulators).
  - **Direct 1x / Bypass / Pillarbox**: Aspect-ratio-preserving active content rect (`4:3` emulators, ultrawide, `900p`, `1080p` bypass).
- **Presentation (`src/overlay/overlay_window.*`)**: Borderless, topmost, click-through Flip-Model (`DXGI_SWAP_EFFECT_FLIP_DISCARD`) overlay with `WDA_EXCLUDEFROMCAPTURE`.
- **GUI (`src/app/main_window.*`)**: Native Windows 11 dark-mode GUI with `Escalar (5s)` countdown button, `Ctrl+Alt+S` global hotkey, model/profile/sharpness controls, and live Iris Xe ms telemetry.

## Build & Test (Windows 11 + VS 2022 BuildTools + Windows SDK 10.0.26100.0)

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\xeniphs.exe --smoke-test
```

## Shader Transpilers (`tools/`)

- `tools/transpile_artcnn.py`: Transpiles `Artoriuz/ArtCNN` GLSL (`C4F16`, `C4F16_DS`) → SM 6.2 FP16 HLSL (`shaders/artcnn/`).
- `tools/transpile_fsrcnnx.py`: Transpiles `igv/FSRCNNX_x2_8-0-4-1.glsl` → fused SM 6.2 FP16 HLSL (`shaders/fsrcnnx/`).
- `tools/bake_weights.py`: Packs lightweight FP16 `.xnw` binary weights (`assets/weights/`).

## Docs & Roadmap

- Design Spec: `docs/superpowers/specs/2026-12-06-xeniphs-design.md`
- Phase 1 Plan: `docs/superpowers/plans/2026-12-06-xeniphs-phase1-upscaler.md`
- **Next:** Tune/upgrade neural SR models (e.g., CuNNy / ArtCNN C4F8 / ESRGAN-lite) until upscaling decisively beats Lossless Scaling, then implement Phase 2 (Conservative Adaptive-`t` 60 Hz Frame Generation with border disocclusion & static HUD masks).
