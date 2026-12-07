# Xeniphs — Design Document

**Date:** 2026-12-06
**Status:** Approved
**Target Project Path:** `C:\Users\gabri\Documents\Xeniphs`

---

## 1. Intent & The Why

The user owns Lossless Scaling but finds it unsatisfactory on their laptop for two specific reasons:
1. **Weak perceived upscaling:** Spatial upscalers (FSR 1, NIS, LS1) going from **720p → 1080p** sharpen 720p aliasing instead of delivering a real perceived jump in image clarity and detail.
2. **Severe Frame Generation artifacts on screen edges:** Going from **30 → 60 FPS** (and fluctuating framerates) in games with camera movement (emulated titles like *Ocarina of Time Remake*, *Breath of the Wild*; native titles like heavily modded *Skyrim*, *Minecraft with shaders*, *GTA*) turns screen edges and moving elements into warped "jelly" artifacts.

This project builds a **personal, universal Windows upscaler + conservative adaptive frame generator** specifically engineered to run on the laptop's **Intel Iris Xe iGPU** (which physically drives the internal 1080p@60Hz display), leaving 100% of the **GTX 1650 (4 GB VRAM)** free for the game.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Universal compatibility:** Works with any windowed or borderless-windowed game/emulator without injecting DLLs into the game process (safe for single-player, emulators, and anti-cheat-sensitive games).
- **Zero GTX 1650 overhead:** All capture, neural upscaling, optical flow, and presentation run explicitly on the **Intel Iris Xe Graphics** adapter.
- **Perceptible Upscaling Quality Jump (Phase 1):** Real neural super-resolution (2x CNN → 1080p supersampled downscale, plus optional direct-to-1080p mode) that beats spatial sharpeners (FSR 1 / LS1) in visual cleanliness, with distinct profiles for **3D Realistic** and **Stylized / Emulator** games.
- **Flexible Resolution & Aspect Ratio Support:**
  - Primary path: **720p → 1080p** (16:9).
  - Arbitrary sub-1080p inputs (e.g., 540p, 900p, DPI-scaled windows) with intermediate-resolution capping / dynamic CNN tiering so Iris Xe frame time stays on budget.
  - **1080p Native Frame-Gen-Only mode** (upscaler bypassed).
  - **Non-16:9 aspect ratios** (e.g., 4:3 emulators) preserved cleanly with pillarbox/letterbox inside the 1080p viewport.
- **Artifact-Controlled Adaptive 60 Hz Frame Generation (Phase 2):** Multi-scale optical flow supporting both locked **30 → 60 FPS** and **fluctuating/uncapped framerates** (e.g., 24–50 FPS → 60 Hz) using adaptive-`t` interpolation, **border disocclusion masking** (scoped to the active content rect), **static HUD/UI protection**, and **extreme-motion/scene-cut fallback** so screen edges never melt into warped artifacts.
- **Real-time 60 Hz performance:** Stay safely within the **16.6 ms** frame budget on the Intel Iris Xe (target **< 8 ms** for Phase 1 upscaling alone, **< 14 ms** combined with Phase 2 FG).

### Non-Goals
- Replacing in-game temporal upscalers (DLSS/FSR 2/3/XeSS) by injecting into game engines or extracting engine motion vectors.
- Supporting exclusive fullscreen games (games must run in Windowed or Borderless Windowed mode).
- Supporting >60 Hz displays, HDR, multi-monitor spanning, or >2x fixed multipliers in v1.
- Training a brand-new neural network from scratch (v1 uses proven, open-source pretrained lightweight CNN weights such as ArtCNN / FSRCNNX / CuNNy converted to HLSL SM 6.2 FP16 compute shaders).

### Anti-Goals
- **Over-sharpened / "plastic / oil-painting" look** that looks worse than native bilinear.
- **Melted/warped screen borders or garbled HUD text** during camera pans in Frame Gen mode.
- **Stealing GPU/VRAM from the GTX 1650**, causing the game's base framerate to drop.
- **Input lag or cursor breakage** that makes games feel sluggish or unclickable.

---

## 3. Hardware & Environment Constraints

Verified directly on the target machine:
- **Device:** Lenovo IdeaPad Gaming 3i (`82MG`)
- **CPU:** Intel Core i7-11370H (4C/8T, up to 3.3 GHz base)
- **iGPU (Display & Compute Target):** Intel Iris Xe Graphics (96 EUs, Tiger Lake, native D3D12 SM 6.2 `float16_t` + wave intrinsics), physically connected to the **1920×1080 @ 60Hz** internal display.
- **dGPU (Game Renderer):** NVIDIA GeForce GTX 1650 (4 GB VRAM, PCIe 3.0 x16, driver `621.40`).
- **RAM:** 16 GB system RAM (shared with Iris Xe).
- **OS:** Windows 11 Home Single Language (Build 26300).
- **Installed Toolchain:** Visual Studio 2022 BuildTools, Windows 11 SDK `10.0.26100.0` (includes `dxc.exe`), CMake, Git, .NET 9 SDK, MSYS2/Clang.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **Option 1: Custom Universal App on Iris Xe (2 Phases)** | Standalone Windows app (WGC + D3D12 compute shaders) pinned to the Intel Iris Xe. Phase 1: 2x Neural CNN upscaling → 1080p supersampling. Phase 2: Conservative adaptive-`t` optical-flow FG with border/HUD masks. | Full control over both upscaling quality and border-artifact mitigation; medium engineering effort; built incrementally so Phase 1 can be visually validated against Lossless Scaling before Phase 2. | **Selected by user** |
| **Option 2: Custom Shaders in Magpie** | Reuse Magpie's window capture/overlay and only author custom HLSL neural shaders for Iris Xe. | Fastest path to better upscaling, but Magpie has no Frame Generation pipeline. | Rejected |
| **Option 3: Hybrid (Custom App + Per-Game Mods)** | Same custom app plus manual per-game temporal upscaler mods. | Best absolute image quality per title, but mixes per-game configuration with building a universal tool. | Rejected |

---

## 5. System Architecture & Decisions

- **GPU Backend:** Direct3D 12 Compute (Shader Model 6.2 native `float16_t` via `dxc`) + minimal D3D11 device on the same Intel Iris Xe LUID for zero-copy WGC shared-handle interop.
- **Explicit Adapter Binding:** Prefer Intel Iris Xe (`vendorId == 0x8086`), with manual override option.
- **Overlay & Input:** Borderless, topmost, click-through (`WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE`) D3D12 Flip-Model (`DXGI_SWAP_EFFECT_FLIP_DISCARD`) overlay on 1080p@60Hz; global hotkey `Ctrl+Alt+S`; aspect-ratio-preserving active content rect (pillarbox/letterbox); tray + settings UI.
- **Phase 1 — Upscaler:** Bypass for 1080p; Pre-clean de-aliasing → 2× FP16 CNN (`FSRCNNX-8-0-4-1` for 3D Realista; `ArtCNN-C4F16`/`CuNNy` for Estilizado) → Catmull-Rom/Hermite downscale into active content rect + anti-ringing CAS; automatic Lite tier for inputs > 720p (e.g., 900p) and optional Direct-1× mode.
- **Phase 2 — Conservative Adaptive-`t` Frame Generation:** 2-frame ring buffer + QPC timestamp PLL for locked 30→60 and fluctuating framerates (auto-bypass > 55 FPS, hold on > 100 ms stall); bidirectional optical flow on luma pyramid capped at ≤ 720p; 4 anti-artifact guards (active-rect border disocclusion mask, Fwd-Bwd consistency & photometric error mask, static HUD/UI mask, scene-cut fallback).

---

## 6. Verification & Success Criteria

- **Phase 1:** Captures 720p/900p/4:3/1080p games rendered on GTX 1650, presents 1080p@60Hz via Iris Xe with `< 8 ms` Iris Xe compute time and zero GTX 1650 FPS drop; visibly cleaner than Lossless Scaling FSR 1 / LS1.
- **Phase 2:** Smooth 60 Hz pacing at 30 FPS and fluctuating 25–50 FPS with `< 14 ms` total Iris Xe time, zero melted screen borders, and intact HUD text.
