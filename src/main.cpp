#include "app/hotkey_tray.h"
#include "capture/wgc_capture.h"
#include "core/config.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "overlay/overlay_window.h"
#include "pipeline/upscale_pipeline.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <windows.h>

using namespace xeniphs;

namespace {

std::filesystem::path GetExeDir() {
    wchar_t buf[MAX_PATH]{};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return std::filesystem::path(buf).parent_path();
}

bool IsCapturableTarget(HWND hwnd, HWND overlayHwnd, HWND trayHwnd) {
    if (!hwnd || hwnd == overlayHwnd || hwnd == trayHwnd) return false;
    if (hwnd == GetDesktopWindow() || hwnd == GetShellWindow()) return false;
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return false;
    RECT rc{};
    if (!GetClientRect(hwnd, &rc)) return false;
    return (rc.right - rc.left) > 64 && (rc.bottom - rc.top) > 64;
}

int RunSmokeTest(D3D12Context& ctx, UpscalePipeline& pipe, OverlayWindow& overlay, const AppConfig& cfg) {
    const uint32_t srcW = 1280, srcH = 720;
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = srcW;
    desc.Height = srcH;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;

    Microsoft::WRL::ComPtr<ID3D12Resource> srcTex;
    if (FAILED(ctx.Device()->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&srcTex)))) {
        std::cerr << "[smoke-test] Failed to allocate synthetic 720p texture\n";
        return 1;
    }

    float sumMs = 0.0f;
    for (int i = 0; i < 15; ++i) {
        if (!ctx.ResetCommandList()) return 1;
        if (!pipe.Execute(ctx.CommandList(), srcTex.Get(), srcW, srcH,
                          overlay.OutputUavTexture(), overlay.Width(), overlay.Height(), cfg)) {
            std::cerr << "[smoke-test] UpscalePipeline::Execute failed\n";
            return 1;
        }
        overlay.CopyOutputToBackBuffer(ctx.CommandList());
        ctx.ExecuteAndWait();
        overlay.Present(false);
        pipe.ResolveTimings();
        if (i >= 5) {
            sumMs += pipe.LastTimings().totalMs;
        }
    }

    const float avgMs = sumMs / 10.0f;
    std::cout << "[smoke-test] OK — Intel Iris Xe FSRCNNX 8-0-4-1 (720p->1440p->1080p) + Overlay Copy avg: "
              << avgMs << " ms (60Hz budget < 16.67 ms)\n";
    return (avgMs > 0.0f && avgMs < 16.67f) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    bool smokeTest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke-test") == 0) {
            smokeTest = true;
        }
    }

    AppConfig cfg{};
    auto sel = SelectGpuAdapter(cfg.preferIntelAdapter);
    if (!sel.adapter) {
        std::cerr << "[Xeniphs] Adapter selection failed: " << sel.error << "\n";
        return 1;
    }
    std::wcout << L"[Xeniphs] Selected GPU: " << sel.info.name
               << L" (SM 6.2=" << sel.info.supportsSm62
               << L", FP16=" << sel.info.supportsNativeFp16 << L")\n";

    D3D12Context ctx;
    std::string err;
    if (!ctx.Initialize(sel.adapter.Get(), err)) {
        std::cerr << "[Xeniphs] D3D12Context init failed: " << err << "\n";
        return 1;
    }

    const auto exeDir = GetExeDir();
    const auto shaderDir = exeDir / "shaders";
    const auto weightsDir = exeDir / "assets" / "weights";

    UpscalePipeline pipeline;
    if (!pipeline.Initialize(ctx, shaderDir, weightsDir, err)) {
        std::cerr << "[Xeniphs] UpscalePipeline init failed: " << err << "\n";
        ctx.Shutdown();
        return 1;
    }

    OverlayWindow overlay;
    if (!overlay.Initialize(ctx, GetModuleHandleW(nullptr), err)) {
        std::cerr << "[Xeniphs] OverlayWindow init failed: " << err << "\n";
        pipeline.Shutdown();
        ctx.Shutdown();
        return 1;
    }

    if (smokeTest) {
        const int rc = RunSmokeTest(ctx, pipeline, overlay, cfg);
        overlay.Shutdown();
        pipeline.Shutdown();
        ctx.Shutdown();
        return rc;
    }

    WgcCapture capture;
    if (!capture.Initialize(ctx, err)) {
        std::cerr << "[Xeniphs] WgcCapture init failed: " << err << "\n";
        overlay.Shutdown();
        pipeline.Shutdown();
        ctx.Shutdown();
        return 1;
    }

    bool running = true;
    bool scalingActive = false;
    HWND targetHwnd = nullptr;

    auto stopScaling = [&]() {
        if (!scalingActive) return;
        capture.StopCapture();
        overlay.Hide();
        scalingActive = false;
        targetHwnd = nullptr;
        std::cout << "[Xeniphs] Scaling OFF\n";
    };

    HotkeyTray tray;
    auto toggleScaling = [&]() {
        if (scalingActive) {
            stopScaling();
            tray.UpdateTooltip(L"Xeniphs (Iris Xe) — Parado (Ctrl+Alt+S)");
            return;
        }
        HWND fg = GetForegroundWindow();
        if (!IsCapturableTarget(fg, overlay.Hwnd(), tray.Hwnd())) {
            std::cerr << "[Xeniphs] Nenhuma janela de jogo em foco para escalar.\n";
            return;
        }
        std::string capErr;
        if (!capture.StartCapture(fg, capErr)) {
            std::cerr << "[Xeniphs] Falha ao iniciar captura WGC: " << capErr << "\n";
            return;
        }
        targetHwnd = fg;
        scalingActive = true;
        tray.UpdateTooltip(L"Xeniphs (Iris Xe) — ATIVO (Ctrl+Alt+S)");
        std::cout << "[Xeniphs] Scaling ON (HWND=" << fg << ")\n";
    };

    if (!tray.Initialize(GetModuleHandleW(nullptr), cfg, {
            toggleScaling,
            [&]() { running = false; }
        }, err)) {
        std::cerr << "[Xeniphs] HotkeyTray init failed: " << err << "\n";
        capture.Shutdown();
        overlay.Shutdown();
        pipeline.Shutdown();
        ctx.Shutdown();
        return 1;
    }

    std::cout << "[Xeniphs] Pronto na bandeja do sistema! Foque seu jogo (janela/borderless) e aperte Ctrl+Alt+S.\n";

    uint64_t frameCounter = 0;
    while (running) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!running) break;

        if (!scalingActive) {
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
            continue;
        }

        // Auto-disengage if user Alt-Tabs away or target closes/minimizes
        HWND fg = GetForegroundWindow();
        if (fg != targetHwnd && fg != overlay.Hwnd() && fg != tray.Hwnd()) {
            stopScaling();
            tray.UpdateTooltip(L"Xeniphs (Iris Xe) — Parado (Alt-Tab)");
            continue;
        }

        CapturedFrame frame = capture.AcquireLatestFrame();
        if (frame.targetClosed) {
            stopScaling();
            tray.UpdateTooltip(L"Xeniphs (Iris Xe) — Parado (Janela fechada)");
            continue;
        }

        if (frame.hasNewFrame && frame.resource && frame.width > 0 && frame.height > 0) {
            capture.WaitForCaptureOnQueue(ctx.Queue());
            if (ctx.ResetCommandList()) {
                if (pipeline.Execute(ctx.CommandList(), frame.resource, frame.width, frame.height,
                                     overlay.OutputUavTexture(), overlay.Width(), overlay.Height(), cfg)) {
                    overlay.CopyOutputToBackBuffer(ctx.CommandList());
                    ctx.ExecuteAndWait();
                    if (!overlay.IsVisible()) {
                        overlay.Show();
                    }
                    overlay.Present(true);
                    pipeline.ResolveTimings();
                    ++frameCounter;
                    if (cfg.showPerfOverlay && (frameCounter % 60 == 0)) {
                        const auto t = pipeline.LastTimings();
                        std::cout << "[Xeniphs Iris Xe] " << frame.width << "x" << frame.height
                                  << " -> " << overlay.Width() << "x" << overlay.Height()
                                  << " | total=" << t.totalMs << "ms (cnn=" << t.cnnMs << "ms)\n";
                    }
                } else {
                    ctx.AbortCommandList();
                }
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
    }

    stopScaling();
    tray.Shutdown();
    capture.Shutdown();
    overlay.Shutdown();
    pipeline.Shutdown();
    ctx.Shutdown();
    return 0;
}
