#include "app/frame_pacer.h"
#include "app/main_window.h"
#include "capture/wgc_capture.h"
#include "core/config.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "overlay/overlay_window.h"
#include "pipeline/upscale_pipeline.h"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <windows.h>

using namespace xeniphs;

namespace {

std::filesystem::path GetExeDir() {
    wchar_t buf[MAX_PATH]{};
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return std::filesystem::path(buf).parent_path();
}

bool IsCapturableTarget(HWND hwnd, HWND overlayHwnd, HWND mainHwnd) {
    if (!hwnd || hwnd == overlayHwnd || hwnd == mainHwnd) return false;
    if (hwnd == GetDesktopWindow() || hwnd == GetShellWindow()) return false;
    if (!IsWindowVisible(hwnd) || IsIconic(hwnd)) return false;
    RECT rc{};
    if (!GetClientRect(hwnd, &rc)) return false;
    return (rc.right - rc.left) > 64 && (rc.bottom - rc.top) > 64;
}

std::wstring ModelDisplayName(const AppConfig& cfg, uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH) {
    switch (SelectUpscalePlan(srcW, srcH, dstW, dstH, cfg.mode)) {
        case UpscalePlan::Neural2xFull: return L"FSRCNNX (legado)";
        case UpscalePlan::Hybrid:         return L"Híbrido v2";
        case UpscalePlan::Hybrid2xLowRes: return L"Híbrido v2 + FSRCNNX 2x";
        case UpscalePlan::ArtCnnUltra:
            return (cfg.profile == UpscaleProfile::Stylized) ? L"ArtCNN C4F16 DS Ultra" : L"ArtCNN C4F16 Ultra";
        case UpscalePlan::Neural2xLite: return L"CNN Lite 2x";
        case UpscalePlan::Direct1x:     return L"Direto 1x + CAS";
        case UpscalePlan::Bypass:       return L"Bypass";
    }
    return L"Xeniphs";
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
        return 1;
    }

    float sumMs = 0.0f;
    for (int i = 0; i < 15; ++i) {
        if (!ctx.ResetCommandList()) return 1;
        if (!pipe.Execute(ctx.CommandList(), srcTex.Get(), srcW, srcH,
                          overlay.OutputUavTexture(), overlay.Width(), overlay.Height(), cfg)) {
            ctx.AbortCommandList();
            return 1;
        }
        overlay.CopyOutputToBackBuffer(ctx.CommandList());
        pipe.EndFrame(ctx.CommandList());
        ctx.ExecuteAndWait();
        overlay.Present(false);
        pipe.ResolveTimings();
        if (i >= 5) sumMs += pipe.LastTimings().totalMs;
    }

    const float avgMs = sumMs / 10.0f;
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE* fp = nullptr;
        freopen_s(&fp, "CONOUT$", "w", stdout);
        const PipelineTimings t = pipe.LastTimings();
        std::cout << "[smoke-test] OK — Intel Iris Xe avg total: " << avgMs << " ms (last frame:";
        const std::pair<const char*, float> fields[] = {
            {"preclean", t.precleanMs}, {"cnn", t.cnnMs}, {"fsrcnnx-core", t.fsrcnnxCoreMs},
            {"downscale+cas", t.downscaleCasMs}, {"preAA", t.preAaMs}, {"detail", t.detailMs},
            {"easu+rcas", t.upscaleMs}, {"flow", t.flowMs}, {"temporal", t.temporalMs},
            {"backbuffer-copy", t.backBufferCopyMs}};
        for (const auto& [name, v] : fields) {
            if (v > 0.0f) std::cout << " " << name << "=" << v;
        }
        std::cout << " ms)\n";
    }
    return (avgMs > 0.0f && avgMs < 16.67f) ? 0 : 1;
}

// 60 s of the paced loop over a synthetic 1280x720 source that changes every second vblank (a 30 FPS
// game), with the overlay visible. Passes only with zero missed vblanks.
int RunPacingTest(D3D12Context& ctx, UpscalePipeline& pipe, OverlayWindow& overlay, const AppConfig& cfg,
                  const std::filesystem::path& logPath) {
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
        return 1;
    }

    overlay.Show();
    FramePacer pacer;
    uint64_t vblank = 0;
    bool counting = false;
    float worstGpuMs = 0.0f;
    const auto start = std::chrono::steady_clock::now();
    auto lastSecond = start;
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(62)) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (!overlay.WaitForNextFrame(100)) continue;
        if (!ctx.ResetCommandList()) return 1;
        const bool ran = pacer.OnVblank((vblank++ % 2) == 0);
        if (ran && !pipe.Execute(ctx.CommandList(), srcTex.Get(), srcW, srcH,
                                 overlay.OutputUavTexture(), overlay.Width(), overlay.Height(), cfg)) {
            ctx.AbortCommandList();
            return 1;
        }
        overlay.CopyOutputToBackBuffer(ctx.CommandList());
        if (ran) pipe.EndFrame(ctx.CommandList());
        ctx.Execute();
        overlay.Present(true);
        if (ran) {
            pipe.ResolveTimings();
            worstGpuMs = std::max(worstGpuMs, pipe.LastTimings().totalMs);
        }
        const auto now = std::chrono::steady_clock::now();
        // The first 2 s warm up the swap chain statistics; count the next 60 one-second windows.
        if (now - lastSecond >= std::chrono::seconds(1)) {
            lastSecond = now;
            if (!counting && now - start >= std::chrono::seconds(2)) {
                overlay.ResetMissedVblanks();
                counting = true;
            }
        }
    }
    ctx.WaitForGpu();
    overlay.Hide();
    const int64_t missedTotal = overlay.MissedVblanksSinceReset();

    std::ostringstream line;
    line << "[pacing-test] missed vblanks: " << missedTotal << " over 60 s (pipeline runs " << pacer.PipelineRuns()
         << ", re-presents " << pacer.RePresents() << ", worst GPU total " << worstGpuMs << " ms)\n";
    if (FILE* f = nullptr; _wfopen_s(&f, logPath.c_str(), L"w") == 0 && f) {
        fputs(line.str().c_str(), f);
        fclose(f);
    }
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE* fp = nullptr;
        freopen_s(&fp, "CONOUT$", "w", stdout);
        std::cout << line.str();
    }
    return missedTotal == 0 ? 0 : 1;
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE, PWSTR cmdLine, int) {
    const bool pacingTest = (cmdLine && wcsstr(cmdLine, L"--pacing-test") != nullptr);
    const bool smokeTest = pacingTest || (cmdLine && wcsstr(cmdLine, L"--smoke-test") != nullptr); // headless error handling

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    AppConfig cfg{};
    auto sel = SelectGpuAdapter(cfg.preferIntelAdapter);
    if (!sel.adapter) {
        if (!smokeTest) {
            std::wstring msg = L"Não foi possível inicializar a Intel Iris Xe:\n" +
                               std::wstring(sel.error.begin(), sel.error.end());
            MessageBoxW(nullptr, msg.c_str(), L"Xeniphs — Erro de GPU", MB_ICONERROR);
        }
        return 1;
    }

    D3D12Context ctx;
    std::string err;
    if (!ctx.Initialize(sel.adapter.Get(), err)) {
        if (!smokeTest) {
            MessageBoxA(nullptr, ("Falha ao iniciar D3D12: " + err).c_str(), "Xeniphs", MB_ICONERROR);
        }
        return 1;
    }

    const auto exeDir = GetExeDir();
    UpscalePipeline pipeline;
    if (!pipeline.Initialize(ctx, exeDir / "shaders", exeDir / "assets" / "weights", err)) {
        if (!smokeTest) {
            MessageBoxA(nullptr, ("Falha ao carregar shaders/modelos: " + err).c_str(), "Xeniphs", MB_ICONERROR);
        }
        return 1;
    }

    OverlayWindow overlay;
    if (!overlay.Initialize(ctx, hInst, err)) {
        if (!smokeTest) {
            MessageBoxA(nullptr, ("Falha ao criar overlay: " + err).c_str(), "Xeniphs", MB_ICONERROR);
        }
        return 1;
    }

    if (smokeTest && !pacingTest) {
        return RunSmokeTest(ctx, pipeline, overlay, cfg);
    }
    if (pacingTest) {
        return RunPacingTest(ctx, pipeline, overlay, cfg, exeDir / "pacing-test.log");
    }

    WgcCapture capture;
    if (!capture.Initialize(ctx, err)) {
        MessageBoxA(nullptr, ("Falha ao iniciar WGC: " + err).c_str(), "Xeniphs", MB_ICONERROR);
        return 1;
    }

    bool running = true;
    bool scalingActive = false;
    HWND targetHwnd = nullptr;
    MainWindow mainWin;

    auto stopScaling = [&](const std::wstring& reason) {
        if (!scalingActive) return;
        capture.StopCapture();
        overlay.Hide();
        scalingActive = false;
        targetHwnd = nullptr;
        mainWin.SetScalingState(false, reason);
    };

    auto startScaling = [&]() {
        if (scalingActive) {
            stopScaling(L"Pronto (parado pelo usuário).");
            return;
        }
        HWND fg = GetForegroundWindow();
        if (!IsCapturableTarget(fg, overlay.Hwnd(), mainWin.Hwnd())) {
            mainWin.SetScalingState(false, L"Nenhuma janela de jogo em foco! Clique no jogo durante a contagem.");
            return;
        }
        std::string capErr;
        if (!capture.StartCapture(fg, capErr)) {
            mainWin.SetScalingState(false, L"Erro na captura WGC — tente colocar o jogo em Modo Janela/Sem Bordas.");
            return;
        }
        targetHwnd = fg;
        scalingActive = true;
        mainWin.SetScalingState(true, L"ATIVO — rodando na Intel Iris Xe (Alt-Tab ou Ctrl+Alt+S para parar)");
    };

    if (!mainWin.Initialize(hInst, cfg, sel.info.name, {
            startScaling,
            [&]() { stopScaling(L"Pronto."); },
            [&]() { running = false; }
        }, err)) {
        MessageBoxA(nullptr, ("Falha ao criar interface: " + err).c_str(), "Xeniphs", MB_ICONERROR);
        return 1;
    }

    mainWin.Show();

    auto lastMetricsUpdate = std::chrono::steady_clock::now();
    FramePacer pacer;
    uint32_t lastSrcW = 0, lastSrcH = 0;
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

        HWND fg = GetForegroundWindow();
        if (fg != targetHwnd && fg != overlay.Hwnd()) {
            stopScaling(L"Pausado automaticamente (Alt-Tab).");
            continue;
        }

        // Paced loop: start each frame just after vblank, decoupled from when the game delivers frames.
        if (overlay.IsVisible() && !overlay.WaitForNextFrame(100)) {
            continue;
        }
        // Waits for the previous submission before WGC copies into the shared texture it may still read.
        if (!ctx.ResetCommandList()) {
            continue;
        }
        CapturedFrame frame = capture.AcquireLatestFrame();
        if (frame.targetClosed) {
            ctx.AbortCommandList();
            stopScaling(L"Parado (janela do jogo fechada ou minimizada).");
            continue;
        }
        const bool hasNew = frame.hasNewFrame && frame.resource && frame.width > 0 && frame.height > 0;
        if (!hasNew && !overlay.IsVisible()) {
            ctx.AbortCommandList();
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            continue;
        }
        bool ran = false;
        if (pacer.OnVblank(hasNew)) {
            capture.WaitForCaptureOnQueue(ctx.Queue());
            ran = pipeline.Execute(ctx.CommandList(), frame.resource, frame.width, frame.height,
                                   overlay.OutputUavTexture(), overlay.Width(), overlay.Height(), cfg);
            if (!ran) {
                ctx.AbortCommandList();
                continue;
            }
            lastSrcW = frame.width;
            lastSrcH = frame.height;
        }
        // No new frame: re-present the cached output; nothing is dispatched.
        overlay.CopyOutputToBackBuffer(ctx.CommandList());
        if (ran) {
            pipeline.EndFrame(ctx.CommandList());
        }
        ctx.Execute();
        if (!overlay.IsVisible()) {
            overlay.Show();
        }
        overlay.Present(true);
        if (ran) {
            pipeline.ResolveTimings(); // previous frame's resolved slots (this one is still in flight)
        }

        const auto now = std::chrono::steady_clock::now();
        if (now - lastMetricsUpdate >= std::chrono::milliseconds(500)) {
            lastMetricsUpdate = now;
            mainWin.UpdateLiveMetrics(
                lastSrcW, lastSrcH, overlay.Width(), overlay.Height(), pipeline.LastTimings(),
                overlay.MissedVblanksLastSecond(),
                ModelDisplayName(cfg, lastSrcW, lastSrcH, overlay.Width(), overlay.Height()));
        }
    }

    stopScaling(L"Encerrando...");
    return 0;
}
