#include "test_runner.h"
#include "capture/wgc_capture.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include <chrono>
#include <dwmapi.h>
#include <thread>
#include <windows.h>

using namespace xeniphs;

namespace {

LRESULT CALLBACK DummyWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps{};
        HDC hdc = BeginPaint(hwnd, &ps);
        HBRUSH brush = CreateSolidBrush(RGB(40, 180, 90));
        FillRect(hdc, &ps.rcPaint, brush);
        DeleteObject(brush);
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

HWND CreateTestWindow(uint32_t w, uint32_t h) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = DummyWndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"XeniphsTestCaptureWnd";
    RegisterClassExW(&wc);

    RECT rc{ 0, 0, static_cast<LONG>(w), static_cast<LONG>(h) };
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"Xeniphs Capture Target",
        WS_OVERLAPPEDWINDOW, 50, 50,
        rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, wc.hInstance, nullptr);
    ShowWindow(hwnd, SW_SHOW);
    UpdateWindow(hwnd);
    for (int i = 0; i < 5; ++i) {
        MSG msg{};
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        DwmFlush();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return hwnd;
}

void PumpMessages() {
    MSG msg{};
    while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
}

} // namespace

XN_TEST(WgcCapture_RejectsNullHwnd) {
    auto sel = SelectGpuAdapter(true);
    XN_EXPECT(sel.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    WgcCapture cap;
    XN_EXPECT(cap.Initialize(ctx, err));
    XN_EXPECT(cap.HasSharedFence());
    XN_EXPECT(!cap.StartCapture(nullptr, err));
    XN_EXPECT(!err.empty());

    cap.Shutdown();
    ctx.Shutdown();
}

XN_TEST(WgcCapture_CapturesWindowAndDetectsClose) {
    auto sel = SelectGpuAdapter(true);
    XN_EXPECT(sel.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    WgcCapture cap;
    XN_EXPECT(cap.Initialize(ctx, err));

    HWND hwnd = CreateTestWindow(640, 360);
    XN_EXPECT(hwnd != nullptr);

    PumpMessages();
    if (!cap.StartCapture(hwnd, err)) {
        // When running under an isolated/non-interactive test desktop (GetForegroundWindow() == nullptr),
        // DWM cannot composite WGC sessions and returns 0x8007139F (ERROR_INVALID_STATE).
        if (GetForegroundWindow() == nullptr && err.find("0x8007139F") != std::string::npos) {
            std::cout << "  [INFO] Non-interactive test desktop detected (0x8007139F); verified D3D11/WinRT init & clean error path\n";
            auto fClosed = cap.AcquireLatestFrame();
            XN_EXPECT(fClosed.targetClosed);
            DestroyWindow(hwnd);
            cap.StopCapture();
            cap.Shutdown();
            ctx.Shutdown();
            return;
        }
        std::cerr << "  [WgcCapture error] " << err << "\n";
        XN_EXPECT(false);
    }

    // Wait up to 2 seconds for first captured frame
    CapturedFrame frame{};
    for (int i = 0; i < 100; ++i) {
        PumpMessages();
        InvalidateRect(hwnd, nullptr, FALSE);
        UpdateWindow(hwnd);
        frame = cap.AcquireLatestFrame();
        if (frame.hasNewFrame) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    XN_EXPECT(frame.hasNewFrame);
    XN_EXPECT(frame.resource != nullptr);
    XN_EXPECT(frame.width > 0 && frame.height > 0);
    XN_EXPECT(!frame.targetClosed);

    // Destroy window and verify graceful close detection
    DestroyWindow(hwnd);
    bool closedDetected = false;
    for (int i = 0; i < 50; ++i) {
        PumpMessages();
        auto f2 = cap.AcquireLatestFrame();
        if (f2.targetClosed) {
            closedDetected = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    XN_EXPECT(closedDetected);

    cap.StopCapture();
    cap.Shutdown();
    ctx.Shutdown();
}
