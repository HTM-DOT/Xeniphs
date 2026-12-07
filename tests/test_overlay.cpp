#include "test_runner.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "overlay/overlay_window.h"

using namespace xeniphs;

XN_TEST(OverlayWindow_CreatesClickThrough1080pFlipSwapChain) {
    auto sel = SelectGpuAdapter(true);
    XN_EXPECT(sel.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    OverlayWindow overlay;
    XN_EXPECT(overlay.Initialize(ctx, GetModuleHandleW(nullptr), err));
    XN_EXPECT(err.empty());
    XN_EXPECT(overlay.Hwnd() != nullptr);
    XN_EXPECT(overlay.Width() == 1920 && overlay.Height() == 1080);
    XN_EXPECT(overlay.CurrentBackBuffer() != nullptr);

    const LONG_PTR exStyle = GetWindowLongPtrW(overlay.Hwnd(), GWL_EXSTYLE);
    XN_EXPECT((exStyle & WS_EX_TOPMOST) != 0);
    XN_EXPECT((exStyle & WS_EX_TRANSPARENT) != 0);
    XN_EXPECT((exStyle & WS_EX_LAYERED) != 0);
    XN_EXPECT((exStyle & WS_EX_NOACTIVATE) != 0);

    XN_EXPECT(!overlay.IsVisible());
    overlay.Show();
    XN_EXPECT(overlay.IsVisible());
    overlay.Present(false);
    overlay.Hide();
    XN_EXPECT(!overlay.IsVisible());

    overlay.Shutdown();
    ctx.Shutdown();
}

XN_TEST(OverlayWindow_WaitableSwapChain_PacesPresents) {
    auto sel = SelectGpuAdapter(true);
    XN_EXPECT(sel.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));
    OverlayWindow overlay;
    XN_EXPECT(overlay.Initialize(ctx, GetModuleHandleW(nullptr), err));
    overlay.Show();
    for (int i = 0; i < 10; ++i) {
        XN_EXPECT(overlay.WaitForNextFrame(100));
        XN_EXPECT(ctx.ResetCommandList());
        overlay.CopyOutputToBackBuffer(ctx.CommandList());
        ctx.Execute();
        overlay.Present();
    }
    XN_EXPECT(overlay.MissedVblanksLastSecond() < 1000u);
    overlay.Hide();
    overlay.Shutdown();
    ctx.Shutdown();
}
