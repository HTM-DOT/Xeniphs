#include "test_runner.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "gpu_test_util.h"
#include "overlay/cursor_overlay.h"
#include <algorithm>

using namespace xeniphs;
using namespace xeniphs::gpu_test;

XN_TEST(Cursor_MapsGameClientToContentRect) {
    const RECT client{100, 50, 1380, 770}; // 1280x720 game client on screen
    const RectU32 full{0, 0, 1920, 1080};
    POINT p = MapCursorToOverlay({100, 50}, client, full);
    XN_EXPECT(p.x == 0 && p.y == 0);
    p = MapCursorToOverlay({740, 410}, client, full); // client center
    XN_EXPECT(p.x == 960 && p.y == 540);
    p = MapCursorToOverlay({1379, 769}, client, full);
    XN_EXPECT(p.x == 1919 && p.y == 1079);

    const RECT client43{0, 0, 1024, 768};
    const RectU32 pillar{240, 0, 1440, 1080};
    p = MapCursorToOverlay({512, 384}, client43, pillar);
    XN_EXPECT(p.x == 960 && p.y == 540);
}

XN_TEST(Cursor_RasterizesSystemArrowWithAlphaAndHotspot) {
    CursorImage img;
    XN_EXPECT(RasterizeCursor(LoadCursorW(nullptr, IDC_ARROW), img));
    XN_EXPECT(img.width >= 16 && img.height >= 16 && img.width <= kMaxCursorSize && img.height <= kMaxCursorSize);
    XN_EXPECT(img.hotspot.x >= 0 && img.hotspot.y >= 0 && img.hotspot.x < static_cast<LONG>(img.width) &&
              img.hotspot.y < static_cast<LONG>(img.height));
    size_t opaque = 0, clear = 0;
    for (size_t i = 3; i < img.rgba.size(); i += 4) {
        opaque += img.rgba[i] == 255;
        clear += img.rgba[i] == 0;
    }
    XN_EXPECT(opaque > 20 && clear > 20);
    // The arrow tip sits at the hotspot.
    bool tipOpaque = false;
    for (int dy = 0; dy < 3; ++dy)
        for (int dx = 0; dx < 3; ++dx) {
            const size_t i = ((img.hotspot.y + dy) * img.width + (img.hotspot.x + dx)) * 4 + 3;
            tipOpaque |= i < img.rgba.size() && img.rgba[i] > 128;
        }
    XN_EXPECT(tipOpaque);
}

XN_TEST(Cursor_CompositesIntoBackBufferOnlyAtCursor) {
    auto sel = SelectGpuAdapter(true);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));
    CursorOverlay cursor;
    XN_EXPECT(cursor.Initialize(ctx, XENIPHS_SHADER_DIR, err));

    // Output = mid gray; the "back buffer" starts as a copy of it (what CopyOutputToBackBuffer does).
    std::vector<uint8_t> gray(1920u * 1080u * 4u, 128);
    auto out = CreateTextureWithUpload(ctx, 1920, 1080, gray);
    auto bb = CreateTextureWithUpload(ctx, 1920, 1080, gray);
    auto bbRead = CreateOutputTexture(ctx, 1920, 1080);

    CursorImage img;
    img.width = img.height = 4;
    img.hotspot = {1, 1};
    img.rgba.assign(4 * 4 * 4, 0);
    for (int i = 0; i < 4; ++i) { // opaque red 2x2 block at (1,1)..(2,2)
        const int x = 1 + (i % 2), y = 1 + (i / 2);
        uint8_t* p = &img.rgba[(y * 4 + x) * 4];
        p[0] = 255;
        p[3] = 255;
    }
    XN_EXPECT(ctx.ResetCommandList());
    cursor.Record(ctx.CommandList(), out.tex.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, bb.tex.Get(),
                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 1920, 1080, POINT{500, 300}, img);
    // Copy bb into a readable texture.
    auto* cmd = ctx.CommandList();
    D3D12_RESOURCE_BARRIER b[2]{};
    b[0].Transition = {bb.tex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE};
    b[1].Transition = {bbRead.tex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST};
    cmd->ResourceBarrier(2, b);
    cmd->CopyResource(bbRead.tex.Get(), bb.tex.Get());
    std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
    std::swap(b[1].Transition.StateBefore, b[1].Transition.StateAfter);
    cmd->ResourceBarrier(2, b);
    ctx.ExecuteAndWait();
    const auto px = ReadbackTexture(ctx, bbRead);

    auto at = [&](int x, int y) { return &px[(static_cast<size_t>(y) * 1920 + x) * 4]; };
    // Hotspot (1,1) lands on (500,300): the red block covers (500..501, 300..301).
    XN_EXPECT(at(500, 300)[0] == 255 && at(500, 300)[1] == 0);
    XN_EXPECT(at(501, 301)[0] == 255 && at(501, 301)[1] == 0);
    // Transparent cursor texels and everything else keep the output.
    XN_EXPECT(at(499, 299)[0] == 128 && at(502, 302)[0] == 128 && at(100, 100)[0] == 128);

    // Partly off-screen at the bottom-right corner: no crash, visible part drawn.
    XN_EXPECT(ctx.ResetCommandList());
    cursor.Record(ctx.CommandList(), out.tex.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, bb.tex.Get(),
                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, 1920, 1080, POINT{1919, 1079}, img);
    ctx.ExecuteAndWait();
    cursor.Shutdown();
    ctx.Shutdown();
}
