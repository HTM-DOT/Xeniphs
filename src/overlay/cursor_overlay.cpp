#include "overlay/cursor_overlay.h"
#include "pipeline/d3d12_util.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <magnification.h>

namespace xeniphs {

using namespace d3d12util;

namespace {

constexpr uint32_t kUploadPitch = kMaxCursorSize * 4; // 256: already D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
constexpr uint32_t kDescSlot = 120;                   // after the hybrid passes (64 + 9 * 6 = 118)

struct CursorConstants {
    uint32_t boxW, boxH, offX, offY;
};

void TransitionIf(ID3D12GraphicsCommandList* cmd, ID3D12Resource* r, D3D12_RESOURCE_STATES from,
                  D3D12_RESOURCE_STATES to) {
    if (from != to) Transition(cmd, r, from, to);
}

} // namespace

POINT MapCursorToOverlay(POINT cursor, const RECT& clientScreen, const RectU32& contentRect) {
    const double cw = std::max<LONG>(1, clientScreen.right - clientScreen.left);
    const double ch = std::max<LONG>(1, clientScreen.bottom - clientScreen.top);
    const double x = contentRect.x + (cursor.x - clientScreen.left + 0.5) * contentRect.width / cw - 0.5;
    const double y = contentRect.y + (cursor.y - clientScreen.top + 0.5) * contentRect.height / ch - 0.5;
    return POINT{static_cast<LONG>(std::lround(x)), static_cast<LONG>(std::lround(y))};
}

bool RasterizeCursor(HCURSOR cursor, CursorImage& out) {
    if (!cursor) return false;
    ICONINFO ii{};
    if (!GetIconInfo(cursor, &ii)) return false;
    BITMAP bm{};
    const bool color = ii.hbmColor != nullptr;
    GetObjectW(color ? ii.hbmColor : ii.hbmMask, sizeof(bm), &bm);
    if (ii.hbmColor) DeleteObject(ii.hbmColor);
    if (ii.hbmMask) DeleteObject(ii.hbmMask);
    const uint32_t w = std::min<uint32_t>(bm.bmWidth, kMaxCursorSize);
    const uint32_t h = std::min<uint32_t>(color ? bm.bmHeight : bm.bmHeight / 2, kMaxCursorSize); // mono: AND+XOR
    if (w == 0 || h == 0) return false;

    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(bi.bmiHeader);
    bi.bmiHeader.biWidth = static_cast<LONG>(w);
    bi.bmiHeader.biHeight = -static_cast<LONG>(h); // top-down
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 32;
    bi.bmiHeader.biCompression = BI_RGB;
    HDC screen = GetDC(nullptr);
    HDC dc = CreateCompatibleDC(screen);
    uint8_t* bits[2] = {nullptr, nullptr};
    HBITMAP dib[2] = {CreateDIBSection(dc, &bi, DIB_RGB_COLORS, reinterpret_cast<void**>(&bits[0]), nullptr, 0),
                      CreateDIBSection(dc, &bi, DIB_RGB_COLORS, reinterpret_cast<void**>(&bits[1]), nullptr, 0)};
    bool ok = dib[0] && dib[1];
    for (int k = 0; ok && k < 2; ++k) { // k = 0: over black, k = 1: over white
        HGDIOBJ old = SelectObject(dc, dib[k]);
        std::memset(bits[k], k ? 0xFF : 0x00, static_cast<size_t>(w) * h * 4);
        ok = DrawIconEx(dc, 0, 0, cursor, static_cast<int>(w), static_cast<int>(h), 0, nullptr, DI_NORMAL) != 0;
        GdiFlush();
        SelectObject(dc, old);
    }
    if (ok) {
        out.width = w;
        out.height = h;
        out.hotspot = POINT{static_cast<LONG>(std::min<DWORD>(ii.xHotspot, w - 1)),
                            static_cast<LONG>(std::min<DWORD>(ii.yHotspot, h - 1))};
        out.rgba.assign(static_cast<size_t>(w) * h * 4, 0);
        for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
            const uint8_t* b = &bits[0][i * 4]; // BGRA
            const uint8_t* wh = &bits[1][i * 4];
            // Over black you see a*c, over white a*c + (1-a): alpha = 1 - (white - black). Inverted (XOR)
            // texels come out with white < black; they clamp to opaque with the over-black color.
            const int diff = ((wh[0] - b[0]) + (wh[1] - b[1]) + (wh[2] - b[2])) / 3;
            const int a = std::clamp(255 - diff, 0, 255);
            uint8_t* o = &out.rgba[i * 4];
            for (int c = 0; c < 3; ++c) o[c] = a ? static_cast<uint8_t>(std::min(255, b[2 - c] * 255 / a)) : 0;
            o[3] = static_cast<uint8_t>(a);
        }
    }
    for (HBITMAP d : dib)
        if (d) DeleteObject(d);
    DeleteDC(dc);
    ReleaseDC(nullptr, screen);
    return ok;
}

void SystemCursorHider::Hide() {
    if (hidden_) return;
    if (!magInit_) magInit_ = MagInitialize() != FALSE;
    if (magInit_) hidden_ = MagShowSystemCursor(FALSE) != FALSE;
}

void SystemCursorHider::Show() {
    if (hidden_) MagShowSystemCursor(TRUE);
    hidden_ = false;
    if (magInit_) MagUninitialize();
    magInit_ = false;
}

bool CursorOverlay::Initialize(D3D12Context& ctx, const std::filesystem::path& shaderDir, std::string& outError) {
    ctx_ = &ctx;
    auto* dev = ctx.Device();
    D3D12_DESCRIPTOR_RANGE srv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE uav{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = sizeof(CursorConstants) / 4;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = {1, &srv};
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable = {1, &uav};
    D3D12_ROOT_SIGNATURE_DESC rs{3, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    Microsoft::WRL::ComPtr<ID3DBlob> blob, errBlob;
    if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errBlob)) ||
        FAILED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rootSig_)))) {
        outError = "CursorOverlay: root signature creation failed";
        return false;
    }
    std::vector<uint8_t> cs;
    if (!LoadFileBytes(shaderDir / "cursor_composite.cso", cs, outError)) return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = rootSig_.Get();
    pd.CS = {cs.data(), cs.size()};
    if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_)))) {
        outError = "CursorOverlay: CreateComputePipelineState failed";
        return false;
    }

    D3D12_HEAP_PROPERTIES def{};
    def.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = kMaxCursorSize;
    td.Height = kMaxCursorSize;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    D3D12_HEAP_PROPERTIES up{};
    up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = static_cast<UINT64>(kUploadPitch) * kMaxCursorSize;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(dev->CreateCommittedResource(&def, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                            nullptr, IID_PPV_ARGS(&cursorTex_))) ||
        FAILED(dev->CreateCommittedResource(&def, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                            IID_PPV_ARGS(&patchSrc_))) ||
        !CreateUavTexture(dev, kMaxCursorSize, kMaxCursorSize, DXGI_FORMAT_R8G8B8A8_UNORM, patchDst_) ||
        FAILED(dev->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                            IID_PPV_ARGS(&upload_))) ||
        FAILED(upload_->Map(0, nullptr, reinterpret_cast<void**>(&uploadPtr_)))) {
        outError = "CursorOverlay: resource creation failed";
        return false;
    }
    return true;
}

void CursorOverlay::Shutdown() {
    Release();
    if (upload_ && uploadPtr_) upload_->Unmap(0, nullptr);
    uploadPtr_ = nullptr;
    upload_.Reset();
    patchDst_.Reset();
    patchSrc_.Reset();
    cursorTex_.Reset();
    pso_.Reset();
    rootSig_.Reset();
    uploaded_.clear();
    lastCursor_ = nullptr;
    ctx_ = nullptr;
}

void CursorOverlay::Record(ID3D12GraphicsCommandList* cmd, ID3D12Resource* outputTex, D3D12_RESOURCE_STATES outputState,
                           ID3D12Resource* backBuffer, D3D12_RESOURCE_STATES backBufferState, uint32_t outW,
                           uint32_t outH, POINT pos, const CursorImage& img) {
    if (!ctx_ || !pso_ || !cmd || !outputTex || !backBuffer || img.width == 0 || img.height == 0 ||
        img.width > kMaxCursorSize || img.height > kMaxCursorSize || img.rgba.size() < size_t(img.width) * img.height * 4)
        return;
    const LONG tx = pos.x - img.hotspot.x, ty = pos.y - img.hotspot.y;
    const LONG x0 = std::max<LONG>(tx, 0), y0 = std::max<LONG>(ty, 0);
    const LONG x1 = std::min<LONG>(tx + LONG(img.width), LONG(outW)), y1 = std::min<LONG>(ty + LONG(img.height), LONG(outH));
    if (x1 <= x0 || y1 <= y0) return;
    const CursorConstants cc{uint32_t(x1 - x0), uint32_t(y1 - y0), uint32_t(x0 - tx), uint32_t(y0 - ty)};
    auto* dev = ctx_->Device();

    if (img.rgba != uploaded_ || img.width != uploadedW_ || img.height != uploadedH_) {
        std::memset(uploadPtr_, 0, size_t(kUploadPitch) * kMaxCursorSize);
        for (uint32_t y = 0; y < img.height; ++y)
            std::memcpy(uploadPtr_ + size_t(y) * kUploadPitch, &img.rgba[size_t(y) * img.width * 4], img.width * 4);
        Transition(cmd, cursorTex_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION dst{cursorTex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION src{upload_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        src.PlacedFootprint.Footprint = {DXGI_FORMAT_R8G8B8A8_UNORM, kMaxCursorSize, kMaxCursorSize, 1, kUploadPitch};
        cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        Transition(cmd, cursorTex_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        uploaded_ = img.rgba;
        uploadedW_ = img.width;
        uploadedH_ = img.height;
    }

    // Background patch from the output (the back buffer cannot be read by a shader).
    TransitionIf(cmd, outputTex, outputState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION pSrc{patchSrc_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    D3D12_TEXTURE_COPY_LOCATION oSrc{outputTex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    const D3D12_BOX box{UINT(x0), UINT(y0), 0, UINT(x1), UINT(y1), 1};
    cmd->CopyTextureRegion(&pSrc, 0, 0, 0, &oSrc, &box);
    TransitionIf(cmd, outputTex, D3D12_RESOURCE_STATE_COPY_SOURCE, outputState);
    Transition(cmd, patchSrc_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    CreateTexture2DSrv(dev, patchSrc_.Get(), ctx_->CpuHandle(kDescSlot));
    CreateTexture2DSrv(dev, cursorTex_.Get(), ctx_->CpuHandle(kDescSlot + 1));
    CreateTexture2DUav(dev, patchDst_.Get(), ctx_->CpuHandle(kDescSlot + 2));
    ID3D12DescriptorHeap* heaps[] = {ctx_->SrvUavHeap()};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(rootSig_.Get());
    cmd->SetPipelineState(pso_.Get());
    cmd->SetComputeRoot32BitConstants(0, 4, &cc, 0);
    cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(kDescSlot));
    cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(kDescSlot + 2));
    cmd->Dispatch((cc.boxW + 7) / 8, (cc.boxH + 7) / 8, 1);

    Transition(cmd, patchDst_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    TransitionIf(cmd, backBuffer, backBufferState, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION bDst{backBuffer, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    D3D12_TEXTURE_COPY_LOCATION dSrc{patchDst_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
    const D3D12_BOX pbox{0, 0, 0, cc.boxW, cc.boxH, 1};
    cmd->CopyTextureRegion(&bDst, UINT(x0), UINT(y0), 0, &dSrc, &pbox);
    TransitionIf(cmd, backBuffer, D3D12_RESOURCE_STATE_COPY_DEST, backBufferState);
    Transition(cmd, patchDst_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(cmd, patchSrc_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
}

bool CursorOverlay::Track(HWND target, uint32_t outW, uint32_t outH, POINT& outPos, const CursorImage*& outImg) {
    RECT client{};
    POINT tl{0, 0};
    if (!target || !GetClientRect(target, &client) || !ClientToScreen(target, &tl) || client.right <= 0 ||
        client.bottom <= 0) {
        Release();
        return false;
    }
    const RECT screen{tl.x, tl.y, tl.x + client.right, tl.y + client.bottom};
    // Re-applied every vblank: Windows drops the clip on focus changes and other apps may replace it.
    ClipCursor(&screen);
    clipped_ = true;
    hider_.Hide();

    CURSORINFO ci{sizeof(ci)};
    if (!GetCursorInfo(&ci) || !(ci.flags & CURSOR_SHOWING) || !ci.hCursor) return false; // game hid it
    if (ci.hCursor != lastCursor_) {
        if (!RasterizeCursor(ci.hCursor, image_)) return false;
        lastCursor_ = ci.hCursor;
    }
    // shortcut: the overlay sits at the primary monitor's origin; a game on another monitor maps wrongly.
    const RectU32 rect = ComputeContentRect(uint32_t(client.right), uint32_t(client.bottom), outW, outH);
    outPos = MapCursorToOverlay(ci.ptScreenPos, screen, rect);
    outImg = &image_;
    return true;
}

void CursorOverlay::Release() {
    if (clipped_) ClipCursor(nullptr);
    clipped_ = false;
    hider_.Show();
}

} // namespace xeniphs
