#pragma once
// Shared GPU helpers for pipeline tests (moved from test_upscale_pipeline.cpp).
#include "test_runner.h"
#include "gpu/d3d12_context.h"
#include <cmath>
#include <cstring>
#include <vector>

namespace xeniphs::gpu_test {

struct GpuTestTexture {
    Microsoft::WRL::ComPtr<ID3D12Resource> tex;
    Microsoft::WRL::ComPtr<ID3D12Resource> staging;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t rowPitch = 0;
};

inline GpuTestTexture CreateTextureWithUpload(D3D12Context& ctx, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
    GpuTestTexture out;
    out.width = w;
    out.height = h;
    out.rowPitch = (w * 4 + 255) & ~255u;

    D3D12_HEAP_PROPERTIES defHeap{};
    defHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC texDesc{};
    texDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texDesc.Width = w;
    texDesc.Height = h;
    texDesc.DepthOrArraySize = 1;
    texDesc.MipLevels = 1;
    texDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    texDesc.SampleDesc.Count = 1;
    texDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    XN_EXPECT(SUCCEEDED(ctx.Device()->CreateCommittedResource(
        &defHeap, D3D12_HEAP_FLAG_NONE, &texDesc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out.tex))));

    D3D12_HEAP_PROPERTIES upHeap{};
    upHeap.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bufDesc{};
    bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufDesc.Width = static_cast<UINT64>(out.rowPitch) * h;
    bufDesc.Height = 1;
    bufDesc.DepthOrArraySize = 1;
    bufDesc.MipLevels = 1;
    bufDesc.SampleDesc.Count = 1;
    bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    XN_EXPECT(SUCCEEDED(ctx.Device()->CreateCommittedResource(
        &upHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&out.staging))));

    uint8_t* mapped = nullptr;
    XN_EXPECT(SUCCEEDED(out.staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped))));
    for (uint32_t y = 0; y < h; ++y) {
        std::memcpy(mapped + static_cast<size_t>(y) * out.rowPitch, rgba.data() + static_cast<size_t>(y) * w * 4, w * 4);
    }
    out.staging->Unmap(0, nullptr);

    XN_EXPECT(ctx.ResetCommandList());
    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = out.tex.Get();
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = out.staging.Get();
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    srcLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    srcLoc.PlacedFootprint.Footprint.Width = w;
    srcLoc.PlacedFootprint.Footprint.Height = h;
    srcLoc.PlacedFootprint.Footprint.Depth = 1;
    srcLoc.PlacedFootprint.Footprint.RowPitch = out.rowPitch;
    ctx.CommandList()->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = out.tex.Get();
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    ctx.CommandList()->ResourceBarrier(1, &b);
    ctx.ExecuteAndWait();
    return out;
}

inline GpuTestTexture CreateOutputTexture(D3D12Context& ctx, uint32_t w, uint32_t h) {
    GpuTestTexture out;
    out.width = w;
    out.height = h;
    out.rowPitch = (w * 4 + 255) & ~255u;

    D3D12_HEAP_PROPERTIES defHeap{};
    defHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC texDesc{};
    texDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texDesc.Width = w;
    texDesc.Height = h;
    texDesc.DepthOrArraySize = 1;
    texDesc.MipLevels = 1;
    texDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    texDesc.SampleDesc.Count = 1;
    texDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    XN_EXPECT(SUCCEEDED(ctx.Device()->CreateCommittedResource(
        &defHeap, D3D12_HEAP_FLAG_NONE, &texDesc,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out.tex))));

    D3D12_HEAP_PROPERTIES rbHeap{};
    rbHeap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bufDesc{};
    bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufDesc.Width = static_cast<UINT64>(out.rowPitch) * h;
    bufDesc.Height = 1;
    bufDesc.DepthOrArraySize = 1;
    bufDesc.MipLevels = 1;
    bufDesc.SampleDesc.Count = 1;
    bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    XN_EXPECT(SUCCEEDED(ctx.Device()->CreateCommittedResource(
        &rbHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
        D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out.staging))));
    return out;
}

inline std::vector<uint8_t> ReadbackTexture(D3D12Context& ctx, GpuTestTexture& dst) {
    XN_EXPECT(ctx.ResetCommandList());
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = dst.tex.Get();
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    ctx.CommandList()->ResourceBarrier(1, &b);

    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = dst.tex.Get();
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = dst.staging.Get();
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dstLoc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dstLoc.PlacedFootprint.Footprint.Width = dst.width;
    dstLoc.PlacedFootprint.Footprint.Height = dst.height;
    dstLoc.PlacedFootprint.Footprint.Depth = 1;
    dstLoc.PlacedFootprint.Footprint.RowPitch = dst.rowPitch;
    ctx.CommandList()->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    ctx.CommandList()->ResourceBarrier(1, &b);
    ctx.ExecuteAndWait();

    std::vector<uint8_t> out(static_cast<size_t>(dst.width) * dst.height * 4);
    uint8_t* mapped = nullptr;
    XN_EXPECT(SUCCEEDED(dst.staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped))));
    for (uint32_t y = 0; y < dst.height; ++y) {
        std::memcpy(out.data() + static_cast<size_t>(y) * dst.width * 4, mapped + static_cast<size_t>(y) * dst.rowPitch, dst.width * 4);
    }
    dst.staging->Unmap(0, nullptr);
    return out;
}

inline std::vector<uint8_t> MakeCheckerPattern(uint32_t w, uint32_t h) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const bool hi = ((x / 16) + (y / 16)) % 2 == 0;
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            buf[i + 0] = hi ? 210 : 40;
            buf[i + 1] = hi ? 180 : 60;
            buf[i + 2] = hi ? 140 : 90;
            buf[i + 3] = 255;
        }
    }
    return buf;
}


inline float HalfToFloat(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(mant), -24);
    else if (exp == 31) v = mant ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25);
    return sign ? -v : v;
}

// Reads back an FP16 texture (R16_FLOAT, R16G16_FLOAT or R16G16B16A16_FLOAT) as floats,
// channelCount values per pixel. The resource is returned to `current` state.
inline std::vector<float> ReadbackFloat16(D3D12Context& ctx, ID3D12Resource* res, D3D12_RESOURCE_STATES current) {
    const D3D12_RESOURCE_DESC desc = res->GetDesc();
    const uint32_t w = static_cast<uint32_t>(desc.Width), h = desc.Height;
    const uint32_t ch = desc.Format == DXGI_FORMAT_R16_FLOAT ? 1u : (desc.Format == DXGI_FORMAT_R16G16_FLOAT ? 2u : 4u);
    const uint32_t rowPitch = (w * ch * 2 + 255) & ~255u;

    D3D12_HEAP_PROPERTIES rbHeap{};
    rbHeap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC bufDesc{};
    bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufDesc.Width = static_cast<UINT64>(rowPitch) * h;
    bufDesc.Height = 1;
    bufDesc.DepthOrArraySize = 1;
    bufDesc.MipLevels = 1;
    bufDesc.SampleDesc.Count = 1;
    bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    Microsoft::WRL::ComPtr<ID3D12Resource> staging;
    XN_EXPECT(SUCCEEDED(ctx.Device()->CreateCommittedResource(
        &rbHeap, D3D12_HEAP_FLAG_NONE, &bufDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&staging))));

    XN_EXPECT(ctx.ResetCommandList());
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = current;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    ctx.CommandList()->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = res;
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = staging.Get();
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dstLoc.PlacedFootprint.Footprint.Format = desc.Format;
    dstLoc.PlacedFootprint.Footprint.Width = w;
    dstLoc.PlacedFootprint.Footprint.Height = h;
    dstLoc.PlacedFootprint.Footprint.Depth = 1;
    dstLoc.PlacedFootprint.Footprint.RowPitch = rowPitch;
    ctx.CommandList()->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    b.Transition.StateAfter = current;
    ctx.CommandList()->ResourceBarrier(1, &b);
    ctx.ExecuteAndWait();

    std::vector<float> out(static_cast<size_t>(w) * h * ch);
    uint8_t* mapped = nullptr;
    XN_EXPECT(SUCCEEDED(staging->Map(0, nullptr, reinterpret_cast<void**>(&mapped))));
    for (uint32_t y = 0; y < h; ++y) {
        const uint16_t* row = reinterpret_cast<const uint16_t*>(mapped + static_cast<size_t>(y) * rowPitch);
        for (uint32_t i = 0; i < w * ch; ++i) out[static_cast<size_t>(y) * w * ch + i] = HalfToFloat(row[i]);
    }
    staging->Unmap(0, nullptr);
    return out;
}

} // namespace xeniphs::gpu_test
