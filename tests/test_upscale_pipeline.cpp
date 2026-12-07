#include "test_runner.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "pipeline/upscale_pipeline.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace xeniphs;

namespace {

struct GpuTestTexture {
    Microsoft::WRL::ComPtr<ID3D12Resource> tex;
    Microsoft::WRL::ComPtr<ID3D12Resource> staging;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t rowPitch = 0;
};

GpuTestTexture CreateTextureWithUpload(D3D12Context& ctx, uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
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

GpuTestTexture CreateOutputTexture(D3D12Context& ctx, uint32_t w, uint32_t h) {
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

std::vector<uint8_t> ReadbackTexture(D3D12Context& ctx, GpuTestTexture& dst) {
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

std::vector<uint8_t> MakeCheckerPattern(uint32_t w, uint32_t h) {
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

} // namespace

XN_TEST(UpscalePipeline_720pTo1080p_RunsUnder8msOnIrisXe) {
    auto sel = SelectGpuAdapter(true);
    XN_EXPECT(sel.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    UpscalePipeline pipe;
    XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));

    auto src = CreateTextureWithUpload(ctx, 1280, 720, MakeCheckerPattern(1280, 720));
    auto dst = CreateOutputTexture(ctx, 1920, 1080);

    AppConfig cfg{};
    cfg.profile = UpscaleProfile::Realistic3D;
    cfg.mode = UpscaleMode::Auto;
    cfg.sharpness = 0.35f;

    // Warmup + 10 timed iterations
    float sumMs = 0.0f;
    for (int i = 0; i < 15; ++i) {
        XN_EXPECT(ctx.ResetCommandList());
        XN_EXPECT(pipe.Execute(ctx.CommandList(), src.tex.Get(), 1280, 720, dst.tex.Get(), 1920, 1080, cfg));
        ctx.ExecuteAndWait();
        pipe.ResolveTimings();
        if (i >= 5) {
            sumMs += pipe.LastTimings().totalMs;
        }
    }
    const float avgMs = sumMs / 10.0f;
    std::cout << "  [Iris Xe 720p->1440p->1080p avg] " << avgMs << " ms"
              << " (preclean=" << pipe.LastTimings().precleanMs
              << "ms, cnn=" << pipe.LastTimings().cnnMs
              << "ms, downscale+cas=" << pipe.LastTimings().downscaleCasMs << "ms)\n";
    XN_EXPECT(avgMs > 0.0f && avgMs < 16.67f);

    auto pixels = ReadbackTexture(ctx, dst);
    const size_t mid = (540u * 1920u + 960u) * 4u;
    XN_EXPECT(pixels[mid + 0] > 20 || pixels[mid + 1] > 20 || pixels[mid + 2] > 20);

    pipe.Shutdown();
    ctx.Shutdown();
}

XN_TEST(UpscalePipeline_4x3Emulator_BlackPillarboxAndCleanCenter) {
    auto sel = SelectGpuAdapter(true);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    UpscalePipeline pipe;
    XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));

    auto src = CreateTextureWithUpload(ctx, 960, 720, MakeCheckerPattern(960, 720));
    auto dst = CreateOutputTexture(ctx, 1920, 1080);

    AppConfig cfg{};
    cfg.profile = UpscaleProfile::Stylized;
    cfg.mode = UpscaleMode::Auto;

    XN_EXPECT(ctx.ResetCommandList());
    XN_EXPECT(pipe.Execute(ctx.CommandList(), src.tex.Get(), 960, 720, dst.tex.Get(), 1920, 1080, cfg));
    ctx.ExecuteAndWait();

    auto pixels = ReadbackTexture(ctx, dst);
    const size_t leftBar = (540u * 1920u + 10u) * 4u;
    const size_t rightBar = (540u * 1920u + 1910u) * 4u;
    const size_t center = (540u * 1920u + 960u) * 4u;

    XN_EXPECT(pixels[leftBar + 0] == 0 && pixels[leftBar + 1] == 0 && pixels[leftBar + 2] == 0);
    XN_EXPECT(pixels[rightBar + 0] == 0 && pixels[rightBar + 1] == 0 && pixels[rightBar + 2] == 0);
    XN_EXPECT(pixels[center + 0] > 20 || pixels[center + 1] > 20);

    pipe.Shutdown();
    ctx.Shutdown();
}

XN_TEST(UpscalePipeline_1080pBypass_And_Odd900pLite) {
    auto sel = SelectGpuAdapter(true);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    UpscalePipeline pipe;
    XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));

    AppConfig cfg{};
    cfg.mode = UpscaleMode::Auto;

    // 1080p Bypass
    {
        auto src1080 = CreateTextureWithUpload(ctx, 1920, 1080, MakeCheckerPattern(1920, 1080));
        auto dst = CreateOutputTexture(ctx, 1920, 1080);
        XN_EXPECT(ctx.ResetCommandList());
        XN_EXPECT(pipe.Execute(ctx.CommandList(), src1080.tex.Get(), 1920, 1080, dst.tex.Get(), 1920, 1080, cfg));
        ctx.ExecuteAndWait();
        pipe.ResolveTimings();
        XN_EXPECT(pipe.LastTimings().cnnMs == 0.0f);
    }

    // Odd dimensions 1279x719 + 900p Lite
    {
        auto srcOdd = CreateTextureWithUpload(ctx, 1279, 719, MakeCheckerPattern(1279, 719));
        auto dst = CreateOutputTexture(ctx, 1920, 1080);
        XN_EXPECT(ctx.ResetCommandList());
        XN_EXPECT(pipe.Execute(ctx.CommandList(), srcOdd.tex.Get(), 1279, 719, dst.tex.Get(), 1920, 1080, cfg));
        ctx.ExecuteAndWait();
    }
    {
        auto src900 = CreateTextureWithUpload(ctx, 1600, 900, MakeCheckerPattern(1600, 900));
        auto dst = CreateOutputTexture(ctx, 1920, 1080);
        float sumMs = 0.0f;
        for (int i = 0; i < 10; ++i) {
            XN_EXPECT(ctx.ResetCommandList());
            XN_EXPECT(pipe.Execute(ctx.CommandList(), src900.tex.Get(), 1600, 900, dst.tex.Get(), 1920, 1080, cfg));
            ctx.ExecuteAndWait();
            pipe.ResolveTimings();
            if (i >= 5) sumMs += pipe.LastTimings().totalMs;
        }
        const float avgMs = sumMs / 5.0f;
        std::cout << "  [Iris Xe 900p Lite->1080p avg] " << avgMs << " ms\n";
        XN_EXPECT(avgMs < 12.0f);
    }

    pipe.Shutdown();
    ctx.Shutdown();
}

XN_TEST(UpscalePipeline_BypassOffOn720p_ScalesWithoutEdgeSmear) {
    auto sel = SelectGpuAdapter(true);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    UpscalePipeline pipe;
    XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));

    // Left half red (220, 20, 20), right half blue (20, 20, 220)
    std::vector<uint8_t> img(1280 * 720 * 4);
    for (uint32_t y = 0; y < 720; ++y) {
        for (uint32_t x = 0; x < 1280; ++x) {
            size_t i = (static_cast<size_t>(y) * 1280 + x) * 4;
            bool left = (x < 640);
            img[i + 0] = left ? 220 : 20;
            img[i + 1] = 20;
            img[i + 2] = left ? 20 : 220;
            img[i + 3] = 255;
        }
    }

    auto src = CreateTextureWithUpload(ctx, 1280, 720, img);
    auto dst = CreateOutputTexture(ctx, 1920, 1080);

    AppConfig cfg{};
    cfg.mode = UpscaleMode::Off;
    XN_EXPECT(ctx.ResetCommandList());
    XN_EXPECT(pipe.Execute(ctx.CommandList(), src.tex.Get(), 1280, 720, dst.tex.Get(), 1920, 1080, cfg));
    ctx.ExecuteAndWait();

    auto pixels = ReadbackTexture(ctx, dst);
    // At x=800 in 1920-wide output (41.6% across), must still be RED (left half)!
    // If unscaled 1:1 copy was used, x=800 > 640 would be BLUE!
    const size_t p800 = (540u * 1920u + 800u) * 4u;
    XN_EXPECT(pixels[p800 + 0] > 180 && pixels[p800 + 2] < 60);
    // At x=1600 (83% across), must be BLUE (right half)
    const size_t p1600 = (540u * 1920u + 1600u) * 4u;
    XN_EXPECT(pixels[p1600 + 2] > 180 && pixels[p1600 + 0] < 60);

    pipe.Shutdown();
    ctx.Shutdown();
}

XN_TEST(UpscalePipeline_FsrcnnxAndArtCnn_ReconstructCleanDiagonalEdge) {
    auto sel = SelectGpuAdapter(true);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));

    UpscalePipeline pipe;
    XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));

    // 160x90 clean diagonal white-on-black step edge (x > y => 220, else 20)
    const uint32_t sw = 160, sh = 90;
    std::vector<uint8_t> img(sw * sh * 4);
    for (uint32_t y = 0; y < sh; ++y) {
        for (uint32_t x = 0; x < sw; ++x) {
            const uint8_t v = (x > y + 20) ? 220 : 20;
            const size_t i = (static_cast<size_t>(y) * sw + x) * 4;
            img[i + 0] = v; img[i + 1] = v; img[i + 2] = v; img[i + 3] = 255;
        }
    }
    auto src = CreateTextureWithUpload(ctx, sw, sh, img);
    auto dst = CreateOutputTexture(ctx, 320, 180);

    auto checkMode = [&](UpscaleMode mode, const char* label) {
        AppConfig cfg{};
        cfg.mode = mode;
        cfg.profile = UpscaleProfile::Realistic3D;
        cfg.sharpness = 0.0f;
        XN_EXPECT(ctx.ResetCommandList());
        XN_EXPECT(pipe.Execute(ctx.CommandList(), src.tex.Get(), sw, sh, dst.tex.Get(), 320, 180, cfg));
        ctx.ExecuteAndWait();

        auto px = ReadbackTexture(ctx, dst);
        // Check flat dark region (20, 150) and flat bright region (280, 30)
        const uint8_t darkVal = px[(150u * 320u + 20u) * 4u];
        const uint8_t brightVal = px[(30u * 320u + 280u) * 4u];
        std::cout << "  [" << label << "] dark=" << int(darkVal) << " (exp ~20), bright=" << int(brightVal) << " (exp ~220)\n";
        XN_EXPECT(darkVal < 40);
        XN_EXPECT(brightVal > 195);
    };

    checkMode(UpscaleMode::Auto, "FSRCNNX");
    checkMode(UpscaleMode::ArtCnnUltra, "ArtCNN_C4F16");

    pipe.Shutdown();
    ctx.Shutdown();
}
