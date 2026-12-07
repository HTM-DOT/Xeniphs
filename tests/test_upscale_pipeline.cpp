#include "test_runner.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "pipeline/upscale_pipeline.h"
#include "gpu_test_util.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace xeniphs;

using namespace xeniphs::gpu_test;

XN_TEST(UpscalePipeline_720pTo1080p_AutoHybrid_RunsUnder8msOnIrisXe) {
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
        pipe.EndFrame(ctx.CommandList());
        ctx.ExecuteAndWait();
        pipe.ResolveTimings();
        if (i >= 5) {
            sumMs += pipe.LastTimings().totalMs;
        }
    }
    const float avgMs = sumMs / 10.0f;
    std::cout << "  [Iris Xe 720p->1080p hybrid avg] " << avgMs << " ms"
              << " (preAA=" << pipe.LastTimings().preAaMs
              << "ms, detail=" << pipe.LastTimings().detailMs
              << "ms, upscale=" << pipe.LastTimings().upscaleMs
              << "ms, flow=" << pipe.LastTimings().flowMs
              << "ms, temporal=" << pipe.LastTimings().temporalMs << "ms)\n";
    XN_EXPECT(avgMs > 0.0f && avgMs < 8.0f);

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
    pipe.EndFrame(ctx.CommandList());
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
        pipe.EndFrame(ctx.CommandList());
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
        pipe.EndFrame(ctx.CommandList());
        ctx.ExecuteAndWait();
    }
    {
        cfg.mode = UpscaleMode::Neural2x; // Auto is hybrid at 900p; keep the legacy Lite tier covered
        auto src900 = CreateTextureWithUpload(ctx, 1600, 900, MakeCheckerPattern(1600, 900));
        auto dst = CreateOutputTexture(ctx, 1920, 1080);
        float sumMs = 0.0f;
        for (int i = 0; i < 10; ++i) {
            XN_EXPECT(ctx.ResetCommandList());
            XN_EXPECT(pipe.Execute(ctx.CommandList(), src900.tex.Get(), 1600, 900, dst.tex.Get(), 1920, 1080, cfg));
            pipe.EndFrame(ctx.CommandList());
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
    pipe.EndFrame(ctx.CommandList());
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
        pipe.EndFrame(ctx.CommandList());
        ctx.ExecuteAndWait();

        auto px = ReadbackTexture(ctx, dst);
        // Check flat dark region (20, 150) and flat bright region (280, 30)
        const uint8_t darkVal = px[(150u * 320u + 20u) * 4u];
        const uint8_t brightVal = px[(30u * 320u + 280u) * 4u];
        std::cout << "  [" << label << "] dark=" << int(darkVal) << " (exp ~20), bright=" << int(brightVal) << " (exp ~220)\n";
        XN_EXPECT(darkVal < 40);
        XN_EXPECT(brightVal > 195);
    };

    checkMode(UpscaleMode::Neural2x, "FSRCNNX");
    checkMode(UpscaleMode::ArtCnnUltra, "ArtCNN_C4F16");

    pipe.Shutdown();
    ctx.Shutdown();
}

XN_TEST(UpscalePipeline_M0_FsrcnnxCoreTiming_720pAnd540p) {
    auto sel = SelectGpuAdapter(true);
    XN_EXPECT(sel.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));
    UpscalePipeline pipe;
    XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));
    auto dst = CreateOutputTexture(ctx, 1920, 1080);

    AppConfig cfg{};
    cfg.mode = UpscaleMode::Neural2x;
    auto measure = [&](uint32_t w, uint32_t h, float& avgCore, float& avgTotal) {
        auto src = CreateTextureWithUpload(ctx, w, h, MakeCheckerPattern(w, h));
        float sumCore = 0.0f, sumTotal = 0.0f;
        for (int i = 0; i < 15; ++i) {
            XN_EXPECT(ctx.ResetCommandList());
            XN_EXPECT(pipe.Execute(ctx.CommandList(), src.tex.Get(), w, h, dst.tex.Get(), 1920, 1080, cfg));
            pipe.EndFrame(ctx.CommandList());
            ctx.ExecuteAndWait();
            pipe.ResolveTimings();
            if (i >= 5) {
                sumCore += pipe.LastTimings().fsrcnnxCoreMs;
                sumTotal += pipe.LastTimings().totalMs;
            }
        }
        avgCore = sumCore / 10.0f;
        avgTotal = sumTotal / 10.0f;
    };
    float avgCore720 = 0, avgTotal720 = 0, avgCore540 = 0, avgTotal540 = 0;
    measure(1280, 720, avgCore720, avgTotal720);
    measure(960, 540, avgCore540, avgTotal540);
    std::cout << "[M0] FSRCNNX p0-p6 720p: " << avgCore720 << " ms (path total " << avgTotal720
              << " ms), 540p: " << avgCore540 << " ms (path total " << avgTotal540 << " ms)\n";
    XN_EXPECT(avgCore720 > 0.0f && avgCore720 < avgTotal720);
    XN_EXPECT(avgCore540 > 0.0f && avgCore540 < avgCore720);

    pipe.Shutdown();
    ctx.Shutdown();
}
