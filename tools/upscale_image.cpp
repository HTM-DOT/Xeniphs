// Headless image upscale for quality comparisons: runs the real pipeline offscreen (no window, no swap chain).
// Usage: xeniphs_upscale_image <in.rgba> <w> <h> <out.rgba> <outW> <outH> <auto|neural2x|artcnn> [frames] [dump|-] [sharpness]
// Raw files are tightly packed RGBA8; tools/compare_upscale.py does the PNG conversion.
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "gpu_test_util.h"
#include "pipeline/upscale_pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using namespace xeniphs;
using namespace xeniphs::gpu_test;

int main(int argc, char** argv) {
    if (argc < 8) {
        std::cerr << "usage: xeniphs_upscale_image <in.rgba> <w> <h> <out.rgba> <outW> <outH> <auto|neural2x|artcnn> [frames]\n";
        return 2;
    }
    const uint32_t w = std::stoul(argv[2]), h = std::stoul(argv[3]);
    const uint32_t outW = std::stoul(argv[5]), outH = std::stoul(argv[6]);
    const std::string mode = argv[7];
    const int frames = argc > 8 ? std::stoi(argv[8]) : 1;

    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
    std::ifstream in(argv[1], std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(rgba.data()), static_cast<std::streamsize>(rgba.size()))) {
        std::cerr << "cannot read " << argv[1] << "\n";
        return 1;
    }
    try {
        auto sel = SelectGpuAdapter(true);
        D3D12Context ctx;
        UpscalePipeline pipe;
        std::string err;
        if (!sel.adapter || !ctx.Initialize(sel.adapter.Get(), err) ||
            !pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err)) {
            std::cerr << "init failed: " << err << "\n";
            return 1;
        }
        AppConfig cfg;
        if (argc > 10) cfg.sharpness = std::stof(argv[10]);
        cfg.mode = mode == "neural2x" ? UpscaleMode::Neural2x : mode == "artcnn" ? UpscaleMode::ArtCnnUltra : UpscaleMode::Auto;
        auto src = CreateTextureWithUpload(ctx, w, h, rgba);
        auto dst = CreateOutputTexture(ctx, outW, outH);
        PipelineTimings t{};
        for (int i = 0; i < frames; ++i) {
            if (!ctx.ResetCommandList() ||
                !pipe.Execute(ctx.CommandList(), src.tex.Get(), w, h, dst.tex.Get(), outW, outH, cfg)) {
                std::cerr << "execute failed\n";
                return 1;
            }
            pipe.EndFrame(ctx.CommandList());
            ctx.ExecuteAndWait();
            pipe.ResolveTimings();
            if (i >= frames / 2) { // average the second half (GPU clocks settled)
                const auto& l = pipe.LastTimings();
                const float n = static_cast<float>(frames - frames / 2);
                t.preAaMs += l.preAaMs / n;
                t.upscaleMs += l.upscaleMs / n;
                t.flowMs += l.flowMs / n;
                t.temporalMs += l.temporalMs / n;
                t.totalMs += l.totalMs / n;
            }
        }
        std::cerr << "avg ms: preAA=" << t.preAaMs << " upscale=" << t.upscaleMs << " flow=" << t.flowMs
                  << " temporal=" << t.temporalMs << " total=" << t.totalMs << '\n';
        const auto out = ReadbackTexture(ctx, dst);
        std::ofstream o(argv[4], std::ios::binary);
        o.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        if (argc > 9 && std::string(argv[9]) == "dump" && cfg.mode == UpscaleMode::Auto) {
            // Per-stage outputs as RGBA8 (<out>.aa at source res, .up and .sharp at output res) for ablation.
            const std::pair<const char*, HybridStages::Tex> stages[] = {
                {".aa", HybridStages::Tex::AaRgba}, {".up", HybridStages::Tex::Upscaled}, {".sharp", HybridStages::Tex::Sharpened}};
            for (const auto& [ext, tex] : stages) {
                const auto f = ReadbackFloat16(ctx, pipe.Hybrid().Debug(tex), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                std::vector<uint8_t> b(f.size());
                for (size_t i = 0; i < f.size(); ++i) b[i] = static_cast<uint8_t>(std::lround(std::clamp(f[i], 0.0f, 1.0f) * 255.0f));
                std::ofstream s(std::string(argv[4]) + ext, std::ios::binary);
                s.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
            }
        }
        pipe.Shutdown();
        ctx.Shutdown();
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
