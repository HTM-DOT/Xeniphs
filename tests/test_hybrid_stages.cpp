#include "test_runner.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include "gpu_test_util.h"
#include "pipeline/hybrid_stages.h"
#include "pipeline/upscale_pipeline.h"
#include "app/frame_pacer.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace xeniphs;
using namespace xeniphs::gpu_test;

namespace {

// One GPU context + pipeline running UpscaleMode::Auto (the hybrid path) into a dstW x dstH RGBA8 target.
class HybridFixture {
public:
    explicit HybridFixture(uint32_t dstW = 1920, uint32_t dstH = 1080) : dstW_(dstW), dstH_(dstH) {
        auto sel = SelectGpuAdapter(true);
        XN_EXPECT(sel.adapter != nullptr);
        std::string err;
        XN_EXPECT(ctx.Initialize(sel.adapter.Get(), err));
        XN_EXPECT(pipe.Initialize(ctx, XENIPHS_SHADER_DIR, XENIPHS_SOURCE_DIR "/assets/weights", err));
        dst = CreateOutputTexture(ctx, dstW, dstH);
        cfg.mode = UpscaleMode::Auto;
        cfg.profile = UpscaleProfile::Realistic3D;
        cfg.sharpness = 0.35f;
    }
    ~HybridFixture() {
        pipe.Shutdown();
        ctx.Shutdown();
    }

    // Runs one frame and returns the RGBA8 output.
    std::vector<uint8_t> Run(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
        auto src = CreateTextureWithUpload(ctx, w, h, rgba);
        XN_EXPECT(ctx.ResetCommandList());
        XN_EXPECT(pipe.Execute(ctx.CommandList(), src.tex.Get(), w, h, dst.tex.Get(), dstW_, dstH_, cfg));
        pipe.EndFrame(ctx.CommandList());
        ctx.ExecuteAndWait();
        pipe.ResolveTimings();
        return ReadbackTexture(ctx, dst);
    }

    std::vector<float> Debug(HybridStages::Tex t) {
        ID3D12Resource* res = pipe.Hybrid().Debug(t);
        XN_EXPECT(res != nullptr);
        return ReadbackFloat16(ctx, res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    D3D12Context ctx;
    UpscalePipeline pipe;
    GpuTestTexture dst;
    AppConfig cfg;

private:
    uint32_t dstW_;
    uint32_t dstH_;
};

std::vector<uint8_t> Solid(uint32_t w, uint32_t h, uint8_t v) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 4, v);
    for (size_t i = 3; i < buf.size(); i += 4) buf[i] = 255;
    return buf;
}

void SetPixel(std::vector<uint8_t>& buf, uint32_t w, uint32_t x, uint32_t y, uint8_t v) {
    const size_t i = (static_cast<size_t>(y) * w + x) * 4;
    buf[i] = buf[i + 1] = buf[i + 2] = v;
}

std::vector<uint8_t> Checker1px(uint32_t w, uint32_t h) {
    auto buf = Solid(w, h, 0);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            if ((x + y) % 2 == 0) SetPixel(buf, w, x, y, 255);
    return buf;
}

float Luma8(const std::vector<uint8_t>& px, uint32_t w, uint32_t x, uint32_t y) {
    const size_t i = (static_cast<size_t>(y) * w + x) * 4;
    return (0.2126f * px[i] + 0.7152f * px[i + 1] + 0.0722f * px[i + 2]) / 255.0f;
}

bool AllFiniteUnit(const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f) && f >= 0.0f && f <= 1.0f; });
}

// 5x7 one-pixel-stroke glyphs.
const char* kGlyphE[7] = {"#####", "#....", "#....", "####.", "#....", "#....", "#####"};
const char* kGlyphH[7] = {"#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"};
const char* kGlyphHash[7] = {".#.#.", ".#.#.", "#####", ".#.#.", "#####", ".#.#.", ".#.#."};

struct Px {
    uint32_t x, y;
};

std::vector<Px> DrawGlyphs(std::vector<uint8_t>& buf, uint32_t w, uint32_t ox, uint32_t oy) {
    std::vector<Px> strokes;
    const char** glyphs[3] = {kGlyphE, kGlyphH, kGlyphHash};
    for (uint32_t g = 0; g < 3; ++g)
        for (uint32_t r = 0; r < 7; ++r)
            for (uint32_t c = 0; c < 5; ++c)
                if (glyphs[g][r][c] == '#') {
                    const uint32_t x = ox + g * 9 + c, y = oy + r;
                    SetPixel(buf, w, x, y, 255);
                    strokes.push_back({x, y});
                }
    return strokes;
}

} // namespace

XN_TEST(Hybrid_Fp16Safety_ExtremeInputs) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto impulse = Solid(w, h, 0);
    SetPixel(impulse, w, 640, 360, 255);
    const std::vector<std::vector<uint8_t>> inputs = {Solid(w, h, 0), Solid(w, h, 255), Checker1px(w, h), impulse};
    for (const auto& in : inputs) {
        f.Run(in, w, h);
        XN_EXPECT(AllFiniteUnit(f.Debug(HybridStages::Tex::AaRgba)));
        XN_EXPECT(AllFiniteUnit(f.Debug(HybridStages::Tex::Sharpened)));
    }
}

XN_TEST(Hybrid_ScaleMatrix_ExactRectAndCleanBorders) {
    HybridFixture f;
    const uint32_t sizes[3][2] = {{960, 540}, {1280, 720}, {1600, 900}};
    for (const auto& s : sizes) {
        XN_EXPECT((ComputeContentRect(s[0], s[1], 1920, 1080) == RectU32{0, 0, 1920, 1080}));
        auto out = f.Run(Solid(s[0], s[1], 128), s[0], s[1]);
        XN_EXPECT(Luma8(out, 1920, 0, 0) > 0.3f && Luma8(out, 1920, 1919, 1079) > 0.3f);
    }
    XN_EXPECT((ComputeContentRect(1024, 768, 1920, 1080) == RectU32{240, 0, 1440, 1080}));
    auto out = f.Run(Solid(1024, 768, 128), 1024, 768);
    for (uint32_t y = 0; y < 1080; y += 7) {
        for (uint32_t x = 0; x < 1920; ++x) {
            const size_t i = (static_cast<size_t>(y) * 1920 + x) * 4;
            if (x < 240 || x >= 1680) {
                XN_EXPECT(out[i] == 0 && out[i + 1] == 0 && out[i + 2] == 0);
            }
        }
        XN_EXPECT(Luma8(out, 1920, 240, y) > 0.3f && Luma8(out, 1920, 1679, y) > 0.3f);
    }
}

XN_TEST(Hybrid_TextMask_And_StrokeContrastPreserved) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto img = Solid(w, h, 64);
    const auto strokes = DrawGlyphs(img, w, 600, 300);
    auto out = f.Run(img, w, h);

    const auto aa = f.Debug(HybridStages::Tex::AaRgba);
    for (const auto& p : strokes) {
        XN_EXPECT(aa[(static_cast<size_t>(p.y) * w + p.x) * 4 + 3] > 0.5f);
    }

    const float bg = Luma8(out, 1920, 200, 200);
    const float srcContrast = 1.0f - 64.0f / 255.0f;
    const float scale = 1920.0f / 1280.0f;
    float worst = 1.0f;
    for (const auto& p : strokes) {
        const int cx = static_cast<int>(std::lround((p.x + 0.5f) * scale - 0.5f));
        const int cy = static_cast<int>(std::lround((p.y + 0.5f) * scale - 0.5f));
        float peak = 0.0f;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) peak = std::max(peak, Luma8(out, 1920, cx + dx, cy + dy));
        worst = std::min(worst, (peak - bg) / srcContrast);
    }
    std::cout << "  [text] worst stroke contrast ratio " << worst << "\n";
    XN_EXPECT(worst >= 0.90f);

    // No halo: nothing around the glyphs undershoots the background.
    const int x0 = static_cast<int>(600 * scale) - 4, x1 = static_cast<int>((600 + 27) * scale) + 4;
    const int y0 = static_cast<int>(300 * scale) - 4, y1 = static_cast<int>((300 + 7) * scale) + 4;
    for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) XN_EXPECT(Luma8(out, 1920, x, y) >= bg - 0.02f);
}

XN_TEST(Hybrid_Text_StemsStaySharpAfterUpscale) {
    // Vertical stems of the 'H' glyph (one source px wide) must reach the output with crisp sides:
    // at 1.5x at most two partial-coverage pixels per stem crossing, and full peak contrast.
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto img = Solid(w, h, 64);
    DrawGlyphs(img, w, 600, 300);
    const auto out = f.Run(img, w, h);
    const float bg = Luma8(out, 1920, 200, 200), c = 1.0f - 64.0f / 255.0f;
    const float scale = 1920.0f / 1280.0f;
    uint32_t worstMid = 0;
    float worstPeak = 1.0f;
    for (uint32_t r : {0u, 1u, 5u, 6u}) { // rows where the H has only its two stems
        const int cy = static_cast<int>(std::lround((300 + r + 0.5f) * scale - 0.5f));
        for (uint32_t stemX : {609u, 613u}) {
            const int cx = static_cast<int>(std::lround((stemX + 0.5f) * scale - 0.5f));
            uint32_t mid = 0;
            float peak = 0.0f;
            for (int dx = -2; dx <= 2; ++dx) {
                const float v = (Luma8(out, 1920, cx + dx, cy) - bg) / c;
                mid += v > 0.15f && v < 0.85f;
                peak = std::max(peak, v);
            }
            worstMid = std::max(worstMid, mid);
            worstPeak = std::min(worstPeak, peak);
        }
    }
    std::cout << "  [text] stem partial pixels " << worstMid << ", peak " << worstPeak << "\n";
    XN_EXPECT(worstMid <= 2);
    XN_EXPECT(worstPeak >= 0.97f);
}

XN_TEST(Hybrid_PreAa_StaircaseEdgeUnmaskedAndBlended) {
    // Thick 1:4 staircase (bright above, dark below): the classic jaggy. It is geometry, not text.
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto img = Solid(w, h, 32);
    for (uint32_t x = 400; x < 560; ++x)
        for (uint32_t y = 200; y < 300 + (x - 400) / 4; ++y) SetPixel(img, w, x, y, 224);
    f.Run(img, w, h);
    const auto aa = f.Debug(HybridStages::Tex::AaRgba);

    uint32_t masked = 0, blended = 0, edgePx = 0;
    for (uint32_t x = 404; x < 556; ++x) { // skip the run ends at the region's left/right sides
        const uint32_t yEdge = 300 + (x - 400) / 4; // first dark row
        for (uint32_t y = yEdge - 1; y <= yEdge; ++y) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            const float src = (y < yEdge ? 224.0f : 32.0f) / 255.0f;
            ++edgePx;
            masked += aa[i + 3] > 0.1f;
            blended += std::fabs(aa[i + 1] - src) > 0.02f;
        }
    }
    std::cout << "  [aa] staircase: masked " << masked << "/" << edgePx << ", blended " << blended << "\n";
    XN_EXPECT(masked == 0);
    XN_EXPECT(blended * 2 >= edgePx); // at least half the edge pixels get smoothed
}

XN_TEST(Hybrid_OddAndTinySources_NoOutOfBounds) {
    HybridFixture f;
    const uint32_t sizes[2][2] = {{1279, 719}, {100, 60}};
    for (const auto& s : sizes) {
        const RectU32 r = ComputeContentRect(s[0], s[1], 1920, 1080);
        auto out = f.Run(Solid(s[0], s[1], 128), s[0], s[1]);
        XN_EXPECT(Luma8(out, 1920, r.x + r.width / 2, r.y + r.height / 2) > 0.3f);
        XN_EXPECT(Luma8(out, 1920, r.x, r.y) > 0.3f);
        XN_EXPECT(Luma8(out, 1920, r.x + r.width - 1, r.y + r.height - 1) > 0.3f);
        XN_EXPECT(AllFiniteUnit(f.Debug(HybridStages::Tex::Upscaled)));
    }
}

namespace {

// 1280x720: dark (0.2) left, bright (0.8) right, step at x=640 blurred with [1,2,1]/4 -> 3 px ramp.
std::vector<uint8_t> BlurredStep(uint32_t w, uint32_t h) {
    auto buf = Solid(w, h, 51);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            uint8_t v = x < 639 ? 51 : (x == 639 ? 89 : (x == 640 ? 166 : 204));
            SetPixel(buf, w, x, y, v);
        }
    return buf;
}

} // namespace

XN_TEST(Hybrid_Detail_IncreasesEdgeEnergyWithoutRinging) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    const auto img = BlurredStep(w, h);
    f.Run(img, w, h);
    const auto det = f.Debug(HybridStages::Tex::DetailLuma);
    XN_EXPECT(det.size() == static_cast<size_t>(w) * h);
    if (det.size() != static_cast<size_t>(w) * h) return;

    float srcEnergy = 0.0f, detEnergy = 0.0f, mx = 0.0f, mn = 1.0f;
    for (uint32_t y = 100; y < 620; ++y)
        for (uint32_t x = 630; x < 650; ++x) {
            srcEnergy += std::abs(Luma8(img, w, x + 1, y) - Luma8(img, w, x, y));
            const size_t i = static_cast<size_t>(y) * w + x;
            detEnergy += std::abs(det[i + 1] - det[i]);
            mx = std::max(mx, det[i]);
            mn = std::min(mn, det[i]);
        }
    // Edge band sharpness: energy over the 3 px ramp, not total variation (which is invariant); use max step.
    float srcStep = 0.0f, detStep = 0.0f;
    for (uint32_t x = 630; x < 650; ++x) {
        const size_t i = static_cast<size_t>(360) * w + x;
        srcStep = std::max(srcStep, Luma8(img, w, x + 1, 360) - Luma8(img, w, x, 360));
        detStep = std::max(detStep, det[i + 1] - det[i]);
    }
    std::cout << "  [detail] max step src " << srcStep << " -> detail " << detStep << ", range [" << mn << ", " << mx
              << "], band energy " << srcEnergy << " -> " << detEnergy << "\n";
    XN_EXPECT(detStep > 1.10f * srcStep);
    XN_EXPECT(mx <= 0.8f + 0.01f && mn >= 0.2f - 0.01f);
}

XN_TEST(Hybrid_Detail_Fp16Safety) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto impulse = Solid(w, h, 0);
    SetPixel(impulse, w, 640, 360, 255);
    const std::vector<std::vector<uint8_t>> inputs = {Solid(w, h, 0), Solid(w, h, 255), Checker1px(w, h), impulse};
    for (const auto& in : inputs) {
        f.Run(in, w, h);
        XN_EXPECT(AllFiniteUnit(f.Debug(HybridStages::Tex::DetailLuma)));
    }
}

XN_TEST(Hybrid_2xLowRes_540p_RunsWhenEnabled) {
    const uint32_t saved = kHybrid2xMaxSrcHeight;
    kHybrid2xMaxSrcHeight = 540;
    XN_EXPECT(SelectUpscalePlan(960, 540, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid2xLowRes);
    {
        HybridFixture f;
        XN_EXPECT((ComputeContentRect(960, 540, 1920, 1080) == RectU32{0, 0, 1920, 1080}));
        auto out = f.Run(Solid(960, 540, 128), 960, 540);
        XN_EXPECT(Luma8(out, 1920, 0, 0) > 0.3f && Luma8(out, 1920, 960, 540) > 0.3f &&
                  Luma8(out, 1920, 1919, 1079) > 0.3f);
        XN_EXPECT(AllFiniteUnit(f.Debug(HybridStages::Tex::Upscaled)));
        const float detailMs = f.pipe.LastTimings().detailMs;
        std::cout << "  [2B] 540p FSRCNNX grid stage " << detailMs << " ms\n";
        XN_EXPECT(detailMs > 0.0f); // the FSRCNNX grid ran inside the Stage 2 window
    }
    kHybrid2xMaxSrcHeight = saved;
}

namespace {

// Gray 0.2 / 0.8 half-plane split by the line y = 0.37x + 100.3, box-filtered 4x4 per pixel (sub-pixel edge),
// plus deterministic per-frame noise in {-amp..amp}/255.
std::vector<uint8_t> NoisyEdge(uint32_t w, uint32_t h, uint32_t frame, int amp) {
    std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 4, 255);
    uint32_t lcg = 12345u + frame * 7919u;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            int cover = 0;
            for (int sy = 0; sy < 4; ++sy)
                for (int sx = 0; sx < 4; ++sx)
                    cover += (y + (sy + 0.5f) / 4) > 0.37f * (x + (sx + 0.5f) / 4) + 100.3f;
            lcg = lcg * 1664525u + 1013904223u;
            const int noise = static_cast<int>((lcg >> 24) % (2 * amp + 1)) - amp;
            const int v = std::clamp(51 + (153 * cover) / 16 + noise, 0, 255);
            SetPixel(buf, w, x, y, static_cast<uint8_t>(v));
        }
    return buf;
}

float RmsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double s = 0.0;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (i % 4 == 3) continue;
        const double d = (static_cast<double>(a[i]) - b[i]) / 255.0;
        s += d * d;
        ++n;
    }
    return static_cast<float>(std::sqrt(s / static_cast<double>(n)));
}

std::vector<uint8_t> Bar(uint32_t w, uint32_t h, uint32_t x0, uint32_t width) {
    auto buf = Solid(w, h, 0);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = x0; x < std::min(w, x0 + width); ++x) SetPixel(buf, w, x, y, 255);
    return buf;
}

std::vector<uint8_t> Checker32(uint32_t w, uint32_t h) {
    auto buf = Solid(w, h, 0);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            if (((x / 32) + (y / 32)) % 2 == 0) SetPixel(buf, w, x, y, 255);
    return buf;
}

std::vector<uint8_t> GradientX(uint32_t w, uint32_t h) {
    auto buf = Solid(w, h, 0);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) SetPixel(buf, w, x, y, static_cast<uint8_t>(x * 255 / (w - 1)));
    return buf;
}

uint64_t Checksum(const std::vector<uint8_t>& px) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t b : px) h = (h ^ b) * 1099511628211ull;
    return h;
}

} // namespace

XN_TEST(Hybrid_Temporal_StaticConvergence) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    std::vector<float> rms, hrms;
    std::vector<uint8_t> prev;
    std::vector<float> hprev;
    for (uint32_t i = 0; i < 30; ++i) {
        // +-1/255: at the spec cap alpha = 0.65 an EMA keeps (1-a)*sqrt(2/(1+a)) = 27% of the frame-to-frame
        // noise, so +-2/255 (8-bit rms 0.0080) cannot reach 0.002 under any spec-conformant stabilizer.
        auto out = f.Run(NoisyEdge(w, h, i, 1), w, h);
        auto hist = f.Debug(HybridStages::Tex::History);
        rms.push_back(prev.empty() ? 0.0f : RmsDiff(out, prev));
        double s2 = 0.0;
        for (size_t k = 0; !hprev.empty() && k < hist.size(); ++k)
            if (k % 4 != 3) s2 += (hist[k] - hprev[k]) * (hist[k] - hprev[k]);
        hrms.push_back(static_cast<float>(std::sqrt(s2 / (hist.size() * 0.75))));
        prev = std::move(out);
        hprev = std::move(hist);
    }
    std::cout << "  [static] float history rms f20=" << hrms[20] << " f29=" << hrms[29] << "\n";
    std::cout << "  [static] rms";
    for (uint32_t i = 1; i < 30; i += 3) std::cout << " f" << i << "=" << rms[i];
    std::cout << "\n";
    // Gate on the float history (the exact pre-quantization output): one 8-bit LSB (0.0039) exceeds 0.002.
    for (uint32_t i = 3; i <= 20; ++i) XN_EXPECT(hrms[i] <= hrms[i - 1] + 1e-4f);
    for (uint32_t i = 20; i < 30; ++i) XN_EXPECT(hrms[i] < 0.002f);
}

XN_TEST(Hybrid_Temporal_StaticDetailIsNotSoftened) {
    // A static, detailed (non-text) scene: the converged output must match frame 1, which has no history.
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto img = Solid(w, h, 128);
    uint32_t seed = 12345u;
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            seed = seed * 1664525u + 1013904223u;
            SetPixel(img, w, x, y, static_cast<uint8_t>(96 + (seed >> 24) % 64)); // contrast < text threshold
        }
    const auto first = f.Run(img, w, h);
    std::vector<uint8_t> last;
    for (int i = 0; i < 12; ++i) last = f.Run(img, w, h);
    double sum = 0.0;
    int worst = 0;
    for (size_t i = 0; i < first.size(); i += 4) {
        const int d = std::abs(int(first[i + 1]) - int(last[i + 1]));
        sum += d;
        worst = std::max(worst, d);
    }
    const double mean = sum / (first.size() / 4);
    std::cout << "  [temporal] static detail drift: mean " << mean << "/255, max " << worst << "/255\n";
    XN_EXPECT(mean < 0.25 && worst <= 2);
}

XN_TEST(Hybrid_Temporal_MovingBar_NoGhosting) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    std::vector<uint8_t> out;
    for (uint32_t i = 0; i < 20; ++i) out = f.Run(Bar(w, h, 100 + 8 * i, 16), w, h);
    const uint32_t trail = 100 + 8 * 19;                   // trailing edge (source x) on the last frame
    const uint32_t limitX = (trail - 8) * 1920 / 1280;     // > 8 source px behind it, in output pixels
    uint32_t worst = 0;
    for (uint32_t y = 0; y < 1080; y += 3)
        for (uint32_t x = 0; x < limitX; ++x) {
            const size_t i = (static_cast<size_t>(y) * 1920 + x) * 4;
            worst = std::max<uint32_t>(worst, std::max({out[i], out[i + 1], out[i + 2]}));
        }
    std::cout << "  [bar] worst trail value " << worst << "/255\n";
    XN_EXPECT(worst / 255.0f < 0.005f);
}

XN_TEST(Hybrid_Temporal_SceneCut_InstantReset) {
    const uint32_t w = 1280, h = 720;
    std::vector<uint8_t> cut, fresh;
    {
        HybridFixture f;
        for (int i = 0; i < 10; ++i) f.Run(Checker32(w, h), w, h);
        cut = f.Run(GradientX(w, h), w, h);
    }
    {
        HybridFixture f;
        fresh = f.Run(GradientX(w, h), w, h);
    }
    int worst = 0;
    for (size_t i = 0; i < cut.size(); ++i) worst = std::max(worst, std::abs(int(cut[i]) - int(fresh[i])));
    std::cout << "  [cut] max diff vs fresh " << worst << "/255\n";
    XN_EXPECT(worst / 255.0f < 0.002f);
}

XN_TEST(Hybrid_Flow_Fp16Safety) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    auto impulse = Solid(w, h, 0);
    SetPixel(impulse, w, 640, 360, 255);
    const std::vector<std::vector<uint8_t>> inputs = {Solid(w, h, 0), Solid(w, h, 255), Checker1px(w, h), impulse};
    for (const auto& in : inputs) {
        f.Run(in, w, h);
        f.Run(in, w, h);
        const auto mv = f.Debug(HybridStages::Tex::CoarseMv);
        XN_EXPECT(!mv.empty());
        XN_EXPECT(std::all_of(mv.begin(), mv.end(), [](float v) { return std::isfinite(v) && std::abs(v) <= 16.0f; }));
    }
}

XN_TEST(Hybrid_DuplicateFrames_ZeroTemporalDispatches_BitIdenticalOutput) {
    HybridFixture f;
    FramePacer pacer;
    const uint32_t w = 1280, h = 720;
    std::vector<uint8_t> out;
    if (pacer.OnVblank(true)) out = f.Run(NoisyEdge(w, h, 0, 2), w, h);
    const uint64_t a = Checksum(out);
    const uint32_t dispatches = f.pipe.Hybrid().TemporalDispatchCount();
    XN_EXPECT(dispatches > 0);
    for (int v = 0; v < 5; ++v) {
        if (pacer.OnVblank(false)) out = f.Run(NoisyEdge(w, h, 1, 2), w, h);
    }
    XN_EXPECT(f.pipe.Hybrid().TemporalDispatchCount() == dispatches);
    XN_EXPECT(Checksum(ReadbackTexture(f.ctx, f.dst)) == a);
}

namespace {

std::vector<uint8_t> FreshFirstFrame(const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
    HybridFixture f;
    return f.Run(rgba, w, h);
}

int MaxAbsDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    int worst = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) worst = std::max(worst, std::abs(int(a[i]) - int(b[i])));
    return a.size() == b.size() ? worst : 255;
}

} // namespace

XN_TEST(Hybrid_ResizeMidSession_ReallocatesAndResets) {
    const auto a720 = NoisyEdge(1280, 720, 0, 1);
    const auto a900 = NoisyEdge(1600, 900, 0, 1);
    const auto fresh900 = FreshFirstFrame(a900, 1600, 900);
    const auto fresh720 = FreshFirstFrame(a720, 1280, 720);
    HybridFixture f;
    for (int i = 0; i < 5; ++i) f.Run(NoisyEdge(1280, 720, i, 1), 1280, 720);
    const int d900 = MaxAbsDiff(f.Run(a900, 1600, 900), fresh900);
    const int d720 = MaxAbsDiff(f.Run(a720, 1280, 720), fresh720);
    std::cout << "  [resize] diff vs fresh: 900p " << d900 << "/255, back to 720p " << d720 << "/255\n";
    XN_EXPECT(d900 / 255.0f < 0.002f && d720 / 255.0f < 0.002f);
}

XN_TEST(Hybrid_ModeSwitch_ResetsHistory) {
    // A and B are consecutive noise frames of one scene: far below the scene-cut threshold, so only the
    // mode-switch reset can make B's output match a fresh pipeline's first frame.
    const uint32_t w = 1280, h = 720;
    const auto b = NoisyEdge(w, h, 11, 1);
    const auto fresh = FreshFirstFrame(b, w, h);
    HybridFixture f;
    for (uint32_t i = 0; i < 10; ++i) f.Run(NoisyEdge(w, h, i, 1), w, h);
    f.cfg.mode = UpscaleMode::Direct1x;
    f.Run(NoisyEdge(w, h, 10, 1), w, h);
    f.cfg.mode = UpscaleMode::Auto;
    const int d = MaxAbsDiff(f.Run(b, w, h), fresh);
    std::cout << "  [mode switch] diff vs fresh " << d << "/255\n";
    XN_EXPECT(d / 255.0f < 0.002f);
}

XN_TEST(Hybrid_FastMotionBeyondSearchRadius_NoGhosting) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    std::vector<uint8_t> out;
    for (uint32_t i = 0; i < 20; ++i) out = f.Run(Bar(w, h, 100 + 40 * i, 16), w, h);
    const uint32_t trail = 100 + 40 * 19;
    const uint32_t limitX = (trail - 40) * 1920 / 1280;
    uint32_t worst = 0;
    for (uint32_t y = 0; y < 1080; y += 3)
        for (uint32_t x = 0; x < limitX; ++x) {
            const size_t i = (static_cast<size_t>(y) * 1920 + x) * 4;
            worst = std::max<uint32_t>(worst, std::max({out[i], out[i + 1], out[i + 2]}));
        }
    std::cout << "  [fast bar] worst trail value " << worst << "/255\n";
    XN_EXPECT(worst / 255.0f < 0.005f);
}

XN_TEST(Legacy_AllModesStillRun) {
    HybridFixture f;
    const uint32_t w = 1280, h = 720;
    const auto img = NoisyEdge(w, h, 0, 1);
    struct M {
        UpscaleMode mode;
        UpscaleProfile profile;
    };
    const M modes[] = {{UpscaleMode::Neural2x, UpscaleProfile::Realistic3D},
                       {UpscaleMode::ArtCnnUltra, UpscaleProfile::Realistic3D},
                       {UpscaleMode::ArtCnnUltra, UpscaleProfile::Stylized},
                       {UpscaleMode::Direct1x, UpscaleProfile::Realistic3D},
                       {UpscaleMode::Off, UpscaleProfile::Realistic3D}};
    for (const auto& m : modes) {
        f.cfg.mode = m.mode;
        f.cfg.profile = m.profile;
        const auto out = f.Run(img, w, h);
        // Bright half of the edge (bottom-left region of the source maps to the output's lower left).
        XN_EXPECT(Luma8(out, 1920, 200, 1000) > 0.6f && Luma8(out, 1920, 1700, 100) < 0.4f);
    }
}
