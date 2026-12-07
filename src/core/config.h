#pragma once
#include <cstdint>

namespace xeniphs {

enum class UpscaleProfile : uint32_t {
    Realistic3D = 0,
    Stylized = 1,
};

enum class UpscaleMode : uint32_t {
    Auto = 0,
    Neural2x = 1,
    Direct1x = 2,
    Off = 3,
    ArtCnnUltra = 4,
};

enum class UpscalePlan : uint32_t {
    Bypass = 0,
    Neural2xFull = 1,
    Neural2xLite = 2,
    Direct1x = 3,
    ArtCnnUltra = 4,
    Hybrid = 5,
    Hybrid2xLowRes = 6,
};

inline bool IsHybridPlan(UpscalePlan p) { return p == UpscalePlan::Hybrid || p == UpscalePlan::Hybrid2xLowRes; }

// Phase 1b v2 per-profile stage tuning (spec §4).
struct HybridTuning {
    float edgeThreshold;
    float detailGain;
    float temporalGamma;
    float maxHistoryStatic;
};

// Max source height for the FSRCNNX 2x low-res tier; 0 disables it. Set from the M0 measurement:
// FSRCNNX p0-p6 at 540p = 3.40 ms on Iris Xe > the 3.0 ms that fits the 8.0 ms budget, so disabled.
inline uint32_t kHybrid2xMaxSrcHeight = 0;

struct RectU32 {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    bool operator==(const RectU32&) const = default;
};

struct AppConfig {
    UpscaleProfile profile = UpscaleProfile::Realistic3D;
    UpscaleMode mode = UpscaleMode::Auto;
    float sharpness = 0.35f; // tuned with tools/compare_upscale.py: matches native 1080p sharpness
    bool preferIntelAdapter = true;
    bool showPerfOverlay = false;
};

RectU32 ComputeContentRect(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH);
UpscalePlan SelectUpscalePlan(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, UpscaleMode mode);
HybridTuning TuningFor(UpscaleProfile profile);

} // namespace xeniphs
