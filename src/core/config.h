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
};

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
    float sharpness = 0.35f;
    bool preferIntelAdapter = true;
    bool showPerfOverlay = false;
};

RectU32 ComputeContentRect(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH);
UpscalePlan SelectUpscalePlan(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, UpscaleMode mode);

} // namespace xeniphs
