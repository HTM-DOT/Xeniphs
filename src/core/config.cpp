#include "core/config.h"
#include <algorithm>
#include <cmath>

namespace xeniphs {

RectU32 ComputeContentRect(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH) {
    if (srcW == 0 || srcH == 0 || dstW == 0 || dstH == 0) {
        return RectU32{0, 0, 0, 0};
    }

    const double srcAspect = static_cast<double>(srcW) / static_cast<double>(srcH);
    const double dstAspect = static_cast<double>(dstW) / static_cast<double>(dstH);

    uint32_t outW = dstW;
    uint32_t outH = dstH;

    if (srcAspect > dstAspect) {
        // Wider than destination -> letterbox
        outW = dstW;
        outH = static_cast<uint32_t>(std::llround(static_cast<double>(dstW) / srcAspect));
        outH = std::clamp(outH, 1u, dstH);
    } else if (srcAspect < dstAspect) {
        // Taller than destination -> pillarbox
        outH = dstH;
        outW = static_cast<uint32_t>(std::llround(static_cast<double>(dstH) * srcAspect));
        outW = std::clamp(outW, 1u, dstW);
    }

    const uint32_t outX = (dstW - outW) / 2;
    const uint32_t outY = (dstH - outH) / 2;
    return RectU32{outX, outY, outW, outH};
}

UpscalePlan SelectUpscalePlan(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, UpscaleMode mode) {
    if (srcW == 0 || srcH == 0 || dstW == 0 || dstH == 0) {
        return UpscalePlan::Bypass;
    }

    if (mode == UpscaleMode::Off) {
        return UpscalePlan::Bypass;
    }

    if (srcW >= dstW && srcH >= dstH) {
        return UpscalePlan::Bypass;
    }

    if (mode == UpscaleMode::Direct1x) {
        return UpscalePlan::Direct1x;
    }

    if (mode == UpscaleMode::ArtCnnUltra) {
        return UpscalePlan::ArtCnnUltra;
    }

    // Budget guard: 2x intermediate > 2560x1440 (e.g., 1600x900 -> 3200x1800) uses Lite CNN tier
    const bool exceedsFull2xBudget = (srcW * 2 > 2560) || (srcH * 2 > 1440);
    if (mode == UpscaleMode::Neural2x) {
        return exceedsFull2xBudget ? UpscalePlan::Neural2xLite : UpscalePlan::Neural2xFull;
    }

    // Auto: the 2x tier only where 2x still magnifies into the content rect (EASU never minifies).
    const RectU32 rect = ComputeContentRect(srcW, srcH, dstW, dstH);
    if (kHybrid2xMaxSrcHeight > 0 && srcH <= kHybrid2xMaxSrcHeight &&
        srcW * 2 <= rect.width && srcH * 2 <= rect.height) {
        return UpscalePlan::Hybrid2xLowRes;
    }
    return UpscalePlan::Hybrid;
}

HybridTuning TuningFor(UpscaleProfile profile) {
    if (profile == UpscaleProfile::Stylized) {
        return HybridTuning{0.06f, 0.8f, 1.25f, 0.65f};
    }
    return HybridTuning{0.08f, 0.6f, 1.0f, 0.65f};
}

} // namespace xeniphs
