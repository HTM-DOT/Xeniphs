#include "test_runner.h"
#include "core/config.h"

using namespace xeniphs;

XN_TEST(ContentRect_16x9_720p_to_1080p) {
    auto r = ComputeContentRect(1280, 720, 1920, 1080);
    XN_EXPECT((r == RectU32{0, 0, 1920, 1080}));
}

XN_TEST(ContentRect_4x3_Emulator_Pillarbox) {
    auto r = ComputeContentRect(960, 720, 1920, 1080);
    XN_EXPECT((r == RectU32{240, 0, 1440, 1080}));
}

XN_TEST(ContentRect_Ultrawide_Letterbox) {
    auto r = ComputeContentRect(1920, 800, 1920, 1080);
    XN_EXPECT((r == RectU32{0, 140, 1920, 800}));
}

XN_TEST(ContentRect_ZeroDimension_Safe) {
    auto r = ComputeContentRect(0, 720, 1920, 1080);
    XN_EXPECT((r == RectU32{0, 0, 0, 0}));
    auto r2 = ComputeContentRect(1280, 0, 1920, 1080);
    XN_EXPECT((r2 == RectU32{0, 0, 0, 0}));
}

XN_TEST(UpscalePlan_1080p_Auto_Bypass) {
    XN_EXPECT(SelectUpscalePlan(1920, 1080, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Bypass);
}

XN_TEST(UpscalePlan_720p_Auto_Hybrid) {
    XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid);
}

XN_TEST(UpscalePlan_900p_Auto_Hybrid) {
    XN_EXPECT(SelectUpscalePlan(1600, 900, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid);
}

XN_TEST(UpscalePlan_1080pSource_Auto_StillBypass) {
    XN_EXPECT(SelectUpscalePlan(1920, 1080, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Bypass);
}

XN_TEST(UpscalePlan_Neural2x_KeepsLegacyTiers) {
    XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Neural2x) == UpscalePlan::Neural2xFull);
    XN_EXPECT(SelectUpscalePlan(1279, 719, 1920, 1080, UpscaleMode::Neural2x) == UpscalePlan::Neural2xFull);
    XN_EXPECT(SelectUpscalePlan(1600, 900, 1920, 1080, UpscaleMode::Neural2x) == UpscalePlan::Neural2xLite);
}

XN_TEST(UpscalePlan_540p_Hybrid2xOnlyWhenEnabledAndMagnifying) {
    const uint32_t saved = kHybrid2xMaxSrcHeight;
    kHybrid2xMaxSrcHeight = 0;
    XN_EXPECT(SelectUpscalePlan(960, 540, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid);
    kHybrid2xMaxSrcHeight = 540;
    XN_EXPECT(SelectUpscalePlan(960, 540, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid2xLowRes);
    kHybrid2xMaxSrcHeight = 720;
    XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Auto) == UpscalePlan::Hybrid); // 2x would minify
    kHybrid2xMaxSrcHeight = saved;
}

XN_TEST(HybridTuning_ProfilesMatchSpec) {
    const auto r = TuningFor(UpscaleProfile::Realistic3D);
    const auto s = TuningFor(UpscaleProfile::Stylized);
    XN_EXPECT(r.edgeThreshold == 0.08f && s.edgeThreshold == 0.06f);
    XN_EXPECT(r.temporalGamma == 1.0f && s.temporalGamma == 1.25f);
    XN_EXPECT(r.maxHistoryStatic == 0.65f && s.maxHistoryStatic == 0.65f);
}

XN_TEST(UpscalePlan_Direct1x_And_Off) {
    XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Direct1x) == UpscalePlan::Direct1x);
    XN_EXPECT(SelectUpscalePlan(1280, 720, 1920, 1080, UpscaleMode::Off) == UpscalePlan::Bypass);
}
