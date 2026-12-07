#include "test_runner.h"
#include "app/main_window.h"

using namespace xeniphs;

XN_TEST(MainWindow_CreatesControlsUpdatesConfigAndCountdown) {
    AppConfig cfg{};
    MainWindow win;
    std::string err;
    XN_EXPECT(win.Initialize(GetModuleHandleW(nullptr), cfg, L"Intel(R) Iris(R) Xe Graphics", {}, err));
    XN_EXPECT(err.empty());
    XN_EXPECT(win.Hwnd() != nullptr);

    XN_EXPECT(!win.IsCountingDown());
    win.StartCountdown();
    XN_EXPECT(win.IsCountingDown());
    win.CancelCountdown();
    XN_EXPECT(!win.IsCountingDown());

    win.SetScalingState(true, L"ATIVO");
    PipelineTimings t{};
    t.totalMs = 5.5f;
    t.preAaMs = 0.5f;
    t.upscaleMs = 1.5f;
    win.UpdateLiveMetrics(1280, 720, 1920, 1080, t, 0u, L"Híbrido v2");
    win.SetScalingState(false, L"Pronto");

    win.Shutdown();
    XN_EXPECT(win.Hwnd() == nullptr);
}
