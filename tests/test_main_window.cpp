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
    win.UpdateLiveMetrics(1280, 720, 1920, 1080, 7.15f, L"FSRCNNX 8-0-4-1");
    win.SetScalingState(false, L"Pronto");

    win.Shutdown();
    XN_EXPECT(win.Hwnd() == nullptr);
}
