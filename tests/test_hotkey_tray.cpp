#include "test_runner.h"
#include "app/hotkey_tray.h"

using namespace xeniphs;

XN_TEST(HotkeyTray_InitializesCreatesWindowAndShutsDownCleanly) {
    AppConfig cfg{};
    HotkeyTray tray;
    std::string err;
    XN_EXPECT(tray.Initialize(GetModuleHandleW(nullptr), cfg, {}, err));
    XN_EXPECT(err.empty());
    XN_EXPECT(tray.Hwnd() != nullptr);
    tray.Shutdown();
    XN_EXPECT(tray.Hwnd() == nullptr);
}
