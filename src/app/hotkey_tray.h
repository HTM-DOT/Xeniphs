#pragma once
#include "core/config.h"
#include <functional>
#include <string>
#include <windows.h>

namespace xeniphs {

class HotkeyTray {
public:
    struct Callbacks {
        std::function<void()> onToggleScaling;
        std::function<void()> onExit;
    };

    ~HotkeyTray() { Shutdown(); }

    bool Initialize(HINSTANCE hInst, AppConfig& config, Callbacks callbacks, std::string& outError);
    void Shutdown();
    void UpdateTooltip(const std::wstring& statusText);
    HWND Hwnd() const { return hwnd_; }

private:
    static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    LRESULT HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    void ShowContextMenu();

    HWND hwnd_ = nullptr;
    AppConfig* config_ = nullptr;
    Callbacks callbacks_{};
    bool trayAdded_ = false;
    bool hotkeyRegistered_ = false;
};

} // namespace xeniphs
