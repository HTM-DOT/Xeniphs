#include "app/hotkey_tray.h"
#include <shellapi.h>

namespace xeniphs {

namespace {
constexpr UINT WM_TRAYICON = WM_APP + 1;
constexpr int kHotkeyToggleId = 1;

enum MenuId : UINT {
    kCmdToggle = 1001,
    kCmdProfile3D = 1002,
    kCmdProfileStylized = 1003,
    kCmdModeAuto = 1004,
    kCmdModeDirect1x = 1005,
    kCmdModeOff = 1006,
    kCmdModeArtCnnUltra = 1011,
    kCmdSharpLow = 1007,
    kCmdSharpMed = 1008,
    kCmdSharpHigh = 1009,
    kCmdPerfOverlay = 1010,
    kCmdExit = 1099,
};
} // namespace

bool HotkeyTray::Initialize(HINSTANCE hInst, AppConfig& config, Callbacks callbacks, std::string& outError) {
    config_ = &config;
    callbacks_ = std::move(callbacks);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"XeniphsTrayClass";
    RegisterClassExW(&wc);

    hwnd_ = CreateWindowExW(
        0, wc.lpszClassName, L"Xeniphs Tray",
        0, 0, 0, 0, 0,
        HWND_MESSAGE, nullptr, hInst, this);
    if (!hwnd_) {
        outError = "Failed to create hidden tray message window";
        return false;
    }

    hotkeyRegistered_ = (RegisterHotKey(hwnd_, kHotkeyToggleId, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'S') != FALSE);

    NOTIFYICONDATAW nid{};
    nid.cbSize = sizeof(nid);
    nid.hWnd = hwnd_;
    nid.uID = 1;
    nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    nid.uCallbackMessage = WM_TRAYICON;
    nid.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
    wcscpy_s(nid.szTip, L"Xeniphs (Intel Iris Xe) — Ctrl+Alt+S");
    trayAdded_ = (Shell_NotifyIconW(NIM_ADD, &nid) != FALSE);

    return true;
}

void HotkeyTray::Shutdown() {
    if (hwnd_) {
        if (hotkeyRegistered_) {
            UnregisterHotKey(hwnd_, kHotkeyToggleId);
            hotkeyRegistered_ = false;
        }
        if (trayAdded_) {
            NOTIFYICONDATAW nid{};
            nid.cbSize = sizeof(nid);
            nid.hWnd = hwnd_;
            nid.uID = 1;
            Shell_NotifyIconW(NIM_DELETE, &nid);
            trayAdded_ = false;
        }
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
}

void HotkeyTray::UpdateTooltip(const std::wstring& statusText) {
    if (!trayAdded_ || !hwnd_) return;
    NOTIFYICONDATAW nid{};
    nid.cbSize = sizeof(nid);
    nid.hWnd = hwnd_;
    nid.uID = 1;
    nid.uFlags = NIF_TIP;
    wcsncpy_s(nid.szTip, statusText.c_str(), _TRUNCATE);
    Shell_NotifyIconW(NIM_MODIFY, &nid);
}

LRESULT CALLBACK HotkeyTray::WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    HotkeyTray* self = nullptr;
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        self = reinterpret_cast<HotkeyTray*>(cs->lpCreateParams);
        if (self) {
            self->hwnd_ = hwnd;
        }
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<HotkeyTray*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    return self ? self->HandleMessage(hwnd, msg, wParam, lParam) : DefWindowProcW(hwnd, msg, wParam, lParam);
}

void HotkeyTray::ShowContextMenu() {
    if (!config_) return;
    HMENU menu = CreatePopupMenu();
    AppendMenuW(menu, MF_STRING, kCmdToggle, L"Ativar/Desativar Scaling (Ctrl+Alt+S)");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);

    AppendMenuW(menu, MF_STRING | (config_->profile == UpscaleProfile::Realistic3D ? MF_CHECKED : 0),
                kCmdProfile3D, L"Perfil: 3D Realista (Skyrim / GTA / Minecraft)");
    AppendMenuW(menu, MF_STRING | (config_->profile == UpscaleProfile::Stylized ? MF_CHECKED : 0),
                kCmdProfileStylized, L"Perfil: Estilizado / Emulador (BotW / OoT)");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);

    AppendMenuW(menu, MF_STRING | (config_->mode == UpscaleMode::Auto ? MF_CHECKED : 0),
                kCmdModeAuto, L"Modo: Auto — FSRCNNX Neural 2x (60 FPS)");
    AppendMenuW(menu, MF_STRING | (config_->mode == UpscaleMode::ArtCnnUltra ? MF_CHECKED : 0),
                kCmdModeArtCnnUltra, L"Modo: ArtCNN C4F16 Ultra (Ideal p/ 30 FPS)");
    AppendMenuW(menu, MF_STRING | (config_->mode == UpscaleMode::Direct1x ? MF_CHECKED : 0),
                kCmdModeDirect1x, L"Modo: Direto 1x -> 1080p");
    AppendMenuW(menu, MF_STRING | (config_->mode == UpscaleMode::Off ? MF_CHECKED : 0),
                kCmdModeOff, L"Modo: Off (Bypass)");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);

    AppendMenuW(menu, MF_STRING | (config_->sharpness <= 0.25f ? MF_CHECKED : 0), kCmdSharpLow, L"Nitidez: Baixa (0.20)");
    AppendMenuW(menu, MF_STRING | (config_->sharpness > 0.25f && config_->sharpness < 0.50f ? MF_CHECKED : 0), kCmdSharpMed, L"Nitidez: Média (0.35)");
    AppendMenuW(menu, MF_STRING | (config_->sharpness >= 0.50f ? MF_CHECKED : 0), kCmdSharpHigh, L"Nitidez: Alta (0.60)");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);

    AppendMenuW(menu, MF_STRING | (config_->showPerfOverlay ? MF_CHECKED : 0), kCmdPerfOverlay, L"Log de Performance (Iris Xe ms)");
    AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
    AppendMenuW(menu, MF_STRING, kCmdExit, L"Sair do Xeniphs");

    POINT pt{};
    GetCursorPos(&pt);
    SetForegroundWindow(hwnd_);
    TrackPopupMenu(menu, TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, hwnd_, nullptr);
    DestroyMenu(menu);
}

LRESULT HotkeyTray::HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_HOTKEY && wParam == kHotkeyToggleId) {
        if (callbacks_.onToggleScaling) callbacks_.onToggleScaling();
        return 0;
    }
    if (msg == WM_TRAYICON && (LOWORD(lParam) == WM_RBUTTONUP || LOWORD(lParam) == WM_CONTEXTMENU)) {
        ShowContextMenu();
        return 0;
    }
    if (msg == WM_COMMAND && config_) {
        switch (LOWORD(wParam)) {
            case kCmdToggle: if (callbacks_.onToggleScaling) callbacks_.onToggleScaling(); break;
            case kCmdProfile3D: config_->profile = UpscaleProfile::Realistic3D; break;
            case kCmdProfileStylized: config_->profile = UpscaleProfile::Stylized; break;
            case kCmdModeAuto: config_->mode = UpscaleMode::Auto; break;
            case kCmdModeArtCnnUltra: config_->mode = UpscaleMode::ArtCnnUltra; break;
            case kCmdModeDirect1x: config_->mode = UpscaleMode::Direct1x; break;
            case kCmdModeOff: config_->mode = UpscaleMode::Off; break;
            case kCmdSharpLow: config_->sharpness = 0.20f; break;
            case kCmdSharpMed: config_->sharpness = 0.35f; break;
            case kCmdSharpHigh: config_->sharpness = 0.60f; break;
            case kCmdPerfOverlay: config_->showPerfOverlay = !config_->showPerfOverlay; break;
            case kCmdExit: if (callbacks_.onExit) callbacks_.onExit(); break;
            default: break;
        }
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace xeniphs
