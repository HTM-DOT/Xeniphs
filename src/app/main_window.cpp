#include "app/main_window.h"
#include <commctrl.h>
#include <cstdio>
#include <dwmapi.h>

#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace xeniphs {

namespace {

constexpr int kHotkeyToggleId = 1;
constexpr UINT_PTR kTimerCountdownId = 101;

enum ControlId : int {
    kIdCmbMode = 201,
    kIdCmbProfile = 202,
    kIdSldSharpness = 203,
    kIdCmbDelay = 204,
    kIdBtnScale = 205,
};

constexpr COLORREF kColBg = RGB(24, 24, 28);
constexpr COLORREF kColPanel = RGB(34, 35, 42);
constexpr COLORREF kColText = RGB(240, 242, 248);
constexpr COLORREF kColMuted = RGB(165, 172, 188);
constexpr COLORREF kColAccent = RGB(86, 180, 255);

} // namespace

bool MainWindow::Initialize(HINSTANCE hInst,
                            AppConfig& config,
                            const std::wstring& gpuName,
                            Callbacks callbacks,
                            std::string& outError) {
    config_ = &config;
    gpuName_ = gpuName;
    callbacks_ = std::move(callbacks);

    INITCOMMONCONTROLSEX icc{};
    icc.dwSize = sizeof(icc);
    icc.dwICC = ICC_BAR_CLASSES | ICC_STANDARD_CLASSES;
    InitCommonControlsEx(&icc);

    bgBrush_ = CreateSolidBrush(kColBg);
    panelBrush_ = CreateSolidBrush(kColPanel);
    fontTitle_ = CreateFontW(-22, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                             DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                             CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    fontBold_ = CreateFontW(-14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                            CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
    fontUi_ = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                          DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                          CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = bgBrush_;
    wc.lpszClassName = L"XeniphsMainWindowClass";
    RegisterClassExW(&wc);

    const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT rc{ 0, 0, 460, 500 };
    AdjustWindowRect(&rc, style, FALSE);

    hwnd_ = CreateWindowExW(
        0,
        wc.lpszClassName,
        L"Xeniphs — Intel Iris Xe Upscaler",
        style,
        CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInst, this);

    if (!hwnd_) {
        outError = "Failed to create Xeniphs MainWindow";
        Shutdown();
        return false;
    }

    // Enable native Windows 11 dark titlebar
    BOOL darkMode = TRUE;
    DwmSetWindowAttribute(hwnd_, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &darkMode, sizeof(darkMode));

    CreateControls(hwnd_, hInst);
    hotkeyRegistered_ = (RegisterHotKey(hwnd_, kHotkeyToggleId, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'S') != FALSE);
    return true;
}

void MainWindow::CreateControls(HWND hwnd, HINSTANCE hInst) {
    auto addLabel = [&](const wchar_t* text, int x, int y, int w, int h, HFONT font) -> HWND {
        HWND c = CreateWindowExW(0, L"STATIC", text, WS_CHILD | WS_VISIBLE | SS_LEFT,
                                 x, y, w, h, hwnd, nullptr, hInst, nullptr);
        SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
        return c;
    };

    addLabel(L"XENIPHS", 24, 18, 220, 30, fontTitle_);
    lblGpu_ = addLabel((L"GPU: " + gpuName_).c_str(), 24, 52, 412, 22, fontUi_);

    // Primary Scale button (Lossless Scaling style)
    btnScale_ = CreateWindowExW(
        0, L"BUTTON", L"Escalar (5s)  —  ou Ctrl+Alt+S",
        WS_CHILD | WS_VISIBLE | BS_PUSHBUTTON,
        24, 86, 412, 42, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdBtnScale)), hInst, nullptr);
    SendMessageW(btnScale_, WM_SETFONT, reinterpret_cast<WPARAM>(fontBold_), TRUE);

    // Upscaling Mode
    addLabel(L"Modelo de Upscaling Neural", 24, 146, 260, 20, fontBold_);
    cmbMode_ = CreateWindowExW(
        0, L"COMBOBOX", nullptr,
        WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        24, 170, 412, 160, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdCmbMode)), hInst, nullptr);
    SendMessageW(cmbMode_, WM_SETFONT, reinterpret_cast<WPARAM>(fontUi_), TRUE);
    SendMessageW(cmbMode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Auto — Híbrido (AA + EASU + Temporal)"));
    SendMessageW(cmbMode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"ArtCNN C4F16 Ultra (Máx. Qualidade — Ideal p/ 30 FPS)"));
    SendMessageW(cmbMode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Direto 1x -> 1080p (Leve)"));
    SendMessageW(cmbMode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Off (Apenas Ajuste de Tela / Bypass)"));
    SendMessageW(cmbMode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"FSRCNNX (legado)"));
    SendMessageW(cmbMode_, CB_SETCURSEL, 0, 0);

    // Visual Profile
    addLabel(L"Perfil Visual", 24, 212, 260, 20, fontBold_);
    cmbProfile_ = CreateWindowExW(
        0, L"COMBOBOX", nullptr,
        WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        24, 236, 412, 120, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdCmbProfile)), hInst, nullptr);
    SendMessageW(cmbProfile_, WM_SETFONT, reinterpret_cast<WPARAM>(fontUi_), TRUE);
    SendMessageW(cmbProfile_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"3D Realista (Skyrim, GTA, Minecraft)"));
    SendMessageW(cmbProfile_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"Estilizado / Emulador (BotW, OoT Remake)"));
    SendMessageW(cmbProfile_, CB_SETCURSEL, 0, 0);

    // Sharpness Slider
    addLabel(L"Nitidez (CAS Anti-Ringing)", 24, 278, 280, 20, fontBold_);
    lblSharpnessVal_ = addLabel(L"35%", 380, 278, 56, 20, fontBold_);
    sldSharpness_ = CreateWindowExW(
        0, TRACKBAR_CLASSW, nullptr,
        WS_CHILD | WS_VISIBLE | TBS_HORZ | TBS_AUTOTICKS,
        20, 302, 420, 30, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdSldSharpness)), hInst, nullptr);
    SendMessageW(sldSharpness_, TBM_SETRANGE, TRUE, MAKELONG(0, 100));
    SendMessageW(sldSharpness_, TBM_SETTICFREQ, 10, 0);
    SendMessageW(sldSharpness_, TBM_SETPOS, TRUE, static_cast<LPARAM>(config_->sharpness * 100.0f));

    // Countdown Delay
    addLabel(L"Atraso ao clicar em Escalar", 24, 344, 220, 20, fontBold_);
    cmbDelay_ = CreateWindowExW(
        0, L"COMBOBOX", nullptr,
        WS_CHILD | WS_VISIBLE | CBS_DROPDOWNLIST | WS_VSCROLL,
        250, 340, 186, 100, hwnd, reinterpret_cast<HMENU>(static_cast<INT_PTR>(kIdCmbDelay)), hInst, nullptr);
    SendMessageW(cmbDelay_, WM_SETFONT, reinterpret_cast<WPARAM>(fontUi_), TRUE);
    SendMessageW(cmbDelay_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"3 segundos"));
    SendMessageW(cmbDelay_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"5 segundos"));
    SendMessageW(cmbDelay_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"10 segundos"));
    SendMessageW(cmbDelay_, CB_SETCURSEL, 1, 0);

    // Status & Live Metrics footer
    lblStatus_ = addLabel(L"Status: Pronto — abra o jogo em Janela/Sem Bordas e clique em Escalar.", 24, 392, 412, 22, fontBold_);
    lblMetrics_ = addLabel(L"Iris Xe: aguardando captura  |  GTX 1650: 0% overhead", 24, 420, 412, 66, fontUi_);
}

void MainWindow::Show() {
    if (hwnd_) {
        ShowWindow(hwnd_, SW_SHOW);
        UpdateWindow(hwnd_);
    }
}

void MainWindow::Shutdown() {
    if (hwnd_) {
        KillTimer(hwnd_, kTimerCountdownId);
        if (hotkeyRegistered_) {
            UnregisterHotKey(hwnd_, kHotkeyToggleId);
            hotkeyRegistered_ = false;
        }
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
    if (fontUi_) { DeleteObject(fontUi_); fontUi_ = nullptr; }
    if (fontBold_) { DeleteObject(fontBold_); fontBold_ = nullptr; }
    if (fontTitle_) { DeleteObject(fontTitle_); fontTitle_ = nullptr; }
    if (bgBrush_) { DeleteObject(bgBrush_); bgBrush_ = nullptr; }
    if (panelBrush_) { DeleteObject(panelBrush_); panelBrush_ = nullptr; }
}

void MainWindow::StartCountdown() {
    if (!hwnd_ || scalingActive_) return;
    countdownSeconds_ = delaySeconds_;
    wchar_t buf[128];
    swprintf_s(buf, L"Cancelar (%ds) — clique na janela do jogo!", countdownSeconds_);
    SetWindowTextW(btnScale_, buf);
    swprintf_s(buf, L"Status: Foque o jogo agora! Escalando em %ds...", countdownSeconds_);
    SetWindowTextW(lblStatus_, buf);
    SetTimer(hwnd_, kTimerCountdownId, 1000, nullptr);
}

void MainWindow::CancelCountdown() {
    if (!hwnd_) return;
    KillTimer(hwnd_, kTimerCountdownId);
    countdownSeconds_ = 0;
    if (!scalingActive_) {
        wchar_t buf[96];
        swprintf_s(buf, L"Escalar (%ds)  —  ou Ctrl+Alt+S", delaySeconds_);
        SetWindowTextW(btnScale_, buf);
        SetWindowTextW(lblStatus_, L"Status: Pronto — foque o jogo ou clique em Escalar.");
    }
}

void MainWindow::SetScalingState(bool active, const std::wstring& statusLine) {
    scalingActive_ = active;
    if (active) {
        CancelCountdown();
        SetWindowTextW(btnScale_, L"Parar Scaling (Ctrl+Alt+S)");
    } else {
        wchar_t buf[96];
        swprintf_s(buf, L"Escalar (%ds)  —  ou Ctrl+Alt+S", delaySeconds_);
        SetWindowTextW(btnScale_, buf);
    }
    if (lblStatus_) {
        SetWindowTextW(lblStatus_, (L"Status: " + statusLine).c_str());
    }
}

void MainWindow::UpdateLiveMetrics(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH,
                                   const PipelineTimings& t, uint32_t missedVblanksPerSec, const std::wstring& modelName) {
    if (!lblMetrics_) return;
    wchar_t buf[384];
    if (t.preAaMs > 0.0f || t.upscaleMs > 0.0f) {
        swprintf_s(buf, L"%ux%u -> %ux%u  |  %ls  |  Iris Xe: %.2f ms  |  vblanks perdidos/s: %u\n"
                        L"PreAA %.2f  Detalhe %.2f  EASU+RCAS %.2f  Fluxo %.2f  Temporal %.2f",
                   srcW, srcH, dstW, dstH, modelName.c_str(), t.totalMs, missedVblanksPerSec,
                   t.preAaMs, t.detailMs, t.upscaleMs, t.flowMs, t.temporalMs);
    } else {
        swprintf_s(buf, L"%ux%u -> %ux%u  |  %ls  |  Iris Xe: %.2f ms  |  vblanks perdidos/s: %u",
                   srcW, srcH, dstW, dstH, modelName.c_str(), t.totalMs, missedVblanksPerSec);
    }
    SetWindowTextW(lblMetrics_, buf);
}

void MainWindow::SyncConfigFromControls() {
    if (!config_) return;
    const LRESULT modeIdx = SendMessageW(cmbMode_, CB_GETCURSEL, 0, 0);
    switch (modeIdx) {
        case 0: config_->mode = UpscaleMode::Auto; break;
        case 1: config_->mode = UpscaleMode::ArtCnnUltra; break;
        case 2: config_->mode = UpscaleMode::Direct1x; break;
        case 3: config_->mode = UpscaleMode::Off; break;
        case 4: config_->mode = UpscaleMode::Neural2x; break;
        default: break;
    }

    const LRESULT profIdx = SendMessageW(cmbProfile_, CB_GETCURSEL, 0, 0);
    config_->profile = (profIdx == 1) ? UpscaleProfile::Stylized : UpscaleProfile::Realistic3D;

    const LRESULT delayIdx = SendMessageW(cmbDelay_, CB_GETCURSEL, 0, 0);
    delaySeconds_ = (delayIdx == 0) ? 3 : (delayIdx == 2 ? 10 : 5);
    if (!scalingActive_ && countdownSeconds_ == 0) {
        wchar_t buf[96];
        swprintf_s(buf, L"Escalar (%ds)  —  ou Ctrl+Alt+S", delaySeconds_);
        SetWindowTextW(btnScale_, buf);
    }
}

void MainWindow::UpdateSharpnessLabel() {
    if (!config_ || !sldSharpness_ || !lblSharpnessVal_) return;
    const int pos = static_cast<int>(SendMessageW(sldSharpness_, TBM_GETPOS, 0, 0));
    config_->sharpness = static_cast<float>(pos) / 100.0f;
    wchar_t buf[16];
    swprintf_s(buf, L"%d%%", pos);
    SetWindowTextW(lblSharpnessVal_, buf);
}

LRESULT CALLBACK MainWindow::WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    MainWindow* self = nullptr;
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        self = reinterpret_cast<MainWindow*>(cs->lpCreateParams);
        if (self) self->hwnd_ = hwnd;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<MainWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    return self ? self->HandleMessage(hwnd, msg, wParam, lParam) : DefWindowProcW(hwnd, msg, wParam, lParam);
}

LRESULT MainWindow::HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wParam);
            HWND ctrl = reinterpret_cast<HWND>(lParam);
            SetBkColor(hdc, kColBg);
            if (ctrl == lblGpu_ || ctrl == lblMetrics_) {
                SetTextColor(hdc, kColAccent);
            } else {
                SetTextColor(hdc, kColText);
            }
            return reinterpret_cast<LRESULT>(bgBrush_);
        }
        case WM_HOTKEY:
            if (wParam == kHotkeyToggleId) {
                if (scalingActive_) {
                    if (callbacks_.onStopScale) callbacks_.onStopScale();
                } else {
                    CancelCountdown();
                    if (callbacks_.onScaleNow) callbacks_.onScaleNow();
                }
                return 0;
            }
            break;
        case WM_TIMER:
            if (wParam == kTimerCountdownId) {
                --countdownSeconds_;
                if (countdownSeconds_ <= 0) {
                    KillTimer(hwnd, kTimerCountdownId);
                    countdownSeconds_ = 0;
                    if (callbacks_.onScaleNow) callbacks_.onScaleNow();
                } else {
                    wchar_t buf[128];
                    swprintf_s(buf, L"Cancelar (%ds) — clique na janela do jogo!", countdownSeconds_);
                    SetWindowTextW(btnScale_, buf);
                    swprintf_s(buf, L"Status: Foque o jogo agora! Escalando em %ds...", countdownSeconds_);
                    SetWindowTextW(lblStatus_, buf);
                }
                return 0;
            }
            break;
        case WM_HSCROLL:
            if (reinterpret_cast<HWND>(lParam) == sldSharpness_) {
                UpdateSharpnessLabel();
                return 0;
            }
            break;
        case WM_COMMAND: {
            const int id = LOWORD(wParam);
            const int code = HIWORD(wParam);
            if (id == kIdBtnScale && code == BN_CLICKED) {
                if (scalingActive_) {
                    if (callbacks_.onStopScale) callbacks_.onStopScale();
                } else if (countdownSeconds_ > 0) {
                    CancelCountdown();
                } else {
                    StartCountdown();
                }
                return 0;
            }
            if ((id == kIdCmbMode || id == kIdCmbProfile || id == kIdCmbDelay) && code == CBN_SELCHANGE) {
                SyncConfigFromControls();
                return 0;
            }
            break;
        }
        case WM_CLOSE:
            if (callbacks_.onClose) callbacks_.onClose();
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace xeniphs
