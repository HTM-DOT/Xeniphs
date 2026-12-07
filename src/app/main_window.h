#pragma once
#include "pipeline/upscale_pipeline.h"
#include "core/config.h"
#include <functional>
#include <string>
#include <windows.h>

namespace xeniphs {

class MainWindow {
public:
    struct Callbacks {
        std::function<void()> onScaleNow;   // Called when countdown hits 0 or hotkey pressed
        std::function<void()> onStopScale;  // Called when Stop button clicked
        std::function<void()> onClose;      // Called when user closes the main window
    };

    ~MainWindow() { Shutdown(); }

    bool Initialize(HINSTANCE hInst,
                    AppConfig& config,
                    const std::wstring& gpuName,
                    Callbacks callbacks,
                    std::string& outError);
    void Show();
    void Shutdown();

    void SetScalingState(bool active, const std::wstring& statusLine);
    void UpdateLiveMetrics(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH, const PipelineTimings& timings,
                           uint32_t missedVblanksPerSec, const std::wstring& modelName);
    void StartCountdown();
    void CancelCountdown();
    bool IsCountingDown() const { return countdownSeconds_ > 0; }

    HWND Hwnd() const { return hwnd_; }

private:
    static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    LRESULT HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
    void CreateControls(HWND hwnd, HINSTANCE hInst);
    void SyncConfigFromControls();
    void UpdateSharpnessLabel();

    HWND hwnd_ = nullptr;
    HWND lblGpu_ = nullptr;
    HWND lblStatus_ = nullptr;
    HWND lblMetrics_ = nullptr;
    HWND cmbMode_ = nullptr;
    HWND cmbProfile_ = nullptr;
    HWND sldSharpness_ = nullptr;
    HWND lblSharpnessVal_ = nullptr;
    HWND cmbDelay_ = nullptr;
    HWND btnScale_ = nullptr;

    HFONT fontUi_ = nullptr;
    HFONT fontTitle_ = nullptr;
    HFONT fontBold_ = nullptr;
    HBRUSH bgBrush_ = nullptr;
    HBRUSH panelBrush_ = nullptr;

    AppConfig* config_ = nullptr;
    Callbacks callbacks_{};
    std::wstring gpuName_;
    int countdownSeconds_ = 0;
    int delaySeconds_ = 5;
    bool scalingActive_ = false;
    bool hotkeyRegistered_ = false;
};

} // namespace xeniphs
