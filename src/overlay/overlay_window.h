#pragma once
#include "gpu/d3d12_context.h"
#include <cstdint>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <string>
#include <windows.h>
#include <wrl/client.h>

namespace xeniphs {

class OverlayWindow {
public:
    static constexpr uint32_t kBufferCount = 2;

    ~OverlayWindow() { Shutdown(); }

    bool Initialize(D3D12Context& ctx, HINSTANCE hInst, std::string& outError);
    void Show();
    void Hide();
    bool IsVisible() const { return visible_; }

    HWND Hwnd() const { return hwnd_; }
    ID3D12Resource* CurrentBackBuffer() const;
    ID3D12Resource* OutputUavTexture() const { return outputTex_.Get(); }
    void CopyOutputToBackBuffer(ID3D12GraphicsCommandList* cmd);
    uint32_t Width() const { return width_; }
    uint32_t Height() const { return height_; }
    void Present(bool vsync = true);
    // Blocks until the swap chain can take a new frame (max frame latency 1), i.e. just after vblank.
    bool WaitForNextFrame(DWORD timeoutMs);
    // Vblanks without a new present in the last completed 1-second window.
    uint32_t MissedVblanksLastSecond() const { return missedLastSecond_; }
    // Missed vblanks over the whole span since ResetMissedVblanks() (no per-window rounding).
    void ResetMissedVblanks() { runStartValid_ = false; }
    int64_t MissedVblanksSinceReset() const;
    void Shutdown();

private:
    D3D12Context* ctx_ = nullptr;
    HWND hwnd_ = nullptr;
    Microsoft::WRL::ComPtr<IDXGISwapChain3> swapChain_;
    Microsoft::WRL::ComPtr<ID3D12Resource> backBuffers_[kBufferCount];
    Microsoft::WRL::ComPtr<ID3D12Resource> outputTex_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    bool visible_ = false;
    HANDLE frameLatencyWaitable_ = nullptr;
    DXGI_FRAME_STATISTICS statsWindowStart_{};
    ULONGLONG statsWindowStartMs_ = 0;
    uint32_t missedLastSecond_ = 0;
    DXGI_FRAME_STATISTICS runStart_{};
    DXGI_FRAME_STATISTICS runLast_{};
    bool runStartValid_ = false;
};

} // namespace xeniphs
