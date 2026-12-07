#pragma once
#include "gpu/d3d12_context.h"
#include <atomic>
#include <cstdint>
#include <d3d11.h>
#include <d3d12.h>
#include <mutex>
#include <string>
#include <windows.h>
#include <wrl/client.h>

namespace xeniphs {

struct CapturedFrame {
    ID3D12Resource* resource = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    int64_t qpcTimestamp = 0;
    bool hasNewFrame = false;
    bool targetClosed = false;
};

class WgcCapture {
public:
    WgcCapture();
    ~WgcCapture();

    bool Initialize(D3D12Context& ctx, std::string& outError);
    bool StartCapture(HWND targetHwnd, std::string& outError);
    void StopCapture();
    void Shutdown();

    CapturedFrame AcquireLatestFrame();
    HWND TargetHwnd() const { return targetHwnd_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    D3D12Context* ctx_ = nullptr;
    HWND targetHwnd_ = nullptr;
};

} // namespace xeniphs
