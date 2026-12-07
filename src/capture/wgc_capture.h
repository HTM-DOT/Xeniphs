#pragma once
#include "gpu/d3d12_context.h"
#include <cstdint>
#include <d3d11.h>
#include <d3d12.h>
#include <memory>
#include <string>
#include <windows.h>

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
    // Inserts GPU-side D3D12 Queue->Wait on the shared D3D11/D3D12 fence before reading CapturedFrame::resource
    void WaitForCaptureOnQueue(ID3D12CommandQueue* queue) const;
    bool HasSharedFence() const;
    HWND TargetHwnd() const { return targetHwnd_; }

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
    D3D12Context* ctx_ = nullptr;
    HWND targetHwnd_ = nullptr;
};

} // namespace xeniphs
