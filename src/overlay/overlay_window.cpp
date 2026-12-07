#include "overlay/overlay_window.h"

namespace xeniphs {

namespace {

LRESULT CALLBACK OverlayWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (msg == WM_NCHITTEST) {
        return HTTRANSPARENT;
    }
    if (msg == WM_ERASEBKGND) {
        return 1;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

bool OverlayWindow::Initialize(D3D12Context& ctx, HINSTANCE hInst, std::string& outError) {
    ctx_ = &ctx;

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    const int screenW = GetSystemMetrics(SM_CXSCREEN);
    const int screenH = GetSystemMetrics(SM_CYSCREEN);
    width_ = (screenW > 0) ? static_cast<uint32_t>(screenW) : 1920u;
    height_ = (screenH > 0) ? static_cast<uint32_t>(screenH) : 1080u;

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = OverlayWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = L"XeniphsOverlayClass";
    RegisterClassExW(&wc);

    const DWORD exStyle = WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
    hwnd_ = CreateWindowExW(
        exStyle,
        wc.lpszClassName,
        L"Xeniphs Overlay",
        WS_POPUP,
        0, 0,
        static_cast<int>(width_),
        static_cast<int>(height_),
        nullptr, nullptr, hInst, nullptr);

    if (!hwnd_) {
        outError = "CreateWindowExW failed for OverlayWindow";
        return false;
    }

    SetLayeredWindowAttributes(hwnd_, 0, 255, LWA_ALPHA);
    SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);

    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
        outError = "CreateDXGIFactory2 failed in OverlayWindow";
        Shutdown();
        return false;
    }

    DXGI_SWAP_CHAIN_DESC1 scDesc{};
    scDesc.Width = width_;
    scDesc.Height = height_;
    scDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scDesc.SampleDesc.Count = 1;
    scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scDesc.BufferCount = kBufferCount;
    scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scDesc.Scaling = DXGI_SCALING_STRETCH;
    scDesc.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
    scDesc.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;

    Microsoft::WRL::ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory->CreateSwapChainForHwnd(ctx.Queue(), hwnd_, &scDesc, nullptr, nullptr, &sc1))) {
        outError = "CreateSwapChainForHwnd failed in OverlayWindow";
        Shutdown();
        return false;
    }

    factory->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER);

    if (FAILED(sc1.As(&swapChain_))) {
        outError = "Failed to query IDXGISwapChain3";
        Shutdown();
        return false;
    }

    swapChain_->SetMaximumFrameLatency(1);
    frameLatencyWaitable_ = swapChain_->GetFrameLatencyWaitableObject();

    for (uint32_t i = 0; i < kBufferCount; ++i) {
        if (FAILED(swapChain_->GetBuffer(i, IID_PPV_ARGS(&backBuffers_[i])))) {
            outError = "IDXGISwapChain3::GetBuffer failed";
            Shutdown();
            return false;
        }
    }

    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC texDesc{};
    texDesc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texDesc.Width = width_;
    texDesc.Height = height_;
    texDesc.DepthOrArraySize = 1;
    texDesc.MipLevels = 1;
    texDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    texDesc.SampleDesc.Count = 1;
    texDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(ctx.Device()->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &texDesc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&outputTex_)))) {
        outError = "CreateCommittedResource failed for OverlayWindow outputTex_";
        Shutdown();
        return false;
    }

    visible_ = false;
    return true;
}

void OverlayWindow::CopyOutputToBackBuffer(ID3D12GraphicsCommandList* cmd) {
    ID3D12Resource* bb = CurrentBackBuffer();
    if (!cmd || !bb || !outputTex_) return;

    D3D12_RESOURCE_BARRIER pre[2]{};
    pre[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre[0].Transition.pResource = outputTex_.Get();
    pre[0].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    pre[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    pre[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    pre[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre[1].Transition.pResource = bb;
    pre[1].Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    pre[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    pre[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(2, pre);

    cmd->CopyResource(bb, outputTex_.Get());

    D3D12_RESOURCE_BARRIER post[2]{};
    post[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    post[0].Transition.pResource = outputTex_.Get();
    post[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    post[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    post[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    post[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    post[1].Transition.pResource = bb;
    post[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    post[1].Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    post[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(2, post);
}

void OverlayWindow::Show() {
    if (hwnd_ && !visible_) {
        ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
        SetWindowPos(hwnd_, HWND_TOPMOST, 0, 0, static_cast<int>(width_), static_cast<int>(height_),
                     SWP_NOACTIVATE | SWP_SHOWWINDOW);
        visible_ = true;
    }
}

void OverlayWindow::Hide() {
    if (hwnd_ && visible_) {
        ShowWindow(hwnd_, SW_HIDE);
        visible_ = false;
    }
}

ID3D12Resource* OverlayWindow::CurrentBackBuffer() const {
    if (!swapChain_) return nullptr;
    const UINT idx = swapChain_->GetCurrentBackBufferIndex();
    return (idx < kBufferCount) ? backBuffers_[idx].Get() : nullptr;
}

void OverlayWindow::Present(bool vsync) {
    if (!swapChain_) return;
    swapChain_->Present(vsync ? 1 : 0, 0);

    DXGI_FRAME_STATISTICS stats{};
    if (FAILED(swapChain_->GetFrameStatistics(&stats))) return; // not available until the first displayed frames
    if (!runStartValid_) {
        runStart_ = stats;
        runStartValid_ = true;
    }
    runLast_ = stats;
    const ULONGLONG now = GetTickCount64();
    if (statsWindowStartMs_ == 0) {
        statsWindowStart_ = stats;
        statsWindowStartMs_ = now;
        return;
    }
    if (now - statsWindowStartMs_ >= 1000) {
        const int64_t vblanks = static_cast<int64_t>(stats.SyncRefreshCount) - statsWindowStart_.SyncRefreshCount;
        const int64_t presents = static_cast<int64_t>(stats.PresentCount) - statsWindowStart_.PresentCount;
        missedLastSecond_ = static_cast<uint32_t>(vblanks > presents ? vblanks - presents : 0);
        statsWindowStart_ = stats;
        statsWindowStartMs_ = now;
    }
}

int64_t OverlayWindow::MissedVblanksSinceReset() const {
    if (!runStartValid_) return 0;
    const int64_t vblanks = static_cast<int64_t>(runLast_.SyncRefreshCount) - runStart_.SyncRefreshCount;
    const int64_t presents = static_cast<int64_t>(runLast_.PresentCount) - runStart_.PresentCount;
    return vblanks - presents;
}

bool OverlayWindow::WaitForNextFrame(DWORD timeoutMs) {
    if (!frameLatencyWaitable_) return false;
    return WaitForSingleObjectEx(frameLatencyWaitable_, timeoutMs, TRUE) == WAIT_OBJECT_0;
}

void OverlayWindow::Shutdown() {
    if (ctx_) {
        ctx_->WaitForGpu();
    }
    Hide();
    outputTex_.Reset();
    for (auto& bb : backBuffers_) {
        bb.Reset();
    }
    swapChain_.Reset();
    if (frameLatencyWaitable_) {
        CloseHandle(frameLatencyWaitable_);
        frameLatencyWaitable_ = nullptr;
    }
    statsWindowStartMs_ = 0;
    missedLastSecond_ = 0;
    if (hwnd_) {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
    }
    ctx_ = nullptr;
}

} // namespace xeniphs
