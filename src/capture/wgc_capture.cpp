#include "capture/wgc_capture.h"

#include <atomic>
#include <cstdio>
#include <d3d11_4.h>
#include <dwmapi.h>
#include <dxgi1_6.h>
#include <inspectable.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <wrl/client.h>

#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/base.h>

namespace wgc = winrt::Windows::Graphics::Capture;
namespace wgd = winrt::Windows::Graphics::DirectX;
namespace wgd11 = winrt::Windows::Graphics::DirectX::Direct3D11;

namespace xeniphs {

struct WgcCapture::Impl {
    Microsoft::WRL::ComPtr<ID3D11Device> d3d11Device;
    Microsoft::WRL::ComPtr<ID3D11Device5> d3d11Device5;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> d3d11Ctx;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext4> d3d11Ctx4;
    wgd11::IDirect3DDevice winrtDevice{ nullptr };

    // Cross-API GPU fence (D3D11 signals after CopySubresourceRegion, D3D12 Queue waits before SRV read)
    Microsoft::WRL::ComPtr<ID3D12Fence> sharedD3D12Fence;
    Microsoft::WRL::ComPtr<ID3D11Fence> sharedD3D11Fence;
    HANDLE sharedFenceHandle = nullptr;
    uint64_t sharedFenceValue = 0;

    wgc::GraphicsCaptureItem item{ nullptr };
    wgc::Direct3D11CaptureFramePool framePool{ nullptr };
    wgc::GraphicsCaptureSession session{ nullptr };
    winrt::event_token closedToken{};
    winrt::event_token frameArrivedToken{};

    Microsoft::WRL::ComPtr<ID3D11Texture2D> sharedD3D11Tex;
    Microsoft::WRL::ComPtr<ID3D12Resource> sharedD3D12Tex;
    HANDLE sharedHandle = nullptr;
    uint32_t sharedW = 0;
    uint32_t sharedH = 0;

    std::atomic<bool> closed{ false };
    std::atomic<bool> frameReady{ false };
    int64_t lastQpc = 0;

    void ReleaseSharedTextures() {
        sharedD3D12Tex.Reset();
        sharedD3D11Tex.Reset();
        if (sharedHandle) {
            CloseHandle(sharedHandle);
            sharedHandle = nullptr;
        }
        sharedW = 0;
        sharedH = 0;
    }

    void ReleaseSharedFence() {
        sharedD3D11Fence.Reset();
        sharedD3D12Fence.Reset();
        if (sharedFenceHandle) {
            CloseHandle(sharedFenceHandle);
            sharedFenceHandle = nullptr;
        }
        sharedFenceValue = 0;
    }

    bool EnsureSharedTexture(D3D12Context& ctx, uint32_t w, uint32_t h) {
        if (w == 0 || h == 0) return false;
        if (sharedD3D11Tex && sharedD3D12Tex && sharedW == w && sharedH == h) {
            return true;
        }
        ctx.WaitForGpu();
        ReleaseSharedTextures();

        D3D11_TEXTURE2D_DESC desc{};
        desc.Width = w;
        desc.Height = h;
        desc.MipLevels = 1;
        desc.ArraySize = 1;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;

        if (FAILED(d3d11Device->CreateTexture2D(&desc, nullptr, &sharedD3D11Tex))) {
            return false;
        }

        Microsoft::WRL::ComPtr<IDXGIResource1> dxgiRes;
        if (FAILED(sharedD3D11Tex.As(&dxgiRes))) {
            ReleaseSharedTextures();
            return false;
        }
        if (FAILED(dxgiRes->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ, nullptr, &sharedHandle))) {
            ReleaseSharedTextures();
            return false;
        }
        if (FAILED(ctx.Device()->OpenSharedHandle(sharedHandle, IID_PPV_ARGS(&sharedD3D12Tex)))) {
            ReleaseSharedTextures();
            return false;
        }

        sharedW = w;
        sharedH = h;
        return true;
    }
};

WgcCapture::WgcCapture() : impl_(std::make_shared<Impl>()) {}

WgcCapture::~WgcCapture() {
    Shutdown();
}

bool WgcCapture::Initialize(D3D12Context& ctx, std::string& outError) {
    ctx_ = &ctx;

    try {
        winrt::init_apartment(winrt::apartment_type::multi_threaded);
    } catch (const winrt::hresult_error& e) {
        if (e.code() != RPC_E_CHANGED_MODE) {
            outError = "winrt::init_apartment failed";
            return false;
        }
    }

    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
        outError = "CreateDXGIFactory2 failed in WgcCapture";
        return false;
    }

    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapterByLuid(ctx.AdapterLuid(), IID_PPV_ARGS(&adapter)))) {
        outError = "Failed to find DXGI adapter matching D3D12Context LUID";
        return false;
    }

    const UINT flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
    if (FAILED(D3D11CreateDevice(
            adapter.Get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, flags,
            &fl, 1, D3D11_SDK_VERSION, &impl_->d3d11Device, nullptr, &impl_->d3d11Ctx))) {
        outError = "D3D11CreateDevice on Intel Iris Xe LUID failed";
        return false;
    }

    Microsoft::WRL::ComPtr<ID3D11Multithread> mt;
    if (SUCCEEDED(impl_->d3d11Device.As(&mt))) {
        mt->SetMultithreadProtected(TRUE);
    }

    if (FAILED(impl_->d3d11Device.As(&impl_->d3d11Device5)) ||
        FAILED(impl_->d3d11Ctx.As(&impl_->d3d11Ctx4))) {
        outError = "Failed to query ID3D11Device5 / ID3D11DeviceContext4 for cross-API fence sync";
        return false;
    }

    // Create shared D3D12/D3D11 fence on Intel Iris Xe to synchronize CopySubresourceRegion -> D3D12 compute
    if (FAILED(ctx.Device()->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&impl_->sharedD3D12Fence)))) {
        outError = "CreateFence(D3D12_FENCE_FLAG_SHARED) failed";
        return false;
    }
    if (FAILED(ctx.Device()->CreateSharedHandle(impl_->sharedD3D12Fence.Get(), nullptr, GENERIC_ALL, nullptr, &impl_->sharedFenceHandle))) {
        outError = "CreateSharedHandle for shared D3D12 fence failed";
        return false;
    }
    if (FAILED(impl_->d3d11Device5->OpenSharedFence(impl_->sharedFenceHandle, IID_PPV_ARGS(&impl_->sharedD3D11Fence)))) {
        outError = "ID3D11Device5::OpenSharedFence failed";
        return false;
    }

    Microsoft::WRL::ComPtr<IDXGIDevice> dxgiDevice;
    if (FAILED(impl_->d3d11Device.As(&dxgiDevice))) {
        outError = "Failed to query IDXGIDevice";
        return false;
    }

    winrt::com_ptr<IInspectable> inspectable;
    if (FAILED(CreateDirect3D11DeviceFromDXGIDevice(dxgiDevice.Get(), inspectable.put()))) {
        outError = "CreateDirect3D11DeviceFromDXGIDevice failed";
        return false;
    }
    impl_->winrtDevice = inspectable.as<wgd11::IDirect3DDevice>();
    return true;
}

bool WgcCapture::StartCapture(HWND targetHwnd, std::string& outError) {
    StopCapture();

    if (!targetHwnd || !IsWindow(targetHwnd)) {
        outError = "Invalid or null target HWND";
        return false;
    }
    if (!impl_->winrtDevice) {
        outError = "WgcCapture not initialized";
        return false;
    }

    const char* step = "IsSupported";
    try {
        if (!wgc::GraphicsCaptureSession::IsSupported()) {
            outError = "Windows Graphics Capture is not supported on this OS/desktop";
            return false;
        }
        step = "interop";
        auto interop = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        wgc::GraphicsCaptureItem item{ nullptr };
        step = "CreateForWindow";
        HRESULT hr = interop->CreateForWindow(
            targetHwnd,
            winrt::guid_of<ABI::Windows::Graphics::Capture::IGraphicsCaptureItem>(),
            winrt::put_abi(item));
        if (FAILED(hr) || !item) {
            char buf[128];
            snprintf(buf, sizeof(buf), "IGraphicsCaptureItemInterop::CreateForWindow failed (hr=0x%08X)", static_cast<unsigned>(hr));
            outError = buf;
            return false;
        }

        step = "item.Size";
        auto size = item.Size();
        if (size.Width <= 0 || size.Height <= 0) {
            RECT wr{};
            if (!IsIconic(targetHwnd) && GetWindowRect(targetHwnd, &wr) &&
                (wr.right - wr.left) > 0 && (wr.bottom - wr.top) > 0) {
                size.Width = wr.right - wr.left;
                size.Height = wr.bottom - wr.top;
            } else {
                outError = "Target window has zero capture size (minimized?)";
                return false;
            }
        }

        impl_->item = item;
        impl_->closed.store(false);
        impl_->frameReady.store(false);
        targetHwnd_ = targetHwnd;

        std::weak_ptr<Impl> weakImpl = impl_;
        step = "item.Closed";
        impl_->closedToken = impl_->item.Closed([weakImpl](auto&&, auto&&) {
            if (auto sp = weakImpl.lock()) {
                sp->closed.store(true);
            }
        });

        step = "CreateFreeThreaded";
        impl_->framePool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(
            impl_->winrtDevice,
            wgd::DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            size);

        step = "FrameArrived";
        impl_->frameArrivedToken = impl_->framePool.FrameArrived([weakImpl](auto&&, auto&&) {
            if (auto sp = weakImpl.lock()) {
                sp->frameReady.store(true);
            }
        });

        step = "CreateCaptureSession";
        impl_->session = impl_->framePool.CreateCaptureSession(impl_->item);
        try { impl_->session.IsBorderRequired(false); } catch (...) {}
        try { impl_->session.IsCursorCaptureEnabled(false); } catch (...) {}
        step = "StartCapture";
        impl_->session.StartCapture();
        return true;
    } catch (const winrt::hresult_error& ex) {
        char hrBuf[32];
        snprintf(hrBuf, sizeof(hrBuf), "0x%08X", static_cast<unsigned>(ex.code().value));
        outError = std::string("WGC ") + step + " WinRT error (" + hrBuf + "): " + winrt::to_string(ex.message());
        StopCapture();
        return false;
    }
}

void WgcCapture::StopCapture() {
    if (!impl_) return;
    if (impl_->session) {
        try { impl_->session.Close(); } catch (...) {}
        impl_->session = nullptr;
    }
    if (impl_->framePool) {
        try {
            impl_->framePool.FrameArrived(impl_->frameArrivedToken);
            impl_->framePool.Close();
        } catch (...) {}
        impl_->framePool = nullptr;
    }
    if (impl_->item) {
        try { impl_->item.Closed(impl_->closedToken); } catch (...) {}
        impl_->item = nullptr;
    }
    impl_->closed.store(false);
    impl_->frameReady.store(false);
    targetHwnd_ = nullptr;
}

void WgcCapture::Shutdown() {
    StopCapture();
    if (ctx_) {
        ctx_->WaitForGpu();
    }
    if (impl_) {
        impl_->ReleaseSharedTextures();
        impl_->ReleaseSharedFence();
        impl_->winrtDevice = nullptr;
        impl_->d3d11Ctx4.Reset();
        impl_->d3d11Ctx.Reset();
        impl_->d3d11Device5.Reset();
        impl_->d3d11Device.Reset();
    }
    ctx_ = nullptr;
}

void WgcCapture::WaitForCaptureOnQueue(ID3D12CommandQueue* queue) const {
    if (queue && impl_ && impl_->sharedD3D12Fence && impl_->sharedFenceValue > 0) {
        queue->Wait(impl_->sharedD3D12Fence.Get(), impl_->sharedFenceValue);
    }
}

bool WgcCapture::HasSharedFence() const {
    return impl_ && impl_->sharedD3D12Fence != nullptr && impl_->sharedD3D11Fence != nullptr;
}

CapturedFrame WgcCapture::AcquireLatestFrame() {
    CapturedFrame out{};

    if (!impl_ || !impl_->framePool || !targetHwnd_) {
        out.targetClosed = true;
        return out;
    }
    if (impl_->closed.load() || !IsWindow(targetHwnd_) || IsIconic(targetHwnd_)) {
        out.targetClosed = true;
        return out;
    }

    try {
        // Drain pool to always take the freshest frame (minimal latency)
        wgc::Direct3D11CaptureFrame latest{ nullptr };
        while (auto next = impl_->framePool.TryGetNextFrame()) {
            if (latest) latest.Close();
            latest = next;
        }

        if (!latest) {
            out.resource = impl_->sharedD3D12Tex.Get();
            out.width = impl_->sharedW;
            out.height = impl_->sharedH;
            out.qpcTimestamp = impl_->lastQpc;
            out.hasNewFrame = false;
            return out;
        }

        impl_->frameReady.store(false);
        const auto contentSize = latest.ContentSize();
        if (contentSize.Width <= 0 || contentSize.Height <= 0) {
            latest.Close();
            out.targetClosed = true;
            return out;
        }

        auto surface = latest.Surface();
        auto dxgiAccess = surface.as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
        Microsoft::WRL::ComPtr<ID3D11Texture2D> srcTex;
        if (FAILED(dxgiAccess->GetInterface(IID_PPV_ARGS(&srcTex))) || !srcTex) {
            latest.Close();
            out.targetClosed = true;
            return out;
        }

        D3D11_TEXTURE2D_DESC srcDesc{};
        srcTex->GetDesc(&srcDesc);

        UINT cropLeft = 0, cropTop = 0;
        UINT cropW = static_cast<UINT>(contentSize.Width);
        UINT cropH = static_cast<UINT>(contentSize.Height);

        RECT clientRc{}, frameRc{};
        if (GetClientRect(targetHwnd_, &clientRc) &&
            SUCCEEDED(DwmGetWindowAttribute(targetHwnd_, DWMWA_EXTENDED_FRAME_BOUNDS, &frameRc, sizeof(frameRc)))) {
            POINT tl{ 0, 0 };
            ClientToScreen(targetHwnd_, &tl);
            const LONG cw = clientRc.right - clientRc.left;
            const LONG ch = clientRc.bottom - clientRc.top;
            if (cw > 0 && ch > 0) {
                const LONG offX = tl.x - frameRc.left;
                const LONG offY = tl.y - frameRc.top;
                if (offX >= 0 && offY >= 0 &&
                    static_cast<UINT>(offX + cw) <= srcDesc.Width &&
                    static_cast<UINT>(offY + ch) <= srcDesc.Height) {
                    cropLeft = static_cast<UINT>(offX);
                    cropTop = static_cast<UINT>(offY);
                    cropW = static_cast<UINT>(cw);
                    cropH = static_cast<UINT>(ch);
                }
            }
        }

        cropW = (cropW > srcDesc.Width) ? srcDesc.Width : cropW;
        cropH = (cropH > srcDesc.Height) ? srcDesc.Height : cropH;

        if (!impl_->EnsureSharedTexture(*ctx_, cropW, cropH)) {
            latest.Close();
            out.targetClosed = true;
            return out;
        }

        D3D11_BOX box{};
        box.left = cropLeft;
        box.top = cropTop;
        box.front = 0;
        box.right = cropLeft + cropW;
        box.bottom = cropTop + cropH;
        box.back = 1;

        impl_->d3d11Ctx->CopySubresourceRegion(impl_->sharedD3D11Tex.Get(), 0, 0, 0, 0, srcTex.Get(), 0, &box);
        if (impl_->d3d11Ctx4 && impl_->sharedD3D11Fence) {
            impl_->d3d11Ctx4->Signal(impl_->sharedD3D11Fence.Get(), ++impl_->sharedFenceValue);
        }
        impl_->d3d11Ctx->Flush();

        LARGE_INTEGER qpc{};
        QueryPerformanceCounter(&qpc);
        impl_->lastQpc = qpc.QuadPart;

        const bool needRecreate = (contentSize.Width != static_cast<int32_t>(srcDesc.Width) ||
                                   contentSize.Height != static_cast<int32_t>(srcDesc.Height));
        latest.Close();

        if (needRecreate) {
            try {
                impl_->framePool.Recreate(
                    impl_->winrtDevice,
                    wgd::DirectXPixelFormat::B8G8R8A8UIntNormalized,
                    2,
                    contentSize);
            } catch (...) {}
        }

        out.resource = impl_->sharedD3D12Tex.Get();
        out.width = impl_->sharedW;
        out.height = impl_->sharedH;
        out.qpcTimestamp = impl_->lastQpc;
        out.hasNewFrame = true;
        out.targetClosed = false;
        return out;
    } catch (const winrt::hresult_error&) {
        out.targetClosed = true;
        return out;
    }
}

} // namespace xeniphs
