#pragma once
#include <cstdint>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <string>
#include <wrl/client.h>

namespace xeniphs {

class D3D12Context {
public:
    static constexpr uint32_t kFrameCount = 2;
    static constexpr uint32_t kMaxDescriptors = 128;
    static constexpr uint32_t kMaxTimestamps = 32;

    ~D3D12Context() { Shutdown(); }

    bool Initialize(IDXGIAdapter1* adapter, std::string& outError);
    void Shutdown();

    ID3D12Device* Device() const { return device_.Get(); }
    ID3D12CommandQueue* Queue() const { return queue_.Get(); }
    ID3D12DescriptorHeap* SrvUavHeap() const { return srvUavHeap_.Get(); }
    uint32_t SrvUavDescriptorSize() const { return srvUavDescSize_; }
    ID3D12QueryHeap* TimestampHeap() const { return timestampHeap_.Get(); }
    ID3D12Resource* TimestampReadback() const { return timestampReadback_.Get(); }
    uint64_t TimestampFrequency() const { return timestampFreq_; }
    LUID AdapterLuid() const { return adapterLuid_; }

    ID3D12CommandAllocator* CurrentAllocator() const { return allocators_[frameIndex_].Get(); }
    ID3D12GraphicsCommandList* CommandList() const { return cmdList_.Get(); }

    bool ResetCommandList();
    void AbortCommandList();
    void ExecuteAndWait();
    // Submits without waiting. The next ResetCommandList waits for this submission, because the
    // descriptor heap and timestamp readback are shared across frames.
    void Execute();
    uint64_t LastSubmittedFence() const { return lastSubmitted_; }
    uint64_t CompletedFence() const { return fence_ ? fence_->GetCompletedValue() : 0; }
    void WaitForGpu();

    D3D12_CPU_DESCRIPTOR_HANDLE CpuHandle(uint32_t index) const;
    D3D12_GPU_DESCRIPTOR_HANDLE GpuHandle(uint32_t index) const;

private:
    Microsoft::WRL::ComPtr<ID3D12Device> device_;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue_;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocators_[kFrameCount];
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmdList_;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> srvUavHeap_;
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> timestampHeap_;
    Microsoft::WRL::ComPtr<ID3D12Resource> timestampReadback_;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence_;
    HANDLE fenceEvent_ = nullptr;
    uint64_t fenceValue_ = 0;
    uint64_t lastSubmitted_ = 0;
    uint64_t timestampFreq_ = 0;
    uint32_t srvUavDescSize_ = 0;
    uint32_t frameIndex_ = 0;
    LUID adapterLuid_{};
};

} // namespace xeniphs
