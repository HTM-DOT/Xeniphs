#include "gpu/d3d12_context.h"

namespace xeniphs {

bool D3D12Context::Initialize(IDXGIAdapter1* adapter, std::string& outError) {
    if (!adapter) {
        outError = "Null IDXGIAdapter1 passed to D3D12Context::Initialize";
        return false;
    }

    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(adapter->GetDesc1(&desc))) {
        outError = "Failed to query adapter description";
        return false;
    }
    adapterLuid_ = desc.AdapterLuid;

    if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device_)))) {
        outError = "D3D12CreateDevice failed";
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qDesc{};
    qDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    qDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    if (FAILED(device_->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&queue_)))) {
        outError = "CreateCommandQueue failed";
        return false;
    }

    if (FAILED(queue_->GetTimestampFrequency(&timestampFreq_)) || timestampFreq_ == 0) {
        outError = "GetTimestampFrequency failed";
        return false;
    }

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocators_[i])))) {
            outError = "CreateCommandAllocator failed";
            return false;
        }
    }

    if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators_[0].Get(), nullptr, IID_PPV_ARGS(&cmdList_)))) {
        outError = "CreateCommandList failed";
        return false;
    }
    cmdList_->Close();

    D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
    heapDesc.NumDescriptors = kMaxDescriptors;
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&srvUavHeap_)))) {
        outError = "CreateDescriptorHeap failed";
        return false;
    }
    srvUavDescSize_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    D3D12_QUERY_HEAP_DESC qhDesc{};
    qhDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhDesc.Count = kMaxTimestamps;
    if (FAILED(device_->CreateQueryHeap(&qhDesc, IID_PPV_ARGS(&timestampHeap_)))) {
        outError = "CreateQueryHeap failed";
        return false;
    }

    D3D12_HEAP_PROPERTIES rbHeap{};
    rbHeap.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rbDesc{};
    rbDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rbDesc.Width = sizeof(uint64_t) * kMaxTimestamps;
    rbDesc.Height = 1;
    rbDesc.DepthOrArraySize = 1;
    rbDesc.MipLevels = 1;
    rbDesc.SampleDesc.Count = 1;
    rbDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(device_->CreateCommittedResource(&rbHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
            D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&timestampReadback_)))) {
        outError = "CreateCommittedResource for timestamp readback failed";
        return false;
    }

    if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) {
        outError = "CreateFence failed";
        return false;
    }
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent_) {
        outError = "CreateEventW failed";
        return false;
    }

    fenceValue_ = 0;
    frameIndex_ = 0;
    return true;
}

void D3D12Context::Shutdown() {
    if (queue_ && fence_ && fenceEvent_) {
        WaitForGpu();
    }
    if (fenceEvent_) {
        CloseHandle(fenceEvent_);
        fenceEvent_ = nullptr;
    }
    fence_.Reset();
    timestampReadback_.Reset();
    timestampHeap_.Reset();
    srvUavHeap_.Reset();
    cmdList_.Reset();
    for (auto& a : allocators_) {
        a.Reset();
    }
    queue_.Reset();
    device_.Reset();
}

bool D3D12Context::ResetCommandList() {
    if (lastSubmitted_ > 0 && fence_->GetCompletedValue() < lastSubmitted_) {
        fence_->SetEventOnCompletion(lastSubmitted_, fenceEvent_);
        WaitForSingleObject(fenceEvent_, INFINITE);
    }
    if (FAILED(allocators_[frameIndex_]->Reset())) {
        return false;
    }
    if (FAILED(cmdList_->Reset(allocators_[frameIndex_].Get(), nullptr))) {
        return false;
    }
    return true;
}

void D3D12Context::AbortCommandList() {
    if (cmdList_) {
        cmdList_->Close();
    }
}

void D3D12Context::ExecuteAndWait() {
    cmdList_->Close();
    ID3D12CommandList* lists[] = { cmdList_.Get() };
    queue_->ExecuteCommandLists(1, lists);
    WaitForGpu();
    frameIndex_ = (frameIndex_ + 1) % kFrameCount;
}

void D3D12Context::Execute() {
    cmdList_->Close();
    ID3D12CommandList* lists[] = { cmdList_.Get() };
    queue_->ExecuteCommandLists(1, lists);
    const uint64_t signalVal = ++fenceValue_;
    if (SUCCEEDED(queue_->Signal(fence_.Get(), signalVal))) {
        lastSubmitted_ = signalVal;
    }
    frameIndex_ = (frameIndex_ + 1) % kFrameCount;
}

void D3D12Context::WaitForGpu() {
    if (!queue_ || !fence_ || !fenceEvent_) {
        return;
    }
    const uint64_t signalVal = ++fenceValue_;
    if (SUCCEEDED(queue_->Signal(fence_.Get(), signalVal))) {
        if (fence_->GetCompletedValue() < signalVal) {
            fence_->SetEventOnCompletion(signalVal, fenceEvent_);
            WaitForSingleObject(fenceEvent_, INFINITE);
        }
    }
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Context::CpuHandle(uint32_t index) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = srvUavHeap_->GetCPUDescriptorHandleForHeapStart();
    h.ptr += static_cast<SIZE_T>(index) * srvUavDescSize_;
    return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE D3D12Context::GpuHandle(uint32_t index) const {
    D3D12_GPU_DESCRIPTOR_HANDLE h = srvUavHeap_->GetGPUDescriptorHandleForHeapStart();
    h.ptr += static_cast<UINT64>(index) * srvUavDescSize_;
    return h;
}

} // namespace xeniphs
