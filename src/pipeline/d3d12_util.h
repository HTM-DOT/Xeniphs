#pragma once
// Small D3D12 helpers shared by UpscalePipeline and HybridStages.
#include <cstdint>
#include <d3d12.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <wrl/client.h>

namespace xeniphs::d3d12util {

inline bool LoadFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& outBytes, std::string& outError) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        outError = "Failed to open shader bytecode: " + path.string();
        return false;
    }
    const std::streamsize sz = f.tellg();
    if (sz <= 0) {
        outError = "Empty shader bytecode: " + path.string();
        return false;
    }
    f.seekg(0, std::ios::beg);
    outBytes.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(outBytes.data()), sz)) {
        outError = "Failed to read shader bytecode: " + path.string();
        return false;
    }
    return true;
}

inline void Transition(ID3D12GraphicsCommandList* cmd, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(1, &b);
}

inline void CreateTexture2DSrv(ID3D12Device* dev, ID3D12Resource* res, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = res->GetDesc().Format;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(res, &d, handle);
}

// A null SRV reads as zero; used for optional inputs a pass does not bind this frame.
inline void CreateNullTexture2DSrv(ID3D12Device* dev, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = fmt;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(nullptr, &d, handle);
}

inline void CreateTexture2DUav(ID3D12Device* dev, ID3D12Resource* res, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = res->GetDesc().Format;
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    d.Texture2D.MipSlice = 0;
    dev->CreateUnorderedAccessView(res, nullptr, &d, handle);
}

inline void CreateNullTexture2DUav(ID3D12Device* dev, DXGI_FORMAT fmt, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = fmt;
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dev->CreateUnorderedAccessView(nullptr, nullptr, &d, handle);
}

inline bool CreateUavTexture(ID3D12Device* dev, uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                             Microsoft::WRL::ComPtr<ID3D12Resource>& outTex) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = w;
    desc.Height = h;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = fmt;
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return SUCCEEDED(dev->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                                                  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&outTex)));
}

} // namespace xeniphs::d3d12util
