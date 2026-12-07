#include "gpu/adapter_selector.h"
#include <sstream>
#include <vector>

namespace xeniphs {

namespace {

bool ProbeAdapterCapabilities(IDXGIAdapter1* adapter, AdapterInfo& outInfo) {
    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(adapter->GetDesc1(&desc))) {
        return false;
    }
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
        return false;
    }

    outInfo.name = desc.Description;
    outInfo.vendorId = desc.VendorId;
    outInfo.deviceId = desc.DeviceId;
    outInfo.luid = desc.AdapterLuid;

    Microsoft::WRL::ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) {
        return false;
    }

    D3D12_FEATURE_DATA_SHADER_MODEL sm{};
    sm.HighestShaderModel = D3D_SHADER_MODEL_6_6;
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))) {
        outInfo.supportsSm62 = (sm.HighestShaderModel >= D3D_SHADER_MODEL_6_2);
    }

    D3D12_FEATURE_DATA_D3D12_OPTIONS4 opts4{};
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &opts4, sizeof(opts4)))) {
        outInfo.supportsNativeFp16 = (opts4.Native16BitShaderOpsSupported != FALSE);
    }

    return true;
}

} // namespace

AdapterSelectionResult SelectGpuAdapter(bool preferIntel, uint32_t forceVendorId) {
    AdapterSelectionResult result;

    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        result.error = "CreateDXGIFactory2 failed";
        return result;
    }

    struct Candidate {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        AdapterInfo info;
    };
    std::vector<Candidate> candidates;

    for (UINT idx = 0;; ++idx) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        if (factory->EnumAdapters1(idx, &adapter) == DXGI_ERROR_NOT_FOUND) {
            break;
        }
        AdapterInfo info;
        if (!ProbeAdapterCapabilities(adapter.Get(), info)) {
            continue;
        }
        candidates.push_back({adapter, info});
    }

    if (candidates.empty()) {
        result.error = "No hardware D3D12 (Feature Level 12.0) adapters found";
        return result;
    }

    auto pickMatch = [&](uint32_t targetVendor) -> bool {
        for (auto& c : candidates) {
            if (c.info.vendorId == targetVendor) {
                if (!c.info.supportsSm62 || !c.info.supportsNativeFp16) {
                    std::ostringstream oss;
                    oss << "Matching adapter (vendor 0x" << std::hex << targetVendor
                        << ") lacks Shader Model 6.2 or native FP16 support";
                    result.error = oss.str();
                    return true;
                }
                result.adapter = c.adapter;
                result.info = c.info;
                return true;
            }
        }
        return false;
    };

    if (forceVendorId != 0) {
        if (!pickMatch(forceVendorId)) {
            std::ostringstream oss;
            oss << "No D3D12 adapter found with forced vendor ID 0x" << std::hex << forceVendorId;
            result.error = oss.str();
        }
        return result;
    }

    if (preferIntel) {
        if (pickMatch(kVendorIntel)) {
            return result;
        }
        result.error = "Intel adapter (0x8086) not found; pass preferIntel=false or forceVendorId to use another GPU";
        return result;
    }

    for (auto& c : candidates) {
        if (c.info.supportsSm62 && c.info.supportsNativeFp16) {
            result.adapter = c.adapter;
            result.info = c.info;
            return result;
        }
    }

    result.error = "No D3D12 adapter supports Shader Model 6.2 with native FP16";
    return result;
}

} // namespace xeniphs
