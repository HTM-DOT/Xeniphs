#pragma once
#include <cstdint>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <string>
#include <wrl/client.h>

namespace xeniphs {

struct AdapterInfo {
    std::wstring name;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    LUID luid{};
    bool supportsSm62 = false;
    bool supportsNativeFp16 = false;
};

struct AdapterSelectionResult {
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    AdapterInfo info;
    std::string error;
};

constexpr uint32_t kVendorIntel = 0x8086;
constexpr uint32_t kVendorNvidia = 0x10DE;
constexpr uint32_t kVendorAmd = 0x1002;

AdapterSelectionResult SelectGpuAdapter(bool preferIntel, uint32_t forceVendorId = 0);

} // namespace xeniphs
