#include "test_runner.h"
#include "gpu/adapter_selector.h"
#include "gpu/d3d12_context.h"
#include <iostream>

using namespace xeniphs;

XN_TEST(AdapterSelector_PrefersIntelIrisXeWithSm62Fp16) {
    auto res = SelectGpuAdapter(true);
    XN_EXPECT(res.error.empty());
    XN_EXPECT(res.adapter != nullptr);
    XN_EXPECT(res.info.vendorId == kVendorIntel);
    XN_EXPECT(res.info.supportsSm62);
    XN_EXPECT(res.info.supportsNativeFp16);
}

XN_TEST(AdapterSelector_InvalidVendorReturnsDiagnosticNoCrash) {
    auto res = SelectGpuAdapter(false, 0xFFFF);
    XN_EXPECT(res.adapter == nullptr);
    XN_EXPECT(!res.error.empty());
}

XN_TEST(D3D12Context_InitializesAndSyncsOnIrisXe) {
    auto res = SelectGpuAdapter(true);
    XN_EXPECT(res.adapter != nullptr);

    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(res.adapter.Get(), err));
    XN_EXPECT(err.empty());
    XN_EXPECT(ctx.Device() != nullptr);
    XN_EXPECT(ctx.Queue() != nullptr);
    XN_EXPECT(ctx.TimestampFrequency() > 0);
    XN_EXPECT(ctx.ResetCommandList());
    ctx.ExecuteAndWait();
    ctx.Shutdown();
}

XN_TEST(D3D12Context_AbortCommandListAllowsSubsequentReset) {
    auto res = SelectGpuAdapter(true);
    XN_EXPECT(res.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(res.adapter.Get(), err));
    XN_EXPECT(ctx.ResetCommandList());
    ctx.AbortCommandList();
    XN_EXPECT(ctx.ResetCommandList());
    ctx.ExecuteAndWait();
}

XN_TEST(D3D12Context_ExecuteWithoutWait_ThenResetWaitsForPreviousFrame) {
    auto res = SelectGpuAdapter(true);
    XN_EXPECT(res.adapter != nullptr);
    D3D12Context ctx;
    std::string err;
    XN_EXPECT(ctx.Initialize(res.adapter.Get(), err));
    for (int i = 0; i < 4; ++i) {
        XN_EXPECT(ctx.ResetCommandList());
        ctx.Execute();
        XN_EXPECT(ctx.LastSubmittedFence() == static_cast<uint64_t>(i + 1));
    }
    XN_EXPECT(ctx.ResetCommandList()); // waits for submission 4 before reusing shared descriptors
    XN_EXPECT(ctx.CompletedFence() >= 4);
    ctx.ExecuteAndWait();
    ctx.Shutdown();
}
