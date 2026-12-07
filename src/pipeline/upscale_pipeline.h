#pragma once
#include "core/config.h"
#include "gpu/d3d12_context.h"
#include "pipeline/weight_loader.h"
#include <array>
#include <cstdint>
#include <d3d12.h>
#include <filesystem>
#include <string>
#include <wrl/client.h>

namespace xeniphs {

struct PipelineTimings {
    float precleanMs = 0.0f;
    float cnnMs = 0.0f;
    float downscaleCasMs = 0.0f;
    float totalMs = 0.0f;
};

class UpscalePipeline {
public:
    bool Initialize(D3D12Context& ctx,
                    const std::filesystem::path& shaderDir,
                    const std::filesystem::path& weightsDir,
                    std::string& outError);
    void Shutdown();

    bool Execute(ID3D12GraphicsCommandList* cmd,
                 ID3D12Resource* srcTex,
                 uint32_t srcW,
                 uint32_t srcH,
                 ID3D12Resource* dstTex,
                 uint32_t dstW,
                 uint32_t dstH,
                 const AppConfig& cfg);

    // Call after GPU execution completes to read resolved GPU timestamp timings
    void ResolveTimings();
    PipelineTimings LastTimings() const { return lastTimings_; }

private:
    bool EnsureIntermediateTextures(uint32_t srcW, uint32_t srcH, UpscalePlan plan);
    bool UploadWeightBuffer(const WeightBlob& blob, Microsoft::WRL::ComPtr<ID3D12Resource>& outBuf);

    D3D12Context* ctx_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoPreclean_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoCnn2x_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDownscaleCas_;

    // 4 weight slots: [profile * 2 + (isLite ? 1 : 0)]
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, 4> weightBuffers_;
    std::array<uint32_t, 4> weightChannels_{};

    Microsoft::WRL::ComPtr<ID3D12Resource> texPreclean_;
    Microsoft::WRL::ComPtr<ID3D12Resource> texUpscaled2x_;
    uint32_t cachedSrcW_ = 0;
    uint32_t cachedSrcH_ = 0;
    UpscalePlan cachedPlan_ = UpscalePlan::Bypass;
    UpscalePlan lastExecutedPlan_ = UpscalePlan::Bypass;

    PipelineTimings lastTimings_{};
};

} // namespace xeniphs
