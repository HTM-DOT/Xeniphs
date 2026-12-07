#pragma once
#include "core/config.h"
#include "gpu/d3d12_context.h"
#include "pipeline/hybrid_stages.h"
#include "pipeline/weight_loader.h"
#include <array>
#include <cstdint>
#include <d3d12.h>
#include <filesystem>
#include <string>
#include <wrl/client.h>

namespace xeniphs {

struct PipelineTimings {
    // Legacy plans
    float precleanMs = 0.0f;
    float cnnMs = 0.0f;
    float downscaleCasMs = 0.0f;
    float fsrcnnxCoreMs = 0.0f; // FSRCNNX p0-p6 only (Neural2xFull)
    // Hybrid plans
    float preAaMs = 0.0f;
    float detailMs = 0.0f;
    float upscaleMs = 0.0f; // EASU + RCAS
    float flowMs = 0.0f;
    float temporalMs = 0.0f;
    // All plans
    float backBufferCopyMs = 0.0f;
    float totalMs = 0.0f; // Begin -> end of Execute
};

// Timestamp slots: 0 Begin, 1 PreAA, 2 Stage2 (FSRCNNX grid on path 2B; empty otherwise), 3 Upscale, 4 Flow, 5 Temporal, 6 ExecuteEnd, 7 BackBufferCopyEnd.
// Legacy plans reuse 1..3 (preclean, cnn, downscale) and 4 (end of FSRCNNX p6).
inline constexpr uint32_t kTsCount = 8;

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

    // Call after CopyOutputToBackBuffer (or right after Execute when there is none):
    // writes timestamp slot 7 and resolves all slots for ResolveTimings.
    void EndFrame(ID3D12GraphicsCommandList* cmd);

    // Call after GPU execution completes to read resolved GPU timestamp timings
    void ResolveTimings();
    PipelineTimings LastTimings() const { return lastTimings_; }
    const HybridStages& Hybrid() const { return hybrid_; }

private:
    bool EnsureIntermediateTextures(uint32_t srcW, uint32_t srcH, UpscalePlan plan);
    void RecordFsrcnnxCore(ID3D12GraphicsCommandList* cmd, ID3D12Resource* srcTex, uint32_t srcW, uint32_t srcH,
                           const AppConfig& cfg);
    bool UploadWeightBuffer(const WeightBlob& blob, Microsoft::WRL::ComPtr<ID3D12Resource>& outBuf);

    D3D12Context* ctx_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoPreclean_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoCnn2x_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDownscaleCas_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoArtCnnMerge_;
    // Real pretrained FSRCNNX 8-0-4-1 (60 FPS neural SR, 7 fused passes)
    std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, 7> psoFsrcnnx_;
    // Real pretrained ArtCNN C4F16 (profile 0) & ArtCNN C4F16_DS (profile 1), 7 passes each
    std::array<std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, 7>, 2> psoArtCnn_;

    // 4 weight slots: [profile * 2 + (isLite ? 1 : 0)]
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, 4> weightBuffers_;
    std::array<uint32_t, 4> weightChannels_{};

    Microsoft::WRL::ComPtr<ID3D12Resource> texPreclean_;
    Microsoft::WRL::ComPtr<ID3D12Resource> texUpscaled2x_;
    // FSRCNNX 8-ch FP16 feature buffers (W x H each: Feat0/1, Ping0/1, Pong0/1)
    Microsoft::WRL::ComPtr<ID3D12Resource> texFsFeat_[2];
    Microsoft::WRL::ComPtr<ID3D12Resource> texFsPing_[2];
    Microsoft::WRL::ComPtr<ID3D12Resource> texFsPong_[2];
    // ArtCNN C4F16 intermediate FP16 feature buffers (2*W x 2*H tiled 16ch + W x H 4ch sub-pixel luma)
    Microsoft::WRL::ComPtr<ID3D12Resource> texArtConv0_;
    Microsoft::WRL::ComPtr<ID3D12Resource> texArtPing_;
    Microsoft::WRL::ComPtr<ID3D12Resource> texArtPong_;
    Microsoft::WRL::ComPtr<ID3D12Resource> texArtLuma4_;
    uint32_t cachedSrcW_ = 0;
    uint32_t cachedSrcH_ = 0;
    UpscalePlan cachedPlan_ = UpscalePlan::Bypass;
    UpscalePlan lastExecutedPlan_ = UpscalePlan::Bypass;

    PipelineTimings lastTimings_{};
    HybridStages hybrid_;
};

} // namespace xeniphs
