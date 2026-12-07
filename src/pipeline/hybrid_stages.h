#pragma once
// Phase 1b v2 hybrid upscaler: Stage 1 (pre-AA + text mask), Stage 2 (1x detail), Stage 3 (EASU + RCAS),
// Stage 4 (coarse flow + temporal). Owned by UpscalePipeline; runs for UpscalePlan::Hybrid / Hybrid2xLowRes.
#include "core/config.h"
#include "gpu/d3d12_context.h"
#include <cstdint>
#include <d3d12.h>
#include <filesystem>
#include <functional>
#include <string>
#include <wrl/client.h>

namespace xeniphs {

class HybridStages {
public:
    enum class Tex { AaRgba, DetailLuma, Upscaled, Sharpened, History, CoarseMv };

    bool Initialize(D3D12Context& ctx, const std::filesystem::path& shaderDir, std::string& outError);
    void Shutdown();

    // Records all hybrid passes. srcTex must be in NON_PIXEL_SHADER_RESOURCE and dstTex in UNORDERED_ACCESS;
    // both are left in those states. Writes timestamp slots 1..5. fsrcnnxGrid (W x H x 4 sub-pixel luma)
    // is used instead of Stage 2A for Hybrid2xLowRes; recordGrid records the passes that fill it (inside the
    // Stage 2 timestamp window) and must leave it in NON_PIXEL_SHADER_RESOURCE.
    bool Execute(ID3D12GraphicsCommandList* cmd, ID3D12Resource* srcTex, uint32_t srcW, uint32_t srcH,
                 ID3D12Resource* dstTex, uint32_t dstW, uint32_t dstH, const RectU32& rect, const AppConfig& cfg,
                 UpscalePlan plan, ID3D12Resource* fsrcnnxGrid, const std::function<void()>& recordGrid,
                 ID3D12QueryHeap* ts);

    // Intermediates, all left in UNORDERED_ACCESS after Execute (for tests and Phase 2).
    ID3D12Resource* Debug(Tex t) const;
    uint32_t TemporalDispatchCount() const { return temporalDispatches_; }

    // Forces alpha = 0 on the next frame (mode/plan switch). Size changes reset on their own.
    void ResetHistory() { historyValid_ = false; }

private:
    bool EnsureTextures(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH);

    D3D12Context* ctx_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoPreAa_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDetail_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoEasu_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoRcas_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoFlowDown_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoFlow_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoMedian_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoCut_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> psoTemporal_;

    Microsoft::WRL::ComPtr<ID3D12Resource> texAa_;        // src, RGBA16F (rgb, text_mask)
    Microsoft::WRL::ComPtr<ID3D12Resource> texDetail_;    // src, R16F restored luma
    Microsoft::WRL::ComPtr<ID3D12Resource> texUpscaled_;  // dst, RGBA16F (rgb, text_mask)
    Microsoft::WRL::ComPtr<ID3D12Resource> texSharpened_; // dst, RGBA16F (rgb, text_mask)
    Microsoft::WRL::ComPtr<ID3D12Resource> texQ_[2];      // quarter, R16F luma (current / previous)
    Microsoft::WRL::ComPtr<ID3D12Resource> texMvRaw_;     // quarter, RG16F
    Microsoft::WRL::ComPtr<ID3D12Resource> texMv_;        // quarter, RG16F source-pixel motion (median)
    Microsoft::WRL::ComPtr<ID3D12Resource> texGroupSums_; // ceil(q/8), R32_UINT luma-delta sums
    Microsoft::WRL::ComPtr<ID3D12Resource> texSceneCut_;  // 1x1, R32_UINT flag
    Microsoft::WRL::ComPtr<ID3D12Resource> texHist_[2];   // dst, RGBA16F (rgb, confidence)

    uint32_t srcW_ = 0, srcH_ = 0, dstW_ = 0, dstH_ = 0;
    uint32_t temporalDispatches_ = 0;
    uint32_t qCur_ = 0;     // texQ_ written this frame
    uint32_t histRead_ = 0; // texHist_ read this frame (the other one is written)
    bool historyValid_ = false;
};

} // namespace xeniphs
