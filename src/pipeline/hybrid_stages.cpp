#include "pipeline/hybrid_stages.h"
#include "pipeline/d3d12_util.h"
#include <vector>

namespace xeniphs {

using namespace d3d12util;

namespace {

struct HybridConstants {
    uint32_t srcW, srcH, dstW, dstH;
    uint32_t rectX, rectY, rectW, rectH;
    uint32_t flags;
    float sharpness;
    float edgeThreshold, detailGain, temporalGamma, maxHistoryStatic;
    float pad[2];
};
static_assert(sizeof(HybridConstants) == 64, "HybridConstants must be 16 DWORDs");

constexpr uint32_t kDescBase = 64; // legacy passes use descriptors < 64
constexpr uint32_t kDescPerPass = 6; // t0..t3, u0..u1
constexpr D3D12_RESOURCE_STATES kSrv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr D3D12_RESOURCE_STATES kUav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

} // namespace

bool HybridStages::Initialize(D3D12Context& ctx, const std::filesystem::path& shaderDir, std::string& outError) {
    ctx_ = &ctx;
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 4;
    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 2;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = sizeof(HybridConstants) / 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &srvRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &uavRange;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.NumParameters = 3;
    rsDesc.pParameters = params;
    Microsoft::WRL::ComPtr<ID3DBlob> sigBlob, errBlob;
    if (FAILED(D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob)) ||
        FAILED(ctx.Device()->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rootSig_)))) {
        outError = "HybridStages: root signature creation failed";
        return false;
    }

    auto buildPso = [&](const char* name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
        std::vector<uint8_t> bytes;
        if (!LoadFileBytes(shaderDir / name, bytes, outError)) return false;
        D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
        d.pRootSignature = rootSig_.Get();
        d.CS.pShaderBytecode = bytes.data();
        d.CS.BytecodeLength = bytes.size();
        if (FAILED(ctx.Device()->CreateComputePipelineState(&d, IID_PPV_ARGS(&outPso)))) {
            outError = std::string("HybridStages: CreateComputePipelineState failed for ") + name;
            return false;
        }
        return true;
    };
    return buildPso("pre_aa_mask.cso", psoPreAa_) && buildPso("detail_luma_1x.cso", psoDetail_) &&
           buildPso("upscale_easu.cso", psoEasu_) &&
           buildPso("sharpen_rcas.cso", psoRcas_) && buildPso("flow_downsample.cso", psoFlowDown_) &&
           buildPso("optical_flow_coarse.cso", psoFlow_) && buildPso("flow_median.cso", psoMedian_) &&
           buildPso("scene_cut_reduce.cso", psoCut_) && buildPso("temporal_stabilize.cso", psoTemporal_);
}

void HybridStages::Shutdown() {
    for (auto& t : texHist_) t.Reset();
    for (auto& t : texQ_) t.Reset();
    texSceneCut_.Reset();
    texGroupSums_.Reset();
    texMv_.Reset();
    texMvRaw_.Reset();
    psoTemporal_.Reset();
    psoCut_.Reset();
    psoMedian_.Reset();
    psoFlow_.Reset();
    psoFlowDown_.Reset();
    historyValid_ = false;
    texSharpened_.Reset();
    texUpscaled_.Reset();
    texDetail_.Reset();
    texAa_.Reset();
    psoRcas_.Reset();
    psoEasu_.Reset();
    psoDetail_.Reset();
    psoPreAa_.Reset();
    rootSig_.Reset();
    srcW_ = srcH_ = dstW_ = dstH_ = 0;
    ctx_ = nullptr;
}

ID3D12Resource* HybridStages::Debug(Tex t) const {
    switch (t) {
        case Tex::AaRgba: return texAa_.Get();
        case Tex::DetailLuma: return texDetail_.Get();
        case Tex::Upscaled: return texUpscaled_.Get();
        case Tex::Sharpened: return texSharpened_.Get();
        case Tex::History: return texHist_[1 - histRead_].Get(); // written by the last frame
        case Tex::CoarseMv: return texMv_.Get();
        default: return nullptr;
    }
}

bool HybridStages::EnsureTextures(uint32_t srcW, uint32_t srcH, uint32_t dstW, uint32_t dstH) {
    if (srcW == srcW_ && srcH == srcH_ && dstW == dstW_ && dstH == dstH_) return true;
    ctx_->WaitForGpu();
    auto* dev = ctx_->Device();
    srcW_ = srcH_ = dstW_ = dstH_ = 0;
    if (!CreateUavTexture(dev, srcW, srcH, DXGI_FORMAT_R16G16B16A16_FLOAT, texAa_) ||
        !CreateUavTexture(dev, srcW, srcH, DXGI_FORMAT_R16_FLOAT, texDetail_) ||
        !CreateUavTexture(dev, dstW, dstH, DXGI_FORMAT_R16G16B16A16_FLOAT, texUpscaled_) ||
        !CreateUavTexture(dev, dstW, dstH, DXGI_FORMAT_R16G16B16A16_FLOAT, texSharpened_)) {
        return false;
    }
    const uint32_t qw = (srcW + 3) / 4, qh = (srcH + 3) / 4;
    for (auto& t : texQ_)
        if (!CreateUavTexture(dev, qw, qh, DXGI_FORMAT_R16_FLOAT, t)) return false;
    for (auto& t : texHist_)
        if (!CreateUavTexture(dev, dstW, dstH, DXGI_FORMAT_R16G16B16A16_FLOAT, t)) return false;
    if (!CreateUavTexture(dev, qw, qh, DXGI_FORMAT_R16G16_FLOAT, texMvRaw_) ||
        !CreateUavTexture(dev, qw, qh, DXGI_FORMAT_R16G16_FLOAT, texMv_) ||
        !CreateUavTexture(dev, (qw + 7) / 8, (qh + 7) / 8, DXGI_FORMAT_R32_UINT, texGroupSums_) ||
        !CreateUavTexture(dev, 1, 1, DXGI_FORMAT_R32_UINT, texSceneCut_)) {
        return false;
    }
    historyValid_ = false;
    srcW_ = srcW;
    srcH_ = srcH;
    dstW_ = dstW;
    dstH_ = dstH;
    return true;
}

bool HybridStages::Execute(ID3D12GraphicsCommandList* cmd, ID3D12Resource* srcTex, uint32_t srcW, uint32_t srcH,
                           ID3D12Resource* dstTex, uint32_t dstW, uint32_t dstH, const RectU32& rect,
                           const AppConfig& cfg, UpscalePlan plan, ID3D12Resource* fsrcnnxGrid,
                           const std::function<void()>& recordGrid, ID3D12QueryHeap* ts) {
    if (!ctx_ || !rootSig_ || rect.width == 0 || rect.height == 0) return false;
    if (!EnsureTextures(srcW, srcH, dstW, dstH)) return false;
    auto* dev = ctx_->Device();

    const HybridTuning tune = TuningFor(cfg.profile);
    HybridConstants hc{};
    hc.srcW = srcW;
    hc.srcH = srcH;
    hc.dstW = dstW;
    hc.dstH = dstH;
    hc.rectX = rect.x;
    hc.rectY = rect.y;
    hc.rectW = rect.width;
    hc.rectH = rect.height;
    hc.sharpness = cfg.sharpness;
    hc.edgeThreshold = tune.edgeThreshold;
    hc.detailGain = tune.detailGain;
    hc.temporalGamma = tune.temporalGamma;
    hc.maxHistoryStatic = tune.maxHistoryStatic;
    const bool useGrid = (plan == UpscalePlan::Hybrid2xLowRes) && fsrcnnxGrid && recordGrid;
    if (useGrid) hc.flags |= 2u; // FLAG_FSRCNNX_GRID
    if (!historyValid_) hc.flags |= 4u; // FLAG_HISTORY_RESET

    ID3D12DescriptorHeap* heaps[] = { ctx_->SrvUavHeap() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(rootSig_.Get());

    uint32_t slot = kDescBase;
    auto dispatch = [&](ID3D12PipelineState* pso, std::initializer_list<ID3D12Resource*> srvs,
                        std::initializer_list<ID3D12Resource*> uavs, uint32_t gx, uint32_t gy) {
        uint32_t i = 0;
        for (ID3D12Resource* r : srvs) {
            if (r) CreateTexture2DSrv(dev, r, ctx_->CpuHandle(slot + i));
            else CreateNullTexture2DSrv(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, ctx_->CpuHandle(slot + i));
            ++i;
        }
        for (; i < 4; ++i) CreateNullTexture2DSrv(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, ctx_->CpuHandle(slot + i));
        uint32_t u = 0;
        for (ID3D12Resource* r : uavs) {
            CreateTexture2DUav(dev, r, ctx_->CpuHandle(slot + 4 + u));
            ++u;
        }
        for (; u < 2; ++u) CreateNullTexture2DUav(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, ctx_->CpuHandle(slot + 4 + u));
        cmd->SetPipelineState(pso);
        cmd->SetComputeRoot32BitConstants(0, sizeof(HybridConstants) / 4, &hc, 0);
        cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(slot));
        cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(slot + 4));
        cmd->Dispatch(gx, gy, 1);
        slot += kDescPerPass;
    };

    // Stage 1: pre-AA + text mask (src res)
    dispatch(psoPreAa_.Get(), {srcTex}, {texAa_.Get()}, (srcW + 15) / 16, (srcH + 15) / 16);
    Transition(cmd, texAa_.Get(), kUav, kSrv);
    cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 1);

    // Stage 2A: 1x luma detail restorer (skipped on 2B, where the FSRCNNX grid supplies luma)
    if (!useGrid) {
        dispatch(psoDetail_.Get(), {texAa_.Get()}, {texDetail_.Get()}, (srcW + 15) / 16, (srcH + 15) / 16);
        Transition(cmd, texDetail_.Get(), kUav, kSrv);
        hc.flags |= 1u; // FLAG_DETAIL_PRESENT
    } else {
        recordGrid();
        cmd->SetDescriptorHeaps(1, heaps);
        cmd->SetComputeRootSignature(rootSig_.Get());
    }
    cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 2);

    // Stage 3: EASU (luma from detail / FSRCNNX grid / AA source) + RCAS
    dispatch(psoEasu_.Get(), {texAa_.Get(), useGrid ? nullptr : texDetail_.Get(), useGrid ? fsrcnnxGrid : nullptr}, {texUpscaled_.Get()},
             (dstW + 7) / 8, (dstH + 7) / 8);
    Transition(cmd, texUpscaled_.Get(), kUav, kSrv);
    dispatch(psoRcas_.Get(), {texUpscaled_.Get()}, {texSharpened_.Get()}, (dstW + 7) / 8, (dstH + 7) / 8);
    Transition(cmd, texSharpened_.Get(), kUav, kSrv);
    cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 3);

    // Stage 4a: quarter-res luma -> coarse flow -> median + scene-cut sums -> scene-cut flag
    const uint32_t qw = (srcW + 3) / 4, qh = (srcH + 3) / 4;
    ID3D12Resource* qCur = texQ_[qCur_].Get();
    ID3D12Resource* qPrev = texQ_[1 - qCur_].Get();
    dispatch(psoFlowDown_.Get(), {texAa_.Get()}, {qCur}, (qw + 7) / 8, (qh + 7) / 8);
    Transition(cmd, qCur, kUav, kSrv);
    Transition(cmd, qPrev, kUav, kSrv);
    dispatch(psoFlow_.Get(), {qCur, qPrev}, {texMvRaw_.Get()}, (qw + 7) / 8, (qh + 7) / 8);
    Transition(cmd, texMvRaw_.Get(), kUav, kSrv);
    dispatch(psoMedian_.Get(), {texMvRaw_.Get(), qCur, qPrev}, {texMv_.Get(), texGroupSums_.Get()}, (qw + 7) / 8,
             (qh + 7) / 8);
    Transition(cmd, texMv_.Get(), kUav, kSrv);
    Transition(cmd, texGroupSums_.Get(), kUav, kSrv);
    dispatch(psoCut_.Get(), {texGroupSums_.Get()}, {texSceneCut_.Get()}, 1, 1);
    Transition(cmd, texSceneCut_.Get(), kUav, kSrv);
    cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 4);

    // Stage 4b: motion-compensated temporal stabilizer -> dstTex + next history
    ID3D12Resource* histIn = texHist_[histRead_].Get();
    ID3D12Resource* histOut = texHist_[1 - histRead_].Get();
    Transition(cmd, histIn, kUav, kSrv);
    dispatch(psoTemporal_.Get(), {texSharpened_.Get(), texMv_.Get(), histIn, texSceneCut_.Get()}, {dstTex, histOut},
             (dstW + 15) / 16, (dstH + 15) / 16);
    ++temporalDispatches_;
    cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 5);

    // Leave every intermediate in UNORDERED_ACCESS (tests read them back; next frame writes them).
    for (ID3D12Resource* r : {texAa_.Get(), texUpscaled_.Get(), texSharpened_.Get(), qCur, qPrev, texMvRaw_.Get(),
                              texMv_.Get(), texGroupSums_.Get(), texSceneCut_.Get(), histIn}) {
        Transition(cmd, r, kSrv, kUav);
    }
    if (!useGrid) Transition(cmd, texDetail_.Get(), kSrv, kUav);
    qCur_ = 1 - qCur_;
    histRead_ = 1 - histRead_;
    historyValid_ = true;
    return true;
}

} // namespace xeniphs
