#include "pipeline/upscale_pipeline.h"
#include "pipeline/d3d12_util.h"
#include <cstring>
#include <fstream>
#include <vector>

namespace xeniphs {

using namespace d3d12util;

namespace {

struct PassConstants {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t dstW;
    uint32_t dstH;
    uint32_t rectX;
    uint32_t rectY;
    uint32_t rectW;
    uint32_t rectH;
    uint32_t param0;
    float sharpness;
    float pad[2];
};
static_assert(sizeof(PassConstants) == 48, "PassConstants must be 12 DWORDs");

void CreateStructuredBufferSrv(ID3D12Device* dev, ID3D12Resource* res, uint32_t elemCount, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Buffer.FirstElement = 0;
    d.Buffer.NumElements = elemCount;
    d.Buffer.StructureByteStride = sizeof(uint16_t);
    dev->CreateShaderResourceView(res, &d, handle);
}

} // namespace

bool UpscalePipeline::UploadWeightBuffer(const WeightBlob& blob, Microsoft::WRL::ComPtr<ID3D12Resource>& outBuf) {
    const UINT64 byteSize = static_cast<UINT64>(blob.fp16Data.size()) * sizeof(uint16_t);

    D3D12_HEAP_PROPERTIES upHeap{};
    upHeap.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = byteSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    if (FAILED(ctx_->Device()->CreateCommittedResource(
            &upHeap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&outBuf)))) {
        return false;
    }

    void* mapped = nullptr;
    if (FAILED(outBuf->Map(0, nullptr, &mapped))) {
        return false;
    }
    std::memcpy(mapped, blob.fp16Data.data(), static_cast<size_t>(byteSize));
    outBuf->Unmap(0, nullptr);
    return true;
}

bool UpscalePipeline::Initialize(D3D12Context& ctx,
                                 const std::filesystem::path& shaderDir,
                                 const std::filesystem::path& weightsDir,
                                 std::string& outError) {
    ctx_ = &ctx;

    // Shared compute root signature:
    // [0] 12 root 32-bit constants (b0)
    // [1] Descriptor table: t0..t3 (4 SRVs)
    // [2] Descriptor table: u0..u1 (2 UAVs)
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 4;
    srvRange.BaseShaderRegister = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 2;
    uavRange.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = sizeof(PassConstants) / 4;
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
    if (FAILED(D3D12SerializeRootSignature(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob))) {
        outError = "D3D12SerializeRootSignature failed";
        return false;
    }
    if (FAILED(ctx_->Device()->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rootSig_)))) {
        outError = "CreateRootSignature failed";
        return false;
    }

    auto buildPso = [&](const char* name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
        std::vector<uint8_t> bytes;
        if (!LoadFileBytes(shaderDir / name, bytes, outError)) {
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
        psoDesc.pRootSignature = rootSig_.Get();
        psoDesc.CS.pShaderBytecode = bytes.data();
        psoDesc.CS.BytecodeLength = bytes.size();
        if (FAILED(ctx_->Device()->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso)))) {
            outError = std::string("CreateComputePipelineState failed for ") + name;
            return false;
        }
        return true;
    };

    if (!buildPso("preclean.cso", psoPreclean_)) return false;
    if (!buildPso("cnn_2x.cso", psoCnn2x_)) return false;
    if (!buildPso("downscale_cas.cso", psoDownscaleCas_)) return false;
    if (!buildPso("artcnn_merge.cso", psoArtCnnMerge_)) return false;

    for (int p = 0; p < 7; ++p) {
        std::string fname = "fsrcnnx_p" + std::to_string(p) + ".cso";
        if (!buildPso(fname.c_str(), psoFsrcnnx_[p])) return false;
    }

    const char* prefixes[2] = { "artcnn_real", "artcnn_styl" };
    for (int prof = 0; prof < 2; ++prof) {
        for (int p = 0; p < 7; ++p) {
            std::string fname = std::string(prefixes[prof]) + "_p" + std::to_string(p) + ".cso";
            if (!buildPso(fname.c_str(), psoArtCnn_[prof][p])) return false;
        }
    }

    const char* weightFiles[4] = {
        "realistic3d_full.xnw",
        "realistic3d_lite.xnw",
        "stylized_full.xnw",
        "stylized_lite.xnw"
    };
    for (int i = 0; i < 4; ++i) {
        WeightBlob blob;
        if (!LoadWeightBlob(weightsDir / weightFiles[i], blob, outError)) {
            return false;
        }
        weightChannels_[i] = blob.featureChannels;
        if (!UploadWeightBuffer(blob, weightBuffers_[i])) {
            outError = std::string("Failed to upload weight buffer ") + weightFiles[i];
            return false;
        }
    }

    return hybrid_.Initialize(ctx, shaderDir, outError);
}

void UpscalePipeline::Shutdown() {
    hybrid_.Shutdown();
    for (int i = 0; i < 2; ++i) {
        texFsFeat_[i].Reset();
        texFsPing_[i].Reset();
        texFsPong_[i].Reset();
    }
    texArtLuma4_.Reset();
    texArtPong_.Reset();
    texArtPing_.Reset();
    texArtConv0_.Reset();
    texUpscaled2x_.Reset();
    texPreclean_.Reset();
    for (auto& w : weightBuffers_) w.Reset();
    for (auto& p : psoFsrcnnx_) p.Reset();
    for (auto& arr : psoArtCnn_) {
        for (auto& p : arr) p.Reset();
    }
    psoArtCnnMerge_.Reset();
    psoDownscaleCas_.Reset();
    psoCnn2x_.Reset();
    psoPreclean_.Reset();
    rootSig_.Reset();
    ctx_ = nullptr;
}

bool UpscalePipeline::EnsureIntermediateTextures(uint32_t srcW, uint32_t srcH, UpscalePlan plan) {
    if (srcW == cachedSrcW_ && srcH == cachedSrcH_ && plan == cachedPlan_) {
        return true;
    }

    ctx_->WaitForGpu();
    for (int i = 0; i < 2; ++i) {
        texFsFeat_[i].Reset();
        texFsPing_[i].Reset();
        texFsPong_[i].Reset();
    }
    texArtLuma4_.Reset();
    texArtPong_.Reset();
    texArtPing_.Reset();
    texArtConv0_.Reset();
    texPreclean_.Reset();
    texUpscaled2x_.Reset();
    cachedSrcW_ = srcW;
    cachedSrcH_ = srcH;
    cachedPlan_ = plan;

    if (plan == UpscalePlan::Bypass || plan == UpscalePlan::Hybrid) {
        return true; // hybrid intermediates live in HybridStages
    }

    auto createTex = [&](uint32_t w, uint32_t h, DXGI_FORMAT fmt, Microsoft::WRL::ComPtr<ID3D12Resource>& outTex) -> bool {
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
        return SUCCEEDED(ctx_->Device()->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&outTex)));
    };

    if (plan == UpscalePlan::Neural2xFull || plan == UpscalePlan::Hybrid2xLowRes) {
        // Real pretrained FSRCNNX 8-0-4-1 (60 FPS): 6x (W x H RGBA16F) + 4ch sub-pixel luma + 2x RGB (legacy only)
        for (int i = 0; i < 2; ++i) {
            if (!createTex(srcW, srcH, DXGI_FORMAT_R16G16B16A16_FLOAT, texFsFeat_[i])) return false;
            if (!createTex(srcW, srcH, DXGI_FORMAT_R16G16B16A16_FLOAT, texFsPing_[i])) return false;
            if (!createTex(srcW, srcH, DXGI_FORMAT_R16G16B16A16_FLOAT, texFsPong_[i])) return false;
        }
        if (!createTex(srcW, srcH, DXGI_FORMAT_R16G16B16A16_FLOAT, texArtLuma4_)) return false;
        if (plan == UpscalePlan::Neural2xFull &&
            !createTex(srcW * 2, srcH * 2, DXGI_FORMAT_R8G8B8A8_UNORM, texUpscaled2x_)) return false;
        return true;
    }

    if (plan == UpscalePlan::ArtCnnUltra) {
        // Real ArtCNN C4F16: signed FP16 feature maps (2*W x 2*H) + 4ch sub-pixel luma (W x H) + 2x RGB output
        if (!createTex(srcW * 2, srcH * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, texArtConv0_)) return false;
        if (!createTex(srcW * 2, srcH * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, texArtPing_)) return false;
        if (!createTex(srcW * 2, srcH * 2, DXGI_FORMAT_R16G16B16A16_FLOAT, texArtPong_)) return false;
        if (!createTex(srcW, srcH, DXGI_FORMAT_R16G16B16A16_FLOAT, texArtLuma4_)) return false;
        if (!createTex(srcW * 2, srcH * 2, DXGI_FORMAT_R8G8B8A8_UNORM, texUpscaled2x_)) return false;
        return true;
    }

    if (!createTex(srcW, srcH, DXGI_FORMAT_R8G8B8A8_UNORM, texPreclean_)) return false;
    if (plan == UpscalePlan::Neural2xLite) {
        if (!createTex(srcW * 2, srcH * 2, DXGI_FORMAT_R8G8B8A8_UNORM, texUpscaled2x_)) return false;
    }
    return true;
}

// FSRCNNX 8-0-4-1 passes p0-p6: srcTex -> texArtLuma4_ (W x H x 4 sub-pixel luma), left in
// NON_PIXEL_SHADER_RESOURCE. Shared by Neural2xFull and the hybrid 2B tier. Uses descriptors 12..53.
void UpscalePipeline::RecordFsrcnnxCore(ID3D12GraphicsCommandList* cmd, ID3D12Resource* srcTex, uint32_t srcW,
                                        uint32_t srcH, const AppConfig& cfg) {
    auto* dev = ctx_->Device();
    ID3D12DescriptorHeap* heaps[] = { ctx_->SrvUavHeap() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(rootSig_.Get());
    const uint32_t gx12 = (srcW + 11) / 12;
    const uint32_t gy16 = (srcH + 15) / 16;

    PassConstants pcFs{};
    pcFs.srcW = srcW;
    pcFs.srcH = srcH;
    pcFs.dstW = srcW * 2;
    pcFs.dstH = srcH * 2;
    pcFs.sharpness = cfg.sharpness;

    uint32_t descSlot = 12; // 6 slots per pass (4 SRVs + 2 UAVs) * 8 passes = 48 slots (< 128)
    auto dispatchFs = [&](ID3D12PipelineState* pso,
                          ID3D12Resource* s0, ID3D12Resource* s1, ID3D12Resource* s2, ID3D12Resource* s3,
                          ID3D12Resource* u0, ID3D12Resource* u1,
                          uint32_t gx, uint32_t gy) {
        if (s0) CreateTexture2DSrv(dev, s0, ctx_->CpuHandle(descSlot + 0));
        if (s1) CreateTexture2DSrv(dev, s1, ctx_->CpuHandle(descSlot + 1));
        if (s2) CreateTexture2DSrv(dev, s2, ctx_->CpuHandle(descSlot + 2));
        if (s3) CreateTexture2DSrv(dev, s3, ctx_->CpuHandle(descSlot + 3));
        if (u0) CreateTexture2DUav(dev, u0, ctx_->CpuHandle(descSlot + 4));
        if (u1) CreateTexture2DUav(dev, u1, ctx_->CpuHandle(descSlot + 5));
        cmd->SetPipelineState(pso);
        cmd->SetComputeRoot32BitConstants(0, sizeof(PassConstants) / 4, &pcFs, 0);
        cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(descSlot));
        cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(descSlot + 4));
        cmd->Dispatch(gx, gy, 1);
        descSlot += 6;
    };

    auto transPair = [&](Microsoft::WRL::ComPtr<ID3D12Resource> pair[2], D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        Transition(cmd, pair[0].Get(), before, after);
        Transition(cmd, pair[1].Get(), before, after);
    };

    // Pass 0: srcTex -> texFsFeat_[0,1]
    dispatchFs(psoFsrcnnx_[0].Get(), srcTex, nullptr, nullptr, nullptr, texFsFeat_[0].Get(), texFsFeat_[1].Get(), gx12, gy16);
    transPair(texFsFeat_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Pass 1: texFsFeat_ -> texFsPing_ (MODEL21/22)
    dispatchFs(psoFsrcnnx_[1].Get(), texFsFeat_[0].Get(), texFsFeat_[1].Get(), nullptr, nullptr, texFsPing_[0].Get(), texFsPing_[1].Get(), gx12, gy16);
    transPair(texFsPing_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Pass 2: texFsPing_ -> texFsPong_ (MODEL1/2)
    dispatchFs(psoFsrcnnx_[2].Get(), texFsPing_[0].Get(), texFsPing_[1].Get(), nullptr, nullptr, texFsPong_[0].Get(), texFsPong_[1].Get(), gx12, gy16);
    transPair(texFsPing_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transPair(texFsPong_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Pass 3: texFsPong_ -> texFsPing_ (MODEL21/22)
    dispatchFs(psoFsrcnnx_[3].Get(), texFsPong_[0].Get(), texFsPong_[1].Get(), nullptr, nullptr, texFsPing_[0].Get(), texFsPing_[1].Get(), gx12, gy16);
    transPair(texFsPong_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transPair(texFsPing_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Pass 4: texFsPing_ -> texFsPong_ (MODEL1/2)
    dispatchFs(psoFsrcnnx_[4].Get(), texFsPing_[0].Get(), texFsPing_[1].Get(), nullptr, nullptr, texFsPong_[0].Get(), texFsPong_[1].Get(), gx12, gy16);
    transPair(texFsPing_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transPair(texFsPong_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Pass 5: 1x1 sub-band residuals (texFsPong_ + texFsFeat_ -> texFsPing_ = RES1/2)
    dispatchFs(psoFsrcnnx_[5].Get(), texFsPong_[0].Get(), texFsPong_[1].Get(), texFsFeat_[0].Get(), texFsFeat_[1].Get(),
               texFsPing_[0].Get(), texFsPing_[1].Get(), (srcW + 7) / 8, (srcH + 7) / 8);
    transPair(texFsPong_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transPair(texFsFeat_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transPair(texFsPing_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Pass 6: 3x3 sub-pixel conv (texFsPing_ -> texArtLuma4_)
    dispatchFs(psoFsrcnnx_[6].Get(), texFsPing_[0].Get(), texFsPing_[1].Get(), nullptr, nullptr, texArtLuma4_.Get(), nullptr, gx12, gy16);
    transPair(texFsPing_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    Transition(cmd, texArtLuma4_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
}

bool UpscalePipeline::Execute(ID3D12GraphicsCommandList* cmd,
                              ID3D12Resource* srcTex,
                              uint32_t srcW,
                              uint32_t srcH,
                              ID3D12Resource* dstTex,
                              uint32_t dstW,
                              uint32_t dstH,
                              const AppConfig& cfg) {
    if (!ctx_ || !cmd || !srcTex || !dstTex || srcW == 0 || srcH == 0 || dstW == 0 || dstH == 0) {
        return false;
    }

    const UpscalePlan plan = SelectUpscalePlan(srcW, srcH, dstW, dstH, cfg.mode);
    const RectU32 rect = ComputeContentRect(srcW, srcH, dstW, dstH);
    if (!EnsureIntermediateTextures(srcW, srcH, plan)) {
        return false;
    }
    if (plan != lastExecutedPlan_) hybrid_.ResetHistory(); // mode/plan switch: no stale history
    lastExecutedPlan_ = plan;

    if (IsHybridPlan(plan)) {
        auto* ts = ctx_->TimestampHeap();
        cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        // shortcut: the 2B grid is computed from the raw source (pre-AA lives inside HybridStages); 2B is off
        // by default (kHybrid2xMaxSrcHeight = 0). Feed it texAa if 2B is ever enabled.
        const bool grid = plan == UpscalePlan::Hybrid2xLowRes;
        const auto recordGrid = [&] { RecordFsrcnnxCore(cmd, srcTex, srcW, srcH, cfg); };
        if (!hybrid_.Execute(cmd, srcTex, srcW, srcH, dstTex, dstW, dstH, rect, cfg, plan,
                             grid ? texArtLuma4_.Get() : nullptr, recordGrid, ts)) {
            return false;
        }
        if (grid) {
            Transition(cmd, texArtLuma4_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        }
        cmd->EndQuery(ts, D3D12_QUERY_TYPE_TIMESTAMP, 6);
        return true;
    }

    ID3D12DescriptorHeap* heaps[] = { ctx_->SrvUavHeap() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(rootSig_.Get());

    auto* dev = ctx_->Device();
    auto* tsHeap = ctx_->TimestampHeap();

    // Timestamp slots (see kTsCount): 0=start, 1=after preclean, 2=after cnn, 3=after downscale+cas, 6=end
    cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0);

    // Descriptor layout in heap:
    // Pass 1 (Preclean):   [0]=srcTex SRV, [1]=unused, [2]=texPreclean UAV
    // Pass 2 (CNN 2x):     [3]=texPreclean SRV, [4]=weightBuf SRV, [5]=texUpscaled2x UAV
    // Pass 3 (Downscale):  [6]=input SRV, [7]=unused, [8]=dstTex UAV

    ID3D12Resource* downscaleSrc = srcTex;
    uint32_t downscaleSrcW = srcW;
    uint32_t downscaleSrcH = srcH;

    if (plan == UpscalePlan::Neural2xFull) {
        // Real pretrained FSRCNNX 8-0-4-1 (60 FPS real-time neural SR)
        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

        RecordFsrcnnxCore(cmd, srcTex, srcW, srcH, cfg);
        PassConstants pcFs{};
        pcFs.srcW = srcW;
        pcFs.srcH = srcH;
        pcFs.dstW = srcW * 2;
        pcFs.dstH = srcH * 2;
        pcFs.sharpness = cfg.sharpness;
        const uint32_t descSlot = 54; // right after the core passes (12 + 7 * 6)

        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 4); // FSRCNNX p0-p6 done (M0 core timing)

        // Pass 7: Depth-to-space 2x luma + BT.709 chroma merge -> texUpscaled2x_
        CreateTexture2DSrv(dev, srcTex, ctx_->CpuHandle(descSlot + 0));
        CreateTexture2DSrv(dev, texArtLuma4_.Get(), ctx_->CpuHandle(descSlot + 1));
        CreateTexture2DUav(dev, texUpscaled2x_.Get(), ctx_->CpuHandle(descSlot + 4));
        cmd->SetPipelineState(psoArtCnnMerge_.Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(PassConstants) / 4, &pcFs, 0);
        cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(descSlot));
        cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(descSlot + 4));
        cmd->Dispatch((srcW * 2 + 7) / 8, (srcH * 2 + 7) / 8, 1);
        Transition(cmd, texArtLuma4_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texUpscaled2x_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        downscaleSrc = texUpscaled2x_.Get();
        downscaleSrcW = srcW * 2;
        downscaleSrcH = srcH * 2;
        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
    } else if (plan == UpscalePlan::ArtCnnUltra) {
        // Real pretrained 6-layer ArtCNN C4F16 (Realistic3D) or ArtCNN C4F16_DS (Stylized)
        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

        const uint32_t prof = (cfg.profile == UpscaleProfile::Stylized) ? 1u : 0u;
        const uint32_t gx12 = (srcW + 11) / 12;
        const uint32_t gy16 = (srcH + 15) / 16;

        PassConstants pcArt{};
        pcArt.srcW = srcW;
        pcArt.srcH = srcH;
        pcArt.dstW = srcW * 2;
        pcArt.dstH = srcH * 2;
        pcArt.sharpness = cfg.sharpness;

        uint32_t descSlot = 12; // 6 slots per pass (4 SRVs + 2 UAVs)
        auto dispatchArt = [&](ID3D12PipelineState* pso, ID3D12Resource* in0, ID3D12Resource* in1, ID3D12Resource* outTex, uint32_t gx, uint32_t gy) {
            CreateTexture2DSrv(dev, in0, ctx_->CpuHandle(descSlot + 0));
            if (in1) {
                CreateTexture2DSrv(dev, in1, ctx_->CpuHandle(descSlot + 1));
            }
            CreateTexture2DUav(dev, outTex, ctx_->CpuHandle(descSlot + 4));
            cmd->SetPipelineState(pso);
            cmd->SetComputeRoot32BitConstants(0, sizeof(PassConstants) / 4, &pcArt, 0);
            cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(descSlot));
            cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(descSlot + 4));
            cmd->Dispatch(gx, gy, 1);
            descSlot += 6;
        };

        // Pass 0: srcTex -> texArtConv0_
        dispatchArt(psoArtCnn_[prof][0].Get(), srcTex, nullptr, texArtConv0_.Get(), gx12, gy16);
        Transition(cmd, texArtConv0_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 1: texArtConv0_ -> texArtPing_
        dispatchArt(psoArtCnn_[prof][1].Get(), texArtConv0_.Get(), nullptr, texArtPing_.Get(), gx12, gy16);
        Transition(cmd, texArtPing_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 2: texArtPing_ -> texArtPong_
        dispatchArt(psoArtCnn_[prof][2].Get(), texArtPing_.Get(), nullptr, texArtPong_.Get(), gx12, gy16);
        Transition(cmd, texArtPing_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texArtPong_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 3: texArtPong_ -> texArtPing_
        dispatchArt(psoArtCnn_[prof][3].Get(), texArtPong_.Get(), nullptr, texArtPing_.Get(), gx12, gy16);
        Transition(cmd, texArtPong_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texArtPing_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 4: texArtPing_ -> texArtPong_
        dispatchArt(psoArtCnn_[prof][4].Get(), texArtPing_.Get(), nullptr, texArtPong_.Get(), gx12, gy16);
        Transition(cmd, texArtPing_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texArtPong_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 5: texArtPong_ -> texArtPing_ (conv2d_5)
        dispatchArt(psoArtCnn_[prof][5].Get(), texArtPong_.Get(), nullptr, texArtPing_.Get(), gx12, gy16);
        Transition(cmd, texArtPong_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texArtPing_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 6: texArtPing_ (conv2d_5) + texArtConv0_ (skip) -> texArtLuma4_ (W x H)
        dispatchArt(psoArtCnn_[prof][6].Get(), texArtPing_.Get(), texArtConv0_.Get(), texArtLuma4_.Get(), gx12, gy16);
        Transition(cmd, texArtPing_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texArtConv0_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texArtLuma4_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 7: Depth-to-space 2x luma + BT.709 chroma merge -> texUpscaled2x_ (2*W x 2*H)
        dispatchArt(psoArtCnnMerge_.Get(), srcTex, texArtLuma4_.Get(), texUpscaled2x_.Get(), (srcW * 2 + 7) / 8, (srcH * 2 + 7) / 8);
        Transition(cmd, texArtLuma4_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        Transition(cmd, texUpscaled2x_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        downscaleSrc = texUpscaled2x_.Get();
        downscaleSrcW = srcW * 2;
        downscaleSrcH = srcH * 2;
        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
    } else {
        if (plan != UpscalePlan::Bypass) {
            // Pass 1: Pre-clean
            CreateTexture2DSrv(dev, srcTex, ctx_->CpuHandle(0));
            CreateTexture2DUav(dev, texPreclean_.Get(), ctx_->CpuHandle(2));

            PassConstants pc{};
            pc.srcW = srcW;
            pc.srcH = srcH;
            pc.dstW = srcW;
            pc.dstH = srcH;
            pc.sharpness = cfg.sharpness;

            cmd->SetPipelineState(psoPreclean_.Get());
            cmd->SetComputeRoot32BitConstants(0, sizeof(PassConstants) / 4, &pc, 0);
            cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(0));
            cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(2));
            cmd->Dispatch((srcW + 7) / 8, (srcH + 7) / 8, 1);

            Transition(cmd, texPreclean_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            downscaleSrc = texPreclean_.Get();
        }
        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 1);

        if (plan == UpscalePlan::Neural2xLite) {
            const uint32_t profileIdx = (cfg.profile == UpscaleProfile::Stylized) ? 1u : 0u;
            const uint32_t slot = profileIdx * 2 + 1u;
            auto* wBuf = weightBuffers_[slot].Get();
            const uint32_t elemCount = static_cast<uint32_t>(wBuf->GetDesc().Width / sizeof(uint16_t));

            CreateTexture2DSrv(dev, texPreclean_.Get(), ctx_->CpuHandle(3));
            CreateStructuredBufferSrv(dev, wBuf, elemCount, ctx_->CpuHandle(4));
            CreateTexture2DUav(dev, texUpscaled2x_.Get(), ctx_->CpuHandle(5));

            PassConstants pc{};
            pc.srcW = srcW;
            pc.srcH = srcH;
            pc.dstW = srcW * 2;
            pc.dstH = srcH * 2;
            pc.param0 = weightChannels_[slot];
            pc.sharpness = cfg.sharpness;

            cmd->SetPipelineState(psoCnn2x_.Get());
            cmd->SetComputeRoot32BitConstants(0, sizeof(PassConstants) / 4, &pc, 0);
            cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(3));
            cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(5));
            cmd->Dispatch((srcW + 7) / 8, (srcH + 7) / 8, 1);

            Transition(cmd, texUpscaled2x_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            downscaleSrc = texUpscaled2x_.Get();
            downscaleSrcW = srcW * 2;
            downscaleSrcH = srcH * 2;
        }
        cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 2);
    }

    // Pass 3: Downscale + Anti-Ringing CAS + Pillarbox/Letterbox (or Bypass)
    CreateTexture2DSrv(dev, downscaleSrc, ctx_->CpuHandle(6));
    CreateTexture2DUav(dev, dstTex, ctx_->CpuHandle(10));

    PassConstants pc3{};
    pc3.srcW = downscaleSrcW;
    pc3.srcH = downscaleSrcH;
    pc3.dstW = dstW;
    pc3.dstH = dstH;
    pc3.rectX = rect.x;
    pc3.rectY = rect.y;
    pc3.rectW = rect.width;
    pc3.rectH = rect.height;
    const bool exact1to1 = (plan == UpscalePlan::Bypass && downscaleSrcW == rect.width && downscaleSrcH == rect.height);
    pc3.param0 = exact1to1 ? 0u : 1u;
    pc3.sharpness = (plan == UpscalePlan::Bypass) ? 0.0f : cfg.sharpness;

    cmd->SetPipelineState(psoDownscaleCas_.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(PassConstants) / 4, &pc3, 0);
    cmd->SetComputeRootDescriptorTable(1, ctx_->GpuHandle(6));
    cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(10));
    cmd->Dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);

    // Restore intermediate textures back to UAV for next frame
    if (plan == UpscalePlan::Direct1x || plan == UpscalePlan::Neural2xLite) {
        Transition(cmd, texPreclean_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    if (plan == UpscalePlan::Neural2xFull || plan == UpscalePlan::ArtCnnUltra || plan == UpscalePlan::Neural2xLite) {
        Transition(cmd, texUpscaled2x_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 3);
    cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 6);
    return true;
}

void UpscalePipeline::EndFrame(ID3D12GraphicsCommandList* cmd) {
    if (!ctx_ || !ctx_->TimestampHeap()) return;
    cmd->EndQuery(ctx_->TimestampHeap(), D3D12_QUERY_TYPE_TIMESTAMP, 7);
    cmd->ResolveQueryData(ctx_->TimestampHeap(), D3D12_QUERY_TYPE_TIMESTAMP, 0, kTsCount, ctx_->TimestampReadback(), 0);
}

void UpscalePipeline::ResolveTimings() {
    if (!ctx_ || !ctx_->TimestampReadback() || ctx_->TimestampFrequency() == 0) {
        return;
    }
    uint64_t* ts = nullptr;
    D3D12_RANGE range{ 0, kTsCount * sizeof(uint64_t) };
    if (FAILED(ctx_->TimestampReadback()->Map(0, &range, reinterpret_cast<void**>(&ts)))) {
        return;
    }
    const double invFreqMs = 1000.0 / static_cast<double>(ctx_->TimestampFrequency());
    auto ms = [&](uint32_t from, uint32_t to) {
        return ts[to] > ts[from] ? static_cast<float>((ts[to] - ts[from]) * invFreqMs) : 0.0f;
    };
    PipelineTimings t{};
    const UpscalePlan p = lastExecutedPlan_;
    if (p == UpscalePlan::Hybrid || p == UpscalePlan::Hybrid2xLowRes) {
        t.preAaMs = ms(0, 1);
        t.detailMs = ms(1, 2);
        t.upscaleMs = ms(2, 3);
        t.flowMs = ms(3, 4);
        t.temporalMs = ms(4, 5);
    } else {
        t.precleanMs = (p == UpscalePlan::Bypass) ? 0.0f : ms(0, 1);
        const bool cnn = (p == UpscalePlan::Neural2xFull || p == UpscalePlan::ArtCnnUltra || p == UpscalePlan::Neural2xLite);
        t.cnnMs = cnn ? ms(1, 2) : 0.0f;
        t.downscaleCasMs = ms(2, 3);
        t.fsrcnnxCoreMs = (p == UpscalePlan::Neural2xFull) ? ms(1, 4) : 0.0f;
    }
    t.totalMs = ms(0, 6);
    t.backBufferCopyMs = ms(6, 7);
    lastTimings_ = t;
    D3D12_RANGE empty{ 0, 0 };
    ctx_->TimestampReadback()->Unmap(0, &empty);
}

} // namespace xeniphs
