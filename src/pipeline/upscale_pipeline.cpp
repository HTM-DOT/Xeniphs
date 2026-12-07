#include "pipeline/upscale_pipeline.h"
#include <cstring>
#include <fstream>
#include <vector>

namespace xeniphs {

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

bool LoadFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& outBytes, std::string& outError) {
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

void Transition(ID3D12GraphicsCommandList* cmd, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(1, &b);
}

void CreateTexture2DSrv(ID3D12Device* dev, ID3D12Resource* res, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_SHADER_RESOURCE_VIEW_DESC d{};
    d.Format = res->GetDesc().Format;
    d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    d.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(res, &d, handle);
}

void CreateTexture2DUav(ID3D12Device* dev, ID3D12Resource* res, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
    d.Format = res->GetDesc().Format;
    d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    d.Texture2D.MipSlice = 0;
    dev->CreateUnorderedAccessView(res, nullptr, &d, handle);
}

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
    // [1] Descriptor table: t0, t1 (2 SRVs)
    // [2] Descriptor table: u0 (1 UAV)
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 2;
    srvRange.BaseShaderRegister = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 1;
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

    return true;
}

void UpscalePipeline::Shutdown() {
    texUpscaled2x_.Reset();
    texPreclean_.Reset();
    for (auto& w : weightBuffers_) w.Reset();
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
    texPreclean_.Reset();
    texUpscaled2x_.Reset();
    cachedSrcW_ = srcW;
    cachedSrcH_ = srcH;
    cachedPlan_ = plan;

    if (plan == UpscalePlan::Bypass) {
        return true;
    }

    auto createTex = [&](uint32_t w, uint32_t h, Microsoft::WRL::ComPtr<ID3D12Resource>& outTex) -> bool {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.Width = w;
        desc.Height = h;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        return SUCCEEDED(ctx_->Device()->CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&outTex)));
    };

    if (!createTex(srcW, srcH, texPreclean_)) return false;
    if (plan == UpscalePlan::Neural2xFull || plan == UpscalePlan::Neural2xLite) {
        if (!createTex(srcW * 2, srcH * 2, texUpscaled2x_)) return false;
    }
    return true;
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
    lastExecutedPlan_ = plan;

    ID3D12DescriptorHeap* heaps[] = { ctx_->SrvUavHeap() };
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(rootSig_.Get());

    auto* dev = ctx_->Device();
    auto* tsHeap = ctx_->TimestampHeap();

    // Timestamp slots: 0=start, 1=after preclean, 2=after cnn, 3=after downscale+cas
    cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0);

    // Descriptor layout in heap:
    // Pass 1 (Preclean):   [0]=srcTex SRV, [1]=unused, [2]=texPreclean UAV
    // Pass 2 (CNN 2x):     [3]=texPreclean SRV, [4]=weightBuf SRV, [5]=texUpscaled2x UAV
    // Pass 3 (Downscale):  [6]=input SRV, [7]=unused, [8]=dstTex UAV

    ID3D12Resource* downscaleSrc = srcTex;
    uint32_t downscaleSrcW = srcW;
    uint32_t downscaleSrcH = srcH;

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

    if (plan == UpscalePlan::Neural2xFull || plan == UpscalePlan::Neural2xLite) {
        const uint32_t profileIdx = (cfg.profile == UpscaleProfile::Stylized) ? 1u : 0u;
        const uint32_t tierIdx = (plan == UpscalePlan::Neural2xLite) ? 1u : 0u;
        const uint32_t slot = profileIdx * 2 + tierIdx;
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

    // Pass 3: Downscale + Anti-Ringing CAS + Pillarbox/Letterbox (or Bypass)
    CreateTexture2DSrv(dev, downscaleSrc, ctx_->CpuHandle(6));
    CreateTexture2DUav(dev, dstTex, ctx_->CpuHandle(8));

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
    cmd->SetComputeRootDescriptorTable(2, ctx_->GpuHandle(8));
    cmd->Dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);

    // Restore intermediate textures back to UAV for next frame
    if (plan != UpscalePlan::Bypass) {
        Transition(cmd, texPreclean_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    if (plan == UpscalePlan::Neural2xFull || plan == UpscalePlan::Neural2xLite) {
        Transition(cmd, texUpscaled2x_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    cmd->EndQuery(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 3);
    cmd->ResolveQueryData(tsHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 4, ctx_->TimestampReadback(), 0);
    return true;
}

void UpscalePipeline::ResolveTimings() {
    if (!ctx_ || !ctx_->TimestampReadback() || ctx_->TimestampFrequency() == 0) {
        return;
    }
    uint64_t* ts = nullptr;
    D3D12_RANGE range{ 0, 4 * sizeof(uint64_t) };
    if (SUCCEEDED(ctx_->TimestampReadback()->Map(0, &range, reinterpret_cast<void**>(&ts)))) {
        const double invFreqMs = 1000.0 / static_cast<double>(ctx_->TimestampFrequency());
        lastTimings_.precleanMs = (lastExecutedPlan_ == UpscalePlan::Bypass)
            ? 0.0f
            : static_cast<float>((ts[1] - ts[0]) * invFreqMs);
        lastTimings_.cnnMs = (lastExecutedPlan_ == UpscalePlan::Neural2xFull || lastExecutedPlan_ == UpscalePlan::Neural2xLite)
            ? static_cast<float>((ts[2] - ts[1]) * invFreqMs)
            : 0.0f;
        lastTimings_.downscaleCasMs = static_cast<float>((ts[3] - ts[2]) * invFreqMs);
        lastTimings_.totalMs = static_cast<float>((ts[3] - ts[0]) * invFreqMs);
        D3D12_RANGE empty{ 0, 0 };
        ctx_->TimestampReadback()->Unmap(0, &empty);
    }
}

} // namespace xeniphs
