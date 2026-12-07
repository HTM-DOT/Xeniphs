// Xeniphs Phase 1b v2 — Stage 4a.1: 4x4 box downsample of Stage 1 luma to quarter resolution (R16F).
// FP16: each of the 16 terms is pre-scaled by 1/16, so the running sum stays in [0,1].
#include "hybrid_common.hlsli"

Texture2D<float4> AaRgba : register(t0);
RWTexture2D<float> QLuma : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    const uint2 q = uint2((SrcW + 3) / 4, (SrcH + 3) / 4);
    if (dtid.x >= q.x || dtid.y >= q.y) return;
    half sum = 0.0h;
    [unroll] for (uint y = 0; y < 4; ++y) {
        [unroll] for (uint x = 0; x < 4; ++x) {
            const uint2 p = min(dtid.xy * 4 + uint2(x, y), uint2(SrcW - 1, SrcH - 1));
            sum += Luma709(half3(AaRgba.Load(int3(p, 0)).rgb)) * half(1.0 / 16.0);
        }
    }
    QLuma[dtid.xy] = float(sum);
}
