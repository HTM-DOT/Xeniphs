// Xeniphs Phase 1b v2 — Stage 4a.4: one 256-thread group sums the per-group luma deltas and raises the
// scene-cut flag when the mean absolute quarter-res luma delta exceeds 0.18 (spec Stage 4 hard reset).
// No FP16: uint sums (< 2^32, see flow_median), one FP32 division by qw*qh >= 1.
#include "hybrid_common.hlsli"

Texture2D<uint> GroupSums : register(t0);
RWTexture2D<uint> SceneCut : register(u0);

groupshared uint gTotal;

[numthreads(256, 1, 1)]
void main(uint gi : SV_GroupIndex) {
    if (gi == 0) gTotal = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint qw = (SrcW + 3) / 4, qh = (SrcH + 3) / 4;
    const uint gw = (qw + 7) / 8, gh = (qh + 7) / 8;
    uint local = 0;
    for (uint i = gi; i < gw * gh; i += 256) local += GroupSums.Load(int3(i % gw, i / gw, 0));
    InterlockedAdd(gTotal, local);
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0) {
        const float mean = float(gTotal) / (1024.0 * float(qw * qh));
        SceneCut[uint2(0, 0)] = mean > 0.18 ? 1u : 0u;
    }
}
