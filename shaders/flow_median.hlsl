// Xeniphs Phase 1b v2 — Stage 4a.3: 3x3 per-component median of the coarse flow (outlier rejection), plus
// per-group sums of |luma(cur) - luma(prev)| x 1024 at quarter resolution for the scene-cut detector.
// Max per-group sum: 64 px x 1024 = 65536; whole 720p frame 57600 x 1024 < 2^32.
// No FP16 intermediates: motion (|mv| <= 18 src px) and luma deltas are FP32, sums are uint.
#include "hybrid_common.hlsli"

Texture2D<float2> MvRaw : register(t0);
Texture2D<float> QCur : register(t1);
Texture2D<float> QPrev : register(t2);
RWTexture2D<float2> Mv : register(u0);
RWTexture2D<uint> GroupSums : register(u1);

groupshared uint gSum;

float Median9(float v[9]) {
    [unroll] for (int i = 1; i < 9; ++i) {
        [unroll] for (int j = i; j > 0; --j) {
            const float a = v[j - 1], b = v[j];
            v[j - 1] = min(a, b);
            v[j] = max(a, b);
        }
    }
    return v[4];
}

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex, uint3 dtid : SV_DispatchThreadID) {
    if (gi == 0) gSum = 0;
    GroupMemoryBarrierWithGroupSync();

    const int2 q = int2((SrcW + 3) / 4, (SrcH + 3) / 4);
    const bool inside = dtid.x < uint(q.x) && dtid.y < uint(q.y);
    if (inside) {
        float vx[9], vy[9];
        [unroll] for (int k = 0; k < 9; ++k) {
            const int2 p = clamp(int2(dtid.xy) + int2(k % 3 - 1, k / 3 - 1), int2(0, 0), q - 1);
            const float2 m = MvRaw.Load(int3(p, 0));
            vx[k] = m.x;
            vy[k] = m.y;
        }
        Mv[dtid.xy] = float2(Median9(vx), Median9(vy));
        const float d = abs(QCur.Load(int3(dtid.xy, 0)) - QPrev.Load(int3(dtid.xy, 0)));
        InterlockedAdd(gSum, uint(saturate(d) * 1024.0 + 0.5));
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0) GroupSums[gid.xy] = gSum;
}
