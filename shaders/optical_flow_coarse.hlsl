// Xeniphs Phase 1b v2 — Stage 4a.2: coarse block-matching optical flow at quarter resolution.
// 5x5-block SAD over radius 4 (= +-16 source px): coarse-to-fine search (step-2 grid, 25 candidates, then the
// 8 neighbors of the best; 33 SADs instead of 81), then parabolic sub-pixel refinement.
// Output: motion in SOURCE-pixel units, content at p in the current frame was at p - mv in the previous one.
// Static bias: every candidate pays 0.02 per quarter-pixel of displacement and sub-pixel offsets under
// 0.25 qpx snap to 0, so flat or noisy static areas resolve to exactly zero motion (exact history fetch).
// SADs accumulate in FP32: a 25-term sum near 25 has FP16 spacing 0.016, coarser than the bias.
#include "hybrid_common.hlsli"

Texture2D<float> QCur : register(t0);
Texture2D<float> QPrev : register(t1);
RWTexture2D<float2> MvRaw : register(u0);

#define TILE 8
#define RAD 4
#define BLK 2
#define PH (BLK + RAD)
#define PS (TILE + 2 * PH)
#define CS (TILE + 2 * BLK)

groupshared half gPrev[PS][PS];
groupshared half gCur[CS][CS];

float Sad(int2 t, int2 d) {
    float s = 0.0;
    [unroll] for (int by = -BLK; by <= BLK; ++by) {
        [unroll] for (int bx = -BLK; bx <= BLK; ++bx) {
            const int2 c = t + int2(bx, by);
            s += float(abs(gCur[c.y + BLK][c.x + BLK] - gPrev[c.y + d.y + PH][c.x + d.x + PH]));
        }
    }
    return s;
}

float SubPixel(float sl, float sc, float sr) {
    const float curv = sl - 2.0 * sc + sr;
    if (curv <= 0.05) return 0.0;
    const float off = clamp((sl - sr) / (2.0 * curv), -0.5, 0.5);
    return abs(off) < 0.25 ? 0.0 : off;
}

[numthreads(TILE, TILE, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const int2 q = int2((SrcW + 3) / 4, (SrcH + 3) / 4);
    const int2 origin = int2(gid.xy) * TILE;
    for (uint y = gtid.y; y < PS; y += TILE) {
        for (uint x = gtid.x; x < PS; x += TILE) {
            const int2 p = clamp(origin + int2(x, y) - PH, int2(0, 0), q - 1);
            gPrev[y][x] = half(QPrev.Load(int3(p, 0)));
        }
    }
    for (uint y2 = gtid.y; y2 < CS; y2 += TILE) {
        for (uint x2 = gtid.x; x2 < CS; x2 += TILE) {
            const int2 p = clamp(origin + int2(x2, y2) - BLK, int2(0, 0), q - 1);
            gCur[y2][x2] = half(QCur.Load(int3(p, 0)));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= uint(q.x) || dtid.y >= uint(q.y)) return;

    const int2 t = int2(gtid.xy);
    int2 best = int2(0, 0);
    float bestCost = Sad(t, best);
    for (int dy = -RAD; dy <= RAD; dy += 2) {
        for (int dx = -RAD; dx <= RAD; dx += 2) {
            const float cost = Sad(t, int2(dx, dy)) + 0.02 * float(abs(dx) + abs(dy));
            if (cost < bestCost) {
                bestCost = cost;
                best = int2(dx, dy);
            }
        }
    }
    const int2 coarse = best;
    [unroll] for (int k = 0; k < 9; ++k) {
        const int2 d = clamp(coarse + int2(k % 3 - 1, k / 3 - 1), -RAD, RAD);
        const float cost = Sad(t, d) + 0.02 * float(abs(d.x) + abs(d.y));
        if (cost < bestCost) {
            bestCost = cost;
            best = d;
        }
    }
    const float sc = Sad(t, best);
    float2 off = float2(0.0, 0.0);
    if (abs(best.x) < RAD) off.x = SubPixel(Sad(t, best - int2(1, 0)), sc, Sad(t, best + int2(1, 0)));
    if (abs(best.y) < RAD) off.y = SubPixel(Sad(t, best - int2(0, 1)), sc, Sad(t, best + int2(0, 1)));
    MvRaw[dtid.xy] = -(float2(best) + off) * 4.0;
}
