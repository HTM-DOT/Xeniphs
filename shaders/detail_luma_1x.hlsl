// Xeniphs Phase 1b v2 — Stage 2A: 1x fused structure-aware luma restorer (no pretrained 1x weights in repo).
// Two fused stages on a 5x5 groupshared window: unsharp micro-contrast, then directional edge steepening
// across the dominant gradient axis. Clamped to the local 3x3 min/max (no overshoot, no ringing) and
// suppressed where text_mask > 0.5 (already crisp). FP16: luma in [0,1], differences in [-1,1], gain <= 1.
#include "hybrid_common.hlsli"

Texture2D<float4> AaRgba : register(t0); // rgb = AA color, a = text_mask
RWTexture2D<float> DetailLuma : register(u0);

#define TILE 16
#define HALO 2
#define TS (TILE + 2 * HALO)

groupshared half gLuma[TS][TS];

half L(int2 t) { return gLuma[t.y][t.x]; }

[numthreads(TILE, TILE, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const int2 base = int2(gid.xy) * TILE - HALO;
    for (uint y = gtid.y; y < TS; y += TILE) {
        for (uint x = gtid.x; x < TS; x += TILE) {
            const int2 p = clamp(base + int2(x, y), int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
            gLuma[y][x] = Luma709(half3(AaRgba.Load(int3(p, 0)).rgb));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

    const int2 t = int2(gtid.xy) + HALO;
    const half m = L(t);

    // Stage 1: unsharp micro-contrast against a 5x5 binomial blur.
    const half k[5] = { 1.0h, 4.0h, 6.0h, 4.0h, 1.0h };
    half blur = 0.0h;
    [unroll] for (int dy = -2; dy <= 2; ++dy) {
        half row = 0.0h;
        [unroll] for (int dx = -2; dx <= 2; ++dx) row += k[dx + 2] * L(t + int2(dx, dy));
        blur += k[dy + 2] * row;
    }
    blur *= half(1.0 / 256.0);
    const half gain = half(DetailGain);
    half v = m + gain * (m - blur);

    // Stage 2: steepen across the dominant gradient axis (pull away from the axis midpoint).
    const half n = L(t + int2(0, -1)), s = L(t + int2(0, 1)), w = L(t + int2(-1, 0)), e = L(t + int2(1, 0));
    const half nw = L(t + int2(-1, -1)), ne = L(t + int2(1, -1)), sw = L(t + int2(-1, 1)), se = L(t + int2(1, 1));
    const half gx = (ne + 2.0h * e + se) - (nw + 2.0h * w + sw);
    const half gy = (sw + 2.0h * s + se) - (nw + 2.0h * n + ne);
    const half mn = min(m, min(min(min(n, s), min(w, e)), min(min(nw, ne), min(sw, se))));
    const half mx = max(m, max(max(max(n, s), max(w, e)), max(max(nw, ne), max(sw, se))));
    if (mx - mn > half(EdgeThreshold) * 0.5h) {
        const half mid = (abs(gx) >= abs(gy)) ? 0.5h * (w + e) : 0.5h * (n + s);
        v = mid + (v - mid) * (1.0h + gain);
    }
    v = clamp(v, mn, mx);

    const half mask = half(AaRgba.Load(int3(dtid.xy, 0)).a);
    v = lerp(v, m, saturate((mask - 0.5h) * 4.0h));
    DetailLuma[dtid.xy] = float(saturate(v));
}
