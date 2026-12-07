// Xeniphs Phase 1b v2 — Stage 1: source-resolution morphological AA + text/HUD protection mask.
// Output: rgb = anti-aliased color, a = text_mask in [0,1].
// FP16 ranges: luma and color in [0,1]; contrast/gradients in [-1,1]; span distances <= 8 (exact in FP16).
#include "hybrid_common.hlsli"

Texture2D<float4> SrcTex : register(t0);
RWTexture2D<float4> AaOut : register(u0);

#define TILE 16
#define HALO 8
#define TS (TILE + 2 * HALO)

groupshared half gLuma[TS][TS];

half L(int2 t) { return gLuma[t.y][t.x]; }

half3 LoadRgb(int2 p) {
    p = clamp(p, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return half3(SrcTex.Load(int3(p, 0)).rgb);
}

[numthreads(TILE, TILE, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const int2 base = int2(gid.xy) * TILE - HALO;
    for (uint y = gtid.y; y < TS; y += TILE) {
        for (uint x = gtid.x; x < TS; x += TILE) {
            gLuma[y][x] = Luma709(LoadRgb(base + int2(x, y)));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

    const int2 t = int2(gtid.xy) + HALO;
    const half m = L(t);
    const half n = L(t + int2(0, -1)), s = L(t + int2(0, 1)), w = L(t + int2(-1, 0)), e = L(t + int2(1, 0));
    const half nw = L(t + int2(-1, -1)), ne = L(t + int2(1, -1)), sw = L(t + int2(-1, 1)), se = L(t + int2(1, 1));

    // Text/HUD mask: high local contrast where the center is an outlier against >= 5 of its 8 neighbors
    // (thin 1 px strokes, glyph stems, UI borders). A straight geometric edge has 3 differing neighbors and the
    // end pixel of a stair-step has 4, so >= 5 keeps AA on aliased geometry.
    const half mn = min(m, min(min(min(n, s), min(w, e)), min(min(nw, ne), min(sw, se))));
    const half mx = max(m, max(max(max(n, s), max(w, e)), max(max(nw, ne), max(sw, se))));
    const half contrast = mx - mn;
    const half thr = 0.5h * contrast;
    const uint outliers = uint(abs(n - m) > thr) + uint(abs(s - m) > thr) + uint(abs(w - m) > thr) + uint(abs(e - m) > thr) +
                          uint(abs(nw - m) > thr) + uint(abs(ne - m) > thr) + uint(abs(sw - m) > thr) + uint(abs(se - m) > thr);
    // Alternating transition: on some axis both opposite neighbors sit on the same side of the center
    // (a 1 px stem/bar crossing), which a step edge never does. Catches dense glyph crossings like '#'.
    const bool stem = ((n - m) * (s - m) > thr * thr && min(abs(n - m), abs(s - m)) > thr) ||
                      ((w - m) * (e - m) > thr * thr && min(abs(w - m), abs(e - m)) > thr) ||
                      ((nw - m) * (se - m) > thr * thr && min(abs(nw - m), abs(se - m)) > thr) ||
                      ((ne - m) * (sw - m) > thr * thr && min(abs(ne - m), abs(sw - m)) > thr);
    const half mask = (outliers >= 5u || stem) ? saturate((contrast - 0.35h) * 10.0h) : 0.0h;

    const half3 rgbM = LoadRgb(int2(dtid.xy));
    half3 outRgb = rgbM;

    const half crossMax = max(m, max(max(n, s), max(w, e)));
    const half crossMin = min(m, min(min(n, s), min(w, e)));
    if (crossMax - crossMin >= half(EdgeThreshold)) {
        const half edgeH = abs(nw + sw - 2.0h * w) + 2.0h * abs(n + s - 2.0h * m) + abs(ne + se - 2.0h * e);
        const half edgeV = abs(nw + ne - 2.0h * n) + 2.0h * abs(w + e - 2.0h * m) + abs(sw + se - 2.0h * s);
        const bool horz = edgeH >= edgeV; // luma changes along y: the edge runs along x
        const half l1 = horz ? n : w;
        const half l2 = horz ? s : e;
        const half g1 = l1 - m, g2 = l2 - m;
        const bool side1 = abs(g1) >= abs(g2);
        const half gScaled = 0.25h * max(abs(g1), abs(g2));
        const half lAvg = 0.5h * ((side1 ? l1 : l2) + m);
        const int2 across = horz ? int2(0, side1 ? -1 : 1) : int2(side1 ? -1 : 1, 0);
        const int2 along = horz ? int2(1, 0) : int2(0, 1);

        // Trace the edge span both ways (up to 8 taps, all in groupshared) to find where it ends.
        half endN = 0.0h, endP = 0.0h;
        int dN = 8, dP = 8;
        bool doneN = false, doneP = false;
        [unroll]
        for (int i = 1; i <= 8; ++i) {
            if (!doneN) {
                const int2 q = t - along * i;
                endN = 0.5h * (L(q) + L(q + across)) - lAvg;
                doneN = abs(endN) >= gScaled;
                dN = i;
            }
            if (!doneP) {
                const int2 q = t + along * i;
                endP = 0.5h * (L(q) + L(q + across)) - lAvg;
                doneP = abs(endP) >= gScaled;
                dP = i;
            }
        }
        const bool nearN = dN < dP;
        const half dist = half(min(dN, dP));
        const half span = half(dN + dP);
        const half endChosen = nearN ? endN : endP;
        const bool correct = ((m - lAvg) < 0.0h) != (endChosen < 0.0h);
        half blend = correct ? (0.5h - dist / span) : 0.0h; // span = dN + dP >= 2: no division guard needed
        // Only hard (aliased) steps: the luma jump must happen within one pixel. An edge the game already
        // antialiased keeps changing one pixel further out on either side; blending it again only blurs.
        const half lSide = side1 ? l1 : l2;
        const half spread = abs(L(t + 2 * across) - lSide) + abs(L(t - across) - m);
        const half hard = saturate(1.5h - 2.0h * spread / max(abs(lSide - m), 0.004h));
        blend = max(blend, 0.0h) * (1.0h - mask) * hard; // never smear text/HUD strokes
        outRgb = lerp(rgbM, LoadRgb(int2(dtid.xy) + across), blend);
    }

    AaOut[dtid.xy] = float4(float3(saturate(outRgb)), float(mask));
}
