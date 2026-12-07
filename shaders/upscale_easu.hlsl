// Xeniphs Phase 1b v2 — Stage 3a: direct-to-target luma upscale + smooth chroma.
// Luma: separable Lanczos-3 (6x6 taps), clamped to the inner 4x4 range against ringing. Measured against native
// 1080p screenshots (tools/compare_upscale.py), it is sharper and more faithful than the 12-tap EASU it
// replaced. (The file keeps its name so the build and PSO wiring stay unchanged.)
// Output (output res): rgb = upscaled color, a = text_mask. Black outside the content rect.
// Ranges: luma/color [0,1]; Lanczos weights and sums in FP32 (negative lobes); output saturated.
#include "hybrid_common.hlsli"

Texture2D<float4> AaRgba : register(t0);
// t1 unused (was the 1x detail luma)
Texture2D<float4> FsGrid : register(t2);
RWTexture2D<float4> Upscaled : register(u0);

uint2 LumaSize() {
    return (Flags & FLAG_FSRCNNX_GRID) ? uint2(SrcW * 2, SrcH * 2) : uint2(SrcW, SrcH);
}

float LoadLuma(int2 q, int2 sz) {
    q = clamp(q, int2(0, 0), sz - 1);
    if (Flags & FLAG_FSRCNNX_GRID) {
        const float4 v = FsGrid.Load(int3(q >> 1, 0));
        return v[uint(q.y & 1) * 2u + uint(q.x & 1)];
    }
    return float(Luma709(half3(AaRgba.Load(int3(q, 0)).rgb)));
}

half4 LoadAa(int2 p) {
    p = clamp(p, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return half4(AaRgba.Load(int3(p, 0)));
}

// Lanczos-3 weights for the 6 taps at offsets k - f, k = -2..3, from one sin/cos pair:
// sin(pi(k - f)) = (-1)^(k+1) sin(pi f) and sin(pi(k - f)/3) by angle subtraction.
void Lanczos3Weights(float f, out float w[6]) {
    static const float sk[6] = {-0.8660254, -0.8660254, 0.0, 0.8660254, 0.8660254, 0.0};
    static const float ck[6] = {-0.5, 0.5, 1.0, 0.5, -0.5, -1.0};
    const float s1 = sin(3.14159265 * f);
    float s3, c3;
    sincos(1.04719755 * f, s3, c3);
    [unroll] for (int t = 0; t < 6; ++t) {
        const float x = float(t - 2) - f;
        const float sinPx = ((t & 1) ? 1.0 : -1.0) * s1; // (-1)^(k+1), k = t - 2
        const float sinPx3 = sk[t] * c3 - ck[t] * s3;
        w[t] = abs(x) < 1e-4 ? 1.0 : 3.0 * sinPx * sinPx3 / (9.8696044 * x * x);
    }
}

#define GROUP 16
#define LT 28 // luma tile: covers 6-tap support for 16 output px up to a 1.37x source/output ratio
groupshared float gLuma[LT][LT];
groupshared float gH[LT][GROUP];   // horizontal Lanczos pass, per tile row and output column
groupshared float gMin[LT][GROUP]; // min/max of the inner 4 taps of that row (anti-ringing range)
groupshared float gMax[LT][GROUP];

[numthreads(GROUP, GROUP, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    const int2 sz = int2(LumaSize());
    const float2 toLuma = float2(sz) / float2(RectW, RectH);
    // Tile origin from the group's first pixel (p is monotonic in the pixel position).
    const float2 p0 = (float2(int2(gid.xy * GROUP) - int2(RectX, RectY)) + 0.5) * toLuma - 0.5;
    const int2 base = int2(floor(p0)) - 2;
    for (uint ty = gtid.y; ty < LT; ty += GROUP) {
        for (uint tx = gtid.x; tx < LT; tx += GROUP) gLuma[ty][tx] = LoadLuma(base + int2(tx, ty), sz);
    }
    GroupMemoryBarrierWithGroupSync();

    const float2 local = (float2(int2(dtid.xy) - int2(RectX, RectY))) + 0.5;
    const float2 p = local * toLuma - 0.5;
    const float2 fp = floor(p);
    const int2 ip = int2(fp);
    const float2 f = p - fp;
    // Tile coordinate of the first tap. Hybrid ratios are <= 0.85 (direct) or 1.33 (FSRCNNX grid), well inside
    // the tile; the clamp only guards LDS bounds.
    const int2 o = clamp(ip - 2 - base, int2(0, 0), int2(LT - 6, LT - 6));

    // Separable Lanczos-3. Pass 1: every tile row, filtered horizontally at this thread's column phase.
    float wx[6], wy[6];
    Lanczos3Weights(f.x, wx);
    const float sumX = wx[0] + wx[1] + wx[2] + wx[3] + wx[4] + wx[5];
    for (uint ry = gtid.y; ry < LT; ry += GROUP) {
        float h = 0.0, mn = 1.0, mx = 0.0;
        [unroll] for (int xx = 0; xx < 6; ++xx) {
            const float v = gLuma[ry][o.x + xx];
            h += wx[xx] * v;
            if (xx >= 1 && xx <= 4) {
                mn = min(mn, v);
                mx = max(mx, v);
            }
        }
        gH[ry][gtid.x] = h / sumX;
        gMin[ry][gtid.x] = mn;
        gMax[ry][gtid.x] = mx;
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= DstW || dtid.y >= DstH) return;
    if (!InsideRect(dtid.xy)) {
        Upscaled[dtid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Pass 2: vertical, plus the 4x4 min/max (inner rows of the per-row ranges).
    Lanczos3Weights(f.y, wy);
    float acc = 0.0, wsum = 0.0, lo = 1.0, hi = 0.0;
    [unroll] for (int yy = 0; yy < 6; ++yy) {
        acc += wy[yy] * gH[o.y + yy][gtid.x];
        wsum += wy[yy];
        if (yy >= 1 && yy <= 4) {
            lo = min(lo, gMin[o.y + yy][gtid.x]);
            hi = max(hi, gMax[o.y + yy][gtid.x]);
        }
    }
    const half Y = half(clamp(acc / wsum, lo, hi)); // wsum ~ 1 for Lanczos-3 at any phase

    // Chroma (and text_mask): smooth bilinear from the AA'd source at source resolution.
    const float2 pc = local * float2(SrcW, SrcH) / float2(RectW, RectH) - 0.5;
    const float2 fpc = floor(pc);
    const int2 ipc = int2(fpc);
    const half2 fc = half2(pc - fpc);
    const half4 s00 = LoadAa(ipc), s10 = LoadAa(ipc + int2(1, 0)), s01 = LoadAa(ipc + int2(0, 1)), s11 = LoadAa(ipc + int2(1, 1));
    const half4 sc = lerp(lerp(s00, s10, fc.x), lerp(s01, s11, fc.x), fc.y);

    const half yBase = Luma709(sc.rgb);
    const half cb = (sc.b - yBase) * half(1.0 / 1.8556);
    const half cr = (sc.r - yBase) * half(1.0 / 1.5748);
    const half r = Y + 1.5748h * cr;
    const half bl = Y + 1.8556h * cb;
    const half gr = (Y - 0.2126h * r - 0.0722h * bl) * half(1.0 / 0.7152);

    // Hard text/HUD: full-RGB sharp bilinear (blend ramp squeezed to one output pixel), so 1 px strokes keep
    // full contrast. Only on masked, two-tone windows: on antialiased text it measured worse than Lanczos.
    half3 rgb = half3(r, gr, bl);
    const half text = saturate((max(max(s00.a, s10.a), max(s01.a, s11.a)) - 0.5h) * 4.0h);
    if (text > 0.0h) {
        // Hard two-tone window (pixel fonts, unfiltered UI): no mid-tones between the 4x4 min and max.
        // Antialiased text always has mid-tones and stays on Lanczos.
        uint midTones = 0u;
        [unroll] for (int k = 0; k < 16; ++k) {
            const float v = gLuma[o.y + 1 + k / 4][o.x + 1 + k % 4];
            midTones += uint(v > lo + 0.2 * (hi - lo) && v < hi - 0.2 * (hi - lo));
        }
        if (midTones == 0u) {
            const half scaleUp = half(max(float(RectW) / float(SrcW), 1.0));
            const half2 fs = saturate((fc - 0.5h) * scaleUp + 0.5h);
            const half3 sharp = lerp(lerp(s00.rgb, s10.rgb, fs.x), lerp(s01.rgb, s11.rgb, fs.x), fs.y);
            rgb = lerp(rgb, sharp, text);
        }
    }

    Upscaled[dtid.xy] = float4(saturate(float3(rgb)), saturate(float(sc.a)));
}
