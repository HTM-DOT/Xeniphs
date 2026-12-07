// Xeniphs Phase 1b v2 — Stage 3a: direct-to-target edge-directed luma upscale (EASU family) + smooth chroma.
// Derived from the published EASU formulation (12-tap direction-adaptive Lanczos approximation); no FSR1 code.
// Output (output res): rgb = upscaled color, a = text_mask. Black outside the content rect.
// FP16 ranges: luma/color [0,1]; gradients [-2,2]; kernel distance^2 clamped to <= 1/lob <= ~4.8; weights in [-0.2,1].
#include "hybrid_common.hlsli"

Texture2D<float4> AaRgba : register(t0);
Texture2D<float> DetailLuma : register(t1);
Texture2D<float4> FsGrid : register(t2);
RWTexture2D<float4> Upscaled : register(u0);

uint2 LumaSize() {
    return (Flags & FLAG_FSRCNNX_GRID) ? uint2(SrcW * 2, SrcH * 2) : uint2(SrcW, SrcH);
}

half LoadLuma(int2 q, int2 sz) {
    q = clamp(q, int2(0, 0), sz - 1);
    if (Flags & FLAG_FSRCNNX_GRID) {
        const float4 v = FsGrid.Load(int3(q >> 1, 0));
        const uint idx = uint(q.y & 1) * 2u + uint(q.x & 1);
        return half(v[idx]);
    }
    if (Flags & FLAG_DETAIL_PRESENT) {
        return half(DetailLuma.Load(int3(q, 0)));
    }
    return Luma709(half3(AaRgba.Load(int3(q, 0)).rgb));
}

half4 LoadAa(int2 p) {
    p = clamp(p, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return half4(AaRgba.Load(int3(p, 0)));
}

void Tap(inout half acc, inout half wsum, half lum, half2 off, half2 dir, half2 len2, half lob, half clp) {
    half2 v;
    v.x = off.x * dir.x + off.y * dir.y;
    v.y = off.x * (-dir.y) + off.y * dir.x;
    v *= len2;
    const half d2 = min(dot(v, v), clp);
    half wB = 0.4h * d2 - 1.0h;
    half wA = lob * d2 - 1.0h;
    wB *= wB;
    wA *= wA;
    wB = 1.5625h * wB - 0.5625h;
    const half w = wB * wA;
    acc += w * lum;
    wsum += w;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= DstW || dtid.y >= DstH) return;
    if (!InsideRect(dtid.xy)) {
        Upscaled[dtid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    const float2 local = float2(dtid.xy - uint2(RectX, RectY)) + 0.5;
    const int2 sz = int2(LumaSize());
    const float2 p = local * float2(sz) / float2(RectW, RectH) - 0.5;
    const float2 fp = floor(p);
    const int2 ip = int2(fp);
    const half2 f = half2(p - fp);

    //    b c
    //  e F g h
    //  i j k l
    //    n o
    const half b = LoadLuma(ip + int2(0, -1), sz), c = LoadLuma(ip + int2(1, -1), sz);
    const half e = LoadLuma(ip + int2(-1, 0), sz), F = LoadLuma(ip, sz);
    const half g = LoadLuma(ip + int2(1, 0), sz), h = LoadLuma(ip + int2(2, 0), sz);
    const half i = LoadLuma(ip + int2(-1, 1), sz), j = LoadLuma(ip + int2(0, 1), sz);
    const half k = LoadLuma(ip + int2(1, 1), sz), l = LoadLuma(ip + int2(2, 1), sz);
    const half n = LoadLuma(ip + int2(0, 2), sz), o = LoadLuma(ip + int2(1, 2), sz);

    // Gradient (perpendicular to the edge), bilinearly blended from the four inner taps.
    const half wF = (1.0h - f.x) * (1.0h - f.y), wg = f.x * (1.0h - f.y), wj = (1.0h - f.x) * f.y, wk = f.x * f.y;
    const half2 grad = wF * half2(g - e, j - b) + wg * half2(h - F, k - c) + wj * half2(k - i, n - F) + wk * half2(l - j, o - g);

    const half mn4 = min(min(F, g), min(j, k));
    const half mx4 = max(max(F, g), max(j, k));
    const half mnA = min(mn4, min(min(min(b, c), min(e, h)), min(min(i, l), min(n, o))));
    const half mxA = max(mx4, max(max(max(b, c), max(e, h)), max(max(i, l), max(n, o))));
    half len = saturate((abs(grad.x) + abs(grad.y)) / max(2.0h * (mxA - mnA), 0.015625h));
    len *= len;

    const half gl2 = dot(grad, grad);
    const half2 dir = (gl2 < 0.00003h) ? half2(1.0h, 0.0h) : grad * rsqrt(gl2);
    const half maxc = max(abs(dir.x), abs(dir.y));
    const half stretch = 1.0h / max(maxc * maxc, 0.5h);
    // Narrower across the edge, wider along it: smooths stair-steps without blurring the edge itself.
    const half2 len2 = half2(1.0h + (stretch - 1.0h) * len, 1.0h - 0.5h * len);
    const half lob = 0.5h - 0.29h * len;
    const half clp = 1.0h / lob; // lob >= 0.21 since len is saturated

    half acc = 0.0h, wsum = 0.0h;
    Tap(acc, wsum, b, half2(0.0h, -1.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, c, half2(1.0h, -1.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, e, half2(-1.0h, 0.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, F, half2(0.0h, 0.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, g, half2(1.0h, 0.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, h, half2(2.0h, 0.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, i, half2(-1.0h, 1.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, j, half2(0.0h, 1.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, k, half2(1.0h, 1.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, l, half2(2.0h, 1.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, n, half2(0.0h, 2.0h) - f, dir, len2, lob, clp);
    Tap(acc, wsum, o, half2(1.0h, 2.0h) - f, dir, len2, lob, clp);

    const half bilinear = lerp(lerp(F, g, f.x), lerp(j, k, f.x), f.y);
    half Y = (wsum > 0.03h) ? acc / wsum : bilinear;
    Y = clamp(Y, mn4, mx4); // anti-ringing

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

    // Text/HUD: full-RGB sharp bilinear (area-correct: the blend ramp is squeezed to one output pixel), so
    // 1 px strokes keep full contrast and colored text keeps its chroma. Max mask of the footprint, so the
    // background pixels beside a stroke take the same path as the stroke.
    const half scaleUp = half(max(float(RectW) / float(SrcW), 1.0));
    const half2 fs = saturate((fc - 0.5h) * scaleUp + 0.5h);
    const half3 sharp = lerp(lerp(s00.rgb, s10.rgb, fs.x), lerp(s01.rgb, s11.rgb, fs.x), fs.y);
    const half text = saturate((max(max(s00.a, s10.a), max(s01.a, s11.a)) - 0.5h) * 4.0h);
    const half3 rgb = lerp(half3(r, gr, bl), sharp, text);

    Upscaled[dtid.xy] = float4(saturate(float3(rgb)), saturate(float(sc.a)));
}
