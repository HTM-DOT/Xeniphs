// Xeniphs Phase 1b v2 — Stage 3b: adaptive contrast sharpen (RCAS family) at output resolution.
// Derived from the published RCAS formulation; no FSR1 code. The sharpen limit is raised by 15% on text
// (text_mask in alpha) and the result is clamped to the local min/max, so it cannot ring or halo.
// FP16 ranges: color [0,1]; lobe in [-0.216, 0]; denominator 4*lobe+1 >= 0.13 (no division blow-up).
#include "hybrid_common.hlsli"

Texture2D<float4> Upscaled : register(t0);
RWTexture2D<float4> DstTex : register(u0);
RWTexture2D<float4> Sharpened : register(u1);

half4 LoadIn(int2 p) {
    p = clamp(p, int2(RectX, RectY), int2(RectX + RectW - 1, RectY + RectH - 1)); // never sample the black border
    return half4(Upscaled.Load(int3(p, 0)));
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= DstW || dtid.y >= DstH) return;
    if (!InsideRect(dtid.xy)) {
        DstTex[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        Sharpened[dtid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    const int2 c = int2(dtid.xy);
    const half4 e4 = LoadIn(c);
    const half3 e = e4.rgb;
    const half mask = e4.a;
    const half3 b = LoadIn(c + int2(0, -1)).rgb, d = LoadIn(c + int2(-1, 0)).rgb;
    const half3 f = LoadIn(c + int2(1, 0)).rgb, h = LoadIn(c + int2(0, 1)).rgb;

    const half3 mn4 = min(min(b, d), min(f, h));
    const half3 mx4 = max(max(b, d), max(f, h));
    const half3 hitMin = mn4 / max(4.0h * mx4, 0.001h);
    const half3 hitMax = (1.0h - mx4) / min(4.0h * mn4 - 4.0h, -0.001h);
    const half3 lobeRGB = max(-hitMin, hitMax);
    const half limit = 0.1875h * (1.0h + 0.15h * mask);
    const half lobe = max(-limit, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0h)) * half(saturate(Sharpness * 2.0));

    half3 o = (lobe * (b + d + f + h) + e) / (4.0h * lobe + 1.0h);
    o = clamp(o, min(mn4, e), max(mx4, e));

    DstTex[dtid.xy] = float4(float3(saturate(o)), 1.0);
    Sharpened[dtid.xy] = float4(float3(saturate(o)), float(mask));
}
