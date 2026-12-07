// Xeniphs — Catmull-Rom Supersampled Downscale + Anti-Ringing CAS + Pillarbox (SM 6.2 FP16)
// Optimized for Intel Iris Xe: single 4x4 Catmull-Rom + 4-tap neighbor CAS
cbuffer PassConstants : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint RectX;
    uint RectY;
    uint RectW;
    uint RectH;
    uint Mode; // 0 = Bypass, 1 = CatmullRom+CAS
    float Sharpness;
    float2 Pad;
};

Texture2D<float4> SrcTex : register(t0);
RWTexture2D<float4> DstTex : register(u0);

float16_t3 LoadClamped(int2 p) {
    int2 c = clamp(p, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return float16_t3(SrcTex.Load(int3(c, 0)).rgb);
}

float16_t CatmullRomWeight(float16_t x) {
    x = abs(x);
    if (x < 1.0h) {
        return (1.5h * x - 2.5h) * x * x + 1.0h;
    } else if (x < 2.0h) {
        return ((-0.5h * x + 2.5h) * x - 4.0h) * x + 2.0h;
    }
    return 0.0h;
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= DstW || tid.y >= DstH) return;

    // Pure black pillarbox / letterbox outside active content rect
    if (tid.x < RectX || tid.y < RectY || tid.x >= (RectX + RectW) || tid.y >= (RectY + RectH)) {
        DstTex[tid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    uint2 localPos = tid.xy - uint2(RectX, RectY);
    if (Mode == 0) {
        float16_t3 c = LoadClamped(int2(localPos));
        DstTex[tid.xy] = float4(float3(c), 1.0);
        return;
    }

    float2 uv = (float2(localPos) + 0.5) / float2(RectW, RectH);
    float2 pos = uv * float2(SrcW, SrcH) - 0.5;
    int2 base = int2(floor(pos));
    float16_t2 f = float16_t2(frac(pos));

    float16_t wx[4] = {
        CatmullRomWeight(f.x + 1.0h),
        CatmullRomWeight(f.x),
        CatmullRomWeight(1.0h - f.x),
        CatmullRomWeight(2.0h - f.x)
    };
    float16_t wy[4] = {
        CatmullRomWeight(f.y + 1.0h),
        CatmullRomWeight(f.y),
        CatmullRomWeight(1.0h - f.y),
        CatmullRomWeight(2.0h - f.y)
    };

    float16_t3 acc = float16_t3(0.0h, 0.0h, 0.0h);
    float16_t wSum = 0.0h;
    float16_t3 min2x2 = float16_t3(1.0h, 1.0h, 1.0h);
    float16_t3 max2x2 = float16_t3(0.0h, 0.0h, 0.0h);

    // Also reuse central cross taps directly for zero-extra-load CAS!
    float16_t3 cN = float16_t3(0.0h, 0.0h, 0.0h);
    float16_t3 cS = float16_t3(0.0h, 0.0h, 0.0h);
    float16_t3 cW = float16_t3(0.0h, 0.0h, 0.0h);
    float16_t3 cE = float16_t3(0.0h, 0.0h, 0.0h);

    [unroll]
    for (int j = -1; j <= 2; ++j) {
        float16_t wj = wy[j + 1];
        [unroll]
        for (int i = -1; i <= 2; ++i) {
            float16_t3 s = LoadClamped(base + int2(i, j));
            float16_t w = wx[i + 1] * wj;
            acc += s * w;
            wSum += w;
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                min2x2 = min(min2x2, s);
                max2x2 = max(max2x2, s);
            }
            if (i == 0 && j == -1) cN = s;
            if (i == 0 && j ==  2) cS = s;
            if (i == -1 && j == 0) cW = s;
            if (i ==  2 && j == 0) cE = s;
        }
    }

    float16_t3 cM = clamp(acc / max(wSum, 1e-4h), min2x2, max2x2);

    if (Sharpness <= 0.001) {
        DstTex[tid.xy] = float4(float3(cM), 1.0);
        return;
    }

    float16_t3 mn = min(cM, min(min(cN, cS), min(cW, cE)));
    float16_t3 mx = max(cM, max(max(cN, cS), max(cW, cE)));
    float16_t3 amp = sqrt(saturate(min(mn, 1.0h - mx) / max(mx, 1e-4h)));
    float16_t peak = -1.0h / lerp(8.0h, 5.0h, float16_t(saturate(Sharpness)));
    float16_t3 w = amp * peak;

    float16_t3 outColor = (cM + (cN + cS + cW + cE) * w) / (1.0h + 4.0h * w);
    DstTex[tid.xy] = float4(float3(saturate(outColor)), 1.0);
}
