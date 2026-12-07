// Xeniphs — 2x FP16 Residual CNN Super-Resolution + PixelShuffle (SM 6.2)
// Optimized for Intel Iris Xe: single 3x3 register cache (zero redundant loads)
cbuffer PassConstants : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint RectX;
    uint RectY;
    uint RectW;
    uint RectH;
    uint FeatureChannels; // 8 (Full) or 4 (Lite)
    float Sharpness;
    float2 Pad;
};

Texture2D<float4> SrcTex : register(t0);
StructuredBuffer<float16_t> Weights : register(t1);
RWTexture2D<float4> DstTex : register(u0);

float16_t Luma(float16_t3 c) {
    return dot(c, float16_t3(0.299h, 0.587h, 0.114h));
}

float16_t3 LoadClamped(int2 p) {
    int2 c = clamp(p, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return float16_t3(SrcTex.Load(int3(c, 0)).rgb);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= SrcW || tid.y >= SrcH) return;

    int2 p = int2(tid.xy);

    // Load 3x3 RGB + luma neighborhood ONCE into registers
    float16_t3 c3x3[9];
    float16_t y3x3[9];
    float16_t yMin = 1.0h;
    float16_t yMax = 0.0h;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            int idx = (dy + 1) * 3 + (dx + 1);
            float16_t3 rgb = LoadClamped(p + int2(dx, dy));
            float16_t l = Luma(rgb);
            c3x3[idx] = rgb;
            y3x3[idx] = l;
            yMin = min(yMin, l);
            yMax = max(yMax, l);
        }
    }

    uint C = FeatureChannels; // 4 or 8
    uint biasOff = C * 9;
    uint preluOff = biasOff + C;
    uint l2WeightOff = preluOff + C;
    uint l2BiasOff = l2WeightOff + 4 * C;

    // Layer 1: 3x3 feature extraction + PReLU
    float16_t feat[8];
    for (uint c = 0; c < C; ++c) {
        float16_t acc = Weights[biasOff + c];
        uint wBase = c * 9;
        [unroll]
        for (uint k = 0; k < 9; ++k) {
            acc += Weights[wBase + k] * y3x3[k];
        }
        float16_t slope = Weights[preluOff + c];
        feat[c] = (acc >= 0.0h) ? acc : (acc * slope);
    }

    // 2x bilinear sub-pixel bases directly from cached 3x3 registers (0 extra texture loads)
    // Indices in 3x3: 0=NW, 1=N, 2=NE, 3=W, 4=C, 5=E, 6=SW, 7=S, 8=SE
    float16_t3 baseRgb[4];
    baseRgb[0] = (9.0h * c3x3[4] + 3.0h * c3x3[3] + 3.0h * c3x3[1] + c3x3[0]) * 0.0625h; // TL
    baseRgb[1] = (9.0h * c3x3[4] + 3.0h * c3x3[5] + 3.0h * c3x3[1] + c3x3[2]) * 0.0625h; // TR
    baseRgb[2] = (9.0h * c3x3[4] + 3.0h * c3x3[3] + 3.0h * c3x3[7] + c3x3[6]) * 0.0625h; // BL
    baseRgb[3] = (9.0h * c3x3[4] + 3.0h * c3x3[5] + 3.0h * c3x3[7] + c3x3[8]) * 0.0625h; // BR

    const uint2 subCoords[4] = {
        uint2(0, 0), uint2(1, 0), uint2(0, 1), uint2(1, 1)
    };

    // Anti-ringing bound proportional to local contrast
    float16_t maxResidual = clamp((yMax - yMin) * 0.45h, 0.0h, 0.22h);

    [unroll]
    for (uint sp = 0; sp < 4; ++sp) {
        uint2 dstPos = tid.xy * 2 + subCoords[sp];
        if (dstPos.x >= DstW || dstPos.y >= DstH) continue;

        float16_t deltaY = Weights[l2BiasOff + sp];
        uint wBase = l2WeightOff + sp * C;
        for (uint c = 0; c < C; ++c) {
            deltaY += Weights[wBase + c] * feat[c];
        }
        deltaY = clamp(deltaY, -maxResidual, maxResidual);

        float16_t3 outRgb = saturate(baseRgb[sp] + float16_t3(deltaY, deltaY, deltaY));
        DstTex[dstPos] = float4(float3(outRgb), 1.0);
    }
}
