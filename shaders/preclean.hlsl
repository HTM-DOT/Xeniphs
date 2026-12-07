// Xeniphs — Pre-Clean Edge-Preserving De-Aliasing (SM 6.2 Native FP16)
cbuffer PassConstants : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint RectX;
    uint RectY;
    uint RectW;
    uint RectH;
    uint Param0; // unused
    float Sharpness;
    float2 Pad;
};

Texture2D<float4> SrcTex : register(t0);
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
    float16_t3 cM  = LoadClamped(p);
    float16_t3 cN  = LoadClamped(p + int2( 0, -1));
    float16_t3 cS  = LoadClamped(p + int2( 0,  1));
    float16_t3 cW  = LoadClamped(p + int2(-1,  0));
    float16_t3 cE  = LoadClamped(p + int2( 1,  0));
    float16_t3 cNW = LoadClamped(p + int2(-1, -1));
    float16_t3 cNE = LoadClamped(p + int2( 1, -1));
    float16_t3 cSW = LoadClamped(p + int2(-1,  1));
    float16_t3 cSE = LoadClamped(p + int2( 1,  1));

    float16_t lM = Luma(cM);
    float16_t lN = Luma(cN);
    float16_t lS = Luma(cS);
    float16_t lW = Luma(cW);
    float16_t lE = Luma(cE);

    float16_t lMin = min(lM, min(min(lN, lS), min(lW, lE)));
    float16_t lMax = max(lM, max(max(lN, lS), max(lW, lE)));
    float16_t range = lMax - lMin;

    // Only apply gentle directional AA where local contrast indicates an aliased edge
    if (range < max(0.06h, lMax * 0.12h)) {
        DstTex[tid.xy] = float4(float3(cM), 1.0);
        return;
    }

    float16_t lNW = Luma(cNW);
    float16_t lNE = Luma(cNE);
    float16_t lSW = Luma(cSW);
    float16_t lSE = Luma(cSE);

    float16_t edgeH = abs(lNW - 2.0h * lN + lNE) + 2.0h * abs(lW - 2.0h * lM + lE) + abs(lSW - 2.0h * lS + lSE);
    float16_t edgeV = abs(lNW - 2.0h * lW + lSW) + 2.0h * abs(lN - 2.0h * lM + lS) + abs(lNE - 2.0h * lE + lSE);

    // Smooth subtly ALONG the edge tangent (edgeH large => vertical edge => N-S tangent)
    float16_t3 tangentAvg = (edgeH >= edgeV) ? (0.5h * (cN + cS)) : (0.5h * (cW + cE));
    float16_t blend = clamp((range - 0.06h) * 0.65h, 0.0h, 0.28h);
    float16_t3 outColor = lerp(cM, tangentAvg, blend);

    DstTex[tid.xy] = float4(float3(outColor), 1.0);
}
