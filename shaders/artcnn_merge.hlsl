// Xeniphs — ArtCNN Depth-To-Space 2x Luma + BT.709 Chroma Merge (SM 6.2 FP16)
cbuffer PassConstants : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW; // 2 * SrcW
    uint DstH; // 2 * SrcH
    uint RectX;
    uint RectY;
    uint RectW;
    uint RectH;
    uint Param0;
    float Sharpness;
    float2 Pad;
};

Texture2D<float4> SrcRgb : register(t0);    // Original SrcW x SrcH RGB
Texture2D<float4> LumaSub : register(t1);   // ArtCNN conv2d_6 (SrcW x SrcH, 4 sub-pixels: TL, TR, BL, BR)
RWTexture2D<float4> DstTex : register(u0);  // 2*SrcW x 2*SrcH RGB

float16_t3 LoadRgbClamped(int2 p) {
    int2 c = clamp(p, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return float16_t3(SrcRgb.Load(int3(c, 0)).rgb);
}

// Smooth bilinear RGB sample at 2x sub-pixel position for chroma (Cb/Cr)
float16_t3 SampleChromaRgb(uint2 dstPos) {
    float2 srcCoord = (float2(dstPos) + 0.5) * 0.5 - 0.5;
    int2 p0 = int2(floor(srcCoord));
    float16_t2 f = float16_t2(frac(srcCoord));

    float16_t3 c00 = LoadRgbClamped(p0);
    float16_t3 c10 = LoadRgbClamped(p0 + int2(1, 0));
    float16_t3 c01 = LoadRgbClamped(p0 + int2(0, 1));
    float16_t3 c11 = LoadRgbClamped(p0 + int2(1, 1));

    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= DstW || tid.y >= DstH) return;

    uint2 srcPos = tid.xy >> 1;
    uint2 sub = tid.xy & 1;
    uint subIdx = sub.y * 2 + sub.x;

    float4 subLuma = LumaSub.Load(int3(min(srcPos, uint2(SrcW - 1, SrcH - 1)), 0));
    float16_t ySr = float16_t(subLuma[subIdx]);

    float16_t3 rgb = SampleChromaRgb(tid.xy);
    float16_t yBase = dot(rgb, float16_t3(0.2126h, 0.7152h, 0.0722h));
    float16_t cb = (rgb.b - yBase) * float16_t(1.0 / 1.8556);
    float16_t cr = (rgb.r - yBase) * float16_t(1.0 / 1.5748);

    float16_t r = ySr + float16_t(1.5748) * cr;
    float16_t b = ySr + float16_t(1.8556) * cb;
    float16_t g = (ySr - float16_t(0.2126) * r - float16_t(0.0722) * b) * float16_t(1.0 / 0.7152);

    DstTex[tid.xy] = float4(saturate(float3(r, g, b)), 1.0);
}
