// Xeniphs Phase 1b v2 — constants shared by every hybrid pass (16 root DWORDs).
#ifndef XENIPHS_HYBRID_COMMON
#define XENIPHS_HYBRID_COMMON

#define half float16_t
#define half2 float16_t2
#define half3 float16_t3
#define half4 float16_t4

cbuffer HybridConstants : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint RectX;
    uint RectY;
    uint RectW;
    uint RectH;
    uint Flags;
    float Sharpness;
    float EdgeThreshold;
    float DetailGain;
    float TemporalGamma;
    float MaxHistoryStatic;
    float2 Pad;
};

#define FLAG_DETAIL_PRESENT 1u
#define FLAG_FSRCNNX_GRID 2u
#define FLAG_HISTORY_RESET 4u

half Luma709(half3 rgb) { return dot(rgb, half3(0.2126h, 0.7152h, 0.0722h)); }

bool InsideRect(uint2 p) {
    return p.x >= RectX && p.y >= RectY && p.x < RectX + RectW && p.y < RectY + RectH;
}

#endif
