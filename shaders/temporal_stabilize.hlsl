// Xeniphs Phase 1b v2 — Stage 4b: motion-compensated temporal stabilizer with YCoCg variance clamp.
// History (RGBA16F, dst size): rgb = last output, a = confidence ramp in [0,1].
// Anti-ghosting: reprojected history is clamped to the current 3x3 neighborhood's
// [max(min, mu - g*sigma), min(max, mu + g*sigma)] in YCoCg, so it can never introduce a value the current
// frame does not support. Mean/variance accumulate in FP32: E[x^2] - E[x]^2 cancels badly in FP16.
#include "hybrid_common.hlsli"

Texture2D<float4> Sharpened : register(t0);
Texture2D<float2> CoarseMv : register(t1);
Texture2D<float4> History : register(t2);
Texture2D<uint> SceneCut : register(t3);
RWTexture2D<float4> DstTex : register(u0);
RWTexture2D<float4> HistOut : register(u1);

float3 ToYCoCg(float3 c) { return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * (c.r - c.b), 0.5 * c.g - 0.25 * (c.r + c.b)); }
float3 FromYCoCg(float3 c) { return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

float4 LoadRect(Texture2D<float4> tex, int2 p) {
    return tex.Load(int3(clamp(p, int2(RectX, RectY), int2(RectX + RectW - 1, RectY + RectH - 1)), 0));
}

float2 SampleMv(float2 qc) { // bilinear, quarter-res texel coordinates
    const int2 q = int2((SrcW + 3) / 4, (SrcH + 3) / 4);
    const float2 f = qc - 0.5;
    const int2 i = int2(floor(f));
    const float2 w = f - float2(i);
    const float2 a = CoarseMv.Load(int3(clamp(i, int2(0, 0), q - 1), 0));
    const float2 b = CoarseMv.Load(int3(clamp(i + int2(1, 0), int2(0, 0), q - 1), 0));
    const float2 c = CoarseMv.Load(int3(clamp(i + int2(0, 1), int2(0, 0), q - 1), 0));
    const float2 d = CoarseMv.Load(int3(clamp(i + int2(1, 1), int2(0, 0), q - 1), 0));
    return lerp(lerp(a, b, w.x), lerp(c, d, w.x), w.y);
}

#define TILE 16
#define TS (TILE + 2)
groupshared float3 gYcc[TS][TS]; // current frame, YCoCg, 1 px halo

float4 SampleHistory(float2 pos) { // bilinear, output pixel coordinates (centers at +0.5)
    const float2 f = pos - 0.5;
    const int2 i = int2(floor(f));
    const float2 w = f - float2(i);
    if (all(w == 0.0)) return LoadRect(History, i); // static pixels: exact single fetch
    return lerp(lerp(LoadRect(History, i), LoadRect(History, i + int2(1, 0)), w.x),
                lerp(LoadRect(History, i + int2(0, 1)), LoadRect(History, i + int2(1, 1)), w.x), w.y);
}

[numthreads(TILE, TILE, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const int2 base = int2(gid.xy) * TILE - 1;
    for (uint y = gtid.y; y < TS; y += TILE) {
        for (uint x = gtid.x; x < TS; x += TILE) gYcc[y][x] = ToYCoCg(LoadRect(Sharpened, base + int2(x, y)).rgb);
    }
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= DstW || dtid.y >= DstH) return;
    if (!InsideRect(dtid.xy)) {
        DstTex[dtid.xy] = float4(0.0, 0.0, 0.0, 1.0);
        HistOut[dtid.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    const int2 p = int2(dtid.xy);
    const float mask = Sharpened.Load(int3(p, 0)).a;
    const int2 t = int2(gtid.xy) + 1;
    const float3 cur = gYcc[t.y][t.x];

    float3 m1 = 0.0, m2 = 0.0, mn = 1e4, mx = -1e4;
    [unroll] for (int k = 0; k < 9; ++k) {
        const float3 c = gYcc[t.y + k / 3 - 1][t.x + k % 3 - 1];
        m1 += c;
        m2 += c * c;
        mn = min(mn, c);
        mx = max(mx, c);
    }
    m1 /= 9.0;
    const float3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, 0.0));
    const float gamma = mask > 0.5 ? 0.75 : TemporalGamma;
    // The box always contains the current sample: otherwise sharp detail outside mean +- gamma*sigma pulls
    // static history toward the local mean every frame (permanent blur).
    const float3 lo = min(max(mn, m1 - gamma * sigma), cur), hi = max(min(mx, m1 + gamma * sigma), cur);

    const float2 rectWH = float2(RectW, RectH), src = float2(SrcW, SrcH);
    const float2 srcPos = (float2(p) + 0.5 - float2(RectX, RectY)) * src / rectWH;
    const float2 mv = SampleMv(srcPos / 4.0);
    const float2 histPos = float2(p) + 0.5 - mv * rectWH / src;
    const bool inBounds = all(histPos >= float2(RectX, RectY)) && all(histPos < float2(RectX, RectY) + rectWH);
    const bool reset = (Flags & FLAG_HISTORY_RESET) != 0 || SceneCut.Load(int3(0, 0, 0)) != 0 || !inBounds;

    const float4 hist4 = SampleHistory(histPos);
    const float3 hist = clamp(ToYCoCg(hist4.rgb), lo, hi);
    const float residual = abs(cur.x - hist.x);
    const float conf = reset ? 0.0 : saturate(hist4.a);
    const float target = lerp(MaxHistoryStatic, 0.35, saturate(length(mv) - 0.5)); // static -> coherent pan
    const float alpha = target * conf * saturate((0.15 - residual) / 0.1);         // disocclusion gate

    const float3 outRgb = saturate(FromYCoCg(lerp(cur, hist, alpha)));
    const float nextConf = (reset || residual > 0.15) ? 0.0 : min(conf + 0.25, 1.0);
    DstTex[dtid.xy] = float4(outRgb, 1.0);
    HistOut[dtid.xy] = float4(outRgb, nextConf);
}
