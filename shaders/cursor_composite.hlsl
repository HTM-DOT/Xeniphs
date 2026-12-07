// Xeniphs — alpha-blends the cursor sprite over a background patch copied from the output texture.
// FP32 only (one 64x64 patch per vblank); no 16-bit intermediates.
cbuffer CursorConstants : register(b0) {
    uint BoxW;
    uint BoxH;
    uint OffX; // sprite texel shown at patch (0,0)
    uint OffY;
};

Texture2D<float4> Background : register(t0);
Texture2D<float4> Sprite : register(t1);
RWTexture2D<float4> Patch : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= BoxW || dtid.y >= BoxH) return;
    const float4 bg = Background.Load(int3(dtid.xy, 0));
    const float4 c = Sprite.Load(int3(dtid.xy + uint2(OffX, OffY), 0));
    Patch[dtid.xy] = float4(lerp(bg.rgb, c.rgb, c.a), 1.0);
}
