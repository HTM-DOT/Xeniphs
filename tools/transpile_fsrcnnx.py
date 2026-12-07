#!/usr/bin/env python3
"""Transpiles igv/FSRCNNX_x2_8-0-4-1.glsl into 7 fused SM 6.2 FP16 HLSL compute shaders.

Fuses each pair of 4-channel passes (e.g. feature map 1+2, mapping k_1+k_2,
sub-band residuals 1+2) into a single compute dispatch outputting 2 UAVs (8 channels),
using groupshared [12, 16, 1] tile caching for maximum speed on Intel Iris Xe.
"""

import argparse
import re
from pathlib import Path


def parse_blocks(text: str) -> dict[str, str]:
    blocks = re.split(r"(?=^//!HOOK )", text, flags=re.MULTILINE)
    out = {}
    for blk in blocks:
        m = re.search(r"^//!DESC\s+(.+)$", blk, re.MULTILINE)
        if m:
            out[m.group(1).strip()] = blk
    return out


def parse_feature_pass(blk: str, res_name: str) -> list[str]:
    lines = []
    for raw in blk.splitlines():
        s = raw.strip()
        m = re.match(r"^vec4 res = vec4\((.+)\);$", s)
        if m:
            lines.append(f"    half4 {res_name} = half4({m.group(1)});")
            continue
        m = re.match(r"^res \+= vec4\((.+)\) \* float\(LUMA_texOff\(vec2\((-?\d+),(-?\d+)\)\)\);$", s)
        if m:
            dx, dy = int(m.group(2)), int(m.group(3))
            lines.append(f"    {res_name} += half4({m.group(1)}) * inp[local_xy.y + {dy + 2}][local_xy.x + {dx + 2}];")
            continue
    return lines


def parse_conv3x3_pass(blk: str, res_name: str, in0_prefix: str, in1_prefix: str, is_subconv: bool = False) -> list[str]:
    lines = []
    for raw in blk.splitlines():
        s = raw.strip()
        m = re.match(r"^vec4 res = vec4\((.+)\);$", s)
        if m:
            lines.append(f"    half4 {res_name} = half4({m.group(1)});")
            continue
        m = re.match(r"^res \+= mat4(?:x4)?\((.+)\) \* ([A-Z0-9]+)_texOff\(vec2\((-?\d+),(-?\d+)\)\);$", s)
        if m:
            tex = m.group(2)
            dx, dy = int(m.group(3)), int(m.group(4))
            slot = 0 if tex == in0_prefix else 1
            lines.append(f"    {res_name} += mul(inp[{slot}][local_xy.y + {dy + 1}][local_xy.x + {dx + 1}], half4x4({m.group(1)}));")
            continue
        m = re.match(r"^res = max\(res, vec4\(0\.0\)\) \+ vec4\((.+)\) \* min\(res, vec4\(0\.0\)\);$", s)
        if m:
            lines.append(f"    {res_name} = max({res_name}, half4(0.0h, 0.0h, 0.0h, 0.0h)) + half4({m.group(1)}) * min({res_name}, half4(0.0h, 0.0h, 0.0h, 0.0h));")
            continue
    return lines


def parse_res1x1_pass(blk: str, res_name: str, feat_var: str) -> list[str]:
    lines = []
    for raw in blk.splitlines():
        s = raw.strip()
        m = re.match(r"^vec4 res = vec4\((.+)\);$", s)
        if m:
            lines.append(f"    half4 {res_name} = half4({m.group(1)});")
            continue
        m = re.match(r"^res \+= mat4\((.+)\) \* (MODEL1|MODEL2)_texOff\(0\);$", s)
        if m:
            v = "m0" if m.group(2) == "MODEL1" else "m1"
            lines.append(f"    {res_name} += mul({v}, half4x4({m.group(1)}));")
            continue
        if re.match(r"^res \+= FEATURE[12]_texOff\(0\);$", s):
            lines.append(f"    {res_name} += {feat_var};")
            continue
        m = re.match(r"^res = max\(res, vec4\(0\.0\)\) \+ vec4\((.+)\) \* min\(res, vec4\(0\.0\)\);$", s)
        if m:
            lines.append(f"    {res_name} = max({res_name}, half4(0.0h, 0.0h, 0.0h, 0.0h)) + half4({m.group(1)}) * min({res_name}, half4(0.0h, 0.0h, 0.0h, 0.0h));")
            continue
    return lines


HEADER = """// Auto-generated from igv/FSRCNNX_x2_8-0-4-1.glsl — SM 6.2 Native FP16
#define half float16_t
#define half3 float16_t3
#define half4 float16_t4
#define half4x4 float16_t4x4

cbuffer PassConstants : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint RectX;
    uint RectY;
    uint RectW;
    uint RectH;
    uint Param0;
    float Sharpness;
    float2 Pad;
};
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--glsl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    blocks = parse_blocks(args.glsl.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Pass 0: 5x5 Feature Extraction (fused FEATURE1 + FEATURE2)
    f0 = "\n".join(parse_feature_pass(blocks["feature map 1"], "res0"))
    f1 = "\n".join(parse_feature_pass(blocks["feature map 2"], "res1"))
    p0 = HEADER + f"""
Texture2D<float4> SrcTex : register(t0);
RWTexture2D<float4> Out0 : register(u0);
RWTexture2D<float4> Out1 : register(u1);

groupshared half inp[20][16];

half LoadLuma(int2 pos) {{
    int2 c = clamp(pos, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    half3 rgb = half3(SrcTex.Load(int3(c, 0)).rgb);
    return dot(rgb, half3(0.2126h, 0.7152h, 0.0722h));
}}

[numthreads(12, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{
    const uint2 local_xy = gtid.xy;
    const int2 base = int2(gid.xy) * int2(12, 16);
    for (uint y = local_xy.y; y < 20; y += 16) {{
        for (uint x = local_xy.x; x < 16; x += 12) {{
            inp[y][x] = LoadLuma(base + int2(int(x), int(y)) - int2(2, 2));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

{f0}
{f1}

    Out0[dtid.xy] = float4(res0);
    Out1[dtid.xy] = float4(res1);
}}
"""
    (args.out_dir / "fsrcnnx_p0.hlsl").write_text(p0, encoding="utf-8")

    # Passes 1..4: 3x3 Mapping layers (each fused 8->8 channels)
    mapping_specs = [
        (1, "mapping 1_1", "mapping 1_2", "FEATURE1", "FEATURE2"),
        (2, "mapping 2_1", "mapping 2_2", "MODEL21", "MODEL22"),
        (3, "mapping 3_1", "mapping 3_2", "MODEL1", "MODEL2"),
        (4, "mapping 4_1", "mapping 4_2", "MODEL21", "MODEL22"),
    ]
    for idx, k1, k2, in0, in1 in mapping_specs:
        m0 = "\n".join(parse_conv3x3_pass(blocks[k1], "res0", in0, in1))
        m1 = "\n".join(parse_conv3x3_pass(blocks[k2], "res1", in0, in1))
        hlsl = HEADER + f"""
Texture2D<float4> In0 : register(t0);
Texture2D<float4> In1 : register(t1);
RWTexture2D<float4> Out0 : register(u0);
RWTexture2D<float4> Out1 : register(u1);

groupshared half4 inp[2][18][14];

[numthreads(12, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{
    const uint2 local_xy = gtid.xy;
    const int2 base = int2(gid.xy) * int2(12, 16);
    for (uint y = local_xy.y; y < 18; y += 16) {{
        for (uint x = local_xy.x; x < 14; x += 12) {{
            int2 c = clamp(base + int2(int(x), int(y)) - int2(1, 1), int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
            inp[0][y][x] = half4(In0.Load(int3(c, 0)));
            inp[1][y][x] = half4(In1.Load(int3(c, 0)));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

{m0}
{m1}

    Out0[dtid.xy] = float4(res0);
    Out1[dtid.xy] = float4(res1);
}}
"""
        (args.out_dir / f"fsrcnnx_p{idx}.hlsl").write_text(hlsl, encoding="utf-8")

    # Pass 5: 1x1 Sub-band residuals + Feature skip (fused RES1 + RES2)
    r0 = "\n".join(parse_res1x1_pass(blocks["sub-band residuals 1"], "res0", "f0"))
    r1 = "\n".join(parse_res1x1_pass(blocks["sub-band residuals 2"], "res1", "f1"))
    p5 = HEADER + f"""
Texture2D<float4> Model0 : register(t0);
Texture2D<float4> Model1 : register(t1);
Texture2D<float4> Feat0  : register(t2);
Texture2D<float4> Feat1  : register(t3);
RWTexture2D<float4> Out0 : register(u0);
RWTexture2D<float4> Out1 : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    if (dtid.x >= SrcW || dtid.y >= SrcH) return;
    int3 tc = int3(dtid.xy, 0);
    half4 m0 = half4(Model0.Load(tc));
    half4 m1 = half4(Model1.Load(tc));
    half4 f0 = half4(Feat0.Load(tc));
    half4 f1 = half4(Feat1.Load(tc));

{r0}
{r1}

    Out0[dtid.xy] = float4(res0);
    Out1[dtid.xy] = float4(res1);
}}
"""
    (args.out_dir / "fsrcnnx_p5.hlsl").write_text(p5, encoding="utf-8")

    # Pass 6: 3x3 Sub-pixel convolution (8->4), swizzled .xzyw to match (sub.y*2 + sub.x) = (TL, TR, BL, BR)
    sc = "\n".join(parse_conv3x3_pass(blocks["sub-pixel convolution 1"], "res0", "RES1", "RES2", True))
    p6 = HEADER + f"""
Texture2D<float4> In0 : register(t0);
Texture2D<float4> In1 : register(t1);
RWTexture2D<float4> Out0 : register(u0);

groupshared half4 inp[2][18][14];

[numthreads(12, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{
    const uint2 local_xy = gtid.xy;
    const int2 base = int2(gid.xy) * int2(12, 16);
    for (uint y = local_xy.y; y < 18; y += 16) {{
        for (uint x = local_xy.x; x < 14; x += 12) {{
            int2 c = clamp(base + int2(int(x), int(y)) - int2(1, 1), int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
            inp[0][y][x] = half4(In0.Load(int3(c, 0)));
            inp[1][y][x] = half4(In1.Load(int3(c, 0)));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();
    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

{sc}

    // FSRCNNX indexes sub-pixels as [x*2 + y]; swizzle .xzyw to [y*2 + x] for artcnn_merge
    Out0[dtid.xy] = float4(saturate(res0.xzyw));
}}
"""
    (args.out_dir / "fsrcnnx_p6.hlsl").write_text(p6, encoding="utf-8")
    print("Generated fsrcnnx_p0..p6.hlsl cleanly!")


if __name__ == "__main__":
    main()
