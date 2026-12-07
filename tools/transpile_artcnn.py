#!/usr/bin/env python3
"""Transpiles Artoriuz/ArtCNN GLSL compute shaders (C4F16 / C4F16_DS) into
native Direct3D 12 HLSL Shader Model 6.2 (float16_t) compute shaders.

Exact mathematical equivalence:
- GLSL column-major mat4 * vec4  <==>  HLSL row-major mul(vec4, float16_t4x4)
- Groupshared [12, 16, 1] tile caching preserved 1:1
- Proper bounds clamping on loads and stores (safe for odd/arbitrary resolutions)
"""

import argparse
import re
from pathlib import Path


def parse_passes(glsl_text: str) -> list[dict]:
    blocks = re.split(r"(?=^//!DESC )", glsl_text, flags=re.MULTILINE)
    passes = []
    for blk in blocks:
        if not blk.startswith("//!DESC "):
            continue
        desc_m = re.search(r"^//!DESC\s+(.+)$", blk, re.MULTILINE)
        desc = desc_m.group(1).strip() if desc_m else ""
        if "Depth-To-Space" in desc:
            continue
        binds = re.findall(r"^//!BIND\s+(\S+)$", blk, re.MULTILINE)
        save_m = re.search(r"^//!SAVE\s+(\S+)$", blk, re.MULTILINE)
        save = save_m.group(1).strip() if save_m else ""
        is_relu = ("ReLU" in desc) or ("max(result0" in blk)
        passes.append({
            "desc": desc,
            "binds": binds,
            "save": save,
            "is_relu": is_relu,
            "body": blk,
        })
    return passes


def convert_math_lines(body: str) -> list[str]:
    lines = []
    for raw in body.splitlines():
        s = raw.strip()
        # Biases: V4 result0 = V4(...);
        m = re.match(r"^V4\s+(result\d+)\s*=\s*V4\((.+)\);$", s)
        if m:
            lines.append(f"    half4 {m.group(1)} = half4({m.group(2)});")
            continue
        # Register loads: const F inp_... or const V4 inp_...
        m = re.match(r"^const\s+(F|V4)\s+(inp_\d+_\d+_\d+)\s*=\s*(inp\[\d+\]\[local_xy\.y \+ \d+\]\[local_xy\.x \+ \d+\]);$", s)
        if m:
            ty = "half" if m.group(1) == "F" else "half4"
            lines.append(f"    const {ty} {m.group(2)} = {m.group(3)};")
            continue
        # Pass 0 vector*scalar MAC: result0 += V4(...) * inp_0_0_0;
        m = re.match(r"^(result\d+)\s*\+=\s*V4\((.+)\)\s*\*\s*(inp_\d+_\d+_\d+);$", s)
        if m:
            lines.append(f"    {m.group(1)} += half4({m.group(2)}) * {m.group(3)};")
            continue
        # Pass 1..6 matrix*vector MAC: result0 += M4(...) * inp_0_0_0;
        # GLSL col-major M4 * v == HLSL row-major mul(v, half4x4)
        m = re.match(r"^(result\d+)\s*\+=\s*M4\((.+)\)\s*\*\s*(inp_\d+_\d+_\d+);$", s)
        if m:
            lines.append(f"    {m.group(1)} += mul({m.group(3)}, half4x4({m.group(2)}));")
            continue
        # ReLU: result0 = max(result0, V4(0.0));
        m = re.match(r"^(result\d+)\s*=\s*max\(\1,\s*V4\(0\.0\)\);$", s)
        if m:
            lines.append(f"    {m.group(1)} = max({m.group(1)}, half4(0.0h, 0.0h, 0.0h, 0.0h));")
            continue
    return lines


def emit_hlsl_pass(idx: int, p: dict) -> str:
    math_lines = "\n".join(convert_math_lines(p["body"]))
    header = f"""// Auto-generated from ArtCNN GLSL ({p['desc']}) — SM 6.2 Native FP16
#define half float16_t
#define half4 float16_t4
#define half4x4 float16_t4x4

cbuffer PassConstants : register(b0) {{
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
}};
"""
    if idx == 0:
        # Input: RGB SrcTex (SrcW x SrcH) -> BT.709 Luma -> 16ch tiled (2*SrcW x 2*SrcH)
        return header + f"""
Texture2D<float4> SrcTex : register(t0);
RWTexture2D<float4> DstTex : register(u0);

groupshared half inp[1][18][14];

half LoadLuma(int2 pos) {{
    int2 c = clamp(pos, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    half3 rgb = half3(SrcTex.Load(int3(c, 0)).rgb);
    return dot(rgb, half3(0.2126h, 0.7152h, 0.0722h));
}}

[numthreads(12, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{
    const uint2 local_xy = gtid.xy;
    const int2 base = int2(gid.xy) * int2(12, 16);

    for (uint y = local_xy.y; y < 18; y += 16) {{
        for (uint x = local_xy.x; x < 14; x += 12) {{
            inp[0][y][x] = LoadLuma(base + int2(int(x), int(y)) - int2(1, 1));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

{math_lines}

    const uint2 outBase = dtid.xy * 2;
    DstTex[outBase + uint2(0, 0)] = float4(result0);
    DstTex[outBase + uint2(1, 0)] = float4(result1);
    DstTex[outBase + uint2(0, 1)] = float4(result2);
    DstTex[outBase + uint2(1, 1)] = float4(result3);
}}
"""
    elif 1 <= idx <= 5:
        # Input: 16ch tiled (2*SrcW x 2*SrcH) -> 16ch tiled (2*SrcW x 2*SrcH)
        if p["is_relu"]:
            store_lines = """    const uint2 outBase = dtid.xy * 2;
    const half4 zero4 = half4(0.0h, 0.0h, 0.0h, 0.0h);
    DstTex[outBase + uint2(0, 0)] = float4(max(result0, zero4));
    DstTex[outBase + uint2(1, 0)] = float4(max(result1, zero4));
    DstTex[outBase + uint2(0, 1)] = float4(max(result2, zero4));
    DstTex[outBase + uint2(1, 1)] = float4(max(result3, zero4));"""
        else:
            store_lines = """    const uint2 outBase = dtid.xy * 2;
    DstTex[outBase + uint2(0, 0)] = float4(result0);
    DstTex[outBase + uint2(1, 0)] = float4(result1);
    DstTex[outBase + uint2(0, 1)] = float4(result2);
    DstTex[outBase + uint2(1, 1)] = float4(result3);"""
        return header + f"""
Texture2D<float4> SrcTex : register(t0);
RWTexture2D<float4> DstTex : register(u0);

groupshared half4 inp[4][18][14];

half4 LoadTile(int2 logicalPos, int2 sub) {{
    int2 c = clamp(logicalPos, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    return half4(SrcTex.Load(int3(c * 2 + sub, 0)));
}}

[numthreads(12, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{
    const uint2 local_xy = gtid.xy;
    const int2 base = int2(gid.xy) * int2(12, 16);

    for (uint y = local_xy.y; y < 18; y += 16) {{
        for (uint x = local_xy.x; x < 14; x += 12) {{
            int2 lp = base + int2(int(x), int(y)) - int2(1, 1);
            inp[0][y][x] = LoadTile(lp, int2(0, 0));
            inp[1][y][x] = LoadTile(lp, int2(1, 0));
            inp[2][y][x] = LoadTile(lp, int2(0, 1));
            inp[3][y][x] = LoadTile(lp, int2(1, 1));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

{math_lines}

{store_lines}
}}
"""
    else:
        # Pass 6 (Conv2D-6): Long skip (conv2d_5 + conv2d) -> 4 sub-pixel luma channels (SrcW x SrcH)
        return header + f"""
Texture2D<float4> SrcTex : register(t0);  // conv2d_5
Texture2D<float4> SkipTex : register(t1); // conv2d
RWTexture2D<float4> DstTex : register(u0); // 4ch sub-pixel luma (SrcW x SrcH)

groupshared half4 inp[4][18][14];

half4 LoadSumTile(int2 logicalPos, int2 sub) {{
    int2 c = clamp(logicalPos, int2(0, 0), int2(int(SrcW) - 1, int(SrcH) - 1));
    int3 tc = int3(c * 2 + sub, 0);
    return half4(SrcTex.Load(tc)) + half4(SkipTex.Load(tc));
}}

[numthreads(12, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{
    const uint2 local_xy = gtid.xy;
    const int2 base = int2(gid.xy) * int2(12, 16);

    for (uint y = local_xy.y; y < 18; y += 16) {{
        for (uint x = local_xy.x; x < 14; x += 12) {{
            int2 lp = base + int2(int(x), int(y)) - int2(1, 1);
            inp[0][y][x] = LoadSumTile(lp, int2(0, 0));
            inp[1][y][x] = LoadSumTile(lp, int2(1, 0));
            inp[2][y][x] = LoadSumTile(lp, int2(0, 1));
            inp[3][y][x] = LoadSumTile(lp, int2(1, 1));
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= SrcW || dtid.y >= SrcH) return;

{math_lines}

    DstTex[dtid.xy] = float4(saturate(result0));
}}
"""


def transpile(glsl_path: Path, out_dir: Path, prefix: str) -> None:
    passes = parse_passes(glsl_path.read_text(encoding="utf-8"))
    assert len(passes) == 7, f"Expected 7 conv passes in {glsl_path}, got {len(passes)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, p in enumerate(passes):
        hlsl = emit_hlsl_pass(idx, p)
        out_file = out_dir / f"{prefix}_p{idx}.hlsl"
        out_file.write_text(hlsl, encoding="utf-8")
        print(f"Generated {out_file.name} ({p['desc']})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    transpile(args.models_dir / "ArtCNN_C4F16.glsl", args.out_dir, "artcnn_real")
    transpile(args.models_dir / "ArtCNN_C4F16_DS.glsl", args.out_dir, "artcnn_styl")


if __name__ == "__main__":
    main()
