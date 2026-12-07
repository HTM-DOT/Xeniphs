#!/usr/bin/env python3
"""Offline FP16 CNN weight baker for Xeniphs (.xnw binary format).

Packs Layer 1 (3x3 feature extraction -> C channels + bias + PReLU slope)
and Layer 2 (C -> 4 sub-pixel residual outputs + 4 biases) into IEEE-754 float16.
Also supports importing custom trained weights from JSON via --import-json.
"""

import argparse
import json
import os
import struct
from pathlib import Path


def float_to_f16_uint16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


def write_xnw(path: Path, channels: int, num_layers: int, values: list[float]) -> None:
    payload = struct.pack(f"<{len(values)}e", *[float(v) for v in values])
    header = struct.pack(
        "<4sIIII3I",
        b"XNW1",
        1,
        channels,
        num_layers,
        len(payload),
        0,
        0,
        0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + payload)


def build_profile_weights(profile: str, channels: int) -> list[float]:
    assert channels in (4, 8)
    # Oriented 3x3 edge & structure kernels (normalized)
    kernels_8 = [
        # Ch0: Horizontal Sobel
        [-0.25, 0.0, 0.25, -0.5, 0.0, 0.5, -0.25, 0.0, 0.25],
        # Ch1: Vertical Sobel
        [-0.25, -0.5, -0.25, 0.0, 0.0, 0.0, 0.25, 0.5, 0.25],
        # Ch2: Diagonal 45 deg
        [0.0, 0.25, 0.5, -0.25, 0.0, 0.25, -0.5, -0.25, 0.0],
        # Ch3: Diagonal 135 deg
        [0.5, 0.25, 0.0, 0.25, 0.0, -0.25, 0.0, -0.25, -0.5],
        # Ch4: Fine Laplacian detail
        [0.0, -0.25, 0.0, -0.25, 1.0, -0.25, 0.0, -0.25, 0.0],
        # Ch5: Cross / corner detail
        [-0.125, 0.25, -0.125, 0.25, -0.5, 0.25, -0.125, 0.25, -0.125],
        # Ch6: Horizontal thin line
        [-0.125, -0.25, -0.125, 0.25, 0.5, 0.25, -0.125, -0.25, -0.125],
        # Ch7: Vertical thin line
        [-0.125, 0.25, -0.125, -0.25, 0.5, -0.25, -0.125, 0.25, -0.125],
    ]

    # Stylized (BotW / OoT Remake) emphasizes clean contours slightly more than Realistic3D
    gain = 0.22 if profile == "stylized" else 0.15
    lap_gain = 0.18 if profile == "stylized" else 0.14
    # Positive PReLU slope preserves signed directional edges symmetrically (bright->dark & dark->bright)
    prelu_slope = 0.85 if profile == "stylized" else 0.75

    data: list[float] = []

    # Layer 1 weights: C * 9
    for c in range(channels):
        data.extend(kernels_8[c])
    # Layer 1 biases: C
    data.extend([0.0] * channels)
    # Layer 1 PReLU slopes: C
    data.extend([prelu_slope] * channels)

    # Layer 2 sub-pixel residual weights: 4 sub-pixels (TL, TR, BL, BR) x C
    # Directional sub-pixel phase shift sharpens edges cleanly across the 2x2 grid
    subpixel_basis_8 = [
        # TL (-0.25, -0.25)
        [-gain, -gain, -gain * 0.7, gain * 0.7, lap_gain, lap_gain * 0.3, lap_gain * 0.4, lap_gain * 0.4],
        # TR (+0.25, -0.25)
        [ gain, -gain,  gain * 0.7, -gain * 0.7, lap_gain, lap_gain * 0.3, lap_gain * 0.4, lap_gain * 0.4],
        # BL (-0.25, +0.25)
        [-gain,  gain,  gain * 0.7, -gain * 0.7, lap_gain, lap_gain * 0.3, lap_gain * 0.4, lap_gain * 0.4],
        # BR (+0.25, +0.25)
        [ gain,  gain, -gain * 0.7,  gain * 0.7, lap_gain, lap_gain * 0.3, lap_gain * 0.4, lap_gain * 0.4],
    ]
    for sp in range(4):
        data.extend(subpixel_basis_8[sp][:channels])
    # Layer 2 biases: 4
    data.extend([0.0, 0.0, 0.0, 0.0])

    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Bake Xeniphs FP16 CNN weights (.xnw)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for .xnw files")
    parser.add_argument("--import-json", type=Path, default=None, help="Optional JSON weights file")
    args = parser.parse_args()

    if args.import_json:
        spec = json.loads(args.import_json.read_text(encoding="utf-8"))
        write_xnw(
            args.out / spec["filename"],
            int(spec["featureChannels"]),
            int(spec["numLayers"]),
            spec["values"],
        )
        return

    for profile in ("realistic3d", "stylized"):
        for tier, ch in (("full", 8), ("lite", 4)):
            vals = build_profile_weights(profile, ch)
            out_path = args.out / f"{profile}_{tier}.xnw"
            write_xnw(out_path, ch, 2, vals)
            print(f"Baked {out_path} ({ch}ch, {len(vals)} fp16 values)")


if __name__ == "__main__":
    main()
