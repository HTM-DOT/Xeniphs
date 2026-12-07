"""Compare 720p -> 1080p upscalers against native 1080p screenshots, headless.

Native frames (width >= 1900): crop to a multiple of 3, make a 1/1.5 input (point-sampled = game rendered
at low res without AA, area = with AA), upscale it 1.5x with Xeniphs (build/Release/xeniphs_upscale_image.exe)
and classic filters, score each against the native frame and write zoomed side-by-side crops.
Real low-res frames (narrower): upscale to 1920x1080 with Xeniphs and Lanczos for visual comparison.

Usage: python tools/compare_upscale.py <out_dir> [images...]   (default: bench/reference/*)
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, sobel

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "Release" / "xeniphs_upscale_image.exe"


def luma(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def psnr(a, b):
    mse = np.mean((luma(a) - luma(b)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)


def ssim(a, b):  # luma SSIM, gaussian window sigma 1.5
    x, y = luma(a), luma(b)
    mx, my = gaussian_filter(x, 1.5), gaussian_filter(y, 1.5)
    vx = gaussian_filter(x * x, 1.5) - mx * mx
    vy = gaussian_filter(y * y, 1.5) - my * my
    cxy = gaussian_filter(x * y, 1.5) - mx * my
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(np.mean(((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))))


def grad(a):
    l = luma(a)
    return np.hypot(sobel(l, 0), sobel(l, 1))


def xeniphs(src, mode, tmp, dst_w, dst_h):
    raw_in, raw_out = tmp / "in.rgba", tmp / "out.rgba"
    rgba = np.dstack([src, np.full(src.shape[:2], 255, np.uint8)])
    raw_in.write_bytes(rgba.tobytes())
    subprocess.run([str(EXE), str(raw_in), str(src.shape[1]), str(src.shape[0]), str(raw_out), str(dst_w), str(dst_h),
                    mode, "4"], check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return np.frombuffer(raw_out.read_bytes(), np.uint8).reshape(dst_h, dst_w, 4)[..., :3].copy()


def crops_for(ref, n=3, size=160):
    """The n most detailed, non-overlapping size x size windows (by gradient energy)."""
    g = grad(ref.astype(np.float32) / 255)
    picks = []
    step = size // 2
    h, w = g.shape
    cells = sorted(((g[y:y + size, x:x + size].mean(), x, y)
                    for y in range(0, h - size, step) for x in range(0, w - size, step)), reverse=True)
    for _, x, y in cells:
        if all(abs(x - px) >= size or abs(y - py) >= size for px, py in picks):
            picks.append((x, y))
        if len(picks) == n:
            break
    return picks


def sheet(path, ref, outs, picks, size=160, zoom=3):
    names = ["native 1080p"] + list(outs)
    imgs = [ref] + list(outs.values())
    cw = size * zoom
    canvas = Image.new("RGB", (cw * len(imgs), (cw + 18) * len(picks)), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for r, (x, y) in enumerate(picks):
        for c, im in enumerate(imgs):
            tile = Image.fromarray(im[y:y + size, x:x + size]).resize((cw, cw), Image.NEAREST)
            canvas.paste(tile, (c * cw, r * (cw + 18) + 18))
            d.text((c * cw + 4, r * (cw + 18) + 3), names[c], fill=(255, 255, 0))
    canvas.save(path)


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    images = [Path(a) for a in sys.argv[2:]] or sorted((ROOT / "bench" / "reference").glob("*.*"))
    rows = []
    for img_path in images:
        ref = np.asarray(Image.open(img_path).convert("RGB"))
        if ref.shape[1] < 1900:  # a real low-res render: upscale for viewing (no aligned reference)
            Image.fromarray(xeniphs(ref, "auto", out_dir, 1920, 1080)).save(out_dir / f"{img_path.stem}_xeniphs.png")
            fit = min(1920 / ref.shape[1], 1080 / ref.shape[0])
            size = (round(ref.shape[1] * fit), round(ref.shape[0] * fit))
            Image.fromarray(ref).resize(size, Image.LANCZOS).save(out_dir / f"{img_path.stem}_lanczos.png")
            print(f"done {img_path.name} (real low-res, visual only)", flush=True)
            continue
        ref = np.ascontiguousarray(ref[: ref.shape[0] // 3 * 3, : ref.shape[1] // 3 * 3])  # exact 1.5x ratio
        DST_H, DST_W = ref.shape[:2]
        SRC_W, SRC_H = DST_W * 2 // 3, DST_H * 2 // 3
        refF = ref.astype(np.float32) / 255
        gref = grad(refF).mean()
        picks = crops_for(ref)
        for kind, filt in (("aliased", Image.NEAREST), ("smooth", Image.BOX)):
            src = np.asarray(Image.fromarray(ref).resize((SRC_W, SRC_H), filt))
            outs = {
                "xeniphs auto": xeniphs(src, "auto", out_dir, DST_W, DST_H),
                "fsrcnnx legacy": xeniphs(src, "neural2x", out_dir, DST_W, DST_H),
                "lanczos": np.asarray(Image.fromarray(src).resize((DST_W, DST_H), Image.LANCZOS)),
                "bicubic": np.asarray(Image.fromarray(src).resize((DST_W, DST_H), Image.BICUBIC)),
                "bilinear": np.asarray(Image.fromarray(src).resize((DST_W, DST_H), Image.BILINEAR)),
            }
            for name, o in outs.items():
                oF = o.astype(np.float32) / 255
                rows.append([img_path.stem, kind, name, round(psnr(oF, refF), 2), round(ssim(oF, refF), 4),
                             round(float(grad(oF).mean() / gref), 3)])
            sheet(out_dir / f"{img_path.stem}_{kind}.png", ref, outs, picks)
        print(f"done {img_path.name}", flush=True)
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "input", "upscaler", "psnr_db", "ssim", "sharpness_vs_native"])
        w.writerows(rows)
    # Summary: mean per input kind and upscaler.
    for kind in ("aliased", "smooth"):
        print(f"\n[{kind} 720p input] mean over {len({r[0] for r in rows})} images")
        print(f"{'upscaler':16} {'PSNR':>7} {'SSIM':>7} {'sharp':>7}")
        for name in dict.fromkeys(r[2] for r in rows):
            sel = [r for r in rows if r[1] == kind and r[2] == name]
            print(f"{name:16} {np.mean([r[3] for r in sel]):7.2f} {np.mean([r[4] for r in sel]):7.4f} "
                  f"{np.mean([r[5] for r in sel]):7.3f}")


if __name__ == "__main__":
    main()
