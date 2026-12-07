# Upscale benchmark

`reference/` holds in-game captures (Roblox, maximum graphics):

- `*_native_1917x1078.webp`: native-resolution frames. They are the ground truth. The script makes a 1/1.5 input from each frame two ways, point-sampled (aliased, like a low-res render) and area-averaged (antialiased), and scores 1.5× upscales against the original.
- `*_lowres_*.webp`: the same scenes rendered at a reduced window size. They are real low-res renders, but not the same frame as the native ones, so they're upscaled for visual comparison only.

Run headless (no window opens) after a Release build:

```powershell
python tools/compare_upscale.py <out_dir>
```

It prints PSNR, SSIM and a sharpness ratio (output gradient / native gradient; 1.0 = native) per upscaler and input kind. It also writes zoomed side-by-side crops and full-frame upscales of the low-res captures to `<out_dir>`. `build/Release/xeniphs_upscale_image.exe` runs the real pipeline offscreen and prints stage timings averaged over the second half of its frames.
