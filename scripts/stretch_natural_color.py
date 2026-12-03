#!/usr/bin/env python3
"""Natural-color astrophotography tone-mapping (background neutralization,
photometric highlight white balance, mild SCNR green-noise suppression, and
Lupton luminance-preserving asinh stretch) for 32-bit linear RGB TIFF stacks.
"""

from __future__ import annotations

import argparse
import os
import struct
import numpy as np
from PIL import Image


def read_f32_rgb_tif(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        hdr = f.read(174)
    num = struct.unpack_from("<H", hdr, 8)[0]
    w = h = data_off = 0
    for i in range(num):
        tag, _typ, _cnt, val = struct.unpack_from("<HHII", hdr, 10 + i * 12)
        if tag == 256:
            w = val
        elif tag == 257:
            h = val
        elif tag == 273:
            data_off = val
    return np.fromfile(path, dtype="<f4", offset=data_off).reshape((h, w, 3))


def xcorr_subpixel_shift(src: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """Return (dx, dy) shift of src relative to ref via 2D FFT cross-correlation."""
    a = src.astype(np.float64) - np.median(src)
    b = ref.astype(np.float64) - np.median(ref)
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    cc = np.fft.irfft2(fa * np.conj(fb), s=a.shape)
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    h, w = a.shape
    if iy > h // 2:
        iy -= h
    if ix > w // 2:
        ix -= w

    def quad_sub(vm: float, v0: float, vp: float) -> float:
        d = vm - 2.0 * v0 + vp
        return 0.5 * (vm - vp) / d if abs(d) > 1e-12 else 0.0

    dy = iy + quad_sub(cc[(iy - 1) % h, ix % w], cc[iy % h, ix % w], cc[(iy + 1) % h, ix % w])
    dx = ix + quad_sub(cc[iy % h, (ix - 1) % w], cc[iy % h, ix % w], cc[iy % h, (ix + 1) % w])
    return float(dx), float(dy)


def shift_channel_bilinear(ch: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift 2D float32 channel by (-dx, -dy) to align it onto the reference channel."""
    h, w = ch.shape
    # Using PIL bicubic affine transform on float32 image ('F' mode) for fast, high-quality sub-pixel shift
    im = Image.fromarray(ch.astype(np.float32), mode="F")
    shifted = im.transform((w, h), Image.Transform.AFFINE, (1.0, 0.0, dx, 0.0, 1.0, dy), resample=Image.Resampling.BICUBIC)
    return np.asarray(shifted, dtype=np.float32)


def align_rgb_dispersion(rgb: np.ndarray, cx: int, cy: int) -> tuple[np.ndarray, tuple[float, float], tuple[float, float]]:
    """Correct atmospheric dispersion by sub-pixel aligning R and B channels to G."""
    h, w, _ = rgb.shape
    y0 = max(64, min(h - 576, cy - 256))
    x0 = max(64, min(w - 576, cx - 256))
    patch = rgb[y0 : y0 + 512, x0 : x0 + 512, :]
    r_dx, r_dy = xcorr_subpixel_shift(patch[:, :, 0], patch[:, :, 1])
    b_dx, b_dy = xcorr_subpixel_shift(patch[:, :, 2], patch[:, :, 1])
    out = rgb.copy()
    if abs(r_dx) > 0.05 or abs(r_dy) > 0.05:
        out[:, :, 0] = shift_channel_bilinear(rgb[:, :, 0], r_dx, r_dy)
    if abs(b_dx) > 0.05 or abs(b_dy) > 0.05:
        out[:, :, 2] = shift_channel_bilinear(rgb[:, :, 2], b_dx, b_dy)
    return out, (r_dx, r_dy), (b_dx, b_dy)


def natural_stretch_u8(
    rgb: np.ndarray,
    black_sigma: float = -1.2,
    asinh_q: float = 0.25,
    white_pct: float = 99.97,
    scnr_amount: float = 0.70,
    saturation: float = 1.15,
    gamma: float = 0.92,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw linear sensor RGB to natural-color 8-bit sRGB.

    Returns (u8_rgb, wb_gains).
    """
    roi = rgb[128:-128:4, 128:-128:4, :]

    # 1. Background neutralization: subtract per-channel sky median
    sky_med = np.median(roi, axis=(0, 1)).astype(np.float64)
    sub = rgb.astype(np.float32) - sky_med.astype(np.float32)

    # 2. Photometric highlight white balance on clean, UNSATURATED astronomical signal pixels
    #    (neutralizes the 2x green RGGB sensor response without amplifying channel noise
    #     or letting clipped star cores skew the white balance)
    sub_roi = sub[128:-128:4, 128:-128:4, :]
    lum_roi = 0.25 * sub_roi[:, :, 0] + 0.50 * sub_roi[:, :, 1] + 0.25 * sub_roi[:, :, 2]
    lum_mad = float(np.median(np.abs(lum_roi)) * 1.4826)
    lum_mad = max(lum_mad, 1e-3)

    # Estimate raw sensor saturation ceiling (Canon 14-bit headroom is ~11,500-13,300 ADU above pedestal)
    raw_max = np.max(sub, axis=2)
    raw_max_roi = np.max(sub_roi, axis=2)
    p9999 = float(np.percentile(raw_max_roi, 99.99))
    sat_ceil = min(10500.0, max(p9999 * 1.05, 4000.0))

    lo_sig = 6.0 * lum_mad
    hi_sig = min(float(np.percentile(lum_roi, 99.95)), 0.65 * sat_ceil)
    mask = (lum_roi > lo_sig) & (lum_roi < max(hi_sig, lo_sig * 2.0)) & (raw_max_roi < 0.70 * sat_ceil)
    if np.sum(mask) >= 50:
        sig_rgb = np.median(sub_roi[mask], axis=0).astype(np.float64)
        sig_rgb = np.maximum(sig_rgb, 1e-3)
        wb = np.mean(sig_rgb) / sig_rgb
        # Guard against extreme gains on emission nebulae (e.g., H-alpha heavy M42)
        wb = np.clip(wb, 0.55, 1.85)
    else:
        wb = np.array([1.25, 0.78, 1.15], dtype=np.float64)

    # Smooth raw-saturation ramp: pixels where any raw channel approaches sensor clipping
    # have unreliable chroma (R≈G≈B clipped), so blend them smoothly toward neutral luminance
    # BEFORE white balance & SCNR to prevent pink/red cores and cyan rings.
    t_raw = np.clip((raw_max - 0.55 * sat_ceil) / max(0.35 * sat_ceil, 1.0), 0.0, 1.0)
    t_raw = t_raw * t_raw * (3.0 - 2.0 * t_raw)  # smoothstep

    cal = sub * wb.astype(np.float32)

    # 3. Mild Average-Neutral SCNR to suppress residual green chromatic sky noise
    if scnr_amount > 0.0:
        avg_rb = 0.5 * (cal[:, :, 0] + cal[:, :, 2])
        g_excess = np.maximum(cal[:, :, 1] - avg_rb, 0.0)
        cal[:, :, 1] -= np.float32(scnr_amount) * g_excess

    # Blend raw-clipped star cores toward neutral highlight luminance before stretching
    lum_cal = 0.2126 * cal[:, :, 0] + 0.7152 * cal[:, :, 1] + 0.0722 * cal[:, :, 2]
    cal = cal * (1.0 - t_raw[:, :, None]) + np.maximum(lum_cal, raw_max)[:, :, None] * t_raw[:, :, None]

    # 4. Luminance-preserving Lupton asinh stretch
    lum = 0.2126 * cal[:, :, 0] + 0.7152 * cal[:, :, 1] + 0.0722 * cal[:, :, 2]
    lum_roi_c = lum[128:-128:4, 128:-128:4]
    sig_l = float(np.median(np.abs(lum_roi_c)) * 1.4826)
    sig_l = max(sig_l, 1e-3)

    black_lvl = black_sigma * sig_l
    white_lvl = float(np.percentile(lum_roi_c, white_pct))
    white_lvl = max(white_lvl, black_lvl + 10.0 * sig_l)

    l_shift = np.maximum(lum - black_lvl, 0.0)
    scale_in = asinh_q / sig_l
    denom = float(np.arcsinh(scale_in * max(white_lvl - black_lvl, sig_l)))
    f_l = np.arcsinh(scale_in * l_shift) / max(denom, 1e-6)

    # Preserve hue by scaling (R, G, B) by f(L) / L
    ratio = np.where(l_shift > 1e-6, f_l / np.maximum(l_shift, 1e-6), 0.0)
    rgb_shift = np.maximum(cal - black_lvl, 0.0)
    out = rgb_shift * ratio[:, :, None]

    # Highlight-safe desaturation toward neutral white near display clipping (avoids pink/red cores)
    f_clamped = np.clip(f_l, 0.0, 1.0)
    t_hi = np.clip((f_clamped - 0.80) / 0.18, 0.0, 1.0)
    t_hi = t_hi * t_hi * (3.0 - 2.0 * t_hi)
    desat = np.maximum(t_raw, t_hi)[:, :, None]
    out = out * (1.0 - desat) + f_clamped[:, :, None] * desat

    # For any remaining channel > 1.0, desaturate smoothly toward white instead of darkening G/B
    max_c = np.max(out, axis=2, keepdims=True)
    over = np.clip((max_c - 1.0) / np.maximum(max_c, 1e-6), 0.0, 1.0)
    out = out * (1.0 - over) + np.minimum(max_c, 1.0) * over
    out = np.clip(out, 0.0, 1.0)

    # 5. Mild gamma & saturation polish
    if gamma != 1.0:
        out = np.power(out, gamma)
    if saturation != 1.0:
        y = 0.2126 * out[:, :, 0:1] + 0.7152 * out[:, :, 1:2] + 0.0722 * out[:, :, 2:3]
        out = np.clip(y + saturation * (out - y), 0.0, 1.0)

    u8 = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return u8, wb


def main() -> None:
    ap = argparse.ArgumentParser(description="Natural-color astrophotography stretch for linear32 TIFFs")
    ap.add_argument("--in-tif", required=True)
    ap.add_argument("--out-full", required=True)
    ap.add_argument("--out-crop", default="")
    ap.add_argument("--crop-cx", type=int, default=0)
    ap.add_argument("--crop-cy", type=int, default=0)
    ap.add_argument("--crop-half", type=int, default=500)
    ap.add_argument("--full-width", type=int, default=1400)
    ap.add_argument("--asinh-q", type=float, default=0.25)
    ap.add_argument("--white-pct", type=float, default=99.97)
    ap.add_argument("--scnr", type=float, default=0.70)
    ap.add_argument("--sat", type=float, default=1.15)
    ap.add_argument("--gamma", type=float, default=0.92)
    ap.add_argument("--align-rgb", action="store_true", help="Align R and B channels to G to correct atmospheric dispersion")
    args = ap.parse_args()

    rgb = read_f32_rgb_tif(args.in_tif)
    if args.align_rgb:
        h, w, _ = rgb.shape
        cx_a = args.crop_cx if args.crop_cx > 0 else w // 2
        cy_a = args.crop_cy if args.crop_cy > 0 else h // 2
        rgb, (r_dx, r_dy), (b_dx, b_dy) = align_rgb_dispersion(rgb, cx_a, cy_a)
        print(f"  RGB dispersion aligned: R->G ({r_dx:+.2f}, {r_dy:+.2f}) px, B->G ({b_dx:+.2f}, {b_dy:+.2f}) px")
    u8, wb = natural_stretch_u8(
        rgb,
        asinh_q=args.asinh_q,
        white_pct=args.white_pct,
        scnr_amount=args.scnr,
        saturation=args.sat,
        gamma=args.gamma,
    )
    im = Image.fromarray(u8, mode="RGB")
    w, h = im.size
    os.makedirs(os.path.dirname(os.path.abspath(args.out_full)), exist_ok=True)
    new_h = int(round(h * (args.full_width / w)))
    im.resize((args.full_width, new_h), Image.Resampling.LANCZOS).save(args.out_full, optimize=True)

    # Report color balance stats
    u_roi = u8[128:-128:8, 128:-128:8, :]
    med_u8 = np.median(u_roi, axis=(0, 1))
    print(
        f"{os.path.basename(args.in_tif)}: wb=[{wb[0]:.3f}, {wb[1]:.3f}, {wb[2]:.3f}] "
        f"sky_u8=[{med_u8[0]:.1f}, {med_u8[1]:.1f}, {med_u8[2]:.1f}] -> {args.out_full}"
    )

    if args.out_crop:
        cx = args.crop_cx if args.crop_cx > 0 else w // 2
        cy = args.crop_cy if args.crop_cy > 0 else h // 2
        ch = args.crop_half
        x0 = max(0, min(w - 2 * ch, cx - ch))
        y0 = max(0, min(h - 2 * ch, cy - ch))
        crop = im.crop((x0, y0, x0 + 2 * ch, y0 + 2 * ch))
        if crop.size[0] > 900:
            crop = crop.resize((900, 900), Image.Resampling.LANCZOS)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_crop)), exist_ok=True)
        crop.save(args.out_crop, optimize=True)


if __name__ == "__main__":
    main()
