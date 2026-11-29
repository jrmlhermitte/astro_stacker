#!/usr/bin/env python3
"""Generate publication figures and exact benchmark JSON for paper/em_vs_registration_paper.tex."""
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIG_DIR = "paper/figures_em"
os.makedirs(FIG_DIR, exist_ok=True)


def lupton_asinh_rgb(rgb, wb_gains, sky_pedestal, soft_q, stretch_alpha, post_bias=0.0, gamma=1.0):
    x = (rgb.astype(np.float64) - sky_pedestal[None, None, :]) * wb_gains[None, None, :] + post_bias
    intensity = (x[:, :, 0] + x[:, :, 1] + x[:, :, 2]) / 3.0
    pos_i = np.maximum(intensity, 1e-6)
    f_i = np.arcsinh(stretch_alpha * pos_i / soft_q) / np.arcsinh(stretch_alpha)
    scale = np.where(intensity > 1e-6, f_i / pos_i, 0.0)
    out = np.clip(x * scale[:, :, None], 0.0, 1.0)
    if gamma != 1.0:
        out = np.power(out, gamma)
    return (out * 255.0 + 0.5).astype(np.uint8)


def upsample(u8, f=2):
    return np.repeat(np.repeat(u8, f, axis=0), f, axis=1)


def residual_to_rgb(diff_rgb, vmax_adu=12.0):
    lum_diff = 0.25 * diff_rgb[:, :, 0] + 0.50 * diff_rgb[:, :, 1] + 0.25 * diff_rgb[:, :, 2]
    norm = np.clip(lum_diff / vmax_adu, -1.0, 1.0)
    h, w = norm.shape
    out = np.zeros((h, w, 3), dtype=np.float64)
    pos = np.maximum(norm, 0.0)
    neg = np.maximum(-norm, 0.0)
    out[:, :, 0] = pos * 1.00 + neg * 0.15
    out[:, :, 1] = pos * 0.55 + neg * 0.70
    out[:, :, 2] = pos * 0.10 + neg * 1.00
    out = np.power(np.clip(out, 0.0, 1.0), 0.75)
    return (out * 255.0 + 0.5).astype(np.uint8)


def to_u8_astro(img, vmin, vmax):
    t = np.clip((img - vmin) / max(1e-9, vmax - vmin), 0.0, 1.0)
    t = np.power(t, 0.85)
    r = np.clip(1.6 * t - 0.55, 0.0, 1.0)
    g = np.clip(1.35 * t - 0.15, 0.0, 1.0)
    b = np.clip(1.5 * np.sqrt(t), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0 + 0.5).astype(np.uint8)


def get_font(size=16):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compose_row(panels, titles, out_path, title_size=15):
    pad = 12
    title_h = 28
    ph, pw, _ = panels[0].shape
    n = len(panels)
    W = n * pw + (n + 1) * pad
    H = title_h + ph + 2 * pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    ft = get_font(title_size)
    for i, (arr, ttl) in enumerate(zip(panels, titles)):
        x0 = pad + i * (pw + pad)
        draw.text((x0 + 2, 6), ttl, fill=(220, 228, 240), font=ft)
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, title_h + 4))
        draw.rectangle([x0 - 1, title_h + 3, x0 + pw, title_h + 4 + ph], outline=(65, 72, 85))
    canvas.save(out_path)


def compose_grid_2x3(panels, titles, out_path, title_size=14):
    pad = 12
    title_h = 26
    ph, pw, _ = panels[0].shape
    W = 3 * pw + 4 * pad
    H = 2 * (title_h + ph) + 3 * pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    ft = get_font(title_size)
    for idx, (arr, ttl) in enumerate(zip(panels, titles)):
        row, col = divmod(idx, 3)
        x0 = pad + col * (pw + pad)
        y0 = pad + row * (title_h + ph + pad)
        draw.text((x0 + 2, y0 + 2), ttl, fill=(220, 228, 240), font=ft)
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y0 + title_h))
        draw.rectangle([x0 - 1, y0 + title_h - 1, x0 + pw, y0 + title_h + ph], outline=(65, 72, 85))
    canvas.save(out_path)


def eval_shift_accuracy(gt_path, test_path):
    gt = {f["filename"]: f for f in json.load(open(gt_path))["frames"]}
    te = json.load(open(test_path))["frames"]
    errs = []
    ang_errs = []
    for f in te:
        g = gt[f["filename"]]
        if g["is_reference"]:
            continue
        errs.append(math.hypot(f["dx"] - g["dx"], f["dy"] - g["dy"]))
        ang_errs.append(abs(f["dtheta_deg"] - g["dtheta_deg"]))
    errs.sort()
    ang_errs.sort()
    return {
        "median_shift_err_px": round(errs[len(errs) // 2], 4),
        "max_shift_err_px": round(max(errs), 4),
        "median_angle_err_deg": round(ang_errs[len(ang_errs) // 2], 5),
        "locked_lt_2px": sum(1 for e in errs if e < 2.0),
        "total_nonref": len(errs),
    }


def make_real_sky_plates():
    # 1. M57 high-SNR comparison (240x240 -> 480x480)
    xc, yc, hw = 1577, 1312, 120
    wb_m57 = np.array([2.131, 1.000, 1.626])
    w_m57 = np.load("logs/em_experiments/ring_winsorized.npy")[yc - hw:yc + hw, xc - hw:xc + hw].astype(np.float64)
    e_m57 = np.load("logs/em_experiments/ring_em_reg_v2.npy")[yc - hw:yc + hw, xc - hw:xc + hw].astype(np.float64)
    yy, xx = np.mgrid[-hw:hw, -hw:hw]
    outer = (np.hypot(xx, yy) >= 92) & (np.hypot(xx, yy) <= 118)
    sky = np.array([np.median(w_m57[:, :, ch][outer]) for ch in range(3)])
    p1 = upsample(lupton_asinh_rgb(w_m57, wb_m57, sky, 340.0, 15.0, 8.5, 0.92), 2)
    p2 = upsample(lupton_asinh_rgb(e_m57, wb_m57, sky, 340.0, 15.0, 8.5, 0.92), 2)
    diff = (e_m57 - w_m57) - np.median((e_m57 - w_m57)[outer], axis=0)[None, None, :]
    p3 = upsample(residual_to_rgb(diff, 14.0), 2)
    compose_row(
        [p1, p2, p3],
        ["Star-Reg + Winsorized (109.53)", "Full-Image EM-Reg + EM (110.03)", "Residual: EM - Star (±14 ADU)"],
        os.path.join(FIG_DIR, "m57_highsnr_comparison.png"),
    )

    # 2. M31 high-SNR comparison (full-field 6x6 binned interior)
    wb_m31 = np.array([2.214, 1.000, 1.478])
    wm = np.load("logs/em_experiments/andromeda_winsorized.npy")
    em = np.load("logs/em_experiments/andromeda_em_reg.npy")
    m = 72
    hr = ((wm.shape[0] - 2 * m) // 6) * 6
    wr = ((wm.shape[1] - 2 * m) // 6) * 6
    ws = wm[m:m + hr, m:m + wr].reshape(hr // 6, 6, wr // 6, 6, 3).mean(axis=(1, 3))
    es = em[m:m + hr, m:m + wr].reshape(hr // 6, 6, wr // 6, 6, 3).mean(axis=(1, 3))
    sky31 = np.array([np.percentile(ws[:, :, ch], 8) for ch in range(3)])
    q1 = lupton_asinh_rgb(ws, wb_m31, sky31, 420.0, 14.0, 1.5, 0.92)
    q2 = lupton_asinh_rgb(es, wb_m31, sky31, 420.0, 14.0, 1.5, 0.92)
    d31 = (es - ws) - np.median(es - ws, axis=(0, 1))[None, None, :]
    q3 = residual_to_rgb(d31, 8.0)
    compose_row(
        [q1, q2, q3],
        ["Star-Reg + Winsorized (114.88)", "Full-Image EM-Reg + EM (114.22)", "Residual: EM - Star (±8 ADU)"],
        os.path.join(FIG_DIR, "m31_highsnr_comparison.png"),
        title_size=16,
    )

    # 3. M57 +800 ADU low-SNR real-data stress test (500x500 crop)
    half = 250
    ref = np.load("logs/ref_ring.npy")[yc - half:yc + half, xc - half:xc + half].astype(np.float64)
    rng = np.random.default_rng(12345)
    c_ref = ref + rng.normal(0.0, 800.0, ref.shape)
    c_st = np.load("logs/em_experiments/ring_lowsnr800_stars.npy")[yc - half:yc + half, xc - half:xc + half].astype(np.float64)
    c_em = np.load("logs/em_experiments/ring_lowsnr800_em.npy")[yc - half:yc + half, xc - half:xc + half].astype(np.float64)
    sky_l = np.array([np.median(c_em[:, :, ch]) for ch in range(3)])
    r1 = lupton_asinh_rgb(c_ref, wb_m57, sky_l, 1400.0, 8.0, 40.0, 0.92)
    r2 = lupton_asinh_rgb(c_st, wb_m57, sky_l, 950.0, 10.0, 30.0, 0.92)
    r3 = lupton_asinh_rgb(c_em, wb_m57, sky_l, 950.0, 10.0, 30.0, 0.92)
    compose_row(
        [r1, r2, r3],
        ["1 Frame (+800 ADU | 3 stars)", "Star-Reg (9/18 locked | 11.5px)", "EM-Reg (18/18 locked | 1.02px)"],
        os.path.join(FIG_DIR, "m57_lowsnr800_comparison.png"),
    )


def load_gt_template(size=128):
    ring = np.load("logs/ring_best.npy")
    xc, yc = 1577, 1312
    crop = ring[yc - size:yc + size, xc - size:xc + size].astype(np.float64)
    lum = 0.25 * crop[:, :, 0] + 0.50 * crop[:, :, 1] + 0.25 * crop[:, :, 2]
    lum2 = lum.reshape(size, 2, size, 2).mean(axis=(1, 3))
    yy, xx = np.mgrid[:size, :size]
    rr = np.hypot(xx - size / 2, yy - size / 2)
    sky = np.median(lum2[rr > size * 0.40])
    gt = np.maximum(0.0, lum2 - sky)
    taper = np.clip((size * 0.47 - rr) / 8.0, 0.0, 1.0)
    gt *= taper
    gt /= np.max(gt)
    return gt


def shift_fft(img, dx, dy):
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (fx * dx + fy * dy))).real


def ncc_2d(a, b):
    a0, b0 = a - a.mean(), b - b.mean()
    return float(np.sum(a0 * b0) / max(1e-12, math.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))))


def recenter(img, gt):
    cc = np.fft.ifft2(np.conj(np.fft.fft2(gt)) * np.fft.fft2(img)).real
    iy, ix = np.unravel_index(np.argmax(cc), img.shape)
    h, w = img.shape
    sy = iy if iy <= h // 2 else iy - h
    sx = ix if ix <= w // 2 else ix - w
    return np.roll(np.roll(img, -sy, axis=0), -sx, axis=1)


def detect_peaks_5sigma(img, sigma):
    """Simple 5-sigma local-maximum detector (Gaussian-smoothed with sigma=1.5px to match star scale)."""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    g = np.exp(-2.0 * (np.pi ** 2) * (1.5 ** 2) * (fx * fx + fy * fy))
    sm = np.fft.ifft2(np.fft.fft2(img) * g).real
    sm_sig = sigma * math.sqrt(float(np.mean(g * g)))
    thr = 5.0 * sm_sig
    peaks = []
    for y in range(6, h - 6):
        for x in range(6, w - 6):
            v = sm[y, x]
            if v > thr and v == np.max(sm[y - 3:y + 4, x - 3:x + 4]):
                peaks.append((x, y, v))
    peaks.sort(key=lambda t: -t[2])
    return peaks[:15]


def align_star_peaks(frames, sigma, max_shift=22):
    """Star/peak-based registration on synthetic frames (RANSAC translation consensus on 5-sigma peaks)."""
    n, h, w = frames.shape
    ref_p = detect_peaks_5sigma(frames[0], sigma)
    est_dx = np.zeros(n)
    est_dy = np.zeros(n)
    aligned = np.zeros_like(frames)
    aligned[0] = frames[0]
    det_counts = [len(ref_p)]
    for k in range(1, n):
        pk = detect_peaks_5sigma(frames[k], sigma)
        det_counts.append(len(pk))
        if len(ref_p) < 1 or len(pk) < 1:
            aligned[k] = frames[k]
            continue
        # Vote over all pairs (dx, dy) within max_shift
        best_inliers = -1
        best_s = (0.0, 0.0)
        for rx, ry, _ in ref_p:
            for tx, ty, _ in pk:
                dx, dy = tx - rx, ty - ry
                if abs(dx) > max_shift or abs(dy) > max_shift:
                    continue
                inl = 0
                for rx2, ry2, _ in ref_p:
                    if any(math.hypot((tx2 - rx2) - dx, (ty2 - ry2) - dy) <= 2.5 for tx2, ty2, _ in pk):
                        inl += 1
                if inl > best_inliers:
                    best_inliers = inl
                    best_s = (dx, dy)
        est_dx[k], est_dy[k] = best_s
        aligned[k] = np.roll(np.roll(frames[k], -int(round(best_s[1])), axis=0), -int(round(best_s[0])), axis=1)
    return aligned.mean(axis=0), est_dx, est_dy, float(np.mean(det_counts))


def align_pairwise_fft(frames, max_shift=22):
    n, h, w = frames.shape
    ref_f = np.fft.fft2(frames[0])
    yy = np.fft.fftfreq(h) * h
    xx = np.fft.fftfreq(w) * w
    gy, gx = np.meshgrid(yy, xx, indexing="ij")
    mask = (np.abs(gx) <= max_shift) & (np.abs(gy) <= max_shift)
    est_dx, est_dy = np.zeros(n), np.zeros(n)
    aligned = np.zeros_like(frames)
    aligned[0] = frames[0]
    for k in range(1, n):
        cc = np.fft.ifft2(np.conj(ref_f) * np.fft.fft2(frames[k])).real
        iy, ix = np.unravel_index(np.argmax(np.where(mask, cc, -1e30)), (h, w))
        sx = ix if ix <= w // 2 else ix - w
        sy = iy if iy <= h // 2 else iy - h
        est_dx[k], est_dy[k] = sx, sy
        aligned[k] = np.roll(np.roll(frames[k], -sy, axis=0), -sx, axis=1)
    return aligned.mean(axis=0), est_dx, est_dy


def align_soft_em(frames, sigma, n_iters=20, max_shift=22, anneal=True):
    n, h, w = frames.shape
    frames_f = np.fft.fft2(frames, axes=(1, 2))
    yy = np.fft.fftfreq(h) * h
    xx = np.fft.fftfreq(w) * w
    grid_y, grid_x = np.meshgrid(yy, xx, indexing="ij")
    valid_mask = (np.abs(grid_x) <= max_shift) & (np.abs(grid_y) <= max_shift)

    f_y = np.fft.fftfreq(h)[:, None]
    f_x = np.fft.fftfreq(w)[None, :]
    f_r2 = f_x * f_x + f_y * f_y

    mu_terms_f = frames_f.copy()
    mu_sum_f = mu_terms_f.sum(axis=0)
    inv_var = 1.0 / (sigma * sigma)
    est_dx, est_dy = np.zeros(n), np.zeros(n)
    hist = []
    snaps = {}

    for it in range(1, n_iters + 1):
        if anneal:
            lp_sig = 4.0 if it <= 3 else (2.8 if it <= 8 else 2.0)
            lp_filt = np.exp(-2.0 * (np.pi ** 2) * (lp_sig ** 2) * f_r2)
        else:
            lp_filt = 1.0

        new_terms_f = np.zeros_like(mu_terms_f)
        ents = []
        for k in range(n):
            mu_loo_f = (mu_sum_f - mu_terms_f[k]) / (n - 1.0)
            cc = np.fft.ifft2(np.conj(mu_loo_f * lp_filt) * (frames_f[k] * lp_filt)).real
            c_max = np.max(np.where(valid_mask, cc, -1e30))
            ll = np.where(valid_mask, (cc - c_max) * inv_var, -1e9)
            q = np.exp(np.clip(ll, -60.0, 0.0))
            q /= max(1e-30, float(np.sum(q)))
            est_dx[k] = float(np.sum(q * grid_x))
            est_dy[k] = float(np.sum(q * grid_y))
            ents.append(-float(np.sum(np.where(q > 1e-12, q * np.log(np.maximum(q, 1e-30)), 0.0))))
            new_terms_f[k] = frames_f[k] * np.conj(np.fft.fft2(q))

        mu_terms_f = new_terms_f
        mu_sum_f = mu_terms_f.sum(axis=0)
        mu_cur = np.fft.ifft2(mu_sum_f / n).real
        hist.append((it, mu_cur.copy(), float(np.mean(ents))))
        if it in (1, 3, 6, 12, n_iters):
            snaps[it] = (mu_cur.copy(), float(np.mean(ents)))

    return np.fft.ifft2(mu_sum_f / n).real, est_dx, est_dy, hist, snaps


def run_synthetic_suite():
    gt = load_gt_template(128)
    N = 200
    snr_list = [2.0, 1.0, 0.50, 0.35, 0.22, 0.15]
    sweep = []
    conv_anneal = []
    conv_no_anneal = []

    for snr in snr_list:
        sigma = 1.0 / snr
        rng = np.random.default_rng(42)
        tdx = rng.uniform(-16.0, 16.0, size=N)
        tdy = rng.uniform(-16.0, 16.0, size=N)
        tdx[0] = tdy[0] = 0.0
        frames = np.zeros((N, 128, 128), dtype=np.float64)
        for k in range(N):
            frames[k] = shift_fft(gt, tdx[k], tdy[k]) + rng.normal(0.0, sigma, (128, 128))

        naive = frames.mean(axis=0)
        st_img, st_dx, st_dy, mean_peaks = align_star_peaks(frames, sigma)
        pw_img, pw_dx, pw_dy = align_pairwise_fft(frames)
        em_img, em_dx, em_dy, hist_a, snaps_a = align_soft_em(frames, sigma, n_iters=20, anneal=True)

        st_err = float(np.median(np.hypot(st_dx[1:] - tdx[1:], st_dy[1:] - tdy[1:])))
        pw_err = float(np.median(np.hypot(pw_dx[1:] - tdx[1:], pw_dy[1:] - tdy[1:])))
        em_err = float(np.median(np.hypot((em_dx - tdx) - np.median(em_dx - tdx), (em_dy - tdy) - np.median(em_dy - tdy))))

        row = {
            "peak_snr": snr,
            "sigma": round(sigma, 4),
            "mean_5sig_peaks": round(mean_peaks, 2),
            "naive_ncc": round(ncc_2d(naive, gt), 4),
            "star_ncc": round(ncc_2d(recenter(st_img, gt), gt), 4),
            "star_med_err_px": round(st_err, 3),
            "pairwise_ncc": round(ncc_2d(recenter(pw_img, gt), gt), 4),
            "pairwise_med_err_px": round(pw_err, 3),
            "em_ncc": round(ncc_2d(recenter(em_img, gt), gt), 4),
            "em_med_err_px": round(em_err, 3),
        }
        sweep.append(row)
        print(f"SNR={snr:4.2f} | peaks={mean_peaks:4.1f} | Star r={row['star_ncc']:.3f} ({st_err:5.2f}px) | Pair r={row['pairwise_ncc']:.3f} ({pw_err:5.2f}px) | EM r={row['em_ncc']:.3f} ({em_err:4.2f}px)")

        if abs(snr - 0.22) < 1e-6:
            # Also run un-annealed EM at SNR=0.22 for convergence comparison plot
            _, _, _, hist_no, _ = align_soft_em(frames, sigma, n_iters=20, anneal=False)
            for it, im, ent in hist_a:
                conv_anneal.append({"iter": it, "ncc": round(ncc_2d(recenter(im, gt), gt), 4), "entropy": round(ent, 3)})
            for it, im, ent in hist_no:
                conv_no_anneal.append({"iter": it, "ncc": round(ncc_2d(recenter(im, gt), gt), 4), "entropy": round(ent, 3)})

            # Save 2x3 visual comparison plate (Ground Truth, 1 Frame, Unaligned, Star-Based, Pairwise FFT, Soft-EM)
            panels_6 = [
                upsample(to_u8_astro(gt, 0.0, 1.0), 2),
                upsample(to_u8_astro(frames[0], -2.0 * sigma, 2.5 * sigma), 2),
                upsample(to_u8_astro(naive, -0.15, 0.85), 2),
                upsample(to_u8_astro(recenter(st_img, gt), -0.15, 0.85), 2),
                upsample(to_u8_astro(recenter(pw_img, gt), -0.15, 0.85), 2),
                upsample(to_u8_astro(recenter(em_img, gt), -0.15, 0.85), 2),
            ]
            titles_6 = [
                "(a) Ground Truth (M57)",
                "(b) 1 Frame (SNR=0.22, r=0.03)",
                f"(c) Unaligned Mean (r={row['naive_ncc']:.2f})",
                f"(d) Star-Reg ({st_err:.1f}px, r={row['star_ncc']:.2f})",
                f"(e) Pairwise FFT ({pw_err:.1f}px, r={row['pairwise_ncc']:.2f})",
                f"(f) Soft-EM ({em_err:.2f}px, r={row['em_ncc']:.2f})",
            ]
            compose_grid_2x3(panels_6, titles_6, os.path.join(FIG_DIR, "sim_n200_comparison.png"), title_size=13)

            # Progression strip (Iters 1, 3, 6, 12, 20)
            pp, pt = [], []
            for it in (1, 3, 6, 12, 20):
                im, ent = snaps_a[it]
                imc = recenter(im, gt)
                pp.append(upsample(to_u8_astro(imc, -0.15, 0.85), 2))
                pt.append(f"Iter {it} (r={ncc_2d(imc, gt):.2f}, H={ent:.1f})")
            compose_row(pp, pt, os.path.join(FIG_DIR, "sim_n200_progression.png"), title_size=13)

    return sweep, conv_anneal, conv_no_anneal


def main():
    make_real_sky_plates()
    m57_acc = eval_shift_accuracy("logs/ring_best_transforms.json", "logs/em_experiments/ring_em_reg_v2_transforms.json")
    m31_acc = eval_shift_accuracy("logs/em_experiments/andromeda_winsorized_transforms.json", "logs/em_experiments/andromeda_em_reg_transforms.json")
    print("M57 EM-Reg accuracy vs Star-Reg:", m57_acc)
    print("M31 EM-Reg accuracy vs Star-Reg:", m31_acc)
    sweep, conv_a, conv_no = run_synthetic_suite()
    out = {
        "m57_em_reg_acc": m57_acc,
        "m31_em_reg_acc": m31_acc,
        "synthetic_n200_sweep": sweep,
        "conv_anneal_snr022": conv_a,
        "conv_no_anneal_snr022": conv_no,
    }
    with open("logs/em_experiments/paper_benchmark_data.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved logs/em_experiments/paper_benchmark_data.json")


if __name__ == "__main__":
    main()
