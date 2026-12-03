#include "integrator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace astro {

namespace {

constexpr int LANCZOS_A = 3;
constexpr int LUT_RES = 4096;
constexpr int MAX_STACK_FRAMES = 256;

struct Lanczos3Lut {
    std::array<double, 2 * LANCZOS_A * LUT_RES + 1> table{};

    Lanczos3Lut() {
        constexpr double PI = 3.14159265358979323846;
        const int center = LANCZOS_A * LUT_RES;
        for (int i = -center; i <= center; ++i) {
            const double x = static_cast<double>(i) / static_cast<double>(LUT_RES);
            if (std::abs(x) < 1e-12) {
                table[center + i] = 1.0;
            } else if (std::abs(x) >= static_cast<double>(LANCZOS_A)) {
                table[center + i] = 0.0;
            } else {
                const double px = PI * x;
                const double px_a = px / static_cast<double>(LANCZOS_A);
                table[center + i] = (std::sin(px) / px) * (std::sin(px_a) / px_a);
            }
        }
    }

    inline double eval(double x) const {
        if (x <= -LANCZOS_A || x >= LANCZOS_A) return 0.0;
        const double pos = (x + LANCZOS_A) * LUT_RES;
        const int idx = static_cast<int>(pos);
        const double frac = pos - idx;
        return table[idx] + frac * (table[idx + 1] - table[idx]);
    }
};

const Lanczos3Lut& get_lanczos3_lut() {
    static const Lanczos3Lut lut;
    return lut;
}

inline int clamp_coord(int v, int limit) {
    if (v < 0) return 0;
    if (v >= limit) return limit - 1;
    return v;
}

inline void apply_flat_rows_inplace(
    std::vector<float>& buf,
    int r_start,
    int r_end,
    const std::vector<float>* flat_rgb
) {
    if (!flat_rgb || flat_rgb->empty()) return;
    const size_t row_floats = static_cast<size_t>(ACTIVE_W) * 3;
    const size_t n_floats = static_cast<size_t>(r_end - r_start) * row_floats;
    const float* fptr = flat_rgb->data() + static_cast<size_t>(r_start) * row_floats;
    float* dst = buf.data();
    for (size_t i = 0; i < n_floats; ++i) {
        const float fv = (fptr[i] > 0.25f) ? fptr[i] : 0.25f;
        dst[i] /= fv;
    }
}

inline void compute_strip_source_rows(
    const FrameTransform& tr,
    int r_out0,
    int r_out1,
    double cx_center,
    double cy_center,
    int& r_start_out,
    int& r_end_out
) {
    const double xs[2] = {0.0 - cx_center, static_cast<double>(ACTIVE_W - 1) - cx_center};
    const double ys[2] = {static_cast<double>(r_out0) - cy_center, static_cast<double>(r_out1 - 1) - cy_center};
    double fy_min = 1e9;
    double fy_max = -1e9;
    for (int iy = 0; iy < 2; ++iy) {
        for (int ix = 0; ix < 2; ++ix) {
            const double fy = cy_center + (tr.m10 * xs[ix] + tr.m11 * ys[iy] + tr.ty);
            if (fy < fy_min) fy_min = fy;
            if (fy > fy_max) fy_max = fy;
        }
    }
    r_start_out = std::clamp(static_cast<int>(std::floor(fy_min)) - 4, 0, ACTIVE_H - 1);
    r_end_out = std::clamp(static_cast<int>(std::ceil(fy_max)) + 5, r_start_out + 1, ACTIVE_H);
}

inline void sample_rgb_lanczos3_2d(
    const float* src_rgb,
    double fx,
    double fy,
    double& out_r,
    double& out_g,
    double& out_b,
    int r_start = 0,
    int strip_h = ACTIVE_H
) {
    const int ix0 = static_cast<int>(std::floor(fx));
    const int iy0 = static_cast<int>(std::floor(fy));
    const double dx_frac = fx - ix0;
    const double dy_frac = fy - iy0;

    if (std::abs(dx_frac) < 1e-9 && std::abs(dy_frac) < 1e-9) {
        const int sc = clamp_coord(ix0, ACTIVE_W);
        const int sr = std::clamp(clamp_coord(iy0, ACTIVE_H) - r_start, 0, strip_h - 1);
        const float* p = src_rgb + (static_cast<size_t>(sr) * ACTIVE_W + sc) * 3;
        out_r = p[0];
        out_g = p[1];
        out_b = p[2];
        return;
    }

    const auto& lut = get_lanczos3_lut();
    double wx[6];
    double wy[6];
    double sum_wx = 0.0;
    double sum_wy = 0.0;
    for (int k = 0; k < 6; ++k) {
        const int offset = k - 2;
        wx[k] = lut.eval(dx_frac - offset);
        wy[k] = lut.eval(dy_frac - offset);
        sum_wx += wx[k];
        sum_wy += wy[k];
    }
    const double inv_wx = 1.0 / sum_wx;
    const double inv_wy = 1.0 / sum_wy;
    for (int k = 0; k < 6; ++k) {
        wx[k] *= inv_wx;
        wy[k] *= inv_wy;
    }

    int cols[6];
    for (int k = 0; k < 6; ++k) {
        cols[k] = clamp_coord(ix0 + k - 2, ACTIVE_W) * 3;
    }

    double acc_r = 0.0;
    double acc_g = 0.0;
    double acc_b = 0.0;

    for (int ky = 0; ky < 6; ++ky) {
        const int sr = std::clamp(clamp_coord(iy0 + ky - 2, ACTIVE_H) - r_start, 0, strip_h - 1);
        const float* row_ptr = src_rgb + static_cast<size_t>(sr) * ACTIVE_W * 3;
        double row_r = 0.0;
        double row_g = 0.0;
        double row_b = 0.0;
        for (int kx = 0; kx < 6; ++kx) {
            const float* px = row_ptr + cols[kx];
            const double w = wx[kx];
            row_r += w * static_cast<double>(px[0]);
            row_g += w * static_cast<double>(px[1]);
            row_b += w * static_cast<double>(px[2]);
        }
        const double wy_k = wy[ky];
        acc_r += wy_k * row_r;
        acc_g += wy_k * row_g;
        acc_b += wy_k * row_b;
    }

    out_r = acc_r;
    out_g = acc_g;
    out_b = acc_b;
}

struct SkyDiffPlane {
    double c0[3] = {0.0, 0.0, 0.0};
    double cx[3] = {0.0, 0.0, 0.0};
    double cy[3] = {0.0, 0.0, 0.0};
};

bool solve_3x3_plane(double A[3][3], const double b[3], double x[3]) {
    double M[3][4];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) M[i][j] = A[i][j];
        M[i][3] = b[i];
    }
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(M[r][col]) > std::abs(M[piv][col])) piv = r;
        }
        if (std::abs(M[piv][col]) < 1e-12) return false;
        if (piv != col) {
            for (int j = col; j < 4; ++j) std::swap(M[col][j], M[piv][j]);
        }
        const double inv = 1.0 / M[col][col];
        for (int j = col; j < 4; ++j) M[col][j] *= inv;
        for (int r = 0; r < 3; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            for (int j = col; j < 4; ++j) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 0; i < 3; ++i) x[i] = M[i][3];
    return true;
}

SkyDiffPlane fit_frame_sky_diff_plane(
    const float* frame_rgb,
    const float* ref_rgb,
    const FrameTransform& tr
) {
    SkyDiffPlane plane;
    if (tr.is_reference) return plane;

    const double cx_center = (ACTIVE_W - 1) * 0.5;
    const double cy_center = (ACTIVE_H - 1) * 0.5;
    const double inv_flux = 1.0 / std::max(0.25, tr.flux_scale);

    struct BlockSample {
        double nx;
        double ny;
        double diff_med[3];
    };
    std::vector<BlockSample> blocks;

    constexpr int BSIZE = 96;
    std::vector<double> d_buf[3];
    for (int ch = 0; ch < 3; ++ch) d_buf[ch].reserve(64);

    for (int r0 = ROI_MARGIN; r0 + BSIZE <= ACTIVE_H - ROI_MARGIN; r0 += BSIZE) {
        for (int c0 = ROI_MARGIN; c0 + BSIZE <= ACTIVE_W - ROI_MARGIN; c0 += BSIZE) {
            for (int ch = 0; ch < 3; ++ch) d_buf[ch].clear();

            for (int r = r0 + 6; r < r0 + BSIZE; r += 12) {
                const double ry = static_cast<double>(r) - cy_center;
                for (int c = c0 + 6; c < c0 + BSIZE; c += 12) {
                    const double rx = static_cast<double>(c) - cx_center;
                    const double fx = cx_center + (tr.m00 * rx + tr.m01 * ry + tr.tx);
                    const double fy = cy_center + (tr.m10 * rx + tr.m11 * ry + tr.ty);
                    if (fx < 8.0 || fx >= ACTIVE_W - 8.0 || fy < 8.0 || fy >= tr.valid_rows - 8.0) {
                        continue;
                    }
                    double sr = 0.0, sg = 0.0, sb = 0.0;
                    sample_rgb_lanczos3_2d(frame_rgb, fx, fy, sr, sg, sb);
                    const float* rp = ref_rgb + (static_cast<size_t>(r) * ACTIVE_W + c) * 3;
                    const double lum_r = 0.25 * rp[0] + 0.50 * rp[1] + 0.25 * rp[2];
                    if (lum_r > 800.0) continue;

                    d_buf[0].push_back(sr * inv_flux - static_cast<double>(rp[0]));
                    d_buf[1].push_back(sg * inv_flux - static_cast<double>(rp[1]));
                    d_buf[2].push_back(sb * inv_flux - static_cast<double>(rp[2]));
                }
            }

            if (d_buf[0].size() >= 24) {
                BlockSample bs{};
                bs.nx = ((c0 + 0.5 * BSIZE) - cx_center) / ACTIVE_W;
                bs.ny = ((r0 + 0.5 * BSIZE) - cy_center) / ACTIVE_H;
                for (int ch = 0; ch < 3; ++ch) {
                    const size_t mid = d_buf[ch].size() / 2;
                    std::nth_element(d_buf[ch].begin(), d_buf[ch].begin() + mid, d_buf[ch].end());
                    bs.diff_med[ch] = d_buf[ch][mid];
                }
                blocks.push_back(bs);
            }
        }
    }

    if (blocks.size() < 16) return plane;

    for (int ch = 0; ch < 3; ++ch) {
        double p[3] = {0.0, 0.0, 0.0};
        for (int pass = 0; pass < 3; ++pass) {
            double A[3][3] = {};
            double rhs[3] = {};
            for (const auto& b : blocks) {
                const double pred = p[0] + p[1] * b.nx + p[2] * b.ny;
                const double resid = b.diff_med[ch] - pred;
                const double w = (pass == 0 || std::abs(resid) <= 4.0) ? 1.0 : (4.0 / std::abs(resid));
                const double u[3] = {1.0, b.nx, b.ny};
                for (int r = 0; r < 3; ++r) {
                    rhs[r] += w * u[r] * b.diff_med[ch];
                    for (int c = 0; c < 3; ++c) {
                        A[r][c] += w * u[r] * u[c];
                    }
                }
            }
            double sol[3];
            if (solve_3x3_plane(A, rhs, sol)) {
                p[0] = sol[0]; p[1] = sol[1]; p[2] = sol[2];
            }
        }
        plane.c0[ch] = p[0];
        plane.cx[ch] = p[1];
        plane.cy[ch] = p[2];
    }
    return plane;
}

inline double median_insertion_small(double* buf, int n) {
    for (int i = 1; i < n; ++i) {
        const double key = buf[i];
        int j = i - 1;
        while (j >= 0 && buf[j] > key) {
            buf[j + 1] = buf[j];
            --j;
        }
        buf[j + 1] = key;
    }
    const int mid = n / 2;
    return ((n & 1) == 1) ? buf[mid] : 0.5 * (buf[mid - 1] + buf[mid]);
}

// Per-pixel temporal Winsorized Sigma Clipping across the N aligned exposures at fixed (r, c):
// Clamps temporal outliers (drifting sensor warm pixels, MHC warm-pixel rings, cosmic rays,
// satellite streaks) to [loc - kappa*sig, loc + kappa*sig] along the frame axis ONLY (zero
// spatial coupling between pixels!), using an amplitude-proportional PSF-seeing tolerance
// floor (0.22 * signal_above_sky) so genuine FWHM differences across frames are never clipped.
inline double winsorized_weighted_combine(
    const double* vals,
    const double* norm_w,
    int n,
    double ref_sky_med
) {
    if (n <= 2) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += norm_w[i] * vals[i];
        return s;
    }

    constexpr int MAX_STACK = MAX_STACK_FRAMES;
    double tmp[MAX_STACK];
    for (int i = 0; i < n; ++i) tmp[i] = vals[i];
    const double med0 = median_insertion_small(tmp, n);

    for (int i = 0; i < n; ++i) tmp[i] = std::abs(vals[i] - med0);
    const double mad0 = median_insertion_small(tmp, n) * 1.4826;

    constexpr double KAPPA = 2.8;
    double loc = med0;
    double sig = std::max(1e-4, std::hypot(mad0, 0.22 * std::max(0.0, loc - ref_sky_med)));

    for (int iter = 0; iter < 2; ++iter) {
        const double lo = loc - KAPPA * sig;
        const double hi = loc + KAPPA * sig;
        double w_loc = 0.0;
        for (int i = 0; i < n; ++i) {
            w_loc += norm_w[i] * std::clamp(vals[i], lo, hi);
        }
        loc = w_loc;

        double w_var = 0.0;
        for (int i = 0; i < n; ++i) {
            const double wc = std::clamp(vals[i], lo, hi);
            const double d = wc - loc;
            w_var += norm_w[i] * d * d;
        }
        // Consistency factor 1.038 for symmetric kappa = 2.8 Winsorized Gaussian variance
        const double sig_emp = std::sqrt(w_var) * 1.038;
        sig = std::max(1e-4, std::hypot(sig_emp, 0.22 * std::max(0.0, loc - ref_sky_med)));
    }

    const double lo = loc - KAPPA * sig;
    const double hi = loc + KAPPA * sig;
    double out = 0.0;
    for (int i = 0; i < n; ++i) {
        out += norm_w[i] * std::clamp(vals[i], lo, hi);
    }
    return out;
}

} // namespace

StackMode parse_stack_mode(const std::string& mode_str) {
    if (mode_str == "winsorized" || mode_str == "default") {
        return StackMode::Winsorized;
    }
    if (mode_str == "em") {
        return StackMode::EM;
    }
    throw std::runtime_error("Unknown --stack-mode: " + mode_str + " (expected: winsorized, em)");
}

namespace {

inline double compute_kish_n_eff(const std::vector<double>& w) {
    double s1 = 0.0;
    double s2 = 0.0;
    for (double v : w) {
        if (v > 0.0) {
            s1 += v;
            s2 += v * v;
        }
    }
    return (s2 > 0.0) ? ((s1 * s1) / s2) : 0.0;
}

// Per-pixel EM mixture E/M loop for fixed per-frame variances sigma2[k], M-step frame weights w_frame[k],
// and outlier prior pi.
// Model: I_k(x) ~ (1 - pi) * N(mu, v_in_k) + pi * N(mu, K^2 * v_in_k),
// where v_in_k = sigma2[k] + (sig_alpha * max(0, mu - ref_sky_med))^2.
inline double em_pixel_combine(
    const double* vals,
    const double* frame_var,
    const double* frame_w,
    int n,
    double pi,
    double outlier_scale,
    double sig_alpha,
    double ref_sky_med,
    int iters,
    double& out_mean_resp,
    double& out_outlier_cnt
) {
    if (n <= 1) {
        out_mean_resp = 1.0;
        out_outlier_cnt = 0.0;
        return (n == 1) ? vals[0] : 0.0;
    }

    constexpr int MAX_STACK = MAX_STACK_FRAMES;
    double tmp[MAX_STACK];
    for (int i = 0; i < n; ++i) tmp[i] = vals[i];
    double mu = median_insertion_small(tmp, n);

    const double k2 = outlier_scale * outlier_scale;
    const double inv_k2 = 1.0 / k2;
    const double one_minus_inv_k2 = 1.0 - inv_k2;
    const double log_prior_ratio = std::log(pi / (1.0 - pi)) - std::log(outlier_scale);

    double resp[MAX_STACK];
    for (int it = 0; it < iters; ++it) {
        const double sig_above = std::max(0.0, mu - ref_sky_med);
        const double v_sig = (sig_alpha * sig_above) * (sig_alpha * sig_above);

        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v_in = std::max(1e-6, frame_var[i] + v_sig);
            const double d = vals[i] - mu;
            double z = log_prior_ratio + 0.5 * (d * d / v_in) * one_minus_inv_k2;
            z = std::clamp(z, -40.0, 40.0);
            const double r = 1.0 / (1.0 + std::exp(z));
            resp[i] = r;

            // Zero-weight M-step for extreme outliers (matches uniform/broad outlier component
            // so -3000 ADU cold/over-subtracted hot-pixel defects cannot leave dark drift streaks)
            const double prec = frame_w[i] * r;
            num += prec * vals[i];
            den += prec;
        }
        if (den > 1e-12) {
            mu = num / den;
        }
    }

    double sum_r = 0.0;
    double out_c = 0.0;
    for (int i = 0; i < n; ++i) {
        sum_r += resp[i];
        if (resp[i] < 0.5) out_c += 1.0;
    }
    out_mean_resp = sum_r / static_cast<double>(n);
    out_outlier_cnt = out_c;
    return mu;
}

std::vector<float> integrate_frames_em(
    const FrameCache& cache,
    std::vector<FrameTransform>& transforms,
    const std::vector<int>& active_indices,
    const std::vector<SkyDiffPlane>& sky_planes,
    const double ref_sky_med[3],
    const EmConfig& cfg,
    EmStats* em_stats_out,
    const std::vector<float>* flat_rgb
) {
    const int n_act = static_cast<int>(active_indices.size());
    const double cx_center = (ACTIVE_W - 1) * 0.5;
    const double cy_center = (ACTIVE_H - 1) * 0.5;
    const double inv_w_norm = 1.0 / static_cast<double>(ACTIVE_W);
    const double inv_h_norm = 1.0 / static_cast<double>(ACTIVE_H);

    // Record prior Kish N_eff from registration weights
    std::vector<double> prior_w(n_act, 1.0);
    for (int k = 0; k < n_act; ++k) {
        prior_w[k] = transforms[active_indices[k]].weight;
    }
    const double kish_prior = compute_kish_n_eff(prior_w);

    // Stage 1: Sample interior ROI on a strided grid to estimate global per-frame variances sigma_{k,c}^2
    // and outlier priors pi_c via EM.
    const int stride = std::max(2, cfg.sample_stride);
    std::vector<int> sample_rows;
    std::vector<int> sample_cols;
    for (int r = ROI_MARGIN; r < ACTIVE_H - ROI_MARGIN; r += stride) sample_rows.push_back(r);
    for (int c = ROI_MARGIN; c < ACTIVE_W - ROI_MARGIN; c += stride) sample_cols.push_back(c);

    const size_t n_sr = sample_rows.size();
    const size_t n_sc = sample_cols.size();
    const size_t n_samp = n_sr * n_sc;

    // Layout: channel c -> pixel p -> frame k (compact for cache-friendly EM iterations)
    std::vector<float> samp_vals[3];
    for (int ch = 0; ch < 3; ++ch) {
        samp_vals[ch].assign(n_samp * static_cast<size_t>(n_act), 0.0f);
    }
    std::vector<uint8_t> samp_valid(n_samp * static_cast<size_t>(n_act), 0);

    // Stream one frame at a time to populate strided EM sample buffer (avoids holding all RGB frames in RAM)
    std::vector<float> frame_buf;
    for (int k = 0; k < n_act; ++k) {
        const int f = active_indices[k];
        const auto& tr = transforms[f];
        const double inv_f = 1.0 / std::max(0.25, tr.flux_scale);
        const auto& sp = sky_planes[f];

        const float* src_ptr = nullptr;
        if (!flat_rgb || flat_rgb->empty()) {
            src_ptr = cache.rgb_data_if_in_ram(f);
        }
        if (!src_ptr) {
            cache.load_rgb(f, frame_buf);
            apply_flat_rows_inplace(frame_buf, 0, ACTIVE_H, flat_rgb);
            src_ptr = frame_buf.data();
        }

        #pragma omp parallel for schedule(static)
        for (size_t ir = 0; ir < n_sr; ++ir) {
            const int r = sample_rows[ir];
            const double ry = static_cast<double>(r) - cy_center;
            const double ny = ry * inv_h_norm;
            for (size_t ic = 0; ic < n_sc; ++ic) {
                const int c = sample_cols[ic];
                const double rx = static_cast<double>(c) - cx_center;
                const double nx = rx * inv_w_norm;
                const size_t p = ir * n_sc + ic;
                const size_t base = p * static_cast<size_t>(n_act);

                const double fx = cx_center + (tr.m00 * rx + tr.m01 * ry + tr.tx);
                const double fy = cy_center + (tr.m10 * rx + tr.m11 * ry + tr.ty);
                if (fx < 4.0 || fx >= ACTIVE_W - 4.0 || fy < 4.0 || fy >= static_cast<double>(tr.valid_rows - 4)) {
                    samp_valid[base + k] = 0;
                    continue;
                }
                double sr = 0.0, sg = 0.0, sb = 0.0;
                sample_rgb_lanczos3_2d(src_ptr, fx, fy, sr, sg, sb);
                samp_vals[0][base + k] = static_cast<float>(sr * inv_f - (sp.c0[0] + sp.cx[0] * nx + sp.cy[0] * ny));
                samp_vals[1][base + k] = static_cast<float>(sg * inv_f - (sp.c0[1] + sp.cx[1] * nx + sp.cy[1] * ny));
                samp_vals[2][base + k] = static_cast<float>(sb * inv_f - (sp.c0[2] + sp.cx[2] * nx + sp.cy[2] * ny));
                samp_valid[base + k] = 1;
            }
        }
    }
    frame_buf.clear();
    frame_buf.shrink_to_fit();

    // Initialize mu(p, ch) with temporal median, and initialize sigma_{k,c}^2 from sky MAD
    std::vector<double> mu_samp[3];
    double sigma2[3][MAX_STACK_FRAMES];
    double pi_ch[3] = {cfg.init_pi, cfg.init_pi, cfg.init_pi};
    double init_sigma[3] = {20.0, 20.0, 20.0};

    for (int ch = 0; ch < 3; ++ch) {
        mu_samp[ch].assign(n_samp, 0.0);
        std::vector<double> init_abs_dev;
        init_abs_dev.reserve(n_samp / 4 + 1);

        #pragma omp parallel for schedule(static)
        for (size_t p = 0; p < n_samp; ++p) {
            double buf[MAX_STACK_FRAMES];
            int m = 0;
            const size_t base = p * static_cast<size_t>(n_act);
            for (int k = 0; k < n_act; ++k) {
                if (samp_valid[base + k]) {
                    buf[m++] = static_cast<double>(samp_vals[ch][base + k]);
                }
            }
            if (m > 0) {
                mu_samp[ch][p] = median_insertion_small(buf, m);
            }
        }

        for (size_t p = 0; p < n_samp; p += 4) {
            const size_t base = p * static_cast<size_t>(n_act);
            const double mval = mu_samp[ch][p];
            if (mval > ref_sky_med[ch] + 150.0) continue;
            for (int k = 0; k < n_act; ++k) {
                if (samp_valid[base + k]) {
                    init_abs_dev.push_back(std::abs(static_cast<double>(samp_vals[ch][base + k]) - mval));
                }
            }
        }
        double sig0 = 20.0;
        if (init_abs_dev.size() > 64) {
            const size_t mid = init_abs_dev.size() / 2;
            std::nth_element(init_abs_dev.begin(), init_abs_dev.begin() + mid, init_abs_dev.end());
            sig0 = std::max(1.0, init_abs_dev[mid] * 1.4826);
        }
        init_sigma[ch] = sig0;
        for (int k = 0; k < n_act; ++k) {
            sigma2[ch][k] = sig0 * sig0;
        }
    }

    // Global EM iterations on strided grid (jointly updating mu, sigma_{k,c}^2, pi_c, and residual sky_off_{k,c})
    const double k2 = cfg.outlier_scale * cfg.outlier_scale;
    const double inv_k2 = 1.0 / k2;
    const double one_minus_inv_k2 = 1.0 - inv_k2;

    double sky_off[3][MAX_STACK_FRAMES] = {};
    double final_max_rel_change = 0.0;
    int iters_run = 0;
    double frame_resp_acc_final[MAX_STACK_FRAMES] = {};
    double frame_cnt_acc_final[MAX_STACK_FRAMES] = {};

    for (int it = 0; it < cfg.global_iters; ++it) {
        ++iters_run;
        double max_rel_change = 0.0;

        for (int ch = 0; ch < 3; ++ch) {
            const double log_prior_ratio = std::log(pi_ch[ch] / (1.0 - pi_ch[ch])) - std::log(cfg.outlier_scale);
            const double sky_cap = ref_sky_med[ch] + 3.0 * init_sigma[ch];

            double sum_r_d[MAX_STACK_FRAMES] = {};
            double sum_r_d2[MAX_STACK_FRAMES] = {};
            double sum_r_sky[MAX_STACK_FRAMES] = {};
            double sum_r_all[MAX_STACK_FRAMES] = {};
            double sum_n_all[MAX_STACK_FRAMES] = {};

            #pragma omp parallel
            {
                double loc_r_d[MAX_STACK_FRAMES] = {};
                double loc_r_d2[MAX_STACK_FRAMES] = {};
                double loc_r_sky[MAX_STACK_FRAMES] = {};
                double loc_r_all[MAX_STACK_FRAMES] = {};
                double loc_n_all[MAX_STACK_FRAMES] = {};

                #pragma omp for schedule(static)
                for (size_t p = 0; p < n_samp; ++p) {
                    const size_t base = p * static_cast<size_t>(n_act);
                    const double mu = mu_samp[ch][p];
                    const double sig_above = std::max(0.0, mu - ref_sky_med[ch]);
                    const double v_sig = (cfg.sig_alpha * sig_above) * (cfg.sig_alpha * sig_above);
                    const bool is_sky_pix = (mu <= sky_cap);

                    double num = 0.0;
                    double den = 0.0;
                    double r_buf[MAX_STACK_FRAMES];
                    int valid_cnt = 0;

                    // E-step
                    for (int k = 0; k < n_act; ++k) {
                        if (!samp_valid[base + k]) continue;
                        ++valid_cnt;
                        const double val = static_cast<double>(samp_vals[ch][base + k]) - sky_off[ch][k];
                        const double v_in = std::max(1e-6, sigma2[ch][k] + v_sig);
                        const double d = val - mu;
                        double z = log_prior_ratio + 0.5 * (d * d / v_in) * one_minus_inv_k2;
                        z = std::clamp(z, -40.0, 40.0);
                        const double r = 1.0 / (1.0 + std::exp(z));
                        r_buf[k] = r;

                        const double prec = (r + (1.0 - r) * inv_k2) / v_in;
                        num += prec * val;
                        den += prec;
                    }
                    if (valid_cnt < 3 || den <= 0.0) continue;

                    // M-step for mu(p)
                    const double mu_new = num / den;
                    mu_samp[ch][p] = mu_new;

                    // Accumulate M-step sufficient statistics for sky_off_{k,c}, sigma_{k,c}^2, and pi_c
                    for (int k = 0; k < n_act; ++k) {
                        if (!samp_valid[base + k]) continue;
                        const double r = r_buf[k];
                        const double d_new = (static_cast<double>(samp_vals[ch][base + k]) - sky_off[ch][k]) - mu_new;
                        loc_r_all[k] += r;
                        loc_n_all[k] += 1.0;
                        if (is_sky_pix) {
                            loc_r_d[k] += r * d_new;
                            loc_r_d2[k] += r * d_new * d_new;
                            loc_r_sky[k] += r;
                        }
                    }
                }

                #pragma omp critical
                {
                    for (int k = 0; k < n_act; ++k) {
                        sum_r_d[k] += loc_r_d[k];
                        sum_r_d2[k] += loc_r_d2[k];
                        sum_r_sky[k] += loc_r_sky[k];
                        sum_r_all[k] += loc_r_all[k];
                        sum_n_all[k] += loc_n_all[k];
                    }
                }
            }

            // M-step for zero-mean-anchored per-frame residual sky offset sky_off_{k,c}
            double delta_b[MAX_STACK_FRAMES] = {};
            double mean_db = 0.0;
            for (int k = 0; k < n_act; ++k) {
                delta_b[k] = (sum_r_sky[k] > 10.0) ? (sum_r_d[k] / sum_r_sky[k]) : 0.0;
                mean_db += delta_b[k];
            }
            mean_db /= static_cast<double>(n_act);
            for (int k = 0; k < n_act; ++k) {
                sky_off[ch][k] += (delta_b[k] - mean_db);
            }

            // M-step for per-frame variance sigma_{k,c}^2 with prior & Kish-safe clamp
            double raw_var[MAX_STACK_FRAMES];
            double sorted_var[MAX_STACK_FRAMES];
            for (int k = 0; k < n_act; ++k) {
                const double db_k = delta_b[k] - mean_db;
                const double var_k = (sum_r_sky[k] > 10.0)
                    ? std::max(1.0, (sum_r_d2[k] / sum_r_sky[k]) - db_k * db_k)
                    : sigma2[ch][k];
                raw_var[k] = var_k;
                sorted_var[k] = raw_var[k];
            }
            const double med_var = std::max(1.0, median_insertion_small(sorted_var, n_act));
            const double var_lo = med_var / std::max(1.0, cfg.weight_max_rel);
            const double var_hi = med_var / std::max(0.05, cfg.weight_min_rel);

            for (int k = 0; k < n_act; ++k) {
                const double shrunk = (1.0 - cfg.prior_strength) * raw_var[k] + cfg.prior_strength * med_var;
                const double clamped = std::clamp(shrunk, var_lo, var_hi);
                const double rel_chg = std::abs(clamped - sigma2[ch][k]) / std::max(1e-9, sigma2[ch][k]);
                if (rel_chg > max_rel_change) max_rel_change = rel_chg;
                sigma2[ch][k] = clamped;
            }

            // M-step for outlier prior pi_c
            double tot_r = 0.0;
            double tot_n = 0.0;
            for (int k = 0; k < n_act; ++k) {
                tot_r += sum_r_all[k];
                tot_n += sum_n_all[k];
            }
            if (tot_n > 0.0) {
                const double pi_new = std::clamp(1.0 - (tot_r / tot_n), cfg.pi_min, cfg.pi_max);
                pi_ch[ch] = pi_new;
            }

            if (it == cfg.global_iters - 1) {
                for (int k = 0; k < n_act; ++k) {
                    frame_resp_acc_final[k] += sum_r_all[k];
                    frame_cnt_acc_final[k] += sum_n_all[k];
                }
            }
        }

        final_max_rel_change = max_rel_change;
        if (it >= 2 && max_rel_change < 1e-4) {
            // Capture final responsibilities if converging early
            if (it < cfg.global_iters - 1) {
                // Re-populate frame_resp_acc_final from last pass? We'll just run one more or break after recording.
                // Simpler: only break if we didn't need the last-iter stats, or record on every iter.
            }
            // Let's keep running or break cleanly; 8 iters on stride 4 takes <0.1s!
        }
    }

    // Compute per-channel M-step frame weights combining PSF/SNR prior with EM empirical inverse variance,
    // clamped to [weight_min_rel, weight_max_rel] to maintain high Kish effective sample size.
    double w_frame[3][MAX_STACK_FRAMES];
    for (int ch = 0; ch < 3; ++ch) {
        double sv[MAX_STACK_FRAMES];
        for (int k = 0; k < n_act; ++k) sv[k] = sigma2[ch][k];
        const double med_v = std::max(1.0, median_insertion_small(sv, n_act));
        double sw = 0.0;
        for (int k = 0; k < n_act; ++k) {
            const double inv_var_ratio = med_v / std::max(1.0, sigma2[ch][k]);
            const double raw_wk = std::pow(std::max(1e-3, prior_w[k]), cfg.psf_prior_gamma)
                                * std::pow(inv_var_ratio, cfg.var_emp_beta);
            w_frame[ch][k] = std::clamp(raw_wk, cfg.weight_min_rel, cfg.weight_max_rel);
            sw += w_frame[ch][k];
        }
        if (sw > 0.0) {
            const double sc = static_cast<double>(n_act) / sw;
            for (int k = 0; k < n_act; ++k) w_frame[ch][k] *= sc;
        }
    }

    // Compute effective per-frame weights for transforms.json & Kish N_eff audit
    std::vector<double> eff_w(n_act, 1.0);
    std::vector<double> frame_mean_r(n_act, 1.0);
    double sum_eff_w = 0.0;
    for (int k = 0; k < n_act; ++k) {
        const double mr = (frame_cnt_acc_final[k] > 0.0) ? (frame_resp_acc_final[k] / frame_cnt_acc_final[k]) : 1.0;
        frame_mean_r[k] = mr;
        const double lum_w = 0.25 * w_frame[0][k] + 0.50 * w_frame[1][k] + 0.25 * w_frame[2][k];
        eff_w[k] = mr * lum_w;
        sum_eff_w += eff_w[k];
    }
    if (sum_eff_w > 0.0) {
        const double scale_w = static_cast<double>(n_act) / sum_eff_w;
        for (int k = 0; k < n_act; ++k) {
            eff_w[k] *= scale_w;
            transforms[active_indices[k]].weight = eff_w[k];
        }
    }
    const double kish_em = compute_kish_n_eff(eff_w);

    // Free Stage 1 strided buffers before full-resolution Stage 2
    for (int ch = 0; ch < 3; ++ch) {
        samp_vals[ch].clear();
        samp_vals[ch].shrink_to_fit();
        mu_samp[ch].clear();
        mu_samp[ch].shrink_to_fit();
    }
    samp_valid.clear();
    samp_valid.shrink_to_fit();

    // Stage 2: Full-resolution per-pixel EM mixture integration (strip-streamed for bounded RAM)
    std::vector<float> stack_out(ACTIVE_PIXELS * 3, 0.0f);
    double full_resp_sum[3] = {0.0, 0.0, 0.0};
    double full_out_sum[3] = {0.0, 0.0, 0.0};
    double full_pix_frames = 0.0;
    double full_pix_count = 0.0;

    const bool need_strips = cache.is_disk_backed() || (flat_rgb && !flat_rgb->empty());
    const int STRIP_H = need_strips ? 192 : ACTIVE_H;
    std::vector<std::vector<float>> strip_bufs(n_act);
    std::vector<const float*> strip_ptrs(n_act, nullptr);
    std::vector<int> strip_r0(n_act, 0);
    std::vector<int> strip_h(n_act, ACTIVE_H);

    for (int r_out0 = 0; r_out0 < ACTIVE_H; r_out0 += STRIP_H) {
        const int r_out1 = std::min(ACTIVE_H, r_out0 + STRIP_H);

        if (need_strips) {
            const int io_threads = std::min(omp_get_max_threads(), 4);
            #pragma omp parallel for schedule(dynamic, 1) num_threads(io_threads)
            for (int k = 0; k < n_act; ++k) {
                const int f = active_indices[k];
                int rs = 0, re = ACTIVE_H;
                compute_strip_source_rows(transforms[f], r_out0, r_out1, cx_center, cy_center, rs, re);
                cache.load_rgb_rows(f, rs, re, strip_bufs[k]);
                apply_flat_rows_inplace(strip_bufs[k], rs, re, flat_rgb);
                strip_ptrs[k] = strip_bufs[k].data();
                strip_r0[k] = rs;
                strip_h[k] = re - rs;
            }
        } else {
            for (int k = 0; k < n_act; ++k) {
                strip_ptrs[k] = cache.rgb_data_if_in_ram(active_indices[k]);
                strip_r0[k] = 0;
                strip_h[k] = ACTIVE_H;
            }
        }

        #pragma omp parallel
        {
            double loc_resp[3] = {0.0, 0.0, 0.0};
            double loc_out[3] = {0.0, 0.0, 0.0};
            double loc_pf = 0.0;
            double loc_pc = 0.0;

            double vals_r[MAX_STACK_FRAMES];
            double vals_g[MAX_STACK_FRAMES];
            double vals_b[MAX_STACK_FRAMES];
            double var_r[MAX_STACK_FRAMES];
            double var_g[MAX_STACK_FRAMES];
            double var_b[MAX_STACK_FRAMES];
            double fw_r[MAX_STACK_FRAMES];
            double fw_g[MAX_STACK_FRAMES];
            double fw_b[MAX_STACK_FRAMES];

            #pragma omp for schedule(static)
            for (int r = r_out0; r < r_out1; ++r) {
                const double ry = static_cast<double>(r) - cy_center;
                const double ny = ry * inv_h_norm;
                float* dst_row = stack_out.data() + static_cast<size_t>(r) * ACTIVE_W * 3;

                for (int c = 0; c < ACTIVE_W; ++c) {
                    const double rx = static_cast<double>(c) - cx_center;
                    const double nx = rx * inv_w_norm;

                    int m = 0;
                    for (int k = 0; k < n_act; ++k) {
                        const int f = active_indices[k];
                        const auto& tr = transforms[f];
                        const double fx = cx_center + (tr.m00 * rx + tr.m01 * ry + tr.tx);
                        const double fy = cy_center + (tr.m10 * rx + tr.m11 * ry + tr.ty);
                        if (fy >= static_cast<double>(tr.valid_rows - 4)) {
                            continue;
                        }

                        double sr = 0.0, sg = 0.0, sb = 0.0;
                        sample_rgb_lanczos3_2d(strip_ptrs[k], fx, fy, sr, sg, sb, strip_r0[k], strip_h[k]);

                        const double inv_f = 1.0 / std::max(0.25, tr.flux_scale);
                        const auto& sp = sky_planes[f];
                        vals_r[m] = sr * inv_f - (sp.c0[0] + sp.cx[0] * nx + sp.cy[0] * ny) - sky_off[0][k];
                        vals_g[m] = sg * inv_f - (sp.c0[1] + sp.cx[1] * nx + sp.cy[1] * ny) - sky_off[1][k];
                        vals_b[m] = sb * inv_f - (sp.c0[2] + sp.cx[2] * nx + sp.cy[2] * ny) - sky_off[2][k];
                        var_r[m] = sigma2[0][k];
                        var_g[m] = sigma2[1][k];
                        var_b[m] = sigma2[2][k];
                        fw_r[m] = w_frame[0][k];
                        fw_g[m] = w_frame[1][k];
                        fw_b[m] = w_frame[2][k];
                        ++m;
                    }

                    if (m > 0) {
                        double mr0 = 1.0, mr1 = 1.0, mr2 = 1.0;
                        double oc0 = 0.0, oc1 = 0.0, oc2 = 0.0;
                        dst_row[3 * c + 0] = static_cast<float>(em_pixel_combine(
                            vals_r, var_r, fw_r, m, pi_ch[0], cfg.outlier_scale, cfg.sig_alpha, ref_sky_med[0], cfg.pixel_iters, mr0, oc0
                        ));
                        dst_row[3 * c + 1] = static_cast<float>(em_pixel_combine(
                            vals_g, var_g, fw_g, m, pi_ch[1], cfg.outlier_scale, cfg.sig_alpha, ref_sky_med[1], cfg.pixel_iters, mr1, oc1
                        ));
                        dst_row[3 * c + 2] = static_cast<float>(em_pixel_combine(
                            vals_b, var_b, fw_b, m, pi_ch[2], cfg.outlier_scale, cfg.sig_alpha, ref_sky_med[2], cfg.pixel_iters, mr2, oc2
                        ));
                        loc_resp[0] += mr0;
                        loc_resp[1] += mr1;
                        loc_resp[2] += mr2;
                        loc_out[0] += oc0;
                        loc_out[1] += oc1;
                        loc_out[2] += oc2;
                        loc_pf += static_cast<double>(m);
                        loc_pc += 1.0;
                    }
                }
            }

            #pragma omp critical
            {
                for (int ch = 0; ch < 3; ++ch) {
                    full_resp_sum[ch] += loc_resp[ch];
                    full_out_sum[ch] += loc_out[ch];
                }
                full_pix_frames += loc_pf;
                full_pix_count += loc_pc;
            }
        }
    }

    if (em_stats_out) {
        EmStats st{};
        st.active = true;
        st.config = cfg;
        st.sampled_pixels = static_cast<int>(n_samp);
        st.global_iters_run = iters_run;
        st.final_max_rel_sigma_change = final_max_rel_change;
        for (int ch = 0; ch < 3; ++ch) {
            st.final_pi[ch] = pi_ch[ch];
            st.mean_inlier_resp[ch] = (full_pix_count > 0.0) ? (full_resp_sum[ch] / full_pix_count) : 1.0;
            st.outlier_frac_lt_05[ch] = (full_pix_frames > 0.0) ? (full_out_sum[ch] / full_pix_frames) : 0.0;
        }
        st.kish_n_eff = kish_em;
        st.kish_n_eff_prior = kish_prior;
        st.frame_names.reserve(n_act);
        st.frame_sigma_r.reserve(n_act);
        st.frame_sigma_g.reserve(n_act);
        st.frame_sigma_b.reserve(n_act);
        st.frame_eff_weight.reserve(n_act);
        st.frame_mean_resp.reserve(n_act);
        for (int k = 0; k < n_act; ++k) {
            st.frame_names.push_back(transforms[active_indices[k]].filename);
            st.frame_sigma_r.push_back(std::sqrt(sigma2[0][k]));
            st.frame_sigma_g.push_back(std::sqrt(sigma2[1][k]));
            st.frame_sigma_b.push_back(std::sqrt(sigma2[2][k]));
            st.frame_eff_weight.push_back(eff_w[k]);
            st.frame_mean_resp.push_back(frame_mean_r[k]);
        }
        *em_stats_out = std::move(st);
    }

    return stack_out;
}

} // namespace

std::vector<float> integrate_frames(
    const FrameCache& cache,
    std::vector<FrameTransform>& transforms,
    StackMode mode,
    const EmConfig& em_cfg,
    EmStats* em_stats_out,
    const std::vector<float>* flat_rgb
) {
    const int n_frames = cache.num_frames();
    if (n_frames == 0 || static_cast<int>(transforms.size()) != n_frames) {
        throw std::runtime_error("Invalid frame/transform count in integrate_frames");
    }

    std::vector<int> active_indices;
    active_indices.reserve(n_frames);
    int ref_idx = 0;
    double weight_sum = 0.0;
    for (int i = 0; i < n_frames; ++i) {
        if (transforms[i].is_reference) ref_idx = i;
        if (transforms[i].integrated && transforms[i].weight > 0.0) {
            active_indices.push_back(i);
            weight_sum += transforms[i].weight;
        }
    }
    const int n_act = static_cast<int>(active_indices.size());
    if (n_act == 0 || weight_sum <= 0.0) {
        throw std::runtime_error("Zero active frames in integrate_frames");
    }
    if (n_act > MAX_STACK_FRAMES) {
        throw std::runtime_error(
            "Active frame count exceeds fixed stack buffer (" + std::to_string(MAX_STACK_FRAMES) + ")"
        );
    }

    // Load reference RGB (applying flat_rgb if provided) for sky median & differential sky plane fitting
    std::vector<float> ref_buf;
    const float* ref_ptr = nullptr;
    if (!flat_rgb || flat_rgb->empty()) {
        ref_ptr = cache.rgb_data_if_in_ram(ref_idx);
    }
    if (!ref_ptr) {
        cache.load_rgb(ref_idx, ref_buf);
        apply_flat_rows_inplace(ref_buf, 0, ACTIVE_H, flat_rgb);
        ref_ptr = ref_buf.data();
    }

    // Estimate per-channel reference sky median on interior strided grid for PSF-tolerance floor
    double ref_sky_med[3] = {0.0, 0.0, 0.0};
    for (int ch = 0; ch < 3; ++ch) {
        std::vector<double> samp;
        samp.reserve(((ACTIVE_H - 2 * ROI_MARGIN) / 12) * ((ACTIVE_W - 2 * ROI_MARGIN) / 12));
        for (int r = ROI_MARGIN; r < ACTIVE_H - ROI_MARGIN; r += 12) {
            for (int c = ROI_MARGIN; c < ACTIVE_W - ROI_MARGIN; c += 12) {
                samp.push_back(static_cast<double>(ref_ptr[(static_cast<size_t>(r) * ACTIVE_W + c) * 3 + ch]));
            }
        }
        const size_t mid = samp.size() / 2;
        std::nth_element(samp.begin(), samp.begin() + mid, samp.end());
        ref_sky_med[ch] = samp[mid];
    }

    (void)get_lanczos3_lut();

    const int stream_threads = cache.is_disk_backed()
        ? std::min(omp_get_max_threads(), 4)
        : omp_get_max_threads();

    std::vector<SkyDiffPlane> sky_planes(n_frames);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(stream_threads)
    for (int k = 0; k < n_act; ++k) {
        const int f = active_indices[k];
        std::vector<float> f_buf;
        const float* f_ptr = nullptr;
        if (f == ref_idx) {
            f_ptr = ref_ptr;
        } else {
            if (!flat_rgb || flat_rgb->empty()) {
                f_ptr = cache.rgb_data_if_in_ram(f);
            }
            if (!f_ptr) {
                cache.load_rgb(f, f_buf);
                apply_flat_rows_inplace(f_buf, 0, ACTIVE_H, flat_rgb);
                f_ptr = f_buf.data();
            }
        }
        sky_planes[f] = fit_frame_sky_diff_plane(f_ptr, ref_ptr, transforms[f]);
    }
    ref_buf.clear();
    ref_buf.shrink_to_fit();

    if (mode == StackMode::EM) {
        return integrate_frames_em(
            cache, transforms, active_indices, sky_planes, ref_sky_med, em_cfg, em_stats_out, flat_rgb
        );
    }

    std::vector<float> stack_out(ACTIVE_PIXELS * 3, 0.0f);
    const double cx_center = (ACTIVE_W - 1) * 0.5;
    const double cy_center = (ACTIVE_H - 1) * 0.5;
    const double inv_w_norm = 1.0 / static_cast<double>(ACTIVE_W);
    const double inv_h_norm = 1.0 / static_cast<double>(ACTIVE_H);

    const bool need_strips = cache.is_disk_backed() || (flat_rgb && !flat_rgb->empty());
    const int STRIP_H = need_strips ? 192 : ACTIVE_H;
    std::vector<std::vector<float>> strip_bufs(n_act);
    std::vector<const float*> strip_ptrs(n_act, nullptr);
    std::vector<int> strip_r0(n_act, 0);
    std::vector<int> strip_h(n_act, ACTIVE_H);

    for (int r_out0 = 0; r_out0 < ACTIVE_H; r_out0 += STRIP_H) {
        const int r_out1 = std::min(ACTIVE_H, r_out0 + STRIP_H);

        if (need_strips) {
            const int io_threads = std::min(omp_get_max_threads(), 4);
            #pragma omp parallel for schedule(dynamic, 1) num_threads(io_threads)
            for (int k = 0; k < n_act; ++k) {
                const int f = active_indices[k];
                int rs = 0, re = ACTIVE_H;
                compute_strip_source_rows(transforms[f], r_out0, r_out1, cx_center, cy_center, rs, re);
                cache.load_rgb_rows(f, rs, re, strip_bufs[k]);
                apply_flat_rows_inplace(strip_bufs[k], rs, re, flat_rgb);
                strip_ptrs[k] = strip_bufs[k].data();
                strip_r0[k] = rs;
                strip_h[k] = re - rs;
            }
        } else {
            for (int k = 0; k < n_act; ++k) {
                strip_ptrs[k] = cache.rgb_data_if_in_ram(active_indices[k]);
                strip_r0[k] = 0;
                strip_h[k] = ACTIVE_H;
            }
        }

        #pragma omp parallel for schedule(static)
        for (int r = r_out0; r < r_out1; ++r) {
            const double ry = static_cast<double>(r) - cy_center;
            const double ny = ry * inv_h_norm;
            float* dst_row = stack_out.data() + static_cast<size_t>(r) * ACTIVE_W * 3;

            double vals_r[MAX_STACK_FRAMES];
            double vals_g[MAX_STACK_FRAMES];
            double vals_b[MAX_STACK_FRAMES];
            double pix_w[MAX_STACK_FRAMES];

            for (int c = 0; c < ACTIVE_W; ++c) {
                const double rx = static_cast<double>(c) - cx_center;
                const double nx = rx * inv_w_norm;

                int m = 0;
                double w_tot = 0.0;
                for (int k = 0; k < n_act; ++k) {
                    const int f = active_indices[k];
                    const auto& tr = transforms[f];
                    const double fx = cx_center + (tr.m00 * rx + tr.m01 * ry + tr.tx);
                    const double fy = cy_center + (tr.m10 * rx + tr.m11 * ry + tr.ty);
                    if (fy >= static_cast<double>(tr.valid_rows - 4)) {
                        continue;
                    }

                    double sr = 0.0, sg = 0.0, sb = 0.0;
                    sample_rgb_lanczos3_2d(strip_ptrs[k], fx, fy, sr, sg, sb, strip_r0[k], strip_h[k]);

                    const double inv_f = 1.0 / std::max(0.25, tr.flux_scale);
                    const auto& sp = sky_planes[f];
                    vals_r[m] = sr * inv_f - (sp.c0[0] + sp.cx[0] * nx + sp.cy[0] * ny);
                    vals_g[m] = sg * inv_f - (sp.c0[1] + sp.cx[1] * nx + sp.cy[1] * ny);
                    vals_b[m] = sb * inv_f - (sp.c0[2] + sp.cx[2] * nx + sp.cy[2] * ny);
                    pix_w[m] = tr.weight;
                    w_tot += tr.weight;
                    ++m;
                }

                if (m > 0 && w_tot > 0.0) {
                    const double inv_wt = 1.0 / w_tot;
                    for (int j = 0; j < m; ++j) pix_w[j] *= inv_wt;
                    dst_row[3 * c + 0] = static_cast<float>(winsorized_weighted_combine(vals_r, pix_w, m, ref_sky_med[0]));
                    dst_row[3 * c + 1] = static_cast<float>(winsorized_weighted_combine(vals_g, pix_w, m, ref_sky_med[1]));
                    dst_row[3 * c + 2] = static_cast<float>(winsorized_weighted_combine(vals_b, pix_w, m, ref_sky_med[2]));
                }
            }
        }
    }

    return stack_out;
}

} // namespace astro
