#include "em_registration.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <vector>

namespace astro {

RegMode parse_reg_mode(const std::string& mode_str) {
    if (mode_str == "stars" || mode_str == "default") {
        return RegMode::Stars;
    }
    if (mode_str == "em-image" || mode_str == "em_image") {
        return RegMode::EmImage;
    }
    throw std::runtime_error("Unknown --reg-mode: " + mode_str + " (expected: stars, em-image)");
}

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double DEG_TO_RAD = PI / 180.0;
constexpr double RAD_TO_DEG = 180.0 / PI;

using cpx = std::complex<float>;

void fft1d(cpx* a, int n, bool invert) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * PI / static_cast<double>(len) * (invert ? 1.0 : -1.0);
        const cpx wlen(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        for (int i = 0; i < n; i += len) {
            cpx w(1.0f, 0.0f);
            const int half = len >> 1;
            for (int j = 0; j < half; ++j) {
                const cpx u = a[i + j];
                const cpx v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (invert) {
        const float inv_n = 1.0f / static_cast<float>(n);
        for (int i = 0; i < n; ++i) a[i] *= inv_n;
    }
}

void fft2d(std::vector<cpx>& data, int n, bool invert) {
    std::vector<cpx> col(n);
    // Rows
    for (int r = 0; r < n; ++r) {
        fft1d(data.data() + static_cast<size_t>(r) * n, n, invert);
    }
    // Columns
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) col[r] = data[static_cast<size_t>(r) * n + c];
        fft1d(col.data(), n, invert);
        for (int r = 0; r < n; ++r) data[static_cast<size_t>(r) * n + c] = col[r];
    }
}

inline float sample_bilinear(const float* img, int h, int w, double x, double y) {
    if (x < 0.0 || x >= w - 1.0 || y < 0.0 || y >= h - 1.0) return 0.0f;
    const int ix = static_cast<int>(x);
    const int iy = static_cast<int>(y);
    const float fx = static_cast<float>(x - ix);
    const float fy = static_cast<float>(y - iy);
    const float* r0 = img + static_cast<size_t>(iy) * w + ix;
    const float* r1 = r0 + w;
    const float v0 = r0[0] + fx * (r0[1] - r0[0]);
    const float v1 = r1[0] + fx * (r1[1] - r1[0]);
    return v0 + fy * (v1 - v0);
}

inline float median9(float v[9]) {
    for (int i = 1; i < 9; ++i) {
        const float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }
    return v[4];
}

// Build a background-subtracted, isolated-hot-pixel-despiked luminance proxy for E-step registration ONLY.
// Prevents sensor-fixed vignetting bowls and hot pixels from locking registration at (dx=0, dy=0).
void build_clean_luminance_proxy(
    const float* rgb,
    int valid_rows,
    std::vector<float>& lum_clean,
    double& out_sky_sigma,
    double& out_grad_sharpness
) {
    lum_clean.assign(ACTIVE_PIXELS, 0.0f);
    std::vector<float> raw_lum(ACTIVE_PIXELS, 0.0f);
    const int h_use = std::min(ACTIVE_H, std::max(0, valid_rows));

    for (int r = 0; r < h_use; ++r) {
        const float* src = rgb + static_cast<size_t>(r) * ACTIVE_W * 3;
        float* dst = raw_lum.data() + static_cast<size_t>(r) * ACTIVE_W;
        for (int c = 0; c < ACTIVE_W; ++c) {
            dst[c] = 0.25f * src[3 * c + 0] + 0.50f * src[3 * c + 1] + 0.25f * src[3 * c + 2];
        }
    }

    // 64x64 coarse background mesh (median per cell) to remove vignetting & sky gradient
    constexpr int CELL = 64;
    const int bh = (h_use + CELL - 1) / CELL;
    const int bw = (ACTIVE_W + CELL - 1) / CELL;
    std::vector<float> cell_med(static_cast<size_t>(bh) * bw, 0.0f);
    std::vector<float> cell_mads;
    cell_mads.reserve(static_cast<size_t>(bh) * bw);

    std::vector<float> buf;
    buf.reserve(CELL * CELL / 4);
    for (int br = 0; br < bh; ++br) {
        const int r0 = br * CELL;
        const int r1 = std::min(h_use, r0 + CELL);
        for (int bc = 0; bc < bw; ++bc) {
            const int c0 = bc * CELL;
            const int c1 = std::min(ACTIVE_W, c0 + CELL);
            buf.clear();
            for (int r = r0; r < r1; r += 2) {
                const float* row = raw_lum.data() + static_cast<size_t>(r) * ACTIVE_W;
                for (int c = c0; c < c1; c += 2) {
                    buf.push_back(row[c]);
                }
            }
            if (buf.empty()) continue;
            const size_t mid = buf.size() / 2;
            std::nth_element(buf.begin(), buf.begin() + mid, buf.end());
            const float med = buf[mid];
            cell_med[static_cast<size_t>(br) * bw + bc] = med;

            if (br >= 1 && br < bh - 1 && bc >= 1 && bc < bw - 1) {
                for (float& v : buf) v = std::abs(v - med);
                std::nth_element(buf.begin(), buf.begin() + mid, buf.end());
                cell_mads.push_back(buf[mid] * 1.4826f);
            }
        }
    }

    double sky_sig = 25.0;
    if (!cell_mads.empty()) {
        const size_t q40 = static_cast<size_t>(cell_mads.size() * 0.40);
        std::nth_element(cell_mads.begin(), cell_mads.begin() + q40, cell_mads.end());
        sky_sig = std::max(1.0, static_cast<double>(cell_mads[q40]));
    }
    out_sky_sigma = sky_sig;

    // Subtract bilinearly interpolated background mesh
    std::vector<float> bg_sub(ACTIVE_PIXELS, 0.0f);
    for (int r = 0; r < h_use; ++r) {
        const double gy = std::clamp((static_cast<double>(r) - (CELL * 0.5 - 0.5)) / CELL, 0.0, std::max(0.0, bh - 1.0001));
        const int iy = static_cast<int>(gy);
        const int iy1 = std::min(bh - 1, iy + 1);
        const float fy = static_cast<float>(gy - iy);

        const float* src = raw_lum.data() + static_cast<size_t>(r) * ACTIVE_W;
        float* dst = bg_sub.data() + static_cast<size_t>(r) * ACTIVE_W;
        for (int c = 0; c < ACTIVE_W; ++c) {
            const double gx = std::clamp((static_cast<double>(c) - (CELL * 0.5 - 0.5)) / CELL, 0.0, std::max(0.0, bw - 1.0001));
            const int ix = static_cast<int>(gx);
            const int ix1 = std::min(bw - 1, ix + 1);
            const float fx = static_cast<float>(gx - ix);

            const float b00 = cell_med[static_cast<size_t>(iy) * bw + ix];
            const float b01 = cell_med[static_cast<size_t>(iy) * bw + ix1];
            const float b10 = cell_med[static_cast<size_t>(iy1) * bw + ix];
            const float b11 = cell_med[static_cast<size_t>(iy1) * bw + ix1];
            const float bg = (1.0f - fy) * ((1.0f - fx) * b00 + fx * b01) + fy * ((1.0f - fx) * b10 + fx * b11);
            dst[c] = src[c] - bg;
        }
    }

    // Despike isolated hot/cold sensor pixels (3x3 median check at 4.5*sky_sig)
    // without touching smooth stars/nebulae (which have FWHM ~ 8-11 px).
    const float spike_thr = static_cast<float>(4.5 * sky_sig);
    for (int r = 1; r < h_use - 1; ++r) {
        const float* pm = bg_sub.data() + static_cast<size_t>(r - 1) * ACTIVE_W;
        const float* p0 = bg_sub.data() + static_cast<size_t>(r) * ACTIVE_W;
        const float* pp = bg_sub.data() + static_cast<size_t>(r + 1) * ACTIVE_W;
        float* dst = lum_clean.data() + static_cast<size_t>(r) * ACTIVE_W;
        for (int c = 1; c < ACTIVE_W - 1; ++c) {
            const float v = p0[c];
            float nb[9] = {
                pm[c - 1], pm[c], pm[c + 1],
                p0[c - 1], v,     p0[c + 1],
                pp[c - 1], pp[c], pp[c + 1]
            };
            const float med = median9(nb);
            dst[c] = (std::abs(v - med) > spike_thr) ? med : v;
        }
    }

    // Star-free optical sharpness proxy: gradient energy / signal energy on bright-ish pixels (>3*sigma)
    double grad_e = 0.0;
    double sig_e = 0.0;
    const float sig_cut = static_cast<float>(3.0 * sky_sig);
    for (int r = ROI_MARGIN; r < h_use - ROI_MARGIN; r += 4) {
        const float* row = lum_clean.data() + static_cast<size_t>(r) * ACTIVE_W;
        const float* row_d = lum_clean.data() + static_cast<size_t>(r + 1) * ACTIVE_W;
        for (int c = ROI_MARGIN; c < ACTIVE_W - ROI_MARGIN; c += 4) {
            const float v = row[c];
            if (v > sig_cut && v < 8000.0f) {
                const float gx = row[c + 1] - v;
                const float gy = row_d[c] - v;
                grad_e += static_cast<double>(gx * gx + gy * gy);
                sig_e += static_cast<double>(v * v);
            }
        }
    }
    out_grad_sharpness = (sig_e > 1e-6) ? (grad_e / sig_e) : 1.0;
}

bool solve_linear_4x4(const double A_in[4][4], const double b_in[4], double x[4], double A_inv[4][4]) {
    double M[4][8] = {};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            M[i][j] = A_in[i][j];
            M[i][4 + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    double rhs[4] = {b_in[0], b_in[1], b_in[2], b_in[3]};
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) {
            if (std::abs(M[r][col]) > std::abs(M[piv][col])) piv = r;
        }
        if (std::abs(M[piv][col]) < 1e-14) return false;
        if (piv != col) {
            for (int j = 0; j < 8; ++j) std::swap(M[col][j], M[piv][j]);
            std::swap(rhs[col], rhs[piv]);
        }
        const double inv = 1.0 / M[col][col];
        for (int j = 0; j < 8; ++j) M[col][j] *= inv;
        rhs[col] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double f = M[r][col];
            for (int j = 0; j < 8; ++j) M[r][j] -= f * M[col][j];
            rhs[r] -= f * rhs[col];
        }
    }
    for (int i = 0; i < 4; ++i) {
        x[i] = rhs[i];
        for (int j = 0; j < 4; ++j) A_inv[i][j] = M[i][4 + j];
    }
    return true;
}

} // namespace

std::vector<FrameTransform> register_all_frames_em_image(
    FrameCache& cache,
    const std::vector<std::string>& filenames,
    const std::vector<int>& valid_rows_vec,
    int ref_index,
    const EmRegConfig& cfg,
    EmRegStats* stats_out
) {
    const int n_frames = cache.num_frames();
    if (n_frames == 0 || ref_index < 0 || ref_index >= n_frames) {
        throw std::runtime_error("Invalid frame count or ref_index in register_all_frames_em_image");
    }

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Build clean background-subtracted, hot-pixel-despiked luminance proxies & 4x-binned coarse frames
    //    Streaming one frame per thread to keep peak RAM bounded even for 90+ 18MP frames.
    constexpr int N_FFT = 1024;
    const int bin = std::max(2, cfg.coarse_bin);
    const double half_fft = N_FFT * 0.5;
    const int max_shift_c = std::min(N_FFT / 4, static_cast<int>(std::ceil(cfg.max_shift_px / bin)));

    std::vector<double> sky_sigma(n_frames, 25.0);
    std::vector<double> grad_sharpness(n_frames, 1.0);
    std::vector<std::vector<float>> coarse_frames(n_frames, std::vector<float>(static_cast<size_t>(N_FFT) * N_FFT, 0.0f));
    std::vector<double> coarse_energy(n_frames, 1.0);
    std::vector<double> coarse_sigma(n_frames, 6.0);

    const int stream_threads = cache.is_disk_backed()
        ? std::min(omp_get_max_threads(), 4)
        : omp_get_max_threads();

    #pragma omp parallel for schedule(dynamic, 1) num_threads(stream_threads)
    for (int k = 0; k < n_frames; ++k) {
        std::vector<float> rgb_buf;
        const float* rgb_ptr = cache.rgb_data_if_in_ram(k);
        if (!rgb_ptr) {
            cache.load_rgb(k, rgb_buf);
            rgb_ptr = rgb_buf.data();
        }
        std::vector<float> lum_k;
        build_clean_luminance_proxy(
            rgb_ptr,
            valid_rows_vec[k],
            lum_k,
            sky_sigma[k],
            grad_sharpness[k]
        );
        rgb_buf.clear();
        rgb_buf.shrink_to_fit();

        const float* src = lum_k.data();
        float* dst = coarse_frames[k].data();
        const int h_use = std::min(ACTIVE_H - ROI_MARGIN, valid_rows_vec[k] - 16);
        const int r_min = ROI_MARGIN;
        const int c_min = ROI_MARGIN;
        const int c_max = ACTIVE_W - ROI_MARGIN;
        const double taper_px = 64.0;
        double eng = 0.0;

        for (int gy = 0; gy < N_FFT; ++gy) {
            const double sy_c = CY_CENTER + (static_cast<double>(gy) - half_fft + 0.5) * bin;
            const int sr0 = static_cast<int>(std::floor(sy_c - 0.5 * bin));
            if (sr0 < r_min || sr0 + bin > h_use) continue;
            const double wy_edge = std::min(
                std::clamp((sy_c - r_min) / taper_px, 0.0, 1.0),
                std::clamp((h_use - sy_c) / taper_px, 0.0, 1.0)
            );
            const double wy = 0.5 - 0.5 * std::cos(PI * wy_edge);

            for (int gx = 0; gx < N_FFT; ++gx) {
                const double sx_c = CX_CENTER + (static_cast<double>(gx) - half_fft + 0.5) * bin;
                const int sc0 = static_cast<int>(std::floor(sx_c - 0.5 * bin));
                if (sc0 < c_min || sc0 + bin > c_max) continue;
                const double wx_edge = std::min(
                    std::clamp((sx_c - c_min) / taper_px, 0.0, 1.0),
                    std::clamp((c_max - sx_c) / taper_px, 0.0, 1.0)
                );
                const double wx = 0.5 - 0.5 * std::cos(PI * wx_edge);

                double acc = 0.0;
                for (int dr = 0; dr < bin; ++dr) {
                    const float* row = src + static_cast<size_t>(sr0 + dr) * ACTIVE_W + sc0;
                    for (int dc = 0; dc < bin; ++dc) acc += row[dc];
                }
                const float val = static_cast<float>((acc / (bin * bin)) * (wx * wy));
                dst[static_cast<size_t>(gy) * N_FFT + gx] = val;
                eng += static_cast<double>(val) * static_cast<double>(val);
            }
        }
        coarse_energy[k] = std::max(1e-6, eng);
        coarse_sigma[k] = std::max(0.5, sky_sigma[k] / static_cast<double>(bin));

        cache.store_lum(k, lum_k);
    }

    // Build candidate rotation angles
    std::vector<double> angles_deg;
    const int n_ang_half = std::max(0, static_cast<int>(std::round(cfg.angle_search_deg / std::max(0.02, cfg.angle_step_deg))));
    for (int ia = -n_ang_half; ia <= n_ang_half; ++ia) {
        angles_deg.push_back(ia * cfg.angle_step_deg);
    }

    std::vector<double> est_dx(n_frames, 0.0);
    std::vector<double> est_dy(n_frames, 0.0);
    std::vector<double> est_dtheta_deg(n_frames, 0.0);
    std::vector<double> est_scale(n_frames, 1.0);
    std::vector<double> est_flux(n_frames, 1.0);
    std::vector<double> coarse_ncc(n_frames, 1.0);
    std::vector<double> coarse_entropy(n_frames, 0.0);

    // Pre-shifted coarse frames for leave-one-out consensus mu_sum
    std::vector<std::vector<float>> shifted_coarse(n_frames, std::vector<float>(static_cast<size_t>(N_FFT) * N_FFT, 0.0f));
    shifted_coarse[ref_index] = coarse_frames[ref_index];
    std::vector<float> mu_sum_coarse = coarse_frames[ref_index];
    std::vector<cpx> mu_sum_fft(static_cast<size_t>(N_FFT) * N_FFT);

    for (int it = 0; it < cfg.coarse_iters; ++it) {
        // Compute FFT of current coarse consensus sum once per iteration
        for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
            mu_sum_fft[idx] = cpx(mu_sum_coarse[idx], 0.0f);
        }
        fft2d(mu_sum_fft, N_FFT, false);

        std::vector<std::vector<float>> next_shifted(n_frames);
        next_shifted[ref_index] = coarse_frames[ref_index];

        #pragma omp parallel for schedule(dynamic, 1)
        for (int k = 0; k < n_frames; ++k) {
            if (k == ref_index) continue;

            // Leave-one-out consensus FFT: on it == 0, mu_loo is ref_index; on it > 0, exclude frame k!
            std::vector<cpx> mu_loo_fft = mu_sum_fft;
            double mu_loo_eng = 0.0;
            const double inv_n_loo = (it == 0) ? 1.0 : (1.0 / std::max(1, n_frames - 1));

            if (it > 0) {
                std::vector<cpx> self_fft(static_cast<size_t>(N_FFT) * N_FFT);
                for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
                    self_fft[idx] = cpx(shifted_coarse[k][idx], 0.0f);
                    const double mv = (static_cast<double>(mu_sum_coarse[idx]) - static_cast<double>(shifted_coarse[k][idx])) * inv_n_loo;
                    mu_loo_eng += mv * mv;
                }
                fft2d(self_fft, N_FFT, false);
                for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
                    mu_loo_fft[idx] = (mu_loo_fft[idx] - self_fft[idx]) * static_cast<float>(inv_n_loo);
                }
            } else {
                for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
                    const double mv = static_cast<double>(mu_sum_coarse[idx]);
                    mu_loo_eng += mv * mv;
                }
            }
            mu_loo_eng = std::max(1e-6, mu_loo_eng);

            // Narrow angle search on it > 0 around previous best angle
            std::vector<double> search_angles;
            if (it == 0) {
                search_angles = angles_deg;
            } else {
                for (int da = -2; da <= 2; ++da) {
                    search_angles.push_back(est_dtheta_deg[k] + da * (cfg.angle_step_deg * 0.5));
                }
            }

            double best_corr = -std::numeric_limits<double>::infinity();
            int best_sx = 0;
            int best_sy = 0;
            double best_ang = 0.0;
            std::vector<float> best_rot_img(static_cast<size_t>(N_FFT) * N_FFT, 0.0f);
            std::vector<double> best_patch_corr(25, 0.0);

            std::vector<float> rot_img(static_cast<size_t>(N_FFT) * N_FFT, 0.0f);
            std::vector<cpx> work_fft(static_cast<size_t>(N_FFT) * N_FFT);

            for (double ang_deg : search_angles) {
                const double rad = ang_deg * DEG_TO_RAD;
                const double ca = std::cos(rad);
                const double sa = std::sin(rad);

                // Rotate coarse_frames[k] by ang_deg into reference orientation:
                // fx = half + (ca * rx - sa * ry), fy = half + (sa * rx + ca * ry)
                for (int gy = 0; gy < N_FFT; ++gy) {
                    const double ry = static_cast<double>(gy) - half_fft;
                    float* dst_row = rot_img.data() + static_cast<size_t>(gy) * N_FFT;
                    for (int gx = 0; gx < N_FFT; ++gx) {
                        const double rx = static_cast<double>(gx) - half_fft;
                        const double fx = half_fft + (ca * rx - sa * ry);
                        const double fy = half_fft + (sa * rx + ca * ry);
                        dst_row[gx] = sample_bilinear(coarse_frames[k].data(), N_FFT, N_FFT, fx, fy);
                    }
                }

                for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
                    work_fft[idx] = cpx(rot_img[idx], 0.0f);
                }
                fft2d(work_fft, N_FFT, false);

                // Cross-correlation C(dx, dy) = IFFT(conj(FFT(mu_loo)) * FFT(rot_img))
                for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
                    work_fft[idx] = std::conj(mu_loo_fft[idx]) * work_fft[idx];
                }
                fft2d(work_fft, N_FFT, true);

                // Find peak within [-max_shift_c, +max_shift_c]
                double loc_best = -std::numeric_limits<double>::infinity();
                int loc_sx = 0;
                int loc_sy = 0;
                for (int sy = -max_shift_c; sy <= max_shift_c; ++sy) {
                    const int iy = (sy < 0) ? (N_FFT + sy) : sy;
                    const size_t row_off = static_cast<size_t>(iy) * N_FFT;
                    for (int sx = -max_shift_c; sx <= max_shift_c; ++sx) {
                        const int ix = (sx < 0) ? (N_FFT + sx) : sx;
                        const double val = static_cast<double>(work_fft[row_off + ix].real());
                        if (val > loc_best) {
                            loc_best = val;
                            loc_sx = sx;
                            loc_sy = sy;
                        }
                    }
                }

                if (loc_best > best_corr) {
                    best_corr = loc_best;
                    best_sx = loc_sx;
                    best_sy = loc_sy;
                    best_ang = ang_deg;
                    best_rot_img = rot_img;

                    for (int dy = -2; dy <= 2; ++dy) {
                        const int iy = ((loc_sy + dy) % N_FFT + N_FFT) % N_FFT;
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int ix = ((loc_sx + dx) % N_FFT + N_FFT) % N_FFT;
                            best_patch_corr[(dy + 2) * 5 + (dx + 2)] =
                                static_cast<double>(work_fft[static_cast<size_t>(iy) * N_FFT + ix].real());
                        }
                    }
                }
            }

            // Soft-EM E-step: posterior q(dx, dy) over 5x5 coarse neighborhood around peak
            // Using exact Gaussian log-likelihood difference: delta_LL = (C - C_max) / sigma_coarse^2
            const double inv_var_c = 1.0 / std::max(1.0, coarse_sigma[k] * coarse_sigma[k]);
            double q_w[25];
            double q_sum = 0.0;
            for (int p = 0; p < 25; ++p) {
                const double dll = std::clamp((best_patch_corr[p] - best_corr) * inv_var_c, -50.0, 0.0);
                q_w[p] = std::exp(dll);
                q_sum += q_w[p];
            }
            double exp_sx = 0.0;
            double exp_sy = 0.0;
            double entropy = 0.0;
            for (int dy = -2; dy <= 2; ++dy) {
                for (int dx = -2; dx <= 2; ++dx) {
                    const int p = (dy + 2) * 5 + (dx + 2);
                    q_w[p] /= std::max(1e-30, q_sum);
                    exp_sx += q_w[p] * (best_sx + dx);
                    exp_sy += q_w[p] * (best_sy + dy);
                    if (q_w[p] > 1e-12) entropy -= q_w[p] * std::log(q_w[p]);
                }
            }

            est_dx[k] = exp_sx * bin;
            est_dy[k] = exp_sy * bin;
            est_dtheta_deg[k] = best_ang;
            coarse_ncc[k] = best_corr / std::sqrt(mu_loo_eng * coarse_energy[k]);
            coarse_entropy[k] = entropy;

            // M-step: shift best_rot_img by posterior q_w (Soft-EM) or by (exp_sx, exp_sy)
            std::vector<float> sh_img(static_cast<size_t>(N_FFT) * N_FFT, 0.0f);
            if (cfg.use_soft_coarse_mstep) {
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        const double w = q_w[(dy + 2) * 5 + (dx + 2)];
                        if (w < 1e-4) continue;
                        const int ox = best_sx + dx;
                        const int oy = best_sy + dy;
                        const float wf = static_cast<float>(w);
                        for (int gy = 0; gy < N_FFT; ++gy) {
                            const int sy_src = gy + oy;
                            if (sy_src < 0 || sy_src >= N_FFT) continue;
                            const float* src_row = best_rot_img.data() + static_cast<size_t>(sy_src) * N_FFT;
                            float* dst_row = sh_img.data() + static_cast<size_t>(gy) * N_FFT;
                            for (int gx = 0; gx < N_FFT; ++gx) {
                                const int sx_src = gx + ox;
                                if (sx_src < 0 || sx_src >= N_FFT) continue;
                                dst_row[gx] += wf * src_row[sx_src];
                            }
                        }
                    }
                }
            } else {
                for (int gy = 0; gy < N_FFT; ++gy) {
                    float* dst_row = sh_img.data() + static_cast<size_t>(gy) * N_FFT;
                    for (int gx = 0; gx < N_FFT; ++gx) {
                        dst_row[gx] = sample_bilinear(best_rot_img.data(), N_FFT, N_FFT, gx + exp_sx, gy + exp_sy);
                    }
                }
            }
            next_shifted[k] = std::move(sh_img);
        }

        // Rebuild coarse consensus sum
        shifted_coarse = std::move(next_shifted);
        std::fill(mu_sum_coarse.begin(), mu_sum_coarse.end(), 0.0f);
        for (int k = 0; k < n_frames; ++k) {
            for (size_t idx = 0; idx < static_cast<size_t>(N_FFT) * N_FFT; ++idx) {
                mu_sum_coarse[idx] += shifted_coarse[k][idx];
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();

    // Free coarse buffers before Phase B
    coarse_frames.clear();
    coarse_frames.shrink_to_fit();
    shifted_coarse.clear();
    shifted_coarse.shrink_to_fit();
    mu_sum_coarse.clear();
    mu_sum_coarse.shrink_to_fit();
    mu_sum_fft.clear();
    mu_sum_fft.shrink_to_fit();

    // Record coarse estimates for logging
    std::vector<double> coarse_dx_log = est_dx;
    std::vector<double> coarse_dy_log = est_dy;
    std::vector<double> coarse_dtheta_log = est_dtheta_deg;

    // 3. Phase B: Full-resolution 1x Leave-One-Out Huber-IRLS Gauss-Newton EM refinement
    // Parameterize each frame by 4-DOF similarity (a, b, tx, ty):
    //   fx = CX_CENTER + a*rx - b*ry + tx
    //   fy = CY_CENTER + b*rx + a*ry + ty
    std::vector<double> par_a(n_frames, 1.0);
    std::vector<double> par_b(n_frames, 0.0);
    std::vector<double> par_tx(n_frames, 0.0);
    std::vector<double> par_ty(n_frames, 0.0);
    std::vector<double> post_sig_dx(n_frames, 0.0);
    std::vector<double> post_sig_dy(n_frames, 0.0);

    for (int k = 0; k < n_frames; ++k) {
        if (k == ref_index) continue;
        const double rad = est_dtheta_deg[k] * DEG_TO_RAD;
        par_a[k] = std::cos(rad);
        par_b[k] = std::sin(rad);
        par_tx[k] = est_dx[k];
        par_ty[k] = est_dy[k];
    }

    const int stride = std::max(1, cfg.fine_stride);
    std::vector<float> mu_full(ACTIVE_PIXELS, 0.0f);
    std::vector<float> mu_cnt(ACTIVE_PIXELS, 0.0f);
    std::vector<float> mu_mean(ACTIVE_PIXELS, 0.0f);
    std::vector<float> mu_smooth(ACTIVE_PIXELS, 0.0f);
    std::vector<float> mu_tmp(ACTIVE_PIXELS, 0.0f);

    for (int it = 0; it < cfg.fine_iters; ++it) {
        // M-step: Build full-resolution consensus image mu_full by streaming one lum frame at a time
        std::fill(mu_full.begin(), mu_full.end(), 0.0f);
        std::fill(mu_cnt.begin(), mu_cnt.end(), 0.0f);

        std::vector<float> lum_k;
        for (int k = 0; k < n_frames; ++k) {
            cache.load_lum(k, lum_k);
            const double a = par_a[k];
            const double b = par_b[k];
            const double tx = par_tx[k];
            const double ty = par_ty[k];
            const double inv_f = 1.0 / std::max(0.25, est_flux[k]);
            const int vrows_k = valid_rows_vec[k];
            const float* lk_ptr = lum_k.data();

            #pragma omp parallel for schedule(static)
            for (int r = ROI_MARGIN; r < ACTIVE_H - ROI_MARGIN; ++r) {
                const double ry = static_cast<double>(r) - CY_CENTER;
                float* dst_m = mu_full.data() + static_cast<size_t>(r) * ACTIVE_W;
                float* dst_c = mu_cnt.data() + static_cast<size_t>(r) * ACTIVE_W;
                for (int c = ROI_MARGIN; c < ACTIVE_W - ROI_MARGIN; ++c) {
                    const double rx = static_cast<double>(c) - CX_CENTER;
                    const double fx = CX_CENTER + (a * rx - b * ry + tx);
                    const double fy = CY_CENTER + (b * rx + a * ry + ty);
                    if (fx < 2.0 || fx >= ACTIVE_W - 2.0 || fy < 2.0 || fy >= vrows_k - 2.0) continue;
                    dst_m[c] += static_cast<float>(static_cast<double>(sample_bilinear(lk_ptr, ACTIVE_H, ACTIVE_W, fx, fy)) * inv_f);
                    dst_c[c] += 1.0f;
                }
            }
        }
        lum_k.clear();
        lum_k.shrink_to_fit();

        #pragma omp parallel for schedule(static)
        for (int r = ROI_MARGIN; r < ACTIVE_H - ROI_MARGIN; ++r) {
            const float* src_m = mu_full.data() + static_cast<size_t>(r) * ACTIVE_W;
            const float* src_c = mu_cnt.data() + static_cast<size_t>(r) * ACTIVE_W;
            float* dst_avg = mu_mean.data() + static_cast<size_t>(r) * ACTIVE_W;
            for (int c = ROI_MARGIN; c < ACTIVE_W - ROI_MARGIN; ++c) {
                dst_avg[c] = (src_c[c] > 0.0f) ? (src_m[c] / src_c[c]) : 0.0f;
            }
        }

        // Separable 5-tap Gaussian smooth [1,4,6,4,1]/16 of mu_mean ONLY for noise-free Jacobian gradients
        // (eliminates errors-in-variables Hessian attenuation from sky pixel noise!)
        #pragma omp parallel for schedule(static)
        for (int r = ROI_MARGIN; r < ACTIVE_H - ROI_MARGIN; ++r) {
            const float* src = mu_mean.data() + static_cast<size_t>(r) * ACTIVE_W;
            float* dst = mu_tmp.data() + static_cast<size_t>(r) * ACTIVE_W;
            for (int c = ROI_MARGIN + 2; c < ACTIVE_W - ROI_MARGIN - 2; ++c) {
                dst[c] = (src[c - 2] + 4.0f * src[c - 1] + 6.0f * src[c] + 4.0f * src[c + 1] + src[c + 2]) * 0.0625f;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int r = ROI_MARGIN + 2; r < ACTIVE_H - ROI_MARGIN - 2; ++r) {
            const float* rm2 = mu_tmp.data() + static_cast<size_t>(r - 2) * ACTIVE_W;
            const float* rm1 = mu_tmp.data() + static_cast<size_t>(r - 1) * ACTIVE_W;
            const float* r0  = mu_tmp.data() + static_cast<size_t>(r) * ACTIVE_W;
            const float* rp1 = mu_tmp.data() + static_cast<size_t>(r + 1) * ACTIVE_W;
            const float* rp2 = mu_tmp.data() + static_cast<size_t>(r + 2) * ACTIVE_W;
            float* dst = mu_smooth.data() + static_cast<size_t>(r) * ACTIVE_W;
            for (int c = ROI_MARGIN + 2; c < ACTIVE_W - ROI_MARGIN - 2; ++c) {
                dst[c] = (rm2[c] + 4.0f * rm1[c] + 6.0f * r0[c] + 4.0f * rp1[c] + rp2[c]) * 0.0625f;
            }
        }

        // E/M transform refinement: align EVERY frame (including ref_index to measure consensus drift,
        // then re-anchor ref_index to identity!) against leave-one-out consensus mu_loo.
        const double inv_scale_norm = 1.0 / 1000.0;
        std::vector<double> d_a(n_frames, 0.0);
        std::vector<double> d_b(n_frames, 0.0);
        std::vector<double> d_tx(n_frames, 0.0);
        std::vector<double> d_ty(n_frames, 0.0);

        #pragma omp parallel for schedule(dynamic, 1) num_threads(stream_threads)
        for (int k = 0; k < n_frames; ++k) {
            std::vector<float> lk;
            cache.load_lum(k, lk);
            const float* lk_ptr = lk.data();
            const double a = par_a[k];
            const double b = par_b[k];
            const double tx = par_tx[k];
            const double ty = par_ty[k];
            const double inv_f = 1.0 / std::max(0.25, est_flux[k]);
            const double h_cut = cfg.huber_k * sky_sigma[k];
            const double sig_flux_thr = 2.0 * sky_sigma[ref_index];

            double H[4][4] = {};
            double rhs[4] = {};
            double flux_num = 0.0;
            double flux_den = 0.0;

            for (int r = ROI_MARGIN + 4; r < ACTIVE_H - ROI_MARGIN - 4; r += stride) {
                const double ry = static_cast<double>(r) - CY_CENTER;
                const double ry_n = ry * inv_scale_norm;
                const size_t row_off = static_cast<size_t>(r) * ACTIVE_W;
                const size_t row_m = static_cast<size_t>(r - 1) * ACTIVE_W;
                const size_t row_p = static_cast<size_t>(r + 1) * ACTIVE_W;

                for (int c = ROI_MARGIN + 4; c < ACTIVE_W - ROI_MARGIN - 4; c += stride) {
                    const double cnt = static_cast<double>(mu_cnt[row_off + c]);
                    if (cnt < 3.0) continue;

                    const double rx = static_cast<double>(c) - CX_CENTER;
                    const double rx_n = rx * inv_scale_norm;
                    const double fx = CX_CENTER + (a * rx - b * ry + tx);
                    const double fy = CY_CENTER + (b * rx + a * ry + ty);
                    if (fx < 2.0 || fx >= ACTIVE_W - 2.0 || fy < 2.0 || fy >= valid_rows_vec[k] - 2.0) continue;

                    const double ik_raw = static_cast<double>(sample_bilinear(lk_ptr, ACTIVE_H, ACTIVE_W, fx, fy));
                    const double ik = ik_raw * inv_f;

                    // Leave-one-out consensus value and smoothed consensus gradient
                    const double mu_loo = (static_cast<double>(mu_full[row_off + c]) - ik) / (cnt - 1.0);
                    const double gx = 0.5 * (static_cast<double>(mu_smooth[row_off + c + 1]) - static_cast<double>(mu_smooth[row_off + c - 1]));
                    const double gy = 0.5 * (static_cast<double>(mu_smooth[row_p + c]) - static_cast<double>(mu_smooth[row_m + c]));

                    const double res = ik - mu_loo;
                    const double ares = std::abs(res);
                    const double w = (ares <= h_cut) ? 1.0 : (h_cut / ares);

                    const double J[4] = {
                        gx * rx_n + gy * ry_n,
                        -gx * ry_n + gy * rx_n,
                        gx,
                        gy
                    };

                    for (int i = 0; i < 4; ++i) {
                        rhs[i] -= w * J[i] * res;
                        for (int j = i; j < 4; ++j) {
                            H[i][j] += w * J[i] * J[j];
                        }
                    }

                    if (k != ref_index && mu_loo > sig_flux_thr && mu_loo < 6000.0) {
                        flux_num += w * mu_loo * ik_raw;
                        flux_den += w * mu_loo * mu_loo;
                    }
                }
            }

            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < i; ++j) H[i][j] = H[j][i];
                H[i][i] += 1e-6;
            }

            double dp[4] = {};
            double H_inv[4][4] = {};
            if (solve_linear_4x4(H, rhs, dp, H_inv)) {
                d_a[k] = std::clamp(dp[0] * inv_scale_norm, -0.005, 0.005);
                d_b[k] = std::clamp(dp[1] * inv_scale_norm, -0.005, 0.005);
                d_tx[k] = std::clamp(dp[2], -4.0, 4.0);
                d_ty[k] = std::clamp(dp[3], -4.0, 4.0);

                // Laplace posterior uncertainty: Cov(p) = sigma_k^2 * H_inv
                const double var_k = sky_sigma[k] * sky_sigma[k];
                post_sig_dx[k] = std::sqrt(std::max(0.0, var_k * H_inv[2][2]));
                post_sig_dy[k] = std::sqrt(std::max(0.0, var_k * H_inv[3][3]));
            }

            if (k != ref_index && flux_den > 1e3) {
                est_flux[k] = std::clamp(flux_num / flux_den, 0.5, 2.0);
            }
        }

        // Apply updates while anchoring ref_index to exact identity (removes global consensus gauge drift!)
        for (int k = 0; k < n_frames; ++k) {
            if (k == ref_index) continue;
            par_a[k] += (d_a[k] - d_a[ref_index]);
            par_b[k] += (d_b[k] - d_b[ref_index]);
            par_tx[k] += (d_tx[k] - d_tx[ref_index]);
            par_ty[k] += (d_ty[k] - d_ty[ref_index]);
        }
    }

    const auto t2 = std::chrono::steady_clock::now();

    // 4. Assemble FrameTransform vector + star-free optical sharpness/SNR frame weights
    std::vector<FrameTransform> transforms(n_frames);
    std::vector<double> raw_w(n_frames, 1.0);
    double sum_raw_w = 0.0;

    for (int k = 0; k < n_frames; ++k) {
        FrameTransform ft{};
        ft.filename = filenames[k];
        ft.integrated = true;
        ft.is_reference = (k == ref_index);
        ft.valid_rows = valid_rows_vec[k];

        if (k == ref_index) {
            ft.m00 = 1.0; ft.m01 = 0.0;
            ft.m10 = 0.0; ft.m11 = 1.0;
            ft.tx = 0.0; ft.ty = 0.0;
            ft.dx = 0.0; ft.dy = 0.0;
            ft.scale = 1.0;
            ft.dtheta_deg = 0.0;
            ft.flux_scale = 1.0;
        } else {
            const double scale = std::hypot(par_a[k], par_b[k]);
            const double dtheta = std::atan2(par_b[k], par_a[k]) * RAD_TO_DEG;
            ft.m00 = par_a[k];
            ft.m01 = -par_b[k];
            ft.m10 = par_b[k];
            ft.m11 = par_a[k];
            ft.tx = par_tx[k];
            ft.ty = par_ty[k];
            ft.dx = par_tx[k];
            ft.dy = par_ty[k];
            ft.scale = scale;
            ft.dtheta_deg = dtheta;
            ft.flux_scale = est_flux[k];
        }
        ft.inlier_matches = 0;
        ft.residual_rms_px = std::hypot(post_sig_dx[k], post_sig_dy[k]);
        transforms[k] = ft;

        // Star-free SNR + optical sharpness weight
        const double f_i = ft.flux_scale;
        const double sig_i = std::max(1.0, sky_sigma[k]);
        raw_w[k] = (f_i * f_i * std::max(1e-6, grad_sharpness[k])) / (sig_i * sig_i);
        sum_raw_w += raw_w[k];
    }

    const double mean_raw = (n_frames > 0) ? (sum_raw_w / n_frames) : 1.0;
    double norm_sum = 0.0;
    for (int k = 0; k < n_frames; ++k) {
        transforms[k].weight = std::clamp(raw_w[k] / std::max(1e-30, mean_raw), 0.35, 1.85);
        norm_sum += transforms[k].weight;
    }
    if (norm_sum > 0.0) {
        const double sc = static_cast<double>(n_frames) / norm_sum;
        for (int k = 0; k < n_frames; ++k) transforms[k].weight *= sc;
    }

    if (stats_out) {
        EmRegStats st{};
        st.active = true;
        st.config = cfg;
        st.reference_filename = filenames[ref_index];
        st.coarse_time_s = std::chrono::duration<double>(t1 - t0).count();
        st.fine_time_s = std::chrono::duration<double>(t2 - t1).count();
        st.frames.reserve(n_frames);
        for (int k = 0; k < n_frames; ++k) {
            EmRegFrameStats fs{};
            fs.filename = filenames[k];
            fs.coarse_dx = coarse_dx_log[k];
            fs.coarse_dy = coarse_dy_log[k];
            fs.coarse_dtheta_deg = coarse_dtheta_log[k];
            fs.fine_dx = transforms[k].dx;
            fs.fine_dy = transforms[k].dy;
            fs.fine_dtheta_deg = transforms[k].dtheta_deg;
            fs.fine_scale = transforms[k].scale;
            fs.flux_scale = transforms[k].flux_scale;
            fs.sky_sigma_lum = sky_sigma[k];
            fs.post_sigma_dx_px = post_sig_dx[k];
            fs.post_sigma_dy_px = post_sig_dy[k];
            fs.coarse_peak_ncc = coarse_ncc[k];
            fs.coarse_post_entropy = coarse_entropy[k];
            fs.weight = transforms[k].weight;
            st.frames.push_back(fs);
        }
        *stats_out = std::move(st);
    }

    cache.clear_lum();
    return transforms;
}

} // namespace astro
