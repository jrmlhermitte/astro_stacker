#pragma once

#include "types.hpp"
#include <string>
#include <vector>

namespace astro {

enum class RegMode {
    Stars,
    EmImage
};

RegMode parse_reg_mode(const std::string& mode_str);

struct EmRegConfig {
    int coarse_bin = 4;              // 4x4 spatial binning for Phase A FFT Soft-EM
    int coarse_iters = 4;            // Global leave-one-out FFT Soft-EM iterations
    int fine_iters = 5;              // Full-resolution leave-one-out Gauss-Newton EM iterations
    int fine_stride = 2;             // Pixel stride in Phase B full-res refinement (2 -> ~3M pixels)
    double angle_search_deg = 0.6;   // Coarse rotation search range [-angle_search_deg, +angle_search_deg]
    double angle_step_deg = 0.1;     // Coarse rotation grid step in degrees
    double max_shift_px = 160.0;     // Maximum allowed translation search radius in sensor pixels
    double huber_k = 3.5;            // Huber threshold (in sigma) for Phase B outlier robustness
    bool use_soft_coarse_mstep = true; // Soft-EM posterior shift averaging in Phase A M-step
};

struct EmRegFrameStats {
    std::string filename;
    double coarse_dx = 0.0;
    double coarse_dy = 0.0;
    double coarse_dtheta_deg = 0.0;
    double fine_dx = 0.0;
    double fine_dy = 0.0;
    double fine_dtheta_deg = 0.0;
    double fine_scale = 1.0;
    double flux_scale = 1.0;
    double sky_sigma_lum = 0.0;
    double post_sigma_dx_px = 0.0;   // Laplace posterior alignment uncertainty in x (px)
    double post_sigma_dy_px = 0.0;   // Laplace posterior alignment uncertainty in y (px)
    double coarse_peak_ncc = 0.0;    // Coarse leave-one-out normalized cross-correlation
    double coarse_post_entropy = 0.0; // Posterior entropy (nats) over coarse shift neighborhood
    double weight = 1.0;
};

struct EmRegStats {
    bool active = false;
    EmRegConfig config{};
    std::string reference_filename;
    double coarse_time_s = 0.0;
    double fine_time_s = 0.0;
    std::vector<EmRegFrameStats> frames;
};

// Purely image-based (star-free) cryo-EM-style joint alignment + consensus registration:
//   Phase A: Coarse 4x-binned 2D-FFT leave-one-out Soft-EM over (dx, dy, dtheta).
//   Phase B: Full-resolution leave-one-out Huber-IRLS Gauss-Newton EM refinement over
//            4-DOF similarity (dx, dy, dtheta, scale) + image-space flux scaling & Laplace covariance.
std::vector<FrameTransform> register_all_frames_em_image(
    const std::vector<std::vector<float>>& rgb_frames,
    const std::vector<std::string>& filenames,
    const std::vector<int>& valid_rows_vec,
    int ref_index,
    const EmRegConfig& cfg = EmRegConfig{},
    EmRegStats* stats_out = nullptr
);

} // namespace astro
