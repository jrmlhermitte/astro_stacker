#pragma once

#include "frame_cache.hpp"
#include "types.hpp"
#include <string>
#include <vector>

namespace astro {

enum class StackMode {
    Winsorized,
    EM
};

StackMode parse_stack_mode(const std::string& mode_str);

struct EmConfig {
    int global_iters = 8;
    int pixel_iters = 5;
    int sample_stride = 4;
    double init_pi = 0.03;
    double pi_min = 1e-4;
    double pi_max = 0.25;
    double outlier_scale = 10.0;    // sigma_out = outlier_scale * sigma_in (broad outlier component)
    double prior_strength = 0.25;   // fractional prior weight toward ensemble median variance
    double weight_min_rel = 0.35;   // floor on relative frame weight to protect Kish N_eff
    double weight_max_rel = 1.85;   // ceiling on relative frame weight to protect Kish N_eff
    double psf_prior_gamma = 1.0;   // exponent on registration PSF/SNR prior weight in M-step
    double var_emp_beta = 0.25;     // mild per-channel empirical inverse-variance refinement without double-counting sigma^-2
    double sig_alpha = 0.22;        // signal-proportional seeing tolerance above sky
};

struct EmStats {
    bool active = false;
    EmConfig config{};
    int sampled_pixels = 0;
    int global_iters_run = 0;
    double final_max_rel_sigma_change = 0.0;
    double final_pi[3] = {0.0, 0.0, 0.0};
    double mean_inlier_resp[3] = {1.0, 1.0, 1.0};
    double outlier_frac_lt_05[3] = {0.0, 0.0, 0.0};
    double kish_n_eff = 0.0;
    double kish_n_eff_prior = 0.0;
    std::vector<std::string> frame_names;
    std::vector<double> frame_sigma_r;
    std::vector<double> frame_sigma_g;
    std::vector<double> frame_sigma_b;
    std::vector<double> frame_eff_weight;
    std::vector<double> frame_mean_resp;
};

// Integrate registered RGB frames onto the reference grid using partition-of-unity
// Lanczos-3 resampling, differential planar sky matching, and either per-pixel temporal
// Winsorized Sigma Clipping (default) or Expectation-Maximization (EM) mixture stacking.
std::vector<float> integrate_frames(
    const FrameCache& cache,
    std::vector<FrameTransform>& transforms,
    StackMode mode = StackMode::Winsorized,
    const EmConfig& em_cfg = EmConfig{},
    EmStats* em_stats_out = nullptr,
    const std::vector<float>* flat_rgb = nullptr
);

} // namespace astro
