#include "calibration.hpp"
#include "demosaic.hpp"
#include "em_registration.hpp"
#include "flat_field.hpp"
#include "frame_cache.hpp"
#include "integrator.hpp"
#include "io_export.hpp"
#include "raw_loader.hpp"
#include "registration.hpp"
#include "star_detector.hpp"
#include "types.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* APP_VERSION = "1.0.1";

struct CliArgs {
    std::string lights_dir;
    std::string darks_dir;
    std::string ref_frame;
    std::string out_npy;
    std::string out_transforms;
    std::string out_fits;
    std::string out_tif;
    std::string out_preview_tif;
    std::string stack_mode = "winsorized";
    std::string em_log;
    std::string reg_mode = "stars";
    std::string em_reg_log;
    double em_max_shift = 512.0;
    double em_angle_search = 1.5;
    double sim_add_noise = 0.0;
    std::string flat_mode = "none";
    std::string flat_chroma = "coupled";
    std::string save_flat;
    std::string load_flat;
    std::string cache_dir = "auto";
    int flat_iters = 3;
    bool show_help = false;
    bool show_version = false;
};

void print_usage(std::ostream& os) {
    os << "astro_stacker " << APP_VERSION << " - C++20/OpenMP deep-sky astrophotography stacking engine\n\n"
       << "Usage:\n"
       << "  astro_stacker --lights <dir> [--darks <dir>] [OUTPUTS...] [OPTIONS...]\n\n"
       << "Inputs:\n"
       << "  --lights <dir>           Directory containing raw light .CR2 exposures (required)\n"
       << "  --darks <dir>            Directory containing raw dark .CR2 exposures (optional;\n"
       << "                           if omitted, optical-black pedestal subtraction only)\n\n"
       << "Outputs (specify at least one):\n"
       << "  --out-tif <file.tif>         32-bit IEEE-754 linear RGB TIFF\n"
       << "  --out-preview-tif <file.tif> 16-bit auto-stretched RGB preview TIFF\n"
       << "  --out-fits <file.fits>       32-bit IEEE-754 linear RGB FITS cube\n"
       << "  --out-npy <file.npy>         32-bit float RGB NumPy array (H, W, 3)\n"
       << "  --out-transforms <file.json> Per-frame registration transforms & weights\n\n"
       << "Registration, stacking & flat-field options:\n"
       << "  --ref-frame <filename>       Pin a specific light frame as reference grid\n"
       << "                               (default: automatically select sharpest frame)\n"
       << "  --reg-mode <mode>            Registration mode: stars (default), em-image\n"
       << "  --em-reg-log <file.json>     Write detailed EM registration stats JSON\n"
       << "  --em-max-shift <px>          Max EM coarse shift search radius (default: 512)\n"
       << "  --em-angle-search <deg>      Max EM coarse rotation search +/-deg (default: 1.5)\n"
       << "  --sim-add-noise <ADU>        Inject deterministic Gaussian noise (low-SNR benchmark)\n"
       << "  --stack-mode <mode>          Temporal stacking mode: winsorized (default), em\n"
       << "  --em-log <file.json>         Write detailed EM hyperparameters & stats JSON\n"
       << "  --flat-mode <mode>           Synthetic sensor-space flat-field mode:\n"
       << "                               none (default), motes-self, motes-iter,\n"
       << "                               full-self, full-iter\n"
       << "  --flat-chroma <mode>         Flat chromaticity: coupled (default), per-channel\n"
       << "  --flat-iters <N>             Iterations for iterative flat modes (default: 3)\n"
       << "  --save-flat <file.npy>       Save estimated synthetic flat field (.npy)\n"
       << "  --load-flat <file.npy>       Load and apply an existing flat field (.npy)\n"
       << "  --cache-dir <dir|auto|none>  Disk cache dir for low-RAM streaming (default: auto)\n\n"
       << "General:\n"
       << "  -h, --help                   Show this help message and exit\n"
       << "  -v, --version                Show version and exit\n\n"
       << "Example:\n"
       << "  astro_stacker --lights ./lights --darks ./darks \\\n"
       << "    --flat-mode full-iter --out-tif stack.tif --out-preview-tif preview.tif\n";
}

CliArgs parse_cli(int argc, char** argv) {
    CliArgs args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "-h" || key == "--help") {
            args.show_help = true;
            return args;
        }
        if (key == "-v" || key == "--version") {
            args.show_version = true;
            return args;
        }
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + key);
            }
            return argv[++i];
        };
        if (key == "--lights") args.lights_dir = next_val();
        else if (key == "--darks") args.darks_dir = next_val();
        else if (key == "--ref-frame") args.ref_frame = next_val();
        else if (key == "--out-npy") args.out_npy = next_val();
        else if (key == "--out-transforms") args.out_transforms = next_val();
        else if (key == "--out-fits") args.out_fits = next_val();
        else if (key == "--out-tif") args.out_tif = next_val();
        else if (key == "--out-preview-tif") args.out_preview_tif = next_val();
        else if (key == "--reg-mode") args.reg_mode = next_val();
        else if (key == "--em-reg-log") args.em_reg_log = next_val();
        else if (key == "--em-max-shift") args.em_max_shift = std::stod(next_val());
        else if (key == "--em-angle-search") args.em_angle_search = std::stod(next_val());
        else if (key == "--sim-add-noise") args.sim_add_noise = std::stod(next_val());
        else if (key == "--stack-mode") args.stack_mode = next_val();
        else if (key == "--em-log") args.em_log = next_val();
        else if (key == "--flat-mode") args.flat_mode = next_val();
        else if (key == "--flat-chroma") args.flat_chroma = next_val();
        else if (key == "--save-flat") args.save_flat = next_val();
        else if (key == "--load-flat") args.load_flat = next_val();
        else if (key == "--cache-dir") args.cache_dir = next_val();
        else if (key == "--flat-iters") args.flat_iters = std::stoi(next_val());
        else {
            throw std::runtime_error("Unknown CLI argument: " + key + " (use --help for usage)");
        }
    }
    const bool has_any_output =
        !args.out_npy.empty() || !args.out_transforms.empty() ||
        !args.out_fits.empty() || !args.out_tif.empty() || !args.out_preview_tif.empty();
    if (args.lights_dir.empty() || !has_any_output) {
        throw std::runtime_error(
            "Missing required arguments: --lights and at least one output "
            "(--out-tif, --out-preview-tif, --out-fits, --out-npy, or --out-transforms). "
            "Run with --help for full usage."
        );
    }
    return args;
}

double elapsed_sec(
    const std::chrono::steady_clock::time_point& t0,
    const std::chrono::steady_clock::time_point& t1
) {
    return std::chrono::duration<double>(t1 - t0).count();
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto t_total0 = std::chrono::steady_clock::now();
        const CliArgs args = parse_cli(argc, argv);
        if (args.show_help) {
            print_usage(std::cout);
            return 0;
        }
        if (args.show_version) {
            std::cout << "astro_stacker " << APP_VERSION << "\n";
            return 0;
        }

        // 1. Auto-detect sensor geometry from lights and load & build master dark (if provided)
        const auto t0 = std::chrono::steady_clock::now();
        if (!astro::configure_sensor_geometry_from_directory(args.lights_dir)) {
            throw std::runtime_error("No readable .CR2 light frames found in " + args.lights_dir);
        }

        std::vector<astro::RawFrameMeta> dark_metas;
        std::vector<float> master_dark;
        const auto t_dark0 = std::chrono::steady_clock::now();
        if (!args.darks_dir.empty()) {
            std::vector<astro::RawSensorFrame> clean_darks;
            astro::load_cr2_directory(args.darks_dir, clean_darks, dark_metas);
            if (clean_darks.empty()) {
                throw std::runtime_error("Zero clean dark frames found in " + args.darks_dir);
            }
            master_dark = astro::build_master_dark(clean_darks);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const auto t2 = t1;
        (void)t_dark0;

        // 2. Decide in-RAM vs disk-backed NVMe streaming cache for light frames
        const std::vector<std::string> light_paths = astro::list_strict_cr2_files(args.lights_dir);
        const int n_paths = static_cast<int>(light_paths.size());
        if (n_paths == 0) {
            throw std::runtime_error("Zero .CR2 light frames found in " + args.lights_dir);
        }

        std::string disk_cache_parent;
        if (args.cache_dir == "none") {
            disk_cache_parent.clear();
        } else if (args.cache_dir != "auto") {
            disk_cache_parent = args.cache_dir;
        } else {
            const uint64_t est_rgb_bytes = static_cast<uint64_t>(n_paths) * astro::ACTIVE_PIXELS * 12ULL;
            if (est_rgb_bytes > 2500000000ULL) {
                const std::string first_out =
                    !args.out_tif.empty() ? args.out_tif :
                    !args.out_preview_tif.empty() ? args.out_preview_tif :
                    !args.out_fits.empty() ? args.out_fits :
                    !args.out_npy.empty() ? args.out_npy : args.out_transforms;
                const std::filesystem::path p(first_out);
                disk_cache_parent = p.has_parent_path() ? p.parent_path().string() : ".";
            }
        }

        astro::FrameCache cache;
        cache.init(n_paths, disk_cache_parent);

        // Stream-load, validate, calibrate, demosaic, and star-detect each light frame
        // (keeps peak RAM bounded to ~stream_threads frames instead of N * 217 MB!)
        std::vector<astro::RawFrameMeta> light_metas(n_paths);
        std::vector<astro::FrameQuality> raw_qualities(n_paths);
        std::vector<uint8_t> is_clean_vec(n_paths, 0);

        const int stream_threads = cache.is_disk_backed()
            ? std::min(omp_get_max_threads(), 4)
            : omp_get_max_threads();

        #pragma omp parallel for schedule(dynamic, 1) num_threads(stream_threads)
        for (int i = 0; i < n_paths; ++i) {
            astro::RawSensorFrame raw_frame;
            const bool ok = astro::load_and_validate_cr2(light_paths[i], raw_frame);
            light_metas[i] = raw_frame.meta;
            if (!ok) continue;

            std::vector<float> cfa_cal;
            astro::calibrate_light_cfa(raw_frame, master_dark, cfa_cal);
            raw_frame.active_cfa.clear();
            raw_frame.active_cfa.shrink_to_fit();

            std::vector<float> rgb(astro::ACTIVE_PIXELS * 3);
            astro::demosaic_mhc_rggb(cfa_cal.data(), astro::ACTIVE_H, astro::ACTIVE_W, rgb.data());
            cfa_cal.clear();
            cfa_cal.shrink_to_fit();

            if (args.sim_add_noise > 0.0) {
                std::mt19937 rng(12345u + static_cast<uint32_t>(i) * 9973u);
                std::normal_distribution<float> dist(0.0f, static_cast<float>(args.sim_add_noise));
                for (float& v : rgb) v += dist(rng);
            }

            std::vector<float> lum;
            astro::compute_luminance_from_rgb(rgb.data(), astro::ACTIVE_H, astro::ACTIVE_W, lum);
            raw_qualities[i] = astro::analyze_frame_stars(
                lum,
                i,
                raw_frame.meta.filename,
                raw_frame.meta.valid_active_rows
            );
            lum.clear();
            lum.shrink_to_fit();

            cache.store_rgb(i, rgb);
            is_clean_vec[i] = 1;
        }
        master_dark.clear();
        master_dark.shrink_to_fit();

        std::vector<int> keep_indices;
        std::vector<astro::FrameQuality> qualities;
        keep_indices.reserve(n_paths);
        qualities.reserve(n_paths);
        for (int i = 0; i < n_paths; ++i) {
            if (is_clean_vec[i]) {
                raw_qualities[i].frame_index = static_cast<int>(keep_indices.size());
                keep_indices.push_back(i);
                qualities.push_back(std::move(raw_qualities[i]));
            }
        }
        const int n_lights = static_cast<int>(keep_indices.size());
        if (n_lights == 0) {
            throw std::runtime_error("Zero clean light frames found in " + args.lights_dir);
        }
        cache.compact(keep_indices);
        const auto t3 = std::chrono::steady_clock::now();

        // 3. Select coordinate-grid reference frame (explicit CLI origin if provided, otherwise autonomous sharpest)
        int ref_idx = -1;
        if (!args.ref_frame.empty()) {
            for (int i = 0; i < n_lights; ++i) {
                if (qualities[i].filename == args.ref_frame) {
                    ref_idx = i;
                    break;
                }
            }
            if (ref_idx < 0) {
                throw std::runtime_error("Requested --ref-frame not found among clean lights: " + args.ref_frame);
            }
        } else {
            ref_idx = astro::select_sharpest_reference_frame(qualities);
        }
        const astro::RegMode reg_mode_enum = astro::parse_reg_mode(args.reg_mode);
        astro::EmRegStats em_reg_stats{};
        std::vector<astro::FrameTransform> transforms;
        if (reg_mode_enum == astro::RegMode::EmImage) {
            std::vector<std::string> fnames(n_lights);
            std::vector<int> vrows(n_lights);
            for (int i = 0; i < n_lights; ++i) {
                fnames[i] = qualities[i].filename;
                vrows[i] = qualities[i].valid_rows;
            }
            astro::EmRegConfig reg_cfg{};
            reg_cfg.max_shift_px = args.em_max_shift;
            reg_cfg.angle_search_deg = args.em_angle_search;
            transforms = astro::register_all_frames_em_image(
                cache, fnames, vrows, ref_idx, reg_cfg, &em_reg_stats
            );
        } else {
            transforms = astro::register_all_frames(qualities, ref_idx);
        }
        const auto t4 = std::chrono::steady_clock::now();

        // 3b. Optional synthetic / empirical flat-field estimation (applied on-the-fly during integration)
        astro::FlatFieldStats flat_stats{};
        std::vector<float> flat_rgb;
        const astro::FlatMode flat_mode_enum = astro::parse_flat_mode(args.flat_mode);
        if (!args.load_flat.empty()) {
            flat_rgb = astro::read_npy_f32_rgb(args.load_flat);
            flat_stats = astro::summarize_flat_field(flat_rgb);
        } else if (flat_mode_enum != astro::FlatMode::None) {
            astro::FlatFieldConfig flat_cfg;
            flat_cfg.mode = flat_mode_enum;
            flat_cfg.chroma = astro::parse_flat_chroma_mode(args.flat_chroma);
            flat_cfg.iter_passes = std::max(1, args.flat_iters);
            flat_rgb = astro::estimate_synthetic_flat(
                cache, transforms, flat_cfg, flat_stats
            );
            if (!args.save_flat.empty()) {
                astro::write_npy_f32_rgb(args.save_flat, flat_rgb);
            }
        }
        const auto t4b = std::chrono::steady_clock::now();

        // 4. Integrate stack (strip-streamed with on-the-fly flat division)
        const astro::StackMode stack_mode_enum = astro::parse_stack_mode(args.stack_mode);
        astro::EmConfig em_cfg{};
        astro::EmStats em_stats{};
        const std::vector<float> stacked_rgb = astro::integrate_frames(
            cache, transforms, stack_mode_enum, em_cfg, &em_stats,
            flat_rgb.empty() ? nullptr : &flat_rgb
        );
        const auto t5 = std::chrono::steady_clock::now();

        // 5. Export outputs
        if (!args.out_npy.empty()) {
            astro::write_npy_f32_rgb(args.out_npy, stacked_rgb);
        }
        if (!args.out_transforms.empty()) {
            astro::write_transforms_json(args.out_transforms, qualities[ref_idx].filename, transforms);
        }
        if (!args.em_reg_log.empty() && em_reg_stats.active) {
            std::ofstream ofs(args.em_reg_log);
            if (!ofs) {
                throw std::runtime_error("Cannot open --em-reg-log for writing: " + args.em_reg_log);
            }
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"reg_mode\": \"" << args.reg_mode << "\",\n"
                << "  \"reference_filename\": \"" << em_reg_stats.reference_filename << "\",\n"
                << "  \"sim_add_noise\": " << args.sim_add_noise << ",\n"
                << "  \"coarse_time_s\": " << em_reg_stats.coarse_time_s << ",\n"
                << "  \"fine_time_s\": " << em_reg_stats.fine_time_s << ",\n"
                << "  \"frames\": [\n";
            for (size_t k = 0; k < em_reg_stats.frames.size(); ++k) {
                const auto& fs = em_reg_stats.frames[k];
                ofs << "    {\"filename\": \"" << fs.filename << "\", "
                    << "\"coarse_dx\": " << fs.coarse_dx << ", "
                    << "\"coarse_dy\": " << fs.coarse_dy << ", "
                    << "\"coarse_dtheta_deg\": " << fs.coarse_dtheta_deg << ", "
                    << "\"fine_dx\": " << fs.fine_dx << ", "
                    << "\"fine_dy\": " << fs.fine_dy << ", "
                    << "\"fine_dtheta_deg\": " << fs.fine_dtheta_deg << ", "
                    << "\"fine_scale\": " << fs.fine_scale << ", "
                    << "\"flux_scale\": " << fs.flux_scale << ", "
                    << "\"sky_sigma_lum\": " << fs.sky_sigma_lum << ", "
                    << "\"post_sigma_dx_px\": " << fs.post_sigma_dx_px << ", "
                    << "\"post_sigma_dy_px\": " << fs.post_sigma_dy_px << ", "
                    << "\"coarse_peak_ncc\": " << fs.coarse_peak_ncc << ", "
                    << "\"coarse_post_entropy\": " << fs.coarse_post_entropy << ", "
                    << "\"weight\": " << fs.weight << "}"
                    << (k + 1 < em_reg_stats.frames.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
        }
        if (!args.em_log.empty() && em_stats.active) {
            std::ofstream ofs(args.em_log);
            if (!ofs) {
                throw std::runtime_error("Cannot open --em-log for writing: " + args.em_log);
            }
            ofs << std::fixed << std::setprecision(6)
                << "{\n"
                << "  \"stack_mode\": \"" << args.stack_mode << "\",\n"
                << "  \"config\": {\n"
                << "    \"global_iters\": " << em_stats.config.global_iters << ",\n"
                << "    \"pixel_iters\": " << em_stats.config.pixel_iters << ",\n"
                << "    \"sample_stride\": " << em_stats.config.sample_stride << ",\n"
                << "    \"init_pi\": " << em_stats.config.init_pi << ",\n"
                << "    \"pi_min\": " << em_stats.config.pi_min << ",\n"
                << "    \"pi_max\": " << em_stats.config.pi_max << ",\n"
                << "    \"outlier_scale\": " << em_stats.config.outlier_scale << ",\n"
                << "    \"prior_strength\": " << em_stats.config.prior_strength << ",\n"
                << "    \"weight_min_rel\": " << em_stats.config.weight_min_rel << ",\n"
                << "    \"weight_max_rel\": " << em_stats.config.weight_max_rel << ",\n"
                << "    \"sig_alpha\": " << em_stats.config.sig_alpha << "\n"
                << "  },\n"
                << "  \"convergence\": {\n"
                << "    \"sampled_pixels\": " << em_stats.sampled_pixels << ",\n"
                << "    \"global_iters_run\": " << em_stats.global_iters_run << ",\n"
                << "    \"final_max_rel_sigma_change\": " << em_stats.final_max_rel_sigma_change << ",\n"
                << "    \"final_pi_rgb\": [" << em_stats.final_pi[0] << ", " << em_stats.final_pi[1] << ", " << em_stats.final_pi[2] << "],\n"
                << "    \"mean_inlier_resp_rgb\": [" << em_stats.mean_inlier_resp[0] << ", " << em_stats.mean_inlier_resp[1] << ", " << em_stats.mean_inlier_resp[2] << "],\n"
                << "    \"outlier_frac_lt_05_rgb\": [" << em_stats.outlier_frac_lt_05[0] << ", " << em_stats.outlier_frac_lt_05[1] << ", " << em_stats.outlier_frac_lt_05[2] << "],\n"
                << "    \"kish_n_eff\": " << em_stats.kish_n_eff << ",\n"
                << "    \"kish_n_eff_prior\": " << em_stats.kish_n_eff_prior << "\n"
                << "  },\n"
                << "  \"frames\": [\n";
            for (size_t k = 0; k < em_stats.frame_names.size(); ++k) {
                ofs << "    {\"filename\": \"" << em_stats.frame_names[k] << "\", "
                    << "\"sigma_r\": " << em_stats.frame_sigma_r[k] << ", "
                    << "\"sigma_g\": " << em_stats.frame_sigma_g[k] << ", "
                    << "\"sigma_b\": " << em_stats.frame_sigma_b[k] << ", "
                    << "\"eff_weight\": " << em_stats.frame_eff_weight[k] << ", "
                    << "\"mean_resp\": " << em_stats.frame_mean_resp[k] << "}"
                    << (k + 1 < em_stats.frame_names.size() ? "," : "") << "\n";
            }
            ofs << "  ]\n}\n";
        }
        if (!args.out_fits.empty()) {
            astro::write_fits_f32_rgb(args.out_fits, stacked_rgb);
        }
        if (!args.out_tif.empty()) {
            astro::write_tiff_f32_rgb(args.out_tif, stacked_rgb);
        }
        if (!args.out_preview_tif.empty()) {
            astro::write_tiff_u16_preview_rgb(args.out_preview_tif, stacked_rgb);
        }
        const auto t6 = std::chrono::steady_clock::now();

        std::cout << std::fixed << std::setprecision(4)
                  << "{\n"
                  << "  \"omp_max_threads\": " << omp_get_max_threads() << ",\n"
                  << "  \"active_w\": " << astro::ACTIVE_W << ",\n"
                  << "  \"active_h\": " << astro::ACTIVE_H << ",\n"
                  << "  \"darks_inspected\": " << dark_metas.size() << ",\n"
                  << "  \"darks_clean\": " << (dark_metas.size() - [&]() {
                         size_t bad = 0; for (const auto& m : dark_metas) if (!m.is_clean) ++bad; return bad;
                     }()) << ",\n"
                  << "  \"lights_inspected\": " << light_metas.size() << ",\n"
                  << "  \"lights_clean\": " << n_lights << ",\n"
                  << "  \"selected_reference\": \"" << qualities[ref_idx].filename << "\",\n"
                  << "  \"stack_mode\": \"" << args.stack_mode << "\",\n"
                  << "  \"ref_detected_stars\": " << qualities[ref_idx].star_count << ",\n"
                  << "  \"ref_moment_fwhm_px\": " << qualities[ref_idx].median_fwhm_px << ",\n"
                  << "  \"flat_field\": {\n"
                  << "    \"mode\": \"" << (args.load_flat.empty() ? args.flat_mode : "loaded") << "\",\n"
                  << "    \"chroma\": \"" << args.flat_chroma << "\",\n"
                  << "    \"v_min\": " << flat_stats.v_min << ",\n"
                  << "    \"v_max\": " << flat_stats.v_max << ",\n"
                  << "    \"v_median\": " << flat_stats.v_median << ",\n"
                  << "    \"vig_center_to_corner_drop_pct\": " << flat_stats.vig_center_to_corner_drop_pct << ",\n"
                  << "    \"mote_min_val\": " << flat_stats.mote_min_val << ",\n"
                  << "    \"mote_rms_pct\": " << flat_stats.mote_rms_pct << ",\n"
                  << "    \"vig_x0_px\": " << flat_stats.vig_x0_px << ",\n"
                  << "    \"vig_y0_px\": " << flat_stats.vig_y0_px << "\n"
                  << "  },\n"
                  << "  \"timing_s\": {\n"
                  << "    \"raw_unpack_validate\": " << elapsed_sec(t0, t1) << ",\n"
                  << "    \"master_dark\": " << elapsed_sec(t1, t2) << ",\n"
                  << "    \"calibrate_demosaic_detect\": " << elapsed_sec(t2, t3) << ",\n"
                  << "    \"registration\": " << elapsed_sec(t3, t4) << ",\n"
                  << "    \"flat_field\": " << elapsed_sec(t4, t4b) << ",\n"
                  << "    \"integration\": " << elapsed_sec(t4b, t5) << ",\n"
                  << "    \"export_io\": " << elapsed_sec(t5, t6) << ",\n"
                  << "    \"total_wall_s\": " << elapsed_sec(t_total0, t6) << "\n"
                  << "  }\n"
                  << "}\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "ERROR: " << ex.what() << "\n";
        return 1;
    }
}
