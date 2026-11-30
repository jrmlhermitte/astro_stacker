#pragma once

#include "types.hpp"
#include <string>
#include <vector>

namespace astro {

// Unified frame store supporting either in-RAM storage (for small stacks) or
// disk-backed out-of-core streaming on NVMe/SSD (for large frame counts like 90+ 18MP frames).
// Automatically cleans up its temporary directory on destruction.
class FrameCache {
public:
    FrameCache() = default;
    ~FrameCache();

    FrameCache(const FrameCache&) = delete;
    FrameCache& operator=(const FrameCache&) = delete;

    // Initialize for n_frames. If disk_cache_parent is non-empty, creates a unique
    // temporary subdirectory inside disk_cache_parent and streams frames to/from disk.
    void init(int n_frames, const std::string& disk_cache_parent = "");

    bool is_disk_backed() const { return disk_backed_; }
    int num_frames() const { return n_frames_; }
    const std::string& cache_dir() const { return temp_dir_; }

    // Store/load full float32 RGB frame (ACTIVE_H * ACTIVE_W * 3 floats)
    void store_rgb(int k, const std::vector<float>& rgb);
    void load_rgb(int k, std::vector<float>& out) const;

    // Load contiguous horizontal row strip [r_start, r_end) of float32 RGB frame k
    // Output size is (r_end - r_start) * ACTIVE_W * 3 floats.
    void load_rgb_rows(int k, int r_start, int r_end, std::vector<float>& out) const;

    // Direct pointer access when in-memory (returns nullptr if disk-backed)
    const float* rgb_data_if_in_ram(int k) const;

    // Compact cache to only keep the sorted frame indices in keep_indices
    void compact(const std::vector<int>& keep_indices);

    // Store/load full float32 clean luminance proxy (ACTIVE_H * ACTIVE_W floats) for EM registration
    void store_lum(int k, const std::vector<float>& lum);
    void load_lum(int k, std::vector<float>& out) const;
    void clear_lum();

    // Explicit cleanup (also called by destructor)
    void cleanup();

private:
    std::string rgb_path(int k) const;
    std::string lum_path(int k) const;

    int n_frames_ = 0;
    bool disk_backed_ = false;
    std::string temp_dir_;
    std::vector<std::vector<float>> ram_rgb_;
    std::vector<std::vector<float>> ram_lum_;
};

} // namespace astro
