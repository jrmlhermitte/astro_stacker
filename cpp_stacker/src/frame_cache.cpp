#include "frame_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

namespace astro {

FrameCache::~FrameCache() {
    cleanup();
}

void FrameCache::init(int n_frames, const std::string& disk_cache_parent) {
    cleanup();
    n_frames_ = n_frames;
    if (disk_cache_parent.empty()) {
        disk_backed_ = false;
        ram_rgb_.assign(n_frames, {});
        ram_lum_.assign(n_frames, {});
    } else {
        disk_backed_ = true;
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string sub = "astro_cache_" + std::to_string(static_cast<long long>(::getpid()))
                              + "_" + std::to_string(static_cast<long long>(now_ns));
        fs::path dir = fs::path(disk_cache_parent) / sub;
        fs::create_directories(dir);
        temp_dir_ = dir.string();
    }
}

std::string FrameCache::rgb_path(int k) const {
    return (fs::path(temp_dir_) / ("rgb_" + std::to_string(k) + ".bin")).string();
}

std::string FrameCache::lum_path(int k) const {
    return (fs::path(temp_dir_) / ("lum_" + std::to_string(k) + ".bin")).string();
}

void FrameCache::store_rgb(int k, const std::vector<float>& rgb) {
    if (k < 0 || k >= n_frames_) {
        throw std::runtime_error("FrameCache::store_rgb index out of range");
    }
    if (!disk_backed_) {
        ram_rgb_[k] = rgb;
        return;
    }
    std::ofstream ofs(rgb_path(k), std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("FrameCache: failed to open for write: " + rgb_path(k));
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size() * sizeof(float)));
    if (!ofs) {
        throw std::runtime_error("FrameCache: failed while writing: " + rgb_path(k));
    }
}

void FrameCache::load_rgb(int k, std::vector<float>& out) const {
    if (k < 0 || k >= n_frames_) {
        throw std::runtime_error("FrameCache::load_rgb index out of range");
    }
    if (!disk_backed_) {
        out = ram_rgb_[k];
        return;
    }
    const size_t n_floats = ACTIVE_PIXELS * 3;
    out.resize(n_floats);
    std::ifstream ifs(rgb_path(k), std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("FrameCache: failed to open for read: " + rgb_path(k));
    }
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n_floats * sizeof(float)));
    if (!ifs) {
        throw std::runtime_error("FrameCache: failed while reading: " + rgb_path(k));
    }
}

void FrameCache::load_rgb_rows(int k, int r_start, int r_end, std::vector<float>& out) const {
    if (k < 0 || k >= n_frames_) {
        throw std::runtime_error("FrameCache::load_rgb_rows index out of range");
    }
    r_start = std::clamp(r_start, 0, ACTIVE_H);
    r_end = std::clamp(r_end, r_start, ACTIVE_H);
    const size_t row_floats = static_cast<size_t>(ACTIVE_W) * 3;
    const size_t n_floats = static_cast<size_t>(r_end - r_start) * row_floats;
    out.resize(n_floats);
    if (n_floats == 0) return;

    if (!disk_backed_) {
        const float* src = ram_rgb_[k].data() + static_cast<size_t>(r_start) * row_floats;
        std::memcpy(out.data(), src, n_floats * sizeof(float));
        return;
    }
    std::ifstream ifs(rgb_path(k), std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("FrameCache: failed to open for strip read: " + rgb_path(k));
    }
    const std::streamoff byte_off = static_cast<std::streamoff>(static_cast<size_t>(r_start) * row_floats * sizeof(float));
    ifs.seekg(byte_off, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n_floats * sizeof(float)));
    if (!ifs) {
        throw std::runtime_error("FrameCache: failed while reading strip from: " + rgb_path(k));
    }
}

const float* FrameCache::rgb_data_if_in_ram(int k) const {
    if (disk_backed_ || k < 0 || k >= n_frames_) return nullptr;
    return ram_rgb_[k].data();
}

void FrameCache::compact(const std::vector<int>& keep_indices) {
    const int new_n = static_cast<int>(keep_indices.size());
    if (new_n == n_frames_) return;
    if (!disk_backed_) {
        std::vector<std::vector<float>> next_rgb(new_n);
        for (int i = 0; i < new_n; ++i) {
            next_rgb[i] = std::move(ram_rgb_[keep_indices[i]]);
        }
        ram_rgb_ = std::move(next_rgb);
        ram_lum_.assign(new_n, {});
        n_frames_ = new_n;
        return;
    }
    std::vector<uint8_t> kept(n_frames_, 0);
    for (int idx : keep_indices) kept[idx] = 1;
    for (int i = 0; i < n_frames_; ++i) {
        if (!kept[i]) {
            std::error_code ec;
            fs::remove(rgb_path(i), ec);
        }
    }
    for (int new_i = 0; new_i < new_n; ++new_i) {
        const int old_i = keep_indices[new_i];
        if (old_i != new_i) {
            fs::rename(rgb_path(old_i), rgb_path(new_i));
        }
    }
    n_frames_ = new_n;
}

void FrameCache::store_lum(int k, const std::vector<float>& lum) {
    if (k < 0 || k >= n_frames_) {
        throw std::runtime_error("FrameCache::store_lum index out of range");
    }
    if (!disk_backed_) {
        ram_lum_[k] = lum;
        return;
    }
    std::ofstream ofs(lum_path(k), std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("FrameCache: failed to open lum for write: " + lum_path(k));
    }
    ofs.write(reinterpret_cast<const char*>(lum.data()), static_cast<std::streamsize>(lum.size() * sizeof(float)));
    if (!ofs) {
        throw std::runtime_error("FrameCache: failed while writing lum: " + lum_path(k));
    }
}

void FrameCache::load_lum(int k, std::vector<float>& out) const {
    if (k < 0 || k >= n_frames_) {
        throw std::runtime_error("FrameCache::load_lum index out of range");
    }
    if (!disk_backed_) {
        out = ram_lum_[k];
        return;
    }
    out.resize(ACTIVE_PIXELS);
    std::ifstream ifs(lum_path(k), std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("FrameCache: failed to open lum for read: " + lum_path(k));
    }
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(ACTIVE_PIXELS * sizeof(float)));
    if (!ifs) {
        throw std::runtime_error("FrameCache: failed while reading lum: " + lum_path(k));
    }
}

void FrameCache::clear_lum() {
    if (!disk_backed_) {
        ram_lum_.clear();
        ram_lum_.shrink_to_fit();
        return;
    }
    for (int k = 0; k < n_frames_; ++k) {
        std::error_code ec;
        fs::remove(lum_path(k), ec);
    }
}

void FrameCache::cleanup() {
    ram_rgb_.clear();
    ram_rgb_.shrink_to_fit();
    ram_lum_.clear();
    ram_lum_.shrink_to_fit();
    if (disk_backed_ && !temp_dir_.empty()) {
        std::error_code ec;
        fs::remove_all(temp_dir_, ec);
        temp_dir_.clear();
    }
    disk_backed_ = false;
    n_frames_ = 0;
}

} // namespace astro
