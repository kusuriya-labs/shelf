#include <shelf/runtime/cvec.h>
#include <shelf/core/gpu/scoped_device.h>
#include <hip/hip_runtime.h>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>

namespace shelf::cvec {

namespace {

constexpr uint64_t kMaxGgufStringLen = 1ull << 20;
constexpr uint64_t kMaxGgufKvCount = 1ull << 20;
constexpr uint64_t kMaxGgufTensorCount = 1ull << 16;
constexpr uint64_t kMaxGgufArrayCount = 1ull << 24;
constexpr uint64_t kMaxTableElements = 64ull << 20;
constexpr int kMaxGgufNestDepth = 8;

bool read_exact(std::ifstream& f, void* dst, size_t n) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
}

bool read_gguf_string(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_exact(f, &len, sizeof(len)) || len > kMaxGgufStringLen) return false;
    out.resize(static_cast<size_t>(len));
    return len == 0 || read_exact(f, out.data(), static_cast<size_t>(len));
}

bool skip_gguf_value(std::ifstream& f, uint32_t vtype, int depth) {
    if (depth > kMaxGgufNestDepth) return false;
    switch (vtype) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return static_cast<bool>(f);
        case 2: case 3: f.seekg(2, std::ios::cur); return static_cast<bool>(f);
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return static_cast<bool>(f);
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return static_cast<bool>(f);
        case 8: { std::string s; return read_gguf_string(f, s); }
        case 9: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!read_exact(f, &et, 4) || !read_exact(f, &cnt, 8) || cnt > kMaxGgufArrayCount) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_gguf_value(f, et, depth + 1)) return false;
            }
            return true;
        }
        default: return false;
    }
}

CvecHostTable load_from_env() noexcept {
    try {
        const char* path = std::getenv("SHELF_CVEC_GGUF");
        if (path == nullptr || path[0] == '\0') return {};

        float scale = 1.0f;
        if (const char* s_env = std::getenv("SHELF_CVEC_SCALE"); s_env && s_env[0]) {
            char* endp = nullptr;
            const float parsed = std::strtof(s_env, &endp);
            if (endp == s_env || *endp != '\0' || !std::isfinite(parsed)) {
                std::fprintf(stderr, "[cvec] ERROR: invalid SHELF_CVEC_SCALE=%s\n", s_env);
                return {};
            }
            scale = parsed;
        }
        uint32_t filter_first = 0u;
        uint32_t filter_last = UINT32_MAX;
        if (const char* l_env = std::getenv("SHELF_CVEC_LAYERS"); l_env && l_env[0]) {
            if (!parse_layer_range(l_env, filter_first, filter_last)) {
                std::fprintf(stderr, "[cvec] ERROR: invalid SHELF_CVEC_LAYERS=%s\n", l_env);
                return {};
            }
        }
        return load_from_file(path, filter_first, filter_last, scale, true);
    } catch (...) {
        std::fprintf(stderr, "[cvec] ERROR: exception while loading control vector\n");
        return {};
    }
}

}

bool parse_layer_range(const char* spec, uint32_t& first_out, uint32_t& last_out) noexcept {
    if (spec == nullptr) return false;
    const char* end = spec + std::strlen(spec);
    uint32_t first = 0;
    const auto left = std::from_chars(spec, end, first);
    if (left.ec != std::errc{}) return false;
    uint32_t last = first;
    if (left.ptr != end) {
        if (*left.ptr != ':' && *left.ptr != '-') return false;
        const auto right = std::from_chars(left.ptr + 1, end, last);
        if (right.ec != std::errc{} || right.ptr != end || last < first) return false;
    }
    first_out = first;
    last_out = last;
    return true;
}

CvecHostTable load_from_file(const char* path,
                             uint32_t filter_first,
                             uint32_t filter_last,
                             float scale,
                             bool log_status) {
    CvecHostTable tbl;
    if (path == nullptr || path[0] == '\0' || !std::isfinite(scale) || scale == 0.0f) return tbl;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (log_status) std::fprintf(stderr, "[cvec] ERROR: cannot open %s\n", path);
        return tbl;
    }
    char magic[4]{};
    uint32_t ver = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !read_exact(f, &ver, 4) || !read_exact(f, &n_tensors, 8) ||
        !read_exact(f, &n_kv, 8) || ver < 2u || ver > 3u ||
        n_tensors > kMaxGgufTensorCount || n_kv > kMaxGgufKvCount) {
        if (log_status) std::fprintf(stderr, "[cvec] ERROR: invalid GGUF header in %s\n", path);
        return tbl;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_string(f, key) || !read_exact(f, &vtype, 4)) return tbl;
        if (key == "general.alignment" && vtype == 4u) {
            uint32_t a = 32;
            if (!read_exact(f, &a, 4)) return tbl;
            if (a > 0u) alignment = a;
        } else {
            if (!skip_gguf_value(f, vtype, 0)) return tbl;
        }
    }

    struct TensorEntry {
        uint32_t layer = 0;
        uint32_t ttype = 0;
        uint64_t offset = 0;
    };
    std::vector<TensorEntry> entries;
    uint32_t max_layer = 0;
    uint32_t hidden = 0;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        std::string name;
        uint32_t ndims = 0;
        if (!read_gguf_string(f, name) || !read_exact(f, &ndims, 4) ||
            ndims == 0u || ndims > 4u) {
            return tbl;
        }
        uint64_t dims[4]{};
        for (uint32_t d = 0; d < ndims; ++d) {
            if (!read_exact(f, &dims[d], 8)) return tbl;
        }
        uint32_t ttype = 0;
        uint64_t off = 0;
        if (!read_exact(f, &ttype, 4) || !read_exact(f, &off, 8)) return tbl;
        constexpr std::string_view prefix = "direction.";
        if (!name.starts_with(prefix)) continue;
        uint32_t layer = 0;
        const char* end = name.data() + name.size();
        const auto parsed = std::from_chars(name.data() + prefix.size(), end, layer);
        if (parsed.ec != std::errc{} || parsed.ptr != end || layer > 4096u) {
            if (log_status) std::fprintf(stderr, "[cvec] ERROR: invalid layer at tensor %llu in %s\n",
                                         static_cast<unsigned long long>(i), path);
            return {};
        }
        if (ttype != 0u && ttype != 1u && ttype != 30u) {
            if (log_status) std::fprintf(stderr, "[cvec] ERROR: unsupported type %u for direction.%u\n",
                                         ttype, layer);
            return {};
        }
        if (ndims != 1u || dims[0] == 0u || dims[0] > (1ull << 20) ||
            (hidden != 0u && dims[0] != hidden)) {
            if (log_status) std::fprintf(stderr, "[cvec] ERROR: inconsistent shape for direction.%u in %s\n",
                                         layer, path);
            return {};
        }
        hidden = static_cast<uint32_t>(dims[0]);
        if (layer < filter_first || layer > filter_last) continue;
        entries.push_back({layer, ttype, off});
        if (layer > max_layer) max_layer = layer;
    }
    if (entries.empty()) {
        if (log_status) std::fprintf(stderr, "[cvec] WARNING: no selected direction.<L> tensors in %s\n", path);
        return {};
    }

    const std::streampos raw_pos = f.tellg();
    if (raw_pos < 0) return CvecHostTable{};
    const uint64_t pos = static_cast<uint64_t>(raw_pos);
    const uint64_t data_start = ((pos + alignment - 1ull) / alignment) * alignment;

    tbl.num_layers = max_layer + 1u;
    tbl.hidden = hidden;
    if (static_cast<uint64_t>(tbl.num_layers) * hidden > kMaxTableElements) {
        if (log_status) std::fprintf(stderr, "[cvec] ERROR: control vector table exceeds size limit in %s\n", path);
        return CvecHostTable{};
    }
    tbl.global_scale = scale;
    tbl.dirs.assign(static_cast<size_t>(tbl.num_layers) * hidden, 0.0f);
    tbl.scales.assign(tbl.num_layers, 0.0f);
    tbl.active.assign(tbl.num_layers, 0u);

    uint32_t loaded_count = 0;
    uint32_t min_l = UINT32_MAX;
    uint32_t max_l = 0;
    std::vector<float> buf(hidden);
    std::vector<uint16_t> packed;
    std::vector<uint8_t> seen(tbl.num_layers);
    for (const auto& e : entries) {
        if (seen[e.layer] && log_status) {
            std::fprintf(stderr, "[cvec] WARNING: duplicate direction.%u, using last valid vector\n", e.layer);
        }
        seen[e.layer] = 1u;
        const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
        if (e.offset > max_off || data_start > max_off - e.offset) return CvecHostTable{};
        f.seekg(static_cast<std::streamoff>(data_start + e.offset), std::ios::beg);
        if (e.ttype == 0u) {
            if (!read_exact(f, buf.data(), hidden * sizeof(float))) return {};
        } else {
            packed.resize(hidden);
            if (!read_exact(f, packed.data(), hidden * sizeof(uint16_t))) return {};
            for (uint32_t j = 0; j < hidden; ++j) {
                buf[j] = e.ttype == 1u
                    ? static_cast<float>(std::bit_cast<_Float16>(packed[j]))
                    : std::bit_cast<float>(static_cast<uint32_t>(packed[j]) << 16u);
            }
        }
        double norm2 = 0.0;
        for (uint32_t j = 0; j < hidden; ++j) {
            norm2 += static_cast<double>(buf[j]) * static_cast<double>(buf[j]);
        }
        const double norm = std::sqrt(norm2);
        const float eff_scale = static_cast<float>(norm) * scale;
        if (norm <= 1e-12 || !std::isfinite(eff_scale) || eff_scale == 0.0f) {
            if (log_status) std::fprintf(stderr, "[cvec] WARNING: skipping invalid direction.%u\n", e.layer);
            continue;
        }
        float* dst = tbl.dirs.data() + static_cast<size_t>(e.layer) * hidden;
        const float inv = static_cast<float>(1.0 / norm);
        for (uint32_t j = 0; j < hidden; ++j) dst[j] = buf[j] * inv;
        if (tbl.active[e.layer] == 0u) {
            ++loaded_count;
        }
        tbl.scales[e.layer] = eff_scale;
        tbl.active[e.layer] = 1u;
        if (e.layer < min_l) min_l = e.layer;
        if (e.layer > max_l) max_l = e.layer;
    }
    if (loaded_count == 0u) {
        if (log_status) std::fprintf(stderr, "[cvec] WARNING: 0 active layers after filter in %s\n", path);
        return CvecHostTable{};
    }
    tbl.loaded = true;
    tbl.first_layer = min_l;
    tbl.last_layer = max_l;
    if (log_status) {
        std::fprintf(stderr, "[cvec] loaded %s: active_layers=%u (%u..%u) hidden=%u scale=%.3f\n",
                     path, loaded_count, min_l, max_l, hidden, scale);
    }
    return tbl;
}

const CvecHostTable& host_table() noexcept {
    static const CvecHostTable kTable = load_from_env();
    return kTable;
}

bool covers_host(uint32_t layer, uint32_t expected_hidden) noexcept {
    return host_table().covers_for_hidden(layer, expected_hidden);
}

Status upload_device_table_from(const CvecHostTable& h,
                                CvecDeviceTable& out,
                                int target_device) noexcept {
    if (out.d_dirs != nullptr || out.d_scales != nullptr) {
        const Status destroy_st = destroy_device_table(out);
        if (!destroy_st.ok()) return destroy_st;
    }
    if (!h.loaded || h.num_layers == 0u || h.hidden == 0u) {
        return Status::make_ok();
    }
    int dev = target_device;
    if (dev < 0) {
        const hipError_t ge = hipGetDevice(&dev);
        if (ge != hipSuccess || dev < 0) {
            return Status::hip_error("cvec hipGetDevice", hipGetErrorString(ge), __FILE__, __LINE__);
        }
    }
    auto dev_scope = ::shelf::gpu::ScopedDevice::create(dev);
    if (!dev_scope.ok()) {
        return dev_scope.status();
    }
    out.device_id = dev;
    const size_t dir_bytes = h.dirs.size() * sizeof(float);
    const size_t scale_bytes = h.scales.size() * sizeof(float);
    hipError_t err = hipMalloc(&out.d_dirs, dir_bytes);
    if (err != hipSuccess) {
        (void)destroy_device_table(out);
        return Status::hip_error("cvec hipMalloc dirs", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = hipMalloc(&out.d_scales, scale_bytes);
    if (err != hipSuccess) {
        (void)destroy_device_table(out);
        return Status::hip_error("cvec hipMalloc scales", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = hipMemcpy(out.d_dirs, h.dirs.data(), dir_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        (void)destroy_device_table(out);
        return Status::hip_error("cvec hipMemcpy dirs", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = hipMemcpy(out.d_scales, h.scales.data(), scale_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        (void)destroy_device_table(out);
        return Status::hip_error("cvec hipMemcpy scales", hipGetErrorString(err), __FILE__, __LINE__);
    }
    try {
        out.host_scales = h.scales;
    } catch (...) {
        (void)destroy_device_table(out);
        return Status::invalid_state("cvec host_scales allocation failed", __FILE__, __LINE__);
    }
    out.num_layers = h.num_layers;
    out.hidden = h.hidden;
    return Status::make_ok();
}

Status upload_device_table(CvecDeviceTable& out, int target_device) noexcept {
    return upload_device_table_from(host_table(), out, target_device);
}

Status destroy_device_table(CvecDeviceTable& table) noexcept {
    return detail::release_table(table, ::shelf::gpu::ScopedDevice::create, [](float* ptr) {
        const hipError_t err = hipFree(ptr);
        return err == hipSuccess ? Status::make_ok()
                                 : Status::hip_error("cvec hipFree", hipGetErrorString(err), __FILE__, __LINE__);
    });
}

}
