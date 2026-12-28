#include <shelf/models/mistral5/state/residency.h>
#include <shelf/weights/quant_tensor_io.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <sys/mman.h>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <shelf/kernels/cpu/moe.h>
#include <thread>

#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/kernels/optimized/linear/mxfp8.h>
#include <shelf/models/mistral5/mcu_v2/runtime.h>
#include <shelf/models/mistral5/state/tp_team.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace shelf::mistral5 {
namespace {

constexpr std::size_t kAlign = 256u;

std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1u) / a * a;
}

std::size_t compute_arena_bytes_for_pages(
    const RankVramBreakdown& est,
    std::uint32_t full_pages,
    std::uint32_t total_local_pages,
    bool include_margin = true) noexcept {
    constexpr std::size_t mib = 1024u * 1024u;
    const __uint128_t fixed = static_cast<__uint128_t>(est.weight_bytes) + est.gdp_state_bytes +
        est.gdp_snapshot_ring_bytes + est.workspace_bytes + est.kv_sink_bytes;
    const __uint128_t paged = static_cast<__uint128_t>(est.kv_cache_bytes - est.kv_sink_bytes) +
        est.dsa_indexer_bytes;
    const auto raw = fixed + (paged * total_local_pages + full_pages - 1u) / full_pages;
    const auto aligned = include_margin ? (raw + raw / 64u + 193u * mib - 1u) / mib * mib : raw;
    return static_cast<std::size_t>(std::min<__uint128_t>(aligned, std::numeric_limits<std::size_t>::max()));
}

Result<void*> alloc_bytes(gpu::GpuArena& arena, std::size_t bytes) {
    const std::size_t n = std::max<std::size_t>(bytes, 16u);
    auto r = arena.allocate_aligned(n, kAlign);
    if (!r.ok()) return r.status();
    return r.value().data();
}

template <typename T>
Result<T*> alloc_typed(gpu::GpuArena& arena, std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return Status::invalid_argument("mistral5: allocation size overflow", __FILE__, __LINE__);
    }
    auto r = alloc_bytes(arena, count * sizeof(T));
    if (!r.ok()) return r.status();
    return static_cast<T*>(r.value());
}

Status upload_buffer(gpu::GpuArena& arena, hipStream_t stream, const void* src, std::size_t bytes, void*& dst_out) {
    auto p = alloc_bytes(arena, bytes);
    if (!p.ok()) return p.status();
    dst_out = p.value();
    if (bytes > 0u) {
        const hipError_t err = hipMemcpyAsync(dst_out, src, bytes, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: H2D upload failed", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status upload_matrix(gpu::GpuArena& arena, hipStream_t stream, const HostMatrix& src, DeviceMatrix& dst, std::uint64_t& total_bytes) {
    dst = DeviceMatrix{};
    dst.rows = src.rows;
    dst.cols = src.cols;
    dst.dtype = src.dtype;
    dst.format = src.format;
    if (src.format == MatrixStorageFormat::Exl3Int8) {
        dst.exl3_ka = src.exl3_ka;
        dst.exl3_half = src.exl3_half;
        dst.exl3_padded_rows = src.exl3_padded_rows;
        dst.exl3_padded_cols = src.exl3_padded_cols;
        const std::size_t t_bytes = src.exl3_trellis.size() * sizeof(std::uint16_t);
        const std::size_t suh_bytes = src.exl3_suh.size() * sizeof(std::uint16_t);
        const std::size_t svh_bytes = src.exl3_svh.size() * sizeof(std::uint16_t);
        const std::size_t rb_bytes = src.exl3_row_blocks.size() * sizeof(quantization::exl3::RateBlock);
        void* p_t = nullptr;
        void* p_suh = nullptr;
        void* p_svh = nullptr;
        Status st = upload_buffer(arena, stream, src.exl3_trellis.data(), t_bytes, p_t);
        if (!st.ok()) return st;
        st = upload_buffer(arena, stream, src.exl3_suh.data(), suh_bytes, p_suh);
        if (!st.ok()) return st;
        st = upload_buffer(arena, stream, src.exl3_svh.data(), svh_bytes, p_svh);
        if (!st.ok()) return st;
        dst.exl3_trellis = static_cast<std::uint16_t*>(p_t);
        dst.exl3_suh = static_cast<std::uint16_t*>(p_suh);
        dst.exl3_svh = static_cast<std::uint16_t*>(p_svh);
        dst.data = p_t;
        if (!src.exl3_row_blocks.empty()) {
            void* p_rb = nullptr;
            st = upload_buffer(arena, stream, src.exl3_row_blocks.data(), rb_bytes, p_rb);
            if (!st.ok()) return st;
            dst.exl3_row_blocks = static_cast<quantization::exl3::RateBlock*>(p_rb);
        }
        dst.bytes = t_bytes + suh_bytes + svh_bytes + rb_bytes;
        total_bytes += dst.bytes;
        return Status::make_ok();
    }
    if (src.format == MatrixStorageFormat::Int8W32) {
        const std::size_t c_bytes = src.int8_codes.size() * sizeof(std::int8_t);
        const std::size_t s_bytes = src.int8_scales.size() * sizeof(std::uint16_t);
        void* p_c = nullptr;
        void* p_s = nullptr;
        Status st = upload_buffer(arena, stream, src.int8_codes.data(), c_bytes, p_c);
        if (!st.ok()) return st;
        st = upload_buffer(arena, stream, src.int8_scales.data(), s_bytes, p_s);
        if (!st.ok()) return st;
        dst.int8_codes = static_cast<std::int8_t*>(p_c);
        dst.int8_scales = static_cast<fp16_t*>(p_s);
        dst.data = p_c;
        dst.bytes = c_bytes + s_bytes;
        total_bytes += dst.bytes;
        return Status::make_ok();
    }
    if (src.format == MatrixStorageFormat::Mxfp8G32) {
        dst.mxfp8_padded_rows = static_cast<std::uint32_t>(src.mxfp8.rows);
        dst.mxfp8_padded_cols = static_cast<std::uint32_t>(src.mxfp8.padded_k);
        dst.mxfp8_scale_stride_bytes = static_cast<std::uint32_t>(src.mxfp8.scale_row_stride_bytes);
        dst.mxfp8_row_ref_exact = src.mxfp8.row_ref_exact;
        const std::size_t c_bytes = src.mxfp8.codes.size();
        const std::size_t s_bytes = src.mxfp8.scales.size();
        void* p_c = nullptr;
        void* p_s = nullptr;
        Status st = upload_buffer(arena, stream, src.mxfp8.codes.data(), c_bytes, p_c);
        if (!st.ok()) return st;
        st = upload_buffer(arena, stream, src.mxfp8.scales.data(), s_bytes, p_s);
        if (!st.ok()) return st;
        dst.mxfp8_codes = static_cast<std::uint8_t*>(p_c);
        dst.mxfp8_scales = static_cast<std::uint8_t*>(p_s);
        dst.data = p_c;
        dst.bytes = c_bytes + s_bytes;
        if (dst.mxfp8_row_ref_exact && !src.mxfp8.row_ref.empty()) {
            void* p_r = nullptr;
            st = upload_buffer(arena, stream, src.mxfp8.row_ref.data(), src.mxfp8.row_ref.size(), p_r);
            if (!st.ok()) return st;
            dst.mxfp8_row_ref = static_cast<std::uint8_t*>(p_r);
            dst.bytes += src.mxfp8.row_ref.size();
        }
        total_bytes += dst.bytes;
        return Status::make_ok();
    }
    dst.bytes = src.bytes.size();
    total_bytes += dst.bytes;
    return upload_buffer(arena, stream, src.bytes.data(), src.bytes.size(), dst.data);
}

Status upload_vector(gpu::GpuArena& arena, hipStream_t stream, const HostVector& src, DeviceVector& dst, std::uint64_t& total_bytes) {
    dst.length = src.length;
    dst.dtype = src.dtype;
    dst.bytes = src.bytes.size();
    total_bytes += dst.bytes;
    return upload_buffer(arena, stream, src.bytes.data(), src.bytes.size(), dst.data);
}

Status upload_wide_conn(gpu::GpuArena& arena, hipStream_t stream, const WideResidualConnectionHost& src, WideResidualConnectionDevice& dst, std::uint64_t& total_bytes) {
    Status st = upload_vector(arena, stream, src.read_logit, dst.read_logit, total_bytes);
    if (!st.ok()) return st;
    st = upload_vector(arena, stream, src.write_logit, dst.write_logit, total_bytes);
    if (!st.ok()) return st;
    return upload_vector(arena, stream, src.retention_logit, dst.retention_logit, total_bytes);
}

Status upload_mxfp4_plane(gpu::GpuArena& arena, hipStream_t stream, const Mxfp4ExpertPlaneHost& src, Mxfp4DeviceExpertPlane& dst, std::uint64_t& total_bytes) {
    dst.num_experts = src.num_experts;
    dst.out_features = src.out_features;
    dst.weight_rows = static_cast<std::uint32_t>(src.native.rows);
    dst.padded_k = static_cast<std::uint32_t>(src.native.padded_k);
    dst.codes_batch_stride_bytes = quantization::mxfp4::mxfp4_native_codes_batch_stride_bytes(dst.weight_rows, dst.padded_k);
    dst.scales_batch_stride_bytes = quantization::mxfp4::mxfp4_native_scale_batch_stride_bytes(dst.weight_rows, dst.padded_k);
    dst.scale_row_stride_bytes = static_cast<std::uint32_t>(src.native.scale_row_stride_bytes);
    dst.row_ref_exact = src.native.row_ref_exact;

    void* p_codes = nullptr;
    void* p_scales = nullptr;
    Status st = upload_buffer(arena, stream, src.native.codes.data(), src.native.codes.size(), p_codes);
    if (!st.ok()) return st;
    st = upload_buffer(arena, stream, src.native.scales.data(), src.native.scales.size(), p_scales);
    if (!st.ok()) return st;
    dst.codes = static_cast<std::uint8_t*>(p_codes);
    dst.scales = static_cast<std::uint8_t*>(p_scales);
    total_bytes += src.native.codes.size() + src.native.scales.size();

    if (dst.row_ref_exact && !src.native.row_ref.empty()) {
        void* p_ref = nullptr;
        st = upload_buffer(arena, stream, src.native.row_ref.data(), src.native.row_ref.size(), p_ref);
        if (!st.ok()) return st;
        dst.row_ref = static_cast<std::uint8_t*>(p_ref);
        total_bytes += src.native.row_ref.size();
    } else {
        dst.row_ref = nullptr;
    }
    return Status::make_ok();
}

std::vector<std::vector<std::uint64_t>> load_moe_freq_profile(std::uint32_t expected_experts) {
    std::vector<std::vector<std::uint64_t>> out;
    const char* env_path = std::getenv("SHELF_MISTRAL5_MOE_PROFILE");
    if (env_path == nullptr || env_path[0] == '\0') {
        return out;
    }
    std::string s(env_path);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0" || s == "off" || s == "none" || s == "false" || s == "no") {
        std::fprintf(stderr, "mistral5: SHELF_MISTRAL5_MOE_PROFILE=%s (opt-out; using default 0..hot-1)\n", env_path);
        return out;
    }
    const char* path = env_path;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "mistral5: WARNING failed to open SHELF_MISTRAL5_MOE_PROFILE=%s, using default 0..hot-1\n", path);
        return out;
    }
    std::string line;
    std::size_t line_no = 0u;
    std::size_t malformed_lines = 0u;
    while (std::getline(ifs, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::vector<std::uint64_t> row;
        std::uint64_t v = 0u;
        while (iss >> v) row.push_back(v);
        if (row.size() == expected_experts + 1u) {
            row.erase(row.begin());
        }
        if (row.size() == expected_experts) {
            out.push_back(std::move(row));
        } else {
            ++malformed_lines;
            std::fprintf(stderr, "mistral5: WARNING malformed line %zu in SHELF_MISTRAL5_MOE_PROFILE=%s (got %zu cols, expected %u)\n",
                         line_no, path, row.size(), expected_experts);
        }
    }
    if (malformed_lines > 0u) {
        std::fprintf(stderr, "mistral5: WARNING rejecting SHELF_MISTRAL5_MOE_PROFILE=%s due to %zu malformed line(s); falling back to default 0..hot-1\n",
                     path, malformed_lines);
        return {};
    }
    std::fprintf(stderr, "mistral5: loaded SHELF_MISTRAL5_MOE_PROFILE=%s (%zu layers x %u experts)\n",
                 path, out.size(), expected_experts);
    return out;
}

std::vector<std::uint32_t> compute_nonuniform_hot_budget(
    const std::vector<std::vector<std::uint64_t>>& profile,
    std::uint32_t main_moe_layers,
    std::uint32_t total_moe_layers,
    std::uint32_t num_experts,
    std::uint32_t uniform_hot,
    std::uint32_t floor_hot) {
    std::vector<std::uint32_t> budget(total_moe_layers, uniform_hot);
    if (profile.size() < main_moe_layers || main_moe_layers == 0u || uniform_hot >= num_experts) {
        return budget;
    }
    const std::uint32_t eff_floor = std::min(floor_hot, uniform_hot);
    const std::uint64_t total_main_budget = static_cast<std::uint64_t>(main_moe_layers) * uniform_hot;
    const std::uint64_t base_used = static_cast<std::uint64_t>(main_moe_layers) * eff_floor;
    if (total_main_budget <= base_used) return budget;
    const std::uint64_t rem = total_main_budget - base_used;

    struct Cand {
        double gain;
        std::uint32_t layer;
        std::uint32_t rank;
    };
    std::vector<Cand> cands;
    cands.reserve(static_cast<std::size_t>(main_moe_layers) * (num_experts - eff_floor));
    for (std::uint32_t li = 0u; li < main_moe_layers; ++li) {
        budget[li] = eff_floor;
        std::vector<std::uint64_t> sv = profile[li];
        sv.resize(num_experts, 0u);
        std::sort(sv.begin(), sv.end(), std::greater<std::uint64_t>());
        std::uint64_t tot = 0u;
        for (std::uint64_t x : sv) tot += x;
        const double denom = tot > 0u ? static_cast<double>(tot) : 1.0;
        for (std::uint32_t rk = eff_floor; rk < num_experts; ++rk) {
            cands.push_back(Cand{static_cast<double>(sv[rk]) / denom, li, rk});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.gain != b.gain) return a.gain > b.gain;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.rank < b.rank;
    });
    for (std::uint64_t i = 0u; i < rem && i < cands.size(); ++i) {
        ++budget[cands[i].layer];
    }
    return budget;
}

void build_layer_slot_partition(
    std::uint32_t num_experts,
    std::uint32_t hot_experts,
    const std::vector<std::uint64_t>* freq_row,
    std::vector<std::uint32_t>& hot_order,
    std::vector<std::uint32_t>& cold_order,
    std::vector<std::int32_t>& slot_map) {
    std::vector<std::uint32_t> perm(num_experts);
    std::iota(perm.begin(), perm.end(), 0u);
    if (freq_row != nullptr && freq_row->size() == num_experts) {
        std::stable_sort(perm.begin(), perm.end(), [&](std::uint32_t a, std::uint32_t b) {
            return (*freq_row)[a] != (*freq_row)[b] ? ((*freq_row)[a] > (*freq_row)[b]) : (a < b);
        });
    }
    hot_order.assign(perm.begin(), perm.begin() + hot_experts);
    cold_order.assign(perm.begin() + hot_experts, perm.end());
    slot_map.assign(num_experts, 0);
    for (std::uint32_t h = 0u; h < hot_experts; ++h) {
        slot_map[hot_order[h]] = static_cast<std::int32_t>(h);
    }
    for (std::uint32_t c = 0u; c < cold_order.size(); ++c) {
        slot_map[cold_order[c]] = -static_cast<std::int32_t>(c) - 1;
    }
}

Status upload_exl3_plane_slice(
    gpu::GpuArena& arena, hipStream_t stream,
    const Exl3ExpertPlaneHost& src,
    const std::vector<std::uint32_t>& hot_order,
    Exl3DeviceExpertPlane& dst, std::uint64_t& total_bytes) {
    const std::uint32_t hot_experts = static_cast<std::uint32_t>(hot_order.size());
    dst = Exl3DeviceExpertPlane{};
    dst.num_experts = hot_experts;
    dst.out_features = src.out_features;
    dst.in_features = src.in_features;
    dst.padded_out = src.padded_out;
    dst.padded_in = src.padded_in;
    dst.ka = src.ka;
    dst.half = src.half;
    dst.trellis_batch_stride_bytes = src.trellis_batch_stride_bytes;
    dst.suh_batch_stride_bytes = src.suh_batch_stride_bytes;
    dst.svh_batch_stride_bytes = src.svh_batch_stride_bytes;
    if (hot_experts == 0u) return Status::make_ok();

    const std::size_t t_bytes = static_cast<std::size_t>(hot_experts) * src.trellis_batch_stride_bytes;
    const std::size_t suh_bytes = static_cast<std::size_t>(hot_experts) * src.suh_batch_stride_bytes;
    const std::size_t svh_bytes = static_cast<std::size_t>(hot_experts) * src.svh_batch_stride_bytes;
    std::vector<std::uint8_t> t_stage(t_bytes);
    std::vector<std::uint8_t> suh_stage(suh_bytes);
    std::vector<std::uint8_t> svh_stage(svh_bytes);
    const auto* src_t = reinterpret_cast<const std::uint8_t*>(src.trellis.data());
    const auto* src_suh = reinterpret_cast<const std::uint8_t*>(src.suh.data());
    const auto* src_svh = reinterpret_cast<const std::uint8_t*>(src.svh.data());
    for (std::uint32_t h = 0u; h < hot_experts; ++h) {
        const std::size_t e = hot_order[h];
        std::memcpy(t_stage.data() + static_cast<std::size_t>(h) * src.trellis_batch_stride_bytes,
                    src_t + e * src.trellis_batch_stride_bytes, src.trellis_batch_stride_bytes);
        std::memcpy(suh_stage.data() + static_cast<std::size_t>(h) * src.suh_batch_stride_bytes,
                    src_suh + e * src.suh_batch_stride_bytes, src.suh_batch_stride_bytes);
        std::memcpy(svh_stage.data() + static_cast<std::size_t>(h) * src.svh_batch_stride_bytes,
                    src_svh + e * src.svh_batch_stride_bytes, src.svh_batch_stride_bytes);
    }
    void* p_t = nullptr;
    void* p_suh = nullptr;
    void* p_svh = nullptr;
    Status st = upload_buffer(arena, stream, t_stage.data(), t_bytes, p_t);
    if (!st.ok()) return st;
    st = upload_buffer(arena, stream, suh_stage.data(), suh_bytes, p_suh);
    if (!st.ok()) return st;
    st = upload_buffer(arena, stream, svh_stage.data(), svh_bytes, p_svh);
    if (!st.ok()) return st;
    dst.trellis = static_cast<std::uint16_t*>(p_t);
    dst.suh = static_cast<std::uint16_t*>(p_suh);
    dst.svh = static_cast<std::uint16_t*>(p_svh);
    total_bytes += t_bytes + suh_bytes + svh_bytes;
    return Status::make_ok();
}

Status build_host_cold_exl3(
    const Exl3ExpertPlaneHost& w1_src,
    const Exl3ExpertPlaneHost& w2_src,
    std::uint32_t hot_experts,
    const std::vector<std::uint32_t>& cold_order,
    const std::vector<std::int32_t>& slot_map,
    std::uint32_t moe_layer_ordinal,
    RankResidency& rr,
    std::uint64_t& wbytes,
    float clamp_scale,
    RoutedExpertsDevicePayload& dst_payload) {
    dst_payload.moe_layer_ordinal = moe_layer_ordinal;
    void* p_sm = nullptr;
    Status sm_st = upload_buffer(*rr.arena, rr.stream, slot_map.data(), slot_map.size() * sizeof(std::int32_t), p_sm);
    if (!sm_st.ok()) return sm_st;
    dst_payload.slot_map_dev = static_cast<std::int32_t*>(p_sm);
    wbytes += slot_map.size() * sizeof(std::int32_t);
    if (cold_order.empty()) return Status::make_ok();
    const std::uint32_t cold = static_cast<std::uint32_t>(cold_order.size());
    const std::uint32_t r1 = 2u * w1_src.ka + (w1_src.half ? 1u : 0u);
    const std::uint32_t r2 = 2u * w2_src.ka + (w2_src.half ? 1u : 0u);
    auto cold_buf = std::make_unique<HostColdExl3Experts>();
    cold_buf->num_experts = cold;

    const std::size_t w1_t_u16 = w1_src.trellis_batch_stride_bytes / sizeof(std::uint16_t);
    const std::size_t w1_suh_u16 = w1_src.suh_batch_stride_bytes / sizeof(std::uint16_t);
    const std::size_t w1_svh_u16 = w1_src.svh_batch_stride_bytes / sizeof(std::uint16_t);
    const std::size_t w2_t_u16 = w2_src.trellis_batch_stride_bytes / sizeof(std::uint16_t);
    const std::size_t w2_suh_u16 = w2_src.suh_batch_stride_bytes / sizeof(std::uint16_t);
    const std::size_t w2_svh_u16 = w2_src.svh_batch_stride_bytes / sizeof(std::uint16_t);

    cold_buf->w1_trellis.resize(static_cast<std::size_t>(cold) * w1_t_u16);
    cold_buf->w1_suh.resize(static_cast<std::size_t>(cold) * w1_suh_u16);
    cold_buf->w1_svh.resize(static_cast<std::size_t>(cold) * w1_svh_u16);
    cold_buf->w2_trellis.resize(static_cast<std::size_t>(cold) * w2_t_u16);
    cold_buf->w2_suh.resize(static_cast<std::size_t>(cold) * w2_suh_u16);
    cold_buf->w2_svh.resize(static_cast<std::size_t>(cold) * w2_svh_u16);

    const std::uint64_t w1_kt = w1_src.padded_in / 16u;
    const std::uint64_t w1_nt = w1_src.padded_out / 16u;
    const std::uint64_t w2_kt = w2_src.padded_in / 16u;
    const std::uint64_t w2_nt = w2_src.padded_out / 16u;

    for (std::uint32_t c = 0u; c < cold; ++c) {
        const std::uint32_t e = cold_order[c];
        if (!quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                w1_src.trellis.data() + static_cast<std::size_t>(e) * w1_t_u16,
                w1_kt, w1_nt, r1,
                cold_buf->w1_trellis.data() + static_cast<std::size_t>(c) * w1_t_u16, 4u)) {
            return Status::invalid_argument("mistral5: w1 nmajor transpose failed", __FILE__, __LINE__);
        }
        std::memcpy(cold_buf->w1_suh.data() + static_cast<std::size_t>(c) * w1_suh_u16,
                    w1_src.suh.data() + static_cast<std::size_t>(e) * w1_suh_u16,
                    w1_src.suh_batch_stride_bytes);
        std::memcpy(cold_buf->w1_svh.data() + static_cast<std::size_t>(c) * w1_svh_u16,
                    w1_src.svh.data() + static_cast<std::size_t>(e) * w1_svh_u16,
                    w1_src.svh_batch_stride_bytes);

        if (!quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                w2_src.trellis.data() + static_cast<std::size_t>(e) * w2_t_u16,
                w2_kt, w2_nt, r2,
                cold_buf->w2_trellis.data() + static_cast<std::size_t>(c) * w2_t_u16, 4u)) {
            return Status::invalid_argument("mistral5: w2 nmajor transpose failed", __FILE__, __LINE__);
        }
        std::memcpy(cold_buf->w2_suh.data() + static_cast<std::size_t>(c) * w2_suh_u16,
                    w2_src.suh.data() + static_cast<std::size_t>(e) * w2_suh_u16,
                    w2_src.suh_batch_stride_bytes);
        std::memcpy(cold_buf->w2_svh.data() + static_cast<std::size_t>(c) * w2_svh_u16,
                    w2_src.svh.data() + static_cast<std::size_t>(e) * w2_svh_u16,
                    w2_src.svh_batch_stride_bytes);
    }

    auto align256 = [](std::size_t v) -> std::size_t { return (v + 255u) & ~std::size_t{255u}; };
    const std::size_t w1_t_bytes = static_cast<std::size_t>(cold) * w1_src.trellis_batch_stride_bytes;
    const std::size_t w1_suh_bytes = static_cast<std::size_t>(cold) * w1_src.suh_batch_stride_bytes;
    const std::size_t w1_svh_bytes = static_cast<std::size_t>(cold) * w1_src.svh_batch_stride_bytes;
    const std::size_t w2_t_bytes = static_cast<std::size_t>(cold) * w2_src.trellis_batch_stride_bytes;
    const std::size_t w2_suh_bytes = static_cast<std::size_t>(cold) * w2_src.suh_batch_stride_bytes;
    const std::size_t w2_svh_bytes = static_cast<std::size_t>(cold) * w2_src.svh_batch_stride_bytes;

    std::size_t off_w1_t = 0u;
    std::size_t off_w1_suh = align256(off_w1_t + w1_t_bytes);
    std::size_t off_w1_svh = align256(off_w1_suh + w1_suh_bytes);
    std::size_t off_w2_t = align256(off_w1_svh + w1_svh_bytes);
    std::size_t off_w2_suh = align256(off_w2_t + w2_t_bytes);
    std::size_t off_w2_svh = align256(off_w2_suh + w2_suh_bytes);
    std::size_t total_km = (off_w2_svh + w2_svh_bytes + 4095u) & ~std::size_t{4095u};

    void* km_host = mmap(nullptr, total_km, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (km_host == MAP_FAILED) {
        return Status::insufficient_memory("mistral5: mmap cold kmajor failed", __FILE__, __LINE__);
    }
    const char* hp_env = std::getenv("SHELF_MISTRAL5_COLD_HUGEPAGE");
    const bool use_cold_hp = (hp_env != nullptr && hp_env[0] == '1' && hp_env[1] == '\0');
    (void)madvise(km_host, total_km, use_cold_hp ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    if (use_cold_hp) {
        std::fprintf(stderr, "mistral5: cold kmajor MADV_HUGEPAGE active (%.1f MiB)\n",
                     static_cast<double>(total_km) / (1024.0 * 1024.0));
    }
    auto* hp = static_cast<std::uint8_t*>(km_host);
    for (std::uint32_t c = 0u; c < cold; ++c) {
        const std::size_t e = cold_order[c];
        std::memcpy(hp + off_w1_t + static_cast<std::size_t>(c) * w1_src.trellis_batch_stride_bytes,
                    w1_src.trellis.data() + e * w1_t_u16, w1_src.trellis_batch_stride_bytes);
        std::memcpy(hp + off_w1_suh + static_cast<std::size_t>(c) * w1_src.suh_batch_stride_bytes,
                    w1_src.suh.data() + e * w1_suh_u16, w1_src.suh_batch_stride_bytes);
        std::memcpy(hp + off_w1_svh + static_cast<std::size_t>(c) * w1_src.svh_batch_stride_bytes,
                    w1_src.svh.data() + e * w1_svh_u16, w1_src.svh_batch_stride_bytes);
        std::memcpy(hp + off_w2_t + static_cast<std::size_t>(c) * w2_src.trellis_batch_stride_bytes,
                    w2_src.trellis.data() + e * w2_t_u16, w2_src.trellis_batch_stride_bytes);
        std::memcpy(hp + off_w2_suh + static_cast<std::size_t>(c) * w2_src.suh_batch_stride_bytes,
                    w2_src.suh.data() + e * w2_suh_u16, w2_src.suh_batch_stride_bytes);
        std::memcpy(hp + off_w2_svh + static_cast<std::size_t>(c) * w2_src.svh_batch_stride_bytes,
                    w2_src.svh.data() + e * w2_svh_u16, w2_src.svh_batch_stride_bytes);
    }

    hipError_t reg_err = hipHostRegister(km_host, total_km, hipHostRegisterMapped);
    if (reg_err != hipSuccess) {
        munmap(km_host, total_km);
        return Status::hip_error("mistral5: hipHostRegister cold kmajor failed", hipGetErrorString(reg_err), __FILE__, __LINE__);
    }
    void* km_dev = nullptr;
    hipError_t ptr_err = hipHostGetDevicePointer(&km_dev, km_host, 0);
    if (ptr_err != hipSuccess) {
        (void)hipHostUnregister(km_host);
        munmap(km_host, total_km);
        return Status::hip_error("mistral5: hipHostGetDevicePointer cold kmajor failed", hipGetErrorString(ptr_err), __FILE__, __LINE__);
    }
    cold_buf->kmajor_host = km_host;
    cold_buf->kmajor_dev = km_dev;
    cold_buf->kmajor_bytes = total_km;
    cold_buf->kmajor_registered = true;

    auto* dp = static_cast<std::uint8_t*>(km_dev);
    auto init_cold_plane = [](const Exl3ExpertPlaneHost& src, std::uint32_t n_cold,
                              std::uint8_t* base, std::size_t o_t, std::size_t o_suh, std::size_t o_svh) {
        Exl3DeviceExpertPlane p{};
        p.num_experts = n_cold;
        p.out_features = src.out_features;
        p.in_features = src.in_features;
        p.padded_out = src.padded_out;
        p.padded_in = src.padded_in;
        p.ka = src.ka;
        p.half = src.half;
        p.trellis_batch_stride_bytes = src.trellis_batch_stride_bytes;
        p.suh_batch_stride_bytes = src.suh_batch_stride_bytes;
        p.svh_batch_stride_bytes = src.svh_batch_stride_bytes;
        p.trellis = reinterpret_cast<std::uint16_t*>(base + o_t);
        p.suh = reinterpret_cast<std::uint16_t*>(base + o_suh);
        p.svh = reinterpret_cast<std::uint16_t*>(base + o_svh);
        return p;
    };
    dst_payload.w1_exl3_cold_host = init_cold_plane(w1_src, cold, dp, off_w1_t, off_w1_suh, off_w1_svh);
    dst_payload.w2_exl3_cold_host = init_cold_plane(w2_src, cold, dp, off_w2_t, off_w2_suh, off_w2_svh);
    dst_payload.has_cold_host_gpu = true;
    dst_payload.cold_expert_offset = hot_experts;

    cpu_moe::Matrix mw1{cold_buf->w1_trellis.data(), cold_buf->w1_suh.data(), cold_buf->w1_svh.data(),
                        w1_src.padded_out, w1_src.padded_in, w1_src.ka, r1};
    cpu_moe::Matrix mw2{cold_buf->w2_trellis.data(), cold_buf->w2_suh.data(), cold_buf->w2_svh.data(),
                        w2_src.padded_out, w2_src.padded_in, w2_src.ka, r2};
    auto jres = rr.cpu_moe->job_two_matrix(mw1, mw2, cold, clamp_scale);
    if (!jres.ok()) return jres.status();
    dst_payload.has_cpu_offload = true;
    dst_payload.cpu_moe_job = jres.value();
    rr.host_cold_experts.push_back(std::move(cold_buf));
    return Status::make_ok();
}

Status upload_exl3_plane(gpu::GpuArena& arena, hipStream_t stream, const Exl3ExpertPlaneHost& src, Exl3DeviceExpertPlane& dst, std::uint64_t& total_bytes) {
    dst = Exl3DeviceExpertPlane{};
    dst.num_experts = src.num_experts;
    dst.out_features = src.out_features;
    dst.in_features = src.in_features;
    dst.padded_out = src.padded_out;
    dst.padded_in = src.padded_in;
    dst.ka = src.ka;
    dst.half = src.half;
    dst.trellis_batch_stride_bytes = src.trellis_batch_stride_bytes;
    dst.suh_batch_stride_bytes = src.suh_batch_stride_bytes;
    dst.svh_batch_stride_bytes = src.svh_batch_stride_bytes;

    const std::size_t t_bytes = src.trellis.size() * sizeof(std::uint16_t);
    const std::size_t suh_bytes = src.suh.size() * sizeof(std::uint16_t);
    const std::size_t svh_bytes = src.svh.size() * sizeof(std::uint16_t);
    void* p_t = nullptr;
    void* p_suh = nullptr;
    void* p_svh = nullptr;
    Status st = upload_buffer(arena, stream, src.trellis.data(), t_bytes, p_t);
    if (!st.ok()) return st;
    st = upload_buffer(arena, stream, src.suh.data(), suh_bytes, p_suh);
    if (!st.ok()) return st;
    st = upload_buffer(arena, stream, src.svh.data(), svh_bytes, p_svh);
    if (!st.ok()) return st;
    dst.trellis = static_cast<std::uint16_t*>(p_t);
    dst.suh = static_cast<std::uint16_t*>(p_suh);
    dst.svh = static_cast<std::uint16_t*>(p_svh);
    total_bytes += t_bytes + suh_bytes + svh_bytes;

    if (!src.expert_rates.empty()) {
        const std::size_t rb_bytes = src.expert_rates.size() * sizeof(quantization::exl3::RateBlock);
        void* p_rb = nullptr;
        st = upload_buffer(arena, stream, src.expert_rates.data(), rb_bytes, p_rb);
        if (!st.ok()) return st;
        dst.expert_rates = static_cast<quantization::exl3::RateBlock*>(p_rb);
        total_bytes += rb_bytes;
    }
    return Status::make_ok();
}

std::uint32_t round_up_u32(std::uint32_t v, std::uint32_t m) noexcept {
    return (v + m - 1u) / m * m;
}

Status allocate_state_pool(
    const Mistral5Config& cfg,
    const TpShardPlan& tp,
    const DcpPagePlan& dcp,
    gpu::GpuArena& arena,
    hipStream_t stream,
    std::uint32_t max_slots,
    std::uint32_t total_local_pages,
    const ResolvedKvCacheFormat& main_kv_fmt,
    const ResolvedKvCacheFormat& mtp_kv_fmt,
    bool mtp_active,
    RankStatePool& pool) {
    pool.dcp = dcp;
    pool.max_seq_len = dcp.global_max_seq_len;
    pool.local_max_seq_len = dcp.local_max_seq_len;
    pool.max_slots = std::max(1u, max_slots);
    pool.max_local_pages_per_slot = std::max(1u, (dcp.local_max_seq_len + dcp.page_size - 1u) / dcp.page_size);
    pool.total_local_pages = std::max(pool.max_local_pages_per_slot, total_local_pages);
    pool.seq_len = 0u;
    pool.mtp_seq_len = 0u;
    pool.kv_format = main_kv_fmt;
    pool.mtp_kv_format = mtp_active ? mtp_kv_fmt : ResolvedKvCacheFormat{};
    pool.fp8_kv_cache = (main_kv_fmt.dtype == kernel::KVCacheDType::FP8_E4M3);
    pool.fp8_indexer = cfg.dsa.enabled && cfg.dsa.fp8_indexer && ((cfg.dsa.head_dim % 32u) == 0u);
    const DsaConfig& mtp_dsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
    pool.mtp_fp8_kv_cache = mtp_active && (mtp_kv_fmt.dtype == kernel::KVCacheDType::FP8_E4M3);
    pool.mtp_fp8_indexer = mtp_active && mtp_dsa.enabled && mtp_dsa.fp8_indexer && ((mtp_dsa.head_dim % 32u) == 0u);
    pool.kv_row_bytes = kv_cache_row_bytes(main_kv_fmt, cfg.head_dim);
    pool.indexer_row_bytes = pool.fp8_indexer ? (cfg.dsa.head_dim + sizeof(float)) : (cfg.dsa.head_dim * sizeof(bf16_t));

    if (cfg.gdp.enabled && cfg.num_gdp_layers > 0u) {
        const std::size_t ssm_elems =
            static_cast<std::size_t>(tp.local_gdp_v_heads) * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
        const std::uint32_t hist = cfg.gdp.conv_kernel_size > 1u ? (cfg.gdp.conv_kernel_size - 1u) : 1u;
        const std::size_t q_conv_elems = static_cast<std::size_t>(tp.local_gdp_qk_heads) * cfg.gdp.qk_head_dim * hist;
        const std::size_t k_conv_elems = static_cast<std::size_t>(tp.local_gdp_qk_heads) * cfg.gdp.num_householder * cfg.gdp.qk_head_dim * hist;
        const std::size_t v_conv_elems = static_cast<std::size_t>(tp.local_gdp_v_heads) * cfg.gdp.num_householder * cfg.gdp.v_head_dim * hist;

        pool.gdp_ssm_slot_stride = align_up(ssm_elems, 16u);
        pool.gdp_q_conv_slot_stride = align_up(q_conv_elems, 16u);
        pool.gdp_k_conv_slot_stride = align_up(k_conv_elems, 16u);
        pool.gdp_v_conv_slot_stride = align_up(v_conv_elems, 16u);

        const std::size_t slots_n = pool.max_slots;
        pool.gdp_ssm_states.resize(cfg.num_gdp_layers, nullptr);
        pool.gdp_q_conv_states.resize(cfg.num_gdp_layers, nullptr);
        pool.gdp_k_conv_states.resize(cfg.num_gdp_layers, nullptr);
        pool.gdp_v_conv_states.resize(cfg.num_gdp_layers, nullptr);
        if (mtp_active) {
            pool.gdp_snapshot_slots = kGdpSnapshotSlots;
            pool.gdp_ssm_snapshots.resize(cfg.num_gdp_layers, nullptr);
            pool.gdp_q_conv_snapshots.resize(cfg.num_gdp_layers, nullptr);
            pool.gdp_k_conv_snapshots.resize(cfg.num_gdp_layers, nullptr);
            pool.gdp_v_conv_snapshots.resize(cfg.num_gdp_layers, nullptr);
        }
        for (std::uint32_t i = 0u; i < cfg.num_gdp_layers; ++i) {
            auto ssm = alloc_typed<float>(arena, slots_n * pool.gdp_ssm_slot_stride);
            if (!ssm.ok()) return ssm.status();
            auto qc = alloc_typed<bf16_t>(arena, slots_n * pool.gdp_q_conv_slot_stride);
            if (!qc.ok()) return qc.status();
            auto kc = alloc_typed<bf16_t>(arena, slots_n * pool.gdp_k_conv_slot_stride);
            if (!kc.ok()) return kc.status();
            auto vc = alloc_typed<bf16_t>(arena, slots_n * pool.gdp_v_conv_slot_stride);
            if (!vc.ok()) return vc.status();
            pool.gdp_ssm_states[i] = ssm.value();
            pool.gdp_q_conv_states[i] = qc.value();
            pool.gdp_k_conv_states[i] = kc.value();
            pool.gdp_v_conv_states[i] = vc.value();
            if (mtp_active) {
                auto ssm_snap = alloc_typed<float>(arena, slots_n * pool.gdp_ssm_slot_stride * kGdpSnapshotSlots);
                if (!ssm_snap.ok()) return ssm_snap.status();
                auto qc_snap = alloc_typed<bf16_t>(arena, slots_n * pool.gdp_q_conv_slot_stride * kGdpSnapshotSlots);
                if (!qc_snap.ok()) return qc_snap.status();
                auto kc_snap = alloc_typed<bf16_t>(arena, slots_n * pool.gdp_k_conv_slot_stride * kGdpSnapshotSlots);
                if (!kc_snap.ok()) return kc_snap.status();
                auto vc_snap = alloc_typed<bf16_t>(arena, slots_n * pool.gdp_v_conv_slot_stride * kGdpSnapshotSlots);
                if (!vc_snap.ok()) return vc_snap.status();
                pool.gdp_ssm_snapshots[i] = ssm_snap.value();
                pool.gdp_q_conv_snapshots[i] = qc_snap.value();
                pool.gdp_k_conv_snapshots[i] = kc_snap.value();
                pool.gdp_v_conv_snapshots[i] = vc_snap.value();
            }
        }
        auto upload_ptr_vec = [&](const auto& host_vec, auto*& dev_ptr) -> Status {
            using PtrT = typename std::decay_t<decltype(host_vec)>::value_type;
            auto r = alloc_typed<PtrT>(arena, host_vec.size());
            if (!r.ok()) return r.status();
            dev_ptr = r.value();
            const hipError_t err = hipMemcpyAsync(
                dev_ptr, host_vec.data(), host_vec.size() * sizeof(PtrT), hipMemcpyHostToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mistral5: upload gdp ptr table", hipGetErrorString(err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
        if (mtp_active) {
            Status st = upload_ptr_vec(pool.gdp_ssm_states, pool.gdp_ssm_states_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_ssm_snapshots, pool.gdp_ssm_snapshots_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_q_conv_states, pool.gdp_q_conv_states_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_q_conv_snapshots, pool.gdp_q_conv_snapshots_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_k_conv_states, pool.gdp_k_conv_states_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_k_conv_snapshots, pool.gdp_k_conv_snapshots_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_v_conv_states, pool.gdp_v_conv_states_dev);
            if (!st.ok()) return st;
            st = upload_ptr_vec(pool.gdp_v_conv_snapshots, pool.gdp_v_conv_snapshots_dev);
            if (!st.ok()) return st;
        }
    }

    const std::size_t local_slots = static_cast<std::size_t>(pool.total_local_pages) * dcp.page_size;
    if (cfg.num_attn_layers > 0u || (mtp_active && cfg.mtp.n_layers > 0u)) {
        auto pt = alloc_typed<std::int32_t>(
            arena, static_cast<std::size_t>(pool.max_slots) * pool.max_local_pages_per_slot);
        if (!pt.ok()) return pt.status();
        pool.page_table_dev = pt.value();
    }

    if (cfg.num_attn_layers > 0u) {
        const std::size_t kv_tokens = local_slots * tp.local_attn_kv_heads;
        if (pool.kv_format.dtype == kernel::KVCacheDType::ROTG4) {
            const std::size_t k_slot_b = kernel::rotg4_k_slot_bytes(pool.kv_format.rotg4);
            const std::size_t v_slot_b = kernel::rotg4_v_slot_bytes(pool.kv_format.rotg4);
            const std::uint32_t sink_toks = pool.kv_format.rotg4.sink_tokens;
            const std::size_t sink_elems =
                static_cast<std::size_t>(pool.max_slots) * sink_toks * tp.local_attn_kv_heads * 256u;
            pool.mqa_k_rotg4.resize(cfg.num_attn_layers, nullptr);
            pool.mqa_v_rotg4.resize(cfg.num_attn_layers, nullptr);
            if (sink_toks > 0u) {
                pool.mqa_k_sink.resize(cfg.num_attn_layers, nullptr);
                pool.mqa_v_sink.resize(cfg.num_attn_layers, nullptr);
            }
            for (std::uint32_t i = 0u; i < cfg.num_attn_layers; ++i) {
                auto k = alloc_typed<std::uint8_t>(arena, kv_tokens * k_slot_b);
                if (!k.ok()) return k.status();
                auto v = alloc_typed<std::uint8_t>(arena, kv_tokens * v_slot_b);
                if (!v.ok()) return v.status();
                pool.mqa_k_rotg4[i] = k.value();
                pool.mqa_v_rotg4[i] = v.value();
                if (sink_toks > 0u) {
                    auto ks = alloc_typed<std::uint16_t>(arena, sink_elems);
                    if (!ks.ok()) return ks.status();
                    auto vs = alloc_typed<std::uint16_t>(arena, sink_elems);
                    if (!vs.ok()) return vs.status();
                    pool.mqa_k_sink[i] = ks.value();
                    pool.mqa_v_sink[i] = vs.value();
                }
            }
        } else if (pool.fp8_kv_cache) {
            pool.mqa_kv_fp8.resize(cfg.num_attn_layers, nullptr);
            for (std::uint32_t i = 0u; i < cfg.num_attn_layers; ++i) {
                auto kv = alloc_typed<std::uint8_t>(arena, kv_tokens * kFp8KvRowBytes);
                if (!kv.ok()) return kv.status();
                pool.mqa_kv_fp8[i] = kv.value();
            }
        } else {
            pool.mqa_k_bf16.resize(cfg.num_attn_layers, nullptr);
            pool.mqa_v_bf16.resize(cfg.num_attn_layers, nullptr);
            for (std::uint32_t i = 0u; i < cfg.num_attn_layers; ++i) {
                auto k = alloc_typed<bf16_t>(arena, kv_tokens * cfg.head_dim);
                if (!k.ok()) return k.status();
                auto v = alloc_typed<bf16_t>(arena, kv_tokens * cfg.head_dim);
                if (!v.ok()) return v.status();
                pool.mqa_k_bf16[i] = k.value();
                pool.mqa_v_bf16[i] = v.value();
            }
        }
        if (cfg.dsa.enabled) {
            if (pool.fp8_indexer) {
                pool.dsa_k_fp8.resize(cfg.num_attn_layers, nullptr);
                pool.dsa_k_fp8_scales.resize(cfg.num_attn_layers, nullptr);
                for (std::uint32_t i = 0u; i < cfg.num_attn_layers; ++i) {
                    auto dk = alloc_typed<std::uint8_t>(arena, local_slots * cfg.dsa.head_dim);
                    if (!dk.ok()) return dk.status();
                    auto ds = alloc_typed<float>(arena, local_slots);
                    if (!ds.ok()) return ds.status();
                    pool.dsa_k_fp8[i] = dk.value();
                    pool.dsa_k_fp8_scales[i] = ds.value();
                }
            } else {
                pool.dsa_k_bf16.resize(cfg.num_attn_layers, nullptr);
                for (std::uint32_t i = 0u; i < cfg.num_attn_layers; ++i) {
                    auto dk = alloc_typed<bf16_t>(arena, local_slots * cfg.dsa.head_dim);
                    if (!dk.ok()) return dk.status();
                    pool.dsa_k_bf16[i] = dk.value();
                }
            }
        }
    }

    if (mtp_active && cfg.mtp.n_layers > 0u) {
        auto rbs = alloc_typed<std::uint32_t>(arena, kMistral5MaxConcurrentRequests);
        if (!rbs.ok()) return rbs.status();
        pool.rollback_slots_dev = rbs.value();
        auto rbi = alloc_typed<std::uint32_t>(arena, kMistral5MaxConcurrentRequests);
        if (!rbi.ok()) return rbi.status();
        pool.rollback_snap_idx_dev = rbi.value();
        auto kcd = alloc_typed<std::uint32_t>(arena, kMistral5MaxConcurrentRequests);
        if (!kcd.ok()) return kcd.status();
        pool.keep_counts_dev = kcd.value();
        auto mph = alloc_typed<bf16_t>(
            arena, static_cast<std::size_t>(pool.max_slots) * kGdpSnapshotSlots * cfg.dim);
        if (!mph.ok()) return mph.status();
        pool.slot_mtp_prev_hidden = mph.value();

        const std::size_t kv_tokens = local_slots * tp.local_attn_kv_heads;
        if (pool.mtp_kv_format.dtype == kernel::KVCacheDType::ROTG4) {
            const std::size_t k_slot_b = kernel::rotg4_k_slot_bytes(pool.mtp_kv_format.rotg4);
            const std::size_t v_slot_b = kernel::rotg4_v_slot_bytes(pool.mtp_kv_format.rotg4);
            const std::uint32_t sink_toks = pool.mtp_kv_format.rotg4.sink_tokens;
            const std::size_t sink_elems =
                static_cast<std::size_t>(pool.max_slots) * sink_toks * tp.local_attn_kv_heads * 256u;
            pool.mtp_mqa_k_rotg4.resize(cfg.mtp.n_layers, nullptr);
            pool.mtp_mqa_v_rotg4.resize(cfg.mtp.n_layers, nullptr);
            if (sink_toks > 0u) {
                pool.mtp_mqa_k_sink.resize(cfg.mtp.n_layers, nullptr);
                pool.mtp_mqa_v_sink.resize(cfg.mtp.n_layers, nullptr);
            }
            for (std::uint32_t i = 0u; i < cfg.mtp.n_layers; ++i) {
                auto k = alloc_typed<std::uint8_t>(arena, kv_tokens * k_slot_b);
                if (!k.ok()) return k.status();
                auto v = alloc_typed<std::uint8_t>(arena, kv_tokens * v_slot_b);
                if (!v.ok()) return v.status();
                pool.mtp_mqa_k_rotg4[i] = k.value();
                pool.mtp_mqa_v_rotg4[i] = v.value();
                if (sink_toks > 0u) {
                    auto ks = alloc_typed<std::uint16_t>(arena, sink_elems);
                    if (!ks.ok()) return ks.status();
                    auto vs = alloc_typed<std::uint16_t>(arena, sink_elems);
                    if (!vs.ok()) return vs.status();
                    pool.mtp_mqa_k_sink[i] = ks.value();
                    pool.mtp_mqa_v_sink[i] = vs.value();
                }
            }
        } else if (pool.mtp_fp8_kv_cache) {
            pool.mtp_mqa_kv_fp8.resize(cfg.mtp.n_layers, nullptr);
            for (std::uint32_t i = 0u; i < cfg.mtp.n_layers; ++i) {
                auto kv = alloc_typed<std::uint8_t>(arena, kv_tokens * kFp8KvRowBytes);
                if (!kv.ok()) return kv.status();
                pool.mtp_mqa_kv_fp8[i] = kv.value();
            }
        } else {
            pool.mtp_mqa_k_bf16.resize(cfg.mtp.n_layers, nullptr);
            pool.mtp_mqa_v_bf16.resize(cfg.mtp.n_layers, nullptr);
            for (std::uint32_t i = 0u; i < cfg.mtp.n_layers; ++i) {
                auto k = alloc_typed<bf16_t>(arena, kv_tokens * cfg.head_dim);
                if (!k.ok()) return k.status();
                auto v = alloc_typed<bf16_t>(arena, kv_tokens * cfg.head_dim);
                if (!v.ok()) return v.status();
                pool.mtp_mqa_k_bf16[i] = k.value();
                pool.mtp_mqa_v_bf16[i] = v.value();
            }
        }
        if (mtp_dsa.enabled) {
            if (pool.mtp_fp8_indexer) {
                pool.mtp_dsa_k_fp8.resize(cfg.mtp.n_layers, nullptr);
                pool.mtp_dsa_k_fp8_scales.resize(cfg.mtp.n_layers, nullptr);
                for (std::uint32_t i = 0u; i < cfg.mtp.n_layers; ++i) {
                    auto dk = alloc_typed<std::uint8_t>(arena, local_slots * mtp_dsa.head_dim);
                    if (!dk.ok()) return dk.status();
                    auto ds = alloc_typed<float>(arena, local_slots);
                    if (!ds.ok()) return ds.status();
                    pool.mtp_dsa_k_fp8[i] = dk.value();
                    pool.mtp_dsa_k_fp8_scales[i] = ds.value();
                }
            } else {
                pool.mtp_dsa_k_bf16.resize(cfg.mtp.n_layers, nullptr);
                for (std::uint32_t i = 0u; i < cfg.mtp.n_layers; ++i) {
                    auto dk = alloc_typed<bf16_t>(arena, local_slots * mtp_dsa.head_dim);
                    if (!dk.ok()) return dk.status();
                    pool.mtp_dsa_k_bf16[i] = dk.value();
                }
            }
        }
    }
    return Status::make_ok();
}

std::uint32_t compute_dsa_score_rows_impl(std::uint32_t max_batch_rows, std::uint32_t score_stride) noexcept {
    if (score_stride == 0u) return max_batch_rows;
    constexpr std::size_t kMaxScoreFloats = 16u * 1024u * 1024u;
    if (score_stride > kMaxScoreFloats) return 0u;
    if (static_cast<std::size_t>(max_batch_rows) * score_stride <= kMaxScoreFloats) {
        return max_batch_rows;
    }
    const std::uint32_t raw_cap = static_cast<std::uint32_t>(kMaxScoreFloats / score_stride);
    const std::uint32_t aligned_cap = raw_cap >= 64u ? (raw_cap & ~63u)
        : (raw_cap >= 32u ? (raw_cap & ~31u) : (raw_cap >= 16u ? (raw_cap & ~15u) : raw_cap));
    return std::min(max_batch_rows, std::max(1u, aligned_cap));
}

std::uint32_t compute_logits_max_rows(std::uint32_t max_batch_rows, std::uint32_t local_vocab_size,
                                      std::uint32_t mtp_slots) noexcept {
    if (local_vocab_size < 32768u) return max_batch_rows;
    return std::min(max_batch_rows, std::max(kMaxLogitsChunkRows, std::min(kMistral5MaxBatchRows, 3u * mtp_slots)));
}

std::size_t compute_gdp_wy_workspace_floats(
    const Mistral5Config& cfg,
    const TpShardPlan& tp,
    std::uint32_t max_batch_rows) noexcept {
    if (!cfg.gdp.enabled || tp.local_gdp_v_heads == 0u) return 0u;
    const std::size_t num_chunks = (max_batch_rows + kGdpWyChunkTokens - 1u) / kGdpWyChunkTokens;
    const std::size_t L = static_cast<std::size_t>(kGdpWyChunkTokens) * cfg.gdp.num_householder;
    const std::size_t dk = cfg.gdp.qk_head_dim;
    const std::size_t dv = cfg.gdp.v_head_dim;
    // Per (chunk, head): W[L, dk] + K_dec[L, dk] + U[L, dv] + Q_dec[C, dk] + M[C, L] + chunk_decay[1]
    const std::size_t per_chunk_head =
        L * dk + L * dk + L * dv + static_cast<std::size_t>(kGdpWyChunkTokens) * dk +
        static_cast<std::size_t>(kGdpWyChunkTokens) * L + 16u;
    return num_chunks * tp.local_gdp_v_heads * per_chunk_head;
}

Status allocate_workspace(
    const Mistral5Config& cfg,
    const TpShardPlan& tp,
    const DcpPagePlan& dcp,
    gpu::GpuArena& arena,
    std::uint32_t max_batch_rows,
    bool mxfp8_enabled,
    bool mtp_active,
    std::uint32_t max_slots,
    RankWorkspace& ws) {
    ws.max_batch_rows = max_batch_rows;
    const std::size_t M = max_batch_rows;
    const std::size_t D = cfg.dim;
    const std::size_t S = cfg.num_streams();
    const std::uint32_t score_stride = dcp.enabled ? dcp.local_max_seq_len : dcp.global_max_seq_len;
    ws.dsa_score_stride = score_stride;
    ws.dsa_score_rows = compute_dsa_score_rows(max_batch_rows, score_stride);
    ws.logits_max_rows = compute_logits_max_rows(max_batch_rows, tp.local_vocab_size, mtp_active ? max_slots : 0u);

    auto alloc_f = [&](std::size_t n, float*& out) -> Status {
        auto r = alloc_typed<float>(arena, n);
        if (!r.ok()) return r.status();
        out = r.value();
        return Status::make_ok();
    };
    auto alloc_b = [&](std::size_t n, bf16_t*& out) -> Status {
        auto r = alloc_typed<bf16_t>(arena, n);
        if (!r.ok()) return r.status();
        out = r.value();
        return Status::make_ok();
    };
    auto alloc_i = [&](std::size_t n, std::int32_t*& out) -> Status {
        auto r = alloc_typed<std::int32_t>(arena, n);
        if (!r.ok()) return r.status();
        out = r.value();
        return Status::make_ok();
    };
    auto alloc_u = [&](std::size_t n, std::uint32_t*& out) -> Status {
        auto r = alloc_typed<std::uint32_t>(arena, n);
        if (!r.ok()) return r.status();
        out = r.value();
        return Status::make_ok();
    };

    Status st = alloc_f(M * S * D, ws.residual_streams);
    if (!st.ok()) return st;
    st = alloc_b(M * D, ws.mixer_in); if (!st.ok()) return st;
    st = alloc_b(M * D, ws.mixer_out); if (!st.ok()) return st;
    st = alloc_b(M * D, ws.ffn_in); if (!st.ok()) return st;
    st = alloc_b(M * D, ws.ffn_out); if (!st.ok()) return st;
    st = alloc_b(M * D, ws.shortcut_in); if (!st.ok()) return st;

    if (cfg.gdp.enabled) {
        const std::size_t qd = static_cast<std::size_t>(tp.local_gdp_qk_heads) * cfg.gdp.qk_head_dim;
        const std::size_t kd = qd * cfg.gdp.num_householder;
        const std::size_t od = static_cast<std::size_t>(tp.local_gdp_v_heads) * cfg.gdp.v_head_dim;
        const std::size_t vd = od * cfg.gdp.num_householder;
        const std::size_t vh = tp.local_gdp_v_heads;
        st = alloc_b(M * qd, ws.gdp_q); if (!st.ok()) return st;
        st = alloc_b(M * kd, ws.gdp_k); if (!st.ok()) return st;
        st = alloc_b(M * vd, ws.gdp_v); if (!st.ok()) return st;
        st = alloc_b(M * qd, ws.gdp_q_conv); if (!st.ok()) return st;
        st = alloc_b(M * kd, ws.gdp_k_conv); if (!st.ok()) return st;
        st = alloc_b(M * vd, ws.gdp_v_conv); if (!st.ok()) return st;
        st = alloc_b(M * od, ws.gdp_gate); if (!st.ok()) return st;
        st = alloc_b(M * vh, ws.gdp_decay_logits); if (!st.ok()) return st;
        st = alloc_b(M * vh * cfg.gdp.num_householder, ws.gdp_beta_logits); if (!st.ok()) return st;
        st = alloc_f(M * vh, ws.gdp_log_decay); if (!st.ok()) return st;
        st = alloc_f(M * vh * cfg.gdp.num_householder, ws.gdp_beta); if (!st.ok()) return st;
        st = alloc_b(M * od, ws.gdp_rec_out); if (!st.ok()) return st;
        st = alloc_b(M * od, ws.gdp_norm_out); if (!st.ok()) return st;
        ws.gdp_wy_workspace_floats = compute_gdp_wy_workspace_floats(cfg, tp, max_batch_rows);
        if (ws.gdp_wy_workspace_floats > 0u) {
            st = alloc_f(ws.gdp_wy_workspace_floats, ws.gdp_wy_workspace); if (!st.ok()) return st;
        }
    }

    if (cfg.num_attn_layers > 0u || mtp_active) {
        const std::size_t qd = static_cast<std::size_t>(tp.local_attn_heads) * cfg.head_dim;
        const std::size_t kvd = static_cast<std::size_t>(tp.local_attn_kv_heads) * cfg.head_dim;
        st = alloc_b(M * qd, ws.attn_q); if (!st.ok()) return st;
        st = alloc_b(M * kvd, ws.attn_k); if (!st.ok()) return st;
        st = alloc_b(M * kvd, ws.attn_v); if (!st.ok()) return st;
        st = alloc_b(M * qd, ws.attn_out); if (!st.ok()) return st;
        const DsaConfig& eff_dsa = cfg.dsa.enabled ? cfg.dsa : cfg.mtp.dsa;
        const std::uint32_t dsa_n_heads = std::max(cfg.dsa.n_heads, cfg.mtp.dsa.n_heads);
        const std::uint32_t dsa_head_dim = std::max(cfg.dsa.head_dim, cfg.mtp.dsa.head_dim);
        const std::uint32_t dsa_topk_cfg = std::max(cfg.dsa.topk, cfg.mtp.dsa.topk);
        const std::size_t topk = std::min<std::size_t>(dsa_topk_cfg, dcp.global_max_seq_len);
        if (eff_dsa.enabled) {
            if (ws.dsa_score_rows == 0u) {
                return Status::invalid_argument("mistral5: DSA score stride exceeds the 64 MiB slice limit", __FILE__, __LINE__);
            }
            st = alloc_b(M * D, ws.dsa_q_normed); if (!st.ok()) return st;
            st = alloc_b(M * dsa_n_heads * dsa_head_dim, ws.dsa_q); if (!st.ok()) return st;
            st = alloc_b(M * dsa_head_dim, ws.dsa_k); if (!st.ok()) return st;
            st = alloc_b(M * dsa_head_dim, ws.dsa_k_normed); if (!st.ok()) return st;
            st = alloc_b(M * dsa_n_heads, ws.dsa_weights); if (!st.ok()) return st;
            {
                auto qfp8 = alloc_typed<std::uint8_t>(arena, M * dsa_n_heads * dsa_head_dim);
                if (!qfp8.ok()) return qfp8.status();
                ws.dsa_q_fp8 = qfp8.value();
            }
            st = alloc_f(M * dsa_n_heads, ws.dsa_q_wscale); if (!st.ok()) return st;
            st = alloc_f(static_cast<std::size_t>(ws.dsa_score_rows) * ws.dsa_score_stride, ws.dsa_scores); if (!st.ok()) return st;
            st = alloc_i(M * topk, ws.dsa_topk_indices); if (!st.ok()) return st;
            st = alloc_u(M, ws.dsa_topk_counts); if (!st.ok()) return st;
            {
                const std::uint32_t multi_rows = std::min<std::uint32_t>(
                    max_batch_rows, kDsaTopkMultiCtaMaxRows);
                const std::uint32_t cand_cap = std::min<std::uint32_t>(
                    std::max<std::uint32_t>(ws.dsa_score_stride, 256u), kDsaTopkMultiCtaCandCap);
                ws.dsa_topk_cand_cap = cand_cap;
                st = alloc_u(static_cast<std::size_t>(kDsaTopkMultiCtaMaxSlotProduct) * 2048u, ws.dsa_topk_part_hist);
                if (!st.ok()) return st;
                st = alloc_u(static_cast<std::size_t>(multi_rows) * kDsaTopkMultiCtaStateWords, ws.dsa_topk_state);
                if (!st.ok()) return st;
                st = alloc_u(static_cast<std::size_t>(multi_rows) * cand_cap, ws.dsa_topk_cand_idx);
                if (!st.ok()) return st;
                st = alloc_u(static_cast<std::size_t>(multi_rows) * cand_cap, ws.dsa_topk_cand_key);
                if (!st.ok()) return st;
            }
        }
        const std::uint32_t mqa_q_heads = dcp.enabled ? cfg.n_heads : tp.local_attn_heads;
        if (mqa_q_heads == 16u && cfg.head_dim == 256u && tp.local_attn_kv_heads == 1u) {
            ws.mqa_splitk_slots = kMqaSplitKMaxSlots;
            st = alloc_f(static_cast<std::size_t>(ws.mqa_splitk_slots) * 16u * 256u, ws.mqa_splitk_o);
            if (!st.ok()) return st;
            st = alloc_f(static_cast<std::size_t>(ws.mqa_splitk_slots) * 16u, ws.mqa_splitk_lse);
            if (!st.ok()) return st;
        }
        const std::size_t full_qd = static_cast<std::size_t>(cfg.n_heads) * cfg.head_dim;
        if (dcp.enabled || use_replicated_tp2_wmma(cfg, tp)) {
            st = alloc_f(M * full_qd, ws.dcp_partial_o); if (!st.ok()) return st;
            st = alloc_f(M * cfg.n_heads, ws.dcp_partial_lse); if (!st.ok()) return st;
        }
        if (dcp.enabled) {
            st = alloc_b(M * full_qd, ws.dcp_attn_q_full); if (!st.ok()) return st;
            if (eff_dsa.enabled) {
                st = alloc_f(M * topk, ws.dcp_local_topk_scores); if (!st.ok()) return st;
                st = alloc_i(M * topk, ws.dcp_local_topk_pos); if (!st.ok()) return st;
                st = alloc_u(M, ws.dcp_local_topk_counts); if (!st.ok()) return st;
                st = alloc_i(M * topk, ws.dcp_owned_local_slots); if (!st.ok()) return st;
                st = alloc_u(M, ws.dcp_owned_counts); if (!st.ok()) return st;
            }
        }
    }

    st = alloc_b(M * tp.local_dense_hidden, ws.dense_mid); if (!st.ok()) return st;
    if (cfg.moe.enabled) {
        const std::size_t E = cfg.moe.num_experts;
        const std::size_t K = cfg.moe.num_experts_per_tok;
        const std::size_t LD = cfg.moe.expert_latent_dim;
        const std::size_t FE = tp.local_expert_hidden;
        st = alloc_b(M * tp.local_shared_hidden, ws.shared_mid); if (!st.ok()) return st;
        st = alloc_b(M * D, ws.shared_out); if (!st.ok()) return st;
        st = alloc_f(M * E, ws.router_logits); if (!st.ok()) return st;
        st = alloc_i(M * K, ws.topk_ids); if (!st.ok()) return st;
        st = alloc_f(M * K, ws.topk_weights); if (!st.ok()) return st;
        st = alloc_b(M * LD, ws.latent_in); if (!st.ok()) return st;
        st = alloc_b(M * LD, ws.latent_acc); if (!st.ok()) return st;
        st = alloc_b(M * LD, ws.latent_normed); if (!st.ok()) return st;
        st = alloc_b(M * D, ws.routed_out); if (!st.ok()) return st;

        const std::uint32_t max_groups = moe_max_group_capacity(
            max_batch_rows, static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(E));
        ws.moe_group_capacity = max_groups;
        const std::size_t group_rows_total = static_cast<std::size_t>(max_groups) * 16u;

        st = alloc_u(max_groups, ws.moe_group_expert); if (!st.ok()) return st;
        st = alloc_u(max_groups, ws.moe_group_rows); if (!st.ok()) return st;
        st = alloc_u(1u, ws.moe_group_count); if (!st.ok()) return st;
        st = alloc_u(E, ws.moe_expert_group_begin); if (!st.ok()) return st;
        st = alloc_i(group_rows_total, ws.moe_w1_row_index); if (!st.ok()) return st;
        st = alloc_i(M * K, ws.moe_token_slot_row); if (!st.ok()) return st;

        if (cfg.routed_expert_format == RoutedExpertFormat::Mxfp4) {
            const std::uint32_t k1_padded = round_up_u32(static_cast<std::uint32_t>(LD), 128u);
            const std::uint32_t k2_padded = round_up_u32(static_cast<std::uint32_t>(FE), 128u);
            ws.mxfp4_w1_code_stride = round_up_u32(k1_padded, 128u);
            ws.mxfp4_w1_scale_stride = round_up_u32(k1_padded / 128u, 4u) * sizeof(float);
            ws.mxfp4_w2_code_stride = round_up_u32(k2_padded, 128u);
            ws.mxfp4_w2_scale_stride = round_up_u32(k2_padded / 128u, 4u) * sizeof(float);
            const std::uint32_t max_code_stride = std::max(ws.mxfp4_w1_code_stride, ws.mxfp4_w2_code_stride);
            const std::uint32_t max_scale_stride = std::max(ws.mxfp4_w1_scale_stride, ws.mxfp4_w2_scale_stride);

            auto ac = alloc_typed<std::uint8_t>(arena, group_rows_total * max_code_stride);
            if (!ac.ok()) return ac.status();
            ws.mxfp4_act_codes = ac.value();
            auto as = alloc_typed<float>(arena, group_rows_total * (max_scale_stride / sizeof(float)));
            if (!as.ok()) return as.status();
            ws.mxfp4_act_scales = as.value();
        } else if (cfg.routed_expert_format == RoutedExpertFormat::Exl3Int8) {
            const std::uint32_t moe_max_k = round_up_u32(static_cast<std::uint32_t>(std::max(LD, FE)), 128u);
            ws.exl3_moe_max_k = moe_max_k;
            auto ec = alloc_typed<std::uint8_t>(arena, group_rows_total * moe_max_k);
            if (!ec.ok()) return ec.status();
            ws.exl3_moe_act_codes = ec.value();
            auto es = alloc_typed<float>(arena, group_rows_total * (moe_max_k / 128u));
            if (!es.ok()) return es.status();
            ws.exl3_moe_act_scales = es.value();
        }

        st = alloc_b(group_rows_total * FE, ws.moe_w1_out); if (!st.ok()) return st;
        st = alloc_b(group_rows_total * LD, ws.moe_w2_out); if (!st.ok()) return st;
    }

    if (cfg.exl3.detected || cfg.routed_expert_format == RoutedExpertFormat::Exl3Int8) {
        std::uint32_t max_k = round_up_u32(cfg.dim, 128u);
        std::uint32_t max_n = round_up_u32(cfg.dim, 128u);
        std::size_t max_dense = static_cast<std::size_t>(round_up_u32(cfg.dim, 128u)) * round_up_u32(cfg.dim, 128u);
        auto track_shape = [&](std::uint32_t rows_m, std::uint32_t cols_m) {
            const std::uint32_t np = round_up_u32(rows_m, 128u);
            const std::uint32_t kp = round_up_u32(cols_m, 128u);
            max_n = std::max(max_n, np);
            max_k = std::max(max_k, kp);
            max_dense = std::max(max_dense, static_cast<std::size_t>(np) * kp);
        };
        track_shape(tp.local_dense_hidden, cfg.dim);
        track_shape(cfg.dim, tp.local_dense_hidden);
        if (cfg.gdp.enabled) {
            const std::uint32_t qd = tp.local_gdp_qk_heads * cfg.gdp.qk_head_dim;
            const std::uint32_t kd = qd * cfg.gdp.num_householder;
            const std::uint32_t od = tp.local_gdp_v_heads * cfg.gdp.v_head_dim;
            const std::uint32_t vd = od * cfg.gdp.num_householder;
            track_shape(qd, cfg.dim);
            track_shape(kd, cfg.dim);
            track_shape(vd, cfg.dim);
            track_shape(od, cfg.dim);
            track_shape(cfg.dim, od);
        }
        if (cfg.num_attn_layers > 0u || mtp_active) {
            const std::uint32_t qd = tp.local_attn_heads * cfg.head_dim;
            const std::uint32_t kvd = tp.local_attn_kv_heads * cfg.head_dim;
            track_shape(qd, cfg.dim);
            track_shape(kvd, cfg.dim);
            track_shape(cfg.dim, qd);
            if (cfg.dsa.enabled) {
                track_shape(cfg.dsa.n_heads * cfg.dsa.head_dim, cfg.dim);
            }
        }
        if (cfg.moe.enabled) {
            track_shape(tp.local_shared_hidden, cfg.dim);
            track_shape(cfg.dim, tp.local_shared_hidden);
            track_shape(cfg.moe.expert_latent_dim, cfg.dim);
            track_shape(cfg.dim, cfg.moe.expert_latent_dim);
        }
        if (mtp_active) {
            track_shape(cfg.dim, 2u * cfg.dim);
            if (cfg.mtp.dsa.enabled) {
                track_shape(cfg.mtp.dsa.n_heads * cfg.mtp.dsa.head_dim, cfg.dim);
            }
        }
        ws.exl3_max_k = max_k;
        auto ec = alloc_typed<std::int8_t>(arena, M * max_k);
        if (!ec.ok()) return ec.status();
        ws.exl3_act_codes = ec.value();
        auto es = alloc_typed<float>(arena, M * (max_k / 128u));
        if (!es.ok()) return es.status();
        ws.exl3_act_scales = es.value();

        const std::size_t yp_rows = std::min<std::size_t>(M, 64u);
        std::size_t yp_floats = yp_rows * max_n * 4u;
        if (cfg.exl3.lm_head_format == MatrixStorageFormat::Exl3Int8) {
            yp_floats = std::max<std::size_t>(yp_floats, round_up_u32(tp.local_vocab_size, 128u));
        }
        ws.exl3_yprime_floats = yp_floats;
        auto yp = alloc_typed<float>(arena, yp_floats);
        if (!yp.ok()) return yp.status();
        ws.exl3_yprime = yp.value();

        ws.exl3_dense_bytes = max_dense;
        auto dn = alloc_typed<std::int8_t>(arena, max_dense);
        if (!dn.ok()) return dn.status();
        ws.exl3_dense = dn.value();
        ws.exl3_ctl_words = (max_n / 128u) * 3u;
        auto ctl = alloc_typed<std::uint32_t>(arena, std::max<std::uint32_t>(ws.exl3_ctl_words, 16u));
        if (!ctl.ok()) return ctl.status();
        ws.exl3_ctl = ctl.value();
        ws.exl3_decode_ctl_words = std::max<std::uint32_t>(max_n / 128u, 128u);
        auto dctl = alloc_typed<std::uint32_t>(arena, ws.exl3_decode_ctl_words);
        if (!dctl.ok()) return dctl.status();
        ws.exl3_decode_ctl = dctl.value();
    }

    if (mxfp8_enabled) {
        std::uint32_t max_k = round_up_u32(cfg.dim, 32u);
        max_k = std::max(max_k, round_up_u32(tp.local_dense_hidden, 32u));
        if (cfg.num_attn_layers > 0u || mtp_active) {
            max_k = std::max(max_k, round_up_u32(tp.local_attn_heads * cfg.head_dim, 32u));
        }
        if (cfg.moe.enabled) {
            max_k = std::max(max_k, round_up_u32(tp.local_shared_hidden, 32u));
            max_k = std::max(max_k, round_up_u32(cfg.moe.expert_latent_dim, 32u));
        }
        if (mtp_active) {
            max_k = std::max(max_k, round_up_u32(2u * cfg.dim, 32u));
        }
        max_k = std::max(max_k, round_up_u32(tp.local_gdp_v_heads * cfg.gdp.v_head_dim, 32u));
        ws.mxfp8_max_k = max_k;
        auto mc = alloc_typed<std::uint8_t>(arena, kernel::mxfp8_act_codes_bytes(max_batch_rows, max_k));
        if (!mc.ok()) return mc.status();
        ws.mxfp8_act_codes = mc.value();
        auto ms = alloc_typed<std::uint8_t>(arena, kernel::mxfp8_act_scales_bytes(max_batch_rows, max_k));
        if (!ms.ok()) return ms.status();
        ws.mxfp8_act_scales = ms.value();
    }

    {
        auto sd = alloc_typed<Mistral5StepDescriptor>(arena, 1u);
        if (!sd.ok()) return sd.status();
        ws.step_desc = sd.value();
        auto bd = alloc_typed<Mistral5BatchDescriptor>(arena, 1u);
        if (!bd.ok()) return bd.status();
        ws.batch_desc = bd.value();
        auto result = alloc_typed<BatchArgmax>(arena, 1u);
        if (!result.ok()) return result.status();
        ws.batch_argmax = result.value();
    }
    st = alloc_i(M, ws.token_ids); if (!st.ok()) return st;
    st = alloc_b(M * D, ws.final_hidden); if (!st.ok()) return st;
    if (mtp_active) {
        st = alloc_b(M * D, ws.mtp_prev_hidden); if (!st.ok()) return st;
        st = alloc_b(M * 2u * D, ws.mtp_concat); if (!st.ok()) return st;
        st = alloc_b(M * D, ws.mtp_x); if (!st.ok()) return st;
        st = alloc_b(M * D, ws.mtp_residual); if (!st.ok()) return st;
        st = alloc_b(M * D, ws.mtp_hidden_out); if (!st.ok()) return st;
        st = alloc_b(M * tp.local_attn_heads * cfg.head_dim, ws.mtp_proposal_q); if (!st.ok()) return st;
        auto proposal_desc = alloc_typed<Mistral5BatchDescriptor>(arena, 1u);
        if (!proposal_desc.ok()) return proposal_desc.status();
        ws.mtp_proposal_desc = proposal_desc.value();
        st = alloc_f(M * 2u, ws.mtp_top2_vals); if (!st.ok()) return st;
        st = alloc_i(M * 2u, ws.mtp_top2_ids); if (!st.ok()) return st;
    }
    st = alloc_f(static_cast<std::size_t>(ws.logits_max_rows) * tp.local_vocab_size, ws.logits_f32); if (!st.ok()) return st;
    st = alloc_b(M * std::max<std::size_t>(D, cfg.moe.expert_latent_dim), ws.tp_reduce_buf); if (!st.ok()) return st;
    st = alloc_f(M, ws.tp_argmax_vals); if (!st.ok()) return st;
    st = alloc_i(M, ws.tp_argmax_ids); if (!st.ok()) return st;
    {
        auto tp_s = alloc_typed<std::uint8_t>(arena, kMistral5TopPScratchBytes);
        if (!tp_s.ok()) return tp_s.status();
        ws.top_p_scratch = tp_s.value();
    }
    return Status::make_ok();
}

std::size_t estimate_exl3_matrix_bytes(std::size_t rows, std::size_t cols, float bpw) noexcept {
    return weights::estimate_exl3_matrix_bytes(rows, cols, bpw);
}

std::size_t estimate_int8_w32_matrix_bytes(std::size_t rows, std::size_t cols) noexcept {
    return weights::estimate_int8_w32_matrix_bytes(rows, cols);
}

std::size_t estimate_mxfp8_matrix_bytes(std::size_t rows, std::size_t cols) noexcept {
    return weights::estimate_mxfp8_matrix_bytes(rows, cols);
}

}

std::uint32_t compute_dsa_score_rows(std::uint32_t max_batch_rows, std::uint32_t score_stride) noexcept {
    return compute_dsa_score_rows_impl(max_batch_rows, score_stride);
}

RankVramBreakdown estimate_rank_vram_breakdown(
    const Mistral5Config& config,
    const TpShardPlan& tp,
    std::uint32_t max_seq_len,
    std::uint32_t max_batch_rows,
    bool force_bf16_kv,
    DcpMode dcp_mode,
    std::uint32_t num_concurrent_requests,
    bool include_mtp_kv,
    std::uint32_t dcp_page_size,
    Mxfp8Mode mxfp8_mode,
    KvCacheSpec kv_cache_spec,
    std::int32_t moe_vram_experts_override) {
    RankVramBreakdown out{};
    const std::uint32_t conc = std::max(1u, num_concurrent_requests);
    const std::uint32_t page_sz = (dcp_page_size > 0u && (dcp_page_size & (dcp_page_size - 1u)) == 0u)
        ? dcp_page_size
        : kDcpPageSize;
    out.dcp_enabled = resolve_dcp_enabled(dcp_mode, tp.tp_size);
    out.dcp_world = out.dcp_enabled ? tp.tp_size : 1u;
    out.local_max_seq_len = out.dcp_enabled
        ? dcp_local_max_seq_len(max_seq_len, out.dcp_world, page_sz)
        : max_seq_len;
    out.num_concurrent_requests = conc;
    const std::size_t per_slot_pages = (static_cast<std::size_t>(out.local_max_seq_len) + page_sz - 1u) / page_sz;
    const std::size_t local_slots = per_slot_pages * page_sz;

    std::size_t w_bytes = 0u;
    std::size_t mxfp8_saved = 0u;
    const std::size_t D = config.dim;
    const bool is_exl3 = config.exl3.detected || config.routed_expert_format == RoutedExpertFormat::Exl3Int8;
    const bool use_mxfp8 = !is_exl3 && resolve_mxfp8_enabled(mxfp8_mode) && config.quantization.present;
    out.mxfp8_enabled = use_mxfp8;
    const float trunk_bpw = (is_exl3 && config.exl3.trunk_bpw > 0.0f) ? config.exl3.trunk_bpw : (is_exl3 ? 6.0f : 16.0f);
    const float w1_bpw = (is_exl3 && config.exl3.routed_w1_bpw > 0.0f) ? config.exl3.routed_w1_bpw : 4.0f;
    const float w2_bpw = (is_exl3 && config.exl3.routed_w2_bpw > 0.0f) ? config.exl3.routed_w2_bpw : w1_bpw;

    if (config.exl3.embed_format == MatrixStorageFormat::Int8W32) {
        w_bytes += estimate_int8_w32_matrix_bytes(config.vocab_size, D);
    } else {
        w_bytes += static_cast<std::size_t>(config.vocab_size) * D * 2u;
    }
    if (config.exl3.lm_head_format == MatrixStorageFormat::Int8W32) {
        w_bytes += estimate_int8_w32_matrix_bytes(tp.local_vocab_size, D);
    } else if (config.exl3.lm_head_format == MatrixStorageFormat::Exl3Int8) {
        const float h_bpw = config.exl3.lm_head_exl3_bpw > 0.0f ? config.exl3.lm_head_exl3_bpw : trunk_bpw;
        w_bytes += estimate_exl3_matrix_bytes(tp.local_vocab_size, D, h_bpw);
    } else {
        w_bytes += static_cast<std::size_t>(tp.local_vocab_size) * D * 2u;
    }

    auto trunk_mat = [&](std::size_t rows, std::size_t cols) -> std::size_t {
        return is_exl3 ? estimate_exl3_matrix_bytes(rows, cols, trunk_bpw) : (rows * cols * 2u);
    };
    auto qscale_mat = [&](std::size_t rows, std::size_t cols, bool eligible) -> std::size_t {
        if (is_exl3) return estimate_exl3_matrix_bytes(rows, cols, trunk_bpw);
        const std::size_t bf16_b = rows * cols * 2u;
        if (use_mxfp8 && eligible && (cols % 32u) == 0u) {
            const std::size_t mx_b = estimate_mxfp8_matrix_bytes(rows, cols);
            if (bf16_b > mx_b) mxfp8_saved += (bf16_b - mx_b);
            return mx_b;
        }
        return bf16_b;
    };

    for (const auto& b : config.blocks) {
        if (b.mixer == MixerKind::Gdp) {
            const std::size_t qd = static_cast<std::size_t>(tp.local_gdp_qk_heads) * config.gdp.qk_head_dim;
            const std::size_t kd = qd * config.gdp.num_householder;
            const std::size_t od = static_cast<std::size_t>(tp.local_gdp_v_heads) * config.gdp.v_head_dim;
            const std::size_t vd = od * config.gdp.num_householder;
            w_bytes += trunk_mat(qd, D) + trunk_mat(kd, D) + trunk_mat(vd, D) + trunk_mat(od, D) + trunk_mat(D, od);
            w_bytes += (static_cast<std::size_t>(tp.local_gdp_v_heads) * (1u + config.gdp.num_householder) * D +
                        (qd + kd + vd) * config.gdp.conv_kernel_size + od) * 2u;
            w_bytes += static_cast<std::size_t>(tp.local_gdp_v_heads) * 8u;
        } else if (b.mixer == MixerKind::SparseMqa) {
            const std::size_t qd = static_cast<std::size_t>(tp.local_attn_heads) * config.head_dim;
            const std::size_t kvd = static_cast<std::size_t>(tp.local_attn_kv_heads) * config.head_dim;
            const bool q_attn = config.quantization.quantize_attn_projections;
            w_bytes += qscale_mat(qd, D, q_attn) + qscale_mat(kvd, D, q_attn) +
                       qscale_mat(kvd, D, q_attn) + qscale_mat(D, qd, q_attn);
            if (b.has_dsa_indexer) {
                const std::size_t iq = static_cast<std::size_t>(config.dsa.n_heads) * config.dsa.head_dim;
                if (is_exl3) {
                    w_bytes += !config.exl3.dsa_wq_b_bf16 ? trunk_mat(iq, D) : (iq * D * 2u);
                } else {
                    w_bytes += qscale_mat(iq, D, config.quantization.quantize_indexer_q_projection);
                }
                w_bytes += (static_cast<std::size_t>(config.dsa.head_dim) + config.dsa.n_heads) * D * 2u;
                w_bytes += (D + config.dsa.head_dim) * 4u;
            }
        }
        if (b.ffn == FfnKind::Dense) {
            w_bytes += qscale_mat(tp.local_dense_hidden, D, true) + qscale_mat(D, tp.local_dense_hidden, true);
        } else if (b.ffn == FfnKind::LatentMoE || b.ffn == FfnKind::LatentShortcutMoE) {
            const std::size_t LD = config.moe.expert_latent_dim;
            const std::size_t FE = tp.local_expert_hidden;
            const std::size_t E = config.moe.num_experts;
            w_bytes += (is_exl3 && !config.exl3.latent_bf16)
                ? (trunk_mat(LD, D) + trunk_mat(D, LD))
                : (2u * LD * D * 2u);
            w_bytes += qscale_mat(tp.local_shared_hidden, D, true) + qscale_mat(D, tp.local_shared_hidden, true);
            w_bytes += E * D * 2u;
            if (is_exl3) {
                const std::size_t E_vram = (moe_vram_experts_override >= 0)
                    ? std::min<std::size_t>(static_cast<std::size_t>(moe_vram_experts_override), E)
                    : E;
                w_bytes += E_vram * (estimate_exl3_matrix_bytes(FE, LD, w1_bpw) +
                                     estimate_exl3_matrix_bytes(LD, FE, w2_bpw));
            } else {
                w_bytes += E * (FE * (LD / 2u + LD / 32u) + LD * (FE / 2u + FE / 32u));
                w_bytes += E * (FE + LD);
            }
        }
    }
    std::size_t mtp_w_bytes = 0u;
    if (include_mtp_kv && config.mtp.enabled && config.mtp.n_layers > 0u) {
        const std::size_t n_mtp = config.mtp.n_layers;
        const std::size_t qd = static_cast<std::size_t>(tp.local_attn_heads) * config.head_dim;
        const std::size_t kvd = static_cast<std::size_t>(tp.local_attn_kv_heads) * config.head_dim;
        const bool q_attn = config.quantization.quantize_attn_projections;
        mtp_w_bytes += qscale_mat(D, 2u * D, true);
        mtp_w_bytes += 3u * D * 2u; // mtp_norm_e, mtp_norm_h, mtp_norm
        const DsaConfig& mdsa = config.mtp.dsa.enabled ? config.mtp.dsa : config.dsa;
        for (std::size_t mi = 0u; mi < n_mtp; ++mi) {
            mtp_w_bytes += qscale_mat(qd, D, q_attn) + qscale_mat(kvd, D, q_attn) +
                           qscale_mat(kvd, D, q_attn) + qscale_mat(D, qd, q_attn);
            if (mdsa.enabled) {
                const std::size_t iq = static_cast<std::size_t>(mdsa.n_heads) * mdsa.head_dim;
                if (is_exl3) {
                    mtp_w_bytes += !config.exl3.dsa_wq_b_bf16 ? trunk_mat(iq, D) : (iq * D * 2u);
                } else {
                    mtp_w_bytes += qscale_mat(iq, D, config.quantization.quantize_indexer_q_projection);
                }
                mtp_w_bytes += (static_cast<std::size_t>(mdsa.head_dim) + mdsa.n_heads) * D * 2u;
            }
            if (config.mtp.is_moe && config.moe.enabled) {
                const std::size_t LD = config.moe.expert_latent_dim;
                const std::size_t FE = tp.local_expert_hidden;
                const std::size_t E = config.moe.num_experts;
                mtp_w_bytes += (is_exl3 && !config.exl3.latent_bf16)
                    ? (trunk_mat(LD, D) + trunk_mat(D, LD))
                    : (2u * LD * D * 2u);
                mtp_w_bytes += qscale_mat(tp.local_shared_hidden, D, true) +
                               qscale_mat(D, tp.local_shared_hidden, true);
                mtp_w_bytes += E * D * 2u;
                if (is_exl3) {
                    const std::size_t E_vram = (moe_vram_experts_override >= 0)
                        ? std::min<std::size_t>(static_cast<std::size_t>(moe_vram_experts_override), E)
                        : E;
                    mtp_w_bytes += E_vram * (estimate_exl3_matrix_bytes(FE, LD, w1_bpw) +
                                             estimate_exl3_matrix_bytes(LD, FE, w2_bpw));
                } else {
                    mtp_w_bytes += E * (FE * (LD / 2u + LD / 32u) + LD * (FE / 2u + FE / 32u));
                    mtp_w_bytes += E * (FE + LD);
                }
            } else {
                mtp_w_bytes += qscale_mat(tp.local_dense_hidden, D, true) +
                               qscale_mat(D, tp.local_dense_hidden, true);
            }
        }
        w_bytes += mtp_w_bytes;
    }
    out.mtp_weight_bytes = mtp_w_bytes;
    out.weight_bytes = w_bytes;
    out.mxfp8_vram_saved_bytes = mxfp8_saved;

    auto main_kv_res = resolve_main_kv_format(config, kv_cache_spec, force_bf16_kv);
    const ResolvedKvCacheFormat main_kv_fmt = main_kv_res.ok()
        ? main_kv_res.value()
        : ResolvedKvCacheFormat{};
    const bool fp8_idx = config.dsa.enabled && config.dsa.fp8_indexer && ((config.dsa.head_dim % 32u) == 0u);
    const std::size_t kv_row = kv_cache_row_bytes(main_kv_fmt, config.head_dim);
    const std::size_t idx_row = fp8_idx ? (config.dsa.head_dim + sizeof(float)) : (config.dsa.head_dim * 2u);
    const std::size_t attn_layers = static_cast<std::size_t>(config.num_attn_layers);
    const std::size_t main_sink_bytes =
        (main_kv_fmt.dtype == kernel::KVCacheDType::ROTG4)
            ? (static_cast<std::size_t>(conc) * attn_layers * main_kv_fmt.rotg4.sink_tokens *
               tp.local_attn_kv_heads * 256u * sizeof(std::uint16_t) * 2u)
            : 0u;
    out.kv_sink_bytes = main_sink_bytes;
    out.kv_cache_bytes =
        static_cast<std::size_t>(conc) * attn_layers * local_slots *
        tp.local_attn_kv_heads * kv_row + main_sink_bytes;
    if (config.dsa.enabled) {
        out.dsa_indexer_bytes =
            static_cast<std::size_t>(conc) * attn_layers * local_slots * idx_row;
    }

    std::size_t mtp_per_tok_replicated = 0u;
    if (include_mtp_kv && config.mtp.enabled && config.mtp.n_layers > 0u) {
        const DsaConfig& mdsa = config.mtp.dsa.enabled ? config.mtp.dsa : config.dsa;
        auto mtp_kv_res = resolve_mtp_kv_format(config, kv_cache_spec, force_bf16_kv, main_kv_fmt);
        const ResolvedKvCacheFormat mtp_kv_fmt = mtp_kv_res.ok()
            ? mtp_kv_res.value()
            : ResolvedKvCacheFormat{};
        const bool mtp_fp8_idx = mdsa.enabled && mdsa.fp8_indexer && ((mdsa.head_dim % 32u) == 0u);
        const std::size_t mtp_kv_row = kv_cache_row_bytes(mtp_kv_fmt, config.head_dim);
        const std::size_t mtp_idx_row = mtp_fp8_idx ? (mdsa.head_dim + sizeof(float)) : (mdsa.head_dim * 2u);
        const std::size_t mtp_sink_bytes =
            (mtp_kv_fmt.dtype == kernel::KVCacheDType::ROTG4)
                ? (static_cast<std::size_t>(conc) * config.mtp.n_layers * mtp_kv_fmt.rotg4.sink_tokens *
                   tp.local_attn_kv_heads * 256u * sizeof(std::uint16_t) * 2u)
                : 0u;
        const std::size_t mtp_kv_b =
            static_cast<std::size_t>(conc) * config.mtp.n_layers * local_slots *
            tp.local_attn_kv_heads * mtp_kv_row + mtp_sink_bytes;
        const std::size_t mtp_idx_b = mdsa.enabled
            ? (static_cast<std::size_t>(conc) * config.mtp.n_layers * local_slots * mtp_idx_row)
            : 0u;
        out.kv_sink_bytes += mtp_sink_bytes;
        out.kv_cache_bytes += mtp_kv_b;
        out.dsa_indexer_bytes += mtp_idx_b;
        out.mtp_kv_dsa_bytes = mtp_kv_b + mtp_idx_b;
        mtp_per_tok_replicated =
            static_cast<std::size_t>(config.mtp.n_layers) *
            (tp.local_attn_kv_heads * mtp_kv_row + (mdsa.enabled ? mtp_idx_row : 0u));
    }

    const std::size_t per_tok_replicated =
        attn_layers * (tp.local_attn_kv_heads * kv_row + (config.dsa.enabled ? idx_row : 0u)) +
        mtp_per_tok_replicated;
    out.kv_dsa_bytes_per_token_per_rank =
        static_cast<double>(per_tok_replicated) / static_cast<double>(out.dcp_world);

    if (config.gdp.enabled) {
        const std::uint32_t hist = config.gdp.conv_kernel_size > 1u ? (config.gdp.conv_kernel_size - 1u) : 1u;
        const std::size_t ssm_bytes =
            static_cast<std::size_t>(tp.local_gdp_v_heads) * config.gdp.v_head_dim *
            config.gdp.qk_head_dim * sizeof(float);
        const std::size_t conv_bytes =
            (static_cast<std::size_t>(tp.local_gdp_qk_heads) * config.gdp.qk_head_dim * (1u + config.gdp.num_householder) +
             static_cast<std::size_t>(tp.local_gdp_v_heads) * config.gdp.v_head_dim * config.gdp.num_householder) *
            hist * sizeof(bf16_t);
        out.gdp_state_bytes =
            static_cast<std::size_t>(conc) * config.num_gdp_layers * (ssm_bytes + conv_bytes);
        if (include_mtp_kv && config.mtp.enabled) {
            out.gdp_snapshot_ring_bytes =
                static_cast<std::size_t>(kGdpSnapshotSlots) * out.gdp_state_bytes;
        }
    }
    const std::uint32_t score_stride = out.local_max_seq_len;
    const std::uint32_t dsa_score_rows = compute_dsa_score_rows(max_batch_rows, score_stride);
    const std::uint32_t logits_rows = compute_logits_max_rows(
        max_batch_rows, tp.local_vocab_size, include_mtp_kv && config.mtp.enabled ? conc : 0u);
    const std::size_t moe_groups = config.moe.enabled
        ? static_cast<std::size_t>(moe_max_group_capacity(
              max_batch_rows, std::max(1u, config.moe.num_experts_per_tok),
              std::max(1u, config.moe.num_experts)))
        : 0u;
    const std::size_t moe_group_rows = moe_groups * 16u;
    std::size_t ws_est = static_cast<std::size_t>(max_batch_rows) * D * 36u;
    if (config.moe.enabled) {
        const std::size_t moe_act_stride = align_up(
            std::max<std::size_t>(config.moe.expert_latent_dim, tp.local_expert_hidden), 128u);
        ws_est += moe_group_rows *
            (tp.local_expert_hidden * 2u + config.moe.expert_latent_dim * 2u + moe_act_stride + 64u);
    }
    ws_est += static_cast<std::size_t>(logits_rows) * tp.local_vocab_size * sizeof(float);
    ws_est += kMistral5TopPScratchBytes;
    const bool mtp_active = include_mtp_kv && config.mtp.enabled && config.mtp.n_layers > 0u;
    const bool has_index = config.dsa.enabled || (mtp_active && config.mtp.dsa.enabled);
    const std::size_t topk = std::min(max_seq_len, std::max(
        config.dsa.enabled ? config.dsa.topk : 0u, mtp_active && config.mtp.dsa.enabled ? config.mtp.dsa.topk : 0u));
    if (mtp_active) {
        ws_est += static_cast<std::size_t>(max_batch_rows) * (6u * D * sizeof(bf16_t) + 16u);
        ws_est += static_cast<std::size_t>(max_batch_rows) * tp.local_attn_heads * config.head_dim * sizeof(bf16_t);
        ws_est += sizeof(Mistral5BatchDescriptor);
        ws_est += static_cast<std::size_t>(conc) * kGdpSnapshotSlots * D * sizeof(bf16_t);
    }
    if (config.num_attn_layers > 0u || mtp_active) {
        ws_est += static_cast<std::size_t>(conc) * per_slot_pages * sizeof(std::int32_t);
    }
    if (has_index) {
        const std::size_t dsa_hd = std::max(config.dsa.head_dim, config.mtp.dsa.head_dim);
        const std::size_t dsa_nh = std::max(config.dsa.n_heads, config.mtp.dsa.n_heads);
        ws_est += static_cast<std::size_t>(max_batch_rows) * (dsa_nh * dsa_hd + dsa_nh * sizeof(float));
        ws_est += static_cast<std::size_t>(dsa_score_rows) * score_stride * sizeof(float);
        ws_est += static_cast<std::size_t>(max_batch_rows) * topk * (out.dcp_enabled ? 16u : 4u);
        const std::size_t multi_rows = std::min<std::size_t>(max_batch_rows, kDsaTopkMultiCtaMaxRows);
        const std::size_t cand_cap = std::min<std::size_t>(
            std::max<std::size_t>(score_stride, 256u), kDsaTopkMultiCtaCandCap);
        ws_est += (static_cast<std::size_t>(kDsaTopkMultiCtaMaxSlotProduct) * 2048u +
                   multi_rows * (kDsaTopkMultiCtaStateWords + 2u * cand_cap)) * sizeof(std::uint32_t);
    }
    const std::uint32_t mqa_q_heads = out.dcp_enabled ? config.n_heads : tp.local_attn_heads;
    if ((config.num_attn_layers > 0u || mtp_active) &&
        mqa_q_heads == 16u && config.head_dim == 256u && tp.local_attn_kv_heads == 1u) {
        ws_est += static_cast<std::size_t>(kMqaSplitKMaxSlots) * (16u * 256u + 16u) * sizeof(float);
    }
    if ((out.dcp_enabled || use_replicated_tp2_wmma(config, tp)) &&
        (config.num_attn_layers > 0u || mtp_active)) {
        const std::size_t full_qd = static_cast<std::size_t>(config.n_heads) * config.head_dim;
        ws_est += static_cast<std::size_t>(max_batch_rows) *
                  (full_qd * (out.dcp_enabled ? 6u : 4u) + config.n_heads * 4u);
    }
    ws_est += compute_gdp_wy_workspace_floats(config, tp, max_batch_rows) * sizeof(float);
    if (is_exl3) {
        const std::size_t dense_n = align_up(std::max<std::size_t>(D, tp.local_dense_hidden), 128u);
        const std::size_t dense_k = align_up(D, 128u);
        ws_est += std::min<std::size_t>(max_batch_rows, 64u) * dense_n * 4u * sizeof(float);
        ws_est += dense_n * dense_k + static_cast<std::size_t>(max_batch_rows) * dense_n;
    }
    if (use_mxfp8) {
        const std::uint32_t max_k = static_cast<std::uint32_t>(
            align_up(std::max({D, static_cast<std::size_t>(tp.local_dense_hidden),
                               static_cast<std::size_t>(tp.local_shared_hidden)}), 32u));
        ws_est += kernel::mxfp8_act_codes_bytes(max_batch_rows, max_k) +
                  kernel::mxfp8_act_scales_bytes(max_batch_rows, max_k);
    }
    if (has_index && score_stride != 0u && dsa_score_rows == 0u) {
        out.workspace_bytes = SIZE_MAX;
        out.total_bytes = SIZE_MAX;
        return out;
    }
    out.workspace_bytes = ws_est + sizeof(BatchArgmax);
    if (tp.tp_size > 1u) {
        const std::size_t rows = max_batch_rows;
        std::size_t ring = 2u * align_up(rows * std::max(config.dim, config.moe.expert_latent_dim), 16u) * sizeof(bf16_t);
        if (out.dcp_enabled && (config.num_attn_layers > 0u || mtp_active)) {
            const std::size_t peer_slots = tp.tp_size > 2u ? tp.tp_size : 1u;
            ring += peer_slots * align_up(rows * tp.local_attn_heads * config.head_dim, 16u) * sizeof(bf16_t);
            ring += peer_slots * align_up(rows * config.n_heads * config.head_dim, 16u) * sizeof(float);
            ring += peer_slots * align_up(rows * config.n_heads, 16u) * sizeof(float);
            if (has_index) {
                ring += peer_slots * (2u * align_up(rows * topk, 16u) + align_up(rows, 16u)) * sizeof(std::uint32_t);
            }
        }
        out.communication_bytes = ring * kMistral5P2pRingSlots +
            (kMistral5P2pMaxBarriers * kMaxTpRanks + kP2pEpochWords + kMaxTpRanks) * sizeof(std::uint32_t);
    }

    const auto arena = compute_arena_bytes_for_pages(out, 1u, 1u);
    const auto limit = std::numeric_limits<std::size_t>::max();
    out.total_bytes = arena > limit - out.communication_bytes ? limit : arena + out.communication_bytes;
    return out;
}

namespace {

struct Mistral5C4HotConfig {
    bool active = true;
    std::size_t headroom_override_bytes = 448ull * 1024ull * 1024ull;  // Queue 100 default: hr=448 MiB
    std::int32_t env_hot_override = -1;
    std::size_t vram_cap_bytes = 16179ull * 1024ull * 1024ull;  // 15.8 GiB default cap when C4 active
};

Mistral5C4HotConfig resolve_c4_hot_config() noexcept {
    Mistral5C4HotConfig out{};
    if (const char* v = std::getenv("SHELF_MISTRAL5_HOT_HEADROOM_MIB"); v != nullptr && v[0] != '\0') {
        std::string s(v);
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (s == "0" || s == "off" || s == "false" || s == "no") {
            out.active = false;
            out.headroom_override_bytes = 0u;
        } else {
            char* end = nullptr;
            const long mib = std::strtol(v, &end, 10);
            if (end != v && mib > 0) {
                const long clamped = std::max<long>(128L, std::min<long>(2048L, mib));
                out.active = true;
                out.headroom_override_bytes = static_cast<std::size_t>(clamped) * 1024ull * 1024ull;
            }
        }
    }
    if (const char* v = std::getenv("SHELF_MISTRAL5_MOE_VRAM_EXPERTS"); v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long cnt = std::strtol(v, &end, 10);
        if (end != v && cnt >= 0) {
            out.active = true;
            out.env_hot_override = static_cast<std::int32_t>(cnt);
        }
    }
    if (const char* v = std::getenv("SHELF_MISTRAL5_VRAM_CAP_MIB"); v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long cap = std::strtol(v, &end, 10);
        if (end != v && cap >= 1024L) {
            const long clamped = std::min<long>(65536L, cap);
            out.vram_cap_bytes = static_cast<std::size_t>(clamped) * 1024ull * 1024ull;
        }
    }
    return out;
}

}  // namespace

KvAutoTrimPlan plan_rank_kv_pages_and_arena(
    const RankVramBreakdown& est_full,
    std::uint32_t max_slots,
    std::uint32_t per_slot_local_pages,
    std::size_t free_vram_bytes,
    std::uint32_t tp_size) noexcept {
    KvAutoTrimPlan plan{};
    if (!max_slots || !per_slot_local_pages ||
        max_slots > UINT32_MAX / per_slot_local_pages ||
        est_full.kv_sink_bytes > est_full.kv_cache_bytes) return plan;
    const std::uint32_t full_pages = max_slots * per_slot_local_pages;
    const std::size_t target = tp_size > 1u ? kMistral5AutoTrimHeadroomBytes : 512ull * 1024ull * 1024ull;
    const std::size_t runtime_headroom = tp_size > 1u
        ? kMistral5MinP2pRuntimeHeadroomBytes : kMistral5MinSingleGpuRuntimeHeadroomBytes;
    const auto trimmed = weights::plan_kv_auto_trim(
        per_slot_local_pages, full_pages, free_vram_bytes, est_full.communication_bytes,
        target, runtime_headroom, [&](std::uint32_t pages) noexcept {
            return compute_arena_bytes_for_pages(est_full, full_pages, pages);
        });
    plan.total_local_pages = trimmed.total_local_pages;
    plan.arena_bytes = trimmed.arena_bytes;
    plan.runtime_headroom_bytes = trimmed.runtime_headroom_bytes;
    plan.communication_bytes = trimmed.communication_bytes;
    plan.fits = trimmed.fits;
    return plan;
}

std::size_t estimate_rank_vram_bytes(
    const Mistral5Config& config,
    const TpShardPlan& tp,
    std::uint32_t max_seq_len,
    std::uint32_t max_batch_rows,
    bool force_bf16_kv,
    DcpMode dcp_mode,
    std::uint32_t num_concurrent_requests,
    Mxfp8Mode mxfp8_mode,
    KvCacheSpec kv_cache_spec) {
    return estimate_rank_vram_breakdown(
               config, tp, max_seq_len, max_batch_rows, force_bf16_kv,
               dcp_mode, num_concurrent_requests, false, kDcpPageSize, mxfp8_mode, kv_cache_spec)
        .total_bytes;
}

Result<std::unique_ptr<Residency>> Residency::load(
    const std::string& model_dir,
    const ResidencyOptions& options) {
    auto cfg_res = read_config(model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    const Mistral5Config cfg = cfg_res.release();

    auto main_kv_res = resolve_main_kv_format(cfg, options.kv_cache_spec, options.force_bf16_kv);
    if (!main_kv_res.ok()) return main_kv_res.status();
    const ResolvedKvCacheFormat main_kv_fmt = main_kv_res.value();
    auto mtp_kv_res = resolve_mtp_kv_format(cfg, options.kv_cache_spec, options.force_bf16_kv, main_kv_fmt);
    if (!mtp_kv_res.ok()) return mtp_kv_res.status();
    const ResolvedKvCacheFormat mtp_kv_fmt = mtp_kv_res.value();

    std::vector<int> devs = options.devices;
    if (devs.empty()) devs.push_back(0);
    const std::uint32_t tp_size = static_cast<std::uint32_t>(devs.size());
    if (tp_size != 1u && tp_size != 2u && tp_size != 4u) {
        return Status::invalid_argument(
            "mistral5: device count must be 1, 2, or 4", __FILE__, __LINE__);
    }

    if (!options.max_batch_rows || options.max_batch_rows > 65535u || !options.max_seq_len ||
        options.max_seq_len > kMistral5MaxSeqLenCap ||
        options.max_concurrent_requests == 0u || options.dcp_page_size > kMistral5MaxSeqLenCap ||
        options.max_batch_rows < options.max_concurrent_requests ||
        options.max_concurrent_requests > kMistral5MaxConcurrentRequests ||
        options.max_batch_rows > 65535u / std::max(1u, cfg.moe.num_experts_per_tok)) {
        return Status::invalid_argument("mistral5: invalid batch or sequence capacity", __FILE__, __LINE__);
    }
    for (auto it = devs.begin(); it != devs.end(); ++it) {
        if (*it < 0 || std::find(devs.begin(), it, *it) != it) {
            return Status::invalid_argument("mistral5: invalid or duplicate device", __FILE__, __LINE__);
        }
    }
    auto dcp0_res = plan_dcp_sharding(
        tp_size, 0u, options.max_seq_len, options.dcp_mode, options.dcp_page_size);
    if (!dcp0_res.ok()) return dcp0_res.status();
    const std::uint32_t max_slots = options.max_concurrent_requests;
    const std::uint32_t per_slot_local_pages = std::max(
        1u, (dcp0_res.value().local_max_seq_len + dcp0_res.value().page_size - 1u) / dcp0_res.value().page_size);
    std::uint32_t total_local_pages = max_slots * per_slot_local_pages;
    TpShardPlan rank_tp[kMaxTpRanks]{};
    DcpPagePlan rank_dcp[kMaxTpRanks]{};
    RankVramBreakdown estimates[kMaxTpRanks]{};
    const Mistral5C4HotConfig c4_cfg = resolve_c4_hot_config();
    std::size_t rank_free_bytes[kMaxTpRanks]{}, rank_total_bytes[kMaxTpRanks]{};
    std::uint32_t hot_experts = cfg.moe.enabled ? cfg.moe.num_experts : 0u;
    const bool want_mtp = options.enable_mtp && cfg.mtp.enabled && cfg.mtp.n_layers > 0u;
    for (std::uint32_t r = 0u; r < tp_size; ++r) {
        auto tp_res = plan_tp_sharding(cfg, tp_size, r);
        if (!tp_res.ok()) return tp_res.status();
        const TpShardPlan tp = tp_res.value();
        auto dcp_res = plan_dcp_sharding(
            tp_size, r, options.max_seq_len, options.dcp_mode, options.dcp_page_size);
        if (!dcp_res.ok()) return dcp_res.status();
        rank_tp[r] = tp;
        rank_dcp[r] = dcp_res.value();

        hipDeviceProp_t props{};
        const hipError_t prop_err = hipGetDeviceProperties(&props, devs[r]);
        if (prop_err != hipSuccess) {
            return Status::hip_error("mistral5: hipGetDeviceProperties failed",
                                     hipGetErrorString(prop_err), __FILE__, __LINE__);
        }
        if (!gpu::is_rdna4_arch_name(props.gcnArchName)) {
            return Status::unsupported(
                "mistral5: target GPU must be RDNA4 (gfx1201 / gfx1200)", __FILE__, __LINE__);
        }

        auto dev_guard = gpu::ScopedDevice::create(devs[r]);
        if (!dev_guard.ok()) return dev_guard.status();

        std::size_t free_bytes = 0u, total_bytes = 0u;
        const hipError_t err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: hipMemGetInfo failed", hipGetErrorString(err), __FILE__, __LINE__);
        }
        rank_free_bytes[r] = free_bytes;
        rank_total_bytes[r] = total_bytes;
        const std::size_t used_before = total_bytes > free_bytes ? (total_bytes - free_bytes) : 0u;
        const std::size_t eff_headroom = (c4_cfg.active && c4_cfg.headroom_override_bytes > 0u)
            ? c4_cfg.headroom_override_bytes
            : (tp_size > 1u ? kMistral5MinP2pRuntimeHeadroomBytes : kMistral5MinSingleGpuRuntimeHeadroomBytes);
        auto fits_with_c4 = [&](const KvAutoTrimPlan& cp) noexcept -> bool {
            const auto avail = free_bytes - std::min(free_bytes, cp.communication_bytes);
            if (avail < eff_headroom || cp.arena_bytes > avail - eff_headroom) return false;
            if (cp.total_local_pages < per_slot_local_pages) return false;
            if (c4_cfg.active && (used_before + cp.arena_bytes + cp.communication_bytes > c4_cfg.vram_cap_bytes)) return false;
            return true;
        };
        auto& estimate = estimates[r];
        std::int32_t chosen_hot = options.moe_vram_experts >= 0
            ? options.moe_vram_experts : (c4_cfg.active ? c4_cfg.env_hot_override : -1);
        const bool is_exl3_moe = cfg.moe.enabled &&
            (cfg.exl3.detected || cfg.routed_expert_format == RoutedExpertFormat::Exl3Int8);
        if (is_exl3_moe && (chosen_hot < 0 || c4_cfg.active)) {
            const std::int32_t start_cand = chosen_hot >= 0
                ? std::min<std::int32_t>(chosen_hot, static_cast<std::int32_t>(cfg.moe.num_experts))
                : static_cast<std::int32_t>(cfg.moe.num_experts);
            auto start_est = estimate_rank_vram_breakdown(
                cfg, tp, options.max_seq_len, options.max_batch_rows, options.force_bf16_kv,
                options.dcp_mode, max_slots, want_mtp, options.dcp_page_size, options.mxfp8_mode,
                options.kv_cache_spec, start_cand < static_cast<std::int32_t>(cfg.moe.num_experts) ? start_cand : -1);
            const auto start_plan = plan_rank_kv_pages_and_arena(
                start_est, max_slots, per_slot_local_pages, free_bytes, tp_size);
            if (!fits_with_c4(start_plan)) {
                const std::int32_t step = c4_cfg.active ? 1 : 16;
                const std::int32_t first_cand = c4_cfg.active
                    ? (start_cand - 1) : (static_cast<std::int32_t>(cfg.moe.num_experts) - 16);
                std::int32_t best_hot = 0;
                for (std::int32_t cand = first_cand; cand >= 0; cand -= step) {
                    auto cand_est = estimate_rank_vram_breakdown(
                        cfg, tp, options.max_seq_len, options.max_batch_rows, options.force_bf16_kv,
                        options.dcp_mode, max_slots, want_mtp, options.dcp_page_size, options.mxfp8_mode,
                        options.kv_cache_spec, cand);
                    const auto cand_plan = plan_rank_kv_pages_and_arena(
                        cand_est, max_slots, per_slot_local_pages, free_bytes, tp_size);
                    if (fits_with_c4(cand_plan)) { best_hot = cand; break; }
                }
                if (c4_cfg.active && chosen_hot >= 0 && best_hot < chosen_hot) {
                    std::fprintf(stderr, "mistral5: C4 requested hot=%d exceeds headroom/cap on rank %u (free=%zu MiB, hr=%zu MiB, cap=%zu MiB); stepping down to %d\n",
                                 chosen_hot, r, free_bytes >> 20u, eff_headroom >> 20u, c4_cfg.vram_cap_bytes >> 20u, best_hot);
                }
                chosen_hot = best_hot;
            }
        }
        if (chosen_hot >= 0) hot_experts = std::min<std::uint32_t>(hot_experts, static_cast<std::uint32_t>(chosen_hot));
        estimate = estimate_rank_vram_breakdown(
            cfg, tp, options.max_seq_len, options.max_batch_rows, options.force_bf16_kv,
            options.dcp_mode, max_slots, want_mtp, options.dcp_page_size, options.mxfp8_mode,
            options.kv_cache_spec, hot_experts < cfg.moe.num_experts ? static_cast<std::int32_t>(hot_experts) : -1);
        const auto plan = plan_rank_kv_pages_and_arena(
            estimate, max_slots, per_slot_local_pages, free_bytes, tp_size);
        const auto requested = options.arena_bytes_per_rank ? options.arena_bytes_per_rank : plan.arena_bytes;
        if (options.arena_bytes_per_rank && requested < compute_arena_bytes_for_pages(estimate, 1u, 1u, false)) {
            return Status::insufficient_memory("mistral5: --arena-gib is too small for the requested model, workspace and KV pages", __FILE__, __LINE__);
        }
        const auto available = free_bytes - std::min(free_bytes, plan.communication_bytes);
        if (available < eff_headroom || requested > available - eff_headroom) {
            const std::string msg = "mistral5: requested arena (" + std::to_string(requested >> 20u) +
                " MiB) + comm/headroom (" + std::to_string((plan.communication_bytes >> 20u) + (eff_headroom >> 20u)) +
                " MiB) exceeds free VRAM (" + std::to_string(free_bytes >> 20u) + " MiB) on rank " + std::to_string(r);
            return Status::insufficient_memory(msg.c_str(), __FILE__, __LINE__);
        }
        if (!options.arena_bytes_per_rank) total_local_pages = std::min(total_local_pages, plan.total_local_pages);
    }
    if (c4_cfg.active && cfg.moe.enabled) {
        for (std::uint32_t r = 0u; r < tp_size; ++r) {
            estimates[r] = estimate_rank_vram_breakdown(
                cfg, rank_tp[r], options.max_seq_len, options.max_batch_rows, options.force_bf16_kv,
                options.dcp_mode, max_slots, want_mtp, options.dcp_page_size, options.mxfp8_mode,
                options.kv_cache_spec, hot_experts < cfg.moe.num_experts ? static_cast<std::int32_t>(hot_experts) : -1);
        }
        const std::size_t arena0 = options.arena_bytes_per_rank ? options.arena_bytes_per_rank :
            compute_arena_bytes_for_pages(estimates[0], max_slots * per_slot_local_pages, total_local_pages);
        const std::size_t used0 = rank_total_bytes[0] > rank_free_bytes[0] ? (rank_total_bytes[0] - rank_free_bytes[0]) : 0u;
        const std::size_t eff_hr = c4_cfg.headroom_override_bytes > 0u ? c4_cfg.headroom_override_bytes
            : (tp_size > 1u ? kMistral5MinP2pRuntimeHeadroomBytes : kMistral5MinSingleGpuRuntimeHeadroomBytes);
        std::fprintf(stderr, "mistral5: C4 hot-slot expansion active: hot=%u/%u (headroom=%zu MiB, vram_cap=%zu MiB, rank0_arena=%zu MiB, rank0_est_vram=%zu MiB, rank0_free=%zu MiB)\n",
                     hot_experts, cfg.moe.num_experts, eff_hr >> 20u, c4_cfg.vram_cap_bytes >> 20u,
                     arena0 >> 20u, (used0 + arena0 + estimates[0].communication_bytes) >> 20u, rank_free_bytes[0] >> 20u);
    }
    auto res = std::make_unique<Residency>();
    res->config = cfg;
    res->tp_size = tp_size;
    res->max_concurrent_requests = max_slots;
    res->total_local_pages = total_local_pages;
    res->dcp_enabled = dcp0_res.value().enabled;
    res->dcp_page_size = dcp0_res.value().page_size;
    res->mxfp8_mode = options.mxfp8_mode;
    res->mxfp8_enabled = resolve_mxfp8_enabled(options.mxfp8_mode);
    res->graph_mode = options.graph_mode;
    res->mk_mode = options.mk_mode;
    res->mk_enabled = resolve_mk_enabled(options.mk_mode);
    res->mcu_mode = options.mcu_mode;
    res->mcu_enabled = mcu_v2::resolve_mistral5_mcu_env_enabled(options.mcu_mode);
    res->moe_hot_experts = hot_experts;
    res->moe_offload_enabled = cfg.moe.enabled && hot_experts < cfg.moe.num_experts;
    if (res->moe_offload_enabled) {
        res->mk_enabled = false;
        res->mcu_enabled = false;
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const unsigned t_per_rank = options.moe_cpu_threads ? options.moe_cpu_threads : std::max(1u, hw / tp_size);
        std::fprintf(stderr, "mistral5: EXL3 expert offload active: hot=%u/%u VRAM, cold=%u/%u host (%u cpu threads/rank, mk=off)\n",
                     hot_experts, cfg.moe.num_experts, cfg.moe.num_experts - hot_experts, cfg.moe.num_experts, t_per_rank);
    }
    res->dcp_p2p_peer_slots = tp_size > 2u ? tp_size : 1u;
    res->switch_topology = detect_switch_topology_4(devs);
    const auto moe_freq_profile = res->moe_offload_enabled ? load_moe_freq_profile(cfg.moe.num_experts) : std::vector<std::vector<std::uint64_t>>{};
    res->ranks.resize(tp_size);
    res->p2p_comm_bufs.resize(tp_size, nullptr);
    res->p2p_hier_bufs.resize(tp_size, nullptr);
    res->p2p_signal_flags.resize(tp_size, nullptr);
    res->p2p_epoch_counters.resize(tp_size, nullptr);
    res->host_reduce_staging.resize(tp_size, nullptr);
    res->host_top_p_staging.resize(tp_size, nullptr);
    if (res->dcp_enabled) {
        res->dcp_p2p_q_bufs.resize(tp_size, nullptr);
        res->dcp_p2p_o_bufs.resize(tp_size, nullptr);
        res->dcp_p2p_lse_bufs.resize(tp_size, nullptr);
        res->dcp_p2p_topk_scores.resize(tp_size, nullptr);
        res->dcp_p2p_topk_pos.resize(tp_size, nullptr);
        res->dcp_p2p_topk_counts.resize(tp_size, nullptr);
        res->dcp_host_q_staging.resize(tp_size, nullptr);
        res->dcp_host_o_staging.resize(tp_size, nullptr);
        res->dcp_host_lse_staging.resize(tp_size, nullptr);
        res->dcp_host_topk_scores.resize(tp_size, nullptr);
        res->dcp_host_topk_pos.resize(tp_size, nullptr);
        res->dcp_host_topk_counts.resize(tp_size, nullptr);
        res->dcp_host_owned_slots.resize(tp_size, nullptr);
        res->dcp_host_owned_counts.resize(tp_size, nullptr);
    }

    bool peer_memory_ready = true;
    auto alloc_inbox = [&](void** ptr, std::size_t bytes) {
        if (tp_size > 1u && peer_memory_ready) {
            if (hipExtMallocWithFlags(ptr, bytes, hipDeviceMallocFinegrained) == hipSuccess) {
                return hipSuccess;
            }
            (void)hipGetLastError();
            peer_memory_ready = false;
        }
        return hipMalloc(ptr, bytes);
    };

    std::vector<std::unique_ptr<gpu::GpuArena>> rank_arenas(tp_size);
    while (true) {
        Status alloc_err = Status::make_ok();
        std::uint32_t failed_rank = 0u;
        for (std::uint32_t r = 0u; r < tp_size; ++r) {
            auto dev_guard = gpu::ScopedDevice::create(devs[r]);
            if (!dev_guard.ok()) { alloc_err = dev_guard.status(); failed_rank = r; break; }
            const std::size_t arena_bytes = options.arena_bytes_per_rank ? options.arena_bytes_per_rank :
                compute_arena_bytes_for_pages(estimates[r], max_slots * per_slot_local_pages, total_local_pages);
            auto arena_res = gpu::GpuArena::create(devs[r], arena_bytes);
            if (!arena_res.ok()) { alloc_err = arena_res.status(); failed_rank = r; break; }
            rank_arenas[r] = std::make_unique<gpu::GpuArena>(arena_res.release());
        }
        if (alloc_err.ok()) break;
        for (auto& a : rank_arenas) a.reset();
        if (!c4_cfg.active || options.arena_bytes_per_rank || !cfg.moe.enabled || hot_experts == 0u) {
            return alloc_err;
        }
        const std::uint32_t prev_hot = hot_experts;
        hot_experts = hot_experts > 4u ? (hot_experts - 4u) : 0u;
        std::fprintf(stderr,
                     "mistral5: WARNING C4 GpuArena OOM on rank %u at hot=%u (%s); stepping down to hot=%u\n",
                     failed_rank, prev_hot, alloc_err.message().c_str(), hot_experts);
        total_local_pages = max_slots * per_slot_local_pages;
        for (std::uint32_t r = 0u; r < tp_size; ++r) {
            estimates[r] = estimate_rank_vram_breakdown(
                cfg, rank_tp[r], options.max_seq_len, options.max_batch_rows,
                options.force_bf16_kv, options.dcp_mode, max_slots, want_mtp,
                options.dcp_page_size, options.mxfp8_mode, options.kv_cache_spec,
                hot_experts < cfg.moe.num_experts ? static_cast<std::int32_t>(hot_experts) : -1);
            const auto plan = plan_rank_kv_pages_and_arena(
                estimates[r], max_slots, per_slot_local_pages, rank_free_bytes[r], tp_size);
            total_local_pages = std::min(total_local_pages, plan.total_local_pages);
        }
        res->total_local_pages = total_local_pages;
        res->moe_hot_experts = hot_experts;
        res->moe_offload_enabled = cfg.moe.enabled && hot_experts < cfg.moe.num_experts;
    }

    // Queue 145: Topology-aware MoE core isolation, startup contention guard, and unified decode_split resolution.
    std::vector<std::vector<int>> moe_rank_pins(tp_size);
    std::vector<int> moe_non_moe_cpus;
    unsigned moe_t_per_rank = 1u;
    bool moe_ccd_pin = false;
    if (res->moe_offload_enabled) {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const auto topo = cpu_moe::detect_cpu_topology();
        const unsigned phys_cores = static_cast<unsigned>(topo.physical_cores.size());
        moe_t_per_rank = options.moe_cpu_threads ? options.moe_cpu_threads : std::max(1u, hw / tp_size);
        moe_ccd_pin = (tp_size == 2u && phys_cores >= 2u);
        if (const char* pin_env = std::getenv("SHELF_CPU_MOE_CCD_PIN")) {
            moe_ccd_pin = (std::strcmp(pin_env, "0") != 0);
        }
        if (const char* tr_env = std::getenv("SHELF_CPU_MOE_THREADS_PER_RANK")) {
            const long v = std::strtol(tr_env, nullptr, 10);
            if (v >= 1 && v <= 16) moe_t_per_rank = static_cast<unsigned>(v);
        } else if (moe_ccd_pin && !options.moe_cpu_threads) {
            moe_t_per_rank = std::min(4u, std::max(1u, phys_cores / tp_size));
        }
        bool topology_ok = false;
        std::set<int> moe_cpu_and_sibs;
        if (moe_ccd_pin && tp_size == 2u) {
            const unsigned n_pin = std::min(moe_t_per_rank, 7u);
            if (topo.l3_domains.size() >= 2u && topo.l3_domains[0].size() >= n_pin && topo.l3_domains[1].size() >= n_pin) {
                for (std::uint32_t rk = 0u; rk < 2u; ++rk) {
                    for (unsigned ci = 0u; ci < n_pin; ++ci) {
                        const auto& core = topo.l3_domains[rk][ci];
                        moe_rank_pins[rk].push_back(core.primary_cpu);
                        for (int sc : core.siblings) moe_cpu_and_sibs.insert(sc);
                    }
                }
                moe_t_per_rank = n_pin;
                topology_ok = true;
            } else if (topo.physical_cores.size() >= 2u * n_pin) {
                for (std::uint32_t rk = 0u; rk < 2u; ++rk) {
                    for (unsigned ci = 0u; ci < n_pin; ++ci) {
                        const auto& core = topo.physical_cores[rk * n_pin + ci];
                        moe_rank_pins[rk].push_back(core.primary_cpu);
                        for (int sc : core.siblings) moe_cpu_and_sibs.insert(sc);
                    }
                }
                moe_t_per_rank = n_pin;
                topology_ok = true;
            } else if (topo.physical_cores.size() >= 2u) {
                const unsigned adapted = std::min(n_pin, static_cast<unsigned>(topo.physical_cores.size() / 2u));
                for (std::uint32_t rk = 0u; rk < 2u; ++rk) {
                    for (unsigned ci = 0u; ci < adapted; ++ci) {
                        const auto& core = topo.physical_cores[rk * adapted + ci];
                        moe_rank_pins[rk].push_back(core.primary_cpu);
                        for (int sc : core.siblings) moe_cpu_and_sibs.insert(sc);
                    }
                }
                moe_t_per_rank = adapted;
                topology_ok = true;
            } else {
                moe_t_per_rank = std::max(1u, std::min(moe_t_per_rank, std::max(1u, hw / tp_size)));
                topology_ok = false;
            }
        } else if (tp_size == 1u && !topo.physical_cores.empty()) {
            const unsigned n_pin = std::min(moe_t_per_rank, static_cast<unsigned>(topo.physical_cores.size()));
            for (unsigned ci = 0u; ci < n_pin; ++ci) {
                const auto& core = topo.physical_cores[ci];
                moe_rank_pins[0].push_back(core.primary_cpu);
                for (int sc : core.siblings) moe_cpu_and_sibs.insert(sc);
            }
            moe_t_per_rank = n_pin;
            topology_ok = true;
        } else {
            moe_t_per_rank = std::max(1u, std::min(moe_t_per_rank, std::max(1u, hw / tp_size)));
            topology_ok = !topo.physical_cores.empty();
        }
        for (int c : topo.allowed_cpus) {
            if (moe_cpu_and_sibs.find(c) == moe_cpu_and_sibs.end())
                moe_non_moe_cpus.push_back(c);
        }
        const char* dc_env = std::getenv("SHELF_MISTRAL5_DECODE_SPLIT");
        const char* isa_env = std::getenv("SHELF_CPU_MOE_ISA");
        const bool has_avx512 = cpu_moe::has_avx512_isa();
        const bool is_auto = (!dc_env || !*dc_env || std::strcmp(dc_env, "auto") == 0);
        const bool isa_forced_avx2 = (isa_env && std::strcmp(isa_env, "avx2") == 0);
        bool contention_detected = false;
        if (is_auto && has_avx512 && !isa_forced_avx2 && !moe_cpu_and_sibs.empty()) {
            std::vector<int> check_cpus(moe_cpu_and_sibs.begin(), moe_cpu_and_sibs.end());
            const auto busy = cpu_moe::measure_cpus_busy_pct(check_cpus, 100u);
            if (busy.ok && busy.max_busy_pct >= 40.0) {
                contention_detected = true;
                std::fprintf(stderr,
                             "mistral5: cpu_moe contention guard triggered at startup (max_busy=%.1f%% on cpu%d >= 40.0%%), falling back to gpu\n",
                             busy.max_busy_pct, busy.busiest_cpu);
            }
        }
        cpu_moe::DecodeSplitConfig dscfg{dc_env, isa_env, has_avx512, phys_cores, topology_ok, contention_detected};
        const auto dec = cpu_moe::resolve_decode_split_mode(dscfg);
        res->decode_split_mode = dec.mode;
        res->decode_split_reason = dec.reason;
        std::fprintf(stderr,
                     "mistral5: decode_split resolved to %s (reason=%s, avx512=%d, hw_threads=%u, phys_cores=%u, l3_domains=%zu, topology_ok=%d, contention=%d, warn_env=%d)\n",
                     dec.mode == 0 ? "cpu" : "gpu", dec.reason, has_avx512 ? 1 : 0, hw,
                     phys_cores, topo.l3_domains.size(),
                     topology_ok ? 1 : 0, contention_detected ? 1 : 0, dec.warn_env ? 1 : 0);
        if (dec.mode == 0 && dec.warn_env) {
            std::fprintf(stderr,
                         "mistral5: WARNING: decode_split=cpu auto-enabled on low-core or unknown-topology host "
                         "(phys_cores=%u, topology_ok=%d; recommended >=12 physical cores with dedicated MoE cores). "
                         "Set SHELF_MISTRAL5_DECODE_SPLIT=gpu to disable if latency degrades.\n",
                         phys_cores, topology_ok ? 1 : 0);
        }
    }
    std::vector<std::vector<std::vector<std::int32_t>>> rank_layer_slot_maps(tp_size);
    for (std::uint32_t r = 0u; r < tp_size; ++r) {
        const auto& tp = rank_tp[r];
        const auto& dcp = rank_dcp[r];
        auto dev_guard = gpu::ScopedDevice::create(devs[r]);
        if (!dev_guard.ok()) return dev_guard.status();

        RankResidency& rr = res->ranks[r];
        rr.device_id = devs[r];
        rr.tp_rank = r;
        rr.tp = tp;
        rr.dcp = dcp;
        rr.arena = std::move(rank_arenas[r]);
        const hipError_t st_err = hipStreamCreateWithFlags(&rr.stream, hipStreamNonBlocking);
        if (st_err != hipSuccess) {
            (void)res->shutdown();
            return Status::hip_error("mistral5: hipStreamCreateWithFlags failed",
                                     hipGetErrorString(st_err), __FILE__, __LINE__);
        }
        const hipError_t aux_err = hipStreamCreateWithFlags(&rr.aux_stream, hipStreamNonBlocking);
        if (aux_err != hipSuccess) {
            (void)res->shutdown();
            return Status::hip_error("mistral5: aux hipStreamCreateWithFlags failed",
                                     hipGetErrorString(aux_err), __FILE__, __LINE__);
        }
        const hipError_t ev1_err = hipEventCreateWithFlags(&rr.aux_start_ev, hipEventDisableTiming);
        const hipError_t ev2_err = (ev1_err == hipSuccess)
            ? hipEventCreateWithFlags(&rr.aux_done_ev, hipEventDisableTiming)
            : ev1_err;
        if (ev2_err != hipSuccess) {
            (void)res->shutdown();
            return Status::hip_error("mistral5: aux hipEventCreateWithFlags failed",
                                     hipGetErrorString(ev2_err), __FILE__, __LINE__);
        }

        const auto desc_err = hipEventCreateWithFlags(&rr.descriptor_uploaded, hipEventDisableTiming);
        if (desc_err != hipSuccess) {
            return Status::hip_error("mistral5: descriptor event", hipGetErrorString(desc_err), __FILE__, __LINE__);
        }

        LoadCheckpointOptions load_opts{};
        load_opts.tp_size = tp_size;
        load_opts.tp_rank = r;
        load_opts.build_native_mxfp4 = true;
        load_opts.retain_canonical_mxfp4 = false;
        load_opts.validate_qscales = options.validate_qscales && (r == 0u);
        load_opts.load_mtp = options.enable_mtp;
        load_opts.mxfp8_mode = options.mxfp8_mode;

        auto ckpt_res = load_rank_checkpoint(model_dir, load_opts);
        if (!ckpt_res.ok()) {
            (void)res->shutdown();
            return ckpt_res.status();
        }
        const RankCheckpoint& ckpt = ckpt_res.value();
        if (r == 0u) {
            res->config = ckpt.config;
            res->load_stats = ckpt.stats;
            res->mtp_loaded = ckpt.mtp.loaded;
        }

        std::uint64_t& wbytes = rr.weights.total_weight_bytes;
        std::uint32_t moe_layer_ord = 0u;
        std::vector<std::uint32_t> layer_hot_budget;
        if (res->moe_offload_enabled && !moe_freq_profile.empty()) {
            const char* nu_env = std::getenv("SHELF_MISTRAL5_MOE_NONUNIFORM");
            if (!nu_env || std::strcmp(nu_env, "0") != 0) {
                std::uint32_t main_moe_layers = 0u;
                for (const auto& hb : ckpt.blocks) {
                    if (hb.spec.ffn == FfnKind::LatentMoE || hb.spec.ffn == FfnKind::LatentShortcutMoE) ++main_moe_layers;
                }
                std::uint32_t total_moe_layers = main_moe_layers;
                if (want_mtp) {
                    for (const auto& hml : ckpt.mtp.layers) {
                        if (hml.is_moe) ++total_moe_layers;
                    }
                }
                std::uint32_t floor_hot = 64u;
                if (const char* fl_env = std::getenv("SHELF_MISTRAL5_MOE_FLOOR")) {
                    const long v = std::strtol(fl_env, nullptr, 10);
                    if (v >= 0 && v <= static_cast<long>(hot_experts)) floor_hot = static_cast<std::uint32_t>(v);
                }
                layer_hot_budget = compute_nonuniform_hot_budget(
                    moe_freq_profile, main_moe_layers, total_moe_layers, cfg.moe.num_experts, hot_experts, floor_hot);
                if (r == 0u) {
                    std::uint32_t sum_h = 0u, mn = cfg.moe.num_experts, mx = 0u;
                    for (std::uint32_t h : layer_hot_budget) { sum_h += h; mn = std::min(mn, h); mx = std::max(mx, h); }
                    std::fprintf(stderr, "mistral5: non-uniform hot allocation enabled (floor=%u, total=%u/%u, min=%u, max=%u, MTP=%u):",
                                 floor_hot, sum_h, total_moe_layers * cfg.moe.num_experts, mn, mx,
                                 total_moe_layers > main_moe_layers ? layer_hot_budget[main_moe_layers] : 0u);
                    for (std::size_t i = 0u; i < layer_hot_budget.size(); ++i) {
                        std::fprintf(stderr, " %u", layer_hot_budget[i]);
                    }
                    std::fprintf(stderr, "\n");
                }
            }
        }
        if (res->moe_offload_enabled) {
            std::vector<int> pinned_cpus = moe_rank_pins[r];
            const int coord_cpu = pinned_cpus.empty() ? -1 : pinned_cpus.front();
            const unsigned t_per_rank = pinned_cpus.empty() ? moe_t_per_rank : static_cast<unsigned>(pinned_cpus.size());
            rr.cpu_moe = std::make_unique<execution::CpuMoe>(t_per_rank, std::move(pinned_cpus), coord_cpu);
            Status cst = rr.cpu_moe->initialize(cfg.moe.expert_latent_dim);
            if (!cst.ok()) { (void)res->shutdown(); return cst; }
            rr.cpu_moe->warm_up();
            std::fprintf(stderr, "mistral5: rank %u cpu_moe initialized (isa=%s, threads=%u, ccd_pin=%s, coord_cpu=%d)\n",
                         r, rr.cpu_moe->isa_name(), t_per_rank, (moe_ccd_pin && coord_cpu >= 0) ? "on" : "off", coord_cpu);
            std::vector<std::int32_t> slot_map(cfg.moe.num_experts);
            for (std::uint32_t e = 0u; e < cfg.moe.num_experts; ++e) {
                slot_map[e] = e < hot_experts ? static_cast<std::int32_t>(e)
                                              : -static_cast<std::int32_t>(e - hot_experts) - 1;
            }
            void* p_sm = nullptr;
            cst = upload_buffer(*rr.arena, rr.stream, slot_map.data(), slot_map.size() * sizeof(std::int32_t), p_sm);
            if (!cst.ok()) { (void)res->shutdown(); return cst; }
            rr.moe_slot_map_dev = static_cast<std::int32_t*>(p_sm);
            wbytes += slot_map.size() * sizeof(std::int32_t);
            if (r == 0u) {
                std::uint32_t total_moe_layers = 0u;
                for (const auto& hb : ckpt.blocks) {
                    if (hb.spec.ffn == FfnKind::LatentMoE || hb.spec.ffn == FfnKind::LatentShortcutMoE) ++total_moe_layers;
                }
                if (want_mtp) {
                    for (const auto& hml : ckpt.mtp.layers) {
                        if (hml.is_moe) ++total_moe_layers;
                    }
                }
                const char* dump_env = std::getenv("SHELF_MISTRAL5_MOE_PROFILE_DUMP");
                if (dump_env && *dump_env && total_moe_layers > 0u) {
                    const std::size_t cbytes = static_cast<std::size_t>(total_moe_layers) * cfg.moe.num_experts * sizeof(std::uint64_t);
                    const hipError_t m_err = hipMalloc(&rr.moe_profile_counts_dev, cbytes);
                    const hipError_t z_err = (m_err == hipSuccess)
                        ? hipMemset(rr.moe_profile_counts_dev, 0, cbytes)
                        : m_err;
                    if (m_err == hipSuccess && z_err == hipSuccess) {
                        rr.moe_profile_layers = total_moe_layers;
                        rr.moe_profile_experts = cfg.moe.num_experts;
                        rr.moe_profile_dump_path = dump_env;
                        std::fprintf(stderr, "mistral5: routing profile dump enabled -> %s (%u layers x %u experts)\n",
                                     dump_env, total_moe_layers, cfg.moe.num_experts);
                    } else {
                        if (rr.moe_profile_counts_dev != nullptr) {
                            (void)hipFree(rr.moe_profile_counts_dev);
                            rr.moe_profile_counts_dev = nullptr;
                        }
                        std::fprintf(stderr, "mistral5: WARNING failed to allocate/zero moe_profile_counts_dev (%zu bytes): %s\n",
                                     cbytes, hipGetErrorString(z_err));
                    }
                }
                const char* stats_env = std::getenv("SHELF_MISTRAL5_MOE_STATS");
                if (stats_env && std::strcmp(stats_env, "1") == 0) {
                    const hipError_t m_err = hipMalloc(&rr.moe_stats_dev, sizeof(MoeRuntimeStats));
                    const hipError_t z_err = (m_err == hipSuccess)
                        ? hipMemset(rr.moe_stats_dev, 0, sizeof(MoeRuntimeStats))
                        : m_err;
                    if (m_err == hipSuccess && z_err == hipSuccess) {
                        std::fprintf(stderr, "mistral5: routing hit/cold stats enabled\n");
                    } else {
                        if (rr.moe_stats_dev != nullptr) {
                            (void)hipFree(rr.moe_stats_dev);
                            rr.moe_stats_dev = nullptr;
                        }
                        std::fprintf(stderr, "mistral5: WARNING failed to allocate/zero moe_stats_dev: %s\n",
                                     hipGetErrorString(z_err));
                    }
                }
            }
        }
        Status st = upload_matrix(*rr.arena, rr.stream, ckpt.tok_embeddings, rr.weights.tok_embeddings, wbytes);
        if (!st.ok()) { (void)res->shutdown(); return st; }
        st = upload_vector(*rr.arena, rr.stream, ckpt.final_norm, rr.weights.final_norm, wbytes);
        if (!st.ok()) { (void)res->shutdown(); return st; }
        if (cfg.wide_residual.enabled) {
            st = upload_vector(*rr.arena, rr.stream, ckpt.wide_readout_logit, rr.weights.wide_readout_logit, wbytes);
            if (!st.ok()) { (void)res->shutdown(); return st; }
        }
        st = upload_matrix(*rr.arena, rr.stream, ckpt.output_weight, rr.weights.output_weight, wbytes);
        if (!st.ok()) { (void)res->shutdown(); return st; }

        rr.weights.blocks.resize(ckpt.blocks.size());
        for (std::size_t bi = 0u; bi < ckpt.blocks.size(); ++bi) {
            const auto& hb = ckpt.blocks[bi];
            auto& db = rr.weights.blocks[bi];
            db.spec = hb.spec;
            if (hb.spec.mixer == MixerKind::Gdp) {
                st = upload_vector(*rr.arena, rr.stream, hb.gdp.attention_norm, db.gdp.attention_norm, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                if (cfg.wide_residual.enabled) {
                    st = upload_wide_conn(*rr.arena, rr.stream, hb.gdp.connection, db.gdp.connection, wbytes);
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.wq, db.gdp.wq, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.wk, db.gdp.wk, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.wv, db.gdp.wv, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.wo, db.gdp.wo, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.wo_gate, db.gdp.wo_gate, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.w_beta, db.gdp.w_beta, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.w_decay, db.gdp.w_decay, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.q_conv1d, db.gdp.q_conv1d, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.k_conv1d, db.gdp.k_conv1d, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.gdp.v_conv1d, db.gdp.v_conv1d, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_vector(*rr.arena, rr.stream, hb.gdp.a_log, db.gdp.a_log, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_vector(*rr.arena, rr.stream, hb.gdp.dt_bias, db.gdp.dt_bias, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_vector(*rr.arena, rr.stream, hb.gdp.o_norm, db.gdp.o_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
            } else if (hb.spec.mixer == MixerKind::SparseMqa) {
                st = upload_vector(*rr.arena, rr.stream, hb.attn.attention_norm, db.attn.attention_norm, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                if (cfg.wide_residual.enabled) {
                    st = upload_wide_conn(*rr.arena, rr.stream, hb.attn.connection, db.attn.connection, wbytes);
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                st = upload_matrix(*rr.arena, rr.stream, hb.attn.wq, db.attn.wq, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.attn.wk, db.attn.wk, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.attn.wv, db.attn.wv, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.attn.wo, db.attn.wo, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                db.attn.has_indexer = hb.attn.has_indexer;
                if (hb.attn.has_indexer) {
                    st = upload_vector(*rr.arena, rr.stream, hb.attn.indexer.q_input_norm_weight, db.attn.indexer.q_input_norm_weight, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_vector(*rr.arena, rr.stream, hb.attn.indexer.q_input_norm_bias, db.attn.indexer.q_input_norm_bias, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hb.attn.indexer.wq_b, db.attn.indexer.wq_b, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hb.attn.indexer.wk, db.attn.indexer.wk, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_vector(*rr.arena, rr.stream, hb.attn.indexer.k_norm_weight, db.attn.indexer.k_norm_weight, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_vector(*rr.arena, rr.stream, hb.attn.indexer.k_norm_bias, db.attn.indexer.k_norm_bias, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hb.attn.indexer.weights_proj, db.attn.indexer.weights_proj, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }
            }

            if (hb.spec.ffn == FfnKind::Dense) {
                st = upload_vector(*rr.arena, rr.stream, hb.dense_ffn.ffn_norm, db.dense_ffn.ffn_norm, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                if (cfg.wide_residual.enabled) {
                    st = upload_wide_conn(*rr.arena, rr.stream, hb.dense_ffn.connection, db.dense_ffn.connection, wbytes);
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                st = upload_matrix(*rr.arena, rr.stream, hb.dense_ffn.w1, db.dense_ffn.w1, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.dense_ffn.w2, db.dense_ffn.w2, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
            } else if (hb.spec.ffn == FfnKind::LatentMoE || hb.spec.ffn == FfnKind::LatentShortcutMoE) {
                st = upload_vector(*rr.arena, rr.stream, hb.moe.ffn_norm, db.moe.ffn_norm, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                if (cfg.wide_residual.enabled) {
                    st = upload_wide_conn(*rr.arena, rr.stream, hb.moe.connection, db.moe.connection, wbytes);
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                db.moe.has_shortcut = hb.moe.has_shortcut;
                if (hb.moe.has_shortcut) {
                    if (cfg.wide_residual.enabled) {
                        st = upload_vector(*rr.arena, rr.stream, hb.moe.shortcut_reader_logit, db.moe.shortcut_reader_logit, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    }
                    st = upload_vector(*rr.arena, rr.stream, hb.moe.shortcut_pre_norm, db.moe.shortcut_pre_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                st = upload_matrix(*rr.arena, rr.stream, hb.moe.gate, db.moe.gate, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                if (cfg.moe.use_load_balancing_bias) {
                    st = upload_vector(*rr.arena, rr.stream, hb.moe.router_biases, db.moe.router_biases, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                st = upload_matrix(*rr.arena, rr.stream, hb.moe.down_proj, db.moe.down_proj, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                if (cfg.moe.expert_latent_rms_norm) {
                    st = upload_vector(*rr.arena, rr.stream, hb.moe.latent_norm, db.moe.latent_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }
                st = upload_matrix(*rr.arena, rr.stream, hb.moe.up_proj, db.moe.up_proj, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.moe.shared_w1, db.moe.shared_w1, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hb.moe.shared_w2, db.moe.shared_w2, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                db.moe.routed.format = hb.moe.routed.format;
                if (hb.moe.routed.format == RoutedExpertFormat::Exl3Int8) {
                    if (res->moe_offload_enabled) {
                        const std::vector<std::uint64_t>* frow = (moe_layer_ord < moe_freq_profile.size()) ? &moe_freq_profile[moe_layer_ord] : nullptr;
                        std::vector<std::uint32_t> hot_order, cold_order;
                        std::vector<std::int32_t> l_slot_map;
                        const std::uint32_t layer_hot = (moe_layer_ord < layer_hot_budget.size()) ? layer_hot_budget[moe_layer_ord] : hot_experts;
                        build_layer_slot_partition(cfg.moe.num_experts, layer_hot, frow, hot_order, cold_order, l_slot_map);
                        rank_layer_slot_maps[r].push_back(l_slot_map);
                        st = upload_exl3_plane_slice(*rr.arena, rr.stream, hb.moe.routed.w1_exl3, hot_order, db.moe.routed.w1_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                        st = upload_exl3_plane_slice(*rr.arena, rr.stream, hb.moe.routed.w2_exl3, hot_order, db.moe.routed.w2_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                        st = build_host_cold_exl3(hb.moe.routed.w1_exl3, hb.moe.routed.w2_exl3, layer_hot, cold_order, l_slot_map, moe_layer_ord, rr, wbytes, cfg.squared_relu_tanh_clamp_scale, db.moe.routed); if (!st.ok()) { (void)res->shutdown(); return st; }
                        ++moe_layer_ord;
                    } else {
                        st = upload_exl3_plane(*rr.arena, rr.stream, hb.moe.routed.w1_exl3, db.moe.routed.w1_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                        st = upload_exl3_plane(*rr.arena, rr.stream, hb.moe.routed.w2_exl3, db.moe.routed.w2_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    }
                } else {
                    st = upload_mxfp4_plane(*rr.arena, rr.stream, hb.moe.routed.w1_mxfp4, db.moe.routed.w1_mxfp4, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_mxfp4_plane(*rr.arena, rr.stream, hb.moe.routed.w2_mxfp4, db.moe.routed.w2_mxfp4, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }
            }
        }

        if (ckpt.mtp.loaded) {
            const std::uint64_t before_mtp = wbytes;
            rr.weights.mtp.loaded = true;
            rr.weights.mtp.use_megatron_norm = ckpt.mtp.use_megatron_norm;
            if (ckpt.mtp.use_megatron_norm) {
                st = upload_vector(*rr.arena, rr.stream, ckpt.mtp.norm_e, rr.weights.mtp.norm_e, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_vector(*rr.arena, rr.stream, ckpt.mtp.norm_h, rr.weights.mtp.norm_h, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
            }
            st = upload_matrix(*rr.arena, rr.stream, ckpt.mtp.linear, rr.weights.mtp.linear, wbytes);
            if (!st.ok()) { (void)res->shutdown(); return st; }
            st = upload_vector(*rr.arena, rr.stream, ckpt.mtp.norm, rr.weights.mtp.norm, wbytes);
            if (!st.ok()) { (void)res->shutdown(); return st; }

            rr.weights.mtp.layers.resize(ckpt.mtp.layers.size());
            for (std::size_t mi = 0u; mi < ckpt.mtp.layers.size(); ++mi) {
                const auto& hml = ckpt.mtp.layers[mi];
                auto& dml = rr.weights.mtp.layers[mi];
                dml.layer_index = hml.layer_index;
                dml.is_moe = hml.is_moe;
                dml.has_shortcut = hml.has_shortcut;

                st = upload_vector(*rr.arena, rr.stream, hml.attn.attention_norm, dml.attn.attention_norm, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hml.attn.wq, dml.attn.wq, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hml.attn.wk, dml.attn.wk, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hml.attn.wv, dml.attn.wv, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                st = upload_matrix(*rr.arena, rr.stream, hml.attn.wo, dml.attn.wo, wbytes);
                if (!st.ok()) { (void)res->shutdown(); return st; }
                dml.attn.has_indexer = hml.attn.has_indexer;
                if (hml.attn.has_indexer) {
                    st = upload_vector(*rr.arena, rr.stream, hml.attn.indexer.q_input_norm_weight, dml.attn.indexer.q_input_norm_weight, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_vector(*rr.arena, rr.stream, hml.attn.indexer.q_input_norm_bias, dml.attn.indexer.q_input_norm_bias, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.attn.indexer.wq_b, dml.attn.indexer.wq_b, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.attn.indexer.wk, dml.attn.indexer.wk, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_vector(*rr.arena, rr.stream, hml.attn.indexer.k_norm_weight, dml.attn.indexer.k_norm_weight, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_vector(*rr.arena, rr.stream, hml.attn.indexer.k_norm_bias, dml.attn.indexer.k_norm_bias, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.attn.indexer.weights_proj, dml.attn.indexer.weights_proj, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }

                if (hml.is_moe) {
                    st = upload_vector(*rr.arena, rr.stream, hml.moe.ffn_norm, dml.moe.ffn_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    dml.moe.has_shortcut = hml.moe.has_shortcut;
                    if (hml.moe.has_shortcut) {
                        st = upload_vector(*rr.arena, rr.stream, hml.moe.shortcut_pre_norm, dml.moe.shortcut_pre_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    }
                    st = upload_matrix(*rr.arena, rr.stream, hml.moe.gate, dml.moe.gate, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    if (cfg.moe.use_load_balancing_bias) {
                        st = upload_vector(*rr.arena, rr.stream, hml.moe.router_biases, dml.moe.router_biases, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    }
                    st = upload_matrix(*rr.arena, rr.stream, hml.moe.down_proj, dml.moe.down_proj, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    if (cfg.moe.expert_latent_rms_norm) {
                        st = upload_vector(*rr.arena, rr.stream, hml.moe.latent_norm, dml.moe.latent_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    }
                    st = upload_matrix(*rr.arena, rr.stream, hml.moe.up_proj, dml.moe.up_proj, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.moe.shared_w1, dml.moe.shared_w1, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.moe.shared_w2, dml.moe.shared_w2, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    dml.moe.routed.format = hml.moe.routed.format;
                    if (hml.moe.routed.format == RoutedExpertFormat::Exl3Int8) {
                        if (res->moe_offload_enabled) {
                            const std::vector<std::uint64_t>* frow = (moe_layer_ord < moe_freq_profile.size()) ? &moe_freq_profile[moe_layer_ord] : nullptr;
                            std::vector<std::uint32_t> hot_order, cold_order;
                            std::vector<std::int32_t> l_slot_map;
                            const std::uint32_t layer_hot = (moe_layer_ord < layer_hot_budget.size()) ? layer_hot_budget[moe_layer_ord] : hot_experts;
                            build_layer_slot_partition(cfg.moe.num_experts, layer_hot, frow, hot_order, cold_order, l_slot_map);
                            rank_layer_slot_maps[r].push_back(l_slot_map);
                            st = upload_exl3_plane_slice(*rr.arena, rr.stream, hml.moe.routed.w1_exl3, hot_order, dml.moe.routed.w1_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                            st = upload_exl3_plane_slice(*rr.arena, rr.stream, hml.moe.routed.w2_exl3, hot_order, dml.moe.routed.w2_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                            st = build_host_cold_exl3(hml.moe.routed.w1_exl3, hml.moe.routed.w2_exl3, layer_hot, cold_order, l_slot_map, moe_layer_ord, rr, wbytes, cfg.squared_relu_tanh_clamp_scale, dml.moe.routed); if (!st.ok()) { (void)res->shutdown(); return st; }
                            ++moe_layer_ord;
                        } else {
                            st = upload_exl3_plane(*rr.arena, rr.stream, hml.moe.routed.w1_exl3, dml.moe.routed.w1_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                            st = upload_exl3_plane(*rr.arena, rr.stream, hml.moe.routed.w2_exl3, dml.moe.routed.w2_exl3, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                        }
                    } else {
                        st = upload_mxfp4_plane(*rr.arena, rr.stream, hml.moe.routed.w1_mxfp4, dml.moe.routed.w1_mxfp4, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                        st = upload_mxfp4_plane(*rr.arena, rr.stream, hml.moe.routed.w2_mxfp4, dml.moe.routed.w2_mxfp4, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    }
                } else {
                    st = upload_vector(*rr.arena, rr.stream, hml.dense_ffn.ffn_norm, dml.dense_ffn.ffn_norm, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.dense_ffn.w1, dml.dense_ffn.w1, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                    st = upload_matrix(*rr.arena, rr.stream, hml.dense_ffn.w2, dml.dense_ffn.w2, wbytes); if (!st.ok()) { (void)res->shutdown(); return st; }
                }
            }
            rr.weights.mtp_weight_bytes = wbytes - before_mtp;
        }

        const bool mtp_active = ckpt.mtp.loaded;
        st = allocate_state_pool(
            ckpt.config, tp, dcp, *rr.arena, rr.stream, max_slots, total_local_pages,
            main_kv_fmt, mtp_kv_fmt, mtp_active, rr.state);
        if (!st.ok()) { (void)res->shutdown(); return st; }
        rr.host_page_table.assign(
            static_cast<std::size_t>(rr.state.max_slots) * rr.state.max_local_pages_per_slot, -1);
        st = allocate_workspace(
            ckpt.config, tp, dcp, *rr.arena, options.max_batch_rows,
            res->mxfp8_enabled || (ckpt.stats.mxfp8_matrices_loaded > 0u), mtp_active, max_slots, rr.ws);
        if (!st.ok()) { (void)res->shutdown(); return st; }
        const hipError_t clear = hipMemsetAsync(rr.ws.batch_argmax, 0, sizeof(BatchArgmax), rr.stream);
        if (clear != hipSuccess) {
            (void)res->shutdown();
            return Status::hip_error("mistral5: clear batch argmax", hipGetErrorString(clear), __FILE__, __LINE__);
        }
        if (rr.ws.exl3_decode_ctl != nullptr && rr.ws.exl3_decode_ctl_words > 0u) {
            const hipError_t ctl_err = hipMemsetAsync(
                rr.ws.exl3_decode_ctl, 0,
                static_cast<std::size_t>(rr.ws.exl3_decode_ctl_words) * sizeof(std::uint32_t),
                rr.stream);
            if (ctl_err != hipSuccess) {
                (void)res->shutdown();
                return Status::hip_error("mistral5: zero exl3_decode_ctl failed",
                                         hipGetErrorString(ctl_err), __FILE__, __LINE__);
            }
        }

        {
            void* tp_hp = nullptr;
            const hipError_t tp_herr = hipHostMalloc(
                &tp_hp, kMistral5TopPHostStagingBytes, hipHostMallocDefault);
            if (tp_herr != hipSuccess) {
                (void)res->shutdown();
                return Status::hip_error("mistral5: hipHostMalloc top_p staging failed",
                                         hipGetErrorString(tp_herr), __FILE__, __LINE__);
            }
            res->host_top_p_staging[r] = tp_hp;
        }

        if (tp_size > 1u) {
            const std::size_t stage_elems =
                align_up(static_cast<std::size_t>(options.max_batch_rows) *
                             std::max<std::size_t>(cfg.dim, cfg.moe.expert_latent_dim),
                         16u);
            res->p2p_comm_slot_elems = stage_elems;
            const std::size_t ring_bytes =
                stage_elems * kMistral5P2pRingSlots * sizeof(bf16_t);
            void* p2p_ptr = nullptr;
            const hipError_t perr = alloc_inbox(&p2p_ptr, ring_bytes);
            if (perr != hipSuccess) {
                (void)res->shutdown();
                return Status::hip_error("mistral5: hipMalloc p2p_comm_buf failed",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
            res->p2p_comm_bufs[r] = static_cast<bf16_t*>(p2p_ptr);

            void* hier_ptr = nullptr;
            const hipError_t herr_dev = alloc_inbox(&hier_ptr, ring_bytes);
            if (herr_dev != hipSuccess) {
                (void)res->shutdown();
                return Status::hip_error("mistral5: hipMalloc p2p_hier_buf failed",
                                         hipGetErrorString(herr_dev), __FILE__, __LINE__);
            }
            res->p2p_hier_bufs[r] = static_cast<bf16_t*>(hier_ptr);

            const std::size_t flag_words =
                static_cast<std::size_t>(kMistral5P2pMaxBarriers) * kMaxTpRanks + kMaxTpRanks;
            void* sig_ptr = nullptr;
            const hipError_t serr = alloc_inbox(&sig_ptr, flag_words * sizeof(std::uint32_t));
            if (serr != hipSuccess ||
                hipMemsetAsync(sig_ptr, 0, flag_words * sizeof(std::uint32_t), rr.stream) != hipSuccess) {
                if (sig_ptr != nullptr) (void)hipFree(sig_ptr);
                (void)res->shutdown();
                return Status::hip_error("mistral5: hipMalloc p2p_signal_flags failed",
                                         hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
            }
            res->p2p_signal_flags[r] = static_cast<std::uint32_t*>(sig_ptr);

            void* ep_ptr = nullptr;
            const std::size_t ep_bytes =
                kP2pEpochWords * sizeof(std::uint32_t);
            const hipError_t eperr = hipMalloc(&ep_ptr, ep_bytes);
            if (eperr != hipSuccess ||
                hipMemsetAsync(ep_ptr, 0, ep_bytes, rr.stream) != hipSuccess) {
                if (ep_ptr != nullptr) (void)hipFree(ep_ptr);
                (void)res->shutdown();
                return Status::hip_error("mistral5: hipMalloc p2p_epoch_counters failed",
                                         hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
            }
            res->p2p_epoch_counters[r] = static_cast<std::uint32_t*>(ep_ptr);

            void* hp = nullptr;
            const hipError_t herr = hipHostMalloc(&hp, stage_elems * sizeof(bf16_t), hipHostMallocDefault);
            if (herr != hipSuccess) {
                (void)res->shutdown();
                return Status::hip_error("mistral5: hipHostMalloc failed",
                                         hipGetErrorString(herr), __FILE__, __LINE__);
            }
            res->host_reduce_staging[r] = static_cast<bf16_t*>(hp);

            if (res->dcp_enabled && (cfg.num_attn_layers > 0u || mtp_active)) {
                const std::size_t M = options.max_batch_rows;
                const std::size_t local_q_elems = align_up(M * tp.local_attn_heads * cfg.head_dim, 16u);
                const std::size_t full_o_elems = align_up(M * cfg.n_heads * cfg.head_dim, 16u);
                const std::size_t full_lse_elems = align_up(M * cfg.n_heads, 16u);
                res->dcp_p2p_q_slot_elems = local_q_elems;
                res->dcp_p2p_o_slot_elems = full_o_elems;
                res->dcp_p2p_lse_slot_elems = full_lse_elems;
                auto alloc_dev = [&](void** ptr, std::size_t nbytes, const char* what) -> Status {
                    const hipError_t e = alloc_inbox(ptr, std::max<std::size_t>(nbytes, 16u));
                    if (e != hipSuccess) {
                        return Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__);
                    }
                    return Status::make_ok();
                };
                auto alloc_host = [&](void** ptr, std::size_t nbytes, const char* what) -> Status {
                    const hipError_t e = hipHostMalloc(ptr, std::max<std::size_t>(nbytes, 16u), hipHostMallocDefault);
                    if (e != hipSuccess) {
                        return Status::hip_error(what, hipGetErrorString(e), __FILE__, __LINE__);
                    }
                    return Status::make_ok();
                };
                const std::size_t peer_slots = res->dcp_p2p_peer_slots;
                void* p = nullptr;
                st = alloc_dev(&p, local_q_elems * peer_slots * kMistral5P2pRingSlots * sizeof(bf16_t), "mistral5: dcp_p2p_q");
                if (!st.ok()) { (void)res->shutdown(); return st; }
                res->dcp_p2p_q_bufs[r] = static_cast<bf16_t*>(p);

                st = alloc_dev(&p, full_o_elems * peer_slots * kMistral5P2pRingSlots * sizeof(float), "mistral5: dcp_p2p_o");
                if (!st.ok()) { (void)res->shutdown(); return st; }
                res->dcp_p2p_o_bufs[r] = static_cast<float*>(p);

                st = alloc_dev(&p, full_lse_elems * peer_slots * kMistral5P2pRingSlots * sizeof(float), "mistral5: dcp_p2p_lse");
                if (!st.ok()) { (void)res->shutdown(); return st; }
                res->dcp_p2p_lse_bufs[r] = static_cast<float*>(p);

                st = alloc_host(&p, local_q_elems * sizeof(bf16_t), "mistral5: dcp_host_q");
                if (!st.ok()) { (void)res->shutdown(); return st; }
                res->dcp_host_q_staging[r] = static_cast<bf16_t*>(p);

                st = alloc_host(&p, full_o_elems * sizeof(float), "mistral5: dcp_host_o");
                if (!st.ok()) { (void)res->shutdown(); return st; }
                res->dcp_host_o_staging[r] = static_cast<float*>(p);

                st = alloc_host(&p, full_lse_elems * sizeof(float), "mistral5: dcp_host_lse");
                if (!st.ok()) { (void)res->shutdown(); return st; }
                res->dcp_host_lse_staging[r] = static_cast<float*>(p);

                if (cfg.dsa.enabled || (mtp_active && cfg.mtp.dsa.enabled)) {
                    const std::size_t topk = std::min(options.max_seq_len, std::max(
                        cfg.dsa.enabled ? cfg.dsa.topk : 0u, mtp_active && cfg.mtp.dsa.enabled ? cfg.mtp.dsa.topk : 0u));
                    const std::size_t topk_slot = align_up(M * topk, 16u);
                    const std::size_t rows_slot = align_up(M, 16u);
                    res->dcp_p2p_topk_slot_elems = topk_slot;
                    res->dcp_p2p_topk_rows_slot = rows_slot;

                    st = alloc_dev(&p, topk_slot * peer_slots * kMistral5P2pRingSlots * sizeof(float), "mistral5: dcp_p2p_topk_scores");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_p2p_topk_scores[r] = static_cast<float*>(p);

                    st = alloc_dev(&p, topk_slot * peer_slots * kMistral5P2pRingSlots * sizeof(std::int32_t), "mistral5: dcp_p2p_topk_pos");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_p2p_topk_pos[r] = static_cast<std::int32_t*>(p);

                    st = alloc_dev(&p, rows_slot * peer_slots * kMistral5P2pRingSlots * sizeof(std::uint32_t), "mistral5: dcp_p2p_topk_counts");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_p2p_topk_counts[r] = static_cast<std::uint32_t*>(p);

                    st = alloc_host(&p, M * topk * sizeof(float), "mistral5: dcp_host_topk_scores");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_host_topk_scores[r] = static_cast<float*>(p);

                    st = alloc_host(&p, M * topk * sizeof(std::int32_t), "mistral5: dcp_host_topk_pos");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_host_topk_pos[r] = static_cast<std::int32_t*>(p);

                    st = alloc_host(&p, M * sizeof(std::uint32_t), "mistral5: dcp_host_topk_counts");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_host_topk_counts[r] = static_cast<std::uint32_t*>(p);

                    st = alloc_host(&p, M * topk * sizeof(std::int32_t), "mistral5: dcp_host_owned_slots");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_host_owned_slots[r] = static_cast<std::int32_t*>(p);

                    st = alloc_host(&p, M * sizeof(std::uint32_t), "mistral5: dcp_host_owned_counts");
                    if (!st.ok()) { (void)res->shutdown(); return st; }
                    res->dcp_host_owned_counts[r] = static_cast<std::uint32_t*>(p);
                }
            }
        }

        const hipError_t sync_err = hipStreamSynchronize(rr.stream);
        if (sync_err != hipSuccess) {
            (void)res->shutdown();
            return Status::hip_error("mistral5: upload sync failed",
                                     hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
    }

    if (res->moe_offload_enabled && res->decode_split_mode == 0 && moe_non_moe_cpus.size() >= 4u) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int c : moe_non_moe_cpus) CPU_SET(c, &mask);
        if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) == 0) {
            std::fprintf(stderr, "mistral5: host/gpu control thread pinned to %zu non-MoE CPUs (separated from MoE cores)\n",
                         moe_non_moe_cpus.size());
        }
    }
    if (res->moe_offload_enabled && tp_size > 1u) {
        const auto& ref_maps = rank_layer_slot_maps[0];
        for (std::uint32_t r = 1u; r < tp_size; ++r) {
            if (rank_layer_slot_maps[r] != ref_maps) {
                (void)res->shutdown();
                return Status::invalid_state("mistral5: asymmetric slot_map across TP ranks", __FILE__, __LINE__);
            }
        }
        std::fprintf(stderr, "mistral5: slot_map inter-rank symmetry verified (layers=%zu, ranks=%u)\n",
                     ref_maps.size(), tp_size);
    }

    if (tp_size > 1u) {
        bool all_p2p = peer_memory_ready;
        for (std::uint32_t a = 0u; a < tp_size && all_p2p; ++a) {
            for (std::uint32_t b = 0u; b < tp_size; ++b) {
                if (a == b) continue;
                int can = 0;
                if (hipDeviceCanAccessPeer(&can, devs[a], devs[b]) != hipSuccess || can == 0) {
                    all_p2p = false;
                    break;
                }
            }
        }
        if (all_p2p) {
            for (std::uint32_t a = 0u; a < tp_size; ++a) {
                auto guard = gpu::ScopedDevice::create(devs[a]);
                if (!guard.ok()) {
                    all_p2p = false;
                    break;
                }
                for (std::uint32_t b = 0u; b < tp_size; ++b) {
                    if (a == b) continue;
                    const hipError_t perr = hipDeviceEnablePeerAccess(devs[b], 0);
                    if (perr != hipSuccess && perr != hipErrorPeerAccessAlreadyEnabled) {
                        all_p2p = false;
                    }
                }
            }
        }
        if (all_p2p) {
            void* flag = nullptr;
            all_p2p = hipHostMalloc(&flag, sizeof(P2pAbort),
                hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent) == hipSuccess;
            if (all_p2p) {
                res->abort_host = static_cast<P2pAbort*>(flag);
                res->abort_host->flag = 0u;
                for (auto& rr : res->ranks) {
                    auto guard = gpu::ScopedDevice::create(rr.device_id);
                    void* mapped = nullptr;
                    int khz = 0;
                    if (!guard.ok() || hipHostGetDevicePointer(&mapped, flag, 0u) != hipSuccess || !mapped ||
                        hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, rr.device_id) != hipSuccess || khz <= 0) {
                        all_p2p = false;
                        break;
                    }
                    rr.abort_device = static_cast<P2pAbort*>(mapped);
                    rr.barrier_timeout_ticks = static_cast<std::uint64_t>(khz) * 30000u;
                }
            }
        }
        res->p2p_enabled = all_p2p && probe_p2p_reduce(*res);
        (void)hipGetLastError();
    }
    res->graph_enabled = resolve_graph_enabled(options.graph_mode, tp_size, res->p2p_enabled);
    if (res->moe_offload_enabled) {
        std::fprintf(stderr, "mistral5: offload runtime flags: graph=%s p2p=%s mk=%s\n",
                     res->graph_enabled ? "on" : "off",
                     res->p2p_enabled ? "on" : "off",
                     res->mk_enabled ? "on" : "off");
    }

    Status rst = res->reset_state();
    if (!rst.ok()) {
        (void)res->shutdown();
        return rst;
    }
    return res;
}

Status Residency::reset_slot_state(std::uint32_t slot_id) {
    if (slot_id >= max_concurrent_requests) {
        return Status::invalid_argument("mistral5: reset_slot_state out of range", __FILE__, __LINE__);
    }
    for (auto& rr : ranks) {
        auto guard = gpu::ScopedDevice::create(rr.device_id);
        if (!guard.ok()) return guard.status();
        if (rr.aux_stream) {
            const auto err = hipStreamSynchronize(rr.aux_stream);
            if (err != hipSuccess) return Status::hip_error(
                "mistral5: reset slot aux stream", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (slot_id == 0u) {
            rr.state.seq_len = 0u;
            rr.state.mtp_seq_len = 0u;
        }
        if (config.gdp.enabled) {
            const std::size_t ssm_bytes = rr.state.gdp_ssm_slot_stride * sizeof(float);
            const std::size_t q_bytes = rr.state.gdp_q_conv_slot_stride * sizeof(bf16_t);
            const std::size_t k_bytes = rr.state.gdp_k_conv_slot_stride * sizeof(bf16_t);
            const std::size_t v_bytes = rr.state.gdp_v_conv_slot_stride * sizeof(bf16_t);
            for (std::size_t i = 0u; i < rr.state.gdp_ssm_states.size(); ++i) {
                if (hipMemsetAsync(rr.state.gdp_ssm_states[i] + static_cast<std::size_t>(slot_id) * rr.state.gdp_ssm_slot_stride, 0, ssm_bytes, rr.stream) != hipSuccess ||
                    hipMemsetAsync(rr.state.gdp_q_conv_states[i] + static_cast<std::size_t>(slot_id) * rr.state.gdp_q_conv_slot_stride, 0, q_bytes, rr.stream) != hipSuccess ||
                    hipMemsetAsync(rr.state.gdp_k_conv_states[i] + static_cast<std::size_t>(slot_id) * rr.state.gdp_k_conv_slot_stride, 0, k_bytes, rr.stream) != hipSuccess ||
                    hipMemsetAsync(rr.state.gdp_v_conv_states[i] + static_cast<std::size_t>(slot_id) * rr.state.gdp_v_conv_slot_stride, 0, v_bytes, rr.stream) != hipSuccess) {
                    return Status::hip_error("mistral5: gdp slot state reset failed", "hipMemsetAsync", __FILE__, __LINE__);
                }
            }
        }
        const hipError_t sync_err = hipStreamSynchronize(rr.stream);
        if (sync_err != hipSuccess) {
            return Status::hip_error("mistral5: reset_slot_state sync failed",
                                     hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status Residency::reset_state() {
    for (auto& rr : ranks) {
        auto guard = gpu::ScopedDevice::create(rr.device_id);
        if (!guard.ok()) return guard.status();
        if (rr.aux_stream) {
            const auto err = hipStreamSynchronize(rr.aux_stream);
            if (err != hipSuccess) return Status::hip_error(
                "mistral5: reset aux stream", hipGetErrorString(err), __FILE__, __LINE__);
        }
        rr.state.seq_len = 0u;
        rr.state.mtp_seq_len = 0u;
        if (config.gdp.enabled) {
            const std::size_t slots_n = rr.state.max_slots;
            const std::size_t ssm_bytes = slots_n * rr.state.gdp_ssm_slot_stride * sizeof(float);
            const std::size_t q_bytes = slots_n * rr.state.gdp_q_conv_slot_stride * sizeof(bf16_t);
            const std::size_t k_bytes = slots_n * rr.state.gdp_k_conv_slot_stride * sizeof(bf16_t);
            const std::size_t v_bytes = slots_n * rr.state.gdp_v_conv_slot_stride * sizeof(bf16_t);
            for (std::size_t i = 0u; i < rr.state.gdp_ssm_states.size(); ++i) {
                if (hipMemsetAsync(rr.state.gdp_ssm_states[i], 0, ssm_bytes, rr.stream) != hipSuccess ||
                    hipMemsetAsync(rr.state.gdp_q_conv_states[i], 0, q_bytes, rr.stream) != hipSuccess ||
                    hipMemsetAsync(rr.state.gdp_k_conv_states[i], 0, k_bytes, rr.stream) != hipSuccess ||
                    hipMemsetAsync(rr.state.gdp_v_conv_states[i], 0, v_bytes, rr.stream) != hipSuccess) {
                    return Status::hip_error("mistral5: gdp state reset failed", "hipMemsetAsync", __FILE__, __LINE__);
                }
            }
        }
        const hipError_t sync_err = hipStreamSynchronize(rr.stream);
        if (sync_err != hipSuccess) {
            return Status::hip_error("mistral5: reset_state sync failed",
                                     hipGetErrorString(sync_err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status Residency::shutdown() noexcept {
    Status first_err = Status::make_ok();
    for (auto& rr : ranks) {
        if (rr.moe_profile_counts_dev != nullptr || rr.moe_stats_dev != nullptr) {
            (void)hipSetDevice(rr.device_id);
            (void)hipDeviceSynchronize();
            if (rr.moe_profile_counts_dev != nullptr) {
                const std::size_t n = static_cast<std::size_t>(rr.moe_profile_layers) * rr.moe_profile_experts;
                std::vector<std::uint64_t> hcounts(n, 0u);
                if (hipMemcpy(hcounts.data(), rr.moe_profile_counts_dev, n * sizeof(std::uint64_t), hipMemcpyDeviceToHost) == hipSuccess) {
                    std::ofstream ofs(rr.moe_profile_dump_path);
                    if (ofs.is_open()) {
                        ofs << "# mistral5_moe_profile layers=" << rr.moe_profile_layers << " experts=" << rr.moe_profile_experts << "\n";
                        for (std::uint32_t l = 0u; l < rr.moe_profile_layers; ++l) {
                            ofs << l;
                            for (std::uint32_t e = 0u; e < rr.moe_profile_experts; ++e) {
                                ofs << " " << hcounts[static_cast<std::size_t>(l) * rr.moe_profile_experts + e];
                            }
                            ofs << "\n";
                        }
                        std::fprintf(stderr, "mistral5: wrote routing profile to %s\n", rr.moe_profile_dump_path.c_str());
                    }
                }
                (void)hipFree(rr.moe_profile_counts_dev);
                rr.moe_profile_counts_dev = nullptr;
            }
            if (rr.moe_stats_dev != nullptr) {
                MoeRuntimeStats hs{};
                if (hipMemcpy(&hs, rr.moe_stats_dev, sizeof(MoeRuntimeStats), hipMemcpyDeviceToHost) == hipSuccess) {
                    const double dec_cnt_hit = hs.dec_routes ? (100.0 * double(hs.dec_hot_routes) / double(hs.dec_routes)) : 0.0;
                    const double dec_wt_hit = hs.dec_weight_u64 ? (100.0 * double(hs.dec_hot_weight_u64) / double(hs.dec_weight_u64)) : 0.0;
                    const double pf_cnt_hit = hs.pf_routes ? (100.0 * double(hs.pf_hot_routes) / double(hs.pf_routes)) : 0.0;
                    const double pf_wt_hit = hs.pf_weight_u64 ? (100.0 * double(hs.pf_hot_weight_u64) / double(hs.pf_weight_u64)) : 0.0;
                    std::fprintf(stderr,
                        "MISTRAL5_MOE_STATS dec_routes=%llu dec_hot=%llu dec_cnt_hit=%.4f%% dec_wt_hit=%.4f%% dec_cold_unique=%llu dec_tokens=%llu dec_calls=%llu "
                        "pf_routes=%llu pf_hot=%llu pf_cnt_hit=%.4f%% pf_wt_hit=%.4f%% pf_cold_unique=%llu pf_tokens=%llu pf_calls=%llu\n",
                        static_cast<unsigned long long>(hs.dec_routes),
                        static_cast<unsigned long long>(hs.dec_hot_routes),
                        dec_cnt_hit, dec_wt_hit,
                        static_cast<unsigned long long>(hs.dec_cold_unique),
                        static_cast<unsigned long long>(hs.dec_tokens),
                        static_cast<unsigned long long>(hs.dec_calls),
                        static_cast<unsigned long long>(hs.pf_routes),
                        static_cast<unsigned long long>(hs.pf_hot_routes),
                        pf_cnt_hit, pf_wt_hit,
                        static_cast<unsigned long long>(hs.pf_cold_unique),
                        static_cast<unsigned long long>(hs.pf_tokens),
                        static_cast<unsigned long long>(hs.pf_calls));
                }
                (void)hipFree(rr.moe_stats_dev);
                rr.moe_stats_dev = nullptr;
            }
        }
        if (rr.cpu_moe) {
            (void)hipSetDevice(rr.device_id);
            (void)rr.cpu_moe->shutdown();
            rr.cpu_moe.reset();
        }
        for (auto& hc : rr.host_cold_experts) {
            if (hc && hc->kmajor_host != nullptr) {
                (void)hipSetDevice(rr.device_id);
                if (hc->kmajor_registered) {
                    (void)hipHostUnregister(hc->kmajor_host);
                    hc->kmajor_registered = false;
                }
                munmap(hc->kmajor_host, hc->kmajor_bytes);
                hc->kmajor_host = nullptr;
                hc->kmajor_dev = nullptr;
            }
        }
        rr.host_cold_experts.clear();
        rr.moe_slot_map_dev = nullptr;
    }
    for (auto& rr : ranks) {
        if (!rr.stream && !rr.aux_stream) continue;
        hipError_t err = hipSetDevice(rr.device_id);
        if (err == hipSuccess) {
            if (rr.aux_stream != nullptr) err = hipStreamSynchronize(rr.aux_stream);
            if (rr.stream != nullptr) {
                const auto main_err = hipStreamSynchronize(rr.stream);
                if (err == hipSuccess) err = main_err;
            }
        }
        if (err != hipSuccess && first_err.ok()) {
            first_err = Status::hip_error("mistral5: stream drain failed",
                                          hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    auto free_dev_vec = [&](auto& vec, const char* what) {
        for (std::size_t r = 0u; r < vec.size(); ++r) {
            if (vec[r] != nullptr) {
                if (r < ranks.size()) {
                    (void)hipSetDevice(ranks[r].device_id);
                }
                const hipError_t err = hipFree(vec[r]);
                if (err != hipSuccess && first_err.ok()) {
                    first_err = Status::hip_error(what, hipGetErrorString(err), __FILE__, __LINE__);
                }
                vec[r] = nullptr;
            }
        }
        vec.clear();
    };
    auto free_host_vec = [&](auto& vec, const char* what) {
        for (auto*& hp : vec) {
            if (hp != nullptr) {
                const hipError_t err = hipHostFree(hp);
                if (err != hipSuccess && first_err.ok()) {
                    first_err = Status::hip_error(what, hipGetErrorString(err), __FILE__, __LINE__);
                }
                hp = nullptr;
            }
        }
        vec.clear();
    };

    if (top_p_logits_f32 != nullptr) {
        if (!ranks.empty()) (void)hipSetDevice(ranks[0].device_id);
        const hipError_t err = hipFree(top_p_logits_f32);
        if (err != hipSuccess && first_err.ok()) {
            first_err = Status::hip_error("mistral5: hipFree top_p logits failed", hipGetErrorString(err), __FILE__, __LINE__);
        }
        top_p_logits_f32 = nullptr;
        top_p_logits_rows = 0u;
    }

    free_dev_vec(p2p_comm_bufs, "mistral5: hipFree p2p_comm_buf failed");
    free_dev_vec(p2p_hier_bufs, "mistral5: hipFree p2p_hier_buf failed");
    free_dev_vec(p2p_signal_flags, "mistral5: hipFree p2p_signal_flags failed");
    free_dev_vec(p2p_epoch_counters, "mistral5: hipFree p2p_epoch_counters failed");
    free_dev_vec(dcp_p2p_q_bufs, "mistral5: hipFree dcp_p2p_q failed");
    free_dev_vec(dcp_p2p_o_bufs, "mistral5: hipFree dcp_p2p_o failed");
    free_dev_vec(dcp_p2p_lse_bufs, "mistral5: hipFree dcp_p2p_lse failed");
    free_dev_vec(dcp_p2p_topk_scores, "mistral5: hipFree dcp_p2p_topk_scores failed");
    free_dev_vec(dcp_p2p_topk_pos, "mistral5: hipFree dcp_p2p_topk_pos failed");
    free_dev_vec(dcp_p2p_topk_counts, "mistral5: hipFree dcp_p2p_topk_counts failed");

    if (abort_host != nullptr) {
        const auto err = hipHostFree(abort_host);
        if (err != hipSuccess && first_err.ok()) first_err = Status::hip_error(
            "mistral5: release abort flag", hipGetErrorString(err), __FILE__, __LINE__);
        abort_host = nullptr;
    }
    free_host_vec(host_reduce_staging, "mistral5: hipHostFree staging failed");
    free_host_vec(host_top_p_staging, "mistral5: hipHostFree top_p staging failed");
    free_host_vec(dcp_host_q_staging, "mistral5: hipHostFree dcp_q failed");
    free_host_vec(dcp_host_o_staging, "mistral5: hipHostFree dcp_o failed");
    free_host_vec(dcp_host_lse_staging, "mistral5: hipHostFree dcp_lse failed");
    free_host_vec(dcp_host_topk_scores, "mistral5: hipHostFree dcp_topk_scores failed");
    free_host_vec(dcp_host_topk_pos, "mistral5: hipHostFree dcp_topk_pos failed");
    free_host_vec(dcp_host_topk_counts, "mistral5: hipHostFree dcp_topk_counts failed");
    free_host_vec(dcp_host_owned_slots, "mistral5: hipHostFree dcp_owned_slots failed");
    free_host_vec(dcp_host_owned_counts, "mistral5: hipHostFree dcp_owned_counts failed");

    for (auto& rr : ranks) {
        if (!rr.stream && !rr.aux_stream && !rr.aux_start_ev && !rr.aux_done_ev && !rr.arena) continue;
        (void)hipSetDevice(rr.device_id);
        if (rr.aux_stream != nullptr) {
            const hipError_t err = hipStreamDestroy(rr.aux_stream);
            if (err != hipSuccess && first_err.ok()) {
                first_err = Status::hip_error("mistral5: aux hipStreamDestroy failed",
                                              hipGetErrorString(err), __FILE__, __LINE__);
            }
            rr.aux_stream = nullptr;
        }
        for (auto* event : {&rr.aux_start_ev, &rr.aux_done_ev, &rr.descriptor_uploaded}) {
            if (*event == nullptr) continue;
            const auto err = hipEventDestroy(*event);
            if (err != hipSuccess && first_err.ok()) first_err = Status::hip_error(
                "mistral5: event destroy", hipGetErrorString(err), __FILE__, __LINE__);
            *event = nullptr;
        }
        if (rr.stream != nullptr) {
            const hipError_t err = hipStreamDestroy(rr.stream);
            if (err != hipSuccess && first_err.ok()) {
                first_err = Status::hip_error("mistral5: hipStreamDestroy failed",
                                              hipGetErrorString(err), __FILE__, __LINE__);
            }
            rr.stream = nullptr;
        }
        if (rr.arena != nullptr) {
            const Status st = rr.arena->shutdown();
            if (!st.ok() && first_err.ok()) first_err = st;
            rr.arena.reset();
        }
    }
    ranks.clear();
    return first_err;
}

Residency::~Residency() {
    (void)shutdown();
}

}
