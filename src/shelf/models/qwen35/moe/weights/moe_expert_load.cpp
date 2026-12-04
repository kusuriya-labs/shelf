#include <shelf/models/qwen35/moe/weights/moe_expert_load.h>

#include <shelf/core/memory/types.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/weights/canonical_partition.h>
#include <shelf/weights/tensor_partition.h>
#include <shelf/weights/weight_loader.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace shelf::qwen35::moe {
namespace {

using ::shelf::gpu::GpuArena;
using ::shelf::gpu::Tensor;
using ::shelf::quantization::bundle::QuantizedModelReader;
using ::shelf::quantization::bundle::QuantizedTensorView;
using ::shelf::quantization::manifest::QuantizedEncoding;
using ::shelf::quantization::mxfp4::Mxfp4CanonicalView;
using ::shelf::quantization::mxfp4::Mxfp4NativeHost;
using ::shelf::weights::MatrixEncoding;
using ::shelf::weights::MatrixWeight;

constexpr uint32_t kScaleBlockK = ::shelf::quantization::kMxfp4ScaleBlockK;
constexpr uint32_t kNativeOutputTile = ::shelf::quantization::mxfp4::mxfp4_native_output_tile;

bool fuses_into_w13(MoeExpertProjection projection) noexcept {
    return projection == MoeExpertProjection::Gate || projection == MoeExpertProjection::Up;
}

template<typename T>
Tensor allocate_plane(std::size_t bytes, const std::vector<std::size_t>& shape,
                const std::vector<std::size_t>& strides, GpuArena& arena) {
    auto view = arena.allocate_aligned(bytes, 16);
    if (!view.ok())
        return {};
    auto tensor = Tensor::create<T>(view.release(), shape, strides);
    if (!tensor.ok())
        return {};
    return tensor.release();
}

Status upload(Tensor& dst, const void* src, std::size_t bytes, hipStream_t stream,
              const std::string& what) {
    const hipError_t err = hipMemcpyAsync(dst.data<void>(), src, bytes, hipMemcpyHostToDevice,
                                          stream);
    if (err != hipSuccess)
        return Status::hip_error(("moe expert " + what + " upload").c_str(),
                                 hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

// One plane's canonical payload: [experts][rows][k_padded / 2] codes and
// [experts][rows][k_padded / 32] E8M0 scales, experts and rows in plane order.
struct PlaneDraft {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_padded = 0;
    uint64_t scale_k = 0;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
};

Status gather_plane(const QuantizedModelReader& reader, const MoeExpertGroupPlan& plan,
                    bool fused_gate_up, PlaneDraft& out) {
    out.rows = fused_gate_up ? plan.w13_rows : plan.w2_rows;
    out.cols = fused_gate_up ? plan.w13_cols : plan.w2_cols;
    out.k_padded = fused_gate_up ? plan.w13_k_padded : plan.w2_k_padded;
    out.scale_k = out.k_padded / kScaleBlockK;
    const uint64_t packed_k = out.k_padded / 2u;
    const uint64_t expert_codes = static_cast<uint64_t>(out.rows) * packed_k;
    const uint64_t expert_scales = static_cast<uint64_t>(out.rows) * out.scale_k;
    out.codes.assign(static_cast<std::size_t>(expert_codes * plan.experts), 0u);
    out.scales.assign(static_cast<std::size_t>(expert_scales * plan.experts), 0u);

    for (const auto& src : plan.sources) {
        if (fuses_into_w13(src.projection) != fused_gate_up)
            continue;
        auto resolved = reader.resolve(src.name);
        if (!resolved.ok())
            return resolved.status();
        const QuantizedTensorView& global = resolved.value();
        if (global.encoding != QuantizedEncoding::Mxfp4) {
            return Status::invalid_argument(
                ("moe expert tensor is not mxfp4: " + src.name).c_str(), __FILE__, __LINE__);
        }
        if (static_cast<uint64_t>(src.row_offset) + src.rows > out.rows) {
            return Status::invalid_argument(
                ("moe expert source rows out of plane: " + src.name).c_str(), __FILE__, __LINE__);
        }
        ::shelf::weights::OwnedCanonicalTensor owned;
        QuantizedTensorView local;
        const QuantizedTensorView* v = &global;
        if (plan.tp_size > 1u) {
            const bool down = src.projection == MoeExpertProjection::Down;
            ::shelf::weights::TensorPartitionDesc partition;
            partition.axis = down ? 1 : 0;
            partition.index = plan.tp_rank;
            partition.count = plan.tp_size;
            partition.global_shape = global.logical_shape;
            const std::uint32_t offset =
                down ? src.source_col_offset : src.source_row_offset;
            const std::uint32_t extent = down ? src.source_col_extent : src.rows;
            partition.ranges.push_back(::shelf::weights::TensorPartitionRange{
                static_cast<std::uint64_t>(offset), static_cast<std::uint64_t>(extent)});
            Status materialized = ::shelf::weights::materialize_rank_local_canonical(
                partition, global, owned, local);
            if (!materialized.ok()) return materialized;
            v = &local;
        }
        if (v->logical_shape.size() != 2u ||
            static_cast<std::uint64_t>(v->logical_shape[0]) != src.rows ||
            static_cast<std::uint64_t>(v->logical_shape[1]) != out.cols ||
            static_cast<std::uint64_t>(v->k_padded) != out.k_padded) {
            return Status::invalid_argument(
                ("moe expert logical shape mismatch: " + src.name).c_str(), __FILE__, __LINE__);
        }
        const uint64_t codes_want = static_cast<uint64_t>(src.rows) * packed_k;
        const uint64_t scales_want = static_cast<uint64_t>(src.rows) * out.scale_k;
        if (v->codes.data == nullptr || v->codes.size != codes_want) {
            return Status::invalid_argument(
                ("moe expert codes payload size mismatch: " + src.name).c_str(), __FILE__, __LINE__);
        }
        if (v->metadata1.data == nullptr || v->metadata1.size != scales_want) {
            return Status::invalid_argument(
                ("moe expert scale payload size mismatch: " + src.name).c_str(), __FILE__, __LINE__);
        }
        if (src.expert < plan.expert_begin ||
            src.expert >= plan.expert_begin + plan.experts) {
            return Status::invalid_argument(
                ("moe expert source outside the plan's expert range: " + src.name).c_str(),
                __FILE__, __LINE__);
        }
        const uint64_t local_expert = src.expert - plan.expert_begin;
        const uint64_t row_base = local_expert * out.rows + src.row_offset;
        std::memcpy(out.codes.data() + row_base * packed_k, v->codes.data,
                    static_cast<std::size_t>(codes_want));
        std::memcpy(out.scales.data() + row_base * out.scale_k, v->metadata1.data,
                    static_cast<std::size_t>(scales_want));
    }
    return Status::make_ok();
}

struct Mxfp4PlaneGeometry {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_padded = 0;
    uint32_t tiles = 0;
    uint32_t codes_row_stride_bytes = 0;
    uint32_t scale_row_stride_bytes = 0;
    uint64_t codes_batch_stride_bytes = 0;
    uint64_t scales_batch_stride_bytes = 0;
    bool row_ref_exact = true;
};

Status allocate_vram_mxfp4(const Mxfp4PlaneGeometry& geo, uint32_t experts,
                           GpuArena& arena, const char* plane_name, MatrixWeight& w) {
    const std::size_t tiles = geo.tiles;
    const std::size_t codes_row = geo.codes_row_stride_bytes;
    const std::size_t scale_row = geo.scale_row_stride_bytes;
    w.codes = allocate_plane<uint8_t>(
        static_cast<std::size_t>(geo.codes_batch_stride_bytes) * experts,
        {experts, tiles, codes_row},
        {static_cast<std::size_t>(geo.codes_batch_stride_bytes), codes_row, 1u}, arena);
    if (w.codes.ndim() == 0) {
        return Status::insufficient_memory(
            (std::string("moe expert codes allocation failed: ") + plane_name).c_str(),
            __FILE__, __LINE__);
    }
    w.scales = allocate_plane<uint8_t>(
        static_cast<std::size_t>(geo.scales_batch_stride_bytes) * experts,
        {experts, static_cast<std::size_t>(geo.rows), scale_row},
        {static_cast<std::size_t>(geo.scales_batch_stride_bytes), scale_row, 1u}, arena);
    if (w.scales.ndim() == 0) {
        return Status::insufficient_memory(
            (std::string("moe expert scales allocation failed: ") + plane_name).c_str(),
            __FILE__, __LINE__);
    }
    w.row_ref = allocate_plane<uint8_t>(
        static_cast<std::size_t>(geo.rows) * experts,
        {experts, static_cast<std::size_t>(geo.rows)},
        {static_cast<std::size_t>(geo.rows), 1u}, arena);
    if (w.row_ref.ndim() == 0) {
        return Status::insufficient_memory(
            (std::string("moe expert row reference allocation failed: ") + plane_name).c_str(),
            __FILE__, __LINE__);
    }
    w.experts = experts;
    w.rows = geo.rows;
    w.cols = geo.cols;
    w.k_padded = geo.k_padded;
    w.codes_row_stride_bytes = geo.codes_row_stride_bytes;
    w.scale_row_stride_bytes = geo.scale_row_stride_bytes;
    w.storage_scale_stride_bytes = geo.scale_row_stride_bytes;
    w.codes_batch_stride_bytes = geo.codes_batch_stride_bytes;
    w.scales_batch_stride_bytes = geo.scales_batch_stride_bytes;
    w.weight_scale_group = kScaleBlockK;
    w.encoding = MatrixEncoding::Mxfp4;
    w.preshuffled = true;
    w.row_ref_exact = geo.row_ref_exact;
    ::shelf::weights::apply_default_compute_spec(w);
    return Status::make_ok();
}

Status allocate_host_mxfp4(const Mxfp4PlaneGeometry& geo, uint32_t experts,
                           ::shelf::weights::PinnedHostArena& arena, MatrixWeight& w) {
    if (experts == 0u) return Status::make_ok();
    void* codes = nullptr;
    void* scales = nullptr;
    void* row_ref = nullptr;
    Status st = arena.allocate(
        static_cast<std::size_t>(geo.codes_batch_stride_bytes) * experts, &codes);
    if (!st.ok()) return st;
    st = arena.allocate(static_cast<std::size_t>(geo.scales_batch_stride_bytes) * experts,
                        &scales);
    if (!st.ok()) return st;
    st = arena.allocate(static_cast<std::size_t>(geo.rows) * experts, &row_ref);
    if (!st.ok()) return st;
    w = MatrixWeight{};
    w.host_resident = true;
    w.host_codes = codes;
    w.host_scales = scales;
    w.host_row_ref = row_ref;
    w.experts = experts;
    w.rows = geo.rows;
    w.cols = geo.cols;
    w.k_padded = geo.k_padded;
    w.codes_row_stride_bytes = geo.codes_row_stride_bytes;
    w.scale_row_stride_bytes = geo.scale_row_stride_bytes;
    w.storage_scale_stride_bytes = geo.scale_row_stride_bytes;
    w.codes_batch_stride_bytes = geo.codes_batch_stride_bytes;
    w.scales_batch_stride_bytes = geo.scales_batch_stride_bytes;
    w.weight_scale_group = kScaleBlockK;
    w.encoding = MatrixEncoding::Mxfp4;
    w.preshuffled = true;
    w.row_ref_exact = geo.row_ref_exact;
    ::shelf::weights::apply_default_compute_spec(w);
    return Status::make_ok();
}

Status materialize_mxfp4_plane(const MoeExpertGroupPlan& plan, const PlaneDraft& draft,
                               std::uint32_t host_experts,
                               ::shelf::weights::PinnedHostArena* host_arena,
                               GpuArena& arena, hipStream_t stream,
                               const char* plane_name, MatrixWeight& vram,
                               MatrixWeight& host) {
    for (const uint8_t byte : draft.scales) {
        if (byte == ::shelf::quantization::mxfp4::kE8m0NanByte) {
            return Status::invalid_argument(
                (std::string("mxfp4 scale stream carries an E8M0 NaN byte: ") + plane_name)
                    .c_str(),
                __FILE__, __LINE__);
        }
    }

    Mxfp4CanonicalView cv;
    cv.batch = plan.experts;
    cv.n = draft.rows;
    cv.padded_k = draft.k_padded;
    cv.codes = draft.codes.data();
    cv.codes_bytes = draft.codes.size();
    cv.scales = draft.scales.data();
    cv.scales_bytes = draft.scales.size();
    if (!cv.validate()) {
        return Status::invalid_argument(
            (std::string("mxfp4 canonical payload invalid: ") + plane_name).c_str(),
            __FILE__, __LINE__);
    }

    Mxfp4NativeHost native;
    if (!::shelf::quantization::mxfp4::preshuffle_mxfp4_native(cv, native)) {
        return Status::invalid_argument(
            (std::string("mxfp4 native preshuffle failed: ") + plane_name).c_str(), __FILE__,
            __LINE__);
    }

    Mxfp4PlaneGeometry geo;
    geo.rows = draft.rows;
    geo.cols = draft.cols;
    geo.k_padded = draft.k_padded;
    geo.tiles = draft.rows / kNativeOutputTile;
    geo.codes_row_stride_bytes =
        static_cast<uint32_t>(native.codes_row_stride_bytes);
    geo.scale_row_stride_bytes =
        static_cast<uint32_t>(native.scale_row_stride_bytes);
    geo.codes_batch_stride_bytes =
        ::shelf::quantization::mxfp4::mxfp4_native_codes_batch_stride_bytes(draft.rows,
                                                                          draft.k_padded);
    geo.scales_batch_stride_bytes =
        ::shelf::quantization::mxfp4::mxfp4_native_scale_batch_stride_bytes(draft.rows,
                                                                          draft.k_padded);
    geo.row_ref_exact = native.row_ref_exact;
    if (geo.tiles == 0u || geo.codes_batch_stride_bytes == 0u ||
        geo.scales_batch_stride_bytes == 0u) {
        return Status::invalid_argument(
            (std::string("mxfp4 expert plane geometry is degenerate: ") + plane_name).c_str(),
            __FILE__, __LINE__);
    }

    const uint32_t vram_experts = plan.experts - host_experts;
    Status st = allocate_vram_mxfp4(geo, vram_experts, arena, plane_name, vram);
    if (!st.ok()) return st;

    const std::size_t codes_batch = static_cast<std::size_t>(geo.codes_batch_stride_bytes);
    const std::size_t scales_batch = static_cast<std::size_t>(geo.scales_batch_stride_bytes);
    const std::size_t row_ref_bytes = static_cast<std::size_t>(geo.rows);
    st = upload(vram.codes, native.codes.data(), codes_batch * vram_experts, stream,
                std::string(plane_name) + " codes");
    if (!st.ok()) return st;
    st = upload(vram.scales, native.scales.data(), scales_batch * vram_experts, stream,
                std::string(plane_name) + " scales");
    if (!st.ok()) return st;
    st = upload(vram.row_ref, native.row_ref.data(), row_ref_bytes * vram_experts, stream,
                std::string(plane_name) + " row_ref");
    if (!st.ok()) return st;

    if (host_experts == 0u) return Status::make_ok();
    if (host_arena == nullptr) {
        return Status::invalid_argument("moe expert host arena is required", __FILE__,
                                        __LINE__);
    }
    st = allocate_host_mxfp4(geo, host_experts, *host_arena, host);
    if (!st.ok()) return st;

    const std::size_t codes_offset = codes_batch * vram_experts;
    const std::size_t scales_offset = scales_batch * vram_experts;
    const std::size_t row_ref_offset = row_ref_bytes * vram_experts;
    std::memcpy(const_cast<void*>(host.host_codes), native.codes.data() + codes_offset,
                codes_batch * host_experts);
    std::memcpy(const_cast<void*>(host.host_scales), native.scales.data() + scales_offset,
                scales_batch * host_experts);
    std::memcpy(const_cast<void*>(host.host_row_ref),
                native.row_ref.data() + row_ref_offset, row_ref_bytes * host_experts);
    return Status::make_ok();
}

Result<MatrixWeight> materialize_plane(const MoeExpertGroupPlan& plan, PlaneDraft& draft,
                                       GpuArena& arena, hipStream_t stream,
                                       const char* plane_name) {
    MatrixWeight w;
    MatrixWeight host;
    Status st = materialize_mxfp4_plane(plan, draft, 0u, nullptr, arena, stream, plane_name,
                                        w, host);
    if (!st.ok()) return st;
    return w;
}

std::vector<std::string> exl3_plane_names(const MoeExpertGroupPlan& plan,
                                          MoeExpertProjection projection) {
    std::vector<std::string> names(plan.experts);
    for (const auto& src : plan.sources) {
        if (src.projection != projection) continue;
        const std::size_t index = src.expert - plan.expert_begin;
        if (index >= names.size()) return {};
        if (!names[index].empty()) return {};
        names[index] = src.name;
    }
    for (const auto& name : names)
        if (name.empty()) return {};
    return names;
}

Result<MatrixWeight> load_exl3_plane(const QuantizedModelReader& reader,
                                     const MoeExpertGroupPlan& plan,
                                     MoeExpertProjection projection, uint32_t rows,
                                     uint32_t cols, GpuArena& arena, hipStream_t stream,
                                     const char* plane_name) {
    std::vector<std::string> names = exl3_plane_names(plan, projection);
    if (names.size() != plan.experts) {
        return Status::invalid_argument(
            (std::string("invalid EXL3 expert plane: ") + plane_name).c_str(), __FILE__,
            __LINE__);
    }
    return weights::load_exl3_expert_plane(reader, names, rows, cols, arena, stream);
}

Status load_exl3_split_plane(const QuantizedModelReader& reader,
                             const MoeExpertGroupPlan& plan,
                             MoeExpertProjection projection, uint32_t rows, uint32_t cols,
                             std::uint32_t host_experts,
                             ::shelf::weights::PinnedHostArena& host_arena, GpuArena& arena,
                             hipStream_t stream, const char* plane_name, MatrixWeight& vram,
                             MatrixWeight& host) {
    const std::uint32_t vram_experts = plan.experts - host_experts;
    if (vram_experts == 0u) {
        return Status::invalid_argument(
            (std::string("EXL3 expert split leaves no VRAM expert: ") + plane_name).c_str(),
            __FILE__, __LINE__);
    }
    std::vector<std::string> all = exl3_plane_names(plan, projection);
    if (all.size() != plan.experts) {
        return Status::invalid_argument(
            (std::string("invalid EXL3 expert plane: ") + plane_name).c_str(), __FILE__,
            __LINE__);
    }
    std::vector<std::string> vram_names(all.begin(), all.begin() + vram_experts);
    auto loaded = weights::load_exl3_expert_plane(reader, vram_names, rows, cols, arena,
                                                 stream);
    if (!loaded.ok()) return loaded.status();
    vram = loaded.release();

    host = MatrixWeight{};
    host.experts = host_experts;
    host.rows = vram.rows;
    host.cols = vram.cols;
    host.k_padded = vram.k_padded;
    host.encoding = MatrixEncoding::Exl3;
    host.exl3_ka = vram.exl3_ka;
    host.exl3_half = vram.exl3_half;
    host.preshuffled = false;
    host.codes_row_stride_bytes = vram.codes_row_stride_bytes;
    host.codes_batch_stride_bytes = vram.codes_batch_stride_bytes;
    host.exl3_suh_batch_stride_bytes = vram.exl3_suh_batch_stride_bytes;
    host.exl3_svh_batch_stride_bytes = vram.exl3_svh_batch_stride_bytes;
    host.exl3_marker_batch_stride_bytes = 4u;
    host.host_resident = true;
    host.host_exl3_marker = vram.exl3_marker.data<void>();
    ::shelf::weights::apply_default_compute_spec(host);

    void* codes = nullptr;
    void* suh = nullptr;
    void* svh = nullptr;
    Status st = host_arena.allocate(
        static_cast<std::size_t>(host.codes_batch_stride_bytes) * host_experts, &codes);
    if (!st.ok()) return st;
    st = host_arena.allocate(
        static_cast<std::size_t>(host.exl3_suh_batch_stride_bytes) * host_experts, &suh);
    if (!st.ok()) return st;
    st = host_arena.allocate(
        static_cast<std::size_t>(host.exl3_svh_batch_stride_bytes) * host_experts, &svh);
    if (!st.ok()) return st;
    host.host_codes = codes;
    host.host_scales = suh;
    host.host_row_ref = svh;

    for (std::uint32_t slot = 0; slot < host_experts; ++slot) {
        auto resolved = reader.resolve(all[vram_experts + slot]);
        if (!resolved.ok()) return resolved.status();
        const QuantizedTensorView& v = resolved.value();
        if (v.encoding != QuantizedEncoding::Exl3) {
            return Status::invalid_argument(
                (std::string("EXL3 host expert encoding mismatch: ") + plane_name).c_str(),
                __FILE__, __LINE__);
        }
        std::memcpy(static_cast<std::uint8_t*>(codes) +
                        static_cast<std::size_t>(slot) * host.codes_batch_stride_bytes,
                    v.codes.data, static_cast<std::size_t>(host.codes_batch_stride_bytes));
        std::memcpy(static_cast<std::uint8_t*>(suh) +
                        static_cast<std::size_t>(slot) * host.exl3_suh_batch_stride_bytes,
                    v.suh.data, static_cast<std::size_t>(host.exl3_suh_batch_stride_bytes));
        std::memcpy(static_cast<std::uint8_t*>(svh) +
                        static_cast<std::size_t>(slot) * host.exl3_svh_batch_stride_bytes,
                    v.svh.data, static_cast<std::size_t>(host.exl3_svh_batch_stride_bytes));
    }
    return Status::make_ok();
}

Result<MoeExpertGroupWeights> load_moe_expert_group_impl(
    const QuantizedModelReader& reader, const MoeExpertGroupPlan& plan,
    ::shelf::weights::PinnedHostArena* host_arena, std::uint32_t host_experts,
    MoeExpertHostPlanes* host_out, GpuArena& arena, hipStream_t stream) {
    if (plan.experts == 0u)
        return Status::invalid_argument("load_moe_expert_group: plan has no experts",
                                        __FILE__, __LINE__);
    if (plan.sources.size() != static_cast<std::size_t>(plan.experts) * 3u) {
        return Status::invalid_argument("load_moe_expert_group: plan source count mismatch",
                                        __FILE__, __LINE__);
    }
    if (host_experts != 0u) {
        if (host_arena == nullptr || host_out == nullptr) {
            return Status::invalid_argument(
                "load_moe_expert_group: host planes require an arena and an output",
                __FILE__, __LINE__);
        }
        if (host_experts >= plan.experts) {
            return Status::invalid_argument(
                "load_moe_expert_group: host expert count leaves no VRAM expert", __FILE__,
                __LINE__);
        }
        if (host_experts < 2u || plan.experts - host_experts < 2u) {
            return Status::invalid_argument(
                "load_moe_expert_group: both expert planes need at least two experts: the "
                "grouped dispatch treats a plane with fewer as a non-expert matrix",
                __FILE__, __LINE__);
        }
    }

    auto head = reader.resolve(plan.sources.front().name);
    if (!head.ok()) return head.status();

    MoeExpertGroupWeights out;
    if (head.value().encoding == QuantizedEncoding::Exl3) {
        if (plan.tp_size != 1u)
            return Status::unsupported("moe EXL3 routed experts require TP=1", __FILE__, __LINE__);
        if (host_experts == 0u) {
            auto gate = load_exl3_plane(reader, plan, MoeExpertProjection::Gate,
                                        plan.w13_gate_rows, plan.w13_cols, arena, stream,
                                        "gate");
            if (!gate.ok()) return gate.status();
            out.gate = gate.release();
            auto up = load_exl3_plane(reader, plan, MoeExpertProjection::Up,
                                      plan.w13_up_rows, plan.w13_cols, arena, stream, "up");
            if (!up.ok()) return up.status();
            out.up = up.release();
            auto down = load_exl3_plane(reader, plan, MoeExpertProjection::Down,
                                        plan.w2_rows, plan.w2_cols, arena, stream, "down");
            if (!down.ok()) return down.status();
            out.w2 = down.release();
        } else {
            Status st = load_exl3_split_plane(reader, plan, MoeExpertProjection::Gate,
                                              plan.w13_gate_rows, plan.w13_cols,
                                              host_experts, *host_arena, arena, stream,
                                              "gate", out.gate, host_out->gate);
            if (!st.ok()) return st;
            st = load_exl3_split_plane(reader, plan, MoeExpertProjection::Up,
                                       plan.w13_up_rows, plan.w13_cols, host_experts,
                                       *host_arena, arena, stream, "up", out.up,
                                       host_out->up);
            if (!st.ok()) return st;
            st = load_exl3_split_plane(reader, plan, MoeExpertProjection::Down, plan.w2_rows,
                                       plan.w2_cols, host_experts, *host_arena, arena,
                                       stream, "down", out.w2, host_out->w2);
            if (!st.ok()) return st;
        }
        const hipError_t err = hipStreamSynchronize(stream);
        if (err != hipSuccess)
            return Status::hip_error("moe exl3 expert group upload", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        return out;
    }
    if (head.value().encoding != QuantizedEncoding::Mxfp4)
        return Status::unsupported("load_moe_expert_group: unsupported routed expert encoding",
                                   __FILE__, __LINE__);

    PlaneDraft w13_draft;
    Status st = gather_plane(reader, plan, true, w13_draft);
    if (!st.ok())
        return st;
    PlaneDraft w2_draft;
    st = gather_plane(reader, plan, false, w2_draft);
    if (!st.ok())
        return st;

    MatrixWeight host_w13;
    MatrixWeight host_w2;
    st = materialize_mxfp4_plane(plan, w13_draft, host_experts, host_arena, arena, stream,
                                "w13", out.w13, host_w13);
    if (!st.ok()) return st;
    st = materialize_mxfp4_plane(plan, w2_draft, host_experts, host_arena, arena, stream,
                                "w2", out.w2, host_w2);
    if (!st.ok()) return st;
    if (host_experts != 0u) {
        host_out->w13 = host_w13;
        host_out->w2 = host_w2;
    }
    const hipError_t err = hipStreamSynchronize(stream);
    if (err != hipSuccess)
        return Status::hip_error("moe expert group upload", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    return out;
}

}  // namespace

Result<MoeExpertGroupWeights> load_moe_expert_group(
    const QuantizedModelReader& reader, const MoeExpertGroupPlan& plan, GpuArena& arena,
    hipStream_t stream) {
    return load_moe_expert_group_impl(reader, plan, nullptr, 0u, nullptr, arena, stream);
}

Result<MoeExpertGroupWeights> load_moe_expert_group(
    const QuantizedModelReader& reader, const MoeExpertGroupPlan& plan, GpuArena& arena,
    hipStream_t stream, ::shelf::weights::PinnedHostArena& host_arena,
    std::uint32_t host_experts, MoeExpertHostPlanes& host) {
    return load_moe_expert_group_impl(reader, plan, &host_arena, host_experts, &host, arena,
                                      stream);
}

}  // namespace ::shelf::qwen35::moe
