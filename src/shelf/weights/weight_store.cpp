#include <shelf/weights/weight_store.h>

#include <shelf/core/gpu/staged_upload.h>
#include <shelf/core/memory/types.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/quantization/fp8/fp8.h>
#include <shelf/quantization/fp8/fp8_native.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/quantization/quant_format.h>
#include <shelf/weights/canonical_partition.h>
#include <shelf/weights/quant_codec.h>
#include <shelf/weights/weight_loader.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace shelf::weights {

namespace {

namespace fs = std::filesystem;
namespace qqb = shelf::quantization::bundle;
namespace qqm = shelf::quantization::manifest;

using shelf::gpu::GpuArena;
using shelf::gpu::Tensor;
using shelf::quantization::WeightFormat;
using shelf::quantization::bundle::ByteSpan;
using shelf::quantization::bundle::HfQuantMethod;
using shelf::quantization::bundle::QuantizedModelReader;
using shelf::quantization::bundle::QuantizedTensorView;
using shelf::quantization::manifest::QuantizedEncoding;

constexpr std::uint64_t kInt8W32Block = 32u;
constexpr float kInt8W32Max = 127.0f;
constexpr float kInt8W32MinScale = 0x1p-24f;

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16u;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

bool valid_fp16_nonnegative_finite(std::uint16_t bits) noexcept {
    if ((bits & 0x7C00u) == 0x7C00u) return false;
    if ((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u) return false;
    return true;
}

std::string strip_weight_suffix(const std::string& name) {
    static const std::string kSuffix = ".weight";
    if (name.size() > kSuffix.size() &&
        name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
        return name.substr(0, name.size() - kSuffix.size());
    }
    return name;
}

std::vector<std::size_t> contiguous_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1u);
    for (std::size_t i = shape.size(); i-- > 1u;) {
        strides[i - 1u] = strides[i] * shape[i];
    }
    return strides;
}

template <typename T>
Tensor alloc_typed_tensor(std::size_t bytes,
                          const std::vector<std::size_t>& shape,
                          const std::vector<std::size_t>& strides,
                          GpuArena& arena) {
    auto view = arena.allocate_aligned(bytes, 16u);
    if (!view.ok()) return {};
    auto tensor = Tensor::create<T>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

Status copy_h2d_blocking(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
    return shelf::gpu::staged_upload_h2d_blocking(dst, src, bytes, stream);
}

Status expect_span_bytes(const std::string& label, const ByteSpan& span, std::size_t expected) {
    if ((expected > 0u && span.data == nullptr) || span.size != expected) {
        return Status::invalid_argument(
            ("weight payload byte count mismatch: " + label).c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status quantize_bf16_to_int8_w32_host(const std::string& name,
                                      const void* src,
                                      std::uint64_t rows,
                                      std::uint64_t k,
                                      std::uint8_t* codes,
                                      shelf::fp16_t* scales) {
    const auto* in = static_cast<const shelf::bf16_t*>(src);
    const std::uint64_t blocks = k / kInt8W32Block;
    for (std::uint64_t r = 0; r < rows; ++r) {
        const shelf::bf16_t* row = in + r * k;
        for (std::uint64_t b = 0; b < blocks; ++b) {
            float values[kInt8W32Block];
            float amax = 0.0f;
            for (std::uint32_t i = 0; i < kInt8W32Block; ++i) {
                const float val = bf16_bits_to_f32(row[b * kInt8W32Block + i].data);
                if (!std::isfinite(val)) {
                    return Status::invalid_argument(
                        ("int8_w32 quantization encountered non-finite input: " + name).c_str(),
                        __FILE__, __LINE__);
                }
                values[i] = val;
                amax = std::max(amax, std::fabs(val));
            }
            const float raw = amax > 0.0f ? amax / kInt8W32Max : 1.0f;
            const shelf::fp16_t stored =
                shelf::f32_to_fp16(amax > 0.0f ? std::max(raw, kInt8W32MinScale) : 1.0f);
            const float stored_f32 = shelf::fp16_to_f32(stored);
            std::uint16_t stored_bits = 0u;
            std::memcpy(&stored_bits, &stored.value, sizeof(stored_bits));
            if ((stored_bits & 0x7C00u) == 0x7C00u || !std::isfinite(stored_f32) ||
                stored_f32 <= 0.0f) {
                return Status::invalid_argument(
                    ("int8_w32 quantization scale overflowed FP16: " + name).c_str(),
                    __FILE__, __LINE__);
            }
            const float inv = 1.0f / stored_f32;
            scales[r * blocks + b] = stored;
            std::uint8_t* out = codes + r * k + b * kInt8W32Block;
            for (std::uint32_t i = 0; i < kInt8W32Block; ++i) {
                const float scaled =
                    std::fmin(std::fmax(std::nearbyintf(values[i] * inv), -127.0f), 127.0f);
                out[i] = static_cast<std::uint8_t>(
                    static_cast<std::int8_t>(static_cast<std::int32_t>(scaled)));
            }
        }
    }
    return Status::make_ok();
}

bool is_shelf_bundle_dir(const std::string& model_dir) {
    const fs::path dir(model_dir);
    if (fs::exists(dir / qqm::kQuantizedMetadataFile)) {
        return true;
    }
    const fs::path config_path = dir / "config.json";
    if (!fs::exists(config_path)) return false;
    std::ifstream cf(config_path, std::ios::binary);
    if (!cf) return false;
    nlohmann::json config;
    try {
        cf >> config;
    } catch (const nlohmann::json::exception&) {
        return false;
    }
    return config.is_object() && config.contains("shelf_quantization");
}

Result<TensorPartitionDesc> make_nd_partition(const ShardSpec& shard,
                                              const std::vector<int64_t>& global_shape) {
    TensorPartitionDesc desc;
    if (shard.world_size <= 1u || shard.axis == PartitionAxis::Replicated) {
        return desc;
    }
    if (shard.rank >= shard.world_size) {
        return Status::invalid_argument("shard rank out of range", __FILE__, __LINE__);
    }
    if (global_shape.empty()) {
        return Status::invalid_argument("cannot partition empty shape", __FILE__, __LINE__);
    }
    desc.index = shard.rank;
    desc.count = shard.world_size;
    desc.global_shape = global_shape;

    switch (shard.axis) {
        case PartitionAxis::Replicated:
            return desc;
        case PartitionAxis::ColParallel:
        case PartitionAxis::VocabRowParallel: {
            desc.axis = 0;
            const std::uint64_t dim = static_cast<std::uint64_t>(global_shape[0]);
            if (shard.axis == PartitionAxis::ColParallel) {
                if (dim == 0u) {
                    return Status::unsupported(
                        "ColParallel dimension must be divisible by world_size",
                        __FILE__, __LINE__);
                }
                if (shard.pad_rows_align != 0u) {
                    const std::uint64_t align =
                        static_cast<std::uint64_t>(shard.pad_rows_align) * shard.world_size;
                    const std::uint64_t padded_dim = ((dim + align - 1u) / align) * align;
                    desc.global_shape[0] = static_cast<int64_t>(padded_dim);
                    const std::uint64_t extent = padded_dim / shard.world_size;
                    desc.ranges.push_back(TensorPartitionRange{shard.rank * extent, extent});
                } else {
                    if ((dim % shard.world_size) != 0u) {
                        return Status::unsupported(
                            "ColParallel dimension must be divisible by world_size",
                            __FILE__, __LINE__);
                    }
                    const std::uint64_t extent = dim / shard.world_size;
                    desc.ranges.push_back(TensorPartitionRange{shard.rank * extent, extent});
                }
            } else {
                const std::uint64_t base = dim / shard.world_size;
                const std::uint64_t rem = dim % shard.world_size;
                const std::uint64_t offset =
                    shard.rank * base + std::min<std::uint64_t>(shard.rank, rem);
                const std::uint64_t extent = base + (shard.rank < rem ? 1u : 0u);
                if (extent == 0u) {
                    return Status::invalid_argument(
                        "VocabRowParallel shard has zero extent", __FILE__, __LINE__);
                }
                desc.ranges.push_back(TensorPartitionRange{offset, extent});
            }
            break;
        }
        case PartitionAxis::RowParallel: {
            if (global_shape.size() < 2u) {
                return Status::invalid_argument(
                    "RowParallel requires at least a 2D tensor", __FILE__, __LINE__);
            }
            desc.axis = static_cast<int32_t>(global_shape.size() - 1u);
            const std::uint64_t dim = static_cast<std::uint64_t>(global_shape.back());
            if (dim == 0u || (dim % shard.world_size) != 0u) {
                return Status::unsupported(
                    "RowParallel dimension must be divisible by world_size",
                    __FILE__, __LINE__);
            }
            const std::uint64_t extent = dim / shard.world_size;
            desc.ranges.push_back(TensorPartitionRange{shard.rank * extent, extent});
            break;
        }
        case PartitionAxis::QkvInterleavedCol:
        case PartitionAxis::GatedPairCol: {
            desc.axis = 0;
            std::vector<std::uint32_t> groups = shard.group_sizes;
            if (groups.empty()) {
                if (shard.axis == PartitionAxis::GatedPairCol &&
                    (static_cast<std::uint64_t>(global_shape[0]) % 2u) == 0u &&
                    global_shape[0] > 0) {
                    const std::uint32_t half = static_cast<std::uint32_t>(global_shape[0] / 2);
                    groups = {half, half};
                } else {
                    return Status::invalid_argument(
                        "interleaved column partition requires group_sizes", __FILE__, __LINE__);
                }
            }
            std::uint64_t cursor = 0u;
            for (const std::uint32_t g : groups) {
                if (g == 0u || (g % shard.world_size) != 0u) {
                    return Status::unsupported(
                        "interleaved group size must be divisible by world_size",
                        __FILE__, __LINE__);
                }
                const std::uint64_t local_g = g / shard.world_size;
                desc.ranges.push_back(
                    TensorPartitionRange{cursor + shard.rank * local_g, local_g});
                cursor += g;
            }
            if (cursor != static_cast<std::uint64_t>(global_shape[0])) {
                return Status::invalid_argument(
                    "interleaved group_sizes sum does not match global row dimension",
                    __FILE__, __LINE__);
            }
            break;
        }
    }

    Status st = validate_tensor_partition(desc);
    if (!st.ok()) return st;
    return desc;
}

bool shard_is_active(const ShardSpec& shard) noexcept {
    return shard.world_size > 1u && shard.axis != PartitionAxis::Replicated;
}

Status resolve_expert_counts(const ExpertGroupLoadRequest& req,
                             std::uint32_t available_experts,
                             std::uint32_t& out_expert_count,
                             std::uint32_t& out_vram_experts,
                             std::uint32_t& out_host_experts) {
    out_expert_count = req.expert_count != 0u ? req.expert_count : available_experts;
    if (out_expert_count == 0u || out_expert_count > available_experts) {
        return Status::invalid_argument("invalid expert_count in ExpertGroupLoadRequest",
                                        __FILE__, __LINE__);
    }
    if (req.vram_expert_count == 0u || req.vram_expert_count == out_expert_count) {
        out_vram_experts = out_expert_count;
        out_host_experts = 0u;
        return Status::make_ok();
    }
    if (req.vram_expert_count > out_expert_count) {
        return Status::invalid_argument("vram_expert_count exceeds expert_count",
                                        __FILE__, __LINE__);
    }
    out_vram_experts = req.vram_expert_count;
    out_host_experts = out_expert_count - out_vram_experts;
    return Status::make_ok();
}

Status partition_expert_view_if_needed(const QuantizedTensorView& src,
                                       const ShardSpec& tp_shard,
                                       OwnedCanonicalTensor& owned,
                                       QuantizedTensorView& local,
                                       const QuantizedTensorView*& out) {
    if (!shard_is_active(tp_shard)) {
        out = &src;
        return Status::make_ok();
    }
    auto desc_res = make_nd_partition(tp_shard, src.logical_shape);
    if (!desc_res.ok()) return desc_res.status();
    Status st = materialize_rank_local_canonical(desc_res.value(), src, owned, local);
    if (!st.ok()) return st;
    out = &local;
    return Status::make_ok();
}

class Bf16Codec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Bf16; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView& v,
                                     const PlacementPolicy& policy,
                                     GpuArena& arena,
                                     PinnedHostArena* host_arena,
                                     hipStream_t stream) const override {
        if (v.logical_shape.size() != 2u) {
            return Status::invalid_argument(
                ("bf16 matrix must be 2D: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t m = static_cast<std::uint64_t>(v.logical_shape[0]);
        const std::uint64_t k = static_cast<std::uint64_t>(v.logical_shape[1]);
        if (m == 0u || k == 0u) {
            return Status::invalid_argument(
                ("bf16 matrix must be non-empty: " + v.name).c_str(), __FILE__, __LINE__);
        }
        Status st = expect_span_bytes(v.name + " data", v.data, static_cast<std::size_t>(m * k * 2u));
        if (!st.ok()) return st;

        MatrixWeight w;
        w.rows = static_cast<std::uint32_t>(m);
        w.cols = static_cast<std::uint32_t>(k);
        w.k_padded = static_cast<std::uint32_t>(k);

        if (policy.allow_int8_w32_compress && (k % 128u) == 0u) {
            const std::uint64_t blocks = k / kInt8W32Block;
            std::vector<std::uint8_t> codes(static_cast<std::size_t>(m * k));
            std::vector<shelf::fp16_t> scales(static_cast<std::size_t>(m * blocks));
            st = quantize_bf16_to_int8_w32_host(v.name, v.data.data, m, k, codes.data(),
                                                scales.data());
            if (!st.ok()) return st;
            w.encoding = MatrixEncoding::Int8W32;
            w.codes_row_stride_bytes = static_cast<std::uint32_t>(k);
            w.scale_row_stride_bytes = static_cast<std::uint32_t>(blocks * sizeof(shelf::fp16_t));
            w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
            if (policy.primary == ResidencyKind::PinnedHostUnified) {
                if (host_arena == nullptr) {
                    return Status::invalid_argument("pinned host arena is required", __FILE__, __LINE__);
                }
                void* host_codes = nullptr;
                void* host_scales = nullptr;
                st = host_arena->allocate(codes.size(), &host_codes);
                if (!st.ok()) return st;
                st = host_arena->allocate(scales.size() * sizeof(shelf::fp16_t), &host_scales);
                if (!st.ok()) return st;
                std::memcpy(host_codes, codes.data(), codes.size());
                std::memcpy(host_scales, scales.data(), scales.size() * sizeof(shelf::fp16_t));
                w.host_resident = true;
                w.residency = ResidencyKind::PinnedHostUnified;
                w.host_codes = host_codes;
                w.host_scales = host_scales;
                apply_default_compute_spec(w);
                return w;
            }
            w.codes = alloc_typed_tensor<std::uint8_t>(
                codes.size(), {static_cast<std::size_t>(m), static_cast<std::size_t>(k)},
                {static_cast<std::size_t>(k), 1u}, arena);
            if (w.codes.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("int8_w32 codes allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.codes.data<void>(), codes.data(), codes.size(), stream);
            if (!st.ok()) return st;
            w.scales = alloc_typed_tensor<std::uint16_t>(
                scales.size() * sizeof(shelf::fp16_t),
                {static_cast<std::size_t>(m), static_cast<std::size_t>(blocks)},
                {static_cast<std::size_t>(blocks), 1u}, arena);
            if (w.scales.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("int8_w32 scales allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.scales.data<void>(), scales.data(),
                                   scales.size() * sizeof(shelf::fp16_t), stream);
            if (!st.ok()) return st;
            apply_default_compute_spec(w);
            return w;
        }

        w.encoding = MatrixEncoding::Bf16;
        if (policy.primary == ResidencyKind::PinnedHostUnified) {
            if (host_arena == nullptr) {
                return Status::invalid_argument("pinned host arena is required", __FILE__, __LINE__);
            }
            void* host = nullptr;
            st = host_arena->allocate(static_cast<std::size_t>(m * k * 2u), &host);
            if (!st.ok()) return st;
            std::memcpy(host, v.data.data, static_cast<std::size_t>(m * k * 2u));
            w.host_resident = true;
            w.residency = ResidencyKind::PinnedHostUnified;
            w.host_payload = host;
            apply_default_compute_spec(w);
            return w;
        }

        w.bf16 = alloc_typed_tensor<std::uint16_t>(
            static_cast<std::size_t>(m * k * 2u),
            {static_cast<std::size_t>(m), static_cast<std::size_t>(k)},
            {static_cast<std::size_t>(k), 1u}, arena);
        if (w.bf16.ndim() == 0u) {
            return Status::insufficient_memory(
                ("bf16 matrix allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.bf16.data<void>(), v.data.data, v.data.size, stream);
        if (!st.ok()) return st;
        apply_default_compute_spec(w);
        return w;
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>& primary_views,
        const std::vector<QuantizedTensorView>* fused_second_views,
        const ExpertGroupLoadRequest& req,
        GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream) const override {
        if (primary_views.empty()) {
            return Status::invalid_argument("bf16 expert group has no views", __FILE__, __LINE__);
        }
        if (primary_views.size() == 1u && primary_views[0].logical_shape.size() == 3u &&
            fused_second_views == nullptr) {
            const auto& v = primary_views[0];
            const std::uint32_t total = static_cast<std::uint32_t>(v.logical_shape[0]);
            const std::uint32_t n = static_cast<std::uint32_t>(v.logical_shape[1]);
            const std::uint32_t k = static_cast<std::uint32_t>(v.logical_shape[2]);
            const std::uint32_t count = req.expert_count != 0u ? req.expert_count : total;
            if (req.expert_begin >= total || count == 0u || count > total - req.expert_begin) {
                return Status::invalid_argument("bf16 rank-3 expert range out of bounds",
                                                __FILE__, __LINE__);
            }
            const std::uint64_t unit_bytes = static_cast<std::uint64_t>(n) * k * sizeof(std::uint16_t);
            Status st = expect_span_bytes(v.name, v.data, static_cast<std::size_t>(unit_bytes * total));
            if (!st.ok()) return st;
            std::uint32_t expert_count = 0u, vram_experts = 0u, host_experts = 0u;
            st = resolve_expert_counts(req, count, expert_count, vram_experts, host_experts);
            if (!st.ok()) return st;

            const auto* base = static_cast<const std::uint8_t*>(v.data.data) +
                               static_cast<std::size_t>(req.expert_begin) * unit_bytes;
            ExpertGroupWeights out;
            MatrixWeight& w = out.vram_plane;
            w.encoding = MatrixEncoding::Bf16;
            w.experts = vram_experts;
            w.rows = n;
            w.cols = k;
            w.k_padded = k;
            w.bf16 = alloc_typed_tensor<std::uint16_t>(
                static_cast<std::size_t>(unit_bytes * vram_experts),
                {vram_experts, n, k}, {static_cast<std::size_t>(n) * k, k, 1u}, arena);
            if (w.bf16.ndim() == 0u) {
                return Status::insufficient_memory("bf16 expert vram allocation failed",
                                                   __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.bf16.data<void>(), base,
                                   static_cast<std::size_t>(unit_bytes * vram_experts), stream);
            if (!st.ok()) return st;
            apply_default_compute_spec(w);

            if (host_experts > 0u) {
                if (host_arena == nullptr) {
                    return Status::invalid_argument("host arena required for bf16 expert offload",
                                                    __FILE__, __LINE__);
                }
                MatrixWeight hw;
                hw.encoding = MatrixEncoding::Bf16;
                hw.experts = host_experts;
                hw.rows = n;
                hw.cols = k;
                hw.k_padded = k;
                void* host_ptr = nullptr;
                st = host_arena->allocate(static_cast<std::size_t>(unit_bytes * host_experts),
                                          &host_ptr);
                if (!st.ok()) return st;
                std::memcpy(host_ptr, base + static_cast<std::size_t>(unit_bytes * vram_experts),
                            static_cast<std::size_t>(unit_bytes * host_experts));
                hw.host_resident = true;
                hw.residency = ResidencyKind::PinnedHostUnified;
                hw.host_payload = host_ptr;
                apply_default_compute_spec(hw);
                out.host_plane = std::move(hw);
            }
            return out;
        }

        const bool fused = fused_second_views != nullptr && !fused_second_views->empty();
        if (fused && fused_second_views->size() != primary_views.size()) {
            return Status::invalid_argument("bf16 fused expert view count mismatch",
                                            __FILE__, __LINE__);
        }
        std::uint32_t expert_count = 0u, vram_experts = 0u, host_experts = 0u;
        Status st = resolve_expert_counts(req, static_cast<std::uint32_t>(primary_views.size()),
                                          expert_count, vram_experts, host_experts);
        if (!st.ok()) return st;

        std::uint32_t local_rows = 0u;
        std::uint32_t local_cols = 0u;
        std::uint64_t expert_bytes = 0u;
        ExpertGroupWeights out;
        std::uint8_t* host_ptr = nullptr;

        for (std::uint32_t e = 0; e < expert_count; ++e) {
            OwnedCanonicalTensor own1, own2;
            QuantizedTensorView loc1, loc2;
            const QuantizedTensorView* v1 = nullptr;
            const QuantizedTensorView* v2 = nullptr;
            st = partition_expert_view_if_needed(primary_views[e], req.tp_shard, own1, loc1, v1);
            if (!st.ok()) return st;
            if (v1->logical_shape.size() != 2u) {
                return Status::invalid_argument("bf16 expert tensor must be 2D", __FILE__, __LINE__);
            }
            const std::uint32_t r1 = static_cast<std::uint32_t>(v1->logical_shape[0]);
            const std::uint32_t c1 = static_cast<std::uint32_t>(v1->logical_shape[1]);
            std::uint32_t r_total = r1;
            if (fused) {
                st = partition_expert_view_if_needed((*fused_second_views)[e], req.tp_shard,
                                                     own2, loc2, v2);
                if (!st.ok()) return st;
                if (v2->logical_shape.size() != 2u ||
                    static_cast<std::uint32_t>(v2->logical_shape[1]) != c1) {
                    return Status::invalid_argument("bf16 fused expert shape mismatch",
                                                    __FILE__, __LINE__);
                }
                r_total += static_cast<std::uint32_t>(v2->logical_shape[0]);
            }
            if (e == 0u) {
                local_rows = r_total;
                local_cols = c1;
                expert_bytes = static_cast<std::uint64_t>(local_rows) * local_cols * 2u;
                MatrixWeight& w = out.vram_plane;
                w.encoding = MatrixEncoding::Bf16;
                w.experts = vram_experts;
                w.rows = local_rows;
                w.cols = local_cols;
                w.k_padded = local_cols;
                w.bf16 = alloc_typed_tensor<std::uint16_t>(
                    static_cast<std::size_t>(expert_bytes * vram_experts),
                    {vram_experts, local_rows, local_cols},
                    {static_cast<std::size_t>(local_rows) * local_cols, local_cols, 1u}, arena);
                if (w.bf16.ndim() == 0u) {
                    return Status::insufficient_memory("bf16 expert vram allocation failed",
                                                       __FILE__, __LINE__);
                }
                apply_default_compute_spec(w);
                if (host_experts > 0u) {
                    if (host_arena == nullptr) {
                        return Status::invalid_argument("host arena required for bf16 expert offload",
                                                        __FILE__, __LINE__);
                    }
                    void* ptr = nullptr;
                    st = host_arena->allocate(static_cast<std::size_t>(expert_bytes * host_experts),
                                              &ptr);
                    if (!st.ok()) return st;
                    host_ptr = static_cast<std::uint8_t*>(ptr);
                    MatrixWeight hw;
                    hw.encoding = MatrixEncoding::Bf16;
                    hw.experts = host_experts;
                    hw.rows = local_rows;
                    hw.cols = local_cols;
                    hw.k_padded = local_cols;
                    hw.host_resident = true;
                    hw.residency = ResidencyKind::PinnedHostUnified;
                    hw.host_payload = host_ptr;
                    apply_default_compute_spec(hw);
                    out.host_plane = std::move(hw);
                }
            } else if (r_total != local_rows || c1 != local_cols) {
                return Status::invalid_argument("bf16 expert geometry differs inside group",
                                                __FILE__, __LINE__);
            }

            const std::size_t b1 = static_cast<std::size_t>(r1) * c1 * 2u;
            st = expect_span_bytes(v1->name, v1->data, b1);
            if (!st.ok()) return st;
            std::size_t b2 = 0u;
            if (fused) {
                b2 = static_cast<std::size_t>(v2->logical_shape[0]) * c1 * 2u;
                st = expect_span_bytes(v2->name, v2->data, b2);
                if (!st.ok()) return st;
            }
            if (e < vram_experts) {
                auto* dst = out.vram_plane.bf16.data<std::uint8_t>() +
                            static_cast<std::size_t>(e) * expert_bytes;
                st = copy_h2d_blocking(dst, v1->data.data, b1, stream);
                if (!st.ok()) return st;
                if (fused) {
                    st = copy_h2d_blocking(dst + b1, v2->data.data, b2, stream);
                    if (!st.ok()) return st;
                }
            } else {
                const std::uint32_t slot = e - vram_experts;
                auto* dst = host_ptr + static_cast<std::size_t>(slot) * expert_bytes;
                std::memcpy(dst, v1->data.data, b1);
                if (fused) std::memcpy(dst + b1, v2->data.data, b2);
            }
        }
        return out;
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Bf16;
        req.max_k = weight.cols;
        req.max_n = weight.rows;
        return req;
    }
};

class Fp8Block128Codec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Fp8Block128; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView& v,
                                     const PlacementPolicy& policy,
                                     GpuArena& arena,
                                     PinnedHostArena*,
                                     hipStream_t stream) const override {
        if (v.logical_shape.size() != 2u) {
            return Status::invalid_argument(
                ("fp8 block128 matrix must be 2D: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t m = static_cast<std::uint64_t>(v.logical_shape[0]);
        const std::uint64_t k = static_cast<std::uint64_t>(v.logical_shape[1]);
        const std::uint64_t kp = static_cast<std::uint64_t>(v.k_padded);
        if (m == 0u || k == 0u || kp < k || (kp % 128u) != 0u) {
            return Status::invalid_argument(
                ("fp8 block128 matrix geometry invalid: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t scale_block_k = v.scale_block_k != 0u ? v.scale_block_k : 128u;
        const std::uint64_t scale_n = (m + 127u) / 128u;
        const std::uint64_t scale_k = kp / scale_block_k;
        Status st = expect_span_bytes(v.name + " codes", v.codes, static_cast<std::size_t>(m * kp));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " scales", v.metadata1,
                               static_cast<std::size_t>(scale_n * scale_k * sizeof(float)));
        if (!st.ok()) return st;

        quantization::fp8::Fp8BlockCanonicalView cv;
        cv.batch = 1u;
        cv.n = m;
        cv.padded_k = kp;
        cv.codes = static_cast<const std::uint8_t*>(v.codes.data);
        cv.codes_bytes = v.codes.size;
        cv.scales = reinterpret_cast<const float*>(v.metadata1.data);
        cv.scales_bytes = v.metadata1.size;
        cv.scale_n = scale_n;
        cv.scale_k = scale_k;
        cv.scale_block_k = scale_block_k;
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("fp8 block128 canonical payload invalid: " + v.name).c_str(), __FILE__, __LINE__);
        }

        MatrixWeight w;
        w.encoding = MatrixEncoding::Fp8Finegrained;
        w.rows = static_cast<std::uint32_t>(m);
        w.cols = static_cast<std::uint32_t>(k);
        w.k_padded = static_cast<std::uint32_t>(kp);
        w.weight_scale_group = static_cast<std::uint32_t>(scale_block_k);

        if (!policy.preshuffle) {
            w.codes = alloc_typed_tensor<std::uint8_t>(
                v.codes.size, {static_cast<std::size_t>(m), static_cast<std::size_t>(kp)},
                {static_cast<std::size_t>(kp), 1u}, arena);
            if (w.codes.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("fp8 codes allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.codes.data<void>(), v.codes.data, v.codes.size, stream);
            if (!st.ok()) return st;
            w.scales = alloc_typed_tensor<float>(
                v.metadata1.size,
                {static_cast<std::size_t>(scale_n), static_cast<std::size_t>(scale_k)},
                {static_cast<std::size_t>(scale_k), 1u}, arena);
            if (w.scales.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("fp8 scales allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.scales.data<void>(), v.metadata1.data, v.metadata1.size, stream);
            if (!st.ok()) return st;
            w.codes_row_stride_bytes = static_cast<std::uint32_t>(kp);
            w.scale_row_stride_bytes = static_cast<std::uint32_t>(scale_k * sizeof(float));
            w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
            apply_default_compute_spec(w);
            return w;
        }

        quantization::fp8::Fp8NativeHost native;
        if (!quantization::fp8::preshuffle_fp8_native(cv, native)) {
            return Status::invalid_argument(
                ("fp8 block128 preshuffle failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        w.codes = alloc_typed_tensor<std::uint8_t>(
            native.codes_bytes,
            {static_cast<std::size_t>(native.rows / 16u),
             static_cast<std::size_t>(native.codes_row_stride_bytes)},
            {static_cast<std::size_t>(native.codes_row_stride_bytes), 1u}, arena);
        if (w.codes.ndim() == 0u) {
            return Status::insufficient_memory(
                ("fp8 native codes allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.codes.data<void>(), native.codes.get(), native.codes_bytes, stream);
        if (!st.ok()) return st;
        w.scales = alloc_typed_tensor<float>(
            native.scale_count * sizeof(float),
            {static_cast<std::size_t>(native.scale_n), static_cast<std::size_t>(native.scale_k)},
            {static_cast<std::size_t>(native.scale_k), 1u}, arena);
        if (w.scales.ndim() == 0u) {
            return Status::insufficient_memory(
                ("fp8 native scales allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.scales.data<void>(), native.scales.get(),
                               native.scale_count * sizeof(float), stream);
        if (!st.ok()) return st;
        w.codes_row_stride_bytes = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
        w.scale_row_stride_bytes = static_cast<std::uint32_t>(native.scale_k * sizeof(float));
        w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
        w.preshuffled = true;
        apply_default_compute_spec(w);
        return w;
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>& primary_views,
        const std::vector<QuantizedTensorView>* fused_second_views,
        const ExpertGroupLoadRequest& req,
        GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream) const override {
        if (primary_views.empty()) {
            return Status::invalid_argument("fp8 expert group has no views", __FILE__, __LINE__);
        }
        if (primary_views.size() == 1u && primary_views[0].logical_shape.size() == 3u &&
            fused_second_views == nullptr) {
            const auto& v = primary_views[0];
            const std::uint32_t total = static_cast<std::uint32_t>(v.logical_shape[0]);
            const std::uint32_t n = static_cast<std::uint32_t>(v.logical_shape[1]);
            const std::uint32_t k = static_cast<std::uint32_t>(v.logical_shape[2]);
            const std::uint32_t count = req.expert_count != 0u ? req.expert_count : total;
            if (req.expert_begin >= total || count == 0u || count > total - req.expert_begin ||
                (k % 128u) != 0u) {
                return Status::invalid_argument("fp8 rank-3 expert range invalid", __FILE__, __LINE__);
            }
            const std::uint64_t scale_n = (n + 127u) / 128u;
            const std::uint64_t scale_k = k / 128u;
            const std::uint64_t c_unit = static_cast<std::uint64_t>(n) * k;
            const std::uint64_t s_unit = scale_n * scale_k * sizeof(float);
            Status st = expect_span_bytes(v.name + " codes", v.codes,
                                          static_cast<std::size_t>(c_unit * total));
            if (!st.ok()) return st;
            st = expect_span_bytes(v.name + " scales", v.metadata1,
                                   static_cast<std::size_t>(s_unit * total));
            if (!st.ok()) return st;
            std::vector<QuantizedTensorView> sliced(count);
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::uint32_t idx = req.expert_begin + i;
                sliced[i].name = v.name;
                sliced[i].encoding = QuantizedEncoding::Fp8;
                sliced[i].logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
                sliced[i].k_padded = static_cast<int64_t>(k);
                sliced[i].scale_block_n = 128u;
                sliced[i].scale_block_k = 128u;
                sliced[i].codes = ByteSpan{
                    static_cast<const std::uint8_t*>(v.codes.data) + idx * c_unit,
                    static_cast<std::size_t>(c_unit)};
                sliced[i].metadata1 = ByteSpan{
                    static_cast<const std::uint8_t*>(v.metadata1.data) + idx * s_unit,
                    static_cast<std::size_t>(s_unit)};
            }
            return load_expert_group(sliced, nullptr, req, arena, host_arena, stream);
        }

        const bool fused = fused_second_views != nullptr && !fused_second_views->empty();
        if (fused && fused_second_views->size() != primary_views.size()) {
            return Status::invalid_argument("fp8 fused expert view count mismatch",
                                            __FILE__, __LINE__);
        }
        std::uint32_t expert_count = 0u, vram_experts = 0u, host_experts = 0u;
        Status st = resolve_expert_counts(req, static_cast<std::uint32_t>(primary_views.size()),
                                          expert_count, vram_experts, host_experts);
        if (!st.ok()) return st;

        ExpertGroupWeights out;
        std::uint32_t local_n = 0u;
        std::uint32_t local_k = 0u;
        std::uint64_t codes_per_expert = 0u;
        std::uint64_t scales_per_expert = 0u;
        std::uint8_t* host_codes = nullptr;
        std::uint8_t* host_scales = nullptr;
        std::vector<std::uint8_t> fused_codes;
        std::vector<float> fused_scales;

        for (std::uint32_t local = 0; local < expert_count; ++local) {
            OwnedCanonicalTensor own1, own2;
            QuantizedTensorView loc1, loc2;
            const QuantizedTensorView* v1 = nullptr;
            const QuantizedTensorView* v2 = nullptr;
            st = partition_expert_view_if_needed(primary_views[local], req.tp_shard, own1, loc1, v1);
            if (!st.ok()) return st;
            if (v1->encoding != QuantizedEncoding::Fp8 || v1->logical_shape.size() != 2u) {
                return Status::unsupported("fp8 expert view must be 2D FP8", __FILE__, __LINE__);
            }
            const std::uint32_t n1 = static_cast<std::uint32_t>(v1->logical_shape[0]);
            const std::uint32_t k1 = static_cast<std::uint32_t>(v1->logical_shape[1]);
            if ((k1 % 128u) != 0u || static_cast<std::uint32_t>(v1->k_padded) != k1) {
                return Status::invalid_argument("fp8 expert K must be 128-aligned", __FILE__, __LINE__);
            }

            std::uint32_t cur_n = n1;
            const std::uint8_t* c_ptr = static_cast<const std::uint8_t*>(v1->codes.data);
            const float* s_ptr = reinterpret_cast<const float*>(v1->metadata1.data);
            std::uint64_t c_bytes = static_cast<std::uint64_t>(n1) * k1;
            std::uint64_t scale_n = (n1 + 127u) / 128u;
            const std::uint64_t scale_k = k1 / 128u;
            std::uint64_t s_bytes = scale_n * scale_k * sizeof(float);
            st = expect_span_bytes(v1->name + " codes", v1->codes, static_cast<std::size_t>(c_bytes));
            if (!st.ok()) return st;
            st = expect_span_bytes(v1->name + " scales", v1->metadata1, static_cast<std::size_t>(s_bytes));
            if (!st.ok()) return st;

            if (fused) {
                if ((n1 % 128u) != 0u) {
                    return Status::invalid_argument(
                        "fp8 fused experts require first matrix N to be 128-aligned",
                        __FILE__, __LINE__);
                }
                st = partition_expert_view_if_needed((*fused_second_views)[local], req.tp_shard,
                                                     own2, loc2, v2);
                if (!st.ok()) return st;
                if (v2->encoding != QuantizedEncoding::Fp8 || v2->logical_shape.size() != 2u ||
                    static_cast<std::uint32_t>(v2->logical_shape[1]) != k1) {
                    return Status::invalid_argument("fp8 fused expert shape mismatch",
                                                    __FILE__, __LINE__);
                }
                const std::uint32_t n2 = static_cast<std::uint32_t>(v2->logical_shape[0]);
                const std::uint64_t c2_bytes = static_cast<std::uint64_t>(n2) * k1;
                const std::uint64_t sn2 = (n2 + 127u) / 128u;
                const std::uint64_t s2_bytes = sn2 * scale_k * sizeof(float);
                st = expect_span_bytes(v2->name + " codes", v2->codes, static_cast<std::size_t>(c2_bytes));
                if (!st.ok()) return st;
                st = expect_span_bytes(v2->name + " scales", v2->metadata1, static_cast<std::size_t>(s2_bytes));
                if (!st.ok()) return st;

                fused_codes.resize(static_cast<std::size_t>(c_bytes + c2_bytes));
                std::memcpy(fused_codes.data(), v1->codes.data, static_cast<std::size_t>(c_bytes));
                std::memcpy(fused_codes.data() + c_bytes, v2->codes.data, static_cast<std::size_t>(c2_bytes));
                fused_scales.resize(static_cast<std::size_t>((scale_n + sn2) * scale_k));
                std::memcpy(fused_scales.data(), v1->metadata1.data, static_cast<std::size_t>(s_bytes));
                std::memcpy(fused_scales.data() + scale_n * scale_k, v2->metadata1.data,
                            static_cast<std::size_t>(s2_bytes));
                cur_n = n1 + n2;
                c_ptr = fused_codes.data();
                s_ptr = fused_scales.data();
                c_bytes += c2_bytes;
                scale_n += sn2;
                s_bytes += s2_bytes;
            }

            quantization::fp8::Fp8BlockCanonicalView cv;
            cv.batch = 1u;
            cv.n = cur_n;
            cv.padded_k = k1;
            cv.codes = c_ptr;
            cv.codes_bytes = c_bytes;
            cv.scales = s_ptr;
            cv.scales_bytes = s_bytes;
            cv.scale_n = scale_n;
            cv.scale_k = scale_k;
            cv.scale_block_k = 128u;
            if (!cv.validate()) {
                return Status::invalid_argument("fp8 expert canonical payload invalid",
                                                __FILE__, __LINE__);
            }

            const void* upload_codes = c_ptr;
            const void* upload_scales = s_ptr;
            std::uint64_t cur_codes_bytes = c_bytes;
            std::uint64_t cur_scales_bytes = s_bytes;
            std::uint32_t row_stride = k1;
            quantization::fp8::Fp8NativeHost native;
            if (req.vram_policy.preshuffle) {
                if (!quantization::fp8::preshuffle_fp8_native(cv, native)) {
                    return Status::invalid_argument("fp8 expert preshuffle failed",
                                                    __FILE__, __LINE__);
                }
                upload_codes = native.codes.get();
                upload_scales = native.scales.get();
                cur_codes_bytes = native.codes_bytes;
                cur_scales_bytes = native.scale_count * sizeof(float);
                row_stride = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
            }

            if (local == 0u) {
                local_n = cur_n;
                local_k = k1;
                codes_per_expert = cur_codes_bytes;
                scales_per_expert = cur_scales_bytes;
                MatrixWeight& w = out.vram_plane;
                w.encoding = MatrixEncoding::Fp8Finegrained;
                w.rows = local_n;
                w.cols = local_k;
                w.k_padded = local_k;
                w.experts = vram_experts;
                w.weight_scale_group = 128u;
                w.preshuffled = req.vram_policy.preshuffle;
                w.codes_row_stride_bytes = row_stride;
                w.scale_row_stride_bytes = static_cast<std::uint32_t>(scale_k * sizeof(float));
                w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
                w.codes_batch_stride_bytes = codes_per_expert;
                w.scales_batch_stride_bytes = scales_per_expert;
                w.codes = alloc_typed_tensor<std::uint8_t>(
                    static_cast<std::size_t>(codes_per_expert * vram_experts),
                    {vram_experts, static_cast<std::size_t>(codes_per_expert)},
                    {static_cast<std::size_t>(codes_per_expert), 1u}, arena);
                if (w.codes.ndim() == 0u) {
                    return Status::insufficient_memory("fp8 expert codes allocation failed",
                                                       __FILE__, __LINE__);
                }
                const std::size_t scale_elems = static_cast<std::size_t>(scales_per_expert / sizeof(float));
                w.scales = alloc_typed_tensor<float>(
                    static_cast<std::size_t>(scales_per_expert * vram_experts),
                    {vram_experts, scale_elems}, {scale_elems, 1u}, arena);
                if (w.scales.ndim() == 0u) {
                    return Status::insufficient_memory("fp8 expert scales allocation failed",
                                                       __FILE__, __LINE__);
                }
                apply_default_compute_spec(w);

                if (host_experts > 0u) {
                    if (host_arena == nullptr) {
                        return Status::invalid_argument("host arena required for fp8 expert offload",
                                                        __FILE__, __LINE__);
                    }
                    void* hc = nullptr;
                    void* hs = nullptr;
                    st = host_arena->allocate(static_cast<std::size_t>(codes_per_expert * host_experts),
                                              &hc);
                    if (!st.ok()) return st;
                    st = host_arena->allocate(static_cast<std::size_t>(scales_per_expert * host_experts),
                                              &hs);
                    if (!st.ok()) return st;
                    host_codes = static_cast<std::uint8_t*>(hc);
                    host_scales = static_cast<std::uint8_t*>(hs);
                    MatrixWeight hw;
                    hw.encoding = MatrixEncoding::Fp8Finegrained;
                    hw.rows = local_n;
                    hw.cols = local_k;
                    hw.k_padded = local_k;
                    hw.experts = host_experts;
                    hw.weight_scale_group = 128u;
                    hw.preshuffled = w.preshuffled;
                    hw.codes_row_stride_bytes = w.codes_row_stride_bytes;
                    hw.scale_row_stride_bytes = w.scale_row_stride_bytes;
                    hw.storage_scale_stride_bytes = w.storage_scale_stride_bytes;
                    hw.codes_batch_stride_bytes = codes_per_expert;
                    hw.scales_batch_stride_bytes = scales_per_expert;
                    hw.host_resident = true;
                    hw.residency = ResidencyKind::PinnedHostUnified;
                    hw.host_codes = host_codes;
                    hw.host_scales = host_scales;
                    apply_default_compute_spec(hw);
                    out.host_plane = std::move(hw);
                }
            } else if (cur_n != local_n || k1 != local_k ||
                       cur_codes_bytes != codes_per_expert ||
                       cur_scales_bytes != scales_per_expert) {
                return Status::invalid_argument("fp8 expert geometry differs inside layer",
                                                __FILE__, __LINE__);
            }

            if (local < vram_experts) {
                st = copy_h2d_blocking(
                    out.vram_plane.codes.data<std::uint8_t>() +
                        static_cast<std::size_t>(local) * codes_per_expert,
                    upload_codes, static_cast<std::size_t>(codes_per_expert), stream);
                if (!st.ok()) return st;
                st = copy_h2d_blocking(
                    out.vram_plane.scales.data<std::uint8_t>() +
                        static_cast<std::size_t>(local) * scales_per_expert,
                    upload_scales, static_cast<std::size_t>(scales_per_expert), stream);
                if (!st.ok()) return st;
            } else {
                const std::uint32_t slot = local - vram_experts;
                std::memcpy(host_codes + static_cast<std::size_t>(slot) * codes_per_expert,
                            upload_codes, static_cast<std::size_t>(codes_per_expert));
                std::memcpy(host_scales + static_cast<std::size_t>(slot) * scales_per_expert,
                            upload_scales, static_cast<std::size_t>(scales_per_expert));
            }
        }
        return out;
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t max_batch_rows) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Fp8Block128;
        req.max_k = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        req.max_n = weight.rows;
        const std::uint64_t rows = max_batch_rows;
        const std::uint64_t blocks_k = (req.max_k + 127u) / 128u;
        req.staging_bytes = rows * req.max_k + rows * blocks_k * sizeof(float);
        return req;
    }
};

class Fp8PerChannelCodec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Fp8PerChannel; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView& v,
                                     const PlacementPolicy&,
                                     GpuArena& arena,
                                     PinnedHostArena*,
                                     hipStream_t stream) const override {
        if (v.logical_shape.size() != 2u) {
            return Status::invalid_argument(
                ("fp8 per-channel matrix must be 2D: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t m = static_cast<std::uint64_t>(v.logical_shape[0]);
        const std::uint64_t k = static_cast<std::uint64_t>(v.logical_shape[1]);
        const std::uint64_t kp = static_cast<std::uint64_t>(v.k_padded);
        if (m == 0u || k == 0u || kp < k || (kp % 128u) != 0u) {
            return Status::unsupported(
                ("fp8 per-channel k must be a multiple of 128: " + v.name).c_str(),
                __FILE__, __LINE__);
        }
        Status st = expect_span_bytes(v.name + " codes", v.codes, static_cast<std::size_t>(m * kp));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " scales", v.metadata1,
                               static_cast<std::size_t>(m * sizeof(float)));
        if (!st.ok()) return st;

        quantization::fp8::Fp8BlockCanonicalView cv;
        cv.batch = 1u;
        cv.n = m;
        cv.padded_k = kp;
        cv.codes = static_cast<const std::uint8_t*>(v.codes.data);
        cv.codes_bytes = v.codes.size;
        cv.scale_n = (m + 127u) / 128u;
        cv.scale_block_k = (kp % 128u == 0u) ? 128u : 64u;
        cv.scale_k = kp / cv.scale_block_k;
        std::vector<float> dummy_scales(static_cast<std::size_t>(cv.scale_n * cv.scale_k), 0.0f);
        cv.scales = dummy_scales.data();
        cv.scales_bytes = dummy_scales.size() * sizeof(float);
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("fp8 per-channel canonical payload invalid: " + v.name).c_str(),
                __FILE__, __LINE__);
        }
        quantization::fp8::Fp8NativeHost native;
        if (!quantization::fp8::preshuffle_fp8_native(cv, native)) {
            return Status::invalid_argument(
                ("fp8 per-channel preshuffle failed: " + v.name).c_str(), __FILE__, __LINE__);
        }

        MatrixWeight w;
        w.encoding = MatrixEncoding::Fp8PerChannel;
        w.rows = static_cast<std::uint32_t>(m);
        w.cols = static_cast<std::uint32_t>(k);
        w.k_padded = static_cast<std::uint32_t>(kp);
        w.weight_scale_group = 0u;
        w.codes = alloc_typed_tensor<std::uint8_t>(
            native.codes_bytes,
            {static_cast<std::size_t>(native.rows / 16u),
             static_cast<std::size_t>(native.codes_row_stride_bytes)},
            {static_cast<std::size_t>(native.codes_row_stride_bytes), 1u}, arena);
        if (w.codes.ndim() == 0u) {
            return Status::insufficient_memory(
                ("fp8 per-channel codes allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.codes.data<void>(), native.codes.get(), native.codes_bytes, stream);
        if (!st.ok()) return st;
        w.scales = alloc_typed_tensor<float>(
            v.metadata1.size, {static_cast<std::size_t>(m)}, {1u}, arena);
        if (w.scales.ndim() == 0u) {
            return Status::insufficient_memory(
                ("fp8 per-channel scales allocation failed: " + v.name).c_str(),
                __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.scales.data<void>(), v.metadata1.data, v.metadata1.size, stream);
        if (!st.ok()) return st;
        w.codes_row_stride_bytes = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
        w.scale_row_stride_bytes = static_cast<std::uint32_t>(sizeof(float));
        w.storage_scale_stride_bytes = static_cast<std::uint32_t>(sizeof(float));
        w.preshuffled = true;
        apply_default_compute_spec(w);
        return w;
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>&,
        const std::vector<QuantizedTensorView>*,
        const ExpertGroupLoadRequest&,
        GpuArena&,
        PinnedHostArena*,
        hipStream_t) const override {
        return Status::unsupported("fp8 per-channel does not support rank-3 expert groups",
                                   __FILE__, __LINE__);
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t max_batch_rows) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Fp8PerChannel;
        req.max_k = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        req.max_n = weight.rows;
        const std::uint64_t rows = max_batch_rows;
        req.staging_bytes = rows * req.max_k + rows * sizeof(float);
        return req;
    }
};

class Mxfp4Codec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Mxfp4G32; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView& v,
                                     const PlacementPolicy& policy,
                                     GpuArena& arena,
                                     PinnedHostArena*,
                                     hipStream_t stream) const override {
        if (v.logical_shape.size() != 2u) {
            return Status::invalid_argument(
                ("mxfp4 matrix must be 2D: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t m = static_cast<std::uint64_t>(v.logical_shape[0]);
        const std::uint64_t k = static_cast<std::uint64_t>(v.logical_shape[1]);
        const std::uint64_t kp = static_cast<std::uint64_t>(v.k_padded);
        if (m == 0u || k == 0u || kp < k || (kp % 64u) != 0u) {
            return Status::unsupported(
                ("mxfp4 matrix weight k_padded must be a multiple of 64: " + v.name).c_str(),
                __FILE__, __LINE__);
        }
        const std::uint64_t packed_k = kp / quantization::kMxfp4WeightsPerCode;
        const std::uint64_t scale_k = kp / quantization::kMxfp4ScaleBlockK;
        Status st = expect_span_bytes(v.name + " codes", v.codes,
                                      static_cast<std::size_t>(m * packed_k));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " scales", v.metadata1,
                               static_cast<std::size_t>(m * scale_k));
        if (!st.ok()) return st;

        quantization::mxfp4::Mxfp4CanonicalView cv;
        cv.batch = 1u;
        cv.n = m;
        cv.padded_k = kp;
        cv.codes = static_cast<const std::uint8_t*>(v.codes.data);
        cv.codes_bytes = v.codes.size;
        cv.scales = static_cast<const std::uint8_t*>(v.metadata1.data);
        cv.scales_bytes = v.metadata1.size;
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("mxfp4 canonical payload invalid: " + v.name).c_str(), __FILE__, __LINE__);
        }
        for (std::uint64_t i = 0; i < m * scale_k; ++i) {
            if (cv.scales[i] == quantization::mxfp4::kE8m0NanByte) {
                return Status::invalid_argument(
                    ("mxfp4 scale stream carries an E8M0 NaN byte: " + v.name).c_str(),
                    __FILE__, __LINE__);
            }
        }

        MatrixWeight w;
        w.encoding = MatrixEncoding::Mxfp4;
        w.rows = static_cast<std::uint32_t>(m);
        w.cols = static_cast<std::uint32_t>(k);
        w.k_padded = static_cast<std::uint32_t>(kp);
        w.weight_scale_group = quantization::kMxfp4ScaleBlockK;

        if (policy.preshuffle) {
            quantization::mxfp4::Mxfp4NativeHost native;
            if (!quantization::mxfp4::preshuffle_mxfp4_native(cv, native)) {
                return Status::invalid_argument(
                    ("mxfp4 preshuffle failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            const std::uint64_t tiles = native.rows / 16u;
            w.codes = alloc_typed_tensor<std::uint8_t>(
                native.codes.size(),
                {static_cast<std::size_t>(tiles),
                 static_cast<std::size_t>(native.codes_row_stride_bytes)},
                {static_cast<std::size_t>(native.codes_row_stride_bytes), 1u}, arena);
            if (w.codes.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("mxfp4 native codes allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.codes.data<void>(), native.codes.data(), native.codes.size(),
                                   stream);
            if (!st.ok()) return st;

            w.scales = alloc_typed_tensor<std::uint8_t>(
                native.scales.size(),
                {static_cast<std::size_t>(m), static_cast<std::size_t>(scale_k)},
                {static_cast<std::size_t>(scale_k), 1u}, arena);
            if (w.scales.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("mxfp4 native scales allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.scales.data<void>(), native.scales.data(), native.scales.size(),
                                   stream);
            if (!st.ok()) return st;

            w.row_ref = alloc_typed_tensor<std::uint8_t>(
                native.row_ref.size(), {static_cast<std::size_t>(m), 1u}, {1u, 1u}, arena);
            if (w.row_ref.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("mxfp4 row_ref allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.row_ref.data<void>(), native.row_ref.data(),
                                   native.row_ref.size(), stream);
            if (!st.ok()) return st;

            w.codes_row_stride_bytes = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
            w.scale_row_stride_bytes = static_cast<std::uint32_t>(native.scale_row_stride_bytes);
            w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
            w.preshuffled = true;
            w.row_ref_exact = native.row_ref_exact;
            apply_default_compute_spec(w);
            return w;
        }

        w.codes = alloc_typed_tensor<std::uint8_t>(
            v.codes.size, {static_cast<std::size_t>(m), static_cast<std::size_t>(packed_k)},
            {static_cast<std::size_t>(packed_k), 1u}, arena);
        if (w.codes.ndim() == 0u) {
            return Status::insufficient_memory(
                ("mxfp4 codes allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.codes.data<void>(), v.codes.data, v.codes.size, stream);
        if (!st.ok()) return st;

        w.scales = alloc_typed_tensor<std::uint8_t>(
            v.metadata1.size, {static_cast<std::size_t>(m), static_cast<std::size_t>(scale_k)},
            {static_cast<std::size_t>(scale_k), 1u}, arena);
        if (w.scales.ndim() == 0u) {
            return Status::insufficient_memory(
                ("mxfp4 scales allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.scales.data<void>(), v.metadata1.data, v.metadata1.size, stream);
        if (!st.ok()) return st;

        w.codes_row_stride_bytes = static_cast<std::uint32_t>(packed_k);
        w.scale_row_stride_bytes = static_cast<std::uint32_t>(scale_k);
        w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
        w.preshuffled = false;
        apply_default_compute_spec(w);
        return w;
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>& primary_views,
        const std::vector<QuantizedTensorView>* fused_second_views,
        const ExpertGroupLoadRequest& req,
        GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream) const override {
        if (primary_views.empty()) {
            return Status::invalid_argument("mxfp4 expert group has no views", __FILE__, __LINE__);
        }
        const bool fused = fused_second_views != nullptr && !fused_second_views->empty();
        if (fused && fused_second_views->size() != primary_views.size()) {
            return Status::invalid_argument("mxfp4 fused expert view count mismatch",
                                            __FILE__, __LINE__);
        }
        std::uint32_t expert_count = 0u, vram_experts = 0u, host_experts = 0u;
        Status st = resolve_expert_counts(req, static_cast<std::uint32_t>(primary_views.size()),
                                          expert_count, vram_experts, host_experts);
        if (!st.ok()) return st;

        ExpertGroupWeights out;
        std::uint32_t local_rows = 0u;
        std::uint32_t local_cols = 0u;
        std::uint32_t local_kp = 0u;
        std::uint64_t tc = 0u;
        std::uint64_t ts = 0u;
        std::uint64_t tr = 0u;
        std::uint8_t* host_codes = nullptr;
        std::uint8_t* host_scales = nullptr;
        std::uint8_t* host_row_ref = nullptr;
        bool all_row_ref_exact = true;
        std::vector<std::uint8_t> fused_codes;
        std::vector<std::uint8_t> fused_scales;

        for (std::uint32_t local = 0; local < expert_count; ++local) {
            OwnedCanonicalTensor own1, own2;
            QuantizedTensorView loc1, loc2;
            const QuantizedTensorView* v1 = nullptr;
            const QuantizedTensorView* v2 = nullptr;
            st = partition_expert_view_if_needed(primary_views[local], req.tp_shard, own1, loc1, v1);
            if (!st.ok()) return st;
            if (v1->encoding != QuantizedEncoding::Mxfp4 || v1->logical_shape.size() != 2u) {
                return Status::invalid_argument("mxfp4 expert tensor must be 2D MXFP4",
                                                __FILE__, __LINE__);
            }
            const std::uint32_t n1 = static_cast<std::uint32_t>(v1->logical_shape[0]);
            const std::uint32_t k1 = static_cast<std::uint32_t>(v1->logical_shape[1]);
            const std::uint32_t kp1 = static_cast<std::uint32_t>(v1->k_padded);
            if ((kp1 % 64u) != 0u) {
                return Status::unsupported("mxfp4 expert k_padded must be a multiple of 64",
                                           __FILE__, __LINE__);
            }
            const std::uint64_t packed_k = kp1 / quantization::kMxfp4WeightsPerCode;
            const std::uint64_t scale_k = kp1 / quantization::kMxfp4ScaleBlockK;
            std::uint64_t c_bytes = static_cast<std::uint64_t>(n1) * packed_k;
            std::uint64_t s_bytes = static_cast<std::uint64_t>(n1) * scale_k;
            st = expect_span_bytes(v1->name + " codes", v1->codes, static_cast<std::size_t>(c_bytes));
            if (!st.ok()) return st;
            st = expect_span_bytes(v1->name + " scales", v1->metadata1, static_cast<std::size_t>(s_bytes));
            if (!st.ok()) return st;

            std::uint32_t cur_n = n1;
            const std::uint8_t* c_ptr = static_cast<const std::uint8_t*>(v1->codes.data);
            const std::uint8_t* s_ptr = static_cast<const std::uint8_t*>(v1->metadata1.data);

            if (fused) {
                st = partition_expert_view_if_needed((*fused_second_views)[local], req.tp_shard,
                                                     own2, loc2, v2);
                if (!st.ok()) return st;
                if (v2->encoding != QuantizedEncoding::Mxfp4 || v2->logical_shape.size() != 2u ||
                    static_cast<std::uint32_t>(v2->logical_shape[1]) != k1 ||
                    static_cast<std::uint32_t>(v2->k_padded) != kp1) {
                    return Status::invalid_argument("mxfp4 fused expert shape mismatch",
                                                    __FILE__, __LINE__);
                }
                const std::uint32_t n2 = static_cast<std::uint32_t>(v2->logical_shape[0]);
                const std::uint64_t c2_bytes = static_cast<std::uint64_t>(n2) * packed_k;
                const std::uint64_t s2_bytes = static_cast<std::uint64_t>(n2) * scale_k;
                st = expect_span_bytes(v2->name + " codes", v2->codes, static_cast<std::size_t>(c2_bytes));
                if (!st.ok()) return st;
                st = expect_span_bytes(v2->name + " scales", v2->metadata1, static_cast<std::size_t>(s2_bytes));
                if (!st.ok()) return st;

                fused_codes.resize(static_cast<std::size_t>(c_bytes + c2_bytes));
                std::memcpy(fused_codes.data(), v1->codes.data, static_cast<std::size_t>(c_bytes));
                std::memcpy(fused_codes.data() + c_bytes, v2->codes.data, static_cast<std::size_t>(c2_bytes));
                fused_scales.resize(static_cast<std::size_t>(s_bytes + s2_bytes));
                std::memcpy(fused_scales.data(), v1->metadata1.data, static_cast<std::size_t>(s_bytes));
                std::memcpy(fused_scales.data() + s_bytes, v2->metadata1.data, static_cast<std::size_t>(s2_bytes));
                cur_n = n1 + n2;
                c_ptr = fused_codes.data();
                s_ptr = fused_scales.data();
                c_bytes += c2_bytes;
                s_bytes += s2_bytes;
            }

            for (std::uint64_t i = 0; i < s_bytes; ++i) {
                if (s_ptr[i] == quantization::mxfp4::kE8m0NanByte) {
                    return Status::invalid_argument(
                        ("mxfp4 expert scale stream carries E8M0 NaN: " + v1->name).c_str(),
                        __FILE__, __LINE__);
                }
            }

            quantization::mxfp4::Mxfp4CanonicalView cv;
            cv.batch = 1u;
            cv.n = cur_n;
            cv.padded_k = kp1;
            cv.codes = c_ptr;
            cv.codes_bytes = c_bytes;
            cv.scales = s_ptr;
            cv.scales_bytes = s_bytes;
            if (!cv.validate()) {
                return Status::invalid_argument("mxfp4 expert canonical payload invalid",
                                                __FILE__, __LINE__);
            }

            quantization::mxfp4::Mxfp4NativeHost native;
            if (!quantization::mxfp4::preshuffle_mxfp4_native(cv, native)) {
                return Status::invalid_argument("mxfp4 expert preshuffle failed", __FILE__, __LINE__);
            }
            all_row_ref_exact = all_row_ref_exact && native.row_ref_exact;

            if (local == 0u) {
                local_rows = cur_n;
                local_cols = k1;
                local_kp = kp1;
                tc = native.codes.size();
                ts = native.scales.size();
                tr = native.row_ref.size();
                const std::uint32_t tiles =
                    static_cast<std::uint32_t>(native.rows / quantization::mxfp4::mxfp4_native_output_tile);
                MatrixWeight& w = out.vram_plane;
                w.encoding = MatrixEncoding::Mxfp4;
                w.rows = local_rows;
                w.cols = local_cols;
                w.k_padded = local_kp;
                w.experts = vram_experts;
                w.weight_scale_group = quantization::kMxfp4ScaleBlockK;
                w.preshuffled = true;
                w.codes_row_stride_bytes = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
                w.scale_row_stride_bytes = static_cast<std::uint32_t>(native.scale_row_stride_bytes);
                w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
                w.codes_batch_stride_bytes = tc;
                w.scales_batch_stride_bytes = ts;
                w.codes = alloc_typed_tensor<std::uint8_t>(
                    static_cast<std::size_t>(tc * vram_experts),
                    {vram_experts, tiles, static_cast<std::size_t>(w.codes_row_stride_bytes)},
                    {static_cast<std::size_t>(tc),
                     static_cast<std::size_t>(w.codes_row_stride_bytes), 1u},
                    arena);
                if (w.codes.ndim() == 0u) {
                    return Status::insufficient_memory("mxfp4 expert codes allocation failed",
                                                       __FILE__, __LINE__);
                }
                w.scales = alloc_typed_tensor<std::uint8_t>(
                    static_cast<std::size_t>(ts * vram_experts),
                    {vram_experts, local_rows, static_cast<std::size_t>(w.scale_row_stride_bytes)},
                    {static_cast<std::size_t>(ts),
                     static_cast<std::size_t>(w.scale_row_stride_bytes), 1u},
                    arena);
                if (w.scales.ndim() == 0u) {
                    return Status::insufficient_memory("mxfp4 expert scales allocation failed",
                                                       __FILE__, __LINE__);
                }
                w.row_ref = alloc_typed_tensor<std::uint8_t>(
                    static_cast<std::size_t>(tr * vram_experts),
                    {vram_experts, static_cast<std::size_t>(tr)},
                    {static_cast<std::size_t>(tr), 1u}, arena);
                if (w.row_ref.ndim() == 0u) {
                    return Status::insufficient_memory("mxfp4 expert row_ref allocation failed",
                                                       __FILE__, __LINE__);
                }
                apply_default_compute_spec(w);

                if (host_experts > 0u) {
                    if (host_arena == nullptr) {
                        return Status::invalid_argument("host arena required for mxfp4 expert offload",
                                                        __FILE__, __LINE__);
                    }
                    void* hc = nullptr;
                    void* hs = nullptr;
                    void* hr = nullptr;
                    st = host_arena->allocate(static_cast<std::size_t>(tc * host_experts), &hc);
                    if (!st.ok()) return st;
                    st = host_arena->allocate(static_cast<std::size_t>(ts * host_experts), &hs);
                    if (!st.ok()) return st;
                    st = host_arena->allocate(static_cast<std::size_t>(tr * host_experts), &hr);
                    if (!st.ok()) return st;
                    host_codes = static_cast<std::uint8_t*>(hc);
                    host_scales = static_cast<std::uint8_t*>(hs);
                    host_row_ref = static_cast<std::uint8_t*>(hr);
                    MatrixWeight hw;
                    hw.encoding = MatrixEncoding::Mxfp4;
                    hw.rows = local_rows;
                    hw.cols = local_cols;
                    hw.k_padded = local_kp;
                    hw.experts = host_experts;
                    hw.weight_scale_group = quantization::kMxfp4ScaleBlockK;
                    hw.preshuffled = true;
                    hw.codes_row_stride_bytes = w.codes_row_stride_bytes;
                    hw.scale_row_stride_bytes = w.scale_row_stride_bytes;
                    hw.storage_scale_stride_bytes = w.storage_scale_stride_bytes;
                    hw.codes_batch_stride_bytes = tc;
                    hw.scales_batch_stride_bytes = ts;
                    hw.host_resident = true;
                    hw.residency = ResidencyKind::PinnedHostUnified;
                    hw.host_codes = host_codes;
                    hw.host_scales = host_scales;
                    hw.host_row_ref = host_row_ref;
                    apply_default_compute_spec(hw);
                    out.host_plane = std::move(hw);
                }
            } else if (cur_n != local_rows || k1 != local_cols || kp1 != local_kp ||
                       native.codes.size() != tc || native.scales.size() != ts ||
                       native.row_ref.size() != tr) {
                return Status::invalid_argument("mxfp4 expert geometry differs inside group",
                                                __FILE__, __LINE__);
            }

            if (local < vram_experts) {
                st = copy_h2d_blocking(
                    out.vram_plane.codes.data<std::uint8_t>() + static_cast<std::size_t>(local) * tc,
                    native.codes.data(), static_cast<std::size_t>(tc), stream);
                if (!st.ok()) return st;
                st = copy_h2d_blocking(
                    out.vram_plane.scales.data<std::uint8_t>() + static_cast<std::size_t>(local) * ts,
                    native.scales.data(), static_cast<std::size_t>(ts), stream);
                if (!st.ok()) return st;
                st = copy_h2d_blocking(
                    out.vram_plane.row_ref.data<std::uint8_t>() + static_cast<std::size_t>(local) * tr,
                    native.row_ref.data(), static_cast<std::size_t>(tr), stream);
                if (!st.ok()) return st;
            } else {
                const std::uint32_t slot = local - vram_experts;
                std::memcpy(host_codes + static_cast<std::size_t>(slot) * tc,
                            native.codes.data(), static_cast<std::size_t>(tc));
                std::memcpy(host_scales + static_cast<std::size_t>(slot) * ts,
                            native.scales.data(), static_cast<std::size_t>(ts));
                std::memcpy(host_row_ref + static_cast<std::size_t>(slot) * tr,
                            native.row_ref.data(), static_cast<std::size_t>(tr));
            }
        }
        out.vram_plane.row_ref_exact = all_row_ref_exact;
        if (out.host_plane.has_value()) {
            out.host_plane->row_ref_exact = all_row_ref_exact;
        }
        return out;
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t max_batch_rows) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Mxfp4G32;
        req.max_k = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        req.max_n = weight.rows;
        const std::uint64_t rows = max_batch_rows;
        req.staging_bytes = rows * req.max_k + rows * (req.max_k / 32u);
        return req;
    }
};

class Exl3Codec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Exl3Mul24; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView& v,
                                     const PlacementPolicy&,
                                     GpuArena& arena,
                                     PinnedHostArena*,
                                     hipStream_t stream) const override {
        if (v.logical_shape.size() != 2u) {
            return Status::invalid_argument(
                ("exl3 matrix must be 2D: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t m = static_cast<std::uint64_t>(v.logical_shape[0]);
        const std::uint64_t k = static_cast<std::uint64_t>(v.logical_shape[1]);
        const std::uint64_t kp = static_cast<std::uint64_t>(v.k_padded);
        if (m == 0u || k == 0u || (kp % 128u) != 0u || (m % 128u) != 0u) {
            return Status::unsupported(
                ("exl3 matrix shape must be 128-aligned: " + v.name).c_str(), __FILE__, __LINE__);
        }
        if (v.suh.data == nullptr || v.svh.data == nullptr || v.marker.data == nullptr) {
            return Status::invalid_argument(
                ("exl3 tensor is missing suh/svh/marker: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint32_t ka = v.exl3_ka;
        const bool mixed = !v.row_blocks.empty();
        if (!mixed && (ka < 1u || ka > 8u || (v.exl3_half && (ka < 2u || ka > 4u)))) {
            return Status::invalid_argument(
                ("exl3 bit rate is invalid: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t words = 16u * ka + (v.exl3_half ? 8u : 0u);
        const std::uint64_t kt = kp / 16u;
        const std::uint64_t nt = m / 16u;
        const std::uint64_t trellis_bytes =
            mixed ? v.row_blocks.back().word_offset * 4u : kt * nt * words * 2u;
        Status st = expect_span_bytes(v.name + " trellis", v.codes,
                                      static_cast<std::size_t>(trellis_bytes));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " suh", v.suh, static_cast<std::size_t>(kp * 2u));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " svh", v.svh, static_cast<std::size_t>(m * 2u));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " marker", v.marker, 4u);
        if (!st.ok()) return st;

        std::uint32_t multiplier = 0u;
        std::memcpy(&multiplier, v.marker.data, sizeof(multiplier));
        if (multiplier != quantization::exl3::kExl3Mul24Multiplier) {
            return Status::unsupported(
                ("exl3 codebook is not mul24: " + v.name).c_str(), __FILE__, __LINE__);
        }

        MatrixWeight w;
        w.encoding = MatrixEncoding::Exl3;
        w.rows = static_cast<std::uint32_t>(m);
        w.cols = static_cast<std::uint32_t>(k);
        w.k_padded = static_cast<std::uint32_t>(kp);
        w.exl3_ka = ka;
        w.exl3_half = v.exl3_half;
        w.preshuffled = false;

        const std::uint64_t codes_row_bytes = nt * words * 2u;
        std::vector<std::size_t> cshape = {static_cast<std::size_t>(kt),
                                           static_cast<std::size_t>(nt),
                                           static_cast<std::size_t>(words * 2u)};
        std::vector<std::size_t> cstrides = {static_cast<std::size_t>(codes_row_bytes),
                                             static_cast<std::size_t>(words * 2u), 1u};
        if (mixed) {
            cshape = {v.codes.size};
            cstrides = {1u};
            const std::size_t meta_bytes =
                v.row_blocks.size() * sizeof(quantization::exl3::RateBlock);
            w.exl3_rate_blocks = alloc_typed_tensor<std::uint8_t>(
                meta_bytes, {meta_bytes}, {1u}, arena);
            if (w.exl3_rate_blocks.ndim() == 0u) {
                return Status::insufficient_memory("exl3 row block table allocation failed",
                                                   __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.exl3_rate_blocks.data<void>(), v.row_blocks.data(),
                                   meta_bytes, stream);
            if (!st.ok()) return st;
        }
        w.codes = alloc_typed_tensor<std::uint8_t>(v.codes.size, cshape, cstrides, arena);
        if (w.codes.ndim() == 0u) {
            return Status::insufficient_memory(
                ("exl3 trellis allocation failed: " + v.name).c_str(), __FILE__, __LINE__);
        }

        std::vector<std::uint16_t> resident;
        const void* payload = v.codes.data;
        if (!mixed) {
            resident.resize(static_cast<std::size_t>(trellis_bytes / 2u));
            if (!quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                    static_cast<const std::uint16_t*>(v.codes.data), kt, nt,
                    2u * ka + (v.exl3_half ? 1u : 0u), resident.data(),
                    std::max(1u, std::thread::hardware_concurrency()))) {
                return Status::invalid_argument(
                    ("exl3 tile repack failed: " + v.name).c_str(), __FILE__, __LINE__);
            }
            payload = resident.data();
        }
        st = copy_h2d_blocking(w.codes.data<void>(), payload,
                               static_cast<std::size_t>(trellis_bytes), stream);
        if (!st.ok()) return st;

        w.exl3_suh = alloc_typed_tensor<std::uint16_t>(
            static_cast<std::size_t>(kp * 2u), {static_cast<std::size_t>(kp)}, {1u}, arena);
        if (w.exl3_suh.ndim() == 0u) {
            return Status::insufficient_memory("exl3 suh allocation failed", __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.exl3_suh.data<void>(), v.suh.data, v.suh.size, stream);
        if (!st.ok()) return st;

        w.exl3_svh = alloc_typed_tensor<std::uint16_t>(
            static_cast<std::size_t>(m * 2u), {static_cast<std::size_t>(m)}, {1u}, arena);
        if (w.exl3_svh.ndim() == 0u) {
            return Status::insufficient_memory("exl3 svh allocation failed", __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.exl3_svh.data<void>(), v.svh.data, v.svh.size, stream);
        if (!st.ok()) return st;

        w.exl3_marker = alloc_typed_tensor<std::uint8_t>(4u, {4u}, {1u}, arena);
        if (w.exl3_marker.ndim() == 0u) {
            return Status::insufficient_memory("exl3 marker allocation failed", __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.exl3_marker.data<void>(), v.marker.data, 4u, stream);
        if (!st.ok()) return st;

        w.codes_row_stride_bytes = static_cast<std::uint32_t>(codes_row_bytes);
        apply_default_compute_spec(w);
        return w;
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>& primary_views,
        const std::vector<QuantizedTensorView>* fused_second_views,
        const ExpertGroupLoadRequest& req,
        GpuArena& arena,
        PinnedHostArena* host_arena,
        hipStream_t stream) const override {
        if (primary_views.empty()) {
            return Status::invalid_argument("exl3 expert group has no views", __FILE__, __LINE__);
        }
        if (fused_second_views != nullptr && !fused_second_views->empty()) {
            return Status::unsupported("exl3 expert group does not support fused second projection",
                                       __FILE__, __LINE__);
        }
        std::uint32_t expert_count = 0u, vram_experts = 0u, host_experts = 0u;
        Status st = resolve_expert_counts(req, static_cast<std::uint32_t>(primary_views.size()),
                                          expert_count, vram_experts, host_experts);
        if (!st.ok()) return st;

        const bool cpu_nmajor =
            req.host_policy.repack_cpu_moe_nmajor || req.vram_policy.repack_cpu_moe_nmajor;
        const bool cpu_only_host =
            host_experts > 0u &&
            (req.host_policy.primary == ResidencyKind::CpuHostOnly || cpu_nmajor);

        if (req.tp_shard.exl3_mod4 &&
            primary_views[0].encoding == QuantizedEncoding::Exl3) {
            using namespace quantization::exl3;
            const std::uint32_t mod_ranks = req.tp_shard.world_size;
            if ((mod_ranks != kExl3Mod2Ranks && mod_ranks != kExl3Mod4Ranks) ||
                req.tp_shard.rank >= mod_ranks ||
                (req.tp_shard.axis != PartitionAxis::ColParallel &&
                 req.tp_shard.axis != PartitionAxis::RowParallel) ||
                host_experts != 0u || cpu_nmajor) {
                return Status::unsupported(
                    "EXL3 Mod-N expert split requires 2- or 4-rank VRAM-only Col/Row TP",
                    __FILE__, __LINE__);
            }
            const bool split_k = req.tp_shard.axis == PartitionAxis::RowParallel;
            const auto& v0 = primary_views[0];
            if (!v0.row_blocks.empty() || v0.logical_shape.size() != 2u) {
                return Status::invalid_argument(
                    ("invalid EXL3 expert tensor: " + v0.name).c_str(), __FILE__, __LINE__);
            }
            const std::uint32_t global_rows = static_cast<std::uint32_t>(v0.logical_shape[0]);
            const std::uint32_t global_cols = static_cast<std::uint32_t>(v0.logical_shape[1]);
            const std::uint32_t split_dim = split_k ? global_cols : global_rows;
            const std::uint32_t fixed_dim = split_k ? global_rows : global_cols;
            if (split_dim < kExl3Mod4BlockElements * mod_ranks ||
                (split_dim % kExl3Mod4BlockElements) != 0u ||
                fixed_dim == 0u || (fixed_dim % kExl3Mod4BlockElements) != 0u) {
                return Status::invalid_argument(
                    "EXL3 Mod-N expert shape must be 128-aligned", __FILE__, __LINE__);
            }
            const std::uint32_t mod4_packed = exl3_mod4_pack_for_width(
                split_k ? kExl3Mod4AxisRowK : kExl3Mod4AxisColN,
                req.tp_shard.rank, split_dim, mod_ranks);
            const std::uint32_t max_local = exl3_mod4_max_local_width(split_dim, mod_ranks);
            const std::uint32_t local_rows = split_k ? global_rows : max_local;
            const std::uint32_t local_cols = split_k ? max_local : global_cols;
            const std::uint32_t total_blocks = exl3_mod4_total_blocks(vram_experts, mod4_packed);

            std::vector<OwnedCanonicalTensor> owned_list(expert_count);
            std::vector<QuantizedTensorView> local_views(expert_count);
            std::uint32_t rate_x2 = 0u;
            std::uint32_t ka = 0u;
            bool half = false;
            std::uint64_t unit_trellis_bytes = 0u;

            for (std::uint32_t e = 0u; e < expert_count; ++e) {
                const auto& gv = primary_views[e];
                if (gv.encoding != QuantizedEncoding::Exl3 || !gv.row_blocks.empty() ||
                    gv.logical_shape.size() != 2u ||
                    static_cast<std::uint32_t>(gv.logical_shape[0]) != global_rows ||
                    static_cast<std::uint32_t>(gv.logical_shape[1]) != global_cols ||
                    static_cast<std::uint32_t>(gv.k_padded) != global_cols) {
                    return Status::invalid_argument(
                        ("EXL3 Mod-N expert geometry mismatch: " + gv.name).c_str(),
                        __FILE__, __LINE__);
                }
                const std::uint32_t e_blocks = exl3_mod4_expert_blocks(e, mod4_packed);
                const std::uint32_t g_off =
                    exl3_mod4_global_block_offset(e, mod4_packed) * kExl3Mod4BlockElements;
                const std::uint32_t g_ext = e_blocks * kExl3Mod4BlockElements;
                TensorPartitionDesc desc;
                desc.axis = split_k ? 1 : 0;
                desc.index = req.tp_shard.rank;
                desc.count = mod_ranks;
                desc.global_shape = {static_cast<int64_t>(global_rows),
                                     static_cast<int64_t>(global_cols)};
                desc.ranges = {TensorPartitionRange{g_off, g_ext}};
                st = materialize_rank_local_canonical(desc, gv, owned_list[e], local_views[e]);
                if (!st.ok()) return st;

                const auto& v = local_views[e];
                const std::uint32_t cur_rate = 2u * v.exl3_ka + (v.exl3_half ? 1u : 0u);
                if (v.exl3_ka > 8u || !exl3_valid_rate_x2(cur_rate)) {
                    return Status::invalid_argument(
                        ("invalid EXL3 expert bit rate: " + v.name).c_str(), __FILE__, __LINE__);
                }
                if (e == 0u) {
                    rate_x2 = cur_rate;
                    ka = v.exl3_ka;
                    half = v.exl3_half;
                    unit_trellis_bytes =
                        static_cast<std::uint64_t>(fixed_dim / 16u) *
                        (kExl3Mod4BlockElements / 16u) * 16ull * rate_x2;
                } else if (cur_rate != rate_x2) {
                    return Status::unsupported(
                        "EXL3 Mod-2/4 expert split requires uniform expert bit rate",
                        __FILE__, __LINE__);
                }
                std::uint32_t multiplier = 0u;
                if (v.marker.data == nullptr || v.marker.size != 4u) {
                    return Status::invalid_argument(
                        ("invalid EXL3 expert marker: " + v.name).c_str(), __FILE__, __LINE__);
                }
                std::memcpy(&multiplier, v.marker.data, 4u);
                if (multiplier != kExl3Mul24Multiplier) {
                    return Status::unsupported(
                        ("EXL3 expert codebook is not mul24: " + v.name).c_str(),
                        __FILE__, __LINE__);
                }
                if (v.codes.size != static_cast<std::size_t>(e_blocks) * unit_trellis_bytes) {
                    return Status::invalid_argument(
                        ("invalid EXL3 Mod-2/4 trellis size: " + v.name).c_str(),
                        __FILE__, __LINE__);
                }
            }

            ExpertGroupWeights out;
            MatrixWeight& w = out.vram_plane;
            w.encoding = MatrixEncoding::Exl3;
            w.experts = vram_experts;
            w.rows = local_rows;
            w.cols = local_cols;
            w.k_padded = local_cols;
            w.exl3_ka = ka;
            w.exl3_half = half;
            w.exl3_mod4_packed = mod4_packed;
            w.preshuffled = false;
            w.cpu_moe_nmajor = false;
            w.codes_batch_stride_bytes = unit_trellis_bytes;
            w.exl3_suh_batch_stride_bytes =
                split_k ? (2ull * kExl3Mod4BlockElements) : (2ull * global_cols);
            w.exl3_svh_batch_stride_bytes =
                split_k ? (2ull * global_rows) : (2ull * kExl3Mod4BlockElements);
            w.exl3_marker_batch_stride_bytes = 4u;
            const std::uint64_t row_bytes = static_cast<std::uint64_t>(local_rows) * rate_x2;
            if (row_bytes > std::numeric_limits<std::uint32_t>::max()) {
                return Status::overflow("EXL3 expert row stride overflow", __FILE__, __LINE__);
            }
            w.codes_row_stride_bytes = static_cast<std::uint32_t>(row_bytes);

            w.codes = alloc_typed_tensor<std::uint8_t>(
                static_cast<std::size_t>(unit_trellis_bytes * total_blocks),
                {total_blocks, static_cast<std::size_t>(unit_trellis_bytes)},
                {static_cast<std::size_t>(unit_trellis_bytes), 1u}, arena);
            if (split_k) {
                w.exl3_suh = alloc_typed_tensor<std::uint16_t>(
                    static_cast<std::size_t>(2ull * kExl3Mod4BlockElements * total_blocks),
                    {total_blocks, kExl3Mod4BlockElements}, {kExl3Mod4BlockElements, 1u}, arena);
                w.exl3_svh = alloc_typed_tensor<std::uint16_t>(
                    static_cast<std::size_t>(2ull * global_rows * vram_experts),
                    {vram_experts, global_rows}, {global_rows, 1u}, arena);
            } else {
                w.exl3_suh = alloc_typed_tensor<std::uint16_t>(
                    static_cast<std::size_t>(2ull * global_cols * vram_experts),
                    {vram_experts, global_cols}, {global_cols, 1u}, arena);
                w.exl3_svh = alloc_typed_tensor<std::uint16_t>(
                    static_cast<std::size_t>(2ull * kExl3Mod4BlockElements * total_blocks),
                    {total_blocks, kExl3Mod4BlockElements}, {kExl3Mod4BlockElements, 1u}, arena);
            }
            w.exl3_marker = alloc_typed_tensor<std::uint8_t>(
                4u * vram_experts, {vram_experts, 4u}, {4u, 1u}, arena);
            if (w.codes.ndim() == 0u || w.exl3_suh.ndim() == 0u ||
                w.exl3_svh.ndim() == 0u || w.exl3_marker.ndim() == 0u) {
                return Status::insufficient_memory(
                    "EXL3 Mod-2/4 expert VRAM plane allocation failed", __FILE__, __LINE__);
            }
            apply_default_compute_spec(w);

            const std::size_t suh_total_bytes =
                split_k ? static_cast<std::size_t>(2ull * kExl3Mod4BlockElements * total_blocks)
                        : static_cast<std::size_t>(2ull * global_cols * vram_experts);
            const std::size_t svh_total_bytes =
                split_k ? static_cast<std::size_t>(2ull * global_rows * vram_experts)
                        : static_cast<std::size_t>(2ull * kExl3Mod4BlockElements * total_blocks);
            std::vector<std::byte> packed_suh(suh_total_bytes);
            std::vector<std::byte> packed_svh(svh_total_bytes);
            std::vector<std::byte> packed_marker(static_cast<std::size_t>(4u * vram_experts));

            for (std::uint32_t e = 0u; e < vram_experts; ++e) {
                const auto& v = local_views[e];
                const std::uint64_t boff = exl3_mod4_block_offset(e, mod4_packed);
                st = gpu::staged_upload_h2d(
                    w.codes.data<std::uint8_t>() + boff * unit_trellis_bytes,
                    v.codes.data, v.codes.size, stream);
                if (!st.ok()) return st;
                const std::size_t suh_off = split_k
                    ? static_cast<std::size_t>(boff * 2ull * kExl3Mod4BlockElements)
                    : static_cast<std::size_t>(static_cast<std::uint64_t>(e) * 2ull * global_cols);
                const std::size_t svh_off = split_k
                    ? static_cast<std::size_t>(static_cast<std::uint64_t>(e) * 2ull * global_rows)
                    : static_cast<std::size_t>(boff * 2ull * kExl3Mod4BlockElements);
                std::memcpy(packed_suh.data() + suh_off, v.suh.data, v.suh.size);
                std::memcpy(packed_svh.data() + svh_off, v.svh.data, v.svh.size);
                std::memcpy(packed_marker.data() + static_cast<std::size_t>(e) * 4u,
                            v.marker.data, 4u);
            }
            st = copy_h2d_blocking(w.exl3_suh.data<void>(), packed_suh.data(),
                                   packed_suh.size(), stream);
            if (!st.ok()) return st;
            st = copy_h2d_blocking(w.exl3_svh.data<void>(), packed_svh.data(),
                                   packed_svh.size(), stream);
            if (!st.ok()) return st;
            st = copy_h2d_blocking(w.exl3_marker.data<void>(), packed_marker.data(),
                                   packed_marker.size(), stream);
            if (!st.ok()) return st;
            return out;
        }

        std::vector<OwnedCanonicalTensor> owned_list(expert_count);
        std::vector<QuantizedTensorView> local_views(expert_count);
        std::vector<const QuantizedTensorView*> views(expert_count, nullptr);
        std::vector<quantization::exl3::RateBlock> table(expert_count + 1u);
        bool mixed = false;
        std::uint32_t rows = 0u;
        std::uint32_t cols = 0u;

        for (std::uint32_t e = 0; e < expert_count; ++e) {
            st = partition_expert_view_if_needed(primary_views[e], req.tp_shard, owned_list[e],
                                                 local_views[e], views[e]);
            if (!st.ok()) return st;
            const auto& v = *views[e];
            if (v.encoding != QuantizedEncoding::Exl3 || !v.row_blocks.empty() ||
                v.logical_shape.size() != 2u) {
                return Status::invalid_argument(
                    ("invalid EXL3 expert tensor: " + v.name).c_str(), __FILE__, __LINE__);
            }
            const std::uint32_t cur_rows = static_cast<std::uint32_t>(v.logical_shape[0]);
            const std::uint32_t cur_cols = static_cast<std::uint32_t>(v.logical_shape[1]);
            if (cur_rows == 0u || cur_cols == 0u || (cur_rows % 128u) != 0u ||
                (cur_cols % 128u) != 0u || static_cast<std::uint32_t>(v.k_padded) != cur_cols) {
                return Status::invalid_argument(
                    ("EXL3 expert shape must be 128-aligned: " + v.name).c_str(),
                    __FILE__, __LINE__);
            }
            if (e == 0u) {
                rows = cur_rows;
                cols = cur_cols;
            } else if (cur_rows != rows || cur_cols != cols) {
                return Status::invalid_argument(
                    ("EXL3 expert geometry differs inside group: " + v.name).c_str(),
                    __FILE__, __LINE__);
            }
            const std::uint32_t rate = 2u * v.exl3_ka + (v.exl3_half ? 1u : 0u);
            if (v.exl3_ka > 8u || !quantization::exl3::exl3_valid_rate_x2(rate)) {
                return Status::invalid_argument(
                    ("invalid EXL3 expert bit rate: " + v.name).c_str(), __FILE__, __LINE__);
            }
            const std::size_t tiles = static_cast<std::size_t>(cols / 16u) * (rows / 16u);
            const std::size_t want_trellis = tiles * 16u * rate;
            if (v.codes.data == nullptr || v.codes.size != want_trellis ||
                v.suh.data == nullptr || v.suh.size != 2ull * cols ||
                v.svh.data == nullptr || v.svh.size != 2ull * rows ||
                v.marker.data == nullptr || v.marker.size != 4u) {
                return Status::invalid_argument(
                    ("invalid EXL3 expert payload size: " + v.name).c_str(), __FILE__, __LINE__);
            }
            std::uint32_t multiplier = 0u;
            std::memcpy(&multiplier, v.marker.data, 4u);
            if (multiplier != quantization::exl3::kExl3Mul24Multiplier) {
                return Status::unsupported(
                    ("EXL3 expert codebook is not mul24: " + v.name).c_str(), __FILE__, __LINE__);
            }
            table[e].rate_x2 = rate;
            if (rate != table[0].rate_x2) mixed = true;
            table[e + 1u].word_offset = table[e].word_offset + v.codes.size / 4u;
        }

        if (mixed && (host_experts > 0u || cpu_nmajor)) {
            return Status::unsupported(
                "EXL3 host offload or CPU MoE requires uniform expert bit rate",
                __FILE__, __LINE__);
        }
        if (cpu_nmajor && ((views[0]->exl3_ka != 3u && views[0]->exl3_ka != 4u) ||
                           views[0]->exl3_half)) {
            return Status::unsupported("CPU MoE requires 3 or 4 bit mul24 EXL3 experts",
                                       __FILE__, __LINE__);
        }

        ExpertGroupWeights out;
        MatrixWeight& w = out.vram_plane;
        w.encoding = MatrixEncoding::Exl3;
        w.experts = vram_experts;
        w.rows = rows;
        w.cols = cols;
        w.k_padded = cols;
        w.preshuffled = false;
        w.cpu_moe_nmajor = cpu_nmajor;
        w.exl3_suh_batch_stride_bytes = 2ull * cols;
        w.exl3_svh_batch_stride_bytes = 2ull * rows;
        w.exl3_marker_batch_stride_bytes = 4u;

        std::uint64_t uniform_stride = 0u;
        if (mixed) {
            const std::size_t bytes = static_cast<std::size_t>(table[vram_experts].word_offset * 4u);
            w.codes = alloc_typed_tensor<std::uint8_t>(bytes, {bytes}, {1u}, arena);
            const std::size_t meta_bytes = table.size() * sizeof(quantization::exl3::RateBlock);
            w.exl3_rate_blocks =
                alloc_typed_tensor<std::uint8_t>(meta_bytes, {meta_bytes}, {1u}, arena);
            if (w.exl3_rate_blocks.ndim() == 0u) {
                return Status::insufficient_memory("EXL3 expert rate table allocation failed",
                                                   __FILE__, __LINE__);
            }
            st = copy_h2d_blocking(w.exl3_rate_blocks.data<void>(), table.data(), meta_bytes,
                                   stream);
            if (!st.ok()) return st;
        } else {
            w.exl3_ka = views[0]->exl3_ka;
            w.exl3_half = views[0]->exl3_half;
            uniform_stride = views[0]->codes.size;
            w.codes_batch_stride_bytes = uniform_stride;
            const std::uint64_t row_bytes = static_cast<std::uint64_t>(rows) * table[0].rate_x2;
            if (row_bytes > std::numeric_limits<std::uint32_t>::max()) {
                return Status::overflow("EXL3 expert row stride overflow", __FILE__, __LINE__);
            }
            w.codes_row_stride_bytes = static_cast<std::uint32_t>(row_bytes);
            w.codes = alloc_typed_tensor<std::uint8_t>(
                static_cast<std::size_t>(uniform_stride * vram_experts),
                {vram_experts, static_cast<std::size_t>(uniform_stride)},
                {static_cast<std::size_t>(uniform_stride), 1u}, arena);
        }
        w.exl3_suh = alloc_typed_tensor<std::uint16_t>(
            static_cast<std::size_t>(w.exl3_suh_batch_stride_bytes * vram_experts),
            {vram_experts, cols}, {cols, 1u}, arena);
        w.exl3_svh = alloc_typed_tensor<std::uint16_t>(
            static_cast<std::size_t>(w.exl3_svh_batch_stride_bytes * vram_experts),
            {vram_experts, rows}, {rows, 1u}, arena);
        w.exl3_marker = alloc_typed_tensor<std::uint8_t>(
            4u * vram_experts, {vram_experts, 4u}, {4u, 1u}, arena);
        if (w.codes.ndim() == 0u || w.exl3_suh.ndim() == 0u ||
            w.exl3_svh.ndim() == 0u || w.exl3_marker.ndim() == 0u) {
            return Status::insufficient_memory("EXL3 expert VRAM plane allocation failed",
                                               __FILE__, __LINE__);
        }
        apply_default_compute_spec(w);

        std::uint8_t* host_trellis = nullptr;
        std::uint8_t* host_suh = nullptr;
        std::uint8_t* host_svh = nullptr;
        if (host_experts > 0u) {
            if (host_arena == nullptr) {
                return Status::invalid_argument("host arena required for EXL3 expert offload",
                                                __FILE__, __LINE__);
            }
            void* ht = nullptr;
            void* hsu = nullptr;
            void* hsv = nullptr;
            st = host_arena->allocate(static_cast<std::size_t>(uniform_stride * host_experts),
                                      &ht, cpu_only_host);
            if (!st.ok()) return st;
            st = host_arena->allocate(
                static_cast<std::size_t>(w.exl3_suh_batch_stride_bytes * host_experts),
                &hsu, cpu_only_host);
            if (!st.ok()) return st;
            st = host_arena->allocate(
                static_cast<std::size_t>(w.exl3_svh_batch_stride_bytes * host_experts),
                &hsv, cpu_only_host);
            if (!st.ok()) return st;
            host_trellis = static_cast<std::uint8_t*>(ht);
            host_suh = static_cast<std::uint8_t*>(hsu);
            host_svh = static_cast<std::uint8_t*>(hsv);

            MatrixWeight hw;
            hw.encoding = MatrixEncoding::Exl3;
            hw.experts = host_experts;
            hw.rows = rows;
            hw.cols = cols;
            hw.k_padded = cols;
            hw.exl3_ka = w.exl3_ka;
            hw.exl3_half = w.exl3_half;
            hw.preshuffled = false;
            hw.cpu_moe_nmajor = cpu_nmajor;
            hw.codes_row_stride_bytes = w.codes_row_stride_bytes;
            hw.codes_batch_stride_bytes = uniform_stride;
            hw.exl3_suh_batch_stride_bytes = w.exl3_suh_batch_stride_bytes;
            hw.exl3_svh_batch_stride_bytes = w.exl3_svh_batch_stride_bytes;
            hw.exl3_marker_batch_stride_bytes = 4u;
            hw.host_resident = true;
            hw.residency = cpu_only_host ? ResidencyKind::CpuHostOnly
                                         : ResidencyKind::PinnedHostUnified;
            hw.host_codes = host_trellis;
            hw.host_exl3_suh = host_suh;
            hw.host_exl3_svh = host_svh;
            hw.host_exl3_marker = w.exl3_marker.data<void>();
            apply_default_compute_spec(hw);
            if (cpu_only_host) {
                out.cpu_plane = std::move(hw);
            } else {
                out.host_plane = std::move(hw);
            }
        }

        std::vector<std::uint16_t> reordered(
            cpu_nmajor ? static_cast<std::size_t>(uniform_stride / 2u) : 0u);
        for (std::uint32_t e = 0; e < expert_count; ++e) {
            const auto& v = *views[e];
            if (e < vram_experts) {
                if (cpu_nmajor) {
                    quantization::exl3::exl3_tiles_to_nmajor(
                        reinterpret_cast<const std::uint16_t*>(v.codes.data), cols / 16u,
                        rows / 16u, w.exl3_ka, reordered.data(), 1u);
                    st = gpu::staged_upload_h2d(
                        w.codes.data<std::uint8_t>() + static_cast<std::size_t>(e) * uniform_stride,
                        reordered.data(), static_cast<std::size_t>(uniform_stride), stream);
                } else {
                    st = gpu::staged_upload_h2d(
                        w.codes.data<std::uint32_t>() + table[e].word_offset,
                        v.codes.data, v.codes.size, stream);
                }
                if (!st.ok()) return st;
            } else {
                const std::uint32_t slot = e - vram_experts;
                if (cpu_nmajor) {
                    quantization::exl3::exl3_tiles_to_nmajor(
                        reinterpret_cast<const std::uint16_t*>(v.codes.data), cols / 16u,
                        rows / 16u, w.exl3_ka,
                        reinterpret_cast<std::uint16_t*>(
                            host_trellis + static_cast<std::size_t>(slot) * uniform_stride),
                        1u);
                } else {
                    std::memcpy(host_trellis + static_cast<std::size_t>(slot) * uniform_stride,
                                v.codes.data, static_cast<std::size_t>(uniform_stride));
                }
                std::memcpy(host_suh + static_cast<std::size_t>(slot) * w.exl3_suh_batch_stride_bytes,
                            v.suh.data, static_cast<std::size_t>(w.exl3_suh_batch_stride_bytes));
                std::memcpy(host_svh + static_cast<std::size_t>(slot) * w.exl3_svh_batch_stride_bytes,
                            v.svh.data, static_cast<std::size_t>(w.exl3_svh_batch_stride_bytes));
            }
        }
        auto upload_metadata = [&](Tensor& dst, ByteSpan QuantizedTensorView::*field) {
            const std::size_t stride = (views.front()->*field).size;
            const std::size_t batch = std::min<std::size_t>(vram_experts,
                std::max<std::size_t>(1, gpu::StagedH2DUploader::kDefaultSlotBytes / stride));
            std::vector<std::byte> packed(batch > 1 ? batch * stride : 0);
            std::size_t first = 0;
            while (first < vram_experts) {
                const std::size_t count = std::min(batch, vram_experts - first);
                const void* src = (views[first]->*field).data;
                if (count > 1) {
                    for (std::size_t i = 0; i < count; ++i)
                        std::memcpy(packed.data() + i * stride, (views[first + i]->*field).data, stride);
                    src = packed.data();
                }
                Status copied = copy_h2d_blocking(dst.data<std::byte>() + first * stride,
                                                  src, count * stride, stream);
                if (!copied.ok()) return copied;
                first += count;
            }
            return Status::make_ok();
        };
        st = upload_metadata(w.exl3_suh, &QuantizedTensorView::suh);
        if (!st.ok()) return st;
        st = upload_metadata(w.exl3_svh, &QuantizedTensorView::svh);
        if (!st.ok()) return st;
        st = upload_metadata(w.exl3_marker, &QuantizedTensorView::marker);
        if (!st.ok()) return st;
        return out;
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t max_batch_rows) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Exl3Mul24;
        req.max_k = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        req.max_n = weight.rows;
        const std::uint64_t rows = max_batch_rows;
        req.staging_bytes = rows * req.max_k * 3u + rows * sizeof(float);
        return req;
    }
};

class Int8W32Codec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Int8W32; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView& v,
                                     const PlacementPolicy& policy,
                                     GpuArena& arena,
                                     PinnedHostArena* host_arena,
                                     hipStream_t stream) const override {
        if (v.logical_shape.size() != 2u) {
            return Status::invalid_argument(
                ("int8_w32 matrix must be 2D: " + v.name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t m = static_cast<std::uint64_t>(v.logical_shape[0]);
        const std::uint64_t k = static_cast<std::uint64_t>(v.logical_shape[1]);
        const std::uint64_t kp = static_cast<std::uint64_t>(v.k_padded);
        if (m == 0u || k == 0u || (k % kInt8W32Block) != 0u || kp != k) {
            return Status::invalid_argument(
                ("int8_w32 matrix k must be nonzero multiple of 32: " + v.name).c_str(),
                __FILE__, __LINE__);
        }
        const std::uint64_t blocks = k / kInt8W32Block;
        Status st = expect_span_bytes(v.name + " codes", v.codes, static_cast<std::size_t>(m * k));
        if (!st.ok()) return st;
        st = expect_span_bytes(v.name + " scales", v.metadata1,
                               static_cast<std::size_t>(m * blocks * sizeof(shelf::fp16_t)));
        if (!st.ok()) return st;
        const auto* scale_words = reinterpret_cast<const std::uint16_t*>(v.metadata1.data);
        const std::uint64_t scale_count = m * blocks;
        for (std::uint64_t i = 0; i < scale_count; ++i) {
            if (!valid_fp16_nonnegative_finite(scale_words[i])) {
                return Status::invalid_argument(
                    ("int8_w32 scale is non-finite or negative: " + v.name).c_str(),
                    __FILE__, __LINE__);
            }
        }

        MatrixWeight w;
        w.encoding = MatrixEncoding::Int8W32;
        w.rows = static_cast<std::uint32_t>(m);
        w.cols = static_cast<std::uint32_t>(k);
        w.k_padded = static_cast<std::uint32_t>(k);
        w.codes_row_stride_bytes = static_cast<std::uint32_t>(k);
        w.scale_row_stride_bytes = static_cast<std::uint32_t>(blocks * sizeof(shelf::fp16_t));
        w.storage_scale_stride_bytes = w.scale_row_stride_bytes;

        if (policy.primary == ResidencyKind::PinnedHostUnified) {
            if (host_arena == nullptr) {
                return Status::invalid_argument("pinned host arena is required", __FILE__, __LINE__);
            }
            void* host_codes = nullptr;
            void* host_scales = nullptr;
            st = host_arena->allocate(static_cast<std::size_t>(m * k), &host_codes);
            if (!st.ok()) return st;
            st = host_arena->allocate(static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)),
                                      &host_scales);
            if (!st.ok()) return st;
            std::memcpy(host_codes, v.codes.data, static_cast<std::size_t>(m * k));
            std::memcpy(host_scales, v.metadata1.data,
                        static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)));
            w.host_resident = true;
            w.residency = ResidencyKind::PinnedHostUnified;
            w.host_codes = host_codes;
            w.host_scales = host_scales;
            apply_default_compute_spec(w);
            return w;
        }

        w.codes = alloc_typed_tensor<std::uint8_t>(
            static_cast<std::size_t>(m * k),
            {static_cast<std::size_t>(m), static_cast<std::size_t>(k)},
            {static_cast<std::size_t>(k), 1u}, arena);
        if (w.codes.ndim() == 0u) {
            return Status::insufficient_memory("int8_w32 codes allocation failed", __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.codes.data<void>(), v.codes.data, static_cast<std::size_t>(m * k),
                               stream);
        if (!st.ok()) return st;

        w.scales = alloc_typed_tensor<std::uint16_t>(
            static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)),
            {static_cast<std::size_t>(m), static_cast<std::size_t>(blocks)},
            {static_cast<std::size_t>(blocks), 1u}, arena);
        if (w.scales.ndim() == 0u) {
            return Status::insufficient_memory("int8_w32 scales allocation failed", __FILE__, __LINE__);
        }
        st = copy_h2d_blocking(w.scales.data<void>(), v.metadata1.data,
                               static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)), stream);
        if (!st.ok()) return st;
        apply_default_compute_spec(w);
        return w;
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>&,
        const std::vector<QuantizedTensorView>*,
        const ExpertGroupLoadRequest&,
        GpuArena&,
        PinnedHostArena*,
        hipStream_t) const override {
        return Status::unsupported("int8_w32 does not support rank-3 expert groups",
                                   __FILE__, __LINE__);
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t max_batch_rows) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Int8W32;
        req.max_k = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        req.max_n = weight.rows;
        req.staging_bytes = static_cast<std::uint64_t>(max_batch_rows) * req.max_k * 2u;
        return req;
    }
};

class SrdCodec final : public IQuantCodec {
public:
    WeightFormat format() const noexcept override { return WeightFormat::Srd; }

    Result<MatrixWeight> load_matrix(const QuantizedTensorView&,
                                     const PlacementPolicy&,
                                     GpuArena&,
                                     PinnedHostArena*,
                                     hipStream_t) const override {
        return Status::unsupported("srd loading via WeightStore is not supported",
                                   __FILE__, __LINE__);
    }

    Result<ExpertGroupWeights> load_expert_group(
        const std::vector<QuantizedTensorView>&,
        const std::vector<QuantizedTensorView>*,
        const ExpertGroupLoadRequest&,
        GpuArena&,
        PinnedHostArena*,
        hipStream_t) const override {
        return Status::unsupported("srd does not support rank-3 expert groups",
                                   __FILE__, __LINE__);
    }

    FormatWorkspaceRequirement workspace_requirement(const MatrixWeight& weight,
                                                     uint32_t max_batch_rows) const noexcept override {
        FormatWorkspaceRequirement req;
        req.format = WeightFormat::Srd;
        req.max_k = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        req.max_n = weight.rows;
        req.staging_bytes = static_cast<std::uint64_t>(max_batch_rows) * req.max_k * 2u;
        return req;
    }
};

struct OwnedViewStaging {
    std::vector<float> f32_scales;
    std::vector<std::uint16_t> bf16_data;
};

}

const IQuantCodec& quant_codec_for(WeightFormat format) noexcept {
    static const Bf16Codec kBf16;
    static const Fp8Block128Codec kFp8Block128;
    static const Fp8PerChannelCodec kFp8PerChannel;
    static const Mxfp4Codec kMxfp4;
    static const Exl3Codec kExl3;
    static const Int8W32Codec kInt8W32;
    static const SrdCodec kSrd;
    switch (format) {
        case WeightFormat::Bf16:
            return kBf16;
        case WeightFormat::Fp8Block128:
            return kFp8Block128;
        case WeightFormat::Fp8PerChannel:
            return kFp8PerChannel;
        case WeightFormat::Mxfp4G32:
            return kMxfp4;
        case WeightFormat::Exl3Mul24:
            return kExl3;
        case WeightFormat::Int8W32:
            return kInt8W32;
        case WeightFormat::Srd:
            return kSrd;
    }
    return kBf16;
}

struct WeightStore::Impl {
    enum class Backend : uint8_t {
        ShelfBundle = 0,
        HfQuantized = 1,
        RawSafetensors = 2,
    };

    Backend backend = Backend::RawSafetensors;
    std::string model_dir;
    std::unique_ptr<QuantizedModelReader> bundle_reader;
    mutable Tensor shared_srd_tp_biased;
    SafetensorsCollection collection;
    HfQuantMethod hf_method = HfQuantMethod::None;
    std::unordered_set<std::string> physical_tensors;
    mutable shelf::gpu::StagedH2DUploader uploader;

    shelf::gpu::StagedH2DUploader& upload_target() const {
        auto* active = shelf::gpu::current_staged_uploader();
        return active ? *active : uploader;
    }

    bool has_physical(const std::string& name) const {
        return physical_tensors.find(name) != physical_tensors.end();
    }

    std::string resolve_canonical_name(const std::string& logical) const {
        if (logical == "model.language_model.lm_head.weight" &&
            !has_physical(logical) &&
            !has_physical("model.language_model.lm_head.trellis") &&
            !has_physical("model.language_model.lm_head.int8_w32") &&
            !has_physical("model.language_model.lm_head.int8_w32_scales") &&
            (has_physical("lm_head.weight") ||
             has_physical("lm_head.trellis") ||
             has_physical("lm_head.int8_w32") ||
             has_physical("lm_head.int8_w32_scales"))) {
            return "lm_head.weight";
        }
        return logical;
    }

    bool has_tensor(const std::string& logical_name) const {
        if (backend == Backend::ShelfBundle) {
            return bundle_reader->has_tensor(logical_name);
        }
        const std::string canonical = resolve_canonical_name(logical_name);
        if (has_physical(canonical)) return true;
        if (backend == Backend::HfQuantized) {
            const std::string prefix = strip_weight_suffix(canonical);
            if (has_physical(prefix + ".trellis")) return true;
            if (has_physical(prefix + ".int8_w32") || has_physical(prefix + ".int8_w32_scales")) {
                return true;
            }
        }
        return false;
    }

    Result<TensorProbeInfo> probe(const std::string& logical_name) const {
        if (backend == Backend::ShelfBundle) {
            auto view_res = bundle_reader->resolve(logical_name);
            if (!view_res.ok()) return view_res.status();
            const auto& v = view_res.value();
            TensorProbeInfo info;
            info.format = qqm::to_weight_format(v.encoding);
            info.shape.reserve(v.logical_shape.size());
            for (const int64_t d : v.logical_shape) {
                info.shape.push_back(static_cast<std::uint64_t>(d));
            }
            info.k_padded = static_cast<std::uint64_t>(v.k_padded);
            info.exl3_ka = v.exl3_ka;
            info.exl3_half_rate = v.exl3_half;
            return info;
        }

        const std::string canonical = resolve_canonical_name(logical_name);
        const std::string prefix = strip_weight_suffix(canonical);
        if (backend == Backend::HfQuantized) {
            const bool has_i8_c = has_physical(prefix + ".int8_w32");
            const bool has_i8_s = has_physical(prefix + ".int8_w32_scales");
            if (has_i8_c != has_i8_s) {
                return Status::invalid_argument(
                    ("incomplete int8_w32 tensor pair: " + canonical).c_str(), __FILE__, __LINE__);
            }
            if (has_i8_c && has_i8_s) {
                auto spec_res = collection.tensor_spec(prefix + ".int8_w32");
                if (!spec_res.ok()) return spec_res.status();
                const auto& sp = spec_res.value();
                TensorProbeInfo info;
                info.format = WeightFormat::Int8W32;
                for (const std::size_t d : sp.shape) info.shape.push_back(d);
                info.k_padded = sp.shape.empty() ? 0u : sp.shape.back();
                return info;
            }
            if (has_physical(prefix + ".trellis")) {
                auto suh_res = collection.tensor_spec(prefix + ".suh");
                if (!suh_res.ok()) return suh_res.status();
                auto svh_res = collection.tensor_spec(prefix + ".svh");
                if (!svh_res.ok()) return svh_res.status();
                auto tr_res = collection.tensor_spec(prefix + ".trellis");
                if (!tr_res.ok()) return tr_res.status();
                if (suh_res.value().shape.size() != 1u || svh_res.value().shape.size() != 1u) {
                    return Status::invalid_argument(
                        ("invalid EXL3 suh/svh shape: " + canonical).c_str(), __FILE__, __LINE__);
                }
                const std::uint64_t k = suh_res.value().shape[0];
                const std::uint64_t n = svh_res.value().shape[0];
                TensorProbeInfo info;
                info.format = WeightFormat::Exl3Mul24;
                info.shape = {n, k};
                info.k_padded = k;
                if (!has_physical(prefix + ".rowblk_rates") && tr_res.value().shape.size() == 3u) {
                    const std::uint64_t w = tr_res.value().shape[2];
                    info.exl3_ka = static_cast<std::uint32_t>(w / 16u);
                    info.exl3_half_rate = (w % 16u) != 0u;
                }
                return info;
            }
            if (has_physical(canonical + "_scale_inv")) {
                auto spec_res = collection.tensor_spec(canonical);
                if (!spec_res.ok()) return spec_res.status();
                TensorProbeInfo info;
                info.format = WeightFormat::Fp8Block128;
                for (const std::size_t d : spec_res.value().shape) info.shape.push_back(d);
                info.k_padded = info.shape.empty()
                                    ? 0u
                                    : quantization::quant_padded_k(
                                          info.shape.back(),
                                          quantization::QuantFormatId::Fp8Finegrained);
                return info;
            }
            if (has_physical(canonical + "_scale")) {
                auto spec_res = collection.tensor_spec(canonical);
                if (!spec_res.ok()) return spec_res.status();
                const auto& sp = spec_res.value();
                TensorProbeInfo info;
                if (sp.dtype == io::SType::U8 && sp.shape.size() == 2u) {
                    const std::uint64_t n = sp.shape[0];
                    const std::uint64_t k = sp.shape[1] * quantization::kMxfp4WeightsPerCode;
                    info.format = WeightFormat::Mxfp4G32;
                    info.shape = {n, k};
                    info.k_padded = quantization::quant_padded_k(
                        k, quantization::QuantFormatId::Mxfp4Finegrained);
                    return info;
                }
                if (sp.dtype == io::SType::F8_E4M3 && sp.shape.size() == 2u) {
                    info.format = WeightFormat::Fp8PerChannel;
                    info.shape = {sp.shape[0], sp.shape[1]};
                    info.k_padded = sp.shape[1];
                    return info;
                }
                return Status::unsupported(
                    ("unsupported quantized scale tensor dtype: " + canonical).c_str(),
                    __FILE__, __LINE__);
            }
        }

        auto spec_res = collection.tensor_spec(canonical);
        if (!spec_res.ok()) return spec_res.status();
        TensorProbeInfo info;
        info.format = WeightFormat::Bf16;
        for (const std::size_t d : spec_res.value().shape) info.shape.push_back(d);
        info.k_padded = info.shape.empty() ? 0u : info.shape.back();
        return info;
    }

    Result<QuantizedTensorView> resolve_view(const std::string& logical_name,
                                             OwnedViewStaging& staging) const {
        if (backend == Backend::ShelfBundle) {
            return bundle_reader->resolve(logical_name);
        }
        const std::string canonical = resolve_canonical_name(logical_name);
        const std::string prefix = strip_weight_suffix(canonical);

        if (backend == Backend::HfQuantized) {
            const bool has_i8_c = has_physical(prefix + ".int8_w32");
            const bool has_i8_s = has_physical(prefix + ".int8_w32_scales");
            if (has_i8_c != has_i8_s) {
                return Status::invalid_argument(
                    ("incomplete int8_w32 tensor pair: " + canonical).c_str(), __FILE__, __LINE__);
            }
            if (has_i8_c && has_i8_s) {
                const std::string cname = prefix + ".int8_w32";
                const std::string sname = prefix + ".int8_w32_scales";
                auto cspec = collection.tensor_spec(cname);
                if (!cspec.ok()) return cspec.status();
                auto sspec = collection.tensor_spec(sname);
                if (!sspec.ok()) return sspec.status();
                if (cspec.value().dtype != io::SType::I8 || cspec.value().shape.size() != 2u ||
                    sspec.value().dtype != io::SType::F16 || sspec.value().shape.size() != 2u) {
                    return Status::invalid_argument(
                        ("invalid int8_w32 tensor dtype or rank: " + canonical).c_str(),
                        __FILE__, __LINE__);
                }
                std::size_t cbytes = 0u, sbytes = 0u;
                auto cdata = collection.tensor_data(cname, cbytes);
                if (!cdata.ok()) return cdata.status();
                auto sdata = collection.tensor_data(sname, sbytes);
                if (!sdata.ok()) return sdata.status();
                QuantizedTensorView v;
                v.name = canonical;
                v.encoding = QuantizedEncoding::Int8W32;
                v.logical_shape = {static_cast<int64_t>(cspec.value().shape[0]),
                                   static_cast<int64_t>(cspec.value().shape[1])};
                v.k_padded = v.logical_shape[1];
                v.scale_block_n = 1u;
                v.scale_block_k = quantization::kInt8W32ScaleBlockK;
                v.codes = ByteSpan{cdata.value(), cbytes};
                v.metadata1 = ByteSpan{sdata.value(), sbytes};
                return v;
            }

            if (has_physical(prefix + ".trellis")) {
                const std::string tname = prefix + ".trellis";
                const std::string suname = prefix + ".suh";
                const std::string svname = prefix + ".svh";
                const std::string mname = prefix + ".mul1";
                auto tspec = collection.tensor_spec(tname);
                if (!tspec.ok()) return tspec.status();
                auto suspec = collection.tensor_spec(suname);
                if (!suspec.ok()) return suspec.status();
                auto svspec = collection.tensor_spec(svname);
                if (!svspec.ok()) return svspec.status();
                auto mspec = collection.tensor_spec(mname);
                if (!mspec.ok()) return mspec.status();
                if (tspec.value().dtype != io::SType::I16 ||
                    suspec.value().dtype != io::SType::F16 || suspec.value().shape.size() != 1u ||
                    svspec.value().dtype != io::SType::F16 || svspec.value().shape.size() != 1u ||
                    mspec.value().dtype != io::SType::I32) {
                    return Status::invalid_argument(
                        ("invalid EXL3 tensor metadata: " + canonical).c_str(), __FILE__, __LINE__);
                }
                const std::uint64_t k = suspec.value().shape[0];
                const std::uint64_t n = svspec.value().shape[0];
                std::size_t tbytes = 0u, subytes = 0u, svbytes = 0u, mbytes = 0u;
                auto tdata = collection.tensor_data(tname, tbytes);
                if (!tdata.ok()) return tdata.status();
                auto sudata = collection.tensor_data(suname, subytes);
                if (!sudata.ok()) return sudata.status();
                auto svdata = collection.tensor_data(svname, svbytes);
                if (!svdata.ok()) return svdata.status();
                auto mdata = collection.tensor_data(mname, mbytes);
                if (!mdata.ok()) return mdata.status();

                QuantizedTensorView v;
                v.name = canonical;
                v.encoding = QuantizedEncoding::Exl3;
                v.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
                v.k_padded = static_cast<int64_t>(k);
                v.codes = ByteSpan{tdata.value(), tbytes};
                v.suh = ByteSpan{sudata.value(), subytes};
                v.svh = ByteSpan{svdata.value(), svbytes};
                v.marker = ByteSpan{mdata.value(), mbytes};

                const std::string rname = prefix + ".rowblk_rates";
                const std::string oname = prefix + ".rowblk_word_offs";
                if (has_physical(rname) || has_physical(oname)) {
                    if (!has_physical(rname) || !has_physical(oname)) {
                        return Status::invalid_argument(
                            ("incomplete EXL3 row block table: " + canonical).c_str(),
                            __FILE__, __LINE__);
                    }
                    auto rspec = collection.tensor_spec(rname);
                    if (!rspec.ok()) return rspec.status();
                    auto ospec = collection.tensor_spec(oname);
                    if (!ospec.ok()) return ospec.status();
                    std::size_t rbytes = 0u, obytes = 0u;
                    auto rdata = collection.tensor_data(rname, rbytes);
                    if (!rdata.ok()) return rdata.status();
                    auto odata = collection.tensor_data(oname, obytes);
                    if (!odata.ok()) return odata.status();
                    const std::size_t count = n / 128u;
                    if (rspec.value().dtype != io::SType::U8 ||
                        rspec.value().shape.size() != 1u || rspec.value().shape[0] != count ||
                        ospec.value().dtype != io::SType::I64 ||
                        ospec.value().shape.size() != 1u || ospec.value().shape[0] != count + 1u) {
                        return Status::invalid_argument(
                            ("invalid EXL3 row block table shape: " + canonical).c_str(),
                            __FILE__, __LINE__);
                    }
                    v.row_blocks.reserve(count + 1u);
                    for (std::size_t b = 0; b <= count; ++b) {
                        std::uint64_t off = 0u;
                        std::memcpy(&off,
                                    static_cast<const std::uint8_t*>(odata.value()) + b * 8u, 8u);
                        const std::uint32_t rate =
                            b < count ? static_cast<const std::uint8_t*>(rdata.value())[b] : 0u;
                        v.row_blocks.push_back({off, rate});
                    }
                    if ((tbytes % 4u) != 0u ||
                        !quantization::exl3::exl3_valid_row_blocks(
                            k, n, v.row_blocks.data(), v.row_blocks.size(), tbytes / 4u)) {
                        return Status::invalid_argument(
                            ("invalid EXL3 row block table: " + canonical).c_str(),
                            __FILE__, __LINE__);
                    }
                } else {
                    const auto& sh = tspec.value().shape;
                    if (sh.size() != 3u || sh[0] != k / 16u || sh[1] != n / 16u ||
                        sh[2] > 128u || (sh[2] % 8u) != 0u ||
                        !quantization::exl3::exl3_valid_rate_x2(sh[2] / 8u)) {
                        return Status::invalid_argument(
                            ("invalid EXL3 tile shape or rate: " + canonical).c_str(),
                            __FILE__, __LINE__);
                    }
                    v.exl3_ka = static_cast<std::uint32_t>(sh[2] / 16u);
                    v.exl3_half = (sh[2] % 16u) != 0u;
                }
                return v;
            }

            if (has_physical(canonical + "_scale_inv")) {
                const std::string sname = canonical + "_scale_inv";
                auto cspec = collection.tensor_spec(canonical);
                if (!cspec.ok()) return cspec.status();
                auto sspec = collection.tensor_spec(sname);
                if (!sspec.ok()) return sspec.status();
                if ((cspec.value().dtype != io::SType::F8_E4M3 &&
                     cspec.value().dtype != io::SType::U8) ||
                    (cspec.value().shape.size() != 2u && cspec.value().shape.size() != 3u)) {
                    return Status::unsupported(
                        ("fp8 weight must be rank-2 or rank-3 E4M3: " + canonical).c_str(),
                        __FILE__, __LINE__);
                }
                std::size_t cbytes = 0u, sbytes = 0u;
                auto cdata = collection.tensor_data(canonical, cbytes);
                if (!cdata.ok()) return cdata.status();
                auto sdata = collection.tensor_data(sname, sbytes);
                if (!sdata.ok()) return sdata.status();

                const bool s_bf16 = sspec.value().dtype == io::SType::BF16;
                const bool s_f32 = sspec.value().dtype == io::SType::F32;
                if (!s_bf16 && !s_f32) {
                    return Status::unsupported(
                        ("fp8 scale_inv must be BF16 or F32: " + sname).c_str(),
                        __FILE__, __LINE__);
                }

                QuantizedTensorView v;
                v.name = canonical;
                v.encoding = QuantizedEncoding::Fp8;
                for (const std::size_t d : cspec.value().shape) {
                    v.logical_shape.push_back(static_cast<int64_t>(d));
                }
                v.k_padded = static_cast<int64_t>(quantization::quant_padded_k(
                    cspec.value().shape.back(), quantization::QuantFormatId::Fp8Finegrained));
                v.scale_block_n = quantization::kFp8ScaleBlockN;
                v.scale_block_k = quantization::kFp8ScaleBlockK;
                v.codes = ByteSpan{cdata.value(), cbytes};
                if (s_f32) {
                    v.metadata1 = ByteSpan{sdata.value(), sbytes};
                } else {
                    const std::size_t count = sbytes / 2u;
                    staging.f32_scales.resize(count);
                    const auto* src = static_cast<const std::uint16_t*>(sdata.value());
                    for (std::size_t i = 0; i < count; ++i) {
                        staging.f32_scales[i] = bf16_bits_to_f32(src[i]);
                    }
                    v.metadata1 = ByteSpan{staging.f32_scales.data(),
                                           staging.f32_scales.size() * sizeof(float)};
                }
                return v;
            }

            if (has_physical(canonical + "_scale")) {
                const std::string sname = canonical + "_scale";
                auto cspec = collection.tensor_spec(canonical);
                if (!cspec.ok()) return cspec.status();
                auto sspec = collection.tensor_spec(sname);
                if (!sspec.ok()) return sspec.status();
                std::size_t cbytes = 0u, sbytes = 0u;
                auto cdata = collection.tensor_data(canonical, cbytes);
                if (!cdata.ok()) return cdata.status();
                auto sdata = collection.tensor_data(sname, sbytes);
                if (!sdata.ok()) return sdata.status();

                if (cspec.value().dtype == io::SType::U8 && cspec.value().shape.size() == 2u) {
                    const std::uint64_t n = cspec.value().shape[0];
                    const std::uint64_t k =
                        cspec.value().shape[1] * quantization::kMxfp4WeightsPerCode;
                    QuantizedTensorView v;
                    v.name = canonical;
                    v.encoding = QuantizedEncoding::Mxfp4;
                    v.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
                    v.k_padded = static_cast<int64_t>(quantization::quant_padded_k(
                        k, quantization::QuantFormatId::Mxfp4Finegrained));
                    v.scale_block_n = 1u;
                    v.scale_block_k = quantization::kMxfp4ScaleBlockK;
                    v.codes = ByteSpan{cdata.value(), cbytes};
                    v.metadata1 = ByteSpan{sdata.value(), sbytes};
                    return v;
                }
                if (cspec.value().dtype == io::SType::F8_E4M3 &&
                    cspec.value().shape.size() == 2u) {
                    QuantizedTensorView v;
                    v.name = canonical;
                    v.encoding = QuantizedEncoding::Fp8PerChannel;
                    v.logical_shape = {static_cast<int64_t>(cspec.value().shape[0]),
                                       static_cast<int64_t>(cspec.value().shape[1])};
                    v.k_padded = v.logical_shape[1];
                    v.scale_block_n = 1u;
                    v.scale_block_k = 0u;
                    v.codes = ByteSpan{cdata.value(), cbytes};
                    v.metadata1 = ByteSpan{sdata.value(), sbytes};
                    return v;
                }
                return Status::unsupported(
                    ("unsupported quantized scale tensor dtype: " + canonical).c_str(),
                    __FILE__, __LINE__);
            }
        }

        auto spec = collection.tensor_spec(canonical);
        if (!spec.ok()) return spec.status();
        const auto& sp = spec.value();
        if (sp.dtype != io::SType::BF16 && sp.dtype != io::SType::F16 &&
            sp.dtype != io::SType::F32) {
            return Status::unsupported(
                ("unsupported tensor dtype: " + canonical).c_str(), __FILE__, __LINE__);
        }
        if (sp.shape.empty()) {
            return Status::invalid_argument(
                ("tensor has empty shape: " + canonical).c_str(), __FILE__, __LINE__);
        }
        std::size_t bytes = 0u;
        auto data = collection.tensor_data(canonical, bytes);
        if (!data.ok()) return data.status();

        QuantizedTensorView v;
        v.name = canonical;
        v.encoding = QuantizedEncoding::Bf16;
        for (const std::size_t d : sp.shape) v.logical_shape.push_back(static_cast<int64_t>(d));
        v.k_padded = v.logical_shape.back();
        if (sp.dtype == io::SType::BF16) {
            v.data = ByteSpan{data.value(), bytes};
        } else if (sp.dtype == io::SType::F32) {
            const std::size_t count = bytes / 4u;
            staging.bf16_data.resize(count);
            const auto* src = static_cast<const float*>(data.value());
            for (std::size_t i = 0; i < count; ++i) {
                staging.bf16_data[i] = shelf::f32_to_bf16_rne(src[i]);
            }
            v.data = ByteSpan{staging.bf16_data.data(), staging.bf16_data.size() * 2u};
        } else {
            const std::size_t count = bytes / 2u;
            staging.bf16_data.resize(count);
            const auto* src = static_cast<const std::uint16_t*>(data.value());
            for (std::size_t i = 0; i < count; ++i) {
                staging.bf16_data[i] =
                    shelf::f32_to_bf16_rne(quantization::exl3::f32_from_f16_bits(src[i]));
            }
            v.data = ByteSpan{staging.bf16_data.data(), staging.bf16_data.size() * 2u};
        }
        return v;
    }
};

WeightStore::WeightStore() = default;
WeightStore::~WeightStore() = default;
WeightStore::WeightStore(WeightStore&&) noexcept = default;
WeightStore& WeightStore::operator=(WeightStore&&) noexcept = default;

Result<WeightStore> WeightStore::open(const std::string& model_dir, bool verify_payload_crc) {
    WeightStore store;
    store.impl_ = std::make_unique<Impl>();
    store.impl_->model_dir = model_dir;

    if (is_shelf_bundle_dir(model_dir)) {
        auto opened = QuantizedModelReader::open(model_dir, verify_payload_crc);
        if (!opened.ok()) return opened.status();
        Status st = validate_quantized_model(opened.value());
        if (!st.ok()) return st;
        store.impl_->backend = Impl::Backend::ShelfBundle;
        store.impl_->bundle_reader =
            std::make_unique<QuantizedModelReader>(opened.release());
        return store;
    }

    auto srd_method = qqb::detect_hf_quant_method(model_dir);
    if (srd_method.ok() && srd_method.value() == HfQuantMethod::Srd) {
        std::ifstream cf(fs::path(model_dir) / "srd_config.json", std::ios::binary);
        if (!cf) {
            return Status::invalid_argument("cannot open srd_config.json", __FILE__, __LINE__);
        }
        nlohmann::json cfg;
        try {
            cf >> cfg;
        } catch (const nlohmann::json::exception& e) {
            return Status::invalid_argument(e.what(), __FILE__, __LINE__);
        }
        std::vector<std::string> logical_names;
        if (cfg.contains("quantized_layers") && cfg["quantized_layers"].is_object()) {
            for (auto it = cfg["quantized_layers"].begin(); it != cfg["quantized_layers"].end(); ++it) {
                logical_names.push_back(it.key() + ".weight");
            }
        }
        if (cfg.contains("other_keys") && cfg["other_keys"].is_array()) {
            for (const auto& item : cfg["other_keys"]) {
                if (item.is_string()) {
                    logical_names.push_back(item.get<std::string>());
                }
            }
        }
        auto src_res = qqb::synthesize_hf_quantized_source(
            model_dir, logical_names, verify_payload_crc);
        if (!src_res.ok()) return src_res.status();
        auto opened = QuantizedModelReader::open_hf_source(src_res.release(), verify_payload_crc);
        if (!opened.ok()) return opened.status();
        store.impl_->backend = Impl::Backend::ShelfBundle;
        store.impl_->bundle_reader =
            std::make_unique<QuantizedModelReader>(opened.release());
        return store;
    }

    auto col = SafetensorsCollection::open(model_dir);
    if (!col.ok()) return col.status();
    auto names = col.value().tensor_names();
    if (!names.ok()) return names.status();
    store.impl_->collection = col.release();
    store.impl_->physical_tensors.reserve(names.value().size());
    for (const std::string& n : names.value()) {
        store.impl_->physical_tensors.insert(n);
    }

    if (qqb::is_hf_quantized_model_dir(model_dir)) {
        store.impl_->backend = Impl::Backend::HfQuantized;
        auto method_res = qqb::detect_hf_quant_method(model_dir);
        if (method_res.ok()) {
            store.impl_->hf_method = method_res.value();
        }
    } else {
        store.impl_->backend = Impl::Backend::RawSafetensors;
    }
    return store;
}

bool WeightStore::is_quantized() const noexcept {
    return impl_ != nullptr && impl_->backend != Impl::Backend::RawSafetensors;
}

const std::string& WeightStore::model_dir() const noexcept {
    static const std::string kEmpty;
    return impl_ != nullptr ? impl_->model_dir : kEmpty;
}

bool WeightStore::has_tensor(const std::string& logical_name) const {
    if (impl_ == nullptr) return false;
    return impl_->has_tensor(logical_name);
}

Result<WeightFormat> WeightStore::probe_format(const std::string& logical_name) const {
    auto info = probe(logical_name);
    if (!info.ok()) return info.status();
    return info.value().format;
}

Result<TensorProbeInfo> WeightStore::probe(const std::string& logical_name) const {
    if (impl_ == nullptr) {
        return Status::invalid_state("WeightStore is not open", __FILE__, __LINE__);
    }
    return impl_->probe(logical_name);
}

Result<TensorPartitionDesc> WeightStore::make_partition_desc(const ShardSpec& shard,
                                                             uint64_t global_rows,
                                                             uint64_t global_cols) {
    return make_nd_partition(
        shard, {static_cast<int64_t>(global_rows), static_cast<int64_t>(global_cols)});
}

Result<Tensor> WeightStore::load_vector(const std::string& logical_name,
                                        GpuArena& arena,
                                        hipStream_t stream,
                                        const ShardSpec& shard,
                                        bool preserve_f32) const {
    if (impl_ == nullptr) {
        return Status::invalid_state("WeightStore is not open", __FILE__, __LINE__);
    }
    shelf::gpu::ScopedStagedH2DUploader upload_scope(impl_->upload_target());

    if (preserve_f32 && impl_->backend != Impl::Backend::ShelfBundle) {
        const std::string canonical = impl_->resolve_canonical_name(logical_name);
        auto spec_res = impl_->collection.tensor_spec(canonical);
        if (spec_res.ok() && spec_res.value().dtype == io::SType::F32) {
            const auto& sp = spec_res.value();
            std::size_t bytes = 0u;
            auto data_res = impl_->collection.tensor_data(canonical, bytes);
            if (!data_res.ok()) return data_res.status();
            if (!shard_is_active(shard)) {
                const auto strides = contiguous_strides(sp.shape);
                Tensor t = alloc_typed_tensor<float>(bytes, sp.shape, strides, arena);
                if (t.ndim() == 0u) {
                    return Status::insufficient_memory(
                        ("f32 vector allocation failed: " + logical_name).c_str(),
                        __FILE__, __LINE__);
                }
                Status st = copy_h2d_blocking(t.data<void>(), data_res.value(), bytes, stream);
                if (!st.ok()) return st;
                return t;
            }
            std::vector<int64_t> gshape;
            for (const std::size_t d : sp.shape) gshape.push_back(static_cast<int64_t>(d));
            auto part_res = make_nd_partition(shard, gshape);
            if (!part_res.ok()) return part_res.status();
            const auto& part = part_res.value();
            if (part.axis != 0) {
                return Status::unsupported("f32 vector partition only supports axis 0",
                                           __FILE__, __LINE__);
            }
            std::size_t inner_elems = 1u;
            for (std::size_t i = 1u; i < sp.shape.size(); ++i) inner_elems *= sp.shape[i];
            std::size_t local_dim0 = 0u;
            for (const auto& r : part.ranges) local_dim0 += static_cast<std::size_t>(r.extent);
            std::vector<float> sliced(local_dim0 * inner_elems);
            const auto* src = static_cast<const float*>(data_res.value());
            std::size_t dst_off = 0u;
            for (const auto& r : part.ranges) {
                const std::size_t count = static_cast<std::size_t>(r.extent) * inner_elems;
                std::memcpy(sliced.data() + dst_off,
                            src + static_cast<std::size_t>(r.global_offset) * inner_elems,
                            count * sizeof(float));
                dst_off += count;
            }
            std::vector<std::size_t> lshape = sp.shape;
            lshape[0] = local_dim0;
            const auto lstrides = contiguous_strides(lshape);
            Tensor t = alloc_typed_tensor<float>(sliced.size() * sizeof(float), lshape, lstrides,
                                                 arena);
            if (t.ndim() == 0u) {
                return Status::insufficient_memory(
                    ("f32 partitioned vector allocation failed: " + logical_name).c_str(),
                    __FILE__, __LINE__);
            }
            Status st = copy_h2d_blocking(t.data<void>(), sliced.data(),
                                          sliced.size() * sizeof(float), stream);
            if (!st.ok()) return st;
            return t;
        }
    }

    OwnedViewStaging staging;
    auto view_res = impl_->resolve_view(logical_name, staging);
    if (!view_res.ok()) return view_res.status();

    OwnedCanonicalTensor owned;
    QuantizedTensorView local;
    const QuantizedTensorView* resolved = &view_res.value();
    if (shard_is_active(shard)) {
        auto part_res = make_nd_partition(shard, resolved->logical_shape);
        if (!part_res.ok()) return part_res.status();
        Status st = materialize_rank_local_canonical(part_res.value(), *resolved, owned, local);
        if (!st.ok()) return st;
        resolved = &local;
    }

    if (resolved->encoding != QuantizedEncoding::Bf16) {
        return Status::invalid_argument(
            ("vector tensor must be BF16: " + logical_name).c_str(), __FILE__, __LINE__);
    }
    std::vector<std::size_t> shape;
    std::size_t elems = 1u;
    for (const int64_t d : resolved->logical_shape) {
        if (d <= 0) {
            return Status::invalid_argument(
                ("invalid vector shape: " + logical_name).c_str(), __FILE__, __LINE__);
        }
        shape.push_back(static_cast<std::size_t>(d));
        elems *= static_cast<std::size_t>(d);
    }
    Status st = expect_span_bytes(logical_name, resolved->data, elems * 2u);
    if (!st.ok()) return st;
    const auto strides = contiguous_strides(shape);
    Tensor t = alloc_typed_tensor<std::uint16_t>(elems * 2u, shape, strides, arena);
    if (t.ndim() == 0u) {
        return Status::insufficient_memory(
            ("vector allocation failed: " + logical_name).c_str(), __FILE__, __LINE__);
    }
    st = copy_h2d_blocking(t.data<void>(), resolved->data.data, resolved->data.size, stream);
    if (!st.ok()) return st;
    return t;
}

Result<MatrixWeight> WeightStore::load_matrix(const MatrixLoadRequest& req,
                                              GpuArena& arena,
                                              PinnedHostArena* host_arena,
                                              hipStream_t stream) const {
    if (impl_ == nullptr) {
        return Status::invalid_state("WeightStore is not open", __FILE__, __LINE__);
    }
    shelf::gpu::ScopedStagedH2DUploader upload_scope(impl_->upload_target());
    OwnedViewStaging staging;
    auto view_res = impl_->resolve_view(req.logical_name, staging);
    if (!view_res.ok()) return view_res.status();

    const QuantizedTensorView& global = view_res.value();
    if (global.logical_shape.size() != 2u) {
        return Status::invalid_argument(
            ("matrix tensor must be 2D: " + req.logical_name).c_str(), __FILE__, __LINE__);
    }
    if (req.expected_rows != 0u &&
        static_cast<std::uint64_t>(global.logical_shape[0]) != req.expected_rows) {
        return Status::invalid_argument(
            ("matrix row count mismatch: " + req.logical_name).c_str(), __FILE__, __LINE__);
    }
    if (req.expected_cols != 0u &&
        static_cast<std::uint64_t>(global.logical_shape[1]) != req.expected_cols) {
        return Status::invalid_argument(
            ("matrix col count mismatch: " + req.logical_name).c_str(), __FILE__, __LINE__);
    }

    OwnedCanonicalTensor owned;
    QuantizedTensorView local;
    const QuantizedTensorView* resolved = &global;
    std::optional<TensorPartitionDesc> applied_partition;
    if (shard_is_active(req.shard)) {
        auto part_res = make_nd_partition(req.shard, global.logical_shape);
        if (!part_res.ok()) return part_res.status();
        Status st = materialize_rank_local_canonical(part_res.value(), global, owned, local);
        if (!st.ok()) return st;
        resolved = &local;
        applied_partition = part_res.release();
    }

    const WeightFormat fmt = qqm::to_weight_format(resolved->encoding);
    if (fmt == WeightFormat::Srd && impl_->backend == Impl::Backend::ShelfBundle &&
        impl_->bundle_reader != nullptr && !applied_partition.has_value()) {
        WeightLoadOptions wopts{};
        wopts.shared_srd_tp_biased = &impl_->shared_srd_tp_biased;
        return load_quantized_matrix(*impl_->bundle_reader, req.logical_name, arena, stream, wopts);
    }
    const IQuantCodec& codec = quant_codec_for(fmt);
    auto loaded = codec.load_matrix(*resolved, req.placement, arena, host_arena, stream);
    if (!loaded.ok()) return loaded.status();
    if (applied_partition.has_value()) {
        loaded.value().partition = std::move(*applied_partition);
    }
    return loaded;
}

Result<ExpertGroupWeights> WeightStore::load_expert_group(const ExpertGroupLoadRequest& req,
                                                          GpuArena& arena,
                                                          PinnedHostArena* host_arena,
                                                          hipStream_t stream) const {
    if (impl_ == nullptr) {
        return Status::invalid_state("WeightStore is not open", __FILE__, __LINE__);
    }
    shelf::gpu::ScopedStagedH2DUploader upload_scope(impl_->upload_target());

    std::vector<OwnedViewStaging> primary_staging;
    std::vector<QuantizedTensorView> primary_views;
    std::vector<OwnedViewStaging> second_staging;
    std::vector<QuantizedTensorView> second_views;

    if (!req.per_expert_names.empty()) {
        primary_staging.resize(req.per_expert_names.size());
        primary_views.reserve(req.per_expert_names.size());
        for (std::size_t i = 0; i < req.per_expert_names.size(); ++i) {
            auto v = impl_->resolve_view(req.per_expert_names[i], primary_staging[i]);
            if (!v.ok()) return v.status();
            primary_views.push_back(v.release());
        }
        if (!req.fused_second_expert_names.empty()) {
            if (req.fused_second_expert_names.size() != req.per_expert_names.size()) {
                return Status::invalid_argument("fused_second_expert_names size mismatch",
                                                __FILE__, __LINE__);
            }
            second_staging.resize(req.fused_second_expert_names.size());
            second_views.reserve(req.fused_second_expert_names.size());
            for (std::size_t i = 0; i < req.fused_second_expert_names.size(); ++i) {
                auto v = impl_->resolve_view(req.fused_second_expert_names[i], second_staging[i]);
                if (!v.ok()) return v.status();
                second_views.push_back(v.release());
            }
        }
    } else if (!req.logical_prefix.empty()) {
        primary_staging.resize(1u);
        auto v = impl_->resolve_view(req.logical_prefix, primary_staging[0]);
        if (!v.ok()) return v.status();
        primary_views.push_back(v.release());
    } else {
        return Status::invalid_argument("ExpertGroupLoadRequest requires names or logical_prefix",
                                        __FILE__, __LINE__);
    }

    const WeightFormat fmt = qqm::to_weight_format(primary_views.front().encoding);
    const IQuantCodec& codec = quant_codec_for(fmt);
    return codec.load_expert_group(
        primary_views, second_views.empty() ? nullptr : &second_views,
        req, arena, host_arena, stream);
}

Result<ExpertGroupWeights> WeightStore::load_expert_group_from_reader(
    const QuantizedModelReader& reader,
    const ExpertGroupLoadRequest& req,
    GpuArena& arena,
    PinnedHostArena* host_arena,
    hipStream_t stream) {
    std::vector<QuantizedTensorView> primary_views;
    std::vector<QuantizedTensorView> second_views;

    if (!req.per_expert_names.empty()) {
        primary_views.reserve(req.per_expert_names.size());
        for (const auto& name : req.per_expert_names) {
            auto v = reader.resolve(name);
            if (!v.ok()) return v.status();
            primary_views.push_back(v.release());
        }
        if (!req.fused_second_expert_names.empty()) {
            if (req.fused_second_expert_names.size() != req.per_expert_names.size()) {
                return Status::invalid_argument("fused_second_expert_names size mismatch",
                                                __FILE__, __LINE__);
            }
            second_views.reserve(req.fused_second_expert_names.size());
            for (const auto& name : req.fused_second_expert_names) {
                auto v = reader.resolve(name);
                if (!v.ok()) return v.status();
                second_views.push_back(v.release());
            }
        }
    } else if (!req.logical_prefix.empty()) {
        auto v = reader.resolve(req.logical_prefix);
        if (!v.ok()) return v.status();
        primary_views.push_back(v.release());
    } else {
        return Status::invalid_argument("ExpertGroupLoadRequest requires names or logical_prefix",
                                        __FILE__, __LINE__);
    }

    const WeightFormat fmt = qqm::to_weight_format(primary_views.front().encoding);
    const IQuantCodec& codec = quant_codec_for(fmt);
    shelf::gpu::ScopedStagedH2DUploader upload_scope;
    auto loaded = codec.load_expert_group(
        primary_views, second_views.empty() ? nullptr : &second_views,
        req, arena, host_arena, stream);
    Status scope_st = upload_scope.shutdown();
    if (!loaded.ok()) return loaded.status();
    if (!scope_st.ok()) return scope_st;
    return loaded;
}

FormatWorkspaceRequirement WeightStore::workspace_requirement(
    const MatrixWeight& weight, uint32_t max_batch_rows) noexcept {
    return quant_codec_for(weight.format()).workspace_requirement(weight, max_batch_rows);
}

}
