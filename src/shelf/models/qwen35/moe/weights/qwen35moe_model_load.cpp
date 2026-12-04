#include <shelf/models/qwen35/moe/weights/qwen35moe_model_load.h>
#include <shelf/core/memory/types.h>

#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/models/common/qwen_hybrid/weight_validation.h>
#include <shelf/weights/weight_loader.h>

#include <filesystem>
#include <cstring>
#include <string>
#include <vector>

namespace shelf::qwen35::moe {
namespace {

namespace fs = std::filesystem;
namespace qhy = ::shelf::qwen_hybrid;
namespace qqb = ::shelf::quantization::bundle;
namespace qqm = ::shelf::quantization::manifest;
using ::shelf::weights::MatrixWeight;

::shelf::gpu::Tensor alloc_i32(std::uint64_t count, const std::vector<std::size_t>& shape,
                             const std::vector<std::size_t>& strides, gpu::GpuArena& arena) {
    auto view = arena.allocate_aligned(static_cast<std::size_t>(count * sizeof(std::int32_t)),
                                       256u);
    if (!view.ok()) return {};
    auto tensor = ::shelf::gpu::Tensor::create<std::int32_t>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

Status copy_to_device_sync(void* dst, const void* src, std::size_t bytes, hipStream_t stream,
                           const char* what) {
    const hipError_t error = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
    if (error != hipSuccess)
        return Status::hip_error(what, hipGetErrorString(error), __FILE__, __LINE__);
    const hipError_t sync_error = hipStreamSynchronize(stream);
    if (sync_error != hipSuccess)
        return Status::hip_error(what, hipGetErrorString(sync_error), __FILE__, __LINE__);
    return Status::make_ok();
}

// Router and shared expert, in the order a request list carries them.
constexpr const char* kMoeAuxSuffixes[] = {
    "gate.weight",
    "shared_expert_gate.weight",
    "shared_expert.gate_proj.weight",
    "shared_expert.up_proj.weight",
    "shared_expert.down_proj.weight",
};

Status load_aux_matrix(const qqb::QuantizedModelReader& reader, const std::string& mlp,
                       std::size_t aux, gpu::GpuArena& arena, hipStream_t stream,
                       const ::shelf::weights::WeightLoadOptions& weight_options,
                       MatrixWeight& dst) {
    auto m = ::shelf::weights::load_quantized_matrix(
        reader, mlp + kMoeAuxSuffixes[aux], arena, stream, weight_options);
    if (!m.ok()) return m.status();
    dst = m.release();
    return Status::make_ok();
}

Status check_exl3_plane(const MatrixWeight& w, uint32_t experts, uint32_t rows, uint32_t cols,
                        const char* tag) {
    if (w.encoding != ::shelf::weights::MatrixEncoding::Exl3)
        return Status::invalid_argument(
            (std::string(tag) + ": expert plane is not EXL3").c_str(), __FILE__, __LINE__);
    if (w.experts != experts)
        return Status::invalid_argument(
            (std::string(tag) + ": expert count differs from the plan").c_str(), __FILE__,
            __LINE__);
    if (w.rows != rows || w.cols != cols || w.k_padded != cols)
        return Status::invalid_argument(
            (std::string(tag) + ": per-expert geometry differs from the plan").c_str(),
            __FILE__, __LINE__);
    if ((rows % 128u) != 0u || (cols % 128u) != 0u || (w.exl3_half && (w.exl3_ka < 2u || w.exl3_ka > 4u)))
        return Status::invalid_argument(
            (std::string(tag) + ": EXL3 expert shape or bit rate is unsupported").c_str(),
            __FILE__, __LINE__);
    const uint64_t words = 16u * w.exl3_ka + 8u * w.exl3_half;
    const uint64_t trellis_bytes = (static_cast<uint64_t>(cols) / 16u) *
                                   (static_cast<uint64_t>(rows) / 16u) * words * 2u;
    const bool mixed = w.exl3_rate_blocks.ndim() != 0u;
    if ((!mixed && w.exl3_ka < 1u) || w.exl3_ka > 8u || w.preshuffled ||
        w.codes_row_stride_bytes != (rows / 16u) * words * 2u ||
        w.codes_batch_stride_bytes != trellis_bytes ||
        w.exl3_suh_batch_stride_bytes != static_cast<uint64_t>(cols) * 2u ||
        w.exl3_svh_batch_stride_bytes != static_cast<uint64_t>(rows) * 2u ||
        w.exl3_marker_batch_stride_bytes != 4u)
        return Status::invalid_argument(
            (std::string(tag) + ": EXL3 expert strides or bit rate differ from the payload")
            .c_str(),
            __FILE__, __LINE__);
    if ((mixed ? w.codes.ndim() != 1 : w.codes.ndim() != 2) || w.exl3_suh.ndim() != 2 || w.exl3_svh.ndim() != 2 ||
        w.exl3_marker.ndim() != 2 ||
        w.codes.element_size() != 1u || (!mixed && w.codes.dim(1) != trellis_bytes) ||
        w.exl3_suh.element_size() != sizeof(uint16_t) ||
        w.exl3_svh.element_size() != sizeof(uint16_t) || w.exl3_marker.element_size() != 1u ||
        (!mixed && static_cast<uint32_t>(w.codes.dim(0)) != experts) ||
        static_cast<uint32_t>(w.exl3_suh.dim(0)) != experts ||
        static_cast<uint32_t>(w.exl3_svh.dim(0)) != experts ||
        static_cast<uint32_t>(w.exl3_marker.dim(0)) != experts ||
        static_cast<uint32_t>(w.exl3_suh.dim(1)) != cols ||
        static_cast<uint32_t>(w.exl3_svh.dim(1)) != rows ||
        static_cast<uint32_t>(w.exl3_marker.dim(1)) != 4u)
        return Status::invalid_argument(
            (std::string(tag) + ": EXL3 expert planes are not [experts][geometry]").c_str(),
            __FILE__, __LINE__);
    return Status::make_ok();
}

std::uint32_t host_expert_count(const MatrixWeight& w) noexcept {
    return w.host_codes != nullptr ? w.experts : 0u;
}

Status check_plane(const MatrixWeight& w, uint32_t experts, uint32_t rows, uint32_t cols,
                   uint32_t k_padded, uint32_t codes_row_stride, uint32_t scales_row_stride,
                   uint64_t codes_batch_stride, uint64_t scales_batch_stride,
                   const char* tag) {
    if (w.encoding != ::shelf::weights::MatrixEncoding::Mxfp4)
        return Status::invalid_argument(
            (std::string(tag) + ": expert plane is not MXFP4").c_str(), __FILE__, __LINE__);
    if (!w.preshuffled)
        return Status::invalid_argument(
            (std::string(tag) + ": expert plane is not native layout").c_str(), __FILE__,
            __LINE__);
    if (w.experts != experts)
        return Status::invalid_argument(
            (std::string(tag) + ": expert count differs from the plan").c_str(), __FILE__,
            __LINE__);
    if (w.rows != rows || w.cols != cols || w.k_padded != k_padded)
        return Status::invalid_argument(
            (std::string(tag) + ": per-expert geometry differs from the plan").c_str(),
            __FILE__, __LINE__);
    if (w.codes_row_stride_bytes != codes_row_stride ||
        w.scale_row_stride_bytes != scales_row_stride)
        return Status::invalid_argument(
            (std::string(tag) + ": row strides differ from the plan").c_str(), __FILE__,
            __LINE__);
    if (w.codes_batch_stride_bytes != codes_batch_stride ||
        w.scales_batch_stride_bytes != scales_batch_stride)
        return Status::invalid_argument(
            (std::string(tag) + ": batch strides differ from the plan").c_str(), __FILE__,
            __LINE__);
    if (w.row_ref.ndim() != 2 || static_cast<uint32_t>(w.row_ref.dim(0)) != experts ||
        static_cast<uint32_t>(w.row_ref.dim(1)) != rows)
        return Status::invalid_argument(
            (std::string(tag) + ": row_ref plane is not [experts][rows]").c_str(), __FILE__,
            __LINE__);
    return Status::make_ok();
}

Result<qqb::QuantizedModelReader> open_reader(const std::string& dir,
    const std::vector<std::string>& names, bool crc) {
    auto source = qqb::synthesize_hf_quantized_source(dir, names, crc, true);
    if (!source.ok()) return source.status();
    return qqb::QuantizedModelReader::open_hf_source(source.release(), crc);
}

Status load_bf16_plane(const qqb::QuantizedModelReader& reader, const std::string& name,
    uint32_t experts, uint32_t rows, uint32_t cols, gpu::GpuArena& arena,
    ::shelf::weights::PinnedHostArena* host, MatrixWeight& out) {
    auto resolved = reader.resolve(name);
    if (!resolved.ok()) return resolved.status();
    const auto& v = resolved.value();
    const std::size_t bytes = static_cast<std::size_t>(experts) * rows * cols * 2u;
    if (v.encoding != qqm::QuantizedEncoding::Bf16 || v.logical_shape.size() != 3 ||
        v.logical_shape[0] != experts || v.logical_shape[1] != rows || v.logical_shape[2] != cols ||
        !v.data.data || v.data.size != bytes)
        return Status::invalid_argument(("invalid BF16 expert plane: " + name).c_str(), __FILE__, __LINE__);
    if (host) {
        void* ptr = nullptr;
        auto st = host->allocate(bytes, &ptr);
        if (!st.ok()) return st;
        std::memcpy(ptr, v.data.data, bytes);
        out.host_resident = true;
        out.host_payload = ptr;
    } else {
        auto alloc = arena.allocate_aligned(bytes, 256u);
        if (!alloc.ok()) return alloc.status();
        auto tensor = gpu::Tensor::create<bf16_t>(alloc.release(), {experts, rows, cols},
            {static_cast<size_t>(rows) * cols, cols, 1u});
        if (!tensor.ok()) return tensor.status();
        out.bf16 = tensor.release();
        const auto err = hipMemcpy(out.bf16.data<void>(), v.data.data, bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) return Status::hip_error("BF16 expert upload", hipGetErrorString(err), __FILE__, __LINE__);
    }
    out.experts = experts;
    out.rows = rows;
    out.cols = out.k_padded = cols;
    return Status::make_ok();
}

Status load_ffn(const qqb::QuantizedModelReader& reader, const MoeExpertGroupPlan& plan,
    bool fused_bf16, gpu::GpuArena& arena, hipStream_t stream,
    const Qwen35MoeLoadOptions& options, ::shelf::weights::PinnedHostArena* host,
    std::uint32_t host_experts, MoeFfnWeights& f) {
    const auto& mlp = plan.mlp_prefix;
    if (fused_bf16) {
        auto st = load_bf16_plane(reader, mlp + "experts.gate_up_proj", plan.experts,
            plan.w13_rows, plan.w13_cols, arena, host, f.expert_w13);
        if (!st.ok()) return st;
        st = load_bf16_plane(reader, mlp + "experts.down_proj", plan.experts,
            plan.w2_rows, plan.w2_cols, arena, host, f.expert_w2);
        if (!st.ok()) return st;
    } else if (host_experts != 0u) {
        MoeExpertHostPlanes host_planes;
        auto group = load_moe_expert_group(reader, plan, arena, stream, *host, host_experts,
                                           host_planes);
        if (!group.ok()) return group.status();
        f.expert_w13 = group.value().w13;
        f.expert_gate = group.value().gate;
        f.expert_up = group.value().up;
        f.expert_w2 = group.value().w2;
        f.expert_w13_host = host_planes.w13;
        f.expert_gate_host = host_planes.gate;
        f.expert_up_host = host_planes.up;
        f.expert_w2_host = host_planes.w2;
    } else {
        auto group = load_moe_expert_group(reader, plan, arena, stream);
        if (!group.ok()) return group.status();
        f.expert_w13 = group.value().w13;
        f.expert_gate = group.value().gate;
        f.expert_up = group.value().up;
        f.expert_w2 = group.value().w2;
    }
    MatrixWeight* aux[] = {&f.router, &f.shared_gate, &f.shared_gate_proj, &f.shared_up_proj, &f.shared_down_proj};
    for (std::size_t i = 0; i < std::size(aux); ++i) {
        auto st = load_aux_matrix(reader, mlp, i, arena, stream, options.weights, *aux[i]);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

std::vector<std::string> fused_names(const std::string& mlp) {
    auto names = moe_aux_tensor_names(mlp);
    names.push_back(mlp + "experts.gate_up_proj");
    names.push_back(mlp + "experts.down_proj");
    return names;
}

}  // namespace

std::vector<std::string> moe_aux_tensor_names(const std::string& mlp) {
    std::vector<std::string> names;
    names.reserve(sizeof(kMoeAuxSuffixes) / sizeof(kMoeAuxSuffixes[0]));
    for (const char* suffix : kMoeAuxSuffixes) names.push_back(mlp + suffix);
    return names;
}

std::vector<std::string> moe_aux_tensor_names(std::size_t layer) {
    return moe_aux_tensor_names(moe_mlp_prefix(layer));
}

std::vector<std::string> moe_layer_logical_names(const MoeExpertGroupPlan& plan) {
    std::vector<std::string> names = moe_aux_tensor_names(plan.mlp_prefix);
    names.reserve(names.size() + plan.sources.size());
    for (const auto& src : plan.sources) names.push_back(src.name);
    return names;
}

uint64_t moe_expert_group_bytes(const MoeExpertGroupPlan& plan) {
    return plan.w13_codes_bytes + plan.w13_scales_bytes +
           static_cast<uint64_t>(plan.w13_row_ref_bytes_per_expert) * plan.experts +
           plan.w2_codes_bytes + plan.w2_scales_bytes +
           static_cast<uint64_t>(plan.w2_row_ref_bytes_per_expert) * plan.experts;
}

Status moe_ffn_weights_match(const MoeFfnWeights& w, const MoeExpertGroupPlan& plan,
                             const MoeFfnConfig& ffn) {
    if (plan.global_experts != ffn.num_experts ||
        plan.w13_gate_rows * plan.tp_size != ffn.moe_intermediate_size ||
        plan.w13_up_rows * plan.tp_size != ffn.moe_intermediate_size)
        return Status::invalid_argument(
            "moe plan: expert group geometry differs from the config", __FILE__, __LINE__);
    if (plan.ep_size == 0u || plan.ep_rank >= plan.ep_size ||
        plan.experts * plan.ep_size != plan.global_experts ||
        plan.expert_begin != plan.ep_rank * plan.experts)
        return Status::invalid_argument(
            "moe plan: the expert range does not split the config's expert count", __FILE__,
            __LINE__);

    Status st = Status::make_ok();
    if (w.expert_w13.encoding == ::shelf::weights::MatrixEncoding::Bf16 &&
        ::shelf::weights::matrix_payload(w.expert_w13)) {
        auto valid = [&](const MatrixWeight& m, uint32_t rows, uint32_t cols) {
            return m.encoding == ::shelf::weights::MatrixEncoding::Bf16 &&
                m.experts == plan.experts && m.rows == rows && m.cols == cols &&
                ::shelf::weights::matrix_payload(m) != nullptr;
        };
        if (!valid(w.expert_w13, plan.w13_rows, plan.w13_cols) ||
            !valid(w.expert_w2, plan.w2_rows, plan.w2_cols))
            return Status::invalid_argument("BF16 expert geometry mismatch", __FILE__, __LINE__);
    } else if (ffn_uses_exl3_experts(w)) {
        const std::uint32_t vram_experts = w.expert_gate.experts;
        if (vram_experts + host_expert_count(w.expert_gate_host) != plan.experts ||
            w.expert_up.experts != vram_experts || w.expert_w2.experts != vram_experts) {
            return Status::invalid_argument(
                "moe exl3: expert residency does not add up to the plan", __FILE__, __LINE__);
        }
        if (w.expert_w13.encoding != ::shelf::weights::MatrixEncoding::Bf16 ||
            w.expert_w13.codes.ndim() != 0u)
            return Status::invalid_argument(
                "moe exl3: a fused gate / up plane must not coexist with separate experts",
                __FILE__, __LINE__);
        st = check_exl3_plane(w.expert_gate, vram_experts, plan.w13_gate_rows,
                              plan.w13_cols, "moe gate");
        if (!st.ok()) return st;
        st = check_exl3_plane(w.expert_up, vram_experts, plan.w13_up_rows, plan.w13_cols,
                              "moe up");
        if (!st.ok()) return st;
        if (w.expert_gate.codes.data<void>() == w.expert_up.codes.data<void>() ||
            w.expert_gate.exl3_suh.data<void>() == w.expert_up.exl3_suh.data<void>() ||
            w.expert_gate.exl3_svh.data<void>() == w.expert_up.exl3_svh.data<void>())
            return Status::invalid_argument(
                "moe exl3: gate and up must own separate expert planes", __FILE__, __LINE__);
        st = check_exl3_plane(w.expert_w2, vram_experts, plan.w2_rows, plan.w2_cols, "moe w2");
        if (!st.ok()) return st;
    } else {
        const std::uint32_t vram_experts = w.expert_w13.experts;
        if (vram_experts + host_expert_count(w.expert_w13_host) != plan.experts) {
            return Status::invalid_argument(
                "moe mxfp4: expert residency does not add up to the plan", __FILE__, __LINE__);
        }
        st = check_plane(w.expert_w13, vram_experts, plan.w13_rows, plan.w13_cols,
                         plan.w13_k_padded, plan.w13_codes_row_stride_bytes,
                         plan.w13_scales_row_stride_bytes, plan.w13_codes_batch_stride_bytes,
                         plan.w13_scales_batch_stride_bytes, "moe w13");
        if (!st.ok()) return st;
        if (w.expert_gate.encoding != ::shelf::weights::MatrixEncoding::Bf16 ||
            w.expert_up.encoding != ::shelf::weights::MatrixEncoding::Bf16)
            return Status::invalid_argument(
                "moe mxfp4: separate gate / up planes must not coexist with a fused plane",
                __FILE__, __LINE__);
        st = check_plane(w.expert_w2, vram_experts, plan.w2_rows, plan.w2_cols, plan.w2_k_padded,
                         plan.w2_codes_row_stride_bytes, plan.w2_scales_row_stride_bytes,
                         plan.w2_codes_batch_stride_bytes, plan.w2_scales_batch_stride_bytes,
                         "moe w2");
        if (!st.ok()) return st;
    }

    const uint32_t hidden = plan.w13_cols;
    // The router selects over every expert of the config on every rank: a rank that owned
    // only its own slice of the logits would select a different set of experts.
    if (w.router.rows != plan.global_experts || w.router.cols != hidden)
        return Status::invalid_argument(
            "moe router: shape is not [global experts, hidden]", __FILE__, __LINE__);
    if (w.shared_gate.rows != 1u || w.shared_gate.cols != hidden)
        return Status::invalid_argument(
            "moe shared_expert_gate: shape is not [1, hidden]", __FILE__, __LINE__);

    // The shared expert has its own width: config shared_expert_intermediate_size, which a
    // checkpoint may set differently from the routed moe_intermediate_size. It divides
    // across ranks the way a dense FFN does.
    const uint32_t shared_inter =
        static_cast<uint32_t>(ffn.shared_expert_intermediate_size);
    if (shared_inter == 0u || (shared_inter % plan.tp_size) != 0u)
        return Status::invalid_argument(
            "moe shared expert: shared_expert_intermediate_size must divide by tp_size",
            __FILE__, __LINE__);
    const uint32_t local_shared_inter = shared_inter / plan.tp_size;
    if (w.shared_gate_proj.rows != local_shared_inter || w.shared_gate_proj.cols != hidden ||
        w.shared_up_proj.rows != local_shared_inter || w.shared_up_proj.cols != hidden ||
        w.shared_down_proj.rows != hidden || w.shared_down_proj.cols != local_shared_inter)
        return Status::invalid_argument(
            "moe shared expert: shapes are not [local shared_inter, hidden] / [hidden, "
            "local shared_inter]",
            __FILE__, __LINE__);
    return Status::make_ok();
}

Status validate_qwen35moe_weights(const Qwen35MoeModelWeights& weights,
                                  const Qwen35MoeTextConfig& config, std::uint32_t ep_size,
                                  std::uint32_t ep_rank, std::uint32_t tp_size,
                                  std::uint32_t tp_rank,
                                  const ::shelf::runtime::PipelineStage& stage) {
    if (ep_size == 0u) {
        ep_size = 1u;
        ep_rank = 0u;
    }
    if (weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument(
            "Qwen35MoeModel: layer count does not match the config",
            __FILE__, __LINE__);
    }
    const std::size_t num_layers = weights.layers.size();
    const std::size_t lo = stage.enabled ? stage.layers.layer_lo : 0u;
    const std::size_t hi = stage.enabled ? stage.layers.layer_hi : num_layers;
    if (lo >= hi || hi > num_layers) {
        return Status::invalid_argument("Qwen35MoeModel: invalid pipeline stage range",
                                        __FILE__, __LINE__);
    }
    Status st = qhy::validate_hybrid_model_level(weights, config, lo, hi);
    if (!st.ok()) return st;

    for (std::size_t l = lo; l < hi; ++l) {
        st = qhy::validate_hybrid_layer_body(weights.layers[l], config, l);
        if (!st.ok()) return st;
        auto plan = build_moe_expert_group_plan(config, l, ep_size, ep_rank, tp_size, tp_rank);
        if (!plan.ok()) return plan.status();
        st = moe_ffn_weights_match(weights.layers[l].ffn, plan.value(), config.ffn);
        if (!st.ok()) return st;
    }

    return Status::make_ok();
}

Status validate_qwen35moe_weights(const Qwen35MoeModelWeights& weights,
                                  const Qwen35MoeTextConfig& config, std::uint32_t tp_size,
                                  std::uint32_t tp_rank,
                                  const ::shelf::runtime::PipelineStage& stage) {
    return validate_qwen35moe_weights(weights, config, 1u, 0u, tp_size, tp_rank, stage);
}

Status validate_qwen35moe_weights(const Qwen35MoeModelWeights& weights,
                                  const Qwen35MoeTextConfig& config, std::uint32_t tp_size,
                                  std::uint32_t tp_rank) {
    return validate_qwen35moe_weights(weights, config, 1u, 0u, tp_size, tp_rank,
                                      ::shelf::runtime::PipelineStage{});
}

Status validate_qwen35moe_weights(const Qwen35MoeModelWeights& weights,
                                  const Qwen35MoeTextConfig& config) {
    return validate_qwen35moe_weights(weights, config, 1u, 0u,
                                      ::shelf::runtime::PipelineStage{});
}

Result<Qwen35MoeModelWeights> load_qwen35moe_weights(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const Qwen35MoeLoadOptions& options) {
    const ::shelf::weights::TensorPartitionPlan* partition = options.weights.partition_plan;
    if (partition != nullptr) {
        Status plan_valid = ::shelf::weights::validate_tensor_partition_plan(*partition);
        if (!plan_valid.ok()) return plan_valid;
        if (partition->tp_size < 2u) {
            return Status::invalid_argument(
                "qwen35moe weight load: a tensor partition plan requires tp_size >= 2",
                __FILE__, __LINE__);
        }
    }
    const uint32_t tp_size = partition != nullptr ? partition->tp_size : 1u;
    const uint32_t tp_rank = partition != nullptr ? partition->tp_rank : 0u;
    if (partition != nullptr && options.stage.enabled) {
        return Status::unsupported(
            "a pipeline stage of an expert-axis rank is not wired: one layer would need a "
            "layer range and an expert range at once",
            __FILE__, __LINE__);
    }
    if (fs::exists(fs::path(model_dir) / qqm::kQuantizedMetadataFile)) {
        return Status::unsupported(
            "qwen35moe reads an HF real-quantized model dir only: rank-3 expert planes are "
            "not part of the Shelf quantized bundle contract",
            __FILE__, __LINE__);
    }

    auto config_result = read_qwen35_moe_text_config(model_dir);
    if (!config_result.ok()) return config_result.status();
    const Qwen35MoeTextConfig& config = config_result.value();
    auto quantized = qqb::has_hf_quantization_config(model_dir);
    if (!quantized.ok()) return quantized.status();
    const bool bf16 = !quantized.value();
    if ((bf16 || options.load_mtp_layers) &&
        (partition || options.ep_size > 1u || options.stage.enabled))
        return Status::unsupported("BF16 MoE experts and MoE MTP require a single device", __FILE__, __LINE__);

    const bool stage_load = options.stage.enabled;
    const std::size_t num_layers = config.num_hidden_layers;
    if (stage_load && (options.stage.layers.layer_lo >= options.stage.layers.layer_hi ||
                       options.stage.layers.layer_hi > num_layers)) {
        return Status::invalid_argument("invalid pipeline stage range", __FILE__, __LINE__);
    }
    const std::size_t layer_lo = stage_load ? options.stage.layers.layer_lo : 0u;
    const std::size_t layer_hi = stage_load ? options.stage.layers.layer_hi : num_layers;
    const bool load_embedding = !stage_load || options.stage.first();
    const bool load_final = !stage_load || options.stage.last(static_cast<uint32_t>(num_layers));

    std::vector<std::string> names;
    if (load_embedding) {
        names.push_back("model.language_model.embed_tokens.weight");
    }
    if (load_final) {
        names.push_back(config.tie_word_embeddings
                            ? "model.language_model.embed_tokens.weight"
                            : "model.language_model.lm_head.weight");
        names.push_back("model.language_model.norm.weight");
    }
    const std::uint32_t ep_size = options.ep_size == 0u ? 1u : options.ep_size;
    const std::uint32_t ep_rank = options.ep_rank;
    if (ep_size == 0u || ep_rank >= ep_size) {
        return Status::invalid_argument("qwen35moe expert load ep_rank is out of range",
                                        __FILE__, __LINE__);
    }
    std::vector<MoeExpertGroupPlan> plans(num_layers);
    for (std::size_t l = layer_lo; l < layer_hi; ++l) {
        const std::vector<std::string> body_names =
            qhy::hf_quantized_layer_body_names(config, l);
        names.insert(names.end(), body_names.begin(), body_names.end());
        auto plan = build_moe_expert_group_plan(config, l, ep_size, ep_rank, tp_size,
                                                tp_rank);
        if (!plan.ok()) return plan.status();
        const auto layer_names = bf16 ? fused_names(plan.value().mlp_prefix)
                                      : moe_layer_logical_names(plan.value());
        names.insert(names.end(), layer_names.begin(), layer_names.end());
        plans[l] = plan.release();
    }

    auto reader_result =
        open_reader(model_dir, names, options.verify_quantized_payload_crc);
    if (!reader_result.ok()) return reader_result.status();
    qqb::QuantizedModelReader reader = reader_result.release();

    Status contract = ::shelf::weights::validate_quantized_model(reader);
    if (!contract.ok()) return contract;

    Qwen35MoeModelWeights out;
    out.layers.resize(num_layers);

    // Routed expert placement. An expert-axis rank or a pipeline stage cannot describe a
    // host split that every layer would share, and BF16 experts have their own automatic
    // placement, so only the quantized single-rank path takes an explicit host count.
    std::uint32_t host_experts_target =
        (bf16 || options.ep_size > 1u || options.stage.enabled) ? 0u : options.moe_host_experts;
    if (host_experts_target != 0u) {
        const auto local_experts = static_cast<std::uint32_t>(config.ffn.num_experts);
        if (host_experts_target >= local_experts) {
            return Status::invalid_argument(
                "qwen35moe moe_host_experts must leave at least one VRAM expert", __FILE__,
                __LINE__);
        }
    }

    ::shelf::weights::ModelLoadOptions hybrid_options = options;
    hybrid_options.embedding_host_pinned = true;
    hybrid_options.load_embedding = load_embedding;
    hybrid_options.load_lm_head = load_final;
    hybrid_options.load_final_norm = load_final;

    Status model_level = qhy::load_hybrid_model_level_quantized(reader, config, arena, stream,
                                                                hybrid_options, out);
    if (!model_level.ok()) return model_level;

    for (std::size_t l = layer_lo; l < layer_hi; ++l) {
        Status st = qhy::load_hybrid_layer_body_quantized(arena, stream, reader, config, l,
                                                          options, out.layers[l]);
        if (!st.ok()) return st;

        const MoeExpertGroupPlan& plan = plans[l];
        Qwen35MoeLayerWeights& layer = out.layers[l];

        const uint64_t expert_bytes = static_cast<uint64_t>(plan.experts) *
            (static_cast<uint64_t>(plan.w13_rows) * plan.w13_cols +
             static_cast<uint64_t>(plan.w2_rows) * plan.w2_cols) * sizeof(bf16_t);
        const bool keep_on_device = bf16 && expert_bytes <= arena.capacity() / 2u / (l + 1u);
        std::uint32_t layer_host_experts = 0u;
        ::shelf::weights::PinnedHostArena* layer_host_arena = nullptr;
        if (bf16 && !keep_on_device) {
            layer_host_arena = &out.host_experts;
        } else if (!bf16) {
            layer_host_experts = host_experts_target;
            if (layer_host_experts != 0u) layer_host_arena = &out.host_experts;
        }
        st = load_ffn(reader, plan, bf16, arena, stream, options, layer_host_arena,
                      layer_host_experts, layer.ffn);
        if (!st.ok()) return st;
        if (layer_host_experts != 0u) {
            if (out.host_experts_per_layer == 0u) {
                out.host_experts_per_layer = layer_host_experts;
                out.vram_experts_per_layer = plan.experts - layer_host_experts;
            } else if (out.host_experts_per_layer != layer_host_experts ||
                       out.vram_experts_per_layer != plan.experts - layer_host_experts) {
                return Status::invalid_argument(
                    "qwen35moe expert residency differs between layers", __FILE__, __LINE__);
            }
        }

        st = moe_ffn_weights_match(layer.ffn, plan, config.ffn);
        if (!st.ok()) return st;
    }

    if (out.host_experts_per_layer != 0u) {
        const std::uint32_t local_experts =
            static_cast<std::uint32_t>(out.vram_experts_per_layer + out.host_experts_per_layer);
        std::vector<std::int32_t> map(static_cast<std::size_t>(num_layers) * local_experts);
        for (std::size_t layer = 0; layer < num_layers; ++layer) {
            for (std::uint32_t expert = 0; expert < local_experts; ++expert) {
                map[layer * local_experts + expert] =
                    expert < out.vram_experts_per_layer
                        ? static_cast<std::int32_t>(expert)
                        : -1 - static_cast<std::int32_t>(expert - out.vram_experts_per_layer);
            }
        }
        out.expert_slot_map = alloc_i32(
            map.size(), {num_layers, static_cast<std::size_t>(local_experts)},
            {static_cast<std::size_t>(local_experts), 1u}, arena);
        if (out.expert_slot_map.ndim() == 0) {
            return Status::insufficient_memory("qwen35moe expert slot map allocation failed",
                                               __FILE__, __LINE__);
        }
        Status upload = copy_to_device_sync(
            out.expert_slot_map.data<std::int32_t>(), map.data(),
            map.size() * sizeof(std::int32_t), stream, "qwen35moe expert slot map upload");
        if (!upload.ok()) return upload;
        out.expert_route_freq = alloc_i32(
            map.size(), {num_layers, static_cast<std::size_t>(local_experts)},
            {static_cast<std::size_t>(local_experts), 1u}, arena);
        if (out.expert_route_freq.ndim() == 0) {
            return Status::insufficient_memory(
                "qwen35moe expert route frequency allocation failed", __FILE__, __LINE__);
        }
        const hipError_t zero_error = hipMemset(
            out.expert_route_freq.data<std::int32_t>(), 0, map.size() * sizeof(std::int32_t));
        if (zero_error != hipSuccess) {
            return Status::hip_error("qwen35moe expert route frequency zero",
                                     hipGetErrorString(zero_error), __FILE__, __LINE__);
        }
    }

    if (options.load_mtp_layers) {
        auto plan = build_moe_expert_group_plan(config, 0);
        if (!plan.ok()) return plan.status();
        plan.value().mlp_prefix = moe_mtp_mlp_prefix();
        auto names = fused_names(plan.value().mlp_prefix);
        auto body = qhy::hf_layer_body_names(moe_mtp_layer_prefix(), false);
        names.insert(names.end(), body.begin(), body.end());
        constexpr const char* norm_names[] = {"mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight",
                                               "mtp.pre_fc_norm_hidden.weight"};
        names.push_back("mtp.fc.weight");
        names.insert(names.end(), std::begin(norm_names), std::end(norm_names));
        const auto& dir = options.mtp_dir.empty() ? model_dir : options.mtp_dir;
        if (!options.mtp_dir.empty()) {
            auto identity = qhy::check_config_identity(dir);
            if (!identity.ok()) return identity;
            auto mtp_cfg_res = read_qwen35_moe_text_config(dir);
            if (!mtp_cfg_res.ok()) return mtp_cfg_res.status();
            const auto& mc = mtp_cfg_res.value();
            if (mc.hidden_size != config.hidden_size ||
                mc.num_attention_heads != config.num_attention_heads ||
                mc.num_key_value_heads != config.num_key_value_heads ||
                mc.attention_head_dim != config.attention_head_dim ||
                mc.ffn.num_experts != config.ffn.num_experts ||
                mc.ffn.num_experts_per_tok != config.ffn.num_experts_per_tok ||
                mc.ffn.moe_intermediate_size != config.ffn.moe_intermediate_size ||
                mc.ffn.shared_expert_intermediate_size != config.ffn.shared_expert_intermediate_size) {
                return Status::invalid_argument("external MTP checkpoint geometry differs from target",
                                                __FILE__, __LINE__);
            }
        }
        auto source = open_reader(dir, names, options.verify_quantized_payload_crc);
        if (!source.ok()) return source.status();
        auto& m = out.mtp.emplace();
        auto fc = ::shelf::weights::load_quantized_matrix(source.value(), "mtp.fc.weight", arena, stream, options.weights);
        if (!fc.ok()) return fc.status();
        m.fc = fc.release();
        if (m.fc.rows != config.hidden_size || m.fc.cols != 2u * config.hidden_size) {
            return Status::invalid_argument("MTP fc projection shape mismatch", __FILE__, __LINE__);
        }
        gpu::Tensor* norms[] = {&m.final_norm, &m.embed_norm, &m.hidden_norm};
        for (std::size_t i = 0; i < std::size(norms); ++i) {
            auto n = ::shelf::weights::load_quantized_small(source.value(), norm_names[i], arena, stream);
            if (!n.ok()) return n.status();
            *norms[i] = n.release();
        }
        auto st = qhy::load_hybrid_layer_body_quantized_at(arena, stream, source.value(),
            moe_mtp_layer_prefix(), false, options, m.layer);
        if (!st.ok()) return st;
        st = load_ffn(source.value(), plan.value(), true, arena, stream, options, nullptr, 0u,
                      m.layer.ffn);
        if (!st.ok()) return st;
        st = moe_ffn_weights_match(m.layer.ffn, plan.value(), config.ffn);
        if (!st.ok()) return st;
        auto err = hipStreamSynchronize(stream);
        if (err != hipSuccess) return Status::hip_error("MTP weight upload", hipGetErrorString(err), __FILE__, __LINE__);
    }
    hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("hipStreamSynchronize after qwen35moe weight load",
                                 hipGetErrorString(sync_err), __FILE__, __LINE__);
    }
    return out;
}

}  // namespace ::shelf::qwen35::moe
