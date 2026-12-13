#include <shelf/models/qwen4/weights/tensor_alloc.h>
#include <shelf/models/qwen4/weights/rank_reader.h>
#include <shelf/models/qwen4/weights/rank_load.h>
#include <shelf/models/qwen4/moe/expert_load.h>
#include <shelf/models/qwen4/weights/tp_plan.h>
#include <shelf/models/qwen4/weights/weight_validation.h>
#include <shelf/models/qwen4/weights/weight_load_helpers.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <cpuid.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/clef/clef_head_config.h>
#include <shelf/core/runtime_tuning.h>

#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/tensor_partition.h>
#include <shelf/weights/weight_loader.h>
#include <shelf/weights/weight_store.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4 {
namespace exp {
namespace {

namespace qhy = shelf::qwen_hybrid;
namespace qqb = shelf::quantization::bundle;

using ::shelf::qwen4::attention_names;
using ::shelf::qwen4::hyper_names;
using ::shelf::qwen4::layer_prefix;
using ::shelf::qwen4::moe_names;
using ::shelf::qwen4::mtp_names;
using ::shelf::qwen4::ple_names;
using ::shelf::qwen4::load_qwen4_attention;
using ::shelf::qwen4::load_qwen4_hyper;
using ::shelf::qwen4::load_qwen4_embedding;
using ::shelf::qwen4::load_qwen4_layer_body;
using ::shelf::qwen4::load_qwen4_lm_head;
using ::shelf::qwen4::load_qwen4_mixer;
using ::shelf::qwen4::qwen4_layer_range;
using ::shelf::qwen4::Qwen4LayerRange;
using ::shelf::qwen4::open_qwen4_rank_reader;
using ::shelf::qwen4::qwen4_alloc_f32;
using ::shelf::qwen4::qwen4_alloc_i32;
using ::shelf::qwen4::qwen4_alloc_u8;
using ::shelf::qwen4::qwen4_alloc_u16;
using ::shelf::qwen4::qwen4_copy_async;
using ::shelf::qwen4::qwen4_copy_from_staging;
using ::shelf::qwen4::Qwen4RankReader;
using ::shelf::qwen4::Qwen4RankReaderRequest;
using ::shelf::qwen4::load_qwen4_rank_body;
using ::shelf::qwen4::load_qwen4_mtp;
using ::shelf::qwen4::Qwen4RankLoadOptions;
using ::shelf::qwen4::build_qwen4_tp_plan;
using ::shelf::qwen4::Qwen4TpPlanRequest;
using ::shelf::qwen4::load_qwen4_matrix;
using ::shelf::qwen4::load_qwen4_ple;
using ::shelf::qwen4::load_qwen4_small;
using ::shelf::qwen4::expect_qwen4_conv;
using ::shelf::qwen4::expect_qwen4_hyper;
using ::shelf::qwen4::expect_qwen4_tensor_1d;
namespace qqm = shelf::quantization::manifest;
namespace qfs = std::filesystem;
using shelf::gpu::GpuArena;
using shelf::gpu::Tensor;
using shelf::weights::MatrixWeight;
using shelf::weights::TensorPartitionPlan;
using shelf::weights::WeightLoadOptions;

struct QuantizedLmHeadSummary {
    shelf::quantization::WeightFormat format = shelf::quantization::WeightFormat::Bf16;
    std::uint64_t rows = 0;
    std::uint64_t cols = 0;
    std::uint64_t k_padded = 0;
};

bool read_quantized_lm_head_summary(const std::string& model_dir,
                                    QuantizedLmHeadSummary& out) {
    auto store = shelf::weights::WeightStore::open(model_dir, false);
    if (!store.ok()) return false;
    auto probe = store.value().probe("model.language_model.lm_head.weight");
    if (!probe.ok()) probe = store.value().probe("lm_head.weight");
    if (!probe.ok() || probe.value().shape.size() != 2u ||
        probe.value().shape[0] == 0u || probe.value().shape[1] == 0u) {
        return false;
    }
    out.format = probe.value().format;
    out.rows = probe.value().shape[0];
    out.cols = probe.value().shape[1];
    out.k_padded = probe.value().k_padded;
    return true;
}

bool quantized_lm_head_shardable(const QuantizedLmHeadSummary& head,
                                 std::uint32_t tp_size) {
    if (tp_size < 2u || head.rows % tp_size != 0u) return false;
    using shelf::quantization::WeightFormat;
    if (head.format == WeightFormat::Bf16) return true;
    if (head.format == WeightFormat::Int8W32) {
        return (head.cols % 128u) == 0u && head.k_padded == head.cols;
    }
    if (head.format != WeightFormat::Exl3Mul24) return false;
    const std::uint64_t local_vocab = head.rows / tp_size;
    return (local_vocab % 128u) == 0u && (head.cols % 128u) == 0u &&
           head.k_padded == head.cols;
}

Result<TensorPartitionPlan> build_tp_plan(const Qwen4TextConfig& config,
                                          std::uint32_t tp_size,
                                          std::uint32_t tp_rank,
                                          std::uint32_t backbone_tp_size,
                                          std::uint32_t backbone_tp_rank,
                                          std::uint32_t lm_head_tp_size,
                                          std::uint32_t lm_head_tp_rank,
                                          bool shard_lm_head,
                                          std::uint32_t ep_size,
                                          bool shard_mtp) {
    if (ep_size == 0u) ep_size = 1u;
    if (config.ffn.num_experts == 0u || (config.ffn.num_experts % ep_size) != 0u) {
        return Status::unsupported("Qwen4Exp num_experts must divide by ep_size",
                                   __FILE__, __LINE__);
    }
    Qwen4TpPlanRequest request;
    request.tp_size = tp_size;
    request.tp_rank = tp_rank;
    request.backbone_tp_size = backbone_tp_size;
    request.backbone_tp_rank = backbone_tp_rank;
    request.lm_head_tp_size = lm_head_tp_size;
    request.lm_head_tp_rank = lm_head_tp_rank;
    request.shard_lm_head = shard_lm_head;
    request.shard_mtp = shard_mtp;
    request.shard_shared_expert =
        qwen4_should_shard_shared_expert(tp_size, ep_size, backbone_tp_size);
    return build_qwen4_tp_plan(config, request);
}

Result<MatrixWeight> load_expert_matrix(const qqb::QuantizedModelReader& reader,
                                        const std::string& prefix,
                                        const char* projection,
                                        std::uint32_t local_experts,
                                        std::uint32_t expert_begin,
                                        std::uint32_t k,
                                        std::uint32_t n,
                                        std::uint32_t host_experts,
                                        shelf::weights::PinnedHostArena& host_arena,
                                        GpuArena& arena,
                                        hipStream_t stream,
                                        MatrixWeight& host_plane,
                                        std::uint32_t tp_size,
                                        std::uint32_t tp_rank) {
    if (tp_size == 0u || tp_rank >= tp_size) {
        return Status::invalid_argument("Qwen4Exp expert TP size / rank is invalid",
                                        __FILE__, __LINE__);
    }
    if (host_experts >= local_experts) {
        return Status::invalid_argument(
            "Qwen4Exp expert split leaves no VRAM expert", __FILE__, __LINE__);
    }
    const bool split_k = std::strcmp(projection, "down_proj") == 0;
    const std::uint32_t split = split_k ? k : n;
    const bool use_mod4 = shelf::quantization::exl3::exl3_mod4_needed(split, tp_size);
    if (tp_size > 1u && !use_mod4 && (split == 0u || (split % tp_size) != 0u)) {
        return Status::unsupported(
            "Qwen4Exp expert TP requires split dimension divisible by tp_size",
            __FILE__, __LINE__);
    }
    const std::uint32_t even_split = tp_size > 1u ? (split / tp_size) : split;

    host_plane = MatrixWeight{};
    host_plane.experts = 0u;
    host_plane.rows = (tp_size > 1u && !split_k) ? even_split : n;
    host_plane.cols = (tp_size > 1u && split_k) ? even_split : k;
    host_plane.k_padded = host_plane.cols;

    const char* cpu_mode = std::getenv("SHELF_MOE_CPU");
    const bool cpu_enabled = shelf::core::process_runtime_tuning().moe_cpu ||
        (cpu_mode != nullptr && std::strcmp(cpu_mode, "1") == 0);
    const bool hybrid = host_experts != 0u && cpu_enabled;

    shelf::weights::ExpertGroupLoadRequest req;
    req.per_expert_names.reserve(local_experts);
    for (std::uint32_t local = 0; local < local_experts; ++local) {
        req.per_expert_names.push_back(
            prefix + "mlp.experts." + std::to_string(expert_begin + local) + "." +
            projection + ".weight");
    }
    req.expert_count = local_experts;
    req.vram_expert_count = local_experts - host_experts;
    if (tp_size > 1u) {
        req.tp_shard.axis = split_k ? shelf::weights::PartitionAxis::RowParallel
                                    : shelf::weights::PartitionAxis::ColParallel;
        req.tp_shard.rank = tp_rank;
        req.tp_shard.world_size = tp_size;
        req.tp_shard.exl3_mod4 = use_mod4;
    }
    if (hybrid) {
        req.vram_policy.repack_cpu_moe_nmajor = true;
        req.host_policy.primary = shelf::weights::ResidencyKind::CpuHostOnly;
        req.host_policy.repack_cpu_moe_nmajor = true;
    } else if (host_experts > 0u) {
        req.host_policy.primary = shelf::weights::ResidencyKind::PinnedHostUnified;
    }

    auto loaded = shelf::weights::WeightStore::load_expert_group_from_reader(
        reader, req, arena, &host_arena, stream);
    if (!loaded.ok()) return loaded.status();
    MatrixWeight w = std::move(loaded.value().vram_plane);
    const auto fmt = w.format();
    if (fmt != shelf::quantization::WeightFormat::Exl3Mul24 &&
        fmt != shelf::quantization::WeightFormat::Mxfp4G32) {
        return Status::unsupported(
            "Qwen4Exp routed expert must be EXL3 or MXFP4", __FILE__, __LINE__);
    }
    const bool used_mod = use_mod4 && w.encoding == shelf::weights::MatrixEncoding::Exl3;
    using namespace shelf::quantization::exl3;
    const std::uint32_t expected_layout = used_mod
        ? exl3_mod4_pack_for_width(split_k ? kExl3Mod4AxisRowK : kExl3Mod4AxisColN,
                                   tp_rank, split, tp_size)
        : 0u;
    if (w.exl3_mod4_packed != expected_layout) {
        return Status::invalid_argument("Qwen4Exp expert TP layout differs from requested shard",
                                        __FILE__, __LINE__);
    }
    const std::uint32_t local_split = used_mod
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(split, tp_size)
        : even_split;
    const std::uint32_t local_n = (tp_size > 1u && !split_k) ? local_split : n;
    const std::uint32_t local_k = (tp_size > 1u && split_k) ? local_split : k;
    if (w.rows != local_n || w.cols != local_k) {
        return Status::invalid_argument(
            "Qwen4Exp expert logical shape differs from config", __FILE__, __LINE__);
    }
    host_plane.rows = local_n;
    host_plane.cols = local_k;
    host_plane.k_padded = local_k;
    if (host_experts > 0u) {
        if (loaded.value().cpu_plane.has_value()) {
            host_plane = std::move(*loaded.value().cpu_plane);
        } else if (loaded.value().host_plane.has_value()) {
            host_plane = std::move(*loaded.value().host_plane);
        }
    }
    return w;
}

Status load_shared_moe(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                       GpuArena& arena, hipStream_t stream, const WeightLoadOptions& options,
                       Qwen4ExpMoeWeights& out, bool load_shared_weights = true) {
    return ::shelf::qwen4::moe::load_shared_expert(reader, prefix, arena, stream, options,
                                                   out, "Qwen4Exp", load_shared_weights);
}

Status load_routed_moe(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                const Qwen4TextConfig& config, std::uint32_t tp_size,
                std::uint32_t tp_rank, std::uint32_t host_experts,
                shelf::weights::PinnedHostArena& host_arena, GpuArena& arena,
                hipStream_t stream,
                Qwen4ExpMoeWeights& out, std::uint32_t ep_size,
                std::uint32_t ep_rank) {
    const auto load_plane = [&](const char* projection, std::uint32_t local_experts,
                                std::uint32_t expert_begin, std::uint32_t k,
                                std::uint32_t n, shelf::weights::MatrixWeight& host_plane,
                                std::uint32_t plane_tp_size, std::uint32_t plane_tp_rank) {
        return load_expert_matrix(reader, prefix, projection, local_experts, expert_begin, k,
                                  n, host_experts, host_arena, arena, stream, host_plane,
                                  plane_tp_size, plane_tp_rank);
    };
    return ::shelf::qwen4::moe::load_routed_experts(config, tp_size, tp_rank, ep_size,
                                                    ep_rank, out, load_plane);
}

Status load_moe(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                const Qwen4TextConfig& config, std::uint32_t tp_size,
                std::uint32_t tp_rank, std::uint32_t host_experts,
                shelf::weights::PinnedHostArena& host_arena, GpuArena& arena,
                hipStream_t stream, const WeightLoadOptions& options,
                Qwen4ExpMoeWeights& out, std::uint32_t ep_size = 0u,
                std::uint32_t ep_rank = 0u, bool load_shared_weights = true) {
    Status st = load_shared_moe(reader, prefix, arena, stream, options, out,
                                load_shared_weights);
    if (!st.ok()) return st;
    return load_routed_moe(reader, prefix, config, tp_size, tp_rank, host_experts,
                           host_arena, arena, stream, out, ep_size, ep_rank);
}

}  // namespace

static bool cpu_has_f16c() {
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
}

std::vector<std::string> qwen4exp_rank_logical_names(
    const Qwen4TextConfig& config, std::uint32_t, std::uint32_t,
    bool load_mtp, bool mtp_only, const ::shelf::runtime::PipelineStage& stage,
    std::uint32_t ep_size, std::uint32_t ep_rank, bool mtp_split) {
    return ::shelf::qwen4::rank_logical_names_for(
        config, load_mtp, mtp_only, stage, ep_size, ep_rank, mtp_split);
}

Result<Qwen4ExpRankWeights> load_qwen4exp_rank(const std::string& model_dir,
                                               GpuArena& arena,
                                               hipStream_t stream,
                                               const Qwen4ExpLoadOptions& options) {
    if (options.tp_size != 1u && options.tp_size != 2u && options.tp_size != 4u) {
        return Status::unsupported("Qwen4Exp load supports tp_size 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (options.tp_rank >= options.tp_size) {
        return Status::invalid_argument("Qwen4Exp tp_rank out of range", __FILE__, __LINE__);
    }
    auto config_result = moe::read_qwen4_moe_text_config(model_dir);
    if (!config_result.ok()) return config_result.status();
    const Qwen4TextConfig& config = config_result.value();
    const std::uint32_t ep_size =
        options.ep_size == 0u ? 1u : options.ep_size;
    const std::uint32_t ep_rank = options.ep_rank;
    const char* cpu_mode = std::getenv("SHELF_MOE_CPU");
    const bool hybrid = shelf::core::process_runtime_tuning().moe_cpu ||
        (cpu_mode != nullptr && std::strcmp(cpu_mode, "1") == 0);
    if (hybrid && (options.tp_size != 1 || ep_size != 1 || options.stage.enabled))
        return Status::unsupported("CPU MoE requires single-device execution", __FILE__, __LINE__);
    if (hybrid && (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")
                   || !cpu_has_f16c()))
        return Status::unsupported("CPU MoE requires AVX2, FMA and F16C", __FILE__, __LINE__);
    unsigned host_experts = options.moe_host_experts;
    if (options.stage.enabled && options.tp_size > 1u) {
        return Status::unsupported(
            "a pipeline stage of a Qwen4Exp expert-axis rank is not wired", __FILE__, __LINE__);
    }
    if (options.stage.enabled && options.load_mtp) {
        return Status::unsupported(
            "a pipeline stage does not accept an MTP block", __FILE__, __LINE__);
    }
    if (options.stage.enabled &&
        (options.stage.layers.layer_lo >= options.stage.layers.layer_hi ||
         options.stage.layers.layer_hi > config.num_hidden_layers)) {
        return Status::invalid_argument("invalid pipeline stage range", __FILE__, __LINE__);
    }

    const std::uint32_t backbone_tp_size = options.backbone_tp_size != 0u
        ? options.backbone_tp_size
        : options.tp_size;
    const std::uint32_t backbone_tp_rank = options.backbone_tp_size != 0u
        ? options.backbone_tp_rank
        : options.tp_rank;
    const std::uint32_t lm_head_tp_size = options.lm_head_tp_size != 0u
        ? options.lm_head_tp_size
        : backbone_tp_size;
    const std::uint32_t lm_head_tp_rank = options.lm_head_tp_size != 0u
        ? options.lm_head_tp_rank
        : backbone_tp_rank;
    QuantizedLmHeadSummary lm_head_summary;
    const bool shard_lm_head =
        !config.tie_word_embeddings && read_quantized_lm_head_summary(model_dir, lm_head_summary) &&
        quantized_lm_head_shardable(lm_head_summary, lm_head_tp_size);
    auto plan_result = build_tp_plan(config, options.tp_size, options.tp_rank,
                                     backbone_tp_size, backbone_tp_rank,
                                     lm_head_tp_size, lm_head_tp_rank, shard_lm_head,
                                     ep_size, options.mtp_split);
    if (!plan_result.ok()) return plan_result.status();
    const TensorPartitionPlan& plan = plan_result.value();

    Qwen4RankReaderRequest reader_request;
    reader_request.load_mtp = options.load_mtp;
    reader_request.mtp_only = options.mtp_only;
    reader_request.mtp_split = options.mtp_split;
    reader_request.verify_quantized_payload_crc = options.verify_quantized_payload_crc;
    reader_request.ep_size = ep_size;
    reader_request.ep_rank = ep_rank;
    reader_request.stage = options.stage;
    auto opened =
        open_qwen4_rank_reader(model_dir, config, plan, reader_request);
    if (!opened.ok()) return opened.status();
    const qqb::QuantizedModelReader& reader = opened.value().reader;
    const WeightLoadOptions& weight_options = opened.value().weight_options;

    Qwen4ExpRankWeights out;
    out.layers.resize(config.num_hidden_layers);
    out.ffn.resize(config.num_hidden_layers);
    out.mtp_split = options.mtp_split;

    const bool ep_active = options.ep_enabled || ep_size > 1u;
    const bool shard_shared =
        qwen4_should_shard_shared_expert(options.tp_size, ep_size, backbone_tp_size) &&
        qwen4_shared_expert_shardable(config.ffn.shared_expert_intermediate_size,
                                      backbone_tp_size);
    const auto emit_ffn = [&](const qqb::QuantizedModelReader& layer_reader,
                              const std::string& prefix, std::size_t layer_idx,
                              const WeightLoadOptions& layer_options,
                              Qwen4ExpMoeWeights& ffn) {
        const bool unsplit_mtp = !options.mtp_split && prefix == "mtp.layers.0.";
        const std::uint32_t eff_tp = unsplit_mtp ? 1u : options.tp_size;
        const std::uint32_t eff_tp_rank = unsplit_mtp ? 0u : options.tp_rank;
        const std::uint32_t eff_ep = unsplit_mtp ? 1u : ep_size;
        const std::uint32_t eff_ep_rank = unsplit_mtp ? 0u : ep_rank;
        const bool eff_ep_active = !unsplit_mtp && ep_active;
        const std::uint32_t eff_bb_rank = unsplit_mtp ? 0u : backbone_tp_rank;
        const bool eff_shared_sharded = !unsplit_mtp && shard_shared;
        const bool load_shared = qwen4_layer_owns_shared_expert(
            layer_idx, eff_shared_sharded, eff_bb_rank, eff_ep_active, eff_ep,
            eff_ep_rank, eff_tp);
        return hybrid
            ? load_shared_moe(layer_reader, prefix, arena, stream, layer_options, ffn, load_shared)
            : load_moe(layer_reader, prefix, config, eff_tp, eff_tp_rank,
                       options.moe_host_experts, out.expert_host, arena, stream,
                       layer_options, ffn, eff_ep, eff_ep_rank, load_shared);
    };

    Qwen4RankLoadOptions rank_options;
    rank_options.load_mtp = options.load_mtp;
    rank_options.mtp_only = options.mtp_only;
    rank_options.mtp_split = options.mtp_split;
    rank_options.quantize_lm_head_int8_w32 =
        options.quantize_lm_head_int8_w32 &&
        !(options.tp_size == 1u && ::shelf::qwen4::clef::has_clef_head_files(model_dir));
    rank_options.tp_rank = options.tp_rank;
    rank_options.ep_size = ep_size;
    rank_options.ep_rank = ep_rank;
    rank_options.stage = options.stage;
    rank_options.tag = "Qwen4Exp";
    Status st = load_qwen4_rank_body(reader, config, rank_options, weight_options, arena,
                                     stream, out, emit_ffn);
    if (!st.ok()) return st;

    if (hybrid && !options.mtp_only) {
        std::uint64_t slot_bytes = 0;
        for (std::size_t l = 0; l < config.num_hidden_layers; ++l) {
            for (auto proj : {"gate_proj", "up_proj", "down_proj"}) {
                auto sample = reader.resolve(layer_prefix(l) + "mlp.experts.0." + proj + ".weight");
                if (!sample.ok()) return sample.status();
                const auto& v = sample.value();
                if (v.encoding != qqm::QuantizedEncoding::Exl3 || v.exl3_half ||
                    (v.exl3_ka != 3 && v.exl3_ka != 4))
                    return Status::unsupported("CPU MoE requires 3 or 4 bit EXL3 routed experts", __FILE__, __LINE__);
                slot_bytes += v.codes.size + v.suh.size + v.svh.size + 4;
            }
        }
        const unsigned total = config.ffn.num_experts;
        if (host_experts == 0) {
            const char* reserve_env = std::getenv("SHELF_MOE_CPU_RESERVE_MIB");
            char* end = nullptr;
            const auto mib = reserve_env ? std::strtoul(reserve_env, &end, 10) : 4096ul;
            if (reserve_env && (!*reserve_env || *end))
                return Status::invalid_argument("SHELF_MOE_CPU_RESERVE_MIB requires an integer", __FILE__, __LINE__);
            const auto free = arena.capacity() - arena.used();
            if (mib > (free >> 20) || !slot_bytes)
                return Status::insufficient_memory("CPU MoE runtime reserve exceeds VRAM", __FILE__, __LINE__);
            const auto hot = std::min<std::uint64_t>(total, (free - (mib << 20)) / slot_bytes);
            if (hot < 2) return Status::insufficient_memory("CPU MoE hot expert budget", __FILE__, __LINE__);
            host_experts = total - hot;
            if (host_experts == 1) host_experts = 2;
        }
        if (host_experts && (host_experts < 2 || host_experts > total - 2))
            return Status::invalid_argument("CPU MoE requires two slots per active tier", __FILE__, __LINE__);
        std::fprintf(stderr, "CPU_MOE hot=%u cold=%u slot_bytes=%llu\n",
                     total - host_experts, host_experts, static_cast<unsigned long long>(slot_bytes));
        for (std::size_t l = 0; l < config.num_hidden_layers; ++l) {
            st = load_routed_moe(reader, layer_prefix(l), config, 1, 0, host_experts,
                                 out.expert_host, arena, stream, out.ffn[l], 1, 0);
            if (!st.ok()) return st;
            const auto e = hipStreamSynchronize(stream);
            if (e != hipSuccess) return Status::hip_error("CPU MoE expert load", hipGetErrorString(e), __FILE__, __LINE__);
        }
    }
    if (options.mtp_only) {
        return out;
    }

    const std::uint32_t global_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts);
    const std::uint32_t local_experts = global_experts / ep_size;
    if (options.moe_host_experts >= local_experts && options.moe_host_experts != 0u) {
        return Status::invalid_argument(
            "Qwen4Exp moe_host_experts must leave at least one VRAM expert", __FILE__,
            __LINE__);
    }
    out.host_experts = host_experts;
    out.vram_experts = local_experts - out.host_experts;
    if (out.host_experts != 0u) {
        std::vector<std::int32_t> map(
            static_cast<std::size_t>(config.num_hidden_layers) * local_experts);
        for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
            for (std::uint32_t expert = 0; expert < local_experts; ++expert) {
                map[layer * local_experts + expert] =
                    expert < out.vram_experts
                        ? static_cast<std::int32_t>(expert)
                        : -1 - static_cast<std::int32_t>(expert - out.vram_experts);
            }
        }
        out.expert_slot_map = qwen4_alloc_i32(
            map.size(),
            {config.num_hidden_layers, static_cast<std::size_t>(local_experts)},
            {static_cast<std::size_t>(local_experts), 1u}, arena);
        if (out.expert_slot_map.ndim() == 0) {
            return Status::insufficient_memory(
                "Qwen4Exp expert slot map allocation failed", __FILE__, __LINE__);
        }
        Status upload = qwen4_copy_from_staging(
            out.expert_slot_map.data<std::int32_t>(), map.data(),
            map.size() * sizeof(std::int32_t), stream,
            "Qwen4Exp expert slot map upload");
        if (!upload.ok()) return upload;
        out.expert_route_freq = qwen4_alloc_i32(
            map.size(),
            {config.num_hidden_layers, static_cast<std::size_t>(local_experts)},
            {static_cast<std::size_t>(local_experts), 1u}, arena);
        if (out.expert_route_freq.ndim() == 0) {
            return Status::insufficient_memory(
                "Qwen4Exp expert route frequency allocation failed", __FILE__, __LINE__);
        }
        const hipError_t zero_error = hipMemset(
            out.expert_route_freq.data<std::int32_t>(), 0,
            map.size() * sizeof(std::int32_t));
        if (zero_error != hipSuccess) {
            return Status::hip_error("Qwen4Exp expert route frequency zero",
                                     hipGetErrorString(zero_error), __FILE__, __LINE__);
        }
    }

    Status valid = options.stage.enabled
        ? validate_qwen4exp_stage(out, config, options.stage)
        : validate_qwen4exp_rank(out, config, backbone_tp_size, backbone_tp_rank,
                                 ep_size, ep_rank, options.tp_size,
                                 lm_head_tp_size, lm_head_tp_rank);
    if (!valid.ok()) return valid;
    return out;
}

namespace {

Status expect_matrix(const MatrixWeight& weight, std::uint32_t rows, std::uint32_t cols,
                     const char* what) {
    if (weight.rows != rows || weight.cols != cols) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp weight geometry mismatch: ") + what).c_str(), __FILE__,
            __LINE__);
    }
    if (weight.encoding == shelf::weights::MatrixEncoding::Fp8PerChannel) {
        if (weight.k_padded != cols || weight.codes.ndim() == 0 ||
            weight.scales.ndim() == 0 || weight.scales.dim(0) != rows) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp per-channel FP8 weight is invalid: ") + what).c_str(),
                __FILE__, __LINE__);
        }
    } else if (weight.encoding == shelf::weights::MatrixEncoding::Mxfp4) {
        if (weight.k_padded != cols || weight.codes.ndim() == 0 ||
            weight.scales.ndim() == 0 || weight.row_ref.ndim() == 0) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp MXFP4 weight is invalid: ") + what).c_str(),
                __FILE__, __LINE__);
        }
    } else if (weight.encoding == shelf::weights::MatrixEncoding::Exl3) {
        if ((!weight.exl3_rate_blocks.ndim() && weight.exl3_ka < 1u) || weight.exl3_ka > 8u ||
            (weight.exl3_half && (weight.exl3_ka < 2u || weight.exl3_ka > 4u))) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp EXL3 rate is invalid: ") + what).c_str(), __FILE__,
                __LINE__);
        }
        if (weight.k_padded < cols || (weight.k_padded % 128u) != 0u) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp EXL3 k_padded is invalid: ") + what).c_str(),
                __FILE__, __LINE__);
        }
    } else if (weight.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        const bool has_vram =
            weight.codes.ndim() != 0 && weight.scales.ndim() != 0 && weight.scales.dim(0) == rows;
        const bool has_host =
            weight.host_resident && weight.host_codes != nullptr && weight.host_scales != nullptr;
        if (weight.k_padded != cols || (cols % 32u) != 0u || (!has_vram && !has_host)) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp INT8 W32 weight is invalid: ") + what).c_str(),
                __FILE__, __LINE__);
        }
    } else if (weight.encoding != shelf::weights::MatrixEncoding::Bf16) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp matrix has an unexpected encoding: ") + what).c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status expect_tensor_1d(const Tensor& tensor, std::size_t size, const char* what) {
    return expect_qwen4_tensor_1d(tensor, size, what, "Qwen4Exp");
}

Status expect_conv(const Tensor& tensor, std::size_t features, std::size_t kernel,
                   const char* what) {
    return expect_qwen4_conv(tensor, features, kernel, what, "Qwen4Exp");
}

Status expect_hyper(const Qwen4ExpHyperConnectionWeights& hc, std::uint32_t hidden,
                    std::uint32_t hc_count, std::uint32_t lowrank, const char* what) {
    const auto matrix_check = [](const shelf::weights::MatrixWeight& w,
                             std::uint32_t rows, std::uint32_t cols,
                             const char* what) {
        return expect_matrix(w, rows, cols, what);
    };
    return expect_qwen4_hyper(hc, hidden, hc_count, lowrank, what, "Qwen4Exp",
                              matrix_check);
}

Status expect_mixer(const Qwen4ExpHyperConnectionWeights& hc, std::uint32_t hidden,
                    std::uint32_t hc_count, std::uint32_t lowrank, const char* what) {
    const std::uint32_t stream_width = hc_count * hidden;
    Status st = expect_matrix(hc.input_mix_down, lowrank, stream_width, what);
    if (!st.ok()) return st;
    st = expect_matrix(hc.input_mix_up, stream_width, lowrank, what);
    if (!st.ok()) return st;
    return expect_tensor_1d(hc.hc_norm, stream_width, what);
}

Status expect_experts(const MatrixWeight& w, const MatrixWeight& host,
                      std::uint32_t local_experts, std::uint32_t rows,
                      std::uint32_t cols, const char* what) {
    if (w.experts + host.experts != local_experts || w.rows != rows || w.cols != cols ||
        w.k_padded != cols) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp expert plane geometry mismatch: ") + what).c_str(),
            __FILE__, __LINE__);
    }
    if (host.experts != 0u) {
        const bool host_exl3 = host.encoding == shelf::weights::MatrixEncoding::Exl3;
        const void* host_s = host_exl3 ? host.host_exl3_suh : host.host_scales;
        const void* host_r = host_exl3 ? host.host_exl3_svh : host.host_row_ref;
        if (!host.host_resident || host.host_codes == nullptr ||
            host_s == nullptr || host_r == nullptr ||
            host.experts != local_experts - w.experts || host.rows != rows ||
            host.cols != cols || host.k_padded != cols ||
            host.codes_row_stride_bytes != w.codes_row_stride_bytes ||
            host.scale_row_stride_bytes != w.scale_row_stride_bytes ||
            host.codes_batch_stride_bytes != w.codes_batch_stride_bytes ||
            host.scales_batch_stride_bytes != w.scales_batch_stride_bytes) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp host expert plane mismatch: ") + what).c_str(),
                __FILE__, __LINE__);
        }
    }
    if (w.encoding == shelf::weights::MatrixEncoding::Mxfp4) {
        if (w.codes.ndim() != 3u || w.codes.dim(0) != w.experts ||
            w.scales.ndim() != 3u || w.scales.dim(0) != w.experts ||
            w.row_ref.ndim() != 2u || w.row_ref.dim(0) != w.experts ||
            w.row_ref.dim(1) != rows) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp MXFP4 expert plane shape mismatch: ") + what).c_str(),
                __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (w.encoding != shelf::weights::MatrixEncoding::Exl3) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp expert plane has an unexpected encoding: ") + what)
                .c_str(),
            __FILE__, __LINE__);
    }
    const bool mixed = w.exl3_rate_blocks.ndim() != 0u;
    if ((!mixed && w.exl3_ka < 1u) || w.exl3_ka > 8u || (w.exl3_half && (w.exl3_ka < 2u || w.exl3_ka > 4u))) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp EXL3 expert rate is invalid: ") + what).c_str(),
            __FILE__, __LINE__);
    }
    const std::uint32_t words = 16u * w.exl3_ka + (w.exl3_half ? 8u : 0u);
    if (w.exl3_mod4_packed != 0u) {
        using namespace shelf::quantization::exl3;
        const std::uint32_t axis = exl3_mod4_axis(w.exl3_mod4_packed);
        const bool split_k = axis == kExl3Mod4AxisRowK;
        if ((axis != kExl3Mod4AxisColN && axis != kExl3Mod4AxisRowK) || mixed ||
            host.experts != 0u) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp Mod-2/4 expert plane configuration invalid: ") + what).c_str(),
                __FILE__, __LINE__);
        }
        const std::uint32_t total_blocks =
            exl3_mod4_total_blocks(w.experts, w.exl3_mod4_packed);
        const std::uint32_t fixed_dim = split_k ? rows : cols;
        const std::uint64_t unit_trellis =
            static_cast<std::uint64_t>(fixed_dim / 16u) *
            (kExl3Mod4BlockElements / 16u) * words * 2u;
        const std::uint64_t want_suh_stride =
            split_k ? (2ull * kExl3Mod4BlockElements) : (static_cast<std::uint64_t>(cols) * 2u);
        const std::uint64_t want_svh_stride =
            split_k ? (static_cast<std::uint64_t>(rows) * 2u) : (2ull * kExl3Mod4BlockElements);
        if (w.codes_batch_stride_bytes != unit_trellis ||
            w.exl3_suh_batch_stride_bytes != want_suh_stride ||
            w.exl3_svh_batch_stride_bytes != want_svh_stride) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp Mod-2/4 expert plane stride mismatch: ") + what).c_str(),
                __FILE__, __LINE__);
        }
        const std::size_t want_suh_d0 = split_k ? total_blocks : w.experts;
        const std::size_t want_suh_d1 = split_k ? kExl3Mod4BlockElements : cols;
        const std::size_t want_svh_d0 = split_k ? w.experts : total_blocks;
        const std::size_t want_svh_d1 = split_k ? rows : kExl3Mod4BlockElements;
        if (w.codes.ndim() != 2u || w.codes.dim(0) != total_blocks ||
            w.codes.dim(1) != unit_trellis ||
            w.exl3_suh.ndim() != 2u || w.exl3_suh.dim(0) != want_suh_d0 ||
            w.exl3_suh.dim(1) != want_suh_d1 ||
            w.exl3_svh.ndim() != 2u || w.exl3_svh.dim(0) != want_svh_d0 ||
            w.exl3_svh.dim(1) != want_svh_d1 ||
            w.exl3_marker.ndim() != 2u || w.exl3_marker.dim(0) != w.experts ||
            w.exl3_marker.dim(1) != 4u) {
            return Status::invalid_argument(
                (std::string("Qwen4Exp Mod-2/4 expert plane tensor shape mismatch: ") + what).c_str(),
                __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    const std::uint64_t expected_trellis =
        static_cast<std::uint64_t>(cols / 16u) * (rows / 16u) * words * 2u;
    if (w.codes_batch_stride_bytes != expected_trellis ||
        w.exl3_suh_batch_stride_bytes != static_cast<std::uint64_t>(cols) * 2u ||
        w.exl3_svh_batch_stride_bytes != static_cast<std::uint64_t>(rows) * 2u) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp expert plane stride mismatch: ") + what).c_str(),
            __FILE__, __LINE__);
    }
    if ((mixed ? w.codes.ndim() != 1u : (w.codes.ndim() != 2u || w.codes.dim(0) != w.experts ||
        w.codes.dim(1) != expected_trellis)) ||
        w.exl3_suh.ndim() != 2u || w.exl3_suh.dim(0) != w.experts ||
        w.exl3_suh.dim(1) != cols ||
        w.exl3_svh.ndim() != 2u || w.exl3_svh.dim(0) != w.experts ||
        w.exl3_svh.dim(1) != rows ||
        w.exl3_marker.ndim() != 2u || w.exl3_marker.dim(0) != w.experts ||
        w.exl3_marker.dim(1) != 4u) {
        return Status::invalid_argument(
            (std::string("Qwen4Exp expert plane tensor shape mismatch: ") + what).c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Status validate_qwen4exp_rank(const Qwen4ExpRankWeights& weights,
                              const Qwen4TextConfig& config,
                              std::uint32_t tp_size,
                              std::uint32_t tp_rank,
                              std::uint32_t ep_size,
                              std::uint32_t ep_rank,
                              std::uint32_t expert_tp_size,
                              std::uint32_t lm_head_tp_size,
                              std::uint32_t lm_head_tp_rank) {
    if (ep_size == 0u) {
        ep_size = 1u;
        ep_rank = 0u;
    }
    if (expert_tp_size == 0u) expert_tp_size = tp_size;
    if ((expert_tp_size != 1u && expert_tp_size != 2u && expert_tp_size != 4u) ||
        (config.ffn.num_experts % expert_tp_size) != 0u) {
        return Status::unsupported("Qwen4Exp expert TP supports 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (ep_size != 0u &&
        ((ep_size != 1u && ep_size != 2u && ep_size != 4u) ||
         (config.ffn.num_experts % ep_size) != 0u)) {
        return Status::unsupported("Qwen4Exp validation supports ep_size 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (ep_size != 0u && ep_rank >= ep_size) {
        return Status::invalid_argument("Qwen4Exp validation ep_rank out of range", __FILE__,
                                        __LINE__);
    }
    if (tp_size != 1u && tp_size != 2u && tp_size != 4u) {
        return Status::unsupported("Qwen4Exp validation supports tp_size 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument("Qwen4Exp validation tp_rank out of range", __FILE__,
                                        __LINE__);
    }
    if (weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument("Qwen4Exp layer count mismatch", __FILE__, __LINE__);
    }

    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t hc_count = static_cast<std::uint32_t>(config.hc_count);
    const std::uint32_t lowrank = static_cast<std::uint32_t>(config.hc_lowrank);
    const std::uint32_t stream_width = hc_count * hidden;
    const std::uint32_t vocab = static_cast<std::uint32_t>(config.vocab_size);
    const std::uint32_t global_experts = static_cast<std::uint32_t>(config.ffn.num_experts);
    if (ep_size == 0u) ep_size = tp_size;
    const std::uint32_t local_experts = global_experts / ep_size;
    const std::uint32_t expert_begin = ep_rank * local_experts;
    const std::uint32_t intermediate =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    const bool mod4_experts =
        !weights.ffn.empty() &&
        weights.ffn[0].gate_experts.exl3_mod4_packed != 0u &&
        shelf::quantization::exl3::exl3_mod4_needed(intermediate, expert_tp_size);
    if (!mod4_experts && (intermediate % expert_tp_size) != 0u) {
        return Status::unsupported(
            "Qwen4Exp routed expert intermediate size must divide by expert_tp_size",
            __FILE__, __LINE__);
    }
    const std::uint32_t local_intermediate = mod4_experts
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(intermediate, expert_tp_size)
        : (intermediate / expert_tp_size);
    const std::uint32_t shared_intermediate =
        static_cast<std::uint32_t>(config.ffn.shared_expert_intermediate_size);

    const std::uint32_t q_heads = static_cast<std::uint32_t>(config.num_attention_heads);
    const std::uint32_t kv_heads = static_cast<std::uint32_t>(config.num_key_value_heads);
    const std::uint32_t head_dim = static_cast<std::uint32_t>(config.attention_head_dim);
    const std::uint32_t local_q_heads = q_heads / tp_size;
    const std::uint32_t local_kv_heads =
        (kv_heads >= tp_size) ? (kv_heads / tp_size) : 1u;
    const std::uint32_t local_q_features = local_q_heads * head_dim;
    const std::uint32_t local_kv_features = local_kv_heads * head_dim;

    const std::uint32_t gdn_key_heads =
        static_cast<std::uint32_t>(config.linear_num_key_heads);
    const std::uint32_t gdn_value_heads =
        static_cast<std::uint32_t>(config.linear_num_value_heads);
    const std::uint32_t local_gdn_key_heads = gdn_key_heads / tp_size;
    const std::uint32_t local_gdn_value_heads = gdn_value_heads / tp_size;
    const std::uint32_t gdn_key_features =
        local_gdn_key_heads * static_cast<std::uint32_t>(config.linear_key_head_dim);
    const std::uint32_t gdn_value_features =
        local_gdn_value_heads * static_cast<std::uint32_t>(config.linear_value_head_dim);
    const std::uint32_t gdn_conv_features =
        2u * gdn_key_features + gdn_value_features;

    Status st = expect_matrix(weights.embed_tokens, vocab, hidden, "embed_tokens");
    if (!st.ok()) return st;
    if (weights.embed_tokens.encoding != shelf::weights::MatrixEncoding::Bf16 &&
        weights.embed_tokens.encoding != shelf::weights::MatrixEncoding::Int8W32) {
        return Status::invalid_argument("Qwen4Exp embed_tokens is not BF16 or INT8 W32", __FILE__,
                                        __LINE__);
    }
    const std::uint32_t eff_lm_head_tp_size =
        lm_head_tp_size != 0u ? lm_head_tp_size : tp_size;
    const std::uint32_t eff_lm_head_tp_rank =
        lm_head_tp_size != 0u ? lm_head_tp_rank : tp_rank;
    if (eff_lm_head_tp_size != 1u && eff_lm_head_tp_size != 2u && eff_lm_head_tp_size != 4u) {
        return Status::unsupported("Qwen4Exp validation supports lm_head_tp_size 1, 2 or 4",
                                   __FILE__, __LINE__);
    }
    if (eff_lm_head_tp_rank >= eff_lm_head_tp_size) {
        return Status::invalid_argument("Qwen4Exp validation lm_head_tp_rank out of range",
                                        __FILE__, __LINE__);
    }
    const bool lm_head_sharded = weights.lm_head.partition.has_value();
    const std::uint32_t expected_lm_rows =
        lm_head_sharded ? static_cast<std::uint32_t>(vocab / eff_lm_head_tp_size) : vocab;
    st = expect_matrix(weights.lm_head, expected_lm_rows, hidden, "lm_head");
    if (!st.ok()) return st;
    if (weights.lm_head.encoding != shelf::weights::MatrixEncoding::Exl3 &&
        weights.lm_head.encoding != shelf::weights::MatrixEncoding::Bf16 &&
        weights.lm_head.encoding != shelf::weights::MatrixEncoding::Int8W32) {
        return Status::invalid_argument("Qwen4Exp lm_head is not EXL3, BF16 or INT8 W32",
                                        __FILE__, __LINE__);
    }
    if (lm_head_sharded) {
        const auto& part = weights.lm_head.partition.value();
        if (part.axis != 0 || part.count != eff_lm_head_tp_size ||
            part.index != eff_lm_head_tp_rank) {
            return Status::invalid_argument("Qwen4Exp lm_head partition is invalid", __FILE__,
                                            __LINE__);
        }
    }
    st = expect_mixer(weights.mixer, hidden, hc_count, lowrank, "hyper_connection_mixer");
    if (!st.ok()) return st;

    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        const Qwen4ExpLayerWeights& w = weights.layers[layer];
        const Qwen4ExpMoeWeights& ffn = weights.ffn[layer];
        st = expect_hyper(w.attn_hyper_connection, hidden, hc_count, lowrank,
                          "attn_hyper_connection");
        if (!st.ok()) return st;
        st = expect_hyper(w.mlp_hyper_connection, hidden, hc_count, lowrank,
                          "mlp_hyper_connection");
        if (!st.ok()) return st;

        const bool is_gdn = qhy::layer_is_gdn(config, layer);
        if (w.attention.is_gdn != is_gdn) {
            return Status::invalid_argument("Qwen4Exp attention topology mismatch", __FILE__,
                                            __LINE__);
        }
        if (is_gdn) {
            st = expect_matrix(w.attention.in_proj_qkv, gdn_conv_features, hidden,
                               "in_proj_qkv");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.in_proj_z, gdn_value_features, hidden,
                               "in_proj_z");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.in_proj_a, local_gdn_value_heads, hidden,
                               "in_proj_a");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.in_proj_b, local_gdn_value_heads, hidden,
                               "in_proj_b");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.out_proj, hidden, gdn_value_features,
                               "out_proj");
            if (!st.ok()) return st;
            st = expect_conv(w.attention.conv1d, gdn_conv_features,
                             config.linear_conv_kernel_dim, "linear_attn.conv1d");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.norm, config.linear_value_head_dim,
                                  "linear_attn.norm");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.a_log, local_gdn_value_heads,
                                  "linear_attn.A_log");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.dt_bias, local_gdn_value_heads,
                                  "linear_attn.dt_bias");
            if (!st.ok()) return st;
        } else {
            st = expect_matrix(w.attention.q_proj, 2u * local_q_features, hidden,
                               "q_proj");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.k_proj, local_kv_features, hidden,
                               "k_proj");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.v_proj, local_kv_features, hidden,
                               "v_proj");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.o_proj, hidden, local_q_features,
                               "o_proj");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.q_norm, head_dim, "q_norm");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.k_norm, head_dim, "k_norm");
            if (!st.ok()) return st;
            const std::uint32_t indexer_rows =
                static_cast<std::uint32_t>(config.indexer.n_heads) *
                    static_cast<std::uint32_t>(config.indexer.head_dim) +
                static_cast<std::uint32_t>(config.indexer.kv_heads) *
                    static_cast<std::uint32_t>(config.indexer.head_dim);
            st = expect_matrix(w.attention.index_qk_proj, indexer_rows, hidden,
                               "indexer.index_qk_proj");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.index_q_layernorm, config.indexer.head_dim,
                                  "indexer.q_layernorm");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.index_k_layernorm, config.indexer.head_dim,
                                  "indexer.k_layernorm");
            if (!st.ok()) return st;
        }

        st = expect_matrix(ffn.router, global_experts, hidden, "mlp.gate");
        if (!st.ok()) return st;
        const bool shared_sharded = ffn.shared_gate_proj.partition.has_value();
        const bool owns_shared = qwen4_layer_owns_shared_expert(
            layer, shared_sharded, tp_rank, ep_size > 1u, ep_size, ep_rank, expert_tp_size);
        if (owns_shared) {
            st = expect_matrix(ffn.shared_gate, 1u, hidden, "mlp.shared_expert_gate");
            if (!st.ok()) return st;
            std::uint32_t local_shared = shared_intermediate;
            if (shared_sharded) {
                std::uint64_t sh_off = 0u;
                std::uint64_t sh_ext = 0u;
                qwen4_shared_expert_slice(shared_intermediate, tp_size, tp_rank, layer,
                                          sh_off, sh_ext);
                local_shared = static_cast<std::uint32_t>(sh_ext);
            }
            st = expect_matrix(ffn.shared_gate_proj, local_shared, hidden,
                               "shared_expert.gate_proj");
            if (!st.ok()) return st;
            st = expect_matrix(ffn.shared_up_proj, local_shared, hidden,
                               "shared_expert.up_proj");
            if (!st.ok()) return st;
            st = expect_matrix(ffn.shared_down_proj, hidden, local_shared,
                               "shared_expert.down_proj");
            if (!st.ok()) return st;
        } else if (ffn.shared_gate.rows != 0u || ffn.shared_gate_proj.rows != 0u ||
                   ffn.shared_up_proj.rows != 0u || ffn.shared_down_proj.rows != 0u) {
            return Status::invalid_argument(
                "Qwen4Exp unexpected unowned shared_expert weights", __FILE__, __LINE__);
        }

        if (ffn.experts.global_experts != global_experts ||
            ffn.experts.local_experts != local_experts ||
            ffn.experts.expert_begin != expert_begin) {
            return Status::invalid_argument("Qwen4Exp expert range mismatch", __FILE__,
                                            __LINE__);
        }
        st = expect_experts(ffn.gate_experts, ffn.gate_experts_host, local_experts,
                            local_intermediate, hidden, "gate_experts");
        if (!st.ok()) return st;
        st = expect_experts(ffn.up_experts, ffn.up_experts_host, local_experts,
                            local_intermediate, hidden, "up_experts");
        if (!st.ok()) return st;
        st = expect_experts(ffn.down_experts, ffn.down_experts_host, local_experts,
                            hidden, local_intermediate, "down_experts");
        if (!st.ok()) return st;
        const bool has_ple = config.layer_has_ple(layer);
        if (w.ple.present != has_ple) {
            return Status::invalid_argument("Qwen4Exp PLE presence mismatch", __FILE__,
                                            __LINE__);
        }
        if (has_ple) {
            st = expect_matrix(w.ple.key_proj, stream_width,
                               config.ple.embed_dim, "ple.key_proj");
            if (!st.ok()) return st;
            st = expect_matrix(w.ple.value_proj, hidden, config.ple.embed_dim,
                               "ple.value_proj");
            if (!st.ok()) return st;
            st = expect_conv(w.ple.conv1d, stream_width, config.ple.conv_kernel_size,
                             "ple.conv1d");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.ple.norm_key, stream_width, "ple.norm_key");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.ple.norm_query, stream_width, "ple.norm_query");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.ple.norm_conv, stream_width, "ple.norm_conv");
            if (!st.ok()) return st;
        }
    }
    return Status::make_ok();
}

Status validate_qwen4exp_stage(const Qwen4ExpRankWeights& weights,
                               const Qwen4TextConfig& config,
                               const ::shelf::runtime::PipelineStage& stage) {
    if (weights.layers.size() != config.num_hidden_layers)
        return Status::invalid_argument("Qwen4Exp stage layer count mismatch", __FILE__,
                                        __LINE__);
    const bool load_embed = stage.first();
    const bool load_final = stage.last(config.num_hidden_layers);
    if ((weights.embed_tokens.rows != 0u) != load_embed ||
        (weights.lm_head.rows != 0u) != load_final)
        return Status::invalid_argument("Qwen4Exp stage head presence mismatch", __FILE__,
                                        __LINE__);
    const std::size_t lo = stage.layer_lo();
    const std::size_t hi = stage.layer_hi();
    for (std::size_t layer = 0; layer < weights.layers.size(); ++layer) {
        const bool present = weights.ffn[layer].router.rows != 0u;
        if (present != (layer >= lo && layer < hi))
            return Status::invalid_argument("Qwen4Exp stage layer presence mismatch", __FILE__,
                                            __LINE__);
    }
    return Status::make_ok();
}


}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
