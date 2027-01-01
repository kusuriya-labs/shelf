#include <shelf/models/muse_glimmer/weights/model_weights.h>

#include <shelf/models/common/tensor_partition.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/runtime/tp/parallel_topology.h>
#include <shelf/weights/weight_store.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

using shelf::quantization::WeightFormat;
using shelf::weights::MatrixLoadRequest;
using shelf::weights::SafetensorsCollection;
using shelf::weights::WeightStore;

Status check_bf16_or_f16_vector(const SafetensorsCollection& collection,
                                const std::string& name,
                                std::initializer_list<std::size_t> shape) {
    auto spec = collection.tensor_spec(name);
    if (!spec.ok()) return spec.status();
    if ((spec.value().dtype != io::SType::BF16 && spec.value().dtype != io::SType::F16) ||
        spec.value().shape != std::vector<std::size_t>(shape)) {
        return Status::invalid_argument(
            ("muse_glimmer: invalid vector shape or dtype: " + name).c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status check_bf16_matrix(const SafetensorsCollection& collection,
                         const std::string& name,
                         std::initializer_list<std::size_t> shape) {
    auto spec = collection.tensor_spec(name);
    if (!spec.ok()) return spec.status();
    if (spec.value().dtype != io::SType::BF16 ||
        spec.value().shape != std::vector<std::size_t>(shape)) {
        return Status::invalid_argument(
            ("muse_glimmer: invalid BF16 matrix shape or dtype: " + name).c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

bool valid_lm_head_rows(std::size_t rows, std::size_t vocab_size) noexcept {
    if (rows == vocab_size) return true;
    return rows > vocab_size && (rows % 128u) == 0u && (rows - vocab_size) < 128u;
}

std::string resolve_prefix_collection(const SafetensorsCollection& c, const Config& cfg) {
    if (c.tensor_spec("model.language_model.embed_tokens.weight").ok()) {
        return "model.language_model.";
    }
    if (c.tensor_spec("model.embed_tokens.weight").ok()) {
        return "model.";
    }
    return cfg.tensor_prefix;
}

std::string resolve_prefix_store(const WeightStore& store, const Config& cfg) {
    if (store.has_tensor("model.language_model.embed_tokens.weight")) {
        return "model.language_model.";
    }
    if (store.has_tensor("model.embed_tokens.weight")) {
        return "model.";
    }
    return cfg.tensor_prefix;
}

std::string layer_prefix(const std::string& prefix, std::size_t layer) {
    return prefix + "layers." + std::to_string(layer) + ".";
}

Status validate_store(const WeightStore& store, const Config& cfg, const std::string& prefix) {
    const bool has_standalone_head = store.has_tensor("lm_head.weight");
    if (!has_standalone_head && !cfg.tie_word_embeddings) {
        return Status::invalid_argument(
            "muse_glimmer: missing lm_head.weight", __FILE__, __LINE__);
    }

    auto check = [&](const std::string& name,
                     std::initializer_list<std::uint64_t> shape,
                     bool linear,
                     bool allow_padded_vocab = false,
                     bool allow_int8_w32 = false) -> Status {
        auto info_res = store.probe(name);
        if (!info_res.ok()) return info_res.status();
        const auto& info = info_res.value();
        const std::vector<std::uint64_t> expected(shape);
        bool shape_ok = (info.shape == expected);
        if (!shape_ok && allow_padded_vocab && info.shape.size() == 2u &&
            expected.size() == 2u && info.shape[1] == expected[1] &&
            info.shape[0] >= expected[0]) {
            shape_ok = valid_lm_head_rows(
                static_cast<std::size_t>(info.shape[0]),
                static_cast<std::size_t>(expected[0]));
        }
        const bool format_ok =
            info.format == WeightFormat::Bf16 ||
            (linear && (info.format == WeightFormat::Exl3Mul24 ||
                        info.format == WeightFormat::Srd)) ||
            (allow_int8_w32 && info.format == WeightFormat::Int8W32);
        if (!shape_ok || !format_ok) {
            return Status::invalid_argument(
                ("muse_glimmer: invalid tensor shape or format: " + name).c_str(),
                __FILE__, __LINE__);
        }
        if (info.format == WeightFormat::Exl3Mul24 && info.exl3_half_rate) {
            return Status::unsupported(
                ("muse_glimmer: EXL3 requires integer-rate mul24: " + name).c_str(),
                __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    const std::uint64_t h = cfg.hidden_size;
    const std::uint64_t q = cfg.num_attention_heads * cfg.head_dim;
    const std::uint64_t kv = cfg.num_key_value_heads * cfg.head_dim;
    const std::uint64_t f = cfg.intermediate_size;
    const std::uint64_t vocab = cfg.vocab_size;

    Status st = check(prefix + "embed_tokens.weight", {vocab, h}, false, false, true);
    if (!st.ok()) return st;
    if (has_standalone_head) {
        st = check("lm_head.weight", {vocab, h}, true, true, true);
        if (!st.ok()) return st;
    }
    st = check(prefix + "norm.weight", {h}, false);
    if (!st.ok()) return st;

    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const std::string p = layer_prefix(prefix, i);
        for (const char* n : {"input_layernorm.weight",
                              "post_attention_layernorm.weight",
                              "pre_feedforward_layernorm.weight",
                              "post_feedforward_layernorm.weight"}) {
            st = check(p + n, {h}, false);
            if (!st.ok()) return st;
        }
        for (const auto& item : std::initializer_list<std::pair<const char*, std::uint64_t>>{
                 {"self_attn.q_proj.weight", q},
                 {"self_attn.k_proj.weight", kv},
                 {"self_attn.v_proj.weight", kv},
                 {"self_attn.gate_proj.weight", q},
                 {"mlp.gate_proj.weight", f},
                 {"mlp.up_proj.weight", f}}) {
            st = check(p + item.first, {item.second, h}, true);
            if (!st.ok()) return st;
        }
        st = check(p + "self_attn.o_proj.weight", {h, q}, true);
        if (!st.ok()) return st;
        st = check(p + "mlp.down_proj.weight", {h, f}, true);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}

Result<shelf::runtime::TensorParallelContext> make_tensor_parallel_context(
    const Config& cfg,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool vocab_parallel_lm_head) {
    if (!::shelf::runtime::is_power_of_two_degree(tp_size)) {
        return Status::unsupported(
            "tp_size must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument("tp_rank out of range", __FILE__, __LINE__);
    }
    shelf::runtime::TensorParallelContext ctx;
    ctx.tp_size = tp_size;
    ctx.tp_rank = tp_rank;

    std::uint32_t kv_replication = 1u;
    std::uint32_t kv_rank = 0u;
    if (tp_size > 1u) {
        Status st = models::require_tp_divisible(
            cfg.num_attention_heads, tp_size,
            "muse_glimmer tp requires num_attention_heads divisible by tp_size");
        if (!st.ok()) return st;
        st = models::resolve_kv_head_replication(
            cfg.num_key_value_heads, tp_size, tp_rank, kv_replication, kv_rank);
        if (!st.ok()) return st;
        st = models::require_tp_divisible(
            cfg.intermediate_size, tp_size,
            "muse_glimmer tp requires intermediate_size divisible by tp_size");
        if (!st.ok()) return st;
    }

    ctx.local_attention_heads = static_cast<std::uint32_t>(cfg.num_attention_heads / tp_size);
    ctx.local_key_value_heads =
        static_cast<std::uint32_t>((cfg.num_key_value_heads * kv_replication) / tp_size);
    ctx.local_intermediate_size = static_cast<std::uint32_t>(cfg.intermediate_size / tp_size);
    const bool split_head =
        tp_size > 1u && !cfg.tie_word_embeddings && vocab_parallel_lm_head &&
        cfg.vocab_size >= static_cast<std::size_t>(tp_size) * 128u;
    if (split_head) {
        const std::uint64_t align = static_cast<std::uint64_t>(tp_size) * 128u;
        const std::uint64_t padded_vocab =
            ((static_cast<std::uint64_t>(cfg.vocab_size) + align - 1u) / align) * align;
        ctx.local_vocab_size = static_cast<std::uint32_t>(padded_vocab / tp_size);
        ctx.vocab_parallel_lm_head = true;
        ctx.lm_head_tp_size = tp_size;
        ctx.lm_head_tp_rank = tp_rank;
    } else {
        ctx.local_vocab_size = static_cast<std::uint32_t>(cfg.vocab_size);
        ctx.vocab_parallel_lm_head = false;
        ctx.lm_head_tp_size = 1u;
        ctx.lm_head_tp_rank = 0u;
    }
    return ctx;
}

Status validate_checkpoint(const SafetensorsCollection& c, const Config& cfg) {
    const std::string prefix = resolve_prefix_collection(c, cfg);
    const auto h = cfg.hidden_size;
    const auto q = cfg.num_attention_heads * cfg.head_dim;
    const auto kv = cfg.num_key_value_heads * cfg.head_dim;
    const auto f = cfg.intermediate_size;

    Status st = check_bf16_matrix(c, prefix + "embed_tokens.weight", {cfg.vocab_size, h});
    if (!st.ok()) return st;
    if (c.tensor_spec("lm_head.weight").ok()) {
        auto spec = c.tensor_spec("lm_head.weight");
        if (!spec.ok()) return spec.status();
        const auto& s = spec.value();
        if (s.dtype != io::SType::BF16 || s.shape.size() != 2u || s.shape[1] != h ||
            !valid_lm_head_rows(s.shape[0], cfg.vocab_size)) {
            return Status::invalid_argument(
                "muse_glimmer: invalid lm_head.weight shape or dtype", __FILE__, __LINE__);
        }
    } else if (!cfg.tie_word_embeddings) {
        return Status::invalid_argument(
            "muse_glimmer: missing lm_head.weight", __FILE__, __LINE__);
    }
    st = check_bf16_or_f16_vector(c, prefix + "norm.weight", {h});
    if (!st.ok()) return st;

    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto p = layer_prefix(prefix, i);
        for (const char* n : {"input_layernorm.weight",
                              "post_attention_layernorm.weight",
                              "pre_feedforward_layernorm.weight",
                              "post_feedforward_layernorm.weight"}) {
            st = check_bf16_or_f16_vector(c, p + n, {h});
            if (!st.ok()) return st;
        }
        st = check_bf16_matrix(c, p + "self_attn.q_proj.weight", {q, h});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "self_attn.k_proj.weight", {kv, h});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "self_attn.v_proj.weight", {kv, h});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "self_attn.gate_proj.weight", {q, h});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "self_attn.o_proj.weight", {h, q});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "mlp.gate_proj.weight", {f, h});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "mlp.up_proj.weight", {f, h});
        if (!st.ok()) return st;
        st = check_bf16_matrix(c, p + "mlp.down_proj.weight", {h, f});
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status validate_checkpoint_metadata(const std::string& dir, const Config& cfg) {
    auto store_res = WeightStore::open(dir, false);
    if (!store_res.ok()) return store_res.status();
    const WeightStore store = store_res.release();
    if (!store.is_quantized()) {
        auto collection = SafetensorsCollection::open(dir);
        if (!collection.ok()) return collection.status();
        Status st = validate_checkpoint(collection.value(), cfg);
        if (!st.ok()) return st;
    }
    const std::string prefix = resolve_prefix_store(store, cfg);
    return validate_store(store, cfg, prefix);
}

Result<ModelWeights> load_weights(const std::string& dir,
                                  const Config& cfg,
                                  gpu::GpuArena& arena,
                                  hipStream_t stream,
                                  const LoadOptions& options) {
    auto store_res = WeightStore::open(dir, options.verify_quantized_payload_crc);
    if (!store_res.ok()) return store_res.status();
    const WeightStore store = store_res.release();

    if (!store.is_quantized()) {
        auto collection = SafetensorsCollection::open(dir);
        if (!collection.ok()) return collection.status();
        Status st = validate_checkpoint(collection.value(), cfg);
        if (!st.ok()) return st;
    }

    const std::string prefix = resolve_prefix_store(store, cfg);
    Status st = validate_store(store, cfg, prefix);
    if (!st.ok()) return st;

    const bool has_standalone_head = store.has_tensor("lm_head.weight");
    const std::uint32_t tp_size = options.tp_size == 0u ? 1u : options.tp_size;
    const std::uint32_t tp_rank = options.tp_rank;
    auto tp_ctx_res = make_tensor_parallel_context(
        cfg, tp_size, tp_rank, options.vocab_parallel_lm_head && has_standalone_head);
    if (!tp_ctx_res.ok()) return tp_ctx_res.status();
    const auto tp_ctx = tp_ctx_res.release();

    std::uint32_t kv_replication = 1u;
    std::uint32_t kv_rank = 0u;
    if (tp_size > 1u) {
        st = models::resolve_kv_head_replication(
            cfg.num_key_value_heads, tp_size, tp_rank, kv_replication, kv_rank);
        if (!st.ok()) return st;
    }
    const std::uint32_t kv_world = tp_size / kv_replication;

    shelf::weights::ShardSpec replicated_shard{};
    shelf::weights::ShardSpec col_shard{};
    col_shard.axis = tp_size > 1u ? shelf::weights::PartitionAxis::ColParallel
                                  : shelf::weights::PartitionAxis::Replicated;
    col_shard.rank = tp_rank;
    col_shard.world_size = tp_size;

    shelf::weights::ShardSpec row_shard{};
    row_shard.axis = tp_size > 1u ? shelf::weights::PartitionAxis::RowParallel
                                  : shelf::weights::PartitionAxis::Replicated;
    row_shard.rank = tp_rank;
    row_shard.world_size = tp_size;

    shelf::weights::ShardSpec kv_col_shard{};
    kv_col_shard.axis = kv_world > 1u ? shelf::weights::PartitionAxis::ColParallel
                                      : shelf::weights::PartitionAxis::Replicated;
    kv_col_shard.rank = kv_rank;
    kv_col_shard.world_size = kv_world;

    auto load_mat = [&](const std::string& name,
                        bool allow_int8_w32_compress,
                        const shelf::weights::ShardSpec& shard,
                        shelf::weights::MatrixWeight& dst) -> Status {
        MatrixLoadRequest req;
        req.logical_name = name;
        req.shard = shard;
        req.placement.allow_int8_w32_compress = allow_int8_w32_compress;
        auto r = store.load_matrix(req, arena, nullptr, stream);
        if (!r.ok()) return r.status();
        dst = r.release();
        return Status::make_ok();
    };
    auto load_vec = [&](const std::string& name, gpu::Tensor& dst) -> Status {
        auto r = store.load_vector(name, arena, stream);
        if (!r.ok()) return r.status();
        dst = r.release();
        return Status::make_ok();
    };

    ModelWeights w;
    st = load_mat(prefix + "embed_tokens.weight", false, replicated_shard, w.embed_tokens);
    if (!st.ok()) return st;
    const bool env_disable_lm_int8 = std::getenv("SHELF_DISABLE_MUSE_LM_HEAD_INT8") != nullptr;
    const bool compress_lm_head = options.quantize_lm_head_int8_w32_explicit
        ? options.quantize_lm_head_int8_w32
        : (options.quantize_lm_head_int8_w32 || (store.is_quantized() && !env_disable_lm_int8));
    if (has_standalone_head) {
        shelf::weights::ShardSpec lm_head_shard = replicated_shard;
        if (tp_ctx.vocab_parallel_lm_head && tp_size > 1u) {
            lm_head_shard.axis = shelf::weights::PartitionAxis::ColParallel;
            lm_head_shard.rank = tp_rank;
            lm_head_shard.world_size = tp_size;
            lm_head_shard.pad_rows_align = 128u;
        }
        st = load_mat("lm_head.weight", compress_lm_head, lm_head_shard, w.lm_head);
        if (!st.ok()) return st;
        w.lm_head_tied = false;
    } else if (compress_lm_head) {
        if (w.embed_tokens.format() == WeightFormat::Int8W32) {
            w.lm_head = w.embed_tokens;
            w.lm_head_tied = true;
        } else {
            st = load_mat(prefix + "embed_tokens.weight", true, replicated_shard, w.lm_head);
            if (!st.ok()) return st;
            w.lm_head_tied = false;
        }
    } else {
        w.lm_head = w.embed_tokens;
        w.lm_head_tied = true;
    }
    st = load_vec(prefix + "norm.weight", w.final_norm);
    if (!st.ok()) return st;

    w.layers.resize(cfg.num_hidden_layers);
    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& l = w.layers[i];
        const auto p = layer_prefix(prefix, i);
        for (const auto& item : std::initializer_list<std::pair<const char*, gpu::Tensor*>>{
                 {"input_layernorm.weight", &l.input_layernorm},
                 {"post_attention_layernorm.weight", &l.post_attention_layernorm},
                 {"pre_feedforward_layernorm.weight", &l.pre_feedforward_layernorm},
                 {"post_feedforward_layernorm.weight", &l.post_feedforward_layernorm}}) {
            st = load_vec(p + item.first, *item.second);
            if (!st.ok()) return st;
        }
        st = load_mat(p + "self_attn.q_proj.weight", false, col_shard, l.q_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "self_attn.k_proj.weight", false, kv_col_shard, l.k_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "self_attn.v_proj.weight", false, kv_col_shard, l.v_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "self_attn.gate_proj.weight", false, col_shard, l.attn_gate_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "self_attn.o_proj.weight", false, row_shard, l.o_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "mlp.gate_proj.weight", false, col_shard, l.mlp_gate_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "mlp.up_proj.weight", false, col_shard, l.mlp_up_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "mlp.down_proj.weight", false, row_shard, l.mlp_down_proj);
        if (!st.ok()) return st;
    }

    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error(
            "hipStreamSynchronize after muse_glimmer load",
            hipGetErrorString(sync_err), __FILE__, __LINE__);
    }
    return w;
}

}
