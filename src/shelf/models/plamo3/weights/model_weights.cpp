#include <shelf/models/plamo3/weights/model_weights.h>

#include <shelf/quantization/weight_format.h>
#include <shelf/weights/weight_store.h>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace shelf::plamo3 {
namespace {

using shelf::quantization::WeightFormat;
using shelf::weights::MatrixLoadRequest;
using shelf::weights::SafetensorsCollection;
using shelf::weights::WeightStore;

Status check_tensor(const SafetensorsCollection& collection,
                    const std::string& name,
                    std::initializer_list<std::size_t> shape) {
    auto spec = collection.tensor_spec(name);
    if (!spec.ok()) return spec.status();
    if (spec.value().dtype != io::SType::BF16 ||
        spec.value().shape != std::vector<std::size_t>(shape)) {
        return Status::invalid_argument(
            ("plamo3: invalid BF16 tensor shape or dtype: " + name).c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

std::string prefix(std::size_t layer) {
    return "model.layers.layers." + std::to_string(layer) + ".";
}

Status infer_layer_split_layout(std::size_t num_layers,
                                const WeightStore& store,
                                std::vector<bool>& layer_split) {
    layer_split.assign(num_layers, false);
    for (std::size_t i = 0; i < num_layers; ++i) {
        const auto p = prefix(i);
        const bool split_mixer = store.has_tensor(p + "mixer.q_proj.weight");
        const bool fused_mixer = store.has_tensor(p + "mixer.qkv_proj.weight");
        const bool split_mlp = store.has_tensor(p + "mlp.gate_proj.weight");
        const bool fused_mlp = store.has_tensor(p + "mlp.gate_up_proj.weight");
        if (split_mixer != split_mlp && (fused_mixer || fused_mlp)) {
            return Status::invalid_argument(
                "plamo3: inconsistent split vs fused projection layout", __FILE__, __LINE__);
        }
        layer_split[i] = split_mixer || (!fused_mixer && split_mlp);
    }
    return Status::make_ok();
}

}

Status validate_checkpoint(const SafetensorsCollection& c, const Config& cfg) {
    const auto h = cfg.hidden_size;
    const auto q = cfg.num_attention_heads * cfg.head_dim;
    const auto kv = cfg.num_key_value_heads * cfg.head_dim;
    const auto f = cfg.intermediate_size;
    auto check = [&](const std::string& name, std::initializer_list<std::size_t> shape) {
        return check_tensor(c, name, shape);
    };
    Status st = check("model.embed_tokens.weight", {cfg.vocab_size, h});
    if (!st.ok()) return st;
    st = check("lm_head.weight", {cfg.vocab_size, h});
    if (!st.ok()) return st;
    st = check("model.norm.weight", {h});
    if (!st.ok()) return st;
    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto p = prefix(i);
        for (const char* n : {"pre_mixer_norm.weight", "post_mixer_norm.weight",
                              "pre_mlp_norm.weight", "post_mlp_norm.weight"}) {
            st = check(p + n, {h});
            if (!st.ok()) return st;
        }
        for (const char* n : {"mixer.q_norm.weight", "mixer.k_norm.weight"}) {
            st = check(p + n, {cfg.head_dim});
            if (!st.ok()) return st;
        }
        st = check(p + "mixer.qkv_proj.weight", {q + 2 * kv, h});
        if (!st.ok()) return st;
        st = check(p + "mixer.o_proj.weight", {h, q});
        if (!st.ok()) return st;
        st = check(p + "mlp.gate_up_proj.weight", {2 * f, h});
        if (!st.ok()) return st;
        st = check(p + "mlp.down_proj.weight", {h, f});
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Result<ModelWeights> load_weights(const std::string& dir,
                                  const Config& cfg,
                                  gpu::GpuArena& arena,
                                  hipStream_t stream,
                                  bool verify_payload_crc) {
    auto store_res = WeightStore::open(dir, verify_payload_crc);
    if (!store_res.ok()) return store_res.status();
    const WeightStore store = store_res.release();

    if (!store.is_quantized()) {
        auto collection = SafetensorsCollection::open(dir);
        if (!collection.ok()) return collection.status();
        Status st = validate_checkpoint(collection.value(), cfg);
        if (!st.ok()) return st;
    }

    std::vector<bool> layer_split;
    Status st = infer_layer_split_layout(cfg.num_hidden_layers, store, layer_split);
    if (!st.ok()) return st;

    auto check = [&](const std::string& name,
                     std::initializer_list<std::uint64_t> shape,
                     bool linear,
                     bool allow_int8_w32 = false) -> Status {
        auto info_res = store.probe(name);
        if (!info_res.ok()) return info_res.status();
        const auto& info = info_res.value();
        const bool format_ok =
            info.format == WeightFormat::Bf16 ||
            (linear && info.format == WeightFormat::Exl3Mul24) ||
            (allow_int8_w32 && info.format == WeightFormat::Int8W32);
        if (info.shape != std::vector<std::uint64_t>(shape) || !format_ok) {
            return Status::invalid_argument(
                ("plamo3: invalid tensor shape or format: " + name).c_str(), __FILE__, __LINE__);
        }
        if (info.format == WeightFormat::Exl3Mul24 && info.exl3_half_rate) {
            return Status::unsupported(
                ("plamo3: EXL3 requires integer-rate mul24: " + name).c_str(), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    const std::uint64_t h = cfg.hidden_size;
    const std::uint64_t q = cfg.num_attention_heads * cfg.head_dim;
    const std::uint64_t kv = cfg.num_key_value_heads * cfg.head_dim;
    const std::uint64_t f = cfg.intermediate_size;
    const std::uint64_t d = cfg.head_dim;
    const std::uint64_t vocab = cfg.vocab_size;

    st = check("model.embed_tokens.weight", {vocab, h}, false, true);
    if (!st.ok()) return st;
    st = check("lm_head.weight", {vocab, h}, true, true);
    if (!st.ok()) return st;
    st = check("model.norm.weight", {h}, false);
    if (!st.ok()) return st;
    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        const auto p = prefix(i);
        for (const char* n : {"pre_mixer_norm.weight", "post_mixer_norm.weight",
                              "pre_mlp_norm.weight", "post_mlp_norm.weight"}) {
            st = check(p + n, {h}, false);
            if (!st.ok()) return st;
        }
        for (const char* n : {"mixer.q_norm.weight", "mixer.k_norm.weight"}) {
            st = check(p + n, {d}, false);
            if (!st.ok()) return st;
        }
        if (layer_split[i]) {
            for (const auto& item : std::initializer_list<std::pair<const char*, std::uint64_t>>{
                     {"mixer.q_proj.weight", q},
                     {"mixer.k_proj.weight", kv},
                     {"mixer.v_proj.weight", kv},
                     {"mlp.gate_proj.weight", f},
                     {"mlp.up_proj.weight", f}}) {
                st = check(p + item.first, {item.second, h}, true);
                if (!st.ok()) return st;
            }
        } else {
            st = check(p + "mixer.qkv_proj.weight", {q + 2 * kv, h}, true);
            if (!st.ok()) return st;
            st = check(p + "mlp.gate_up_proj.weight", {2 * f, h}, true);
            if (!st.ok()) return st;
        }
        st = check(p + "mixer.o_proj.weight", {h, q}, true);
        if (!st.ok()) return st;
        st = check(p + "mlp.down_proj.weight", {h, f}, true);
        if (!st.ok()) return st;
    }

    auto load_mat = [&](const std::string& name, shelf::weights::MatrixWeight& dst) -> Status {
        MatrixLoadRequest req;
        req.logical_name = name;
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
    st = load_mat("model.embed_tokens.weight", w.embed_tokens);
    if (!st.ok()) return st;
    st = load_mat("lm_head.weight", w.lm_head);
    if (!st.ok()) return st;
    st = load_vec("model.norm.weight", w.final_norm);
    if (!st.ok()) return st;
    w.layers.resize(cfg.num_hidden_layers);
    for (std::size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& l = w.layers[i];
        const auto p = prefix(i);
        l.split_projections = layer_split[i];
        for (const auto& item : std::initializer_list<std::pair<const char*, gpu::Tensor*>>{
                 {"pre_mixer_norm.weight", &l.pre_mixer_norm},
                 {"post_mixer_norm.weight", &l.post_mixer_norm},
                 {"pre_mlp_norm.weight", &l.pre_mlp_norm},
                 {"post_mlp_norm.weight", &l.post_mlp_norm},
                 {"mixer.q_norm.weight", &l.q_norm},
                 {"mixer.k_norm.weight", &l.k_norm}}) {
            st = load_vec(p + item.first, *item.second);
            if (!st.ok()) return st;
        }
        if (l.split_projections) {
            for (const auto& item :
                 std::initializer_list<std::pair<const char*, shelf::weights::MatrixWeight*>>{
                     {"mixer.q_proj.weight", &l.q},
                     {"mixer.k_proj.weight", &l.k},
                     {"mixer.v_proj.weight", &l.v},
                     {"mlp.gate_proj.weight", &l.gate},
                     {"mlp.up_proj.weight", &l.up}}) {
                st = load_mat(p + item.first, *item.second);
                if (!st.ok()) return st;
            }
        } else {
            st = load_mat(p + "mixer.qkv_proj.weight", l.qkv);
            if (!st.ok()) return st;
            st = load_mat(p + "mlp.gate_up_proj.weight", l.gate_up);
            if (!st.ok()) return st;
        }
        st = load_mat(p + "mixer.o_proj.weight", l.o_proj);
        if (!st.ok()) return st;
        st = load_mat(p + "mlp.down_proj.weight", l.down);
        if (!st.ok()) return st;
    }
    return w;
}

}
