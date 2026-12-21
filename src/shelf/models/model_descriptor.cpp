#include <shelf/models/model_descriptor.h>

#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen4/ple/table.h>
#include <shelf/models/qwen35/model/mtp_draft_geometry.h>
#include <shelf/models/qwen4/model/gdn_state_layout.h>
#include <shelf/models/qwen4/model/mtp_draft_geometry.h>
#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/hunyuan_dense/weights/model_weights.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/plamo3/model/executor_definition.h>
#include <shelf/models/plamo3/weights/model_weights.h>
#include <shelf/models/qwen35/model/executor_definition.h>
#include <shelf/models/qwen35/model/executor_footprint.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen35/model/looped_adapter.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/model/rope_profile.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/models/qwen4/exp/looped_adapter.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/qwen4/exp/tp_rank_model.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/qwen4/model/mtp_verify.h>
#include <shelf/models/qwen4/model/executor_footprint.h>
#include <shelf/models/qwen4/model/direct_forward.h>
#include <shelf/models/qwen4/model/state_pool_layouts.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/qwen4/moe/executor_definition.h>
#include <shelf/models/qwen4/moe/expert_residency.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/models/qwen4/moe/tp_rank_model.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/weights/weight_store.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace shelf::models {

struct ConfigJsonDocument {
    nlohmann::json root;
    const nlohmann::json& text() const {
        auto it = root.find("text_config");
        return it != root.end() && it->is_object() ? *it : root;
    }
};

namespace {

Result<ConfigJsonDocument> read_config_json(const std::string& model_dir) {
    const std::filesystem::path path = std::filesystem::path(model_dir) / "config.json";
    std::ifstream file(path);
    if (!file.is_open()) {
        return Status::invalid_argument(
            ("cannot open config.json in " + model_dir).c_str(), __FILE__, __LINE__);
    }
    ConfigJsonDocument doc;
    try {
        file >> doc.root;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__);
    }
    if (!doc.root.is_object()) {
        return Status::invalid_argument("config.json must be a JSON object", __FILE__, __LINE__);
    }
    return doc;
}

std::string json_string_or(const nlohmann::json& obj, const char* key) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_string()) return it->get<std::string>();
    return {};
}

bool read_safetensors_header_names(const std::filesystem::path& path,
                                   std::unordered_set<std::string>& out_names) {
    out_names.clear();
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    std::uint8_t raw_len[8]{};
    in.read(reinterpret_cast<char*>(raw_len), 8);
    if (in.gcount() != 8) return false;
    std::uint64_t header_len = 0u;
    for (int i = 0; i < 8; ++i) {
        header_len |= static_cast<std::uint64_t>(raw_len[i]) << (8 * i);
    }
    constexpr std::uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;
    if (header_len == 0u || header_len > kMaxHeaderBytes) return false;
    auto reader = io::SafetensorsReader::open(path.string());
    if (!reader.ok()) return false;
    auto names = reader.value().list_tensors();
    if (!names.ok()) return false;
    out_names.insert(names.value().begin(), names.value().end());
    return true;
}

bool is_safe_relative_shard_path(const std::string& shard) {
    if (shard.empty() || shard.find('\0') != std::string::npos) return false;
    const std::filesystem::path p(shard);
    if (p.is_absolute()) return false;
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    return true;
}

std::unordered_set<std::string> checkpoint_mtp_names(const std::filesystem::path& root) {
    std::error_code ec;
    std::unordered_map<std::string, std::unordered_set<std::string>> payloads;
    const std::filesystem::path manifest = root / quantization::manifest::kQuantizedMetadataFile;
    if (std::filesystem::is_regular_file(manifest, ec) && !ec) {
        std::ifstream mf(manifest);
        if (!mf.is_open()) return {};
        nlohmann::json data = nlohmann::json::parse(mf, nullptr, false);
        if (data.is_discarded() || !data.is_object()) return {};
        auto tensors_it = data.find("tensors");
        if (tensors_it == data.end() || !tensors_it->is_object()) return {};
        for (auto it = tensors_it->begin(); it != tensors_it->end(); ++it) {
            if (!it.key().starts_with("mtp.")) continue;
            if (!it.value().is_object()) return {};
            const auto& desc = it.value();
            std::unordered_set<std::string> refs;
            auto collect_ref = [&](const nlohmann::json& entry) {
                if (!entry.is_object()) return;
                auto t_it = entry.find("tensor");
                if (t_it != entry.end() && t_it->is_string() && !t_it->get_ref<const std::string&>().empty()) {
                    refs.insert(t_it->get<std::string>());
                }
            };
            auto p_it = desc.find("payloads");
            if (p_it != desc.end()) {
                if (!p_it->is_array()) return {};
                for (const auto& entry : *p_it) {
                    if (json_string_or(entry, "tensor").empty()) return {};
                    collect_ref(entry);
                }
            } else {
                for (auto vit = desc.begin(); vit != desc.end(); ++vit) {
                    collect_ref(vit.value());
                }
            }
            if (refs.empty()) return {};
            payloads.emplace(it.key(), std::move(refs));
        }
        if (payloads.empty()) return {};
    }

    std::unordered_set<std::string> physical_names;
    const std::filesystem::path index = root / "model.safetensors.index.json";
    ec.clear();
    if (std::filesystem::is_regular_file(index, ec)) {
        std::ifstream idx(index);
        if (!idx.is_open()) return {};
        nlohmann::json data = nlohmann::json::parse(idx, nullptr, false);
        if (data.is_discarded() || !data.is_object()) return {};
        auto wm_it = data.find("weight_map");
        if (wm_it == data.end() || !wm_it->is_object()) return {};
        std::unordered_set<std::string> wanted;
        if (!payloads.empty()) {
            for (const auto& [logical, refs] : payloads) {
                (void)logical;
                wanted.insert(refs.begin(), refs.end());
            }
        } else {
            for (auto it = wm_it->begin(); it != wm_it->end(); ++it) {
                if (it.key().starts_with("mtp.")) wanted.insert(it.key());
            }
        }
        std::unordered_map<std::string, std::unordered_set<std::string>> shards;
        for (const auto& name : wanted) {
            auto wit = wm_it->find(name);
            if (wit == wm_it->end() || !wit->is_string()) return {};
            const std::string shard = wit->get<std::string>();
            if (!is_safe_relative_shard_path(shard)) return {};
            shards[shard].insert(name);
        }
        for (const auto& [shard, keys] : shards) {
            std::unordered_set<std::string> shard_names;
            if (!read_safetensors_header_names(root / shard, shard_names)) return {};
            for (const auto& key : keys) {
                if (shard_names.find(key) == shard_names.end()) return {};
            }
        }
        physical_names = std::move(wanted);
    } else {
        if (!read_safetensors_header_names(root / "model.safetensors", physical_names)) {
            return {};
        }
    }

    std::unordered_set<std::string> out;
    if (!payloads.empty()) {
        for (const auto& [logical, refs] : payloads) {
            bool all_present = true;
            for (const auto& ref : refs) {
                if (physical_names.find(ref) == physical_names.end()) {
                    all_present = false;
                    break;
                }
            }
            if (!all_present) return {};
            out.insert(logical);
        }
        return out;
    }
    for (const auto& name : physical_names) {
        if (name.starts_with("mtp.")) out.insert(name);
    }
    return out;
}

bool checkpoint_has_embedded_mtp(const std::string& model_dir, ModelClass family,
                                 const nlohmann::json& text) {
    const auto names = checkpoint_mtp_names(model_dir);
    if (names.empty()) return false;
    auto present = [&](const std::string& name) {
        if (names.contains(name)) return true;
        if (!name.ends_with(".weight")) return false;
        const std::string prefix = name.substr(0, name.size() - 7u);
        if (names.contains(prefix + ".int8_w32")) {
            return names.contains(prefix + ".int8_w32_scales");
        }
        return names.contains(prefix + ".trellis") && names.contains(prefix + ".suh") &&
               names.contains(prefix + ".svh") && names.contains(prefix + ".mul1");
    };
    if (family == ModelClass::Qwen4Exp || family == ModelClass::Qwen4Moe) {
        const auto experts = text.find("num_experts");
        if (experts == text.end() || !experts->is_number_unsigned()) return false;
        const auto count = experts->get<std::uint64_t>();
        if (count == 0u || count > names.size() / 3u) return false;
        const auto required = qwen4::mtp_names(static_cast<std::uint32_t>(count));
        return std::all_of(required.begin(), required.end(), present);
    }
    auto required = qwen35::hf_layer_body_names("mtp.layers.0.", false);
    required.insert(required.end(), {"mtp.fc.weight", "mtp.norm.weight",
        "mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_embedding.weight"});
    for (const auto& name : names) {
        if (name.starts_with("mtp.layers.") && !name.starts_with("mtp.layers.0.")) return false;
    }
    required.insert(required.end(), {"mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight", "mtp.layers.0.mlp.down_proj.weight"});
    return std::all_of(required.begin(), required.end(), present);
}

using ParallelEncoding = quantization::manifest::QuantizedEncoding;

Result<ParallelEncoding> parallel_encoding(const std::string& model_dir, bool moe) {
    namespace qqm = quantization::manifest;
    namespace qqb = quantization::bundle;
    const auto path = std::filesystem::path(model_dir) / qqm::kQuantizedMetadataFile;
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) {
        std::ifstream file(path);
        if (!file) return Status::invalid_argument("cannot read shelf_quantization.json", __FILE__, __LINE__);
        auto parsed = qqm::parse_quantized_manifest(std::string(std::istreambuf_iterator<char>(file), {}));
        if (!parsed.ok()) return parsed.status();
        const auto& manifest = parsed.value();
        const std::string suffix = moe ? ".mlp.experts.0.gate_proj.weight" : ".mlp.down_proj.weight";
        std::string name = "model.language_model.layers.0" + suffix;
        for (int i = 0; i < 8 && manifest.aliases.contains(name); ++i)
            name = manifest.aliases.at(name);
        if (auto it = manifest.tensors.find(name); it != manifest.tensors.end())
            return it->second.encoding;
        for (const auto& [key, meta] : manifest.tensors) {
            if (key.find(moe ? ".mlp.experts." : ".mlp.down_proj.") != std::string::npos)
                return meta.encoding;
        }
        return Status::unsupported("cannot determine FFN encoding from shelf_quantization.json",
                                   __FILE__, __LINE__);
    }
    if (ec) return Status::invalid_argument(ec.message().c_str(), __FILE__, __LINE__);
    auto has_quant = qqb::has_hf_quantization_config(model_dir);
    if (!has_quant.ok()) return has_quant.status();
    if (!has_quant.value()) return ParallelEncoding::Bf16;
    auto method = qqb::detect_hf_quant_method(model_dir);
    if (!method.ok()) return method.status();
    switch (method.value()) {
        case qqb::HfQuantMethod::Exl3: return ParallelEncoding::Exl3;
        case qqb::HfQuantMethod::QuarkMxfp4: return ParallelEncoding::Mxfp4;
        case qqb::HfQuantMethod::Fp8: return ParallelEncoding::Fp8;
        default: return ParallelEncoding::Bf16;
    }
}

template <typename Config>
bool hybrid_heads_divisible(const Config& tc,
                            std::uint32_t degree,
                            bool allow_kv_replication) {
    if (degree == 0u || tc.num_attention_heads == 0u || tc.num_key_value_heads == 0u ||
        tc.linear_num_key_heads == 0u || tc.linear_num_value_heads == 0u)
        return false;
    const bool kv_ok = tc.num_key_value_heads % degree == 0u ||
        (allow_kv_replication && degree % tc.num_key_value_heads == 0u);
    return kv_ok && tc.num_attention_heads % degree == 0u &&
           tc.linear_num_key_heads % degree == 0u && tc.linear_num_value_heads % degree == 0u;
}

Status unsupported_auto_device_count(std::uint32_t device_count) {
    const std::string msg =
        "automatic multi-GPU selection requires a power-of-two GPU count (got " +
        std::to_string(device_count) +
        "); pass 1, 2, 4, 8, ... --device entries or specify --tensor-parallel explicitly";
    return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
}

std::uint32_t resolve_moe_host_experts(const ModelLoadConfig& config) noexcept {
    if (config.moe_host_experts != 0u) return config.moe_host_experts;
    return core::process_runtime_tuning().moe_host_experts;
}

bool resolve_moe_cpu(const ModelLoadConfig& config) noexcept {
    return config.moe_cpu_hybrid || core::process_runtime_tuning().moe_cpu;
}

std::optional<bool> resolve_lm_head_int8(const ModelLoadConfig& config) noexcept {
    return config.lm_head_int8_w32;
}

std::vector<state::StateSpec> make_dense_kv_state_specs(std::size_t num_layers) {
    std::vector<state::StateSpec> specs;
    if (num_layers > 0u) {
        state::StateSpec kv;
        kv.state_id = state::kStateIdKvCache;
        kv.debug_name = "kv_cache";
        kv.trait = state::StateTrait::PagedToken;
        kv.num_layers = static_cast<std::uint32_t>(num_layers);
        kv.participates_in_prefix_cache = true;
        kv.participates_in_spec_rollback = false;
        kv.participates_in_kv_banker = true;
        specs.push_back(std::move(kv));
    }
    return specs;
}

inline state::GdnStatePoolLayout make_family_gdn_state_layout(
    const shelf::qwen35::Qwen35TextConfig& tc) {
    return shelf::qwen35::make_qwen35_gdn_state_layout(tc);
}

inline state::GdnStatePoolLayout make_family_gdn_state_layout(
    const shelf::qwen4::Qwen4TextConfig& tc) {
    return shelf::qwen4::make_gdn_state_layout(tc);
}

inline state::GdnStatePoolLayout make_family_gdn_state_layout_local(
    const shelf::qwen35::Qwen35TextConfig& tc,
    std::uint32_t gdn_layers,
    std::uint32_t local_kh,
    std::uint32_t local_vh) {
    return shelf::qwen35::make_qwen35_gdn_state_layout_local(tc, gdn_layers, local_kh, local_vh);
}

inline state::GdnStatePoolLayout make_family_gdn_state_layout_local(
    const shelf::qwen4::Qwen4TextConfig& tc,
    std::uint32_t gdn_layers,
    std::uint32_t local_kh,
    std::uint32_t local_vh) {
    return shelf::qwen4::make_gdn_state_layout_local(tc, gdn_layers, local_kh, local_vh);
}

template <typename Config>
ModelRuntimeInfo make_hybrid_runtime_info(
    const Config& tc,
    const ModelCapabilities& caps) noexcept {
    const auto topo = count_layer_topology(tc);
    ModelRuntimeInfo info{};
    info.vocab_size = static_cast<std::uint32_t>(tc.vocab_size);
    info.hidden_size = static_cast<std::uint32_t>(tc.hidden_size);
    info.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
    info.num_full_attention_layers = static_cast<std::uint32_t>(topo.attention_layers);
    info.num_attention_heads = static_cast<std::uint32_t>(tc.num_attention_heads);
    info.num_kv_heads = static_cast<std::uint32_t>(tc.num_key_value_heads);
    info.head_dim = static_cast<std::uint32_t>(tc.attention_head_dim);
    info.stop_tokens = tc.stop_tokens;
    info.supports_prefix_cache = caps.supports_prefix_cache;
    info.has_recurrent_state = topo.gdn_layers > 0u;
    return info;
}

template <typename Config>
ModelInfo make_hybrid_model_info(
    const Config& tc,
    const ModelCapabilities& caps) {
    ModelInfo info;
    const auto gdn_layout = make_family_gdn_state_layout(tc);
    const auto topology = count_layer_topology(tc);
    info.family_name = caps.display_name;
    info.hidden_size = tc.hidden_size;
    info.num_hidden_layers = tc.num_hidden_layers;
    info.num_attention_heads = tc.num_attention_heads;
    info.num_key_value_heads = tc.num_key_value_heads;
    info.attention_head_dim = tc.attention_head_dim;
    info.linear_num_key_heads = tc.linear_num_key_heads;
    info.vocab_size = tc.vocab_size;
    info.gdn_layers = gdn_layout.num_gdn_states;
    info.attention_layers = topology.attention_layers;
    info.gdn_num_value_heads = gdn_layout.num_v_heads;
    info.gdn_key_head_dim = gdn_layout.head_k;
    info.gdn_value_head_dim = gdn_layout.head_v;
    info.gdn_conv_dim = gdn_layout.conv_dim;
    info.gdn_conv_history = gdn_layout.conv_history;
    return info;
}

ModelInfo make_dense_model_info(
    const ModelRuntimeInfo& rt,
    const ModelCapabilities& caps) {
    ModelInfo info;
    info.family_name = caps.display_name;
    info.hidden_size = rt.hidden_size;
    info.num_hidden_layers = rt.num_layers;
    info.num_attention_heads = rt.num_attention_heads;
    info.num_key_value_heads = rt.num_kv_heads;
    info.attention_head_dim = rt.head_dim;
    info.vocab_size = rt.vocab_size;
    info.attention_layers = rt.num_full_attention_layers;
    return info;
}

template <typename Config>
state::GdnStatePoolLayout make_hybrid_gdn_layout_for_loop(
    const Config& tc,
    std::uint32_t eff_gdn_layers,
    std::uint32_t loop_depth) noexcept {
    if (eff_gdn_layers == 0u) return {};
    if (loop_depth > 1u) {
        return make_family_gdn_state_layout_local(
            tc, eff_gdn_layers,
            static_cast<std::uint32_t>(tc.linear_num_key_heads),
            static_cast<std::uint32_t>(tc.linear_num_value_heads));
    }
    return make_family_gdn_state_layout(tc);
}

template <typename Config>
std::vector<state::StateSpec> make_hybrid_state_specs(
    const Config& tc) {
    std::vector<state::StateSpec> specs;
    const auto topo = count_layer_topology(tc);
    if (topo.attention_layers > 0u) {
        state::StateSpec kv;
        kv.state_id = state::kStateIdKvCache;
        kv.debug_name = "kv_cache";
        kv.trait = state::StateTrait::PagedToken;
        kv.num_layers = static_cast<std::uint32_t>(topo.attention_layers);
        kv.participates_in_prefix_cache = true;
        kv.participates_in_spec_rollback = false;
        kv.participates_in_kv_banker = true;
        specs.push_back(std::move(kv));
    }
    const auto gdn_layout = make_family_gdn_state_layout(tc);
    if (gdn_layout.num_gdn_states > 0u) {
        state::StateSpec gdn;
        gdn.state_id = state::kStateIdGdn;
        gdn.debug_name = "gdn_state";
        gdn.trait = state::StateTrait::FixedSlotRecurrent;
        gdn.num_layers = gdn_layout.num_gdn_states;
        gdn.participates_in_prefix_cache = true;
        gdn.participates_in_spec_rollback = true;
        gdn.participates_in_kv_banker = false;
        specs.push_back(std::move(gdn));
    }
    return specs;
}

std::vector<state::StateSpec> make_qwen4_state_specs(
    const shelf::qwen4::Qwen4TextConfig& tc, std::uint32_t max_seq_len) {
    auto specs = make_hybrid_state_specs(tc);
    const auto layouts = shelf::qwen4::qwen4_state_pool_layouts(
        tc, max_seq_len == 0u ? 1u : max_seq_len + 1u);
    if (layouts.uses_qsa) {
        state::StateSpec qsa;
        qsa.state_id = state::kStateIdQsaKey;
        qsa.debug_name = "qsa_key_cache";
        qsa.trait = state::StateTrait::PagedToken;
        qsa.num_layers = layouts.qsa.num_qsa_states;
        qsa.participates_in_prefix_cache = true;
        qsa.participates_in_spec_rollback = true;
        qsa.participates_in_kv_banker = false;
        specs.push_back(std::move(qsa));
    }
    if (layouts.uses_ple_conv) {
        state::StateSpec ple;
        ple.state_id = state::kStateIdPleConv;
        ple.debug_name = "ple_conv_state";
        ple.trait = state::StateTrait::FixedSlotRecurrent;
        ple.num_layers = layouts.ple_conv.num_ple_states;
        ple.participates_in_prefix_cache = true;
        ple.participates_in_spec_rollback = true;
        ple.participates_in_kv_banker = false;
        specs.push_back(std::move(ple));
    }
    return specs;
}

template <typename Config>
std::uint32_t compute_effective_attention_layers(
    const Config& tc,
    std::uint32_t loop_depth,
    std::uint32_t core_start,
    std::uint32_t core_end) noexcept {
    std::uint32_t base = static_cast<std::uint32_t>(
        count_layer_topology(tc).attention_layers);
    if (loop_depth <= 1u || core_end <= core_start || core_end > tc.num_hidden_layers) {
        return base;
    }
    const std::uint32_t extra = loop_depth - 1u;
    for (std::uint32_t l = core_start; l < core_end; ++l) {
        if (!layer_is_gdn(tc, l)) base += extra;
    }
    return base;
}

template <typename Config>
std::uint32_t compute_effective_gdn_layers(
    const Config& tc,
    std::uint32_t loop_depth,
    std::uint32_t core_start,
    std::uint32_t core_end) noexcept {
    std::uint32_t base = static_cast<std::uint32_t>(
        count_layer_topology(tc).gdn_layers);
    if (loop_depth <= 1u || core_end <= core_start || core_end > tc.num_hidden_layers) {
        return base;
    }
    const std::uint32_t extra = loop_depth - 1u;
    for (std::uint32_t l = core_start; l < core_end; ++l) {
        if (layer_is_gdn(tc, l)) base += extra;
    }
    return base;
}

void merge_workspace_req(std::vector<weights::FormatWorkspaceRequirement>& out,
                         const weights::MatrixWeight& w,
                         std::uint32_t max_batch_rows) {
    if (w.rows == 0u || w.cols == 0u) return;
    const auto req = weights::WeightStore::workspace_requirement(w, max_batch_rows);
    for (auto& existing : out) {
        if (existing.format == req.format) {
            existing.max_k = std::max(existing.max_k, req.max_k);
            existing.max_n = std::max(existing.max_n, req.max_n);
            existing.staging_bytes = std::max(existing.staging_bytes, req.staging_bytes);
            existing.accum_bytes = std::max(existing.accum_bytes, req.accum_bytes);
            return;
        }
    }
    out.push_back(req);
}

ModelCapabilities make_qwen35_dense_capabilities(bool tie_word_embeddings) {
    ModelCapabilities caps;
    caps.family_id = "qwen35_dense";
    caps.display_name = "dense";
    caps.parallel.supports_tp = true;
    caps.parallel.preferred_tp_combine = runtime::TpCombineBackend::StreamSignal;
    caps.spec.supports_dflash2 = true;
    caps.spec.dflash2_requires_host_token_ids = false;
    caps.spec.dflash2_supports_private_weights = true;
    caps.spec.dflash2_max_drafts = 0u;
    caps.spec.supports_embedded_drafter = true;
    caps.supports_prefix_cache = true;
    caps.supports_looped_adapter = true;
    caps.supports_rotg4_kv = true;
    caps.allow_rope_override = true;
    caps.embed_tensor_name = "model.language_model.embed_tokens.weight";
    caps.lm_head_tensor_name = "model.language_model.lm_head.weight";
    caps.tie_word_embeddings = tie_word_embeddings;
    return caps;
}

ModelCapabilities make_qwen4_capabilities(const shelf::qwen4::Qwen4TextConfig& tc,
                                          bool is_qwen4_moe_fp8) {
    ModelCapabilities caps;
    caps.family_id = "qwen4";
    caps.display_name = "moe";
    caps.parallel.supports_tp = true;
    caps.parallel.preferred_tp_combine = is_qwen4_moe_fp8
        ? runtime::TpCombineBackend::Event
        : runtime::TpCombineBackend::StreamSignal;
    caps.spec.supports_dflash2 = true;
    caps.spec.dflash2_requires_host_token_ids = false;
    caps.spec.dflash2_supports_private_weights = false;
    caps.spec.dflash2_max_drafts = is_qwen4_moe_fp8 ? 0u : 6u;
    caps.spec.supports_embedded_drafter = true;
    caps.spec.default_mtp_drafts = tc.mtp_num_hidden_layers == 1u ? 2u : 7u;
    caps.spec.embedded_drafter_hidden_width =
        static_cast<std::uint32_t>(tc.hc_count * tc.hidden_size);
    caps.spec.embedded_drafter_per_rank = true;
    caps.supports_prefix_cache = true;
    caps.supports_looped_adapter = !is_qwen4_moe_fp8;
    caps.supports_rotg4_kv = true;
    caps.allow_rope_override = true;
    caps.embed_tensor_name = "model.language_model.embed_tokens.weight";
    caps.lm_head_tensor_name = "model.language_model.lm_head.weight";
    caps.tie_word_embeddings = tc.tie_word_embeddings;
    return caps;
}

ModelCapabilities make_plamo3_capabilities() {
    ModelCapabilities caps;
    caps.family_id = "plamo3";
    caps.display_name = "plamo3";
    caps.parallel.supports_tp = false;
    caps.spec.supports_dflash2 = false;
    caps.spec.supports_embedded_drafter = false;
    caps.supports_prefix_cache = true;
    caps.supports_looped_adapter = false;
    caps.supports_rotg4_kv = false;
    caps.max_context_limit = 2048u;
    caps.fixed_auto_context = true;
    caps.allow_rope_override = false;
    caps.embed_tensor_name = "model.embed_tokens.weight";
    caps.lm_head_tensor_name = "lm_head.weight";
    caps.tie_word_embeddings = false;
    return caps;
}

ModelCapabilities make_hunyuan_dense_capabilities(const shelf::hunyuan_dense::Config& cfg) {
    ModelCapabilities caps;
    caps.family_id = "hunyuan_v1_dense";
    caps.display_name = "hunyuan_v1_dense";
    caps.parallel.supports_tp = false;
    caps.spec.supports_dflash2 = false;
    caps.spec.supports_embedded_drafter = false;
    caps.supports_prefix_cache = true;
    caps.supports_looped_adapter = false;
    caps.supports_rotg4_kv = false;
    caps.max_context_limit = static_cast<std::uint32_t>(cfg.max_position_embeddings);
    caps.allow_rope_override = true;
    caps.embed_tensor_name = "model.embed_tokens.weight";
    caps.lm_head_tensor_name = "lm_head.weight";
    caps.tie_word_embeddings = cfg.tie_word_embeddings;
    return caps;
}

ModelCapabilities make_muse_glimmer_capabilities(const shelf::muse_glimmer::Config& cfg) {
    ModelCapabilities caps;
    caps.family_id = "muse_glimmer";
    caps.display_name = "muse_glimmer";
    caps.parallel.supports_tp = false;
    caps.spec.supports_dflash2 = true;
    caps.spec.dflash2_requires_host_token_ids = false;
    caps.spec.dflash2_supports_private_weights = false;
    caps.spec.dflash2_max_drafts = 15u;
    caps.spec.supports_embedded_drafter = false;
    caps.supports_prefix_cache = true;
    caps.supports_looped_adapter = false;
    caps.supports_rotg4_kv = cfg.head_dim == 0u ||
        kernel::rotg4_head_dim_supported(static_cast<std::uint32_t>(cfg.head_dim));
    caps.default_rotg4_kv_dtype = "rotg4:k5v4";
    caps.max_context_limit = static_cast<std::uint32_t>(cfg.max_position_embeddings);
    caps.allow_rope_override = false;
    caps.embed_tensor_name = cfg.tensor_prefix + "embed_tokens.weight";
    caps.lm_head_tensor_name = "lm_head.weight";
    caps.tie_word_embeddings = cfg.tie_word_embeddings;
    caps.output_multiplier = static_cast<float>(cfg.output_multiplier);
    caps.final_logit_softcapping = static_cast<float>(cfg.final_logit_softcapping);
    return caps;
}

class Qwen35DenseInstance final : public IModelInstance {
public:
    explicit Qwen35DenseInstance(std::unique_ptr<shelf::qwen35::Qwen35Model> owned)
        : owned_(std::move(owned)),
          model_(owned_.get()),
          caps_(make_qwen35_dense_capabilities(model_->text_config().tie_word_embeddings)) {
        init_geometry();
    }

    explicit Qwen35DenseInstance(const shelf::qwen35::Qwen35Model& borrowed)
        : model_(&borrowed),
          caps_(make_qwen35_dense_capabilities(model_->text_config().tie_word_embeddings)) {
        init_geometry();
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const runtime::ModelGeometry& geometry() const noexcept override { return geometry_; }
    ModelFamily family() const noexcept override { return ModelFamily::Dense; }
    bool runs_grouped_experts() const noexcept override { return false; }
    const ModelRuntimeInfo& runtime_info() const noexcept override { return runtime_info_; }
    ModelInfo model_info() const override {
        ModelInfo info = make_hybrid_model_info(model_->text_config(), caps_);
        info.has_intermediate_size = true;
        info.intermediate_size = model_->text_config().ffn.intermediate_size;
        return info;
    }
    state::GdnStatePoolLayout gdn_state_layout(std::uint32_t loop_depth) const noexcept override {
        return make_hybrid_gdn_layout_for_loop(
            model_->text_config(), effective_gdn_layers(loop_depth), loop_depth);
    }

    std::vector<state::StateSpec> state_specs(std::uint32_t) const override {
        return make_hybrid_state_specs(model_->text_config());
    }

    ModelMemoryReport memory_report() const noexcept override {
        ModelMemoryReport r;
        r.host_pinned_embedding_bytes = model_->weights().pinned_host.used();
        return r;
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        return shelf::qwen35::exl3_linear_shape(model_->weights());
    }

    std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const override {
        std::vector<weights::FormatWorkspaceRequirement> out;
        merge_workspace_req(out, model_->weights().lm_head, max_batch_rows);
        for (const auto& l : model_->weights().layers) {
            merge_workspace_req(out, l.ffn.gate, max_batch_rows);
            merge_workspace_req(out, l.ffn.up, max_batch_rows);
            merge_workspace_req(out, l.ffn.down, max_batch_rows);
            if (l.is_gdn) {
                merge_workspace_req(out, l.attn_in_proj_qkv, max_batch_rows);
                merge_workspace_req(out, l.attn_out_proj, max_batch_rows);
            } else {
                merge_workspace_req(out, l.attn_q_proj, max_batch_rows);
                merge_workspace_req(out, l.attn_o_proj, max_batch_rows);
            }
        }
        return out;
    }

    Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const override {
        runtime::ExecutorConfig resolved = config;
        resolved.exl3_linear_shape = exl3_linear_shape();
        return shelf::qwen35::build_model_definition(*model_, resolved);
    }

    const weights::MatrixWeight& embed_tokens() const noexcept override {
        return model_->weights().embed_tokens;
    }
    const weights::MatrixWeight& lm_head() const noexcept override {
        return model_->weights().lm_head;
    }

    bool has_mtp_block() const noexcept override {
        return model_->weights().mtp.present;
    }

    Result<runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const runtime::mtp::MtpDrafterConfig& options,
        const weights::MatrixWeight* lm_head_override) const override {
        if (!has_mtp_block()) {
            return Status::unsupported(
                "the loaded model has no MTP block: load it with the MTP option",
                __FILE__, __LINE__);
        }
        runtime::mtp::MtpDrafterInput input;
        input.geometry = make_mtp_draft_geometry(model_->text_config());
        input.embed_tokens = &model_->weights().embed_tokens;
        input.token_row_intermediate = model_->text_config().ffn.intermediate_size;
        auto direct_mtp = shelf::qwen35::build_qwen35_mtp_direct_forward(
            model_->text_config(), model_->weights(), options.rope_profile, lm_head_override,
            options.max_batch_rows != 0u ? options.max_batch_rows : 64u,
            options.verify_drafts() + 2u);
        if (!direct_mtp.ok()) return direct_mtp.status();
        auto built_mtp = direct_mtp.release();
        input.lowered.weights = std::move(built_mtp.weights);
        input.lowered.parameters = std::move(built_mtp.parameters);
        input.direct_forward = std::move(built_mtp.hooks);
        return input;
    }

    std::size_t mtp_drafter_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options) const override {
        if (!has_mtp_block()) return 0u;
        const auto draft_geometry =
            make_mtp_draft_geometry(model_->text_config());
        const auto target_gdn = shelf::qwen35::make_qwen35_gdn_state_layout(model_->text_config());
        const bool exl3_ws = shelf::qwen35::uses_exl3_linear(model_->weights());
        return runtime::mtp::mtp_drafter_reserve_bytes(
            draft_geometry, options, model_->text_config().ffn.intermediate_size,
            0u, exl3_ws, shelf::weights::Exl3LinearShape{}, &target_gdn, 0u, false, 0u);
    }

    std::size_t mtp_spec_batch_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options,
        std::size_t max_requests) const override {
        if (!has_mtp_block()) return 0u;
        const auto requests = static_cast<std::uint32_t>(max_requests);
        const auto spec_rows = runtime::mtp::mtp_spec_rows(requests, options.num_drafts, options.copy_drafts);
        runtime::mtp::MtpDrafterConfig per_request = options;
        per_request.allocate_spec_buffers = false;
        const auto draft_geometry =
            make_mtp_draft_geometry(model_->text_config());
        const auto target_gdn = shelf::qwen35::make_qwen35_gdn_state_layout(model_->text_config());
        const bool exl3_ws = shelf::qwen35::uses_exl3_linear(model_->weights());
        const std::size_t drafter = runtime::mtp::mtp_drafter_reserve_bytes(
            draft_geometry, per_request, model_->text_config().ffn.intermediate_size,
            0u, exl3_ws, shelf::weights::Exl3LinearShape{}, &target_gdn);
        const std::size_t state =
            runtime::mtp::mtp_batch_rank_state_reserve_bytes(target_gdn, spec_rows);
        return drafter * max_requests + state;
    }

    Status load_looped_adapter(
        const std::string& adapter_path,
        const std::string& model_dir,
        std::uint32_t loop_depth,
        gpu::GpuArena& arena,
        hipStream_t stream) override {
        if (owned_ == nullptr) {
            return Status::unsupported("cannot attach looped adapter to borrowed model",
                                       __FILE__, __LINE__);
        }
        auto res = shelf::qwen35::load_looped_adapter_weights(
            adapter_path, owned_->text_config(), model_dir, loop_depth, arena, stream);
        if (!res.ok()) return res.status();
        auto ptr = std::make_shared<shelf::qwen35::LoopedAdapterWeights>(res.release());
        owned_->set_looped_adapter(std::move(ptr));
        return Status::make_ok();
    }

    bool has_looped_adapter() const noexcept override {
        return model_->looped_adapter() != nullptr;
    }

    std::uint32_t effective_attention_layers(std::uint32_t loop_depth) const noexcept override {
        const auto* la = model_->looped_adapter();
        return compute_effective_attention_layers(
            model_->text_config(), loop_depth,
            la != nullptr ? la->meta.core_start : 0u,
            la != nullptr ? la->meta.core_end : 0u);
    }

    std::uint32_t effective_gdn_layers(std::uint32_t loop_depth) const noexcept override {
        const auto* la = model_->looped_adapter();
        return compute_effective_gdn_layers(
            model_->text_config(), loop_depth,
            la != nullptr ? la->meta.core_start : 0u,
            la != nullptr ? la->meta.core_end : 0u);
    }

    const shelf::qwen35::Qwen35Model* dense_model() const noexcept override { return model_; }
    const shelf::qwen35::LoopedAdapterWeights* looped_adapter() const noexcept override {
        return model_->looped_adapter();
    }

private:
    void init_geometry() {
        const auto& tc = model_->text_config();
        geometry_.hidden_size = tc.hidden_size;
        geometry_.vocab_size = tc.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
        runtime_info_ = make_hybrid_runtime_info(tc, caps_);
    }

    std::unique_ptr<shelf::qwen35::Qwen35Model> owned_;
    const shelf::qwen35::Qwen35Model* model_ = nullptr;
    ModelCapabilities caps_{};
    runtime::ModelGeometry geometry_{};
    ModelRuntimeInfo runtime_info_{};
};

void note_qwen4_head_override(const weights::MatrixWeight* lm_head,
                              weights::Exl3LinearShape& shape) {
    if (lm_head == nullptr || lm_head->format() != quantization::WeightFormat::Exl3Mul24) {
        return;
    }
    const std::size_t k = lm_head->k_padded > lm_head->cols ? lm_head->k_padded : lm_head->cols;
    if (k > shape.max_k) shape.max_k = k;
    const std::size_t accum = static_cast<std::size_t>(lm_head->rows) * sizeof(float) * 32u;
    if (accum > shape.max_int8_decode_accum_bytes) shape.max_int8_decode_accum_bytes = accum;
    weights::note_exl3_int8_decode_accum(*lm_head, shape);
}

void note_qwen4_sharded_head_reserve(const weights::MatrixWeight& lm_head,
                                     const shelf::qwen4::Qwen4TextConfig& text,
                                     weights::Exl3LinearShape& shape) {
    if (lm_head.format() != quantization::WeightFormat::Exl3Mul24 || !lm_head.partition.has_value()) {
        return;
    }
    const std::size_t accum = static_cast<std::size_t>(text.vocab_size) * sizeof(float) * 32u;
    if (accum > shape.max_int8_decode_accum_bytes) shape.max_int8_decode_accum_bytes = accum;
}

std::size_t qwen4_extra_spec_bytes(const shelf::qwen4::Qwen4TextConfig& tc,
                                   const runtime::mtp::MtpDrafterConfig& options) {
    if (!options.allocate_spec_buffers || options.serial_verify) return 0u;
    return shelf::qwen4::qwen4_spec_state_extra_bytes(
        tc, options.max_seq_len + 1u, static_cast<std::size_t>(options.verify_drafts()) + 1u);
}

class Qwen4ExpInstance final : public IModelInstance {
public:
    Qwen4ExpInstance(std::unique_ptr<shelf::qwen4::exp::Qwen4ExpModel> owned,
                     std::shared_ptr<shelf::moe::ExpertCache> cache)
        : owned_(std::move(owned)),
          model_(owned_.get()),
          moe_cache_(std::move(cache)),
          caps_(make_qwen4_capabilities(model_->text_config(), false)) {
        init_geometry();
    }

    explicit Qwen4ExpInstance(const shelf::qwen4::exp::Qwen4ExpModel& borrowed)
        : model_(&borrowed),
          caps_(make_qwen4_capabilities(model_->text_config(), false)) {
        init_geometry();
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const runtime::ModelGeometry& geometry() const noexcept override { return geometry_; }
    ModelFamily family() const noexcept override { return ModelFamily::Qwen4Exp; }
    bool runs_grouped_experts() const noexcept override { return true; }
    const ModelRuntimeInfo& runtime_info() const noexcept override { return runtime_info_; }
    ModelInfo model_info() const override {
        return make_hybrid_model_info(model_->text_config(), caps_);
    }
    state::GdnStatePoolLayout gdn_state_layout(std::uint32_t loop_depth) const noexcept override {
        return make_hybrid_gdn_layout_for_loop(
            model_->text_config(), effective_gdn_layers(loop_depth), loop_depth);
    }

    std::vector<state::StateSpec> state_specs(std::uint32_t max_seq_len) const override {
        return make_qwen4_state_specs(model_->text_config(), max_seq_len);
    }

    ModelMemoryReport memory_report() const noexcept override {
        ModelMemoryReport r;
        r.host_pinned_embedding_bytes = model_->weights().host_pinned_bytes();
        r.host_offload_expert_bytes = model_->weights().host_expert_bytes();
        if (const auto& table = model_->ple_table()) {
            r.host_pinned_table_bytes = table->host_bytes();
        }
        return r;
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        return shelf::qwen4::exp::exl3_linear_shape(model_->weights());
    }

    std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const override {
        std::vector<weights::FormatWorkspaceRequirement> out;
        merge_workspace_req(out, model_->weights().lm_head, max_batch_rows);
        return out;
    }

    Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const override {
        auto definition = shelf::qwen4::exp::build_qwen4exp_model_definition(*model_, config);
        if (!definition.ok() || moe_cache_ == nullptr) return definition;
        auto prev = std::move(definition.value().post_create);
        auto cache = moe_cache_;
        definition.value().post_create = [prev = std::move(prev),
                                          cache](runtime::Executor& ex) -> Status {
            if (prev) {
                Status st = prev(ex);
                if (!st.ok()) return st;
            }
            ex.after_batch = [cache](hipStream_t stream) {
                return cache->step(stream);
            };
            return Status::make_ok();
        };
        return definition;
    }

    const weights::MatrixWeight& embed_tokens() const noexcept override {
        return model_->weights().embed_tokens;
    }
    const weights::MatrixWeight& lm_head() const noexcept override {
        return model_->weights().lm_head;
    }

    bool has_mtp_block() const noexcept override {
        return model_->weights().mtp.present;
    }

    std::uint32_t mtp_token_hidden_width() const noexcept override {
        const auto& tc = model_->text_config();
        return static_cast<std::uint32_t>(tc.hc_count * tc.hidden_size);
    }

    Result<runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const runtime::mtp::MtpDrafterConfig& options,
        const weights::MatrixWeight* lm_head_override) const override {
        if (!has_mtp_block()) {
            return Status::unsupported(
                "the loaded model has no MTP block: load it with the MTP option",
                __FILE__, __LINE__);
        }
        runtime::mtp::MtpDrafterInput input;
        input.geometry = make_mtp_draft_geometry(model_->text_config());
        input.embed_tokens = &model_->weights().embed_tokens;
        const std::size_t rows = runtime::mtp::mtp_drafter_rows(options);
        input.token_row_intermediate = model_->text_config().ffn.shared_expert_intermediate_size;
        input.grouped_executor_bytes = shelf::qwen4::mtp_grouped_executor_bytes(
            model_->text_config(), rows, options.max_seq_len + 1u);
        shelf::qwen4::Qwen4DirectOptions direct_options;
        direct_options.max_context_tokens = options.max_seq_len + 1u;
        direct_options.rope_attention_factor = options.rope_profile.attention_factor;
        direct_options.max_batch_rows = static_cast<std::uint32_t>(std::max<std::size_t>(rows, 16u));
        direct_options.max_output_rows = static_cast<std::uint32_t>(std::max<std::size_t>(rows, 16u));
        auto built = shelf::qwen4::build_qwen4_mtp_direct_forward(
            model_->text_config(), model_->weights(), direct_options, lm_head_override);
        if (!built.ok()) return built.status();
        auto result = built.release();
        input.lowered.weights = std::move(result.weights);
        input.lowered.parameters = std::move(result.parameters);
        input.direct_forward = std::move(result.hooks);
        input.has_host_experts = model_->weights().host_expert_bytes() != 0u;
        input.exl3_linear_shape = shelf::qwen4::exp::mtp_exl3_linear_shape(model_->weights());
        input.async_verify = shelf::qwen4::mtp_async_verify_profile(model_->text_config());
        note_qwen4_head_override(lm_head_override, input.exl3_linear_shape);
        input.hidden_width = mtp_token_hidden_width();
        input.wide_hidden = true;
        input.batch_backend = shelf::qwen4::mcu_batch_mtp_backend();
        input.coarse_lm_head = lm_head_override ? lm_head_override : &model_->weights().lm_head;
        return input;
    }

    std::size_t mtp_drafter_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options) const override {
        if (!has_mtp_block()) return 0u;
        const std::size_t rows =
            runtime::padded_row_count(runtime::mtp::mtp_drafter_rows(options));
        const std::size_t grouped = shelf::qwen4::mtp_grouped_executor_bytes(
            model_->text_config(), rows, options.max_seq_len + 1u);
        auto shape = shelf::qwen4::exp::mtp_exl3_linear_shape(model_->weights());
        note_qwen4_sharded_head_reserve(model_->weights().lm_head, model_->text_config(), shape);
        const auto draft_geometry =
            make_mtp_draft_geometry(model_->text_config());
        const auto target_gdn = shelf::qwen4::make_gdn_state_layout(model_->text_config());
        return runtime::mtp::mtp_drafter_reserve_bytes(
            draft_geometry, options, model_->text_config().ffn.shared_expert_intermediate_size,
            grouped, true, shape, &target_gdn, mtp_token_hidden_width(), true,
            qwen4_extra_spec_bytes(model_->text_config(), options));
    }

    std::size_t mtp_spec_batch_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options,
        std::size_t max_requests) const override {
        if (!has_mtp_block()) return 0u;
        const auto requests = static_cast<std::uint32_t>(max_requests);
        const auto spec_rows = runtime::mtp::mtp_spec_rows(requests, options.num_drafts, options.copy_drafts);
        const std::size_t rows = std::max(options.max_batch_rows, runtime::mtp::mtp_spec_rows(requests, options.verify_drafts()));
        const std::size_t grouped = shelf::qwen4::mtp_grouped_executor_bytes(
            model_->text_config(), rows, options.max_seq_len + 1u);
        const auto shape = shelf::qwen4::exp::mtp_exl3_linear_shape(model_->weights());
        runtime::mtp::MtpDrafterConfig per_request = options;
        per_request.allocate_spec_buffers = false;
        const auto draft_geometry =
            make_mtp_draft_geometry(model_->text_config());
        const auto target_gdn = shelf::qwen4::make_gdn_state_layout(model_->text_config());
        const std::size_t shared = runtime::mtp::mtp_shared_draft_reserve_bytes(
            draft_geometry, per_request, model_->text_config().ffn.shared_expert_intermediate_size,
            grouped, true, shape, requests, mtp_token_hidden_width(), true);
        if (options.serial_verify) return shared;
        return shared + runtime::mtp::mtp_batch_rank_state_reserve_bytes(target_gdn, spec_rows) +
               shelf::qwen4::qwen4_spec_state_extra_bytes(
                   model_->text_config(), options.max_seq_len + 1u, spec_rows);
    }

    std::size_t mtp_spec_state_extra_bytes(
        std::uint32_t max_seq_len,
        std::size_t spec_rows) const noexcept override {
        return shelf::qwen4::qwen4_spec_state_extra_bytes(
            model_->text_config(), max_seq_len + 1u, spec_rows);
    }

    Status load_looped_adapter(
        const std::string& adapter_path,
        const std::string& model_dir,
        std::uint32_t loop_depth,
        gpu::GpuArena& arena,
        hipStream_t stream) override {
        if (owned_ == nullptr) {
            return Status::unsupported("cannot attach looped adapter to borrowed model",
                                       __FILE__, __LINE__);
        }
        auto res = shelf::qwen4::exp::load_looped_adapter_weights(
            adapter_path, owned_->text_config(), model_dir, loop_depth, arena, stream);
        if (!res.ok()) return res.status();
        auto ptr = std::make_shared<shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights>(res.release());
        owned_->set_looped_adapter(std::move(ptr));
        return Status::make_ok();
    }

    bool has_looped_adapter() const noexcept override {
        return model_->looped_adapter() != nullptr;
    }

    float resolve_loop_cd_alpha(
        std::uint32_t loop_depth,
        runtime::LoopGateMode gate,
        float requested_alpha) const noexcept override {
        if (loop_depth < 2u || gate == runtime::LoopGateMode::Off) return 0.0f;
        if (requested_alpha < 0.0f) {
            if (const auto* la = model_->looped_adapter(); la != nullptr) {
                return la->meta.loop_cd_omega;
            }
        }
        return runtime::resolve_effective_loop_cd_alpha(loop_depth, gate, requested_alpha);
    }

    std::uint32_t effective_attention_layers(std::uint32_t loop_depth) const noexcept override {
        const auto* la = model_->looped_adapter();
        return compute_effective_attention_layers(
            model_->text_config(), loop_depth,
            la != nullptr ? la->meta.core_start : 0u,
            la != nullptr ? la->meta.core_end : 0u);
    }

    std::uint32_t effective_gdn_layers(std::uint32_t loop_depth) const noexcept override {
        const auto* la = model_->looped_adapter();
        return compute_effective_gdn_layers(
            model_->text_config(), loop_depth,
            la != nullptr ? la->meta.core_start : 0u,
            la != nullptr ? la->meta.core_end : 0u);
    }

    const shelf::qwen4::exp::Qwen4ExpModel* qwen4exp_model() const noexcept override {
        return model_;
    }
    const shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights*
    qwen4exp_looped_adapter() const noexcept override {
        return model_->looped_adapter();
    }

private:
    void init_geometry() {
        const auto& tc = model_->text_config();
        geometry_.hidden_size = tc.hidden_size;
        geometry_.vocab_size = tc.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
        runtime_info_ = make_hybrid_runtime_info(tc, caps_);
    }

    std::unique_ptr<shelf::qwen4::exp::Qwen4ExpModel> owned_;
    const shelf::qwen4::exp::Qwen4ExpModel* model_ = nullptr;
    std::shared_ptr<shelf::moe::ExpertCache> moe_cache_;
    ModelCapabilities caps_{};
    runtime::ModelGeometry geometry_{};
    ModelRuntimeInfo runtime_info_{};
};

class Qwen4MoeInstance final : public IModelInstance {
public:
    explicit Qwen4MoeInstance(std::unique_ptr<shelf::qwen4::moe::Qwen4MoeModel> owned)
        : owned_(std::move(owned)),
          model_(owned_.get()),
          caps_(make_qwen4_capabilities(model_->text_config(), true)) {
        init_geometry();
    }

    explicit Qwen4MoeInstance(const shelf::qwen4::moe::Qwen4MoeModel& borrowed)
        : model_(&borrowed),
          caps_(make_qwen4_capabilities(model_->text_config(), true)) {
        init_geometry();
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const runtime::ModelGeometry& geometry() const noexcept override { return geometry_; }
    ModelFamily family() const noexcept override { return ModelFamily::Qwen4Moe; }
    bool runs_grouped_experts() const noexcept override { return true; }
    const ModelRuntimeInfo& runtime_info() const noexcept override { return runtime_info_; }
    ModelInfo model_info() const override {
        return make_hybrid_model_info(model_->text_config(), caps_);
    }
    state::GdnStatePoolLayout gdn_state_layout(std::uint32_t loop_depth) const noexcept override {
        return make_hybrid_gdn_layout_for_loop(
            model_->text_config(), effective_gdn_layers(loop_depth), loop_depth);
    }

    std::vector<state::StateSpec> state_specs(std::uint32_t max_seq_len) const override {
        return make_qwen4_state_specs(model_->text_config(), max_seq_len);
    }

    ModelMemoryReport memory_report() const noexcept override {
        ModelMemoryReport r;
        r.host_pinned_embedding_bytes = model_->weights().host_pinned_bytes();
        if (const auto& table = model_->ple_table()) {
            r.host_pinned_table_bytes = table->host_bytes();
        }
        return r;
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override { return {}; }

    std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const override {
        std::vector<weights::FormatWorkspaceRequirement> out;
        merge_workspace_req(out, model_->weights().lm_head, max_batch_rows);
        return out;
    }

    Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const override {
        return shelf::qwen4::moe::build_model_definition(*model_, config);
    }

    const weights::MatrixWeight& embed_tokens() const noexcept override {
        return model_->weights().embed_tokens;
    }
    const weights::MatrixWeight& lm_head() const noexcept override {
        return model_->weights().lm_head;
    }

    bool has_mtp_block() const noexcept override {
        return model_->weights().mtp.present;
    }

    std::uint32_t mtp_token_hidden_width() const noexcept override {
        const auto& tc = model_->text_config();
        return static_cast<std::uint32_t>(tc.hc_count * tc.hidden_size);
    }

    Result<runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const runtime::mtp::MtpDrafterConfig& options,
        const weights::MatrixWeight* lm_head_override) const override {
        if (!has_mtp_block()) {
            return Status::unsupported(
                "the loaded model has no MTP block: load it with the MTP option",
                __FILE__, __LINE__);
        }
        runtime::mtp::MtpDrafterInput input;
        input.geometry = make_mtp_draft_geometry(model_->text_config());
        input.embed_tokens = &model_->weights().embed_tokens;
        const std::size_t rows = runtime::mtp::mtp_drafter_rows(options);
        input.token_row_intermediate = model_->text_config().ffn.shared_expert_intermediate_size;
        input.grouped_executor_bytes = shelf::qwen4::moe::mtp_grouped_executor_bytes(*model_, rows);
        shelf::qwen4::Qwen4DirectOptions direct_options;
        direct_options.max_context_tokens = options.max_seq_len + 1u;
        direct_options.rope_attention_factor = options.rope_profile.attention_factor;
        direct_options.max_batch_rows = static_cast<std::uint32_t>(std::max<std::size_t>(rows, 16u));
        direct_options.max_output_rows = static_cast<std::uint32_t>(std::max<std::size_t>(rows, 16u));
        auto built = shelf::qwen4::build_qwen4_mtp_direct_forward(
            model_->text_config(), model_->weights(), direct_options, lm_head_override);
        if (!built.ok()) return built.status();
        auto result = built.release();
        input.lowered.weights = std::move(result.weights);
        input.lowered.parameters = std::move(result.parameters);
        input.direct_forward = std::move(result.hooks);
        input.exl3_linear_shape = shelf::qwen4::moe::mtp_exl3_linear_shape(model_->weights());
        note_qwen4_head_override(lm_head_override, input.exl3_linear_shape);
        input.hidden_width = mtp_token_hidden_width();
        input.wide_hidden = true;
        input.batch_backend = shelf::qwen4::mcu_batch_mtp_backend();
        input.coarse_lm_head = lm_head_override ? lm_head_override : &model_->weights().lm_head;
        return input;
    }

    std::size_t mtp_drafter_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options) const override {
        if (!has_mtp_block()) return 0u;
        const std::size_t rows =
            runtime::padded_row_count(runtime::mtp::mtp_drafter_rows(options));
        const std::size_t grouped = shelf::qwen4::moe::mtp_grouped_executor_bytes(*model_, rows);
        auto shape = shelf::qwen4::moe::mtp_exl3_linear_shape(model_->weights());
        note_qwen4_sharded_head_reserve(model_->weights().lm_head, model_->text_config(), shape);
        const auto draft_geometry =
            make_mtp_draft_geometry(model_->text_config());
        const auto target_gdn = shelf::qwen4::make_gdn_state_layout(model_->text_config());
        return runtime::mtp::mtp_drafter_reserve_bytes(
            draft_geometry, options, model_->text_config().ffn.shared_expert_intermediate_size,
            grouped, false, shape, &target_gdn,
            mtp_token_hidden_width(), true,
            qwen4_extra_spec_bytes(model_->text_config(), options));
    }

    std::size_t mtp_spec_batch_reserve_bytes(
        const runtime::mtp::MtpDrafterConfig& options,
        std::size_t max_requests) const override {
        if (!has_mtp_block()) return 0u;
        const auto requests = static_cast<std::uint32_t>(max_requests);
        const auto spec_rows = runtime::mtp::mtp_spec_rows(requests, options.num_drafts, options.copy_drafts);
        const std::size_t rows = std::max(options.max_batch_rows, runtime::mtp::mtp_spec_rows(requests, options.verify_drafts()));
        const std::size_t grouped = shelf::qwen4::moe::mtp_grouped_executor_bytes(*model_, rows);
        const auto shape = shelf::qwen4::moe::mtp_exl3_linear_shape(model_->weights());
        runtime::mtp::MtpDrafterConfig per_request = options;
        per_request.allocate_spec_buffers = false;
        const auto draft_geometry =
            make_mtp_draft_geometry(model_->text_config());
        const auto target_gdn = shelf::qwen4::make_gdn_state_layout(model_->text_config());
        const std::size_t shared = runtime::mtp::mtp_shared_draft_reserve_bytes(
            draft_geometry, per_request, model_->text_config().ffn.shared_expert_intermediate_size,
            grouped, false, shape, requests, mtp_token_hidden_width(), true);
        if (options.serial_verify) return shared;
        return shared + runtime::mtp::mtp_batch_rank_state_reserve_bytes(target_gdn, spec_rows) +
               shelf::qwen4::qwen4_spec_state_extra_bytes(
                   model_->text_config(), options.max_seq_len + 1u, spec_rows);
    }

    std::size_t mtp_spec_state_extra_bytes(
        std::uint32_t max_seq_len,
        std::size_t spec_rows) const noexcept override {
        return shelf::qwen4::qwen4_spec_state_extra_bytes(
            model_->text_config(), max_seq_len + 1u, spec_rows);
    }

    std::uint32_t effective_attention_layers(std::uint32_t loop_depth) const noexcept override {
        return compute_effective_attention_layers(model_->text_config(), loop_depth, 0u, 0u);
    }

    std::uint32_t effective_gdn_layers(std::uint32_t loop_depth) const noexcept override {
        return compute_effective_gdn_layers(model_->text_config(), loop_depth, 0u, 0u);
    }

    const shelf::qwen4::moe::Qwen4MoeModel* qwen4moe_model() const noexcept override {
        return model_;
    }

private:
    void init_geometry() {
        const auto& tc = model_->text_config();
        geometry_.hidden_size = tc.hidden_size;
        geometry_.vocab_size = tc.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
        runtime_info_ = make_hybrid_runtime_info(tc, caps_);
    }

    std::unique_ptr<shelf::qwen4::moe::Qwen4MoeModel> owned_;
    const shelf::qwen4::moe::Qwen4MoeModel* model_ = nullptr;
    ModelCapabilities caps_{};
    runtime::ModelGeometry geometry_{};
    ModelRuntimeInfo runtime_info_{};
};

class Plamo3Instance final : public IModelInstance {
public:
    Plamo3Instance(shelf::plamo3::Config cfg, shelf::plamo3::ModelWeights weights)
        : config_(std::move(cfg)),
          weights_(std::move(weights)),
          caps_(make_plamo3_capabilities()) {
        runtime_info_.vocab_size = static_cast<std::uint32_t>(config_.vocab_size);
        runtime_info_.hidden_size = static_cast<std::uint32_t>(config_.hidden_size);
        runtime_info_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        runtime_info_.num_full_attention_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        runtime_info_.max_position_embeddings = static_cast<std::uint32_t>(config_.max_position_embeddings);
        runtime_info_.num_attention_heads = static_cast<std::uint32_t>(config_.num_attention_heads);
        runtime_info_.num_kv_heads = static_cast<std::uint32_t>(config_.num_key_value_heads);
        runtime_info_.head_dim = static_cast<std::uint32_t>(config_.head_dim);
        runtime_info_.stop_tokens = {1, 16};
        runtime_info_.supports_prefix_cache = caps_.supports_prefix_cache;
        runtime_info_.has_recurrent_state = false;
        geometry_.hidden_size = config_.hidden_size;
        geometry_.vocab_size = config_.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const runtime::ModelGeometry& geometry() const noexcept override { return geometry_; }
    ModelFamily family() const noexcept override { return ModelFamily::Plamo3; }
    bool runs_grouped_experts() const noexcept override { return false; }
    const ModelRuntimeInfo& runtime_info() const noexcept override { return runtime_info_; }
    ModelInfo model_info() const override { return make_dense_model_info(runtime_info_, caps_); }

    std::vector<state::StateSpec> state_specs(std::uint32_t) const override {
        return make_dense_kv_state_specs(config_.num_hidden_layers);
    }

    ModelMemoryReport memory_report() const noexcept override { return {}; }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        shelf::weights::Exl3LinearShape shape;
        shelf::weights::note_exl3_linear(weights_.lm_head, shape);
        for (const auto& layer : weights_.layers) {
            for (const auto* w : {&layer.qkv, &layer.q, &layer.k, &layer.v, &layer.o_proj,
                                  &layer.gate_up, &layer.gate, &layer.up, &layer.down}) {
                shelf::weights::note_exl3_linear(*w, shape);
            }
        }
        return shape;
    }

    std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const override {
        std::vector<weights::FormatWorkspaceRequirement> out;
        merge_workspace_req(out, weights_.lm_head, max_batch_rows);
        for (const auto& layer : weights_.layers) {
            for (const auto* w : {&layer.qkv, &layer.q, &layer.k, &layer.v, &layer.o_proj,
                                  &layer.gate_up, &layer.gate, &layer.up, &layer.down}) {
                merge_workspace_req(out, *w, max_batch_rows);
            }
        }
        return out;
    }

    Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const override {
        if (config.tp != nullptr ||
            config.target_hidden_tap_count != 0u || config.emit_normed_token_hidden ||
            config.external_hidden_input) {
            return Status::unsupported(
                "plamo3: requested executor mode is not supported", __FILE__, __LINE__);
        }
        return shelf::plamo3::build_model_definition(
            config_, weights_, config, exl3_linear_shape());
    }

    const weights::MatrixWeight& embed_tokens() const noexcept override {
        return weights_.embed_tokens;
    }
    const weights::MatrixWeight& lm_head() const noexcept override {
        return weights_.lm_head;
    }

    std::uint32_t effective_attention_layers(std::uint32_t) const noexcept override {
        return static_cast<std::uint32_t>(config_.num_hidden_layers);
    }

    std::uint32_t effective_gdn_layers(std::uint32_t) const noexcept override {
        return 0u;
    }

private:
    shelf::plamo3::Config config_;
    shelf::plamo3::ModelWeights weights_;
    ModelCapabilities caps_{};
    runtime::ModelGeometry geometry_{};
    ModelRuntimeInfo runtime_info_{};
};

class HunyuanDenseInstance final : public IModelInstance {
public:
    HunyuanDenseInstance(shelf::hunyuan_dense::Config cfg,
                         shelf::hunyuan_dense::ModelWeights weights)
        : config_(std::move(cfg)),
          weights_(std::move(weights)),
          caps_(make_hunyuan_dense_capabilities(config_)) {
        runtime_info_.vocab_size = static_cast<std::uint32_t>(config_.vocab_size);
        runtime_info_.hidden_size = static_cast<std::uint32_t>(config_.hidden_size);
        runtime_info_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        runtime_info_.num_full_attention_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        runtime_info_.max_position_embeddings = static_cast<std::uint32_t>(config_.max_position_embeddings);
        runtime_info_.num_attention_heads = static_cast<std::uint32_t>(config_.num_attention_heads);
        runtime_info_.num_kv_heads = static_cast<std::uint32_t>(config_.num_key_value_heads);
        runtime_info_.head_dim = static_cast<std::uint32_t>(config_.head_dim);
        runtime_info_.stop_tokens = config_.stop_tokens;
        runtime_info_.supports_prefix_cache = caps_.supports_prefix_cache;
        runtime_info_.has_recurrent_state = false;
        geometry_.hidden_size = config_.hidden_size;
        geometry_.vocab_size = config_.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const runtime::ModelGeometry& geometry() const noexcept override { return geometry_; }
    ModelFamily family() const noexcept override { return ModelFamily::HunyuanDense; }
    bool runs_grouped_experts() const noexcept override { return false; }
    const ModelRuntimeInfo& runtime_info() const noexcept override { return runtime_info_; }
    ModelInfo model_info() const override { return make_dense_model_info(runtime_info_, caps_); }

    std::vector<state::StateSpec> state_specs(std::uint32_t) const override {
        return make_dense_kv_state_specs(config_.num_hidden_layers);
    }

    ModelMemoryReport memory_report() const noexcept override { return {}; }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        shelf::weights::Exl3LinearShape shape;
        shelf::weights::note_exl3_int8_decode_accum(weights_.lm_head, shape);
        for (const auto& layer : weights_.layers) {
            for (const auto* w : {&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.o_proj,
                                  &layer.gate_proj, &layer.up_proj, &layer.down_proj}) {
                shelf::weights::note_exl3_linear(*w, shape);
            }
        }
        return shape;
    }

    std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const override {
        std::vector<weights::FormatWorkspaceRequirement> out;
        merge_workspace_req(out, weights_.lm_head, max_batch_rows);
        for (const auto& layer : weights_.layers) {
            for (const auto* w : {&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.o_proj,
                                  &layer.gate_proj, &layer.up_proj, &layer.down_proj}) {
                merge_workspace_req(out, *w, max_batch_rows);
            }
        }
        return out;
    }

    Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const override {
        if (config.tp != nullptr ||
            config.target_hidden_tap_count != 0u || config.emit_normed_token_hidden ||
            config.external_hidden_input) {
            return Status::unsupported(
                "hunyuan_v1_dense: requested executor mode is not supported", __FILE__, __LINE__);
        }
        return shelf::hunyuan_dense::build_model_definition(
            config_, weights_, config, exl3_linear_shape());
    }

    const weights::MatrixWeight& embed_tokens() const noexcept override {
        return weights_.embed_tokens;
    }
    const weights::MatrixWeight& lm_head() const noexcept override {
        return weights_.lm_head;
    }

    std::uint32_t effective_attention_layers(std::uint32_t) const noexcept override {
        return static_cast<std::uint32_t>(config_.num_hidden_layers);
    }

    std::uint32_t effective_gdn_layers(std::uint32_t) const noexcept override {
        return 0u;
    }

private:
    shelf::hunyuan_dense::Config config_;
    shelf::hunyuan_dense::ModelWeights weights_;
    ModelCapabilities caps_{};
    runtime::ModelGeometry geometry_{};
    ModelRuntimeInfo runtime_info_{};
};

class MuseGlimmerInstance final : public IModelInstance {
public:
    MuseGlimmerInstance(shelf::muse_glimmer::Config cfg,
                        shelf::muse_glimmer::ModelWeights weights)
        : config_(std::move(cfg)),
          weights_(std::move(weights)),
          caps_(make_muse_glimmer_capabilities(config_)) {
        runtime_info_.vocab_size = static_cast<std::uint32_t>(config_.vocab_size);
        runtime_info_.hidden_size = static_cast<std::uint32_t>(config_.hidden_size);
        runtime_info_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        runtime_info_.num_full_attention_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
        runtime_info_.max_position_embeddings = static_cast<std::uint32_t>(config_.max_position_embeddings);
        runtime_info_.num_attention_heads = static_cast<std::uint32_t>(config_.num_attention_heads);
        runtime_info_.num_kv_heads = static_cast<std::uint32_t>(config_.num_key_value_heads);
        runtime_info_.head_dim = static_cast<std::uint32_t>(config_.head_dim);
        runtime_info_.stop_tokens = config_.stop_tokens;
        runtime_info_.supports_prefix_cache = caps_.supports_prefix_cache;
        runtime_info_.has_recurrent_state = false;
        geometry_.hidden_size = config_.hidden_size;
        geometry_.vocab_size = config_.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(config_.num_hidden_layers);
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const runtime::ModelGeometry& geometry() const noexcept override { return geometry_; }
    ModelFamily family() const noexcept override { return ModelFamily::MuseGlimmer; }
    bool runs_grouped_experts() const noexcept override { return false; }
    const ModelRuntimeInfo& runtime_info() const noexcept override { return runtime_info_; }
    ModelInfo model_info() const override { return make_dense_model_info(runtime_info_, caps_); }

    std::vector<state::StateSpec> state_specs(std::uint32_t) const override {
        return make_dense_kv_state_specs(config_.num_hidden_layers);
    }

    ModelMemoryReport memory_report() const noexcept override { return {}; }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        shelf::weights::Exl3LinearShape shape;
        shelf::weights::note_exl3_int8_decode_accum(weights_.lm_head, shape);
        for (const auto& layer : weights_.layers) {
            for (const auto* w : {&layer.q_proj, &layer.k_proj, &layer.v_proj,
                                  &layer.attn_gate_proj, &layer.o_proj,
                                  &layer.mlp_gate_proj, &layer.mlp_up_proj,
                                  &layer.mlp_down_proj}) {
                shelf::weights::note_exl3_linear(*w, shape);
            }
        }
        return shape;
    }

    std::vector<weights::FormatWorkspaceRequirement> workspace_requirements(
        std::uint32_t max_batch_rows) const override {
        std::vector<weights::FormatWorkspaceRequirement> out;
        merge_workspace_req(out, weights_.lm_head, max_batch_rows);
        for (const auto& layer : weights_.layers) {
            for (const auto* w : {&layer.q_proj, &layer.k_proj, &layer.v_proj,
                                  &layer.attn_gate_proj, &layer.o_proj,
                                  &layer.mlp_gate_proj, &layer.mlp_up_proj,
                                  &layer.mlp_down_proj}) {
                merge_workspace_req(out, *w, max_batch_rows);
            }
        }
        return out;
    }

    Result<runtime::ModelDefinition> build_model_definition(
        const runtime::ExecutorConfig& config) const override {
        if (config.tp != nullptr ||
            config.emit_normed_token_hidden || config.external_hidden_input) {
            return Status::unsupported(
                "muse_glimmer: requested executor mode is not supported", __FILE__, __LINE__);
        }
        return shelf::muse_glimmer::build_model_definition(
            config_, weights_, config, exl3_linear_shape());
    }

    const weights::MatrixWeight& embed_tokens() const noexcept override {
        return weights_.embed_tokens;
    }
    const weights::MatrixWeight& lm_head() const noexcept override {
        return weights_.lm_head;
    }

    std::uint32_t effective_attention_layers(std::uint32_t) const noexcept override {
        return static_cast<std::uint32_t>(config_.num_hidden_layers);
    }

    std::uint32_t effective_gdn_layers(std::uint32_t) const noexcept override {
        return 0u;
    }

private:
    shelf::muse_glimmer::Config config_;
    shelf::muse_glimmer::ModelWeights weights_;
    ModelCapabilities caps_{};
    runtime::ModelGeometry geometry_{};
    ModelRuntimeInfo runtime_info_{};
};

Result<std::optional<runtime::EffectiveRopeProfile>> resolve_qwen_rope(
    const std::string& model_dir,
    const std::string& rope_factor,
    std::uint32_t max_seq_len) {
    auto selection = shelf::qwen35::parse_rope_factor_selection(rope_factor);
    if (!selection.ok()) {
        const std::string msg = "rope factor resolve failed: " + selection.status().message();
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    auto params = shelf::qwen35::read_qwen35_rope_parameters(model_dir);
    if (!params.ok()) {
        const std::string msg = "rope config read failed: " + params.status().message();
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    auto profile = shelf::qwen35::resolve_effective_rope_profile(
        params.value(), selection.value());
    if (!profile.ok()) {
        const std::string msg = "rope profile resolve failed: " + profile.status().message();
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    const std::uint32_t cap = shelf::qwen35::rope_max_seq_len_cap(profile.value());
    if (cap != 0u && max_seq_len > cap) {
        char message[512];
        std::snprintf(message, sizeof(message),
                      "--max-seq-len %llu exceeds the rope factor limit %u "
                      "(--rope-factor %s, model original length %u)",
                      static_cast<unsigned long long>(max_seq_len), cap,
                      rope_factor.c_str(),
                      profile.value().original_max_position_embeddings);
        return Status::invalid_argument(message, __FILE__, __LINE__);
    }
    return std::optional<runtime::EffectiveRopeProfile>(profile.value());
}

bool hunyuan_matches(const ConfigJsonDocument& doc) {
    return json_string_or(doc.root, "model_type") == "hunyuan_v1_dense";
}

Result<ModelProbeResult> hunyuan_probe(const std::string& model_dir, const ConfigJsonDocument&) {
    auto cfg = shelf::hunyuan_dense::read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    ModelProbeResult res;
    res.capabilities = make_hunyuan_dense_capabilities(cfg.value());
    res.model_class = ModelClass::HunyuanDense;
    res.geometry.hidden_size = cfg.value().hidden_size;
    res.geometry.vocab_size = cfg.value().vocab_size;
    res.geometry.num_layers = static_cast<std::uint32_t>(cfg.value().num_hidden_layers);
    res.required_states = make_dense_kv_state_specs(cfg.value().num_hidden_layers);
    return res;
}

Result<std::optional<runtime::EffectiveRopeProfile>> hunyuan_resolve_rope(
    const std::string& model_dir,
    const std::string& rope_factor,
    std::uint32_t max_seq_len) {
    auto cfg = shelf::hunyuan_dense::read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    if (cfg.value().max_position_embeddings > 0u &&
        max_seq_len > cfg.value().max_position_embeddings) {
        return Status::invalid_argument(
            "hunyuan_v1_dense: --max-seq-len exceeds max_position_embeddings",
            __FILE__, __LINE__);
    }
    auto profile = shelf::hunyuan_dense::resolve_rope_profile(cfg.value(), rope_factor);
    if (!profile.ok()) return profile.status();
    return std::optional<runtime::EffectiveRopeProfile>(profile.value());
}

Result<std::unique_ptr<IModelInstance>> hunyuan_load(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena*,
    hipStream_t stream) {
    if (resolve_moe_cpu(config)) {
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    }
    if (config.load_embedded_drafter) {
        return Status::unsupported("hunyuan_v1_dense has no MTP block", __FILE__, __LINE__);
    }
    auto cfg = shelf::hunyuan_dense::read_config(config.model_dir);
    if (!cfg.ok()) return cfg.status();
    shelf::hunyuan_dense::LoadOptions opts;
    opts.verify_quantized_payload_crc = config.verify_payload_crc;
    if (const auto lm_int8 = resolve_lm_head_int8(config); lm_int8.has_value()) {
        opts.quantize_lm_head_int8_w32 = *lm_int8;
    }
    auto weights = shelf::hunyuan_dense::load_weights(
        config.model_dir, cfg.value(), arena, stream, opts);
    if (!weights.ok()) return weights.status();
    return std::unique_ptr<IModelInstance>(
        std::make_unique<HunyuanDenseInstance>(cfg.release(), weights.release()));
}

Status hunyuan_select_tp(const std::string&, runtime::TpCoordinatorConfig&) {
    return Status::unsupported("hunyuan_v1_dense: runtime path is not connected",
                               __FILE__, __LINE__);
}

Result<AutoParallelConfig> hunyuan_resolve_auto_parallel(const std::string&, std::uint32_t) {
    return Status::unsupported(
        "hunyuan_v1_dense does not support multi-GPU TP; use a single --device",
        __FILE__, __LINE__);
}

bool muse_glimmer_matches(const ConfigJsonDocument& doc) {
    if (doc.root.contains("architectures") && doc.root["architectures"].is_array()) {
        for (const auto& item : doc.root["architectures"]) {
            if (item.is_string() && item.get<std::string>() == "DFlash2DraftModel") {
                return false;
            }
        }
    }
    const std::string mt = json_string_or(doc.root, "model_type");
    if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
    if (doc.root.contains("text_config") && doc.root["text_config"].is_object()) {
        const std::string tmt = json_string_or(doc.root["text_config"], "model_type");
        if (tmt == "muse_glimmer_text" || tmt == "muse_glimmer") return true;
    }
    return false;
}

Result<ModelProbeResult> muse_glimmer_probe(const std::string& model_dir, const ConfigJsonDocument&) {
    auto cfg = shelf::muse_glimmer::read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    ModelProbeResult res;
    res.capabilities = make_muse_glimmer_capabilities(cfg.value());
    res.model_class = ModelClass::MuseGlimmer;
    res.geometry.hidden_size = cfg.value().hidden_size;
    res.geometry.vocab_size = cfg.value().vocab_size;
    res.geometry.num_layers = static_cast<std::uint32_t>(cfg.value().num_hidden_layers);
    res.required_states = make_dense_kv_state_specs(cfg.value().num_hidden_layers);
    return res;
}

Result<std::optional<runtime::EffectiveRopeProfile>> muse_glimmer_resolve_rope(
    const std::string& model_dir,
    const std::string& rope_factor,
    std::uint32_t max_seq_len) {
    if (rope_factor != "auto") {
        return Status::invalid_argument(
            "muse_glimmer: --rope-factor override is not supported", __FILE__, __LINE__);
    }
    auto cfg = shelf::muse_glimmer::read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    if (cfg.value().max_position_embeddings > 0u &&
        max_seq_len > cfg.value().max_position_embeddings) {
        return Status::invalid_argument(
            "muse_glimmer: --max-seq-len exceeds max_position_embeddings",
            __FILE__, __LINE__);
    }
    return std::optional<runtime::EffectiveRopeProfile>{};
}

Result<std::unique_ptr<IModelInstance>> muse_glimmer_load(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena*,
    hipStream_t stream) {
    if (resolve_moe_cpu(config)) {
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    }
    if (config.load_embedded_drafter) {
        return Status::unsupported("muse_glimmer has no MTP block", __FILE__, __LINE__);
    }
    auto cfg = shelf::muse_glimmer::read_config(config.model_dir);
    if (!cfg.ok()) return cfg.status();
    shelf::muse_glimmer::LoadOptions opts;
    opts.verify_quantized_payload_crc = config.verify_payload_crc;
    if (const auto lm_int8 = resolve_lm_head_int8(config); lm_int8.has_value()) {
        opts.quantize_lm_head_int8_w32 = *lm_int8;
    }
    auto weights = shelf::muse_glimmer::load_weights(
        config.model_dir, cfg.value(), arena, stream, opts);
    if (!weights.ok()) return weights.status();
    return std::unique_ptr<IModelInstance>(
        std::make_unique<MuseGlimmerInstance>(cfg.release(), weights.release()));
}

Status muse_glimmer_select_tp(const std::string&, runtime::TpCoordinatorConfig&) {
    return Status::unsupported("muse_glimmer: multi-GPU TP is not supported",
                               __FILE__, __LINE__);
}

Result<AutoParallelConfig> muse_glimmer_resolve_auto_parallel(const std::string&, std::uint32_t) {
    return Status::unsupported(
        "muse_glimmer does not support multi-GPU TP; use a single --device",
        __FILE__, __LINE__);
}

bool plamo3_matches(const ConfigJsonDocument& doc) {
    return json_string_or(doc.root, "model_type") == "plamo3";
}

Result<ModelProbeResult> plamo3_probe(const std::string& model_dir, const ConfigJsonDocument&) {
    auto cfg = shelf::plamo3::read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    ModelProbeResult res;
    res.capabilities = make_plamo3_capabilities();
    res.capabilities.max_context_limit = static_cast<std::uint32_t>(std::min<std::size_t>(
        {2048u, cfg.value().window_size, cfg.value().max_position_embeddings}));
    res.model_class = ModelClass::Plamo3;
    res.geometry.hidden_size = cfg.value().hidden_size;
    res.geometry.vocab_size = cfg.value().vocab_size;
    res.geometry.num_layers = static_cast<std::uint32_t>(cfg.value().num_hidden_layers);
    res.required_states = make_dense_kv_state_specs(cfg.value().num_hidden_layers);
    return res;
}

Result<std::optional<runtime::EffectiveRopeProfile>> plamo3_resolve_rope(
    const std::string& model_dir,
    const std::string& rope_factor,
    std::uint32_t max_seq_len) {
    if (rope_factor != "auto") {
        return Status::invalid_argument(
            "plamo3: --rope-factor override is not supported", __FILE__, __LINE__);
    }
    auto cfg = shelf::plamo3::read_config(model_dir);
    if (!cfg.ok()) return cfg.status();
    const std::size_t limit = std::min<std::size_t>(
        {2048u, cfg.value().window_size, cfg.value().max_position_embeddings});
    if (max_seq_len > limit) {
        return Status::invalid_argument(
            "plamo3: --max-seq-len exceeds the model limit",
            __FILE__, __LINE__);
    }
    return std::optional<runtime::EffectiveRopeProfile>{};
}

Result<std::unique_ptr<IModelInstance>> plamo3_load(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena*,
    hipStream_t stream) {
    if (resolve_moe_cpu(config)) {
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    }
    if (config.load_embedded_drafter) {
        return Status::unsupported("plamo3 has no MTP block", __FILE__, __LINE__);
    }
    auto cfg = shelf::plamo3::read_config(config.model_dir);
    if (!cfg.ok()) return cfg.status();
    auto weights = shelf::plamo3::load_weights(
        config.model_dir, cfg.value(), arena, stream, config.verify_payload_crc);
    if (!weights.ok()) return weights.status();
    return std::unique_ptr<IModelInstance>(
        std::make_unique<Plamo3Instance>(cfg.release(), weights.release()));
}

Status plamo3_select_tp(const std::string&, runtime::TpCoordinatorConfig&) {
    return Status::unsupported("plamo3: runtime path is not connected", __FILE__, __LINE__);
}

Result<AutoParallelConfig> plamo3_resolve_auto_parallel(const std::string&, std::uint32_t) {
    return Status::unsupported(
        "plamo3 does not support multi-GPU TP; use a single --device",
        __FILE__, __LINE__);
}

bool qwen4_matches(const ConfigJsonDocument& doc) {
    return doc.text().contains("ple_layer_ids") && doc.text().contains("hc_count");
}

Result<ModelProbeResult> qwen4_probe(const std::string& model_dir, const ConfigJsonDocument&) {
    auto cls = classify_model_dir(model_dir);
    if (!cls.ok()) return cls.status();
    auto tc = shelf::qwen4::read_qwen4_text_config(model_dir);
    if (!tc.ok()) return tc.status();
    const bool is_moe_fp8 = cls.value().checkpoint == CheckpointContract::Qwen4Moe;
    ModelProbeResult res;
    res.capabilities = make_qwen4_capabilities(tc.value(), is_moe_fp8);
    res.capabilities.supports_rotg4_kv = tc.value().attention_head_dim == 256u;
    res.model_class = is_moe_fp8 ? ModelClass::Qwen4Moe : ModelClass::Qwen4Exp;
    res.geometry.hidden_size = tc.value().hidden_size;
    res.geometry.vocab_size = tc.value().vocab_size;
    res.geometry.num_layers = static_cast<std::uint32_t>(tc.value().num_hidden_layers);
    res.required_states = make_qwen4_state_specs(tc.value(), 0u);
    return res;
}

Result<std::unique_ptr<IModelInstance>> qwen4_load(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena*,
    hipStream_t stream) {
    auto cls = classify_model_dir(config.model_dir);
    if (!cls.ok()) return cls.status();
    const bool is_moe_fp8 = cls.value().checkpoint == CheckpointContract::Qwen4Moe;
    if (resolve_moe_cpu(config) && is_moe_fp8) {
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    }
    if (is_moe_fp8) {
        shelf::qwen4::moe::LoadOptions opts;
        opts.load_mtp = config.load_embedded_drafter;
        if (const auto lm_int8 = resolve_lm_head_int8(config); lm_int8.has_value()) {
            opts.quantize_lm_head_int8_w32 = *lm_int8;
        }
        auto loaded = shelf::qwen4::moe::Qwen4MoeModel::load_from_safetensors(
            config.model_dir, 1u, 0u, arena, stream, opts);
        if (!loaded.ok()) return loaded.status();
        return std::unique_ptr<IModelInstance>(
            std::make_unique<Qwen4MoeInstance>(
                std::make_unique<shelf::qwen4::moe::Qwen4MoeModel>(loaded.release())));
    }
    shelf::qwen4::exp::Qwen4ExpLoadOptions opts;
    opts.load_mtp = config.load_embedded_drafter;
    opts.moe_host_experts = resolve_moe_host_experts(config);
    if (const auto lm_int8 = resolve_lm_head_int8(config); lm_int8.has_value()) {
        opts.quantize_lm_head_int8_w32 = *lm_int8;
    }
    auto loaded = shelf::qwen4::exp::Qwen4ExpModel::load_from_safetensors(
        config.model_dir, 1u, 0u, arena, stream, opts);
    if (!loaded.ok()) return loaded.status();
    auto owned = std::make_unique<shelf::qwen4::exp::Qwen4ExpModel>(loaded.release());
    std::shared_ptr<shelf::moe::ExpertCache> cache;
    if (owned->weights().host_experts != 0u) {
        cache = shelf::moe::ExpertCache::create(
            shelf::qwen4::expert_residency(owned->weights()));
    }
    return std::unique_ptr<IModelInstance>(
        std::make_unique<Qwen4ExpInstance>(std::move(owned), std::move(cache)));
}

Status qwen4_select_tp(const std::string& model_dir, runtime::TpCoordinatorConfig& config) {
    auto cls = classify_model_dir(model_dir);
    if (!cls.ok()) return cls.status();
    if (cls.value().checkpoint == CheckpointContract::Qwen4Moe) {
        config.combine_backend = runtime::TpCombineBackend::Event;
        config.build_rank_model = &shelf::qwen4::moe::build_qwen4moe_tp_rank_model;
        config.prefetch_rank_model = &shelf::qwen4::moe::prefetch_ple_table;
        config.release_rank_model = &shelf::qwen4::moe::release_prefetched_ple_table;
        return Status::make_ok();
    }
    config.combine_backend = runtime::TpCombineBackend::StreamSignal;
    config.build_rank_model = &shelf::qwen4::exp::build_qwen4exp_tp_rank_model;
    config.prefetch_rank_model = &shelf::qwen4::exp::prefetch_ple_table;
    config.release_rank_model = &shelf::qwen4::exp::release_prefetched_ple_table;
    return Status::make_ok();
}

Result<AutoParallelConfig> qwen4_resolve_auto_parallel(const std::string& model_dir,
                                                       std::uint32_t device_count) {
    if (!is_power_of_two_degree(device_count)) {
        return unsupported_auto_device_count(device_count);
    }
    auto cls = classify_model_dir(model_dir);
    if (!cls.ok()) return cls.status();
    auto tc_res = shelf::qwen4::read_qwen4_text_config(model_dir);
    if (!tc_res.ok()) return tc_res.status();
    const auto& tc = tc_res.value();
    const bool is_moe_fp8 = cls.value().checkpoint == CheckpointContract::Qwen4Moe;
    auto encoding = parallel_encoding(model_dir, true);
    if (!encoding.ok()) return encoding.status();
    const bool is_exl3 = encoding.value() == ParallelEncoding::Exl3;
    const bool is_mxfp4 = encoding.value() == ParallelEncoding::Mxfp4;
    if (is_moe_fp8 ? encoding.value() != ParallelEncoding::Fp8 : !is_exl3 && !is_mxfp4) {
        return Status::unsupported("Qwen4 routed experts require EXL3, MXFP4 or supported block FP8",
                                   __FILE__, __LINE__);
    }
    if (!hybrid_heads_divisible(tc, 1u, false))
        return Status::unsupported("Qwen4 requires attention and GDN heads", __FILE__, __LINE__);
    const bool tp_heads_ok = hybrid_heads_divisible(tc, device_count, true);
    const auto inter = static_cast<std::uint32_t>(tc.ffn.moe_intermediate_size);
    const bool auto_mod4 = is_exl3 &&
        quantization::exl3::exl3_mod4_needed(inter, device_count);
    const bool tp_ffn_ok = tc.ffn.num_experts > 0u &&
        inter > 0u && (auto_mod4 || inter % (device_count * (is_mxfp4 ? 64u : 128u)) == 0u);
    if (tp_heads_ok && tp_ffn_ok) {
        return AutoParallelConfig{device_count};
    }
    return Status::unsupported(
        "qwen4 geometry is not compatible with automatic TP for this device count; "
        "specify --tensor-parallel explicitly",
        __FILE__, __LINE__);
}

bool qwen35_dense_matches(const ConfigJsonDocument& doc) {
    const std::string mt = json_string_or(doc.root, "model_type");
    if (mt == "hunyuan_v1_dense" || mt == "plamo3" || mt == "inkling2_loop") return false;
    if (doc.text().contains("ple_layer_ids") && doc.text().contains("hc_count")) return false;
    auto it = doc.text().find("num_experts");
    if (it != doc.text().end() && it->is_number_integer() && it->get<std::int64_t>() > 0) {
        return false;
    }
    return true;
}

Result<ModelProbeResult> qwen35_dense_probe(const std::string& model_dir,
                                            const ConfigJsonDocument&) {
    auto tc = shelf::qwen35::read_qwen35_text_config(model_dir);
    if (!tc.ok()) return tc.status();
    auto has_quant = quantization::bundle::has_hf_quantization_config(model_dir);
    if (!has_quant.ok()) return has_quant.status();
    if (has_quant.value()) {
        auto method = quantization::bundle::detect_hf_quant_method(model_dir);
        if (!method.ok()) return method.status();
    }
    ModelProbeResult res;
    res.capabilities = make_qwen35_dense_capabilities(tc.value().tie_word_embeddings);
    res.capabilities.supports_rotg4_kv = tc.value().attention_head_dim == 256u;
    res.model_class = ModelClass::Dense;
    res.geometry.hidden_size = tc.value().hidden_size;
    res.geometry.vocab_size = tc.value().vocab_size;
    res.geometry.num_layers = static_cast<std::uint32_t>(tc.value().num_hidden_layers);
    res.required_states = make_hybrid_state_specs(tc.value());
    return res;
}

Result<std::unique_ptr<IModelInstance>> qwen35_dense_load(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena*,
    hipStream_t stream) {
    if (resolve_moe_cpu(config)) {
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    }
    shelf::qwen35::Qwen35LoadOptions opts;
    opts.verify_quantized_payload_crc = config.verify_payload_crc;
    opts.load_mtp_layers = config.load_embedded_drafter;
    auto loaded = shelf::qwen35::Qwen35Model::load_from_safetensors(
        config.model_dir, arena, stream, opts);
    if (!loaded.ok()) return loaded.status();
    return std::unique_ptr<IModelInstance>(
        std::make_unique<Qwen35DenseInstance>(
            std::make_unique<shelf::qwen35::Qwen35Model>(loaded.release())));
}

Status qwen35_dense_select_tp(const std::string&, runtime::TpCoordinatorConfig& config) {
    config.combine_backend = runtime::TpCombineBackend::StreamSignal;
    config.build_rank_model = &shelf::qwen35::build_tp_rank_model;
    return Status::make_ok();
}

Result<AutoParallelConfig> qwen35_dense_resolve_auto_parallel(const std::string& model_dir,
                                                              std::uint32_t device_count) {
    if (!is_power_of_two_degree(device_count)) {
        return unsupported_auto_device_count(device_count);
    }
    auto tc_res = shelf::qwen35::read_qwen35_text_config(model_dir);
    if (!tc_res.ok()) return tc_res.status();
    const auto& tc = tc_res.value();
    auto encoding = parallel_encoding(model_dir, false);
    if (!encoding.ok()) return encoding.status();
    const bool block_aligned = encoding.value() == ParallelEncoding::Exl3 ||
                               encoding.value() == ParallelEncoding::Fp8;
    const bool tp_heads_ok = hybrid_heads_divisible(tc, device_count, true);
    const std::size_t inter = tc.ffn.intermediate_size;
    const std::size_t divisor = device_count * (block_aligned ? 128u :
        encoding.value() == ParallelEncoding::Mxfp4 ? 64u : 1u);
    if (tp_heads_ok && inter > 0u && (inter % divisor) == 0u) {
        return AutoParallelConfig{device_count};
    }
    return Status::unsupported(
        "qwen35_dense geometry is not compatible with automatic TP for this device count; "
        "specify --tensor-parallel explicitly",
        __FILE__, __LINE__);
}

const ModelDescriptor kHunyuanDenseDescriptor{
    "hunyuan_v1_dense",
    &hunyuan_matches,
    &hunyuan_probe,
    &hunyuan_resolve_rope,
    &hunyuan_load,
    &hunyuan_select_tp,
    &hunyuan_resolve_auto_parallel,
};

const ModelDescriptor kMuseGlimmerDescriptor{
    "muse_glimmer",
    &muse_glimmer_matches,
    &muse_glimmer_probe,
    &muse_glimmer_resolve_rope,
    &muse_glimmer_load,
    &muse_glimmer_select_tp,
    &muse_glimmer_resolve_auto_parallel,
};

const ModelDescriptor kPlamo3Descriptor{
    "plamo3",
    &plamo3_matches,
    &plamo3_probe,
    &plamo3_resolve_rope,
    &plamo3_load,
    &plamo3_select_tp,
    &plamo3_resolve_auto_parallel,
};

const ModelDescriptor kQwen4Descriptor{
    "qwen4",
    &qwen4_matches,
    &qwen4_probe,
    &resolve_qwen_rope,
    &qwen4_load,
    &qwen4_select_tp,
    &qwen4_resolve_auto_parallel,
};

const ModelDescriptor kQwen35DenseDescriptor{
    "qwen35_dense",
    &qwen35_dense_matches,
    &qwen35_dense_probe,
    &resolve_qwen_rope,
    &qwen35_dense_load,
    &qwen35_dense_select_tp,
    &qwen35_dense_resolve_auto_parallel,
};

}

const std::vector<const ModelDescriptor*>& registered_model_descriptors() {
    static const std::vector<const ModelDescriptor*> kDescriptors = {
        &kHunyuanDenseDescriptor,
        &kMuseGlimmerDescriptor,
        &kPlamo3Descriptor,
        &kQwen4Descriptor,
        &kQwen35DenseDescriptor,
    };
    return kDescriptors;
}

Result<const ModelDescriptor*> find_model_descriptor(const std::string& model_dir) {
    auto doc = read_config_json(model_dir);
    if (!doc.ok()) return doc.status();
    if (json_string_or(doc.value().root, "model_type") == "inkling2_loop") {
        return Status::unsupported(
            "inkling2: the shared batch scheduler is not supported", __FILE__, __LINE__);
    }
    for (const ModelDescriptor* desc : registered_model_descriptors()) {
        if (desc->matches_config != nullptr && desc->matches_config(doc.value())) {
            return desc;
        }
    }
    return Status::unsupported("unsupported model architecture", __FILE__, __LINE__);
}

Result<ModelProbeResult> probe_model(const std::string& model_dir, bool inspect_mtp) {
    auto doc = read_config_json(model_dir);
    if (!doc.ok()) return doc.status();
    if (json_string_or(doc.value().root, "model_type") == "inkling2_loop") {
        return Status::unsupported(
            "inkling2: the shared batch scheduler is not supported", __FILE__, __LINE__);
    }
    for (const ModelDescriptor* desc : registered_model_descriptors()) {
        if (desc->matches_config != nullptr && desc->matches_config(doc.value())) {
            auto result = desc->probe(model_dir, doc.value());
            if (inspect_mtp && result.ok() && result.value().capabilities.spec.supports_embedded_drafter) {
                auto& model = result.value();
                model.capabilities.spec.has_embedded_mtp_weights =
                    checkpoint_has_embedded_mtp(model_dir, model.model_class, doc.value().text());
            }
            return result;
        }
    }
    return Status::unsupported("unsupported model architecture", __FILE__, __LINE__);
}

Result<std::unique_ptr<IModelInstance>> load_model_instance(
    const ModelLoadConfig& config,
    gpu::GpuArena& arena,
    weights::PinnedHostArena* host_arena,
    hipStream_t stream) {
    auto desc = find_model_descriptor(config.model_dir);
    if (!desc.ok()) return desc.status();
    return desc.value()->load(config, arena, host_arena, stream);
}

ModelCapabilities default_capabilities_for_class(ModelClass model_class) {
    switch (model_class) {
        case ModelClass::Dense:
            return make_qwen35_dense_capabilities(false);
        case ModelClass::Qwen4Exp: {
            shelf::qwen4::Qwen4TextConfig tc{};
            return make_qwen4_capabilities(tc, false);
        }
        case ModelClass::Qwen4Moe: {
            shelf::qwen4::Qwen4TextConfig tc{};
            return make_qwen4_capabilities(tc, true);
        }
        case ModelClass::Plamo3:
            return make_plamo3_capabilities();
        case ModelClass::HunyuanDense: {
            shelf::hunyuan_dense::Config cfg{};
            return make_hunyuan_dense_capabilities(cfg);
        }
        case ModelClass::MuseGlimmer: {
            shelf::muse_glimmer::Config cfg{};
            return make_muse_glimmer_capabilities(cfg);
        }
    }
    return make_qwen35_dense_capabilities(false);
}

Status validate_session_config(const ModelCapabilities& caps,
                               const ModelRuntimeRequest& request) {
    if (caps.max_context_limit != 0u && request.max_seq_len > caps.max_context_limit) {
        const std::string msg = caps.display_name + ": max_seq_len exceeds model limit";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (!caps.allow_rope_override && request.rope_factor != "auto") {
        const std::string msg = caps.display_name + ": --rope-factor override is not supported";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (request.tensor_parallel > 1u && !caps.parallel.supports_tp) {
        const std::string msg = caps.display_name + ": parallel execution is not supported";
        return Status::unsupported(msg.c_str(), __FILE__, __LINE__);
    }
    if (request.mtp && !caps.spec.supports_embedded_drafter) {
        const std::string msg = caps.display_name + ": speculative execution is not supported";
        return Status::unsupported(msg.c_str(), __FILE__, __LINE__);
    }
    if (request.dflash2 && !caps.spec.supports_dflash2) {
        const std::string msg = caps.display_name + ": speculative execution is not supported";
        return Status::unsupported(msg.c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

std::unique_ptr<IModelInstance> borrow_model_instance(const shelf::qwen35::Qwen35Model& model) {
    return std::make_unique<Qwen35DenseInstance>(model);
}

std::unique_ptr<IModelInstance> borrow_model_instance(
    const shelf::qwen4::exp::Qwen4ExpModel& model) {
    return std::make_unique<Qwen4ExpInstance>(model);
}

std::unique_ptr<IModelInstance> borrow_model_instance(
    const shelf::qwen4::moe::Qwen4MoeModel& model) {
    return std::make_unique<Qwen4MoeInstance>(model);
}

}
