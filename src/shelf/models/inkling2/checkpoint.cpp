#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/mxfp4/mxfp4.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <string_view>

namespace shelf::inkling2 {
namespace {

using Json = nlohmann::json;
using Type = io::SType;
using Shape = std::vector<std::size_t>;
using Groups = std::map<std::string, Scheme>;
namespace fs = std::filesystem;

bool skip(const std::string& s) {
    return s.starts_with("model.visual.") || s.starts_with("model.vision.") ||
           s.starts_with("mtp.") || s.starts_with("model.mtp.");
}

Status invalid(const std::string& message) {
    return Status::invalid_argument(message.c_str(), __FILE__, __LINE__).with_context("inkling2");
}

Scheme scheme(const Json& g) {
    const auto& dtype = g.at("compute_dtype");
    const auto& act = g.at("required_activation_quantization");
    const auto& block = g.at("weight_block_shape");
    const auto& transform = g.at("weight_transform");
    const auto& output = g.at("output_dtype");
    if ((dtype == "float32" || dtype == "bfloat16") && output == dtype &&
        transform == "cast" && block == Json::array() && act.is_null())
        return dtype == "float32" ? Scheme::F32 : Scheme::Bf16;
    if (dtype == "nvfp4" && output == "uint8" && transform == "nvfp4_nearest" &&
        block == Json::array({1, 16}) && g.at("weight_scale_format") == "amax_denominator" &&
        act == Json{{"amax_type", "per_token"}, {"block_size", 16}, {"format", "nvfp4_e2m1"},
                    {"rounding", "nearest"}, {"scale_dtype", "float8_e4m3fn"},
                    {"scale_selection_rule", "fouroversix_mae"}})
        return Scheme::Nvfp4;
    if (dtype == "mxfp8" && output == "float8_e4m3fn" && transform == "mxfp8_nearest" &&
        block == Json::array({32, 32}) &&
        act == Json{{"block_size", 32}, {"format", "mxfp8_e4m3"}, {"rounding", "nearest"},
                    {"scale_dtype", "ue8m0"}})
        return Scheme::Mxfp8;
    throw std::invalid_argument("unsupported parameter group: " + dtype.dump());
}

Groups parse_groups(const Json& root) {
    if (root.at("quant_method") != "inkling2") throw std::invalid_argument("wrong quant_method");
    const auto& groups = root.at("model").at("parameter_groups");
    if (!groups.is_array()) throw std::invalid_argument("invalid model.parameter_groups");
    Groups result;
    for (const auto& g : groups) {
        const auto& names = g.at("tensors");
        if (!names.is_array()) throw std::invalid_argument("invalid group tensors");
        std::optional<Scheme> id;
        for (const auto& entry : names) {
            auto name = entry.get<std::string>();
            if (skip(name)) continue;
            if (!id) id = scheme(g);
            if (name == "model.llm.unembed.weight" ? g.value("fwd_output_dtype", "") != "float32"
                                                   : g.contains("fwd_output_dtype"))
                throw std::invalid_argument("unsupported fwd_output_dtype: " + name);
            if (!result.emplace(name, *id).second)
                throw std::invalid_argument("duplicate parameter: " + name);
        }
    }
    return result;
}

}

Result<TextPlan> read_text_plan(const std::string& dir, const Config& c) {
    try {
        if (c.exl3 && c.experts > 1024) return invalid("too many EXL3 experts");
        std::ifstream file(dir + "/hf_quant_config.json");
        auto groups = parse_groups(Json::parse(file));
        TextPlan plan;
        std::string prefix = "model.llm.";
        auto take = [&](const std::string& name) {
            auto node = groups.extract(name);
            if (node.empty()) throw std::invalid_argument("missing parameter group: " + name);
            return node.mapped();
        };
        auto add = [&](const std::string& suffix, Shape shape, Type t = Type::BF16) {
            auto name = prefix + suffix;
            auto id = take(name);
            if (id != (t == Type::BF16 ? Scheme::Bf16 : Scheme::F32))
                throw std::invalid_argument("wrong parameter group: " + name);
            plan.emplace(name, TensorPlan{t, std::move(shape), id});
        };
        auto exl = [&](const std::string& name, std::size_t n, std::size_t k, std::size_t bits) {
            if (k % 128 || n % 128) throw std::invalid_argument("unaligned EXL3 matrix: " + name);
            auto part = [&](const char* suffix, Type t, Shape shape) {
                plan.emplace(name + suffix, TensorPlan{t, std::move(shape), Scheme::Exl3});
            };
            part(".suh", Type::F16, {k});
            part(".svh", Type::F16, {n});
            part(".trellis", Type::I16, {k / 16, n / 16, bits * 16});
            part(".mul1", Type::I32, {});
        };
        auto dense = [&](const std::string& stem, std::size_t rows, std::size_t cols, bool head = false) {
            if (!c.exl3) return add(stem + ".weight", {rows, cols});
            if (take(prefix + stem + ".weight") != Scheme::Bf16)
                throw std::invalid_argument("wrong source format: " + stem);
            exl(prefix + stem, head ? (rows + 127) / 128 * 128 : rows, cols, head ? 6 : 4);
        };
        const auto d = c.hidden;
        add("embed.weight", {c.vocab, d});
        dense("unembed", c.vocab, d, true);
        for (auto s : {"embed_norm.weight", "norm.weight"}) add(s, {d});
        add("attn_res.output_query", {d}, Type::F32);
        for (auto s : {"middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"})
            add(s, {2 * (c.core_end - c.core_start), d}, Type::F32);
        for (std::size_t i = 0; i < c.layers; ++i) {
            prefix = "model.llm.";
            if (i > 0)
                add("attn_res.attn_queries." + std::to_string(i - 1),
                    c.local[i] ? Shape{d} : Shape{3, d}, Type::F32);
            add("attn_res.mlp_queries." + std::to_string(i), {d}, Type::F32);
            prefix += "layers." + std::to_string(i) + ".";
            const auto h = c.local[i] ? c.swa : c.full;
            const auto q = h.query * h.dim, kv = h.kv * h.dim;
            add("attn.attn_sink_proj.weight", {h.query, d});
            add("attn.gate_attn.weight", {q, d});
            dense("attn.wq_du", q, d);
            dense("attn.wo_ud", d, q);
            add("attn.wr_du.weight", {h.query * c.d_rel, d});
            for (auto s : {"attn.wk_dv", "attn.wv_dv"}) dense(s, kv, d);
            add("attn.q_l2_clip.scale", {h.query, h.dim});
            add("attn.rel_l2_clip.scale", {h.query, c.d_rel});
            add("attn.rel_logits_proj.proj", {c.d_rel, c.local[i] ? c.window : c.extent});
            if (c.local[i]) add("attn_norm.weight", {d});
            else for (auto s : {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"})
                add(s, {d});
            for (std::string s : {"attn.k_sconv.", "attn.v_sconv."}) {
                if (c.local[i]) add(s + "weight", {kv, 1, c.kernel});
                else {
                    add(s + "static_w", {c.kernel, kv});
                    add(s + "weight_proj", {c.kernel * h.kv, d});
                }
            }
            for (auto s : {"attn_sconv.weight", "mlp_sconv.weight"}) add(s, {d, 1, c.kernel});
            add("mlp_norm.weight", {d});
            add("mlp.gate.bias", {c.experts}, Type::F32);
            add("mlp.gate.weight", {c.experts, d});
            if (i >= c.core_start && i < c.core_end) {
                for (std::string stream : {"attn", "k", "v", "mlp"}) {
                    auto base = "controllers." + stream + ".";
                    add(base + "down_weight", {c.gate_rank, 2 * d});
                    add(base + "gain_weight", {d, c.gate_rank});
                    add(base + "forget_weight", {d, c.gate_rank});
                }
            }
            for (bool gate_up : {true, false}) {
                const auto name = prefix + "mlp.experts." + (gate_up ? "w13_weight" : "w2_weight");
                const auto id = take(name);
                const auto k = gate_up ? d : c.intermediate, rows = gate_up ? 2 * c.intermediate : d;
                const bool nv = id == Scheme::Nvfp4;
                if ((!nv && id != Scheme::Mxfp8) || k % (nv ? 16 : 32))
                    throw std::invalid_argument("invalid expert format or block geometry: " + name);
                if (c.exl3) {
                    for (std::size_t e = 0; e < c.experts; ++e)
                        exl(prefix + "mlp.experts." + std::to_string(e) + (gate_up ? ".w13" : ".w2"),
                            rows, k, 4);
                    continue;
                }
                plan.emplace(name, TensorPlan{nv ? Type::U8 : Type::F8_E4M3,
                                              {c.experts, rows, nv ? k / 2 : k}, id});
                plan.emplace(name + "_scale", TensorPlan{nv ? Type::F8_E4M3 : Type::U8,
                                                         {c.experts, rows, k / (nv ? 16 : 32)}, id});
                if (nv) {
                    plan.emplace(name + "_amax", TensorPlan{Type::F32, {c.experts}, id});
                    plan.emplace(name + "_outer_scale_denominator", TensorPlan{Type::F32, {1}, id});
                }
            }
        }
        if (!groups.empty()) return invalid("unexpected parameter: " + groups.begin()->first);
        return plan;
    } catch (const std::exception& e) {
        return invalid(e.what()).with_context("hf_quant_config.json");
    }
}

Result<HostCheckpoint> HostCheckpoint::open(const std::string& dir) {
    auto cfg = probe_config(dir);
    if (!cfg.ok()) return cfg.status();
    if (!cfg.value()) return Status::unsupported("not inkling2_loop", __FILE__, __LINE__);
    HostCheckpoint out;
    out.config_ = *cfg.value();
    auto plan = read_text_plan(dir, out.config_);
    if (!plan.ok()) return plan.status();
    out.plan_ = plan.release();
    try {
        const auto& c = out.config_;
        const auto index = fs::path(dir) / "model.safetensors.index.json";
        std::set<std::string> shards;
        std::map<std::string, std::string> indexed;
        auto upgrade_target = [&](const std::string& name) -> std::optional<std::pair<std::string, std::string>> {
            constexpr std::string_view kCodes = ".int8_w32";
            constexpr std::string_view kScales = ".int8_w32_scales";
            std::string prefix;
            if (name.ends_with(kCodes)) prefix = name.substr(0, name.size() - kCodes.size());
            else if (name.ends_with(kScales)) prefix = name.substr(0, name.size() - kScales.size());
            else return std::nullopt;
            if (prefix == "model.llm.embed") {
                return std::pair{prefix, prefix + ".weight"};
            }
            constexpr std::string_view kLayerPrefix = "model.llm.layers.";
            if (!prefix.starts_with(kLayerPrefix)) return std::nullopt;
            const auto rest = std::string_view(prefix).substr(kLayerPrefix.size());
            const auto dot = rest.find('.');
            if (dot == std::string_view::npos || dot == 0u || (dot > 1u && rest[0] == '0')) {
                return std::nullopt;
            }
            std::size_t layer = 0;
            for (char ch : rest.substr(0, dot)) {
                if (ch < '0' || ch > '9') return std::nullopt;
                layer = layer * 10u + static_cast<std::size_t>(ch - '0');
                if (layer >= c.layers) return std::nullopt;
            }
            const auto tail = rest.substr(dot + 1u);
            if (tail == "attn.gate_attn") {
                return std::pair{prefix, prefix + ".weight"};
            }
            if (layer >= c.core_start && layer < c.core_end && tail.starts_with("controllers.")) {
                const auto ctrl = tail.substr(std::string_view("controllers.").size());
                for (const std::string_view stream : {"attn.", "k.", "v.", "mlp."}) {
                    if (ctrl.starts_with(stream)) {
                        const auto part = ctrl.substr(stream.size());
                        if (part == "down_weight" || part == "gain_weight" || part == "forget_weight") {
                            return std::pair{prefix, prefix};
                        }
                    }
                }
            }
            return std::nullopt;
        };
        auto maybe_upgrade_int8_w32 = [&](const std::string& name) {
            const auto target = upgrade_target(name);
            if (!target) return;
            const auto& [prefix, orig_key] = *target;
            if (!out.plan_.contains(orig_key)) return;
            if (indexed.contains(orig_key) || out.locations_.contains(orig_key)) {
                throw std::invalid_argument("conflicting " + orig_key + " and " + prefix + ".int8_w32");
            }
            const auto orig_spec = out.plan_.at(orig_key);
            if (orig_spec.scheme != Scheme::Bf16 || orig_spec.dtype != io::SType::BF16 ||
                orig_spec.shape.size() != 2u) {
                throw std::invalid_argument("invalid source format for int8_w32: " + orig_key);
            }
            const std::size_t rows = orig_spec.shape[0];
            const std::size_t cols = orig_spec.shape[1];
            if (rows == 0u || cols == 0u || (cols % 32u) != 0u) {
                throw std::invalid_argument("int8_w32 matrix cols not divisible by 32: " + prefix);
            }
            out.plan_.erase(orig_key);
            out.plan_.emplace(prefix + ".int8_w32",
                              TensorPlan{io::SType::I8, {rows, cols}, Scheme::Int8W32});
            out.plan_.emplace(prefix + ".int8_w32_scales",
                              TensorPlan{io::SType::F16, {rows, cols / 32u}, Scheme::Int8W32});
        };
        const bool use_index = fs::exists(index);
        if (use_index) {
            std::ifstream file(index);
            const auto map = Json::parse(file).at("weight_map").get<std::map<std::string, std::string>>();
            for (const auto& [name, shard] : map) {
                if (skip(name)) continue;
                maybe_upgrade_int8_w32(name);
                if (!out.plan_.contains(name)) return invalid("unexpected index tensor: " + name);
                if (fs::path(shard).filename() != shard || !shard.ends_with(".safetensors") ||
                    shard == "mtp.safetensors") return invalid("invalid text shard: " + shard);
                indexed.emplace(name, shard);
                shards.insert(shard);
            }
        } else {
            shards.insert("model.safetensors");
        }
        for (const auto& shard : shards) {
            auto r = io::SafetensorsReader::open((fs::path(dir) / shard).string());
            if (!r.ok()) return r.status();
            auto names = r.value().list_tensors();
            if (!names.ok()) return names.status();
            for (const auto& name : names.value()) {
                if (skip(name)) continue;
                maybe_upgrade_int8_w32(name);
                auto it = out.plan_.find(name);
                if (it == out.plan_.end()) return invalid("unexpected tensor: " + name);
                if (use_index && (!indexed.contains(name) || indexed.at(name) != shard))
                    return invalid("tensor not indexed in shard: " + name);
                auto spec = r.value().tensor_spec(name);
                if (!spec.ok()) return spec.status();
                if (spec.value().dtype != it->second.dtype || spec.value().shape != it->second.shape)
                    return invalid("wrong dtype or shape: " + name);
                if (name.ends_with(".mul1")) {
                    std::size_t size;
                    auto data = r.value().tensor_data(name, size);
                    if (!data.ok() || size != 4) return invalid("invalid mul1 tensor: " + name);
                    std::uint32_t marker;
                    std::memcpy(&marker, data.value(), sizeof(marker));
                    if (marker != 0x00dcd12d) return invalid("wrong mul24 marker: " + name);
                }
                if (!out.locations_.emplace(name, out.shards_.size()).second)
                    return invalid("duplicate tensor: " + name);
            }
            out.shards_.push_back(r.release());
        }
        std::vector<std::string> int8_prefixes;
        for (const auto& [name, spec] : out.plan_) {
            if (!out.locations_.contains(name)) return invalid("missing tensor: " + name);
            if (spec.scheme == Scheme::Int8W32 && name.ends_with(".int8_w32")) {
                int8_prefixes.push_back(name.substr(0, name.size() - std::string_view(".int8_w32").size()));
            }
        }
        const auto qc_path = fs::path(dir) / "quantization_config.json";
        if (fs::exists(qc_path) || fs::is_symlink(qc_path)) {
            if (fs::is_symlink(qc_path)) return invalid("quantization_config.json cannot be symlink");
            std::ifstream qc_file(qc_path);
            const auto qc = Json::parse(qc_file);
            if (!qc.is_object()) return invalid("quantization_config.json must be an object");
            if (qc.contains("tensor_storage")) {
                const auto& ts = qc.at("tensor_storage");
                if (!ts.is_object()) return invalid("quantization_config.json tensor_storage must be an object");
                auto torch_dtype = [](io::SType t) -> std::string_view {
                    switch (t) {
                        case io::SType::I8: return "torch.int8";
                        case io::SType::F16: return "torch.float16";
                        case io::SType::BF16: return "torch.bfloat16";
                        case io::SType::F32: return "torch.float32";
                        case io::SType::U8: return "torch.uint8";
                        case io::SType::I16: return "torch.int16";
                        case io::SType::I32: return "torch.int32";
                        case io::SType::I64: return "torch.int64";
                        case io::SType::F8_E4M3: return "torch.float8_e4m3fn";
                    }
                    return "";
                };
                for (const auto& [mod_key, mod_entry] : ts.items()) {
                    if (!mod_entry.is_object() || !mod_entry.contains("stored_tensors") ||
                        !mod_entry.at("stored_tensors").is_object()) {
                        return invalid("invalid tensor_storage entry: " + mod_key);
                    }
                    for (const auto& [tname, tmeta] : mod_entry.at("stored_tensors").items()) {
                        auto pit = out.plan_.find(tname);
                        if (pit == out.plan_.end() || !out.locations_.contains(tname)) {
                            return invalid("tensor_storage references missing tensor: " + tname);
                        }
                        if (!tmeta.is_object() || !tmeta.contains("shape") ||
                            !tmeta.contains("n_bytes") || !tmeta.contains("dtype")) {
                            return invalid("invalid tensor_storage metadata: " + tname);
                        }
                        const auto& spec = pit->second;
                        if (tmeta.at("shape").get<Shape>() != spec.shape) {
                            return invalid("tensor_storage shape mismatch: " + tname);
                        }
                        std::size_t expected_bytes = io::stype_elem_size(spec.dtype);
                        for (std::size_t d : spec.shape) expected_bytes *= d;
                        if (!tmeta.at("n_bytes").is_number_unsigned() ||
                            tmeta.at("n_bytes").get<std::size_t>() != expected_bytes) {
                            return invalid("tensor_storage n_bytes mismatch: " + tname);
                        }
                        if (!tmeta.at("dtype").is_string() ||
                            tmeta.at("dtype").get<std::string_view>() != torch_dtype(spec.dtype)) {
                            return invalid("tensor_storage dtype mismatch: " + tname);
                        }
                    }
                }
                for (const auto& prefix : int8_prefixes) {
                    if (!ts.contains(prefix)) {
                        return invalid("tensor_storage missing int8_w32 module: " + prefix);
                    }
                    const auto& stored = ts.at(prefix).at("stored_tensors");
                    const std::string c_name = prefix + ".int8_w32";
                    const std::string s_name = prefix + ".int8_w32_scales";
                    if (stored.size() != 2u || !stored.contains(c_name) || !stored.contains(s_name)) {
                        return invalid("tensor_storage stored_tensors mismatch for: " + prefix);
                    }
                }
            } else if (c.exl3 && !int8_prefixes.empty()) {
                return invalid("quantization_config.json missing tensor_storage for int8_w32");
            }
        } else if (c.exl3 && !int8_prefixes.empty()) {
            return invalid("missing quantization_config.json for EXL3 int8_w32 checkpoint");
        }
        return out;
    } catch (const std::exception& e) {
        return invalid(e.what());
    }
}

Result<std::span<const std::byte>> HostCheckpoint::bytes(const std::string& tensor) const {
    auto it = locations_.find(tensor);
    if (it == locations_.end()) return invalid("not a loaded text tensor: " + tensor);
    std::size_t size;
    auto ptr = shards_[it->second].tensor_data(tensor, size);
    if (!ptr.ok()) return ptr.status();
    return std::span(static_cast<const std::byte*>(ptr.value()), size);
}

Result<std::vector<bf16_t>> HostCheckpoint::expert_row(
    const std::string& name, std::size_t expert, std::size_t row) const {
    using namespace shelf::quantization;
    auto it = plan_.find(name);
    if (it == plan_.end() || (!name.ends_with(".w13_weight") && !name.ends_with(".w2_weight")))
        return invalid("not an expert matrix: " + name);
    const auto& spec = it->second;
    const bool nv = spec.scheme == Scheme::Nvfp4;
    if (expert >= spec.shape[0] || row >= spec.shape[1]) return invalid("expert row out of range");
    const auto k = spec.shape[2] * (nv ? 2 : 1);
    const auto group = nv ? 16u : 32u;
    const auto r = expert * spec.shape[1] + row;
    auto packed = bytes(name), scales = bytes(name + "_scale");
    if (!packed.ok()) return packed.status();
    if (!scales.ok()) return scales.status();
    auto codes = packed.value().subspan(r * spec.shape[2], spec.shape[2]);
    auto blocks = scales.value().subspan(r * (k / group), k / group);
    float outer = 1;
    if (nv) {
        auto amax = bytes(name + "_amax"), denom = bytes(name + "_outer_scale_denominator");
        if (!amax.ok()) return amax.status();
        if (!denom.ok()) return denom.status();
        float a, b;
        std::memcpy(&a, amax.value().data() + expert * sizeof(float), sizeof(float));
        std::memcpy(&b, denom.value().data(), sizeof(float));
        if (!std::isfinite(a) || !std::isfinite(b) || a < 0 || b <= 0)
            return invalid("invalid expert outer scale: " + name);
        outer = a / b;
    }
    std::vector<bf16_t> out(k);
    for (std::size_t j = 0; j < k; ++j) {
        const auto code = std::to_integer<uint8_t>(codes[nv ? j / 2 : j]);
        const auto block = std::to_integer<uint8_t>(blocks[j / group]);
        const float x = nv ? mxfp4::e2m1_decode_f32(code >> (4 * (j % 2))) *
                                 codec::e4m3_decode_f32(block) * outer
                           : codec::e4m3_decode_f32(code) * mxfp4::e8m0_decode_f32(block);
        if (!std::isfinite(x)) return invalid("non-finite expert weight: " + name);
        out[j].data = f32_to_bf16_rne(x);
    }
    return out;
}

}
