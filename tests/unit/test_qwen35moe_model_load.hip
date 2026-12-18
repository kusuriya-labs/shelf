#include <shelf/core/memory/arena.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/models/qwen35/moe/weights/moe_weight_plan.h>
#include <shelf/models/qwen35/moe/weights/moe_tensor_parallel_plan.h>
#include <shelf/models/qwen35/moe/weights/qwen35moe_model_load.h>

#include <hip/hip_runtime.h>

#include "moe_expert_fixture.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

namespace fs = std::filesystem;
namespace q35 = shelf::qwen35;
namespace qhy = shelf::qwen_hybrid;
namespace moe = shelf::qwen35::moe;
using namespace moe_expert_fixture;

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

bool message_contains(const shelf::Status& st, const std::string& needle) {
    return std::string(st.message()).find(needle) != std::string::npos;
}

std::uint64_t plane_bytes(const shelf::weights::MatrixWeight& w) {
    return static_cast<std::uint64_t>(w.codes.allocation_bytes() + w.scales.allocation_bytes() +
                                      w.row_ref.allocation_bytes());
}

// A config-only directory: enough for the probes and for the config-level rejections,
// which all happen before any tensor is read.
bool write_dense_config_only(const fs::path& dir) {
    fs::create_directories(dir);
    std::ofstream cfg(dir / "config.json", std::ios::binary | std::ios::trunc);
    cfg << R"json({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",)json"
           R"json("vocab_size":1024,"hidden_size":256,"intermediate_size":128,)json"
           R"json("num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,)json"
           R"json("head_dim":64}})json";
    return cfg.good();
}

template <typename T>
concept has_dense_ffn = requires(const T& w) { w.ffn.gate; };

template <typename T>
concept has_moe_ffn = requires(const T& w) { w.ffn.expert_w13; };

template <typename T>
concept has_nested_body = requires(const T& w) { w.body; };

template <typename T>
concept has_mtp_option = requires(const T& o) { o.load_mtp_layers; };

// A dense layer cannot state an MoE FFN and an MoE layer cannot state a dense FFN, and a
// MoE model carries no second layer array. The load options of the shared backbone have no
// MTP field. All of this is fixed in the types.
static_assert(std::is_base_of_v<qhy::HybridLayerWeights, q35::Qwen35LayerWeights>);
static_assert(std::is_base_of_v<qhy::HybridLayerWeights, moe::Qwen35MoeLayerWeights>);
static_assert(std::is_base_of_v<qhy::HybridModelLevelWeights, moe::Qwen35MoeModelWeights>);
static_assert(has_dense_ffn<q35::Qwen35LayerWeights> && !has_moe_ffn<q35::Qwen35LayerWeights>);
static_assert(has_moe_ffn<moe::Qwen35MoeLayerWeights> && !has_dense_ffn<moe::Qwen35MoeLayerWeights>);
static_assert(!has_nested_body<moe::Qwen35MoeModelWeights>);
static_assert(!has_mtp_option<shelf::weights::ModelLoadOptions>);
static_assert(has_mtp_option<q35::Qwen35LoadOptions>);
static_assert(has_mtp_option<moe::Qwen35MoeLoadOptions>);

void check_ffn(const moe::MoeFfnWeights& ffn, const moe::MoeExpertGroupPlan& plan,
               std::uint32_t shared_inter, const std::string& tag) {
    check(ffn.router.rows == kExperts && ffn.router.cols == kHidden, tag + ": router is [E, hidden]");
    check(ffn.expert_w13.experts == kExperts && ffn.expert_w2.experts == kExperts,
          tag + ": expert planes carry the expert count");
    check(ffn.expert_w13.codes_batch_stride_bytes == plan.w13_codes_batch_stride_bytes,
          tag + ": w13 batch stride survives the model load");
    check(ffn.expert_w2.scales_batch_stride_bytes == plan.w2_scales_batch_stride_bytes,
          tag + ": w2 batch stride survives the model load");
    check(ffn.shared_gate_proj.rows == shared_inter && ffn.shared_gate_proj.cols == kHidden &&
              ffn.shared_up_proj.rows == shared_inter && ffn.shared_down_proj.cols == shared_inter &&
              ffn.shared_down_proj.rows == kHidden,
          tag + ": shared expert shapes follow shared_expert_intermediate_size");
    check(ffn.shared_gate.rows == 1u, tag + ": shared expert gate is one row");
}

void check_backbone(const qhy::HybridLayerWeights& layer, bool is_gdn, const std::string& tag) {
    check(layer.input_layernorm_weight.ndim() == 1 &&
              layer.post_attention_layernorm_weight.ndim() == 1,
          tag + ": layernorms loaded");
    if (is_gdn) {
        check(layer.attn_in_proj_qkv.rows != 0u && layer.attn_out_proj.rows != 0u,
              tag + ": GDN layer body loaded");
        check(layer.attn_q_proj.rows == 0u, tag + ": a GDN layer carries no self_attn weights");
    } else {
        check(layer.attn_q_proj.rows == kAttnQRows && layer.attn_k_proj.rows == kAttnKvRows,
              tag + ": attention layer body loaded");
        check(layer.attn_in_proj_a.rows == 0u,
              tag + ": an attention layer carries no linear_attn weights");
    }
}

}  // namespace

int main() {
    std::printf("=== qwen35moe model-level weight load (GPU) ===\n");
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess)
        return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess)
        return 1;

    std::error_code ec;
    const fs::path root =
        fs::temp_directory_path(ec) / ("shelf_moe_model_load_" + std::to_string(::getpid()));
    fs::remove_all(root, ec);

    constexpr std::uint32_t kTestInter = 256u;
    Fixture f;
    if (!write_fixture(f, root / "moe", false, true, kTestInter, kTestInter)) {
        std::printf("FAIL moe model fixture write\n");
        return 1;
    }
    const fs::path dense_dir = root / "dense";
    if (!write_dense_config_only(dense_dir)) {
        std::printf("FAIL dense config write\n");
        return 1;
    }

    {
        auto probe = shelf::models::probe_model_dir((root / "moe").string());
        check(probe.ok() && probe.value() == shelf::models::ModelFamily::Moe,
              "probe_model_dir reads the MoE config as Moe");
        auto dense_probe = shelf::models::probe_model_dir(dense_dir.string());
        check(dense_probe.ok() && dense_probe.value() == shelf::models::ModelFamily::Dense,
              "probe_model_dir reads a dense config as Dense");
        check(!shelf::models::probe_model_dir((root / "missing").string()).ok(),
              "probe_model_dir fails when config.json is absent");
    }

    {
        auto plan = moe::build_moe_expert_group_plan(f.config, 0);
        check(plan.ok(), "plan for layer 0");
        const std::vector<std::string> names = moe::moe_layer_logical_names(plan.value());
        check(names.size() == 5u + kExperts * 3u,
              "one layer requests 5 aux tensors plus 3 per expert, got " + std::to_string(names.size()));
        bool no_physical_scale = true;
        for (const auto& n : names)
            if (n.size() > 6 && n.compare(n.size() - 6, 6, "_scale") == 0)
                no_physical_scale = false;
        check(no_physical_scale, "the request list never asks for a physical _scale tensor");
        check(moe::moe_aux_tensor_names(1).size() == 5u &&
                  moe::moe_aux_tensor_names(1) == mlp_aux_names(1),
              "aux tensor names match the checkpoint layout");
        check(plan.value().w13_codes_bytes + plan.value().w13_scales_bytes +
                      plan.value().w13_row_ref_bytes_per_expert * plan.value().experts +
                      plan.value().w2_codes_bytes + plan.value().w2_scales_bytes +
                      plan.value().w2_row_ref_bytes_per_expert * plan.value().experts ==
                  moe::moe_expert_group_bytes(plan.value()),
              "moe_expert_group_bytes sums the plan sizes");
    }

    auto arena = shelf::gpu::GpuArena::create(0, 2ull * 1024ull * 1024ull * 1024ull);
    check(arena.ok(), "arena create");
    shelf::gpu::GpuArena gpu_arena = arena.release();
    const std::uint64_t empty_used = gpu_arena.used();

    {
        Fixture external;
        check(write_fixture(external, root / "draft", false, true, kTestInter, kTestInter, true),
              "external MTP fixture");
        moe::Qwen35MoeLoadOptions opts;
        opts.load_mtp_layers = true;
        opts.mtp_dir = (root / "draft").string();
        auto mixed = moe::load_qwen35moe_weights(f.dir.string(), gpu_arena, stream, opts);
        check(mixed.ok() && mixed.value().mtp.has_value(), "load external BF16 MTP");
        if (mixed.ok() && mixed.value().mtp) {
            const auto& ffn = mixed.value().mtp->layer.ffn;
            const auto& ref = external.fused.at(moe::moe_mtp_mlp_prefix() + "experts.gate_up_proj");
            std::vector<uint16_t> data(ref.size());
            check(hipMemcpy(data.data(), ffn.expert_w13.bf16.data(), ref.size() * 2u,
                            hipMemcpyDeviceToHost) == hipSuccess && data == ref, "BF16 routed expert bytes");
        }
    }

    auto loaded = moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream);
    check(loaded.ok(), "load_qwen35moe_weights");
    if (loaded.ok()) {
        const moe::Qwen35MoeModelWeights& w = loaded.value();
        check(w.embed_tokens.rows == kVocab && w.embed_tokens.cols == kHidden,
              "moe model: embed_tokens geometry");
        check(w.lm_head.rows == kVocab && w.lm_head.cols == kHidden,
              "moe model: lm_head geometry");
        check(w.final_norm_weight.ndim() == 1 && w.final_norm_weight.dim(0) == kHidden,
              "moe model: final norm is a hidden vector");
        check(w.layers.size() == kLayers, "one MoE layer per transformer layer");
        std::uint64_t expert_bytes = 0;
        for (std::size_t l = 0; l < kLayers; ++l) {
            auto plan = moe::build_moe_expert_group_plan(f.config, l);
            check(plan.ok(), "plan for layer " + std::to_string(l));
            const std::string tag = "layer" + std::to_string(l);
            check(moe::moe_ffn_weights_match(w.layers[l].ffn, plan.value(), f.config.ffn).ok(),
                  tag + ": FFN weights match the plan");
            check_ffn(w.layers[l].ffn, plan.value(), kTestInter, tag);
            check_backbone(w.layers[l], l == 0u, tag);
            check(w.layers[l].is_gdn == (l == 0u), tag + ": layer topology");
            expert_bytes += plane_bytes(w.layers[l].ffn.expert_w13) +
                            plane_bytes(w.layers[l].ffn.expert_w2);
            check(expert_bytes == 0 || expert_bytes <= gpu_arena.used() - empty_used,
                  tag + ": expert bytes are inside the arena use");
        }
        check(expert_bytes == moe::moe_expert_group_bytes(moe::build_moe_expert_group_plan(f.config, 0).value()) * kLayers,
              "resident expert plane bytes equal the plan sum for both layers");
        std::printf("arena used %llu B, expert planes %llu B\n",
                    static_cast<unsigned long long>(gpu_arena.used() - empty_used),
                    static_cast<unsigned long long>(expert_bytes));
        check(moe::validate_qwen35moe_weights(w, f.config).ok(),
              "the MoE model passes its own invariants");
    }

    {
        // A pipeline stage loads only the layers it owns. The model-level tensors follow the
        // first / last rule, and the planes of the other stage are not resident at all.
        moe::Qwen35MoeLoadOptions first_opts;
        first_opts.stage.enabled = true;
        first_opts.stage.layers = ::shelf::runtime::StageRange{0u, 1u};
        auto first =
            moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream, first_opts);
        check(first.ok(), "stage 0 of a two layer MoE loads");
        if (!first.ok())
            std::printf("FAIL stage 0: %s\n", first.status().message().c_str());
        if (first.ok()) {
            const moe::Qwen35MoeModelWeights& w = first.value();
            check(w.layers.size() == kLayers, "a stage load keeps one entry per transformer layer");
            check(w.embed_tokens.rows == kVocab, "the first stage holds the embedding");
            check(w.final_norm_weight.ndim() == 0, "a stage that is not last holds no final norm");
            check(w.layers[0].ffn.router.rows == kExperts, "the stage's own router is resident");
            check(w.layers[1].ffn.expert_w13.codes.ndim() == 0 &&
                      w.layers[1].ffn.router.codes.ndim() == 0,
                  "the other stage's expert planes and router are not resident");
            check(w.layers[1].input_layernorm_weight.ndim() == 0,
                  "the other stage's backbone is not resident");
            check(moe::validate_qwen35moe_weights(w, f.config, 1u, 0u, first_opts.stage).ok(),
                  "a stage load passes the stage invariants");
            check(!moe::validate_qwen35moe_weights(w, f.config).ok(),
                  "a stage load does not pass the whole-model invariants");
            check(moe::moe_expert_group_bytes(moe::build_moe_expert_group_plan(f.config, 1).value()) >
                      0u,
                  "the stage's own layer would have had expert bytes");
        }

        moe::Qwen35MoeLoadOptions last_opts;
        last_opts.stage.enabled = true;
        last_opts.stage.layers = ::shelf::runtime::StageRange{1u, 2u};
        auto last =
            moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream, last_opts);
        check(last.ok(), "stage 1 of a two layer MoE loads");
        if (!last.ok())
            std::printf("FAIL stage 1: %s\n", last.status().message().c_str());
        if (last.ok()) {
            const moe::Qwen35MoeModelWeights& w = last.value();
            check(w.embed_tokens.codes.ndim() == 0, "a stage that is not first holds no embedding");
            check(w.lm_head.rows == kVocab && w.lm_head.cols == kHidden,
                  "the last stage holds the lm_head");
            check(w.final_norm_weight.ndim() == 1 && w.final_norm_weight.dim(0) == kHidden,
                  "the last stage holds the final norm");
            check(w.layers[0].ffn.expert_w2.codes.ndim() == 0,
                  "the first stage's expert planes are not resident here");
            check(w.layers[1].ffn.expert_w2.codes.ndim() != 0,
                  "this stage's own expert planes are resident");
            check(moe::validate_qwen35moe_weights(w, f.config, 1u, 0u, last_opts.stage).ok(),
                  "the last stage passes the stage invariants");
        }

        auto rank_plan = moe::build_qwen35moe_tensor_partition_plan(f.config, 2, 1);
        check(rank_plan.ok(), "a rank's MoE partition plan builds for the stage combination");
        if (rank_plan.ok()) {
            moe::Qwen35MoeLoadOptions both = first_opts;
            both.weights.partition_plan = &rank_plan.value();
            auto rejected =
                moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream, both);
            check(!rejected.ok() &&
                      message_contains(rejected.status(), "cannot combine a pipeline stage with tensor parallelism"),
                  "a stage combined with TP is rejected before reading tensors");
        }

        for (const ::shelf::runtime::StageRange bad : {::shelf::runtime::StageRange{1u, 1u}, ::shelf::runtime::StageRange{0u, 3u}}) {
            moe::Qwen35MoeLoadOptions bad_opts;
            bad_opts.stage.enabled = true;
            bad_opts.stage.layers = bad;
            auto rejected =
                moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream, bad_opts);
            check(!rejected.ok() && message_contains(rejected.status(), "invalid pipeline stage range"),
                  "stage range [" + std::to_string(bad.layer_lo) + ", " +
                      std::to_string(bad.layer_hi) + ") is rejected");
        }
    }

    {
        // One rank of a TP split: every expert is replicated, each expert's gate/up N and
        // down K are halved, the shared expert and backbone divide along their matrix axes,
        // and the router stays whole.
        const std::size_t whole_layers = loaded.ok() ? loaded.value().layers.size() : 0u;
        auto rank_plan = moe::build_qwen35moe_tensor_partition_plan(f.config, 2, 1);
        check(rank_plan.ok(), "a rank's MoE partition plan builds");
        if (rank_plan.ok()) {
            check(rank_plan.value().tensors.count(
                      "model.language_model.layers.0.mlp.gate.weight") == 0,
                  "the router stays out of the partition plan");
            moe::Qwen35MoeLoadOptions rank_opts;
            rank_opts.weights.partition_plan = &rank_plan.value();
            auto rank = moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream,
                                                    rank_opts);
            check(rank.ok(), "one tensor-parallel rank loads");
            if (!rank.ok())
                std::printf("FAIL %s\n", rank.status().message().c_str());
            if (rank.ok() && whole_layers == rank.value().layers.size()) {
                const moe::Qwen35MoeModelWeights& r = rank.value();
                const moe::Qwen35MoeModelWeights& g = loaded.value();
                check(moe::validate_qwen35moe_weights(r, f.config, 2u, 1u).ok(),
                      "a rank's weights pass the rank invariants");
                check(!moe::validate_qwen35moe_weights(r, f.config).ok(),
                      "a rank's weights do not pass the whole-model invariants");
                check(r.embed_tokens.rows == kVocab && r.lm_head.rows == kVocab / 2u,
                      "a rank embeds the whole vocab and holds half the lm_head");
                for (std::size_t l = 0; l < r.layers.size(); ++l) {
                    const std::string tag = "rank layer " + std::to_string(l);
                    const moe::MoeFfnWeights& rf = r.layers[l].ffn;
                    const moe::MoeFfnWeights& gf = g.layers[l].ffn;
                    check(rf.router.rows == kExperts && rf.router.cols == kHidden,
                          tag + ": the router keeps every expert on every rank");
                    check(rf.shared_gate.rows == 1u, tag + ": the shared expert gate stays whole");
                    check(rf.shared_gate_proj.rows == kTestInter / 2u &&
                              rf.shared_up_proj.rows == kTestInter / 2u &&
                              rf.shared_down_proj.cols == kTestInter / 2u,
                          tag + ": the shared expert is half as wide");
                    check(rf.shared_gate_proj.partition.has_value() &&
                              rf.shared_gate_proj.partition->axis == 0 &&
                              rf.shared_gate_proj.partition->index == 1u &&
                              rf.shared_down_proj.partition.has_value() &&
                              rf.shared_down_proj.partition->axis == 1,
                          tag + ": the shared expert carries its partition");
                    check(r.layers[l].attn_in_proj_qkv.partition.has_value() ||
                              r.layers[l].attn_q_proj.partition.has_value(),
                          tag + ": the backbone projection is partitioned");

                    const std::uint32_t owned = kExperts;
                    check(rf.expert_w13.experts == owned &&
                              gf.expert_w13.experts == kExperts,
                          tag + ": every expert is replicated and matrix-split by TP");
                    check(rf.expert_w13.rows == kTestInter &&
                              gf.expert_w13.rows == 2u * kTestInter &&
                              rf.expert_w13.cols == gf.expert_w13.cols &&
                              rf.expert_w13.k_padded == gf.expert_w13.k_padded,
                          tag + ": gate/up rows are split by TP and K is unchanged");
                    check(rf.expert_w2.rows == gf.expert_w2.rows &&
                              rf.expert_w2.cols == kTestInter / 2u &&
                              gf.expert_w2.cols == kTestInter &&
                              rf.expert_w2.k_padded == kTestInter / 2u,
                          tag + ": down K is split by TP and N is unchanged");
                    std::printf("rank1 layer %zu: experts=%u w13 rows=%u shared rows=%u q rows=%u\n",
                                l, rf.expert_w13.experts, rf.expert_w13.rows,
                                rf.shared_gate_proj.rows, r.layers[l].attn_q_proj.rows);
                }
            }
        }
    }

    {
        auto dense = q35::load_qwen35_weights_from_quantized_safetensors((root / "moe").string(),
                                                                        gpu_arena, stream);
        check(!dense.ok() && message_contains(dense.status(), "intermediate_size"),
              "the dense loader rejects a MoE config (no dense FFN width)");

        auto not_moe = moe::load_qwen35moe_weights(dense_dir.string(), gpu_arena, stream);
        check(!not_moe.ok() && message_contains(not_moe.status(), "num_experts is required"),
              "the MoE loader rejects a dense config");
    }

    {
        // The shared expert has its own width: a checkpoint that makes it different from
        // the routed experts must still load, and one that carries the routed width there
        // must be rejected. plan.w13_gate_rows is not the shared expert's width.
        constexpr std::uint32_t kWideShared = 192u;
        Fixture wide;
        if (!write_fixture(wide, root / "moe_wide_shared", false, true, kWideShared)) {
            std::printf("FAIL wide shared expert fixture write\n");
            return 1;
        }
        auto loaded_wide = moe::load_qwen35moe_weights((root / "moe_wide_shared").string(),
                                                       gpu_arena, stream);
        check(loaded_wide.ok(),
              "shared_expert_intermediate_size differs from moe_intermediate_size: " +
                  std::string(loaded_wide.ok() ? "" : loaded_wide.status().message()));
        if (loaded_wide.ok()) {
            auto plan = moe::build_moe_expert_group_plan(wide.config, 0);
            check(plan.ok(), "plan for the wide shared fixture");
            check(moe::moe_ffn_weights_match(loaded_wide.value().layers[0].ffn, plan.value(),
                                             wide.config.ffn)
                      .ok(),
                  "the wide shared expert matches its own width");
            check_ffn(loaded_wide.value().layers[0].ffn, plan.value(), kWideShared, "wide shared");
            check(moe::validate_qwen35moe_weights(loaded_wide.value(), wide.config).ok(),
                  "the wide shared model passes its own invariants");

            moe::MoeFfnWeights as_routed = loaded_wide.value().layers[0].ffn;
            as_routed.shared_gate_proj.rows = kInter;
            check(!moe::moe_ffn_weights_match(as_routed, plan.value(), wide.config.ffn).ok(),
                  "a shared expert at the routed width is rejected");
            moe::MoeFfnWeights as_routed_down = loaded_wide.value().layers[0].ffn;
            as_routed_down.shared_down_proj.cols = kInter;
            check(!moe::moe_ffn_weights_match(as_routed_down, plan.value(), wide.config.ffn).ok(),
                  "a shared down_proj at the routed width is rejected");
        }
    }

    {
        moe::Qwen35MoeLoadOptions options;
        options.moe_host_experts = 2u;
        auto split = moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream,
                                                  options);
        check(split.ok(), "a host-offloaded model loads: " +
                               std::string(split.ok() ? "" : split.status().message()));
        if (split.ok()) {
            const moe::Qwen35MoeModelWeights& s = split.value();
            check(s.host_experts_per_layer == 2u && s.vram_experts_per_layer == kExperts - 2u,
                  "the host split is recorded on the model");
            check(s.expert_slot_map.ndim() == 2 && s.expert_route_freq.ndim() == 2,
                  "the host split owns a slot map and a route table");
            for (std::size_t l = 0; l < s.layers.size(); ++l) {
                const moe::MoeFfnWeights& ffn = s.layers[l].ffn;
                check(ffn.expert_w13.experts == kExperts - 2u &&
                          ffn.expert_w13_host.host_codes != nullptr &&
                          ffn.expert_w13_host.experts == 2u,
                      "layer host split keeps two experts in host memory");
                check(ffn.expert_w2.experts == kExperts - 2u &&
                          ffn.expert_w2_host.host_codes != nullptr,
                      "the down plane is split the same way");
            }
            auto plan = moe::build_moe_expert_group_plan(f.config, 0);
            check(plan.ok() && moe::moe_ffn_weights_match(s.layers[0].ffn, plan.value(),
                                                          f.config.ffn)
                                     .ok(),
                  "a host-split layer matches its plan");
            check(moe::validate_qwen35moe_weights(s, f.config).ok(),
                  "a host-split model passes the model invariants");

            // The host plane must carry the same native payload as the unsplit load's expert
            // of the same local index. Comparing against the full-VRAM plane catches a split
            // that dropped, reordered or reshaped an expert.
            bool bytes_ok = loaded.ok() && loaded.value().layers.size() == s.layers.size();
            for (std::size_t l = 0; bytes_ok && l < s.layers.size(); ++l) {
                const moe::MoeFfnWeights& host_ffn = s.layers[l].ffn;
                const moe::MoeFfnWeights& full_ffn = loaded.value().layers[l].ffn;
                const std::uint32_t vram = host_ffn.expert_w13.experts;
                for (std::uint32_t slot = 0; slot < host_ffn.expert_w13_host.experts; ++slot) {
                    const std::uint32_t expert = vram + slot;
                    const std::size_t codes_batch =
                        host_ffn.expert_w13.codes_batch_stride_bytes;
                    const std::size_t scales_batch =
                        host_ffn.expert_w13.scales_batch_stride_bytes;
                    const std::size_t rows = host_ffn.expert_w13.rows;
                    const auto* host_codes = static_cast<const std::uint8_t*>(
                        host_ffn.expert_w13_host.host_codes) + slot * codes_batch;
                    const auto* host_scales = static_cast<const std::uint8_t*>(
                        host_ffn.expert_w13_host.host_scales) + slot * scales_batch;
                    const auto* host_row_ref = static_cast<const std::uint8_t*>(
                        host_ffn.expert_w13_host.host_row_ref) + slot * rows;
                    const auto* full_codes = full_ffn.expert_w13.codes.data<std::uint8_t>();
                    const auto* full_scales = full_ffn.expert_w13.scales.data<std::uint8_t>();
                    const auto* full_row_ref = full_ffn.expert_w13.row_ref.data<std::uint8_t>();
                    if (std::memcmp(host_codes, full_codes + expert * codes_batch,
                                    codes_batch * 1u) != 0 ||
                        std::memcmp(host_scales, full_scales + expert * scales_batch,
                                    scales_batch * 1u) != 0 ||
                        std::memcmp(host_row_ref, full_row_ref + expert * rows,
                                    rows * 1u) != 0) {
                        bytes_ok = false;
                        break;
                    }
                }
            }
            check(bytes_ok, "the host plane matches the full-VRAM plane for its experts");

            moe::Qwen35MoeLoadOptions too_many;
            too_many.moe_host_experts = kExperts;
            check(!moe::load_qwen35moe_weights((root / "moe").string(), gpu_arena, stream,
                                               too_many)
                       .ok(),
                  "a host count that leaves no VRAM expert is rejected");
        }
    }

    if (loaded.ok()) {
        auto plan = moe::build_moe_expert_group_plan(f.config, 0);
        moe::MoeFfnWeights tampered = loaded.value().layers[0].ffn;
        tampered.expert_w13.codes_batch_stride_bytes += 256u;
        check(!moe::moe_ffn_weights_match(tampered, plan.value(), f.config.ffn).ok(),
              "a tampered w13 batch stride is rejected by the plan check");

        moe::MoeFfnWeights tampered_router = loaded.value().layers[0].ffn;
        tampered_router.router.rows = kExperts - 1u;
        check(!moe::moe_ffn_weights_match(tampered_router, plan.value(), f.config.ffn).ok(),
              "a router that is not [experts, hidden] is rejected");

        moe::Qwen35MoeModelWeights bad_topology = loaded.value();
        bad_topology.layers[0].is_gdn = false;
        check(!moe::validate_qwen35moe_weights(bad_topology, f.config).ok(),
              "a layer whose topology disagrees with the config is rejected");

        moe::Qwen35MoeModelWeights missing_body = loaded.value();
        missing_body.layers[1].attn_q_proj = {};
        check(!moe::validate_qwen35moe_weights(missing_body, f.config).ok(),
              "an attention layer without its self_attn weights is rejected");

        moe::Qwen35MoeModelWeights extra_layer = loaded.value();
        extra_layer.layers.push_back({});
        check(!moe::validate_qwen35moe_weights(extra_layer, f.config).ok(),
              "a layer array that does not match the config length is rejected");
    }

    {
        // The factory holds exactly one family's weights, and an MTP request goes to the
        // MoE loader instead of being refused.
        auto via_factory = shelf::models::load_model_weights((root / "moe").string(), gpu_arena,
                                                             stream);
        check(via_factory.ok(), "load_model_weights picks the MoE loader");
        if (via_factory.ok()) {
            check(shelf::models::model_family(via_factory.value()) ==
                      shelf::models::ModelFamily::Moe,
                  "the factory reports the MoE family");
            check(std::get_if<q35::Qwen35ModelWeights>(&via_factory.value()) == nullptr,
                  "the factory holds no dense weights for a MoE checkpoint");
            const auto* m = std::get_if<moe::Qwen35MoeModelWeights>(&via_factory.value());
            check(m != nullptr && m->layers.size() == kLayers,
                  "the factory holds the MoE layer array");

        }

    }


    fs::remove_all(root, ec);
    gpu_arena.shutdown();
    if (hipStreamDestroy(stream) != hipSuccess)
        check(false, "stream destroy");

    std::printf("test_qwen35moe_model_load: %s (fail=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
