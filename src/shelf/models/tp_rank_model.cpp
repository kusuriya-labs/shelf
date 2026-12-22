#include <shelf/models/tp_rank_model.h>
#include <shelf/models/tp_group.h>

#include <shelf/models/model_descriptor.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <cstdio>

namespace shelf::models {
namespace {

namespace q35r = shelf::runtime;

}

std::optional<ModelRuntimeInfo> rank_runtime_info(
    const shelf::runtime::TpRankModel* model) {
    const TpRankModel* concrete = as_model_tp_rank(model);
    if (concrete == nullptr) return std::nullopt;
    auto build = [](const auto& tc) -> ModelRuntimeInfo {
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
        info.has_recurrent_state = topo.gdn_layers > 0u;
        return info;
    };
    if (concrete->qwen4moe_model() != nullptr) return build(concrete->qwen4moe_model()->text_config());
    if (concrete->qwen4exp_model() != nullptr) return build(concrete->qwen4exp_model()->text_config());
    if (concrete->dense_model() != nullptr) return build(concrete->dense_model()->text_config());
    if (concrete->muse_glimmer_model() != nullptr) {
        const auto& cfg = concrete->muse_glimmer_model()->config;
        std::uint32_t num_global = 0u;
        std::uint32_t num_swa = 0u;
        for (std::size_t i = 0u; i < cfg.num_hidden_layers; ++i) {
            if (cfg.is_sliding(i)) ++num_swa;
            else ++num_global;
        }
        ModelRuntimeInfo info{};
        info.vocab_size = static_cast<std::uint32_t>(cfg.vocab_size);
        info.hidden_size = static_cast<std::uint32_t>(cfg.hidden_size);
        info.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        info.num_full_attention_layers =
            (num_swa > 0u && num_global > 0u) ? num_global : static_cast<std::uint32_t>(cfg.num_hidden_layers);
        info.max_position_embeddings = static_cast<std::uint32_t>(cfg.max_position_embeddings);
        info.num_attention_heads = static_cast<std::uint32_t>(cfg.num_attention_heads);
        info.num_kv_heads = static_cast<std::uint32_t>(cfg.num_key_value_heads);
        info.head_dim = static_cast<std::uint32_t>(cfg.head_dim);
        info.stop_tokens = cfg.stop_tokens;
        info.supports_prefix_cache = true;
        info.has_recurrent_state = false;
        return info;
    }
    return std::nullopt;
}

Status select_tp_rank_model(q35r::TpCoordinatorConfig& config) {
    if (config.build_rank_model != nullptr) {
        return Status::invalid_argument("tp coordinator already has a rank model builder",
                                        __FILE__, __LINE__);
    }
    auto desc_res = find_model_descriptor(config.model_dir);
    if (!desc_res.ok()) {
        return Status::unsupported(desc_res.status().message().c_str(), __FILE__, __LINE__);
    }
    const ModelDescriptor* desc = desc_res.value();
    if (desc->select_tp_rank_builder == nullptr) {
        return Status::unsupported("tensor parallel is not supported", __FILE__, __LINE__);
    }
    Status st = desc->select_tp_rank_builder(config.model_dir, config);
    if (!st.ok()) return st;
    std::fprintf(stderr, "TP_COMBINE_BACKEND=%s\n",
                 config.combine_backend == ::shelf::runtime::TpCombineBackend::StreamSignal
                     ? "stream-signal"
                     : "event");
    return Status::make_ok();
}

Result<TpGroup> TpGroup::create(const q35r::TpCoordinatorConfig& config_in) {
    q35r::TpCoordinatorConfig config = config_in;
    Status selected = select_tp_rank_model(config);
    if (!selected.ok()) return selected;

    auto coordinator_result = q35r::TpCoordinator::create(config);
    if (!coordinator_result.ok()) return coordinator_result.status();

    TpGroup group;
    group.coordinator_ = coordinator_result.release();
    const q35r::TpRankRuntime& rank0 = group.coordinator_->rank(0);
    const TpRankModel* model = as_model_tp_rank(rank0.rank_model());
    if (model == nullptr) {
        return Status::invalid_state("tp rank 0 built no model", __FILE__, __LINE__);
    }
    if (model->qwen4moe_model() == nullptr && model->qwen4exp_model() == nullptr &&
        model->dense_model() == nullptr && model->muse_glimmer_model() == nullptr) {
        return Status::invalid_state("tp rank 0's model names no family", __FILE__, __LINE__);
    }
    group.model_.emplace(LoadedModel::borrow_rank_model(*model));
    return group;
}

}
