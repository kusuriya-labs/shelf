#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>

#include <utility>

namespace shelf {
namespace qwen4 {
namespace exp {

Qwen4ExpModel::Qwen4ExpModel(Qwen4ExpRankWeights&& weights, Qwen4TextConfig config)
    : weights_(std::move(weights)), config_(std::move(config)) {}

Result<Qwen4ExpModel> Qwen4ExpModel::load_from_safetensors(
    const std::string& model_dir, std::uint32_t tp_size, std::uint32_t tp_rank,
    gpu::GpuArena& arena, hipStream_t stream, const Qwen4ExpLoadOptions& options_in) {
    auto config = moe::read_qwen4_moe_text_config(model_dir);
    if (!config.ok()) return config.status();

    Qwen4ExpLoadOptions options = options_in;
    options.tp_size = tp_size;
    options.tp_rank = tp_rank;
    auto weights = load_qwen4exp_rank(model_dir, arena, stream, options);
    if (!weights.ok()) return weights.status();

    Status valid = options.stage.enabled
        ? validate_qwen4exp_stage(weights.value(), config.value(), options.stage)
        : validate_qwen4exp_rank(weights.value(), config.value(), tp_size, tp_rank,
                                 options.lm_head_tp_size, options.lm_head_tp_rank);
    if (!valid.ok()) return valid;
    return adopt(weights.release(), config.release(), model_dir);
}

Result<Qwen4ExpModel> Qwen4ExpModel::adopt(Qwen4ExpRankWeights&& weights,
                                           Qwen4TextConfig config,
                                           const std::string& model_dir) {
    Qwen4ExpModel model(std::move(weights), std::move(config));
    if (!model.config_.ple.layer_ids.empty()) {
        if (model_dir.empty()) {
            return Status::invalid_argument("PLE layers require a model directory", __FILE__, __LINE__);
        }
        auto geometry = qwen4::make_qwen4_ple_geometry(model.config_);
        if (!geometry.ok()) return geometry.status();
        auto table = PleTable::load_shared(model_dir, geometry.value());
        if (!table.ok()) return table.status();
        model.ple_table_ = table.release();
    }
    return model;
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
