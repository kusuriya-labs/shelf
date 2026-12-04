#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/qwen4/moe/model.h>

#include <utility>

namespace shelf {
namespace qwen4 {
namespace moe {

Qwen4MoeModel::Qwen4MoeModel(RankWeights&& weights,
                             qwen4::Qwen4TextConfig config)
    : weights_(std::move(weights)), config_(std::move(config)) {}

Result<Qwen4MoeModel> Qwen4MoeModel::load_from_safetensors(
    const std::string& model_dir, std::uint32_t tp_size, std::uint32_t tp_rank,
    gpu::GpuArena& arena, hipStream_t stream, const LoadOptions& options_in,
    std::uint32_t ep_size, std::uint32_t ep_rank) {
    auto config = qwen4::moe::read_qwen4_moe_text_config(model_dir);
    if (!config.ok()) return config.status();

    LoadOptions options = options_in;
    options.tp_size = tp_size;
    options.tp_rank = tp_rank;
    options.ep_size = ep_size == 0u ? options_in.ep_size : ep_size;
    options.ep_rank = ep_rank;
    auto weights = load_rank(model_dir, arena, stream, options);
    if (!weights.ok()) return weights.status();

    const std::uint32_t backbone_tp_size =
        options.backbone_tp_size != 0u ? options.backbone_tp_size : tp_size;
    const std::uint32_t backbone_tp_rank =
        options.backbone_tp_size != 0u ? options.backbone_tp_rank : tp_rank;
    Status valid = validate_rank(weights.value(), config.value(), backbone_tp_size,
                                 backbone_tp_rank, options.ep_size, options.ep_rank,
                                 tp_size);
    if (!valid.ok()) return valid;
    return adopt(weights.release(), config.release(), model_dir);
}

Result<Qwen4MoeModel> Qwen4MoeModel::adopt(RankWeights&& weights,
                                          qwen4::Qwen4TextConfig config,
                                          const std::string& model_dir) {
    Qwen4MoeModel model(std::move(weights), std::move(config));
    if (!model.config_.ple.layer_ids.empty()) {
        if (model_dir.empty()) {
            return Status::invalid_argument("PLE layers require a model directory",
                                            __FILE__, __LINE__);
        }
        auto geometry = qwen4::make_qwen4_ple_geometry(model.config_);
        if (!geometry.ok()) return geometry.status();
        auto table = qwen_backbone::PleTable::load_shared(model_dir, geometry.value());
        if (!table.ok()) return table.status();
        model.ple_table_ = table.release();
    }
    return model;
}

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
