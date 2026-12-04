#include <shelf/models/qwen4/moe/config.h>

#include <string>

namespace shelf {
namespace qwen4 {
namespace moe {

Result<Qwen4TextConfig> read_qwen4_moe_text_config(const std::string& model_dir) {
    auto config = read_qwen4_text_config(model_dir);
    if (!config.ok()) return config.status();
    Status st = validate_moe_ffn_config(config.value().ffn);
    if (!st.ok()) return st;
    return config;
}

Status validate_moe_ffn_config(const MoeConfig& ffn) {
    if (!ffn.norm_topk_prob) {
        return Status::unsupported(
            "read_qwen4_text_config: unnormalized top-k routing is not implemented",
            __FILE__, __LINE__);
    }
    if (ffn.num_experts == 0u) {
        return Status::unsupported(
            "read_qwen4_text_config: num_experts must be positive for a routed-expert FFN",
            __FILE__, __LINE__);
    }
    if (ffn.num_experts_per_tok == 0u) {
        return Status::invalid_argument(
            "read_qwen4_text_config: num_experts_per_tok must be positive", __FILE__,
            __LINE__);
    }
    if (ffn.num_experts_per_tok > ffn.num_experts) {
        return Status::invalid_argument(
            "read_qwen4_text_config: num_experts_per_tok exceeds num_experts", __FILE__,
            __LINE__);
    }
    if (ffn.moe_intermediate_size == 0u) {
        return Status::invalid_argument(
            "read_qwen4_text_config: moe_intermediate_size must be positive", __FILE__,
            __LINE__);
    }
    if (ffn.shared_expert_intermediate_size == 0u) {
        return Status::invalid_argument(
            "read_qwen4_text_config: shared_expert_intermediate_size must be positive",
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
