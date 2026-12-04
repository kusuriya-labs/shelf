#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>

#include <string>

namespace shelf {
namespace qwen4 {
namespace moe {

// The routed-expert FFN policy. The architecture config carries the numbers; whether a
// checkpoint's routed FFN is implemented is decided here, so the shared Qwen4 geometry
// reader does not require an expert FFN to exist.
//
// The current public checkpoints always pass this validation, and the MoE loaders call it
// before opening a tensor.
Status validate_moe_ffn_config(const MoeConfig& ffn);

// Reads the Qwen4 geometry and then validates its routed-expert section. This is the
// entry the Qwen4 MoE checkpoint paths use; the geometry-only reader stays available for
// a checkpoint whose FFN is not a routed-expert one.
Result<Qwen4TextConfig> read_qwen4_moe_text_config(const std::string& model_dir);

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
