#pragma once
#include <shelf/models/common/qwen_hybrid/text_config.h>

namespace shelf {
namespace qwen35 {

// The dense hybrid config and its reader are shared by every dense Qwen hybrid checkpoint.
// The Qwen35 names stay as aliases for the existing call sites.
using DenseFfnConfig = ::shelf::qwen_hybrid::DenseFfnConfig;
using Qwen35TextConfig = ::shelf::qwen_hybrid::QwenHybridTextConfig;

using ::shelf::qwen_hybrid::read_qwen_hybrid_text_config;

inline Result<Qwen35TextConfig> read_qwen35_text_config(const std::string& model_dir) {
    return read_qwen_hybrid_text_config(model_dir);
}

}  // namespace qwen35
}  // namespace shelf
