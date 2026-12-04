#pragma once
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>

#include <cstddef>
#include <string>

namespace shelf {
namespace qwen_hybrid {

// The dense FFN of one layer: one intermediate width shared by gate_proj, up_proj and
// down_proj. A model whose FFN is a routed-expert section declares that section instead.
struct DenseFfnConfig {
    std::size_t intermediate_size = 0;
};

// The hybrid backbone plus a dense FFN. This is the config of a dense hybrid checkpoint;
// the backbone fields come from the shared reader and only `intermediate_size` is added.
struct QwenHybridTextConfig : QwenHybridConfig {
    DenseFfnConfig ffn;
};

Result<QwenHybridTextConfig> read_qwen_hybrid_text_config(const std::string& model_dir);

}  // namespace qwen_hybrid
}  // namespace shelf
