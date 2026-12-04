#pragma once

#include <shelf/models/common/qwen_backbone/block_lowering.h>
#include <shelf/models/common/qwen_backbone/head_lowering.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>

namespace shelf {
namespace qwen_hybrid {

using ::shelf::qwen_backbone::emit_hybrid_block;
using ::shelf::qwen_backbone::emit_hybrid_block_attention;
using ::shelf::qwen_backbone::emit_hybrid_block_input_norm;
using ::shelf::qwen_backbone::emit_hybrid_head;
using ::shelf::qwen_backbone::HybridBlockLowering;
using ::shelf::qwen_backbone::HybridBlockOutput;
using ::shelf::qwen_backbone::HybridHeadLowering;
using ::shelf::qwen_backbone::HybridHeadOutput;
using ::shelf::qwen_backbone::make_weight_slot;

}  // namespace qwen_hybrid
}  // namespace shelf
