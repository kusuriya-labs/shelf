#pragma once

#include <shelf/models/common/qwen_backbone/head_lowering.h>

namespace shelf {
namespace qwen_hybrid {

using ::shelf::qwen_backbone::emit_hybrid_head;
using ::shelf::qwen_backbone::HybridHeadLowering;
using ::shelf::qwen_backbone::HybridHeadOutput;

}  // namespace qwen_hybrid
}  // namespace shelf
