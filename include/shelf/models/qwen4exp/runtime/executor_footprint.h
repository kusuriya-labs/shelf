#pragma once

#include <shelf/models/common/qwen4_hybrid/executor_footprint.h>

namespace shelf {
namespace qwen4exp {

// The Qwen4 grouped-executor footprint is shared with Qwen4-MoE.
using ::shelf::qwen4_hybrid::mtp_grouped_executor_bytes;

}  // namespace qwen4exp
}  // namespace shelf
