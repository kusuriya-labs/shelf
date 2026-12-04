#pragma once

#include <shelf/models/common/qwen_backbone/ple/table.h>

namespace shelf {
namespace qwen4exp {

// Qwen3.8-Flash-Next and Qwen4-35B-A3B share one PLE n-gram table. The shared table owns
// both the FP8 E4M3 shard form and the n-gram codebook form; the Qwen4Exp name stays as an
// alias for the existing call sites.
using PleTable = ::shelf::qwen_backbone::PleTable;

}  // namespace qwen4exp
}  // namespace shelf
