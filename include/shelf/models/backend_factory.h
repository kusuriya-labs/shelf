#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/inference_backend.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace shelf::models {

Result<std::unique_ptr<runtime::IInferenceBackend>> create_inkling2_backend(
    const std::string& model_dir,
    std::size_t max_tokens,
    std::size_t arena_bytes);

Result<std::unique_ptr<runtime::IInferenceBackend>> create_mistral5_backend(
    const std::string& model_dir,
    const std::vector<int>& devices,
    std::uint32_t max_seq_len,
    std::size_t arena_bytes_per_rank = 0u,
    bool force_bf16_kv = false);

}
