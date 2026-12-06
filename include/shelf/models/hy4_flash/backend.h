#pragma once

#include <shelf/core/status.h>
#include <shelf/models/hy4_flash/generate.h>
#include <shelf/runtime/inference_backend.h>

#include <memory>

namespace shelf::hy4 {

struct Hy4BackendConfig {
    int chunk = 1024;
    int draft_tokens = 0;
    bool adaptive = false;
    bool prefix_cache = false;
    int prefill_decode_interval = 1;
};

Result<std::unique_ptr<runtime::IInferenceBackend>> create_hy4_backend(
    Residency& residency,
    const Hy4BackendConfig& config = {});

}
