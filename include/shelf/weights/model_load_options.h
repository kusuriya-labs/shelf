#pragma once

#include <shelf/weights/weight_loader.h>

namespace shelf {
namespace weights {

struct ModelLoadOptions {
    bool verify_quantized_payload_crc = false;
    bool vocab_parallel_lm_head = true;
    bool load_embedding = true;
    bool load_lm_head = true;
    bool load_final_norm = true;
    bool quantize_lm_head_int8_w32 = false;
    bool embedding_host_pinned = false;
    WeightLoadOptions weights;
};

}  // namespace weights
}  // namespace shelf
