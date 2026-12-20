#pragma once

#include "../../../support/test_harness.h"
#include <shelf/kernels/optimized/attention/paged_attention.h>

namespace paged_attention_test {

inline shelf_test::TestContext result;
inline int skipped_cases = 0;
inline bool g_wmma12 = false;

struct Config {
    uint32_t q_heads = 8;
    uint32_t kv_heads = 4;
    uint32_t head_dim = 64;
    uint32_t page_tokens = 4;
    uint32_t num_pages = 8;
    uint32_t num_layers = 2;
    uint32_t layer = 1;
    uint32_t block_table_stride = 8;
    uint32_t max_sequences = 4;
    uint32_t visible_override = 0;
    uint32_t pos_offset = 0;
    uint32_t rows = 8;
    bool fp8 = false;
    bool prefill = false;
    bool out_bf16 = false;
    bool compare_decode = false;
    bool skip_alternate_pages = false;
    bool compare_fp8_prefill = false;
    bool zero_k = false;
    bool zero_v = false;
    float scale = 0.125f;
    uint32_t seed = 1;
    bool tree = false;
    uint32_t tree_committed_end = 0;
    // QSA block selection: one bit per indexer block of (1 << mask_block_shift) tokens.
    // Zero disables the mask.
    uint32_t mask_blocks = 0;
    uint32_t mask_block_shift = 0;
    uint32_t sliding_window = 0;
};

bool run_case(const Config& cfg, const char* label);
void basic();
void long_decode();
void qsa();
void qsa_mask_word_boundary();
void prefill_tiles();

}
