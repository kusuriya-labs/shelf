#include "fixture.h"
#include <initializer_list>

namespace paged_attention_test {

void qsa() {
    Config c;
    c.rows = 16;
    c.q_heads = 12;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 16;
    c.max_sequences = 2;
    c.visible_override = 256;
    c.mask_blocks = 64u;
    c.mask_block_shift = 2u;
    run_case(c, "bf16 QSA MASKED DECODE qh=12 kvh=2 hd=256 page=16 vis=256 blocks=64 rows=16");
    c.fp8 = true;
    run_case(c, "fp8 QSA MASKED DECODE qh=12 kvh=2 hd=256 page=16 vis=256 blocks=64 rows=16");
    c = Config{};
    c.rows = 64;
    c.q_heads = 12;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 16;
    c.max_sequences = 4;
    c.mask_blocks = 64u;
    c.mask_block_shift = 2u;
    c.prefill = true;
    run_case(c, "bf16 QSA MASKED PREFILL qh=12 kvh=2 hd=256 page=16 blocks=64 rows=64");
    c.fp8 = true;
    run_case(c, "fp8 QSA MASKED PREFILL qh=12 kvh=2 hd=256 page=16 blocks=64 rows=64");
    c = Config{};
    c.rows = 1;
    c.q_heads = 12;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 32;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 32;
    c.max_sequences = 1;
    c.visible_override = 2048;
    c.mask_blocks = 512u;
    c.mask_block_shift = 2u;
    run_case(c, "bf16 QSA MASKED DECODE qh=12 kvh=2 hd=256 page=64 vis=2048 blocks=512");
    c.fp8 = true;
    run_case(c, "fp8 QSA MASKED DECODE qh=12 kvh=2 hd=256 page=64 vis=2048 blocks=512");
}

void qsa_mask_word_boundary() {
    Config c;
    c.q_heads = 12;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.rows = 3;
    c.page_tokens = 16;
    c.num_pages = c.block_table_stride = 9;
    c.visible_override = 132;
    c.mask_block_shift = 2;
    for (uint32_t blocks : {31u, 32u, 33u}) {
        c.mask_blocks = blocks;
        run_case(c, "QSA mask word boundary");
    }
}

}
