#include "fixture.h"
#include <utility>

namespace paged_attention_test {

void basic() {
    Config c;
    for (const auto rows : {3u, 4u, 8u, 31u, 32u, 33u}) {
        c = Config{};
        c.q_heads = 16;
        c.head_dim = 128;
        c.page_tokens = 16;
        c.rows = rows;
        c.visible_override = 33;
        for (bool bf16 : {false, true}) {
            c.out_bf16 = bf16;
            c.fp8 = false;
            run_case(c, bf16 ? "bf16 GQA4 d128 to bf16" : "bf16 GQA4 d128 to f32");
            c.fp8 = true;
            run_case(c, bf16 ? "fp8 GQA4 d128 to bf16" : "fp8 GQA4 d128 to f32");
        }
    }
    for (const auto vis : {1u, 15u, 16u, 17u, 48u}) {
        c = Config{};
        c.q_heads = 16;
        c.kv_heads = 4;
        c.head_dim = 128;
        c.page_tokens = 16;
        c.num_pages = 8;
        c.block_table_stride = 8;
        c.rows = 32;
        c.visible_override = vis;
        c.fp8 = true;
        c.out_bf16 = true;
        run_case(c, "fp8 GQA4 d128 page boundaries");
    }
    for (const auto rows : {128u, 256u}) {
        c = Config{};
        c.q_heads = 16;
        c.kv_heads = 4;
        c.head_dim = 128;
        c.page_tokens = 16;
        c.num_pages = 32;
        c.block_table_stride = 32;
        c.max_sequences = 8;
        c.rows = rows;
        c.prefill = true;
        c.fp8 = true;
        for (bool bf16 : {false, true}) {
            c.out_bf16 = bf16;
            run_case(c, bf16 ? "fp8 PREFILL d128 to bf16" : "fp8 PREFILL d128 to f32");
        }
    }
    for (const bool prefill : {false, true}) {
        for (const bool fp8 : {false, true}) {
            c = Config{};
            c.q_heads = 16;
            c.kv_heads = 4;
            c.head_dim = 128;
            c.page_tokens = 16;
            c.num_pages = 32;
            c.block_table_stride = 32;
            c.max_sequences = 8;
            c.rows = prefill ? 128u : 32u;
            c.pos_offset = prefill ? 16u : 0u;
            c.visible_override = prefill ? 0u : 64u;
            c.sliding_window = 24u;
            c.prefill = prefill;
            c.fp8 = fp8;
            c.out_bf16 = true;
            run_case(c, prefill ? (fp8 ? "fp8 PREFILL d128 SWA" : "bf16 PREFILL d128 SWA")
                                : (fp8 ? "fp8 GQA4 d128 SWA" : "bf16 GQA4 d128 SWA"));
        }
    }
    {
        c = Config{};
        c.q_heads = 16;
        c.kv_heads = 4;
        c.head_dim = 128;
        c.page_tokens = 16;
        c.num_pages = 16;
        c.block_table_stride = 16;
        c.max_sequences = 4;
        c.rows = 8u;
        c.visible_override = 64u;
        c.sliding_window = 24u;
        c.fp8 = true;
        c.out_bf16 = true;
        run_case(c, "fp8 d128 small-batch SWA");
    }
    for (const auto [qh, kvh] : {std::pair{16u, 1u}, std::pair{24u, 4u}, std::pair{32u, 4u}}) {
        for (const auto rows : {1u, 23u}) {
            c = Config{};
            c.q_heads = qh; c.kv_heads = kvh; c.head_dim = 128;
            c.page_tokens = 16; c.num_pages = 16; c.block_table_stride = 16;
            c.rows = rows;
            run_case(c, "PLaMo partial-head BF16 attention");
        }
    }
    c = Config{};
    c.rows = 8;
    run_case(c, "bf16 GQA qh=8 kvh=4 hd=64 rows=8 causal");
    c = Config{};
    c.rows = 8;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.tree = true;
    c.tree_committed_end = 32;
    run_case(c, "bf16 tree visibility committed=32 rows=8 garbage excluded");
    c.fp8 = true;
    run_case(c, "fp8 tree visibility committed=32 rows=8 garbage excluded");
    c = Config{};
    c.rows = 1;
    c.q_heads = 4;
    c.kv_heads = 4;
    c.head_dim = 128;
    run_case(c, "bf16 MHA qh=kvh=4 hd=128 decode rows=1");
    c = Config{};
    c.rows = 16;
    c.q_heads = 8;
    c.kv_heads = 2;
    c.head_dim = 32;
    c.page_tokens = 8;
    run_case(c, "bf16 GQA qh=8 kvh=2 hd=32 page=8 rows=16");
    c = Config{};
    c.rows = 8;
    c.fp8 = true;
    run_case(c, "fp8 GQA qh=8 kvh=4 hd=64 rows=8 causal");
    c = Config{};
    c.rows = 1;
    c.fp8 = true;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 128;
    run_case(c, "fp8 GQA qh=4 kvh=2 hd=128 decode rows=1");
    c = Config{};
    c.rows = 24;
    c.q_heads = 16;
    c.kv_heads = 4;
    c.head_dim = 64;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    run_case(c, "bf16 real-ish qh=16 kvh=4 hd=64 page=16 rows=24");
    c = Config{};
    c.rows = 4;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    run_case(c, "bf16 PREFILL qh=4 kvh=2 hd=256 page=16 rows=4");
    c = Config{};
    c.rows = 64;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    run_case(c, "bf16 PREFILL qh=4 kvh=2 hd=256 page=16 rows=64");
    c = Config{};
    c.rows = 4;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    c.fp8 = true;
    run_case(c, "fp8 PREFILL qh=4 kvh=2 hd=256 page=16 rows=4");
    c = Config{};
    c.rows = 64;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    c.fp8 = true;
    run_case(c, "fp8 PREFILL qh=4 kvh=2 hd=256 page=16 rows=64");
    c = Config{};
    c.rows = 64;
    c.q_heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    c.fp8 = true;
    run_case(c, "fp8 PREFILL qh=16 kvh=2 hd=256 page=16 rows=64");
    c = Config{};
    c.rows = 64;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    c.zero_k = true;
    run_case(c, "bf16 PREFILL uniform K rows=64");
    c.zero_k = false;
    c.zero_v = true;
    run_case(c, "bf16 PREFILL zero V rows=64");
    c = Config{};
    c.rows = 64;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 8;
    c.prefill = true;
    c.fp8 = true;
    c.zero_k = true;
    run_case(c, "fp8 PREFILL uniform K rows=64");
    c.zero_k = false;
    c.zero_v = true;
    run_case(c, "fp8 PREFILL zero V rows=64");
}

}
