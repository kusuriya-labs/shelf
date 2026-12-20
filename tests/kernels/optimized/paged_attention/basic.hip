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
