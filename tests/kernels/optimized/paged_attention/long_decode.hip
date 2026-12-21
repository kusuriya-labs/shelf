#include "fixture.h"

namespace paged_attention_test {

void long_decode() {
    Config c;
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 128;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 128;
    c.max_sequences = 1;
    c.visible_override = 8192;
    c.zero_k = true;
    run_case(c, "bf16 DECODE uniform K visible=8192");
    c.zero_k = false;
    c.zero_v = true;
    run_case(c, "bf16 DECODE zero V visible=8192");
    c = Config{};
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 128;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 128;
    c.max_sequences = 1;
    c.visible_override = 8192;
    c.fp8 = true;
    c.zero_k = true;
    run_case(c, "fp8 DECODE uniform K visible=8192");
    c.zero_k = false;
    c.zero_v = true;
    run_case(c, "fp8 DECODE zero V visible=8192");
    c = Config{};
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 128;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 128;
    c.max_sequences = 1;
    c.visible_override = 8192;
    run_case(c, "bf16 DECODE long visible=8192 hd=256 rows=1");
    c = Config{};
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 128;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 128;
    c.max_sequences = 1;
    c.visible_override = 4097;
    run_case(c, "bf16 DECODE long visible=4097 hd=256 rows=1");
    c = Config{};
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 512;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 512;
    c.max_sequences = 1;
    c.visible_override = 32768;
    run_case(c, "bf16 DECODE long visible=32768 hd=256 rows=1");

    // Qwen3.8-27B TP=2 local geometry: q_heads=12, kv_heads=2, head_dim=256, page=16.
    c = Config{};
    c.rows = 1;
    c.q_heads = 12;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 16;
    c.max_sequences = 1;
    c.visible_override = 64;
    run_case(c, "bf16 TP2 DECODE qh=12 kvh=2 hd=256 page=16 vis=64 rows=1");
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
    c.max_sequences = 8;
    c.prefill = true;
    run_case(c, "bf16 TP2 PREFILL qh=12 kvh=2 hd=256 page=16 rows=64");
    c = Config{};
    c.rows = 1;
    c.q_heads = 12;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 64;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 64;
    c.max_sequences = 1;
    c.visible_override = 2048;
    run_case(c, "bf16 TP2 DECODE qh=12 kvh=2 hd=256 page=64 vis=2048 rows=1");

    // Hybrid MoE local geometry: q_heads=16, kv_heads=2 (q_per_kv 8), head_dim=256.
    // The split body and the reduce are instantiated per q_per_kv, so this is the case that
    // pairs them for 8; a wrong pairing reads the partials with the wrong stride.
    c = Config{};
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 128;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 128;
    c.max_sequences = 1;
    c.visible_override = 8192;
    run_case(c, "bf16 MOE DECODE qh=16 kvh=2 hd=256 page=64 vis=8192 rows=1");
    c.visible_override = 4096;
    run_case(c, "bf16 MOE DECODE qh=16 kvh=2 hd=256 page=64 vis=4096 rows=1");
    c.visible_override = 64;
    run_case(c, "bf16 MOE DECODE qh=16 kvh=2 hd=256 page=64 vis=64 rows=1");

    c = Config{};
    c.rows = 1;
    c.q_heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 64;
    c.num_pages = 128;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = 128;
    c.max_sequences = 1;
    c.fp8 = true;
    c.visible_override = 8192;
    run_case(c, "fp8 MOE DECODE qh=16 kvh=2 hd=256 page=64 vis=8192 rows=1");
    c.visible_override = 4096;
    run_case(c, "fp8 MOE DECODE qh=16 kvh=2 hd=256 page=64 vis=4096 rows=1");
    c.visible_override = 64;
    run_case(c, "fp8 MOE DECODE qh=16 kvh=2 hd=256 page=64 vis=64 rows=1");

    for (bool fp8 : {false, true}) {
        for (bool out_bf16 : {false, true}) {
            c = Config{};
            c.rows = 1;
            c.q_heads = 32;
            c.kv_heads = 2;
            c.head_dim = 128;
            c.page_tokens = 16;
            c.num_pages = 258;
            c.num_layers = 1;
            c.layer = 0;
            c.block_table_stride = 258;
            c.max_sequences = 1;
            c.fp8 = fp8;
            c.out_bf16 = out_bf16;
            c.visible_override = 2048;
            run_case(c, fp8 ? (out_bf16 ? "fp8 d128_q16 vis=2048 bf16" : "fp8 d128_q16 vis=2048 f32")
                            : (out_bf16 ? "bf16 d128_q16 vis=2048 bf16" : "bf16 d128_q16 vis=2048 f32"));
            c.visible_override = 4097;
            run_case(c, fp8 ? (out_bf16 ? "fp8 d128_q16 vis=4097 bf16" : "fp8 d128_q16 vis=4097 f32")
                            : (out_bf16 ? "bf16 d128_q16 vis=4097 bf16" : "bf16 d128_q16 vis=4097 f32"));
            c.sliding_window = 2048;
            run_case(c, fp8 ? (out_bf16 ? "fp8 d128_q16 swa=2048 bf16" : "fp8 d128_q16 swa=2048 f32")
                            : (out_bf16 ? "bf16 d128_q16 swa=2048 bf16" : "bf16 d128_q16 swa=2048 f32"));
        }
        c = Config{};
        c.rows = 4;
        c.q_heads = 32;
        c.kv_heads = 2;
        c.head_dim = 128;
        c.page_tokens = 16;
        c.num_pages = 256;
        c.num_layers = 1;
        c.layer = 0;
        c.block_table_stride = 64;
        c.max_sequences = 4;
        c.fp8 = fp8;
        c.visible_override = 1024;
        run_case(c, fp8 ? "fp8 d128_q16 rows=4 vis=1024" : "bf16 d128_q16 rows=4 vis=1024");
        c = Config{};
        c.rows = 1;
        c.q_heads = 32;
        c.kv_heads = 2;
        c.head_dim = 128;
        c.page_tokens = 64;
        c.num_pages = 16;
        c.num_layers = 1;
        c.layer = 0;
        c.block_table_stride = 16;
        c.max_sequences = 1;
        c.fp8 = fp8;
        c.visible_override = 530;
        run_case(c, fp8 ? "fp8 d128_q16 page=64 vis=530" : "bf16 d128_q16 page=64 vis=530");
    }
}

}
