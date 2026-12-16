#include "fixture.h"
#include <utility>

namespace paged_attention_test {

void prefill_tiles() {
    Config c;
    c.rows = 65;
    c.q_heads = 24;
    c.kv_heads = 4;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 257;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = c.num_pages;
    c.max_sequences = 1;
    c.visible_override = 4099;
    c.fp8 = true;
    c.prefill = true;
    c.compare_fp8_prefill = true;
    run_case(c, "fp8 two-head prefill bit exact");
    c.q_heads = 12;
    run_case(c, "fp8 prefill odd group fallback bit exact");
    c.q_heads = 24;
    c.mask_blocks = 1025;
    c.mask_block_shift = 2;
    run_case(c, "fp8 prefill QSA mask fallback bit exact");
    c.mask_blocks = 0;
    c.visible_override = 127;
    run_case(c, "fp8 prefill short fallback bit exact");
    c.num_pages = 513;
    c.block_table_stride = c.num_pages;
    c.rows = 64;
    c.visible_override = 4096;
    run_case(c, "fp8 two-head prefill full tile threshold bit exact");
    c.rows = 128;
    c.q_heads = 4;
    c.kv_heads = 2;
    c.visible_override = 4100;
    run_case(c, "fp8 two-head prefill group2 bit exact");
    c.rows = 96;
    c.q_heads = 16;
    c.kv_heads = 1;
    c.visible_override = 8192;
    run_case(c, "fp8 two-head prefill group16 partial tile full page bit exact");

    for (const auto [qh, kvh] : {
             std::pair{32u, 8u},
             std::pair{16u, 4u},
             std::pair{32u, 4u},
             std::pair{24u, 4u},
             std::pair{16u, 1u}}) {
        for (const bool out_bf16 : {false, true}) {
            c = Config{};
            c.rows = 129;
            c.q_heads = qh;
            c.kv_heads = kvh;
            c.head_dim = 128;
            c.page_tokens = 16;
            c.num_pages = 32;
            c.num_layers = 2;
            c.layer = 1;
            c.block_table_stride = 32;
            c.max_sequences = 4;
            c.pos_offset = 67;
            c.prefill = true;
            c.out_bf16 = out_bf16;
            c.compare_decode = true;
            c.scale = 1.0f / std::sqrt(128.0f);
            char lbl[192];
            std::snprintf(lbl, sizeof(lbl),
                          "bf16 PREFILL hd=128 qh=%u kvh=%u rows=129 pos_off=67 %s",
                          qh, kvh, out_bf16 ? "BF16" : "F32");
            run_case(c, lbl);
        }
    }
    c = Config{};
    c.rows = 17;
    c.q_heads = 32;
    c.kv_heads = 8;
    c.head_dim = 128;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 4;
    c.pos_offset = 17;
    c.prefill = true;
    c.out_bf16 = true;
    c.compare_decode = true;
    run_case(c, "bf16 PREFILL hd=128 tail rows=17 pos_off=17 BF16");
    c.rows = 257;
    c.num_pages = 32;
    c.block_table_stride = 32;
    c.pos_offset = 1;
    c.skip_alternate_pages = true;
    c.mask_blocks = 80;
    c.mask_block_shift = 2;
    run_case(c, "bf16 PREFILL hd=128 masked rows=257 blocks=80 BF16");
    c.out_bf16 = false;
    c.rows = 65;
    c.mask_blocks = 64;
    run_case(c, "bf16 PREFILL hd=128 masked rows=65 blocks=64 F32");
    c.mask_blocks = 0;
    c.pos_offset = 0;
    c.zero_k = true;
    run_case(c, "bf16 PREFILL hd=128 uniform K rows=65");
    c.zero_k = false;
    c.zero_v = true;
    run_case(c, "bf16 PREFILL hd=128 zero V rows=65");

    c = Config{};
    c.rows = 65;
    c.q_heads = 32;
    c.kv_heads = 8;
    c.head_dim = 128;
    c.page_tokens = 16;
    c.num_pages = 257;
    c.num_layers = 1;
    c.layer = 0;
    c.block_table_stride = c.num_pages;
    c.max_sequences = 1;
    c.visible_override = 4099;
    c.fp8 = true;
    c.prefill = true;
    c.compare_fp8_prefill = true;
    run_case(c, "fp8 PREFILL hd=128 two-head bit exact");
    c.visible_override = 127;
    c.compare_fp8_prefill = false;
    c.pos_offset = 17;
    run_case(c, "fp8 PREFILL hd=128 qh=32 kvh=8 rows=65");
    c.mask_blocks = 64;
    c.mask_block_shift = 2;
    run_case(c, "fp8 PREFILL hd=128 masked rows=65");

    for (const auto [qh, kvh] : {
             std::pair{16u, 2u},
             std::pair{24u, 4u},
             std::pair{12u, 4u},
             std::pair{8u, 8u}}) {
        for (const bool out_bf16 : {false, true}) {
            c = Config{};
            c.rows = 131;
            c.q_heads = qh;
            c.kv_heads = kvh;
            c.head_dim = 256;
            c.page_tokens = 16;
            c.num_pages = 32;
            c.num_layers = 2;
            c.layer = 1;
            c.block_table_stride = 32;
            c.max_sequences = 4;
            c.pos_offset = 67;
            c.prefill = true;
            c.out_bf16 = out_bf16;
            c.compare_decode = true;
            c.scale = 1.0f / std::sqrt(256.0f);
            char lbl[192];
            std::snprintf(lbl, sizeof(lbl),
                          "bf16 PREFILL hd=256 qh=%u kvh=%u rows=131 pos_off=67 %s",
                          qh, kvh, out_bf16 ? "BF16" : "F32");
            run_case(c, lbl);
        }
    }
    c = Config{};
    c.rows = 17;
    c.q_heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.page_tokens = 16;
    c.num_pages = 16;
    c.block_table_stride = 16;
    c.max_sequences = 4;
    c.pos_offset = 17;
    c.prefill = true;
    c.out_bf16 = true;
    c.compare_decode = true;
    c.scale = 1.0f / std::sqrt(256.0f);
    run_case(c, "bf16 PREFILL hd=256 tail rows=17 pos_off=17 BF16");
    c.rows = 65;
    c.pos_offset = 0;
    c.out_bf16 = false;
    run_case(c, "bf16 PREFILL hd=256 nonaligned rows=65 pos_off=0 F32");
    c.rows = 191;
    c.num_pages = 32;
    c.block_table_stride = 32;
    c.pos_offset = 19;
    c.skip_alternate_pages = true;
    c.mask_blocks = 80;
    c.mask_block_shift = 2;
    c.out_bf16 = true;
    run_case(c, "bf16 PREFILL hd=256 masked rows=191 pos_off=19 BF16");
    {
        ::shelf::kernel::PagedAttentionCommonArgs bad{};
        bad.rows = 64u;
        bad.head_dim = 64u;
        bad.page_tokens = 16u;
        bad.q_heads = 8u;
        bad.kv_heads = 4u;
        bad.block_table_stride = 4u;
        bad.num_pages = 4u;
        const uint32_t dummy = 0u;
        bad.q = reinterpret_cast<const shelf::bf16_t*>(&dummy);
        bad.output = const_cast<uint32_t*>(&dummy);
        bad.row_sequence_slots = &dummy;
        bad.row_positions = &dummy;
        bad.block_tables = &dummy;
        result.check(::shelf::kernel::launch_attention_paged_prefill_bf16(
                  bad, reinterpret_cast<const shelf::bf16_t*>(&dummy),
                  reinterpret_cast<const shelf::bf16_t*>(&dummy), 0) == hipErrorInvalidValue,
              "bf16 PREFILL rejects unsupported head_dim=64");
    }
}

}
