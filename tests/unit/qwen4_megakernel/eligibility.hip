#include "fixture.h"

namespace qwen4_megakernel_test {

void test_eligibility_contract() {
    shelf::execution::HostExecutionContext ctx{};
    ctx.role = rt::ExecutionRole::Decode;
    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);

    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx),
          "shape-only gate accepts a decode batch");

    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "0", 1);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "env=0 disables megakernel");
    setenv("SHELF_QWEN4_35B_MEGAKERNEL", "1", 1);
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "env=1 enables megakernel");

    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "ROTG4 KV accepted");

    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "FP8 KV rejected");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);

    ctx.actual_rows = 2u;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=2 mismatched num_requests rejected");
    ctx.num_requests = 2u;
    ctx.num_decode_requests = 2u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=2 BatchDecode accepted");
    setenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL", "0", 1);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=2 disabled when batch env=0");
    unsetenv("SHELF_QWEN4_35B_BATCH_MEGAKERNEL");
    ctx.actual_rows = 7u;
    ctx.num_requests = 7u;
    ctx.num_decode_requests = 7u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=7 BF16 BatchDecode accepted");
    ctx.actual_rows = 8u;
    ctx.num_requests = 8u;
    ctx.num_decode_requests = 8u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=8 BF16 BatchDecode accepted");
    ctx.actual_rows = 16u;
    ctx.num_requests = 16u;
    ctx.num_decode_requests = 16u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=16 BF16 BatchDecode accepted");
    ctx.actual_rows = 17u;
    ctx.num_requests = 17u;
    ctx.num_decode_requests = 17u;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=17 BF16 rejected");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
    ctx.actual_rows = 16u;
    ctx.num_requests = 16u;
    ctx.num_decode_requests = 16u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=16 ROTG4 BatchDecode accepted");
    ctx.actual_rows = 17u;
    ctx.num_requests = 17u;
    ctx.num_decode_requests = 17u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=17 ROTG4 BatchDecode accepted");
    ctx.actual_rows = 64u;
    ctx.num_requests = 64u;
    ctx.num_decode_requests = 64u;
    check(shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=64 ROTG4 BatchDecode accepted");
    ctx.actual_rows = 65u;
    ctx.num_requests = 65u;
    ctx.num_decode_requests = 65u;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "B=65 ROTG4 BatchDecode rejected");
    ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);
    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;

    ctx.role = rt::ExecutionRole::Prefill;
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx), "Prefill rejected");
    ctx.role = rt::ExecutionRole::Decode;

    setenv("SHELF_QWEN35_KERNEL_MODE", "correctness", 1);
    check(!shelf::qwen4::qwen4_35b_megakernel_eligible(ctx),
          "SHELF_QWEN35_KERNEL_MODE=correctness disables megakernel");
    unsetenv("SHELF_QWEN35_KERNEL_MODE");

    {
        int dummy = 1;
        auto* fake_bf16 = reinterpret_cast<shelf::bf16_t*>(&dummy);
        auto* fake_u32 = reinterpret_cast<uint32_t*>(&dummy);
        auto* fake_i32 = reinterpret_cast<int32_t*>(&dummy);
        auto* fake_f32 = reinterpret_cast<float*>(&dummy);

        shelf::execution::HostExecutionContext hctx = ctx;
        hctx.spec.gdn_spec_history.conv_history = fake_bf16;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "GDN conv_history disables megakernel");
        hctx = ctx;
        hctx.spec.gdn_spec_history.capture_rows = 1u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "GDN capture_rows disables megakernel");
        hctx = ctx;
        hctx.spec.gdn_compact.delta = fake_f32;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "GDN compact log disables megakernel");
        hctx = ctx;
        hctx.spec.qsa_spec_history.partial = fake_bf16;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "QSA spec_history disables megakernel");
        hctx = ctx;
        hctx.spec.qsa_replay.row_map = fake_i32;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "QSA replay disables megakernel");
        hctx = ctx;
        hctx.spec.ple_conv_history.store = fake_bf16;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "PLE conv_history disables megakernel");
        hctx = ctx;
        hctx.external_output_count = 4u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=4 eligible");
        hctx.external_output_count = 5u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=5 (wide hidden) eligible");
        hctx.external_output_count = 4u + shelf::kernel::kQwen4_35bMaxTaps + 1u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=13 (8 taps + wide hidden) eligible");
        hctx.external_output_count = 4u + shelf::kernel::kQwen4_35bMaxTaps + 2u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "external_output_count=14 rejected");
        hctx.external_output_count = 4u;
        hctx.prefix_capture_count = 1u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(hctx),
              "prefix_capture_count!=0 disables megakernel");
        (void)fake_u32;
    }

    unsetenv("SHELF_QWEN4_35B_MEGAKERNEL");
    unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");

    {
        int dummy = 1;
        auto* fake_bf16 = reinterpret_cast<shelf::bf16_t*>(&dummy);
        auto* fake_u32 = reinterpret_cast<uint32_t*>(&dummy);
        auto* fake_f32 = reinterpret_cast<float*>(&dummy);

        shelf::execution::HostExecutionContext vctx{};
        vctx.role = rt::ExecutionRole::Verify;
        vctx.actual_rows = 3u;
        vctx.num_requests = 1u;
        vctx.num_decode_requests = 0u;
        vctx.num_verify_requests = 1u;
        vctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);
        vctx.spec.gdn_compact.defer_state_store = 1u;
        vctx.spec.gdn_compact.delta = fake_f32;
        vctx.spec.gdn_compact.k = fake_f32;
        vctx.spec.gdn_compact.a = fake_f32;
        vctx.spec.gdn_spec_history.conv_history = fake_bf16;
        vctx.spec.gdn_spec_history.capture_rows = 2u;
        vctx.spec.ple_conv_history.store = fake_bf16;
        vctx.spec.ple_conv_history.rows = 3u;
        vctx.spec.qsa_spec_history.partial = fake_bf16;
        vctx.spec.qsa_spec_history.counts = fake_u32;
        vctx.spec.qsa_spec_history.rows = 3u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "verify M=3 defer=1 accepted");

        setenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL", "0", 1);
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "verify env=0 disables verify megakernel");
        unsetenv("SHELF_QWEN4_35B_VERIFY_MEGAKERNEL");

        vctx.actual_rows = 8u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 single M=8 accepted");
        vctx.num_requests = 2u;
        vctx.num_verify_requests = 2u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 multi M=8 accepted");
        vctx.num_requests = 4u;
        vctx.num_verify_requests = 4u;
        vctx.actual_rows = 16u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 multi M=16 rejected");
        vctx.num_requests = 1u;
        vctx.num_verify_requests = 1u;
        vctx.actual_rows = 9u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify BF16 single M=9 rejected");
        vctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        vctx.actual_rows = 16u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=16 accepted");
        vctx.actual_rows = 17u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=17 accepted");
        vctx.actual_rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=64 accepted");
        vctx.actual_rows = 65u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx), "verify ROTG4 M=65 rejected");
        vctx.num_requests = 8u;
        vctx.num_verify_requests = 8u;
        vctx.actual_rows = 24u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "multi-request verify ROTG4 R=8 M=24 accepted");
        vctx.num_requests = 16u;
        vctx.num_verify_requests = 16u;
        vctx.actual_rows = 48u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "multi-request verify ROTG4 R=16 M=48 accepted");
        vctx.actual_rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "multi-request verify ROTG4 R=16 M=64 accepted");
        vctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::BF16);
        vctx.num_requests = 1u;
        vctx.num_verify_requests = 1u;
        vctx.actual_rows = 3u;
        vctx.spec.gdn_compact.defer_state_store = 0u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(vctx),
              "verify defer_state_store=0 rejected");
    }

    {
        uint16_t dummy_inbox[4]{};
        uint32_t dummy_flags[4]{};
        int dummy = 1;
        auto* fake_bf16 = reinterpret_cast<shelf::bf16_t*>(&dummy);
        auto* fake_u32 = reinterpret_cast<uint32_t*>(&dummy);
        auto* fake_f32 = reinterpret_cast<float*>(&dummy);
        shelf::execution::HostExecutionContext tpctx = ctx;
        tpctx.tp_size = 2u;
        tpctx.tp_rank = 1u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 without fg p2p buffers rejected");

        tpctx.tp_fg_my_inbox = dummy_inbox;
        tpctx.tp_fg_peer_inbox = dummy_inbox;
        tpctx.tp_fg_my_flags = dummy_flags;
        tpctx.tp_fg_peer_flags = dummy_flags;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 without abort word rejected");
        tpctx.tp_fg4_aborted = dummy_flags;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 with fg p2p buffers accepted for B=1");

        tpctx.actual_rows = 4u;
        tpctx.num_requests = 4u;
        tpctx.num_decode_requests = 4u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 with fg p2p buffers accepted for B=4 BatchDecode");

        tpctx.actual_rows = 17u;
        tpctx.num_requests = 17u;
        tpctx.num_decode_requests = 17u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 BF16 B=17 BatchDecode rejected");

        tpctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        tpctx.actual_rows = 64u;
        tpctx.num_requests = 64u;
        tpctx.num_decode_requests = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 B=64 BatchDecode accepted");

        tpctx.role = rt::ExecutionRole::Verify;
        tpctx.num_decode_requests = 0u;
        tpctx.num_requests = 16u;
        tpctx.num_verify_requests = 16u;
        tpctx.actual_rows = 48u;
        tpctx.spec.gdn_compact.defer_state_store = 1u;
        tpctx.spec.gdn_compact.delta = fake_f32;
        tpctx.spec.gdn_compact.k = fake_f32;
        tpctx.spec.gdn_compact.a = fake_f32;
        tpctx.spec.gdn_spec_history.conv_history = fake_bf16;
        tpctx.spec.gdn_spec_history.capture_rows = 48u;
        tpctx.spec.ple_conv_history.store = fake_bf16;
        tpctx.spec.ple_conv_history.rows = 48u;
        tpctx.spec.qsa_spec_history.partial = fake_bf16;
        tpctx.spec.qsa_spec_history.counts = fake_u32;
        tpctx.spec.qsa_spec_history.rows = 48u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 Verify R=16 M=48 accepted");

        tpctx.actual_rows = 64u;
        tpctx.spec.gdn_spec_history.capture_rows = 64u;
        tpctx.spec.ple_conv_history.rows = 64u;
        tpctx.spec.qsa_spec_history.rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 Verify R=16 M=64 accepted");

        tpctx.tp_fg_peer_inbox = nullptr;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 ROTG4 Verify without peer inbox rejected");
        tpctx.tp_fg_peer_inbox = dummy_inbox;

        tpctx.tp_active = true;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tpctx),
              "tp_size=2 with tp_active=true rejected");

        shelf::execution::HostExecutionContext tp4ctx = ctx;
        tp4ctx.tp_size = 4u;
        tp4ctx.tp_rank = 3u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 without fg4 p2p buffers rejected");

        for (uint32_t r = 0u; r < 4u; ++r) {
            tp4ctx.tp_fg4_inbox[r] = dummy_inbox;
            tp4ctx.tp_fg4_flags[r] = dummy_flags;
        }
        tp4ctx.tp_fg4_seq = dummy_flags;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 without abort word rejected");
        tp4ctx.tp_fg4_aborted = dummy_flags;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 with fg4 p2p buffers accepted for B=1");

        tp4ctx.tp_rank = 4u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 with tp_rank=4 rejected");
        tp4ctx.tp_rank = 3u;

        tp4ctx.tp_fg4_inbox[3] = nullptr;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 missing fg4_inbox[3] rejected");
        tp4ctx.tp_fg4_inbox[3] = dummy_inbox;

        tp4ctx.tp_fg4_flags[2] = nullptr;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 missing fg4_flags[2] rejected");
        tp4ctx.tp_fg4_flags[2] = dummy_flags;

        tp4ctx.tp_fg4_seq = nullptr;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 missing fg4_seq rejected");
        tp4ctx.tp_fg4_seq = dummy_flags;

        tp4ctx.actual_rows = 4u;
        tp4ctx.num_requests = 4u;
        tp4ctx.num_decode_requests = 4u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 BF16 B=4 BatchDecode accepted");

        tp4ctx.actual_rows = 17u;
        tp4ctx.num_requests = 17u;
        tp4ctx.num_decode_requests = 17u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 BF16 B=17 BatchDecode rejected");

        tp4ctx.model_state.kv_dtype = static_cast<uint32_t>(shelf::kernel::KVCacheDType::ROTG4);
        tp4ctx.actual_rows = 64u;
        tp4ctx.num_requests = 64u;
        tp4ctx.num_decode_requests = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 ROTG4 B=64 BatchDecode accepted");

        tp4ctx.role = rt::ExecutionRole::Verify;
        tp4ctx.num_decode_requests = 0u;
        tp4ctx.num_requests = 16u;
        tp4ctx.num_verify_requests = 16u;
        tp4ctx.actual_rows = 48u;
        tp4ctx.spec.gdn_compact.defer_state_store = 1u;
        tp4ctx.spec.gdn_compact.delta = fake_f32;
        tp4ctx.spec.gdn_compact.k = fake_f32;
        tp4ctx.spec.gdn_compact.a = fake_f32;
        tp4ctx.spec.gdn_spec_history.conv_history = fake_bf16;
        tp4ctx.spec.gdn_spec_history.capture_rows = 48u;
        tp4ctx.spec.ple_conv_history.store = fake_bf16;
        tp4ctx.spec.ple_conv_history.rows = 48u;
        tp4ctx.spec.qsa_spec_history.partial = fake_bf16;
        tp4ctx.spec.qsa_spec_history.counts = fake_u32;
        tp4ctx.spec.qsa_spec_history.rows = 48u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 ROTG4 Verify R=16 M=48 accepted");

        tp4ctx.actual_rows = 64u;
        tp4ctx.spec.gdn_spec_history.capture_rows = 64u;
        tp4ctx.spec.ple_conv_history.rows = 64u;
        tp4ctx.spec.qsa_spec_history.rows = 64u;
        check(shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 ROTG4 Verify R=16 M=64 accepted");

        tp4ctx.actual_rows = 65u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 ROTG4 Verify M=65 rejected");
        tp4ctx.actual_rows = 64u;

        tp4ctx.tp_active = true;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=4 with tp_active=true rejected");
        tp4ctx.tp_active = false;

        tp4ctx.tp_size = 3u;
        check(!shelf::qwen4::qwen4_35b_megakernel_eligible(tp4ctx),
              "tp_size=3 rejected");
    }
}

}
