#include <shelf/kernels/fused/qwen4_flashnext/mcu_abi.h>
#include <shelf/runtime/gpu_mcu/mcu_policy.h>
#include <shelf/runtime/gpu_mcu/p2p/p2p_barrier_abi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace krn = shelf::kernel;
namespace mcu = shelf::runtime::gpu_mcu;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void test_policy_and_env() {
    auto save_env = [](const char* k) -> std::pair<bool, std::string> {
        const char* v = std::getenv(k);
        return v ? std::make_pair(true, std::string(v)) : std::make_pair(false, std::string());
    };
    auto restore_env = [](const char* k, const std::pair<bool, std::string>& s) {
        if (s.first) {
            setenv(k, s.second.c_str(), 1);
        } else {
            unsetenv(k);
        }
    };

    const auto prev_mcu = save_env("SHELF_MCU");
    const auto prev_fn = save_env("SHELF_MCU_FLASHNEXT");

    mcu::McuHardwareContext hw_headless{};
    hw_headless.gcn_arch = "gfx1201";
    hw_headless.display.state = shelf::gpu::DisplayOutputState::Headless;
    mcu::McuHardwareContext hw_display = hw_headless;
    hw_display.display.state = shelf::gpu::DisplayOutputState::ConnectedDisplay;

    unsetenv("SHELF_MCU");
    unsetenv("SHELF_MCU_FLASHNEXT");
    check(!mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_headless).mcu_flashnext,
          "FlashNext defaults off even on headless gfx1201");
    check(!mcu::mcu_flashnext_resolved_enabled(), "unset FlashNext fast path");
    setenv("SHELF_MCU", "auto", 1);
    check(!mcu::mcu_flashnext_resolved_enabled(), "auto does not opt in FlashNext");
    check(!mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_display).mcu_flashnext,
          "effective policy mcu_flashnext false on connected display auto");

    setenv("SHELF_MCU", "0", 1);
    unsetenv("SHELF_MCU_FLASHNEXT");
    check(!mcu::mcu_flashnext_resolved_enabled(), "SHELF_MCU=0 disables flashnext MCU");
    check(!mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_headless).mcu_flashnext,
          "effective policy false on SHELF_MCU=0");

    setenv("SHELF_MCU", "1", 1);
    unsetenv("SHELF_MCU_FLASHNEXT");
    check(mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_headless).mcu_flashnext,
          "effective policy true on SHELF_MCU=1 (headless gfx1201)");
    check(mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_display).mcu_flashnext,
          "effective policy true on SHELF_MCU=1 (overrides display)");

    setenv("SHELF_MCU", "1", 1);
    setenv("SHELF_MCU_FLASHNEXT", "0", 1);
    check(!mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_headless).mcu_flashnext,
          "SHELF_MCU_FLASHNEXT=0 overrides SHELF_MCU=1");
    check(!mcu::mcu_flashnext_resolved_enabled(), "fast-path SHELF_MCU_FLASHNEXT=0 false");

    setenv("SHELF_MCU", "0", 1);
    setenv("SHELF_MCU_FLASHNEXT", "1", 1);
    check(mcu::resolve_mcu_policy(mcu::read_mcu_policy_env_inputs(), hw_headless).mcu_flashnext,
          "SHELF_MCU_FLASHNEXT=1 overrides SHELF_MCU=0");
    check(mcu::mcu_flashnext_resolved_enabled(), "fast-path SHELF_MCU_FLASHNEXT=1 true");

    restore_env("SHELF_MCU", prev_mcu);
    restore_env("SHELF_MCU_FLASHNEXT", prev_fn);
}

void test_variants_and_plan_layout() {
    check(krn::kQwen4FlashNextMcuLayers == 48u, "48 layers");
    check(krn::kQwen4FlashNextMcuAllReducesPerLayer == 2u, "2 allreduces per layer");
    check(krn::kQwen4FlashNextMcuBarrierEpochsPerStep == 96u, "96 barrier epochs per step");
    check(krn::kQwen4FlashNextMcuCoreVariantCount == 18u, "18 core variants (2x3x3)");
    check(krn::kQwen4FlashNextMcuVariantCount == 26u, "26 total variants");
    check(krn::kQwen4FlashNextMcuPlanNodes == 20u, "20 compact FSM plan nodes");
    check(krn::kQwen4FlashNextMcuBackbonePc == 0u, "backbone pc 0");
    check(krn::kQwen4FlashNextMcuChainedPc == 2u, "chained pc 2");
    check(krn::kQwen4FlashNextMcuBurstStartPc == 7u, "burst start pc 7");
    check(krn::kQwen4FlashNextMcuBurstDecodePc == 8u, "burst decode pc 8");
    check(krn::kQwen4FlashNextMcuMtpBatchCommitPartialPc == 15u, "batch commit partial pc 15");
    check(krn::kQwen4FlashNextMcuMtpBatchCommitFullPc == 16u, "batch commit full pc 16");
    check(krn::kQwen4FlashNextMcuEndPc == 19u, "end pc 19");
    check(krn::kQwen4FlashNextMcuLmHeadBlocks == 216u, "lm_head blocks 216");
    check(krn::kQwen4FlashNextMcuBatchMaxEntries == 16u, "batch max entries 16");

    using Args = krn::Qwen4FlashNextMegakernelArgs;
    static_assert(offsetof(Args, kv_fp8) == offsetof(Args, far_lru));
    static_assert(sizeof(Args::kv_fp8) <= sizeof(Args::far_lru));
    static_assert(offsetof(krn::Qwen4FlashNextCtrl, aborted) == 3u * sizeof(uint64_t));
    Args args{};
    args.table.max_sequences = args.gdn_state.max_sequences = args.qsa_state.max_sequences = 2u;
    check(krn::qwen4_flashnext_mcu_slot_valid(args, 1u), "last valid slot");
    check(!krn::qwen4_flashnext_mcu_slot_valid(args, 2u), "slot at capacity");
    args.qsa_state.max_sequences = 1u;
    check(!krn::qwen4_flashnext_mcu_slot_valid(args, 1u), "smaller QSA pool");
    check(krn::qwen4_flashnext_mcu_grid_valid(128u, true), "shared grid");
    check(!krn::qwen4_flashnext_mcu_grid_valid(127u, true), "undersized grid");
    check(!krn::qwen4_flashnext_mcu_grid_valid(129u, true), "oversized grid");
    check(!krn::qwen4_flashnext_mcu_grid_valid(128u, false), "isolated WGP");
    check(krn::qwen4_flashnext_mcu_select_variant(false, static_cast<krn::KVCacheDType>(255), 2u)
              == krn::kQwen4FlashNextMcuInvalidVariant, "unsupported KV");
    uint32_t seen_mask = 0u;
    const krn::KVCacheDType kvs[] = {
        krn::KVCacheDType::BF16,
        krn::KVCacheDType::ROTG4,
        krn::KVCacheDType::FP8_E4M3,
    };
    const uint32_t tps[] = {1u, 2u, 4u};
    for (bool verify : {false, true}) {
        for (krn::KVCacheDType kv : kvs) {
            for (uint32_t tp : tps) {
                const uint16_t vid = krn::qwen4_flashnext_mcu_select_variant(verify, kv, tp);
                check(vid < krn::kQwen4FlashNextMcuCoreVariantCount, "valid variant id");
                check((seen_mask & (1u << vid)) == 0u, "unique variant id");
                seen_mask |= (1u << vid);
            }
        }
    }
    check(seen_mask == ((1u << 18u) - 1u), "all 18 core variants covered");

    check(krn::qwen4_flashnext_mcu_select_variant(false, krn::KVCacheDType::BF16, 3u) ==
              krn::kQwen4FlashNextMcuInvalidVariant,
          "TP=3 invalid");
    check(krn::qwen4_flashnext_mcu_select_variant(true, krn::KVCacheDType::ROTG4, 8u) ==
              krn::kQwen4FlashNextMcuInvalidVariant,
          "TP=8 invalid");
}

void test_argmax_and_vocab_invariants() {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    check(krn::qwen4_flashnext_mcu_better(2.0f, 5, 1.0f, 3), "strictly larger wins");
    check(!krn::qwen4_flashnext_mcu_better(1.0f, 3, 2.0f, 5), "strictly smaller loses");
    check(krn::qwen4_flashnext_mcu_better(1.0f, 3, 1.0f, 5), "tie breaks to lower token id");
    check(!krn::qwen4_flashnext_mcu_better(1.0f, 5, 1.0f, 3), "tie loses on higher token id");
    check(!krn::qwen4_flashnext_mcu_better(qnan, 0, 1.0f, 5), "NaN candidate never beats finite");
    check(!krn::qwen4_flashnext_mcu_better(qnan, 0, ninf, -1), "NaN candidate never beats -inf");
    check(krn::qwen4_flashnext_mcu_better(1.0f, 5, qnan, 0), "finite beats NaN");
    check(krn::qwen4_flashnext_mcu_better(ninf, 0, ninf, -1), "id>=0 beats sentinel -1 on -inf");

    check(krn::qwen4_flashnext_mcu_vocab_valid(0u, 248320u), "full vocab valid");
    check(krn::qwen4_flashnext_mcu_vocab_valid(124160u, 124160u), "TP=2 shard valid");
    check(!krn::qwen4_flashnext_mcu_vocab_valid(0u, 0u), "zero vocab invalid");
    check(!krn::qwen4_flashnext_mcu_vocab_valid(0x7FFFFFFFu, 100u), "overflowing offset invalid");

    check(krn::qwen4_flashnext_mcu_inbox_bytes(1u) >= 5120u, "inbox bytes tp1");
    check(krn::qwen4_flashnext_mcu_inbox_bytes(2u) == 2u * krn::qwen4_flashnext_mcu_inbox_bytes(1u),
          "inbox bytes scales with tp");
}

void test_abi_alignment() {
    check(alignof(krn::Qwen4FlashNextMcuLmHeadArgs) >= 8u, "LmHeadArgs alignment");
    check(alignof(krn::Qwen4FlashNextMcuLmHeadExl3Args) >= 8u, "LmHeadExl3Args alignment");
    check(alignof(krn::Qwen4FlashNextMcuTpArgmaxArgs) >= 8u, "TpArgmaxArgs alignment");
    check(alignof(mcu::McuMultiReqPleGatherArgs) >= 8u, "PleGatherArgs alignment");
    check(alignof(krn::Qwen4FlashNextMcuArLoopStepArgs) >= 8u, "ArLoopStepArgs alignment");
    check(alignof(krn::Qwen4FlashNextMcuBatchRollbackArgs) >= 8u, "BatchRollbackArgs alignment");
    check(alignof(krn::Qwen4FlashNextMcuBatchGdnCommitArgs) >= 8u, "BatchGdnCommitArgs alignment");
    check(alignof(krn::Qwen4FlashNextMcuBatchCopyHiddenArgs) >= 8u, "BatchCopyHiddenArgs alignment");
}

}  // namespace

int main() {
    test_policy_and_env();
    test_variants_and_plan_layout();
    test_argmax_and_vocab_invariants();
    test_abi_alignment();
    std::printf("test_gpu_mcu_qwen38fn_cpu: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
