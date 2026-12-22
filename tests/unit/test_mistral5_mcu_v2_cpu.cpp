#include "support/test_harness.h"

#include <shelf/models/mistral5/mcu_v2/abi.h>
#include <shelf/models/mistral5/mcu_v2/runtime.h>
#include <shelf/components/gpu_mcu/binding/kernarg_source_contract.h>
#include <shelf/components/gpu_mcu/execution/fsm_contract.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

namespace {

using namespace shelf::mistral5;
using namespace shelf::mistral5::mcu_v2;
namespace mcu = shelf::runtime::gpu_mcu;

struct SampleByValDesc {
    std::uint64_t ptrs[2];
    std::uint32_t counts[2];
};

template <bool A, std::uint32_t B>
void dummy_template_kernel_sig(int) {}

void dummy_kernel_sig(const float*, int, SampleByValDesc, std::uint32_t) {}

void test_abi_and_policies(shelf_test::TestContext& ctx) {
    ctx.check(sizeof(M5FgCtrlAuxSlot) == 4096u, "M5FgCtrlAuxSlot is 4 KiB");
    ctx.check(alignof(M5FgCtrlAuxSlot) == 64u, "M5FgCtrlAuxSlot is 64 B aligned");
    ctx.check(sizeof(M5FgCtrlAux) == 16384u, "M5FgCtrlAux is 16 KiB");
    ctx.check(alignof(M5FgCtrlAux) == 64u, "M5FgCtrlAux is 64 B aligned");
    ctx.check(kM5ArMaxBurstSteps == 16u, "max burst steps is 16");
    ctx.check(kM5MtpMaxBurstRounds == 8u, "max MTP burst rounds is 8");
    ctx.check(kM5MtpMaxEmittedPerLane == 32u, "max MTP emitted per lane is 32");
    ctx.check(kM5CtrlMaxLanes == 32u, "max lanes is 32");
    ctx.check(mcu::kMcuMaxVariants == 128u, "Stage 2 Lean 4 kMcuMaxVariants is 128");
    ctx.check(mcu::verified::kVerifiedMcuMaxVariants == 128u,
              "Lean 4 generated kVerifiedMcuMaxVariants is 128");
    ctx.check((mcu::kMcuKernargSourceDirect & (mcu::kMcuKernargSourcePrepared | mcu::kMcuKernargSourceSupervisorProbe)) == 0u,
              "kMcuKernargSourceDirect is distinct bit");
    ctx.check(mcu::kMcuNodeNoBarrier == (1u << 15u), "kMcuNodeNoBarrier bit position");

    auto off_r = parse_mistral5_mcu_mode("off");
    auto on_r = parse_mistral5_mcu_mode("on");
    auto auto_r = parse_mistral5_mcu_mode("auto");
    auto bad_r = parse_mistral5_mcu_mode("bogus");
    ctx.check(off_r.ok() && off_r.value() == Mistral5McuMode::Off, "parse off");
    ctx.check(on_r.ok() && on_r.value() == Mistral5McuMode::On, "parse on");
    ctx.check(auto_r.ok() && auto_r.value() == Mistral5McuMode::Auto, "parse auto");
    ctx.check(!bad_r.ok(), "reject invalid mode");

    ctx.check(!resolve_mistral5_mcu_enabled_from(Mistral5McuMode::Auto, std::nullopt),
              "Stage 1 default OFF when unset");
    ctx.check(!resolve_mistral5_mcu_enabled_from(Mistral5McuMode::Auto, "0"),
              "Auto + env=0 is OFF");
    ctx.check(resolve_mistral5_mcu_enabled_from(Mistral5McuMode::Auto, "1"),
              "Auto + env=1 is ON");
    ctx.check(resolve_mistral5_mcu_enabled_from(Mistral5McuMode::Auto, "on"),
              "Auto + env=on is ON");
    ctx.check(!resolve_mistral5_mcu_enabled_from(Mistral5McuMode::Off, "1"),
              "CLI Off overrides env=1");
    ctx.check(resolve_mistral5_mcu_enabled_from(Mistral5McuMode::On, "0"),
              "CLI On overrides env=0");

    ctx.check(compute_ar_burst_limit(8u, 100u, 100u, false) == 1u,
              "prefill preemption caps burst to 1");
    ctx.check(compute_ar_burst_limit(8u, 1u, 100u, true) == 1u,
              "min_remaining=1 caps burst to 1");
    ctx.check(compute_ar_burst_limit(8u, 100u, 3u, true) == 3u,
              "boundary clamps burst");
    ctx.check(compute_ar_burst_limit(64u, 100u, 100u, true) == kM5ArMaxBurstSteps,
              "burst clamped to kM5ArMaxBurstSteps");
    ctx.check(compute_ar_burst_limit(8u, 5u, 100u, true) == 5u,
              "remaining clamps burst");

    ctx.check(compute_mtp_burst_limit(8u, 100u, 100u, 3u, false) == 1u,
              "MTP prefill preemption caps burst to 1");
    ctx.check(compute_mtp_burst_limit(8u, 1u, 100u, 3u, true) == 1u,
              "MTP remaining=1 caps burst to 1");
    ctx.check(compute_mtp_burst_limit(8u, 100u, 8u, 3u, true) == 2u,
              "MTP boundary clamps burst by (K+1)");
    ctx.check(compute_mtp_burst_limit(32u, 100u, 100u, 3u, true) == kM5MtpMaxBurstRounds,
              "MTP burst clamped to kM5MtpMaxBurstRounds");

    M5McuPlanKey pk0{};
    pk0.rows = 4u;
    pk0.num_lanes = 1u;
    pk0.plan_kind = static_cast<std::uint32_t>(M5PlanKind::SingleSlotMtp);
    pk0.sampling_mode = kM5SamplingModeGumbel;
    pk0.max_k = 3u;
    M5McuPlanKey pk1 = pk0;
    ctx.check(pk0 == pk1 && M5McuPlanKeyHash{}(pk0) == M5McuPlanKeyHash{}(pk1),
              "M5McuPlanKey equality and hash match");
    pk1.sampling_mode = kM5SamplingModeTopP;
    ctx.check(!(pk0 == pk1), "M5McuPlanKey distinguishes sampling_mode");

    for (std::uint64_t h : {2ull, 10ull, 1000ull, 3000000000ull}) {
        const std::uint64_t d = compute_device_timeout_ticks(h);
        ctx.check(d > 0u && d < h, "Device < Host watchdog invariant");
    }
}

void test_launch_recorder_packing(shelf_test::TestContext& ctx) {
    const std::string k1 = mcu::canonicalize_kernel_symbol_key(
        "void shelf::mistral5::m5_ops_hsaco::foo_kernel<true, 4u>(const float*, int)");
    ctx.check(k1 == "foo_kernel<true,4>", "canonicalize strips ns, return, u suffix, spaces");

    const std::string k2 = mcu::canonicalize_kernel_symbol_key(
        "shelf::kernel::m5_bf16_hsaco::bar_kernel<128, 64, false>");
    ctx.check(k2 == "bar_kernel<128,64,false>", "canonicalize template args");

    const std::string k3 = mcu::cached_kernel_key<&dummy_template_kernel_sig<true, 3u>>();
    ctx.check(k3 == "dummy_template_kernel_sig<true,3>",
              "cached_kernel_key preserves template arguments via KernelTag");

    const float* ptr = reinterpret_cast<const float*>(0x123456780000ull);
    const SampleByValDesc desc{{0x1111ull, 0x2222ull}, {7u, 9u}};
    const std::vector<std::uint8_t> buf =
        mcu::pack_for_fn_ptr(&dummy_kernel_sig, ptr, 42u, desc, 99);
    ctx.check(buf.size() == 8u + 4u + 4u + sizeof(SampleByValDesc) + 4u,
              "exact AMDHSA alignment and size");

    std::uint64_t out_ptr = 0u;
    int out_i = 0;
    SampleByValDesc out_desc{};
    std::uint32_t out_u = 0u;
    std::memcpy(&out_ptr, buf.data() + 0u, sizeof(out_ptr));
    std::memcpy(&out_i, buf.data() + 8u, sizeof(out_i));
    std::memcpy(&out_desc, buf.data() + 16u, sizeof(out_desc));
    std::memcpy(&out_u, buf.data() + 16u + sizeof(SampleByValDesc), sizeof(out_u));
    ctx.check(out_ptr == 0x123456780000ull, "ptr field matches");
    ctx.check(out_i == 42, "converted int field matches");
    ctx.check(out_desc.ptrs[0] == 0x1111ull && out_desc.ptrs[1] == 0x2222ull &&
              out_desc.counts[0] == 7u && out_desc.counts[1] == 9u,
              "struct-by-value field matches");
    ctx.check(out_u == 99u, "trailing u32 field matches");
}

void test_embedded_hsaco_catalog(shelf_test::TestContext& ctx) {
    const auto catalog = build_m5_hsaco_symbol_catalog();
    ctx.check(catalog.size() >= 100u, "catalog contains Mistral 5 + linear + ctrl kernels");

    std::uint32_t module_mask = 0u;
    for (const auto& [key, entry] : catalog) {
        if (entry.module_index < 8u) {
            module_mask |= (1u << entry.module_index);
        }
    }
    ctx.check(module_mask == 0xffu, "all 8 embedded HSACO modules expose kernel descriptors");

    for (const char* sym : {
             kM5Tp2Top2MergeSymbol,
             kM5ArStepAdvanceSymbol,
             kM5GumbelSampleStage1Symbol,
             kM5GumbelSampleStage2Symbol,
             kM5GumbelSample1StageSymbol,
             kM5TopPSampleDynSymbol,
             kM5GdpCommitAllSymbol,
             kM5CopyBf16RowsSymbol,
             kM5MtpSingleDraftDecideSymbol,
             kM5MtpSingleVerifyAcceptSymbol,
             kM5MtpBatchDraftDecideSymbol,
             kM5MtpBatchVerifyAcceptSymbol,
             kM5MtpBatchCommitNextDescSymbol,
         }) {
        ctx.check(catalog.find(sym) != catalog.end(),
                  std::string("ctrl HSACO contains ") + sym);
    }
    ctx.check(catalog.find("mistral5_embed_replicate_kernel") != catalog.end(),
              "ops HSACO contains mistral5_embed_replicate_kernel");
    ctx.check(catalog.find("mistral5_gdp_decode_mk_nh3_k128_v64_kernel<true>") != catalog.end(),
              "gdp HSACO contains mistral5_gdp_decode_mk_nh3_k128_v64_kernel<true>");
    ctx.check(catalog.find("mistral5_p2p_barrier_kernel") != catalog.end(),
              "tp HSACO contains mistral5_p2p_barrier_kernel");
    ctx.check(catalog.find("mistral5_mtp_embed_rmsnorm_concat_kernel<false>") != catalog.end(),
              "mtp HSACO contains mistral5_mtp_embed_rmsnorm_concat_kernel<false>");
    ctx.check(catalog.find("mistral5_mtp_embed_rmsnorm_concat_kernel<true>") != catalog.end(),
              "mtp HSACO contains mistral5_mtp_embed_rmsnorm_concat_kernel<true>");
}

}

int main() {
    shelf_test::TestContext ctx{};
    test_abi_and_policies(ctx);
    test_launch_recorder_packing(ctx);
    test_embedded_hsaco_catalog(ctx);
    return ctx.finish("test_mistral5_mcu_v2_cpu");
}
