#include <shelf/models/inkling2/mcu_decode.h>
#include <shelf/models/inkling2/mcu_decode_abi.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace shelf::inkling2;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

struct EnvGuard {
    std::string name;
    bool had_value = false;
    std::string prev;

    explicit EnvGuard(const char* key) : name(key) {
        if (const char* v = std::getenv(key)) {
            had_value = true;
            prev = v;
        }
    }

    ~EnvGuard() {
        if (had_value) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

void test_abi_layout() {
    static_assert(alignof(Inkling2McuCtrl) == 64u);
    static_assert(alignof(Inkling2McuMetaFrame) == 32u);
    static_assert(sizeof(Inkling2McuMetaFrame) == 32u);
    static_assert(alignof(Inkling2McuMetaPolicy) == 64u);
    static_assert(sizeof(Inkling2McuMetaPolicy) == 128u);
    static_assert(alignof(Inkling2McuMetaState) == 64u);
    static_assert(sizeof(Inkling2McuMetaState) == 128u);
    static_assert(alignof(Inkling2McuLatentPolicy) == 64u);
    static_assert(sizeof(Inkling2McuLatentPolicy) == 64u);
    static_assert(alignof(Inkling2McuLatentState) == 64u);
    static_assert(sizeof(Inkling2McuLatentState) == 64u);
    static_assert(alignof(Inkling2McuSidecarPolicy) == 64u);
    static_assert(sizeof(Inkling2McuSidecarPolicy) == 128u);
    static_assert(alignof(Inkling2McuSidecarState) == 64u);
    static_assert(sizeof(Inkling2McuSidecarState) == 128u);
    static_assert(alignof(Inkling2McuSidecarWeights) == 64u);
    static_assert(sizeof(Inkling2McuSidecarWeights) % 64u == 0u);
    static_assert(alignof(Inkling2McuSidecarV5Weights) == 64u);
    static_assert(sizeof(Inkling2McuSidecarV5Weights) == 696000u);
    static_assert(alignof(Inkling2McuSnapshotMeta) == 64u);
    static_assert(sizeof(Inkling2McuConvSnapArgs) % 4u == 0u);
    static_assert(sizeof(Inkling2McuDecodeArgs) % 4u == 0u);
    static_assert(sizeof(Inkling2McuLayerDesc) % 4u == 0u);
    static_assert(sizeof(Inkling2McuStateDesc) % 4u == 0u);
    static_assert(kInkling2McuDefaultBurst >= 1u && kInkling2McuDefaultBurst <= kInkling2McuMaxBurst);
    static_assert(kInkling2SwaRewindMargin == 256u);
    static_assert(kInkling2McuConvSnapTaps == 3u);
    static_assert(kInkling2McuMetaDecisionRewindBranch == 4u);
    expect(kInkling2McuVisits == 48u, "visit count");
    expect(kInkling2McuLayers == 24u, "layer count");
    expect(kInkling2McuHidden == 2304u, "hidden size");
}

void test_env_parsing() {
    EnvGuard g_burst("SHELF_INKLING2_MCU_BURST");
    EnvGuard g_mcu("SHELF_INKLING2_MCU");

    unsetenv("SHELF_INKLING2_MCU_BURST");
    expect(inkling2_mcu_burst_cap() == kInkling2McuDefaultBurst, "default burst cap");

    setenv("SHELF_INKLING2_MCU_BURST", "1", 1);
    expect(inkling2_mcu_burst_cap() == 1u, "burst cap min");

    setenv("SHELF_INKLING2_MCU_BURST", "256", 1);
    expect(inkling2_mcu_burst_cap() == 256u, "burst cap max");

    setenv("SHELF_INKLING2_MCU_BURST", "0", 1);
    expect(inkling2_mcu_burst_cap() == kInkling2McuDefaultBurst, "burst cap 0 falls back");

    setenv("SHELF_INKLING2_MCU_BURST", "257", 1);
    expect(inkling2_mcu_burst_cap() == kInkling2McuDefaultBurst, "burst cap 257 falls back");

    setenv("SHELF_INKLING2_MCU_BURST", "-5", 1);
    expect(inkling2_mcu_burst_cap() == kInkling2McuDefaultBurst, "burst cap negative falls back");

    setenv("SHELF_INKLING2_MCU_BURST", "12abc", 1);
    expect(inkling2_mcu_burst_cap() == kInkling2McuDefaultBurst, "burst cap trailing junk falls back");

    for (const char* on : {"1", "on", "ON", "true", " True "}) {
        setenv("SHELF_INKLING2_MCU", on, 1);
        expect(inkling2_mcu_decode_enabled(0), "explicit SHELF_INKLING2_MCU enable");
    }
    for (const char* off : {"0", "off", "OFF", "false", " False "}) {
        setenv("SHELF_INKLING2_MCU", off, 1);
        expect(!inkling2_mcu_decode_enabled(0), "explicit SHELF_INKLING2_MCU disable");
    }
}

void test_policy_integration() {
    EnvGuard g_ink("SHELF_INKLING2_MCU");
    EnvGuard g_master("SHELF_MCU");
    EnvGuard g_bd("SHELF_MCU_BATCH_DECODE");
    EnvGuard g_mtp("SHELF_MCU_MTP");
    EnvGuard g_bmtp("SHELF_MCU_BATCH_MTP");

    unsetenv("SHELF_INKLING2_MCU");
    unsetenv("SHELF_MCU_BATCH_DECODE");
    unsetenv("SHELF_MCU_MTP");
    unsetenv("SHELF_MCU_BATCH_MTP");

    setenv("SHELF_MCU", "0", 1);
    expect(!inkling2_mcu_decode_enabled(0), "SHELF_MCU=0 disables inkling2 MCU");

    setenv("SHELF_MCU", "bogus_mode", 1);
    expect(!inkling2_mcu_decode_enabled(0), "invalid SHELF_MCU fails closed");

    setenv("SHELF_MCU", "0", 1);
    setenv("SHELF_INKLING2_MCU", "1", 1);
    expect(inkling2_mcu_decode_enabled(0), "SHELF_INKLING2_MCU=1 overrides SHELF_MCU=0");

    setenv("SHELF_MCU", "1", 1);
    setenv("SHELF_INKLING2_MCU", "0", 1);
    expect(!inkling2_mcu_decode_enabled(0), "SHELF_INKLING2_MCU=0 overrides SHELF_MCU=1");

    setenv("SHELF_MCU", "0", 1);
    setenv("SHELF_INKLING2_MCU", "maybe", 1);
    expect(!inkling2_mcu_decode_enabled(0), "unrecognized SHELF_INKLING2_MCU falls back to policy");
}

struct SlabSpan {
    std::size_t begin = 0u;
    std::size_t end = 0u;
};

bool verify_non_overlapping_slab(const std::vector<SlabSpan>& spans, std::size_t capacity) {
    for (const auto& sp : spans) {
        if (sp.end < sp.begin || sp.end > capacity) return false;
    }
    for (std::size_t i = 0u; i < spans.size(); ++i) {
        for (std::size_t j = i + 1u; j < spans.size(); ++j) {
            if (spans[i].begin < spans[j].end && spans[j].begin < spans[i].end) {
                return false;
            }
        }
    }
    return true;
}

void test_scratch_and_ctrl_bounds() {
    auto align_up_256 = [](std::size_t v) -> std::size_t {
        return (v + 255u) & ~std::size_t{255u};
    };
    std::size_t cur = 0u;
    std::vector<SlabSpan> spans;
    auto reserve = [&](std::size_t bytes) -> SlabSpan {
        const std::size_t off = cur;
        expect((off % 256u) == 0u, "scratch region 256B aligned");
        cur = align_up_256(cur + bytes);
        SlabSpan sp{off, off + bytes};
        spans.push_back(sp);
        return sp;
    };

    (void)reserve(kInkling2McuStackRows * kInkling2McuHidden * sizeof(float));
    (void)reserve(kInkling2McuHidden * sizeof(float));
    (void)reserve(2u * kInkling2McuHidden * sizeof(float));
    (void)reserve(3u * kInkling2McuHidden * sizeof(float));
    (void)reserve(3u * kInkling2McuHidden * sizeof(float));
    (void)reserve(3u * kInkling2McuGateRank * sizeof(float));
    (void)reserve(6u * kInkling2McuHidden * sizeof(shelf::bf16_t));
    (void)reserve(3u * kInkling2McuHidden * sizeof(float));
    (void)reserve(3u * kInkling2McuHidden * sizeof(shelf::bf16_t));
    (void)reserve(kInkling2McuHidden * sizeof(shelf::bf16_t));
    (void)reserve(kInkling2McuQWidth * sizeof(float));
    (void)reserve(kInkling2McuKvWidth * sizeof(float));
    (void)reserve(kInkling2McuKvWidth * sizeof(float));
    (void)reserve(kInkling2McuQHeads * kInkling2McuDRel * sizeof(float));
    (void)reserve(kInkling2McuQWidth * sizeof(float));
    (void)reserve(kInkling2McuQHeads * sizeof(float));
    (void)reserve(kInkling2McuKvHeads * kInkling2McuTaps * sizeof(float));
    (void)reserve(kInkling2McuKvHeads * kInkling2McuTaps * sizeof(float));
    const auto ap_span = reserve(
        kInkling2McuQHeads * kInkling2McuAttnSplits * (kInkling2McuHeadDim + 2u) * sizeof(float));
    (void)reserve(kInkling2McuQWidth * sizeof(shelf::bf16_t));
    (void)reserve(kInkling2McuHidden * sizeof(float));
    (void)reserve(kInkling2McuTopK * kInkling2McuInter * sizeof(shelf::bf16_t));
    (void)reserve(kInkling2McuTopK * kInkling2McuHidden * sizeof(float));
    const auto yprime_span = reserve(110592u * sizeof(float));
    const auto qc_span = reserve(160u * 32u * sizeof(uint32_t));
    const auto qs_span = reserve(160u * sizeof(float));
    const auto hqc_span = reserve(18u * 32u * sizeof(uint32_t));
    const auto hqs_span = reserve(18u * sizeof(float));
    const std::size_t scratch_bytes = cur;

    expect(verify_non_overlapping_slab(spans, scratch_bytes), "scratch slab non-overlapping and in-bounds");

    auto bad_overlap = spans;
    bad_overlap[1].begin = bad_overlap[0].end - 1u;
    expect(!verify_non_overlapping_slab(bad_overlap, scratch_bytes), "negative check detects 1B overlap");

    auto bad_oob = spans;
    bad_oob.back().end = scratch_bytes + 1u;
    expect(!verify_non_overlapping_slab(bad_oob, scratch_bytes), "negative check detects 1B OOB");

    const std::size_t yprime_elems = (yprime_span.end - yprime_span.begin) / sizeof(float);
    expect(3u * 5120u <= yprime_elems, "sub0 QKV yprime fits");
    expect(6u * kInkling2McuHidden <= yprime_elems, "sub1 O yprime fits");
    expect(6u * 144u * 128u <= yprime_elems, "sub2 W13 yprime fits");
    expect(3u * 144u * 128u <= yprime_elems, "sub3 W2 yprime fits");

    const std::size_t qc_chunks = (qc_span.end - qc_span.begin) / (32u * sizeof(uint32_t));
    const std::size_t qs_chunks = (qs_span.end - qs_span.begin) / sizeof(float);
    expect(qc_chunks == qs_chunks, "q_codes and q_scales chunk counts match");
    expect(54u <= qc_chunks && 24u <= qc_chunks &&
               kInkling2McuTopK * 18u <= qc_chunks && kInkling2McuTopK * 9u <= qc_chunks,
           "all sub-phase quant chunks fit");

    const std::size_t hqc_chunks = (hqc_span.end - hqc_span.begin) / (32u * sizeof(uint32_t));
    const std::size_t hqs_chunks = (hqs_span.end - hqs_span.begin) / sizeof(float);
    expect(hqc_chunks == kInkling2McuHidden / 128u && hqs_chunks == hqc_chunks, "head quant chunks match hidden");

    expect(ap_span.end - ap_span.begin ==
               kInkling2McuQHeads * kInkling2McuAttnSplits * (kInkling2McuHeadDim + 2u) * sizeof(float),
           "attention partial slab exact");

    constexpr std::size_t kMaxPassTotalRows = (kInkling2McuStackRows - 1u) + 2u;
    static_assert(2u * kMaxPassTotalRows <= std::size(Inkling2McuCtrl{}.mix_partial[0]));
    static_assert(kInkling2McuHidden / 128u == std::size(Inkling2McuCtrl{}.blend_partial_sq[0]));
    static_assert(sizeof(void*) <= shelf::runtime::gpu_mcu::kMcuChainRecOffset);
    static_assert(shelf::runtime::gpu_mcu::kMcuChainRecOffset +
                      sizeof(shelf::runtime::gpu_mcu::McuChainRec) <= 512u);
}

void test_init_validation() {
    std::array<Inkling2McuLayerDesc, kInkling2McuLayers> layers{};
    std::array<Inkling2McuVisitDesc, kInkling2McuVisits> visits{};
    std::array<Inkling2McuStateDesc, kInkling2McuVisits> states{};
    shelf::bf16_t dummy_bf16{};
    uint32_t dummy_u32 = 0u;
    uint16_t dummy_u16 = 0u;
    float dummy_f = 0.0f;

    for (uint32_t i = 0u; i < kInkling2McuVisits; ++i) {
        visits[i].physical = i % kInkling2McuLayers;
        visits[i].cache_slot = i;
        states[i].key = &dummy_bf16;
        states[i].value = &dummy_bf16;
        states[i].k_conv = &dummy_bf16;
        states[i].v_conv = &dummy_bf16;
        states[i].attn_conv = &dummy_bf16;
        states[i].mlp_conv = &dummy_bf16;
        states[i].capacity = 64;
        states[i].window = 64;
    }

    auto make_base = [&]() {
        Inkling2McuInitDesc d{};
        d.device = 0;
        d.layers = layers.data();
        d.visits = visits.data();
        d.states = states.data();
        d.embed_bf16 = &dummy_bf16;
        d.embed_norm = &dummy_bf16;
        d.final_norm = &dummy_bf16;
        d.output_query = &dummy_f;
        d.unembed_trellis = &dummy_u32;
        d.unembed_suh = &dummy_u16;
        d.unembed_svh = &dummy_u16;
        d.vocab = 256u;
        d.unpadded_vocab = 250u;
        d.norm_eps = 1e-6f;
        d.log_scaling_alpha = 0.1f;
        d.log_scaling_floor = 128.0f;
        d.qk_clip = 22.0f;
        d.rel_clip = 8.0f;
        d.gate_softcap = 4.0f;
        d.up_softcap = 25.0f;
        d.logit_softcap = 30.0f;
        d.route_scale = 8.0f;
        d.kernel_size = 4;
        d.window = 64;
        d.extent = 64;
        d.normalize_values = true;
        d.logits_dev = &dummy_f;
        return d;
    };

    auto check_invalid = [&](const Inkling2McuInitDesc& d, const char* label) {
        auto res = Inkling2McuDecodeRuntime::create(d, nullptr);
        expect(!res.ok() && res.status().code() == shelf::Status::Code::invalid_argument, label);
    };

    {
        auto d = make_base();
        d.device = -1;
        check_invalid(d, "reject negative device");
    }
    {
        auto d = make_base();
        d.layers = nullptr;
        check_invalid(d, "reject null layers");
    }
    {
        auto d = make_base();
        d.embed_bf16 = nullptr;
        check_invalid(d, "reject missing embedding");
    }
    {
        auto d = make_base();
        d.vocab = 200u;
        check_invalid(d, "reject unaligned vocab");
    }
    {
        auto d = make_base();
        d.unpadded_vocab = 300u;
        check_invalid(d, "reject unpadded_vocab > vocab");
    }
    {
        auto d = make_base();
        d.kernel_size = 3;
        check_invalid(d, "reject unsupported kernel_size");
    }
    {
        auto d = make_base();
        d.logit_softcap = 0.0f;
        check_invalid(d, "reject zero logit_softcap");
    }
    {
        auto d = make_base();
        d.norm_eps = std::numeric_limits<float>::quiet_NaN();
        check_invalid(d, "reject NaN norm_eps");
    }
    {
        auto d = make_base();
        auto bad_visits = visits;
        bad_visits[5].physical = kInkling2McuLayers;
        d.visits = bad_visits.data();
        check_invalid(d, "reject out-of-range visit physical layer");
    }
    {
        auto d = make_base();
        auto bad_states = states;
        bad_states[0].capacity = 0;
        d.states = bad_states.data();
        check_invalid(d, "reject zero state capacity");
    }
}

}

int main() {
    test_abi_layout();
    test_env_parsing();
    test_policy_integration();
    test_scratch_and_ctrl_bounds();
    test_init_validation();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_inkling2_mcu_cpu: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_inkling2_mcu_cpu: PASS");
    return 0;
}
