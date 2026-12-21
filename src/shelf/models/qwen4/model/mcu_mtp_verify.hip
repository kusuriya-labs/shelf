#include "mcu_mtp_verify.h"
#include "mcu_batch_mtp.h"
#include "mcu_worker_images.h"

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mtp_draft_megakernel.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/execution/persistent_session.h>
#include <shelf/components/gpu_mcu/execution/shadow_ngram.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/components/spec/spec_sampling_coupling.h>

#include <nlohmann/json.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace shelf::qwen4 {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;
namespace krn = ::shelf::kernel;
using ::shelf::execution::HostExecutionContext;
using ::shelf::execution::McuMtpVerifyTail;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::Program;
using ::shelf::runtime::WeightSlot;

constexpr uint32_t kMtpPlanNodes = 64u;
constexpr uint32_t kMtpSingleStartPc = 50u;
constexpr uint32_t kMtpEndPc = 63u;
constexpr uint32_t kMtpVariants = 29u;
constexpr uint32_t kMtpPtrSlots = 24u;
constexpr uint32_t kMtpEmittedRingCap = 512u;

inline bool mcu_mtp_tree_m13_env_enabled() noexcept {
    const char* env = std::getenv("SHELF_MCU_MTP_TREE_M13");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

std::atomic<uint32_t> g_active_mcu_mtp_fsms{0u};
std::atomic<uint64_t> g_mcu_mtp_fsm_start_count{0u};

inline uint64_t host_ngram_splitmix64(uint64_t x) noexcept {
    return mcu::shadow_ngram_splitmix64(x);
}

inline uint32_t host_ngram_bucket3(int32_t a, int32_t b, int32_t c) noexcept {
    return mcu::shadow_ngram_bucket3(a, b, c);
}

inline uint32_t host_ngram_bucket4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    return mcu::shadow_ngram_bucket4(a, b, c, d);
}

inline void host_ngram_push_way(uint32_t* bucket, uint32_t enc) noexcept {
    mcu::shadow_ngram_push_way(bucket, enc);
}

inline std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~std::size_t{255u};
}

struct HeadScreenScratchOffsets {
    std::size_t unique_blocks = 0u;
    std::size_t row_masks = 0u;
    std::size_t unique_count = 0u;
};

inline HeadScreenScratchOffsets head_screen_scratch_offsets_simple(
    uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const std::size_t max_picks = static_cast<std::size_t>(rows) * eff_hot;
    const std::size_t max_unique = std::min<std::size_t>(max_picks, nb);
    const bool use_wmma = rows > 4u;
    std::size_t cur = 0u;
    if (!use_wmma) {
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * hidden * sizeof(uint16_t));
        cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    }
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * groups * sizeof(float));
    cur = align_up_256(cur + static_cast<std::size_t>(rows) * nb * sizeof(float));
    cur = align_up_256(cur + max_picks * sizeof(int32_t));
    HeadScreenScratchOffsets out{};
    out.unique_blocks = cur;
    cur = align_up_256(cur + max_unique * sizeof(int32_t));
    out.row_masks = cur;
    cur = align_up_256(cur + max_unique * sizeof(uint64_t));
    out.unique_count = cur;
    return out;
}

inline std::unordered_map<uint32_t, uint8_t> build_gpt2_u2b_table() {
    std::vector<uint32_t> bs;
    bs.reserve(256u);
    for (uint32_t c = 0x21u; c <= 0x7Eu; ++c) bs.push_back(c);
    for (uint32_t c = 0xA1u; c <= 0xACu; ++c) bs.push_back(c);
    for (uint32_t c = 0xAEu; c <= 0xFFu; ++c) bs.push_back(c);
    std::vector<uint32_t> cs = bs;
    uint32_t n = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256u + n);
            ++n;
        }
    }
    std::unordered_map<uint32_t, uint8_t> map;
    map.reserve(256u);
    for (std::size_t i = 0u; i < bs.size(); ++i) {
        map.emplace(cs[i], static_cast<uint8_t>(bs[i]));
    }
    return map;
}

inline std::string decode_byte_level_token_surface(
    const std::string& surface,
    const std::unordered_map<uint32_t, uint8_t>& u2b) {
    std::string out;
    out.reserve(surface.size());
    std::size_t i = 0u;
    while (i < surface.size()) {
        uint32_t cp = 0u;
        const unsigned char c0 = static_cast<unsigned char>(surface[i]);
        if (c0 < 0x80u) {
            cp = c0;
            i += 1u;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < surface.size()) {
            cp = ((c0 & 0x1Fu) << 6u) | (static_cast<unsigned char>(surface[i + 1u]) & 0x3Fu);
            i += 2u;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < surface.size()) {
            cp = ((c0 & 0x0Fu) << 12u) |
                 ((static_cast<unsigned char>(surface[i + 1u]) & 0x3Fu) << 6u) |
                 (static_cast<unsigned char>(surface[i + 2u]) & 0x3Fu);
            i += 3u;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3u < surface.size()) {
            cp = ((c0 & 0x07u) << 18u) |
                 ((static_cast<unsigned char>(surface[i + 1u]) & 0x3Fu) << 12u) |
                 ((static_cast<unsigned char>(surface[i + 2u]) & 0x3Fu) << 6u) |
                 (static_cast<unsigned char>(surface[i + 3u]) & 0x3Fu);
            i += 4u;
        } else {
            out.push_back(static_cast<char>(c0));
            i += 1u;
            continue;
        }
        auto it = u2b.find(cp);
        if (it != u2b.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.push_back(static_cast<char>(c0));
        }
    }
    return out;
}

inline mcu::sampling::InWgpDryConfig read_env_dry_config() noexcept {
    mcu::sampling::InWgpDryConfig cfg{};
    const char* mult_s = std::getenv("SHELF_MCU_DRY_MULTIPLIER");
    if (mult_s == nullptr || mult_s[0] == '\0') return cfg;
    char* end = nullptr;
    const float mult = std::strtof(mult_s, &end);
    if (end != mult_s && *end == '\0' && mult == 0.0f) return cfg;
    cfg.enabled = 1u;
    cfg.multiplier = end == mult_s || *end != '\0' ? NAN : mult;
    if (const char* base = std::getenv("SHELF_MCU_DRY_BASE")) {
        cfg.base = std::strtof(base, &end);
        if (end == base || *end != '\0') cfg.base = NAN;
    }
    auto parse_uint = [](const char* name, uint32_t& value) {
        if (const char* str = std::getenv(name)) {
            const char* last = str + std::strlen(str);
            const auto r = std::from_chars(str, last, value);
            if (r.ec != std::errc{} || r.ptr != last) value = UINT32_MAX;
        }
    };
    parse_uint("SHELF_MCU_DRY_ALLOWED_LENGTH", cfg.allowed_length);
    parse_uint("SHELF_MCU_DRY_LAST_N", cfg.penalty_last_n);
    return cfg;
}

inline const char* read_env_json_dfa_tokenizer() noexcept {
    const char* p = std::getenv("SHELF_MCU_JSON_DFA_TOKENIZER");
    return (p != nullptr && p[0] != '\0') ? p : nullptr;
}

struct alignas(64) McuMtpVerifyPayload {
    mcu::McuBatchMtpVerifyArgs verify_args_wrap{};
    mcu::McuHeadScreenVerifyArgs head_args{};
    mcu::McuMtpAcceptArgs accept_args{};
    mcu::McuMtpRollbackArgs rollback_args{};
    krn::GdnRecurrenceArgs commit_args{};
    mcu::McuMtpCopyHiddenArgs copy_hidden_args{};
    ::shelf::runtime::DeviceRequestDescriptor commit_req{};

    krn::Qwen4_35bMtpDraftArgs draft0_args{};
    mcu::McuMtpDraftArgsView draft0_args_view{};
    mcu::McuHeadScreenVerifyArgs draft0_head_args{};
    mcu::McuMtpDraftStepArgs draft0_step_args{};
    krn::Qwen4_35bMtpDraftArgs draft1_args{};
    mcu::McuMtpDraftArgsView draft1_args_view{};
    mcu::McuHeadScreenVerifyArgs draft1_head_args{};
    mcu::McuMtpDraftStepArgs draft1_step_args{};
    krn::Qwen4_35bMtpDraftArgs draft2_args{};
    mcu::McuHeadScreenVerifyArgs draft2_head_args{};
    mcu::McuMtpDraftStepArgs draft2_step_args{};
    mcu::McuMtpDraftStepArgs bg0_step_args{};
    mcu::McuMtpDraftStepArgs bg1_step_args{};
    mcu::McuMtpDraftStepArgs bg2_step_args{};
    mcu::McuPleGatherArgs ple_gather_args{};
    mcu::McuShadowNgramState shadow_ngram{};
    mcu::McuTop2TreeState top2_tree{};
    mcu::McuTreeM13State tree_m13{};
    mcu::McuDraftHotVocabState hot_vocab{};

    int32_t verify_tokens_dev[16]{};
    uint32_t verify_positions_dev[16]{};
    uint32_t verify_rope_positions_dev[16]{};
    uint32_t verify_slots_dev[16]{};
    int32_t draft0_tokens_dev[16]{};
    uint32_t draft0_positions_dev[16]{};
    int32_t draft1_tokens_dev[8]{};
    uint32_t draft1_positions_dev[8]{};
    int32_t draft2_tokens_dev[8]{};
    uint32_t draft2_positions_dev[8]{};
    uint32_t loop_continue_flag = 0u;
    uint32_t rollback_pending_flag = 0u;
    uint32_t branch_d0_flag = 0u;
    uint32_t branch_d1_flag = 0u;
    uint32_t branch_bg0_flag = 0u;
    uint32_t branch_d0_hot_miss_flag = 0u;
    uint32_t branch_dl_hot_miss_flag = 0u;
    uint32_t branch_dl_continue_flag = 0u;
    uint32_t draft_loop_step = 1u;
    uint32_t prev_full_accept = 0u;
    ::shelf::runtime::WeightSlot draft_weights_dev[32]{};
    ::shelf::runtime::StaticParameterSlot draft_params_dev[16]{};
    mcu::sampling::InWgpSamplingState sampling_state{};
    mcu::McuMultiWgpSamplingArgs multi_wgp_sampling_args{};
};

struct McuMtpVerifyRuntime {
    int device = -1;
    bool initialized = false;
    uint32_t serve_max_loop_rounds = 0u;
    ::shelf::execution::McuMtpSamplingOverride serve_sampling{};
    mcu::GpuMcuPersistentSession session;
    std::vector<float> trace_row;
    bool upload_pending = false;
    hipStream_t upload_stream = nullptr;
    mcu::GpuMcuAqlCodeObject mod_verify;
    mcu::GpuMcuAqlCodeObject mod_hs;
    mcu::GpuMcuAqlCodeObject mod_mtp;
    mcu::GpuMcuAqlCodeObject mod_rec;
    mcu::GpuMcuAqlCodeObject mod_draft;
    mcu::GpuMcuAqlCodeObject mod_ple;
    mcu::GpuMcuAqlCodeObject mod_bd;
    mcu::GpuMcuAqlCodeObject mod_bmtp;
    mcu::GpuAqlKernelMetadata km_verify_rotg4{};
    mcu::GpuAqlKernelMetadata km_verify_bf16{};
    mcu::GpuAqlKernelMetadata km_verify_fp8{};
    mcu::GpuAqlKernelMetadata km_verify_rotg4_m5{};
    mcu::GpuAqlKernelMetadata km_verify_bf16_m5{};
    mcu::GpuAqlKernelMetadata km_verify_fp8_m5{};
    mcu::GpuAqlKernelMetadata km_verify_m16_rotg4{};
    mcu::GpuAqlKernelMetadata km_verify_m16_bf16{};
    mcu::GpuAqlKernelMetadata km_verify_m16_fp8{};
    mcu::GpuAqlKernelMetadata km_verify_tree_m13_rotg4{};
    mcu::GpuAqlKernelMetadata km_verify_tree_m13_bf16{};
    mcu::GpuAqlKernelMetadata km_verify_tree_m13_fp8{};
    mcu::GpuAqlKernelMetadata km_mtp_draft_tree_d2{};
    mcu::GpuAqlKernelMetadata km_hs_rot_prep{};
    mcu::GpuAqlKernelMetadata km_hs_fwd_r4{};
    mcu::GpuAqlKernelMetadata km_hs_pick{};
    mcu::GpuAqlKernelMetadata km_hs_dedup{};
    mcu::GpuAqlKernelMetadata km_hs_refine_argmax{};
    mcu::GpuAqlKernelMetadata km_rollback{};
    mcu::GpuAqlKernelMetadata km_gdn_commit{};
    mcu::GpuAqlKernelMetadata km_copy_hidden{};
    mcu::GpuAqlKernelMetadata km_mtp_draft{};
    mcu::GpuAqlKernelMetadata km_hs_fwd_r1{};
    mcu::GpuAqlKernelMetadata km_ple_gather{};
    mcu::GpuAqlKernelMetadata km_sample_s1{};
    mcu::GpuAqlKernelMetadata km_sample_s2{};
    mcu::GpuAqlKernelMetadata km_sample_s3{};
    mcu::GpuAqlKernelMetadata km_hs_rot_prep_wmma{};
    mcu::GpuAqlKernelMetadata km_hs_fwd_wmma{};

    McuMtpVerifyPayload* dev_payload = nullptr;
    McuMtpVerifyPayload* host_payload_staging = nullptr;
    mcu::McuRuntimeNodeBinding* host_bindings_staging = nullptr;
    krn::Qwen4_35bCtrl* dev_verify_ctrl = nullptr;
    krn::Qwen4_35bCtrl* dev_draft_ctrl = nullptr;
    krn::Qwen4_35bVerifyCtrl* dev_draft_verify_ctrl = nullptr;
    uint8_t* dev_draft_scratch = nullptr;
    ::shelf::bf16_t* dev_draft0_wide_out = nullptr;
    ::shelf::bf16_t* dev_draft1_wide_out = nullptr;
    ::shelf::bf16_t* dev_draft1_hidden_in = nullptr;
    ::shelf::bf16_t* dev_draft0_final_out = nullptr;
    ::shelf::bf16_t* dev_draft1_final_out = nullptr;
    int8_t* hs_x_codes = nullptr;
    float* hs_x_scales = nullptr;
    void* hs_scratch = nullptr;
    std::size_t hs_scratch_bytes = 0u;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;
    mcu::McuMtpAcceptOutput* host_accept_out = nullptr;
    mcu::McuMtpAcceptOutput* dev_accept_out = nullptr;
    int32_t* host_emitted_ring = nullptr;
    int32_t* dev_emitted_ring = nullptr;
    float* gdn_pp_delta = nullptr;
    float* gdn_pp_k = nullptr;
    float* gdn_pp_a = nullptr;
    int32_t* dev_ngram_ring = nullptr;
    uint32_t* dev_ngram_buckets3 = nullptr;
    uint32_t* dev_ngram_buckets4 = nullptr;
    std::vector<int32_t> host_ngram_ring;
    std::vector<uint32_t> host_ngram_buckets3;
    std::vector<uint32_t> host_ngram_buckets4;
    bool ngram_resident = false;
    uint64_t ngram_req_handle = 0u;
    uint32_t ngram_slot = UINT32_MAX;
    uint32_t ngram_synced_len = 0u;
    uint32_t ngram_total_tokens = 0u;
    uint64_t ngram_prefix_hash = 0u;
    uint32_t ngram_copy_mode = 0u;
    uint32_t ngram_copy_streak = 0u;
    uint32_t ngram_fail_streak = 0u;

    int32_t* sampling_history_ring = nullptr;
    uint32_t* sampling_presence_bitset = nullptr;
    uint32_t sampling_presence_bitset_words = 8192u;
    float* sampling_cand_logits = nullptr;
    mcu::McuMultiWgpSamplingScratch* multi_wgp_scratch = nullptr;
    bool check_sampling = false;
    uint32_t* dfa_transitions_dev = nullptr;
    std::size_t dfa_transitions_cap = 0u;
    uint16_t* dfa_token_to_class_dev = nullptr;
    std::size_t dfa_token_to_class_cap = 0u;
    const uint32_t* cached_dfa_tr_ptr = nullptr;
    uint32_t cached_dfa_version = 0u;
    uint32_t cached_dfa_states = 0u;
    uint32_t cached_dfa_classes = 0u;
    uint32_t cached_dfa_vocab = 0u;
    std::unique_ptr<mcu::sampling::CompiledInWgpDfa> env_json_dfa;
    std::string env_json_dfa_path;
    std::vector<int32_t> env_json_dfa_stops;
    uint32_t env_json_dfa_version = 0u;
    int32_t* host_ring_staging = nullptr;
    uint32_t* host_bitset_staging = nullptr;

    Status init(int dev) {
        if (initialized) return Status::make_ok();
        device = dev;
        const mcu::GpuMcuWorkerImage img_v = gpu_mcu_qwen4_verify_image();
        const mcu::GpuMcuWorkerImage img_d = gpu_mcu_qwen4_mtp_draft_image();
        const mcu::GpuMcuWorkerImage img_hs = mcu::gpu_mcu_head_screen_image();
        const mcu::GpuMcuWorkerImage img_mtp = mcu::gpu_mcu_mtp_batch_ops_image();
        const mcu::GpuMcuWorkerImage img_rec = mcu::gpu_mcu_gdn_recurrence_image();
        const mcu::GpuMcuWorkerImage img_ple = mcu::gpu_mcu_ple_gather_image();
        const mcu::GpuMcuWorkerImage img_bd = gpu_mcu_qwen4_batch_decode_image();
        const mcu::GpuMcuWorkerImage img_bmtp = gpu_mcu_qwen4_batch_mtp_image();

        constexpr std::array verify_syms{
            mcu::kGpuMcuQwen4VerifyRotG4Symbol,
            mcu::kGpuMcuQwen4VerifyBf16Symbol,
            mcu::kGpuMcuQwen4VerifyFp8Symbol,
            mcu::kGpuMcuQwen4VerifyRotG4M5Symbol,
            mcu::kGpuMcuQwen4VerifyBf16M5Symbol,
            mcu::kGpuMcuQwen4VerifyFp8M5Symbol,
        };
        constexpr std::array draft_syms{
            mcu::kGpuMcuQwen4MtpDraftFp8Symbol,
            mcu::kGpuMcuQwen4MtpDraftTreeD2Fp8Symbol,
        };
        constexpr std::array verify_m16_syms{
            mcu::kGpuMcuBatchMtpVerifyRotG4Symbol,
            mcu::kGpuMcuBatchMtpVerifyBf16Symbol,
            mcu::kGpuMcuBatchMtpVerifyFp8Symbol,
            mcu::kGpuMcuBatchMtpVerifyTreeM13RotG4Symbol,
            mcu::kGpuMcuBatchMtpVerifyTreeM13Bf16Symbol,
            mcu::kGpuMcuBatchMtpVerifyTreeM13Fp8Symbol,
        };
        const std::array<mcu::GpuMcuCoopImageRequirement, 3> coop_reqs{
            mcu::GpuMcuCoopImageRequirement{img_v, verify_syms},
            mcu::GpuMcuCoopImageRequirement{img_d, draft_syms},
            mcu::GpuMcuCoopImageRequirement{img_bmtp, verify_m16_syms},
        };
        if (const Status st = session.init_substrate(dev, coop_reqs); !st.ok()) {
            (void)shutdown();
            return st;
        }
        const uint32_t active_grid = session.active_grid();
        auto& queue = session.queue();

        Status load_error = Status::make_ok();
        auto load_mod = [&](mcu::GpuMcuAqlCodeObject& mod, const mcu::GpuMcuWorkerImage& img,
                            const char* first_sym, mcu::GpuAqlKernelMetadata& first_meta) -> bool {
            auto r = mcu::GpuMcuAqlCodeObject::load_memory(queue, img.data, img.bytes, first_sym);
            if (!r.ok()) {
                load_error = r.status().with_context(first_sym);
                return false;
            }
            mod = r.release();
            first_meta = mod.metadata();
            return true;
        };
        auto resolve_km = [&](const mcu::GpuMcuAqlCodeObject& mod, const char* sym,
                              mcu::GpuAqlKernelMetadata& dst) -> bool {
            auto r = mod.resolve_symbol(queue, sym);
            if (!r.ok()) {
                load_error = r.status().with_context(sym);
                return false;
            }
            dst = r.value();
            return true;
        };
        if (!load_mod(mod_verify, img_v, mcu::kGpuMcuQwen4VerifyRotG4Symbol, km_verify_rotg4) ||
            !resolve_km(mod_verify, mcu::kGpuMcuQwen4VerifyBf16Symbol, km_verify_bf16) ||
            !resolve_km(mod_verify, mcu::kGpuMcuQwen4VerifyFp8Symbol, km_verify_fp8) ||
            !resolve_km(mod_verify, mcu::kGpuMcuQwen4VerifyRotG4M5Symbol, km_verify_rotg4_m5) ||
            !resolve_km(mod_verify, mcu::kGpuMcuQwen4VerifyBf16M5Symbol, km_verify_bf16_m5) ||
            !resolve_km(mod_verify, mcu::kGpuMcuQwen4VerifyFp8M5Symbol, km_verify_fp8_m5) ||
            !load_mod(mod_hs, img_hs, mcu::kGpuMcuHeadScreenRotatePrepSymbol, km_hs_rot_prep) ||
            !resolve_km(mod_hs, mcu::kGpuMcuHeadScreenFwdR4Symbol, km_hs_fwd_r4) ||
            !resolve_km(mod_hs, mcu::kGpuMcuHeadScreenPickSymbol, km_hs_pick) ||
            !resolve_km(mod_hs, mcu::kGpuMcuHeadScreenDedupSymbol, km_hs_dedup) ||
            !resolve_km(mod_hs, mcu::kGpuMcuHeadScreenRefineArgmaxSymbol, km_hs_refine_argmax) ||
            !resolve_km(mod_hs, mcu::kGpuMcuHeadScreenFwdR1Symbol, km_hs_fwd_r1) ||
            !load_mod(mod_mtp, img_mtp, mcu::kGpuMcuMtpRollbackFusedSymbol, km_rollback) ||
            !resolve_km(mod_mtp, mcu::kGpuMcuMtpCopyHiddenSymbol, km_copy_hidden) ||
            !resolve_km(mod_mtp, mcu::kGpuMcuMtpSampleStage1Symbol, km_sample_s1) ||
            !resolve_km(mod_mtp, mcu::kGpuMcuMtpSampleStage2Symbol, km_sample_s2) ||
            !resolve_km(mod_mtp, mcu::kGpuMcuMtpSampleStage3Symbol, km_sample_s3) ||
            !load_mod(mod_rec, img_rec, mcu::kGpuMcuGdnCommitCompactLogSymbol, km_gdn_commit) ||
            !load_mod(mod_draft, img_d, mcu::kGpuMcuQwen4MtpDraftFp8Symbol, km_mtp_draft) ||
            !resolve_km(mod_draft, mcu::kGpuMcuQwen4MtpDraftTreeD2Fp8Symbol, km_mtp_draft_tree_d2) ||
            !load_mod(mod_ple, img_ple, mcu::kGpuMcuPleGatherNgram4Symbol, km_ple_gather) ||
            !load_mod(mod_bd, img_bd, mcu::kGpuMcuQwen4BatchHeadScreenRotatePrepWmmaSymbol,
                      km_hs_rot_prep_wmma) ||
            !resolve_km(mod_bd, mcu::kGpuMcuQwen4BatchHeadScreenFwdWmmaSymbol, km_hs_fwd_wmma) ||
            !load_mod(mod_bmtp, img_bmtp, mcu::kGpuMcuBatchMtpVerifyRotG4Symbol, km_verify_m16_rotg4) ||
            !resolve_km(mod_bmtp, mcu::kGpuMcuBatchMtpVerifyBf16Symbol, km_verify_m16_bf16) ||
            !resolve_km(mod_bmtp, mcu::kGpuMcuBatchMtpVerifyFp8Symbol, km_verify_m16_fp8) ||
            !resolve_km(mod_bmtp, mcu::kGpuMcuBatchMtpVerifyTreeM13RotG4Symbol, km_verify_tree_m13_rotg4) ||
            !resolve_km(mod_bmtp, mcu::kGpuMcuBatchMtpVerifyTreeM13Bf16Symbol, km_verify_tree_m13_bf16) ||
            !resolve_km(mod_bmtp, mcu::kGpuMcuBatchMtpVerifyTreeM13Fp8Symbol, km_verify_tree_m13_fp8)) {
            (void)shutdown();
            return load_error;
        }

        mcu::GpuMcuSessionTableSpec tspec{};
        tspec.plan_nodes = kMtpPlanNodes;
        tspec.variant_count = kMtpVariants;
        tspec.ptr_slots = kMtpPtrSlots;
        tspec.kernarg_slots = 64u;
        tspec.kernarg_slot_stride = 512u;
        tspec.completion_count = 4u;
        if (const Status st = session.allocate_tables(tspec); !st.ok()) {
            (void)shutdown();
            return st;
        }
        const char* check = std::getenv("SHELF_MCU_SAMPLING_CHECK");
        check_sampling = check != nullptr && std::strcmp(check, "1") == 0;
        hs_scratch_bytes = std::max(
            krn::head_screen_scratch_bytes(4u, 262144u, 4096u, 64u),
            krn::head_screen_scratch_bytes(16u, 262144u, 4096u, 64u));
        if (hs_scratch_bytes < 512u * 1024u) hs_scratch_bytes = 512u * 1024u;

        hipError_t alloc_err = hipSuccess;
        if ((alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_payload), sizeof(McuMtpVerifyPayload))) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_payload_staging), sizeof(McuMtpVerifyPayload),
                          hipHostMallocDefault)) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_bindings_staging),
                          kMtpPlanNodes * sizeof(mcu::McuRuntimeNodeBinding),
                          hipHostMallocDefault)) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_ring_staging),
                          mcu::sampling::kInWgpDefaultHistoryRingLen * sizeof(int32_t),
                          hipHostMallocDefault)) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_bitset_staging),
                          sampling_presence_bitset_words * sizeof(uint32_t),
                          hipHostMallocDefault)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_verify_ctrl), sizeof(krn::Qwen4_35bCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft_ctrl), sizeof(krn::Qwen4_35bCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft_verify_ctrl), sizeof(krn::Qwen4_35bVerifyCtrl))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft_scratch), krn::kQwen4_35bMtpScratchBytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft0_wide_out), 16u * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft1_wide_out), 16u * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft1_hidden_in), 3u * krn::kQwen4_35bWidth * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft0_final_out), krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_draft1_final_out), 3u * krn::kQwen4_35bHidden * sizeof(::shelf::bf16_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&hs_x_codes), 16u * 4096u)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&hs_x_scales), 16u * 32u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(&hs_scratch, hs_scratch_bytes)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&refine_max_val), 16u * 1024u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&refine_max_id), 16u * 1024u * sizeof(int32_t))) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_accept_out), sizeof(mcu::McuMtpAcceptOutput),
                          hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_accept_out),
                                    host_accept_out, 0u)) != hipSuccess ||
            (alloc_err = hipHostMalloc(reinterpret_cast<void**>(&host_emitted_ring), kMtpEmittedRingCap * sizeof(int32_t),
                          hipHostMallocMapped | hipHostMallocCoherent)) != hipSuccess ||
            (alloc_err = hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_emitted_ring),
                                    host_emitted_ring, 0u)) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&gdn_pp_delta), 32u * 32u * 4096u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&gdn_pp_k), 32u * 32u * 4096u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&gdn_pp_a), 32u * 32u * 32u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&sampling_history_ring),
                      mcu::sampling::kInWgpDefaultHistoryRingLen * sizeof(int32_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&sampling_presence_bitset),
                      sampling_presence_bitset_words * sizeof(uint32_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&sampling_cand_logits),
                      (check_sampling ? (256u + mcu::kMcuMultiWgpMaxRows + 3u) : mcu::kMcuMultiWgpMaxRows) *
                          262144u * sizeof(float))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&multi_wgp_scratch),
                      sizeof(mcu::McuMultiWgpSamplingScratch))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_ngram_ring), mcu::kMcuShadowNgramRingCap * sizeof(int32_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_ngram_buckets3),
                      mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays * sizeof(uint32_t))) != hipSuccess ||
            (alloc_err = hipMalloc(reinterpret_cast<void**>(&dev_ngram_buckets4),
                      mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays * sizeof(uint32_t))) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMalloc(mcu mtp verify runtime)", hipGetErrorString(alloc_err),
                                     __FILE__, __LINE__);
        }

        if (hipMemsetAsync(dev_verify_ctrl, 0, sizeof(krn::Qwen4_35bCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_draft_ctrl, 0, sizeof(krn::Qwen4_35bCtrl), session.copy_stream()) != hipSuccess ||
            hipMemsetAsync(dev_draft_verify_ctrl, 0, sizeof(krn::Qwen4_35bVerifyCtrl), session.copy_stream()) != hipSuccess) {
            (void)shutdown();
            return Status::hip_error("hipMemsetAsync(MCU)", "initialization failed", __FILE__, __LINE__);
        }
        *host_accept_out = mcu::McuMtpAcceptOutput{};

        static_assert(offsetof(mcu::McuBatchMtpVerifyArgs, base) == 0u);
        std::array<mcu::McuPtrArg, kMtpPtrSlots> h_ptrs{};
        h_ptrs[0].ptr = reinterpret_cast<uint64_t>(&dev_payload->verify_args_wrap);
        h_ptrs[1].ptr = reinterpret_cast<uint64_t>(&dev_payload->head_args);
        h_ptrs[2].ptr = reinterpret_cast<uint64_t>(&dev_payload->accept_args);
        h_ptrs[3].ptr = reinterpret_cast<uint64_t>(&dev_payload->rollback_args);
        h_ptrs[4].ptr = reinterpret_cast<uint64_t>(&dev_payload->commit_args);
        h_ptrs[5].ptr = reinterpret_cast<uint64_t>(&dev_payload->copy_hidden_args);
        h_ptrs[6].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_args);
        h_ptrs[7].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_head_args);
        h_ptrs[8].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft0_step_args);
        h_ptrs[9].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_args);
        h_ptrs[10].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_head_args);
        h_ptrs[11].ptr = reinterpret_cast<uint64_t>(&dev_payload->draft1_step_args);
        h_ptrs[12].ptr = reinterpret_cast<uint64_t>(&dev_payload->ple_gather_args);
        h_ptrs[13].ptr = reinterpret_cast<uint64_t>(&dev_payload->loop_continue_flag);
        h_ptrs[14].ptr = reinterpret_cast<uint64_t>(&dev_payload->bg0_step_args);
        h_ptrs[15].ptr = reinterpret_cast<uint64_t>(&dev_payload->bg1_step_args);
        h_ptrs[16].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_d0_hot_miss_flag);
        h_ptrs[17].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_dl_hot_miss_flag);
        h_ptrs[18].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_dl_continue_flag);
        h_ptrs[19].ptr = reinterpret_cast<uint64_t>(&dev_payload->bg2_step_args);
        h_ptrs[20].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_d0_flag);
        h_ptrs[21].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_d1_flag);
        h_ptrs[22].ptr = reinterpret_cast<uint64_t>(&dev_payload->branch_bg0_flag);
        h_ptrs[23].ptr = reinterpret_cast<uint64_t>(&dev_payload->multi_wgp_sampling_args);

        std::array<mcu::McuPlanNode, kMtpPlanNodes> h_plan{};
        std::array<mcu::McuKernargSourceDesc, kMtpPlanNodes> h_srcs{};
        std::array<mcu::McuRuntimeNodeBinding, kMtpPlanNodes> h_bind{};

        auto set_src = [&](uint32_t pc, uint32_t ptr_idx) {
            h_srcs[pc] = mcu::McuKernargSourceDesc{
                reinterpret_cast<uint64_t>(session.ptr_args() + ptr_idx),
                sizeof(mcu::McuPtrArg), mcu::kMcuKernargSourcePrepared};
        };
        const uint32_t kHwBar = mcu::kMcuNodeDispatch;
        const uint32_t kHwBarSig =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeForceBarrier | mcu::kMcuNodeChainSignal;
        const uint32_t kHwNoBarSigLane1 =
            mcu::kMcuNodeDispatch | mcu::kMcuNodeChainCapable |
            mcu::kMcuNodeChainSignal | mcu::kMcuNodeChainLane1;
        auto def = [&](uint32_t pc, uint16_t var_id, uint32_t flags, int32_t ptr_idx,
                       uint16_t next_pc = 0xFFFFu) {
            h_plan[pc].variant_id = var_id;
            h_plan[pc].completion_slot = 0u;
            h_plan[pc].flags = flags;
            h_plan[pc].next = (next_pc == 0xFFFFu) ? static_cast<uint16_t>(pc + 1u) : next_pc;
            if (ptr_idx >= 0) set_src(pc, static_cast<uint32_t>(ptr_idx));
            h_bind[pc].enabled = 1u;
            h_bind[pc].variant_id = var_id;
            h_bind[pc].variant_override = 0xFFFFFFFFu;
            h_bind[pc].workgroup_count_x = 1u;
            h_bind[pc].workgroup_count_y = 1u;
            h_bind[pc].workgroup_count_z = 1u;
        };

        def(0u, 10u, kHwBar, 6);
        def(1u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 14, 2u);
        def(2u, 29u, mcu::kMcuNodeMtpLoopBranch, 22, 3u);
        def(3u, 2u, kHwBar, 7);
        def(4u, 11u, kHwBar, 7);
        def(5u, 4u, kHwBar, 7);
        def(6u, 6u, kHwBarSig, 7);
        def(7u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(8u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 8);
        def(9u, 4u, mcu::kMcuNodeMtpLoopBranch, 16, 10u);
        def(10u, 29u, mcu::kMcuNodeMtpLoopBranch, 20, 11u);

        def(11u, 10u, kHwBar, 9);
        def(12u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 15, 13u);
        def(13u, 2u, kHwBar, 10);
        def(14u, 11u, kHwBar, 10);
        def(15u, 4u, kHwBar, 10, 21u);
        def(16u, 6u, kHwBarSig, 10);
        def(17u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(18u, 0u, mcu::kMcuNodeInWgpMtpDraftStep, 11);
        def(19u, 14u, mcu::kMcuNodeMtpLoopBranch, 17, 20u);
        def(20u, 11u, mcu::kMcuNodeMtpLoopBranch, 18, 29u);

        def(21u, 5u, kHwBar, 10, 16u);
        h_bind[21].enabled = 0u;
        for (uint32_t pc_u = 22u; pc_u <= 28u; ++pc_u) {
            def(pc_u, 0u, mcu::kMcuNodeEnd, -1);
        }

        def(29u, 0u, kHwBar, 0, 31u);
        def(30u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(31u, 2u, kHwBar, 1);
        def(32u, 3u, kHwBar, 1);
        def(33u, 4u, kHwBar, 1);
        def(34u, 5u, kHwBar, 1);
        def(35u, 6u, kHwBarSig, 1);
        def(36u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(37u, 14u, kHwBarSig, 23);
        def(38u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(39u, 15u, kHwBar, 23);
        def(40u, 16u, kHwBarSig, 23);
        def(41u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(42u, 0u, mcu::kMcuNodeInWgpMtpAccept, 2);
        def(43u, 0u, mcu::kMcuNodeMtpLoopBranch, 13, 44u);
        def(44u, 7u, kHwBarSig, 3);
        def(45u, 8u, kHwNoBarSigLane1, 4);
        def(46u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(47u, 0u, mcu::kMcuNodeWaitChain | mcu::kMcuNodeChainLane1, -1, kMtpEndPc);
        def(48u, 0u, mcu::kMcuNodeEnd, -1);
        def(49u, 0u, mcu::kMcuNodeEnd, -1);

        def(50u, 0u, kHwBar, 0, 52u);
        def(51u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(52u, 2u, kHwBar, 1);
        def(53u, 3u, kHwBar, 1);
        def(54u, 4u, kHwBar, 1);
        def(55u, 5u, kHwBar, 1);
        def(56u, 6u, kHwBarSig, 1);
        def(57u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(58u, 0u, mcu::kMcuNodeInWgpMtpAccept, 2);
        def(59u, 7u, kHwBarSig, 3);
        def(60u, 8u, kHwNoBarSigLane1, 4);
        def(61u, 0u, mcu::kMcuNodeWaitChain, -1);
        def(62u, 0u, mcu::kMcuNodeWaitChain | mcu::kMcuNodeChainLane1, -1, kMtpEndPc);
        h_plan[kMtpEndPc].flags = mcu::kMcuNodeEnd;
        h_bind[kMtpEndPc].enabled = 1u;

        const mcu::AqlMemoryPolicy wp = mcu::kMcuAgentAqlPolicy;
        std::array<mcu::McuKernelVariantDesc, kMtpVariants> h_vars{
            mcu::make_kernel_variant(0u, km_verify_rotg4, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(1u, km_verify_bf16, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(2u, km_hs_rot_prep, 0u, 128u, 3u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(3u, km_hs_fwd_r4, 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(4u, km_hs_pick, 0u, 512u, 3u, wp),
            mcu::make_kernel_variant(5u, km_hs_dedup, 0u, 256u, 1u, wp),
            mcu::make_kernel_variant(6u, km_hs_refine_argmax, 0u, 256u, 96u, wp),
            mcu::make_kernel_variant(7u, km_rollback, 0u, 256u, 80u, wp),
            mcu::make_kernel_variant(8u, km_gdn_commit, 0u, 128u, 128u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 1u, 30u),
            mcu::make_kernel_variant(9u, km_copy_hidden, 0u, 256u, 16u, wp),
            mcu::make_kernel_variant(10u, km_mtp_draft, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(11u, km_hs_fwd_r1, 0u, 128u, 1940u, wp),
            mcu::make_kernel_variant(12u, km_ple_gather, 0u, 256u, 2u, wp),
            mcu::make_kernel_variant(13u, km_verify_fp8, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(14u, km_sample_s1, 0u, 256u,
                                     mcu::kMcuMultiWgpMaxRows * mcu::kMcuMultiWgpParts, wp),
            mcu::make_kernel_variant(15u, km_sample_s2, 0u, 256u,
                                     mcu::kMcuMultiWgpMaxRows * mcu::kMcuMultiWgpParts, wp),
            mcu::make_kernel_variant(16u, km_sample_s3, 0u, 256u,
                                     mcu::kMcuMultiWgpMaxRows * mcu::kMcuMultiWgpParts, wp),
            mcu::make_kernel_variant(17u, km_hs_rot_prep_wmma, 0u, 32u, 8u, wp,
                                     mcu::AqlHiddenArgsPolicy::IfFits, 16u, 1u),
            mcu::make_kernel_variant(18u, km_hs_fwd_wmma, 0u, 256u, 1940u, wp),
            mcu::make_kernel_variant(19u, km_verify_m16_rotg4, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(20u, km_verify_m16_bf16, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(21u, km_verify_m16_fp8, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(22u, km_verify_rotg4_m5, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(23u, km_verify_bf16_m5, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(24u, km_verify_fp8_m5, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(25u, km_verify_tree_m13_rotg4, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(26u, km_verify_tree_m13_bf16, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(27u, km_verify_tree_m13_fp8, 0u, 256u, active_grid, wp),
            mcu::make_kernel_variant(28u, km_mtp_draft_tree_d2, 0u, 256u, active_grid, wp),
        };
        std::array<mcu::GpuMcuRetainedPacket, kMtpVariants> h_ret{};
        for (uint32_t i = 0u; i < kMtpVariants; ++i) h_ret[i] = h_vars[i].packet;

        if (const Status st = session.upload_tables(
                h_ptrs.data(), h_ptrs.size(),
                h_plan.data(), h_plan.size(),
                h_vars.data(), h_vars.size(),
                h_ret.data(), h_ret.size(),
                h_srcs.data(), h_srcs.size(),
                h_bind.data(), h_bind.size());
            !st.ok()) {
            (void)shutdown();
            return st;
        }

        std::construct_at(host_payload_staging);
        std::uninitialized_value_construct_n(host_bindings_staging, kMtpPlanNodes);

        mcu::GpuMcuSessionFsmSpec fspec{};
        fspec.plan_id = 0x4d545034u;
        fspec.variant_count = kMtpVariants;
        fspec.lds_budget_bytes = mcu::kGpuMcuDefaultFsmDynamicLdsBytes;
        fspec.chain_max_rows = 32u;
        fspec.queue_ahead_depth = 32u;
        fspec.doorbell_batch = 8u;
        fspec.active_fsms = &g_active_mcu_mtp_fsms;
        fspec.max_resident_fsms = 1u;
        if (const Status st = session.create_and_configure_fsm(fspec); !st.ok()) {
            (void)shutdown();
            return st;
        }
        initialized = true;
        return Status::make_ok();
    }

    Status ensure_fsm_started() {
        if (!initialized) {
            return Status::invalid_state("mcu mtp verify runtime not initialized",
                                         __FILE__, __LINE__);
        }
        if (!session.controller().counted()) {
            *host_accept_out = mcu::McuMtpAcceptOutput{};
        }
        bool started_now = false;
        const Status st = session.ensure_started(session.copy_stream(), &started_now);
        if (!st.ok()) return st;
        if (started_now) {
            g_mcu_mtp_fsm_start_count.fetch_add(1u, std::memory_order_relaxed);
        }
        return Status::make_ok();
    }

    Status release_fsm() noexcept {
        if (!session.fsm().valid()) return Status::make_ok();
        const Status st = session.stop_resident();
        if (!st.ok()) {
            initialized = false;
            return st;
        }
        if (upload_pending) {
            const Status wait_st = session.wait_stream(upload_stream, 5000u);
            if (!wait_st.ok()) {
                return wait_st;
            }
            upload_pending = false;
        }
        ngram_resident = false;
        ngram_synced_len = 0u;
        ngram_total_tokens = 0u;
        ngram_prefix_hash = 0u;
        return Status::make_ok();
    }

    Status shutdown() noexcept {
        Status first = Status::make_ok();
        auto note = [&](Status s) { if (!s.ok() && first.ok()) first = s; };
        if (session.fsm().valid()) {
            note(release_fsm());
            if (session.fsm().launched() || upload_pending) return first;
        }
        note(session.stop_and_drain_for_shutdown());
        if (!session.safe_to_free()) return first;
        auto free_dev = [&](auto*& p) {
            if (p != nullptr) {
                if (hipFree(p) != hipSuccess) {
                    note(Status::hip_error("hipFree(MCU)", "free failed", __FILE__, __LINE__));
                }
                p = nullptr;
            }
        };
        free_dev(dev_payload);
        free_dev(dev_verify_ctrl);
        free_dev(dev_draft_ctrl);
        free_dev(dev_draft_verify_ctrl);
        free_dev(dev_draft_scratch);
        free_dev(dev_draft0_wide_out);
        free_dev(dev_draft1_wide_out);
        free_dev(dev_draft1_hidden_in);
        free_dev(dev_draft0_final_out);
        free_dev(dev_draft1_final_out);
        free_dev(hs_x_codes);
        free_dev(hs_x_scales);
        free_dev(hs_scratch);
        free_dev(refine_max_val);
        free_dev(refine_max_id);
        free_dev(gdn_pp_delta);
        free_dev(gdn_pp_k);
        free_dev(gdn_pp_a);
        free_dev(sampling_history_ring);
        free_dev(sampling_presence_bitset);
        free_dev(sampling_cand_logits);
        free_dev(multi_wgp_scratch);
        free_dev(dfa_transitions_dev);
        free_dev(dfa_token_to_class_dev);
        dfa_transitions_cap = 0u;
        dfa_token_to_class_cap = 0u;
        cached_dfa_tr_ptr = nullptr;
        cached_dfa_version = 0u;
        cached_dfa_states = 0u;
        cached_dfa_classes = 0u;
        cached_dfa_vocab = 0u;
        env_json_dfa.reset();
        env_json_dfa_path.clear();
        env_json_dfa_stops.clear();
        free_dev(dev_ngram_ring);
        free_dev(dev_ngram_buckets3);
        free_dev(dev_ngram_buckets4);
        ngram_resident = false;
        ngram_synced_len = 0u;
        ngram_total_tokens = 0u;
        ngram_prefix_hash = 0u;
        host_ngram_ring.clear();
        host_ngram_buckets3.clear();
        host_ngram_buckets4.clear();
        auto free_host = [&](auto*& host, auto*& device_ptr) {
            if (host == nullptr) return;
            const auto err = hipHostFree(host);
            if (err != hipSuccess) {
                note(Status::hip_error("hipHostFree(mcu mtp)", hipGetErrorString(err),
                                       __FILE__, __LINE__));
            }
            host = nullptr;
            device_ptr = nullptr;
        };
        free_host(host_accept_out, dev_accept_out);
        free_host(host_emitted_ring, dev_emitted_ring);
        auto free_host_only = [&](auto*& host) {
            if (host == nullptr) return;
            const auto err = hipHostFree(host);
            if (err != hipSuccess) {
                note(Status::hip_error("hipHostFree(mcu mtp staging)", hipGetErrorString(err),
                                       __FILE__, __LINE__));
            }
            host = nullptr;
        };
        free_host_only(host_payload_staging);
        free_host_only(host_bindings_staging);
        free_host_only(host_ring_staging);
        free_host_only(host_bitset_staging);
        note(mod_bmtp.shutdown());
        note(mod_bd.shutdown());
        note(mod_ple.shutdown());
        note(mod_draft.shutdown());
        note(mod_rec.shutdown());
        note(mod_mtp.shutdown());
        note(mod_hs.shutdown());
        note(mod_verify.shutdown());
        note(session.release_resources());
        initialized = false;
        device = -1;
        return first;
    }

    ~McuMtpVerifyRuntime() { (void)shutdown(); }
};

bool populate_draft_weight_indices(const McuMtpVerifyTail& tail,
                                   const ::shelf::runtime::WeightSlot* dev_w,
                                   const ::shelf::runtime::StaticParameterSlot* dev_p,
                                   krn::Qwen4_35bMtpDraftArgs& d) noexcept {
    if (tail.draft_weights_host == nullptr || tail.draft_params_host == nullptr ||
        tail.draft_param_count < 7u || tail.draft_param_count > 16u ||
        tail.draft_weight_count < 20u || tail.draft_weight_count > 32u) {
        return false;
    }
    const WeightSlot* hw = tail.draft_weights_host;
    const uint32_t nw = tail.draft_weight_count;
    const bool has_shared = (nw == 24u);
    if (!has_shared && nw != 20u) return false;
    d.weights = dev_w;
    d.params = dev_p;
    d.w_embed = 0u;
    d.w_fc_hidden = 2u;
    d.w_fc_embed = 3u;
    d.w_q = 4u;
    d.w_k = 5u;
    d.w_v = 6u;
    d.w_o = 7u;
    d.w_router = 8u;
    uint32_t cur = 9u;
    if (has_shared) {
        d.w_shared_gate = cur++;
        d.w_shared_gate_proj = cur++;
        d.w_shared_up_proj = cur++;
        d.w_shared_down_proj = cur++;
    } else {
        d.w_shared_gate = ::shelf::runtime::kNoWeight;
        d.w_shared_gate_proj = ::shelf::runtime::kNoWeight;
        d.w_shared_up_proj = ::shelf::runtime::kNoWeight;
        d.w_shared_down_proj = ::shelf::runtime::kNoWeight;
    }
    d.w_gate_experts = cur++;
    d.w_up_experts = cur++;
    d.w_down_experts = cur++;
    d.w_attn_hc_down = cur++;
    d.w_attn_hc_up = cur++;
    d.w_attn_hc_inject = cur++;
    d.w_mlp_hc_down = cur++;
    d.w_mlp_hc_up = cur++;
    d.w_mlp_hc_inject = cur++;
    d.w_mixer_down = cur++;
    d.w_mixer_up = cur++;
    if (cur != nw) return false;
    if (hw[d.w_fc_hidden].rows != krn::kQwen4_35bHidden ||
        hw[d.w_fc_embed].rows != krn::kQwen4_35bHidden ||
        hw[d.w_q].rows != 8192u || hw[d.w_k].rows != 512u ||
        hw[d.w_v].rows != 512u || hw[d.w_o].rows != krn::kQwen4_35bHidden ||
        hw[d.w_router].rows != krn::kQwen4_35bExperts ||
        hw[d.w_attn_hc_down].rows != 256u || hw[d.w_mixer_down].rows != 256u) {
        return false;
    }
    d.p_enorm = 0u;
    d.p_hnorm = 1u;
    d.p_attn_hc_norm = 2u;
    d.p_mlp_hc_norm = 3u;
    d.p_q_norm = 4u;
    d.p_k_norm = 5u;
    d.p_mixer_norm = 6u;
    return true;
}

}

bool mcu_mtp_verify_enabled() noexcept {
    return mcu::mcu_mtp_resolved_mode() != 0u;
}

bool mcu_mtp_verify_resident_active() noexcept {
    return g_active_mcu_mtp_fsms.load(std::memory_order_acquire) != 0u;
}

uint64_t mcu_mtp_verify_fsm_start_count() noexcept {
    return g_mcu_mtp_fsm_start_count.load(std::memory_order_relaxed);
}

bool mcu_in_wgp_env_constraints_enabled() noexcept {
    const auto dry = read_env_dry_config();
    return dry.enabled != 0u || read_env_json_dfa_tokenizer() != nullptr;
}

Result<mcu::sampling::CompiledInWgpDfa> compile_qwen4_json_object_dfa_from_tokenizer(
    const std::string& tokenizer_json_path,
    std::span<const int32_t> stop_tokens,
    uint32_t vocab_size_override,
    uint32_t max_table_bytes) {
    std::ifstream ifs(tokenizer_json_path);
    if (!ifs.is_open()) {
        return Status::invalid_argument("failed to open tokenizer.json for JSON DFA",
                                        __FILE__, __LINE__);
    }
    nlohmann::json tj;
    try {
        ifs >> tj;
    } catch (const nlohmann::json::exception&) {
        return Status::invalid_argument("failed to parse tokenizer.json for JSON DFA",
                                        __FILE__, __LINE__);
    }
    if (!tj.is_object() || !tj.contains("model") || !tj["model"].is_object() ||
        !tj["model"].contains("vocab") || !tj["model"]["vocab"].is_object()) {
        return Status::invalid_argument("tokenizer.json missing object model.vocab",
                                        __FILE__, __LINE__);
    }

    if (vocab_size_override > 262144u) {
        return Status::unsupported("JSON DFA vocabulary exceeds MCU capacity", __FILE__, __LINE__);
    }
    uint32_t max_tid = vocab_size_override;
    const auto& vocab_obj = tj["model"]["vocab"];
    for (const auto& item : vocab_obj.items()) {
        if (!item.value().is_number_integer()) continue;
        const int64_t tid = item.value().get<int64_t>();
        if (tid < 0 || tid >= 262144 || (vocab_size_override && tid >= vocab_size_override)) {
            return Status::invalid_argument("JSON DFA token outside vocabulary", __FILE__, __LINE__);
        }
        if (tid >= 0 && static_cast<uint32_t>(tid) + 1u > max_tid) {
            max_tid = static_cast<uint32_t>(tid) + 1u;
        }
    }
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& item : tj["added_tokens"]) {
            if (!item.is_object() || !item.contains("id") || !item["id"].is_number_integer()) {
                continue;
            }
            const int64_t tid = item["id"].get<int64_t>();
            if (tid < 0 || tid >= 262144 || (vocab_size_override && tid >= vocab_size_override)) {
                return Status::invalid_argument("JSON DFA token outside vocabulary", __FILE__, __LINE__);
            }
            if (tid >= 0 && static_cast<uint32_t>(tid) + 1u > max_tid) {
                max_tid = static_cast<uint32_t>(tid) + 1u;
            }
        }
    }
    if (max_tid == 0u) {
        return Status::invalid_argument("empty vocabulary in tokenizer.json",
                                        __FILE__, __LINE__);
    }

    const auto u2b = build_gpt2_u2b_table();
    std::vector<std::string> pieces(max_tid);
    for (const auto& item : vocab_obj.items()) {
        if (!item.value().is_number_integer()) continue;
        const int64_t tid = item.value().get<int64_t>();
        if (tid >= 0 && static_cast<uint32_t>(tid) < max_tid) {
            pieces[static_cast<uint32_t>(tid)] = decode_byte_level_token_surface(item.key(), u2b);
        }
    }
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& item : tj["added_tokens"]) {
            if (!item.is_object() || !item.contains("id") || !item["id"].is_number_integer() ||
                !item.contains("content") || !item["content"].is_string()) {
                continue;
            }
            const int64_t tid = item["id"].get<int64_t>();
            if (item.contains("special") && !item["special"].is_boolean()) {
                return Status::invalid_argument("invalid special token flag", __FILE__, __LINE__);
            }
            const bool special = item.value("special", false);
            if (special) pieces[static_cast<uint32_t>(tid)].clear();
            if (tid >= 0 && static_cast<uint32_t>(tid) < max_tid && !special) {
                pieces[static_cast<uint32_t>(tid)] = item["content"].get<std::string>();
            }
        }
    }

    return mcu::sampling::compile_json_object_dfa_from_vocab(
        pieces, stop_tokens, max_table_bytes, max_tid);
}

Status prepare_mcu_sampling(void* runtime, std::vector<int32_t> stops, uint32_t vocab,
                            mcu::sampling::InWgpSamplingState& state, uint32_t& version,
                            uint32_t& accept_state) {
    auto* rt = static_cast<McuMtpVerifyRuntime*>(runtime);
    if (rt == nullptr || !rt->initialized || vocab == 0u || vocab > 262144u) {
        return Status::unsupported("MCU sampling requires a supported Qwen4 executor", __FILE__, __LINE__);
    }
    state.vocab_size = vocab;
    state.dry = read_env_dry_config();
    if (!mcu::sampling::dry_config_valid(state.dry, state.layout.history_ring_len)) {
        return Status::invalid_argument("invalid MCU DRY parameters", __FILE__, __LINE__);
    }
    if (const char* path = read_env_json_dfa_tokenizer()) {
        std::sort(stops.begin(), stops.end());
        stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
        if (!rt->env_json_dfa || rt->env_json_dfa_path != path ||
            rt->env_json_dfa_stops != stops || rt->env_json_dfa->vocab_size != vocab) {
            auto compiled = compile_qwen4_json_object_dfa_from_tokenizer(path, stops, vocab);
            if (!compiled.ok()) return compiled.status();
            rt->env_json_dfa = std::make_unique<mcu::sampling::CompiledInWgpDfa>(compiled.release());
            rt->env_json_dfa_path = path;
            rt->env_json_dfa_stops = std::move(stops);
            ++rt->env_json_dfa_version;
        }
        const auto& dfa = *rt->env_json_dfa;
        if (dfa.num_states == 0u || !mcu::sampling::dfa_state_has_outgoing(dfa.view(), dfa.start_state)) {
            return Status::unsupported("JSON DFA has no valid first token", __FILE__, __LINE__);
        }
        state.dfa = dfa.view();
        state.layout.dfa_table_bytes = dfa.actual_table_bytes;
        state.dfa_current_state = dfa.start_state;
        accept_state = dfa.accept_state;
        version = rt->env_json_dfa_version;
        if (!dfa.fits_in_wgp) state.in_wgp_execution_allowed = 0u;
    }
    return Status::make_ok();
}

Status warmup_qwen4_35b_mcu_mtp_verify(int device, void*& runtime) {
    if (!mcu_mtp_verify_enabled() || runtime != nullptr ||
        !mcu::gpu_mcu_device_supported(device)) return Status::make_ok();
    auto rt = std::make_unique<McuMtpVerifyRuntime>();
    Status st = rt->init(device);
    if (st.ok() || !rt->session.safe_to_free()) runtime = rt.release();
    return st;
}

Status release_qwen4_35b_mcu_mtp_verify(void* runtime) noexcept {
    auto* rt = static_cast<McuMtpVerifyRuntime*>(runtime);
    if (rt == nullptr) return Status::make_ok();
    return rt->release_fsm();
}

bool is_qwen4_35b_mcu_mtp_verify_resident(void* runtime) noexcept {
    const auto* rt = static_cast<const McuMtpVerifyRuntime*>(runtime);
    return rt != nullptr && rt->session.controller().counted() && rt->session.fsm().running();
}

uint32_t set_qwen4_35b_mcu_mtp_max_loop_rounds(void* runtime, uint32_t max_rounds) noexcept {
    auto* rt = static_cast<McuMtpVerifyRuntime*>(runtime);
    if (rt == nullptr) return 0u;
    return std::exchange(rt->serve_max_loop_rounds, max_rounds);
}

::shelf::execution::McuMtpSamplingOverride set_qwen4_35b_mcu_mtp_sampling_override(
    void* runtime, ::shelf::execution::McuMtpSamplingOverride override_cfg) noexcept {
    auto* rt = static_cast<McuMtpVerifyRuntime*>(runtime);
    if (rt == nullptr) return {};
    return std::exchange(rt->serve_sampling, override_cfg);
}

Status shutdown_qwen4_35b_mcu_mtp_verify(void* runtime) noexcept {
    auto* rt = static_cast<McuMtpVerifyRuntime*>(runtime);
    if (rt == nullptr) return Status::make_ok();
    Status st = rt->shutdown();
    if (rt->session.safe_to_free() && !rt->upload_pending) delete rt;
    return st;
}

Result<bool> try_launch_qwen4_35b_mcu_mtp_verify(
    const Program& program,
    size_t tail_begin,
    const krn::Qwen4_35bMegakernelArgs& base_verify_args,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    McuMtpVerifyTail* tail = ctx.mcu_mtp_tail;
    if (!mcu_mtp_verify_enabled() || tail == nullptr || ctx.capturing_graph ||
        ctx.cvec.valid() || ctx.tp_active || ctx.tp_size > 1u || ctx.num_requests != 1u ||
        ctx.actual_rows < 2u || ctx.actual_rows > 16u ||
        ctx.actual_rows != tail->drafts + 1u ||
        ctx.actual_outputs != ctx.actual_rows ||
        ctx.head_screen_codes == nullptr || ctx.head_screen_scales == nullptr ||
        ctx.head_screen_source == nullptr ||
        ctx.head_screen_mode != krn::HeadScreenMode::Bit3 ||
        (base_verify_args.kv_dtype != krn::KVCacheDType::ROTG4 &&
         base_verify_args.kv_dtype != krn::KVCacheDType::BF16 &&
         base_verify_args.kv_dtype != krn::KVCacheDType::FP8_E4M3)) {
        return false;
    }

    const WeightSlot* lm_w = nullptr;
    for (size_t i = tail_begin; i < program.dispatches.size(); ++i) {
        const auto& d = program.dispatches[i];
        if (d.kernel_id == KernelId::LINEAR_EXL3_INT8 &&
            d.weight_index < ctx.weight_count &&
            ctx.weights[d.weight_index].payload.exl3.codes == ctx.head_screen_source) {
            lm_w = &ctx.weights[d.weight_index];
            break;
        }
    }
    if (lm_w == nullptr || lm_w->payload.exl3.ka != 6u || lm_w->payload.exl3.half_rate != 0u ||
        lm_w->rows == 0u || (lm_w->rows % 128u) != 0u ||
        lm_w->cols != krn::kQwen4_35bHidden ||
        lm_w->payload.exl3.suh == nullptr || lm_w->payload.exl3.svh == nullptr) {
        return false;
    }

    const bool auto_loop = tail->autonomous_loop && (tail->drafts >= 2u && tail->drafts <= 15u);
    if (auto_loop) {
        if (tail->draft0_rows == 0u || tail->draft0_rows > 16u ||
            tail->draft_fp8_k_pool == nullptr || tail->draft_fp8_v_pool == nullptr ||
            tail->draft_fp8_k_scale_pool == nullptr || tail->draft_fp8_v_scale_pool == nullptr ||
            tail->draft_block_table_dev == nullptr || tail->draft_page_tokens == 0u ||
            tail->hidden_cache_dst == nullptr) {
            return false;
        }
        if (base_verify_args.ple_external != nullptr && !tail->has_ple_gather) {
            return false;
        }
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;
    auto* rt = static_cast<McuMtpVerifyRuntime*>(tail->runtime);
    if (rt == nullptr || rt->device != device || !rt->initialized ||
        rt->host_payload_staging == nullptr || rt->host_bindings_staging == nullptr ||
        rt->host_ring_staging == nullptr || rt->host_bitset_staging == nullptr) {
        return false;
    }

    const uint32_t rows = ctx.actual_rows;
    const uint32_t vocab = lm_w->rows;
    const uint32_t hidden = lm_w->cols;
    const uint32_t hot = std::min(ctx.head_screen_hot, vocab / 128u);
    if (hot == 0u || vocab > 262144u) return false;

    mcu::sampling::InWgpDryConfig active_dry{};
    if (tail->in_wgp_dry_config != nullptr) {
        active_dry = *static_cast<const mcu::sampling::InWgpDryConfig*>(tail->in_wgp_dry_config);
    } else if (rt->serve_sampling.active && rt->serve_sampling.allow_env_dry) {
        active_dry = read_env_dry_config();
    }
    mcu::sampling::InWgpStochasticConfig active_stoch{};
    if (rt->serve_sampling.active) {
        active_stoch.temperature = rt->serve_sampling.temperature;
        active_stoch.top_p = rt->serve_sampling.top_p;
        active_stoch.min_p = rt->serve_sampling.min_p;
        active_stoch.top_k = rt->serve_sampling.top_k;
        active_stoch.seed = rt->serve_sampling.seed;
        active_stoch.sample_index = rt->serve_sampling.sample_index;
    }
    mcu::sampling::InWgpDfaDesc host_dfa{};
    const uint32_t active_dfa_version = tail->dfa_upload_version;
    const uint32_t active_dfa_state = tail->dfa_start_state;
    if (tail->in_wgp_dfa_desc != nullptr) {
        host_dfa = *static_cast<const mcu::sampling::InWgpDfaDesc*>(tail->in_wgp_dfa_desc);
    }
    const bool use_in_wgp_sampling =
        !mcu::sampling::in_wgp_is_finite_f32(active_stoch.temperature) ||
        active_stoch.temperature != 0.0f ||
        tail->presence_penalty != 0.0f ||
        tail->frequency_penalty != 0.0f ||
        tail->repetition_penalty != 1.0f ||
        active_dry.enabled != 0u ||
        host_dfa.enabled != 0u ||
        tail->unsupported_constraints;
    const auto coupling_policy = ::shelf::runtime::resolve_spec_coupling_policy();
    const bool use_draft_gumbel_coupling =
        use_in_wgp_sampling && auto_loop && rt->sampling_cand_logits != nullptr &&
        mcu::sampling::in_wgp_gumbel_coupling_eligible(
            active_stoch.temperature, active_stoch.top_k,
            host_dfa.enabled != 0u, active_dry.enabled != 0u,
            rt->check_sampling, coupling_policy.is_off());

    static const uint32_t draft_hot_cap = [] {
        const char* env = std::getenv("SHELF_MCU_DRAFT_HOT");
        if (env != nullptr && env[0] != '\0') {
            const unsigned long v = std::strtoul(env, nullptr, 10);
            if (v >= 4u && v <= 64u) return static_cast<uint32_t>(v);
        }
        return 16u;
    }();
    const uint32_t draft_hot = std::min(hot, draft_hot_cap);
    static const bool draft_hot_vocab_enabled = [] {
        const char* env = std::getenv("SHELF_MCU_DRAFT_HOT_VOCAB");
        if (env == nullptr || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0;
    }();
    static const uint32_t draft_hot_vocab_blocks = [] {
        const char* env = std::getenv("SHELF_MCU_DRAFT_HOT_BLOCKS");
        if (env != nullptr && env[0] != '\0') {
            const unsigned long v = std::strtoul(env, nullptr, 10);
            if (v >= 8u && v <= mcu::kMcuDraftHotMaxBlocks) return static_cast<uint32_t>(v);
        }
        return 32u;
    }();
    static const float draft_hot_vocab_margin = [] {
        const char* env = std::getenv("SHELF_MCU_DRAFT_HOT_MARGIN");
        return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 5.0f;
    }();
    static const float draft_hot_vocab_drop = [] {
        const char* env = std::getenv("SHELF_MCU_DRAFT_HOT_DROP");
        return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 3.0f;
    }();
    static const uint32_t elastic_k_cfg = [] {
        const char* env = std::getenv("SHELF_MCU_MTP_ELASTIC_K");
        if (env != nullptr && env[0] != '\0') {
            const unsigned long v = std::strtoul(env, nullptr, 10);
            if (v >= 2u && v <= 15u) return static_cast<uint32_t>(v);
        }
        return 0u;
    }();
    static const float elastic_margin_th = [] {
        const char* env = std::getenv("SHELF_MCU_MTP_ELASTIC_TH");
        return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 4.0f;
    }();
    const char* ngram_env = std::getenv("SHELF_MCU_MTP_NGRAM");
    const bool shadow_ngram_enabled =
        (ngram_env != nullptr && ngram_env[0] != '\0')
            ? (std::strcmp(ngram_env, "0") != 0)
            : tail->ngram_requested;
    const bool has_gdn_hist =
        base_verify_args.gdn_conv_history_store != nullptr ||
        (base_verify_args.gdn_state.conv_base != nullptr &&
         base_verify_args.gdn_state.num_gdn_states > 0u);
    const uint32_t gdn_hist_capture =
        base_verify_args.gdn_conv_history_store != nullptr
            ? base_verify_args.gdn_conv_history_capture_rows
            : 0u;
    const bool has_qsa_hist =
        base_verify_args.qsa_partial_history != nullptr ||
        base_verify_args.qsa_count_history != nullptr ||
        (base_verify_args.qsa_state.partial_base != nullptr &&
         base_verify_args.qsa_state.num_qsa_states > 0u);
    const uint32_t qsa_hist_rows =
        (base_verify_args.qsa_partial_history != nullptr &&
         base_verify_args.qsa_count_history != nullptr)
            ? base_verify_args.qsa_history_rows
            : 0u;
    const bool has_ple_hist =
        base_verify_args.ple_conv_history_store != nullptr ||
        base_verify_args.ple_conv_state_base != nullptr;
    const uint32_t ple_hist_rows =
        base_verify_args.ple_conv_history_store != nullptr
            ? base_verify_args.ple_conv_history_rows
            : 0u;
    const uint32_t max_rows_cap = mcu::mcu_mtp_verify_max_rows_cap(
        rows, tail->max_verify_rows,
        has_gdn_hist, gdn_hist_capture,
        has_qsa_hist, qsa_hist_rows,
        has_ple_hist, ple_hist_rows);
    if (max_rows_cap < rows) return false;
    const ::shelf::bf16_t* qsa_idx_k_norm_ptrs[16]{};
    uint32_t qsa_norm_found = 0u;
    if (ctx.host_parameters != nullptr) {
        for (const auto& op : program.dispatches) {
            if (op.kernel_id == KernelId::QSA_KEY_CACHE && qsa_norm_found < 16u &&
                op.parameter_index0 < ctx.host_parameter_count) {
                qsa_idx_k_norm_ptrs[qsa_norm_found++] =
                    static_cast<const ::shelf::bf16_t*>(ctx.host_parameters[op.parameter_index0].device_ptr);
            }
        }
    }
    bool qsa_norm_ok = (base_verify_args.qsa_state.num_qsa_states > 0u &&
                        base_verify_args.qsa_state.num_qsa_states <= 16u &&
                        qsa_norm_found == base_verify_args.qsa_state.num_qsa_states);
    for (uint32_t i = 0u; i < qsa_norm_found && qsa_norm_ok; ++i) {
        if (qsa_idx_k_norm_ptrs[i] == nullptr) qsa_norm_ok = false;
    }
    const bool tree_m13_kv_ok =
        qsa_norm_ok &&
        base_verify_args.qsa_compress_ratio > 0u &&
        base_verify_args.qsa_compress_ratio <= 16u &&
        base_verify_args.qsa_state.pooled_base != nullptr &&
        base_verify_args.qsa_state.partial_base != nullptr &&
        base_verify_args.qsa_partial_history != nullptr &&
        ((base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 &&
          base_verify_args.k_rotg4_pool_mut != nullptr &&
          base_verify_args.v_rotg4_pool_mut != nullptr &&
          base_verify_args.rotg4_page_tokens > 0u) ||
         (base_verify_args.kv_dtype == krn::KVCacheDType::BF16 &&
          base_verify_args.kv_bf16.k_pool != nullptr &&
          base_verify_args.kv_bf16.v_pool != nullptr &&
          base_verify_args.kv_bf16.page_tokens > 0u) ||
         (base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 &&
          base_verify_args.k_rotg4_pool_mut != nullptr &&
          base_verify_args.v_rotg4_pool_mut != nullptr &&
          base_verify_args.k_rotg4_host_pool == nullptr &&
          base_verify_args.rotg4_page_tokens > 0u));
    const uint32_t tree_m13_sink =
        (base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4)
            ? base_verify_args.rotg4_format.sink_tokens
            : 0u;
    const bool tree_m13_enabled =
        auto_loop &&
        mcu_mtp_tree_m13_env_enabled() &&
        max_rows_cap >= 13u &&
        (!has_gdn_hist || gdn_hist_capture >= 13u) &&
        (!has_qsa_hist || qsa_hist_rows >= 13u) &&
        (!has_ple_hist || ple_hist_rows >= 13u) &&
        tree_m13_kv_ok &&
        rt->sampling_cand_logits != nullptr;
    const bool tree_m13_start_active =
        tree_m13_enabled &&
        tail->cur_target_pos + 13u <= tail->max_target_pos &&
        tail->cur_target_pos + 12u <= tail->max_draft_pos &&
        tail->cur_target_pos >= tree_m13_sink &&
        tail->remaining_tokens >= 3u;
    float* const draft_cand_logits = rt->sampling_cand_logits != nullptr
        ? (rt->check_sampling
               ? (rt->sampling_cand_logits +
                  static_cast<size_t>(256u + mcu::kMcuMultiWgpMaxRows) * vocab)
               : rt->sampling_cand_logits)
        : nullptr;
    const uint32_t elastic_max_drafts =
        (auto_loop && (!use_in_wgp_sampling || use_draft_gumbel_coupling) && !tree_m13_enabled &&
         elastic_k_cfg > tail->drafts && max_rows_cap > tail->drafts + 1u)
            ? std::min(elastic_k_cfg, max_rows_cap - 1u)
            : tail->drafts;
    const uint32_t ngram_max_drafts =
        (auto_loop && shadow_ngram_enabled && !use_in_wgp_sampling && !use_draft_gumbel_coupling &&
         !tree_m13_enabled && max_rows_cap > 1u)
            ? (max_rows_cap - 1u)
            : elastic_max_drafts;
    const uint32_t peak_verify_rows = std::max(
        std::max(elastic_max_drafts + 1u, ngram_max_drafts + 1u),
        tree_m13_enabled ? 13u : 0u);
    const bool use_hot_vocab =
        draft_hot_vocab_enabled && !use_draft_gumbel_coupling && !tree_m13_enabled;
    const uint32_t draft_hs_hot = std::min(
        vocab / 128u,
        std::max(draft_hot,
                 (use_draft_gumbel_coupling || tree_m13_enabled)
                     ? hot
                     : (use_hot_vocab ? draft_hot_vocab_blocks : 0u)));
    const uint32_t draft1_hs_max_unique = std::min(3u * draft_hs_hot, vocab / 128u);
    const uint32_t max_unique = std::min(peak_verify_rows * hot, vocab / 128u);
    if (max_unique > 1024u) return false;
    const std::size_t need_scratch = std::max({
        krn::head_screen_scratch_bytes(peak_verify_rows, vocab, hidden, hot),
        krn::head_screen_scratch_bytes(1u, vocab, hidden, draft_hs_hot),
        tree_m13_enabled ? krn::head_screen_scratch_bytes(3u, vocab, hidden, draft_hs_hot) : std::size_t{0u},
    });
    if (need_scratch == 0u || need_scratch > rt->hs_scratch_bytes) return false;

    McuMtpVerifyPayload& p = *rt->host_payload_staging;
    p = McuMtpVerifyPayload{};
    p.verify_args_wrap.base = base_verify_args;
    p.verify_args_wrap.base.ctrl = rt->dev_verify_ctrl;
    p.verify_args_wrap.anchor = nullptr;

    bool need_ngram_upload = false;
    uint32_t ngram_total_hist = 0u;
    auto hist_at = [&](uint32_t idx) -> int32_t {
        if (idx < tail->ngram_history_len) {
            return tail->ngram_history_tokens[idx];
        }
        return tail->ngram_history_suffix_tokens[idx - tail->ngram_history_len];
    };
    auto ngram_fp = [&](uint32_t len, auto&& getter) -> uint64_t {
        uint64_t h = host_ngram_splitmix64(static_cast<uint64_t>(len) ^ 0x517cc1b727220a95ULL);
        const uint32_t head_n = len < 8u ? len : 8u;
        for (uint32_t i = 0u; i < head_n; ++i) {
            h = host_ngram_splitmix64(h ^ static_cast<uint32_t>(getter(i)));
        }
        const uint32_t tail_start = len > 8u ? (len - 8u) : 0u;
        for (uint32_t i = tail_start; i < len; ++i) {
            h = host_ngram_splitmix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(getter(i))) + 0x9e3779b97f4a7c15ULL));
        }
        return h;
    };

    const bool fuse_draft_rotate_prep = auto_loop && hidden == 2048u &&
        lm_w->payload.exl3.suh != nullptr && rt->hs_x_codes != nullptr &&
        rt->hs_x_scales != nullptr && rt->hs_scratch != nullptr;
    if (auto_loop) {
        p.verify_tokens_dev[0] = tail->initial_pending_token;
        for (uint32_t i = 0u; i < 16u; ++i) {
            p.verify_positions_dev[i] = tail->cur_target_pos + i;
            p.verify_rope_positions_dev[i] = tail->cur_target_pos + i;
            p.verify_slots_dev[i] = tail->slot;
        }
        for (uint32_t i = 0u; i < tail->draft0_rows && i < 16u; ++i) {
            p.draft0_tokens_dev[i] = tail->draft0_tokens[i];
            p.draft0_positions_dev[i] = tail->draft0_positions[i];
        }
        p.verify_args_wrap.base.token_ids = rt->dev_payload->verify_tokens_dev;
        p.verify_args_wrap.base.positions = rt->dev_payload->verify_positions_dev;
        p.verify_args_wrap.base.rope_positions = rt->dev_payload->verify_rope_positions_dev;
        p.verify_args_wrap.base.slots = rt->dev_payload->verify_slots_dev;
        p.verify_args_wrap.base.tree_branch_leaf = 0u;

        for (uint32_t i = 0u; i < tail->draft_weight_count && i < 32u; ++i) {
            p.draft_weights_dev[i] = tail->draft_weights_host[i];
        }
        for (uint32_t i = 0u; i < tail->draft_param_count && i < 16u; ++i) {
            p.draft_params_dev[i] = tail->draft_params_host[i];
        }
        auto fill_draft_base = [&](krn::Qwen4_35bMtpDraftArgs& da) -> bool {
            if (!populate_draft_weight_indices(
                    *tail, rt->dev_payload->draft_weights_dev,
                    rt->dev_payload->draft_params_dev, da)) {
                return false;
            }
            da.scratch = rt->dev_draft_scratch;
            da.ctrl = rt->dev_draft_ctrl;
            da.verify_ctrl = rt->dev_draft_verify_ctrl;
            da.fp8_k_pool = tail->draft_fp8_k_pool;
            da.fp8_v_pool = tail->draft_fp8_v_pool;
            da.fp8_k_scale_pool = tail->draft_fp8_k_scale_pool;
            da.fp8_v_scale_pool = tail->draft_fp8_v_scale_pool;
            da.block_table = tail->draft_block_table_dev;
            da.block_table_stride = tail->draft_block_table_stride;
            da.num_pages = tail->draft_num_pages;
            da.page_tokens = tail->draft_page_tokens;
            da.sink_tokens = tail->draft_sink_tokens;
            da.window_tokens = tail->draft_window_tokens;
            da.kv_valid_from = tail->draft_kv_valid_from;
            da.sink_valid = tail->draft_sink_valid;
            da.rope_inv_freq = base_verify_args.rope_inv_freq;
            da.rope_has_inv_freq = base_verify_args.rope_has_inv_freq;
            da.rope_theta = base_verify_args.rope_theta;
            da.rope_attention_factor = base_verify_args.rope_attention_factor;
            da.eps = base_verify_args.eps;
            return true;
        };
        if (!fill_draft_base(p.draft0_args) || !fill_draft_base(p.draft1_args) ||
            !fill_draft_base(p.draft2_args)) {
            return false;
        }
        p.draft0_args.token_ids = rt->dev_payload->draft0_tokens_dev;
        p.draft0_args.positions = rt->dev_payload->draft0_positions_dev;
        p.draft0_args.hidden_in = static_cast<const ::shelf::bf16_t*>(tail->hidden_cache_dst);
        p.draft0_args.wide_hidden_out = rt->dev_draft0_wide_out;
        p.draft0_args.final_hidden_out = rt->dev_draft0_final_out;
        p.draft0_args.rows = tail->draft0_rows;

        p.draft1_args.token_ids = rt->dev_payload->draft1_tokens_dev;
        p.draft1_args.positions = rt->dev_payload->draft1_positions_dev;
        p.draft1_args.hidden_in = rt->dev_draft0_wide_out;
        p.draft1_args.wide_hidden_out = rt->dev_draft1_wide_out;
        p.draft1_args.final_hidden_out = rt->dev_draft1_final_out;
        p.draft1_args.rows = 1u;

        p.draft2_args.token_ids = rt->dev_payload->draft2_tokens_dev;
        p.draft2_args.positions = rt->dev_payload->draft2_positions_dev;
        p.draft2_args.hidden_in = rt->dev_draft1_wide_out;
        p.draft2_args.wide_hidden_out = rt->dev_draft0_wide_out;
        p.draft2_args.final_hidden_out = rt->dev_draft0_final_out;
        p.draft2_args.rows = 1u;

        static const uint32_t draft_prune_cfg = [] {
            uint32_t min_hot = 4u;
            if (const char* env = std::getenv("SHELF_MCU_HS_MIN_HOT"); env != nullptr && env[0] != '\0') {
                const unsigned long v = std::strtoul(env, nullptr, 10);
                if (v >= 1u && v <= 64u) min_hot = static_cast<uint32_t>(v);
            }
            float gap = 8.0f;
            if (const char* env = std::getenv("SHELF_MCU_DRAFT_HS_PRUNE_GAP"); env != nullptr && env[0] != '\0') {
                gap = std::strtof(env, nullptr);
            }
            return mcu::pack_head_screen_prune_cfg(min_hot, gap);
        }();
        auto fill_draft_head = [&](mcu::McuHeadScreenVerifyArgs& ha, const ::shelf::bf16_t* hptr) {
            ha.hidden = hptr;
            ha.suh = static_cast<const uint16_t*>(lm_w->payload.exl3.suh);
            ha.screen_codes = ctx.head_screen_codes;
            ha.screen_scales = ctx.head_screen_scales;
            ha.trellis = static_cast<const uint16_t*>(lm_w->payload.exl3.codes);
            ha.svh = static_cast<const uint16_t*>(lm_w->payload.exl3.svh);
            ha.x_codes = rt->hs_x_codes;
            ha.x_scales = rt->hs_x_scales;
            ha.scratch = rt->hs_scratch;
            ha.refine_max_val = rt->refine_max_val;
            ha.refine_max_id = rt->refine_max_id;
            ha.rows = 1u;
            ha.vocab = vocab;
            ha.hidden_size = hidden;
            ha.input_stride = hidden;
            ha.code_stride = hidden;
            ha.scale_stride = hidden >> 7u;
            ha.hot = draft_hs_hot;
            ha.max_unique = draft_hs_hot;
            ha.prune_cfg = draft_prune_cfg;
            ha.full_logits = (use_draft_gumbel_coupling || tree_m13_start_active) ? draft_cand_logits : nullptr;
            ha.full_logits_use_screen = (use_draft_gumbel_coupling || tree_m13_start_active) ? 1u : 0u;
        };
        fill_draft_head(p.draft0_head_args, rt->dev_draft0_final_out);
        fill_draft_head(p.draft1_head_args, rt->dev_draft1_final_out);
        fill_draft_head(p.draft2_head_args, rt->dev_draft0_final_out);
        if (tree_m13_start_active) {
            p.draft1_head_args.rows = 3u;
            p.draft1_head_args.max_unique = draft1_hs_max_unique;
        }
        if (fuse_draft_rotate_prep) {
            const auto* suh_ptr = static_cast<const uint16_t*>(lm_w->payload.exl3.suh);
            for (auto* da : {&p.draft0_args, &p.draft1_args, &p.draft2_args}) {
                da->hs_suh = suh_ptr;
                da->hs_x_codes = rt->hs_x_codes;
                da->hs_x_scales = rt->hs_x_scales;
                da->hs_scratch = rt->hs_scratch;
            }
        }

        if (use_hot_vocab) {
            const uint32_t nb = vocab >> 7u;
            const uint32_t cap = std::min(draft_hot_vocab_blocks, std::min(nb, mcu::kMcuDraftHotMaxBlocks));
            p.hot_vocab.enabled = 1u;
            p.hot_vocab.max_blocks = cap;
            p.hot_vocab.vocab_blocks = nb;
            p.hot_vocab.margin_thresh = draft_hot_vocab_margin;
            p.hot_vocab.floor_drop = draft_hot_vocab_drop;
            p.hot_vocab.ema_top1 = 0.0f;
            p.hot_vocab.active_pass = 0u;
            std::vector<uint32_t> blk_freq(nb, 0u);
            const uint32_t hist_total = tail->ngram_history_len + tail->ngram_history_suffix_len;
            const uint32_t scan_beg = hist_total > 2048u ? (hist_total - 2048u) : 0u;
            for (uint32_t i = scan_beg; i < hist_total; ++i) {
                const int32_t t = hist_at(i);
                if (t >= 0) {
                    const uint32_t b = static_cast<uint32_t>(t) >> 7u;
                    if (b < nb) blk_freq[b] += 1u;
                }
            }
            if (tail->initial_pending_token >= 0) {
                const uint32_t b = static_cast<uint32_t>(tail->initial_pending_token) >> 7u;
                if (b < nb) blk_freq[b] += 4u;
            }
            std::vector<std::pair<uint32_t, uint32_t>> scored;
            scored.reserve(128u);
            for (uint32_t b = 0u; b < nb; ++b) {
                if (blk_freq[b] > 0u) scored.emplace_back(blk_freq[b], b);
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
            });
            uint32_t cnt = 0u;
            const uint32_t prompt_cap = std::min(cap, static_cast<uint32_t>(scored.size()));
            for (uint32_t i = 0u; i < prompt_cap && cnt < cap; ++i) {
                p.hot_vocab.blocks[cnt++] = static_cast<int32_t>(scored[i].second);
            }
            for (uint32_t b = 0u; b < nb && cnt < cap; ++b) {
                if (blk_freq[b] == 0u) {
                    p.hot_vocab.blocks[cnt++] = static_cast<int32_t>(b);
                }
            }
            p.hot_vocab.count = cnt;
        }
        p.draft_loop_step = 1u;
        p.prev_full_accept = 0u;

        const auto dyn_k_env = mcu::read_mcu_mtp_dyn_k_env();
        const bool dyn_k_enabled =
            dyn_k_env == mcu::McuMtpDynKEnvMode::ForceOn
                ? true
                : (dyn_k_env == mcu::McuMtpDynKEnvMode::ForceOff ? false : tail->dyn_k_enabled);
        const float dyn_k_th1 = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_TH1");
            return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 1.0f;
        }();
        const float dyn_k_th3 = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_TH3");
            return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 3.0f;
        }();

        static const uint32_t ngram_min_rep = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_NGRAM_REP");
            if (env == nullptr || env[0] == '\0') return 6u;
            const unsigned long v = std::strtoul(env, nullptr, 10);
            return v >= 3ul ? static_cast<uint32_t>(v) : 3u;
        }();
        static const uint32_t ngram_min_ext = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_NGRAM_EXT");
            if (env == nullptr || env[0] == '\0') return 5u;
            const unsigned long v = std::strtoul(env, nullptr, 10);
            return v >= 3ul ? static_cast<uint32_t>(v) : 3u;
        }();
        static const uint32_t ngram_min_full = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_NGRAM_FULL");
            if (env == nullptr || env[0] == '\0') return 8u;
            const unsigned long v = std::strtoul(env, nullptr, 10);
            return v >= 4ul ? static_cast<uint32_t>(v) : 4u;
        }();
        if (shadow_ngram_enabled && !use_draft_gumbel_coupling && !tree_m13_enabled) {
            constexpr uint32_t kCap = mcu::kMcuShadowNgramRingCap;
            constexpr uint32_t kMask = mcu::kMcuShadowNgramRingMask;
            constexpr std::size_t kBktElems =
                static_cast<std::size_t>(mcu::kMcuShadowNgramBuckets) * mcu::kMcuShadowNgramWays;
            const uint32_t len0 =
                (tail->ngram_history_tokens != nullptr) ? tail->ngram_history_len : 0u;
            const uint32_t len1 =
                (tail->ngram_history_suffix_tokens != nullptr) ? tail->ngram_history_suffix_len : 0u;
            ngram_total_hist = len0 + len1;
            const uint64_t req_key =
                ::shelf::runtime::request_handle_key(tail->request_handle);
            const bool can_reuse =
                rt->ngram_resident &&
                rt->ngram_req_handle == req_key &&
                rt->ngram_slot == tail->slot &&
                ngram_total_hist >= rt->ngram_synced_len &&
                (ngram_total_hist - rt->ngram_synced_len) <= 16u &&
                ngram_fp(rt->ngram_synced_len, hist_at) == rt->ngram_prefix_hash;

            p.shadow_ngram.ring = rt->dev_ngram_ring;
            p.shadow_ngram.buckets3 = rt->dev_ngram_buckets3;
            p.shadow_ngram.buckets4 = rt->dev_ngram_buckets4;
            p.shadow_ngram.enabled = 1u;
            p.shadow_ngram.min_match_replace = ngram_min_rep;
            p.shadow_ngram.min_match_extend = ngram_min_ext;
            p.shadow_ngram.min_match_full_skip = ngram_min_full;
            p.shadow_ngram.last_used_ngram = 0u;
            p.shadow_ngram.bg_cand_valid = 0u;
            p.shadow_ngram.bg_cand_mlen = 0u;
            p.shadow_ngram.bg_pred_len = 0u;
            p.shadow_ngram.hits_replace = 0u;
            p.shadow_ngram.hits_extend = 0u;
            p.shadow_ngram.hits_full_skip = 0u;

            if (can_reuse) {
                const uint32_t delta = ngram_total_hist - rt->ngram_synced_len;
                p.shadow_ngram.total_tokens = rt->ngram_total_tokens;
                p.shadow_ngram.pending_count = delta;
                for (uint32_t i = 0u; i < delta; ++i) {
                    p.shadow_ngram.pending_tokens[i] = hist_at(rt->ngram_synced_len + i);
                }
                p.shadow_ngram.copy_mode = rt->ngram_copy_mode;
                p.shadow_ngram.copy_streak = rt->ngram_copy_streak;
                p.shadow_ngram.fail_streak = rt->ngram_fail_streak;
            } else {
                need_ngram_upload = true;
                rt->ngram_resident = false;
                rt->host_ngram_ring.assign(kCap, 0);
                rt->host_ngram_buckets3.assign(kBktElems, 0u);
                rt->host_ngram_buckets4.assign(kBktElems, 0u);
                uint32_t total = 0u;
                if (ngram_total_hist > 0u) {
                    const uint32_t start = ngram_total_hist > kCap ? (ngram_total_hist - kCap) : 0u;
                    for (uint32_t idx = start; idx < ngram_total_hist; ++idx) {
                        const uint32_t pos = total;
                        const int32_t tok = hist_at(idx);
                        rt->host_ngram_ring[pos & kMask] = tok;
                        const uint32_t enc = pos + 1u;
                        if (pos >= 2u) {
                            const uint32_t b3 = host_ngram_bucket3(
                                rt->host_ngram_ring[(pos - 2u) & kMask],
                                rt->host_ngram_ring[(pos - 1u) & kMask], tok);
                            host_ngram_push_way(
                                &rt->host_ngram_buckets3[static_cast<std::size_t>(b3) * mcu::kMcuShadowNgramWays],
                                enc);
                        }
                        if (pos >= 3u) {
                            const uint32_t b4 = host_ngram_bucket4(
                                rt->host_ngram_ring[(pos - 3u) & kMask],
                                rt->host_ngram_ring[(pos - 2u) & kMask],
                                rt->host_ngram_ring[(pos - 1u) & kMask], tok);
                            host_ngram_push_way(
                                &rt->host_ngram_buckets4[static_cast<std::size_t>(b4) * mcu::kMcuShadowNgramWays],
                                enc);
                        }
                        ++total;
                    }
                }
                p.shadow_ngram.total_tokens = total;
                p.shadow_ngram.pending_count = 0u;
                p.shadow_ngram.copy_mode = 0u;
                p.shadow_ngram.copy_streak = 0u;
                p.shadow_ngram.fail_streak = 0u;
            }
        } else {
            rt->ngram_resident = false;
        }

        static const bool top2_probe_enabled = [] {
            const char* env = std::getenv("SHELF_MCU_TOP2_PROBE");
            return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
        }();
        static const bool top2_tree_enabled = [] {
            const char* env = std::getenv("SHELF_MCU_MTP_TOP2_TREE");
            return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
        }();
        static const float top2_margin_th = [] {
            const char* env = std::getenv("SHELF_MCU_TOP2_TH");
            return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 1.0f;
        }();
        static const float top2_margin_th_d1 = [] {
            const char* env = std::getenv("SHELF_MCU_TOP2_TH1");
            return (env != nullptr && env[0] != '\0') ? std::strtof(env, nullptr) : 2.0f;
        }();
        const bool kv_copy_ok =
            base_verify_args.qsa_compress_ratio == 16u &&
            ((base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 &&
              base_verify_args.k_rotg4_pool_mut != nullptr &&
              base_verify_args.v_rotg4_pool_mut != nullptr &&
              base_verify_args.rotg4_page_tokens > 0u) ||
             (base_verify_args.kv_dtype == krn::KVCacheDType::BF16 &&
              base_verify_args.kv_bf16.k_pool != nullptr &&
              base_verify_args.kv_bf16.v_pool != nullptr &&
              base_verify_args.kv_bf16.page_tokens > 0u) ||
             (base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 &&
              base_verify_args.k_rotg4_pool_mut != nullptr &&
              base_verify_args.v_rotg4_pool_mut != nullptr &&
              base_verify_args.k_rotg4_host_pool == nullptr &&
              base_verify_args.rotg4_page_tokens > 0u));
        if ((top2_probe_enabled || top2_tree_enabled) && !tree_m13_enabled) {
            p.top2_tree.enabled = 1u;
            p.top2_tree.tree_enabled = top2_tree_enabled ? 1u : 0u;
            p.top2_tree.margin_thresh = top2_margin_th;
            p.top2_tree.margin_thresh_d1 = top2_margin_th_d1;
            p.top2_tree.sink_tokens =
                (base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4)
                    ? base_verify_args.rotg4_format.sink_tokens
                    : 0u;
            p.top2_tree.kv_copy_eligible = kv_copy_ok ? 1u : 0u;
            p.top2_tree.d0_top2_tok = -1;
            p.top2_tree.d1_top2_tok = -1;
            p.top2_tree.tree_active = 0u;
        }

        const HeadScreenScratchOffsets so1 =
            head_screen_scratch_offsets_simple(1u, vocab, hidden, draft_hs_hot);
        const HeadScreenScratchOffsets so3 =
            head_screen_scratch_offsets_simple(3u, vocab, hidden, draft_hs_hot);
        auto* sb_mut = static_cast<uint8_t*>(rt->hs_scratch);
        auto* hs1_ub = reinterpret_cast<int32_t*>(sb_mut + so1.unique_blocks);
        auto* hs1_rm = reinterpret_cast<uint64_t*>(sb_mut + so1.row_masks);
        auto* hs1_uc = reinterpret_cast<uint32_t*>(sb_mut + so1.unique_count);
        const auto* hs3_ub = reinterpret_cast<const int32_t*>(sb_mut + so3.unique_blocks);
        const auto* hs3_rm = reinterpret_cast<const uint64_t*>(sb_mut + so3.row_masks);
        const auto* hs3_uc = reinterpret_cast<const uint32_t*>(sb_mut + so3.unique_count);
        const uint32_t* verify_uc_ptrs[16]{};
        for (uint32_t r = 1u; r <= 16u; ++r) {
            const HeadScreenScratchOffsets so = head_screen_scratch_offsets_simple(r, vocab, hidden, hot);
            const auto* base_sb = static_cast<const uint8_t*>(rt->hs_scratch);
            verify_uc_ptrs[r - 1u] = reinterpret_cast<const uint32_t*>(base_sb + so.unique_count);
        }
        const bool run_ple_auto = tail->has_ple_gather && base_verify_args.ple_external != nullptr;
        const uint32_t verify_var_small_id =
            base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 0u
            : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 13u : 1u);
        const uint32_t verify_var_m5_id =
            base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 22u
            : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 24u : 23u);
        const uint32_t verify_var_m16_id =
            base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 19u
            : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 21u : 20u);
        const uint32_t verify_var_tree_m13_id =
            base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 25u
            : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 27u : 26u);
        if (tree_m13_enabled) {
            p.tree_m13.enabled = 1u;
            p.tree_m13.active = tree_m13_start_active ? 1u : 0u;
            p.tree_m13.kv_copy_eligible = 1u;
            p.tree_m13.sink_tokens = tree_m13_sink;
            p.tree_m13.verify_var_tree_m13 = verify_var_tree_m13_id;
            p.tree_m13.draft_var_single = 10u;
            p.tree_m13.draft_var_tree_d2 = 28u;
            p.tree_m13.draft1_pc = 11u;
            p.tree_m13.draft1_hs_rot_pc = 13u;
            p.tree_m13.draft1_hs_fwd_pc = 14u;
            p.tree_m13.draft1_hs_pick_pc = 15u;
            p.tree_m13.draft1_hs_dedup_pc = 21u;
            p.tree_m13.draft1_hs_refine_pc = 16u;
            p.tree_m13.draft1_hs_fwd_var_r1 = 11u;
            p.tree_m13.draft1_hs_fwd_var_r4 = 3u;
            p.tree_m13.draft1_hs_hot = draft_hs_hot;
            p.tree_m13.draft1_hs_max_unique = draft1_hs_max_unique;
            p.tree_m13.draft_fuse_rot = fuse_draft_rotate_prep ? 1u : 0u;
            p.tree_m13.default_draft_gumbel_coupling = use_draft_gumbel_coupling ? 1u : 0u;
            p.tree_m13.draft_vocab = vocab;
            p.tree_m13.draft0_hs_full_screen_ptr = &rt->dev_payload->draft0_head_args.full_logits_use_screen;
            p.tree_m13.draft0_hs_full_logits_ptr = &rt->dev_payload->draft0_head_args.full_logits;
            p.tree_m13.draft1_hs_rows_ptr = &rt->dev_payload->draft1_head_args.rows;
            p.tree_m13.draft1_hs_max_unique_ptr = &rt->dev_payload->draft1_head_args.max_unique;
            p.tree_m13.draft1_hs_full_screen_ptr = &rt->dev_payload->draft1_head_args.full_logits_use_screen;
            p.tree_m13.draft1_hs_full_logits_ptr = &rt->dev_payload->draft1_head_args.full_logits;
            p.tree_m13.draft_cand_logits = draft_cand_logits;
            p.tree_m13.hs3_unique_blocks = hs3_ub;
            p.tree_m13.hs3_row_masks = hs3_rm;
            p.tree_m13.hs3_unique_count = hs3_uc;
            p.tree_m13.draft1_hidden_in = rt->dev_draft1_hidden_in;
        }

        auto fill_step_common = [&](mcu::McuMtpDraftStepArgs& sa) {
            sa.refine_max_val = rt->refine_max_val;
            sa.refine_max_id = rt->refine_max_id;
            sa.unique_count = hs1_uc;
            sa.verify_tokens_dev = rt->dev_payload->verify_tokens_dev;
            sa.verify_positions_dev = rt->dev_payload->verify_positions_dev;
            sa.verify_rope_positions_dev = rt->dev_payload->verify_rope_positions_dev;
            sa.verify_tree_branch_leaf_ptr = &rt->dev_payload->verify_args_wrap.base.tree_branch_leaf;
            sa.ple_gather_args = run_ple_auto ? &rt->dev_payload->ple_gather_args : nullptr;
            sa.verify_rows_ptr = &rt->dev_payload->verify_args_wrap.base.rows;
            sa.head_rows_ptr = &rt->dev_payload->head_args.rows;
            sa.accept_args = &rt->dev_payload->accept_args;
            for (uint32_t r = 0u; r < 16u; ++r) {
                sa.verify_uc_ptrs[r] = verify_uc_ptrs[r];
            }
            sa.max_unique = draft_hs_hot;
            sa.verify_pc = 29u;
            sa.verify_var_small = verify_var_small_id;
            sa.verify_var_m5 = verify_var_m5_id;
            sa.verify_var_m16 = verify_var_m16_id;
            sa.ngram_max_drafts = ngram_max_drafts;
            sa.verify_rot_pc = 31u;
            sa.verify_fwd_pc = 32u;
            sa.verify_pick_pc = 33u;
            sa.verify_refine_pc = 35u;
            sa.verify_hot = hot;
            sa.verify_max_unique = max_unique;
            sa.max_drafts = tail->drafts;
            sa.elastic_max_drafts = elastic_max_drafts;
            sa.elastic_margin_thresh = elastic_margin_th;
            sa.prev_full_accept_ptr = &rt->dev_payload->prev_full_accept;
            sa.dyn_k_enabled = dyn_k_enabled ? 1u : 0u;
            sa.draft_hot_fallback = draft_hs_hot;
            sa.hot_vocab = use_hot_vocab ? &rt->dev_payload->hot_vocab : nullptr;
            sa.hs_unique_blocks = hs1_ub;
            sa.hs_row_masks = hs1_rm;
            sa.hs_unique_count = hs1_uc;
            sa.loop_step_ptr = &rt->dev_payload->draft_loop_step;
            sa.ping_wide_out = rt->dev_draft0_wide_out;
            sa.pong_wide_out = rt->dev_draft1_wide_out;
            sa.draft_cand_logits = (use_draft_gumbel_coupling || tree_m13_enabled) ? draft_cand_logits : nullptr;
            sa.draft_gumbel_coupling = use_draft_gumbel_coupling ? 1u : 0u;
            sa.tree_m13 = tree_m13_enabled ? &rt->dev_payload->tree_m13 : nullptr;
        };

        p.draft0_args_view.hidden_in = &rt->dev_payload->draft0_args.hidden_in;
        p.draft0_args_view.wide_hidden_out = &rt->dev_payload->draft0_args.wide_hidden_out;
        p.draft0_args_view.rows = &rt->dev_payload->draft0_args.rows;
        p.draft1_args_view.hidden_in = &rt->dev_payload->draft1_args.hidden_in;
        p.draft1_args_view.wide_hidden_out = &rt->dev_payload->draft1_args.wide_hidden_out;
        p.draft1_args_view.rows = &rt->dev_payload->draft1_args.rows;

        fill_step_common(p.draft0_step_args);
        p.draft0_step_args.cur_draft_args = &rt->dev_payload->draft0_args_view;
        p.draft0_step_args.next_draft_args = &rt->dev_payload->draft1_args_view;
        p.draft0_step_args.next_draft_tokens_dev = rt->dev_payload->draft1_tokens_dev;
        p.draft0_step_args.next_draft_positions_dev = rt->dev_payload->draft1_positions_dev;
        p.draft0_step_args.branch_flag_ptr = &rt->dev_payload->branch_d0_flag;
        p.draft0_step_args.hot_miss_flag_ptr = &rt->dev_payload->branch_d0_hot_miss_flag;
        p.draft0_step_args.hs_fwd_pc = 4u;
        p.draft0_step_args.hs_pick_pc = 5u;
        p.draft0_step_args.hs_refine_pc = 6u;
        p.draft0_step_args.shadow_ngram =
            p.shadow_ngram.enabled != 0u ? &rt->dev_payload->shadow_ngram : nullptr;
        p.draft0_step_args.top2_tree =
            p.top2_tree.enabled != 0u ? &rt->dev_payload->top2_tree : nullptr;
        p.draft0_step_args.step_idx = 0u;
        p.draft0_step_args.margin_thresh = dyn_k_th1;

        fill_step_common(p.draft1_step_args);
        p.draft1_step_args.cur_draft_args = &rt->dev_payload->draft1_args_view;
        p.draft1_step_args.next_draft_args = &rt->dev_payload->draft1_args_view;
        p.draft1_step_args.next_draft_tokens_dev = rt->dev_payload->draft1_tokens_dev;
        p.draft1_step_args.next_draft_positions_dev = rt->dev_payload->draft1_positions_dev;
        p.draft1_step_args.branch_flag_ptr = &rt->dev_payload->branch_dl_continue_flag;
        p.draft1_step_args.hot_miss_flag_ptr = &rt->dev_payload->branch_dl_hot_miss_flag;
        p.draft1_step_args.hs_fwd_pc = 14u;
        p.draft1_step_args.hs_pick_pc = 15u;
        p.draft1_step_args.hs_refine_pc = 16u;
        p.draft1_step_args.shadow_ngram =
            p.shadow_ngram.enabled != 0u ? &rt->dev_payload->shadow_ngram : nullptr;
        p.draft1_step_args.top2_tree =
            p.top2_tree.enabled != 0u ? &rt->dev_payload->top2_tree : nullptr;
        p.draft1_step_args.step_idx = 1u;
        p.draft1_step_args.margin_thresh = dyn_k_th3;

        fill_step_common(p.bg0_step_args);
        p.bg0_step_args.rollback_args = &rt->dev_payload->rollback_args;
        p.bg0_step_args.rollback_pending_ptr = &rt->dev_payload->rollback_pending_flag;
        p.bg0_step_args.branch_flag_ptr = &rt->dev_payload->branch_bg0_flag;
        p.bg0_step_args.hs_fwd_pc = 4u;
        p.bg0_step_args.hs_pick_pc = 5u;
        p.bg0_step_args.hs_refine_pc = 6u;
        p.bg0_step_args.shadow_ngram =
            p.shadow_ngram.enabled != 0u ? &rt->dev_payload->shadow_ngram : nullptr;
        p.bg0_step_args.top2_tree =
            p.top2_tree.enabled != 0u ? &rt->dev_payload->top2_tree : nullptr;
        p.bg0_step_args.step_idx = 2u;

        fill_step_common(p.bg1_step_args);
        p.bg1_step_args.hs_fwd_pc = 14u;
        p.bg1_step_args.hs_pick_pc = 15u;
        p.bg1_step_args.hs_refine_pc = 16u;
        p.bg1_step_args.step_idx = 3u;

        if (tail->has_ple_gather && base_verify_args.ple_external != nullptr) {
            const auto& pd = tail->ple_gather;
            p.ple_gather_args.ngram_heads =
                static_cast<const krn::PleGatherNgramHead*>(pd.ngram_heads);
            p.ple_gather_args.verify_tokens = rt->dev_payload->verify_tokens_dev;
            p.ple_gather_args.output = const_cast<::shelf::bf16_t*>(base_verify_args.ple_external);
            p.ple_gather_args.num_tokens = peak_verify_rows;
            p.ple_gather_args.head_count = pd.head_count;
            p.ple_gather_args.row_width = pd.row_width;
            p.ple_gather_args.output_row_stride = pd.head_count * pd.row_width;
            p.ple_gather_args.ngram_size = pd.ngram_size;
            p.ple_gather_args.heads_per_ngram = pd.heads_per_ngram;
            p.ple_gather_args.eos_token_id = pd.eos_token_id;
            p.ple_gather_args.prefix_tail_len = pd.prefix_tail_len;
            for (uint32_t i = 0u; i < 8u; ++i) {
                p.ple_gather_args.prefix_tail[i] = pd.prefix_tail[i];
                p.ple_gather_args.layer_multipliers[i] = pd.layer_multipliers[i];
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                p.ple_gather_args.head_vocab_sizes[i] = pd.head_vocab_sizes[i];
            }
        }
    }

    p.head_args.hidden = base_verify_args.final_hidden_out;
    p.head_args.suh = static_cast<const uint16_t*>(lm_w->payload.exl3.suh);
    p.head_args.screen_codes = ctx.head_screen_codes;
    p.head_args.screen_scales = ctx.head_screen_scales;
    p.head_args.trellis = static_cast<const uint16_t*>(lm_w->payload.exl3.codes);
    p.head_args.svh = static_cast<const uint16_t*>(lm_w->payload.exl3.svh);
    p.head_args.x_codes = rt->hs_x_codes;
    p.head_args.x_scales = rt->hs_x_scales;
    p.head_args.scratch = rt->hs_scratch;
    p.head_args.refine_max_val = rt->refine_max_val;
    p.head_args.refine_max_id = rt->refine_max_id;
    p.head_args.rows = rows;
    p.head_args.vocab = vocab;
    p.head_args.hidden_size = hidden;
    p.head_args.input_stride = hidden;
    p.head_args.code_stride = hidden;
    p.head_args.scale_stride = hidden >> 7u;
    static const uint32_t verify_prune_cfg = [] {
        uint32_t min_hot = 4u;
        if (const char* env = std::getenv("SHELF_MCU_HS_MIN_HOT"); env != nullptr && env[0] != '\0') {
            const unsigned long v = std::strtoul(env, nullptr, 10);
            if (v >= 1u && v <= 64u) min_hot = static_cast<uint32_t>(v);
        }
        float gap = 6.0f;
        if (const char* env = std::getenv("SHELF_MCU_HS_PRUNE_GAP"); env != nullptr && env[0] != '\0') {
            gap = std::strtof(env, nullptr);
        }
        return mcu::pack_head_screen_prune_cfg(min_hot, gap);
    }();
    p.head_args.hot = hot;
    p.head_args.max_unique = max_unique;
    p.head_args.prune_cfg = verify_prune_cfg;

    const auto& gdn = base_verify_args.gdn_state;
    const auto& qsa = base_verify_args.qsa_state;
    p.rollback_args.gdn_conv_base = gdn.conv_base;
    p.rollback_args.gdn_hist_conv_base = base_verify_args.gdn_conv_history_store;
    p.rollback_args.gdn_conv_slot_stride = gdn.conv_slot_stride;
    p.rollback_args.gdn_hist_row_stride = base_verify_args.gdn_conv_history_row_stride;
    p.rollback_args.qsa_partial_base = reinterpret_cast<uint16_t*>(qsa.partial_base);
    p.rollback_args.qsa_hist_partial = reinterpret_cast<const uint16_t*>(base_verify_args.qsa_partial_history);
    p.rollback_args.qsa_pool_count_base = qsa.pool_count_base;
    p.rollback_args.qsa_partial_count_base = qsa.partial_count_base;
    p.rollback_args.qsa_hist_counts = base_verify_args.qsa_count_history;
    p.rollback_args.qsa_partial_slot_stride = qsa.partial_slot_stride;
    p.rollback_args.qsa_partial_layer_stride = qsa.partial_layer_stride;
    p.rollback_args.qsa_hist_partial_state_stride = base_verify_args.qsa_history_partial_state_stride;
    p.rollback_args.qsa_count_slot_stride = qsa.count_slot_stride;
    p.rollback_args.qsa_count_layer_stride = qsa.count_layer_stride;
    p.rollback_args.qsa_hist_count_state_stride = base_verify_args.qsa_history_count_state_stride;
    p.rollback_args.qsa_num_states = qsa.num_qsa_states;
    p.rollback_args.qsa_partial_elems = qsa.compress_ratio * qsa.head_dim;
    p.rollback_args.qsa_pooled_base = qsa.pooled_base;
    p.rollback_args.qsa_pooled_scales_base = qsa.pooled_scales_base;
    p.rollback_args.qsa_coarse_base = qsa.coarse_base;
    for (uint32_t i = 0u; i < qsa_norm_found && i < 16u; ++i) {
        p.rollback_args.qsa_idx_k_norm[i] = qsa_idx_k_norm_ptrs[i];
    }
    p.rollback_args.rope_inv_freq = base_verify_args.rope_inv_freq;
    p.rollback_args.qsa_pooled_slot_stride = qsa.pooled_slot_stride;
    p.rollback_args.qsa_pooled_layer_stride = qsa.pooled_layer_stride;
    p.rollback_args.qsa_coarse_slot_stride = qsa.coarse_slot_stride;
    p.rollback_args.qsa_coarse_layer_stride = qsa.coarse_layer_stride;
    p.rollback_args.qsa_compress_ratio = base_verify_args.qsa_compress_ratio;
    p.rollback_args.qsa_max_blocks = qsa.max_blocks;
    p.rollback_args.qsa_max_coarse_blocks = qsa.max_coarse_blocks;
    p.rollback_args.qsa_index_dtype = static_cast<uint32_t>(qsa.index_dtype);
    p.rollback_args.rope_has_inv_freq = base_verify_args.rope_has_inv_freq;
    p.rollback_args.rope_theta = base_verify_args.rope_theta;
    p.rollback_args.ple_base = reinterpret_cast<uint16_t*>(base_verify_args.ple_conv_state_base);
    p.rollback_args.ple_hist_store = reinterpret_cast<const uint16_t*>(base_verify_args.ple_conv_history_store);
    p.rollback_args.ple_slot_stride = base_verify_args.ple_conv_slot_stride;
    p.rollback_args.ple_layer_stride = base_verify_args.ple_conv_layer_stride;
    p.rollback_args.ple_hist_state_stride = base_verify_args.ple_conv_history_state_stride;
    p.rollback_args.ple_num_states =
        (base_verify_args.ple_conv_state_base != nullptr &&
         base_verify_args.ple_conv_layer_stride > 0u &&
         base_verify_args.ple_conv_slot_stride >= base_verify_args.ple_conv_layer_stride)
            ? static_cast<uint32_t>(base_verify_args.ple_conv_slot_stride /
                                    base_verify_args.ple_conv_layer_stride)
            : 0u;
    p.rollback_args.ple_history_elems =
        static_cast<uint32_t>(base_verify_args.ple_conv_history_stride * krn::kQwen4_35bPleConvHist);
    p.rollback_args.slot = tail->slot;
    p.rollback_args.kv_copy_pending = 0u;
    p.rollback_args.kv_copy_num_layers = qsa.num_qsa_states;
    p.rollback_args.kv_block_table = base_verify_args.table.block_tables;
    p.rollback_args.kv_block_table_stride = base_verify_args.table.block_table_stride;
    if (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3) {
        p.rollback_args.kv_copy_dtype = 1u;
        p.rollback_args.kv_copy_kv_heads = base_verify_args.rotg4_kv_heads;
        p.rollback_args.kv_copy_page_tokens = base_verify_args.rotg4_page_tokens;
        p.rollback_args.kv_copy_num_pages = base_verify_args.rotg4_num_pages;
        p.rollback_args.kv_k_pool = base_verify_args.k_rotg4_pool_mut;
        p.rollback_args.kv_v_pool = base_verify_args.v_rotg4_pool_mut;
        p.rollback_args.kv_k_scales = reinterpret_cast<float*>(base_verify_args.k_rotg4_host_pool_mut);
        p.rollback_args.kv_v_scales = reinterpret_cast<float*>(base_verify_args.v_rotg4_host_pool_mut);
    } else if (base_verify_args.kv_dtype == krn::KVCacheDType::BF16) {
        p.rollback_args.kv_copy_dtype = 0u;
        p.rollback_args.kv_copy_kv_heads = base_verify_args.qsa_kv_heads;
        p.rollback_args.kv_copy_page_tokens = base_verify_args.kv_bf16.page_tokens;
        p.rollback_args.kv_copy_num_pages = base_verify_args.kv_bf16.num_pages;
        p.rollback_args.kv_k_pool = reinterpret_cast<uint8_t*>(base_verify_args.kv_bf16.k_pool);
        p.rollback_args.kv_v_pool = reinterpret_cast<uint8_t*>(base_verify_args.kv_bf16.v_pool);
        p.rollback_args.kv_bf16_elems_per_layer = base_verify_args.kv_bf16.elems_per_layer;
        p.rollback_args.kv_bf16_elems_per_page = base_verify_args.kv_bf16.elems_per_page;
        p.rollback_args.kv_bf16_elems_per_token = base_verify_args.kv_bf16.elems_per_token;
    } else if (base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4) {
        p.rollback_args.kv_copy_dtype = 2u;
        p.rollback_args.kv_copy_kv_heads = base_verify_args.rotg4_kv_heads;
        p.rollback_args.kv_copy_page_tokens = base_verify_args.rotg4_page_tokens;
        p.rollback_args.kv_copy_num_pages = base_verify_args.rotg4_vram_num_pages != 0u
            ? base_verify_args.rotg4_vram_num_pages : base_verify_args.rotg4_num_pages;
        p.rollback_args.kv_copy_k_bytes = krn::rotg4_slot_bytes(base_verify_args.rotg4_format.k_bits);
        p.rollback_args.kv_copy_v_bytes = krn::rotg4_slot_bytes(base_verify_args.rotg4_format.v_bits);
        p.rollback_args.kv_k_pool = base_verify_args.k_rotg4_pool_mut;
        p.rollback_args.kv_v_pool = base_verify_args.v_rotg4_pool_mut;
    }

    p.commit_req.request_handle = tail->request_handle;
    p.commit_req.row_begin = 0u;
    p.commit_req.row_count = 0u;

    const bool has_gdn = (gdn.recurrent_base != nullptr && gdn.num_gdn_states > 0u &&
                          base_verify_args.gdn_compact_delta != nullptr);
    const bool use_gdn_pp = auto_loop && has_gdn &&
                            gdn.num_gdn_states <= 32u &&
                            gdn.num_v_heads == 32u && gdn.head_v == 128u &&
                            base_verify_args.gdn_defer_state_store != 0u;
    if (auto_loop && has_gdn && !use_gdn_pp) return false;
    const uint32_t gdn_commit_grid_x = gdn.num_v_heads * (gdn.head_v / 32u);
    if (has_gdn) {
        p.commit_args.recurrent_state = gdn.recurrent_base;
        p.commit_args.requests = &rt->dev_payload->commit_req;
        p.commit_args.num_requests = 1u;
        p.commit_args.actual_rows = peak_verify_rows;
        p.commit_args.max_sequences = gdn.max_sequences;
        p.commit_args.num_gdn_states = gdn.num_gdn_states;
        p.commit_args.key_heads = tail->gdn_key_heads;
        p.commit_args.num_v_heads = gdn.num_v_heads;
        p.commit_args.head_k = gdn.head_k;
        p.commit_args.head_v = gdn.head_v;
        p.commit_args.recurrent_slot_stride = gdn.recurrent_slot_stride;
        p.commit_args.recurrent_layer_stride = gdn.recurrent_layer_stride;
        if (use_gdn_pp) {
            constexpr uint64_t kPpVdim = 32ull * 128ull;
            p.verify_args_wrap.base.gdn_compact_delta = rt->gdn_pp_delta;
            p.verify_args_wrap.base.gdn_compact_k = rt->gdn_pp_k;
            p.verify_args_wrap.base.gdn_compact_a = rt->gdn_pp_a;
            p.verify_args_wrap.base.gdn_compact_delta_layer_stride = 32ull * kPpVdim;
            p.verify_args_wrap.base.gdn_compact_k_layer_stride = 32ull * kPpVdim;
            p.verify_args_wrap.base.gdn_compact_a_layer_stride = 32ull * 32ull;
            p.verify_args_wrap.base.gdn_defer_state_store = 1u;
            p.commit_args.compact_delta = rt->gdn_pp_delta;
            p.commit_args.compact_k = rt->gdn_pp_k;
            p.commit_args.compact_a = rt->gdn_pp_a;
            p.commit_args.compact_delta_layer_stride = 32ull * kPpVdim;
            p.commit_args.compact_k_layer_stride = 32ull * kPpVdim;
            p.commit_args.compact_a_layer_stride = 32ull * 32ull;
        } else {
            p.commit_args.compact_delta = base_verify_args.gdn_compact_delta;
            p.commit_args.compact_k = base_verify_args.gdn_compact_k;
            p.commit_args.compact_a = base_verify_args.gdn_compact_a;
            p.commit_args.compact_delta_layer_stride = base_verify_args.gdn_compact_delta_layer_stride;
            p.commit_args.compact_k_layer_stride = base_verify_args.gdn_compact_k_layer_stride;
            p.commit_args.compact_a_layer_stride = base_verify_args.gdn_compact_a_layer_stride;
        }
        p.commit_args.compact_rows = rows;
        p.commit_args.compact_exact_replay = 1u;
        p.commit_args.compact_row_capacity = p.commit_args.commit_row_limit();
    }

    p.copy_hidden_args.src = reinterpret_cast<const uint8_t*>(base_verify_args.wide_hidden_out);
    p.copy_hidden_args.dst = static_cast<uint8_t*>(tail->hidden_cache_dst);
    p.copy_hidden_args.row_bytes = tail->hidden_cache_row_bytes;
    p.copy_hidden_args.rows = rows;

    const HeadScreenScratchOffsets cur_so = head_screen_scratch_offsets_simple(rows, vocab, hidden, hot);
    const std::size_t uc_off = cur_so.unique_count;
    p.accept_args.verify_tokens = auto_loop
        ? rt->dev_payload->verify_tokens_dev
        : const_cast<int32_t*>(base_verify_args.token_ids);
    p.accept_args.refine_max_val = rt->refine_max_val;
    p.accept_args.refine_max_id = rt->refine_max_id;
    p.accept_args.unique_count =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(rt->hs_scratch) + uc_off);
    p.accept_args.output = rt->dev_accept_out;
    p.accept_args.rollback_args = &rt->dev_payload->rollback_args;
    p.accept_args.commit_args = &rt->dev_payload->commit_args;
    p.accept_args.copy_hidden_args = &rt->dev_payload->copy_hidden_args;
    p.accept_args.ple_gather_args = (auto_loop && tail->has_ple_gather && base_verify_args.ple_external != nullptr)
        ? &rt->dev_payload->ple_gather_args : nullptr;
    p.accept_args.draft0_args = auto_loop ? &rt->dev_payload->draft0_args_view : nullptr;
    p.accept_args.draft0_tokens_dev = auto_loop ? rt->dev_payload->draft0_tokens_dev : nullptr;
    p.accept_args.draft0_positions_dev = auto_loop ? rt->dev_payload->draft0_positions_dev : nullptr;
    p.accept_args.verify_positions_dev = auto_loop ? rt->dev_payload->verify_positions_dev : nullptr;
    p.accept_args.verify_rope_positions_dev = auto_loop ? rt->dev_payload->verify_rope_positions_dev : nullptr;
    p.accept_args.emitted_ring = auto_loop ? rt->dev_emitted_ring : nullptr;
    p.accept_args.loop_continue_flag = auto_loop ? &rt->dev_payload->loop_continue_flag : nullptr;
    p.accept_args.verify_wide_hidden = base_verify_args.wide_hidden_out;
    p.accept_args.shadow_ngram =
        (auto_loop && p.shadow_ngram.enabled != 0u) ? &rt->dev_payload->shadow_ngram : nullptr;
    p.accept_args.top2_tree =
        (auto_loop && p.top2_tree.enabled != 0u) ? &rt->dev_payload->top2_tree : nullptr;
    p.accept_args.emitted_ring_capacity = std::min(kMtpEmittedRingCap, tail->host_emitted_capacity);
    p.accept_args.cur_target_pos = tail->cur_target_pos;
    p.accept_args.max_target_pos = tail->max_target_pos;
    p.accept_args.max_draft_pos = tail->max_draft_pos;
    uint32_t max_rounds = auto_loop ? tail->max_loop_rounds : 1u;
    if (auto_loop && rt->serve_max_loop_rounds != 0u && rt->serve_max_loop_rounds < max_rounds) {
        max_rounds = rt->serve_max_loop_rounds;
    }
    p.accept_args.max_rounds = max_rounds;
    p.accept_args.drafts = tail->drafts;
    p.accept_args.max_drafts = elastic_max_drafts;
    p.accept_args.max_verify_rows = peak_verify_rows;
    p.accept_args.max_unique = max_unique;
    p.accept_args.remaining_tokens = tail->remaining_tokens;
    p.accept_args.stop_token_count = tail->stop_token_count;
    for (uint32_t k = 0u; k < tail->stop_token_count && k < 8u; ++k) {
        p.accept_args.stop_tokens[k] = tail->stop_tokens[k];
    }
    p.accept_args.stop_after_token = tail->stop_after_token;
    p.accept_args.rollback_node_pc = auto_loop ? 0xFFFFFFFFu : 59u;
    p.accept_args.commit_node_pc = 0xFFFFFFFFu;
    p.accept_args.exit_rollback_node_pc = auto_loop ? 44u : 0xFFFFFFFFu;
    p.accept_args.loop_mode = auto_loop ? 1u : 0u;
    p.accept_args.rollback_pending_ptr = auto_loop ? &rt->dev_payload->rollback_pending_flag : nullptr;
    p.accept_args.hot_vocab =
        (auto_loop && use_hot_vocab) ? &rt->dev_payload->hot_vocab : nullptr;
    p.accept_args.draft_loop_step_ptr = auto_loop ? &rt->dev_payload->draft_loop_step : nullptr;
    p.accept_args.prev_full_accept_ptr = auto_loop ? &rt->dev_payload->prev_full_accept : nullptr;
    p.accept_args.base_drafts = tail->drafts;
    p.accept_args.tree_m13 = (auto_loop && tree_m13_enabled) ? &rt->dev_payload->tree_m13 : nullptr;
    if (use_gdn_pp) {
        p.accept_args.verify_gdn_defer_ptr = &rt->dev_payload->verify_args_wrap.base.gdn_defer_state_store;
        p.accept_args.gdn_pp_delta_base = rt->gdn_pp_delta;
        p.accept_args.gdn_pp_k_base = rt->gdn_pp_k;
        p.accept_args.gdn_pp_a_base = rt->gdn_pp_a;
        p.accept_args.gdn_pp_bank = 0u;
        p.accept_args.gdn_pp_vdim = 32u * 128u;
        p.accept_args.gdn_pp_vheads = 32u;
        p.accept_args.gdn_pp_enabled = 1u;
    }

    bool need_ring = false;
    bool need_bitset = false;
    if (use_in_wgp_sampling) {
        mcu::sampling::InWgpSamplingState host_check{};
        host_check.layout.history_ring_len = mcu::sampling::kInWgpDefaultHistoryRingLen;
        host_check.layout.penalty_table_entries = mcu::sampling::kInWgpDefaultPenaltyTableEntries;
        host_check.layout.dfa_table_bytes =
            host_dfa.enabled != 0u ? host_dfa.actual_table_bytes : 0u;
        host_check.layout.scratch_bytes = mcu::sampling::kInWgpDefaultScratchBytes;
        host_check.layout.lds_budget_bytes = mcu::sampling::kInWgpSamplingLdsBudgetBytes;
        host_check.presence.presence_penalty = tail->presence_penalty;
        host_check.presence.frequency_penalty = tail->frequency_penalty;
        host_check.presence.repetition_penalty = tail->repetition_penalty;
        host_check.presence.penalty_last_n = tail->penalty_last_n;
        host_check.stochastic = active_stoch;
        host_check.dry = active_dry;
        if (host_check.dry.penalty_last_n == 0u) {
            host_check.dry.penalty_last_n = host_check.layout.history_ring_len;
        }
        host_check.dfa = host_dfa;
        host_check.unsupported_constraints = tail->unsupported_constraints ? 1u : 0u;
        host_check.host_fallback_enabled = 1u;
        host_check.in_wgp_execution_allowed = tail->unsupported_constraints ? 0u : 1u;
        const uint32_t ring_len = mcu::sampling::kInWgpDefaultHistoryRingLen;
        const uint32_t bitset_words = (vocab + 31u) >> 5u;
        need_ring = active_dry.enabled != 0u || tail->frequency_penalty != 0.0f ||
                    tail->penalty_last_n != 0u;
        need_bitset = tail->presence_penalty != 0.0f || tail->frequency_penalty != 0.0f ||
                      tail->repetition_penalty != 1.0f;
        host_check.vocab_size = vocab;
        host_check.history_ring = need_ring ? rt->sampling_history_ring : nullptr;
        host_check.history_ring_len = need_ring ? ring_len : 0u;
        host_check.presence_bitset = need_bitset ? rt->sampling_presence_bitset : nullptr;
        host_check.presence_bitset_words = need_bitset ? bitset_words : 0u;
        host_check.dfa_current_state = active_dfa_state;

        const mcu::sampling::InWgpSamplingError plan_err =
            mcu::sampling::validate_in_wgp_sampling_plan(host_check);
        const bool work_budget_ok =
            mcu::sampling::in_wgp_sampling_work_within_budget(host_check);
        if (const char* dump_path = std::getenv("SHELF_MCU_SAMPLING_DUMP_PLAN");
            plan_err == mcu::sampling::InWgpSamplingError::Ok && dump_path != nullptr && dump_path[0] != '\0') {
            std::ofstream dp(dump_path);
            if (dp.is_open()) {
                dp << mcu::sampling::format_in_wgp_sampling_plan_json(host_check);
            }
        }
        if (plan_err != mcu::sampling::InWgpSamplingError::Ok ||
            !work_budget_ok ||
            !mcu::sampling::in_wgp_stochastic_config_valid(active_stoch) ||
            !mcu::sampling::dry_config_valid(active_dry, host_check.layout.history_ring_len) ||
            (tail->presence_token_count != 0u && tail->presence_tokens == nullptr) ||
            (tail->frequency_penalty != 0.0f && (tail->penalty_last_n == 0u ||
             tail->penalty_last_n > host_check.layout.history_ring_len) &&
             static_cast<uint64_t>(tail->presence_token_count) + tail->remaining_tokens >
                 host_check.layout.history_ring_len) ||
            (host_dfa.enabled != 0u && (host_dfa.token_to_class == nullptr ||
             host_dfa.vocab_size != vocab)) ||
            host_check.in_wgp_execution_allowed == 0u ||
            (host_dfa.enabled != 0u &&
             (active_dfa_state >= host_dfa.num_states ||
              !mcu::sampling::dfa_state_has_outgoing(host_dfa, active_dfa_state)))) {
            tail->fallback_to_host = true;
            if (host_check.unsupported_constraints != 0u) {
                tail->fallback_reason = static_cast<uint32_t>(
                    mcu::sampling::InWgpSamplingFallbackReason::UnsupportedConstraints);
            } else if (plan_err == mcu::sampling::InWgpSamplingError::DfaTableExceedsMaxBytes) {
                tail->fallback_reason = static_cast<uint32_t>(
                    mcu::sampling::InWgpSamplingFallbackReason::DfaTableOverflow);
            } else if (plan_err == mcu::sampling::InWgpSamplingError::LdsUsageExceedsBudget ||
                       plan_err == mcu::sampling::InWgpSamplingError::InvalidLdsBudget) {
                tail->fallback_reason = static_cast<uint32_t>(
                    mcu::sampling::InWgpSamplingFallbackReason::LdsBudgetExceeded);
            } else if (!work_budget_ok) {
                tail->fallback_reason = static_cast<uint32_t>(
                    mcu::sampling::InWgpSamplingFallbackReason::SamplingBudgetExceeded);
            } else if (plan_err == mcu::sampling::InWgpSamplingError::Ok &&
                       host_dfa.enabled != 0u && active_dfa_state < host_dfa.num_states &&
                       !mcu::sampling::dfa_state_has_outgoing(host_dfa, active_dfa_state)) {
                tail->fallback_reason = static_cast<uint32_t>(
                    mcu::sampling::InWgpSamplingFallbackReason::DfaDeadEnd);
            } else {
                tail->fallback_reason = static_cast<uint32_t>(
                    mcu::sampling::InWgpSamplingFallbackReason::InvalidPenaltyConfig);
            }
            return false;
        }

        if (bitset_words > rt->sampling_presence_bitset_words) {
            tail->fallback_to_host = true;
            tail->fallback_reason = static_cast<uint32_t>(
                mcu::sampling::InWgpSamplingFallbackReason::UnsupportedConstraints);
            return false;
        }
        uint64_t total_steps = 0ull;
        if (need_ring) {
            std::fill_n(rt->host_ring_staging, ring_len, -1);
        }
        if (need_bitset) {
            std::fill_n(rt->host_bitset_staging, bitset_words, 0u);
        }
        if ((need_ring || need_bitset) &&
            tail->presence_tokens != nullptr && tail->presence_token_count > 0u) {
            if (need_ring) {
                for (uint32_t i = 0u; i < tail->presence_token_count; ++i) {
                    const int32_t tid = tail->presence_tokens[i];
                    mcu::sampling::in_wgp_history_ring_push(
                        rt->host_ring_staging, ring_len, total_steps, tid);
                    if (need_bitset) {
                        mcu::sampling::presence_bitset_set(
                            rt->host_bitset_staging, bitset_words, vocab, tid);
                    }
                }
            } else {
                total_steps = static_cast<uint64_t>(tail->presence_token_count);
                for (uint32_t i = 0u; i < tail->presence_token_count; ++i) {
                    mcu::sampling::presence_bitset_set(
                        rt->host_bitset_staging, bitset_words, vocab, tail->presence_tokens[i]);
                }
            }
        }
        if (need_ring &&
            hipMemcpyAsync(rt->sampling_history_ring, rt->host_ring_staging,
                           ring_len * sizeof(int32_t), hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(in-wgp sampling history ring)", "upload failed",
                                     __FILE__, __LINE__);
        }
        if (need_bitset &&
            hipMemcpyAsync(rt->sampling_presence_bitset, rt->host_bitset_staging,
                           bitset_words * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(in-wgp sampling presence bitset)", "upload failed",
                                     __FILE__, __LINE__);
        }

        mcu::sampling::InWgpDfaDesc dev_dfa = host_dfa;
        if (host_dfa.enabled != 0u) {
            const std::size_t tr_elems =
                static_cast<std::size_t>(host_dfa.num_states) * host_dfa.num_token_classes;
            const std::size_t t2c_elems = host_dfa.vocab_size;
            const bool need_upload =
                active_dfa_version == 0u || rt->cached_dfa_tr_ptr != host_dfa.transitions ||
                rt->cached_dfa_version != active_dfa_version ||
                rt->cached_dfa_states != host_dfa.num_states ||
                rt->cached_dfa_classes != host_dfa.num_token_classes ||
                rt->cached_dfa_vocab != host_dfa.vocab_size;
            if (need_upload) {
                rt->cached_dfa_tr_ptr = nullptr;
                if (rt->session.fsm().launched() &&
                    (tr_elems > rt->dfa_transitions_cap || t2c_elems > rt->dfa_token_to_class_cap)) {
                    if (const Status stop_st = rt->release_fsm(); !stop_st.ok()) {
                        return stop_st;
                    }
                }
                if (tr_elems > rt->dfa_transitions_cap) {
                    if (rt->dfa_transitions_dev != nullptr && hipFree(rt->dfa_transitions_dev) != hipSuccess) {
                        return Status::hip_error("hipFree(dfa_transitions)", "free failed", __FILE__, __LINE__);
                    }
                    rt->dfa_transitions_dev = nullptr;
                    rt->dfa_transitions_cap = 0u;
                    if (hipMalloc(reinterpret_cast<void**>(&rt->dfa_transitions_dev),
                                  tr_elems * sizeof(uint32_t)) != hipSuccess) {
                        return Status::hip_error("hipMalloc(dfa_transitions)", "alloc failed",
                                                 __FILE__, __LINE__);
                    }
                    rt->dfa_transitions_cap = tr_elems;
                }
                if (t2c_elems > rt->dfa_token_to_class_cap) {
                    if (rt->dfa_token_to_class_dev != nullptr && hipFree(rt->dfa_token_to_class_dev) != hipSuccess) {
                        return Status::hip_error("hipFree(dfa_token_to_class)", "free failed", __FILE__, __LINE__);
                    }
                    rt->dfa_token_to_class_dev = nullptr;
                    rt->dfa_token_to_class_cap = 0u;
                    if (hipMalloc(reinterpret_cast<void**>(&rt->dfa_token_to_class_dev),
                                  t2c_elems * sizeof(uint16_t)) != hipSuccess) {
                        return Status::hip_error("hipMalloc(dfa_token_to_class)", "alloc failed",
                                                 __FILE__, __LINE__);
                    }
                    rt->dfa_token_to_class_cap = t2c_elems;
                }
                if (hipMemcpyAsync(rt->dfa_transitions_dev, host_dfa.transitions,
                                   tr_elems * sizeof(uint32_t), hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(rt->dfa_token_to_class_dev, host_dfa.token_to_class,
                                   t2c_elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream) != hipSuccess) {
                    return Status::hip_error("hipMemcpyAsync(dfa tables)", "upload failed",
                                             __FILE__, __LINE__);
                }
                rt->cached_dfa_tr_ptr = host_dfa.transitions;
                rt->cached_dfa_version = active_dfa_version;
                rt->cached_dfa_states = host_dfa.num_states;
                rt->cached_dfa_classes = host_dfa.num_token_classes;
                rt->cached_dfa_vocab = host_dfa.vocab_size;
            }
            dev_dfa.transitions = rt->dfa_transitions_dev;
            dev_dfa.token_to_class = rt->dfa_token_to_class_dev;
        }

        p.sampling_state = host_check;
        p.sampling_state.dfa = dev_dfa;
        p.sampling_state.history_ring = need_ring ? rt->sampling_history_ring : nullptr;
        p.sampling_state.history_ring_len = need_ring ? ring_len : 0u;
        p.sampling_state.history_total_steps = total_steps;
        p.sampling_state.presence_bitset = need_bitset ? rt->sampling_presence_bitset : nullptr;
        p.sampling_state.presence_bitset_words = need_bitset ? bitset_words : 0u;
        p.sampling_state.cand_logits = rt->sampling_cand_logits;
        p.sampling_state.generation_limit =
            static_cast<uint64_t>(tail->presence_token_count) + tail->remaining_tokens;
        if (rt->check_sampling && active_stoch.temperature == 0.0f) {
            if (auto_loop && (tail->max_target_pos < tail->cur_target_pos ||
                tail->max_target_pos - tail->cur_target_pos > 256u)) {
                return Status::invalid_argument("sampling check exceeds trace capacity", __FILE__, __LINE__);
            }
            p.sampling_state.trace_rows = 256u + mcu::kMcuMultiWgpMaxRows;
            p.head_args.trace_offset = &rt->dev_payload->sampling_state.steps_executed;
        }
        p.sampling_state.max_rows = peak_verify_rows;
        p.sampling_state.max_unique = vocab / 128u;
        p.accept_args.sampling_state = &rt->dev_payload->sampling_state;
        p.head_args.full_logits = rt->sampling_cand_logits;
        const bool has_any_penalty =
            tail->presence_penalty != 0.0f ||
            tail->frequency_penalty != 0.0f ||
            tail->repetition_penalty != 1.0f;
        const bool use_screen_for_sampling =
            !has_any_penalty &&
            active_dry.enabled == 0u &&
            host_dfa.enabled == 0u &&
            !rt->check_sampling;
        p.head_args.full_logits_use_screen = use_screen_for_sampling ? 1u : 0u;
        if (auto_loop) {
            const uint32_t refine_full = use_screen_for_sampling ? 0u : 1u;
            p.draft0_step_args.sampling_state = &rt->dev_payload->sampling_state;
            p.draft1_step_args.sampling_state = &rt->dev_payload->sampling_state;
            p.bg0_step_args.sampling_state = &rt->dev_payload->sampling_state;
            p.bg1_step_args.sampling_state = &rt->dev_payload->sampling_state;
            p.draft0_step_args.verify_refine_full_vocab = refine_full;
            p.draft1_step_args.verify_refine_full_vocab = refine_full;
            p.bg0_step_args.verify_refine_full_vocab = refine_full;
            p.bg1_step_args.verify_refine_full_vocab = refine_full;
        }
    }

    bool use_multi_wgp = false;
    uint32_t mw_mode = 0u;
    uint32_t mw_parts = mcu::kMcuMultiWgpParts;
    if (use_in_wgp_sampling && auto_loop &&
        active_dry.enabled == 0u && host_dfa.enabled == 0u &&
        tail->frequency_penalty == 0.0f && tail->penalty_last_n == 0u &&
        rt->multi_wgp_scratch != nullptr) {
        if (active_stoch.temperature == 0.0f) {
            use_multi_wgp = true;
            mw_mode = 0u;
            mw_parts = mcu::kMcuMultiWgpParts;
        } else if (active_stoch.top_k > 0u && active_stoch.top_k <= mcu::kMcuMultiWgpTopKCap) {
            use_multi_wgp = true;
            mw_mode = 1u;
            mw_parts = mcu::kMcuMultiWgpTopKParts;
        } else if (active_stoch.top_k == 0u || active_stoch.top_p >= 1.0f) {
            use_multi_wgp = true;
            mw_mode = 2u;
            mw_parts = mcu::kMcuMultiWgpParts;
        }
        if (use_multi_wgp) {
            p.multi_wgp_sampling_args.sampling_state = &rt->dev_payload->sampling_state;
            p.multi_wgp_sampling_args.verify_tokens = rt->dev_payload->verify_tokens_dev;
            p.multi_wgp_sampling_args.rows_ptr = &rt->dev_payload->head_args.rows;
            p.multi_wgp_sampling_args.scratch = rt->multi_wgp_scratch;
            p.multi_wgp_sampling_args.enabled = 1u;
            p.multi_wgp_sampling_args.mode = mw_mode;
            p.multi_wgp_sampling_args.parts = mw_parts;
            p.multi_wgp_sampling_args.max_rows = peak_verify_rows;
            p.multi_wgp_sampling_args.tree_m13_mode = tree_m13_start_active ? 1u : 0u;
            p.accept_args.multi_wgp_sampling = &rt->dev_payload->multi_wgp_sampling_args;
            p.draft1_step_args.multi_wgp_sampling = &rt->dev_payload->multi_wgp_sampling_args;
        }
    }

    const uint32_t rollback_grid_x =
        48u + p.rollback_args.qsa_num_states + p.rollback_args.ple_num_states;
    const uint16_t verify_var_small =
        base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 0u
        : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 13u : 1u);
    const uint16_t verify_var_m5 =
        base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 22u
        : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 24u : 23u);
    const uint16_t verify_var_m16 =
        base_verify_args.kv_dtype == krn::KVCacheDType::ROTG4 ? 19u
        : (base_verify_args.kv_dtype == krn::KVCacheDType::FP8_E4M3 ? 21u : 20u);
    const uint16_t verify_var =
        rows <= 4u ? verify_var_small : (rows == 5u ? verify_var_m5 : verify_var_m16);

    auto* h_bind = rt->host_bindings_staging;
    std::fill_n(h_bind, kMtpPlanNodes, mcu::McuRuntimeNodeBinding{});
    for (uint32_t i = 0u; i < kMtpPlanNodes; ++i) {
        h_bind[i].enabled = 1u;
        h_bind[i].variant_override = 0xFFFFFFFFu;
        h_bind[i].workgroup_count_x = 1u;
        h_bind[i].workgroup_count_y = 1u;
        h_bind[i].workgroup_count_z = 1u;
    }

    const uint32_t active_grid = rt->session.active_grid();
    const bool run_verify_screen =
        !use_in_wgp_sampling || (p.head_args.full_logits_use_screen != 0u);
    if (auto_loop) {
        h_bind[0].variant_id = 10u; h_bind[0].workgroup_count_x = active_grid;
        h_bind[3].enabled = fuse_draft_rotate_prep ? 0u : 1u;
        h_bind[3].variant_id = 2u;  h_bind[3].workgroup_count_x = 1u; h_bind[3].workgroup_count_y = hidden >> 7u;
        h_bind[4].variant_id = 11u; h_bind[4].workgroup_count_x = vocab >> 7u;
        h_bind[5].variant_id = 4u;  h_bind[5].workgroup_count_x = 1u;
        h_bind[6].variant_id = 6u;  h_bind[6].workgroup_count_x = draft_hs_hot;

        h_bind[11].variant_id = 10u; h_bind[11].workgroup_count_x = active_grid;
        h_bind[13].enabled = fuse_draft_rotate_prep ? 0u : 1u;
        h_bind[13].variant_id = 2u;  h_bind[13].workgroup_count_x = 1u; h_bind[13].workgroup_count_y = hidden >> 7u;
        h_bind[14].variant_id = 11u; h_bind[14].workgroup_count_x = vocab >> 7u;
        h_bind[15].variant_id = 4u;  h_bind[15].workgroup_count_x = 1u;
        h_bind[16].variant_id = 6u;  h_bind[16].workgroup_count_x = draft_hs_hot;
        h_bind[21].enabled = 0u;     h_bind[21].variant_id = 5u; h_bind[21].workgroup_count_x = 1u;

        h_bind[29].variant_id = verify_var; h_bind[29].workgroup_count_x = active_grid;
        h_bind[31].variant_id = rows <= 4u ? 2u : 17u; h_bind[31].workgroup_count_x = rows; h_bind[31].workgroup_count_y = hidden >> 7u;
        h_bind[32].enabled = run_verify_screen ? 1u : 0u;
        h_bind[32].variant_id = rows <= 4u ? 3u : 18u; h_bind[32].workgroup_count_x = vocab >> 7u;
        h_bind[33].enabled = run_verify_screen ? 1u : 0u;
        h_bind[33].variant_id = 4u; h_bind[33].workgroup_count_x = rows;
        h_bind[34].enabled = (run_verify_screen && peak_verify_rows > 1u) ? 1u : 0u; h_bind[34].variant_id = 5u;
        h_bind[35].variant_id = 6u; h_bind[35].workgroup_count_x = run_verify_screen ? max_unique : (vocab / 128u);

        h_bind[37].enabled = use_multi_wgp ? 1u : 0u;
        h_bind[37].variant_id = 14u; h_bind[37].workgroup_count_x = peak_verify_rows * mw_parts;
        h_bind[38].enabled = use_multi_wgp ? 1u : 0u;
        h_bind[39].enabled = (use_multi_wgp && mw_mode == 2u) ? 1u : 0u;
        h_bind[39].variant_id = 15u; h_bind[39].workgroup_count_x = peak_verify_rows * mw_parts;
        h_bind[40].enabled = (use_multi_wgp && mw_mode == 2u) ? 1u : 0u;
        h_bind[40].variant_id = 16u; h_bind[40].workgroup_count_x = peak_verify_rows * mw_parts;
        h_bind[41].enabled = (use_multi_wgp && mw_mode == 2u) ? 1u : 0u;

        h_bind[44].enabled = 0u; h_bind[44].variant_id = 7u; h_bind[44].workgroup_count_x = rollback_grid_x;
        h_bind[45].enabled = has_gdn ? 1u : 0u; h_bind[45].variant_id = 8u;
        h_bind[45].workgroup_count_x = gdn_commit_grid_x; h_bind[45].workgroup_count_z = gdn.num_gdn_states;
        h_bind[46].enabled = 1u;
    } else {
        h_bind[50].variant_id = verify_var; h_bind[50].workgroup_count_x = active_grid;
        h_bind[52].variant_id = rows <= 4u ? 2u : 17u; h_bind[52].workgroup_count_x = rows; h_bind[52].workgroup_count_y = hidden >> 7u;
        h_bind[53].enabled = run_verify_screen ? 1u : 0u;
        h_bind[53].variant_id = rows <= 4u ? 3u : 18u; h_bind[53].workgroup_count_x = vocab >> 7u;
        h_bind[54].enabled = run_verify_screen ? 1u : 0u;
        h_bind[54].variant_id = 4u; h_bind[54].workgroup_count_x = rows;
        h_bind[55].enabled = (run_verify_screen && rows > 1u) ? 1u : 0u; h_bind[55].variant_id = 5u;
        h_bind[56].variant_id = 6u; h_bind[56].workgroup_count_x = run_verify_screen ? max_unique : (vocab / 128u);
        h_bind[59].enabled = 0u; h_bind[59].variant_id = 7u; h_bind[59].workgroup_count_x = rollback_grid_x;
        h_bind[60].enabled = has_gdn ? 1u : 0u; h_bind[60].variant_id = 8u;
        h_bind[60].workgroup_count_x = gdn_commit_grid_x; h_bind[60].workgroup_count_z = gdn.num_gdn_states;
        h_bind[61].enabled = 1u;
    }

    if (auto_loop && p.shadow_ngram.enabled != 0u && need_ngram_upload) {
        if (hipMemcpyAsync(rt->dev_ngram_ring, rt->host_ngram_ring.data(),
                           rt->host_ngram_ring.size() * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(rt->dev_ngram_buckets3, rt->host_ngram_buckets3.data(),
                           rt->host_ngram_buckets3.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(rt->dev_ngram_buckets4, rt->host_ngram_buckets4.data(),
                           rt->host_ngram_buckets4.size() * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync(mcu shadow ngram)", "upload failed",
                                     __FILE__, __LINE__);
        }
    }
    hipError_t upload = hipMemcpyAsync(rt->dev_payload, &p, sizeof(p),
                                       hipMemcpyHostToDevice, stream);
    if (upload == hipSuccess) {
        upload = hipMemcpyAsync(rt->session.bindings(), h_bind,
                                kMtpPlanNodes * sizeof(mcu::McuRuntimeNodeBinding),
                                hipMemcpyHostToDevice, stream);
    }
    const Status wait_st =
        upload == hipSuccess ? rt->session.wait_stream(stream, 10000u)
                             : Status::hip_error("hipMemcpyAsync(mcu mtp verify)",
                                                 hipGetErrorString(upload), __FILE__, __LINE__);
    if (!wait_st.ok()) {
        rt->initialized = false;
        rt->upload_pending = true;
        rt->upload_stream = stream;
        if (const auto stopped = rt->release_fsm(); !stopped.ok()) return stopped;
        return wait_st;
    }
    if (const Status fsm_st = rt->ensure_fsm_started(); !fsm_st.ok()) {
        return fsm_st;
    }
    *rt->host_accept_out = mcu::McuMtpAcceptOutput{};

    const uint32_t epoch = rt->session.next_epoch();
    uint32_t* sig = rt->session.signals_host();
    sig[3] = rows;
    sig[4] = auto_loop ? 0u : kMtpSingleStartPc;
    sig[5] = kMtpPlanNodes;
    sig[6] = 0u;
    std::atomic_ref<uint32_t>(sig[0]).store(epoch, std::memory_order_release);

    if (const Status wait_epoch_st = rt->session.wait_epoch_done(epoch, 10000u); !wait_epoch_st.ok()) {
        rt->initialized = false;
        if (const auto st = rt->release_fsm(); !st.ok()) return st;
        return Status::invalid_state("mcu mtp host-direct timeout", __FILE__, __LINE__);
    }
    const uint32_t rc = std::atomic_ref<uint32_t>(sig[2]).load(std::memory_order_acquire);
    if (rc != 0u) {
        rt->initialized = false;
        const auto* hs = rt->session.fsm().host_state();
        std::fprintf(stderr, "MCU_MTP_FSM_ERR: rc=%u sup=%u fault=%u fpc=%u fvar=%u\n",
                     rc, hs ? hs->supervisor : 0u, hs ? hs->fault_code : 0u,
                     hs ? hs->fault_pc : 0u, hs ? hs->fault_variant : 0u);
        if (const auto st = rt->release_fsm(); !st.ok()) return st;
        return Status::invalid_state("mcu mtp fsm returned error", __FILE__, __LINE__);
    }

    const mcu::McuMtpAcceptOutput& out = *rt->host_accept_out;
    tail->fallback_to_host = out.fallback_to_host != 0u;
    tail->fallback_reason = out.fallback_reason;
    tail->dfa_final_state = out.dfa_final_state;
    tail->sampling_steps = out.sampling_steps;
    if (out.fallback_to_host != 0u && out.committed == 0u) {
        return Status::invalid_state("MCU sampling stopped after verification, cannot replay mutated state",
                                     __FILE__, __LINE__);
    }
    if (out.committed == 0u || out.committed > peak_verify_rows || out.emitted_count != out.committed ||
        out.emitted_count > tail->remaining_tokens ||
        (auto_loop && (out.loop_rounds == 0u || out.loop_rounds > max_rounds ||
                       out.loop_total_emitted == 0u ||
                       out.loop_total_emitted > tail->remaining_tokens ||
                       out.loop_total_emitted > p.accept_args.emitted_ring_capacity ||
                       out.final_last_len != out.committed ||
                       out.final_target_pos > tail->max_target_pos ||
                       out.final_target_pos != tail->cur_target_pos + out.loop_total_emitted ||
                       out.final_last_pos + out.final_last_len != out.final_target_pos))) {
        return Status::invalid_state("invalid MCU verification result", __FILE__, __LINE__);
    }
    if (use_in_wgp_sampling && rt->check_sampling && active_stoch.temperature == 0.0f) {
        const uint32_t count = auto_loop ? out.loop_total_emitted : out.emitted_count;
        const int32_t* ids = auto_loop ? rt->host_emitted_ring : out.emitted;
        if (count > 256u || out.sampling_steps != count) {
            return Status::invalid_state("invalid MCU sampling trace length", __FILE__, __LINE__);
        }
        auto cpu = p.sampling_state;
        cpu.history_ring = need_ring ? rt->host_ring_staging : nullptr;
        cpu.presence_bitset = need_bitset ? rt->host_bitset_staging : nullptr;
        cpu.dfa = host_dfa;
        auto& row = rt->trace_row;
        row.resize(vocab);
        for (uint32_t i = 0; i < count; ++i) {
            if (hipMemcpyAsync(row.data(), rt->sampling_cand_logits + static_cast<size_t>(i) * vocab,
                               vocab * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess) {
                return Status::hip_error("MCU sampling check", "trace copy failed", __FILE__, __LINE__);
            }
            if (const Status tr_wait = rt->session.wait_stream(stream, 10000u); !tr_wait.ok()) {
                rt->initialized = false;
                return tr_wait;
            }
            const auto ref = mcu::sampling::in_wgp_sample_candidates_cpu(
                cpu, cpu.dfa_current_state, nullptr, 0u, row.data(), nullptr, vocab);
            if (ref.fallback_to_host || ref.token_id != ids[i]) {
                std::fprintf(stderr, "MCU_SAMPLING_MISMATCH row=%u expected=%d actual=%d\n",
                             i, ref.token_id, ids[i]);
                return Status::invalid_state("MCU token differs from full vocabulary CPU replay",
                                             __FILE__, __LINE__);
            }
            cpu.dfa_current_state = ref.next_dfa_state;
            mcu::sampling::in_wgp_history_ring_push(
                cpu.history_ring, cpu.history_ring_len, cpu.history_total_steps, ids[i]);
            mcu::sampling::presence_bitset_set(
                cpu.presence_bitset, cpu.presence_bitset_words, vocab, ids[i]);
        }
        if (cpu.dfa_current_state != out.dfa_final_state) {
            return Status::invalid_state("MCU DFA differs from CPU replay", __FILE__, __LINE__);
        }
        std::fprintf(stderr, "MCU_SAMPLING_CHECK rows=%u vocab=%u\n", count, vocab);
    }
    tail->executed = true;
    tail->accepted_drafts = out.accepted_drafts;
    tail->committed = out.committed;
    tail->emitted_count = out.emitted_count;
    tail->finished = out.finished != 0u;
    tail->pending_token = out.pending_token;
    for (uint32_t i = 0u; i < out.emitted_count && i < 16u; ++i) {
        tail->emitted[i] = out.emitted[i];
    }
    for (uint32_t i = 0u; i < peak_verify_rows && i < 16u; ++i) {
        tail->sampled[i] = out.sampled[i];
    }
    if (auto_loop) {
        tail->loop_rounds = out.loop_rounds;
        tail->loop_full_accepts = out.loop_full_accepts;
        tail->loop_partial_accepts = out.loop_partial_accepts;
        tail->loop_accepted_drafts = out.loop_accepted_drafts;
        tail->loop_total_emitted = out.loop_total_emitted;
        tail->loop_verify_rows = out.loop_verify_rows;
        tail->loop_ngram_replace_hits = out.loop_ngram_replace_hits;
        tail->loop_ngram_extend_hits = out.loop_ngram_extend_hits;
        tail->loop_ngram_full_skip_hits = out.loop_ngram_full_skip_hits;
        if (p.hot_vocab.enabled != 0u && std::getenv("SHELF_MCU_DRAFT_HOT_STATS") != nullptr) {
            const uint32_t tot = out.draft_hot_hits + out.draft_hot_misses;
            const double hr = tot > 0u ? (100.0 * static_cast<double>(out.draft_hot_hits) / tot) : 0.0;
            std::fprintf(stderr,
                         "MCU_DRAFT_HOT_VOCAB: blocks=%u hits=%u misses=%u hit_rate=%.1f%%\n",
                         p.hot_vocab.count, out.draft_hot_hits, out.draft_hot_misses, hr);
        }
        if (p.shadow_ngram.enabled != 0u && std::getenv("SHELF_MCU_NGRAM_STATS") != nullptr) {
            std::fprintf(stderr,
                         "MCU_SHADOW_NGRAM: rounds=%u emitted=%u full_skip=%u replace_hits=%u extend_hits=%u\n",
                         out.loop_rounds, out.loop_total_emitted,
                         out.loop_ngram_full_skip_hits,
                         out.loop_ngram_replace_hits, out.loop_ngram_extend_hits);
        }
        if (p.top2_tree.enabled != 0u &&
            (std::getenv("SHELF_MCU_TOP2_PROBE") != nullptr ||
             std::getenv("SHELF_MCU_TOP2_STATS") != nullptr)) {
            std::fprintf(stderr,
                         "MCU_TOP2_TREE(th=%.2f/%.2f): d0_trig=%u(rescue=%u) d1_trig=%u(rescue=%u) | probe d0=%u(%u/%u) low=%u(%u/%u) d1=%u(%u/%u) low=%u(%u/%u)\n",
                         p.top2_tree.margin_thresh, p.top2_tree.margin_thresh_d1,
                         out.top2_tree_d0_triggers, out.top2_tree_d0_rescues,
                         out.top2_tree_d1_triggers, out.top2_tree_d1_rescues,
                         out.top2_d0_total, out.top2_d0_top1, out.top2_d0_top2,
                         out.top2_d0_low_total, out.top2_d0_low_top1, out.top2_d0_low_top2,
                         out.top2_d1_total, out.top2_d1_top1, out.top2_d1_top2,
                         out.top2_d1_low_total, out.top2_d1_low_top1, out.top2_d1_low_top2);
        }
        if (p.tree_m13.enabled != 0u && std::getenv("SHELF_MCU_TREE_M13_STATS") != nullptr) {
            std::fprintf(stderr,
                         "MCU_TREE_M13: rounds=%u d1_hits=%u(non_top1=%u) d2_hits=%u(non_top1=%u) emitted=%u total_rounds=%u\n",
                         out.tree_m13_rounds, out.tree_m13_d1_hits, out.tree_m13_d1_non_top1_rescues,
                         out.tree_m13_d2_hits, out.tree_m13_d2_non_top1_rescues,
                         out.loop_total_emitted, out.loop_rounds);
        }
        tail->final_target_pos = out.final_target_pos;
        tail->final_last_pos = out.final_last_pos;
        tail->final_last_len = out.final_last_len;
        for (uint32_t i = 0u; i < out.final_last_len && i < 16u; ++i) {
            tail->final_last_tokens[i] = out.final_last_tokens[i];
        }
        if (tail->host_emitted_ring != nullptr) {
            const uint32_t n_copy = std::min(out.loop_total_emitted,
                                             std::min(kMtpEmittedRingCap, tail->host_emitted_capacity));
            std::memcpy(tail->host_emitted_ring, rt->host_emitted_ring, n_copy * sizeof(int32_t));
        }
        if (p.shadow_ngram.enabled != 0u && out.finished == 0u && out.fallback_to_host == 0u) {
            const uint32_t new_synced_len = ngram_total_hist + out.loop_total_emitted;
            auto post_at = [&](uint32_t idx) -> int32_t {
                if (idx < ngram_total_hist) return hist_at(idx);
                if (idx == ngram_total_hist) return tail->initial_pending_token;
                return rt->host_emitted_ring[idx - ngram_total_hist - 1u];
            };
            rt->ngram_resident = true;
            rt->ngram_req_handle =
                ::shelf::runtime::request_handle_key(tail->request_handle);
            rt->ngram_slot = tail->slot;
            rt->ngram_synced_len = new_synced_len;
            rt->ngram_total_tokens = out.final_ngram_total_tokens;
            rt->ngram_prefix_hash = ngram_fp(new_synced_len, post_at);
            rt->ngram_copy_mode = out.final_ngram_copy_mode;
            rt->ngram_copy_streak = out.final_ngram_copy_streak;
            rt->ngram_fail_streak = out.final_ngram_fail_streak;
        } else {
            rt->ngram_resident = false;
        }
    }

    ::shelf::execution::record_physical_launch(1u);
    return true;
}

}
