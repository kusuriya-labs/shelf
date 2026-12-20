#pragma once

#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>

#include <cstddef>
#include <cstdint>

#if !defined(SHELF_GPU_MCU_HSACO)
#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>
#endif

namespace shelf::runtime::gpu_mcu {

inline constexpr uint32_t kMultiReqMaxSlots = 16u;
inline constexpr uint32_t kMultiReqMaxBatchRows = 64u;
inline constexpr uint32_t kMultiReqPrimaryMaxConcurrency = 16u;
inline constexpr uint32_t kMultiReqR9700TotalWgps = 32u;
inline constexpr uint32_t kMultiReqR9700McuWgps = 1u;
inline constexpr uint32_t kMultiReqR9700WorkerWgps = 31u;
inline constexpr uint32_t kMultiReqR9700WorkerCus = 62u;
inline constexpr uint32_t kMultiReqR9700MaxCoopPerWgp = 4u;
inline constexpr uint32_t kMultiReqR9700MaxCoopGrid = 124u;
inline constexpr uint32_t kMultiReqMaxStopTokens = 8u;
inline constexpr uint32_t kMultiReqDefaultOutputRingCap = 256u;
inline constexpr uint32_t kMultiReqMaxBurstSteps = 32u;
inline constexpr uint32_t kMultiReqDefaultBurstSteps = 16u;
inline constexpr uint32_t kMultiReqInt8LmHeadBlocks = 216u;
inline constexpr uint32_t kMultiReqMaxUnique = 1024u;
inline constexpr uint32_t kMultiReqMaxPleHeads = 64u;
inline constexpr uint32_t kMultiReqMaxPleTail = 8u;
inline constexpr uint32_t kMultiReqKvFreeListCap = 64u;

inline constexpr const char* kGpuMcuQwen4BatchDecodeSingleRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_single_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeBf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2SingleRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_single_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeTp2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Tp2RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_rotg4";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Tp2Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_bf16";
inline constexpr const char* kGpuMcuQwen4BatchDecodeM16Tp2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_fp8";
inline constexpr const char* kGpuMcuQwen4BatchDecodeFinalizeSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_finalize";
inline constexpr const char* kGpuMcuQwen4BatchLmHeadInt8W32Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_lm_head_int8_w32";
inline constexpr const char* kGpuMcuQwen4BatchLmHeadInt8W32WmmaSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_lm_head_int8_w32_wmma";
inline constexpr const char* kGpuMcuQwen4BatchHeadScreenRotatePrepWmmaSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_head_screen_rotate_prep_wmma";
inline constexpr const char* kGpuMcuQwen4BatchHeadScreenFwdWmmaSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_head_screen_fwd_wmma";
inline constexpr const char* kGpuMcuQwen4BatchPleGatherSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_ple_gather";
inline constexpr const char* kGpuMcuQwen4BatchLoopStepSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_decode_loop_step";

GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_image();
GpuMcuWorkerImage gpu_mcu_qwen4_batch_decode_m16_image();

#if defined(__HIPCC__)
#define SHELF_GPU_MCU_HD __host__ __device__
#else
#define SHELF_GPU_MCU_HD
#endif

struct alignas(16) McuMultiReqSlotDesc {
    uint64_t seq_id = 0u;
    uint32_t active = 0u;
    uint32_t seq_slot = 0u;
    uint32_t gdn_state_slot = 0u;
    uint32_t qsa_state_slot = 0u;
    uint32_t ple_state_slot = 0u;
    uint32_t pos = 0u;
    uint32_t kv_write_page = 0u;
    uint32_t output_ring_slot = 0u;
    uint32_t output_ring_pos = 0u;
    uint32_t active_rows = 0u;
    uint32_t remaining_tokens = 0u;
    uint32_t ignore_eos = 0u;
    int32_t input_token = 0;
    uint32_t reserved0 = 0u;

    SHELF_GPU_MCU_HD constexpr uint64_t output_flat_pos(uint32_t ring_cap) const noexcept {
        return static_cast<uint64_t>(output_ring_slot) * static_cast<uint64_t>(ring_cap) +
               static_cast<uint64_t>(output_ring_pos);
    }
};
#undef SHELF_GPU_MCU_HD

static_assert(sizeof(McuMultiReqSlotDesc) == 64);
static_assert(alignof(McuMultiReqSlotDesc) == 16);

struct alignas(64) McuMultiReqStepOutput {
    int32_t sampled[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t ring_write_pos[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t completed_rows = 0u;
    uint32_t active_mask_before = 0u;
    uint32_t eos_mask = 0u;
    uint32_t max_tok_mask = 0u;
    uint32_t active_mask_after = 0u;
    uint32_t status_code = 0u;
    uint32_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
};

static_assert(sizeof(McuMultiReqStepOutput) == 192);
static_assert(alignof(McuMultiReqStepOutput) == 64);

struct alignas(16) McuMultiReqFinalizeArgs {
    const float* refine_max_val = nullptr;
    const int32_t* refine_max_id = nullptr;
    const uint32_t* unique_count = nullptr;
    const uint16_t* final_hidden_src = nullptr;
    uint16_t* output_hidden_dst = nullptr;
    int32_t* sampled_tokens_out = nullptr;
    int32_t* output_ring_base = nullptr;
    McuMultiReqStepOutput* step_out = nullptr;
    uint32_t max_unique = 0u;
    uint32_t active_rows = 0u;
    uint32_t active_mask = 0u;
    uint32_t output_ring_cap = 0u;
    uint32_t hidden_size = 0u;
    uint32_t stop_token_count = 0u;
    uint32_t output_ring_slots = 0u;
    uint32_t reserved1 = 0u;
    int32_t stop_tokens[kMultiReqMaxStopTokens]{};
    uint32_t row_slot_index[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ring_slot[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ring_pos[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_remaining_tokens[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ignore_eos[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t vocab_col_offset = 0u;
    uint32_t tp_pad = 0u;
    void* tp_my_aux = nullptr;
    void* tp_peer_aux = nullptr;
    uint32_t* tp_my_flags = nullptr;
    uint32_t* tp_aborted = nullptr;
    uint32_t* error_word = nullptr;
    uint64_t tp_reserved = 0u;
};

static_assert(alignof(McuMultiReqFinalizeArgs) == 16);
static_assert(sizeof(McuMultiReqFinalizeArgs) <= 576);

struct alignas(16) McuMultiReqInt8LmHeadArgs {
    const uint16_t* hidden = nullptr;
    const uint8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    float* block_max_val = nullptr;
    int32_t* block_max_id = nullptr;
    uint32_t* active_blocks_out = nullptr;
    uint32_t rows = 0u;
    uint32_t vocab = 0u;
    uint32_t hidden_size = 0u;
    uint32_t hidden_row_stride = 0u;
    uint32_t num_blocks = 0u;
    uint32_t reserved0 = 0u;
};

static_assert(alignof(McuMultiReqInt8LmHeadArgs) == 16);
static_assert(sizeof(McuMultiReqInt8LmHeadArgs) <= 128);

struct alignas(16) McuMultiReqPleGatherArgs {
    const void* ngram_heads = nullptr;
    const int32_t* current_tokens = nullptr;
    uint16_t* output = nullptr;
    uint32_t rows = 0u;
    uint32_t head_count = 0u;
    uint32_t row_width = 0u;
    uint32_t output_row_stride = 0u;
    uint32_t ngram_size = 0u;
    uint32_t heads_per_ngram = 0u;
    int32_t eos_token_id = 0;
    uint32_t all_heads_4bit = 1u;
    uint32_t prefix_tail_len[kMultiReqPrimaryMaxConcurrency]{};
    int32_t prefix_tail[kMultiReqPrimaryMaxConcurrency][kMultiReqMaxPleTail]{};
    int64_t layer_multipliers[kMultiReqMaxPleTail]{};
    int64_t head_vocab_sizes[kMultiReqMaxPleHeads]{};
};

static_assert(alignof(McuMultiReqPleGatherArgs) == 16);

enum class McuMultiReqStopReason : uint32_t {
    MaxSteps = 0u,
    Eos = 1u,
    MaxTokens = 2u,
    KvLimit = 3u,
    DeviceError = 4u,
    InvalidArgs = 5u,
};

struct alignas(64) McuMultiReqLoopState {
    int32_t step_tokens[kMultiReqMaxBurstSteps][kMultiReqPrimaryMaxConcurrency]{};
    uint32_t steps_executed = 0u;
    uint32_t max_steps = 0u;
    uint32_t stop_reason = 0u;
    uint32_t eos_mask = 0u;
    uint32_t max_tok_mask = 0u;
    uint32_t active_mask_after = 0u;
    uint32_t status_code = 0u;
    uint32_t reserved0 = 0u;
};

static_assert(alignof(McuMultiReqLoopState) == 64);

struct alignas(8) McuMultiReqKvAllocEntry {
    uint16_t row = 0u;
    uint16_t slot = 0u;
    uint32_t block_idx = 0u;
    uint32_t phys_page = 0u;
    uint32_t reserved0 = 0u;
};

static_assert(sizeof(McuMultiReqKvAllocEntry) == 16);

struct alignas(64) McuMultiReqKvFreeList {
    uint32_t pages[kMultiReqKvFreeListCap]{};
    McuMultiReqKvAllocEntry alloc_log[kMultiReqKvFreeListCap]{};
    uint32_t top = 0u;
    uint32_t low_watermark = 0u;
    uint32_t low_watermark_hit = 0u;
    uint32_t alloc_count = 0u;
    uint32_t page_tokens = 0u;
    uint32_t page_count = 0u;
    uint32_t block_table_stride = 0u;
    uint32_t enabled = 0u;
    uint32_t* dev_block_tables = nullptr;
    uint32_t row_block_count[kMultiReqPrimaryMaxConcurrency]{};
};

static_assert(alignof(McuMultiReqKvFreeList) == 64);

struct alignas(16) McuMultiReqLoopStepArgs {
    const float* refine_max_val = nullptr;
    const int32_t* refine_max_id = nullptr;
    const uint32_t* unique_count = nullptr;
    const uint16_t* final_hidden_src = nullptr;
    uint16_t* output_hidden_dst = nullptr;
    int32_t* sampled_tokens_out = nullptr;
    int32_t* output_ring_base = nullptr;
    McuMultiReqStepOutput* step_out = nullptr;
    McuMultiReqLoopState* loop_state = nullptr;
    int32_t* decode_tokens_dev = nullptr;
    uint32_t* decode_positions_dev = nullptr;
    uint32_t* decode_rope_positions_dev = nullptr;
    McuMultiReqPleGatherArgs* ple_args = nullptr;
    uint32_t* loop_continue_flag = nullptr;
    const uint32_t* error_word = nullptr;
    McuMultiReqKvFreeList* kv_freelist = nullptr;
    uint32_t max_unique = 0u;
    uint32_t active_rows = 0u;
    uint32_t active_mask = 0u;
    uint32_t output_ring_cap = 0u;
    uint32_t output_ring_slots = 0u;
    uint32_t hidden_size = 0u;
    uint32_t stop_token_count = 0u;
    uint32_t max_steps = 1u;
    uint32_t cur_step = 0u;
    uint32_t reserved0 = 0u;
    int32_t stop_tokens[kMultiReqMaxStopTokens]{};
    uint32_t row_slot_index[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ring_slot[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ring_pos[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_remaining_tokens[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ignore_eos[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_kv_steps_left[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t vocab_col_offset = 0u;
    uint32_t tp_pad = 0u;
    void* tp_my_aux = nullptr;
    void* tp_peer_aux = nullptr;
    uint32_t* tp_my_flags = nullptr;
    uint32_t* tp_aborted = nullptr;
    uint32_t* tp_error_word = nullptr;
    uint64_t tp_reserved = 0u;
};

static_assert(alignof(McuMultiReqLoopStepArgs) == 16);

#if !defined(SHELF_GPU_MCU_HSACO)

struct McuMultiReqBurstContext {
    uint32_t max_burst_steps = 1u;
    uint32_t stop_token_count = 0u;
    int32_t stop_tokens[kMultiReqMaxStopTokens]{};
    int32_t initial_tokens[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t initial_positions[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t initial_rope_positions[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_remaining_tokens[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_ignore_eos[kMultiReqPrimaryMaxConcurrency]{};
    uint32_t row_kv_steps_left[kMultiReqPrimaryMaxConcurrency]{};
    bool has_mcu_ple = false;
    McuMultiReqPleGatherArgs ple_gather{};
    bool use_kv_freelist = false;
    uint32_t kv_freelist_count = 0u;
    uint32_t kv_freelist_low_watermark = 0u;
    uint32_t kv_freelist_pages[kMultiReqKvFreeListCap]{};
    uint32_t row_initial_blocks[kMultiReqPrimaryMaxConcurrency]{};

    bool executed = false;
    uint32_t steps_executed = 0u;
    uint32_t stop_reason = 0u;
    uint32_t eos_mask = 0u;
    uint32_t max_tok_mask = 0u;
    uint32_t active_mask_after = 0u;
    uint32_t kv_freelist_remaining = 0u;
    uint32_t kv_freelist_low_watermark_hit = 0u;
    uint32_t kv_alloc_count = 0u;
    McuMultiReqKvAllocEntry kv_alloc_log[kMultiReqKvFreeListCap]{};
    int32_t step_tokens[kMultiReqMaxBurstSteps][kMultiReqPrimaryMaxConcurrency]{};
};

enum class MultiReqCheckError : uint32_t {
    Ok = 0u,
    InvalidCapacity,
    ZeroOutputRingCap,
    SlotsLengthMismatch,
    ActiveMaskMismatch,
    InvalidStorage,
    InvalidPartition,
    InvalidMaxBatchRows,
    ZeroActiveRows,
    TotalRowsExceedsLimit,
    WorkerWgpsExceedsPartition,
    WorkerCusExceedsPartition,
    ZeroWorkerGridBlocks,
    CoopGridExceedsWorkerCap,
    InvalidWorkers,
    SlotInvalidBounds,
    SlotAliasingConflict,
};

enum class MultiReqSlotOpError : uint32_t {
    Ok = 0u,
    IndexOutOfRange,
    DoubleFreeOrInactive,
    SlotAlreadyActive,
    InvalidNewEntry,
    BatchTooLarge,
    ResourceConflict,
};

struct McuMultiReqHostSlot {
    bool active = false;
    uint64_t seq_id = 0u;
    uint32_t gdn_state_slot = 0u;
    uint32_t kv_write_page = 0u;
    std::vector<uint32_t> kv_pages{};
    uint32_t output_ring_slot = 0u;
    uint32_t output_ring_pos = 0u;
    uint32_t active_rows = 0u;

    static McuMultiReqHostSlot empty_free() noexcept {
        return McuMultiReqHostSlot{};
    }

    uint64_t output_flat_pos(uint32_t ring_cap) const noexcept {
        return static_cast<uint64_t>(output_ring_slot) * static_cast<uint64_t>(ring_cap) +
               static_cast<uint64_t>(output_ring_pos);
    }

    bool operator==(const McuMultiReqHostSlot&) const = default;
};

struct McuMultiReqSlotTable {
    uint32_t capacity = kMultiReqPrimaryMaxConcurrency;
    uint32_t output_ring_cap = kMultiReqDefaultOutputRingCap;
    uint32_t max_gdn_slots = kMultiReqMaxSlots;
    uint32_t max_kv_pages = 1024u;
    uint32_t max_output_slots = kMultiReqMaxSlots;
    uint32_t active_mask = 0u;
    std::vector<McuMultiReqHostSlot> slots{};

    uint32_t compute_active_mask() const noexcept {
        uint32_t mask = 0u;
        const std::size_t n = std::min<std::size_t>(slots.size(), 31u);
        for (std::size_t i = 0u; i < n; ++i) {
            if (slots[i].active) {
                mask |= (1u << static_cast<uint32_t>(i));
            }
        }
        return mask;
    }

    uint32_t active_count() const noexcept {
        uint32_t cnt = 0u;
        for (const auto& s : slots) {
            if (s.active) ++cnt;
        }
        return cnt;
    }

    uint32_t free_count() const noexcept {
        return static_cast<uint32_t>(slots.size()) - active_count();
    }

    uint64_t total_active_rows() const noexcept {
        uint64_t tot = 0u;
        for (const auto& s : slots) {
            if (s.active) tot += s.active_rows;
        }
        return tot;
    }

    static bool check_slot_active_valid(
        const McuMultiReqHostSlot& s,
        uint32_t max_gdn,
        uint32_t max_kv,
        uint32_t max_out,
        uint32_t ring_cap) {
        if (s.active_rows == 0u ||
            s.gdn_state_slot >= max_gdn ||
            s.kv_write_page >= max_kv ||
            s.output_ring_slot >= max_out ||
            s.output_ring_pos >= ring_cap) {
            return false;
        }
        bool found_write_page = false;
        std::unordered_set<uint32_t> seen;
        seen.reserve(s.kv_pages.size());
        for (uint32_t p : s.kv_pages) {
            if (p >= max_kv) return false;
            if (!seen.insert(p).second) return false;
            if (p == s.kv_write_page) found_write_page = true;
        }
        return found_write_page;
    }

    static bool check_slots_disjoint(
        const McuMultiReqHostSlot& a,
        const McuMultiReqHostSlot& b) {
        if (a.seq_id == b.seq_id ||
            a.gdn_state_slot == b.gdn_state_slot ||
            a.output_ring_slot == b.output_ring_slot ||
            a.kv_write_page == b.kv_write_page) {
            return false;
        }
        std::unordered_set<uint32_t> pages(b.kv_pages.begin(), b.kv_pages.end());
        for (uint32_t p : a.kv_pages) {
            if (pages.find(p) != pages.end()) return false;
        }
        return true;
    }

    MultiReqSlotOpError release_eos(uint32_t idx) {
        if (idx >= slots.size()) return MultiReqSlotOpError::IndexOutOfRange;
        if (!slots[idx].active) return MultiReqSlotOpError::DoubleFreeOrInactive;
        slots[idx] = McuMultiReqHostSlot::empty_free();
        active_mask = compute_active_mask();
        return MultiReqSlotOpError::Ok;
    }

    void compact_slots() {
        std::vector<McuMultiReqHostSlot> compacted;
        compacted.reserve(capacity);
        for (const auto& s : slots) {
            if (s.active) compacted.push_back(s);
        }
        while (compacted.size() < capacity) {
            compacted.push_back(McuMultiReqHostSlot::empty_free());
        }
        slots = std::move(compacted);
        active_mask = compute_active_mask();
    }

    MultiReqSlotOpError insert_request(
        uint32_t idx,
        const McuMultiReqHostSlot& entry,
        uint32_t max_batch_rows = kMultiReqMaxBatchRows) {
        if (idx >= slots.size()) return MultiReqSlotOpError::IndexOutOfRange;
        if (slots[idx].active) return MultiReqSlotOpError::SlotAlreadyActive;
        if (!entry.active ||
            !check_slot_active_valid(entry, max_gdn_slots, max_kv_pages,
                                     max_output_slots, output_ring_cap)) {
            return MultiReqSlotOpError::InvalidNewEntry;
        }
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            if (slots[i].active && !check_slots_disjoint(entry, slots[i])) {
                return MultiReqSlotOpError::ResourceConflict;
            }
        }
        const uint64_t new_total = total_active_rows() + entry.active_rows;
        if (new_total > max_batch_rows || new_total > kMultiReqMaxBatchRows) {
            return MultiReqSlotOpError::BatchTooLarge;
        }
        slots[idx] = entry;
        active_mask = compute_active_mask();
        return MultiReqSlotOpError::Ok;
    }
};

struct McuMultiReqPlanSpec {
    McuMultiReqSlotTable table{};
    uint32_t max_batch_rows = kMultiReqMaxBatchRows;
    uint32_t total_wgps = kMultiReqR9700TotalWgps;
    uint32_t mcu_wgps = kMultiReqR9700McuWgps;
    uint32_t max_coop_per_wgp = kMultiReqR9700MaxCoopPerWgp;
    uint32_t worker_wgps_used = kMultiReqR9700WorkerWgps;
    uint32_t worker_cus_used = kMultiReqR9700WorkerCus;
    uint32_t worker_grid_blocks = kMultiReqR9700MaxCoopGrid;
    bool coop_launch = true;
};

inline MultiReqCheckError validate_multireq_plan(const McuMultiReqPlanSpec& spec) {
    const auto& tbl = spec.table;
    if (tbl.capacity == 0u || tbl.capacity > kMultiReqMaxSlots) {
        return MultiReqCheckError::InvalidCapacity;
    }
    if (tbl.output_ring_cap == 0u) {
        return MultiReqCheckError::ZeroOutputRingCap;
    }
    if (tbl.slots.size() != tbl.capacity) {
        return MultiReqCheckError::SlotsLengthMismatch;
    }
    if (tbl.active_mask != tbl.compute_active_mask()) {
        return MultiReqCheckError::ActiveMaskMismatch;
    }
    for (const auto& s : tbl.slots) {
        if (!s.active && (s.active_rows != 0u || !s.kv_pages.empty())) {
            return MultiReqCheckError::InvalidStorage;
        }
    }
    if (spec.mcu_wgps == 0u || spec.mcu_wgps >= spec.total_wgps || spec.max_coop_per_wgp == 0u) {
        return MultiReqCheckError::InvalidPartition;
    }
    if (spec.max_batch_rows == 0u || spec.max_batch_rows > kMultiReqMaxBatchRows) {
        return MultiReqCheckError::InvalidMaxBatchRows;
    }
    const uint64_t tot_rows = tbl.total_active_rows();
    if (tot_rows == 0u) {
        return MultiReqCheckError::ZeroActiveRows;
    }
    if (tot_rows > spec.max_batch_rows) {
        return MultiReqCheckError::TotalRowsExceedsLimit;
    }
    const uint32_t avail_wgps = spec.total_wgps - spec.mcu_wgps;
    const uint32_t avail_cus = avail_wgps * 2u;
    const uint64_t coop_cap =
        static_cast<uint64_t>(avail_wgps) * static_cast<uint64_t>(spec.max_coop_per_wgp);
    if (spec.worker_wgps_used > avail_wgps) {
        return MultiReqCheckError::WorkerWgpsExceedsPartition;
    }
    if (spec.worker_cus_used > avail_cus) {
        return MultiReqCheckError::WorkerCusExceedsPartition;
    }
    if (spec.worker_grid_blocks == 0u) {
        return MultiReqCheckError::ZeroWorkerGridBlocks;
    }
    if (spec.coop_launch && static_cast<uint64_t>(spec.worker_grid_blocks) > coop_cap) {
        return MultiReqCheckError::CoopGridExceedsWorkerCap;
    }
    if (spec.total_wgps > kMultiReqR9700TotalWgps ||
        spec.max_coop_per_wgp > kMultiReqR9700MaxCoopPerWgp ||
        spec.worker_wgps_used == 0u ||
        spec.worker_cus_used != spec.worker_wgps_used * 2u ||
        (spec.coop_launch &&
         static_cast<uint64_t>(spec.worker_grid_blocks) >
             static_cast<uint64_t>(spec.worker_wgps_used) * spec.max_coop_per_wgp)) {
        return MultiReqCheckError::InvalidWorkers;
    }
    for (std::size_t i = 0u; i < tbl.slots.size(); ++i) {
        if (tbl.slots[i].active &&
            !McuMultiReqSlotTable::check_slot_active_valid(
                tbl.slots[i], tbl.max_gdn_slots, tbl.max_kv_pages,
                tbl.max_output_slots, tbl.output_ring_cap)) {
            return MultiReqCheckError::SlotInvalidBounds;
        }
    }
    for (std::size_t i = 0u; i < tbl.slots.size(); ++i) {
        if (!tbl.slots[i].active) continue;
        for (std::size_t j = i + 1u; j < tbl.slots.size(); ++j) {
            if (!tbl.slots[j].active) continue;
            if (!McuMultiReqSlotTable::check_slots_disjoint(tbl.slots[i], tbl.slots[j])) {
                return MultiReqCheckError::SlotAliasingConflict;
            }
        }
    }
    return MultiReqCheckError::Ok;
}

inline std::string format_multireq_plan_json(const McuMultiReqPlanSpec& spec) {
    const auto& t = spec.table;
    std::string out;
    out.reserve(512u + t.slots.size() * 256u);
    out += "{\n";
    out += "  \"capacity\": " + std::to_string(t.capacity) + ",\n";
    out += "  \"output_ring_cap\": " + std::to_string(t.output_ring_cap) + ",\n";
    out += "  \"max_gdn_slots\": " + std::to_string(t.max_gdn_slots) + ",\n";
    out += "  \"max_kv_pages\": " + std::to_string(t.max_kv_pages) + ",\n";
    out += "  \"max_output_slots\": " + std::to_string(t.max_output_slots) + ",\n";
    out += "  \"active_mask\": " + std::to_string(t.active_mask) + ",\n";
    out += "  \"max_batch_rows\": " + std::to_string(spec.max_batch_rows) + ",\n";
    out += "  \"total_wgps\": " + std::to_string(spec.total_wgps) + ",\n";
    out += "  \"mcu_wgps\": " + std::to_string(spec.mcu_wgps) + ",\n";
    out += "  \"max_coop_per_wgp\": " + std::to_string(spec.max_coop_per_wgp) + ",\n";
    out += "  \"worker_wgps_used\": " + std::to_string(spec.worker_wgps_used) + ",\n";
    out += "  \"worker_cus_used\": " + std::to_string(spec.worker_cus_used) + ",\n";
    out += "  \"worker_grid_blocks\": " + std::to_string(spec.worker_grid_blocks) + ",\n";
    out += "  \"coop_launch\": ";
    out += spec.coop_launch ? "true,\n" : "false,\n";
    out += "  \"slots\": [\n";
    for (std::size_t i = 0u; i < t.slots.size(); ++i) {
        const auto& s = t.slots[i];
        out += "    {\n";
        out += "      \"active\": ";
        out += s.active ? "true,\n" : "false,\n";
        out += "      \"seq_id\": " + std::to_string(s.seq_id) + ",\n";
        out += "      \"gdn_state_slot\": " + std::to_string(s.gdn_state_slot) + ",\n";
        out += "      \"kv_write_page\": " + std::to_string(s.kv_write_page) + ",\n";
        out += "      \"kv_pages\": [";
        for (std::size_t p = 0u; p < s.kv_pages.size(); ++p) {
            if (p != 0u) out += ", ";
            out += std::to_string(s.kv_pages[p]);
        }
        out += "],\n";
        out += "      \"output_ring_slot\": " + std::to_string(s.output_ring_slot) + ",\n";
        out += "      \"output_ring_pos\": " + std::to_string(s.output_ring_pos) + ",\n";
        out += "      \"active_rows\": " + std::to_string(s.active_rows) + "\n";
        out += (i + 1u < t.slots.size()) ? "    },\n" : "    }\n";
    }
    out += "  ]\n";
    out += "}\n";
    return out;
}

#endif

}
