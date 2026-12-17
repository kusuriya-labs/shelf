#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if !defined(SHELF_GPU_MCU_HSACO)
#include <sstream>
#include <string>
#endif

#if defined(__HIPCC__)
#define SHELF_IN_WGP_HD __host__ __device__
#define SHELF_IN_WGP_INLINE __host__ __device__ __forceinline__
#else
#define SHELF_IN_WGP_HD
#define SHELF_IN_WGP_INLINE inline
#endif

namespace shelf::runtime::gpu_mcu::sampling {

inline constexpr uint32_t kInWgpSamplingLdsBudgetBytes = 131072u;
inline constexpr uint32_t kInWgpHistoryTokenBytes = 4u;
inline constexpr uint32_t kInWgpPenaltyEntryBytes = 4u;
inline constexpr uint32_t kInWgpMaxPresencePenaltyMilli = 2000u;
inline constexpr uint32_t kInWgpDryPenaltyCapMilliLimit = 0x80000000u;
inline constexpr uint32_t kInWgpDfaInvalidState = 0xFFFFFFFFu;
inline constexpr uint16_t kInWgpDfaUnmappedClass = 0xFFFFu;
inline constexpr uint32_t kInWgpMaxSequenceBreakers = 32u;
inline constexpr uint32_t kInWgpDefaultHistoryRingLen = 4096u;
inline constexpr uint32_t kInWgpDefaultPenaltyTableEntries = 512u;
inline constexpr uint32_t kInWgpDefaultDfaMaxTableBytes = 32768u;
inline constexpr uint32_t kInWgpDefaultScratchBytes = 16384u;
inline constexpr uint32_t kInWgpLdsDryTableCap = 256u;

enum class InWgpSamplingError : uint32_t {
    Ok = 0u,
    InvalidLdsBudget = 1u,
    LdsUsageExceedsBudget = 2u,
    NonFinitePresencePenalty = 3u,
    PresencePenaltyOutOfRange = 4u,
    DryRequiresPositiveHistoryRing = 5u,
    NonFiniteDryPenalty = 6u,
    DryMaxMatchExceedsRing = 7u,
    DryPenaltyCapOverflow = 8u,
    UnsupportedConstraintsMustFailClosed = 9u,
    DfaRequiresHostFallback = 10u,
    NoExecutionPath = 11u,
    DisabledDfaPayload = 12u,
    DfaStorageTooSmall = 13u,
    DfaTableExceedsMaxBytes = 14u,
    DfaZeroStatesOrClasses = 15u,
    DfaStartStateOutOfBounds = 16u,
    DfaTransitionsLengthMismatch = 17u,
    DfaTransitionTargetOutOfBounds = 18u,
};

enum class InWgpSamplingFallbackReason : uint32_t {
    None = 0u,
    UnsupportedConstraints = 1u,
    DfaTableOverflow = 2u,
    DfaStateOutOfBounds = 3u,
    DfaDeadEnd = 4u,
    NoFiniteCandidate = 5u,
    InvalidPenaltyConfig = 6u,
    DryConfigOverflow = 7u,
    LdsBudgetExceeded = 8u,
    DryTableOverflow = 9u,
    IncompleteVocabulary = 10u,
    SamplingBudgetExceeded = 11u,
};

struct alignas(16) InWgpSamplingLdsLayout {
    uint32_t history_ring_len = kInWgpDefaultHistoryRingLen;
    uint32_t penalty_table_entries = kInWgpDefaultPenaltyTableEntries;
    uint32_t dfa_table_bytes = 0u;
    uint32_t scratch_bytes = kInWgpDefaultScratchBytes;
    uint32_t lds_budget_bytes = kInWgpSamplingLdsBudgetBytes;
    uint32_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
    uint32_t reserved2 = 0u;

    SHELF_IN_WGP_INLINE uint64_t history_bytes() const noexcept {
        return static_cast<uint64_t>(history_ring_len) * kInWgpHistoryTokenBytes;
    }

    SHELF_IN_WGP_INLINE uint64_t penalty_bytes() const noexcept {
        return static_cast<uint64_t>(penalty_table_entries) * kInWgpPenaltyEntryBytes;
    }

    SHELF_IN_WGP_INLINE uint64_t total_bytes_with_dfa(bool include_dfa) const noexcept {
        return history_bytes() + penalty_bytes() +
               (include_dfa ? static_cast<uint64_t>(dfa_table_bytes) : 0ull) +
               static_cast<uint64_t>(scratch_bytes);
    }

    SHELF_IN_WGP_INLINE bool fits(bool include_dfa) const noexcept {
        return lds_budget_bytes > 0u &&
               lds_budget_bytes <= kInWgpSamplingLdsBudgetBytes &&
               total_bytes_with_dfa(include_dfa) <= lds_budget_bytes;
    }

    SHELF_IN_WGP_INLINE uint64_t history_offset() const noexcept { return 0ull; }
    SHELF_IN_WGP_INLINE uint64_t penalty_offset() const noexcept { return history_bytes(); }
    SHELF_IN_WGP_INLINE uint64_t dfa_offset() const noexcept {
        return history_bytes() + penalty_bytes();
    }
    SHELF_IN_WGP_INLINE uint64_t scratch_offset(bool include_dfa) const noexcept {
        return dfa_offset() + (include_dfa ? static_cast<uint64_t>(dfa_table_bytes) : 0ull);
    }
};

struct alignas(16) InWgpPresenceConfig {
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint32_t penalty_last_n = 0u;
};

struct alignas(16) InWgpStochasticConfig {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
    uint64_t sample_index = 0u;
};

struct alignas(16) InWgpDryConfig {
    uint32_t enabled = 0u;
    float multiplier = 0.0f;
    float base = 1.75f;
    uint32_t allowed_length = 2u;
    uint32_t penalty_last_n = 0u;
    uint32_t max_match_len = 64u;
    uint32_t penalty_cap_milli = 10000u;
    uint32_t breaker_count = 0u;
    int32_t breakers[kInWgpMaxSequenceBreakers]{};
};

struct alignas(16) InWgpDfaDesc {
    uint32_t enabled = 0u;
    uint32_t num_states = 0u;
    uint32_t num_token_classes = 0u;
    uint32_t start_state = 0u;
    uint32_t max_table_bytes = kInWgpDefaultDfaMaxTableBytes;
    uint32_t actual_table_bytes = 0u;
    uint32_t vocab_size = 0u;
    uint32_t bounded_states = 0u;
    const uint32_t* transitions = nullptr;
    const uint16_t* token_to_class = nullptr;
    uint8_t min_tokens_to_accept[64]{};
    uint64_t transition_count = 0u;
};

struct alignas(64) InWgpSamplingState {
    InWgpSamplingLdsLayout layout{};
    InWgpPresenceConfig presence{};
    InWgpDryConfig dry{};
    InWgpDfaDesc dfa{};

    uint32_t unsupported_constraints = 0u;
    uint32_t host_fallback_enabled = 1u;
    uint32_t in_wgp_execution_allowed = 1u;
    uint32_t vocab_size = 0u;

    int32_t* history_ring = nullptr;
    uint32_t history_ring_len = 0u;
    uint32_t presence_bitset_words = 0u;
    uint64_t history_total_steps = 0u;
    uint32_t* presence_bitset = nullptr;

    uint64_t generation_limit = 0u;
    uint32_t trace_rows = 0u;
    float* cand_logits = nullptr;
    uint32_t max_rows = 16u;
    uint32_t max_unique = 128u;

    uint32_t dfa_current_state = 0u;
    uint32_t fallback_to_host = 0u;
    uint32_t fallback_reason = 0u;
    uint32_t fallback_row = 0u;

    uint32_t steps_executed = 0u;
    uint32_t dry_penalties_applied = 0u;
    uint32_t presence_penalties_applied = 0u;
    uint32_t dfa_transitions_taken = 0u;

    InWgpStochasticConfig stochastic{};
};

struct alignas(16) InWgpSamplingStepResult {
    int32_t token_id = -1;
    float best_logit = -INFINITY;
    uint32_t next_dfa_state = 0u;
    uint32_t fallback_to_host = 0u;
    uint32_t fallback_reason = 0u;
    uint32_t dry_applied = 0u;
    uint32_t presence_applied = 0u;
    uint32_t reserved0 = 0u;
};

SHELF_IN_WGP_INLINE bool in_wgp_is_finite_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return isfinite(v) != 0;
#else
    return std::isfinite(v);
#endif
}

SHELF_IN_WGP_INLINE bool in_wgp_is_neg_inf_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return isinf(v) != 0 && v < 0.0f;
#else
    return std::isinf(v) && v < 0.0f;
#endif
}

SHELF_IN_WGP_INLINE uint32_t in_wgp_penalty_abs_milli(float v) noexcept {
    if (!in_wgp_is_finite_f32(v)) return 0xFFFFFFFFu;
    const double scaled = (v < 0.0f ? -static_cast<double>(v) : static_cast<double>(v)) * 1000.0;
    if (scaled > 4000000000.0) return 0xFFFFFFFFu;
    const double shifted = scaled > 1e-9 ? (scaled - 1e-9) : 0.0;
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(ceil(shifted));
#else
    return static_cast<uint32_t>(std::ceil(shifted));
#endif
}

SHELF_IN_WGP_INLINE bool in_wgp_stochastic_config_valid(
    const InWgpStochasticConfig& cfg) noexcept {
    if (!in_wgp_is_finite_f32(cfg.temperature) || cfg.temperature < 0.0f) {
        return false;
    }
    if (cfg.temperature == 0.0f) {
        return true;
    }
    if (!in_wgp_is_finite_f32(cfg.top_p) || !(cfg.top_p > 0.0f) || cfg.top_p > 1.0f) {
        return false;
    }
    if (!in_wgp_is_finite_f32(cfg.min_p) || cfg.min_p < 0.0f || cfg.min_p > 1.0f) {
        return false;
    }
    return true;
}

SHELF_IN_WGP_INLINE bool in_wgp_has_any_constraint(const InWgpSamplingState& s) noexcept {
    return s.stochastic.temperature > 0.0f ||
           s.presence.presence_penalty != 0.0f ||
           s.presence.frequency_penalty != 0.0f ||
           s.presence.repetition_penalty != 1.0f ||
           (s.dry.enabled != 0u && s.dry.multiplier != 0.0f) ||
           s.dfa.enabled != 0u ||
           s.unsupported_constraints != 0u;
}

SHELF_IN_WGP_INLINE InWgpSamplingError validate_in_wgp_sampling_plan(
    const InWgpSamplingState& s) noexcept {
    const bool include_dfa = (s.dfa.enabled != 0u) && (s.in_wgp_execution_allowed != 0u);
    if (s.layout.lds_budget_bytes == 0u ||
        s.layout.lds_budget_bytes > kInWgpSamplingLdsBudgetBytes) {
        return InWgpSamplingError::InvalidLdsBudget;
    }
    if (s.layout.total_bytes_with_dfa(include_dfa) > s.layout.lds_budget_bytes) {
        return InWgpSamplingError::LdsUsageExceedsBudget;
    }
    if (!in_wgp_is_finite_f32(s.presence.presence_penalty) ||
        !in_wgp_is_finite_f32(s.presence.frequency_penalty) ||
        !in_wgp_is_finite_f32(s.presence.repetition_penalty) ||
        s.presence.repetition_penalty <= 0.0f ||
        s.presence.repetition_penalty > 10.0f) {
        return InWgpSamplingError::NonFinitePresencePenalty;
    }
    if (in_wgp_penalty_abs_milli(s.presence.presence_penalty) > kInWgpMaxPresencePenaltyMilli ||
        in_wgp_penalty_abs_milli(s.presence.frequency_penalty) > kInWgpMaxPresencePenaltyMilli) {
        return InWgpSamplingError::PresencePenaltyOutOfRange;
    }
    if (s.dry.enabled != 0u) {
        if (s.layout.history_ring_len == 0u || s.layout.penalty_table_entries == 0u) {
            return InWgpSamplingError::DryRequiresPositiveHistoryRing;
        }
        if (!in_wgp_is_finite_f32(s.dry.multiplier) || s.dry.multiplier < 0.0f ||
            !in_wgp_is_finite_f32(s.dry.base) || s.dry.base < 1.0f ||
            s.dry.breaker_count > kInWgpMaxSequenceBreakers || s.dry.allowed_length < 2u ||
            s.dry.allowed_length > s.dry.max_match_len) {
            return InWgpSamplingError::NonFiniteDryPenalty;
        }
        if (s.dry.max_match_len > s.layout.history_ring_len) {
            return InWgpSamplingError::DryMaxMatchExceedsRing;
        }
        if (s.dry.penalty_cap_milli >= kInWgpDryPenaltyCapMilliLimit) {
            return InWgpSamplingError::DryPenaltyCapOverflow;
        }
    }
    if (s.unsupported_constraints != 0u &&
        (s.host_fallback_enabled == 0u || s.in_wgp_execution_allowed != 0u)) {
        return InWgpSamplingError::UnsupportedConstraintsMustFailClosed;
    }
    if (s.dfa.enabled != 0u && s.host_fallback_enabled == 0u) {
        return InWgpSamplingError::DfaRequiresHostFallback;
    }
    if (s.host_fallback_enabled == 0u && s.in_wgp_execution_allowed == 0u) {
        return InWgpSamplingError::NoExecutionPath;
    }
    if (s.dfa.enabled == 0u) {
        if (s.dfa.num_states != 0u || s.dfa.num_token_classes != 0u ||
            s.dfa.start_state != 0u || s.dfa.actual_table_bytes != 0u ||
            s.dfa.transitions != nullptr || s.dfa.transition_count != 0u) {
            return InWgpSamplingError::DisabledDfaPayload;
        }
        return InWgpSamplingError::Ok;
    }
    if (s.dfa.num_states == 0u || s.dfa.num_token_classes == 0u) {
        return InWgpSamplingError::DfaZeroStatesOrClasses;
    }
    if (s.dfa.start_state >= s.dfa.num_states) {
        return InWgpSamplingError::DfaStartStateOutOfBounds;
    }
    if (s.in_wgp_execution_allowed != 0u && s.dfa.actual_table_bytes > s.dfa.max_table_bytes) {
        return InWgpSamplingError::DfaTableExceedsMaxBytes;
    }
    const uint64_t expected_len =
        static_cast<uint64_t>(s.dfa.num_states) * static_cast<uint64_t>(s.dfa.num_token_classes);
    if (s.dfa.transitions == nullptr || s.dfa.transition_count != expected_len) {
        return InWgpSamplingError::DfaTransitionsLengthMismatch;
    }
    if (expected_len > s.dfa.actual_table_bytes / 4u ||
        (include_dfa && s.layout.dfa_table_bytes != s.dfa.actual_table_bytes)) {
        return InWgpSamplingError::DfaStorageTooSmall;
    }
    for (uint64_t i = 0ull; i < expected_len; ++i) {
        const uint32_t nxt = s.dfa.transitions[i];
        if (nxt != kInWgpDfaInvalidState && nxt >= s.dfa.num_states) {
            return InWgpSamplingError::DfaTransitionTargetOutOfBounds;
        }
    }
    return InWgpSamplingError::Ok;
}

#if !defined(SHELF_GPU_MCU_HSACO)
inline std::string format_in_wgp_sampling_plan_json(const InWgpSamplingState& s) {
    std::ostringstream os;
    const bool presence_fin = in_wgp_is_finite_f32(s.presence.presence_penalty);
    const uint32_t presence_abs_milli =
        presence_fin ? in_wgp_penalty_abs_milli(s.presence.presence_penalty) : 0u;
    const bool dry_fin = in_wgp_is_finite_f32(s.dry.multiplier) && s.dry.multiplier >= 0.0f &&
                         in_wgp_is_finite_f32(s.dry.base) && s.dry.base >= 1.0f;
    os << "{\n";
    os << "  \"lds_budget_bytes\": " << s.layout.lds_budget_bytes << ",\n";
    os << "  \"history_ring_len\": " << s.layout.history_ring_len << ",\n";
    os << "  \"penalty_table_entries\": " << s.layout.penalty_table_entries << ",\n";
    os << "  \"scratch_bytes\": " << s.layout.scratch_bytes << ",\n";
    os << "  \"presence_penalty_finite\": " << (presence_fin ? "true" : "false") << ",\n";
    os << "  \"presence_penalty_abs_milli\": " << presence_abs_milli << ",\n";
    os << "  \"dry_enabled\": " << (s.dry.enabled != 0u ? "true" : "false") << ",\n";
    os << "  \"dry_penalty_finite\": " << (dry_fin ? "true" : "false") << ",\n";
    os << "  \"dry_max_match_len\": " << s.dry.max_match_len << ",\n";
    os << "  \"dry_penalty_cap_milli\": " << s.dry.penalty_cap_milli << ",\n";
    os << "  \"dfa_enabled\": " << (s.dfa.enabled != 0u ? "true" : "false") << ",\n";
    os << "  \"dfa_num_states\": " << s.dfa.num_states << ",\n";
    os << "  \"dfa_num_token_classes\": " << s.dfa.num_token_classes << ",\n";
    os << "  \"dfa_start_state\": " << s.dfa.start_state << ",\n";
    os << "  \"dfa_max_table_bytes\": " << s.dfa.max_table_bytes << ",\n";
    os << "  \"dfa_table_bytes\": " << s.dfa.actual_table_bytes << ",\n";
    os << "  \"dfa_transitions\": [";
    if (s.dfa.enabled != 0u && s.dfa.transitions != nullptr &&
        s.dfa.transition_count == static_cast<uint64_t>(s.dfa.num_states) * s.dfa.num_token_classes &&
        s.dfa.transition_count <= s.dfa.actual_table_bytes / 4u) {
        const uint64_t total =
            static_cast<uint64_t>(s.dfa.num_states) * static_cast<uint64_t>(s.dfa.num_token_classes);
        for (uint64_t i = 0ull; i < total; ++i) {
            if (i > 0ull) os << ", ";
            const uint32_t v = s.dfa.transitions[i];
            if (v == kInWgpDfaInvalidState) {
                os << "null";
            } else {
                os << v;
            }
        }
    }
    os << "],\n";
    os << "  \"unsupported_constraints\": "
       << (s.unsupported_constraints != 0u ? "true" : "false") << ",\n";
    os << "  \"host_fallback_enabled\": "
       << (s.host_fallback_enabled != 0u ? "true" : "false") << ",\n";
    os << "  \"in_wgp_execution_allowed\": "
       << (s.in_wgp_execution_allowed != 0u ? "true" : "false") << "\n";
    os << "}\n";
    return os.str();
}
#endif

}
