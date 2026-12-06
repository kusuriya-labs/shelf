#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/gdn_state.h>
#include <cstdint>

namespace shelf {
namespace execution {

struct GdnSpecHistoryDeviceView {
    bf16_t* conv_history = nullptr;
    ::shelf::state::GdnStateScalar* recurrent_history = nullptr;
    // Optional tree-only mask: save recurrent state only at marked rows.
    const uint32_t* recurrent_capture_mask = nullptr;

    uint32_t capture_rows = 0u;

    uint64_t conv_row_stride = 0u;
    uint64_t recurrent_row_stride = 0u;
    bool operator==(const GdnSpecHistoryDeviceView&) const noexcept = default;

};

struct GdnCompactLogDeviceView {
    float* delta = nullptr;
    float* k = nullptr;
    float* a = nullptr;

    uint64_t delta_layer_stride = 0u;
    uint64_t k_layer_stride = 0u;
    uint64_t a_layer_stride = 0u;

    // Verify leaves the live recurrent state untouched; the accepted prefix is
    // replayed from this log afterwards (commit_gdn_compact_log).
    uint32_t defer_state_store = 0u;
    uint32_t force_tree_chunk = 0u;
    bool operator==(const GdnCompactLogDeviceView&) const noexcept = default;

};

struct QsaSpecHistoryDeviceView {
    bf16_t* partial = nullptr;
    uint32_t* counts = nullptr;
    bf16_t* key_journal = nullptr;

    uint32_t rows = 0u;

    uint64_t partial_state_stride = 0u;
    uint64_t count_state_stride = 0u;
    uint64_t journal_state_stride = 0u;
    bool operator==(const QsaSpecHistoryDeviceView&) const noexcept = default;

};

struct QsaSpecReplayDeviceView {
    const int32_t* row_map = nullptr;
    const uint32_t* positions = nullptr;
    uint32_t rows = 0u;
    uint32_t slot = 0u;
    bool operator==(const QsaSpecReplayDeviceView&) const noexcept = default;

};

struct PleConvSpecHistoryDeviceView {
    bf16_t* store = nullptr;

    uint32_t rows = 0u;

    uint64_t state_stride = 0u;
    bool operator==(const PleConvSpecHistoryDeviceView&) const noexcept = default;

};

struct SpecDecodeContext {
    QsaSpecReplayDeviceView qsa_replay{};
    const uint32_t* tree_anc_offsets = nullptr;
    const uint32_t* tree_anc_positions = nullptr;
    uint32_t tree_committed_end = 0;
    const uint32_t* tree_committed_end_rows = nullptr;
    const int32_t* tree_row_parent = nullptr;

    uint32_t min_visible_tokens = 0;
    uint32_t max_visible_tokens = 0;

    GdnSpecHistoryDeviceView gdn_spec_history{};
    GdnCompactLogDeviceView gdn_compact{};

    QsaSpecHistoryDeviceView qsa_spec_history{};
    PleConvSpecHistoryDeviceView ple_conv_history{};
};

}
}
