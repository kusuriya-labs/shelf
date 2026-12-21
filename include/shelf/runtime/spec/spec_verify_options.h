#pragma once

#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/runtime/executor.h>

#include <cstdint>
#include <shelf/core/status.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
namespace shelf {
namespace runtime {

// The device views every speculative path hands to the Target Executor for one rank.
// MTP, DFlash2 (single and batch) and N-gram verify all assemble the same
// gdn_spec_history / gdn_compact / qsa_spec_history / ple_conv_history quartet from a
// per-rank state; only the capture row count and the deferral policy differ. Keeping the
// field-by-field copy in one place stops the four call sites from drifting.
struct SpecVerifyStateView {
    ::shelf::execution::GdnSpecHistoryDeviceView gdn_history{};
    ::shelf::execution::GdnCompactLogDeviceView gdn_compact{};
    ::shelf::execution::QsaSpecHistoryDeviceView qsa_history{};
    ::shelf::execution::PleConvSpecHistoryDeviceView ple_history{};
};

inline std::uint32_t spec_pages_for_tokens(std::uint32_t tokens,
                                            std::uint32_t page_tokens) noexcept {
    return page_tokens == 0u ? 0u : (tokens + page_tokens - 1u) / page_tokens;
}

// Trims the KV append of a sequence back to the pages its committed position needs. Every
// speculative path calls this after advancing (or not advancing) `position`; keeping the
// ceil-div and the rollback together stops the callers from disagreeing on the page count.
// The Looped / think state is committed at the winning verify row: the accepted tree row
// when the verify ran as a tree, otherwise the linear accepted index, offset by the
// batch's first row on a batched verify.
inline std::uint32_t spec_loop_think_row(const DFlash2TreeWalk& walk, std::uint32_t accepted,
                                         bool tree, std::uint32_t row_begin = 0u) noexcept {
    return row_begin + (tree ? walk.rows[accepted] : accepted);
}

inline Status spec_trim_kv_to_position(::shelf::state::PagedSequenceState& sequence,
                                       std::uint32_t page_tokens,
                                       hipStream_t stream) {
    if (page_tokens == 0u) {
        return Status::invalid_state("spec_trim_kv_to_position page_tokens is zero",
                                     __FILE__, __LINE__);
    }
    const std::uint32_t required = spec_pages_for_tokens(sequence.position, page_tokens);
    return ::shelf::state::rollback_sequence_append(sequence, required, stream);
}

// The compact-log view is a plain 3-pointer + 3-stride descriptor. MTP, DFlash2 single,
// DFlash2 batch and N-gram each hold those fields in their own per-rank state struct, so a
// single constructor keeps the nine assembly sites from drifting.
inline ::shelf::execution::GdnCompactLogDeviceView make_gdn_compact_view(
    float* delta, float* k, float* a, std::uint64_t delta_layer_stride,
    std::uint64_t k_layer_stride, std::uint64_t a_layer_stride,
    std::uint32_t defer_state_store = 0u, std::uint32_t force_tree_chunk = 0u) {
    ::shelf::execution::GdnCompactLogDeviceView view;
    view.delta = delta;
    view.k = k;
    view.a = a;
    view.delta_layer_stride = delta_layer_stride;
    view.k_layer_stride = k_layer_stride;
    view.a_layer_stride = a_layer_stride;
    view.defer_state_store = defer_state_store;
    view.force_tree_chunk = force_tree_chunk;
    return view;
}

inline ExecuteBatchOptions make_verify_options(const SpecVerifyStateView& view,
                                               bool use_verify_graph) {
    ExecuteBatchOptions options;
    options.gdn_spec_history = view.gdn_history;
    options.gdn_compact = view.gdn_compact;
    options.qsa_spec_history = view.qsa_history;
    options.ple_conv_history = view.ple_history;
    options.use_verify_graph = use_verify_graph;
    return options;
}

}  // namespace runtime
}  // namespace shelf
