#pragma once

#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/runtime/executor.h>

#include <cstdint>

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
