#pragma once

#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <span>
#include <unordered_map>

namespace shelf::runtime {

struct MirrorRankPools {
    int device;
    hipStream_t stream;
    SequenceSlotPool& sequences;
    GdnStatePool& recurrent;
    PagedKVPool& kv;
    TpBatchHook* child = nullptr;
    state::StatePoolSet* state_pools = nullptr;
};

struct SequenceMirrors {
    std::vector<PagedSequenceState> states;
    std::vector<bool> registered;
};

using SequenceMirrorMap = std::unordered_map<uint64_t, SequenceMirrors>;

Status register_sequence_mirrors(SequenceMirrorMap& mirrors, std::span<const MirrorRankPools> ranks,
                                 const PagedSequenceState& source);
Status release_sequence_mirrors(SequenceMirrorMap& mirrors, std::span<const MirrorRankPools> ranks,
                                const PagedSequenceState& source);

}
