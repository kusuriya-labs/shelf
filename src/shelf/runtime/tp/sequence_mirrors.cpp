#include <shelf/runtime/tp/sequence_mirrors.h>
#include <shelf/core/gpu/scoped_device.h>

namespace shelf::runtime {

Status release_sequence_mirrors(SequenceMirrorMap& mirrors, std::span<const MirrorRankPools> ranks,
                                const PagedSequenceState& source) {
    auto it = mirrors.find(request_handle_key(source.request_handle()));
    if (it == mirrors.end())
        return Status::invalid_state("mirror sequence not found", __FILE__, __LINE__);
    auto& mirror = it->second;
    auto first = Status::make_ok();
    for (std::size_t n = mirror.states.size() + 1; n > 0; --n) {
        const auto r = n - 1;
        const auto& rank = ranks[r];
        auto* owned = r ? &mirror.states[r - 1] : nullptr;
        if ((!owned || !owned->is_allocated()) && !mirror.registered[r]) continue;
        auto scope = gpu::ScopedDevice::create(rank.device);
        auto st = scope.ok() ? Status::make_ok() : scope.status();
        if (st.ok() && mirror.registered[r]) {
            st = rank.child->on_sequence_released(owned ? *owned : source);
            if (st.ok()) mirror.registered[r] = false;
        }
        if (st.ok() && owned && owned->is_allocated())
            st = release_paged_sequence_state(*owned, rank.stream);
        if (!st.ok() && first.ok()) first = st;
    }
    if (first.ok()) mirrors.erase(it);
    return first;
}

Status register_sequence_mirrors(SequenceMirrorMap& mirrors, std::span<const MirrorRankPools> ranks,
                                 const PagedSequenceState& source) {
    if (ranks.empty()) return Status::invalid_argument("no mirror ranks", __FILE__, __LINE__);
    auto [it, inserted] = mirrors.try_emplace(request_handle_key(source.request_handle()));
    if (!inserted) return Status::invalid_state("mirror sequence already exists", __FILE__, __LINE__);
    auto& mirror = it->second;
    mirror.states.reserve(ranks.size() - 1);
    mirror.registered.resize(ranks.size(), false);
    const auto rollback = [&](Status cause) {
        auto cleanup = release_sequence_mirrors(mirrors, ranks, source);
        return cleanup.ok() ? cause : cleanup;
    };
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        const auto& rank = ranks[r];
        if (r == 0 && !rank.child) continue;
        auto scope = gpu::ScopedDevice::create(rank.device);
        if (!scope.ok()) return rollback(scope.status());
        const auto* local = &source;
        if (r > 0) {
            auto state = (rank.state_pools != nullptr && !rank.state_pools->empty())
                ? create_paged_sequence_state(rank.sequences, *rank.state_pools, rank.kv,
                                              source.max_seq_len, rank.stream)
                : create_paged_sequence_state(rank.sequences, rank.recurrent, rank.kv,
                                              source.max_seq_len, rank.stream);
            if (!state.ok()) return rollback(state.status());
            auto& replica = mirror.states.emplace_back(state.release());
            replica.mrope_delta = source.mrope_delta;
            replica.has_multimodal = source.has_multimodal;
            local = &replica;
        }
        if (rank.child) {
            auto st = rank.child->on_sequence_created(*local);
            mirror.registered[r] = st.ok() || rank.child->has_sequence_registration(*local);
            if (!st.ok()) return rollback(st);
        }
    }
    return Status::make_ok();
}

}
