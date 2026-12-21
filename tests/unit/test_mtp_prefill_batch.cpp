#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/tp/tp_batch_hook.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

struct RecordingTpHook final : shelf::runtime::TpBatchHook {
    std::size_t aux_ranks = 0u;
    bool all_options_matched = false;
    shelf::runtime::ExecuteBatchOptions expected{};

    shelf::Status on_sequence_created(const shelf::state::PagedSequenceState&) override {
        return shelf::Status::make_ok();
    }
    shelf::Status on_sequence_released(const shelf::state::PagedSequenceState&) override {
        return shelf::Status::make_ok();
    }
    shelf::Result<shelf::runtime::BatchExecutionOutput> on_execute(
        const shelf::scheduling::ScheduledBatch&) override {
        return shelf::runtime::BatchExecutionOutput{};
    }
    shelf::Result<shelf::runtime::BatchExecutionOutput> on_execute(
        const shelf::scheduling::ScheduledBatch&,
        const shelf::runtime::ExecuteBatchOptions*) override {
        return shelf::runtime::BatchExecutionOutput{};
    }
    shelf::Result<shelf::runtime::BatchExecutionOutput> on_execute_aux(
        const shelf::scheduling::ScheduledBatch&,
        std::span<const shelf::runtime::TpAuxRank> ranks,
        const shelf::runtime::ExecuteBatchOptions* per_rank) override {
        aux_ranks = ranks.size();
        all_options_matched = (per_rank != nullptr && ranks.size() >= 2u);
        for (std::size_t r = 0u; r < ranks.size() && per_rank != nullptr; ++r) {
            if (per_rank[r].use_verify_graph != expected.use_verify_graph ||
                per_rank[r].mask_all_ones != expected.mask_all_ones) {
                all_options_matched = false;
            }
        }
        return shelf::runtime::BatchExecutionOutput{};
    }
};

}  // namespace

int main() {
    {
        shelf::runtime::PrefixCacheConfig config;
        shelf::runtime::PrefixHit hit;
        hit.match_tokens = 48u;
        check(hit.junction_position(config, 0u, 145u) == 0u, "junction too short");
        hit.match_tokens = 64u;
        check(hit.junction_position(config, 32u, 145u) == 64u, "junction at minimum length");
        check(hit.junction_position(config, 64u, 145u) == 0u, "junction already restored");
        check(hit.junction_position(config, 0u, 64u) == 0u, "junction at input end");
        config.strategy = shelf::runtime::PrefixCacheStrategy::Slot;
        check(hit.junction_position(config, 0u, 145u) == 0u, "slot has no junction");
    }
    {
        shelf::runtime::mtp::MtpSnapshotCache cache;
        auto save = [&](uint64_t key, uint32_t capacity, uint32_t position = 0u) {
            shelf::runtime::mtp::MtpDraftSnapshot snapshot;
            snapshot.key = key;
            snapshot.prefix_position = position;
            cache.store(std::move(snapshot), capacity);
        };
        save(1u, 0u);
        check(cache.size() == 0u, "zero snapshot capacity");
        for (uint64_t key = 1u; key <= 20u; ++key) save(key, 20u);
        check(cache.size() == 20u && cache.lookup(1u) != nullptr, "configured snapshot capacity");
        save(21u, 20u);
        check(cache.lookup(2u) == nullptr && cache.lookup(1u) != nullptr, "hit preserves snapshot");
        save(3u, 20u, 80u);
        save(22u, 20u);
        const auto* updated = cache.lookup(3u);
        check(cache.lookup(4u) == nullptr && updated != nullptr && updated->prefix_position == 80u,
              "overwrite refreshes snapshot");
    }

    {
        shelf::runtime::mtp::MtpSnapshotCache cache;
        shelf::runtime::mtp::MtpDraftSnapshot snap;
        snap.prefix_position = snap.mtp_position = 16u;
        snap.suffix_token = 77;
        check(snap.matches(16u, 77) && !snap.matches(16u, 78) && !snap.matches(32u, 77),
              "a completed draft row depends on the first suffix token");
        snap.mtp_position = snap.last_position = 15u;
        check(!snap.matches(16u, 77), "missing hidden row cannot be seeded");
        snap.last_tokens = {42};
        snap.hidden.resize(4u);
        check(snap.matches(16u, 78), "a saved hidden row permits a different suffix");
        snap.needs_block_align = true;
        check(!snap.matches(16u, 78), "reject a draft KV gap");
        snap.key = 1u;
        cache.store(snap, 256u, 16u);
        snap.key = 2u;
        cache.store(snap, 256u, 16u);
        snap.ring_k = {{1, 2, 3, 4}};
        cache.store(snap, 256u, 16u);
        check(cache.size() == 1u && cache.lookup(1u) == nullptr && cache.lookup(2u),
              "overwrite charges actual ring and hidden bytes");
        snap.key = 3u;
        snap.ring_v = {{5, 6, 7, 8, 9}};
        cache.store(snap, 256u, 16u);
        check(cache.size() == 1u && cache.lookup(3u) == nullptr,
              "an oversized snapshot preserves smaller entries");
    }

    using shelf::runtime::mtp::mtp_prefill_chunk_end;
    check(mtp_prefill_chunk_end(0u, 145u, 256u, 144u, 80u) == 80u, "junction before tail");
    check(mtp_prefill_chunk_end(80u, 145u, 256u, 144u, 80u) == 144u, "tail after junction");
    check(mtp_prefill_chunk_end(144u, 145u, 256u, 144u, 144u) == 145u, "final suffix");
    check(mtp_prefill_chunk_end(64u, 145u, 32u, 144u, 0u) == 96u, "ordinary chunk");
    check(mtp_prefill_chunk_end(64u, 145u, 256u, 144u, 144u) == 144u, "coincident boundaries");
    check(mtp_prefill_chunk_end(0u, 145u, 256u, 144u, 0u, 96u) == 96u, "hint before tail");
    check(mtp_prefill_chunk_end(96u, 145u, 256u, 144u, 0u, 96u) == 144u, "tail after hint");
    check(mtp_prefill_chunk_end(0u, 145u, 256u, 144u, 112u, 80u) == 80u, "hint before junction");
    check(mtp_prefill_chunk_end(80u, 145u, 256u, 144u, 112u, 80u) == 112u, "junction after hint");

    shelf::state::PagedSequenceState seq;
    seq.slot = 0u;
    seq.generation = 1u;
    seq.max_seq_len = 32768u;

    std::vector<shelf::scheduling::ScheduledRequest> requests;
    const int32_t single_token = 42;
    const int32_t multi_tokens[4] = {10, 11, 12, 13};
    const shelf::scheduling::SamplingConfig sampling{};

    seq.position = 16384u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, &single_token, 1u, 16384u, 1u, true, true,
            shelf::runtime::ExecutionClass::PREFILL, false, &sampling, 0u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "prefill 1-token tail validates: " + st.message());
        check(batch.num_requests == 1u, "prefill 1-token tail num_requests");
        check(batch.num_tokens == 1u, "prefill 1-token tail num_tokens");
        check(batch.num_prefill_requests == 1u, "prefill 1-token tail num_prefill_requests");
        check(batch.num_decode_requests == 0u, "prefill 1-token tail num_decode_requests");
        check(batch.num_verify_requests == 0u, "prefill 1-token tail num_verify_requests");
        check(!batch.speculative_verify, "prefill 1-token tail speculative_verify");
        check(requests.size() == 1u &&
                  requests[0].execution_class == shelf::runtime::ExecutionClass::PREFILL,
              "prefill 1-token tail execution_class");
    }

    {
        auto full_seq = shelf::state::PagedSequenceState{};
        full_seq.slot = 0u;
        full_seq.generation = 1u;
        full_seq.max_seq_len = UINT32_MAX;
        full_seq.position = UINT32_MAX;
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            full_seq, requests, &single_token, 1u, full_seq.position, 1u, true, true,
            shelf::runtime::ExecutionClass::DECODE, false, &sampling, 0u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.code() == shelf::Status::Code::invalid_argument,
              "可視長が 32 ビットに収まらない要求を拒否する");
    }

    seq.position = 0u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, &single_token, 1u, 0u, 1u, true, true,
            shelf::runtime::ExecutionClass::PREFILL, false, &sampling, 0u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "prefill 1-token prompt validates: " + st.message());
        check(batch.num_prefill_requests == 1u, "prefill 1-token prompt count");
    }

    seq.position = 15u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, &single_token, 1u, 15u, 1u, false, false,
            shelf::runtime::ExecutionClass::PREFILL, false, nullptr, 0u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "prefill 1-token intermediate chunk validates: " + st.message());
        check(batch.num_prefill_requests == 1u, "prefill 1-token intermediate count");
        check(!requests[0].compute_logits && !requests[0].sample,
              "prefill 1-token intermediate logits/sample false");
    }

    seq.position = 16384u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, multi_tokens, 4u, 16384u, 1u, true, true,
            shelf::runtime::ExecutionClass::PREFILL, false, &sampling, 0u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "prefill multi-token validates: " + st.message());
        check(batch.num_prefill_requests == 1u, "prefill multi-token count");
    }

    seq.position = 16385u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, &single_token, 1u, 16385u, 1u, true, true,
            shelf::runtime::ExecutionClass::DECODE, false, &sampling, 1u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "decode 1-token validates: " + st.message());
        check(batch.num_decode_requests == 1u, "decode 1-token count");
        check(batch.num_prefill_requests == 0u, "decode 1-token prefill count");
        check(batch.num_verify_requests == 0u, "decode 1-token verify count");
    }

    seq.position = 16385u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, multi_tokens, 3u, 16385u, 3u, true, true,
            shelf::runtime::ExecutionClass::SPEC_VERIFY, true, &sampling, 1u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "spec_verify multi-token validates: " + st.message());
        check(batch.num_verify_requests == 1u, "spec_verify multi-token count");
        check(batch.speculative_verify, "spec_verify flag");
    }

    seq.position = 16385u;
    {
        const auto batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, &single_token, 1u, 16385u, 1u, true, true,
            shelf::runtime::ExecutionClass::SPEC_VERIFY, true, &sampling, 1u);
        const auto st = shelf::scheduling::validate_scheduled_batch(batch, 512u, 4u);
        check(st.ok(), "spec_verify 1-token validates: " + st.message());
        check(batch.num_verify_requests == 1u, "spec_verify 1-token count");
    }

    {
        const auto dev_batch = shelf::runtime::detail::make_single_request_batch(
            seq, requests, &single_token, 1u, 16385u, 1u, true, true,
            shelf::runtime::ExecutionClass::DECODE, false, nullptr, 0u,
            shelf::scheduling::TokenIdsLocation::Device);
        check(dev_batch.token_ids_location == shelf::scheduling::TokenIdsLocation::Device,
              "device token_ids_location preserved");

        RecordingTpHook hook;
        hook.expected.use_verify_graph = true;
        hook.expected.mask_all_ones = true;
        std::vector<shelf::runtime::TpAuxRank> aux(3u);
        aux[0].sequences.push_back(&seq);
        aux[1].sequences.push_back(&seq);
        aux[2].sequences.push_back(&seq);
        const auto res = shelf::runtime::detail::execute_aux_ranks(
            hook, dev_batch, aux, hook.expected);
        check(res.ok() && hook.aux_ranks == 3u && hook.all_options_matched,
              "execute_aux_ranks supplies per_rank[0..aux.size()-1]");
    }

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mtp prefill batch ok\n");
    return 0;
}
