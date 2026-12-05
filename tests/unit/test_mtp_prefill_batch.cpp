#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/mtp/mtp_drafter.h>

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

}  // namespace

int main() {
    shelf::state::PagedSequenceState seq;
    seq.slot = 0u;
    seq.generation = 1u;
    seq.max_seq_len = 32768u;

    std::vector<shelf::runtime::ScheduledRequest> requests;
    const int32_t single_token = 42;
    const int32_t multi_tokens[4] = {10, 11, 12, 13};
    const shelf::runtime::SamplingConfig sampling{};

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

    if (g_fail != 0) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("mtp prefill batch ok\n");
    return 0;
}
