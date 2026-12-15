#include <shelf/runtime/gpu_mcu/execution/batch_mtp_abi.h>
#include <shelf/runtime/gpu_mcu/execution/shadow_ngram.h>
#include <shelf/runtime/gpu_mcu/infrastructure/aql.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void test_abi_layout() {
    check((sizeof(mcu::McuBatchMtpGdnAnchorState) % 64u) == 0u, "anchor 64-byte alignment");
    check((alignof(mcu::McuBatchMtpDraftArgs) % 16u) == 0u, "draft args 16-byte align");
    check((alignof(mcu::McuBatchMtpVerifyArgs) % 16u) == 0u, "verify args 16-byte align");
    check((alignof(mcu::McuBatchMtpHeadArgs) % 16u) == 0u, "head args 16-byte align");
    check((alignof(mcu::McuBatchMtpAcceptArgs) % 16u) == 0u, "accept args 16-byte align");
    check((alignof(mcu::McuBatchMtpAcceptOutput) % 64u) == 0u, "accept out 64-byte align");
    check(mcu::kBatchMtpMaxSlots == 16u, "max slots == 16");
    check(mcu::kBatchMtpMaxVerifyRows == 64u, "max verify rows == 64");
    check(mcu::kBatchMtpDraftScratchBytes == 16u * 1024u * 1024u, "draft scratch == 16 MiB");
}

void test_env_parsing() {
    check(!mcu::parse_batch_mtp_enabled(nullptr), "null env disabled");
    check(!mcu::parse_batch_mtp_enabled(""), "empty env disabled");
    check(!mcu::parse_batch_mtp_enabled("0"), "0 disabled");
    check(mcu::parse_batch_mtp_enabled("1"), "1 enabled");
    check(!mcu::parse_batch_mtp_enabled("2"), "only 1 enables batch MTP");
    check(!mcu::parse_batch_mtp_enabled("true"), "true disabled");

    check(mcu::kBatchMtpDefaultBurstRounds == 8u, "default burst rounds == 8");
    check(mcu::parse_batch_mtp_burst_rounds(nullptr) == 8u, "null burst default 8");
    check(mcu::parse_batch_mtp_burst_rounds("") == 8u, "empty burst default 8");
    check(mcu::parse_batch_mtp_burst_rounds("0") == 8u, "0 burst default 8");
    check(mcu::parse_batch_mtp_burst_rounds("1") == 1u, "burst 1");
    check(mcu::parse_batch_mtp_burst_rounds("4") == 4u, "burst 4");
    check(mcu::parse_batch_mtp_burst_rounds("8") == 8u, "burst 8");
    check(mcu::parse_batch_mtp_burst_rounds("16") == 16u, "burst 16");
    check(mcu::parse_batch_mtp_burst_rounds("99") == mcu::kBatchMtpMaxBurstRounds, "burst clamped to 16");
    check(mcu::parse_batch_mtp_burst_rounds("-1") == mcu::kBatchMtpDefaultBurstRounds, "negative burst");
    check(mcu::parse_batch_mtp_burst_rounds("abc") == mcu::kBatchMtpDefaultBurstRounds, "invalid burst default");

    check(mcu::parse_batch_mtp_ngram_override(nullptr) == -1, "null ngram override auto");
    check(mcu::parse_batch_mtp_ngram_override("") == -1, "empty ngram override auto");
    check(mcu::parse_batch_mtp_ngram_override("0") == 0, "0 ngram override off");
    check(mcu::parse_batch_mtp_ngram_override("1") == 1, "1 ngram override on");
}

void test_anchor_burst_contract() {
    check(mcu::batch_mtp_round_limit(UINT32_MAX, 1u, true) == 1u, "reject missing draft");
    check(mcu::batch_mtp_round_limit(8u, 2u, true) == 8u, "full burst 8 at drafts=1");
    check(mcu::batch_mtp_round_limit(8u, 3u, false) == 1u, "yield to pending prefill after one round");
    check(mcu::batch_mtp_round_limit(8u, 3u, true) == 8u, "full burst 8 at drafts=2");
    check(mcu::batch_mtp_round_limit(8u, 4u, true) == 8u, "full burst 8 at drafts=3");
    check(mcu::batch_mtp_round_limit(16u, 2u, true) == 16u, "full burst 16 at drafts=1");
    check(mcu::batch_mtp_round_limit(16u, 3u, true) == 10u, "bound burst by emitted capacity at drafts=2");
    check(mcu::batch_mtp_round_limit(16u, 4u, true) == 8u, "bound burst by emitted capacity at drafts=3");
    mcu::BatchMtpAnchorBurstContract c{};
    const uint32_t ids[4] = {2u, 5u, 7u, 11u};
    const uint32_t pos[4] = {100u, 200u, 300u, 400u};
    check(c.init(4u, ids, pos), "init valid");
    check(c.flushed && c.invariant_ok(), "flushed at round 0");
    check(c.cur_bank == 0u, "start bank 0");

    const uint32_t dup_ids[2] = {3u, 3u};
    const uint32_t dup_pos[2] = {10u, 20u};
    mcu::BatchMtpAnchorBurstContract bad{};
    check(!bad.init(2u, dup_ids, dup_pos), "duplicate slot rejected");

    const uint32_t comm0[4] = {3u, 1u, 2u, 3u};
    check(c.apply_round(comm0, 3u, true), "round 0 continue");
    check(!c.flushed && c.invariant_ok(), "round 0 leaves pending replay");
    check(c.cur_bank == 1u, "bank flipped to 1");
    check(c.slots[0].anchor_pos == 100u && c.slots[0].committed_pos == 103u, "slot 0 deferred");
    check(c.slots[1].anchor_pos == 200u && c.slots[1].committed_pos == 201u, "slot 1 deferred");

    const uint32_t comm1[4] = {2u, 3u, 1u, 2u};
    check(c.apply_round(comm1, 3u, true), "round 1 continue");
    check(!c.flushed && c.invariant_ok(), "round 1 invariant ok");
    check(c.cur_bank == 0u, "bank flipped back to 0");
    check(c.slots[0].anchor_pos == 103u && c.slots[0].committed_pos == 105u, "slot 0 replayed then deferred");
    check(c.slots[1].anchor_pos == 201u && c.slots[1].committed_pos == 204u, "slot 1 replayed then deferred");

    const uint32_t comm2[4] = {1u, 2u, 3u, 1u};
    check(c.apply_round(comm2, 3u, false), "round 2 stop");
    check(c.cur_bank == 0u, "bank held for flush");
    check(!c.flushed && c.invariant_ok(), "final round pending before flush");

    check(c.flush_burst(), "flush final ok");
    check(c.flushed && c.invariant_ok(), "flushed invariant ok");
    check(c.slots[0].anchor_pos == 106u && c.slots[0].committed_pos == 106u, "slot 0 flushed");
    check(c.slots[1].anchor_pos == 206u && c.slots[1].committed_pos == 206u, "slot 1 flushed");
    check(c.slots[2].anchor_pos == 306u && c.slots[2].committed_pos == 306u, "slot 2 flushed");
    check(c.slots[3].anchor_pos == 406u && c.slots[3].committed_pos == 406u, "slot 3 flushed");
}

void test_aql_kernarg_size_guard() {
    mcu::GpuAqlKernelMetadata meta{};
    meta.kernel_object = 0x12345678ull;
    meta.kernarg_segment_size = 264u;
    meta.private_segment_size = 0u;
    meta.static_group_segment_size = 12872u;

    alignas(64) std::array<unsigned char, 512> ka_buf{};
    mcu::GpuAqlDispatchDesc desc{};
    desc.kernel_object = meta.kernel_object;
    desc.global_work_items_x = 128u * 256u;
    desc.workgroup_size_x = 256u;
    desc.kernarg_address = ka_buf.data();

    check(!mcu::validate_aql_kernarg_buffer(meta, ka_buf.data(), 263u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, false).ok(),
          "reject 263B < 264B kernarg_segment_size");
    check(!mcu::prepare_and_build_aql_packet(meta, desc, mcu::kDefaultAqlPolicy, 263u, 8u,
                                             mcu::AqlHiddenArgsPolicy::Required, false).ok(),
          "prepare_and_build rejects undersized non-chained kernarg");

    check(!mcu::validate_aql_kernarg_buffer(meta, ka_buf.data(), 264u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject 264B < 416B for chained kernel");
    check(!mcu::validate_aql_kernarg_buffer(meta, ka_buf.data(), 415u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject 415B < 416B for chained kernel");
    check(mcu::validate_aql_kernarg_buffer(meta, ka_buf.data(), 416u, 8u,
                                           mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "accept 416B for chained kernel");

    mcu::GpuAqlKernelMetadata big_meta = meta;
    big_meta.kernarg_segment_size = 512u;
    check(!mcu::validate_aql_kernarg_buffer(big_meta, ka_buf.data(), 416u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject 416B when chained kernarg_segment_size=512");
    check(!mcu::validate_aql_kernarg_buffer(big_meta, ka_buf.data(), 511u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject 511B when chained kernarg_segment_size=512");
    check(!mcu::validate_aql_kernarg_buffer(big_meta, ka_buf.data(), 512u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject kernarg segment overlapping chain record");
    check(mcu::validate_aql_kernarg_buffer(big_meta, ka_buf.data(), 512u, 8u,
                                           mcu::AqlHiddenArgsPolicy::Required, false).ok(),
          "accept full non-chained 512B segment");
    check(!mcu::validate_aql_kernarg_buffer(meta, ka_buf.data() + 1u, 511u, 8u).ok(),
          "reject misaligned hidden arguments");
    check(!mcu::validate_aql_kernarg_buffer(meta, ka_buf.data(), 512u, 8u,
                                            static_cast<mcu::AqlHiddenArgsPolicy>(3u)).ok(),
          "reject unknown hidden argument policy");
    mcu::GpuMcuKernargRegion region{ka_buf.data(), 120u, 512u, 512u, 128u, 2u};
    check(region.remaining_slot_bytes(region.slot(0)) == 120u &&
          region.remaining_slot_bytes(region.slot(1) + 116u) == 4u &&
          region.remaining_slot_bytes(region.slot(0) + 120u) == 0u &&
          region.remaining_slot_bytes(ka_buf.data() + 256u) == 0u &&
          region.slot(2) == nullptr, "exclude adjacent slots and allocation padding");

    check(!mcu::validate_aql_kernarg_buffer(meta, nullptr, 512u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, false).ok(),
          "reject null kernarg pointer");
    mcu::GpuAqlKernelMetadata zero_meta = meta;
    zero_meta.kernel_object = 0u;
    check(!mcu::validate_aql_kernarg_buffer(zero_meta, ka_buf.data(), 512u, 8u,
                                            mcu::AqlHiddenArgsPolicy::IfFits, false).ok(),
          "reject zero kernel_object");
    check(!mcu::validate_aql_kernarg_buffer(meta, ka_buf.data(), 512u, 265u,
                                            mcu::AqlHiddenArgsPolicy::IfFits, false).ok(),
          "reject explicit_args > kernarg_segment_size");
    mcu::GpuAqlKernelMetadata tiny_meta = meta;
    tiny_meta.kernarg_segment_size = 16u;
    check(!mcu::validate_aql_kernarg_buffer(tiny_meta, ka_buf.data(), 512u, 8u,
                                            mcu::AqlHiddenArgsPolicy::Required, false).ok(),
          "reject Required hidden args when kernarg_segment_size=16");

    mcu::GpuAqlDispatchDesc bad_desc = desc;
    bad_desc.global_work_items_x = 0u;
    check(!mcu::prepare_and_build_aql_packet(meta, bad_desc, mcu::kDefaultAqlPolicy, 512u, 8u,
                                             mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject zero global_work_items_x");
    bad_desc = desc;
    bad_desc.workgroup_size_x = 0u;
    check(!mcu::prepare_and_build_aql_packet(meta, bad_desc, mcu::kDefaultAqlPolicy, 512u, 8u,
                                             mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject zero workgroup_size_x");
    bad_desc = desc;
    bad_desc.kernel_object = meta.kernel_object + 1u;
    check(!mcu::prepare_and_build_aql_packet(meta, bad_desc, mcu::kDefaultAqlPolicy, 512u, 8u,
                                             mcu::AqlHiddenArgsPolicy::Required, true).ok(),
          "reject mismatched kernel_object");

    ka_buf.fill(0u);
    auto ok_pkt = mcu::prepare_and_build_aql_packet(
        meta, desc, mcu::kDefaultAqlPolicy, 416u, 8u, mcu::AqlHiddenArgsPolicy::Required, true);
    check(ok_pkt.ok(), "valid chained 416B packet succeeds");
    uint32_t bc_x = 0u;
    uint16_t gs_x = 0u;
    std::memcpy(&bc_x, ka_buf.data() + mcu::aql_hidden_args_offset(8u) + mcu::kAqlHiddenBlockCountX,
                sizeof(bc_x));
    std::memcpy(&gs_x, ka_buf.data() + mcu::aql_hidden_args_offset(8u) + mcu::kAqlHiddenGroupSizeX,
                sizeof(gs_x));
    check(bc_x == 128u && gs_x == 256u, "prepare_and_build_aql_packet populates hidden args");
}

void test_shadow_ngram_shared_helpers() {
    std::vector<int32_t> ring(mcu::kMcuShadowNgramRingCap, 0);
    std::vector<uint32_t> b3(mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays, 0u);
    std::vector<uint32_t> b4(mcu::kMcuShadowNgramBuckets * mcu::kMcuShadowNgramWays, 0u);

    mcu::McuShadowNgramState ng{};
    ng.ring = ring.data();
    ng.buckets3 = b3.data();
    ng.buckets4 = b4.data();
    ng.enabled = 1u;

    const int32_t seq[] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40, 50, 60};
    for (int32_t t : seq) {
        mcu::shadow_ngram_ingest_token(ng.ring, ng.buckets3, ng.buckets4, ng.total_tokens, t);
    }
    check(ng.total_tokens == 16u, "shadow ngram ingested 16 tokens");

    const int32_t pending = 70;
    uint32_t cand_pos = 0u;
    uint32_t avail_fwd = 0u;
    const uint32_t mlen = mcu::shadow_ngram_match(&ng, &pending, 1u, cand_pos, avail_fwd);
    check(mlen == 7u && cand_pos == 6u && avail_fwd == 9u,
          "shadow ngram finds exact 7-token repeat with 9 forward tokens");
    check(ng.ring[(cand_pos + 1u) & mcu::kMcuShadowNgramRingMask] == 80 &&
          ng.ring[(cand_pos + 2u) & mcu::kMcuShadowNgramRingMask] == 90,
          "shadow ngram continuation tokens match");

    ng.last_used_ngram = 1u;
    mcu::shadow_ngram_update_outcome(&ng, 2u, 2u);
    check(ng.copy_streak == 1u && ng.copy_mode == 0u, "streak 1 keeps copy_mode off");
    ng.last_used_ngram = 1u;
    mcu::shadow_ngram_update_outcome(&ng, 2u, 2u);
    check(ng.copy_streak == 2u && ng.copy_mode == 1u && ng.fail_streak == 0u,
          "streak 2 enters copy_mode");
    ng.last_used_ngram = 2u;
    mcu::shadow_ngram_update_outcome(&ng, 1u, 2u);
    check(ng.copy_streak == 0u && ng.copy_mode == 0u && ng.fail_streak == 1u,
          "partial accept exits copy_mode and increments fail_streak");

    ng.pending_tokens[0] = 70;
    ng.pending_tokens[1] = 80;
    ng.pending_tokens[2] = 90;
    ng.pending_tokens[3] = 100;
    ng.pending_count = 7u;
    mcu::shadow_ngram_ingest_pending(&ng);
    check(ng.total_tokens == 20u && ng.pending_count == 0u,
          "shadow ngram ingest_pending clamps count to 4 and clears pending_count");
    mcu::shadow_ngram_ingest_pending(nullptr);

    mcu::McuShadowNgramState sat = ng;
    sat.total_tokens = 0xFFFFFFF0u;
    mcu::shadow_ngram_ingest_token(sat.ring, sat.buckets3, sat.buckets4, sat.total_tokens, 42);
    check(sat.total_tokens == 0xFFFFFFF0u, "shadow ngram saturates before 32-bit wrap");

    std::fill(ring.begin(), ring.end(), 0);
    std::fill(b3.begin(), b3.end(), 0u);
    std::fill(b4.begin(), b4.end(), 0u);
    ng.total_tokens = 0u;
    const int32_t early_pat[] = {5001, 5002, 5003, 5004, 5005, 5006};
    for (int32_t t : early_pat) {
        mcu::shadow_ngram_ingest_token(ng.ring, ng.buckets3, ng.buckets4, ng.total_tokens, t);
    }
    for (uint32_t i = 0u; i < mcu::kMcuShadowNgramRingCap + 128u; ++i) {
        mcu::shadow_ngram_ingest_token(
            ng.ring, ng.buckets3, ng.buckets4, ng.total_tokens, static_cast<int32_t>(10000u + i));
    }
    const int32_t recent_pat[] = {7001, 7002, 7003, 7004, 7005, 7006, 7007};
    for (int32_t t : recent_pat) {
        mcu::shadow_ngram_ingest_token(ng.ring, ng.buckets3, ng.buckets4, ng.total_tokens, t);
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        mcu::shadow_ngram_ingest_token(
            ng.ring, ng.buckets3, ng.buckets4, ng.total_tokens, recent_pat[i]);
    }
    uint32_t wrap_cand = 0u, wrap_avail = 0u;
    const int32_t probe_recent = 7005;
    const uint32_t wrap_len = mcu::shadow_ngram_match(&ng, &probe_recent, 1u, wrap_cand, wrap_avail);
    check(wrap_len == 5u && wrap_avail >= 2u &&
              ng.ring[(wrap_cand + 1u) & mcu::kMcuShadowNgramRingMask] == 7006 &&
              ng.ring[(wrap_cand + 2u) & mcu::kMcuShadowNgramRingMask] == 7007,
          "shadow ngram ring wrap matches recent pattern across 16K boundary");

    auto at_orig = [&](uint64_t idx) -> int32_t { return seq[idx]; };
    auto at_mut = [&](uint64_t idx) -> int32_t { return idx == 15u ? 999 : seq[idx]; };
    check(mcu::shadow_ngram_fingerprint(16u, at_orig) !=
          mcu::shadow_ngram_fingerprint(16u, at_mut),
          "shadow ngram fingerprint detects tail mutation");
}

}

int main() {
    test_abi_layout();
    test_env_parsing();
    test_anchor_burst_contract();
    test_aql_kernarg_size_guard();
    test_shadow_ngram_shared_helpers();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_gpu_mcu_batch_mtp_cpu FAILED (%d)\n", g_failed);
        return 1;
    }
    std::printf("test_gpu_mcu_batch_mtp_cpu PASSED\n");
    return 0;
}
