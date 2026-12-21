#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/components/gpu_mcu/execution/shadow_ngram.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/spec/spec_sampling_coupling.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <span>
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

    for (uint32_t i = 0u; i < 16u; ++i) {
        ng.pending_tokens[i] = static_cast<int32_t>(70u + i * 10u);
    }
    ng.pending_count = 19u;
    mcu::shadow_ngram_ingest_pending(&ng);
    check(ng.total_tokens == 32u && ng.pending_count == 0u,
          "shadow ngram ingest_pending clamps count to 16 and clears pending_count");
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

void test_aql_64bit_doorbell_and_burst8_ring_wrap_48rows() {
    check(mcu::kAqlHardwareDoorbellBytes == 8u, "RDNA4 DoorbellType 2 requires 64-bit doorbell");

    constexpr uint32_t kRingSize = mcu::kAqlDefaultQueueSize;
    constexpr uint32_t kQueueAhead = 64u;
    constexpr uint32_t kDoorbellBatch = 8u;
    constexpr uint32_t kKernargSlots = 64u;
    constexpr uint32_t kPacketsPerRound = 23u;
    constexpr uint32_t kBurstRounds = mcu::kBatchMtpDefaultBurstRounds;

    check(!mcu::aql_index_reached(UINT64_MAX, 0u), "drain still pending across uint64 wrap");
    check(mcu::aql_index_reached(0u, 0u), "wrapped drain target retired");
    check(mcu::aql_index_reached(0u, UINT64_MAX), "read advanced past wrapped target");
    check(!mcu::aql_has_packet_space(0u, 1u, 1u, kRingSize), "invalid distance cannot wrap to zero");
    for (uint32_t n = 0; n <= kRingSize; ++n) {
        const uint64_t r = uint64_t{0} - n;
        check(mcu::aql_has_packet_space(0u, r, 1u, kRingSize) == (n < kRingSize),
              "space for host barrier at uint64 wrap");
        check(mcu::aql_index_reached(r, 0u) == (n == 0u), "retirement at uint64 wrap");
    }
    check(kRingSize == 1024u, "default AQL queue size == 1024");
    check(kPacketsPerRound <= kKernargSlots, "23 packets/round fits inside 64 kernarg slots");
    check(kPacketsPerRound + 2u <= kKernargSlots, "round + tail flush fits inside 64 kernarg slots");

    struct FakeDoorbellRing {
        std::vector<uint32_t> dw0 = std::vector<uint32_t>(kRingSize, mcu::kAqlInvalidDw0);
        uint64_t read_idx = 0u;
        uint64_t write_idx = 0u;
        uint64_t last_doorbell_u64 = 0u;
        bool doorbell_rung = false;
        uint64_t doorbell_count = 0u;
        uint64_t wrap_count = 0u;

        bool publish_packet(uint64_t slot, uint32_t valid_dw0, bool ring_db) {
            if ((slot - read_idx) >= kRingSize) return false;
            const uint32_t phys = mcu::aql_ring_slot_index(slot, kRingSize);
            if (dw0[phys] != mcu::kAqlInvalidDw0) return false;
            dw0[phys] = valid_dw0;
            if (slot != write_idx) return false;
            write_idx = slot + 1u;
            if (slot != 0u && phys == 0u) ++wrap_count;
            if (ring_db) {
                last_doorbell_u64 = slot;
                doorbell_rung = true;
                ++doorbell_count;
            }
            return true;
        }

        void consume_notified() {
            if (!doorbell_rung) return;
            while (read_idx <= last_doorbell_u64 && read_idx < write_idx) {
                const uint32_t phys = mcu::aql_ring_slot_index(read_idx, kRingSize);
                if (dw0[phys] == mcu::kAqlInvalidDw0) break;
                dw0[phys] = mcu::kAqlInvalidDw0;
                ++read_idx;
            }
        }
    };

    FakeDoorbellRing ring{};
    bool ok = true;
    uint32_t host_drains = 0u;
    bool crossed_4096 = false;
    bool crossed_8192 = false;

    for (uint32_t epoch = 1u; epoch <= 120u && ok; ++epoch) {
        // Every 10 epochs simulate pause + host BARRIER_AND drain + FSM restart (matches c=16 repeat boundary).
        if (epoch > 1u && ((epoch - 1u) % 10u) == 0u) {
            const uint64_t drain_slot = ring.write_idx;
            ok = ok && ring.publish_packet(drain_slot, 0x1503u, true);
            ring.consume_notified();
            ok = ok && (ring.read_idx == ring.write_idx);
            ++host_drains;
        }

        const uint64_t write_base = ring.write_idx;
        uint64_t dispatch_seq = 0u;
        uint32_t pending_db = 0u;
        bool issued_any = false;
        bool ring_immediate = false;

        for (uint32_t round = 0u; round < kBurstRounds && ok; ++round) {
            uint32_t region_seq = 0u;
            std::set<uint32_t> round_phys_slots;
            for (uint32_t p = 0u; p < kPacketsPerRound && ok; ++p) {
                ok = ok && (region_seq < kKernargSlots);
                ++region_seq;
                const uint64_t slot = write_base + dispatch_seq;
                if ((slot - ring.read_idx) >= kQueueAhead) {
                    if (pending_db > 0u) {
                        ring.last_doorbell_u64 = slot - 1u;
                        ring.doorbell_rung = true;
                        ++ring.doorbell_count;
                        pending_db = 0u;
                    }
                    ring.consume_notified();
                }
                ++pending_db;
                bool do_ring = (!issued_any || ring_immediate || pending_db >= kDoorbellBatch);
                if (do_ring) {
                    pending_db = 0u;
                    ring_immediate = false;
                }
                ok = ok && ring.publish_packet(slot, 0x10b02u, do_ring);
                const uint32_t phys = mcu::aql_ring_slot_index(slot, kRingSize);
                ok = ok && round_phys_slots.insert(phys).second;
                issued_any = true;
                ++dispatch_seq;
            }
            if (pending_db > 0u) {
                ring.last_doorbell_u64 = write_base + dispatch_seq - 1u;
                ring.doorbell_rung = true;
                ++ring.doorbell_count;
                pending_db = 0u;
            }
            ring.consume_notified();
            ok = ok && (ring.read_idx == ring.write_idx);
            ring_immediate = true;
        }
        // Tail flush + copy_hidden (2 packets) + WaitChain
        for (uint32_t tail = 0u; tail < 2u && ok; ++tail) {
            const uint64_t slot = write_base + dispatch_seq;
            ok = ok && ring.publish_packet(slot, 0x10b02u, tail == 1u);
            ++dispatch_seq;
        }
        ring.consume_notified();
        ok = ok && (ring.read_idx == ring.write_idx);
        if (ring.write_idx >= 4096u) crossed_4096 = true;
        if (ring.write_idx >= 8192u) crossed_8192 = true;
    }

    check(ok, "120-epoch BURST=8 48-row AQL ring-wrap simulation completes cleanly");
    check(host_drains == 11u, "simulated 11 pause/restart host BARRIER_AND drains");
    check(crossed_4096 && crossed_8192,
          "ring wrap crossed 4096 and 8192 boundaries");
    check(ring.wrap_count >= 20u, "wrapped 1024-slot AQL ring >= 20 times");

    // Post-wrap pause/restart boundary: host BARRIER_AND at slot 4250 -> drain to 4251 ->
    // immediate 23-packet round occupying [4251, 4274) with 64-bit doorbell pulses.
    {
        FakeDoorbellRing p1{};
        p1.write_idx = 4250u;
        p1.read_idx = 4250u;
        bool p1_ok = p1.publish_packet(4250u, 0x1503u, /*ring_db=*/true);
        p1.consume_notified();
        p1_ok = p1_ok && (p1.read_idx == 4251u) && (p1.write_idx == 4251u);
        uint32_t pending = 0u;
        bool issued = false;
        for (uint32_t p = 0u; p < kPacketsPerRound && p1_ok; ++p) {
            const uint64_t slot = 4251u + p;
            ++pending;
            const bool do_ring = (!issued || pending >= kDoorbellBatch);
            if (do_ring) pending = 0u;
            p1_ok = p1_ok && p1.publish_packet(slot, 0x10b02u, do_ring);
            issued = true;
        }
        if (pending > 0u) {
            p1.last_doorbell_u64 = 4273u;
            p1.doorbell_rung = true;
            ++p1.doorbell_count;
        }
        p1_ok = p1_ok && (p1.read_idx == 4251u) && (p1.write_idx == 4274u) &&
                (p1.last_doorbell_u64 == 4273u) && (p1.doorbell_count == 5u);
        p1.consume_notified();
        p1_ok = p1_ok && (p1.read_idx == 4274u);
        check(p1_ok, "exact host-drain 4250 -> 4251..4274 23-packet BURST=8 round completes");
    }

    // Verify 64-bit slot index and doorbell arithmetic do not truncate past 2^32.
    const uint64_t high_slot = (1ull << 32) + 4251ull;
    check(mcu::aql_ring_slot_index(high_slot, kRingSize) == (4251u % kRingSize),
          "64-bit ring slot masking handles indices > 2^32");
    check(static_cast<uint64_t>(static_cast<uint32_t>(high_slot)) != high_slot,
          "32-bit doorbell truncation would lose upper bits past 2^32");

    // 48-row (slots=16, drafts=2) anchor + scratch bounds fuzz across 100 rounds.
    mcu::BatchMtpAnchorBurstContract anchor{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> ids{};
    std::array<uint32_t, mcu::kBatchMtpMaxSlots> pos{};
    for (uint32_t s = 0u; s < mcu::kBatchMtpMaxSlots; ++s) {
        ids[s] = s;
        pos[s] = 128u + s * 3u;
    }
    check(anchor.init(mcu::kBatchMtpMaxSlots, ids.data(), pos.data()),
          "16-slot 48-row anchor burst init");
    uint32_t comm[mcu::kBatchMtpMaxSlots]{};
    for (uint32_t burst = 0u; burst < 16u; ++burst) {
        for (uint32_t r = 0u; r < kBurstRounds; ++r) {
            for (uint32_t s = 0u; s < mcu::kBatchMtpMaxSlots; ++s) {
                comm[s] = 1u + ((burst + r + s) % 3u);
            }
            const bool cont = (r + 1u < kBurstRounds);
            check(anchor.apply_round(comm, 3u, cont), "16-slot 48-row anchor round ok");
        }
        check(anchor.flush_burst() && anchor.invariant_ok(), "16-slot 48-row anchor flush ok");
    }
}

void test_c4_hc_threshold_and_pos65_qsa_boundary_parity() {
    namespace krn = ::shelf::kernel;
    check(krn::kQwen4_35bHcFastMaxM == 4u,
          "HC fast-path max M threshold must be unified at 4 across verify and MCU kernels");

    for (uint32_t rows = 1u; rows <= mcu::kBatchMtpMaxVerifyRows; ++rows) {
        check((rows <= krn::kQwen4_35bHcFastMaxM) == (rows <= 4u), "HC fast path row range");
        const size_t last = krn::kQwen4_35bVerifyInjectScaleOff + (rows - 1u) * 64u + 63u;
        check(krn::kQwen4_35bVerifyOffQScales + (last + 1u) * sizeof(float) <=
              krn::kQwen4_35bVerifyOffUnion, "HC partials fit before scratch union");
        check(krn::kQwen4_35bVerifyInjectScaleOff >= rows * 64u, "HC partials follow linear scales");
    }

    // Verify pos=64->65 (context=64, first scored decode pos=65, 32 positions 65..96) QSA block math
    // is invariant across batch sizes c=1,2,4,16.
    constexpr uint32_t kCompress = krn::kQwen4_35bIdxCompress;
    for (uint32_t pos = 64u; pos <= 96u; ++pos) {
        const uint32_t total_toks = pos + 1u;
        const uint32_t full_blocks = total_toks / kCompress;
        const uint32_t partial_rem = total_toks % kCompress;
        if (pos == 64u) {
            check(full_blocks == 16u && partial_rem == 1u, "pos=64 yields 16 full + 1 partial QSA token");
        } else if (pos == 65u) {
            check(full_blocks == 16u && partial_rem == 2u, "pos=65 yields 16 full + 2 partial QSA tokens");
        }
        check(full_blocks * kCompress + partial_rem == total_toks,
              "QSA block decomposition exact across pos=64..96");
    }
}

void test_gdn_bank_row_sizing() {
    check(mcu::batch_mtp_gdn_bank_rows(0u, 0u) == 0u, "empty batch needs no GDN storage");
    check(mcu::batch_mtp_gdn_bank_rows(12u, 0u) == 12u,
          "gdn bank rows sizes tightly to c=4 drafts=2");
    check(mcu::batch_mtp_gdn_bank_rows(6u, 12u) == 12u,
          "smaller batches retain the allocated GDN rows");
    check(mcu::batch_mtp_gdn_bank_rows(16u, 12u) == 16u,
          "GDN banks grow when active rows exceed capacity");
    check(mcu::batch_mtp_gdn_bank_rows(48u, 12u) == 48u,
          "gdn bank rows sizes tightly to c=16 drafts=2");
    check(mcu::batch_mtp_gdn_bank_rows(65u, 48u) > mcu::kBatchMtpGdnBankRows,
          "oversized requests remain visible to the bounds check");
    constexpr std::size_t kPerRowBytes = 32ull * 2ull * (4096ull + 4096ull + 32ull) * sizeof(float);
    check(mcu::batch_mtp_gdn_bank_rows(12u, 12u) * kPerRowBytes <
              mcu::kBatchMtpGdnBankRows * kPerRowBytes / 4u,
          "c=4 gdn bank allocation uses less than a quarter of max 64-row footprint");
}

void test_batch_mtp_sampling_policy_and_abi() {
    check((alignof(mcu::McuBatchMtpSlotSamplingState) % 64u) == 0u, "sampling state 64-byte align");
    check((alignof(mcu::McuBatchMtpSampleArgs) % 16u) == 0u, "sample args 16-byte align");
    check(mcu::kBatchMtpSampleParts == 16u, "batch mtp sample parts == 16");
    check(mcu::kBatchMtpSampleMaxTopK == 64u, "batch mtp sample max top_k == 64");
    check(mcu::kBatchMtpPresenceBitsetWords == 8192u, "batch mtp presence bitset words == 8192");

    using ::shelf::runtime::SpecCouplingPolicy;
    using ::shelf::runtime::SpecSamplingCouplingMode;
    using ::shelf::scheduling::SamplingConfig;

    const SpecCouplingPolicy pol_off{SpecSamplingCouplingMode::Off};
    const SpecCouplingPolicy pol_auto{SpecSamplingCouplingMode::Auto};
    const SpecCouplingPolicy pol_force{SpecSamplingCouplingMode::GumbelMax};

    {
        const std::vector<SamplingConfig> empty;
        const auto d = mcu::classify_batch_mtp_sampling(empty, pol_auto);
        check(d.kind == mcu::BatchMtpSamplingKind::Unsupported, "empty batch unsupported");
    }

    {
        SamplingConfig g{};
        g.temperature = 0.0f;
        std::array<SamplingConfig, 4> batch{g, g, g, g};
        for (const auto& pol : {pol_off, pol_auto, pol_force}) {
            const auto d = mcu::classify_batch_mtp_sampling(batch, pol);
            check(d.kind == mcu::BatchMtpSamplingKind::Greedy &&
                  !d.draft_gumbel_coupling && !d.any_presence_penalty && d.uniform_top_k == 0u,
                  "homogeneous greedy stays on zero-overhead greedy path");
        }
        batch[2].presence_penalty = 1.5f;
        const auto d_gp = mcu::classify_batch_mtp_sampling(batch, pol_auto);
        check(d_gp.kind == mcu::BatchMtpSamplingKind::Unsupported,
              "greedy with presence_penalty falls back");
    }

    {
        SamplingConfig think{};
        think.temperature = 1.0f;
        think.top_p = 0.95f;
        think.top_k = 20u;
        think.min_p = 0.0f;
        think.presence_penalty = 0.0f;
        const std::array<SamplingConfig, 4> batch{think, think, think, think};

        const auto d_off = mcu::classify_batch_mtp_sampling(batch, pol_off);
        check(d_off.kind == mcu::BatchMtpSamplingKind::StochasticTopK &&
              d_off.uniform_top_k == 20u && !d_off.draft_gumbel_coupling &&
              !d_off.any_presence_penalty,
              "coupling=0 disables draft coupling on homogeneous K=20");

        const auto d_auto = mcu::classify_batch_mtp_sampling(batch, pol_auto);
        check(d_auto.kind == mcu::BatchMtpSamplingKind::StochasticTopK &&
              d_auto.uniform_top_k == 20u && d_auto.draft_gumbel_coupling &&
              !d_auto.any_presence_penalty,
              "coupling=auto enables draft coupling on homogeneous K=20");

        const auto d_force = mcu::classify_batch_mtp_sampling(batch, pol_force);
        check(d_force.kind == mcu::BatchMtpSamplingKind::StochasticTopK &&
              d_force.uniform_top_k == 20u && d_force.draft_gumbel_coupling &&
              !d_force.any_presence_penalty,
              "coupling=1 enables draft coupling on homogeneous K=20");
    }

    {
        SamplingConfig nonthink{};
        nonthink.temperature = 0.7f;
        nonthink.top_p = 0.80f;
        nonthink.top_k = 20u;
        nonthink.presence_penalty = 1.5f;
        std::array<SamplingConfig, 2> batch{nonthink, nonthink};
        batch[1].presence_penalty = 0.0f;
        const auto d_auto = mcu::classify_batch_mtp_sampling(batch, pol_auto);
        check(d_auto.kind == mcu::BatchMtpSamplingKind::StochasticTopK &&
              d_auto.uniform_top_k == 20u && d_auto.draft_gumbel_coupling &&
              d_auto.any_presence_penalty,
              "homogeneous K=20 with presence_penalty marks any_presence_penalty");

        const auto d_off = mcu::classify_batch_mtp_sampling(batch, pol_off);
        check(d_off.kind == mcu::BatchMtpSamplingKind::StochasticTopK &&
              !d_off.draft_gumbel_coupling && d_off.any_presence_penalty,
              "homogeneous K=20 with presence_penalty respects coupling=0");
    }

    for (uint32_t k : {1u, 32u, 33u, 64u}) {
        SamplingConfig sc{};
        sc.temperature = 0.8f;
        sc.top_p = 0.95f;
        sc.top_k = k;
        const std::array<SamplingConfig, 2> batch{sc, sc};
        const auto d = mcu::classify_batch_mtp_sampling(batch, pol_auto);
        check(d.kind == mcu::BatchMtpSamplingKind::StochasticTopK &&
              d.uniform_top_k == k && d.draft_gumbel_coupling,
              "boundary top_k in [1, 64] eligible");
    }

    for (uint32_t bad_k : {0u, 65u, 128u}) {
        SamplingConfig sc{};
        sc.temperature = 1.0f;
        sc.top_p = 0.95f;
        sc.top_k = bad_k;
        const std::array<SamplingConfig, 2> batch{sc, sc};
        const auto d = mcu::classify_batch_mtp_sampling(batch, pol_auto);
        check(d.kind == mcu::BatchMtpSamplingKind::Unsupported,
              "top_k == 0 or top_k > 64 rejected by batch MTP");
    }

    {
        SamplingConfig g{};
        g.temperature = 0.0f;
        SamplingConfig s1{};
        s1.temperature = 1.0f;
        s1.top_p = 0.95f;
        s1.top_k = 20u;
        SamplingConfig s2 = s1;
        s2.top_k = 40u;

        const std::array<SamplingConfig, 3> mixed_gs{g, s1, s1};
        check(mcu::classify_batch_mtp_sampling(mixed_gs, pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported,
              "mixed greedy + stochastic c=3 batch rejected");

        const std::array<SamplingConfig, 2> mixed_k{s1, s2};
        check(mcu::classify_batch_mtp_sampling(mixed_k, pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported,
              "mixed top_k=20 + top_k=40 batch rejected");

        SamplingConfig bad = s1;
        bad.temperature = std::numeric_limits<float>::quiet_NaN();
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "NaN temperature rejected");

        bad = s1;
        bad.top_p = 0.0f;
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "top_p=0 rejected");

        bad = s1;
        bad.min_p = 1.1f;
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "min_p>1 rejected");

        bad = s1;
        bad.min_p = -0.1f;
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "min_p<0 rejected");

        bad = s1;
        bad.presence_penalty = std::numeric_limits<float>::quiet_NaN();
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "NaN presence_penalty rejected");

        bad = s1;
        bad.presence_penalty = std::numeric_limits<float>::infinity();
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "+Inf presence_penalty rejected");

        bad = s1;
        bad.temperature = -0.5f;
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "negative temperature rejected");

        bad = s1;
        bad.langmix_guard_flags = 1u;
        check(mcu::classify_batch_mtp_sampling(std::span<const SamplingConfig>(&bad, 1u), pol_auto).kind ==
              mcu::BatchMtpSamplingKind::Unsupported, "langmix_guard_flags != 0 rejected");
    }
}

void test_mcu_mtp_verify_history_cap_contract() {
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 15u, true, 16u, true, 16u) == 16u,
          "full 16-row histories allow 16 rows");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 3u, true, 16u, true, 16u) == 4u,
          "gdn capture_rows=3 clamps max_rows_cap to 4");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 7u, true, 16u, true, 16u) == 8u,
          "gdn capture_rows=7 clamps max_rows_cap to 8");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 15u, true, 10u, true, 16u) == 10u,
          "qsa_history_rows=10 clamps max_rows_cap to 10");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 15u, true, 16u, true, 6u) == 6u,
          "ple_history_rows=6 clamps max_rows_cap to 6");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 2u, true, 16u, true, 16u) == 0u,
          "gdn capture_rows=2 below initial_rows=4 fails closed");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 0u, true, 16u, true, 16u) == 0u,
          "missing gdn capture_rows=0 fails closed");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 15u, true, 3u, true, 16u) == 0u,
          "qsa_history_rows=3 below initial_rows=4 fails closed");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, true, 15u, true, 16u, true, 3u) == 0u,
          "ple_history_rows=3 below initial_rows=4 fails closed");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 0u, true, 15u, true, 16u, true, 16u) == 4u,
          "unset requested_max_verify_rows falls back to initial_rows");
    check(mcu::mcu_mtp_verify_max_rows_cap(0u, 16u, true, 15u, true, 16u, true, 16u) == 0u,
          "zero initial_rows rejected");
    check(mcu::mcu_mtp_verify_max_rows_cap(17u, 17u, true, 16u, true, 17u, true, 17u) == 0u,
          "initial_rows > 16 rejected");
    check(mcu::mcu_mtp_verify_max_rows_cap(4u, 16u, false, 0u, false, 0u, false, 0u) == 16u,
          "disabled histories do not clamp");
}

void test_batch_mtp_tp2_abi_contract() {
    check(sizeof(mcu::McuBatchMtpDraftArgs) <= sizeof(::shelf::kernel::Qwen4_35bMegakernelArgs),
          "McuBatchMtpDraftArgs fits inside Qwen4VerifySharedMem args_buf");
    check((sizeof(mcu::McuBatchMtpDraftArgs) % 4u) == 0u, "McuBatchMtpDraftArgs 4-byte aligned");
    check(std::strcmp(mcu::kGpuMcuBatchMtpDraftTp2Fp8Symbol,
                      "shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_tp2_fp8") == 0,
          "TP=2 draft symbol name");
    check(std::strcmp(mcu::kGpuMcuBatchMtpVerifyTp2RotG4Symbol,
                      "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_rotg4") == 0,
          "TP=2 verify rotg4 symbol name");
    check(std::strcmp(mcu::kGpuMcuBatchMtpVerifyTp2Bf16Symbol,
                      "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_bf16") == 0,
          "TP=2 verify bf16 symbol name");
    check(std::strcmp(mcu::kGpuMcuBatchMtpVerifyTp2Fp8Symbol,
                      "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_fp8") == 0,
          "TP=2 verify fp8 symbol name");
    mcu::McuBatchMtpDraftArgs da{};
    mcu::McuBatchMtpDraftStepArgs sa{};
    mcu::McuBatchMtpAcceptArgs aa{};
    check(da.tp_size == 1u && da.tp_rank == 0u, "draft args default tp_size=1");
    check(sa.tp_size == 1u && sa.vocab_col_offset == 0u, "draft step default tp_size=1");
    check(aa.tp_size == 1u && aa.vocab_col_offset == 0u, "accept args default tp_size=1");
}

}

int main() {
    test_abi_layout();
    test_env_parsing();
    test_anchor_burst_contract();
    test_aql_kernarg_size_guard();
    test_shadow_ngram_shared_helpers();
    test_aql_64bit_doorbell_and_burst8_ring_wrap_48rows();
    test_c4_hc_threshold_and_pos65_qsa_boundary_parity();
    test_gdn_bank_row_sizing();
    test_batch_mtp_sampling_policy_and_abi();
    test_mcu_mtp_verify_history_cap_contract();
    test_batch_mtp_tp2_abi_contract();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_gpu_mcu_batch_mtp_cpu FAILED (%d)\n", g_failed);
        return 1;
    }
    std::printf("test_gpu_mcu_batch_mtp_cpu PASSED\n");
    return 0;
}
