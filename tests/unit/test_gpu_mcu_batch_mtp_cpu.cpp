#include <shelf/runtime/gpu_mcu/execution/batch_mtp_abi.h>

#include <cstdio>
#include <cstdlib>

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

    check(mcu::parse_batch_mtp_burst_rounds(nullptr) == mcu::kBatchMtpDefaultBurstRounds, "null burst default");
    check(mcu::parse_batch_mtp_burst_rounds("") == mcu::kBatchMtpDefaultBurstRounds, "empty burst default");
    check(mcu::parse_batch_mtp_burst_rounds("0") == mcu::kBatchMtpDefaultBurstRounds, "0 burst default");
    check(mcu::parse_batch_mtp_burst_rounds("1") == 1u, "burst 1");
    check(mcu::parse_batch_mtp_burst_rounds("4") == 4u, "burst 4");
    check(mcu::parse_batch_mtp_burst_rounds("16") == 16u, "burst 16");
    check(mcu::parse_batch_mtp_burst_rounds("99") == mcu::kBatchMtpMaxBurstRounds, "burst clamped to 16");
    check(mcu::parse_batch_mtp_burst_rounds("-1") == mcu::kBatchMtpDefaultBurstRounds, "negative burst");
    check(mcu::parse_batch_mtp_burst_rounds("abc") == mcu::kBatchMtpDefaultBurstRounds, "invalid burst default");
}

void test_anchor_burst_contract() {
    check(mcu::batch_mtp_round_limit(8u, 3u, false) == 1u, "yield to pending prefill after one round");
    check(mcu::batch_mtp_round_limit(8u, 3u, true) == 8u, "full burst when batch is stable");
    check(mcu::batch_mtp_round_limit(16u, 3u, true) == 10u, "bound burst by emitted capacity");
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

}

int main() {
    test_abi_layout();
    test_env_parsing();
    test_anchor_burst_contract();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_gpu_mcu_batch_mtp_cpu FAILED (%d)\n", g_failed);
        return 1;
    }
    std::printf("test_gpu_mcu_batch_mtp_cpu PASSED\n");
    return 0;
}
