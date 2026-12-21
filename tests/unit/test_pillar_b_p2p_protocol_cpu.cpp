#include <shelf/components/tp/p2p_protocol_contract.h>
#include <shelf/runtime/tp/tp_transports.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace rt = shelf::runtime;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

uint32_t legacy_a362_swappable_checksum(const std::vector<std::array<uint32_t, 4>>& words) {
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(words.size()); ++i) {
        const auto& w = words[i];
        sum += (w[0] ^ i) * 0x9e3779b1u +
               w[1] * 0x85ebca77u +
               w[2] * 0xc2b2ae3du +
               w[3] * 0x27d4eb2fu;
    }
    return sum;
}

void test_a362_checksum_collision_counterexample() {
    std::vector<std::array<uint32_t, 4>> old_words(256u, {0u, 0u, 0u, 0u});
    old_words[0] = {0u, 0x3f803f80u, 0u, 0u};
    old_words[1] = {0u, 0x40004000u, 0u, 0u};
    auto swapped = old_words;
    std::swap(swapped[0], swapped[1]);

    const uint32_t c_old = legacy_a362_swappable_checksum(old_words);
    const uint32_t c_new = legacy_a362_swappable_checksum(swapped);
    check(old_words != swapped, "A-362 counterexample payloads differ");
    check(c_old == 0xd4f1ec00u && c_new == 0xd4f1ec00u,
          "A-362 legacy checksum collides at 0xd4f1ec00 on BF16 lane swap");

    std::array<std::array<uint32_t, 4>, 2> enc_old{};
    std::array<std::array<uint32_t, 4>, 2> enc_new{};
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 4; ++c) {
            enc_old[r][c] = rt::p2p_ll_encode_word(old_words[r][c]);
            enc_new[r][c] = rt::p2p_ll_encode_word(swapped[r][c]);
        }
    }
    check(enc_old != enc_new,
          "product inverted LL encoding preserves lane position without checksum collapse");
}

void run_ll_arrival_permutations_for_payload(
    const std::array<uint32_t, 4>& non_all_ones_words,
    uint32_t& total_permutations_checked) {
    for (uint32_t mask = 0u; mask < 16u; ++mask) {
        std::array<uint32_t, 4> raw{};
        std::array<uint32_t, 4> enc{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            raw[i] = ((mask >> i) & 1u) != 0u ? 0xFFFFFFFFu : non_all_ones_words[i];
            enc[i] = rt::p2p_ll_encode_word(raw[i]);
        }
        const uint32_t z = rt::p2p_zero_lane_mask(enc[0], enc[1], enc[2], enc[3]);
        check(rt::p2p_ll_mask_word(z) == (0x80000000u | mask), "mask bit layout");
        for (uint32_t i = 0; i < 4; ++i)
            check(enc[i] == ~raw[i], "wire word is bitwise inverted");
        check(z == mask, "encoded zero-lane mask matches expected mask");

        std::vector<uint32_t> events;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (enc[i] != 0u) events.push_back(i);
        }
        if (z != 0u) events.push_back(4u);
        std::sort(events.begin(), events.end());

        do {
            std::array<uint32_t, 4> rx{0u, 0u, 0u, 0u};
            uint32_t rx_mask = 0u;
            bool ok_perm = true;
            for (std::size_t step = 0u; step < events.size(); ++step) {
                const uint32_t ev = events[step];
                if (ev == 4u) {
                    rx_mask = rt::p2p_ll_mask_word(z);
                } else {
                    rx[ev] = enc[ev];
                }
                bool used_mask = false;
                const bool done = rt::p2p_ll_is_complete(
                    rx[0], rx[1], rx[2], rx[3], rx_mask, used_mask);
                const bool expect_done = (step + 1u == events.size());
                if (done != expect_done) {
                    ok_perm = false;
                    break;
                }
                if (done) {
                    if (used_mask != (z != 0u)) {
                        ok_perm = false;
                        break;
                    }
                    std::array<uint32_t, 4> dec{
                        rt::p2p_ll_decode_word(rx[0]),
                        rt::p2p_ll_decode_word(rx[1]),
                        rt::p2p_ll_decode_word(rx[2]),
                        rt::p2p_ll_decode_word(rx[3]),
                    };
                    if (dec != raw) {
                        ok_perm = false;
                        break;
                    }
                    rx = {0u, 0u, 0u, 0u};
                    if (used_mask) rx_mask = 0u;
                    bool clean_used = false;
                    if (rt::p2p_ll_is_complete(rx[0], rx[1], rx[2], rx[3], rx_mask, clean_used)) {
                        ok_perm = false;
                        break;
                    }
                }
            }
            if (!ok_perm) {
                check(false, "LL arrival permutation failed");
                return;
            }
            ++total_permutations_checked;
        } while (std::next_permutation(events.begin(), events.end()));
    }
}

void test_ll_exhaustive_arrival_permutations() {
    const std::array<std::array<uint32_t, 4>, 4> payload_sets{{
        {0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u},
        {0x0000FFFFu, 0xFFFF0000u, 0x7F7F7F7Fu, 0x80000000u},
        {0x3f803f80u, 0x40004000u, 0xbf80bf80u, 0xc000c000u},
        {0x00000001u, 0xFFFFFFFEu, 0x5555AAAAu, 0xAAAA5555u},
    }};
    uint32_t total = 0u;
    for (const auto& set : payload_sets) {
        uint32_t before = total;
        run_ll_arrival_permutations_for_payload(set, total);
        check(total - before == 165u, "all 165 arrival permutations across 16 masks verified");
    }
    check(total == 660u, "all 4 boundary payload families x 165 permutations = 660 verified");
}

void test_generation_wrap_and_mtp_sharded_argmax() {
    const std::array<uint32_t, 10> boundary_epochs{{
        0u, 1u, 2u, 3u,
        0x7FFFFFFEu, 0x7FFFFFFFu, 0x80000000u, 0x80000001u,
        0xFFFFFFFEu, 0xFFFFFFFFu,
    }};
    for (uint32_t expected : boundary_epochs) {
        check(rt::p2p_generation_reached(expected + 0x7fffffffu, expected) &&
              !rt::p2p_generation_reached(expected + 0x80000000u, expected), "half-range cutoff");
        check(rt::p2p_generation_reached(expected, expected), "seen == expected reached");
        check(rt::p2p_generation_reached(expected + 1u, expected), "seen == expected + 1 reached");
        check(rt::p2p_generation_reached(expected + 1024u, expected), "seen == expected + 1024 reached");
        check(!rt::p2p_generation_reached(expected - 1u, expected), "seen == expected - 1 not reached");
        check(!rt::p2p_generation_reached(expected - 2u, expected), "seen == expected - 2 not reached");
        check(!rt::p2p_generation_reached(expected - 1024u, expected), "seen == expected - 1024 not reached");
    }

    const std::array<uint32_t, 8> wrap_seqs{{
        0u, 1u, 2u, 3u, 0xFFFFFFFCu, 0xFFFFFFFDu, 0xFFFFFFFEu, 0xFFFFFFFFu,
    }};
    uint32_t mtp_cases = 0u;
    for (uint32_t seq : wrap_seqs) {
        const uint32_t slot = rt::mtp_sharded_argmax_slot(seq);
        const uint32_t next_slot = rt::mtp_sharded_argmax_slot(seq + 1u);
        check(slot == seq % 2u && rt::mtp_sharded_argmax_generation_tag(seq) == seq / 2u + 1u,
              "MTP slot and generation wire layout");
        check(slot != next_slot, "double-buffered slot alternates across 32-bit wrap");
        const uint32_t cur_tag = rt::mtp_sharded_argmax_generation_tag(seq);
        const uint32_t prev_tag = rt::mtp_sharded_argmax_generation_tag(seq - 2u);
        check(cur_tag != 0u && cur_tag != prev_tag,
              "MTP generation tag is non-zero and distinct from previous same-slot generation");
        const uint64_t cur_hi = rt::mtp_sharded_argmax_generation_hi(seq);
        const std::array<uint32_t, 3> tags{0u, prev_tag, cur_tag};
        for (uint32_t ta : tags) {
            for (uint32_t tb : tags) {
                const uint64_t val_w = (static_cast<uint64_t>(ta) << 32u) | 0x3f800000u;
                const uint64_t id_w = (static_cast<uint64_t>(tb) << 32u) | 0x0000002Au;
                const bool ready = rt::mtp_sharded_argmax_pair_ready(val_w, id_w, cur_hi);
                const bool expect = (ta == cur_tag && tb == cur_tag);
                check(ready == expect, "MTP 2x64b pair readiness matches exact generation pair");
                ++mtp_cases;
            }
        }
    }
    check(mtp_cases == 72u, "all 72 MTP wrap and mixed-generation combinations verified");
}

void test_abort_and_resume_protocol() {
    struct SlotState {
        std::array<uint32_t, 4> w{0u, 0u, 0u, 0u};
        uint32_t mask = 0u;
    };
    struct Channel {
        std::array<SlotState, 2> slots{};
        uint32_t aborted = 0u;
        bool poisoned_after_abort = false;
        uint32_t seq = 0u;
    };

    Channel ch{};
    const std::array<uint32_t, 4> payload{0xFFFFFFFFu, 0x00000000u, 0x7F7F7F7Fu, 0xFFFFFFFFu};
    const uint32_t slot = ch.seq & 1u;
    ch.slots[slot].w[1] = rt::p2p_ll_encode_word(payload[1]);
    ch.aborted = 1u;

    bool used_mask = false;
    bool completed = false;
    bool exited_on_abort = false;
    for (uint32_t spins = 1u; spins <= 512u; ++spins) {
        if (rt::p2p_ll_is_complete(ch.slots[slot].w[0], ch.slots[slot].w[1],
                                   ch.slots[slot].w[2], ch.slots[slot].w[3],
                                   ch.slots[slot].mask, used_mask)) {
            completed = true;
            break;
        }
        if ((spins & 255u) == 0u && ch.aborted != 0u) {
            exited_on_abort = true;
            ch.poisoned_after_abort = true;
            break;
        }
    }
    check(!completed && exited_on_abort && ch.poisoned_after_abort,
          "partial arrival with abort word exits spin loop cleanly without hang");

    ch.slots[0] = SlotState{};
    ch.slots[1] = SlotState{};
    ch.aborted = 0u;
    ch.poisoned_after_abort = false;
    ch.seq = 0u;

    for (uint32_t round = 0u; round < 16u; ++round) {
        const uint32_t s = ch.seq & 1u;
        const std::array<uint32_t, 4> raw{
            (round & 1u) ? 0xFFFFFFFFu : 0x00000000u,
            (round & 2u) ? 0xFFFFFFFFu : (0x1000u + round),
            (round & 4u) ? 0xFFFFFFFFu : 0x7F7F7F7Fu,
            (round & 8u) ? 0xFFFFFFFFu : 0x0000FFFFu,
        };
        std::array<uint32_t, 4> enc{};
        for (int i = 0; i < 4; ++i) enc[i] = rt::p2p_ll_encode_word(raw[i]);
        const uint32_t z = rt::p2p_zero_lane_mask(enc[0], enc[1], enc[2], enc[3]);
        if (z != 0u) {
            ch.slots[s].mask = rt::p2p_ll_mask_word(z);
        }
        for (int i = 3; i >= 0; --i) {
            if (enc[i] != 0u) ch.slots[s].w[i] = enc[i];
        }
        bool um = false;
        const bool ok = rt::p2p_ll_is_complete(
            ch.slots[s].w[0], ch.slots[s].w[1], ch.slots[s].w[2], ch.slots[s].w[3],
            ch.slots[s].mask, um);
        check(ok && um == (z != 0u), "re-initialized channel completes round after abort");
        std::array<uint32_t, 4> dec{};
        for (int i = 0; i < 4; ++i) dec[i] = rt::p2p_ll_decode_word(ch.slots[s].w[i]);
        check(dec == raw, "re-initialized channel recovers exact payload");
        ch.slots[s] = SlotState{};
        ++ch.seq;
    }
}

void test_asymmetric_pcie_topology_detection() {
    {
        const std::array<std::string, 4> sym{{
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0",
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:04:00.0",
            "/sys/devices/pci0000:00/0000:00:01.3/0000:0a:00.0/0000:0b:00.0/0000:0c:00.0",
            "/sys/devices/pci0000:00/0000:00:01.3/0000:0a:00.0/0000:0b:01.0/0000:0d:00.0",
        }};
        const auto topo = rt::resolve_pcie_switch_topology_4(sym);
        check(topo.symmetric && topo.intra[0] == 1u && topo.intra[1] == 0u &&
                  topo.intra[2] == 3u && topo.intra[3] == 2u,
              "symmetric 2+2 PCIe switch topology resolved");
    }
    {
        const std::array<std::string, 4> asym_3_1{{
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0",
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:01.0/0000:04:00.0",
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:02.0/0000:05:00.0",
            "/sys/devices/pci0000:00/0000:00:01.3/0000:0a:00.0/0000:0b:00.0/0000:0c:00.0",
        }};
        const auto topo = rt::resolve_pcie_switch_topology_4(asym_3_1);
        check(!topo.symmetric, "asymmetric 3+1 PCIe switch topology rejected (B-46)");
    }
    {
        const std::array<std::string, 4> flat_4{{
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0",
            "/sys/devices/pci0000:00/0000:00:01.2/0000:02:00.0",
            "/sys/devices/pci0000:00/0000:00:01.3/0000:03:00.0",
            "/sys/devices/pci0000:00/0000:00:01.4/0000:04:00.0",
        }};
        const auto topo = rt::resolve_pcie_switch_topology_4(flat_4);
        check(!topo.symmetric, "4-way distinct root-port PCIe topology rejected as non-2+2");
    }
    {
        const std::array<std::string, 4> empty{{"", "", "", ""}};
        const auto topo = rt::resolve_pcie_switch_topology_4(empty);
        check(!topo.symmetric, "empty sysfs paths rejected");
    }
}

void test_mcu_tp_aux_argmax_contract() {
    check(rt::kMcuTpAuxMaxRows == 64u, "McuTpAuxMaxRows == 64");
    check(rt::kMcuTpAuxSlots == 2u, "McuTpAuxSlots == 2");
    check(sizeof(rt::McuTpAuxSlot) * rt::kMcuTpAuxSlots <= rt::kMcuTpAuxBytes,
          "McuTpAuxSlot double-buffer fits in kMcuTpAuxBytes");
    check(rt::p2p_argmax_peer_wins(1.0f, 10, 2.0f, 200), "higher peer value wins");
    check(!rt::p2p_argmax_peer_wins(2.0f, 200, 1.0f, 10), "lower peer value loses");
    check(rt::p2p_argmax_peer_wins(3.5f, 124160, 3.5f, 42), "tie breaks to lower token id");
    check(!rt::p2p_argmax_peer_wins(3.5f, 42, 3.5f, 124160), "tie keeps lower local token id");
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    check(rt::p2p_argmax_peer_wins(nan_v, 10, -1.0f, 124160), "finite peer beats local NaN");
    check(!rt::p2p_argmax_peer_wins(-1.0f, 10, nan_v, 124160), "finite local beats peer NaN");
    check(!rt::p2p_argmax_peer_wins(nan_v, 10, nan_v, 124160), "dual NaN stays deterministic");
    check(rt::p2p_argmax_peer_wins(nan_v, 124160, nan_v, 10), "dual NaN agrees across ranks");
    check(!rt::p2p_argmax_peer_wins(-std::numeric_limits<float>::infinity(), 42, -std::numeric_limits<float>::infinity(), -1), "invalid id loses tie");
    check(rt::mcu_tp2_vocab_partition(0, 124160, 0, 248320), "first shard");
    check(rt::mcu_tp2_vocab_partition(1, 124160, 124160, 248320), "last shard");
    check(!rt::mcu_tp2_vocab_partition(1, 124160, 124159, 248320), "overlap");
    check(!rt::mcu_tp2_vocab_partition(1, 124160, 124160, 248321), "uncovered tail");
    check(!rt::mcu_tp2_vocab_partition(1, 124032, 124288, 248320), "uneven shards");
    check(!rt::mcu_tp2_vocab_partition(1, 0x80000000u, 0x80000000u, 0), "overflow");
    check(rt::mcu_tp_aux_matches(0, 0, 64, 64), "generation wrap");
    check(!rt::mcu_tp_aux_matches(0xfffffffeu, 0, 64, 64), "previous slot generation");
    check(!rt::mcu_tp_aux_matches(2, 0, 64, 64), "future generation");
    check(!rt::mcu_tp_aux_matches(0, 0, 3, 4), "peer count mismatch");
    check(!rt::mcu_tp_aux_matches(0, 0, 65, 65), "too many rows");
    struct Pair { float v; int32_t id; };
    const std::array<Pair, 6> cases{{
        {5.25f, 12}, {5.25f, 124200}, {-10.0f, 999}, {0.0f, 124160}, {nan_v, 8}, {nan_v, 40}
    }};
    for (const auto& a : cases) {
        for (const auto& b : cases) {
            if (a.id == b.id) continue;
            const int32_t r0 = rt::p2p_argmax_peer_wins(a.v, a.id, b.v, b.id) ? b.id : a.id;
            const int32_t r1 = rt::p2p_argmax_peer_wins(b.v, b.id, a.v, a.id) ? a.id : b.id;
            check(r0 == r1, "rank 0 and rank 1 converge on identical winner");
        }
    }
}

}

int main() {
    test_a362_checksum_collision_counterexample();
    test_ll_exhaustive_arrival_permutations();
    test_generation_wrap_and_mtp_sharded_argmax();
    test_abort_and_resume_protocol();
    test_asymmetric_pcie_topology_detection();
    test_mcu_tp_aux_argmax_contract();
    std::printf("test_pillar_b_p2p_protocol_cpu: passed=%d failed=%d\n",
                g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
