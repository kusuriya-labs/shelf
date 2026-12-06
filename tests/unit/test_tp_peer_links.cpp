#include <shelf/runtime/tp/tp_transports.h>

#include <shelf/runtime/dflash2/tp_proposal.h>
#include <cstdint>
#include <cstdio>

using shelf::runtime::TpPeerLinkMap;
using shelf::runtime::tp_peer_link_map_all;
using shelf::runtime::tp_peer_link_map_disabled;
using shelf::runtime::tp_peer_link_map_none;

static int g_fail = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg);
    }
}

int main() {
    using namespace shelf::runtime::dflash2;
    DFlash2TpProposalConfig config;
    config.local_vocab = 4;
    config.hidden_stride = 2;
    shelf::weights::MatrixWeight heads[4];
    for (unsigned r = 0; r < 4; ++r) {
        auto& h = heads[r];
        h.rows = 4;
        h.cols = 2;
        h.partition.emplace();
        h.partition->axis = 0;
        h.partition->index = r % 2;
        h.partition->count = 2;
        h.partition->global_shape = {8, 2};
        h.partition->ranges = {{4 * (r % 2), 4}};
        config.heads.push_back(&h);
        config.vocab_offsets.push_back(4 * (r % 2));
    }
    const std::vector<uint8_t> links{0, 1, 0, 0}, host(4, 0);
    auto ranks = proposal_shard_ranks(config, 8, links, links);
    check(ranks.ok() && ranks.value() == std::vector<std::size_t>{0, 1},
          "replicated EP heads produce exactly one entry per vocabulary interval");
    check(!proposal_shard_ranks(config, 8, links, host).ok() &&
          !proposal_shard_ranks(config, 8, host, links).ok() &&
          !proposal_shard_ranks(config, 8, host, host).ok(), "require both peer write directions");
    heads[1].partition->ranges[0].global_offset = 2;
    check(!proposal_shard_ranks(config, 8, links, links).ok(), "reject overlapping intervals");
    heads[1].partition = heads[0].partition;
    config.vocab_offsets[1] = 0;
    check(!proposal_shard_ranks(config, 8, links, links).ok(), "reject missing or unevenly replicated intervals");
    const TpPeerLinkMap all{
        {0u, 1u, 1u},
        {1u, 0u, 1u},
        {1u, 1u, 0u},
    };
    check(tp_peer_link_map_all(all), "all directions usable");
    check(!tp_peer_link_map_none(all), "not all directions disabled");
    check(tp_peer_link_map_disabled(all) == 0u, "diagonal is excluded from selection");

    TpPeerLinkMap partial = all;
    partial[1][0] = 0u;
    check(!tp_peer_link_map_all(partial), "one disabled direction breaks the all predicate");
    check(!tp_peer_link_map_none(partial), "one disabled direction is not a full fallback");
    check(tp_peer_link_map_disabled(partial) == 1u, "disabled direction is counted");

    TpPeerLinkMap none(3, std::vector<std::uint8_t>(3, 0u));
    check(tp_peer_link_map_none(none), "all directions disabled");
    check(!tp_peer_link_map_all(none), "all disabled is not all usable");
    check(tp_peer_link_map_disabled(none) == 6u, "all entries disabled");

    check(tp_peer_link_map_all({}) && tp_peer_link_map_none({}),
          "an empty map is vacuously all and none");
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
