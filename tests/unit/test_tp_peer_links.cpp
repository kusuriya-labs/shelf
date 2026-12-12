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

    {
        const std::array<std::string, 4> rocm_dev_paths{
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0/0000:04:00.0/0000:08:00.0",
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:00.0/0000:04:00.0/0000:0b:00.0",
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:04.0/0000:0c:00.0/0000:10:00.0",
            "/sys/devices/pci0000:00/0000:00:01.1/0000:01:00.0/0000:02:00.0/0000:03:04.0/0000:0c:00.0/0000:13:00.0",
        };
        const auto topo = shelf::runtime::resolve_pcie_switch_topology_4(rocm_dev_paths);
        check(topo.symmetric, "two distinct switches");
        auto asymmetric = rocm_dev_paths;
        asymmetric[3] = "/sys/devices/pci0000:10/0000:11:00.0";
        check(!shelf::runtime::resolve_pcie_switch_topology_4(asymmetric).symmetric, "asymmetric links");
        check(topo.intra[0] == 1u && topo.intra[1] == 0u &&
              topo.intra[2] == 3u && topo.intra[3] == 2u,
              "intra-switch partners are (0,1) and (2,3)");
        check(topo.half_owner[0] != topo.half_owner[1] &&
              topo.half_owner[2] != topo.half_owner[3],
              "intra-switch partners own opposite halves");
        for (int r = 0; r < 4; ++r) {
            check(topo.cross[r] != static_cast<uint8_t>(r) && topo.cross[r] != topo.intra[r],
                  "cross partner is on opposite switch");
            check(topo.half_owner[topo.cross[r]] == topo.half_owner[r],
                  "cross partner owns the same half");
            check(topo.diag[r] == topo.intra[topo.cross[r]],
                  "diag partner is intra partner of cross partner");
        }
        std::uint8_t qmask = 0u;
        for (int r = 0; r < 4; ++r) qmask |= static_cast<std::uint8_t>(1u << topo.quarter_owner[r]);
        check(qmask == 0x0Fu, "all 4 quarters assigned uniquely");
    }
    {
        const std::array<std::string, 4> permuted_paths{
            "/sys/devices/pci0000:00/0000:02:00.0/0000:03:00.0/0000:08:00.0",
            "/sys/devices/pci0000:00/0000:02:00.0/0000:03:04.0/0000:10:00.0",
            "/sys/devices/pci0000:00/0000:02:00.0/0000:03:00.0/0000:0b:00.0",
            "/sys/devices/pci0000:00/0000:02:00.0/0000:03:04.0/0000:13:00.0",
        };
        const auto topo = shelf::runtime::resolve_pcie_switch_topology_4(permuted_paths);
        check(topo.symmetric, "permuted switches");
        check(topo.intra[0] == 2u && topo.intra[2] == 0u &&
              topo.intra[1] == 3u && topo.intra[3] == 1u,
              "permuted intra-switch partners are (0,2) and (1,3)");
        check(topo.cross[0] == 1u && topo.cross[2] == 3u &&
              topo.diag[0] == 3u && topo.diag[2] == 1u,
              "permuted cross/diag partners match switch groups");
    }
    {
        const std::array<std::string, 4> flat_paths{
            "/sys/devices/pci0000:00/0000:01:00.0",
            "/sys/devices/pci0000:00/0000:02:00.0",
            "/sys/devices/pci0000:00/0000:03:00.0",
            "/sys/devices/pci0000:00/0000:04:00.0",
        };
        const auto topo = shelf::runtime::resolve_pcie_switch_topology_4(flat_paths);
        check(topo.intra[0] == 1u && topo.intra[2] == 3u,
              "flat 4-GPU topology falls back cleanly to (0,1)/(2,3)");
        const auto empty_topo = shelf::runtime::resolve_pcie_switch_topology_4({});
        check(!topo.symmetric && !empty_topo.symmetric, "no switch information");
        check(empty_topo.intra[0] == 1u && empty_topo.intra[2] == 3u,
              "empty sysfs paths fall back cleanly to (0,1)/(2,3)");
    }

    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
