#include <shelf/models/muse_glimmer/kv_bank.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

shelf::muse_glimmer::MuseKvBankChunk make_chunk(
    std::uint32_t pages,
    std::string tag,
    std::vector<std::int32_t> toks,
    std::uint64_t ts) {
    shelf::muse_glimmer::MuseKvBankChunk c{};
    c.timestamp_unix = ts;
    c.num_pages = pages;
    c.page_tokens = 16u;
    c.num_layers = 13u;
    c.kv_heads = 4u;
    c.head_dim = 128u;
    c.k_bytes_per_page = 64u;
    c.v_bytes_per_page = 64u;
    c.tag = std::move(tag);
    c.token_ids = std::move(toks);
    c.k_bytes.assign(static_cast<std::size_t>(c.num_layers) * pages * 64u, 0x3Au);
    c.v_bytes.assign(static_cast<std::size_t>(c.num_layers) * pages * 64u, 0x5Bu);
    return c;
}

}

int main() {
    using namespace shelf::muse_glimmer;

    MuseKvBankRuntime bank;
    check(!bank.mount_active(), "default unmounted");
    check(!bank.capture_armed(), "default unarmed");
    check(bank.mounted_tokens() == 0u, "default mounted_tokens 0");

    bank.arm_capture(1u, 18u, true, "kurogane", true, 0.9f);
    check(bank.capture_armed(), "armed after arm_capture");
    bank.disarm_capture();
    check(!bank.capture_armed(), "disarmed after disarm_capture");

    std::uint64_t id1 = 0u, id2 = 0u, id3 = 0u, id4 = 0u, id5 = 0u;
    check(bank.add_host_chunk_for_test(
        make_chunk(4u, "kurogane", {10, 20, 30, 7001, 7002, 7003, 100}, 1000u), id1).ok(), "add c1");
    check(bank.add_host_chunk_for_test(
        make_chunk(6u, "zenith", {10, 20, 30, 8001, 8002, 8003, 200}, 1010u), id2).ok(), "add c2");
    check(bank.add_host_chunk_for_test(
        make_chunk(5u, "filler1", {10, 20, 30, 9101, 9102, 9103}, 1020u), id3).ok(), "add c3");
    check(bank.add_host_chunk_for_test(
        make_chunk(5u, "filler2", {10, 20, 30, 9201, 9202, 9203}, 1030u), id4).ok(), "add c4");
    check(bank.add_host_chunk_for_test(
        make_chunk(5u, "filler3", {10, 20, 30, 9301, 9302, 9303}, 1040u), id5).ok(), "add c5");

    const auto sel_hit = bank.select_chunks({10, 20, 7001, 7002, 555}, 2u, 1.0f, 16u);
    check(!sel_hit.zero_fired, "kurogane query must fire");
    check(!sel_hit.chunk_ids.empty() && sel_hit.chunk_ids[0] == id1, "kurogane chunk must rank first");

    const auto sel_zero = bank.select_chunks({10, 20, 30, 44444, 44445, 44446}, 2u, 1.0f, 16u);
    check(sel_zero.zero_fired && sel_zero.chunk_ids.empty(), "general query must zero-fire");

    const std::string bank_path =
        "/tmp/test_kv_bank_" + std::to_string(static_cast<long>(getpid())) + ".sfkvbank";
    check(bank.save_file(bank_path).ok(), "save_file ok");

    MuseKvBankRuntime loaded;
    check(loaded.load_file(bank_path).ok(), "load_file ok");
    std::filesystem::remove(bank_path);

    const auto ls = loaded.snapshot();
    check(ls.total_chunks == 5u && ls.live_chunks == 5u && ls.live_pages == 25u, "loaded snapshot matches");
    const auto lsel = loaded.select_chunks({10, 8001, 8002, 200}, 2u, 1.0f, 16u);
    check(!lsel.zero_fired && lsel.chunk_ids[0] == id2, "loaded select_chunks works");

    check(loaded.set_tombstone_by_tag("kurogane", true) == 1u, "tombstone by tag");
    const auto sel_tomb = loaded.select_chunks({7001, 7002, 7003}, 2u, 1.0f, 16u);
    check(sel_tomb.zero_fired, "tombstoned chunk must not be selected");

    const auto cmp = loaded.compact(11u);
    check(cmp.removed_tombstones == 1u, "compact removed 1 tombstone");
    check(cmp.remaining_pages <= 11u, "compact enforced max_live_pages");
    check(cmp.evicted_lru >= 2u, "compact LRU-evicted oldest unhit chunks");

    const auto list = loaded.list_chunks();
    bool zenith_survived = false;
    for (const auto& item : list) {
        if (item.chunk_id == id2) zenith_survived = true;
    }
    check(zenith_survived, "recently hit zenith chunk must survive LRU compaction");

    const auto hot = loaded.export_hot_chunks(1u, 8u);
    check(hot.size() == 1u && hot[0].chunk_id == id2 && hot[0].hit_count >= 1u && !hot[0].token_ids.empty(),
          "export_hot_chunks must return hit zenith chunk with token_ids");

    check(loaded.clear(nullptr).ok(), "clear ok");
    check(loaded.shutdown().ok(), "shutdown ok");
    check(bank.shutdown().ok(), "bank shutdown ok");

    std::printf("test_muse_glimmer_kv_bank_cpu: PASS\n");
    return 0;
}
