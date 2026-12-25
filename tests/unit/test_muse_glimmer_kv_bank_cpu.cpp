#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>

#include <algorithm>
#include <cmath>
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

std::vector<float> make_unit_centroid(std::uint32_t dim_a, float wa, std::uint32_t dim_b, float wb) {
    using namespace shelf::muse_glimmer;
    std::vector<float> v(
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaHeadDim, 0.0f);
    const float inv = 1.0f / std::sqrt(wa * wa + wb * wb);
    for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
        float* row = v.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        row[dim_a % kMuseQsaHeadDim] = wa * inv;
        if (dim_b != dim_a) {
            row[dim_b % kMuseQsaHeadDim] = wb * inv;
        }
    }
    return v;
}

shelf::muse_glimmer::MuseKvBankChunk make_chunk(
    std::uint32_t pages,
    std::string tag,
    std::vector<std::int32_t> toks,
    std::uint64_t ts,
    shelf::muse_glimmer::MuseKvBankRole role = shelf::muse_glimmer::MuseKvBankRole::User,
    std::vector<std::string> entity_keys = {},
    std::vector<float> centroid = {}) {
    shelf::muse_glimmer::MuseKvBankChunk c{};
    c.timestamp_unix = ts;
    c.num_pages = pages;
    c.page_tokens = 16u;
    c.num_layers = 13u;
    c.kv_heads = 4u;
    c.head_dim = 128u;
    c.k_bytes_per_page = 64u;
    c.v_bytes_per_page = 64u;
    c.role = role;
    c.tag = std::move(tag);
    c.entity_keys = std::move(entity_keys);
    c.token_ids = std::move(toks);
    c.k_bytes.assign(static_cast<std::size_t>(c.num_layers) * pages * 64u, 0x3Au);
    c.v_bytes.assign(static_cast<std::size_t>(c.num_layers) * pages * 64u, 0x5Bu);
    if (!centroid.empty()) {
        c.has_qsa = true;
        c.qsa_centroid = std::move(centroid);
    }
    return c;
}

bool has_key(const std::vector<std::string>& keys, const std::string& target) {
    return std::find(keys.begin(), keys.end(), target) != keys.end();
}

}

int main() {
    using namespace shelf::muse_glimmer;

    MuseKvBankRuntime bank;
    check(!bank.mount_active(), "default unmounted");
    check(!bank.capture_armed(), "default unarmed");
    check(bank.mounted_tokens() == 0u, "default mounted_tokens 0");

    check(kv_bank_can_tombstone(MuseKvBankRole::User, MuseKvBankRole::User), "U can tombstone U");
    check(kv_bank_can_tombstone(MuseKvBankRole::User, MuseKvBankRole::Tool), "U can tombstone T");
    check(kv_bank_can_tombstone(MuseKvBankRole::Tool, MuseKvBankRole::Tool), "T can tombstone T");
    check(!kv_bank_can_tombstone(MuseKvBankRole::Tool, MuseKvBankRole::User), "T cannot tombstone U");
    check(parse_kv_bank_role("tool") == MuseKvBankRole::Tool, "parse tool role");
    check(parse_kv_bank_role("USER") == MuseKvBankRole::User, "parse user role");

    {
        const auto keys = extract_kv_bank_entity_keys(
            "Deployment notes:\nserver_port = 47192 config=/etc/shelf/app.conf endpoint http://127.0.0.1:47192/v1/api ポート：51000");
        check(!has_key(keys, "notes"), "heading colon at EOL must not be extracted as key");
        check(has_key(keys, "server_port"), "extract key=val lhs");
        check(has_key(keys, "47192"), "extract port literal");
        check(has_key(keys, "/etc/shelf/app.conf"), "extract file path");
        check(has_key(keys, "127.0.0.1"), "extract ipv4");
        check(has_key(keys, "127.0.0.1:47192"), "extract host:port");
        check(has_key(keys, "ポート"), "extract Japanese key before fullwidth colon");
        check(has_key(keys, "51000"), "extract 5-digit literal");
    }

    bank.arm_capture(1u, 18u, true, "kurogane", true, 0.9f);
    check(bank.capture_armed(), "armed after arm_capture");
    bank.disarm_capture();
    check(!bank.capture_armed(), "disarmed after disarm_capture");

    std::uint64_t id1 = 0u, id2 = 0u, id3 = 0u, id4 = 0u, id5 = 0u;
    check(bank.add_host_chunk_for_test(
        make_chunk(4u, "kurogane", {10, 20, 30, 7001, 7002, 7003, 100}, 1000u,
                   MuseKvBankRole::User, {"server_port", "/etc/shelf/app.conf"}), id1).ok(), "add c1");
    check(bank.add_host_chunk_for_test(
        make_chunk(6u, "zenith", {10, 20, 30, 8001, 8002, 8003, 200}, 1010u,
                   MuseKvBankRole::Tool, {"zenith_url"}), id2).ok(), "add c2");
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
    {
        const auto loaded_list = loaded.list_chunks();
        bool found_c1 = false;
        bool found_c2 = false;
        for (const auto& item : loaded_list) {
            if (item.chunk_id == id1) {
                found_c1 = true;
                check(item.role == MuseKvBankRole::User, "persisted c1 role is user");
                check(has_key(item.entity_keys, "server_port") &&
                      has_key(item.entity_keys, "/etc/shelf/app.conf"),
                      "persisted c1 entity_keys restored");
            }
            if (item.chunk_id == id2) {
                found_c2 = true;
                check(item.role == MuseKvBankRole::Tool, "persisted c2 role is tool");
                check(has_key(item.entity_keys, "zenith_url"), "persisted c2 entity_keys restored");
            }
        }
        check(found_c1 && found_c2, "persisted chunks present");
    }

    const auto lsel = loaded.select_chunks({10, 8001, 8002, 200}, 2u, 1.0f, 16u);
    check(!lsel.zero_fired && lsel.chunk_ids[0] == id2 && lsel.selected_tool_chunks == 1u,
          "loaded select_chunks works");

    check(!loaded.set_tombstone(id1, true, MuseKvBankRole::Tool),
          "tool cannot tombstone user chunk by id");
    check(loaded.set_tombstone_by_tag("kurogane", true, MuseKvBankRole::Tool) == 0u,
          "tool cannot tombstone user chunk by tag");
    check(loaded.set_tombstone_by_tag("kurogane", true, MuseKvBankRole::User) == 1u,
          "user can tombstone user chunk by tag");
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
    check(hot.size() == 1u && hot[0].chunk_id == id2 && hot[0].hit_count >= 1u &&
          hot[0].role == MuseKvBankRole::Tool && !hot[0].token_ids.empty(),
          "export_hot_chunks must return hit zenith chunk with role and token_ids");

    {
        MuseKvBankRuntime cap_bank;
        for (std::uint32_t bg = 0u; bg < 20u; ++bg) {
            std::uint64_t bg_id = 0u;
            const std::int32_t base = 30000 + static_cast<std::int32_t>(bg * 10u);
            check(cap_bank.add_host_chunk_for_test(
                make_chunk(2u, "bg", {base, base + 1, base + 2, base + 3}, 50u + bg, MuseKvBankRole::User),
                bg_id).ok(), "bg");
        }
        std::uint64_t t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u, u1 = 0u, u2 = 0u;
        check(cap_bank.add_host_chunk_for_test(
            make_chunk(2u, "t1", {6001, 6002, 6003, 6004, 6005}, 100u, MuseKvBankRole::Tool), t1).ok(), "t1");
        check(cap_bank.add_host_chunk_for_test(
            make_chunk(2u, "t2", {6001, 6002, 6003, 6004, 6006}, 101u, MuseKvBankRole::Tool), t2).ok(), "t2");
        check(cap_bank.add_host_chunk_for_test(
            make_chunk(2u, "t3", {6001, 6002, 6003, 6004, 6007}, 102u, MuseKvBankRole::Tool), t3).ok(), "t3");
        check(cap_bank.add_host_chunk_for_test(
            make_chunk(2u, "t4", {6001, 6002, 6003, 6004, 6008}, 103u, MuseKvBankRole::Tool), t4).ok(), "t4");
        check(cap_bank.add_host_chunk_for_test(
            make_chunk(2u, "u1", {6001, 6002, 6101, 6102}, 104u, MuseKvBankRole::User), u1).ok(), "u1");
        check(cap_bank.add_host_chunk_for_test(
            make_chunk(2u, "u2", {6001, 6002, 6201, 6202}, 105u, MuseKvBankRole::User), u2).ok(), "u2");

        const auto sel = cap_bank.select_chunks({6001, 6002, 6003, 6004}, 4u, 0.5f, 32u);
        check(sel.chunk_ids.size() == 4u, "top_k=4 selects 4 chunks");
        check(sel.selected_tool_chunks == 2u, "default tool cap limits tool chunks to top_k/2");
        bool has_u1 = std::find(sel.chunk_ids.begin(), sel.chunk_ids.end(), u1) != sel.chunk_ids.end();
        bool has_u2 = std::find(sel.chunk_ids.begin(), sel.chunk_ids.end(), u2) != sel.chunk_ids.end();
        check(has_u1 && has_u2, "user chunks fill remaining slots after tool cap");

        const auto sel_no_tool = cap_bank.select_chunks({6001, 6002, 6003, 6004}, 4u, 0.5f, 32u, 0u);
        check(sel_no_tool.selected_tool_chunks == 0u && sel_no_tool.chunk_ids.size() == 2u,
              "explicit max_tool_chunks=0 excludes all tool chunks");
    }

    {
        MuseKvBankRuntime tomb_bank;
        const auto c_vec_a = make_unit_centroid(0u, 1.0f, 1u, 0.0f);
        const auto c_vec_a_near = make_unit_centroid(0u, 0.99f, 1u, 0.14f);
        const auto c_vec_b = make_unit_centroid(2u, 1.0f, 3u, 0.0f);

        std::uint64_t u_api = 0u, u_db = 0u, t_api = 0u, u_api_v2 = 0u, t_api_v2 = 0u, u_other_vec = 0u;
        check(tomb_bank.add_host_chunk_for_test(
            make_chunk(2u, "api", {7101, 7102}, 200u, MuseKvBankRole::User, {"api_port", "/etc/api.conf"}, c_vec_a),
            u_api).ok(), "u_api");
        check(tomb_bank.add_host_chunk_for_test(
            make_chunk(2u, "db", {7201, 7202}, 201u, MuseKvBankRole::User, {"db_port", "/etc/db.conf"}, c_vec_a),
            u_db).ok(), "u_db");
        check(tomb_bank.add_host_chunk_for_test(
            make_chunk(2u, "api_tool", {7301, 7302}, 202u, MuseKvBankRole::Tool, {"api_port"}, c_vec_a),
            t_api).ok(), "t_api");

        MuseKvBankIngestOptions opt{};
        opt.auto_tombstone_qsa_th = 0.90f;
        opt.auto_tombstone_require_key_match = true;

        check(tomb_bank.add_host_chunk_with_options(
            make_chunk(2u, "api_tool_upd", {7311, 7312}, 203u, MuseKvBankRole::Tool, {"api_port"}, c_vec_a_near),
            opt, t_api_v2).ok(), "t_api_v2");
        {
            const auto items = tomb_bank.list_chunks();
            for (const auto& it : items) {
                if (it.chunk_id == u_api) check(!it.tombstone, "tool ingest must NOT tombstone user u_api");
                if (it.chunk_id == u_db) check(!it.tombstone, "key mismatch must NOT tombstone u_db");
                if (it.chunk_id == t_api) check(it.tombstone, "tool ingest tombstones matching tool t_api");
            }
        }

        check(tomb_bank.add_host_chunk_with_options(
            make_chunk(2u, "api_ortho", {7401, 7402}, 204u, MuseKvBankRole::User, {"api_port"}, c_vec_b),
            opt, u_other_vec).ok(), "u_other_vec");
        {
            const auto items = tomb_bank.list_chunks();
            for (const auto& it : items) {
                if (it.chunk_id == u_api) check(!it.tombstone, "low centroid sim must NOT tombstone u_api");
            }
        }

        check(tomb_bank.add_host_chunk_with_options(
            make_chunk(2u, "api_v2", {7501, 7502}, 205u, MuseKvBankRole::User, {"api_port"}, c_vec_a_near),
            opt, u_api_v2).ok(), "u_api_v2");
        {
            const auto items = tomb_bank.list_chunks();
            for (const auto& it : items) {
                if (it.chunk_id == u_api) check(it.tombstone, "user ingest with centroid+key tombstones old u_api");
                if (it.chunk_id == t_api_v2) check(it.tombstone, "user ingest with centroid+key tombstones tool t_api_v2");
                if (it.chunk_id == u_db) check(!it.tombstone, "user ingest with api_port must NOT tombstone u_db");
                if (it.chunk_id == u_other_vec) check(!it.tombstone, "orthogonal u_other_vec must survive");
            }
        }
    }

    {
        MuseKvBankRuntime red_bank;
        const auto v_topic1 = make_unit_centroid(0u, 1.0f, 1u, 0.0f);
        const auto v_topic1_dup = make_unit_centroid(0u, 0.995f, 1u, 0.10f);
        const auto v_topic2 = make_unit_centroid(4u, 1.0f, 5u, 0.0f);
        const auto v_topic3 = make_unit_centroid(8u, 1.0f, 9u, 0.0f);

        std::uint64_t old_unique = 0u, dup_tool = 0u, rep_user = 0u, mid_unique = 0u;
        check(red_bank.add_host_chunk_for_test(
            make_chunk(4u, "old_unique", {8101, 8102}, 100u, MuseKvBankRole::User, {}, v_topic2),
            old_unique).ok(), "old_unique");
        check(red_bank.add_host_chunk_for_test(
            make_chunk(4u, "mid_unique", {8201, 8202}, 200u, MuseKvBankRole::User, {}, v_topic3),
            mid_unique).ok(), "mid_unique");
        check(red_bank.add_host_chunk_for_test(
            make_chunk(4u, "rep_user", {8301, 8302}, 300u, MuseKvBankRole::User, {}, v_topic1),
            rep_user).ok(), "rep_user");
        check(red_bank.add_host_chunk_for_test(
            make_chunk(4u, "dup_tool", {8303, 8304}, 350u, MuseKvBankRole::Tool, {}, v_topic1_dup),
            dup_tool).ok(), "dup_tool");

        const auto rcmp = red_bank.compact(12u, 0.92f);
        check(rcmp.evicted_redundant == 1u && rcmp.evicted_lru == 0u,
              "redundancy compaction must evict redundant duplicate before older unique chunk");
        check(rcmp.remaining_pages == 12u, "remaining pages matches budget");
        const auto items = red_bank.list_chunks();
        bool has_old_unique = false, has_rep_user = false, has_dup_tool = false;
        for (const auto& it : items) {
            if (it.chunk_id == old_unique) has_old_unique = true;
            if (it.chunk_id == rep_user) has_rep_user = true;
            if (it.chunk_id == dup_tool) has_dup_tool = true;
        }
        check(has_old_unique && has_rep_user && !has_dup_tool,
              "unique older chunk and user representative survive while redundant tool dup is evicted");

        const auto rcmp2 = red_bank.compact(8u, 0.92f);
        check(rcmp2.evicted_redundant == 0u && rcmp2.evicted_lru == 1u && rcmp2.remaining_pages == 8u,
              "after duplicates removed, LRU fallback evicts oldest remaining chunk");
    }

    {
        constexpr std::uint32_t kLayers = 13u;
        constexpr std::uint32_t kPages = 3u;
        constexpr std::uint32_t kPageTok = 16u;
        constexpr std::uint32_t kSlotBytes = 84u;
        constexpr std::uint32_t kRankPageBytes = kPageTok * kSlotBytes;
        constexpr std::uint32_t kFullPageBytes = kRankPageBytes * 2u;

        std::vector<std::uint8_t> r0(static_cast<std::size_t>(kLayers) * kPages * kRankPageBytes);
        std::vector<std::uint8_t> r1(static_cast<std::size_t>(kLayers) * kPages * kRankPageBytes);
        for (std::uint32_t l = 0u; l < kLayers; ++l) {
            for (std::uint32_t p = 0u; p < kPages; ++p) {
                for (std::uint32_t t = 0u; t < kPageTok; ++t) {
                    const std::size_t base =
                        ((static_cast<std::size_t>(l) * kPages + p) * kPageTok + t) * kSlotBytes;
                    for (std::uint32_t b = 0u; b < kSlotBytes; ++b) {
                        r0[base + b] = static_cast<std::uint8_t>((l * 17u + p * 31u + t * 7u + b) & 0xFFu);
                        r1[base + b] = static_cast<std::uint8_t>((0x80u ^ (l * 23u + p * 13u + t * 11u + b)) & 0xFFu);
                    }
                }
            }
        }

        std::vector<std::uint8_t> merged;
        check(kv_bank_merge_rank_kv_bytes(
            {&r0, &r1}, kLayers, kPages, kPageTok, kRankPageBytes, merged).ok(),
            "tp=2 merge succeeds");
        check(merged.size() == static_cast<std::size_t>(kLayers) * kPages * kFullPageBytes,
              "tp=2 merged byte size matches full kv_heads=2 layout");

        std::vector<std::uint8_t> sliced0(kRankPageBytes);
        std::vector<std::uint8_t> sliced1(kRankPageBytes);
        std::vector<std::uint8_t> full_copy(kFullPageBytes);
        for (std::uint32_t l = 0u; l < kLayers; ++l) {
            for (std::uint32_t p = 0u; p < kPages; ++p) {
                const std::uint8_t* fp = merged.data() +
                    (static_cast<std::size_t>(l) * kPages + p) * kFullPageBytes;
                check(kv_bank_slice_rank_kv_page(fp, kPageTok, kFullPageBytes, 0u, 2u, sliced0.data()).ok(),
                      "slice rank 0 ok");
                check(kv_bank_slice_rank_kv_page(fp, kPageTok, kFullPageBytes, 1u, 2u, sliced1.data()).ok(),
                      "slice rank 1 ok");
                check(kv_bank_slice_rank_kv_page(fp, kPageTok, kFullPageBytes, 0u, 1u, full_copy.data()).ok(),
                      "slice tp=1 full ok");
                const std::size_t roff =
                    (static_cast<std::size_t>(l) * kPages + p) * kRankPageBytes;
                check(std::equal(sliced0.begin(), sliced0.end(), r0.begin() + static_cast<std::ptrdiff_t>(roff)),
                      "rank 0 round-trip matches bit-for-bit");
                check(std::equal(sliced1.begin(), sliced1.end(), r1.begin() + static_cast<std::ptrdiff_t>(roff)),
                      "rank 1 round-trip matches bit-for-bit");
                check(std::equal(full_copy.begin(), full_copy.end(), fp),
                      "tp=1 full slice matches merged page bit-for-bit");
            }
        }

        check(!kv_bank_slice_rank_kv_page(merged.data(), kPageTok, kFullPageBytes, 2u, 2u, sliced0.data()).ok(),
              "out-of-range tp_rank must be rejected");
        check(!kv_bank_merge_rank_kv_bytes({&r0}, kLayers, kPages, kPageTok, kRankPageBytes + 1u, merged).ok(),
              "misaligned rank_bytes_per_page must be rejected");
    }

    check(loaded.clear(nullptr).ok(), "clear ok");
    check(loaded.shutdown().ok(), "shutdown ok");
    check(bank.shutdown().ok(), "bank shutdown ok");

    std::printf("test_muse_glimmer_kv_bank_cpu: PASS\n");
    return 0;
}
