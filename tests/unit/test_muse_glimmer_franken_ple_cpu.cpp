#include <shelf/models/muse_glimmer/franken_ple.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

std::uint64_t test_splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

std::uint64_t test_hash_ngram(const std::int32_t* toks, std::uint32_t n) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL ^ (static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
    for (std::uint32_t i = 0u; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i]));
        h = test_splitmix64(h);
    }
    return h == 0u ? 1u : h;
}

struct TestSfdpleHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t num_slots;
    std::uint32_t rank;
    std::uint32_t hidden_size;
    float default_alpha;
    std::uint32_t reserved[8];
};

bool write_synthetic_sfdple(const std::string& path, const std::int32_t ent[2], std::int32_t term_tok) {
    constexpr std::uint32_t kSlots = 1024u;
    TestSfdpleHeader hdr{};
    std::memcpy(hdr.magic, "SFDPLE01", 8u);
    hdr.version = 1u;
    hdr.num_slots = kSlots;
    hdr.rank = shelf::muse_glimmer::kDeltaPleRank;
    hdr.hidden_size = shelf::muse_glimmer::kFrankenHiddenDim;
    hdr.default_alpha = 2.0f;

    std::vector<shelf::bf16_t> w_out(
        static_cast<std::size_t>(shelf::muse_glimmer::kFrankenHiddenDim) * shelf::muse_glimmer::kDeltaPleRank,
        shelf::bf16_t{0u});
    std::vector<shelf::muse_glimmer::DeltaPleSlot> slots(kSlots);
    const std::uint64_t ent_sig = test_hash_ngram(ent, 2u);
    auto& e = slots[ent_sig % kSlots];
    e.key_sig = ent_sig;
    e.scale = 0.5f;
    e.val_i8[0] = 4;

    const std::uint64_t tail_h = test_hash_ngram(&term_tok, 1u);
    const std::uint64_t term_sig = test_splitmix64(ent_sig ^ tail_h);
    auto& t = slots[term_sig % kSlots];
    t.key_sig = term_sig;
    t.scale = 0.0f;

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(w_out.data()),
              static_cast<std::streamsize>(w_out.size() * sizeof(shelf::bf16_t)));
    ofs.write(reinterpret_cast<const char*>(slots.data()),
              static_cast<std::streamsize>(slots.size() * sizeof(shelf::muse_glimmer::DeltaPleSlot)));
    return static_cast<bool>(ofs);
}

struct TestSfdpleV2Header {
    char magic[8];
    std::uint32_t version;
    std::uint32_t rank;
    std::uint32_t hidden_size;
    std::uint32_t gate_dim;
    std::uint32_t way_count;
    float default_alpha;
    std::uint64_t num_slots;
    float gate_tau;
    std::uint32_t flags;
    std::uint64_t table_offset;
    std::uint32_t reserved[2];
};

bool write_synthetic_sfdple_v2(
    const std::string& path,
    std::uint64_t num_slots,
    const std::int32_t ent[2],
    const std::int32_t ent_col[2]) {
    constexpr std::uint32_t kRank = 256u;
    constexpr std::uint32_t kGate = 64u;
    constexpr std::uint32_t kWays = 4u;
    constexpr std::uint32_t kStride = ((16u + kRank + kGate + 7u) & ~7u);
    const std::size_t w_bytes = static_cast<std::size_t>(shelf::muse_glimmer::kFrankenHiddenDim) * kRank * sizeof(shelf::bf16_t);
    const std::size_t g_bytes = static_cast<std::size_t>(kGate) * shelf::muse_glimmer::kFrankenHiddenDim * sizeof(shelf::bf16_t);
    const std::uint64_t tbl_off = ((sizeof(TestSfdpleV2Header) + w_bytes + g_bytes + 63u) & ~std::uint64_t{63u});

    TestSfdpleV2Header hdr{};
    std::memcpy(hdr.magic, "SFDPLE02", 8u);
    hdr.version = 2u;
    hdr.rank = kRank;
    hdr.hidden_size = shelf::muse_glimmer::kFrankenHiddenDim;
    hdr.gate_dim = kGate;
    hdr.way_count = kWays;
    hdr.default_alpha = 2.5f;
    hdr.num_slots = num_slots;
    hdr.gate_tau = 0.45f;
    hdr.flags = 1u;
    hdr.table_offset = tbl_off;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    std::vector<char> zeros(tbl_off - sizeof(hdr), 0);
    ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    const std::uint64_t tbl_bytes = num_slots * kStride;
    ofs.seekp(static_cast<std::streamoff>(tbl_off + tbl_bytes - 1u));
    const char z = 0;
    ofs.write(&z, 1);

    const std::uint64_t n_buckets = num_slots / kWays;
    auto write_slot = [&](std::uint64_t slot_idx, std::uint64_t sig, float vsc, float gsc, std::int8_t v0, std::int8_t k0) {
        std::vector<char> rec(kStride, 0);
        std::memcpy(rec.data(), &sig, sizeof(sig));
        std::memcpy(rec.data() + 8u, &vsc, sizeof(vsc));
        std::memcpy(rec.data() + 12u, &gsc, sizeof(gsc));
        rec[16u] = static_cast<char>(v0);
        rec[16u + kRank] = static_cast<char>(k0);
        ofs.seekp(static_cast<std::streamoff>(tbl_off + slot_idx * kStride));
        ofs.write(rec.data(), static_cast<std::streamsize>(rec.size()));
    };

    const std::uint64_t ent_sig = test_hash_ngram(ent, 2u);
    const std::uint64_t b0 = (ent_sig % n_buckets) * kWays;
    write_slot(b0 + 0u, ent_sig, 0.5f, 0.5f, 4, 100);
    write_slot(b0 + 1u, ent_sig, 0.5f, 0.5f, 8, -100);
    write_slot(b0 + 2u, ent_sig, 0.5f, 0.5f, 12, 50);

    const std::uint64_t col_sig = test_hash_ngram(ent_col, 2u);
    const std::uint64_t bc = (col_sig % n_buckets) * kWays;
    write_slot(bc + 3u, col_sig, 0.5f, 0.0f, 6, 0);
    return static_cast<bool>(ofs);
}

}

int main() {
    shelf::muse_glimmer::FrankenPleRuntime rt;
    if (rt.fast_active()) return fail("default FrankenPleRuntime must be inactive");
    if (!rt.apply_readout_injection(nullptr, 0u, false, 0, nullptr).ok()) {
        return fail("inactive apply_readout_injection must succeed as no-op");
    }

    const std::string muse_tok =
        "/home/zen/work/shelf/models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/tokenizer.json";
    const std::string q4_tok =
        "/home/zen/work/shelf/models/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8-4bpw/tokenizer.json";
    if (std::filesystem::exists(muse_tok) && std::filesystem::exists(q4_tok)) {
        shelf::muse_glimmer::CausalUtf8SuffixBridge br;
        auto st = br.load_tokenizers(muse_tok, q4_tok);
        if (!st.ok()) {
            std::fprintf(stderr, "load_tokenizers err: %s\n", st.message().c_str());
            return fail("load_tokenizers failed");
        }
        if (!br.loaded() || br.muse_vocab_size() < 200000u) {
            return fail("unexpected muse vocab size");
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::int32_t out3[3]{};
        for (int i = 0; i < 200; ++i) {
            br.push_muse_token(1000 + (i % 500));
            br.resolve_qwen4_tail3(out3);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
        std::printf("CausalUtf8SuffixBridge avg=%.2f us/tok tail3=(%d,%d,%d)\n",
                    us, out3[0], out3[1], out3[2]);
        if (out3[2] == 248044) return fail("resolved tail token should not remain eos");
    }

    {
        const std::string tmp_path =
            "/tmp/test_franken_ple_delta_" + std::to_string(static_cast<long>(getpid())) + ".sfdple";
        const std::int32_t ent[2] = {7001, 7002};
        const std::int32_t term_tok = 9009;
        if (!write_synthetic_sfdple(tmp_path, ent, term_tok)) {
            return fail("failed to write synthetic sfdple");
        }
        auto lst = rt.load_delta_ple_file(tmp_path, -1);
        std::filesystem::remove(tmp_path);
        if (!lst.ok()) return fail("load_delta_ple_file failed");

        shelf::muse_glimmer::FrankenPleConfig cfg = rt.config();
        cfg.delta_ple_enabled = true;
        cfg.delta_ple_alpha = 2.0f;
        rt.set_config(cfg);
        if (!rt.fast_active()) return fail("delta_ple should activate runtime");

        const std::int32_t miss_toks[4] = {101, 102, 103, 104};
        if (rt.prepare_host_step_for_test(0, miss_toks, 4u, 0u, 4u, 1u, nullptr, false, false)) {
            return fail("non-hit step must keep MCU lm_head active");
        }
        if (rt.has_staged_step(0)) {
            return fail("non-hit step must not leave staged state");
        }
        if (!rt.has_prepared_step(0)) {
            return fail("non-hit step must mark prepared state to prevent double sync on fallback tail");
        }
        rt.clear_staged_step(0);
        if (rt.has_prepared_step(0)) {
            return fail("clear_staged_step must clear prepared state");
        }

        const std::int32_t hit_toks[4] = {7001, 7002, 200, 201};
        if (!rt.prepare_host_step_for_test(0, hit_toks, 4u, 4u, 4u, 1u, nullptr, false, false)) {
            return fail("hit step must request tail injection");
        }
        if (!rt.has_staged_step(0) || !rt.has_prepared_step(0)) {
            return fail("hit step must stage vector and mark prepared");
        }
        rt.clear_staged_step(0);

        if (rt.prepare_host_step_for_test(0, hit_toks, 4u, 4u, 4u, 2u, nullptr, false, false)) {
            return fail("multi-request batch must bypass single-stream delta ple");
        }
        if (rt.has_staged_step(0) || rt.has_prepared_step(0)) {
            return fail("multi-request batch must leave staged and prepared false");
        }

        rt.reset_sequence();
        const std::int32_t tree_toks[6] = {10, 11, 12, 13, 7001, 7002};
        const std::uint32_t tree_rope[6] = {0u, 1u, 2u, 3u, 1u, 2u};
        if (shelf::muse_glimmer::FrankenPleRuntime::primary_chain_rows(tree_rope, 6u, true) != 4u) {
            return fail("primary_chain_rows must return 4 for branched tree");
        }
        if (rt.prepare_host_step_for_test(0, tree_toks, 6u, 0u, 6u, 1u, tree_rope, true, false)) {
            return fail("tree branch tokens beyond primary chain must not pollute chain lookup");
        }
        if (!rt.has_prepared_step(0) || rt.has_staged_step(0)) {
            return fail("tree non-hit step must mark prepared without staging");
        }
        rt.clear_staged_step(0);

        rt.reset_sequence();
        const std::int32_t term_batch[4] = {7001, 7002, 9009, 303};
        if (!rt.prepare_host_step_for_test(0, term_batch, 4u, 0u, 4u, 1u, nullptr, false, false)) {
            return fail("pre-terminal row in batch must still hit");
        }
        rt.clear_staged_step(0);
        const std::int32_t post_term[2] = {401, 402};
        if (rt.prepare_host_step_for_test(0, post_term, 2u, 4u, 2u, 1u, nullptr, false, false)) {
            return fail("completed entity must not re-fire after terminal token");
        }
        const std::int32_t rewind_toks[2] = {501, 502};
        if (!rt.prepare_host_step_for_test(0, rewind_toks, 2u, 2u, 2u, 1u, nullptr, false, false)) {
            return fail("rewinding before terminal position must restore entity hit");
        }
        rt.clear_staged_step(0);

        rt.reset_sequence();
        const std::int32_t full_prompt[6] = {10, 7001, 7002, 20, 30, 40};
        rt.seed_prompt_tokens(full_prompt, 6u);
        const std::int32_t cached_tail[1] = {40};
        if (!rt.prepare_host_step_for_test(0, cached_tail, 1u, 5u, 1u, 1u, nullptr, false, false)) {
            return fail("prefix-cache hit tail must preserve seeded entity hit");
        }
        rt.clear_staged_step(0);
    }

    {
        const std::string v2_path =
            "/tmp/test_franken_ple_v2_" + std::to_string(static_cast<long>(getpid())) + ".sfdple";
        const std::int32_t ent[2] = {8101, 8102};
        const std::int32_t ent_col[2] = {8201, 8202};
        constexpr std::uint64_t kBigSlots = 1048576u;
        if (!write_synthetic_sfdple_v2(v2_path, kBigSlots, ent, ent_col)) {
            return fail("failed to write synthetic SFDPLE02");
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto lst = rt.load_delta_ple_file(v2_path, -1);
        const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::filesystem::remove(v2_path);
        if (!lst.ok()) return fail("load_delta_ple_file SFDPLE02 failed");
        if (!rt.delta_is_mmap() || rt.delta_num_slots() != kBigSlots ||
            rt.delta_rank() != 256u || rt.delta_gate_dim() != 64u || rt.delta_way_count() != 4u) {
            return fail("SFDPLE02 metadata mismatch");
        }
        if (dt_ms > 500) {
            return fail("1M-slot SFDPLE02 mmap load exceeded 500ms");
        }

        rt.reset_sequence();
        const std::int32_t e_toks[4] = {8101, 8102, 50, 51};
        if (!rt.prepare_host_step_for_test(0, e_toks, 4u, 0u, 4u, 1u, nullptr, false, false)) {
            return fail("SFDPLE02 multi-attribute entity must hit");
        }
        rt.clear_staged_step(0);

        std::vector<std::int32_t> filler(40u, 333);
        rt.sync_tokens_for_step(0, filler.data(), 40u, 4u);
        const std::int32_t pronoun_q[2] = {600, 601};
        if (!rt.prepare_host_step_for_test(0, pronoun_q, 2u, 44u, 2u, 1u, nullptr, false, false)) {
            return fail("SFDPLE02 session entity cache must keep gated entity active beyond 32-token window");
        }
        rt.clear_staged_step(0);

        const std::int32_t col_toks[4] = {8201, 8202, 70, 71};
        if (!rt.prepare_host_step_for_test(0, col_toks, 4u, 46u, 4u, 1u, nullptr, false, false)) {
            return fail("SFDPLE02 way-3 slot must hit");
        }
        rt.clear_staged_step(0);

        rt.reset_sequence();
        std::vector<std::int32_t> long_prompt(64u, 444);
        long_prompt[2] = 8101;
        long_prompt[3] = 8102;
        rt.seed_prompt_tokens(long_prompt.data(), static_cast<std::uint32_t>(long_prompt.size()));
        const std::int32_t follow_tok[1] = {444};
        if (!rt.prepare_host_step_for_test(0, follow_tok, 1u, 63u, 1u, 1u, nullptr, false, false)) {
            return fail("seed_prompt_tokens must populate recent_ents beyond 32-token window");
        }
        rt.clear_staged_step(0);
    }

    if (!rt.shutdown().ok()) return fail("shutdown failed");
    std::printf("test_muse_glimmer_franken_ple_cpu: OK\n");
    return 0;
}
