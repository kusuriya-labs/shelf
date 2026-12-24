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

struct TestSfl2mHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t query_dim;
    std::uint32_t rank;
    std::uint32_t num_clusters;
    std::uint32_t num_entries;
    std::uint32_t max_steps;
    float default_alpha;
    float tau_sim;
    float tau_margin;
    std::uint32_t flags;
    std::uint32_t reserved[3];
};
static_assert(sizeof(TestSfl2mHeader) == 64u);

bool write_synthetic_sfl2m(const std::string& path) {
    constexpr std::uint32_t kHidden = shelf::muse_glimmer::kFrankenHiddenDim;
    constexpr std::uint32_t kQDim = 128u;
    constexpr std::uint32_t kRank = 128u;
    constexpr std::uint32_t kClusters = 2u;
    constexpr std::uint32_t kEntries = 4u;
    constexpr std::uint32_t kSteps = 4u;
    TestSfl2mHeader hdr{};
    std::memcpy(hdr.magic, "SFL2M001", 8u);
    hdr.version = 1u;
    hdr.hidden_size = kHidden;
    hdr.query_dim = kQDim;
    hdr.rank = kRank;
    hdr.num_clusters = kClusters;
    hdr.num_entries = kEntries;
    hdr.max_steps = kSteps;
    hdr.default_alpha = 2.5f;
    hdr.tau_sim = 0.72f;
    hdr.tau_margin = 0.18f;
    hdr.flags = 1u;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    std::vector<std::uint16_t> wq(static_cast<std::size_t>(kQDim) * kHidden, 0u);
    std::vector<std::uint16_t> wo(static_cast<std::size_t>(kHidden) * kRank, 0u);
    std::vector<std::int8_t> ci8(static_cast<std::size_t>(kClusters) * kQDim, 1);
    std::vector<float> csc(kClusters, 0.1f);
    std::vector<std::uint32_t> coff{0u, 2u, 4u};
    std::vector<std::int8_t> ki8(static_cast<std::size_t>(kEntries) * kQDim, 1);
    std::vector<float> ksc(kEntries, 0.1f);
    std::vector<std::uint32_t> nst(kEntries, 2u);
    std::vector<std::int32_t> stk(static_cast<std::size_t>(kEntries) * kSteps, 42);
    std::vector<std::int8_t> vi8(static_cast<std::size_t>(kEntries) * kSteps * kRank, 2);
    std::vector<float> vsc(static_cast<std::size_t>(kEntries) * kSteps, 0.1f);
    ofs.write(reinterpret_cast<const char*>(wq.data()), static_cast<std::streamsize>(wq.size() * 2u));
    ofs.write(reinterpret_cast<const char*>(wo.data()), static_cast<std::streamsize>(wo.size() * 2u));
    ofs.write(reinterpret_cast<const char*>(ci8.data()), static_cast<std::streamsize>(ci8.size()));
    ofs.write(reinterpret_cast<const char*>(csc.data()), static_cast<std::streamsize>(csc.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(coff.data()), static_cast<std::streamsize>(coff.size() * sizeof(std::uint32_t)));
    ofs.write(reinterpret_cast<const char*>(ki8.data()), static_cast<std::streamsize>(ki8.size()));
    ofs.write(reinterpret_cast<const char*>(ksc.data()), static_cast<std::streamsize>(ksc.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(nst.data()), static_cast<std::streamsize>(nst.size() * sizeof(std::uint32_t)));
    ofs.write(reinterpret_cast<const char*>(stk.data()), static_cast<std::streamsize>(stk.size() * sizeof(std::int32_t)));
    ofs.write(reinterpret_cast<const char*>(vi8.data()), static_cast<std::streamsize>(vi8.size()));
    ofs.write(reinterpret_cast<const char*>(vsc.data()), static_cast<std::streamsize>(vsc.size() * sizeof(float)));
    return static_cast<bool>(ofs);
}

bool write_synthetic_vocab_json(const std::string& path) {
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) return false;
    ofs << R"({"model":{"vocab":{"What":1," is":2," the":3," policy":4," for":5," spills":6,"?":7," Kurogane":8,"-":9,"8":10," UTF":11," 4":12,"bit":13," ":14,"\u30af\u30ed\u30ac\u30cd":15," RDNA4":16}},"added_tokens":[]})";
    return static_cast<bool>(ofs);
}

struct TestSfmpHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t ple_dim;
    std::uint32_t num_heads;
    std::uint32_t gate_dim;
    std::uint32_t conv_width;
    std::uint64_t num_slots;
    std::uint64_t table_offset;
    std::uint32_t inject_layer;
    float default_alpha;
    float gate_scale;
    float gate_bias;
};
static_assert(sizeof(TestSfmpHeader) == 64u);

bool write_synthetic_sfmp(const std::string& path, std::uint64_t num_slots) {
    constexpr std::uint32_t kHidden = shelf::muse_glimmer::kFrankenHiddenDim;
    constexpr std::uint32_t kPleDim = 1024u;
    constexpr std::uint32_t kHeads = 8u;
    constexpr std::uint32_t kGateDim = 64u;
    constexpr std::uint32_t kConvW = 4u;
    constexpr std::uint32_t kHeadDim = kPleDim / kHeads;
    constexpr std::uint32_t kSlotStride = ((4u + kHeadDim / 2u) + 7u) & ~7u;
    const std::size_t wv_b = static_cast<std::size_t>(kHidden) * kPleDim * 2u;
    const std::size_t wk_b = static_cast<std::size_t>(kGateDim) * kPleDim * 2u;
    const std::size_t wq_b = static_cast<std::size_t>(kGateDim) * kHidden * 2u;
    const std::size_t cw_b = static_cast<std::size_t>(kConvW) * kPleDim * 4u;
    const std::size_t lut_b = 16u * 4u;
    const std::uint64_t tbl_off = ((sizeof(TestSfmpHeader) + wv_b + wk_b + wq_b + cw_b + lut_b) + 63u) & ~63ULL;
    TestSfmpHeader hdr{};
    std::memcpy(hdr.magic, "SFMP0001", 8u);
    hdr.version = 1u;
    hdr.hidden_size = kHidden;
    hdr.ple_dim = kPleDim;
    hdr.num_heads = kHeads;
    hdr.gate_dim = kGateDim;
    hdr.conv_width = kConvW;
    hdr.inject_layer = 1u;
    hdr.num_slots = num_slots;
    hdr.default_alpha = 0.25f;
    hdr.gate_scale = 4.0f;
    hdr.gate_bias = 0.0f;
    hdr.table_offset = tbl_off;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    std::vector<std::uint8_t> zeros(tbl_off - sizeof(TestSfmpHeader), 0u);
    ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    const std::uint64_t total_size = tbl_off + num_slots * kSlotStride;
    ofs.seekp(static_cast<std::streamoff>(total_size - 1u));
    const char z = 0;
    ofs.write(&z, 1);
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

    {
        const std::string sem_path =
            "/tmp/test_franken_ple_l2_" + std::to_string(static_cast<long>(getpid())) + ".sfl2m";
        const std::string voc_path =
            "/tmp/test_franken_ple_voc_" + std::to_string(static_cast<long>(getpid())) + ".json";
        if (!write_synthetic_sfl2m(sem_path) || !write_synthetic_vocab_json(voc_path)) {
            return fail("failed to write synthetic SFL2M001 or vocab");
        }
        auto vst = rt.load_muse_vocab(voc_path);
        auto sst = rt.load_semantic_l2_file(sem_path, -1);
        std::filesystem::remove(sem_path);
        std::filesystem::remove(voc_path);
        if (!vst.ok() || !sst.ok()) return fail("load_muse_vocab or load_semantic_l2_file failed");
        if (!rt.semantic_l2_loaded() || rt.semantic_l2_num_entries() != 4u ||
            rt.semantic_l2_num_clusters() != 2u || rt.semantic_l2_query_dim() != 128u) {
            return fail("SFL2M001 metadata mismatch");
        }

        const std::int32_t foil_en[6] = {1, 2, 8, 9, 10, 7};
        if (!rt.contains_unknown_entity_for_test(foil_en, 6u)) {
            return fail("Guard 2 must block Kurogane-8");
        }
        const std::int32_t foil_ja[4] = {14, 15, 10, 7};
        if (!rt.contains_unknown_entity_for_test(foil_ja, 4u)) {
            return fail("Guard 2 must block katakana+digit foil");
        }
        const std::int32_t ok_abs[7] = {1, 2, 3, 4, 5, 6, 7};
        if (rt.contains_unknown_entity_for_test(ok_abs, 7u)) {
            return fail("Guard 2 must allow entity-less abstract query");
        }
        const std::int32_t ok_tech[6] = {1, 2, 11, 9, 10, 16};
        if (rt.contains_unknown_entity_for_test(ok_tech, 6u)) {
            return fail("Guard 2 must allow UTF-8 and RDNA4 technical terms");
        }

        auto pcfg = rt.config();
        pcfg.delta_ple_enabled = false;
        pcfg.semantic_l2_enabled = true;
        pcfg.semantic_l2_alpha = 2.5f;
        rt.set_config(pcfg);
        rt.reset_sequence();
        rt.reset_stats();
        if (rt.prepare_host_step_for_test(0, foil_en, 6u, 0u, 1u, 1u, nullptr, false, false)) {
            return fail("Guard 2 must suppress L2 staging on unknown entity foil");
        }
        const auto st_after_foil = rt.stats();
        if (st_after_foil.sem_l2_blocked_unknown_entity != 1u) {
            return fail("Guard 2 must increment sem_l2_blocked_unknown_entity");
        }
        const auto fb = rt.drain_feedback(-1);
        if (fb.empty() || fb[0].kind != 3u) {
            return fail("Guard 2 block must record feedback ring entry");
        }
        rt.reset_sequence();
        if (!rt.prepare_host_step_for_test(0, ok_abs, 7u, 0u, 1u, 1u, nullptr, false, false)) {
            return fail("Entity-less abstract query must stage L2 semantic dispatch");
        }
        rt.clear_staged_step(0);
    }

    {
        const std::string sh_path =
            "/tmp/test_franken_ple_sfmp_" + std::to_string(static_cast<long>(getpid())) + ".sfmp";
        constexpr std::uint64_t kShSlots = 262144u;
        if (!write_synthetic_sfmp(sh_path, kShSlots)) {
            return fail("failed to write synthetic SFMP0001");
        }
        auto shst = rt.load_shallow_ple_file(sh_path, -1);
        std::filesystem::remove(sh_path);
        if (!shst.ok()) return fail("load_shallow_ple_file failed");
        if (!rt.shallow_ple_loaded() || !rt.shallow_ple_is_mmap() ||
            rt.shallow_ple_num_slots() != kShSlots || rt.shallow_ple_dim() != 1024u ||
            rt.shallow_ple_inject_layer() != 1u) {
            return fail("SFMP0001 metadata mismatch");
        }
        auto pcfg = rt.config();
        pcfg.shallow_ple_enabled = true;
        pcfg.shallow_ple_shuffled = false;
        rt.set_config(pcfg);
        if (!rt.shallow_ple_active()) return fail("shallow_ple_active must be true when enabled");
        pcfg.shallow_ple_enabled = false;
        rt.set_config(pcfg);
        if (rt.shallow_ple_active()) return fail("shallow_ple_active must be false when disabled");
    }

    {
        const std::string ch_path =
            "/tmp/test_franken_ple_channel_" + std::to_string(static_cast<long>(getpid())) + ".sfdple";
        const std::int32_t ent[2] = {7701, 7702};
        const std::int32_t term_tok = 9709;
        if (!write_synthetic_sfdple(ch_path, ent, term_tok)) {
            return fail("failed to write channel test sfdple");
        }
        auto lst = rt.load_delta_ple_file(ch_path, -1);
        std::filesystem::remove(ch_path);
        if (!lst.ok()) return fail("channel test load_delta_ple_file failed");

        auto pcfg = rt.config();
        pcfg.delta_ple_enabled = true;
        pcfg.delta_ple_alpha = 2.0f;
        pcfg.semantic_l2_enabled = false;
        rt.set_config(pcfg);
        rt.reset_sequence();

        const std::int32_t prompt[8] = {200022, 500, 200023, 7701, 7702, 200008, 200022, 140680};
        if (rt.prepare_host_step_for_test(0, prompt, 8u, 0u, 1u, 1u, nullptr, false, false)) {
            return fail("L1 must be suppressed during assistant channel header");
        }
        std::vector<std::int32_t> think_toks = {328, 19669, 200023};
        for (int i = 0; i < 45; ++i) think_toks.push_back(3000 + i);
        std::uint32_t pos = 8u;
        for (std::int32_t t : think_toks) {
            if (rt.prepare_host_step_for_test(0, &t, 1u, pos++, 1u, 1u, nullptr, false, false)) {
                return fail("L1 must be suppressed during to=self thinking channel");
            }
        }
        const std::int32_t switch_hdr[5] = {200007, 200022, 140680, 328, 76976};
        for (std::int32_t t : switch_hdr) {
            if (rt.prepare_host_step_for_test(0, &t, 1u, pos++, 1u, 1u, nullptr, false, false)) {
                return fail("L1 must remain suppressed before to=user <|message|>");
            }
        }
        const std::int32_t msg_tok = 200023;
        if (!rt.prepare_host_step_for_test(0, &msg_tok, 1u, pos++, 1u, 1u, nullptr, false, false)) {
            return fail("L1 must fire right after to=user <|message|> using current turn recent_ents");
        }
        rt.clear_staged_step(0);

        rt.reset_sequence();
        const std::int32_t s0_prompt[8] = {200022, 500, 200023, 7701, 7702, 200008, 200022, 140680};
        const std::int32_t s1_prompt[8] = {200022, 500, 200023, 8801, 8802, 200008, 200022, 140680};
        rt.seed_prompt_tokens(s0_prompt, 8u, 0u);
        rt.seed_prompt_tokens(s1_prompt, 8u, 1u);
        const std::int32_t b_think[2] = {328, 328};
        const std::uint32_t b_slots[2] = {0u, 1u};
        const std::uint32_t b_pos1[2] = {8u, 8u};
        if (rt.prepare_host_batch_step_for_test(0, b_think, b_slots, b_pos1, 2u, b_slots, 2u, false)) {
            return fail("multi-slot batch must stay suppressed during header/think");
        }
        const std::int32_t b_user[2] = {76976, 76976};
        const std::uint32_t b_pos2[2] = {9u, 9u};
        if (rt.prepare_host_batch_step_for_test(0, b_user, b_slots, b_pos2, 2u, b_slots, 2u, false)) {
            return fail("multi-slot batch must stay suppressed before <|message|>");
        }
        const std::int32_t b_msg[2] = {200023, 200023};
        const std::uint32_t b_pos3[2] = {10u, 10u};
        if (!rt.prepare_host_batch_step_for_test(0, b_msg, b_slots, b_pos3, 2u, b_slots, 2u, false)) {
            return fail("multi-slot batch must fire for slot 0 even with concurrent slot 1");
        }
        rt.clear_staged_step(0);

        rt.reset_sequence();
        const std::int32_t turn2_prompt[21] = {
            200022, 500, 200023, 7701, 7702, 200008,
            200022, 140680, 328, 76976, 200023, term_tok, 200008,
            200022, 500, 200023, 6001, 6002, 200008, 200022, 140680};
        rt.seed_prompt_tokens(turn2_prompt, 21u, 0u);
        const std::int32_t t2_think[6] = {328, 19669, 200023, 7701, 7702, 200007};
        std::uint32_t p2 = 21u;
        for (std::int32_t t : t2_think) {
            if (rt.prepare_host_step_for_test(0, &t, 1u, p2++, 1u, 1u, nullptr, false, false, 0u)) {
                return fail("turn 2 thinking must remain suppressed");
            }
        }
        const std::int32_t t2_ans_hdr[5] = {200022, 140680, 328, 76976, 200023};
        for (std::int32_t t : t2_ans_hdr) {
            if (rt.prepare_host_step_for_test(0, &t, 1u, p2++, 1u, 1u, nullptr, false, false, 0u)) {
                return fail("turn 2 must not refire already answered entity even if mentioned in thought");
            }
        }
        rt.clear_staged_step(0);

        rt.reset_sequence();
        const std::int32_t tr_prompt[13] = {
            200022, 500, 200023, 7701, 7702, 200008,
            200022, 140680, 328, 76976, 200023, 9001, 9002};
        rt.seed_prompt_tokens(tr_prompt, 11u, 0u);
        const std::int32_t tr_toks[3] = {200023, 9999, term_tok};
        const std::uint32_t tr_rope[3] = {10u, 11u, 11u};
        const std::int32_t tr_parent[3] = {-1, 0, 0};
        if (!rt.prepare_host_step_for_test(0, tr_toks, 3u, 10u, 3u, 1u, tr_rope, true, false, 0u, tr_parent)) {
            return fail("tree verify with side branch must fire on valid nodes");
        }
        rt.clear_staged_step(0);
    }

    if (!rt.shutdown().ok()) return fail("shutdown failed");
    std::printf("test_muse_glimmer_franken_ple_cpu: OK\n");
    return 0;
}
