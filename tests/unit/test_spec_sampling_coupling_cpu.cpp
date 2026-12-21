#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/spec/spec_decode.h>
#include <shelf/components/spec/spec_sampling_coupling.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace shelf::runtime;
using shelf::scheduling::SamplingConfig;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct MonteCarloSummary {
    double tv_distance = 0.0;
    double chi2 = 0.0;
    uint32_t df = 0u;
    double chi2_limit = 0.0;
    double accept_rate = 0.0;
    double theoretical_max_accept = 0.0;
    double uncoupled_greedy_accept = 0.0;
};

double compute_tv(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0.0;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        sum += std::abs(a[i] - b[i]);
    }
    return 0.5 * sum;
}

double compute_overlap(const std::vector<double>& p, const std::vector<double>& q) {
    double sum = 0.0;
    for (std::size_t i = 0u; i < p.size(); ++i) {
        sum += std::min(p[i], q[i]);
    }
    return sum;
}

double chi2_upper_bound_p001(uint32_t df) {
    if (df == 0u) return 1.0;
    const double d = static_cast<double>(df);
    const double z = 3.2905267314919255;
    const double term = 1.0 - 2.0 / (9.0 * d) + z * std::sqrt(2.0 / (9.0 * d));
    return d * term * term * term;
}

void evaluate_histogram(
    const std::vector<uint64_t>& counts,
    uint64_t trials,
    const std::vector<double>& exact_p,
    MonteCarloSummary& out) {
    std::vector<double> emp(exact_p.size(), 0.0);
    double chi2 = 0.0;
    uint32_t bins = 0u;
    for (std::size_t i = 0u; i < exact_p.size(); ++i) {
        emp[i] = static_cast<double>(counts[i]) / static_cast<double>(trials);
        const double expected = exact_p[i] * static_cast<double>(trials);
        if (expected >= 5.0) {
            const double diff = static_cast<double>(counts[i]) - expected;
            chi2 += (diff * diff) / expected;
            ++bins;
        }
    }
    out.tv_distance = compute_tv(emp, exact_p);
    out.chi2 = chi2;
    out.df = bins > 1u ? bins - 1u : 1u;
    out.chi2_limit = chi2_upper_bound_p001(out.df);
}

MonteCarloSummary run_single_step_gumbel_mc(
    const std::vector<float>& target_logits,
    const std::vector<float>& draft_logits,
    const SamplingConfig& cfg,
    uint64_t trials,
    uint64_t base_index) {
    const uint32_t vocab = static_cast<uint32_t>(target_logits.size());
    FilteredDistribution p_dist;
    FilteredDistribution q_dist;
    CHECK(build_filtered_distribution_host(target_logits.data(), vocab, cfg, p_dist).ok());
    CHECK(build_filtered_distribution_host(draft_logits.data(), vocab, cfg, q_dist).ok());

    std::vector<double> p_dense;
    std::vector<double> q_dense;
    CHECK(expand_filtered_probs_dense_host(p_dist, vocab, p_dense).ok());
    CHECK(expand_filtered_probs_dense_host(q_dist, vocab, q_dense).ok());

    int32_t greedy_draft = -1;
    SamplingConfig greedy_cfg{};
    greedy_cfg.temperature = 0.0f;
    CHECK(sample_gumbel_coupled_host(draft_logits.data(), vocab, greedy_cfg, 0u, greedy_draft).ok());

    std::vector<uint64_t> counts(vocab, 0u);
    uint64_t accepted = 0u;
    uint64_t uncoupled_accepted = 0u;

    for (uint64_t t = 0u; t < trials; ++t) {
        const uint64_t sidx = base_index + t;
        int32_t draft_tok = -1;
        int32_t target_tok = -1;
        CHECK(sample_gumbel_coupled_from_filtered_host(q_dist, cfg, sidx, draft_tok).ok());
        CHECK(sample_gumbel_coupled_from_filtered_host(p_dist, cfg, sidx, target_tok).ok());
        if (draft_tok == target_tok) ++accepted;
        if (greedy_draft == target_tok) ++uncoupled_accepted;
        CHECK(target_tok >= 0 && static_cast<uint32_t>(target_tok) < vocab);
        ++counts[static_cast<uint32_t>(target_tok)];
    }

    MonteCarloSummary out{};
    evaluate_histogram(counts, trials, p_dense, out);
    out.accept_rate = static_cast<double>(accepted) / static_cast<double>(trials);
    out.theoretical_max_accept = compute_overlap(p_dense, q_dense);
    out.uncoupled_greedy_accept =
        static_cast<double>(uncoupled_accepted) / static_cast<double>(trials);
    return out;
}

void test_statistical_exactness_and_acceptance() {
    constexpr uint32_t kVocab = 48u;
    constexpr uint64_t kTrials = 220000u;

    std::vector<float> high_ent_p(kVocab);
    std::vector<float> high_ent_q(kVocab);
    for (uint32_t v = 0u; v < kVocab; ++v) {
        high_ent_p[v] = 2.0f - 0.06f * static_cast<float>(v);
        const float perturb = ((v % 3u) == 0u ? 0.14f : ((v % 3u) == 1u ? -0.10f : 0.04f));
        high_ent_q[v] = high_ent_p[v] + perturb;
    }

    std::vector<float> low_ent_p(kVocab);
    std::vector<float> low_ent_q(kVocab);
    for (uint32_t v = 0u; v < kVocab; ++v) {
        low_ent_p[v] = (v == 0u) ? 6.0f : (v == 1u ? 5.1f : (v == 2u ? 4.3f : -1.0f - 0.1f * static_cast<float>(v)));
        low_ent_q[v] = (v == 0u) ? 5.8f : (v == 1u ? 5.25f : (v == 2u ? 4.1f : -1.0f - 0.1f * static_cast<float>(v)));
    }

    std::vector<float> chat_p(kVocab);
    std::vector<float> chat_q(kVocab);
    for (uint32_t v = 0u; v < kVocab; ++v) {
        chat_p[v] = 4.2f - 0.11f * static_cast<float>(v) + 0.18f * std::sin(static_cast<float>(v));
        chat_q[v] = chat_p[v] + 0.16f * std::cos(static_cast<float>(v) * 1.3f);
    }

    struct Regime {
        const char* name;
        const std::vector<float>* p;
        const std::vector<float>* q;
        SamplingConfig cfg;
        uint64_t base_idx;
    };

    SamplingConfig cfg_high{};
    cfg_high.temperature = 0.9f;
    cfg_high.top_k = 32u;
    cfg_high.top_p = 0.95f;
    cfg_high.seed = 0x123456789ABCDEF0ull;

    SamplingConfig cfg_low{};
    cfg_low.temperature = 0.6f;
    cfg_low.top_k = 16u;
    cfg_low.top_p = 0.95f;
    cfg_low.min_p = 0.05f;
    cfg_low.seed = 0x0FEDCBA987654321ull;

    SamplingConfig cfg_chat{};
    cfg_chat.temperature = 0.6f;
    cfg_chat.top_k = 20u;
    cfg_chat.top_p = 0.95f;
    cfg_chat.seed = 0xBADC0FFEE1230001ull;

    const std::array<Regime, 3> regimes{{
        {"high_entropy", &high_ent_p, &high_ent_q, cfg_high, 1000u},
        {"low_entropy_minp", &low_ent_p, &low_ent_q, cfg_low, 500000u},
        {"chat_t06_k20_p95", &chat_p, &chat_q, cfg_chat, 1000000u},
    }};

    for (const auto& r : regimes) {
        const auto g = run_single_step_gumbel_mc(*r.p, *r.q, r.cfg, kTrials, r.base_idx);
        std::printf(
            "[MC:%s] gumbel: TV=%.5f chi2=%.2f/%.2f(df=%u) acc=%.4f vs greedy=%.4f (opt=%.4f)\n",
            r.name, g.tv_distance, g.chi2, g.chi2_limit, g.df, g.accept_rate,
            g.uncoupled_greedy_accept, g.theoretical_max_accept);

        CHECK(g.tv_distance < 0.005);
        CHECK(g.chi2 < g.chi2_limit);
        CHECK(g.accept_rate > g.uncoupled_greedy_accept + 0.05);
        CHECK(g.accept_rate > g.theoretical_max_accept - 0.04);
        if (std::string(r.name) != "low_entropy_minp") {
            CHECK(g.accept_rate > g.uncoupled_greedy_accept + 0.50);
        }
    }

    const auto self_gumbel = run_single_step_gumbel_mc(
        high_ent_p, high_ent_p, cfg_high, 20000u, 20000000u);
    CHECK(self_gumbel.accept_rate == 1.0);
}

void test_prefilter_vs_broken_postfilter_bias() {
    constexpr uint32_t kVocab = 16u;
    constexpr uint64_t kTrials = 100000u;
    std::vector<float> logits(kVocab, 0.0f);
    logits[0] = 1.4f;
    logits[1] = 1.0f;
    logits[2] = 0.6f;
    logits[3] = 0.2f;
    for (uint32_t v = 4u; v < kVocab; ++v) logits[v] = -0.1f;

    SamplingConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_k = 4u;
    cfg.top_p = 1.0f;
    cfg.seed = 0x55AA1234ull;

    FilteredDistribution exact_dist;
    CHECK(build_filtered_distribution_host(logits.data(), kVocab, cfg, exact_dist).ok());
    std::vector<double> exact_p;
    CHECK(expand_filtered_probs_dense_host(exact_dist, kVocab, exact_p).ok());

    std::vector<uint64_t> pre_counts(kVocab, 0u);
    std::vector<uint64_t> post_counts(kVocab, 0u);
    for (uint64_t t = 0u; t < kTrials; ++t) {
        int32_t pre_tok = -1;
        CHECK(sample_gumbel_coupled_from_filtered_host(exact_dist, cfg, t, pre_tok).ok());
        ++pre_counts[static_cast<uint32_t>(pre_tok)];

        std::array<std::pair<float, int32_t>, kVocab> noisy{};
        for (uint32_t v = 0u; v < kVocab; ++v) {
            const float u = ::shelf::kernel::sampling_uniform(cfg.seed, t, 0u, v);
            noisy[v] = {logits[v] + ::shelf::kernel::sampling_gumbel(u), static_cast<int32_t>(v)};
        }
        std::sort(noisy.begin(), noisy.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        ++post_counts[static_cast<uint32_t>(noisy[0].second)];
    }

    MonteCarloSummary pre_summary{};
    MonteCarloSummary post_summary{};
    evaluate_histogram(pre_counts, kTrials, exact_p, pre_summary);
    evaluate_histogram(post_counts, kTrials, exact_p, post_summary);
    std::printf("[PREFILTER_PROOF] pre_filter TV=%.5f chi2=%.2f/%.2f | post_noise_topk TV=%.5f\n",
                pre_summary.tv_distance, pre_summary.chi2, pre_summary.chi2_limit, post_summary.tv_distance);
    CHECK(pre_summary.tv_distance < 0.005);
    CHECK(pre_summary.chi2 < pre_summary.chi2_limit);
    CHECK(post_summary.tv_distance > 0.25);
}

void test_multistep_autoregressive_chain_exactness() {
    constexpr uint32_t kVocab = 8u;
    constexpr uint32_t kDrafts = 3u;
    constexpr uint64_t kRounds = 120000u;

    auto make_target_logits = [](int32_t prev_tok, const std::vector<int32_t>& history,
                                 float presence_pen) {
        std::vector<float> l(kVocab, 0.0f);
        for (uint32_t v = 0u; v < kVocab; ++v) {
            l[v] = 1.6f * std::cos(static_cast<float>((prev_tok + 1) * static_cast<int32_t>(v + 1)) * 0.7f);
        }
        if (presence_pen != 0.0f) {
            std::array<bool, kVocab> seen{};
            for (const int32_t h : history) {
                if (h >= 0 && static_cast<uint32_t>(h) < kVocab && !seen[static_cast<uint32_t>(h)]) {
                    seen[static_cast<uint32_t>(h)] = true;
                    l[static_cast<uint32_t>(h)] -= presence_pen;
                }
            }
        }
        return l;
    };
    auto make_draft_logits = [](int32_t prev_tok) {
        std::vector<float> l(kVocab, 0.0f);
        for (uint32_t v = 0u; v < kVocab; ++v) {
            l[v] = 1.6f * std::cos(static_cast<float>((prev_tok + 1) * static_cast<int32_t>(v + 1)) * 0.7f) +
                   0.22f * std::sin(static_cast<float>(v + prev_tok));
        }
        return l;
    };

    SamplingConfig cfg{};
    cfg.temperature = 0.7f;
    cfg.top_k = 6u;
    cfg.top_p = 0.92f;
    cfg.seed = 0xDEADBEEFCAFE1234ull;

    const int32_t anchor = 2;
    const std::vector<int32_t> base_hist{anchor};

    auto run_regime = [&](const char* label, float target_pp, uint64_t seed_off_u, uint64_t seed_off_g,
                          bool expect_accept_gain) {
        std::vector<double> exact_joint(kVocab * kVocab, 0.0);
        {
            auto l0 = make_target_logits(anchor, base_hist, target_pp);
            FilteredDistribution d0;
            CHECK(build_filtered_distribution_host(l0.data(), kVocab, cfg, d0).ok());
            std::vector<double> p0;
            CHECK(expand_filtered_probs_dense_host(d0, kVocab, p0).ok());
            for (uint32_t y0 = 0u; y0 < kVocab; ++y0) {
                if (p0[y0] == 0.0) continue;
                std::vector<int32_t> h1 = base_hist;
                h1.push_back(static_cast<int32_t>(y0));
                auto l1 = make_target_logits(static_cast<int32_t>(y0), h1, target_pp);
                FilteredDistribution d1;
                CHECK(build_filtered_distribution_host(l1.data(), kVocab, cfg, d1).ok());
                std::vector<double> p1;
                CHECK(expand_filtered_probs_dense_host(d1, kVocab, p1).ok());
                for (uint32_t y1 = 0u; y1 < kVocab; ++y1) {
                    exact_joint[y0 * kVocab + y1] = p0[y0] * p1[y1];
                }
            }
        }

        auto run_chain_mode = [&](SpecSamplingCouplingMode mode, uint64_t seed_off) {
            std::vector<uint64_t> pair_counts(kVocab * kVocab, 0u);
            uint64_t total_accepted = 0u;
            uint64_t total_proposed = 0u;
            uint64_t sidx = seed_off;
            SamplingConfig greedy_cfg{};
            for (uint64_t r = 0u; r < kRounds; ++r) {
                std::vector<int32_t> emitted;
                emitted.reserve(4u);
                std::vector<int32_t> hist = base_hist;
                int32_t cur = anchor;
                while (emitted.size() < 2u) {
                    std::vector<int32_t> drafts(kDrafts, -1);
                    int32_t dcur = cur;
                    for (uint32_t step = 0u; step < kDrafts; ++step) {
                        auto dl = make_draft_logits(dcur);
                        const SamplingConfig& dcfg =
                            mode == SpecSamplingCouplingMode::Off ? greedy_cfg : cfg;
                        CHECK(sample_gumbel_coupled_host(
                            dl.data(), kVocab, dcfg, spec_step_sample_index(sidx, step), drafts[step]).ok());
                        dcur = drafts[step];
                    }

                    std::vector<float> target_rows(static_cast<std::size_t>(kDrafts + 1u) * kVocab, 0.0f);
                    std::vector<int32_t> thist = hist;
                    int32_t tcur = cur;
                    for (uint32_t step = 0u; step <= kDrafts; ++step) {
                        auto tl = make_target_logits(tcur, thist, target_pp);
                        std::copy(tl.begin(), tl.end(),
                                  target_rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(step) * kVocab));
                        if (step < kDrafts) {
                            tcur = drafts[step];
                            thist.push_back(tcur);
                        }
                    }

                    SpecVerifyResult vr;
                    CHECK(verify_gumbel_coupled_chain_host(
                        drafts.data(), kDrafts, target_rows.data(), kVocab, kVocab, cfg, sidx, true, vr).ok());
                    sidx += static_cast<uint64_t>(kDrafts + 1u);
                    total_accepted += vr.num_accepted_drafts;
                    total_proposed += kDrafts;
                    for (const int32_t tok : vr.emitted_tokens) {
                        emitted.push_back(tok);
                        hist.push_back(tok);
                        cur = tok;
                        if (emitted.size() >= 2u) break;
                    }
                }
                ++pair_counts[static_cast<std::size_t>(emitted[0]) * kVocab + static_cast<std::size_t>(emitted[1])];
            }
            MonteCarloSummary summary{};
            evaluate_histogram(pair_counts, kRounds, exact_joint, summary);
            summary.accept_rate = static_cast<double>(total_accepted) / static_cast<double>(total_proposed);
            return summary;
        };

        const auto u_chain = run_chain_mode(SpecSamplingCouplingMode::Off, seed_off_u);
        const auto g_chain = run_chain_mode(SpecSamplingCouplingMode::GumbelMax, seed_off_g);
        std::printf("[CHAIN_2STEP:%s] uncoupled_greedy: TV=%.5f acc=%.4f | "
                    "gumbel: TV=%.5f chi2=%.2f/%.2f(df=%u) acc=%.4f\n",
                    label, u_chain.tv_distance, u_chain.accept_rate,
                    g_chain.tv_distance, g_chain.chi2, g_chain.chi2_limit, g_chain.df, g_chain.accept_rate);
        CHECK(g_chain.tv_distance < 0.006);
        CHECK(g_chain.chi2 < g_chain.chi2_limit);
        if (expect_accept_gain) {
            CHECK(g_chain.accept_rate > u_chain.accept_rate + 0.25);
        }
    };

    run_regime("matched", 0.0f, 25000000u, 100u, true);
    run_regime("target_only_pp15", 1.5f, 75000000u, 50000000u, false);
}

void test_determinism_and_step_independence() {
    constexpr uint32_t kVocab = 32u;
    std::vector<float> logits(kVocab);
    for (uint32_t v = 0u; v < kVocab; ++v) logits[v] = 0.05f * static_cast<float>(v);

    SamplingConfig cfg{};
    cfg.temperature = 0.8f;
    cfg.top_k = 16u;
    cfg.top_p = 0.95f;
    cfg.seed = 42u;

    for (uint64_t sidx = 0u; sidx < 64u; ++sidx) {
        int32_t a = -1;
        int32_t b = -1;
        CHECK(sample_gumbel_coupled_host(logits.data(), kVocab, cfg, sidx, a).ok());
        CHECK(sample_gumbel_coupled_host(logits.data(), kVocab, cfg, sidx, b).ok());
        CHECK(a == b);
    }

    SamplingConfig cfg2 = cfg;
    cfg2.seed = 43u;
    uint32_t diffs = 0u;
    for (uint64_t sidx = 0u; sidx < 128u; ++sidx) {
        int32_t a = -1;
        int32_t b = -1;
        CHECK(sample_gumbel_coupled_host(logits.data(), kVocab, cfg, sidx, a).ok());
        CHECK(sample_gumbel_coupled_host(logits.data(), kVocab, cfg2, sidx, b).ok());
        if (a != b) ++diffs;
    }
    CHECK(diffs > 90u);

    constexpr uint64_t kPairs = 50000u;
    std::vector<float> uniform_logits(4u, 1.0f);
    SamplingConfig ucfg{};
    ucfg.temperature = 1.0f;
    ucfg.seed = 999u;
    uint64_t same_adj = 0u;
    for (uint64_t t = 0u; t < kPairs; ++t) {
        int32_t x0 = -1;
        int32_t x1 = -1;
        CHECK(sample_gumbel_coupled_host(uniform_logits.data(), 4u, ucfg, 2u * t, x0).ok());
        CHECK(sample_gumbel_coupled_host(uniform_logits.data(), 4u, ucfg, 2u * t + 1u, x1).ok());
        if (x0 == x1) ++same_adj;
    }
    const double adj_match = static_cast<double>(same_adj) / static_cast<double>(kPairs);
    CHECK(std::abs(adj_match - 0.25) < 0.01);
}

void test_policy_and_contracts() {
    CHECK(parse_spec_sampling_coupling_mode(nullptr) == SpecSamplingCouplingMode::Auto);
    CHECK(parse_spec_sampling_coupling_mode("") == SpecSamplingCouplingMode::Auto);
    CHECK(parse_spec_sampling_coupling_mode("auto") == SpecSamplingCouplingMode::Auto);
    CHECK(parse_spec_sampling_coupling_mode("AUTO") == SpecSamplingCouplingMode::Auto);
    CHECK(parse_spec_sampling_coupling_mode("Auto") == SpecSamplingCouplingMode::Auto);
    CHECK(parse_spec_sampling_coupling_mode("0") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("off") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("OFF") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("none") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("false") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("1") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("on") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("true") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("gumbel") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("GUMBEL") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("gumbel_max") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("gumbel-max") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("rejection") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("2") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("unknown_garbage") == SpecSamplingCouplingMode::Off);

    constexpr uint8_t kModeNone = static_cast<uint8_t>(shelf::scheduling::SamplingMode::None);
    constexpr uint8_t kModeGreedy = static_cast<uint8_t>(shelf::scheduling::SamplingMode::Greedy);
    constexpr uint8_t kModeStochastic =
        static_cast<uint8_t>(shelf::scheduling::SamplingMode::Stochastic);
    constexpr uint32_t kPreFilterFlag = shelf::kernel::kSamplingPreFilterGumbelFlag;
    constexpr std::array<uint32_t, 8> kTopKs{0u, 1u, 20u, 40u, 64u, 65u, 128u, 256u};

    auto make_cfg = [](float temp, uint32_t top_k) {
        SamplingConfig c{};
        c.temperature = temp;
        c.top_k = top_k;
        c.top_p = 0.95f;
        c.presence_penalty = 1.5f;
        c.langmix_guard_flags = 1u;
        c.seed = 777u;
        return c;
    };

    {
        SpecCouplingPolicy default_policy{};
        CHECK(default_policy.coupling_mode == SpecSamplingCouplingMode::Auto);
        CHECK(default_policy.is_auto());
        CHECK(default_policy.enabled());
        CHECK(!default_policy.is_off());
        CHECK(!default_policy.is_forced());

        ScopedSpecCouplingPolicy guard(default_policy);
        const SpecCouplingPolicy cur = resolve_spec_coupling_policy();
        CHECK(cur.coupling_mode == SpecSamplingCouplingMode::Auto);
        CHECK(!hy4_uses_gumbel_coupling(cur));

        for (uint32_t k : kTopKs) {
            const bool expect_mtp = (k >= 1u && k <= shelf::kernel::kStochasticPartitionedTopKMaxK);
            const SamplingConfig st_cfg = make_cfg(0.6f, k);
            CHECK(drafter_needs_gumbel_coupling(st_cfg, cur, SpecCouplingBackend::Mtp) ==
                  expect_mtp);
            CHECK(target_row_needs_pre_filter_gumbel(
                      SpecCouplingBackend::Mtp, kModeStochastic, st_cfg.temperature, k, cur) ==
                  expect_mtp);
            CHECK(spec_coupling_pre_filter_flag_for_row(
                      SpecCouplingBackend::Mtp, kModeStochastic, st_cfg.temperature, k, cur) ==
                  (expect_mtp ? kPreFilterFlag : 0u));

            const SamplingConfig dcfg =
                build_gumbel_drafter_sampling(st_cfg, cur, SpecCouplingBackend::Mtp);
            if (expect_mtp) {
                CHECK(dcfg.temperature == 0.6f);
                CHECK(dcfg.top_k == k);
                CHECK(dcfg.top_p == 0.95f);
                CHECK(dcfg.presence_penalty == 0.0f);
                CHECK(dcfg.langmix_guard_flags == 0u);
                CHECK(dcfg.seed == 777u);
            } else {
                CHECK(dcfg.temperature == 0.0f);
                CHECK(dcfg.presence_penalty == 0.0f);
            }

            const SamplingConfig greedy_cfg = make_cfg(0.0f, k);
            CHECK(!drafter_needs_gumbel_coupling(greedy_cfg, cur, SpecCouplingBackend::Mtp));
            CHECK(!target_row_needs_pre_filter_gumbel(
                SpecCouplingBackend::Mtp, kModeGreedy, 0.0f, k, cur));
            CHECK(!target_row_needs_pre_filter_gumbel(
                SpecCouplingBackend::Mtp, kModeNone, 0.6f, k, cur));

            for (SpecCouplingBackend other :
                 {SpecCouplingBackend::DFlash2, SpecCouplingBackend::Hy4Flash,
                  SpecCouplingBackend::None}) {
                CHECK(!drafter_needs_gumbel_coupling(st_cfg, cur, other));
                CHECK(!target_row_needs_pre_filter_gumbel(
                    other, kModeStochastic, st_cfg.temperature, k, cur));
                CHECK(spec_coupling_pre_filter_flag_for_row(
                          other, kModeStochastic, st_cfg.temperature, k, cur) == 0u);
            }
        }

        const auto chat = make_cfg(0.6f, 20u);
        CHECK(mtp_coupling_eligible(chat, cur, 2u, false, false, false, false));
        CHECK(!mtp_coupling_eligible(chat, cur, 1u, false, false, false, false));
        CHECK(!mtp_coupling_eligible(chat, cur, 7u, false, false, false, false));
        CHECK(!mtp_coupling_eligible(chat, cur, 2u, true, false, false, false));
        CHECK(!mtp_coupling_eligible(chat, cur, 2u, false, true, false, false));
        CHECK(!mtp_coupling_eligible(chat, cur, 2u, false, false, true, false));
        CHECK(!mtp_coupling_eligible(chat, cur, 2u, false, false, false, true));
        const SamplingConfig neg_temp = make_cfg(-0.5f, 20u);
        const SamplingConfig nan_temp = make_cfg(std::numeric_limits<float>::quiet_NaN(), 20u);
        CHECK(!drafter_needs_gumbel_coupling(neg_temp, cur, SpecCouplingBackend::Mtp));
        CHECK(!drafter_needs_gumbel_coupling(nan_temp, cur, SpecCouplingBackend::Mtp));
        CHECK(!target_row_needs_pre_filter_gumbel(
            SpecCouplingBackend::Mtp, kModeStochastic, neg_temp.temperature, 20u, cur));
        CHECK(!target_row_needs_pre_filter_gumbel(
            SpecCouplingBackend::Mtp, kModeStochastic, nan_temp.temperature, 20u, cur));

        struct MixedRow {
            SamplingConfig cfg;
            bool expect_coupled_auto;
        };
        const std::array<MixedRow, 6> mixed_batch{{
            {make_cfg(0.6f, 20u), true},
            {make_cfg(0.6f, 0u), false},
            {make_cfg(0.0f, 20u), false},
            {make_cfg(0.6f, 64u), true},
            {make_cfg(0.6f, 65u), false},
            {make_cfg(0.6f, 40u), true},
        }};
        auto mode_for = [](const SamplingConfig& cfg) noexcept {
            return cfg.temperature == 0.0f ? kModeGreedy : kModeStochastic;
        };
        for (std::size_t i = 0u; i < mixed_batch.size(); ++i) {
            const auto& row = mixed_batch[i];
            const bool drafter_coupled =
                drafter_needs_gumbel_coupling(row.cfg, cur, SpecCouplingBackend::Mtp);
            const SamplingConfig drafter_cfg =
                build_gumbel_drafter_sampling(row.cfg, cur, SpecCouplingBackend::Mtp);
            const uint32_t drafter_flag = spec_coupling_pre_filter_flag_for_row(
                SpecCouplingBackend::Mtp, mode_for(drafter_cfg),
                drafter_cfg.temperature, drafter_cfg.top_k, cur, true);
            const uint32_t target_flag = spec_coupling_pre_filter_flag_for_row(
                SpecCouplingBackend::Mtp, mode_for(row.cfg),
                row.cfg.temperature, row.cfg.top_k, cur, true);
            CHECK(drafter_coupled == row.expect_coupled_auto);
            CHECK((drafter_flag != 0u) == row.expect_coupled_auto);
            CHECK((target_flag != 0u) == row.expect_coupled_auto);
            CHECK(drafter_flag == target_flag);
            if (row.cfg.top_k == 0u || row.cfg.top_k > 64u || row.cfg.temperature == 0.0f) {
                CHECK(target_flag == 0u);
                CHECK(drafter_flag == 0u);
            }
            CHECK(!target_row_needs_pre_filter_gumbel(
                SpecCouplingBackend::Mtp, mode_for(row.cfg),
                row.cfg.temperature, row.cfg.top_k, cur, false));
            CHECK(spec_coupling_pre_filter_flag_for_row(
                      SpecCouplingBackend::Mtp, mode_for(row.cfg),
                      row.cfg.temperature, row.cfg.top_k, cur, false) == 0u);
        }

        const std::array<SamplingConfig, 4> homogeneous_c4_k20{{
            make_cfg(0.6f, 20u),
            make_cfg(0.6f, 20u),
            make_cfg(0.6f, 20u),
            make_cfg(0.6f, 20u),
        }};
        const std::array<SamplingConfig, 4> homogeneous_c4_k64{{
            make_cfg(0.8f, 64u),
            make_cfg(0.6f, 64u),
            make_cfg(0.7f, 64u),
            make_cfg(0.5f, 64u),
        }};
        const std::array<SamplingConfig, 3> mixed_k20_k0_greedy{{
            make_cfg(0.6f, 20u),
            make_cfg(0.6f, 0u),
            make_cfg(0.0f, 0u),
        }};
        const std::array<SamplingConfig, 2> heterogeneous_k20_k40{{
            make_cfg(0.6f, 20u),
            make_cfg(0.6f, 40u),
        }};
        const std::array<SamplingConfig, 2> mixed_k20_greedy{{
            make_cfg(0.6f, 20u),
            make_cfg(0.0f, 20u),
        }};
        const std::array<SamplingConfig, 2> homogeneous_k65{{
            make_cfg(0.6f, 65u),
            make_cfg(0.6f, 65u),
        }};
        uint32_t out_k = 0u;
        CHECK(spec_batch_homogeneous_partitioned_topk(homogeneous_c4_k20, out_k) && out_k == 20u);
        CHECK(mtp_batch_auto_coupling_eligible(homogeneous_c4_k20, cur));
        CHECK(!mtp_batch_auto_coupling_eligible(homogeneous_c4_k20, cur, true));
        for (const auto& cfg : homogeneous_c4_k20) {
            const auto backend = mtp_batch_auto_coupling_eligible(homogeneous_c4_k20, cur, true)
                ? SpecCouplingBackend::Mtp : SpecCouplingBackend::None;
            CHECK(spec_coupling_pre_filter_flag_for_row(
                      backend, mode_for(cfg), cfg.temperature, cfg.top_k, cur, true) == 0u);
        }
        CHECK(spec_batch_homogeneous_partitioned_topk(homogeneous_c4_k64, out_k) && out_k == 64u);
        CHECK(mtp_batch_auto_coupling_eligible(homogeneous_c4_k64, cur));
        CHECK(!spec_batch_homogeneous_partitioned_topk(mixed_k20_k0_greedy, out_k) && out_k == 0u);
        CHECK(!mtp_batch_auto_coupling_eligible(mixed_k20_k0_greedy, cur));
        CHECK(!spec_batch_homogeneous_partitioned_topk(heterogeneous_k20_k40, out_k) && out_k == 0u);
        CHECK(!mtp_batch_auto_coupling_eligible(heterogeneous_k20_k40, cur));
        CHECK(!spec_batch_homogeneous_partitioned_topk(mixed_k20_greedy, out_k) && out_k == 0u);
        CHECK(!mtp_batch_auto_coupling_eligible(mixed_k20_greedy, cur));
        CHECK(!spec_batch_homogeneous_partitioned_topk(homogeneous_k65, out_k) && out_k == 0u);
        CHECK(!mtp_batch_auto_coupling_eligible(homogeneous_k65, cur));
        CHECK(!spec_batch_homogeneous_partitioned_topk(std::span<const SamplingConfig>{}, out_k));
        CHECK(!mtp_batch_auto_coupling_eligible(std::span<const SamplingConfig>{}, cur));

        for (const auto& batch_case : {
                 std::pair{std::span<const SamplingConfig>(homogeneous_c4_k20), true},
                 std::pair{std::span<const SamplingConfig>(mixed_k20_k0_greedy), false},
                 std::pair{std::span<const SamplingConfig>(heterogeneous_k20_k40), false},
             }) {
            const bool batch_ok = mtp_batch_auto_coupling_eligible(batch_case.first, cur);
            CHECK(batch_ok == batch_case.second);
            for (const SamplingConfig& row_cfg : batch_case.first) {
                const bool draft_coupled =
                    batch_ok && mtp_coupling_eligible(row_cfg, cur, 2u, false, false, false, false);
                const uint32_t target_flag = spec_coupling_pre_filter_flag_for_row(
                    draft_coupled ? SpecCouplingBackend::Mtp : SpecCouplingBackend::None,
                    mode_for(row_cfg), row_cfg.temperature, row_cfg.top_k, cur, batch_ok);
                CHECK(draft_coupled == batch_case.second);
                CHECK((target_flag != 0u) == batch_case.second);
            }
        }
    }

    {
        SpecCouplingPolicy off_policy{};
        off_policy.coupling_mode = SpecSamplingCouplingMode::Off;
        ScopedSpecCouplingPolicy guard(off_policy);
        const SpecCouplingPolicy cur = resolve_spec_coupling_policy();
        CHECK(cur.coupling_mode == SpecSamplingCouplingMode::Off);
        CHECK(cur.is_off());
        CHECK(!cur.enabled());
        CHECK(!hy4_uses_gumbel_coupling(cur));

        for (SpecCouplingBackend backend :
             {SpecCouplingBackend::Mtp, SpecCouplingBackend::DFlash2,
              SpecCouplingBackend::Hy4Flash, SpecCouplingBackend::None}) {
            for (uint32_t k : kTopKs) {
                const SamplingConfig target_cfg = make_cfg(0.6f, k);
                CHECK(!drafter_needs_gumbel_coupling(target_cfg, cur, backend));
                CHECK(!target_row_needs_pre_filter_gumbel(
                    backend, kModeStochastic, target_cfg.temperature, k, cur));
                CHECK(spec_coupling_pre_filter_flag_for_row(
                          backend, kModeStochastic, target_cfg.temperature, k, cur) == 0u);
                const SamplingConfig dcfg = build_gumbel_drafter_sampling(target_cfg, cur, backend);
                CHECK(dcfg.temperature == 0.0f);
                CHECK(dcfg.presence_penalty == 0.0f);
            }
        }
    }

    {
        SpecCouplingPolicy on_policy{};
        on_policy.coupling_mode = SpecSamplingCouplingMode::GumbelMax;
        ScopedSpecCouplingPolicy guard(on_policy);
        const SpecCouplingPolicy cur = resolve_spec_coupling_policy();
        CHECK(cur.coupling_mode == SpecSamplingCouplingMode::GumbelMax);
        CHECK(cur.is_forced());
        CHECK(cur.enabled());
        CHECK(!cur.is_off());
        CHECK(hy4_uses_gumbel_coupling(cur));

        SamplingConfig greedy_cfg = make_cfg(0.0f, 20u);
        for (SpecCouplingBackend backend :
             {SpecCouplingBackend::Mtp, SpecCouplingBackend::DFlash2,
              SpecCouplingBackend::Hy4Flash, SpecCouplingBackend::None}) {
            CHECK(!drafter_needs_gumbel_coupling(greedy_cfg, cur, backend));
            CHECK(!target_row_needs_pre_filter_gumbel(backend, kModeGreedy, 0.0f, 20u, cur));
        }

        for (uint32_t k : kTopKs) {
            const SamplingConfig target_cfg = make_cfg(0.6f, k);
            for (SpecCouplingBackend backend :
                 {SpecCouplingBackend::Mtp, SpecCouplingBackend::DFlash2,
                  SpecCouplingBackend::Hy4Flash}) {
                CHECK(drafter_needs_gumbel_coupling(target_cfg, cur, backend));
                const SamplingConfig dcfg = build_gumbel_drafter_sampling(target_cfg, cur, backend);
                CHECK(dcfg.temperature == 0.6f);
                CHECK(dcfg.top_k == k);
                CHECK(dcfg.top_p == 0.95f);
                CHECK(dcfg.presence_penalty == 0.0f);
                CHECK(dcfg.langmix_guard_flags == 0u);
                CHECK(dcfg.seed == 777u);
                CHECK(spec_coupling_pre_filter_flag_for_row(
                          backend, kModeStochastic, target_cfg.temperature, k, cur) ==
                      kPreFilterFlag);
            }
            CHECK(!drafter_needs_gumbel_coupling(target_cfg, cur, SpecCouplingBackend::None));
            CHECK(spec_coupling_pre_filter_flag_for_row(
                      SpecCouplingBackend::None, kModeStochastic, target_cfg.temperature, k, cur) ==
                  kPreFilterFlag);
            CHECK(spec_coupling_pre_filter_flag_for_row(
                      SpecCouplingBackend::Mtp, kModeStochastic, target_cfg.temperature, k, cur,
                      false) == kPreFilterFlag);
        }
        const std::array<SamplingConfig, 3> forced_mixed{{
            make_cfg(0.6f, 20u),
            make_cfg(0.6f, 0u),
            make_cfg(0.0f, 0u),
        }};
        CHECK(mtp_batch_auto_coupling_eligible(forced_mixed, cur));
        CHECK(mtp_batch_auto_coupling_eligible(forced_mixed, cur, true));
    }

    {
        std::array<int32_t, 6> c_ids{10, 11, 12, 13, 14, 15};
        std::array<float, 6> c_logits{6.0f, 5.9f, 5.8f, 4.0f, 3.0f, 2.0f};
        SamplingConfig scfg{};
        scfg.temperature = 0.6f;
        scfg.top_k = 4u;
        scfg.top_p = 0.95f;
        scfg.seed = 12345u;
        int32_t chosen = -1;
        CHECK(sample_gumbel_coupled_candidates_host(c_ids, c_logits, 64u, scfg, 7u, chosen).ok());
        CHECK(chosen >= 10 && chosen <= 13);

        const std::array<int32_t, 3> chain_drafts{10, 11, 13};
        const std::array<int32_t, 3> alts{14, 15, -1};
        DFlash2Tree tree = make_dflash2_tree(5, chain_drafts, alts, 2u, 100u);
        std::vector<int32_t> target_sampled(tree.tokens.size(), 99);
        target_sampled[0] = 14;
        target_sampled[tree.tokens.size() - 2u] = 20;
        DFlash2TreeWalk walk;
        CHECK(walk_dflash2_tree(tree.tokens, tree.parent, target_sampled, walk));
        SpecVerifyResult tree_res;
        CHECK(spec_tree_decision(tree.tokens, walk, 3u, tree_res).ok());
        CHECK(tree_res.num_accepted_drafts == 1u);
        CHECK(tree_res.emitted_tokens.size() == 2u);
        CHECK(tree_res.emitted_tokens[0] == 14);
        CHECK(tree_res.emitted_tokens[1] == 20);
    }
}

void test_edge_cases_and_anomalies() {
    SamplingConfig cfg{};
    cfg.temperature = 0.6f;
    cfg.top_k = 4u;
    cfg.top_p = 0.95f;
    cfg.seed = 1u;

    {
        std::vector<float> nan_logits{1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
        int32_t tok = -1;
        CHECK(!sample_gumbel_coupled_host(nan_logits.data(), 3u, cfg, 0u, tok).ok());
    }
    {
        std::vector<float> neginf_logits(4u, -std::numeric_limits<float>::infinity());
        int32_t tok = -1;
        CHECK(!sample_gumbel_coupled_host(neginf_logits.data(), 4u, cfg, 0u, tok).ok());
    }
    {
        std::vector<float> values{1.0f, 0.0f};
        FilteredDistribution dist;
        CHECK(build_filtered_distribution_host(values.data(), 2u, cfg, dist).ok());
        dist.active_probs.clear();
        std::vector<double> probs;
        CHECK(!expand_filtered_probs_dense_host(dist, 2u, probs).ok());
        values[1] = std::numeric_limits<float>::infinity();
        CHECK(!build_filtered_distribution_host(values.data(), 2u, cfg, dist).ok());
        CHECK(!dist.valid);
        SpecVerifyResult vr;
        SamplingConfig greedy{};
        int32_t draft = 0;
        CHECK(verify_gumbel_coupled_chain_host(
            &draft, 1u, values.data(), 1u, 1u, greedy, 0u, false, vr).ok());
        CHECK(vr.num_accepted_drafts == 1u && vr.num_emitted_tokens == 1u);
        CHECK(vr.num_committed_target_tokens == 2u);
    }
    {
        std::vector<float> single_logit{3.14f};
        int32_t tok = -1;
        CHECK(sample_gumbel_coupled_host(single_logit.data(), 1u, cfg, 99u, tok).ok());
        CHECK(tok == 0);
    }
    {
        std::vector<float> tied(6u, 2.0f);
        SamplingConfig greedy{};
        int32_t tok = -1;
        CHECK(sample_gumbel_coupled_host(tied.data(), 6u, greedy, 0u, tok).ok());
        CHECK(tok == 0);
    }
    {
        std::vector<float> valid{1.0f, 2.0f, 3.0f};
        SamplingConfig bad_temp = cfg;
        bad_temp.temperature = -0.5f;
        int32_t tok = -1;
        CHECK(!sample_gumbel_coupled_host(valid.data(), 3u, bad_temp, 0u, tok).ok());
        SamplingConfig bad_topp = cfg;
        bad_topp.top_p = 0.0f;
        CHECK(!sample_gumbel_coupled_host(valid.data(), 3u, bad_topp, 0u, tok).ok());
    }
    {
        std::vector<float> target_rows{1.0f, 3.0f, 2.0f, 0.5f};
        SpecVerifyResult vr;
        CHECK(verify_gumbel_coupled_chain_host(
            nullptr, 0u, target_rows.data(), 4u, 4u, cfg, 11u, true, vr).ok());
        CHECK(vr.bonus_token_valid && vr.bonus_token >= 0 && vr.bonus_token < 4);
    }
}

}

void test_fastpath_exact_parity_large_vocab() {
    // Compare host fast paths against build_filtered_candidate_distribution_host /
    // sample_gumbel_coupled_candidates_host (which exercise the reference full-sort path).
    constexpr uint32_t kVocab = 65536u;
    std::vector<float> logits(kVocab, -12.0f);
    std::vector<int32_t> cand_ids(kVocab);
    for (uint32_t v = 0u; v < kVocab; ++v) {
        cand_ids[v] = static_cast<int32_t>(v);
        if ((v & 1023u) == 7u) {
            logits[v] = -std::numeric_limits<float>::infinity();
        } else {
            // Realistic peaked LLM logit distribution + occasional near-threshold entries.
            const uint32_t h = (v * 2654435761u) >> 16u;
            logits[v] = -14.0f + static_cast<float>(h & 255u) * 0.04f;
        }
    }
    // Inject peaked top tokens (including exact tie at max and borderline min_p tokens).
    logits[1234] = 14.5f;
    logits[5678] = 14.5f;
    logits[42] = 13.8f;
    logits[9999] = 12.1f;
    logits[32768] = 10.4f;
    logits[50000] = 9.21f;  // near exp(-5.29) ~ 0.00504
    logits[50001] = 9.20f;  // near exp(-5.30) ~ 0.00499

    auto make_cfg = [](float temp, float top_p, uint32_t top_k, float min_p, uint64_t seed) {
        SamplingConfig c{};
        c.temperature = temp;
        c.top_p = top_p;
        c.top_k = top_k;
        c.min_p = min_p;
        c.seed = seed;
        return c;
    };
    const std::array<SamplingConfig, 5u> configs = {{
        make_cfg(1.0f, 1.0f, 0u, 0.005f, 42u),  // Mistral 5 default
        make_cfg(0.8f, 0.90f, 0u, 0.01f, 77u),  // min_p + top_p
        make_cfg(1.0f, 1.0f, 0u, 0.0f, 99u),    // pure temperature (O(V) direct Gumbel)
        make_cfg(1.0f, 1.0f, 0u, 1.0f, 13u),    // min_p == 1.0 with tied max
        make_cfg(0.0f, 1.0f, 0u, 0.005f, 1u),   // greedy
    }};

    for (const auto& cfg : configs) {
        FilteredDistribution fast_dist;
        FilteredDistribution ref_dist;
        CHECK(build_filtered_distribution_host(logits.data(), kVocab, cfg, fast_dist).ok());
        CHECK(build_filtered_candidate_distribution_host(
            cand_ids, logits, kVocab, cfg, ref_dist).ok());
        CHECK(fast_dist.valid && ref_dist.valid);
        CHECK(fast_dist.max_logit == ref_dist.max_logit);
        CHECK(fast_dist.active_ids == ref_dist.active_ids);
        CHECK(fast_dist.active_scaled_logits == ref_dist.active_scaled_logits);
        CHECK(fast_dist.active_probs.size() == ref_dist.active_probs.size());
        for (std::size_t i = 0u; i < fast_dist.active_probs.size(); ++i) {
            CHECK(std::abs(fast_dist.active_probs[i] - ref_dist.active_probs[i]) <= 1e-12);
        }
        for (uint64_t step = 0u; step < 16u; ++step) {
            int32_t fast_tok = -1;
            int32_t ref_tok = -1;
            CHECK(sample_gumbel_coupled_host(logits.data(), kVocab, cfg, step, fast_tok).ok());
            CHECK(sample_gumbel_coupled_from_filtered_host(ref_dist, cfg, step, ref_tok).ok());
            CHECK(fast_tok == ref_tok);
        }
    }

    // Verify NaN / +Inf rejection still fires in O(V) fast paths.
    std::vector<float> bad = {1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f};
    SamplingConfig m5_def = make_cfg(1.0f, 1.0f, 0u, 0.005f, 42u);
    int32_t tok = -1;
    FilteredDistribution d;
    CHECK(!build_filtered_distribution_host(bad.data(), 4u, m5_def, d).ok());
    CHECK(!sample_gumbel_coupled_host(bad.data(), 4u, m5_def, 0u, tok).ok());
    bad[2] = std::numeric_limits<float>::infinity();
    CHECK(!build_filtered_distribution_host(bad.data(), 4u, m5_def, d).ok());
    CHECK(!sample_gumbel_coupled_host(bad.data(), 4u, m5_def, 0u, tok).ok());
}

void test_filter_boundaries_and_chain() {
    constexpr uint32_t n = 83u;
    const float inf = std::numeric_limits<float>::infinity();
    std::array<int32_t, n> ids{};
    for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<int32_t>(i);
    for (float t : {0.0f, 0.01f, 1.0f, 2.0f})
    for (float p : {0.0f, 0.005f, 0.5f, 1.0f, std::numeric_limits<float>::denorm_min()})
    for (float top : {0.9f, 1.0f})
    for (uint32_t k : {0u, 20u, 64u}) {
        SamplingConfig cfg{};
        cfg.temperature = t;
        cfg.min_p = p;
        cfg.top_p = top;
        cfg.top_k = k;
        cfg.seed = 0xff00000001234567ull;
        std::array<float, n * 3> rows{};
        if (t > 0 && p > 0) {
            const float d = min_p_logit_delta_floor(t, p);
            const double inv = 1.0 / static_cast<double>(t);
            CHECK(static_cast<float>(std::exp(d * inv)) >= p);
            CHECK(static_cast<float>(std::exp(std::nextafter(d, -inf) * inv)) < p);
            rows[n] = d;
            rows[n+1] = std::nextafter(d, -inf);
            rows[n+2] = std::nextafter(d, inf);
        }
        for (uint32_t i = 3; i < n; ++i) rows[n+i] = i % 3 ? -0.125f * (i % 17) : -inf;
        rows[n+5] = 0.0f;
        rows[2*n+7] = 1.0f;
        constexpr uint64_t start = 0x100000001ull;
        std::array<int32_t, 3> targets{};
        for (uint32_t r = 0; r < 3; ++r) {
            const float* logits = rows.data() + r*n;
            FilteredDistribution ref, fast;
            CHECK(build_filtered_candidate_distribution_host(ids, {logits,n}, n, cfg, ref).ok());
            CHECK(build_filtered_distribution_host(logits, n, cfg, fast).ok());
            CHECK(fast.active_ids == ref.active_ids);
            CHECK(fast.active_probs == ref.active_probs);
            CHECK(fast.active_scaled_logits == ref.active_scaled_logits);
            int32_t tok = -1;
            CHECK(sample_gumbel_coupled_from_filtered_host(ref, cfg, start+r, targets[r]).ok());
            CHECK(sample_gumbel_coupled_host(logits, n, cfg, start+r, tok).ok());
            CHECK(tok == targets[r]);
        }
        for (uint32_t acc = 0; acc <= 2; ++acc) {
            auto drafts = targets;
            drafts[acc] = (drafts[acc] + 1) % n;
            SpecVerifyResult out{};
            CHECK(verify_gumbel_coupled_chain_host(drafts.data(), 2u, rows.data(), n, n,
                                                   cfg, start, true, out).ok());
            CHECK(out.num_accepted_drafts == acc);
            CHECK(out.emitted_tokens == std::vector<int32_t>(targets.begin(), targets.begin()+acc+1));
        }
        for (float bad : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
            rows.fill(-inf);
            rows[4] = bad;
            int32_t tok = 1;
            FilteredDistribution dist;
            CHECK(!build_filtered_distribution_host(rows.data(), n, cfg, dist).ok());
            CHECK(!sample_gumbel_coupled_host(rows.data(), n, cfg, start, tok).ok());
            CHECK(tok == -1);
        }
    }
}

int main() {
    test_filter_boundaries_and_chain();
    test_statistical_exactness_and_acceptance();
    test_prefilter_vs_broken_postfilter_bias();
    test_multistep_autoregressive_chain_exactness();
    test_determinism_and_step_independence();
    test_policy_and_contracts();
    test_edge_cases_and_anomalies();
    test_fastpath_exact_parity_large_vocab();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_spec_sampling_coupling_cpu FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_spec_sampling_coupling_cpu PASSED\n");
    return 0;
}
