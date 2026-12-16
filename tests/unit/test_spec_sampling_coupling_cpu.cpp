#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/logit_bias.h>
#include <shelf/runtime/online_ngram.h>
#include <shelf/runtime/presence_penalty.h>
#include <shelf/runtime/spec_decode.h>
#include <shelf/runtime/spec_sampling_coupling.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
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

MonteCarloSummary run_single_step_monte_carlo(
    const std::vector<float>& target_logits,
    const std::vector<float>& draft_logits,
    const SamplingConfig& cfg,
    SpecSamplingCouplingMode mode,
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
        int32_t emitted = -1;
        if (mode == SpecSamplingCouplingMode::GumbelMax) {
            int32_t draft_tok = -1;
            int32_t target_tok = -1;
            CHECK(sample_gumbel_coupled_from_filtered_host(q_dist, cfg, sidx, draft_tok).ok());
            CHECK(sample_gumbel_coupled_from_filtered_host(p_dist, cfg, sidx, target_tok).ok());
            if (draft_tok == target_tok) ++accepted;
            if (greedy_draft == target_tok) ++uncoupled_accepted;
            emitted = target_tok;
        } else {
            int32_t draft_tok = -1;
            CHECK(sample_gumbel_coupled_from_filtered_host(q_dist, cfg, sidx, draft_tok).ok());
            SpecVerifyResult res;
            CHECK(verify_rejection_residual_probs_host(
                &draft_tok, 1u, q_dense.data(), p_dense.data(), vocab, cfg.seed, sidx, false, res).ok());
            if (res.num_accepted_drafts == 1u) ++accepted;
            emitted = res.emitted_tokens[0];
            if (emitted == greedy_draft) ++uncoupled_accepted;
        }
        CHECK(emitted >= 0 && static_cast<uint32_t>(emitted) < vocab);
        ++counts[static_cast<uint32_t>(emitted)];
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

    std::vector<float> chat_raw_p(kVocab);
    std::vector<float> chat_raw_q(kVocab);
    for (uint32_t v = 0u; v < kVocab; ++v) {
        chat_raw_p[v] = 4.2f - 0.11f * static_cast<float>(v) + 0.18f * std::sin(static_cast<float>(v));
        chat_raw_q[v] = chat_raw_p[v] + 0.16f * std::cos(static_cast<float>(v) * 1.3f);
    }
    const std::vector<int32_t> presence_hist{0, 1, 2, 5, 7, 11};
    const std::vector<LogitBiasEntry> bias_entries{
        LogitBiasEntry{3u, -100.0f},
        LogitBiasEntry{4u, -1.2f},
        LogitBiasEntry{8u, 0.4f},
    };
    DrafterLogitModifiers mods{};
    mods.presence_penalty = 1.5f;
    mods.presence_tokens = presence_hist;
    mods.logit_bias = bias_entries;

    std::vector<float> chat_p = chat_raw_p;
    std::vector<float> chat_q_aligned = chat_raw_q;
    apply_drafter_logit_modifiers_host(chat_p.data(), kVocab, mods);
    apply_drafter_logit_modifiers_host(chat_q_aligned.data(), kVocab, mods);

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
    cfg_chat.presence_penalty = 1.5f;
    cfg_chat.seed = 0xA506CAFEBABE0001ull;

    const std::array<Regime, 3> regimes{{
        {"high_entropy", &high_ent_p, &high_ent_q, cfg_high, 1000u},
        {"low_entropy_minp", &low_ent_p, &low_ent_q, cfg_low, 500000u},
        {"chat_t06_k20_p95_pp15", &chat_p, &chat_q_aligned, cfg_chat, 1000000u},
    }};

    for (const auto& r : regimes) {
        const auto g = run_single_step_monte_carlo(
            *r.p, *r.q, r.cfg, SpecSamplingCouplingMode::GumbelMax, kTrials, r.base_idx);
        const auto rej = run_single_step_monte_carlo(
            *r.p, *r.q, r.cfg, SpecSamplingCouplingMode::RejectionResidual, kTrials, r.base_idx + 10000000u);

        std::printf(
            "[MC:%s] gumbel: TV=%.5f chi2=%.2f/%.2f(df=%u) acc=%.4f vs greedy=%.4f | "
            "rej: TV=%.5f chi2=%.2f/%.2f(df=%u) acc=%.4f (opt=%.4f)\n",
            r.name, g.tv_distance, g.chi2, g.chi2_limit, g.df, g.accept_rate, g.uncoupled_greedy_accept,
            rej.tv_distance, rej.chi2, rej.chi2_limit, rej.df, rej.accept_rate, rej.theoretical_max_accept);

        CHECK(g.tv_distance < 0.005);
        CHECK(g.chi2 < g.chi2_limit);
        CHECK(rej.tv_distance < 0.005);
        CHECK(rej.chi2 < rej.chi2_limit);
        CHECK(std::abs(rej.accept_rate - rej.theoretical_max_accept) < 0.006);
        CHECK(g.accept_rate > g.uncoupled_greedy_accept + 0.05);
        CHECK(g.accept_rate > g.theoretical_max_accept - 0.04);
        if (std::string(r.name) != "low_entropy_minp") {
            CHECK(g.accept_rate > g.uncoupled_greedy_accept + 0.50);
        }
        CHECK(rej.accept_rate >= g.accept_rate - 0.005);
    }

    int32_t unaligned_greedy_draft = -1;
    SamplingConfig greedy_cfg{};
    CHECK(sample_gumbel_coupled_host(chat_raw_q.data(), kVocab, greedy_cfg, 0u, unaligned_greedy_draft).ok());
    FilteredDistribution chat_p_dist;
    CHECK(build_filtered_distribution_host(chat_p.data(), kVocab, cfg_chat, chat_p_dist).ok());
    std::vector<double> chat_p_dense;
    CHECK(expand_filtered_probs_dense_host(chat_p_dist, kVocab, chat_p_dense).ok());
    const double unaligned_greedy_acc = chat_p_dense[static_cast<uint32_t>(unaligned_greedy_draft)];
    const auto chat_aligned_gumbel = run_single_step_monte_carlo(
        chat_p, chat_q_aligned, cfg_chat, SpecSamplingCouplingMode::GumbelMax, 50000u, 9000000u);
    std::printf("[MC:chat_penalty_gain] unaligned_greedy_acc=%.4f -> aligned_gumbel_acc=%.4f\n",
                unaligned_greedy_acc, chat_aligned_gumbel.accept_rate);
    CHECK(chat_aligned_gumbel.accept_rate > unaligned_greedy_acc + 0.50);

    const auto self_gumbel = run_single_step_monte_carlo(
        high_ent_p, high_ent_p, cfg_high, SpecSamplingCouplingMode::GumbelMax, 20000u, 20000000u);
    CHECK(self_gumbel.accept_rate == 1.0);
    const auto self_rej = run_single_step_monte_carlo(
        high_ent_p, high_ent_p, cfg_high, SpecSamplingCouplingMode::RejectionResidual, 20000u, 21000000u);
    CHECK(self_rej.accept_rate == 1.0);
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
        int32_t post_tok = noisy[0].second;
        ++post_counts[static_cast<uint32_t>(post_tok)];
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

    auto make_target_logits = [](int32_t prev_tok, const std::vector<int32_t>& history) {
        std::vector<float> l(kVocab, 0.0f);
        for (uint32_t v = 0u; v < kVocab; ++v) {
            l[v] = 1.6f * std::cos(static_cast<float>((prev_tok + 1) * static_cast<int32_t>(v + 1)) * 0.7f);
        }
        DrafterLogitModifiers mods{};
        mods.presence_penalty = 1.5f;
        mods.presence_tokens = history;
        apply_drafter_logit_modifiers_host(l.data(), kVocab, mods);
        return l;
    };
    auto make_draft_logits = [](int32_t prev_tok, const std::vector<int32_t>& history) {
        std::vector<float> l(kVocab, 0.0f);
        for (uint32_t v = 0u; v < kVocab; ++v) {
            l[v] = 1.6f * std::cos(static_cast<float>((prev_tok + 1) * static_cast<int32_t>(v + 1)) * 0.7f) +
                   0.22f * std::sin(static_cast<float>(v + prev_tok));
        }
        DrafterLogitModifiers mods{};
        mods.presence_penalty = 1.5f;
        mods.presence_tokens = history;
        apply_drafter_logit_modifiers_host(l.data(), kVocab, mods);
        return l;
    };

    SamplingConfig cfg{};
    cfg.temperature = 0.7f;
    cfg.top_k = 6u;
    cfg.top_p = 0.92f;
    cfg.presence_penalty = 1.5f;
    cfg.seed = 0xDEADBEEFCAFE1234ull;

    const int32_t anchor = 2;
    const std::vector<int32_t> base_hist{anchor};
    std::vector<double> exact_joint(kVocab * kVocab, 0.0);
    {
        auto l0 = make_target_logits(anchor, base_hist);
        FilteredDistribution d0;
        CHECK(build_filtered_distribution_host(l0.data(), kVocab, cfg, d0).ok());
        std::vector<double> p0;
        CHECK(expand_filtered_probs_dense_host(d0, kVocab, p0).ok());
        for (uint32_t y0 = 0u; y0 < kVocab; ++y0) {
            if (p0[y0] == 0.0) continue;
            std::vector<int32_t> h1 = base_hist;
            h1.push_back(static_cast<int32_t>(y0));
            auto l1 = make_target_logits(static_cast<int32_t>(y0), h1);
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
                std::vector<float> draft_rows(static_cast<std::size_t>(kDrafts) * kVocab, 0.0f);
                std::vector<int32_t> dhist = hist;
                int32_t dcur = cur;
                for (uint32_t step = 0u; step < kDrafts; ++step) {
                    auto dl = make_draft_logits(dcur, dhist);
                    std::copy(dl.begin(), dl.end(),
                              draft_rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(step) * kVocab));
                    const SamplingConfig& dcfg =
                        mode == SpecSamplingCouplingMode::Off ? greedy_cfg : cfg;
                    CHECK(sample_gumbel_coupled_host(
                        dl.data(), kVocab, dcfg, spec_step_sample_index(sidx, step), drafts[step]).ok());
                    dcur = drafts[step];
                    dhist.push_back(dcur);
                }

                std::vector<float> target_rows(static_cast<std::size_t>(kDrafts + 1u) * kVocab, 0.0f);
                std::vector<int32_t> thist = hist;
                int32_t tcur = cur;
                for (uint32_t step = 0u; step <= kDrafts; ++step) {
                    auto tl = make_target_logits(tcur, thist);
                    std::copy(tl.begin(), tl.end(),
                              target_rows.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(step) * kVocab));
                    if (step < kDrafts) {
                        tcur = drafts[step];
                        thist.push_back(tcur);
                    }
                }

                SpecVerifyResult vr;
                if (mode == SpecSamplingCouplingMode::RejectionResidual) {
                    CHECK(verify_rejection_residual_chain_host(
                        drafts.data(), kDrafts, draft_rows.data(), kVocab, target_rows.data(),
                        kVocab, kVocab, cfg, cfg, sidx, true, vr).ok());
                } else {
                    CHECK(verify_gumbel_coupled_chain_host(
                        drafts.data(), kDrafts, target_rows.data(), kVocab, kVocab, cfg, sidx, true, vr).ok());
                }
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

    const auto u_chain = run_chain_mode(SpecSamplingCouplingMode::Off, 25000000u);
    const auto g_chain = run_chain_mode(SpecSamplingCouplingMode::GumbelMax, 100u);
    const auto r_chain = run_chain_mode(SpecSamplingCouplingMode::RejectionResidual, 50000000u);
    std::printf("[CHAIN_2STEP] uncoupled_greedy: TV=%.5f acc=%.4f | "
                "gumbel: TV=%.5f chi2=%.2f/%.2f(df=%u) acc=%.4f | "
                "rej: TV=%.5f chi2=%.2f/%.2f(df=%u) acc=%.4f\n",
                u_chain.tv_distance, u_chain.accept_rate,
                g_chain.tv_distance, g_chain.chi2, g_chain.chi2_limit, g_chain.df, g_chain.accept_rate,
                r_chain.tv_distance, r_chain.chi2, r_chain.chi2_limit, r_chain.df, r_chain.accept_rate);
    CHECK(g_chain.tv_distance < 0.006);
    CHECK(g_chain.chi2 < g_chain.chi2_limit);
    CHECK(r_chain.tv_distance < 0.006);
    CHECK(r_chain.chi2 < r_chain.chi2_limit);
    CHECK(g_chain.accept_rate > u_chain.accept_rate + 0.25);
    CHECK(r_chain.accept_rate > g_chain.accept_rate);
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

void test_policy_and_four_path_contracts() {
    CHECK(parse_spec_sampling_coupling_mode(nullptr) == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("0") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("off") == SpecSamplingCouplingMode::Off);
    CHECK(parse_spec_sampling_coupling_mode("gumbel") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("1") == SpecSamplingCouplingMode::GumbelMax);
    CHECK(parse_spec_sampling_coupling_mode("rejection") == SpecSamplingCouplingMode::RejectionResidual);
    CHECK(parse_spec_sampling_coupling_mode("unknown_garbage") == SpecSamplingCouplingMode::Off);

    CHECK(!parse_drafter_penalty_align(nullptr));
    CHECK(!parse_drafter_penalty_align(""));
    CHECK(!parse_drafter_penalty_align("0"));
    CHECK(parse_drafter_penalty_align("1"));
    CHECK(parse_drafter_penalty_align("true"));

    {
        SpecCouplingPolicy off_policy{};
        ScopedSpecCouplingPolicy guard(off_policy);
        const SpecCouplingPolicy cur = resolve_spec_coupling_policy();
        CHECK(cur.coupling_mode == SpecSamplingCouplingMode::Off);
        CHECK(!cur.drafter_penalty_align);
        CHECK(!cur.any_enabled());

        SamplingConfig target_cfg{};
        target_cfg.temperature = 0.6f;
        target_cfg.top_k = 20u;
        target_cfg.top_p = 0.95f;
        target_cfg.presence_penalty = 1.5f;
        CHECK(!drafter_needs_aligned_execution(target_cfg, cur));
        const SamplingConfig dcfg = build_aligned_drafter_sampling(target_cfg, cur);
        CHECK(dcfg.temperature == 0.0f);
        CHECK(dcfg.presence_penalty == 0.0f);
    }

    {
        SpecCouplingPolicy on_policy{};
        on_policy.coupling_mode = SpecSamplingCouplingMode::GumbelMax;
        on_policy.drafter_penalty_align = true;
        ScopedSpecCouplingPolicy guard(on_policy);
        const SpecCouplingPolicy cur = resolve_spec_coupling_policy();
        CHECK(cur.coupling_mode == SpecSamplingCouplingMode::GumbelMax);
        CHECK(cur.drafter_penalty_align);

        SamplingConfig target_cfg{};
        target_cfg.temperature = 0.6f;
        target_cfg.top_k = 20u;
        target_cfg.top_p = 0.95f;
        target_cfg.presence_penalty = 1.5f;
        target_cfg.seed = 777u;
        CHECK(drafter_needs_aligned_execution(target_cfg, cur));
        const SamplingConfig dcfg = build_aligned_drafter_sampling(target_cfg, cur);
        CHECK(dcfg.temperature == 0.6f);
        CHECK(dcfg.top_k == 20u);
        CHECK(dcfg.top_p == 0.95f);
        CHECK(dcfg.presence_penalty == 1.5f);
        CHECK(dcfg.seed == 777u);
    }

    {
        constexpr uint32_t kVocab = 64u;
        std::vector<float> logits(kVocab, 5.0f);
        std::vector<uint32_t> bitset(presence_bitset_words(kVocab), 0u);
        bitset[0] |= (1u << 2u) | (1u << 5u);
        const std::vector<int32_t> inflight{2, 9, 9, 12};
        const std::vector<LogitBiasEntry> biases{
            LogitBiasEntry{1u, -100.0f},
            LogitBiasEntry{4u, 2.5f},
        };
        std::vector<uint32_t> mask(presence_bitset_words(kVocab), 0xFFFFFFFFu);
        mask[0] &= ~(1u << 7u);

        DrafterLogitModifiers mods{};
        mods.presence_penalty = 1.5f;
        mods.presence_bitset = bitset.data();
        mods.presence_bitset_words = static_cast<uint32_t>(bitset.size());
        mods.in_flight_draft_tokens = inflight;
        mods.logit_bias = biases;
        mods.token_bitmask = mask.data();

        apply_drafter_logit_modifiers_host(logits.data(), kVocab, mods);
        CHECK(std::isinf(logits[1]) && logits[1] < 0.0f);
        CHECK(std::isinf(logits[7]) && logits[7] < 0.0f);
        CHECK(std::abs(logits[4] - 7.5f) < 1e-6f);
        CHECK(std::abs(logits[2] - 3.5f) < 1e-6f);
        CHECK(std::abs(logits[5] - 3.5f) < 1e-6f);
        CHECK(std::abs(logits[9] - 3.5f) < 1e-6f);
        CHECK(std::abs(logits[12] - 3.5f) < 1e-6f);
        CHECK(std::abs(logits[0] - 5.0f) < 1e-6f);
    }

    {
        std::array<int32_t, 6> c_ids{10, 11, 12, 13, 14, 15};
        std::array<float, 6> c_logits{6.0f, 5.9f, 5.8f, 4.0f, 3.0f, 2.0f};
        const std::vector<int32_t> ptoks{10};
        const std::vector<int32_t> inflight{11};
        const std::vector<LogitBiasEntry> biases{LogitBiasEntry{12u, -100.0f}};
        DrafterLogitModifiers mods{};
        mods.presence_penalty = 1.5f;
        mods.presence_tokens = ptoks;
        mods.in_flight_draft_tokens = inflight;
        mods.logit_bias = biases;
        apply_drafter_candidate_modifiers_host(c_ids, c_logits, 64u, mods);
        CHECK(std::abs(c_logits[0] - 4.5f) < 1e-6f);
        CHECK(std::abs(c_logits[1] - 4.4f) < 1e-6f);
        CHECK(std::isinf(c_logits[2]) && c_logits[2] < 0.0f);
        CHECK(std::abs(c_logits[3] - 4.0f) < 1e-6f);

        SamplingConfig scfg{};
        scfg.temperature = 0.6f;
        scfg.top_k = 4u;
        scfg.top_p = 0.95f;
        scfg.seed = 12345u;
        int32_t chosen = -1;
        CHECK(sample_gumbel_coupled_candidates_host(c_ids, c_logits, 64u, scfg, 7u, chosen).ok());
        CHECK(chosen != 12);
        CHECK(chosen >= 10 && chosen <= 15);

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

    {
        OnlineNgramProposal prop{};
        prop.hit = true;
        prop.match_len = 6u;
        prop.count = 4u;
        prop.valid_drafts = 4u;
        prop.tokens[0] = 10;
        prop.tokens[1] = 20;
        prop.tokens[2] = 30;
        prop.tokens[3] = 40;

        SamplingConfig scfg{};
        scfg.temperature = 0.6f;
        scfg.presence_penalty = 1.5f;
        const std::vector<int32_t> ptoks{20};
        const std::vector<LogitBiasEntry> biases{LogitBiasEntry{30u, -100.0f}};

        SpecCouplingPolicy off{};
        OnlineNgramProposal p_off = prop;
        filter_ngram_proposal_for_penalties(p_off, off, scfg, ptoks, biases, nullptr, 64u, true);
        CHECK(p_off.hit && p_off.count == 4u);

        SpecCouplingPolicy on{};
        on.drafter_penalty_align = true;

        OnlineNgramProposal p_hardban = prop;
        SamplingConfig zero_pp = scfg;
        zero_pp.presence_penalty = 0.0f;
        filter_ngram_proposal_for_penalties(p_hardban, on, zero_pp, {}, biases, nullptr, 64u, false);
        CHECK(p_hardban.hit && p_hardban.count == 2u && p_hardban.valid_drafts == 2u);

        OnlineNgramProposal p_ban0 = prop;
        const std::vector<LogitBiasEntry> ban0{LogitBiasEntry{10u, -100.0f}};
        filter_ngram_proposal_for_penalties(p_ban0, on, zero_pp, {}, ban0, nullptr, 64u, false);
        CHECK(!p_ban0.hit && p_ban0.count == 0u);

        OnlineNgramProposal p_hybrid_pp = prop;
        const std::vector<int32_t> ptok0{10};
        filter_ngram_proposal_for_penalties(p_hybrid_pp, on, scfg, ptok0, {}, nullptr, 64u, true);
        CHECK(!p_hybrid_pp.hit && p_hybrid_pp.count == 0u);

        OnlineNgramProposal p_long_verbatim = prop;
        p_long_verbatim.match_len = 14u;
        filter_ngram_proposal_for_penalties(p_long_verbatim, on, scfg, ptok0, {}, nullptr, 64u, true);
        CHECK(p_long_verbatim.hit && p_long_verbatim.count == 4u);

        OnlineNgramProposal p_standalone_pp = prop;
        filter_ngram_proposal_for_penalties(p_standalone_pp, on, scfg, ptoks, {}, nullptr, 64u, false);
        CHECK(p_standalone_pp.hit && p_standalone_pp.count == 1u);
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
        const std::array<double, 4> p{0.1, 0.2, 0.3, 0.4};
        const std::array<double, 4> q{0.0, 0.5, 0.5, 0.0};
        const int32_t zero_q_draft = 0;
        SpecVerifyResult vr;
        CHECK(verify_rejection_residual_probs_host(
            &zero_q_draft, 1u, q.data(), p.data(), 4u, 77u, 5u, false, vr).ok());
        CHECK(vr.num_accepted_drafts == 0u);
        CHECK(vr.correction_valid);
        CHECK(vr.correction_token == 0 || vr.correction_token == 3);
    }
    {
        const std::array<double, 4> p{0.25, 0.25, 0.25, 0.25};
        SpecVerifyResult vr;
        CHECK(verify_rejection_residual_probs_host(
            nullptr, 0u, nullptr, p.data(), 4u, 11u, 0u, true, vr).ok());
        CHECK(vr.bonus_token_valid && vr.bonus_token >= 0 && vr.bonus_token < 4);
    }
}

}

int main() {
    test_statistical_exactness_and_acceptance();
    test_prefilter_vs_broken_postfilter_bias();
    test_multistep_autoregressive_chain_exactness();
    test_determinism_and_step_independence();
    test_policy_and_four_path_contracts();
    test_edge_cases_and_anomalies();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_spec_sampling_coupling_cpu FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_spec_sampling_coupling_cpu PASSED\n");
    return 0;
}
