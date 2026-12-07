#include "fixture.h"

namespace inkling2_gpu_test {

double kl(const Row& p, const Row& q) {
    auto logsumexp = [](const Row& x) {
        const double max = *std::max_element(x.begin(), x.end());
        double total = 0;
        for (float v : x) total += std::exp(v - max);
        return max + std::log(total);
    };
    const auto pnorm = logsumexp(p), qnorm = logsumexp(q);
    double result = 0;
    for (std::size_t i = 0; i < p.size(); ++i)
        result += std::exp(p[i] - pnorm) * ((p[i] - pnorm) - (q[i] - qnorm));
    return result;
}

void end_to_end(const std::string& dir, const HostCheckpoint& host, gpu::GpuArena& arena) {
    check(!models::LoadedModel::load(dir, arena, nullptr).ok(), "LoadedModel rejects standalone inkling2 backend");
    const auto loaded = std::make_shared<ModelWeights>(require(ModelWeights::load(dir, arena, nullptr)));
    auto e = require(Executor::create(loaded, arena, 7, nullptr));
    check(!Executor::create(loaded, arena, host.config().max_length + 1, nullptr).ok(), "context bound");
    const std::array<std::uint32_t, 7> tokens{1, 8, 5, 12, 2, 10, 0};
    const auto prefill = std::span(tokens).first(3);
    Oracle oracle(host);
    auto first = require(e.forward(prefill));
    check(e.position() == prefill.size(), "prefill position");
    const std::array<std::uint32_t, 1> invalid{static_cast<std::uint32_t>(host.config().unpadded_vocab)};
    check(!e.forward(invalid).ok() && e.position() == prefill.size(), "invalid token changed position");
    for (std::size_t t = prefill.size(); t < tokens.size(); ++t) {
        auto row = require(e.forward(std::span(tokens).subspan(t, 1)));
        first.insert(first.end(), row.begin(), row.end());
    }
    check(!e.forward(prefill).ok() && e.position() == tokens.size(), "context limit not enforced");
    e.reset();
    const auto second = require(e.forward(tokens));
    check(first == second, "reset/chunking changed logits");
    auto fresh = require(Executor::create(loaded, arena, tokens.size(), nullptr));
    const auto vocab = host.config().unpadded_vocab;
    check(Row(first.end() - vocab, first.end()) == require(fresh.forward(tokens, Executor::Output::Last)),
          "fresh state/last-only changed logits");
    check(first.size() == tokens.size() * vocab, "logit shape includes padding");
    e.reset();
    require(e.forward(std::span(tokens).first(3)));
    require(e.forward(std::span(tokens).subspan(3, 4)));
    e.rewind(5);
    check(e.position() == 5, "rewind position");
    const auto replayed = require(e.forward(std::span(tokens).subspan(5, 2)));
    check(Row(first.begin() + 5 * vocab, first.end()) == replayed, "rewinding a verify pass changed logits");
    double min_cos = 1, max_kl = 0;
    float worst = 0;
    bool parity = true;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const auto expected = oracle.token(tokens[t]);
        Row actual(first.begin() + t * vocab, first.begin() + (t + 1) * vocab);
        const auto cos = dot(actual, expected) / std::sqrt(dot(actual, actual) * dot(expected, expected));
        const auto divergence = kl(expected, actual);
        const auto abs = max_error(actual, expected);
        const bool top = std::max_element(actual.begin(), actual.end()) - actual.begin()
            == std::max_element(expected.begin(), expected.end()) - expected.begin();
        std::printf("token %zu: max_abs %.9g cos %.10f KL %.9g top1 %d\n", t, abs, cos, divergence, top);
        parity &= cos > .9999 && divergence >= -1e-12 && divergence < 1e-4 && abs < .04f && top;
        min_cos = std::min(min_cos, cos);
        max_kl = std::max(max_kl, divergence);
        worst = std::max(worst, abs);
    }
    check(parity, "logit parity mismatch");
    std::printf("e2e: cos >= %.10f; KL <= %.9g; max_abs %.9g; top1 7/7; chunk/reset/fresh bit exact\n",
                min_cos, max_kl, worst);

    std::array<std::uint32_t, 74> longer{};
    for (std::size_t i = 0; i < longer.size(); ++i) longer[i] = (i * 7 + i / 3) % vocab;
    auto batched = require(Executor::create(loaded, arena, longer.size(), nullptr));
    const auto prefix = std::span(longer).first(longer.size() - 1);
    const auto all = require(batched.forward(prefix));
    const auto next = require(batched.forward(std::span(longer).last(1)));
    batched.reset();
    auto split = require(batched.forward(prefix.first(23)));
    const auto tail = require(batched.forward(prefix.subspan(23)));
    split.insert(split.end(), tail.begin(), tail.end());
    const auto split_next = require(batched.forward(std::span(longer).last(1)));
    check(all.size() == split.size(), "long chunking logit shape");
    const auto chunk_error = max_error(all, split);
    const auto next_error = max_error(next, split_next);
    std::printf("long e2e: chunk max_abs %.9g; continuation max_abs %.9g\n", chunk_error, next_error);
    check(chunk_error < .04f && next_error < .04f, "long SWA wrap or split-K continuation mismatch");
    batched.reset();
    require(batched.forward(prefix.first(40)));
    require(batched.forward(prefix.subspan(40, 8)));
    batched.rewind(43);
    auto rolled = require(batched.forward(prefix.subspan(43)));
    const auto rolled_next = require(batched.forward(std::span(longer).last(1)));
    check(max_error(Row(all.begin() + 43 * vocab, all.end()), rolled) < .04f && max_error(next, rolled_next) < .04f,
          "rewinding a verify pass across the SWA ring changed logits");
    batched.reset();
    const auto last = require(batched.forward(prefix, Executor::Output::Last));
    check(max_error(last, Row(all.end() - vocab, all.end())) < .001f, "long last-only mismatch");
}

// decode 経路（実モデル次元のみ有効）の回帰試験。第 0 層が Full Attention の派生チェックポイントでも走る。
void decode_regressions(const std::shared_ptr<const ModelWeights>& loaded, gpu::GpuArena& arena, const std::array<std::uint32_t, 3>& input) {
    // 別入力の decode 後に reset しても、先頭 token の logits は新規 executor と byte 単位で一致すること。
    // 第 0 層の RMS が Q/K/V すべての入力を再計算しないと、前 token の K/V 入力が残って一致しない。
    auto used = require(Executor::create(loaded, arena, 4, nullptr));
    auto pristine = require(Executor::create(loaded, arena, 4, nullptr));
    check(used.decode_graph() && pristine.decode_graph(), "decode path is unavailable");
    for (const std::uint32_t other : {9u, 150000u, 34182u}) require(used.forward(std::span(&other, 1)));
    used.reset();
    const auto first = require(used.forward(std::span(input).first(1)));
    const auto want = require(pristine.forward(std::span(input).first(1)));
    check(first.size() == want.size() && !std::memcmp(first.data(), want.data(), first.size() * sizeof(float)),
          "reset after unrelated decode changed the first token logits");
    check(used.shutdown());
    check(pristine.shutdown());

    // 異なる token ID・位置・reset を挟んで同じ HIP Graph を再生しても、eager 起動と byte 単位で一致すること。
    constexpr std::size_t steps = 12;
    auto graphed = require(Executor::create(loaded, arena, steps, nullptr));
    setenv("SHELF_INKLING2_GRAPH", "0", 1);
    auto eager = Executor::create(loaded, arena, steps, nullptr);
    unsetenv("SHELF_INKLING2_GRAPH");
    check(eager.ok(), "eager decode executor");
    check(graphed.decode_graph() && !eager.value().decode_graph(), "decode graph toggle");
    const std::array<std::array<std::uint32_t, steps>, 3> sequences{{
        {200002, 0, 77, 77, 34182, 123456, 1, 99999, 4, 4, 199999, 2},
        {2, 150000, 5, 0, 8, 8, 13, 60000, 10, 1, 3, 200004},
        {9, 9, 9, 1, 0, 15, 2, 7, 5, 120000, 6, 14}}};
    for (const auto& ids : sequences) {
        graphed.reset();
        eager.value().reset();
        for (const auto& id : ids) {
            const auto expected = require(eager.value().forward(std::span(&id, 1)));
            const auto actual = require(graphed.forward(std::span(&id, 1)));
            check(expected.size() == actual.size() &&
                  !std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)),
                  "decode graph replay differs from eager launch");
        }
    }
    check(eager.value().shutdown());
    check(graphed.shutdown());
}

void real_end_to_end(const std::string& dir, gpu::GpuArena& arena, bool expect_exl, bool exl_fixture) {
    const auto host = require(HostCheckpoint::open(dir));
    check(host.config().exl3 == expect_exl, "unexpected checkpoint encoding");
    const auto vocab = host.config().unpadded_vocab;
    const auto loaded = std::make_shared<ModelWeights>(require(ModelWeights::load(dir, arena, nullptr)));
    const auto input = exl_fixture ? std::array<std::uint32_t, 3>{1, 8, 5}
                                   : std::array<std::uint32_t, 3>{200002, 200004, 34182};
    auto exec = require(Executor::create(loaded, arena, input.size(), nullptr));
    const auto first = require(exec.forward(input));
    check(first.size() == input.size() * vocab, "real model vocab size");
    exec.reset();
    auto before = require(exec.forward(std::span(input).first(2)));
    const auto after = require(exec.forward(std::span(input).last(1)));
    before.insert(before.end(), after.begin(), after.end());
    for (std::size_t t = 0; t < input.size(); ++t) {
        const Row batch(first.begin() + t * vocab, first.begin() + (t + 1) * vocab);
        const Row split(before.begin() + t * vocab, before.begin() + (t + 1) * vocab);
        const auto cos = dot(batch, split) / std::sqrt(dot(batch, batch) * dot(split, split));
        const auto divergence = kl(batch, split);
        const bool same_top = std::ranges::max_element(batch) - batch.begin() == std::ranges::max_element(split) - split.begin();
        std::printf("real prefill/decode token %zu: max_abs %.9g cos %.10f KL %.9g\n", t, max_error(batch, split), cos,
                    divergence);
        check(cos > (host.config().exl3 ? .999 : .9999) && divergence < 1e-3 && same_top,
              "real checkpoint prefill and fused decode logits diverge");
    }
    if (host.config().exl3) {
        check(std::ranges::all_of(first, [](float x) { return std::isfinite(x); }), "nonfinite EXL3 logits");
        check(*std::ranges::min_element(first) < *std::ranges::max_element(first), "constant EXL3 logits");
        check(!std::equal(first.begin(), first.begin() + vocab, first.begin() + vocab), "stale EXL3 logits");
        if (exec.decode_graph()) {
            setenv("SHELF_INKLING2_GRAPH", "0", 1);
            auto eager = Executor::create(loaded, arena, 8, nullptr);
            unsetenv("SHELF_INKLING2_GRAPH");
            auto graphed = require(Executor::create(loaded, arena, 8, nullptr));
            check(eager.ok() && !eager.value().decode_graph() && graphed.decode_graph(), "EXL3 decode graph toggle");
            const std::array<std::uint32_t, 6> ids{1, 8, 5, 200002, 34182, 99999};
            for (const auto id : ids) {
                const auto expected = require(eager.value().forward(std::span(&id, 1)));
                const auto actual = require(graphed.forward(std::span(&id, 1)));
                check(expected.size() == actual.size() &&
                      !std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)),
                      "EXL3 decode graph replay differs from eager launch");
            }
            check(eager.value().shutdown());
            check(graphed.shutdown());
        }
        check(exec.shutdown());
        return;
    }
    setenv("SHELF_INKLING2_GRAPH", "0", 1);
    auto eager = Executor::create(loaded, arena, input.size(), nullptr);
    unsetenv("SHELF_INKLING2_GRAPH");
    check(eager.ok(), "eager decode executor");
    check(exec.decode_graph() && !eager.value().decode_graph(), "decode graph toggle");
    auto eager_before = require(eager.value().forward(std::span(input).first(2)));
    const auto eager_after = require(eager.value().forward(std::span(input).last(1)));
    eager_before.insert(eager_before.end(), eager_after.begin(), eager_after.end());
    check(!std::memcmp(before.data(), eager_before.data(), before.size() * sizeof(float)),
          "decode graph replay and eager launch logits are not byte-identical");
    check(eager.value().shutdown());
    check(exec.shutdown());
    decode_regressions(loaded, arena, input);
    Oracle oracle(host);
    for (std::size_t t = 0; t < input.size(); ++t) {
        const auto expected = oracle.token(input[t]);
        Row actual(first.begin() + t * vocab, first.begin() + (t + 1) * vocab);
        const auto abs = max_error(actual, expected);
        const auto cos = dot(actual, expected) / std::sqrt(dot(actual, actual) * dot(expected, expected));
        const auto divergence = kl(expected, actual);
        const bool top = std::ranges::max_element(actual) - actual.begin()
                      == std::ranges::max_element(expected) - expected.begin();
        std::printf("real token %zu: max_abs %.9g cos %.10f KL %.9g top1 %d\n", t, abs, cos, divergence, top);
        check(cos > .99 && divergence >= -1e-12 && divergence < .02 && top,
              "real checkpoint reference parity mismatch");
    }
}

}
