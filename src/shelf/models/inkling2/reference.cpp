#include <shelf/models/inkling2/reference.h>
#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/core/memory/types.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>

namespace shelf::inkling2::reference {
namespace {

double dot(std::span<const float> a, std::span<const float> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0, std::plus<>(),
                              [](double x, double y) { return x * y; });
}

double inv_rms(std::span<const float> x, float eps) {
    return 1.0 / std::sqrt(dot(x, x) / x.size() + eps);
}

float bf16(float x) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(f32_to_bf16_rne(x)) << 16);
}

}

Result<Row> attn_res(const Stack& sources, std::span<const float> query,
                     bool normalize_values, float eps) {
    const auto d = query.size();
    if (!d || sources.empty() || !std::isfinite(eps) || eps <= 0)
        return Status::invalid_argument("invalid AttnRes input", __FILE__, __LINE__);
    std::vector<double> inv, scores;
    const auto scale = 1.0 / std::sqrt(static_cast<double>(d));
    for (const auto& x : sources) {
        if (x.size() != d)
            return Status::invalid_argument("AttnRes width mismatch", __FILE__, __LINE__);
        inv.push_back(inv_rms(x, eps));
        scores.push_back(dot(x, query) * scale * inv.back());
    }
    const double max = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (auto& score : scores) {
        score = std::exp(score - max);
        sum += score;
    }
    std::vector<double> mix(d);
    for (std::size_t j = 0; j < sources.size(); ++j) {
        const auto p = scores[j] / sum * (normalize_values ? inv[j] : 1.0);
        for (std::size_t k = 0; k < d; ++k) mix[k] += p * sources[j][k];
    }
    return Row(mix.begin(), mix.end());
}

Result<Streams> cross_pass_messages(const Stack& bank, const std::array<Row, 2>& attn_mlp,
                                    const std::array<Row, 2>& kv) {
    Streams messages;
    const std::array queries{&attn_mlp[0], &kv[0], &kv[1], &attn_mlp[1]};
    for (std::size_t s = 0; s < messages.size(); ++s) {
        auto mix = attn_res(bank, *queries[s], true);
        if (!mix.ok()) return mix.status();
        messages[s] = mix.release();
    }
    return messages;
}

Result<Streams> blend(const Streams& dest, const Streams& message,
                      const std::array<Controller, 4>& weights, float eps) {
    const auto d = dest.front().size();
    constexpr auto rank = Config::gate_rank;
    if (!d || d > SIZE_MAX / (2 * rank) || !std::isfinite(eps) || eps <= 0)
        return Status::invalid_argument("invalid controller input", __FILE__, __LINE__);
    Streams out;
    for (std::size_t s = 0; s < out.size(); ++s) {
        const auto& w = weights[s];
        if (dest[s].size() != d || message[s].size() != d || w.norm.size() != d ||
            w.down.size() != rank * 2 * d || w.gain.size() != d * rank || w.forget.size() != d * rank)
            return Status::invalid_argument("controller shape mismatch", __FILE__, __LINE__);
        Row pair(2 * d);
        const auto di = inv_rms(dest[s], 1e-6f), mi = inv_rms(message[s], 1e-6f);
        for (std::size_t k = 0; k < d; ++k) {
            pair[k] = bf16(dest[s][k] * di);
            pair[d + k] = bf16(message[s][k] * mi);
        }
        Row h(rank);
        for (std::size_t r = 0; r < rank; ++r)
            h[r] = bf16(dot(pair, w.down.subspan(r * 2 * d, 2 * d)));
        auto& x = out[s];
        x.resize(d);
        for (std::size_t k = 0; k < d; ++k) {
            const float gain = dot(h, w.gain.subspan(k * rank, rank));
            const float forget = dot(h, w.forget.subspan(k * rank, rank));
            x[k] = (1 - std::tanh(forget)) * dest[s][k] + std::tanh(gain) * message[s][k];
        }
        const auto inv = inv_rms(x, eps);
        for (std::size_t k = 0; k < d; ++k) x[k] = bf16(x[k] * inv * w.norm[k]);
    }
    return out;
}

Result<Stack> restart_core(Stack& current, const Stack& prelude) {
    constexpr auto prefix = 1 + Config::core_start / Config::block_layers;
    constexpr auto core = (Config::core_end - Config::core_start) / Config::block_layers;
    if (prelude.size() != prefix || current.size() != prefix + core || prelude.front().empty())
        return Status::invalid_argument("invalid restart stack", __FILE__, __LINE__);
    const auto width = prelude.front().size();
    auto wrong = [width](const Row& r) { return r.size() != width; };
    if (std::any_of(prelude.begin(), prelude.end(), wrong) || std::any_of(current.begin(), current.end(), wrong))
        return Status::invalid_argument("restart width mismatch", __FILE__, __LINE__);
    Stack bank(current.begin() + prefix, current.end());
    current = prelude;
    return bank;
}

}
