#pragma once

#include "support/test_harness.h"

#include <shelf/models/inkling2/reference.h>
#include <shelf/models/inkling2/checkpoint.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace inkling2_test {

using shelf::inkling2::Config;
using shelf::inkling2::HostCheckpoint;
using shelf::inkling2::reference::Row;
using shelf::inkling2::reference::Stack;
using shelf::inkling2::reference::Streams;
using shelf::inkling2::reference::Controller;

template <class T>
T require(shelf::Result<T> result) {
    if (!result.ok()) throw std::runtime_error(result.status().message());
    return result.release();
}

inline float decode(shelf::bf16_t x) {
    return shelf_test::bf16_to_f32(x.data);
}

inline float rounded(float x) { return decode({shelf::f32_to_bf16_rne(x)}); }

inline double dot(std::span<const float> x, std::span<const float> y) {
    double total = 0;
    for (std::size_t i = 0; i < x.size(); ++i) total += double(x[i]) * y[i];
    return total;
}

inline Row weights(const HostCheckpoint& host, const std::string& name) {
    const auto bytes = require(host.bytes(name));
    if (host.plan().at(name).dtype == shelf::io::SType::F32) {
        Row out(bytes.size() / sizeof(float));
        std::memcpy(out.data(), bytes.data(), bytes.size());
        return out;
    }
    Row out(bytes.size() / sizeof(shelf::bf16_t));
    for (std::size_t i = 0; i < out.size(); ++i) {
        shelf::bf16_t x;
        std::memcpy(&x, bytes.data() + i * sizeof(x), sizeof(x));
        out[i] = decode(x);
    }
    return out;
}

inline Row matrix_weights(const HostCheckpoint& host, const std::string& name) {
    if (host.plan().contains(name)) return weights(host, name);
    const std::string prefix = name.ends_with(".weight") ? name.substr(0, name.size() - 7u) : name;
    const std::string codes_name = prefix + ".int8_w32";
    const std::string scales_name = prefix + ".int8_w32_scales";
    const auto& spec = host.plan().at(codes_name);
    const std::size_t rows = spec.shape[0];
    const std::size_t cols = spec.shape[1];
    const std::size_t blocks = cols / 32u;
    const auto codes = require(host.bytes(codes_name));
    const auto scales = require(host.bytes(scales_name));
    Row out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t b = 0; b < blocks; ++b) {
            std::uint16_t bits;
            std::memcpy(&bits, scales.data() + (r * blocks + b) * sizeof(bits), sizeof(bits));
            const float s = static_cast<float>(std::bit_cast<_Float16>(bits));
            for (std::size_t j = 0; j < 32u; ++j) {
                const auto q = static_cast<std::int8_t>(codes[r * cols + b * 32u + j]);
                out[r * cols + b * 32u + j] = static_cast<float>(q) * s;
            }
        }
    }
    return out;
}

inline Row normalize(Row x, const Row& w, float eps) {
    const double factor = 1 / std::sqrt(dot(x, x) / x.size() + eps);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = rounded(x[i] * factor * w[i]);
    return x;
}

inline Row matvec(const Row& weight, const Row& x, bool bf = true) {
    Row result(weight.size() / x.size());
    for (std::size_t i = 0; i < result.size(); ++i) {
        const float y = dot(x, std::span(weight).subspan(i * x.size(), x.size()));
        result[i] = bf ? rounded(y) : y;
    }
    return result;
}

inline double sigmoid(double x) { return 1 / (1 + std::exp(-x)); }
inline double cap(double x, double limit) { return limit * std::tanh(x / limit); }

class Oracle {
public:
    explicit Oracle(const HostCheckpoint& host) : host_(host), c_(host.config()) {}

    Row token(std::uint32_t id) {
        Row embedding(c_.hidden);
        if (host_.plan().contains("model.llm.embed.int8_w32")) {
            const auto codes = require(host_.bytes("model.llm.embed.int8_w32"));
            const auto scales = require(host_.bytes("model.llm.embed.int8_w32_scales"));
            const std::size_t blocks = c_.hidden / 32u;
            for (std::size_t b = 0; b < blocks; ++b) {
                std::uint16_t bits;
                std::memcpy(&bits, scales.data() + (id * blocks + b) * sizeof(bits), sizeof(bits));
                const float s = static_cast<float>(std::bit_cast<_Float16>(bits));
                for (std::size_t j = 0; j < 32u; ++j) {
                    const auto q = static_cast<std::int8_t>(codes[id * c_.hidden + b * 32u + j]);
                    embedding[b * 32u + j] = static_cast<float>(q) * s;
                }
            }
        } else {
            const auto bytes = require(host_.bytes("model.llm.embed.weight"));
            for (std::size_t i = 0; i < embedding.size(); ++i) {
                shelf::bf16_t x;
                std::memcpy(&x, bytes.data() + (id * c_.hidden + i) * sizeof(x), sizeof(x));
                embedding[i] = decode(x);
            }
        }
        Stack stack{normalize(std::move(embedding), get("embed_norm.weight"), c_.norm_eps)};
        for (std::size_t i = 0; i < 6; ++i) layer(stack, {}, i, history_[i]);
        const Stack prelude = stack;
        Stack bank;
        for (std::size_t pass = 0; pass < 3; ++pass) {
            stack = prelude;
            for (std::size_t i = 6; i < 18; ++i) layer(stack, bank, i, history_[12 * pass + i]);
            bank.assign(stack.end() - 2, stack.end());
        }
        for (std::size_t i = 18; i < 24; ++i) layer(stack, {}, i, history_[24 + i]);
        auto x = mix(stack, get("attn_res.output_query"), c_.normalize_values);
        x = normalize(std::move(x), get("norm.weight"), c_.norm_eps);
        const auto unembed = require(host_.bytes("model.llm.unembed.weight"));
        Row logits(c_.unpadded_vocab);
        for (std::size_t row = 0; row < logits.size(); ++row) {
            double acc = 0;
            for (std::size_t i = 0; i < x.size(); ++i) {
                shelf::bf16_t w;
                std::memcpy(&w, unembed.data() + (row * c_.hidden + i) * sizeof(w), sizeof(w));
                acc += double(x[i]) * decode(w);
            }
            logits[row] = cap(static_cast<float>(acc), c_.logit_softcap);
        }
        ++position_;
        return logits;
    }

private:
    struct History { Stack raw_k, raw_v, attn, mlp, key, value; };

    Row get(const std::string& name) const { return weights(host_, "model.llm." + name); }

    Row mix(const Stack& blocks, std::span<const float> query, bool normalized) const {
        return require(shelf::inkling2::reference::attn_res(blocks, query, normalized));
    }

    Row short_conv(const Row& x, Stack& history, const Row& filter, const Row& dynamic,
                   std::size_t head_dim, const Row* add = nullptr, const Row* residual = nullptr) const {
        history.push_back(x);
        Row result(x.size());
        const bool full = !dynamic.empty();
        const double scale = 1 / std::sqrt(1 + c_.kernel * (full ? 2.0 : 1.0));
        for (std::size_t i = 0; i < x.size(); ++i) {
            double y = 0;
            for (std::size_t lag = 0; lag < std::min(c_.kernel, history.size()); ++lag) {
                const auto sample = history[history.size() - lag - 1][i];
                const auto tap = full ? filter[lag * x.size() + i] + dynamic[i / head_dim * c_.kernel + lag]
                                      : filter[i * c_.kernel + c_.kernel - lag - 1];
                y += double(sample) * tap;
            }
            const float convolved = rounded((y + x[i]) * scale);
            const float previous = (add ? (*add)[i] : 0.f) + (residual ? (*residual)[i] : 0.f);
            result[i] = rounded(previous + convolved);
        }
        return result;
    }

    static void clip(std::span<float> view, std::span<const float> scale, float threshold, double tau) {
        if (!scale.empty())
            for (std::size_t i = 0; i < view.size(); ++i) view[i] *= scale[i];
        const double factor = std::min(1., threshold / (std::sqrt(dot(view, view)) + 1e-6));
        for (float& x : view) x = rounded(rounded(x * factor) * tau);
    }

    Row attention(const std::string& prefix, const Streams& input, History& history, bool local) const {
        const auto h = local ? c_.swa : c_.full;
        const auto tau = local ? 1. : 1 + c_.log_scaling_alpha *
            std::log(std::max(1., double(position_ + 1) / c_.log_scaling_floor));
        auto w = [&](const char* suffix) { return get(prefix + "attn." + suffix); };
        const auto xk = matvec(w("wk_dv.weight"), input[1]), xv = matvec(w("wv_dv.weight"), input[2]);
        auto keys = short_conv(xk, history.raw_k, w(local ? "k_sconv.weight" : "k_sconv.static_w"),
                               local ? Row{} : matvec(w("k_sconv.weight_proj"), input[1]), h.dim);
        auto values = short_conv(xv, history.raw_v, w(local ? "v_sconv.weight" : "v_sconv.static_w"),
                                 local ? Row{} : matvec(w("v_sconv.weight_proj"), input[2]), h.dim);
        for (std::size_t j = 0; j < h.kv; ++j) {
            clip(std::span(keys).subspan(j * h.dim, h.dim), {}, c_.qk_clip, 1.);
            auto v = std::span(values).subspan(j * h.dim, h.dim);
            const auto gain = 1 / std::sqrt(dot(v, v) / h.dim + c_.norm_eps);
            for (float& x : v) x = rounded(x * gain);
        }
        history.key.push_back(std::move(keys));
        history.value.push_back(std::move(values));
        auto q = matvec(w("wq_du.weight"), input[0]);
        auto r = matvec(w("wr_du.weight"), input[0]);
        const auto qscale = w("q_l2_clip.scale"), rscale = w("rel_l2_clip.scale"), rel = w("rel_logits_proj.proj");
        const auto sink = matvec(w("attn_sink_proj.weight"), input[0]);
        const auto gate = matvec(matrix_weights(host_, "model.llm." + prefix + "attn.gate_attn.weight"), input[0]);
        Row output(h.query * h.dim);
        const auto extent = local ? c_.window : c_.extent;
        const auto begin = local && position_ + 1 > c_.window ? position_ + 1 - c_.window : 0;
        for (std::size_t head = 0; head < h.query; ++head) {
            auto qrow = std::span(q).subspan(head * h.dim, h.dim);
            auto rrow = std::span(r).subspan(head * c_.d_rel, c_.d_rel);
            clip(qrow, std::span(qscale).subspan(head * h.dim, h.dim), c_.qk_clip, tau);
            clip(rrow, std::span(rscale).subspan(head * c_.d_rel, c_.d_rel), c_.rel_clip, tau);
            const auto offset = head / (h.query / h.kv) * h.dim;
            std::vector<double> scores{sink[head]};
            for (std::size_t t = begin; t <= position_; ++t) {
                const auto lag = position_ - t;
                double bias = 0;
                if (lag < extent)
                    for (std::size_t j = 0; j < c_.d_rel; ++j) bias += double(rrow[j]) * rel[j * extent + lag];
                scores.push_back(dot(qrow, std::span(history.key[t]).subspan(offset, h.dim)) /
                                 std::sqrt(double(h.dim)) + rounded(bias));
            }
            const auto best = *std::max_element(scores.begin(), scores.end());
            for (double& score : scores) score = std::exp(score - best);
            const double denominator = std::accumulate(scores.begin(), scores.end(), 0.);
            for (std::size_t j = 0; j < h.dim; ++j) {
                double acc = 0;
                for (std::size_t t = begin; t <= position_; ++t)
                    acc += history.value[t][offset + j] * scores[1 + t - begin] / denominator;
                output[head * h.dim + j] = rounded(acc * sigmoid(gate[head * h.dim + j]));
            }
        }
        return matvec(w("wo_ud.weight"), output);
    }

    Row moe(const std::string& prefix, const Row& x) const {
        const auto logits = matvec(get(prefix + "mlp.gate.weight"), x, false);
        const auto bias = get(prefix + "mlp.gate.bias");
        std::vector<std::size_t> ids(c_.experts);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](auto i, auto j) {
            return float(sigmoid(logits[i])) + bias[i] > float(sigmoid(logits[j])) + bias[j];
        });
        double sum = 0;
        for (std::size_t s = 0; s < c_.top_k; ++s) sum += sigmoid(logits[ids[s]]);
        const auto root = "model.llm." + prefix + "mlp.experts.";
        auto expert_dot = [&](const Row& input, const std::string& part, std::size_t expert, std::size_t i) {
            const auto quantized = require(host_.expert_row(root + part, expert, i));
            Row w(quantized.size());
            std::transform(quantized.begin(), quantized.end(), w.begin(), decode);
            return rounded(dot(input, w));
        };
        std::vector<double> total(x.size());
        for (std::size_t s = 0; s < c_.top_k; ++s) {
            const auto e = ids[s];
            const auto gain = c_.route_scale * sigmoid(logits[e]) / sum;
            Row activated(c_.intermediate);
            for (std::size_t i = 0; i < activated.size(); ++i) {
                const auto gate = expert_dot(x, "w13_weight", e, 2 * i);
                const auto up = expert_dot(x, "w13_weight", e, 2 * i + 1);
                activated[i] = rounded(gain * cap(gate, c_.gate_softcap) * sigmoid(gate) * cap(up, c_.up_softcap));
            }
            for (std::size_t i = 0; i < total.size(); ++i) total[i] += expert_dot(activated, "w2_weight", e, i);
        }
        Row out(x.size());
        std::transform(total.begin(), total.end(), out.begin(), rounded);
        return out;
    }

    void layer(Stack& stack, const Stack& bank, std::size_t i, History& history) const {
        const std::string p = "layers." + std::to_string(i) + ".";
        const bool local = c_.local[i], first = i % 6 == 0;
        const std::array<std::string, 4> streams{"attn", "k", "v", "mlp"};
        const std::array<const char*, 3> norm_names{"q_input_norm", "k_input_norm", "v_input_norm"};
        std::array<Row, 4> norms;
        std::array<Controller, 4> controls{};
        std::array<std::array<Row, 3>, 4> control_weights;
        Streams dest, message;
        for (std::size_t s = 0; s < 4; ++s) {
            const std::string norm = s == 3 ? "mlp_norm" : local ? "attn_norm" : norm_names[s];
            norms[s] = get(p + norm + ".weight");
            if (!bank.empty()) {
                const auto base = p + "controllers." + streams[s] + ".";
                auto& w = control_weights[s];
                w = {matrix_weights(host_, "model.llm." + base + "down_weight"),
                     matrix_weights(host_, "model.llm." + base + "gain_weight"),
                     matrix_weights(host_, "model.llm." + base + "forget_weight")};
                controls[s] = {w[0], w[1], w[2], norms[s]};
            }
        }
        Row queries;
        if (i) queries = get("attn_res.attn_queries." + std::to_string(i - 1));
        for (std::size_t s = 0; s < 3; ++s)
            dest[s] = i ? mix(stack, std::span(queries).subspan((local ? 0 : s) * c_.hidden, c_.hidden),
                              c_.normalize_values) : stack.front();
        if (bank.empty()) {
            for (std::size_t s = 0; s < 3; ++s) dest[s] = normalize(std::move(dest[s]), norms[s], c_.norm_eps);
        } else {
            auto query_pair = [&](const char* name) {
                const auto flat = get(name);
                const auto t = flat.begin() + (i - 6) * 2 * c_.hidden;
                return std::array{Row(t, t + c_.hidden), Row(t + c_.hidden, t + 2 * c_.hidden)};
            };
            message = require(shelf::inkling2::reference::cross_pass_messages(
                bank, query_pair("middle_cycle_cross_pass_queries"), query_pair("middle_cycle_cross_pass_kv_queries")));
            dest[3] = Row(c_.hidden);
        }
        const auto input = bank.empty() ? dest : require(shelf::inkling2::reference::blend(dest, message, controls, c_.norm_eps));
        const auto attn = short_conv(attention(p, input, history, local), history.attn,
                                     get(p + "attn_sconv.weight"), {}, 0);
        Stack temp = stack;
        if (first) temp.push_back(attn);
        else for (std::size_t j = 0; j < attn.size(); ++j) temp.back()[j] += attn[j];
        dest[3] = mix(temp, get("attn_res.mlp_queries." + std::to_string(i)), c_.normalize_values);
        const auto mlp_input = bank.empty() ? normalize(dest[3], norms[3], c_.norm_eps)
            : require(shelf::inkling2::reference::blend(dest, message, controls, c_.norm_eps))[3];
        auto out = short_conv(moe(p, mlp_input), history.mlp, get(p + "mlp_sconv.weight"),
                              {}, 0, &attn, first ? nullptr : &stack.back());
        if (first) stack.push_back(std::move(out));
        else stack.back() = std::move(out);
    }

    const HostCheckpoint& host_;
    const Config& c_;
    std::array<History, 48> history_;
    std::size_t position_ = 0;
};

}
