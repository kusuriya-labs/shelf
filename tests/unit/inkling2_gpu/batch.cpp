#include "fixture.h"

namespace inkling2_gpu_test {

void linear_int8_w32_batches(gpu::GpuArena& arena) {
    struct Case { int rows, cols, batch; bool round; float cap; };
    for (const Case c : {Case{64, 256, 1, true, 0}, {64, 512, 15, true, 0}, {128, 256, 16, true, 0},
                          {3072, 2304, 1, true, 0}, {3072, 2304, 32, true, 0}, {64, 512, 130, true, 0},
                          {3072, 2304, 130, true, 0}, {64, 256, 4, false, 30.f}}) {
        const auto x = encoded(noise(static_cast<std::size_t>(c.batch) * c.cols, 71, 1.f));
        const auto w_src = noise(static_cast<std::size_t>(c.rows) * c.cols, 72, .05f);
        const auto q = quantize_host_int8_w32(w_src, c.rows, c.cols);
        auto* out = buffer<float>(arena, static_cast<std::size_t>(c.batch) * c.rows);
        const auto* x_d = upload<bf16_t>(arena, x);
        const auto* c_d = upload<std::int8_t>(arena, q.codes);
        const auto* s_d = upload<fp16_t>(arena, q.scales);
        hip(gpu_ops::linear_int8_w32(x_d, c_d, s_d, out, c.rows, c.cols, c.round, c.cap, nullptr, c.batch));
        const auto& ref_w = (c.batch >= 16 && !c.cap) ? q.dequant_bf16 : q.dequant;
        std::vector<double> expected(static_cast<std::size_t>(c.batch) * c.rows);
        for (int b = 0; b < c.batch; ++b)
            for (int r = 0; r < c.rows; ++r) {
                double acc = 0;
                for (int k = 0; k < c.cols; ++k)
                    acc += double(decode(x[static_cast<std::size_t>(b) * c.cols + k])) *
                           double(ref_w[static_cast<std::size_t>(r) * c.cols + k]);
                expected[static_cast<std::size_t>(b) * c.rows + r] = c.cap ? c.cap * std::tanh(acc / c.cap) : acc;
            }
        const auto actual = download(out, expected.size());
        if (c.round) match_bf16(actual, expected, .02, "Int8W32 projection differs from FP64 reference");
        else
            for (std::size_t i = 0; i < actual.size(); ++i)
                check(std::abs(actual[i] - expected[i]) <= 2e-5 * (1 + std::abs(expected[i])),
                      "Int8W32 FP32 projection differs from FP64 reference");
    }
    const auto* dummy_x = buffer<bf16_t>(arena, 64);
    const auto* dummy_c = buffer<std::int8_t>(arena, 64);
    const auto* dummy_s = buffer<fp16_t>(arena, 2);
    auto* dummy_o = buffer<float>(arena, 64);
    check(gpu_ops::linear_int8_w32(dummy_x, dummy_c, dummy_s, dummy_o, 4, 48, true, 0, nullptr, 1) == hipErrorInvalidValue,
          "Int8W32 rejects cols not divisible by 32");
    check(gpu_ops::linear_int8_w32(dummy_x, nullptr, dummy_s, dummy_o, 4, 32, true, 0, nullptr, 1) == hipErrorInvalidValue,
          "Int8W32 rejects null codes");
    check(gpu_ops::linear_int8_w32(dummy_x, dummy_c, dummy_s, dummy_o, 0, 32, true, 0, nullptr, 1) == hipErrorInvalidValue,
          "Int8W32 rejects zero rows");
}

void controller_int8_w32_batches(gpu::GpuArena& arena) {
    constexpr int d = 256, r = Config::gate_rank;
    const float eps = 1e-6f;
    for (const int batch : {1, 130}) {
        for (const bool mixed : {false, true}) {
            const auto dest = noise(batch * d, 81 + batch, .05f);
            const auto msg = noise(batch * d, 82 + batch, .05f);
            const auto down_raw = noise(r * 2 * d, 83, .01f);
            const auto gain_raw = noise(d * r, 84, .02f);
            const auto forget_raw = noise(d * r, 85, .02f);
            auto norm = noise(d, 86, .25f);
            for (float& x : norm) x += 1.f;

            const auto down_q = quantize_host_int8_w32(down_raw, r, 2 * d);
            const auto gain_q = quantize_host_int8_w32(gain_raw, d, r);
            const auto forget_q = quantize_host_int8_w32(forget_raw, d, r);

            const auto* norm_d = upload<bf16_t>(arena, encoded(norm));
            gpu_ops::Controller w{};
            w.norm = norm_d;
            if (mixed) {
                w.down = upload<bf16_t>(arena, encoded(down_raw));
                w.gain_codes = upload<std::int8_t>(arena, gain_q.codes);
                w.gain_scales = upload<fp16_t>(arena, gain_q.scales);
                w.forget = upload<bf16_t>(arena, encoded(forget_raw));
            } else {
                w.down_codes = upload<std::int8_t>(arena, down_q.codes);
                w.down_scales = upload<fp16_t>(arena, down_q.scales);
                w.gain_codes = upload<std::int8_t>(arena, gain_q.codes);
                w.gain_scales = upload<fp16_t>(arena, gain_q.scales);
                w.forget_codes = upload<std::int8_t>(arena, forget_q.codes);
                w.forget_scales = upload<fp16_t>(arena, forget_q.scales);
            }

            auto* dest_d = upload<float>(arena, dest);
            const auto* msg_d = upload<float>(arena, msg);
            auto* pair = buffer<bf16_t>(arena, batch * 2 * d);
            auto* rank = buffer<float>(arena, batch * r);
            auto* out = buffer<bf16_t>(arena, batch * d);
            hip(gpu_ops::blend(dest_d, msg_d, w, pair, rank, out, d, eps, nullptr, batch));
            const auto raw = download(out, batch * d);
            Row actual(raw.size());
            std::transform(raw.begin(), raw.end(), actual.begin(), decode);

            Row ref_down(r * 2 * d), ref_gain(d * r), ref_forget(d * r);
            if (mixed) {
                for (std::size_t i = 0; i < ref_down.size(); ++i) ref_down[i] = rounded(down_raw[i]);
                ref_gain = gain_q.dequant;
                for (std::size_t i = 0; i < ref_forget.size(); ++i) ref_forget[i] = rounded(forget_raw[i]);
            } else {
                ref_down = down_q.dequant;
                ref_gain = gain_q.dequant;
                ref_forget = forget_q.dequant;
            }
            for (int b = 0; b < batch; ++b) {
                Streams ds{}, ms{};
                ds[0] = Row(dest.begin() + b * d, dest.begin() + (b + 1) * d);
                ms[0] = Row(msg.begin() + b * d, msg.begin() + (b + 1) * d);
                for (int s = 1; s < 4; ++s) { ds[s] = ds[0]; ms[s] = ms[0]; }
                std::array<Controller, 4> cs{};
                for (int s = 0; s < 4; ++s) cs[s] = {ref_down, ref_gain, ref_forget, norm};
                const auto expected = require(reference::blend(ds, ms, cs, eps))[0];
                const Row got(actual.begin() + b * d, actual.begin() + (b + 1) * d);
                check(max_error(got, expected) <= .015625f, "Int8W32 controller blend mismatch");
            }
        }
    }
}

void linear_batches(gpu::GpuArena& arena) {
    struct Case { int rows, cols, batch; bool round; float cap; };
    for (const Case c : {Case{1024, 1024, 1, true, 0}, {400, 1024, 3, true, 0}, {200, 512, 15, true, 0},
                          {256, 1024, 16, true, 0}, {1024, 1024, 130, true, 0}, {128, 1024, 40, false, 0},
                          {128, 1024, 1, false, 0}, {64, 256, 1, true, 0}, {24, 256, 131, true, 0},
                          {1024, 512, 8, false, 30.f}}) {
        const auto x = encoded(noise(static_cast<std::size_t>(c.batch) * c.cols, 1, 1));
        const auto w = encoded(noise(static_cast<std::size_t>(c.rows) * c.cols, 2, .05f));
        auto* out = buffer<float>(arena, static_cast<std::size_t>(c.batch) * c.rows);
        hip(gpu_ops::linear(upload<bf16_t>(arena, x), upload<bf16_t>(arena, w), out, c.rows, c.cols,
                            c.round, c.cap, nullptr, c.batch));
        std::vector<double> expected(static_cast<std::size_t>(c.batch) * c.rows);
        for (int b = 0; b < c.batch; ++b)
            for (int r = 0; r < c.rows; ++r) {
                double acc = 0;
                for (int k = 0; k < c.cols; ++k)
                    acc += double(decode(x[static_cast<std::size_t>(b) * c.cols + k])) *
                           decode(w[static_cast<std::size_t>(r) * c.cols + k]);
                expected[static_cast<std::size_t>(b) * c.rows + r] = c.cap ? c.cap * std::tanh(acc / c.cap) : acc;
            }
        const auto actual = download(out, expected.size());
        if (c.round) match_bf16(actual, expected, .02, "BF16 projection differs from FP64 reference");
        else
            for (std::size_t i = 0; i < actual.size(); ++i)
                check(std::abs(actual[i] - expected[i]) <= 2e-5 * (1 + std::abs(expected[i])),
                      "FP32 projection differs from FP64 reference");
    }
}

void conv_batches(gpu::GpuArena& arena) {
    constexpr int width = 256, taps = 4, head = 64, count = 37, heads = width / head;
    for (const bool dynamic : {false, true}) {
        for (const int start : {0, 11}) {
            const auto weight = upload<bf16_t>(arena, encoded(noise(width * taps, 3, .5f)));
            const auto dyn = upload<float>(arena, noise(count * heads * taps, 4, .3f));
            auto values = noise(count * width, 5, 1);
            for (auto& v : values) v = rounded(v);
            const auto x = upload<float>(arena, values);
            const auto add = upload<float>(arena, noise(count * width, 6, .5f));
            const auto residual = upload<float>(arena, noise(count * width, 7, .5f));
            const auto seed = encoded(noise(gpu_ops::history_ring * width, 8, 1));
            auto run = [&](const std::vector<int>& parts) {
                auto* history = upload<bf16_t>(arena, seed);
                auto* out = buffer<float>(arena, count * width);
                int at = 0;
                for (const int n : parts) {
                    gpu_ops::conv(x + at * width,
                                  {weight, dynamic ? dyn + at * heads * taps : nullptr, history, width, taps, head},
                                  start + at, add + at * width, residual + at * width, out + at * width, nullptr, n);
                    at += n;
                }
                return std::pair{download(out, count * width), download(history, gpu_ops::history_ring * width)};
            };
            const auto single = run(std::vector<int>(count, 1));
            for (const auto& parts : {std::vector<int>{count}, {20, 17}, {3, 1, 33}, {16, 16, 5}}) {
                const auto chunked = run(parts);
                check(chunked.first == single.first, "batched short convolution output differs from decode");
                check(chunked.second.size() == single.second.size() &&
                      !std::memcmp(chunked.second.data(), single.second.data(), single.second.size() * sizeof(bf16_t)),
                      "batched short convolution history differs from decode");
            }
        }
    }
}

void route_batches(gpu::GpuArena& arena) {
    constexpr int experts = 128, top_k = 8, batch = 20;
    auto logits = noise(batch * experts, 11, 5.f);
    auto bias = noise(experts, 12, .5f);
    bias[5] = bias[17] = 3.f;
    for (int r = 0; r < batch; ++r) logits[r * experts + 17] = logits[r * experts + 5];
    for (int e = 40; e < 60; ++e) logits[2 * experts + e] = .3f;
    auto* ids = buffer<int>(arena, batch * top_k);
    auto* routes = buffer<float>(arena, batch * top_k);
    gpu_ops::route(upload<float>(arena, logits), upload<float>(arena, bias), ids, routes, experts, top_k, 8.f,
                   nullptr, batch);
    const auto actual_ids = download(ids, batch * top_k);
    const auto actual_routes = download(routes, batch * top_k);
    for (int r = 0; r < batch; ++r) {
        std::vector<int> order(experts);
        std::iota(order.begin(), order.end(), 0);
        auto key = [&](int e) { return 1.f / (1.f + std::exp(-logits[r * experts + e])) + bias[e]; };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key(a) > key(b); });
        double total = 0;
        for (int s = 0; s < top_k; ++s) total += sigmoid(logits[r * experts + order[s]]);
        for (int s = 0; s < top_k; ++s) {
            check(actual_ids[r * top_k + s] == order[s], "parallel top-k selection or tie order mismatch");
            const double expected = 8 * sigmoid(logits[r * experts + order[s]]) / total;
            check(std::abs(actual_routes[r * top_k + s] - expected) <= 1e-5 * expected, "route weight mismatch");
        }
    }
}

void grouped_experts(const HostCheckpoint& host, gpu::GpuArena& arena) {
    const int experts = host.config().experts, top_k = host.config().top_k;
    for (const int layer : {19, 20}) {
        const std::string root = "model.llm.layers." + std::to_string(layer) + ".mlp.experts.";
        for (const int batch : {16, 33, 70}) {
            std::vector<int> assigned(batch * top_k);
            for (int t = 0; t < batch; ++t)
                for (int s = 0; s < top_k; ++s) assigned[t * top_k + s] = (t * 7 + s) % experts;
            auto* ids = upload<int>(arena, assigned);
            auto* routes = buffer<int>(arena, experts * batch);
            auto* counts = buffer<int>(arena, experts);
            auto* tiles = buffer<int>(arena, 1 + experts + batch * top_k / gpu_ops::expert_tile);
            gpu_ops::group_experts(ids, routes, counts, tiles, experts, batch, top_k, gpu_ops::expert_tile, nullptr);
            for (const bool broadcast : {true, false}) {
                const std::string part = broadcast ? "w13_weight" : "w2_weight";
                const auto packed = load_packed(host, arena, root + part);
                const auto inputs = batch * (broadcast ? 1 : top_k);
                const auto x = encoded(noise(static_cast<std::size_t>(inputs) * packed.cols, 21 + broadcast, .5f));
                const auto* x_d = upload<bf16_t>(arena, x);
                const std::size_t n = static_cast<std::size_t>(batch) * top_k * packed.rows;
                auto* grouped = buffer<float>(arena, n);
                auto* single = buffer<float>(arena, n);
                gpu_ops::grouped_linear(x_d, packed, routes, counts, tiles, grouped, experts, batch, top_k,
                                         gpu_ops::expert_tile, broadcast, nullptr);
                gpu_ops::packed_linear(x_d, packed, ids, single, top_k, broadcast, nullptr, true, batch);
                const auto actual = download(grouped, n);
                const auto baseline = download(single, n);
                std::vector<double> baseline_double(baseline.begin(), baseline.end());
                match_bf16(actual, baseline_double, .03, "grouped WMMA experts differ from native GEMV");
                for (const int slot : {0, batch * top_k / 2, batch * top_k - 1}) {
                    const int expert = assigned[slot], input = broadcast ? slot / top_k : slot;
                    std::vector<double> expected(packed.rows);
                    for (int row = 0; row < packed.rows; ++row) {
                        const auto weight = require(host.expert_row(root + part, expert, row));
                        for (int k = 0; k < packed.cols; ++k)
                            expected[row] += double(decode(x[static_cast<std::size_t>(input) * packed.cols + k])) *
                                             decode(weight[k]);
                    }
                    match_bf16(Row(actual.begin() + static_cast<std::size_t>(slot) * packed.rows,
                                   actual.begin() + static_cast<std::size_t>(slot + 1) * packed.rows),
                               expected, .03, "grouped WMMA experts differ from FP64 reference");
                }
            }
        }
    }
}

void grouped_moe(gpu::GpuArena& arena) {
    constexpr int d = 64, mid = 64, experts = 7, top_k = 4, batch = 139;
    constexpr float gate_cap = 4, up_cap = 25;
    std::vector<int> assigned(batch * top_k);
    for (int i = 0; i < batch; ++i) {
        assigned[i * top_k] = 0;
        for (int j = 1; j < top_k; ++j) assigned[i * top_k + j] = (i * 3 + j) % (experts - 1) + 1;
    }
    const auto* ids = upload<int>(arena, assigned);
    auto* routes = buffer<int>(arena, experts * batch);
    auto* counts = buffer<int>(arena, experts);
    auto* tiles = buffer<int>(arena, 1 + experts + batch * top_k / gpu_ops::expert_tile);
    auto gains = noise(batch * top_k, 18, .5f);
    for (auto& v : gains) v += .6f;
    const auto* gains_d = upload<float>(arena, gains);
    const auto* x = upload<bf16_t>(arena, encoded(noise(batch * d, 19, .3f)));
    auto* active = buffer<bf16_t>(arena, batch * top_k * mid);
    auto* slots = buffer<bf16_t>(arena, batch * top_k * d);
    auto* scratch = buffer<float>(arena, batch * top_k * 2 * mid);
    auto* out = buffer<float>(arena, batch * d);
    for (bool nv : {false, true}) {
        auto make = [&](int rows, int cols, unsigned shift) {
            std::vector<std::uint8_t> codes(experts * rows * cols / (nv ? 2 : 1));
            std::vector<std::uint8_t> scales(experts * rows * cols / (nv ? 16 : 32));
            for (std::size_t i = 0; i < codes.size(); ++i)
                codes[i] = (i * 59 + i / 11 + shift) % (nv ? 256 : 119);
            for (std::size_t i = 0; i < scales.size(); ++i)
                scales[i] = (nv ? 18 : 123) + (i + i / 7 + shift) % 7;
            const std::array<float, experts> amax{1.f, .7f, .5f, 1.3f, .9f, 1.5f, .91f};
            const float denom = 2.75f;
            return gpu_ops::Packed{upload<std::uint8_t>(arena, codes), upload<std::uint8_t>(arena, scales),
                                   nv ? upload<float>(arena, amax) : nullptr,
                                   nv ? upload<float>(arena, std::span(&denom, 1)) : nullptr, rows, cols};
        };
        const auto w13 = make(2 * mid, d, 8), w2 = make(d, mid, 19);
        gpu_ops::packed_linear(x, w13, ids, scratch, top_k, true, nullptr, true, batch);
        gpu_ops::swiglu(scratch, gains_d, active, mid, top_k, gate_cap, up_cap, nullptr, batch);
        gpu_ops::packed_linear(active, w2, ids, scratch, top_k, false, nullptr, true, batch);
        gpu_ops::combine(scratch, out, d, top_k, nullptr, batch);
        const auto expected = download(out, batch * d);
        for (int t : {64, 128}) {
            gpu_ops::group_experts(ids, routes, counts, tiles, experts, batch, top_k, t, nullptr);
            const auto ordered = download(routes, experts * batch);
            const auto sizes = download(counts, experts);
            for (int e = 0; e < experts; ++e) {
                std::vector<int> filtered;
                for (int s = 0; s < batch * top_k; ++s)
                    if (assigned[s] == e) filtered.push_back(s);
                check(static_cast<int>(filtered.size()) == sizes[e] &&
                      std::equal(filtered.begin(), filtered.end(), ordered.begin() + e * batch),
                      "expert route order or count mismatch");
            }
            gpu_ops::grouped_moe(x, w13, w2, routes, counts, tiles, gains_d, active, slots, out,
                                 experts, batch, top_k, t, gate_cap, up_cap, nullptr);
            match_bf16(download(out, batch * d), std::vector<double>(expected.begin(), expected.end()),
                       .03, "fused grouped MoE differs from individual expert GEMV");
        }
    }
}

void attention_batches(gpu::GpuArena& arena) {
    constexpr int heads = 24, kv_heads = 8, dim = 128, d_rel = 16, extent = 1024, kv_width = kv_heads * dim;
    struct Case { int window, position, batch; };
    for (const Case c : {Case{0, 0, 1}, {0, 5, 1}, {0, 63, 1}, {0, 64, 1}, {0, 65, 3}, {0, 700, 1}, {0, 300, 5},
                         {0, 200, 15}, {0, 300, 16}, {0, 0, 32}, {0, 100, 40}, {0, 1041, 35},
                         {200, 700, 1}, {200, 500, 7}, {200, 450, 40}, {32, 47, 77}}) {
        const int capacity = c.window ? c.window : 1100, total = c.position + c.batch;
        const auto keys = encoded(noise(static_cast<std::size_t>(total) * kv_width, 31, 1));
        const auto values = encoded(noise(static_cast<std::size_t>(total) * kv_width, 32, 1));
        const auto relative = encoded(noise(d_rel * extent, 33, .3f));
        auto q = noise(static_cast<std::size_t>(c.batch) * heads * dim, 34, 3.f);
        auto r = noise(static_cast<std::size_t>(c.batch) * heads * d_rel, 35, 1.f);
        for (auto& v : q) v = rounded(v);
        for (auto& v : r) v = rounded(v);
        const auto gate = noise(static_cast<std::size_t>(c.batch) * heads * dim, 36, 2.f);
        const auto sink = noise(static_cast<std::size_t>(c.batch) * heads, 37, 1.f);
        std::vector<bf16_t> ring_keys(static_cast<std::size_t>(capacity) * kv_width), ring_values(ring_keys.size());
        for (int p = 0; p < (c.batch == 1 ? c.position + 1 : c.position); ++p)
            for (int i = 0; i < kv_width; ++i) {
                ring_keys[static_cast<std::size_t>(p % capacity) * kv_width + i] = keys[static_cast<std::size_t>(p) * kv_width + i];
                ring_values[static_cast<std::size_t>(p % capacity) * kv_width + i] = values[static_cast<std::size_t>(p) * kv_width + i];
            }
        const std::vector<bf16_t> chunk_keys(keys.begin() + static_cast<std::size_t>(c.position) * kv_width, keys.end());
        const std::vector<bf16_t> chunk_values(values.begin() + static_cast<std::size_t>(c.position) * kv_width, values.end());
        const gpu_ops::Attention a{upload<float>(arena, q), upload<float>(arena, r), upload<float>(arena, gate),
                                   upload<float>(arena, sink), upload<bf16_t>(arena, relative),
                                   upload<bf16_t>(arena, ring_keys), upload<bf16_t>(arena, ring_values),
                                   c.batch > 1 ? upload<bf16_t>(arena, chunk_keys) : nullptr,
                                   c.batch > 1 ? upload<bf16_t>(arena, chunk_values) : nullptr,
                                   heads, kv_heads, dim, d_rel, extent, capacity, c.window, c.position};
        auto* partial = buffer<float>(arena, 15 * heads * gpu_ops::attention_splits * (dim + 2));
        auto* out = buffer<bf16_t>(arena, static_cast<std::size_t>(c.batch) * heads * dim);
        gpu_ops::attend(a, out, partial, nullptr, c.batch);
        std::vector<double> expected(static_cast<std::size_t>(c.batch) * heads * dim);
        for (int row = 0; row < c.batch; ++row) {
            const int pos = c.position + row, begin = c.window ? std::max(0, pos + 1 - c.window) : 0;
            for (int head = 0; head < heads; ++head) {
                const int kv = head / (heads / kv_heads), query = row * heads + head;
                std::vector<double> scores{sink[query]};
                for (int t = begin; t <= pos; ++t) {
                    double dot = 0, rel = 0;
                    for (int i = 0; i < dim; ++i)
                        dot += double(q[query * dim + i]) * decode(keys[static_cast<std::size_t>(t) * kv_width + kv * dim + i]);
                    if (pos - t < extent)
                        for (int j = 0; j < d_rel; ++j)
                            rel += double(r[query * d_rel + j]) * decode(relative[j * extent + pos - t]);
                    scores.push_back(dot / std::sqrt(double(dim)) + rounded(static_cast<float>(rel)));
                }
                const double best = *std::max_element(scores.begin(), scores.end());
                double denominator = 0;
                for (double& score : scores) denominator += (score = std::exp(score - best));
                for (int i = 0; i < dim; ++i) {
                    double acc = 0;
                    for (int t = begin; t <= pos; ++t)
                        acc += scores[1 + t - begin] *
                               decode(values[static_cast<std::size_t>(t) * kv_width + kv * dim + i]);
                    expected[query * dim + i] = acc / denominator * sigmoid(gate[query * dim + i]);
                }
            }
        }
        const auto raw = download(out, expected.size());
        Row actual(raw.size());
        std::transform(raw.begin(), raw.end(), actual.begin(), decode);
        match_bf16(actual, expected, .03, "attention differs from FP64 reference");
    }
}

void batched_kernels(const HostCheckpoint& host) {
    auto arena = require(gpu::GpuArena::create(0, std::size_t{1024} << 20));
    linear_batches(arena);
    linear_int8_w32_batches(arena);
    controller_int8_w32_batches(arena);
    conv_batches(arena);
    route_batches(arena);
    grouped_experts(host, arena);
    grouped_moe(arena);
    attention_batches(arena);
    decode_mixing(arena);
    decode_projections(arena);
    decode_attention_state(arena);
    decode_tail(arena);
    decode_experts(arena);
    flash_pv_cancellation(arena);
    flash_bias_rounding(arena);
    flash_precision(true);
    flash_precision(false);
    check(arena.shutdown());
    std::puts("batched kernels: projections, short conv, routing, grouped experts and attention match references");
}

}
