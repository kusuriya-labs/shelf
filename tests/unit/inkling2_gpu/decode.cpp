#include "fixture.h"

namespace inkling2_gpu_test {

template <class T>
bool identical(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T));
}

Row rounded_noise(std::size_t n, unsigned seed, float scale) {
    auto values = noise(n, seed, scale);
    for (float& v : values) v = rounded(v);
    return values;
}

void decode_mixing(gpu::GpuArena& arena) {
    namespace dec = decode_ops;
    constexpr int d = dec::hidden, rank = dec::gate_rank;
    const float eps = 1e-6f;
    const auto stack_d = upload<float>(arena, noise(5 * d, 41, 2.f));
    const auto bank_d = upload<float>(arena, noise(2 * d, 42, 2.f));
    const auto add_d = upload<float>(arena, noise(d, 43, .5f));
    const auto query_d = upload<float>(arena, noise(d, 44, .5f));
    const auto message_query_d = upload<float>(arena, noise(d, 45, .5f));
    auto norm = noise(d, 46, .25f);
    for (float& x : norm) x += 1.f;
    const auto* norm_d = upload<bf16_t>(arena, encoded(norm));
    const gpu_ops::Controller controller{upload<bf16_t>(arena, encoded(noise(rank * 2 * d, 47, .004f))),
                                         upload<bf16_t>(arena, encoded(noise(d * rank, 48, .008f))),
                                         upload<bf16_t>(arena, encoded(noise(d * rank, 49, .016f))), norm_d};
    auto* old_out = buffer<bf16_t>(arena, d);
    auto* new_out = buffer<bf16_t>(arena, d);
    auto* old_mixed = buffer<float>(arena, d);
    auto* old_message = buffer<float>(arena, d);
    auto* dest = buffer<float>(arena, d);
    auto* old_pair = buffer<bf16_t>(arena, 2 * d);
    auto* old_rank = buffer<float>(arena, rank);
    auto* new_mixed = buffer<float>(arena, d);
    auto* new_message = buffer<float>(arena, d);
    auto* new_pair = buffer<bf16_t>(arena, 2 * d);
    auto* new_rank = buffer<float>(arena, rank);
    for (const int rows : {1, 2, 4, 5}) {
        for (const bool addend : {false, true}) {
            for (const bool normalize : {false, true}) {
                gpu_ops::mix(stack_d, rows, addend ? add_d : nullptr, query_d, old_mixed, norm_d, old_out, d,
                             normalize, eps, nullptr, 1, d);
                dec::Streams streams{};
                streams.count = 1;
                streams.item[0].query = query_d;
                streams.item[0].norm = norm_d;
                streams.item[0].out = new_out;
                dec::mix(stack_d, rows, d, addend ? add_d : nullptr, streams, normalize, eps, nullptr);
                check(identical(download(old_out, d), download(new_out, d)), "decode AttnRes differs from batch-1 AttnRes");
                gpu_ops::mix(stack_d, rows, addend ? add_d : nullptr, query_d, old_mixed, nullptr, nullptr, d,
                             normalize, eps, nullptr, 1, d);
                gpu_ops::mix(bank_d, 2, nullptr, message_query_d, old_message, nullptr, nullptr, d, true, eps,
                             nullptr, 1, d);
                hip(hipMemcpy(dest, old_mixed, d * sizeof(float), hipMemcpyDeviceToDevice));
                hip(gpu_ops::blend(dest, old_message, controller, old_pair, old_rank, old_out, d, eps, nullptr, 1));
                streams.item[0] = {query_d, message_query_d, nullptr, new_out, new_mixed, new_message, new_rank,
                                   new_pair, controller};
                dec::mix_controlled(stack_d, rows, d, addend ? add_d : nullptr, bank_d, streams, normalize, eps,
                                    nullptr);
                dec::controller_rank(streams, nullptr);
                dec::controller_blend(streams, eps, nullptr);
                check(identical(download(old_mixed, d), download(new_mixed, d)), "decode controller mix differs");
                check(identical(download(old_message, d), download(new_message, d)), "decode controller message differs");
                check(identical(download(old_pair, 2 * d), download(new_pair, 2 * d)), "decode controller pair differs");
                check(identical(download(old_rank, rank), download(new_rank, rank)), "decode controller rank differs");
                check(identical(download(old_out, d), download(new_out, d)), "decode controller blend differs");
            }
        }
    }
    std::size_t flipped = 0;
    for (unsigned trial = 0; trial < 400; ++trial) {
        const int rows = 1 + trial % 5;
        const bool addend = trial & 1, normalize = trial & 2;
        const auto trial_stack = upload<float>(arena, noise(5 * d, 1000 + trial, 0.5f + trial % 7));
        const auto trial_add = upload<float>(arena, noise(d, 2000 + trial, 1.f));
        const auto trial_query = upload<float>(arena, noise(d, 3000 + trial, 1.f));
        auto trial_norm = noise(d, 4000 + trial, .5f);
        for (float& x : trial_norm) x += 1.f;
        const auto* trial_norm_d = upload<bf16_t>(arena, encoded(trial_norm));
        gpu_ops::mix(trial_stack, rows, addend ? trial_add : nullptr, trial_query, old_mixed, trial_norm_d, old_out, d,
                     normalize, eps, nullptr, 1, d);
        dec::Streams streams{};
        streams.count = 1;
        streams.item[0].query = trial_query;
        streams.item[0].norm = trial_norm_d;
        streams.item[0].out = new_out;
        dec::mix(trial_stack, rows, d, addend ? trial_add : nullptr, streams, normalize, eps, nullptr);
        const auto want = download(old_out, d), got = download(new_out, d);
        for (int i = 0; i < d; ++i) {
            if (want[i].data == got[i].data) continue;
            ++flipped;
            check(std::abs(decode(want[i]) - decode(got[i])) <= 2 * bf16_ulp(decode(want[i])),
                  "decode AttnRes differs from batch-1 AttnRes by more than one rounding step");
        }
    }
    check(flipped <= 400 * d / 10000, "decode AttnRes rounding flips exceed the allowed fraction");

    const auto down_q = quantize_host_int8_w32(noise(rank * 2 * d, 147, .004f), rank, 2 * d);
    const auto gain_q = quantize_host_int8_w32(noise(d * rank, 148, .008f), d, rank);
    const auto forget_q = quantize_host_int8_w32(noise(d * rank, 149, .016f), d, rank);
    gpu_ops::Controller i8_ctrl{};
    i8_ctrl.norm = norm_d;
    i8_ctrl.down_codes = upload<std::int8_t>(arena, down_q.codes);
    i8_ctrl.down_scales = upload<fp16_t>(arena, down_q.scales);
    i8_ctrl.gain_codes = upload<std::int8_t>(arena, gain_q.codes);
    i8_ctrl.gain_scales = upload<fp16_t>(arena, gain_q.scales);
    i8_ctrl.forget_codes = upload<std::int8_t>(arena, forget_q.codes);
    i8_ctrl.forget_scales = upload<fp16_t>(arena, forget_q.scales);
    gpu_ops::mix(stack_d, 4, add_d, query_d, old_mixed, nullptr, nullptr, d, true, eps, nullptr, 1, d);
    gpu_ops::mix(bank_d, 2, nullptr, message_query_d, old_message, nullptr, nullptr, d, true, eps, nullptr, 1, d);
    hip(hipMemcpy(dest, old_mixed, d * sizeof(float), hipMemcpyDeviceToDevice));
    hip(gpu_ops::blend(dest, old_message, i8_ctrl, old_pair, old_rank, old_out, d, eps, nullptr, 1));
    dec::Streams i8_streams{};
    i8_streams.count = 1;
    i8_streams.item[0] = {query_d, message_query_d, nullptr, new_out, new_mixed, new_message, new_rank,
                          new_pair, i8_ctrl};
    dec::mix_controlled(stack_d, 4, d, add_d, bank_d, i8_streams, true, eps, nullptr);
    dec::controller_rank(i8_streams, nullptr);
    dec::controller_blend(i8_streams, eps, nullptr);
    check(identical(download(old_rank, rank), download(new_rank, rank)), "decode int8_w32 controller rank differs");
    check(identical(download(old_out, d), download(new_out, d)), "decode int8_w32 controller blend differs");
}

void decode_projections(gpu::GpuArena& arena) {
    namespace dec = decode_ops;
    struct Case { int rows, cols; bool round; float cap; };
    const std::array<Case, 7> cases{{{3072, 2304, true, 0}, {384, 2304, true, 0}, {24, 2304, true, 0},
                                     {32, 2304, true, 0}, {128, 2304, false, 0}, {2304, 3072, true, 0},
                                     {4096, 2304, false, 30.f}}};
    dec::Tasks fused;
    std::vector<std::pair<float*, std::vector<float>>> expected;
    unsigned seed = 51;
    for (const auto& c : cases) {
        const auto* x = upload<bf16_t>(arena, encoded(noise(c.cols, seed++, 1.f)));
        const auto* w = upload<bf16_t>(arena, encoded(noise(static_cast<std::size_t>(c.rows) * c.cols, seed++, .05f)));
        auto* reference = buffer<float>(arena, c.rows);
        auto* single_out = buffer<float>(arena, c.rows);
        hip(gpu_ops::linear(x, w, reference, c.rows, c.cols, c.round, c.cap, nullptr, 1));
        dec::Tasks single;
        single.add(w, x, single_out, c.rows, c.cols, c.round, c.cap);
        dec::project(single, nullptr);
        const auto want = download(reference, c.rows);
        check(identical(want, download(single_out, c.rows)), "decode projection differs from batch-1 projection");
        if (c.rows == 4096) continue;
        auto* fused_out = buffer<float>(arena, c.rows);
        fused.add(w, x, fused_out, c.rows, c.cols, c.round, c.cap);
        expected.push_back({fused_out, want});
    }
    dec::project(fused, nullptr);
    for (const auto& [out, want] : expected)
        check(identical(want, download(out, want.size())), "fused decode projections differ");

    dec::Tasks mixed_tasks;
    std::vector<std::pair<float*, std::vector<float>>> mixed_expected;
    for (const auto& c : {Case{3072, 2304, true, 0}, {64, 256, true, 0}, {32, 96, true, 0}}) {
        const auto* x = upload<bf16_t>(arena, encoded(noise(c.cols, seed++, 1.f)));
        const auto q = quantize_host_int8_w32(noise(static_cast<std::size_t>(c.rows) * c.cols, seed++, .05f),
                                                c.rows, c.cols);
        const auto* c_d = upload<std::int8_t>(arena, q.codes);
        const auto* s_d = upload<fp16_t>(arena, q.scales);
        auto* ref_out = buffer<float>(arena, c.rows);
        auto* single_out = buffer<float>(arena, c.rows);
        auto* fused_out = buffer<float>(arena, c.rows);
        hip(gpu_ops::linear_int8_w32(x, c_d, s_d, ref_out, c.rows, c.cols, c.round, c.cap, nullptr, 1));
        const auto want = download(ref_out, c.rows);
        dec::Tasks single;
        single.add_int8_w32(c_d, s_d, x, single_out, c.rows, c.cols, c.round, c.cap);
        dec::project(single, nullptr);
        check(identical(want, download(single_out, c.rows)), "decode int8_w32 projection differs");
        mixed_tasks.add_int8_w32(c_d, s_d, x, fused_out, c.rows, c.cols, c.round, c.cap);
        mixed_expected.push_back({fused_out, want});
    }
    const auto* bf_x = upload<bf16_t>(arena, encoded(noise(2304, seed++, 1.f)));
    const auto* bf_w = upload<bf16_t>(arena, encoded(noise(384 * 2304, seed++, .05f)));
    auto* bf_ref = buffer<float>(arena, 384);
    auto* bf_fused = buffer<float>(arena, 384);
    hip(gpu_ops::linear(bf_x, bf_w, bf_ref, 384, 2304, true, 0, nullptr, 1));
    mixed_tasks.add(bf_w, bf_x, bf_fused, 384, 2304, true, 0);
    mixed_expected.push_back({bf_fused, download(bf_ref, 384)});
    dec::project(mixed_tasks, nullptr);
    for (const auto& [out, want] : mixed_expected)
        check(identical(want, download(out, want.size())), "fused mixed bf16/int8_w32 decode projections differ");
}

void decode_attention_state(gpu::GpuArena& arena) {
    namespace dec = decode_ops;
    constexpr int heads = 24, kv_heads = 8, dim = 128, d_rel = 16, extent = 1024, kv = kv_heads * dim, capacity = 16;
    const float qk_clip = 22.627417f, rel_clip = 8.f, eps = 1e-6f;
    for (const bool dynamic : {false, true}) {
        for (const int pos : {0, 1, 2, 5, 40}) {
            const float alpha = dynamic ? .1f : 0.f;
            const auto k = rounded_noise(kv, 61, 2.f), v = rounded_noise(kv, 62, 2.f);
            const auto taps = rounded_noise(kv_heads * 4, 63, .3f);
            const auto q = rounded_noise(heads * dim, 64, 3.f), r = rounded_noise(heads * d_rel, 65, 1.f);
            const auto k_conv = encoded(noise(gpu_ops::history_ring * kv, 66, .5f)), v_conv = encoded(noise(gpu_ops::history_ring * kv, 67, .5f));
            const auto q_scale = encoded(noise(heads * dim, 68, .25f)), r_scale = encoded(noise(heads * d_rel, 69, .25f));
            const auto history_k = encoded(noise(gpu_ops::history_ring * kv, 70, 1.f)), history_v = encoded(noise(gpu_ops::history_ring * kv, 71, 1.f));
            const std::vector<bf16_t> ring(static_cast<std::size_t>(capacity) * kv);
            const auto* k_d = upload<float>(arena, k);
            const auto* v_d = upload<float>(arena, v);
            const auto* taps_k = upload<float>(arena, taps);
            const auto* taps_v = upload<float>(arena, taps);
            const auto* k_conv_d = upload<bf16_t>(arena, k_conv);
            const auto* v_conv_d = upload<bf16_t>(arena, v_conv);
            const auto* q_scale_d = upload<bf16_t>(arena, q_scale);
            const auto* r_scale_d = upload<bf16_t>(arena, r_scale);
            const int position = pos;
            const auto* position_d = upload<int>(arena, std::span(&position, 1));
            struct State { float *q, *r; bf16_t *hk, *hv, *keys, *values; };
            auto state = [&]() {
                return State{upload<float>(arena, q), upload<float>(arena, r), upload<bf16_t>(arena, history_k),
                             upload<bf16_t>(arena, history_v), upload<bf16_t>(arena, ring), upload<bf16_t>(arena, ring)};
            };
            auto old_state = state(), new_state = state();
            auto* scratch = buffer<float>(arena, kv);
            const std::size_t offset = static_cast<std::size_t>(pos % capacity) * kv;
            gpu_ops::conv(k_d, {k_conv_d, dynamic ? taps_k : nullptr, old_state.hk, kv, 4, dim}, pos, nullptr, nullptr,
                          scratch, nullptr, 1);
            gpu_ops::cache(scratch, old_state.keys, kv_heads, dim, offset, qk_clip, eps, nullptr, 1);
            gpu_ops::conv(v_d, {v_conv_d, dynamic ? taps_v : nullptr, old_state.hv, kv, 4, dim}, pos, nullptr, nullptr,
                          scratch, nullptr, 1);
            gpu_ops::cache(scratch, old_state.values, kv_heads, dim, offset, 0, eps, nullptr, 1);
            gpu_ops::clip(old_state.q, q_scale_d, heads, dim, qk_clip, pos, alpha, 8192.f, nullptr, 1);
            gpu_ops::clip(old_state.r, r_scale_d, heads, d_rel, rel_clip, pos, alpha, 8192.f, nullptr, 1);
            dec::prepare({k_d, v_d, dynamic ? taps_k : nullptr, dynamic ? taps_v : nullptr, new_state.q, new_state.r,
                          k_conv_d, v_conv_d, q_scale_d, r_scale_d, new_state.hk, new_state.hv, new_state.keys,
                          new_state.values, position_d, capacity, 4, qk_clip, rel_clip, eps, alpha, 8192.f}, nullptr);
            check(identical(download(old_state.q, heads * dim), download(new_state.q, heads * dim)), "decode query clip differs");
            check(identical(download(old_state.r, heads * d_rel), download(new_state.r, heads * d_rel)), "decode relative clip differs");
            check(identical(download(old_state.hk, gpu_ops::history_ring * kv), download(new_state.hk, gpu_ops::history_ring * kv)), "decode key history differs");
            check(identical(download(old_state.hv, gpu_ops::history_ring * kv), download(new_state.hv, gpu_ops::history_ring * kv)), "decode value history differs");
            check(identical(download(old_state.keys, capacity * kv), download(new_state.keys, capacity * kv)), "decode key cache differs");
            check(identical(download(old_state.values, capacity * kv), download(new_state.values, capacity * kv)), "decode value cache differs");
        }
    }
    struct Case { int window, position; };
    for (const Case c : {Case{0, 0}, {0, 5}, {0, 11}, {0, 12}, {0, 13}, {0, 14}, {0, 15}, {0, 16}, {0, 31}, {0, 63}, {0, 64}, {0, 129}, {0, 700}, {200, 50}, {200, 700}, {1024, 1500}}) {
        const int ring = c.window ? c.window : 1100;
        const auto keys = upload<bf16_t>(arena, encoded(noise(static_cast<std::size_t>(ring) * kv, 81, 1.f)));
        const auto values = upload<bf16_t>(arena, encoded(noise(static_cast<std::size_t>(ring) * kv, 82, 1.f)));
        const auto relative = upload<bf16_t>(arena, encoded(noise(d_rel * extent, 83, .3f)));
        const auto q = upload<float>(arena, noise(heads * dim, 84, 3.f));
        const auto r = upload<float>(arena, noise(heads * d_rel, 85, 1.f));
        const auto gate = upload<float>(arena, noise(heads * dim, 86, 2.f));
        const auto sink = upload<float>(arena, noise(heads, 87, 1.f));
        auto* old_partial = buffer<float>(arena, 15 * heads * gpu_ops::attention_splits * (dim + 2));
        auto* new_partial = buffer<float>(arena, heads * dec::attention_splits * (dim + 2));
        auto* old_out = buffer<bf16_t>(arena, heads * dim);
        auto* new_out = buffer<bf16_t>(arena, heads * dim);
        const int position = c.position;
        const auto* position_d = upload<int>(arena, std::span(&position, 1));
        gpu_ops::attend({q, r, gate, sink, relative, keys, values, nullptr, nullptr, heads, kv_heads, dim, d_rel, extent,
                         ring, c.window, c.position}, old_out, old_partial, nullptr, 1);
        dec::attend({q, r, gate, sink, relative, keys, values, new_partial, new_out, position_d, ring, c.window, extent, dim},
                    nullptr);
        const auto want = download(old_out, heads * dim), got = download(new_out, heads * dim);
        check(identical(want, got), "decode attention differs");
    }
}

void decode_tail(gpu::GpuArena& arena) {
    namespace dec = decode_ops;
    constexpr int d = dec::hidden, experts = dec::experts, top = dec::top_k;
    const auto router = upload<bf16_t>(arena, encoded(noise(static_cast<std::size_t>(experts) * d, 91, .05f)));
    const auto x = upload<bf16_t>(arena, encoded(noise(d, 92, 1.f)));
    const auto bias = upload<float>(arena, noise(experts, 93, .5f));
    auto* logits = buffer<float>(arena, experts);
    auto* ids = buffer<int>(arena, top);
    auto* routes = buffer<float>(arena, top);
    auto* old_logits = buffer<float>(arena, experts);
    auto* old_ids = buffer<int>(arena, top);
    auto* old_routes = buffer<float>(arena, top);
    auto* counter = buffer<unsigned>(arena, 1);
    hip(hipMemset(counter, 0, sizeof(unsigned)));
    hip(gpu_ops::linear(x, router, old_logits, experts, d, false, 0, nullptr, 1));
    gpu_ops::route(old_logits, bias, old_ids, old_routes, experts, top, 8.f, nullptr, 1);
    for (int repeat = 0; repeat < 2; ++repeat) {
        dec::route({router, x, bias, logits, ids, routes, counter, 8.f}, nullptr);
        check(identical(download(old_logits, experts), download(logits, experts)), "decode router logits differ");
        check(identical(download(old_ids, top), download(ids, top)), "decode router ids differ");
        check(identical(download(old_routes, top), download(routes, top)), "decode router weights differ");
    }
    // 入力・出力領域を切り替えながら同じ counter を再利用しても、前回の route の完了状態が残らないこと。
    struct Route { const bf16_t* x; const float* bias; float *logits, *routes; int* ids; float *old_logits, *old_routes; int* old_ids; };
    auto make_route = [&](const bf16_t* x_in, const float* bias_in) {
        Route r{x_in, bias_in, buffer<float>(arena, experts), buffer<float>(arena, top), buffer<int>(arena, top),
                buffer<float>(arena, experts), buffer<float>(arena, top), buffer<int>(arena, top)};
        hip(gpu_ops::linear(x_in, router, r.old_logits, experts, d, false, 0, nullptr, 1));
        gpu_ops::route(r.old_logits, bias_in, r.old_ids, r.old_routes, experts, top, 8.f, nullptr, 1);
        return r;
    };
    const std::array<Route, 2> sets{make_route(x, bias),
                                    make_route(upload<bf16_t>(arena, encoded(noise(d, 107, 1.f))),
                                               upload<float>(arena, noise(experts, 108, .5f)))};
    for (const int which : {0, 1, 1, 0, 1, 0, 0}) {
        const auto& r = sets[which];
        dec::route({router, r.x, r.bias, r.logits, r.ids, r.routes, counter, 8.f}, nullptr);
        check(identical(download(r.old_logits, experts), download(r.logits, experts)), "reused router logits differ");
        check(download(r.old_ids, top) == download(r.ids, top), "reused router ids differ");
        check(identical(download(r.old_routes, top), download(r.routes, top)), "reused router weights differ");
    }
    const auto weight = upload<bf16_t>(arena, encoded(noise(static_cast<std::size_t>(d) * dec::q_width, 94, .05f)));
    const auto attended = upload<bf16_t>(arena, encoded(noise(dec::q_width, 95, 1.f)));
    const auto conv_weight = upload<bf16_t>(arena, encoded(noise(4 * d, 96, .5f)));
    const auto history = encoded(noise(gpu_ops::history_ring * d, 97, 1.f));
    auto* old_history = upload<bf16_t>(arena, history);
    auto* new_history = upload<bf16_t>(arena, history);
    auto* attn = buffer<float>(arena, d);
    auto* old_conv = buffer<float>(arena, d);
    auto* new_conv = buffer<float>(arena, d);
    for (const int pos : {0, 2, 9}) {
        const int position = pos;
        const auto* position_d = upload<int>(arena, std::span(&position, 1));
        hip(gpu_ops::linear(attended, weight, attn, d, dec::q_width, true, 0, nullptr, 1));
        gpu_ops::conv(attn, {conv_weight, nullptr, old_history, d, 4, 0}, pos, nullptr, nullptr, old_conv, nullptr, 1);
        dec::output_projection(weight, attended, new_conv, {conv_weight, new_history, position_d, 4}, nullptr);
        check(identical(download(old_conv, d), download(new_conv, d)), "decode output projection differs");
        check(identical(download(old_history, gpu_ops::history_ring * d), download(new_history, gpu_ops::history_ring * d)), "decode output history differs");
    }
}

void decode_experts(gpu::GpuArena& arena) {
    namespace dec = decode_ops;
    constexpr int d = dec::hidden, mid = dec::intermediate, top = dec::top_k, population = 16;
    const auto cfg_gate = 4.f, cfg_up = 25.f;
    std::uint64_t state = 0x1234567;
    auto next = [&]() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<std::uint32_t>(state >> 33);
    };
    for (const bool nvfp4 : {true, false}) {
        auto packed = [&](int rows, int cols) {
            const std::size_t codes = static_cast<std::size_t>(population) * rows * (nvfp4 ? cols / 2 : cols);
            const std::size_t scales = static_cast<std::size_t>(population) * rows * (nvfp4 ? cols / 16 : cols / 32);
            std::vector<std::uint8_t> code_bytes(codes), scale_bytes(scales);
            for (auto& b : code_bytes) {
                b = next() & 255;
                if (!nvfp4 && (b & 0x7f) == 0x7f) b = 0x3a;
            }
            for (auto& b : scale_bytes) b = nvfp4 ? 0x30 + next() % 16 : 118 + next() % 6;
            const std::vector<float> amax(population, 2688.f * .01f), denominator{2688.f};
            return gpu_ops::Packed{reinterpret_cast<const std::uint8_t*>(upload<std::uint8_t>(arena, code_bytes)),
                                   reinterpret_cast<const std::uint8_t*>(upload<std::uint8_t>(arena, scale_bytes)),
                                   nvfp4 ? upload<float>(arena, amax) : nullptr,
                                   nvfp4 ? upload<float>(arena, denominator) : nullptr, rows, cols};
        };
        const auto gate_up = packed(2 * mid, d), down = packed(d, mid);
        const std::array<int, top> assigned{3, 0, 7, 12, 5, 9, 15, 1};
        const auto* ids = upload<int>(arena, std::span(assigned));
        const auto* routes = upload<float>(arena, noise(top, 101, 1.f));
        const auto* x = upload<bf16_t>(arena, encoded(noise(d, 102, 1.f)));
        auto* expert_out = buffer<float>(arena, top * 2 * mid);
        auto* old_active = buffer<bf16_t>(arena, top * mid);
        auto* new_active = buffer<bf16_t>(arena, top * mid);
        auto* mlp_out = buffer<float>(arena, d);
        auto* old_out = buffer<float>(arena, d);
        auto* new_out = buffer<float>(arena, d);
        const auto* conv_weight = upload<bf16_t>(arena, encoded(noise(4 * d, 103, .5f)));
        const auto history = encoded(noise(gpu_ops::history_ring * d, 104, 1.f));
        auto* old_history = upload<bf16_t>(arena, history);
        auto* new_history = upload<bf16_t>(arena, history);
        const auto* attn_conv = upload<float>(arena, rounded_noise(d, 105, 1.f));
        const auto* residual = upload<float>(arena, rounded_noise(d, 106, 1.f));
        const int position = 7;
        const auto* position_d = upload<int>(arena, std::span(&position, 1));
        gpu_ops::packed_linear(x, gate_up, ids, expert_out, top, true, nullptr, true, 1);
        gpu_ops::swiglu(expert_out, routes, old_active, mid, top, cfg_gate, cfg_up, nullptr, 1);
        gpu_ops::packed_linear(old_active, down, ids, expert_out, top, false, nullptr, true, 1);
        gpu_ops::combine(expert_out, mlp_out, d, top, nullptr, 1);
        gpu_ops::conv(mlp_out, {conv_weight, nullptr, old_history, d, 4, 0}, position, attn_conv, residual, old_out,
                      nullptr, 1);
        dec::expert_gate_up(x, gate_up, ids, routes, new_active, cfg_gate, cfg_up, nullptr);
        dec::expert_down(old_active, down, ids, {residual, attn_conv, new_out, {conv_weight, new_history, position_d, 4}},
                         nullptr);
        auto relative_rms = [](const Row& actual, const Row& expected) {
            double error = 0, norm = 0;
            for (std::size_t i = 0; i < actual.size(); ++i) {
                error += double(actual[i] - expected[i]) * (actual[i] - expected[i]);
                norm += double(expected[i]) * expected[i];
            }
            return std::sqrt(error / norm);
        };
        auto floats = [](const std::vector<bf16_t>& raw) {
            Row out(raw.size());
            std::transform(raw.begin(), raw.end(), out.begin(), decode);
            return out;
        };
        const auto active_error = relative_rms(floats(download(new_active, top * mid)),
                                               floats(download(old_active, top * mid)));
        const auto reference = download(old_out, d), actual = download(new_out, d);
        const auto output_error = relative_rms(actual, reference);
        std::printf("%s experts: gate/up relative RMS %.6g, down relative RMS %.6g\n", nvfp4 ? "nvfp4" : "mxfp8",
                    active_error, output_error);
        check(active_error < .01, "decode expert gate/up differs from native GEMV");
        check(output_error < .01, "decode expert down differs from native GEMV");
    }
}

void flash_precision(bool sliding) {
    constexpr int heads = 3, dim = 128, rel = 16, extent = 1024, batch = 513;
    const int pos = sliding ? 2087 : 8203, total = pos + batch, window = sliding ? extent : 0;
    const int capacity = sliding ? window : total;
    auto arena = require(gpu::GpuArena::create(0, std::size_t{64} << 20));
    const auto k = encoded(noise(total * dim, 41, 1)), v = encoded(noise(total * dim, 42, 1));
    auto q = noise(batch * heads * dim, 43, 1), r = noise(batch * heads * rel, 44, 1);
    std::fill_n(q.begin(), dim, 4.f);
    std::fill_n(r.begin(), rel, 4.f);
    const auto gate = noise(q.size(), 45, 2);
    auto sink = noise(batch * heads, 46, 2);
    const auto bias = encoded(noise(rel * extent, 47, .5f));
    for (int t = 0; t < batch; ++t) sink[t * heads + 1] = t % 2 ? 95.f : -110.f;
    auto history = [&](const std::vector<bf16_t>& src) {
        std::vector<bf16_t> ring(capacity * dim, {0x7fc0});
        for (int t = std::max(0, pos - capacity); t < pos; ++t)
            std::copy_n(src.data() + t * dim, dim, ring.data() + (t % capacity) * dim);
        return upload<bf16_t>(arena, ring);
    };
    auto* dq = upload<float>(arena, q);
    auto* dr = upload<float>(arena, r);
    const auto* ones = upload<bf16_t>(arena, encoded(Row(heads * dim, 1)));
    const float alpha = sliding ? 0.f : .1f;
    constexpr float qclip = 22.627416998f, rclip = 8;
    gpu_ops::clip(dq, ones, heads, dim, qclip, pos, alpha, 8192, nullptr, batch);
    gpu_ops::clip(dr, ones, heads, rel, rclip, pos, alpha, 8192, nullptr, batch);
    auto apply_scale = [&](Row& x, int width, float clip) {
        for (int n = 0; n < batch * heads; ++n) {
            const double tau = 1 + alpha * std::log(std::max(1., (pos + n / heads + 1.) / 8192.));
            auto* y = x.data() + n * width;
            double squares = 0;
            for (int i = 0; i < width; ++i) squares += double(y[i]) * y[i];
            const double gain = std::min(1., clip / (std::sqrt(squares) + 1e-6));
            for (int i = 0; i < width; ++i) y[i] = rounded(rounded(y[i] * gain) * tau);
        }
    };
    apply_scale(q, dim, qclip);
    apply_scale(r, rel, rclip);
    const auto* dk = upload<bf16_t>(arena, k);
    const auto* dv = upload<bf16_t>(arena, v);
    gpu_ops::Attention a{dq, dr, upload<float>(arena, gate), upload<float>(arena, sink),
                         upload<bf16_t>(arena, bias), history(k), history(v), dk + pos * dim, dv + pos * dim,
                         heads, 1, dim, rel, extent, capacity, window, pos};
    auto* out = buffer<bf16_t>(arena, q.size());
    gpu_ops::attend(a, out, nullptr, nullptr, batch);
    const auto fast = download(out, q.size());
    std::size_t flips = 0, ref_flips = 0, compared = 0;
    for (int first : {0, 248, batch - 16}) {
        auto ref = a;
        ref.keys = dk; ref.values = dv; ref.chunk_keys = nullptr; ref.chunk_values = nullptr;
        ref.capacity = total; ref.position += first;
        ref.q += first * heads * dim; ref.gate += first * heads * dim;
        ref.r += first * heads * rel; ref.sink += first * heads;
        gpu_ops::attend(ref, out, nullptr, nullptr, 16);
        const auto legacy = download(out, 16 * heads * dim);
        for (int row : {first, first + 7, first + 15}) {
            const int end = pos + row + 1, begin = window ? std::max(0, end - window) : 0;
            for (int h = 0; h < heads; ++h) {
                const int query = row * heads + h;
                std::vector<double> p(end - begin);
                for (int t = begin; t < end; ++t) {
                    double dot = 0, b = 0;
                    for (int d = 0; d < dim; ++d) dot += double(q[query * dim + d]) * decode(k[t * dim + d]);
                    const int lag = end - 1 - t;
                    if (lag < extent)
                        for (int d = 0; d < rel; ++d) b += double(r[query * rel + d]) * decode(bias[d * extent + lag]);
                    p[t - begin] = dot / std::sqrt(double(dim)) + rounded(static_cast<float>(b));
                }
                const auto m = std::max(double(sink[query]), *std::max_element(p.begin(), p.end()));
                double z = std::exp(sink[query] - m);
                for (double& x : p) z += (x = std::exp(x - m));
                for (int d = 0; d < dim; ++d) {
                    double pv = 0;
                    for (int t = begin; t < end; ++t) pv += p[t - begin] * decode(v[t * dim + d]);
                    const int i = query * dim + d;
                    const auto gold = rounded(static_cast<float>(pv / z * sigmoid(gate[i])));
                    const float f = decode(fast[i]), l = decode(legacy[i - first * heads * dim]);
                    check(std::isfinite(f) && std::isfinite(l) &&
                          std::max(std::abs(f - gold), std::abs(l - gold)) <= bf16_ulp(gold) + 1e-7,
                          "long attention differs from FP64");
                    flips += f != gold; ref_flips += l != gold; ++compared;
                }
            }
        }
    }
    std::printf("long %s FP64 rounding differences: flash %zu, direct %zu / %zu\n",
                sliding ? "SWA" : "Full", flips, ref_flips, compared);
    check(ref_flips <= compared / 500 && flips <= ref_flips + compared / 500,
          "excess long attention rounding differences");
    check(arena.shutdown());
}

void flash_pv_cancellation(gpu::GpuArena& arena) {
    constexpr int batch = 32, dim = 128, heads = 3, rel = 16;
    Row r(batch * heads * rel), bias(rel * batch, 0), v(batch * dim);
    for (int i = 0; i < batch * heads; ++i) r[i * rel] = 1;
    std::fill_n(bias.begin(), batch, -110.f);
    bias[0] = -.058837890625f; bias[1] = 0;
    for (int i = 0; i < batch; ++i)
        std::fill_n(v.begin() + i * dim, dim, i % 2 ? 245.f / 128 : -231.f / 128);
    auto* zero = upload<float>(arena, Row(batch * heads * dim, 0));
    auto* k = upload<bf16_t>(arena, encoded(Row(batch * dim, 0)));
    auto* values = upload<bf16_t>(arena, encoded(v));
    gpu_ops::Attention a{zero, upload<float>(arena, r), zero, upload<float>(arena, Row(batch * heads, -110)),
                         upload<bf16_t>(arena, encoded(bias)), k, values, nullptr, nullptr,
                         heads, 1, dim, rel, batch, 0, 0};
    auto* out = buffer<bf16_t>(arena, batch * heads * dim);
    gpu_ops::attend(a, out, nullptr, nullptr, batch);
    const auto fast = download(out, batch * heads * dim);
    gpu_ops::attend(a, out, nullptr, nullptr, 16);
    const auto direct = download(out, 16 * heads * dim);
    const double p = std::exp(double(bias[0])), expected = .5 * (245 * p - 231) / (128 * (1 + p));
    std::printf("PV cancellation: FP64 %.9g, direct %.9g, flash %.9g\n", expected,
                decode(direct[heads * dim]), decode(fast[heads * dim]));
    for (int t = 1; t < batch; t += 2)
        for (int i = 0; i < heads * dim; ++i) {
            const double l = decode(direct[(t % 16) * heads * dim + i]);
            check(std::abs(l - expected) < 3e-8, "direct PV cancellation differs from FP64");
            check(std::abs(decode(fast[t * heads * dim + i]) - expected) < 3e-8,
                  "flash PV cancellation differs from FP64");
        }
}

void flash_bias_rounding(gpu::GpuArena& arena) {
    constexpr int batch = 64, dim = 128, heads = 3, rel = 16;
    Row r(batch * heads * rel), bias(rel * 2), v(batch * dim);
    for (int d = 0; d < rel; ++d) bias[d * 2] = 1;
    for (int i = 0; i < batch * heads; ++i) {
        auto* x = r.data() + i * rel;
        x[i % rel] = 1;
        x[(i + 5) % rel] = -.306640625f;
        x[(i + 9) % rel] = i % 3 ? -0x1p-25f : 0x1p-25f;
    }
    for (int i = 0; i < batch; ++i) std::fill_n(v.begin() + i * dim, dim, i % 2 ? 1.f : -2.f);
    auto* zero = upload<float>(arena, Row(batch * heads * dim, 0));
    auto* k = upload<bf16_t>(arena, encoded(Row(batch * dim, 0)));
    auto* values = upload<bf16_t>(arena, encoded(v));
    gpu_ops::Attention a{zero, upload<float>(arena, r), zero, upload<float>(arena, Row(batch * heads, -110)),
                         upload<bf16_t>(arena, encoded(bias)), k, values, nullptr, nullptr,
                         heads, 1, dim, rel, 2, batch, 2, 0};
    auto* out = buffer<bf16_t>(arena, batch * heads * dim);
    gpu_ops::attend(a, out, nullptr, nullptr, batch);
    const auto fast = download(out, batch * heads * dim);
    for (int i = heads; i < batch * heads; ++i) {
        float b = 0;
        for (int d = 0; d < rel; ++d) b += r[i * rel + d];
        const double p = std::exp(double(rounded(b))), x = v[(i / heads) * dim], y = v[(i / heads - 1) * dim];
        const double expected = rounded(static_cast<float>(.5 * (p * x + y) / (1 + p)));
        for (int d = 0; d < dim; ++d)
            check(std::abs(decode(fast[i * dim + d]) - expected) <= bf16_ulp(expected) + 1e-7,
                  "flash relative bias changed the scalar BF16 rounding");
    }
}

}
