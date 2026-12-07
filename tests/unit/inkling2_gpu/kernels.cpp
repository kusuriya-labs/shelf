#include "fixture.h"

namespace inkling2_gpu_test {

void kernels(const HostCheckpoint& host, gpu::GpuArena& arena) {
    constexpr int d = 256;
    const auto eps = host.config().norm_eps;
    {
        constexpr unsigned k = 256, n = 128, count = 3, top = 2;
        std::vector<std::uint16_t> words(count * n * k / 4);
        unsigned seed = 48;
        for (auto& word : words) word = (seed = seed * 1664525u + 1013904223u) >> 16;
        const std::vector<std::uint16_t> su(count * k, 0x3c00), sv(count * n, 0x3c00);
        gpu_ops::ExpertPlanes planes{upload<std::uint16_t>(arena, words), upload<std::uint16_t>(arena, su),
                                     upload<std::uint16_t>(arena, sv), n, k};
        const std::array selected{2, 0};
        auto* ids = upload<int>(arena, selected);
        constexpr int experts = count, tiles = experts + 1;
        auto* routes = buffer<int>(arena, experts);
        auto* counts = buffer<int>(arena, experts);
        auto* tile_list = buffer<int>(arena, tiles + 1);
        auto* expert = buffer<std::uint32_t>(arena, tiles);
        auto* rows = buffer<std::uint32_t>(arena, tiles);
        auto* total = buffer<std::uint32_t>(arena, 1);
        auto* begin = buffer<std::uint32_t>(arena, experts);
        auto* tokens = buffer<std::int32_t>(arena, 16 * tiles);
        auto* route_ids = buffer<std::int32_t>(arena, 16 * tiles);
        auto* route_row = buffer<std::int32_t>(arena, top);
        auto* group = buffer<bf16_t>(arena, 16 * tiles * n);
        gpu_ops::group_experts(ids, routes, counts, tile_list, experts, 1, top, 16, nullptr);
        gpu_ops::exl_plan(tile_list, routes, counts, expert, rows, total, begin, tokens, route_ids, route_row, 1, top,
                          experts, nullptr);
        gpu_ops::ExpertPlan plan{expert, rows, total, begin, tokens, route_ids, route_row, nullptr, nullptr, tiles, 0};
        auto* output = buffer<float>(arena, top * n);
        Row input(top * k);
        input[0] = 1; input[128] = 2; input[k] = -2; input[k + 128] = 1;
        const auto* x = upload<bf16_t>(arena, encoded(input));
        plan.pre_codes = buffer<std::int8_t>(arena, 16 * tiles * k);
        plan.pre_scales = buffer<float>(arena, 16 * tiles * k / 128);
        for (int variant = 0; variant < 6; ++variant) {
            const bool broadcast = variant % 2 == 0;
            plan.mode = variant / 2;
            hip(gpu_ops::exl_experts(x, planes, plan, group, output, 1, top, broadcast, nullptr));
            auto actual = download(output, top * n);
            for (unsigned s = 0; s < top; ++s) {
                std::vector<std::int8_t> q(n * k);
                check(quantization::exl3::exl3_decode_int8(words.data() + selected[s] * n * k / 4,
                      k / 16, n / 16, 4, q.data(), 1), "reference EXL3 decode");
                Row ref(n);
                for (unsigned i = 0; i < n; ++i) {
                    double sum = 0;
                    for (unsigned j = 0; j < k; ++j)
                        sum += q[i*k+j] * input[(broadcast ? 0 : s*k) + (j/128)*128];
                    ref[i] = sum * quantization::exl3::kExl3Int8GridStep / 128;
                }
                for (unsigned h = 1; h < n; h *= 2)
                    for (unsigned i = 0; i < n; ++i)
                        if (!(i & h)) {
                            float a = ref[i], b = ref[i+h];
                            ref[i] = a + b; ref[i+h] = a - b;
                        }
                for (unsigned i = 0; i < n; ++i)
                    check(std::abs(rounded(ref[i]) - actual[s*n+i]) <= .0078125f,
                          "Inkling EXL3 routed projection mismatch");
            }
        }
    }
    {
        constexpr unsigned k = 512, n = 256, count = 3, top = 2;
        std::vector<std::uint16_t> words(count * n * k / 4);
        unsigned seed = 66;
        for (auto& word : words) word = (seed = seed * 1664525u + 1013904223u) >> 16;
        std::vector<std::uint16_t> su(count * k), sv(count * n);
        for (std::size_t i = 0; i < su.size(); ++i) su[i] = (i % 3) ? 0x3c00 : 0x3800;
        for (std::size_t i = 0; i < sv.size(); ++i) sv[i] = (i % 5) ? 0x3c00 : 0x3400;
        const std::array selected{2, 0};
        auto* ids = upload<int>(arena, selected);
        auto* trellis = upload<std::uint16_t>(arena, words);
        auto* suh = upload<std::uint16_t>(arena, su);
        auto* svh = upload<std::uint16_t>(arena, sv);
        std::vector<std::uint16_t> dense(n * k / 4);
        check(quantization::exl3::exl3_tiles_to_nmajor(words.data() + 2 * n * k / 4, k / 16, n / 16, 4, dense.data(), 4),
              "n-major reorder");
        auto* dense_d = upload<std::uint16_t>(arena, dense);
        Row input(top * k);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = (static_cast<int>((i * 37) % 23) - 11) / 8.f;
        const auto* x = upload<bf16_t>(arena, encoded(input));
        auto* partial = buffer<float>(arena, 4 * top * n);
        auto* out = buffer<float>(arena, top * n);
        auto reference = [&](unsigned plane, unsigned row) {
            std::vector<std::int8_t> q(n * k);
            check(quantization::exl3::exl3_decode_int8(words.data() + plane * n * k / 4, k / 16, n / 16, 4, q.data(), 1),
                  "reference EXL3 decode");
            Row rotated(k), ref(n);
            for (unsigned g = 0; g < k / 128; ++g) {
                Row v(128);
                for (unsigned j = 0; j < 128; ++j)
                    v[j] = input[row * k + g * 128 + j] * f16_value(su[plane * k + g * 128 + j]);
                for (unsigned h = 1; h < 128; h *= 2)
                    for (unsigned i = 0; i < 128; ++i)
                        if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
                float peak = 0;
                for (auto& e : v) { e *= 0.08838834764831845f; peak = std::max(peak, std::abs(e)); }
                const float scale = peak / 127.f;
                for (unsigned j = 0; j < 128; ++j)
                    rotated[g * 128 + j] = scale > 0 ? std::clamp(std::nearbyint(v[j] / scale), -128.f, 127.f) * scale : 0.f;
            }
            for (unsigned i = 0; i < n; ++i) {
                double sum = 0;
                for (unsigned j = 0; j < k; ++j) sum += q[i * k + j] * rotated[j];
                ref[i] = sum * quantization::exl3::kExl3Int8GridStep;
            }
            for (unsigned b = 0; b < n / 128; ++b) {
                for (unsigned h = 1; h < 128; h *= 2)
                    for (unsigned i = 0; i < 128; ++i)
                        if (!(i & h)) { const float a = ref[b * 128 + i], c = ref[b * 128 + i + h]; ref[b * 128 + i] = a + c; ref[b * 128 + i + h] = a - c; }
                for (unsigned i = 0; i < 128; ++i)
                    ref[b * 128 + i] = rounded((ref[b * 128 + i] * 0.08838834764831845f) * f16_value(sv[plane * n + b * 128 + i]));
            }
            return ref;
        };
        for (const unsigned splits : {1u, 2u, 4u}) {
            exl3_decode::Tasks experts, projection;
            for (unsigned slot = 0; slot < top; ++slot)
                experts.add({x + slot * k, suh, svh, reinterpret_cast<const std::uint32_t*>(trellis), ids + slot,
                             n * k / 8, k, n, partial + slot * splits * n, out + slot * n, n, k, static_cast<int>(splits), 0.f});
            hip(exl3_decode::gemm(experts, true, nullptr));
            hip(exl3_decode::project(experts, nullptr));
            auto actual = download(out, top * n);
            for (unsigned slot = 0; slot < top; ++slot) {
                const auto ref = reference(selected[slot], slot);
                for (unsigned i = 0; i < n; ++i)
                    check(std::abs(ref[i] - actual[slot * n + i]) <= .0156f * std::max(1.f, std::abs(ref[i])),
                          "Inkling EXL3 decode expert projection mismatch");
            }
            projection.add({x, suh + 2 * k, svh + 2 * n, reinterpret_cast<const std::uint32_t*>(dense_d), nullptr, 0, 0, 0,
                            partial, out, n, k, static_cast<int>(splits), 0.f});
            hip(exl3_decode::gemm(projection, false, nullptr));
            hip(exl3_decode::project(projection, nullptr));
            actual = download(out, n);
            const auto ref = reference(2, 0);
            for (unsigned i = 0; i < n; ++i)
                check(std::abs(ref[i] - actual[i]) <= .0156f * std::max(1.f, std::abs(ref[i])),
                      "Inkling EXL3 decode dense projection mismatch");
        }
    }
    auto make = [](std::size_t n, int seed, float scale) {
        Row out(n);
        for (std::size_t i = 0; i < n; ++i)
            out[i] = scale * (int(((i + 13) * (i + 7 * seed)) % (41 + 2 * seed)) - 20);
        return out;
    };
    Stack source{make(d, 1, .0625f), make(d, 2, .03125f), make(d, 3, .125f), Row(d)};
    auto addend = make(d, 8, .015625f);
    auto query = make(d, 5, .1875f);
    Row stack;
    for (const auto& r : source) stack.insert(stack.end(), r.begin(), r.end());
    auto* stack_d = upload<float>(arena, stack);
    auto* add_d = upload<float>(arena, addend);
    auto* query_d = upload<float>(arena, query);
    auto* out = buffer<float>(arena, d);
    auto* narrow = buffer<bf16_t>(arena, d);
    auto download_bf16 = [&](std::size_t n) {
        const auto raw = download(narrow, n);
        Row float_values(n);
        std::transform(raw.begin(), raw.end(), float_values.begin(), decode);
        return float_values;
    };
    Row norm = make(d, 2, .03125f);
    for (float& x : norm) x += 1.f;
    const auto* norm_d = upload<bf16_t>(arena, encoded(norm));
    float mix_error = 0, mix_norm_error = 0, blend_error = 0;
    for (bool normalize_values : {false, true}) {
        for (bool with_addend : {false, true}) {
            auto used = source;
            if (with_addend) used.back() = addend;
            const auto expected = require(reference::attn_res(used, query, normalize_values));
            gpu_ops::mix(stack_d, used.size(), with_addend ? add_d : nullptr, query_d, out, nullptr, nullptr,
                         d, normalize_values, eps, nullptr);
            mix_error = std::max(mix_error, max_error(download(out, d), expected));
            gpu_ops::mix(stack_d, used.size(), with_addend ? add_d : nullptr, query_d, out, norm_d, narrow,
                         d, normalize_values, eps, nullptr);
            mix_norm_error = std::max(mix_norm_error, max_error(download_bf16(d), normalize(expected, norm, eps)));
        }
    }
    check(mix_error < 4e-6, "AttnRes FP32 mismatch");
    check(mix_norm_error <= .0078125, "AttnRes BF16 mismatch");

    Streams dest, messages;
    std::array<Controller, 4> ctrl{};
    std::array<std::array<Row, 3>, 4> controls;
    auto* pair = buffer<bf16_t>(arena, 2 * d);
    auto* rank = buffer<float>(arena, Config::gate_rank);
    for (int s = 0; s < 4; ++s) {
        dest[s] = make(d, s + 1, .018f);
        messages[s] = make(d, s + 6, .025f);
        auto& w = controls[s];
        w = {make(d * 2 * Config::gate_rank, s + 2, .001953125f),
             make(d * Config::gate_rank, s + 4, .00390625f),
             make(d * Config::gate_rank, s + 9, .0078125f)};
        ctrl[s] = {w[0], w[1], w[2], norm};
    }
    const auto expected = require(reference::blend(dest, messages, ctrl, eps));
    for (int s = 0; s < 4; ++s) {
        const auto& w = controls[s];
        auto* dest_d = upload<float>(arena, dest[s]);
        auto* msg_d = upload<float>(arena, messages[s]);
        hip(gpu_ops::blend(dest_d, msg_d,
                           {upload<bf16_t>(arena, encoded(w[0])), upload<bf16_t>(arena, encoded(w[1])),
                             upload<bf16_t>(arena, encoded(w[2])), norm_d},
                           pair, rank, narrow, d, eps, nullptr));
        blend_error = std::max(blend_error, max_error(download_bf16(d), expected[s]));
    }
    check(blend_error <= .0078125, "four-stream controller mismatch");

    const Row router_logits{-102.f, -103.f, -104.f, -105.f, -106.f, -107.f, -108.f, -109.f, -110.f};
    const Row bias{0.f, 0.f, -1.f, 2.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto* ids = buffer<int>(arena, 8);
    auto* routes = buffer<float>(arena, 8);
    gpu_ops::route(upload<float>(arena, router_logits), upload<float>(arena, bias), ids, routes, 9, 8, 8.f, nullptr);
    const std::vector<int> expected_ids{3, 0, 1, 4, 5, 6, 7, 8};
    check(download(ids, 8) == expected_ids, "sigmoid+bias top-8 or tie mismatch");
    Row expected_routes;
    double denominator = 0;
    for (int id : expected_ids) denominator += sigmoid(router_logits[id]);
    for (int id : expected_ids) expected_routes.push_back(8 * sigmoid(router_logits[id]) / denominator);
    const auto route_error = max_error(download(routes, 8), expected_routes);
    check(route_error < 1e-6, "top-8 renormalization mismatch");

    const Row gate_up{16.f, 38.f, -6.f, -43.f, 1.25f, -29.f, 9.f, 55.f};
    const Row gains{.375f, 1.75f};
    const auto& cfg = host.config();
    Row active;
    for (std::size_t i = 0; i < 4; ++i) {
        const float gate = gate_up[2 * i], up = gate_up[2 * i + 1];
        active.push_back(rounded(cap(gate, cfg.gate_softcap) * sigmoid(gate) *
                                 cap(up, cfg.up_softcap) * gains[i / 2]));
    }
    gpu_ops::swiglu(upload<float>(arena, gate_up), upload<float>(arena, gains), narrow, 2, 2,
                    cfg.gate_softcap, cfg.up_softcap, nullptr);
    check(download_bf16(active.size()) == active, "SwiGLU softcaps or routing gain mismatch");

    int unpack_elements = 0;
    for (int layer : {19, 20}) {
        for (const std::string part : {"w13_weight", "w2_weight"}) {
            const std::string name = "model.llm.layers." + std::to_string(layer) + ".mlp.experts." + part;
            const auto packed = load_packed(host, arena, name);
            auto* dst = buffer<bf16_t>(arena, packed.cols);
            for (int expert : {0, 3, 8}) {
                for (int row : {0, 13, packed.rows - 1}) {
                    gpu_ops::unpack_row(packed, expert, row, dst, nullptr);
                    const auto actual = download(dst, packed.cols);
                    const auto expected = require(host.expert_row(name, expert, row));
                    for (int i = 0; i < packed.cols; ++i)
                        check(actual[i].data == expected[i].data, "packed expert BF16 bit mismatch");
                    unpack_elements += packed.cols;
                }
            }
            const auto x = make(packed.cols, 13, .00390625f);
            const auto* x_d = upload<bf16_t>(arena, encoded(x));
            const int expert = 3;
            const auto* expert_d = upload<int>(arena, std::span(&expert, 1));
            auto* products = buffer<float>(arena, packed.rows);
            gpu_ops::packed_linear(x_d, packed, expert_d, products, 1, true, nullptr, false);
            const auto baseline = download(products, packed.rows);
            gpu_ops::packed_linear(x_d, packed, expert_d, products, 1, true, nullptr, true);
            const auto candidate = download(products, packed.rows);
            check(!std::memcmp(candidate.data(), baseline.data(), packed.rows * sizeof(float)),
                  "native expert GEMV differs from reference");
        }
    }
    std::printf("kerns: AttnRes FP32 max_abs %.9g BF16 %.9g; controller %.9g; routing %.9g; unpack %d bit exact\n",
                mix_error, mix_norm_error, blend_error, route_error, unpack_elements);
}

}
