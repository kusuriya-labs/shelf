#include "inkling2_oracle.h"

#include <shelf/models/inkling2/decode_ops.h>
#include <shelf/models/inkling2/exl3_decode.h>
#include <shelf/models/loaded_model.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <bit>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string_view>

namespace {

using namespace shelf;
using namespace shelf::inkling2;
using namespace inkling2_test;

void check(bool passed, const char* message) {
    if (!passed) throw std::runtime_error(message);
}

void check(Status status) {
    if (!status.ok()) throw std::runtime_error(status.message());
}

float f16_value(std::uint16_t bits) { return static_cast<float>(std::bit_cast<_Float16>(bits)); }

void hip(hipError_t error) { check(error == hipSuccess, hipGetErrorString(error)); }

template <class T>
T* buffer(gpu::GpuArena& arena, std::size_t count) {
    return static_cast<T*>(require(arena.allocate_aligned(count * sizeof(T), 16)).data());
}

template <class T>
T* upload(gpu::GpuArena& arena, std::span<const T> source) {
    auto* dst = buffer<T>(arena, source.size());
    hip(hipMemcpy(dst, source.data(), source.size_bytes(), hipMemcpyHostToDevice));
    return dst;
}

template <class T>
std::vector<T> download(const T* p, std::size_t size) {
    std::vector<T> data(size);
    hip(hipGetLastError());
    hip(hipDeviceSynchronize());
    hip(hipMemcpy(data.data(), p, size * sizeof(T), hipMemcpyDeviceToHost));
    return data;
}

std::vector<bf16_t> encoded(const Row& input) {
    std::vector<bf16_t> result;
    for (const auto v : input) result.push_back({f32_to_bf16_rne(v)});
    return result;
}

float max_error(const Row& actual, const Row& expected) {
    check(actual.size() == expected.size(), "row size mismatch");
    float error = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(std::isfinite(actual[i]) && std::isfinite(expected[i]), "nonfinite row");
        error = std::max(error, std::abs(actual[i] - expected[i]));
    }
    return error;
}

gpu_ops::Packed load_packed(const HostCheckpoint& host, gpu::GpuArena& arena, const std::string& name) {
    const auto spec = host.plan().at(name);
    const bool nv = spec.scheme == Scheme::Nvfp4;
    auto raw = [&](const std::string& suffix) {
        return upload<std::byte>(arena, require(host.bytes(name + suffix)));
    };
    return {reinterpret_cast<const std::uint8_t*>(raw("")),
            reinterpret_cast<const std::uint8_t*>(raw("_scale")),
            nv ? reinterpret_cast<const float*>(raw("_amax")) : nullptr,
            nv ? reinterpret_cast<const float*>(raw("_outer_scale_denominator")) : nullptr,
            static_cast<int>(spec.shape[1]), static_cast<int>(spec.shape[2] * (nv ? 2 : 1))};
}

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

Row noise(std::size_t n, unsigned seed, float scale) {
    Row out(n);
    std::uint64_t state = 0x9e3779b97f4a7c15ull * (seed + 1);
    for (auto& x : out) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        x = scale * (static_cast<int>(state >> 40) / 8388608.f - 1.f);
    }
    return out;
}

double bf16_ulp(double x) { return x == 0 ? 0 : std::ldexp(1., std::ilogb(x) - 7); }

void match_bf16(const Row& actual, const std::vector<double>& expected, double flip_limit, const char* message) {
    check(actual.size() == expected.size(), message);
    std::size_t flips = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double rounded_expected = rounded(static_cast<float>(expected[i]));
        check(std::isfinite(actual[i]) &&
              std::abs(actual[i] - rounded_expected) <= 2 * bf16_ulp(rounded_expected) + 2e-6, message);
        flips += actual[i] != rounded_expected;
    }
    check(flips <= flip_limit * expected.size(), message);
}

struct Int8W32Host {
    std::vector<std::int8_t> codes;
    std::vector<fp16_t> scales;
    Row dequant;
    Row dequant_bf16;
};

Int8W32Host quantize_host_int8_w32(const Row& src, int rows, int cols) {
    Int8W32Host out;
    const int blocks = cols / 32;
    out.codes.resize(static_cast<std::size_t>(rows) * cols);
    out.scales.resize(static_cast<std::size_t>(rows) * blocks);
    out.dequant.resize(static_cast<std::size_t>(rows) * cols);
    out.dequant_bf16.resize(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                amax = std::max(amax, std::abs(src[static_cast<std::size_t>(r) * cols + b * 32 + j]));
            }
            const float raw = amax > 0.f ? std::max(amax / 127.f, 0x1p-24f) : 1.f;
            const fp16_t s = f32_to_fp16(raw);
            const float sf = fp16_to_f32(s);
            out.scales[static_cast<std::size_t>(r) * blocks + b] = s;
            for (int j = 0; j < 32; ++j) {
                const std::size_t idx = static_cast<std::size_t>(r) * cols + b * 32 + j;
                const float qf = std::clamp(std::nearbyint(src[idx] / sf), -127.f, 127.f);
                const auto q = static_cast<std::int8_t>(qf);
                out.codes[idx] = q;
                out.dequant[idx] = static_cast<float>(q) * sf;
                out.dequant_bf16[idx] = rounded(out.dequant[idx]);
            }
        }
    }
    return out;
}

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
    const auto loaded = require(models::LoadedModel::load(dir, arena, nullptr));
    check(loaded.family() == models::ModelFamily::Inkling2, "wrong LoadedModel family");
    check(loaded.hybrid_config().num_hidden_layers == 48, "logical layer count mismatch");
    auto e = require(loaded.create_inkling2_executor(arena, 7, nullptr));
    check(!loaded.create_inkling2_executor(arena, host.config().max_length + 1, nullptr).ok(), "context bound");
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
    auto fresh = require(loaded.create_inkling2_executor(arena, tokens.size(), nullptr));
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
    auto batched = require(loaded.create_inkling2_executor(arena, longer.size(), nullptr));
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
void decode_regressions(const models::LoadedModel& loaded, gpu::GpuArena& arena, const std::array<std::uint32_t, 3>& input) {
    // 別入力の decode 後に reset しても、先頭 token の logits は新規 executor と byte 単位で一致すること。
    // 第 0 層の RMS が Q/K/V すべての入力を再計算しないと、前 token の K/V 入力が残って一致しない。
    auto used = require(loaded.create_inkling2_executor(arena, 4, nullptr));
    auto pristine = require(loaded.create_inkling2_executor(arena, 4, nullptr));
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
    auto graphed = require(loaded.create_inkling2_executor(arena, steps, nullptr));
    setenv("SHELF_INKLING2_GRAPH", "0", 1);
    auto eager = loaded.create_inkling2_executor(arena, steps, nullptr);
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
    const auto loaded = require(models::LoadedModel::load(dir, arena, nullptr));
    const auto input = exl_fixture ? std::array<std::uint32_t, 3>{1, 8, 5}
                                   : std::array<std::uint32_t, 3>{200002, 200004, 34182};
    auto exec = require(loaded.create_inkling2_executor(arena, input.size(), nullptr));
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
            auto eager = loaded.create_inkling2_executor(arena, 8, nullptr);
            unsetenv("SHELF_INKLING2_GRAPH");
            auto graphed = require(loaded.create_inkling2_executor(arena, 8, nullptr));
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
    auto eager = loaded.create_inkling2_executor(arena, input.size(), nullptr);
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

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        const bool real = argc == 3 && std::string_view(argv[1]) == "real";
        const bool exl = argc == 3 && std::string_view(argv[1]) == "exl3";
        check(argc == 2 || real || exl, "missing checkpoint path");
        const char* dir = real ? std::getenv(argv[2]) : exl ? argv[2] : argv[1];
        if (real && (!dir || !*dir)) {
            std::puts("Set SHELF_INKLING2_MODEL_DIR to run the real-checkpoint test");
            return 77;
        }
        int count = 0;
        hip(hipGetDeviceCount(&count));
        check(count == 1, "run with exactly one broker-assigned GPU");
        hipDeviceProp_t props{};
        hip(hipGetDeviceProperties(&props, 0));
        check(std::string_view(props.gcnArchName).starts_with("gfx1201"), "requires gfx1201");
        std::printf("device: %s (%s)\n", props.name, props.gcnArchName);
        const std::size_t mib = 1024 * 1024;
        auto arena = require(shelf::gpu::GpuArena::create(0, (real ? 19456 : exl ? 128 : 64) * mib));
        if (real || exl) real_end_to_end(dir, arena, exl || std::string_view(argv[2]) == "SHELF_INKLING2_EXL3_DIR", exl);
        else {
            const auto host = require(HostCheckpoint::open(dir));
            kernels(host, arena);
            batched_kernels(host);
            end_to_end(dir, host, arena);
        }
        check(arena.shutdown());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
