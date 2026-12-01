#include "inkling2_oracle.h"

#include <shelf/models/loaded_model.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <cstdio>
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
        auto* rows = buffer<std::uint32_t>(arena, top + 1);
        auto* tokens = buffer<std::int32_t>(arena, 16 * top);
        auto* group = buffer<bf16_t>(arena, 16 * top * n);
        auto* output = buffer<float>(arena, top * n);
        Row input(top * k);
        input[0] = 1; input[128] = 2; input[k] = -2; input[k + 128] = 1;
        const auto* x = upload<bf16_t>(arena, encoded(input));
        for (bool broadcast : {true, false}) {
            hip(gpu_ops::exl_experts(x, planes, ids, rows, tokens, group, output, top, broadcast, nullptr));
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
        gpu_ops::blend(dest_d, msg_d,
                       {upload<bf16_t>(arena, encoded(w[0])), upload<bf16_t>(arena, encoded(w[1])),
                        upload<bf16_t>(arena, encoded(w[2])), norm_d},
                       pair, rank, narrow, d, eps, nullptr);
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
            const auto spec = host.plan().at(name);
            const bool nv = spec.scheme == Scheme::Nvfp4;
            auto raw = [&](const std::string& suffix) {
                return upload<std::byte>(arena, require(host.bytes(name + suffix)));
            };
            const gpu_ops::Packed packed{reinterpret_cast<const std::uint8_t*>(raw("")),
                reinterpret_cast<const std::uint8_t*>(raw("_scale")),
                nv ? reinterpret_cast<const float*>(raw("_amax")) : nullptr,
                nv ? reinterpret_cast<const float*>(raw("_outer_scale_denominator")) : nullptr,
                static_cast<int>(spec.shape[1]), static_cast<int>(spec.shape[2] * (nv ? 2 : 1))};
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
    check(!std::memcmp(first.data(), before.data(), first.size() * sizeof(float)),
          "real checkpoint prefill/decode logits are not byte-identical");
    if (host.config().exl3) {
        check(std::ranges::all_of(first, [](float x) { return std::isfinite(x); }), "nonfinite EXL3 logits");
        check(*std::ranges::min_element(first) < *std::ranges::max_element(first), "constant EXL3 logits");
        check(!std::equal(first.begin(), first.begin() + vocab, first.begin() + vocab), "stale EXL3 logits");
        return;
    }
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
            end_to_end(dir, host, arena);
        }
        check(arena.shutdown());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
