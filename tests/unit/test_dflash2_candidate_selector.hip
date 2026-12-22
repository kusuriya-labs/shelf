#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/runtime/dflash2/dflash2_tree_budget.h>
#include <shelf/runtime/execution/dispatch_view.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

using shelf::bf16_t;

static void test_tree_probabilities(hipStream_t stream) {
    constexpr uint32_t rows = 2, vocab = 513, top_k = 4;
    std::vector<float> logits(rows * vocab, -10.0f);
    const std::vector<int32_t> ids = {0, 1, 2, 3, 512, 256, 128, 64};
    std::vector<float> top_logits(rows * top_k);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t j = 0; j < top_k; ++j) {
            const float value = 50.0f - static_cast<float>(r * 80 + j);
            logits[r * vocab + ids[r * top_k + j]] = value;
            top_logits[r * top_k + j] = value;
        }
    }
    float *d_logits = nullptr, *d_top_logits = nullptr;
    int32_t* d_ids = nullptr;
    shelf::kernel::DFlash2TreeProbabilities* d_output = nullptr;
    check(hipMalloc(&d_logits, logits.size() * sizeof(float)) == hipSuccess, "tree logits allocation");
    check(hipMalloc(&d_top_logits, top_logits.size() * sizeof(float)) == hipSuccess, "tree top logits allocation");
    check(hipMalloc(&d_ids, ids.size() * sizeof(int32_t)) == hipSuccess, "tree ids allocation");
    check(hipMalloc(&d_output, rows * sizeof(*d_output)) == hipSuccess, "tree output allocation");
    if (d_logits && d_top_logits && d_ids && d_output) {
        check(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "tree logits upload");
        check(hipMemcpy(d_top_logits, top_logits.data(), top_logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "tree top logits upload");
        check(hipMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess, "tree ids upload");
        check(shelf::kernel::launch_dflash2_tree_probabilities(d_logits, d_ids, d_top_logits,
              d_output, rows, vocab, top_k, stream) == hipSuccess, "tree probability launch");
        std::vector<shelf::kernel::DFlash2TreeProbabilities> output(rows);
        check(hipStreamSynchronize(stream) == hipSuccess, "tree probability sync");
        check(hipMemcpy(output.data(), d_output, rows * sizeof(*d_output), hipMemcpyDeviceToHost) == hipSuccess, "tree probability download");
        std::vector<std::vector<shelf::runtime::DFlash2TreeCandidate>> gpu_choices(rows), cpu_choices(rows);
        for (uint32_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            for (uint32_t i = 0; i < vocab; ++i) sum += std::exp(static_cast<double>(logits[r * vocab + i]));
            double mass = 0.0;
            for (uint32_t j = 0; j < top_k; ++j) {
                const double p = std::exp(static_cast<double>(top_logits[r * top_k + j])) / sum;
                mass += p;
                gpu_choices[r].push_back({output[r].ids[j], output[r].probabilities[j]});
                cpu_choices[r].push_back({ids[r * top_k + j], p});
                check(output[r].ids[j] == ids[r * top_k + j], "tree probability id");
                check(std::abs(output[r].probabilities[j] - p) < 1e-5, "tree full vocabulary normalization");
            }
            check(std::abs(output[r].residual - (1.0 - mass)) < 1e-5, "tree residual probability");
        }
        shelf::runtime::DFlash2Tree gpu_tree, cpu_tree;
        using shelf::runtime::make_budgeted_dflash2_tree;
        check(make_budgeted_dflash2_tree(7, 3, rows, 12,
              [&](uint32_t depth, int32_t) { return gpu_choices[depth]; }, gpu_tree),
              "GPU probability tree selection");
        check(make_budgeted_dflash2_tree(7, 3, rows, 12,
              [&](uint32_t depth, int32_t) { return cpu_choices[depth]; }, cpu_tree),
              "CPU probability tree selection");
        check(gpu_tree.tokens == cpu_tree.tokens && gpu_tree.parent == cpu_tree.parent &&
              gpu_tree.depth == cpu_tree.depth, "GPU and CPU select the same tree");
    }
    if (d_output) check(hipFree(d_output) == hipSuccess, "tree output free");
    if (d_ids) check(hipFree(d_ids) == hipSuccess, "tree ids free");
    if (d_top_logits) check(hipFree(d_top_logits) == hipSuccess, "tree top logits free");
    if (d_logits) check(hipFree(d_logits) == hipSuccess, "tree logits free");
}

static float f32_from_bf16(bf16_t x) {
    const uint32_t u = static_cast<uint32_t>(x.data) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static bf16_t bf16_from_f32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16u) & 1u);
    bf16_t out;
    out.data = static_cast<uint16_t>(u >> 16);
    return out;
}

static bool alloc_bf16(
    shelf::gpu::GpuArena& arena, const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) {
    std::size_t count = 1;
    for (std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(bf16_t), 128);
    if (!view.ok()) return false;
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto t = shelf::gpu::Tensor::create<bf16_t>(backing, shape, strides);
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

static bool alloc_f32(
    shelf::gpu::GpuArena& arena, const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) {
    std::size_t count = 1;
    for (std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(float), 128);
    if (!view.ok()) return false;
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto t = shelf::gpu::Tensor::create<float>(backing, shape, strides);
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

static bool alloc_i32(
    shelf::gpu::GpuArena& arena, const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) {
    std::size_t count = 1;
    for (std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(int32_t), 128);
    if (!view.ok()) return false;
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto t = shelf::gpu::Tensor::create<int32_t>(backing, shape, strides);
    if (!t.ok()) return false;
    out = t.release();
    return true;
}

struct SelectorFixture {
    uint32_t draft_rows = 0;
    uint32_t rank = 0;
    uint32_t top_k = 0;
    uint32_t vocab = 0;
    int32_t anchor = 0;
    bool dependency_sensitive = false;
    std::vector<int32_t> row_predecessors;
    std::vector<int32_t> ids;
    std::vector<float> logits;
    std::vector<bf16_t> hidden;
    std::vector<bf16_t> predecessor;
    std::vector<bf16_t> successor;
};

static std::vector<int32_t> reference_selector(
    const SelectorFixture& fx, bool use_predecessor_updates) {
    std::vector<int32_t> out(fx.draft_rows, 0);
    int32_t pred = fx.anchor;
    for (uint32_t r = 0; r < fx.draft_rows; ++r) {
        if (!fx.row_predecessors.empty()) pred = fx.row_predecessors[r];
        int32_t best_token = 0;
        float best_score = -std::numeric_limits<float>::infinity();
        bool have = false;
        for (uint32_t j = 0; j < fx.top_k; ++j) {
            const int32_t token = fx.ids[static_cast<std::size_t>(r) * fx.top_k + j];
            double acc = 0.0;
            for (uint32_t d = 0; d < fx.rank; ++d) {
                acc += static_cast<double>(
                           f32_from_bf16(fx.predecessor[static_cast<std::size_t>(pred) *
                                                             fx.rank + d])) *
                       static_cast<double>(
                           f32_from_bf16(fx.hidden[static_cast<std::size_t>(r) * fx.rank + d])) *
                       static_cast<double>(
                           f32_from_bf16(fx.successor[static_cast<std::size_t>(token) *
                                                          fx.rank + d]));
            }
            const float score =
                fx.logits[static_cast<std::size_t>(r) * fx.top_k + j] +
                static_cast<float>(acc);
            const bool better = !have || score > best_score ||
                                (score == best_score && token < best_token);
            if (better) {
                best_score = score;
                best_token = token;
                have = true;
            }
        }
        out[r] = best_token;
        if (use_predecessor_updates) pred = best_token;
    }
    return out;
}

static void run_case(
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    const std::string& name,
    const SelectorFixture& fx) {
    shelf::gpu::Tensor hidden;
    shelf::gpu::Tensor ids;
    shelf::gpu::Tensor logits;
    shelf::gpu::Tensor predecessor;
    shelf::gpu::Tensor successor;
    shelf::gpu::Tensor out;
    shelf::gpu::Tensor scores;
    shelf::gpu::Tensor row_predecessors;
    const bool alloc_ok =
        alloc_bf16(arena, {fx.draft_rows, fx.rank}, hidden) &&
        alloc_i32(arena, {fx.draft_rows, fx.top_k}, ids) &&
        alloc_f32(arena, {fx.draft_rows, fx.top_k}, logits) &&
        alloc_bf16(arena, {fx.vocab, fx.rank}, predecessor) &&
        alloc_bf16(arena, {fx.vocab, fx.rank}, successor) &&
        alloc_i32(arena, {fx.draft_rows}, out) &&
        alloc_f32(arena, {fx.draft_rows, fx.top_k}, scores) &&
        (fx.row_predecessors.empty() ||
         alloc_i32(arena, {fx.draft_rows}, row_predecessors));
    check(alloc_ok, name + " alloc");
    if (!alloc_ok) return;
    const auto upload = [&](shelf::gpu::Tensor& dst, const auto& src) {
        return hipMemcpy(dst.template data<typename std::decay_t<decltype(src)>::value_type>(),
                         src.data(), src.size() * sizeof(typename std::decay_t<decltype(src)>::value_type),
                         hipMemcpyHostToDevice) == hipSuccess;
    };
    check(upload(hidden, fx.hidden) && upload(ids, fx.ids) && upload(logits, fx.logits) &&
              upload(predecessor, fx.predecessor) && upload(successor, fx.successor),
          name + " upload");
    if (!fx.row_predecessors.empty())
        check(upload(row_predecessors, fx.row_predecessors), name + " predecessor upload");

    shelf::kernel::DFlash2CandidateSelectorArgs args;
    args.hidden_proj = hidden.data<bf16_t>();
    args.topk_ids = ids.data<int32_t>();
    args.topk_logits = logits.data<float>();
    args.predecessor_codebook = predecessor.data<bf16_t>();
    args.successor_codebook = successor.data<bf16_t>();
    args.anchor_token = fx.anchor;
    args.row_predecessors = fx.row_predecessors.empty() ? nullptr : row_predecessors.data<int32_t>();
    args.output_tokens = out.data<int32_t>();
    args.output_scores = scores.data<float>();
    args.draft_rows = fx.draft_rows;
    args.rank = fx.rank;
    args.top_k = fx.top_k;
    args.vocab_size = fx.vocab;

    const hipError_t err = shelf::kernel::launch_dflash2_candidate_selector(args, stream);
    check(err == hipSuccess, name + " launch");
    if (err != hipSuccess) return;
    check(hipStreamSynchronize(stream) == hipSuccess, name + " sync");

    std::vector<int32_t> got(fx.draft_rows, 0);
    check(hipMemcpy(got.data(), out.data<int32_t>(), got.size() * sizeof(int32_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          name + " read");

    const std::vector<int32_t> ref = reference_selector(fx, true);
    check(got == ref, name + " token mismatch");
    std::vector<float> got_scores(static_cast<std::size_t>(fx.draft_rows) * fx.top_k);
    check(hipMemcpy(got_scores.data(), scores.data<float>(), got_scores.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          name + " scores read");
    int32_t pred = fx.anchor;
    bool scores_match = true;
    for (uint32_t r = 0; r < fx.draft_rows; ++r) {
        if (!fx.row_predecessors.empty()) pred = fx.row_predecessors[r];
        for (uint32_t j = 0; j < fx.top_k; ++j) {
            const std::size_t idx = static_cast<std::size_t>(r) * fx.top_k + j;
            const int32_t token = fx.ids[idx];
            double correction = 0.0;
            for (uint32_t d = 0; d < fx.rank; ++d) {
                correction += static_cast<double>(f32_from_bf16(fx.predecessor[
                                  static_cast<std::size_t>(pred) * fx.rank + d])) *
                              f32_from_bf16(fx.hidden[static_cast<std::size_t>(r) * fx.rank + d]) *
                              f32_from_bf16(fx.successor[
                                  static_cast<std::size_t>(token) * fx.rank + d]);
            }
            const float expected = fx.logits[idx] + static_cast<float>(correction);
            if (std::fabs(got_scores[idx] - expected) > 1e-4f * (1.0f + std::fabs(expected)))
                scores_match = false;
        }
        pred = ref[r];
    }
    check(scores_match, name + " predecessor-conditioned scores");
    std::printf("  %-28s got:", name.c_str());
    for (int32_t t : got) std::printf(" %d", t);
    std::printf("  ref:");
    for (int32_t t : ref) std::printf(" %d", t);
    std::printf("\n");

    if (fx.dependency_sensitive) {
        const std::vector<int32_t> independent = reference_selector(fx, false);
        check(independent != ref,
              name + " fixture does not exercise predecessor dependency");
    }
}

int main() {
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    auto arena_result = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("SKIP: arena (%s)\n", arena_result.status().message().c_str());
        return 77;
    }
    shelf::gpu::GpuArena arena = arena_result.release();
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        return 1;
    }

    test_tree_probabilities(stream);

    {
        SelectorFixture fx;
        fx.draft_rows = 3u;
        fx.rank = 8u;
        fx.top_k = 4u;
        fx.vocab = 64u;
        fx.anchor = 7;
        fx.ids.resize(static_cast<std::size_t>(fx.draft_rows) * fx.top_k);
        fx.logits.resize(static_cast<std::size_t>(fx.draft_rows) * fx.top_k);
        fx.hidden.resize(static_cast<std::size_t>(fx.draft_rows) * fx.rank);
        fx.predecessor.resize(static_cast<std::size_t>(fx.vocab) * fx.rank);
        fx.successor.resize(static_cast<std::size_t>(fx.vocab) * fx.rank);
        uint32_t state = 12345u;
        const auto next = [&state]() {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        };
        for (auto& v : fx.ids) v = static_cast<int32_t>(next() % fx.vocab);
        for (auto& v : fx.logits) v = static_cast<float>(next() % 1000u) * 0.01f;
        for (auto& v : fx.hidden) v = bf16_from_f32(static_cast<float>(next() % 400u) * 0.01f - 2.0f);
        for (auto& v : fx.predecessor) v = bf16_from_f32(static_cast<float>(next() % 400u) * 0.01f - 2.0f);
        for (auto& v : fx.successor) v = bf16_from_f32(static_cast<float>(next() % 400u) * 0.01f - 2.0f);
        run_case(arena, stream, "tiny_rank8_topk4", fx);
    }

    {
        SelectorFixture fx;
        fx.draft_rows = 2u;
        fx.rank = 8u;
        fx.top_k = 4u;
        fx.vocab = 32u;
        fx.anchor = 1;
        fx.dependency_sensitive = true;
        fx.ids = {3, 5, 9, 11, 2, 4, 6, 7};
        fx.logits = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        fx.hidden.assign(static_cast<std::size_t>(fx.draft_rows) * fx.rank, bf16_from_f32(1.0f));
        fx.predecessor.assign(static_cast<std::size_t>(fx.vocab) * fx.rank, bf16_from_f32(0.0f));
        fx.successor.assign(static_cast<std::size_t>(fx.vocab) * fx.rank, bf16_from_f32(0.0f));
        const auto set_pred = [&](int32_t token, std::size_t lane, float value) {
            fx.predecessor[static_cast<std::size_t>(token) * fx.rank + lane] =
                bf16_from_f32(value);
        };
        const auto set_succ = [&](int32_t token, std::size_t lane, float value) {
            fx.successor[static_cast<std::size_t>(token) * fx.rank + lane] =
                bf16_from_f32(value);
        };
        set_pred(1, 0, 1.0f);
        set_pred(3, 1, 1.0f);
        set_pred(5, 1, -1.0f);
        set_succ(3, 0, 1.0f);
        set_succ(5, 1, 1.0f);
        set_succ(2, 0, 10.0f);
        set_succ(4, 1, 10.0f);
        run_case(arena, stream, "predecessor_dependency", fx);
        fx.draft_rows = 1u;
        fx.ids.erase(fx.ids.begin(), fx.ids.begin() + fx.top_k);
        fx.logits.erase(fx.logits.begin(), fx.logits.begin() + fx.top_k);
        fx.hidden.erase(fx.hidden.begin(), fx.hidden.begin() + fx.rank);
        fx.dependency_sensitive = false;
        fx.anchor = 3;
        run_case(arena, stream, "branch_parent_3", fx);
        fx.anchor = 5;
        run_case(arena, stream, "branch_parent_5", fx);
        fx.draft_rows = 2u;
        const auto ids_copy = fx.ids;
        const auto logits_copy = fx.logits;
        const auto hidden_copy = fx.hidden;
        fx.ids.insert(fx.ids.end(), ids_copy.begin(), ids_copy.end());
        fx.logits.insert(fx.logits.end(), logits_copy.begin(), logits_copy.end());
        fx.hidden.insert(fx.hidden.end(), hidden_copy.begin(), hidden_copy.end());
        fx.row_predecessors = {3, 5};
        run_case(arena, stream, "independent_branch_parents", fx);
    }

    {
        SelectorFixture fx;
        fx.draft_rows = 7u;
        fx.rank = 256u;
        fx.top_k = 16u;
        fx.vocab = 256u;
        fx.anchor = 0;
        fx.ids.resize(static_cast<std::size_t>(fx.draft_rows) * fx.top_k);
        fx.logits.resize(static_cast<std::size_t>(fx.draft_rows) * fx.top_k);
        fx.hidden.resize(static_cast<std::size_t>(fx.draft_rows) * fx.rank);
        fx.predecessor.resize(static_cast<std::size_t>(fx.vocab) * fx.rank);
        fx.successor.resize(static_cast<std::size_t>(fx.vocab) * fx.rank);
        uint32_t state = 999u;
        const auto next = [&state]() {
            state = state * 1103515245u + 12345u;
            return state >> 9;
        };
        for (auto& v : fx.ids) v = static_cast<int32_t>(next() % fx.vocab);
        for (auto& v : fx.logits) v = static_cast<float>(next() % 500u) * 0.001f;
        for (auto& v : fx.hidden) v = bf16_from_f32(static_cast<float>((next() % 200u)) * 0.01f - 1.0f);
        for (auto& v : fx.predecessor) v = bf16_from_f32(static_cast<float>((next() % 200u)) * 0.01f - 1.0f);
        for (auto& v : fx.successor) v = bf16_from_f32(static_cast<float>((next() % 200u)) * 0.01f - 1.0f);
        run_case(arena, stream, "full_rank256_topk16", fx);
    }

    {
        auto alloc_i8 = [&](const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) -> bool {
            std::size_t count = 1;
            for (std::size_t d : shape) count *= d;
            auto view = arena.allocate_aligned(count * sizeof(int8_t), 128);
            if (!view.ok()) return false;
            std::vector<std::size_t> strides(shape.size());
            std::size_t stride = 1;
            for (std::size_t i = shape.size(); i-- > 0;) {
                strides[i] = stride;
                stride *= shape[i];
            }
            auto t = shelf::gpu::Tensor::create<int8_t>(view.release(), shape, strides);
            if (!t.ok()) return false;
            out = t.release();
            return true;
        };
        auto alloc_fp16 = [&](const std::vector<std::size_t>& shape, shelf::gpu::Tensor& out) -> bool {
            std::size_t count = 1;
            for (std::size_t d : shape) count *= d;
            auto view = arena.allocate_aligned(count * sizeof(shelf::fp16_t), 128);
            if (!view.ok()) return false;
            std::vector<std::size_t> strides(shape.size());
            std::size_t stride = 1;
            for (std::size_t i = shape.size(); i-- > 0;) {
                strides[i] = stride;
                stride *= shape[i];
            }
            auto t = shelf::gpu::Tensor::create<shelf::fp16_t>(view.release(), shape, strides);
            if (!t.ok()) return false;
            out = t.release();
            return true;
        };

        constexpr uint32_t rows = 7u, rank = 256u, top_k = 16u, vocab = 128u;
        constexpr uint32_t blocks = rank / 32u;
        std::vector<bf16_t> hidden_h(rows * rank);
        std::vector<int32_t> ids_h(rows * top_k);
        std::vector<float> logits_h(rows * top_k);
        std::vector<int8_t> pred_codes_h(vocab * rank);
        std::vector<shelf::fp16_t> pred_scales_h(vocab * blocks);
        std::vector<int8_t> succ_codes_h(vocab * rank);
        std::vector<shelf::fp16_t> succ_scales_h(vocab * blocks);
        std::vector<bf16_t> pred_bf16_h(vocab * rank);
        std::vector<bf16_t> succ_bf16_h(vocab * rank);

        uint32_t state = 7777u;
        const auto next = [&state]() {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        };
        for (auto& v : ids_h) v = static_cast<int32_t>(next() % vocab);
        for (auto& v : logits_h) v = static_cast<float>(next() % 500u) * 0.002f - 0.5f;
        for (auto& v : hidden_h) v = bf16_from_f32(static_cast<float>(next() % 200u) * 0.01f - 1.0f);
        for (std::size_t i = 0; i < vocab * rank; ++i) {
            pred_codes_h[i] = static_cast<int8_t>(static_cast<int32_t>(next() % 255u) - 127);
            succ_codes_h[i] = static_cast<int8_t>(static_cast<int32_t>(next() % 255u) - 127);
        }
        for (std::size_t i = 0; i < vocab * blocks; ++i) {
            const float ps = 0.005f + static_cast<float>(next() % 100u) * 0.0005f;
            const float ss = 0.005f + static_cast<float>(next() % 100u) * 0.0005f;
            pred_scales_h[i] = shelf::f32_to_fp16(ps);
            succ_scales_h[i] = shelf::f32_to_fp16(ss);
        }
        for (std::size_t r = 0; r < vocab; ++r) {
            for (std::size_t d = 0; d < rank; ++d) {
                const float pv = static_cast<float>(pred_codes_h[r * rank + d]) *
                    shelf::fp16_to_f32(pred_scales_h[r * blocks + (d >> 5)]);
                const float sv = static_cast<float>(succ_codes_h[r * rank + d]) *
                    shelf::fp16_to_f32(succ_scales_h[r * blocks + (d >> 5)]);
                pred_bf16_h[r * rank + d] = bf16_from_f32(pv);
                succ_bf16_h[r * rank + d] = bf16_from_f32(sv);
            }
        }

        shelf::gpu::Tensor d_hidden, d_ids, d_logits, d_pred_c, d_pred_s, d_succ_c, d_succ_s;
        shelf::gpu::Tensor d_pred_bf16, d_succ_bf16, d_out, d_scores;
        check(alloc_bf16(arena, {rows, rank}, d_hidden) &&
                  alloc_i32(arena, {rows, top_k}, d_ids) &&
                  alloc_f32(arena, {rows, top_k}, d_logits) &&
                  alloc_i8({vocab, rank}, d_pred_c) &&
                  alloc_fp16({vocab, blocks}, d_pred_s) &&
                  alloc_i8({vocab, rank}, d_succ_c) &&
                  alloc_fp16({vocab, blocks}, d_succ_s) &&
                  alloc_bf16(arena, {vocab, rank}, d_pred_bf16) &&
                  alloc_bf16(arena, {vocab, rank}, d_succ_bf16) &&
                  alloc_i32(arena, {rows}, d_out) &&
                  alloc_f32(arena, {rows, top_k}, d_scores),
              "int8_w32 selector alloc");

        auto up = [&](void* dst, const auto& vec) {
            return hipMemcpy(dst, vec.data(),
                             vec.size() * sizeof(typename std::decay_t<decltype(vec)>::value_type),
                             hipMemcpyHostToDevice) == hipSuccess;
        };
        check(up(d_hidden.data<void>(), hidden_h) &&
                  up(d_ids.data<void>(), ids_h) &&
                  up(d_logits.data<void>(), logits_h) &&
                  up(d_pred_c.data<void>(), pred_codes_h) &&
                  up(d_pred_s.data<void>(), pred_scales_h) &&
                  up(d_succ_c.data<void>(), succ_codes_h) &&
                  up(d_succ_s.data<void>(), succ_scales_h) &&
                  up(d_pred_bf16.data<void>(), pred_bf16_h) &&
                  up(d_succ_bf16.data<void>(), succ_bf16_h),
              "int8_w32 selector upload");

        uint32_t* d_error_word = nullptr;
        check(hipMalloc(&d_error_word, sizeof(uint32_t)) == hipSuccess, "error_word alloc");

        auto run_int8_mode = [&](const std::string& label, bool pred_int8, bool succ_int8) {
            check(hipMemset(d_error_word, 0, sizeof(uint32_t)) == hipSuccess,
                  label + " error reset");
            shelf::kernel::DFlash2CandidateSelectorArgs args;
            args.hidden_proj = d_hidden.data<bf16_t>();
            args.topk_ids = d_ids.data<int32_t>();
            args.topk_logits = d_logits.data<float>();
            if (pred_int8) {
                args.predecessor_codes = d_pred_c.data<int8_t>();
                args.predecessor_scales = d_pred_s.data<shelf::fp16_t>();
            } else {
                args.predecessor_codebook = d_pred_bf16.data<bf16_t>();
            }
            if (succ_int8) {
                args.successor_codes = d_succ_c.data<int8_t>();
                args.successor_scales = d_succ_s.data<shelf::fp16_t>();
            } else {
                args.successor_codebook = d_succ_bf16.data<bf16_t>();
            }
            args.anchor_token = 5;
            args.output_tokens = d_out.data<int32_t>();
            args.output_scores = d_scores.data<float>();
            args.draft_rows = rows;
            args.rank = rank;
            args.top_k = top_k;
            args.vocab_size = vocab;
            args.error_word = d_error_word;
            const hipError_t err = shelf::kernel::launch_dflash2_candidate_selector(args, stream);
            check(err == hipSuccess, label + " launch");
            if (err != hipSuccess) return;
            check(hipStreamSynchronize(stream) == hipSuccess, label + " sync");

            uint32_t host_err = 99u;
            check(hipMemcpy(&host_err, d_error_word, sizeof(uint32_t), hipMemcpyDeviceToHost) ==
                      hipSuccess,
                  label + " error read");
            check(host_err == 0u, label + " error_word == COMPLETE");

            std::vector<int32_t> got_tokens(rows);
            std::vector<float> got_scores(rows * top_k);
            check(hipMemcpy(got_tokens.data(), d_out.data<int32_t>(),
                            got_tokens.size() * sizeof(int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(got_scores.data(), d_scores.data<float>(),
                                got_scores.size() * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                  label + " download");

            int32_t pred = 5;
            for (uint32_t r = 0; r < rows; ++r) {
                int32_t best_tok = -1;
                float best_sc = -std::numeric_limits<float>::infinity();
                bool have = false;
                for (uint32_t j = 0; j < top_k; ++j) {
                    const uint32_t idx = r * top_k + j;
                    const int32_t tok = ids_h[idx];
                    double acc = 0.0;
                    for (uint32_t d = 0; d < rank; ++d) {
                        const float pv = pred_int8
                            ? static_cast<float>(pred_codes_h[pred * rank + d]) *
                                  shelf::fp16_to_f32(pred_scales_h[pred * blocks + (d >> 5)])
                            : f32_from_bf16(pred_bf16_h[pred * rank + d]);
                        const float sv = succ_int8
                            ? static_cast<float>(succ_codes_h[tok * rank + d]) *
                                  shelf::fp16_to_f32(succ_scales_h[tok * blocks + (d >> 5)])
                            : f32_from_bf16(succ_bf16_h[tok * rank + d]);
                        acc += static_cast<double>(pv) *
                               static_cast<double>(f32_from_bf16(hidden_h[r * rank + d])) *
                               static_cast<double>(sv);
                    }
                    const float expected = logits_h[idx] + static_cast<float>(acc);
                    check(std::fabs(got_scores[idx] - expected) <=
                              1e-4f * (1.0f + std::fabs(expected)),
                          label + " score match");
                    if (!have || expected > best_sc || (expected == best_sc && tok < best_tok)) {
                        best_sc = expected;
                        best_tok = tok;
                        have = true;
                    }
                }
                check(got_tokens[r] == best_tok, label + " token match");
                pred = best_tok;
            }
        };

        run_int8_mode("both_int8_w32", true, true);
        run_int8_mode("pred_int8_succ_bf16", true, false);
        run_int8_mode("pred_bf16_succ_int8", false, true);

        // Requests path with Int8W32
        {
            check(hipMemset(d_error_word, 0, sizeof(uint32_t)) == hipSuccess,
                  "requests int8_w32 error reset");
            shelf::kernel::DFlash2RequestDescriptor req{};
            req.output_drafts = d_out.data<int32_t>();
            req.num_drafts = rows;
            req.anchor_token = 5;
            req.row_begin = 0;
            shelf::kernel::DFlash2RequestDescriptor* d_req = nullptr;
            check(hipMalloc(&d_req, sizeof(req)) == hipSuccess, "req alloc");
            check(hipMemcpy(d_req, &req, sizeof(req), hipMemcpyHostToDevice) == hipSuccess,
                  "req upload");
            shelf::kernel::DFlash2CandidateSelectorArgs args;
            args.hidden_proj = d_hidden.data<bf16_t>();
            args.topk_ids = d_ids.data<int32_t>();
            args.topk_logits = d_logits.data<float>();
            args.predecessor_codes = d_pred_c.data<int8_t>();
            args.predecessor_scales = d_pred_s.data<shelf::fp16_t>();
            args.successor_codes = d_succ_c.data<int8_t>();
            args.successor_scales = d_succ_s.data<shelf::fp16_t>();
            args.output_scores = d_scores.data<float>();
            args.rank = rank;
            args.top_k = top_k;
            args.vocab_size = vocab;
            args.requests = d_req;
            args.request_count = 1u;
            args.first_draft_row = 0u;
            args.error_word = d_error_word;
            check(shelf::kernel::launch_dflash2_candidate_selector(args, stream) == hipSuccess &&
                      hipStreamSynchronize(stream) == hipSuccess,
                  "requests int8_w32 launch");
            uint32_t host_err = 99u;
            check(hipMemcpy(&host_err, d_error_word, sizeof(uint32_t), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      host_err == 0u,
                  "requests int8_w32 clean error_word");
            if (d_req) shelf::gpu::discard_cleanup_result(hipFree(d_req));
        }

        // Strict argument rejections
        {
            shelf::kernel::DFlash2CandidateSelectorArgs bad;
            bad.hidden_proj = d_hidden.data<bf16_t>();
            bad.topk_ids = d_ids.data<int32_t>();
            bad.topk_logits = d_logits.data<float>();
            bad.predecessor_codes = d_pred_c.data<int8_t>();
            bad.predecessor_scales = d_pred_s.data<shelf::fp16_t>();
            bad.successor_codes = d_succ_c.data<int8_t>();
            bad.successor_scales = d_succ_s.data<shelf::fp16_t>();
            bad.anchor_token = 5;
            bad.output_tokens = d_out.data<int32_t>();
            bad.draft_rows = rows;
            bad.rank = 24u;
            bad.top_k = top_k;
            bad.vocab_size = vocab;
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject rank % 32 != 0");

            bad.rank = rank;
            bad.predecessor_scales = nullptr;
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject partial predecessor pair");

            bad.predecessor_scales = d_pred_s.data<shelf::fp16_t>();
            bad.successor_codes = nullptr;
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject partial successor pair");

            bad.successor_codes = d_succ_c.data<int8_t>();
            bad.predecessor_codebook = d_pred_bf16.data<bf16_t>();
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject conflicting bf16 + int8_w32");

            bad.predecessor_codebook = nullptr;
            bad.vocab_size = 0u;
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject zero vocab_size");

            bad.vocab_size = vocab;
            bad.anchor_token = static_cast<int32_t>(vocab);
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject out-of-range anchor_token == vocab_size");

            bad.anchor_token = -1;
            check(shelf::kernel::launch_dflash2_candidate_selector(bad, stream) ==
                      hipErrorInvalidValue,
                  "reject negative anchor_token");
        }

        // Device-side out-of-range token IDs (topk_ids and row_predecessors)
        {
            std::vector<int32_t> bad_ids = ids_h;
            bad_ids[0] = static_cast<int32_t>(vocab);
            bad_ids[1] = -1;
            check(up(d_ids.data<void>(), bad_ids), "bad topk_ids upload");
            check(hipMemset(d_error_word, 0, sizeof(uint32_t)) == hipSuccess,
                  "oob topk reset");
            shelf::kernel::DFlash2CandidateSelectorArgs args;
            args.hidden_proj = d_hidden.data<bf16_t>();
            args.topk_ids = d_ids.data<int32_t>();
            args.topk_logits = d_logits.data<float>();
            args.predecessor_codes = d_pred_c.data<int8_t>();
            args.predecessor_scales = d_pred_s.data<shelf::fp16_t>();
            args.successor_codes = d_succ_c.data<int8_t>();
            args.successor_scales = d_succ_s.data<shelf::fp16_t>();
            args.anchor_token = 5;
            args.output_tokens = d_out.data<int32_t>();
            args.output_scores = d_scores.data<float>();
            args.draft_rows = 1u;
            args.rank = rank;
            args.top_k = top_k;
            args.vocab_size = vocab;
            args.error_word = d_error_word;
            check(shelf::kernel::launch_dflash2_candidate_selector(args, stream) == hipSuccess &&
                      hipStreamSynchronize(stream) == hipSuccess,
                  "oob topk sync");
            uint32_t host_err = 0u;
            int32_t got_tok = 0;
            check(hipMemcpy(&host_err, d_error_word, sizeof(uint32_t), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      host_err ==
                          static_cast<uint32_t>(shelf::runtime::ProgramStatus::INVALID_BINDING),
                  "oob topk sets INVALID_BINDING");
            check(hipMemcpy(&got_tok, d_out.data<int32_t>(), sizeof(int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                      got_tok == -1,
                  "oob topk outputs -1");

            check(up(d_ids.data<void>(), ids_h), "restore valid topk_ids");
            shelf::gpu::Tensor d_row_preds;
            check(alloc_i32(arena, {1u}, d_row_preds), "row_preds alloc");
            int32_t bad_pred = static_cast<int32_t>(vocab);
            check(hipMemcpy(d_row_preds.data<void>(), &bad_pred, sizeof(int32_t),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "bad row_pred upload");
            check(hipMemset(d_error_word, 0, sizeof(uint32_t)) == hipSuccess,
                  "oob row_pred reset");
            args.row_predecessors = d_row_preds.data<int32_t>();
            check(shelf::kernel::launch_dflash2_candidate_selector(args, stream) == hipSuccess &&
                      hipStreamSynchronize(stream) == hipSuccess,
                  "oob row_pred sync");
            host_err = 0u;
            got_tok = 0;
            check(hipMemcpy(&host_err, d_error_word, sizeof(uint32_t), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      host_err ==
                          static_cast<uint32_t>(shelf::runtime::ProgramStatus::INVALID_BINDING),
                  "oob row_pred sets INVALID_BINDING");
            check(hipMemcpy(&got_tok, d_out.data<int32_t>(), sizeof(int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess &&
                      got_tok == -1,
                  "oob row_pred outputs -1");
        }

        if (d_error_word) shelf::gpu::discard_cleanup_result(hipFree(d_error_word));
    }

    {
        constexpr uint32_t kDrafts = 15u;
        constexpr uint32_t kNodes = 16u;
        constexpr uint32_t kRank = 32u;
        constexpr uint32_t kTopK = 16u;
        constexpr uint32_t kVocab = 64u;
        constexpr uint32_t kBasePos = 100u;

        auto run_atree = [&](const std::vector<bf16_t>& h,
                             const std::vector<int32_t>& ids,
                             const std::vector<float>& logits,
                             const std::vector<bf16_t>& pred_cb,
                             const std::vector<bf16_t>& succ_cb,
                             int32_t anchor,
                             uint32_t force_chain,
                             float p_lock,
                             shelf::kernel::DFlash2AdaptiveTreeDeviceOut& out_host,
                             std::vector<int32_t>& out_drafts) {
            shelf::gpu::Tensor d_h, d_ids, d_logits, d_pred, d_succ, d_out;
            check(alloc_bf16(arena, {kDrafts, kRank}, d_h) &&
                  alloc_i32(arena, {kDrafts, kTopK}, d_ids) &&
                  alloc_f32(arena, {kDrafts, kTopK}, d_logits) &&
                  alloc_bf16(arena, {kVocab, kRank}, d_pred) &&
                  alloc_bf16(arena, {kVocab, kRank}, d_succ) &&
                  alloc_i32(arena, {kDrafts}, d_out),
                  "adaptive tree alloc");
            auto tree_alloc = arena.allocate_aligned(
                sizeof(shelf::kernel::DFlash2AdaptiveTreeDeviceOut), 256u);
            check(tree_alloc.ok(), "adaptive tree out alloc");
            if (!tree_alloc.ok()) return;
            auto* d_tree = static_cast<shelf::kernel::DFlash2AdaptiveTreeDeviceOut*>(
                tree_alloc.release().data());
            check(hipMemcpy(d_h.data<void>(), h.data(), h.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_ids.data<void>(), ids.data(), ids.size() * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_logits.data<void>(), logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_pred.data<void>(), pred_cb.data(), pred_cb.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(d_succ.data<void>(), succ_cb.data(), succ_cb.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess,
                  "adaptive tree upload");
            shelf::kernel::DFlash2AdaptiveTreeArgs a{};
            a.hidden_proj = d_h.data<bf16_t>();
            a.topk_ids = d_ids.data<int32_t>();
            a.topk_logits = d_logits.data<float>();
            a.predecessor_codebook = d_pred.data<bf16_t>();
            a.successor_codebook = d_succ.data<bf16_t>();
            a.anchor_token = anchor;
            a.output_tokens = d_out.data<int32_t>();
            a.tree_out = d_tree;
            a.draft_rows = kDrafts;
            a.rank = kRank;
            a.top_k = kTopK;
            a.vocab_size = kVocab;
            a.position = kBasePos;
            a.max_nodes = kNodes;
            a.force_chain = force_chain;
            a.p_lock = p_lock;
            a.ext_gamma = 0.75f;
            check(shelf::kernel::launch_dflash2_adaptive_tree_builder(a, stream) == hipSuccess &&
                  hipStreamSynchronize(stream) == hipSuccess,
                  "adaptive tree launch+sync");
            out_drafts.assign(kDrafts, -1);
            check(hipMemcpy(&out_host, d_tree, sizeof(out_host), hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(out_drafts.data(), d_out.data<void>(), kDrafts * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess,
                  "adaptive tree download");
        };

        auto validate_tree_invariants = [&](const shelf::kernel::DFlash2AdaptiveTreeDeviceOut& t,
                                            int32_t anchor,
                                            const std::string& tag) {
            check(t.num_nodes == kNodes, tag + " num_nodes");
            check(t.verify_tokens[0] == anchor, tag + " anchor token");
            check(t.tree_parent[0] == -1, tag + " root parent");
            check(t.tree_depth[0] == 0u, tag + " root depth");
            check(t.tree_rope_positions[0] == kBasePos, tag + " root rope");
            check(t.primary_chain_len >= 1u && t.primary_chain_len <= kDrafts, tag + " primary len");
            for (uint32_t i = 1u; i <= t.primary_chain_len; ++i) {
                check(t.tree_parent[i] == static_cast<int32_t>(i - 1u), tag + " primary contiguous parent");
                check(t.tree_depth[i] == i, tag + " primary contiguous depth");
            }
            for (uint32_t i = 1u; i < t.num_nodes; ++i) {
                check(t.tree_parent[i] >= 0 && static_cast<uint32_t>(t.tree_parent[i]) < i,
                      tag + " topo parent");
                check(t.tree_depth[i] == t.tree_depth[static_cast<uint32_t>(t.tree_parent[i])] + 1u,
                      tag + " depth");
                check(t.tree_rope_positions[i] == kBasePos + t.tree_depth[i], tag + " rope pos");
                check(t.tree_committed_end[i] == kBasePos, tag + " committed end");
                for (uint32_t j = 1u; j < i; ++j) {
                    check(!(t.tree_parent[j] == t.tree_parent[i] &&
                            t.verify_tokens[j] == t.verify_tokens[i]),
                          tag + " unique sibling");
                }
            }
            check(t.tree_anc_offsets[0] == 0u, tag + " anc offset 0");
            for (uint32_t r = 0u; r < t.num_nodes; ++r) {
                const uint32_t beg = t.tree_anc_offsets[r];
                const uint32_t end = t.tree_anc_offsets[r + 1u];
                check(end > beg && end <= shelf::kernel::kDflash2AdaptiveTreeMaxAnc, tag + " anc range");
                std::vector<uint32_t> expected;
                for (int32_t cur = static_cast<int32_t>(r); cur >= 0; cur = t.tree_parent[cur]) {
                    expected.push_back(kBasePos + static_cast<uint32_t>(cur));
                }
                std::reverse(expected.begin(), expected.end());
                check(end - beg == expected.size(), tag + " anc count");
                for (std::size_t k = 0u; k < expected.size() && beg + k < end; ++k) {
                    check(t.tree_anc_positions[beg + k] == expected[k], tag + " anc entry");
                }
            }
        };

        std::vector<bf16_t> h(kDrafts * kRank, bf16_from_f32(1.0f));
        std::vector<int32_t> ids(kDrafts * kTopK, 0);
        std::vector<float> hi_logits(kDrafts * kTopK, -20.0f);
        std::vector<float> lo_logits(kDrafts * kTopK, -10.0f);
        std::vector<bf16_t> pred_cb(kVocab * kRank, bf16_from_f32(0.0f));
        std::vector<bf16_t> succ_cb(kVocab * kRank, bf16_from_f32(0.0f));
        for (uint32_t r = 0u; r < kDrafts; ++r) {
            for (uint32_t j = 0u; j < kTopK; ++j) {
                ids[r * kTopK + j] = static_cast<int32_t>((r * 3u + j + 1u) % kVocab);
            }
            hi_logits[r * kTopK + 0u] = 10.0f;
            lo_logits[r * kTopK + 0u] = 2.0f;
            lo_logits[r * kTopK + 1u] = 1.95f;
            lo_logits[r * kTopK + 2u] = 1.5f;
        }
        const int32_t branch_tok0 = ids[0u * kTopK + 1u];
        const int32_t branch_child1 = ids[1u * kTopK + 3u];
        for (uint32_t d = 0u; d < kRank; ++d) {
            pred_cb[static_cast<std::size_t>(branch_tok0) * kRank + d] = bf16_from_f32(1.0f);
            succ_cb[static_cast<std::size_t>(branch_child1) * kRank + d] = bf16_from_f32(0.5f);
        }

        shelf::kernel::DFlash2AdaptiveTreeDeviceOut out_hi{};
        std::vector<int32_t> drafts_hi;
        run_atree(h, ids, hi_logits, pred_cb, succ_cb, 0, 0u, 0.85f, out_hi, drafts_hi);
        validate_tree_invariants(out_hi, 0, "atree_shortcut");
        check(out_hi.has_tree_mask == 0u, "atree_shortcut has_tree_mask==0");
        check(out_hi.primary_chain_len == kDrafts, "atree_shortcut full primary chain");
        for (uint32_t r = 0u; r < kDrafts; ++r) {
            check(out_hi.verify_tokens[r + 1u] == drafts_hi[r], "atree_shortcut matches output_tokens");
        }

        shelf::kernel::DFlash2AdaptiveTreeDeviceOut out_lo{};
        std::vector<int32_t> drafts_lo;
        run_atree(h, ids, lo_logits, pred_cb, succ_cb, 0, 0u, 0.85f, out_lo, drafts_lo);
        validate_tree_invariants(out_lo, 0, "atree_branch");
        check(out_lo.has_tree_mask == 1u, "atree_branch has_tree_mask==1");
        check(out_lo.primary_chain_len < kDrafts, "atree_branch allocates branch rows");
        int32_t branch0_row = -1;
        for (uint32_t i = out_lo.primary_chain_len + 1u; i < out_lo.num_nodes; ++i) {
            if (out_lo.tree_parent[i] == 0 && out_lo.verify_tokens[i] == branch_tok0) {
                branch0_row = static_cast<int32_t>(i);
                break;
            }
        }
        check(branch0_row > 0, "atree_branch includes depth-1 sibling");
        bool found_cond_child = false;
        for (uint32_t i = out_lo.primary_chain_len + 1u; i < out_lo.num_nodes; ++i) {
            if (out_lo.tree_parent[i] == branch0_row && out_lo.verify_tokens[i] == branch_child1) {
                found_cond_child = true;
                break;
            }
        }
        check(found_cond_child, "atree_branch parent-conditioned child selected");

        std::vector<int32_t> target_branch(kNodes, 63);
        target_branch[0] = branch_tok0;
        if (branch0_row > 0) target_branch[static_cast<std::size_t>(branch0_row)] = branch_child1;
        shelf::runtime::DFlash2TreeWalk walk{};
        check(shelf::runtime::walk_dflash2_tree(
                  std::span<const int32_t>(out_lo.verify_tokens, kNodes),
                  std::span<const int32_t>(out_lo.tree_parent, kNodes),
                  target_branch, walk),
              "atree_branch walk_dflash2_tree");
        check(walk.rows.size() == 3u && walk.rows[0] == 0u &&
              walk.rows[1] == static_cast<uint32_t>(branch0_row) &&
              out_lo.verify_tokens[walk.rows[2]] == branch_child1,
              "atree_branch walk follows conditioned branch");

        shelf::kernel::DFlash2AdaptiveTreeDeviceOut out_forced{};
        std::vector<int32_t> drafts_forced;
        run_atree(h, ids, lo_logits, pred_cb, succ_cb, 0, 1u, 0.85f, out_forced, drafts_forced);
        validate_tree_invariants(out_forced, 0, "atree_forced_chain");
        check(out_forced.has_tree_mask == 0u, "atree_forced_chain has_tree_mask==0");
        check(out_forced.primary_chain_len == kDrafts, "atree_forced_chain full primary chain");
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    const shelf::Status shutdown = arena.shutdown();
    check(shutdown.ok(), "arena shutdown");
    std::printf("test_dflash2_candidate_selector: failed=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
