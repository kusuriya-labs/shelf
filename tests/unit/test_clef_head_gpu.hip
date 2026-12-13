#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/models/qwen4/clef/clef_head_config.h>
#include <shelf/models/qwen4/clef/clef_head_cpu.h>
#include <shelf/models/qwen4/clef/clef_head_executor.h>
#include <shelf/models/qwen4/clef/clef_head_weights.h>
#include <shelf/models/qwen4/clef/clef_hidden_cache.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace shelf::qwen4::clef;

int fail(const char* expr, int line) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    return 1;
}

#define CHECK(expr) do { if (!(expr)) return fail(#expr, __LINE__); } while (0)

shelf::bf16_t make_bf16(float x) {
    return shelf::bf16_t{shelf::f32_to_bf16_rne(x)};
}

std::vector<shelf::bf16_t> fill_pattern(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<shelf::bf16_t> out(n);
    std::uint32_t s = seed;
    for (std::size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        const float v = (static_cast<float>((s >> 8u) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        out[i] = make_bf16(v);
    }
    return out;
}

ClefNormHost make_norm(std::size_t dim, std::uint32_t seed) {
    ClefNormHost n;
    n.weight.resize(dim);
    n.bias.resize(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        n.weight[i] = make_bf16(1.0f + 0.01f * static_cast<float>((i + seed) % 7u));
        n.bias[i] = make_bf16(0.01f * static_cast<float>((i + seed) % 5u) - 0.02f);
    }
    return n;
}

ClefLinearHost make_lin(std::size_t rows, std::size_t cols, std::uint32_t seed) {
    ClefLinearHost l;
    l.weight = fill_pattern(rows * cols, 0.08f, seed);
    l.bias = fill_pattern(rows, 0.03f, seed + 17u);
    return l;
}

shelf::Status upload_bf16(
    const std::vector<shelf::bf16_t>& host,
    const std::vector<std::size_t>& shape,
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    shelf::gpu::Tensor& out) {
    const std::size_t bytes = host.size() * sizeof(shelf::bf16_t);
    auto view = arena.allocate_aligned(bytes, 256u);
    if (!view.ok()) return view.status();
    std::vector<std::size_t> strides(shape.size(), 1u);
    for (std::size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    auto t = shelf::gpu::Tensor::create<shelf::bf16_t>(view.release(), shape, strides);
    if (!t.ok()) return t.status();
    const hipError_t err = hipMemcpyAsync(
        t.value().data<void>(), host.data(), bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return shelf::Status::hip_error("upload_bf16", hipGetErrorString(err), __FILE__, __LINE__);
    }
    out = t.release();
    return shelf::Status::make_ok();
}

shelf::Status upload_norm(
    const ClefNormHost& src,
    std::size_t dim,
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    ClefNormGpu& dst) {
    auto st = upload_bf16(src.weight, {dim}, arena, stream, dst.weight);
    if (!st.ok()) return st;
    return upload_bf16(src.bias, {dim}, arena, stream, dst.bias);
}

shelf::Status upload_lin(
    const ClefLinearHost& src,
    std::size_t rows,
    std::size_t cols,
    shelf::gpu::GpuArena& arena,
    hipStream_t stream,
    ClefLinearGpu& dst) {
    auto st = upload_bf16(src.weight, {rows, cols}, arena, stream, dst.weight);
    if (!st.ok()) return st;
    return upload_bf16(src.bias, {rows}, arena, stream, dst.bias);
}

shelf::Result<ClefHeadGpuWeights> upload_host_weights(
    const ClefHeadHostWeights& h,
    shelf::gpu::GpuArena& arena,
    hipStream_t stream) {
    ClefHeadGpuWeights g;
    g.config = h.config;
    const std::size_t e = h.config.hidden_size;
    const std::size_t w = h.config.width;
    const std::size_t f = h.config.feedforward;

    auto st = upload_norm(h.hidden_norm, e, arena, stream, g.hidden_norm);
    if (!st.ok()) return st;
    st = upload_bf16(h.memory_projection, {w, e}, arena, stream, g.memory_projection);
    if (!st.ok()) return st;
    st = upload_bf16(h.question_projection, {w, e}, arena, stream, g.question_projection);
    if (!st.ok()) return st;
    st = upload_bf16(h.option_question_projection, {w, e}, arena, stream, g.option_question_projection);
    if (!st.ok()) return st;
    st = upload_bf16(h.global_projection, {w, e}, arena, stream, g.global_projection);
    if (!st.ok()) return st;
    st = upload_bf16(h.option_context_projection, {w, e}, arena, stream, g.option_context_projection);
    if (!st.ok()) return st;
    st = upload_bf16(h.option_lexical_projection, {w, e}, arena, stream, g.option_lexical_projection);
    if (!st.ok()) return st;
    st = upload_bf16(h.type_embedding, {kClefTypeCount, w}, arena, stream, g.type_embedding);
    if (!st.ok()) return st;

    g.evidence_layers.resize(h.evidence_layers.size());
    for (std::size_t i = 0; i < h.evidence_layers.size(); ++i) {
        const auto& src = h.evidence_layers[i];
        auto& dst = g.evidence_layers[i];
        st = upload_norm(src.query_norm, w, arena, stream, dst.query_norm);
        if (!st.ok()) return st;
        st = upload_norm(src.memory_norm, w, arena, stream, dst.memory_norm);
        if (!st.ok()) return st;
        st = upload_lin(src.attn_in_proj, 3u * w, w, arena, stream, dst.attn_in_proj);
        if (!st.ok()) return st;
        st = upload_lin(src.attn_out_proj, w, w, arena, stream, dst.attn_out_proj);
        if (!st.ok()) return st;
        st = upload_norm(src.ff_norm, w, arena, stream, dst.ff_norm);
        if (!st.ok()) return st;
        st = upload_lin(src.ff_0, f, w, arena, stream, dst.ff_0);
        if (!st.ok()) return st;
        st = upload_lin(src.ff_3, w, f, arena, stream, dst.ff_3);
        if (!st.ok()) return st;
    }

    st = upload_norm(h.option_summary_norm, w, arena, stream, g.option_summary_norm);
    if (!st.ok()) return st;

    g.layers.resize(h.layers.size());
    for (std::size_t i = 0; i < h.layers.size(); ++i) {
        const auto& src = h.layers[i];
        auto& dst = g.layers[i];
        st = upload_norm(src.norm1, w, arena, stream, dst.norm1);
        if (!st.ok()) return st;
        st = upload_lin(src.self_attn_in_proj, 3u * w, w, arena, stream, dst.self_attn_in_proj);
        if (!st.ok()) return st;
        st = upload_lin(src.self_attn_out_proj, w, w, arena, stream, dst.self_attn_out_proj);
        if (!st.ok()) return st;
        st = upload_norm(src.norm2, w, arena, stream, dst.norm2);
        if (!st.ok()) return st;
        st = upload_lin(src.cross_attn_in_proj, 3u * w, w, arena, stream, dst.cross_attn_in_proj);
        if (!st.ok()) return st;
        st = upload_lin(src.cross_attn_out_proj, w, w, arena, stream, dst.cross_attn_out_proj);
        if (!st.ok()) return st;
        st = upload_norm(src.norm3, w, arena, stream, dst.norm3);
        if (!st.ok()) return st;
        st = upload_lin(src.linear1, f, w, arena, stream, dst.linear1);
        if (!st.ok()) return st;
        st = upload_lin(src.linear2, w, f, arena, stream, dst.linear2);
        if (!st.ok()) return st;
    }

    st = upload_norm(h.field_norm, w, arena, stream, g.field_norm);
    if (!st.ok()) return st;
    st = upload_norm(h.option_norm, w, arena, stream, g.option_norm);
    if (!st.ok()) return st;
    st = upload_lin(h.residual_scorer_0, w, 4u * w, arena, stream, g.residual_scorer_0);
    if (!st.ok()) return st;
    st = upload_lin(h.residual_scorer_3, 1u, w, arena, stream, g.residual_scorer_3);
    if (!st.ok()) return st;
    g.prior_logit_scale = h.prior_logit_scale;
    g.joint_logit_scale = h.joint_logit_scale;
    g.residual_gate = h.residual_gate;
    return g;
}

struct ParitySummary {
    float max_abs = 0.0f;
    float mean_abs = 0.0f;
    std::size_t top1_match = 0u;
    std::size_t total_q = 0u;
    std::size_t total_opts = 0u;
};

ParitySummary compare_logits(
    const std::vector<std::vector<float>>& cpu_logits,
    const std::vector<std::vector<float>>& gpu_logits) {
    ParitySummary s{};
    s.total_q = cpu_logits.size();
    double sum_abs = 0.0;
    for (std::size_t qi = 0; qi < cpu_logits.size(); ++qi) {
        const auto& c = cpu_logits[qi];
        const auto& g = gpu_logits[qi];
        std::size_t c_best = 0u;
        std::size_t g_best = 0u;
        for (std::size_t oi = 0; oi < c.size(); ++oi) {
            const float d = std::fabs(c[oi] - g[oi]);
            s.max_abs = std::max(s.max_abs, d);
            sum_abs += static_cast<double>(d);
            ++s.total_opts;
            if (c[oi] > c[c_best]) c_best = oi;
            if (g[oi] > g[g_best]) g_best = oi;
        }
        if (c_best == g_best) ++s.top1_match;
    }
    if (s.total_opts > 0u) {
        s.mean_abs = static_cast<float>(sum_abs / static_cast<double>(s.total_opts));
    }
    return s;
}

ClefDecideRequest build_request(std::uint32_t seq_len, std::size_t vocab) {
    ClefDecideRequest req{};
    req.input_ids.resize(seq_len);
    for (std::uint32_t i = 0; i < seq_len; ++i) {
        req.input_ids[i] = static_cast<std::int32_t>((i * 13u + 5u) % vocab);
    }
    const std::uint32_t base = seq_len >= 48u ? (seq_len - 40u) : 2u;
    req.questions = {
        ClefQuestionSpec{
            0u,
            {base + 0u, base + 2u},
            {{base + 2u, base + 4u}, {base + 4u, base + 6u}},
        },
        ClefQuestionSpec{
            1u,
            {base + 6u, base + 8u},
            {
                {base + 8u, base + 10u},
                {base + 10u, base + 12u},
                {base + 12u, base + 14u},
                {base + 14u, base + 16u},
            },
        },
        ClefQuestionSpec{
            2u,
            {base + 16u, base + 18u},
            {
                {base + 18u, base + 19u},
                {base + 19u, base + 20u},
                {base + 20u, base + 21u},
            },
        },
    };
    return req;
}

int test_synthetic_gpu_parity_and_cache(hipStream_t stream) {
    ClefHeadHostWeights w;
    w.config.hidden_size = 128u;
    w.config.width = 64u;
    w.config.heads = 4u;
    w.config.feedforward = 128u;
    w.config.layers = 2u;
    w.config.routing_layers = 2u;

    const std::size_t e = w.config.hidden_size;
    const std::size_t wd = w.config.width;
    const std::size_t ff = w.config.feedforward;

    w.hidden_norm = make_norm(e, 1u);
    w.memory_projection = fill_pattern(wd * e, 0.08f, 2u);
    w.question_projection = fill_pattern(wd * e, 0.08f, 3u);
    w.option_question_projection = fill_pattern(wd * e, 0.08f, 4u);
    w.global_projection = fill_pattern(wd * e, 0.08f, 5u);
    w.option_context_projection = fill_pattern(wd * e, 0.08f, 6u);
    w.option_lexical_projection = fill_pattern(wd * e, 0.08f, 7u);
    w.type_embedding = fill_pattern(kClefTypeCount * wd, 0.08f, 8u);

    w.evidence_layers.resize(w.config.routing_layers);
    for (std::size_t i = 0; i < w.evidence_layers.size(); ++i) {
        const std::uint32_t b = static_cast<std::uint32_t>(10u + i * 10u);
        w.evidence_layers[i].query_norm = make_norm(wd, b + 0u);
        w.evidence_layers[i].memory_norm = make_norm(wd, b + 1u);
        w.evidence_layers[i].attn_in_proj = make_lin(3u * wd, wd, b + 2u);
        w.evidence_layers[i].attn_out_proj = make_lin(wd, wd, b + 3u);
        w.evidence_layers[i].ff_norm = make_norm(wd, b + 4u);
        w.evidence_layers[i].ff_0 = make_lin(ff, wd, b + 5u);
        w.evidence_layers[i].ff_3 = make_lin(wd, ff, b + 6u);
    }

    w.option_summary_norm = make_norm(wd, 40u);
    w.layers.resize(w.config.layers);
    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const std::uint32_t b = static_cast<std::uint32_t>(50u + i * 20u);
        w.layers[i].norm1 = make_norm(wd, b + 0u);
        w.layers[i].self_attn_in_proj = make_lin(3u * wd, wd, b + 1u);
        w.layers[i].self_attn_out_proj = make_lin(wd, wd, b + 2u);
        w.layers[i].norm2 = make_norm(wd, b + 3u);
        w.layers[i].cross_attn_in_proj = make_lin(3u * wd, wd, b + 4u);
        w.layers[i].cross_attn_out_proj = make_lin(wd, wd, b + 5u);
        w.layers[i].norm3 = make_norm(wd, b + 6u);
        w.layers[i].linear1 = make_lin(ff, wd, b + 7u);
        w.layers[i].linear2 = make_lin(wd, ff, b + 8u);
    }
    w.field_norm = make_norm(wd, 110u);
    w.option_norm = make_norm(wd, 111u);
    w.residual_scorer_0 = make_lin(wd, 4u * wd, 112u);
    w.residual_scorer_3 = make_lin(1u, wd, 113u);
    w.prior_logit_scale = 2.296875f;
    w.joint_logit_scale = 2.296875f;
    w.residual_gate = -2.0f;

    auto arena_res = shelf::gpu::GpuArena::create(0, 128ull * 1024ull * 1024ull);
    CHECK(arena_res.ok());
    shelf::gpu::GpuArena arena = arena_res.release();

    auto gpu_w_res = upload_host_weights(w, arena, stream);
    CHECK(gpu_w_res.ok());
    ClefHeadGpuWeights gpu_w = gpu_w_res.release();

    auto exec_res = ClefHeadExecutor::create(&gpu_w, 256u, arena);
    CHECK(exec_res.ok());
    ClefHeadExecutor exec = exec_res.release();

    const std::size_t vocab = 64u;
    const auto lm_host = fill_pattern(vocab * e, 0.25f, 300u);
    shelf::gpu::Tensor lm_dev;
    CHECK(upload_bf16(lm_host, {vocab, e}, arena, stream, lm_dev).ok());

    const std::uint32_t seq_lens[] = {24u, 127u, 128u, 129u, 160u};
    for (std::uint32_t seq_len : seq_lens) {
        const auto hidden_host = fill_pattern(static_cast<std::size_t>(seq_len) * e, 0.5f, 400u + seq_len);
        ClefDecideRequest req = build_request(seq_len, vocab);
        if (seq_len == 127u || seq_len == 128u || seq_len == 129u) {
            ClefQuestionSpec q{1u, {0u, seq_len}, {{0u, seq_len}}};
            if (seq_len == 128u) q.option_spans.assign(8u, {0u, 16u});
            req.questions.assign(seq_len == 128u ? kClefMaxQuestions : 1u, q);
        }
        CHECK(exec.scratch_reserved_bytes() == ClefHeadExecutor::scratch_bytes(w.config, 256u));
        CHECK(!exec.normalize_hidden_chunk(lm_dev.data<shelf::bf16_t>(), UINT32_MAX, 2u, stream).ok());
        auto bad = req;
        bad.input_ids[0] = static_cast<std::int32_t>(vocab);
        CHECK(!exec.forward_normalized(seq_len, bad, lm_dev.data<shelf::bf16_t>(), vocab, stream).ok());
        bad = req;
        bad.questions.front().option_spans[0].end = seq_len + 1u;
        CHECK(!exec.forward_normalized(seq_len, bad, lm_dev.data<shelf::bf16_t>(), vocab, stream).ok());

        auto cpu_res = clef_head_forward_cpu(w, hidden_host.data(), seq_len, lm_host.data(), vocab, req, false);
        CHECK(cpu_res.ok());

        shelf::gpu::Tensor raw_dev;
        CHECK(upload_bf16(hidden_host, {seq_len, e}, arena, stream, raw_dev).ok());
        CHECK(exec.normalize_hidden_chunk(raw_dev.data<shelf::bf16_t>(), 0u, seq_len, stream).ok());

        double head_ms = 0.0;
        auto gpu_res = exec.forward_normalized(seq_len, req, lm_dev.data<shelf::bf16_t>(), vocab, stream, &head_ms);
        CHECK(gpu_res.ok());

        const ParitySummary ps = compare_logits(cpu_res.value(), gpu_res.value());
        std::printf("[synthetic seq=%u] max_abs=%.6f mean_abs=%.6f top1=%zu/%zu head_ms=%.3f\n",
                    seq_len, ps.max_abs, ps.mean_abs, ps.top1_match, ps.total_q, head_ms);
        for (const auto& row : gpu_res.value()) {
            for (float v : row) CHECK(std::isfinite(v));
        }
        CHECK(ps.max_abs < 2e-2f);
        CHECK(ps.top1_match == ps.total_q);

        if (seq_len == 160u) {
            constexpr std::uint32_t kPageTokens = 16u;
            constexpr std::uint32_t kCachedPages = 8u;
            auto cache_res = ClefHiddenCache::create(arena, 32u, kPageTokens, static_cast<std::uint32_t>(e));
            CHECK(cache_res.ok());
            ClefHiddenCache cache = cache_res.release();

            const auto keys = compute_clef_page_keys(req.input_ids, kPageTokens);
            CHECK(keys.size() == 10u);
            CHECK(cache.store_pages(
                std::span<const ClefPageKey>(keys.data(), kCachedPages),
                exec.normalized_hidden_buffer(), stream).ok());

            CHECK(hipMemsetAsync(
                exec.normalized_hidden_buffer(), 0,
                static_cast<std::size_t>(seq_len) * e * sizeof(shelf::bf16_t), stream) == hipSuccess);

            std::vector<std::uint32_t> slots;
            CHECK(cache.lookup_prefix(keys, kCachedPages, slots));
            CHECK(slots.size() == kCachedPages);
            const std::uint32_t invalid_slot = cache.capacity_pages();
            CHECK(!cache.gather_pages({&invalid_slot, 1u}, exec.normalized_hidden_buffer(), stream).ok());
            CHECK(cache.gather_pages(slots, exec.normalized_hidden_buffer(), stream).ok());
            const std::uint32_t cached_tokens = kCachedPages * kPageTokens;
            CHECK(exec.normalize_hidden_chunk(
                raw_dev.data<shelf::bf16_t>() + static_cast<std::size_t>(cached_tokens) * e,
                cached_tokens, seq_len - cached_tokens, stream).ok());

            auto cached_res = exec.forward_normalized(seq_len, req, lm_dev.data<shelf::bf16_t>(), vocab, stream);
            CHECK(cached_res.ok());
            const ParitySummary cache_ps = compare_logits(gpu_res.value(), cached_res.value());
            std::printf("[synthetic cache roundtrip] max_abs=%.8f top1=%zu/%zu\n",
                        cache_ps.max_abs, cache_ps.top1_match, cache_ps.total_q);
            CHECK(cache_ps.max_abs == 0.0f);
        }
    }
    return 0;
}

int test_real_clef2_weights_if_present(hipStream_t stream) {
    const char* env_dir = std::getenv("SHELF_TEST_CLEF_MODEL_DIR");
    if (env_dir == nullptr || env_dir[0] == '\0') return 0;
    const std::string model_dir(env_dir);

    auto host_res = load_clef_head_host_weights(model_dir, 0u);
    CHECK(host_res.ok());
    const ClefHeadHostWeights host_w = host_res.release();

    const std::size_t e = host_w.config.hidden_size;
    const std::size_t vocab = 256u;
    const std::uint32_t max_prompt = 256u;
    const std::size_t reserve =
        ClefHeadRuntime::total_reserve_bytes(host_w.config, max_prompt, 32u, 16u) +
        64ull * 1024ull * 1024ull;
    auto arena_res = shelf::gpu::GpuArena::create(0, reserve);
    CHECK(arena_res.ok());
    shelf::gpu::GpuArena arena = arena_res.release();

    auto gpu_w_res = load_clef_head_gpu_weights(model_dir, static_cast<std::uint32_t>(e), arena, stream);
    CHECK(gpu_w_res.ok());
    ClefHeadGpuWeights gpu_w = gpu_w_res.release();

    auto exec_res = ClefHeadExecutor::create(&gpu_w, max_prompt, arena);
    CHECK(exec_res.ok());
    ClefHeadExecutor exec = exec_res.release();

    const auto lm_host = fill_pattern(vocab * e, 0.08f, 900u);
    shelf::gpu::Tensor lm_dev;
    CHECK(upload_bf16(lm_host, {vocab, e}, arena, stream, lm_dev).ok());

    const std::uint32_t seq_lens[2] = {64u, 192u};
    for (std::uint32_t seq_len : seq_lens) {
        const auto hidden_host = fill_pattern(static_cast<std::size_t>(seq_len) * e, 0.8f, 1000u + seq_len);
        const ClefDecideRequest req = build_request(seq_len, vocab);

        auto cpu_res = clef_head_forward_cpu(host_w, hidden_host.data(), seq_len, lm_host.data(), vocab, req, false);
        CHECK(cpu_res.ok());

        shelf::gpu::Tensor raw_dev;
        CHECK(upload_bf16(hidden_host, {seq_len, e}, arena, stream, raw_dev).ok());
        CHECK(exec.normalize_hidden_chunk(raw_dev.data<shelf::bf16_t>(), 0u, seq_len, stream).ok());

        double head_ms = 0.0;
        auto gpu_res = exec.forward_normalized(seq_len, req, lm_dev.data<shelf::bf16_t>(), vocab, stream, &head_ms);
        CHECK(gpu_res.ok());

        const ParitySummary ps = compare_logits(cpu_res.value(), gpu_res.value());
        std::printf("[real clef-2 seq=%u] max_abs=%.6f mean_abs=%.6f top1=%zu/%zu head_ms=%.3f\n",
                    seq_len, ps.max_abs, ps.mean_abs, ps.top1_match, ps.total_q, head_ms);
        for (const auto& row : gpu_res.value()) {
            for (float v : row) CHECK(std::isfinite(v));
        }
        CHECK(ps.max_abs < 0.05f);
        CHECK(ps.top1_match == ps.total_q);
    }
    return 0;
}

}

int main() {
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }
    int rc = test_synthetic_gpu_parity_and_cache(stream);
    if (rc == 0) {
        rc = test_real_clef2_weights_if_present(stream);
    }
    (void)hipStreamDestroy(stream);
    return rc;
}
