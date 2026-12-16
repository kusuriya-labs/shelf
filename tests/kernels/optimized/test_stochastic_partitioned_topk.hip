#include <shelf/kernels/optimized/radix_topn.h>
#include <shelf/kernels/optimized/stochastic_sampling.h>
#include <shelf/core/gpu/cleanup.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using ::shelf::runtime::DeviceSamplingParams;

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) ++g_fail;
    std::printf("  [%-58s] %s\n", msg, cond ? "PASS" : "FAIL");
}

DeviceSamplingParams mk(uint8_t mode, float temperature, float top_p, uint32_t top_k,
                        uint64_t seed, uint64_t index, float min_p = 0.0f,
                        bool pre_filter_gumbel = false) {
    DeviceSamplingParams p{};
    p.mode = mode;
    p.temperature = temperature;
    p.top_p = top_p;
    p.min_p = min_p;
    p.top_k = top_k;
    p.seed = seed;
    p.sample_index = index;
    p.reserved[0] = ::shelf::kernel::kSamplingTopKPathFlag |
                    (pre_filter_gumbel ? ::shelf::kernel::kSamplingPreFilterGumbelFlag : 0u);
    return p;
}

struct RunOut {
    std::vector<int32_t> tokens;
    std::vector<uint32_t> active;
    std::vector<int32_t> top_ids;
    std::vector<float> top_logits;
    uint32_t error_word = 0;
};

bool run_both_and_compare(
    const std::vector<float>& logits,
    uint32_t vocab,
    uint32_t row_stride,
    uint32_t rows,
    const std::vector<DeviceSamplingParams>& params,
    uint32_t top_k,
    RunOut& fast_out,
    RunOut& radix_out,
    bool compare_topk = true, bool compare_single = false) {
    if (params.size() != rows) return false;
    if (logits.size() != static_cast<std::size_t>(rows) * row_stride) return false;
    if (top_k == 0u || top_k > ::shelf::kernel::kStochasticPartitionedTopKMaxK) return false;

    const uint32_t radix_parts = ::shelf::kernel::dflash2_radix_default_partitions(vocab);
    const std::size_t radix_scratch_bytes =
        ::shelf::kernel::dflash2_radix_topn_scratch_bytes(rows, radix_parts, vocab);
    const std::size_t fast_scratch_bytes =
        ::shelf::kernel::stochastic_partitioned_topk_min_scratch_bytes(rows, vocab);

    float* d_logits = nullptr;
    DeviceSamplingParams* d_params = nullptr;
    int32_t* d_tokens_fast = nullptr;
    int32_t* d_tokens_radix = nullptr;
    uint32_t* d_err_fast = nullptr;
    uint32_t* d_err_radix = nullptr;
    uint32_t* d_active_fast = nullptr;
    uint32_t* d_active_radix = nullptr;
    int32_t* d_ids_fast = nullptr;
    float* d_vals_fast = nullptr;
    int32_t* d_ids_radix = nullptr;
    float* d_vals_radix = nullptr;
    void* d_scratch_fast = nullptr;
    void* d_scratch_radix = nullptr;

    const std::size_t topk_elems = static_cast<std::size_t>(rows) * top_k;
    bool ok = hipMalloc(&d_logits, sizeof(float) * logits.size()) == hipSuccess &&
              hipMalloc(&d_params, sizeof(DeviceSamplingParams) * rows) == hipSuccess &&
              hipMalloc(&d_tokens_fast, sizeof(int32_t) * rows) == hipSuccess &&
              hipMalloc(&d_tokens_radix, sizeof(int32_t) * rows) == hipSuccess &&
              hipMalloc(&d_err_fast, sizeof(uint32_t)) == hipSuccess &&
              hipMalloc(&d_err_radix, sizeof(uint32_t)) == hipSuccess &&
              hipMalloc(&d_active_fast, sizeof(uint32_t) * rows) == hipSuccess &&
              hipMalloc(&d_active_radix, sizeof(uint32_t) * rows) == hipSuccess &&
              hipMalloc(&d_ids_fast, sizeof(int32_t) * topk_elems) == hipSuccess &&
              hipMalloc(&d_vals_fast, sizeof(float) * topk_elems) == hipSuccess &&
              hipMalloc(&d_ids_radix, sizeof(int32_t) * topk_elems) == hipSuccess &&
              hipMalloc(&d_vals_radix, sizeof(float) * topk_elems) == hipSuccess &&
              hipMalloc(&d_scratch_fast, fast_scratch_bytes) == hipSuccess &&
              hipMalloc(&d_scratch_radix, radix_scratch_bytes) == hipSuccess;

    if (ok) {
        ok = hipMemcpy(d_logits, logits.data(), sizeof(float) * logits.size(),
                       hipMemcpyHostToDevice) == hipSuccess &&
             hipMemcpy(d_params, params.data(), sizeof(DeviceSamplingParams) * rows,
                       hipMemcpyHostToDevice) == hipSuccess &&
             hipMemset(d_err_fast, 0, sizeof(uint32_t)) == hipSuccess &&
             hipMemset(d_err_radix, 0, sizeof(uint32_t)) == hipSuccess &&
             hipMemset(d_active_fast, 0, sizeof(uint32_t) * rows) == hipSuccess &&
             hipMemset(d_active_radix, 0, sizeof(uint32_t) * rows) == hipSuccess;
    }

    if (ok) {
        ::shelf::kernel::StochasticPartitionedTopKArgs pargs;
        pargs.logits = d_logits;
        pargs.sampling = d_params;
        pargs.sampled_tokens = d_tokens_fast;
        pargs.outputs = rows;
        pargs.vocab_size = vocab;
        pargs.logits_row_stride = row_stride;
        pargs.top_k = top_k;
        pargs.scratch = d_scratch_fast;
        pargs.scratch_bytes = fast_scratch_bytes;
        pargs.error_word = d_err_fast;
        pargs.active_count_out = d_active_fast;
        pargs.top_ids_out = d_ids_fast;
        pargs.top_logits_out = d_vals_fast;
        ok = ::shelf::kernel::launch_stochastic_partitioned_topk_sampling_f32(
                 pargs, nullptr) == hipSuccess;
    }

    if (ok) {
        ok = ::shelf::kernel::launch_dflash2_radix_topn(
                 d_logits, rows, vocab, row_stride, top_k, d_ids_radix, d_vals_radix,
                 radix_parts, d_scratch_radix, radix_scratch_bytes, nullptr) == hipSuccess;
    }
    if (ok) {
        ::shelf::kernel::StochasticTopKSamplingArgs targs;
        targs.logits = d_logits;
        targs.sampling = d_params;
        targs.sampled_tokens = d_tokens_radix;
        targs.top_ids = d_ids_radix;
        targs.top_logits = d_vals_radix;
        targs.outputs = rows;
        targs.vocab_size = vocab;
        targs.logits_row_stride = row_stride;
        targs.top_k = top_k;
        targs.error_word = d_err_radix;
        targs.active_count_out = d_active_radix;
        ok = ::shelf::kernel::launch_stochastic_topk_sampling_f32(targs, nullptr) == hipSuccess &&
             hipDeviceSynchronize() == hipSuccess;
    }

    if (ok) {
        fast_out.tokens.resize(rows);
        radix_out.tokens.resize(rows);
        fast_out.active.resize(rows);
        radix_out.active.resize(rows);
        fast_out.top_ids.resize(topk_elems);
        radix_out.top_ids.resize(topk_elems);
        fast_out.top_logits.resize(topk_elems);
        radix_out.top_logits.resize(topk_elems);

        ok = hipMemcpy(fast_out.tokens.data(), d_tokens_fast, sizeof(int32_t) * rows,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(radix_out.tokens.data(), d_tokens_radix, sizeof(int32_t) * rows,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(&fast_out.error_word, d_err_fast, sizeof(uint32_t),
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(&radix_out.error_word, d_err_radix, sizeof(uint32_t),
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(fast_out.active.data(), d_active_fast, sizeof(uint32_t) * rows,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(radix_out.active.data(), d_active_radix, sizeof(uint32_t) * rows,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(fast_out.top_ids.data(), d_ids_fast, sizeof(int32_t) * topk_elems,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(radix_out.top_ids.data(), d_ids_radix, sizeof(int32_t) * topk_elems,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(fast_out.top_logits.data(), d_vals_fast, sizeof(float) * topk_elems,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(radix_out.top_logits.data(), d_vals_radix, sizeof(float) * topk_elems,
                       hipMemcpyDeviceToHost) == hipSuccess;
    }

    if (ok && compare_single) {
        ::shelf::kernel::StochasticSamplingF32Args args{};
        args.logits = d_logits;
        args.sampling = d_params;
        args.sampled_tokens = d_tokens_fast;
        args.outputs = rows;
        args.vocab_size = vocab;
        args.logits_row_stride = row_stride;
        args.error_word = d_err_fast;
        std::vector<int32_t> single(rows);
        uint32_t error = 0u;
        ok = ::shelf::kernel::launch_stochastic_sampling_f32_singleblock(args, nullptr) == hipSuccess &&
             hipMemcpy(single.data(), d_tokens_fast, sizeof(int32_t) * rows,
                       hipMemcpyDeviceToHost) == hipSuccess &&
             hipMemcpy(&error, d_err_fast, sizeof(error), hipMemcpyDeviceToHost) == hipSuccess &&
             error == 0u && single == fast_out.tokens;
    }

    for (void* p : {reinterpret_cast<void*>(d_logits), reinterpret_cast<void*>(d_params),
                    reinterpret_cast<void*>(d_tokens_fast), reinterpret_cast<void*>(d_tokens_radix),
                    reinterpret_cast<void*>(d_err_fast), reinterpret_cast<void*>(d_err_radix),
                    reinterpret_cast<void*>(d_active_fast), reinterpret_cast<void*>(d_active_radix),
                    reinterpret_cast<void*>(d_ids_fast), reinterpret_cast<void*>(d_vals_fast),
                    reinterpret_cast<void*>(d_ids_radix), reinterpret_cast<void*>(d_vals_radix),
                    d_scratch_fast, d_scratch_radix}) {
        if (p) shelf::gpu::discard_cleanup_result(hipFree(p));
    }

    if (!ok) return false;
    if (fast_out.error_word != radix_out.error_word) return false;
    if (fast_out.tokens != radix_out.tokens) return false;
    if (fast_out.active != radix_out.active) return false;
    if (compare_topk) {
        if (fast_out.top_ids != radix_out.top_ids) return false;
        for (std::size_t i = 0; i < topk_elems; ++i) {
            const float a = fast_out.top_logits[i];
            const float b = radix_out.top_logits[i];
            if (a != b) return false;
        }
    }
    return true;
}

std::vector<float> make_synth_rows(uint32_t rows, uint32_t vocab, uint32_t stride, uint32_t seed) {
    std::vector<float> out(static_cast<std::size_t>(rows) * stride, -1000.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        float* row = out.data() + static_cast<std::size_t>(r) * stride;
        for (uint32_t v = 0; v < vocab; ++v) {
            uint32_t h = v * 2654435761u ^ (r * 2246822519u) ^ (seed * 3266489917u);
            h ^= h >> 15;
            h *= 2246822519u;
            h ^= h >> 13;
            row[v] = static_cast<float>(static_cast<int32_t>(h % 4001u) - 2000) * 0.01f;
        }
        for (uint32_t s = 0; s < 32u && s < vocab; ++s) {
            const uint32_t idx = ((s * 7919u) + r * 313u + seed * 17u) % vocab;
            row[idx] = 15.0f + static_cast<float>(s % 13u) * 0.25f;
        }
    }
    return out;
}

void cpu_reference_topk(const float* row, uint32_t vocab, uint32_t k,
                        std::vector<int32_t>& ids, std::vector<float>& vals) {
    std::vector<int32_t> order;
    order.reserve(vocab);
    for (uint32_t i = 0; i < vocab; ++i) {
        if (row[i] == -std::numeric_limits<float>::infinity() || std::isnan(row[i])) continue;
        order.push_back(static_cast<int32_t>(i));
    }
    std::stable_sort(order.begin(), order.end(), [row](int32_t a, int32_t b) {
        const float va = row[static_cast<std::size_t>(a)];
        const float vb = row[static_cast<std::size_t>(b)];
        if (va != vb) return va > vb;
        return a < b;
    });
    ids.assign(k, 0);
    vals.assign(k, -std::numeric_limits<float>::infinity());
    const uint32_t n = std::min<uint32_t>(k, static_cast<uint32_t>(order.size()));
    for (uint32_t i = 0; i < n; ++i) {
        ids[i] = order[i];
        vals[i] = row[static_cast<std::size_t>(order[i])];
    }
}

}

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;

    std::printf("1. Host partition/scratch helper checks\n");
    {
        const std::size_t min_bytes =
            ::shelf::kernel::stochastic_partitioned_topk_min_scratch_bytes(16u, 248320u);
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 1u, 20u, min_bytes) == 64u,
              "vocab=248320 rows=1 -> P=64");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 4u, 20u, min_bytes) == 32u,
              "vocab=248320 rows=4 -> P=32");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 12u, 20u, min_bytes) == 16u,
              "vocab=248320 rows=12 -> P=16");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 16u, 64u, min_bytes) == 16u,
              "vocab=248320 rows=16 K=64 -> P=16");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 1u, 0u, min_bytes) == 0u,
              "K=0 -> P=0 (fallback)");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 1u, 65u, min_bytes) == 0u,
              "K=65 -> P=0 (fallback to radix)");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(248320u, 1u, 20u, 64u) == 0u,
              "insufficient scratch -> P=0 (fallback)");
        check(::shelf::kernel::stochastic_partitioned_topk_partitions(64u, 1u, 16u, min_bytes) == 1u,
              "small vocab=64 -> P=1");
    }

    std::printf("2. Full vocab=248320 parity across K in {1,2,5,16,20,32,40,64} & COUPLING=0/1\n");
    {
        const uint32_t vocab = 248320u;
        const std::vector<float> rows1 = make_synth_rows(1u, vocab, vocab, 11u);
        for (uint32_t k : {1u, 2u, 5u, 16u, 20u, 32u, 40u, 64u}) {
            for (bool gumbel : {false, true}) {
                std::vector<DeviceSamplingParams> params = {
                    mk(2u, 0.6f, 0.95f, k, 424242ull, 7ull, 0.02f, gumbel)};
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    rows1, vocab, vocab, 1u, params, k, fast_out, radix_out);
                std::vector<int32_t> cpu_ids;
                std::vector<float> cpu_vals;
                cpu_reference_topk(rows1.data(), vocab, k, cpu_ids, cpu_vals);
                const bool cpu_ok = ok && (fast_out.top_ids == cpu_ids) &&
                                    (fast_out.top_logits == cpu_vals) &&
                                    (fast_out.error_word == 0u);
                char label[96];
                std::snprintf(label, sizeof(label),
                              "vocab=248320 rows=1 K=%u gumbel=%d exact radix+CPU", k, (int)gumbel);
                check(cpu_ok, label);
            }
        }
    }

    std::printf("3. Multi-row parity: rows in {1,2,4,12,16} x K in {20,32,64} on vocab=248320\n");
    {
        const uint32_t vocab = 248320u;
        for (uint32_t rows : {2u, 4u, 12u, 16u}) {
            const std::vector<float> mat = make_synth_rows(rows, vocab, vocab, 100u + rows);
            for (uint32_t k : {20u, 32u, 64u}) {
                std::vector<DeviceSamplingParams> params(rows);
                for (uint32_t r = 0; r < rows; ++r) {
                    params[r] = mk(2u, 0.6f, 0.95f, k, 12345ull + r, r * 3u,
                                   (r % 2u == 0u) ? 0.0f : 0.05f, (r % 2u) != 0u);
                }
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    mat, vocab, vocab, rows, params, k, fast_out, radix_out);
                char label[96];
                std::snprintf(label, sizeof(label),
                              "vocab=248320 rows=%u K=%u exact radix parity", rows, k);
                check(ok && fast_out.error_word == 0u, label);
            }
        }
    }

    std::printf("4. Small, non-aligned vocabs, and row_stride > vocab\n");
    {
        struct Shape {
            uint32_t vocab;
            uint32_t stride;
            uint32_t rows;
            uint32_t k;
        };
        const Shape shapes[] = {
            {4u, 4u, 2u, 8u},
            {8u, 16u, 3u, 8u},
            {64u, 80u, 4u, 20u},
            {128u, 128u, 2u, 64u},
            {1003u, 1056u, 4u, 20u},
            {1003u, 1056u, 4u, 40u},
            {4099u, 4128u, 3u, 32u},
            {4099u, 4128u, 3u, 64u},
            {248317u, 248320u, 2u, 20u},
            {248317u, 248320u, 2u, 40u},
        };
        for (const Shape& s : shapes) {
            const std::vector<float> mat = make_synth_rows(s.rows, s.vocab, s.stride, s.vocab);
            std::vector<DeviceSamplingParams> params(s.rows);
            for (uint32_t r = 0; r < s.rows; ++r) {
                params[r] = mk(2u, 0.7f, 0.9f, s.k, 999ull, r, 0.0f, true);
            }
            RunOut fast_out, radix_out;
            const bool ok = run_both_and_compare(
                mat, s.vocab, s.stride, s.rows, params, s.k, fast_out, radix_out);
            char label[96];
            std::snprintf(label, sizeof(label),
                          "vocab=%u stride=%u rows=%u K=%u exact parity",
                          s.vocab, s.stride, s.rows, s.k);
            check(ok && fast_out.error_word == 0u, label);
        }
    }

    std::printf("5. Ties, adversarial patterns (-0/+0, monotonic, stride-256)\n");
    {
        const uint32_t vocab = 248320u;
        {
            std::vector<float> row(vocab, 3.25f);
            for (uint32_t k : {1u, 20u, 32u, 64u}) {
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    row, vocab, vocab, 1u, {mk(2u, 0.8f, 0.95f, k, 77ull, 0u, 0.0f, true)},
                    k, fast_out, radix_out);
                bool ids_0_to_k = ok;
                for (uint32_t i = 0; i < k && ids_0_to_k; ++i) {
                    if (fast_out.top_ids[i] != static_cast<int32_t>(i)) ids_0_to_k = false;
                }
                char label[96];
                std::snprintf(label, sizeof(label), "all-equal 248320 K=%u picks IDs 0..K-1", k);
                check(ids_0_to_k, label);
            }
        }
        {
            std::vector<float> row(1024u, -1.0f);
            for (uint32_t i = 0; i < 128u; ++i) {
                row[i * 7u] = (i % 2u == 0u) ? -0.0f : +0.0f;
            }
            for (uint32_t k : {20u, 40u}) {
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    row, 1024u, 1024u, 1u, {mk(2u, 1.0f, 1.0f, k, 55ull, 0u, 0.0f, true)},
                    k, fast_out, radix_out);
                char label[96];
                std::snprintf(label, sizeof(label), "-0.0f vs +0.0f tie-break K=%u", k);
                check(ok && fast_out.error_word == 0u, label);
            }
        }
        {
            std::vector<float> row(vocab);
            for (uint32_t i = 0; i < vocab; ++i) {
                row[i] = static_cast<float>(i) * 0.0001f;
            }
            for (uint32_t k : {20u, 64u}) {
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    row, vocab, vocab, 1u, {mk(2u, 0.6f, 0.95f, k, 88ull, 1u, 0.0f, true)},
                    k, fast_out, radix_out);
                char label[96];
                std::snprintf(label, sizeof(label), "monotonic ascending 248320 K=%u", k);
                check(ok && fast_out.error_word == 0u, label);
            }
        }
        {
            std::vector<float> row(vocab, -5.0f);
            for (uint32_t s = 0; s < 80u; ++s) {
                row[s * 256u] = 10.0f + static_cast<float>(s) * 0.1f;
            }
            for (uint32_t k : {20u, 64u}) {
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    row, vocab, vocab, 1u, {mk(2u, 0.6f, 0.95f, k, 99ull, 2u, 0.0f, false)},
                    k, fast_out, radix_out);
                char label[96];
                std::snprintf(label, sizeof(label), "stride-256 single-lane spikes K=%u", k);
                check(ok && fast_out.error_word == 0u, label);
            }
        }
    }

    std::printf("6. Special values (-Inf partial/all, +Inf, tail NaN, Greedy/None modes)\n");
    {
        const uint32_t vocab = 248320u;
        {
            std::vector<float> row(vocab, -std::numeric_limits<float>::infinity());
            row[17] = 2.0f;
            row[123456] = 4.0f;
            row[248319] = 3.0f;
            for (uint32_t k : {20u, 40u}) {
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    row, vocab, vocab, 1u, {mk(2u, 0.6f, 0.95f, k, 123ull, 0u, 0.0f, true)},
                    k, fast_out, radix_out);
                char label[96];
                std::snprintf(label, sizeof(label), "partial -Inf (3 finite) K=%u", k);
                check(ok && fast_out.error_word == 0u, label);
            }
        }
        {
            std::vector<float> row(vocab, -std::numeric_limits<float>::infinity());
            RunOut fast_out, radix_out;
            const bool ok = run_both_and_compare(
                row, vocab, vocab, 1u, {mk(2u, 0.6f, 0.95f, 20u, 1ull, 0u, 0.0f, true)},
                20u, fast_out, radix_out);
            check(ok && fast_out.error_word == 4u && fast_out.tokens[0] == -1,
                  "all -Inf -> DISPATCH_FAILED & token=-1");
        }
        {
            std::vector<float> row(vocab, 0.0f);
            row[200000] = std::numeric_limits<float>::infinity();
            RunOut fast_out, radix_out;
            const bool ok = run_both_and_compare(
                row, vocab, vocab, 1u, {mk(2u, 0.6f, 0.95f, 20u, 1ull, 0u, 0.0f, true)},
                20u, fast_out, radix_out);
            check(ok && fast_out.error_word == 4u && fast_out.tokens[0] == -1,
                  "single +Inf -> DISPATCH_FAILED & token=-1");
        }
        {
            std::vector<float> row = make_synth_rows(1u, vocab, vocab, 333u);
            row[vocab - 1u] = std::numeric_limits<float>::quiet_NaN();
            for (uint32_t k : {20u, 64u}) {
                RunOut fast_out, radix_out;
                const bool ok = run_both_and_compare(
                    row, vocab, vocab, 1u, {mk(2u, 0.6f, 0.95f, k, 1ull, 0u, 0.0f, true)},
                    k, fast_out, radix_out, false);
                char label[96];
                std::snprintf(label, sizeof(label), "tail NaN outside top-K (K=%u) -> DISPATCH_FAILED", k);
                check(ok && fast_out.error_word == 4u && fast_out.tokens[0] == -1, label);
            }
        }
        {
            std::vector<float> rows = make_synth_rows(2u, 1024u, 1024u, 777u);
            std::vector<DeviceSamplingParams> params = {
                mk(1u, 0.0f, 1.0f, 20u, 0ull, 0u, 0.0f, false),
                mk(0u, 0.0f, 1.0f, 20u, 0ull, 0u, 0.0f, false),
            };
            RunOut fast_out, radix_out;
            const bool ok = run_both_and_compare(
                rows, 1024u, 1024u, 2u, params, 20u, fast_out, radix_out, false);
            check(ok && fast_out.error_word == 0u && fast_out.tokens[1] == -1,
                  "Greedy + None modes match radix exactly");
        }
    }

    {
        using namespace ::shelf::kernel;
        const auto full = stochastic_partitioned_topk_min_scratch_bytes(64u, 248320u);
        const auto one = stochastic_partitioned_topk_scratch_bytes(64u, 1u, 64u);
        check(full == 133120u &&
              stochastic_partitioned_topk_partitions(248320u, 64u, 64u, full) == 4u &&
              stochastic_partitioned_topk_partitions(248320u, 64u, 64u, full - 1u) == 2u &&
              stochastic_partitioned_topk_partitions(248320u, 64u, 64u, one) == 1u &&
              stochastic_partitioned_topk_partitions(248320u, 64u, 64u, one - 1u) == 0u,
              "64 rows, K=64 exact scratch limits");
        for (uint32_t k = 1u; k <= 64u; ++k) {
            const uint32_t rows = k;
            const uint32_t vocab = 4103u;
            const uint32_t stride = 4128u;
            auto matrix = make_synth_rows(rows, vocab, stride, k);
            std::vector<DeviceSamplingParams> params(rows);
            for (uint32_t r = 0u; r < rows; ++r) {
                params[r] = mk(2u, 0.6f, 0.95f, k, 333u, r, 0.01f, true);
            }
            RunOut fast, radix;
            const bool ok = run_both_and_compare(
                matrix, vocab, stride, rows, params, k, fast, radix);
            char label[80];
            std::snprintf(label, sizeof(label), "unaligned vocab, rows=K=%u", k);
            check(ok && fast.error_word == 0u, label);
        }
        constexpr uint32_t rows = 64u;
        std::vector<DeviceSamplingParams> params(rows);
        std::vector<float> matrix(rows * 4u);
        for (uint32_t r = 0u; r < rows; ++r) {
            params[r] = mk(2u, 1.0f, 0.95f, 2u, 55u, r, 0.0f, true);
            matrix[4u * r] = 0.1f;
            matrix[4u * r + 1u] = -0.0f;
            matrix[4u * r + 2u] = 0.0f;
            matrix[4u * r + 3u] = -1.0e30f;
        }
        RunOut fast, radix;
        check(run_both_and_compare(matrix, 4u, 4u, rows, params, 2u, fast, radix, true, true) &&
              std::find(fast.tokens.begin(), fast.tokens.end(), 1) != fast.tokens.end(),
              "single block includes the last top-p candidate at the K boundary");
        for (auto& param : params) param.top_k = 4u;
        check(run_both_and_compare(matrix, 4u, 4u, rows, params, 4u, fast, radix, true, true),
              "single block wide dynamic range and signed-zero tie");
        for (auto& param : params) {
            param.top_k = 64u;
            param.top_p = 1.0f;
        }
        matrix.assign(rows * 4u, -INFINITY);
        for (uint32_t r = 0u; r < rows; ++r) matrix[4u * r + 1u] = 0.0f;
        check(run_both_and_compare(matrix, 4u, 4u, rows, params, 64u, fast, radix, true, true) &&
              fast.active == std::vector<uint32_t>(rows, 1u),
              "K exceeds vocab, padding and masked logits are inactive");
    }

    std::printf("7. c=4 multi-lane x 2-depth coupling alignment and mixed-batch isolation\n");
    {
        constexpr uint32_t kLanes = 4u;
        constexpr uint32_t kDrafts = 2u;
        constexpr uint32_t kVerifyPerLane = kDrafts + 1u;
        constexpr uint32_t kTopK = 20u;
        constexpr uint32_t kVocab = 248320u;
        const std::array<uint64_t, kLanes> seeds{301ull, 302ull, 303ull, 304ull};
        const std::array<uint64_t, kLanes> base_idx{1ull, 7ull, 15ull, 29ull};
        const std::array<uint32_t, kLanes> draft_order{2u, 0u, 3u, 1u};

        std::vector<float> target_logits =
            make_synth_rows(kLanes * kVerifyPerLane, kVocab, kVocab, 901u);
        std::vector<DeviceSamplingParams> target_params(kLanes * kVerifyPerLane);
        for (uint32_t lane = 0u; lane < kLanes; ++lane) {
            for (uint32_t j = 0u; j < kVerifyPerLane; ++j) {
                target_params[lane * kVerifyPerLane + j] =
                    mk(2u, 0.6f, 0.95f, kTopK, seeds[lane], base_idx[lane] + j, 0.0f, true);
            }
        }
        RunOut target_fast, target_radix;
        const bool target_ok = run_both_and_compare(
            target_logits, kVocab, kVocab, kLanes * kVerifyPerLane, target_params,
            kTopK, target_fast, target_radix);
        check(target_ok && target_fast.error_word == 0u,
              "c=4 target verify 12 rows match radix exactly");

        uint32_t total_accepted = 0u;
        for (uint32_t depth = 0u; depth < kDrafts; ++depth) {
            std::vector<float> draft_logits(kLanes * kVocab);
            std::vector<DeviceSamplingParams> draft_params(kLanes);
            for (uint32_t b = 0u; b < kLanes; ++b) {
                const uint32_t lane = draft_order[b];
                const std::size_t src_off =
                    static_cast<std::size_t>(lane * kVerifyPerLane + depth) * kVocab;
                const std::size_t dst_off = static_cast<std::size_t>(b) * kVocab;
                std::copy_n(target_logits.data() + src_off, kVocab, draft_logits.data() + dst_off);
                draft_params[b] =
                    mk(2u, 0.6f, 0.95f, kTopK, seeds[lane], base_idx[lane] + depth, 0.0f, true);
            }
            RunOut draft_fast, draft_radix;
            const bool draft_ok = run_both_and_compare(
                draft_logits, kVocab, kVocab, kLanes, draft_params,
                kTopK, draft_fast, draft_radix);
            check(draft_ok && draft_fast.error_word == 0u,
                  depth == 0u ? "c=4 draft depth 0 shuffled order matches radix"
                              : "c=4 draft depth 1 shuffled order matches radix");
            for (uint32_t b = 0u; b < kLanes; ++b) {
                const uint32_t lane = draft_order[b];
                if (draft_fast.tokens[b] == target_fast.tokens[lane * kVerifyPerLane + depth]) {
                    ++total_accepted;
                }
            }
        }
        check(total_accepted == kLanes * kDrafts,
              "c=4 shuffled drafter x target verify achieves 8/8 (100%) coupled acceptance");

        constexpr uint32_t kMixVocab = 4096u;
        std::vector<float> mix_logits = make_synth_rows(3u, kMixVocab, kMixVocab, 777u);
        mix_logits[2u * kMixVocab + 1234u] = 42.0f;
        std::vector<DeviceSamplingParams> mix_params{
            mk(2u, 0.6f, 0.95f, 20u, 301ull, 0u, 0.0f, false),
            mk(2u, 0.6f, 0.95f, 0u, 302ull, 0u, 0.0f, false),
            mk(1u, 0.0f, 1.0f, 0u, 0ull, 0u, 0.0f, false),
        };
        for (auto& p : mix_params) p.reserved[0] = 0u;
        float* d_logits = nullptr;
        DeviceSamplingParams* d_params = nullptr;
        int32_t* d_out = nullptr;
        uint32_t* d_err = nullptr;
        std::array<int32_t, 3> mix_toks{-1, -1, -1};
        uint32_t mix_err = 0u;
        ::shelf::kernel::StochasticSamplingF32Args sargs{};
        bool mix_ok =
            hipMalloc(&d_logits, mix_logits.size() * sizeof(float)) == hipSuccess &&
            hipMalloc(&d_params, mix_params.size() * sizeof(DeviceSamplingParams)) == hipSuccess &&
            hipMalloc(&d_out, 3u * sizeof(int32_t)) == hipSuccess &&
            hipMalloc(&d_err, sizeof(uint32_t)) == hipSuccess;
        if (mix_ok) {
            sargs.logits = d_logits;
            sargs.sampling = d_params;
            sargs.sampled_tokens = d_out;
            sargs.outputs = 3u;
            sargs.vocab_size = kMixVocab;
            sargs.logits_row_stride = kMixVocab;
            sargs.error_word = d_err;
            mix_ok =
                hipMemcpy(d_logits, mix_logits.data(), mix_logits.size() * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess &&
                hipMemcpy(d_params, mix_params.data(),
                          mix_params.size() * sizeof(DeviceSamplingParams),
                          hipMemcpyHostToDevice) == hipSuccess &&
                hipMemset(d_err, 0, sizeof(uint32_t)) == hipSuccess &&
                ::shelf::kernel::launch_stochastic_sampling_f32_singleblock(sargs, nullptr) ==
                    hipSuccess &&
                hipDeviceSynchronize() == hipSuccess &&
                hipMemcpy(mix_toks.data(), d_out, 3u * sizeof(int32_t),
                          hipMemcpyDeviceToHost) == hipSuccess &&
                hipMemcpy(&mix_err, d_err, sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess;
        }
        if (d_logits != nullptr) ::shelf::gpu::discard_cleanup_result(hipFree(d_logits));
        if (d_params != nullptr) ::shelf::gpu::discard_cleanup_result(hipFree(d_params));
        if (d_out != nullptr) ::shelf::gpu::discard_cleanup_result(hipFree(d_out));
        if (d_err != nullptr) ::shelf::gpu::discard_cleanup_result(hipFree(d_err));
        check(mix_ok && mix_err == 0u && mix_toks[0] >= 0 && mix_toks[1] >= 0 &&
                  mix_toks[2] == 1234,
              "mixed K=20+K=0+Greedy singleblock (auto OFF) preserves exact Greedy argmax");
    }
    std::printf("%s: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
