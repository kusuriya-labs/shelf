#include <shelf/kernels/optimized/embedding.h>
#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/types.h>
#include <shelf/runtime/program/device_program.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using V = ::shelf::runtime::DeviceValueBinding;
using P = ::shelf::runtime::DeviceProgramView;
using B = ::shelf::runtime::DispatchBinding;
using W = ::shelf::runtime::WeightSlot;

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

uint32_t h32(uint64_t x) {    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (uint32_t)x;
}

struct Buf {
    void* dev = nullptr;
    size_t bytes = 0;
    ~Buf() {
        if (dev) shelf::gpu::discard_cleanup_result(hipFree(dev));
    }
    bool alloc(size_t b) {
        bytes = b;
        return hipMalloc(&dev, b) == hipSuccess;
    }
};

struct Case {
    const char* name;
    uint32_t vocab;
    uint32_t hidden;
    uint32_t rows;
    uint32_t out_stride;
    std::vector<int32_t> tokens;
    bool invalid;
    bool check_weight;
};

size_t cmp_bits(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t mm = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) ++mm;
    return (a.size() != b.size()) ? (mm + 1) : mm;
}

std::vector<uint16_t> read_u16(const Buf& b, size_t n) {
    std::vector<uint16_t> v(n);
    if (hipMemcpy(v.data(), b.dev, n * 2, hipMemcpyDeviceToHost) != hipSuccess)
        return {};
    return v;
}

std::vector<uint16_t> gather_u16(const Buf& b, uint32_t rows, uint32_t f, uint32_t os) {
    std::vector<uint16_t> t(b.bytes / 2);
    if (hipMemcpy(t.data(), b.dev, b.bytes, hipMemcpyDeviceToHost) != hipSuccess)
        return {};
    std::vector<uint16_t> out((size_t)rows * f);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t h = 0; h < f; ++h)
            out[(size_t)r * f + h] = t[(size_t)r * os + h];
    return out;
}

bool read_bytes(const Buf& b, size_t n, std::vector<uint8_t>& out) {
    out.assign(n, 0);
    return hipMemcpy(out.data(), b.dev, n, hipMemcpyDeviceToHost) == hipSuccess;
}

bool run_correctness(const W& ws, const Buf& toks, const std::vector<int32_t>& htok,
                     const Buf& out, uint32_t rows, uint32_t hidden, uint32_t out_stride,
                     P& p, V* vals_dev, Buf& vals_buf, ::shelf::runtime::DeviceBatchContext* bc_dev,
                     W* wslot_dev, float* scratch, uint32_t* err) {
    W w = ws;
    if (hipMemcpy(wslot_dev, &w, sizeof(W), hipMemcpyHostToDevice) != hipSuccess) return false;
    V vals[1];
    vals[0] = {};
    vals[0].logical_value = 1;
    vals[0].storage = ::shelf::runtime::ValueStorage::WORKSPACE;
    vals[0].dtype = ::shelf::runtime::ValueDType::BF16;
    vals[0].row_domain = ::shelf::runtime::ValueRowDomain::TOKEN_ROWS;
    vals[0].slot = 0;
    vals[0].feature_count = hidden;
    vals[0].row_stride = out_stride;
    vals[0].offset = (uint64_t)(uintptr_t)out.dev;
    vals[0].bytes = 0;
    if (vals_buf.bytes < sizeof(V)) {
        if (!vals_buf.alloc(sizeof(V))) return false;
    }
    if (hipMemcpy(vals_dev, vals, sizeof(V), hipMemcpyHostToDevice) != hipSuccess) return false;
    p.values = (const V*)vals_dev;
    p.value_count = 1;
    p.workspace_base = 0;
    p.weight_table = wslot_dev;
    p.weight_slot_count = 1;
    B b{};
    b.kernel_id = ::shelf::runtime::KernelId::EMBEDDING_LOOKUP;
    b.input_slots[0] = 0;
    b.output_slots[0] = 1;
    b.input_count = 1;
    b.output_count = 1;
    b.weight_index = 0;
    (void)toks;
    (void)htok;
    shelf::gpu::discard_cleanup_result(hipMemsetAsync(err, 0, sizeof(uint32_t), nullptr));
    ::shelf::kernel::ModelDispatchStateView sv{};
    auto st = shelf::kernel::launch_model_dispatch_correctness(
        p, b, bc_dev, sv, scratch, err, nullptr);
    if (!st.ok()) return false;
    uint32_t e = 0;
    if (hipMemcpy(&e, err, 4, hipMemcpyDeviceToHost) != hipSuccess) return false;
    return e == 0u;
}

bool build_batchctx(::shelf::runtime::DeviceBatchContext* bc_dev, uint32_t rows,
                    const void* tokens_dev) {
    ::shelf::runtime::DeviceBatchContext h{};
    h.actual_rows = rows;
    h.num_requests = 0;
    h.token_ids = (const int32_t*)tokens_dev;
    return hipMemcpy(bc_dev, &h, sizeof(h), hipMemcpyHostToDevice) == hipSuccess;
}

bool run_case(const Case& c, size_t* mm_out) {
    const uint32_t hidden = c.hidden;
    const uint32_t rows = c.rows;
    const uint32_t os = c.out_stride;
    const bool corr_valid = !c.invalid;

    Buf toks, table, out, bc, wslot, scratch, err, vals_buf;
    if (!toks.alloc((size_t)rows * 4) ||
        !out.alloc((size_t)rows * os * 2) ||
        !bc.alloc(sizeof(::shelf::runtime::DeviceBatchContext)) ||
        !wslot.alloc(sizeof(W)) ||
        !scratch.alloc((size_t)256 * 4096 * 4) ||
        !err.alloc(4) ||
        !vals_buf.alloc(sizeof(V))) {
        std::printf("  [%s] ALLOC FAIL\n", c.name);
        *mm_out = 1;
        return false;
    }
    if (hipMemcpy(toks.dev, c.tokens.data(), (size_t)rows * 4, hipMemcpyHostToDevice) != hipSuccess) {
        std::printf("  [%s] COPY FAIL\n", c.name);
        *mm_out = 1;
        return false;
    }
    if (!build_batchctx((::shelf::runtime::DeviceBatchContext*)bc.dev, rows, toks.dev)) {
        std::printf("  [%s] COPY FAIL\n", c.name);
        *mm_out = 1;
        return false;
    }
    shelf::gpu::discard_cleanup_result(hipMemsetAsync(out.dev, 0xAB, out.bytes, nullptr));
    shelf::gpu::discard_cleanup_result(hipMemsetAsync(err.dev, 0, 4, nullptr));

    // ---- weight data + CPU reference (packed: rows*hidden) ----
    std::vector<uint16_t> ref((size_t)rows * hidden);
    W ws{};
    ws.rows = c.vocab;
    ws.cols = hidden;
    std::vector<uint8_t> table_bytes;
    table_bytes.assign((size_t)c.vocab * hidden * 2, 0);
    for (uint32_t t = 0; t < c.vocab; ++t)
        for (uint32_t h = 0; h < hidden; ++h) {
            float v =
                (static_cast<int32_t>(h32((uint64_t)t * 2654435761u ^ (uint64_t)h) % 1001) -
                 500) /
                500.0f;
            uint16_t bits = bf16_bits(v);
            table_bytes[(size_t)t * hidden * 2 + h * 2] = bits & 0xFFu;
            table_bytes[(size_t)t * hidden * 2 + h * 2 + 1] = (bits >> 8) & 0xFFu;
        }
    size_t tbytes = table_bytes.size();
    if (!table.alloc(tbytes) ||
        hipMemcpy(table.dev, table_bytes.data(), tbytes, hipMemcpyHostToDevice) !=
            hipSuccess) {
        std::printf("  [%s] TBL FAIL\n", c.name);
        *mm_out = 1;
        return false;
    }
    for (uint32_t m = 0; m < rows; ++m)
        for (uint32_t h = 0; h < hidden; ++h)
            ref[(size_t)m * hidden + h] =
                (table_bytes[(size_t)c.tokens[m] * hidden * 2 + h * 2] |
                 (table_bytes[(size_t)c.tokens[m] * hidden * 2 + h * 2 + 1] << 8));
    ws.format = ::shelf::quantization::WeightFormat::Bf16;
    ws.payload.bf16.data = table.dev;

    // ---- correctness GPU (if applicable) ----
    std::vector<uint16_t> corr;
    if (corr_valid) {
        P p{};
        if (!run_correctness(ws, toks, c.tokens, out, rows, hidden, os, p,
                             (V*)vals_buf.dev, vals_buf,
                             (::shelf::runtime::DeviceBatchContext*)bc.dev, (W*)wslot.dev,
                             (float*)scratch.dev, (uint32_t*)err.dev)) {
            std::printf("  [%s] CORR RUN FAIL\n", c.name);
            *mm_out = 1;
            return false;
        }
        corr = gather_u16(out, rows, hidden, os);
        shelf::gpu::discard_cleanup_result(hipMemsetAsync(out.dev, 0xAB, out.bytes, nullptr));
    }

    // ---- optimized GPU ----
    bool ok = ::shelf::kernel::launch_embedding_bf16(
                  (::shelf::bf16_t*)table.dev, (const int32_t*)toks.dev,
                  (::shelf::bf16_t*)out.dev, rows, c.vocab, hidden, os,
                  (uint32_t*)err.dev, nullptr) == hipSuccess;
    if (!ok) {
        std::printf("  [%s] OPT LAUNCH FAIL\n", c.name);
        *mm_out = 1;
        return false;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        *mm_out = 1;
        return false;
    }
    std::vector<uint16_t> opt = gather_u16(out, rows, hidden, os);
    uint32_t ew = 0;
    if (hipMemcpy(&ew, err.dev, 4, hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("  [%s] READ FAIL\n", c.name);
        *mm_out = 1;
        return false;
    }

    size_t mm = 0;
    const bool expect_invalid = c.invalid;
    if (expect_invalid) {
        std::vector<uint8_t> ob;
        if (!read_bytes(out, (size_t)rows * os * 2, ob)) {
            std::printf("  [%s] READ FAIL\n", c.name);
            *mm_out = 1;
            return false;
        }
        for (uint32_t m = 0; m < rows; ++m) {
            const int32_t tk = c.tokens[m];
            if (tk >= 0 && (uint32_t)tk < c.vocab) continue;
            for (uint32_t h = 0; h < hidden; ++h)
                if (ob[(size_t)m * os * 2 + h * 2] != 0xABu ||
                    ob[(size_t)m * os * 2 + h * 2 + 1] != 0xABu)
                    ++mm;
        }
        if (ew != 3u) mm += 1000;
    } else {
        mm += cmp_bits(ref, opt);
        if (corr_valid) mm += cmp_bits(corr, opt);
    }

    // ---- weight read-only check ----
    if (c.check_weight) {
        std::vector<uint8_t> tb;
        if (!read_bytes(table, table_bytes.size(), tb)) {
            std::printf("  [%s] READ FAIL\n", c.name);
            *mm_out = 1;
            return false;
        }
        for (size_t i = 0; i < tb.size(); ++i)
            if (tb[i] != table_bytes[i]) mm += 5;
    }

    *mm_out = mm;
    const bool pass = (mm == 0);
    std::printf("  [%s] v=%u h=%u rows=%u os=%u ew=%u | mm=%zu %s\n", c.name,
                c.vocab, hidden, rows, os, ew, mm, pass ? "PASS" : "FAIL");
    return true;
}

static size_t test_int8_w32_embedding(bool use_pinned_host, uint32_t vocab, uint32_t hidden,
                                      uint32_t rows, uint32_t os,
                                      const std::vector<int32_t>& tokens,
                                      uint32_t vocab_offset, bool partial_vocab, bool expect_invalid) {
    const size_t blocks = hidden / 32u;
    std::vector<int8_t> codes_host(size_t(vocab) * hidden);
    std::vector<shelf::fp16_t> scales_host(size_t(vocab) * blocks);
    for (size_t r = 0; r < vocab; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            const float s = 0.01f * float(1u + ((r * 13u + b * 7u) % 53u));
            scales_host[r * blocks + b] = shelf::f32_to_fp16(s);
            for (size_t i = 0; i < 32u; ++i) {
                const int val = static_cast<int>(((r * 17u + b * 31u + i * 5u) % 255u)) - 127;
                codes_host[r * hidden + b * 32u + i] = static_cast<int8_t>(val);
            }
        }
    }

    int8_t* d_codes = nullptr;
    shelf::fp16_t* d_scales = nullptr;
    int32_t* d_tokens = nullptr;
    uint16_t* d_out = nullptr;
    uint32_t* d_ew = nullptr;

    auto cleanup = [&]() {
        if (use_pinned_host) {
            if (d_codes) shelf::gpu::discard_cleanup_result(hipHostFree(d_codes));
            if (d_scales) shelf::gpu::discard_cleanup_result(hipHostFree(d_scales));
        } else {
            if (d_codes) shelf::gpu::discard_cleanup_result(hipFree(d_codes));
            if (d_scales) shelf::gpu::discard_cleanup_result(hipFree(d_scales));
        }
        if (d_tokens) shelf::gpu::discard_cleanup_result(hipFree(d_tokens));
        if (d_out) shelf::gpu::discard_cleanup_result(hipFree(d_out));
        if (d_ew) shelf::gpu::discard_cleanup_result(hipFree(d_ew));
    };

    if (use_pinned_host) {
        if (hipHostMalloc(&d_codes, codes_host.size(), hipHostMallocMapped) != hipSuccess ||
            hipHostMalloc(&d_scales, scales_host.size() * sizeof(shelf::fp16_t),
                          hipHostMallocMapped) != hipSuccess) {
            cleanup();
            return 1;
        }
        std::memcpy(d_codes, codes_host.data(), codes_host.size());
        std::memcpy(d_scales, scales_host.data(), scales_host.size() * sizeof(shelf::fp16_t));
    } else {
        if (hipMalloc(&d_codes, codes_host.size()) != hipSuccess ||
            hipMalloc(&d_scales, scales_host.size() * sizeof(shelf::fp16_t)) != hipSuccess ||
            hipMemcpy(d_codes, codes_host.data(), codes_host.size(), hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(d_scales, scales_host.data(), scales_host.size() * sizeof(shelf::fp16_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            cleanup();
            return 1;
        }
    }
    if (hipMalloc(&d_tokens, tokens.size() * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_out, size_t(rows) * os * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_ew, sizeof(uint32_t)) != hipSuccess ||
        hipMemcpy(d_tokens, tokens.data(), tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(d_out, 0xAB, size_t(rows) * os * sizeof(uint16_t)) != hipSuccess ||
        hipMemset(d_ew, 0, sizeof(uint32_t)) != hipSuccess) {
        cleanup();
        return 1;
    }

    const hipError_t herr = shelf::kernel::launch_embedding_int8_w32(
        d_codes, d_scales, d_tokens, reinterpret_cast<shelf::bf16_t*>(d_out),
        rows, vocab, hidden, os, d_ew, nullptr, vocab_offset, partial_vocab ? 1u : 0u);
    size_t mm = (herr == hipSuccess) ? 0 : 1;
    if (hipDeviceSynchronize() != hipSuccess) ++mm;

    uint32_t ew = 0;
    std::vector<uint8_t> got_bytes(size_t(rows) * os * 2u);
    if (hipMemcpy(&ew, d_ew, sizeof(uint32_t), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(got_bytes.data(), d_out, got_bytes.size(), hipMemcpyDeviceToHost) != hipSuccess) {
        cleanup();
        return 1;
    }

    if (expect_invalid) {
        if (ew != 3u) mm += 1000;
    } else {
        if (ew != 0u) mm += 1000;
        for (uint32_t m = 0; m < rows; ++m) {
            const int32_t tk = tokens[m];
            const bool valid = tk >= 0 && uint32_t(tk) >= vocab_offset &&
                               uint32_t(tk) < vocab_offset + vocab;
            for (uint32_t h = 0; h < hidden; ++h) {
                uint16_t want = 0u;
                if (valid) {
                    const size_t local = size_t(uint32_t(tk) - vocab_offset);
                    const float sc = shelf::fp16_to_f32(scales_host[local * blocks + (h >> 5)]);
                    const int8_t q = codes_host[local * hidden + h];
                    want = shelf::f32_to_bf16_rne(float(q) * sc);
                }
                uint16_t got = 0u;
                std::memcpy(&got, got_bytes.data() + (size_t(m) * os + h) * 2u, 2u);
                if (got != want) ++mm;
            }
        }
    }
    cleanup();
    std::printf("  [int8_w32-%s] v=%u h=%u rows=%u | mm=%zu %s\n",
                use_pinned_host ? "pinned" : "vram", vocab, hidden, rows, mm,
                mm == 0 ? "PASS" : "FAIL");
    return mm;
}

static size_t test_int8_w32_shards() {
    constexpr uint32_t hidden = 2048u;
    constexpr uint32_t rows_per_shard = 16u;
    constexpr uint32_t blocks = hidden / 32u;
    std::vector<int8_t> c0(rows_per_shard * hidden), c1(rows_per_shard * hidden);
    std::vector<shelf::fp16_t> s0(rows_per_shard * blocks), s1(rows_per_shard * blocks);
    for (uint32_t r = 0; r < rows_per_shard; ++r) {
        for (uint32_t b = 0; b < blocks; ++b) {
            s0[r * blocks + b] = shelf::f32_to_fp16(0.05f);
            s1[r * blocks + b] = shelf::f32_to_fp16(0.10f);
            for (uint32_t i = 0; i < 32u; ++i) {
                c0[r * hidden + b * 32u + i] = static_cast<int8_t>((r + i) % 60 + 1);
                c1[r * hidden + b * 32u + i] = static_cast<int8_t>(-static_cast<int>((r + i) % 60 + 1));
            }
        }
    }
    int8_t *hc0 = nullptr, *hc1 = nullptr;
    shelf::fp16_t *hs0 = nullptr, *hs1 = nullptr;
    int32_t* d_tok = nullptr;
    uint16_t* d_out = nullptr;
    auto cleanup = [&]() {
        if (hc0) shelf::gpu::discard_cleanup_result(hipHostFree(hc0));
        if (hc1) shelf::gpu::discard_cleanup_result(hipHostFree(hc1));
        if (hs0) shelf::gpu::discard_cleanup_result(hipHostFree(hs0));
        if (hs1) shelf::gpu::discard_cleanup_result(hipHostFree(hs1));
        if (d_tok) shelf::gpu::discard_cleanup_result(hipFree(d_tok));
        if (d_out) shelf::gpu::discard_cleanup_result(hipFree(d_out));
    };
    if (hipHostMalloc(&hc0, c0.size(), hipHostMallocMapped) != hipSuccess ||
        hipHostMalloc(&hc1, c1.size(), hipHostMallocMapped) != hipSuccess ||
        hipHostMalloc(&hs0, s0.size() * 2u, hipHostMallocMapped) != hipSuccess ||
        hipHostMalloc(&hs1, s1.size() * 2u, hipHostMallocMapped) != hipSuccess) {
        cleanup();
        return 1;
    }
    std::memcpy(hc0, c0.data(), c0.size());
    std::memcpy(hc1, c1.data(), c1.size());
    std::memcpy(hs0, s0.data(), s0.size() * 2u);
    std::memcpy(hs1, s1.data(), s1.size() * 2u);
    const std::vector<int32_t> tokens = {3, 18, 99, 16};
    if (hipMalloc(&d_tok, tokens.size() * sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_out, tokens.size() * hidden * 2u) != hipSuccess ||
        hipMemcpy(d_tok, tokens.data(), tokens.size() * sizeof(int32_t), hipMemcpyHostToDevice) != hipSuccess) {
        cleanup();
        return 1;
    }
    shelf::kernel::EmbeddingShardTable table{};
    table.count = 2u;
    table.refs[0] = {nullptr, hc0, hs0, 0u, rows_per_shard};
    table.refs[1] = {nullptr, hc1, hs1, rows_per_shard, rows_per_shard};
    size_t mm = (shelf::kernel::launch_embedding_shards_int8_w32(
                     table, d_tok, reinterpret_cast<shelf::bf16_t*>(d_out),
                     static_cast<uint32_t>(tokens.size()), hidden, hidden, nullptr) == hipSuccess)
                    ? 0
                    : 1;
    if (hipDeviceSynchronize() != hipSuccess) ++mm;
    std::vector<uint16_t> got(tokens.size() * hidden);
    if (hipMemcpy(got.data(), d_out, got.size() * 2u, hipMemcpyDeviceToHost) != hipSuccess) {
        cleanup();
        return 1;
    }
    for (size_t m = 0; m < tokens.size(); ++m) {
        const int32_t tk = tokens[m];
        for (uint32_t h = 0; h < hidden; ++h) {
            uint16_t want = 0u;
            if (tk >= 0 && uint32_t(tk) < rows_per_shard) {
                want = shelf::f32_to_bf16_rne(float(c0[size_t(tk) * hidden + h]) *
                                              shelf::fp16_to_f32(s0[size_t(tk) * blocks + (h >> 5)]));
            } else if (tk >= static_cast<int32_t>(rows_per_shard) &&
                       uint32_t(tk) < 2u * rows_per_shard) {
                const size_t loc = size_t(tk) - rows_per_shard;
                want = shelf::f32_to_bf16_rne(float(c1[loc * hidden + h]) *
                                              shelf::fp16_to_f32(s1[loc * blocks + (h >> 5)]));
            }
            if (got[m * hidden + h] != want) ++mm;
        }
    }
    cleanup();
    std::printf("  [int8_w32-shards] mm=%zu %s\n", mm, mm == 0 ? "PASS" : "FAIL");
    return mm;
}

}  // namespace

int main() {
    if (hipSetDevice(0) != hipSuccess) return 1;
    const Case cases[] = {
        {"bf16-map", 64, 2560, 16, 2560, {7, 1, 9, 0, 5, 3, 8, 2, 11, 4, 13, 6, 15, 10, 12, 14}, false, false},
        {"bf16-edge", 32, 2560, 4, 2560, {0, 31, 1, 30}, false, false},
        {"bf16-dup", 32, 1024, 4, 1024, {3, 3, 3, 3}, false, false},
        {"bf16-tail33", 32, 33, 4, 33, {5, 2, 9, 0}, false, false},
        {"bf16-tail25", 32, 25, 4, 25, {5, 2, 9, 0}, false, false},
        {"bf16-tail9", 32, 9, 4, 9, {5, 2, 9, 0}, false, false},
        {"bf16-tail31", 32, 31, 4, 31, {5, 2, 9, 0}, false, false},
        {"bf16-pad", 32, 2560, 8, 2576, {7, 1, 9, 0, 5, 3, 8, 2}, false, false},
        {"bf16-hidden-2048", 64, 2048, 8, 2048, {7, 1, 9, 0, 5, 3, 8, 2}, false, false},
        {"bf16-hidden-2048-pad", 64, 2048, 4, 2064, {3, 17, 22, 41}, false, false},
        {"bf16-weight", 32, 512, 4, 512, {5, 2, 9, 0}, false, true},
        {"bf16-inval-neg", 32, 128, 4, 128, {0, -1, 2, 3}, true, false},
        {"bf16-inval-upper", 32, 128, 4, 128, {0, 32, 2, 3}, true, false},
        {"bf16-actual-4b", 248320, 2560, 8, 2560, {0, 1, 100, 248319, 248318, 512, 248320 - 1, 7}, false, false},
        {"bf16-actual-27b", 248320, 5120, 8, 5120, {0, 1, 100, 248319, 248318, 512, 248320 - 1, 7}, false, false},
    };
    int fail = 0;
    for (const auto& c : cases) {
        size_t mm = 0;
        run_case(c, &mm);
        if (mm != 0) ++fail;
    }
    if (test_int8_w32_embedding(false, 64, 96, 4, 96, {0, 3, 63, 17}, 0u, false, false) != 0) ++fail;
    if (test_int8_w32_embedding(false, 64, 5120, 8, 5136, {0, 11, 63, 7, 5, 22, 1, 9}, 0u, false, false) != 0) ++fail;
    if (test_int8_w32_embedding(true, 64, 2048, 6, 2048, {4, 15, 62, 0, 19, 3}, 0u, false, false) != 0) ++fail;
    if (test_int8_w32_embedding(true, 32, 2048, 4, 2048, {32, 0, 45, 70}, 32u, true, false) != 0) ++fail;
    if (test_int8_w32_embedding(false, 32, 128, 4, 128, {0, -1, 2, 3}, 0u, false, true) != 0) ++fail;
    if (test_int8_w32_shards() != 0) ++fail;
    std::printf("%s: %d failures\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail == 0 ? 0 : 1;
}
