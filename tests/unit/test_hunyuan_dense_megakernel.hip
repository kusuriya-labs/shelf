#include <shelf/kernels/fused/hunyuan_dense/decode.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/rmsnorm.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using shelf::bf16_t;
using namespace shelf::kernel;

void check(hipError_t err) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(err));
        std::exit(1);
    }
}

struct Buffers {
    std::vector<void*> owned;
    template <typename T> T* make(size_t n) {
        T* ptr;
        check(hipMalloc(&ptr, n * sizeof(T)));
        owned.push_back(ptr);
        check(hipMemset(ptr, 0, n * sizeof(T)));
        return ptr;
    }
    template <typename T> T* put(const std::vector<T>& v) {
        auto* ptr = make<T>(v.size());
        check(hipMemcpy(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
        return ptr;
    }
    ~Buffers() {
        for (auto* p : owned)
            check(hipFree(p));
    }
};

void linear(const PlamoExl3ProjectionGroup& g) {
    for (uint32_t j = 0; j < g.count; ++j) {
        const auto& p = g.p[j];
        check(launch_exl3_mul24_rotate_quantize(g.input, g.k, p.suh, p.codes, p.scales, 1, g.k, g.k,
                                                g.k / 32, nullptr));
        check(launch_exl3_mul24_gemm(p.codes, p.scales, g.k, g.k / 32, p.trellis, 4, p.yprime, 1, p.n,
                                     g.k, p.splits, nullptr));
        check(launch_exl3_mul24_rotate_out(p.yprime, p.svh, p.out, Exl3OutputDType::BF16, 1, p.n, p.n,
                                           p.splits, nullptr));
    }
}

void reference(const HunyuanDecodeLayer& a, bf16_t* tmp) {
    const uint32_t h = a.qkv.k, kv = h / 4, f = a.down.k;
    auto norm = [&](const bf16_t* x, const bf16_t* w, const bf16_t* y, uint32_t n, uint32_t group) {
        check(launch_rmsnorm_offset_bf16(x, w, const_cast<bf16_t*>(y), 1, n, group, n, n, group == n,
                                         a.eps, 0, nullptr, group == 128));
    };
    norm(a.input, a.input_norm, a.qkv.input, h, h);
    linear(a.qkv);
    for (int j = 0; j < 2; ++j) {
        const auto& p = a.qkv.p[j];
        check(launch_rope_bf16_rounded(p.out, p.n, tmp, p.n, a.position, 1, p.n, 128, 128, 10000,
                                       a.inv_freq, 1, nullptr));
        norm(tmp, j ? a.k_norm : a.q_norm, p.out, p.n, 128);
    }
    const auto& pool = a.kv;
    KvAppendCommonArgs append{a.qkv.p[1].out,
                              a.qkv.p[2].out,
                              kv,
                              kv,
                              a.slot,
                              a.position,
                              a.table.block_tables,
                              a.table.block_table_stride,
                              a.table.max_sequences,
                              1,
                              a.layer,
                              pool.page_tokens,
                              pool.num_pages,
                              pool.num_attention_layers,
                              pool.kv_heads,
                              128,
                              kv,
                              pool.elems_per_page,
                              pool.elems_per_layer};
    check(launch_kv_append_bf16(append, pool.k_pool, pool.v_pool, nullptr));
    PagedAttentionCommonArgs attn{};
    attn.q = a.qkv.p[0].out;
    attn.output = const_cast<bf16_t*>(a.o.input);
    attn.q_row_stride = attn.output_row_stride = h;
    attn.row_sequence_slots = a.slot;
    attn.row_positions = a.position;
    attn.block_tables = a.table.block_tables;
    attn.block_table_stride = a.table.block_table_stride;
    attn.max_sequences = a.table.max_sequences;
    attn.rows = 1;
    attn.layer = a.layer;
    attn.page_tokens = pool.page_tokens;
    attn.num_pages = pool.num_pages;
    attn.num_attention_layers = pool.num_attention_layers;
    attn.q_heads = h / 128;
    attn.kv_heads = kv / 128;
    attn.head_dim = 128;
    attn.elems_per_token = kv;
    attn.elems_per_page = pool.elems_per_page;
    attn.elems_per_layer = pool.elems_per_layer;
    attn.scale = a.scale;
    check(launch_attention_paged_bf16(attn, pool.k_pool, pool.v_pool, nullptr));
    linear(a.o);
    check(launch_residual_add_bf16(a.input, h, a.o.p[0].out, h, a.residual, h, 1, h, nullptr));
    norm(a.residual, a.post_norm, a.gate_up.input, h, h);
    linear(a.gate_up);
    check(launch_swiglu_bf16(a.gate_up.p[0].out, f, a.gate_up.p[1].out, f,
                             const_cast<bf16_t*>(a.down.input), f, 1, f, nullptr, true));
    linear(a.down);
    check(launch_residual_add_bf16(a.residual, h, a.down.p[0].out, h, a.output, h, 1, h, nullptr));
}

bool geometry(uint32_t h, uint32_t f) {
    Buffers b;
    std::mt19937 rng(1729);
    auto bf = [&](size_t n, float bias) {
        std::vector<bf16_t> v(n);
        for (auto& x : v)
            x.data = shelf::f32_to_bf16_rne(bias + (int(rng() % 127) - 63) / 128.f);
        return b.put(v);
    };
    auto group = [&](uint32_t k, std::initializer_list<uint32_t> widths) {
        PlamoExl3ProjectionGroup g{};
        g.input = b.make<bf16_t>(k);
        g.k = k;
        for (uint32_t n : widths) {
            auto& p = g.p[g.count++];
            p.n = n;
            p.splits = exl3_mul24_gemm_splits(1, n, k, 1024, 4);
            std::vector<uint16_t> t(size_t(n) * k / 4), u(k), v(n);
            for (auto& a : t)
                a = rng();
            for (auto& a : u)
                a = (rng() & 1) ? 0x3c00 : 0xbc00;
            for (auto& a : v)
                a = 0x2200 + (rng() % 512);
            p.trellis = b.put(t);
            p.suh = b.put(u);
            p.svh = b.put(v);
            p.codes = b.make<int8_t>(k);
            p.scales = b.make<float>(k / 128);
            p.yprime = b.make<float>(p.splits * n);
            p.out = b.make<bf16_t>(n);
        }
        return g;
    };
    HunyuanDecodeLayer a{};
    const uint32_t kv = h / 4;
    a.qkv = group(h, {h, kv, kv});
    a.o = group(h, {h});
    a.gate_up = group(h, {f, f});
    a.down = group(f, {h});
    a.input_norm = bf(h, 1);
    a.post_norm = bf(h, 1);
    a.q_norm = bf(128, 1);
    a.k_norm = bf(128, 1);
    a.eps = 1e-5f;
    a.scale = 1 / std::sqrt(128.f);
    std::vector<double> freq(64);
    for (int j = 0; j < 64; ++j)
        freq[j] = std::pow(10000., -j / 64.);
    a.inv_freq = b.put(freq);
    a.table = {b.put<uint32_t>({3, 1, 0, 2}), 2, 2};
    auto* slot = b.make<uint32_t>(1);
    auto* pos = b.make<uint32_t>(1);
    a.position = pos;
    a.slot = slot;
    constexpr uint32_t page = 16, pages = 4, layers = 2;
    const uint32_t elements = layers * pages * page * kv;
    a.kv = {b.make<bf16_t>(elements),
            b.make<bf16_t>(elements),
            page,
            pages,
            layers,
            kv / 128,
            128,
            kv,
            page * kv,
            pages * page * kv};
    auto r = a;
    r.kv.k_pool = b.make<bf16_t>(elements);
    r.kv.v_pool = b.make<bf16_t>(elements);
    a.residual = b.make<bf16_t>(h);
    r.residual = b.make<bf16_t>(h);
    a.output = b.make<bf16_t>(h);
    r.output = b.make<bf16_t>(h);
    auto* tmp = b.make<bf16_t>(h);
    auto same = [](const bf16_t* x, const bf16_t* y, uint32_t n) {
        std::vector<bf16_t> v(n), w(n);
        check(hipMemcpy(v.data(), x, n * 2, hipMemcpyDeviceToHost));
        check(hipMemcpy(w.data(), y, n * 2, hipMemcpyDeviceToHost));
        return std::memcmp(v.data(), w.data(), n * 2) == 0;
    };
    for (uint32_t step = 0; step < 20; ++step) {
        uint32_t seq = step >= 18, position = seq ? step - 18 : step;
        check(hipMemcpy(slot, &seq, 4, hipMemcpyHostToDevice));
        check(hipMemcpy(pos, &position, 4, hipMemcpyHostToDevice));
        a.input = r.input = bf(h, 0);
        for (uint32_t l = 0; l < layers; ++l) {
            a.layer = r.layer = l;
            reference(r, tmp);
            check(launch_hunyuan_decode_layer(a, nullptr));
            if (!same(a.output, r.output, h)) {
                std::fprintf(stderr, "hidden=%u position=%u layer=%u: output mismatch\n", h, position,
                             l);
                return false;
            }
            a.input = a.output;
            r.input = r.output;
        }
    }
    return same(a.kv.k_pool, r.kv.k_pool, elements) && same(a.kv.v_pool, r.kv.v_pool, elements);
}
}

int main() { return geometry(2048, 6144) && geometry(4096, 14336) ? 0 : 1; }
