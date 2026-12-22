#include <shelf/models/hunyuan_dense/kernels/decode.h>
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

inline float host_bf16_to_f32(bf16_t x) {
    uint32_t bits = static_cast<uint32_t>(x.data) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool test_persistent_and_qk_fusion(uint32_t h, uint32_t f, bool fp8_kv) {
    if (hunyuan_megakernel_grid_size(h, fp8_kv) == 0u) return true;
    Buffers b;
    std::mt19937 rng(fp8_kv ? 4242u : 1729u);
    auto bf = [&](size_t n, float bias) {
        std::vector<bf16_t> v(n);
        for (auto& x : v)
            x.data = shelf::f32_to_bf16_rne(bias + (int(rng() % 127) - 63) / 128.f);
        return b.put(v);
    };
    const uint32_t kv = h / 4u;
    constexpr uint32_t layers = 2u;
    constexpr uint32_t page = 16u;
    constexpr uint32_t pages = 40u;

    std::vector<shelf::runtime::WeightSlot> h_weights;
    std::vector<shelf::runtime::StaticParameterSlot> h_params;
    std::vector<HunyuanDecodeLayer> ref_layers(layers);
    HunyuanMegakernelArgs ma{};
    ma.layer_count = layers;
    ma.hidden_size = h;
    ma.kv_is_fp8 = fp8_kv ? 1u : 0u;
    ma.eps = 1e-5f;
    ma.scale = 1.0f / std::sqrt(128.0f);

    auto add_param = [&](const bf16_t* ptr, uint32_t elems) -> uint16_t {
        shelf::runtime::StaticParameterSlot s{};
        s.device_ptr = const_cast<bf16_t*>(ptr);
        s.elements = elems;
        s.dtype = shelf::runtime::ValueDType::BF16;
        h_params.push_back(s);
        return static_cast<uint16_t>(h_params.size() - 1u);
    };
    auto make_group = [&](uint32_t k, std::initializer_list<uint32_t> widths,
                          std::vector<uint16_t>& w_ids) {
        PlamoExl3ProjectionGroup g{};
        g.input = b.make<bf16_t>(k);
        g.k = k;
        for (uint32_t n : widths) {
            auto& p = g.p[g.count++];
            p.n = n;
            p.splits = exl3_mul24_gemm_splits(1, n, k, 1024, 4);
            std::vector<uint16_t> t(size_t(n) * k / 4), u(k), v(n);
            for (auto& x : t) x = rng();
            for (auto& x : u) x = (rng() & 1) ? 0x3c00 : 0xbc00;
            for (auto& x : v) x = 0x2200 + (rng() % 512);
            p.trellis = b.put(t);
            p.suh = b.put(u);
            p.svh = b.put(v);
            p.codes = b.make<int8_t>(k);
            p.scales = b.make<float>(k / 128);
            p.yprime = b.make<float>(p.splits * n);
            p.out = b.make<bf16_t>(n);

            shelf::runtime::WeightSlot ws{};
            ws.format = shelf::quantization::WeightFormat::Exl3Mul24;
            ws.rows = n;
            ws.cols = k;
            ws.k_padded = k;
            ws.experts = 1u;
            ws.payload.exl3.codes = const_cast<uint16_t*>(p.trellis);
            ws.payload.exl3.suh = const_cast<uint16_t*>(p.suh);
            ws.payload.exl3.svh = const_cast<uint16_t*>(p.svh);
            ws.payload.exl3.ka = 4u;
            h_weights.push_back(ws);
            w_ids.push_back(static_cast<uint16_t>(h_weights.size() - 1u));
        }
        return g;
    };

    std::vector<double> freq(64);
    for (int j = 0; j < 64; ++j) freq[j] = std::pow(10000., -j / 64.);
    ma.inv_freq = b.put(freq);

    std::vector<uint32_t> bt(pages);
    for (uint32_t i = 0; i < pages; ++i) bt[i] = (i * 7u + 3u) % pages;
    ma.table = {b.put(bt), 1u, pages};
    auto* slot = b.make<uint32_t>(1);
    auto* pos = b.make<uint32_t>(1);
    ma.positions = pos;
    ma.slots = slot;

    const size_t kv_elems = static_cast<size_t>(layers) * pages * page * kv;
    const size_t scale_elems = static_cast<size_t>(layers) * pages * page * (kv / 128u);
    ma.kv_bf16 = {b.make<bf16_t>(kv_elems), b.make<bf16_t>(kv_elems),
                  page, pages, layers, kv / 128u, 128u, kv, page * kv, pages * page * kv};
    ma.kv_fp8 = {b.make<uint8_t>(kv_elems), b.make<uint8_t>(kv_elems),
                 b.make<float>(scale_elems), b.make<float>(scale_elems),
                 page, pages, layers, kv / 128u, 128u, kv, page * kv, pages * page * kv};
    auto ref_kv_bf16 = ma.kv_bf16;
    ref_kv_bf16.k_pool = b.make<bf16_t>(kv_elems);
    ref_kv_bf16.v_pool = b.make<bf16_t>(kv_elems);
    auto ref_kv_fp8 = ma.kv_fp8;
    ref_kv_fp8.k_pool = b.make<uint8_t>(kv_elems);
    ref_kv_fp8.v_pool = b.make<uint8_t>(kv_elems);
    ref_kv_fp8.k_scale_pool = b.make<float>(scale_elems);
    ref_kv_fp8.v_scale_pool = b.make<float>(scale_elems);

    for (uint32_t l = 0; l < layers; ++l) {
        std::vector<uint16_t> wids;
        auto& rl = ref_layers[l];
        rl.qkv = make_group(h, {h, kv, kv}, wids);
        rl.o = make_group(h, {h}, wids);
        rl.gate_up = make_group(h, {f, f}, wids);
        rl.down = make_group(f, {h}, wids);
        rl.input_norm = bf(h, 1.0f);
        rl.q_norm = bf(128, 1.0f);
        rl.k_norm = bf(128, 1.0f);
        rl.post_norm = bf(h, 1.0f);
        rl.eps = ma.eps;
        rl.scale = ma.scale;
        rl.inv_freq = ma.inv_freq;
        rl.table = ma.table;
        rl.position = pos;
        rl.slot = slot;
        rl.layer = l;
        rl.kv = ref_kv_bf16;
        rl.residual = b.make<bf16_t>(h);
        rl.output = b.make<bf16_t>(h);
        for (uint32_t j = 0; j < 7u; ++j) ma.layers[l].weights[j] = wids[j];
        ma.layers[l].params[HunyuanInputNorm] = add_param(rl.input_norm, h);
        ma.layers[l].params[HunyuanQNorm] = add_param(rl.q_norm, 128);
        ma.layers[l].params[HunyuanKNorm] = add_param(rl.k_norm, 128);
        ma.layers[l].params[HunyuanPostNorm] = add_param(rl.post_norm, h);
    }

    ma.weights = b.put(h_weights);
    ma.params = b.put(h_params);
    ma.workspace = b.make<uint8_t>(kHunyuanMegakernelWorkspaceBytes);
    ma.error_word = b.make<uint32_t>(1);
    ma.output = b.make<bf16_t>(h);
    auto* tmp = b.make<bf16_t>(h);

    auto run_ref_fp8 = [&](HunyuanDecodeLayer& rl) {
        const uint32_t hh = rl.qkv.k, kvh = hh / 4u, ff = rl.down.k;
        auto norm = [&](const bf16_t* x, const bf16_t* w, const bf16_t* y, uint32_t n, uint32_t g) {
            check(launch_rmsnorm_offset_bf16(x, w, const_cast<bf16_t*>(y), 1, n, g, n, n, g == n,
                                             rl.eps, 0, nullptr, g == 128));
        };
        norm(rl.input, rl.input_norm, rl.qkv.input, hh, hh);
        linear(rl.qkv);
        for (int j = 0; j < 2; ++j) {
            const auto& p = rl.qkv.p[j];
            check(launch_rope_bf16_rounded(p.out, p.n, tmp, p.n, rl.position, 1, p.n, 128, 128,
                                           10000, rl.inv_freq, 1, nullptr));
            norm(tmp, j ? rl.k_norm : rl.q_norm, p.out, p.n, 128);
        }
        KvAppendCommonArgs app{rl.qkv.p[1].out, rl.qkv.p[2].out, kvh, kvh, rl.slot, rl.position,
                               rl.table.block_tables, rl.table.block_table_stride,
                               rl.table.max_sequences, 1, rl.layer, ref_kv_fp8.page_tokens,
                               ref_kv_fp8.num_pages, ref_kv_fp8.num_attention_layers,
                               ref_kv_fp8.kv_heads, 128, kvh, ref_kv_fp8.elems_per_page,
                               ref_kv_fp8.elems_per_layer};
        check(launch_kv_append_fp8_e4m3(app, ref_kv_fp8.k_pool, ref_kv_fp8.v_pool,
                                        ref_kv_fp8.k_scale_pool, ref_kv_fp8.v_scale_pool, nullptr));
        PagedAttentionCommonArgs attn{};
        attn.q = rl.qkv.p[0].out;
        attn.output = const_cast<bf16_t*>(rl.o.input);
        attn.q_row_stride = attn.output_row_stride = hh;
        attn.row_sequence_slots = rl.slot;
        attn.row_positions = rl.position;
        attn.block_tables = rl.table.block_tables;
        attn.block_table_stride = rl.table.block_table_stride;
        attn.max_sequences = rl.table.max_sequences;
        attn.rows = 1;
        attn.layer = rl.layer;
        attn.page_tokens = ref_kv_fp8.page_tokens;
        attn.num_pages = ref_kv_fp8.num_pages;
        attn.num_attention_layers = ref_kv_fp8.num_attention_layers;
        attn.q_heads = hh / 128u;
        attn.kv_heads = kvh / 128u;
        attn.head_dim = 128u;
        attn.elems_per_token = kvh;
        attn.elems_per_page = ref_kv_fp8.elems_per_page;
        attn.elems_per_layer = ref_kv_fp8.elems_per_layer;
        attn.scale = rl.scale;
        check(launch_attention_paged_fp8_e4m3(attn, ref_kv_fp8.k_pool, ref_kv_fp8.v_pool,
                                              ref_kv_fp8.k_scale_pool, ref_kv_fp8.v_scale_pool, nullptr));
        linear(rl.o);
        check(launch_residual_add_bf16(rl.input, hh, rl.o.p[0].out, hh, rl.residual, hh, 1, hh, nullptr));
        norm(rl.residual, rl.post_norm, rl.gate_up.input, hh, hh);
        linear(rl.gate_up);
        check(launch_swiglu_bf16(rl.gate_up.p[0].out, ff, rl.gate_up.p[1].out, ff,
                                 const_cast<bf16_t*>(rl.down.input), ff, 1, ff, nullptr, true));
        linear(rl.down);
        check(launch_residual_add_bf16(rl.residual, hh, rl.down.p[0].out, hh, rl.output, hh, 1, hh, nullptr));
    };

    // 同じグラフでページ境界、分割切替、最終位置をまたぐ。毎回カウンタも初期化される。
    const uint32_t test_steps[] = {0u, 1u, 15u, 16u, 17u, 31u, 32u, 33u, 520u, pages * page - 1u};
    ma.input = bf(h, 0.0f);
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    check(launch_hunyuan_megakernel(ma, stream));
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (uint32_t position : test_steps) {
        const uint32_t seq = 0u;
        check(hipMemcpy(slot, &seq, 4, hipMemcpyHostToDevice));
        check(hipMemcpy(pos, &position, 4, hipMemcpyHostToDevice));
        check(hipGraphLaunch(exec, stream));
        check(hipStreamSynchronize(stream));

        const bf16_t* cur = ma.input;
        for (uint32_t l = 0; l < layers; ++l) {
            ref_layers[l].input = cur;
            if (!fp8_kv) reference(ref_layers[l], tmp);
            else run_ref_fp8(ref_layers[l]);
            cur = ref_layers[l].output;
        }
        check(hipDeviceSynchronize());

        uint32_t err_word = 0u;
        check(hipMemcpy(&err_word, ma.error_word, 4, hipMemcpyDeviceToHost));
        if (err_word != 0u) {
            std::fprintf(stderr, "persistent h=%u fp8=%d pos=%u error_word=%u\n",
                         h, int(fp8_kv), position, err_word);
            return false;
        }

        std::vector<bf16_t> got(h), exp(h);
        check(hipMemcpy(got.data(), ma.output, h * 2, hipMemcpyDeviceToHost));
        check(hipMemcpy(exp.data(), cur, h * 2, hipMemcpyDeviceToHost));
        float max_abs = 0.0f, max_rel = 0.0f, worst_g = 0.0f, worst_e = 0.0f;
        for (uint32_t i = 0; i < h; ++i) {
            const float gv = host_bf16_to_f32(got[i]);
            const float ev = host_bf16_to_f32(exp[i]);
            if (!std::isfinite(gv) || !std::isfinite(ev)) return false;
            const float diff = std::fabs(gv - ev);
            const float rel = diff / std::max(1.0f, std::fabs(ev));
            if (rel > max_rel) {
                max_rel = rel;
                max_abs = diff;
                worst_g = gv;
                worst_e = ev;
            }
        }
        if (max_rel > 0.15f) {
            std::fprintf(stderr, "persistent h=%u fp8=%d pos=%u max_abs=%.6f max_rel=%.6f got=%.6f exp=%.6f\n",
                         h, int(fp8_kv), position, max_abs, max_rel, worst_g, worst_e);
            return false;
        }
    }

    const auto rejects = [&](uint32_t position, uint32_t seq) {
        check(hipMemset(ma.error_word, 0, sizeof(uint32_t)));
        check(hipMemcpy(slot, &seq, sizeof(seq), hipMemcpyHostToDevice));
        check(hipMemcpy(pos, &position, sizeof(position), hipMemcpyHostToDevice));
        check(hipGraphLaunch(exec, stream));
        check(hipStreamSynchronize(stream));
        uint32_t error = 0;
        check(hipMemcpy(&error, ma.error_word, sizeof(error), hipMemcpyDeviceToHost));
        return error != 0u;
    };
    if (!rejects(pages * page, 0u) || !rejects(UINT32_MAX, 0u) || !rejects(0u, 1u)) return false;
    const uint32_t saved = bt[0];
    bt[0] = pages;
    check(hipMemcpy(const_cast<uint32_t*>(ma.table.block_tables), bt.data(), sizeof(uint32_t), hipMemcpyHostToDevice));
    if (!rejects(0u, 0u) || !rejects(32u, 0u)) return false;
    check(hipMemcpy(const_cast<uint32_t*>(ma.table.block_tables), &saved, sizeof(saved), hipMemcpyHostToDevice));
    check(hipGraphExecDestroy(exec));
    check(hipGraphDestroy(graph));
    check(hipStreamDestroy(stream));
    auto invalid = ma;
    invalid.kv_bf16.page_tokens = invalid.kv_fp8.page_tokens = 0u;
    if (launch_hunyuan_megakernel(invalid, nullptr) != hipErrorInvalidValue) return false;

    // Also test batched launch_hunyuan_qk_rope_norm_kv_append (rows=16)
    constexpr uint32_t R = 16u;
    const bf16_t* q_in = bf(R * h, 0.0f);
    const bf16_t* k_in = bf(R * kv, 0.0f);
    const bf16_t* v_in = bf(R * kv, 0.0f);
    bf16_t* q_got = b.make<bf16_t>(R * h);
    bf16_t* q_ref = b.make<bf16_t>(R * h);
    bf16_t* k_ref = b.make<bf16_t>(R * kv);
    bf16_t* q_tmp = b.make<bf16_t>(R * h);
    bf16_t* k_tmp = b.make<bf16_t>(R * kv);
    std::vector<uint32_t> r_pos(R), r_slot(R, 0u);
    for (uint32_t r = 0; r < R; ++r) r_pos[r] = 20u + r;
    auto* d_rpos = b.put(r_pos);
    auto* d_rslot = b.put(r_slot);

    HunyuanQkRopeNormKvArgs qa{};
    qa.q_in = q_in; qa.k_in = k_in; qa.v_in = v_in; qa.q_out = q_got;
    qa.q_norm = ref_layers[0].q_norm; qa.k_norm = ref_layers[0].k_norm;
    qa.inv_freq = ma.inv_freq; qa.positions = d_rpos; qa.slots = d_rslot;
    qa.table = ma.table; qa.kv_bf16 = ma.kv_bf16; qa.kv_fp8 = ma.kv_fp8;
    qa.rows = R; qa.q_heads = h / 128u; qa.kv_heads = kv / 128u;
    qa.q_in_stride = h; qa.k_in_stride = kv; qa.v_in_stride = kv; qa.q_out_stride = h;
    qa.layer = 0u; qa.kv_is_fp8 = fp8_kv ? 1u : 0u; qa.eps = ma.eps;
    check(launch_hunyuan_qk_rope_norm_kv_append(qa, nullptr));

    check(launch_rope_bf16_rounded(q_in, h, q_tmp, h, d_rpos, R, h, 128, 128, 10000, ma.inv_freq, 1, nullptr));
    check(launch_rmsnorm_offset_bf16(q_tmp, ref_layers[0].q_norm, q_ref, R, h, 128, h, h, false, ma.eps, 0, nullptr, true));
    check(launch_rope_bf16_rounded(k_in, kv, k_tmp, kv, d_rpos, R, kv, 128, 128, 10000, ma.inv_freq, 1, nullptr));
    check(launch_rmsnorm_offset_bf16(k_tmp, ref_layers[0].k_norm, k_ref, R, kv, 128, kv, kv, false, ma.eps, 0, nullptr, true));
    check(hipDeviceSynchronize());

    KvAppendCommonArgs app{k_ref, v_in, kv, kv, d_rslot, d_rpos, ma.table.block_tables,
                           pages, 1u, R, 0u, page, pages, layers, kv / 128u, 128u,
                           kv, page * kv, pages * page * kv};
    if (fp8_kv)
        check(launch_kv_append_fp8_e4m3(app, ref_kv_fp8.k_pool, ref_kv_fp8.v_pool,
                                       ref_kv_fp8.k_scale_pool, ref_kv_fp8.v_scale_pool, nullptr));
    else
        check(launch_kv_append_bf16(app, ref_kv_bf16.k_pool, ref_kv_bf16.v_pool, nullptr));
    const auto same = [](const auto* a, const auto* b, size_t n) {
        std::vector<unsigned char> x(n * sizeof(*a)), y(x.size());
        check(hipMemcpy(x.data(), a, x.size(), hipMemcpyDeviceToHost));
        check(hipMemcpy(y.data(), b, y.size(), hipMemcpyDeviceToHost));
        return x == y;
    };
    for (uint32_t r : r_pos) {
        const size_t off = (size_t(bt[r / page]) * page + r % page) * kv;
        if (fp8_kv) {
            const auto& a = ma.kv_fp8;
            if (!same(a.k_pool + off, ref_kv_fp8.k_pool + off, kv) ||
                !same(a.v_pool + off, ref_kv_fp8.v_pool + off, kv) ||
                !same(a.k_scale_pool + off / 128, ref_kv_fp8.k_scale_pool + off / 128, kv / 128) ||
                !same(a.v_scale_pool + off / 128, ref_kv_fp8.v_scale_pool + off / 128, kv / 128))
                return false;
        } else if (!same(ma.kv_bf16.k_pool + off, ref_kv_bf16.k_pool + off, kv) ||
                   !same(ma.kv_bf16.v_pool + off, ref_kv_bf16.v_pool + off, kv)) {
            return false;
        }
    }
    std::vector<bf16_t> qg(R * h), qr(R * h);
    check(hipMemcpy(qg.data(), q_got, R * h * 2, hipMemcpyDeviceToHost));
    check(hipMemcpy(qr.data(), q_ref, R * h * 2, hipMemcpyDeviceToHost));
    float q_max_abs = 0.0f;
    for (size_t i = 0; i < R * h; ++i)
        q_max_abs = std::max(q_max_abs, std::fabs(host_bf16_to_f32(qg[i]) -
                                                  host_bf16_to_f32(qr[i])));
    if ((fp8_kv && !same(q_got, q_ref, R * h)) || q_max_abs > 1e-2f) {
        std::fprintf(stderr, "qk_fusion h=%u fp8=%d q_max_abs=%.6f\n", h, int(fp8_kv), q_max_abs);
        return false;
    }
    return true;
}
bool test_persistent_verify_mk(bool fp8_kv) {
    constexpr uint32_t h = 2048u;
    constexpr uint32_t f = 6144u;
    constexpr uint32_t kv = h / 4u;
    constexpr uint32_t layers = 2u;
    constexpr uint32_t page = 16u;
    constexpr uint32_t max_seqs = 16u;
    constexpr uint32_t pages_per_seq = 4u;
    constexpr uint32_t pages = max_seqs * pages_per_seq;
    if (hunyuan_verify_megakernel_grid_size(h, 8u, fp8_kv) == 0u ||
        hunyuan_verify_megakernel_grid_size(h, 32u, fp8_kv) == 0u) {
        return true;
    }

    Buffers b;
    std::mt19937 rng(fp8_kv ? 9191u : 7331u);
    auto bf_vec = [&](size_t n, float bias) {
        std::vector<bf16_t> v(n);
        for (auto& x : v)
            x.data = shelf::f32_to_bf16_rne(bias + (int(rng() % 127) - 63) / 128.f);
        return v;
    };
    auto bf = [&](size_t n, float bias) { return b.put(bf_vec(n, bias)); };

    std::vector<shelf::runtime::WeightSlot> h_weights;
    std::vector<shelf::runtime::StaticParameterSlot> h_params;
    std::vector<HunyuanDecodeLayer> ref_layers(layers);
    HunyuanVerifyMegakernelArgs va{};
    va.layer_count = layers;
    va.hidden_size = h;
    va.kv_is_fp8 = fp8_kv ? 1u : 0u;
    va.tap_count = 2u;
    va.eps = 1e-5f;
    va.scale = 1.0f / std::sqrt(128.0f);
    for (uint32_t l = 0u; l < kHunyuanMaxLayers; ++l) va.layer_tap_index[l] = -1;
    va.layer_tap_index[0] = 0;
    va.layer_tap_index[1] = 1;

    auto add_param = [&](const bf16_t* ptr, uint32_t elems) -> uint16_t {
        shelf::runtime::StaticParameterSlot s{};
        s.device_ptr = const_cast<bf16_t*>(ptr);
        s.elements = elems;
        s.dtype = shelf::runtime::ValueDType::BF16;
        h_params.push_back(s);
        return static_cast<uint16_t>(h_params.size() - 1u);
    };
    auto make_group = [&](uint32_t k, std::initializer_list<uint32_t> widths,
                          std::vector<uint16_t>& w_ids) {
        PlamoExl3ProjectionGroup g{};
        g.input = b.make<bf16_t>(k);
        g.k = k;
        for (uint32_t n : widths) {
            auto& p = g.p[g.count++];
            p.n = n;
            p.splits = exl3_mul24_gemm_splits(1, n, k, 1024, 4);
            std::vector<uint16_t> t(size_t(n) * k / 4), u(k), v(n);
            for (auto& x : t) x = rng();
            for (auto& x : u) x = (rng() & 1) ? 0x3c00 : 0xbc00;
            for (auto& x : v) x = 0x2200 + (rng() % 512);
            p.trellis = b.put(t);
            p.suh = b.put(u);
            p.svh = b.put(v);
            p.codes = b.make<int8_t>(k);
            p.scales = b.make<float>(k / 128);
            p.yprime = b.make<float>(p.splits * n);
            p.out = b.make<bf16_t>(n);

            shelf::runtime::WeightSlot ws{};
            ws.format = shelf::quantization::WeightFormat::Exl3Mul24;
            ws.rows = n;
            ws.cols = k;
            ws.k_padded = k;
            ws.experts = 1u;
            ws.payload.exl3.codes = const_cast<uint16_t*>(p.trellis);
            ws.payload.exl3.suh = const_cast<uint16_t*>(p.suh);
            ws.payload.exl3.svh = const_cast<uint16_t*>(p.svh);
            ws.payload.exl3.ka = 4u;
            h_weights.push_back(ws);
            w_ids.push_back(static_cast<uint16_t>(h_weights.size() - 1u));
        }
        return g;
    };

    std::vector<double> freq(64);
    for (int j = 0; j < 64; ++j) freq[j] = std::pow(10000., -j / 64.);
    va.inv_freq = b.put(freq);

    std::vector<uint32_t> bt(max_seqs * pages_per_seq);
    for (uint32_t s = 0u; s < max_seqs; ++s) {
        for (uint32_t p = 0u; p < pages_per_seq; ++p) {
            bt[s * pages_per_seq + p] = (s * pages_per_seq + ((p + 1u) % pages_per_seq));
        }
    }
    va.table = {b.put(bt), max_seqs, pages_per_seq};

    const size_t kv_elems = static_cast<size_t>(layers) * pages * page * kv;
    const size_t scale_elems = static_cast<size_t>(layers) * pages * page * (kv / 128u);
    va.kv_bf16 = {b.make<bf16_t>(kv_elems), b.make<bf16_t>(kv_elems),
                  page, pages, layers, kv / 128u, 128u, kv, page * kv, pages * page * kv};
    va.kv_fp8 = {b.make<uint8_t>(kv_elems), b.make<uint8_t>(kv_elems),
                 b.make<float>(scale_elems), b.make<float>(scale_elems),
                 page, pages, layers, kv / 128u, 128u, kv, page * kv, pages * page * kv};
    auto ref_kv_bf16 = va.kv_bf16;
    ref_kv_bf16.k_pool = b.make<bf16_t>(kv_elems);
    ref_kv_bf16.v_pool = b.make<bf16_t>(kv_elems);
    auto ref_kv_fp8 = va.kv_fp8;
    ref_kv_fp8.k_pool = b.make<uint8_t>(kv_elems);
    ref_kv_fp8.v_pool = b.make<uint8_t>(kv_elems);
    ref_kv_fp8.k_scale_pool = b.make<float>(scale_elems);
    ref_kv_fp8.v_scale_pool = b.make<float>(scale_elems);

    auto* ref_slot = b.make<uint32_t>(1);
    auto* ref_pos = b.make<uint32_t>(1);
    auto* tmp = b.make<bf16_t>(h);

    for (uint32_t l = 0u; l < layers; ++l) {
        std::vector<uint16_t> wids;
        auto& rl = ref_layers[l];
        rl.qkv = make_group(h, {h, kv, kv}, wids);
        rl.o = make_group(h, {h}, wids);
        rl.gate_up = make_group(h, {f, f}, wids);
        rl.down = make_group(f, {h}, wids);
        rl.input_norm = bf(h, 1.0f);
        rl.q_norm = bf(128, 1.0f);
        rl.k_norm = bf(128, 1.0f);
        rl.post_norm = bf(h, 1.0f);
        rl.eps = va.eps;
        rl.scale = va.scale;
        rl.inv_freq = va.inv_freq;
        rl.table = va.table;
        rl.position = ref_pos;
        rl.slot = ref_slot;
        rl.layer = l;
        rl.kv = ref_kv_bf16;
        rl.residual = b.make<bf16_t>(h);
        rl.output = b.make<bf16_t>(h);
        for (uint32_t j = 0u; j < 7u; ++j) va.layers[l].weights[j] = wids[j];
        va.layers[l].params[HunyuanInputNorm] = add_param(rl.input_norm, h);
        va.layers[l].params[HunyuanQNorm] = add_param(rl.q_norm, 128);
        va.layers[l].params[HunyuanKNorm] = add_param(rl.k_norm, 128);
        va.layers[l].params[HunyuanPostNorm] = add_param(rl.post_norm, h);
    }

    auto run_ref_fp8 = [&](HunyuanDecodeLayer& rl) {
        const uint32_t hh = rl.qkv.k, kvh = hh / 4u, ff = rl.down.k;
        auto norm = [&](const bf16_t* x, const bf16_t* w, const bf16_t* y, uint32_t n, uint32_t g) {
            check(launch_rmsnorm_offset_bf16(x, w, const_cast<bf16_t*>(y), 1, n, g, n, n, g == n,
                                             rl.eps, 0, nullptr, g == 128));
        };
        norm(rl.input, rl.input_norm, rl.qkv.input, hh, hh);
        linear(rl.qkv);
        for (int j = 0; j < 2; ++j) {
            const auto& p = rl.qkv.p[j];
            check(launch_rope_bf16_rounded(p.out, p.n, tmp, p.n, rl.position, 1, p.n, 128, 128,
                                           10000, rl.inv_freq, 1, nullptr));
            norm(tmp, j ? rl.k_norm : rl.q_norm, p.out, p.n, 128);
        }
        KvAppendCommonArgs app{rl.qkv.p[1].out, rl.qkv.p[2].out, kvh, kvh, rl.slot, rl.position,
                               rl.table.block_tables, rl.table.block_table_stride,
                               rl.table.max_sequences, 1, rl.layer, ref_kv_fp8.page_tokens,
                               ref_kv_fp8.num_pages, ref_kv_fp8.num_attention_layers,
                               ref_kv_fp8.kv_heads, 128, kvh, ref_kv_fp8.elems_per_page,
                               ref_kv_fp8.elems_per_layer};
        check(launch_kv_append_fp8_e4m3(app, ref_kv_fp8.k_pool, ref_kv_fp8.v_pool,
                                        ref_kv_fp8.k_scale_pool, ref_kv_fp8.v_scale_pool, nullptr));
        PagedAttentionCommonArgs attn{};
        attn.q = rl.qkv.p[0].out;
        attn.output = const_cast<bf16_t*>(rl.o.input);
        attn.q_row_stride = attn.output_row_stride = hh;
        attn.row_sequence_slots = rl.slot;
        attn.row_positions = rl.position;
        attn.block_tables = rl.table.block_tables;
        attn.block_table_stride = rl.table.block_table_stride;
        attn.max_sequences = rl.table.max_sequences;
        attn.rows = 1;
        attn.layer = rl.layer;
        attn.page_tokens = ref_kv_fp8.page_tokens;
        attn.num_pages = ref_kv_fp8.num_pages;
        attn.num_attention_layers = ref_kv_fp8.num_attention_layers;
        attn.q_heads = hh / 128u;
        attn.kv_heads = kvh / 128u;
        attn.head_dim = 128u;
        attn.elems_per_token = kvh;
        attn.elems_per_page = ref_kv_fp8.elems_per_page;
        attn.elems_per_layer = ref_kv_fp8.elems_per_layer;
        attn.scale = rl.scale;
        check(launch_attention_paged_fp8_e4m3(attn, ref_kv_fp8.k_pool, ref_kv_fp8.v_pool,
                                              ref_kv_fp8.k_scale_pool, ref_kv_fp8.v_scale_pool, nullptr));
        linear(rl.o);
        check(launch_residual_add_bf16(rl.input, hh, rl.o.p[0].out, hh, rl.residual, hh, 1, hh, nullptr));
        norm(rl.residual, rl.post_norm, rl.gate_up.input, hh, hh);
        linear(rl.gate_up);
        check(launch_swiglu_bf16(rl.gate_up.p[0].out, ff, rl.gate_up.p[1].out, ff,
                                 const_cast<bf16_t*>(rl.down.input), ff, 1, ff, nullptr, true));
        linear(rl.down);
        check(launch_residual_add_bf16(rl.residual, hh, rl.down.p[0].out, hh, rl.output, hh, 1, hh, nullptr));
    };

    va.weights = b.put(h_weights);
    va.params = b.put(h_params);
    const size_t max_ws = hunyuan_verify_megakernel_workspace_bytes(h, kHunyuanVerifyMaxRows);
    if (max_ws == 0u) return false;
    va.workspace = b.make<uint8_t>(max_ws);
    va.error_word = b.make<uint32_t>(1);
    auto* d_in = b.make<bf16_t>(static_cast<size_t>(kHunyuanVerifyMaxRows) * h);
    auto* d_out = b.make<bf16_t>(static_cast<size_t>(kHunyuanVerifyMaxRows) * h);
    auto* d_tap0 = b.make<bf16_t>(static_cast<size_t>(kHunyuanVerifyMaxRows) * h);
    auto* d_tap1 = b.make<bf16_t>(static_cast<size_t>(kHunyuanVerifyMaxRows) * h);
    auto* d_pos = b.make<uint32_t>(kHunyuanVerifyMaxRows);
    auto* d_slot = b.make<uint32_t>(kHunyuanVerifyMaxRows);
    va.input = d_in;
    va.output = d_out;
    va.tap_outputs[0] = d_tap0;
    va.tap_outputs[1] = d_tap1;
    va.positions = d_pos;
    va.slots = d_slot;

    struct CaseSpec {
        uint32_t rows;
        uint32_t seqs;
        uint32_t base_pos;
    };
    const CaseSpec cases[] = {
        {1u, 1u, 0u},
        {2u, 1u, 15u},
        {7u, 1u, 30u},
        {8u, 1u, 14u},
        {16u, 2u, 12u},
        {17u, 2u, 10u},
        {32u, 4u, 8u},
        {64u, 8u, 16u},
        {65u, 8u, 15u},
        {128u, 16u, 24u},
    };

    auto check_close = [](const bf16_t* got_dev, const std::vector<bf16_t>& exp,
                          const char* tag, uint32_t rows, bool fp8) -> bool {
        std::vector<bf16_t> got(exp.size());
        check(hipMemcpy(got.data(), got_dev, exp.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
        float max_abs = 0.0f, max_rel = 0.0f;
        for (size_t i = 0; i < exp.size(); ++i) {
            const float gv = host_bf16_to_f32(got[i]);
            const float ev = host_bf16_to_f32(exp[i]);
            if (!std::isfinite(gv) || !std::isfinite(ev)) return false;
            const float diff = std::fabs(gv - ev);
            const float rel = diff / std::max(1.0f, std::fabs(ev));
            if (rel > max_rel) {
                max_rel = rel;
                max_abs = diff;
            }
        }
        if (max_rel > 0.15f) {
            std::fprintf(stderr, "verify_mk %s rows=%u fp8=%d max_abs=%.6f max_rel=%.6f\n",
                         tag, rows, int(fp8), max_abs, max_rel);
            return false;
        }
        return true;
    };

    for (const auto& cs : cases) {
        if (fp8_kv) {
            check(hipMemset(va.kv_fp8.k_pool, 0, kv_elems));
            check(hipMemset(va.kv_fp8.v_pool, 0, kv_elems));
            check(hipMemset(va.kv_fp8.k_scale_pool, 0, scale_elems * sizeof(float)));
            check(hipMemset(va.kv_fp8.v_scale_pool, 0, scale_elems * sizeof(float)));
            check(hipMemset(ref_kv_fp8.k_pool, 0, kv_elems));
            check(hipMemset(ref_kv_fp8.v_pool, 0, kv_elems));
            check(hipMemset(ref_kv_fp8.k_scale_pool, 0, scale_elems * sizeof(float)));
            check(hipMemset(ref_kv_fp8.v_scale_pool, 0, scale_elems * sizeof(float)));
        } else {
            check(hipMemset(va.kv_bf16.k_pool, 0, kv_elems * sizeof(bf16_t)));
            check(hipMemset(va.kv_bf16.v_pool, 0, kv_elems * sizeof(bf16_t)));
            check(hipMemset(ref_kv_bf16.k_pool, 0, kv_elems * sizeof(bf16_t)));
            check(hipMemset(ref_kv_bf16.v_pool, 0, kv_elems * sizeof(bf16_t)));
        }

        std::vector<uint32_t> h_pos(cs.rows), h_slot(cs.rows);
        std::vector<uint32_t> seq_cursor(cs.seqs, cs.base_pos);
        for (uint32_t r = 0u; r < cs.rows; ++r) {
            const uint32_t s = r % cs.seqs;
            h_slot[r] = s;
            h_pos[r] = seq_cursor[s]++;
        }
        const std::vector<bf16_t> h_in = bf_vec(static_cast<size_t>(cs.rows) * h, 0.0f);
        check(hipMemcpy(d_in, h_in.data(), h_in.size() * sizeof(bf16_t), hipMemcpyHostToDevice));
        check(hipMemcpy(d_pos, h_pos.data(), cs.rows * sizeof(uint32_t), hipMemcpyHostToDevice));
        check(hipMemcpy(d_slot, h_slot.data(), cs.rows * sizeof(uint32_t), hipMemcpyHostToDevice));
        check(hipMemset(va.error_word, 0, sizeof(uint32_t)));

        va.rows = cs.rows;
        if (cs.rows == 8u || cs.rows == 64u) {
            hipStream_t stream{};
            hipGraph_t graph{};
            hipGraphExec_t exec{};
            check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            check(launch_hunyuan_verify_megakernel(va, stream));
            check(hipStreamEndCapture(stream, &graph));
            check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
            check(hipGraphExecDestroy(exec));
            check(hipGraphDestroy(graph));
            check(hipStreamDestroy(stream));
        } else {
            check(launch_hunyuan_verify_megakernel(va, nullptr));
            check(hipDeviceSynchronize());
        }

        uint32_t err_word = 0u;
        check(hipMemcpy(&err_word, va.error_word, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (err_word != 0u) {
            std::fprintf(stderr, "verify_mk rows=%u fp8=%d error_word=%u\n",
                         cs.rows, int(fp8_kv), err_word);
            return false;
        }

        std::vector<bf16_t> exp_out(static_cast<size_t>(cs.rows) * h);
        std::vector<bf16_t> exp_tap0(static_cast<size_t>(cs.rows) * h);
        std::vector<bf16_t> exp_tap1(static_cast<size_t>(cs.rows) * h);
        for (uint32_t r = 0u; r < cs.rows; ++r) {
            check(hipMemcpy(ref_slot, &h_slot[r], sizeof(uint32_t), hipMemcpyHostToDevice));
            check(hipMemcpy(ref_pos, &h_pos[r], sizeof(uint32_t), hipMemcpyHostToDevice));
            const bf16_t* cur = d_in + static_cast<size_t>(r) * h;
            for (uint32_t l = 0u; l < layers; ++l) {
                ref_layers[l].input = cur;
                if (!fp8_kv) reference(ref_layers[l], tmp);
                else run_ref_fp8(ref_layers[l]);
                cur = ref_layers[l].output;
                if (l == 0u) {
                    check(hipMemcpy(exp_tap0.data() + static_cast<size_t>(r) * h, cur,
                                    h * sizeof(bf16_t), hipMemcpyDeviceToHost));
                } else {
                    check(hipMemcpy(exp_tap1.data() + static_cast<size_t>(r) * h, cur,
                                    h * sizeof(bf16_t), hipMemcpyDeviceToHost));
                    std::memcpy(exp_out.data() + static_cast<size_t>(r) * h,
                                exp_tap1.data() + static_cast<size_t>(r) * h,
                                h * sizeof(bf16_t));
                }
            }
        }
        check(hipDeviceSynchronize());

        if (!check_close(d_out, exp_out, "out", cs.rows, fp8_kv) ||
            !check_close(d_tap0, exp_tap0, "tap0", cs.rows, fp8_kv) ||
            !check_close(d_tap1, exp_tap1, "tap1", cs.rows, fp8_kv)) {
            return false;
        }
    }

    auto rejects_verify = [&](uint32_t bad_pos, uint32_t bad_slot) {
        std::vector<uint32_t> hp(8u, 0u), hs(8u, 0u);
        hp[7] = bad_pos;
        hs[7] = bad_slot;
        check(hipMemcpy(d_pos, hp.data(), 8u * sizeof(uint32_t), hipMemcpyHostToDevice));
        check(hipMemcpy(d_slot, hs.data(), 8u * sizeof(uint32_t), hipMemcpyHostToDevice));
        check(hipMemset(va.error_word, 0, sizeof(uint32_t)));
        va.rows = 8u;
        check(launch_hunyuan_verify_megakernel(va, nullptr));
        check(hipDeviceSynchronize());
        uint32_t err_word = 0u;
        check(hipMemcpy(&err_word, va.error_word, sizeof(uint32_t), hipMemcpyDeviceToHost));
        return err_word != 0u;
    };
    if (!rejects_verify(pages_per_seq * page, 0u) ||
        !rejects_verify(UINT32_MAX, 0u) ||
        !rejects_verify(0u, max_seqs)) {
        return false;
    }
    auto bad_va = va;
    bad_va.rows = 0u;
    if (launch_hunyuan_verify_megakernel(bad_va, nullptr) != hipErrorInvalidValue) return false;
    bad_va = va;
    bad_va.rows = kHunyuanVerifyMaxRows + 1u;
    if (launch_hunyuan_verify_megakernel(bad_va, nullptr) != hipErrorInvalidValue) return false;
    bad_va = va;
    bad_va.rows = 8u;
    bad_va.workspace = static_cast<uint8_t*>(va.workspace) + 128u;
    if (launch_hunyuan_verify_megakernel(bad_va, nullptr) != hipErrorInvalidValue) return false;
    bad_va = va;
    bad_va.rows = 8u;
    bad_va.tap_count = kHunyuanMaxTaps + 1u;
    if (launch_hunyuan_verify_megakernel(bad_va, nullptr) != hipErrorInvalidValue) return false;
    bad_va = va;
    bad_va.rows = 8u;
    bad_va.layer_tap_index[0] = static_cast<int8_t>(bad_va.tap_count);
    if (launch_hunyuan_verify_megakernel(bad_va, nullptr) != hipErrorInvalidValue) return false;
    return true;
}
}

int main() {
    return hunyuan_megakernel_grid_size(3072u, false) == 0u && geometry(2048, 6144) && geometry(4096, 14336) &&
           test_persistent_and_qk_fusion(2048, 6144, false) &&
           test_persistent_and_qk_fusion(2048, 6144, true) &&
           test_persistent_and_qk_fusion(4096, 14336, false) &&
           test_persistent_and_qk_fusion(4096, 14336, true) &&
           test_persistent_verify_mk(false) &&
           test_persistent_verify_mk(true)
        ? 0
        : 1;
}
