#include <shelf/models/plamo3/model/megakernel_dispatch.h>
#include <shelf/kernels/fused/exl3/producer_rotate.h>
#include <shelf/models/plamo3/kernels/megakernel.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/rmsnorm.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace shelf;
using namespace shelf::kernel;
constexpr uint32_t H = 2560, Q = 3072, K = 512, I = 10240;
constexpr uint32_t P = 16, Pages = 128, Layers = 8, Bytes = kPlamo3MegakernelWorkspaceBytes2b;
constexpr uint32_t Widths[] = {Q, K, K, H, I, I, H};
constexpr uint32_t InWidths[] = {H, H, H, Q, H, H, I};
constexpr uint32_t NormWidths[] = {H, 128, 128, H, H, H};

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void check(hipError_t err) {
    check(err == hipSuccess, hipGetErrorString(err));
}

struct Device {
    std::vector<void*> blocks;
    ~Device() { for (auto* p : blocks) check(hipFree(p)); }

    template<class T> T* alloc(size_t n) {
        T* p = nullptr;
        check(hipMalloc(&p, n * sizeof(T)));
        blocks.push_back(p);
        return p;
    }

    template<class T> T* upload(const std::vector<T>& values) {
        auto* p = alloc<T>(values.size());
        check(hipMemcpy(p, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
};

template<class T> std::vector<T> fetch(const T* p, size_t n) {
    std::vector<T> result(n);
    check(hipMemcpy(result.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return result;
}

void compare(const bf16_t* a, const bf16_t* b, size_t n, const char* tag,
             uint32_t layers, uint32_t pos, uint32_t slot) {
    const auto x = fetch(a, n);
    const auto y = fetch(b, n);
    size_t count = 0;
    float delta = 0.f;
    for (size_t i = 0; i < n; ++i) {
        count += x[i].data != y[i].data;
        delta = std::max(delta, std::abs(std::bit_cast<float>(uint32_t(x[i].data) << 16u) -
                                         std::bit_cast<float>(uint32_t(y[i].data) << 16u)));
    }
    if (count)
        std::fprintf(stderr, "%s layers=%u pos=%u slot=%u: differing=%zu/%zu max_abs=%g\n",
                     tag, layers, pos, slot, count, n, delta);
    check(count == 0, tag);
}

struct Reference {
    const std::vector<runtime::WeightSlot>& weights;
    const std::vector<runtime::StaticParameterSlot>& params;
    bf16_t *x, *y, *z, *attn_res, *q, *k, *v, *qr, *kr, *context, *gate, *up, *product;
    int8_t* codes;
    float *scales, *accum;
    hipStream_t stream;

    Reference(Device& d, const std::vector<runtime::WeightSlot>& w,
              const std::vector<runtime::StaticParameterSlot>& p, hipStream_t s)
        : weights(w), params(p), x(d.alloc<bf16_t>(H)), y(d.alloc<bf16_t>(H)),
          z(d.alloc<bf16_t>(H)), attn_res(d.alloc<bf16_t>(H)), q(d.alloc<bf16_t>(Q)),
          k(d.alloc<bf16_t>(K)), v(d.alloc<bf16_t>(K)), qr(d.alloc<bf16_t>(Q)),
          kr(d.alloc<bf16_t>(K)), context(d.alloc<bf16_t>(Q)), gate(d.alloc<bf16_t>(I)),
          up(d.alloc<bf16_t>(I)), product(d.alloc<bf16_t>(I)), codes(d.alloc<int8_t>(I)),
          scales(d.alloc<float>(I / 128)), accum(d.alloc<float>(65536)), stream(s) {}

    const bf16_t* param(const Plamo3Layer& l, uint32_t p) const {
        return static_cast<const bf16_t*>(params[l.params[p]].device_ptr);
    }

    PlamoExl3ProjectionGroup projection(const Plamo3Layer& l, uint32_t op,
                                       const bf16_t* in, bf16_t* out) {
        const auto& w = weights[l.weights[op]];
        PlamoExl3ProjectionGroup g{};
        g.input = in;
        g.rows = g.count = 1;
        g.k = g.input_stride = w.cols;
        g.scale_stride_bytes = w.cols / 128u * sizeof(float);
        g.p[0].n = g.p[0].out_stride = w.rows;
        g.p[0].splits = l.splits[op];
        g.p[0].trellis = static_cast<const uint16_t*>(w.payload.exl3.codes);
        g.p[0].suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
        g.p[0].svh = static_cast<const uint16_t*>(w.payload.exl3.svh);
        g.p[0].codes = codes;
        g.p[0].scales = scales;
        g.p[0].yprime = accum;
        g.p[0].out = out;
        return g;
    }

    void norm(const Plamo3Layer& l, uint32_t op, const bf16_t* in, bf16_t* out,
              uint32_t n, float eps, float offset) {
        const uint32_t group = NormWidths[op];
        check(launch_rmsnorm_offset_bf16(in, param(l, op), out, 1, n, group, n, n,
                                        n == group, eps, offset, stream, group == 128));
    }

    void run(const Plamo3MegakernelArgs& a, uint32_t page, uint32_t pos) {
        const bf16_t* in = a.input;
        for (uint32_t i = 0; i < a.layer_count; ++i) {
            const auto& l = a.layers[i];
            auto launch = [&](uint32_t op, const bf16_t* src, bf16_t* dst,
                              int norm_op = -1, const bf16_t* norm_src = nullptr) {
                auto g = projection(l, op, src, dst);
                if (norm_op >= 0)
                    check(launch_plamo_exl3_norm_rotate(g, norm_src, param(l, norm_op), x, a.eps, 1.f, stream));
                else if (op == PlamoDown)
                    check(launch_plamo_exl3_swiglu_rotate(g, gate, up, product, true, stream));
                check(launch_plamo_exl3_projection(g, l.bits[op], stream, nullptr, true,
                                                   norm_op >= 0 || op == PlamoDown));
            };
            if (l.bits[PlamoQ] == l.bits[PlamoK] && l.bits[PlamoQ] == l.bits[PlamoV]) {
                launch(PlamoQ, x, q, PlamoPreMixer, in);
                launch(PlamoK, x, k, PlamoPreMixer, in);
                launch(PlamoV, x, v, PlamoPreMixer, in);
            } else {
                norm(l, PlamoPreMixer, in, x, H, a.eps, 1.f);
                launch(PlamoQ, x, q);
                launch(PlamoK, x, k);
                launch(PlamoV, x, v);
            }
            norm(l, PlamoQNorm, q, qr, Q, a.eps, 1.f);
            norm(l, PlamoKNorm, k, kr, K, a.eps, 1.f);
            check(launch_rope_bf16_rounded(qr, Q, q, Q, a.positions, 1, Q, 128, 128,
                                           1.f, l.rope, l.rope_scale, stream));
            check(launch_rope_bf16_rounded(kr, K, k, K, a.positions, 1, K, 128, 128,
                                           1.f, l.rope, l.rope_scale, stream));
            const uint64_t offset = uint64_t(i) * a.kv.elems_per_layer + page * a.kv.elems_per_page +
                                    (pos % P) * K;
            check(hipMemcpyAsync(a.kv.k_pool + offset, k, K * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream));
            check(hipMemcpyAsync(a.kv.v_pool + offset, v, K * sizeof(bf16_t), hipMemcpyDeviceToDevice, stream));
            PagedAttentionCommonArgs p{};
            p.q = q;
            p.output = context;
            p.q_row_stride = p.output_row_stride = Q;
            p.row_sequence_slots = a.slots;
            p.row_positions = a.positions;
            p.block_tables = a.table.block_tables;
            p.block_table_stride = a.table.block_table_stride;
            p.max_sequences = a.table.max_sequences;
            p.rows = 1;
            p.layer = i;
            p.page_tokens = P;
            p.num_pages = a.kv.num_pages;
            p.num_attention_layers = a.kv.num_attention_layers;
            p.q_heads = 24;
            p.kv_heads = 4;
            p.head_dim = 128;
            p.elems_per_token = K;
            p.elems_per_page = a.kv.elems_per_page;
            p.elems_per_layer = a.kv.elems_per_layer;
            p.scale = 1.f / std::sqrt(128.f);
            check(launch_attention_paged_bf16(p, a.kv.k_pool, a.kv.v_pool, stream));
            launch(PlamoO, context, y);
            norm(l, PlamoPostMixer, y, z, H, a.eps, 0.2f);
            check(launch_residual_add_bf16(in, H, z, H, attn_res, H, 1, H, stream));
            launch(PlamoGate, x, gate, PlamoPreMlp, attn_res);
            launch(PlamoUp, x, up, PlamoPreMlp, attn_res);
            launch(PlamoDown, product, y);
            norm(l, PlamoPostMlp, y, z, H, a.eps, 0.08944272249999159f);
            check(launch_residual_add_bf16(attn_res, H, z, H, a.output, H, 1, H, stream));
            in = a.output;
        }
    }
};

}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    check(hipSetDevice(0));
    check(plamo3_megakernel_supported(), "64 cooperative workgroups on gfx1201");
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    Device d;
    std::mt19937 rng(53);
    auto bf16 = [&](size_t n, float scale) {
        std::vector<bf16_t> vals(n);
        for (auto& v : vals) v = bf16_t{f32_to_bf16_rne(float(int32_t(rng() % 2001u) - 1000) * scale)};
        return vals;
    };
    std::vector<runtime::WeightSlot> weights;
    for (uint32_t bits : {4u, 5u}) {
        for (uint32_t j = 0; j < 7u; ++j) {
            runtime::WeightSlot weight{};
            weight.rows = Widths[j];
            weight.cols = InWidths[j];
            weight.k_padded = weight.cols;
            weight.exl3_layout_flags = runtime::kExl3LayoutLinearDense2b;
            std::vector<uint16_t> trellis(size_t(weight.rows) * weight.cols * bits / 16u);
            std::generate(trellis.begin(), trellis.end(), [&] { return uint16_t(rng()); });
            std::vector<uint16_t> suh(weight.cols), svh(weight.rows);
            std::generate(suh.begin(), suh.end(), [&] { return rng() & 1u ? 0x3c00u : 0xbc00u; });
            std::generate(svh.begin(), svh.end(), [&] { return 0x2200u + rng() % 1024u; });
            weight.format = quantization::WeightFormat::Exl3Mul24;
            weight.compute = quantization::ComputePolicy::Int8AccumI32;
            weight.payload.exl3.ka = bits;
            weight.payload.exl3.codes = d.upload(trellis);
            weight.payload.exl3.suh = d.upload(suh);
            weight.payload.exl3.svh = d.upload(svh);
            weights.push_back(weight);
        }
    }
    std::vector<runtime::StaticParameterSlot> params;
    for (uint32_t n : NormWidths)
        params.push_back({d.upload(bf16(n, 0.00004f)), n, runtime::ValueDType::BF16});

    auto* rope = d.alloc<double>(128);
    check(launch_rope_inv_freq_f32_init(rope, 64, 10000.f, 1.f, 0, 0.f, 0.f, false, stream));
    check(launch_rope_inv_freq_f32_init(rope + 64, 64, 1000000.f, 256.f, 4096, 32.f, 1.f, true, stream));
    auto* pos_dev = d.alloc<uint32_t>(1);
    auto* slot_dev = d.alloc<uint32_t>(1);
    auto* err = d.upload(std::vector<uint32_t>{0});
    std::vector<uint32_t> table(2 * Pages);
    for (uint32_t i = 0; i < Pages; ++i) {
        table[i] = (i * 17u) % Pages;
        table[Pages + i] = (i * 17u + 1u) % Pages;
    }
    const auto history = bf16(size_t(Layers) * Pages * P * K, 0.0005f);
    auto* ref_k = d.upload(history);
    auto* ref_v = d.upload(history);

    Plamo3MegakernelArgs a{};
    a.eps = 1e-6f;
    a.input = d.upload(bf16(H, 0.001f));
    a.output = d.alloc<bf16_t>(H);
    a.weights = d.upload(weights);
    a.params = d.upload(params);
    a.positions = pos_dev;
    a.slots = slot_dev;
    a.workspace = d.alloc<uint8_t>(Bytes);
    a.workspace_bytes = Bytes;
    a.table = {d.upload(table), 2, Pages};
    a.kv = {d.upload(history), d.upload(history), P, Pages, Layers, 4, 128, K, P * K, Pages * P * K};
    a.error_word = err;
    for (uint32_t i = 0; i < Layers; ++i) {
        auto& l = a.layers[i];
        for (uint32_t j = 0; j < 7u; ++j) {
            l.bits[j] = (j == PlamoQ || j == PlamoO) && i % 2u == 0 ? 5 : 4;
            l.weights[j] = j + (l.bits[j] == 5 ? 7u : 0u);
            l.splits[j] = static_cast<uint8_t>(
                exl3_mul24_gemm_splits(1, Widths[j], InWidths[j], 4096u, l.bits[j]));
        }
        for (uint32_t j = 0; j < 6u; ++j) l.params[j] = j;
        l.rope = rope + (i == 7 ? 64u : 0u);
        l.rope_scale = i == 7 ? 1.f + 0.1f * std::log(256.f) : 1.f;
    }
    auto ref = a;
    ref.output = d.alloc<bf16_t>(H);
    ref.kv.k_pool = ref_k;
    ref.kv.v_pool = ref_v;
    Reference reference(d, weights, params, stream);

    for (uint32_t count : {1u, Layers}) {
        a.layer_count = ref.layer_count = count;
        hipGraph_t graph = nullptr;
        hipGraphExec_t executable = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        check(launch_plamo3_megakernel(a, stream));
        check(hipStreamEndCapture(stream, &graph));
        check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        check(hipGraphDestroy(graph));
        for (uint32_t pos : {0u, 1u, 15u, 16u, 127u, 2046u, 2047u, 0u, 1u}) {
            const uint32_t slot = pos >= 127u ? 1u : 0u;
            check(hipMemcpy(pos_dev, &pos, sizeof(pos), hipMemcpyHostToDevice));
            check(hipMemcpy(slot_dev, &slot, sizeof(slot), hipMemcpyHostToDevice));
            if (pos == 0 || pos == 15) check(launch_plamo3_megakernel(a, stream));
            else check(hipGraphLaunch(executable, stream));
            const uint32_t page = table[slot * Pages + pos / P];
            reference.run(ref, page, pos);
            check(hipStreamSynchronize(stream));
            check(fetch(err, 1)[0] == 0u, "device error word");
            compare(ref.output, a.output, H, "hidden", count, pos, slot);
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t off = uint64_t(i) * a.kv.elems_per_layer + page * a.kv.elems_per_page +
                                     (pos % P) * K;
                compare(ref.kv.k_pool + off, a.kv.k_pool + off, K, "K", count, pos, slot);
                compare(ref.kv.v_pool + off, a.kv.v_pool + off, K, "V", count, pos, slot);
            }
        }
        check(hipGraphExecDestroy(executable));
    }
    execution::HostExecutionContext ctx{};
    ctx.actual_rows = ctx.num_requests = ctx.num_decode_requests = 1u;
    ctx.spec.max_visible_tokens = kPlamo3MaxVisible;
    check(setenv("SHELF_PLAMO3_MEGAKERNEL", "0", 1) == 0, "disable candidate");
    check(!plamo3::plamo3_megakernel_eligible(ctx), "disabled fallback");
    check(setenv("SHELF_PLAMO3_MEGAKERNEL", "1", 1) == 0, "enable candidate");
    check(plamo3::plamo3_megakernel_eligible(ctx), "BF16 at window boundary");
    ctx.tp_size = 2;
    check(!plamo3::plamo3_megakernel_eligible(ctx), "tensor parallel fallback");
    ctx.tp_size = 0;
    ctx.prefix_capture_count = 1;
    check(!plamo3::plamo3_megakernel_eligible(ctx), "prefix capture fallback");
    ctx.prefix_capture_count = 0;
    ctx.mrope_pos_3d = reinterpret_cast<const uint32_t*>(1);
    check(!plamo3::plamo3_megakernel_eligible(ctx), "multimodal RoPE fallback");
    ctx.mrope_pos_3d = nullptr;
    ctx.mm_embed_count = 1;
    check(!plamo3::plamo3_megakernel_eligible(ctx), "multimodal embedding fallback");
    ctx.mm_embed_count = 0;
    ctx.spec.qsa_replay.rows = 1;
    check(!plamo3::plamo3_megakernel_eligible(ctx), "speculative replay fallback");
    ctx.spec.qsa_replay.rows = 0;
    ctx.num_prefill_requests = 1;
    check(!plamo3::plamo3_megakernel_eligible(ctx), "prefill fallback");
    ctx.num_prefill_requests = 0;
    ++ctx.spec.max_visible_tokens;
    check(!plamo3::plamo3_megakernel_eligible(ctx), "beyond window fallback");
    --ctx.spec.max_visible_tokens;
    for (auto dtype : {KVCacheDType::FP8_E4M3, KVCacheDType::ROTG4}) {
        ctx.model_state.kv_dtype = static_cast<uint32_t>(dtype);
        check(!plamo3::plamo3_megakernel_eligible(ctx), "quantized KV fallback");
    }
    check(hipStreamDestroy(stream));
    std::puts("PLaMo-3 persistent decode: hidden and KV bit-exact");
    return 0;
}
