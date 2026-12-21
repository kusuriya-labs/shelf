#include <shelf/models/plamo3/kernels/megakernel.h>
#include <shelf/kernels/fused/silu_scale.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/linear/bf16.h>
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
constexpr uint32_t H = 1536, Q = 2048, K = 128, F = 6144;
constexpr uint32_t P = 16, Pages = 4, Layers = 1;
constexpr uint32_t Bytes = kPlamo3MegakernelWorkspaceBytes08;
constexpr uint32_t QKV = Q + 2u * K;
constexpr uint32_t GU = 2u * F;

void check_impl(bool ok, const char* msg, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, msg);
        std::exit(1);
    }
}

void check_impl(hipError_t err, int line) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, hipGetErrorString(err));
        std::exit(1);
    }
}

#define check(...) check_impl(__VA_ARGS__, __LINE__)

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

float as_float(const bf16_t& value) {
    return std::bit_cast<float>(uint32_t(value.data) << 16u);
}

void compare(const bf16_t* a, const bf16_t* b, size_t n, const char* tag) {
    const auto x = fetch(a, n);
    const auto y = fetch(b, n);
    size_t count = 0;
    float delta = 0.f;
    for (size_t i = 0; i < n; ++i) {
        count += x[i].data != y[i].data;
        delta = std::max(delta, std::abs(as_float(x[i]) - as_float(y[i])));
    }
    if (count)
        std::fprintf(stderr, "%s: differing=%zu/%zu max_abs=%g\n", tag, count, n, delta);
    check(count == 0, tag);
}

struct alignas(256) WorkspaceView {
    uint32_t arrival;
    uint32_t epoch;
    alignas(16) bf16_t hidden[H];
    alignas(16) bf16_t norm[H];
    alignas(16) bf16_t residual[H];
    alignas(16) bf16_t dense[H];
    alignas(16) bf16_t q[Q];
    alignas(16) bf16_t k[K];
    alignas(16) bf16_t v[K];
    alignas(16) bf16_t q_rot[Q];
    alignas(16) bf16_t context[Q];
    alignas(16) bf16_t gate[F];
    alignas(16) bf16_t up[F];
    alignas(16) int8_t codes[3][F];
    alignas(16) float scales[3][F / 128u];
    alignas(16) float accum[32u * F];
};

struct Reference {
    Device& d;
    const std::vector<runtime::WeightSlot>& weights;
    const std::vector<runtime::StaticParameterSlot>& params;
    bf16_t *norm, *qkv, *kvraw, *q, *k, *v, *qn, *kn, *qr, *kr;
    bf16_t *context, *o, *post, *attn_res, *pre_mlp, *gu, *gate, *up;
    bf16_t *silu, *product, *down, *post_mlp;
    hipStream_t stream;

    Reference(Device& device, const std::vector<runtime::WeightSlot>& w,
              const std::vector<runtime::StaticParameterSlot>& p, hipStream_t s)
        : d(device), weights(w), params(p),
          norm(d.alloc<bf16_t>(H)), qkv(d.alloc<bf16_t>(QKV)), kvraw(d.alloc<bf16_t>(2u * K)),
          q(d.alloc<bf16_t>(Q)), k(d.alloc<bf16_t>(K)), v(d.alloc<bf16_t>(K)),
          qn(d.alloc<bf16_t>(Q)), kn(d.alloc<bf16_t>(K)), qr(d.alloc<bf16_t>(Q)),
          kr(d.alloc<bf16_t>(K)), context(d.alloc<bf16_t>(Q)), o(d.alloc<bf16_t>(H)),
          post(d.alloc<bf16_t>(H)), attn_res(d.alloc<bf16_t>(H)), pre_mlp(d.alloc<bf16_t>(H)),
          gu(d.alloc<bf16_t>(GU)), gate(d.alloc<bf16_t>(F)), up(d.alloc<bf16_t>(F)),
          silu(d.alloc<bf16_t>(F)), product(d.alloc<bf16_t>(F)), down(d.alloc<bf16_t>(H)),
          post_mlp(d.alloc<bf16_t>(H)), stream(s) {}

    const bf16_t* param(uint32_t p) const {
        return static_cast<const bf16_t*>(params[p].device_ptr);
    }

    void gemm(uint32_t weight, const bf16_t* input, bf16_t* output, uint32_t n, uint32_t k) {
        const Bf16GemmConfig config{Bf16GemmConfigId::ExactRows, 1u};
        check(launch_gemm_bf16(config, static_cast<const bf16_t*>(weights[weight].payload.bf16.data),
                               input, output, Bf16GemmOutputDType::BF16, 1u, n, k, k, n, stream));
    }

    void norm_row(const bf16_t* input, uint32_t parameter, bf16_t* output, uint32_t features,
                  uint32_t group, float offset) {
        check(launch_rmsnorm_offset_bf16(input, param(parameter), output, 1u, features, group,
                                         features, features, features == group, 1e-6f, offset,
                                         stream, false));
    }

    void run(const Plamo3MegakernelArgs& a, uint32_t page, uint32_t pos) {
        norm_row(a.input, 0, norm, H, H, 1.f);
        gemm(0, norm, qkv, QKV, H);
        check(launch_split_uneven_bf16(qkv, QKV, q, Q, kvraw, 2u * K, 1u, Q, 2u * K, stream));
        check(launch_split_bf16(kvraw, 2u * K, k, K, v, K, 1u, K,
                                ElementwiseSplitLayout::Halves, 0u, stream));
        norm_row(q, 1, qn, Q, 128u, 1.f);
        norm_row(k, 2, kn, K, 128u, 1.f);
        check(launch_rope_bf16_rounded(qn, Q, qr, Q, a.positions, 1u, Q, 128u, 128u,
                                       1.f, a.layers[0].rope, a.layers[0].rope_scale, stream));
        check(launch_rope_bf16_rounded(kn, K, kr, K, a.positions, 1u, K, 128u, 128u,
                                       1.f, a.layers[0].rope, a.layers[0].rope_scale, stream));
        const uint64_t offset = page * a.kv.elems_per_page + (pos % P) * K;
        check(hipMemcpyAsync(a.kv.k_pool + offset, kr, K * sizeof(bf16_t),
                             hipMemcpyDeviceToDevice, stream));
        check(hipMemcpyAsync(a.kv.v_pool + offset, v, K * sizeof(bf16_t),
                             hipMemcpyDeviceToDevice, stream));
        PagedAttentionCommonArgs p{};
        p.q = qr;
        p.output = context;
        p.q_row_stride = p.output_row_stride = Q;
        p.row_sequence_slots = a.slots;
        p.row_positions = a.positions;
        p.block_tables = a.table.block_tables;
        p.block_table_stride = a.table.block_table_stride;
        p.max_sequences = a.table.max_sequences;
        p.rows = 1;
        p.layer = 0;
        p.page_tokens = P;
        p.num_pages = a.kv.num_pages;
        p.num_attention_layers = 1;
        p.q_heads = Q / 128u;
        p.kv_heads = K / 128u;
        p.head_dim = 128;
        p.elems_per_token = K;
        p.elems_per_page = a.kv.elems_per_page;
        p.elems_per_layer = a.kv.elems_per_layer;
        p.scale = 1.f / std::sqrt(128.f);
        check(launch_attention_paged_bf16(p, a.kv.k_pool, a.kv.v_pool, stream));
        gemm(1, context, o, H, Q);
        norm_row(o, 3, post, H, H, 0.2f);
        check(launch_residual_add_bf16(a.input, H, post, H, attn_res, H, 1u, H, stream));
        norm_row(attn_res, 4, pre_mlp, H, H, 1.f);
        gemm(2, pre_mlp, gu, GU, H);
        check(launch_split_bf16(gu, GU, gate, F, up, F, 1u, F,
                                ElementwiseSplitLayout::Halves, 0u, stream));
        check(launch_silu_bf16(gate, F, silu, F, 1u, F, 1.f, stream));
        check(launch_mul_bf16(silu, F, up, F, product, F, 1u, F, stream));
        gemm(3, product, down, H, F);
        norm_row(down, 5, post_mlp, H, H, 0.08944272249999159f);
        check(launch_residual_add_bf16(attn_res, H, post_mlp, H, a.output, H, 1u, H, stream));
    }
};

}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    check(hipSetDevice(0));
    check(plamo3_megakernel_supported(kPlamo3Geometry08, true), "0.8B BF16 cooperative launch");
    hipStream_t stream = nullptr;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Device d;
    std::mt19937 rng(749);
    auto bf16 = [&](size_t n, float scale) {
        std::vector<bf16_t> values(n);
        for (auto& value : values)
            value = bf16_t{f32_to_bf16_rne(float(int32_t(rng() % 2001u) - 1000) * scale)};
        return values;
    };

    const uint32_t rows[] = {QKV, H, GU, H};
    const uint32_t cols[] = {H, Q, H, F};
    std::vector<runtime::WeightSlot> weights;
    for (uint32_t i = 0; i < 4; ++i) {
        auto values = bf16(size_t(rows[i]) * cols[i], 0.0007f);
        runtime::WeightSlot weight{};
        weight.rows = rows[i];
        weight.cols = cols[i];
        weight.k_padded = cols[i];
        weight.experts = 1u;
        weight.format = quantization::WeightFormat::Bf16;
        weight.payload.bf16.data = d.upload(values);
        weight.payload.bf16.bytes = values.size() * sizeof(bf16_t);
        weights.push_back(weight);
    }
    std::vector<runtime::StaticParameterSlot> params;
    for (uint32_t n : {H, 128u, 128u, H, H, H})
        params.push_back({d.upload(bf16(n, 0.00004f)), n, runtime::ValueDType::BF16});
    auto* weights_dev = d.upload(weights);
    auto* params_dev = d.upload(params);

    auto* rope = d.alloc<double>(64);
    check(launch_rope_inv_freq_f32_init(rope, 64, 1000000.f, 256.f, 4096, 32.f, 1.f, true, stream));
    auto* pos_dev = d.alloc<uint32_t>(1);
    auto* slot_dev = d.alloc<uint32_t>(1);
    auto* err = d.upload(std::vector<uint32_t>{0});
    std::vector<uint32_t> table{Pages - 1u, 1u, 2u, 0u};
    auto* table_dev = d.upload(table);
    const auto history = bf16(size_t(Pages) * P * K, 0.0005f);
    auto* k_pool = d.upload(history);
    auto* v_pool = d.upload(history);
    auto* ref_k = d.upload(history);
    auto* ref_v = d.upload(history);

    Plamo3MegakernelArgs a{};
    a.geometry = kPlamo3Geometry08;
    a.flags = kPlamo3Bf16;
    a.layer_count = Layers;
    a.eps = 1e-6f;
    a.weights = weights_dev;
    a.params = params_dev;
    a.input = d.upload(bf16(H, 0.001f));
    a.output = d.alloc<bf16_t>(H);
    a.positions = pos_dev;
    a.slots = slot_dev;
    a.workspace = d.alloc<uint8_t>(Bytes);
    a.workspace_bytes = Bytes;
    a.table = {table_dev, 1u, Pages};
    a.kv = {k_pool, v_pool, P, Pages, Layers, K / 128u, 128u, K, P * K, Pages * P * K};
    a.error_word = err;
    auto& l = a.layers[0];
    l.bf16 = 1u;
    l.grouped_qkv = 1u;
    l.grouped_mlp = 1u;
    l.weights[PlamoQ] = l.weights[PlamoK] = l.weights[PlamoV] = 0u;
    l.weights[PlamoO] = 1u;
    l.weights[PlamoGate] = l.weights[PlamoUp] = 2u;
    l.weights[PlamoDown] = 3u;
    for (uint32_t i = 0; i < 6; ++i) l.params[i] = i;
    l.rope = rope;
    l.rope_scale = 1.f + 0.1f * std::log(256.f);

    auto ref = a;
    ref.output = d.alloc<bf16_t>(H);
    ref.kv.k_pool = ref_k;
    ref.kv.v_pool = ref_v;
    Reference reference(d, weights, params, stream);
    // Cross a KV page boundary and exercise the standard BF16 head-norm reduction.
    const uint32_t pos = 23u;
    const uint32_t page = table[pos / P];
    check(hipMemcpy(pos_dev, &pos, sizeof(pos), hipMemcpyHostToDevice));
    const uint32_t slot = 0u;
    check(hipMemcpy(slot_dev, &slot, sizeof(slot), hipMemcpyHostToDevice));
    check(launch_plamo3_megakernel(a, stream));
    check(hipStreamSynchronize(stream));
    check(fetch(err, 1)[0] == 0u, "device error word");
    reference.run(ref, page, pos);
    check(hipStreamSynchronize(stream));

    const auto* w = reinterpret_cast<const WorkspaceView*>(a.workspace);
    compare(w->q_rot, reference.qr, Q, "q_rot");
    compare(w->context, reference.context, Q, "context");
    compare(w->residual, reference.attn_res, H, "attention_residual");
    compare(w->norm, reference.pre_mlp, H, "pre_mlp_norm");
    compare(reinterpret_cast<const bf16_t*>(w->accum), reference.gu, GU, "fused_gate_up");
    compare(reinterpret_cast<const bf16_t*>(w->codes), reference.product, F, "mlp_product");
    compare(w->dense, reference.down, H, "down");
    compare(a.output, ref.output, H, "hidden");
    const uint64_t offset = page * a.kv.elems_per_page + (pos % P) * K;
    compare(a.kv.k_pool + offset, ref.kv.k_pool + offset, K, "K");
    compare(a.kv.v_pool + offset, ref.kv.v_pool + offset, K, "V");
    check(hipStreamDestroy(stream));
    std::puts("PLaMo-3 BF16 persistent decode: hidden, workspace, and KV bit-exact");
    return 0;
}
