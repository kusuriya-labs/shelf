#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/moe/hybrid_decode.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {
using namespace shelf::kernel;
using shelf::bf16_t;
using Request = shelf::runtime::DeviceRequestDescriptor;

void hip_ok(hipError_t status) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "%s\n", hipGetErrorString(status));
    std::exit(1);
}

struct Buffers {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t count) {
        T* p;
        hip_ok(hipMalloc(&p, count * sizeof(T)));
        ptrs.push_back(p);
        hip_ok(hipMemset(p, 0, count * sizeof(T)));
        return p;
    }
    ~Buffers() {
        for (auto it = ptrs.rbegin(); it != ptrs.rend(); ++it) hip_ok(hipFree(*it));
    }
};

template<class T> void put(T* ptr, const T* input, size_t count) {
    hip_ok(hipMemcpy(ptr, input, count * sizeof(T), hipMemcpyHostToDevice));
}

template<class T> bool same(const char* name, T* a, T* b, size_t n) {
    std::vector<T> x(n), y(n);
    hip_ok(hipMemcpy(x.data(), a, n * sizeof(T), hipMemcpyDeviceToHost));
    hip_ok(hipMemcpy(y.data(), b, n * sizeof(T), hipMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), n * sizeof(T)) == 0) return true;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += std::memcmp(&x[i], &y[i], sizeof(T)) != 0;
    std::fprintf(stderr, "%s: %zu/%zu mismatches\n", name, bad, n);
    return false;
}

void fill(bf16_t* ptr, size_t count, uint32_t seed) {
    std::vector<bf16_t> input(count);
    for (auto& value : input) {
        seed = 1664525u * seed + 1013904223u;
        const float f = (static_cast<int32_t>((seed >> 20u) & 4095u) - 2048) / 2048.f;
        auto u = std::bit_cast<uint32_t>(f);
        value = bf16_t{static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16u)};
    }
    put(ptr, input.data(), count);
}

template<class F> hipGraphExec_t capture(hipStream_t stream, F launch) {
    hipGraph_t graph;
    hipGraphExec_t exec;
    hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    launch();
    hip_ok(hipStreamEndCapture(stream, &graph));
    hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    hip_ok(hipGraphDestroy(graph));
    return exec;
}

bool conv(hipStream_t stream, Buffers& b) {
    constexpr uint32_t d = 8192u, layer_stride = 3u * d, slot_stride = 2u * layer_stride;
    auto* req = b.alloc<Request>(1);
    auto* input = b.alloc<bf16_t>(d);
    auto* weight = b.alloc<bf16_t>(4u * d);
    auto* ref_state = b.alloc<bf16_t>(2u * slot_stride);
    auto* got_state = b.alloc<bf16_t>(2u * slot_stride);
    auto* conv_out = b.alloc<float>(d);
    auto* ref = b.alloc<bf16_t>(d);
    auto* got = b.alloc<bf16_t>(d);
    fill(weight, 4u * d, 1u);
    fill(ref_state, 2u * slot_stride, 2u);
    hip_ok(hipMemcpy(got_state, ref_state, 2u * slot_stride * sizeof(bf16_t), hipMemcpyDeviceToDevice));
    GdnConv1dArgs a{};
    a.input = input;
    a.output = conv_out;
    a.conv_weight = weight;
    a.conv_state = got_state;
    a.requests = req;
    a.num_requests = a.actual_rows = a.max_request_rows = 1u;
    a.input_row_stride = a.output_row_stride = a.conv_dim = d;
    a.conv_history = 3u;
    a.state_index = 1u;
    a.max_sequences = 2u;
    a.conv_slot_stride = slot_stride;
    a.conv_layer_stride = layer_stride;
    a.conv_history_stride = d;
    const auto graph = capture(stream, [&] { hip_ok(launch_moe_hybrid_conv_silu(a, got, stream)); });
    a.conv_state = ref_state;
    bool ok = true;
    for (uint32_t i = 0; i < 5; ++i) {
        Request desc{};
        desc.request_handle.slot = (i + 1u) % 2u;
        desc.row_count = 1u;
        put(req, &desc, 1);
        fill(input, d, 3u + i);
        hip_ok(launch_gdn_conv1d_bf16_f32(a, stream));
        hip_ok(launch_silu_f32_bf16(conv_out, d, ref, d, 1u, d, stream));
        hip_ok(hipGraphLaunch(graph, stream));
        hip_ok(hipStreamSynchronize(stream));
        ok &= same("conv + SiLU", ref, got, d);
        ok &= same("all GDN histories", ref_state, got_state, 2u * slot_stride);
    }
    hip_ok(hipGraphExecDestroy(graph));
    return ok;
}

hipError_t norm(const void* input, const bf16_t* w, void* output, RmsNormDataType in,
                RmsNormDataType out, RmsNormWeightLayout layout, RmsNormWeightMode mode,
                uint32_t d, uint32_t group, hipStream_t stream) {
    return launch_rmsnorm(input, in, w, RmsNormDataType::BF16, layout, mode,
                         output, out, 1u, d, group, d, d, 1e-6f, stream);
}

bool attn(hipStream_t stream, Buffers& b) {
    constexpr uint32_t q = 4096u, k = 512u, page = 16u, pages = 4u, pool = pages * page * k;
    auto* qg = b.alloc<bf16_t>(2u * q);
    auto* key = b.alloc<bf16_t>(k);
    auto* val = b.alloc<bf16_t>(k);
    auto* qw = b.alloc<bf16_t>(256u);
    auto* kw = b.alloc<bf16_t>(256u);
    auto* query = b.alloc<bf16_t>(q);
    auto* gate = b.alloc<bf16_t>(q);
    auto* query_ref = b.alloc<bf16_t>(q);
    auto* gate_ref = b.alloc<bf16_t>(q);
    auto* q_split = b.alloc<bf16_t>(q);
    auto* q_norm = b.alloc<float>(q);
    auto* k_norm = b.alloc<float>(k);
    auto* k_rope = b.alloc<bf16_t>(k);
    auto* kp = b.alloc<bf16_t>(pool);
    auto* vp = b.alloc<bf16_t>(pool);
    auto* kp_ref = b.alloc<bf16_t>(pool);
    auto* vp_ref = b.alloc<bf16_t>(pool);
    auto* freq = b.alloc<double>(32);
    auto* slot = b.alloc<uint32_t>(1);
    auto* pos = b.alloc<uint32_t>(1);
    auto* tables = b.alloc<uint32_t>(4);
    const uint32_t mapping[] = {1u, 3u, 0u, 2u};
    put(tables, mapping, 4);
    hip_ok(launch_rope_inv_freq_init(freq, 32u, 10000000.f, stream));
    fill(qw, 256u, 1u);
    fill(kw, 256u, 2u);
    KvAppendCommonArgs kv{k_rope, val, k, k, slot, pos, tables,
                          2u, 2u, 1u, 0u, page, pages, 1u, 2u, 256u, k, page * k, pool};
    MoeHybridAttnPrep a{qg, key, qw, kw, query, gate, kp, vp, freq, freq, pos, pos,
                        kv, 1e-6f, 1e-6f, 1.f, 1.f};
    const auto graph = capture(stream, [&] { hip_ok(launch_moe_hybrid_attn_prep(a, stream)); });
    bool ok = true;
    for (uint32_t i = 0; i < 5; ++i) {
        const uint32_t s = (i + 1u) % 2u, p = 14u + i;
        put(slot, &s, 1);
        put(pos, &p, 1);
        fill(qg, 2u * q, 11u + i);
        fill(key, k, 21u + i);
        fill(val, k, 31u + i);
        hip_ok(launch_split_bf16(qg, 2u * q, q_split, q, gate_ref, q, 1u, q,
                                 ElementwiseSplitLayout::InterleavedHeads, 256u, stream));
        using D = RmsNormDataType;
        using L = RmsNormWeightLayout;
        using M = RmsNormWeightMode;
        hip_ok(norm(q_split, qw, q_norm, D::BF16, D::F32, L::PER_GROUP, M::ONE_PLUS, q, 256u, stream));
        hip_ok(norm(key, kw, k_norm, D::BF16, D::F32, L::PER_GROUP, M::ONE_PLUS, k, 256u, stream));
        hip_ok(launch_rope_f32_bf16_pair(q_norm, q, query_ref, q, pos, 1u, q, 256u, 64u,
                                         10000000.f, freq, 1.f, stream));
        hip_ok(launch_rope_f32_bf16_pair(k_norm, k, k_rope, k, pos, 1u, k, 256u, 64u,
                                         10000000.f, freq, 1.f, stream));
        hip_ok(launch_kv_append_bf16(kv, kp_ref, vp_ref, stream));
        hip_ok(hipGraphLaunch(graph, stream));
        hip_ok(hipStreamSynchronize(stream));
        ok &= same("attention query", query_ref, query, q);
        ok &= same("attention gate", gate_ref, gate, q);
        ok &= same("all attention K pages", kp_ref, kp, pool);
        ok &= same("all attention V pages", vp_ref, vp, pool);
    }
    hip_ok(hipGraphExecDestroy(graph));
    return ok;
}

bool output_inputs(hipStream_t stream, Buffers& b) {
    constexpr uint32_t d = 4096u, groups = d / 128u;
    auto* gate = b.alloc<bf16_t>(d);
    auto* w = b.alloc<bf16_t>(2048u);
    auto* input = b.alloc<float>(d);
    auto* normed = b.alloc<float>(d);
    auto* activation = b.alloc<float>(d);
    auto* product = b.alloc<bf16_t>(d);
    auto* ref_codes = b.alloc<int8_t>(d);
    auto* got_codes = b.alloc<int8_t>(d);
    auto* ref_scale = b.alloc<float>(groups);
    auto* got_scale = b.alloc<float>(groups);
    auto* suh = b.alloc<uint16_t>(d);
    auto* x = b.alloc<bf16_t>(2048u);
    auto* y = b.alloc<bf16_t>(2048u);
    auto* ref_sum = b.alloc<bf16_t>(2048u);
    auto* got_sum = b.alloc<bf16_t>(2048u);
    auto* ref_norm = b.alloc<bf16_t>(2048u);
    auto* got_norm = b.alloc<bf16_t>(2048u);
    fill(gate, d, 91u);
    fill(w, 2048u, 92u);
    fill(x, 2048u, 93u);
    fill(y, 2048u, 94u);
    std::vector<float> data(d);
    std::vector<uint16_t> scales(d);
    uint32_t seed = 21u;
    for (uint32_t i = 0; i < d; ++i) {
        seed = 1664525u * seed + 1013904223u;
        data[i] = (static_cast<int32_t>(seed >> 20u) - 2048) / 773.f;
        scales[i] = (seed & 1u) ? 0x3c00u : 0xbc00u;
    }
    put(input, data.data(), d);
    put(suh, scales.data(), d);
    using D = RmsNormDataType;
    using L = RmsNormWeightLayout;
    using M = RmsNormWeightMode;
    hip_ok(launch_residual_add_bf16(x, 2048u, y, 2048u, ref_sum, 2048u, 1u, 2048u, stream));
    hip_ok(norm(ref_sum, w, ref_norm, D::BF16, D::BF16, L::PER_FEATURE, M::ONE_PLUS,
                2048u, 2048u, stream));
    hip_ok(launch_moe_hybrid_residual_norm(x, y, got_sum, w, got_norm, 1e-6f, stream));
    hip_ok(hipStreamSynchronize(stream));
    bool ok = same("residual sum", ref_sum, got_sum, 2048u);
    ok &= same("pre-MoE norm", ref_norm, got_norm, 2048u);
    PlamoExl3ProjectionGroup projection{};
    projection.count = 2u;
    for (uint32_t i = 0; i < projection.count; ++i) {
        projection.p[i].suh = suh + i * 2048u;
        projection.p[i].codes = got_codes + i * 2048u;
        projection.p[i].scales = got_scale + i * 16u;
    }
    hip_ok(launch_moe_hybrid_norm_rotate(projection, ref_sum, w, got_norm, 1e-6f, stream));
    for (uint32_t i = 0; i < projection.count; ++i)
        hip_ok(launch_exl3_mul24_rotate_quantize(ref_norm, 2048u, projection.p[i].suh,
            ref_codes + i * 2048u, ref_scale + i * 16u, 1u, 2048u, 2048u,
            16u * sizeof(float), stream));
    hip_ok(hipStreamSynchronize(stream));
    ok &= same("projection RMSNorm", ref_norm, got_norm, 2048u);
    ok &= same("projection input codes", ref_codes, got_codes, d);
    ok &= same("projection input scales", ref_scale, got_scale, groups);
    for (const auto& [gdn, sigmoid] : {std::pair{true, false}, {true, true}, {false, true}}) {
        if (sigmoid) {
            hip_ok(launch_sigmoid_bf16_f32(gate, d, activation, d, 1u, d, stream));
        } else {
            hip_ok(launch_silu_bf16_f32(gate, d, activation, d, 1u, d, stream));
        }
        if (gdn) {
            hip_ok(norm(input, w, normed, D::F32, D::F32, L::PER_GROUP, M::DIRECT, d, 128u, stream));
            hip_ok(launch_moe_hybrid_gdn_rotate({input, gate, w, d, d, 1e-6f, true, sigmoid},
                                               suh, got_codes, got_scale, stream));
        } else {
            hip_ok(launch_moe_hybrid_attn_rotate({input, gate, d, d, true},
                                                suh, got_codes, got_scale, stream));
        }
        hip_ok(launch_mul_f32_f32_bf16(gdn ? normed : input, d, activation, d, product, d, 1u, d, stream));
        hip_ok(launch_exl3_mul24_rotate_quantize(
            product, d, suh, ref_codes, ref_scale, 1u, d, d, groups * sizeof(float), stream));
        hip_ok(hipStreamSynchronize(stream));
        ok &= same(gdn ? "GDN codes" : "attention codes", ref_codes, got_codes, d);
        ok &= same(gdn ? "GDN scales" : "attention scales", ref_scale, got_scale, groups);
    }
    return ok;
}

}

int main() {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    hipStream_t stream;
    hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Buffers buffers;
    const bool conv_ok = conv(stream, buffers);
    const bool attn_ok = attn(stream, buffers);
    const bool output_ok = output_inputs(stream, buffers);
    hip_ok(hipStreamDestroy(stream));
    return conv_ok && attn_ok && output_ok ? 0 : 1;
}
