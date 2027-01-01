#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/kernels/fused/attention/sr_kv.h>
#include <shelf/kernels/fused/detail/sr_kv_common.h>
#include <shelf/kernels/fused/kv_append_sr_kv.h>
#include <shelf/kernels/kv_types.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using shelf::bf16_t;
using shelf::gpu::GpuArena;
using shelf::kernel::KvAppendCommonArgs;
using shelf::kernel::KVCacheDType;
using shelf::kernel::PagedAttentionCommonArgs;
using shelf::kernel::PagedAttentionOutputDType;
using shelf::kernel::SrKvAppendDeviceView;
using shelf::kernel::SrKvAttentionDeviceView;
using shelf::kernel::SrKVCacheFormat;
using shelf::kernel::SrKVSeedMode;
using shelf::kernel::launch_attention_paged_sr_kv_prefill;
using shelf::kernel::launch_attention_paged_sr_kv_prefill_splitkv;
using shelf::kernel::launch_attention_paged_sr_kv_reduce;
using shelf::kernel::launch_attention_paged_sr_kv_split;
using shelf::kernel::launch_kv_append_sr_kv;
using shelf::kernel::launch_sr_kv_pv_parity_probe;
using shelf::kernel::launch_sr_kv_qk_parity_probe;
using shelf::kernel::sr_kv_plane_page_bytes;
using shelf::kernel::detail::sr_kv::host_decode_k_page_tok_u8;
using shelf::kernel::detail::sr_kv::host_decode_v_page_tok_f16;
using shelf::kernel::detail::sr_kv::host_encode_rotated_vec_to_page;
using shelf::state::PagedKVPool;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", msg);
    }
}

bool hip_ok(hipError_t err, const char* msg) {
    if (err == hipSuccess) return true;
    ++g_failures;
    std::printf("FAIL: %s (%s)\n", msg, hipGetErrorString(err));
    return false;
}

bf16_t to_bf16(float x) {
    return bf16_t{__bfloat16_as_ushort(__float2bfloat16(x))};
}

float from_bf16(bf16_t x) {
    return __bfloat162float(__ushort_as_bfloat16(x.data));
}

float det_rand(uint32_t seed) {
    uint32_t x = seed * 747796405u + 2891336453u;
    x ^= x >> 16u;
    x *= 0x27d4eb2du;
    x ^= x >> 15u;
    return static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

double rel_l2(const std::vector<float>& ref, const std::vector<float>& cand) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(cand[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

void run_gate1_wmma_parity() {
    for (uint32_t hd : {128u, 256u}) {
        for (uint32_t bits : {3u, 4u}) {
            for (SrKVSeedMode mode : {SrKVSeedMode::Indep5, SrKVSeedMode::Ov424}) {
                const uint32_t plane_bytes = sr_kv_plane_page_bytes(bits, hd);
                std::vector<uint8_t> k_page(plane_bytes, 0u);
                std::vector<uint8_t> v_page(plane_bytes, 0u);
                std::vector<float> rot(hd);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    for (uint32_t d = 0u; d < hd; ++d) {
                        rot[d] = (t == 7u) ? 0.0f : (det_rand(1000u + t * 503u + d * 17u + bits * 7u) * 1.4f);
                    }
                    host_encode_rotated_vec_to_page(rot.data(), hd, t, false, bits, mode, k_page.data());
                    for (uint32_t d = 0u; d < hd; ++d) {
                        rot[d] = (t == 11u) ? 0.0f : (det_rand(5000u + t * 389u + d * 29u + bits * 13u) * 1.2f);
                    }
                    host_encode_rotated_vec_to_page(rot.data(), hd, t, true, bits, mode, v_page.data());
                }

                std::vector<uint8_t> k_u8(16u * hd, 0u);
                std::vector<float> k_svec(16u, 0.0f);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    host_decode_k_page_tok_u8(k_page.data(), hd, t, bits, mode, k_u8.data() + t * hd, k_svec[t]);
                }

                std::vector<int8_t> q_i8(16u * hd, 0);
                std::vector<int32_t> q_rsum(16u, 0);
                for (uint32_t q = 0u; q < 16u; ++q) {
                    int32_t rs = 0;
                    for (uint32_t d = 0u; d < hd; ++d) {
                        int v = static_cast<int>(std::lrintf(det_rand(9000u + q * 313u + d * 11u) * 120.0f));
                        v = std::clamp(v, -127, 127);
                        q_i8[q * hd + d] = static_cast<int8_t>(v);
                        rs += v;
                    }
                    q_rsum[q] = rs;
                }

                std::vector<int32_t> qk_ref(256u, 0);
                for (uint32_t q = 0u; q < 16u; ++q) {
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        int32_t acc = 0;
                        for (uint32_t d = 0u; d < hd; ++d) {
                            acc += (static_cast<int32_t>(k_u8[t * hd + d]) - 128) *
                                   static_cast<int32_t>(q_i8[q * hd + d]);
                        }
                        qk_ref[q * 16u + t] = acc;
                    }
                }

                int8_t* d_qi8 = nullptr;
                int32_t* d_qrsum = nullptr;
                uint8_t* d_kpage = nullptr;
                int32_t* d_qkout = nullptr;
                if (!hip_ok(hipMalloc(&d_qi8, q_i8.size()), "malloc qi8") ||
                    !hip_ok(hipMalloc(&d_qrsum, q_rsum.size() * sizeof(int32_t)), "malloc qrsum") ||
                    !hip_ok(hipMalloc(&d_kpage, k_page.size()), "malloc kpage") ||
                    !hip_ok(hipMalloc(&d_qkout, 256u * sizeof(int32_t)), "malloc qkout")) {
                    return;
                }
                hip_ok(hipMemcpy(d_qi8, q_i8.data(), q_i8.size(), hipMemcpyHostToDevice), "h2d qi8");
                hip_ok(hipMemcpy(d_qrsum, q_rsum.data(), q_rsum.size() * sizeof(int32_t), hipMemcpyHostToDevice), "h2d qrsum");
                hip_ok(hipMemcpy(d_kpage, k_page.data(), k_page.size(), hipMemcpyHostToDevice), "h2d kpage");
                hip_ok(launch_sr_kv_qk_parity_probe(d_qi8, d_qrsum, d_kpage, d_qkout, hd, bits, mode, nullptr),
                       "launch qk parity");
                hip_ok(hipDeviceSynchronize(), "sync qk parity");
                std::vector<int32_t> qk_gpu(256u, 0);
                hip_ok(hipMemcpy(qk_gpu.data(), d_qkout, 256u * sizeof(int32_t), hipMemcpyDeviceToHost), "d2h qkout");
                int32_t max_qk_diff = 0;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    max_qk_diff = std::max(max_qk_diff, std::abs(qk_ref[i] - qk_gpu[i]));
                }
                char label[128];
                std::snprintf(label, sizeof(label), "Gate1 QK bit-exact hd=%u b=%u mode=%u (diff=%d)",
                              hd, bits, static_cast<unsigned>(mode), max_qk_diff);
                check(max_qk_diff == 0, label);
                (void)hipFree(d_qi8);
                (void)hipFree(d_qrsum);
                (void)hipFree(d_kpage);
                (void)hipFree(d_qkout);

                std::vector<float> v_unit(16u * hd, 0.0f);
                std::vector<float> v_svec(16u, 0.0f);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    host_decode_v_page_tok_f16(v_page.data(), hd, t, bits, mode, v_unit.data() + t * hd, v_svec[t]);
                }

                std::vector<_Float16> p_f16(256u);
                for (uint32_t q = 0u; q < 16u; ++q) {
                    float sum = 0.0f;
                    float w[16];
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        w[t] = std::exp(det_rand(12000u + q * 97u + t * 19u));
                        sum += w[t];
                    }
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        p_f16[q * 16u + t] = static_cast<_Float16>(w[t] / sum);
                    }
                }

                std::vector<float> pv_ref(16u * hd, 0.0f);
                for (uint32_t q = 0u; q < 16u; ++q) {
                    for (uint32_t d = 0u; d < hd; ++d) {
                        float acc = 0.0f;
                        for (uint32_t t = 0u; t < 16u; ++t) {
                            acc += static_cast<float>(p_f16[q * 16u + t]) * v_unit[t * hd + d];
                        }
                        pv_ref[q * hd + d] = acc;
                    }
                }

                _Float16* d_pf16 = nullptr;
                uint8_t* d_vpage = nullptr;
                float* d_pvout = nullptr;
                if (!hip_ok(hipMalloc(&d_pf16, p_f16.size() * sizeof(_Float16)), "malloc pf16") ||
                    !hip_ok(hipMalloc(&d_vpage, v_page.size()), "malloc vpage") ||
                    !hip_ok(hipMalloc(&d_pvout, 16u * hd * sizeof(float)), "malloc pvout")) {
                    return;
                }
                hip_ok(hipMemcpy(d_pf16, p_f16.data(), p_f16.size() * sizeof(_Float16), hipMemcpyHostToDevice), "h2d pf16");
                hip_ok(hipMemcpy(d_vpage, v_page.data(), v_page.size(), hipMemcpyHostToDevice), "h2d vpage");
                hip_ok(launch_sr_kv_pv_parity_probe(d_pf16, d_vpage, d_pvout, hd, bits, mode, nullptr),
                       "launch pv parity");
                hip_ok(hipDeviceSynchronize(), "sync pv parity");
                std::vector<float> pv_gpu(16u * hd, 0.0f);
                hip_ok(hipMemcpy(pv_gpu.data(), d_pvout, pv_gpu.size() * sizeof(float), hipMemcpyDeviceToHost), "d2h pvout");
                float max_pv_diff = 0.0f;
                for (std::size_t i = 0; i < pv_ref.size(); ++i) {
                    max_pv_diff = std::max(max_pv_diff, std::fabs(pv_ref[i] - pv_gpu[i]));
                }
                std::snprintf(label, sizeof(label), "Gate1 PV parity hd=%u b=%u mode=%u (diff=%.6g)",
                              hd, bits, static_cast<unsigned>(mode), max_pv_diff);
                check(max_pv_diff <= 1e-4f, label);
                (void)hipFree(d_pf16);
                (void)hipFree(d_vpage);
                (void)hipFree(d_pvout);
            }
        }
    }
}

void compute_fp64_attention_ref(
    const std::vector<bf16_t>& q_all,
    const std::vector<bf16_t>& k_all,
    const std::vector<bf16_t>& v_all,
    uint32_t q_rows,
    const std::vector<uint32_t>& q_positions,
    uint32_t q_heads,
    uint32_t kv_heads,
    uint32_t hd,
    uint32_t sliding_window,
    std::vector<float>& out_ref) {
    out_ref.assign(static_cast<std::size_t>(q_rows) * q_heads * hd, 0.0f);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    const uint32_t q_per_kv = q_heads / kv_heads;
    for (uint32_t r = 0u; r < q_rows; ++r) {
        const uint32_t qpos = q_positions[r];
        const uint32_t min_pos =
            (sliding_window != 0u && qpos + 1u > sliding_window) ? (qpos + 1u - sliding_window) : 0u;
        for (uint32_t qh = 0u; qh < q_heads; ++qh) {
            const uint32_t kvh = qh / q_per_kv;
            std::vector<double> scores(qpos - min_pos + 1u, 0.0);
            double m = -1e300;
            for (uint32_t p = min_pos; p <= qpos; ++p) {
                double dot = 0.0;
                for (uint32_t d = 0u; d < hd; ++d) {
                    const double qv = from_bf16(q_all[(r * q_heads + qh) * hd + d]);
                    const double kv = from_bf16(k_all[(p * kv_heads + kvh) * hd + d]);
                    dot += qv * kv;
                }
                const double s = dot * scale;
                scores[p - min_pos] = s;
                if (s > m) m = s;
            }
            double l = 0.0;
            for (double& s : scores) {
                s = std::exp(s - m);
                l += s;
            }
            for (uint32_t d = 0u; d < hd; ++d) {
                double acc = 0.0;
                for (uint32_t p = min_pos; p <= qpos; ++p) {
                    const double vv = from_bf16(v_all[(p * kv_heads + kvh) * hd + d]);
                    acc += (scores[p - min_pos] / l) * vv;
                }
                out_ref[(r * q_heads + qh) * hd + d] = static_cast<float>(acc);
            }
        }
    }
}

void generate_anisotropic_kv(
    uint32_t seq_len, uint32_t kv_heads, uint32_t hd, uint32_t rotary_dim,
    std::vector<bf16_t>& h_k, std::vector<bf16_t>& h_v) {
    h_k.resize(static_cast<std::size_t>(seq_len) * kv_heads * hd);
    h_v.resize(static_cast<std::size_t>(seq_len) * kv_heads * hd);
    for (uint32_t t = 0u; t < seq_len; ++t) {
        for (uint32_t h = 0u; h < kv_heads; ++h) {
            for (uint32_t d = 0u; d < hd; ++d) {
                if (t == 47u && h == 0u) {
                    h_k[(t * kv_heads + h) * hd + d] = to_bf16(0.0f);
                    h_v[(t * kv_heads + h) * hd + d] = to_bf16(0.0f);
                    continue;
                }
                const float mu_k = (d < rotary_dim) ? 0.0f : (2.5f * ((d & 1u) ? 1.0f : -1.0f));
                const float mu_v = 1.8f * ((d & 2u) ? 1.0f : -1.0f);
                float sig_k = (d == 5u) ? 0.001f : ((d % 16u == 0u) ? 4.5f : 0.6f);
                if (d < rotary_dim) {
                    const uint32_t half = rotary_dim / 2u;
                    const uint32_t base = (d < half) ? d : (d - half);
                    sig_k = (base % 8u == 0u) ? 3.5f : 0.55f;
                }
                const float sig_v = (d == 7u) ? 0.001f : ((d % 16u == 1u) ? 4.0f : 0.5f);
                const float rk = det_rand(101u + t * 7919u + h * 1009u + d * 31u);
                const float rv = det_rand(202u + t * 6151u + h * 1013u + d * 37u);
                h_k[(t * kv_heads + h) * hd + d] = to_bf16(mu_k + sig_k * rk);
                h_v[(t * kv_heads + h) * hd + d] = to_bf16(mu_v + sig_v * rv);
            }
        }
    }
}

template <typename T>
T* arena_alloc(GpuArena& arena, std::size_t count) {
    auto res = arena.allocate_aligned(count * sizeof(T), 256u);
    if (!res.ok()) {
        check(false, "arena allocate_aligned");
        return nullptr;
    }
    return static_cast<T*>(res.value().data());
}

void run_gate2_end_to_end() {
    const std::vector<SrKVCacheFormat> formats = {
        SrKVCacheFormat{4u, 3u, SrKVSeedMode::Indep5, 16u},
        SrKVCacheFormat{4u, 4u, SrKVSeedMode::Indep5, 16u},
        SrKVCacheFormat{4u, 4u, SrKVSeedMode::Ov424, 16u},
        SrKVCacheFormat{3u, 3u, SrKVSeedMode::Ov424, 16u},
    };

    for (uint32_t hd : {128u, 256u}) {
        const uint32_t rotary_dim = (hd == 256u) ? 64u : 128u;
        constexpr uint32_t kSeqLen = 128u;
        constexpr uint32_t kPageTokens = 16u;
        constexpr uint32_t kPages = 10u;
        constexpr uint32_t kLayers = 1u;
        constexpr uint32_t kKvHeads = 2u;
        constexpr uint32_t kQHeads = 8u;

        std::vector<bf16_t> h_k, h_v;
        generate_anisotropic_kv(kSeqLen, kKvHeads, hd, rotary_dim, h_k, h_v);

        constexpr uint32_t kPrefillQRows = 80u;
        std::vector<bf16_t> h_q(kPrefillQRows * kQHeads * hd);
        std::vector<uint32_t> q_pos_list(kPrefillQRows);
        for (uint32_t r = 0u; r < kPrefillQRows; ++r) {
            q_pos_list[r] = 48u + r;
            for (uint32_t qh = 0u; qh < kQHeads; ++qh) {
                for (uint32_t d = 0u; d < hd; ++d) {
                    h_q[(r * kQHeads + qh) * hd + d] =
                        to_bf16(det_rand(303u + r * 997u + qh * 211u + d * 13u) * 0.8f);
                }
            }
        }

        std::vector<float> ref_all;
        compute_fp64_attention_ref(
            h_q, h_k, h_v, kPrefillQRows, q_pos_list, kQHeads, kKvHeads, hd, 0u, ref_all);

        std::vector<bf16_t> h_q_last(kQHeads * hd);
        std::memcpy(h_q_last.data(), h_q.data() + (kPrefillQRows - 1u) * kQHeads * hd,
                    h_q_last.size() * sizeof(bf16_t));
        std::vector<float> ref_last(
            ref_all.begin() + (kPrefillQRows - 1u) * kQHeads * hd, ref_all.end());

        std::vector<float> ref_swa;
        compute_fp64_attention_ref(
            h_q_last, h_k, h_v, 1u, {kSeqLen - 1u}, kQHeads, kKvHeads, hd, 32u, ref_swa);

        for (const SrKVCacheFormat& fmt : formats) {
            auto run_one = [&](bool enable_stats, bool chunked_cross_16,
                               bool test_prefill_and_swa,
                               double& out_cos, double& out_rel) {
                auto arena_res = GpuArena::create(0, 128ull * 1024ull * 1024ull);
                if (!arena_res.ok()) {
                    check(false, "arena create");
                    return;
                }
                GpuArena arena = std::move(arena_res.value());
                auto pool_res = PagedKVPool::create(
                    arena, kPages, kPageTokens, kLayers, kKvHeads, hd,
                    KVCacheDType::SR_KV, {}, 0u, 0u, 0u, fmt);
                if (!pool_res.ok()) {
                    check(false, "pool create");
                    return;
                }
                PagedKVPool pool = std::move(pool_res.value());
                std::vector<uint32_t> h_bt(kPages);
                for (uint32_t p = 0u; p < kPages; ++p) h_bt[p] = p;
                auto sid_res = pool.ensure_sink_page(0u, nullptr);
                check(sid_res.ok(), "ensure_sink_page");

                bf16_t* d_k = arena_alloc<bf16_t>(arena, h_k.size());
                bf16_t* d_v = arena_alloc<bf16_t>(arena, h_v.size());
                bf16_t* d_q = arena_alloc<bf16_t>(arena, h_q.size());
                uint32_t* d_bt = arena_alloc<uint32_t>(arena, kPages);
                uint32_t* d_slots = arena_alloc<uint32_t>(arena, kSeqLen);
                uint32_t* d_pos = arena_alloc<uint32_t>(arena, kSeqLen);
                bf16_t* d_out_dec = arena_alloc<bf16_t>(arena, kPrefillQRows * kQHeads * hd);
                bf16_t* d_out_pf = arena_alloc<bf16_t>(arena, kPrefillQRows * kQHeads * hd);
                float* d_partials = arena_alloc<float>(arena, kPrefillQRows * kQHeads * 4u * (2u + hd));
                if (!d_k || !d_v || !d_q || !d_bt || !d_slots ||
                    !d_pos || !d_out_dec || !d_out_pf || !d_partials) {
                    return;
                }
                hip_ok(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "h2d k");
                hip_ok(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "h2d v");
                hip_ok(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(bf16_t), hipMemcpyHostToDevice), "h2d q");
                hip_ok(hipMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d bt");

                std::vector<uint32_t> h_slots(kSeqLen, 0u);
                std::vector<uint32_t> h_pos(kSeqLen);
                for (uint32_t i = 0u; i < kSeqLen; ++i) h_pos[i] = i;
                hip_ok(hipMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d slots");
                hip_ok(hipMemcpy(d_pos, h_pos.data(), h_pos.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "h2d pos");

                const auto pview = shelf::state::make_paged_kv_sr_kv_view(pool);
                SrKvAppendDeviceView aview{};
                aview.k_pool = pview.k_pool;
                aview.v_pool = pview.v_pool;
                aview.k_sink_pool = pview.k_sink_pool;
                aview.v_sink_pool = pview.v_sink_pool;
                aview.page_sink_ids = pview.page_sink_ids;
                aview.stats_pool = enable_stats ? pview.stats_pool : nullptr;
                aview.stats_state = enable_stats ? pview.stats_state : nullptr;
                aview.sink_slots = pview.sink_slots;
                aview.sink_slot_tokens = pview.sink_slot_tokens;
                aview.rotary_dim = rotary_dim;
                aview.format = fmt;

                auto append_chunk = [&](uint32_t begin, uint32_t count) {
                    KvAppendCommonArgs ca{};
                    ca.k_input = d_k + static_cast<std::size_t>(begin) * kKvHeads * hd;
                    ca.v_input = d_v + static_cast<std::size_t>(begin) * kKvHeads * hd;
                    ca.k_row_stride = kKvHeads * hd;
                    ca.v_row_stride = kKvHeads * hd;
                    ca.row_sequence_slots = d_slots + begin;
                    ca.row_positions = d_pos + begin;
                    ca.block_tables = d_bt;
                    ca.rows = count;
                    ca.kv_heads = kKvHeads;
                    ca.head_dim = hd;
                    ca.page_tokens = kPageTokens;
                    ca.num_attention_layers = kLayers;
                    ca.num_pages = kPages;
                    ca.max_sequences = 1u;
                    ca.block_table_stride = kPages;
                    ca.layer = 0u;
                    hip_ok(launch_kv_append_sr_kv(ca, aview, nullptr), "launch_kv_append_sr_kv");
                };

                if (chunked_cross_16) {
                    append_chunk(0u, 10u);
                    append_chunk(10u, 6u);
                    append_chunk(16u, 16u);
                    append_chunk(32u, kSeqLen - 32u);
                } else {
                    append_chunk(0u, kSeqLen);
                }

                SrKvAttentionDeviceView att_view{};
                att_view.k_pool = pview.k_pool;
                att_view.v_pool = pview.v_pool;
                att_view.k_sink_pool = pview.k_sink_pool;
                att_view.v_sink_pool = pview.v_sink_pool;
                att_view.page_sink_ids = pview.page_sink_ids;
                att_view.stats_pool = enable_stats ? pview.stats_pool : nullptr;
                att_view.stats_state = enable_stats ? pview.stats_state : nullptr;
                att_view.sink_slots = pview.sink_slots;
                att_view.sink_slot_tokens = pview.sink_slot_tokens;
                att_view.format = fmt;

                PagedAttentionCommonArgs pa{};
                pa.q = d_q + (kPrefillQRows - 1u) * kQHeads * hd;
                pa.q_row_stride = kQHeads * hd;
                pa.row_sequence_slots = d_slots + (kSeqLen - 1u);
                pa.row_positions = d_pos + (kSeqLen - 1u);
                pa.block_tables = d_bt;
                pa.output = d_out_dec;
                pa.output_dtype = PagedAttentionOutputDType::BF16;
                pa.output_row_stride = kQHeads * hd;
                pa.rows = 1u;
                pa.q_heads = kQHeads;
                pa.kv_heads = kKvHeads;
                pa.head_dim = hd;
                pa.page_tokens = kPageTokens;
                pa.num_attention_layers = kLayers;
                pa.num_pages = kPages;
                pa.max_sequences = 1u;
                pa.block_table_stride = kPages;
                pa.layer = 0u;
                pa.scale = 1.0f / std::sqrt(static_cast<float>(hd));

                hip_ok(launch_attention_paged_sr_kv_split(pa, att_view, d_partials, 2u, nullptr), "split_wmma");
                hip_ok(launch_attention_paged_sr_kv_reduce(pa, att_view, d_partials, 2u, nullptr), "reduce");
                hip_ok(hipDeviceSynchronize(), "sync decode");

                std::vector<bf16_t> h_out(kQHeads * hd);
                hip_ok(hipMemcpy(h_out.data(), d_out_dec, h_out.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h out");
                std::vector<float> f_out(h_out.size());
                for (std::size_t i = 0; i < h_out.size(); ++i) f_out[i] = from_bf16(h_out[i]);
                out_cos = cosine_sim(ref_last, f_out);
                out_rel = rel_l2(ref_last, f_out);

                if (test_prefill_and_swa) {
                    PagedAttentionCommonArgs pf = pa;
                    pf.q = d_q;
                    pf.row_sequence_slots = d_slots + 48u;
                    pf.row_positions = d_pos + 48u;
                    pf.output = d_out_pf;
                    pf.rows = kPrefillQRows;
                    hip_ok(launch_attention_paged_sr_kv_prefill(pf, att_view, nullptr), "prefill_wmma");

                    PagedAttentionCommonArgs dec_batch = pf;
                    dec_batch.output = d_out_dec;
                    hip_ok(launch_attention_paged_sr_kv_split(dec_batch, att_view, d_partials, 2u, nullptr), "split batch");
                    hip_ok(launch_attention_paged_sr_kv_reduce(dec_batch, att_view, d_partials, 2u, nullptr), "reduce batch");
                    hip_ok(hipDeviceSynchronize(), "sync prefill");

                    std::vector<bf16_t> h_pf(kPrefillQRows * kQHeads * hd);
                    std::vector<bf16_t> h_db(kPrefillQRows * kQHeads * hd);
                    hip_ok(hipMemcpy(h_pf.data(), d_out_pf, h_pf.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h pf");
                    hip_ok(hipMemcpy(h_db.data(), d_out_dec, h_db.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h db");
                    std::vector<float> f_pf(h_pf.size()), f_db(h_db.size());
                    float max_pf_db = 0.0f;
                    for (std::size_t i = 0; i < h_pf.size(); ++i) {
                        f_pf[i] = from_bf16(h_pf[i]);
                        f_db[i] = from_bf16(h_db[i]);
                        max_pf_db = std::max(max_pf_db, std::fabs(f_pf[i] - f_db[i]));
                    }
                    const double cos_pf_db = cosine_sim(f_pf, f_db);
                    const double cos_pf_ref = cosine_sim(ref_all, f_pf);
                    char lbl[160];
                    std::snprintf(lbl, sizeof(lbl),
                                  "Gate2 Prefill-vs-Decode hd=%u k%uv%u m=%u (cos=%.6f max=%.4g ref_cos=%.6f)",
                                  hd, fmt.k_bits, fmt.v_bits, static_cast<unsigned>(fmt.seed_mode),
                                  cos_pf_db, max_pf_db, cos_pf_ref);
                    check(cos_pf_db >= 0.9995 && max_pf_db < 0.05f, lbl);

                    void* d_sk_scratch = arena_alloc<uint8_t>(arena, 8ull * 1024ull * 1024ull);
                    hip_ok(launch_attention_paged_sr_kv_prefill_splitkv(
                               pf, att_view, d_sk_scratch, 8ull * 1024ull * 1024ull,
                               kSeqLen, 0u, nullptr),
                           "prefill_rot_splitkv");
                    hip_ok(hipDeviceSynchronize(), "sync prefill_rot_splitkv");
                    hip_ok(hipMemcpy(h_pf.data(), d_out_pf, h_pf.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h sk");
                    float max_sk_db = 0.0f;
                    for (std::size_t i = 0; i < h_pf.size(); ++i) {
                        f_pf[i] = from_bf16(h_pf[i]);
                        max_sk_db = std::max(max_sk_db, std::fabs(f_pf[i] - f_db[i]));
                    }
                    const double cos_sk_db = cosine_sim(f_pf, f_db);
                    const double cos_sk_ref = cosine_sim(ref_all, f_pf);
                    std::snprintf(lbl, sizeof(lbl),
                                  "Gate2 RotSplitKV-vs-Decode hd=%u k%uv%u m=%u (cos=%.6f max=%.4g ref_cos=%.6f)",
                                  hd, fmt.k_bits, fmt.v_bits, static_cast<unsigned>(fmt.seed_mode),
                                  cos_sk_db, max_sk_db, cos_sk_ref);
                    check(cos_sk_db >= 0.9995 && max_sk_db < 0.05f, lbl);

                    PagedAttentionCommonArgs swa = pa;
                    swa.sliding_window = 32u;
                    hip_ok(launch_attention_paged_sr_kv_split(swa, att_view, d_partials, 2u, nullptr), "swa split");
                    hip_ok(launch_attention_paged_sr_kv_reduce(swa, att_view, d_partials, 2u, nullptr), "swa reduce");
                    hip_ok(hipDeviceSynchronize(), "sync swa");
                    hip_ok(hipMemcpy(h_out.data(), d_out_dec, h_out.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h swa");
                    for (std::size_t i = 0; i < h_out.size(); ++i) f_out[i] = from_bf16(h_out[i]);
                    const double swa_cos = cosine_sim(ref_swa, f_out);
                    std::snprintf(lbl, sizeof(lbl), "Gate2 SWA=32 hd=%u k%uv%u m=%u (cos=%.6f)",
                                  hd, fmt.k_bits, fmt.v_bits, static_cast<unsigned>(fmt.seed_mode), swa_cos);
                    check(swa_cos >= (fmt.k_bits == 3u ? 0.985 : 0.993), lbl);

                    hipStream_t stream = nullptr;
                    hip_ok(hipStreamCreate(&stream), "stream create");
                    hipGraph_t graph = nullptr;
                    hipGraphExec_t exec = nullptr;
                    hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal), "begin capture");
                    hip_ok(launch_attention_paged_sr_kv_split(pa, att_view, d_partials, 2u, stream), "graph split");
                    hip_ok(launch_attention_paged_sr_kv_reduce(pa, att_view, d_partials, 2u, stream), "graph reduce");
                    hip_ok(hipStreamEndCapture(stream, &graph), "end capture");
                    hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph inst");
                    hip_ok(hipGraphLaunch(exec, stream), "graph launch");
                    hip_ok(hipStreamSynchronize(stream), "graph sync");
                    std::vector<bf16_t> h_graph(kQHeads * hd);
                    hip_ok(hipMemcpy(h_graph.data(), d_out_dec, h_graph.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h graph");
                    hip_ok(launch_attention_paged_sr_kv_split(pa, att_view, d_partials, 2u, stream), "eager split");
                    hip_ok(launch_attention_paged_sr_kv_reduce(pa, att_view, d_partials, 2u, stream), "eager reduce");
                    hip_ok(hipStreamSynchronize(stream), "eager sync");
                    std::vector<bf16_t> h_eager(kQHeads * hd);
                    hip_ok(hipMemcpy(h_eager.data(), d_out_dec, h_eager.size() * sizeof(bf16_t), hipMemcpyDeviceToHost), "d2h eager");
                    bool graph_exact = (std::memcmp(h_graph.data(), h_eager.data(), h_graph.size() * sizeof(bf16_t)) == 0);
                    check(graph_exact, "Gate2 HIP Graph replay bit-exact");
                    (void)hipGraphExecDestroy(exec);
                    (void)hipGraphDestroy(graph);
                    (void)hipStreamDestroy(stream);
                }
            };

            double cos_stats = 0.0, rel_stats = 0.0;
            double cos_nostats = 0.0, rel_nostats = 0.0;
            double cos_chunked = 0.0, rel_chunked = 0.0;
            run_one(true, false, true, cos_stats, rel_stats);
            run_one(false, false, false, cos_nostats, rel_nostats);
            run_one(true, true, false, cos_chunked, rel_chunked);

            char lbl[192];
            std::snprintf(lbl, sizeof(lbl),
                          "Gate2 hd=%u k%uv%u m=%u stats(cos=%.5f rel=%.4f) vs nostats(cos=%.5f rel=%.4f) chunked(cos=%.5f rel=%.4f)",
                          hd, fmt.k_bits, fmt.v_bits, static_cast<unsigned>(fmt.seed_mode),
                          cos_stats, rel_stats, cos_nostats, rel_nostats, cos_chunked, rel_chunked);
            std::printf("INFO: %s\n", lbl);
            const double min_cos = (fmt.k_bits == 3u) ? 0.990 : 0.995;
            check(cos_stats >= min_cos, "Gate2 online-stats decode cosine");
            check(cos_chunked >= min_cos, "Gate2 chunked cross-16 Sink-16 upgrade cosine");
            check(rel_stats < rel_nostats, "Gate2 online-stats beats pure-RHT on anisotropic+DC");
        }
    }
}

void run_gate3_microbench() {
    for (uint32_t hd : {128u, 256u}) {
        for (SrKVCacheFormat fmt : {
                 SrKVCacheFormat{4u, 3u, SrKVSeedMode::Indep5, 16u},
                 SrKVCacheFormat{4u, 4u, SrKVSeedMode::Indep5, 16u},
                 SrKVCacheFormat{3u, 3u, SrKVSeedMode::Ov424, 16u}}) {
            constexpr uint32_t kPageTokens = 16u;
            constexpr uint32_t kKvHeads = 4u;
            constexpr uint32_t kQHeads = 16u;
            constexpr uint32_t kPages = 2048u;
            constexpr uint32_t kLayers = 4u;
            constexpr uint32_t kSplits = 16u;

            auto arena_res = GpuArena::create(0, 512ull * 1024ull * 1024ull);
            if (!arena_res.ok()) return;
            GpuArena arena = std::move(arena_res.value());
            auto pool_res = PagedKVPool::create(
                arena, kPages, kPageTokens, kLayers, kKvHeads, hd,
                KVCacheDType::SR_KV, {}, 0u, 0u, 0u, fmt);
            if (!pool_res.ok()) return;
            PagedKVPool pool = std::move(pool_res.value());
            (void)pool.ensure_sink_page(0u, nullptr);

            bf16_t* d_q = arena_alloc<bf16_t>(arena, kQHeads * hd);
            bf16_t* d_out = arena_alloc<bf16_t>(arena, kQHeads * hd);
            uint32_t* d_bt = arena_alloc<uint32_t>(arena, kPages);
            uint32_t* d_slot = arena_alloc<uint32_t>(arena, 1u);
            uint32_t* d_pos = arena_alloc<uint32_t>(arena, 1u);
            float* d_partials = arena_alloc<float>(arena, kQHeads * kSplits * (2u + hd));
            std::vector<uint32_t> h_bt(kPages);
            for (uint32_t i = 0u; i < kPages; ++i) h_bt[i] = i;
            uint32_t h_slot = 0u, h_pos = kPages * kPageTokens - 1u;
            (void)hipMemcpy(d_bt, h_bt.data(), kPages * sizeof(uint32_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_slot, &h_slot, sizeof(uint32_t), hipMemcpyHostToDevice);
            (void)hipMemcpy(d_pos, &h_pos, sizeof(uint32_t), hipMemcpyHostToDevice);

            const auto pview = shelf::state::make_paged_kv_sr_kv_view(pool);
            SrKvAttentionDeviceView att_view{};
            att_view.k_pool = pview.k_pool;
            att_view.v_pool = pview.v_pool;
            att_view.k_sink_pool = pview.k_sink_pool;
            att_view.v_sink_pool = pview.v_sink_pool;
            att_view.page_sink_ids = pview.page_sink_ids;
            att_view.stats_pool = pview.stats_pool;
            att_view.stats_state = pview.stats_state;
            att_view.sink_slots = pview.sink_slots;
            att_view.sink_slot_tokens = pview.sink_slot_tokens;
            att_view.format = fmt;

            PagedAttentionCommonArgs pa{};
            pa.q = d_q;
            pa.q_row_stride = kQHeads * hd;
            pa.row_sequence_slots = d_slot;
            pa.row_positions = d_pos;
            pa.block_tables = d_bt;
            pa.output = d_out;
            pa.output_dtype = PagedAttentionOutputDType::BF16;
            pa.output_row_stride = kQHeads * hd;
            pa.rows = 1u;
            pa.q_heads = kQHeads;
            pa.kv_heads = kKvHeads;
            pa.head_dim = hd;
            pa.page_tokens = kPageTokens;
            pa.num_attention_layers = kLayers;
            pa.num_pages = kPages;
            pa.max_sequences = 1u;
            pa.block_table_stride = kPages;
            pa.scale = 1.0f / std::sqrt(static_cast<float>(hd));

            for (int w = 0; w < 3; ++w) {
                for (uint32_t l = 0u; l < kLayers; ++l) {
                    pa.layer = l;
                    (void)launch_attention_paged_sr_kv_split(pa, att_view, d_partials, kSplits, nullptr);
                    (void)launch_attention_paged_sr_kv_reduce(pa, att_view, d_partials, kSplits, nullptr);
                }
            }
            (void)hipDeviceSynchronize();

            hipEvent_t ev0 = nullptr, ev1 = nullptr;
            (void)hipEventCreate(&ev0);
            (void)hipEventCreate(&ev1);
            constexpr int kIters = 10;
            (void)hipEventRecord(ev0, nullptr);
            for (int it = 0; it < kIters; ++it) {
                for (uint32_t l = 0u; l < kLayers; ++l) {
                    pa.layer = l;
                    (void)launch_attention_paged_sr_kv_split(pa, att_view, d_partials, kSplits, nullptr);
                    (void)launch_attention_paged_sr_kv_reduce(pa, att_view, d_partials, kSplits, nullptr);
                }
            }
            (void)hipEventRecord(ev1, nullptr);
            (void)hipEventSynchronize(ev1);
            float ms = 0.0f;
            (void)hipEventElapsedTime(&ms, ev0, ev1);
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);

            const double bytes_per_layer =
                static_cast<double>(kPages) * kKvHeads *
                (sr_kv_plane_page_bytes(fmt.k_bits, hd) + sr_kv_plane_page_bytes(fmt.v_bits, hd));
            const double total_bytes = bytes_per_layer * kLayers * kIters;
            const double gbps = (total_bytes / 1e9) / (ms / 1e3);
            const double us_per_layer = (ms * 1000.0) / (kIters * kLayers);
            std::printf("BENCH M=1 ctx=%u hd=%u k%uv%u m=%u: %.1f us/layer, %.1f GB/s (%.2f MB/layer)\n",
                        kPages * kPageTokens, hd, fmt.k_bits, fmt.v_bits,
                        static_cast<unsigned>(fmt.seed_mode),
                        us_per_layer, gbps, bytes_per_layer / (1024.0 * 1024.0));
        }
    }
}

}

int main() {
    run_gate1_wmma_parity();
    run_gate2_end_to_end();
    run_gate3_microbench();
    if (g_failures == 0) {
        std::printf("test_kv_sr: PASS\n");
        return 0;
    }
    std::printf("test_kv_sr: FAIL (%d failures)\n", g_failures);
    return 1;
}
