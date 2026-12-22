#include <shelf/core/memory/arena.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/swa_ring_kv_pool.h>
#include <shelf/kernels/fused/attention/rotg4.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/kv_append_rotg4.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/models/muse_glimmer/kernels/verify_megakernel.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using shelf::bf16_t;
using namespace shelf::kernel;

void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    const uint32_t r = u + 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(r >> 16u);
}

float bf16_to_f32_host(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

uint16_t f32_to_f16_host(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, 2);
    return bits;
}

struct DevBufs {
    std::vector<void*> ptrs;
    template <typename T>
    T* alloc(size_t n) {
        T* p = nullptr;
        hip_check(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
        ptrs.push_back(p);
        hip_check(hipMemset(p, 0, n * sizeof(T)), "hipMemset");
        return p;
    }
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        hip_check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
        return p;
    }
    ~DevBufs() {
        for (void* p : ptrs) hip_check(hipFree(p), "hipFree");
    }
};

struct Exl3Mat {
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t bits = 4;
    uint16_t* trellis = nullptr;
    uint16_t* suh = nullptr;
    uint16_t* svh = nullptr;
};

Exl3Mat make_random_exl3(DevBufs& bufs, std::mt19937& rng, uint32_t n, uint32_t k, uint32_t bits) {
    Exl3Mat m{};
    m.n = n;
    m.k = k;
    m.bits = bits;
    const size_t words = static_cast<size_t>(n / 16u) * (k / 16u) * (8u * bits);
    std::vector<uint32_t> tr(words);
    for (auto& w : tr) w = rng();
    std::uniform_real_distribution<float> sd(-0.08f, 0.08f);
    std::vector<uint16_t> suh(k), svh(n);
    for (uint32_t i = 0u; i < k; ++i) suh[i] = f32_to_f16_host(sd(rng) >= 0.0f ? 1.0f : -1.0f);
    for (uint32_t i = 0u; i < n; ++i) svh[i] = f32_to_f16_host(sd(rng));
    m.trellis = reinterpret_cast<uint16_t*>(bufs.upload(tr));
    m.suh = bufs.upload(suh);
    m.svh = bufs.upload(svh);
    return m;
}

void ref_linear(const Exl3Mat& m, const bf16_t* x, bf16_t* y, uint32_t rows,
                int8_t* codes, float* scales, float* yprime) {
    const uint32_t splits = 1u;
    hip_check(launch_exl3_mul24_rotate_quantize(
        x, m.k, m.suh, codes, scales, rows, m.k, m.k, m.k / 32u, nullptr), "ref rq");
    hip_check(launch_exl3_mul24_gemm(
        codes, scales, m.k, m.k / 32u, m.trellis, m.bits, yprime, rows, m.n, m.k, splits, nullptr), "ref gemm");
    hip_check(launch_exl3_mul24_rotate_out(
        yprime, m.svh, y, Exl3OutputDType::BF16, rows, m.n, m.n, splits, nullptr), "ref ro");
}

void append_kv_any(
    KVCacheDType kv_dtype,
    const bf16_t* k_in, const bf16_t* v_in, uint32_t KV,
    const uint32_t* d_slots, const uint32_t* d_pos,
    const shelf::state::SequenceBlockTableDeviceView& bt,
    uint32_t rows, uint32_t kv_layer,
    const shelf::state::PagedKVPoolBF16View& bkv,
    const shelf::state::PagedKVPoolFP8View& fkv,
    const shelf::state::PagedKVPoolRotG4View& rkv) {
    if (kv_dtype == KVCacheDType::BF16) {
        KvAppendCommonArgs ca{k_in, v_in, KV, KV, d_slots, d_pos, bt.block_tables, bt.block_table_stride,
            bt.max_sequences, rows, kv_layer, bkv.page_tokens, bkv.num_pages, bkv.num_attention_layers,
            bkv.kv_heads, 128u, bkv.elems_per_token, bkv.elems_per_page, bkv.elems_per_layer};
        hip_check(launch_kv_append_bf16(ca, bkv.k_pool, bkv.v_pool, nullptr), "append bf16");
    } else if (kv_dtype == KVCacheDType::FP8_E4M3) {
        KvAppendCommonArgs ca{k_in, v_in, KV, KV, d_slots, d_pos, bt.block_tables, bt.block_table_stride,
            bt.max_sequences, rows, kv_layer, fkv.page_tokens, fkv.num_pages, fkv.num_attention_layers,
            fkv.kv_heads, 128u, fkv.elems_per_token, fkv.elems_per_page, fkv.elems_per_layer};
        hip_check(launch_kv_append_fp8_e4m3(ca, fkv.k_pool, fkv.v_pool, fkv.k_scale_pool, fkv.v_scale_pool, nullptr), "append fp8");
    } else {
        KvAppendCommonArgs ca{k_in, v_in, KV, KV, d_slots, d_pos, bt.block_tables, bt.block_table_stride,
            bt.max_sequences, rows, kv_layer, rkv.page_tokens, rkv.num_pages, rkv.num_attention_layers,
            rkv.kv_heads, 128u, KV, KV * rkv.page_tokens, KV * rkv.page_tokens * rkv.num_pages};
        hip_check(launch_kv_append_rotg4(ca, rkv.k_pool, rkv.v_pool, rkv.k_sink_pool, rkv.v_sink_pool,
            rkv.page_sink_ids, rkv.sink_slots, rkv.sink_slot_tokens, rkv.format, nullptr), "append rotg4");
    }
}

bool run_case(KVCacheDType kv_dtype, uint32_t rotg4_k_bits, uint32_t rows,
              bool real_30b_geom, bool tree_mode, bool use_swa_ring) {
    const uint32_t H = real_30b_geom ? 6656u : 256u;
    const uint32_t Q = real_30b_geom ? 4096u : 512u;
    const uint32_t KV = 256u;
    const uint32_t F = real_30b_geom ? 19968u : 512u;
    const uint32_t q_heads = Q / 128u;
    const uint32_t kv_heads = KV / 128u;
    const uint32_t layers = 2u;
    const uint32_t swa_window = 16u;
    const float eps = 1e-5f;
    const float post_eps = 1e-8f;
    const float scale = static_cast<float>(3.87 / std::sqrt(128.0));

    const uint32_t grid = muse_glimmer_verify_grid_size(kv_dtype, rotg4_k_bits, rows > 16u);
    if (grid == 0u) {
        std::printf("skip: cooperative grid unavailable for dtype=%u bits=%u rows=%u\n",
                    static_cast<unsigned>(kv_dtype), rotg4_k_bits, rows);
        return true;
    }

    DevBufs bufs;
    std::mt19937 rng(42u + rows * 7u + static_cast<uint32_t>(kv_dtype) * 13u +
                     rotg4_k_bits + (use_swa_ring ? 101u : 0u));
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<shelf::runtime::WeightSlot> h_weights;
    std::vector<shelf::runtime::StaticParameterSlot> h_params;
    std::vector<std::array<Exl3Mat, 8>> mats(layers);
    std::vector<std::array<bf16_t*, 4>> norms(layers);

    for (uint32_t l = 0u; l < layers; ++l) {
        const uint32_t ns[8] = {Q, KV, KV, Q, H, F, F, H};
        const uint32_t ks[8] = {H, H, H, H, Q, H, H, F};
        const uint32_t bs[8] = {5u, 5u, 5u, 5u, 5u, 4u, 4u, 4u};
        for (uint32_t p = 0u; p < 8u; ++p) {
            mats[l][p] = make_random_exl3(bufs, rng, ns[p], ks[p], bs[p]);
            shelf::runtime::WeightSlot ws{};
            ws.format = shelf::quantization::WeightFormat::Exl3Mul24;
            ws.rows = ns[p];
            ws.cols = ks[p];
            ws.k_padded = ks[p];
            ws.experts = 1u;
            ws.payload.exl3.codes = mats[l][p].trellis;
            ws.payload.exl3.suh = mats[l][p].suh;
            ws.payload.exl3.svh = mats[l][p].svh;
            ws.payload.exl3.ka = bs[p];
            h_weights.push_back(ws);
        }
        for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
            std::vector<bf16_t> nv(H);
            for (uint32_t i = 0u; i < H; ++i) nv[i].data = f32_to_bf16_host(nd(rng) * 0.2f);
            norms[l][n_i] = bufs.upload(nv);
            shelf::runtime::StaticParameterSlot ps{};
            ps.device_ptr = norms[l][n_i];
            ps.elements = H;
            ps.dtype = shelf::runtime::ValueDType::BF16;
            h_params.push_back(ps);
        }
    }

    auto* d_weights = bufs.upload(h_weights);
    auto* d_params = bufs.upload(h_params);

    std::vector<double> inv_freq(64);
    for (uint32_t i = 0u; i < 64u; ++i) {
        inv_freq[i] = 1.0 / std::pow(500000.0, static_cast<double>(2u * i) / 128.0);
    }
    auto* d_inv_freq = bufs.upload(inv_freq);

    const uint32_t page_tokens = 16u;
    const uint32_t max_seqs = 8u;
    const uint32_t pages_per_seq = 8u;
    const uint32_t total_pages = max_seqs * pages_per_seq;
    const size_t arena_bytes = 96ull * 1024ull * 1024ull;
    auto arena_mk_res = shelf::gpu::GpuArena::create(0, arena_bytes);
    auto arena_ref_res = shelf::gpu::GpuArena::create(0, arena_bytes);
    if (!arena_mk_res.ok() || !arena_ref_res.ok()) {
        std::fprintf(stderr, "arena create failed\n");
        return false;
    }
    auto arena_mk = arena_mk_res.release();
    auto arena_ref = arena_ref_res.release();

    RotG4KVCacheFormat rfmt{};
    if (kv_dtype == KVCacheDType::ROTG4) {
        rfmt.k_bits = static_cast<uint8_t>(rotg4_k_bits);
        rfmt.v_bits = 4u;
        rfmt.sink_tokens = 16u;
    }
    const uint32_t global_layers = use_swa_ring ? 1u : layers;
    auto kv_mk_res = shelf::state::PagedKVPool::create(
        arena_mk, total_pages, page_tokens, global_layers, kv_heads, 128u, kv_dtype, rfmt);
    auto kv_ref_res = shelf::state::PagedKVPool::create(
        arena_ref, total_pages, page_tokens, global_layers, kv_heads, 128u, kv_dtype, rfmt);
    if (!kv_mk_res.ok() || !kv_ref_res.ok()) {
        std::fprintf(stderr, "kv pool create failed\n");
        return false;
    }
    auto kv_mk = kv_mk_res.release();
    auto kv_ref = kv_ref_res.release();

    std::unique_ptr<shelf::state::SwaRingKvPool> swa_mk;
    std::unique_ptr<shelf::state::SwaRingKvPool> swa_ref;
    if (use_swa_ring) {
        const auto swa_lay = shelf::state::SwaRingKvPoolLayout::make(
            1u, swa_window, 64u, page_tokens, kv_heads, 128u, kv_dtype, rfmt);
        auto smk = shelf::state::SwaRingKvPool::create(arena_mk, max_seqs, pages_per_seq, swa_lay);
        auto sref = shelf::state::SwaRingKvPool::create(arena_ref, max_seqs, pages_per_seq, swa_lay);
        if (!smk.ok() || !sref.ok()) {
            std::fprintf(stderr, "swa ring pool create failed\n");
            return false;
        }
        swa_mk = std::make_unique<shelf::state::SwaRingKvPool>(smk.release());
        swa_ref = std::make_unique<shelf::state::SwaRingKvPool>(sref.release());
        for (uint32_t s = 0u; s < max_seqs; ++s) {
            if (!swa_mk->initialize(shelf::state::SequenceSlotId{s}, nullptr).ok() ||
                !swa_ref->initialize(shelf::state::SequenceSlotId{s}, nullptr).ok()) {
                return false;
            }
        }
    }

    std::vector<uint32_t> h_bt(max_seqs * pages_per_seq, UINT32_MAX);
    for (uint32_t s = 0u; s < max_seqs; ++s) {
        for (uint32_t p = 0u; p < pages_per_seq; ++p) {
            auto pm = kv_mk.allocate();
            auto pr = kv_ref.allocate();
            if (!pm.ok() || !pr.ok()) return false;
            h_bt[s * pages_per_seq + p] = pm.value();
            if (p == 0u && kv_dtype == KVCacheDType::ROTG4) {
                (void)kv_mk.ensure_sink_page(pm.value(), nullptr);
                (void)kv_ref.ensure_sink_page(pr.value(), nullptr);
            }
        }
    }
    auto* d_bt = bufs.upload(h_bt);
    shelf::state::SequenceBlockTableDeviceView table{d_bt, max_seqs, pages_per_seq};

    const uint32_t prefill_len = 24u;
    std::vector<uint32_t> h_pos(rows), h_rpos(rows), h_slots(rows);
    std::vector<uint32_t> h_anc_off, h_anc_pos, h_comm_rows;
    if (tree_mode) {
        h_anc_off.push_back(0u);
        for (uint32_t m = 0u; m < rows; ++m) {
            h_slots[m] = 0u;
            h_pos[m] = prefill_len + m;
            h_rpos[m] = prefill_len + (m == 0u ? 0u : (m <= 2u ? 1u : 2u));
            h_comm_rows.push_back(prefill_len);
            h_anc_pos.push_back(prefill_len);
            if (m > 0u) h_anc_pos.push_back(prefill_len + m);
            h_anc_off.push_back(static_cast<uint32_t>(h_anc_pos.size()));
        }
    } else if (rows == 24u) {
        for (uint32_t m = 0u; m < rows; ++m) {
            h_slots[m] = m / 3u;
            h_pos[m] = prefill_len + (m % 3u);
            h_rpos[m] = h_pos[m];
        }
    } else if (rows == 16u) {
        for (uint32_t m = 0u; m < rows; ++m) {
            h_slots[m] = m / 4u;
            h_pos[m] = prefill_len + (m % 4u);
            h_rpos[m] = h_pos[m];
        }
    } else if (rows == 4u) {
        for (uint32_t m = 0u; m < rows; ++m) {
            h_slots[m] = m;
            h_pos[m] = prefill_len + m;
            h_rpos[m] = h_pos[m];
        }
    } else {
        for (uint32_t m = 0u; m < rows; ++m) {
            h_slots[m] = 0u;
            h_pos[m] = prefill_len + m;
            h_rpos[m] = h_pos[m];
        }
    }

    auto mk_bkv = kv_dtype == KVCacheDType::BF16 ? shelf::state::make_paged_kv_bf16_view(kv_mk)
                                                 : shelf::state::PagedKVPoolBF16View{};
    auto mk_fkv = kv_dtype == KVCacheDType::FP8_E4M3 ? shelf::state::make_paged_kv_fp8_view(kv_mk)
                                                     : shelf::state::PagedKVPoolFP8View{};
    auto mk_rkv = kv_dtype == KVCacheDType::ROTG4 ? shelf::state::make_paged_kv_rotg4_view(kv_mk)
                                                  : shelf::state::PagedKVPoolRotG4View{};
    auto ref_bkv = kv_dtype == KVCacheDType::BF16 ? shelf::state::make_paged_kv_bf16_view(kv_ref)
                                                  : shelf::state::PagedKVPoolBF16View{};
    auto ref_fkv = kv_dtype == KVCacheDType::FP8_E4M3 ? shelf::state::make_paged_kv_fp8_view(kv_ref)
                                                      : shelf::state::PagedKVPoolFP8View{};
    auto ref_rkv = kv_dtype == KVCacheDType::ROTG4 ? shelf::state::make_paged_kv_rotg4_view(kv_ref)
                                                   : shelf::state::PagedKVPoolRotG4View{};

    std::vector<bf16_t> h_seed_k(prefill_len * KV), h_seed_v(prefill_len * KV);
    for (auto& x : h_seed_k) x.data = f32_to_bf16_host(nd(rng));
    for (auto& x : h_seed_v) x.data = f32_to_bf16_host(nd(rng));
    auto* d_seed_k = bufs.upload(h_seed_k);
    auto* d_seed_v = bufs.upload(h_seed_v);
    for (uint32_t s = 0u; s < max_seqs; ++s) {
        std::vector<uint32_t> sp(prefill_len), ss(prefill_len, s);
        for (uint32_t t = 0u; t < prefill_len; ++t) sp[t] = t;
        auto* dsp = bufs.upload(sp);
        auto* dss = bufs.upload(ss);
        for (uint32_t l = 0u; l < layers; ++l) {
            const bool is_swa = use_swa_ring && (l == 0u);
            const uint32_t kv_l = use_swa_ring ? 0u : l;
            if (is_swa) {
                const auto& smv = swa_mk->device_view();
                const auto& srv = swa_ref->device_view();
                append_kv_any(kv_dtype, d_seed_k, d_seed_v, KV, dss, dsp, smv.block_table,
                              prefill_len, kv_l, smv.kv_bf16, smv.kv_fp8, smv.kv_rotg4);
                append_kv_any(kv_dtype, d_seed_k, d_seed_v, KV, dss, dsp, srv.block_table,
                              prefill_len, kv_l, srv.kv_bf16, srv.kv_fp8, srv.kv_rotg4);
            } else {
                append_kv_any(kv_dtype, d_seed_k, d_seed_v, KV, dss, dsp, table,
                              prefill_len, kv_l, mk_bkv, mk_fkv, mk_rkv);
                append_kv_any(kv_dtype, d_seed_k, d_seed_v, KV, dss, dsp, table,
                              prefill_len, kv_l, ref_bkv, ref_fkv, ref_rkv);
            }
        }
    }

    std::vector<bf16_t> h_in(rows * H);
    for (auto& x : h_in) x.data = f32_to_bf16_host(nd(rng));
    auto* d_in = bufs.upload(h_in);
    auto* d_out_mk = bufs.alloc<bf16_t>(rows * H);
    auto* d_tap_mk = bufs.alloc<bf16_t>(rows * H);
    auto* d_out_ref = bufs.alloc<bf16_t>(rows * H);
    auto* d_tap_ref = bufs.alloc<bf16_t>(rows * H);
    auto* d_pos = bufs.upload(h_pos);
    auto* d_rpos = bufs.upload(h_rpos);
    auto* d_slots = bufs.upload(h_slots);
    auto* d_err = bufs.alloc<uint32_t>(1);
    auto* d_ws = bufs.alloc<uint8_t>(kMuseGlimmerVerifyWorkspaceBytes);

    uint32_t* d_anc_off = tree_mode ? bufs.upload(h_anc_off) : nullptr;
    uint32_t* d_anc_pos = tree_mode ? bufs.upload(h_anc_pos) : nullptr;
    uint32_t* d_comm_rows = tree_mode ? bufs.upload(h_comm_rows) : nullptr;

    MuseGlimmerVerifyArgs args{};
    args.layer_count = layers;
    args.rows = rows;
    args.hidden_size = H;
    args.query_size = Q;
    args.kv_size = KV;
    args.intermediate_size = F;
    args.stage_splits[0] = 2u;
    args.stage_splits[1] = 2u;
    args.stage_splits[2] = 1u;
    args.stage_splits[3] = 2u;
    args.kv_dtype = kv_dtype;
    args.rotg4_k_bits = rotg4_k_bits;
    args.rms_norm_eps = eps;
    args.post_norm_eps = post_eps;
    args.attn_scale = scale;
    args.weights = d_weights;
    args.params = d_params;
    args.input = d_in;
    args.input_stride = H;
    args.output = d_out_mk;
    args.output_stride = H;
    args.tap_outputs[0] = d_tap_mk;
    args.tap_strides[0] = H;
    args.positions = d_pos;
    args.rope_positions = tree_mode ? d_rpos : nullptr;
    args.slots = d_slots;
    args.tree_anc_offsets = d_anc_off;
    args.tree_anc_positions = d_anc_pos;
    args.tree_committed_end = tree_mode ? prefill_len : 0u;
    args.tree_committed_end_rows = d_comm_rows;
    args.table = table;
    args.kv_bf16 = mk_bkv;
    args.kv_fp8 = mk_fkv;
    args.kv_rotg4 = mk_rkv;
    if (use_swa_ring) {
        const auto& smv = swa_mk->device_view();
        args.swa_ring_pages = smv.ring_pages;
        args.swa_kv_bf16 = smv.kv_bf16;
        args.swa_kv_fp8 = smv.kv_fp8;
        args.swa_kv_rotg4 = smv.kv_rotg4;
    }
    args.workspace = d_ws;
    args.workspace_bytes = kMuseGlimmerVerifyWorkspaceBytes;
    args.error_word = d_err;

    std::vector<MuseGlimmerVerifyLayerDesc> h_layers(layers);
    for (uint32_t l = 0u; l < layers; ++l) {
        auto& ld = h_layers[l];
        for (uint32_t p = 0u; p < 8u; ++p) {
            ld.weights[p] = static_cast<uint16_t>(l * 8u + p);
            ld.bits[p] = static_cast<uint8_t>(mats[l][p].bits);
        }
        for (uint32_t n_i = 0u; n_i < 4u; ++n_i) {
            ld.params[n_i] = static_cast<uint16_t>(l * 4u + n_i);
        }
        ld.has_rope = (l == 0u) ? 1u : 0u;
        ld.rope_inv_freq = (l == 0u) ? d_inv_freq : nullptr;
        ld.sliding_window = (l == 0u) ? swa_window : 0u;
        ld.is_swa_ring = (use_swa_ring && l == 0u) ? 1u : 0u;
        ld.kv_layer_index = use_swa_ring ? 0u : l;
        ld.tap_slot = (l == 0u) ? 0u : kMuseGlimmerNoTap;
    }
    args.layers = bufs.upload(h_layers);

    hip_check(launch_muse_glimmer_verify_mk(args, nullptr), "launch verify mk");
    hip_check(hipDeviceSynchronize(), "sync mk");
    uint32_t h_err = 0u;
    hip_check(hipMemcpy(&h_err, d_err, 4u, hipMemcpyDeviceToHost), "err D2H");
    if (h_err != 0u) {
        std::fprintf(stderr, "Verify MK set error_word=%u\n", h_err);
        return false;
    }

    auto* x_cur = bufs.alloc<bf16_t>(rows * H);
    auto* x_norm = bufs.alloc<bf16_t>(rows * H);
    auto* ar_buf = bufs.alloc<bf16_t>(rows * H);
    auto* o_out = bufs.alloc<bf16_t>(rows * H);
    auto* post_buf = bufs.alloc<bf16_t>(rows * H);
    auto* q_raw = bufs.alloc<bf16_t>(rows * Q);
    auto* k_raw = bufs.alloc<bf16_t>(rows * KV);
    auto* v_raw = bufs.alloc<bf16_t>(rows * KV);
    auto* ag_raw = bufs.alloc<bf16_t>(rows * Q);
    auto* qn_f32 = bufs.alloc<float>(rows * Q);
    auto* kn_f32 = bufs.alloc<float>(rows * KV);
    auto* q_rdy = bufs.alloc<bf16_t>(rows * Q);
    auto* k_rdy = bufs.alloc<bf16_t>(rows * KV);
    auto* ctx_f32 = bufs.alloc<float>(rows * Q);
    auto* sig_f32 = bufs.alloc<float>(rows * Q);
    auto* gated = bufs.alloc<bf16_t>(rows * Q);
    auto* mg_buf = bufs.alloc<bf16_t>(rows * F);
    auto* mu_buf = bufs.alloc<bf16_t>(rows * F);
    auto* sw_buf = bufs.alloc<bf16_t>(rows * F);
    auto* ref_codes = bufs.alloc<int8_t>(rows * std::max(H, F));
    auto* ref_scales = bufs.alloc<float>(rows * std::max(H, F) / 128u);
    auto* ref_yprime = bufs.alloc<float>(rows * std::max(H, std::max(Q, F)));
    auto* ref_partials = bufs.alloc<float>(4u * 1024u * 1024u);

    hip_check(launch_rmsnorm(
        d_in, RmsNormDataType::BF16, nullptr, RmsNormDataType::BF16,
        RmsNormWeightLayout::NONE, RmsNormWeightMode::ONE_PLUS,
        x_cur, RmsNormDataType::BF16, rows, H, H, H, H, eps, nullptr), "ref embed_norm");

    for (uint32_t l = 0u; l < layers; ++l) {
        hip_check(launch_rmsnorm(
            x_cur, RmsNormDataType::BF16, norms[l][0], RmsNormDataType::BF16,
            RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS,
            x_norm, RmsNormDataType::BF16, rows, H, H, H, H, eps, nullptr), "ref in_norm");
        ref_linear(mats[l][0], x_norm, q_raw, rows, ref_codes, ref_scales, ref_yprime);
        ref_linear(mats[l][1], x_norm, k_raw, rows, ref_codes, ref_scales, ref_yprime);
        ref_linear(mats[l][2], x_norm, v_raw, rows, ref_codes, ref_scales, ref_yprime);
        ref_linear(mats[l][3], x_norm, ag_raw, rows, ref_codes, ref_scales, ref_yprime);

        if (l == 0u) {
            hip_check(launch_rmsnorm(
                q_raw, RmsNormDataType::BF16, nullptr, RmsNormDataType::BF16,
                RmsNormWeightLayout::NONE, RmsNormWeightMode::ONE_PLUS,
                qn_f32, RmsNormDataType::F32, rows, Q, 128u, Q, Q, eps, nullptr), "ref qn");
            hip_check(launch_rmsnorm(
                k_raw, RmsNormDataType::BF16, nullptr, RmsNormDataType::BF16,
                RmsNormWeightLayout::NONE, RmsNormWeightMode::ONE_PLUS,
                kn_f32, RmsNormDataType::F32, rows, KV, 128u, KV, KV, eps, nullptr), "ref kn");
            hip_check(launch_rope_f32_bf16(
                qn_f32, Q, q_rdy, Q, tree_mode ? d_rpos : d_pos, rows, Q, 128u, 128u,
                500000.0f, d_inv_freq, 1.0f, nullptr), "ref qr");
            hip_check(launch_rope_f32_bf16(
                kn_f32, KV, k_rdy, KV, tree_mode ? d_rpos : d_pos, rows, KV, 128u, 128u,
                500000.0f, d_inv_freq, 1.0f, nullptr), "ref kr");
        } else {
            hip_check(launch_rmsnorm(
                q_raw, RmsNormDataType::BF16, nullptr, RmsNormDataType::BF16,
                RmsNormWeightLayout::NONE, RmsNormWeightMode::ONE_PLUS,
                q_rdy, RmsNormDataType::BF16, rows, Q, 128u, Q, Q, eps, nullptr), "ref qn2");
            hip_check(launch_rmsnorm(
                k_raw, RmsNormDataType::BF16, nullptr, RmsNormDataType::BF16,
                RmsNormWeightLayout::NONE, RmsNormWeightMode::ONE_PLUS,
                k_rdy, RmsNormDataType::BF16, rows, KV, 128u, KV, KV, eps, nullptr), "ref kn2");
        }

        const bool is_swa = use_swa_ring && (l == 0u);
        const uint32_t kv_l = use_swa_ring ? 0u : l;
        const auto bt_use = is_swa ? swa_ref->device_view().block_table : table;
        const auto bkv_use = is_swa ? swa_ref->device_view().kv_bf16 : ref_bkv;
        const auto fkv_use = is_swa ? swa_ref->device_view().kv_fp8 : ref_fkv;
        const auto rkv_use = is_swa ? swa_ref->device_view().kv_rotg4 : ref_rkv;

        append_kv_any(kv_dtype, k_rdy, v_raw, KV, d_slots, d_pos, bt_use,
                      rows, kv_l, bkv_use, fkv_use, rkv_use);

        PagedAttentionCommonArgs pa{};
        pa.q = q_rdy; pa.output = ctx_f32; pa.q_row_stride = Q; pa.output_row_stride = Q;
        pa.output_dtype = PagedAttentionOutputDType::F32;
        pa.row_sequence_slots = d_slots; pa.row_positions = d_pos;
        pa.block_tables = bt_use.block_tables; pa.block_table_stride = bt_use.block_table_stride;
        pa.max_sequences = bt_use.max_sequences;
        pa.rows = rows; pa.layer = kv_l; pa.q_heads = q_heads; pa.kv_heads = kv_heads;
        pa.head_dim = 128u; pa.scale = scale; pa.sliding_window = (l == 0u) ? swa_window : 0u;
        pa.tree_anc_offsets = d_anc_off; pa.tree_anc_positions = d_anc_pos;
        pa.tree_committed_end = tree_mode ? prefill_len : 0u; pa.tree_committed_end_rows = d_comm_rows;

        if (kv_dtype == KVCacheDType::BF16) {
            pa.page_tokens = bkv_use.page_tokens; pa.num_pages = bkv_use.num_pages;
            pa.num_attention_layers = bkv_use.num_attention_layers;
            pa.elems_per_token = bkv_use.elems_per_token;
            pa.elems_per_page = bkv_use.elems_per_page;
            pa.elems_per_layer = bkv_use.elems_per_layer;
            hip_check(launch_attention_paged_bf16(pa, bkv_use.k_pool, bkv_use.v_pool, nullptr), "ref attn bf16");
        } else if (kv_dtype == KVCacheDType::FP8_E4M3) {
            pa.page_tokens = fkv_use.page_tokens; pa.num_pages = fkv_use.num_pages;
            pa.num_attention_layers = fkv_use.num_attention_layers;
            pa.elems_per_token = fkv_use.elems_per_token;
            pa.elems_per_page = fkv_use.elems_per_page;
            pa.elems_per_layer = fkv_use.elems_per_layer;
            hip_check(launch_attention_paged_fp8_e4m3(
                pa, fkv_use.k_pool, fkv_use.v_pool, fkv_use.k_scale_pool, fkv_use.v_scale_pool, nullptr),
                "ref attn fp8");
        } else {
            pa.page_tokens = rkv_use.page_tokens; pa.num_pages = rkv_use.num_pages;
            pa.num_attention_layers = rkv_use.num_attention_layers;
            pa.elems_per_token = KV; pa.elems_per_page = KV * rkv_use.page_tokens;
            pa.elems_per_layer = KV * rkv_use.page_tokens * rkv_use.num_pages;
            hip_check(launch_attention_paged_rotg4_split(
                pa, rkv_use.k_pool, rkv_use.v_pool, rkv_use.k_sink_pool, rkv_use.v_sink_pool,
                rkv_use.page_sink_ids, rkv_use.sink_slots, rkv_use.sink_slot_tokens, rkv_use.format,
                ref_partials, 4u, nullptr), "ref attn rotg4");
            hip_check(launch_attention_paged_rotg4_reduce(pa, ref_partials, 4u, nullptr), "ref attn rotg4 reduce");
        }

        hip_check(launch_sigmoid_bf16_f32(ag_raw, Q, sig_f32, Q, rows, Q, nullptr), "ref sig");
        hip_check(launch_mul_f32_f32_bf16(ctx_f32, Q, sig_f32, Q, gated, Q, rows, Q, nullptr), "ref mul");
        ref_linear(mats[l][4], gated, o_out, rows, ref_codes, ref_scales, ref_yprime);
        hip_check(launch_rmsnorm(
            o_out, RmsNormDataType::BF16, norms[l][1], RmsNormDataType::BF16,
            RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS,
            post_buf, RmsNormDataType::BF16, rows, H, H, H, H, post_eps, nullptr), "ref post_a");
        hip_check(launch_residual_add_bf16(x_cur, H, post_buf, H, ar_buf, H, rows, H, nullptr), "ref res_a");
        hip_check(launch_rmsnorm(
            ar_buf, RmsNormDataType::BF16, norms[l][2], RmsNormDataType::BF16,
            RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS,
            x_norm, RmsNormDataType::BF16, rows, H, H, H, H, eps, nullptr), "ref pre_f");
        ref_linear(mats[l][5], x_norm, mg_buf, rows, ref_codes, ref_scales, ref_yprime);
        ref_linear(mats[l][6], x_norm, mu_buf, rows, ref_codes, ref_scales, ref_yprime);
        hip_check(launch_swiglu_bf16(mg_buf, F, mu_buf, F, sw_buf, F, rows, F, nullptr, false), "ref swiglu");
        ref_linear(mats[l][7], sw_buf, o_out, rows, ref_codes, ref_scales, ref_yprime);
        hip_check(launch_rmsnorm(
            o_out, RmsNormDataType::BF16, norms[l][3], RmsNormDataType::BF16,
            RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS,
            post_buf, RmsNormDataType::BF16, rows, H, H, H, H, post_eps, nullptr), "ref post_f");
        bf16_t* next_dst = (l + 1u == layers) ? d_out_ref : x_cur;
        hip_check(launch_residual_add_bf16(ar_buf, H, post_buf, H, next_dst, H, rows, H, nullptr), "ref res_f");
        if (l == 0u) {
            hip_check(hipMemcpy(d_tap_ref, x_cur, rows * H * sizeof(bf16_t), hipMemcpyDeviceToDevice), "tap cp");
        }
    }
    hip_check(hipDeviceSynchronize(), "sync ref");

    auto compare = [&](const bf16_t* a_dev, const bf16_t* b_dev, const char* label) {
        std::vector<bf16_t> ha(rows * H), hb(rows * H);
        hip_check(hipMemcpy(ha.data(), a_dev, rows * H * sizeof(bf16_t), hipMemcpyDeviceToHost), "D2H a");
        hip_check(hipMemcpy(hb.data(), b_dev, rows * H * sizeof(bf16_t), hipMemcpyDeviceToHost), "D2H b");
        double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 0; i < ha.size(); ++i) {
            const double va = bf16_to_f32_host(ha[i].data);
            const double vb = bf16_to_f32_host(hb[i].data);
            if (!std::isfinite(va) || !std::isfinite(vb)) {
                std::fprintf(stderr, "NaN/Inf in %s at %zu\n", label, i);
                return false;
            }
            max_abs = std::max(max_abs, std::abs(va - vb));
            sum_sq_err += (va - vb) * (va - vb);
            sum_sq_ref += vb * vb;
        }
        const double rel_l2 = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
        std::printf("  %s (dtype=%u bits=%u rows=%u geom30b=%d tree=%d swa=%d): max_abs=%.5f rel_l2=%.6f\n",
                    label, static_cast<unsigned>(kv_dtype), rotg4_k_bits, rows,
                    int(real_30b_geom), int(tree_mode), int(use_swa_ring), max_abs, rel_l2);
        const bool is_bf16 = (kv_dtype == KVCacheDType::BF16);
        const bool is_out = (std::strcmp(label, "out") == 0);
        const double max_rel = is_bf16 ? 0.020 : (is_out ? 0.085 : 0.040);
        const double max_abs_lim = is_bf16 ? (is_out ? 0.30 : 0.15) : (is_out ? 1.00 : 0.45);
        if (rel_l2 > max_rel || max_abs > max_abs_lim) {
            std::fprintf(stderr, "FAIL: %s drift too large (max_abs=%.5f rel_l2=%.6f)\n",
                         label, max_abs, rel_l2);
            return false;
        }
        return true;
    };

    return compare(d_tap_mk, d_tap_ref, "tap0") && compare(d_out_mk, d_out_ref, "out");
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("test_muse_glimmer_verify_megakernel: SKIP (no GPU)\n");
        return 77;
    }
    bool ok = true;
    ok &= run_case(KVCacheDType::ROTG4, 5u, 5u, true, false, true);
    ok &= run_case(KVCacheDType::ROTG4, 4u, 4u, false, false, true);
    ok &= run_case(KVCacheDType::FP8_E4M3, 0u, 5u, true, false, true);
    ok &= run_case(KVCacheDType::BF16, 0u, 5u, true, false, true);
    ok &= run_case(KVCacheDType::ROTG4, 5u, 16u, true, false, true);
    ok &= run_case(KVCacheDType::ROTG4, 5u, 24u, true, false, true);
    ok &= run_case(KVCacheDType::ROTG4, 5u, 5u, false, true, true);
    ok &= run_case(KVCacheDType::ROTG4, 5u, 5u, false, false, false);
    if (!ok) return 1;
    std::printf("test_muse_glimmer_verify_megakernel: PASS\n");
    return 0;
}
