#include <shelf/models/muse_glimmer/kernels/qsa_teacher_dump.h>

#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {
namespace {

constexpr std::uint32_t kPageTokens = 16u;
constexpr std::uint32_t kHeadDim = 128u;
constexpr std::uint32_t kMicroBlock = 4u;
constexpr std::uint32_t kTopM = 128u;

__device__ __forceinline__ float bf16_load_f32(bf16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v.data));
}

__device__ __forceinline__ void load_unrotated_k_tok_warp(
    bool is_rotg4,
    const ::shelf::state::PagedKVPoolRotG4View& rkv,
    const ::shelf::state::PagedKVPoolBF16View& bkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t page_base,
    std::uint32_t tok,
    std::uint32_t kv_heads,
    std::uint32_t kv_head,
    std::uint32_t lane,
    float (&out)[4]) {
    const std::uint32_t d0 = lane * 4u;
    if (is_rotg4) {
        using namespace ::shelf::kernel::detail::rotg4;
        const std::uint32_t pos = page_base + tok;
        const std::uint32_t sid =
            (rkv.format.sink_tokens > 0u && pos < rkv.format.sink_tokens &&
             rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
             tok < rkv.sink_slot_tokens)
                ? rkv.page_sink_ids[phys]
                : 0xFFFFFFFFu;
        if (sid < rkv.sink_slots && rkv.k_sink_pool != nullptr) {
            const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kv_heads) * kHeadDim;
            const std::uint64_t sink_elems_slot =
                static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
            const std::uint64_t sink_elems_layer =
                static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
            const std::uint64_t soff =
                static_cast<std::uint64_t>(kv_layer) * sink_elems_layer +
                static_cast<std::uint64_t>(sid) * sink_elems_slot +
                static_cast<std::uint64_t>(tok) * sink_elems_tok +
                static_cast<std::uint64_t>(kv_head) * kHeadDim + d0;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                out[e] = __half2float(__ushort_as_half(rkv.k_sink_pool[soff + e]));
            }
        } else {
            const std::uint32_t vram_pages =
                rkv.vram_num_pages != 0u ? rkv.vram_num_pages : rkv.num_pages;
            const bool is_host = (rkv.k_host_pool != nullptr && phys >= vram_pages);
            const std::uint32_t local_page = is_host ? (phys - vram_pages) : phys;
            const std::uint32_t stride_pages = is_host ? rkv.host_num_pages : vram_pages;
            const std::uint64_t vecs_per_layer =
                static_cast<std::uint64_t>(stride_pages) * kPageTokens * kv_heads;
            const std::uint64_t vec =
                static_cast<std::uint64_t>(kv_layer) * vecs_per_layer +
                (static_cast<std::uint64_t>(local_page) * kPageTokens + tok) * kv_heads + kv_head;
            const std::uint32_t kbits = rkv.format.k_bits;
            const std::uint32_t kslot = (kbits == 5u) ? 88u : 72u;
            decode_rotg4_128_rot4(
                (is_host ? rkv.k_host_pool : rkv.k_pool) + vec * kslot,
                kbits, lane, out);
        }
        wht128_warp(out, lane);
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out[e] *= sign_of(d0 + e, kSaltKQ);
        }
    } else {
        const std::uint64_t off =
            static_cast<std::uint64_t>(kv_layer) * bkv.elems_per_layer +
            static_cast<std::uint64_t>(phys) * bkv.elems_per_page +
            static_cast<std::uint64_t>(tok) * bkv.elems_per_token +
            static_cast<std::uint64_t>(kv_head) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out[e] = bf16_load_f32(bkv.k_pool[off + e]);
        }
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_dump_hbar_kernel(
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    std::uint32_t hidden_size,
    float eps,
    std::uint32_t num_blocks,
    std::int8_t* out_i8,
    float* out_scales) {
    const std::uint32_t b = blockIdx.x;
    if (b >= num_blocks) return;
    const std::uint32_t tid = threadIdx.x;
    __shared__ float s_red[256];
    __shared__ float s_inv_rms[4];

    for (std::uint32_t j = 0u; j < 4u; ++j) {
        const bf16_t* row = token_hidden + static_cast<std::size_t>(b * 4u + j) * hidden_size;
        float acc = 0.0f;
        for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
            const float v = bf16_load_f32(row[d]);
            acc += v * v;
        }
        s_red[tid] = acc;
        __syncthreads();
        for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        if (tid == 0u) {
            s_inv_rms[j] = rsqrtf(s_red[0] / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();
    }

    float local_max = 0.0f;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float w = 1.0f + bf16_load_f32(input_layernorm[d]);
        float avg = 0.0f;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            const float x = bf16_load_f32(
                token_hidden[static_cast<std::size_t>(b * 4u + j) * hidden_size + d]);
            avg += x * s_inv_rms[j];
        }
        avg *= 0.25f * w;
        local_max = fmaxf(local_max, fabsf(avg));
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    const float scale = fmaxf(s_red[0] / 127.0f, 1e-8f);
    if (tid == 0u) out_scales[b] = scale;
    const float inv_scale = 1.0f / scale;

    std::int8_t* dst = out_i8 + static_cast<std::size_t>(b) * hidden_size;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float w = 1.0f + bf16_load_f32(input_layernorm[d]);
        float avg = 0.0f;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            const float x = bf16_load_f32(
                token_hidden[static_cast<std::size_t>(b * 4u + j) * hidden_size + d]);
            avg += x * s_inv_rms[j];
        }
        const float qv = rintf(fmaxf(-127.0f, fminf(127.0f, (avg * 0.25f * w) * inv_scale)));
        dst[d] = static_cast<std::int8_t>(static_cast<int>(qv));
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_dump_hq_kernel(
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    const std::uint32_t* sel_rows,
    std::uint32_t num_sel,
    std::uint32_t hidden_size,
    float eps,
    std::int8_t* out_i8,
    float* out_scales) {
    const std::uint32_t qi = blockIdx.x;
    if (qi >= num_sel) return;
    const std::uint32_t r = sel_rows[qi];
    const std::uint32_t tid = threadIdx.x;
    const bf16_t* row = token_hidden + static_cast<std::size_t>(r) * hidden_size;
    __shared__ float s_red[256];

    float acc = 0.0f;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_load_f32(row[d]);
        acc += v * v;
    }
    s_red[tid] = acc;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_red[0] / static_cast<float>(hidden_size) + eps);

    float local_max = 0.0f;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_load_f32(row[d]) * inv_rms * (1.0f + bf16_load_f32(input_layernorm[d]));
        local_max = fmaxf(local_max, fabsf(v));
    }
    s_red[tid] = local_max;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    const float scale = fmaxf(s_red[0] / 127.0f, 1e-8f);
    if (tid == 0u) out_scales[qi] = scale;
    const float inv_scale = 1.0f / scale;

    std::int8_t* dst = out_i8 + static_cast<std::size_t>(qi) * hidden_size;
    for (std::uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_load_f32(row[d]) * inv_rms * (1.0f + bf16_load_f32(input_layernorm[d]));
        dst[d] = static_cast<std::int8_t>(static_cast<int>(
            rintf(fmaxf(-127.0f, fminf(127.0f, v * inv_scale)))));
    }
}

__global__ __launch_bounds__(256u)
void muse_qsa_dump_teacher_blocks_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    const std::uint32_t* sel_rows,
    const std::uint32_t* sel_positions,
    std::uint32_t num_sel,
    std::uint32_t seq_slot,
    const std::uint32_t* block_tables,
    std::uint32_t block_table_stride,
    std::uint32_t kv_layer,
    bool is_rotg4,
    ::shelf::state::PagedKVPoolRotG4View kv_rotg4,
    ::shelf::state::PagedKVPoolBF16View kv_bf16,
    float sm_scale,
    std::uint32_t max_blocks_out,
    float* out_block_scores) {
    const std::uint32_t qi = blockIdx.x;
    if (qi >= num_sel) return;
    const std::uint32_t r = sel_rows[qi];
    const std::uint32_t pos = sel_positions[qi];
    const std::uint32_t num_blocks = (pos + 1u + kMicroBlock - 1u) / kMicroBlock;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t kvh_my = warp >> 2u;

    float qv0[4], qv1[4], qv2[4], qv3[4];
    const std::uint32_t qh0 = warp * 4u;
    const bf16_t* qrow = q_ready + static_cast<std::size_t>(r) * q_row_stride;
    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        qv0[e] = bf16_load_f32(qrow[(qh0 + 0u) * kHeadDim + d0 + e]);
        qv1[e] = bf16_load_f32(qrow[(qh0 + 1u) * kHeadDim + d0 + e]);
        qv2[e] = bf16_load_f32(qrow[(qh0 + 2u) * kHeadDim + d0 + e]);
        qv3[e] = bf16_load_f32(qrow[(qh0 + 3u) * kHeadDim + d0 + e]);
    }

    __shared__ float k_lds[2][4][kHeadDim];
    __shared__ float p_lds[8][4];

    const std::uint32_t* bt = block_tables + static_cast<std::size_t>(seq_slot) * block_table_stride;

    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;

    for (std::uint32_t b = 0u; b < num_blocks; ++b) {
        const std::uint32_t base_t = b * kMicroBlock;
        const std::uint32_t lp = base_t / kPageTokens;
        const std::uint32_t phys = bt[lp];
        const std::uint32_t page_base = lp * kPageTokens;
        const std::uint32_t load_kvh = warp >> 2u;
        const std::uint32_t load_j = warp & 3u;
        const std::uint32_t load_t = base_t + load_j;
        float kv4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (load_t <= pos) {
            load_unrotated_k_tok_warp(
                is_rotg4, kv_rotg4, kv_bf16, kv_layer, phys,
                page_base, load_t - page_base, 2u, load_kvh, lane, kv4);
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            k_lds[load_kvh][load_j][d0 + e] = kv4[e];
        }
        __syncthreads();

        for (std::uint32_t j = 0u; j < kMicroBlock; ++j) {
            if (base_t + j > pos) break;
            float kc[4];
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) kc[e] = k_lds[kvh_my][j][d0 + e];
            const float s0 = ::shelf::kernel::device::wave32_sum(
                qv0[0]*kc[0] + qv0[1]*kc[1] + qv0[2]*kc[2] + qv0[3]*kc[3]) * sm_scale;
            const float s1 = ::shelf::kernel::device::wave32_sum(
                qv1[0]*kc[0] + qv1[1]*kc[1] + qv1[2]*kc[2] + qv1[3]*kc[3]) * sm_scale;
            const float s2 = ::shelf::kernel::device::wave32_sum(
                qv2[0]*kc[0] + qv2[1]*kc[1] + qv2[2]*kc[2] + qv2[3]*kc[3]) * sm_scale;
            const float s3 = ::shelf::kernel::device::wave32_sum(
                qv3[0]*kc[0] + qv3[1]*kc[1] + qv3[2]*kc[2] + qv3[3]*kc[3]) * sm_scale;
            const float nm0 = fmaxf(m0, s0);
            l0 = l0 * expf(m0 - nm0) + expf(s0 - nm0);
            m0 = nm0;
            const float nm1 = fmaxf(m1, s1);
            l1 = l1 * expf(m1 - nm1) + expf(s1 - nm1);
            m1 = nm1;
            const float nm2 = fmaxf(m2, s2);
            l2 = l2 * expf(m2 - nm2) + expf(s2 - nm2);
            m2 = nm2;
            const float nm3 = fmaxf(m3, s3);
            l3 = l3 * expf(m3 - nm3) + expf(s3 - nm3);
            m3 = nm3;
        }
        __syncthreads();
    }

    const float lse0 = m0 + logf(fmaxf(l0, 1e-30f));
    const float lse1 = m1 + logf(fmaxf(l1, 1e-30f));
    const float lse2 = m2 + logf(fmaxf(l2, 1e-30f));
    const float lse3 = m3 + logf(fmaxf(l3, 1e-30f));

    float* dst_row = out_block_scores + static_cast<std::size_t>(qi) * max_blocks_out;
    for (std::uint32_t b = 0u; b < num_blocks; ++b) {
        const std::uint32_t base_t = b * kMicroBlock;
        const std::uint32_t lp = base_t / kPageTokens;
        const std::uint32_t phys = bt[lp];
        const std::uint32_t page_base = lp * kPageTokens;
        const std::uint32_t load_kvh = warp >> 2u;
        const std::uint32_t load_j = warp & 3u;
        const std::uint32_t load_t = base_t + load_j;
        float kv4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (load_t <= pos) {
            load_unrotated_k_tok_warp(
                is_rotg4, kv_rotg4, kv_bf16, kv_layer, phys,
                page_base, load_t - page_base, 2u, load_kvh, lane, kv4);
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            k_lds[load_kvh][load_j][d0 + e] = kv4[e];
        }
        __syncthreads();

        for (std::uint32_t j = 0u; j < kMicroBlock; ++j) {
            float ps = 0.0f;
            if (base_t + j <= pos) {
                float kc[4];
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) kc[e] = k_lds[kvh_my][j][d0 + e];
                const float s0 = ::shelf::kernel::device::wave32_sum(
                    qv0[0]*kc[0] + qv0[1]*kc[1] + qv0[2]*kc[2] + qv0[3]*kc[3]) * sm_scale;
                const float s1 = ::shelf::kernel::device::wave32_sum(
                    qv1[0]*kc[0] + qv1[1]*kc[1] + qv1[2]*kc[2] + qv1[3]*kc[3]) * sm_scale;
                const float s2 = ::shelf::kernel::device::wave32_sum(
                    qv2[0]*kc[0] + qv2[1]*kc[1] + qv2[2]*kc[2] + qv2[3]*kc[3]) * sm_scale;
                const float s3 = ::shelf::kernel::device::wave32_sum(
                    qv3[0]*kc[0] + qv3[1]*kc[1] + qv3[2]*kc[2] + qv3[3]*kc[3]) * sm_scale;
                ps = expf(s0 - lse0) + expf(s1 - lse1) + expf(s2 - lse2) + expf(s3 - lse3);
            }
            if (lane == 0u) p_lds[warp][j] = ps;
        }
        __syncthreads();
        if (threadIdx.x == 0u && b < max_blocks_out) {
            float bmax = 0.0f;
            #pragma unroll
            for (std::uint32_t j = 0u; j < kMicroBlock; ++j) {
                float sum_h = 0.0f;
                #pragma unroll
                for (std::uint32_t w = 0u; w < 8u; ++w) sum_h += p_lds[w][j];
                bmax = fmaxf(bmax, sum_h * (1.0f / 32.0f));
            }
            dst_row[b] = bmax;
        }
        __syncthreads();
    }
}

struct DumpBuffers {
    std::mutex mu;
    std::uint32_t seq_id = 0u;
    bool has_seq = false;
    std::int8_t* d_hbar_i8 = nullptr;
    float* d_hbar_sc = nullptr;
    std::size_t hbar_cap = 0u;
    std::int8_t* d_hq_i8 = nullptr;
    float* d_hq_sc = nullptr;
    std::uint32_t* d_sel_rows = nullptr;
    std::uint32_t* d_sel_pos = nullptr;
    std::size_t hq_cap = 0u;
    float* d_bscores = nullptr;
    std::size_t bscores_cap = 0u;

    void shutdown() noexcept {
        if (d_hbar_i8) { (void)hipFree(d_hbar_i8); d_hbar_i8 = nullptr; }
        if (d_hbar_sc) { (void)hipFree(d_hbar_sc); d_hbar_sc = nullptr; }
        if (d_hq_i8) { (void)hipFree(d_hq_i8); d_hq_i8 = nullptr; }
        if (d_hq_sc) { (void)hipFree(d_hq_sc); d_hq_sc = nullptr; }
        if (d_sel_rows) { (void)hipFree(d_sel_rows); d_sel_rows = nullptr; }
        if (d_sel_pos) { (void)hipFree(d_sel_pos); d_sel_pos = nullptr; }
        if (d_bscores) { (void)hipFree(d_bscores); d_bscores = nullptr; }
        hbar_cap = hq_cap = bscores_cap = 0u;
    }

    ~DumpBuffers() { shutdown(); }
};

DumpBuffers& dump_state() {
    static DumpBuffers st;
    return st;
}

std::uint32_t read_env_u32(const char* name, std::uint32_t def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    const unsigned long x = std::strtoul(v, nullptr, 10);
    return x > 0ul ? static_cast<std::uint32_t>(x) : def_val;
}

void append_bytes(const std::filesystem::path& path, const void* data, std::size_t nbytes) {
    FILE* f = std::fopen(path.c_str(), "ab");
    if (f == nullptr) return;
    if (nbytes > 0u) (void)std::fwrite(data, 1u, nbytes, f);
    std::fclose(f);
}

}

bool muse_qsa_teacher_dump_enabled() noexcept {
    const char* v = std::getenv("SHELF_MUSE_QSA_TEACHER_DUMP_DIR");
    return v != nullptr && v[0] != '\0';
}

Status maybe_dump_muse_qsa_teacher_layer(
    std::uint32_t global_layer_idx,
    std::uint32_t kv_layer,
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    float rms_norm_eps,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    std::uint32_t hidden_size,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!muse_qsa_teacher_dump_enabled()) return Status::make_ok();
    if (ctx.actual_rows < kMicroBlock || q_heads != 32u || kv_heads != 2u || head_dim != kHeadDim) {
        return Status::make_ok();
    }
    const bool is_rotg4 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::ROTG4);
    const bool is_bf16 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return Status::make_ok();

    const char* dump_root = std::getenv("SHELF_MUSE_QSA_TEACHER_DUMP_DIR");
    if (dump_root == nullptr || dump_root[0] == '\0') return Status::make_ok();

    const std::uint32_t rows = ctx.actual_rows;
    std::vector<std::uint32_t> h_pos(rows, 0u);
    std::vector<std::uint32_t> h_slots(rows, 0u);
    hipError_t err = hipMemcpyAsync(
        h_pos.data(), ctx.row_positions, rows * sizeof(std::uint32_t),
        hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump pos", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipMemcpyAsync(
        h_slots.data(), ctx.row_sequence_slots, rows * sizeof(std::uint32_t),
        hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump slots", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipStreamSynchronize(stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump sync", hipGetErrorString(err), __FILE__, __LINE__);

    const std::uint32_t seq_slot = h_slots[0];
    for (std::uint32_t r = 1u; r < rows; ++r) {
        if (h_slots[r] != seq_slot) return Status::make_ok();
    }

    auto& st = dump_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (global_layer_idx == 0u && h_pos[0] == 0u) {
        if (st.has_seq) ++st.seq_id;
        st.has_seq = true;
    }
    if (!st.has_seq) return Status::make_ok();

    char seq_buf[32];
    std::snprintf(seq_buf, sizeof(seq_buf), "seq_%05u", st.seq_id);
    const std::filesystem::path seq_dir = std::filesystem::path(dump_root) / seq_buf;
    std::error_code ec;
    std::filesystem::create_directories(seq_dir, ec);

    const std::uint32_t num_blocks = rows / kMicroBlock;
    if (num_blocks > 0u && (h_pos[0] % kMicroBlock) == 0u) {
        const std::size_t need_i8 = static_cast<std::size_t>(num_blocks) * hidden_size;
        if (st.hbar_cap < need_i8) {
            if (st.d_hbar_i8) (void)hipFree(st.d_hbar_i8);
            if (st.d_hbar_sc) (void)hipFree(st.d_hbar_sc);
            st.d_hbar_i8 = nullptr;
            st.d_hbar_sc = nullptr;
            err = hipMalloc(&st.d_hbar_i8, need_i8);
            if (err != hipSuccess) return Status::hip_error("qsa dump alloc hbar", hipGetErrorString(err), __FILE__, __LINE__);
            err = hipMalloc(&st.d_hbar_sc, static_cast<std::size_t>(num_blocks) * sizeof(float));
            if (err != hipSuccess) return Status::hip_error("qsa dump alloc hbar_sc", hipGetErrorString(err), __FILE__, __LINE__);
            st.hbar_cap = need_i8;
        }
        muse_qsa_dump_hbar_kernel<<<dim3(num_blocks), dim3(256u), 0u, stream>>>(
            token_hidden, input_layernorm, hidden_size, rms_norm_eps,
            num_blocks, st.d_hbar_i8, st.d_hbar_sc);
        std::vector<std::int8_t> h_hbar_i8(need_i8);
        std::vector<float> h_hbar_sc(num_blocks);
        err = hipMemcpyAsync(h_hbar_i8.data(), st.d_hbar_i8, need_i8, hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) return Status::hip_error("qsa dump hbar d2h", hipGetErrorString(err), __FILE__, __LINE__);
        err = hipMemcpyAsync(h_hbar_sc.data(), st.d_hbar_sc, num_blocks * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (err != hipSuccess) return Status::hip_error("qsa dump hbar_sc d2h", hipGetErrorString(err), __FILE__, __LINE__);
        err = hipStreamSynchronize(stream);
        if (err != hipSuccess) return Status::hip_error("qsa dump hbar sync", hipGetErrorString(err), __FILE__, __LINE__);
        char fn1[64], fn2[64];
        std::snprintf(fn1, sizeof(fn1), "hbar_g%02u.i8", global_layer_idx);
        std::snprintf(fn2, sizeof(fn2), "hbar_g%02u.sc", global_layer_idx);
        append_bytes(seq_dir / fn1, h_hbar_i8.data(), h_hbar_i8.size());
        append_bytes(seq_dir / fn2, h_hbar_sc.data(), h_hbar_sc.size() * sizeof(float));
    }

    const std::uint32_t stride = read_env_u32("SHELF_MUSE_QSA_TEACHER_STRIDE", 32u);
    const std::uint32_t tail_pos = read_env_u32("SHELF_MUSE_QSA_TEACHER_TAIL_POS", 15600u);
    const std::uint32_t tail_step = read_env_u32("SHELF_MUSE_QSA_TEACHER_TAIL_STEP", 4u);
    const std::uint32_t sink_blocks = read_env_u32("SHELF_MUSE_QSA_TEACHER_SINK_BLOCKS", 16u);
    const std::uint32_t local_blocks = read_env_u32("SHELF_MUSE_QSA_TEACHER_LOCAL_BLOCKS", 128u);
    const std::uint32_t env_min_pos = read_env_u32("SHELF_MUSE_QSA_TEACHER_MIN_POS", 0u);
    const bool use_id32 = read_env_u32("SHELF_MUSE_QSA_TEACHER_ID32", 0u) != 0u;
    const std::uint32_t min_pos = std::max((sink_blocks + local_blocks + 4u) * kMicroBlock, env_min_pos);

    std::vector<std::uint32_t> sel_rows;
    std::vector<std::uint32_t> sel_pos;
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::uint32_t p = h_pos[r];
        if (p < min_pos) continue;
        const std::uint32_t step = (p >= tail_pos) ? tail_step : stride;
        if ((p % step) == 0u) {
            sel_rows.push_back(r);
            sel_pos.push_back(p);
        }
    }
    if (sel_rows.empty()) return Status::make_ok();

    const std::uint32_t num_sel = static_cast<std::uint32_t>(sel_rows.size());
    const std::uint32_t max_pos = sel_pos.back();
    const std::uint32_t max_blocks_out = (max_pos + 1u + kMicroBlock - 1u) / kMicroBlock;

    if (st.hq_cap < num_sel) {
        if (st.d_hq_i8) (void)hipFree(st.d_hq_i8);
        if (st.d_hq_sc) (void)hipFree(st.d_hq_sc);
        if (st.d_sel_rows) (void)hipFree(st.d_sel_rows);
        if (st.d_sel_pos) (void)hipFree(st.d_sel_pos);
        st.d_hq_i8 = nullptr; st.d_hq_sc = nullptr; st.d_sel_rows = nullptr; st.d_sel_pos = nullptr;
        err = hipMalloc(&st.d_hq_i8, static_cast<std::size_t>(num_sel) * hidden_size);
        if (err != hipSuccess) return Status::hip_error("qsa dump alloc hq", hipGetErrorString(err), __FILE__, __LINE__);
        err = hipMalloc(&st.d_hq_sc, static_cast<std::size_t>(num_sel) * sizeof(float));
        if (err != hipSuccess) return Status::hip_error("qsa dump alloc hq_sc", hipGetErrorString(err), __FILE__, __LINE__);
        err = hipMalloc(&st.d_sel_rows, static_cast<std::size_t>(num_sel) * sizeof(std::uint32_t));
        if (err != hipSuccess) return Status::hip_error("qsa dump alloc sr", hipGetErrorString(err), __FILE__, __LINE__);
        err = hipMalloc(&st.d_sel_pos, static_cast<std::size_t>(num_sel) * sizeof(std::uint32_t));
        if (err != hipSuccess) return Status::hip_error("qsa dump alloc sp", hipGetErrorString(err), __FILE__, __LINE__);
        st.hq_cap = num_sel;
    }

    const std::size_t need_bs = static_cast<std::size_t>(num_sel) * max_blocks_out;
    if (st.bscores_cap < need_bs) {
        if (st.d_bscores) (void)hipFree(st.d_bscores);
        st.d_bscores = nullptr;
        err = hipMalloc(&st.d_bscores, need_bs * sizeof(float));
        if (err != hipSuccess) return Status::hip_error("qsa dump alloc bs", hipGetErrorString(err), __FILE__, __LINE__);
        st.bscores_cap = need_bs;
    }

    err = hipMemcpyAsync(st.d_sel_rows, sel_rows.data(), num_sel * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump h2d sr", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipMemcpyAsync(st.d_sel_pos, sel_pos.data(), num_sel * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump h2d sp", hipGetErrorString(err), __FILE__, __LINE__);

    muse_qsa_dump_hq_kernel<<<dim3(num_sel), dim3(256u), 0u, stream>>>(
        token_hidden, input_layernorm, st.d_sel_rows, num_sel,
        hidden_size, rms_norm_eps, st.d_hq_i8, st.d_hq_sc);

    muse_qsa_dump_teacher_blocks_kernel<<<dim3(num_sel), dim3(256u), 0u, stream>>>(
        q_ready, q_row_stride, st.d_sel_rows, st.d_sel_pos, num_sel,
        seq_slot, ctx.model_state.block_table.block_tables,
        ctx.model_state.block_table.block_table_stride,
        kv_layer, is_rotg4, ctx.model_state.kv_rotg4, ctx.model_state.kv_bf16,
        sm_scale, max_blocks_out, st.d_bscores);

    std::vector<std::int8_t> h_hq_i8(static_cast<std::size_t>(num_sel) * hidden_size);
    std::vector<float> h_hq_sc(num_sel);
    std::vector<float> h_bscores(need_bs);
    err = hipMemcpyAsync(h_hq_i8.data(), st.d_hq_i8, h_hq_i8.size(), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump d2h hq", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipMemcpyAsync(h_hq_sc.data(), st.d_hq_sc, num_sel * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump d2h hq_sc", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipMemcpyAsync(h_bscores.data(), st.d_bscores, need_bs * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump d2h bs", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipStreamSynchronize(stream);
    if (err != hipSuccess) return Status::hip_error("qsa dump sync2", hipGetErrorString(err), __FILE__, __LINE__);

    struct TeacherRec16 {
        std::uint32_t pos;
        float far_mass;
        std::uint16_t top_ids[kTopM];
        float top_scores[kTopM];
    };
    struct TeacherRec32 {
        std::uint32_t pos;
        float far_mass;
        std::uint32_t top_ids[kTopM];
        float top_scores[kTopM];
    };
    std::vector<TeacherRec16> recs16;
    std::vector<TeacherRec32> recs32;
    if (use_id32) {
        recs32.resize(num_sel);
    } else {
        recs16.resize(num_sel);
    }
    std::vector<std::pair<float, std::uint32_t>> cand;
    for (std::uint32_t qi = 0u; qi < num_sel; ++qi) {
        const std::uint32_t p = sel_pos[qi];
        const std::uint32_t cur_blocks = (p + 1u) / kMicroBlock;
        const std::uint32_t far_end =
            (cur_blocks > local_blocks) ? (cur_blocks - local_blocks) : 0u;
        const float* row_s = h_bscores.data() + static_cast<std::size_t>(qi) * max_blocks_out;
        float far_mass = 0.0f;
        cand.clear();
        for (std::uint32_t b = sink_blocks; b < far_end; ++b) {
            const float sc = row_s[b];
            far_mass += sc;
            cand.emplace_back(sc, b);
        }
        const std::size_t take = std::min<std::size_t>(kTopM, cand.size());
        if (take > 0u) {
            std::nth_element(
                cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(take), cand.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
            std::sort(
                cand.begin(), cand.begin() + static_cast<std::ptrdiff_t>(take),
                [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        if (use_id32) {
            TeacherRec32 rec{};
            rec.pos = p;
            rec.far_mass = far_mass;
            for (std::size_t k = 0u; k < take; ++k) {
                rec.top_ids[k] = cand[k].second;
                rec.top_scores[k] = cand[k].first;
            }
            recs32[qi] = rec;
        } else {
            TeacherRec16 rec{};
            rec.pos = p;
            rec.far_mass = far_mass;
            for (std::size_t k = 0u; k < take; ++k) {
                rec.top_ids[k] = static_cast<std::uint16_t>(cand[k].second);
                rec.top_scores[k] = cand[k].first;
            }
            recs16[qi] = rec;
        }
    }

    char fq1[64], fq2[64], ft[64];
    std::snprintf(fq1, sizeof(fq1), "hq_g%02u.i8", global_layer_idx);
    std::snprintf(fq2, sizeof(fq2), "hq_g%02u.sc", global_layer_idx);
    std::snprintf(ft, sizeof(ft), use_id32 ? "teacher32_g%02u.bin" : "teacher_g%02u.bin", global_layer_idx);
    append_bytes(seq_dir / fq1, h_hq_i8.data(), h_hq_i8.size());
    append_bytes(seq_dir / fq2, h_hq_sc.data(), h_hq_sc.size() * sizeof(float));
    if (use_id32) {
        append_bytes(seq_dir / ft, recs32.data(), recs32.size() * sizeof(TeacherRec32));
    } else {
        append_bytes(seq_dir / ft, recs16.data(), recs16.size() * sizeof(TeacherRec16));
    }
    return Status::make_ok();
}

}
