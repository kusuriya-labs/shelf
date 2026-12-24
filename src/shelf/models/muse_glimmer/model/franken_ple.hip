#include <shelf/models/muse_glimmer/franken_ple.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/qwen4/moe/config.h>

#include <hip/hip_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace shelf::muse_glimmer {
namespace {

struct SfpleHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t ple_dim;
    std::uint32_t hidden_size;
    std::uint32_t gate_rank;
    std::uint32_t inject_layer;
    std::uint32_t flags;
    float default_alpha;
    float gate_bias;
    std::uint32_t reserved[6];
};
static_assert(sizeof(SfpleHeader) == 64u);

struct SfdpleHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t num_slots;
    std::uint32_t rank;
    std::uint32_t hidden_size;
    float default_alpha;
    std::uint32_t reserved[8];
};
static_assert(sizeof(SfdpleHeader) == 60u);

struct SfdpleV2Header {
    char magic[8];
    std::uint32_t version;
    std::uint32_t rank;
    std::uint32_t hidden_size;
    std::uint32_t gate_dim;
    std::uint32_t way_count;
    float default_alpha;
    std::uint64_t num_slots;
    float gate_tau;
    std::uint32_t flags;
    std::uint64_t table_offset;
    std::uint32_t reserved[2];
};
static_assert(sizeof(SfdpleV2Header) == 64u);

struct Sfl2mHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t query_dim;
    std::uint32_t rank;
    std::uint32_t num_clusters;
    std::uint32_t num_entries;
    std::uint32_t max_steps;
    float default_alpha;
    float tau_sim;
    float tau_margin;
    std::uint32_t flags;
    std::uint32_t reserved[3];
};
static_assert(sizeof(Sfl2mHeader) == 64u);

struct SfmpHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t ple_dim;
    std::uint32_t num_heads;
    std::uint32_t gate_dim;
    std::uint32_t conv_width;
    std::uint64_t num_slots;
    std::uint64_t table_offset;
    std::uint32_t inject_layer;
    float default_alpha;
    float gate_scale;
    float gate_bias;
};
static_assert(sizeof(SfmpHeader) == 64u);

struct DeltaSlotView {
    std::uint64_t key_sig = 0u;
    float val_scale = 0.0f;
    float gate_scale = 0.0f;
    const std::int8_t* val_i8 = nullptr;
    const std::int8_t* key_i8 = nullptr;
};

std::unordered_map<std::uint32_t, std::uint8_t> build_gpt2_unicode_to_byte() {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            ++n;
        }
    }
    std::unordered_map<std::uint32_t, std::uint8_t> inv;
    for (std::size_t i = 0u; i < bs.size(); ++i) {
        inv[static_cast<std::uint32_t>(cs[i])] = static_cast<std::uint8_t>(bs[i]);
    }
    return inv;
}

std::string decode_bytelevel_token(
    const std::string& tok_str,
    const std::unordered_map<std::uint32_t, std::uint8_t>& inv) {
    std::string out;
    out.reserve(tok_str.size());
    std::size_t i = 0u;
    const std::size_t n = tok_str.size();
    while (i < n) {
        const auto c0 = static_cast<std::uint8_t>(tok_str[i]);
        std::uint32_t cp = 0u;
        std::size_t step = 1u;
        if ((c0 & 0x80u) == 0u) {
            cp = c0;
            step = 1u;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < n) {
            cp = ((c0 & 0x1Fu) << 6u) | (static_cast<std::uint8_t>(tok_str[i + 1u]) & 0x3Fu);
            step = 2u;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < n) {
            cp = ((c0 & 0x0Fu) << 12u) |
                 ((static_cast<std::uint8_t>(tok_str[i + 1u]) & 0x3Fu) << 6u) |
                 (static_cast<std::uint8_t>(tok_str[i + 2u]) & 0x3Fu);
            step = 3u;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3u < n) {
            cp = ((c0 & 0x07u) << 18u) |
                 ((static_cast<std::uint8_t>(tok_str[i + 1u]) & 0x3Fu) << 12u) |
                 ((static_cast<std::uint8_t>(tok_str[i + 2u]) & 0x3Fu) << 6u) |
                 (static_cast<std::uint8_t>(tok_str[i + 3u]) & 0x3Fu);
            step = 4u;
        } else {
            out.push_back(static_cast<char>(c0));
            i += 1u;
            continue;
        }
        auto it = inv.find(cp);
        if (it != inv.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(tok_str, i, step);
        }
        i += step;
    }
    return out;
}

__device__ __forceinline__ float bf16_to_f32_ple(bf16_t v) {
    return __uint_as_float(static_cast<std::uint32_t>(v.data) << 16u);
}

__host__ __device__ __forceinline__ bf16_t f32_to_bf16_ple(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    std::uint32_t u = __float_as_uint(v);
#else
    std::uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
#endif
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return bf16_t{(u & 0x007FFFFFu) != 0u ? static_cast<std::uint16_t>(0x7FC0u)
                                              : static_cast<std::uint16_t>(u >> 16u)};
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return bf16_t{static_cast<std::uint16_t>(u >> 16u)};
}

__global__ __launch_bounds__(256u)
void muse_franken_ple_inject_kernel(
    bf16_t* hidden,
    const bf16_t* ple_in,
    const bf16_t* w_val,
    const float* b_val,
    const bf16_t* gate_u,
    const bf16_t* gate_v,
    float gate_bias,
    int has_gate,
    float alpha,
    std::uint32_t row_idx) {
    const std::uint32_t tid = threadIdx.x;
    bf16_t* h_row = hidden + static_cast<std::size_t>(row_idx) * kFrankenHiddenDim;
    __shared__ float s_ple[kFrankenPleDim];
    __shared__ float s_red[256];
    __shared__ float s_gate;
    __shared__ float s_rms_h;
    __shared__ float s_rms_d;

    for (std::uint32_t i = tid; i < kFrankenPleDim; i += 256u) {
        s_ple[i] = bf16_to_f32_ple(ple_in[i]);
    }
    __syncthreads();

    float h_ss = 0.0f;
    for (std::uint32_t i = tid; i < kFrankenHiddenDim; i += 256u) {
        const float hv = bf16_to_f32_ple(h_row[i]);
        h_ss += hv * hv;
    }
    s_red[tid] = h_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        s_rms_h = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
    }

    if (has_gate != 0 && gate_u != nullptr && gate_v != nullptr) {
        float g_acc = 0.0f;
        if (tid < kFrankenGateRank) {
            const bf16_t* urow = gate_u + static_cast<std::size_t>(tid) * kFrankenHiddenDim;
            const bf16_t* vrow = gate_v + static_cast<std::size_t>(tid) * kFrankenPleDim;
            float hu = 0.0f;
            for (std::uint32_t i = 0u; i < kFrankenHiddenDim; ++i) {
                hu += bf16_to_f32_ple(h_row[i]) * bf16_to_f32_ple(urow[i]);
            }
            float pv = 0.0f;
            for (std::uint32_t j = 0u; j < kFrankenPleDim; ++j) {
                pv += s_ple[j] * bf16_to_f32_ple(vrow[j]);
            }
            g_acc = hu * pv;
        }
        s_red[tid] = g_acc;
        __syncthreads();
        for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        if (tid == 0u) {
            const float logit = s_red[0] * (1.0f / static_cast<float>(kFrankenGateRank)) + gate_bias;
            s_gate = 1.0f / (1.0f + expf(-fmaxf(-20.0f, fminf(20.0f, logit))));
        }
    } else if (tid == 0u) {
        s_gate = 1.0f;
    }
    __syncthreads();

    float d_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_val + static_cast<std::size_t>(o) * kFrankenPleDim;
        float acc = (b_val != nullptr) ? b_val[o] : 0.0f;
        for (std::uint32_t j = 0u; j < kFrankenPleDim; ++j) {
            acc += bf16_to_f32_ple(wrow[j]) * s_ple[j];
        }
        d_ss += acc * acc;
    }
    s_red[tid] = d_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        s_rms_d = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
    }
    __syncthreads();

    const float eff_scale = alpha * s_gate * (s_rms_h / fmaxf(s_rms_d, 1e-6f));
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_val + static_cast<std::size_t>(o) * kFrankenPleDim;
        float acc = (b_val != nullptr) ? b_val[o] : 0.0f;
        for (std::uint32_t j = 0u; j < kFrankenPleDim; ++j) {
            acc += bf16_to_f32_ple(wrow[j]) * s_ple[j];
        }
        const float out = bf16_to_f32_ple(h_row[o]) + eff_scale * acc;
        h_row[o] = f32_to_bf16_ple(out);
    }
}

__global__ __launch_bounds__(256u)
void muse_delta_ple_add_kernel(
    bf16_t* hidden,
    const float* delta_vec,
    const float* delta_key,
    const bf16_t* w_out,
    const bf16_t* w_gate,
    std::uint32_t rank,
    std::uint32_t gate_dim,
    std::uint32_t cand_count,
    std::uint32_t gated,
    float gate_tau,
    float alpha,
    std::uint32_t row_idx) {
    const std::uint32_t tid = threadIdx.x;
    if (cand_count == 0u || rank == 0u || rank > kDeltaPleMaxRank) return;
    bf16_t* h_row = hidden + static_cast<std::size_t>(row_idx) * kFrankenHiddenDim;
    __shared__ float s_v[kDeltaPleMaxRank];
    __shared__ float s_q[kDeltaPleMaxGateDim];
    __shared__ float s_w[kDeltaPleMaxAttrCands];
    __shared__ float s_red[256];
    __shared__ float s_rms_h;
    __shared__ float s_scale;
    __shared__ int s_fire;

    float h_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const float hv = bf16_to_f32_ple(h_row[o]);
        h_ss += hv * hv;
    }
    s_red[tid] = h_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        s_rms_h = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
        s_fire = 1;
    }
    __syncthreads();

    if (gated != 0u && gate_dim > 0u && gate_dim <= kDeltaPleMaxGateDim &&
        w_gate != nullptr && delta_key != nullptr) {
        const float inv_rms = 1.0f / s_rms_h;
        if (tid < gate_dim) {
            const bf16_t* grow = w_gate + static_cast<std::size_t>(tid) * kFrankenHiddenDim;
            float acc = 0.0f;
            for (std::uint32_t i = 0u; i < kFrankenHiddenDim; ++i) {
                acc += (bf16_to_f32_ple(h_row[i]) * inv_rms) * bf16_to_f32_ple(grow[i]);
            }
            s_q[tid] = acc;
        }
        __syncthreads();
        if (tid == 0u) {
            float q_ss = 0.0f;
            for (std::uint32_t g = 0u; g < gate_dim; ++g) q_ss += s_q[g] * s_q[g];
            const float inv_qn = rsqrtf(q_ss + 1e-8f);
            for (std::uint32_t g = 0u; g < gate_dim; ++g) s_q[g] *= inv_qn;

            float sims[kDeltaPleMaxAttrCands];
            float best_s = -1e9f;
            const std::uint32_t nc = min(cand_count, kDeltaPleMaxAttrCands);
            for (std::uint32_t c = 0u; c < nc; ++c) {
                const float* kc = delta_key + static_cast<std::size_t>(c) * kDeltaPleMaxGateDim;
                float dot = 0.0f;
                float k_ss = 0.0f;
                for (std::uint32_t g = 0u; g < gate_dim; ++g) {
                    dot += s_q[g] * kc[g];
                    k_ss += kc[g] * kc[g];
                }
                const float sc = (k_ss > 1e-10f) ? (dot * rsqrtf(k_ss + 1e-8f)) : -1.0f;
                sims[c] = sc;
                if (sc > best_s) best_s = sc;
            }
            if (best_s < gate_tau) {
                s_fire = 0;
            } else {
                float wsum = 0.0f;
                for (std::uint32_t c = 0u; c < nc; ++c) {
                    if (sims[c] < gate_tau) {
                        s_w[c] = 0.0f;
                    } else {
                        const float ex = expf(fmaxf(-20.0f, (sims[c] - best_s) * 20.0f));
                        s_w[c] = ex;
                        wsum += ex;
                    }
                }
                const float inv_ws = (wsum > 1e-8f) ? (1.0f / wsum) : 0.0f;
                for (std::uint32_t c = 0u; c < nc; ++c) s_w[c] *= inv_ws;
                if (wsum <= 1e-8f) s_fire = 0;
            }
        }
        __syncthreads();
        if (s_fire == 0) return;
        const std::uint32_t nc = min(cand_count, kDeltaPleMaxAttrCands);
        for (std::uint32_t r = tid; r < rank; r += 256u) {
            float acc = 0.0f;
            for (std::uint32_t c = 0u; c < nc; ++c) {
                acc += s_w[c] * delta_vec[static_cast<std::size_t>(c) * rank + r];
            }
            s_v[r] = acc;
        }
    } else {
        for (std::uint32_t r = tid; r < rank; r += 256u) {
            s_v[r] = delta_vec[r];
        }
    }
    __syncthreads();

    float d_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_out + static_cast<std::size_t>(o) * rank;
        float acc = 0.0f;
        #pragma unroll 4
        for (std::uint32_t r = 0u; r < rank; ++r) {
            acc += bf16_to_f32_ple(wrow[r]) * s_v[r];
        }
        d_ss += acc * acc;
    }
    s_red[tid] = d_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        const float rms_d = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
        s_scale = alpha * (s_rms_h / fmaxf(rms_d, 1e-6f));
    }
    __syncthreads();

    const float eff = s_scale;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_out + static_cast<std::size_t>(o) * rank;
        float acc = 0.0f;
        #pragma unroll 4
        for (std::uint32_t r = 0u; r < rank; ++r) {
            acc += bf16_to_f32_ple(wrow[r]) * s_v[r];
        }
        const float out = bf16_to_f32_ple(h_row[o]) + eff * acc;
        h_row[o] = f32_to_bf16_ple(out);
    }
}

__global__ __launch_bounds__(256u)
void muse_l2_semantic_inject_kernel(
    bf16_t* hidden,
    const bf16_t* w_q,
    const bf16_t* w_out,
    const std::int8_t* centroids_i8,
    const float* centroids_sc,
    const std::uint32_t* cluster_offsets,
    const std::int8_t* keys_i8,
    const float* keys_sc,
    const std::uint32_t* num_steps_arr,
    const std::int32_t* step_toks,
    const std::int8_t* vals_i8,
    const float* vals_sc,
    std::int32_t* sem_state,
    FeedbackEntry* feedback_ring,
    std::uint32_t* feedback_head,
    std::uint32_t query_dim,
    std::uint32_t rank,
    std::uint32_t num_clusters,
    std::uint32_t num_entries,
    std::uint32_t max_steps,
    float tau_sim,
    float tau_margin,
    float alpha,
    std::int32_t last_tok_id,
    std::uint32_t row_pos,
    std::uint32_t reset_state,
    std::uint32_t row_idx) {
    const std::uint32_t tid = threadIdx.x;
    if (num_entries == 0u || query_dim == 0u || query_dim > kSemL2MaxQueryDim ||
        rank == 0u || rank > kSemL2MaxRank || max_steps == 0u || max_steps > kSemL2MaxSteps) {
        return;
    }
    bf16_t* h_row = hidden + static_cast<std::size_t>(row_idx) * kFrankenHiddenDim;
    __shared__ float s_q[kSemL2MaxQueryDim];
    __shared__ float s_v[kSemL2MaxRank];
    __shared__ float s_red[256];
    __shared__ float s_best_s[256];
    __shared__ std::int32_t s_best_e[256];
    __shared__ float s_sec_s[256];
    __shared__ float s_c_sim[kSemL2MaxClusters];
    __shared__ float s_rms_h;
    __shared__ float s_scale;
    __shared__ std::int32_t s_chosen_e;
    __shared__ std::uint32_t s_chosen_step;
    __shared__ std::int32_t s_need_search;
    __shared__ std::uint32_t s_c0;
    __shared__ std::uint32_t s_c1;

    if (tid == 0u) {
        const bool do_reset = (reset_state & 1u) != 0u;
        const bool is_committed = (reset_state & 2u) != 0u;
        if (do_reset) {
            sem_state[0] = -1;
            sem_state[1] = 0;
            sem_state[2] = -1;
        }
        s_chosen_e = -1;
        s_chosen_step = 0u;
        s_need_search = 0;
        const std::int32_t act_e = sem_state[0];
        const std::int32_t act_st = sem_state[1];
        const std::int32_t done_e = sem_state[2];
        if (act_e >= 0 && static_cast<std::uint32_t>(act_e) < num_entries) {
            const std::uint32_t ns = num_steps_arr[act_e];
            std::int32_t matched_k = -1;
            if (act_st > 0 && static_cast<std::uint32_t>(act_st) < ns) {
                const std::uint32_t start_k = static_cast<std::uint32_t>(act_st - 1);
                for (std::uint32_t k = start_k; k + 1u < ns; ++k) {
                    if (step_toks[static_cast<std::size_t>(act_e) * max_steps + k] == last_tok_id) {
                        matched_k = static_cast<std::int32_t>(k);
                        break;
                    }
                }
            }
            if (matched_k >= 0) {
                const std::uint32_t next_s = static_cast<std::uint32_t>(matched_k + 1);
                s_chosen_e = act_e;
                s_chosen_step = next_s;
                if (is_committed) {
                    if (next_s + 1u >= ns) {
                        sem_state[0] = -1;
                        sem_state[1] = 0;
                        sem_state[2] = act_e;
                    } else {
                        sem_state[1] = static_cast<std::int32_t>(next_s + 1u);
                    }
                }
            } else if (is_committed) {
                sem_state[0] = -1;
                sem_state[1] = 0;
                sem_state[2] = act_e;
            }
        } else if (done_e < 0 && is_committed) {
            s_need_search = 1;
        }
    }
    __syncthreads();

    if (s_chosen_e < 0 && s_need_search == 0) {
        return;
    }

    float h_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const float hv = bf16_to_f32_ple(h_row[o]);
        h_ss += hv * hv;
    }
    s_red[tid] = h_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        s_rms_h = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
    }
    __syncthreads();

    if (s_need_search != 0) {
        const float inv_rms = 1.0f / s_rms_h;
        if (tid < query_dim) {
            const bf16_t* qrow = w_q + static_cast<std::size_t>(tid) * kFrankenHiddenDim;
            float acc = 0.0f;
            for (std::uint32_t i = 0u; i < kFrankenHiddenDim; ++i) {
                acc += (bf16_to_f32_ple(h_row[i]) * inv_rms) * bf16_to_f32_ple(qrow[i]);
            }
            s_q[tid] = acc;
        }
        __syncthreads();
        if (tid == 0u) {
            float q_ss = 0.0f;
            for (std::uint32_t d = 0u; d < query_dim; ++d) q_ss += s_q[d] * s_q[d];
            const float inv_qn = rsqrtf(q_ss + 1e-8f);
            for (std::uint32_t d = 0u; d < query_dim; ++d) s_q[d] *= inv_qn;
        }
        __syncthreads();

        const std::uint32_t nc = min(num_clusters, kSemL2MaxClusters);
        if (nc > 1u) {
            if (tid < nc) {
                const std::int8_t* crow = centroids_i8 + static_cast<std::size_t>(tid) * query_dim;
                const float csc = centroids_sc[tid];
                float dot = 0.0f;
                float css = 0.0f;
                for (std::uint32_t d = 0u; d < query_dim; ++d) {
                    const float cv = static_cast<float>(crow[d]) * csc;
                    dot += s_q[d] * cv;
                    css += cv * cv;
                }
                s_c_sim[tid] = (css > 1e-10f) ? (dot * rsqrtf(css + 1e-8f)) : -2.0f;
            }
            __syncthreads();
            if (tid == 0u) {
                float b0 = -1e9f;
                float b1 = -1e9f;
                std::uint32_t i0 = 0u;
                std::uint32_t i1 = 0u;
                for (std::uint32_t c = 0u; c < nc; ++c) {
                    const float sv = s_c_sim[c];
                    if (sv > b0) {
                        b1 = b0;
                        i1 = i0;
                        b0 = sv;
                        i0 = c;
                    } else if (sv > b1) {
                        b1 = sv;
                        i1 = c;
                    }
                }
                s_c0 = i0;
                s_c1 = i1;
            }
            __syncthreads();
        } else if (tid == 0u) {
            s_c0 = 0u;
            s_c1 = 0u;
        }
        __syncthreads();

        float my_b0 = -1e9f;
        std::int32_t my_e0 = -1;
        float my_b1 = -1e9f;
        float my_sum = 0.0f;

        const std::uint32_t probe_cnt = (nc > 1u && s_c1 != s_c0) ? 2u : 1u;
        for (std::uint32_t pi = 0u; pi < probe_cnt; ++pi) {
            const std::uint32_t cid = (pi == 0u) ? s_c0 : s_c1;
            const std::uint32_t beg = cluster_offsets[cid];
            const std::uint32_t end = cluster_offsets[cid + 1u];
            for (std::uint32_t e = beg + tid; e < end; e += 256u) {
                const std::int8_t* krow = keys_i8 + static_cast<std::size_t>(e) * query_dim;
                const float ksc = keys_sc[e];
                float dot = 0.0f;
                float kss = 0.0f;
                for (std::uint32_t d = 0u; d < query_dim; ++d) {
                    const float kv = static_cast<float>(krow[d]) * ksc;
                    dot += s_q[d] * kv;
                    kss += kv * kv;
                }
                const float sim = (kss > 1e-10f) ? (dot * rsqrtf(kss + 1e-8f)) : -2.0f;
                my_sum += sim;
                if (sim > my_b0) {
                    my_b1 = my_b0;
                    my_b0 = sim;
                    my_e0 = static_cast<std::int32_t>(e);
                } else if (sim > my_b1) {
                    my_b1 = sim;
                }
            }
        }
        s_best_s[tid] = my_b0;
        s_best_e[tid] = my_e0;
        s_sec_s[tid] = my_b1;
        s_red[tid] = my_sum;
        __syncthreads();

        if (tid == 0u) {
            float g_b0 = -1e9f;
            std::int32_t g_e0 = -1;
            float g_b1 = -1e9f;
            float g_sum = 0.0f;
            for (std::uint32_t t = 0u; t < 256u; ++t) {
                g_sum += s_red[t];
                const float bs = s_best_s[t];
                const std::int32_t be = s_best_e[t];
                const float ss = s_sec_s[t];
                if (be >= 0) {
                    if (bs > g_b0) {
                        g_b1 = fmaxf(g_b0, ss);
                        g_b0 = bs;
                        g_e0 = be;
                    } else if (bs > g_b1) {
                        g_b1 = bs;
                    }
                    if (ss > g_b1 && be != g_e0) {
                        g_b1 = ss;
                    }
                }
            }
            std::uint32_t total_probed = 0u;
            for (std::uint32_t pi = 0u; pi < probe_cnt; ++pi) {
                const std::uint32_t cid = (pi == 0u) ? s_c0 : s_c1;
                total_probed += (cluster_offsets[cid + 1u] - cluster_offsets[cid]);
            }
            const float bg_mean = (total_probed > 1u)
                ? ((g_sum - g_b0) / static_cast<float>(total_probed - 1u))
                : 0.0f;
            const float margin_bg = g_b0 - bg_mean;
            const float margin_top2 = (total_probed > 1u) ? (g_b0 - g_b1) : 1.0f;
            if (g_e0 >= 0 && g_b0 >= tau_sim && margin_bg >= tau_margin && margin_top2 >= 0.06f) {
                s_chosen_e = g_e0;
                s_chosen_step = 0u;
                const std::uint32_t ns = num_steps_arr[g_e0];
                if (ns > 1u) {
                    sem_state[0] = g_e0;
                    sem_state[1] = 1;
                } else {
                    sem_state[0] = -1;
                    sem_state[1] = 0;
                    sem_state[2] = g_e0;
                }
                sem_state[3] += 1;
                if (feedback_ring != nullptr && feedback_head != nullptr) {
                    const std::uint32_t idx = atomicAdd(feedback_head, 1u) % kFeedbackRingCap;
                    feedback_ring[idx].key_or_entry = static_cast<std::uint64_t>(g_e0);
                    feedback_ring[idx].kind = 1u;
                    feedback_ring[idx].pos = row_pos;
                }
            }
        }
        __syncthreads();
    }

    if (s_chosen_e < 0) return;

    const std::size_t val_step_idx =
        static_cast<std::size_t>(s_chosen_e) * max_steps + s_chosen_step;
    const std::int8_t* vrow = vals_i8 + val_step_idx * rank;
    const float vsc = vals_sc[val_step_idx];
    for (std::uint32_t r = tid; r < rank; r += 256u) {
        s_v[r] = static_cast<float>(vrow[r]) * vsc;
    }
    __syncthreads();

    float d_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_out + static_cast<std::size_t>(o) * rank;
        float acc = 0.0f;
        #pragma unroll 4
        for (std::uint32_t r = 0u; r < rank; ++r) {
            acc += bf16_to_f32_ple(wrow[r]) * s_v[r];
        }
        d_ss += acc * acc;
    }
    s_red[tid] = d_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        const float rms_d = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
        s_scale = alpha * (s_rms_h / fmaxf(rms_d, 1e-6f));
    }
    __syncthreads();

    const float eff = s_scale;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_out + static_cast<std::size_t>(o) * rank;
        float acc = 0.0f;
        #pragma unroll 4
        for (std::uint32_t r = 0u; r < rank; ++r) {
            acc += bf16_to_f32_ple(wrow[r]) * s_v[r];
        }
        const float out = bf16_to_f32_ple(h_row[o]) + eff * acc;
        h_row[o] = f32_to_bf16_ple(out);
    }
}

__global__ __launch_bounds__(256u)
void muse_shallow_ple_direct_kernel(
    bf16_t* hidden,
    const bf16_t* e_conv,
    const bf16_t* w_val,
    const bf16_t* w_key,
    const bf16_t* w_q,
    std::uint32_t ple_dim,
    std::uint32_t gate_dim,
    float alpha,
    float gate_scale,
    float gate_bias) {
    const std::uint32_t m = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    if (ple_dim == 0u || ple_dim > kShallowPleMaxDim || gate_dim > kShallowPleMaxGateDim) return;
    bf16_t* h_row = hidden + static_cast<std::size_t>(m) * kFrankenHiddenDim;
    const bf16_t* e_row = e_conv + static_cast<std::size_t>(m) * ple_dim;

    __shared__ float s_e[kShallowPleMaxDim];
    __shared__ float s_q[kShallowPleMaxGateDim];
    __shared__ float s_k[kShallowPleMaxGateDim];
    __shared__ float s_red[256];
    __shared__ float s_rms_h;
    __shared__ float s_gate;
    __shared__ float s_eff;

    for (std::uint32_t j = tid; j < ple_dim; j += 256u) {
        s_e[j] = bf16_to_f32_ple(e_row[j]);
    }
    float h_ss = 0.0f;
    for (std::uint32_t i = tid; i < kFrankenHiddenDim; i += 256u) {
        const float hv = bf16_to_f32_ple(h_row[i]);
        h_ss += hv * hv;
    }
    s_red[tid] = h_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        s_rms_h = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
    }
    __syncthreads();

    if (gate_dim > 0u && w_q != nullptr && w_key != nullptr) {
        const float inv_h = 1.0f / s_rms_h;
        if (tid < gate_dim) {
            const bf16_t* qrow = w_q + static_cast<std::size_t>(tid) * kFrankenHiddenDim;
            float qacc = 0.0f;
            for (std::uint32_t i = 0u; i < kFrankenHiddenDim; ++i) {
                qacc += (bf16_to_f32_ple(h_row[i]) * inv_h) * bf16_to_f32_ple(qrow[i]);
            }
            s_q[tid] = qacc;
        }
        if (tid >= 128u && tid < 128u + gate_dim) {
            const std::uint32_t g = tid - 128u;
            const bf16_t* krow = w_key + static_cast<std::size_t>(g) * ple_dim;
            float kacc = 0.0f;
            for (std::uint32_t j = 0u; j < ple_dim; ++j) {
                kacc += s_e[j] * bf16_to_f32_ple(krow[j]);
            }
            s_k[g] = kacc;
        }
        __syncthreads();
        if (tid == 0u) {
            float qn = 0.0f;
            float kn = 0.0f;
            float dot = 0.0f;
            for (std::uint32_t g = 0u; g < gate_dim; ++g) {
                qn += s_q[g] * s_q[g];
                kn += s_k[g] * s_k[g];
                dot += s_q[g] * s_k[g];
            }
            const float cos_s = dot * rsqrtf(qn + 1e-8f) * rsqrtf(kn + 1e-8f);
            const float logit = fmaxf(-20.0f, fminf(20.0f, cos_s * gate_scale + gate_bias));
            s_gate = 1.0f / (1.0f + expf(-logit));
        }
    } else if (tid == 0u) {
        s_gate = 1.0f;
    }
    __syncthreads();

    float d_ss = 0.0f;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_val + static_cast<std::size_t>(o) * ple_dim;
        float acc = 0.0f;
        for (std::uint32_t j = 0u; j < ple_dim; j += 4u) {
            acc += bf16_to_f32_ple(wrow[j + 0u]) * s_e[j + 0u];
            acc += bf16_to_f32_ple(wrow[j + 1u]) * s_e[j + 1u];
            acc += bf16_to_f32_ple(wrow[j + 2u]) * s_e[j + 2u];
            acc += bf16_to_f32_ple(wrow[j + 3u]) * s_e[j + 3u];
        }
        d_ss += acc * acc;
    }
    s_red[tid] = d_ss;
    __syncthreads();
    for (std::uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0u) {
        const float rms_d = sqrtf(s_red[0] / static_cast<float>(kFrankenHiddenDim) + 1e-6f);
        s_eff = alpha * s_gate * (s_rms_h / fmaxf(rms_d, 1e-6f));
    }
    __syncthreads();

    const float eff = s_eff;
    for (std::uint32_t o = tid; o < kFrankenHiddenDim; o += 256u) {
        const bf16_t* wrow = w_val + static_cast<std::size_t>(o) * ple_dim;
        float acc = 0.0f;
        for (std::uint32_t j = 0u; j < ple_dim; j += 4u) {
            acc += bf16_to_f32_ple(wrow[j + 0u]) * s_e[j + 0u];
            acc += bf16_to_f32_ple(wrow[j + 1u]) * s_e[j + 1u];
            acc += bf16_to_f32_ple(wrow[j + 2u]) * s_e[j + 2u];
            acc += bf16_to_f32_ple(wrow[j + 3u]) * s_e[j + 3u];
        }
        const float out = bf16_to_f32_ple(h_row[o]) + eff * acc;
        h_row[o] = f32_to_bf16_ple(out);
    }
}

}

Status CausalUtf8SuffixBridge::load_tokenizers(
    const std::string& muse_tokenizer_json,
    const std::string& qwen4_tokenizer_json) {
    std::ifstream fm(muse_tokenizer_json);
    std::ifstream fq(qwen4_tokenizer_json);
    if (!fm || !fq) {
        return Status::invalid_argument("franken_ple: cannot open tokenizer.json", __FILE__, __LINE__);
    }
    nlohmann::json jm, jq;
    try {
        fm >> jm;
        fq >> jq;
    } catch (const std::exception&) {
        return Status::invalid_argument("franken_ple: tokenizer json parse failed", __FILE__, __LINE__);
    }

    const auto inv = build_gpt2_unicode_to_byte();

    const auto& mv = jm.at("model").at("vocab");
    std::uint32_t max_mid = 0u;
    for (auto it = mv.begin(); it != mv.end(); ++it) {
        max_mid = std::max(max_mid, it.value().get<std::uint32_t>());
    }
    if (jm.contains("added_tokens") && jm["added_tokens"].is_array()) {
        for (const auto& at : jm["added_tokens"]) {
            if (at.contains("id")) max_mid = std::max(max_mid, at["id"].get<std::uint32_t>());
        }
    }
    const std::size_t m_vocab = static_cast<std::size_t>(max_mid) + 1u;
    std::vector<std::string> m_bytes(m_vocab);
    muse_is_special_.assign(m_vocab, 0u);
    for (auto it = mv.begin(); it != mv.end(); ++it) {
        const std::uint32_t id = it.value().get<std::uint32_t>();
        m_bytes[id] = decode_bytelevel_token(it.key(), inv);
    }
    if (jm.contains("added_tokens") && jm["added_tokens"].is_array()) {
        for (const auto& at : jm["added_tokens"]) {
            if (!at.contains("id")) continue;
            const std::uint32_t id = at["id"].get<std::uint32_t>();
            if (id < m_vocab) {
                muse_is_special_[id] = at.value("special", true) ? 1u : 0u;
                if (!muse_is_special_[id] && at.contains("content") && at["content"].is_string()) {
                    m_bytes[id] = at["content"].get<std::string>();
                }
            }
        }
    }

    muse_blob_.clear();
    muse_offsets_.assign(m_vocab + 1u, 0u);
    for (std::size_t id = 0u; id < m_vocab; ++id) {
        muse_offsets_[id] = static_cast<std::uint32_t>(muse_blob_.size());
        const auto& s = m_bytes[id];
        muse_blob_.insert(muse_blob_.end(), s.begin(), s.end());
    }
    muse_offsets_[m_vocab] = static_cast<std::uint32_t>(muse_blob_.size());

    for (auto& mp : qwen4_by_len_) mp.clear();
    qwen4_max_len_ = 0u;
    const auto& qv = jq.at("model").at("vocab");
    for (auto it = qv.begin(); it != qv.end(); ++it) {
        const std::int32_t id = it.value().get<std::int32_t>();
        const std::string raw = decode_bytelevel_token(it.key(), inv);
        if (!raw.empty() && raw.size() <= 32u) {
            auto& bucket = qwen4_by_len_[raw.size()];
            if (bucket.find(raw) == bucket.end()) {
                bucket.emplace(raw, id);
            }
            if (raw.size() > qwen4_max_len_) qwen4_max_len_ = static_cast<std::uint32_t>(raw.size());
        }
    }
    ring_len_ = 0u;
    loaded_ = true;
    return Status::make_ok();
}

void CausalUtf8SuffixBridge::reset() noexcept {
    ring_len_ = 0u;
}

void CausalUtf8SuffixBridge::push_muse_token(std::int32_t tok_id) noexcept {
    if (!loaded_ || tok_id < 0) return;
    const std::size_t uid = static_cast<std::size_t>(tok_id);
    if (uid + 1u >= muse_offsets_.size()) return;
    if (muse_is_special_[uid] != 0u) {
        ring_len_ = 0u;
        return;
    }
    const std::uint32_t b0 = muse_offsets_[uid];
    const std::uint32_t b1 = muse_offsets_[uid + 1u];
    const std::uint32_t len = b1 - b0;
    if (len == 0u) return;
    if (len >= ring_.size()) {
        std::memcpy(ring_.data(), muse_blob_.data() + b1 - ring_.size(), ring_.size());
        ring_len_ = static_cast<std::uint32_t>(ring_.size());
        return;
    }
    if (ring_len_ + len > ring_.size()) {
        const std::uint32_t keep = static_cast<std::uint32_t>(ring_.size()) - len;
        std::memmove(ring_.data(), ring_.data() + (ring_len_ - keep), keep);
        ring_len_ = keep;
    }
    std::memcpy(ring_.data() + ring_len_, muse_blob_.data() + b0, len);
    ring_len_ += len;
}

void CausalUtf8SuffixBridge::resolve_qwen4_tail3(std::int32_t out_ids[3]) const noexcept {
    out_ids[0] = qwen4_eos_id_;
    out_ids[1] = qwen4_eos_id_;
    out_ids[2] = qwen4_eos_id_;
    if (!loaded_ || ring_len_ == 0u) return;

    const std::uint32_t win = std::min<std::uint32_t>(ring_len_, 64u);
    std::uint32_t start = ring_len_ - win;
    while (start < ring_len_ && (ring_[start] & 0xC0u) == 0x80u) {
        ++start;
    }
    const std::uint32_t end = ring_len_;
    if (start >= end) return;

    std::int32_t toks[64];
    std::uint32_t ntok = 0u;
    std::string key;
    key.reserve(32u);
    std::uint32_t pos = start;
    while (pos < end && ntok < 64u) {
        const std::uint32_t max_l = std::min<std::uint32_t>(qwen4_max_len_, end - pos);
        std::int32_t matched_id = -1;
        std::uint32_t matched_len = 0u;
        for (std::uint32_t l = max_l; l >= 1u; --l) {
            key.assign(reinterpret_cast<const char*>(ring_.data() + pos), l);
            const auto& mp = qwen4_by_len_[l];
            auto it = mp.find(key);
            if (it != mp.end()) {
                matched_id = it->second;
                matched_len = l;
                break;
            }
        }
        if (matched_len == 0u) {
            pos += 1u;
            continue;
        }
        toks[ntok++] = matched_id;
        pos += matched_len;
    }

    if (ntok >= 1u) out_ids[2] = toks[ntok - 1u];
    if (ntok >= 2u) out_ids[1] = toks[ntok - 2u];
    if (ntok >= 3u) out_ids[0] = toks[ntok - 3u];
}

FrankenPleRuntime::~FrankenPleRuntime() {
    (void)shutdown();
}

std::uint64_t FrankenPleRuntime::splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

std::uint64_t FrankenPleRuntime::hash_muse_ngram(const std::int32_t* toks, std::uint32_t n) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL ^ (static_cast<std::uint64_t>(n) * 0x9E3779B97F4A7C15ULL);
    for (std::uint32_t i = 0u; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i]));
        h = splitmix64(h);
    }
    return h == 0u ? 1u : h;
}

bool FrankenPleRuntime::delta_loaded_locked() const noexcept {
    if (host_delta_w_out_.empty() || delta_num_slots_ == 0u) return false;
    return delta_is_v2_ ? (delta_table_bytes_ != nullptr) : !host_delta_slots_.empty();
}

bool FrankenPleRuntime::sem_l2_loaded_locked() const noexcept {
    return sem_num_entries_ > 0u && sem_query_dim_ > 0u && sem_rank_ > 0u &&
           !host_sem_w_q_.empty() && !host_sem_w_out_.empty();
}

bool FrankenPleRuntime::shallow_loaded_locked() const noexcept {
    return shallow_table_bytes_ != nullptr && shallow_num_slots_ > 0u &&
           shallow_ple_dim_ > 0u && !host_shallow_w_val_.empty();
}

void FrankenPleRuntime::close_delta_mmap_locked() noexcept {
    if (delta_mmap_ptr_ != nullptr && delta_mmap_size_ > 0u) {
        (void)::munmap(delta_mmap_ptr_, delta_mmap_size_);
    }
    delta_mmap_ptr_ = nullptr;
    delta_mmap_size_ = 0u;
    delta_table_bytes_ = nullptr;
}

void FrankenPleRuntime::close_sem_mmap_locked() noexcept {
    if (sem_mmap_ptr_ != nullptr && sem_mmap_size_ > 0u) {
        (void)::munmap(sem_mmap_ptr_, sem_mmap_size_);
    }
    sem_mmap_ptr_ = nullptr;
    sem_mmap_size_ = 0u;
}

void FrankenPleRuntime::close_shallow_mmap_locked() noexcept {
    if (shallow_mmap_ptr_ != nullptr && shallow_mmap_size_ > 0u) {
        (void)::munmap(shallow_mmap_ptr_, shallow_mmap_size_);
    }
    shallow_mmap_ptr_ = nullptr;
    shallow_mmap_size_ = 0u;
    shallow_table_bytes_ = nullptr;
}

void FrankenPleRuntime::update_active_locked() {
    const bool l2_ok = (cfg_.mode != FrankenPleMode::Off && cfg_.alpha != 0.0f &&
                        donor_table_ != nullptr && bridge_.loaded() && d_w_val_ != nullptr);
    const bool l1_ok = (cfg_.delta_ple_enabled && cfg_.delta_ple_alpha != 0.0f &&
                        delta_loaded_locked());
    const bool sem_ok = (cfg_.semantic_l2_enabled && cfg_.semantic_l2_alpha != 0.0f &&
                         sem_l2_loaded_locked());
    const float sh_alpha = (cfg_.shallow_ple_alpha > 0.0f) ? cfg_.shallow_ple_alpha : shallow_default_alpha_;
    const bool sh_ok = (cfg_.shallow_ple_enabled && sh_alpha != 0.0f && shallow_loaded_locked());
    active_flag_.store(l2_ok || l1_ok || sem_ok, std::memory_order_release);
    shallow_active_flag_.store(sh_ok, std::memory_order_release);
}

void FrankenPleRuntime::free_shallow_device_locked(DeltaDeviceState& ds, hipError_t& first) noexcept {
    auto fp = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t e = hipFree(p);
            if (first == hipSuccess && e != hipSuccess) first = e;
            p = nullptr;
        }
    };
    fp(ds.d_shallow_w_val);
    fp(ds.d_shallow_w_key);
    fp(ds.d_shallow_w_q);
    fp(ds.d_shallow_e_conv);
    fp(ds.d_mip1_pool);
    ds.d_shallow_w_val_elems = 0u;
    ds.d_shallow_w_key_elems = 0u;
    ds.d_shallow_w_q_elems = 0u;
    ds.d_shallow_e_conv_elems = 0u;
    ds.d_mip1_pool_bytes = 0u;
    ds.mip1_tags.clear();
}

Status FrankenPleRuntime::ensure_shallow_device_locked(int device_id, std::uint32_t min_rows) {
    if (!shallow_loaded_locked()) return Status::make_ok();
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("franken_ple: invalid device_id", __FILE__, __LINE__);
    }
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    const std::size_t need_e = static_cast<std::size_t>(std::max<std::uint32_t>(min_rows, kMaxVerifyRows)) * shallow_ple_dim_;
    const bool w_ok =
        ds.d_shallow_w_val != nullptr && ds.d_shallow_w_val_elems == host_shallow_w_val_.size() &&
        (host_shallow_w_key_.empty() || (ds.d_shallow_w_key != nullptr && ds.d_shallow_w_key_elems == host_shallow_w_key_.size())) &&
        (host_shallow_w_q_.empty() || (ds.d_shallow_w_q != nullptr && ds.d_shallow_w_q_elems == host_shallow_w_q_.size())) &&
        ds.d_mip1_pool != nullptr;
    const bool e_ok = (ds.d_shallow_e_conv != nullptr && ds.d_shallow_e_conv_elems >= need_e);
    if (w_ok && e_ok) return Status::make_ok();

    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    if (!w_ok) {
        hipError_t fe = hipSuccess;
        free_shallow_device_locked(ds, fe);
    } else if (!e_ok && ds.d_shallow_e_conv != nullptr) {
        (void)hipFree(ds.d_shallow_e_conv);
        ds.d_shallow_e_conv = nullptr;
        ds.d_shallow_e_conv_elems = 0u;
    }

    const std::size_t pool_bytes = static_cast<std::size_t>(kMip1PoolSlots) * shallow_slot_stride_;
    bool ok = true;
    if (ds.d_shallow_w_val == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_w_val, host_shallow_w_val_.size() * sizeof(bf16_t)) == hipSuccess) &&
             (hipMemcpy(ds.d_shallow_w_val, host_shallow_w_val_.data(),
                        host_shallow_w_val_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        if (ok) ds.d_shallow_w_val_elems = host_shallow_w_val_.size();
    }
    if (ok && !host_shallow_w_key_.empty() && ds.d_shallow_w_key == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_w_key, host_shallow_w_key_.size() * sizeof(bf16_t)) == hipSuccess) &&
             (hipMemcpy(ds.d_shallow_w_key, host_shallow_w_key_.data(),
                        host_shallow_w_key_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        if (ok) ds.d_shallow_w_key_elems = host_shallow_w_key_.size();
    }
    if (ok && !host_shallow_w_q_.empty() && ds.d_shallow_w_q == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_w_q, host_shallow_w_q_.size() * sizeof(bf16_t)) == hipSuccess) &&
             (hipMemcpy(ds.d_shallow_w_q, host_shallow_w_q_.data(),
                        host_shallow_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        if (ok) ds.d_shallow_w_q_elems = host_shallow_w_q_.size();
    }
    if (ok && ds.d_mip1_pool == nullptr) {
        ok = ok && (hipMalloc(&ds.d_mip1_pool, pool_bytes) == hipSuccess) &&
             (hipMemset(ds.d_mip1_pool, 0, pool_bytes) == hipSuccess);
        if (ok) {
            ds.d_mip1_pool_bytes = pool_bytes;
            ds.mip1_tags.assign(kMip1PoolSlots, UINT64_MAX);
        }
    }
    if (ok && ds.d_shallow_e_conv == nullptr) {
        ok = ok && (hipMalloc(&ds.d_shallow_e_conv, need_e * sizeof(bf16_t)) == hipSuccess);
        if (ok) ds.d_shallow_e_conv_elems = need_e;
    }
    if (!ok) {
        hipError_t fe = hipSuccess;
        free_shallow_device_locked(ds, fe);
        return Status::hip_error("franken_ple: shallow_ple upload failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

void FrankenPleRuntime::compute_shallow_e_conv_locked(
    DeltaDeviceState& ds,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos) {
    const std::uint32_t pdim = shallow_ple_dim_;
    const std::uint32_t nheads = shallow_num_heads_;
    const std::uint32_t hdim = shallow_head_dim_;
    const std::uint32_t cw = std::max<std::uint32_t>(1u, std::min<std::uint32_t>(shallow_conv_width_, kShallowPleMaxConvWidth));
    if (first_pos == 0u) {
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.assign(static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim, 0.0f);
        ds.shallow_seq_len = 0u;
    } else if (first_pos < ds.shallow_seq_len) {
        const std::uint32_t back = ds.shallow_seq_len - first_pos;
        if (back >= ds.shallow_tok_hist.size()) {
            ds.shallow_tok_hist.clear();
        } else {
            ds.shallow_tok_hist.resize(ds.shallow_tok_hist.size() - back);
        }
        ds.shallow_conv_ring.assign(static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim, 0.0f);
        ds.shallow_seq_len = first_pos;
    }
    if (ds.shallow_conv_ring.size() != static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim) {
        ds.shallow_conv_ring.assign(static_cast<std::size_t>(kShallowPleMaxConvWidth) * pdim, 0.0f);
    }
    if (ds.mip1_tags.size() != kMip1PoolSlots) {
        ds.mip1_tags.assign(kMip1PoolSlots, UINT64_MAX);
    }
    ds.h_shallow_e_conv.resize(static_cast<std::size_t>(rows) * pdim);
    std::vector<float> cur_raw(pdim, 0.0f);

    for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::int32_t tok_id = h_toks[r];
        ds.shallow_tok_hist.push_back(tok_id);
        if (ds.shallow_tok_hist.size() > 64u) {
            ds.shallow_tok_hist.erase(ds.shallow_tok_hist.begin(), ds.shallow_tok_hist.end() - 64u);
        }
        const std::size_t hlen = ds.shallow_tok_hist.size();
        const std::uint32_t pos = first_pos + r;
        for (std::uint32_t hd = 0u; hd < nheads; ++hd) {
            std::uint32_t gram = 1u;
            if (hd >= 2u && hd <= 4u) gram = 2u;
            else if (hd >= 5u) gram = 3u;
            const std::uint32_t eff_g = static_cast<std::uint32_t>(std::min<std::size_t>(gram, hlen));
            const std::uint64_t nh = hash_muse_ngram(&ds.shallow_tok_hist[hlen - eff_g], eff_g);
            const std::uint64_t salt = (static_cast<std::uint64_t>(hd) + 1u) * 0x9E3779B97F4A7C15ULL;
            std::uint64_t slot = splitmix64(nh ^ salt) % shallow_num_slots_;
            if (cfg_.shallow_ple_shuffled) {
                slot = splitmix64(slot ^ cfg_.shallow_ple_shuffle_seed ^ (salt * 3u)) % shallow_num_slots_;
            }
            const std::size_t pool_idx = static_cast<std::size_t>(slot % kMip1PoolSlots);
            if (ds.mip1_tags[pool_idx] == slot) {
                stats_.mip1_hits += 1u;
            } else {
                stats_.mip0_page_faults += 1u;
                ds.mip1_tags[pool_idx] = slot;
                if ((stats_.mip0_page_faults & 63u) == 1u) {
                    record_host_feedback_locked(slot, 5u, pos);
                }
            }
            const std::uint8_t* sptr =
                shallow_table_bytes_ + static_cast<std::size_t>(slot) * shallow_slot_stride_;
            float sc = 0.0f;
            std::memcpy(&sc, sptr, sizeof(float));
            const std::uint8_t* q4 = sptr + 4u;
            float* dst_h = cur_raw.data() + static_cast<std::size_t>(hd) * hdim;
            const std::uint32_t pairs = hdim >> 1u;
            for (std::uint32_t pi = 0u; pi < pairs; ++pi) {
                const std::uint8_t b = q4[pi];
                dst_h[pi * 2u + 0u] = shallow_lloyd_lut_[b & 0x0Fu] * sc;
                dst_h[pi * 2u + 1u] = shallow_lloyd_lut_[(b >> 4u) & 0x0Fu] * sc;
            }
        }
        for (std::uint32_t k = cw - 1u; k > 0u; --k) {
            std::memcpy(
                ds.shallow_conv_ring.data() + static_cast<std::size_t>(k) * pdim,
                ds.shallow_conv_ring.data() + static_cast<std::size_t>(k - 1u) * pdim,
                pdim * sizeof(float));
        }
        std::memcpy(ds.shallow_conv_ring.data(), cur_raw.data(), pdim * sizeof(float));
        bf16_t* out_row = ds.h_shallow_e_conv.data() + static_cast<std::size_t>(r) * pdim;
        for (std::uint32_t j = 0u; j < pdim; ++j) {
            float acc = 0.0f;
            for (std::uint32_t k = 0u; k < cw; ++k) {
                acc += host_shallow_conv_w_[static_cast<std::size_t>(k) * pdim + j] *
                       ds.shallow_conv_ring[static_cast<std::size_t>(k) * pdim + j];
            }
            out_row[j] = f32_to_bf16_ple(acc);
        }
    }
    ds.shallow_seq_len = first_pos + rows;
}

void FrankenPleRuntime::free_sem_l2_device_locked(DeltaDeviceState& ds, hipError_t& first) noexcept {
    auto fp = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t e = hipFree(p);
            if (first == hipSuccess && e != hipSuccess) first = e;
            p = nullptr;
        }
    };
    fp(ds.d_sem_w_q);
    fp(ds.d_sem_w_out);
    fp(ds.d_sem_centroids_i8);
    fp(ds.d_sem_centroids_sc);
    fp(ds.d_sem_cluster_offsets);
    fp(ds.d_sem_keys_i8);
    fp(ds.d_sem_keys_sc);
    fp(ds.d_sem_num_steps);
    fp(ds.d_sem_step_toks);
    fp(ds.d_sem_vals_i8);
    fp(ds.d_sem_vals_sc);
    fp(ds.d_sem_state);
    fp(ds.d_feedback_ring);
    fp(ds.d_feedback_head);
    ds.d_sem_w_q_elems = 0u;
    ds.d_sem_w_out_elems = 0u;
    ds.d_sem_entries_cap = 0u;
    ds.d_sem_clusters_cap = 0u;
    ds.d_sem_rank_cap = 0u;
    ds.d_sem_qdim_cap = 0u;
    ds.d_sem_steps_cap = 0u;
}

Status FrankenPleRuntime::ensure_sem_l2_device_locked(int device_id) {
    if (!sem_l2_loaded_locked()) return Status::make_ok();
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("franken_ple: invalid device_id", __FILE__, __LINE__);
    }
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    const bool ok_shape =
        ds.d_sem_w_q != nullptr && ds.d_sem_w_out != nullptr && ds.d_sem_state != nullptr &&
        ds.d_sem_w_q_elems == host_sem_w_q_.size() &&
        ds.d_sem_w_out_elems == host_sem_w_out_.size() &&
        ds.d_sem_entries_cap == sem_num_entries_ &&
        ds.d_sem_clusters_cap == sem_num_clusters_ &&
        ds.d_sem_rank_cap == sem_rank_ &&
        ds.d_sem_qdim_cap == sem_query_dim_ &&
        ds.d_sem_steps_cap == sem_max_steps_;
    if (ok_shape) return Status::make_ok();

    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    hipError_t first_free = hipSuccess;
    free_sem_l2_device_locked(ds, first_free);

    const std::int32_t init_state[4] = {-1, 0, -1, 0};
    const std::uint32_t init_head = 0u;
    bool ok =
        hipMalloc(&ds.d_sem_w_q, host_sem_w_q_.size() * sizeof(bf16_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_w_out, host_sem_w_out_.size() * sizeof(bf16_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_centroids_i8, host_sem_centroids_i8_.size() * sizeof(std::int8_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_centroids_sc, host_sem_centroids_sc_.size() * sizeof(float)) == hipSuccess &&
        hipMalloc(&ds.d_sem_cluster_offsets, host_sem_cluster_offsets_.size() * sizeof(std::uint32_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_keys_i8, host_sem_keys_i8_.size() * sizeof(std::int8_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_keys_sc, host_sem_keys_sc_.size() * sizeof(float)) == hipSuccess &&
        hipMalloc(&ds.d_sem_num_steps, host_sem_num_steps_.size() * sizeof(std::uint32_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_step_toks, host_sem_step_toks_.size() * sizeof(std::int32_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_vals_i8, host_sem_vals_i8_.size() * sizeof(std::int8_t)) == hipSuccess &&
        hipMalloc(&ds.d_sem_vals_sc, host_sem_vals_sc_.size() * sizeof(float)) == hipSuccess &&
        hipMalloc(&ds.d_sem_state, 4u * sizeof(std::int32_t)) == hipSuccess &&
        hipMalloc(&ds.d_feedback_ring, kFeedbackRingCap * sizeof(FeedbackEntry)) == hipSuccess &&
        hipMalloc(&ds.d_feedback_head, sizeof(std::uint32_t)) == hipSuccess &&
        hipMemcpy(ds.d_sem_w_q, host_sem_w_q_.data(), host_sem_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_w_out, host_sem_w_out_.data(), host_sem_w_out_.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_centroids_i8, host_sem_centroids_i8_.data(), host_sem_centroids_i8_.size() * sizeof(std::int8_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_centroids_sc, host_sem_centroids_sc_.data(), host_sem_centroids_sc_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_cluster_offsets, host_sem_cluster_offsets_.data(), host_sem_cluster_offsets_.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_keys_i8, host_sem_keys_i8_.data(), host_sem_keys_i8_.size() * sizeof(std::int8_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_keys_sc, host_sem_keys_sc_.data(), host_sem_keys_sc_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_num_steps, host_sem_num_steps_.data(), host_sem_num_steps_.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_step_toks, host_sem_step_toks_.data(), host_sem_step_toks_.size() * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_vals_i8, host_sem_vals_i8_.data(), host_sem_vals_i8_.size() * sizeof(std::int8_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_vals_sc, host_sem_vals_sc_.data(), host_sem_vals_sc_.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ds.d_sem_state, init_state, sizeof(init_state), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemset(ds.d_feedback_ring, 0, kFeedbackRingCap * sizeof(FeedbackEntry)) == hipSuccess &&
        hipMemcpy(ds.d_feedback_head, &init_head, sizeof(init_head), hipMemcpyHostToDevice) == hipSuccess;
    if (!ok) {
        hipError_t tmp_e = hipSuccess;
        free_sem_l2_device_locked(ds, tmp_e);
        return Status::hip_error("franken_ple: semantic_l2 upload failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    ds.d_sem_w_q_elems = host_sem_w_q_.size();
    ds.d_sem_w_out_elems = host_sem_w_out_.size();
    ds.d_sem_entries_cap = sem_num_entries_;
    ds.d_sem_clusters_cap = sem_num_clusters_;
    ds.d_sem_rank_cap = sem_rank_;
    ds.d_sem_qdim_cap = sem_query_dim_;
    ds.d_sem_steps_cap = sem_max_steps_;
    ds.sem_reset_pending = true;
    return Status::make_ok();
}

void FrankenPleRuntime::record_host_feedback_locked(
    std::uint64_t key_or_entry,
    std::uint32_t kind,
    std::uint32_t pos) {
    stats_.feedback_events += 1u;
    if (host_feedback_.size() >= kFeedbackRingCap) {
        host_feedback_.erase(host_feedback_.begin());
    }
    host_feedback_.push_back(FeedbackEntry{key_or_entry, kind, pos});
}

bool FrankenPleRuntime::detect_unknown_identifier_locked(
    const std::int32_t* toks,
    std::size_t count) const noexcept {
    if (!vocab_loaded_ || toks == nullptr || count == 0u) return false;
    const std::size_t start = (count > 32u) ? (count - 32u) : 0u;
    std::string txt;
    txt.reserve(256u);
    for (std::size_t i = start; i < count; ++i) {
        const std::int32_t tid = toks[i];
        if (tid < 0 || static_cast<std::size_t>(tid) + 1u >= vocab_offsets_.size()) continue;
        if (vocab_is_special_[static_cast<std::size_t>(tid)] != 0u) {
            txt.push_back(' ');
            continue;
        }
        const std::uint32_t b = vocab_offsets_[static_cast<std::size_t>(tid)];
        const std::uint32_t e = vocab_offsets_[static_cast<std::size_t>(tid) + 1u];
        txt.append(reinterpret_cast<const char*>(vocab_blob_.data() + b), e - b);
    }
    auto is_ascii_alpha = [](unsigned char c) noexcept {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    };
    auto is_ascii_upper = [](unsigned char c) noexcept {
        return c >= 'A' && c <= 'Z';
    };
    auto is_ascii_lower = [](unsigned char c) noexcept {
        return c >= 'a' && c <= 'z';
    };
    auto is_ascii_digit = [](unsigned char c) noexcept {
        return c >= '0' && c <= '9';
    };
    auto is_katakana_at = [&](std::size_t idx) noexcept -> bool {
        if (idx + 2u >= txt.size()) return false;
        const auto b0 = static_cast<unsigned char>(txt[idx]);
        const auto b1 = static_cast<unsigned char>(txt[idx + 1u]);
        const auto b2 = static_cast<unsigned char>(txt[idx + 2u]);
        if (b0 != 0xE3u) return false;
        const std::uint32_t cp = ((b0 & 0x0Fu) << 12u) | ((b1 & 0x3Fu) << 6u) | (b2 & 0x3Fu);
        return (cp >= 0x30A1u && cp <= 0x30FAu) || cp == 0x30FCu;
    };

    const std::size_t n = txt.size();
    std::size_t i = 0u;
    while (i < n) {
        const auto c = static_cast<unsigned char>(txt[i]);
        if (is_ascii_alpha(c)) {
            std::size_t j = i;
            std::uint32_t lead_alpha = 0u;
            bool has_upper = false;
            bool has_lower = false;
            while (j < n && is_ascii_alpha(static_cast<unsigned char>(txt[j]))) {
                has_upper = has_upper || is_ascii_upper(static_cast<unsigned char>(txt[j]));
                has_lower = has_lower || is_ascii_lower(static_cast<unsigned char>(txt[j]));
                ++lead_alpha;
                ++j;
            }
            if (j < n && (txt[j] == '-' || txt[j] == '_')) {
                std::size_t k = j + 1u;
                bool has_dig = false;
                while (k < n) {
                    const auto ck = static_cast<unsigned char>(txt[k]);
                    if (is_ascii_digit(ck)) {
                        has_dig = true;
                        ++k;
                    } else if (is_ascii_alpha(ck)) {
                        ++k;
                    } else {
                        break;
                    }
                }
                if (has_dig && ((has_upper && has_lower && lead_alpha >= 3u) || (!has_upper && lead_alpha >= 4u))) {
                    return true;
                }
                i = k;
                continue;
            }
            if (j < n && is_ascii_digit(static_cast<unsigned char>(txt[j]))) {
                std::size_t k = j;
                while (k < n && is_ascii_digit(static_cast<unsigned char>(txt[k]))) ++k;
                if (is_ascii_upper(static_cast<unsigned char>(txt[i])) && has_lower && lead_alpha >= 3u) {
                    return true;
                }
                i = k;
                continue;
            }
            i = j;
            continue;
        }
        if (is_katakana_at(i)) {
            std::size_t j = i;
            std::uint32_t kcnt = 0u;
            while (j < n && is_katakana_at(j)) {
                ++kcnt;
                j += 3u;
            }
            if (kcnt >= 2u && j < n) {
                std::size_t k = j;
                if (txt[k] == '-' || txt[k] == '_') ++k;
                if (k < n && is_ascii_digit(static_cast<unsigned char>(txt[k]))) {
                    return true;
                }
            }
            i = j;
            continue;
        }
        ++i;
    }
    return false;
}

Status FrankenPleRuntime::ensure_delta_device_locked(int device_id) {
    if (host_delta_w_out_.empty()) return Status::make_ok();
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("franken_ple: invalid device_id", __FILE__, __LINE__);
    }
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    const std::size_t need_w_elems = host_delta_w_out_.size();
    const std::size_t need_g_elems = host_delta_w_gate_.size();
    const bool w_ok = (ds.d_delta_w_out != nullptr && ds.d_delta_w_out_elems == need_w_elems);
    const bool g_ok = (need_g_elems == 0u) ||
                      (ds.d_delta_w_gate != nullptr && ds.d_delta_w_gate_elems == need_g_elems);
    const bool buf_ok = (ds.d_delta_vec != nullptr && ds.d_delta_key != nullptr);
    if (w_ok && g_ok && buf_ok) {
        return Status::make_ok();
    }
    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    if (!w_ok && ds.d_delta_w_out != nullptr) {
        (void)hipFree(ds.d_delta_w_out);
        ds.d_delta_w_out = nullptr;
        ds.d_delta_w_out_elems = 0u;
    }
    if (!g_ok && ds.d_delta_w_gate != nullptr) {
        (void)hipFree(ds.d_delta_w_gate);
        ds.d_delta_w_gate = nullptr;
        ds.d_delta_w_gate_elems = 0u;
    }
    bool ok = true;
    if (ds.d_delta_w_out == nullptr) {
        ok = ok && (hipMalloc(&ds.d_delta_w_out, need_w_elems * sizeof(bf16_t)) == hipSuccess);
        if (ok) ds.d_delta_w_out_elems = need_w_elems;
    }
    if (ok && need_g_elems > 0u && ds.d_delta_w_gate == nullptr) {
        ok = ok && (hipMalloc(&ds.d_delta_w_gate, need_g_elems * sizeof(bf16_t)) == hipSuccess);
        if (ok) ds.d_delta_w_gate_elems = need_g_elems;
    }
    if (ok && ds.d_delta_vec == nullptr) {
        const std::size_t vec_bytes =
            static_cast<std::size_t>(kMaxVerifyRows) * kDeltaPleMaxAttrCands * kDeltaPleMaxRank * sizeof(float);
        ok = ok && (hipMalloc(&ds.d_delta_vec, vec_bytes) == hipSuccess);
    }
    if (ok && ds.d_delta_key == nullptr) {
        const std::size_t key_bytes =
            static_cast<std::size_t>(kMaxVerifyRows) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim * sizeof(float);
        ok = ok && (hipMalloc(&ds.d_delta_key, key_bytes) == hipSuccess);
    }
    if (ok && ds.d_mip2_presence == nullptr) {
        ok = ok && (hipMalloc(&ds.d_mip2_presence, kMip2PresenceWords * sizeof(std::uint32_t)) == hipSuccess);
    }
    if (ok) {
        ok = ok && (hipMemcpy(ds.d_delta_w_out, host_delta_w_out_.data(),
                              need_w_elems * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
        ok = ok && (hipMemcpy(ds.d_mip2_presence, host_mip2_presence_.data(),
                              kMip2PresenceWords * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess);
    }
    if (ok && need_g_elems > 0u) {
        ok = ok && (hipMemcpy(ds.d_delta_w_gate, host_delta_w_gate_.data(),
                              need_g_elems * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
    }
    if (!ok) {
        if (ds.d_delta_w_out) { (void)hipFree(ds.d_delta_w_out); ds.d_delta_w_out = nullptr; ds.d_delta_w_out_elems = 0u; }
        if (ds.d_delta_w_gate) { (void)hipFree(ds.d_delta_w_gate); ds.d_delta_w_gate = nullptr; ds.d_delta_w_gate_elems = 0u; }
        if (ds.d_delta_vec) { (void)hipFree(ds.d_delta_vec); ds.d_delta_vec = nullptr; }
        if (ds.d_delta_key) { (void)hipFree(ds.d_delta_key); ds.d_delta_key = nullptr; }
        return Status::hip_error("franken_ple: delta_ple upload failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status FrankenPleRuntime::load_qwen4_donor(
    const std::string& qwen4_model_dir,
    const std::string& muse_model_dir) {
    auto cfg_res = ::shelf::qwen4::moe::read_qwen4_moe_text_config(qwen4_model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    auto geom_res = ::shelf::qwen4::make_qwen4_ple_geometry(cfg_res.value(), 0u);
    if (!geom_res.ok()) return geom_res.status();
    auto tbl_res = ::shelf::qwen4::PleTable::load_shared(qwen4_model_dir, geom_res.value());
    if (!tbl_res.ok()) return tbl_res.status();

    CausalUtf8SuffixBridge br;
    Status bs = br.load_tokenizers(
        muse_model_dir + "/tokenizer.json",
        qwen4_model_dir + "/tokenizer.json");
    if (!bs.ok()) return bs;

    std::lock_guard<std::mutex> lk(mu_);
    donor_table_ = tbl_res.value();
    bridge_ = std::move(br);
    update_active_locked();
    return Status::make_ok();
}

Status FrankenPleRuntime::load_bridge_file(const std::string& sfple_path, int device_id) {
    std::ifstream ifs(sfple_path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("franken_ple: cannot open .sfple file", __FILE__, __LINE__);
    }
    SfpleHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "SFPLE001", 8u) != 0 || hdr.version != 1u ||
        hdr.ple_dim != kFrankenPleDim || hdr.hidden_size != kFrankenHiddenDim ||
        hdr.gate_rank != kFrankenGateRank) {
        return Status::invalid_argument("franken_ple: invalid .sfple header", __FILE__, __LINE__);
    }
    std::vector<bf16_t> wv(static_cast<std::size_t>(kFrankenHiddenDim) * kFrankenPleDim);
    std::vector<float> bv(kFrankenHiddenDim);
    std::vector<bf16_t> gu(static_cast<std::size_t>(kFrankenGateRank) * kFrankenHiddenDim);
    std::vector<bf16_t> gv(static_cast<std::size_t>(kFrankenGateRank) * kFrankenPleDim);
    ifs.read(reinterpret_cast<char*>(wv.data()), static_cast<std::streamsize>(wv.size() * sizeof(bf16_t)));
    ifs.read(reinterpret_cast<char*>(bv.data()), static_cast<std::streamsize>(bv.size() * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(gu.data()), static_cast<std::streamsize>(gu.size() * sizeof(bf16_t)));
    ifs.read(reinterpret_cast<char*>(gv.data()), static_cast<std::streamsize>(gv.size() * sizeof(bf16_t)));
    if (!ifs) {
        return Status::invalid_argument("franken_ple: truncated .sfple body", __FILE__, __LINE__);
    }
    bool non_zero_gate = false;
    for (const auto& x : gu) {
        if (x.data != 0u) { non_zero_gate = true; break; }
    }

    std::lock_guard<std::mutex> lk(mu_);
    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    if (d_w_val_) { (void)hipFree(d_w_val_); d_w_val_ = nullptr; }
    if (d_b_val_) { (void)hipFree(d_b_val_); d_b_val_ = nullptr; }
    if (d_gate_u_) { (void)hipFree(d_gate_u_); d_gate_u_ = nullptr; }
    if (d_gate_v_) { (void)hipFree(d_gate_v_); d_gate_v_ = nullptr; }
    if (d_ple_in_) { (void)hipFree(d_ple_in_); d_ple_in_ = nullptr; }

    const bool ok =
        hipMalloc(&d_w_val_, wv.size() * sizeof(bf16_t)) == hipSuccess &&
        hipMalloc(&d_b_val_, bv.size() * sizeof(float)) == hipSuccess &&
        hipMalloc(&d_gate_u_, gu.size() * sizeof(bf16_t)) == hipSuccess &&
        hipMalloc(&d_gate_v_, gv.size() * sizeof(bf16_t)) == hipSuccess &&
        hipMalloc(&d_ple_in_, kFrankenPleDim * sizeof(bf16_t)) == hipSuccess &&
        hipMemcpy(d_w_val_, wv.data(), wv.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_b_val_, bv.data(), bv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_gate_u_, gu.data(), gu.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(d_gate_v_, gv.data(), gv.size() * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess;
    if (!ok) {
        return Status::hip_error("franken_ple: bridge upload failed", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    device_id_ = device_id;
    inject_layer_ = hdr.inject_layer;
    gate_bias_ = hdr.gate_bias;
    has_gate_ = non_zero_gate;
    if (cfg_.alpha == 0.0f) cfg_.alpha = hdr.default_alpha;
    update_active_locked();
    return Status::make_ok();
}

Status FrankenPleRuntime::load_delta_ple_file(const std::string& sfdple_path, int device_id) {
    const int fd = ::open(sfdple_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::invalid_argument("franken_ple: cannot open .sfdple file", __FILE__, __LINE__);
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(SfdpleHeader))) {
        ::close(fd);
        return Status::invalid_argument("franken_ple: invalid .sfdple file size", __FILE__, __LINE__);
    }
    const std::size_t file_size = static_cast<std::size_t>(st_buf.st_size);
    char magic[8]{};
    if (::pread(fd, magic, 8u, 0) != 8) {
        ::close(fd);
        return Status::invalid_argument("franken_ple: cannot read .sfdple magic", __FILE__, __LINE__);
    }

    if (std::memcmp(magic, "SFDPLE02", 8u) == 0) {
        if (file_size < sizeof(SfdpleV2Header)) {
            ::close(fd);
            return Status::invalid_argument("franken_ple: truncated SFDPLE02 header", __FILE__, __LINE__);
        }
        void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            return Status::invalid_argument("franken_ple: mmap failed for SFDPLE02", __FILE__, __LINE__);
        }
        (void)::madvise(mapped, file_size, MADV_RANDOM);
        SfdpleV2Header hdr{};
        std::memcpy(&hdr, mapped, sizeof(hdr));
        if (hdr.version != 2u || hdr.hidden_size != kFrankenHiddenDim ||
            hdr.rank == 0u || hdr.rank > kDeltaPleMaxRank ||
            hdr.gate_dim > kDeltaPleMaxGateDim ||
            hdr.way_count == 0u || hdr.way_count > 8u ||
            hdr.num_slots < hdr.way_count || (hdr.num_slots % hdr.way_count) != 0u) {
            (void)::munmap(mapped, file_size);
            return Status::invalid_argument("franken_ple: invalid SFDPLE02 header", __FILE__, __LINE__);
        }
        const std::size_t w_elems = static_cast<std::size_t>(kFrankenHiddenDim) * hdr.rank;
        const std::size_t g_elems = static_cast<std::size_t>(hdr.gate_dim) * kFrankenHiddenDim;
        const std::size_t w_bytes = w_elems * sizeof(bf16_t);
        const std::size_t g_bytes = g_elems * sizeof(bf16_t);
        const std::uint32_t raw_stride = 16u + hdr.rank + hdr.gate_dim;
        const std::uint32_t slot_stride = (raw_stride + 7u) & ~7u;
        const std::size_t min_tbl_off = sizeof(SfdpleV2Header) + w_bytes + g_bytes;
        const std::uint64_t tbl_bytes = hdr.num_slots * static_cast<std::uint64_t>(slot_stride);
        if (hdr.table_offset < min_tbl_off ||
            hdr.table_offset > file_size ||
            tbl_bytes > file_size - hdr.table_offset) {
            (void)::munmap(mapped, file_size);
            return Status::invalid_argument("franken_ple: truncated SFDPLE02 payload", __FILE__, __LINE__);
        }
        const auto* base_bytes = static_cast<const std::uint8_t*>(mapped);
        std::vector<bf16_t> w_out(w_elems);
        std::memcpy(w_out.data(), base_bytes + sizeof(SfdpleV2Header), w_bytes);
        std::vector<bf16_t> w_gate(g_elems);
        if (g_bytes > 0u) {
            std::memcpy(w_gate.data(), base_bytes + sizeof(SfdpleV2Header) + w_bytes, g_bytes);
        }

        std::lock_guard<std::mutex> lk(mu_);
        close_delta_mmap_locked();
        host_delta_slots_.clear();
        host_delta_w_out_ = std::move(w_out);
        host_delta_w_gate_ = std::move(w_gate);
        delta_mmap_ptr_ = mapped;
        delta_mmap_size_ = file_size;
        delta_table_bytes_ = base_bytes + hdr.table_offset;
        delta_num_slots_ = hdr.num_slots;
        delta_rank_ = hdr.rank;
        delta_gate_dim_ = hdr.gate_dim;
        delta_way_count_ = hdr.way_count;
        delta_slot_stride_ = slot_stride;
        delta_gate_tau_ = hdr.gate_tau;
        delta_is_v2_ = true;
        host_mip2_presence_.fill(0u);
        for (std::uint64_t si = 0u; si < hdr.num_slots; ++si) {
            std::uint64_t ks = 0u;
            std::memcpy(&ks, delta_table_bytes_ + static_cast<std::size_t>(si) * slot_stride, sizeof(ks));
            if (ks != 0u) {
                const std::uint32_t bit = static_cast<std::uint32_t>(ks % (kMip2PresenceWords * 32u));
                host_mip2_presence_[bit >> 5u] |= (1u << (bit & 31u));
            }
        }
        cfg_.delta_ple_alpha = hdr.default_alpha;
        for (std::size_t d = 0u; d < kMaxDevices; ++d) {
            auto& ds = delta_devs_[d];
            for (auto& ss : ds.seq_states) {
                ss.completed_ents.clear();
                ss.recent_ents.clear();
                if (!ss.tok_history.empty()) {
                    const std::uint32_t n_h = static_cast<std::uint32_t>(ss.tok_history.size());
                    const std::uint32_t base_p = (ss.seq_len >= n_h) ? (ss.seq_len - n_h) : 0u;
                    scan_recent_ents_locked(
                        ss.tok_history.data(), n_h, base_p, ss.recent_ents,
                        &ss.channel_events, &ss.completed_ents);
                }
            }
            ds.staged_valid = false;
            ds.staged_prepared = false;
            if (ds.d_delta_w_out != nullptr) {
                Status st = ensure_delta_device_locked(static_cast<int>(d));
                if (!st.ok()) return st;
                auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
                if (dg.ok()) {
                    (void)hipMemcpy(ds.d_delta_w_out, host_delta_w_out_.data(),
                                    host_delta_w_out_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                    if (!host_delta_w_gate_.empty() && ds.d_delta_w_gate != nullptr) {
                        (void)hipMemcpy(ds.d_delta_w_gate, host_delta_w_gate_.data(),
                                        host_delta_w_gate_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                    }
                }
            }
        }
        if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
            Status st = ensure_delta_device_locked(device_id);
            if (!st.ok()) return st;
            device_id_ = device_id;
        }
        update_active_locked();
        return Status::make_ok();
    }

    ::close(fd);
    std::ifstream ifs(sfdple_path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("franken_ple: cannot open .sfdple file", __FILE__, __LINE__);
    }
    SfdpleHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "SFDPLE01", 8u) != 0 || hdr.version != 1u ||
        hdr.num_slots == 0u || hdr.num_slots > kDeltaPleMaxSlots ||
        hdr.rank != kDeltaPleRank || hdr.hidden_size != kFrankenHiddenDim) {
        return Status::invalid_argument("franken_ple: invalid .sfdple header", __FILE__, __LINE__);
    }
    std::vector<bf16_t> w_out(static_cast<std::size_t>(kFrankenHiddenDim) * kDeltaPleRank);
    std::vector<DeltaPleSlot> slots(hdr.num_slots);
    ifs.read(reinterpret_cast<char*>(w_out.data()), static_cast<std::streamsize>(w_out.size() * sizeof(bf16_t)));
    ifs.read(reinterpret_cast<char*>(slots.data()), static_cast<std::streamsize>(slots.size() * sizeof(DeltaPleSlot)));
    if (!ifs) {
        return Status::invalid_argument("franken_ple: truncated .sfdple body", __FILE__, __LINE__);
    }

    std::lock_guard<std::mutex> lk(mu_);
    close_delta_mmap_locked();
    host_delta_w_out_ = std::move(w_out);
    host_delta_w_gate_.clear();
    host_delta_slots_ = std::move(slots);
    delta_num_slots_ = hdr.num_slots;
    delta_rank_ = kDeltaPleRank;
    delta_gate_dim_ = 0u;
    delta_way_count_ = 1u;
    delta_slot_stride_ = sizeof(DeltaPleSlot);
    delta_gate_tau_ = 0.45f;
    delta_is_v2_ = false;
    cfg_.delta_ple_alpha = hdr.default_alpha;
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = delta_devs_[d];
        for (auto& ss : ds.seq_states) {
            ss.completed_ents.clear();
            ss.recent_ents.clear();
            if (!ss.tok_history.empty()) {
                const std::uint32_t n_h = static_cast<std::uint32_t>(ss.tok_history.size());
                const std::uint32_t base_p = (ss.seq_len >= n_h) ? (ss.seq_len - n_h) : 0u;
                scan_recent_ents_locked(
                    ss.tok_history.data(), n_h, base_p, ss.recent_ents,
                    &ss.channel_events, &ss.completed_ents);
            }
        }
        ds.staged_valid = false;
        ds.staged_prepared = false;
        if (ds.d_delta_w_out != nullptr) {
            Status st = ensure_delta_device_locked(static_cast<int>(d));
            if (!st.ok()) return st;
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            if (dg.ok()) {
                (void)hipMemcpy(ds.d_delta_w_out, host_delta_w_out_.data(),
                                host_delta_w_out_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
            }
        }
    }
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        Status st = ensure_delta_device_locked(device_id);
        if (!st.ok()) return st;
        device_id_ = device_id;
    }
    update_active_locked();
    return Status::make_ok();
}

Status FrankenPleRuntime::load_muse_vocab(const std::string& muse_tokenizer_json) {
    std::ifstream fm(muse_tokenizer_json);
    if (!fm) {
        return Status::invalid_argument("franken_ple: cannot open muse tokenizer.json", __FILE__, __LINE__);
    }
    nlohmann::json jm;
    try {
        fm >> jm;
    } catch (const std::exception&) {
        return Status::invalid_argument("franken_ple: tokenizer json parse failed", __FILE__, __LINE__);
    }
    const auto inv = build_gpt2_unicode_to_byte();
    const auto& mv = jm.at("model").at("vocab");
    std::uint32_t max_mid = 0u;
    for (auto it = mv.begin(); it != mv.end(); ++it) {
        max_mid = std::max(max_mid, it.value().get<std::uint32_t>());
    }
    if (jm.contains("added_tokens") && jm["added_tokens"].is_array()) {
        for (const auto& at : jm["added_tokens"]) {
            if (at.contains("id")) max_mid = std::max(max_mid, at["id"].get<std::uint32_t>());
        }
    }
    const std::size_t m_vocab = static_cast<std::size_t>(max_mid) + 1u;
    std::vector<std::string> m_bytes(m_vocab);
    std::vector<std::uint8_t> is_spec(m_vocab, 0u);
    for (auto it = mv.begin(); it != mv.end(); ++it) {
        const std::uint32_t id = it.value().get<std::uint32_t>();
        m_bytes[id] = decode_bytelevel_token(it.key(), inv);
    }
    if (jm.contains("added_tokens") && jm["added_tokens"].is_array()) {
        for (const auto& at : jm["added_tokens"]) {
            if (!at.contains("id")) continue;
            const std::uint32_t id = at["id"].get<std::uint32_t>();
            if (id < m_vocab) {
                is_spec[id] = at.value("special", true) ? 1u : 0u;
                if (!is_spec[id] && at.contains("content") && at["content"].is_string()) {
                    m_bytes[id] = at["content"].get<std::string>();
                }
            }
        }
    }
    std::vector<std::uint8_t> blob;
    std::vector<std::uint32_t> offs(m_vocab + 1u, 0u);
    for (std::size_t i = 0u; i < m_vocab; ++i) {
        offs[i] = static_cast<std::uint32_t>(blob.size());
        blob.insert(blob.end(), m_bytes[i].begin(), m_bytes[i].end());
    }
    offs[m_vocab] = static_cast<std::uint32_t>(blob.size());
    std::lock_guard<std::mutex> lk(mu_);
    vocab_blob_ = std::move(blob);
    vocab_offsets_ = std::move(offs);
    vocab_is_special_ = std::move(is_spec);
    vocab_loaded_ = true;
    return Status::make_ok();
}

Status FrankenPleRuntime::load_semantic_l2_file(const std::string& sfl2m_path, int device_id) {
    const int fd = ::open(sfl2m_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::invalid_argument("franken_ple: cannot open .sfl2m file", __FILE__, __LINE__);
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(Sfl2mHeader))) {
        ::close(fd);
        return Status::invalid_argument("franken_ple: invalid .sfl2m file size", __FILE__, __LINE__);
    }
    const std::size_t file_size = static_cast<std::size_t>(st_buf.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Status::invalid_argument("franken_ple: mmap failed for SFL2M001", __FILE__, __LINE__);
    }
    Sfl2mHeader hdr{};
    std::memcpy(&hdr, mapped, sizeof(hdr));
    if (std::memcmp(hdr.magic, "SFL2M001", 8u) != 0 || hdr.version != 1u ||
        hdr.hidden_size != kFrankenHiddenDim ||
        hdr.query_dim == 0u || hdr.query_dim > kSemL2MaxQueryDim ||
        hdr.rank == 0u || hdr.rank > kSemL2MaxRank ||
        hdr.num_clusters == 0u || hdr.num_clusters > kSemL2MaxClusters ||
        hdr.num_entries == 0u || hdr.num_entries > 65536u ||
        hdr.max_steps == 0u || hdr.max_steps > kSemL2MaxSteps) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: invalid SFL2M001 header", __FILE__, __LINE__);
    }

    const std::size_t wq_elems = static_cast<std::size_t>(hdr.query_dim) * kFrankenHiddenDim;
    const std::size_t wo_elems = static_cast<std::size_t>(kFrankenHiddenDim) * hdr.rank;
    const std::size_t ci8_elems = static_cast<std::size_t>(hdr.num_clusters) * hdr.query_dim;
    const std::size_t csc_elems = static_cast<std::size_t>(hdr.num_clusters);
    const std::size_t coff_elems = static_cast<std::size_t>(hdr.num_clusters) + 1u;
    const std::size_t ki8_elems = static_cast<std::size_t>(hdr.num_entries) * hdr.query_dim;
    const std::size_t ksc_elems = static_cast<std::size_t>(hdr.num_entries);
    const std::size_t nst_elems = static_cast<std::size_t>(hdr.num_entries);
    const std::size_t stk_elems = static_cast<std::size_t>(hdr.num_entries) * hdr.max_steps;
    const std::size_t vi8_elems = stk_elems * hdr.rank;
    const std::size_t vsc_elems = stk_elems;

    const std::size_t need_bytes =
        sizeof(Sfl2mHeader) +
        wq_elems * sizeof(bf16_t) +
        wo_elems * sizeof(bf16_t) +
        ci8_elems * sizeof(std::int8_t) +
        csc_elems * sizeof(float) +
        coff_elems * sizeof(std::uint32_t) +
        ki8_elems * sizeof(std::int8_t) +
        ksc_elems * sizeof(float) +
        nst_elems * sizeof(std::uint32_t) +
        stk_elems * sizeof(std::int32_t) +
        vi8_elems * sizeof(std::int8_t) +
        vsc_elems * sizeof(float);
    if (file_size < need_bytes) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: truncated SFL2M001 payload", __FILE__, __LINE__);
    }

    const auto* cur = static_cast<const std::uint8_t*>(mapped) + sizeof(Sfl2mHeader);
    auto take = [&](auto& vec, std::size_t count) {
        vec.resize(count);
        const std::size_t nb = count * sizeof(vec[0]);
        std::memcpy(vec.data(), cur, nb);
        cur += nb;
    };

    std::vector<bf16_t> wq, wo;
    std::vector<std::int8_t> ci8, ki8, vi8;
    std::vector<float> csc, ksc, vsc;
    std::vector<std::uint32_t> coff, nst;
    std::vector<std::int32_t> stk;
    take(wq, wq_elems);
    take(wo, wo_elems);
    take(ci8, ci8_elems);
    take(csc, csc_elems);
    take(coff, coff_elems);
    take(ki8, ki8_elems);
    take(ksc, ksc_elems);
    take(nst, nst_elems);
    take(stk, stk_elems);
    take(vi8, vi8_elems);
    take(vsc, vsc_elems);

    if (coff.front() != 0u || coff.back() != hdr.num_entries) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: invalid SFL2M001 cluster_offsets", __FILE__, __LINE__);
    }

    std::lock_guard<std::mutex> lk(mu_);
    close_sem_mmap_locked();
    sem_mmap_ptr_ = mapped;
    sem_mmap_size_ = file_size;
    sem_query_dim_ = hdr.query_dim;
    sem_rank_ = hdr.rank;
    sem_num_clusters_ = hdr.num_clusters;
    sem_num_entries_ = hdr.num_entries;
    sem_max_steps_ = hdr.max_steps;
    sem_tau_sim_ = hdr.tau_sim;
    sem_tau_margin_ = hdr.tau_margin;
    host_sem_w_q_ = std::move(wq);
    host_sem_w_out_ = std::move(wo);
    host_sem_centroids_i8_ = std::move(ci8);
    host_sem_centroids_sc_ = std::move(csc);
    host_sem_cluster_offsets_ = std::move(coff);
    host_sem_keys_i8_ = std::move(ki8);
    host_sem_keys_sc_ = std::move(ksc);
    host_sem_num_steps_ = std::move(nst);
    host_sem_step_toks_ = std::move(stk);
    host_sem_vals_i8_ = std::move(vi8);
    host_sem_vals_sc_ = std::move(vsc);
    cfg_.semantic_l2_alpha = hdr.default_alpha;

    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = delta_devs_[d];
        ds.sem_reset_pending = true;
        if (ds.d_sem_w_q != nullptr) {
            Status st = ensure_sem_l2_device_locked(static_cast<int>(d));
            if (!st.ok()) return st;
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            if (dg.ok()) {
                const std::int32_t init_state[4] = {-1, 0, -1, 0};
                (void)hipMemcpy(ds.d_sem_w_q, host_sem_w_q_.data(), host_sem_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_w_out, host_sem_w_out_.data(), host_sem_w_out_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_centroids_i8, host_sem_centroids_i8_.data(), host_sem_centroids_i8_.size() * sizeof(std::int8_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_centroids_sc, host_sem_centroids_sc_.data(), host_sem_centroids_sc_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_cluster_offsets, host_sem_cluster_offsets_.data(), host_sem_cluster_offsets_.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_keys_i8, host_sem_keys_i8_.data(), host_sem_keys_i8_.size() * sizeof(std::int8_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_keys_sc, host_sem_keys_sc_.data(), host_sem_keys_sc_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_num_steps, host_sem_num_steps_.data(), host_sem_num_steps_.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_step_toks, host_sem_step_toks_.data(), host_sem_step_toks_.size() * sizeof(std::int32_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_vals_i8, host_sem_vals_i8_.data(), host_sem_vals_i8_.size() * sizeof(std::int8_t), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_vals_sc, host_sem_vals_sc_.data(), host_sem_vals_sc_.size() * sizeof(float), hipMemcpyHostToDevice);
                (void)hipMemcpy(ds.d_sem_state, init_state, sizeof(init_state), hipMemcpyHostToDevice);
            }
        }
    }
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
        if (ds.d_sem_w_q == nullptr) {
            Status st = ensure_sem_l2_device_locked(device_id);
            if (!st.ok()) return st;
        }
    }
    update_active_locked();
    return Status::make_ok();
}

Status FrankenPleRuntime::load_shallow_ple_file(const std::string& sfmp_path, int device_id) {
    const int fd = ::open(sfmp_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::invalid_argument("franken_ple: cannot open .sfmp file", __FILE__, __LINE__);
    }
    struct stat st_buf{};
    if (::fstat(fd, &st_buf) != 0 || st_buf.st_size < static_cast<off_t>(sizeof(SfmpHeader))) {
        ::close(fd);
        return Status::invalid_argument("franken_ple: invalid .sfmp file size", __FILE__, __LINE__);
    }
    const std::size_t file_size = static_cast<std::size_t>(st_buf.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return Status::invalid_argument("franken_ple: mmap failed for SFMP0001", __FILE__, __LINE__);
    }
    (void)::madvise(mapped, file_size, MADV_RANDOM);
    SfmpHeader hdr{};
    std::memcpy(&hdr, mapped, sizeof(hdr));
    if (std::memcmp(hdr.magic, "SFMP0001", 8u) != 0 || hdr.version != 1u ||
        hdr.hidden_size != kFrankenHiddenDim ||
        hdr.ple_dim == 0u || hdr.ple_dim > kShallowPleMaxDim || (hdr.ple_dim % 4u) != 0u ||
        hdr.num_heads == 0u || hdr.num_heads > kShallowPleMaxHeads || (hdr.ple_dim % hdr.num_heads) != 0u ||
        hdr.gate_dim > kShallowPleMaxGateDim ||
        hdr.conv_width == 0u || hdr.conv_width > kShallowPleMaxConvWidth ||
        hdr.inject_layer > 3u || hdr.num_slots == 0u) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: invalid SFMP0001 header", __FILE__, __LINE__);
    }
    const std::uint32_t head_dim = hdr.ple_dim / hdr.num_heads;
    if ((head_dim % 2u) != 0u) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: head_dim must be even", __FILE__, __LINE__);
    }
    const std::uint32_t raw_stride = 4u + (head_dim >> 1u);
    const std::uint32_t slot_stride = (raw_stride + 7u) & ~7u;
    const std::size_t wv_elems = static_cast<std::size_t>(kFrankenHiddenDim) * hdr.ple_dim;
    const std::size_t wk_elems = static_cast<std::size_t>(hdr.gate_dim) * hdr.ple_dim;
    const std::size_t wq_elems = static_cast<std::size_t>(hdr.gate_dim) * kFrankenHiddenDim;
    const std::size_t cw_elems = static_cast<std::size_t>(hdr.conv_width) * hdr.ple_dim;
    const std::size_t meta_bytes =
        sizeof(SfmpHeader) +
        wv_elems * sizeof(bf16_t) +
        wk_elems * sizeof(bf16_t) +
        wq_elems * sizeof(bf16_t) +
        cw_elems * sizeof(float) +
        16u * sizeof(float);
    const std::uint64_t tbl_bytes = hdr.num_slots * static_cast<std::uint64_t>(slot_stride);
    if (hdr.table_offset < meta_bytes ||
        hdr.table_offset > file_size ||
        tbl_bytes > file_size - hdr.table_offset) {
        (void)::munmap(mapped, file_size);
        return Status::invalid_argument("franken_ple: truncated SFMP0001 payload", __FILE__, __LINE__);
    }

    const auto* cur = static_cast<const std::uint8_t*>(mapped) + sizeof(SfmpHeader);
    auto take = [&](auto& vec, std::size_t cnt) {
        vec.resize(cnt);
        const std::size_t nb = cnt * sizeof(vec[0]);
        if (nb > 0u) std::memcpy(vec.data(), cur, nb);
        cur += nb;
    };
    std::vector<bf16_t> wv, wk, wq;
    std::vector<float> cw;
    std::array<float, 16u> lut{};
    take(wv, wv_elems);
    take(wk, wk_elems);
    take(wq, wq_elems);
    take(cw, cw_elems);
    std::memcpy(lut.data(), cur, 16u * sizeof(float));

    std::lock_guard<std::mutex> lk(mu_);
    close_shallow_mmap_locked();
    shallow_mmap_ptr_ = mapped;
    shallow_mmap_size_ = file_size;
    shallow_table_bytes_ = static_cast<const std::uint8_t*>(mapped) + hdr.table_offset;
    shallow_num_slots_ = hdr.num_slots;
    shallow_ple_dim_ = hdr.ple_dim;
    shallow_num_heads_ = hdr.num_heads;
    shallow_head_dim_ = head_dim;
    shallow_gate_dim_ = hdr.gate_dim;
    shallow_conv_width_ = hdr.conv_width;
    shallow_inject_layer_ = hdr.inject_layer;
    shallow_slot_stride_ = slot_stride;
    shallow_default_alpha_ = hdr.default_alpha;
    shallow_gate_scale_ = hdr.gate_scale;
    shallow_gate_bias_ = hdr.gate_bias;
    shallow_lloyd_lut_ = lut;
    host_shallow_w_val_ = std::move(wv);
    host_shallow_w_key_ = std::move(wk);
    host_shallow_w_q_ = std::move(wq);
    host_shallow_conv_w_ = std::move(cw);
    if (cfg_.shallow_ple_alpha == 0.0f) {
        cfg_.shallow_ple_alpha = hdr.default_alpha;
    }

    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = delta_devs_[d];
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.clear();
        ds.shallow_seq_len = 0u;
        ds.mip1_tags.assign(kMip1PoolSlots, UINT64_MAX);
        if (ds.d_shallow_w_val != nullptr) {
            Status st = ensure_shallow_device_locked(static_cast<int>(d), kMaxVerifyRows);
            if (!st.ok()) return st;
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            if (dg.ok()) {
                (void)hipMemcpy(ds.d_shallow_w_val, host_shallow_w_val_.data(),
                                host_shallow_w_val_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                if (!host_shallow_w_key_.empty() && ds.d_shallow_w_key != nullptr) {
                    (void)hipMemcpy(ds.d_shallow_w_key, host_shallow_w_key_.data(),
                                    host_shallow_w_key_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                }
                if (!host_shallow_w_q_.empty() && ds.d_shallow_w_q != nullptr) {
                    (void)hipMemcpy(ds.d_shallow_w_q, host_shallow_w_q_.data(),
                                    host_shallow_w_q_.size() * sizeof(bf16_t), hipMemcpyHostToDevice);
                }
            }
        }
    }
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
        if (ds.d_shallow_w_val == nullptr) {
            Status st = ensure_shallow_device_locked(device_id, kMaxVerifyRows);
            if (!st.ok()) return st;
        }
    }
    update_active_locked();
    return Status::make_ok();
}

void FrankenPleRuntime::set_config(const FrankenPleConfig& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_ = cfg;
    update_active_locked();
}

FrankenPleConfig FrankenPleRuntime::config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return cfg_;
}

FrankenPleStats FrankenPleRuntime::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

void FrankenPleRuntime::reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    stats_ = FrankenPleStats{};
}

void FrankenPleRuntime::reset_sequence() {
    std::lock_guard<std::mutex> lk(mu_);
    bridge_.reset();
    muse_tok_history_.clear();
    delta_completed_ents_.clear();
    for (auto& ds : delta_devs_) {
        for (auto& ss : ds.seq_states) {
            ss.tok_history.clear();
            ss.completed_ents.clear();
            ss.recent_ents.clear();
            ss.channel_events.clear();
            ss.seq_len = 0u;
            ss.last_tree_pos = 0u;
            ss.last_tree_rows = 0u;
        }
        ds.active_slot = 0u;
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.clear();
        ds.shallow_seq_len = 0u;
        ds.sem_reset_pending = true;
        ds.staged_valid = false;
        ds.staged_prepared = false;
        ds.staged_hit_mask = 0u;
        ds.staged_eval_rows = 0u;
        ds.staged_total_rows = 0u;
        ds.staged_needs_l2 = false;
        ds.staged_needs_sem_l2 = false;
    }
}

void FrankenPleRuntime::push_token(std::int32_t muse_token_id) {
    std::lock_guard<std::mutex> lk(mu_);
    bridge_.push_muse_token(muse_token_id);
    muse_tok_history_.push_back(muse_token_id);
    if (muse_tok_history_.size() > 128u) {
        muse_tok_history_.erase(muse_tok_history_.begin(), muse_tok_history_.end() - 128u);
    }
}

void FrankenPleRuntime::scan_recent_ents_locked(
    const std::int32_t* ptr_toks,
    std::uint32_t n_toks,
    std::uint32_t base_pos,
    std::vector<RecentEnt>& out_recent,
    const std::vector<ChannelEvent>* channels,
    std::vector<CompletedEnt>* out_completed) const {
    if (!delta_loaded_locked() || delta_num_slots_ == 0u || ptr_toks == nullptr || n_toks < 2u) {
        return;
    }
    const std::uint32_t way_count = std::max<std::uint32_t>(1u, delta_way_count_);
    const std::uint64_t n_buckets = std::max<std::uint64_t>(1u, delta_num_slots_ / way_count);
    auto channel_at = [&](std::uint32_t p) -> std::uint8_t {
        if (channels == nullptr || channels->empty()) return 0u;
        for (std::size_t ci = channels->size(); ci > 0u; --ci) {
            const auto& ce = (*channels)[ci - 1u];
            if (ce.pos <= p) return ce.state;
        }
        return 0u;
    };
    auto has_terminal_slot = [&](std::uint64_t sig) -> bool {
        const std::uint64_t base = (sig % n_buckets) * way_count;
        for (std::uint32_t w = 0u; w < way_count; ++w) {
            if (!delta_is_v2_) {
                const auto& e = host_delta_slots_[static_cast<std::size_t>(base + w)];
                if (e.key_sig == sig && e.scale == 0.0f) return true;
                continue;
            }
            const std::uint8_t* ptr =
                delta_table_bytes_ + static_cast<std::size_t>(base + w) * delta_slot_stride_;
            std::uint64_t ks = 0u;
            float vs = 0.0f;
            std::memcpy(&ks, ptr, sizeof(std::uint64_t));
            if (ks != sig) continue;
            std::memcpy(&vs, ptr + 8u, sizeof(float));
            if (vs == 0.0f) return true;
        }
        return false;
    };
    const std::uint32_t scan_start = (n_toks > 2048u) ? (n_toks - 2048u) : 0u;
    for (std::uint32_t pos = scan_start; pos < n_toks; ++pos) {
        for (std::uint32_t gram = 2u; gram <= 8u; ++gram) {
            if (pos + gram > n_toks) continue;
            const std::uint32_t end_pos = base_pos + pos + gram;
            const std::uint8_t ch = channel_at(end_pos);
            if (ch != 0u && ch != 4u) continue;
            const std::uint64_t sig = hash_muse_ngram(&ptr_toks[pos], gram);
            const std::uint64_t base = (sig % n_buckets) * way_count;
            bool has_active = false;
            for (std::uint32_t w = 0u; w < way_count; ++w) {
                if (!delta_is_v2_) {
                    const auto& e = host_delta_slots_[static_cast<std::size_t>(base + w)];
                    if (e.key_sig == sig && e.scale != 0.0f) {
                        has_active = true;
                        break;
                    }
                    continue;
                }
                const std::uint8_t* ptr =
                    delta_table_bytes_ + static_cast<std::size_t>(base + w) * delta_slot_stride_;
                std::uint64_t ks = 0u;
                float vs = 0.0f;
                std::memcpy(&ks, ptr, sizeof(std::uint64_t));
                if (ks != sig) continue;
                std::memcpy(&vs, ptr + 8u, sizeof(float));
                if (vs != 0.0f) {
                    has_active = true;
                    break;
                }
            }
            if (!has_active) continue;
            for (auto it = out_recent.begin(); it != out_recent.end(); ++it) {
                if (it->sig == sig) {
                    out_recent.erase(it);
                    break;
                }
            }
            if (out_recent.size() >= kDeltaPleRecentEntCap) {
                out_recent.erase(out_recent.begin());
            }
            out_recent.push_back(RecentEnt{sig, end_pos});
        }
    }
    if (out_completed != nullptr && !out_recent.empty()) {
        for (std::uint32_t end_i = scan_start + 1u; end_i <= n_toks; ++end_i) {
            const std::uint32_t abs_end = base_pos + end_i;
            const std::uint8_t ch = channel_at(abs_end);
            if (ch == 1u || ch == 2u) continue;
            const std::uint32_t max_k = std::min<std::uint32_t>(12u, end_i - scan_start);
            for (std::uint32_t k = 1u; k <= max_k; ++k) {
                const std::uint64_t tail_h = hash_muse_ngram(&ptr_toks[end_i - k], k);
                const std::uint32_t abs_start = abs_end - k;
                for (const auto& re : out_recent) {
                    if (ch != 3u && re.pos > abs_start) continue;
                    bool already = false;
                    for (const auto& ce : *out_completed) {
                        if (ce.sig == re.sig) {
                            already = true;
                            break;
                        }
                    }
                    if (already) continue;
                    const std::uint64_t step_sig = splitmix64(re.sig ^ tail_h);
                    if (has_terminal_slot(step_sig)) {
                        out_completed->push_back(CompletedEnt{re.sig, abs_end});
                    }
                }
            }
        }
    }
}

void FrankenPleRuntime::seed_prompt_tokens(
    const std::int32_t* toks,
    std::uint32_t count,
    std::uint32_t slot) {
    if (toks == nullptr || count == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint32_t keep = std::min<std::uint32_t>(count, 128u);
    const std::uint32_t start = count - keep;
    if (slot == 0u) {
        bridge_.reset();
        muse_tok_history_.assign(toks + start, toks + count);
        for (std::uint32_t i = start; i < count; ++i) {
            bridge_.push_muse_token(toks[i]);
        }
    }
    auto advance_channel_events = [](std::vector<ChannelEvent>& evs, const std::int32_t* ptr_toks, std::uint32_t n_toks, std::uint32_t base_pos) {
        constexpr std::int32_t kTokEom = 200007;
        constexpr std::int32_t kTokEot = 200008;
        constexpr std::int32_t kTokStart = 200022;
        constexpr std::int32_t kTokMessage = 200023;
        constexpr std::int32_t kTokAssistant = 140680;
        constexpr std::int32_t kTokEqUser = 76976;
        std::uint8_t st = evs.empty() ? 0u : evs.back().state;
        std::uint8_t saw_asst = evs.empty() ? 0u : evs.back().saw_assistant;
        std::uint8_t saw_user = evs.empty() ? 0u : evs.back().saw_eq_user;
        for (std::uint32_t i = 0u; i < n_toks; ++i) {
            const std::int32_t tid = ptr_toks[i];
            const std::uint32_t next_pos = base_pos + i + 1u;
            bool changed = false;
            std::uint8_t is_ut = 0u;
            if (tid == kTokStart || tid == kTokEom || tid == kTokEot) {
                st = 1u;
                saw_asst = 0u;
                saw_user = 0u;
                changed = true;
            } else if (st == 1u && tid == kTokAssistant) {
                saw_asst = 1u;
                changed = true;
            } else if (st == 1u && saw_asst != 0u && tid == kTokEqUser) {
                saw_user = 1u;
                changed = true;
            } else if (st == 1u && tid == kTokMessage) {
                if (saw_asst != 0u) {
                    st = (saw_user != 0u) ? 3u : 2u;
                } else {
                    st = 4u;
                    is_ut = 1u;
                }
                changed = true;
            }
            if (changed) {
                if (evs.size() >= 256u) {
                    evs.erase(evs.begin(), evs.begin() + 128);
                }
                evs.push_back(ChannelEvent{next_pos, st, saw_asst, saw_user, is_ut});
            }
        }
    };
    std::vector<ChannelEvent> seeded_channels;
    advance_channel_events(seeded_channels, toks, count, 0u);
    std::vector<RecentEnt> seeded_recent;
    std::vector<CompletedEnt> seeded_completed;
    scan_recent_ents_locked(
        toks, count, 0u, seeded_recent, &seeded_channels, &seeded_completed);
    const std::size_t sidx = static_cast<std::size_t>(slot % kMaxSeqSlots);
    for (auto& ds : delta_devs_) {
        auto& ss = ds.seq_states[sidx];
        ss.tok_history.assign(toks + start, toks + count);
        ss.completed_ents = seeded_completed;
        ss.recent_ents = seeded_recent;
        ss.channel_events = seeded_channels;
        ss.seq_len = count;
        ss.last_tree_pos = 0u;
        ss.last_tree_rows = 0u;
        ds.active_slot = slot;
        ds.sem_reset_pending = true;
        ds.staged_valid = false;
        ds.staged_prepared = false;
        ds.staged_hit_mask = 0u;
        ds.staged_eval_rows = 0u;
        ds.staged_total_rows = 0u;
        ds.staged_needs_l2 = false;
        ds.staged_needs_sem_l2 = false;
    }
}

std::uint32_t FrankenPleRuntime::compute_primary_chain_rows(
    const std::uint32_t* h_rope_positions,
    std::uint32_t rows,
    bool has_tree_mask) noexcept {
    if (!has_tree_mask || h_rope_positions == nullptr || rows <= 1u) {
        return rows;
    }
    const std::uint32_t base = h_rope_positions[0];
    std::uint32_t chain = 1u;
    for (std::uint32_t r = 1u; r < rows; ++r) {
        if (h_rope_positions[r] != base + r) {
            break;
        }
        chain = r + 1u;
    }
    return chain;
}

std::uint32_t FrankenPleRuntime::primary_chain_rows(
    const std::uint32_t* h_rope_positions,
    std::uint32_t rows,
    bool has_tree_mask) noexcept {
    return compute_primary_chain_rows(h_rope_positions, rows, has_tree_mask);
}

void FrankenPleRuntime::sync_tokens_for_step_locked(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos,
    std::uint32_t slot) {
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    ds.active_slot = slot;
    ds.staged_valid = false;
    ds.staged_prepared = false;
    auto& ss = ds.seq_states[static_cast<std::size_t>(slot % kMaxSeqSlots)];
    if (first_pos == 0u) {
        ss.tok_history.clear();
        ss.completed_ents.clear();
        ss.recent_ents.clear();
        ss.channel_events.clear();
        ss.seq_len = 0u;
        ss.last_tree_pos = 0u;
        ss.last_tree_rows = 0u;
        ds.sem_reset_pending = true;
        if (slot == 0u && (device_id == device_id_ || device_id_ < 0)) {
            bridge_.reset();
        }
    } else if (first_pos < ss.seq_len) {
        const std::uint32_t back = ss.seq_len - first_pos;
        if (back >= ss.tok_history.size()) {
            ss.tok_history.clear();
        } else {
            ss.tok_history.resize(ss.tok_history.size() - back);
        }
        ss.seq_len = first_pos;
        std::size_t keep = 0u;
        for (std::size_t i = 0u; i < ss.completed_ents.size(); ++i) {
            if (ss.completed_ents[i].pos < first_pos) {
                ss.completed_ents[keep++] = ss.completed_ents[i];
            }
        }
        ss.completed_ents.resize(keep);
        std::size_t rkeep = 0u;
        for (std::size_t i = 0u; i < ss.recent_ents.size(); ++i) {
            if (ss.recent_ents[i].pos < first_pos) {
                ss.recent_ents[rkeep++] = ss.recent_ents[i];
            }
        }
        ss.recent_ents.resize(rkeep);
        std::size_t ckeep = 0u;
        for (std::size_t i = 0u; i < ss.channel_events.size(); ++i) {
            if (ss.channel_events[i].pos <= first_pos) {
                ss.channel_events[ckeep++] = ss.channel_events[i];
            }
        }
        ss.channel_events.resize(ckeep);
    } else if (first_pos > ss.seq_len + 1u) {
        ss.completed_ents.clear();
        ds.sem_reset_pending = true;
    }
    {
        constexpr std::int32_t kTokEom = 200007;
        constexpr std::int32_t kTokEot = 200008;
        constexpr std::int32_t kTokStart = 200022;
        constexpr std::int32_t kTokMessage = 200023;
        constexpr std::int32_t kTokAssistant = 140680;
        constexpr std::int32_t kTokEqUser = 76976;
        std::uint8_t st = ss.channel_events.empty() ? 0u : ss.channel_events.back().state;
        std::uint8_t saw_asst = ss.channel_events.empty() ? 0u : ss.channel_events.back().saw_assistant;
        std::uint8_t saw_user = ss.channel_events.empty() ? 0u : ss.channel_events.back().saw_eq_user;
        for (std::uint32_t r = 0u; r < rows; ++r) {
            const std::int32_t tid = h_toks[r];
            const std::uint32_t next_pos = first_pos + r + 1u;
            bool changed = false;
            std::uint8_t is_ut = 0u;
            if (tid == kTokStart || tid == kTokEom || tid == kTokEot) {
                st = 1u;
                saw_asst = 0u;
                saw_user = 0u;
                changed = true;
            } else if (st == 1u && tid == kTokAssistant) {
                saw_asst = 1u;
                changed = true;
            } else if (st == 1u && saw_asst != 0u && tid == kTokEqUser) {
                saw_user = 1u;
                changed = true;
            } else if (st == 1u && tid == kTokMessage) {
                if (saw_asst != 0u) {
                    st = (saw_user != 0u) ? 3u : 2u;
                } else {
                    st = 4u;
                    is_ut = 1u;
                }
                changed = true;
            }
            if (changed) {
                if (ss.channel_events.size() >= 256u) {
                    ss.channel_events.erase(ss.channel_events.begin(), ss.channel_events.begin() + 128);
                }
                ss.channel_events.push_back(ChannelEvent{next_pos, st, saw_asst, saw_user, is_ut});
            }
        }
    }
    if (delta_loaded_locked() && delta_num_slots_ > 0u) {
        const std::size_t max_ov = (rows > 1u) ? 128u : 12u;
        const std::size_t ov =
            (first_pos == ss.seq_len && !ss.tok_history.empty())
                ? std::min<std::size_t>(max_ov, ss.tok_history.size())
                : 0u;
        if (ov > 0u) {
            const std::uint32_t tail_rows = std::min<std::uint32_t>(rows, 2048u);
            const std::uint32_t skip = rows - tail_rows;
            if (skip == 0u) {
                std::vector<std::int32_t> scan_buf;
                scan_buf.reserve(ov + tail_rows);
                scan_buf.insert(
                    scan_buf.end(),
                    ss.tok_history.end() - static_cast<std::ptrdiff_t>(ov),
                    ss.tok_history.end());
                scan_buf.insert(scan_buf.end(), h_toks, h_toks + tail_rows);
                scan_recent_ents_locked(
                    scan_buf.data(),
                    static_cast<std::uint32_t>(scan_buf.size()),
                    first_pos - static_cast<std::uint32_t>(ov),
                    ss.recent_ents,
                    &ss.channel_events,
                    &ss.completed_ents);
            } else {
                scan_recent_ents_locked(
                    h_toks + skip, tail_rows, first_pos + skip,
                    ss.recent_ents, &ss.channel_events, &ss.completed_ents);
            }
        } else if (rows > 1u) {
            scan_recent_ents_locked(
                h_toks, rows, first_pos,
                ss.recent_ents, &ss.channel_events, &ss.completed_ents);
        }
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        ss.tok_history.push_back(h_toks[r]);
        if (slot == 0u && (device_id == device_id_ || device_id_ < 0)) {
            bridge_.push_muse_token(h_toks[r]);
        }
    }
    if (ss.tok_history.size() > 128u) {
        ss.tok_history.erase(ss.tok_history.begin(), ss.tok_history.end() - 128u);
    }
    ss.seq_len = first_pos + rows;
}

void FrankenPleRuntime::sync_tokens_for_batch_locked(
    int device_id,
    const std::int32_t* h_toks,
    const std::uint32_t* h_slots,
    const std::uint32_t* h_positions,
    std::uint32_t rows) {
    if (h_toks == nullptr || h_positions == nullptr || rows == 0u) return;
    std::uint32_t i = 0u;
    while (i < rows) {
        const std::uint32_t slot = (h_slots != nullptr) ? h_slots[i] : 0u;
        const std::uint32_t p0 = h_positions[i];
        std::uint32_t j = i + 1u;
        while (j < rows) {
            const std::uint32_t sj = (h_slots != nullptr) ? h_slots[j] : 0u;
            if (sj != slot || h_positions[j] != p0 + (j - i)) break;
            ++j;
        }
        sync_tokens_for_step_locked(device_id, h_toks + i, j - i, p0, slot);
        i = j;
    }
}

void FrankenPleRuntime::sync_tokens_for_step(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos,
    std::uint32_t slot) {
    if (h_toks == nullptr || rows == 0u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    sync_tokens_for_step_locked(device_id, h_toks, rows, first_pos, slot);
}

void FrankenPleRuntime::sync_tokens_for_batch(
    int device_id,
    const std::int32_t* h_toks,
    const std::uint32_t* h_slots,
    const std::uint32_t* h_positions,
    std::uint32_t rows) {
    if (h_toks == nullptr || h_positions == nullptr || rows == 0u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    sync_tokens_for_batch_locked(device_id, h_toks, h_slots, h_positions, rows);
}

std::uint32_t FrankenPleRuntime::eval_delta_ple_locked(
    DeltaDeviceState& ds,
    std::uint32_t rows,
    std::uint32_t out_row_count,
    std::uint32_t& out_eval_rows,
    const std::uint32_t* out_slots) {
    out_eval_rows = 0u;
    if (!cfg_.delta_ple_enabled || cfg_.delta_ple_alpha == 0.0f || !delta_loaded_locked()) {
        return 0u;
    }
    if (rows == 0u) {
        return 0u;
    }
    const std::uint32_t rank = delta_rank_;
    const std::uint32_t gate_dim = delta_gate_dim_;
    const std::uint32_t way_count = std::max<std::uint32_t>(1u, delta_way_count_);
    const std::uint64_t n_slots = delta_num_slots_;
    const std::uint64_t n_buckets = std::max<std::uint64_t>(1u, n_slots / way_count);
    const std::uint32_t eval_rows =
        std::max<std::uint32_t>(1u, std::min<std::uint32_t>({out_row_count, rows, kMaxVerifyRows}));
    out_eval_rows = eval_rows;

    const std::size_t need_vec =
        static_cast<std::size_t>(kMaxVerifyRows) * kDeltaPleMaxAttrCands * rank;
    if (ds.h_delta_stage.size() < need_vec) {
        ds.h_delta_stage.assign(need_vec, 0.0f);
    }
    const std::size_t need_key =
        static_cast<std::size_t>(kMaxVerifyRows) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim;
    if (ds.h_delta_key_stage.size() < need_key) {
        ds.h_delta_key_stage.assign(need_key, 0.0f);
    }

    auto read_slot = [&](std::uint64_t slot_idx) noexcept -> DeltaSlotView {
        DeltaSlotView v{};
        if (!delta_is_v2_) {
            const auto& e = host_delta_slots_[static_cast<std::size_t>(slot_idx)];
            v.key_sig = e.key_sig;
            v.val_scale = e.scale;
            v.gate_scale = 0.0f;
            v.val_i8 = e.val_i8;
            v.key_i8 = nullptr;
            return v;
        }
        const std::uint8_t* ptr = delta_table_bytes_ + static_cast<std::size_t>(slot_idx) * delta_slot_stride_;
        std::memcpy(&v.key_sig, ptr, sizeof(std::uint64_t));
        std::memcpy(&v.val_scale, ptr + 8u, sizeof(float));
        std::memcpy(&v.gate_scale, ptr + 12u, sizeof(float));
        v.val_i8 = reinterpret_cast<const std::int8_t*>(ptr + 16u);
        v.key_i8 = (gate_dim > 0u) ? reinterpret_cast<const std::int8_t*>(ptr + 16u + rank) : nullptr;
        return v;
    };

    auto probe_sig = [&](std::uint64_t sig, DeltaSlotView out_matches[kDeltaPleMaxAttrCands]) noexcept -> std::uint32_t {
        const std::uint64_t base = (sig % n_buckets) * way_count;
        std::uint32_t cnt = 0u;
        for (std::uint32_t w = 0u; w < way_count; ++w) {
            const DeltaSlotView sv = read_slot(base + w);
            if (sv.key_sig == sig) {
                if (cnt < kDeltaPleMaxAttrCands) {
                    out_matches[cnt++] = sv;
                }
            }
        }
        return cnt;
    };

    std::uint32_t hit_mask = 0u;
    for (std::uint32_t er = 0u; er < eval_rows; ++er) {
        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 0u;
        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
        float* row_vec_base = ds.h_delta_stage.data() +
            static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * rank;
        float* row_key_base = ds.h_delta_key_stage.data() +
            static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim;
        const std::uint32_t slot = (out_slots != nullptr) ? out_slots[er] : ds.active_slot;
        auto& ss = ds.seq_states[static_cast<std::size_t>(slot % kMaxSeqSlots)];
        const auto& hist = (ss.tok_history.empty() && slot == 0u) ? muse_tok_history_ : ss.tok_history;
        const std::size_t total_tok = hist.size();
        if (total_tok < 2u) continue;
        std::uint32_t back = 0u;
        if (out_slots == nullptr) {
            back = (eval_rows - 1u) - er;
        } else {
            for (std::uint32_t j = er + 1u; j < eval_rows; ++j) {
                if (out_slots[j] == slot) ++back;
            }
        }
        if (back >= total_tok) continue;
        const std::size_t n_tok = total_tok - back;
        if (n_tok < 2u) continue;
        const std::uint32_t row_pos = (ss.seq_len > back) ? (ss.seq_len - back) : static_cast<std::uint32_t>(n_tok);
        std::uint8_t row_channel = 0u;
        std::uint32_t last_user_turn_pos = 0u;
        for (std::size_t ci = ss.channel_events.size(); ci > 0u; --ci) {
            const auto& ce = ss.channel_events[ci - 1u];
            if (ce.pos <= row_pos) {
                if (row_channel == 0u) row_channel = ce.state;
                if (ce.is_user_turn != 0u) {
                    last_user_turn_pos = ce.pos;
                    break;
                }
            }
        }
        if (row_channel == 1u || row_channel == 2u || row_channel == 4u) {
            continue;
        }
        stats_.l1_lookups += 1u;
        const std::size_t win_start = (n_tok > 32u) ? (n_tok - 32u) : 0u;

        std::uint64_t matched_ents[8]{};
        std::uint32_t matched_ent_cnt = 0u;
        auto eval_channel_at = [&](std::uint32_t p) -> std::uint8_t {
            if (ss.channel_events.empty()) return 0u;
            for (std::size_t ci = ss.channel_events.size(); ci > 0u; --ci) {
                if (ss.channel_events[ci - 1u].pos <= p) return ss.channel_events[ci - 1u].state;
            }
            return 0u;
        };
        for (std::size_t pos = win_start; pos < n_tok; ++pos) {
            for (std::uint32_t gram = 2u; gram <= 8u; ++gram) {
                if (pos + gram > n_tok) continue;
                if (row_channel == 3u) {
                    const std::size_t dist = n_tok - (pos + gram);
                    const std::uint32_t end_p = (row_pos > dist) ? (row_pos - static_cast<std::uint32_t>(dist)) : 0u;
                    const std::uint8_t ech = eval_channel_at(end_p);
                    if (ech != 0u && ech != 4u) continue;
                }
                const std::uint64_t sig = hash_muse_ngram(&hist[pos], gram);
                DeltaSlotView matches[kDeltaPleMaxAttrCands];
                const std::uint32_t mcnt = probe_sig(sig, matches);
                bool has_active = false;
                for (std::uint32_t mi = 0u; mi < mcnt; ++mi) {
                    if (matches[mi].val_scale != 0.0f) { has_active = true; break; }
                }
                if (has_active) {
                    bool done = false;
                    for (const auto& ce : ss.completed_ents) {
                        if (ce.sig == sig && ce.pos < row_pos) { done = true; break; }
                    }
                    if (done) continue;
                    bool seen = false;
                    for (std::uint32_t ei = 0u; ei < matched_ent_cnt; ++ei) {
                        if (matched_ents[ei] == sig) { seen = true; break; }
                    }
                    if (!seen && matched_ent_cnt < 8u) {
                        matched_ents[matched_ent_cnt++] = sig;
                    }
                    bool in_rec = false;
                    for (auto& re : ss.recent_ents) {
                        if (re.sig == sig) {
                            re.pos = row_pos;
                            in_rec = true;
                            break;
                        }
                    }
                    if (!in_rec) {
                        if (ss.recent_ents.size() >= kDeltaPleRecentEntCap) {
                            ss.recent_ents.erase(ss.recent_ents.begin());
                        }
                        ss.recent_ents.push_back(RecentEnt{sig, row_pos});
                    }
                }
            }
        }

        bool used_session_cache = false;
        if (matched_ent_cnt == 0u && !ss.recent_ents.empty()) {
            const bool allow_ungated_turn_ent = (row_channel == 3u && last_user_turn_pos > 0u);
            for (std::size_t ri = ss.recent_ents.size(); ri > 0u; --ri) {
                const auto& re = ss.recent_ents[ri - 1u];
                const std::uint64_t rsig = re.sig;
                bool done = false;
                for (const auto& ce : ss.completed_ents) {
                    if (ce.sig == rsig && ce.pos < row_pos) { done = true; break; }
                }
                if (done) continue;
                DeltaSlotView rmatches[kDeltaPleMaxAttrCands];
                const std::uint32_t rmcnt = probe_sig(rsig, rmatches);
                bool has_gated = false;
                bool has_active = false;
                for (std::uint32_t mi = 0u; mi < rmcnt; ++mi) {
                    if (rmatches[mi].val_scale != 0.0f) {
                        has_active = true;
                        if (rmatches[mi].gate_scale > 0.0f) {
                            has_gated = true;
                        }
                    }
                }
                if ((delta_is_v2_ && gate_dim > 0u && has_gated) ||
                    (allow_ungated_turn_ent && has_active && re.pos >= last_user_turn_pos)) {
                    matched_ents[0] = rsig;
                    matched_ent_cnt = 1u;
                    used_session_cache = has_gated;
                    break;
                }
            }
        }

        if (matched_ent_cnt == 0u) continue;

        bool step_matched = false;
        bool terminal_hit = false;
        std::uint32_t step_hits = 0u;
        const std::uint32_t max_k = static_cast<std::uint32_t>(std::min<std::size_t>(12u, n_tok));
        for (std::uint32_t k = max_k; k >= 1u && !step_matched && !terminal_hit; --k) {
            const std::uint64_t tail_h = hash_muse_ngram(&hist[n_tok - k], k);
            for (std::uint32_t ei = 0u; ei < matched_ent_cnt; ++ei) {
                const std::uint64_t step_sig = splitmix64(matched_ents[ei] ^ tail_h);
                DeltaSlotView smatches[kDeltaPleMaxAttrCands];
                const std::uint32_t smcnt = probe_sig(step_sig, smatches);
                for (std::uint32_t mi = 0u; mi < smcnt; ++mi) {
                    const auto& sentry = smatches[mi];
                    if (sentry.val_scale == 0.0f) {
                        terminal_hit = true;
                        for (std::uint32_t ej = 0u; ej < matched_ent_cnt; ++ej) {
                            ss.completed_ents.push_back(CompletedEnt{matched_ents[ej], row_pos});
                        }
                        break;
                    }
                    if (step_hits == 0u) {
                        std::memset(row_vec_base, 0, rank * sizeof(float));
                    }
                    for (std::uint32_t r = 0u; r < rank; ++r) {
                        row_vec_base[r] += static_cast<float>(sentry.val_i8[r]) * sentry.val_scale;
                    }
                    ++step_hits;
                    step_matched = true;
                }
                if (terminal_hit) break;
            }
        }

        if (step_matched && !terminal_hit && step_hits > 0u) {
            stats_.l1_hits += 1u;
            const float inv = 1.0f / static_cast<float>(step_hits);
            for (std::uint32_t r = 0u; r < rank; ++r) row_vec_base[r] *= inv;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 1u;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
            hit_mask |= (1u << er);
            continue;
        }

        if (terminal_hit) continue;

        std::uint32_t gated_cands = 0u;
        std::uint32_t uncond_hits = 0u;
        for (std::uint32_t ei = 0u; ei < matched_ent_cnt; ++ei) {
            DeltaSlotView ematches[kDeltaPleMaxAttrCands];
            const std::uint32_t emcnt = probe_sig(matched_ents[ei], ematches);
            for (std::uint32_t mi = 0u; mi < emcnt; ++mi) {
                const auto& entry = ematches[mi];
                if (entry.val_scale == 0.0f) continue;
                if (delta_is_v2_ && gate_dim > 0u && entry.gate_scale > 0.0f && entry.key_i8 != nullptr) {
                    if (gated_cands < kDeltaPleMaxAttrCands) {
                        float* dst_v = row_vec_base + static_cast<std::size_t>(gated_cands) * rank;
                        float* dst_k = row_key_base + static_cast<std::size_t>(gated_cands) * kDeltaPleMaxGateDim;
                        for (std::uint32_t r = 0u; r < rank; ++r) {
                            dst_v[r] = static_cast<float>(entry.val_i8[r]) * entry.val_scale;
                        }
                        std::memset(dst_k, 0, kDeltaPleMaxGateDim * sizeof(float));
                        for (std::uint32_t g = 0u; g < gate_dim; ++g) {
                            dst_k[g] = static_cast<float>(entry.key_i8[g]) * entry.gate_scale;
                        }
                        ++gated_cands;
                    }
                } else if (!used_session_cache) {
                    if (uncond_hits == 0u && gated_cands == 0u) {
                        std::memset(row_vec_base, 0, rank * sizeof(float));
                    }
                    if (gated_cands == 0u) {
                        for (std::uint32_t r = 0u; r < rank; ++r) {
                            row_vec_base[r] += static_cast<float>(entry.val_i8[r]) * entry.val_scale;
                        }
                        ++uncond_hits;
                    }
                }
            }
        }

        if (gated_cands > 0u) {
            stats_.l1_hits += 1u;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = gated_cands;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 1u;
            hit_mask |= (1u << er);
        } else if (uncond_hits > 0u) {
            stats_.l1_hits += 1u;
            const float inv = 1.0f / static_cast<float>(uncond_hits);
            for (std::uint32_t r = 0u; r < rank; ++r) row_vec_base[r] *= inv;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 1u;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
            hit_mask |= (1u << er);
        }
    }
    return hit_mask;
}

void FrankenPleRuntime::reconcile_last_tree_branch_locked(
    int device_id,
    std::uint32_t slot,
    std::uint32_t first_pos,
    std::int32_t cur_root_tok) {
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    auto& ss = ds.seq_states[static_cast<std::size_t>(slot % kMaxSeqSlots)];
    if (ss.last_tree_rows <= 1u || first_pos <= ss.last_tree_pos) {
        return;
    }
    const std::uint32_t delta = first_pos - ss.last_tree_pos;
    if (delta <= 1u || delta > ss.last_tree_rows) {
        return;
    }
    const std::uint32_t want_depth = delta - 1u;
    const std::uint32_t way_count = std::max<std::uint32_t>(1u, delta_way_count_);
    const std::uint64_t n_buckets = std::max<std::uint64_t>(1u, delta_num_slots_ / way_count);
    auto sig_exists = [&](std::uint64_t sig) -> bool {
        if (!delta_loaded_locked() || delta_num_slots_ == 0u) return false;
        const std::uint64_t base = (sig % n_buckets) * way_count;
        for (std::uint32_t w = 0u; w < way_count; ++w) {
            if (!delta_is_v2_) {
                if (host_delta_slots_[static_cast<std::size_t>(base + w)].key_sig == sig) return true;
                continue;
            }
            const std::uint8_t* ptr =
                delta_table_bytes_ + static_cast<std::size_t>(base + w) * delta_slot_stride_;
            std::uint64_t ks = 0u;
            std::memcpy(&ks, ptr, sizeof(std::uint64_t));
            if (ks == sig) return true;
        }
        return false;
    };

    std::int32_t best_path[kMaxVerifyRows]{};
    bool has_best = false;
    int best_score = -1;
    for (std::uint32_t r = 0u; r < ss.last_tree_rows; ++r) {
        std::int32_t rev[kMaxVerifyRows]{};
        std::uint32_t len = 0u;
        std::int32_t cur = static_cast<std::int32_t>(r);
        while (cur >= 0 && cur < static_cast<std::int32_t>(ss.last_tree_rows) && len < kMaxVerifyRows) {
            rev[len++] = ss.last_tree_toks[static_cast<std::size_t>(cur)];
            const std::int32_t p = ss.last_tree_parent[static_cast<std::size_t>(cur)];
            if (p == cur) break;
            cur = p;
        }
        if (len != want_depth + 1u) continue;
        std::int32_t path[kMaxVerifyRows + 1u]{};
        for (std::uint32_t i = 0u; i < len; ++i) {
            path[i] = rev[len - 1u - i];
        }
        path[len] = cur_root_tok;
        int score = 0;
        if (!ss.recent_ents.empty() && delta_loaded_locked()) {
            const std::uint32_t total_l = len + 1u;
            const std::uint32_t max_k = std::min<std::uint32_t>(12u, total_l);
            for (std::uint32_t k = max_k; k >= 1u; --k) {
                const std::uint64_t tail_h = hash_muse_ngram(&path[total_l - k], k);
                for (const auto& re : ss.recent_ents) {
                    if (sig_exists(splitmix64(re.sig ^ tail_h))) {
                        score = std::max(score, static_cast<int>(k) * 10);
                    }
                }
            }
        }
        if (!has_best || score > best_score) {
            has_best = true;
            best_score = score;
            std::memcpy(best_path, path, len * sizeof(std::int32_t));
        }
    }
    if (has_best) {
        sync_tokens_for_step_locked(device_id, best_path, want_depth + 1u, ss.last_tree_pos, slot);
    }
}

std::uint32_t FrankenPleRuntime::eval_delta_ple_tree_locked(
    DeltaDeviceState& ds,
    std::uint32_t slot,
    const std::int32_t* h_toks,
    const std::int32_t* h_tree_parent,
    std::uint32_t rows,
    std::uint32_t first_pos,
    std::uint32_t& out_eval_rows) {
    out_eval_rows = 0u;
    if (!cfg_.delta_ple_enabled || cfg_.delta_ple_alpha == 0.0f || !delta_loaded_locked() ||
        h_toks == nullptr || h_tree_parent == nullptr || rows == 0u) {
        return 0u;
    }
    auto& ss = ds.seq_states[static_cast<std::size_t>(slot % kMaxSeqSlots)];
    const std::uint32_t rank = delta_rank_;
    const std::uint32_t gate_dim = delta_gate_dim_;
    const std::uint32_t way_count = std::max<std::uint32_t>(1u, delta_way_count_);
    const std::uint64_t n_slots = delta_num_slots_;
    const std::uint64_t n_buckets = std::max<std::uint64_t>(1u, n_slots / way_count);
    const std::uint32_t eval_rows = std::min<std::uint32_t>(rows, kMaxVerifyRows);
    out_eval_rows = eval_rows;

    const std::size_t need_vec =
        static_cast<std::size_t>(kMaxVerifyRows) * kDeltaPleMaxAttrCands * rank;
    if (ds.h_delta_stage.size() < need_vec) {
        ds.h_delta_stage.assign(need_vec, 0.0f);
    }
    const std::size_t need_key =
        static_cast<std::size_t>(kMaxVerifyRows) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim;
    if (ds.h_delta_key_stage.size() < need_key) {
        ds.h_delta_key_stage.assign(need_key, 0.0f);
    }

    auto read_slot = [&](std::uint64_t slot_idx) noexcept -> DeltaSlotView {
        DeltaSlotView v{};
        if (!delta_is_v2_) {
            const auto& e = host_delta_slots_[static_cast<std::size_t>(slot_idx)];
            v.key_sig = e.key_sig;
            v.val_scale = e.scale;
            v.gate_scale = 0.0f;
            v.val_i8 = e.val_i8;
            v.key_i8 = nullptr;
            return v;
        }
        const std::uint8_t* ptr = delta_table_bytes_ + static_cast<std::size_t>(slot_idx) * delta_slot_stride_;
        std::memcpy(&v.key_sig, ptr, sizeof(std::uint64_t));
        std::memcpy(&v.val_scale, ptr + 8u, sizeof(float));
        std::memcpy(&v.gate_scale, ptr + 12u, sizeof(float));
        v.val_i8 = reinterpret_cast<const std::int8_t*>(ptr + 16u);
        v.key_i8 = (gate_dim > 0u) ? reinterpret_cast<const std::int8_t*>(ptr + 16u + rank) : nullptr;
        return v;
    };

    auto probe_sig = [&](std::uint64_t sig, DeltaSlotView out_matches[kDeltaPleMaxAttrCands]) noexcept -> std::uint32_t {
        const std::uint64_t base = (sig % n_buckets) * way_count;
        std::uint32_t cnt = 0u;
        for (std::uint32_t w = 0u; w < way_count; ++w) {
            const DeltaSlotView sv = read_slot(base + w);
            if (sv.key_sig == sig) {
                if (cnt < kDeltaPleMaxAttrCands) {
                    out_matches[cnt++] = sv;
                }
            }
        }
        return cnt;
    };

    std::uint8_t root_st = ss.channel_events.empty() ? 0u : ss.channel_events.back().state;
    std::uint8_t root_saw_asst = ss.channel_events.empty() ? 0u : ss.channel_events.back().saw_assistant;
    std::uint8_t root_saw_user = ss.channel_events.empty() ? 0u : ss.channel_events.back().saw_eq_user;
    std::uint32_t root_last_ut = 0u;
    for (std::size_t ci = ss.channel_events.size(); ci > 0u; --ci) {
        if (ss.channel_events[ci - 1u].is_user_turn != 0u) {
            root_last_ut = ss.channel_events[ci - 1u].pos;
            break;
        }
    }

    const auto& base_hist = (ss.tok_history.empty() && slot == 0u) ? muse_tok_history_ : ss.tok_history;
    std::vector<std::int32_t> branch_hist;
    branch_hist.reserve(base_hist.size() + kMaxVerifyRows);

    std::uint32_t hit_mask = 0u;
    for (std::uint32_t er = 0u; er < eval_rows; ++er) {
        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 0u;
        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
        float* row_vec_base = ds.h_delta_stage.data() +
            static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * rank;
        float* row_key_base = ds.h_delta_key_stage.data() +
            static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim;

        std::int32_t rev[kMaxVerifyRows]{};
        std::uint32_t plen = 0u;
        std::int32_t cur = static_cast<std::int32_t>(er);
        while (cur >= 0 && cur < static_cast<std::int32_t>(rows) && plen < kMaxVerifyRows) {
            rev[plen++] = h_toks[static_cast<std::size_t>(cur)];
            const std::int32_t p = h_tree_parent[static_cast<std::size_t>(cur)];
            if (p == cur) break;
            cur = p;
        }
        if (plen == 0u) continue;
        const std::uint32_t depth = plen - 1u;
        const std::uint32_t row_pos = first_pos + 1u + depth;

        branch_hist.assign(base_hist.begin(), base_hist.end());
        std::uint8_t st = root_st;
        std::uint8_t saw_asst = root_saw_asst;
        std::uint8_t saw_user = root_saw_user;
        std::uint32_t last_user_turn_pos = root_last_ut;
        constexpr std::int32_t kTokEom = 200007;
        constexpr std::int32_t kTokEot = 200008;
        constexpr std::int32_t kTokStart = 200022;
        constexpr std::int32_t kTokMessage = 200023;
        constexpr std::int32_t kTokAssistant = 140680;
        constexpr std::int32_t kTokEqUser = 76976;
        for (std::uint32_t bi = 1u; bi < plen; ++bi) {
            const std::int32_t tid = rev[plen - 1u - bi];
            branch_hist.push_back(tid);
            const std::uint32_t np = first_pos + 1u + bi;
            if (tid == kTokStart || tid == kTokEom || tid == kTokEot) {
                st = 1u;
                saw_asst = 0u;
                saw_user = 0u;
            } else if (st == 1u && tid == kTokAssistant) {
                saw_asst = 1u;
            } else if (st == 1u && saw_asst != 0u && tid == kTokEqUser) {
                saw_user = 1u;
            } else if (st == 1u && tid == kTokMessage) {
                if (saw_asst != 0u) {
                    st = (saw_user != 0u) ? 3u : 2u;
                } else {
                    st = 4u;
                    last_user_turn_pos = np;
                }
            }
        }
        if (st == 1u || st == 2u || st == 4u) {
            continue;
        }
        const std::size_t n_tok = branch_hist.size();
        if (n_tok < 2u) continue;
        stats_.l1_lookups += 1u;
        const std::size_t win_start = (n_tok > 32u) ? (n_tok - 32u) : 0u;

        std::uint64_t matched_ents[8]{};
        std::uint32_t matched_ent_cnt = 0u;
        auto tree_channel_at = [&](std::uint32_t p) -> std::uint8_t {
            if (ss.channel_events.empty()) return 0u;
            for (std::size_t ci = ss.channel_events.size(); ci > 0u; --ci) {
                if (ss.channel_events[ci - 1u].pos <= p) return ss.channel_events[ci - 1u].state;
            }
            return 0u;
        };
        for (std::size_t pos = win_start; pos < n_tok; ++pos) {
            for (std::uint32_t gram = 2u; gram <= 8u; ++gram) {
                if (pos + gram > n_tok) continue;
                if (st == 3u) {
                    const std::size_t dist = n_tok - (pos + gram);
                    const std::uint32_t end_p = (row_pos > dist) ? (row_pos - static_cast<std::uint32_t>(dist)) : 0u;
                    const std::uint8_t ech = (end_p <= first_pos + 1u) ? tree_channel_at(end_p) : st;
                    if (ech != 0u && ech != 4u) continue;
                }
                const std::uint64_t sig = hash_muse_ngram(&branch_hist[pos], gram);
                DeltaSlotView matches[kDeltaPleMaxAttrCands];
                const std::uint32_t mcnt = probe_sig(sig, matches);
                bool has_active = false;
                for (std::uint32_t mi = 0u; mi < mcnt; ++mi) {
                    if (matches[mi].val_scale != 0.0f) { has_active = true; break; }
                }
                if (!has_active) continue;
                bool done = false;
                for (const auto& ce : ss.completed_ents) {
                    if (ce.sig == sig && ce.pos < row_pos) { done = true; break; }
                }
                if (done) continue;
                bool seen = false;
                for (std::uint32_t ei = 0u; ei < matched_ent_cnt; ++ei) {
                    if (matched_ents[ei] == sig) { seen = true; break; }
                }
                if (!seen && matched_ent_cnt < 8u) {
                    matched_ents[matched_ent_cnt++] = sig;
                }
            }
        }

        bool used_session_cache = false;
        if (matched_ent_cnt == 0u && !ss.recent_ents.empty()) {
            const bool allow_ungated_turn_ent = (st == 3u && last_user_turn_pos > 0u);
            for (std::size_t ri = ss.recent_ents.size(); ri > 0u; --ri) {
                const auto& re = ss.recent_ents[ri - 1u];
                const std::uint64_t rsig = re.sig;
                bool done = false;
                for (const auto& ce : ss.completed_ents) {
                    if (ce.sig == rsig && ce.pos < row_pos) { done = true; break; }
                }
                if (done) continue;
                DeltaSlotView rmatches[kDeltaPleMaxAttrCands];
                const std::uint32_t rmcnt = probe_sig(rsig, rmatches);
                bool has_gated = false;
                bool has_active = false;
                for (std::uint32_t mi = 0u; mi < rmcnt; ++mi) {
                    if (rmatches[mi].val_scale != 0.0f) {
                        has_active = true;
                        if (rmatches[mi].gate_scale > 0.0f) has_gated = true;
                    }
                }
                if ((delta_is_v2_ && gate_dim > 0u && has_gated) ||
                    (allow_ungated_turn_ent && has_active && re.pos >= last_user_turn_pos)) {
                    matched_ents[0] = rsig;
                    matched_ent_cnt = 1u;
                    used_session_cache = has_gated;
                    break;
                }
            }
        }
        if (matched_ent_cnt == 0u) continue;

        bool step_matched = false;
        bool terminal_hit = false;
        std::uint32_t step_hits = 0u;
        const std::uint32_t max_k = static_cast<std::uint32_t>(std::min<std::size_t>(12u, n_tok));
        for (std::uint32_t k = max_k; k >= 1u && !step_matched && !terminal_hit; --k) {
            const std::uint64_t tail_h = hash_muse_ngram(&branch_hist[n_tok - k], k);
            for (std::uint32_t ei = 0u; ei < matched_ent_cnt; ++ei) {
                const std::uint64_t step_sig = splitmix64(matched_ents[ei] ^ tail_h);
                DeltaSlotView smatches[kDeltaPleMaxAttrCands];
                const std::uint32_t smcnt = probe_sig(step_sig, smatches);
                for (std::uint32_t mi = 0u; mi < smcnt; ++mi) {
                    const auto& sentry = smatches[mi];
                    if (sentry.val_scale == 0.0f) {
                        terminal_hit = true;
                        if (er == 0u) {
                            for (std::uint32_t ej = 0u; ej < matched_ent_cnt; ++ej) {
                                ss.completed_ents.push_back(CompletedEnt{matched_ents[ej], row_pos});
                            }
                        }
                        break;
                    }
                    if (step_hits == 0u) {
                        std::memset(row_vec_base, 0, rank * sizeof(float));
                    }
                    for (std::uint32_t r = 0u; r < rank; ++r) {
                        row_vec_base[r] += static_cast<float>(sentry.val_i8[r]) * sentry.val_scale;
                    }
                    ++step_hits;
                    step_matched = true;
                }
                if (terminal_hit) break;
            }
        }
        if (step_matched && !terminal_hit && step_hits > 0u) {
            stats_.l1_hits += 1u;
            const float inv = 1.0f / static_cast<float>(step_hits);
            for (std::uint32_t r = 0u; r < rank; ++r) row_vec_base[r] *= inv;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 1u;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
            hit_mask |= (1u << er);
            continue;
        }
        if (terminal_hit) continue;

        std::uint32_t gated_cands = 0u;
        std::uint32_t uncond_hits = 0u;
        for (std::uint32_t ei = 0u; ei < matched_ent_cnt; ++ei) {
            DeltaSlotView ematches[kDeltaPleMaxAttrCands];
            const std::uint32_t emcnt = probe_sig(matched_ents[ei], ematches);
            for (std::uint32_t mi = 0u; mi < emcnt; ++mi) {
                const auto& entry = ematches[mi];
                if (entry.val_scale == 0.0f) continue;
                if (delta_is_v2_ && gate_dim > 0u && entry.gate_scale > 0.0f && entry.key_i8 != nullptr) {
                    if (gated_cands < kDeltaPleMaxAttrCands) {
                        float* vdst = row_vec_base + static_cast<std::size_t>(gated_cands) * rank;
                        float* kdst = row_key_base + static_cast<std::size_t>(gated_cands) * kDeltaPleMaxGateDim;
                        for (std::uint32_t r = 0u; r < rank; ++r) {
                            vdst[r] = static_cast<float>(entry.val_i8[r]) * entry.val_scale;
                        }
                        for (std::uint32_t g = 0u; g < gate_dim; ++g) {
                            kdst[g] = static_cast<float>(entry.key_i8[g]) * entry.gate_scale;
                        }
                        ++gated_cands;
                    }
                } else if (!used_session_cache) {
                    if (uncond_hits == 0u) {
                        std::memset(row_vec_base, 0, rank * sizeof(float));
                    }
                    for (std::uint32_t r = 0u; r < rank; ++r) {
                        row_vec_base[r] += static_cast<float>(entry.val_i8[r]) * entry.val_scale;
                    }
                    ++uncond_hits;
                }
            }
        }
        if (gated_cands > 0u) {
            stats_.l1_hits += 1u;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = gated_cands;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 1u;
            hit_mask |= (1u << er);
        } else if (uncond_hits > 0u) {
            stats_.l1_hits += 1u;
            const float inv = 1.0f / static_cast<float>(uncond_hits);
            for (std::uint32_t r = 0u; r < rank; ++r) row_vec_base[r] *= inv;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 1u;
            ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
            hit_mask |= (1u << er);
        }
    }
    return hit_mask;
}

bool FrankenPleRuntime::prepare_host_step_for_test(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos,
    std::uint32_t out_row_count,
    std::uint32_t num_requests,
    const std::uint32_t* h_rope_positions,
    bool has_tree_mask,
    bool abstain_triggered,
    std::uint32_t slot,
    const std::int32_t* h_tree_row_parent) {
    if (!fast_active() || h_toks == nullptr || rows == 0u || rows > kMaxVerifyRows ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    ds.staged_valid = false;
    ds.staged_prepared = false;
    if (num_requests > 1u) {
        return false;
    }
    reconcile_last_tree_branch_locked(device_id, slot, first_pos, h_toks[0]);
    std::uint32_t eval_rows = 0u;
    std::uint32_t hit_mask = 0u;
    auto& ss = ds.seq_states[static_cast<std::size_t>(slot % kMaxSeqSlots)];
    if (has_tree_mask && h_tree_row_parent != nullptr && rows > 1u) {
        sync_tokens_for_step_locked(device_id, h_toks, 1u, first_pos, slot);
        ss.last_tree_pos = first_pos;
        ss.last_tree_rows = rows;
        std::memcpy(ss.last_tree_toks.data(), h_toks, rows * sizeof(std::int32_t));
        std::memcpy(ss.last_tree_parent.data(), h_tree_row_parent, rows * sizeof(std::int32_t));
        hit_mask = eval_delta_ple_tree_locked(
            ds, slot, h_toks, h_tree_row_parent, rows, first_pos, eval_rows);
    } else {
        ss.last_tree_rows = 0u;
        const std::uint32_t chain_rows = compute_primary_chain_rows(h_rope_positions, rows, has_tree_mask);
        sync_tokens_for_step_locked(device_id, h_toks, chain_rows, first_pos, slot);
        hit_mask = eval_delta_ple_locked(ds, chain_rows, out_row_count, eval_rows, nullptr);
    }
    const bool l2_enabled = (cfg_.mode != FrankenPleMode::Off && cfg_.alpha != 0.0f &&
                             donor_table_ != nullptr && bridge_.loaded() && d_w_val_ != nullptr);
    const bool needs_l2 = l2_enabled && (!cfg_.abstain_gated || abstain_triggered);
    const bool sem_enabled = (cfg_.semantic_l2_enabled && cfg_.semantic_l2_alpha != 0.0f &&
                              sem_l2_loaded_locked());
    bool needs_sem = false;
    if (sem_enabled) {
        stats_.sem_l2_lookups += 1u;
        if (hit_mask != 0u) {
            stats_.sem_l2_blocked_l1 += 1u;
        } else {
            const auto& ss = ds.seq_states[static_cast<std::size_t>(slot % kMaxSeqSlots)];
            const auto& hist_ref = (ss.tok_history.empty() && slot == 0u) ? muse_tok_history_ : ss.tok_history;
            if (detect_unknown_identifier_locked(hist_ref.data(), hist_ref.size())) {
                stats_.sem_l2_blocked_unknown_entity += 1u;
                record_host_feedback_locked(0u, 3u, ss.seq_len);
            } else {
                needs_sem = true;
            }
        }
    }
    ds.staged_hit_mask = hit_mask;
    ds.staged_eval_rows = eval_rows;
    ds.staged_total_rows = rows;
    ds.staged_needs_l2 = needs_l2;
    ds.staged_needs_sem_l2 = needs_sem;
    ds.staged_prepared = true;
    ds.staged_valid = (needs_l2 || needs_sem || hit_mask != 0u);
    return ds.staged_valid;
}

bool FrankenPleRuntime::prepare_host_batch_step_for_test(
    int device_id,
    const std::int32_t* h_toks,
    const std::uint32_t* h_slots,
    const std::uint32_t* h_positions,
    std::uint32_t rows,
    const std::uint32_t* h_out_slots,
    std::uint32_t out_row_count,
    bool abstain_triggered) {
    if (!fast_active() || h_toks == nullptr || h_positions == nullptr || rows == 0u ||
        rows > kMaxVerifyRows || device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    ds.staged_valid = false;
    ds.staged_prepared = false;
    sync_tokens_for_batch_locked(device_id, h_toks, h_slots, h_positions, rows);
    std::uint32_t eval_rows = 0u;
    const std::uint32_t hit_mask =
        eval_delta_ple_locked(ds, rows, out_row_count, eval_rows, h_out_slots);
    (void)abstain_triggered;
    ds.staged_hit_mask = hit_mask;
    ds.staged_eval_rows = eval_rows;
    ds.staged_total_rows = rows;
    ds.staged_needs_l2 = false;
    ds.staged_needs_sem_l2 = false;
    ds.staged_prepared = true;
    ds.staged_valid = (hit_mask != 0u);
    return ds.staged_valid;
}

bool FrankenPleRuntime::prepare_step_for_mcu(
    int device_id,
    const std::int32_t* dev_token_ids,
    const std::uint32_t* dev_row_positions,
    const std::uint32_t* dev_rope_positions,
    std::uint32_t rows,
    std::uint32_t out_row_count,
    std::uint32_t num_requests,
    bool has_tree_mask,
    bool abstain_triggered,
    hipStream_t stream,
    const std::uint32_t* dev_row_sequence_slots,
    const std::int32_t* dev_tree_row_parent,
    const std::uint32_t* dev_tree_has_mask) {
    if (!fast_active() || dev_token_ids == nullptr || dev_row_positions == nullptr ||
        rows == 0u || rows > kMaxVerifyRows ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return false;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
        clear_staged_step(device_id);
        return false;
    }
    std::int32_t h_toks[kMaxVerifyRows]{};
    std::uint32_t h_pos[kMaxVerifyRows]{};
    std::uint32_t h_slots[kMaxVerifyRows]{};
    std::uint32_t h_rope[kMaxVerifyRows]{};
    std::int32_t h_parent[kMaxVerifyRows]{};
    std::uint32_t h_tree_flag = has_tree_mask ? 1u : 0u;
    const bool copy_slots = (dev_row_sequence_slots != nullptr);
    const bool copy_all_pos = (num_requests > 1u);
    const bool copy_rope = (num_requests <= 1u) && has_tree_mask && dev_rope_positions != nullptr && rows > 1u;
    const bool copy_parent = (num_requests <= 1u) && has_tree_mask && dev_tree_row_parent != nullptr && rows > 1u;
    const bool copy_flag = (num_requests <= 1u) && has_tree_mask && dev_tree_has_mask != nullptr && rows > 1u;
    const std::size_t pos_bytes = (copy_all_pos ? rows : 1u) * sizeof(std::uint32_t);
    const std::size_t slot_bytes = (copy_all_pos ? rows : 1u) * sizeof(std::uint32_t);
    if (hipMemcpyAsync(h_toks, dev_token_ids, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(h_pos, dev_row_positions, pos_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        (copy_slots && hipMemcpyAsync(h_slots, dev_row_sequence_slots, slot_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        (copy_rope && hipMemcpyAsync(h_rope, dev_rope_positions, rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        (copy_parent && hipMemcpyAsync(h_parent, dev_tree_row_parent, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        (copy_flag && hipMemcpyAsync(&h_tree_flag, dev_tree_has_mask, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        hipStreamSynchronize(stream) != hipSuccess) {
        clear_staged_step(device_id);
        return false;
    }
    if (num_requests > 1u) {
        const std::uint32_t out_n = std::min<std::uint32_t>(out_row_count, rows);
        return prepare_host_batch_step_for_test(
            device_id, h_toks, copy_slots ? h_slots : nullptr, h_pos, rows,
            copy_slots ? h_slots : nullptr, out_n, abstain_triggered);
    }
    const bool eff_has_tree = has_tree_mask && (h_tree_flag != 0u);
    return prepare_host_step_for_test(
        device_id, h_toks, rows, h_pos[0], out_row_count, num_requests,
        (eff_has_tree && copy_rope) ? h_rope : nullptr, eff_has_tree, abstain_triggered,
        copy_slots ? h_slots[0] : 0u,
        (eff_has_tree && copy_parent) ? h_parent : nullptr);
}

bool FrankenPleRuntime::has_staged_step(int device_id) const noexcept {
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    return delta_devs_[static_cast<std::size_t>(device_id)].staged_valid;
}

bool FrankenPleRuntime::has_prepared_step(int device_id) const noexcept {
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    return delta_devs_[static_cast<std::size_t>(device_id)].staged_prepared;
}

void FrankenPleRuntime::clear_staged_step(int device_id) noexcept {
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    ds.staged_valid = false;
    ds.staged_prepared = false;
    ds.staged_hit_mask = 0u;
    ds.staged_eval_rows = 0u;
    ds.staged_total_rows = 0u;
    ds.staged_needs_l2 = false;
    ds.staged_needs_sem_l2 = false;
}

bool FrankenPleRuntime::semantic_l2_loaded() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return sem_l2_loaded_locked();
}

std::uint32_t FrankenPleRuntime::semantic_l2_num_entries() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return sem_num_entries_;
}

std::uint32_t FrankenPleRuntime::semantic_l2_num_clusters() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return sem_num_clusters_;
}

std::uint32_t FrankenPleRuntime::semantic_l2_query_dim() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return sem_query_dim_;
}

bool FrankenPleRuntime::contains_unknown_entity_for_test(
    const std::int32_t* toks,
    std::uint32_t count) const {
    std::lock_guard<std::mutex> lk(mu_);
    return detect_unknown_identifier_locked(toks, count);
}

std::vector<FeedbackEntry> FrankenPleRuntime::drain_feedback(int device_id) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<FeedbackEntry> out = std::move(host_feedback_);
    host_feedback_.clear();
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        if (device_id >= 0 && static_cast<int>(d) != device_id) continue;
        auto& ds = delta_devs_[d];
        if (ds.d_feedback_ring == nullptr || ds.d_feedback_head == nullptr) continue;
        auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
        if (!dg.ok()) continue;
        std::uint32_t head = 0u;
        if (hipMemcpy(&head, ds.d_feedback_head, sizeof(head), hipMemcpyDeviceToHost) != hipSuccess || head == 0u) {
            continue;
        }
        const std::uint32_t cnt = std::min<std::uint32_t>(head, kFeedbackRingCap);
        std::vector<FeedbackEntry> tmp(cnt);
        if (hipMemcpy(tmp.data(), ds.d_feedback_ring, cnt * sizeof(FeedbackEntry), hipMemcpyDeviceToHost) == hipSuccess) {
            for (const auto& fe : tmp) {
                if (fe.kind != 0u) out.push_back(fe);
            }
            stats_.feedback_events += cnt;
        }
        const std::uint32_t zero = 0u;
        (void)hipMemcpy(ds.d_feedback_head, &zero, sizeof(zero), hipMemcpyHostToDevice);
    }
    return out;
}

std::uint64_t FrankenPleRuntime::delta_num_slots() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return delta_num_slots_;
}

std::uint32_t FrankenPleRuntime::delta_rank() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return delta_rank_;
}

std::uint32_t FrankenPleRuntime::delta_gate_dim() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return delta_gate_dim_;
}

std::uint32_t FrankenPleRuntime::delta_way_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return delta_way_count_;
}

bool FrankenPleRuntime::delta_is_mmap() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return delta_mmap_ptr_ != nullptr;
}

bool FrankenPleRuntime::shallow_ple_loaded() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_loaded_locked();
}

std::uint32_t FrankenPleRuntime::shallow_ple_inject_layer() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_inject_layer_;
}

std::uint64_t FrankenPleRuntime::shallow_ple_num_slots() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_num_slots_;
}

std::uint32_t FrankenPleRuntime::shallow_ple_dim() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_ple_dim_;
}

bool FrankenPleRuntime::shallow_ple_is_mmap() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return shallow_mmap_ptr_ != nullptr;
}

ShallowPleDeviceView FrankenPleRuntime::prepare_shallow_ple_step(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos,
    hipStream_t stream) {
    ShallowPleDeviceView view{};
    if (!shallow_ple_active() || h_toks == nullptr || rows == 0u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return view;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.shallow_ple_enabled || !shallow_loaded_locked()) return view;
    const float eff_alpha = (cfg_.shallow_ple_alpha > 0.0f) ? cfg_.shallow_ple_alpha : shallow_default_alpha_;
    if (eff_alpha == 0.0f) return view;
    if (!ensure_shallow_device_locked(device_id, rows).ok()) return view;
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    compute_shallow_e_conv_locked(ds, h_toks, rows, first_pos);
    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return view;
    const std::size_t bytes = static_cast<std::size_t>(rows) * shallow_ple_dim_ * sizeof(bf16_t);
    if (hipMemcpyAsync(ds.d_shallow_e_conv, ds.h_shallow_e_conv.data(), bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        return view;
    }
    stats_.shallow_ple_injections += rows;
    view.e_conv = ds.d_shallow_e_conv;
    view.w_val = ds.d_shallow_w_val;
    view.w_key = ds.d_shallow_w_key;
    view.w_q = ds.d_shallow_w_q;
    view.ple_dim = shallow_ple_dim_;
    view.gate_dim = shallow_gate_dim_;
    view.inject_layer = shallow_inject_layer_;
    view.alpha = eff_alpha;
    view.gate_scale = shallow_gate_scale_;
    view.gate_bias = shallow_gate_bias_;
    return view;
}

ShallowPleDeviceView FrankenPleRuntime::prepare_shallow_ple_for_mcu(
    int device_id,
    const std::int32_t* dev_token_ids,
    const std::uint32_t* dev_row_positions,
    std::uint32_t rows,
    std::uint32_t num_requests,
    hipStream_t stream) {
    ShallowPleDeviceView empty{};
    if (!shallow_ple_active() || dev_token_ids == nullptr || dev_row_positions == nullptr ||
        rows == 0u || rows > kMaxVerifyRows || num_requests > 1u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return empty;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
        return empty;
    }
    std::int32_t h_toks[kMaxVerifyRows]{};
    std::uint32_t first_pos = 0u;
    if (hipMemcpyAsync(h_toks, dev_token_ids, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&first_pos, dev_row_positions, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return empty;
    }
    return prepare_shallow_ple_step(device_id, h_toks, rows, first_pos, stream);
}

Status FrankenPleRuntime::apply_shallow_ple_direct(
    bf16_t* hidden_device,
    std::uint32_t rows,
    int device_id,
    const std::int32_t* dev_token_ids,
    const std::uint32_t* dev_row_positions,
    std::uint32_t num_requests,
    hipStream_t stream) {
    if (!shallow_ple_active() || hidden_device == nullptr || dev_token_ids == nullptr ||
        dev_row_positions == nullptr || rows == 0u || num_requests > 1u) {
        return Status::make_ok();
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
        return Status::make_ok();
    }
    std::vector<std::int32_t> h_toks(rows, 0);
    std::uint32_t first_pos = 0u;
    if (hipMemcpyAsync(h_toks.data(), dev_token_ids, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&first_pos, dev_row_positions, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("shallow_ple d2h", hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    const ShallowPleDeviceView spv =
        prepare_shallow_ple_step(device_id, h_toks.data(), rows, first_pos, stream);
    if (spv.e_conv == nullptr || spv.w_val == nullptr || spv.alpha == 0.0f) {
        return Status::make_ok();
    }
    auto dg = gpu::ScopedDevice::create(device_id);
    if (!dg.ok()) return dg.status();
    muse_shallow_ple_direct_kernel<<<dim3(rows), dim3(256u), 0u, stream>>>(
        hidden_device,
        spv.e_conv,
        spv.w_val,
        spv.w_key,
        spv.w_q,
        spv.ple_dim,
        spv.gate_dim,
        spv.alpha,
        spv.gate_scale,
        spv.gate_bias);
    const hipError_t ke = hipGetLastError();
    if (ke != hipSuccess) {
        return Status::hip_error("shallow_ple direct kernel", hipGetErrorString(ke), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status FrankenPleRuntime::apply_readout_injection(
    bf16_t* hidden_device,
    std::uint32_t rows,
    bool abstain_triggered,
    int device_id,
    hipStream_t stream,
    std::uint32_t out_row_count,
    const std::uint32_t* out_slots,
    std::uint32_t num_requests) {
    if (!fast_active() || hidden_device == nullptr || rows == 0u) return Status::make_ok();
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::make_ok();
    }
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint32_t last_row = rows - 1u;
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    const bool use_prepared = ds.staged_prepared;
    const bool use_staged = ds.staged_valid;
    const std::uint32_t staged_mask = ds.staged_hit_mask;
    const std::uint32_t staged_eval = ds.staged_eval_rows;
    const std::uint32_t staged_total = ds.staged_total_rows;
    const bool staged_l2 = ds.staged_needs_l2;
    const bool staged_sem = ds.staged_needs_sem_l2;
    ds.staged_valid = false;
    ds.staged_prepared = false;
    ds.staged_hit_mask = 0u;
    ds.staged_eval_rows = 0u;
    ds.staged_total_rows = 0u;
    ds.staged_needs_l2 = false;
    ds.staged_needs_sem_l2 = false;
    if (use_prepared && !use_staged) {
        return Status::make_ok();
    }

    if ((!use_staged || staged_l2) && num_requests <= 1u &&
        cfg_.mode != FrankenPleMode::Off && cfg_.alpha != 0.0f &&
        donor_table_ != nullptr && bridge_.loaded() && d_w_val_ != nullptr) {
        if (cfg_.abstain_gated && !abstain_triggered) {
            stats_.l2_skipped += 1u;
        } else {
            std::int32_t tail3[3];
            bridge_.resolve_qwen4_tail3(tail3);
            std::vector<std::int32_t> prefix{tail3[0], tail3[1]};
            const std::int32_t cur_tok = tail3[2];
            const std::uint32_t hc = donor_table_->head_count();
            std::vector<std::uint64_t> row_ids(hc, 0u);
            Status rs = donor_table_->fill_row_ids_into(
                prefix, std::span<const std::int32_t>(&cur_tok, 1u), row_ids);
            if (!rs.ok()) return rs;

            const auto& offs = donor_table_->head_offsets();
            const auto& sizes = donor_table_->head_vocab_sizes();
            const bool is_ngram_local = (donor_table_->format() == ::shelf::qwen4::PleTable::TableFormat::Ngram);
            h_ple_stage_.fill(bf16_t{0u});
            const std::uint32_t rw = donor_table_->row_width();
            for (std::uint32_t h = 0u; h < hc; ++h) {
                const std::uint64_t base = static_cast<std::uint64_t>(offs[h]);
                const std::uint64_t sz = static_cast<std::uint64_t>(sizes[h]);
                std::uint64_t local = is_ngram_local ? row_ids[h] : (row_ids[h] - base);
                if (cfg_.mode == FrankenPleMode::ShuffledHash && sz > 0u) {
                    local = splitmix64(local ^ cfg_.shuffle_seed ^ (static_cast<std::uint64_t>(h) * 0x9E37ULL)) % sz;
                }
                const std::uint64_t global_row = base + local;
                auto dec = donor_table_->decode_row(global_row, true);
                if (!dec.ok()) return dec.status();
                const auto& vals = dec.value();
                const std::uint32_t base_col = h * rw;
                for (std::uint32_t j = 0u; j < rw && base_col + j < kFrankenPleDim; ++j) {
                    h_ple_stage_[base_col + j] = f32_to_bf16_ple(vals[j]);
                }
            }

            auto dg = gpu::ScopedDevice::create(device_id);
            if (!dg.ok()) return dg.status();
            hipError_t err = hipMemcpyAsync(
                d_ple_in_, h_ple_stage_.data(), kFrankenPleDim * sizeof(bf16_t),
                hipMemcpyHostToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("franken_ple h2d", hipGetErrorString(err), __FILE__, __LINE__);
            }
            muse_franken_ple_inject_kernel<<<dim3(1u), dim3(256u), 0u, stream>>>(
                hidden_device, d_ple_in_, d_w_val_, d_b_val_,
                d_gate_u_, d_gate_v_, gate_bias_, has_gate_ ? 1 : 0,
                cfg_.alpha, last_row);
            stats_.l2_injections += 1u;
        }
    }

    std::uint32_t l1_hit_mask_applied = 0u;
    if (cfg_.delta_ple_enabled && cfg_.delta_ple_alpha != 0.0f && delta_loaded_locked()) {
        Status dst = ensure_delta_device_locked(device_id);
        if (!dst.ok()) return dst;
        if (ds.d_delta_w_out != nullptr && ds.d_delta_vec != nullptr) {
            std::uint32_t eval_rows = 0u;
            std::uint32_t hit_mask = 0u;
            if (use_staged) {
                eval_rows = std::min(staged_eval, rows);
                hit_mask = staged_mask;
            } else {
                hit_mask = eval_delta_ple_locked(ds, rows, out_row_count, eval_rows, out_slots);
            }
            l1_hit_mask_applied = hit_mask;
            if (hit_mask != 0u && eval_rows > 0u) {
                auto dg = gpu::ScopedDevice::create(device_id);
                if (!dg.ok()) return dg.status();
                const std::uint32_t rank = delta_rank_;
                const std::uint32_t gate_dim = delta_gate_dim_;
                const std::size_t vec_bytes =
                    static_cast<std::size_t>(eval_rows) * kDeltaPleMaxAttrCands * rank * sizeof(float);
                const hipError_t err = hipMemcpyAsync(
                    ds.d_delta_vec,
                    ds.h_delta_stage.data(),
                    vec_bytes,
                    hipMemcpyHostToDevice,
                    stream);
                if (err != hipSuccess) {
                    return Status::hip_error("delta_ple h2d", hipGetErrorString(err), __FILE__, __LINE__);
                }
                bool any_gated = false;
                for (std::uint32_t er = 0u; er < eval_rows; ++er) {
                    if ((hit_mask & (1u << er)) != 0u &&
                        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] != 0u) {
                        any_gated = true;
                        break;
                    }
                }
                if (any_gated && gate_dim > 0u && ds.d_delta_key != nullptr) {
                    const std::size_t key_bytes =
                        static_cast<std::size_t>(eval_rows) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim * sizeof(float);
                    const hipError_t kerr = hipMemcpyAsync(
                        ds.d_delta_key,
                        ds.h_delta_key_stage.data(),
                        key_bytes,
                        hipMemcpyHostToDevice,
                        stream);
                    if (kerr != hipSuccess) {
                        return Status::hip_error("delta_ple key h2d", hipGetErrorString(kerr), __FILE__, __LINE__);
                    }
                }
                const bool tree_prefix_layout = use_staged && staged_total > eval_rows;
                for (std::uint32_t er = 0u; er < eval_rows; ++er) {
                    if ((hit_mask & (1u << er)) == 0u) continue;
                    const std::uint32_t cand_cnt = ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u];
                    const std::uint32_t gated = ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u];
                    if (cand_cnt == 0u) continue;
                    const std::uint32_t target_row = tree_prefix_layout
                        ? er
                        : ((rows >= eval_rows) ? (rows - eval_rows + er) : last_row);
                    const float* d_slot_vec =
                        ds.d_delta_vec + static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * rank;
                    const float* d_slot_key =
                        (gated != 0u && ds.d_delta_key != nullptr)
                            ? (ds.d_delta_key + static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim)
                            : nullptr;
                    muse_delta_ple_add_kernel<<<dim3(1u), dim3(256u), 0u, stream>>>(
                        hidden_device,
                        d_slot_vec,
                        d_slot_key,
                        ds.d_delta_w_out,
                        ds.d_delta_w_gate,
                        rank,
                        gate_dim,
                        cand_cnt,
                        gated,
                        delta_gate_tau_,
                        cfg_.delta_ple_alpha,
                        target_row);
                }
            }
        }
    }

    if (num_requests <= 1u &&
        cfg_.semantic_l2_enabled && cfg_.semantic_l2_alpha != 0.0f && sem_l2_loaded_locked()) {
        const std::uint32_t sem_slot = (out_slots != nullptr) ? out_slots[0] : ds.active_slot;
        const auto& sem_ss = ds.seq_states[static_cast<std::size_t>(sem_slot % kMaxSeqSlots)];
        const auto& hist_ref = (sem_ss.tok_history.empty() && sem_slot == 0u) ? muse_tok_history_ : sem_ss.tok_history;
        bool run_sem = false;
        if (use_staged) {
            run_sem = staged_sem && (l1_hit_mask_applied == 0u);
        } else {
            stats_.sem_l2_lookups += 1u;
            if (l1_hit_mask_applied != 0u) {
                stats_.sem_l2_blocked_l1 += 1u;
            } else {
                if (detect_unknown_identifier_locked(hist_ref.data(), hist_ref.size())) {
                    stats_.sem_l2_blocked_unknown_entity += 1u;
                    record_host_feedback_locked(0u, 3u, sem_ss.seq_len);
                } else {
                    run_sem = true;
                }
            }
        }
        if (run_sem) {
            Status sst = ensure_sem_l2_device_locked(device_id);
            if (!sst.ok()) return sst;
            if (ds.d_sem_w_q != nullptr && ds.d_sem_w_out != nullptr && ds.d_sem_state != nullptr) {
                auto dg = gpu::ScopedDevice::create(device_id);
                if (!dg.ok()) return dg.status();
                const std::uint32_t sem_eval_rows =
                    std::max<std::uint32_t>(1u, std::min<std::uint32_t>({out_row_count, rows, kMaxVerifyRows}));
                const float eff_tau_sim = (cfg_.semantic_l2_tau_sim > 0.0f) ? cfg_.semantic_l2_tau_sim : sem_tau_sim_;
                const float eff_tau_margin = (cfg_.semantic_l2_tau_margin > 0.0f) ? cfg_.semantic_l2_tau_margin : sem_tau_margin_;
                for (std::uint32_t er = 0u; er < sem_eval_rows; ++er) {
                    const std::uint32_t back = (sem_eval_rows - 1u) - er;
                    const std::int32_t last_tok =
                        (hist_ref.size() > back) ? hist_ref[hist_ref.size() - 1u - back] : -1;
                    const std::uint32_t rpos = (sem_ss.seq_len > back) ? (sem_ss.seq_len - back) : 0u;
                    const std::uint32_t target_row =
                        (rows >= sem_eval_rows) ? (rows - sem_eval_rows + er) : last_row;
                    const std::uint32_t do_reset =
                        (ds.sem_reset_pending ? 1u : 0u) | ((er == 0u) ? 2u : 0u);
                    ds.sem_reset_pending = false;
                    muse_l2_semantic_inject_kernel<<<dim3(1u), dim3(256u), 0u, stream>>>(
                        hidden_device,
                        ds.d_sem_w_q,
                        ds.d_sem_w_out,
                        ds.d_sem_centroids_i8,
                        ds.d_sem_centroids_sc,
                        ds.d_sem_cluster_offsets,
                        ds.d_sem_keys_i8,
                        ds.d_sem_keys_sc,
                        ds.d_sem_num_steps,
                        ds.d_sem_step_toks,
                        ds.d_sem_vals_i8,
                        ds.d_sem_vals_sc,
                        ds.d_sem_state,
                        ds.d_feedback_ring,
                        ds.d_feedback_head,
                        sem_query_dim_,
                        sem_rank_,
                        sem_num_clusters_,
                        sem_num_entries_,
                        sem_max_steps_,
                        eff_tau_sim,
                        eff_tau_margin,
                        cfg_.semantic_l2_alpha,
                        last_tok,
                        rpos,
                        do_reset,
                        target_row);
                    stats_.sem_l2_dispatches += 1u;
                }
            }
        }
    }

    return Status::make_ok();
}

Status FrankenPleRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    hipError_t first = hipSuccess;
    auto free_p = [&](auto*& p) {
        if (p != nullptr) {
            const hipError_t e = hipFree(p);
            if (first == hipSuccess && e != hipSuccess) first = e;
            p = nullptr;
        }
    };
    if (device_id_ >= 0) {
        auto dg = gpu::ScopedDevice::create(device_id_);
        (void)dg;
        free_p(d_w_val_);
        free_p(d_b_val_);
        free_p(d_gate_u_);
        free_p(d_gate_v_);
        free_p(d_ple_in_);
    }
    for (std::size_t d = 0u; d < kMaxDevices; ++d) {
        auto& ds = delta_devs_[d];
        if (ds.d_delta_w_out != nullptr || ds.d_delta_w_gate != nullptr ||
            ds.d_delta_vec != nullptr || ds.d_delta_key != nullptr ||
            ds.d_delta_meta != nullptr || ds.d_mip2_presence != nullptr ||
            ds.d_sem_w_q != nullptr || ds.d_sem_state != nullptr ||
            ds.d_shallow_w_val != nullptr || ds.d_mip1_pool != nullptr) {
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            (void)dg;
            free_p(ds.d_delta_w_out);
            free_p(ds.d_delta_w_gate);
            free_p(ds.d_delta_vec);
            free_p(ds.d_delta_key);
            free_p(ds.d_delta_meta);
            free_p(ds.d_mip2_presence);
            free_sem_l2_device_locked(ds, first);
            free_shallow_device_locked(ds, first);
        }
        ds.d_delta_w_out_elems = 0u;
        ds.d_delta_w_gate_elems = 0u;
        for (auto& ss : ds.seq_states) {
            ss.tok_history.clear();
            ss.completed_ents.clear();
            ss.recent_ents.clear();
            ss.channel_events.clear();
            ss.seq_len = 0u;
            ss.last_tree_pos = 0u;
            ss.last_tree_rows = 0u;
        }
        ds.active_slot = 0u;
        ds.shallow_tok_hist.clear();
        ds.shallow_conv_ring.clear();
        ds.shallow_seq_len = 0u;
        ds.sem_reset_pending = true;
    }
    close_delta_mmap_locked();
    close_sem_mmap_locked();
    close_shallow_mmap_locked();
    donor_table_.reset();
    host_delta_slots_.clear();
    host_delta_w_out_.clear();
    host_delta_w_gate_.clear();
    host_mip2_presence_.fill(0u);
    host_sem_w_q_.clear();
    host_sem_w_out_.clear();
    host_sem_centroids_i8_.clear();
    host_sem_centroids_sc_.clear();
    host_sem_cluster_offsets_.clear();
    host_sem_keys_i8_.clear();
    host_sem_keys_sc_.clear();
    host_sem_num_steps_.clear();
    host_sem_step_toks_.clear();
    host_sem_vals_i8_.clear();
    host_sem_vals_sc_.clear();
    host_feedback_.clear();
    host_shallow_w_val_.clear();
    host_shallow_w_key_.clear();
    host_shallow_w_q_.clear();
    host_shallow_conv_w_.clear();
    shallow_num_slots_ = 0u;
    shallow_ple_dim_ = 0u;
    shallow_num_heads_ = 0u;
    shallow_head_dim_ = 0u;
    shallow_gate_dim_ = 0u;
    shallow_conv_width_ = 0u;
    shallow_slot_stride_ = 0u;
    shallow_active_flag_.store(false, std::memory_order_release);
    vocab_blob_.clear();
    vocab_offsets_.clear();
    vocab_is_special_.clear();
    vocab_loaded_ = false;
    sem_query_dim_ = 0u;
    sem_rank_ = 0u;
    sem_num_clusters_ = 0u;
    sem_num_entries_ = 0u;
    sem_max_steps_ = 0u;
    delta_num_slots_ = 0u;
    delta_rank_ = kDeltaPleRank;
    delta_gate_dim_ = 0u;
    delta_way_count_ = 1u;
    delta_slot_stride_ = 0u;
    delta_is_v2_ = false;
    muse_tok_history_.clear();
    device_id_ = -1;
    active_flag_.store(false, std::memory_order_release);
    if (first != hipSuccess) {
        return Status::hip_error("franken_ple shutdown", hipGetErrorString(first), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

FrankenPleRuntime& global_muse_franken_ple() {
    static FrankenPleRuntime instance;
    return instance;
}

}
