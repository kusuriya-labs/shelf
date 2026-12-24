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

void FrankenPleRuntime::close_delta_mmap_locked() noexcept {
    if (delta_mmap_ptr_ != nullptr && delta_mmap_size_ > 0u) {
        (void)::munmap(delta_mmap_ptr_, delta_mmap_size_);
    }
    delta_mmap_ptr_ = nullptr;
    delta_mmap_size_ = 0u;
    delta_table_bytes_ = nullptr;
}

void FrankenPleRuntime::update_active_locked() {
    const bool l2_ok = (cfg_.mode != FrankenPleMode::Off && cfg_.alpha != 0.0f &&
                        donor_table_ != nullptr && bridge_.loaded() && d_w_val_ != nullptr);
    const bool l1_ok = (cfg_.delta_ple_enabled && cfg_.delta_ple_alpha != 0.0f &&
                        delta_loaded_locked());
    active_flag_.store(l2_ok || l1_ok, std::memory_order_release);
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
    if (ok) {
        ok = ok && (hipMemcpy(ds.d_delta_w_out, host_delta_w_out_.data(),
                              need_w_elems * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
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
        cfg_.delta_ple_alpha = hdr.default_alpha;
        for (std::size_t d = 0u; d < kMaxDevices; ++d) {
            auto& ds = delta_devs_[d];
            ds.completed_ents.clear();
            ds.recent_ents.clear();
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
        ds.completed_ents.clear();
        ds.recent_ents.clear();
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
        ds.tok_history.clear();
        ds.completed_ents.clear();
        ds.recent_ents.clear();
        ds.seq_len = 0u;
        ds.staged_valid = false;
        ds.staged_prepared = false;
        ds.staged_hit_mask = 0u;
        ds.staged_eval_rows = 0u;
        ds.staged_total_rows = 0u;
        ds.staged_needs_l2 = false;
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

void FrankenPleRuntime::seed_prompt_tokens(const std::int32_t* toks, std::uint32_t count) {
    if (toks == nullptr || count == 0u) return;
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint32_t keep = std::min<std::uint32_t>(count, 128u);
    const std::uint32_t start = count - keep;
    bridge_.reset();
    muse_tok_history_.assign(toks + start, toks + count);
    for (std::uint32_t i = start; i < count; ++i) {
        bridge_.push_muse_token(toks[i]);
    }
    auto scan_recent_ents = [&](const std::int32_t* ptr_toks, std::uint32_t n_toks, std::uint32_t base_pos, std::vector<RecentEnt>& out_recent) {
        if (!delta_is_v2_ || delta_gate_dim_ == 0u || delta_table_bytes_ == nullptr ||
            delta_num_slots_ == 0u || ptr_toks == nullptr || n_toks < 2u) {
            return;
        }
        const std::uint32_t way_count = std::max<std::uint32_t>(1u, delta_way_count_);
        const std::uint64_t n_buckets = std::max<std::uint64_t>(1u, delta_num_slots_ / way_count);
        const std::uint32_t scan_start = (n_toks > 2048u) ? (n_toks - 2048u) : 0u;
        for (std::uint32_t pos = scan_start; pos < n_toks; ++pos) {
            for (std::uint32_t gram = 2u; gram <= 8u; ++gram) {
                if (pos + gram > n_toks) continue;
                const std::uint64_t sig = hash_muse_ngram(&ptr_toks[pos], gram);
                const std::uint64_t base = (sig % n_buckets) * way_count;
                bool has_gated = false;
                for (std::uint32_t w = 0u; w < way_count; ++w) {
                    const std::uint8_t* ptr =
                        delta_table_bytes_ + static_cast<std::size_t>(base + w) * delta_slot_stride_;
                    std::uint64_t ks = 0u;
                    float vs = 0.0f;
                    float gs = 0.0f;
                    std::memcpy(&ks, ptr, sizeof(std::uint64_t));
                    if (ks != sig) continue;
                    std::memcpy(&vs, ptr + 8u, sizeof(float));
                    std::memcpy(&gs, ptr + 12u, sizeof(float));
                    if (vs != 0.0f && gs > 0.0f) {
                        has_gated = true;
                        break;
                    }
                }
                if (!has_gated) continue;
                const std::uint32_t end_pos = base_pos + pos + gram;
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
    };
    std::vector<RecentEnt> seeded_recent;
    scan_recent_ents(toks, count, 0u, seeded_recent);
    for (auto& ds : delta_devs_) {
        ds.tok_history.assign(toks + start, toks + count);
        ds.completed_ents.clear();
        ds.recent_ents = seeded_recent;
        ds.seq_len = count;
        ds.staged_valid = false;
        ds.staged_prepared = false;
        ds.staged_hit_mask = 0u;
        ds.staged_eval_rows = 0u;
        ds.staged_total_rows = 0u;
        ds.staged_needs_l2 = false;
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
    std::uint32_t first_pos) {
    auto& ds = delta_devs_[static_cast<std::size_t>(device_id)];
    ds.staged_valid = false;
    ds.staged_prepared = false;
    if (first_pos == 0u) {
        ds.tok_history.clear();
        ds.completed_ents.clear();
        ds.recent_ents.clear();
        ds.seq_len = 0u;
        if (device_id == device_id_ || device_id_ < 0) {
            bridge_.reset();
        }
    } else if (first_pos < ds.seq_len) {
        const std::uint32_t back = ds.seq_len - first_pos;
        if (back >= ds.tok_history.size()) {
            ds.tok_history.clear();
        } else {
            ds.tok_history.resize(ds.tok_history.size() - back);
        }
        ds.seq_len = first_pos;
        std::size_t keep = 0u;
        for (std::size_t i = 0u; i < ds.completed_ents.size(); ++i) {
            if (ds.completed_ents[i].pos < first_pos) {
                ds.completed_ents[keep++] = ds.completed_ents[i];
            }
        }
        ds.completed_ents.resize(keep);
        std::size_t rkeep = 0u;
        for (std::size_t i = 0u; i < ds.recent_ents.size(); ++i) {
            if (ds.recent_ents[i].pos < first_pos) {
                ds.recent_ents[rkeep++] = ds.recent_ents[i];
            }
        }
        ds.recent_ents.resize(rkeep);
    } else if (first_pos > ds.seq_len + 1u) {
        ds.completed_ents.clear();
    }
    if (rows > 1u && delta_is_v2_ && delta_gate_dim_ > 0u &&
        delta_table_bytes_ != nullptr && delta_num_slots_ > 0u) {
        const std::uint32_t way_count = std::max<std::uint32_t>(1u, delta_way_count_);
        const std::uint64_t n_buckets = std::max<std::uint64_t>(1u, delta_num_slots_ / way_count);
        const std::uint32_t scan_start = (rows > 2048u) ? (rows - 2048u) : 0u;
        for (std::uint32_t pos = scan_start; pos < rows; ++pos) {
            for (std::uint32_t gram = 2u; gram <= 8u; ++gram) {
                if (pos + gram > rows) continue;
                const std::uint64_t sig = hash_muse_ngram(&h_toks[pos], gram);
                const std::uint64_t base = (sig % n_buckets) * way_count;
                bool has_gated = false;
                for (std::uint32_t w = 0u; w < way_count; ++w) {
                    const std::uint8_t* ptr =
                        delta_table_bytes_ + static_cast<std::size_t>(base + w) * delta_slot_stride_;
                    std::uint64_t ks = 0u;
                    float vs = 0.0f;
                    float gs = 0.0f;
                    std::memcpy(&ks, ptr, sizeof(std::uint64_t));
                    if (ks != sig) continue;
                    std::memcpy(&vs, ptr + 8u, sizeof(float));
                    std::memcpy(&gs, ptr + 12u, sizeof(float));
                    if (vs != 0.0f && gs > 0.0f) {
                        has_gated = true;
                        break;
                    }
                }
                if (!has_gated) continue;
                const std::uint32_t end_pos = first_pos + pos + gram;
                for (auto it = ds.recent_ents.begin(); it != ds.recent_ents.end(); ++it) {
                    if (it->sig == sig) {
                        ds.recent_ents.erase(it);
                        break;
                    }
                }
                if (ds.recent_ents.size() >= kDeltaPleRecentEntCap) {
                    ds.recent_ents.erase(ds.recent_ents.begin());
                }
                ds.recent_ents.push_back(RecentEnt{sig, end_pos});
            }
        }
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        ds.tok_history.push_back(h_toks[r]);
        if (device_id == device_id_ || device_id_ < 0) {
            bridge_.push_muse_token(h_toks[r]);
        }
    }
    if (ds.tok_history.size() > 128u) {
        ds.tok_history.erase(ds.tok_history.begin(), ds.tok_history.end() - 128u);
    }
    ds.seq_len = first_pos + rows;
}

void FrankenPleRuntime::sync_tokens_for_step(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos) {
    if (h_toks == nullptr || rows == 0u ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    sync_tokens_for_step_locked(device_id, h_toks, rows, first_pos);
}

std::uint32_t FrankenPleRuntime::eval_delta_ple_locked(
    DeltaDeviceState& ds,
    std::uint32_t rows,
    std::uint32_t out_row_count,
    std::uint32_t& out_eval_rows) {
    out_eval_rows = 0u;
    if (!cfg_.delta_ple_enabled || cfg_.delta_ple_alpha == 0.0f || !delta_loaded_locked()) {
        return 0u;
    }
    const auto& hist = ds.tok_history.empty() ? muse_tok_history_ : ds.tok_history;
    if (hist.size() < 2u || rows == 0u) {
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

    const std::size_t total_tok = hist.size();
    std::uint32_t hit_mask = 0u;
    for (std::uint32_t er = 0u; er < eval_rows; ++er) {
        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 0u] = 0u;
        ds.h_delta_meta[static_cast<std::size_t>(er) * 2u + 1u] = 0u;
        float* row_vec_base = ds.h_delta_stage.data() +
            static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * rank;
        float* row_key_base = ds.h_delta_key_stage.data() +
            static_cast<std::size_t>(er) * kDeltaPleMaxAttrCands * kDeltaPleMaxGateDim;
        const std::uint32_t back = (eval_rows - 1u) - er;
        if (back >= total_tok) continue;
        const std::size_t n_tok = total_tok - back;
        if (n_tok < 2u) continue;
        const std::uint32_t row_pos = (ds.seq_len > back) ? (ds.seq_len - back) : static_cast<std::uint32_t>(n_tok);
        stats_.l1_lookups += 1u;
        const std::size_t win_start = (n_tok > 32u) ? (n_tok - 32u) : 0u;

        std::uint64_t matched_ents[8]{};
        std::uint32_t matched_ent_cnt = 0u;
        for (std::size_t pos = win_start; pos < n_tok; ++pos) {
            for (std::uint32_t gram = 2u; gram <= 8u; ++gram) {
                if (pos + gram > n_tok) continue;
                const std::uint64_t sig = hash_muse_ngram(&hist[pos], gram);
                DeltaSlotView matches[kDeltaPleMaxAttrCands];
                const std::uint32_t mcnt = probe_sig(sig, matches);
                bool has_active = false;
                for (std::uint32_t mi = 0u; mi < mcnt; ++mi) {
                    if (matches[mi].val_scale != 0.0f) { has_active = true; break; }
                }
                if (has_active) {
                    bool done = false;
                    for (const auto& ce : ds.completed_ents) {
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
                    for (auto& re : ds.recent_ents) {
                        if (re.sig == sig) {
                            re.pos = row_pos;
                            in_rec = true;
                            break;
                        }
                    }
                    if (!in_rec) {
                        if (ds.recent_ents.size() >= kDeltaPleRecentEntCap) {
                            ds.recent_ents.erase(ds.recent_ents.begin());
                        }
                        ds.recent_ents.push_back(RecentEnt{sig, row_pos});
                    }
                }
            }
        }

        bool used_session_cache = false;
        if (matched_ent_cnt == 0u && delta_is_v2_ && gate_dim > 0u && !ds.recent_ents.empty()) {
            for (std::size_t ri = ds.recent_ents.size(); ri > 0u; --ri) {
                const std::uint64_t rsig = ds.recent_ents[ri - 1u].sig;
                bool done = false;
                for (const auto& ce : ds.completed_ents) {
                    if (ce.sig == rsig && ce.pos < row_pos) { done = true; break; }
                }
                if (done) continue;
                DeltaSlotView rmatches[kDeltaPleMaxAttrCands];
                const std::uint32_t rmcnt = probe_sig(rsig, rmatches);
                bool has_gated = false;
                for (std::uint32_t mi = 0u; mi < rmcnt; ++mi) {
                    if (rmatches[mi].val_scale != 0.0f && rmatches[mi].gate_scale > 0.0f) {
                        has_gated = true;
                        break;
                    }
                }
                if (has_gated) {
                    matched_ents[0] = rsig;
                    matched_ent_cnt = 1u;
                    used_session_cache = true;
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
                            ds.completed_ents.push_back(CompletedEnt{matched_ents[ej], row_pos});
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

bool FrankenPleRuntime::prepare_host_step_for_test(
    int device_id,
    const std::int32_t* h_toks,
    std::uint32_t rows,
    std::uint32_t first_pos,
    std::uint32_t out_row_count,
    std::uint32_t num_requests,
    const std::uint32_t* h_rope_positions,
    bool has_tree_mask,
    bool abstain_triggered) {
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
    const std::uint32_t chain_rows = compute_primary_chain_rows(h_rope_positions, rows, has_tree_mask);
    sync_tokens_for_step_locked(device_id, h_toks, chain_rows, first_pos);
    std::uint32_t eval_rows = 0u;
    const std::uint32_t hit_mask = eval_delta_ple_locked(ds, chain_rows, out_row_count, eval_rows);
    const bool l2_enabled = (cfg_.mode != FrankenPleMode::Off && cfg_.alpha != 0.0f &&
                             donor_table_ != nullptr && bridge_.loaded() && d_w_val_ != nullptr);
    const bool needs_l2 = l2_enabled && (!cfg_.abstain_gated || abstain_triggered);
    ds.staged_hit_mask = hit_mask;
    ds.staged_eval_rows = eval_rows;
    ds.staged_total_rows = rows;
    ds.staged_needs_l2 = needs_l2;
    ds.staged_prepared = true;
    ds.staged_valid = (needs_l2 || hit_mask != 0u);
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
    hipStream_t stream) {
    if (!fast_active() || dev_token_ids == nullptr || dev_row_positions == nullptr ||
        rows == 0u || rows > kMaxVerifyRows ||
        device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return false;
    }
    if (num_requests > 1u) {
        clear_staged_step(device_id);
        return false;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (stream != nullptr && hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
        clear_staged_step(device_id);
        return false;
    }
    std::int32_t h_toks[kMaxVerifyRows]{};
    std::uint32_t first_pos = 1u;
    std::uint32_t h_rope[kMaxVerifyRows]{};
    const bool copy_rope = has_tree_mask && dev_rope_positions != nullptr && rows > 1u;
    if (hipMemcpyAsync(h_toks, dev_token_ids, rows * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(&first_pos, dev_row_positions, sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        (copy_rope && hipMemcpyAsync(h_rope, dev_rope_positions, rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        hipStreamSynchronize(stream) != hipSuccess) {
        clear_staged_step(device_id);
        return false;
    }
    return prepare_host_step_for_test(
        device_id, h_toks, rows, first_pos, out_row_count, num_requests,
        copy_rope ? h_rope : nullptr, has_tree_mask, abstain_triggered);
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

Status FrankenPleRuntime::apply_readout_injection(
    bf16_t* hidden_device,
    std::uint32_t rows,
    bool abstain_triggered,
    int device_id,
    hipStream_t stream,
    std::uint32_t out_row_count) {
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
    ds.staged_valid = false;
    ds.staged_prepared = false;
    ds.staged_hit_mask = 0u;
    ds.staged_eval_rows = 0u;
    ds.staged_total_rows = 0u;
    ds.staged_needs_l2 = false;
    if (use_prepared && !use_staged) {
        return Status::make_ok();
    }

    if ((!use_staged || staged_l2) &&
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
                hit_mask = eval_delta_ple_locked(ds, rows, out_row_count, eval_rows);
            }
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
            ds.d_delta_vec != nullptr || ds.d_delta_key != nullptr || ds.d_delta_meta != nullptr) {
            auto dg = gpu::ScopedDevice::create(static_cast<int>(d));
            (void)dg;
            free_p(ds.d_delta_w_out);
            free_p(ds.d_delta_w_gate);
            free_p(ds.d_delta_vec);
            free_p(ds.d_delta_key);
            free_p(ds.d_delta_meta);
        }
        ds.d_delta_w_out_elems = 0u;
        ds.d_delta_w_gate_elems = 0u;
        ds.tok_history.clear();
        ds.completed_ents.clear();
        ds.recent_ents.clear();
        ds.seq_len = 0u;
    }
    close_delta_mmap_locked();
    donor_table_.reset();
    host_delta_slots_.clear();
    host_delta_w_out_.clear();
    host_delta_w_gate_.clear();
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
