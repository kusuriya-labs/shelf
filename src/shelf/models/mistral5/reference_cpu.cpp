#include <shelf/models/mistral5/reference_cpu.h>

#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/mxfp4/mxfp4.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace shelf::mistral5::cpu_ref {
namespace {

float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

std::vector<float> decode_host_vec(const HostVector& v) {
    std::vector<float> out(v.length, 0.0f);
    if (v.dtype == io::SType::F32) {
        std::memcpy(out.data(), v.bytes.data(), static_cast<std::size_t>(v.length) * sizeof(float));
    } else {
        const auto* p = reinterpret_cast<const std::uint16_t*>(v.bytes.data());
        for (std::uint32_t i = 0u; i < v.length; ++i) {
            out[i] = bf16_bits_to_f32(p[i]);
        }
    }
    return out;
}

std::vector<float> decode_host_mat(const HostMatrix& m) {
    if (m.format == MatrixStorageFormat::Exl3Int8) {
        std::vector<float> out;
        (void)dequantize_exl3_matrix_cpu(m, out);
        return out;
    }
    const std::size_t n = static_cast<std::size_t>(m.rows) * m.cols;
    std::vector<float> out(n, 0.0f);
    if (m.format == MatrixStorageFormat::Int8W32) {
        const std::uint32_t scale_cols = m.cols / 32u;
        for (std::uint32_t r = 0u; r < m.rows; ++r) {
            for (std::uint32_t c = 0u; c < m.cols; ++c) {
                const float sc = quantization::exl3::f32_from_f16_bits(
                    m.int8_scales[static_cast<std::size_t>(r) * scale_cols + (c >> 5u)]);
                out[static_cast<std::size_t>(r) * m.cols + c] =
                    static_cast<float>(m.int8_codes[static_cast<std::size_t>(r) * m.cols + c]) * sc;
            }
        }
        return out;
    }
    if (m.dtype == io::SType::F32) {
        std::memcpy(out.data(), m.bytes.data(), n * sizeof(float));
    } else {
        const auto* p = reinterpret_cast<const std::uint16_t*>(m.bytes.data());
        for (std::size_t i = 0u; i < n; ++i) {
            out[i] = bf16_bits_to_f32(p[i]);
        }
    }
    return out;
}

bool decode_exl3_inner_q(
    const std::uint16_t* trellis,
    bool nmajor,
    std::uint32_t k_pad,
    std::uint32_t n_pad,
    std::uint32_t rate_x2,
    const std::vector<quantization::exl3::RateBlock>* row_blocks,
    std::vector<std::int8_t>& out_q) {
    if (trellis == nullptr || k_pad == 0u || n_pad == 0u || (k_pad % 128u) != 0u || (n_pad % 128u) != 0u) {
        return false;
    }
    out_q.assign(static_cast<std::size_t>(n_pad) * k_pad, 0);
    if (row_blocks != nullptr && !row_blocks->empty()) {
        return quantization::exl3::exl3_decode_int8_row_blocks(
            trellis, k_pad, n_pad, row_blocks->data(), row_blocks->size(),
            row_blocks->back().word_offset, out_q.data(), 1u);
    }
    if (!quantization::exl3::exl3_valid_rate_x2(rate_x2)) return false;
    const std::uint64_t kt = k_pad / 16u;
    const std::uint64_t nt = n_pad / 16u;
    if (!nmajor) {
        return quantization::exl3::exl3_decode_int8_rate_x2(trellis, kt, nt, rate_x2, out_q.data(), 1u);
    }
    // Transpose N-major [nt][kt][words] back to canonical K-major [kt][nt][words] for single-source decode.
    const std::uint32_t words = 8u * rate_x2;
    std::vector<std::uint16_t> kmajor(static_cast<std::size_t>(kt) * nt * words);
    const std::size_t tile_bytes = static_cast<std::size_t>(words) * sizeof(std::uint16_t);
    for (std::uint64_t c = 0u; c < nt; ++c) {
        for (std::uint64_t a = 0u; a < kt; ++a) {
            std::memcpy(
                kmajor.data() + (a * nt + c) * words,
                trellis + (c * kt + a) * words,
                tile_bytes);
        }
    }
    return quantization::exl3::exl3_decode_int8_rate_x2(kmajor.data(), kt, nt, rate_x2, out_q.data(), 1u);
}

void apply_exl3_hadamard_to_weight(
    const std::int8_t* q,
    const std::uint16_t* suh,
    const std::uint16_t* svh,
    std::uint32_t n_pad,
    std::uint32_t k_pad,
    std::uint32_t n_out,
    std::uint32_t k_in,
    std::vector<float>& out) {
    // W_orig = diag(svh) * H128_N * (q * S_FIX) * H128_K * diag(suh)
    std::vector<float> tmp(static_cast<std::size_t>(n_pad) * k_pad, 0.0f);
    for (std::size_t i = 0u; i < tmp.size(); ++i) {
        tmp[i] = static_cast<float>(q[i]) * quantization::exl3::kExl3Int8GridStep;
    }
    std::vector<float> suh_f(k_pad, 0.0f);
    std::vector<float> svh_f(n_pad, 0.0f);
    for (std::uint32_t c = 0u; c < k_pad; ++c) suh_f[c] = quantization::exl3::f32_from_f16_bits(suh[c]);
    for (std::uint32_t r = 0u; r < n_pad; ++r) svh_f[r] = quantization::exl3::f32_from_f16_bits(svh[r]);

    // Row-wise H128_K then * suh
    for (std::uint32_t r = 0u; r < n_pad; ++r) {
        float* row = tmp.data() + static_cast<std::size_t>(r) * k_pad;
        for (std::uint32_t g = 0u; g < k_pad; g += 128u) {
            fwht128_cpu(row + g);
        }
        for (std::uint32_t c = 0u; c < k_pad; ++c) {
            row[c] *= suh_f[c];
        }
    }
    // Col-wise H128_N then * svh
    std::vector<float> col_buf(128u, 0.0f);
    for (std::uint32_t c = 0u; c < k_in; ++c) {
        for (std::uint32_t g = 0u; g < n_pad; g += 128u) {
            for (std::uint32_t i = 0u; i < 128u; ++i) {
                col_buf[i] = tmp[static_cast<std::size_t>(g + i) * k_pad + c];
            }
            fwht128_cpu(col_buf.data());
            for (std::uint32_t i = 0u; i < 128u; ++i) {
                tmp[static_cast<std::size_t>(g + i) * k_pad + c] = col_buf[i] * svh_f[g + i];
            }
        }
    }
    out.resize(static_cast<std::size_t>(n_out) * k_in);
    for (std::uint32_t r = 0u; r < n_out; ++r) {
        std::memcpy(
            out.data() + static_cast<std::size_t>(r) * k_in,
            tmp.data() + static_cast<std::size_t>(r) * k_pad,
            static_cast<std::size_t>(k_in) * sizeof(float));
    }
}

void matmul_f32(
    const float* x,
    const float* w,
    float* y,
    std::uint32_t rows,
    std::uint32_t out_features,
    std::uint32_t in_features,
    bool bf16_out) {
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * in_features;
        float* yr = y + static_cast<std::size_t>(r) * out_features;
        for (std::uint32_t o = 0u; o < out_features; ++o) {
            const float* wo = w + static_cast<std::size_t>(o) * in_features;
            float acc = 0.0f;
            for (std::uint32_t k = 0u; k < in_features; ++k) {
                acc += xr[k] * wo[k];
            }
            yr[o] = bf16_out ? bf16_roundtrip(acc) : acc;
        }
    }
}

void rmsnorm_cpu(
    const float* x,
    const float* w,
    float* y,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps) {
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        float* yr = y + static_cast<std::size_t>(r) * dim;
        float sq = 0.0f;
        for (std::uint32_t d = 0u; d < dim; ++d) sq += xr[d] * xr[d];
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(dim) + eps);
        for (std::uint32_t d = 0u; d < dim; ++d) {
            yr[d] = bf16_roundtrip(xr[d] * inv * w[d]);
        }
    }
}

void layernorm_cpu(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps) {
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * dim;
        float* yr = y + static_cast<std::size_t>(r) * dim;
        float sum = 0.0f;
        for (std::uint32_t d = 0u; d < dim; ++d) sum += xr[d];
        const float mean = sum / static_cast<float>(dim);
        float var = 0.0f;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            const float diff = xr[d] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(var / static_cast<float>(dim) + eps);
        for (std::uint32_t d = 0u; d < dim; ++d) {
            yr[d] = bf16_roundtrip((xr[d] - mean) * inv * w[d] + b[d]);
        }
    }
}

void causal_conv1d_silu_cpu(
    const float* input,
    const float* weight,
    std::vector<float>& state,
    float* output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size) {
    const std::uint32_t hist = kernel_size > 1u ? (kernel_size - 1u) : 0u;
    for (std::uint32_t c = 0u; c < channels; ++c) {
        const float* wc = weight + static_cast<std::size_t>(c) * kernel_size;
        float* st = hist > 0u ? (state.data() + static_cast<std::size_t>(c) * hist) : nullptr;
        for (std::uint32_t t = 0u; t < rows; ++t) {
            const float x = input[static_cast<std::size_t>(t) * channels + c];
            float y = wc[kernel_size - 1u] * x;
            for (std::uint32_t j = 0u; j < hist; ++j) {
                y += wc[j] * st[j];
            }
            output[static_cast<std::size_t>(t) * channels + c] = bf16_roundtrip(silu_f32(y));
            if (hist > 0u) {
                for (std::uint32_t j = 0u; j + 1u < hist; ++j) st[j] = st[j + 1u];
                st[hist - 1u] = x;
            }
        }
    }
}

void dequant_expert_matrix(
    const Mxfp4ExpertPlaneHost& plane,
    std::uint32_t expert_id,
    std::vector<float>& out) {
    const std::uint32_t N = plane.out_features;
    const std::uint32_t K = plane.in_features;
    out.assign(static_cast<std::size_t>(N) * K, 0.0f);
    if (!plane.canonical_codes.empty() && !plane.canonical_scales.empty()) {
        const std::size_t c_stride = static_cast<std::size_t>(N) * (K / 2u);
        const std::size_t s_stride = static_cast<std::size_t>(N) * (K / 32u);
        quantization::mxfp4::dequantize_mxfp4_matrix(
            plane.canonical_codes.data() + static_cast<std::size_t>(expert_id) * c_stride,
            plane.canonical_scales.data() + static_cast<std::size_t>(expert_id) * s_stride,
            N, K, out.data());
        return;
    }
    const auto& nat = plane.native;
    const std::uint64_t c_stride = quantization::mxfp4::mxfp4_native_codes_batch_stride_bytes(
        static_cast<std::uint32_t>(nat.rows), static_cast<std::uint32_t>(nat.padded_k));
    const std::uint64_t s_stride = quantization::mxfp4::mxfp4_native_scale_batch_stride_bytes(
        static_cast<std::uint32_t>(nat.rows), static_cast<std::uint32_t>(nat.padded_k));
    const std::uint8_t* ec = nat.codes.data() + static_cast<std::uint64_t>(expert_id) * c_stride;
    const std::uint8_t* es = nat.scales.data() + static_cast<std::uint64_t>(expert_id) * s_stride;
    const std::uint32_t k_blocks = static_cast<std::uint32_t>(nat.padded_k / 32u);
    for (std::uint32_t n = 0u; n < N; ++n) {
        const std::uint32_t nt = n >> 4u;
        const std::uint32_t ol = n & 15u;
        for (std::uint32_t kb = 0u; kb < k_blocks; ++kb) {
            const float sc = quantization::mxfp4::e8m0_decode_f32(
                es[static_cast<std::size_t>(n) * nat.scale_row_stride_bytes + kb]);
            const std::size_t blk =
                (static_cast<std::size_t>(nt) * k_blocks + kb) * 256u + ol * 16u;
            for (std::uint32_t b = 0u; b < 16u; ++b) {
                const std::uint8_t byte = ec[blk + b];
                const std::uint32_t k0 = kb * 32u + b;
                const std::uint32_t k1 = kb * 32u + 16u + b;
                if (k0 < K) out[static_cast<std::size_t>(n) * K + k0] =
                    quantization::mxfp4::e2m1_decode_f32(byte & 0xfu) * sc;
                if (k1 < K) out[static_cast<std::size_t>(n) * K + k1] =
                    quantization::mxfp4::e2m1_decode_f32(byte >> 4u) * sc;
            }
        }
    }
}

float fp8_e4m3_quant_dequant_group(float x, float scale) noexcept {
    if (scale <= 0.0f) return 0.0f;
    float q = std::clamp(x / scale, -448.0f, 448.0f);
    const float sign = q < 0.0f ? -1.0f : 1.0f;
    const float ax = std::fabs(q);
    if (ax == 0.0f) return 0.0f;
    int exp_u = 0;
    const float mant = std::frexp(ax, &exp_u);
    const int e_unb = exp_u - 1;
    if (e_unb < -6) {
        const float stepped = std::nearbyint(ax * 512.0f) / 512.0f;
        return sign * stepped * scale;
    }
    const float m_scaled = std::nearbyint((mant * 2.0f - 1.0f) * 8.0f) / 8.0f;
    return sign * std::ldexp(1.0f + m_scaled, e_unb) * scale;
}

void simulate_fp8_kv_row(std::vector<float>& vec, std::size_t offset, std::uint32_t head_dim) {
    for (std::uint32_t g = 0u; g < head_dim; g += 128u) {
        const std::uint32_t end = std::min(head_dim, g + 128u);
        float amax = 0.0f;
        for (std::uint32_t d = g; d < end; ++d) {
            amax = std::max(amax, std::fabs(vec[offset + d]));
        }
        float sc = 0.0f;
        if (amax > 0.0f) {
            const float raw = amax / 448.0f;
            std::uint32_t bits = 0u;
            std::memcpy(&bits, &raw, sizeof(float));
            const std::uint32_t rounded = (bits + 0x7fffffu) & 0x7f800000u;
            std::memcpy(&sc, &rounded, sizeof(float));
        }
        for (std::uint32_t d = g; d < end; ++d) {
            vec[offset + d] = fp8_e4m3_quant_dequant_group(vec[offset + d], sc);
        }
    }
}

void all_reduce_rank_buffers(std::vector<std::vector<float>>& bufs) {
    if (bufs.size() <= 1u) return;
    const std::size_t n = bufs[0].size();
    for (std::size_t i = 0u; i < n; ++i) {
        float sum = 0.0f;
        for (std::size_t r = 0u; r < bufs.size(); ++r) {
            sum += bufs[r][i];
        }
        const float rounded = bf16_roundtrip(sum);
        for (std::size_t r = 0u; r < bufs.size(); ++r) {
            bufs[r][i] = rounded;
        }
    }
}

}

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::uint16_t f32_to_bf16_bits(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(float));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16u) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16u);
}

float bf16_roundtrip(float x) noexcept {
    return bf16_bits_to_f32(f32_to_bf16_bits(x));
}

void fwht128_cpu(float* v) noexcept {
    for (std::uint32_t h = 1u; h < 128u; h <<= 1u) {
        for (std::uint32_t i = 0u; i < 128u; i += (h << 1u)) {
            for (std::uint32_t j = i; j < i + h; ++j) {
                const float a = v[j];
                const float b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (std::uint32_t i = 0u; i < 128u; ++i) {
        v[i] *= kInvSqrt128;
    }
}

bool dequantize_exl3_matrix_cpu(
    const HostMatrix& mat,
    std::vector<float>& out) {
    if (mat.format != MatrixStorageFormat::Exl3Int8) return false;
    std::vector<std::int8_t> q;
    const bool has_rb = !mat.exl3_row_blocks.empty();
    if (!decode_exl3_inner_q(
            mat.exl3_trellis.data(), !has_rb,
            mat.exl3_padded_cols, mat.exl3_padded_rows,
            mat.exl3_rate_x2(), has_rb ? &mat.exl3_row_blocks : nullptr, q)) {
        return false;
    }
    apply_exl3_hadamard_to_weight(
        q.data(), mat.exl3_suh.data(), mat.exl3_svh.data(),
        mat.exl3_padded_rows, mat.exl3_padded_cols, mat.rows, mat.cols, out);
    return true;
}

bool dequantize_exl3_expert_matrix_cpu(
    const Exl3ExpertPlaneHost& plane,
    std::uint32_t expert_id,
    std::vector<float>& out) {
    if (expert_id >= plane.num_experts) return false;
    std::uint32_t rate_x2 = plane.rate_x2();
    const std::uint16_t* t_ptr = nullptr;
    if (!plane.expert_rates.empty()) {
        rate_x2 = plane.expert_rates[expert_id].rate_x2;
        t_ptr = plane.trellis.data() + plane.expert_rates[expert_id].word_offset * 2u;
    } else {
        t_ptr = plane.trellis.data() +
                static_cast<std::size_t>(expert_id) * (plane.trellis_batch_stride_bytes / sizeof(std::uint16_t));
    }
    const std::uint16_t* suh_ptr = plane.suh.data() + static_cast<std::size_t>(expert_id) * plane.padded_in;
    const std::uint16_t* svh_ptr = plane.svh.data() + static_cast<std::size_t>(expert_id) * plane.padded_out;
    std::vector<std::int8_t> q;
    if (!decode_exl3_inner_q(t_ptr, false, plane.padded_in, plane.padded_out, rate_x2, nullptr, q)) {
        return false;
    }
    apply_exl3_hadamard_to_weight(
        q.data(), suh_ptr, svh_ptr,
        plane.padded_out, plane.padded_in, plane.out_features, plane.in_features, out);
    return true;
}

bool exl3_linear_cpu(
    const HostMatrix& mat,
    const float* input,
    float* output,
    std::uint32_t rows,
    bool bf16_out) {
    if (mat.format != MatrixStorageFormat::Exl3Int8 || input == nullptr || output == nullptr) {
        return false;
    }
    const std::uint32_t k_pad = mat.exl3_padded_cols;
    const std::uint32_t n_pad = mat.exl3_padded_rows;
    std::vector<std::int8_t> q;
    const bool has_rb = !mat.exl3_row_blocks.empty();
    if (!decode_exl3_inner_q(
            mat.exl3_trellis.data(), !has_rb,
            k_pad, n_pad, mat.exl3_rate_x2(), has_rb ? &mat.exl3_row_blocks : nullptr, q)) {
        return false;
    }
    std::vector<float> suh_f(k_pad, 0.0f);
    std::vector<float> svh_f(n_pad, 0.0f);
    for (std::uint32_t c = 0u; c < k_pad; ++c) suh_f[c] = quantization::exl3::f32_from_f16_bits(mat.exl3_suh[c]);
    for (std::uint32_t r = 0u; r < n_pad; ++r) svh_f[r] = quantization::exl3::f32_from_f16_bits(mat.exl3_svh[r]);

    std::vector<float> xh(k_pad, 0.0f);
    std::vector<float> yh(n_pad, 0.0f);
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float* xr = input + static_cast<std::size_t>(r) * mat.cols;
        std::fill(xh.begin(), xh.end(), 0.0f);
        for (std::uint32_t c = 0u; c < mat.cols; ++c) xh[c] = xr[c] * suh_f[c];
        for (std::uint32_t g = 0u; g < k_pad; g += 128u) fwht128_cpu(xh.data() + g);

        for (std::uint32_t o = 0u; o < n_pad; ++o) {
            const std::int8_t* qo = q.data() + static_cast<std::size_t>(o) * k_pad;
            float acc = 0.0f;
            for (std::uint32_t c = 0u; c < k_pad; ++c) {
                acc += xh[c] * (static_cast<float>(qo[c]) * quantization::exl3::kExl3Int8GridStep);
            }
            yh[o] = acc;
        }
        for (std::uint32_t g = 0u; g < n_pad; g += 128u) fwht128_cpu(yh.data() + g);
        float* yr = output + static_cast<std::size_t>(r) * mat.rows;
        for (std::uint32_t o = 0u; o < mat.rows; ++o) {
            const float v = yh[o] * svh_f[o];
            yr[o] = bf16_out ? bf16_roundtrip(v) : v;
        }
    }
    return true;
}

void wide_residual_read_rms(
    const float* residual_streams,
    const float* read_logit,
    const float* norm_weight,
    float* output,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps) {
    std::vector<float> factors(num_streams, 0.0f);
    for (std::uint32_t s = 0u; s < num_streams; ++s) {
        factors[s] = sigmoid_f32(read_logit[s]);
    }
    std::vector<float> mixed(dim, 0.0f);
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float* row_s = residual_streams + static_cast<std::size_t>(r) * num_streams * dim;
        float sq = 0.0f;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            float m = 0.0f;
            for (std::uint32_t s = 0u; s < num_streams; ++s) {
                m += factors[s] * row_s[static_cast<std::size_t>(s) * dim + d];
            }
            const float x = bf16_roundtrip(m);
            mixed[d] = x;
            sq += x * x;
        }
        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(dim) + eps);
        float* dst = output + static_cast<std::size_t>(r) * dim;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            dst[d] = bf16_roundtrip(mixed[d] * inv * norm_weight[d]);
        }
    }
}

void wide_residual_write(
    float* residual_streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams) {
    std::vector<float> w(num_streams, 0.0f);
    std::vector<float> ret(num_streams, 0.0f);
    for (std::uint32_t s = 0u; s < num_streams; ++s) {
        w[s] = 2.0f * sigmoid_f32(write_logit[s]);
        ret[s] = 1.0f - max_forget * sigmoid_f32(-retention_logit[s]);
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        float* row_s = residual_streams + static_cast<std::size_t>(r) * num_streams * dim;
        const float* u = update + static_cast<std::size_t>(r) * dim;
        const float* eu = extra_update ? (extra_update + static_cast<std::size_t>(r) * dim) : nullptr;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            const float upd = eu ? bf16_roundtrip(u[d] + eu[d]) : u[d];
            for (std::uint32_t s = 0u; s < num_streams; ++s) {
                const std::size_t idx = static_cast<std::size_t>(s) * dim + d;
                row_s[idx] = row_s[idx] * ret[s] + upd * w[s];
            }
        }
    }
}

void clamped_squared_relu(
    const float* input,
    float* output,
    std::size_t n,
    float clamp_scale) {
    const float inv = 1.0f / clamp_scale;
    for (std::size_t i = 0u; i < n; ++i) {
        const float c = clamp_scale * std::tanh(input[i] * inv);
        const float r = c > 0.0f ? c : 0.0f;
        output[i] = bf16_roundtrip(r * r);
    }
}

void router_sigmoid_topk(
    const float* router_logits,
    const float* router_biases,
    std::int32_t* topk_ids,
    float* topk_weights,
    std::uint32_t rows,
    std::uint32_t num_experts,
    std::uint32_t topk,
    float routed_scale,
    RouterBiasSpace bias_space) {
    std::vector<std::pair<float, std::int32_t>> keys(num_experts);
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const float* lrow = router_logits + static_cast<std::size_t>(r) * num_experts;
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
            const float l = lrow[e];
            const float b = router_biases ? router_biases[e] : 0.0f;
            const float key = (bias_space == RouterBiasSpace::Logit) ? (l + b) : (sigmoid_f32(l) + b);
            keys[e] = {std::isnan(key) ? std::numeric_limits<float>::infinity() : key, static_cast<std::int32_t>(e)};
        }
        std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        float sum = 0.0f;
        for (std::uint32_t k = 0u; k < topk; ++k) {
            const std::int32_t eid = keys[k].second;
            topk_ids[static_cast<std::size_t>(r) * topk + k] = eid;
            const float w = sigmoid_f32(lrow[eid]);
            topk_weights[static_cast<std::size_t>(r) * topk + k] = w;
            sum += w;
        }
        const float scale = routed_scale / (sum > 0.0f ? sum : 1.0f);
        for (std::uint32_t k = 0u; k < topk; ++k) {
            topk_weights[static_cast<std::size_t>(r) * topk + k] *= scale;
        }
    }
}

void gdp_recurrence_step(
    const float* q,
    const float* k,
    const float* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    float* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder) {
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(qk_head_dim));
    const float l2_eps = 1e-6f;
    std::vector<float> k_hat(qk_head_dim, 0.0f);
    std::vector<float> q_hat(qk_head_dim, 0.0f);

    for (std::uint32_t t = 0u; t < rows; ++t) {
        for (std::uint32_t h = 0u; h < num_heads; ++h) {
            float* sh = ssm_state + static_cast<std::size_t>(h) * v_head_dim * qk_head_dim;
            const float decay = std::exp(log_decay[static_cast<std::size_t>(t) * num_heads + h]);
            for (std::size_t i = 0u; i < static_cast<std::size_t>(v_head_dim) * qk_head_dim; ++i) {
                sh[i] *= decay;
            }

            const std::size_t k_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder * qk_head_dim;
            const std::size_t v_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder * v_head_dim;
            const std::size_t b_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder;

            for (std::uint32_t u = 0u; u < num_householder; ++u) {
                const float* ku = k + k_base + static_cast<std::size_t>(u) * qk_head_dim;
                float ksq = 0.0f;
                for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) ksq += ku[ki] * ku[ki];
                const float knorm = 1.0f / std::sqrt(ksq + l2_eps);
                for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) k_hat[ki] = ku[ki] * knorm;

                const float* vu = v + v_base + static_cast<std::size_t>(u) * v_head_dim;
                const float bu = beta[b_base + u];
                for (std::uint32_t vi = 0u; vi < v_head_dim; ++vi) {
                    float* s_row = sh + static_cast<std::size_t>(vi) * qk_head_dim;
                    float sk = 0.0f;
                    for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) sk += s_row[ki] * k_hat[ki];
                    const float delta = bu * (vu[vi] - sk);
                    for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) s_row[ki] += delta * k_hat[ki];
                }
            }

            const float* qh = q + (static_cast<std::size_t>(t) * num_heads + h) * qk_head_dim;
            float qsq = 0.0f;
            for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) qsq += qh[ki] * qh[ki];
            const float qnorm = (1.0f / std::sqrt(qsq + l2_eps)) * q_scale;
            for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) q_hat[ki] = qh[ki] * qnorm;

            float* oh = output + (static_cast<std::size_t>(t) * num_heads + h) * v_head_dim;
            for (std::uint32_t vi = 0u; vi < v_head_dim; ++vi) {
                const float* s_row = sh + static_cast<std::size_t>(vi) * qk_head_dim;
                float acc = 0.0f;
                for (std::uint32_t ki = 0u; ki < qk_head_dim; ++ki) acc += s_row[ki] * q_hat[ki];
                oh[vi] = bf16_roundtrip(acc);
            }
        }
    }
}

void dsa_scores_and_topk(
    const float* q,
    const float* weights,
    const float* k_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t topk,
    std::vector<float>& out_scores,
    std::vector<std::int32_t>& out_topk_indices,
    std::vector<std::uint32_t>& out_topk_counts) {
    const std::uint32_t total_len = base_pos + rows;
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(n_heads * head_dim));
    out_scores.assign(static_cast<std::size_t>(rows) * total_len, -std::numeric_limits<float>::infinity());
    out_topk_indices.assign(static_cast<std::size_t>(rows) * topk, -1);
    out_topk_counts.assign(rows, 0u);

    for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::uint32_t valid_len = base_pos + r + 1u;
        std::vector<std::pair<float, std::int32_t>> cand;
        cand.reserve(valid_len);
        for (std::uint32_t j = 0u; j < valid_len; ++j) {
            const float* kj = k_cache + static_cast<std::size_t>(j) * head_dim;
            float sc = 0.0f;
            for (std::uint32_t h = 0u; h < n_heads; ++h) {
                const float* qh = q + (static_cast<std::size_t>(r) * n_heads + h) * head_dim;
                float dot = 0.0f;
                for (std::uint32_t d = 0u; d < head_dim; ++d) dot += qh[d] * kj[d];
                const float rel = dot > 0.0f ? dot : 0.0f;
                sc += (weights[static_cast<std::size_t>(r) * n_heads + h] * w_scale) * rel;
            }
            out_scores[static_cast<std::size_t>(r) * total_len + j] = sc;
            cand.emplace_back(sc, static_cast<std::int32_t>(j));
        }
        const std::uint32_t cnt = std::min(valid_len, topk);
        out_topk_counts[r] = cnt;
        if (valid_len <= topk) {
            for (std::uint32_t j = 0u; j < cnt; ++j) {
                out_topk_indices[static_cast<std::size_t>(r) * topk + j] = static_cast<std::int32_t>(j);
            }
        } else {
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (std::uint32_t m = 0u; m < cnt; ++m) {
                out_topk_indices[static_cast<std::size_t>(r) * topk + m] = cand[m].second;
            }
        }
    }
}

Result<std::vector<float>> forward_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    std::span<const std::int32_t> token_ids,
    bool simulate_fp8_kv) {
    if (ranks.empty() || token_ids.empty()) {
        return Status::invalid_argument("mistral5 cpu_ref: empty ranks or tokens", __FILE__, __LINE__);
    }
    const std::size_t tp_size = ranks.size();
    const Mistral5Config& cfg = ranks[0].config;
    const std::uint32_t rows = static_cast<std::uint32_t>(token_ids.size());
    const std::uint32_t D = cfg.dim;
    const std::uint32_t S = cfg.num_streams();

    std::vector<float> tok_emb = decode_host_mat(ranks[0].tok_embeddings);
    std::vector<std::vector<float>> residual_streams(
        tp_size, std::vector<float>(static_cast<std::size_t>(rows) * S * D, 0.0f));
    for (std::uint32_t t = 0u; t < rows; ++t) {
        const std::int32_t tid = token_ids[t];
        if (tid < 0 || static_cast<std::uint32_t>(tid) >= cfg.vocab_size) {
            return Status::invalid_argument("mistral5 cpu_ref: token out of range", __FILE__, __LINE__);
        }
        for (std::size_t r = 0u; r < tp_size; ++r) {
            for (std::uint32_t s = 0u; s < S; ++s) {
                std::memcpy(
                    residual_streams[r].data() + (static_cast<std::size_t>(t) * S + s) * D,
                    tok_emb.data() + static_cast<std::size_t>(tid) * D,
                    D * sizeof(float));
            }
        }
    }

    for (std::size_t bi = 0u; bi < cfg.blocks.size(); ++bi) {
        const BlockSpec& spec = cfg.blocks[bi];
        std::vector<std::vector<float>> shortcut_in(tp_size);
        if (spec.ffn == FfnKind::LatentShortcutMoE) {
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& m = ranks[r].blocks[bi].moe;
                auto rl = decode_host_vec(m.shortcut_reader_logit);
                auto pn = decode_host_vec(m.shortcut_pre_norm);
                shortcut_in[r].resize(static_cast<std::size_t>(rows) * D);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), pn.data(),
                    shortcut_in[r].data(), rows, D, S, cfg.norm_eps);
            }
        }

        if (spec.mixer == MixerKind::Gdp) {
            std::vector<std::vector<float>> mixer_out(
                tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& g = ranks[r].blocks[bi].gdp;
                const auto& tp = ranks[r].tp;
                auto rl = decode_host_vec(g.connection.read_logit);
                auto an = decode_host_vec(g.attention_norm);
                std::vector<float> min_in(static_cast<std::size_t>(rows) * D);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), an.data(),
                    min_in.data(), rows, D, S, cfg.norm_eps);

                const std::uint32_t q_dim = tp.local_gdp_qk_heads * cfg.gdp.qk_head_dim;
                const std::uint32_t k_dim = q_dim * cfg.gdp.num_householder;
                const std::uint32_t o_dim = tp.local_gdp_v_heads * cfg.gdp.v_head_dim;
                const std::uint32_t v_dim = o_dim * cfg.gdp.num_householder;
                const std::uint32_t nh = cfg.gdp.num_householder;

                std::vector<float> q(rows * q_dim), k(rows * k_dim), v(rows * v_dim);
                std::vector<float> gate(rows * o_dim);
                std::vector<float> d_log(rows * tp.local_gdp_v_heads);
                std::vector<float> b_log(rows * tp.local_gdp_v_heads * nh);

                matmul_f32(min_in.data(), decode_host_mat(g.wq).data(), q.data(), rows, q_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.wk).data(), k.data(), rows, k_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.wv).data(), v.data(), rows, v_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.wo_gate).data(), gate.data(), rows, o_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.w_decay).data(), d_log.data(), rows, tp.local_gdp_v_heads, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.w_beta).data(), b_log.data(), rows, tp.local_gdp_v_heads * nh, D, true);

                const std::uint32_t hist = cfg.gdp.conv_kernel_size > 1u ? (cfg.gdp.conv_kernel_size - 1u) : 1u;
                std::vector<float> q_st(q_dim * hist, 0.0f), k_st(k_dim * hist, 0.0f), v_st(v_dim * hist, 0.0f);
                std::vector<float> qc(rows * q_dim), kc(rows * k_dim), vc(rows * v_dim);
                causal_conv1d_silu_cpu(q.data(), decode_host_mat(g.q_conv1d).data(), q_st, qc.data(), rows, q_dim, cfg.gdp.conv_kernel_size);
                causal_conv1d_silu_cpu(k.data(), decode_host_mat(g.k_conv1d).data(), k_st, kc.data(), rows, k_dim, cfg.gdp.conv_kernel_size);
                causal_conv1d_silu_cpu(v.data(), decode_host_mat(g.v_conv1d).data(), v_st, vc.data(), rows, v_dim, cfg.gdp.conv_kernel_size);

                auto al = decode_host_vec(g.a_log);
                auto db = decode_host_vec(g.dt_bias);
                std::vector<float> log_dec(rows * tp.local_gdp_v_heads, 0.0f);
                std::vector<float> beta(rows * tp.local_gdp_v_heads * nh, 0.0f);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    for (std::uint32_t h = 0u; h < tp.local_gdp_v_heads; ++h) {
                        const float x = d_log[t * tp.local_gdp_v_heads + h] + db[h];
                        const float sp = x <= 20.0f ? std::log(1.0f + std::exp(x)) : x;
                        float ld = -std::exp(al[h]) * sp;
                        if (cfg.gdp.decay_lower_bound.has_value() && ld < *cfg.gdp.decay_lower_bound) {
                            ld = *cfg.gdp.decay_lower_bound;
                        }
                        log_dec[t * tp.local_gdp_v_heads + h] = ld;
                        for (std::uint32_t u = 0u; u < nh; ++u) {
                            const std::size_t bi_idx = (static_cast<std::size_t>(t) * tp.local_gdp_v_heads + h) * nh + u;
                            beta[bi_idx] = sigmoid_f32(b_log[bi_idx]);
                        }
                    }
                }

                std::vector<float> ssm(static_cast<std::size_t>(tp.local_gdp_v_heads) * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim, 0.0f);
                std::vector<float> rec_out(rows * o_dim, 0.0f);
                gdp_recurrence_step(
                    qc.data(), kc.data(), vc.data(), log_dec.data(), beta.data(),
                    ssm.data(), rec_out.data(), rows, tp.local_gdp_v_heads,
                    cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim, nh);

                auto on_w = decode_host_vec(g.o_norm);
                std::vector<float> norm_out(rows * o_dim, 0.0f);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    for (std::uint32_t h = 0u; h < tp.local_gdp_v_heads; ++h) {
                        const std::size_t base = (static_cast<std::size_t>(t) * tp.local_gdp_v_heads + h) * cfg.gdp.v_head_dim;
                        float sq = 0.0f;
                        for (std::uint32_t d = 0u; d < cfg.gdp.v_head_dim; ++d) {
                            const float z = rec_out[base + d] * silu_f32(gate[base + d]);
                            sq += z * z;
                        }
                        const float inv = 1.0f / std::sqrt(sq / static_cast<float>(cfg.gdp.v_head_dim) + cfg.norm_eps);
                        for (std::uint32_t d = 0u; d < cfg.gdp.v_head_dim; ++d) {
                            const float z = rec_out[base + d] * silu_f32(gate[base + d]);
                            norm_out[base + d] = bf16_roundtrip(z * inv * on_w[h * cfg.gdp.v_head_dim + d]);
                        }
                    }
                }

                matmul_f32(norm_out.data(), decode_host_mat(g.wo).data(), mixer_out[r].data(), rows, D, o_dim, true);
            }
            all_reduce_rank_buffers(mixer_out);
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& g = ranks[r].blocks[bi].gdp;
                auto wl = decode_host_vec(g.connection.write_logit);
                auto retl = decode_host_vec(g.connection.retention_logit);
                wide_residual_write(
                    residual_streams[r].data(), mixer_out[r].data(), nullptr,
                    wl.data(), retl.data(), cfg.wide_residual.max_forget, rows, D, S);
            }
        } else if (spec.mixer == MixerKind::SparseMqa) {
            std::vector<std::vector<float>> mixer_out(
                tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& a = ranks[r].blocks[bi].attn;
                const auto& tp = ranks[r].tp;
                auto rl = decode_host_vec(a.connection.read_logit);
                auto an = decode_host_vec(a.attention_norm);
                std::vector<float> min_in(static_cast<std::size_t>(rows) * D);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), an.data(),
                    min_in.data(), rows, D, S, cfg.norm_eps);

                const std::uint32_t q_dim = tp.local_attn_heads * cfg.head_dim;
                const std::uint32_t kv_dim = tp.local_attn_kv_heads * cfg.head_dim;
                std::vector<float> q(rows * q_dim), k(rows * kv_dim), v(rows * kv_dim);
                matmul_f32(min_in.data(), decode_host_mat(a.wq).data(), q.data(), rows, q_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(a.wk).data(), k.data(), rows, kv_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(a.wv).data(), v.data(), rows, kv_dim, D, true);

                if (simulate_fp8_kv && cfg.dsa.fp8_kv_cache && cfg.head_dim == 256u) {
                    for (std::uint32_t t = 0u; t < rows; ++t) {
                        for (std::uint32_t kh = 0u; kh < tp.local_attn_kv_heads; ++kh) {
                            const std::size_t off = (static_cast<std::size_t>(t) * tp.local_attn_kv_heads + kh) * cfg.head_dim;
                            simulate_fp8_kv_row(k, off, cfg.head_dim);
                            simulate_fp8_kv_row(v, off, cfg.head_dim);
                        }
                    }
                }

                std::vector<float> idx_scores;
                std::vector<std::int32_t> topk_idx;
                std::vector<std::uint32_t> topk_cnt;
                const std::uint32_t topk = std::min(cfg.dsa.topk, rows);
                if (a.has_indexer) {
                    const auto& idx = a.indexer;
                    std::vector<float> qn(rows * D), dq(rows * cfg.dsa.n_heads * cfg.dsa.head_dim);
                    std::vector<float> dk(rows * cfg.dsa.head_dim), dkn(rows * cfg.dsa.head_dim);
                    std::vector<float> dw(rows * cfg.dsa.n_heads);
                    layernorm_cpu(min_in.data(), decode_host_vec(idx.q_input_norm_weight).data(),
                                  decode_host_vec(idx.q_input_norm_bias).data(), qn.data(), rows, D, cfg.dsa.norm_eps);
                    matmul_f32(qn.data(), decode_host_mat(idx.wq_b).data(), dq.data(), rows, cfg.dsa.n_heads * cfg.dsa.head_dim, D, true);
                    matmul_f32(min_in.data(), decode_host_mat(idx.wk).data(), dk.data(), rows, cfg.dsa.head_dim, D, true);
                    layernorm_cpu(dk.data(), decode_host_vec(idx.k_norm_weight).data(),
                                  decode_host_vec(idx.k_norm_bias).data(), dkn.data(), rows, cfg.dsa.head_dim, cfg.dsa.norm_eps);
                    matmul_f32(min_in.data(), decode_host_mat(idx.weights_proj).data(), dw.data(), rows, cfg.dsa.n_heads, D, true);
                    dsa_scores_and_topk(dq.data(), dw.data(), dkn.data(), 0u, rows,
                                        cfg.dsa.n_heads, cfg.dsa.head_dim, topk,
                                        idx_scores, topk_idx, topk_cnt);
                }

                std::vector<float> attn_out(rows * q_dim, 0.0f);
                const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    const std::uint32_t cnt = a.has_indexer ? topk_cnt[t] : (t + 1u);
                    for (std::uint32_t qh = 0u; qh < tp.local_attn_heads; ++qh) {
                        const std::uint32_t kh = (qh * tp.local_attn_kv_heads) / tp.local_attn_heads;
                        const float* qp = q.data() + (static_cast<std::size_t>(t) * tp.local_attn_heads + qh) * cfg.head_dim;
                        std::vector<float> logits_m(cnt, 0.0f);
                        float max_l = -std::numeric_limits<float>::infinity();
                        for (std::uint32_t m = 0u; m < cnt; ++m) {
                            const std::uint32_t pos = a.has_indexer
                                ? static_cast<std::uint32_t>(topk_idx[static_cast<std::size_t>(t) * topk + m])
                                : m;
                            const float* kp = k.data() + (static_cast<std::size_t>(pos) * tp.local_attn_kv_heads + kh) * cfg.head_dim;
                            float dot = 0.0f;
                            for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) dot += qp[d] * kp[d];
                            logits_m[m] = dot * scale;
                            max_l = std::max(max_l, logits_m[m]);
                        }
                        float sum_e = 0.0f;
                        for (std::uint32_t m = 0u; m < cnt; ++m) {
                            logits_m[m] = std::exp(logits_m[m] - max_l);
                            sum_e += logits_m[m];
                        }
                        float* op = attn_out.data() + (static_cast<std::size_t>(t) * tp.local_attn_heads + qh) * cfg.head_dim;
                        for (std::uint32_t m = 0u; m < cnt; ++m) {
                            const float p = logits_m[m] / sum_e;
                            const std::uint32_t pos = a.has_indexer
                                ? static_cast<std::uint32_t>(topk_idx[static_cast<std::size_t>(t) * topk + m])
                                : m;
                            const float* vp = v.data() + (static_cast<std::size_t>(pos) * tp.local_attn_kv_heads + kh) * cfg.head_dim;
                            for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) op[d] += p * vp[d];
                        }
                        for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) op[d] = bf16_roundtrip(op[d]);
                    }
                }
                matmul_f32(attn_out.data(), decode_host_mat(a.wo).data(), mixer_out[r].data(), rows, D, q_dim, true);
            }
            all_reduce_rank_buffers(mixer_out);
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& a = ranks[r].blocks[bi].attn;
                auto wl = decode_host_vec(a.connection.write_logit);
                auto retl = decode_host_vec(a.connection.retention_logit);
                wide_residual_write(
                    residual_streams[r].data(), mixer_out[r].data(), nullptr,
                    wl.data(), retl.data(), cfg.wide_residual.max_forget, rows, D, S);
            }
        }

        if (spec.ffn == FfnKind::Dense) {
            std::vector<std::vector<float>> ffn_out(
                tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& f = ranks[r].blocks[bi].dense_ffn;
                const auto& tp = ranks[r].tp;
                auto rl = decode_host_vec(f.connection.read_logit);
                auto fn = decode_host_vec(f.ffn_norm);
                std::vector<float> fin(rows * D);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), fn.data(),
                    fin.data(), rows, D, S, cfg.norm_eps);
                std::vector<float> mid(rows * tp.local_dense_hidden);
                matmul_f32(fin.data(), decode_host_mat(f.w1).data(), mid.data(), rows, tp.local_dense_hidden, D, true);
                clamped_squared_relu(mid.data(), mid.data(), mid.size(), cfg.squared_relu_tanh_clamp_scale);
                matmul_f32(mid.data(), decode_host_mat(f.w2).data(), ffn_out[r].data(), rows, D, tp.local_dense_hidden, true);
            }
            all_reduce_rank_buffers(ffn_out);
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& f = ranks[r].blocks[bi].dense_ffn;
                auto wl = decode_host_vec(f.connection.write_logit);
                auto retl = decode_host_vec(f.connection.retention_logit);
                wide_residual_write(
                    residual_streams[r].data(), ffn_out[r].data(), nullptr,
                    wl.data(), retl.data(), cfg.wide_residual.max_forget, rows, D, S);
            }
        } else if (spec.ffn == FfnKind::LatentMoE || spec.ffn == FfnKind::LatentShortcutMoE) {
            const std::uint32_t LD = cfg.moe.expert_latent_dim;
            const std::uint32_t K = cfg.moe.num_experts_per_tok;
            std::vector<std::vector<float>> latent_acc(tp_size, std::vector<float>(rows * LD, 0.0f));
            std::vector<std::vector<float>> shared_out(tp_size, std::vector<float>(rows * D, 0.0f));

            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& m = ranks[r].blocks[bi].moe;
                const auto& tp = ranks[r].tp;
                auto rl = decode_host_vec(m.connection.read_logit);
                auto fn = decode_host_vec(m.ffn_norm);
                std::vector<float> fin(rows * D);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), fn.data(),
                    fin.data(), rows, D, S, cfg.norm_eps);

                const float* router_in = m.has_shortcut ? shortcut_in[r].data() : fin.data();
                std::vector<float> r_logits(rows * cfg.moe.num_experts, 0.0f);
                matmul_f32(router_in, decode_host_mat(m.gate).data(), r_logits.data(), rows, cfg.moe.num_experts, D, false);
                std::vector<float> rb;
                if (cfg.moe.use_load_balancing_bias) rb = decode_host_vec(m.router_biases);
                std::vector<std::int32_t> topk_ids(rows * K, 0);
                std::vector<float> topk_w(rows * K, 0.0f);
                router_sigmoid_topk(
                    r_logits.data(), rb.empty() ? nullptr : rb.data(),
                    topk_ids.data(), topk_w.data(), rows,
                    cfg.moe.num_experts, K, cfg.moe.routed_scale, cfg.moe.router_bias_space);

                std::vector<float> latent_in(rows * LD, 0.0f);
                matmul_f32(router_in, decode_host_mat(m.down_proj).data(), latent_in.data(), rows, LD, D, true);

                std::vector<float> ew1, ew2;
                std::vector<float> e_mid(tp.local_expert_hidden, 0.0f);
                std::vector<float> e_out(LD, 0.0f);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    for (std::uint32_t k_i = 0u; k_i < K; ++k_i) {
                        const std::uint32_t eid = static_cast<std::uint32_t>(topk_ids[t * K + k_i]);
                        const float wt = topk_w[t * K + k_i];
                        if (m.routed.format == RoutedExpertFormat::Exl3Int8) {
                            dequantize_exl3_expert_matrix_cpu(m.routed.w1_exl3, eid, ew1);
                            dequantize_exl3_expert_matrix_cpu(m.routed.w2_exl3, eid, ew2);
                        } else {
                            dequant_expert_matrix(m.routed.w1_mxfp4, eid, ew1);
                            dequant_expert_matrix(m.routed.w2_mxfp4, eid, ew2);
                        }
                        matmul_f32(latent_in.data() + static_cast<std::size_t>(t) * LD, ew1.data(), e_mid.data(), 1u, tp.local_expert_hidden, LD, true);
                        clamped_squared_relu(e_mid.data(), e_mid.data(), e_mid.size(), cfg.squared_relu_tanh_clamp_scale);
                        matmul_f32(e_mid.data(), ew2.data(), e_out.data(), 1u, LD, tp.local_expert_hidden, true);
                        for (std::uint32_t d = 0u; d < LD; ++d) {
                            latent_acc[r][static_cast<std::size_t>(t) * LD + d] += wt * e_out[d];
                        }
                    }
                    for (std::uint32_t d = 0u; d < LD; ++d) {
                        latent_acc[r][static_cast<std::size_t>(t) * LD + d] =
                            bf16_roundtrip(latent_acc[r][static_cast<std::size_t>(t) * LD + d]);
                    }
                }

                std::vector<float> s_mid(rows * tp.local_shared_hidden);
                matmul_f32(fin.data(), decode_host_mat(m.shared_w1).data(), s_mid.data(), rows, tp.local_shared_hidden, D, true);
                clamped_squared_relu(s_mid.data(), s_mid.data(), s_mid.size(), cfg.squared_relu_tanh_clamp_scale);
                matmul_f32(s_mid.data(), decode_host_mat(m.shared_w2).data(), shared_out[r].data(), rows, D, tp.local_shared_hidden, true);
            }

            all_reduce_rank_buffers(latent_acc);
            all_reduce_rank_buffers(shared_out);

            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& m = ranks[r].blocks[bi].moe;
                std::vector<float> l_normed = latent_acc[r];
                if (cfg.moe.expert_latent_rms_norm) {
                    rmsnorm_cpu(latent_acc[r].data(), decode_host_vec(m.latent_norm).data(),
                                l_normed.data(), rows, LD, cfg.norm_eps);
                }
                std::vector<float> routed_out(rows * D, 0.0f);
                matmul_f32(l_normed.data(), decode_host_mat(m.up_proj).data(), routed_out.data(), rows, D, LD, true);

                auto wl = decode_host_vec(m.connection.write_logit);
                auto retl = decode_host_vec(m.connection.retention_logit);
                wide_residual_write(
                    residual_streams[r].data(), shared_out[r].data(), routed_out.data(),
                    wl.data(), retl.data(), cfg.wide_residual.max_forget, rows, D, S);
            }
        }
    }

    std::vector<float> full_logits(cfg.vocab_size, 0.0f);
    for (std::size_t r = 0u; r < tp_size; ++r) {
        auto wr = decode_host_vec(ranks[r].wide_readout_logit);
        auto fn = decode_host_vec(ranks[r].final_norm);
        std::vector<float> final_h(rows * D, 0.0f);
        wide_residual_read_rms(
            residual_streams[r].data(), wr.data(), fn.data(),
            final_h.data(), rows, D, S, cfg.norm_eps);
        const float* last_h = final_h.data() + static_cast<std::size_t>(rows - 1u) * D;
        matmul_f32(
            last_h, decode_host_mat(ranks[r].output_weight).data(),
            full_logits.data() + ranks[r].tp.vocab_offset,
            1u, ranks[r].tp.local_vocab_size, D, false);
    }
    return full_logits;
}

}
