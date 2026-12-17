#include <shelf/models/mistral5/reference_cpu.h>

#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/mxfp8/mxfp8.h>
#include <shelf/runtime/spec_sampling_coupling.h>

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
    if (m.format == MatrixStorageFormat::Mxfp8G32) {
        const auto view = m.mxfp8.view();
        std::vector<float> padded(static_cast<std::size_t>(m.rows) * view.padded_k, 0.0f);
        quantization::mxfp8::dequantize_mxfp8_native(view, padded.data());
        if (view.padded_k == m.cols) return padded;
        std::vector<float> out(static_cast<std::size_t>(m.rows) * m.cols, 0.0f);
        for (std::uint32_t r = 0u; r < m.rows; ++r) {
            std::memcpy(
                out.data() + static_cast<std::size_t>(r) * m.cols,
                padded.data() + static_cast<std::size_t>(r) * view.padded_k,
                static_cast<std::size_t>(m.cols) * sizeof(float));
        }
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

void wide_residual_write_fused_read_rms(
    float* residual_streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const float* norm1_weight,
    float* read1_out,
    const float* read2_logit,
    const float* norm2_weight,
    float* read2_out,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps) {
    const bool has_write = (update != nullptr);
    const bool has_read1 = (read1_out != nullptr && read1_logit != nullptr && norm1_weight != nullptr);
    const bool has_read2 = (read2_out != nullptr && read2_logit != nullptr && norm2_weight != nullptr);
    std::vector<float> w(num_streams, 0.0f);
    std::vector<float> ret(num_streams, 1.0f);
    std::vector<float> r1(num_streams, 0.0f);
    std::vector<float> r2(num_streams, 0.0f);
    for (std::uint32_t s = 0u; s < num_streams; ++s) {
        if (has_write) {
            w[s] = 2.0f * sigmoid_f32(write_logit[s]);
            ret[s] = 1.0f - max_forget * sigmoid_f32(-retention_logit[s]);
        }
        if (has_read1) r1[s] = sigmoid_f32(read1_logit[s]);
        if (has_read2) r2[s] = sigmoid_f32(read2_logit[s]);
    }
    std::vector<float> x1(dim, 0.0f);
    std::vector<float> x2(dim, 0.0f);
    for (std::uint32_t r = 0u; r < rows; ++r) {
        float* row_s = residual_streams + static_cast<std::size_t>(r) * num_streams * dim;
        const float* u = has_write ? (update + static_cast<std::size_t>(r) * dim) : nullptr;
        const float* eu = (has_write && extra_update != nullptr)
            ? (extra_update + static_cast<std::size_t>(r) * dim)
            : nullptr;
        float sq1 = 0.0f;
        float sq2 = 0.0f;
        for (std::uint32_t d = 0u; d < dim; ++d) {
            const float upd = has_write ? (eu ? bf16_roundtrip(u[d] + eu[d]) : u[d]) : 0.0f;
            float m1 = 0.0f;
            float m2 = 0.0f;
            for (std::uint32_t s = 0u; s < num_streams; ++s) {
                const std::size_t idx = static_cast<std::size_t>(s) * dim + d;
                float val = row_s[idx];
                if (has_write) {
                    val = val * ret[s] + upd * w[s];
                    row_s[idx] = val;
                }
                if (has_read1) m1 += r1[s] * val;
                if (has_read2) m2 += r2[s] * val;
            }
            if (has_read1) {
                x1[d] = bf16_roundtrip(m1);
                sq1 += x1[d] * x1[d];
            }
            if (has_read2) {
                x2[d] = bf16_roundtrip(m2);
                sq2 += x2[d] * x2[d];
            }
        }
        if (has_read1) {
            const float inv1 = 1.0f / std::sqrt(sq1 / static_cast<float>(dim) + eps);
            float* dst1 = read1_out + static_cast<std::size_t>(r) * dim;
            for (std::uint32_t d = 0u; d < dim; ++d) {
                dst1[d] = bf16_roundtrip(x1[d] * inv1 * norm1_weight[d]);
            }
        }
        if (has_read2) {
            const float inv2 = 1.0f / std::sqrt(sq2 / static_cast<float>(dim) + eps);
            float* dst2 = read2_out + static_cast<std::size_t>(r) * dim;
            for (std::uint32_t d = 0u; d < dim; ++d) {
                dst2[d] = bf16_roundtrip(x2[d] * inv2 * norm2_weight[d]);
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

void gdp_prefill_wy_chunked_cpu(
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
    std::uint32_t num_householder,
    std::uint32_t chunk_tokens) {
    if (rows == 0u || num_heads == 0u || num_householder == 0u) return;
    const std::uint32_t C = std::max(1u, chunk_tokens);
    const std::uint32_t dk = qk_head_dim;
    const std::uint32_t dv = v_head_dim;
    const std::uint32_t nh = num_householder;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dk));
    constexpr float kL2Eps = 1e-6f;

    for (std::uint32_t h = 0u; h < num_heads; ++h) {
        float* sh = ssm_state + static_cast<std::size_t>(h) * dv * dk;
        for (std::uint32_t t0 = 0u; t0 < rows; t0 += C) {
            const std::uint32_t c_toks = std::min(C, rows - t0);
            const std::uint32_t L = c_toks * nh;

            std::vector<float> K_hat(static_cast<std::size_t>(L) * dk, 0.0f);
            std::vector<float> Q_hat(static_cast<std::size_t>(c_toks) * dk, 0.0f);
            std::vector<float> V_exp(static_cast<std::size_t>(L) * dv, 0.0f);
            std::vector<float> G(L, 0.0f);
            std::vector<float> B(L, 0.0f);

            float g_acc = 0.0f;
            for (std::uint32_t tau = 0u; tau < c_toks; ++tau) {
                const std::size_t th = static_cast<std::size_t>(t0 + tau) * num_heads + h;
                g_acc += std::max(log_decay[th], -104.0f);
                const float* qt = q + th * dk;
                float qsq = 0.0f;
                for (std::uint32_t d = 0u; d < dk; ++d) qsq += qt[d] * qt[d];
                const float qinv = (1.0f / std::sqrt(qsq + kL2Eps)) * q_scale;
                for (std::uint32_t d = 0u; d < dk; ++d) Q_hat[static_cast<std::size_t>(tau) * dk + d] = qt[d] * qinv;

                for (std::uint32_t u = 0u; u < nh; ++u) {
                    const std::uint32_t idx = tau * nh + u;
                    G[idx] = g_acc;
                    B[idx] = beta[th * nh + u];
                    const float* ku = k + (th * nh + u) * dk;
                    float ksq = 0.0f;
                    for (std::uint32_t d = 0u; d < dk; ++d) ksq += ku[d] * ku[d];
                    const float kinv = 1.0f / std::sqrt(ksq + kL2Eps);
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        K_hat[static_cast<std::size_t>(idx) * dk + d] = ku[d] * kinv;
                    }
                    const float* vu = v + (th * nh + u) * dv;
                    for (std::uint32_t vi = 0u; vi < dv; ++vi) {
                        V_exp[static_cast<std::size_t>(idx) * dv + vi] = vu[vi];
                    }
                }
            }

            // Build strictly lower-triangular T and invert A = (I + T)^{-1} in strict FP32.
            std::vector<float> A(static_cast<std::size_t>(L) * L, 0.0f);
            for (std::uint32_t i = 0u; i < L; ++i) {
                A[static_cast<std::size_t>(i) * L + i] = 1.0f;
                for (std::uint32_t j = 0u; j < i; ++j) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        dot += K_hat[static_cast<std::size_t>(i) * dk + d] *
                               K_hat[static_cast<std::size_t>(j) * dk + d];
                    }
                    A[static_cast<std::size_t>(i) * L + j] = B[i] * std::exp(G[i] - G[j]) * dot;
                }
            }
            for (std::uint32_t i = 1u; i < L; ++i) {
                std::vector<float> new_row(i, 0.0f);
                for (std::uint32_t j = 0u; j < i; ++j) {
                    float sum = A[static_cast<std::size_t>(i) * L + j];
                    for (std::uint32_t m = j + 1u; m < i; ++m) {
                        sum += A[static_cast<std::size_t>(i) * L + m] *
                               A[static_cast<std::size_t>(m) * L + j];
                    }
                    new_row[j] = -sum;
                }
                for (std::uint32_t j = 0u; j < i; ++j) {
                    A[static_cast<std::size_t>(i) * L + j] = new_row[j];
                }
            }

            std::vector<float> W(static_cast<std::size_t>(L) * dk, 0.0f);
            std::vector<float> U(static_cast<std::size_t>(L) * dv, 0.0f);
            for (std::uint32_t i = 0u; i < L; ++i) {
                for (std::uint32_t j = 0u; j <= i; ++j) {
                    const float aij = A[static_cast<std::size_t>(i) * L + j];
                    const float w_sc = aij * B[j] * std::exp(G[j]);
                    const float u_sc = aij * B[j];
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        W[static_cast<std::size_t>(i) * dk + d] +=
                            w_sc * K_hat[static_cast<std::size_t>(j) * dk + d];
                    }
                    for (std::uint32_t vi = 0u; vi < dv; ++vi) {
                        U[static_cast<std::size_t>(i) * dv + vi] +=
                            u_sc * V_exp[static_cast<std::size_t>(j) * dv + vi];
                    }
                }
            }

            // H = U - W * S_init^T
            std::vector<float> H(static_cast<std::size_t>(L) * dv, 0.0f);
            for (std::uint32_t i = 0u; i < L; ++i) {
                for (std::uint32_t vi = 0u; vi < dv; ++vi) {
                    float ws = 0.0f;
                    const float* s_row = sh + static_cast<std::size_t>(vi) * dk;
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        ws += W[static_cast<std::size_t>(i) * dk + d] * s_row[d];
                    }
                    H[static_cast<std::size_t>(i) * dv + vi] =
                        U[static_cast<std::size_t>(i) * dv + vi] - ws;
                }
            }

            // Readout at q_step = tau * nh + (nh - 1)
            for (std::uint32_t tau = 0u; tau < c_toks; ++tau) {
                const std::uint32_t q_step = tau * nh + (nh - 1u);
                const float g_q = G[q_step];
                const float exp_gq = std::exp(g_q);
                std::vector<float> M_row(q_step + 1u, 0.0f);
                for (std::uint32_t j = 0u; j <= q_step; ++j) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        dot += Q_hat[static_cast<std::size_t>(tau) * dk + d] *
                               K_hat[static_cast<std::size_t>(j) * dk + d];
                    }
                    M_row[j] = std::exp(g_q - G[j]) * dot;
                }
                float* oh = output + (static_cast<std::size_t>(t0 + tau) * num_heads + h) * dv;
                for (std::uint32_t vi = 0u; vi < dv; ++vi) {
                    const float* s_row = sh + static_cast<std::size_t>(vi) * dk;
                    float inter = 0.0f;
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        inter += Q_hat[static_cast<std::size_t>(tau) * dk + d] * s_row[d];
                    }
                    float acc = exp_gq * inter;
                    for (std::uint32_t j = 0u; j <= q_step; ++j) {
                        acc += M_row[j] * H[static_cast<std::size_t>(j) * dv + vi];
                    }
                    oh[vi] = bf16_roundtrip(acc);
                }
            }

            // State update: S <- exp(G_{L-1}) * S + H^T * diag(exp(G_{L-1} - G)) * K_hat
            const float g_end = G[L - 1u];
            const float chunk_decay = std::exp(g_end);
            for (std::uint32_t vi = 0u; vi < dv; ++vi) {
                float* s_row = sh + static_cast<std::size_t>(vi) * dk;
                for (std::uint32_t d = 0u; d < dk; ++d) s_row[d] *= chunk_decay;
                for (std::uint32_t j = 0u; j < L; ++j) {
                    const float coef = H[static_cast<std::size_t>(j) * dv + vi] * std::exp(g_end - G[j]);
                    for (std::uint32_t d = 0u; d < dk; ++d) {
                        s_row[d] += coef * K_hat[static_cast<std::size_t>(j) * dk + d];
                    }
                }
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

void dsa_dcp_distributed_topk_cpu(
    const float* q,
    const float* weights,
    const std::vector<std::vector<float>>& rank_k_caches,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t topk,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    std::vector<std::vector<std::int32_t>>& out_rank_owned_local_slots,
    std::vector<std::vector<std::uint32_t>>& out_rank_owned_counts,
    std::vector<std::int32_t>* out_global_topk_indices,
    std::vector<std::uint32_t>* out_global_topk_counts) {
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(n_heads * head_dim));
    out_rank_owned_local_slots.assign(dcp_world, std::vector<std::int32_t>(static_cast<std::size_t>(rows) * topk, -1));
    out_rank_owned_counts.assign(dcp_world, std::vector<std::uint32_t>(rows, 0u));
    if (out_global_topk_indices != nullptr) {
        out_global_topk_indices->assign(static_cast<std::size_t>(rows) * topk, -1);
    }
    if (out_global_topk_counts != nullptr) {
        out_global_topk_counts->assign(rows, 0u);
    }

    auto cmp = [](const std::pair<float, std::int32_t>& a,
                  const std::pair<float, std::int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };

    for (std::uint32_t row = 0u; row < rows; ++row) {
        const std::uint32_t global_valid = base_pos + row + 1u;
        if (global_valid <= topk) {
            if (out_global_topk_counts != nullptr) (*out_global_topk_counts)[row] = global_valid;
            if (out_global_topk_indices != nullptr) {
                for (std::uint32_t j = 0u; j < global_valid; ++j) {
                    (*out_global_topk_indices)[static_cast<std::size_t>(row) * topk + j] =
                        static_cast<std::int32_t>(j);
                }
            }
            for (std::uint32_t r = 0u; r < dcp_world; ++r) {
                const std::uint32_t lcnt = dcp_local_valid_len(global_valid, r, dcp_world, dcp_page_size);
                out_rank_owned_counts[r][row] = lcnt;
                for (std::uint32_t ls = 0u; ls < lcnt; ++ls) {
                    out_rank_owned_local_slots[r][static_cast<std::size_t>(row) * topk + ls] =
                        static_cast<std::int32_t>(ls);
                }
            }
            continue;
        }

        // Step 1: Each rank scores ONLY its owned 1/dcp_world local slots and extracts local Top-K.
        std::vector<std::pair<float, std::int32_t>> allgathered;
        allgathered.reserve(static_cast<std::size_t>(dcp_world) * topk);
        for (std::uint32_t r = 0u; r < dcp_world; ++r) {
            const std::uint32_t lcnt = dcp_local_valid_len(global_valid, r, dcp_world, dcp_page_size);
            std::vector<std::pair<float, std::int32_t>> local_cand;
            local_cand.reserve(lcnt);
            for (std::uint32_t ls = 0u; ls < lcnt; ++ls) {
                const float* kj = rank_k_caches[r].data() + static_cast<std::size_t>(ls) * head_dim;
                float sc = 0.0f;
                for (std::uint32_t h = 0u; h < n_heads; ++h) {
                    const float* qh = q + (static_cast<std::size_t>(row) * n_heads + h) * head_dim;
                    float dot = 0.0f;
                    for (std::uint32_t d = 0u; d < head_dim; ++d) dot += qh[d] * kj[d];
                    const float rel = dot > 0.0f ? dot : 0.0f;
                    sc += (weights[static_cast<std::size_t>(row) * n_heads + h] * w_scale) * rel;
                }
                const std::uint32_t gpos = dcp_global_pos(ls, r, dcp_world, dcp_page_size);
                local_cand.emplace_back(sc, static_cast<std::int32_t>(gpos));
            }
            const std::uint32_t local_keep = std::min(lcnt, topk);
            if (local_cand.size() > local_keep) {
                std::nth_element(local_cand.begin(), local_cand.begin() + local_keep, local_cand.end(), cmp);
                local_cand.resize(local_keep);
            }
            allgathered.insert(allgathered.end(), local_cand.begin(), local_cand.end());
        }

        // Step 2: AllGather merge -> exact Global Top-K with deterministic tie-breaking.
        const std::uint32_t gkeep = static_cast<std::uint32_t>(std::min<std::size_t>(allgathered.size(), topk));
        std::sort(allgathered.begin(), allgathered.end(), cmp);
        allgathered.resize(gkeep);
        if (out_global_topk_counts != nullptr) (*out_global_topk_counts)[row] = gkeep;
        if (out_global_topk_indices != nullptr) {
            for (std::uint32_t m = 0u; m < gkeep; ++m) {
                (*out_global_topk_indices)[static_cast<std::size_t>(row) * topk + m] = allgathered[m].second;
            }
        }

        // Step 3: Partition Global Top-K into each rank's owned local_slot subset.
        for (std::uint32_t m = 0u; m < gkeep; ++m) {
            const std::uint32_t gpos = static_cast<std::uint32_t>(allgathered[m].second);
            const std::uint32_t owner = dcp_page_owner(gpos, dcp_world, dcp_page_size);
            const std::uint32_t lslot = dcp_local_slot(gpos, dcp_world, dcp_page_size);
            const std::uint32_t idx = out_rank_owned_counts[owner][row]++;
            out_rank_owned_local_slots[owner][static_cast<std::size_t>(row) * topk + idx] =
                static_cast<std::int32_t>(lslot);
        }
    }
}

void dcp_online_softmax_lse_merge_cpu(
    const std::vector<std::vector<float>>& rank_partial_o,
    const std::vector<std::vector<float>>& rank_partial_lse,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t head_dim,
    std::uint32_t dcp_world,
    std::vector<std::vector<float>>& out_rank_local_attn,
    bool bf16_round) {
    const std::uint32_t local_q_heads = full_q_heads / dcp_world;
    out_rank_local_attn.assign(
        dcp_world,
        std::vector<float>(static_cast<std::size_t>(rows) * local_q_heads * head_dim, 0.0f));
    for (std::uint32_t r = 0u; r < dcp_world; ++r) {
        const std::uint32_t q_off = r * local_q_heads;
        for (std::uint32_t row = 0u; row < rows; ++row) {
            for (std::uint32_t lqh = 0u; lqh < local_q_heads; ++lqh) {
                const std::uint32_t gqh = q_off + lqh;
                const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
                float mg = -std::numeric_limits<float>::infinity();
                for (std::uint32_t p = 0u; p < dcp_world; ++p) {
                    if (rank_partial_lse[p][lse_idx] > mg) mg = rank_partial_lse[p][lse_idx];
                }
                float* dst = out_rank_local_attn[r].data() +
                             (static_cast<std::size_t>(row) * local_q_heads + lqh) * head_dim;
                if (!std::isfinite(mg)) continue;
                std::vector<float> w(dcp_world, 0.0f);
                float denom = 0.0f;
                for (std::uint32_t p = 0u; p < dcp_world; ++p) {
                    const float mp = rank_partial_lse[p][lse_idx];
                    w[p] = std::isfinite(mp) ? std::exp(mp - mg) : 0.0f;
                    denom += w[p];
                }
                const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
                const std::size_t o_base = lse_idx * head_dim;
                for (std::uint32_t d = 0u; d < head_dim; ++d) {
                    float acc = 0.0f;
                    for (std::uint32_t p = 0u; p < dcp_world; ++p) {
                        acc += w[p] * rank_partial_o[p][o_base + d];
                    }
                    const float v = acc * inv_denom;
                    dst[d] = bf16_round ? bf16_roundtrip(v) : v;
                }
            }
        }
    }
}

Result<std::vector<float>> forward_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    std::span<const std::int32_t> token_ids,
    bool simulate_fp8_kv,
    bool dcp_enabled,
    std::uint32_t dcp_page_size) {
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
                        const float sp = x <= 20.0f ? std::log1p(std::exp(x)) : x;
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
            const bool use_dcp = dcp_enabled && (tp_size >= 2u);
            if (use_dcp) {
                const std::uint32_t dcp_world = static_cast<std::uint32_t>(tp_size);
                const std::uint32_t local_cap = dcp_local_max_seq_len(rows, dcp_world, dcp_page_size);
                const std::uint32_t full_q_heads = cfg.n_heads;
                const std::uint32_t full_q_dim = full_q_heads * cfg.head_dim;
                const std::uint32_t kv_heads = ranks[0].tp.local_attn_kv_heads;
                const std::uint32_t kv_dim = kv_heads * cfg.head_dim;

                std::vector<float> full_q(static_cast<std::size_t>(rows) * full_q_dim, 0.0f);
                std::vector<std::vector<float>> rank_k(dcp_world, std::vector<float>(static_cast<std::size_t>(local_cap) * kv_dim, 0.0f));
                std::vector<std::vector<float>> rank_v(dcp_world, std::vector<float>(static_cast<std::size_t>(local_cap) * kv_dim, 0.0f));
                std::vector<std::vector<float>> rank_dsa_k(dcp_world, std::vector<float>(static_cast<std::size_t>(local_cap) * cfg.dsa.head_dim, 0.0f));
                std::vector<float> dq_all;
                std::vector<float> dw_all;
                const bool has_indexer = ranks[0].blocks[bi].attn.has_indexer;

                for (std::size_t r = 0u; r < tp_size; ++r) {
                    const auto& a = ranks[r].blocks[bi].attn;
                    const auto& tp = ranks[r].tp;
                    auto rl = decode_host_vec(a.connection.read_logit);
                    auto an = decode_host_vec(a.attention_norm);
                    std::vector<float> min_in(static_cast<std::size_t>(rows) * D);
                    wide_residual_read_rms(
                        residual_streams[r].data(), rl.data(), an.data(),
                        min_in.data(), rows, D, S, cfg.norm_eps);

                    const std::uint32_t local_q_dim = tp.local_attn_heads * cfg.head_dim;
                    std::vector<float> q_local(static_cast<std::size_t>(rows) * local_q_dim);
                    std::vector<float> k_all(static_cast<std::size_t>(rows) * kv_dim);
                    std::vector<float> v_all(static_cast<std::size_t>(rows) * kv_dim);
                    matmul_f32(min_in.data(), decode_host_mat(a.wq).data(), q_local.data(), rows, local_q_dim, D, true);
                    matmul_f32(min_in.data(), decode_host_mat(a.wk).data(), k_all.data(), rows, kv_dim, D, true);
                    matmul_f32(min_in.data(), decode_host_mat(a.wv).data(), v_all.data(), rows, kv_dim, D, true);

                    // AllGather local Q heads into full_q.
                    for (std::uint32_t t = 0u; t < rows; ++t) {
                        std::memcpy(
                            full_q.data() + static_cast<std::size_t>(t) * full_q_dim +
                                static_cast<std::size_t>(tp.attn_head_offset) * cfg.head_dim,
                            q_local.data() + static_cast<std::size_t>(t) * local_q_dim,
                            local_q_dim * sizeof(float));
                    }

                    // Store ONLY rank r's owned pages into rank_k[r] / rank_v[r].
                    for (std::uint32_t t = 0u; t < rows; ++t) {
                        if (dcp_page_owner(t, dcp_world, dcp_page_size) != r) continue;
                        const std::uint32_t lslot = dcp_local_slot(t, dcp_world, dcp_page_size);
                        std::memcpy(rank_k[r].data() + static_cast<std::size_t>(lslot) * kv_dim,
                                    k_all.data() + static_cast<std::size_t>(t) * kv_dim, kv_dim * sizeof(float));
                        std::memcpy(rank_v[r].data() + static_cast<std::size_t>(lslot) * kv_dim,
                                    v_all.data() + static_cast<std::size_t>(t) * kv_dim, kv_dim * sizeof(float));
                        if (simulate_fp8_kv && cfg.dsa.fp8_kv_cache && cfg.head_dim == 256u) {
                            for (std::uint32_t kh = 0u; kh < kv_heads; ++kh) {
                                const std::size_t off = (static_cast<std::size_t>(lslot) * kv_heads + kh) * cfg.head_dim;
                                simulate_fp8_kv_row(rank_k[r], off, cfg.head_dim);
                                simulate_fp8_kv_row(rank_v[r], off, cfg.head_dim);
                            }
                        }
                    }

                    if (has_indexer) {
                        const auto& idx = a.indexer;
                        std::vector<float> dk(static_cast<std::size_t>(rows) * cfg.dsa.head_dim);
                        std::vector<float> dkn(static_cast<std::size_t>(rows) * cfg.dsa.head_dim);
                        matmul_f32(min_in.data(), decode_host_mat(idx.wk).data(), dk.data(), rows, cfg.dsa.head_dim, D, true);
                        layernorm_cpu(dk.data(), decode_host_vec(idx.k_norm_weight).data(),
                                      decode_host_vec(idx.k_norm_bias).data(), dkn.data(), rows, cfg.dsa.head_dim, cfg.dsa.norm_eps);
                        for (std::uint32_t t = 0u; t < rows; ++t) {
                            if (dcp_page_owner(t, dcp_world, dcp_page_size) != r) continue;
                            const std::uint32_t lslot = dcp_local_slot(t, dcp_world, dcp_page_size);
                            std::memcpy(rank_dsa_k[r].data() + static_cast<std::size_t>(lslot) * cfg.dsa.head_dim,
                                        dkn.data() + static_cast<std::size_t>(t) * cfg.dsa.head_dim,
                                        cfg.dsa.head_dim * sizeof(float));
                        }
                        if (r == 0u) {
                            std::vector<float> qn(static_cast<std::size_t>(rows) * D);
                            dq_all.assign(static_cast<std::size_t>(rows) * cfg.dsa.n_heads * cfg.dsa.head_dim, 0.0f);
                            dw_all.assign(static_cast<std::size_t>(rows) * cfg.dsa.n_heads, 0.0f);
                            layernorm_cpu(min_in.data(), decode_host_vec(idx.q_input_norm_weight).data(),
                                          decode_host_vec(idx.q_input_norm_bias).data(), qn.data(), rows, D, cfg.dsa.norm_eps);
                            matmul_f32(qn.data(), decode_host_mat(idx.wq_b).data(), dq_all.data(), rows, cfg.dsa.n_heads * cfg.dsa.head_dim, D, true);
                            matmul_f32(min_in.data(), decode_host_mat(idx.weights_proj).data(), dw_all.data(), rows, cfg.dsa.n_heads, D, true);
                        }
                    }
                }

                // Exact distributed DSA Top-K across page-sharded ranks.
                const std::uint32_t topk = std::min(cfg.dsa.topk, rows);
                std::vector<std::vector<std::int32_t>> rank_owned_slots;
                std::vector<std::vector<std::uint32_t>> rank_owned_counts;
                if (has_indexer) {
                    dsa_dcp_distributed_topk_cpu(
                        dq_all.data(), dw_all.data(), rank_dsa_k,
                        0u, rows, cfg.dsa.n_heads, cfg.dsa.head_dim, topk,
                        dcp_world, dcp_page_size, rank_owned_slots, rank_owned_counts);
                }

                // Partial 16Q Attention (O_r, lse_r) strictly over each rank's owned local slots.
                std::vector<std::vector<float>> rank_partial_o(
                    dcp_world, std::vector<float>(static_cast<std::size_t>(rows) * full_q_dim, 0.0f));
                std::vector<std::vector<float>> rank_partial_lse(
                    dcp_world, std::vector<float>(static_cast<std::size_t>(rows) * full_q_heads,
                                                  -std::numeric_limits<float>::infinity()));
                const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
                for (std::uint32_t r = 0u; r < dcp_world; ++r) {
                    for (std::uint32_t t = 0u; t < rows; ++t) {
                        const std::uint32_t cnt = has_indexer
                            ? rank_owned_counts[r][t]
                            : dcp_local_valid_len(t + 1u, r, dcp_world, dcp_page_size);
                        if (cnt == 0u) continue;
                        for (std::uint32_t qh = 0u; qh < full_q_heads; ++qh) {
                            const std::uint32_t kh = (qh * kv_heads) / full_q_heads;
                            const float* qp = full_q.data() + (static_cast<std::size_t>(t) * full_q_heads + qh) * cfg.head_dim;
                            std::vector<float> logits_m(cnt, 0.0f);
                            float max_l = -std::numeric_limits<float>::infinity();
                            for (std::uint32_t m = 0u; m < cnt; ++m) {
                                const std::uint32_t ls = has_indexer
                                    ? static_cast<std::uint32_t>(rank_owned_slots[r][static_cast<std::size_t>(t) * topk + m])
                                    : m;
                                const float* kp = rank_k[r].data() + (static_cast<std::size_t>(ls) * kv_heads + kh) * cfg.head_dim;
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
                            float* op = rank_partial_o[r].data() + (static_cast<std::size_t>(t) * full_q_heads + qh) * cfg.head_dim;
                            for (std::uint32_t m = 0u; m < cnt; ++m) {
                                const float p = logits_m[m] / sum_e;
                                const std::uint32_t ls = has_indexer
                                    ? static_cast<std::uint32_t>(rank_owned_slots[r][static_cast<std::size_t>(t) * topk + m])
                                    : m;
                                const float* vp = rank_v[r].data() + (static_cast<std::size_t>(ls) * kv_heads + kh) * cfg.head_dim;
                                for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) op[d] += p * vp[d];
                            }
                            rank_partial_lse[r][static_cast<std::size_t>(t) * full_q_heads + qh] =
                                max_l + std::log(sum_e);
                        }
                    }
                }

                // Exact Online-Softmax LSE Reduce-Scatter onto each rank's owned local Q heads -> wo.
                std::vector<std::vector<float>> rank_local_attn;
                dcp_online_softmax_lse_merge_cpu(
                    rank_partial_o, rank_partial_lse, rows, full_q_heads, cfg.head_dim, dcp_world,
                    rank_local_attn);
                for (std::size_t r = 0u; r < tp_size; ++r) {
                    const auto& a = ranks[r].blocks[bi].attn;
                    const std::uint32_t q_dim = ranks[r].tp.local_attn_heads * cfg.head_dim;
                    matmul_f32(rank_local_attn[r].data(), decode_host_mat(a.wo).data(), mixer_out[r].data(), rows, D, q_dim, true);
                }
            } else {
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

namespace {

void causal_conv1d_silu_stateful_cpu(
    const float* input,
    const float* weight,
    std::vector<float>& conv_state,
    float* output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    std::array<std::vector<float>, kGdpSnapshotSlots>* snapshots) {
    const std::uint32_t hist = kernel_size > 1u ? (kernel_size - 1u) : 0u;
    const std::uint32_t hist_stride = hist > 0u ? hist : 1u;
    for (std::uint32_t t = 0u; t < rows; ++t) {
        for (std::uint32_t c = 0u; c < channels; ++c) {
            const float* w = weight + static_cast<std::size_t>(c) * kernel_size;
            float* st = conv_state.data() + static_cast<std::size_t>(c) * hist_stride;
            const float x = input[static_cast<std::size_t>(t) * channels + c];
            float y = w[kernel_size - 1u] * x;
            for (std::uint32_t j = 0u; j < hist; ++j) {
                y += w[j] * st[j];
            }
            output[static_cast<std::size_t>(t) * channels + c] = bf16_roundtrip(silu_f32(y));
            if (hist > 0u) {
                for (std::uint32_t j = 0u; j + 1u < hist; ++j) {
                    st[j] = st[j + 1u];
                }
                st[hist - 1u] = bf16_roundtrip(x);
            }
        }
        if (snapshots != nullptr && t < kGdpSnapshotSlots) {
            (*snapshots)[t] = conv_state;
        }
    }
}

void gdp_recurrence_stateful_cpu(
    const float* q,
    const float* k,
    const float* v,
    const float* log_decay,
    const float* beta,
    std::vector<float>& ssm_state,
    float* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::array<std::vector<float>, kGdpSnapshotSlots>* snapshots) {
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(qk_head_dim));
    const float l2_eps = 1e-6f;
    for (std::uint32_t t = 0u; t < rows; ++t) {
        for (std::uint32_t h = 0u; h < num_heads; ++h) {
            float* s_h = ssm_state.data() + static_cast<std::size_t>(h) * v_head_dim * qk_head_dim;
            const float decay = std::exp(log_decay[static_cast<std::size_t>(t) * num_heads + h]);
            for (std::size_t i = 0u; i < static_cast<std::size_t>(v_head_dim) * qk_head_dim; ++i) {
                s_h[i] *= decay;
            }
            const std::size_t k_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder * qk_head_dim;
            const std::size_t v_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder * v_head_dim;
            const std::size_t b_base = (static_cast<std::size_t>(t) * num_heads + h) * num_householder;
            std::vector<float> kh(qk_head_dim);
            for (std::uint32_t u = 0u; u < num_householder; ++u) {
                const float* ku = k + k_base + static_cast<std::size_t>(u) * qk_head_dim;
                float ksq = 0.0f;
                for (std::uint32_t d = 0u; d < qk_head_dim; ++d) ksq += ku[d] * ku[d];
                const float inv = 1.0f / std::sqrt(ksq + l2_eps);
                for (std::uint32_t d = 0u; d < qk_head_dim; ++d) kh[d] = ku[d] * inv;
                const float b = beta[b_base + u];
                for (std::uint32_t vi = 0u; vi < v_head_dim; ++vi) {
                    float* s_row = s_h + static_cast<std::size_t>(vi) * qk_head_dim;
                    float sk = 0.0f;
                    for (std::uint32_t d = 0u; d < qk_head_dim; ++d) sk += s_row[d] * kh[d];
                    const float delta = b * (v[v_base + static_cast<std::size_t>(u) * v_head_dim + vi] - sk);
                    for (std::uint32_t d = 0u; d < qk_head_dim; ++d) s_row[d] += delta * kh[d];
                }
            }
            const float* q_row = q + (static_cast<std::size_t>(t) * num_heads + h) * qk_head_dim;
            float qsq = 0.0f;
            for (std::uint32_t d = 0u; d < qk_head_dim; ++d) qsq += q_row[d] * q_row[d];
            const float qinv = (1.0f / std::sqrt(qsq + l2_eps)) * q_scale;
            for (std::uint32_t vi = 0u; vi < v_head_dim; ++vi) {
                const float* s_row = s_h + static_cast<std::size_t>(vi) * qk_head_dim;
                float out_v = 0.0f;
                for (std::uint32_t d = 0u; d < qk_head_dim; ++d) out_v += s_row[d] * (q_row[d] * qinv);
                output[(static_cast<std::size_t>(t) * num_heads + h) * v_head_dim + vi] = bf16_roundtrip(out_v);
            }
        }
        if (snapshots != nullptr && t < kGdpSnapshotSlots) {
            (*snapshots)[t] = ssm_state;
        }
    }
}

void run_sparse_mqa_layer_stateful_cpu(
    const std::vector<RankCheckpoint>& ranks,
    const std::vector<const SparseMqaHostWeights*>& attn_per_rank,
    const std::vector<std::vector<float>>& min_in_per_rank,
    std::vector<std::vector<float>>& rank_k_cache,
    std::vector<std::vector<float>>& rank_v_cache,
    std::vector<std::vector<float>>& rank_dsa_k_cache,
    const DsaConfig& dsa_cfg,
    bool simulate_fp8_kv_layer,
    std::uint32_t base_pos,
    std::uint32_t rows,
    bool dcp_enabled,
    std::uint32_t dcp_page_size,
    std::vector<std::vector<float>>& mixer_out) {
    const std::size_t tp_size = ranks.size();
    const Mistral5Config& cfg = ranks[0].config;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t dcp_world = dcp_enabled ? static_cast<std::uint32_t>(tp_size) : 1u;
    const bool use_dcp = dcp_enabled && tp_size > 1u;
    const std::uint32_t kv_heads = ranks[0].tp.local_attn_kv_heads;
    const std::uint32_t kv_dim = kv_heads * cfg.head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    const bool has_indexer = attn_per_rank[0]->has_indexer && dsa_cfg.enabled;
    const std::uint32_t topk = std::min(dsa_cfg.topk, base_pos + rows);

    if (use_dcp) {
        const std::uint32_t full_q_heads = cfg.n_heads;
        std::vector<float> full_q(static_cast<std::size_t>(rows) * full_q_heads * cfg.head_dim, 0.0f);
        std::vector<float> dq_all, dw_all;

        for (std::size_t r = 0u; r < tp_size; ++r) {
            const auto& a = *attn_per_rank[r];
            const auto& tp = ranks[r].tp;
            const std::uint32_t q_dim = tp.local_attn_heads * cfg.head_dim;
            std::vector<float> q_loc(static_cast<std::size_t>(rows) * q_dim);
            std::vector<float> k_new(static_cast<std::size_t>(rows) * kv_dim);
            std::vector<float> v_new(static_cast<std::size_t>(rows) * kv_dim);
            matmul_f32(min_in_per_rank[r].data(), decode_host_mat(a.wq).data(), q_loc.data(), rows, q_dim, D, true);
            matmul_f32(min_in_per_rank[r].data(), decode_host_mat(a.wk).data(), k_new.data(), rows, kv_dim, D, true);
            matmul_f32(min_in_per_rank[r].data(), decode_host_mat(a.wv).data(), v_new.data(), rows, kv_dim, D, true);

            for (std::uint32_t t = 0u; t < rows; ++t) {
                std::copy_n(
                    q_loc.data() + static_cast<std::size_t>(t) * q_dim, q_dim,
                    full_q.data() + (static_cast<std::size_t>(t) * full_q_heads + tp.attn_head_offset) * cfg.head_dim);
                const std::uint32_t gpos = base_pos + t;
                if (dcp_page_owner(gpos, dcp_world, dcp_page_size) == static_cast<std::uint32_t>(r)) {
                    const std::uint32_t lslot = dcp_local_slot(gpos, dcp_world, dcp_page_size);
                    if (simulate_fp8_kv_layer && cfg.head_dim == 256u) {
                        for (std::uint32_t kh = 0u; kh < kv_heads; ++kh) {
                            const std::size_t off = (static_cast<std::size_t>(t) * kv_heads + kh) * cfg.head_dim;
                            simulate_fp8_kv_row(k_new, off, cfg.head_dim);
                            simulate_fp8_kv_row(v_new, off, cfg.head_dim);
                        }
                    }
                    std::copy_n(k_new.data() + static_cast<std::size_t>(t) * kv_dim, kv_dim,
                                rank_k_cache[r].data() + static_cast<std::size_t>(lslot) * kv_dim);
                    std::copy_n(v_new.data() + static_cast<std::size_t>(t) * kv_dim, kv_dim,
                                rank_v_cache[r].data() + static_cast<std::size_t>(lslot) * kv_dim);
                }
            }

            if (has_indexer) {
                const auto& idx = a.indexer;
                std::vector<float> dk(static_cast<std::size_t>(rows) * dsa_cfg.head_dim);
                std::vector<float> dkn(static_cast<std::size_t>(rows) * dsa_cfg.head_dim);
                matmul_f32(min_in_per_rank[r].data(), decode_host_mat(idx.wk).data(), dk.data(), rows, dsa_cfg.head_dim, D, true);
                layernorm_cpu(dk.data(), decode_host_vec(idx.k_norm_weight).data(),
                              decode_host_vec(idx.k_norm_bias).data(), dkn.data(), rows, dsa_cfg.head_dim, dsa_cfg.norm_eps);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    const std::uint32_t gpos = base_pos + t;
                    if (dcp_page_owner(gpos, dcp_world, dcp_page_size) == static_cast<std::uint32_t>(r)) {
                        const std::uint32_t lslot = dcp_local_slot(gpos, dcp_world, dcp_page_size);
                        std::copy_n(dkn.data() + static_cast<std::size_t>(t) * dsa_cfg.head_dim,
                                    dsa_cfg.head_dim,
                                    rank_dsa_k_cache[r].data() + static_cast<std::size_t>(lslot) * dsa_cfg.head_dim);
                    }
                }
                if (r == 0u) {
                    std::vector<float> qn(static_cast<std::size_t>(rows) * D);
                    dq_all.resize(static_cast<std::size_t>(rows) * dsa_cfg.n_heads * dsa_cfg.head_dim);
                    dw_all.resize(static_cast<std::size_t>(rows) * dsa_cfg.n_heads);
                    layernorm_cpu(min_in_per_rank[r].data(), decode_host_vec(idx.q_input_norm_weight).data(),
                                  decode_host_vec(idx.q_input_norm_bias).data(), qn.data(), rows, D, dsa_cfg.norm_eps);
                    matmul_f32(qn.data(), decode_host_mat(idx.wq_b).data(), dq_all.data(), rows, dsa_cfg.n_heads * dsa_cfg.head_dim, D, true);
                    matmul_f32(min_in_per_rank[r].data(), decode_host_mat(idx.weights_proj).data(), dw_all.data(), rows, dsa_cfg.n_heads, D, true);
                }
            }
        }

        std::vector<std::vector<std::int32_t>> rank_owned_slots;
        std::vector<std::vector<std::uint32_t>> rank_owned_counts;
        if (has_indexer) {
            dsa_dcp_distributed_topk_cpu(
                dq_all.data(), dw_all.data(), rank_dsa_k_cache, base_pos, rows,
                dsa_cfg.n_heads, dsa_cfg.head_dim, topk, dcp_world, dcp_page_size,
                rank_owned_slots, rank_owned_counts);
        }

        std::vector<std::vector<float>> rank_partial_o(
            tp_size, std::vector<float>(static_cast<std::size_t>(rows) * full_q_heads * cfg.head_dim, 0.0f));
        std::vector<std::vector<float>> rank_partial_lse(
            tp_size, std::vector<float>(static_cast<std::size_t>(rows) * full_q_heads,
                                        -std::numeric_limits<float>::infinity()));

        for (std::size_t r = 0u; r < tp_size; ++r) {
            for (std::uint32_t t = 0u; t < rows; ++t) {
                const std::uint32_t cnt = has_indexer
                    ? rank_owned_counts[r][t]
                    : dcp_local_valid_len(base_pos + t + 1u, static_cast<std::uint32_t>(r), dcp_world, dcp_page_size);
                if (cnt == 0u) continue;
                for (std::uint32_t qh = 0u; qh < full_q_heads; ++qh) {
                    const std::uint32_t kh = (qh * kv_heads) / full_q_heads;
                    const float* qp = full_q.data() + (static_cast<std::size_t>(t) * full_q_heads + qh) * cfg.head_dim;
                    std::vector<float> logits_m(cnt, 0.0f);
                    float max_l = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t m = 0u; m < cnt; ++m) {
                        const std::uint32_t ls = has_indexer
                            ? static_cast<std::uint32_t>(rank_owned_slots[r][static_cast<std::size_t>(t) * topk + m])
                            : m;
                        const float* kp = rank_k_cache[r].data() + (static_cast<std::size_t>(ls) * kv_heads + kh) * cfg.head_dim;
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
                    float* op = rank_partial_o[r].data() + (static_cast<std::size_t>(t) * full_q_heads + qh) * cfg.head_dim;
                    for (std::uint32_t m = 0u; m < cnt; ++m) {
                        const float p = logits_m[m] / sum_e;
                        const std::uint32_t ls = has_indexer
                            ? static_cast<std::uint32_t>(rank_owned_slots[r][static_cast<std::size_t>(t) * topk + m])
                            : m;
                        const float* vp = rank_v_cache[r].data() + (static_cast<std::size_t>(ls) * kv_heads + kh) * cfg.head_dim;
                        for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) op[d] += p * vp[d];
                    }
                    rank_partial_lse[r][static_cast<std::size_t>(t) * full_q_heads + qh] =
                        max_l + std::log(sum_e);
                }
            }
        }

        std::vector<std::vector<float>> rank_local_attn;
        dcp_online_softmax_lse_merge_cpu(
            rank_partial_o, rank_partial_lse, rows, full_q_heads, cfg.head_dim, dcp_world,
            rank_local_attn);
        for (std::size_t r = 0u; r < tp_size; ++r) {
            const auto& a = *attn_per_rank[r];
            const std::uint32_t q_dim = ranks[r].tp.local_attn_heads * cfg.head_dim;
            matmul_f32(rank_local_attn[r].data(), decode_host_mat(a.wo).data(), mixer_out[r].data(), rows, D, q_dim, true);
        }
    } else {
        for (std::size_t r = 0u; r < tp_size; ++r) {
            const auto& a = *attn_per_rank[r];
            const auto& tp = ranks[r].tp;
            const std::uint32_t q_dim = tp.local_attn_heads * cfg.head_dim;
            std::vector<float> q(static_cast<std::size_t>(rows) * q_dim);
            std::vector<float> k_new(static_cast<std::size_t>(rows) * kv_dim);
            std::vector<float> v_new(static_cast<std::size_t>(rows) * kv_dim);
            matmul_f32(min_in_per_rank[r].data(), decode_host_mat(a.wq).data(), q.data(), rows, q_dim, D, true);
            matmul_f32(min_in_per_rank[r].data(), decode_host_mat(a.wk).data(), k_new.data(), rows, kv_dim, D, true);
            matmul_f32(min_in_per_rank[r].data(), decode_host_mat(a.wv).data(), v_new.data(), rows, kv_dim, D, true);

            for (std::uint32_t t = 0u; t < rows; ++t) {
                if (simulate_fp8_kv_layer && cfg.head_dim == 256u) {
                    for (std::uint32_t kh = 0u; kh < kv_heads; ++kh) {
                        const std::size_t off = (static_cast<std::size_t>(t) * kv_heads + kh) * cfg.head_dim;
                        simulate_fp8_kv_row(k_new, off, cfg.head_dim);
                        simulate_fp8_kv_row(v_new, off, cfg.head_dim);
                    }
                }
                const std::uint32_t pos = base_pos + t;
                std::copy_n(k_new.data() + static_cast<std::size_t>(t) * kv_dim, kv_dim,
                            rank_k_cache[r].data() + static_cast<std::size_t>(pos) * kv_dim);
                std::copy_n(v_new.data() + static_cast<std::size_t>(t) * kv_dim, kv_dim,
                            rank_v_cache[r].data() + static_cast<std::size_t>(pos) * kv_dim);
            }

            std::vector<float> idx_scores;
            std::vector<std::int32_t> topk_idx;
            std::vector<std::uint32_t> topk_cnt;
            if (has_indexer) {
                const auto& idx = a.indexer;
                std::vector<float> qn(static_cast<std::size_t>(rows) * D);
                std::vector<float> dq(static_cast<std::size_t>(rows) * dsa_cfg.n_heads * dsa_cfg.head_dim);
                std::vector<float> dk(static_cast<std::size_t>(rows) * dsa_cfg.head_dim);
                std::vector<float> dkn(static_cast<std::size_t>(rows) * dsa_cfg.head_dim);
                std::vector<float> dw(static_cast<std::size_t>(rows) * dsa_cfg.n_heads);
                layernorm_cpu(min_in_per_rank[r].data(), decode_host_vec(idx.q_input_norm_weight).data(),
                              decode_host_vec(idx.q_input_norm_bias).data(), qn.data(), rows, D, dsa_cfg.norm_eps);
                matmul_f32(qn.data(), decode_host_mat(idx.wq_b).data(), dq.data(), rows, dsa_cfg.n_heads * dsa_cfg.head_dim, D, true);
                matmul_f32(min_in_per_rank[r].data(), decode_host_mat(idx.wk).data(), dk.data(), rows, dsa_cfg.head_dim, D, true);
                layernorm_cpu(dk.data(), decode_host_vec(idx.k_norm_weight).data(),
                              decode_host_vec(idx.k_norm_bias).data(), dkn.data(), rows, dsa_cfg.head_dim, dsa_cfg.norm_eps);
                matmul_f32(min_in_per_rank[r].data(), decode_host_mat(idx.weights_proj).data(), dw.data(), rows, dsa_cfg.n_heads, D, true);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    const std::uint32_t pos = base_pos + t;
                    std::copy_n(dkn.data() + static_cast<std::size_t>(t) * dsa_cfg.head_dim,
                                dsa_cfg.head_dim,
                                rank_dsa_k_cache[r].data() + static_cast<std::size_t>(pos) * dsa_cfg.head_dim);
                }
                dsa_scores_and_topk(dq.data(), dw.data(), rank_dsa_k_cache[r].data(), base_pos, rows,
                                    dsa_cfg.n_heads, dsa_cfg.head_dim, topk,
                                    idx_scores, topk_idx, topk_cnt);
            }

            std::vector<float> attn_out(static_cast<std::size_t>(rows) * q_dim, 0.0f);
            for (std::uint32_t t = 0u; t < rows; ++t) {
                const std::uint32_t cnt = has_indexer ? topk_cnt[t] : (base_pos + t + 1u);
                for (std::uint32_t qh = 0u; qh < tp.local_attn_heads; ++qh) {
                    const std::uint32_t kh = (qh * kv_heads) / tp.local_attn_heads;
                    const float* qp = q.data() + (static_cast<std::size_t>(t) * tp.local_attn_heads + qh) * cfg.head_dim;
                    std::vector<float> logits_m(cnt, 0.0f);
                    float max_l = -std::numeric_limits<float>::infinity();
                    for (std::uint32_t m = 0u; m < cnt; ++m) {
                        const std::uint32_t pos = has_indexer
                            ? static_cast<std::uint32_t>(topk_idx[static_cast<std::size_t>(t) * topk + m])
                            : m;
                        const float* kp = rank_k_cache[r].data() + (static_cast<std::size_t>(pos) * kv_heads + kh) * cfg.head_dim;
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
                        const std::uint32_t pos = has_indexer
                            ? static_cast<std::uint32_t>(topk_idx[static_cast<std::size_t>(t) * topk + m])
                            : m;
                        const float* vp = rank_v_cache[r].data() + (static_cast<std::size_t>(pos) * kv_heads + kh) * cfg.head_dim;
                        for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) op[d] += p * vp[d];
                    }
                    for (std::uint32_t d = 0u; d < cfg.head_dim; ++d) op[d] = bf16_roundtrip(op[d]);
                }
            }
            matmul_f32(attn_out.data(), decode_host_mat(a.wo).data(), mixer_out[r].data(), rows, D, q_dim, true);
        }
    }
    all_reduce_rank_buffers(mixer_out);
}

void run_latent_moe_layer_cpu(
    const std::vector<RankCheckpoint>& ranks,
    const std::vector<const LatentMoeHostWeights*>& moe_per_rank,
    const std::vector<std::vector<float>>& fin_per_rank,
    const std::vector<std::vector<float>>& shortcut_in_per_rank,
    std::uint32_t rows,
    std::vector<std::vector<float>>& shared_out,
    std::vector<std::vector<float>>& routed_out) {
    const std::size_t tp_size = ranks.size();
    const Mistral5Config& cfg = ranks[0].config;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t LD = cfg.moe.expert_latent_dim;
    const std::uint32_t K = cfg.moe.num_experts_per_tok;

    std::vector<std::vector<float>> latent_acc(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * LD, 0.0f));
    shared_out.assign(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
    routed_out.assign(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));

    for (std::size_t r = 0u; r < tp_size; ++r) {
        const auto& m = *moe_per_rank[r];
        const auto& tp = ranks[r].tp;
        const float* router_in = m.has_shortcut ? shortcut_in_per_rank[r].data() : fin_per_rank[r].data();
        std::vector<float> r_logits(static_cast<std::size_t>(rows) * cfg.moe.num_experts, 0.0f);
        matmul_f32(router_in, decode_host_mat(m.gate).data(), r_logits.data(), rows, cfg.moe.num_experts, D, false);
        std::vector<float> rb;
        if (cfg.moe.use_load_balancing_bias) rb = decode_host_vec(m.router_biases);
        std::vector<std::int32_t> topk_ids(static_cast<std::size_t>(rows) * K, 0);
        std::vector<float> topk_w(static_cast<std::size_t>(rows) * K, 0.0f);
        router_sigmoid_topk(
            r_logits.data(), rb.empty() ? nullptr : rb.data(),
            topk_ids.data(), topk_w.data(), rows,
            cfg.moe.num_experts, K, cfg.moe.routed_scale, cfg.moe.router_bias_space);

        std::vector<float> latent_in(static_cast<std::size_t>(rows) * LD, 0.0f);
        matmul_f32(router_in, decode_host_mat(m.down_proj).data(), latent_in.data(), rows, LD, D, true);

        std::vector<float> ew1, ew2;
        std::vector<float> e_mid(tp.local_expert_hidden, 0.0f);
        std::vector<float> e_out(LD, 0.0f);
        for (std::uint32_t t = 0u; t < rows; ++t) {
            for (std::uint32_t k_i = 0u; k_i < K; ++k_i) {
                const std::uint32_t eid = static_cast<std::uint32_t>(topk_ids[static_cast<std::size_t>(t) * K + k_i]);
                const float wt = topk_w[static_cast<std::size_t>(t) * K + k_i];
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

        std::vector<float> s_mid(static_cast<std::size_t>(rows) * tp.local_shared_hidden);
        matmul_f32(fin_per_rank[r].data(), decode_host_mat(m.shared_w1).data(), s_mid.data(), rows, tp.local_shared_hidden, D, true);
        clamped_squared_relu(s_mid.data(), s_mid.data(), s_mid.size(), cfg.squared_relu_tanh_clamp_scale);
        matmul_f32(s_mid.data(), decode_host_mat(m.shared_w2).data(), shared_out[r].data(), rows, D, tp.local_shared_hidden, true);
    }

    all_reduce_rank_buffers(latent_acc);
    all_reduce_rank_buffers(shared_out);

    for (std::size_t r = 0u; r < tp_size; ++r) {
        const auto& m = *moe_per_rank[r];
        std::vector<float> l_normed = latent_acc[r];
        if (cfg.moe.expert_latent_rms_norm) {
            rmsnorm_cpu(latent_acc[r].data(), decode_host_vec(m.latent_norm).data(),
                        l_normed.data(), rows, LD, cfg.norm_eps);
        }
        matmul_f32(l_normed.data(), decode_host_mat(m.up_proj).data(), routed_out[r].data(), rows, D, LD, true);
    }
}

}  // namespace

ShardedCpuState make_sharded_cpu_state(
    const std::vector<RankCheckpoint>& ranks,
    std::uint32_t max_seq_len,
    bool simulate_fp8_kv,
    bool dcp_enabled,
    std::uint32_t dcp_page_size) {
    ShardedCpuState st{};
    if (ranks.empty()) return st;
    const Mistral5Config& cfg = ranks[0].config;
    const std::size_t tp_size = ranks.size();
    st.max_seq_len = max_seq_len;
    st.dcp_enabled = dcp_enabled && (tp_size > 1u);
    st.dcp_world = st.dcp_enabled ? static_cast<std::uint32_t>(tp_size) : 1u;
    st.dcp_page_size = dcp_page_size;
    st.local_max_seq_len = st.dcp_enabled
        ? dcp_local_max_seq_len(max_seq_len, st.dcp_world, dcp_page_size)
        : max_seq_len;
    st.simulate_fp8_kv = simulate_fp8_kv;

    st.gdp_ssm.resize(tp_size);
    st.gdp_q_conv.resize(tp_size);
    st.gdp_k_conv.resize(tp_size);
    st.gdp_v_conv.resize(tp_size);
    st.gdp_ssm_snap.resize(tp_size);
    st.gdp_q_conv_snap.resize(tp_size);
    st.gdp_k_conv_snap.resize(tp_size);
    st.gdp_v_conv_snap.resize(tp_size);
    st.mqa_k.resize(tp_size);
    st.mqa_v.resize(tp_size);
    st.dsa_k.resize(tp_size);
    st.mtp_mqa_k.resize(tp_size);
    st.mtp_mqa_v.resize(tp_size);
    st.mtp_dsa_k.resize(tp_size);

    const std::uint32_t hist = cfg.gdp.conv_kernel_size > 1u ? (cfg.gdp.conv_kernel_size - 1u) : 1u;
    const DsaConfig& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;

    for (std::size_t r = 0u; r < tp_size; ++r) {
        const auto& tp = ranks[r].tp;
        if (cfg.gdp.enabled && cfg.num_gdp_layers > 0u) {
            const std::size_t ssm_n = static_cast<std::size_t>(tp.local_gdp_v_heads) * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim;
            const std::size_t q_n = static_cast<std::size_t>(tp.local_gdp_qk_heads) * cfg.gdp.qk_head_dim * hist;
            const std::size_t k_n = q_n * cfg.gdp.num_householder;
            const std::size_t v_n = static_cast<std::size_t>(tp.local_gdp_v_heads) * cfg.gdp.num_householder * cfg.gdp.v_head_dim * hist;
            st.gdp_ssm[r].assign(cfg.num_gdp_layers, std::vector<float>(ssm_n, 0.0f));
            st.gdp_q_conv[r].assign(cfg.num_gdp_layers, std::vector<float>(q_n, 0.0f));
            st.gdp_k_conv[r].assign(cfg.num_gdp_layers, std::vector<float>(k_n, 0.0f));
            st.gdp_v_conv[r].assign(cfg.num_gdp_layers, std::vector<float>(v_n, 0.0f));
            st.gdp_ssm_snap[r].resize(cfg.num_gdp_layers);
            st.gdp_q_conv_snap[r].resize(cfg.num_gdp_layers);
            st.gdp_k_conv_snap[r].resize(cfg.num_gdp_layers);
            st.gdp_v_conv_snap[r].resize(cfg.num_gdp_layers);
        }
        if (cfg.num_attn_layers > 0u) {
            const std::size_t kv_n = static_cast<std::size_t>(st.local_max_seq_len) * tp.local_attn_kv_heads * cfg.head_dim;
            st.mqa_k[r].assign(cfg.num_attn_layers, std::vector<float>(kv_n, 0.0f));
            st.mqa_v[r].assign(cfg.num_attn_layers, std::vector<float>(kv_n, 0.0f));
            if (cfg.dsa.enabled) {
                st.dsa_k[r].assign(cfg.num_attn_layers,
                    std::vector<float>(static_cast<std::size_t>(st.local_max_seq_len) * cfg.dsa.head_dim, 0.0f));
            }
        }
        if (ranks[r].mtp.loaded && !ranks[r].mtp.layers.empty()) {
            const std::size_t n_mtp = ranks[r].mtp.layers.size();
            const std::size_t kv_n = static_cast<std::size_t>(st.local_max_seq_len) * tp.local_attn_kv_heads * cfg.head_dim;
            st.mtp_mqa_k[r].assign(n_mtp, std::vector<float>(kv_n, 0.0f));
            st.mtp_mqa_v[r].assign(n_mtp, std::vector<float>(kv_n, 0.0f));
            if (mdsa.enabled) {
                st.mtp_dsa_k[r].assign(n_mtp,
                    std::vector<float>(static_cast<std::size_t>(st.local_max_seq_len) * mdsa.head_dim, 0.0f));
            }
        }
    }
    return st;
}

Result<TargetStepCpuOutput> step_target_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    ShardedCpuState& state,
    std::span<const std::int32_t> token_ids,
    bool record_gdp_snapshots) {
    if (ranks.empty() || token_ids.empty()) {
        return Status::invalid_argument("mistral5: empty ranks or tokens", __FILE__, __LINE__);
    }
    const Mistral5Config& cfg = ranks[0].config;
    const std::size_t tp_size = ranks.size();
    const std::uint32_t rows = static_cast<std::uint32_t>(token_ids.size());
    const std::uint32_t base_pos = state.seq_len;
    if (base_pos + rows > state.max_seq_len) {
        return Status::invalid_argument("mistral5: cpu state exceeds max_seq_len", __FILE__, __LINE__);
    }
    const std::uint32_t D = cfg.dim;
    const std::uint32_t S = cfg.num_streams();

    std::vector<std::vector<float>> residual_streams(
        tp_size, std::vector<float>(static_cast<std::size_t>(rows) * S * D, 0.0f));
    const std::vector<float> emb = decode_host_mat(ranks[0].tok_embeddings);
    for (std::uint32_t t = 0u; t < rows; ++t) {
        const std::uint32_t tok = static_cast<std::uint32_t>(token_ids[t]);
        if (tok >= cfg.vocab_size) {
            return Status::invalid_argument("mistral5: token out of range", __FILE__, __LINE__);
        }
        for (std::size_t r = 0u; r < tp_size; ++r) {
            for (std::uint32_t s = 0u; s < S; ++s) {
                std::copy_n(
                    emb.data() + static_cast<std::size_t>(tok) * D, D,
                    residual_streams[r].data() + (static_cast<std::size_t>(t) * S + s) * D);
            }
        }
    }

    for (std::size_t bi = 0u; bi < cfg.blocks.size(); ++bi) {
        const BlockSpec& spec = cfg.blocks[bi];
        std::vector<std::vector<float>> shortcut_in(tp_size);
        if (spec.ffn == FfnKind::LatentShortcutMoE) {
            for (std::size_t r = 0u; r < tp_size; ++r) {
                shortcut_in[r].resize(static_cast<std::size_t>(rows) * D);
                const auto& m = ranks[r].blocks[bi].moe;
                auto rl = decode_host_vec(m.shortcut_reader_logit);
                auto pn = decode_host_vec(m.shortcut_pre_norm);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), pn.data(),
                    shortcut_in[r].data(), rows, D, S, cfg.norm_eps);
            }
        }

        if (spec.mixer == MixerKind::Gdp) {
            const std::size_t gi = static_cast<std::size_t>(spec.gdp_state_index);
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
                const std::uint32_t vh = tp.local_gdp_v_heads;
                const std::uint32_t nh = cfg.gdp.num_householder;

                std::vector<float> q(rows * q_dim), k(rows * k_dim), v(rows * v_dim);
                std::vector<float> gate(rows * o_dim), d_log(rows * vh), b_log(rows * vh * nh);
                matmul_f32(min_in.data(), decode_host_mat(g.wq).data(), q.data(), rows, q_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.wk).data(), k.data(), rows, k_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.wv).data(), v.data(), rows, v_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.wo_gate).data(), gate.data(), rows, o_dim, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.w_decay).data(), d_log.data(), rows, vh, D, true);
                matmul_f32(min_in.data(), decode_host_mat(g.w_beta).data(), b_log.data(), rows, vh * nh, D, true);

                std::vector<float> qc(rows * q_dim), kc(rows * k_dim), vc(rows * v_dim);
                causal_conv1d_silu_stateful_cpu(
                    q.data(), decode_host_mat(g.q_conv1d).data(), state.gdp_q_conv[r][gi], qc.data(),
                    rows, q_dim, cfg.gdp.conv_kernel_size,
                    record_gdp_snapshots ? &state.gdp_q_conv_snap[r][gi] : nullptr);
                causal_conv1d_silu_stateful_cpu(
                    k.data(), decode_host_mat(g.k_conv1d).data(), state.gdp_k_conv[r][gi], kc.data(),
                    rows, k_dim, cfg.gdp.conv_kernel_size,
                    record_gdp_snapshots ? &state.gdp_k_conv_snap[r][gi] : nullptr);
                causal_conv1d_silu_stateful_cpu(
                    v.data(), decode_host_mat(g.v_conv1d).data(), state.gdp_v_conv[r][gi], vc.data(),
                    rows, v_dim, cfg.gdp.conv_kernel_size,
                    record_gdp_snapshots ? &state.gdp_v_conv_snap[r][gi] : nullptr);

                auto a_log = decode_host_vec(g.a_log);
                auto dt_bias = decode_host_vec(g.dt_bias);
                std::vector<float> log_decay(rows * vh, 0.0f);
                std::vector<float> beta(rows * vh * nh, 0.0f);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    for (std::uint32_t h = 0u; h < vh; ++h) {
                        const float dec_in = d_log[t * vh + h] + dt_bias[h];
                        const float sp = dec_in <= 20.0f ? std::log1p(std::exp(dec_in)) : dec_in;
                        float ld = -std::exp(a_log[h]) * sp;
                        if (cfg.gdp.decay_lower_bound.has_value() && ld < *cfg.gdp.decay_lower_bound) {
                            ld = *cfg.gdp.decay_lower_bound;
                        }
                        log_decay[t * vh + h] = ld;
                        for (std::uint32_t u = 0u; u < nh; ++u) {
                            beta[(t * vh + h) * nh + u] = sigmoid_f32(b_log[(t * vh + h) * nh + u]);
                        }
                    }
                }

                std::vector<float> rec_out(rows * o_dim, 0.0f);
                gdp_recurrence_stateful_cpu(
                    qc.data(), kc.data(), vc.data(), log_decay.data(), beta.data(),
                    state.gdp_ssm[r][gi], rec_out.data(),
                    rows, vh, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim, nh,
                    record_gdp_snapshots ? &state.gdp_ssm_snap[r][gi] : nullptr);

                auto on_w = decode_host_vec(g.o_norm);
                std::vector<float> normed_o(rows * o_dim, 0.0f);
                for (std::uint32_t t = 0u; t < rows; ++t) {
                    for (std::uint32_t h = 0u; h < vh; ++h) {
                        const std::size_t base = (static_cast<std::size_t>(t) * vh + h) * cfg.gdp.v_head_dim;
                        float sum_sq = 0.0f;
                        for (std::uint32_t d = 0u; d < cfg.gdp.v_head_dim; ++d) {
                            const float gd = rec_out[base + d] * silu_f32(gate[base + d]);
                            normed_o[base + d] = gd;
                            sum_sq += gd * gd;
                        }
                        const float inv = 1.0f / std::sqrt(sum_sq / static_cast<float>(cfg.gdp.v_head_dim) + cfg.norm_eps);
                        for (std::uint32_t d = 0u; d < cfg.gdp.v_head_dim; ++d) {
                            normed_o[base + d] = bf16_roundtrip(
                                normed_o[base + d] * inv * on_w[static_cast<std::size_t>(h) * cfg.gdp.v_head_dim + d]);
                        }
                    }
                }
                matmul_f32(normed_o.data(), decode_host_mat(g.wo).data(), mixer_out[r].data(), rows, D, o_dim, true);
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
            const std::size_t ai = static_cast<std::size_t>(spec.attn_state_index);
            std::vector<const SparseMqaHostWeights*> attn_ptrs(tp_size);
            std::vector<std::vector<float>> min_in(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D));
            std::vector<std::vector<float>> rk(tp_size), rv(tp_size), rdk(tp_size);
            for (std::size_t r = 0u; r < tp_size; ++r) {
                attn_ptrs[r] = &ranks[r].blocks[bi].attn;
                auto rl = decode_host_vec(attn_ptrs[r]->connection.read_logit);
                auto an = decode_host_vec(attn_ptrs[r]->attention_norm);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), an.data(),
                    min_in[r].data(), rows, D, S, cfg.norm_eps);
                rk[r] = std::move(state.mqa_k[r][ai]);
                rv[r] = std::move(state.mqa_v[r][ai]);
                if (cfg.dsa.enabled) rdk[r] = std::move(state.dsa_k[r][ai]);
            }
            std::vector<std::vector<float>> mixer_out(
                tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
            run_sparse_mqa_layer_stateful_cpu(
                ranks, attn_ptrs, min_in, rk, rv, rdk, cfg.dsa,
                state.simulate_fp8_kv && cfg.dsa.fp8_kv_cache,
                base_pos, rows, state.dcp_enabled, state.dcp_page_size, mixer_out);
            for (std::size_t r = 0u; r < tp_size; ++r) {
                state.mqa_k[r][ai] = std::move(rk[r]);
                state.mqa_v[r][ai] = std::move(rv[r]);
                if (cfg.dsa.enabled) state.dsa_k[r][ai] = std::move(rdk[r]);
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
            std::vector<const LatentMoeHostWeights*> moe_ptrs(tp_size);
            std::vector<std::vector<float>> fin(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D));
            for (std::size_t r = 0u; r < tp_size; ++r) {
                moe_ptrs[r] = &ranks[r].blocks[bi].moe;
                auto rl = decode_host_vec(moe_ptrs[r]->connection.read_logit);
                auto fn = decode_host_vec(moe_ptrs[r]->ffn_norm);
                wide_residual_read_rms(
                    residual_streams[r].data(), rl.data(), fn.data(),
                    fin[r].data(), rows, D, S, cfg.norm_eps);
            }
            std::vector<std::vector<float>> shared_out, routed_out;
            run_latent_moe_layer_cpu(ranks, moe_ptrs, fin, shortcut_in, rows, shared_out, routed_out);
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& m = ranks[r].blocks[bi].moe;
                auto wl = decode_host_vec(m.connection.write_logit);
                auto retl = decode_host_vec(m.connection.retention_logit);
                wide_residual_write(
                    residual_streams[r].data(), shared_out[r].data(), routed_out[r].data(),
                    wl.data(), retl.data(), cfg.wide_residual.max_forget, rows, D, S);
            }
        }
    }

    TargetStepCpuOutput out{};
    out.wide_readout.assign(static_cast<std::size_t>(rows) * D, 0.0f);
    out.all_logits.assign(static_cast<std::size_t>(rows) * cfg.vocab_size, 0.0f);

    // Save raw wide_residual_readout (before norm.weight) for MTP depth 1!
    {
        auto wr = decode_host_vec(ranks[0].wide_readout_logit);
        for (std::uint32_t t = 0u; t < rows; ++t) {
            const float* row_base = residual_streams[0].data() + static_cast<std::size_t>(t) * S * D;
            for (std::uint32_t d = 0u; d < D; ++d) {
                float mix = 0.0f;
                if (cfg.wide_residual.enabled && S > 1u) {
                    for (std::uint32_t s = 0u; s < S; ++s) {
                        mix += sigmoid_f32(wr[s]) * row_base[static_cast<std::size_t>(s) * D + d];
                    }
                } else {
                    mix = row_base[d];
                }
                out.wide_readout[static_cast<std::size_t>(t) * D + d] = bf16_roundtrip(mix);
            }
        }
    }

    for (std::size_t r = 0u; r < tp_size; ++r) {
        auto wr = decode_host_vec(ranks[r].wide_readout_logit);
        auto fn = decode_host_vec(ranks[r].final_norm);
        std::vector<float> final_h(static_cast<std::size_t>(rows) * D, 0.0f);
        wide_residual_read_rms(
            residual_streams[r].data(), wr.data(), fn.data(),
            final_h.data(), rows, D, S, cfg.norm_eps);
        std::vector<float> local_logits(static_cast<std::size_t>(rows) * ranks[r].tp.local_vocab_size, 0.0f);
        matmul_f32(
            final_h.data(), decode_host_mat(ranks[r].output_weight).data(),
            local_logits.data(), rows, ranks[r].tp.local_vocab_size, D, false);
        for (std::uint32_t t = 0u; t < rows; ++t) {
            std::copy_n(
                local_logits.data() + static_cast<std::size_t>(t) * ranks[r].tp.local_vocab_size,
                ranks[r].tp.local_vocab_size,
                out.all_logits.data() + static_cast<std::size_t>(t) * cfg.vocab_size + ranks[r].tp.vocab_offset);
        }
    }

    state.seq_len = base_pos + rows;
    return out;
}

void commit_verify_state_cpu(
    ShardedCpuState& state,
    std::uint32_t base_pos,
    std::uint32_t total_rows,
    std::uint32_t accepted_drafts) {
    if (accepted_drafts + 1u < total_rows && accepted_drafts < kGdpSnapshotSlots) {
        for (std::size_t r = 0u; r < state.gdp_ssm.size(); ++r) {
            for (std::size_t gi = 0u; gi < state.gdp_ssm[r].size(); ++gi) {
                state.gdp_ssm[r][gi] = state.gdp_ssm_snap[r][gi][accepted_drafts];
                state.gdp_q_conv[r][gi] = state.gdp_q_conv_snap[r][gi][accepted_drafts];
                state.gdp_k_conv[r][gi] = state.gdp_k_conv_snap[r][gi][accepted_drafts];
                state.gdp_v_conv[r][gi] = state.gdp_v_conv_snap[r][gi][accepted_drafts];
            }
        }
    }
    state.seq_len = base_pos + accepted_drafts + 1u;
}

Result<MtpStepCpuOutput> step_mtp_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    ShardedCpuState& state,
    std::span<const std::int32_t> token_ids,
    const float* h_prev,
    bool compute_last_logits) {
    if (ranks.empty() || !ranks[0].mtp.loaded || token_ids.empty() || h_prev == nullptr) {
        return Status::invalid_argument("mistral5: invalid MTP CPU step inputs", __FILE__, __LINE__);
    }
    const Mistral5Config& cfg = ranks[0].config;
    const std::size_t tp_size = ranks.size();
    const std::uint32_t rows = static_cast<std::uint32_t>(token_ids.size());
    const std::uint32_t base_pos = state.mtp_seq_len;
    if (base_pos + rows > state.max_seq_len) {
        return Status::invalid_argument("mistral5: MTP CPU state exceeds max_seq_len", __FILE__, __LINE__);
    }
    const std::uint32_t D = cfg.dim;
    const auto& mtp0 = ranks[0].mtp;
    const DsaConfig& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;

    // 1. e = RMSNorm(embed(tok), mtp_norm_e), h = RMSNorm(h_prev, mtp_norm_h), x = mtp_linear([e, h])
    const std::vector<float> emb = decode_host_mat(ranks[0].tok_embeddings);
    std::vector<float> e_raw(static_cast<std::size_t>(rows) * D, 0.0f);
    for (std::uint32_t t = 0u; t < rows; ++t) {
        const std::uint32_t tok = static_cast<std::uint32_t>(token_ids[t]);
        if (tok >= cfg.vocab_size) {
            return Status::invalid_argument("mistral5: MTP token out of range", __FILE__, __LINE__);
        }
        std::copy_n(emb.data() + static_cast<std::size_t>(tok) * D, D,
                    e_raw.data() + static_cast<std::size_t>(t) * D);
    }
    std::vector<float> e_in(static_cast<std::size_t>(rows) * D, 0.0f);
    std::vector<float> h_in(static_cast<std::size_t>(rows) * D, 0.0f);
    if (mtp0.use_megatron_norm) {
        auto ne = decode_host_vec(mtp0.norm_e);
        auto nh = decode_host_vec(mtp0.norm_h);
        rmsnorm_cpu(e_raw.data(), ne.data(), e_in.data(), rows, D, cfg.norm_eps);
        rmsnorm_cpu(h_prev, nh.data(), h_in.data(), rows, D, cfg.norm_eps);
    } else {
        e_in = e_raw;
        std::copy_n(h_prev, static_cast<std::size_t>(rows) * D, h_in.data());
    }
    std::vector<float> concat(static_cast<std::size_t>(rows) * 2u * D, 0.0f);
    for (std::uint32_t t = 0u; t < rows; ++t) {
        std::copy_n(e_in.data() + static_cast<std::size_t>(t) * D, D,
                    concat.data() + static_cast<std::size_t>(t) * 2u * D);
        std::copy_n(h_in.data() + static_cast<std::size_t>(t) * D, D,
                    concat.data() + static_cast<std::size_t>(t) * 2u * D + D);
    }
    std::vector<float> x(static_cast<std::size_t>(rows) * D, 0.0f);
    matmul_f32(concat.data(), decode_host_mat(mtp0.linear).data(), x.data(), rows, D, 2u * D, true);

    // 2. Single residual stream mtp_layers.0..n_layers-1
    for (std::size_t mi = 0u; mi < mtp0.layers.size(); ++mi) {
        const auto& ml0 = mtp0.layers[mi];
        std::vector<const SparseMqaHostWeights*> attn_ptrs(tp_size);
        std::vector<std::vector<float>> min_in(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D));
        std::vector<std::vector<float>> shortcut_in(tp_size);
        std::vector<std::vector<float>> rk(tp_size), rv(tp_size), rdk(tp_size);

        for (std::size_t r = 0u; r < tp_size; ++r) {
            const auto& ml = ranks[r].mtp.layers[mi];
            attn_ptrs[r] = &ml.attn;
            auto an = decode_host_vec(ml.attn.attention_norm);
            rmsnorm_cpu(x.data(), an.data(), min_in[r].data(), rows, D, cfg.norm_eps);
            if (ml.is_moe && ml.has_shortcut) {
                shortcut_in[r].resize(static_cast<std::size_t>(rows) * D);
                auto spn = decode_host_vec(ml.moe.shortcut_pre_norm);
                rmsnorm_cpu(x.data(), spn.data(), shortcut_in[r].data(), rows, D, cfg.norm_eps);
            }
            rk[r] = std::move(state.mtp_mqa_k[r][mi]);
            rv[r] = std::move(state.mtp_mqa_v[r][mi]);
            if (mdsa.enabled) rdk[r] = std::move(state.mtp_dsa_k[r][mi]);
        }

        std::vector<std::vector<float>> attn_out(
            tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
        run_sparse_mqa_layer_stateful_cpu(
            ranks, attn_ptrs, min_in, rk, rv, rdk, mdsa,
            state.simulate_fp8_kv && mdsa.fp8_kv_cache,
            base_pos, rows, state.dcp_enabled, state.dcp_page_size, attn_out);

        for (std::size_t r = 0u; r < tp_size; ++r) {
            state.mtp_mqa_k[r][mi] = std::move(rk[r]);
            state.mtp_mqa_v[r][mi] = std::move(rv[r]);
            if (mdsa.enabled) state.mtp_dsa_k[r][mi] = std::move(rdk[r]);
        }

        std::vector<float> residual(static_cast<std::size_t>(rows) * D, 0.0f);
        for (std::size_t i = 0u; i < residual.size(); ++i) {
            residual[i] = bf16_roundtrip(x[i] + attn_out[0][i]);
        }

        if (ml0.is_moe) {
            std::vector<const LatentMoeHostWeights*> moe_ptrs(tp_size);
            std::vector<std::vector<float>> fin(tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D));
            for (std::size_t r = 0u; r < tp_size; ++r) {
                moe_ptrs[r] = &ranks[r].mtp.layers[mi].moe;
                auto fn = decode_host_vec(moe_ptrs[r]->ffn_norm);
                rmsnorm_cpu(residual.data(), fn.data(), fin[r].data(), rows, D, cfg.norm_eps);
            }
            std::vector<std::vector<float>> shared_out, routed_out;
            run_latent_moe_layer_cpu(ranks, moe_ptrs, fin, shortcut_in, rows, shared_out, routed_out);
            for (std::size_t i = 0u; i < x.size(); ++i) {
                x[i] = bf16_roundtrip(residual[i] + routed_out[0][i] + shared_out[0][i]);
            }
        } else {
            std::vector<std::vector<float>> ffn_out(
                tp_size, std::vector<float>(static_cast<std::size_t>(rows) * D, 0.0f));
            for (std::size_t r = 0u; r < tp_size; ++r) {
                const auto& f = ranks[r].mtp.layers[mi].dense_ffn;
                const auto& tp = ranks[r].tp;
                auto fn = decode_host_vec(f.ffn_norm);
                std::vector<float> fin(static_cast<std::size_t>(rows) * D);
                rmsnorm_cpu(residual.data(), fn.data(), fin.data(), rows, D, cfg.norm_eps);
                std::vector<float> mid(static_cast<std::size_t>(rows) * tp.local_dense_hidden);
                matmul_f32(fin.data(), decode_host_mat(f.w1).data(), mid.data(), rows, tp.local_dense_hidden, D, true);
                clamped_squared_relu(mid.data(), mid.data(), mid.size(), cfg.squared_relu_tanh_clamp_scale);
                matmul_f32(mid.data(), decode_host_mat(f.w2).data(), ffn_out[r].data(), rows, D, tp.local_dense_hidden, true);
            }
            all_reduce_rank_buffers(ffn_out);
            for (std::size_t i = 0u; i < x.size(); ++i) {
                x[i] = bf16_roundtrip(residual[i] + ffn_out[0][i]);
            }
        }
    }

    // 3. h_out = RMSNorm(x, mtp_norm)
    MtpStepCpuOutput out{};
    out.hidden_out.assign(static_cast<std::size_t>(rows) * D, 0.0f);
    auto mn = decode_host_vec(mtp0.norm);
    rmsnorm_cpu(x.data(), mn.data(), out.hidden_out.data(), rows, D, cfg.norm_eps);

    if (compute_last_logits) {
        out.last_logits.assign(cfg.vocab_size, 0.0f);
        const float* last_h = out.hidden_out.data() + static_cast<std::size_t>(rows - 1u) * D;
        for (std::size_t r = 0u; r < tp_size; ++r) {
            matmul_f32(
                last_h, decode_host_mat(ranks[r].output_weight).data(),
                out.last_logits.data() + ranks[r].tp.vocab_offset,
                1u, ranks[r].tp.local_vocab_size, D, false);
        }
    }

    state.mtp_seq_len = base_pos + rows;
    return out;
}

Result<SpecGenerateCpuResult> speculative_generate_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    std::span<const std::int32_t> prompt,
    std::uint32_t max_new_tokens,
    std::uint32_t max_drafts,
    const runtime::SamplingConfig& sampling,
    bool simulate_fp8_kv,
    bool dcp_enabled,
    std::uint32_t dcp_page_size,
    const std::vector<std::vector<std::int32_t>>* forced_drafts_per_round,
    ShardedCpuState* out_final_state) {
    if (ranks.empty() || prompt.empty() || max_new_tokens == 0u) {
        return Status::invalid_argument("mistral5: invalid speculative_generate_sharded_cpu args", __FILE__, __LINE__);
    }
    const Mistral5Config& cfg = ranks[0].config;
    const std::uint32_t D = cfg.dim;
    const std::uint32_t vocab = cfg.vocab_size;
    const std::uint32_t max_seq = static_cast<std::uint32_t>(prompt.size()) + max_new_tokens + kMistral5MaxMtpDepth + 2u;
    ShardedCpuState state = make_sharded_cpu_state(ranks, max_seq, simulate_fp8_kv, dcp_enabled, dcp_page_size);
    const bool use_mtp = (max_drafts > 0u) && ranks[0].mtp.loaded;

    SpecGenerateCpuResult out{};
    out.generated_tokens.reserve(max_new_tokens);

    // 1. Target Prefill
    auto pf = step_target_sharded_cpu(ranks, state, prompt, false);
    if (!pf.ok()) return pf.status();
    const float* last_logits = pf.value().all_logits.data() + (prompt.size() - 1u) * vocab;
    std::int32_t pending_tok = 0;
    std::uint64_t sample_idx = 0u;
    Status sst = runtime::sample_gumbel_coupled_host(last_logits, vocab, sampling, sample_idx++, pending_tok);
    if (!sst.ok()) return sst;
    out.generated_tokens.push_back(pending_tok);

    std::vector<std::int32_t> pending_mtp_toks;
    std::vector<float> pending_mtp_h;
    if (use_mtp) {
        if (prompt.size() > 1u) {
            auto mp = step_mtp_sharded_cpu(
                ranks, state, prompt.subspan(1u), pf.value().wide_readout.data(), false);
            if (!mp.ok()) return mp.status();
        }
        pending_mtp_toks.push_back(pending_tok);
        pending_mtp_h.assign(
            pf.value().wide_readout.begin() + static_cast<std::ptrdiff_t>((prompt.size() - 1u) * D),
            pf.value().wide_readout.end());
    }

    // 2. Decode / Speculative Verify rounds
    std::size_t round_idx = 0u;
    while (out.generated_tokens.size() < max_new_tokens) {
        const std::uint32_t rem = max_new_tokens - static_cast<std::uint32_t>(out.generated_tokens.size());
        const std::uint32_t k_plan = use_mtp
            ? std::min<std::uint32_t>({max_drafts, rem - 1u, kMistral5MaxMtpDepth})
            : 0u;

        if (k_plan == 0u) {
            const std::array<std::int32_t, 1u> tok_in{pending_tok};
            auto tr = step_target_sharded_cpu(ranks, state, tok_in, false);
            if (!tr.ok()) return tr.status();
            std::int32_t next_tok = 0;
            sst = runtime::sample_gumbel_coupled_host(
                tr.value().all_logits.data(), vocab, sampling, sample_idx++, next_tok);
            if (!sst.ok()) return sst;
            out.generated_tokens.push_back(next_tok);
            pending_tok = next_tok;
            out.stats.record_round(0u, 0u, 0u, 1u, false);
            ++round_idx;
            continue;
        }

        // Draft up to k_plan tokens using MTP
        std::vector<std::int32_t> drafts;
        drafts.reserve(k_plan);
        auto m0 = step_mtp_sharded_cpu(ranks, state, pending_mtp_toks, pending_mtp_h.data(), true);
        if (!m0.ok()) return m0.status();
        const std::uint32_t committed_mtp_len = state.mtp_seq_len;

        std::int32_t d_tok = 0;
        sst = runtime::sample_gumbel_coupled_host(
            m0.value().last_logits.data(), vocab, sampling,
            runtime::spec_step_sample_index(sample_idx, 0u), d_tok);
        if (!sst.ok()) return sst;
        if (forced_drafts_per_round != nullptr && round_idx < forced_drafts_per_round->size() &&
            !(*forced_drafts_per_round)[round_idx].empty()) {
            d_tok = (*forced_drafts_per_round)[round_idx][0];
        }
        drafts.push_back(d_tok);

        const std::size_t first_rows = pending_mtp_toks.size();
        std::vector<float> cur_h(
            m0.value().hidden_out.begin() + static_cast<std::ptrdiff_t>((first_rows - 1u) * D),
            m0.value().hidden_out.end());

        for (std::uint32_t depth = 1u; depth < k_plan; ++depth) {
            const std::array<std::int32_t, 1u> d_in{d_tok};
            auto md = step_mtp_sharded_cpu(ranks, state, d_in, cur_h.data(), true);
            if (!md.ok()) return md.status();
            sst = runtime::sample_gumbel_coupled_host(
                md.value().last_logits.data(), vocab, sampling,
                runtime::spec_step_sample_index(sample_idx, depth), d_tok);
            if (!sst.ok()) return sst;
            if (forced_drafts_per_round != nullptr && round_idx < forced_drafts_per_round->size() &&
                depth < (*forced_drafts_per_round)[round_idx].size()) {
                d_tok = (*forced_drafts_per_round)[round_idx][depth];
            }
            drafts.push_back(d_tok);
            cur_h = md.value().hidden_out;
        }

        // Target Verify T = k_plan + 1 with GDP Snapshot Ring
        std::vector<std::int32_t> verify_toks;
        verify_toks.reserve(k_plan + 1u);
        verify_toks.push_back(pending_tok);
        for (const std::int32_t dt : drafts) verify_toks.push_back(dt);

        const std::uint32_t base_pos = state.seq_len;
        auto vr = step_target_sharded_cpu(ranks, state, verify_toks, /*record_gdp_snapshots=*/true);
        if (!vr.ok()) return vr.status();

        runtime::SpecVerifyResult vres{};
        sst = runtime::verify_gumbel_coupled_chain_host(
            drafts.data(), k_plan, vr.value().all_logits.data(), vocab, vocab,
            sampling, sample_idx, /*bonus_token_enabled=*/true, vres);
        if (!sst.ok()) return sst;

        const std::uint32_t accepted = vres.num_accepted_drafts;
        commit_verify_state_cpu(state, base_pos, k_plan + 1u, accepted);
        state.mtp_seq_len = committed_mtp_len;

        pending_mtp_toks.clear();
        pending_mtp_h.assign(
            vr.value().wide_readout.begin(),
            vr.value().wide_readout.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(accepted + 1u) * D));

        for (const std::int32_t tok : vres.emitted_tokens) {
            out.generated_tokens.push_back(tok);
            pending_mtp_toks.push_back(tok);
            pending_tok = tok;
            ++sample_idx;
        }
        out.round_accepts.push_back(accepted);
        out.stats.record_round(k_plan, k_plan, accepted, accepted + 1u, false);
        ++round_idx;
    }

    if (out_final_state != nullptr) {
        *out_final_state = std::move(state);
    }
    return out;
}

}
