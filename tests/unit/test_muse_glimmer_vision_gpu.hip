#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/models/vision_encoder.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using shelf::bf16_t;
using shelf::fp16_t;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s%s%s\n", name, detail.empty() ? "" : " -> ", detail.c_str());
    }
}

inline float bf16_to_f32(bf16_t v) noexcept {
    uint32_t u = static_cast<uint32_t>(v.data) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bf16_t f32_to_bf16(float f) noexcept {
    return bf16_t{shelf::f32_to_bf16_rne(f)};
}

struct MiniCfg {
    uint32_t num_layers = 4u;
    uint32_t hidden_size = 384u;      // 4 heads * 96 head_dim (exact production head_dim=96!)
    uint32_t intermediate_size = 512u;
    uint32_t num_heads = 4u;
    uint32_t patch_size = 3u;         // patch_dim = 3 * 2 * 9 = 54 (tests non-16-aligned padding -> 64!)
    uint32_t patch_temporal = 2u;
    uint32_t merge_size = 2u;
    uint32_t pos_h = 4u;
    uint32_t pos_w = 4u;
    uint32_t projector_hidden = 256u;
    uint32_t text_hidden = 256u;
    float ln_eps = 1e-5f;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool use_ij = true;
    std::vector<uint8_t> is_full = {0u, 0u, 0u, 1u};

    uint32_t head_dim() const { return hidden_size / num_heads; }
    uint32_t patch_dim() const { return 3u * patch_temporal * patch_size * patch_size; }
    uint32_t merged_dim() const { return hidden_size * merge_size * merge_size; }
};

struct CpuLinear {
    std::vector<float> w;  // [out, in]
    std::vector<float> b;  // [out] or empty
    uint32_t out_d = 0u;
    uint32_t in_d = 0u;
};

struct CpuWeights {
    MiniCfg cfg;
    std::vector<float> patch_w;  // [H, patch_dim]
    std::vector<float> pos_emb;  // [pos_h * pos_w, H]
    std::vector<float> ln_pre_w, ln_pre_b;
    std::vector<float> ln_post_w, ln_post_b;
    struct Block {
        std::vector<float> n1_w, n1_b, n2_w, n2_b;
        CpuLinear q, k, v, proj, fc1, fc2;
    };
    std::vector<Block> blocks;
    CpuLinear a1, a2, vp;
};

void cpu_matmul(const CpuLinear& lin, const std::vector<float>& x, uint32_t rows, std::vector<float>& y) {
    y.assign(static_cast<std::size_t>(rows) * lin.out_d, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * lin.in_d;
        float* yr = y.data() + static_cast<std::size_t>(r) * lin.out_d;
        for (uint32_t o = 0u; o < lin.out_d; ++o) {
            const float* wo = lin.w.data() + static_cast<std::size_t>(o) * lin.in_d;
            double acc = lin.b.empty() ? 0.0 : static_cast<double>(lin.b[o]);
            for (uint32_t k = 0u; k < lin.in_d; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wo[k]);
            }
            yr[o] = static_cast<float>(acc);
        }
    }
}

void cpu_layernorm(
    const std::vector<float>& x,
    const std::vector<float>& w,
    const std::vector<float>& b,
    uint32_t rows,
    uint32_t cols,
    float eps,
    std::vector<float>& y) {
    y.resize(static_cast<std::size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * cols;
        float* yr = y.data() + static_cast<std::size_t>(r) * cols;
        double sum = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) sum += xr[c];
        const double mean = sum / static_cast<double>(cols);
        double var = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            const double d = xr[c] - mean;
            var += d * d;
        }
        const double inv = 1.0 / std::sqrt(var / static_cast<double>(cols) + static_cast<double>(eps));
        for (uint32_t c = 0u; c < cols; ++c) {
            yr[c] = static_cast<float>((xr[c] - mean) * inv * w[c] + b[c]);
        }
    }
}

std::vector<float> cpu_reference_forward(
    const CpuWeights& cw,
    const std::vector<bf16_t>& pixels_bf16,
    const std::vector<uint32_t>& grid_thw) {
    const MiniCfg& c = cw.cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t hd = c.head_dim();
    const uint32_t half_d = hd / 2u;
    const uint32_t quarter_d = hd / 4u;
    const uint32_t m = c.merge_size;
    const uint32_t m2 = m * m;
    const uint32_t num_images = static_cast<uint32_t>(grid_thw.size() / 3u);
    uint32_t N = 0u;
    for (uint32_t i = 0u; i < num_images; ++i) {
        N += grid_thw[i * 3u + 1u] * grid_thw[i * 3u + 2u];
    }

    std::vector<float> pix_f32(pixels_bf16.size());
    for (std::size_t i = 0u; i < pixels_bf16.size(); ++i) pix_f32[i] = bf16_to_f32(pixels_bf16[i]);

    // 1. Patch embedding
    CpuLinear patch_lin{cw.patch_w, {}, H, c.patch_dim()};
    std::vector<float> hidden;
    cpu_matmul(patch_lin, pix_f32, N, hidden);

    // 2. Bilinear pos_embed + sparse window perm + 2D RoPE
    std::vector<uint32_t> sp_perm;
    std::vector<std::pair<uint32_t, uint32_t>> win_segs, full_segs;
    std::vector<float> w_coords, h_coords;

    uint32_t offset = 0u;
    for (uint32_t img = 0u; img < num_images; ++img) {
        const uint32_t gh = grid_thw[img * 3u + 1u];
        const uint32_t gw = grid_thw[img * 3u + 2u];
        const uint32_t flen = gh * gw;
        const uint32_t eh = c.use_ij ? gh : gw;
        const uint32_t ew = c.use_ij ? gw : gh;

        for (uint32_t r = 0u; r < eh; ++r) {
            const float hg = (static_cast<float>(r) + 0.5f) * (static_cast<float>(c.pos_h) / static_cast<float>(eh)) - 0.5f;
            const int flh = static_cast<int>(std::floor(hg));
            const int clh = flh + 1;
            const float fh = hg - static_cast<float>(flh);
            for (uint32_t col = 0u; col < ew; ++col) {
                const float wg = (static_cast<float>(col) + 0.5f) * (static_cast<float>(c.pos_w) / static_cast<float>(ew)) - 0.5f;
                const int flw = static_cast<int>(std::floor(wg));
                const int clw = flw + 1;
                const float fw = wg - static_cast<float>(flw);
                const uint32_t row_idx = offset + r * ew + col;
                const int ys[2] = {flh, clh};
                const int xs[2] = {flw, clw};
                const float wys[2] = {1.0f - fh, fh};
                const float wxs[2] = {1.0f - fw, fw};
                for (int a = 0; a < 2; ++a) {
                    if (ys[a] < 0 || ys[a] >= static_cast<int>(c.pos_h)) continue;
                    for (int b = 0; b < 2; ++b) {
                        if (xs[b] < 0 || xs[b] >= static_cast<int>(c.pos_w)) continue;
                        const float wt = wys[a] * wxs[b];
                        const uint32_t pidx = static_cast<uint32_t>(ys[a]) * c.pos_w + static_cast<uint32_t>(xs[b]);
                        for (uint32_t d = 0u; d < H; ++d) {
                            hidden[static_cast<std::size_t>(row_idx) * H + d] +=
                                wt * cw.pos_emb[static_cast<std::size_t>(pidx) * H + d];
                        }
                    }
                }
            }
        }

        const uint32_t nwh = (gh + c.pos_h - 1u) / c.pos_h;
        const uint32_t nww = (gw + c.pos_w - 1u) / c.pos_w;
        for (uint32_t wy = 0u; wy < nwh; ++wy) {
            for (uint32_t wx = 0u; wx < nww; ++wx) {
                const uint32_t s0 = static_cast<uint32_t>(sp_perm.size());
                for (uint32_t hh = 0u; hh < c.pos_h; ++hh) {
                    const uint32_t gy = wy * c.pos_h + hh;
                    if (gy >= gh) break;
                    for (uint32_t ww = 0u; ww < c.pos_w; ++ww) {
                        const uint32_t gx = wx * c.pos_w + ww;
                        if (gx >= gw) break;
                        sp_perm.push_back(offset + gy * gw + gx);
                        w_coords.push_back(static_cast<float>(gx + 1u));
                        h_coords.push_back(static_cast<float>(gy + 1u));
                    }
                }
                win_segs.push_back({s0, static_cast<uint32_t>(sp_perm.size())});
            }
        }
        full_segs.push_back({offset, offset + flen});
        offset += flen;
    }

    // ln_pre + permute
    std::vector<float> tmp;
    cpu_layernorm(hidden, cw.ln_pre_w, cw.ln_pre_b, N, H, c.ln_eps, tmp);
    hidden.assign(static_cast<std::size_t>(N) * H, 0.0f);
    for (uint32_t i = 0u; i < N; ++i) {
        std::memcpy(hidden.data() + static_cast<std::size_t>(i) * H,
                    tmp.data() + static_cast<std::size_t>(sp_perm[i]) * H, H * sizeof(float));
    }

    std::vector<float> inv_freq(quarter_d);
    for (uint32_t k = 0u; k < quarter_d; ++k) {
        inv_freq[k] = 1.0f / std::pow(c.rope_theta, static_cast<float>(2u * k) / static_cast<float>(half_d));
    }
    std::vector<float> cos_tab(static_cast<std::size_t>(N) * half_d);
    std::vector<float> sin_tab(static_cast<std::size_t>(N) * half_d);
    for (uint32_t i = 0u; i < N; ++i) {
        for (uint32_t k = 0u; k < quarter_d; ++k) {
            const float aw = w_coords[i] * inv_freq[k];
            const float ah = h_coords[i] * inv_freq[k];
            cos_tab[i * half_d + k] = std::cos(aw);
            sin_tab[i * half_d + k] = std::sin(aw);
            cos_tab[i * half_d + quarter_d + k] = std::cos(ah);
            sin_tab[i * half_d + quarter_d + k] = std::sin(ah);
        }
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> normed, q, k, v, attn_out, proj_out, mlp_h, mlp_out;
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        const auto& blk = cw.blocks[l];
        cpu_layernorm(hidden, blk.n1_w, blk.n1_b, N, H, c.ln_eps, normed);
        cpu_matmul(blk.q, normed, N, q);
        cpu_matmul(blk.k, normed, N, k);
        cpu_matmul(blk.v, normed, N, v);
        // Apply 2D NEOX RoPE
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t h = 0u; h < c.num_heads; ++h) {
                const std::size_t base = static_cast<std::size_t>(r) * H + h * hd;
                for (uint32_t d = 0u; d < half_d; ++d) {
                    const float cs = cos_tab[r * half_d + d];
                    const float sn = sin_tab[r * half_d + d];
                    const float q1 = q[base + d], q2 = q[base + d + half_d];
                    q[base + d] = q1 * cs - q2 * sn;
                    q[base + d + half_d] = q2 * cs + q1 * sn;
                    const float k1 = k[base + d], k2 = k[base + d + half_d];
                    k[base + d] = k1 * cs - k2 * sn;
                    k[base + d + half_d] = k2 * cs + k1 * sn;
                }
            }
        }
        attn_out.assign(static_cast<std::size_t>(N) * H, 0.0f);
        const auto& segs = c.is_full[l] ? full_segs : win_segs;
        for (const auto& [s0, s1] : segs) {
            for (uint32_t h = 0u; h < c.num_heads; ++h) {
                for (uint32_t qi = s0; qi < s1; ++qi) {
                    std::vector<double> scores(s1 - s0);
                    double mx = -1e30;
                    for (uint32_t ki = s0; ki < s1; ++ki) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < hd; ++d) {
                            dot += static_cast<double>(q[qi * H + h * hd + d]) *
                                   static_cast<double>(k[ki * H + h * hd + d]);
                        }
                        scores[ki - s0] = dot * scale;
                        mx = std::max(mx, scores[ki - s0]);
                    }
                    double sum_e = 0.0;
                    for (double& sc : scores) {
                        sc = std::exp(sc - mx);
                        sum_e += sc;
                    }
                    for (uint32_t d = 0u; d < hd; ++d) {
                        double acc = 0.0;
                        for (uint32_t ki = s0; ki < s1; ++ki) {
                            acc += (scores[ki - s0] / sum_e) * v[ki * H + h * hd + d];
                        }
                        attn_out[qi * H + h * hd + d] = static_cast<float>(acc);
                    }
                }
            }
        }
        cpu_matmul(blk.proj, attn_out, N, proj_out);
        for (std::size_t i = 0u; i < hidden.size(); ++i) hidden[i] += proj_out[i];

        cpu_layernorm(hidden, blk.n2_w, blk.n2_b, N, H, c.ln_eps, normed);
        cpu_matmul(blk.fc1, normed, N, mlp_h);
        for (float& x : mlp_h) x = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
        cpu_matmul(blk.fc2, mlp_h, N, mlp_out);
        for (std::size_t i = 0u; i < hidden.size(); ++i) hidden[i] += mlp_out[i];
    }

    // Un-permute + ln_post
    std::vector<float> raster(static_cast<std::size_t>(N) * H);
    for (uint32_t i = 0u; i < N; ++i) {
        std::memcpy(raster.data() + static_cast<std::size_t>(sp_perm[i]) * H,
                    hidden.data() + static_cast<std::size_t>(i) * H, H * sizeof(float));
    }
    cpu_layernorm(raster, cw.ln_post_w, cw.ln_post_b, N, H, c.ln_eps, tmp);

    // Pixel shuffle (channel-outer, spatial-inner)
    const uint32_t n_out = N / m2;
    std::vector<float> merged(static_cast<std::size_t>(n_out) * H * m2, 0.0f);
    offset = 0u;
    uint32_t o_cursor = 0u;
    for (uint32_t img = 0u; img < num_images; ++img) {
        const uint32_t gh = grid_thw[img * 3u + 1u];
        const uint32_t gw = grid_thw[img * 3u + 2u];
        for (uint32_t bh = 0u; bh < gh / m; ++bh) {
            for (uint32_t bw = 0u; bw < gw / m; ++bw) {
                for (uint32_t ch = 0u; ch < H; ++ch) {
                    for (uint32_t mh = 0u; mh < m; ++mh) {
                        for (uint32_t mw = 0u; mw < m; ++mw) {
                            const uint32_t src = offset + (bh * m + mh) * gw + (bw * m + mw);
                            merged[static_cast<std::size_t>(o_cursor) * H * m2 + ch * m2 + mh * m + mw] =
                                tmp[static_cast<std::size_t>(src) * H + ch];
                        }
                    }
                }
                ++o_cursor;
            }
        }
        offset += gh * gw;
    }

    // Adapter + projection + perception_emb_norm
    std::vector<float> y1, y2, y3;
    cpu_matmul(cw.a1, merged, n_out, y1);
    for (float& x : y1) x = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
    cpu_matmul(cw.a2, y1, n_out, y2);
    for (float& x : y2) x = 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
    cpu_matmul(cw.vp, y2, n_out, y3);
    for (uint32_t r = 0u; r < n_out; ++r) {
        float* row = y3.data() + static_cast<std::size_t>(r) * c.text_hidden;
        double sum_sq = 0.0;
        for (uint32_t d = 0u; d < c.text_hidden; ++d) sum_sq += static_cast<double>(row[d]) * row[d];
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(c.text_hidden) + c.rms_eps);
        for (uint32_t d = 0u; d < c.text_hidden; ++d) row[d] = static_cast<float>(row[d] * inv);
    }
    return y3;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

// Build a synthetic checkpoint (either BF16 or 6-bit EXL3-INT8 mul24) and return exact dequantized CPU weights.
CpuWeights write_synthetic_checkpoint(const fs::path& dir, const MiniCfg& c, bool use_exl3, uint32_t seed) {
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json");
        f << "{\n"
          << "  \"architectures\": [\"MuseGlimmerForConditionalGeneration\"],\n"
          << "  \"model_type\": \"muse_glimmer\",\n"
          << "  \"out_hidden_size\": " << c.merged_dim() << ",\n"
          << "  \"projector_hidden_act\": \"gelu\",\n"
          << "  \"projector_hidden_size\": " << c.projector_hidden << ",\n"
          << "  \"text_config\": {\"hidden_size\": " << c.text_hidden << ", \"rms_norm_eps\": " << c.rms_eps << "},\n"
          << "  \"vision_config\": {\n"
          << "    \"model_type\": \"muse_glimmer_vision\",\n"
          << "    \"hidden_act\": \"gelu\",\n"
          << "    \"hidden_size\": " << c.hidden_size << ",\n"
          << "    \"intermediate_size\": " << c.intermediate_size << ",\n"
          << "    \"layer_norm_eps\": " << c.ln_eps << ",\n"
          << "    \"layer_types\": [";
        for (std::size_t i = 0u; i < c.is_full.size(); ++i) {
            if (i > 0u) f << ", ";
            f << (c.is_full[i] ? "\"full_attention\"" : "\"window_attention\"");
        }
        f << "],\n"
          << "    \"max_position_embeddings\": " << (c.pos_h * c.pos_w) << ",\n"
          << "    \"merge_size\": " << c.merge_size << ",\n"
          << "    \"num_attention_heads\": " << c.num_heads << ",\n"
          << "    \"num_hidden_layers\": " << c.num_layers << ",\n"
          << "    \"patch_size\": " << c.patch_size << ",\n"
          << "    \"patch_temporal\": " << c.patch_temporal << ",\n"
          << "    \"pos_emb_height\": " << c.pos_h << ",\n"
          << "    \"pos_emb_width\": " << c.pos_w << ",\n"
          << "    \"rope_parameters\": {\"rope_theta\": " << c.rope_theta << "},\n"
          << "    \"use_ij_pos_encoding\": " << (c.use_ij ? "true" : "false") << "\n"
          << "  }\n}\n";
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm_dist(0.0f, 0.08f);
    std::uniform_real_distribution<float> ln_w_dist(0.85f, 1.15f);
    std::uniform_real_distribution<float> bias_dist(-0.05f, 0.05f);

    auto wres = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    check(wres.ok(), "writer_create");
    auto writer = wres.release();
    struct Entry {
        std::string name;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> entries;

    auto add_bf16 = [&](const std::string& name, const std::vector<float>& vals, std::vector<std::size_t> shape) {
        std::vector<bf16_t> bvals(vals.size());
        for (std::size_t i = 0u; i < vals.size(); ++i) bvals[i] = f32_to_bf16(vals[i]);
        check(writer.plan_tensor(name, shelf::io::SType::BF16, shape).ok(), name.c_str());
        std::vector<uint8_t> raw(bvals.size() * 2u);
        std::memcpy(raw.data(), bvals.data(), raw.size());
        entries.push_back({name, std::move(raw)});
        std::vector<float> rounded(vals.size());
        for (std::size_t i = 0u; i < vals.size(); ++i) rounded[i] = bf16_to_f32(bvals[i]);
        return rounded;
    };

    auto make_linear = [&](const std::string& prefix, uint32_t out_d, uint32_t in_d, bool has_bias) -> CpuLinear {
        CpuLinear lin;
        lin.out_d = out_d;
        lin.in_d = in_d;
        if (has_bias) {
            std::vector<float> b(out_d);
            for (float& x : b) x = bias_dist(rng);
            lin.b = add_bf16(prefix + ".bias", b, {out_d});
        }
        if (!use_exl3) {
            std::vector<float> w(static_cast<std::size_t>(out_d) * in_d);
            for (float& x : w) x = norm_dist(rng);
            lin.w = add_bf16(prefix + ".weight", w, {out_d, in_d});
            return lin;
        }
        // Build random valid 6-bit EXL3 trellis + suh + svh and dequantize exact CPU reference!
        const uint32_t kt = in_d / 16u;
        const uint32_t nt = out_d / 16u;
        const uint32_t stride16 = 6u * 16u;
        std::vector<uint16_t> trellis(static_cast<std::size_t>(kt) * nt * stride16);
        for (uint16_t& v : trellis) v = static_cast<uint16_t>(rng() & 0xFFFFu);
        std::vector<fp16_t> suh(in_d), svh(out_d);
        for (fp16_t& s : suh) s = shelf::f32_to_fp16((rng() & 1u) ? 1.0f : -1.0f);
        for (fp16_t& s : svh) s = shelf::f32_to_fp16(((rng() & 1u) ? 1.0f : -1.0f) * 0.08f);
        const uint32_t mul1 = 0x00DCD12Du;

        check(writer.plan_tensor(prefix + ".trellis", shelf::io::SType::I16, {kt, nt, stride16}).ok(), "plan_trellis");
        check(writer.plan_tensor(prefix + ".suh", shelf::io::SType::F16, {in_d}).ok(), "plan_suh");
        check(writer.plan_tensor(prefix + ".svh", shelf::io::SType::F16, {out_d}).ok(), "plan_svh");
        check(writer.plan_tensor(prefix + ".mul1", shelf::io::SType::I32, {}).ok(), "plan_mul1");

        auto push_raw = [&](const std::string& n, const void* ptr, std::size_t bytes) {
            std::vector<uint8_t> raw(bytes);
            std::memcpy(raw.data(), ptr, bytes);
            entries.push_back({n, std::move(raw)});
        };
        push_raw(prefix + ".trellis", trellis.data(), trellis.size() * sizeof(uint16_t));
        push_raw(prefix + ".suh", suh.data(), suh.size() * sizeof(fp16_t));
        push_raw(prefix + ".svh", svh.data(), svh.size() * sizeof(fp16_t));
        push_raw(prefix + ".mul1", &mul1, sizeof(uint32_t));

        // Exact EXL3-INT8 mul24 CPU dequantize -> [out_d, in_d]
        std::vector<int8_t> dense_kn(static_cast<std::size_t>(in_d) * out_d, 0);
        constexpr uint32_t kRate = 12u;  // 2 * 6 bits
        for (uint32_t kti = 0u; kti < kt; ++kti) {
            for (uint32_t nti = 0u; nti < nt; ++nti) {
                const uint16_t* tile = trellis.data() +
                    (static_cast<std::size_t>(kti) * nt + nti) * stride16;
                uint32_t words[48];
                std::memcpy(words, tile, sizeof(words));
                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t start = ((t + 1u) * kRate / 2u + 128u * kRate - 16u) % (128u * kRate);
                    const uint32_t w0 = start / 32u;
                    const uint32_t w1 = (w0 + 1u) % (4u * kRate);
                    const uint32_t shift_r = 48u - (start % 32u);
                    const uint64_t pair = (static_cast<uint64_t>(words[w0]) << 32u) | words[w1];
                    const uint32_t state = static_cast<uint32_t>((pair >> shift_r) & 0xFFFFu);
                    const uint32_t prod = state * mul1;
                    const int32_t total = static_cast<int32_t>(
                        (prod & 255u) + ((prod >> 8u) & 255u) +
                        ((prod >> 16u) & 255u) + ((prod >> 24u) & 255u));
                    const int8_t code = static_cast<int8_t>((total - 509) >> 2);
                    const uint32_t half = t / 128u;
                    const uint32_t rem = t % 128u;
                    const uint32_t col_in_tile = rem / 8u;
                    const uint32_t row_in_half = rem % 8u;
                    const uint32_t k_idx = kti * 16u + half * 8u + row_in_half;
                    const uint32_t n_idx = nti * 16u + col_in_tile;
                    dense_kn[static_cast<std::size_t>(k_idx) * out_d + n_idx] = code;
                }
            }
        }
        // Apply H128 along K, multiply suh, apply H128 along N, multiply svh
        const float s0 = 4.0f * 887.0f / 131072.0f;
        std::vector<float> mat(static_cast<std::size_t>(in_d) * out_d);
        for (std::size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<float>(dense_kn[i]) * s0;

        auto fwht128 = [](float* ptr, std::size_t stride) {
            float buf[128];
            for (int i = 0; i < 128; ++i) buf[i] = ptr[static_cast<std::size_t>(i) * stride];
            for (int len = 1; len < 128; len <<= 1) {
                for (int i = 0; i < 128; i += len * 2) {
                    for (int j = 0; j < len; ++j) {
                        const float u = buf[i + j];
                        const float v = buf[i + j + len];
                        buf[i + j] = u + v;
                        buf[i + j + len] = u - v;
                    }
                }
            }
            const float inv = 1.0f / std::sqrt(128.0f);
            for (int i = 0; i < 128; ++i) ptr[static_cast<std::size_t>(i) * stride] = buf[i] * inv;
        };

        for (uint32_t k0 = 0u; k0 < in_d; k0 += 128u) {
            for (uint32_t n = 0u; n < out_d; ++n) {
                fwht128(mat.data() + static_cast<std::size_t>(k0) * out_d + n, out_d);
            }
        }
        for (uint32_t k = 0u; k < in_d; ++k) {
            const float sk = shelf::fp16_to_f32(suh[k]);
            for (uint32_t n = 0u; n < out_d; ++n) mat[static_cast<std::size_t>(k) * out_d + n] *= sk;
        }
        for (uint32_t k = 0u; k < in_d; ++k) {
            for (uint32_t n0 = 0u; n0 < out_d; n0 += 128u) {
                fwht128(mat.data() + static_cast<std::size_t>(k) * out_d + n0, 1u);
            }
        }
        lin.w.resize(static_cast<std::size_t>(out_d) * in_d);
        for (uint32_t n = 0u; n < out_d; ++n) {
            const float sn = shelf::fp16_to_f32(svh[n]);
            for (uint32_t k = 0u; k < in_d; ++k) {
                lin.w[static_cast<std::size_t>(n) * in_d + k] =
                    mat[static_cast<std::size_t>(k) * out_d + n] * sn;
            }
        }
        return lin;
    };

    CpuWeights cw;
    cw.cfg = c;
    {
        std::vector<float> pw(static_cast<std::size_t>(c.hidden_size) * c.patch_dim());
        for (float& x : pw) x = norm_dist(rng);
        cw.patch_w = add_bf16("model.vision_tower.patch_embedder.patch_embedding.weight",
                              pw, {c.hidden_size, c.patch_dim()});
        std::vector<float> pe(static_cast<std::size_t>(c.pos_h) * c.pos_w * c.hidden_size);
        for (float& x : pe) x = norm_dist(rng);
        cw.pos_emb = add_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight",
                              pe, {c.pos_h * c.pos_w, c.hidden_size});

        std::vector<float> lw(c.hidden_size), lb(c.hidden_size);
        for (float& x : lw) x = ln_w_dist(rng);
        for (float& x : lb) x = bias_dist(rng);
        cw.ln_pre_w = add_bf16("model.vision_tower.ln_pre.weight", lw, {c.hidden_size});
        cw.ln_pre_b = add_bf16("model.vision_tower.ln_pre.bias", lb, {c.hidden_size});
        for (float& x : lw) x = ln_w_dist(rng);
        for (float& x : lb) x = bias_dist(rng);
        cw.ln_post_w = add_bf16("model.vision_tower.ln_post.weight", lw, {c.hidden_size});
        cw.ln_post_b = add_bf16("model.vision_tower.ln_post.bias", lb, {c.hidden_size});
    }

    cw.blocks.resize(c.num_layers);
    for (uint32_t i = 0u; i < c.num_layers; ++i) {
        const std::string bp = "model.vision_tower.layers." + std::to_string(i);
        auto& blk = cw.blocks[i];
        std::vector<float> lw(c.hidden_size), lb(c.hidden_size);
        for (float& x : lw) x = ln_w_dist(rng);
        for (float& x : lb) x = bias_dist(rng);
        blk.n1_w = add_bf16(bp + ".norm1.weight", lw, {c.hidden_size});
        blk.n1_b = add_bf16(bp + ".norm1.bias", lb, {c.hidden_size});
        for (float& x : lw) x = ln_w_dist(rng);
        for (float& x : lb) x = bias_dist(rng);
        blk.n2_w = add_bf16(bp + ".norm2.weight", lw, {c.hidden_size});
        blk.n2_b = add_bf16(bp + ".norm2.bias", lb, {c.hidden_size});
        blk.q = make_linear(bp + ".attn.q_proj", c.hidden_size, c.hidden_size, true);
        blk.k = make_linear(bp + ".attn.k_proj", c.hidden_size, c.hidden_size, true);
        blk.v = make_linear(bp + ".attn.v_proj", c.hidden_size, c.hidden_size, true);
        blk.proj = make_linear(bp + ".attn.proj", c.hidden_size, c.hidden_size, true);
        blk.fc1 = make_linear(bp + ".mlp.fc1", c.intermediate_size, c.hidden_size, true);
        blk.fc2 = make_linear(bp + ".mlp.fc2", c.hidden_size, c.intermediate_size, true);
    }
    cw.a1 = make_linear("model.vision_adapter.fc1", c.projector_hidden, c.merged_dim(), false);
    cw.a2 = make_linear("model.vision_adapter.fc2", c.projector_hidden, c.projector_hidden, false);
    cw.vp = make_linear("model.vision_projection", c.text_hidden, c.projector_hidden, false);

    check(writer.write_header().ok(), "write_header");
    for (const auto& e : entries) {
        check(writer.write_tensor(e.name, e.bytes.data(), e.bytes.size()).ok(), e.name.c_str());
    }
    check(writer.finish().ok(), "writer_finish");
    return cw;
}

void run_parity_case(
    const fs::path& tmp,
    const char* tag,
    const MiniCfg& c,
    bool use_exl3,
    uint32_t chunk_max_patches,
    const std::vector<uint32_t>& grid_thw,
    double min_cos,
    uint32_t seed) {
    const fs::path dir = tmp / tag;
    CpuWeights cw = write_synthetic_checkpoint(dir, c, use_exl3, seed);

    auto plan_res = shelf::models::VisionEncoderSession::plan_reserve(
        dir.string(), c.text_hidden, chunk_max_patches);
    check(plan_res.ok() && plan_res.value().enabled && !plan_res.value().uses_mrope, tag);
    if (!plan_res.ok()) return;

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "hipStreamCreate");

    const uint32_t num_images = static_cast<uint32_t>(grid_thw.size() / 3u);
    uint32_t num_patches = 0u;
    uint32_t out_rows = 0u;
    for (uint32_t i = 0u; i < num_images; ++i) {
        const uint32_t gh = grid_thw[i * 3u + 1u];
        const uint32_t gw = grid_thw[i * 3u + 2u];
        num_patches += gh * gw;
        out_rows += (gh / c.merge_size) * (gw / c.merge_size);
    }

    std::mt19937 prng(seed + 999u);
    std::uniform_real_distribution<float> pdist(-1.0f, 1.0f);
    std::vector<bf16_t> pixels(static_cast<std::size_t>(num_patches) * c.patch_dim());
    for (bf16_t& x : pixels) x = f32_to_bf16(pdist(prng));

    auto run_once = [&](bool check_parity) {
        auto arena_res = shelf::gpu::GpuArena::create(
            0, plan_res.value().reserve_bytes + 8u * 1024u * 1024u);
        check(arena_res.ok(), "arena_create");
        if (!arena_res.ok()) return;
        auto arena = arena_res.release();
        auto enc_res = shelf::models::VisionEncoderSession::create(
            dir.string(), arena, stream, c.text_hidden, chunk_max_patches);
        check(enc_res.ok(), "encoder_create", enc_res.ok() ? "" : enc_res.status().message());
        if (!enc_res.ok()) return;
        auto enc = enc_res.release();

        bf16_t* out_dev = nullptr;
        const std::size_t out_bytes = static_cast<std::size_t>(out_rows) * c.text_hidden * sizeof(bf16_t);
        check(hipMalloc(reinterpret_cast<void**>(&out_dev), out_bytes) == hipSuccess, "hipMalloc_out");

        double encode_ms = 0.0;
        shelf::Status st = enc->encode(
            pixels.data(), num_patches, grid_thw.data(), num_images,
            out_dev, out_rows, stream, &encode_ms);
        check(st.ok(), tag, st.ok() ? "" : st.message());
        if (check_parity && st.ok()) {
            std::vector<bf16_t> gpu_bf16(static_cast<std::size_t>(out_rows) * c.text_hidden);
            check(hipMemcpy(gpu_bf16.data(), out_dev, out_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "hipMemcpy_out");
            std::vector<float> gpu_f32(gpu_bf16.size());
            for (std::size_t i = 0u; i < gpu_bf16.size(); ++i) gpu_f32[i] = bf16_to_f32(gpu_bf16[i]);

            std::vector<float> cpu_f32 = cpu_reference_forward(cw, pixels, grid_thw);
            const double cos = cosine_sim(gpu_f32, cpu_f32);
            double max_abs = 0.0;
            for (std::size_t i = 0u; i < cpu_f32.size(); ++i) {
                max_abs = std::max(max_abs, std::abs(static_cast<double>(gpu_f32[i]) - cpu_f32[i]));
            }
            std::printf("  [%s] rows=%u cos=%.6f max_abs=%.5f encode_ms=%.2f\n",
                        tag, out_rows, cos, max_abs, encode_ms);
            check(cos >= min_cos, tag, "cos=" + std::to_string(cos));

            // Verify explicit video (grid_t=2) rejection
            const uint32_t bad_video_grid[3] = {2u, 2u, 2u};
            shelf::Status vst = enc->encode(
                pixels.data(), 8u, bad_video_grid, 1u, out_dev, 2u, stream);
            check(!vst.ok() && vst.code() == shelf::Status::Code::unsupported, "reject_video_grid_t2");
        }

        (void)hipFree(out_dev);
        (void)hipStreamSynchronize(stream);
    };

    // First cycle verifies parity and warms one-time ROCm/hipBLASLt module state.
    run_once(true);

    // Second cycle verifies zero steady-state VRAM leak across full create/encode/destroy lifecycle.
    std::size_t free_before = 0u, total_mem = 0u;
    (void)hipMemGetInfo(&free_before, &total_mem);
    run_once(false);

    (void)hipStreamDestroy(stream);

    std::size_t free_after = 0u;
    (void)hipMemGetInfo(&free_after, &total_mem);
    const int64_t leak = static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
    std::printf("  [%s] vram_delta_bytes=%lld\n", tag, static_cast<long long>(leak));
    check(leak <= 64 * 1024, "zero_vram_leak", "delta=" + std::to_string(leak));
}

void run_pipelined_pp2_case(
    const fs::path& tmp,
    const char* tag,
    const MiniCfg& c,
    bool use_exl3,
    uint32_t chunk_max_patches,
    const std::vector<uint32_t>& grid_thw,
    uint32_t seed) {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count < 2) {
        std::printf("  [%s] skipped (device_count=%d)\n", tag, dev_count);
        return;
    }
    const fs::path dir = tmp / tag;
    (void)write_synthetic_checkpoint(dir, c, use_exl3, seed);

    auto plan1_res = shelf::models::VisionEncoderSession::plan_reserve(
        dir.string(), c.text_hidden, chunk_max_patches, 1u);
    auto plan2_res = shelf::models::VisionEncoderSession::plan_reserve(
        dir.string(), c.text_hidden, chunk_max_patches, 2u);
    check(plan1_res.ok() && plan2_res.ok(), "pp2_plan_reserve");
    if (!plan1_res.ok() || !plan2_res.ok()) return;
    const auto& p2 = plan2_res.value();
    check(p2.rank_reserve_bytes.size() == 2u &&
              p2.rank_reserve_bytes[0] > 0u && p2.rank_reserve_bytes[1] > 0u &&
              p2.pipeline_split_layer > 0u && p2.pipeline_split_layer < c.num_layers,
          "pp2_split_balance");

    const uint32_t num_images = static_cast<uint32_t>(grid_thw.size() / 3u);
    uint32_t num_patches = 0u;
    uint32_t out_rows = 0u;
    for (uint32_t i = 0u; i < num_images; ++i) {
        const uint32_t gh = grid_thw[i * 3u + 1u];
        const uint32_t gw = grid_thw[i * 3u + 2u];
        num_patches += gh * gw;
        out_rows += (gh / c.merge_size) * (gw / c.merge_size);
    }
    std::mt19937 prng(seed + 777u);
    std::uniform_real_distribution<float> pdist(-1.0f, 1.0f);
    std::vector<bf16_t> pixels(static_cast<std::size_t>(num_patches) * c.patch_dim());
    for (bf16_t& x : pixels) x = f32_to_bf16(pdist(prng));

    hipStream_t s0 = nullptr, s1 = nullptr;
    check(hipSetDevice(0) == hipSuccess && hipStreamCreate(&s0) == hipSuccess, "pp2_stream0");
    check(hipSetDevice(1) == hipSuccess && hipStreamCreate(&s1) == hipSuccess, "pp2_stream1");
    (void)hipSetDevice(0);

    const std::size_t out_bytes =
        static_cast<std::size_t>(out_rows) * c.text_hidden * sizeof(bf16_t);
    std::vector<bf16_t> ref_bf16(static_cast<std::size_t>(out_rows) * c.text_hidden);
    {
        auto a0 = shelf::gpu::GpuArena::create(
            0, plan1_res.value().reserve_bytes + 8u * 1024u * 1024u);
        check(a0.ok(), "pp2_ref_arena");
        if (!a0.ok()) return;
        auto arena0 = a0.release();
        auto enc_res = shelf::models::VisionEncoderSession::create(
            dir.string(), arena0, s0, c.text_hidden, chunk_max_patches);
        check(enc_res.ok(), "pp2_ref_create");
        if (!enc_res.ok()) return;
        bf16_t* out_dev = nullptr;
        check(hipMalloc(reinterpret_cast<void**>(&out_dev), out_bytes) == hipSuccess, "pp2_ref_out");
        check(enc_res.value()->encode(
                  pixels.data(), num_patches, grid_thw.data(), num_images, out_dev, out_rows, s0)
                  .ok(),
              "pp2_ref_encode");
        check(hipMemcpy(ref_bf16.data(), out_dev, out_bytes, hipMemcpyDeviceToHost) == hipSuccess,
              "pp2_ref_d2h");
        (void)hipFree(out_dev);
        (void)hipStreamSynchronize(s0);
    }

    auto run_pp2 = [&](bool verify_exact) {
        auto a0 = shelf::gpu::GpuArena::create(0, p2.rank_reserve_bytes[0] + 8u * 1024u * 1024u);
        auto a1 = shelf::gpu::GpuArena::create(1, p2.rank_reserve_bytes[1] + 8u * 1024u * 1024u);
        check(a0.ok() && a1.ok(), "pp2_arenas");
        if (!a0.ok() || !a1.ok()) return;
        auto arena0 = a0.release();
        auto arena1 = a1.release();
        const shelf::models::VisionRankTarget targets[2] = {
            {0, &arena0, s0},
            {1, &arena1, s1},
        };
        auto enc_res = shelf::models::VisionEncoderSession::create_for_ranks(
            dir.string(), targets, c.text_hidden, chunk_max_patches);
        check(enc_res.ok(), "pp2_create", enc_res.ok() ? "" : enc_res.status().message());
        if (!enc_res.ok()) return;
        auto enc = enc_res.release();
        check(enc->is_pipelined() && enc->stage_arena_bytes(0u) > 0u &&
                  enc->stage_arena_bytes(1u) > 0u,
              "pp2_active_stages");

        (void)hipSetDevice(0);
        bf16_t* out_dev = nullptr;
        check(hipMalloc(reinterpret_cast<void**>(&out_dev), out_bytes) == hipSuccess, "pp2_out");
        double encode_ms = 0.0;
        shelf::Status st = enc->encode(
            pixels.data(), num_patches, grid_thw.data(), num_images,
            out_dev, out_rows, s0, &encode_ms);
        check(st.ok(), tag, st.ok() ? "" : st.message());
        if (verify_exact && st.ok()) {
            std::vector<bf16_t> got_bf16(ref_bf16.size());
            check(hipMemcpy(got_bf16.data(), out_dev, out_bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "pp2_d2h");
            std::size_t mismatches = 0u;
            for (std::size_t i = 0u; i < ref_bf16.size(); ++i) {
                if (got_bf16[i].data != ref_bf16[i].data) ++mismatches;
            }
            std::printf("  [%s] split=%u r0=%.2fMiB r1=%.2fMiB exact_mismatches=%zu encode_ms=%.2f\n",
                        tag, enc->pipeline_split_layer(),
                        static_cast<double>(enc->stage_arena_bytes(0u)) / (1024.0 * 1024.0),
                        static_cast<double>(enc->stage_arena_bytes(1u)) / (1024.0 * 1024.0),
                        mismatches, encode_ms);
            check(mismatches == 0u, "pp2_exact_parity", "mismatches=" + std::to_string(mismatches));
        }
        (void)hipFree(out_dev);
        (void)hipSetDevice(0);
        (void)hipStreamSynchronize(s0);
        (void)hipSetDevice(1);
        (void)hipStreamSynchronize(s1);
        (void)hipSetDevice(0);
    };

    run_pp2(true);
    std::size_t free0_before = 0u, free1_before = 0u, tot = 0u;
    (void)hipSetDevice(0);
    (void)hipMemGetInfo(&free0_before, &tot);
    (void)hipSetDevice(1);
    (void)hipMemGetInfo(&free1_before, &tot);
    run_pp2(false);
    std::size_t free0_after = 0u, free1_after = 0u;
    (void)hipSetDevice(0);
    (void)hipMemGetInfo(&free0_after, &tot);
    (void)hipSetDevice(1);
    (void)hipMemGetInfo(&free1_after, &tot);
    (void)hipSetDevice(0);
    (void)hipStreamDestroy(s0);
    (void)hipSetDevice(1);
    (void)hipStreamDestroy(s1);
    (void)hipSetDevice(0);
    const int64_t leak0 = static_cast<int64_t>(free0_before) - static_cast<int64_t>(free0_after);
    const int64_t leak1 = static_cast<int64_t>(free1_before) - static_cast<int64_t>(free1_after);
    std::printf("  [%s] vram_delta_bytes r0=%lld r1=%lld\n",
                tag, static_cast<long long>(leak0), static_cast<long long>(leak1));
    check(leak0 <= 64 * 1024 && leak1 <= 64 * 1024, "pp2_zero_vram_leak");
}

}  // namespace

int main() {
    std::string tmpl = (fs::temp_directory_path() / "shelf_muse_vision_gpu_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    char* created = ::mkdtemp(tmpl_buf.data());
    if (created == nullptr) {
        std::perror("mkdtemp");
        return 1;
    }
    fs::path tmp(created);
    std::error_code ec;

    // 1. BF16 head_dim=96, multi-window non-square (6x8 with 4x4 windows), use_ij=true
    {
        MiniCfg c{};
        run_parity_case(tmp, "bf16_hd96_ij_multiwin", c, false, 64u, {1u, 6u, 8u}, 0.9995, 101u);
    }
    // 2. BF16 head_dim=96, use_ij=false (1.0 swapped xy), non-square (6x4)
    {
        MiniCfg c{};
        c.use_ij = false;
        run_parity_case(tmp, "bf16_hd96_xy_nonsq", c, false, 64u, {1u, 6u, 4u}, 0.9995, 202u);
    }
    // 3. BF16 multi-image + boundary minimum resolution (2x2) + (6x4)
    {
        MiniCfg c{};
        run_parity_case(tmp, "bf16_multi_img_boundary", c, false, 64u, {1u, 2u, 2u, 1u, 6u, 4u}, 0.9995, 303u);
    }
    // 4. Oversized temp workspace fallback (chunk_max_patches=16, input=48 patches)
    {
        MiniCfg c{};
        run_parity_case(tmp, "bf16_oversized_tmp_ws", c, false, 16u, {1u, 6u, 8u}, 0.9995, 404u);
    }
    // 5. 6-bit EXL3-INT8 mul24 head_dim=96, multi-window (6x8) + exact CPU dequant parity!
    {
        MiniCfg c{};
        run_parity_case(tmp, "exl3_6bit_hd96_multiwin", c, true, 64u, {1u, 6u, 8u}, 0.9985, 505u);
    }
    // 6. PP=2 layer-split exact bit-for-bit parity (EXL3 6-bit + oversized temp workspace)
    {
        MiniCfg c{};
        run_pipelined_pp2_case(tmp, "pp2_exl3_exact", c, true, 64u, {1u, 6u, 8u}, 606u);
        run_pipelined_pp2_case(tmp, "pp2_bf16_oversized_exact", c, false, 16u, {1u, 6u, 8u}, 707u);
    }

    fs::remove_all(tmp, ec);
    std::printf("test_muse_glimmer_vision_gpu: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
