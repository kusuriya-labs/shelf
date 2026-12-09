#include <shelf/quantization/ngram/ngram.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

namespace shelf::quantization::ngram {
namespace {
constexpr float kInv31 = 1.0f / 31.0f;
constexpr float kInv127 = 1.0f / 127.0f;

Status bad(const char* s) { return Status::invalid_argument(s, __FILE__, __LINE__); }
float f16(uint16_t x) { return static_cast<float>(std::bit_cast<_Float16>(x)); }
uint16_t h16(float x) { return std::bit_cast<uint16_t>(static_cast<_Float16>(x)); }
uint16_t load16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint16_t f32_to_bf16(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
bool lloyd_bits_ok(unsigned bits) { return bits == 4u || bits == 5u; }
bool bits_ok(unsigned bits) { return bits == 4u || bits == 5u || bits == 6u || bits == 8u; }
int round_nearest_even(float v) {
    const float f = std::floor(v);
    const float diff = v - f;
    const int i = static_cast<int>(f);
    if (diff > 0.5f) return i + 1;
    if (diff < 0.5f) return i;
    return (i & 1) ? (i + 1) : i;
}
unsigned index_at(std::span<const uint8_t> c, std::size_t i, unsigned bits) {
    if (bits == 4u) return (c[i / 2] >> ((i % 2) * 4)) & 15u;
    if (bits == 8u) return c[i];
    if (bits == 6u) {
        const auto pos = i * 6u;
        const auto byte_idx = pos / 8u;
        const unsigned bit_off = unsigned(pos % 8u);
        unsigned v = c[byte_idx] >> bit_off;
        if (bit_off > 2u) v |= unsigned(c[byte_idx + 1u]) << (8u - bit_off);
        return v & 63u;
    }
    const auto pos = i * 5u;
    unsigned v = c[pos / 8u] >> (pos % 8u);
    if (pos % 8u > 3u) v |= unsigned(c[pos / 8u + 1u]) << (8u - pos % 8u);
    return v & 31u;
}
void write_bits(std::span<uint8_t> codes, std::size_t i, unsigned bits, unsigned value) {
    const auto pos = i * bits;
    const auto byte_idx = pos / 8u;
    const unsigned bit_off = unsigned(pos % 8u);
    codes[byte_idx] |= uint8_t(value << bit_off);
    if (bit_off + bits > 8u) codes[byte_idx + 1u] |= uint8_t(value >> (8u - bit_off));
}
unsigned nearest(float v, std::span<const uint16_t> cb, float scale) {
    unsigned best = 0;
    float error = std::abs(v - scale * f16(cb[0]));
    for (unsigned i = 1; i < cb.size(); ++i) {
        float e = std::abs(v - scale * f16(cb[i]));
        if (e < error) { error = e; best = i; }
    }
    return best;
}
Status check_cb(std::span<const uint16_t> cb, unsigned bits) {
    if (!lloyd_bits_ok(bits) || cb.size() != (1u << bits)) return bad("invalid codebook size");
    float max_abs = 0, prev = -std::numeric_limits<float>::infinity();
    for (auto h : cb) {
        float x = f16(h);
        if (!std::isfinite(x) || x < prev) return bad("invalid codebook");
        prev = x;
        max_abs = std::max(max_abs, std::abs(x));
    }
    if (max_abs != 1.0f) return bad("codebook is not normalized");
    return Status::make_ok();
}
Result<std::filesystem::path> safe_path(const std::filesystem::path& root, const std::string& shard) {
    namespace fs = std::filesystem;
    fs::path p(shard);
    if (p.empty() || p.is_absolute()) return bad("invalid shard path");
    for (const auto& part : p) if (part == "..") return bad("invalid shard path");
    std::error_code ec;
    auto base = fs::canonical(root, ec); if (ec) return bad("invalid bundle root");
    auto path = fs::canonical(base / p, ec); if (ec) return bad("invalid shard path");
    auto b = base.begin(), q = path.begin();
    for (; b != base.end(); ++b, ++q) if (q == path.end() || *b != *q) return bad("shard escapes bundle root");
    return path;
}
}

Result<std::size_t> row_bytes(std::size_t dim, unsigned bits) {
    if (!bits_ok(bits) || dim == 0 || dim > (std::numeric_limits<std::size_t>::max() - 7u) / bits) return bad("invalid row size or bits");
    return (dim * bits + 7u) / 8u;
}

Result<std::size_t> scale_count(std::size_t dim, unsigned bits) {
    if (!bits_ok(bits) || dim == 0) return bad("invalid row size or bits");
    if (bits == 6u) return (dim - 1u) / kInt6GroupSize + 1u;
    return std::size_t(1u);
}

Status pack(std::span<const uint8_t> indices, unsigned bits, std::span<uint8_t> codes) {
    auto n = row_bytes(indices.size(), bits);
    if (!n.ok() || codes.size() != n.value()) return bad("invalid packed row size");
    if (bits == 8u) {
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] == 0x80u) return bad("invalid int8 code");
            codes[i] = indices[i];
        }
        return Status::make_ok();
    }
    const unsigned limit = bits == 6u ? 63u : (1u << bits);
    std::fill(codes.begin(), codes.end(), 0);
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= limit) return bad("index out of range");
        write_bits(codes, i, bits, indices[i]);
    }
    return Status::make_ok();
}

Status unpack(std::span<const uint8_t> codes, unsigned bits, std::span<uint8_t> indices) {
    auto n = row_bytes(indices.size(), bits);
    if (!n.ok() || codes.size() != n.value()) return bad("invalid packed row size");
    if (bits == 8u) {
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (codes[i] == 0x80u) return bad("invalid int8 code");
            indices[i] = codes[i];
        }
        return Status::make_ok();
    }
    if (bits == 6u) {
        const unsigned used = unsigned((indices.size() * 6u) % 8u);
        if (used && (codes.back() >> used)) return bad("nonzero padding bits");
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const unsigned u = index_at(codes, i, 6u);
            if (u == 63u) return bad("invalid int6 code");
            indices[i] = uint8_t(u);
        }
        return Status::make_ok();
    }
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = uint8_t(index_at(codes, i, bits));
    return Status::make_ok();
}

Status decode(std::span<const uint8_t> codes, std::span<const uint16_t> scales, std::span<const uint16_t> cb, unsigned bits, std::span<float> out) {
    auto n = row_bytes(out.size(), bits);
    auto sc = scale_count(out.size(), bits);
    if (!n.ok() || !sc.ok() || codes.size() != n.value() || scales.size() != sc.value()) return bad("invalid decode input");
    if (lloyd_bits_ok(bits)) {
        if (cb.size() != (1u << bits)) return bad("invalid decode input");
        float s = f16(scales[0]);
        if (s == 0.0f) { std::fill(out.begin(), out.end(), 0.0f); return Status::make_ok(); }
        float lut[32];
        for (std::size_t i = 0; i < cb.size(); ++i) lut[i] = s * f16(cb[i]);
        std::size_t i = 0;
        if (bits == 4u) {
            for (; i + 1 < out.size(); i += 2) { auto b = codes[i / 2]; out[i] = lut[b & 15u]; out[i + 1] = lut[b >> 4]; }
        } else {
            for (; i + 8 <= out.size(); i += 8) {
                auto p = codes.data() + i * 5 / 8;
                uint64_t v = uint64_t(p[0]) | uint64_t(p[1]) << 8 | uint64_t(p[2]) << 16 | uint64_t(p[3]) << 24 | uint64_t(p[4]) << 32;
                for (unsigned j = 0; j < 8; ++j) out[i + j] = lut[(v >> (j * 5)) & 31u];
            }
        }
        for (; i < out.size(); ++i) out[i] = lut[index_at(codes, i, bits)];
        return Status::make_ok();
    }
    if (!cb.empty()) return bad("unexpected codebook");
    if (bits == 8u) {
        const uint16_t h = scales[0];
        const float s = f16(h);
        if (!std::isfinite(s) || (h & 0x8000u)) return bad("invalid scale");
        if (h == 0u) {
            for (uint8_t b : codes) if (b != 0u) return bad("invalid zero row");
            std::fill(out.begin(), out.end(), 0.0f);
            return Status::make_ok();
        }
        const float step = s * kInv127;
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (codes[i] == 0x80u) return bad("invalid int8 code");
            out[i] = step * static_cast<float>(static_cast<int8_t>(codes[i]));
        }
        return Status::make_ok();
    }
    const unsigned used = unsigned((out.size() * 6u) % 8u);
    if (used && (codes.back() >> used)) return bad("nonzero padding bits");
    for (std::size_t g = 0; g < scales.size(); ++g) {
        const uint16_t h = scales[g];
        const float s = f16(h);
        if (!std::isfinite(s) || (h & 0x8000u)) return bad("invalid scale");
        const std::size_t c_begin = g * kInt6GroupSize;
        const std::size_t c_end = std::min(c_begin + kInt6GroupSize, out.size());
        if (h == 0u) {
            for (std::size_t c = c_begin; c < c_end; ++c) {
                if (index_at(codes, c, 6u) != 31u) return bad("invalid zero block");
                out[c] = 0.0f;
            }
        } else {
            const float step = s * kInv31;
            for (std::size_t c = c_begin; c < c_end; ++c) {
                const unsigned u = index_at(codes, c, 6u);
                if (u == 63u) return bad("invalid int6 code");
                out[c] = step * static_cast<float>(static_cast<int>(u) - 31);
            }
        }
    }
    return Status::make_ok();
}

Status decode(std::span<const uint8_t> codes, uint16_t scale, std::span<const uint16_t> cb, unsigned bits, std::span<float> out) {
    if (bits == 6u) return bad("int6 decode requires per-group scales");
    const uint16_t scales[1] = {scale};
    return decode(codes, scales, cb, bits, out);
}

Status decode_bf16(std::span<const uint8_t> codes, std::span<const uint16_t> scales, std::span<const uint16_t> cb, unsigned bits, std::span<uint16_t> out) {
    auto n = row_bytes(out.size(), bits);
    auto sc = scale_count(out.size(), bits);
    if (!n.ok() || !sc.ok() || codes.size() != n.value() || scales.size() != sc.value()) return bad("invalid decode input");
    if (lloyd_bits_ok(bits)) {
        if (cb.size() != (1u << bits)) return bad("invalid decode input");
        float s = f16(scales[0]);
        uint16_t lut[32]{};
        if (s != 0.0f) for (std::size_t i = 0; i < cb.size(); ++i) lut[i] = f32_to_bf16(s * f16(cb[i]));
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = lut[index_at(codes, i, bits)];
        return Status::make_ok();
    }
    if (!cb.empty()) return bad("unexpected codebook");
    if (bits == 8u) {
        const uint16_t h = scales[0];
        const float s = f16(h);
        if (!std::isfinite(s) || (h & 0x8000u)) return bad("invalid scale");
        if (h == 0u) {
            for (uint8_t b : codes) if (b != 0u) return bad("invalid zero row");
            std::fill(out.begin(), out.end(), uint16_t(0u));
            return Status::make_ok();
        }
        const float step = s * kInv127;
        for (std::size_t i = 0; i < out.size(); ++i) {
            if (codes[i] == 0x80u) return bad("invalid int8 code");
            out[i] = f32_to_bf16(step * static_cast<float>(static_cast<int8_t>(codes[i])));
        }
        return Status::make_ok();
    }
    const unsigned used = unsigned((out.size() * 6u) % 8u);
    if (used && (codes.back() >> used)) return bad("nonzero padding bits");
    for (std::size_t g = 0; g < scales.size(); ++g) {
        const uint16_t h = scales[g];
        const float s = f16(h);
        if (!std::isfinite(s) || (h & 0x8000u)) return bad("invalid scale");
        const std::size_t c_begin = g * kInt6GroupSize;
        const std::size_t c_end = std::min(c_begin + kInt6GroupSize, out.size());
        if (h == 0u) {
            for (std::size_t c = c_begin; c < c_end; ++c) {
                if (index_at(codes, c, 6u) != 31u) return bad("invalid zero block");
                out[c] = 0u;
            }
        } else {
            const float step = s * kInv31;
            for (std::size_t c = c_begin; c < c_end; ++c) {
                const unsigned u = index_at(codes, c, 6u);
                if (u == 63u) return bad("invalid int6 code");
                out[c] = f32_to_bf16(step * static_cast<float>(static_cast<int>(u) - 31));
            }
        }
    }
    return Status::make_ok();
}

Status decode_bf16(std::span<const uint8_t> codes, uint16_t scale, std::span<const uint16_t> cb, unsigned bits, std::span<uint16_t> out) {
    if (bits == 6u) return bad("int6 decode requires per-group scales");
    const uint16_t scales[1] = {scale};
    return decode_bf16(codes, scales, cb, bits, out);
}

Status quantize(std::span<const float> row, std::span<const uint16_t> cb, unsigned bits, std::span<uint16_t> scales, std::span<uint8_t> codes) {
    auto n = row_bytes(row.size(), bits);
    auto sc = scale_count(row.size(), bits);
    if (!n.ok() || !sc.ok() || codes.size() != n.value() || scales.size() != sc.value()) return bad("invalid row");
    if (lloyd_bits_ok(bits)) {
        auto st = check_cb(cb, bits); if (!st.ok()) return st;
        float s = 0;
        for (float x : row) { if (!std::isfinite(x)) return bad("nonfinite sample"); s = std::max(s, std::abs(x)); }
        for (unsigned iter = 0; iter < 3 && s > 0; ++iter) {
            double num = 0, den = 0;
            for (float x : row) { float c = f16(cb[nearest(x, cb, s)]); num += double(x) * c; den += double(c) * c; }
            s = den ? float(std::max(0.0, num / den)) : 0;
        }
        uint16_t scale = h16(s);
        if (!std::isfinite(f16(scale))) return bad("scale out of range");
        std::fill(codes.begin(), codes.end(), 0);
        s = f16(scale);
        if (s == 0.0f) { scales[0] = 0u; return Status::make_ok(); }
        scales[0] = scale;
        for (std::size_t i = 0; i < row.size(); ++i) write_bits(codes, i, bits, nearest(row[i], cb, s));
        return Status::make_ok();
    }
    if (!cb.empty()) return bad("unexpected codebook");
    if (bits == 8u) {
        float absmax = 0.0f;
        for (float x : row) {
            if (!std::isfinite(x)) return bad("nonfinite sample");
            absmax = std::max(absmax, std::abs(x));
        }
        const uint16_t s_bits = h16(absmax);
        const float s = f16(s_bits);
        if (!std::isfinite(s)) return bad("scale out of range");
        if (s == 0.0f) {
            scales[0] = 0u;
            std::fill(codes.begin(), codes.end(), 0u);
            return Status::make_ok();
        }
        scales[0] = s_bits;
        for (std::size_t i = 0; i < row.size(); ++i) {
            const float scaled = std::clamp((row[i] * 127.0f) / s, -127.0f, 127.0f);
            codes[i] = static_cast<uint8_t>(static_cast<int8_t>(round_nearest_even(scaled)));
        }
        return Status::make_ok();
    }
    for (float x : row) if (!std::isfinite(x)) return bad("nonfinite sample");
    std::fill(codes.begin(), codes.end(), 0u);
    for (std::size_t g = 0; g < scales.size(); ++g) {
        const std::size_t c_begin = g * kInt6GroupSize;
        const std::size_t c_end = std::min(c_begin + kInt6GroupSize, row.size());
        float absmax = 0.0f;
        for (std::size_t c = c_begin; c < c_end; ++c) absmax = std::max(absmax, std::abs(row[c]));
        const uint16_t s_bits = h16(absmax);
        const float s = f16(s_bits);
        if (!std::isfinite(s)) return bad("scale out of range");
        if (s == 0.0f) {
            scales[g] = 0u;
            for (std::size_t c = c_begin; c < c_end; ++c) write_bits(codes, c, 6u, 31u);
        } else {
            scales[g] = s_bits;
            for (std::size_t c = c_begin; c < c_end; ++c) {
                const float scaled = std::clamp((row[c] * 31.0f) / s, -31.0f, 31.0f);
                const unsigned u = static_cast<unsigned>(round_nearest_even(scaled) + 31);
                write_bits(codes, c, 6u, u);
            }
        }
    }
    return Status::make_ok();
}

Status quantize(std::span<const float> row, std::span<const uint16_t> cb, unsigned bits, uint16_t& scale, std::span<uint8_t> codes) {
    if (bits == 6u) return bad("int6 quantize requires per-group scales");
    uint16_t scales[1] = {0u};
    auto st = quantize(row, cb, bits, scales, codes);
    if (st.ok()) scale = scales[0];
    return st;
}

Result<std::vector<uint16_t>> train(std::span<const float> samples, unsigned bits) {
    if (!lloyd_bits_ok(bits) || samples.empty()) return bad("invalid training input");
    std::vector<float> sorted(samples.begin(), samples.end());
    for (float v : sorted) if (!std::isfinite(v)) return bad("nonfinite sample");
    std::sort(sorted.begin(), sorted.end());
    unsigned k = 1u << bits; std::vector<float> centers(k);
    for (unsigned i = 0; i < k; ++i) centers[i] = sorted[(uint64_t(2 * i + 1) * sorted.size()) / (2 * k)];
    for (unsigned it = 0; it < 100; ++it) {
        std::vector<double> sum(k); std::vector<std::size_t> count(k); unsigned j = 0;
        for (float x : sorted) { while (j + 1 < k && double(x) * 2 > double(centers[j]) + centers[j + 1]) ++j; sum[j] += x; ++count[j]; }
        for (unsigned i = 0; i < k; ++i) if (count[i]) centers[i] = float(sum[i] / count[i]);
    }
    float m = std::max(std::abs(centers.front()), std::abs(centers.back()));
    if (!(m > 0) || !std::isfinite(m)) return bad("cannot normalize codebook");
    std::vector<uint16_t> result;
    for (float c : centers) result.push_back(h16(c / m));
    auto st = check_cb(result, bits);
    if (!st.ok()) return st;
    return result;
}

Status validate_manifest(const Manifest& m) {
    if (m.format != "ngram-q" || m.version != 1u || m.source_model.empty() || m.tables.empty()) return bad("invalid manifest identity");
    const bool is_lloyd = m.codec == "lloyd-row-f16" && (m.profile == "ngram4" || m.profile == "ngram5" || m.profile == "mixed");
    const bool is_int6 = m.codec == "int6-w32-f16" && m.profile == "ngram6";
    const bool is_int8 = m.codec == "int8-row-f16" && m.profile == "ngram8";
    if (!is_lloyd && !is_int6 && !is_int8) return bad("invalid manifest identity");
    std::set<std::string> ids;
    bool four = false, five = false;
    for (const auto& t : m.tables) {
        if (t.id.empty() || t.name.empty() || t.shard.empty() || !ids.insert(t.id).second ||
            !t.ngram_order || !t.rows || !t.dim ||
            t.codes_tensor != t.id + ".codes" || t.scale_tensor != t.id + ".scale") {
            return bad("invalid table");
        }
        if (is_lloyd) {
            if (!lloyd_bits_ok(t.bits) || t.group_size != 0u || t.codebook_tensor != t.id + ".codebook") return bad("invalid table");
            four |= t.bits == 4u;
            five |= t.bits == 5u;
        } else if (is_int6) {
            if (t.bits != 6u || t.group_size != kInt6GroupSize || !t.codebook_tensor.empty()) return bad("invalid table");
        } else {
            if (t.bits != 8u || t.group_size != 0u || !t.codebook_tensor.empty()) return bad("invalid table");
        }
        auto n = row_bytes(t.dim, t.bits);
        auto sc = scale_count(t.dim, t.bits);
        if (!n.ok() || !sc.ok() || sc.value() > std::numeric_limits<std::size_t>::max() / 2u) return bad("table size overflow");
        const std::size_t sb = sc.value() * 2u;
        if (t.rows > std::numeric_limits<std::size_t>::max() / n.value() ||
            t.rows > std::numeric_limits<std::size_t>::max() / sb) {
            return bad("table size overflow");
        }
        std::filesystem::path p(t.shard);
        if (p.is_absolute()) return bad("invalid shard path");
        for (const auto& part : p) if (part == "..") return bad("invalid shard path");
    }
    if (is_lloyd && ((m.profile == "ngram4" && five) || (m.profile == "ngram5" && four) || (m.profile == "mixed" && !(four && five)))) {
        return bad("profile mismatch");
    }
    return Status::make_ok();
}

Result<Manifest> parse_manifest(const std::string& text) {
    try {
        auto j = nlohmann::json::parse(text);
        if (!j.is_object()) return bad("invalid manifest JSON");
        Manifest m;
        auto str = [](const auto& v, const char* key) -> std::string { return v.at(key).template get<std::string>(); };
        auto integer = [](const auto& v, const char* key) -> std::size_t {
            const auto& x = v.at(key);
            if (!x.is_number_unsigned() && !(x.is_number_integer() && x.template get<int64_t>() >= 0)) throw std::runtime_error("bad integer");
            auto n = x.template get<uint64_t>();
            if (n > std::numeric_limits<std::size_t>::max()) throw std::runtime_error("integer overflow");
            return std::size_t(n);
        };
        m.format = str(j, "format");
        auto version = integer(j, "version");
        if (version != 1u) return bad("invalid version");
        m.version = unsigned(version);
        m.profile = str(j, "profile");
        m.codec = str(j, "codec");
        m.source_model = str(j, "source_model");
        if (!j.at("tables").is_array()) return bad("invalid tables");
        for (const auto& v : j.at("tables")) {
            if (!v.is_object()) return bad("invalid table");
            Table t;
            t.id = str(v, "id");
            t.name = str(v, "name");
            t.shard = str(v, "shard");
            t.codes_tensor = str(v, "codes_tensor");
            t.scale_tensor = str(v, "scale_tensor");
            t.layer = integer(v, "layer");
            t.ngram_order = integer(v, "ngram_order");
            t.head = integer(v, "head");
            t.rows = integer(v, "rows");
            t.dim = integer(v, "dim");
            auto bits = integer(v, "bits");
            if (bits > std::numeric_limits<unsigned>::max() || !bits_ok(unsigned(bits))) return bad("invalid bits");
            t.bits = unsigned(bits);
            if (m.codec == "lloyd-row-f16") {
                if (v.contains("group_size")) return bad("unexpected group_size");
                t.codebook_tensor = str(v, "codebook_tensor");
            } else if (m.codec == "int6-w32-f16") {
                if (v.contains("codebook_tensor")) return bad("unexpected codebook_tensor");
                t.group_size = integer(v, "group_size");
            } else if (m.codec == "int8-row-f16") {
                if (v.contains("codebook_tensor")) return bad("unexpected codebook_tensor");
                if (v.contains("group_size")) return bad("unexpected group_size");
            } else {
                return bad("invalid codec");
            }
            m.tables.push_back(std::move(t));
        }
        auto st = validate_manifest(m);
        if (!st.ok()) return st;
        return m;
    } catch (const std::exception&) {
        return bad("invalid manifest JSON");
    }
}

Result<std::string> serialize_manifest(const Manifest& m) {
    auto st = validate_manifest(m);
    if (!st.ok()) return st;
    nlohmann::json j = {
        {"format", m.format},
        {"version", m.version},
        {"profile", m.profile},
        {"codec", m.codec},
        {"source_model", m.source_model},
        {"tables", nlohmann::json::array()},
    };
    for (const auto& t : m.tables) {
        nlohmann::json entry = {
            {"id", t.id},
            {"name", t.name},
            {"layer", t.layer},
            {"ngram_order", t.ngram_order},
            {"head", t.head},
            {"rows", t.rows},
            {"dim", t.dim},
            {"bits", t.bits},
            {"shard", t.shard},
            {"codes_tensor", t.codes_tensor},
            {"scale_tensor", t.scale_tensor},
        };
        if (m.codec == "lloyd-row-f16") {
            entry["codebook_tensor"] = t.codebook_tensor;
        } else if (m.codec == "int6-w32-f16") {
            entry["group_size"] = t.group_size;
        }
        j["tables"].push_back(std::move(entry));
    }
    return j.dump(2);
}

Result<TableReader> TableReader::open(const std::filesystem::path& root, const Table& t) {
    Manifest m;
    if (t.bits == 4u) {
        m.profile = "ngram4";
        m.codec = "lloyd-row-f16";
    } else if (t.bits == 5u) {
        m.profile = "ngram5";
        m.codec = "lloyd-row-f16";
    } else if (t.bits == 6u) {
        m.profile = "ngram6";
        m.codec = "int6-w32-f16";
    } else if (t.bits == 8u) {
        m.profile = "ngram8";
        m.codec = "int8-row-f16";
    } else {
        return bad("invalid bits");
    }
    m.source_model = "table";
    m.tables.push_back(t);
    auto valid = validate_manifest(m);
    if (!valid.ok()) return valid;
    auto path = safe_path(root, t.shard);
    if (!path.ok()) return path.status();
    auto reader = io::SafetensorsReader::open(path.value().string());
    if (!reader.ok()) return reader.status();
    TableReader result(t, reader.release());
    auto st = result.validate();
    if (!st.ok()) return st;
    return result;
}

Status TableReader::validate() const {
    auto n = row_bytes(table_.dim, table_.bits);
    auto sc = scale_count(table_.dim, table_.bits);
    if (!n.ok() || !sc.ok() || !table_.rows || sc.value() > std::numeric_limits<std::size_t>::max() / 2u) return bad("invalid table size");
    const auto width = n.value();
    const auto groups = sc.value();
    const auto sb = groups * 2u;
    if (table_.rows > std::numeric_limits<std::size_t>::max() / width ||
        table_.rows > std::numeric_limits<std::size_t>::max() / sb) {
        return bad("invalid table size");
    }
    auto cs = reader_.tensor_spec(table_.codes_tensor);
    auto ss = reader_.tensor_spec(table_.scale_tensor);
    if (!cs.ok() || !ss.ok()) return bad("missing tensor");
    if (lloyd_bits_ok(table_.bits)) {
        auto bs = reader_.tensor_spec(table_.codebook_tensor);
        if (!bs.ok()) return bad("missing tensor");
        if (cs.value().dtype != io::SType::U8 || cs.value().shape != std::vector<std::size_t>{table_.rows, width} ||
            ss.value().dtype != io::SType::F16 || ss.value().shape != std::vector<std::size_t>{table_.rows} ||
            bs.value().dtype != io::SType::F16 || bs.value().shape != std::vector<std::size_t>{std::size_t(1u << table_.bits)}) {
            return bad("tensor shape or dtype mismatch");
        }
        std::size_t cbn = 0, sn = 0, cn = 0;
        auto cb = reader_.tensor_data(table_.codebook_tensor, cbn);
        auto sc_data = reader_.tensor_data(table_.scale_tensor, sn);
        auto co = reader_.tensor_data(table_.codes_tensor, cn);
        if (!cb.ok() || !sc_data.ok() || !co.ok() || cbn != (2u << table_.bits) || sn != table_.rows * 2u || cn != table_.rows * width) {
            return bad("tensor size mismatch");
        }
        auto b = static_cast<const uint8_t*>(cb.value());
        auto s = static_cast<const uint8_t*>(sc_data.value());
        auto c = static_cast<const uint8_t*>(co.value());
        std::vector<uint16_t> codebook(1u << table_.bits);
        for (std::size_t i = 0; i < codebook.size(); ++i) codebook[i] = load16(b + 2 * i);
        auto st = check_cb(codebook, table_.bits);
        if (!st.ok()) return st;
        unsigned used = unsigned((table_.dim * table_.bits) % 8u);
        for (std::size_t r = 0; r < table_.rows; ++r) {
            uint16_t h = load16(s + 2 * r);
            float scale = f16(h);
            const auto* row = c + r * width;
            if (!std::isfinite(scale) || (h & 0x8000u)) return bad("invalid scale");
            if (used && (row[width - 1] >> used)) return bad("nonzero padding bits");
            if (h == 0u && std::any_of(row, row + width, [](uint8_t v) { return v != 0u; })) return bad("invalid zero row");
        }
        return Status::make_ok();
    }
    if (reader_.tensor_spec(table_.id + ".codebook").ok()) return bad("unexpected codebook tensor");
    if (table_.bits == 8u) {
        if (cs.value().dtype != io::SType::I8 || cs.value().shape != std::vector<std::size_t>{table_.rows, width} ||
            ss.value().dtype != io::SType::F16 || ss.value().shape != std::vector<std::size_t>{table_.rows}) {
            return bad("tensor shape or dtype mismatch");
        }
        std::size_t sn = 0, cn = 0;
        auto sc_data = reader_.tensor_data(table_.scale_tensor, sn);
        auto co = reader_.tensor_data(table_.codes_tensor, cn);
        if (!sc_data.ok() || !co.ok() || sn != table_.rows * 2u || cn != table_.rows * width) {
            return bad("tensor size mismatch");
        }
        auto s = static_cast<const uint8_t*>(sc_data.value());
        auto c = static_cast<const uint8_t*>(co.value());
        for (std::size_t r = 0; r < table_.rows; ++r) {
            const uint16_t h = load16(s + 2 * r);
            const float scale = f16(h);
            if (!std::isfinite(scale) || (h & 0x8000u)) return bad("invalid scale");
            const auto* row = c + r * width;
            for (std::size_t col = 0; col < width; ++col) {
                if (row[col] == 0x80u) return bad("invalid int8 code");
                if (h == 0u && row[col] != 0u) return bad("invalid zero row");
            }
        }
        return Status::make_ok();
    }
    if (cs.value().dtype != io::SType::U8 || cs.value().shape != std::vector<std::size_t>{table_.rows, width} ||
        ss.value().dtype != io::SType::F16 || ss.value().shape != std::vector<std::size_t>{table_.rows, groups}) {
        return bad("tensor shape or dtype mismatch");
    }
    std::size_t sn = 0, cn = 0;
    auto sc_data = reader_.tensor_data(table_.scale_tensor, sn);
    auto co = reader_.tensor_data(table_.codes_tensor, cn);
    if (!sc_data.ok() || !co.ok() || sn != table_.rows * sb || cn != table_.rows * width) {
        return bad("tensor size mismatch");
    }
    auto s = static_cast<const uint8_t*>(sc_data.value());
    auto c = static_cast<const uint8_t*>(co.value());
    const unsigned used = unsigned((table_.dim * 6u) % 8u);
    for (std::size_t r = 0; r < table_.rows; ++r) {
        const auto* row = c + r * width;
        if (used && (row[width - 1] >> used)) return bad("nonzero padding bits");
        const auto* row_scales = s + r * sb;
        for (std::size_t g = 0; g < groups; ++g) {
            const uint16_t h = load16(row_scales + 2 * g);
            const float scale = f16(h);
            if (!std::isfinite(scale) || (h & 0x8000u)) return bad("invalid scale");
            const std::size_t c_begin = g * kInt6GroupSize;
            const std::size_t c_end = std::min(c_begin + kInt6GroupSize, table_.dim);
            for (std::size_t col = c_begin; col < c_end; ++col) {
                const unsigned u = index_at({row, width}, col, 6u);
                if (u == 63u) return bad("invalid int6 code");
                if (h == 0u && u != 31u) return bad("invalid zero block");
            }
        }
    }
    return Status::make_ok();
}

Status TableReader::decode_row(std::size_t row, std::span<float> out) const {
    if (row >= table_.rows || out.size() != table_.dim) return bad("invalid row index or output");
    auto width = row_bytes(table_.dim, table_.bits);
    auto groups = scale_count(table_.dim, table_.bits);
    if (!width.ok() || !groups.ok()) return bad("invalid table");
    std::size_t cn = 0, sn = 0;
    auto co = reader_.tensor_data(table_.codes_tensor, cn);
    auto sc = reader_.tensor_data(table_.scale_tensor, sn);
    if (!co.ok() || !sc.ok()) return bad("missing tensor");
    const auto* codes_ptr = static_cast<const uint8_t*>(co.value()) + row * width.value();
    const auto* scales_ptr = static_cast<const uint8_t*>(sc.value()) + row * groups.value() * 2u;
    if (lloyd_bits_ok(table_.bits)) {
        std::size_t bn = 0;
        auto cb = reader_.tensor_data(table_.codebook_tensor, bn);
        if (!cb.ok()) return bad("missing tensor");
        auto b = static_cast<const uint8_t*>(cb.value());
        uint16_t book[32];
        for (unsigned i = 0; i < (1u << table_.bits); ++i) book[i] = load16(b + 2 * i);
        const uint16_t s = load16(scales_ptr);
        return decode({codes_ptr, width.value()}, {&s, 1u}, {book, std::size_t(1u << table_.bits)}, table_.bits, out);
    }
    std::array<uint16_t, 32> stack_scales{};
    std::vector<uint16_t> heap_scales;
    std::span<uint16_t> scale_words;
    if (groups.value() <= stack_scales.size()) {
        scale_words = {stack_scales.data(), groups.value()};
    } else {
        heap_scales.resize(groups.value());
        scale_words = heap_scales;
    }
    for (std::size_t g = 0; g < groups.value(); ++g) scale_words[g] = load16(scales_ptr + 2 * g);
    return decode({codes_ptr, width.value()}, scale_words, {}, table_.bits, out);
}

Status validate_bundle(const std::filesystem::path& root, const Manifest& m) {
    auto st = validate_manifest(m);
    if (!st.ok()) return st;
    for (const auto& table : m.tables) {
        auto reader = TableReader::open(root, table);
        if (!reader.ok()) return reader.status().with_context((root / table.shard).string());
    }
    return Status::make_ok();
}
}
