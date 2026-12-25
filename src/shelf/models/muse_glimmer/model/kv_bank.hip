#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>
#include <shelf/core/gpu/scoped_device.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <unordered_set>

namespace shelf::muse_glimmer {

namespace {

constexpr char kSfkbMagic[8] = {'S', 'F', 'K', 'B', '0', '0', '0', '1'};
constexpr std::uint32_t kSfkbVersion = 1u;
constexpr std::int32_t kSpecialTokenCutoff = 200000;

struct SfkbFileHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t num_chunks;
    std::uint64_t next_chunk_id;
    std::uint64_t captures_completed;
    std::uint32_t flags;
    std::uint32_t reserved[7];
};
static_assert(sizeof(SfkbFileHeader) == 64u);

struct SfkbChunkHeader {
    std::uint64_t chunk_id;
    std::uint64_t timestamp_unix;
    std::uint64_t hit_count;
    std::uint64_t last_hit_ts;
    std::uint32_t num_pages;
    std::uint32_t page_tokens;
    std::uint32_t num_layers;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t k_bytes_per_page;
    std::uint32_t v_bytes_per_page;
    std::uint32_t dtype;
    std::uint8_t k_bits;
    std::uint8_t v_bits;
    std::uint8_t sink_tokens;
    std::uint8_t tombstone;
    std::uint8_t has_qsa;
    std::uint8_t role;
    std::uint8_t pad[2];
    std::uint32_t tag_len;
    std::uint32_t token_count;
    std::uint64_t k_bytes_len;
    std::uint64_t v_bytes_len;
    std::uint64_t qsa_i8_len;
    std::uint64_t qsa_sc_len;
    std::uint32_t centroid_len;
    std::uint32_t entity_keys_bytes;
    std::uint32_t reserved[2];
};
static_assert(sizeof(SfkbChunkHeader) == 128u);

constexpr std::size_t kMaxEntityKeys = 64u;
constexpr std::size_t kMaxEntityKeyBytes = 128u;

inline std::string trim_and_lower_key(const std::string& raw) {
    std::size_t b = 0u;
    std::size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b])) != 0) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1u])) != 0) --e;
    if (e <= b) return {};
    std::string out;
    out.reserve(std::min<std::size_t>(e - b, kMaxEntityKeyBytes));
    for (std::size_t i = b; i < e && out.size() < kMaxEntityKeyBytes; ++i) {
        const unsigned char ch = static_cast<unsigned char>(raw[i]);
        if (ch == '\0' || ch == '\r' || ch == '\n') continue;
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    return out;
}

inline bool is_ascii_alnum(unsigned char ch) noexcept {
    return std::isalnum(ch) != 0;
}

inline bool is_ident_char(unsigned char ch) noexcept {
    return std::isalnum(ch) != 0 || ch == '_' || ch == '-' || ch == '.';
}

inline bool is_path_char(unsigned char ch) noexcept {
    return std::isalnum(ch) != 0 || ch == '_' || ch == '-' || ch == '.' || ch == '/' || ch == '~';
}

inline bool looks_like_ipv4(const std::string& s) noexcept {
    int dots = 0;
    int part_digits = 0;
    int part_val = 0;
    for (char c : s) {
        if (c == '.') {
            if (part_digits == 0 || part_val > 255) return false;
            ++dots;
            part_digits = 0;
            part_val = 0;
        } else if (c >= '0' && c <= '9') {
            part_val = part_val * 10 + (c - '0');
            ++part_digits;
            if (part_digits > 3 || part_val > 255) return false;
        } else {
            return false;
        }
    }
    return dots == 3 && part_digits > 0 && part_val <= 255;
}

inline bool is_all_digits(const std::string& s) noexcept {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

inline std::string strip_edge_punct(const std::string& tok) {
    std::size_t b = 0u;
    std::size_t e = tok.size();
    auto is_trim = [](unsigned char c) noexcept {
        return c == ',' || c == ';' || c == '"' || c == '\'' || c == '`' ||
               c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}' ||
               c == '<' || c == '>' || c == '?' || c == '!' || c == ':';
    };
    while (b < e && is_trim(static_cast<unsigned char>(tok[b]))) ++b;
    while (e > b && is_trim(static_cast<unsigned char>(tok[e - 1u]))) --e;
    while (e > b && tok[e - 1u] == '.') --e;
    return tok.substr(b, e - b);
}

inline std::string serialize_entity_keys(const std::vector<std::string>& keys) {
    std::string blob;
    for (const auto& k : keys) {
        if (k.empty()) continue;
        blob.append(k);
        blob.push_back('\0');
    }
    return blob;
}

inline std::vector<std::string> deserialize_entity_keys(const std::string& blob) {
    std::vector<std::string> raw;
    std::size_t pos = 0u;
    while (pos < blob.size()) {
        const std::size_t nul = blob.find('\0', pos);
        const std::size_t end = (nul == std::string::npos) ? blob.size() : nul;
        if (end > pos) {
            raw.push_back(blob.substr(pos, end - pos));
        }
        if (nul == std::string::npos) break;
        pos = nul + 1u;
    }
    return normalize_kv_bank_entity_keys(raw);
}

inline std::uint64_t pack_bigram(std::int32_t a, std::int32_t b) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32u) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
}

inline bool is_indexable_token(std::int32_t tok) noexcept {
    return tok >= 0 && tok < kSpecialTokenCutoff;
}

__global__ __launch_bounds__(256)
void muse_kv_bank_build_step_kernel(
    const std::uint32_t* row_slots,
    const std::uint32_t* src_block_tables,
    std::uint32_t src_stride,
    std::uint32_t max_sequences,
    const std::uint32_t* bank_pages,
    std::uint32_t num_bank_pages,
    std::uint32_t* dst_block_tables,
    std::uint32_t dst_stride,
    const std::uint32_t* src_positions,
    std::uint32_t* dst_positions,
    std::uint32_t num_rows,
    std::uint32_t pos_offset) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t slot = (row_slots != nullptr) ? row_slots[0] : 0u;
    if (slot < max_sequences && dst_block_tables != nullptr && src_block_tables != nullptr) {
        std::uint32_t* dst_row =
            dst_block_tables + static_cast<std::size_t>(slot) * dst_stride;
        const std::uint32_t* src_row =
            src_block_tables + static_cast<std::size_t>(slot) * src_stride;
        for (std::uint32_t i = tid; i < num_bank_pages && i < dst_stride; i += blockDim.x) {
            dst_row[i] = bank_pages[i];
        }
        const std::uint32_t tail_cap =
            (dst_stride > num_bank_pages) ? (dst_stride - num_bank_pages) : 0u;
        const std::uint32_t copy_n = (src_stride < tail_cap) ? src_stride : tail_cap;
        for (std::uint32_t i = tid; i < copy_n; i += blockDim.x) {
            dst_row[num_bank_pages + i] = src_row[i];
        }
    }
    if (dst_positions != nullptr && src_positions != nullptr) {
        for (std::uint32_t r = tid; r < num_rows; r += blockDim.x) {
            dst_positions[r] = src_positions[r] + pos_offset;
        }
    }
}

__global__ __launch_bounds__(256)
void muse_kv_bank_copy_qsa_keys_kernel(
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    const std::int8_t* bank_k_i8,
    const float* bank_k_scale,
    std::uint32_t num_bank_blocks,
    std::int8_t* dst_k_i8,
    float* dst_k_scale,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks) {
    if (row_positions == nullptr || row_positions[0] != 0u) return;
    const std::uint32_t slot = (row_slots != nullptr) ? row_slots[0] : 0u;
    if (slot >= max_sequences) return;
    const std::uint32_t gl = blockIdx.x;
    if (gl >= kMuseQsaGlobalLayers) return;
    const std::uint32_t nblk = (num_bank_blocks < max_blocks) ? num_bank_blocks : max_blocks;
    const std::size_t dst_base =
        (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + gl) * max_blocks;
    const std::size_t src_base = static_cast<std::size_t>(gl) * num_bank_blocks;
    const std::uint32_t tid = threadIdx.x;
    for (std::uint32_t b = tid; b < nblk; b += blockDim.x) {
        dst_k_scale[dst_base + b] = bank_k_scale[src_base + b];
    }
    const std::size_t total_i8 = static_cast<std::size_t>(nblk) * kMuseQsaHeadDim;
    const std::int8_t* s_ptr = bank_k_i8 + src_base * kMuseQsaHeadDim;
    std::int8_t* d_ptr = dst_k_i8 + dst_base * kMuseQsaHeadDim;
    for (std::size_t i = tid; i < total_i8; i += blockDim.x) {
        d_ptr[i] = s_ptr[i];
    }
}

}

const char* kv_bank_role_name(MuseKvBankRole role) noexcept {
    return role == MuseKvBankRole::Tool ? "tool" : "user";
}

MuseKvBankRole parse_kv_bank_role(const std::string& name) noexcept {
    const std::string low = trim_and_lower_key(name);
    if (low == "tool") return MuseKvBankRole::Tool;
    return MuseKvBankRole::User;
}

bool kv_bank_can_tombstone(MuseKvBankRole actor, MuseKvBankRole target) noexcept {
    return !(actor == MuseKvBankRole::Tool && target == MuseKvBankRole::User);
}

Status kv_bank_merge_rank_kv_bytes(
    const std::vector<const std::vector<std::uint8_t>*>& rank_bytes,
    std::uint32_t num_layers,
    std::uint32_t num_pages,
    std::uint32_t page_tokens,
    std::uint32_t rank_bytes_per_page,
    std::vector<std::uint8_t>& out_merged) {
    const std::uint32_t tp_size = static_cast<std::uint32_t>(rank_bytes.size());
    if (tp_size == 0u || num_layers == 0u || num_pages == 0u ||
        page_tokens == 0u || rank_bytes_per_page == 0u ||
        (rank_bytes_per_page % page_tokens) != 0u) {
        return Status::invalid_argument("kv_bank: invalid merge geometry", __FILE__, __LINE__);
    }
    const std::size_t expected_rank_bytes =
        static_cast<std::size_t>(num_layers) * num_pages * rank_bytes_per_page;
    for (std::uint32_t r = 0u; r < tp_size; ++r) {
        if (rank_bytes[r] == nullptr || rank_bytes[r]->size() != expected_rank_bytes) {
            return Status::invalid_argument("kv_bank: rank KV byte size mismatch", __FILE__, __LINE__);
        }
    }
    if (tp_size == 1u) {
        out_merged = *rank_bytes[0];
        return Status::make_ok();
    }
    const std::size_t rank_tok_bytes = static_cast<std::size_t>(rank_bytes_per_page / page_tokens);
    const std::size_t full_tok_bytes = rank_tok_bytes * tp_size;
    const std::size_t total_tokens =
        static_cast<std::size_t>(num_layers) * num_pages * page_tokens;
    out_merged.resize(total_tokens * full_tok_bytes);
    for (std::size_t tok = 0u; tok < total_tokens; ++tok) {
        std::uint8_t* dst_tok = out_merged.data() + tok * full_tok_bytes;
        const std::size_t src_off = tok * rank_tok_bytes;
        for (std::uint32_t r = 0u; r < tp_size; ++r) {
            std::memcpy(
                dst_tok + static_cast<std::size_t>(r) * rank_tok_bytes,
                rank_bytes[r]->data() + src_off,
                rank_tok_bytes);
        }
    }
    return Status::make_ok();
}

Status kv_bank_slice_rank_kv_page(
    const std::uint8_t* full_page,
    std::uint32_t page_tokens,
    std::uint32_t full_bytes_per_page,
    std::uint32_t tp_rank,
    std::uint32_t tp_size,
    std::uint8_t* out_rank_page) {
    if (full_page == nullptr || out_rank_page == nullptr ||
        page_tokens == 0u || tp_size == 0u || tp_rank >= tp_size ||
        full_bytes_per_page == 0u ||
        (full_bytes_per_page % (page_tokens * tp_size)) != 0u) {
        return Status::invalid_argument("kv_bank: invalid slice geometry", __FILE__, __LINE__);
    }
    if (tp_size == 1u) {
        std::memcpy(out_rank_page, full_page, full_bytes_per_page);
        return Status::make_ok();
    }
    const std::size_t full_tok_bytes = static_cast<std::size_t>(full_bytes_per_page / page_tokens);
    const std::size_t rank_tok_bytes = full_tok_bytes / tp_size;
    const std::size_t rank_off = static_cast<std::size_t>(tp_rank) * rank_tok_bytes;
    for (std::uint32_t t = 0u; t < page_tokens; ++t) {
        std::memcpy(
            out_rank_page + static_cast<std::size_t>(t) * rank_tok_bytes,
            full_page + static_cast<std::size_t>(t) * full_tok_bytes + rank_off,
            rank_tok_bytes);
    }
    return Status::make_ok();
}

std::vector<std::string> normalize_kv_bank_entity_keys(const std::vector<std::string>& keys) {
    std::vector<std::string> out;
    out.reserve(std::min(keys.size(), kMaxEntityKeys));
    for (const auto& k : keys) {
        std::string norm = trim_and_lower_key(k);
        if (norm.size() < 2u) continue;
        out.push_back(std::move(norm));
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.size() > kMaxEntityKeys) {
        out.resize(kMaxEntityKeys);
    }
    return out;
}

std::vector<std::string> extract_kv_bank_entity_keys(const std::string& text) {
    std::vector<std::string> raw;
    if (text.empty()) return raw;

    auto push_key = [&](const std::string& k) {
        if (k.size() >= 2u) raw.push_back(k);
    };

    const std::size_t n = text.size();
    for (std::size_t i = 0u; i < n; ++i) {
        const bool is_eq = (text[i] == '=');
        const bool is_colon = (text[i] == ':');
        const bool is_fw_colon =
            (i + 2u < n &&
             static_cast<unsigned char>(text[i]) == 0xEFu &&
             static_cast<unsigned char>(text[i + 1u]) == 0xBCu &&
             static_cast<unsigned char>(text[i + 2u]) == 0x9Au);
        if (!is_eq && !is_colon && !is_fw_colon) continue;
        if (is_colon && i + 2u < n && text[i + 1u] == '/' && text[i + 2u] == '/') continue;

        const std::size_t rhs_start = is_fw_colon ? (i + 3u) : (i + 1u);
        std::size_t rhs = rhs_start;
        while (rhs < n && (text[rhs] == ' ' || text[rhs] == '\t')) ++rhs;
        if (rhs >= n || text[rhs] == '\n' || text[rhs] == '\r') {
            if (is_fw_colon) i += 2u;
            continue;
        }

        std::size_t end = i;
        while (end > 0u && std::isspace(static_cast<unsigned char>(text[end - 1u])) != 0) --end;
        std::size_t start = end;
        while (start > 0u) {
            const unsigned char ch = static_cast<unsigned char>(text[start - 1u]);
            if (ch < 0x80u) {
                if (is_ident_char(ch) || ch == '/') {
                    --start;
                } else {
                    break;
                }
            } else {
                if (start >= 3u &&
                    static_cast<unsigned char>(text[start - 3u]) == 0xE3u &&
                    static_cast<unsigned char>(text[start - 2u]) == 0x80u &&
                    (static_cast<unsigned char>(text[start - 1u]) == 0x80u ||
                     static_cast<unsigned char>(text[start - 1u]) == 0x81u ||
                     static_cast<unsigned char>(text[start - 1u]) == 0x82u)) {
                    break;
                }
                --start;
            }
        }
        if (end > start && (end - start) <= 64u) {
            const std::string lhs = strip_edge_punct(text.substr(start, end - start));
            const std::string low_lhs = trim_and_lower_key(lhs);
            if (low_lhs.size() >= 2u && low_lhs != "http" && low_lhs != "https" &&
                !is_all_digits(low_lhs)) {
                push_key(low_lhs);
            }
        }
        if (is_fw_colon) i += 2u;
    }

    auto inspect_token = [&](const std::string& raw_tok, const std::string& prev_low) {
        const std::string tok = strip_edge_punct(raw_tok);
        if (tok.size() < 2u) return;
        const std::string low = trim_and_lower_key(tok);

        const std::size_t scheme_pos = tok.find("://");
        if (scheme_pos != std::string::npos && scheme_pos + 3u < tok.size()) {
            const std::string rest = tok.substr(scheme_pos + 3u);
            const std::size_t slash = rest.find('/');
            const std::string hostport = (slash == std::string::npos) ? rest : rest.substr(0u, slash);
            const std::string path_part = (slash == std::string::npos) ? std::string{} : rest.substr(slash);
            if (!hostport.empty()) push_key(hostport);
            const std::size_t cp = hostport.rfind(':');
            if (cp != std::string::npos && cp > 0u && cp + 1u < hostport.size()) {
                const std::string h = hostport.substr(0u, cp);
                const std::string p = hostport.substr(cp + 1u);
                if (!h.empty()) push_key(h);
                if (is_all_digits(p) && p.size() >= 2u && p.size() <= 5u) push_key(p);
            }
            if (path_part.size() >= 2u) push_key(path_part);
            return;
        }

        if (tok.find('/') != std::string::npos) {
            bool path_ok = (tok.size() >= 3u);
            bool has_alnum = false;
            for (char c : tok) {
                const unsigned char uc = static_cast<unsigned char>(c);
                if (!is_path_char(uc)) {
                    path_ok = false;
                    break;
                }
                if (is_ascii_alnum(uc)) has_alnum = true;
            }
            if (path_ok && has_alnum) {
                push_key(low);
            }
        }

        const std::size_t colon = tok.rfind(':');
        if (colon != std::string::npos && colon > 0u && colon + 1u < tok.size()) {
            const std::string h = tok.substr(0u, colon);
            const std::string p = tok.substr(colon + 1u);
            if (is_all_digits(p) && p.size() >= 2u && p.size() <= 5u) {
                bool host_ok = true;
                for (char c : h) {
                    if (!is_ident_char(static_cast<unsigned char>(c))) {
                        host_ok = false;
                        break;
                    }
                }
                if (host_ok) {
                    push_key(low);
                    push_key(h);
                    push_key(p);
                }
            }
        }

        if (looks_like_ipv4(low)) {
            push_key(low);
        }

        if (is_all_digits(low)) {
            const bool near_port =
                (prev_low == "port" || prev_low == "ポート" ||
                 prev_low.find("port") != std::string::npos);
            if ((low.size() >= 4u && low.size() <= 5u) || (near_port && low.size() >= 2u && low.size() <= 5u)) {
                push_key(low);
            }
        } else {
            bool ascii_ident = true;
            bool has_alpha = false;
            bool has_digit = false;
            bool has_upper = false;
            bool has_lower = false;
            bool has_sep = false;
            for (char c : tok) {
                const unsigned char uc = static_cast<unsigned char>(c);
                if (!is_ident_char(uc)) {
                    ascii_ident = false;
                    break;
                }
                if (std::isalpha(uc) != 0) {
                    has_alpha = true;
                    if (std::isupper(uc) != 0) has_upper = true;
                    if (std::islower(uc) != 0) has_lower = true;
                } else if (std::isdigit(uc) != 0) {
                    has_digit = true;
                } else if (uc == '_' || uc == '-' || uc == '.') {
                    has_sep = true;
                }
            }
            if (ascii_ident && has_alpha && low.size() >= 3u) {
                const bool is_structured =
                    has_sep ||
                    has_digit ||
                    (has_upper && has_lower && std::isupper(static_cast<unsigned char>(tok[0])) == 0) ||
                    (has_upper && !has_lower && low.size() >= 3u);
                if (is_structured) {
                    push_key(low);
                }
            }
        }
    };

    std::size_t pos = 0u;
    std::string prev_word_low;
    while (pos < n) {
        while (pos < n && std::isspace(static_cast<unsigned char>(text[pos])) != 0) ++pos;
        if (pos >= n) break;
        const std::size_t wstart = pos;
        while (pos < n && std::isspace(static_cast<unsigned char>(text[pos])) == 0) ++pos;
        const std::string word = text.substr(wstart, pos - wstart);
        const std::string low_word = trim_and_lower_key(strip_edge_punct(word));
        const std::size_t eq_pos = word.find('=');
        if (eq_pos != std::string::npos && eq_pos + 1u < word.size()) {
            const std::string lhs_low = trim_and_lower_key(strip_edge_punct(word.substr(0u, eq_pos)));
            inspect_token(word.substr(0u, eq_pos), prev_word_low);
            inspect_token(word.substr(eq_pos + 1u), lhs_low);
        } else {
            const std::size_t fw_pos = word.find("\xEF\xBC\x9A");
            if (fw_pos != std::string::npos && fw_pos + 3u < word.size()) {
                const std::string lhs_low = trim_and_lower_key(strip_edge_punct(word.substr(0u, fw_pos)));
                inspect_token(word.substr(0u, fw_pos), prev_word_low);
                inspect_token(word.substr(fw_pos + 3u), lhs_low);
            } else {
                inspect_token(word, prev_word_low);
            }
        }
        prev_word_low = low_word;
    }

    return normalize_kv_bank_entity_keys(raw);
}

std::uint64_t MuseKvBankRuntime::now_unix_seconds() noexcept {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(now).count());
}

void MuseKvBankRuntime::compute_qsa_centroid(MuseKvBankChunk& chunk) {
    chunk.qsa_centroid.clear();
    if (!chunk.has_qsa || chunk.num_pages == 0u) return;
    const std::uint32_t blk_count = chunk.num_pages * 4u;
    const std::size_t expected_i8 =
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count * kMuseQsaHeadDim;
    const std::size_t expected_sc =
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count;
    if (chunk.qsa_k_i8.size() < expected_i8 || chunk.qsa_k_scale.size() < expected_sc) {
        return;
    }
    chunk.qsa_centroid.assign(
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaHeadDim, 0.0f);
    for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
        float* dst = chunk.qsa_centroid.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        for (std::uint32_t b = 0u; b < blk_count; ++b) {
            const float sc = chunk.qsa_k_scale[static_cast<std::size_t>(gl) * blk_count + b];
            const std::int8_t* kv = chunk.qsa_k_i8.data() +
                (static_cast<std::size_t>(gl) * blk_count + b) * kMuseQsaHeadDim;
            for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
                dst[d] += static_cast<float>(kv[d]) * sc;
            }
        }
        float norm2 = 0.0f;
        for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
            norm2 += dst[d] * dst[d];
        }
        if (norm2 > 1e-12f) {
            const float inv = 1.0f / std::sqrt(norm2);
            for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
                dst[d] *= inv;
            }
        }
    }
}

float MuseKvBankRuntime::cosine_qsa_centroid(
    const std::vector<float>& a,
    const std::vector<float>& b) noexcept {
    constexpr std::size_t kExpected =
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaHeadDim;
    if (a.size() != kExpected || b.size() != kExpected) return 0.0f;
    float sum = 0.0f;
    for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
        const float* pa = a.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        const float* pb = b.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        float dot = 0.0f;
        for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
            dot += pa[d] * pb[d];
        }
        sum += dot;
    }
    return sum / static_cast<float>(kMuseQsaGlobalLayers);
}

bool MuseKvBankRuntime::has_shared_entity_key(
    const std::vector<std::string>& a,
    const std::vector<std::string>& b) noexcept {
    if (a.empty() || b.empty()) return false;
    std::size_t i = 0u;
    std::size_t j = 0u;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) return true;
        if (a[i] < b[j]) ++i;
        else ++j;
    }
    return false;
}

void MuseKvBankRuntime::apply_auto_tombstone_locked(
    const MuseKvBankChunk& incoming,
    bool auto_tombstone_tag,
    float auto_tombstone_qsa_th,
    bool auto_tombstone_require_key_match) {
    for (auto& prev : chunks_) {
        if (prev.tombstone) continue;
        if (!kv_bank_can_tombstone(incoming.role, prev.role)) continue;
        bool mark = false;
        if (auto_tombstone_tag && !incoming.tag.empty() && prev.tag == incoming.tag) {
            mark = true;
        }
        if (!mark && auto_tombstone_qsa_th > 0.0f &&
            !incoming.qsa_centroid.empty() && !prev.qsa_centroid.empty()) {
            const float sim = cosine_qsa_centroid(prev.qsa_centroid, incoming.qsa_centroid);
            if (sim >= auto_tombstone_qsa_th) {
                const bool use_key_gate =
                    auto_tombstone_require_key_match ||
                    !incoming.entity_keys.empty() ||
                    !prev.entity_keys.empty();
                if (!use_key_gate || has_shared_entity_key(prev.entity_keys, incoming.entity_keys)) {
                    mark = true;
                }
            }
        }
        if (mark) {
            prev.tombstone = true;
        }
    }
}

void MuseKvBankRuntime::rebuild_index_locked() {
    token_to_chunks_.clear();
    bigram_to_chunks_.clear();
    indexed_live_chunks_ = 0u;
    std::vector<std::int32_t> uniq_u;
    std::vector<std::uint64_t> uniq_b;
    for (std::uint32_t ci = 0u; ci < static_cast<std::uint32_t>(chunks_.size()); ++ci) {
        const auto& c = chunks_[ci];
        if (c.tombstone || c.num_pages == 0u) continue;
        ++indexed_live_chunks_;
        if (c.token_ids.empty()) continue;
        uniq_u.clear();
        uniq_b.clear();
        uniq_u.reserve(c.token_ids.size());
        uniq_b.reserve(c.token_ids.size());
        for (std::size_t i = 0u; i < c.token_ids.size(); ++i) {
            const std::int32_t t0 = c.token_ids[i];
            if (!is_indexable_token(t0)) continue;
            uniq_u.push_back(t0);
            if (i + 1u < c.token_ids.size()) {
                const std::int32_t t1 = c.token_ids[i + 1u];
                if (is_indexable_token(t1)) {
                    uniq_b.push_back(pack_bigram(t0, t1));
                }
            }
        }
        std::sort(uniq_u.begin(), uniq_u.end());
        uniq_u.erase(std::unique(uniq_u.begin(), uniq_u.end()), uniq_u.end());
        for (std::int32_t t : uniq_u) {
            token_to_chunks_[t].push_back(ci);
        }
        std::sort(uniq_b.begin(), uniq_b.end());
        uniq_b.erase(std::unique(uniq_b.begin(), uniq_b.end()), uniq_b.end());
        for (std::uint64_t bg : uniq_b) {
            bigram_to_chunks_[bg].push_back(ci);
        }
    }
    index_dirty_ = false;
}

void MuseKvBankRuntime::reset_capture_state_locked() {
    capture_armed_ = false;
    capture_generation_ += 1u;
    capture_tag_.clear();
    capture_entity_keys_.clear();
    capture_explicit_tokens_.clear();
    capture_role_ = MuseKvBankRole::User;
    capture_auto_tombstone_require_key_match_ = false;
    pending_capture_ = PendingTpCapture{};
    capture_flag_.store(false, std::memory_order_release);
}

void MuseKvBankRuntime::arm_capture(
    std::uint32_t start_page,
    std::uint32_t num_pages,
    bool append,
    std::string tag,
    bool auto_tombstone_tag,
    float auto_tombstone_qsa_th,
    std::vector<std::int32_t> explicit_token_ids,
    MuseKvBankRole role,
    std::vector<std::string> entity_keys,
    bool auto_tombstone_require_key_match) {
    std::lock_guard<std::mutex> lk(mu_);
    capture_generation_ += 1u;
    pending_capture_ = PendingTpCapture{};
    capture_start_page_ = start_page;
    capture_num_pages_ = num_pages;
    capture_append_ = append;
    capture_tag_ = std::move(tag);
    capture_auto_tombstone_tag_ = auto_tombstone_tag;
    capture_auto_tombstone_qsa_th_ = auto_tombstone_qsa_th;
    capture_auto_tombstone_require_key_match_ = auto_tombstone_require_key_match;
    capture_role_ = role;
    capture_entity_keys_ = normalize_kv_bank_entity_keys(entity_keys);
    capture_explicit_tokens_ = std::move(explicit_token_ids);
    capture_armed_ = (num_pages > 0u);
    capture_flag_.store(capture_armed_, std::memory_order_release);
}

void MuseKvBankRuntime::disarm_capture() {
    std::lock_guard<std::mutex> lk(mu_);
    reset_capture_state_locked();
}

bool MuseKvBankRuntime::set_tombstone(
    std::uint64_t chunk_id,
    bool tombstone,
    MuseKvBankRole actor_role) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& c : chunks_) {
        if (c.chunk_id == chunk_id) {
            if (tombstone && !kv_bank_can_tombstone(actor_role, c.role)) {
                return false;
            }
            if (c.tombstone != tombstone) {
                c.tombstone = tombstone;
                index_dirty_ = true;
            }
            return true;
        }
    }
    return false;
}

std::uint32_t MuseKvBankRuntime::set_tombstone_by_tag(
    const std::string& tag,
    bool tombstone,
    MuseKvBankRole actor_role) {
    if (tag.empty()) return 0u;
    std::lock_guard<std::mutex> lk(mu_);
    std::uint32_t count = 0u;
    for (auto& c : chunks_) {
        if (c.tag == tag && c.tombstone != tombstone) {
            if (tombstone && !kv_bank_can_tombstone(actor_role, c.role)) {
                continue;
            }
            c.tombstone = tombstone;
            index_dirty_ = true;
            ++count;
        }
    }
    return count;
}

Status MuseKvBankRuntime::add_host_chunk_for_test(MuseKvBankChunk chunk, std::uint64_t& out_chunk_id) {
    return add_host_chunk_with_options(std::move(chunk), MuseKvBankIngestOptions{}, out_chunk_id);
}

Status MuseKvBankRuntime::add_host_chunk_with_options(
    MuseKvBankChunk chunk,
    const MuseKvBankIngestOptions& options,
    std::uint64_t& out_chunk_id) {
    if (chunk.num_pages == 0u || chunk.num_layers == 0u) {
        return Status::invalid_argument("kv_bank: empty test chunk", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lk(mu_);
    chunk.chunk_id = next_chunk_id_++;
    if (chunk.timestamp_unix == 0u) {
        chunk.timestamp_unix = now_unix_seconds();
    }
    chunk.entity_keys = normalize_kv_bank_entity_keys(chunk.entity_keys);
    if (chunk.has_qsa && chunk.qsa_centroid.empty()) {
        compute_qsa_centroid(chunk);
    }
    apply_auto_tombstone_locked(
        chunk,
        options.auto_tombstone_tag,
        options.auto_tombstone_qsa_th,
        options.auto_tombstone_require_key_match);
    out_chunk_id = chunk.chunk_id;
    last_captured_chunk_id_ = chunk.chunk_id;
    captures_completed_ += 1u;
    chunks_.push_back(std::move(chunk));
    index_dirty_ = true;
    return Status::make_ok();
}

Status MuseKvBankRuntime::save_file(const std::string& path) const {
    if (path.empty()) {
        return Status::invalid_argument("kv_bank: empty save path", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lk(mu_);
    namespace fs = std::filesystem;
    const fs::path dst_path(path);
    if (dst_path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst_path.parent_path(), ec);
    }
    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::invalid_state("kv_bank: failed to open temp file for write", __FILE__, __LINE__);
    }

    SfkbFileHeader fhdr{};
    std::memcpy(fhdr.magic, kSfkbMagic, sizeof(kSfkbMagic));
    fhdr.version = kSfkbVersion;
    fhdr.num_chunks = static_cast<std::uint32_t>(chunks_.size());
    fhdr.next_chunk_id = next_chunk_id_;
    fhdr.captures_completed = captures_completed_;
    ofs.write(reinterpret_cast<const char*>(&fhdr), sizeof(fhdr));

    for (const auto& c : chunks_) {
        const std::string keys_blob = serialize_entity_keys(c.entity_keys);
        SfkbChunkHeader ch{};
        ch.chunk_id = c.chunk_id;
        ch.timestamp_unix = c.timestamp_unix;
        ch.hit_count = c.hit_count;
        ch.last_hit_ts = c.last_hit_ts;
        ch.num_pages = c.num_pages;
        ch.page_tokens = c.page_tokens;
        ch.num_layers = c.num_layers;
        ch.kv_heads = c.kv_heads;
        ch.head_dim = c.head_dim;
        ch.k_bytes_per_page = c.k_bytes_per_page;
        ch.v_bytes_per_page = c.v_bytes_per_page;
        ch.dtype = static_cast<std::uint32_t>(c.dtype);
        ch.k_bits = c.rotg4_format.k_bits;
        ch.v_bits = c.rotg4_format.v_bits;
        ch.sink_tokens = c.rotg4_format.sink_tokens;
        ch.tombstone = c.tombstone ? 1u : 0u;
        ch.has_qsa = c.has_qsa ? 1u : 0u;
        ch.role = static_cast<std::uint8_t>(c.role);
        ch.tag_len = static_cast<std::uint32_t>(c.tag.size());
        ch.token_count = static_cast<std::uint32_t>(c.token_ids.size());
        ch.k_bytes_len = static_cast<std::uint64_t>(c.k_bytes.size());
        ch.v_bytes_len = static_cast<std::uint64_t>(c.v_bytes.size());
        ch.qsa_i8_len = static_cast<std::uint64_t>(c.qsa_k_i8.size());
        ch.qsa_sc_len = static_cast<std::uint64_t>(c.qsa_k_scale.size());
        ch.centroid_len = static_cast<std::uint32_t>(c.qsa_centroid.size());
        ch.entity_keys_bytes = static_cast<std::uint32_t>(keys_blob.size());
        ofs.write(reinterpret_cast<const char*>(&ch), sizeof(ch));
        if (!c.tag.empty()) {
            ofs.write(c.tag.data(), static_cast<std::streamsize>(c.tag.size()));
        }
        if (!c.token_ids.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.token_ids.data()),
                      static_cast<std::streamsize>(c.token_ids.size() * sizeof(std::int32_t)));
        }
        if (!c.k_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.k_bytes.data()),
                      static_cast<std::streamsize>(c.k_bytes.size()));
        }
        if (!c.v_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.v_bytes.data()),
                      static_cast<std::streamsize>(c.v_bytes.size()));
        }
        if (!c.qsa_k_i8.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.qsa_k_i8.data()),
                      static_cast<std::streamsize>(c.qsa_k_i8.size() * sizeof(std::int8_t)));
        }
        if (!c.qsa_k_scale.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.qsa_k_scale.data()),
                      static_cast<std::streamsize>(c.qsa_k_scale.size() * sizeof(float)));
        }
        if (!c.qsa_centroid.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.qsa_centroid.data()),
                      static_cast<std::streamsize>(c.qsa_centroid.size() * sizeof(float)));
        }
        if (!keys_blob.empty()) {
            ofs.write(keys_blob.data(), static_cast<std::streamsize>(keys_blob.size()));
        }
    }

    ofs.flush();
    if (!ofs.good()) {
        ofs.close();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return Status::invalid_state("kv_bank: write failed", __FILE__, __LINE__);
    }
    ofs.close();
    std::error_code ec;
    fs::rename(tmp_path, dst_path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return Status::invalid_state("kv_bank: atomic rename failed", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseKvBankRuntime::load_file(const std::string& path) {
    if (path.empty()) {
        return Status::invalid_argument("kv_bank: empty load path", __FILE__, __LINE__);
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("kv_bank: cannot open .sfkvbank file", __FILE__, __LINE__);
    }
    SfkbFileHeader fhdr{};
    ifs.read(reinterpret_cast<char*>(&fhdr), sizeof(fhdr));
    if (!ifs.good() || std::memcmp(fhdr.magic, kSfkbMagic, sizeof(kSfkbMagic)) != 0 ||
        fhdr.version != kSfkbVersion) {
        return Status::invalid_argument("kv_bank: invalid SFKB0001 header", __FILE__, __LINE__);
    }

    std::vector<MuseKvBankChunk> loaded;
    loaded.reserve(fhdr.num_chunks);
    std::uint64_t max_id = 0u;
    for (std::uint32_t i = 0u; i < fhdr.num_chunks; ++i) {
        SfkbChunkHeader ch{};
        ifs.read(reinterpret_cast<char*>(&ch), sizeof(ch));
        if (!ifs.good()) {
            return Status::invalid_argument("kv_bank: truncated chunk header", __FILE__, __LINE__);
        }
        if (ch.num_pages == 0u || ch.num_layers == 0u || ch.page_tokens == 0u ||
            ch.tag_len > (1u << 20u) || ch.token_count > (1u << 24u) ||
            ch.role > 1u || ch.entity_keys_bytes > (1u << 20u)) {
            return Status::invalid_argument("kv_bank: corrupt chunk metadata", __FILE__, __LINE__);
        }
        MuseKvBankChunk c{};
        c.chunk_id = ch.chunk_id;
        c.timestamp_unix = ch.timestamp_unix;
        c.hit_count = ch.hit_count;
        c.last_hit_ts = ch.last_hit_ts;
        c.num_pages = ch.num_pages;
        c.page_tokens = ch.page_tokens;
        c.num_layers = ch.num_layers;
        c.kv_heads = ch.kv_heads;
        c.head_dim = ch.head_dim;
        c.k_bytes_per_page = ch.k_bytes_per_page;
        c.v_bytes_per_page = ch.v_bytes_per_page;
        c.dtype = static_cast<::shelf::kernel::KVCacheDType>(ch.dtype);
        c.rotg4_format.k_bits = ch.k_bits;
        c.rotg4_format.v_bits = ch.v_bits;
        c.rotg4_format.sink_tokens = ch.sink_tokens;
        c.tombstone = (ch.tombstone != 0u);
        c.has_qsa = (ch.has_qsa != 0u);
        c.role = (ch.role == 1u) ? MuseKvBankRole::Tool : MuseKvBankRole::User;

        if (ch.tag_len > 0u) {
            c.tag.resize(ch.tag_len);
            ifs.read(c.tag.data(), static_cast<std::streamsize>(ch.tag_len));
        }
        if (ch.token_count > 0u) {
            c.token_ids.resize(ch.token_count);
            ifs.read(reinterpret_cast<char*>(c.token_ids.data()),
                     static_cast<std::streamsize>(ch.token_count * sizeof(std::int32_t)));
        }
        if (ch.k_bytes_len > 0u) {
            c.k_bytes.resize(static_cast<std::size_t>(ch.k_bytes_len));
            ifs.read(reinterpret_cast<char*>(c.k_bytes.data()),
                     static_cast<std::streamsize>(ch.k_bytes_len));
        }
        if (ch.v_bytes_len > 0u) {
            c.v_bytes.resize(static_cast<std::size_t>(ch.v_bytes_len));
            ifs.read(reinterpret_cast<char*>(c.v_bytes.data()),
                     static_cast<std::streamsize>(ch.v_bytes_len));
        }
        if (ch.qsa_i8_len > 0u) {
            c.qsa_k_i8.resize(static_cast<std::size_t>(ch.qsa_i8_len));
            ifs.read(reinterpret_cast<char*>(c.qsa_k_i8.data()),
                     static_cast<std::streamsize>(ch.qsa_i8_len * sizeof(std::int8_t)));
        }
        if (ch.qsa_sc_len > 0u) {
            c.qsa_k_scale.resize(static_cast<std::size_t>(ch.qsa_sc_len));
            ifs.read(reinterpret_cast<char*>(c.qsa_k_scale.data()),
                     static_cast<std::streamsize>(ch.qsa_sc_len * sizeof(float)));
        }
        if (ch.centroid_len > 0u) {
            c.qsa_centroid.resize(ch.centroid_len);
            ifs.read(reinterpret_cast<char*>(c.qsa_centroid.data()),
                     static_cast<std::streamsize>(ch.centroid_len * sizeof(float)));
        } else if (c.has_qsa) {
            compute_qsa_centroid(c);
        }
        if (ch.entity_keys_bytes > 0u) {
            std::string keys_blob(ch.entity_keys_bytes, '\0');
            ifs.read(keys_blob.data(), static_cast<std::streamsize>(ch.entity_keys_bytes));
            c.entity_keys = deserialize_entity_keys(keys_blob);
        }
        if (!ifs.good()) {
            return Status::invalid_argument("kv_bank: truncated chunk payload", __FILE__, __LINE__);
        }
        if (c.chunk_id > max_id) max_id = c.chunk_id;
        loaded.push_back(std::move(c));
    }

    std::lock_guard<std::mutex> lk(mu_);
    chunks_ = std::move(loaded);
    next_chunk_id_ = std::max<std::uint64_t>(fhdr.next_chunk_id, max_id + 1u);
    captures_completed_ = fhdr.captures_completed;
    last_captured_chunk_id_ = max_id;
    index_dirty_ = true;
    return Status::make_ok();
}

MuseKvBankSelectResult MuseKvBankRuntime::select_chunks(
    const std::vector<std::int32_t>& query_token_ids,
    std::uint32_t top_k,
    float min_score,
    std::uint32_t max_pages,
    std::uint32_t max_tool_chunks) {
    const auto t0 = std::chrono::steady_clock::now();
    MuseKvBankSelectResult res{};
    if (query_token_ids.empty() || top_k == 0u) {
        res.zero_fired = true;
        return res;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (index_dirty_) {
        rebuild_index_locked();
    }
    if (indexed_live_chunks_ == 0u) {
        res.zero_fired = true;
        return res;
    }

    std::vector<std::int32_t> q_uni;
    std::vector<std::pair<std::int32_t, std::int32_t>> q_bi;
    q_uni.reserve(query_token_ids.size());
    q_bi.reserve(query_token_ids.size());
    for (std::size_t i = 0u; i < query_token_ids.size(); ++i) {
        const std::int32_t t0_id = query_token_ids[i];
        if (!is_indexable_token(t0_id)) continue;
        q_uni.push_back(t0_id);
        if (i + 1u < query_token_ids.size()) {
            const std::int32_t t1_id = query_token_ids[i + 1u];
            if (is_indexable_token(t1_id)) {
                q_bi.emplace_back(t0_id, t1_id);
            }
        }
    }
    std::sort(q_uni.begin(), q_uni.end());
    q_uni.erase(std::unique(q_uni.begin(), q_uni.end()), q_uni.end());
    if (q_uni.empty()) {
        res.zero_fired = true;
        return res;
    }

    const float n_docs = static_cast<float>(indexed_live_chunks_);
    const float eff_n = std::max(n_docs, 16.0f);
    auto bpe_prior = [](std::int32_t tok) -> float {
        if (tok < 512) return 0.15f;
        if (tok < 1024) return 0.40f;
        return 1.0f;
    };
    auto token_weight = [&](std::int32_t tok) -> float {
        const auto it = token_to_chunks_.find(tok);
        if (it == token_to_chunks_.end() || it->second.empty()) return 0.0f;
        const float df = static_cast<float>(it->second.size());
        if (indexed_live_chunks_ >= 4u && (df / n_docs) > 0.45f) {
            return 0.05f * bpe_prior(tok);
        }
        const float raw = std::log((eff_n + 2.0f) / (df + 1.0f));
        return std::max(0.5f, std::min(6.0f, raw)) * bpe_prior(tok);
    };

    std::unordered_map<std::uint32_t, float> raw_scores;
    std::unordered_map<std::uint32_t, std::uint32_t> rare_uni_hits;
    std::unordered_map<std::uint32_t, std::uint32_t> rare_bi_hits;
    raw_scores.reserve(64u);
    for (std::int32_t tok : q_uni) {
        const auto it = token_to_chunks_.find(tok);
        if (it == token_to_chunks_.end()) continue;
        const float df_ratio = static_cast<float>(it->second.size()) / n_docs;
        const bool is_rare = (tok >= 512) && ((indexed_live_chunks_ < 4u) || (df_ratio <= 0.25f));
        const float w = token_weight(tok);
        for (std::uint32_t ci : it->second) {
            raw_scores[ci] += w;
            if (is_rare) rare_uni_hits[ci] += 1u;
        }
    }

    std::unordered_set<std::uint64_t> seen_bi;
    seen_bi.reserve(q_bi.size() * 2u + 1u);
    for (const auto& [t0_id, t1_id] : q_bi) {
        const std::uint64_t bg = pack_bigram(t0_id, t1_id);
        if (!seen_bi.insert(bg).second) continue;
        const auto it = bigram_to_chunks_.find(bg);
        if (it == bigram_to_chunks_.end()) continue;
        const float w = 1.5f * std::max(token_weight(t0_id), token_weight(t1_id));
        const float df_b = static_cast<float>(it->second.size());
        const bool is_rare_bi =
            (t0_id >= 512 || t1_id >= 512) &&
            ((indexed_live_chunks_ < 4u) || ((df_b / n_docs) <= 0.25f));
        const float bi_mult =
            (indexed_live_chunks_ >= 4u && (df_b / n_docs) > 0.35f) ? 0.1f : 1.0f;
        for (std::uint32_t ci : it->second) {
            raw_scores[ci] += w * bi_mult;
            if (is_rare_bi) rare_bi_hits[ci] += 1u;
        }
    }

    const float denom = std::sqrt(static_cast<float>(q_uni.size())) + 1.0f;
    struct ScoredChunk {
        std::uint32_t idx;
        float score;
    };
    std::vector<ScoredChunk> cands;
    cands.reserve(raw_scores.size());
    for (const auto& [ci, sc] : raw_scores) {
        const std::uint32_t ru = rare_uni_hits.count(ci) ? rare_uni_hits[ci] : 0u;
        const std::uint32_t rb = rare_bi_hits.count(ci) ? rare_bi_hits[ci] : 0u;
        if (rb == 0u && ru < 2u) continue;
        const float norm_sc = sc / denom;
        if (norm_sc > res.best_score) {
            res.best_score = norm_sc;
        }
        if (norm_sc >= min_score) {
            cands.push_back(ScoredChunk{ci, norm_sc});
        }
    }

    std::sort(cands.begin(), cands.end(), [&](const ScoredChunk& a, const ScoredChunk& b) {
        if (std::fabs(a.score - b.score) > 1e-5f) return a.score > b.score;
        if (chunks_[a.idx].role != chunks_[b.idx].role) {
            return chunks_[a.idx].role == MuseKvBankRole::User;
        }
        return chunks_[a.idx].chunk_id > chunks_[b.idx].chunk_id;
    });

    const std::uint32_t eff_tool_cap =
        (max_tool_chunks == kAutoMaxToolChunks)
            ? (top_k <= 1u ? 1u : (top_k / 2u))
            : max_tool_chunks;
    const std::uint64_t now_ts = now_unix_seconds();
    for (const auto& c : cands) {
        if (res.chunk_ids.size() >= top_k) break;
        auto& chunk = chunks_[c.idx];
        if (chunk.role == MuseKvBankRole::Tool && res.selected_tool_chunks >= eff_tool_cap) {
            continue;
        }
        if (max_pages > 0u && res.selected_pages + chunk.num_pages > max_pages) {
            continue;
        }
        chunk.hit_count += 1u;
        chunk.last_hit_ts = now_ts;
        res.chunk_ids.push_back(chunk.chunk_id);
        res.scores.push_back(c.score);
        res.selected_pages += chunk.num_pages;
        if (chunk.role == MuseKvBankRole::Tool) {
            res.selected_tool_chunks += 1u;
        }
    }

    res.zero_fired = res.chunk_ids.empty();
    const auto t1 = std::chrono::steady_clock::now();
    res.search_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

MuseKvBankCompactResult MuseKvBankRuntime::compact(
    std::uint32_t max_live_pages,
    float redundancy_qsa_th) {
    std::lock_guard<std::mutex> lk(mu_);
    MuseKvBankCompactResult out{};
    std::vector<MuseKvBankChunk> kept;
    kept.reserve(chunks_.size());
    std::uint32_t live_pages = 0u;
    for (auto& c : chunks_) {
        if (c.tombstone || c.num_pages == 0u) {
            out.removed_tombstones += 1u;
            out.freed_pages += c.num_pages;
            continue;
        }
        live_pages += c.num_pages;
        kept.push_back(std::move(c));
    }

    if (max_live_pages > 0u && live_pages > max_live_pages && !kept.empty()) {
        auto keep_higher = [](const MuseKvBankChunk& a, const MuseKvBankChunk& b) noexcept -> bool {
            if (a.role != b.role) return a.role == MuseKvBankRole::User;
            const std::uint64_t ta = std::max(a.last_hit_ts, a.timestamp_unix);
            const std::uint64_t tb = std::max(b.last_hit_ts, b.timestamp_unix);
            if (ta != tb) return ta > tb;
            if (a.hit_count != b.hit_count) return a.hit_count > b.hit_count;
            return a.chunk_id > b.chunk_id;
        };

        std::vector<std::uint8_t> drop(kept.size(), 0u);

        if (redundancy_qsa_th > 0.0f) {
            while (live_pages > max_live_pages) {
                std::size_t best_idx = kept.size();
                float best_sim = -2.0f;
                for (std::size_t i = 0u; i < kept.size(); ++i) {
                    if (drop[i] || kept[i].qsa_centroid.empty()) continue;
                    float max_sim = -2.0f;
                    for (std::size_t j = 0u; j < kept.size(); ++j) {
                        if (i == j || drop[j] || kept[j].qsa_centroid.empty()) continue;
                        if (!keep_higher(kept[j], kept[i])) continue;
                        const float sim = cosine_qsa_centroid(kept[i].qsa_centroid, kept[j].qsa_centroid);
                        if (sim > max_sim) max_sim = sim;
                    }
                    if (max_sim < redundancy_qsa_th) continue;
                    const bool better =
                        (best_idx == kept.size()) ||
                        (max_sim > best_sim + 1e-5f) ||
                        (std::fabs(max_sim - best_sim) <= 1e-5f &&
                         keep_higher(kept[best_idx], kept[i]));
                    if (better) {
                        best_idx = i;
                        best_sim = max_sim;
                    }
                }
                if (best_idx == kept.size()) break;
                drop[best_idx] = 1u;
                live_pages -= kept[best_idx].num_pages;
                out.evicted_redundant += 1u;
                out.freed_pages += kept[best_idx].num_pages;
            }
        }

        if (live_pages > max_live_pages) {
            std::vector<std::size_t> order;
            order.reserve(kept.size());
            for (std::size_t i = 0u; i < kept.size(); ++i) {
                if (!drop[i]) order.push_back(i);
            }
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                const std::uint64_t ta = std::max(kept[a].last_hit_ts, kept[a].timestamp_unix);
                const std::uint64_t tb = std::max(kept[b].last_hit_ts, kept[b].timestamp_unix);
                if (ta != tb) return ta < tb;
                if (kept[a].hit_count != kept[b].hit_count) return kept[a].hit_count < kept[b].hit_count;
                if (kept[a].role != kept[b].role) return kept[a].role == MuseKvBankRole::Tool;
                return kept[a].chunk_id < kept[b].chunk_id;
            });
            for (std::size_t idx : order) {
                if (live_pages <= max_live_pages) break;
                drop[idx] = 1u;
                live_pages -= kept[idx].num_pages;
                out.evicted_lru += 1u;
                out.freed_pages += kept[idx].num_pages;
            }
        }

        const std::size_t dropped_total =
            static_cast<std::size_t>(out.evicted_redundant) + out.evicted_lru;
        std::vector<MuseKvBankChunk> final_kept;
        final_kept.reserve(kept.size() - dropped_total);
        for (std::size_t i = 0u; i < kept.size(); ++i) {
            if (!drop[i]) final_kept.push_back(std::move(kept[i]));
        }
        kept = std::move(final_kept);
    }

    chunks_ = std::move(kept);
    index_dirty_ = true;
    out.remaining_chunks = static_cast<std::uint32_t>(chunks_.size());
    out.remaining_pages = live_pages;
    return out;
}

std::vector<MuseKvBankChunkSummary> MuseKvBankRuntime::list_chunks() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<MuseKvBankChunkSummary> out;
    out.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        MuseKvBankChunkSummary s{};
        s.chunk_id = c.chunk_id;
        s.timestamp_unix = c.timestamp_unix;
        s.hit_count = c.hit_count;
        s.last_hit_ts = c.last_hit_ts;
        s.num_pages = c.num_pages;
        s.token_count = static_cast<std::uint32_t>(c.token_ids.size());
        s.tombstone = c.tombstone;
        s.has_qsa = c.has_qsa;
        s.role = c.role;
        s.tag = c.tag;
        s.entity_keys = c.entity_keys;
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<MuseKvBankHotChunk> MuseKvBankRuntime::export_hot_chunks(
    std::uint64_t min_hits,
    std::uint32_t max_chunks) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const MuseKvBankChunk*> cands;
    cands.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        if (c.tombstone || c.num_pages == 0u || c.token_ids.empty()) continue;
        if (c.hit_count < min_hits) continue;
        cands.push_back(&c);
    }
    std::sort(cands.begin(), cands.end(), [](const MuseKvBankChunk* a, const MuseKvBankChunk* b) {
        if (a->hit_count != b->hit_count) return a->hit_count > b->hit_count;
        if (a->last_hit_ts != b->last_hit_ts) return a->last_hit_ts > b->last_hit_ts;
        return a->chunk_id > b->chunk_id;
    });
    const std::size_t limit =
        (max_chunks > 0u) ? std::min<std::size_t>(cands.size(), max_chunks) : cands.size();
    std::vector<MuseKvBankHotChunk> out;
    out.reserve(limit);
    for (std::size_t i = 0u; i < limit; ++i) {
        const auto& c = *cands[i];
        MuseKvBankHotChunk h{};
        h.chunk_id = c.chunk_id;
        h.timestamp_unix = c.timestamp_unix;
        h.hit_count = c.hit_count;
        h.last_hit_ts = c.last_hit_ts;
        h.num_pages = c.num_pages;
        h.role = c.role;
        h.tag = c.tag;
        h.token_ids = c.token_ids;
        out.push_back(std::move(h));
    }
    return out;
}

bool MuseKvBankRuntime::mounted_matches(const std::vector<std::uint64_t>& chunk_ids) const {
    std::lock_guard<std::mutex> lk(mu_);
    return mounted_chunk_ids_ == chunk_ids;
}

Status MuseKvBankRuntime::release_single_scratch_locked(
    int device_id,
    DeviceScratch& scratch) noexcept {
    Status first = Status::make_ok();
    const bool any_alloc =
        scratch.d_bank_pages != nullptr || scratch.d_block_tables != nullptr ||
        scratch.d_shifted_pos != nullptr || scratch.d_qsa_k_i8 != nullptr ||
        scratch.d_qsa_k_scale != nullptr || scratch.h_stage_kv_pinned != nullptr ||
        scratch.h_stage_pages_pinned != nullptr || scratch.h_stage_qsa_i8_pinned != nullptr ||
        scratch.h_stage_qsa_sc_pinned != nullptr || scratch.h_capture_meta_pinned != nullptr ||
        scratch.h_capture_tokens_pinned != nullptr;
    if (!any_alloc) {
        scratch = DeviceScratch{};
        return first;
    }
    int prev_dev = -1;
    const bool had_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    if (device_id >= 0 && (!had_prev || prev_dev != device_id)) {
        (void)hipSetDevice(device_id);
    }
    (void)hipDeviceSynchronize();
    auto free_dev = [&](void* ptr) {
        if (ptr == nullptr) return;
        const hipError_t err = hipFree(ptr);
        if (err != hipSuccess && first.ok()) {
            first = Status::hip_error("kv_bank hipFree", hipGetErrorString(err), __FILE__, __LINE__);
        }
    };
    auto free_host = [&](void* ptr) {
        if (ptr == nullptr) return;
        const hipError_t err = hipHostFree(ptr);
        if (err != hipSuccess && first.ok()) {
            first = Status::hip_error("kv_bank hipHostFree", hipGetErrorString(err), __FILE__, __LINE__);
        }
    };
    free_dev(scratch.d_bank_pages);
    free_dev(scratch.d_block_tables);
    free_dev(scratch.d_shifted_pos);
    free_dev(scratch.d_qsa_k_i8);
    free_dev(scratch.d_qsa_k_scale);
    free_host(scratch.h_stage_kv_pinned);
    free_host(scratch.h_stage_pages_pinned);
    free_host(scratch.h_stage_qsa_i8_pinned);
    free_host(scratch.h_stage_qsa_sc_pinned);
    free_host(scratch.h_capture_meta_pinned);
    free_host(scratch.h_capture_tokens_pinned);
    scratch = DeviceScratch{};
    if (had_prev && prev_dev >= 0 && device_id >= 0 && prev_dev != device_id) {
        (void)hipSetDevice(prev_dev);
    }
    return first;
}

Status MuseKvBankRuntime::release_all_device_scratch_locked() noexcept {
    Status first = Status::make_ok();
    for (std::size_t i = 0u; i < kMaxDevices; ++i) {
        auto& dm = devices_[i];
        const int dev = (dm.device_id >= 0) ? dm.device_id : static_cast<int>(i);
        const Status st = release_single_scratch_locked(dev, dm.scratch);
        if (!st.ok() && first.ok()) first = st;
        dm.pool = nullptr;
        dm.device_id = -1;
        dm.tp_rank = 0u;
        dm.tp_size = 1u;
        dm.mounted_pages.clear();
    }
    active_mount_devices_.clear();
    return first;
}

Status MuseKvBankRuntime::ensure_device_scratch_locked(
    int device_id,
    std::uint32_t min_bank_pages,
    std::uint32_t min_qsa_blocks,
    std::uint32_t min_max_seq,
    std::uint32_t min_bt_stride,
    std::uint32_t min_pos_rows) {
    if (device_id < 0 || static_cast<std::size_t>(device_id) >= kMaxDevices) {
        return Status::invalid_argument("kv_bank: invalid device_id", __FILE__, __LINE__);
    }
    auto& dm = devices_[static_cast<std::size_t>(device_id)];
    dm.device_id = device_id;
    auto& s = dm.scratch;

    const std::uint32_t want_pages = std::max<std::uint32_t>(min_bank_pages, kKvBankPreallocMaxPages);
    const std::uint32_t want_qsa = std::max<std::uint32_t>(min_qsa_blocks, want_pages * 4u);
    const std::uint32_t want_seq = std::max<std::uint32_t>(min_max_seq, 1u);
    const std::uint32_t want_stride = std::max<std::uint32_t>(min_bt_stride, want_pages);
    const std::uint32_t want_rows = std::max<std::uint32_t>(min_pos_rows, 8192u);
    const std::uint32_t want_meta = std::max<std::uint32_t>(want_pages, 512u);

    const bool need_bank_pages =
        s.d_bank_pages == nullptr || s.bank_pages_cap < want_pages ||
        s.h_stage_pages_pinned == nullptr || s.h_stage_pages_cap < want_pages;
    const bool need_qsa =
        s.d_qsa_k_i8 == nullptr || s.d_qsa_k_scale == nullptr || s.qsa_blocks_cap < want_qsa ||
        s.h_stage_qsa_i8_pinned == nullptr || s.h_stage_qsa_sc_pinned == nullptr ||
        s.h_stage_qsa_blocks_cap < want_qsa;
    const bool need_bt =
        s.d_block_tables == nullptr || s.bt_max_seq < want_seq || s.bt_stride < want_stride;
    const bool need_pos =
        s.d_shifted_pos == nullptr || s.pos_cap < want_rows;
    const bool need_stage_kv =
        s.h_stage_kv_pinned == nullptr || s.h_stage_kv_bytes < kKvBankStageKvBytes;
    const bool need_meta =
        s.h_capture_meta_pinned == nullptr || s.h_capture_meta_cap < want_meta;
    const bool need_toks =
        s.h_capture_tokens_pinned == nullptr || s.h_capture_tokens_cap < want_rows;

    if (!need_bank_pages && !need_qsa && !need_bt && !need_pos &&
        !need_stage_kv && !need_meta && !need_toks) {
        return Status::make_ok();
    }

    auto dev_scope = ::shelf::gpu::ScopedDevice::create(device_id);
    if (!dev_scope.ok()) return dev_scope.status();

    const bool any_existing =
        s.d_bank_pages != nullptr || s.d_block_tables != nullptr ||
        s.d_shifted_pos != nullptr || s.d_qsa_k_i8 != nullptr ||
        s.d_qsa_k_scale != nullptr || s.h_stage_kv_pinned != nullptr ||
        s.h_stage_pages_pinned != nullptr || s.h_stage_qsa_i8_pinned != nullptr ||
        s.h_stage_qsa_sc_pinned != nullptr || s.h_capture_meta_pinned != nullptr ||
        s.h_capture_tokens_pinned != nullptr;
    if (any_existing) {
        (void)hipDeviceSynchronize();
    }

    if (need_bank_pages) {
        if (s.d_bank_pages != nullptr) { (void)hipFree(s.d_bank_pages); s.d_bank_pages = nullptr; s.bank_pages_cap = 0u; }
        if (s.h_stage_pages_pinned != nullptr) { (void)hipHostFree(s.h_stage_pages_pinned); s.h_stage_pages_pinned = nullptr; s.h_stage_pages_cap = 0u; }
        const std::size_t bytes = static_cast<std::size_t>(want_pages) * sizeof(std::uint32_t);
        if (hipMalloc(&s.d_bank_pages, bytes) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&s.h_stage_pages_pinned), bytes, hipHostMallocDefault) != hipSuccess) {
            if (s.d_bank_pages != nullptr) { (void)hipFree(s.d_bank_pages); s.d_bank_pages = nullptr; }
            if (s.h_stage_pages_pinned != nullptr) { (void)hipHostFree(s.h_stage_pages_pinned); s.h_stage_pages_pinned = nullptr; }
            return Status::hip_error("kv_bank prealloc d_bank_pages", "allocation failed", __FILE__, __LINE__);
        }
        s.bank_pages_cap = want_pages;
        s.h_stage_pages_cap = want_pages;
    }

    if (need_qsa) {
        if (s.d_qsa_k_i8 != nullptr) { (void)hipFree(s.d_qsa_k_i8); s.d_qsa_k_i8 = nullptr; }
        if (s.d_qsa_k_scale != nullptr) { (void)hipFree(s.d_qsa_k_scale); s.d_qsa_k_scale = nullptr; }
        if (s.h_stage_qsa_i8_pinned != nullptr) { (void)hipHostFree(s.h_stage_qsa_i8_pinned); s.h_stage_qsa_i8_pinned = nullptr; }
        if (s.h_stage_qsa_sc_pinned != nullptr) { (void)hipHostFree(s.h_stage_qsa_sc_pinned); s.h_stage_qsa_sc_pinned = nullptr; }
        s.qsa_blocks_cap = 0u;
        s.h_stage_qsa_blocks_cap = 0u;
        const std::size_t i8_bytes =
            static_cast<std::size_t>(kMuseQsaGlobalLayers) * want_qsa * kMuseQsaHeadDim;
        const std::size_t sc_bytes =
            static_cast<std::size_t>(kMuseQsaGlobalLayers) * want_qsa * sizeof(float);
        if (hipMalloc(&s.d_qsa_k_i8, i8_bytes) != hipSuccess ||
            hipMalloc(&s.d_qsa_k_scale, sc_bytes) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&s.h_stage_qsa_i8_pinned), i8_bytes, hipHostMallocDefault) != hipSuccess ||
            hipHostMalloc(reinterpret_cast<void**>(&s.h_stage_qsa_sc_pinned), sc_bytes, hipHostMallocDefault) != hipSuccess) {
            if (s.d_qsa_k_i8 != nullptr) { (void)hipFree(s.d_qsa_k_i8); s.d_qsa_k_i8 = nullptr; }
            if (s.d_qsa_k_scale != nullptr) { (void)hipFree(s.d_qsa_k_scale); s.d_qsa_k_scale = nullptr; }
            if (s.h_stage_qsa_i8_pinned != nullptr) { (void)hipHostFree(s.h_stage_qsa_i8_pinned); s.h_stage_qsa_i8_pinned = nullptr; }
            if (s.h_stage_qsa_sc_pinned != nullptr) { (void)hipHostFree(s.h_stage_qsa_sc_pinned); s.h_stage_qsa_sc_pinned = nullptr; }
            return Status::hip_error("kv_bank prealloc QSA scratch", "allocation failed", __FILE__, __LINE__);
        }
        s.qsa_blocks_cap = want_qsa;
        s.h_stage_qsa_blocks_cap = want_qsa;
    }

    if (need_bt) {
        const std::uint32_t prev_seq = s.bt_max_seq;
        const std::uint32_t prev_stride = s.bt_stride;
        if (s.d_block_tables != nullptr) { (void)hipFree(s.d_block_tables); s.d_block_tables = nullptr; }
        s.bt_max_seq = 0u;
        s.bt_stride = 0u;
        const std::uint32_t alloc_seq = std::max(want_seq, prev_seq);
        const std::uint32_t alloc_stride = std::max(want_stride, prev_stride);
        const std::size_t bt_bytes =
            static_cast<std::size_t>(alloc_seq) * alloc_stride * sizeof(std::uint32_t);
        if (hipMalloc(&s.d_block_tables, bt_bytes) != hipSuccess) {
            return Status::hip_error("kv_bank prealloc d_block_tables", "hipMalloc failed", __FILE__, __LINE__);
        }
        s.bt_max_seq = alloc_seq;
        s.bt_stride = alloc_stride;
    }

    if (need_pos) {
        if (s.d_shifted_pos != nullptr) { (void)hipFree(s.d_shifted_pos); s.d_shifted_pos = nullptr; s.pos_cap = 0u; }
        if (hipMalloc(&s.d_shifted_pos,
                      static_cast<std::size_t>(want_rows) * sizeof(std::uint32_t)) != hipSuccess) {
            return Status::hip_error("kv_bank prealloc d_shifted_pos", "hipMalloc failed", __FILE__, __LINE__);
        }
        s.pos_cap = want_rows;
    }

    if (need_stage_kv) {
        if (s.h_stage_kv_pinned != nullptr) { (void)hipHostFree(s.h_stage_kv_pinned); s.h_stage_kv_pinned = nullptr; s.h_stage_kv_bytes = 0u; }
        if (hipHostMalloc(reinterpret_cast<void**>(&s.h_stage_kv_pinned),
                          kKvBankStageKvBytes, hipHostMallocDefault) != hipSuccess) {
            return Status::hip_error("kv_bank prealloc h_stage_kv_pinned", "hipHostMalloc failed", __FILE__, __LINE__);
        }
        s.h_stage_kv_bytes = kKvBankStageKvBytes;
    }

    if (need_meta) {
        if (s.h_capture_meta_pinned != nullptr) { (void)hipHostFree(s.h_capture_meta_pinned); s.h_capture_meta_pinned = nullptr; s.h_capture_meta_cap = 0u; }
        if (hipHostMalloc(reinterpret_cast<void**>(&s.h_capture_meta_pinned),
                          static_cast<std::size_t>(want_meta) * sizeof(std::uint32_t),
                          hipHostMallocDefault) != hipSuccess) {
            return Status::hip_error("kv_bank prealloc h_capture_meta_pinned", "hipHostMalloc failed", __FILE__, __LINE__);
        }
        s.h_capture_meta_cap = want_meta;
    }

    if (need_toks) {
        if (s.h_capture_tokens_pinned != nullptr) { (void)hipHostFree(s.h_capture_tokens_pinned); s.h_capture_tokens_pinned = nullptr; s.h_capture_tokens_cap = 0u; }
        if (hipHostMalloc(reinterpret_cast<void**>(&s.h_capture_tokens_pinned),
                          static_cast<std::size_t>(want_rows) * sizeof(std::int32_t),
                          hipHostMallocDefault) != hipSuccess) {
            return Status::hip_error("kv_bank prealloc h_capture_tokens_pinned", "hipHostMalloc failed", __FILE__, __LINE__);
        }
        s.h_capture_tokens_cap = want_rows;
    }

    return Status::make_ok();
}

Status MuseKvBankRuntime::preallocate_device(
    int device_id,
    std::uint32_t max_sequences,
    std::uint32_t block_table_stride,
    std::uint32_t max_batch_rows,
    std::uint32_t max_bank_pages) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::uint32_t pages = std::max<std::uint32_t>(max_bank_pages, kKvBankPreallocMaxPages);
    const std::uint32_t seqs = std::max<std::uint32_t>(max_sequences, 1u);
    const std::uint32_t bt_stride = std::max<std::uint32_t>(block_table_stride, 1u) + pages;
    const std::uint32_t rows = std::max<std::uint32_t>(max_batch_rows, 8192u);
    return ensure_device_scratch_locked(device_id, pages, pages * 4u, seqs, bt_stride, rows);
}

Status MuseKvBankRuntime::unmount_all_locked(
    ::shelf::state::PagedKVPool* fallback_pool) noexcept {
    Status first = Status::make_ok();
    for (std::size_t i = 0u; i < kMaxDevices; ++i) {
        auto& dm = devices_[i];
        if (!dm.mounted_pages.empty()) {
            auto* target_pool = (dm.pool != nullptr) ? dm.pool : fallback_pool;
            if (target_pool != nullptr) {
                const Status st = target_pool->release_many(dm.mounted_pages);
                if (!st.ok() && first.ok()) first = st;
            }
            dm.mounted_pages.clear();
        }
        dm.pool = nullptr;
        dm.scratch.qsa_uploaded = false;
    }
    active_mount_devices_.clear();
    mounted_chunk_ids_.clear();
    mounted_qsa_blocks_ = 0u;
    mount_flag_.store(false, std::memory_order_release);
    mounted_tokens_.store(0u, std::memory_order_release);
    return first;
}

MuseKvBankRuntime::DeviceMountState*
MuseKvBankRuntime::find_mount_by_device_locked(int device_id) noexcept {
    if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
        return &devices_[static_cast<std::size_t>(device_id)];
    }
    if (!active_mount_devices_.empty()) {
        const int d = active_mount_devices_.front();
        if (d >= 0 && static_cast<std::size_t>(d) < kMaxDevices) {
            return &devices_[static_cast<std::size_t>(d)];
        }
    }
    return &devices_[0];
}

Status MuseKvBankRuntime::maybe_capture_prefill(
    const ::shelf::runtime::HostExecutionContext& ctx,
    int device_id,
    hipStream_t stream,
    std::uint32_t tp_rank,
    std::uint32_t tp_size) {
    if (!capture_armed()) return Status::make_ok();
    if (ctx.num_requests != 1u || ctx.actual_rows <= 1u ||
        ctx.row_sequence_slots == nullptr || ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }

    const std::uint32_t eff_tp_size = (tp_size > 1u) ? tp_size : 1u;
    const std::uint32_t eff_tp_rank = (eff_tp_size > 1u) ? tp_rank : 0u;

    std::uint64_t local_gen = 0u;
    std::uint32_t start_page = 0u;
    std::uint32_t num_pages = 0u;
    bool need_dev_tokens = false;
    std::uint8_t* h_stage_kv = nullptr;
    std::size_t h_stage_kv_bytes = 0u;
    std::uint32_t* h_meta = nullptr;
    std::uint32_t h_meta_cap = 0u;
    std::int32_t* h_toks = nullptr;
    std::uint32_t h_toks_cap = 0u;
    std::int8_t* h_qsa_i8 = nullptr;
    float* h_qsa_sc = nullptr;
    std::uint32_t h_qsa_cap = 0u;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!capture_armed_) return Status::make_ok();
        if (eff_tp_rank >= eff_tp_size) {
            reset_capture_state_locked();
            return Status::invalid_argument("kv_bank: invalid tp_rank for capture", __FILE__, __LINE__);
        }
        if (pending_capture_.tp_size != 0u) {
            if (pending_capture_.tp_size != eff_tp_size) {
                reset_capture_state_locked();
                return Status::invalid_state("kv_bank: tp_size changed mid-capture", __FILE__, __LINE__);
            }
            if (eff_tp_rank < pending_capture_.ranks.size() &&
                pending_capture_.ranks[eff_tp_rank].captured) {
                return Status::make_ok();
            }
        }
        if (ctx.model_state.kv_dtype != static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::ROTG4)) {
            reset_capture_state_locked();
            return Status::unsupported("kv_bank: only RotG4 KV capture is supported", __FILE__, __LINE__);
        }
        const auto& rkv_chk = ctx.model_state.kv_rotg4;
        if (rkv_chk.num_attention_layers == 0u || rkv_chk.page_tokens == 0u ||
            rkv_chk.k_bytes_per_page == 0u || rkv_chk.v_bytes_per_page == 0u) {
            return Status::invalid_state("kv_bank: invalid RotG4 KV view", __FILE__, __LINE__);
        }
        const std::uint32_t stride_chk = ctx.model_state.block_table.block_table_stride;
        if (capture_start_page_ >= stride_chk ||
            capture_num_pages_ == 0u ||
            capture_start_page_ + capture_num_pages_ > stride_chk) {
            reset_capture_state_locked();
            return Status::invalid_argument("kv_bank: capture page range exceeds stride", __FILE__, __LINE__);
        }
        local_gen = capture_generation_;
        start_page = capture_start_page_;
        num_pages = capture_num_pages_;
        need_dev_tokens = capture_explicit_tokens_.empty();
        if (device_id >= 0 && static_cast<std::size_t>(device_id) < kMaxDevices) {
            const auto& sc = devices_[static_cast<std::size_t>(device_id)].scratch;
            h_stage_kv = sc.h_stage_kv_pinned;
            h_stage_kv_bytes = sc.h_stage_kv_bytes;
            h_meta = sc.h_capture_meta_pinned;
            h_meta_cap = sc.h_capture_meta_cap;
            h_toks = sc.h_capture_tokens_pinned;
            h_toks_cap = sc.h_capture_tokens_cap;
            h_qsa_i8 = sc.h_stage_qsa_i8_pinned;
            h_qsa_sc = sc.h_stage_qsa_sc_pinned;
            h_qsa_cap = sc.h_stage_qsa_blocks_cap;
        }
    }

    auto abort_capture = [&](Status err) -> Status {
        std::lock_guard<std::mutex> lk(mu_);
        if (capture_generation_ == local_gen) {
            reset_capture_state_locked();
        }
        return err;
    };

    std::optional<::shelf::gpu::ScopedDevice> dev_scope;
    if (device_id >= 0) {
        auto sc = ::shelf::gpu::ScopedDevice::create(device_id);
        if (!sc.ok()) return abort_capture(sc.status());
        dev_scope.emplace(sc.release());
    }

    const auto& rkv = ctx.model_state.kv_rotg4;
    const std::uint32_t stride = ctx.model_state.block_table.block_table_stride;

    auto read_u32_d2h = [&](const std::uint32_t* dev_src, std::uint32_t count, std::uint32_t* host_dst) -> bool {
        if (h_meta != nullptr && count <= h_meta_cap) {
            if (hipMemcpyAsync(h_meta, dev_src, static_cast<std::size_t>(count) * sizeof(std::uint32_t),
                               hipMemcpyDeviceToHost, stream) != hipSuccess ||
                hipStreamSynchronize(stream) != hipSuccess) {
                return false;
            }
            std::memcpy(host_dst, h_meta, static_cast<std::size_t>(count) * sizeof(std::uint32_t));
            return true;
        }
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
        return hipMemcpy(host_dst, dev_src, static_cast<std::size_t>(count) * sizeof(std::uint32_t),
                         hipMemcpyDeviceToHost) == hipSuccess;
    };

    std::uint32_t first_pos = 0u;
    bool have_first_pos = false;
    if (ctx.row_positions != nullptr) {
        if (!read_u32_d2h(ctx.row_positions, 1u, &first_pos)) {
            return abort_capture(
                Status::hip_error("kv_bank capture pos", "D2H failed", __FILE__, __LINE__));
        }
        have_first_pos = true;
        const std::uint32_t cap_last_page_begin =
            (start_page + num_pages - 1u) * rkv.page_tokens;
        if (first_pos + ctx.actual_rows <= cap_last_page_begin) {
            return Status::make_ok();
        }
    }

    std::uint32_t slot = 0u;
    if (!read_u32_d2h(ctx.row_sequence_slots, 1u, &slot)) {
        return abort_capture(
            Status::hip_error("kv_bank capture slot", "D2H failed", __FILE__, __LINE__));
    }
    if (slot >= ctx.model_state.block_table.max_sequences) {
        return abort_capture(
            Status::invalid_state("kv_bank: sequence slot out of range", __FILE__, __LINE__));
    }

    std::vector<std::uint32_t> src_pages(num_pages, 0u);
    const std::uint32_t* bt_row =
        ctx.model_state.block_table.block_tables + static_cast<std::size_t>(slot) * stride +
        start_page;
    if (!read_u32_d2h(bt_row, num_pages, src_pages.data())) {
        return abort_capture(
            Status::hip_error("kv_bank capture block_table", "D2H failed", __FILE__, __LINE__));
    }

    PendingRankCapture rc{};
    rc.captured = true;
    rc.num_pages = num_pages;
    rc.page_tokens = rkv.page_tokens;
    rc.num_layers = rkv.num_attention_layers;
    rc.kv_heads = rkv.kv_heads;
    rc.head_dim = rkv.head_dim;
    rc.k_bytes_per_page = rkv.k_bytes_per_page;
    rc.v_bytes_per_page = rkv.v_bytes_per_page;
    rc.rotg4_format = rkv.format;

    const std::size_t k_layer_stride = static_cast<std::size_t>(rkv.k_bytes_per_layer);
    const std::size_t v_layer_stride = static_cast<std::size_t>(rkv.v_bytes_per_layer);
    const std::size_t k_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.k_bytes_per_page;
    const std::size_t v_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.v_bytes_per_page;

    rc.k_bytes.resize(static_cast<std::size_t>(rc.num_layers) * rc.num_pages * rc.k_bytes_per_page);
    rc.v_bytes.resize(static_cast<std::size_t>(rc.num_layers) * rc.num_pages * rc.v_bytes_per_page);

    struct StageCopyOp {
        std::uint8_t* dst;
        std::size_t off;
        std::size_t len;
    };
    const std::size_t pair_bytes =
        static_cast<std::size_t>(rc.k_bytes_per_page) + rc.v_bytes_per_page;
    const bool use_pinned_kv_d2h = (h_stage_kv != nullptr && h_stage_kv_bytes >= pair_bytes);
    std::vector<StageCopyOp> pending_ops;
    std::size_t stage_used = 0u;

    auto flush_d2h_stage = [&]() -> bool {
        if (pending_ops.empty()) return true;
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
        for (const auto& op : pending_ops) {
            std::memcpy(op.dst, h_stage_kv + op.off, op.len);
        }
        pending_ops.clear();
        stage_used = 0u;
        return true;
    };

    for (std::uint32_t l = 0u; l < rc.num_layers; ++l) {
        for (std::uint32_t p = 0u; p < rc.num_pages; ++p) {
            const std::uint32_t phys = src_pages[p];
            if (phys >= rkv.num_pages) {
                return abort_capture(
                    Status::invalid_state("kv_bank: captured page out of range", __FILE__, __LINE__));
            }
            const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr &&
                                  phys >= rkv.vram_num_pages);
            const std::uint32_t lp = is_host ? (phys - rkv.vram_num_pages) : phys;
            const std::uint8_t* src_k = is_host
                ? (rkv.k_host_pool + static_cast<std::size_t>(l) * k_host_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.k_bytes_per_page)
                : (rkv.k_pool + static_cast<std::size_t>(l) * k_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.k_bytes_per_page);
            const std::uint8_t* src_v = is_host
                ? (rkv.v_host_pool + static_cast<std::size_t>(l) * v_host_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.v_bytes_per_page)
                : (rkv.v_pool + static_cast<std::size_t>(l) * v_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.v_bytes_per_page);
            std::uint8_t* dst_k = rc.k_bytes.data() +
                (static_cast<std::size_t>(l) * rc.num_pages + p) * rc.k_bytes_per_page;
            std::uint8_t* dst_v = rc.v_bytes.data() +
                (static_cast<std::size_t>(l) * rc.num_pages + p) * rc.v_bytes_per_page;
            if (use_pinned_kv_d2h) {
                if (stage_used + pair_bytes > h_stage_kv_bytes) {
                    if (!flush_d2h_stage()) {
                        return abort_capture(
                            Status::hip_error("kv_bank capture stage sync", "hipStreamSynchronize failed", __FILE__, __LINE__));
                    }
                }
                const std::size_t off_k = stage_used;
                const std::size_t off_v = stage_used + rc.k_bytes_per_page;
                stage_used += pair_bytes;
                if (hipMemcpyAsync(h_stage_kv + off_k, src_k, rc.k_bytes_per_page, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipMemcpyAsync(h_stage_kv + off_v, src_v, rc.v_bytes_per_page, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                    return abort_capture(
                        Status::hip_error("kv_bank capture page D2H", "hipMemcpyAsync failed", __FILE__, __LINE__));
                }
                pending_ops.push_back(StageCopyOp{dst_k, off_k, rc.k_bytes_per_page});
                pending_ops.push_back(StageCopyOp{dst_v, off_v, rc.v_bytes_per_page});
            } else {
                if (hipMemcpy(dst_k, src_k, rc.k_bytes_per_page, hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(dst_v, src_v, rc.v_bytes_per_page, hipMemcpyDeviceToHost) != hipSuccess) {
                    return abort_capture(
                        Status::hip_error("kv_bank capture page D2H", "hipMemcpy failed", __FILE__, __LINE__));
                }
            }
        }
    }
    if (use_pinned_kv_d2h && !flush_d2h_stage()) {
        return abort_capture(
            Status::hip_error("kv_bank capture stage sync", "hipStreamSynchronize failed", __FILE__, __LINE__));
    }

    std::vector<std::int32_t> captured_tokens;
    bool captured_tokens_ok = false;
    bool captured_qsa_ok = false;
    std::vector<std::int8_t> captured_qsa_i8;
    std::vector<float> captured_qsa_sc;

    if (eff_tp_rank == 0u) {
        if (need_dev_tokens && have_first_pos &&
            ctx.external_input_count >= 1u && ctx.external_inputs[0] != nullptr) {
            const std::uint32_t cap_begin = start_page * rkv.page_tokens;
            const std::uint32_t cap_end = (start_page + num_pages) * rkv.page_tokens;
            const std::uint32_t batch_end = first_pos + ctx.actual_rows;
            const std::uint32_t ov_begin = std::max(cap_begin, first_pos);
            const std::uint32_t ov_end = std::min(cap_end, batch_end);
            if (ov_end > ov_begin) {
                const std::uint32_t cnt = ov_end - ov_begin;
                const std::uint32_t off = ov_begin - first_pos;
                captured_tokens.resize(cnt);
                const auto* dev_toks = static_cast<const std::int32_t*>(ctx.external_inputs[0]) + off;
                const std::size_t tok_bytes = static_cast<std::size_t>(cnt) * sizeof(std::int32_t);
                if (h_toks != nullptr && cnt <= h_toks_cap) {
                    if (hipMemcpyAsync(h_toks, dev_toks, tok_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess &&
                        hipStreamSynchronize(stream) == hipSuccess) {
                        std::memcpy(captured_tokens.data(), h_toks, tok_bytes);
                        captured_tokens_ok = true;
                    } else {
                        captured_tokens.clear();
                    }
                } else if (hipMemcpy(captured_tokens.data(), dev_toks, tok_bytes, hipMemcpyDeviceToHost) == hipSuccess) {
                    captured_tokens_ok = true;
                } else {
                    captured_tokens.clear();
                }
            }
        }

        if (global_muse_qsa_sidecar().fast_active()) {
            const MuseQsaDeviceView qv = global_muse_qsa_sidecar().device_view(device_id);
            const std::uint32_t blk_start = start_page * 4u;
            const std::uint32_t blk_count = num_pages * 4u;
            if (qv.k_cache_i8 != nullptr && qv.k_cache_scale != nullptr &&
                slot < qv.max_sequences && blk_start + blk_count <= qv.max_blocks) {
                captured_qsa_i8.resize(
                    static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count * kMuseQsaHeadDim);
                captured_qsa_sc.resize(
                    static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count);
                const bool use_pinned_qsa =
                    (h_qsa_i8 != nullptr && h_qsa_sc != nullptr && blk_count <= h_qsa_cap);
                for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
                    const std::size_t src_base =
                        (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + gl) * qv.max_blocks +
                        blk_start;
                    const std::size_t dst_base = static_cast<std::size_t>(gl) * blk_count;
                    const std::size_t i8_b = static_cast<std::size_t>(blk_count) * kMuseQsaHeadDim * sizeof(std::int8_t);
                    const std::size_t sc_b = static_cast<std::size_t>(blk_count) * sizeof(float);
                    if (use_pinned_qsa) {
                        if (hipMemcpyAsync(h_qsa_i8 + dst_base * kMuseQsaHeadDim,
                                           qv.k_cache_i8 + src_base * kMuseQsaHeadDim,
                                           i8_b, hipMemcpyDeviceToHost, stream) != hipSuccess ||
                            hipMemcpyAsync(h_qsa_sc + dst_base,
                                           qv.k_cache_scale + src_base,
                                           sc_b, hipMemcpyDeviceToHost, stream) != hipSuccess) {
                            return abort_capture(
                                Status::hip_error("kv_bank capture QSA D2H", "hipMemcpyAsync failed", __FILE__, __LINE__));
                        }
                    } else {
                        if (hipMemcpy(captured_qsa_i8.data() + dst_base * kMuseQsaHeadDim,
                                      qv.k_cache_i8 + src_base * kMuseQsaHeadDim,
                                      i8_b, hipMemcpyDeviceToHost) != hipSuccess ||
                            hipMemcpy(captured_qsa_sc.data() + dst_base,
                                      qv.k_cache_scale + src_base,
                                      sc_b, hipMemcpyDeviceToHost) != hipSuccess) {
                            return abort_capture(
                                Status::hip_error("kv_bank capture QSA D2H", "hipMemcpy failed", __FILE__, __LINE__));
                        }
                    }
                }
                if (use_pinned_qsa) {
                    if (hipStreamSynchronize(stream) != hipSuccess) {
                        return abort_capture(
                            Status::hip_error("kv_bank capture QSA sync", "hipStreamSynchronize failed", __FILE__, __LINE__));
                    }
                    std::memcpy(captured_qsa_i8.data(), h_qsa_i8, captured_qsa_i8.size());
                    std::memcpy(captured_qsa_sc.data(), h_qsa_sc, captured_qsa_sc.size() * sizeof(float));
                }
                captured_qsa_ok = true;
            }
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!capture_armed_ || capture_generation_ != local_gen) {
        return Status::make_ok();
    }
    if (pending_capture_.tp_size == 0u) {
        pending_capture_.tp_size = eff_tp_size;
        pending_capture_.ranks.resize(eff_tp_size);
    } else if (pending_capture_.tp_size != eff_tp_size) {
        reset_capture_state_locked();
        return Status::invalid_state("kv_bank: tp_size mismatch during capture commit", __FILE__, __LINE__);
    }
    if (pending_capture_.ranks[eff_tp_rank].captured) {
        return Status::make_ok();
    }
    pending_capture_.ranks[eff_tp_rank] = std::move(rc);
    pending_capture_.captured_count += 1u;
    if (eff_tp_rank == 0u) {
        if (captured_tokens_ok) {
            pending_capture_.has_tokens = true;
            pending_capture_.token_ids = std::move(captured_tokens);
        }
        if (captured_qsa_ok) {
            pending_capture_.has_qsa = true;
            pending_capture_.qsa_k_i8 = std::move(captured_qsa_i8);
            pending_capture_.qsa_k_scale = std::move(captured_qsa_sc);
        }
    }
    if (pending_capture_.captured_count < eff_tp_size) {
        return Status::make_ok();
    }

    const auto& r0 = pending_capture_.ranks[0];
    std::vector<const std::vector<std::uint8_t>*> k_ptrs;
    std::vector<const std::vector<std::uint8_t>*> v_ptrs;
    k_ptrs.reserve(eff_tp_size);
    v_ptrs.reserve(eff_tp_size);
    for (std::uint32_t r = 0u; r < eff_tp_size; ++r) {
        const auto& rk = pending_capture_.ranks[r];
        if (!rk.captured ||
            rk.num_pages != r0.num_pages ||
            rk.page_tokens != r0.page_tokens ||
            rk.num_layers != r0.num_layers ||
            rk.kv_heads != r0.kv_heads ||
            rk.head_dim != r0.head_dim ||
            rk.k_bytes_per_page != r0.k_bytes_per_page ||
            rk.v_bytes_per_page != r0.v_bytes_per_page ||
            rk.rotg4_format.k_bits != r0.rotg4_format.k_bits ||
            rk.rotg4_format.v_bits != r0.rotg4_format.v_bits) {
            reset_capture_state_locked();
            return Status::invalid_state("kv_bank: rank capture layout mismatch", __FILE__, __LINE__);
        }
        k_ptrs.push_back(&rk.k_bytes);
        v_ptrs.push_back(&rk.v_bytes);
    }

    MuseKvBankChunk chunk{};
    chunk.chunk_id = next_chunk_id_++;
    chunk.timestamp_unix = now_unix_seconds();
    chunk.num_pages = r0.num_pages;
    chunk.page_tokens = r0.page_tokens;
    chunk.num_layers = r0.num_layers;
    chunk.kv_heads = r0.kv_heads * eff_tp_size;
    chunk.head_dim = r0.head_dim;
    chunk.k_bytes_per_page = r0.k_bytes_per_page * eff_tp_size;
    chunk.v_bytes_per_page = r0.v_bytes_per_page * eff_tp_size;
    chunk.dtype = ::shelf::kernel::KVCacheDType::ROTG4;
    chunk.rotg4_format = r0.rotg4_format;
    chunk.role = capture_role_;
    chunk.tag = capture_tag_;
    chunk.entity_keys = capture_entity_keys_;

    if (eff_tp_size == 1u) {
        chunk.k_bytes = std::move(pending_capture_.ranks[0].k_bytes);
        chunk.v_bytes = std::move(pending_capture_.ranks[0].v_bytes);
    } else {
        const Status mk = kv_bank_merge_rank_kv_bytes(
            k_ptrs, r0.num_layers, r0.num_pages, r0.page_tokens, r0.k_bytes_per_page, chunk.k_bytes);
        if (!mk.ok()) {
            reset_capture_state_locked();
            return mk;
        }
        const Status mv = kv_bank_merge_rank_kv_bytes(
            v_ptrs, r0.num_layers, r0.num_pages, r0.page_tokens, r0.v_bytes_per_page, chunk.v_bytes);
        if (!mv.ok()) {
            reset_capture_state_locked();
            return mv;
        }
    }

    if (!capture_explicit_tokens_.empty()) {
        chunk.token_ids = capture_explicit_tokens_;
    } else if (pending_capture_.has_tokens) {
        chunk.token_ids = std::move(pending_capture_.token_ids);
    }

    if (pending_capture_.has_qsa) {
        chunk.has_qsa = true;
        chunk.qsa_k_i8 = std::move(pending_capture_.qsa_k_i8);
        chunk.qsa_k_scale = std::move(pending_capture_.qsa_k_scale);
        compute_qsa_centroid(chunk);
    }

    if (!capture_append_) {
        chunks_.clear();
    } else {
        apply_auto_tombstone_locked(
            chunk,
            capture_auto_tombstone_tag_,
            capture_auto_tombstone_qsa_th_,
            capture_auto_tombstone_require_key_match_);
    }

    last_captured_chunk_id_ = chunk.chunk_id;
    captures_completed_ += 1u;
    chunks_.push_back(std::move(chunk));
    index_dirty_ = true;
    reset_capture_state_locked();
    return Status::make_ok();
}

Status MuseKvBankRuntime::mount_selected_ranks_locked(
    const std::vector<MuseKvBankMountTarget>& targets,
    const std::vector<const MuseKvBankChunk*>& selected,
    std::uint32_t prealloc_max_sequences,
    std::uint32_t prealloc_block_table_stride,
    std::uint32_t prealloc_max_batch_rows) {
    if (targets.empty()) {
        return Status::invalid_argument("kv_bank: empty mount targets", __FILE__, __LINE__);
    }
    for (const auto& t : targets) {
        if (t.kv_pool == nullptr || t.tp_size == 0u || t.tp_rank >= t.tp_size ||
            t.device_id < 0 || static_cast<std::size_t>(t.device_id) >= kMaxDevices) {
            return Status::invalid_argument("kv_bank: invalid mount target", __FILE__, __LINE__);
        }
    }

    std::vector<std::uint64_t> want_ids;
    want_ids.reserve(selected.size());
    for (const auto* c : selected) {
        if (c != nullptr) want_ids.push_back(c->chunk_id);
    }

    bool same_targets = (active_mount_devices_.size() == targets.size());
    bool all_pages_empty = true;
    bool all_pages_nonempty = !active_mount_devices_.empty();
    if (same_targets) {
        for (std::size_t i = 0u; i < targets.size(); ++i) {
            const auto& t = targets[i];
            if (active_mount_devices_[i] != t.device_id) {
                same_targets = false;
                break;
            }
            const auto& dm = devices_[static_cast<std::size_t>(t.device_id)];
            if (dm.pool != t.kv_pool || dm.device_id != t.device_id ||
                dm.tp_rank != t.tp_rank || dm.tp_size != t.tp_size) {
                same_targets = false;
                break;
            }
            if (!dm.mounted_pages.empty()) all_pages_empty = false;
            else all_pages_nonempty = false;
        }
    }
    if (same_targets && mounted_chunk_ids_ == want_ids &&
        ((want_ids.empty() && all_pages_empty) || (!want_ids.empty() && all_pages_nonempty))) {
        return Status::make_ok();
    }

    const Status ust = unmount_all_locked(nullptr);
    if (!ust.ok()) return ust;

    std::uint32_t total_pages = 0u;
    bool all_have_qsa = !selected.empty();
    const MuseKvBankChunk* first_live = nullptr;
    for (const auto* c : selected) {
        if (c == nullptr || c->tombstone || c->num_pages == 0u) continue;
        if (first_live == nullptr) first_live = c;
        total_pages += c->num_pages;
        if (!c->has_qsa) all_have_qsa = false;
    }
    if (total_pages == 0u || first_live == nullptr) {
        mounted_qsa_blocks_ = 0u;
        mounted_chunk_ids_.clear();
        return Status::make_ok();
    }

    for (const auto& t : targets) {
        const auto& pool = *t.kv_pool;
        if (pool.dtype() != ::shelf::kernel::KVCacheDType::ROTG4 ||
            pool.num_attention_layers() != first_live->num_layers ||
            pool.page_tokens() != first_live->page_tokens) {
            return Status::invalid_argument("kv_bank: mount pool layout mismatch", __FILE__, __LINE__);
        }
        const auto rkv = ::shelf::state::make_paged_kv_rotg4_view(pool);
        for (const auto* cp : selected) {
            if (cp == nullptr || cp->tombstone || cp->num_pages == 0u) continue;
            const auto& c = *cp;
            if (c.num_layers != pool.num_attention_layers() ||
                c.page_tokens != pool.page_tokens() ||
                c.head_dim != rkv.head_dim ||
                c.kv_heads != rkv.kv_heads * t.tp_size ||
                c.k_bytes_per_page != rkv.k_bytes_per_page * t.tp_size ||
                c.v_bytes_per_page != rkv.v_bytes_per_page * t.tp_size ||
                c.rotg4_format.k_bits != rkv.format.k_bits ||
                c.rotg4_format.v_bits != rkv.format.v_bits) {
                return Status::invalid_argument("kv_bank: chunk layout incompatible with rank KV pool", __FILE__, __LINE__);
            }
            const std::size_t need_k =
                static_cast<std::size_t>(c.num_layers) * c.num_pages * c.k_bytes_per_page;
            const std::size_t need_v =
                static_cast<std::size_t>(c.num_layers) * c.num_pages * c.v_bytes_per_page;
            if (c.k_bytes.size() < need_k || c.v_bytes.size() < need_v) {
                return Status::invalid_argument("kv_bank: truncated chunk KV payload", __FILE__, __LINE__);
            }
        }
    }

    const std::uint32_t total_qsa_blocks = all_have_qsa ? (total_pages * 4u) : 0u;
    const std::uint32_t pre_seq = std::max<std::uint32_t>(1u, prealloc_max_sequences);
    const std::uint32_t pre_rows = std::max<std::uint32_t>(prealloc_max_batch_rows, 8192u);
    for (const auto& t : targets) {
        const std::uint32_t base_stride = prealloc_block_table_stride > 0u
            ? prealloc_block_table_stride
            : (std::max<std::uint32_t>(t.kv_pool->num_pages(), 8192u) + kKvBankPreallocMaxPages);
        const std::uint32_t extra_pages =
            (total_pages > kKvBankPreallocMaxPages) ? (total_pages - kKvBankPreallocMaxPages) : 0u;
        const std::uint32_t need_stride = std::max<std::uint32_t>(base_stride + extra_pages, total_pages);
        const Status est = ensure_device_scratch_locked(
            t.device_id, total_pages, total_qsa_blocks, pre_seq, need_stride, pre_rows);
        if (!est.ok()) return est;
    }

    std::vector<std::vector<::shelf::state::PageId>> alloc_per_target(targets.size());
    auto rollback_all = [&]() noexcept {
        for (std::size_t ti = 0u; ti < targets.size(); ++ti) {
            if (!alloc_per_target[ti].empty()) {
                (void)targets[ti].kv_pool->release_many(alloc_per_target[ti]);
                alloc_per_target[ti].clear();
            }
        }
    };

    for (std::size_t ti = 0u; ti < targets.size(); ++ti) {
        alloc_per_target[ti].reserve(total_pages);
        for (std::uint32_t i = 0u; i < total_pages; ++i) {
            auto res = targets[ti].kv_pool->allocate();
            if (!res.ok()) {
                rollback_all();
                return res.status();
            }
            alloc_per_target[ti].push_back(res.value());
        }
    }

    for (std::size_t ti = 0u; ti < targets.size(); ++ti) {
        const auto& t = targets[ti];
        auto& dm = devices_[static_cast<std::size_t>(t.device_id)];
        dm.pool = t.kv_pool;
        dm.device_id = t.device_id;
        dm.tp_rank = t.tp_rank;
        dm.tp_size = t.tp_size;
        auto& kv_pool = *t.kv_pool;
        auto& alloc_pages = alloc_per_target[ti];
        auto& sc = dm.scratch;

        auto dev_scope = ::shelf::gpu::ScopedDevice::create(t.device_id);
        if (!dev_scope.ok()) {
            rollback_all();
            return dev_scope.status();
        }

        const auto rkv = ::shelf::state::make_paged_kv_rotg4_view(kv_pool);
        const std::size_t k_layer_stride = static_cast<std::size_t>(rkv.k_bytes_per_layer);
        const std::size_t v_layer_stride = static_cast<std::size_t>(rkv.v_bytes_per_layer);
        const std::size_t k_host_layer_stride =
            static_cast<std::size_t>(rkv.host_num_pages) * rkv.k_bytes_per_page;
        const std::size_t v_host_layer_stride =
            static_cast<std::size_t>(rkv.host_num_pages) * rkv.v_bytes_per_page;
        const std::size_t pair_bytes =
            static_cast<std::size_t>(rkv.k_bytes_per_page) + rkv.v_bytes_per_page;
        std::size_t stage_used = 0u;

        std::uint32_t page_cursor = 0u;
        for (const auto* cp : selected) {
            if (cp == nullptr || cp->tombstone || cp->num_pages == 0u) continue;
            const auto& c = *cp;
            for (std::uint32_t p = 0u; p < c.num_pages; ++p) {
                const std::uint32_t global_p = page_cursor + p;
                const std::uint32_t dst_page = alloc_pages[global_p];
                const Status cst = kv_pool.clear_sink_device_if_dirty(dst_page, t.stream);
                if (!cst.ok()) {
                    rollback_all();
                    return cst;
                }
                const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr &&
                                      dst_page >= rkv.vram_num_pages);
                const std::uint32_t lp = is_host ? (dst_page - rkv.vram_num_pages) : dst_page;
                for (std::uint32_t l = 0u; l < c.num_layers; ++l) {
                    std::uint8_t* dst_k = is_host
                        ? (rkv.k_host_pool + static_cast<std::size_t>(l) * k_host_layer_stride +
                           static_cast<std::size_t>(lp) * rkv.k_bytes_per_page)
                        : (rkv.k_pool + static_cast<std::size_t>(l) * k_layer_stride +
                           static_cast<std::size_t>(lp) * rkv.k_bytes_per_page);
                    std::uint8_t* dst_v = is_host
                        ? (rkv.v_host_pool + static_cast<std::size_t>(l) * v_host_layer_stride +
                           static_cast<std::size_t>(lp) * rkv.v_bytes_per_page)
                        : (rkv.v_pool + static_cast<std::size_t>(l) * v_layer_stride +
                           static_cast<std::size_t>(lp) * rkv.v_bytes_per_page);
                    const std::uint8_t* full_k = c.k_bytes.data() +
                        (static_cast<std::size_t>(l) * c.num_pages + p) * c.k_bytes_per_page;
                    const std::uint8_t* full_v = c.v_bytes.data() +
                        (static_cast<std::size_t>(l) * c.num_pages + p) * c.v_bytes_per_page;
                    if (stage_used + pair_bytes > sc.h_stage_kv_bytes) {
                        if (hipStreamSynchronize(t.stream) != hipSuccess) {
                            rollback_all();
                            return Status::hip_error("kv_bank mount stage sync", "hipStreamSynchronize failed", __FILE__, __LINE__);
                        }
                        stage_used = 0u;
                    }
                    std::uint8_t* sk = sc.h_stage_kv_pinned + stage_used;
                    std::uint8_t* sv = sk + rkv.k_bytes_per_page;
                    stage_used += pair_bytes;
                    if (t.tp_size > 1u) {
                        const Status stk = kv_bank_slice_rank_kv_page(
                            full_k, c.page_tokens, c.k_bytes_per_page, t.tp_rank, t.tp_size, sk);
                        if (!stk.ok()) {
                            rollback_all();
                            return stk;
                        }
                        const Status stv = kv_bank_slice_rank_kv_page(
                            full_v, c.page_tokens, c.v_bytes_per_page, t.tp_rank, t.tp_size, sv);
                        if (!stv.ok()) {
                            rollback_all();
                            return stv;
                        }
                    } else {
                        std::memcpy(sk, full_k, rkv.k_bytes_per_page);
                        std::memcpy(sv, full_v, rkv.v_bytes_per_page);
                    }
                    if (hipMemcpyAsync(dst_k, sk, rkv.k_bytes_per_page, hipMemcpyHostToDevice, t.stream) != hipSuccess ||
                        hipMemcpyAsync(dst_v, sv, rkv.v_bytes_per_page, hipMemcpyHostToDevice, t.stream) != hipSuccess) {
                        rollback_all();
                        return Status::hip_error("kv_bank mount page H2D", "hipMemcpyAsync failed", __FILE__, __LINE__);
                    }
                }
            }
            page_cursor += c.num_pages;
        }

        const std::size_t pages_bytes = static_cast<std::size_t>(total_pages) * sizeof(std::uint32_t);
        std::memcpy(sc.h_stage_pages_pinned, alloc_pages.data(), pages_bytes);
        if (hipMemcpyAsync(sc.d_bank_pages, sc.h_stage_pages_pinned, pages_bytes,
                           hipMemcpyHostToDevice, t.stream) != hipSuccess) {
            rollback_all();
            return Status::hip_error("kv_bank upload d_bank_pages", "hipMemcpyAsync failed", __FILE__, __LINE__);
        }

        sc.qsa_uploaded = false;
        if (all_have_qsa) {
            std::uint32_t blk_cursor = 0u;
            for (const auto* cp : selected) {
                if (cp == nullptr || cp->tombstone || cp->num_pages == 0u) continue;
                const auto& c = *cp;
                const std::uint32_t cb = c.num_pages * 4u;
                for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
                    std::memcpy(
                        sc.h_stage_qsa_i8_pinned +
                            (static_cast<std::size_t>(gl) * total_qsa_blocks + blk_cursor) * kMuseQsaHeadDim,
                        c.qsa_k_i8.data() + static_cast<std::size_t>(gl) * cb * kMuseQsaHeadDim,
                        static_cast<std::size_t>(cb) * kMuseQsaHeadDim);
                    std::memcpy(
                        sc.h_stage_qsa_sc_pinned +
                            static_cast<std::size_t>(gl) * total_qsa_blocks + blk_cursor,
                        c.qsa_k_scale.data() + static_cast<std::size_t>(gl) * cb,
                        static_cast<std::size_t>(cb) * sizeof(float));
                }
                blk_cursor += cb;
            }
            const std::size_t i8_bytes =
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * kMuseQsaHeadDim;
            const std::size_t sc_bytes =
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * sizeof(float);
            if (hipMemcpyAsync(sc.d_qsa_k_i8, sc.h_stage_qsa_i8_pinned, i8_bytes,
                               hipMemcpyHostToDevice, t.stream) != hipSuccess ||
                hipMemcpyAsync(sc.d_qsa_k_scale, sc.h_stage_qsa_sc_pinned, sc_bytes,
                               hipMemcpyHostToDevice, t.stream) != hipSuccess) {
                rollback_all();
                return Status::hip_error("kv_bank upload QSA keys", "hipMemcpyAsync failed", __FILE__, __LINE__);
            }
            sc.qsa_uploaded = true;
        }
    }

    for (std::size_t ti = 0u; ti < targets.size(); ++ti) {
        const auto& t = targets[ti];
        auto dev_scope = ::shelf::gpu::ScopedDevice::create(t.device_id);
        if (!dev_scope.ok()) {
            rollback_all();
            return dev_scope.status();
        }
        if (hipStreamSynchronize(t.stream) != hipSuccess) {
            rollback_all();
            return Status::hip_error("kv_bank mount sync", "hipStreamSynchronize failed", __FILE__, __LINE__);
        }
        auto& dm = devices_[static_cast<std::size_t>(t.device_id)];
        if (dm.scratch.qsa_uploaded && total_qsa_blocks > 0u &&
            global_muse_qsa_sidecar().fast_active()) {
            const std::uint32_t qsa_len = std::max<std::uint32_t>(4096u, dm.scratch.bt_stride * 16u);
            const Status qst = global_muse_qsa_sidecar().ensure_device_ready(
                t.device_id, pre_seq, qsa_len, pre_rows);
            if (!qst.ok()) {
                rollback_all();
                return qst;
            }
        }
    }

    active_mount_devices_.clear();
    active_mount_devices_.reserve(targets.size());
    for (std::size_t ti = 0u; ti < targets.size(); ++ti) {
        const int dev = targets[ti].device_id;
        auto& dm = devices_[static_cast<std::size_t>(dev)];
        dm.mounted_pages = std::move(alloc_per_target[ti]);
        dm.pool = targets[ti].kv_pool;
        active_mount_devices_.push_back(dev);
    }
    mounted_qsa_blocks_ = total_qsa_blocks;
    mounted_chunk_ids_ = std::move(want_ids);
    mounted_tokens_.store(total_pages * first_live->page_tokens, std::memory_order_release);
    mount_flag_.store(true, std::memory_order_release);
    return Status::make_ok();
}

Status MuseKvBankRuntime::mount(
    ::shelf::state::PagedKVPool& kv_pool,
    int device_id,
    hipStream_t stream,
    std::uint32_t prealloc_max_sequences,
    std::uint32_t prealloc_block_table_stride,
    std::uint32_t prealloc_max_batch_rows) {
    std::vector<MuseKvBankMountTarget> targets{
        MuseKvBankMountTarget{&kv_pool, device_id, stream, 0u, 1u}
    };
    return mount_ranks(targets, prealloc_max_sequences, prealloc_block_table_stride, prealloc_max_batch_rows);
}

Status MuseKvBankRuntime::mount_chunks(
    ::shelf::state::PagedKVPool& kv_pool,
    int device_id,
    hipStream_t stream,
    const std::vector<std::uint64_t>& chunk_ids,
    std::uint32_t prealloc_max_sequences,
    std::uint32_t prealloc_block_table_stride,
    std::uint32_t prealloc_max_batch_rows) {
    std::vector<MuseKvBankMountTarget> targets{
        MuseKvBankMountTarget{&kv_pool, device_id, stream, 0u, 1u}
    };
    return mount_chunks_ranks(
        targets, chunk_ids, prealloc_max_sequences, prealloc_block_table_stride, prealloc_max_batch_rows);
}

Status MuseKvBankRuntime::mount_ranks(
    const std::vector<MuseKvBankMountTarget>& targets,
    std::uint32_t prealloc_max_sequences,
    std::uint32_t prealloc_block_table_stride,
    std::uint32_t prealloc_max_batch_rows) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const MuseKvBankChunk*> live;
    live.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        if (!c.tombstone && c.num_pages > 0u) {
            live.push_back(&c);
        }
    }
    return mount_selected_ranks_locked(
        targets, live, prealloc_max_sequences, prealloc_block_table_stride, prealloc_max_batch_rows);
}

Status MuseKvBankRuntime::mount_chunks_ranks(
    const std::vector<MuseKvBankMountTarget>& targets,
    const std::vector<std::uint64_t>& chunk_ids,
    std::uint32_t prealloc_max_sequences,
    std::uint32_t prealloc_block_table_stride,
    std::uint32_t prealloc_max_batch_rows) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const MuseKvBankChunk*> selected;
    selected.reserve(chunk_ids.size());
    for (std::uint64_t cid : chunk_ids) {
        for (const auto& c : chunks_) {
            if (c.chunk_id == cid && !c.tombstone && c.num_pages > 0u) {
                selected.push_back(&c);
                break;
            }
        }
    }
    return mount_selected_ranks_locked(
        targets, selected, prealloc_max_sequences, prealloc_block_table_stride, prealloc_max_batch_rows);
}

Status MuseKvBankRuntime::unmount(::shelf::state::PagedKVPool* kv_pool) {
    std::lock_guard<std::mutex> lk(mu_);
    return unmount_all_locked(kv_pool);
}

Status MuseKvBankRuntime::unmount_all() {
    std::lock_guard<std::mutex> lk(mu_);
    return unmount_all_locked(nullptr);
}

Status MuseKvBankRuntime::clear(::shelf::state::PagedKVPool* kv_pool) {
    std::lock_guard<std::mutex> lk(mu_);
    Status first = unmount_all_locked(kv_pool);
    reset_capture_state_locked();
    chunks_.clear();
    token_to_chunks_.clear();
    bigram_to_chunks_.clear();
    indexed_live_chunks_ = 0u;
    index_dirty_ = true;
    return first;
}

Status MuseKvBankRuntime::clear_all() {
    return clear(nullptr);
}

Status MuseKvBankRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    Status first = unmount_all_locked(nullptr);
    reset_capture_state_locked();
    chunks_.clear();
    token_to_chunks_.clear();
    bigram_to_chunks_.clear();
    indexed_live_chunks_ = 0u;
    index_dirty_ = true;
    const Status sst = release_all_device_scratch_locked();
    if (first.ok() && !sst.ok()) first = sst;
    return first;
}

Status MuseKvBankRuntime::prepare_step_view(
    const ::shelf::runtime::HostExecutionContext& ctx,
    int device_id,
    bool build_shifted_positions,
    hipStream_t stream,
    MuseKvBankStepView& out_view) {
    out_view = MuseKvBankStepView{};
    if (!mount_active()) return Status::make_ok();
    std::lock_guard<std::mutex> lk(mu_);
    if (ctx.num_requests != 1u ||
        ctx.actual_rows == 0u || ctx.row_sequence_slots == nullptr ||
        ctx.row_positions == nullptr || ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }
    DeviceMountState* dm = find_mount_by_device_locked(device_id);
    if (dm == nullptr || dm->mounted_pages.empty()) {
        return Status::make_ok();
    }

    std::optional<::shelf::gpu::ScopedDevice> dev_scope;
    if (dm->device_id >= 0) {
        auto sc = ::shelf::gpu::ScopedDevice::create(dm->device_id);
        if (!sc.ok()) return sc.status();
        dev_scope.emplace(sc.release());
    }

    auto& scratch = dm->scratch;
    const std::uint32_t m_pages = static_cast<std::uint32_t>(dm->mounted_pages.size());
    const std::uint32_t orig_stride = ctx.model_state.block_table.block_table_stride;
    const std::uint32_t max_seq = std::max<std::uint32_t>(1u, ctx.model_state.block_table.max_sequences);
    const std::uint32_t dst_stride = orig_stride + m_pages;
    if (scratch.d_block_tables == nullptr || scratch.d_bank_pages == nullptr ||
        scratch.bt_max_seq < max_seq || scratch.bt_stride < dst_stride) {
        return Status::make_ok();
    }
    if (build_shifted_positions &&
        (scratch.d_shifted_pos == nullptr || scratch.pos_cap < ctx.actual_rows)) {
        return Status::make_ok();
    }

    const std::uint32_t pos_offset = mounted_tokens_.load(std::memory_order_acquire);
    hipLaunchKernelGGL(
        muse_kv_bank_build_step_kernel,
        dim3(1u), dim3(256u), 0u, stream,
        ctx.row_sequence_slots,
        ctx.model_state.block_table.block_tables,
        orig_stride,
        max_seq,
        scratch.d_bank_pages,
        m_pages,
        scratch.d_block_tables,
        scratch.bt_stride,
        build_shifted_positions ? ctx.row_positions : nullptr,
        build_shifted_positions ? scratch.d_shifted_pos : nullptr,
        ctx.actual_rows,
        pos_offset);
    if (hipGetLastError() != hipSuccess) {
        return Status::hip_error("kv_bank build_step kernel", "launch failed", __FILE__, __LINE__);
    }

    if (build_shifted_positions && scratch.qsa_uploaded && mounted_qsa_blocks_ > 0u &&
        global_muse_qsa_sidecar().fast_active()) {
        const MuseQsaDeviceView qv = global_muse_qsa_sidecar().device_view(dm->device_id);
        if (qv.k_cache_i8 != nullptr && qv.k_cache_scale != nullptr &&
            mounted_qsa_blocks_ <= qv.max_blocks) {
            hipLaunchKernelGGL(
                muse_kv_bank_copy_qsa_keys_kernel,
                dim3(kMuseQsaGlobalLayers), dim3(256u), 0u, stream,
                ctx.row_sequence_slots,
                ctx.row_positions,
                scratch.d_qsa_k_i8,
                scratch.d_qsa_k_scale,
                mounted_qsa_blocks_,
                qv.k_cache_i8,
                qv.k_cache_scale,
                qv.max_sequences,
                qv.max_blocks);
            if (hipGetLastError() != hipSuccess) {
                return Status::hip_error("kv_bank copy_qsa kernel", "launch failed", __FILE__, __LINE__);
            }
        }
    }

    out_view.active = true;
    out_view.table.block_tables = scratch.d_block_tables;
    out_view.table.max_sequences = max_seq;
    out_view.table.block_table_stride = scratch.bt_stride;
    out_view.shifted_positions = build_shifted_positions ? scratch.d_shifted_pos : nullptr;
    out_view.pos_offset = pos_offset;
    out_view.bank_pages = m_pages;
    return Status::make_ok();
}

MuseKvBankSnapshot MuseKvBankRuntime::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    MuseKvBankSnapshot s{};
    s.capture_armed = capture_armed_;
    std::uint32_t mpages = 0u;
    for (int dev : active_mount_devices_) {
        if (dev >= 0 && static_cast<std::size_t>(dev) < kMaxDevices &&
            !devices_[static_cast<std::size_t>(dev)].mounted_pages.empty()) {
            mpages = static_cast<std::uint32_t>(devices_[static_cast<std::size_t>(dev)].mounted_pages.size());
            break;
        }
    }
    s.mounted = (mpages > 0u);
    s.total_chunks = static_cast<std::uint32_t>(chunks_.size());
    std::uint32_t live = 0u;
    std::uint32_t lpages = 0u;
    std::uint64_t bytes = 0u;
    for (const auto& c : chunks_) {
        bytes += c.k_bytes.size() + c.v_bytes.size() +
                 c.qsa_k_i8.size() + c.qsa_k_scale.size() * sizeof(float) +
                 c.token_ids.size() * sizeof(std::int32_t);
        if (!c.tombstone && c.num_pages > 0u) {
            ++live;
            lpages += c.num_pages;
        }
    }
    s.live_chunks = live;
    s.live_pages = lpages;
    s.mounted_pages = mpages;
    s.mounted_tokens = mounted_tokens_.load(std::memory_order_acquire);
    s.total_bytes = bytes;
    s.last_captured_chunk_id = last_captured_chunk_id_;
    s.captures_completed = captures_completed_;
    s.mounted_chunk_ids = mounted_chunk_ids_;
    return s;
}

MuseKvBankRuntime& global_muse_kv_bank() noexcept {
    static MuseKvBankRuntime instance;
    return instance;
}

}
