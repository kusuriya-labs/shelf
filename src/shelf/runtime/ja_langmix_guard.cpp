#include <shelf/runtime/ja_langmix_guard.h>

#include <shelf/core/gpu/scoped_device.h>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include "ja_langmix_tables.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <unordered_map>

namespace shelf::runtime {
namespace {

struct DeviceTableEntry {
    int device_id = -1;
    uint8_t* dev_ptr = nullptr;
};

constexpr size_t kFastDeviceSlots = 64;

std::mutex g_guard_mutex;
JaLangMixConfig g_config;
std::string g_loaded_model_dir;
std::array<std::atomic<uint8_t*>, kFastDeviceSlots> g_fast_device_classes{};
std::vector<DeviceTableEntry> g_device_entries;
uint32_t g_device_vocab_size = 0;
std::atomic<bool> g_enabled{false};

void free_device_entries_locked(std::vector<DeviceTableEntry>& entries) noexcept {
    for (const DeviceTableEntry& entry : entries) {
        if (entry.dev_ptr != nullptr) {
            auto dev_scope = gpu::ScopedDevice::create(entry.device_id);
            (void)dev_scope;
            (void)hipFree(entry.dev_ptr);
        }
        if (entry.device_id >= 0 &&
            static_cast<size_t>(entry.device_id) < kFastDeviceSlots) {
            g_fast_device_classes[static_cast<size_t>(entry.device_id)].store(
                nullptr, std::memory_order_release);
        }
    }
    entries.clear();
}

bool in_range_table(const detail::CodepointRange16* ranges, size_t count,
                    uint32_t cp) noexcept {
    if (cp > 0xFFFFu) return false;
    const uint16_t key = static_cast<uint16_t>(cp);
    const auto* it = std::upper_bound(
        ranges, ranges + count, key,
        [](uint16_t val, const detail::CodepointRange16& r) { return val < r.lo; });
    if (it == ranges) return false;
    --it;
    return it->lo <= key && key <= it->hi;
}

bool in_range_table(const detail::CodepointRange32* ranges, size_t count,
                    uint32_t cp) noexcept {
    const auto* it = std::upper_bound(
        ranges, ranges + count, cp,
        [](uint32_t val, const detail::CodepointRange32& r) { return val < r.lo; });
    if (it == ranges) return false;
    --it;
    return it->lo <= cp && cp <= it->hi;
}

bool is_jis_kanji(uint32_t cp) noexcept {
    if (cp == detail::kJisKanjiNonBmp) return true;
    if (cp > 0xFFFFu) return false;
    return std::binary_search(detail::kJisKanjiBmp.begin(), detail::kJisKanjiBmp.end(),
                              static_cast<uint16_t>(cp));
}

bool is_han_char(uint32_t cp) noexcept {
    return (0x4E00u <= cp && cp <= 0x9FFFu) ||
           (0x3400u <= cp && cp <= 0x4DBFu) ||
           (0xF900u <= cp && cp <= 0xFAFFu) ||
           (0x20000u <= cp && cp <= 0x2FA1Fu);
}

bool is_kana_char(uint32_t cp) noexcept {
    if ((0x3040u <= cp && cp <= 0x309Fu) ||
        (0x30A0u <= cp && cp <= 0x30FFu) ||
        (0x31F0u <= cp && cp <= 0x31FFu) ||
        (0xFF65u <= cp && cp <= 0xFF9Fu)) {
        return true;
    }
    return cp == 0x3005u || cp == 0x3006u || cp == 0x3007u || cp == 0x30FCu ||
           cp == 0x30FDu || cp == 0x30FEu || cp == 0x309Du || cp == 0x309Eu;
}

bool is_hangul_char(uint32_t cp) noexcept {
    return (0xAC00u <= cp && cp <= 0xD7AFu) ||
           (0x1100u <= cp && cp <= 0x11FFu) ||
           (0x3130u <= cp && cp <= 0x318Fu) ||
           (0xA960u <= cp && cp <= 0xA97Fu) ||
           (0xD7B0u <= cp && cp <= 0xD7FFu);
}

bool is_cp932_greek(uint32_t cp) noexcept {
    return (0x0391u <= cp && cp <= 0x03A1u) ||
           (0x03A3u <= cp && cp <= 0x03A9u) ||
           (0x03B1u <= cp && cp <= 0x03C1u) ||
           (0x03C3u <= cp && cp <= 0x03C9u);
}

bool is_greek_letter(uint32_t cp) noexcept {
    return in_range_table(detail::kGreekLetterRanges.data(),
                          detail::kGreekLetterRanges.size(), cp);
}

bool is_other_script_letter(uint32_t cp) noexcept {
    return in_range_table(detail::kOtherScriptRanges.data(),
                          detail::kOtherScriptRanges.size(), cp);
}

struct CodepointStats {
    bool has_hangul = false;
    bool has_non_jis_han = false;
    bool has_jis_ja = false;
    uint32_t greek_count = 0;
    bool greek_all_cp932 = true;
    bool other_non_greek = false;

    void observe(uint32_t cp) noexcept {
        if (is_hangul_char(cp)) {
            has_hangul = true;
        } else if (is_han_char(cp)) {
            if (is_jis_kanji(cp)) {
                has_jis_ja = true;
            } else {
                has_non_jis_han = true;
            }
        } else if (is_kana_char(cp)) {
            has_jis_ja = true;
        } else if (is_greek_letter(cp)) {
            ++greek_count;
            if (!is_cp932_greek(cp)) {
                greek_all_cp932 = false;
            }
        } else if (is_other_script_letter(cp)) {
            other_non_greek = true;
        }
    }

    LangMixTokenClass finalize() const noexcept {
        const bool has_other_script =
            other_non_greek || greek_count >= 2u ||
            (greek_count == 1u && !greek_all_cp932);
        if (has_hangul) return LangMixTokenClass::Hangul;
        if (has_other_script) return LangMixTokenClass::CyrillicOther;
        if (has_non_jis_han) return LangMixTokenClass::NonJisHanzi;
        if (has_jis_ja) return LangMixTokenClass::JisJa;
        return LangMixTokenClass::Neutral;
    }
};

LangMixTokenClass classify_incomplete_tail(const CodepointStats& prefix_stats,
                                           bool has_prefix,
                                           bool has_range,
                                           uint32_t cp_min,
                                           uint32_t cp_max) noexcept {
    if (has_prefix) {
        const LangMixTokenClass pcls = prefix_stats.finalize();
        if (pcls == LangMixTokenClass::Hangul ||
            pcls == LangMixTokenClass::CyrillicOther ||
            pcls == LangMixTokenClass::NonJisHanzi) {
            return pcls;
        }
    }
    if (!has_range) {
        return LangMixTokenClass::Neutral;
    }
    if ((0xAC00u <= cp_min && cp_max <= 0xD7AFu) ||
        (0x1100u <= cp_min && cp_max <= 0x11FFu)) {
        return LangMixTokenClass::Hangul;
    }
    constexpr uint32_t kNonCjkRanges[][2] = {
        {0x0400u, 0x06FFu},
        {0x0900u, 0x10FFu},
        {0x1200u, 0x137Fu},
        {0x1780u, 0x17FFu},
    };
    for (const auto& r : kNonCjkRanges) {
        if (r[0] <= cp_min && cp_max <= r[1]) {
            return LangMixTokenClass::CyrillicOther;
        }
    }
    return LangMixTokenClass::Neutral;
}

std::unordered_map<uint32_t, uint8_t> build_gpt2_unicode_to_byte() {
    std::vector<uint32_t> bs;
    bs.reserve(256);
    for (uint32_t c = 0x21u; c <= 0x7Eu; ++c) bs.push_back(c);
    for (uint32_t c = 0xA1u; c <= 0xACu; ++c) bs.push_back(c);
    for (uint32_t c = 0xAEu; c <= 0xFFu; ++c) bs.push_back(c);
    std::vector<uint32_t> cs = bs;
    uint32_t n = 0;
    for (uint32_t b = 0; b < 256u; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256u + n);
            ++n;
        }
    }
    std::unordered_map<uint32_t, uint8_t> map;
    map.reserve(256);
    for (size_t i = 0; i < bs.size(); ++i) {
        map.emplace(cs[i], static_cast<uint8_t>(bs[i]));
    }
    return map;
}

std::string decode_byte_level_surface(const std::string& surface,
                                      const std::unordered_map<uint32_t, uint8_t>& u2b) {
    std::string out;
    out.reserve(surface.size());
    size_t i = 0;
    const size_t n = surface.size();
    while (i < n) {
        uint32_t cp = 0;
        const unsigned char b0 = static_cast<unsigned char>(surface[i]);
        size_t len = 1;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = ((b0 & 0x1Fu) << 6) |
                 (static_cast<unsigned char>(surface[i + 1]) & 0x3Fu);
            len = 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(surface[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(surface[i + 2]) & 0x3Fu);
            len = 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(surface[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(surface[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(surface[i + 3]) & 0x3Fu);
            len = 4;
        } else {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        const auto it = u2b.find(cp);
        if (it != u2b.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(surface, i, len);
        }
        i += len;
    }
    return out;
}

std::string decode_metaspace_surface(const std::string& surface) {
    std::string out;
    out.reserve(surface.size());
    size_t i = 0;
    const size_t n = surface.size();
    while (i < n) {
        if (i + 2 < n &&
            static_cast<unsigned char>(surface[i]) == 0xE2u &&
            static_cast<unsigned char>(surface[i + 1]) == 0x96u &&
            static_cast<unsigned char>(surface[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(surface[i]);
            ++i;
        }
    }
    return out;
}

bool json_contains_type(const nlohmann::json& node, const char* type_name) {
    if (node.is_object()) {
        auto it = node.find("type");
        if (it != node.end() && it->is_string() && *it == type_name) {
            return true;
        }
        for (const auto& item : node.items()) {
            if (json_contains_type(item.value(), type_name)) return true;
        }
    } else if (node.is_array()) {
        for (const auto& item : node) {
            if (json_contains_type(item, type_name)) return true;
        }
    }
    return false;
}

uint32_t read_config_vocab_size(const std::filesystem::path& config_path) {
    std::ifstream in(config_path);
    if (!in.is_open()) return 0u;
    nlohmann::json cfg;
    try {
        in >> cfg;
    } catch (const nlohmann::json::exception&) {
        return 0u;
    }
    if (!cfg.is_object()) return 0u;
    if (cfg.contains("text_config") && cfg["text_config"].is_object()) {
        const auto& tc = cfg["text_config"];
        if (tc.contains("vocab_size") && tc["vocab_size"].is_number_integer()) {
            const int64_t v = tc["vocab_size"].get<int64_t>();
            if (v > 0) return static_cast<uint32_t>(v);
        }
    }
    if (cfg.contains("vocab_size") && cfg["vocab_size"].is_number_integer()) {
        const int64_t v = cfg["vocab_size"].get<int64_t>();
        if (v > 0) return static_cast<uint32_t>(v);
    }
    return 0u;
}

}  // namespace

LangMixTokenClass classify_ja_langmix_token_bytes(std::string_view raw_bytes) noexcept {
    if (raw_bytes.empty()) {
        return LangMixTokenClass::Neutral;
    }
    CodepointStats stats;
    bool has_prefix = false;
    size_t i = 0;
    const size_t n = raw_bytes.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(raw_bytes[i]);
        if (b0 < 0x80u) {
            stats.observe(b0);
            has_prefix = true;
            ++i;
            continue;
        }
        uint32_t seq_len = 0;
        uint32_t cp_min = 0;
        uint32_t extra_bits = 0;
        if (0xC2u <= b0 && b0 <= 0xDFu) {
            seq_len = 2;
            cp_min = (b0 & 0x1Fu) << 6;
            extra_bits = 6;
        } else if (0xE0u <= b0 && b0 <= 0xEFu) {
            seq_len = 3;
            cp_min = (b0 & 0x0Fu) << 12;
            extra_bits = 12;
        } else if (0xF0u <= b0 && b0 <= 0xF4u) {
            seq_len = 4;
            cp_min = (b0 & 0x07u) << 18;
            extra_bits = 18;
        } else {
            return classify_incomplete_tail(stats, has_prefix, false, 0u, 0u);
        }

        const size_t avail = n - i;
        if (avail >= seq_len) {
            uint32_t cp = cp_min;
            bool valid = true;
            for (uint32_t j = 1; j < seq_len; ++j) {
                const unsigned char bj = static_cast<unsigned char>(raw_bytes[i + j]);
                if (bj < 0x80u || bj > 0xBFu) {
                    valid = false;
                    break;
                }
                cp |= static_cast<uint32_t>(bj & 0x3Fu) << ((seq_len - 1u - j) * 6u);
            }
            if (valid) {
                if (seq_len == 3 && (cp < 0x0800u || (0xD800u <= cp && cp <= 0xDFFFu))) {
                    valid = false;
                } else if (seq_len == 4 && (cp < 0x10000u || cp > 0x10FFFFu)) {
                    valid = false;
                }
            }
            if (!valid) {
                return classify_incomplete_tail(stats, has_prefix, false, 0u, 0u);
            }
            stats.observe(cp);
            has_prefix = true;
            i += seq_len;
            continue;
        }

        for (size_t j = 1; j < avail; ++j) {
            const unsigned char bj = static_cast<unsigned char>(raw_bytes[i + j]);
            if (bj < 0x80u || bj > 0xBFu) {
                return classify_incomplete_tail(stats, has_prefix, false, 0u, 0u);
            }
            const uint32_t shift = (seq_len - 1u - static_cast<uint32_t>(j)) * 6u;
            cp_min |= static_cast<uint32_t>(bj & 0x3Fu) << shift;
            extra_bits -= 6u;
        }
        uint32_t cp_max = cp_min | ((1u << extra_bits) - 1u);
        if (seq_len == 3) {
            cp_min = std::max(cp_min, 0x0800u);
            cp_max = std::min(cp_max, 0xFFFFu);
        } else if (seq_len == 4) {
            cp_min = std::max(cp_min, 0x10000u);
            cp_max = std::min(cp_max, 0x10FFFFu);
        }
        return classify_incomplete_tail(stats, has_prefix, true, cp_min, cp_max);
    }
    return stats.finalize();
}

void JaLangMixRequestState::reset(bool start_post_think) noexcept {
    override_close_token_ = -1;
    post_think_ = start_post_think;
    in_fenced_code_ = false;
    fence_char_ = 0;
    fence_len_ = 0;
    at_line_start_ = true;
    line_leading_space_only_ = true;
    pending_fence_char_ = 0;
    pending_fence_count_ = 0;
    in_inline_code_ = false;
    inline_tick_len_ = 0;
    current_tick_run_ = 0;
    consecutive_newlines_ = 0;
    in_url_ = false;
    in_quote_ = false;
    in_latex_block_ = false;
    prev_backslash_ = false;
    pending_dollar_ = false;
    recent_tail_.clear();
}

void JaLangMixRequestState::reset_for_prompt(const std::vector<int32_t>& input_ids,
                                             int32_t override_close_token,
                                             const JaLangMixConfig* cfg) noexcept {
    const JaLangMixConfig& c = cfg != nullptr ? *cfg : ja_langmix_guard_config();
    const int32_t effective_close =
        c.close_token >= 0 ? c.close_token : override_close_token;
    bool start_post_think = (effective_close < 0);
    if (effective_close >= 0) {
        bool seen_open = false;
        bool in_think = false;
        for (int32_t tid : input_ids) {
            if (c.open_token >= 0 && tid == c.open_token) {
                seen_open = true;
                in_think = true;
            } else if (tid == effective_close) {
                in_think = false;
                start_post_think = true;
            }
        }
        if (seen_open && in_think) {
            start_post_think = false;
        }
    }
    reset(start_post_think);
    override_close_token_ = effective_close;
}

void JaLangMixRequestState::update_recent(unsigned char b) {
    if (recent_tail_.size() >= 15u) {
        recent_tail_.erase(0, recent_tail_.size() - 14u);
    }
    recent_tail_.push_back(static_cast<char>(b));
}

bool JaLangMixRequestState::ends_with(std::string_view suffix) const noexcept {
    if (recent_tail_.size() < suffix.size()) return false;
    return std::string_view(recent_tail_)
               .substr(recent_tail_.size() - suffix.size()) == suffix;
}

void JaLangMixRequestState::process_byte(unsigned char b) {
    update_recent(b);
    const char ch = static_cast<char>(b);

    if (in_url_) {
        const bool is_ws = (b == ' ' || b == '\t' || b == '\r' || b == '\n');
        const bool is_end_punct = (b == ')' || b == ']' || b == '>' ||
                                   b == '"' || b == '\'' || b == '`');
        if (is_ws || is_end_punct || b >= 0x80u) {
            in_url_ = false;
        }
    }

    if (pending_dollar_) {
        pending_dollar_ = false;
        if (b == '$' && !in_fenced_code_ && !in_inline_code_ && !in_url_ && !in_quote_) {
            in_latex_block_ = !in_latex_block_;
            prev_backslash_ = false;
            at_line_start_ = false;
            line_leading_space_only_ = false;
            return;
        }
    }

    if (b == '\n') {
        if (!in_fenced_code_ && current_tick_run_ > 0u) {
            if (!in_inline_code_) {
                in_inline_code_ = true;
                inline_tick_len_ = current_tick_run_;
            } else if (current_tick_run_ == inline_tick_len_) {
                in_inline_code_ = false;
                inline_tick_len_ = 0u;
            }
            current_tick_run_ = 0u;
        }
        at_line_start_ = true;
        line_leading_space_only_ = true;
        pending_fence_char_ = 0;
        pending_fence_count_ = 0u;
        ++consecutive_newlines_;
        if (!in_fenced_code_ && consecutive_newlines_ >= 2u) {
            in_inline_code_ = false;
            inline_tick_len_ = 0u;
            current_tick_run_ = 0u;
            in_quote_ = false;
        }
        prev_backslash_ = false;
        return;
    }

    if (b != '\r') {
        consecutive_newlines_ = 0u;
    }

    if (line_leading_space_only_) {
        if (b == ' ' || b == '\t') {
            at_line_start_ = false;
            prev_backslash_ = false;
            return;
        }
        if (b == '`' || b == '~') {
            if (pending_fence_char_ == 0 || pending_fence_char_ == ch) {
                pending_fence_char_ = ch;
                ++pending_fence_count_;
                if (!in_fenced_code_ && pending_fence_count_ == 3u) {
                    in_fenced_code_ = true;
                    fence_char_ = ch;
                    fence_len_ = 3u;
                    in_inline_code_ = false;
                    inline_tick_len_ = 0u;
                    current_tick_run_ = 0u;
                    prev_backslash_ = false;
                    at_line_start_ = false;
                    return;
                }
                if (in_fenced_code_ && ch == fence_char_ &&
                    pending_fence_count_ == fence_len_) {
                    in_fenced_code_ = false;
                    fence_char_ = 0;
                    fence_len_ = 0u;
                    pending_fence_char_ = 0;
                    pending_fence_count_ = 0u;
                    line_leading_space_only_ = false;
                    current_tick_run_ = 0u;
                    prev_backslash_ = false;
                    at_line_start_ = false;
                    return;
                }
                if (in_fenced_code_ && ch == fence_char_ &&
                    pending_fence_count_ > fence_len_) {
                    fence_len_ = pending_fence_count_;
                }
                if (b == '`' && !in_fenced_code_) {
                    ++current_tick_run_;
                }
                at_line_start_ = false;
                prev_backslash_ = false;
                return;
            }
        }
        line_leading_space_only_ = false;
        pending_fence_char_ = 0;
        pending_fence_count_ = 0u;
    }

    at_line_start_ = false;

    if (!in_fenced_code_) {
        if (b == '`') {
            ++current_tick_run_;
            if (current_tick_run_ == 3u) {
                in_fenced_code_ = true;
                fence_char_ = '`';
                fence_len_ = 3u;
                in_inline_code_ = false;
                inline_tick_len_ = 0u;
                current_tick_run_ = 0u;
            }
            prev_backslash_ = false;
            return;
        }
        if (current_tick_run_ > 0u) {
            if (!in_inline_code_) {
                in_inline_code_ = true;
                inline_tick_len_ = current_tick_run_;
            } else if (current_tick_run_ == inline_tick_len_) {
                in_inline_code_ = false;
                inline_tick_len_ = 0u;
            }
            current_tick_run_ = 0u;
        }

        if (!in_inline_code_) {
            if (ends_with("http://") || ends_with("https://") ||
                ends_with("ftp://") || ends_with("file://")) {
                in_url_ = true;
            }
            if (!in_url_) {
                if (!in_latex_block_) {
                    if (b == '"' && !prev_backslash_) {
                        in_quote_ = !in_quote_;
                    } else if (ends_with("\xE2\x80\x9C")) {
                        in_quote_ = true;
                    } else if (ends_with("\xE2\x80\x9D")) {
                        in_quote_ = false;
                    }
                }
                if (!in_quote_ && b == '$' && !prev_backslash_) {
                    pending_dollar_ = true;
                }
            }
        }
    }

    prev_backslash_ = (b == '\\' && !prev_backslash_);
}

void JaLangMixRequestState::ingest_text(std::string_view text) {
    for (unsigned char b : text) {
        process_byte(b);
    }
}

void JaLangMixRequestState::ingest_token(int32_t token_id, const JaLangMixConfig* cfg) {
    const JaLangMixConfig& c = cfg != nullptr ? *cfg : ja_langmix_guard_config();
    if (c.open_token >= 0 && token_id == c.open_token) {
        const int32_t saved_override = override_close_token_;
        reset(false);
        override_close_token_ = saved_override;
        return;
    }
    const int32_t effective_close =
        override_close_token_ >= 0 ? override_close_token_ : c.close_token;
    if (!post_think_) {
        if (effective_close >= 0 && token_id == effective_close) {
            post_think_ = true;
        }
        return;
    }
    if (token_id >= 0 && static_cast<size_t>(token_id) < c.token_surfaces.size()) {
        ingest_text(c.token_surfaces[static_cast<size_t>(token_id)]);
    }
}

uint8_t JaLangMixRequestState::active_flags(const JaLangMixConfig* cfg) const noexcept {
    (void)cfg;
    if (!post_think_ || in_fenced_code_ || in_inline_code_ || in_url_ ||
        in_quote_ || in_latex_block_) {
        return 0u;
    }
    return kLangMixGuardActiveBit;
}

Status load_ja_langmix_vocab_from_model_dir(const std::string& model_dir,
                                            JaLangMixConfig& out) {
    if (model_dir.empty()) {
        return Status::invalid_argument(
            "--ja-langmix-guard requires a non-empty model directory",
            __FILE__, __LINE__);
    }
    const std::filesystem::path dir(model_dir);
    const std::filesystem::path tokenizer_path = dir / "tokenizer.json";
    const std::string tokenizer_path_str = tokenizer_path.string();
    std::ifstream tj_in(tokenizer_path);
    if (!tj_in.is_open()) {
        const std::string msg =
            "failed to open " + tokenizer_path_str + " for --ja-langmix-guard";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    nlohmann::json tj;
    try {
        tj_in >> tj;
    } catch (const nlohmann::json::exception& e) {
        const std::string msg =
            "failed to parse " + tokenizer_path_str + ": " + e.what();
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (!tj.is_object() || !tj.contains("model") || !tj["model"].is_object() ||
        !tj["model"].contains("vocab")) {
        const std::string msg = tokenizer_path_str + " missing model.vocab";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (tj["model"]["vocab"].is_array()) {
        const std::string msg =
            "unsupported array model.vocab (e.g. Unigram) in " + tokenizer_path_str;
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (!tj["model"]["vocab"].is_object()) {
        const std::string msg =
            tokenizer_path_str + " model.vocab must be a JSON object";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }

    uint32_t max_tid_plus_1 = 0u;
    const auto& vocab_obj = tj["model"]["vocab"];
    for (const auto& item : vocab_obj.items()) {
        if (!item.value().is_number_integer()) continue;
        const int64_t tid = item.value().get<int64_t>();
        if (tid >= 0) {
            max_tid_plus_1 = std::max(max_tid_plus_1, static_cast<uint32_t>(tid) + 1u);
        }
    }
    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& item : tj["added_tokens"]) {
            if (!item.is_object() || !item.contains("id") ||
                !item["id"].is_number_integer()) {
                continue;
            }
            const int64_t tid = item["id"].get<int64_t>();
            if (tid >= 0) {
                max_tid_plus_1 =
                    std::max(max_tid_plus_1, static_cast<uint32_t>(tid) + 1u);
            }
        }
    }
    const uint32_t cfg_vocab = read_config_vocab_size(dir / "config.json");
    const uint32_t vocab_size = std::max(cfg_vocab, max_tid_plus_1);
    if (vocab_size == 0u) {
        return Status::invalid_argument(
            "empty vocabulary in tokenizer.json", __FILE__, __LINE__);
    }

    const bool use_byte_level =
        (tj.contains("decoder") && json_contains_type(tj["decoder"], "ByteLevel")) ||
        (tj.contains("pre_tokenizer") &&
         json_contains_type(tj["pre_tokenizer"], "ByteLevel"));
    const bool use_metaspace =
        !use_byte_level &&
        ((tj.contains("decoder") && json_contains_type(tj["decoder"], "Metaspace")) ||
         (tj.contains("pre_tokenizer") &&
          json_contains_type(tj["pre_tokenizer"], "Metaspace")));

    out.token_surfaces.assign(vocab_size, std::string{});
    out.token_classes.assign(vocab_size, static_cast<uint8_t>(LangMixTokenClass::Neutral));
    std::vector<uint8_t> has_entry(vocab_size, 0u);
    std::vector<uint8_t> is_special(vocab_size, 0u);

    int32_t open_token = -1;
    int32_t close_token = -1;

    const auto u2b = use_byte_level ? build_gpt2_unicode_to_byte()
                                    : std::unordered_map<uint32_t, uint8_t>{};
    for (const auto& [surface, id_val] : vocab_obj.items()) {
        if (!id_val.is_number_integer()) continue;
        const int64_t tid = id_val.get<int64_t>();
        if (tid < 0 || static_cast<uint64_t>(tid) >= vocab_size) continue;
        const size_t idx = static_cast<size_t>(tid);
        std::string decoded;
        if (use_byte_level) {
            decoded = decode_byte_level_surface(surface, u2b);
        } else if (use_metaspace) {
            decoded = decode_metaspace_surface(surface);
        } else {
            decoded = surface;
        }
        if (decoded == "<think>") open_token = static_cast<int32_t>(tid);
        if (decoded == "</think>") close_token = static_cast<int32_t>(tid);
        out.token_surfaces[idx] = std::move(decoded);
        has_entry[idx] = 1u;
    }

    if (tj.contains("added_tokens") && tj["added_tokens"].is_array()) {
        for (const auto& item : tj["added_tokens"]) {
            if (!item.is_object() || !item.contains("id") || !item.contains("content")) {
                continue;
            }
            if (!item["id"].is_number_integer() || !item["content"].is_string()) {
                continue;
            }
            const int64_t tid = item["id"].get<int64_t>();
            if (tid < 0 || static_cast<uint64_t>(tid) >= vocab_size) continue;
            const size_t idx = static_cast<size_t>(tid);
            const std::string content = item["content"].get<std::string>();
            if (content == "<think>") open_token = static_cast<int32_t>(tid);
            if (content == "</think>") close_token = static_cast<int32_t>(tid);
            out.token_surfaces[idx] = content;
            has_entry[idx] = 1u;
            is_special[idx] = 1u;
        }
    }

    for (uint32_t tid = 0u; tid < vocab_size; ++tid) {
        if (!has_entry[tid] || is_special[tid]) {
            out.token_classes[tid] = static_cast<uint8_t>(LangMixTokenClass::Neutral);
        } else {
            out.token_classes[tid] = static_cast<uint8_t>(
                classify_ja_langmix_token_bytes(out.token_surfaces[tid]));
        }
    }

    out.open_token = open_token;
    out.close_token = close_token;
    return Status::make_ok();
}

bool ja_langmix_guard_enabled() noexcept {
    return g_enabled.load(std::memory_order_acquire);
}

const JaLangMixConfig& ja_langmix_guard_config() {
    return g_config;
}

const uint8_t* ja_langmix_device_classes_for_device(int device_id) noexcept {
    if (!g_enabled.load(std::memory_order_acquire) || device_id < 0) {
        return nullptr;
    }
    if (static_cast<size_t>(device_id) < kFastDeviceSlots) {
        return g_fast_device_classes[static_cast<size_t>(device_id)].load(
            std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lock(g_guard_mutex);
    for (const DeviceTableEntry& entry : g_device_entries) {
        if (entry.device_id == device_id) {
            return entry.dev_ptr;
        }
    }
    return nullptr;
}

const uint8_t* ja_langmix_device_classes() noexcept {
    int cur_dev = 0;
    if (hipGetDevice(&cur_dev) != hipSuccess) {
        cur_dev = 0;
    }
    return ja_langmix_device_classes_for_device(cur_dev);
}

uint32_t ja_langmix_device_vocab_size() noexcept {
    return g_device_vocab_size;
}

Status init_ja_langmix_guard(const std::string& model_dir,
                             const std::vector<int>& device_ids) {
    std::vector<int> unique_devices;
    unique_devices.reserve(device_ids.empty() ? 1u : device_ids.size());
    for (int dev : device_ids) {
        if (dev < 0) {
            return Status::invalid_argument("invalid negative device id for --ja-langmix-guard",
                                            __FILE__, __LINE__);
        }
        if (std::find(unique_devices.begin(), unique_devices.end(), dev) ==
            unique_devices.end()) {
            unique_devices.push_back(dev);
        }
    }
    if (unique_devices.empty()) {
        unique_devices.push_back(0);
    }

    std::lock_guard<std::mutex> lock(g_guard_mutex);
    if (g_enabled.load(std::memory_order_relaxed) && g_loaded_model_dir == model_dir &&
        !g_device_entries.empty()) {
        bool all_present = true;
        for (int dev : unique_devices) {
            const bool found = std::any_of(
                g_device_entries.begin(), g_device_entries.end(),
                [dev](const DeviceTableEntry& e) {
                    return e.device_id == dev && e.dev_ptr != nullptr;
                });
            if (!found) {
                all_present = false;
                break;
            }
        }
        if (all_present) {
            return Status::make_ok();
        }
    }

    JaLangMixConfig cfg;
    cfg.enabled = true;
    Status st = load_ja_langmix_vocab_from_model_dir(model_dir, cfg);
    if (!st.ok()) return st;

    const size_t bytes = cfg.token_classes.size();
    std::vector<DeviceTableEntry> new_entries;
    new_entries.reserve(unique_devices.size());

    for (int dev : unique_devices) {
        auto dev_scope = gpu::ScopedDevice::create(dev);
        if (!dev_scope.ok()) {
            free_device_entries_locked(new_entries);
            return dev_scope.status();
        }
        uint8_t* dev_ptr = nullptr;
        const hipError_t malloc_err = hipMalloc(reinterpret_cast<void**>(&dev_ptr), bytes);
        if (malloc_err != hipSuccess) {
            free_device_entries_locked(new_entries);
            return Status::hip_error("langmix hipMalloc", hipGetErrorString(malloc_err),
                                     __FILE__, __LINE__);
        }
        const hipError_t copy_err =
            hipMemcpy(dev_ptr, cfg.token_classes.data(), bytes, hipMemcpyHostToDevice);
        if (copy_err != hipSuccess) {
            (void)hipFree(dev_ptr);
            free_device_entries_locked(new_entries);
            return Status::hip_error("langmix hipMemcpy", hipGetErrorString(copy_err),
                                     __FILE__, __LINE__);
        }
        new_entries.push_back(DeviceTableEntry{dev, dev_ptr});
    }

    g_enabled.store(false, std::memory_order_release);
    free_device_entries_locked(g_device_entries);
    for (auto& slot : g_fast_device_classes) {
        slot.store(nullptr, std::memory_order_release);
    }
    for (const DeviceTableEntry& entry : new_entries) {
        if (entry.device_id >= 0 &&
            static_cast<size_t>(entry.device_id) < kFastDeviceSlots) {
            g_fast_device_classes[static_cast<size_t>(entry.device_id)].store(
                entry.dev_ptr, std::memory_order_release);
        }
    }
    g_device_entries = std::move(new_entries);
    g_device_vocab_size = static_cast<uint32_t>(bytes);
    g_loaded_model_dir = model_dir;
    g_config = std::move(cfg);
    g_enabled.store(true, std::memory_order_release);

    std::fprintf(stderr,
                 "[ja_langmix_guard] enabled devices=%zu vocab=%u open_token=%d close_token=%d "
                 "tau_hanzi=%.2f delta_hanzi=%.2f tau_other=%.2f delta_other=%.2f\n",
                 g_device_entries.size(), g_device_vocab_size, g_config.open_token,
                 g_config.close_token, g_config.tau_hanzi, g_config.delta_hanzi,
                 g_config.tau_other, g_config.delta_other);
    return Status::make_ok();
}

Status init_ja_langmix_guard(const std::string& model_dir, int device_id) {
    return init_ja_langmix_guard(model_dir, std::vector<int>{device_id});
}

void shutdown_ja_langmix_guard() noexcept {
    std::lock_guard<std::mutex> lock(g_guard_mutex);
    g_enabled.store(false, std::memory_order_release);
    free_device_entries_locked(g_device_entries);
    for (auto& slot : g_fast_device_classes) {
        slot.store(nullptr, std::memory_order_release);
    }
    g_device_vocab_size = 0;
    g_loaded_model_dir.clear();
    g_config = JaLangMixConfig{};
}

}  // namespace shelf::runtime
