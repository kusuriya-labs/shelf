#pragma once

#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_abi.h>

#include <cstdint>

#if !defined(SHELF_GPU_MCU_HSACO)
#include <algorithm>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#endif

namespace shelf::runtime::gpu_mcu::sampling {

SHELF_IN_WGP_INLINE uint32_t dfa_transition_at(
    const InWgpDfaDesc& dfa,
    uint32_t state,
    uint32_t token_class) noexcept {
    if (dfa.enabled == 0u || dfa.transitions == nullptr) return kInWgpDfaInvalidState;
    if (state >= dfa.num_states || token_class >= dfa.num_token_classes) {
        return kInWgpDfaInvalidState;
    }
    const uint32_t nxt = dfa.transitions[static_cast<size_t>(state) * dfa.num_token_classes + token_class];
    if (nxt >= dfa.num_states) return kInWgpDfaInvalidState;
    return nxt;
}

SHELF_IN_WGP_INLINE uint32_t dfa_token_next_state(
    const InWgpDfaDesc& dfa,
    uint32_t state,
    int32_t token_id) noexcept {
    if (dfa.enabled == 0u || dfa.transitions == nullptr || dfa.token_to_class == nullptr) {
        return kInWgpDfaInvalidState;
    }
    if (state >= dfa.num_states || token_id < 0 ||
        static_cast<uint32_t>(token_id) >= dfa.vocab_size) {
        return kInWgpDfaInvalidState;
    }
    const uint16_t tc = dfa.token_to_class[token_id];
    if (tc == kInWgpDfaUnmappedClass || tc >= dfa.num_token_classes) {
        return kInWgpDfaInvalidState;
    }
    return dfa_transition_at(dfa, state, tc);
}

SHELF_IN_WGP_INLINE bool dfa_state_has_outgoing(
    const InWgpDfaDesc& dfa,
    uint32_t state) noexcept {
    if (dfa.enabled == 0u || dfa.transitions == nullptr || state >= dfa.num_states) {
        return false;
    }
    const uint32_t* row = dfa.transitions + static_cast<size_t>(state) * dfa.num_token_classes;
    for (uint32_t tc = 0u; tc < dfa.num_token_classes; ++tc) {
        if (row[tc] < dfa.num_states) return true;
    }
    return false;
}

SHELF_IN_WGP_INLINE bool dfa_can_finish(
    const InWgpSamplingState& s, uint32_t next, uint32_t spec_count) noexcept {
    if (next >= s.dfa.num_states) return false;
    if (s.dfa.bounded_states == 0u || s.generation_limit == 0u) return true;
    if (next >= 64u || next >= s.dfa.bounded_states ||
        s.history_total_steps >= s.generation_limit) return false;
    const uint32_t need = s.dfa.min_tokens_to_accept[next];
    return need != 255u && static_cast<uint64_t>(spec_count) + need <
           s.generation_limit - s.history_total_steps;
}

#if !defined(SHELF_GPU_MCU_HSACO)

struct CompiledInWgpDfa {
    uint32_t num_states = 0u;
    uint32_t num_token_classes = 0u;
    uint32_t start_state = 0u;
    uint32_t accept_state = 0u;
    uint32_t max_table_bytes = kInWgpDefaultDfaMaxTableBytes;
    uint32_t actual_table_bytes = 0u;
    uint32_t vocab_size = 0u;
    uint8_t min_tokens_to_accept[64]{};
    bool fits_in_wgp = false;
    std::vector<uint32_t> transitions;
    std::vector<uint16_t> token_to_class;

    InWgpDfaDesc view() const noexcept {
        InWgpDfaDesc d{};
        d.enabled = num_states > 0u ? 1u : 0u;
        d.num_states = num_states;
        d.num_token_classes = num_token_classes;
        d.start_state = start_state;
        d.max_table_bytes = max_table_bytes;
        d.actual_table_bytes = actual_table_bytes;
        d.vocab_size = vocab_size;
        d.transition_count = transitions.size();
        d.transitions = transitions.empty() ? nullptr : transitions.data();
        d.token_to_class = token_to_class.empty() ? nullptr : token_to_class.data();
        d.bounded_states = num_states;
        std::copy_n(min_tokens_to_accept, 64u, d.min_tokens_to_accept);
        return d;
    }
};

namespace detail {

inline constexpr uint32_t kJsonKeyHex = 19u;
inline constexpr uint32_t kJsonValueHex = 23u;
inline constexpr uint32_t kJsonLiteral = 27u;
inline constexpr std::string_view kJsonLiteralTail = "ruealseull";
inline constexpr uint32_t kJsonKeyUtf8 = 37u;
inline constexpr uint32_t kJsonValueUtf8 = 44u;
inline constexpr uint32_t kJsonObjStates = 51u;
inline constexpr uint32_t kJsonStStart = 0u;
inline constexpr uint32_t kJsonStObjOpen = 1u;
inline constexpr uint32_t kJsonStKeyStr = 2u;
inline constexpr uint32_t kJsonStKeyEsc = 3u;
inline constexpr uint32_t kJsonStAfterKey = 4u;
inline constexpr uint32_t kJsonStAfterColon = 5u;
inline constexpr uint32_t kJsonStValStr = 6u;
inline constexpr uint32_t kJsonStValEsc = 7u;
inline constexpr uint32_t kJsonStNumSign = 8u;
inline constexpr uint32_t kJsonStNumZero = 9u;
inline constexpr uint32_t kJsonStNumInt = 10u;
inline constexpr uint32_t kJsonStNumDot = 11u;
inline constexpr uint32_t kJsonStNumFrac = 12u;
inline constexpr uint32_t kJsonStNumExpSign = 13u;
inline constexpr uint32_t kJsonStNumExpReq = 14u;
inline constexpr uint32_t kJsonStNumExp = 15u;
inline constexpr uint32_t kJsonStAfterVal = 16u;
inline constexpr uint32_t kJsonStAfterComma = 17u;
inline constexpr uint32_t kJsonStDone = 18u;

inline bool is_json_ws(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_json_escape_char(unsigned char c) noexcept {
    return c == '"' || c == '\\' || c == '/' || c == 'b' ||
           c == 'f' || c == 'n' || c == 'r' || c == 't';
}

inline uint32_t utf8_lead(unsigned char c, uint32_t base) noexcept {
    if (c < 0xC2 || c > 0xF4) return kInWgpDfaInvalidState;
    if (c < 0xE0) return base;
    if (c == 0xE0) return base + 3u;
    if (c == 0xED) return base + 4u;
    if (c < 0xF0) return base + 1u;
    if (c == 0xF0) return base + 5u;
    if (c == 0xF4) return base + 6u;
    return base + 2u;
}

inline uint32_t step_json_obj_piece(uint32_t state, std::string_view piece) noexcept {
    if (piece.empty() || state >= kJsonObjStates) return kInWgpDfaInvalidState;
    size_t i = 0u;
    uint32_t st = state;
    while (i < piece.size()) {
        const unsigned char c = static_cast<unsigned char>(piece[i]);
        if (st >= kJsonKeyUtf8) {
            const bool key = st < kJsonValueUtf8;
            const uint32_t base = key ? kJsonKeyUtf8 : kJsonValueUtf8;
            const uint32_t kind = st - base;
            if (c < 0x80 || c > 0xBF || (kind == 3u && c < 0xA0) ||
                (kind == 4u && c > 0x9F) || (kind == 5u && c < 0x90) ||
                (kind == 6u && c > 0x8F)) return kInWgpDfaInvalidState;
            st = kind == 0u ? (key ? kJsonStKeyStr : kJsonStValStr)
                 : (kind == 2u || kind >= 5u) ? base + 1u : base;
            ++i;
            continue;
        }
        if (st >= kJsonLiteral) {
            const uint32_t pos = st - kJsonLiteral;
            if (c != static_cast<unsigned char>(kJsonLiteralTail[pos])) return kInWgpDfaInvalidState;
            st = pos == 2u || pos == 6u || pos == 9u ? kJsonStAfterVal : st + 1u;
            ++i;
            continue;
        }
        if (st >= kJsonKeyHex) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                  (c >= 'A' && c <= 'F'))) return kInWgpDfaInvalidState;
            st = st == kJsonKeyHex + 3u ? kJsonStKeyStr :
                 st == kJsonValueHex + 3u ? kJsonStValStr : st + 1u;
            ++i;
            continue;
        }
        switch (st) {
            case kJsonStStart:
                if (is_json_ws(c)) { ++i; break; }
                if (c == '{') { st = kJsonStObjOpen; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStObjOpen:
                if (is_json_ws(c)) { ++i; break; }
                if (c == '"') { st = kJsonStKeyStr; ++i; break; }
                if (c == '}') { st = kJsonStDone; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStKeyStr:
                if (c >= 0x80u) {
                    st = utf8_lead(c, kJsonKeyUtf8);
                    if (st == kInWgpDfaInvalidState) return st;
                    ++i;
                    break;
                }
                if (c == '"') { st = kJsonStAfterKey; ++i; break; }
                if (c == '\\') { st = kJsonStKeyEsc; ++i; break; }
                if (c < 0x20u) return kInWgpDfaInvalidState;
                ++i;
                break;
            case kJsonStKeyEsc:
                if (c == 'u') { st = kJsonKeyHex; ++i; break; }
                if (is_json_escape_char(c)) { st = kJsonStKeyStr; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStAfterKey:
                if (is_json_ws(c)) { ++i; break; }
                if (c == ':') { st = kJsonStAfterColon; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStAfterColon:
                if (is_json_ws(c)) { ++i; break; }
                if (c == '"') { st = kJsonStValStr; ++i; break; }
                if (c == '-') { st = kJsonStNumSign; ++i; break; }
                if (c == '0') { st = kJsonStNumZero; ++i; break; }
                if (c >= '1' && c <= '9') { st = kJsonStNumInt; ++i; break; }
                if (c == 't') { st = kJsonLiteral; ++i; break; }
                if (c == 'f') { st = kJsonLiteral + 3u; ++i; break; }
                if (c == 'n') { st = kJsonLiteral + 7u; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStValStr:
                if (c >= 0x80u) {
                    st = utf8_lead(c, kJsonValueUtf8);
                    if (st == kInWgpDfaInvalidState) return st;
                    ++i;
                    break;
                }
                if (c == '"') { st = kJsonStAfterVal; ++i; break; }
                if (c == '\\') { st = kJsonStValEsc; ++i; break; }
                if (c < 0x20u) return kInWgpDfaInvalidState;
                ++i;
                break;
            case kJsonStValEsc:
                if (c == 'u') { st = kJsonValueHex; ++i; break; }
                if (is_json_escape_char(c)) { st = kJsonStValStr; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumSign:
                if (c == '0') { st = kJsonStNumZero; ++i; break; }
                if (c >= '1' && c <= '9') { st = kJsonStNumInt; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumZero:
                if (c == '.') { st = kJsonStNumDot; ++i; break; }
                if (c == 'e' || c == 'E') { st = kJsonStNumExpSign; ++i; break; }
                if (is_json_ws(c)) { st = kJsonStAfterVal; ++i; break; }
                if (c == ',') { st = kJsonStAfterComma; ++i; break; }
                if (c == '}') { st = kJsonStDone; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumInt:
                if (c >= '0' && c <= '9') { ++i; break; }
                if (c == '.') { st = kJsonStNumDot; ++i; break; }
                if (c == 'e' || c == 'E') { st = kJsonStNumExpSign; ++i; break; }
                if (is_json_ws(c)) { st = kJsonStAfterVal; ++i; break; }
                if (c == ',') { st = kJsonStAfterComma; ++i; break; }
                if (c == '}') { st = kJsonStDone; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumDot:
                if (c >= '0' && c <= '9') { st = kJsonStNumFrac; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumFrac:
                if (c >= '0' && c <= '9') { ++i; break; }
                if (c == 'e' || c == 'E') { st = kJsonStNumExpSign; ++i; break; }
                if (is_json_ws(c)) { st = kJsonStAfterVal; ++i; break; }
                if (c == ',') { st = kJsonStAfterComma; ++i; break; }
                if (c == '}') { st = kJsonStDone; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumExpSign:
                if (c == '+' || c == '-') { st = kJsonStNumExpReq; ++i; break; }
                if (c >= '0' && c <= '9') { st = kJsonStNumExp; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumExpReq:
                if (c >= '0' && c <= '9') { st = kJsonStNumExp; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStNumExp:
                if (c >= '0' && c <= '9') { ++i; break; }
                if (is_json_ws(c)) { st = kJsonStAfterVal; ++i; break; }
                if (c == ',') { st = kJsonStAfterComma; ++i; break; }
                if (c == '}') { st = kJsonStDone; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStAfterVal:
                if (is_json_ws(c)) { ++i; break; }
                if (c == ',') { st = kJsonStAfterComma; ++i; break; }
                if (c == '}') { st = kJsonStDone; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStAfterComma:
                if (is_json_ws(c)) { ++i; break; }
                if (c == '"') { st = kJsonStKeyStr; ++i; break; }
                return kInWgpDfaInvalidState;
            case kJsonStDone:
                if (is_json_ws(c)) { ++i; break; }
                return kInWgpDfaInvalidState;
            default:
                return kInWgpDfaInvalidState;
        }
    }
    return st;
}

}

inline CompiledInWgpDfa compile_json_object_dfa_from_vocab(
    std::span<const std::string> token_pieces,
    std::span<const int32_t> stop_tokens,
    uint32_t max_table_bytes = kInWgpDefaultDfaMaxTableBytes,
    uint32_t vocab_size_override = 0u) {
    CompiledInWgpDfa out{};
    const uint32_t vocab = vocab_size_override > token_pieces.size()
                               ? vocab_size_override
                               : static_cast<uint32_t>(token_pieces.size());
    out.num_states = detail::kJsonObjStates;
    out.start_state = detail::kJsonStStart;
    out.accept_state = detail::kJsonStDone;
    out.max_table_bytes = max_table_bytes;
    out.vocab_size = vocab;
    out.token_to_class.assign(vocab, kInWgpDfaUnmappedClass);

    auto is_stop = [&](int32_t tid) -> bool {
        for (int32_t st : stop_tokens) {
            if (st == tid) return true;
        }
        return false;
    };

    using Sig = std::vector<uint32_t>;
    std::map<Sig, uint16_t> sig_to_class;
    std::vector<Sig> class_sigs;

    for (uint32_t tid = 0u; tid < vocab; ++tid) {
        Sig sig(out.num_states, kInWgpDfaInvalidState);
        bool any_valid = false;
        if (is_stop(static_cast<int32_t>(tid))) {
            sig[detail::kJsonStDone] = detail::kJsonStDone;
            any_valid = true;
        } else {
            if (tid >= token_pieces.size()) continue;
            const std::string_view piece = token_pieces[tid];
            for (uint32_t s = 0u; s < out.num_states; ++s) {
                const uint32_t nxt = detail::step_json_obj_piece(s, piece);
                if (nxt < out.num_states) {
                    sig[s] = nxt;
                    any_valid = true;
                }
            }
        }
        if (!any_valid) continue;
        auto it = sig_to_class.find(sig);
        uint16_t cls = 0u;
        if (it == sig_to_class.end()) {
            if (class_sigs.size() >= static_cast<size_t>(kInWgpDfaUnmappedClass)) {
                return {};
            }
            cls = static_cast<uint16_t>(class_sigs.size());
            sig_to_class.emplace(sig, cls);
            class_sigs.push_back(std::move(sig));
        } else {
            cls = it->second;
        }
        out.token_to_class[tid] = cls;
    }

    out.num_token_classes = static_cast<uint32_t>(class_sigs.size());
    if (out.num_token_classes == 0u) {
        out.num_states = 0u;
        out.actual_table_bytes = 0u;
        out.fits_in_wgp = false;
        return out;
    }

    const uint64_t total_entries =
        static_cast<uint64_t>(out.num_states) * static_cast<uint64_t>(out.num_token_classes);
    out.transitions.assign(static_cast<size_t>(total_entries), kInWgpDfaInvalidState);
    for (uint32_t c = 0u; c < out.num_token_classes; ++c) {
        for (uint32_t s = 0u; s < out.num_states; ++s) {
            out.transitions[static_cast<size_t>(s) * out.num_token_classes + c] = class_sigs[c][s];
        }
    }
    out.actual_table_bytes = static_cast<uint32_t>(total_entries * 4ull);
    out.fits_in_wgp = out.actual_table_bytes <= out.max_table_bytes;

    static_assert(detail::kJsonObjStates <= 64u);
    std::fill_n(out.min_tokens_to_accept, 64u, 255u);
    out.min_tokens_to_accept[out.accept_state] = 0u;
    for (uint32_t pass = 0u; pass < out.num_states; ++pass) {
        bool changed = false;
        for (uint32_t s = 0u; s < out.num_states; ++s) {
            for (uint32_t c = 0u; c < out.num_token_classes; ++c) {
                const uint32_t next = out.transitions[static_cast<size_t>(s) * out.num_token_classes + c];
                if (next < out.num_states &&
                    out.min_tokens_to_accept[next] + 1u < out.min_tokens_to_accept[s]) {
                    out.min_tokens_to_accept[s] = out.min_tokens_to_accept[next] + 1u;
                    changed = true;
                }
            }
        }
        if (!changed) break;
    }
    return out;
}

#endif

}
