#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace shelf::runtime {

template <std::size_t MaxDepth>
struct SpecRoundStats {
    std::uint64_t rounds = 0u;
    std::uint64_t draft_tokens = 0u;
    std::uint64_t accepted_tokens = 0u;
    std::uint64_t emitted_tokens = 0u;
    std::uint64_t early_stopped_rounds = 0u;
    std::array<std::uint64_t, MaxDepth + 1u> dyn_k_histogram = {};
    std::array<std::uint64_t, MaxDepth> pos_drafted = {};
    std::array<std::uint64_t, MaxDepth> pos_accepted = {};

    double avg_accept_len() const noexcept {
        return rounds > 0u
                   ? static_cast<double>(emitted_tokens) / static_cast<double>(rounds)
                   : 0.0;
    }

    double avg_accepted_drafts() const noexcept {
        return rounds > 0u
                   ? static_cast<double>(accepted_tokens) / static_cast<double>(rounds)
                   : 0.0;
    }

    double accept_rate() const noexcept {
        return draft_tokens > 0u
                   ? static_cast<double>(accepted_tokens) / static_cast<double>(draft_tokens)
                   : 0.0;
    }

    double pos_accept_rate(std::uint32_t pos) const noexcept {
        return pos < MaxDepth && pos_drafted[pos] > 0u
                   ? static_cast<double>(pos_accepted[pos]) / static_cast<double>(pos_drafted[pos])
                   : 0.0;
    }

    void record_round(std::uint32_t planned_k,
                      std::uint32_t drafted,
                      std::uint32_t accepted,
                      std::uint32_t emitted,
                      bool early_stopped) noexcept {
        ++rounds;
        draft_tokens += drafted;
        accepted_tokens += accepted;
        emitted_tokens += emitted;
        if (early_stopped) ++early_stopped_rounds;
        const std::uint32_t bucket =
            planned_k <= MaxDepth ? planned_k : static_cast<std::uint32_t>(MaxDepth);
        ++dyn_k_histogram[bucket];
        const std::uint32_t d_lim =
            drafted <= MaxDepth ? drafted : static_cast<std::uint32_t>(MaxDepth);
        const std::uint32_t a_lim = accepted <= d_lim ? accepted : d_lim;
        for (std::uint32_t p = 0u; p < d_lim; ++p) {
            ++pos_drafted[p];
        }
        for (std::uint32_t p = 0u; p < a_lim; ++p) {
            ++pos_accepted[p];
        }
    }

    void reset() noexcept {
        *this = SpecRoundStats{};
    }
};

}
