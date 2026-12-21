#pragma once

#include "support/test_harness.h"

#include <shelf/components/spec/spec_sampling_coupling.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace shelf_test {

struct Mistral5GatherFixture {
    static constexpr unsigned valid_rows = 65;
    static constexpr unsigned source_rows = valid_rows + 3;
    static constexpr std::array<unsigned, 2> widths{514, 262144};
    static constexpr std::array<unsigned, 6> batches{1, 17, 31, 32, 63, 64};

    unsigned vocab;
    std::vector<float> logits;
    std::array<shelf::scheduling::SamplingConfig, valid_rows> configs{};
    std::array<std::int32_t, valid_rows> tokens{};
    std::array<std::int32_t, valid_rows> first{};

    explicit Mistral5GatherFixture(unsigned width)
        : vocab(width), logits(source_rows * width, -std::numeric_limits<float>::infinity()) {
        const unsigned half = vocab / 2;
        for (unsigned r = 0; r < valid_rows; ++r) {
            float* row = logits.data() + r * vocab;
            const unsigned stride = r == 0 || vocab == 514 ? 1 : 257;
            for (unsigned v = r % stride; v < vocab; v += stride) {
                row[v] = -10.0f - static_cast<float>((v * 13 + r * 31) % 1024) / 256.0f;
            }
            row[half - 1] = -0.0f;
            row[half] = 0.0f;
            row[0] = -0.5f;
            row[vocab - 1] = -1.5f;
            if (r % 5 == 1) {
                std::fill_n(row, half, -std::numeric_limits<float>::infinity());
                row[vocab - 1] = 3.0f;
            } else if (r % 5 == 2) {
                std::fill_n(row + half, half, -std::numeric_limits<float>::infinity());
                row[0] = 3.0f;
            } else if (r % 5 == 3) {
                std::fill_n(row, vocab, 0.0f);
                row[half - 1] = -0.0f;
            }
            first[r] = static_cast<std::int32_t>(std::max_element(row, row + vocab) - row);
            auto& cfg = configs[r];
            cfg.temperature = r % 2 ? 0.75f : 1.0f;
            cfg.top_p = r % 5 == 3 ? 0.5f : (r % 4 == 1 ? 0.01f : 0.95f);
            cfg.min_p = r % 3 == 0 ? 0.0f : (r % 3 == 1 ? 1.0f : 0.05f);
            cfg.seed = 0x100000000ull + r;
        }
        logits[(valid_rows + 1) * vocab] = 1.0f;
        logits[(valid_rows + 1) * vocab + half] = std::numeric_limits<float>::quiet_NaN();
        logits[(valid_rows + 2) * vocab] = 1.0f;
        logits[source_rows * vocab - 1] = std::numeric_limits<float>::infinity();
    }

    bool reference(TestContext& ctx) {
        bool left = false, right = false;
        for (unsigned r = 0; r < source_rows; ++r) {
            const float* row = logits.data() + r * vocab;
            std::int32_t id = -1;
            const auto st = shelf::runtime::sample_gumbel_coupled_host(
                row, vocab, configs[r % valid_rows], r, id);
            if (r >= valid_rows) {
                if (!ctx.check(!st.ok(), "非有限値を含む不正な集約行を拒否する")) return false;
                continue;
            }
            if (!ctx.check(st.ok() && id >= 0 && static_cast<unsigned>(id) < vocab &&
                           std::isfinite(row[id]), "CPU 参照で有限な語彙を選ぶ")) return false;
            if (r % 5 == 3 && !ctx.check(static_cast<unsigned>(id) < vocab / 2,
                                        "同点で Top-P がちょうど左半分を残す")) return false;
            tokens[r] = id;
            left |= static_cast<unsigned>(id) < vocab / 2;
            right |= static_cast<unsigned>(id) >= vocab / 2;
        }
        return ctx.check(left && right, "両方の語彙範囲から選択する");
    }
};

}
