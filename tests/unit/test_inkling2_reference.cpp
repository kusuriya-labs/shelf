#include <shelf/models/inkling2/reference.h>

#include <cmath>
#include <cstdio>

using namespace shelf::inkling2::reference;

int main() {
    Row query{1, 0};
    Stack sources{{2, 0}, {0, 4}, {0, 0}};
    for (bool normalize : {false, true}) {
        auto out = attn_res(sources, query, normalize);
        if (!out.ok()) return 1;
        double r = 1 / std::sqrt(2.0 + 1e-6);
        double w = std::exp(std::sqrt(2.0) * r);
        double x = 2 * w / (2 + w), y = 4 / (2 + w);
        if (normalize) {
            x *= r;
            y /= std::sqrt(8.0 + 1e-6);
        }
        if (std::abs(out.value()[0] - x) > 1e-6 || std::abs(out.value()[1] - y) > 1e-6)
            return 1;
    }
    query[0] = 1e5f;
    auto sharp = attn_res(sources, query, false);
    if (!sharp.ok() || sharp.value() != Row{2, 0} || attn_res(Stack{{1}}, query, true).ok())
        return 1;
    auto messages = cross_pass_messages({{1}, {-1}}, {Row{0}, Row{-100}}, {Row{1}, Row{100}});
    if (!messages.ok()) return 1;
    const float inv = 1 / std::sqrt(1.0f + 1e-6f);
    const std::array<float, 4> readout{0, inv * std::tanh(inv), inv, -inv};
    for (std::size_t i = 0; i < 4; ++i)
        if (std::abs(messages.value()[i][0] - readout[i]) > 1e-6f) return 1;
    Streams dest, msg;
    std::array<Controller, 4> weights;
    std::array<Row, 4> gain, forget;
    Row down(64 * 4), norm{1, 2};
    down[63 * 4] = 1;
    down[63 * 4 + 3] = .5;
    const std::array<float, 4> g{0, .5f, 64, -64}, f{0, -.25f, 64, -64};
    for (std::size_t i = 0; i < 4; ++i) {
        dest[i] = {2, 0};
        msg[i] = {0, 8};
        gain[i].resize(128);
        forget[i].resize(128);
        gain[i][127] = g[i];
        forget[i][63] = f[i];
        weights[i] = {down, gain[i], forget[i], norm};
    }
    auto output = blend(dest, msg, weights, 1e-6f);
    const Streams expected{Row{1.4140625f, 0}, Row{.60546875f, 2.5625f}, Row{0, 2.828125f},
                           Row{.6328125f, -2.53125f}};
    if (!output.ok() || output.value() != expected) {
        std::fprintf(stderr, "four-stream controller mismatch\n");
        return 1;
    }
    const Stack prelude{{1}, {2}};
    Stack stack = prelude;
    for (int pass = 1; pass < 3; ++pass) {
        stack.back() = {90};
        Stack core{{float(3 * pass)}, {float(4 * pass)}};
        stack.insert(stack.end(), core.begin(), core.end());
        auto bank = restart_core(stack, prelude);
        if (!bank.ok() || bank.value() != core || stack != prelude) return 1;
    }
    return 0;
}
