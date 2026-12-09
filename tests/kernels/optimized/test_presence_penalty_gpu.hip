#include <shelf/kernels/optimized/sampling.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <limits>
#include <set>

namespace {

constexpr unsigned rows = 8;
constexpr unsigned vocab = 70;
constexpr unsigned stride = 74;

struct Fixture {
    uint32_t bitsets[2 * shelf::runtime::presence_bitset_words(vocab)]{};
    shelf::runtime::PresenceTokenUpdate updates[6]{{0, 33}, {0, 33}, {0, 67}, {1, 12}, {1, 15}, {0, 9}};
    int32_t tokens[rows]{4, 33, 6, 6, 8, 12, 15, 12};
    uint32_t output_rows[rows]{0, 1, 2, 3, 4, 5, 6, 7};
    int32_t parents[rows]{-1, 0, 0, 2, -1, 4, 4, 5};
    shelf::runtime::PresenceRow sampling[rows]{};
    float logits[rows][stride]{};
};

bool run(Fixture* device, bool tree) {
    Fixture host;
    constexpr unsigned words = shelf::runtime::presence_bitset_words(vocab);
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned slot = r / 4;
        host.sampling[r] = {device->bitsets + slot * words, slot ? -2.f : 1.5f, 4 * slot, r % 4};
        host.logits[r][33] = -std::numeric_limits<float>::infinity();
        host.logits[r][12] = -std::numeric_limits<float>::infinity();
        host.logits[r][67] = std::numeric_limits<float>::quiet_NaN();
    }
    host.sampling[6].presence_penalty = 0;
    shelf::kernel::PresencePenaltyKernelArgs args{
        &device->logits[0][0], device->sampling, device->tokens, device->output_rows,
        tree ? device->parents : nullptr, rows, vocab, stride};
    Fixture result;
    if (hipMemcpy(device, &host, sizeof(host), hipMemcpyHostToDevice) != hipSuccess ||
        shelf::kernel::launch_mark_presence_tokens(device->bitsets, device->updates, 6,
            words, vocab, nullptr) != hipSuccess ||
        shelf::kernel::launch_apply_presence_penalty_f32(args, nullptr) != hipSuccess ||
        hipMemcpy(&result, device, sizeof(result), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned root = r / 4 * 4;
        std::set<int> seen = root ? std::set<int>{12, 15} : std::set<int>{9, 33, 67};
        for (int node = static_cast<int>(r); node > static_cast<int>(root);
             node = tree ? host.parents[node] : node - 1)
            seen.insert(host.tokens[node]);
        for (unsigned token = 0; token < stride; ++token) {
            const float expected = host.logits[r][token] -
                (seen.contains(token) ? host.sampling[r].presence_penalty : 0.f);
            const float value = result.logits[r][token];
            if (!(expected == value || (std::isnan(expected) && std::isnan(value)))) {
                std::fprintf(stderr, "tree=%d row=%u token=%u expected=%f actual=%f\n",
                             tree, r, token, expected, value);
                return false;
            }
        }
    }
    return result.bitsets[0] == (1u << 9) && result.bitsets[1] == 2 && result.bitsets[2] == 8 &&
           result.bitsets[3] == ((1u << 12) | (1u << 15)) && result.bitsets[4] == 0 && result.bitsets[5] == 0;
}

}

int main() {
    Fixture* device = nullptr;
    if (hipMalloc(&device, sizeof(Fixture)) != hipSuccess) return 1;
    const bool ok = run(device, false) && run(device, true);
    return hipFree(device) == hipSuccess && ok ? 0 : 1;
}
