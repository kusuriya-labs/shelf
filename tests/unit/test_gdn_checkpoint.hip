#include <shelf/runtime/gdn_checkpoint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

bool round_trip(unsigned width, bool reuse_staging) {
    const auto layout = shelf::state::GdnStatePoolLayout::make(2, 7, 3, 2, 3, width);
    auto view = layout.geometry_view();
    view.max_sequences = 2;
    const auto n = view.recurrent_slot_stride;
    const auto conv = view.conv_slot_stride;
    std::vector<float> original(n * 2, -91.0f), actual(n * 2);
    std::vector<uint16_t> history(conv * 2), result(conv * 2);
    for (size_t i = 0; i < history.size(); ++i) history[i] = i * 503;
    const float peaks[]{0, std::numeric_limits<float>::denorm_min(),
                        std::numeric_limits<float>::max(), 3.0f};
    for (size_t i = 0; i < n; ++i) {
        original[n + i] = peaks[(i / width) % 4] *
            (1.0f - 2.0f * static_cast<float>(i % width) / (width - 1));
    }
    original[n + 3 * width] = std::numeric_limits<float>::infinity();
    original[n + 3 * width + 1] = std::numeric_limits<float>::quiet_NaN();
    if (hipMalloc(&view.conv_base, history.size() * 2) != hipSuccess ||
        hipMalloc(&view.recurrent_base, original.size() * 4) != hipSuccess) return false;
    const auto packed_bytes = shelf::runtime::gdn_checkpoint_packed_bytes(view);
    void* staging = nullptr;
    if (reuse_staging && hipMalloc(&staging, packed_bytes) != hipSuccess) {
        (void)hipFree(view.conv_base);
        (void)hipFree(view.recurrent_base);
        return false;
    }
    const size_t offset = (conv * 2 + 255) & ~size_t(255);
    std::vector<std::byte> checkpoint(offset + packed_bytes);
    bool ok = hipMemcpy(view.conv_base, history.data(), history.size() * 2,
                        hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(view.recurrent_base, original.data(), original.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess;
    std::vector<std::byte> first;
    for (unsigned cycle = 0; ok && cycle < 4; ++cycle) {
        ok = shelf::runtime::transfer_gdn_checkpoint(view, 1, checkpoint.data(),
                    hipMemcpyDeviceToHost, nullptr, staging).ok() && hipDeviceSynchronize() == hipSuccess;
        if (cycle == 0) {
            first = checkpoint;
            ok = ok && hipMemcpy(actual.data(), view.recurrent_base, actual.size() * 4,
                                 hipMemcpyDeviceToHost) == hipSuccess &&
                 std::memcmp(actual.data(), original.data(), actual.size() * 4) == 0;
        }
        ok = ok && first == checkpoint &&
             hipMemset(view.conv_base + conv, 0, conv * 2) == hipSuccess &&
             hipMemset(view.recurrent_base + n, 0, n * 4) == hipSuccess &&
             shelf::runtime::transfer_gdn_checkpoint(view, 1, checkpoint.data(),
                    hipMemcpyHostToDevice, nullptr, staging).ok() && hipDeviceSynchronize() == hipSuccess;
    }
    ok = ok && hipMemcpy(actual.data(), view.recurrent_base, actual.size() * 4,
                         hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(result.data(), view.conv_base, result.size() * 2, hipMemcpyDeviceToHost) == hipSuccess &&
         result == history && std::equal(actual.begin(), actual.begin() + n, original.begin());
    for (size_t i = 0; ok && i < n; ++i) {
        const float x = original[n + i], y = actual[n + i];
        const double tolerance = peaks[(i / width) % 4] / 253.9;
        ok = std::isfinite(y) && (std::isfinite(x) ? std::abs(double(x) - y) <= tolerance : y == 0);
        if (!ok) std::fprintf(stderr, "width=%u index=%zu input=%g output=%g\n", width, i, x, y);
    }
    const auto free_staging = staging ? hipFree(staging) : hipSuccess;
    const auto free_conv = hipFree(view.conv_base);
    const auto free_rec = hipFree(view.recurrent_base);
    return ok && free_staging == hipSuccess && free_conv == hipSuccess && free_rec == hipSuccess;
}

bool validation_edges() {
    std::byte dummy{};
    shelf::state::GdnStatePoolDeviceView empty{};
    empty.max_sequences = 1;
    if (shelf::runtime::gdn_checkpoint_packed_bytes(empty) != 0) return false;
    if (!shelf::runtime::transfer_gdn_checkpoint(empty, 0, &dummy, hipMemcpyDeviceToHost, nullptr).ok()) return false;
    if (shelf::runtime::transfer_gdn_checkpoint(empty, 1, &dummy, hipMemcpyDeviceToHost, nullptr).ok()) return false;
    if (shelf::runtime::transfer_gdn_checkpoint(empty, 0, nullptr, hipMemcpyDeviceToHost, nullptr).ok()) return false;
    if (shelf::runtime::transfer_gdn_checkpoint(empty, 0, &dummy, hipMemcpyDeviceToDevice, nullptr).ok()) return false;
    shelf::state::GdnStatePoolDeviceView bad{};
    bad.num_gdn_states = 1;
    bad.max_sequences = 1;
    bad.head_v = 4;
    bad.recurrent_slot_stride = 6;
    if (shelf::runtime::transfer_gdn_checkpoint(bad, 0, &dummy, hipMemcpyDeviceToHost, nullptr).ok()) return false;
    bad.recurrent_slot_stride = 4;
    if (shelf::runtime::transfer_gdn_checkpoint(bad, 0, &dummy, hipMemcpyDeviceToHost, nullptr).ok()) return false;
    return true;
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    return validation_edges() && round_trip(128, false) && round_trip(128, true) &&
           round_trip(37, false) && round_trip(37, true) ? 0 : 1;
}
