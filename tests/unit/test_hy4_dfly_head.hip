#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/models/hy4_flash/kernels/linear.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace shelf::kernel;

bool check_hip(hipError_t err, const char *step) {
    if (err == hipSuccess)
        return true;
    std::fprintf(stderr, "HIP error at %s: %s\n", step, hipGetErrorString(err));
    return false;
}

bool test_hy4_dfly_head_parity(int rows, int vocab, uint32_t hot, uint32_t seed) {
    constexpr int hidden = 3072;
    constexpr int k_tiles = hidden / 16;
    const int n_tiles = vocab / 16;
    const size_t trellis_u16 = size_t(k_tiles) * size_t(n_tiles) * 96u;

    std::mt19937 rng(seed);
    std::vector<uint16_t> kmajor(trellis_u16);
    for (auto &w : kmajor)
        w = static_cast<uint16_t>(rng());
    std::vector<uint16_t> nmajor_cpu(trellis_u16);
    if (!shelf::quantization::exl3::exl3_tiles_to_nmajor(
            kmajor.data(), k_tiles, n_tiles, 6u, nmajor_cpu.data(), 1u)) {
        return false;
    }

    std::vector<uint16_t> suh(hidden), svh(vocab);
    for (auto &v : suh)
        v = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto &v : svh)
        v = (rng() & 1u) ? 0x3c00u : 0xbc00u;

    std::vector<uint16_t> input(size_t(rows) * hidden);
    for (auto &x : input) {
        const float f = static_cast<float>(static_cast<int>(rng() % 401u) - 200) / 100.0f;
        x = shelf::f32_to_bf16_rne(f);
    }

    auto arena_res = shelf::gpu::GpuArena::create(0, 256u * 1024u * 1024u);
    if (!arena_res.ok())
        return false;
    auto arena = arena_res.release();
    auto alloc = [&](size_t bytes) -> void * {
        auto v = arena.allocate_aligned(bytes, 256u);
        return v.ok() ? v.value().data() : nullptr;
    };

    auto *d_kmajor = static_cast<uint32_t *>(alloc(trellis_u16 * sizeof(uint16_t)));
    auto *d_nmajor = static_cast<uint32_t *>(alloc(trellis_u16 * sizeof(uint16_t)));
    auto *d_suh = static_cast<uint16_t *>(alloc(size_t(hidden) * sizeof(uint16_t)));
    auto *d_svh = static_cast<uint16_t *>(alloc(size_t(vocab) * sizeof(uint16_t)));
    auto *d_in = static_cast<uint16_t *>(alloc(input.size() * sizeof(uint16_t)));
    auto *d_codes = static_cast<int8_t *>(alloc(size_t(rows) * hidden));
    auto *d_scales = static_cast<float *>(alloc(size_t(rows) * (hidden / 128) * sizeof(float)));
    auto *d_partial = static_cast<float *>(alloc(size_t(rows) * vocab * sizeof(float)));
    auto *d_ref_logits = static_cast<float *>(alloc(size_t(rows) * vocab * sizeof(float)));
    auto *d_scr_logits = static_cast<float *>(alloc(size_t(rows) * vocab * sizeof(float)));
    auto *d_tile_vals = static_cast<float *>(alloc(size_t(rows) * (vocab / 128) * sizeof(float)));
    auto *d_tile_ids = static_cast<int *>(alloc(size_t(rows) * (vocab / 128) * sizeof(int)));
    auto *d_ref_tokens = static_cast<int *>(alloc(size_t(rows) * sizeof(int)));
    auto *d_scr_tokens = static_cast<int *>(alloc(size_t(rows) * sizeof(int)));
    const size_t scodes_bytes = head_screen_codes_bytes(uint32_t(vocab), uint32_t(hidden), HeadScreenMode::Bit3);
    const size_t sscales_bytes = head_screen_scales_bytes(uint32_t(vocab), uint32_t(hidden));
    const size_t scratch_bytes = head_screen_scratch_bytes(uint32_t(rows), uint32_t(vocab), uint32_t(hidden), hot);
    void *d_scodes = alloc(scodes_bytes);
    auto *d_sscales = static_cast<uint16_t *>(alloc(sscales_bytes));
    void *d_scratch = alloc(scratch_bytes);
    if (!d_kmajor || !d_nmajor || !d_suh || !d_svh || !d_in || !d_codes || !d_scales || !d_partial ||
        !d_ref_logits || !d_scr_logits || !d_tile_vals || !d_tile_ids || !d_ref_tokens || !d_scr_tokens ||
        !d_scodes || !d_sscales || !d_scratch) {
        return false;
    }

    if (!check_hip(hipMemcpy(d_kmajor, kmajor.data(), trellis_u16 * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d k") ||
        !check_hip(hipMemcpy(d_suh, suh.data(), suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d suh") ||
        !check_hip(hipMemcpy(d_svh, svh.data(), svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d svh") ||
        !check_hip(hipMemcpy(d_in, input.data(), input.size() * sizeof(uint16_t), hipMemcpyHostToDevice), "h2d in")) {
        return false;
    }

    if (!check_hip(shelf_hy4_trellis_to_nmajor(d_kmajor, d_nmajor, k_tiles, n_tiles, 48, nullptr), "nmajor"))
        return false;
    std::vector<uint16_t> nmajor_gpu(trellis_u16);
    if (!check_hip(hipMemcpy(nmajor_gpu.data(), d_nmajor, trellis_u16 * sizeof(uint16_t), hipMemcpyDeviceToHost),
                   "d2h nmajor")) {
        return false;
    }
    if (nmajor_gpu != nmajor_cpu) {
        std::fprintf(stderr, "trellis_to_nmajor mismatch\n");
        return false;
    }

    if (!check_hip(build_head_screen_exl3_mul24(reinterpret_cast<const uint16_t *>(d_nmajor), d_svh, d_scodes,
                                                d_sscales, uint32_t(vocab), uint32_t(hidden), HeadScreenMode::Bit3,
                                                nullptr),
                   "build screen")) {
        return false;
    }

    if (!check_hip(shelf_hy4_head(d_in, d_suh, d_svh, d_kmajor, d_codes, d_scales, d_partial, d_ref_logits, rows,
                                  nullptr, vocab),
                   "ref head") ||
        !check_hip(shelf_hy4_head_argmax(d_in, d_suh, d_svh, d_kmajor, d_codes, d_scales, d_partial, d_tile_vals,
                                         d_tile_ids, d_ref_tokens, rows, nullptr, vocab),
                   "ref argmax")) {
        return false;
    }

    if (!check_hip(shelf_hy4_rotate_input(d_in, d_suh, d_codes, d_scales, rows, hidden, nullptr), "rotate"))
        return false;

    HeadScreenArgs args{};
    args.screen_codes = d_scodes;
    args.screen_scales = d_sscales;
    args.trellis = hot > 0u ? reinterpret_cast<const uint16_t *>(d_nmajor) : nullptr;
    args.svh = hot > 0u ? d_svh : nullptr;
    args.activations = d_codes;
    args.act_scales = d_scales;
    args.logits = d_scr_logits;
    args.scratch = d_scratch;
    args.rows = uint32_t(rows);
    args.vocab = uint32_t(vocab);
    args.hidden = uint32_t(hidden);
    args.code_stride = uint32_t(hidden);
    args.scale_stride = uint32_t(hidden / 128);
    args.logits_stride = uint32_t(vocab);
    args.hot = hot;
    args.mode = HeadScreenMode::Bit3;
    if (!check_hip(launch_head_screen_exl3_mul24(args, nullptr), "launch screen"))
        return false;
    if (!check_hip(shelf_hy4_logits_argmax(d_scr_logits, d_tile_vals, d_tile_ids, d_scr_tokens, rows, nullptr, vocab),
                   "logits argmax")) {
        return false;
    }

    std::vector<float> ref_logits(size_t(rows) * vocab), scr_logits(size_t(rows) * vocab);
    std::vector<int> ref_tokens(rows), scr_tokens(rows);
    if (!check_hip(hipMemcpy(ref_logits.data(), d_ref_logits, ref_logits.size() * sizeof(float), hipMemcpyDeviceToHost),
                   "d2h ref_logits") ||
        !check_hip(hipMemcpy(scr_logits.data(), d_scr_logits, scr_logits.size() * sizeof(float), hipMemcpyDeviceToHost),
                   "d2h scr_logits") ||
        !check_hip(hipMemcpy(ref_tokens.data(), d_ref_tokens, ref_tokens.size() * sizeof(int), hipMemcpyDeviceToHost),
                   "d2h ref_tokens") ||
        !check_hip(hipMemcpy(scr_tokens.data(), d_scr_tokens, scr_tokens.size() * sizeof(int), hipMemcpyDeviceToHost),
                   "d2h scr_tokens")) {
        return false;
    }

    for (int r = 0; r < rows; ++r) {
        int cpu_id = -1;
        float cpu_best = -INFINITY;
        for (int c = 0; c < vocab; ++c) {
            const float v = scr_logits[size_t(r) * vocab + c];
            if (v > cpu_best) {
                cpu_best = v;
                cpu_id = c;
            }
        }
        if (scr_tokens[r] != cpu_id) {
            std::fprintf(stderr, "logits_argmax mismatch row=%d got=%d exp=%d\n", r, scr_tokens[r], cpu_id);
            return false;
        }
        if (hot == uint32_t(vocab / 128)) {
            if (scr_tokens[r] != ref_tokens[r]) {
                std::fprintf(stderr, "full-hot argmax mismatch row=%d got=%d exp=%d\n", r, scr_tokens[r],
                             ref_tokens[r]);
                return false;
            }
            for (int c = 0; c < vocab; ++c) {
                const float diff = std::fabs(scr_logits[size_t(r) * vocab + c] - ref_logits[size_t(r) * vocab + c]);
                if (!(diff <= 1e-4f)) {
                    std::fprintf(stderr, "full-hot logit diff row=%d col=%d diff=%g\n", r, c, diff);
                    return false;
                }
            }
        }
    }
    if (shelf_hy4_logits_argmax(d_scr_logits, d_tile_vals, d_tile_ids, d_scr_tokens, rows, nullptr, vocab - 1) !=
            hipErrorInvalidValue ||
        shelf_hy4_logits_argmax(d_scr_logits + 1, d_tile_vals, d_tile_ids, d_scr_tokens, rows, nullptr, vocab) !=
            hipErrorInvalidValue)
        return false;
    args.vocab = vocab - 1;
    if (launch_head_screen_exl3_mul24(args, nullptr) != hipErrorInvalidValue)
        return false;
    std::fill(scr_logits.begin(), scr_logits.end(), -INFINITY);
    scr_logits[0] = NAN;
    scr_logits[1] = scr_logits[vocab - 1] = INFINITY;
    if (!check_hip(hipMemcpy(d_scr_logits, scr_logits.data(), scr_logits.size() * sizeof(float),
                             hipMemcpyHostToDevice), "h2d nonfinite") ||
        !check_hip(shelf_hy4_logits_argmax(d_scr_logits, d_tile_vals, d_tile_ids, d_scr_tokens, rows, nullptr,
                                          vocab, 128), "argmax nonfinite") ||
        !check_hip(hipMemcpy(scr_tokens.data(), d_scr_tokens, rows * sizeof(int), hipMemcpyDeviceToHost),
                   "d2h nonfinite"))
        return false;
    if (scr_tokens.front() != 129 || !std::all_of(scr_tokens.begin() + 1, scr_tokens.end(), [](int id) {
            return id == -1;
        }))
        return false;
    return arena.shutdown().ok();
}

}

int main() {
    if (!test_hy4_dfly_head_parity(1, 4096, 32u, 101u))
        return 1;
    if (!test_hy4_dfly_head_parity(4, 4096, 32u, 202u))
        return 1;
    if (!test_hy4_dfly_head_parity(1, 8192, 0u, 303u))
        return 1;
    if (!test_hy4_dfly_head_parity(8, 8192, 16u, 404u))
        return 1;
    std::printf("test_hy4_dfly_head PASS\n");
    return 0;
}
