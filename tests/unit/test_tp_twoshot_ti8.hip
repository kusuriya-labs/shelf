#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/tp_combine.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

shelf::bf16_t to_bf16(float value) {
    return shelf::bf16_t{
        static_cast<std::uint16_t>(__bfloat16_as_ushort(__float2bfloat16(value)))};
}

float from_bf16(shelf::bf16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value.data) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

template <typename T>
T* alloc_dev(std::size_t count) {
    T* p = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)) != hipSuccess) {
        std::printf("FAIL hipMalloc %zu\n", count * sizeof(T));
        std::exit(1);
    }
    return p;
}

template <typename T>
T* alloc_fg(std::size_t count) {
    void* p = nullptr;
    if (hipExtMallocWithFlags(&p, count * sizeof(T), hipDeviceMallocFinegrained) != hipSuccess) {
        std::printf("FAIL hipExtMallocWithFlags %zu\n", count * sizeof(T));
        std::exit(1);
    }
    if (hipMemset(p, 0, count * sizeof(T)) != hipSuccess) {
        std::printf("FAIL hipMemset %zu\n", count * sizeof(T));
        std::exit(1);
    }
    return static_cast<T*>(p);
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) {
        std::printf("FAIL upload %zu\n", src.size());
        std::exit(1);
    }
}

template <typename T>
void download(std::vector<T>& dst, const T* src) {
    if (hipMemcpy(dst.data(), src, dst.size() * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("FAIL download %zu\n", dst.size());
        std::exit(1);
    }
}

float pseudo_rand(std::uint32_t seed) {
    seed ^= seed << 13u;
    seed ^= seed >> 17u;
    seed ^= seed << 5u;
    return (static_cast<float>(seed & 0xFFFFu) / 32768.0f) - 1.0f;
}

void test_ti8_roundtrip_tiers_and_edges() {
    constexpr std::uint64_t kGroups = 8u + 80u * 64u;
    constexpr std::uint64_t kElems = kGroups * shelf::kernel::kTpTi8GroupElems;
    std::vector<shelf::bf16_t> src(kElems, to_bf16(0.0f));

    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[0u * 32u + i] = to_bf16(0.5f * pseudo_rand(100u + i));
    }
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[1u * 32u + i] = to_bf16(0.01f * pseudo_rand(200u + i));
    }
    src[1u * 32u + 13u] = to_bf16(512.0f);
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[2u * 32u + i] = to_bf16(0.005f * pseudo_rand(300u + i));
    }
    src[2u * 32u + 3u] = to_bf16(80.0f);
    src[2u * 32u + 19u] = to_bf16(-64.0f);
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[3u * 32u + i] = to_bf16(1.0e-7f * pseudo_rand(400u + i));
    }
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[4u * 32u + i] = to_bf16(1.0e7f * pseudo_rand(500u + i));
    }
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[5u * 32u + i] = to_bf16(0.0f);
    }
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[6u * 32u + i] = to_bf16(0.25f * pseudo_rand(600u + i));
    }
    src[6u * 32u + 7u] = shelf::bf16_t{0x7FC0u};
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        src[7u * 32u + i] = to_bf16(0.5f * pseudo_rand(700u + i));
    }
    src[7u * 32u + 2u] = shelf::bf16_t{0x7FC0u};
    src[7u * 32u + 11u] = shelf::bf16_t{0x7F80u};
    src[7u * 32u + 25u] = shelf::bf16_t{0xFF80u};

    for (std::uint64_t g = 8u; g < kGroups; ++g) {
        const float amp = (g % 11u == 0u) ? 4.0f : 0.75f;
        for (std::uint32_t i = 0u; i < 32u; ++i) {
            float v = amp * pseudo_rand(static_cast<std::uint32_t>(g * 37u + i + 1u));
            if (g % 7u == 0u && i == (g % 32u)) v *= 40.0f;
            src[g * 32u + i] = to_bf16(v);
        }
    }

    for (std::uint32_t i = 0u; i < 8u; ++i) {
        src[6u * 32u + 8u + i].data = static_cast<uint16_t>(i + 1);
        src[6u * 32u + 16u + i].data = static_cast<uint16_t>(0x8100u + i);
    }
    src[7u * 32u + 3u].data = 0x7F80u;
    src[7u * 32u + 4u].data = 0xFF80u;
    const std::uint64_t wire_bytes = shelf::kernel::tp_ti8_buffer_bytes(kGroups);
    const double ratio = static_cast<double>(wire_bytes) / static_cast<double>(kElems * 2u);
    check(ratio <= 0.76, "ti8 wire size at most 76% of bf16");

    shelf::bf16_t* d_src = alloc_dev<shelf::bf16_t>(kElems);
    std::uint8_t* d_wire = alloc_dev<std::uint8_t>(wire_bytes);
    shelf::bf16_t* d_dst = alloc_dev<shelf::bf16_t>(kElems);
    upload(d_src, src);

    check(shelf::kernel::launch_tp_ti8_roundtrip_bf16(d_src, d_wire, d_dst, kElems, nullptr) ==
              hipSuccess,
          "ti8 roundtrip launch");
    check(hipDeviceSynchronize() == hipSuccess, "ti8 roundtrip sync");

    std::vector<shelf::bf16_t> dst(kElems);
    download(dst, d_dst);

    check(dst[1u * 32u + 13u].data == src[1u * 32u + 13u].data, "ti8 tier1 exact outlier");
    bool zero_ok = true;
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        if (from_bf16(dst[5u * 32u + i]) != 0.0f) zero_ok = false;
    }
    check(zero_ok, "ti8 all-zero group exact");
    check(std::isnan(from_bf16(dst[6u * 32u + 7u])), "ti8 single nan preserved");
    bool g6_fin = true;
    for (std::uint32_t i = 0u; i < 32u; ++i) {
        if (i != 7u && !std::isfinite(from_bf16(dst[6u * 32u + i]))) g6_fin = false;
    }
    check(g6_fin, "ti8 single nan leaves other elements finite");
    for (unsigned i = 8; i < 24; ++i)
        check(dst[6u * 32u + i].data == src[6u * 32u + i].data, "tiny scale and subnormal");
    check(dst[7u * 32u + 3u].data == 0x7F80u && dst[7u * 32u + 4u].data == 0xFF80u,
          "both infinities share a group with NaN");
    check(std::isnan(from_bf16(dst[7u * 32u + 2u])), "ti8 multi nonfin nan preserved");
    check(std::isinf(from_bf16(dst[7u * 32u + 11u])) && from_bf16(dst[7u * 32u + 11u]) > 0.0f,
          "ti8 multi nonfin +inf preserved");
    check(std::isinf(from_bf16(dst[7u * 32u + 25u])) && from_bf16(dst[7u * 32u + 25u]) < 0.0f,
          "ti8 multi nonfin -inf preserved");

    auto group_cos = [&](std::uint64_t g0, std::uint64_t g1) {
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (std::uint64_t i = g0 * 32u; i < g1 * 32u; ++i) {
            const double a = from_bf16(src[i]);
            const double b = from_bf16(dst[i]);
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        return dot / std::sqrt(na * nb);
    };
    const double cos_tiny = group_cos(3u, 4u);
    const double cos_huge = group_cos(4u, 5u);
    const double cos_bulk = group_cos(8u, kGroups);
    check(cos_tiny > 0.999, "ti8 tiny bf16 scale accuracy");
    check(cos_huge > 0.999, "ti8 huge bf16 scale accuracy");
    check(cos_bulk > 0.9999, "ti8 bulk roundtrip cosine > 0.9999");
    std::printf("ti8 roundtrip ratio=%.4f cos_tiny=%.6f cos_huge=%.6f cos_bulk=%.6f\n",
                ratio, cos_tiny, cos_huge, cos_bulk);

    (void)hipFree(d_src);
    (void)hipFree(d_wire);
    (void)hipFree(d_dst);
}

void run_simulated_4rank(std::uint32_t rows, std::uint32_t hidden,
                         shelf::kernel::Tp4OneShotMode mode, std::uint32_t seq_start,
                         std::uint32_t rounds, bool fp32 = false) {
    constexpr std::uint32_t kHc = 4u;
    const std::uint32_t stride = hidden;
    const std::uint32_t width = hidden * kHc;
    const std::uint32_t intra[4] = {1u, 0u, 3u, 2u};
    const std::uint32_t cross[4] = {2u, 3u, 0u, 1u};
    const std::uint32_t half_owner[4] = {0u, 1u, 0u, 1u};

    const std::uint64_t max_half_rows = (rows + 1u) >> 1u;
    const std::uint64_t s13_bytes = max_half_rows * hidden * sizeof(float);
    const std::uint64_t s2_groups = max_half_rows * (hidden >> 5u);
    const std::uint64_t s2_bytes = shelf::kernel::tp_ti8_buffer_bytes(s2_groups);
    const std::uint64_t s2_stride = (s2_bytes + 255ull) & ~std::uint64_t{255ull};

    hipStream_t streams[4]{};
    std::uint8_t* s1_buf[4][2]{};
    std::uint8_t* s2_buf[4][2]{};
    std::uint8_t* s3_buf[4][2]{};
    std::uint32_t* flags[4]{};
    std::uint32_t* counters[4]{};
    std::uint32_t* done_slot = alloc_fg<std::uint32_t>(4u);
    std::uint32_t* aborted = alloc_fg<std::uint32_t>(4u);

    shelf::bf16_t* d_own[4]{};
    shelf::bf16_t* d_raw[4]{};
    shelf::bf16_t* d_inj[4]{};
    shelf::bf16_t* d_out[4]{};
    shelf::bf16_t* d_norm_w[4]{};
    shelf::bf16_t* d_norm_out[4]{};

    std::vector<shelf::bf16_t> h_own[4];
    std::vector<shelf::bf16_t> h_raw(static_cast<std::size_t>(rows) * width);
    std::vector<shelf::bf16_t> h_inj(static_cast<std::size_t>(rows) * kHc);
    std::vector<shelf::bf16_t> h_nw(width);
    for (std::size_t i = 0u; i < h_raw.size(); ++i) {
        h_raw[i] = to_bf16(0.3f * pseudo_rand(static_cast<std::uint32_t>(900u + i)));
    }
    for (std::size_t i = 0u; i < h_inj.size(); ++i) {
        h_inj[i] = to_bf16(0.5f + 0.1f * static_cast<float>(i % 5u));
    }
    for (std::size_t i = 0u; i < h_nw.size(); ++i) {
        h_nw[i] = to_bf16(0.1f * pseudo_rand(static_cast<std::uint32_t>(1500u + i)));
    }

    constexpr std::size_t kFlagWords =
        2ull * 3ull * shelf::kernel::kTp4TwoShotMaxTiles * shelf::kernel::kTp4TwoShotFlagStride;
    for (std::uint32_t r = 0u; r < 4u; ++r) {
        check(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking) == hipSuccess,
              "create nonblocking stream");
        for (std::uint32_t p = 0u; p < 2u; ++p) {
            s1_buf[r][p] = alloc_dev<std::uint8_t>(std::max<std::size_t>(s13_bytes, 256u));
            s2_buf[r][p] = alloc_dev<std::uint8_t>(std::max<std::size_t>(s2_stride + s2_bytes, s13_bytes));
            s3_buf[r][p] = alloc_dev<std::uint8_t>(std::max<std::size_t>(s13_bytes, 256u));
        }
        flags[r] = alloc_fg<std::uint32_t>(kFlagWords);
        counters[r] = alloc_fg<std::uint32_t>(32u);
        h_own[r].resize(static_cast<std::size_t>(rows) * stride);
        d_own[r] = alloc_dev<shelf::bf16_t>(h_own[r].size());
        d_raw[r] = alloc_dev<shelf::bf16_t>(h_raw.size());
        d_inj[r] = alloc_dev<shelf::bf16_t>(h_inj.size());
        d_out[r] = alloc_dev<shelf::bf16_t>(h_raw.size());
        d_norm_w[r] = alloc_dev<shelf::bf16_t>(h_nw.size());
        d_norm_out[r] = alloc_dev<shelf::bf16_t>(h_raw.size());
        upload(d_raw[r], h_raw);
        upload(d_inj[r], h_inj);
        upload(d_norm_w[r], h_nw);
    }

    std::uint32_t seq = seq_start;
    for (std::uint32_t rd = 0u; rd < rounds; ++rd) {
        const std::uint32_t parity = rd & 1u;
        ++seq;
        if (seq == 0u) seq = 1u;
        for (std::uint32_t r = 0u; r < 4u; ++r) {
            for (std::size_t i = 0u; i < h_own[r].size(); ++i) {
                float v = 0.25f * pseudo_rand(static_cast<std::uint32_t>(
                    (rd + 1u) * 100003u + r * 4099u + i * 17u + 1u));
                if (i % 128u == 7u && r == 0u) v *= 16.0f;
                h_own[r][i] = to_bf16(v);
            }
            upload(d_own[r], h_own[r]);
        }
        check(hipDeviceSynchronize() == hipSuccess, "twoshot pre-round sync");

        for (std::uint32_t r = 0u; r < 4u; ++r) {
            shelf::kernel::Tp4TwoShotTi8Args args{};
            args.self_rank = r;
            args.intra_rank = intra[r];
            args.cross_rank = cross[r];
            args.half_owner = half_owner[r];
            args.is_sw0 = r < cross[r] ? 1u : 0u;
            args.mode = mode;
            args.rows = rows;
            args.hidden = hidden;
            args.hc = kHc;
            args.own_stride = stride;
            args.raw_stride = (mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) ? hidden : width;
            args.injection_stride = kHc;
            args.output_stride = (mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) ? hidden : width;
            args.norm_output_stride = width;
            args.seq = seq;
            args.fp32_exchange = fp32;
            args.parity = parity;
            args.done_epoch = rd + 1u;
            args.eps = 1e-6f;
            args.my_s1_recv = s1_buf[r][parity];
            args.intra_s1_recv = s1_buf[intra[r]][parity];
            args.my_s2_recv = s2_buf[r][parity];
            args.cross_s2_recv = s2_buf[cross[r]][parity];
            args.my_s2_self = s2_buf[r][parity] + s2_stride;
            args.my_s3_recv = s3_buf[r][parity];
            args.intra_s3_recv = s3_buf[intra[r]][parity];
            args.my_flags = flags[r];
            args.intra_flags = flags[intra[r]];
            args.cross_flags = flags[cross[r]];
            args.my_done_counter = counters[r];
            args.done_slot = done_slot;
            args.aborted = aborted;
            args.own = d_own[r];
            args.plain_out = d_own[r];
            args.raw = d_raw[r];
            args.injection = d_inj[r];
            args.out = d_out[r];
            args.norm_weight = d_norm_w[r];
            args.norm_out = d_norm_out[r];
            check(shelf::kernel::launch_tp4_twoshot_ti8_ar_bf16(args, streams[r]) == hipSuccess,
                  "twoshot launch");
        }
        for (std::uint32_t r = 0u; r < 4u; ++r) {
            check(hipStreamSynchronize(streams[r]) == hipSuccess, "twoshot stream sync");
        }

        const std::size_t out_elems =
            (mode == shelf::kernel::Tp4OneShotMode::Plain ||
             mode == shelf::kernel::Tp4OneShotMode::ResidualAdd)
                ? static_cast<std::size_t>(rows) * hidden
                : static_cast<std::size_t>(rows) * width;
        std::vector<shelf::bf16_t> got[4];
        std::vector<shelf::bf16_t> got_norm[4];
        for (std::uint32_t r = 0u; r < 4u; ++r) {
            got[r].resize(out_elems);
            download(got[r], mode == shelf::kernel::Tp4OneShotMode::Plain ? d_own[r] : d_out[r]);
            if (mode == shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm) {
                got_norm[r].resize(out_elems);
                download(got_norm[r], d_norm_out[r]);
            }
        }

        bool ranks_bit_exact = true;
        for (std::uint32_t r = 1u; r < 4u; ++r) {
            for (std::size_t i = 0u; i < out_elems; ++i) {
                if (got[r][i].data != got[0][i].data) {
                    ranks_bit_exact = false;
                    break;
                }
                if (mode == shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm &&
                    got_norm[r][i].data != got_norm[0][i].data) {
                    ranks_bit_exact = false;
                    break;
                }
            }
        }
        check(ranks_bit_exact, "twoshot all 4 ranks bit-identical");
        std::vector<std::uint32_t> host_flags(kFlagWords);
        std::vector<std::uint32_t> host_done(4);
        download(host_done, done_slot);
        for (unsigned r = 0; r < 4; ++r) {
            download(host_flags, flags[r]);
            check(std::all_of(host_flags.begin(), host_flags.end(), [](auto x) { return x == 0u; }),
                  "all flags consumed before generation reuse");
            check(host_done[r] == rd + 1u, "every rank published completion");
        }

        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        if (mode == shelf::kernel::Tp4OneShotMode::Plain ||
            mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) {
            for (std::size_t i = 0u; i < out_elems; ++i) {
                float ref = from_bf16(h_own[0][i]) + from_bf16(h_own[1][i]) +
                            from_bf16(h_own[2][i]) + from_bf16(h_own[3][i]);
                if (mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) {
                    ref += from_bf16(h_raw[i]);
                }
                if (fp32) {
                    float pair = (from_bf16(h_own[0][i]) + from_bf16(h_own[1][i])) +
                                 (from_bf16(h_own[2][i]) + from_bf16(h_own[3][i]));
                    if (mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) pair += from_bf16(h_raw[i]);
                    check(to_bf16(pair).data == got[0][i].data, "fp32 paired reduction before rounding");
                }
                const double a = ref;
                const double b = from_bf16(got[0][i]);
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
        } else {
            for (std::uint32_t row = 0u; row < rows; ++row) {
                for (std::uint32_t h = 0u; h < kHc; ++h) {
                    const float inj = from_bf16(h_inj[static_cast<std::size_t>(row) * kHc + h]);
                    double sq = 0.0;
                    std::vector<float> applied(hidden);
                    for (std::uint32_t c = 0u; c < hidden; ++c) {
                        const std::size_t oi = static_cast<std::size_t>(row) * stride + c;
                        const float sum = from_bf16(h_own[0][oi]) + from_bf16(h_own[1][oi]) +
                                          from_bf16(h_own[2][oi]) + from_bf16(h_own[3][oi]);
                        const std::size_t wi =
                            static_cast<std::size_t>(row) * width + static_cast<std::size_t>(h) * hidden + c;
                        const float ap = from_bf16(to_bf16(from_bf16(h_raw[wi]) + inj * sum));
                        applied[c] = ap;
                        sq += static_cast<double>(ap) * static_cast<double>(ap);
                        if (mode == shelf::kernel::Tp4OneShotMode::HyperApply) {
                            const double b = from_bf16(got[0][wi]);
                            dot += ap * b;
                            na += ap * ap;
                            nb += b * b;
                        }
                    }
                    if (mode == shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm) {
                        const float inv = 1.0f / std::sqrt(static_cast<float>(sq / hidden) + 1e-6f);
                        for (std::uint32_t c = 0u; c < hidden; ++c) {
                            const std::size_t wi =
                                static_cast<std::size_t>(row) * width +
                                static_cast<std::size_t>(h) * hidden + c;
                            const float w = from_bf16(h_nw[static_cast<std::size_t>(h) * hidden + c]);
                            const double ref = (applied[c] * inv) * (1.0f + w);
                            const double b = from_bf16(got_norm[0][wi]);
                            dot += ref * b;
                            na += ref * ref;
                            nb += b * b;
                        }
                    }
                }
            }
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        check(cos_sim > 0.9998, "twoshot cosine similarity > 0.9998");
    }

    std::vector<std::uint32_t> done_host(4u, 0u);
    download(done_host, done_slot);
    for (std::uint32_t r = 0u; r < 4u; ++r) {
        check(done_host[r] == rounds, "twoshot done_slot epoch updated");
    }

    for (std::uint32_t r = 0u; r < 4u; ++r) {
        (void)hipStreamDestroy(streams[r]);
        for (std::uint32_t p = 0u; p < 2u; ++p) {
            (void)hipFree(s1_buf[r][p]);
            (void)hipFree(s2_buf[r][p]);
            (void)hipFree(s3_buf[r][p]);
        }
        (void)hipFree(flags[r]);
        (void)hipFree(counters[r]);
        (void)hipFree(d_own[r]);
        (void)hipFree(d_raw[r]);
        (void)hipFree(d_inj[r]);
        (void)hipFree(d_out[r]);
        (void)hipFree(d_norm_w[r]);
        (void)hipFree(d_norm_out[r]);
    }
    (void)hipFree(done_slot);
    (void)hipFree(aborted);
}

void test_abort_exits_cleanly() {
    constexpr std::uint32_t kRows = 4u;
    constexpr std::uint32_t kHidden = 256u;
    const std::uint64_t s13_bytes = 2u * kHidden * sizeof(float);
    const std::uint64_t s2_bytes = shelf::kernel::tp_ti8_buffer_bytes(2u * (kHidden >> 5u));
    const std::uint64_t s2_stride = (s2_bytes + 255ull) & ~std::uint64_t{255ull};
    constexpr std::size_t kFlagWords =
        2ull * 3ull * shelf::kernel::kTp4TwoShotMaxTiles * shelf::kernel::kTp4TwoShotFlagStride;

    std::uint8_t* s1 = alloc_dev<std::uint8_t>(s13_bytes);
    std::uint8_t* s2 = alloc_dev<std::uint8_t>(s2_stride + s2_bytes);
    std::uint8_t* s3 = alloc_dev<std::uint8_t>(s13_bytes);
    std::uint32_t* f0 = alloc_fg<std::uint32_t>(kFlagWords);
    std::uint32_t* f1 = alloc_fg<std::uint32_t>(kFlagWords);
    std::uint32_t* cnt = alloc_fg<std::uint32_t>(32u);
    std::uint32_t* done_slot = alloc_fg<std::uint32_t>(4u);
    std::uint32_t* aborted = alloc_fg<std::uint32_t>(4u);
    shelf::bf16_t* own = alloc_dev<shelf::bf16_t>(kRows * kHidden);
    const std::uint32_t one = 1u;
    check(hipMemcpy(aborted, &one, sizeof(one), hipMemcpyHostToDevice) == hipSuccess,
          "set aborted flag");

    shelf::kernel::Tp4TwoShotTi8Args args{};
    args.self_rank = 0u;
    args.intra_rank = 1u;
    args.cross_rank = 2u;
    args.half_owner = 0u;
    args.is_sw0 = 1u;
    args.mode = shelf::kernel::Tp4OneShotMode::Plain;
    args.rows = kRows;
    args.hidden = kHidden;
    args.own_stride = kHidden;
    args.seq = 1u;
    args.parity = 0u;
    args.done_epoch = 1u;
    args.my_s1_recv = s1;
    args.intra_s1_recv = s1;
    args.my_s2_recv = s2;
    args.cross_s2_recv = s2;
    args.my_s2_self = s2 + s2_stride;
    args.my_s3_recv = s3;
    args.intra_s3_recv = s3;
    args.my_flags = f0;
    args.intra_flags = f1;
    args.cross_flags = f1;
    args.my_done_counter = cnt;
    args.done_slot = done_slot;
    args.aborted = aborted;
    args.own = own;
    args.plain_out = own;
    check(shelf::kernel::launch_tp4_twoshot_ti8_ar_bf16(args, nullptr) == hipSuccess,
          "abort launch");
    check(hipDeviceSynchronize() == hipSuccess, "abort exits without hang");
    std::vector<uint32_t> done(4);
    download(done, done_slot);
    check(done[0] == 0u, "aborted reduction did not signal completion");
    check(hipMemset(aborted, 0, sizeof(uint32_t)) == hipSuccess, "clear pre-set test abort");
    check(shelf::kernel::launch_tp4_twoshot_ti8_ar_bf16(args, nullptr) == hipSuccess,
          "missing peer launch");
    check(hipDeviceSynchronize() == hipSuccess, "missing peer exits without hang");
    std::vector<uint32_t> status(1);
    download(status, aborted);
    download(done, done_slot);
    check(status[0] == 1u && done[0] == 0u, "missing peer signals abort, not completion");

    (void)hipFree(s1);
    (void)hipFree(s2);
    (void)hipFree(s3);
    (void)hipFree(f0);
    (void)hipFree(f1);
    (void)hipFree(cnt);
    (void)hipFree(done_slot);
    (void)hipFree(aborted);
    (void)hipFree(own);
}

void run_simulated_2rank(std::uint32_t rows, std::uint32_t hidden,
                         shelf::kernel::Tp4OneShotMode mode, bool written = false) {
    constexpr std::uint32_t kHc = 4u;
    const std::size_t elems = static_cast<std::size_t>(rows) * hidden;
    const std::size_t wide_elems = static_cast<std::size_t>(rows) * hidden * kHc;
    const std::uint64_t recv_bytes = static_cast<std::uint64_t>(rows) * hidden * sizeof(std::uint16_t);
    constexpr std::size_t kFlagWords =
        2ull * 3ull * shelf::kernel::kTp4TwoShotMaxTiles * shelf::kernel::kTp4TwoShotFlagStride;

    std::vector<shelf::bf16_t> h_own[2];
    std::vector<shelf::bf16_t> h_raw(wide_elems);
    std::vector<shelf::bf16_t> h_inj(static_cast<std::size_t>(rows) * kHc);
    std::vector<shelf::bf16_t> h_nw(static_cast<std::size_t>(hidden) * kHc);
    for (int r = 0; r < 2; ++r) {
        h_own[r].resize(elems);
        for (std::size_t i = 0u; i < elems; ++i) {
            h_own[r][i] = to_bf16(0.5f * pseudo_rand(static_cast<std::uint32_t>(7000u + r * 99991u + i)));
        }
    }
    for (std::size_t i = 0u; i < wide_elems; ++i) h_raw[i] = to_bf16(0.25f * pseudo_rand(static_cast<std::uint32_t>(8100u + i)));
    for (std::size_t i = 0u; i < h_inj.size(); ++i) h_inj[i] = to_bf16(0.4f + 0.1f * static_cast<float>(i % 4u));
    for (std::size_t i = 0u; i < h_nw.size(); ++i) h_nw[i] = to_bf16(0.05f * pseudo_rand(static_cast<std::uint32_t>(9200u + i)));

    shelf::bf16_t* d_own[2]{};
    shelf::bf16_t* d_raw[2]{};
    shelf::bf16_t* d_inj[2]{};
    shelf::bf16_t* d_out[2]{};
    shelf::bf16_t* d_nw[2]{};
    shelf::bf16_t* d_nout[2]{};
    std::uint8_t* d_recv[2]{};
    std::uint32_t* d_flags[2]{};
    std::uint32_t* d_cnt[2]{};
    std::uint32_t* d_done = alloc_fg<std::uint32_t>(4u);
    std::uint32_t* d_abort = alloc_fg<std::uint32_t>(4u);
    hipStream_t st[2]{};
    for (int r = 0; r < 2; ++r) {
        check(hipStreamCreate(&st[r]) == hipSuccess, "tp2 stream create");
        d_own[r] = alloc_dev<shelf::bf16_t>(elems);
        d_raw[r] = alloc_dev<shelf::bf16_t>(wide_elems);
        d_inj[r] = alloc_dev<shelf::bf16_t>(h_inj.size());
        d_out[r] = alloc_dev<shelf::bf16_t>(wide_elems);
        d_nw[r] = alloc_dev<shelf::bf16_t>(h_nw.size());
        d_nout[r] = alloc_dev<shelf::bf16_t>(wide_elems);
        d_recv[r] = alloc_dev<std::uint8_t>(recv_bytes);
        if (written) upload(reinterpret_cast<shelf::bf16_t*>(d_recv[r]), h_own[1 - r]);
        d_flags[r] = alloc_fg<std::uint32_t>(kFlagWords);
        d_cnt[r] = alloc_fg<std::uint32_t>(32u);
        upload(d_own[r], h_own[r]);
        upload(d_raw[r], h_raw);
        upload(d_inj[r], h_inj);
        upload(d_nw[r], h_nw);
    }

    for (int r = 0; r < 2; ++r) {
        shelf::kernel::Tp2IntraArArgs args{};
        args.self_rank = static_cast<std::uint32_t>(r);
        args.peer_written = written;
        args.mode = mode;
        args.rows = rows;
        args.hidden = hidden;
        args.hc = kHc;
        args.own_stride = hidden;
        args.raw_stride = (mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) ? hidden : hidden * kHc;
        args.injection_stride = kHc;
        args.output_stride = args.raw_stride;
        args.norm_output_stride = hidden * kHc;
        args.seq = 1u;
        args.parity = 0u;
        args.done_epoch = 1u;
        args.eps = 1e-6f;
        args.my_recv = d_recv[r];
        args.peer_recv = d_recv[1 - r];
        args.my_flags = d_flags[r];
        args.peer_flags = d_flags[1 - r];
        args.my_done_counter = d_cnt[r];
        args.done_slot = d_done;
        args.aborted = d_abort;
        args.own = d_own[r];
        args.plain_out = d_own[r];
        args.raw = d_raw[r];
        args.injection = d_inj[r];
        args.out = d_out[r];
        args.norm_weight = d_nw[r];
        args.norm_out = d_nout[r];
        check(shelf::kernel::launch_tp2_intra_ar_bf16(args, st[r]) == hipSuccess,
              "tp2_intra launch");
    }
    for (int r = 0; r < 2; ++r) check(hipStreamSynchronize(st[r]) == hipSuccess, "tp2 sync");

    std::vector<std::uint32_t> done_host(2u, 0u);
    download(done_host, d_done);
    check(done_host[0] == 1u && done_host[1] == 1u, "tp2 done epoch updated");

    if (mode == shelf::kernel::Tp4OneShotMode::Plain) {
        std::vector<shelf::bf16_t> o0(elems), o1(elems);
        download(o0, d_own[0]);
        download(o1, d_own[1]);
        bool exact = true;
        for (std::size_t i = 0u; i < elems; ++i) {
            const shelf::bf16_t ref = to_bf16(from_bf16(h_own[0][i]) + from_bf16(h_own[1][i]));
            if (o0[i].data != ref.data || o1[i].data != ref.data) {
                exact = false;
                break;
            }
        }
        check(exact, "tp2 plain bit-exact");
    } else if (mode == shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm) {
        std::vector<shelf::bf16_t> o0(wide_elems), o1(wide_elems);
        download(o0, d_nout[0]);
        download(o1, d_nout[1]);
        bool same = true;
        for (std::size_t i = 0u; i < wide_elems; ++i) {
            if (o0[i].data != o1[i].data) {
                same = false;
                break;
            }
        }
        check(same, "tp2 hyper_apply_rmsnorm rank bit-identical");
    }

    for (int r = 0; r < 2; ++r) {
        (void)hipStreamDestroy(st[r]);
        (void)hipFree(d_own[r]);
        (void)hipFree(d_raw[r]);
        (void)hipFree(d_inj[r]);
        (void)hipFree(d_out[r]);
        (void)hipFree(d_nw[r]);
        (void)hipFree(d_nout[r]);
        (void)hipFree(d_recv[r]);
        (void)hipFree(d_flags[r]);
        (void)hipFree(d_cnt[r]);
    }
    (void)hipFree(d_done);
    (void)hipFree(d_abort);
}

bool use_peer_devices = false;

void select_rank(int rank) {
    if (use_peer_devices && hipSetDevice(rank) != hipSuccess) {
        std::printf("FAIL select device %d\n", rank);
        std::exit(1);
    }
}

void sync_ranks(hipStream_t (&streams)[2], std::uint32_t* (&aborted)[2]) {
    for (int r = 0; r < 2; ++r) {
        select_rank(r);
        check(hipStreamSynchronize(streams[r]) == hipSuccess, "sp sync");
        std::vector<std::uint32_t> flag(1);
        download(flag, aborted[r]);
        check(flag[0] == 0u, "sp did not time out");
    }
}

void run_2rank_sp(std::uint32_t rows, std::uint32_t hidden,
                            shelf::kernel::Tp4OneShotMode mode, bool has_moe) {
    constexpr std::uint32_t kHc = 4u;
    constexpr std::uint32_t kTopK = 4u;
    const std::uint32_t split = (rows >> 1u) >= 16u ? ((rows >> 1u) & ~15u) : ((rows >> 1u) & ~1u);
    const std::size_t elems = static_cast<std::size_t>(rows) * hidden;
    const std::size_t wide_elems = elems * kHc;
    const std::size_t recv_bytes = elems * sizeof(shelf::bf16_t);
    const std::size_t kFlagWords =
        2u * 3u * shelf::kernel::kTp4TwoShotMaxTiles * shelf::kernel::kTp4TwoShotFlagStride;

    std::mt19937 rng(20261220u + rows * 31u + hidden + static_cast<std::uint32_t>(mode) * 7u +
                     (has_moe ? 111u : 0u));
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<shelf::bf16_t> h_own[2];
    std::vector<shelf::bf16_t> h_exp[2];
    std::vector<shelf::bf16_t> h_shared[2];
    std::vector<float> h_gate(rows);
    std::vector<float> h_sel_w(static_cast<std::size_t>(rows) * kTopK);
    std::vector<std::int32_t> h_slot_row(static_cast<std::size_t>(rows) * kTopK);
    const std::uint32_t exp_rows = rows * 2u;
    for (int r = 0; r < 2; ++r) {
        h_own[r].resize(elems);
        for (std::size_t i = 0u; i < elems; ++i) h_own[r][i] = to_bf16(dist(rng));
        if (has_moe) {
            h_exp[r].resize(static_cast<std::size_t>(exp_rows) * hidden);
            for (std::size_t i = 0u; i < h_exp[r].size(); ++i) h_exp[r][i] = to_bf16(dist(rng));
            h_shared[r].resize(elems);
            for (std::size_t i = 0u; i < elems; ++i) h_shared[r][i] = to_bf16(dist(rng));
        }
    }
    for (std::uint32_t i = 0u; i < rows; ++i) {
        h_gate[i] = dist(rng);
        for (std::uint32_t k = 0u; k < kTopK; ++k) {
            h_sel_w[static_cast<std::size_t>(i) * kTopK + k] = 0.25f * (1.0f + 0.1f * k);
            h_slot_row[static_cast<std::size_t>(i) * kTopK + k] =
                static_cast<std::int32_t>((i * 3u + k * 7u) % exp_rows);
        }
    }
    std::vector<shelf::bf16_t> h_raw(wide_elems);
    std::vector<shelf::bf16_t> h_inj(static_cast<std::size_t>(rows) * kHc);
    std::vector<shelf::bf16_t> h_nw(static_cast<std::size_t>(kHc) * hidden);
    for (auto& v : h_raw) v = to_bf16(dist(rng));
    for (auto& v : h_inj) v = to_bf16(dist(rng));
    for (auto& v : h_nw) v = to_bf16(dist(rng));

    auto run_variant = [&](std::uint32_t rs_split,
                           std::vector<shelf::bf16_t> (&out_host)[2],
                           std::vector<shelf::bf16_t> (&nout_host)[2]) {
        shelf::bf16_t* d_own[2]{};
        shelf::bf16_t* d_raw[2]{};
        shelf::bf16_t* d_inj[2]{};
        shelf::bf16_t* d_out[2]{};
        shelf::bf16_t* d_nw[2]{};
        shelf::bf16_t* d_nout[2]{};
        shelf::bf16_t* d_exp[2]{};
        shelf::bf16_t* d_shared[2]{};
        float* d_gate[2]{};
        float* d_sel_w[2]{};
        std::int32_t* d_slot_row[2]{};
        std::uint8_t* d_recv[2]{};
        std::uint32_t* d_flags[2]{};
        std::uint32_t* d_cnt[2]{};
        std::uint32_t* d_done[2]{};
        std::uint32_t* d_abort[2]{};
        hipStream_t st[2]{};
        for (int r = 0; r < 2; ++r) {
            select_rank(r);
            d_abort[r] = alloc_fg<std::uint32_t>(1u);
            d_done[r] = alloc_fg<std::uint32_t>(4u);
            check(hipStreamCreate(&st[r]) == hipSuccess, "sp stream create");
            d_own[r] = alloc_dev<shelf::bf16_t>(elems);
            d_raw[r] = alloc_dev<shelf::bf16_t>(wide_elems);
            d_inj[r] = alloc_dev<shelf::bf16_t>(h_inj.size());
            d_out[r] = alloc_dev<shelf::bf16_t>(wide_elems);
            d_nw[r] = alloc_dev<shelf::bf16_t>(h_nw.size());
            d_nout[r] = alloc_dev<shelf::bf16_t>(wide_elems);
            d_recv[r] = alloc_dev<std::uint8_t>(recv_bytes);
            d_flags[r] = alloc_fg<std::uint32_t>(kFlagWords);
            d_cnt[r] = alloc_fg<std::uint32_t>(32u);
            upload(d_own[r], h_own[r]);
            upload(d_raw[r], h_raw);
            upload(d_inj[r], h_inj);
            upload(d_nw[r], h_nw);
            if (has_moe) {
                d_exp[r] = alloc_dev<shelf::bf16_t>(h_exp[r].size());
                d_shared[r] = alloc_dev<shelf::bf16_t>(elems);
                d_gate[r] = alloc_dev<float>(rows);
                d_sel_w[r] = alloc_dev<float>(h_sel_w.size());
                d_slot_row[r] = alloc_dev<std::int32_t>(h_slot_row.size());
                upload(d_exp[r], h_exp[r]);
                upload(d_shared[r], h_shared[r]);
                upload(d_gate[r], h_gate);
                upload(d_sel_w[r], h_sel_w);
                upload(d_slot_row[r], h_slot_row);
            }
        }
        for (int r = 0; r < 2; ++r) {
            select_rank(r);
            shelf::kernel::Tp2IntraArArgs args{};
            args.self_rank = static_cast<std::uint32_t>(r);
            args.peer_written = false;
            args.mode = mode;
            args.rows = rows;
            args.rs_split_row = rs_split;
            args.hidden = hidden;
            args.hc = kHc;
            args.own_stride = hidden;
            args.raw_stride = (mode == shelf::kernel::Tp4OneShotMode::ResidualAdd) ? hidden : hidden * kHc;
            args.injection_stride = kHc;
            args.output_stride = args.raw_stride;
            args.norm_output_stride = hidden * kHc;
            args.seq = 1u;
            args.parity = 0u;
            args.done_epoch = 1u;
            args.eps = 1e-6f;
            args.my_recv = d_recv[r];
            args.peer_recv = d_recv[1 - r];
            args.my_flags = d_flags[r];
            args.peer_flags = d_flags[1 - r];
            args.my_done_counter = d_cnt[r];
            args.done_slot = d_done[r];
            args.aborted = d_abort[r];
            args.own = d_own[r];
            args.plain_out = d_own[r];
            args.raw = d_raw[r];
            args.injection = d_inj[r];
            args.out = d_out[r];
            args.norm_weight = d_nw[r];
            args.norm_out = d_nout[r];
            if (has_moe) {
                args.has_moe_combine = true;
                args.moe_include_experts = true;
                args.moe_gate_sigmoid = true;
                args.moe_expert_rows = exp_rows;
                args.moe_top_k = kTopK;
                args.moe_expert_row_stride = hidden;
                args.moe_shared_row_stride = hidden;
                args.moe_shared_gate_row_stride = 1u;
                args.moe_expert_output = d_exp[r];
                args.moe_sel_weight = d_sel_w[r];
                args.moe_slot_row_of = d_slot_row[r];
                args.moe_shared_output = d_shared[r];
                args.moe_shared_gate_weight = d_gate[r];
            }
            check(shelf::kernel::launch_tp2_intra_ar_bf16(args, st[r]) == hipSuccess,
                  "tp2 rs/ar launch");
        }
        sync_ranks(st, d_abort);
        const std::size_t out_n = (mode == shelf::kernel::Tp4OneShotMode::Plain ||
                                   mode == shelf::kernel::Tp4OneShotMode::ResidualAdd)
                                      ? elems : wide_elems;
        for (int r = 0; r < 2; ++r) {
            select_rank(r);
            (void)hipFree(d_done[r]);
            (void)hipFree(d_abort[r]);
            out_host[r].resize(out_n);
            download(out_host[r], mode == shelf::kernel::Tp4OneShotMode::Plain ? d_own[r] : d_out[r]);
            if (mode == shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm) {
                nout_host[r].resize(wide_elems);
                download(nout_host[r], d_nout[r]);
            }
            (void)hipStreamDestroy(st[r]);
            (void)hipFree(d_own[r]);
            (void)hipFree(d_raw[r]);
            (void)hipFree(d_inj[r]);
            (void)hipFree(d_out[r]);
            (void)hipFree(d_nw[r]);
            (void)hipFree(d_nout[r]);
            (void)hipFree(d_recv[r]);
            (void)hipFree(d_flags[r]);
            (void)hipFree(d_cnt[r]);
            if (has_moe) {
                (void)hipFree(d_exp[r]);
                (void)hipFree(d_shared[r]);
                (void)hipFree(d_gate[r]);
                (void)hipFree(d_sel_w[r]);
                (void)hipFree(d_slot_row[r]);
            }
        }
    };

    std::vector<shelf::bf16_t> ref_out[2], ref_nout[2], rs_out[2], rs_nout[2];
    run_variant(0u, ref_out, ref_nout);
    run_variant(split, rs_out, rs_nout);

    const std::size_t row_w = (mode == shelf::kernel::Tp4OneShotMode::Plain ||
                               mode == shelf::kernel::Tp4OneShotMode::ResidualAdd)
                                  ? hidden : static_cast<std::size_t>(hidden) * kHc;
    bool exact_out = true;
    bool exact_norm = true;
    for (std::uint32_t row = 0u; row < rows; ++row) {
        const int owner = row < split ? 0 : 1;
        const std::size_t base = static_cast<std::size_t>(row) * row_w;
        for (std::size_t c = 0u; c < row_w; ++c) {
            if (rs_out[owner][base + c].data != ref_out[owner][base + c].data) exact_out = false;
            if (mode == shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm &&
                rs_nout[owner][base + c].data != ref_nout[owner][base + c].data) {
                exact_norm = false;
            }
        }
    }
    check(exact_out, "tp2 reduce-scatter out bit-exact vs allreduce");
    check(exact_norm, "tp2 reduce-scatter norm bit-exact vs allreduce");
}

void run_2rank_allgather(std::uint32_t rows, std::uint32_t features,
                                   std::uint32_t row_stride) {
    const std::uint32_t split = (rows >> 1u) >= 16u ? ((rows >> 1u) & ~15u) : ((rows >> 1u) & ~1u);
    const std::size_t elems = static_cast<std::size_t>(rows) * row_stride;
    const std::size_t kFlagWords =
        2u * 3u * shelf::kernel::kTp4TwoShotMaxTiles * shelf::kernel::kTp4TwoShotFlagStride;

    std::vector<shelf::bf16_t> h_ref(elems);
    std::vector<shelf::bf16_t> h_r0(elems, shelf::bf16_t{0u});
    std::vector<shelf::bf16_t> h_r1(elems, shelf::bf16_t{0u});
    for (std::uint32_t r = 0u; r < rows; ++r) {
        for (std::uint32_t c = 0u; c < features; ++c) {
            const shelf::bf16_t v = to_bf16(static_cast<float>((r * 17u + c * 3u) % 251u) * 0.03125f - 2.0f);
            const std::size_t idx = static_cast<std::size_t>(r) * row_stride + c;
            h_ref[idx] = v;
            if (r < split) h_r0[idx] = v;
            else h_r1[idx] = v;
        }
    }

    shelf::bf16_t* d_buf[2]{};
    std::uint32_t* d_flags[2]{};
    std::uint32_t* d_abort[2]{};
    hipStream_t st[2]{};
    for (int r = 0; r < 2; ++r) {
        select_rank(r);
        d_abort[r] = alloc_fg<std::uint32_t>(1u);
        check(hipStreamCreate(&st[r]) == hipSuccess, "ag stream create");
        d_buf[r] = alloc_dev<shelf::bf16_t>(elems);
        d_flags[r] = alloc_fg<std::uint32_t>(kFlagWords);
        upload(d_buf[r], r == 0 ? h_r0 : h_r1);
    }

    shelf::kernel::Tp2AllGatherArgs invalid{};
    check(shelf::kernel::launch_tp2_sp_allgather_bf16(invalid, st[0]) == hipErrorInvalidValue,
          "ag rejects invalid args");

    select_rank(0);
    for (std::uint32_t round = 1u; round <= 4u; ++round) {
        for (int r = 0; r < 2; ++r) {
            select_rank(r);
            const std::size_t begin = r == 0 ? split : 0u;
            const std::size_t count = r == 0 ? rows - split : split;
            check(hipMemsetAsync(d_buf[r] + begin * row_stride, 0xff,
                                 count * row_stride * sizeof(shelf::bf16_t), st[r]) == hipSuccess,
                  "overwrite reused destination before allgather");
            shelf::kernel::Tp2AllGatherArgs args{};
            args.self_rank = static_cast<std::uint32_t>(r);
            args.rows = rows;
            args.split_row = split;
            args.features = features;
            args.row_stride = row_stride;
            args.seq = round;
            args.parity = round & 1u;
            args.my_buf = d_buf[r];
            args.peer_buf = d_buf[1 - r];
            args.my_flags = d_flags[r];
            args.peer_flags = d_flags[1 - r];
            args.aborted = d_abort[r];
            if (round == 1u) {
                for (auto boundary : {0u, rows}) {
                    auto empty = args;
                    empty.split_row = boundary;
                    check(shelf::kernel::launch_tp2_sp_allgather_bf16(empty, st[r]) ==
                              hipErrorInvalidValue,
                          "ag rejects an empty rank");
                }
            }
            check(shelf::kernel::launch_tp2_sp_allgather_bf16(args, st[r]) == hipSuccess,
                  "tp2 sp allgather launch");
        }
    }
    sync_ranks(st, d_abort);

    std::vector<shelf::bf16_t> g0(elems), g1(elems);
    select_rank(0);
    download(g0, d_buf[0]);
    select_rank(1);
    download(g1, d_buf[1]);
    bool exact = true;
    for (std::uint32_t r = 0u; r < rows && exact; ++r) {
        for (std::uint32_t c = 0u; c < features; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * row_stride + c;
            if (g0[idx].data != h_ref[idx].data || g1[idx].data != h_ref[idx].data) {
                exact = false;
                break;
            }
        }
    }
    check(exact, "tp2 sp allgather bit-exact on both ranks");

    for (int r = 0; r < 2; ++r) {
        select_rank(r);
        (void)hipFree(d_abort[r]);
        (void)hipStreamDestroy(st[r]);
        (void)hipFree(d_buf[r]);
        (void)hipFree(d_flags[r]);
    }
}

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        if (argc > 1) return 1;
        std::printf("SKIP no HIP device\n");
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--p2p") == 0) {
        if (count != 2) return 1;
        use_peer_devices = true;
        for (int r = 0; r < 2; ++r) {
            select_rank(r);
            if (hipDeviceEnablePeerAccess(1 - r, 0) != hipSuccess) return 1;
        }
        for (auto rows : {65u, 1024u, 1025u, 2049u, 8192u}) {
            run_2rank_sp(rows, 256u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm,
                                   (rows & 1u) != 0u);
            run_2rank_allgather(rows, 256u, 264u);
        }
        for (int r = 0; r < 2; ++r) {
            select_rank(r);
            check(hipDeviceDisablePeerAccess(1 - r) == hipSuccess, "disable peer access");
        }
        if (g_fail) return 1;
        std::printf("PASS TP2 P2P ReduceScatter + AllGather\n");
        return 0;
    }
    test_ti8_roundtrip_tiers_and_edges();
    run_simulated_4rank(3u, 256u, shelf::kernel::Tp4OneShotMode::Plain, 0u, 3u);
    run_simulated_4rank(17u, 2560u, shelf::kernel::Tp4OneShotMode::Plain, 0xFFFFFFFDu, 4u);
    run_simulated_4rank(16u, 2560u, shelf::kernel::Tp4OneShotMode::ResidualAdd, 0u, 2u);
    run_simulated_4rank(19u, 2560u, shelf::kernel::Tp4OneShotMode::HyperApply, 0u, 2u);
    run_simulated_4rank(25u, 2560u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, 0u, 2u);
    run_simulated_2rank(19u, 2560u, shelf::kernel::Tp4OneShotMode::Plain);
    run_simulated_2rank(17u, 2560u, shelf::kernel::Tp4OneShotMode::ResidualAdd);
    run_simulated_2rank(23u, 2560u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm);
    run_simulated_4rank(21u, 288u, shelf::kernel::Tp4OneShotMode::ResidualAdd, 0u, 3u, true);
    run_simulated_2rank(65u, 264u, shelf::kernel::Tp4OneShotMode::Plain, true);
    run_2rank_sp(128u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, false);
    run_2rank_sp(129u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, false);
    run_2rank_sp(256u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, true);
    run_2rank_sp(129u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApply, true);
    run_2rank_sp(131u, 512u, shelf::kernel::Tp4OneShotMode::ResidualAdd, false);
    run_2rank_sp(133u, 512u, shelf::kernel::Tp4OneShotMode::Plain, true);
    run_2rank_sp(512u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, false);
    run_2rank_sp(513u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, true);
    run_2rank_sp(1024u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApply, false);
    run_2rank_sp(1025u, 2048u, shelf::kernel::Tp4OneShotMode::ResidualAdd, true);
    run_2rank_sp(2048u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, false);
    run_2rank_sp(2049u, 2048u, shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm, true);
    run_2rank_allgather(128u, 2048u, 2048u);
    run_2rank_allgather(129u, 2048u, 2048u);
    run_2rank_allgather(257u, 8192u, 8192u);
    run_2rank_allgather(2048u, 2048u, 2048u);
    run_2rank_allgather(2049u, 2048u, 2048u);
    test_abort_exits_cleanly();
    if (g_fail != 0) {
        std::printf("FAILED %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_tp_twoshot_ti8\n");
    return 0;
}
