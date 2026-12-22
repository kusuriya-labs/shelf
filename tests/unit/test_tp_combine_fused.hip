#include <shelf/kernels/optimized/rmsnorm.h>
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
    const std::uint32_t bits = static_cast<std::uint32_t>(value.data) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

template <typename T>
T* alloc(std::size_t count) {
    T* p = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&p), count * sizeof(T)) != hipSuccess) {
        std::printf("FAIL hipMalloc %zu\n", count * sizeof(T));
        std::exit(1);
    }
    return p;
}

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) !=
        hipSuccess) {
        std::printf("FAIL upload %zu\n", src.size());
        std::exit(1);
    }
}

template <typename T>
void download(T* dst, const T* src, std::size_t count) {
    if (hipMemcpy(dst, src, count * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("FAIL download %zu\n", count);
        std::exit(1);
    }
}

void test_pair_moe() {
    using namespace shelf::kernel;
    constexpr uint32_t rows = 129u, width = 32u, stride = 40u;
    constexpr uint32_t flags = 6u * kTp4TwoShotMaxTiles * kTp4TwoShotFlagStride;
    std::vector<shelf::bf16_t> local(rows * stride, to_bf16(-8.f));
    std::vector<shelf::bf16_t> expert(rows * stride), shared(rows * stride);
    std::vector<shelf::bf16_t> remote(rows * width, to_bf16(0.125f));
    std::vector<int32_t> map(2u * rows, -1);
    std::vector<float> weights(2u * rows, 0.5f), gates(rows, 0.f);
    for (uint32_t row = 0; row < rows; ++row) {
        map[2u * row] = static_cast<int32_t>(rows - 1u - row);
        for (uint32_t c = 0; c < width; ++c) {
            const float x = static_cast<float>(row % 13u) / 16.f;
            const float y = static_cast<float>(c) / 32.f;
            expert[(rows - 1u - row) * stride + c] = to_bf16(x);
            shared[row * stride + c] = to_bf16(y);
            local[row * stride + c] = to_bf16((x + y) * 0.5f);
        }
    }
    auto* own = alloc<shelf::bf16_t>(local.size());
    auto* recv = alloc<shelf::bf16_t>(remote.size());
    auto* send = alloc<shelf::bf16_t>(remote.size());
    auto* my_flags = alloc<uint32_t>(flags);
    auto* peer_flags = alloc<uint32_t>(flags);
    auto* e = alloc<shelf::bf16_t>(expert.size());
    auto* s = alloc<shelf::bf16_t>(shared.size());
    auto* g = alloc<float>(rows);
    auto* w = alloc<float>(weights.size());
    auto* slots = alloc<int32_t>(map.size());
    upload(recv, remote);
    upload(e, expert);
    upload(s, shared);
    upload(g, gates);
    upload(w, weights);
    upload(slots, map);
    Tp2IntraArArgs a{};
    a.rows = rows;
    a.hidden = width;
    a.own_stride = stride;
    a.own = a.plain_out = own;
    a.my_recv = recv;
    a.peer_recv = send;
    auto* abort_flag = alloc<uint32_t>(1u);
    check(hipMemset(abort_flag, 0, sizeof(uint32_t)) == hipSuccess, "PairIntra clear abort");
    a.aborted = abort_flag;
    a.my_flags = my_flags;
    a.peer_flags = peer_flags;
    a.moe_include_experts = true;
    a.moe_gate_sigmoid = true;
    a.moe_top_k = 2;
    a.moe_expert_rows = rows;
    a.moe_shared_row_stride = a.moe_expert_row_stride = stride;
    a.moe_shared_gate_row_stride = 1;
    a.moe_expert_output = e;
    a.moe_shared_output = s;
    a.moe_shared_gate_weight = g;
    a.moe_sel_weight = w;
    a.moe_slot_row_of = slots;
    std::vector<shelf::bf16_t> ref(local.size()), got(local.size()), tx(remote.size());
    for (uint32_t rank : {0u, 1u}) {
        a.self_rank = a.parity = rank;
        for (bool fused : {false, true}) {
            a.seq = fused ? 2u : 1u;
            a.has_moe_combine = fused;
            upload(my_flags, std::vector<uint32_t>(flags, a.seq));
            upload(own, fused ? std::vector<shelf::bf16_t>(local.size(), to_bf16(-8.f)) : local);
            upload(send, std::vector<shelf::bf16_t>(remote.size(), to_bf16(-8.f)));
            check(launch_tp2_intra_ar_bf16(a, nullptr) == hipSuccess, "PairIntra launch");
            download(got.data(), own, got.size());
            download(tx.data(), send, tx.size());
            if (!fused) ref = got;
            bool exact = true;
            for (uint32_t i = 0; i < local.size(); ++i) {
                const uint32_t col = i % stride;
                if (col < width) {
                    exact &= tx[i / stride * width + col].data == local[i].data;
                    exact &= got[i].data == to_bf16(from_bf16(local[i]) + 0.125f).data;
                } else {
                    exact &= got[i].data == to_bf16(-8.f).data;
                }
                exact &= got[i].data == ref[i].data;
            }
            check(exact, "PairIntra MoE local, peer and padding bit-exact");
        }
    }
    a.plain_out = send;
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipErrorInvalidValue, "PairIntra separate scratch");
    a.plain_out = own;
    a.moe_expert_rows = 0u;
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipErrorInvalidValue, "PairIntra missing expert rows");
    for (void* p : std::vector<void*>{own, recv, send, my_flags, peer_flags, abort_flag, e, s, g, w, slots})
        check(hipFree(p) == hipSuccess, "PairIntra free");
}

void test_pair_moe_wide_topk(uint32_t top_k) {
    using namespace shelf::kernel;
    constexpr uint32_t rows = 130u, width = 64u, stride = 64u, erows = 96u;
    constexpr uint32_t flags = 6u * kTp4TwoShotMaxTiles * kTp4TwoShotFlagStride;
    std::vector<shelf::bf16_t> local(rows * stride, to_bf16(0.f));
    std::vector<shelf::bf16_t> expert(erows * stride), shared(rows * stride);
    std::vector<shelf::bf16_t> remote(rows * width, to_bf16(0.25f));
    std::vector<int32_t> map(rows * top_k, -1);
    std::vector<float> weights(rows * top_k, 0.f), gates(rows, 0.f);
    for (uint32_t r = 0; r < erows; ++r) {
        for (uint32_t c = 0; c < width; ++c) {
            expert[r * stride + c] =
                to_bf16(static_cast<float>(static_cast<int>((r * 7u + c * 3u) % 29u) - 14) / 32.f);
        }
    }
    for (uint32_t row = 0; row < rows; ++row) {
        gates[row] = 0.f;
        const float gate_s = 1.0f / (1.0f + std::exp(-gates[row]));
        std::vector<std::pair<int32_t, float>> pairs;
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t er = -1;
            if (k == 0u) er = -1;
            else if (k + 1u == top_k) er = static_cast<int32_t>(erows + 2u);
            else er = static_cast<int32_t>((row * 11u + k * 13u) % erows);
            const float wt = static_cast<float>(k + 1u) / 16.f;
            map[row * top_k + k] = er;
            weights[row * top_k + k] = wt;
            pairs.push_back({er, wt});
        }
        for (uint32_t i = 1u; i < top_k; ++i) {
            const auto key = pairs[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && pairs[j].first > key.first) {
                pairs[j + 1] = pairs[j];
                --j;
            }
            pairs[j + 1] = key;
        }
        for (uint32_t c = 0; c < width; ++c) {
            const float sv = static_cast<float>(static_cast<int>((row + c * 5u) % 19u) - 9) / 16.f;
            shared[row * stride + c] = to_bf16(sv);
            float acc = 0.f;
            for (const auto& [er, wt] : pairs) {
                if (er >= 0 && static_cast<uint32_t>(er) < erows) {
                    acc = std::fma(wt, from_bf16(expert[static_cast<uint32_t>(er) * stride + c]), acc);
                }
            }
            acc = std::fma(gate_s, from_bf16(shared[row * stride + c]), acc);
            local[row * stride + c] = to_bf16(acc);
        }
    }
    auto* own = alloc<shelf::bf16_t>(local.size());
    auto* recv = alloc<shelf::bf16_t>(remote.size());
    auto* send = alloc<shelf::bf16_t>(remote.size());
    auto* my_flags = alloc<uint32_t>(flags);
    auto* peer_flags = alloc<uint32_t>(flags);
    auto* e = alloc<shelf::bf16_t>(expert.size());
    auto* s = alloc<shelf::bf16_t>(shared.size());
    auto* g = alloc<float>(rows);
    auto* w = alloc<float>(weights.size());
    auto* slots = alloc<int32_t>(map.size());
    upload(recv, remote);
    upload(e, expert);
    upload(s, shared);
    upload(g, gates);
    upload(w, weights);
    upload(slots, map);
    Tp2IntraArArgs a{};
    a.rows = rows;
    a.hidden = width;
    a.own_stride = stride;
    a.own = a.plain_out = own;
    a.my_recv = recv;
    a.peer_recv = send;
    auto* abort_flag = alloc<uint32_t>(1u);
    check(hipMemset(abort_flag, 0, sizeof(uint32_t)) == hipSuccess, "PairIntra clear abort");
    a.aborted = abort_flag;
    a.my_flags = my_flags;
    a.peer_flags = peer_flags;
    a.has_moe_combine = true;
    a.moe_include_experts = true;
    a.moe_gate_sigmoid = true;
    a.moe_top_k = top_k;
    a.moe_expert_rows = erows;
    a.moe_shared_row_stride = a.moe_expert_row_stride = stride;
    a.moe_shared_gate_row_stride = 1u;
    a.moe_expert_output = e;
    a.moe_shared_output = s;
    a.moe_shared_gate_weight = g;
    a.moe_sel_weight = w;
    a.moe_slot_row_of = slots;
    a.self_rank = 0u;
    a.parity = 0u;
    a.seq = 1u;
    upload(my_flags, std::vector<uint32_t>(flags, a.seq));
    upload(own, std::vector<shelf::bf16_t>(local.size(), to_bf16(-8.f)));
    upload(send, std::vector<shelf::bf16_t>(remote.size(), to_bf16(-8.f)));
    a.moe_top_k = 0u;
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipErrorInvalidValue, "PairIntra rejects zero top_k");
    a.moe_top_k = top_k;
    a.moe_expert_output = e + 1;
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipErrorInvalidValue, "PairIntra rejects unaligned expert");
    a.moe_expert_output = e;
    a.moe_shared_row_stride = stride + 1u;
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipErrorInvalidValue, "PairIntra rejects unaligned stride");
    a.moe_shared_row_stride = stride;
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipSuccess, "PairIntra wide top_k launch");
    std::vector<shelf::bf16_t> got(local.size()), tx(remote.size());
    download(got.data(), own, got.size());
    download(tx.data(), send, tx.size());
    bool ok = true;
    for (uint32_t i = 0; i < local.size(); ++i) {
        ok &= tx[i].data == local[i].data;
        ok &= got[i].data == to_bf16(from_bf16(local[i]) + 0.25f).data;
    }
    check(ok, "PairIntra wide top_k loads and tail match reference bit for bit");
    for (uint32_t r = 0; r < erows; ++r) {
        expert[r * stride].data = 0x7fc0u;
        expert[r * stride + 1u].data = 0x7f80u;
        expert[r * stride + 2u].data = 0xff80u;
    }
    upload(e, expert);
    ++a.seq;
    upload(my_flags, std::vector<uint32_t>(flags, a.seq));
    check(launch_tp2_intra_ar_bf16(a, nullptr) == hipSuccess, "PairIntra nonfinite launch");
    download(got.data(), own, got.size());
    download(tx.data(), send, tx.size());
    for (uint32_t r = 0; r < rows; ++r) {
        const auto i = r * stride;
        for (const auto* p : {tx.data(), got.data()}) {
            check(std::isnan(from_bf16(p[i])) && p[i + 1u].data == 0x7f80u &&
                      p[i + 2u].data == 0xff80u, "PairIntra preserves NaN and signed infinities");
        }
    }
    for (void* p : std::vector<void*>{own, recv, send, my_flags, peer_flags, abort_flag, e, s, g, w, slots})
        check(hipFree(p) == hipSuccess, "PairIntra wide top_k free");
}

void test_pair_intra_hyper_apply_rmsnorm_bit_exact(uint32_t kRows, uint32_t kHidden) {
    using namespace shelf::kernel;
    constexpr uint32_t kHc = 4u;
    const uint32_t kWidth = kHc * kHidden;
    constexpr float kEps = 1e-6f;
    constexpr uint32_t kFlags = 6u * kTp4TwoShotMaxTiles * kTp4TwoShotFlagStride;
    std::vector<shelf::bf16_t> own_h(kRows * kHidden), peer_h(kRows * kHidden);
    std::vector<shelf::bf16_t> raw_h(kRows * kWidth), weight_h(kWidth), inj_h(kRows * kHc);
    for (uint32_t i = 0u; i < kRows * kHidden; ++i) {
        own_h[i] = to_bf16(std::sin(static_cast<float>(i) * 0.013f) * 0.5f);
        peer_h[i] = to_bf16(std::cos(static_cast<float>(i) * 0.017f) * 0.35f);
    }
    for (uint32_t i = 0u; i < kRows * kWidth; ++i) {
        raw_h[i] = to_bf16(std::sin(static_cast<float>(i) * 0.007f) * 1.25f);
    }
    for (uint32_t i = 0u; i < kRows * kHc; ++i) {
        inj_h[i] = to_bf16(0.4f + 0.15f * static_cast<float>(i % kHc));
    }
    for (uint32_t i = 0u; i < kWidth; ++i) {
        weight_h[i] = to_bf16(0.05f * std::sin(static_cast<float>(i) * 0.011f));
    }
    auto* d_own = alloc<shelf::bf16_t>(own_h.size());
    auto* d_peer = alloc<shelf::bf16_t>(peer_h.size());
    auto* d_send = alloc<shelf::bf16_t>(peer_h.size());
    auto* d_raw = alloc<shelf::bf16_t>(raw_h.size());
    auto* d_inj = alloc<shelf::bf16_t>(inj_h.size());
    auto* d_w = alloc<shelf::bf16_t>(weight_h.size());
    auto* d_out_pair = alloc<shelf::bf16_t>(raw_h.size());
    auto* d_norm_pair = alloc<shelf::bf16_t>(raw_h.size());
    auto* d_out_intra = alloc<shelf::bf16_t>(raw_h.size());
    auto* d_norm_intra = alloc<shelf::bf16_t>(raw_h.size());
    auto* d_abort = alloc<uint32_t>(1u);
    check(hipMemset(d_abort, 0, sizeof(uint32_t)) == hipSuccess, "PairIntra clear abort");
    auto* d_my_flags = alloc<uint32_t>(kFlags);
    auto* d_peer_flags = alloc<uint32_t>(kFlags);
    void** d_peers = alloc<void*>(1u);
    upload(d_own, own_h);
    upload(d_peer, peer_h);
    upload(d_raw, raw_h);
    upload(d_inj, inj_h);
    upload(d_w, weight_h);
    upload(d_peers, std::vector<void*>{static_cast<void*>(d_peer)});

    std::vector<shelf::bf16_t> out_pair(raw_h.size()), norm_pair(raw_h.size());
    std::vector<shelf::bf16_t> out_intra(raw_h.size()), norm_intra(raw_h.size());
    for (uint32_t rank : {0u, 1u}) {
        TpSumHyperApplyRmsNormArgs pa{};
        pa.out = d_out_pair;
        pa.norm_out = d_norm_pair;
        pa.own = d_own;
        pa.peers = d_peers;
        pa.peer_count = 1u;
        pa.self_rank = rank;
        pa.raw = d_raw;
        pa.injection = d_inj;
        pa.norm_weight = d_w;
        pa.rows = kRows;
        pa.hidden = kHidden;
        pa.hc = kHc;
        pa.combine_stride = kHidden;
        pa.raw_stride = kWidth;
        pa.injection_stride = kHc;
        pa.output_stride = kWidth;
        pa.norm_output_stride = kWidth;
        pa.eps = kEps;
        check(launch_tp_sum_hyper_apply_rmsnorm_bf16(pa, nullptr) == hipSuccess,
              "Pair HyperApplyRmsNorm launch");

        Tp2IntraArArgs ia{};
        ia.mode = Tp4OneShotMode::HyperApplyRmsNorm;
        ia.self_rank = rank;
        ia.parity = rank;
        ia.seq = rank + 1u;
        ia.rows = kRows;
        ia.hidden = kHidden;
        ia.hc = kHc;
        ia.own_stride = kHidden;
        ia.raw_stride = kWidth;
        ia.injection_stride = kHc;
        ia.output_stride = kWidth;
        ia.norm_output_stride = kWidth;
        ia.eps = kEps;
        ia.own = d_own;
        ia.my_recv = d_peer;
        ia.peer_recv = d_send;
        ia.aborted = d_abort;
        ia.my_flags = d_my_flags;
        ia.peer_flags = d_peer_flags;
        ia.raw = d_raw;
        ia.injection = d_inj;
        ia.norm_weight = d_w;
        ia.out = d_out_intra;
        ia.norm_out = d_norm_intra;
        auto invalid = ia;
        invalid.norm_out = d_norm_intra + 1u;
        check(launch_tp2_intra_ar_bf16(invalid, nullptr) == hipErrorInvalidValue,
              "PairIntra rejects misaligned norm output");
        invalid = ia;
        invalid.injection = reinterpret_cast<const uint8_t*>(d_inj) + 1u;
        check(launch_tp2_intra_ar_bf16(invalid, nullptr) == hipErrorInvalidValue,
              "PairIntra rejects misaligned injection");
        invalid = ia;
        invalid.hidden -= 4u;
        check(launch_tp2_intra_ar_bf16(invalid, nullptr) == hipErrorInvalidValue,
              "PairIntra rejects partial vector");
        upload(d_my_flags, std::vector<uint32_t>(kFlags, ia.seq));
        check(launch_tp2_intra_ar_bf16(ia, nullptr) == hipSuccess,
              "PairIntra HyperApplyRmsNorm launch");
        check(hipDeviceSynchronize() == hipSuccess, "PairIntra HyperApplyRmsNorm sync");

        download(out_pair.data(), d_out_pair, out_pair.size());
        download(norm_pair.data(), d_norm_pair, norm_pair.size());
        download(out_intra.data(), d_out_intra, out_intra.size());
        download(norm_intra.data(), d_norm_intra, norm_intra.size());
        size_t diff_out = 0u, diff_norm = 0u;
        for (size_t i = 0u; i < raw_h.size(); ++i) {
            if (out_pair[i].data != out_intra[i].data) ++diff_out;
            if (norm_pair[i].data != norm_intra[i].data) ++diff_norm;
        }
        check(diff_out == 0u, "PairIntra HyperApplyRmsNorm out bit-exact with Pair");
        check(diff_norm == 0u, "PairIntra HyperApplyRmsNorm norm_out bit-exact with Pair");
    }
    for (void* p : std::vector<void*>{d_own, d_peer, d_send, d_raw, d_inj, d_w, d_out_pair,
                                      d_norm_pair, d_out_intra, d_norm_intra, d_my_flags,
                                      d_peer_flags, d_peers, d_abort})
        check(hipFree(p) == hipSuccess, "PairIntra HyperApplyRmsNorm free");
}

void test_residual() {
    constexpr std::uint32_t kRows = 4;
    constexpr std::uint32_t kFeatures = 16;
    std::vector<shelf::bf16_t> own(kRows * kFeatures);
    std::vector<shelf::bf16_t> peer(kRows * kFeatures);
    std::vector<shelf::bf16_t> residual(kRows * kFeatures);
    for (std::uint32_t i = 0; i < kRows * kFeatures; ++i) {
        own[i] = to_bf16(static_cast<float>(i) * 0.25f);
        peer[i] = to_bf16(static_cast<float>(i) * 0.5f);
        residual[i] = to_bf16(static_cast<float>(i) * 0.125f);
    }

    shelf::bf16_t* d_own = alloc<shelf::bf16_t>(own.size());
    shelf::bf16_t* d_peer = alloc<shelf::bf16_t>(peer.size());
    shelf::bf16_t* d_residual = alloc<shelf::bf16_t>(residual.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(own.size());
    void** d_peers = alloc<void*>(1);
    upload(d_own, own);
    upload(d_peer, peer);
    upload(d_residual, residual);
    std::vector<void*> peers{static_cast<void*>(d_peer)};
    upload(d_peers, peers);

    shelf::kernel::TpSumResidualArgs args;
    args.out = d_out;
    args.own = d_own;
    args.peers = d_peers;
    args.peer_count = 1;
    args.residual = d_residual;
    args.rows = kRows;
    args.features = kFeatures;
    args.combine_stride = kFeatures;
    args.residual_stride = kFeatures;
    args.output_stride = kFeatures;
    check(shelf::kernel::launch_tp_sum_residual_bf16(args, nullptr) == hipSuccess,
          "residual launch");
    check(hipDeviceSynchronize() == hipSuccess, "residual sync");

    std::vector<shelf::bf16_t> out(own.size());
    download(out.data(), d_out, out.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (std::uint32_t i = 0; i < kRows * kFeatures; ++i) {
        const float want = from_bf16(own[i]) + from_bf16(peer[i]) + from_bf16(residual[i]);
        const float error = std::fabs(from_bf16(out[i]) - want);
        max_abs = std::fmax(max_abs, error);
        max_rel = std::fmax(max_rel, error / std::fmax(1.0f, std::fabs(want)));
    }
    check(max_abs <= 0.02f || max_rel <= 0.02f, "residual matches the CPU reference");
    std::printf("residual max_abs=%g max_rel=%g\n", max_abs, max_rel);

    (void)hipFree(d_own);
    (void)hipFree(d_peer);
    (void)hipFree(d_residual);
    (void)hipFree(d_out);
    (void)hipFree(d_peers);
}

void test_hyper_apply() {
    constexpr std::uint32_t kRows = 4;
    constexpr std::uint32_t kHidden = 16;
    constexpr std::uint32_t kHc = 2;
    constexpr std::uint32_t kWidth = kHc * kHidden;
    std::vector<shelf::bf16_t> own(kRows * kHidden);
    std::vector<shelf::bf16_t> peer(kRows * kHidden);
    std::vector<shelf::bf16_t> raw(kRows * kWidth);
    std::vector<shelf::bf16_t> injection(kRows * kHc);
    for (std::uint32_t i = 0; i < kRows * kHidden; ++i) {
        own[i] = to_bf16(static_cast<float>(i) * 0.25f);
        peer[i] = to_bf16(static_cast<float>(i) * 0.5f);
    }
    for (std::uint32_t i = 0; i < kRows * kWidth; ++i) {
        raw[i] = to_bf16(static_cast<float>(i) * 0.125f);
    }
    for (std::uint32_t i = 0; i < kRows * kHc; ++i) {
        injection[i] = to_bf16(0.5f + 0.25f * static_cast<float>(i % kHc));
    }

    shelf::bf16_t* d_own = alloc<shelf::bf16_t>(own.size());
    shelf::bf16_t* d_peer = alloc<shelf::bf16_t>(peer.size());
    shelf::bf16_t* d_raw = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_injection = alloc<shelf::bf16_t>(injection.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(raw.size());
    void** d_peers = alloc<void*>(1);
    upload(d_own, own);
    upload(d_peer, peer);
    upload(d_raw, raw);
    upload(d_injection, injection);
    std::vector<void*> peers{static_cast<void*>(d_peer)};
    upload(d_peers, peers);

    shelf::kernel::TpSumHyperApplyArgs args;
    args.out = d_out;
    args.own = d_own;
    args.peers = d_peers;
    args.peer_count = 1;
    args.raw = d_raw;
    args.injection = d_injection;
    args.rows = kRows;
    args.hidden = kHidden;
    args.hc = kHc;
    args.combine_stride = kHidden;
    args.raw_stride = kWidth;
    args.injection_stride = kHc;
    args.output_stride = kWidth;
    check(shelf::kernel::launch_tp_sum_hyper_apply_bf16(args, nullptr) == hipSuccess,
          "hyper apply launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper apply sync");

    std::vector<shelf::bf16_t> out(raw.size());
    download(out.data(), d_out, out.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t h = 0; h < kHc; ++h) {
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                const float y = from_bf16(own[r * kHidden + i]) +
                                from_bf16(peer[r * kHidden + i]);
                const float want = from_bf16(raw[r * kWidth + h * kHidden + i]) +
                                   y * from_bf16(injection[r * kHc + h]);
                const float error =
                    std::fabs(from_bf16(out[r * kWidth + h * kHidden + i]) - want);
                max_abs = std::fmax(max_abs, error);
                max_rel = std::fmax(max_rel, error / std::fmax(1.0f, std::fabs(want)));
            }
        }
    }
    check(max_abs <= 0.02f || max_rel <= 0.02f, "hyper apply matches the CPU reference");
    std::printf("hyper apply max_abs=%g max_rel=%g\n", max_abs, max_rel);

    (void)hipFree(d_own);
    (void)hipFree(d_peer);
    (void)hipFree(d_raw);
    (void)hipFree(d_injection);
    (void)hipFree(d_out);
    (void)hipFree(d_peers);
}

void test_hyper_apply_rmsnorm(std::uint32_t peer_count, std::uint32_t kHidden) {
    constexpr std::uint32_t kRows = 4;
    constexpr std::uint32_t kHc = 4;
    const std::uint32_t kWidth = kHc * kHidden;
    constexpr float kEps = 1e-6f;

    std::vector<shelf::bf16_t> own(kRows * kHidden);
    std::vector<std::vector<shelf::bf16_t>> peers_h(peer_count, std::vector<shelf::bf16_t>(kRows * kHidden));
    std::vector<shelf::bf16_t> raw(kRows * kWidth);
    std::vector<shelf::bf16_t> injection(kRows * kHc);
    std::vector<shelf::bf16_t> weight(kWidth);

    for (std::uint32_t i = 0; i < kRows * kHidden; ++i) {
        own[i] = to_bf16(std::sin(static_cast<float>(i) * 0.013f) * 0.5f);
        for (std::uint32_t p = 0; p < peer_count; ++p) {
            peers_h[p][i] = to_bf16(std::cos(static_cast<float>(i + p * 31u) * 0.017f) * 0.35f);
        }
    }
    for (std::uint32_t i = 0; i < kRows * kWidth; ++i) {
        raw[i] = to_bf16(std::sin(static_cast<float>(i) * 0.007f) * 1.25f);
    }
    for (std::uint32_t i = 0; i < kRows * kHc; ++i) {
        injection[i] = to_bf16(0.4f + 0.15f * static_cast<float>(i % kHc));
    }
    for (std::uint32_t i = 0; i < kWidth; ++i) {
        weight[i] = to_bf16(0.05f * std::sin(static_cast<float>(i) * 0.011f));
    }

    shelf::bf16_t* d_own = alloc<shelf::bf16_t>(own.size());
    std::vector<shelf::bf16_t*> d_peer_bufs(peer_count, nullptr);
    std::vector<void*> peer_ptrs(peer_count, nullptr);
    for (std::uint32_t p = 0; p < peer_count; ++p) {
        d_peer_bufs[p] = alloc<shelf::bf16_t>(peers_h[p].size());
        upload(d_peer_bufs[p], peers_h[p]);
        peer_ptrs[p] = d_peer_bufs[p];
    }
    void** d_peers = alloc<void*>(peer_count);
    shelf::bf16_t* d_raw = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_injection = alloc<shelf::bf16_t>(injection.size());
    shelf::bf16_t* d_weight = alloc<shelf::bf16_t>(weight.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_norm_out = alloc<shelf::bf16_t>(raw.size());

    upload(d_own, own);
    upload(d_peers, peer_ptrs);
    upload(d_raw, raw);
    upload(d_injection, injection);
    upload(d_weight, weight);

    shelf::kernel::TpSumHyperApplyRmsNormArgs args{};
    args.out = d_out;
    args.norm_out = d_norm_out;
    args.own = d_own;
    args.peers = d_peers;
    args.peer_count = peer_count;
    args.raw = d_raw;
    args.injection = d_injection;
    args.norm_weight = d_weight;
    args.rows = kRows;
    args.hidden = kHidden;
    args.hc = kHc;
    args.combine_stride = kHidden;
    args.raw_stride = kWidth;
    args.injection_stride = kHc;
    args.output_stride = kWidth;
    args.norm_output_stride = kWidth;
    args.eps = kEps;

    check(shelf::kernel::launch_tp_sum_hyper_apply_rmsnorm_bf16(args, nullptr) == hipSuccess,
          "hyper apply rmsnorm launch");
    check(hipDeviceSynchronize() == hipSuccess, "hyper apply rmsnorm sync");

    std::vector<shelf::bf16_t> out(raw.size());
    std::vector<shelf::bf16_t> norm_out(raw.size());
    download(out.data(), d_out, out.size());
    download(norm_out.data(), d_norm_out, norm_out.size());

    float max_apply = 0.0f;
    float max_norm = 0.0f;
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t h = 0; h < kHc; ++h) {
            std::vector<float> applied(kHidden);
            double ss = 0.0;
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                float y = from_bf16(own[r * kHidden + i]);
                for (std::uint32_t p = 0; p < peer_count; ++p) y += from_bf16(peers_h[p][r * kHidden + i]);
                const float app = from_bf16(raw[r * kWidth + h * kHidden + i]) +
                                  y * from_bf16(injection[r * kHc + h]);
                const float app_bf = from_bf16(to_bf16(app));
                applied[i] = app_bf;
                ss += static_cast<double>(app_bf) * static_cast<double>(app_bf);
                max_apply = std::fmax(max_apply, std::fabs(from_bf16(out[r * kWidth + h * kHidden + i]) - app_bf));
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(kHidden) + static_cast<double>(kEps)));
            for (std::uint32_t i = 0; i < kHidden; ++i) {
                const float want = applied[i] * inv * (1.0f + from_bf16(weight[h * kHidden + i]));
                max_norm = std::fmax(max_norm, std::fabs(from_bf16(norm_out[r * kWidth + h * kHidden + i]) - want));
            }
        }
    }
    check(max_apply <= 0.02f, "hyper apply rmsnorm apply output matches CPU reference");
    check(max_norm <= 0.03f, "hyper apply rmsnorm norm output matches CPU reference");
    std::printf("hyper apply rmsnorm (peers=%u) max_apply=%g max_norm=%g\n",
                peer_count, max_apply, max_norm);

    shelf::bf16_t* d_ref_out = alloc<shelf::bf16_t>(raw.size());
    shelf::kernel::TpSumHyperApplyArgs ref_args{};
    ref_args.out = d_ref_out;
    ref_args.own = d_own;
    ref_args.peers = d_peers;
    ref_args.peer_count = peer_count;
    ref_args.self_rank = args.self_rank;
    ref_args.raw = d_raw;
    ref_args.injection = d_injection;
    ref_args.rows = kRows;
    ref_args.hidden = kHidden;
    ref_args.hc = kHc;
    ref_args.combine_stride = kHidden;
    ref_args.raw_stride = kWidth;
    ref_args.injection_stride = kHc;
    ref_args.output_stride = kWidth;
    check(shelf::kernel::launch_tp_sum_hyper_apply_bf16(ref_args, nullptr) == hipSuccess,
          "ref hyper apply launch");
    check(hipDeviceSynchronize() == hipSuccess, "ref sync");
    std::vector<shelf::bf16_t> ref_out(raw.size());
    download(ref_out.data(), d_ref_out, ref_out.size());
    std::size_t bit_diff_apply = 0u;
    for (std::size_t i = 0u; i < raw.size(); ++i) {
        if (out[i].data != ref_out[i].data) ++bit_diff_apply;
    }
    check(bit_diff_apply == 0u,
          "hyper apply rmsnorm apply output is bit-exact with unfused hyper apply");
    std::printf("hyper apply rmsnorm bit_diff apply=%zu\n", bit_diff_apply);

    using namespace shelf::kernel;
    check(launch_rmsnorm(d_ref_out, RmsNormDataType::BF16, d_weight, RmsNormDataType::BF16,
                         RmsNormWeightLayout::PER_FEATURE, RmsNormWeightMode::ONE_PLUS,
                         d_norm_out, RmsNormDataType::BF16, kRows, kWidth, kHidden,
                         kWidth, kWidth, kEps, nullptr) == hipSuccess, "reference RMSNorm");
    download(ref_out.data(), d_norm_out, ref_out.size());
    for (std::size_t i = 0; i < ref_out.size(); ++i) {
        if (ref_out[i].data != norm_out[i].data) {
            check(false, "norm output matches standalone RMSNorm bit for bit");
            break;
        }
    }

    constexpr std::uint32_t kSplitRow = kRows / 2u;
    std::vector<float> part_lo_f32(kSplitRow * kHidden);
    std::vector<float> part_hi_f32((kRows - kSplitRow) * kHidden);
    for (std::uint32_t r = 0; r < kRows; ++r) {
        for (std::uint32_t i = 0; i < kHidden; ++i) {
            float y = from_bf16(own[r * kHidden + i]);
            for (std::uint32_t p = 0; p < peer_count; ++p) y += from_bf16(peers_h[p][r * kHidden + i]);
            if (r < kSplitRow) part_lo_f32[r * kHidden + i] = y;
            else part_hi_f32[(r - kSplitRow) * kHidden + i] = y;
        }
    }
    float* d_part0 = alloc<float>(part_lo_f32.size());
    float* d_part1 = alloc<float>(part_hi_f32.size());
    upload(d_part0, part_lo_f32);
    upload(d_part1, part_hi_f32);

    shelf::kernel::TpSplitHyperApplyArgs sargs{};
    sargs.out = d_out;
    sargs.norm_out = d_norm_out;
    sargs.src_lo = d_part0;
    sargs.src_hi = d_part1;
    sargs.split_row = kSplitRow;
    sargs.raw = d_raw;
    sargs.injection = d_injection;
    sargs.norm_weight = d_weight;
    sargs.rows = kRows;
    sargs.hidden = kHidden;
    sargs.hc = kHc;
    sargs.lo_stride = kHidden;
    sargs.hi_stride = kHidden;
    sargs.raw_stride = kWidth;
    sargs.injection_stride = kHc;
    sargs.output_stride = kWidth;
    sargs.norm_output_stride = kWidth;
    sargs.eps = kEps;
    sargs.with_rmsnorm = true;
    sargs.src_is_f32 = true;

    check(shelf::kernel::launch_tp_split_hyper_apply_bf16(sargs, nullptr) == hipSuccess,
          "split hyper apply rmsnorm f32 launch");
    check(hipDeviceSynchronize() == hipSuccess, "split hyper apply rmsnorm f32 sync");
    std::vector<shelf::bf16_t> sout(raw.size());
    std::vector<shelf::bf16_t> snorm(raw.size());
    download(sout.data(), d_out, sout.size());
    download(snorm.data(), d_norm_out, snorm.size());
    std::size_t sbit_apply = 0u;
    std::size_t sbit_norm = 0u;
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (sout[i].data != out[i].data) ++sbit_apply;
        if (snorm[i].data != norm_out[i].data) ++sbit_norm;
    }
    check(sbit_apply == 0u && sbit_norm == 0u,
          "split hyper apply rmsnorm f32 is bit-exact with direct fused combine");
    std::printf("split hyper apply rmsnorm f32 bit_diff apply=%zu norm=%zu\n",
                sbit_apply, sbit_norm);

    (void)hipFree(d_ref_out);
    (void)hipFree(d_part0);
    (void)hipFree(d_part1);
    (void)hipFree(d_own);
    for (auto* p : d_peer_bufs) (void)hipFree(p);
    (void)hipFree(d_peers);
    (void)hipFree(d_raw);
    (void)hipFree(d_injection);
    (void)hipFree(d_weight);
    (void)hipFree(d_out);
    (void)hipFree(d_norm_out);
}

void test_tp4_oneshot(std::uint32_t kRanks, std::uint32_t kRows) {
    constexpr std::uint32_t kHidden = 2560u;
    constexpr std::uint32_t kHc = 4u;
    constexpr std::uint32_t kWidth = kHc * kHidden;
    constexpr std::uint32_t kTopK = 10u;
    const std::uint32_t kGroupedRows = kRows * kTopK;
    constexpr std::uint32_t kRowStrideU4 = 512u;
    constexpr std::uint32_t kRankStrideU4 = 64u * kRowStrideU4;
    const std::uint32_t kSlotStrideU4 = kRanks * kRankStrideU4;
    const std::size_t kInboxBytes = 4ull * kSlotStrideU4 * sizeof(uint4);
    const std::size_t kFlagsWords = 64ull * 4ull * kRanks * 16ull;
    constexpr float kEps = 1e-6f;

    std::vector<std::vector<shelf::bf16_t>> rank_vals(kRanks, std::vector<shelf::bf16_t>(kRows * kHidden));
    std::vector<shelf::bf16_t> expert_out(kGroupedRows * kHidden);
    std::vector<float> sel_weight(kRows * kTopK);
    std::vector<int32_t> slot_row_of(kRows * kTopK);
    std::vector<shelf::bf16_t> shared_out(kRows * kHidden);
    std::vector<float> shared_gate_logit(kRows);
    std::vector<shelf::bf16_t> raw(kRows * kWidth);
    std::vector<shelf::bf16_t> injection(kRows * kHc);
    std::vector<shelf::bf16_t> weight(kWidth);

    for (std::uint32_t r = 0u; r < kRows; ++r) {
        shared_gate_logit[r] = -0.3f + 0.4f * static_cast<float>(r);
        for (std::uint32_t k = 0u; k < kTopK; ++k) {
            const std::uint32_t gr = (kTopK - 1u - k) * kRows + r;
            slot_row_of[r * kTopK + k] = static_cast<int32_t>(gr);
            sel_weight[r * kTopK + k] = 0.05f + 0.015f * static_cast<float>(k);
        }
        for (std::uint32_t h = 0u; h < kHc; ++h) {
            injection[r * kHc + h] = to_bf16(0.25f + 0.125f * static_cast<float>(h));
        }
        for (std::uint32_t i = 0u; i < kHidden; ++i) {
            shared_out[r * kHidden + i] = to_bf16(std::sin(0.013f * static_cast<float>(r * 17u + i)) * 0.4f);
            for (std::uint32_t rk = 0u; rk < kRanks; ++rk) {
                rank_vals[rk][r * kHidden + i] =
                    to_bf16(std::cos(0.011f * static_cast<float>(rk * 29u + r * 7u + i)) * 0.25f);
            }
        }
        for (std::uint32_t i = 0u; i < kWidth; ++i) {
            const float scale = r == kRows - 1u ? 1e22f : 0.6f;
            raw[r * kWidth + i] = to_bf16(std::sin(0.007f * static_cast<float>(r * 19u + i)) * scale);
        }
    }
    for (std::uint32_t gr = 0u; gr < kGroupedRows; ++gr) {
        for (std::uint32_t i = 0u; i < kHidden; ++i) {
            expert_out[gr * kHidden + i] = to_bf16(std::cos(0.019f * static_cast<float>(gr * 5u + i)) * 0.3f);
        }
    }
    for (std::uint32_t i = 0u; i < kWidth; ++i) {
        weight[i] = to_bf16(0.1f * std::sin(0.009f * static_cast<float>(i)));
    }

    for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float sg = 1.0f / (1.0f + std::exp(-shared_gate_logit[r]));
        for (std::uint32_t i = 0u; i < kHidden; ++i) {
            float acc = 0.0f;
            for (std::uint32_t k = 0u; k < kTopK; ++k) {
                const int32_t gr = slot_row_of[r * kTopK + k];
                acc += sel_weight[r * kTopK + k] * from_bf16(expert_out[static_cast<std::size_t>(gr) * kHidden + i]);
            }
            acc += sg * from_bf16(shared_out[r * kHidden + i]);
            rank_vals[0][r * kHidden + i] = to_bf16(acc);
        }
    }

    void* d_my_inbox = nullptr;
    void* d_peer_inbox = nullptr;
    uint32_t* d_my_flags = nullptr;
    uint32_t* d_peer_flags = nullptr;
    uint32_t* d_seq = nullptr;
    check(hipExtMallocWithFlags(&d_my_inbox, kInboxBytes, hipDeviceMallocFinegrained) == hipSuccess,
          "oneshot alloc my_inbox");
    check(hipExtMallocWithFlags(&d_peer_inbox, kInboxBytes, hipDeviceMallocFinegrained) == hipSuccess,
          "oneshot alloc peer_inbox");
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_my_flags), kFlagsWords * sizeof(uint32_t),
                                hipDeviceMallocFinegrained) == hipSuccess,
          "oneshot alloc my_flags");
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_peer_flags), kFlagsWords * sizeof(uint32_t),
                                hipDeviceMallocFinegrained) == hipSuccess,
          "oneshot alloc peer_flags");
    check(hipExtMallocWithFlags(reinterpret_cast<void**>(&d_seq), 64u * sizeof(uint32_t),
                                hipDeviceMallocFinegrained) == hipSuccess,
          "oneshot alloc seq");
    check(hipMemset(d_my_inbox, 0, kInboxBytes) == hipSuccess, "oneshot zero my_inbox");
    check(hipMemset(d_peer_inbox, 0, kInboxBytes) == hipSuccess, "oneshot zero peer_inbox");
    check(hipMemset(d_my_flags, 0, kFlagsWords * sizeof(uint32_t)) == hipSuccess, "oneshot zero my_flags");
    check(hipMemset(d_peer_flags, 0, kFlagsWords * sizeof(uint32_t)) == hipSuccess, "oneshot zero peer_flags");
    constexpr uint32_t initial_seq = UINT32_MAX - 3u;
    upload(d_seq, std::vector<uint32_t>(64u, initial_seq));

    shelf::bf16_t* d_expert = alloc<shelf::bf16_t>(expert_out.size());
    float* d_sel_w = alloc<float>(sel_weight.size());
    int32_t* d_slot_row = alloc<int32_t>(slot_row_of.size());
    shelf::bf16_t* d_shared = alloc<shelf::bf16_t>(shared_out.size());
    float* d_gate = alloc<float>(shared_gate_logit.size());
    shelf::bf16_t* d_raw = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_inj = alloc<shelf::bf16_t>(injection.size());
    shelf::bf16_t* d_weight = alloc<shelf::bf16_t>(weight.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_norm_out = alloc<shelf::bf16_t>(raw.size());
    upload(d_expert, expert_out);
    upload(d_sel_w, sel_weight);
    upload(d_slot_row, slot_row_of);
    upload(d_shared, shared_out);
    upload(d_gate, shared_gate_logit);
    upload(d_raw, raw);
    upload(d_inj, injection);
    upload(d_weight, weight);

    std::vector<uint16_t> h_inbox(kInboxBytes / sizeof(uint16_t), 0u);
    for (std::uint32_t slot = 0u; slot < 4u; ++slot) {
        for (std::uint32_t rk = 1u; rk < kRanks; ++rk) {
            for (std::uint32_t r = 0u; r < kRows; ++r) {
                const std::size_t dst_bf16 =
                    (static_cast<std::size_t>(slot) * kSlotStrideU4 +
                     static_cast<std::size_t>(rk) * kRankStrideU4 +
                     static_cast<std::size_t>(r) * kRowStrideU4) * 8u;
                for (std::uint32_t i = 0u; i < kHidden; ++i) {
                    h_inbox[dst_bf16 + i] = rank_vals[rk][r * kHidden + i].data;
                }
            }
        }
    }
    check(hipMemcpy(d_my_inbox, h_inbox.data(), kInboxBytes, hipMemcpyHostToDevice) == hipSuccess,
          "oneshot upload inbox");

    shelf::kernel::Tp4OneShotArgs args{};
    args.self_rank = 0u;
    args.rank_count = kRanks;
    args.mode = shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm;
    args.has_moe_combine = true;
    args.moe_include_experts = true;
    args.moe_gate_sigmoid = true;
    args.moe_gate_bf16 = false;
    args.rows = kRows;
    args.hidden = kHidden;
    args.hc = kHc;
    args.own_stride = kHidden;
    args.raw_stride = kWidth;
    args.injection_stride = kHc;
    args.output_stride = kWidth;
    args.norm_output_stride = kWidth;
    args.inbox_slot_stride_u4 = kSlotStrideU4;
    args.inbox_rank_stride_u4 = kRankStrideU4;
    args.inbox_row_stride_u4 = kRowStrideU4;
    args.moe_top_k = kTopK;
    args.moe_expert_row_stride = kHidden;
    args.moe_shared_row_stride = kHidden;
    args.moe_shared_gate_row_stride = 1u;
    args.eps = kEps;
    args.my_inbox = d_my_inbox;
    for (std::uint32_t p = 0u; p + 1u < kRanks; ++p) args.peer_inbox[p] = d_peer_inbox;
    args.my_flags = d_my_flags;
    for (std::uint32_t p = 0u; p + 1u < kRanks; ++p) args.peer_flags[p] = d_peer_flags;
    args.my_seq = d_seq;
    args.raw = d_raw;
    args.injection = d_inj;
    args.out = d_out;
    args.norm_weight = d_weight;
    args.norm_out = d_norm_out;
    args.moe_expert_output = d_expert;
    args.moe_sel_weight = d_sel_w;
    args.moe_slot_row_of = d_slot_row;
    args.moe_shared_output = d_shared;
    args.moe_shared_gate_weight = d_gate;
    check(shelf::kernel::launch_tp4_oneshot_ar_bf16(args, nullptr) == hipErrorInvalidValue,
          "oneshot rejects missing abort watch");
    auto* d_abort = alloc<uint32_t>(1u);
    check(hipMemset(d_abort, 0, sizeof(uint32_t)) == hipSuccess, "oneshot clear abort");
    args.aborted = d_abort;
    auto oversized = args;
    oversized.rows = 65u;
    check(shelf::kernel::launch_tp4_oneshot_ar_bf16(oversized, nullptr) == hipErrorInvalidValue,
          "oneshot rejects rows above ring capacity");

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "oneshot stream create");
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess,
          "oneshot graph begin");
    check(shelf::kernel::launch_tp4_oneshot_ar_bf16(args, stream) == hipSuccess,
          "oneshot graph launch");
    check(hipStreamEndCapture(stream, &graph) == hipSuccess && graph != nullptr,
          "oneshot graph end");
    std::size_t captured_nodes = 0u;
    check(hipGraphGetNodes(graph, nullptr, &captured_nodes) == hipSuccess && captured_nodes == 1u,
          "oneshot hyper_apply_rmsnorm fuses into single graph node");
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess && exec != nullptr,
          "oneshot graph instantiate");
    (void)hipGraphDestroy(graph);

    std::vector<uint32_t> h_flags(kFlagsWords, 0u);
    for (std::uint32_t i = 1u; i <= 9u; ++i) {
        const uint32_t seq = initial_seq + i;
        const std::uint32_t slot = seq & 3u;
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            for (std::uint32_t rk = 1u; rk < kRanks; ++rk) {
                h_flags[((r * 4u + slot) * kRanks + rk) * 16u] = seq;
            }
        }
        check(hipMemcpy(d_my_flags, h_flags.data(), kFlagsWords * sizeof(uint32_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "oneshot update peer flags");
        check(hipGraphLaunch(exec, stream) == hipSuccess, "oneshot graph replay");
        check(hipStreamSynchronize(stream) == hipSuccess, "oneshot graph sync");
    }

    std::vector<shelf::bf16_t> out(raw.size());
    std::vector<shelf::bf16_t> norm_out(raw.size());
    download(out.data(), d_out, out.size());
    download(norm_out.data(), d_norm_out, norm_out.size());
    float max_apply = 0.0f;
    float max_norm = 0.0f;
    for (std::uint32_t r = 0u; r < kRows; ++r) {
        for (std::uint32_t h = 0u; h < kHc; ++h) {
            std::vector<float> applied(kHidden);
            double ss = 0.0;
            for (std::uint32_t i = 0u; i < kHidden; ++i) {
                float y = 0.0f;
                for (std::uint32_t rk = 0u; rk < kRanks; ++rk) y += from_bf16(rank_vals[rk][r * kHidden + i]);
                const float app = from_bf16(raw[r * kWidth + h * kHidden + i]) +
                                  y * from_bf16(injection[r * kHc + h]);
                const float app_bf = from_bf16(to_bf16(app));
                applied[i] = app_bf;
                ss += static_cast<double>(app_bf) * static_cast<double>(app_bf);
                max_apply = std::fmax(max_apply, std::fabs(from_bf16(out[r * kWidth + h * kHidden + i]) - app_bf));
            }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(kHidden) + static_cast<double>(kEps)));
            for (std::uint32_t i = 0u; i < kHidden; ++i) {
                const float want = applied[i] * inv * (1.0f + from_bf16(weight[h * kHidden + i]));
                max_norm = std::fmax(max_norm, std::fabs(from_bf16(norm_out[r * kWidth + h * kHidden + i]) - want));
            }
        }
    }
    if (kRanks == 2u || kRows > 16u) {
        void** peers = alloc<void*>(1u);
        upload(peers, std::vector<void*>{d_shared});
        check(hipMemset(d_inj, 0, injection.size() * sizeof(shelf::bf16_t)) == hipSuccess,
              "zero injection for normalization reference");
        shelf::kernel::TpSumHyperApplyRmsNormArgs reference{};
        reference.out = d_raw;
        reference.norm_out = d_norm_out;
        reference.own = d_shared;
        reference.peers = peers;
        reference.peer_count = 1u;
        reference.raw = d_out;
        reference.injection = d_inj;
        reference.norm_weight = d_weight;
        reference.rows = kRows;
        reference.hidden = kHidden;
        reference.hc = kHc;
        reference.combine_stride = kHidden;
        reference.raw_stride = kWidth;
        reference.injection_stride = kHc;
        reference.output_stride = kWidth;
        reference.norm_output_stride = kWidth;
        reference.eps = kEps;
        check(shelf::kernel::launch_tp_sum_hyper_apply_rmsnorm_bf16(reference, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess, "normalization reference launch");
        std::vector<shelf::bf16_t> expected(norm_out.size());
        download(expected.data(), d_norm_out, expected.size());
        float max_ref_diff = 0.0f;
        for (std::size_t idx = 0u; idx < expected.size(); ++idx) {
            const float diff = std::fabs(from_bf16(expected[idx]) - from_bf16(norm_out[idx]));
            if (!std::isfinite(diff)) {
                max_ref_diff = INFINITY;
                break;
            }
            max_ref_diff = std::max(max_ref_diff, diff);
        }
        check(max_ref_diff <= 0.02f, "oneshot fused normalization matches reference");
        (void)hipFree(peers);
    }
    check(max_apply <= 0.02f, "tp4 oneshot moe+hyper_apply matches CPU reference");
    check(max_norm <= 0.03f, "tp4 oneshot moe+hyper_apply+rmsnorm matches CPU reference");
    std::printf("tp4 oneshot moe+hyper_apply+rmsnorm max_apply=%g max_norm=%g\n",
                max_apply, max_norm);

    (void)hipGraphExecDestroy(exec);
    (void)hipStreamDestroy(stream);
    (void)hipFree(d_my_inbox);
    (void)hipFree(d_peer_inbox);
    (void)hipFree(d_my_flags);
    (void)hipFree(d_peer_flags);
    (void)hipFree(d_abort);
    (void)hipFree(d_seq);
    (void)hipFree(d_expert);
    (void)hipFree(d_sel_w);
    (void)hipFree(d_slot_row);
    (void)hipFree(d_shared);
    (void)hipFree(d_gate);
    (void)hipFree(d_raw);
    (void)hipFree(d_inj);
    (void)hipFree(d_weight);
    (void)hipFree(d_out);
    (void)hipFree(d_norm_out);
}

void test_quad_combine(std::uint32_t kRows, std::uint32_t kHidden) {
    constexpr std::uint32_t kHc = 4;
    const std::uint32_t kWidth = kHc * kHidden;
    const std::uint32_t bounds[]{0u, kRows / 4u, kRows / 2u, 3u * kRows / 4u, kRows};
    constexpr float kEps = 1e-6f;

    std::vector<float> f32_q[4];
    std::vector<shelf::bf16_t> bf16_q[4];
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const auto count = std::max(1u, (bounds[q + 1u] - bounds[q]) * kHidden);
        f32_q[q].resize(count);
        bf16_q[q].resize(count);
        for (std::uint32_t i = 0u; i < count; ++i) {
            const float v = static_cast<float>(((i * (13u + q * 7u) + q * 29u) % 997u)) * (1.0f / 256.0f) - 2.0f;
            f32_q[q][i] = v;
            bf16_q[q][i] = to_bf16(v);
        }
    }
    std::vector<shelf::bf16_t> raw(kRows * kWidth);
    std::vector<shelf::bf16_t> injection(kRows * kHc);
    std::vector<shelf::bf16_t> weight(kWidth);
    for (std::uint32_t i = 0u; i < raw.size(); ++i)
        raw[i] = to_bf16(static_cast<float>((i * 23u) % 509u) * (1.0f / 256.0f) - 1.0f);
    raw[0] = to_bf16(0x1p70f);
    for (std::uint32_t i = 0u; i < injection.size(); ++i)
        injection[i] = to_bf16(0.25f + 0.1f * static_cast<float>(i % kHc));
    for (std::uint32_t i = 0u; i < weight.size(); ++i)
        weight[i] = to_bf16(0.05f * static_cast<float>(static_cast<int>(i % 17u) - 8));

    float* d_f32[4]{};
    shelf::bf16_t* d_bf16[4]{};
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        d_f32[q] = alloc<float>(f32_q[q].size());
        d_bf16[q] = alloc<shelf::bf16_t>(bf16_q[q].size());
        upload(d_f32[q], f32_q[q]);
        upload(d_bf16[q], bf16_q[q]);
    }
    shelf::bf16_t* d_raw = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_inj = alloc<shelf::bf16_t>(injection.size());
    shelf::bf16_t* d_w = alloc<shelf::bf16_t>(weight.size());
    shelf::bf16_t* d_out = alloc<shelf::bf16_t>(raw.size());
    shelf::bf16_t* d_nout = alloc<shelf::bf16_t>(raw.size());
    upload(d_raw, raw);
    upload(d_inj, injection);
    upload(d_w, weight);

    for (bool src_f32 : {true, false}) {
        shelf::kernel::TpQuadResidualArgs rargs{};
        rargs.out = d_out;
        rargs.residual = d_raw;
        for (std::uint32_t q = 0u; q < 4u; ++q) {
            rargs.src_q[q] = src_f32 ? static_cast<const void*>(d_f32[q]) : static_cast<const void*>(d_bf16[q]);
            rargs.q_bounds[q] = bounds[q];
        }
        rargs.rows = kRows;
        rargs.features = kHidden;
        rargs.src_stride = kHidden;
        rargs.residual_stride = kHidden;
        rargs.output_stride = kHidden;
        rargs.src_is_f32 = src_f32;
        check(shelf::kernel::launch_tp_quad_residual_bf16(rargs, nullptr) == hipSuccess,
              "quad residual launch");
        check(hipDeviceSynchronize() == hipSuccess, "quad residual sync");
        auto invalid = rargs;
        invalid.output_stride = kHidden - 1u;
        check(shelf::kernel::launch_tp_quad_residual_bf16(invalid, nullptr) == hipErrorInvalidValue,
              "quad residual rejects short stride");
        std::vector<shelf::bf16_t> out(kRows * kHidden);
        download(out.data(), d_out, out.size());
        std::uint32_t bad = 0u;
        for (std::uint32_t r = 0u; r < kRows; ++r) {
            const std::uint32_t q = static_cast<std::uint32_t>((r >= bounds[1]) + (r >= bounds[2]) + (r >= bounds[3]));
            const std::uint32_t qr = r - bounds[q];
            for (std::uint32_t c = 0u; c < kHidden; ++c) {
                const float y = src_f32 ? f32_q[q][qr * kHidden + c] : from_bf16(bf16_q[q][qr * kHidden + c]);
                const shelf::bf16_t want = to_bf16(from_bf16(raw[r * kHidden + c]) + y);
                if (out[r * kHidden + c].data != want.data) ++bad;
            }
        }
        check(bad == 0u, "quad residual matches CPU bit-exact");

        for (bool with_norm : {false, true}) {
            shelf::kernel::TpQuadHyperApplyArgs hargs{};
            hargs.out = d_out;
            hargs.norm_out = with_norm ? d_nout : nullptr;
            hargs.raw = d_raw;
            hargs.injection = d_inj;
            hargs.norm_weight = with_norm ? d_w : nullptr;
            for (std::uint32_t q = 0u; q < 4u; ++q) {
                hargs.src_q[q] = src_f32 ? static_cast<const void*>(d_f32[q]) : static_cast<const void*>(d_bf16[q]);
                hargs.q_bounds[q] = bounds[q];
            }
            hargs.rows = kRows;
            hargs.hidden = kHidden;
            hargs.hc = kHc;
            hargs.src_stride = kHidden;
            hargs.raw_stride = kWidth;
            hargs.injection_stride = kHc;
            hargs.output_stride = kWidth;
            hargs.norm_output_stride = kWidth;
            hargs.eps = kEps;
            hargs.with_rmsnorm = with_norm;
            hargs.src_is_f32 = src_f32;
            check(shelf::kernel::launch_tp_quad_hyper_apply_bf16(hargs, nullptr) == hipSuccess,
                  "quad hyper apply launch");
            check(hipDeviceSynchronize() == hipSuccess, "quad hyper apply sync");
            std::vector<shelf::bf16_t> hout(raw.size());
            std::vector<shelf::bf16_t> nout(raw.size());
            download(hout.data(), d_out, hout.size());
            if (with_norm) download(nout.data(), d_nout, nout.size());
            std::uint32_t hbad = 0u;
            float max_norm = 0.0f;
            for (std::uint32_t r = 0u; r < kRows; ++r) {
                const std::uint32_t q = static_cast<std::uint32_t>((r >= bounds[1]) + (r >= bounds[2]) + (r >= bounds[3]));
                const std::uint32_t qr = r - bounds[q];
                for (std::uint32_t h = 0u; h < kHc; ++h) {
                    const float inj = from_bf16(injection[r * kHc + h]);
                    double ss = 0.0;
                    std::vector<float> app(kHidden);
                    for (std::uint32_t c = 0u; c < kHidden; ++c) {
                        const float y = src_f32 ? f32_q[q][qr * kHidden + c] : from_bf16(bf16_q[q][qr * kHidden + c]);
                        const shelf::bf16_t want = to_bf16(from_bf16(raw[r * kWidth + h * kHidden + c]) + y * inj);
                        if (hout[r * kWidth + h * kHidden + c].data != want.data) ++hbad;
                        app[c] = from_bf16(want);
                        ss += static_cast<double>(app[c]) * static_cast<double>(app[c]);
                    }
                    if (with_norm) {
                        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(kHidden) + static_cast<double>(kEps)));
                        for (std::uint32_t c = 0u; c < kHidden; ++c) {
                            const float want_n = app[c] * inv * (1.0f + from_bf16(weight[h * kHidden + c]));
                            const float observed = from_bf16(nout[r * kWidth + h * kHidden + c]);
                            if (!std::isfinite(observed)) ++hbad;
                            max_norm = std::fmax(max_norm, std::fabs(observed - from_bf16(to_bf16(want_n))));
                        }
                    }
                }
            }
            check(hbad == 0u, "quad hyper apply matches CPU bit-exact");
            if (with_norm) check(max_norm <= 0.03f, "quad hyper apply rmsnorm matches CPU reference");
        }
    }

    for (std::uint32_t q = 0u; q < 4u; ++q) {
        (void)hipFree(d_f32[q]);
        (void)hipFree(d_bf16[q]);
    }
    (void)hipFree(d_raw);
    (void)hipFree(d_inj);
    (void)hipFree(d_w);
    (void)hipFree(d_out);
    (void)hipFree(d_nout);
}

}  // namespace

int main() {
    test_pair_moe();
    for (uint32_t top_k : {8u, 9u, 10u, 11u, 16u}) test_pair_moe_wide_topk(top_k);
    for (auto width : {8u, 512u, 1032u, 2560u, 4088u, 4096u, 4104u, 5120u})
        test_pair_intra_hyper_apply_rmsnorm_bit_exact(width == 2560u ? 129u : 16u, width);
    test_residual();
    test_hyper_apply();
    test_hyper_apply_rmsnorm(1u, 2560u);
    for (auto width : {255u, 2560u, 4096u, 5120u}) test_hyper_apply_rmsnorm(3u, width);
    for (auto ranks : {2u, 4u}) {
        for (auto rows : {1u, 16u, 17u, 31u, 32u, 33u, 64u}) test_tp4_oneshot(ranks, rows);
    }
    test_quad_combine(16u, 2560u);
    for (auto rows : {1u, 2u, 3u, 7u}) test_quad_combine(rows, 255u);
    std::printf(g_fail == 0 ? "PASS\n" : "FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
