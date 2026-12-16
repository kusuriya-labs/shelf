#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/hyper_connection.h>
#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/router.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace moe = shelf::kernel;

namespace {

constexpr uint32_t kRowTile = moe::kMxfp4GemmRowTile;
// Production feature width (Qwen3.6-35B-A3B hidden 2048). The combine kernel splits features
// over grid.y in kCombineThreads-sized blocks, so this width uses 16 blocks per row.
constexpr uint32_t kFeatures = 2048u;
constexpr uint32_t kExperts = 256u;
constexpr uint32_t kMaxRows = 64u;
constexpr uint32_t kMaxTopK = 8u;
constexpr uint32_t kMaxGroupCapacity = moe::moe_group_count_upper_bound(kMaxRows, kExperts,
                                                                        kMaxTopK);
constexpr uint32_t kMaxPlaneRows = kMaxGroupCapacity * kRowTile;

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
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
std::vector<T> d2h(const T* dev, std::size_t count) {
    std::vector<T> host(count);
    if (count == 0)
        return host;
    if (hipMemcpy(host.data(), dev, count * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess) {
        std::printf("FAIL d2h %zu\n", count);
        std::exit(1);
    }
    return host;
}

template <typename T>
void h2d(T* dev, const std::vector<T>& host) {
    if (host.empty())
        return;
    if (hipMemcpy(dev, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) {
        std::printf("FAIL h2d %zu\n", host.size());
        std::exit(1);
    }
}

float bf16_to_f32(shelf::bf16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value.data) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct Device {
    float* logits = nullptr;
    int32_t* sel_expert = nullptr;
    float* sel_weight = nullptr;
    uint32_t* tile_counts = nullptr;
    uint32_t* row_begin = nullptr;
    uint32_t* tile_base = nullptr;
    uint32_t* group_begin = nullptr;
    uint32_t* group_expert = nullptr;
    uint32_t* group_rows = nullptr;
    uint32_t* group_count = nullptr;
    int32_t* row_token = nullptr;
    int32_t* slot_row_of = nullptr;
    shelf::bf16_t* expert_out = nullptr;
    shelf::bf16_t* shared_out = nullptr;
    float* shared_gate = nullptr;
    shelf::bf16_t* out = nullptr;
};

struct Case {
    uint32_t rows = 1;
    uint32_t top_k = 2;
    bool shared = false;
    uint32_t group_capacity = 0;
    // The gate plane is a padded row-major value in the program workspace, so a row's gate
    // is not necessarily the next float. The kernel has to be told the stride.
    uint32_t gate_stride = 1u;
    std::vector<float> logits;
    std::vector<shelf::bf16_t> expert_payload;
    std::vector<shelf::bf16_t> shared_payload;
    std::vector<float> gate;
    std::vector<int32_t> slot_row_of;
    std::vector<float> sel_weight;
    std::vector<uint32_t> sel_expert;
};

Case make_case(uint32_t rows, uint32_t top_k, bool shared,
                 uint32_t gate_stride = 1u) {
    Case c;
    c.gate_stride = gate_stride;
    c.rows = rows;
    c.top_k = top_k;
    c.shared = shared;
    c.group_capacity = moe::moe_group_count_upper_bound(rows, kExperts, top_k);

    uint32_t s = 12345u + rows * 7u + top_k;
    auto rnd = [&s]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>((s >> 8) & 0xffffu) / 32768.0f - 4.0f;
    };
    c.logits.assign(static_cast<std::size_t>(rows) * kExperts, 0.0f);
    for (auto& v : c.logits)
        v = rnd();

    c.expert_payload.assign(static_cast<std::size_t>(kMaxPlaneRows) * kFeatures,
                            shelf::bf16_t{0});
    for (uint32_t row = 0; row < kMaxPlaneRows; ++row) {
        for (uint32_t f = 0; f < kFeatures; ++f) {
            const float value = rnd();
            c.expert_payload[static_cast<std::size_t>(row) * kFeatures + f] =
                shelf::bf16_t{shelf::f32_to_bf16_rne(value)};
        }
    }
    c.shared_payload.assign(static_cast<std::size_t>(kMaxRows) * kFeatures, shelf::bf16_t{0});
    for (auto& v : c.shared_payload)
        v = shelf::bf16_t{shelf::f32_to_bf16_rne(rnd())};
    // The kernel receives the gate already activated, so the fixture stores sigmoid
    // values directly and the reference uses the same numbers.
    c.gate.assign(static_cast<std::size_t>(kMaxRows) * c.gate_stride, 0.0f);
    for (uint32_t t = 0; t < kMaxRows; ++t)
        c.gate[static_cast<std::size_t>(t) * c.gate_stride] = 1.0f / (1.0f + std::exp(-rnd()));
    return c;
}

// The contract order: expert index ascending, which is group row ascending.
std::vector<shelf::bf16_t> reference_combine(const Case& c, bool expert_ascending) {
    std::vector<shelf::bf16_t> out(static_cast<std::size_t>(c.rows) * kFeatures, shelf::bf16_t{0});
    for (uint32_t t = 0; t < c.rows; ++t) {
        std::vector<std::pair<int32_t, float>> slots;
        for (uint32_t j = 0; j < c.top_k; ++j) {
            const std::size_t at = static_cast<std::size_t>(t) * c.top_k + j;
            slots.push_back({c.slot_row_of[at], c.sel_weight[at]});
        }
        if (expert_ascending)
            std::sort(slots.begin(), slots.end(),
                      [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
                          return a.first < b.first;
                      });
        else
            std::sort(slots.begin(), slots.end(),
                      [](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
                          return a.first > b.first;
                      });
        const float gate = c.gate[static_cast<std::size_t>(t) * c.gate_stride];
        for (uint32_t f = 0; f < kFeatures; ++f) {
            float acc = 0.0f;
            for (const auto& slot : slots)
                acc = std::fmaf(slot.second,
                                bf16_to_f32(c.expert_payload[static_cast<std::size_t>(slot.first) *
                                                                 kFeatures + f]),
                                acc);
            if (c.shared)
                acc = std::fmaf(gate,
                                bf16_to_f32(c.shared_payload[static_cast<std::size_t>(t) *
                                                                 kFeatures + f]),
                                acc);
            out[static_cast<std::size_t>(t) * kFeatures + f] =
                shelf::bf16_t{shelf::f32_to_bf16_rne(acc)};
        }
    }
    return out;
}

void run_case(const Case& spec, Device& d, hipStream_t stream) {
    Case c = spec;
    const std::string tag = "rows" + std::to_string(c.rows) + "/top" + std::to_string(c.top_k) +
                            (c.shared ? "/shared" : "");

    h2d(d.logits, c.logits);
    h2d(d.expert_out, c.expert_payload);
    h2d(d.shared_out, c.shared_payload);
    h2d(d.shared_gate, c.gate);
    if (hipMemset(d.tile_counts, 0,
                  kExperts * moe::moe_slot_tile_count(c.rows) * sizeof(uint32_t)) != hipSuccess)
        check(false, tag + ": counts memset");
    if (moe::launch_moe_router(d.logits, kExperts, d.sel_expert, d.sel_weight, d.tile_counts,
                               c.rows, kExperts, c.top_k, 0u, kExperts, nullptr,
                               stream) != hipSuccess)
        check(false, tag + ": router");
    if (moe::launch_moe_slot_scan(d.tile_counts, d.row_begin, d.tile_base, d.group_begin,
                                  d.group_expert, d.group_rows, d.group_count, d.row_token, c.rows,
                                  kExperts, c.top_k, stream) != hipSuccess)
        check(false, tag + ": scan");
    if (moe::launch_moe_slot_scatter(d.sel_expert, d.tile_base, d.row_begin, d.group_begin,
                                     d.row_token, d.slot_row_of, c.rows, kExperts, c.top_k,
                                     stream) != hipSuccess)
        check(false, tag + ": scatter");
    if (hipStreamSynchronize(stream) != hipSuccess)
        check(false, tag + ": plan sync");

    c.slot_row_of = d2h(d.slot_row_of, static_cast<std::size_t>(c.rows) * c.top_k);
    c.sel_weight = d2h(d.sel_weight, static_cast<std::size_t>(c.rows) * c.top_k);
    auto sel = d2h(d.sel_expert, static_cast<std::size_t>(c.rows) * c.top_k);
    c.sel_expert.assign(sel.begin(), sel.end());

    // The plan arrays are sized by grouped_row_tile_count, so the group count the scan
    // produced has to stay within it for every routing the router can emit.
    const uint32_t groups = d2h(d.group_count, 1u)[0];
    if (groups > c.group_capacity)
        std::printf("  (%s: groups %u over capacity %u)\n", tag.c_str(), groups,
                    c.group_capacity);
    check(groups <= c.group_capacity, tag + ": group count stays within the host capacity");

    const hipError_t err = moe::launch_moe_combine(
        d.out, d.expert_out, d.sel_weight, d.slot_row_of, c.shared ? d.shared_out : nullptr,
        c.shared ? d.shared_gate : nullptr, c.rows, c.top_k, kFeatures, kFeatures, kFeatures,
        c.gate_stride, stream);
    check(err == hipSuccess, tag + ": launch_moe_combine");
    if (hipStreamSynchronize(stream) != hipSuccess) {
        check(false, tag + ": combine sync");
        return;
    }
    const std::vector<shelf::bf16_t> got = d2h(d.out, static_cast<std::size_t>(c.rows) * kFeatures);
    const std::vector<shelf::bf16_t> want = reference_combine(c, true);
    bool exact = true;
    for (std::size_t i = 0; i < want.size(); ++i)
        if (got[i].data != want[i].data)
            exact = false;
    check(exact, tag + ": combine is bit identical to the expert-ascending f32 reference");

    if (c.rows == 64u && c.shared) {
        shelf::bf16_t* d_peer = alloc<shelf::bf16_t>(static_cast<std::size_t>(c.rows) * kFeatures);
        const hipError_t perr = moe::launch_moe_combine(
            d.out, d.expert_out, d.sel_weight, d.slot_row_of, d.shared_out, d.shared_gate,
            c.rows, c.top_k, kFeatures, kFeatures, kFeatures, c.gate_stride, true, stream,
            false, nullptr, nullptr, nullptr, false, d_peer);
        check(perr == hipSuccess && hipStreamSynchronize(stream) == hipSuccess,
              tag + ": launch_moe_combine with peer_output");
        const std::vector<shelf::bf16_t> got_local =
            d2h(d.out, static_cast<std::size_t>(c.rows) * kFeatures);
        const std::vector<shelf::bf16_t> got_peer =
            d2h(d_peer, static_cast<std::size_t>(c.rows) * kFeatures);
        bool peer_exact = true;
        for (std::size_t i = 0; i < want.size(); ++i) {
            if (got_local[i].data != want[i].data || got_peer[i].data != want[i].data) {
                peer_exact = false;
                break;
            }
        }
        check(peer_exact, tag + ": peer_output dual write matches local output bit-identically");
        shelf::gpu::discard_cleanup_result(hipFree(d_peer));
    }

}

// A crafted plan whose expert-ascending order and the reverse order give different f32
// sums, so the order gate is not vacuous: rows 0 and 1 hold 1.0, row 2 holds 1e8 and
// row 3 holds -1e8. Ascending gives (1 + 1 + 1e8) - 1e8 == 0 in f32 (the 2 is absorbed
// by the 1e8 term), while the reverse order gives 2.
void run_order_discriminating_case(Device& d, hipStream_t stream) {
    constexpr uint32_t rows = 1u;
    constexpr uint32_t top_k = 4u;
    const std::vector<int32_t> slot_row_of = {3, 1, 0, 2};
    const std::vector<float> weight = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<shelf::bf16_t> payload(static_cast<std::size_t>(kMaxPlaneRows) * kFeatures,
                                       shelf::bf16_t{0});
    const float per_row[4] = {1.0f, 1.0f, 1.0e8f, -1.0e8f};
    for (uint32_t row = 0; row < 4u; ++row)
        for (uint32_t f = 0; f < kFeatures; ++f)
            payload[static_cast<std::size_t>(row) * kFeatures + f] =
                shelf::bf16_t{shelf::f32_to_bf16_rne(per_row[row])};

    h2d(d.slot_row_of, slot_row_of);
    h2d(d.sel_weight, weight);
    h2d(d.expert_out, payload);
    const hipError_t err = moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight,
                                                   d.slot_row_of, nullptr, nullptr, rows, top_k,
                                                   kFeatures, kFeatures, kFeatures, 1u, stream);
    check(err == hipSuccess, "order case: launch_moe_combine");
    const std::vector<shelf::bf16_t> got = d2h(d.out, static_cast<std::size_t>(rows) * kFeatures);

    float ascending = 0.0f;
    for (const int32_t row : {0, 1, 2, 3})
        ascending = std::fmaf(1.0f, bf16_to_f32(payload[static_cast<std::size_t>(row) * kFeatures]),
                              ascending);
    float descending = 0.0f;
    for (const int32_t row : {3, 2, 1, 0})
        descending = std::fmaf(1.0f, bf16_to_f32(payload[static_cast<std::size_t>(row) * kFeatures]),
                               descending);
    std::printf("order case: ascending %.4g, descending %.4g, device %.4g\n", ascending,
                descending, bf16_to_f32(got[0]));
    check(ascending != descending, "order case: the two orders are numerically different");
    check(bf16_to_f32(got[0]) == ascending,
          "order case: the kernel accumulates expert ascending");
    for (uint32_t f = 1; f < kFeatures; ++f)
        if (got[f].data != got[0].data)
            check(false, "order case: every feature column agrees");

    h2d(d.slot_row_of, std::vector<int32_t>{0, 1, 0, 0});
    h2d(d.sel_weight, std::vector<float>{1.0e8f, 1.0f, 1.0f, -1.0e8f});
    const auto tied = moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight,
                                              d.slot_row_of, nullptr, nullptr, rows, top_k,
                                              kFeatures, kFeatures, kFeatures, 1u, stream);
    check(tied == hipSuccess && hipStreamSynchronize(stream) == hipSuccess &&
              bf16_to_f32(d2h(d.out, 1u)[0]) == 1.0f,
          "equal expert rows preserve their original accumulation order");
}

// features is not a multiple of the block width: the last block of a row is partial, and the
// rows of the feature domain beyond `features` must stay untouched.
void run_partial_feature_block_case(Device& d, hipStream_t stream) {
    constexpr uint32_t rows = 2u;
    constexpr uint32_t top_k = 2u;
    constexpr uint32_t feats = 200u;
    constexpr uint32_t stride = 256u;
    constexpr uint16_t kSentinel = 0x0001u;

    const std::vector<int32_t> slot_row_of = {5, 2, 7, 3};
    const std::vector<float> weight = {2.0f, 0.5f, 1.0f, 4.0f};
    auto payload_value = [](uint32_t row, uint32_t f) {
        return static_cast<uint16_t>(100u + ((row * 397u + f * 7u) % 500u));
    };

    std::vector<shelf::bf16_t> payload(static_cast<std::size_t>(kMaxPlaneRows) * stride);
    for (uint32_t row = 0; row < kMaxPlaneRows; ++row)
        for (uint32_t f = 0; f < stride; ++f)
            payload[static_cast<std::size_t>(row) * stride + f] =
                shelf::bf16_t{payload_value(row, f)};

    std::vector<shelf::bf16_t> poison(static_cast<std::size_t>(kMaxRows) * kFeatures,
                                      shelf::bf16_t{kSentinel});
    h2d(d.slot_row_of, slot_row_of);
    h2d(d.sel_weight, weight);
    h2d(d.expert_out, payload);
    h2d(d.out, poison);

    const hipError_t err = moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight,
                                                   d.slot_row_of, nullptr, nullptr, rows, top_k,
                                                   feats, stride, stride, 1u, stream);
    check(err == hipSuccess, "partial feature case: launch_moe_combine");
    const std::vector<shelf::bf16_t> got =
        d2h(d.out, static_cast<std::size_t>(kMaxRows) * kFeatures);

    // The kernel walks the slots in ascending group row.
    const uint32_t order[2][2] = {{2u, 5u}, {3u, 7u}};
    const float order_weight[2][2] = {{0.5f, 2.0f}, {4.0f, 1.0f}};
    uint32_t mismatches = 0;
    for (uint32_t t = 0; t < rows; ++t) {
        for (uint32_t f = 0; f < feats; ++f) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < top_k; ++j)
                acc = std::fmaf(order_weight[t][j],
                                bf16_to_f32(payload[static_cast<std::size_t>(order[t][j]) * stride +
                                                    f]),
                                acc);
            const shelf::bf16_t want{shelf::f32_to_bf16_rne(acc)};
            if (got[static_cast<std::size_t>(t) * feats + f].data != want.data)
                ++mismatches;
        }
    }
    check(mismatches == 0, "partial feature case: every feature column matches the reference");

    uint32_t touched = 0;
    for (std::size_t i = static_cast<std::size_t>(rows) * feats; i < poison.size(); ++i)
        if (got[i].data != kSentinel)
            ++touched;
    check(touched == 0, "partial feature case: nothing outside the feature domain is written");
}

void run_bf16_sigmoid_gate_case(Device& d, hipStream_t stream, uint32_t feats) {
    constexpr uint32_t rows = 4u;
    constexpr uint32_t top_k = 2u;
    constexpr uint32_t gate_stride = 4u;
    const std::vector<int32_t> slot_row_of = {1, 0, 2, 3, 4, 5, 6, 7};
    const std::vector<float> weight = {0.5f, 0.5f, 0.25f, 0.75f, 1.0f, 0.5f, 0.3f, 0.7f};
    std::vector<shelf::bf16_t> expert_payload(static_cast<std::size_t>(kMaxPlaneRows) * feats);
    std::vector<shelf::bf16_t> shared_payload(static_cast<std::size_t>(rows) * feats);
    for (std::size_t i = 0; i < expert_payload.size(); ++i)
        expert_payload[i] = shelf::bf16_t{shelf::f32_to_bf16_rne(0.01f * static_cast<float>((i % 31u) + 1u))};
    for (std::size_t i = 0; i < shared_payload.size(); ++i)
        shared_payload[i] = shelf::bf16_t{shelf::f32_to_bf16_rne(-0.02f * static_cast<float>((i % 29u) + 1u))};
    std::vector<shelf::bf16_t> gate_bf16(rows * gate_stride, shelf::bf16_t{0});
    const float raw_gates[rows] = {-1.25f, 0.0f, 0.75f, 2.5f};
    for (uint32_t t = 0; t < rows; ++t)
        gate_bf16[static_cast<std::size_t>(t) * gate_stride] =
            shelf::bf16_t{shelf::f32_to_bf16_rne(raw_gates[t])};

    shelf::bf16_t* d_gate_bf16 = alloc<shelf::bf16_t>(gate_bf16.size());
    h2d(d.slot_row_of, slot_row_of);
    h2d(d.sel_weight, weight);
    h2d(d.expert_out, expert_payload);
    h2d(d.shared_out, shared_payload);
    h2d(d_gate_bf16, gate_bf16);

    const hipError_t err = moe::launch_moe_combine(
        d.out, d.expert_out, d.sel_weight, d.slot_row_of, d.shared_out,
        reinterpret_cast<const float*>(d_gate_bf16), rows, top_k, feats, feats, feats,
        gate_stride, true, stream, true, nullptr, nullptr, nullptr, true);
    check(err == hipSuccess, "bf16 sigmoid gate case: launch_moe_combine");
    const std::vector<shelf::bf16_t> got = d2h(d.out, static_cast<std::size_t>(rows) * feats);
    uint32_t mismatches = 0;
    for (uint32_t t = 0; t < rows; ++t) {
        const float g_in = bf16_to_f32(gate_bf16[static_cast<std::size_t>(t) * gate_stride]);
        const float gate = 1.0f / (1.0f + std::exp(-g_in));
        for (uint32_t f = 0; f < feats; ++f) {
            float acc = 0.0f;
            for (uint32_t j = 0; j < top_k; ++j) {
                const int32_t r = slot_row_of[static_cast<std::size_t>(t) * top_k + j];
                acc = std::fmaf(weight[static_cast<std::size_t>(t) * top_k + j],
                                bf16_to_f32(expert_payload[static_cast<std::size_t>(r) * feats + f]),
                                acc);
            }
            acc = std::fmaf(gate, bf16_to_f32(shared_payload[static_cast<std::size_t>(t) * feats + f]), acc);
            const float diff = std::fabs(bf16_to_f32(got[static_cast<std::size_t>(t) * feats + f]) - acc);
            if (diff > 2e-2f) ++mismatches;
        }
    }
    check(mismatches == 0u, "bf16 sigmoid gate case: matches reference");
    shelf::gpu::discard_cleanup_result(hipFree(d_gate_bf16));
}

void run_fused_hc_case(hipStream_t stream, uint32_t rows, uint32_t hc, uint32_t hidden,
                       uint32_t top_k, bool with_shared, bool gate_sigmoid, bool gate_bf16,
                       bool with_rmsnorm, bool inplace_raw, bool overflow_raw,
                       const std::string& label) {
    const uint32_t width = hc * hidden;
    const uint32_t expert_rows = rows * top_k + 8u;
    uint32_t s = 98765u + rows * 17u + hidden;
    auto rnd = [&s]() {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>((s >> 8) & 0xffffu) / 32768.0f - 1.0f;
    };

    std::vector<int32_t> h_slot_row(static_cast<std::size_t>(rows) * top_k);
    std::vector<float> h_sel_w(static_cast<std::size_t>(rows) * top_k);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t j = 0u; j < top_k; ++j) {
            h_slot_row[static_cast<std::size_t>(r) * top_k + j] =
                static_cast<int32_t>((r * top_k + (top_k - 1u - j)) % expert_rows);
            h_sel_w[static_cast<std::size_t>(r) * top_k + j] = 0.05f + 0.1f * static_cast<float>(j);
        }
    }
    if (rows >= 2u) {
        std::fill_n(h_slot_row.begin(), top_k, -1);
        h_slot_row[top_k] = -1;
    }
    std::vector<shelf::bf16_t> h_exp(static_cast<std::size_t>(expert_rows) * hidden);
    for (auto& v : h_exp) v = shelf::bf16_t{shelf::f32_to_bf16_rne(rnd() * 0.5f)};
    std::vector<shelf::bf16_t> h_shared(static_cast<std::size_t>(rows) * hidden);
    for (auto& v : h_shared) v = shelf::bf16_t{shelf::f32_to_bf16_rne(rnd() * 0.5f)};
    std::vector<float> h_gate_f32(rows * 4u, 0.0f);
    std::vector<shelf::bf16_t> h_gate_bf16(rows * 4u, shelf::bf16_t{0});
    for (uint32_t r = 0u; r < rows; ++r) {
        const float g = rnd();
        h_gate_f32[r * 4u] = g;
        h_gate_bf16[r * 4u] = shelf::bf16_t{shelf::f32_to_bf16_rne(g)};
    }
    std::vector<shelf::bf16_t> h_raw(static_cast<std::size_t>(rows) * width);
    for (std::size_t i = 0; i < h_raw.size(); ++i) {
        if (overflow_raw && (i % 13u == 0u)) {
            h_raw[i] = shelf::bf16_t{0x7f7fu};
        } else {
            h_raw[i] = shelf::bf16_t{shelf::f32_to_bf16_rne(rnd())};
        }
    }
    std::vector<shelf::bf16_t> h_inj(static_cast<std::size_t>(rows) * hc);
    for (auto& v : h_inj) v = shelf::bf16_t{shelf::f32_to_bf16_rne(0.25f + 0.5f * std::fabs(rnd()))};
    std::vector<shelf::bf16_t> h_norm_w(width);
    for (auto& v : h_norm_w) v = shelf::bf16_t{shelf::f32_to_bf16_rne(rnd() * 0.25f)};

    auto* d_exp = alloc<shelf::bf16_t>(h_exp.size());
    auto* d_sw = alloc<float>(h_sel_w.size());
    auto* d_sr = alloc<int32_t>(h_slot_row.size());
    auto* d_sh = alloc<shelf::bf16_t>(h_shared.size());
    auto* d_gf = alloc<float>(h_gate_f32.size());
    auto* d_gb = alloc<shelf::bf16_t>(h_gate_bf16.size());
    auto* d_raw_ref = alloc<shelf::bf16_t>(h_raw.size());
    auto* d_raw_f = alloc<shelf::bf16_t>(h_raw.size());
    auto* d_inj = alloc<shelf::bf16_t>(h_inj.size());
    auto* d_nw = alloc<shelf::bf16_t>(h_norm_w.size());
    auto* d_y_ref = alloc<shelf::bf16_t>(static_cast<std::size_t>(rows) * hidden);
    auto* d_apply_ref = alloc<shelf::bf16_t>(h_raw.size());
    auto* d_norm_ref = alloc<shelf::bf16_t>(h_raw.size());
    auto* d_apply_f = alloc<shelf::bf16_t>(h_raw.size());
    auto* d_norm_f = alloc<shelf::bf16_t>(h_raw.size());

    h2d(d_exp, h_exp);
    h2d(d_sw, h_sel_w);
    h2d(d_sr, h_slot_row);
    h2d(d_sh, h_shared);
    h2d(d_gf, h_gate_f32);
    h2d(d_gb, h_gate_bf16);
    h2d(d_raw_ref, h_raw);
    h2d(d_raw_f, h_raw);
    h2d(d_inj, h_inj);
    h2d(d_nw, h_norm_w);

    const void* gate_ptr = with_shared
        ? (gate_bf16 ? static_cast<const void*>(d_gb) : static_cast<const void*>(d_gf))
        : nullptr;
    check(moe::launch_moe_combine(
              d_y_ref, d_exp, d_sw, d_sr, with_shared ? d_sh : nullptr,
              static_cast<const float*>(gate_ptr), rows, top_k, hidden, hidden, hidden,
              with_shared ? 4u : 0u, true, stream, gate_sigmoid, nullptr, nullptr, nullptr,
              gate_bf16) == hipSuccess,
          label + ": ref combine");
    moe::HyperApplyArgs ha{};
    ha.raw = d_raw_ref;
    ha.y = d_y_ref;
    ha.injection = d_inj;
    ha.output = inplace_raw ? d_raw_ref : d_apply_ref;
    ha.rows = rows;
    ha.hc = hc;
    ha.hidden = hidden;
    ha.raw_stride = width;
    ha.y_stride = hidden;
    ha.injection_stride = hc;
    ha.output_stride = width;
    check(moe::launch_hyper_apply(ha, stream) == hipSuccess, label + ": ref apply");
    if (with_rmsnorm) {
        check(moe::launch_rmsnorm(
                  ha.output, moe::RmsNormDataType::BF16, d_nw, moe::RmsNormDataType::BF16,
                  moe::RmsNormWeightLayout::PER_FEATURE, moe::RmsNormWeightMode::ONE_PLUS,
                  d_norm_ref, moe::RmsNormDataType::BF16, rows, width, hidden, width, width,
                  1e-6f, stream) == hipSuccess,
              label + ": ref norm");
    }

    moe::MoeCombineHyperApplyArgs fa{};
    fa.expert_output = d_exp;
    fa.sel_weight = d_sw;
    fa.slot_row_of = d_sr;
    fa.shared_output = with_shared ? d_sh : nullptr;
    fa.shared_gate_weight = gate_ptr;
    fa.raw = d_raw_f;
    fa.injection = d_inj;
    fa.norm_weight = with_rmsnorm ? d_nw : nullptr;
    fa.apply_output = inplace_raw ? d_raw_f : d_apply_f;
    fa.norm_output = with_rmsnorm ? d_norm_f : nullptr;
    fa.rows = rows;
    fa.top_k = top_k;
    fa.hc = hc;
    fa.hidden = hidden;
    fa.expert_row_stride = hidden;
    fa.shared_row_stride = hidden;
    fa.shared_gate_row_stride = with_shared ? 4u : 0u;
    fa.raw_stride = width;
    fa.injection_stride = hc;
    fa.apply_output_stride = width;
    fa.norm_output_stride = with_rmsnorm ? width : 0u;
    fa.eps = 1e-6f;
    fa.include_experts = true;
    fa.gate_sigmoid = gate_sigmoid;
    fa.gate_bf16 = gate_bf16;
    fa.with_rmsnorm = with_rmsnorm;
    check(moe::moe_combine_hyper_apply_eligible(fa), label + ": eligible");
    check(moe::launch_moe_combine_hyper_apply(fa, stream) == hipSuccess, label + ": fused launch");
    check(hipStreamSynchronize(stream) == hipSuccess, label + ": sync");

    const auto want_apply = d2h(inplace_raw ? d_raw_ref : d_apply_ref, h_raw.size());
    const auto got_apply = d2h(inplace_raw ? d_raw_f : d_apply_f, h_raw.size());
    std::size_t apply_diff = 0u;
    for (std::size_t i = 0; i < want_apply.size(); ++i) {
        if (want_apply[i].data != got_apply[i].data) ++apply_diff;
    }
    check(apply_diff == 0u, label + ": apply_output bit-exact");
    if (with_rmsnorm) {
        const auto want_norm = d2h(d_norm_ref, h_raw.size());
        const auto got_norm = d2h(d_norm_f, h_raw.size());
        double max_norm_diff = 0.0;
        bool has_nan = false;
        for (std::size_t i = 0; i < want_norm.size(); ++i) {
            const float gv = bf16_to_f32(got_norm[i]);
            const float wv = bf16_to_f32(want_norm[i]);
            if (std::isnan(gv) || std::isinf(gv)) has_nan = true;
            max_norm_diff = std::max(max_norm_diff, std::fabs(static_cast<double>(gv) - wv));
        }
        check(!has_nan && max_norm_diff <= 2.0e-2, label + ": norm_output matches reference");
        if (hc == 4u && hidden <= 2048u && (hidden & 31u) == 0u) {
            const std::size_t q_elems = static_cast<std::size_t>(rows) * width;
            const std::size_t s_elems = static_cast<std::size_t>(rows) * (width >> 5u);
            const std::size_t injw_elems = static_cast<std::size_t>(hc) * width;
            const std::size_t injo_elems = static_cast<std::size_t>(rows) * hc;
            std::vector<shelf::bf16_t> h_injw(injw_elems);
            for (std::size_t i = 0; i < injw_elems; ++i) {
                h_injw[i] = shelf::bf16_t{
                    shelf::f32_to_bf16_rne(0.05f * std::sin(static_cast<float>(i) * 0.017f + 0.3f))};
            }
            std::uint8_t* d_qc = nullptr;
            float* d_qs = nullptr;
            shelf::bf16_t* d_injw = alloc<shelf::bf16_t>(injw_elems);
            h2d(d_injw, h_injw);
            shelf::bf16_t* d_injo = alloc<shelf::bf16_t>(injo_elems);
            shelf::bf16_t* d_apply_q = alloc<shelf::bf16_t>(h_raw.size());
            shelf::bf16_t* d_norm_q = alloc<shelf::bf16_t>(h_raw.size());
            check(hipMalloc(&d_qc, q_elems) == hipSuccess, label + ": alloc qc");
            check(hipMalloc(&d_qs, s_elems * sizeof(float)) == hipSuccess, label + ": alloc qs");
            auto fq = fa;
            fq.raw = d_raw_ref;
            fq.apply_output = d_apply_q;
            fq.norm_output = d_norm_q;
            fq.quant_codes = d_qc;
            fq.quant_scales = d_qs;
            fq.quant_codes_stride = width;
            fq.quant_scales_stride = width >> 5u;
            fq.inject_weight = d_injw;
            fq.inject_output = d_injo;
            fq.inject_output_stride = hc;
            if (!inplace_raw) {
                check(moe::moe_combine_hyper_apply_eligible(fq), label + ": quant+inject eligible");
                check(moe::launch_moe_combine_hyper_apply(fq, stream) == hipSuccess,
                      label + ": quant+inject launch");
                check(hipStreamSynchronize(stream) == hipSuccess, label + ": quant+inject sync");
                std::vector<std::uint8_t> got_qc(q_elems);
                std::vector<float> got_qs(s_elems);
                check(hipMemcpy(got_qc.data(), d_qc, q_elems, hipMemcpyDeviceToHost) == hipSuccess,
                      label + ": copy qc");
                check(hipMemcpy(got_qs.data(), d_qs, s_elems * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      label + ": copy qs");
                const auto got_injo = d2h(d_injo, injo_elems);
                std::size_t q_bad = 0u;
                double max_s_err = 0.0;
                double max_inj_err = 0.0;
                for (std::uint32_t r = 0u; r < rows; ++r) {
                    for (std::uint32_t g = 0u; g < (width >> 5u); ++g) {
                        float amax = 0.0f;
                        for (std::uint32_t j = 0u; j < 32u; ++j) {
                            amax = std::max(amax, std::fabs(bf16_to_f32(
                                got_norm[static_cast<std::size_t>(r) * width + g * 32u + j])));
                        }
                        const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        max_s_err = std::max(
                            max_s_err,
                            std::fabs(static_cast<double>(got_qs[static_cast<std::size_t>(r) * (width >> 5u) + g]) - sc));
                        for (std::uint32_t j = 0u; j < 32u; ++j) {
                            const float v = bf16_to_f32(
                                got_norm[static_cast<std::size_t>(r) * width + g * 32u + j]);
                            const float qf = std::min(std::max(std::nearbyint(v * inv), -127.0f), 127.0f);
                            const auto want_c = static_cast<std::uint8_t>(static_cast<std::int8_t>(qf));
                            if (got_qc[static_cast<std::size_t>(r) * width + g * 32u + j] != want_c) ++q_bad;
                        }
                    }
                    for (std::uint32_t h = 0u; h < hc; ++h) {
                        double acc = 0.0;
                        for (std::uint32_t c = 0u; c < width; ++c) {
                            acc += static_cast<double>(bf16_to_f32(got_norm[static_cast<std::size_t>(r) * width + c])) *
                                   static_cast<double>(bf16_to_f32(h_injw[static_cast<std::size_t>(h) * width + c]));
                        }
                        const float want_i = bf16_to_f32(
                            shelf::bf16_t{shelf::f32_to_bf16_rne(static_cast<float>(acc))});
                        const float got_i = bf16_to_f32(got_injo[static_cast<std::size_t>(r) * hc + h]);
                        max_inj_err = std::max(max_inj_err, std::fabs(static_cast<double>(got_i) - want_i));
                    }
                }
                check(q_bad == 0u && max_s_err <= 1.0e-5, label + ": quant_int8_g32 exact");
                check(max_inj_err <= 5.0e-2, label + ": inject_output matches cpu");

                auto fq_sig = fq;
                fq_sig.inject_apply_sigmoid = 1u;
                fq_sig.inject_scale = 2.0f;
                fq_sig.inject_inv_hc = 0.25f;
                check(moe::launch_moe_combine_hyper_apply(fq_sig, stream) == hipSuccess,
                      label + ": quant+inject sigmoid launch");
                check(hipStreamSynchronize(stream) == hipSuccess,
                      label + ": quant+inject sigmoid sync");
                const auto got_injo_sig = d2h(d_injo, injo_elems);
                double max_sig_err = 0.0;
                for (std::size_t idx = 0u; idx < injo_elems; ++idx) {
                    const float x = bf16_to_f32(got_injo[idx]) * 0.25f;
                    const float want_s = bf16_to_f32(
                        shelf::bf16_t{shelf::f32_to_bf16_rne(2.0f / (1.0f + std::exp(-x)))});
                    const float got_s = bf16_to_f32(got_injo_sig[idx]);
                    max_sig_err = std::max(max_sig_err, std::fabs(static_cast<double>(got_s) - want_s));
                }
                check(max_sig_err <= 2.0e-2, label + ": inject_output sigmoid matches cpu");
            }
            shelf::gpu::discard_cleanup_result(hipFree(d_qc));
            shelf::gpu::discard_cleanup_result(hipFree(d_qs));
            shelf::gpu::discard_cleanup_result(hipFree(d_injw));
            shelf::gpu::discard_cleanup_result(hipFree(d_injo));
            shelf::gpu::discard_cleanup_result(hipFree(d_apply_q));
            shelf::gpu::discard_cleanup_result(hipFree(d_norm_q));
        }
    }

    shelf::gpu::discard_cleanup_result(hipFree(d_exp));
    shelf::gpu::discard_cleanup_result(hipFree(d_sw));
    shelf::gpu::discard_cleanup_result(hipFree(d_sr));
    shelf::gpu::discard_cleanup_result(hipFree(d_sh));
    shelf::gpu::discard_cleanup_result(hipFree(d_gf));
    shelf::gpu::discard_cleanup_result(hipFree(d_gb));
    shelf::gpu::discard_cleanup_result(hipFree(d_raw_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_raw_f));
    shelf::gpu::discard_cleanup_result(hipFree(d_inj));
    shelf::gpu::discard_cleanup_result(hipFree(d_nw));
    shelf::gpu::discard_cleanup_result(hipFree(d_y_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_apply_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_norm_ref));
    shelf::gpu::discard_cleanup_result(hipFree(d_apply_f));
    shelf::gpu::discard_cleanup_result(hipFree(d_norm_f));
}

}  // namespace

int main() {
    std::printf("=== MoE combine (GPU) ===\n");
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess)
        return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess)
        return 1;

    Device d;
    d.logits = alloc<float>(static_cast<std::size_t>(kMaxRows) * kExperts);
    d.sel_expert = alloc<int32_t>(static_cast<std::size_t>(kMaxRows) * kMaxTopK);
    d.sel_weight = alloc<float>(static_cast<std::size_t>(kMaxRows) * kMaxTopK);
    d.tile_counts = alloc<uint32_t>(
        static_cast<std::size_t>(kExperts) * moe::moe_slot_tile_count(kMaxRows));
    d.row_begin = alloc<uint32_t>(kExperts + 1u);
    d.tile_base = alloc<uint32_t>(
        static_cast<std::size_t>(kExperts) * moe::moe_slot_tile_count(kMaxRows));
    d.group_begin = alloc<uint32_t>(kExperts + 1u);
    d.group_expert = alloc<uint32_t>(kMaxGroupCapacity);
    d.group_rows = alloc<uint32_t>(kMaxGroupCapacity);
    d.group_count = alloc<uint32_t>(1);
    d.row_token = alloc<int32_t>(kMaxPlaneRows);
    d.slot_row_of = alloc<int32_t>(static_cast<std::size_t>(kMaxRows) * kMaxTopK);
    d.expert_out = alloc<shelf::bf16_t>(static_cast<std::size_t>(kMaxPlaneRows) * kFeatures);
    d.shared_out = alloc<shelf::bf16_t>(static_cast<std::size_t>(kMaxRows) * kFeatures);
    d.shared_gate = alloc<float>(static_cast<std::size_t>(kMaxRows) * 8u);
    d.out = alloc<shelf::bf16_t>(static_cast<std::size_t>(kMaxRows) * kFeatures);

    run_case(make_case(1, 8, false), d, stream);
    run_case(make_case(8, 2, false), d, stream);
    run_case(make_case(8, 8, true), d, stream);
    run_case(make_case(64, 8, true), d, stream);
    run_case(make_case(64, 4, false), d, stream);
    // A padded gate plane: every token after the first would read another row's bytes (or
    // padding) if the gate were indexed packed, which silently drops the shared expert.
    run_case(make_case(8, 8, true, 4u), d, stream);
    run_order_discriminating_case(d, stream);
    run_partial_feature_block_case(d, stream);
    run_bf16_sigmoid_gate_case(d, stream, kFeatures);
    run_bf16_sigmoid_gate_case(d, stream, 200u);

    run_fused_hc_case(stream, 3u, 8u, 4104u, 5u, false, false, false, true, true, true,
                      "fused hc8 third chunk and empty expert rows");
    run_fused_hc_case(stream, 1u, 4u, 2048u, 8u, true, true, true, true, false, false,
                      "fused hc4 h2048 M=1 norm");
    run_fused_hc_case(stream, 17u, 4u, 2048u, 8u, true, true, false, false, true, false,
                      "fused hc4 h2048 M=17 inplace no-norm");
    run_fused_hc_case(stream, 129u, 4u, 2048u, 8u, true, true, true, true, false, false,
                      "fused hc4 h2048 M=129 norm");
    run_fused_hc_case(stream, 13u, 4u, 128u, 8u, false, false, false, true, false, false,
                      "fused hc4 h128 M=13 no-shared norm");
    run_fused_hc_case(stream, 17u, 4u, 2560u, 8u, true, true, true, true, false, false,
                      "fused general h2560 M=17 norm");
    run_fused_hc_case(stream, 9u, 4u, 2560u, 4u, true, false, false, false, true, false,
                      "fused general h2560 M=9 inplace no-norm");
    run_fused_hc_case(stream, 4u, 4u, 2048u, 8u, true, true, true, true, false, true,
                      "fused hc4 h2048 overflow norm");
    run_fused_hc_case(stream, 4u, 4u, 2560u, 8u, true, true, true, true, false, true,
                      "fused general h2560 overflow norm");

    check(moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight, d.slot_row_of, d.shared_out,
                                  nullptr, 1, 2, kFeatures, kFeatures, kFeatures, 1u,
                                  stream) != hipSuccess,
          "shared output without a gate is rejected");
    check(moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight, d.slot_row_of, nullptr,
                                  d.shared_gate, 1, 2, kFeatures, kFeatures, kFeatures, 1u,
                                  stream) != hipSuccess,
          "shared gate without output is rejected");
    check(moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight, d.slot_row_of, nullptr,
                                  nullptr, 1, 0, kFeatures, kFeatures, kFeatures, 1u,
                                  stream) != hipSuccess,
          "zero top_k is rejected");
    check(moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight, d.slot_row_of, nullptr,
                                  nullptr, 1, moe::kMoeRouterMaxTopK + 1u, kFeatures, kFeatures,
                                  kFeatures, 1u, stream) != hipSuccess,
          "top_k above the kernel bound is rejected");
    check(moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight, d.slot_row_of, nullptr,
                                  nullptr, 1, 2, kFeatures, kFeatures - 1u, kFeatures, 1u,
                                  stream) != hipSuccess,
          "an expert row stride below features is rejected");
    check(moe::launch_moe_combine(d.out, d.expert_out, d.sel_weight, d.slot_row_of, d.shared_out,
                                  d.shared_gate, 1, 2, kFeatures, kFeatures, kFeatures, 0u,
                                  stream) != hipSuccess,
          "a shared gate plane with no row stride is rejected");

    shelf::gpu::discard_cleanup_result(hipFree(d.logits));
    shelf::gpu::discard_cleanup_result(hipFree(d.sel_expert));
    shelf::gpu::discard_cleanup_result(hipFree(d.sel_weight));
    shelf::gpu::discard_cleanup_result(hipFree(d.tile_counts));
    shelf::gpu::discard_cleanup_result(hipFree(d.row_begin));
    shelf::gpu::discard_cleanup_result(hipFree(d.tile_base));
    shelf::gpu::discard_cleanup_result(hipFree(d.group_begin));
    shelf::gpu::discard_cleanup_result(hipFree(d.group_expert));
    shelf::gpu::discard_cleanup_result(hipFree(d.group_rows));
    shelf::gpu::discard_cleanup_result(hipFree(d.group_count));
    shelf::gpu::discard_cleanup_result(hipFree(d.row_token));
    shelf::gpu::discard_cleanup_result(hipFree(d.slot_row_of));
    shelf::gpu::discard_cleanup_result(hipFree(d.expert_out));
    shelf::gpu::discard_cleanup_result(hipFree(d.shared_out));
    shelf::gpu::discard_cleanup_result(hipFree(d.shared_gate));
    shelf::gpu::discard_cleanup_result(hipFree(d.out));
    if (hipStreamDestroy(stream) != hipSuccess)
        check(false, "stream destroy");

    std::printf("test_moe_combine: %s (fail=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
