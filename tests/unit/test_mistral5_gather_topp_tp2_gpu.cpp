#include "support/mistral5_gather_fixture.h"

#include <shelf/models/mistral5/kernels/ops.h>
#include <shelf/models/mistral5/state/tp_team.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace shelf::mistral5;
using Fixture = shelf_test::Mistral5GatherFixture;
constexpr unsigned guard = 256;
constexpr unsigned capacity = kMistral5MaxBatchRows;
static_assert(capacity == 64 && capacity <= kMistral5GpuGumbelMaxRows);

struct Results {
    float values[capacity];
    std::int32_t codes[capacity];
};

void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

struct TestDevices {
    Residency res;
    std::array<bool, 2> peer_enabled{};
    std::array<float*, 2> source{};
    std::array<void*, 2> dist_scratch{};
    std::array<void*, 2> dist_host_staging{};
    Results* results = nullptr;

    void init() {
        res.tp_size = 2;
        res.ranks.resize(2);
        const unsigned width = Fixture::widths.back();
        for (int r : {0, 1}) {
            auto& rank = res.ranks[r];
            rank.device_id = r;
            check(hipSetDevice(r));
            int can = 0;
            check(hipDeviceCanAccessPeer(&can, r, 1 - r));
            if (!can) throw std::runtime_error("P2P が利用できない");
            const auto err = hipDeviceEnablePeerAccess(1 - r, 0);
            if (err == hipErrorPeerAccessAlreadyEnabled) (void)hipGetLastError();
            else {
                check(err);
                peer_enabled[r] = true;
            }
            check(hipStreamCreateWithFlags(&rank.stream, hipStreamNonBlocking));
            check(hipMalloc(&source[r], Fixture::source_rows * (width / 2) * sizeof(float)));
            check(hipMalloc(&dist_scratch[r], kMistral5TopPScratchBytes));
            check(hipHostMalloc(&dist_host_staging[r], kMistral5TopPHostStagingBytes, hipHostMallocDefault));
        }
        res.p2p_enabled = true;
        check(hipSetDevice(0));
        check(hipMalloc(&results, sizeof(Results)));
        void* inbox = nullptr;
        check(hipExtMallocWithFlags(&inbox, (capacity * width + 2 * guard) * sizeof(float),
                                    hipDeviceMallocFinegrained));
        res.top_p_logits_f32 = static_cast<float*>(inbox);
        res.top_p_logits_rows = capacity;
    }

    void shutdown(shelf_test::TestContext& ctx) {
        const auto st = res.shutdown();
        ctx.check(st.ok() && res.ranks.empty() && !res.top_p_logits_f32 && !res.top_p_logits_rows,
                  "両ストリームを排出・破棄して受信領域を解放する");
        for (int r : {1, 0}) {
            if (!ctx.check(hipSetDevice(r) == hipSuccess, "解放するデバイスを選ぶ")) continue;
            if (source[r] && ctx.check(hipFree(source[r]) == hipSuccess, "送信領域を解放する")) source[r] = nullptr;
            if (dist_scratch[r] && ctx.check(hipFree(dist_scratch[r]) == hipSuccess, "分散 Top-P 領域を解放する")) dist_scratch[r] = nullptr;
            if (dist_host_staging[r] && ctx.check(hipHostFree(dist_host_staging[r]) == hipSuccess, "分散 Top-P ホスト領域を解放する")) dist_host_staging[r] = nullptr;
            if (r == 0 && results && ctx.check(hipFree(results) == hipSuccess, "抽選結果を解放する")) results = nullptr;
            if (peer_enabled[r] && ctx.check(hipDeviceDisablePeerAccess(1 - r) == hipSuccess,
                                             "テストで有効にした P2P を解除する")) peer_enabled[r] = false;
        }
        ctx.check(st.ok() && !source[0] && !source[1] && !dist_scratch[0] && !dist_scratch[1] &&
                  !dist_host_staging[0] && !dist_host_staging[1] && !results && !peer_enabled[0] && !peer_enabled[1],
                  "テスト所有の GPU 領域、ストリーム、追加の P2P 設定の残存がゼロ");
    }
};

void verify(shelf_test::TestContext& ctx, TestDevices& devices, TpTeam& team,
            const Fixture& fixture, unsigned rows, unsigned offset, bool invalid) {
    const unsigned width = fixture.vocab;
    const unsigned half = width / 2;
    const std::string label = "語彙 " + std::to_string(width) + " 行数 " + std::to_string(rows) +
                              " 開始行 " + std::to_string(offset);
    auto& res = devices.res;
    auto* base = res.top_p_logits_f32;
    auto* full = base + guard;
    const auto stream = res.ranks[0].stream;
    const auto count = rows * width;
    check(hipSetDevice(0));
    check(hipMemsetAsync(base, 0x5a, (count + 2 * guard) * sizeof(float), stream));
    check(hipStreamSynchronize(stream));
    const auto st = team.run([&](unsigned r) {
        const auto s = res.ranks[r].stream;
        const auto launch = launch_gather_logits(full, devices.source[r], rows, offset,
            Fixture::source_rows, rows, width, half, r * half, s);
        const auto sync = hipStreamSynchronize(s);
        if (launch != hipSuccess || sync != hipSuccess) {
            return shelf::Status::hip_error("語彙集約", hipGetErrorString(launch != hipSuccess ? launch : sync),
                                            __FILE__, __LINE__);
        }
        return shelf::Status::make_ok();
    });
    if (!st.ok()) throw std::runtime_error(label + " " + st.message());
    check(hipSetDevice(0));
    auto* out = devices.results;
    Results result{};
    auto read = [&] {
        check(hipStreamSynchronize(stream));
        check(hipMemcpy(&result, out, sizeof(result), hipMemcpyDeviceToHost));
    };
    check(launch_row_max_validate_f32(full, out->values, out->codes, rows, width, stream));
    read();
    if (invalid) {
        ctx.check(result.codes[0] == 0 && result.codes[1] == -1 && result.codes[2] == -1,
                  label + " 全マスク、対向ランクの NaN と正の無限大を検出する");
    } else {
        TopPSamplingBatchParams params{};
        for (unsigned i = 0; i < rows; ++i) {
            const auto r = i + offset;
            const auto& cfg = fixture.configs[r];
            const float expected = fixture.logits[r * width + fixture.first[r]];
            if (!ctx.check(result.codes[i] == 1 && result.values[i] == expected,
                           label + " 行最大値 " + std::to_string(i))) return;
            params.lmax[i] = result.values[i];
            params.temperature[i] = cfg.temperature;
            params.top_p[i] = cfg.top_p;
            params.min_p[i] = cfg.min_p;
            params.seed[i] = cfg.seed;
            params.sample_index[i] = r;
        }
        check(launch_argmax_f32(full, out->values, out->codes, rows, width, 0, stream));
        read();
        for (unsigned i = 0; i < rows; ++i) {
            if (!ctx.check(result.codes[i] == fixture.first[i + offset],
                           label + " 最大値の先頭 ID " + std::to_string(i))) return;
            params.first_id[i] = result.codes[i];
        }
        check(launch_top_p_sample_f32(full, out->values, out->codes, rows, width, params, stream));
        read();
        for (unsigned i = 0; i < rows; ++i) {
            ctx.check(result.codes[i] == fixture.tokens[i + offset] && std::isfinite(result.values[i]),
                      label + " CPU 参照 ID と一致 " + std::to_string(i));
        }
    }
    std::vector<float> data(count + 2 * guard);
    check(hipMemcpy(data.data(), base, data.size() * sizeof(float), hipMemcpyDeviceToHost));
    std::array<unsigned char, guard * sizeof(float)> sentinel{};
    sentinel.fill(0x5a);
    ctx.check(std::memcmp(data.data(), sentinel.data(), sentinel.size()) == 0 &&
              std::memcmp(data.data() + guard + count, sentinel.data(), sentinel.size()) == 0,
              label + " 集約領域の前後の番兵が一致する");
    ctx.check(std::memcmp(data.data() + guard, fixture.logits.data() + offset * width,
                          count * sizeof(float)) == 0, label + " 集約した全要素がビット一致する");

    const std::array<TopPDistributedRankView, 2u> dist_views{{
        TopPDistributedRankView{
            0, res.ranks[0].stream, devices.source[0] + static_cast<std::size_t>(offset) * half,
            half, 0u, devices.dist_scratch[0], kMistral5TopPScratchBytes,
            devices.dist_host_staging[0], kMistral5TopPHostStagingBytes},
        TopPDistributedRankView{
            1, res.ranks[1].stream, devices.source[1] + static_cast<std::size_t>(offset) * half,
            half, half, devices.dist_scratch[1], kMistral5TopPScratchBytes,
            devices.dist_host_staging[1], kMistral5TopPHostStagingBytes}
    }};
    std::vector<shelf::scheduling::SamplingConfig> dist_cfgs(rows);
    std::vector<std::uint64_t> dist_sidxs(rows);
    std::vector<std::int32_t> dist_tokens(rows, -1);
    for (unsigned i = 0; i < rows; ++i) {
        dist_cfgs[i] = fixture.configs[(i + offset) % Fixture::valid_rows];
        dist_sidxs[i] = i + offset;
    }
    const auto dist_st = sample_rows_top_p_distributed(
        dist_views, &team, rows, width, dist_cfgs, dist_sidxs, dist_tokens);
    if (invalid) {
        ctx.check(!dist_st.ok(), label + " 分散 Top-P でも不正行を拒否する");
    } else {
        ctx.check(dist_st.ok(), label + " 分散 Top-P が成功する");
        for (unsigned i = 0; i < rows; ++i) {
            ctx.check(dist_tokens[i] == fixture.tokens[i + offset],
                      label + " 分散 Top-P が CPU 参照 ID と一致 " + std::to_string(i));
        }
    }
}

void run(shelf_test::TestContext& ctx, TestDevices& devices) {
    devices.init();
    TpTeam team(devices.res);
    for (unsigned width : Fixture::widths) {
        Fixture fixture(width);
        if (!fixture.reference(ctx)) return;
        const unsigned half = width / 2;
        std::vector<float> shard(Fixture::source_rows * half);
        for (unsigned r : {0u, 1u}) {
            for (unsigned i = 0; i < Fixture::source_rows; ++i) {
                std::copy_n(fixture.logits.data() + i * width + r * half, half, shard.data() + i * half);
            }
            check(hipSetDevice(r));
            check(hipMemcpy(devices.source[r], shard.data(), shard.size() * sizeof(float), hipMemcpyHostToDevice));
        }
        for (unsigned rows : Fixture::batches) {
            verify(ctx, devices, team, fixture, rows, 1, false);
            if (ctx.failed) return;
        }
        verify(ctx, devices, team, fixture, capacity, 0, false);
        if (ctx.failed) return;
        verify(ctx, devices, team, fixture, 3, Fixture::valid_rows, true);
        if (ctx.failed) return;
    }
}

}

int main() {
    int count = 0;
    const auto err = hipGetDeviceCount(&count);
    if (err == hipErrorNoDevice || (err == hipSuccess && count < 2)) return 77;
    shelf_test::TestContext ctx;
    TestDevices devices;
    try {
        check(err);
        run(ctx, devices);
    } catch (const std::exception& e) {
        ctx.check(false, e.what());
    }
    devices.shutdown(ctx);
    return ctx.finish("test_mistral5_gather_topp_tp2_gpu");
}
