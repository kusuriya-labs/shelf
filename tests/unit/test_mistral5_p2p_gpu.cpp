#include "support/test_harness.h"

#include <shelf/models/mistral5/state/tp_team.h>

#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace shelf::mistral5;
using shelf::bf16_t;
using shelf::Status;

constexpr unsigned dim = 256u;
constexpr unsigned elements = dim * kMistral5MaxBatchRows;

void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

void check(const Status& st) {
    if (!st.ok()) throw std::runtime_error(st.message());
}

bf16_t bf16(float value) {
    return bf16_t{static_cast<std::uint16_t>(std::bit_cast<unsigned>(value) >> 16u)};
}

template<class T>
void allocate(T*& ptr, unsigned words, bool peer) {
    void* p = nullptr;
    if (peer) check(hipExtMallocWithFlags(&p, words * sizeof(T), hipDeviceMallocFinegrained));
    else check(hipMalloc(&p, words * sizeof(T)));
    ptr = static_cast<T*>(p);
    check(hipMemset(ptr, 0, words * sizeof(T)));
}

void run(shelf_test::TestContext& ctx) {
    Residency res;
    res.tp_size = 2u;
    res.p2p_enabled = true;
    res.mk_enabled = true;
    res.p2p_comm_slot_elems = elements;
    res.ranks.resize(2);
    res.p2p_comm_bufs.resize(2);
    res.p2p_hier_bufs.resize(2);
    res.p2p_epoch_counters.resize(2);
    res.p2p_signal_flags.resize(2);
    res.dcp_p2p_o_bufs.resize(2);
    res.dcp_p2p_lse_bufs.resize(2);
    res.dcp_p2p_o_slot_elems = 8u * dim;
    res.dcp_p2p_lse_slot_elems = 8u;
    check(hipHostMalloc(&res.abort_host, sizeof(P2pAbort),
                        hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent));
    res.abort_host->flag = 0u;
    for (unsigned r : {0u, 1u}) {
        auto& rr = res.ranks[r];
        rr.device_id = r;
        check(hipSetDevice(r));
        check(hipDeviceEnablePeerAccess(1u - r, 0));
        check(hipStreamCreateWithFlags(&rr.stream, hipStreamNonBlocking));
        void* mapped = nullptr;
        check(hipHostGetDevicePointer(&mapped, res.abort_host, 0));
        rr.abort_device = static_cast<P2pAbort*>(mapped);
        int khz = 0;
        check(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, r));
        rr.barrier_timeout_ticks = static_cast<std::uint64_t>(khz) * 5000u;
        allocate(res.p2p_comm_bufs[r], elements * kMistral5P2pRingSlots, true);
        allocate(res.p2p_signal_flags[r], kMistral5P2pMaxBarriers * kMaxTpRanks, true);
        allocate(res.p2p_epoch_counters[r], kP2pEpochWords, false);
        allocate(res.dcp_p2p_o_bufs[r], 8u * dim * kMistral5P2pRingSlots, true);
        allocate(res.dcp_p2p_lse_bufs[r], 8u * kMistral5P2pRingSlots, true);
        allocate(res.p2p_hier_bufs[r], elements * 10u, false);
        rr.ws.dcp_partial_o = reinterpret_cast<float*>(res.p2p_hier_bufs[r] + 8u * elements);
        rr.ws.dcp_partial_lse = rr.ws.dcp_partial_o + 8u * dim;
        std::vector<float> partial(8u * dim, r ? 4.0f : 2.0f);
        check(hipMemcpy(rr.ws.dcp_partial_o, partial.data(), partial.size() * sizeof(float), hipMemcpyHostToDevice));
        std::vector<bf16_t> input(elements);
        for (unsigned i = 0; i < elements; ++i) input[i] = bf16(r ? 1u : i / dim + 1u);
        check(hipMemcpy(res.p2p_hier_bufs[r], input.data(), elements * sizeof(bf16_t), hipMemcpyHostToDevice));
    }

    {
        TpTeam team(res);
        std::array<hipGraphExec_t, 2> exec{};
        auto submit = [&](unsigned r, unsigned rows, unsigned layers) {
            auto* x = res.p2p_hier_bufs[r];
            team.reset_p2p_cursors(r, rows, true);
            auto& rr = res.ranks[r];
            if (rows <= 4u) {
                check(team.reduce_scatter_dcp_lse(r, rr.ws.dcp_partial_o, rr.ws.dcp_partial_lse,
                                                  x + 5u * elements, rows, 2u, 1u, r, dim));
            }
            if (rows <= 32u) {
                auto* residual = reinterpret_cast<float*>(x + 6u * elements);
                auto* logits = residual + elements / 2u;
                check(hipMemsetAsync(residual, 0, rows * dim * sizeof(float), rr.stream));
                check(team.all_reduce_bf16_wr_fused_tp2(
                    r, x, nullptr, residual, logits, logits + 4u, 0.0f, logits + 8u,
                    x + 2u * elements, x + 4u * elements, nullptr, nullptr, nullptr,
                    rows, dim, 1u, 1.e-5f));
            }
            for (unsigned layer = 0; layer < layers; ++layer) {
                team.set_p2p_layer(r, layer);
                check(team.all_reduce_bf16_mtp_add_rmsnorm_tp2(
                    r, x, x + elements, nullptr, x + 2u * elements, x + 3u * elements,
                    x + 4u * elements, rows, dim, 1.e-5f));
            }
            check(team.finish_p2p_chunk(r));
        };
        check(team.run([&](unsigned r) {
            auto stream = res.ranks[r].stream;
            check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            submit(r, 64u, 65u);
            hipGraph_t graph = nullptr;
            check(hipStreamEndCapture(stream, &graph));
            check(hipGraphInstantiate(&exec[r], graph, nullptr, nullptr, 0));
            check(hipGraphDestroy(graph));
            return Status::make_ok();
        }));
        for (unsigned rows : {1u, 64u, 3u, 4u, 17u, 64u, 32u, 64u}) {
            check(team.run([&](unsigned r) {
                auto stream = res.ranks[r].stream;
                check(hipMemsetAsync(res.p2p_hier_bufs[r] + 3u * elements, 0, rows * dim * sizeof(bf16_t), stream));
                if (rows == 64u) check(hipGraphLaunch(exec[r], stream));
                else submit(r, rows, 5u);
                check(hipStreamSynchronize(stream));
                return Status::make_ok();
            }));
            for (unsigned r : {0u, 1u}) {
                check(hipSetDevice(r));
                std::vector<bf16_t> result(rows * dim);
                check(hipMemcpy(result.data(), res.p2p_hier_bufs[r] + 3u * elements,
                                result.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
                bool exact = true;
                for (unsigned i = 0; i < result.size(); ++i) {
                    exact &= result[i].data == bf16(i / dim + 2u).data;
                }
                ctx.check(exact, "MTP の残差が全行でビット一致する");
                if (rows <= 32u) {
                    std::vector<float> residual(rows * dim);
                    check(hipMemcpy(residual.data(), res.p2p_hier_bufs[r] + 6u * elements,
                                    residual.size() * sizeof(float), hipMemcpyDeviceToHost));
                    bool wr_exact = true;
                    for (unsigned i = 0; i < residual.size(); ++i) wr_exact &= residual[i] == i / dim + 2u;
                    ctx.check(wr_exact, "主層の残差が全行で一致する");
                }
                if (rows <= 4u) {
                    check(hipMemcpy(result.data(), res.p2p_hier_bufs[r] + 5u * elements,
                                    result.size() * sizeof(bf16_t), hipMemcpyDeviceToHost));
                    bool dcp_exact = true;
                    for (auto x : result) dcp_exact &= x.data == bf16(3.0f).data;
                    ctx.check(dcp_exact, "DCP の LSE 統合結果が全行でビット一致する");
                }
                unsigned ticket = UINT32_MAX;
                check(hipMemcpy(&ticket, res.p2p_epoch_counters[r] + kMistral5P2pMaxBarriers,
                                sizeof(ticket), hipMemcpyDeviceToHost));
                ctx.check(ticket == 0u, "行の割り当てがカーネル内で一巡する");
            }
        }
        for (unsigned r : {0u, 1u}) {
            check(hipSetDevice(r));
            check(hipGraphExecDestroy(exec[r]));
        }
        res.ranks[0].barrier_timeout_ticks = 1u;
        auto timeout = team.run([&](unsigned r) {
            if (r == 0u) {
                team.reset_p2p_cursors(r, 7u, false);
                team.set_p2p_layer(r, 23u);
                check(team.finish_p2p_chunk(r));
                check(hipStreamSynchronize(res.ranks[r].stream));
            }
            return Status::make_ok();
        });
        const auto& rec = res.abort_host->records[0];
        ctx.check(!timeout.ok() && res.abort_host->flag == 2u && rec.peer == 1u && rec.barrier == 0u &&
                  rec.wait.rows == 7u && rec.wait.layer == 23u && !rec.wait.mtp && rec.wait.cursor == 1u &&
                  rec.expected == rec.observed + 1u, "片側の通知欠落で最初の待機位置を記録する");
        bool called = false;
        ctx.check(!team.run([&](unsigned r) {
            if (r == 0u) called = true;
            return Status::make_ok();
        }).ok() && !called, "中断したチームで次の仕事を開始しない");
    }
    check(res.shutdown());
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count < 2) return 77;
    shelf_test::TestContext ctx;
    try {
        run(ctx);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return ctx.finish("test_mistral5_p2p_gpu");
}
