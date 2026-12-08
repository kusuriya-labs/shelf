#include <shelf/models/hy4_flash/ops.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <shelf/models/hy4_flash/tp_team.h>
#include <bit>
#include <algorithm>

namespace {
void check_peer_collectives() {
    using namespace shelf::hy4;
    constexpr size_t elements = 65539, bytes = elements * sizeof(uint16_t);
    Checkpoint model;
    Residency gpu(model, 64);
    gpu.ranks = 4;
    gpu.capture_barrier = std::make_unique<SyncBarrier>(4);
    gpu.tp_size = gpu.ep_size = 2;
    gpu.physical.fill(0);
    for (int group = 0; group < 2; ++group) {
        gpu.tp_barrier[group] = std::make_unique<SyncBarrier>(2);
        gpu.ep_barrier[group] = std::make_unique<SyncBarrier>(2);
    }
    std::array<uint16_t *, 4> data{};
    for (int r = 0; r < gpu.ranks; ++r) {
        gpu.peer[r].fill(true);
        auto arena = shelf::gpu::GpuArena::create(0, 3 * (bytes + 256));
        if (!arena.ok())
            throw std::runtime_error(arena.status().message());
        gpu.arenas.push_back(arena.release());
        auto allocate = [&] {
            auto memory = gpu.arenas.back().allocate_aligned(bytes, 256);
            if (!memory.ok())
                throw std::runtime_error(memory.status().message());
            return memory.value().data();
        };
        data[r] = static_cast<uint16_t *>(allocate());
        gpu.tp_recv[r] = allocate();
        gpu.ep_recv[r] = allocate();
        checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
        for (auto events : {&gpu.tp_ready, &gpu.tp_done, &gpu.tp_arrived, &gpu.tp_consumed,
                            &gpu.ep_ready, &gpu.ep_done, &gpu.ep_arrived, &gpu.ep_consumed})
            for (auto &event : (*events)[r])
                gpu.create_event(event, r);
    }
    bool rejected = false;
    try {
        gpu.record_event(gpu.tp_ready[1][0], 0);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("別の論理 rank での event の記録を検出できませんでした");
    rejected = false;
    try {
        gpu.record_event(gpu.tp_ready[1][0], 1, gpu.compute[0]);
    } catch (const std::logic_error &) {
        rejected = true;
    }
    if (!rejected)
        throw std::runtime_error("別の論理 rank の stream が受理されました");
    TpTeam team(gpu);
    bool propagated = false;
    try {
        team.run([&](int rank) {
            if (rank == 2)
                throw std::runtime_error("同期中の例外");
            gpu.capture_barrier->arrive_and_wait();
        });
    } catch (const std::runtime_error &e) {
        propagated = std::string_view(e.what()) == "rank 2: 同期中の例外";
        if (!propagated) throw;
    }
    if (!propagated)
        throw std::runtime_error("rank の例外が通知されませんでした");
    team.run([&](int r) {
        for (int pass = 0; pass < 6; ++pass) {
            uint16_t bits = std::bit_cast<uint32_t>(float(pass + r + 1)) >> 16;
            std::vector<uint16_t> values(elements, bits);
            checked(hipMemcpyAsync(data[r], values.data(), bytes, hipMemcpyHostToDevice, gpu.compute[r]));
            gpu.tp_sum(data[r], r, bytes);
            gpu.ep_reduce(data[r], r, bytes);
            checked(hipMemcpyAsync(values.data(), data[r], bytes, hipMemcpyDeviceToHost, gpu.compute[r]));
            checked(hipStreamSynchronize(gpu.compute[r]));
            uint16_t expected = std::bit_cast<uint32_t>(float(4 * pass + 10)) >> 16;
            if (!std::all_of(values.begin(), values.end(), [&](auto value) { return value == expected; }))
                throw std::runtime_error("peer 転送を使った TP・EP の合算結果が不正です");
        }
    });
    gpu.shutdown();
}

void check_lm_head_collectives() {
    using namespace shelf::hy4;
    for (const char *transport : {"push", "peer", "host"}) {
        setenv("SHELF_HY4_EP_TRANSPORT", transport, 1);
        {
            Checkpoint model;
            Residency gpu(model, 64);
            gpu.ranks = gpu.ep_size = 4;
            gpu.tp_size = 1;
            gpu.lm_head_tp = true;
            gpu.physical.fill(0);
            const bool host = std::string_view(transport) == "host";
            gpu.push = std::string_view(transport) != "peer";
            for (int r = 0; r < 4; ++r) {
                if (!host)
                    for (int other = 0; other < 4; ++other)
                        if (other != r)
                            gpu.peer[r][other] = true;
                if (host)
                    checked(hipHostMalloc(&gpu.lm_staging[r], Residency::lm_staging_bytes(), hipHostMallocPortable));
                size_t total_buf = 2 * lm_hidden_chunk_bytes + 2 * 4 * lm_argmax_stride +
                                   (r == 0 ? 2 * lm_logits_chunk_bytes : 0) + 4096 * 128;
                auto arena = shelf::gpu::GpuArena::create(0, total_buf + 4096);
                if (!arena.ok())
                    throw std::runtime_error(arena.status().message());
                gpu.arenas.push_back(arena.release());
                auto alloc = [&](size_t sz) {
                    auto mem = gpu.arenas.back().allocate_aligned(sz, 256);
                    if (!mem.ok())
                        throw std::runtime_error(mem.status().message());
                    return mem.value().data();
                };
                gpu.lm_hidden_buf[r] = alloc(2 * lm_hidden_chunk_bytes);
                gpu.lm_head_recv[r] = alloc(2 * 4 * lm_argmax_stride);
                if (r == 0)
                    gpu.lm_logits_recv[0] = alloc(2 * lm_logits_chunk_bytes);
                checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
                for (int p = 0; p < 2; ++p)
                    for (auto events : {&gpu.lm_ready, &gpu.lm_done, &gpu.lm_arrived, &gpu.lm_consumed})
                        gpu.create_event((*events)[r][p], r);
            }
            constexpr int rows = 37;
            auto arena_extra = shelf::gpu::GpuArena::create(0, 64ULL << 20);
            if (!arena_extra.ok())
                throw std::runtime_error(arena_extra.status().message());
            auto alloc_e = [&](size_t sz) {
                auto mem = arena_extra.value().allocate_aligned(sz, 256);
                if (!mem.ok())
                    throw std::runtime_error(mem.status().message());
                return mem.value().data();
            };
            auto *src_hidden = static_cast<uint16_t *>(alloc_e(rows * lm_hidden_row_bytes));
            std::vector<uint16_t> h_hidden(rows * 3072);
            for (size_t i = 0; i < h_hidden.size(); ++i)
                h_hidden[i] = uint16_t((i * 131 + 7) & 0xffff);
            checked(hipMemcpyAsync(src_hidden, h_hidden.data(), h_hidden.size() * 2, hipMemcpyHostToDevice,
                                   gpu.compute[0]));
            std::array<void *, 4> hidden_dst{};
            for (int pass = 0; pass < 4; ++pass) {
                gpu.lm_scatter_hidden(src_hidden, rows * lm_hidden_row_bytes, hidden_dst, false);
                for (int r = 1; r < 4; ++r) {
                    std::vector<uint16_t> got(h_hidden.size());
                    checked(hipMemcpyAsync(got.data(), hidden_dst[r], got.size() * 2, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    if (got != h_hidden)
                        throw std::runtime_error("lm_scatter_hidden の結果が一致しません");
                }
                std::array<const float *, 4> d_vals{};
                std::array<const int *, 4> d_ids{};
                std::array<std::vector<float>, 4> h_vals;
                std::array<std::vector<int>, 4> h_ids;
                std::vector<int> expected_ids(rows);
                for (int r = 0; r < 4; ++r) {
                    auto *vp = static_cast<float *>(alloc_e(rows * sizeof(float)));
                    auto *ip = static_cast<int *>(alloc_e(rows * sizeof(int)));
                    h_vals[r].resize(rows);
                    h_ids[r].resize(rows);
                    for (int row = 0; row < rows; ++row) {
                        h_vals[r][row] = float(((row + pass + r) % 7 == 0) ? 10.0f : (row + pass + r) * 0.5f);
                        h_ids[r][row] = r * 30208 + row * 17 + pass;
                    }
                    checked(hipMemcpyAsync(vp, h_vals[r].data(), rows * 4, hipMemcpyHostToDevice, gpu.compute[r]));
                    checked(hipMemcpyAsync(ip, h_ids[r].data(), rows * 4, hipMemcpyHostToDevice, gpu.compute[r]));
                    d_vals[r] = vp;
                    d_ids[r] = ip;
                }
                for (int row = 0; row < rows; ++row) {
                    float best_v = h_vals[0][row];
                    int best_i = h_ids[0][row];
                    for (int r = 1; r < 4; ++r) {
                        if (h_vals[r][row] > best_v || (h_vals[r][row] == best_v && h_ids[r][row] < best_i)) {
                            best_v = h_vals[r][row];
                            best_i = h_ids[r][row];
                        }
                    }
                    expected_ids[row] = best_i;
                }
                auto *out_ids = static_cast<int *>(alloc_e(rows * sizeof(int)));
                gpu.lm_gather_argmax(d_vals, d_ids, rows, out_ids);
                std::vector<int> got_ids(rows);
                checked(hipMemcpyAsync(got_ids.data(), out_ids, rows * 4, hipMemcpyDeviceToHost, gpu.compute[0]));
                checked(hipStreamSynchronize(gpu.compute[0]));
                if (got_ids != expected_ids)
                    throw std::runtime_error("lm_gather_argmax の結果が一致しません");
            }
            constexpr int full_v = hy4_vocab_size;
            constexpr int local_v = full_v / 4;
            constexpr int lrows = 24;
            std::array<const float *, 4> d_logits{};
            std::array<std::vector<float>, 4> h_logits{};
            std::vector<float> expected_logits(size_t(lrows) * full_v);
            for (int r = 0; r < 4; ++r) {
                h_logits[r].resize(size_t(lrows) * local_v);
                for (int row = 0; row < lrows; ++row)
                    for (int c = 0; c < local_v; ++c) {
                        float v = float((r * 1000 + row * 13 + c) % 97) * 0.25f;
                        h_logits[r][size_t(row) * local_v + c] = v;
                        expected_logits[size_t(row) * full_v + r * local_v + c] = v;
                    }
                auto *dp = static_cast<float *>(alloc_e(h_logits[r].size() * sizeof(float)));
                checked(hipMemcpyAsync(dp, h_logits[r].data(), h_logits[r].size() * 4, hipMemcpyHostToDevice,
                                       gpu.compute[r]));
                d_logits[r] = dp;
            }
            auto *out_logits = static_cast<float *>(alloc_e(expected_logits.size() * sizeof(float)));
            gpu.lm_gather_logits(d_logits, lrows, local_v, full_v, out_logits);
            std::vector<float> got_logits(expected_logits.size());
            checked(hipMemcpyAsync(got_logits.data(), out_logits, got_logits.size() * 4, hipMemcpyDeviceToHost,
                                   gpu.compute[0]));
            checked(hipStreamSynchronize(gpu.compute[0]));
            if (got_logits != expected_logits)
                throw std::runtime_error("lm_gather_logits の結果が一致しません");
            (void)arena_extra.value().shutdown();
            gpu.shutdown();
        }
        {
            constexpr size_t elements = 65539, bytes = elements * sizeof(uint16_t);
            Checkpoint model;
            Residency gpu(model, 64);
            gpu.ranks = 4;
            gpu.capture_barrier = std::make_unique<SyncBarrier>(4);
            gpu.tp_size = gpu.ep_size = 2;
            gpu.lm_head_tp = true;
            gpu.physical.fill(0);
            gpu.push = std::string_view(transport) != "peer";
            const bool host = std::string_view(transport) == "host";
            for (int group = 0; group < 2; ++group) {
                gpu.tp_barrier[group] = std::make_unique<SyncBarrier>(2);
                gpu.ep_barrier[group] = std::make_unique<SyncBarrier>(2);
            }
            gpu.all_barrier = std::make_unique<SyncBarrier>(4);
            std::array<uint16_t *, 4> data{};
            std::array<float *, 4> vals{};
            std::array<int *, 4> ids{};
            std::array<int *, 4> out_ids{};
            for (int r = 0; r < gpu.ranks; ++r) {
                if (!host)
                    gpu.peer[r].fill(true);
                if (host) {
                    checked(hipHostMalloc(&gpu.reduce_staging[r], tp_prefill_rows * 3072u * 2u, hipHostMallocPortable));
                    checked(hipHostMalloc(&gpu.lm_staging[r], Residency::lm_staging_bytes(), hipHostMallocPortable));
                }
                size_t total = 3 * (bytes + 256) + 2 * lm_hidden_chunk_bytes + 2 * 4 * lm_argmax_stride +
                               2 * lm_logits_chunk_bytes + 65536;
                auto arena = shelf::gpu::GpuArena::create(0, total);
                if (!arena.ok())
                    throw std::runtime_error(arena.status().message());
                gpu.arenas.push_back(arena.release());
                auto alloc = [&](size_t sz) {
                    auto mem = gpu.arenas.back().allocate_aligned(sz, 256);
                    if (!mem.ok())
                        throw std::runtime_error(mem.status().message());
                    return mem.value().data();
                };
                data[r] = static_cast<uint16_t *>(alloc(bytes));
                gpu.tp_recv[r] = alloc(bytes);
                gpu.ep_recv[r] = alloc(bytes);
                gpu.lm_hidden_buf[r] = alloc(2 * lm_hidden_chunk_bytes);
                gpu.lm_head_recv[r] = alloc(2 * 4 * lm_argmax_stride);
                gpu.lm_logits_recv[r] = alloc(2 * lm_logits_chunk_bytes);
                vals[r] = static_cast<float *>(alloc(64 * sizeof(float)));
                ids[r] = static_cast<int *>(alloc(64 * sizeof(int)));
                out_ids[r] = static_cast<int *>(alloc(64 * sizeof(int)));
                checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
                for (int p = 0; p < 2; ++p)
                    for (auto events : {&gpu.tp_ready, &gpu.tp_done, &gpu.tp_arrived, &gpu.tp_consumed,
                                        &gpu.ep_ready, &gpu.ep_done, &gpu.ep_arrived, &gpu.ep_consumed,
                                        &gpu.lm_ready, &gpu.lm_done, &gpu.lm_arrived, &gpu.lm_consumed})
                        gpu.create_event((*events)[r][p], r);
            }
            TpTeam(gpu).run([&](int r) {
                for (int pass = 0; pass < 8; ++pass) {
                    uint16_t bits = std::bit_cast<uint32_t>(float(pass + r + 1)) >> 16;
                    std::vector<uint16_t> values(elements, bits);
                    checked(hipMemcpyAsync(data[r], values.data(), bytes, hipMemcpyHostToDevice,
                                           gpu.compute[r]));
                    gpu.tp_sum(data[r], r, bytes);
                    gpu.ep_reduce(data[r], r, bytes);
                    std::vector<float> hv(16);
                    std::vector<int> hi(16), expected_ids(16);
                    for (int row = 0; row < 16; ++row) {
                        hv[row] = float((row + pass + r) % 4 == 0 ? 50.0f : (r + 1) * 1.0f);
                        hi[row] = r * 30208 + row;
                        float best_v = -1e9f;
                        int best_i = 0;
                        for (int t = 0; t < 4; ++t) {
                            float v = float((row + pass + t) % 4 == 0 ? 50.0f : (t + 1) * 1.0f);
                            int id = t * 30208 + row;
                            if (v > best_v || (v == best_v && id < best_i)) {
                                best_v = v;
                                best_i = id;
                            }
                        }
                        expected_ids[row] = best_i;
                    }
                    checked(hipMemcpyAsync(vals[r], hv.data(), 16 * 4, hipMemcpyHostToDevice, gpu.compute[r]));
                    checked(hipMemcpyAsync(ids[r], hi.data(), 16 * 4, hipMemcpyHostToDevice, gpu.compute[r]));
                    gpu.tp_argmax(vals[r], ids[r], out_ids[r], r, 16);
                    std::vector<int> got_ids(16);
                    checked(hipMemcpyAsync(got_ids.data(), out_ids[r], 16 * 4, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipMemcpyAsync(values.data(), data[r], bytes, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    uint16_t expected = std::bit_cast<uint32_t>(float(4 * pass + 10)) >> 16;
                    if (!std::all_of(values.begin(), values.end(), [&](auto value) { return value == expected; }))
                        throw std::runtime_error("分離バッファ併用時の TP/EP 合算値が不正です");
                    if (got_ids != expected_ids)
                        throw std::runtime_error("tp_argmax の結果が一致しません");
                    gpu.tp_broadcast_ids(ids[r], r, 16);
                    checked(hipMemcpyAsync(got_ids.data(), ids[r], 16 * sizeof(int), hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    for (int row = 0; row < 16; ++row)
                        if (got_ids[row] != row)
                            throw std::runtime_error("tp_broadcast_ids の結果が一致しません");
                }
            });
            gpu.shutdown();
        }
    }
    unsetenv("SHELF_HY4_EP_TRANSPORT");
}

void check_tp4_collectives() {
    using namespace shelf::hy4;
    constexpr size_t small_elements = 65539;
    constexpr size_t large_elements = 1200000;
    constexpr size_t max_bytes = large_elements * sizeof(uint16_t);
    constexpr size_t max_f32_bytes = large_elements * sizeof(float);
    constexpr size_t recv_bytes = std::max<size_t>(6u << 20, 3u * ((tp_prefill_rows * 3072u * 2u) / 4u));
    constexpr int logit_rows = 4;
    constexpr int local_vocab = 64;
    constexpr size_t full_logits_bytes = size_t(logit_rows) * 4u * size_t(local_vocab) * sizeof(float);
    Checkpoint model;
    Residency gpu(model, 64);
    gpu.ranks = 4;
    gpu.capture_barrier = std::make_unique<SyncBarrier>(4);
    gpu.tp_size = 4;
    gpu.ep_size = 1;
    gpu.lm_head_tp = true;
    gpu.physical.fill(0);
    gpu.tp_barrier[0] = std::make_unique<SyncBarrier>(4);
    gpu.all_barrier = std::make_unique<SyncBarrier>(4);
    std::array<uint16_t *, 4> data{};
    std::array<float *, 4> f32_data{}, local_vals{}, local_logits{}, full_logits{};
    std::array<int *, 4> local_ids{}, tokens_out{};
    for (int r = 0; r < gpu.ranks; ++r) {
        size_t extra_lm = 2 * 4 * lm_argmax_stride + (r == 0 ? 2 * lm_logits_chunk_bytes : 0);
        auto arena = shelf::gpu::GpuArena::create(0, max_bytes + max_f32_bytes + recv_bytes + full_logits_bytes + extra_lm + 65536);
        if (!arena.ok())
            throw std::runtime_error(arena.status().message());
        gpu.arenas.push_back(arena.release());
        auto allocate = [&](size_t size) {
            auto memory = gpu.arenas.back().allocate_aligned(size, 256);
            if (!memory.ok())
                throw std::runtime_error(memory.status().message());
            return memory.value().data();
        };
        data[r] = static_cast<uint16_t *>(allocate(max_bytes));
        f32_data[r] = static_cast<float *>(allocate(max_f32_bytes));
        gpu.tp_recv[r] = allocate(recv_bytes);
        gpu.lm_head_recv[r] = allocate(2 * 4 * lm_argmax_stride);
        if (r == 0)
            gpu.lm_logits_recv[0] = allocate(2 * lm_logits_chunk_bytes);
        local_vals[r] = static_cast<float *>(allocate(logit_rows * sizeof(float)));
        local_ids[r] = static_cast<int *>(allocate(logit_rows * sizeof(int)));
        tokens_out[r] = static_cast<int *>(allocate(logit_rows * sizeof(int)));
        local_logits[r] = static_cast<float *>(allocate(logit_rows * local_vocab * sizeof(float)));
        full_logits[r] = static_cast<float *>(allocate(full_logits_bytes));
        checked(hipHostMalloc(&gpu.reduce_staging[r], tp_prefill_rows * 3072u * 2u));
        checked(hipHostMalloc(&gpu.lm_staging[r], Residency::lm_staging_bytes(), hipHostMallocPortable));
        checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
        for (auto events : {&gpu.tp_ready, &gpu.tp_done, &gpu.tp_arrived, &gpu.tp_consumed, &gpu.tp_ag_done,
                            &gpu.lm_ready, &gpu.lm_done, &gpu.lm_arrived, &gpu.lm_consumed})
            for (auto &event : (*events)[r])
                gpu.create_event(event, r);
    }
    struct Mode {
        bool push;
        bool all_peer;
        bool mixed;
    };
    const std::array<Mode, 4> modes{{
        {true, true, false},
        {false, true, false},
        {true, false, false},
        {false, false, true},
    }};
    for (const auto &mode : modes) {
        gpu.push = mode.push;
        for (int r = 0; r < 4; ++r) {
            gpu.peer[r].fill(mode.all_peer || mode.mixed);
            if (mode.mixed) {
                gpu.peer[0][1] = gpu.peer[1][0] = false;
            }
            gpu.peer[r][r] = true;
        }
        TpTeam(gpu).run([&](int r) {
            for (size_t elements : {small_elements, large_elements}) {
                const size_t bytes = elements * sizeof(uint16_t);
                for (int pass = 0; pass < 3; ++pass) {
                    std::vector<uint16_t> values(elements);
                    for (size_t idx = 0; idx < elements; ++idx) {
                        float v = float((pass + r + 1) + int(idx % 5));
                        values[idx] = std::bit_cast<uint32_t>(v) >> 16;
                    }
                    checked(hipMemcpyAsync(data[r], values.data(), bytes, hipMemcpyHostToDevice,
                                           gpu.compute[r]));
                    gpu.tp_sum(data[r], r, bytes);
                    checked(hipMemcpyAsync(values.data(), data[r], bytes, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    for (size_t idx = 0; idx < elements; ++idx) {
                        float expected_sum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            uint16_t bf = std::bit_cast<uint32_t>(float((pass + k + 1) + int(idx % 5))) >> 16;
                            expected_sum += std::bit_cast<float>(uint32_t(bf) << 16);
                        }
                        uint16_t expected = std::bit_cast<uint32_t>(expected_sum) >> 16;
                        if (values[idx] != expected) {
                            char buf[160];
                            std::snprintf(buf, sizeof(buf),
                                          "TP=4 不一致 push=%d peer=%d mixed=%d elems=%zu pass=%d idx=%zu got=0x%04x exp=0x%04x",
                                          int(mode.push), int(mode.all_peer), int(mode.mixed), elements, pass,
                                          idx, values[idx], expected);
                            throw std::runtime_error(buf);
                        }
                    }
                    std::vector<float> f32_in(elements);
                    for (size_t idx = 0; idx < elements; ++idx) {
                        float sign = (r & 1) ? -1.0f : 1.0f;
                        f32_in[idx] = sign * 1024.0f + float((pass + r + 1) + int(idx % 5)) * 0.25f;
                    }
                    checked(hipMemcpyAsync(f32_data[r], f32_in.data(), elements * sizeof(float),
                                           hipMemcpyHostToDevice, gpu.compute[r]));
                    gpu.tp_sum_f32(data[r], f32_data[r], r, bytes);
                    checked(hipMemcpyAsync(values.data(), data[r], bytes, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    for (size_t idx = 0; idx < elements; ++idx) {
                        float expected_sum = 0.0f;
                        for (int k = 0; k < 4; ++k) {
                            float sign = (k & 1) ? -1.0f : 1.0f;
                            expected_sum += sign * 1024.0f + float((pass + k + 1) + int(idx % 5)) * 0.25f;
                        }
                        uint16_t expected = std::bit_cast<uint32_t>(expected_sum) >> 16;
                        if (values[idx] != expected) {
                            char buf[160];
                            std::snprintf(buf, sizeof(buf),
                                          "TP=4 F32 不一致 push=%d peer=%d mixed=%d elems=%zu pass=%d idx=%zu got=0x%04x exp=0x%04x",
                                          int(mode.push), int(mode.all_peer), int(mode.mixed), elements, pass,
                                          idx, values[idx], expected);
                            throw std::runtime_error(buf);
                        }
                    }
                }
            }
            std::array<float, logit_rows> vals{};
            std::array<int, logit_rows> ids{};
            for (int row = 0; row < logit_rows; ++row) {
                int winner = (row + 2) % 4;
                vals[row] = (r == winner) ? 10.0f + float(row) : float(r + row);
                ids[row] = r * 100 + row;
            }
            vals[0] = (r == 1 || r == 3) ? 25.0f : 1.0f;
            ids[0] = (r == 1) ? 150 : (r == 3 ? 350 : r * 100);
            checked(hipMemcpyAsync(local_vals[r], vals.data(), logit_rows * sizeof(float),
                                   hipMemcpyHostToDevice, gpu.compute[r]));
            checked(hipMemcpyAsync(local_ids[r], ids.data(), logit_rows * sizeof(int),
                                   hipMemcpyHostToDevice, gpu.compute[r]));
            gpu.tp_argmax(local_vals[r], local_ids[r], tokens_out[r], r, logit_rows);
            std::array<int, logit_rows> out_ids{};
            checked(hipMemcpyAsync(out_ids.data(), tokens_out[r], logit_rows * sizeof(int),
                                   hipMemcpyDeviceToHost, gpu.compute[r]));
            std::vector<float> slice(size_t(logit_rows) * local_vocab);
            for (int row = 0; row < logit_rows; ++row)
                for (int j = 0; j < local_vocab; ++j)
                    slice[size_t(row) * local_vocab + j] = float(row * 1000 + r * local_vocab + j);
            checked(hipMemcpyAsync(local_logits[r], slice.data(), slice.size() * sizeof(float),
                                   hipMemcpyHostToDevice, gpu.compute[r]));
            gpu.tp_gather_logits(local_logits[r], full_logits[r], r, logit_rows, local_vocab, 4 * local_vocab);
            std::vector<float> gathered(size_t(logit_rows) * 4u * local_vocab);
            if (r == 0)
                checked(hipMemcpyAsync(gathered.data(), full_logits[0], gathered.size() * sizeof(float),
                                       hipMemcpyDeviceToHost, gpu.compute[0]));
            checked(hipStreamSynchronize(gpu.compute[r]));
            if (out_ids[0] != 150)
                throw std::runtime_error("TP=4 argmax の同値判定が不正です");
            for (int row = 1; row < logit_rows; ++row)
                if (out_ids[row] != ((row + 2) % 4) * 100 + row)
                    throw std::runtime_error("TP=4 argmax の結果が不正です");
            if (r == 0)
                for (int row = 0; row < logit_rows; ++row)
                    for (int col = 0; col < 4 * local_vocab; ++col)
                        if (gathered[size_t(row) * 4u * local_vocab + col] != float(row * 1000 + col))
                            throw std::runtime_error("TP=4 logits gather の結果が不正です");
        });
    }
    gpu.shutdown();
}

void check_tp4_reduce_argmax_war() {
    using namespace shelf::hy4;
    constexpr int rows = 6;
    constexpr size_t moe_elements = size_t(rows) * 1536u;
    constexpr size_t moe_bf16_bytes = moe_elements * sizeof(uint16_t);
    constexpr size_t moe_f32_bytes = moe_elements * sizeof(float);
    constexpr size_t recv_bytes = 12u << 20;
    Checkpoint model;
    Residency gpu(model, 64);
    gpu.ranks = 4;
    gpu.capture_barrier = std::make_unique<SyncBarrier>(4);
    gpu.tp_size = 4;
    gpu.ep_size = 1;
    gpu.lm_head_tp = true;
    gpu.physical.fill(0);
    gpu.tp_barrier[0] = std::make_unique<SyncBarrier>(4);
    gpu.all_barrier = std::make_unique<SyncBarrier>(4);
    std::array<uint16_t *, 4> bf16_out{};
    std::array<float *, 4> f32_in{}, local_vals{};
    std::array<int *, 4> local_ids{}, tokens_out{};
    for (int r = 0; r < gpu.ranks; ++r) {
        auto arena = shelf::gpu::GpuArena::create(
            0, moe_bf16_bytes + moe_f32_bytes + recv_bytes + 2 * 4 * lm_argmax_stride + 65536);
        if (!arena.ok())
            throw std::runtime_error(arena.status().message());
        gpu.arenas.push_back(arena.release());
        auto allocate = [&](size_t size) {
            auto memory = gpu.arenas.back().allocate_aligned(size, 256);
            if (!memory.ok())
                throw std::runtime_error(memory.status().message());
            return memory.value().data();
        };
        bf16_out[r] = static_cast<uint16_t *>(allocate(moe_bf16_bytes));
        f32_in[r] = static_cast<float *>(allocate(moe_f32_bytes));
        gpu.tp_recv[r] = allocate(recv_bytes);
        gpu.lm_head_recv[r] = allocate(2 * 4 * lm_argmax_stride);
        local_vals[r] = static_cast<float *>(allocate(rows * sizeof(float)));
        local_ids[r] = static_cast<int *>(allocate(rows * sizeof(int)));
        tokens_out[r] = static_cast<int *>(allocate(rows * sizeof(int)));
        checked(hipHostMalloc(&gpu.reduce_staging[r], tp_prefill_rows * 3072u * 2u));
        checked(hipHostMalloc(&gpu.lm_staging[r], Residency::lm_staging_bytes(), hipHostMallocPortable));
        checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
        for (auto events : {&gpu.tp_ready, &gpu.tp_done, &gpu.tp_arrived, &gpu.tp_consumed, &gpu.tp_ag_done,
                            &gpu.lm_ready, &gpu.lm_done, &gpu.lm_arrived, &gpu.lm_consumed})
            for (auto &event : (*events)[r])
                gpu.create_event(event, r);
    }
    struct Mode {
        bool push;
        bool all_peer;
        bool mixed;
    };
    const std::array<Mode, 4> modes{{
        {true, true, false},
        {false, true, false},
        {true, false, false},
        {false, false, true},
    }};
    for (const auto &mode : modes) {
        gpu.push = mode.push;
        for (int r = 0; r < 4; ++r) {
            gpu.peer[r].fill(mode.all_peer || mode.mixed);
            if (mode.mixed)
                gpu.peer[0][1] = gpu.peer[1][0] = false;
            gpu.peer[r][r] = true;
        }
        TpTeam(gpu).run([&](int r) {
            for (int pass = 0; pass < 16; ++pass) {
                if (pass == 8) {
                    std::vector<float> flip_in(moe_elements, float(r + 1));
                    checked(hipMemcpyAsync(f32_in[r], flip_in.data(), moe_f32_bytes, hipMemcpyHostToDevice,
                                           gpu.compute[r]));
                    gpu.tp_sum_f32(bf16_out[r], f32_in[r], r, moe_bf16_bytes);
                    checked(hipStreamSynchronize(gpu.compute[r]));
                }
                std::vector<float> host_f32(moe_elements);
                for (size_t idx = 0; idx < moe_elements; ++idx)
                    host_f32[idx] = float((pass + r + 1) * 0.5f + float(idx % 17) * 0.25f);
                std::array<float, rows> vals{};
                std::array<int, rows> ids{};
                for (int row = 0; row < rows; ++row) {
                    int winner = (pass + row) % 4;
                    vals[row] = (r == winner) ? 100.0f + float(row + pass) : float(r + row);
                    ids[row] = r * 1000 + pass * 10 + row;
                }
                checked(hipMemcpyAsync(f32_in[r], host_f32.data(), moe_f32_bytes, hipMemcpyHostToDevice,
                                       gpu.compute[r]));
                checked(hipMemcpyAsync(local_vals[r], vals.data(), rows * sizeof(float), hipMemcpyHostToDevice,
                                       gpu.compute[r]));
                checked(hipMemcpyAsync(local_ids[r], ids.data(), rows * sizeof(int), hipMemcpyHostToDevice,
                                       gpu.compute[r]));
                gpu.tp_sum_f32(bf16_out[r], f32_in[r], r, moe_bf16_bytes);
                gpu.tp_argmax(local_vals[r], local_ids[r], tokens_out[r], r, rows);
                std::vector<uint16_t> out_bf16(moe_elements);
                std::array<int, rows> out_tokens{};
                checked(hipMemcpyAsync(out_bf16.data(), bf16_out[r], moe_bf16_bytes, hipMemcpyDeviceToHost,
                                       gpu.compute[r]));
                checked(hipMemcpyAsync(out_tokens.data(), tokens_out[r], rows * sizeof(int),
                                       hipMemcpyDeviceToHost, gpu.compute[r]));
                checked(hipStreamSynchronize(gpu.compute[r]));
                for (size_t idx = 0; idx < moe_elements; ++idx) {
                    float expected_sum = 0.0f;
                    for (int k = 0; k < 4; ++k)
                        expected_sum += float((pass + k + 1) * 0.5f + float(idx % 17) * 0.25f);
                    uint16_t expected = std::bit_cast<uint32_t>(expected_sum) >> 16;
                    if (out_bf16[idx] != expected)
                        throw std::runtime_error("TP=4 6行 F32 reduction と tp_argmax 連続実行で reduction 値が破損しました");
                }
                for (int row = 0; row < rows; ++row) {
                    int winner = (pass + row) % 4;
                    if (out_tokens[row] != winner * 1000 + pass * 10 + row)
                        throw std::runtime_error("TP=4 6行 F32 reduction と tp_argmax 連続実行で argmax 値が破損しました");
                }
            }
        });
    }
    gpu.shutdown();
}

void check_bcast_and_kernels() {
    using namespace shelf::hy4;
    {
        unsetenv("SHELF_HY4_EAGER_GPU_BARRIER");
        if (!Residency::resolve_eager_gpu_barrier())
            throw std::runtime_error("既定の collective 設定が不正です");
        setenv("SHELF_HY4_EAGER_GPU_BARRIER", "0", 1);
        if (Residency::resolve_eager_gpu_barrier())
            throw std::runtime_error("無効化時の collective 設定が不正です");
        setenv("SHELF_HY4_EAGER_GPU_BARRIER", "1", 1);
        if (!Residency::resolve_eager_gpu_barrier())
            throw std::runtime_error("有効化時の collective 設定が不正です");
        setenv("SHELF_HY4_EAGER_GPU_BARRIER", "invalid", 1);
        bool threw = false;
        try {
            (void)Residency::resolve_eager_gpu_barrier();
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        unsetenv("SHELF_HY4_EAGER_GPU_BARRIER");
        if (!threw)
            throw std::runtime_error("不正な SHELF_HY4_EAGER_GPU_BARRIER が拒否されません");
    }
    {
        constexpr size_t count = 4099;
        std::vector<float> f0(count), f1(count);
        for (size_t i = 0; i < count; ++i) {
            f0[i] = 1024.0f + float(int(i % 17) - 8) * 0.25f;
            f1[i] = -1024.0f + float(int(i % 13) - 6) * 0.5f;
        }
        float *df0 = nullptr, *df1 = nullptr;
        uint16_t *dout = nullptr;
        checked(hipMalloc(&df0, count * 4));
        checked(hipMalloc(&df1, count * 4));
        checked(hipMalloc(&dout, count * 2));
        checked(hipMemcpy(df0, f0.data(), count * 4, hipMemcpyHostToDevice));
        checked(hipMemcpy(df1, f1.data(), count * 4, hipMemcpyHostToDevice));
        tp_add_f32_to_bf16(dout, df0, df1, count);
        std::vector<uint16_t> out(count);
        checked(hipMemcpy(out.data(), dout, count * 2, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            const uint16_t exp = std::bit_cast<uint32_t>(f0[i] + f1[i]) >> 16;
            if (out[i] != exp)
                throw std::runtime_error("tp_add_f32_to_bf16 の結果が一致しません");
        }
        std::array<void *, 4> copies{dout};
        for (size_t i = 1; i < copies.size(); ++i)
            checked(hipMalloc(&copies[i], count * sizeof(uint16_t)));
        tp_add_f32_to_bf16(copies[0], df0, df1, count, nullptr, copies[1]);
        for (int r : {0, 1}) {
            checked(hipMemcpy(out.data(), copies[r], count * sizeof(uint16_t), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i)
                if (out[i] != uint16_t(std::bit_cast<uint32_t>(f0[i] + f1[i]) >> 16))
                    throw std::runtime_error("TP 部分和のローカル出力と EP への転送結果が一致しません");
        }
        for (size_t length : {2048u, 2047u}) {
            peer_copy_pair(copies[2], df0, copies[3], df1, length * sizeof(float), nullptr);
            std::vector<float> actual(length);
            for (int i : {0, 1}) {
                checked(hipMemcpy(actual.data(), copies[i + 2], length * sizeof(float), hipMemcpyDeviceToHost));
                const auto &expected = i ? f1 : f0;
                if (!std::equal(actual.begin(), actual.end(), expected.begin()))
                    throw std::runtime_error("同じ peer への 2 入力の転送結果が一致しません");
            }
        }
        std::array<const void *, 4> sources{df0, df1, df0, df1};
        if (!tp4_sum_to_four(copies, sources, count, nullptr))
            throw std::runtime_error("整列した 4 宛先の合算が拒否されました");
        for (void *dst : copies) {
            checked(hipMemcpy(out.data(), dst, count * sizeof(uint16_t), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i) {
                const float expected = ((f0[i] + f1[i]) + f0[i]) + f1[i];
                if (out[i] != uint16_t(std::bit_cast<uint32_t>(expected) >> 16))
                    throw std::runtime_error("4 宛先の合算順序または末尾が一致しません");
            }
        }
        auto unaligned = copies;
        unaligned[0] = dout + 1;
        if (tp4_sum_to_four(unaligned, sources, count - 1, nullptr))
            throw std::runtime_error("非整列の出力でベクトル合算を選択しました");
        const std::array<void *, 3> slices{copies[1], copies[2], copies[3]};
        const std::array<const float *, 3> inputs{df0, df1, df0 + 4};
        for (size_t length : {2048u, 2047u}) {
            tp4_scatter_slices(slices, inputs, length, nullptr);
            std::vector<float> values(length);
            for (int i = 0; i < 3; ++i) {
                checked(hipMemcpy(values.data(), slices[i], length * sizeof(float), hipMemcpyDeviceToHost));
                const auto *expected = i == 0 ? f0.data() : (i == 1 ? f1.data() : f0.data() + 4);
                if (!std::equal(values.begin(), values.end(), expected))
                    throw std::runtime_error("3 方向に分割した FP32 転送が一致しません");
            }
        }
        for (size_t i = 1; i < copies.size(); ++i)
            checked(hipFree(copies[i]));
        checked(hipFree(dout));
        checked(hipFree(df1));
        checked(hipFree(df0));
    }
    {
        constexpr size_t bytes = 131079;
        std::vector<uint8_t> src(bytes);
        for (size_t i = 0; i < bytes; ++i)
            src[i] = uint8_t((i * 73 + 19) & 0xff);
        uint8_t *d_src = nullptr, *d0 = nullptr, *d1 = nullptr, *d2 = nullptr;
        checked(hipMalloc(&d_src, bytes));
        checked(hipMalloc(&d0, bytes));
        checked(hipMalloc(&d1, bytes));
        checked(hipMalloc(&d2, bytes));
        checked(hipMemcpy(d_src, src.data(), bytes, hipMemcpyHostToDevice));
        peer_copy_3(d0, d1, d2, d_src, bytes);
        for (uint8_t *dst : {d0, d1, d2}) {
            std::vector<uint8_t> got(bytes);
            checked(hipMemcpy(got.data(), dst, bytes, hipMemcpyDeviceToHost));
            if (got != src)
                throw std::runtime_error("peer_copy_3 の結果が一致しません");
        }
        constexpr size_t length = bytes - 11;
        for (uint8_t *dst : {d0, d1, d2})
            checked(hipMemset(dst, 0xa5, bytes));
        peer_copy_3(d0 + 3, d1 + 3, d2 + 3, d_src + 1, length);
        std::vector<uint8_t> expected(bytes, 0xa5), actual(bytes);
        std::copy_n(src.begin() + 1, length, expected.begin() + 3);
        for (uint8_t *dst : {d0, d1, d2}) {
            checked(hipMemcpy(actual.data(), dst, bytes, hipMemcpyDeviceToHost));
            if (actual != expected)
                throw std::runtime_error("非整列の 3 宛先コピーで転送範囲が一致しません");
        }
        peer_copy(d0 + 3, d_src + 5, length);
        std::copy_n(src.begin() + 5, length, expected.begin() + 3);
        checked(hipMemcpy(actual.data(), d0, bytes, hipMemcpyDeviceToHost));
        if (actual != expected)
            throw std::runtime_error("非整列の peer コピーで転送範囲が一致しません");
        checked(hipFree(d2));
        checked(hipFree(d1));
        checked(hipFree(d0));
        checked(hipFree(d_src));
    }
    {
        constexpr size_t count = 65539;
        std::vector<uint16_t> a(count), b(count), out(count);
        for (size_t i = 0; i < count; ++i) {
            a[i] = std::bit_cast<uint32_t>(float((i % 13) + 1) * 0.5f) >> 16;
            b[i] = std::bit_cast<uint32_t>(float((i % 7) + 2) * 0.25f) >> 16;
        }
        uint16_t *da = nullptr, *db = nullptr, *dout = nullptr;
        checked(hipMalloc(&da, count * 2));
        checked(hipMalloc(&db, count * 2));
        checked(hipMalloc(&dout, count * 2));
        checked(hipMemcpy(da, a.data(), count * 2, hipMemcpyHostToDevice));
        checked(hipMemcpy(db, b.data(), count * 2, hipMemcpyHostToDevice));
        tp_add_bf16_out(dout, da, db, count * 2);
        checked(hipMemcpy(out.data(), dout, count * 2, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            float fa = std::bit_cast<float>(uint32_t(a[i]) << 16);
            float fb = std::bit_cast<float>(uint32_t(b[i]) << 16);
            uint16_t exp = std::bit_cast<uint32_t>(fa + fb) >> 16;
            if (out[i] != exp)
                throw std::runtime_error("tp_add_bf16_out の結果が一致しません");
        }
        checked(hipFree(dout));
        checked(hipFree(db));
        checked(hipFree(da));
    }
    {
        constexpr size_t routed_elems = 16 * 1536;
        constexpr size_t shared_elems = 64 * 3072;
        constexpr size_t routed_bytes = routed_elems * 2;
        constexpr size_t routed_f32_bytes = routed_elems * 4;
        constexpr size_t shared_bytes = shared_elems * 2;
        constexpr size_t recv_bytes = 24u << 20;
        Checkpoint model;
        Residency gpu(model, 64);
        gpu.ranks = 4;
        gpu.capture_barrier = std::make_unique<SyncBarrier>(4);
        gpu.tp_size = 4;
        gpu.ep_size = 1;
        gpu.physical.fill(0);
        gpu.tp_barrier[0] = std::make_unique<SyncBarrier>(4);
        gpu.all_barrier = std::make_unique<SyncBarrier>(4);
        std::array<uint16_t *, 4> routed{}, shared{};
        std::array<float *, 4> routed_f32{};
        for (int r = 0; r < 4; ++r) {
            auto arena = shelf::gpu::GpuArena::create(
                0, routed_bytes + routed_f32_bytes + shared_bytes + recv_bytes + 65536);
            if (!arena.ok())
                throw std::runtime_error(arena.status().message());
            gpu.arenas.push_back(arena.release());
            auto alloc = [&](size_t sz) {
                auto m = gpu.arenas.back().allocate_aligned(sz, 256);
                if (!m.ok())
                    throw std::runtime_error(m.status().message());
                return m.value().data();
            };
            routed[r] = static_cast<uint16_t *>(alloc(routed_bytes));
            routed_f32[r] = static_cast<float *>(alloc(routed_f32_bytes));
            shared[r] = static_cast<uint16_t *>(alloc(shared_bytes));
            gpu.tp_recv[r] = alloc(recv_bytes);
            checked(hipHostMalloc(&gpu.reduce_staging[r], tp_prefill_rows * 3072u * 2u));
            checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
            checked(hipStreamCreateWithFlags(&gpu.local_expert[r], hipStreamNonBlocking));
            gpu.create_event(gpu.local_ready[r], r);
            gpu.create_event(gpu.local_done[r], r);
            for (int owner = 0; owner < 4; ++owner)
                gpu.create_event(gpu.bcast_ready[r][owner], r);
            for (auto events : {&gpu.tp_ready, &gpu.tp_done, &gpu.tp_arrived, &gpu.tp_consumed, &gpu.tp_ag_done})
                for (auto &event : (*events)[r])
                    gpu.create_event(event, r);
        }
        for (int mode_idx = 0; mode_idx < 3; ++mode_idx) {
            gpu.push = mode_idx != 1;
            for (int r = 0; r < 4; ++r) {
                gpu.peer[r].fill(mode_idx != 2);
                gpu.peer[r][r] = true;
            }
            TpTeam(gpu).run([&](int r) {
                for (int layer = 1; layer <= 8; ++layer) {
                    const int owner = shared_expert_owner_rank(layer, r, 4);
                    std::vector<float> h_routed(routed_elems);
                    for (size_t i = 0; i < routed_elems; ++i)
                        h_routed[i] = float((layer + r + int(i % 7)) * 0.5f);
                    std::vector<uint16_t> h_shared(shared_elems, 0u);
                    if (r == owner) {
                        for (size_t i = 0; i < shared_elems; ++i)
                            h_shared[i] = std::bit_cast<uint32_t>(float((layer * 3 + int(i % 11)) * 0.25f)) >> 16;
                    }
                    checked(hipMemcpyAsync(routed_f32[r], h_routed.data(), routed_f32_bytes, hipMemcpyHostToDevice,
                                           gpu.compute[r]));
                    checked(hipMemcpyAsync(shared[r], h_shared.data(), shared_bytes, hipMemcpyHostToDevice,
                                           gpu.compute[r]));
                    uint16_t *bcast_ptr = shared[r];
                    gpu.tp_sum_f32_bcast(routed[r], routed_f32[r], bcast_ptr, shared_bytes, owner, r, routed_bytes);
                    std::vector<uint16_t> got_routed(routed_elems), got_shared(shared_elems);
                    checked(hipMemcpyAsync(got_routed.data(), routed[r], routed_bytes, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipMemcpyAsync(got_shared.data(), bcast_ptr, shared_bytes, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    for (size_t i = 0; i < routed_elems; ++i) {
                        float sum = 0.0f;
                        for (int k = 0; k < 4; ++k)
                            sum += float((layer + k + int(i % 7)) * 0.5f);
                        if (got_routed[i] != (std::bit_cast<uint32_t>(sum) >> 16))
                            throw std::runtime_error("TP=4 tp_sum_f32_bcast の routed 合算が一致しません");
                    }
                    for (size_t i = 0; i < shared_elems; ++i) {
                        uint16_t exp = std::bit_cast<uint32_t>(float((layer * 3 + int(i % 11)) * 0.25f)) >> 16;
                        if (got_shared[i] != exp)
                            throw std::runtime_error("TP=4 tp_sum_f32_bcast の shared 配信が一致しません");
                    }
                }
            });
        }
        gpu.push = true;
        for (int r = 0; r < 4; ++r)
            gpu.peer[r].fill(true);
        TpTeam(gpu).run([&](int r) {
            for (size_t test_elems : {size_t(16 * 3072), shared_elems}) {
                const size_t test_bytes = test_elems * 2;
                for (int layer = 1; layer <= 8; ++layer) {
                    const int owner = shared_expert_owner_rank(layer, r, 4);
                    std::vector<uint16_t> h_shared(test_elems, 0u);
                    if (r == owner) {
                        for (size_t i = 0; i < test_elems; ++i)
                            h_shared[i] = std::bit_cast<uint32_t>(float((layer * 5 + int(i % 13)) * 0.25f)) >> 16;
                        checked(hipEventSynchronize(gpu.local_done[r]));
                        checked(hipMemcpyAsync(shared[r], h_shared.data(), test_bytes, hipMemcpyHostToDevice,
                                               gpu.local_expert[r]));
                    } else {
                        checked(hipMemcpyAsync(shared[r], h_shared.data(), test_bytes, hipMemcpyHostToDevice,
                                               gpu.compute[r]));
                    }
                    gpu.tp_bcast_shared_async(shared[r], test_bytes, owner, r);
                    gpu.tp_barrier[0]->arrive_and_wait();
                    checked(hipStreamWaitEvent(gpu.compute[r], gpu.local_done[owner], 0));
                    std::vector<uint16_t> got_shared(test_elems);
                    checked(hipMemcpyAsync(got_shared.data(), shared[r], test_bytes, hipMemcpyDeviceToHost,
                                           gpu.compute[r]));
                    checked(hipStreamSynchronize(gpu.compute[r]));
                    for (size_t i = 0; i < test_elems; ++i) {
                        uint16_t exp = std::bit_cast<uint32_t>(float((layer * 5 + int(i % 13)) * 0.25f)) >> 16;
                        if (got_shared[i] != exp)
                            throw std::runtime_error("TP=4 tp_bcast_shared_async の shared 配信が一致しません");
                    }
                }
            }
        });
        gpu.shutdown();
    }
    {
        constexpr size_t routed_elems = 16 * 1536;
        constexpr size_t shared_elems = 16 * 3072;
        constexpr size_t routed_bytes = routed_elems * 2;
        constexpr size_t routed_f32_bytes = routed_elems * 4;
        constexpr size_t shared_bytes = shared_elems * 2;
        constexpr size_t recv_bytes = 24u << 20;
        Checkpoint model;
        Residency gpu(model, 64);
        gpu.ranks = 4;
        gpu.capture_barrier = std::make_unique<SyncBarrier>(4);
        gpu.tp_size = 2;
        gpu.ep_size = 2;
        gpu.physical.fill(0);
        for (int g = 0; g < 2; ++g) {
            gpu.tp_barrier[g] = std::make_unique<SyncBarrier>(2);
            gpu.ep_barrier[g] = std::make_unique<SyncBarrier>(2);
        }
        gpu.all_barrier = std::make_unique<SyncBarrier>(4);
        std::array<uint16_t *, 4> routed{}, shared{};
        std::array<float *, 4> routed_f32{};
        for (int r = 0; r < 4; ++r) {
            gpu.peer[r].fill(true);
            auto arena = shelf::gpu::GpuArena::create(
                0, routed_bytes + routed_f32_bytes + shared_bytes + recv_bytes + (12u << 20) + 65536);
            if (!arena.ok())
                throw std::runtime_error(arena.status().message());
            gpu.arenas.push_back(arena.release());
            auto alloc = [&](size_t sz) {
                auto m = gpu.arenas.back().allocate_aligned(sz, 256);
                if (!m.ok())
                    throw std::runtime_error(m.status().message());
                return m.value().data();
            };
            routed[r] = static_cast<uint16_t *>(alloc(routed_bytes));
            routed_f32[r] = static_cast<float *>(alloc(routed_f32_bytes));
            shared[r] = static_cast<uint16_t *>(alloc(shared_bytes));
            gpu.tp_recv[r] = alloc(recv_bytes);
            gpu.ep_recv[r] = alloc(12u << 20);
            checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
            for (auto events : {&gpu.tp_ready, &gpu.tp_done, &gpu.tp_arrived, &gpu.tp_consumed,
                                &gpu.ep_ready, &gpu.ep_done, &gpu.ep_arrived, &gpu.ep_consumed})
                for (auto &event : (*events)[r])
                    gpu.create_event(event, r);
        }
        gpu.push = true;
        TpTeam(gpu).run([&](int r) {
            for (int layer = 1; layer <= 6; ++layer) {
                const int owner = shared_expert_owner_rank(layer, r, 2);
                std::vector<float> h_routed(routed_elems);
                for (size_t i = 0; i < routed_elems; ++i)
                    h_routed[i] = float((layer + r + 1) * 0.5f);
                std::vector<uint16_t> h_shared(shared_elems, 0u);
                if (r == owner) {
                    for (size_t i = 0; i < shared_elems; ++i)
                        h_shared[i] = std::bit_cast<uint32_t>(float((layer * 5 + int(i % 9)) * 0.25f)) >> 16;
                }
                checked(hipMemcpyAsync(routed_f32[r], h_routed.data(), routed_f32_bytes, hipMemcpyHostToDevice,
                                       gpu.compute[r]));
                checked(hipMemcpyAsync(shared[r], h_shared.data(), shared_bytes, hipMemcpyHostToDevice,
                                       gpu.compute[r]));
                uint16_t *bcast_ptr = shared[r];
                gpu.tp_sum_f32_bcast(routed[r], routed_f32[r], bcast_ptr, shared_bytes, owner, r, routed_bytes);
                gpu.ep_reduce(routed[r], r, routed_bytes);
                std::vector<uint16_t> got_routed(routed_elems), got_shared(shared_elems);
                checked(hipMemcpyAsync(got_routed.data(), routed[r], routed_bytes, hipMemcpyDeviceToHost,
                                       gpu.compute[r]));
                checked(hipMemcpyAsync(got_shared.data(), bcast_ptr, shared_bytes, hipMemcpyDeviceToHost,
                                       gpu.compute[r]));
                checked(hipStreamSynchronize(gpu.compute[r]));
                uint16_t exp_routed = std::bit_cast<uint32_t>(float((4 * layer + 10) * 0.5f)) >> 16;
                for (size_t i = 0; i < routed_elems; ++i)
                    if (got_routed[i] != exp_routed)
                        throw std::runtime_error("TP2/EP2 tp_sum_f32_bcast + ep_reduce の routed 合算が一致しません");
                for (size_t i = 0; i < shared_elems; ++i) {
                    uint16_t exp = std::bit_cast<uint32_t>(float((layer * 5 + int(i % 9)) * 0.25f)) >> 16;
                    if (got_shared[i] != exp)
                        throw std::runtime_error("TP2/EP2 tp_sum_f32_bcast の shared 配信が一致しません");
                }
            }
        });
        gpu.shutdown();
    }
}
}

int main() {
    constexpr size_t count = 65539;
    std::vector<uint16_t> a(count, 0x3f80), b(count, 0x4000), output(count);
    uint16_t *device_a = nullptr, *device_b = nullptr;
    auto check = [](hipError_t status) {
        if (status != hipSuccess) {
            std::fprintf(stderr, "%s\n", hipGetErrorString(status));
            return false;
        }
        return true;
    };
    bool ok = check(hipMalloc(&device_a, count * sizeof(uint16_t))) &&
              check(hipMalloc(&device_b, count * sizeof(uint16_t)));
    if (ok)
        ok = check(hipMemcpy(device_a, a.data(), count * sizeof(uint16_t), hipMemcpyHostToDevice)) &&
             check(hipMemcpy(device_b, b.data(), count * sizeof(uint16_t), hipMemcpyHostToDevice));
    if (ok) {
        shelf::hy4::tp_add_bf16(device_a, device_b, count * sizeof(uint16_t));
        ok = check(hipGetLastError()) &&
             check(hipMemcpy(output.data(), device_a, count * sizeof(uint16_t), hipMemcpyDeviceToHost));
    }
    for (auto value : output)
        if (value != 0x4040)
            ok = false;
    if (device_b)
        ok = check(hipFree(device_b)) && ok;
    if (device_a)
        ok = check(hipFree(device_a)) && ok;
    if (ok) {
        try {
            check_peer_collectives();
            check_lm_head_collectives();
            check_tp4_collectives();
            check_tp4_reduce_argmax_war();
            check_bcast_and_kernels();
        } catch (const std::exception &e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    return ok ? 0 : 1;
}
