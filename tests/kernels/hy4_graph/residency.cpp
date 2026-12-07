#include "fixture.h"

namespace hy4_graph_test {

void share_expert_weights(Checkpoint &model, bool allow_mixed) {
    if (model.mixed && !allow_mixed)
        throw std::invalid_argument("expert 領域を共有する試験には 4 bpw checkpoint が必要です");
    model.bytes[0] = 0;
    model.upload_order[0].clear();
    for (auto &[key, weight] : model.local[0]) {
        auto pos = key.find(".mlp.experts.");
        if (pos != std::string::npos && !key.starts_with("model.layers.1."))
            continue;
        weight.offset = (model.bytes[0] + 15) & ~size_t(15);
        model.bytes[0] = weight.offset + weight.bytes;
        model.upload_order[0].push_back(&weight);
    }
    for (auto &[key, weight] : model.local[0]) {
        auto pos = key.find(".mlp.experts.");
        if (pos != std::string::npos) {
            const auto &src = model.local[0].at("model.layers.1" + key.substr(pos));
            weight.offset = src.offset;
            weight.bytes = src.bytes;
            weight.spec.shape = src.spec.shape;
        }
    }
}

void logical_lm_head_tp(Residency &gpu, Checkpoint &sharded) {
    if (!sharded.split_lm_head || sharded.ranks != gpu.ranks)
        throw std::runtime_error("logical_lm_head_tp の前提が不正です");
    const int ranks = gpu.ranks;
    gpu.lm_head_tp = true;
    gpu.model.split_lm_head = true;
    const auto transport = std::getenv("SHELF_HY4_EP_TRANSPORT");
    const bool host = transport && std::string_view(transport) == "host";
    gpu.lm_host_fallback = host;
    for (int r = 0; r < ranks; ++r) {
        size_t weight_bytes = 0;
        for (const char *suffix : {"lm_head.suh", "lm_head.svh", "lm_head.trellis"})
            weight_bytes += ((sharded.at(suffix, r).bytes + 255) & ~size_t(255));
        const size_t buf_bytes = 2 * lm_hidden_chunk_bytes + 2 * 4 * lm_argmax_stride +
                                 (r == 0 ? 2 * lm_logits_chunk_bytes : 0) + (r > 0 ? weight_bytes : 0) + 4096;
        auto result = gpu::GpuArena::create(0, buf_bytes);
        if (!result.ok())
            throw std::runtime_error(result.status().message());
        gpu.arenas.push_back(result.release());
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
        if (host && !gpu.lm_staging[r])
            checked(hipHostMalloc(&gpu.lm_staging[r], Residency::lm_staging_bytes(), hipHostMallocPortable));
        for (int p = 0; p < 2; ++p)
            for (auto events : {&gpu.lm_ready, &gpu.lm_done, &gpu.lm_arrived, &gpu.lm_consumed})
                gpu.create_event((*events)[r][p], r);
        if (r == 0) {
            for (const char *suffix : {"lm_head.suh", "lm_head.svh", "lm_head.trellis"}) {
                const auto &src_w = sharded.at(suffix, 0);
                auto &dst_w = gpu.model.local[0].at(suffix);
                dst_w.spec = src_w.spec;
                dst_w.bytes = src_w.bytes;
                std::vector<uint8_t> staged(src_w.bytes);
                copy_weight_host(src_w, 0, src_w.bytes, staged.data());
                checked(hipMemcpy(gpu.weight_base[0] + dst_w.offset, staged.data(), staged.size(),
                                  hipMemcpyHostToDevice));
            }
        } else {
            uint8_t *wbase = static_cast<uint8_t *>(alloc(weight_bytes));
            gpu.weight_base[r] = wbase;
            size_t off = 0;
            for (const char *suffix : {"lm_head.suh", "lm_head.svh", "lm_head.trellis"}) {
                Weight w = sharded.at(suffix, r);
                w.offset = off;
                std::vector<uint8_t> staged(w.bytes);
                copy_weight_host(w, 0, w.bytes, staged.data());
                checked(hipMemcpy(wbase + off, staged.data(), staged.size(), hipMemcpyHostToDevice));
                off += (w.bytes + 255) & ~size_t(255);
                gpu.model.local[r].emplace(suffix, std::move(w));
            }
        }
    }
}

void share_tp_weights(Checkpoint &model) {
    if (model.mixed)
        throw std::invalid_argument("expert 領域を共有する試験には 4 bpw checkpoint が必要です");
    for (int r = 0; r < model.ranks; ++r) {
        model.bytes[r] = 0;
        model.upload_order[r].clear();
        for (auto &[key, weight] : model.local[r]) {
            auto pos = key.find(".mlp.experts.");
            if (pos != std::string::npos && !key.starts_with("model.layers.1."))
                continue;
            weight.offset = (model.bytes[r] + 15) & ~size_t(15);
            model.bytes[r] = weight.offset + weight.bytes;
            model.upload_order[r].push_back(&weight);
        }
        for (auto &[key, weight] : model.local[r]) {
            auto pos = key.find(".mlp.experts.");
            if (pos != std::string::npos)
                weight.offset = model.local[r].at("model.layers.1" + key.substr(pos)).offset;
        }
    }
}

Owners make_tp_owners(int mg) {
    Owners layout{};
    for (auto &row : layout)
        for (int e = 0; e < 512; ++e)
            row[e] = e % mg;
    return layout;
}

Path resolve_engram(const Path &body) {
    const char *env = std::getenv("SHELF_HY4_ENGRAM_DIR");
    return env && *env ? Path(env) : body;
}

void reserve_logical(Residency &gpu) {
    auto align = [](size_t n) { return (n + 255) & ~size_t(255); };
    gpu.ranks = gpu.model.ranks;
    gpu.lm_head_tp = gpu.model.split_lm_head;
    gpu.lm_host_fallback = false;
    gpu.lm_parity = 0;
    gpu.lm_ready_rec = {};
    gpu.lm_done_rec = {};
    gpu.lm_arrived_rec = {};
    gpu.lm_consumed_rec = {};
    gpu.kv_page_stride = gpu.pages_for_tokens(gpu.tokens);
    gpu.kv_pages_total = size_t(gpu.max_slots) * gpu.kv_page_stride;
    gpu.physical.fill(0);
    std::array<std::array<bool, 4>, 4> peer{};
    for (auto &row : peer)
        row.fill(true);
    gpu.graph_room = graph_topology(gpu.ep_size, gpu.tp_size, true, true, peer);
    for (int r = 0; r < gpu.ranks; ++r) {
        const bool attention_rank = gpu.tp_size > 1 || r == 0;
        const size_t work = gpu.tp_size > 1 ? size_t(1) << 30
                                            : (r == 0 ? size_t(2) << 30 : size_t(512) << 20);
        size_t overhead = work + Residency::matrix_bytes;
        if (attention_rank) {
            overhead += align(41 * 512 * sizeof(int)) + align(41 * 512 * sizeof(float)) + 256;
            overhead += align(size_t(gpu.max_slots) * gpu.kv_page_stride * sizeof(int32_t));
            for (int i = 0; i < 42; ++i) {
                if (!Residency::is_sparse_layer(i)) {
                    overhead += align(gpu.max_slots * 294 * std::min(gpu.tokens, size_t(518)));
                } else {
                    overhead += align(gpu.kv_pages_total * kv_page_tokens * 294);
                    overhead += align(gpu.kv_pages_total * kv_page_groups * 128 * sizeof(uint16_t));
                    overhead += align(size_t(gpu.max_slots) * 12 * 128 * sizeof(uint16_t));
                }
            }
            for (const auto &[name, ignored] : gpu.folded[r])
                overhead += size_t(gpu.model.shape_of(name, r)->at(1)) * 512 * 2;
        }
        if (gpu.tp_size > 1)
            overhead += tp_prefill_rows * 3072u * 2u;
        if (gpu.tp_size > 1 && gpu.ep_size > 1)
            overhead += tp_prefill_rows * 1536u * 2u;
        if (gpu.lm_head_tp) {
            overhead += 2 * lm_hidden_chunk_bytes + 2 * 4 * lm_argmax_stride;
            if (r == 0 || gpu.tp_size > 1)
                overhead += 2 * lm_logits_chunk_bytes;
        }
        size_t bytes = align(gpu.model.bytes[r]) + overhead;
        auto result = gpu::GpuArena::create(0, bytes);
        if (!result.ok())
            throw std::runtime_error(result.status().message());
        gpu.arenas.push_back(result.release());
        auto allocation = gpu.arenas.back().allocate_aligned(bytes, 256);
        if (!allocation.ok())
            throw std::runtime_error(allocation.status().message());
        checked(hipMemset(allocation.value().data(), 0, bytes));
        Region buffer{static_cast<uint8_t *>(allocation.value().data()), bytes};
        checked(hipStreamCreateWithFlags(&gpu.compute[r], hipStreamNonBlocking));
        gpu.weight_base[r] = static_cast<uint8_t *>(buffer.next(gpu.model.bytes[r]));
        if (attention_rank) {
            gpu.page_table[r] = static_cast<int32_t *>(buffer.next(size_t(gpu.max_slots) * gpu.kv_page_stride * sizeof(int32_t)));
            checked(hipMemset(gpu.page_table[r], 0xff, size_t(gpu.max_slots) * gpu.kv_page_stride * sizeof(int32_t)));
            for (int i = 0; i < 42; ++i) {
                if (!Residency::is_sparse_layer(i)) {
                    gpu.cache[r][i] = static_cast<uint8_t *>(
                        buffer.next(gpu.max_slots * 294 * std::min(gpu.tokens, size_t(518))));
                } else {
                    gpu.cache[r][i] = static_cast<uint8_t *>(buffer.next(gpu.kv_pages_total * kv_page_tokens * 294));
                    gpu.index_keys[r][i] = static_cast<uint16_t *>(
                        buffer.next(gpu.kv_pages_total * kv_page_groups * 128 * sizeof(uint16_t)));
                    gpu.index_pending[r][i] = static_cast<uint16_t *>(
                        buffer.next(size_t(gpu.max_slots) * 12 * 128 * sizeof(uint16_t)));
                }
            }
            for (auto &[name, ptr] : gpu.folded[r])
                ptr = buffer.next(size_t(gpu.model.shape_of(name, r)->at(1)) * 512 * 2);
        }
        if (gpu.tp_size > 1)
            gpu.tp_recv[r] = buffer.next(tp_prefill_rows * 3072u * 2u);
        if (gpu.tp_size > 1 && gpu.ep_size > 1)
            gpu.ep_recv[r] = buffer.next(tp_prefill_rows * 1536u * 2u);
        if (gpu.lm_head_tp) {
            gpu.lm_hidden_buf[r] = buffer.next(2 * lm_hidden_chunk_bytes);
            gpu.lm_head_recv[r] = buffer.next(2 * 4 * lm_argmax_stride);
            if (r == 0 || gpu.tp_size > 1)
                gpu.lm_logits_recv[r] = buffer.next(2 * lm_logits_chunk_bytes);
        }
        gpu.reserve_experts(r, buffer);
        gpu.workspace[r] = {static_cast<uint8_t *>(buffer.next(work)), work};
    }
    if (gpu.tp_size > 1) {
        for (int g = 0; g < gpu.ep_size; ++g)
            gpu.tp_barrier[g] = std::make_unique<SyncBarrier>(gpu.tp_size);
        if (gpu.ep_size > 1)
            for (int t = 0; t < gpu.tp_size; ++t)
                gpu.ep_barrier[t] = std::make_unique<SyncBarrier>(gpu.ep_size);
        gpu.all_barrier = std::make_unique<SyncBarrier>(gpu.ranks);
        gpu.capture_barrier = std::make_unique<SyncBarrier>(gpu.ranks);
    }
    gpu.kv_page_refs.assign(gpu.kv_pages_total, 0);
    gpu.kv_free_pages.resize(gpu.kv_pages_total);
    for (size_t i = 0; i < gpu.kv_pages_total; ++i)
        gpu.kv_free_pages[i] = int32_t(gpu.kv_pages_total - 1 - i);
    gpu.slot_page_tables.assign(gpu.max_slots, {});
    gpu.upload();
}
void reset_history(Residency &gpu) {
    gpu.release_slot_pages(0);
    if (!gpu.allocate_slot_pages(0, gpu.tokens))
        throw std::runtime_error("KV ページ割当に失敗しました");
    std::vector<uint8_t> kv(gpu.tokens * 294);
    for (size_t row = 0; row < gpu.tokens; ++row) {
        auto rec = kv.data() + row * 294;
        for (int c = 0; c < 294; ++c)
            rec[c] = uint8_t(11 * row + 7 * c);
        for (int off : {128, 258, 292}) {
            rec[off] = 0;
            rec[off + 1] = 0x30;
        }
    }
    std::vector<uint16_t> groups((gpu.tokens / 4 + 12) * 128);
    for (size_t i = 0; i < groups.size(); ++i)
        groups[i] = uint16_t(std::bit_cast<uint32_t>(float(int(i * 37 % 101) - 50) / 64) >> 16);
    for (int r = 0; r < gpu.ranks; ++r) {
        if (!gpu.cache[r][0])
            continue;
        for (int l = 0; l < 42; ++l) {
            if (!Residency::is_sparse_layer(l)) {
                auto slots = std::min(gpu.tokens, size_t(518));
                checked(hipMemcpy(gpu.cache[r][l], kv.data(), slots * 294, hipMemcpyHostToDevice));
                continue;
            }
            const auto &pages = gpu.slot_page_tables[0];
            const size_t total_groups = gpu.tokens / 4;
            for (size_t pi = 0; pi < pages.size(); ++pi) {
                const int32_t phys = pages[pi];
                const size_t tok_off = pi * kv_page_tokens;
                const size_t tok_cnt = std::min(kv_page_tokens, gpu.tokens - tok_off);
                checked(hipMemcpy(gpu.cache[r][l] + size_t(phys) * kv_page_tokens * 294,
                                  kv.data() + tok_off * 294, tok_cnt * 294, hipMemcpyHostToDevice));
                const size_t grp_off = pi * kv_page_groups;
                if (grp_off < total_groups) {
                    const size_t grp_cnt = std::min(kv_page_groups, total_groups - grp_off);
                    checked(hipMemcpy(gpu.index_keys[r][l] + size_t(phys) * kv_page_groups * 128,
                                      groups.data() + grp_off * 128, grp_cnt * 256, hipMemcpyHostToDevice));
                }
            }
            checked(hipMemcpy(gpu.index_pending[r][l], groups.data() + total_groups * 128,
                              12 * 256, hipMemcpyHostToDevice));
        }
    }
}

}
