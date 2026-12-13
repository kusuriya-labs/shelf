#include <shelf/models/hy4_flash/residency.h>
#include <shelf/models/hy4_flash/absorbed.h>
#include <shelf/models/hy4_flash/linear.h>
#include <shelf/models/hy4_flash/routes.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <sys/mman.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <future>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace shelf::hy4 {
namespace {
size_t align(size_t n) { return (n + 255) & ~size_t(255); }
void check(hipError_t e) {
    if (e != hipSuccess)
        throw std::runtime_error(hipGetErrorString(e));
}
constexpr size_t peer_copy_3_max_bytes = 1u << 20;
void tp4_eager_copy(void *dst, const void *src, size_t bytes, hipStream_t stream) {
    if (bytes >= (256u << 10))
        check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream));
    else
        peer_copy(dst, src, bytes, stream);
}
void peer_copy_fanout(void *d0, void *d1, void *d2, const void *src, size_t bytes, hipStream_t stream) {
    if (bytes <= peer_copy_3_max_bytes) {
        peer_copy_3(d0, d1, d2, src, bytes, stream);
        return;
    }
    peer_copy(d0, src, bytes, stream);
    peer_copy(d1, src, bytes, stream);
    peer_copy(d2, src, bytes, stream);
}
}
void *Region::next(size_t length) {
    size_t start = align(cursor);
    if (start > size || length > size - start)
        throw std::runtime_error("作業域の容量が不足しています");
    cursor = start + length;
    peak = std::max(peak, cursor);
    return base + start;
}
int Residency::parse_draft_tokens(std::string_view value) {
    int drafts = 0;
    auto [p, err] = std::from_chars(value.data(), value.data() + value.size(), drafts);
    if (value.empty() || p != value.data() + value.size() || err != std::errc{} ||
        drafts < min_configured_draft_tokens || drafts > max_draft_tokens)
        throw std::invalid_argument("DFly2 の候補数は 2〜5 で指定してください");
    return drafts;
}
int Residency::resolve_draft_tokens(int requested) {
    if (requested != 0) {
        if (requested < min_configured_draft_tokens || requested > max_draft_tokens)
            throw std::invalid_argument("DFly2 の候補数は 2〜5 で指定してください");
        return requested;
    }
    const char *env = std::getenv("SHELF_HY4_DFLY_DRAFTS");
    if (env && *env)
        return parse_draft_tokens(env);
    return default_draft_tokens;
}
bool Residency::resolve_adaptive_draft(bool requested) {
    if (requested)
        return true;
    const char *env = std::getenv("SHELF_HY4_DFLY_ADAPTIVE");
    if (!env || !*env || std::string_view(env) == "0")
        return false;
    if (std::string_view(env) == "1")
        return true;
    throw std::invalid_argument("SHELF_HY4_DFLY_ADAPTIVE は 0 または 1 で指定してください");
}
int Residency::resolve_adaptive_ar_min() {
    const char *env = std::getenv("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN");
    if (!env || !*env)
        return default_adaptive_ar_min;
    int value = 0;
    auto [p, err] = std::from_chars(env, env + std::strlen(env), value);
    if (err != std::errc{} || p != env + std::strlen(env) || value < 0 || value > 32)
        throw std::invalid_argument("SHELF_HY4_DFLY_ADAPTIVE_AR_MIN は 0〜32 で指定してください");
    return value;
}
bool Residency::resolve_dfly_head_screen(bool has_draft, int tp_size, bool dfly_single_gpu) {
    if (!has_draft)
        return false;
    const char *env = std::getenv("SHELF_HY4_DFLY_HEAD_SCREEN");
    if (!env || !*env)
        return tp_size <= 2 || dfly_single_gpu;
    constexpr auto invalid = static_cast<kernel::HeadScreenMode>(255);
    const auto mode = kernel::parse_head_screen_mode(env, invalid);
    if (mode != invalid)
        return mode == kernel::HeadScreenMode::Bit3;
    throw std::invalid_argument("SHELF_HY4_DFLY_HEAD_SCREEN は 0 または 1 で指定してください");
}
uint32_t Residency::resolve_dfly_head_screen_hot() {
    const char *env = std::getenv("SHELF_HY4_DFLY_HEAD_SCREEN_HOT");
    if (!env || !*env)
        return kernel::kHeadScreenDefaultHot;
    unsigned long value = 0;
    auto [p, err] = std::from_chars(env, env + std::strlen(env), value);
    if (err != std::errc{} || p != env + std::strlen(env) || value > kernel::kHeadScreenMaxHot)
        throw std::invalid_argument("SHELF_HY4_DFLY_HEAD_SCREEN_HOT は 0〜128 で指定してください");
    return static_cast<uint32_t>(value);
}
bool Residency::resolve_eager_gpu_barrier() {
    const char *env = std::getenv("SHELF_HY4_EAGER_GPU_BARRIER");
    if (!env || !*env)
        return true;
    if (std::string_view(env) == "0")
        return false;
    if (std::string_view(env) == "1")
        return true;
    throw std::invalid_argument("SHELF_HY4_EAGER_GPU_BARRIER は 0 または 1 で指定してください");
}
size_t Residency::dfly_head_overhead_bytes(int rank) const {
    constexpr size_t full_trellis_bytes = size_t(3072 / 16) * (hy4_vocab_size / 16) * 96u * sizeof(uint16_t);
    constexpr size_t full_svh_bytes = size_t(hy4_vocab_size) * sizeof(uint16_t);
    if (!dfly_head_screen_sharded && rank != 0)
        return 0;
    const int parts = dfly_head_screen_sharded ? model.lm_head_ranks() : 1;
    const uint32_t vocab = hy4_vocab_size / parts;
    size_t bytes = 0;
    if (dfly_head_screen) {
        bytes += align(kernel::head_screen_codes_bytes(vocab, 3072u, kernel::HeadScreenMode::Bit3)) +
                 align(kernel::head_screen_scales_bytes(vocab, 3072u));
        if (dfly_head_screen_hot)
            bytes += align(full_trellis_bytes / parts);
    }
    if (dfly_head_full_kmajor)
        bytes += align(full_trellis_bytes);
    if (!dfly_head_screen_sharded && model.split_lm_head &&
        (dfly_head_full_kmajor || (dfly_head_screen && dfly_head_screen_hot)))
        bytes += align(full_svh_bytes);
    return bytes;
}
Residency::Residency(Checkpoint &model, size_t tokens, int slots, size_t kv_pool_tokens, int drafts, bool adaptive,
                     bool auto_shrink_tokens)
    : model(model), tokens(tokens), max_slots(slots), draft_tokens(resolve_draft_tokens(drafts)),
      kv_pool_tokens(kv_pool_tokens), batch_draft(false), adaptive_draft(resolve_adaptive_draft(adaptive)),
      auto_shrink_tokens(auto_shrink_tokens),
      adaptive_ar_min(resolve_adaptive_ar_min()),
      dfly_head_screen(resolve_dfly_head_screen(model.has_draft, model.tp, model.dfly_single_gpu) &&
                       (model.tp == 1 || model.dfly_single_gpu || model.split_lm_head)),
      dfly_head_screen_sharded(dfly_head_screen && !model.dfly_single_gpu && model.tp > 1 && model.split_lm_head),
      dfly_head_screen_hot(dfly_head_screen ? resolve_dfly_head_screen_hot() : 0u),
      dfly_head_full_kmajor(model.dfly_single_gpu && model.split_lm_head && (!dfly_head_screen || slots > 1)) {
    if (slots < 1 || slots > 32)
        throw std::invalid_argument("スロット数は 1〜32 で指定してください");
    if (this->kv_pool_tokens == 0) {
        if (const char *env = std::getenv("SHELF_HY4_KV_POOL_TOKENS"); env && *env) {
            size_t parsed = 0;
            auto [p, err] = std::from_chars(env, env + std::strlen(env), parsed);
            if (err != std::errc{} || p != env + std::strlen(env) || !parsed)
                throw std::runtime_error("SHELF_HY4_KV_POOL_TOKENS が不正です");
            this->kv_pool_tokens = parsed;
        }
    }
    const char *wmma = std::getenv("SHELF_HY4_INDEX_WMMA");
    index_wmma = !wmma || std::string_view(wmma) != "0";
    const char *persistent = std::getenv("SHELF_HY4_MOE_PERSISTENT");
    persistent_moe = !model.moe_cpu && !model.host_experts && persistent && std::string_view(persistent) == "1";
    nmajor = model.moe_cpu;
    const char *draft = std::getenv("SHELF_HY4_BATCH_DFLY");
    batch_draft = slots > 1 && model.has_draft && (!draft || std::string_view(draft) != "0");
    if (batch_draft)
        for (auto &v : sparse_last)
            v.resize(slots);
    ep_size = model.ep;
    tp_size = model.tp;
    for (int r = 0; r < model.ranks; ++r)
        for (const auto &[name, dims] : model.shape)
            if (name.ends_with(".self_attn.kv_b_proj") && model.shape_of(name, r))
                folded[r][name] = nullptr;
    if (!tokens || tokens > 2097152)
        throw std::runtime_error("KV の予約長が範囲外です");
}
Residency::~Residency() noexcept {
    try {
        shutdown();
    } catch (const std::exception &e) {
        fprintf(stderr, "Hy4 の解放エラー: %s\n", e.what());
    }
}
Status Residency::check_batch_topology(int tp_size, int slots) {
    if (tp_size != 1 && tp_size != 2 && tp_size != 4)
        return Status::unsupported("TP の値は 1、2 または 4 です", __FILE__, __LINE__);
    const int max_allowed = tp_size == 1 ? 32 : 16;
    if (slots < 1 || slots > max_allowed)
        return Status::unsupported("同時リクエスト数は TP=1 で 1〜32、TP>1 で 1〜16 です", __FILE__, __LINE__);
    return Status::make_ok();
}
Status Residency::resolve_parallel_topology(int target_devices, bool ep_explicit, int ep_in,
                                            bool tp_explicit, int tp_in, int &out_ep, int &out_tp,
                                            bool &out_auto) {
    if (target_devices < 1 || target_devices > 4)
        return Status::invalid_argument("R9700 を 1〜4 台指定してください", __FILE__, __LINE__);
    out_auto = false;
    if (!ep_explicit && !tp_explicit) {
        if (target_devices == 4) {
            out_tp = 4;
            out_ep = 1;
            out_auto = true;
        } else if (target_devices == 2) {
            out_tp = 2;
            out_ep = 1;
            out_auto = true;
        } else if (target_devices == 3) {
            out_tp = 1;
            out_ep = 3;
            out_auto = true;
        } else {
            out_tp = 1;
            out_ep = 1;
        }
        return Status::make_ok();
    }
    out_tp = tp_explicit ? tp_in : 1;
    out_ep = ep_explicit ? ep_in : (out_tp > 0 ? target_devices / out_tp : 0);
    if (out_ep < 1 || out_tp < 1 || out_ep * out_tp != target_devices)
        return Status::invalid_argument("EP × TP と GPU 数が一致しません", __FILE__, __LINE__);
    if (out_tp != 1 && out_tp != 2 && !(out_tp == 4 && out_ep == 1))
        return Status::unsupported("TP は 1、2 または EP 1 × TP 4 に対応します", __FILE__, __LINE__);
    return Status::make_ok();
}
Status Residency::reserve() {
    auto topology = check_batch_topology(tp_size, max_slots);
    if (!topology.ok())
        return topology;
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (count < 1)
        throw std::runtime_error("R9700 を 1〜4 台指定してください");
    if (model.ranks < 1 || model.ranks > 4 || model.ranks > count)
        throw std::runtime_error("EP × TP と GPU 数が一致しません");
    ranks = model.ranks;
    lm_head_tp = model.split_lm_head;
    lm_host_fallback = false;
    lm_parity = 0;
    lm_ready_rec = {};
    lm_done_rec = {};
    lm_arrived_rec = {};
    lm_consumed_rec = {};
    const auto vmm = std::getenv("SHELF_ARENA_VMM");
    if (!multi_gpu_vmm_allowed(ranks, vmm ? vmm : ""))
        throw std::runtime_error("Hy4 の複数 GPU 実行では SHELF_ARENA_VMM=1 を使用できません");
    for (int r = 0; r < ranks; ++r) {
        const int device = model.devices[r];
        if (device < 0 || device >= count)
            throw std::runtime_error("指定された GPU 番号が範囲外です");
        for (int prev = 0; prev < r; ++prev) {
            if (physical[prev] == device)
                throw std::runtime_error("指定された GPU 番号が重複しています");
        }
        hipDeviceProp_t props{};
        check(hipGetDeviceProperties(&props, device));
        if (!std::string_view(props.gcnArchName).starts_with("gfx1201"))
            throw std::runtime_error("gfx1201 の R9700 のみ指定してください");
        physical[r] = device;
    }
    std::array<size_t, 4> available{}, base_overhead{}, overhead{};
    std::array<int64_t, 4> remaining{};
    std::array<int, 4> used{};
    const int mg = model.moe_groups();
    for (const auto &row : model.owners)
        for (int r : row) {
            if (r < 0) {
                if (!model.moe_cpu || mg != 1 || (-1 - r) >= model.host_experts)
                    throw std::runtime_error("配置表の host expert スロットが不正です");
                continue;
            }
            if (r >= mg)
                throw std::runtime_error("配置表の group が EP 数を超えています");
            ++used[r];
        }
    if (kv_pool_tokens > std::numeric_limits<size_t>::max() - (kv_page_tokens - 1))
        return Status::overflow("Hy4 KV pool tokens", __FILE__, __LINE__);
    kv_page_stride = pages_for_tokens(tokens);
    constexpr size_t dsa_layers = 12;
    const size_t per_page_bytes = dsa_layers * (align(kv_page_tokens * 294) + align(kv_page_groups * 256));
    int64_t min_attention_budget = std::numeric_limits<int64_t>::max();
    for (int r = 0; r < ranks; ++r) {
        check(hipSetDevice(physical[r]));
        size_t total = 0;
        check(hipMemGetInfo(&available[r], &total));
        available[r] -= std::min(available[r], size_t(8) << 20);
        const bool attention_rank = tp_size > 1 || r == 0;
        base_overhead[r] =
            (tp_size > 1 ? size_t(1) << 30 : (r == 0 ? size_t(2) << 30 : size_t(512) << 20)) + matrix_bytes;
        if (attention_rank) {
            base_overhead[r] += align(41 * 512 * sizeof(int)) + align(41 * 512 * sizeof(float)) + 256;
            for (int i = 0; i < 42; ++i) {
                if (!is_sparse_layer(i))
                    base_overhead[r] += align(max_slots * 294 * std::min(tokens, size_t(518)));
                else
                    base_overhead[r] += align(size_t(max_slots) * 12 * 256);
            }
            base_overhead[r] += align(size_t(max_slots) * kv_page_stride * sizeof(int32_t));
            for (const auto &[name, ignored] : folded[r])
                base_overhead[r] += size_t(model.shape_of(name, r)->at(1)) * 512 * 2;
        }
        if (tp_size > 1)
            base_overhead[r] += tp_prefill_rows * 3072u * 2u;
        if (tp_size > 1 && ep_size > 1)
            base_overhead[r] += tp_prefill_rows * 1536u * 2u;
        if (lm_head_tp) {
            base_overhead[r] += 2 * lm_hidden_chunk_bytes + 2 * 4 * lm_argmax_stride;
            if (r == 0 || tp_size > 1)
                base_overhead[r] += 2 * lm_logits_chunk_bytes;
        }
    }
    const size_t required_pages = kv_pool_tokens ? pages_for_tokens(kv_pool_tokens) : kv_page_stride;
    if (required_pages > size_t(INT64_MAX) / per_page_bytes)
        return Status::overflow("Hy4 KV pool bytes", __FILE__, __LINE__);
    if (dfly_head_screen && !model.dfly_single_gpu) {
        for (int r = 0; r < ranks; ++r) {
            const size_t kv_bytes = (tp_size > 1 || r == 0) ? required_pages * per_page_bytes : 0;
            if (align(model.bytes[r]) + base_overhead[r] + dfly_head_overhead_bytes(r) + kv_bytes > available[r]) {
                dfly_head_screen = false;
                dfly_head_screen_sharded = false;
                break;
            }
        }
    }
    for (int r = 0; r < ranks; ++r) {
        base_overhead[r] += dfly_head_overhead_bytes(r);
        const int64_t budget = int64_t(available[r]) - int64_t(align(model.bytes[r]) + base_overhead[r]);
        if (budget < 0)
            return Status::unsupported("要求された配置と予約長は GPU の空き容量に収まりません", __FILE__, __LINE__);
        if (tp_size > 1 || r == 0)
            min_attention_budget = std::min(min_attention_budget, budget);
    }
    if (kv_pool_tokens > 0) {
        kv_pages_total = pages_for_tokens(kv_pool_tokens);
        if (kv_pages_total > size_t(min_attention_budget) / per_page_bytes)
            return Status::unsupported("要求された配置と予約長は GPU の空き容量に収まりません", __FILE__, __LINE__);
        if (auto_shrink_tokens) tokens = std::min(tokens, kv_pages_total * kv_page_tokens);
    } else {
        const size_t max_useful = size_t(max_slots) * kv_page_stride;
        const size_t fit_with_graph =
            ((tp_size == 1 || tp_size == 2 || (tp_size == 4 && ep_size == 1)) &&
             min_attention_budget > int64_t(graph_headroom))
                ? size_t(min_attention_budget - int64_t(graph_headroom)) / per_page_bytes
                : 0;
        const size_t fit_no_graph = size_t(min_attention_budget) / per_page_bytes;
        const size_t min_required = max_slots == 1 ? kv_page_stride : std::min(kv_page_stride, max_useful);
        if (fit_with_graph >= min_required)
            kv_pages_total = std::min(max_useful, fit_with_graph);
        else if (fit_no_graph >= min_required)
            kv_pages_total = std::min(max_useful, fit_no_graph);
        else if (auto_shrink_tokens && (fit_with_graph >= 1 || fit_no_graph >= 1)) {
            const size_t fit_pages = fit_with_graph >= 1 ? fit_with_graph : fit_no_graph;
            const size_t raw_tokens = fit_pages * kv_page_tokens;
            const size_t shrunk = raw_tokens >= 1024 ? (raw_tokens / 1024) * 1024 : raw_tokens;
            tokens = std::min(tokens, std::max<size_t>(kv_page_tokens, shrunk));
            kv_pages_total = fit_pages;
            fprintf(stderr, "AUTO_MAX_SEQ_LEN (hy4): shrunk to %zu (kv_pages=%zu)\n", tokens, kv_pages_total);
        } else
            return Status::unsupported("要求された配置と予約長は GPU の空き容量に収まりません", __FILE__, __LINE__);
    }
    for (int r = 0; r < ranks; ++r) {
        const bool attention_rank = tp_size > 1 || r == 0;
        overhead[r] = base_overhead[r] + (attention_rank ? kv_pages_total * per_page_bytes : 0);
        remaining[r] = int64_t(available[r]) - int64_t(align(model.bytes[r]) + overhead[r]);
    }
    if (*std::min_element(remaining.begin(), remaining.begin() + ranks) < 0)
        return Status::unsupported("要求された配置と予約長は GPU の空き容量に収まりません", __FILE__, __LINE__);
    graph_room = (tp_size == 1 || tp_size == 2 || (tp_size == 4 && ep_size == 1)) &&
                 std::all_of(remaining.begin(), remaining.begin() + ranks,
                             [](int64_t bytes) { return bytes >= int64_t(graph_headroom); });
    fprintf(stderr, "rank_counts=%d,%d,%d,%d kv_pages=%zu kv_page_tokens=%zu\n", used[0], used[1], used[2], used[3],
            kv_pages_total, kv_page_tokens);
    for (int r = 0; r < ranks; ++r) {
        check(hipSetDevice(physical[r]));
        size_t free, total;
        check(hipMemGetInfo(&free, &total));
        const bool attention_rank = tp_size > 1 || r == 0;
        size_t work = tp_size > 1 ? size_t(1) << 30 : (r == 0 ? size_t(2) << 30 : size_t(512) << 20);
        size_t bytes = align(model.bytes[r]) + overhead[r];
        fprintf(stderr, "rank=%d weight=%zu workspace=%zu request=%zu free=%zu total=%zu\n", r, model.bytes[r],
                work, bytes, free, total);
        auto result = gpu::GpuArena::create(physical[r], bytes);
        if (!result.ok()) {
            if (result.status().code() == Status::Code::insufficient_memory)
                return Status::unsupported("要求された配置と予約長は GPU の空き容量に収まりません", __FILE__, __LINE__);
            throw std::runtime_error(result.status().message());
        }
        arenas.push_back(result.release());
        auto allocation = arenas.back().allocate_aligned(bytes, 256);
        if (!allocation.ok())
            throw std::runtime_error(allocation.status().message());
        check(hipMemset(allocation.value().data(), 0, bytes));
        Region buffer{static_cast<uint8_t *>(allocation.value().data()), bytes};
        check(hipStreamCreateWithFlags(&compute[r], hipStreamNonBlocking));
        weight_base[r] = static_cast<uint8_t *>(buffer.next(model.bytes[r]));
        if (attention_rank) {
            page_table[r] = static_cast<int32_t *>(buffer.next(size_t(max_slots) * kv_page_stride * sizeof(int32_t)));
            check(hipMemset(page_table[r], 0xff, size_t(max_slots) * kv_page_stride * sizeof(int32_t)));
            for (int i = 0; i < 42; ++i) {
                if (!is_sparse_layer(i)) {
                    cache[r][i] = static_cast<uint8_t *>(
                        buffer.next(max_slots * 294 * std::min(tokens, size_t(518))));
                } else {
                    cache[r][i] = static_cast<uint8_t *>(buffer.next(kv_pages_total * kv_page_tokens * 294));
                    index_keys[r][i] = static_cast<uint16_t *>(
                        buffer.next(kv_pages_total * kv_page_groups * 128 * sizeof(uint16_t)));
                    index_pending[r][i] = static_cast<uint16_t *>(
                        buffer.next(size_t(max_slots) * 12 * 128 * sizeof(uint16_t)));
                }
            }
            for (auto &[name, ptr] : folded[r])
                ptr = buffer.next(size_t(model.shape_of(name, r)->at(1)) * 512 * 2);
        }
        if (tp_size > 1)
            tp_recv[r] = buffer.next(tp_prefill_rows * 3072u * 2u);
        if (tp_size > 1 && ep_size > 1)
            ep_recv[r] = buffer.next(tp_prefill_rows * 1536u * 2u);
        if (lm_head_tp) {
            lm_hidden_buf[r] = buffer.next(2 * lm_hidden_chunk_bytes);
            lm_head_recv[r] = buffer.next(2 * 4 * lm_argmax_stride);
            if (r == 0 || tp_size > 1)
                lm_logits_recv[r] = buffer.next(2 * lm_logits_chunk_bytes);
        }
        if (dfly_head_screen && (dfly_head_screen_sharded || r == 0)) {
            const uint32_t vocab = hy4_vocab_size / (dfly_head_screen_sharded ? ranks : 1);
            dfly_head_screen_codes_rank[r] =
                buffer.next(kernel::head_screen_codes_bytes(vocab, 3072u, kernel::HeadScreenMode::Bit3));
            dfly_head_screen_scales_rank[r] =
                static_cast<uint16_t *>(buffer.next(kernel::head_screen_scales_bytes(vocab, 3072u)));
            if (dfly_head_screen_hot)
                dfly_head_nmajor_trellis_rank[r] =
                    static_cast<uint16_t *>(buffer.next(size_t(3072 / 16) * (vocab / 16) * 96 * sizeof(uint16_t)));
        }
        if (r == 0 && !dfly_head_screen_sharded && lm_head_tp) {
            if (dfly_head_full_kmajor)
                dfly_head_kmajor_trellis = static_cast<uint32_t *>(buffer.next(size_t(3072 / 16) *
                    (hy4_vocab_size / 16) * 96 * sizeof(uint16_t)));
            if (dfly_head_full_kmajor || (dfly_head_screen && dfly_head_screen_hot))
                dfly_head_svh = static_cast<uint16_t *>(buffer.next(hy4_vocab_size * sizeof(uint16_t)));
        }
        reserve_experts(r, buffer);
        workspace[r] = {static_cast<uint8_t *>(buffer.next(work)), work};
        check(hipMemGetInfo(&free, &total));
        fprintf(stderr, "rank=%d committed=%zu free_after=%zu\n", r, arenas.back().committed(), free);
    }
    check(hipSetDevice(physical[0]));
    if (tp_size > 1)
        for (int g = 0; g < ep_size; ++g)
            tp_barrier[g] = std::make_unique<SyncBarrier>(tp_size);
    if (tp_size > 1 && ep_size > 1)
        for (int t = 0; t < tp_size; ++t)
            ep_barrier[t] = std::make_unique<SyncBarrier>(ep_size);
    if (tp_size > 1) {
        all_barrier = std::make_unique<SyncBarrier>(ranks);
        capture_barrier = std::make_unique<SyncBarrier>(ranks);
    }
    kv_page_refs.assign(kv_pages_total, 0);
    kv_free_pages.resize(kv_pages_total);
    for (size_t i = 0; i < kv_pages_total; ++i)
        kv_free_pages[i] = int32_t(kv_pages_total - 1 - i);
    slot_page_tables.assign(max_slots, {});
    if (model.moe_cpu && model.host_experts > 0) {
        unsigned cpu_threads = 64;
        if (const char *env = std::getenv("SHELF_MOE_CPU_THREADS"); env && *env) {
            unsigned long parsed = 0;
            auto [p, err] = std::from_chars(env, env + std::strlen(env), parsed);
            if (err != std::errc{} || p != env + std::strlen(env) || parsed < 1 || parsed > 128)
                return Status::invalid_argument("SHELF_MOE_CPU_THREADS は 1〜128 で指定してください", __FILE__, __LINE__);
            cpu_threads = static_cast<unsigned>(parsed);
        }
        cpu_moe = std::make_unique<execution::CpuMoe>(cpu_threads);
        auto st = cpu_moe->initialize(1536, expert_tile_rows, 16);
        if (!st.ok())
            return st;
    }
    return Status::make_ok();
}
void Residency::sync_slot_page_table(int slot) {
    if (slot < 0 || size_t(slot) >= slot_page_tables.size() || !kv_page_stride)
        return;
    const auto &pages = slot_page_tables[slot];
    const size_t count = std::min(pages.size(), kv_page_stride);
    for (int r = 0; r < ranks; ++r) {
        if (!page_table[r])
            continue;
        check(hipSetDevice(physical[r]));
        if (count)
            check(hipMemcpyAsync(page_table[r] + size_t(slot) * kv_page_stride, pages.data(),
                                 count * sizeof(int32_t), hipMemcpyHostToDevice, compute[r]));
        if (count < kv_page_stride)
            check(hipMemsetAsync(page_table[r] + size_t(slot) * kv_page_stride + count, 0xff,
                                 (kv_page_stride - count) * sizeof(int32_t), compute[r]));
        check(hipStreamSynchronize(compute[r]));
    }
    if (ranks > 0)
        check(hipSetDevice(physical[0]));
}
bool Residency::allocate_slot_pages(int slot, size_t needed_tokens) {
    if (!kv_pages_total)
        return true;
    if (slot < 0 || size_t(slot) >= slot_page_tables.size())
        return false;
    const size_t need = pages_for_tokens(needed_tokens);
    if (need > kv_page_stride)
        return false;
    auto &table = slot_page_tables[slot];
    if (table.size() >= need)
        return true;
    if (need - table.size() > kv_free_pages.size())
        return false;
    table.reserve(need);
    while (table.size() < need)
        table.push_back(alloc_single_page());
    sync_slot_page_table(slot);
    return true;
}
void Residency::release_slot_pages(int slot) {
    if (slot < 0 || size_t(slot) >= slot_page_tables.size())
        return;
    if (!slot_page_tables[slot].empty()) {
        release_pages(slot_page_tables[slot]);
        sync_slot_page_table(slot);
    }
}
void Residency::retain_pages(const std::vector<int32_t> &pages) {
    for (int32_t p : pages) {
        if (!kv_page_refs.at(p))
            throw std::logic_error("未使用の KV ページは共有できません");
        ++kv_page_refs[p];
    }
}
void Residency::release_pages(std::vector<int32_t> &pages) {
    if (pages.empty()) return;
    auto sorted = pages;
    std::sort(sorted.begin(), sorted.end());
    bool needs_drain = false;
    for (auto it = sorted.begin(); it != sorted.end();) {
        auto end = std::upper_bound(it, sorted.end(), *it);
        const auto count = static_cast<size_t>(end - it);
        const auto refs = kv_page_refs.at(*it);
        if (refs < count)
            throw std::logic_error("KV ページの解放数が参照数を超えています");
        needs_drain |= refs == count;
        it = end;
    }
    if (needs_drain) {
        hipError_t first = hipSuccess;
        for (int r = 0; r < ranks; ++r) {
            if (!page_table[r]) continue;
            auto err = hipSetDevice(physical[r]);
            if (err == hipSuccess) err = hipStreamSynchronize(compute[r]);
            if (first == hipSuccess) first = err;
        }
        const auto restore = hipSetDevice(physical[0]);
        check(first != hipSuccess ? first : restore);
    }
    for (int32_t p : pages) {
        if (--kv_page_refs[p] == 0) kv_free_pages.push_back(p);
    }
    pages.clear();
}
int32_t Residency::alloc_single_page() {
    if (kv_free_pages.empty())
        return -1;
    int32_t page = kv_free_pages.back();
    kv_free_pages.pop_back();
    kv_page_refs[page] = 1;
    return page;
}
void Residency::reserve_experts(int r, Region &buffer) {
    matrices[r] = static_cast<Hy4ExpertProjection *>(buffer.next(matrix_bytes));
    if (tp_size == 1 && r != 0)
        return;
    moe_owners[r] = static_cast<int *>(buffer.next(41 * 512 * sizeof(int)));
    gate_expert_norms[r] = static_cast<float *>(buffer.next(41 * 512 * sizeof(float)));
    moe_counts[r] = static_cast<uint64_t *>(buffer.next(12 * sizeof(uint64_t)));
    check(hipMemset(moe_counts[r], 0, 12 * sizeof(uint64_t)));
    check(hipStreamCreateWithFlags(&local_expert[r], hipStreamNonBlocking));
    create_event(local_ready[r], r, hipEventDisableTiming);
    create_event(local_done[r], r, tp_size > 1 ? hipEventDisableTiming | hipEventReleaseToSystem : hipEventDisableTiming);
}

void Residency::collect_route_counts(int rank) {
    std::array<uint64_t, 12> totals{};
    check(hipMemcpyAsync(totals.data(), moe_counts[rank], sizeof(totals), hipMemcpyDeviceToHost, compute[rank]));
    check(hipMemsetAsync(moe_counts[rank], 0, sizeof(totals), compute[rank]));
    check(hipStreamSynchronize(compute[rank]));
    if (tp_size > 1)
        routed_rows[rank] += totals[moe_group(rank)];
    else
        for (int r = 0; r < ep_size; ++r) {
            routed_rows[r] += totals[r];
            if (push ? peer[0][r] : peer[r][0]) transfer_bytes[0][r] -= totals[4 + r];
            if (push ? peer[r][0] : peer[0][r]) transfer_bytes[r][0] -= totals[8 + r];
        }
}

void Residency::upload_experts(int r, int layer) {
    std::vector<Hy4ExpertProjection> table(512 * 3);
    const int group = moe_group(r);
    const int hot = 512 - model.host_experts;
    for (int e = 0; e < 512; ++e) {
        if (model.host_experts > 0 && e >= hot) {
            if (r == 0) {
                for (int kind = 0; kind < 3; ++kind)
                    table[e * 3 + kind] = host_expert_layers[layer - 1].gpu_entries[e][kind];
            }
            continue;
        }
        if (model.owners[layer - 1][e] == group) {
            std::string key =
                "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + ".";
            int kind = 0;
            for (auto suffix : {"gate_proj", "up_proj", "down_proj"}) {
                auto name = key + suffix;
                const auto *shape = model.shape_of(name, r);
                table[e * 3 + kind++] = {static_cast<const uint16_t *>(device(model.at(name + ".suh", r))),
                                         static_cast<const uint16_t *>(device(model.at(name + ".svh", r))),
                                         static_cast<const uint32_t *>(device(model.at(name + ".trellis", r))),
                                         model.at(name + ".trellis", r).spec.shape[2] / 16,
                                         shape ? shape->at(0) : 1536, shape ? shape->at(1) : 1536};
            }
        }
    }
    if (moe_owners[r])
        check(hipMemcpy(moe_owners[r] + (layer - 1) * 512, model.owners[layer - 1].data(),
                        512 * sizeof(int), hipMemcpyHostToDevice));
    validate_expert_table(table, model.owners[layer - 1], group);
    check(hipMemcpy(matrices[r] + (layer - 1) * 1536, table.data(), table.size() * sizeof(table[0]),
                    hipMemcpyHostToDevice));
}
namespace {
bool probe_peer_direction(const Residency &gpu, int src, int dst, Residency::PeerProbe probe) {
    constexpr size_t probe_bytes = 4096;
    constexpr size_t words = probe_bytes / sizeof(uint32_t);
    if (gpu.workspace[src].size < probe_bytes || gpu.workspace[dst].size < probe_bytes || !gpu.compute[src] ||
        !gpu.compute[dst])
        return false;
    void *src_buf = gpu.workspace[src].base;
    void *dst_buf = gpu.workspace[dst].base;
    std::array<uint32_t, words> expected{}, actual{};
    for (size_t i = 0; i < words; ++i)
        expected[i] = uint32_t(i + 1) * 0x9e3779b9u ^ uint32_t(src * 17 + dst * 31 + 1);
    const int initiator = gpu.push ? src : dst;
    try {
        check(hipSetDevice(gpu.physical[src]));
        check(hipMemcpyAsync(src_buf, expected.data(), probe_bytes, hipMemcpyHostToDevice, gpu.compute[src]));
        check(hipStreamSynchronize(gpu.compute[src]));
        check(hipSetDevice(gpu.physical[dst]));
        check(hipMemsetAsync(dst_buf, 0, probe_bytes, gpu.compute[dst]));
        check(hipStreamSynchronize(gpu.compute[dst]));
        check(hipSetDevice(gpu.physical[initiator]));
        bool ok = true;
        if (probe)
            ok = probe(dst_buf, dst, src_buf, src, probe_bytes, gpu.compute[initiator], gpu.push);
        else
            peer_copy(dst_buf, src_buf, probe_bytes, gpu.compute[initiator]);
        check(hipStreamSynchronize(gpu.compute[initiator]));
        if (!ok)
            return false;
        check(hipSetDevice(gpu.physical[dst]));
        check(hipMemcpyAsync(actual.data(), dst_buf, probe_bytes, hipMemcpyDeviceToHost, gpu.compute[dst]));
        check(hipStreamSynchronize(gpu.compute[dst]));
        return actual == expected;
    } catch (...) {
        (void)hipGetLastError();
        return false;
    }
}
}
bool Residency::configure_transports(PeerProbe probe) {
    auto transport = std::getenv("SHELF_HY4_EP_TRANSPORT");
    const std::string_view mode = transport ? transport : "";
    const bool force_host = mode == "host";
    bool host_reduce = false;
    lm_host_fallback = false;
    push = mode.empty() || mode == "push";
    peer = {};
    for (int dst = 0; dst < ranks; ++dst)
        for (int src = 0; src < ranks; ++src) {
            if (src == dst)
                continue;
            if (physical[dst] == physical[src]) {
                peer[dst][src] = !force_host;
                continue;
            }
            int accessible = 0;
            check(hipSetDevice(physical[dst]));
            check(hipDeviceCanAccessPeer(&accessible, physical[dst], physical[src]));
            if (accessible && !force_host) {
                auto status = hipDeviceEnablePeerAccess(physical[src], 0);
                peer[dst][src] = status == hipSuccess || status == hipErrorPeerAccessAlreadyEnabled;
                if (status == hipSuccess)
                    owns_peer[dst][src] = true;
                else if (status != hipErrorPeerAccessAlreadyEnabled)
                    (void)hipGetLastError();
            }
        }
    for (int dst = 0; dst < ranks; ++dst)
        for (int src = 0; src < ranks; ++src) {
            if (src == dst)
                continue;
            bool &direction = push ? peer[src][dst] : peer[dst][src];
            if (direction && !probe_peer_direction(*this, src, dst, probe)) {
                (void)hipGetLastError();
                fprintf(stderr, "P2P プローブ失敗のため host 転送へフォールバックします: %d->%d (%s)\n",
                        src, dst, push ? "push" : "peer");
                direction = false;
            }
            const bool available = direction;
            if (!available && tp_size == 1 && !small_staging[src][dst])
                check(hipHostMalloc(&small_staging[src][dst], transfer_packet_bytes(),
                                    hipHostMallocPortable));
            if (available || small_staging[src][dst]) {
                for (int q = 0; q < 2; ++q) {
                    if (!ready[src][dst][q]) {
                        create_event(ready[src][dst][q], src);
                    }
                    if (!ack[dst][src][q]) {
                        create_event(ack[dst][src][q], dst);
                    }
                }
            }
            host_reduce |= !available && tp_size > 1;
            if (!available && lm_head_tp && (src == 0 || dst == 0))
                lm_host_fallback = true;
            fprintf(stderr, "transfer=%d->%d method=%s\n", src, dst,
                    available ? (push ? "push" : "peer") : "host");
        }
    if (lm_head_tp && lm_host_fallback) {
        for (int r = 0; r < ranks; ++r) {
            if (!lm_staging[r]) {
                check(hipSetDevice(physical[r]));
                check(hipHostMalloc(&lm_staging[r], lm_staging_bytes(), hipHostMallocPortable));
            }
        }
    }
    bool distinct = ranks > 1;
    for (int i = 0; i < ranks && distinct; ++i)
        for (int j = i + 1; j < ranks && distinct; ++j)
            if (physical[i] == physical[j])
                distinct = false;
    bool all_push = push && ranks > 1;
    for (int s = 0; s < ranks && all_push; ++s)
        for (int d = 0; d < ranks && all_push; ++d)
            if (s != d && !peer[s][d])
                all_push = false;
    tp_eager_gpu_barrier = tp_size > 1 && distinct && all_push && resolve_eager_gpu_barrier();
    if (tp_eager_gpu_barrier) {
        const size_t sync_bytes = eager_sync_slots * 4u * sizeof(uint32_t);
        if (!eager_sync_host) {
            auto status = hipHostMalloc(&eager_sync_host, sync_bytes,
                                        hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
            if (status != hipSuccess) {
                (void)hipGetLastError();
                tp_eager_gpu_barrier = false;
            }
        }
        if (tp_eager_gpu_barrier) {
            std::memset(eager_sync_host, 0, sync_bytes);
            for (int r = 0; r < ranks; ++r) {
                check(hipSetDevice(physical[r]));
                if (!eager_epoch_dev[r])
                    check(hipMalloc(reinterpret_cast<void **>(&eager_epoch_dev[r]),
                                    eager_sync_slots * sizeof(uint32_t)));
                check(hipMemset(eager_epoch_dev[r], 0, eager_sync_slots * sizeof(uint32_t)));
                check(hipHostGetDevicePointer(reinterpret_cast<void **>(&eager_sync_dev[r]), eager_sync_host, 0));
            }
            eager_tp_cursor = {};
            eager_ep_cursor = {};
        }
    }
    tp_pair_parity = {};
    ep_pair_parity = {};
    tp_last_two_shot = {};
    check(hipSetDevice(physical[0]));
    return host_reduce;
}
void Residency::upload() {
    const auto vmm = std::getenv("SHELF_ARENA_VMM");
    if (!multi_gpu_vmm_allowed(ranks, vmm ? vmm : ""))
        throw std::runtime_error("Hy4 の複数 GPU 実行では SHELF_ARENA_VMM=1 を使用できません");
    auto profile = std::getenv("SHELF_HY4_PROFILE_EP");
    const bool host_reduce = configure_transports();
    const auto begin = std::chrono::steady_clock::now();
    constexpr size_t chunk = 16ull << 20;
    void *buffer = nullptr;
    std::vector<uint16_t> nmajor_tmp;
    std::vector<uint8_t> strided_tmp;
    std::vector<size_t> shard_remaining;
    if (model.host_experts == 0 && !model.weight_files.empty()) {
        shard_remaining.assign(model.weight_files.size(), 0);
        for (int r = 0; r < ranks; ++r)
            for (const auto *w : model.upload_order[r])
                if (w->file_index < shard_remaining.size())
                    ++shard_remaining[w->file_index];
        for (int layer = 1; layer < 42; ++layer)
            if (const auto *w = model.find("model.layers." + std::to_string(layer) + ".mlp.gate.weight", 0))
                if (w->file_index < shard_remaining.size())
                    ++shard_remaining[w->file_index];
    }
    check(hipHostMalloc(&buffer, chunk, hipHostMallocPortable));
    try {
        for (int r = 0; r < ranks; ++r) {
            check(hipSetDevice(physical[r]));
            std::memset(buffer, 0, chunk);
            size_t base = 0, used = 0;
            auto flush = [&] {
                if (used) {
                    check(hipMemcpy(weight_base[r] + base, buffer, used, hipMemcpyHostToDevice));
                    used = 0;
                }
            };
            for (const auto *w : model.upload_order[r]) {
                const bool convert = nmajor && w->expert_trellis;
                if (convert) {
                    const uint16_t *src_tiles = static_cast<const uint16_t *>(w->host);
                    if (w->host_row_stride != 0 && w->host_row_stride != w->host_row_bytes) {
                        strided_tmp.resize(w->bytes);
                        copy_weight_host(*w, 0, w->bytes, strided_tmp.data());
                        src_tiles = reinterpret_cast<const uint16_t *>(strided_tmp.data());
                    }
                    nmajor_tmp.resize(w->bytes / sizeof(uint16_t));
                    if (!quantization::exl3::exl3_tiles_to_nmajor(
                            src_tiles, w->spec.shape[0], w->spec.shape[1],
                            w->spec.shape[2] / 16, nmajor_tmp.data(), 1))
                        throw std::runtime_error("N-major 変換に失敗しました");
                }
                for (size_t n = 0; n < w->bytes;) {
                    const size_t pos = w->offset + n, first = pos / chunk * chunk;
                    if (first != base) {
                        flush();
                        base = first;
                    }
                    const size_t local = pos - first, bytes = std::min(chunk - local, w->bytes - n);
                    auto *dest = static_cast<uint8_t *>(buffer) + local;
                    if (convert)
                        std::memcpy(dest, reinterpret_cast<const uint8_t *>(nmajor_tmp.data()) + n, bytes);
                    else
                        copy_weight_host(*w, n, bytes, dest);
                    used = local + bytes;
                    n += bytes;
                }
                if (w->file_index < shard_remaining.size() && shard_remaining[w->file_index] > 0 &&
                    --shard_remaining[w->file_index] == 0)
                    model.drop_weight_file_cache(w->file_index);
            }
            flush();
        }
    } catch (...) {
        check(hipHostFree(buffer));
        throw;
    }
    check(hipHostFree(buffer));
    if (model.host_experts > 0) {
        check(hipSetDevice(physical[0]));
        const int hot = 512 - model.host_experts;
        const int cold = model.host_experts;
        static constexpr std::array<const char *, 3> kProj = {"gate_proj", "up_proj", "down_proj"};
        host_expert_layers.resize(41);
        std::vector<std::array<std::array<size_t, 3>, 3>> offs(41);
        for (int li = 0; li < 41; ++li) {
            auto &layer = host_expert_layers[li];
            size_t total = 0;
            for (int kind = 0; kind < 3; ++kind) {
                size_t t_bytes = 0;
                for (int e = hot; e < 512; ++e) {
                    const std::string key = "model.layers." + std::to_string(li + 1) + ".mlp.experts." +
                                            std::to_string(e) + "." + kProj[kind] + ".trellis";
                    t_bytes += model.at(key, -1).bytes;
                }
                offs[li][kind][0] = total;
                total = align(total + t_bytes);
                offs[li][kind][1] = total;
                total = align(total + size_t(cold) * 1536 * 2);
                offs[li][kind][2] = total;
                total = align(total + size_t(cold) * 1536 * 2);
            }
            total = (total + 4095) & ~size_t(4095);
            void *p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED)
                throw std::runtime_error("ホスト常駐 expert のメモリ確保に失敗しました");
            layer.host = p;
            layer.bytes = total;
            madvise(p, total, MADV_NOHUGEPAGE);
            check(hipHostRegister(p, total, hipHostRegisterMapped));
            layer.registered = true;
            check(hipHostGetDevicePointer(&layer.device, p, 0));
            uint8_t *hp = static_cast<uint8_t *>(layer.host);
            for (int kind = 0; kind < 3; ++kind) {
                layer.planes[kind] = {reinterpret_cast<const uint16_t *>(hp + offs[li][kind][0]),
                                      reinterpret_cast<const uint16_t *>(hp + offs[li][kind][1]),
                                      reinterpret_cast<const uint16_t *>(hp + offs[li][kind][2]), 1536, 1536,
                                      uint32_t(model.expert_bits[li][hot])};
            }
        }
        const unsigned workers =
            std::min<unsigned>(41, std::min<unsigned>(32, std::max(1u, std::thread::hardware_concurrency() / 2)));
        std::atomic<int> next_layer{0};
        auto populate_worker = [&] {
            for (;;) {
                const int li = next_layer.fetch_add(1, std::memory_order_relaxed);
                if (li >= 41)
                    break;
                auto &layer = host_expert_layers[li];
                uint8_t *hp = static_cast<uint8_t *>(layer.host);
                uint8_t *dp = static_cast<uint8_t *>(layer.device);
                for (int kind = 0; kind < 3; ++kind) {
                    size_t t_cur = offs[li][kind][0];
                    size_t suh_cur = offs[li][kind][1];
                    size_t svh_cur = offs[li][kind][2];
                    for (int e = hot; e < 512; ++e) {
                        const std::string stem = "model.layers." + std::to_string(li + 1) + ".mlp.experts." +
                                                 std::to_string(e) + "." + kProj[kind];
                        const auto &tw = model.at(stem + ".trellis", -1);
                        const auto &suhw = model.at(stem + ".suh", -1);
                        const auto &svhw = model.at(stem + ".svh", -1);
                        const uint32_t bits = uint32_t(tw.spec.shape[2] / 16);
                        if (nmajor) {
                            if (!quantization::exl3::exl3_tiles_to_nmajor(
                                static_cast<const uint16_t *>(tw.host), tw.spec.shape[0], tw.spec.shape[1], bits,
                                reinterpret_cast<uint16_t *>(hp + t_cur), 1))
                                throw std::runtime_error("N-major 変換に失敗しました");
                        } else {
                            std::memcpy(hp + t_cur, tw.host, tw.bytes);
                        }
                        std::memcpy(hp + suh_cur, suhw.host, suhw.bytes);
                        std::memcpy(hp + svh_cur, svhw.host, svhw.bytes);
                        layer.gpu_entries[e][kind] = {
                            reinterpret_cast<const uint16_t *>(dp + suh_cur),
                            reinterpret_cast<const uint16_t *>(dp + svh_cur),
                            reinterpret_cast<const uint32_t *>(dp + t_cur), bits, 1536, 1536};
                        t_cur += tw.bytes;
                        suh_cur += suhw.bytes;
                        svh_cur += svhw.bytes;
                    }
                }
            }
        };
        std::vector<std::future<void>> pool;
        pool.reserve(workers);
        for (unsigned i = 0; i < workers; ++i)
            pool.push_back(std::async(std::launch::async, populate_worker));
        for (auto &t : pool)
            t.get();
        if (cpu_moe) {
            for (int li = 0; li < 41; ++li) {
                const auto &p = host_expert_layers[li].planes;
                auto job_id = cpu_moe->job({p[0], p[1], p[2]}, model.host_experts, 10.0f);
                if (!job_id.ok() || job_id.value() != unsigned(li))
                    throw std::runtime_error(job_id.ok() ? "CPU MoE job ID の不整合です"
                                                         : job_id.status().message());
            }
        }
    }
    fprintf(stderr, "weight_upload_s=%.3f\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    for (int r = 0; r < ranks; ++r) {
        check(hipSetDevice(physical[r]));
        if (profile && std::string_view(profile) == "1") {
            check(hipEventCreate(&expert_begin[r]));
            check(hipEventCreate(&expert_end[r]));
        }
        if (tp_size > 1) {
            for (int p = 0; p < 2; ++p) {
                for (auto events : {&tp_ready, &tp_done, &tp_arrived, &tp_consumed, &tp_ag_done})
                    create_event((*events)[r][p], r);
                if (ep_size > 1)
                    for (auto events : {&ep_ready, &ep_done, &ep_arrived, &ep_consumed})
                        create_event((*events)[r][p], r);
            }
            for (int owner = 0; owner < ranks; ++owner)
                create_event(bcast_ready[r][owner], r);
            if (host_reduce)
                check(hipHostMalloc(&reduce_staging[r], tp_prefill_rows * 3072u * 2u, hipHostMallocPortable));
        }
        if (lm_head_tp) {
            for (int p = 0; p < 2; ++p)
                for (auto events : {&lm_ready, &lm_done, &lm_arrived, &lm_consumed})
                    create_event((*events)[r][p], r);
        }
        for (int layer = 1; layer < 42; ++layer)
            upload_experts(r, layer);
        fold_kv_weights(*this, r);
    }
    for (int layer = 1; layer < 42; ++layer) {
        if (const auto *w = model.find("model.layers." + std::to_string(layer) + ".mlp.gate.weight", 0)) {
            const auto *p = static_cast<const uint16_t *>(w->host);
            std::array<float, 512> norms{};
            for (int e = 0; e < 512; ++e) {
                double sq = 0.0;
                bool finite = true;
                const uint16_t *row = p + size_t(e) * 3072;
                for (int c = 0; c < 3072; ++c) {
                    uint32_t bits = uint32_t(row[c]) << 16;
                    float v;
                    std::memcpy(&v, &bits, 4);
                    if (!std::isfinite(v))
                        finite = false;
                    sq += double(v) * double(v);
                }
                float norm = float(std::sqrt(sq));
                norms[e] = (finite && std::isfinite(norm)) ? norm : std::numeric_limits<float>::infinity();
            }
            for (int r = 0; r < ranks; ++r)
                if (gate_expert_norms[r]) {
                    check(hipSetDevice(physical[r]));
                    check(hipMemcpy(gate_expert_norms[r] + (layer - 1) * 512, norms.data(),
                                    512 * sizeof(float), hipMemcpyHostToDevice));
                }
        }
    }
    if (dfly_head_screen || dfly_head_full_kmajor)
        build_dfly_head_tables();
    model.drop_weight_page_cache();
    check(hipSetDevice(physical[0]));
}
void Residency::build_dfly_head_tables() {
    if (!dfly_head_screen && !dfly_head_full_kmajor)
        return;
    const auto begin = std::chrono::steady_clock::now();
    const int parts = dfly_head_screen_sharded ? ranks : 1;
    const uint32_t vocab = hy4_vocab_size / parts;
    constexpr int k_tiles = 3072 / 16;
    const int n_tiles = vocab / 16;
    const size_t bytes = size_t(k_tiles) * n_tiles * 48 * sizeof(uint32_t);
    for (int r = 0; r < parts; ++r) {
        check(hipSetDevice(physical[r]));
        auto scratch = workspace[r];
        const auto *src = static_cast<const uint32_t *>(device(model.at("lm_head.trellis", r)));
        const auto *svh = static_cast<const uint16_t *>(device(model.at("lm_head.svh", r)));
        if (!dfly_head_screen_sharded && lm_head_tp) {
            const auto &weight = model.at("lm_head.trellis", -1);
            const auto &scale = model.at("lm_head.svh", -1);
            if (weight.bytes != bytes || scale.bytes != vocab * sizeof(uint16_t))
                throw std::runtime_error("DFly2 語彙射影の重みサイズが一致しません");
            auto *full = dfly_head_kmajor_trellis ? dfly_head_kmajor_trellis :
                         static_cast<uint32_t *>(scratch.next(bytes));
            auto *scale_dst = dfly_head_svh ? dfly_head_svh : static_cast<uint16_t *>(scratch.next(scale.bytes));
            check(hipMemcpyAsync(full, weight.host, bytes, hipMemcpyHostToDevice, compute[r]));
            check(hipMemcpyAsync(scale_dst, scale.host, scale.bytes, hipMemcpyHostToDevice, compute[r]));
            src = full;
            svh = scale_dst;
        }
        if (dfly_head_screen) {
            auto *nmajor = dfly_head_nmajor_trellis_rank[r];
            if (!nmajor)
                nmajor = static_cast<uint16_t *>(scratch.next(bytes));
            check(shelf_hy4_trellis_to_nmajor(src, reinterpret_cast<uint32_t *>(nmajor), k_tiles, n_tiles, 48,
                                              compute[r]));
            check(kernel::build_head_screen_exl3_mul24(nmajor, svh, dfly_head_screen_codes_rank[r],
                                                       dfly_head_screen_scales_rank[r], vocab, 3072u,
                                                       kernel::HeadScreenMode::Bit3, compute[r]));
        }
    }
    for (int r = 0; r < parts; ++r) {
        check(hipSetDevice(physical[r]));
        check(hipStreamSynchronize(compute[r]));
    }
    check(hipSetDevice(physical[0]));
    fprintf(stderr, "dfly_head_build_ms=%.3f single_gpu=%d screen=%d sharded=%d hot=%u\n",
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(),
            int(model.dfly_single_gpu), int(dfly_head_screen), int(dfly_head_screen_sharded), dfly_head_screen_hot);
}
void Residency::create_event(RankEvent &event, int rank, unsigned flags) {
    check(hipSetDevice(physical[rank]));
    check(hipEventCreateWithFlags(&event.handle, flags));
    event.owner = rank;
}
void Residency::record_event(const RankEvent &event, int rank) const {
    if (event.owner != rank)
        throw std::logic_error("event と記録先 stream の所有 rank が一致しません");
    check(hipEventRecord(event.handle, compute[rank]));
}
void Residency::record_event(const RankEvent &event, int rank, hipStream_t stream) const {
    if (event.owner != rank || (stream != compute[rank] && stream != local_expert[rank]))
        throw std::logic_error("event と記録先 stream の所有 rank が一致しません");
    check(hipEventRecord(event.handle, stream));
}
void Residency::sync_record(const RankEvent &event, bool &recorded, int rank) const {
    if (recorded)
        check(hipEventSynchronize(event));
    record_event(event, rank);
    recorded = true;
}
void Residency::transfer(void *dst, int destination, const void *src, int source, size_t bytes, int prefill_rows) {
    transfer_bytes[source][destination] += bytes;
    std::chrono::steady_clock::time_point begin;
    if (expert_begin[0])
        begin = std::chrono::steady_clock::now();
    void *host = bytes <= transfer_packet_bytes() ? small_staging[source][destination] : nullptr;
    auto copy = [&](hipStream_t stream) {
        if (prefill_rows)
            peer_prefill_packet(dst, src, prefill_rows, destination, stream);
        else
            peer_copy(dst, src, bytes, stream);
    };
    if (!host && !(push ? peer[source][destination] : peer[destination][source]))
        throw std::runtime_error("転送作業域の範囲外です");
    const int p = parity[source][destination];
    const auto &ready_event = ready[source][destination][p];
    const auto &ack_event = ack[destination][source][p];
    check(hipEventSynchronize(push && !host ? ready_event : ack_event));
    parity[source][destination] = p ^ 1;
    if (!host && push) {
        check(hipSetDevice(physical[destination]));
        record_event(ack_event, destination);
        check(hipSetDevice(physical[source]));
        check(hipStreamWaitEvent(compute[source], ack_event, 0));
        copy(compute[source]);
        record_event(ready_event, source);
        check(hipSetDevice(physical[destination]));
        check(hipStreamWaitEvent(compute[destination], ready_event, 0));
    } else {
        check(hipSetDevice(physical[source]));
        if (host)
            check(hipMemcpyAsync(host, src, bytes, hipMemcpyDeviceToHost, compute[source]));
        record_event(ready_event, source);
        check(hipSetDevice(physical[destination]));
        check(hipStreamWaitEvent(compute[destination], ready_event, 0));
        if (host)
            check(hipMemcpyAsync(dst, host, bytes, hipMemcpyHostToDevice, compute[destination]));
        else
            copy(compute[destination]);
        record_event(ack_event, destination);
        check(hipSetDevice(physical[source]));
        check(hipStreamWaitEvent(compute[source], ack_event, 0));
        check(hipSetDevice(physical[destination]));
    }
    if (expert_begin[0])
        transfer_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
}
void Residency::abort_collectives() {
    if (all_barrier) all_barrier->abort();
    for (auto &barrier : tp_barrier) if (barrier) barrier->abort();
    for (auto &barrier : ep_barrier) if (barrier) barrier->abort();
}
void Residency::reset_collectives() {
    if (all_barrier) all_barrier->reset();
    for (auto &barrier : tp_barrier) if (barrier) barrier->reset();
    for (auto &barrier : ep_barrier) if (barrier) barrier->reset();
}
void Residency::tp_sum(void *data, int rank, size_t bytes, GraphCapture *capture) {
    if (tp_size <= 1)
        return;
    const size_t max_chunk =
        (!capture && tp_size == 2 && tp_eager_gpu_barrier) ? ((tp_prefill_rows * 3072u * 2u) / 2u)
                                                           : (tp_prefill_rows * 3072u * 2u);
    if (capture || bytes <= max_chunk) {
        if (tp_size == 4)
            reduce_tp4(data, rank, bytes, capture);
        else
            reduce_pair(data, rank, bytes, false, capture);
        return;
    }
    for (size_t off = 0; off < bytes; off += max_chunk) {
        const size_t chunk = std::min(max_chunk, bytes - off);
        auto *ptr = static_cast<uint8_t *>(data) + off;
        if (tp_size == 4)
            reduce_tp4(ptr, rank, chunk, nullptr);
        else
            reduce_pair(ptr, rank, chunk, false, nullptr);
    }
}
void Residency::tp_sum_f32(void *dst_bf16, const float *src_f32, int rank, size_t bf16_bytes, GraphCapture *capture) {
    if (tp_size <= 1)
        return;
    const size_t max_bf16 =
        (!capture && tp_size == 2 && tp_eager_gpu_barrier) ? (6u << 20) : ((tp_prefill_rows * 3072u * 2u) / 2u);
    for (size_t off = 0; off < bf16_bytes; off += max_bf16) {
        size_t chunk = std::min(max_bf16, bf16_bytes - off);
        auto *dst = static_cast<uint8_t *>(dst_bf16) + off;
        const float *src = src_f32 + off / 2u;
        if (tp_size == 4)
            reduce_tp4(dst, rank, chunk, capture, src);
        else
            reduce_pair(dst, rank, chunk, false, capture, src);
    }
}
void Residency::moe_sum(uint16_t *routed, const float *partial, uint16_t *&shared, int rows, int owner, int rank,
                        GraphCapture *capture) {
    const size_t count = size_t(rows) * 1536;
    const size_t routed_bytes = count * sizeof(uint16_t);
    const size_t shared_bytes = count * sizeof(float);
    constexpr size_t half_ep = tp_prefill_rows * 1536u;
    constexpr size_t half_tp = tp_prefill_rows * 3072u;
    if (tp_size != 2 || ep_size != 2 || !capture || !capture->continuous() || shared_bytes > half_ep) {
        tp_sum_f32_bcast(routed, partial, shared, shared_bytes, owner, rank, routed_bytes, capture);
        ep_reduce(routed, rank, routed_bytes, capture);
        return;
    }
    tp_bytes[rank] = shared_bytes;
    all_barrier->arrive_and_wait();
    const bool mismatch = std::any_of(tp_bytes.begin(), tp_bytes.end(), [&](size_t bytes) {
        return bytes != shared_bytes;
    });
    all_barrier->arrive_and_wait();
    if (mismatch)
        throw std::runtime_error("MoE の rank 間で行数が一致しません");
    const int tp_peer = rank ^ 1, ep_peer = rank ^ 2;
    const size_t tp_offset = capture->step_parity(0) * half_tp;
    const size_t ep_offset = capture->step_parity(1) * half_ep;
    auto tp_slot = [&](int r) { return static_cast<uint8_t *>(tp_recv[r]) + tp_offset; };
    auto ep_slot = [&](int r) { return static_cast<uint8_t *>(ep_recv[r]) + ep_offset; };
    if (rank == owner)
        peer_copy_pair(tp_slot(tp_peer), partial, tp_slot(tp_peer) + half_ep, shared, shared_bytes, compute[rank]);
    else
        peer_copy(tp_slot(tp_peer), partial, shared_bytes, compute[rank]);
    capture->sync_ranks((1u << rank) | (1u << tp_peer));
    tp_add_f32_to_bf16(routed, partial, reinterpret_cast<const float *>(tp_slot(rank)), count, compute[rank],
                       ep_slot(ep_peer));
    capture->sync_ranks((1u << rank) | (1u << ep_peer));
    tp_add_bf16(routed, ep_slot(rank), routed_bytes, compute[rank]);
    if (rank != owner)
        shared = reinterpret_cast<uint16_t *>(tp_slot(rank) + half_ep);
}
void Residency::tp_sum_f32_bcast(void *dst_bf16, const float *src_f32, uint16_t *&bcast_data, size_t bcast_bytes,
                                 int bcast_owner, int rank, size_t bf16_bytes, GraphCapture *capture) {
    if (tp_size <= 1)
        return;
    if (!bcast_bytes) {
        tp_sum_f32(dst_bf16, src_f32, rank, bf16_bytes, capture);
        return;
    }
    if (capture) {
        if (tp_size == 4)
            reduce_tp4(dst_bf16, rank, bf16_bytes, capture, src_f32, &bcast_data, bcast_bytes, bcast_owner, false);
        else
            reduce_pair(dst_bf16, rank, bf16_bytes, false, capture, src_f32, &bcast_data, bcast_bytes, bcast_owner, false);
        return;
    }
    if (tp_eager_gpu_barrier) {
        const size_t max_r = tp_size == 4 ? (1u << 20) : (3u << 20);
        const size_t max_b = 6u << 20;
        if (bf16_bytes <= max_r && bcast_bytes <= max_b) {
            if (tp_size == 4)
                reduce_tp4(dst_bf16, rank, bf16_bytes, nullptr, src_f32, &bcast_data, bcast_bytes, bcast_owner, false);
            else
                reduce_pair(dst_bf16, rank, bf16_bytes, false, nullptr, src_f32, &bcast_data, bcast_bytes, bcast_owner, false);
            return;
        }
        const size_t chunks = std::max((bf16_bytes + max_r - 1) / max_r, (bcast_bytes + max_b - 1) / max_b);
        size_t r_off = 0;
        size_t b_off = 0;
        for (size_t c = 0; c < chunks; ++c) {
            const size_t r_rem = bf16_bytes - r_off;
            const size_t b_rem = bcast_bytes - b_off;
            const size_t r_chunk = (c + 1 == chunks) ? r_rem : std::min(r_rem, ((r_rem / (chunks - c)) + 15u) & ~size_t(15));
            const size_t b_chunk = (c + 1 == chunks) ? b_rem : std::min(b_rem, ((b_rem / (chunks - c)) + 15u) & ~size_t(15));
            uint16_t *b_ptr = bcast_data + b_off / sizeof(uint16_t);
            auto *r_ptr = static_cast<uint8_t *>(dst_bf16) + r_off;
            const float *s_ptr = src_f32 + r_off / 2u;
            if (tp_size == 4)
                reduce_tp4(r_ptr, rank, r_chunk, nullptr, s_ptr, &b_ptr, b_chunk, bcast_owner, true);
            else
                reduce_pair(r_ptr, rank, r_chunk, false, nullptr, s_ptr, &b_ptr, b_chunk, bcast_owner, true);
            r_off += r_chunk;
            b_off += b_chunk;
        }
        return;
    }
    tp_sum_f32(dst_bf16, src_f32, rank, bf16_bytes, nullptr);
    if (bcast_bytes > 0)
        tp_broadcast_fallback(bcast_data, bcast_bytes, bcast_owner, rank);
}
void Residency::ep_reduce(void *data, int rank, size_t bytes, GraphCapture *capture) {
    if (ep_size <= 1)
        return;
    const size_t max_chunk =
        (!capture && tp_eager_gpu_barrier) ? ((tp_prefill_rows * 1536u * 2u) / 2u) : (tp_prefill_rows * 1536u * 2u);
    if (capture || bytes <= max_chunk) {
        reduce_pair(data, rank, bytes, true, capture);
        return;
    }
    for (size_t off = 0; off < bytes; off += max_chunk) {
        const size_t chunk = std::min(max_chunk, bytes - off);
        reduce_pair(static_cast<uint8_t *>(data) + off, rank, chunk, true, nullptr);
    }
}
void Residency::tp_bcast_shared_async(void *shared_ptr, size_t shared_bytes, int shared_owner, int rank) {
    if (tp_size <= 1 || shared_bytes == 0)
        return;
    const int group = rank / tp_size;
    const int first = group * tp_size;
    const int end = first + tp_size;
    check(hipSetDevice(physical[rank]));
    tp_bcast_slot[0][rank] = shared_ptr;
    if (rank != shared_owner) {
        check(hipEventSynchronize(local_done[shared_owner]));
        record_event(bcast_ready[rank][shared_owner], rank, compute[rank]);
    }
    tp_barrier[group]->arrive_and_wait();
    if (rank == shared_owner) {
        for (int dst = first; dst < end; ++dst)
            if (dst != shared_owner)
                check(hipStreamWaitEvent(local_expert[rank], bcast_ready[dst][rank], 0));
        if (tp_size == 4) {
            for (int step : {1, 2, 3})
                tp4_eager_copy(tp_bcast_slot[0][rank ^ step], shared_ptr, shared_bytes, local_expert[rank]);
        } else {
            const int other = shared_owner == first ? first + 1 : first;
            peer_copy(tp_bcast_slot[0][other], shared_ptr, shared_bytes, local_expert[rank]);
        }
        record_event(local_done[rank], rank, local_expert[rank]);
    }
}
void Residency::tp_broadcast_fallback(uint16_t *bcast_data, size_t bcast_bytes, int bcast_owner, int rank) {
    if (tp_size <= 1 || bcast_bytes == 0)
        return;
    const int group = rank / tp_size;
    const int first = group * tp_size;
    const int end = first + tp_size;
    auto &barrier = tp_barrier[group];
    bool wait_for_readers = !push;
    for (int dst = first; dst < end; ++dst)
        wait_for_readers |= dst != bcast_owner && !peer[bcast_owner][dst];
    const size_t max_chunk = tp_prefill_rows * 3072u * 2u;
    for (size_t off = 0; off < bcast_bytes; off += max_chunk) {
        const size_t chunk = std::min(max_chunk, bcast_bytes - off);
        auto *ptr = reinterpret_cast<uint8_t *>(bcast_data) + off;
        const int p = tp_size == 4 ? tp_parity[rank] : tp_parity[group];
        check(hipSetDevice(physical[rank]));
        if (tp_recorded[rank][p])
            check(hipEventSynchronize(tp_consumed[rank][p]));
        tp_bcast_slot[0][rank] = ptr;
        tp_bcast_bytes_slot[0][rank] = chunk;
        record_event(tp_ready[rank][p], rank);
        barrier->arrive_and_wait();
        bool mismatch = false;
        for (int r = first; r < end; ++r)
            if (tp_bcast_bytes_slot[0][r] != tp_bcast_bytes_slot[0][first])
                mismatch = true;
        if (mismatch)
            throw std::runtime_error("collective の転送サイズが一致しません");
        if (rank == bcast_owner) {
            bool need_stage = false;
            for (int dst = first; dst < end; ++dst) {
                if (dst == bcast_owner)
                    continue;
                auto mode = select_reduce_transport(push, peer[bcast_owner][dst], peer[dst][bcast_owner]);
                if (mode == ReduceTransport::push) {
                    check(hipStreamWaitEvent(compute[rank], tp_ready[dst][p], 0));
                    peer_copy(tp_bcast_slot[0][dst], ptr, chunk, compute[rank]);
                } else if (mode == ReduceTransport::host) {
                    need_stage = true;
                }
            }
            if (need_stage) {
                for (int dst = first; dst < end; ++dst)
                    if (dst != bcast_owner && tp_recorded[dst][p ^ 1])
                        check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p ^ 1], 0));
                check(hipMemcpyAsync(reduce_staging[bcast_owner], ptr, chunk, hipMemcpyDeviceToHost, compute[rank]));
            }
            record_event(tp_done[bcast_owner][p], bcast_owner);
        }
        barrier->arrive_and_wait();
        if (rank != bcast_owner) {
            auto mode = select_reduce_transport(push, peer[bcast_owner][rank], peer[rank][bcast_owner]);
            if (mode == ReduceTransport::push) {
                check(hipStreamWaitEvent(compute[rank], tp_done[bcast_owner][p], 0));
            } else if (mode == ReduceTransport::peer) {
                check(hipStreamWaitEvent(compute[rank], tp_ready[bcast_owner][p], 0));
                peer_copy(ptr, tp_bcast_slot[0][bcast_owner], chunk, compute[rank]);
            } else {
                check(hipStreamWaitEvent(compute[rank], tp_done[bcast_owner][p], 0));
                check(hipMemcpyAsync(ptr, reduce_staging[bcast_owner], chunk, hipMemcpyHostToDevice, compute[rank]));
            }
            record_event(tp_consumed[rank][p], rank);
        }
        if (wait_for_readers) {
            barrier->arrive_and_wait();
            if (rank == bcast_owner) {
                for (int dst = first; dst < end; ++dst)
                    if (dst != bcast_owner)
                        check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p], 0));
                record_event(tp_consumed[rank][p], rank);
            }
        } else if (rank == bcast_owner) {
            record_event(tp_consumed[rank][p], rank);
        }
        tp_recorded[rank][p] = true;
        if (tp_size == 4)
            tp_parity[rank] ^= 1;
        else if (rank == first)
            tp_parity[group] ^= 1;
        barrier->arrive_and_wait();
    }
}
void Residency::reduce_tp4(void *data, int rank, size_t bytes, GraphCapture *capture, const float *f32_src,
                           uint16_t **bcast_data, size_t bcast_bytes, int bcast_owner, bool copy_bcast) {
    const size_t src_bytes = f32_src ? bytes * 2u : bytes;
    const size_t elem_size = f32_src ? sizeof(float) : sizeof(uint16_t);
    auto slot_2m = [&](int dst, int src, int parity_idx) -> uint8_t * {
        int idx = src < dst ? src : src - 1;
        return static_cast<uint8_t *>(tp_recv[dst]) + (size_t(parity_idx) * 3 + idx) * (2u << 20);
    };
    auto slot_12m_routed = [&](int dst, int src, int parity_idx) -> uint8_t * {
        int idx = src < dst ? src : src - 1;
        return static_cast<uint8_t *>(tp_recv[dst]) + size_t(parity_idx) * (12u << 20) + size_t(idx) * (2u << 20);
    };
    auto slot_12m_bcast = [&](int dst, int parity_idx) -> uint8_t * {
        return static_cast<uint8_t *>(tp_recv[dst]) + size_t(parity_idx) * (12u << 20) + (6u << 20);
    };
    auto sum4 = [&](void *dst_ptr, const void *s0, const void *s1, const void *s2, const void *s3, size_t chunk_src) {
        if (f32_src)
            tp_sum_f32_to_bf16_4(dst_ptr, static_cast<const float *>(s0), static_cast<const float *>(s1),
                                 static_cast<const float *>(s2), static_cast<const float *>(s3), chunk_src / 4u,
                                 compute[rank]);
        else
            tp_sum_bf16_4(dst_ptr, s0, s1, s2, s3, chunk_src, compute[rank]);
    };
    if (capture) {
        if (src_bytes > (2u << 20) || bcast_bytes > (6u << 20))
            throw std::runtime_error("Graph capture の転送サイズが大きすぎます");
        const int buf_slot = int(capture->step_parity(0));
        tp_ptr[rank] = data;
        tp_src_ptr[rank] = f32_src ? static_cast<const void *>(f32_src) : data;
        tp_bytes[rank] = src_bytes;
        tp_bcast_bytes_slot[0][rank] = bcast_bytes;
        tp_barrier[0]->arrive_and_wait();
        bool mismatch = false;
        for (int k = 1; k < 4; ++k)
            if (tp_bytes[k] != tp_bytes[0] || tp_bcast_bytes_slot[0][k] != tp_bcast_bytes_slot[0][0])
                mismatch = true;
        tp_barrier[0]->arrive_and_wait();
        if (mismatch)
            throw std::runtime_error("collective の転送サイズが一致しません");
        peer_copy_fanout(slot_12m_routed(rank ^ 1, rank, buf_slot), slot_12m_routed(rank ^ 2, rank, buf_slot),
                         slot_12m_routed(rank ^ 3, rank, buf_slot), tp_src_ptr[rank], src_bytes, compute[rank]);
        if (bcast_bytes > 0 && rank == bcast_owner)
            peer_copy_fanout(slot_12m_bcast(rank ^ 1, buf_slot), slot_12m_bcast(rank ^ 2, buf_slot),
                             slot_12m_bcast(rank ^ 3, buf_slot), *bcast_data, bcast_bytes, compute[rank]);
        capture->step(0);
        const void *srcs[4]{};
        for (int k = 0; k < 4; ++k)
            srcs[k] = k == rank ? tp_src_ptr[rank]
                                : slot_12m_routed(rank, k, buf_slot);
        sum4(tp_ptr[rank], srcs[0], srcs[1], srcs[2], srcs[3], src_bytes);
        if (bcast_bytes > 0 && rank != bcast_owner)
            *bcast_data = reinterpret_cast<uint16_t *>(slot_12m_bcast(rank, buf_slot));
        return;
    }
    if (tp_eager_gpu_barrier && src_bytes <= (2u << 20) && bcast_bytes <= (6u << 20)) {
        const int p = tp_pair_parity[rank];
        check(hipSetDevice(physical[rank]));
        tp_ptr_slot[p][rank] = data;
        tp_src_slot[p][rank] = f32_src ? static_cast<const void *>(f32_src) : data;
        tp_bytes_slot[p][rank] = src_bytes;
        tp_bcast_bytes_slot[p][rank] = bcast_bytes;
        tp_barrier[0]->arrive_and_wait();
        bool mismatch = false;
        for (int k = 1; k < 4; ++k)
            if (tp_bytes_slot[p][k] != tp_bytes_slot[p][0] ||
                tp_bcast_bytes_slot[p][k] != tp_bcast_bytes_slot[p][0])
                mismatch = true;
        if (mismatch)
            throw std::runtime_error("collective の転送サイズが一致しません");
        peer_copy_fanout(slot_12m_routed(rank ^ 1, rank, p), slot_12m_routed(rank ^ 2, rank, p),
                         slot_12m_routed(rank ^ 3, rank, p), tp_src_slot[p][rank], src_bytes, compute[rank]);
        if (bcast_bytes > 0 && rank == bcast_owner)
            peer_copy_fanout(slot_12m_bcast(rank ^ 1, p), slot_12m_bcast(rank ^ 2, p), slot_12m_bcast(rank ^ 3, p),
                             *bcast_data, bcast_bytes, compute[rank]);
        const size_t s = eager_tp_cursor[rank]++ & 31u;
        tp_graph_barrier(eager_epoch_dev[rank] + s, eager_sync_dev[rank] + s * 4u, rank, 0xfu, compute[rank]);
        const void *srcs[4]{};
        for (int k = 0; k < 4; ++k)
            srcs[k] = k == rank ? tp_src_slot[p][rank] : slot_12m_routed(rank, k, p);
        sum4(data, srcs[0], srcs[1], srcs[2], srcs[3], src_bytes);
        if (bcast_bytes > 0 && rank != bcast_owner) {
            uint8_t *recv_bcast = slot_12m_bcast(rank, p);
            if (copy_bcast)
                peer_copy(*bcast_data, recv_bcast, bcast_bytes, compute[rank]);
            else
                *bcast_data = reinterpret_cast<uint16_t *>(recv_bcast);
        }
        tp_last_two_shot[rank] = false;
        tp_pair_parity[rank] = p ^ 1;
        return;
    }
    if (tp_eager_gpu_barrier && bcast_bytes == 0 && src_bytes > (2u << 20) && src_bytes <= (24u << 20)) {
        const int p = tp_pair_parity[rank];
        check(hipSetDevice(physical[rank]));
        tp_ptr_slot[p][rank] = data;
        tp_src_slot[p][rank] = f32_src ? static_cast<const void *>(f32_src) : data;
        tp_bytes_slot[p][rank] = src_bytes;
        tp_barrier[0]->arrive_and_wait();
        bool mismatch = false;
        for (int k = 1; k < 4; ++k)
            if (tp_bytes_slot[p][k] != tp_bytes_slot[p][0])
                mismatch = true;
        if (mismatch)
            throw std::runtime_error("collective の転送サイズが一致しません");
        if (!tp_last_two_shot[rank]) {
            const size_t s0 = eager_tp_cursor[rank]++ & 31u;
            tp_graph_barrier(eager_epoch_dev[rank] + s0, eager_sync_dev[rank] + s0 * 4u, rank, 0xfu, compute[rank]);
        }
        const size_t count = bytes / 2u;
        const size_t chunk_elems = ((count + 3) / 4 + 7) & ~size_t(7);
        std::array<size_t, 4> first_elem{}, elem_len{}, dst_off{}, dst_len{};
        for (int q = 0; q < 4; ++q) {
            first_elem[q] = std::min(size_t(q) * chunk_elems, count);
            elem_len[q] = std::min(chunk_elems, count - first_elem[q]);
            dst_off[q] = first_elem[q] * 2u;
            dst_len[q] = elem_len[q] * 2u;
        }
        const size_t slot_stride = (tp_prefill_rows * 3072u * 2u) / 4u;
        auto slot_slice = [&](int dst, int src) -> uint8_t * {
            int idx = src < dst ? src : src - 1;
            return static_cast<uint8_t *>(tp_recv[dst]) + size_t(idx) * slot_stride;
        };
        if (f32_src && count % 32 == 0) {
            std::array<void *, 3> dst{};
            std::array<const float *, 3> src{};
            for (int i = 0; i < 3; ++i) {
                const int peer_rank = rank ^ (i + 1);
                dst[i] = slot_slice(peer_rank, rank);
                src[i] = f32_src + first_elem[peer_rank];
            }
            tp4_scatter_slices(dst, src, chunk_elems, compute[rank]);
        } else {
            for (int step : {1, 2, 3}) {
                const int dst = rank ^ step;
                if (f32_src)
                    tp4_eager_copy(slot_slice(dst, rank), f32_src + first_elem[dst], elem_len[dst] * sizeof(float),
                              compute[rank]);
                else
                    tp4_eager_copy(slot_slice(dst, rank), static_cast<const uint8_t *>(data) + dst_off[dst], dst_len[dst],
                              compute[rank]);
            }
        }
        const size_t s1 = eager_tp_cursor[rank]++ & 31u;
        tp_graph_barrier(eager_epoch_dev[rank] + s1, eager_sync_dev[rank] + s1 * 4u, rank, 0xfu, compute[rank]);
        auto *my_dst = static_cast<uint8_t *>(data) + dst_off[rank];
        std::array<const void *, 4> srcs{};
        for (int k = 0; k < 4; ++k)
            srcs[k] = k == rank
                          ? (static_cast<const uint8_t *>(tp_src_slot[p][rank]) + first_elem[rank] * elem_size)
                          : static_cast<const void *>(slot_slice(rank, k));
        std::array<void *, 4> destinations{};
        for (int step = 0; step < 4; ++step)
            destinations[step] = static_cast<uint8_t *>(tp_ptr_slot[p][rank ^ step]) + dst_off[rank];
        if (!f32_src || !tp4_sum_to_four(destinations, srcs, elem_len[rank], compute[rank])) {
            sum4(my_dst, srcs[0], srcs[1], srcs[2], srcs[3], elem_len[rank] * elem_size);
            for (int step : {1, 2, 3})
                tp4_eager_copy(static_cast<uint8_t *>(tp_ptr_slot[p][rank ^ step]) + dst_off[rank], my_dst,
                               dst_len[rank], compute[rank]);
        }
        const size_t s2 = eager_tp_cursor[rank]++ & 31u;
        tp_graph_barrier(eager_epoch_dev[rank] + s2, eager_sync_dev[rank] + s2 * 4u, rank, 0xfu, compute[rank]);
        tp_last_two_shot[rank] = true;
        tp_pair_parity[rank] = p ^ 1;
        return;
    }
    const int p = tp_parity[rank];
    check(hipSetDevice(physical[rank]));
    if (tp_recorded[rank][p])
        check(hipEventSynchronize(tp_consumed[rank][p]));
    tp_ptr[rank] = data;
    tp_src_ptr[rank] = f32_src ? static_cast<const void *>(f32_src) : data;
    tp_bytes[rank] = src_bytes;
    record_event(tp_ready[rank][p], rank);
    tp_barrier[0]->arrive_and_wait();
    if (tp_bytes[rank] != tp_bytes[0] || src_bytes > tp_prefill_rows * 3072u * 2u)
        throw std::runtime_error("collective の転送サイズが一致しません");
    if (src_bytes <= (2u << 20)) {
        bool need_stage = false;
        for (int dst = 0; dst < 4; ++dst) {
            if (dst == rank)
                continue;
            if (push && peer[rank][dst]) {
                if (tp_recorded[dst][p])
                    check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p], 0));
                peer_copy(slot_2m(dst, rank, p), tp_src_ptr[rank], src_bytes, compute[rank]);
            } else if (push || !peer[dst][rank]) {
                need_stage = true;
            }
        }
        if (need_stage) {
            for (int dst = 0; dst < 4; ++dst)
                if (dst != rank && tp_recorded[dst][p ^ 1])
                    check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p ^ 1], 0));
            check(hipMemcpyAsync(reduce_staging[rank], tp_src_ptr[rank], src_bytes, hipMemcpyDeviceToHost,
                                 compute[rank]));
        }
        record_event(tp_done[rank][p], rank);
        tp_barrier[0]->arrive_and_wait();
        const void *srcs[4]{};
        srcs[rank] = tp_src_ptr[rank];
        for (int src = 0; src < 4; ++src) {
            if (src == rank)
                continue;
            auto mode = select_reduce_transport(push, peer[src][rank], peer[rank][src]);
            uint8_t *dst_slot = slot_2m(rank, src, p);
            srcs[src] = dst_slot;
            if (mode == ReduceTransport::push) {
                check(hipStreamWaitEvent(compute[rank], tp_done[src][p], 0));
            } else if (mode == ReduceTransport::peer) {
                check(hipStreamWaitEvent(compute[rank], tp_ready[src][p], 0));
                peer_copy(dst_slot, tp_src_ptr[src], src_bytes, compute[rank]);
            } else {
                check(hipStreamWaitEvent(compute[rank], tp_done[src][p], 0));
                check(hipMemcpyAsync(dst_slot, reduce_staging[src], src_bytes, hipMemcpyHostToDevice, compute[rank]));
            }
        }
        if (!push) {
            record_event(tp_arrived[rank][p], rank);
            tp_barrier[0]->arrive_and_wait();
            for (int dst = 0; dst < 4; ++dst)
                if (dst != rank && peer[dst][rank])
                    check(hipStreamWaitEvent(compute[rank], tp_arrived[dst][p], 0));
        }
        sum4(tp_ptr[rank], srcs[0], srcs[1], srcs[2], srcs[3], src_bytes);
        record_event(tp_consumed[rank][p], rank);
        tp_recorded[rank][p] = true;
        tp_parity[rank] ^= 1;
        tp_barrier[0]->arrive_and_wait();
        if (bcast_bytes > 0)
            tp_broadcast_fallback(*bcast_data, bcast_bytes, bcast_owner, rank);
        return;
    }
    const size_t count = bytes / 2;
    const size_t chunk_elems = ((count + 3) / 4 + 7) & ~size_t(7);
    std::array<size_t, 4> src_off{}, src_len{}, dst_off{}, dst_len{};
    for (int q = 0; q < 4; ++q) {
        size_t first_elem = std::min(size_t(q) * chunk_elems, count);
        size_t elem_len = std::min(chunk_elems, count - first_elem);
        src_off[q] = first_elem * elem_size;
        src_len[q] = elem_len * elem_size;
        dst_off[q] = first_elem * 2u;
        dst_len[q] = elem_len * 2u;
    }
    const size_t slot_stride = (tp_prefill_rows * 3072u * 2u) / 4;
    auto slot_slice = [&](int dst, int src) -> uint8_t * {
        int idx = src < dst ? src : src - 1;
        return static_cast<uint8_t *>(tp_recv[dst]) + size_t(idx) * slot_stride;
    };
    bool need_stage_p1 = false;
    for (int dst = 0; dst < 4; ++dst) {
        if (dst == rank)
            continue;
        if (push && peer[rank][dst]) {
            if (tp_recorded[dst][p ^ 1])
                check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p ^ 1], 0));
            peer_copy(slot_slice(dst, rank), static_cast<const uint8_t *>(tp_src_ptr[rank]) + src_off[dst],
                      src_len[dst], compute[rank]);
        } else if (push || !peer[dst][rank]) {
            need_stage_p1 = true;
        }
    }
    if (need_stage_p1) {
        for (int dst = 0; dst < 4; ++dst)
            if (dst != rank && tp_recorded[dst][p ^ 1])
                check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p ^ 1], 0));
        check(hipMemcpyAsync(reduce_staging[rank], tp_src_ptr[rank], src_bytes, hipMemcpyDeviceToHost, compute[rank]));
    }
    record_event(tp_done[rank][p], rank);
    tp_barrier[0]->arrive_and_wait();
    const void *rs_srcs[4]{};
    rs_srcs[rank] = static_cast<const uint8_t *>(tp_src_ptr[rank]) + src_off[rank];
    for (int src = 0; src < 4; ++src) {
        if (src == rank)
            continue;
        auto mode = select_reduce_transport(push, peer[src][rank], peer[rank][src]);
        uint8_t *dst_slot = slot_slice(rank, src);
        rs_srcs[src] = dst_slot;
        if (mode == ReduceTransport::push) {
            check(hipStreamWaitEvent(compute[rank], tp_done[src][p], 0));
        } else if (mode == ReduceTransport::peer) {
            check(hipStreamWaitEvent(compute[rank], tp_ready[src][p], 0));
            peer_copy(dst_slot, static_cast<const uint8_t *>(tp_src_ptr[src]) + src_off[rank], src_len[rank],
                      compute[rank]);
        } else {
            check(hipStreamWaitEvent(compute[rank], tp_done[src][p], 0));
            check(hipMemcpyAsync(dst_slot, static_cast<const uint8_t *>(reduce_staging[src]) + src_off[rank],
                                 src_len[rank], hipMemcpyHostToDevice, compute[rank]));
        }
    }
    sum4(static_cast<uint8_t *>(tp_ptr[rank]) + dst_off[rank], rs_srcs[0], rs_srcs[1], rs_srcs[2], rs_srcs[3],
         src_len[rank]);
    record_event(tp_arrived[rank][p], rank);
    tp_barrier[0]->arrive_and_wait();
    bool need_stage_p2 = false;
    for (int dst = 0; dst < 4; ++dst) {
        if (dst == rank)
            continue;
        if (push && peer[rank][dst]) {
            check(hipStreamWaitEvent(compute[rank], tp_arrived[dst][p], 0));
            peer_copy(static_cast<uint8_t *>(tp_ptr[dst]) + dst_off[rank],
                      static_cast<const uint8_t *>(tp_ptr[rank]) + dst_off[rank], dst_len[rank], compute[rank]);
        } else if (push || !peer[dst][rank]) {
            need_stage_p2 = true;
        }
    }
    if (need_stage_p2) {
        for (int dst = 0; dst < 4; ++dst)
            if (dst != rank)
                check(hipStreamWaitEvent(compute[rank], tp_arrived[dst][p], 0));
        check(hipMemcpyAsync(reduce_staging[rank], static_cast<const uint8_t *>(tp_ptr[rank]) + dst_off[rank],
                             dst_len[rank], hipMemcpyDeviceToHost, compute[rank]));
    }
    record_event(tp_ag_done[rank][p], rank);
    tp_barrier[0]->arrive_and_wait();
    for (int src = 0; src < 4; ++src) {
        if (src == rank)
            continue;
        auto mode = select_reduce_transport(push, peer[src][rank], peer[rank][src]);
        if (mode == ReduceTransport::push) {
            check(hipStreamWaitEvent(compute[rank], tp_ag_done[src][p], 0));
        } else if (mode == ReduceTransport::peer) {
            check(hipStreamWaitEvent(compute[rank], tp_arrived[src][p], 0));
            peer_copy(static_cast<uint8_t *>(tp_ptr[rank]) + dst_off[src],
                      static_cast<const uint8_t *>(tp_ptr[src]) + dst_off[src], dst_len[src], compute[rank]);
        } else {
            check(hipStreamWaitEvent(compute[rank], tp_ag_done[src][p], 0));
            check(hipMemcpyAsync(static_cast<uint8_t *>(tp_ptr[rank]) + dst_off[src], reduce_staging[src],
                                 dst_len[src], hipMemcpyHostToDevice, compute[rank]));
        }
    }
    record_event(tp_consumed[rank][p], rank);
    tp_recorded[rank][p] = true;
    tp_parity[rank] ^= 1;
    tp_barrier[0]->arrive_and_wait();
    if (!push) {
        for (int dst = 0; dst < 4; ++dst)
            if (dst != rank && peer[dst][rank])
                check(hipStreamWaitEvent(compute[rank], tp_consumed[dst][p], 0));
    }
    if (bcast_bytes > 0)
        tp_broadcast_fallback(*bcast_data, bcast_bytes, bcast_owner, rank);
}
void Residency::reduce_pair(void *data, int rank, size_t bytes, bool ep, GraphCapture *capture,
                          const float *f32_src, uint16_t **bcast_data, size_t bcast_bytes, int bcast_owner,
                          bool copy_bcast) {
    const size_t src_bytes = f32_src ? bytes * 2u : bytes;
    const size_t max_bytes = tp_prefill_rows * (ep ? 1536u : 3072u) * 2u;
    const size_t half = max_bytes / 2u;
    const int index = ep ? rank % tp_size : rank / tp_size;
    const int a = ep ? index : index * tp_size;
    const int b = ep ? a + tp_size : a + 1;
    const int other = rank == a ? b : a;
    auto &barrier = ep ? ep_barrier[index] : tp_barrier[index];
    auto &recv = ep ? ep_recv : tp_recv;
    auto &ptr = ep ? ep_ptr : tp_ptr;
    auto &src_ptr = ep ? ep_src_ptr : tp_src_ptr;
    auto &pair_bytes = ep ? ep_bytes : tp_bytes;
    auto sum2 = [&](int destination, const void *received) {
        if (f32_src)
            tp_add_f32_to_bf16(ptr[destination], static_cast<const float *>(src_ptr[destination]),
                               static_cast<const float *>(received), bytes / 2u, compute[destination]);
        else
            tp_add_bf16(ptr[destination], received, bytes, compute[destination]);
    };
    if (capture) {
        if (src_bytes > max_bytes || (bcast_bytes > 0 && (ep || src_bytes > (6u << 20) || bcast_bytes > (6u << 20))))
            throw std::runtime_error("collective の転送サイズが一致しません");
        ptr[rank] = data;
        src_ptr[rank] = f32_src ? static_cast<const void *>(f32_src) : data;
        pair_bytes[rank] = src_bytes;
        if (!ep)
            tp_bcast_bytes_slot[0][rank] = bcast_bytes;
        barrier->arrive_and_wait();
        const bool mismatch = pair_bytes[a] != pair_bytes[b] ||
                              (!ep && tp_bcast_bytes_slot[0][a] != tp_bcast_bytes_slot[0][b]);
        barrier->arrive_and_wait();
        if (mismatch)
            throw std::runtime_error("collective の転送サイズが一致しません");
        const uint8_t group = ep_size > 1 && tp_size > 1 ? 2 : (ep ? 1 : 0);
        const uint32_t pair_mask = (1u << rank) | (1u << other);
        auto sync_pair = [&]() {
            if (capture->continuous())
                capture->sync_ranks(pair_mask);
            else
                capture->step(group);
        };
        const bool full_buffer = bcast_bytes == 0 && src_bytes > half;
        if (full_buffer)
            sync_pair();
        const size_t offset = full_buffer ? 0 : capture->step_parity(ep ? 1 : 0) * half;
        peer_copy(static_cast<uint8_t *>(recv[other]) + offset, src_ptr[rank], src_bytes, compute[rank]);
        if (bcast_bytes > 0 && rank == bcast_owner)
            peer_copy(static_cast<uint8_t *>(recv[other]) + offset + (6u << 20), *bcast_data, bcast_bytes,
                      compute[rank]);
        sync_pair();
        sum2(rank, static_cast<uint8_t *>(recv[rank]) + offset);
        if (bcast_bytes > 0 && rank != bcast_owner)
            *bcast_data = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(recv[rank]) + offset + (6u << 20));
        if (full_buffer)
            sync_pair();
        return;
    }
    const size_t bcast_off_in_half = align(src_bytes);
    if (tp_eager_gpu_barrier && src_bytes <= half &&
        (bcast_bytes == 0 || (!ep && bcast_off_in_half + bcast_bytes <= half))) {
        auto &parity_arr = ep ? ep_pair_parity : tp_pair_parity;
        auto &ptr_slot = ep ? ep_ptr_slot : tp_ptr_slot;
        auto &src_slot = ep ? ep_src_slot : tp_src_slot;
        auto &bytes_slot = ep ? ep_bytes_slot : tp_bytes_slot;
        const int p = parity_arr[rank];
        check(hipSetDevice(physical[rank]));
        ptr_slot[p][rank] = data;
        src_slot[p][rank] = f32_src ? static_cast<const void *>(f32_src) : data;
        bytes_slot[p][rank] = src_bytes;
        if (!ep)
            tp_bcast_bytes_slot[p][rank] = bcast_bytes;
        barrier->arrive_and_wait();
        const bool mismatch = bytes_slot[p][a] != bytes_slot[p][b] ||
                              (!ep && tp_bcast_bytes_slot[p][a] != tp_bcast_bytes_slot[p][b]);
        if (mismatch)
            throw std::runtime_error("collective の転送サイズが一致しません");
        const size_t offset = size_t(p) * half;
        peer_copy(static_cast<uint8_t *>(recv[other]) + offset, src_slot[p][rank], src_bytes, compute[rank]);
        if (bcast_bytes > 0 && rank == bcast_owner)
            peer_copy(static_cast<uint8_t *>(recv[other]) + offset + bcast_off_in_half, *bcast_data, bcast_bytes,
                      compute[rank]);
        const uint32_t pair_mask = (1u << a) | (1u << b);
        const size_t slot = ep ? (32u + (eager_ep_cursor[rank]++ & 31u)) : (eager_tp_cursor[rank]++ & 31u);
        tp_graph_barrier(eager_epoch_dev[rank] + slot, eager_sync_dev[rank] + slot * 4u, rank, pair_mask,
                         compute[rank]);
        const uint8_t *received = static_cast<const uint8_t *>(recv[rank]) + offset;
        if (f32_src)
            tp_add_f32_to_bf16(data, f32_src, reinterpret_cast<const float *>(received), bytes / 2u, compute[rank]);
        else
            tp_add_bf16(data, received, bytes, compute[rank]);
        if (bcast_bytes > 0 && rank != bcast_owner) {
            uint8_t *recv_bcast = static_cast<uint8_t *>(recv[rank]) + offset + bcast_off_in_half;
            if (copy_bcast)
                peer_copy(*bcast_data, recv_bcast, bcast_bytes, compute[rank]);
            else
                *bcast_data = reinterpret_cast<uint16_t *>(recv_bcast);
        }
        parity_arr[rank] = p ^ 1;
        return;
    }
    auto &ready_events = ep ? ep_ready : tp_ready;
    auto &done_events = ep ? ep_done : tp_done;
    auto &arrived_events = ep ? ep_arrived : tp_arrived;
    auto &consumed_events = ep ? ep_consumed : tp_consumed;
    auto &recorded = ep ? ep_recorded : tp_recorded;
    auto &parity = ep ? ep_parity[index] : tp_parity[index];
    const int p = parity;
    check(hipSetDevice(physical[rank]));
    if (recorded[rank][p])
        check(hipEventSynchronize(consumed_events[rank][p]));
    ptr[rank] = data;
    src_ptr[rank] = f32_src ? static_cast<const void *>(f32_src) : data;
    pair_bytes[rank] = src_bytes;
    record_event(ready_events[rank][p], rank);
    barrier->arrive_and_wait();
    if (rank == a) {
        if (pair_bytes[a] != pair_bytes[b] || src_bytes > max_bytes)
            throw std::runtime_error("collective の転送サイズが一致しません");
        for (int source : {a, b}) {
            const int destination = source == a ? b : a;
            auto mode = select_reduce_transport(push, peer[source][destination], peer[destination][source]);
            if (mode == ReduceTransport::push) {
                check(hipSetDevice(physical[source]));
                check(hipStreamWaitEvent(compute[source], ready_events[source][p], 0));
                if (recorded[destination][p ^ 1])
                    check(hipStreamWaitEvent(compute[source], consumed_events[destination][p ^ 1], 0));
                peer_copy(recv[destination], src_ptr[source], src_bytes, compute[source]);
                record_event(done_events[source][p], source);
                check(hipSetDevice(physical[destination]));
                check(hipStreamWaitEvent(compute[destination], done_events[source][p], 0));
            } else if (mode == ReduceTransport::peer) {
                check(hipSetDevice(physical[destination]));
                check(hipStreamWaitEvent(compute[destination], ready_events[source][p], 0));
                peer_copy(recv[destination], src_ptr[source], src_bytes, compute[destination]);
            } else {
                check(hipSetDevice(physical[source]));
                check(hipMemcpyAsync(reduce_staging[source], src_ptr[source], src_bytes, hipMemcpyDeviceToHost,
                                     compute[source]));
                record_event(done_events[source][p], source);
                check(hipSetDevice(physical[destination]));
                check(hipStreamWaitEvent(compute[destination], done_events[source][p], 0));
                check(hipMemcpyAsync(recv[destination], reduce_staging[source], src_bytes, hipMemcpyHostToDevice,
                                     compute[destination]));
            }
            record_event(arrived_events[destination][p], destination);
        }
        for (int destination : {a, b}) {
            check(hipSetDevice(physical[destination]));
            check(hipStreamWaitEvent(compute[destination], arrived_events[a][p], 0));
            check(hipStreamWaitEvent(compute[destination], arrived_events[b][p], 0));
            sum2(destination, recv[destination]);
            record_event(consumed_events[destination][p], destination);
        }
        recorded[a][p] = recorded[b][p] = true;
        parity ^= 1;
    }
    barrier->arrive_and_wait();
    check(hipSetDevice(physical[rank]));
    if (bcast_bytes > 0 && !ep)
        tp_broadcast_fallback(*bcast_data, bcast_bytes, bcast_owner, rank);
}
void Residency::lm_scatter_hidden(const void *src, size_t bytes, std::array<void *, 4> &dst_out, bool capture) {
    dst_out[0] = const_cast<void *>(src);
    if (!lm_head_tp || tp_size > 1)
        return;
    if (bytes > lm_hidden_chunk_bytes)
        throw std::runtime_error("lm_head hidden チャンク超過です");
    if (capture) {
        for (int r = 1; r < ranks; ++r) {
            dst_out[r] = lm_hidden_buf[r];
            peer_copy(dst_out[r], src, bytes, compute[0]);
        }
        return;
    }
    const int p = lm_parity;
    check(hipSetDevice(physical[0]));
    bool any_host = false;
    for (int r = 1; r < ranks; ++r) {
        if (lm_done_rec[r][p])
            check(hipStreamWaitEvent(compute[0], lm_done[r][p], 0));
        if (!(push ? peer[0][r] : peer[r][0]))
            any_host = true;
    }
    if (any_host)
        check(hipMemcpyAsync(lm_staging[0], src, bytes, hipMemcpyDeviceToHost, compute[0]));
    for (int r = 1; r < ranks; ++r) {
        dst_out[r] = static_cast<char *>(lm_hidden_buf[r]) + size_t(p) * lm_hidden_chunk_bytes;
        if (push && peer[0][r])
            peer_copy(dst_out[r], src, bytes, compute[0]);
    }
    sync_record(lm_ready[0][p], lm_ready_rec[0][p], 0);
    if (any_host)
        check(hipEventSynchronize(lm_ready[0][p]));
    for (int r = 1; r < ranks; ++r) {
        check(hipSetDevice(physical[r]));
        if (push && peer[0][r]) {
            check(hipStreamWaitEvent(compute[r], lm_ready[0][p], 0));
        } else if (!push && peer[r][0]) {
            check(hipStreamWaitEvent(compute[r], lm_ready[0][p], 0));
            peer_copy(dst_out[r], src, bytes, compute[r]);
        } else {
            check(hipMemcpyAsync(dst_out[r], lm_staging[0], bytes, hipMemcpyHostToDevice, compute[r]));
            check(hipStreamSynchronize(compute[r]));
        }
    }
    check(hipSetDevice(physical[0]));
}
void Residency::lm_gather_argmax(const std::array<const float *, 4> &vals, const std::array<const int *, 4> &ids,
                                 int rows, int *out_ids) {
    if (!lm_head_tp || tp_size > 1 || rows <= 0)
        return;
    for (int first = 0; first < rows; first += lm_argmax_max_rows) {
        const int count = std::min(lm_argmax_max_rows, rows - first);
        const size_t bytes = size_t(count) * 8;
        const int p = lm_parity;
        char *base_recv0 = static_cast<char *>(lm_head_recv[0]) + size_t(p) * 4 * lm_argmax_stride;
        check(hipSetDevice(physical[0]));
        tp_argmax_pack(vals[0] + first, ids[0] + first, base_recv0, count, compute[0]);
        for (int r = 1; r < ranks; ++r) {
            void *local_pairs = static_cast<char *>(lm_head_recv[r]) + size_t(p) * lm_argmax_stride;
            void *dst_r = base_recv0 + size_t(r) * lm_argmax_stride;
            check(hipSetDevice(physical[r]));
            tp_argmax_pack(vals[r] + first, ids[r] + first, local_pairs, count, compute[r]);
            auto mode = select_reduce_transport(push, peer[r][0], peer[0][r]);
            if (mode == ReduceTransport::push) {
                if (lm_consumed_rec[0][p])
                    check(hipStreamWaitEvent(compute[r], lm_consumed[0][p], 0));
                peer_copy(dst_r, local_pairs, bytes, compute[r]);
                sync_record(lm_done[r][p], lm_done_rec[r][p], r);
                check(hipSetDevice(physical[0]));
                check(hipStreamWaitEvent(compute[0], lm_done[r][p], 0));
            } else if (mode == ReduceTransport::peer) {
                sync_record(lm_done[r][p], lm_done_rec[r][p], r);
                check(hipSetDevice(physical[0]));
                check(hipStreamWaitEvent(compute[0], lm_done[r][p], 0));
                peer_copy(dst_r, local_pairs, bytes, compute[0]);
            } else {
                check(hipMemcpyAsync(lm_staging[r], local_pairs, bytes, hipMemcpyDeviceToHost, compute[r]));
                sync_record(lm_done[r][p], lm_done_rec[r][p], r);
                check(hipEventSynchronize(lm_done[r][p]));
                check(hipSetDevice(physical[0]));
                check(hipMemcpyAsync(dst_r, lm_staging[r], bytes, hipMemcpyHostToDevice, compute[0]));
            }
        }
        check(hipSetDevice(physical[0]));
        tp_argmax_reduce(base_recv0, lm_argmax_max_rows, ranks, count, out_ids + first, compute[0]);
        sync_record(lm_consumed[0][p], lm_consumed_rec[0][p], 0);
        lm_parity ^= 1;
    }
}
void Residency::lm_gather_logits(const std::array<const float *, 4> &local_logits, int rows, int local_vocab,
                                 int full_vocab, float *out_logits) {
    if (!lm_head_tp || tp_size > 1 || rows <= 0)
        return;
    check(hipSetDevice(physical[0]));
    tp_scatter_logits(local_logits[0], out_logits, rows, local_vocab, full_vocab, 0, compute[0]);
    const int chunk_rows = std::max(1, int(lm_logits_chunk_bytes / (size_t(local_vocab) * sizeof(float))));
    for (int r = 1; r < ranks; ++r) {
        auto mode = select_reduce_transport(push, peer[r][0], peer[0][r]);
        if (mode == ReduceTransport::peer) {
            check(hipSetDevice(physical[r]));
            sync_record(lm_ready[r][0], lm_ready_rec[r][0], r);
            check(hipSetDevice(physical[0]));
            check(hipStreamWaitEvent(compute[0], lm_ready[r][0], 0));
        }
        for (int first = 0; first < rows; first += chunk_rows) {
            const int count = std::min(chunk_rows, rows - first);
            const size_t chunk_bytes = size_t(count) * size_t(local_vocab) * sizeof(float);
            const int p = lm_parity;
            const float *src_r = local_logits[r] + size_t(first) * local_vocab;
            float *recv_r = reinterpret_cast<float *>(
                static_cast<char *>(lm_logits_recv[0]) + size_t(p) * lm_logits_chunk_bytes);
            if (mode == ReduceTransport::push) {
                check(hipSetDevice(physical[r]));
                if (lm_consumed_rec[0][p])
                    check(hipStreamWaitEvent(compute[r], lm_consumed[0][p], 0));
                peer_copy(recv_r, src_r, chunk_bytes, compute[r]);
                sync_record(lm_done[r][p], lm_done_rec[r][p], r);
                check(hipSetDevice(physical[0]));
                check(hipStreamWaitEvent(compute[0], lm_done[r][p], 0));
            } else if (mode == ReduceTransport::peer) {
                check(hipSetDevice(physical[0]));
                peer_copy(recv_r, src_r, chunk_bytes, compute[0]);
            } else {
                check(hipSetDevice(physical[r]));
                check(hipMemcpyAsync(lm_staging[r], src_r, chunk_bytes, hipMemcpyDeviceToHost, compute[r]));
                sync_record(lm_done[r][p], lm_done_rec[r][p], r);
                check(hipEventSynchronize(lm_done[r][p]));
                check(hipSetDevice(physical[0]));
                check(hipMemcpyAsync(recv_r, lm_staging[r], chunk_bytes, hipMemcpyHostToDevice, compute[0]));
                check(hipStreamSynchronize(compute[0]));
            }
            check(hipSetDevice(physical[0]));
            tp_scatter_logits(recv_r, out_logits + size_t(first) * full_vocab, count, local_vocab, full_vocab,
                              r * local_vocab, compute[0]);
            sync_record(lm_consumed[0][p], lm_consumed_rec[0][p], 0);
            lm_parity ^= 1;
        }
        if (mode == ReduceTransport::peer) {
            check(hipSetDevice(physical[0]));
            sync_record(lm_arrived[0][0], lm_arrived_rec[0][0], 0);
            check(hipSetDevice(physical[r]));
            check(hipStreamWaitEvent(compute[r], lm_arrived[0][0], 0));
        }
    }
    check(hipSetDevice(physical[0]));
}
void Residency::tp_argmax(const float *vals, const int *ids, int *out_ids, int rank, int rows, GraphCapture *capture) {
    if (!lm_head_tp || tp_size <= 1 || rows <= 0)
        return;
    if (capture) {
        const int buf_slot = int(capture->step_parity(2));
        auto slot_of = [&](int dst, int src_rank, int parity_idx) -> uint8_t * {
            return static_cast<uint8_t *>(lm_head_recv[dst]) + (size_t(parity_idx) * 4 + src_rank) * lm_argmax_stride;
        };
        uint8_t *local_packed = slot_of(rank, rank, buf_slot);
        tp_argmax_pack(vals, ids, local_packed, rows, compute[rank]);
        for (int dst = 0; dst < ranks; ++dst)
            if (dst != rank)
                peer_copy(slot_of(dst, rank, buf_slot), local_packed, size_t(rows) * 8, compute[rank]);
        capture->step(2);
        tp_argmax_reduce(slot_of(rank, 0, buf_slot), lm_argmax_max_rows, ranks, rows, out_ids, compute[rank]);
        return;
    }
    for (int first = 0; first < rows; first += lm_argmax_max_rows) {
        const int count = std::min(lm_argmax_max_rows, rows - first);
        const size_t bytes = size_t(count) * 8;
        const size_t id_bytes = size_t(count) * sizeof(int);
        const int p = lm_parity;
        check(hipSetDevice(physical[rank]));
        if (lm_arrived_rec[rank][p])
            check(hipEventSynchronize(lm_arrived[rank][p]));
        void *local_buf = rank == 0
            ? static_cast<char *>(lm_head_recv[0]) + size_t(p) * 4 * lm_argmax_stride
            : static_cast<char *>(lm_head_recv[rank]) + size_t(p) * lm_argmax_stride;
        tp_argmax_pack(vals + first, ids + first, local_buf, count, compute[rank]);
        lm_src_ptr[rank] = local_buf;
        lm_dst_ptr[rank] = out_ids + first;
        lm_xfer_bytes[rank] = bytes;
        if (rank != 0)
            sync_record(lm_ready[rank][p], lm_ready_rec[rank][p], rank);
        all_barrier->arrive_and_wait();
        if (rank == 0) {
            char *base_recv0 = static_cast<char *>(lm_head_recv[0]) + size_t(p) * 4 * lm_argmax_stride;
            for (int src = 1; src < ranks; ++src) {
                void *dst_r = base_recv0 + size_t(src) * lm_argmax_stride;
                auto mode = select_reduce_transport(push, peer[src][0], peer[0][src]);
                if (mode == ReduceTransport::push) {
                    check(hipSetDevice(physical[src]));
                    check(hipStreamWaitEvent(compute[src], lm_ready[src][p], 0));
                    peer_copy(dst_r, lm_src_ptr[src], bytes, compute[src]);
                    sync_record(lm_done[src][p], lm_done_rec[src][p], src);
                    check(hipSetDevice(physical[0]));
                    check(hipStreamWaitEvent(compute[0], lm_done[src][p], 0));
                } else if (mode == ReduceTransport::peer) {
                    check(hipSetDevice(physical[0]));
                    check(hipStreamWaitEvent(compute[0], lm_ready[src][p], 0));
                    peer_copy(dst_r, lm_src_ptr[src], bytes, compute[0]);
                } else {
                    check(hipSetDevice(physical[src]));
                    check(hipStreamWaitEvent(compute[src], lm_ready[src][p], 0));
                    check(hipMemcpyAsync(lm_staging[src], lm_src_ptr[src], bytes, hipMemcpyDeviceToHost, compute[src]));
                    sync_record(lm_done[src][p], lm_done_rec[src][p], src);
                    check(hipEventSynchronize(lm_done[src][p]));
                    check(hipSetDevice(physical[0]));
                    check(hipMemcpyAsync(dst_r, lm_staging[src], bytes, hipMemcpyHostToDevice, compute[0]));
                }
            }
            check(hipSetDevice(physical[0]));
            tp_argmax_reduce(base_recv0, lm_argmax_max_rows, ranks, count, static_cast<int *>(lm_dst_ptr[0]),
                             compute[0]);
            broadcast_lm_ids(id_bytes, p);
        }
        all_barrier->arrive_and_wait();
        check(hipSetDevice(physical[rank]));
    }
}
void Residency::tp_gather_logits(const float *local_logits, float *out_logits, int rank, int rows, int local_vocab,
                                 int full_vocab, GraphCapture *capture) {
    if (!lm_head_tp || tp_size <= 1 || rows <= 0)
        return;
    if (capture) {
        if (rank == 0)
            lm_dst_ptr[0] = out_logits;
        all_barrier->arrive_and_wait();
        capture->step(2);
        tp_scatter_logits(local_logits, static_cast<float *>(lm_dst_ptr[0]), rows, local_vocab, full_vocab,
                          rank * local_vocab, compute[rank]);
        capture->step(2);
        all_barrier->arrive_and_wait();
        return;
    }
    check(hipSetDevice(physical[rank]));
    if (rank == 0)
        tp_scatter_logits(local_logits, out_logits, rows, local_vocab, full_vocab, 0, compute[0]);
    lm_src_ptr[rank] = local_logits;
    sync_record(lm_ready[rank][0], lm_ready_rec[rank][0], rank);
    all_barrier->arrive_and_wait();
    if (rank == 0) {
        const int chunk_rows = std::max(1, int(lm_logits_chunk_bytes / (size_t(local_vocab) * sizeof(float))));
        for (int src = 1; src < ranks; ++src) {
            auto mode = select_reduce_transport(push, peer[src][0], peer[0][src]);
            if (mode == ReduceTransport::push) {
                check(hipSetDevice(physical[src]));
                check(hipStreamWaitEvent(compute[src], lm_ready[src][0], 0));
            } else if (mode == ReduceTransport::peer) {
                check(hipSetDevice(physical[0]));
                check(hipStreamWaitEvent(compute[0], lm_ready[src][0], 0));
            } else {
                check(hipSetDevice(physical[src]));
                check(hipStreamWaitEvent(compute[src], lm_ready[src][0], 0));
            }
            for (int first = 0; first < rows; first += chunk_rows) {
                const int count = std::min(chunk_rows, rows - first);
                const size_t chunk_bytes = size_t(count) * size_t(local_vocab) * sizeof(float);
                const int p = lm_parity;
                const float *src_r = static_cast<const float *>(lm_src_ptr[src]) + size_t(first) * local_vocab;
                float *recv_r = reinterpret_cast<float *>(
                    static_cast<char *>(lm_logits_recv[0]) + size_t(p) * lm_logits_chunk_bytes);
                if (mode == ReduceTransport::push) {
                    check(hipSetDevice(physical[src]));
                    if (lm_consumed_rec[0][p])
                        check(hipStreamWaitEvent(compute[src], lm_consumed[0][p], 0));
                    peer_copy(recv_r, src_r, chunk_bytes, compute[src]);
                    sync_record(lm_done[src][p], lm_done_rec[src][p], src);
                    check(hipSetDevice(physical[0]));
                    check(hipStreamWaitEvent(compute[0], lm_done[src][p], 0));
                } else if (mode == ReduceTransport::peer) {
                    check(hipSetDevice(physical[0]));
                    peer_copy(recv_r, src_r, chunk_bytes, compute[0]);
                } else {
                    check(hipSetDevice(physical[src]));
                    check(hipMemcpyAsync(lm_staging[src], src_r, chunk_bytes, hipMemcpyDeviceToHost, compute[src]));
                    sync_record(lm_done[src][p], lm_done_rec[src][p], src);
                    check(hipEventSynchronize(lm_done[src][p]));
                    check(hipSetDevice(physical[0]));
                    check(hipMemcpyAsync(recv_r, lm_staging[src], chunk_bytes, hipMemcpyHostToDevice, compute[0]));
                    check(hipStreamSynchronize(compute[0]));
                }
                check(hipSetDevice(physical[0]));
                tp_scatter_logits(recv_r, out_logits + size_t(first) * full_vocab, count, local_vocab, full_vocab,
                                  src * local_vocab, compute[0]);
                sync_record(lm_consumed[0][p], lm_consumed_rec[0][p], 0);
                lm_parity ^= 1;
            }
        }
        check(hipSetDevice(physical[0]));
        sync_record(lm_done[0][0], lm_done_rec[0][0], 0);
    }
    all_barrier->arrive_and_wait();
    check(hipSetDevice(physical[rank]));
    if (rank > 0)
        check(hipStreamWaitEvent(compute[rank], lm_done[0][0], 0));
}
void Residency::broadcast_lm_ids(size_t bytes, int p) {
    check(hipSetDevice(physical[0]));
    bool host = false;
    for (int dst = 1; dst < ranks; ++dst) {
        auto mode = select_reduce_transport(push, peer[0][dst], peer[dst][0]);
        if (mode == ReduceTransport::push) {
            check(hipStreamWaitEvent(compute[0], lm_ready[dst][p], 0));
            peer_copy(lm_dst_ptr[dst], lm_dst_ptr[0], bytes, compute[0]);
        } else if (mode == ReduceTransport::host) {
            host = true;
        }
    }
    if (host)
        check(hipMemcpyAsync(lm_staging[0], lm_dst_ptr[0], bytes, hipMemcpyDeviceToHost, compute[0]));
    sync_record(lm_done[0][p], lm_done_rec[0][p], 0);
    if (host)
        check(hipEventSynchronize(lm_done[0][p]));
    for (int dst = 1; dst < ranks; ++dst) {
        auto mode = select_reduce_transport(push, peer[0][dst], peer[dst][0]);
        check(hipSetDevice(physical[dst]));
        check(hipStreamWaitEvent(compute[dst], lm_done[0][p], 0));
        if (mode == ReduceTransport::peer)
            peer_copy(lm_dst_ptr[dst], lm_dst_ptr[0], bytes, compute[dst]);
        else if (mode == ReduceTransport::host) {
            check(hipMemcpyAsync(lm_dst_ptr[dst], lm_staging[0], bytes, hipMemcpyHostToDevice, compute[dst]));
            check(hipStreamSynchronize(compute[dst]));
        }
        sync_record(lm_arrived[dst][p], lm_arrived_rec[dst][p], dst);
        if (mode == ReduceTransport::peer) {
            check(hipSetDevice(physical[0]));
            check(hipStreamWaitEvent(compute[0], lm_arrived[dst][p], 0));
        }
    }
    check(hipSetDevice(physical[0]));
    sync_record(lm_arrived[0][p], lm_arrived_rec[0][p], 0);
    lm_parity ^= 1;
}
void Residency::tp_broadcast_ids(int *ids, int rank, int rows, GraphCapture *capture) {
    if (!lm_head_tp || tp_size <= 1 || rows <= 0)
        return;
    if (capture) {
        lm_dst_ptr[rank] = ids;
        all_barrier->arrive_and_wait();
        capture->step(2);
        if (rank == 0)
            for (int dst = 1; dst < ranks; ++dst)
                peer_copy(lm_dst_ptr[dst], lm_dst_ptr[0], size_t(rows) * sizeof(int), compute[0]);
        capture->step(2);
        all_barrier->arrive_and_wait();
        return;
    }
    const int p = lm_parity;
    check(hipSetDevice(physical[rank]));
    if (lm_arrived_rec[rank][p])
        check(hipEventSynchronize(lm_arrived[rank][p]));
    lm_dst_ptr[rank] = ids;
    if (rank != 0)
        sync_record(lm_ready[rank][p], lm_ready_rec[rank][p], rank);
    all_barrier->arrive_and_wait();
    if (rank == 0)
        broadcast_lm_ids(size_t(rows) * sizeof(int), p);
    all_barrier->arrive_and_wait();
    check(hipSetDevice(physical[rank]));
}
void Residency::clear_graphs(std::string &errors) {
    for (auto &plan : target_graphs)
        if (plan.tail || !plan.head_steps.empty() || !plan.tp_steps.empty() || plan.sync_host)
            plan.release(*this, errors);
    for (auto &plan : draft_graphs)
        if (plan.tail || !plan.head_steps.empty() || !plan.tp_steps.empty() || plan.sync_host)
            plan.release(*this, errors);
    target_capture_failed = draft_capture_failed = false;
    target_victim = draft_victim = 0;
}

void Residency::shutdown() {
    std::string errors;
    auto collect = [&](hipError_t e) {
        if (e != hipSuccess)
            errors += std::string(hipGetErrorString(e)) + "\n";
    };
    clear_graphs(errors);
    for (int r = 0; r < ranks; ++r) {
        if (local_expert[r]) {
            collect(hipSetDevice(physical[r]));
            collect(hipStreamSynchronize(local_expert[r]));
            collect(hipStreamDestroy(local_expert[r]));
            local_expert[r] = nullptr;
        }
        for (auto event : {&local_ready[r], &local_done[r]})
            if (*event) {
                collect(hipSetDevice(physical[r]));
                collect(hipEventDestroy(*event));
                *event = {};
            }
        if (compute[r]) {
            collect(hipSetDevice(physical[r]));
            collect(hipStreamSynchronize(compute[r]));
            collect(hipStreamDestroy(compute[r]));
            compute[r] = nullptr;
        }
    }
    wait_shared_engram();
    for (auto &buf : shared_engram)
        std::vector<uint8_t>().swap(buf);
    if (cpu_moe) {
        auto st = cpu_moe->shutdown();
        if (!st.ok())
            errors += st.message() + "\n";
        cpu_moe.reset();
    }
    for (auto &layer : host_expert_layers) {
        if (layer.host) {
            if (layer.registered)
                collect(hipHostUnregister(layer.host));
            if (munmap(layer.host, layer.bytes) != 0)
                errors += "munmap failed\n";
            layer = {};
        }
    }
    host_expert_layers.clear();
    for (auto it = arenas.rbegin(); it != arenas.rend(); ++it) {
        auto status = it->shutdown();
        if (!status.ok())
            errors += status.message() + "\n";
    }
    arenas.clear();
    kv_free_pages.clear();
    kv_page_refs.clear();
    slot_page_tables.clear();
    kv_pages_total = 0;
    kv_page_stride = 0;
    page_table.fill(nullptr);
    index_pending = {};
    cache = {};
    index_keys = {};
    for (int r = 0; r < ranks; ++r) {
        collect(hipSetDevice(physical[r]));
        for (auto events : {&tp_ready, &tp_done, &tp_arrived, &tp_consumed, &tp_ag_done,
                            &ep_ready, &ep_done, &ep_arrived, &ep_consumed,
                            &lm_ready, &lm_done, &lm_arrived, &lm_consumed})
            for (auto &event : (*events)[r])
                if (event) {
                    collect(hipEventDestroy(event));
                    event = {};
                }
        for (auto &event : bcast_ready[r])
            if (event) {
                collect(hipEventDestroy(event));
                event = {};
            }
        if (reduce_staging[r]) {
            collect(hipHostFree(reduce_staging[r]));
            reduce_staging[r] = nullptr;
        }
        if (lm_staging[r]) {
            collect(hipHostFree(lm_staging[r]));
            lm_staging[r] = nullptr;
        }
        if (eager_epoch_dev[r]) {
            collect(hipFree(eager_epoch_dev[r]));
            eager_epoch_dev[r] = nullptr;
        }
        eager_sync_dev[r] = nullptr;
    }
    if (eager_sync_host) {
        collect(hipHostFree(eager_sync_host));
        eager_sync_host = nullptr;
    }
    eager_tp_cursor = {};
    eager_ep_cursor = {};
    tp_pair_parity = {};
    ep_pair_parity = {};
    tp_last_two_shot = {};
    tp_eager_gpu_barrier = false;
    lm_hidden_buf.fill(nullptr);
    lm_head_recv.fill(nullptr);
    lm_logits_recv.fill(nullptr);
    lm_src_ptr.fill(nullptr);
    lm_dst_ptr.fill(nullptr);
    lm_xfer_bytes.fill(0);
    lm_ready_rec = {};
    lm_done_rec = {};
    lm_arrived_rec = {};
    lm_consumed_rec = {};
    lm_parity = 0;
    lm_head_tp = false;
    lm_host_fallback = false;
    dfly_head_kmajor_trellis = nullptr;
    dfly_head_svh = nullptr;
    dfly_head_screen_codes_rank.fill(nullptr);
    dfly_head_screen_scales_rank.fill(nullptr);
    dfly_head_nmajor_trellis_rank.fill(nullptr);
    for (int r = 0; r < ranks; ++r)
        if (expert_begin[r] || expert_end[r]) {
            auto status = hipSetDevice(physical[r]);
            collect(status);
            if (status == hipSuccess) {
                if (expert_begin[r])
                    collect(hipEventDestroy(expert_begin[r]));
                if (expert_end[r])
                    collect(hipEventDestroy(expert_end[r]));
            }
            expert_begin[r] = expert_end[r] = nullptr;
        }
    for (int r = 0; r < ranks; ++r) {
        for (void *&buffer : small_staging[r])
            if (buffer) {
                collect(hipHostFree(buffer));
                buffer = nullptr;
            }
        for (auto &row : ready[r])
            for (auto &event : row)
                if (event) {
                    auto status = hipSetDevice(physical[r]);
                    collect(status);
                    if (status == hipSuccess)
                        collect(hipEventDestroy(event));
                    event = {};
                }
        for (auto &row : ack[r])
            for (auto &event : row)
                if (event) {
                    auto status = hipSetDevice(physical[r]);
                    collect(status);
                    if (status == hipSuccess)
                        collect(hipEventDestroy(event));
                    event = {};
                }
    }
    for (int dst = 0; dst < ranks; ++dst)
        for (int src = 0; src < ranks; ++src)
            if (owns_peer[dst][src]) {
                auto e = hipSetDevice(physical[dst]);
                collect(e);
                if (e == hipSuccess)
                    collect(hipDeviceDisablePeerAccess(physical[src]));
                owns_peer[dst][src] = false;
            }
    if (!errors.empty())
        throw std::runtime_error(errors);
}
const void *Residency::device(const Weight &w) const {
    if (w.rank < 0)
        throw std::runtime_error("ホスト常駐 tensor です");
    return weight_base.at(w.rank) + w.offset;
}
}
