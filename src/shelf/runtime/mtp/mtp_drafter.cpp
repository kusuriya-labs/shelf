#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/gpu_mcu/mcu_policy.h>
#include <shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/runtime/ja_langmix_guard.h>
#include <shelf/runtime/ple_prefetch_worker.h>

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/runtime_tuning.h>
#include <shelf/kernels/fused/mtp_batch_ops.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/runtime/gdn_state_layout.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/runtime/spec_decode.h>
#include <shelf/runtime/spec_verify_options.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/runtime/kv_pages.h>
#include <shelf/runtime/logit_bias.h>
#include <shelf/runtime/spec_sampling_coupling.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace shelf::runtime::mtp {

struct MtpRankWorkerPool {
    std::vector<int> peer_devices;
    std::vector<std::thread> threads;
    std::vector<Status> statuses;
    Status (*task_fn)(void*, uint32_t, hipError_t) = nullptr;
    void* task_ctx = nullptr;
    std::atomic<uint64_t> generation{0u};
    std::atomic<uint32_t> completed{0u};
    std::atomic<uint32_t> sleeping{0u};
    std::atomic<bool> stop{false};
    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable done_cv;

    static void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }

    explicit MtpRankWorkerPool(std::vector<int> peers)
        : peer_devices(std::move(peers)), statuses(peer_devices.size() + 1u, Status::make_ok()) {
        const uint32_t num_peers = static_cast<uint32_t>(peer_devices.size());
        threads.reserve(num_peers);
    }

    Status start() try {
        const uint32_t num_peers = static_cast<uint32_t>(peer_devices.size());
        for (uint32_t w = 0u; w < num_peers; ++w) {
            threads.emplace_back([this, w, num_peers]() {
                const uint32_t rank = w + 1u;
                const auto device_error = hipSetDevice(peer_devices[w]);
                uint64_t seen = 0u;
                for (;;) {
                    uint64_t cur = generation.load(std::memory_order_acquire);
                    if (cur == seen) {
                        for (int spin = 0; spin < 1024; ++spin) {
                            cur = generation.load(std::memory_order_acquire);
                            if (cur != seen || stop.load(std::memory_order_acquire)) break;
                            cpu_relax();
                        }
                        if (cur == seen && !stop.load(std::memory_order_acquire)) {
                            std::unique_lock<std::mutex> lk(mutex);
                            sleeping.fetch_add(1u, std::memory_order_seq_cst);
                            cv.wait(lk, [&]() {
                                return generation.load(std::memory_order_seq_cst) != seen ||
                                       stop.load(std::memory_order_acquire);
                            });
                            sleeping.fetch_sub(1u, std::memory_order_seq_cst);
                            cur = generation.load(std::memory_order_acquire);
                        }
                    }
                    if (stop.load(std::memory_order_acquire) && cur == seen) break;
                    seen = cur;
                    statuses[rank] = task_fn(task_ctx, rank, device_error);
                    if (completed.fetch_add(1u, std::memory_order_acq_rel) + 1u == num_peers) {
                        std::lock_guard<std::mutex> lk(mutex);
                        done_cv.notify_one();
                    }
                }
            });
        }
        return Status::make_ok();
    } catch (const std::exception& e) {
        return Status::invalid_state(e.what(), __FILE__, __LINE__);
    }

    ~MtpRankWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mutex);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_all();
        for (std::thread& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    template <typename Fn, typename Abort>
    Status run(Fn&& fn, Abort&& abort) {
        const uint32_t num_peers = static_cast<uint32_t>(peer_devices.size());
        auto invoke = [&](uint32_t rank, hipError_t device_error) -> Status {
            Status result = Status::make_ok();
            try {
                result = device_error == hipSuccess ? fn(rank) :
                    Status::hip_error("hipSetDevice", hipGetErrorString(device_error), __FILE__, __LINE__);
            } catch (const std::exception& e) {
                result = Status::invalid_state(e.what(), __FILE__, __LINE__);
            } catch (...) {
                result = Status::invalid_state("mtp rank worker failed", __FILE__, __LINE__);
            }
            if (!result.ok()) abort(result);
            return result;
        };
        task_fn = [](void* raw, uint32_t rank, hipError_t error) -> Status {
            return (*static_cast<decltype(invoke)*>(raw))(rank, error);
        };
        task_ctx = &invoke;
        for (auto& st : statuses) st = Status::make_ok();
        completed.store(0u, std::memory_order_release);
        if (num_peers != 0u) {
            generation.fetch_add(1u, std::memory_order_seq_cst);
            if (sleeping.load(std::memory_order_seq_cst) != 0u) {
                std::lock_guard<std::mutex> lk(mutex);
                cv.notify_all();
            }
        }
        statuses[0] = invoke(0u, hipSuccess);
        if (num_peers != 0u) {
            for (int spin = 0; spin < 4096; ++spin) {
                if (completed.load(std::memory_order_acquire) >= num_peers) break;
                cpu_relax();
            }
            if (completed.load(std::memory_order_acquire) < num_peers) {
                std::unique_lock<std::mutex> lk(mutex);
                done_cv.wait(lk, [&]() {
                    return completed.load(std::memory_order_acquire) >= num_peers;
                });
            }
        }
        for (const Status& st : statuses) {
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }
};

void MtpRankWorkerPoolDeleter::operator()(MtpRankWorkerPool* pool) const noexcept {
    delete pool;
}

bool mtp_coarse_head_enabled() noexcept {
    if (::shelf::kernel::default_head_screen_mode() == ::shelf::kernel::HeadScreenMode::Off) {
        return false;
    }
    return true;
}

uint32_t mtp_sharded_head_screen_hot(
    uint32_t global_hot,
    uint32_t local_vocab,
    uint32_t shard_count) noexcept {
    if (global_hot == 0u || local_vocab < 128u || shard_count == 0u) return 0u;
    const uint32_t per_rank =
        std::max<uint32_t>(1u, (global_hot + shard_count - 1u) / shard_count);
    return std::min(per_rank, local_vocab / 128u);
}

bool mtp_sharded_head_screen_eligible(
    uint32_t local_vocab,
    uint32_t global_vocab,
    uint32_t hidden_size,
    uint32_t exl3_ka,
    bool half_rate,
    bool has_rate_blocks) noexcept {
    if (local_vocab == 0u || global_vocab <= local_vocab || hidden_size == 0u) return false;
    if ((local_vocab % 128u) != 0u || (hidden_size % 128u) != 0u) return false;
    if ((local_vocab / 128u) > ::shelf::kernel::kHeadScreenMaxBlocks) return false;
    if (exl3_ka != 6u || half_rate || has_rate_blocks) return false;
    return ::shelf::kernel::head_screen_table_bytes(
               local_vocab, hidden_size, ::shelf::kernel::HeadScreenMode::Bit3) != 0u;
}

kernel::KVCacheDType mtp_drafter_kv_dtype(
    kernel::KVCacheDType target_kv_dtype) noexcept {
    if (target_kv_dtype == kernel::KVCacheDType::ROTG4) {
        return kernel::KVCacheDType::FP8_E4M3;
    }
    return target_kv_dtype;
}

int mtp_fused_verify_setting() noexcept {
    return -1;
}

bool mtp_fused_verify_enabled_for_target(bool has_host_experts) noexcept {
    if (has_host_experts) return false;
    return mtp_fused_verify_setting() != 0;
}

namespace {

constexpr uint32_t kMtpKvLayers = 1u;


constexpr bool mtp_wavefront_enabled() { return false; }

uint32_t mtp_head_screen_hot() noexcept { return ::shelf::kernel::default_head_screen_hot(); }

constexpr bool mtp_draft0_graph_enabled() noexcept { return true; }

constexpr bool mtp_multi_rank_async_enabled() noexcept { return true; }

hipError_t alloc_mapped_pinned_int32(std::size_t elems, int32_t*& host_out, int32_t*& dev_out) {
    host_out = nullptr;
    dev_out = nullptr;
    const std::size_t bytes = elems * sizeof(int32_t);
    hipError_t err = hipHostMalloc(
        reinterpret_cast<void**>(&host_out), bytes,
        hipHostMallocMapped | hipHostMallocCoherent);
    if (err != hipSuccess) {
        err = hipHostMalloc(
            reinterpret_cast<void**>(&host_out), bytes, hipHostMallocMapped);
    }
    if (err == hipSuccess) {
        void* dev_ptr = nullptr;
        if (hipHostGetDevicePointer(&dev_ptr, host_out, 0u) == hipSuccess && dev_ptr != nullptr) {
            dev_out = static_cast<int32_t*>(dev_ptr);
        }
        return hipSuccess;
    }
    return hipHostMalloc(reinterpret_cast<void**>(&host_out), bytes, hipHostMallocDefault);
}

struct DraftPipelineGuard {
    Executor& executor;
    hipStream_t stream;
    bool completed = false;

    ~DraftPipelineGuard() {
        if (!completed) {
            (void)hipStreamSynchronize(stream);
            executor.active_submission_id = 0u;
        }
    }
};

void free_sharded_argmax_sync(MtpShardedArgmaxSync& sync) noexcept {
    if (sync.host_buffer != nullptr) {
        (void)hipHostFree(sync.host_buffer);
        sync.host_buffer = nullptr;
    }
    sync.device_buffers.fill(nullptr);
    sync.num_ranks = 0u;
    sync.next_slot = 0u;
}

Status init_sharded_argmax_sync(MtpShardedArgmaxSync& sync, const std::vector<int>& devices) {
    free_sharded_argmax_sync(sync);
    if (devices.empty() || devices.size() > ::shelf::kernel::kMtpMaxShardedRanks) {
        return Status::out_of_range("mtp sharded argmax rank count out of range",
                                    __FILE__, __LINE__);
    }
    const std::size_t bytes = ::shelf::kernel::mtp_sharded_argmax_buffer_bytes();
    hipError_t err = hipHostMalloc(
        &sync.host_buffer, bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
    if (err != hipSuccess || sync.host_buffer == nullptr) {
        sync.host_buffer = nullptr;
        return Status::hip_error("hipHostMalloc mtp sharded argmax sync",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    std::memset(sync.host_buffer, 0, bytes);
    for (std::size_t r = 0u; r < devices.size(); ++r) {
        auto scope = gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) {
            free_sharded_argmax_sync(sync);
            return scope.status();
        }
        void* dev_ptr = nullptr;
        err = hipHostGetDevicePointer(&dev_ptr, sync.host_buffer, 0u);
        if (err != hipSuccess || dev_ptr == nullptr) {
            free_sharded_argmax_sync(sync);
            return Status::hip_error("hipHostGetDevicePointer mtp sharded argmax sync",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        sync.device_buffers[r] = dev_ptr;
    }
    sync.num_ranks = static_cast<uint32_t>(devices.size());
    sync.next_slot = 0u;
    return Status::make_ok();
}

void sharded_argmax_set_aborted(MtpShardedArgmaxSync& sync, uint32_t flag) noexcept {
    if (sync.host_buffer == nullptr) return;
    auto* ptr = reinterpret_cast<uint32_t*>(
        static_cast<uint8_t*>(sync.host_buffer) +
        ::shelf::kernel::mtp_sharded_argmax_aborted_offset());
    __atomic_store_n(ptr, flag, __ATOMIC_RELEASE);
}

struct MultiRankDraftGuard {
    std::array<Executor*, ::shelf::kernel::kMtpMaxShardedRanks> executors{};
    std::array<hipStream_t, ::shelf::kernel::kMtpMaxShardedRanks> streams{};
    std::array<int, ::shelf::kernel::kMtpMaxShardedRanks> devices{};
    uint32_t num_ranks = 0u;
    MtpShardedArgmaxSync* sync = nullptr;
    bool completed = false;

    void abort(const Status& reason) const {
        if (sync != nullptr) sharded_argmax_set_aborted(*sync, 1u);
        for (uint32_t r = 0u; r < num_ranks; ++r) {
            if (executors[r] == nullptr) continue;
            if (executors[r]->tp_barrier != nullptr) {
                executors[r]->tp_barrier->abort(reason);
            }
        }
    }

    ~MultiRankDraftGuard() {
        if (completed) return;
        abort(Status::invalid_state("mtp multi-rank async draft aborted", __FILE__, __LINE__));
        bool drained = true;
        for (uint32_t r = 0u; r < num_ranks; ++r) {
            if (executors[r] == nullptr) continue;
            auto scope = gpu::ScopedDevice::create(devices[r]);
            if (!scope.ok() || hipStreamSynchronize(streams[r]) != hipSuccess) drained = false;
            executors[r]->active_submission_id = 0u;
        }
        if (!drained && sync != nullptr) sync->num_ranks = 0u;
        if (drained && sync != nullptr && sync->host_buffer != nullptr) {
            std::memset(sync->host_buffer, 0, ::shelf::kernel::mtp_sharded_argmax_buffer_bytes());
            sync->next_slot = 0u;
        }
    }
};

Status reduce_sharded_sampled_tokens_host(
    const Executor* const* executors,
    const MtpShardedHeadInfo* const* infos,
    const int* devices,
    uint32_t num_ranks,
    uint32_t count,
    int32_t* rank0_sampled_dev,
    hipStream_t rank0_stream) {
    if (count == 0u || num_ranks == 0u) return Status::make_ok();
    std::vector<float> best_val(count, -INFINITY);
    std::vector<int32_t> best_id(count, 0);
    std::vector<int32_t> local_ids(count, 0);
    std::vector<float> row_val(1u, 0.0f);
    for (uint32_t r = 0u; r < num_ranks; ++r) {
        if (executors[r] == nullptr || infos[r] == nullptr || !infos[r]->enabled) {
            return Status::invalid_state("mtp sharded fallback reduce missing rank state",
                                         __FILE__, __LINE__);
        }
        auto scope = gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        const int32_t* sampled_ptr = executors[r]->sampled_tokens.data<int32_t>();
        const float* logits_ptr = executors[r]->logits.data<float>();
        if (sampled_ptr == nullptr || logits_ptr == nullptr) {
            return Status::invalid_state("mtp sharded fallback reduce missing tensors",
                                         __FILE__, __LINE__);
        }
        hipError_t err = hipMemcpy(
            local_ids.data(), sampled_ptr, count * sizeof(int32_t), hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("mtp sharded fallback sampled d2h",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        const std::size_t stride = executors[r]->logits.strides_data()[0];
        for (uint32_t b = 0u; b < count; ++b) {
            const int32_t lid = local_ids[b];
            const uint32_t uid =
                (lid >= 0 && static_cast<uint32_t>(lid) < infos[r]->local_vocab)
                    ? static_cast<uint32_t>(lid)
                    : 0u;
            err = hipMemcpy(
                row_val.data(), logits_ptr + static_cast<std::size_t>(b) * stride + uid,
                sizeof(float), hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("mtp sharded fallback logit d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            const float v = row_val[0];
            const int32_t gid = static_cast<int32_t>(infos[r]->local_offset + uid);
            if (r == 0u) {
                best_val[b] = v;
                best_id[b] = gid;
            } else {
                const bool best_nan = std::isnan(best_val[b]);
                const bool cur_nan = std::isnan(v);
                if ((best_nan && (!cur_nan || gid < best_id[b])) ||
                    (!cur_nan &&
                     (v > best_val[b] || (v == best_val[b] && gid < best_id[b])))) {
                    best_val[b] = v;
                    best_id[b] = gid;
                }
            }
        }
    }
    auto scope0 = gpu::ScopedDevice::create(devices[0]);
    if (!scope0.ok()) return scope0.status();
    hipError_t err = hipMemcpyAsync(
        rank0_sampled_dev, best_id.data(), count * sizeof(int32_t),
        hipMemcpyHostToDevice, rank0_stream);
    if (err == hipSuccess) err = hipStreamSynchronize(rank0_stream);
    if (err != hipSuccess) {
        return Status::hip_error("mtp sharded fallback sampled h2d",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ensure_pinned_mask_staging(uint8_t* (&slots)[2], std::size_t& capacity,
                                  std::size_t required) {
    if (required == 0u || capacity >= required) return Status::make_ok();
    const std::size_t alloc_bytes = ((required + 4095u) / 4096u) * 4096u;
    uint8_t* next[2] = {nullptr, nullptr};
    for (int s = 0; s < 2; ++s) {
        const hipError_t err = hipHostMalloc(
            reinterpret_cast<void**>(&next[s]), alloc_bytes, hipHostMallocDefault);
        if (err != hipSuccess) {
            for (int k = 0; k < s; ++k) (void)hipHostFree(next[k]);
            return Status::hip_error("hipHostMalloc mtp mask staging",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (slots[s] != nullptr) (void)hipHostFree(slots[s]);
        slots[s] = next[s];
    }
    capacity = alloc_bytes;
    return Status::make_ok();
}

void free_pinned_mask_staging(uint8_t* (&slots)[2], std::size_t& capacity) noexcept {
    for (int s = 0; s < 2; ++s) {
        if (slots[s] != nullptr) {
            (void)hipHostFree(slots[s]);
            slots[s] = nullptr;
        }
    }
    capacity = 0u;
}

Status ensure_pinned_ring_staging(uint8_t*& ptr, std::size_t& capacity, std::size_t bytes) {
    if (bytes == 0u) return Status::make_ok();
    if (ptr != nullptr && capacity >= bytes) return Status::make_ok();
    uint8_t* next = nullptr;
    hipError_t err = hipHostMalloc(reinterpret_cast<void**>(&next), bytes, hipHostMallocDefault);
    if (err != hipSuccess || next == nullptr) {
        return Status::hip_error("hipHostMalloc mtp ring staging",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (ptr != nullptr) (void)hipHostFree(ptr);
    ptr = next;
    capacity = bytes;
    return Status::make_ok();
}

void free_pinned_ring_staging(uint8_t*& ptr, std::size_t& capacity) noexcept {
    if (ptr != nullptr) {
        (void)hipHostFree(ptr);
        ptr = nullptr;
    }
    capacity = 0u;
}


state::GdnStatePoolLayout mtp_draft_gdn_layout(const MtpDraftGeometry& geometry) {
    const uint32_t kh = geometry.linear_num_key_heads != 0u
        ? geometry.linear_num_key_heads : 16u;
    const uint32_t vh = geometry.linear_num_value_heads != 0u
        ? geometry.linear_num_value_heads : 16u;
    const uint32_t khd = geometry.linear_key_head_dim != 0u
        ? geometry.linear_key_head_dim : 128u;
    const uint32_t vhd = geometry.linear_value_head_dim != 0u
        ? geometry.linear_value_head_dim : 128u;
    uint32_t kern = geometry.linear_conv_kernel_dim != 0u
        ? geometry.linear_conv_kernel_dim : 4u;
    if (kern == 0u) kern = 4u;
    return state::GdnStatePoolLayout::make(
        1u, 2u * kh * khd + vh * vhd, kern - 1u, vh, khd, vhd);
}

runtime::ModelGeometry mtp_executor_geometry(const MtpDraftGeometry& geometry) {
    runtime::ModelGeometry out;
    out.hidden_size = geometry.hidden_size;
    out.vocab_size = geometry.vocab_size;
    out.num_layers = geometry.num_hidden_layers;
    return out;
}

Executor& draft_executor(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? drafter.shared_draft->executor
                                           : drafter.executor;
}

const Executor& draft_executor(const MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? drafter.shared_draft->executor
                                           : drafter.executor;
}

state::SequenceSlotPool& draft_slot_pool(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->slot_pool
                                           : *drafter.slot_pool;
}

state::GdnStatePool& draft_gdn_pool(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->gdn_pool
                                           : *drafter.gdn_pool;
}

state::PagedKVPool& draft_kv_pool(MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->kv_pool
                                           : *drafter.kv_pool;
}

const state::PagedKVPool& draft_kv_pool(const MtpDrafter& drafter) {
    return drafter.shared_draft != nullptr ? *drafter.shared_draft->kv_pool
                                           : *drafter.kv_pool;
}

const gpu::Tensor& drafter_hidden_output(const MtpDrafter& drafter) {
    const Executor& executor = draft_executor(drafter);
    return drafter.wide_hidden ? executor.normed_token_hidden : executor.token_hidden;
}


constexpr bool mtp_top2_enabled() { return false; }

void log_top2(const gpu::Tensor& logits, uint32_t row, const char* tag,
              uint32_t position, uint32_t slot) {
    if (!mtp_top2_enabled() || logits.ndim() < 2 || row >= logits.dim(0)) return;
    const std::size_t vocab = logits.dim(1);
    std::vector<float> values(vocab);
    const float* src = logits.data<float>() + static_cast<std::size_t>(row) *
                                                   logits.strides_data()[0];
    if (hipMemcpy(values.data(), src, vocab * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return;
    int32_t first = -1;
    int32_t second = -1;
    float top1 = -INFINITY;
    float top2 = -INFINITY;
    for (std::size_t i = 0; i < vocab; ++i) {
        const float v = values[i];
        if (v > top1) {
            top2 = top1;
            second = first;
            top1 = v;
            first = static_cast<int32_t>(i);
        } else if (v > top2) {
            top2 = v;
            second = static_cast<int32_t>(i);
        }
    }
    std::fprintf(stderr,
                 "MTP_TOP2 tag=%s slot=%u pos=%u top1=%d %.6f top2=%d %.6f "
                 "margin=%.6f\n",
                 tag, slot, position, first, top1, second, top2, top1 - top2);
}

Result<int32_t> copy_sampled_token(const gpu::Tensor& sampled, hipStream_t stream) {
    int32_t token = -1;
    const hipError_t err =
        hipMemcpyAsync(&token, sampled.data<int32_t>(), sizeof(int32_t),
                       hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("mtp sampled token copy", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("mtp sampled token sync", hipGetErrorString(hipGetLastError()),
                                 __FILE__, __LINE__);
    }
    return token;
}

Status copy_hidden_to_input(MtpDrafter& drafter, const gpu::Tensor& source,
                            uint32_t source_row_offset, uint32_t rows,
                            hipStream_t stream, uint32_t dst_row = 0u) {
    if (rows == 0u) return Status::make_ok();
    const std::size_t hidden = drafter.hidden_width;
    void* dst = draft_executor(drafter).input_hidden.data<void>();
    if (dst == nullptr) {
        return Status::invalid_state("mtp drafter has no hidden input buffer", __FILE__,
                                     __LINE__);
    }
    const std::size_t offset =
        static_cast<std::size_t>(source_row_offset) * hidden * sizeof(bf16_t);
    void* dst_ptr = static_cast<std::uint8_t*>(dst) +
                    static_cast<std::size_t>(dst_row) * hidden * sizeof(bf16_t);
    const hipError_t err = hipMemcpyAsync(
        dst_ptr, static_cast<const std::uint8_t*>(source.data<void>()) + offset,
        static_cast<std::size_t>(rows) * hidden * sizeof(bf16_t),
        hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("mtp hidden input copy", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status copy_hidden_to_peer_inputs(MtpDrafter& drafter, const gpu::Tensor& source,
                                  uint32_t source_row_offset, uint32_t rows,
                                  hipStream_t stream, uint32_t dst_row) {
    if (rows == 0u || drafter.peers.empty()) return Status::make_ok();
    if (source.ndim() == 0) {
        return Status::invalid_state("mtp peer hidden source is empty", __FILE__, __LINE__);
    }
    const std::size_t hidden = drafter.hidden_width;
    const std::size_t offset =
        static_cast<std::size_t>(source_row_offset) * hidden * sizeof(bf16_t);
    const std::size_t bytes = static_cast<std::size_t>(rows) * hidden * sizeof(bf16_t);
    std::vector<bf16_t> host(bytes / sizeof(bf16_t));
    auto source_scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
    if (!source_scope.ok()) return source_scope.status();
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("mtp peer hidden sync", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    const hipError_t read_err = hipMemcpy(
        host.data(), static_cast<const std::uint8_t*>(source.data<void>()) + offset,
        bytes, hipMemcpyDeviceToHost);
    if (read_err != hipSuccess) {
        return Status::hip_error("mtp peer hidden read", hipGetErrorString(read_err),
                                 __FILE__, __LINE__);
    }
    for (const MtpDraftPeer& peer : drafter.peers) {
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        void* dst = peer.executor->input_hidden.data<void>();
        if (dst == nullptr) {
            return Status::invalid_state("mtp peer has no hidden input buffer", __FILE__,
                                         __LINE__);
        }
        void* dst_ptr = static_cast<std::uint8_t*>(dst) +
                        static_cast<std::size_t>(dst_row) * hidden * sizeof(bf16_t);
        const hipError_t err =
            hipMemcpy(dst_ptr, host.data(), bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            return Status::hip_error("mtp peer hidden input copy", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    (void)stream;
    return Status::make_ok();
}

Status copy_hidden_to_all(MtpDrafter& drafter, const gpu::Tensor& source,
                          uint32_t source_row_offset, uint32_t rows,
                          hipStream_t stream, uint32_t dst_row = 0u) {
    Status st = copy_hidden_to_input(drafter, source, source_row_offset, rows, stream,
                                     dst_row);
    if (!st.ok()) return st;
    if (rows == 0u || drafter.peers.empty()) return Status::make_ok();
    const void* src_ptr = source.data<void>();
    const bool from_cache =
        drafter.hidden_cache.ndim() != 0u && src_ptr == drafter.hidden_cache.data<void>();
    const bool from_target =
        drafter.target_executor != nullptr &&
        drafter.target_executor->normed_token_hidden.data<void>() != nullptr &&
        src_ptr == drafter.target_executor->normed_token_hidden.data<void>();
    const bool from_draft_norm =
        draft_executor(drafter).normed_token_hidden.data<void>() != nullptr &&
        src_ptr == draft_executor(drafter).normed_token_hidden.data<void>();
    const bool from_draft_input =
        draft_executor(drafter).input_hidden.data<void>() != nullptr &&
        src_ptr == draft_executor(drafter).input_hidden.data<void>();
    if (from_cache || from_target || from_draft_norm || from_draft_input) {
        bool all_local = true;
        for (const MtpDraftPeer& peer : drafter.peers) {
            if (peer.executor == nullptr || peer.executor->input_hidden.data<void>() == nullptr) {
                all_local = false;
                break;
            }
            if (from_cache &&
                (peer.owner == nullptr || peer.owner->hidden_cache.ndim() == 0u ||
                 peer.owner->hidden_cache.data<void>() == nullptr ||
                 rows > peer.owner->hidden_cache.dim(0) ||
                 source_row_offset > peer.owner->hidden_cache.dim(0) - rows)) {
                all_local = false;
                break;
            }
            if (from_target &&
                (peer.owner == nullptr || peer.owner->target_executor == nullptr ||
                 peer.owner->target_executor->normed_token_hidden.data<void>() == nullptr)) {
                all_local = false;
                break;
            }
            if (from_draft_norm && peer.executor->normed_token_hidden.data<void>() == nullptr) {
                all_local = false;
                break;
            }
        }
        if (all_local) {
            const std::size_t row_bytes =
                static_cast<std::size_t>(drafter.hidden_width) * sizeof(bf16_t);
            const std::size_t src_off = static_cast<std::size_t>(source_row_offset) * row_bytes;
            const std::size_t dst_off = static_cast<std::size_t>(dst_row) * row_bytes;
            const std::size_t bytes = static_cast<std::size_t>(rows) * row_bytes;
            for (const MtpDraftPeer& peer : drafter.peers) {
                auto scope = shelf::gpu::ScopedDevice::create(peer.device);
                if (!scope.ok()) return scope.status();
                const void* peer_src = nullptr;
                if (from_cache) {
                    peer_src = peer.owner->hidden_cache.data<void>();
                } else if (from_target) {
                    peer_src = peer.owner->target_executor->normed_token_hidden.data<void>();
                } else if (from_draft_norm) {
                    peer_src = peer.executor->normed_token_hidden.data<void>();
                } else {
                    peer_src = peer.executor->input_hidden.data<void>();
                }
                void* peer_dst = peer.executor->input_hidden.data<void>();
                const hipError_t err = hipMemcpyAsync(
                    static_cast<std::uint8_t*>(peer_dst) + dst_off,
                    static_cast<const std::uint8_t*>(peer_src) + src_off,
                    bytes, hipMemcpyDeviceToDevice, peer.stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp peer local hidden input copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }
    }
    return copy_hidden_to_peer_inputs(drafter, source, source_row_offset, rows, stream,
                                      dst_row);
}

Status cache_target_hidden(MtpDrafter& drafter, const Executor& target,
                           uint32_t row_base, uint32_t rows, uint32_t dst_row,
                           hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (drafter.hidden_cache.ndim() == 0) {
        return Status::invalid_state("mtp drafter has no hidden cache", __FILE__,
                                     __LINE__);
    }
    if (rows > drafter.hidden_cache.dim(0) ||
        dst_row > drafter.hidden_cache.dim(0) - rows) {
        return Status::out_of_range("mtp hidden cache rows exceeded", __FILE__, __LINE__);
    }
    const std::size_t width = drafter.hidden_width;
    const std::size_t row_bytes = width * sizeof(bf16_t);
    {
        auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
        if (!scope.ok()) return scope.status();
        const hipError_t err = hipMemcpyAsync(
            static_cast<std::uint8_t*>(drafter.hidden_cache.data<void>()) +
                static_cast<std::size_t>(dst_row) * row_bytes,
            static_cast<const std::uint8_t*>(target.normed_token_hidden.data<void>()) +
                static_cast<std::size_t>(row_base) * row_bytes,
            static_cast<std::size_t>(rows) * row_bytes,
            hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("mtp hidden cache copy", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    for (const MtpDraftPeer& peer : drafter.peers) {
        if (peer.owner == nullptr || peer.owner->target_executor == nullptr ||
            peer.owner->target_executor->normed_token_hidden.data<void>() == nullptr ||
            peer.owner->hidden_cache.ndim() == 0u ||
            rows > peer.owner->hidden_cache.dim(0) ||
            dst_row > peer.owner->hidden_cache.dim(0) - rows) {
            continue;
        }
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        const hipError_t err = hipMemcpyAsync(
            static_cast<std::uint8_t*>(peer.owner->hidden_cache.data<void>()) +
                static_cast<std::size_t>(dst_row) * row_bytes,
            static_cast<const std::uint8_t*>(
                peer.owner->target_executor->normed_token_hidden.data<void>()) +
                static_cast<std::size_t>(row_base) * row_bytes,
            static_cast<std::size_t>(rows) * row_bytes,
            hipMemcpyDeviceToDevice, peer.stream);
        if (err != hipSuccess) {
            return Status::hip_error("mtp peer hidden cache copy", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status rewind_one_sequence(state::PagedSequenceState& sequence, uint32_t position,
                           uint32_t required_blocks, hipStream_t stream) {
    if (required_blocks < sequence.block_table.size()) {
        Status st = rollback_sequence_append(sequence, required_blocks, stream);
        if (!st.ok()) return st;
    }
    sequence.position = position;
    return Status::make_ok();
}

Status rewind_sequences(MtpDrafter& drafter, uint32_t position,
                        uint32_t required_blocks, hipStream_t stream) {
    Status st = rewind_one_sequence(*drafter.sequence, position, required_blocks, stream);
    if (!st.ok()) return st;
    for (const MtpDraftPeer& peer : drafter.peers) {
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = rewind_one_sequence(*peer.sequence, position, required_blocks, peer.stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}  // namespace

const MtpDraftSnapshot* MtpSnapshotCache::lookup(uint64_t key) {
    const auto found = by_key_.find(key);
    if (found == by_key_.end()) return nullptr;
    snapshots_.splice(snapshots_.begin(), snapshots_, found->second);
    return &snapshots_.front();
}

void MtpSnapshotCache::store(MtpDraftSnapshot snapshot, uint32_t capacity,
                             std::size_t byte_limit) {
    if (snapshot.key == 0u) return;
    const auto bytes = snapshot.payload_bytes();
    if (lookup(snapshot.key) != nullptr) {
        payload_bytes_ -= snapshots_.front().payload_bytes();
        by_key_.erase(snapshot.key);
        snapshots_.pop_front();
    }
    if (capacity > 0u && bytes <= byte_limit) {
        snapshots_.push_front(std::move(snapshot));
        by_key_.emplace(snapshots_.front().key, snapshots_.begin());
        payload_bytes_ += bytes;
    }
    while (snapshots_.size() > capacity || payload_bytes_ > byte_limit) {
        payload_bytes_ -= snapshots_.back().payload_bytes();
        by_key_.erase(snapshots_.back().key);
        snapshots_.pop_back();
    }
}

uint64_t mtp_prefix_key(const std::vector<uint32_t>& tokens, uint32_t position) {
    uint64_t hash = 1469598103934665603ull;
    const uint32_t count = std::min<uint32_t>(position,
                                              static_cast<uint32_t>(tokens.size()));
    for (uint32_t i = 0u; i < count; ++i) {
        hash ^= static_cast<uint64_t>(tokens[i]);
        hash *= 1099511628211ull;
    }
    hash ^= static_cast<uint64_t>(position);
    hash *= 1099511628211ull;
    return hash;
}

namespace {

constexpr kernel::RotG4KVCacheFormat kMtpDraftRotG4Format{};

struct MtpRingPageLayout {
    std::size_t k_bytes = 0u;
    std::size_t v_bytes = 0u;
    std::size_t scale_bytes = 0u;
    std::size_t scale_elems = 0u;
    std::size_t k_total = 0u;
    std::size_t v_total = 0u;
};

MtpRingPageLayout mtp_ring_page_layout(const state::PagedKVPool& pool) {
    MtpRingPageLayout layout{};
    const std::size_t elems =
        static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() * pool.head_dim();
    if (pool.dtype() == kernel::KVCacheDType::FP8_E4M3) {
        layout.k_bytes = elems * sizeof(kernel::fp8e4m3_storage_t);
        layout.v_bytes = elems * sizeof(kernel::fp8e4m3_storage_t);
        layout.scale_elems = static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads();
        layout.scale_bytes = layout.scale_elems * sizeof(float);
    } else if (pool.dtype() == kernel::KVCacheDType::ROTG4) {
        layout.k_bytes = static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() *
                         kernel::rotg4_k_slot_bytes(pool.rotg4_format());
        layout.v_bytes = static_cast<std::size_t>(pool.page_tokens()) * pool.kv_heads() *
                         kernel::rotg4_v_slot_bytes(pool.rotg4_format());
    } else {
        layout.k_bytes = elems * sizeof(bf16_t);
        layout.v_bytes = elems * sizeof(bf16_t);
    }
    layout.k_total = layout.k_bytes + layout.scale_bytes;
    layout.v_total = layout.v_bytes + layout.scale_bytes;
    return layout;
}

class WarmupStorage {
public:
    template<class T>
    void slot(T* base, std::size_t stride, uint32_t index) {
        if (base && stride) add(base + stride * index, stride * sizeof(T));
    }

    void tensor(const gpu::Tensor& t) {
        if (t.ndim()) add(t.data<void>(), t.dim(0) * t.strides_data()[0] * t.element_size());
    }

    void recurrent(const state::GdnStatePool& pool, uint32_t index) {
        const auto v = pool.device_view();
        slot(v.conv_base, v.conv_slot_stride, index);
        slot(v.recurrent_base, v.recurrent_slot_stride, index);
    }

    Status pages(const state::PagedKVPool& pool, std::span<const state::PageId> ring,
                 uint32_t tokens) {
        std::vector<state::PageId> ids;
        if (!ring.empty()) {
            const auto n = tokens / pool.page_tokens() + (tokens % pool.page_tokens() != 0u);
            const auto used = ring.first(std::min<std::size_t>(n, ring.size()));
            ids.assign(used.begin(), used.end());
        } else {
            auto available = pool;
            available.set_reclaimer({});
            available.set_page_migrator({});
            const uint32_t n = tokens / pool.page_tokens() + (tokens % pool.page_tokens() != 0u);
            for (uint32_t i = 0; i < n; ++i) {
                auto page = available.allocate();
                if (!page.ok()) return page.status();
                ids.push_back(page.value());
            }
        }
        std::sort(ids.begin(), ids.end());
        for (const auto* data : {&pool.k_pool(), &pool.v_pool(), &pool.k_scale_pool(),
                                 &pool.v_scale_pool()}) {
            if (!data->ndim()) continue;
            const std::size_t stride = data->dim(0) / pool.num_attention_layers() /
                                       pool.num_pages() * data->element_size();
            for (uint32_t layer = 0; layer < pool.num_attention_layers(); ++layer) {
                const auto layer_offset = static_cast<std::size_t>(layer) * pool.num_pages();
                for (std::size_t i = 0, end; i < ids.size(); i = end) {
                    end = i + 1;
                    while (end < ids.size() && ids[end] == ids[end - 1] + 1u) ++end;
                    add(data->data<std::byte>() + (layer_offset + ids[i]) * stride,
                        (end - i) * stride);
                }
            }
        }
        return Status::make_ok();
    }

    Status save(hipStream_t stream) {
        if (size_ > 256u * 1024u * 1024u)
            return Status::insufficient_memory("MTP warmup exceeds host staging budget", __FILE__, __LINE__);
        bytes_.reset(new (std::nothrow) std::byte[size_]);
        if (!bytes_) return Status::insufficient_memory("MTP warmup snapshot", __FILE__, __LINE__);
        const auto ready = hipStreamSynchronize(stream);
        if (ready != hipSuccess)
            return Status::hip_error("MTP warmup snapshot", hipGetErrorString(ready), __FILE__, __LINE__);
        return transfer(false);
    }

    Status restore() { return transfer(true); }

private:
    void add(void* ptr, std::size_t size) {
        ranges_.emplace_back(ptr, size);
        size_ += size;
    }
    Status transfer(bool restore) {
        std::size_t offset = 0;
        for (auto [device, size] : ranges_) {
            auto* host = bytes_.get() + offset;
            const auto err = restore ? hipMemcpy(device, host, size, hipMemcpyHostToDevice)
                                     : hipMemcpy(host, device, size, hipMemcpyDeviceToHost);
            if (err != hipSuccess)
                return Status::hip_error("MTP warmup snapshot", hipGetErrorString(err), __FILE__, __LINE__);
            offset += size;
        }
        return Status::make_ok();
    }

    std::vector<std::pair<void*, std::size_t>> ranges_;
    std::unique_ptr<std::byte[]> bytes_;
    std::size_t size_ = 0;
};

Status ring_copy_error(hipStream_t stream, const char* operation, hipError_t error) {
    const auto sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess)
        return Status::hip_error("mtp ring drain", hipGetErrorString(sync), __FILE__, __LINE__);
    return Status::hip_error(operation, hipGetErrorString(error), __FILE__, __LINE__);
}

Status save_mtp_ring(const MtpDrafter& drafter, std::vector<uint8_t>& k,
                     std::vector<uint8_t>& v, hipStream_t stream) {
    if (drafter.ring_pages == 0u || drafter.sequence == nullptr) {
        return Status::unsupported("mtp prefix snapshot needs a ring sequence",
                                   __FILE__, __LINE__);
    }
    const state::PagedKVPool& pool = draft_kv_pool(drafter);
    if (drafter.sequence->block_table.size() < drafter.ring_pages) {
        return Status::invalid_state("mtp ring block table is too short", __FILE__,
                                     __LINE__);
    }
    const MtpRingPageLayout layout = mtp_ring_page_layout(pool);
    const auto sink_bytes = pool.sink_plane_bytes();
    const std::size_t k_all = layout.k_total * drafter.ring_pages + sink_bytes;
    const std::size_t v_all = layout.v_total * drafter.ring_pages + sink_bytes;
    k.resize(k_all);
    v.resize(v_all);
    uint8_t*& staging_ptr = drafter.shared_draft != nullptr
        ? drafter.shared_draft->ring_staging_pinned
        : drafter.ring_staging_pinned;
    std::size_t& staging_cap = drafter.shared_draft != nullptr
        ? drafter.shared_draft->ring_staging_bytes
        : drafter.ring_staging_bytes;
    Status st_alloc = ensure_pinned_ring_staging(staging_ptr, staging_cap, k_all + v_all);
    const bool use_pinned = st_alloc.ok() && staging_ptr != nullptr;
    uint8_t* kbase = use_pinned ? staging_ptr : k.data();
    uint8_t* vbase = use_pinned ? (staging_ptr + k_all) : v.data();
    if (sink_bytes) {
        const auto st = pool.save_sink(
            std::span(drafter.sequence->block_table).first(drafter.ring_pages),
            {kbase + k_all - sink_bytes, sink_bytes}, {vbase + v_all - sink_bytes, sink_bytes}, stream);
        if (!st.ok()) return st;
    }
    for (uint32_t i = 0u; i < drafter.ring_pages; ++i) {
        const state::PageId page = drafter.sequence->block_table[i];
        const auto kv = pool.k_view(0u, page);
        const auto vv = pool.v_view(0u, page);
        uint8_t* kdst = kbase + static_cast<std::size_t>(i) * layout.k_total;
        uint8_t* vdst = vbase + static_cast<std::size_t>(i) * layout.v_total;
        const hipError_t kerr = hipMemcpyAsync(kdst, kv.data<void>(), layout.k_bytes,
                                               hipMemcpyDeviceToHost, stream);
        if (kerr != hipSuccess) {
            return ring_copy_error(stream, "mtp prefix ring K", kerr);
        }
        const hipError_t verr = hipMemcpyAsync(vdst, vv.data<void>(), layout.v_bytes,
                                               hipMemcpyDeviceToHost, stream);
        if (verr != hipSuccess) {
            return ring_copy_error(stream, "mtp prefix ring V", verr);
        }
        if (layout.scale_bytes != 0u) {
            const std::size_t scale_off = static_cast<std::size_t>(page) * layout.scale_elems;
            const hipError_t kserr = hipMemcpyAsync(
                kdst + layout.k_bytes, pool.k_scale_pool().data<float>() + scale_off,
                layout.scale_bytes, hipMemcpyDeviceToHost, stream);
            if (kserr != hipSuccess) {
                return ring_copy_error(stream, "mtp prefix ring K scale", kserr);
            }
            const hipError_t vserr = hipMemcpyAsync(
                vdst + layout.v_bytes, pool.v_scale_pool().data<float>() + scale_off,
                layout.scale_bytes, hipMemcpyDeviceToHost, stream);
            if (vserr != hipSuccess) {
                return ring_copy_error(stream, "mtp prefix ring V scale", vserr);
            }
        }
    }
    const hipError_t sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess) {
        return Status::hip_error("mtp prefix ring sync", hipGetErrorString(sync),
                                 __FILE__, __LINE__);
    }
    if (use_pinned) {
        std::memcpy(k.data(), kbase, k_all);
        std::memcpy(v.data(), vbase, v_all);
    }
    return Status::make_ok();
}

Status load_mtp_ring(const MtpDrafter& drafter, const std::vector<uint8_t>& k,
                     const std::vector<uint8_t>& v, hipStream_t stream) {
    if (drafter.ring_pages == 0u || drafter.sequence == nullptr) {
        return Status::unsupported("mtp prefix snapshot needs a ring sequence",
                                   __FILE__, __LINE__);
    }
    const state::PagedKVPool& pool = draft_kv_pool(drafter);
    if (drafter.sequence->block_table.size() < drafter.ring_pages)
        return Status::invalid_state("mtp ring block table is too short", __FILE__, __LINE__);
    const MtpRingPageLayout layout = mtp_ring_page_layout(pool);
    const auto sink_bytes = pool.sink_plane_bytes();
    const std::size_t k_all = layout.k_total * drafter.ring_pages + sink_bytes;
    const std::size_t v_all = layout.v_total * drafter.ring_pages + sink_bytes;
    if (k.size() != k_all || v.size() != v_all) {
        return Status::invalid_argument("mtp prefix ring size mismatch", __FILE__,
                                        __LINE__);
    }
    uint8_t*& staging_ptr = drafter.shared_draft != nullptr
        ? drafter.shared_draft->ring_staging_pinned
        : drafter.ring_staging_pinned;
    std::size_t& staging_cap = drafter.shared_draft != nullptr
        ? drafter.shared_draft->ring_staging_bytes
        : drafter.ring_staging_bytes;
    Status st_alloc = ensure_pinned_ring_staging(staging_ptr, staging_cap, k_all + v_all);
    const bool use_pinned = st_alloc.ok() && staging_ptr != nullptr;
    const uint8_t* kbase = k.data();
    const uint8_t* vbase = v.data();
    if (use_pinned) {
        std::memcpy(staging_ptr, k.data(), k_all);
        std::memcpy(staging_ptr + k_all, v.data(), v_all);
        kbase = staging_ptr;
        vbase = staging_ptr + k_all;
    }
    if (sink_bytes) {
        const auto st = pool.load_sink(
            std::span(drafter.sequence->block_table).first(drafter.ring_pages),
            {kbase + k_all - sink_bytes, sink_bytes}, {vbase + v_all - sink_bytes, sink_bytes}, stream);
        if (!st.ok()) return st;
    }
    for (uint32_t i = 0u; i < drafter.ring_pages; ++i) {
        const state::PageId page = drafter.sequence->block_table[i];
        const auto kv = pool.k_view(0u, page);
        const auto vv = pool.v_view(0u, page);
        const uint8_t* ksrc = kbase + static_cast<std::size_t>(i) * layout.k_total;
        const uint8_t* vsrc = vbase + static_cast<std::size_t>(i) * layout.v_total;
        const hipError_t kerr = hipMemcpyAsync(kv.data<void>(), ksrc, layout.k_bytes,
                                               hipMemcpyHostToDevice, stream);
        if (kerr != hipSuccess) {
            return ring_copy_error(stream, "mtp prefix restore K", kerr);
        }
        const hipError_t verr = hipMemcpyAsync(vv.data<void>(), vsrc, layout.v_bytes,
                                               hipMemcpyHostToDevice, stream);
        if (verr != hipSuccess) {
            return ring_copy_error(stream, "mtp prefix restore V", verr);
        }
        if (layout.scale_bytes != 0u) {
            const std::size_t scale_off = static_cast<std::size_t>(page) * layout.scale_elems;
            const hipError_t kserr = hipMemcpyAsync(
                pool.k_scale_pool().data<float>() + scale_off, ksrc + layout.k_bytes,
                layout.scale_bytes, hipMemcpyHostToDevice, stream);
            if (kserr != hipSuccess) {
                return ring_copy_error(stream, "mtp prefix restore K scale", kserr);
            }
            const hipError_t vserr = hipMemcpyAsync(
                pool.v_scale_pool().data<float>() + scale_off, vsrc + layout.v_bytes,
                layout.scale_bytes, hipMemcpyHostToDevice, stream);
            if (vserr != hipSuccess) {
                return ring_copy_error(stream, "mtp prefix restore V scale", vserr);
            }
        }
    }
    const hipError_t sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess)
        return Status::hip_error("mtp prefix restore sync", hipGetErrorString(sync), __FILE__, __LINE__);
    return Status::make_ok();
}

}  // namespace

Result<MtpDraftSnapshot> mtp_save_draft_snapshot(const MtpDrafter& drafter,
                                                 uint32_t prefix_position,
                                                 hipStream_t stream) {
    if (!drafter.initialized || drafter.sequence == nullptr) {
        return Status::invalid_state("mtp snapshot: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    MtpDraftSnapshot snapshot;
    snapshot.prefix_position = prefix_position;
    snapshot.mtp_position = drafter.sequence->position;
    snapshot.kv_valid_from = drafter.kv_valid_from;
    snapshot.sink_valid = drafter.sink_valid;
    snapshot.needs_block_align = drafter.needs_block_align;
    snapshot.last_position = drafter.last_position;
    snapshot.last_tokens = drafter.last_tokens;
    snapshot.sample_index = drafter.sample_index;
    if (drafter.hidden_cache.ndim() != 0u && !drafter.last_tokens.empty()) {
        if (drafter.last_tokens.size() > drafter.hidden_cache.dim(0))
            return Status::invalid_state("mtp snapshot hidden rows out of range", __FILE__, __LINE__);
        const std::size_t bytes =
            snapshot.last_tokens.size() * drafter.hidden_width * sizeof(bf16_t);
        snapshot.hidden.resize(bytes);
        auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
        if (!scope.ok()) return scope.status();
        hipError_t copy = hipMemcpyAsync(snapshot.hidden.data(),
                                          drafter.hidden_cache.data<void>(), bytes,
                                          hipMemcpyDeviceToHost, stream);
        if (copy == hipSuccess) copy = hipStreamSynchronize(stream);
        if (copy != hipSuccess) {
            return Status::hip_error("mtp snapshot hidden", hipGetErrorString(copy),
                                     __FILE__, __LINE__);
        }
    }
    snapshot.ring_k.resize(1u + drafter.peers.size());
    snapshot.ring_v.resize(1u + drafter.peers.size());
    {
        auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
        if (!scope.ok()) return scope.status();
        Status st = save_mtp_ring(drafter, snapshot.ring_k[0], snapshot.ring_v[0], stream);
        if (!st.ok()) return st;
    }
    for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
        const MtpDraftPeer& peer = drafter.peers[r];
        if (peer.owner == nullptr) {
            return Status::invalid_state("mtp snapshot peer is incomplete", __FILE__,
                                         __LINE__);
        }
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        Status st = save_mtp_ring(*peer.owner, snapshot.ring_k[r + 1u],
                                  snapshot.ring_v[r + 1u], peer.stream);
        if (!st.ok()) return st;
    }
    return snapshot;
}

Status mtp_restore_draft_snapshot(MtpDrafter& drafter,
                                  const MtpDraftSnapshot& snapshot,
                                  hipStream_t stream) {
    if (!drafter.initialized || drafter.sequence == nullptr) {
        return Status::invalid_state("mtp restore: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (snapshot.ring_k.size() != 1u + drafter.peers.size() ||
        snapshot.ring_v.size() != snapshot.ring_k.size()) {
        return Status::invalid_argument("mtp restore rank count mismatch", __FILE__,
                                        __LINE__);
    }
    if (!snapshot.hidden.empty()) {
        const std::size_t bytes =
            snapshot.last_tokens.size() * drafter.hidden_width * sizeof(bf16_t);
        if (snapshot.hidden.size() != bytes || drafter.hidden_cache.ndim() == 0u ||
            snapshot.last_tokens.size() > drafter.hidden_cache.dim(0)) {
            return Status::invalid_argument("mtp restore hidden size mismatch", __FILE__,
                                            __LINE__);
        }
        auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
        if (!scope.ok()) return scope.status();
        hipError_t copy = hipMemcpyAsync(drafter.hidden_cache.data<void>(),
                                          snapshot.hidden.data(), bytes,
                                          hipMemcpyHostToDevice, stream);
        if (copy == hipSuccess) copy = hipStreamSynchronize(stream);
        if (copy != hipSuccess) {
            return Status::hip_error("mtp restore hidden", hipGetErrorString(copy),
                                     __FILE__, __LINE__);
        }
        for (const MtpDraftPeer& peer : drafter.peers) {
            if (peer.owner == nullptr || peer.owner->hidden_cache.ndim() == 0u ||
                snapshot.last_tokens.size() > peer.owner->hidden_cache.dim(0)) {
                continue;
            }
            auto peer_scope = shelf::gpu::ScopedDevice::create(peer.device);
            if (!peer_scope.ok()) return peer_scope.status();
            hipError_t pcopy = hipMemcpyAsync(peer.owner->hidden_cache.data<void>(),
                                              snapshot.hidden.data(), bytes,
                                              hipMemcpyHostToDevice, peer.stream);
            if (pcopy == hipSuccess) pcopy = hipStreamSynchronize(peer.stream);
            if (pcopy != hipSuccess) {
                return Status::hip_error("mtp restore peer hidden", hipGetErrorString(pcopy),
                                         __FILE__, __LINE__);
            }
        }
    }
    Status st = load_mtp_ring(drafter, snapshot.ring_k[0], snapshot.ring_v[0], stream);
    if (!st.ok()) return st;
    for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
        const MtpDraftPeer& peer = drafter.peers[r];
        if (peer.owner == nullptr) {
            return Status::invalid_state("mtp restore peer is incomplete", __FILE__,
                                         __LINE__);
        }
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = load_mtp_ring(*peer.owner, snapshot.ring_k[r + 1u],
                           snapshot.ring_v[r + 1u], peer.stream);
        if (!st.ok()) return st;
    }
    auto restore_position = [&](MtpDrafter& rank) {
        rank.sequence->position = snapshot.mtp_position;
        rank.last_position = snapshot.last_position;
        rank.last_hidden_offset = 0u;
        rank.last_tokens = snapshot.last_tokens;
        rank.sample_index = snapshot.sample_index;
        rank.kv_valid_from = snapshot.kv_valid_from;
        rank.sink_valid = snapshot.sink_valid;
        rank.needs_block_align = snapshot.needs_block_align;
    };
    restore_position(drafter);
    for (const MtpDraftPeer& peer : drafter.peers) restore_position(*peer.owner);
    return Status::make_ok();
}

namespace {

constexpr uint32_t kDraftWindowBlockTokens = 4u;

constexpr bool draft_ring_enabled() noexcept { return true; }

uint64_t draft_sink_rows(uint32_t sink) noexcept {
    return (static_cast<uint64_t>(sink) + kDraftWindowBlockTokens - 1u) /
        kDraftWindowBlockTokens * kDraftWindowBlockTokens;
}

uint32_t draft_sink_pages(uint32_t sink, uint32_t page_tokens, uint32_t ring_pages,
                          kernel::KVCacheDType dtype) noexcept {
    if (dtype == kernel::KVCacheDType::ROTG4)
        sink = std::max<uint32_t>(sink, kMtpDraftRotG4Format.sink_tokens);
    if (page_tokens == 0u) return 0u;
    return static_cast<uint32_t>(std::min<uint64_t>(
        ring_pages, (draft_sink_rows(sink) + page_tokens - 1u) / page_tokens));
}

uint32_t draft_ring_pages(const MtpDrafterConfig& options) noexcept {
    if (!draft_ring_enabled() || options.window_tokens == 0u || options.page_tokens == 0u) return 0u;
    const uint32_t logical = ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint64_t rolling_tokens = static_cast<uint64_t>(options.window_tokens) +
        options.verify_drafts() + kDraftWindowBlockTokens;
    const uint64_t rolling_pages = (rolling_tokens + options.page_tokens - 1u) / options.page_tokens + 1u;
    const uint64_t sink_pages = draft_sink_pages(options.sink_tokens, options.page_tokens, logical, options.kv_dtype);
    return static_cast<uint32_t>(std::min<uint64_t>(logical, sink_pages + rolling_pages));
}

uint32_t draft_mask_bytes(uint32_t max_seq_len) noexcept {
    const uint32_t blocks =
        (max_seq_len + 1u + kDraftWindowBlockTokens - 1u) / kDraftWindowBlockTokens;
    return ((blocks + 7u) / 8u + 3u) & ~3u;
}

void fill_draft_window_mask_rows(std::uint8_t* dst_rows,
                                 uint32_t bytes,
                                 uint32_t sink_tokens,
                                 uint32_t window_tokens,
                                 uint32_t prefix,
                                 uint32_t rows,
                                 uint32_t kv_valid_from = 0u,
                                 bool sink_valid = true) {
    const uint32_t sink_blocks =
        sink_valid ? (sink_tokens + kDraftWindowBlockTokens - 1u) / kDraftWindowBlockTokens : 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint32_t position = prefix + r;
        uint32_t first_token =
            position + 1u > window_tokens ? position + 1u - window_tokens : 0u;
        if (kv_valid_from > first_token) first_token = kv_valid_from;
        if (first_token > position) first_token = position;
        const uint32_t first_block = first_token / kDraftWindowBlockTokens;
        const uint32_t last_block = position / kDraftWindowBlockTokens;
        std::uint8_t* row = dst_rows + static_cast<std::size_t>(r) * bytes;
        for (uint32_t b = 0u; b < sink_blocks; ++b) {
            const uint32_t byte = b >> 3u;
            if (byte < bytes) row[byte] |= static_cast<std::uint8_t>(1u << (b & 7u));
        }
        for (uint32_t b = first_block; b <= last_block; ++b) {
            const uint32_t byte = b >> 3u;
            if (byte < bytes) row[byte] |= static_cast<std::uint8_t>(1u << (b & 7u));
        }
    }
}

bool draft_window_mask_is_all_ones(const MtpDrafter& drafter,
                                   uint32_t prefix,
                                   uint32_t rows) noexcept {
    if (drafter.window_tokens == 0u) return true;
    return drafter.kv_valid_from == 0u && drafter.sink_valid &&
           prefix + rows <= drafter.window_tokens;
}

Status upload_window_mask(MtpDrafter& drafter, std::span<const uint8_t> host,
                          hipStream_t stream, bool sync_stream = true) {
    auto upload = [&](Executor& executor, hipStream_t dst_stream) -> Status {
        void* dst = executor.input_mask.data<void>();
        if (dst == nullptr)
            return Status::invalid_state("mtp window mask buffer is missing", __FILE__, __LINE__);
        hipError_t err = hipMemcpyAsync(dst, host.data(), host.size(), hipMemcpyHostToDevice,
                                        dst_stream);
        if (err == hipSuccess && sync_stream) err = hipStreamSynchronize(dst_stream);
        if (err != hipSuccess)
            return Status::hip_error("mtp window mask upload", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        return Status::make_ok();
    };
    Status st = upload(draft_executor(drafter), stream);
    if (!st.ok()) return st;
    for (const MtpDraftPeer& peer : drafter.peers) {
        auto scope = gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = upload(*peer.executor, peer.stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status fill_draft_window_mask(MtpDrafter& drafter, uint32_t prefix,
                              uint32_t rows, hipStream_t stream,
                              uint32_t staging_slot = 0u,
                              bool sync_host = false) {
    if (drafter.mask_bytes == 0u || drafter.window_tokens == 0u) return Status::make_ok();
    void* dst = draft_executor(drafter).input_mask.data<void>();
    if (dst == nullptr || rows == 0u) return Status::make_ok();
    const uint32_t bytes = drafter.mask_bytes;
    const std::size_t total_bytes = static_cast<std::size_t>(rows) * bytes;
    auto& slots = drafter.shared_draft != nullptr
        ? drafter.shared_draft->mask_staging_pinned
        : drafter.mask_staging_pinned;
    auto& capacity = drafter.shared_draft != nullptr
        ? drafter.shared_draft->mask_staging_bytes
        : drafter.mask_staging_bytes;
    Status alloc = ensure_pinned_mask_staging(slots, capacity, total_bytes);
    if (!alloc.ok()) return alloc;
    uint8_t* pinned = slots[staging_slot & 1u];
    std::memset(pinned, 0, total_bytes);
    fill_draft_window_mask_rows(pinned, bytes, drafter.sink_tokens,
                                drafter.window_tokens, prefix, rows,
                                drafter.kv_valid_from, drafter.sink_valid);
    return upload_window_mask(drafter, {pinned, total_bytes}, stream, sync_host);
}

Result<PendingBatch> submit_mtp_forward_tokens(
    MtpDrafter& drafter,
    const int32_t* token_ptr,
    uint32_t rows,
    ::shelf::runtime::TokenIdsLocation token_location,
    uint32_t prefix,
    bool compute_logits,
    hipStream_t stream,
    uint32_t staging_slot,
    const SamplingConfig* draft_sampling = nullptr,
    uint64_t draft_sampling_index = 0u) {
    if (rows == 0u) {
        return Status::invalid_argument("mtp forward has no tokens", __FILE__, __LINE__);
    }
    if (prefix != drafter.sequence->position) {
        if (drafter.window_tokens == 0u || drafter.ring_pages == 0u) {
            return Status::invalid_state("mtp sequence position diverged from prefix",
                                         __FILE__, __LINE__);
        }
        drafter.sequence->position = prefix;
    }
    const ::shelf::runtime::ExecutionClass execution_class =
        rows == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                   : ::shelf::runtime::ExecutionClass::PREFILL;
    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        *drafter.sequence, requests, token_ptr, rows, prefix, 1u, compute_logits,
        true, execution_class, false, compute_logits ? draft_sampling : nullptr,
        draft_sampling_index, token_location);
    const bool all_ones = draft_window_mask_is_all_ones(drafter, prefix, rows);
    if (!all_ones) {
        Status mask = fill_draft_window_mask(drafter, prefix, rows, stream, staging_slot);
        if (!mask.ok()) return mask;
    }
    requests[0].mtp_coupled = compute_logits && draft_sampling != nullptr;
    ::shelf::runtime::ExecuteBatchOptions options;
    options.use_verify_graph = compute_logits && rows <= 64u;
    options.mask_all_ones = all_ones;
    options.staging_slot = staging_slot & 1u;
    options.require_exact_logits = !compute_logits;
    return submit_batch(draft_executor(drafter), batch, stream, options);
}

Result<BatchExecutionOutput> run_mtp_forward_tokens(
    MtpDrafter& drafter,
    const int32_t* token_ptr,
    uint32_t rows,
    ::shelf::runtime::TokenIdsLocation token_location,
    uint32_t prefix,
    bool compute_logits,
    hipStream_t stream,
    const SamplingConfig* draft_sampling = nullptr,
    uint64_t draft_sampling_index = 0u) {
    if (drafter.peers.empty()) {
        auto pending = submit_mtp_forward_tokens(
            drafter, token_ptr, rows, token_location, prefix, compute_logits, stream, 0u,
            draft_sampling, draft_sampling_index);
        if (!pending.ok()) return pending.status();
        return complete_batch(draft_executor(drafter), std::move(pending.value()), stream);
    }
    if (rows == 0u) {
        return Status::invalid_argument("mtp forward has no tokens", __FILE__, __LINE__);
    }
    if (prefix != drafter.sequence->position) {
        if (drafter.window_tokens == 0u || drafter.ring_pages == 0u) {
            return Status::invalid_state("mtp sequence position diverged from prefix",
                                         __FILE__, __LINE__);
        }
        drafter.sequence->position = prefix;
        for (const MtpDraftPeer& peer : drafter.peers) peer.sequence->position = prefix;
    }
    const ::shelf::runtime::ExecutionClass execution_class =
        rows == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                   : ::shelf::runtime::ExecutionClass::PREFILL;
    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        *drafter.sequence, requests, token_ptr, rows, prefix, 1u, compute_logits,
        true, execution_class, false, compute_logits ? draft_sampling : nullptr,
        draft_sampling_index, token_location);
    const MtpShardedHeadInfo& sh_info = drafter.shared_draft != nullptr
        ? drafter.shared_draft->sharded_head
        : drafter.sharded_head;
    requests[0].mtp_coupled = compute_logits && draft_sampling != nullptr;
    batch.sampled_ids_only = !sh_info.enabled && !mtp_top2_enabled();
    const bool all_ones = draft_window_mask_is_all_ones(drafter, prefix, rows);
    const bool barriers_ready =
        draft_executor(drafter).tp_schedules.empty() ||
        draft_executor(drafter).tp_barrier != nullptr;
    if (!all_ones || !barriers_ready) {
        Status mask = fill_draft_window_mask(drafter, prefix, rows, stream, 0u, !barriers_ready);
        if (!mask.ok()) return mask;
    }
    ::shelf::runtime::ExecuteBatchOptions options;
    options.use_verify_graph = compute_logits && rows <= 64u;
    options.mask_all_ones = all_ones;
    options.require_exact_logits = !compute_logits;
    if (drafter.tp_hook == nullptr) {
        return Status::invalid_state("mtp peers need a tp coordinator", __FILE__,
                                     __LINE__);
    }
    std::vector<::shelf::runtime::TpAuxRank> aux;
    aux.reserve(1u + drafter.peers.size());
    aux.push_back(::shelf::runtime::TpAuxRank{
        &draft_executor(drafter), {drafter.sequence.get()}});
    for (const MtpDraftPeer& peer : drafter.peers) {
        aux.push_back(::shelf::runtime::TpAuxRank{peer.executor, {peer.sequence}});
    }
    auto res = ::shelf::runtime::detail::execute_aux_ranks(
        *drafter.tp_hook, batch, aux, options);
    if (!res.ok()) return res;
    const MtpShardedHeadInfo& sh = drafter.shared_draft != nullptr
        ? drafter.shared_draft->sharded_head
        : drafter.sharded_head;
    if (compute_logits && sh.enabled) {
        std::array<const Executor*, ::shelf::kernel::kMtpMaxShardedRanks> execs{};
        std::array<const MtpShardedHeadInfo*, ::shelf::kernel::kMtpMaxShardedRanks> infos{};
        std::array<int, ::shelf::kernel::kMtpMaxShardedRanks> devs{};
        const uint32_t num_ranks = 1u + static_cast<uint32_t>(drafter.peers.size());
        execs[0] = &draft_executor(drafter);
        infos[0] = &sh;
        devs[0] = drafter.target_device;
        for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
            execs[r + 1u] = drafter.peers[r].executor;
            infos[r + 1u] = drafter.peers[r].owner->shared_draft != nullptr
                ? &drafter.peers[r].owner->shared_draft->sharded_head
                : &drafter.peers[r].owner->sharded_head;
            devs[r + 1u] = drafter.peers[r].device;
        }
        Status red = reduce_sharded_sampled_tokens_host(
            execs.data(), infos.data(), devs.data(), num_ranks, 1u,
            res.value().sampled_tokens.data<int32_t>(), stream);
        if (!red.ok()) return red;
    }
    return res;
}

Result<BatchExecutionOutput> run_mtp_forward(MtpDrafter& drafter,
                                             std::vector<int32_t>& tokens,
                                             uint32_t prefix,
                                             bool compute_logits,
                                             hipStream_t stream,
                                             const SamplingConfig* draft_sampling = nullptr,
                                             uint64_t draft_sampling_index = 0u) {
    return run_mtp_forward_tokens(
        drafter, tokens.data(), static_cast<uint32_t>(tokens.size()),
        ::shelf::runtime::TokenIdsLocation::Host, prefix, compute_logits, stream,
        draft_sampling, draft_sampling_index);
}

MtpGdnRankState rank0_state_view(const MtpDrafter& drafter) {
    MtpGdnRankState state;
    state.pool = drafter.target_pool;
    state.stream = drafter.target_stream;
    state.device = drafter.target_device;
    state.history = drafter.gdn_history;
    state.compact_delta = drafter.compact_delta;
    state.compact_k = drafter.compact_k;
    state.compact_a = drafter.compact_a;
    state.compact_delta_layer_stride = drafter.compact_delta_layer_stride;
    state.compact_k_layer_stride = drafter.compact_k_layer_stride;
    state.compact_a_layer_stride = drafter.compact_a_layer_stride;
    state.commit_request = drafter.commit_request;
    state.commit_request_host = drafter.commit_request_host;
    state.commit_request_pinned = drafter.commit_request_pinned;
    state.gdn_key_heads = drafter.gdn_key_heads;
    state.target = drafter.target_executor;
    state.spec_pools = drafter.spec_pools;
    state.spec_state = drafter.spec_state;
    return state;
}

std::vector<MtpGdnRankState> all_rank_states(const MtpDrafter& drafter) {
    std::vector<MtpGdnRankState> states;
    states.reserve(1u + drafter.extra_ranks.size());
    states.push_back(rank0_state_view(drafter));
    for (const MtpGdnRankState& state : drafter.extra_ranks) states.push_back(state);
    return states;
}

ExecuteBatchOptions verify_options_for(const MtpGdnRankState& state, uint32_t rows) {
    SpecVerifyStateView view;
    view.gdn_history = gdn_spec_history_view(state.history, rows);
    view.gdn_compact = make_gdn_compact_view(
        state.compact_delta, state.compact_k, state.compact_a,
        state.compact_delta_layer_stride, state.compact_k_layer_stride,
        state.compact_a_layer_stride, 1u);
    view.qsa_history = state.spec_state.qsa;
    view.ple_history = state.spec_state.ple;
    return make_verify_options(view, true);
}

std::vector<ExecuteBatchOptions> build_verify_options(const MtpDrafter& drafter,
                                                      uint32_t rows) {
    std::vector<MtpGdnRankState> states = all_rank_states(drafter);
    std::vector<ExecuteBatchOptions> options;
    options.reserve(states.size());
    for (const MtpGdnRankState& state : states) {
        options.push_back(verify_options_for(state, rows));
    }
    return options;
}

Result<BatchExecutionOutput> run_target(MtpDrafter& drafter,
                                        Executor& target,
                                        state::PagedSequenceState& sequence,
                                        std::vector<int32_t>& tokens,
                                        uint32_t prefix,
                                        bool compute_logits,
                                        bool sample,
                                        uint32_t output_rows,
                                        ::shelf::runtime::ExecutionClass execution_class,
                                        bool speculative_verify,
                                        const SamplingConfig& sampling,
                                        uint64_t sampling_index,
                                        const std::vector<ExecuteBatchOptions>* per_rank,
                                        hipStream_t stream,
                                        bool mtp_coupled = false) {
    if (tokens.empty()) {
        return Status::invalid_argument("target forward has no tokens", __FILE__, __LINE__);
    }
    if (prefix != sequence.position) {
        return Status::invalid_state("target sequence position diverged from prefix",
                                     __FILE__, __LINE__);
    }
    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        sequence, requests, tokens.data(), static_cast<uint32_t>(tokens.size()), prefix,
        output_rows, compute_logits, sample, execution_class, speculative_verify,
        compute_logits ? &sampling : nullptr, sampling_index);
    requests[0].mtp_coupled = mtp_coupled;
    if (compute_logits && sample) {
        requests[0].presence_tokens = drafter.presence_tokens;
        requests[0].presence_token_count = drafter.presence_token_count;
    }
    if (drafter.constrained_sampling != nullptr && compute_logits && sample) {
        auto options = per_rank != nullptr && !per_rank->empty() ? (*per_rank)[0] : ExecuteBatchOptions{};
        options.require_exact_logits = true;
        batch.sampled_ids_only = false;
        requests[0].sampling.presence_penalty = 0.0f;
        return execute_batch(target, batch, stream, options);
    }
    batch.sampled_ids_only = !mtp_top2_enabled();
    if (drafter.tp_hook != nullptr) {
        if (per_rank != nullptr && !per_rank->empty()) {
            return drafter.tp_hook->on_execute(batch, per_rank->data());
        }
        return drafter.tp_hook->on_execute(batch);
    }
    if (per_rank != nullptr && !per_rank->empty()) {
        return execute_batch(target, batch, stream, (*per_rank)[0]);
    }
    return execute_batch(target, batch, stream);
}

::shelf::state::SpecStatePools make_spec_pools(Executor* target) noexcept {
    ::shelf::state::SpecStatePools pools{};
    if (target != nullptr) {
        pools.qsa = target->qsa_state_pool.get();
        pools.ple = target->ple_conv_state_pool.get();
    }
    return pools;
}

Status restore_rank_spec_state_batch(
    const MtpGdnRankState& state,
    std::span<const std::pair<state::SequenceSlotId, uint32_t>> entries) {
    if (entries.empty()) return Status::make_ok();
    if (state.spec_pools.qsa == nullptr && state.spec_pools.ple == nullptr) {
        return Status::make_ok();
    }
    auto scope = shelf::gpu::ScopedDevice::create(state.device);
    if (!scope.ok()) return scope.status();

    ::shelf::kernel::MtpRestoreSpecStateBatchArgs base{};
    const bool has_qsa =
        state.spec_pools.qsa != nullptr &&
        state.spec_state.qsa.partial != nullptr &&
        state.spec_state.qsa.counts != nullptr &&
        state.spec_state.qsa.partial_state_stride != 0u &&
        state.spec_state.qsa.count_state_stride != 0u;
    if (has_qsa) {
        const auto view = state.spec_pools.qsa->device_view();
        for (const auto& [slot, row] : entries) {
            if (row >= state.spec_state.qsa.rows) {
                return Status::out_of_range("restore_qsa_spec_state: row out of range",
                                            __FILE__, __LINE__);
            }
            if (slot >= view.max_sequences) {
                return Status::out_of_range("restore_qsa_spec_state: slot out of range",
                                            __FILE__, __LINE__);
            }
        }
        base.qsa_partial_base = reinterpret_cast<uint16_t*>(view.partial_base);
        base.qsa_hist_partial = reinterpret_cast<const uint16_t*>(state.spec_state.qsa.partial);
        base.qsa_pool_count_base = view.pool_count_base;
        base.qsa_partial_count_base = view.partial_count_base;
        base.qsa_hist_counts = state.spec_state.qsa.counts;
        base.qsa_num_states = view.num_qsa_states;
        base.qsa_partial_elems = view.compress_ratio * view.head_dim;
        base.qsa_partial_slot_stride = view.partial_slot_stride;
        base.qsa_partial_layer_stride = view.partial_layer_stride;
        base.qsa_hist_partial_state_stride = state.spec_state.qsa.partial_state_stride;
        base.qsa_count_slot_stride = view.count_slot_stride;
        base.qsa_count_layer_stride = view.count_layer_stride;
        base.qsa_hist_count_state_stride = state.spec_state.qsa.count_state_stride;
    }

    const bool has_ple =
        state.spec_pools.ple != nullptr &&
        state.spec_state.ple.store != nullptr &&
        state.spec_state.ple.state_stride != 0u;
    if (has_ple) {
        const auto view = state.spec_pools.ple->device_view();
        for (const auto& [slot, row] : entries) {
            if (row >= state.spec_state.ple.rows) {
                return Status::out_of_range("restore_ple_conv_spec_state: row out of range",
                                            __FILE__, __LINE__);
            }
            if (slot >= view.max_sequences) {
                return Status::out_of_range("restore_ple_conv_spec_state: slot out of range",
                                            __FILE__, __LINE__);
            }
        }
        base.ple_base = reinterpret_cast<uint16_t*>(view.base);
        base.ple_hist_store = reinterpret_cast<const uint16_t*>(state.spec_state.ple.store);
        base.ple_num_states = state.spec_pools.ple->num_ple_states();
        base.ple_history_elems =
            static_cast<uint32_t>(view.history_stride * ::shelf::kernel::kPleConvHistory);
        base.ple_slot_stride = view.slot_stride;
        base.ple_layer_stride = view.layer_stride;
        base.ple_hist_state_stride = state.spec_state.ple.state_stride;
    }

    if (base.qsa_num_states == 0u && base.ple_num_states == 0u) {
        return Status::make_ok();
    }

    for (std::size_t offset = 0u; offset < entries.size();
         offset += ::shelf::kernel::kMtpBatchOpMaxEntries) {
        ::shelf::kernel::MtpRestoreSpecStateBatchArgs args = base;
        const std::size_t chunk_len = std::min<std::size_t>(
            ::shelf::kernel::kMtpBatchOpMaxEntries, entries.size() - offset);
        args.count = static_cast<uint32_t>(chunk_len);
        for (std::size_t j = 0u; j < chunk_len; ++j) {
            args.slots[j] = entries[offset + j].first;
            args.rows[j] = entries[offset + j].second;
        }
        Status st = ::shelf::kernel::launch_mtp_restore_spec_state_batch(args, state.stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status restore_rank_spec_state(const MtpGdnRankState& state, SequenceSlotId slot, uint32_t row) {
    const std::pair<state::SequenceSlotId, uint32_t> entry{slot, row};
    return restore_rank_spec_state_batch(
        state, std::span<const std::pair<state::SequenceSlotId, uint32_t>>(&entry, 1u));
}

std::size_t mtp_draft_gdn_pool_bytes(const MtpDraftGeometry& geometry,
                                     std::uint32_t max_requests) noexcept {
    const state::GdnStatePoolLayout draft_gdn = mtp_draft_gdn_layout(geometry);
    return static_cast<std::size_t>(max_requests) *
        static_cast<std::size_t>(draft_gdn.num_gdn_states) *
        (static_cast<std::size_t>(draft_gdn.conv_history_stride) * draft_gdn.conv_history *
             sizeof(bf16_t) +
         static_cast<std::size_t>(draft_gdn.num_v_heads) * draft_gdn.head_k * draft_gdn.head_v *
             sizeof(::shelf::state::GdnStateScalar));
}

std::size_t mtp_wide_workspace_extra_bytes(bool wide_hidden,
                                           std::uint32_t effective_hidden_width,
                                           std::size_t hidden_size,
                                           std::uint32_t rows) noexcept {
    if (!wide_hidden || effective_hidden_width <= hidden_size) return 0u;
    return 16ull * static_cast<std::size_t>(rows) *
        static_cast<std::size_t>(effective_hidden_width - hidden_size) * sizeof(bf16_t);
}

}  // namespace

static constexpr uint32_t mcu_elastic_k_cap() noexcept { return 0u; }

static constexpr uint32_t mcu_shadow_ngram_cap() noexcept { return 0u; }

static constexpr uint32_t mcu_tree_m13_drafts_cap() noexcept { return 0u; }

static uint32_t effective_verify_drafts(const MtpDrafterConfig& options) noexcept {
    return std::max({options.verify_drafts(), mcu_elastic_k_cap(), mcu_shadow_ngram_cap(), mcu_tree_m13_drafts_cap()});
}

static std::size_t draft_pool_bytes(const MtpDrafterConfig& options, uint32_t pages,
                                    uint32_t kv_heads, uint32_t head_dim) noexcept {
    return state::PagedKVPool::page_bytes(
               options.page_tokens, kMtpKvLayers, kv_heads, head_dim,
               options.kv_dtype, kMtpDraftRotG4Format) * pages +
           state::PagedKVPool::sink_overhead_bytes(
               pages, options.page_tokens, kMtpKvLayers, kv_heads, head_dim,
               options.kv_dtype, kMtpDraftRotG4Format);
}

std::size_t mtp_drafter_reserve_bytes(const MtpDraftGeometry& geometry,
                                      const MtpDrafterConfig& options,
                                      std::size_t token_row_intermediate,
                                      std::size_t grouped_executor_bytes,
                                      bool exl3_linear_workspace,
                                      const shelf::weights::Exl3LinearShape&
                                          exl3_linear_shape,
                                      const state::GdnStatePoolLayout* target_gdn,
                                      std::uint32_t hidden_width,
                                      bool wide_hidden,
                                      std::size_t extra_spec_bytes) noexcept {
    if (options.max_seq_len == 0u || options.page_tokens == 0u) {
        return 0u;
    }
    const uint32_t kv_heads = options.local_kv_heads != 0u
        ? options.local_kv_heads : geometry.num_key_value_heads;
    const uint32_t full_pages =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint32_t ring = draft_ring_pages(options);
    const uint32_t pages = ring != 0u ? ring : full_pages;
    const std::size_t kv = draft_pool_bytes(
        options, pages, kv_heads, geometry.attention_head_dim);
    const std::size_t slot_pool =
        ((static_cast<std::size_t>(full_pages) * sizeof(std::uint32_t) + 255u) / 256u) * 256u;

    const state::GdnStatePoolLayout draft_gdn = mtp_draft_gdn_layout(geometry);
    const std::size_t gdn_pool = mtp_draft_gdn_pool_bytes(geometry, 1u);

    const std::uint32_t effective_hidden_width =
        hidden_width != 0u ? hidden_width : static_cast<std::uint32_t>(geometry.hidden_size);
    const std::size_t wide_extra = mtp_wide_workspace_extra_bytes(
        wide_hidden, effective_hidden_width, geometry.hidden_size, mtp_drafter_rows(options));
    ExecutorConfig executor_config;
    executor_config.max_batch_rows = mtp_drafter_rows(options);
    executor_config.max_scheduled_requests = 1u;
    executor_config.max_scheduled_output_rows = 1u;
    executor_config.external_hidden_input = true;
    executor_config.external_hidden_width = effective_hidden_width;
    executor_config.external_mask_bytes = draft_mask_bytes(options.max_seq_len);
    executor_config.exl3_linear_shape = exl3_linear_shape;
    executor_config.emit_normed_token_hidden = wide_hidden;
    executor_config.normed_token_hidden_width = effective_hidden_width;
    executor_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(geometry.attention_head_dim) * geometry.partial_rotary_factor);
    const std::size_t executor = executor_reserve_bytes(
        mtp_executor_geometry(geometry), token_row_intermediate, executor_config, 1u,
        exl3_linear_workspace) + grouped_executor_bytes;

    const std::uint32_t eff_verify = effective_verify_drafts(options);
    const std::size_t hidden_cache =
        static_cast<std::size_t>(eff_verify + 1u) * effective_hidden_width * sizeof(bf16_t);
    const state::GdnStatePoolLayout gdn =
        target_gdn != nullptr ? *target_gdn : draft_gdn;
    std::size_t history = 0u;
    std::size_t compact = 0u;
    if (options.allocate_spec_buffers && !options.serial_verify) {
        history = static_cast<std::size_t>(eff_verify) * gdn.num_gdn_states *
            gdn.conv_history_stride * gdn.conv_history * sizeof(bf16_t);
        const std::uint64_t log_rows = static_cast<std::uint64_t>(eff_verify) + 1u;
        const std::uint64_t vdim =
            static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_v;
        const std::uint64_t qkdim =
            static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_k;
        compact = static_cast<std::size_t>(gdn.num_gdn_states) * log_rows *
            (vdim + qkdim + gdn.num_v_heads) * sizeof(float);
    }
    constexpr std::size_t kMargin = 64ull * 1024ull * 1024ull;
    return kv + slot_pool + gdn_pool + executor + wide_extra + hidden_cache + history +
           compact + extra_spec_bytes + kMargin;
}

std::size_t mtp_shared_draft_reserve_bytes(
    const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& options,
    std::size_t token_row_intermediate,
    std::size_t grouped_executor_bytes,
    bool exl3_linear_workspace,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape,
    std::uint32_t max_requests,
    std::uint32_t hidden_width,
    bool wide_hidden) noexcept {
    if (options.max_seq_len == 0u || options.page_tokens == 0u ||
        max_requests == 0u) {
        return 0u;
    }
    const uint32_t kv_heads = options.local_kv_heads != 0u
        ? options.local_kv_heads : geometry.num_key_value_heads;
    const uint32_t full_pages =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint32_t ring = draft_ring_pages(options);
    const uint32_t pages = ring != 0u ? ring : full_pages;
    const uint32_t ring_scale = ring != 0u ? max_requests + 1u : max_requests;
    const std::size_t kv = draft_pool_bytes(
        options, pages * ring_scale, kv_heads, geometry.attention_head_dim);
    const std::size_t slot_pool =
        ((static_cast<std::size_t>(max_requests) * full_pages * sizeof(std::uint32_t) +
          255u) /
         256u) *
        256u;
    const std::size_t gdn_pool = mtp_draft_gdn_pool_bytes(geometry, max_requests);

    const std::uint32_t effective_hidden_width =
        hidden_width != 0u ? hidden_width : static_cast<std::uint32_t>(geometry.hidden_size);
    ExecutorConfig executor_config;
    const uint32_t batch_rows = max_requests * (options.verify_drafts() + 1u);
    executor_config.max_batch_rows =
        options.max_batch_rows > batch_rows ? options.max_batch_rows : batch_rows;
    executor_config.max_scheduled_requests = max_requests;
    executor_config.max_scheduled_output_rows = max_requests;
    executor_config.external_hidden_input = true;
    executor_config.external_hidden_width = effective_hidden_width;
    executor_config.external_mask_bytes = draft_mask_bytes(options.max_seq_len);
    executor_config.exl3_linear_shape = exl3_linear_shape;
    executor_config.emit_normed_token_hidden = wide_hidden;
    executor_config.normed_token_hidden_width = effective_hidden_width;
    executor_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(geometry.attention_head_dim) * geometry.partial_rotary_factor);
    const std::size_t executor = executor_reserve_bytes(
        mtp_executor_geometry(geometry), token_row_intermediate, executor_config, max_requests,
        exl3_linear_workspace) + grouped_executor_bytes;
    const std::size_t wide_extra = mtp_wide_workspace_extra_bytes(
        wide_hidden, effective_hidden_width, geometry.hidden_size,
        executor_config.max_batch_rows);
    const std::size_t hidden_cache =
        static_cast<std::size_t>(max_requests) * (options.verify_drafts() + 1u) *
        effective_hidden_width * sizeof(bf16_t);

    constexpr std::size_t kMargin = 64ull * 1024ull * 1024ull;
    return kv + slot_pool + gdn_pool + executor + wide_extra + hidden_cache + kMargin;
}

namespace {

Result<bool> split_draft_ranks(const Executor* target,
                               const std::vector<MtpGdnRankBinding>* ranks,
                               TpBatchHook* hook) {
    if (target == nullptr)
        return Status::invalid_argument("mtp target is missing", __FILE__, __LINE__);
    if (ranks == nullptr || ranks->empty()) return false;
    const bool split = ranks->front().mtp_input != nullptr;
    if (split && ranks->size() >= ::shelf::kernel::kMtpMaxShardedRanks)
        return Status::out_of_range("mtp draft rank count exceeds the limit", __FILE__, __LINE__);
    for (const MtpGdnRankBinding& rank : *ranks) {
        if (rank.pool == nullptr || rank.arena == nullptr ||
            (rank.mtp_input != nullptr) != split ||
            (split && (hook == nullptr || target->config.tp == nullptr ||
                       rank.executor == nullptr || rank.executor->config.tp == nullptr))) {
            return Status::invalid_argument("incomplete mtp rank binding", __FILE__, __LINE__);
        }
    }
    return split;
}

uint32_t target_gdn_key_heads(const Executor* target, uint32_t fallback) {
    if (target != nullptr && target->config.tp != nullptr &&
        target->config.tp->local_gdn_key_heads != 0u)
        return target->config.tp->local_gdn_key_heads;
    return fallback;
}

Result<Executor> create_draft_executor(
    const MtpDrafterInput& input, const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& options, uint32_t max_requests,
    state::SequenceSlotPool& slot_pool, state::GdnStatePool& gdn_pool,
    state::PagedKVPool& kv_pool, gpu::GpuArena& arena, const TensorParallelContext* tp,
    TpBatchHook* tp_hook, uint32_t tp_rank,
    const Executor* target,
    hipStream_t init_stream,
    MtpShardedHeadInfo* sharded_head_out) {
    if (sharded_head_out != nullptr) *sharded_head_out = MtpShardedHeadInfo{};
    ModelDefinition definition;
    auto& model_input = definition.input;
    model_input.model.geometry.hidden_size = geometry.hidden_size;
    model_input.model.geometry.vocab_size = geometry.vocab_size;
    model_input.model.geometry.num_layers = static_cast<std::uint32_t>(
        geometry.num_hidden_layers);
    model_input.model.embed_tokens = input.embed_tokens;
    model_input.lowered = input.lowered;

    MtpShardedHeadInfo sharded{};
    const void* sharded_trellis = nullptr;
    const void* sharded_svh = nullptr;
    uint32_t sharded_hidden = 0u;
    const ::shelf::kernel::HeadScreenMode screen_mode =
        ::shelf::kernel::default_head_screen_mode();
    const bool coarse_head = !options.require_exact_logits && mtp_coarse_head_enabled();
    if (tp != nullptr && coarse_head &&
        screen_mode == ::shelf::kernel::HeadScreenMode::Bit3 &&
        model_input.lowered.graph.external_outputs.size() >= 3u) {
        auto& pg = model_input.lowered.graph;
        const ValueId logits_id = pg.external_outputs[1];
        std::size_t logits_node_idx = pg.nodes.size();
        std::size_t sampling_node_idx = pg.nodes.size();
        for (std::size_t ni = 0u; ni < pg.nodes.size(); ++ni) {
            const auto& node = pg.nodes[ni];
            if (node.outputs.size() == 1u && node.outputs.front() == logits_id &&
                std::holds_alternative<LinearNode>(node.node)) {
                logits_node_idx = ni;
            }
            if (node.inputs.size() == 1u && node.inputs.front() == logits_id &&
                std::holds_alternative<SamplingNode>(node.node)) {
                sampling_node_idx = ni;
            }
        }
        if (logits_node_idx < pg.nodes.size() && sampling_node_idx < pg.nodes.size() &&
            logits_id.id < pg.value_specs.size()) {
            auto& logits_node = pg.nodes[logits_node_idx];
            const auto& linear = std::get<LinearNode>(logits_node.node);
            if (logits_node.tp_combine != 0u &&
                logits_node.tp_combine_local_cols != 0u &&
                linear.out_dtype == ValueDType::F32 &&
                linear.weight_index < model_input.lowered.weights.size()) {
                auto& lm_slot = model_input.lowered.weights[linear.weight_index];
                if (lm_slot.format == quantization::WeightFormat::Exl3Mul24 &&
                    lm_slot.exl3_layout_flags == kExl3LayoutNone &&
                    lm_slot.k_padded == lm_slot.cols &&
                    lm_slot.payload.exl3.codes != nullptr &&
                    lm_slot.payload.exl3.svh != nullptr &&
                    !lm_slot.payload.exl3.cpu_nmajor &&
                    tp->lm_head_tp_size > 1u &&
                    lm_slot.output_col_offset <= lm_slot.output_col_total &&
                    lm_slot.rows <= lm_slot.output_col_total - lm_slot.output_col_offset &&
                    mtp_sharded_head_screen_eligible(
                        lm_slot.rows, lm_slot.output_col_total, lm_slot.cols,
                        lm_slot.payload.exl3.ka, lm_slot.payload.exl3.half_rate,
                        lm_slot.exl3_rate_blocks() != nullptr)) {
                    sharded.enabled = true;
                    sharded.local_offset = lm_slot.output_col_offset;
                    sharded.local_vocab = lm_slot.rows;
                    sharded.global_vocab = lm_slot.output_col_total;
                    sharded.shard_count = tp->lm_head_tp_size;
                    sharded_trellis = lm_slot.payload.exl3.codes;
                    sharded_svh = lm_slot.payload.exl3.svh;
                    sharded_hidden = lm_slot.cols;

                    logits_node.tp_combine = 0u;
                    logits_node.tp_combine_local_cols = 0u;
                    lm_slot.output_col_offset = 0u;
                    lm_slot.output_col_total = 0u;
                    lm_slot.vocab_offset = 0u;
                    lm_slot.vocab_sharded = false;
                    pg.value_specs[logits_id.id].features = sharded.local_vocab;
                    std::get<SamplingNode>(pg.nodes[sampling_node_idx].node).vocab_size =
                        sharded.local_vocab;
                    model_input.model.geometry.vocab_size = sharded.local_vocab;
                }
            }
        }
    }

    ExecutorConfig& executor_config = definition.config;
    const uint32_t batch_rows = max_requests * (options.verify_drafts() + 1u);
    executor_config.max_batch_rows =
        options.max_batch_rows > batch_rows ? options.max_batch_rows : batch_rows;
    executor_config.max_scheduled_requests = max_requests;
    executor_config.max_scheduled_output_rows = max_requests;
    executor_config.tp = tp;
    executor_config.pipeline_draft_depths = tp != nullptr;
    executor_config.external_hidden_input = true;
    executor_config.external_hidden_width =
        input.hidden_width != 0u
            ? input.hidden_width
            : static_cast<std::uint32_t>(input.geometry.hidden_size);
    executor_config.external_mask_bytes = draft_mask_bytes(options.max_seq_len);
    executor_config.exl3_linear_shape = input.exl3_linear_shape;
    executor_config.emit_normed_token_hidden = input.wide_hidden;
    executor_config.normed_token_hidden_width = executor_config.external_hidden_width;
    executor_config.rope_profile = options.rope_profile;
    executor_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(geometry.attention_head_dim) *
        geometry.partial_rotary_factor);
    executor_config.rope.legacy_theta = geometry.rope_theta;
    executor_config.kv.head_dim = static_cast<std::uint32_t>(
        geometry.attention_head_dim);
    executor_config.kv.kv_heads = static_cast<std::uint32_t>(
        geometry.num_key_value_heads);
    executor_config.kv.num_attention_layers = kMtpKvLayers;
    executor_config.gdn_key_heads = geometry.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(geometry.linear_num_key_heads) : 16u;
    executor_config.backend = ::shelf::runtime::DecodeBackend::Hip;
    executor_config.mtp_draft = true;
    executor_config.allocate_rope_positions =
        target != nullptr && target->config.allocate_rope_positions;
    const bool shareable_head = target != nullptr && target->head_screen_source != nullptr &&
        coarse_head && tp_hook == nullptr && input.coarse_lm_head != nullptr &&
        !input.coarse_lm_head->partition && input.coarse_lm_head->codes.ndim() != 0u &&
        input.coarse_lm_head->codes.data() == target->head_screen_source;
    const bool own_bit2 = shareable_head &&
        kernel::default_draft_head_screen_mode() == kernel::HeadScreenMode::Bit2;
    const bool build_unsplit_coarse = own_bit2 ||
        (tp == nullptr && tp_hook != nullptr && target != nullptr &&
         target->head_screen_source == nullptr && coarse_head);
    executor_config.disable_head_screen = !build_unsplit_coarse;
    auto executor = create_executor(std::move(definition), slot_pool,
                                    gdn_pool, kv_pool, arena);
    if (!executor.ok()) return executor.status();

    if (tp != nullptr) {
        executor.value().graph_failed = true;
        Status attached = tp_hook->attach_aux_executor(executor.value(), tp_rank);
        if (!attached.ok()) {
            (void)executor_shutdown(executor.value());
            return attached;
        }
        if (sharded.enabled) {
            auto& draft = executor.value();
            const std::size_t codes_bytes = ::shelf::kernel::head_screen_codes_bytes(
                sharded.local_vocab, sharded_hidden, screen_mode);
            const std::size_t scales_bytes = ::shelf::kernel::head_screen_scales_bytes(
                sharded.local_vocab, sharded_hidden);
            const std::size_t table_bytes = ::shelf::kernel::head_screen_table_bytes(
                sharded.local_vocab, sharded_hidden, screen_mode);
            if (codes_bytes != 0u && scales_bytes != 0u && table_bytes != 0u &&
                arena.capacity() > arena.used() &&
                (arena.capacity() - arena.used()) >= table_bytes + 512u) {
                const auto checkpoint = arena.used();
                bool table_ok = false;
                auto codes_view = arena.allocate_aligned(codes_bytes, 256u);
                if (codes_view.ok()) {
                    auto scales_view = arena.allocate_aligned(scales_bytes, 256u);
                    if (scales_view.ok()) {
                        auto codes_t = gpu::Tensor::create<uint32_t>(
                            codes_view.release(), {codes_bytes / sizeof(uint32_t)}, {1u});
                        auto scales_t = gpu::Tensor::create<uint16_t>(
                            scales_view.release(), {scales_bytes / sizeof(uint16_t)}, {1u});
                        if (codes_t.ok() && scales_t.ok()) {
                            draft.head_screen_codes = codes_t.release();
                            draft.head_screen_scales = scales_t.release();
                            hipError_t berr = ::shelf::kernel::build_head_screen_exl3_mul24(
                                static_cast<const uint16_t*>(sharded_trellis),
                                static_cast<const uint16_t*>(sharded_svh),
                                draft.head_screen_codes.data<void>(),
                                draft.head_screen_scales.data<uint16_t>(),
                                sharded.local_vocab, sharded_hidden, screen_mode, init_stream);
                            if (berr == hipSuccess) berr = hipStreamSynchronize(init_stream);
                            if (berr != hipSuccess) {
                                (void)executor_shutdown(draft);
                                return Status::hip_error(
                                    "mtp sharded build head screen", hipGetErrorString(berr),
                                    __FILE__, __LINE__);
                            }
                            draft.head_screen_source = sharded_trellis;
                            draft.head_screen_mode = screen_mode;
                            draft.head_screen_hot = mtp_sharded_head_screen_hot(
                                mtp_head_screen_hot(), sharded.local_vocab, sharded.shard_count);
                            table_ok = true;
                        }
                    }
                }
                if (!table_ok) {
                    (void)arena.rewind(checkpoint, init_stream);
                }
            }
            if (sharded_head_out != nullptr) *sharded_head_out = sharded;
        }
    } else if (build_unsplit_coarse && executor.value().head_screen_source != nullptr) {
        auto& draft = executor.value();
        const auto hot = draft.head_screen_mode == kernel::HeadScreenMode::Bit2
            ? std::min(mtp_head_screen_hot(), kernel::default_draft_head_screen_hot())
            : mtp_head_screen_hot();
        draft.head_screen_hot = std::min(hot, static_cast<uint32_t>(geometry.vocab_size / 128u));
    } else if (shareable_head) {
        auto& draft = executor.value();
        draft.head_screen_codes = target->head_screen_codes;
        draft.head_screen_scales = target->head_screen_scales;
        draft.head_screen_source = target->head_screen_source;
        draft.head_screen_mode = target->head_screen_mode;
        draft.head_screen_hot = std::min(mtp_head_screen_hot(), static_cast<uint32_t>(geometry.vocab_size / 128u));
    }
    return executor;
}

Result<std::unique_ptr<MtpDrafter>> create_mtp_rank(
    const MtpDrafterInput& input,
    Executor* target,
    const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks,
    TpBatchHook* tp_hook,
    MtpDraftShared* shared_draft, bool split, uint32_t tp_rank,
    bool allow_coarse_head) {

    if (input.geometry.hidden_size == 0u || input.embed_tokens == nullptr) {
        return Status::invalid_argument("mtp drafter input is incomplete", __FILE__,
                                        __LINE__);
    }
    if (input.lowered.graph.external_inputs.size() != 2u &&
        input.lowered.graph.external_inputs.size() != 3u) {
        return Status::invalid_argument(
            "the drafter graph takes a token id, the previous hidden and an optional "
            "window mask",
            __FILE__, __LINE__);
    }
    if (options.num_drafts == 0u || options.verify_drafts() > kMtpMaxDrafts) {
        return Status::invalid_argument("mtp num_drafts is out of range", __FILE__,
                                        __LINE__);
    }
    if (options.max_seq_len == 0u) {
        return Status::invalid_argument("mtp max_seq_len must be positive", __FILE__,
                                        __LINE__);
    }
    if (options.page_tokens == 0u) {
        return Status::invalid_argument("mtp page_tokens must be positive", __FILE__,
                                        __LINE__);
    }
    if (options.max_batch_rows == 0u) {
        return Status::invalid_argument("mtp max_batch_rows must be positive", __FILE__,
                                        __LINE__);
    }

    std::unique_ptr<MtpDrafter> drafter(new MtpDrafter());
    drafter->target_executor = target;
    drafter->geometry = input.geometry;
    if (options.local_kv_heads != 0u)
        drafter->geometry.num_key_value_heads = options.local_kv_heads;
    drafter->max_seq_len = options.max_seq_len;
    drafter->num_drafts = options.num_drafts;
    drafter->configured_drafts = options.num_drafts;
    const std::uint32_t eff_verify = effective_verify_drafts(options);
    drafter->verify_capacity = eff_verify;
    drafter->hidden_width = input.hidden_width != 0u
        ? input.hidden_width
        : static_cast<std::uint32_t>(input.geometry.hidden_size);
    drafter->wide_hidden = input.wide_hidden;
    drafter->target_pool = &target_gdn_pool;
    drafter->target_stream = stream;
    drafter->serial_verify = options.serial_verify ||
        !mtp_fused_verify_enabled_for_target(input.has_host_experts);
    const hipError_t device_err = hipGetDevice(&drafter->target_device);
    if (device_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(device_err), __FILE__,
                                 __LINE__);
    }
    drafter->tp_hook = tp_hook;
    drafter->shared_draft = shared_draft;
    drafter->window_tokens = options.window_tokens;
    drafter->sink_tokens = options.sink_tokens;
    drafter->mask_bytes = draft_mask_bytes(options.max_seq_len);
    drafter->ring_pages = draft_ring_pages(options);

    const uint32_t pages =
        ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
    const uint32_t ring_pages = draft_ring_pages(options);
    if (shared_draft == nullptr) {
        auto slot_pool = state::SequenceSlotPool::create(arena, 1u, pages);
        if (!slot_pool.ok()) return slot_pool.status();
        drafter->slot_pool =
            std::make_unique<state::SequenceSlotPool>(slot_pool.release());

        const state::GdnStatePoolLayout gdn_layout =
            mtp_draft_gdn_layout(drafter->geometry);
        auto gdn_pool = state::GdnStatePool::create(arena, 1u, gdn_layout);
        if (!gdn_pool.ok()) return gdn_pool.status();
        drafter->gdn_pool = std::make_unique<state::GdnStatePool>(gdn_pool.release());

        auto kv_pool = state::PagedKVPool::create(
            arena, ring_pages != 0u ? ring_pages : pages, options.page_tokens,
            kMtpKvLayers, static_cast<uint32_t>(drafter->geometry.num_key_value_heads),
            static_cast<uint32_t>(drafter->geometry.attention_head_dim), options.kv_dtype,
            kMtpDraftRotG4Format);
        if (!kv_pool.ok()) return kv_pool.status();
        drafter->kv_pool = std::make_unique<state::PagedKVPool>(kv_pool.release());
    }

    auto sequence = state::create_paged_sequence_state(
        draft_slot_pool(*drafter), draft_gdn_pool(*drafter), draft_kv_pool(*drafter),
        options.max_seq_len, stream, ring_pages,
        draft_sink_pages(options.sink_tokens, options.page_tokens, ring_pages, options.kv_dtype));
    if (!sequence.ok()) return sequence.status();
    drafter->sequence =
        std::make_unique<state::PagedSequenceState>(sequence.release());

    if (shared_draft == nullptr) {
        auto executor = create_draft_executor(input, drafter->geometry, options, 1u,
            *drafter->slot_pool, *drafter->gdn_pool, *drafter->kv_pool, arena,
            split ? target->config.tp : nullptr, tp_hook, tp_rank,
            !split && allow_coarse_head ? target : nullptr, stream,
            &drafter->sharded_head);
        if (!executor.ok()) {
            Status st = state::release_paged_sequence_state(*drafter->sequence, stream);
            (void)st;
            return executor.status();
        }
        drafter->executor = executor.release();
    } else {
        drafter->sharded_head = shared_draft->sharded_head;
    }

    auto fail_with_sequence = [&](const Status& status) {
        (void)mtp_drafter_shutdown(*drafter, stream);
        return status;
    };
    {
        const std::uint32_t cache_rows = eff_verify + 1u;
        auto cache = arena.allocate_aligned(
            static_cast<std::size_t>(cache_rows) * drafter->hidden_width *
                sizeof(bf16_t),
            256u);
        if (!cache.ok()) return fail_with_sequence(cache.status());
        auto view = cache.release();
        auto tensor = gpu::Tensor::create<bf16_t>(
            view, {cache_rows, static_cast<std::size_t>(drafter->hidden_width)},
            {static_cast<std::size_t>(drafter->hidden_width), 1u});
        if (!tensor.ok()) return fail_with_sequence(tensor.status());
        drafter->hidden_cache = tensor.release();
    }

    drafter->spec_pools = make_spec_pools(target);
    if (options.allocate_spec_buffers && !drafter->serial_verify) {
        auto spec_st = ::shelf::state::create_spec_state_history(
            arena, drafter->spec_pools, eff_verify + 1u, false);
        if (!spec_st.ok()) return fail_with_sequence(spec_st.status());
        drafter->spec_state = spec_st.release();
    }

    const GdnStatePoolDeviceView pool = target_gdn_pool.device_view();
    if (options.allocate_spec_buffers && !drafter->serial_verify) {
        auto history = create_gdn_spec_history(arena, target_gdn_pool,
                                               eff_verify, false);
        if (!history.ok()) return fail_with_sequence(history.status());
        drafter->gdn_history = history.release();

        const std::uint64_t log_rows = static_cast<std::uint64_t>(eff_verify) + 1u;
        const std::uint64_t vdim =
            static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_v;
        const std::uint64_t qkdim =
            static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_k;
        drafter->compact_delta_layer_stride = log_rows * vdim;
        drafter->compact_k_layer_stride = log_rows * qkdim;
        drafter->compact_a_layer_stride = log_rows * pool.num_v_heads;
        const std::size_t delta_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
            drafter->compact_delta_layer_stride * sizeof(float);
        const std::size_t k_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
            drafter->compact_k_layer_stride * sizeof(float);
        const std::size_t a_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
            drafter->compact_a_layer_stride * sizeof(float);
        {
            auto view = arena.allocate_aligned(delta_bytes, 256u);
            if (!view.ok()) return fail_with_sequence(view.status());
            drafter->compact_delta = static_cast<float*>(view.release().data());
        }
        {
            auto view = arena.allocate_aligned(k_bytes, 256u);
            if (!view.ok()) return fail_with_sequence(view.status());
            drafter->compact_k = static_cast<float*>(view.release().data());
        }
        {
            auto view = arena.allocate_aligned(a_bytes, 256u);
            if (!view.ok()) return fail_with_sequence(view.status());
            drafter->compact_a = static_cast<float*>(view.release().data());
        }
    }
    {
        auto view = arena.allocate_aligned(
            sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
        if (!view.ok()) return fail_with_sequence(view.status());
        drafter->commit_request =
            static_cast<::shelf::runtime::DeviceRequestDescriptor*>(view.release().data());
    }
    {
        auto view = arena.allocate_aligned(kMtpMaxDrafts * sizeof(int32_t), 256u);
        if (!view.ok()) return fail_with_sequence(view.status());
        drafter->draft_proposals_device = static_cast<int32_t*>(view.release().data());
    }
    {
        auto view = arena.allocate_aligned(sizeof(int32_t), 256u);
        if (!view.ok()) return fail_with_sequence(view.status());
        drafter->draft_step_tokens_device = static_cast<int32_t*>(view.release().data());
    }
    {
        hipError_t err = hipHostMalloc(
            reinterpret_cast<void**>(&drafter->commit_request_pinned),
            sizeof(::shelf::runtime::DeviceRequestDescriptor), hipHostMallocDefault);
        if (err != hipSuccess) {
            return fail_with_sequence(Status::hip_error(
                "hipHostMalloc mtp commit request", hipGetErrorString(err), __FILE__, __LINE__));
        }
        *drafter->commit_request_pinned = ::shelf::runtime::DeviceRequestDescriptor{};
    }
    if (shared_draft == nullptr && tp_rank == 0u) {
        hipError_t err = alloc_mapped_pinned_int32(
            kMtpMaxDrafts, drafter->proposals_pinned, drafter->proposals_pinned_device);
        if (err != hipSuccess) {
            return fail_with_sequence(Status::hip_error(
                "hipHostMalloc mtp proposals", hipGetErrorString(err), __FILE__, __LINE__));
        }
    }
    drafter->commit_request_host.row_begin = 0u;
    drafter->commit_request_host.row_count = 0u;
    drafter->gdn_key_heads = target_gdn_key_heads(target,
        input.geometry.linear_num_key_heads != 0u ? input.geometry.linear_num_key_heads : 16u);

    if (extra_ranks != nullptr && !drafter->serial_verify) {
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.pool == nullptr || binding.arena == nullptr) {
                return fail_with_sequence(Status::invalid_argument(
                    "mtp extra rank binding is incomplete", __FILE__, __LINE__));
            }
            auto scope = shelf::gpu::ScopedDevice::create(binding.device);
            if (!scope.ok()) return fail_with_sequence(scope.status());
            MtpGdnRankState state;
            state.pool = binding.pool;
            state.stream = binding.stream;
            state.device = binding.device;
            state.target = binding.executor;
            state.spec_pools = make_spec_pools(binding.executor);
            state.gdn_key_heads = target_gdn_key_heads(binding.executor, drafter->gdn_key_heads);
            if (options.allocate_spec_buffers) {
                auto spec_st = ::shelf::state::create_spec_state_history(
                    *binding.arena, state.spec_pools, options.verify_drafts() + 1u, false);
                if (!spec_st.ok()) return fail_with_sequence(spec_st.status());
                state.spec_state = spec_st.release();
            }
            const auto pool = binding.pool->device_view();
            if (!options.allocate_spec_buffers) {
                auto request = binding.arena->allocate_aligned(
                    sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
                if (!request.ok()) return fail_with_sequence(request.status());
                state.commit_request = static_cast<::shelf::runtime::DeviceRequestDescriptor*>(
                    request.release().data());
                hipError_t perr = hipHostMalloc(
                    reinterpret_cast<void**>(&state.commit_request_pinned),
                    sizeof(::shelf::runtime::DeviceRequestDescriptor), hipHostMallocDefault);
                if (perr != hipSuccess) {
                    return fail_with_sequence(Status::hip_error(
                        "hipHostMalloc mtp rank commit request", hipGetErrorString(perr),
                        __FILE__, __LINE__));
                }
                *state.commit_request_pinned = ::shelf::runtime::DeviceRequestDescriptor{};
                state.commit_request_host.row_begin = 0u;
                state.commit_request_host.row_count = 0u;
                drafter->extra_ranks.push_back(std::move(state));
                continue;
            }
            auto history = create_gdn_spec_history(*binding.arena, *binding.pool,
                                                   options.verify_drafts(), false);
            if (!history.ok()) return fail_with_sequence(history.status());
            state.history = history.release();
            const std::uint64_t log_rows = static_cast<std::uint64_t>(options.verify_drafts()) + 1u;
            const std::uint64_t vdim =
                static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_v;
            const std::uint64_t qkdim =
                static_cast<std::uint64_t>(pool.num_v_heads) * pool.head_k;
            state.compact_delta_layer_stride = log_rows * vdim;
            state.compact_k_layer_stride = log_rows * qkdim;
            state.compact_a_layer_stride = log_rows * pool.num_v_heads;
            const std::size_t delta_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
                state.compact_delta_layer_stride * sizeof(float);
            const std::size_t k_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
                state.compact_k_layer_stride * sizeof(float);
            const std::size_t a_bytes = static_cast<std::size_t>(pool.num_gdn_states) *
                state.compact_a_layer_stride * sizeof(float);
            auto delta = binding.arena->allocate_aligned(delta_bytes, 256u);
            if (!delta.ok()) return fail_with_sequence(delta.status());
            state.compact_delta = static_cast<float*>(delta.release().data());
            auto kb = binding.arena->allocate_aligned(k_bytes, 256u);
            if (!kb.ok()) return fail_with_sequence(kb.status());
            state.compact_k = static_cast<float*>(kb.release().data());
            auto ab = binding.arena->allocate_aligned(a_bytes, 256u);
            if (!ab.ok()) return fail_with_sequence(ab.status());
            state.compact_a = static_cast<float*>(ab.release().data());
            auto request = binding.arena->allocate_aligned(
                sizeof(::shelf::runtime::DeviceRequestDescriptor), 256u);
            if (!request.ok()) return fail_with_sequence(request.status());
            state.commit_request =
                static_cast<::shelf::runtime::DeviceRequestDescriptor*>(request.release().data());
            hipError_t perr = hipHostMalloc(
                reinterpret_cast<void**>(&state.commit_request_pinned),
                sizeof(::shelf::runtime::DeviceRequestDescriptor), hipHostMallocDefault);
            if (perr != hipSuccess) {
                return fail_with_sequence(Status::hip_error(
                    "hipHostMalloc mtp rank commit request", hipGetErrorString(perr),
                    __FILE__, __LINE__));
            }
            *state.commit_request_pinned = ::shelf::runtime::DeviceRequestDescriptor{};
            state.commit_request_host.row_begin = 0u;
            state.commit_request_host.row_count = 0u;
            drafter->extra_ranks.push_back(std::move(state));
        }
    }

    drafter->last_tokens.reserve(eff_verify + 1u);
    drafter->initialized = true;
    return drafter;
}

Result<std::unique_ptr<MtpDrafter>> create_mtp_slot(
    const MtpDrafterInput& input, Executor* target, const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena, hipStream_t stream, const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks, TpBatchHook* tp_hook, bool split,
    MtpDraftShared* shared, std::span<const std::unique_ptr<MtpDraftShared>> peer_shared,
    bool allow_coarse_head = false) {
    auto leader = create_mtp_rank(input, target, target_gdn_pool, arena, stream, options,
                                  extra_ranks, tp_hook, shared, split, 0u,
                                  allow_coarse_head);
    if (!leader.ok() || !split) return leader;
    for (size_t i = 0; i < extra_ranks->size(); ++i) {
        const auto& binding = (*extra_ranks)[i];
        auto create_peer = [&]() -> Result<std::unique_ptr<MtpDrafter>> {
            auto scope = gpu::ScopedDevice::create(binding.device);
            if (!scope.ok()) return scope.status();
            auto local = options;
            local.allocate_spec_buffers = false;
            local.local_kv_heads = binding.local_kv_heads;
            return create_mtp_rank(*binding.mtp_input, binding.executor, *binding.pool,
                                   *binding.arena, binding.stream, local, nullptr, tp_hook,
                                   peer_shared.empty() ? nullptr : peer_shared[i].get(),
                                   true, binding.tp_rank, false);
        };
        auto peer = create_peer();
        if (!peer.ok()) {
            (void)mtp_drafter_shutdown(*leader.value(), stream);
            return peer.status();
        }
        auto owner = peer.release();
        leader.value()->peers.push_back({&draft_executor(*owner), owner->sequence.get(),
                                         binding.stream, binding.device, std::move(owner)});
    }
    if (mtp_multi_rank_async_enabled() && shared == nullptr && !leader.value()->peers.empty()) {
        std::vector<int> all_devices;
        std::vector<int> peer_devices;
        all_devices.reserve(1u + leader.value()->peers.size());
        peer_devices.reserve(leader.value()->peers.size());
        all_devices.push_back(leader.value()->target_device);
        for (const MtpDraftPeer& peer : leader.value()->peers) {
            all_devices.push_back(peer.device);
            peer_devices.push_back(peer.device);
        }
        if (leader.value()->sharded_head.enabled) {
            Status sync_st = init_sharded_argmax_sync(
                leader.value()->sharded_argmax_sync, all_devices);
            if (!sync_st.ok()) {
                (void)mtp_drafter_shutdown(*leader.value(), stream);
                return sync_st;
            }
        }
        leader.value()->rank_workers.reset(new MtpRankWorkerPool(std::move(peer_devices)));
        Status started = leader.value()->rank_workers->start();
        if (!started.ok()) {
            (void)mtp_drafter_shutdown(*leader.value(), stream);
            return started;
        }
    }
    return leader;
}

}

Result<std::unique_ptr<MtpDrafter>> create_mtp_drafter(
    const MtpDrafterInput& input, Executor* target, const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena, hipStream_t stream, const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks, TpBatchHook* tp_hook,
    MtpDraftShared* shared_draft) {
    auto split = split_draft_ranks(target, extra_ranks, tp_hook);
    if (!split.ok()) return split.status();
    return create_mtp_slot(input, target, target_gdn_pool, arena, stream, options,
                           extra_ranks, tp_hook, split.value(), shared_draft, {},
                           !split.value() && shared_draft == nullptr);
}

Status mtp_drafter_shutdown(MtpDrafter& drafter, hipStream_t stream) noexcept {
    if (drafter.target_device < 0 && !drafter.sequence) return Status::make_ok();
    auto scope = gpu::ScopedDevice::create(drafter.target_device);
    if (!scope.ok()) return scope.status();
    Status first_error = Status::make_ok();
    drafter.rank_workers.reset();
    for (auto& peer : drafter.peers) {
        Status st = mtp_drafter_shutdown(*peer.owner, peer.stream);
        if (first_error.ok() && !st.ok()) first_error = st;
    }
    drafter.peers.clear();
    if (drafter.sequence != nullptr) {
        Status st = state::release_paged_sequence_state(*drafter.sequence,
                                                        stream);
        if (first_error.ok() && !st.ok()) first_error = st;
        drafter.sequence.reset();
    }
    Status st = shutdown_gdn_spec_history(drafter.gdn_history);
    if (first_error.ok() && !st.ok()) first_error = st;
    if (drafter.shared_draft == nullptr) {
        st = executor_shutdown(drafter.executor);
        if (first_error.ok() && !st.ok()) first_error = st;
        drafter.kv_pool.reset();
        drafter.gdn_pool.reset();
        drafter.slot_pool.reset();
    }
    drafter.shared_draft = nullptr;
    drafter.hidden_cache = gpu::Tensor{};
    drafter.compact_delta = nullptr;
    drafter.compact_k = nullptr;
    drafter.compact_a = nullptr;
    drafter.commit_request = nullptr;
    if (drafter.commit_request_pinned != nullptr) {
        (void)hipHostFree(drafter.commit_request_pinned);
        drafter.commit_request_pinned = nullptr;
    }
    if (drafter.proposals_pinned != nullptr) {
        (void)hipHostFree(drafter.proposals_pinned);
        drafter.proposals_pinned = nullptr;
        drafter.proposals_pinned_device = nullptr;
    }
    free_sharded_argmax_sync(drafter.sharded_argmax_sync);
    free_pinned_mask_staging(drafter.mask_staging_pinned, drafter.mask_staging_bytes);
    free_pinned_ring_staging(drafter.ring_staging_pinned, drafter.ring_staging_bytes);
    drafter.draft_proposals_device = nullptr;
    drafter.draft_step_tokens_device = nullptr;
    drafter.spec_pools = {};
    drafter.spec_state = {};
    for (auto& rank : drafter.extra_ranks) {
        if (rank.commit_request_pinned != nullptr) {
            (void)hipHostFree(rank.commit_request_pinned);
            rank.commit_request_pinned = nullptr;
        }
    }
    drafter.extra_ranks.clear();
    drafter.initialized = false;
    return first_error;
}

Status mtp_drafter_reset_sequence(MtpDrafter& drafter, hipStream_t stream) noexcept {
    if (!drafter.initialized) {
        return Status::invalid_state("mtp reset: drafter is not initialized", __FILE__,
                                     __LINE__);
    }
    auto reset_one = [](MtpDrafter& target, hipStream_t target_stream) -> Status {
        if (target.sequence != nullptr) {
            Status st = state::release_paged_sequence_state(*target.sequence, target_stream);
            if (!st.ok()) return st;
            target.sequence.reset();
        }
        auto sequence = state::create_paged_sequence_state(
            draft_slot_pool(target), draft_gdn_pool(target), draft_kv_pool(target),
            target.max_seq_len, target_stream, target.ring_pages,
            draft_sink_pages(target.sink_tokens, draft_kv_pool(target).page_tokens(),
                             target.ring_pages, draft_kv_pool(target).dtype()));
        if (!sequence.ok()) return sequence.status();
        target.sequence =
            std::make_unique<state::PagedSequenceState>(sequence.release());
        target.last_tokens.clear();
        target.last_position = 0u;
        target.last_hidden_offset = 0u;
        target.kv_valid_from = 0u;
        target.sink_valid = true;
        target.needs_block_align = false;
        target.sample_index = 0u;
        target.timing = MtpTiming{};
        return Status::make_ok();
    };
    Status st = reset_one(drafter, stream);
    if (!st.ok()) return st;
    for (MtpDraftPeer& peer : drafter.peers) {
        if (peer.owner == nullptr) continue;
        auto scope = shelf::gpu::ScopedDevice::create(peer.device);
        if (!scope.ok()) return scope.status();
        st = reset_one(*peer.owner, peer.stream);
        peer.sequence = peer.owner->sequence.get();
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status mtp_seed_drafter_after_restore(MtpDrafter& drafter,
                                      int32_t next_token,
                                      uint32_t start_position,
                                      hipStream_t stream) {
    if (!drafter.initialized || drafter.sequence == nullptr) {
        return Status::invalid_state("mtp seed: drafter is not initialized", __FILE__, __LINE__);
    }
    if (start_position > 0u && drafter.sequence->position + 1u == start_position) {
        std::vector<int32_t> seed_token{next_token};
        Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, 1u, stream);
        if (!copy.ok()) return copy;
        auto seeded = run_mtp_forward(drafter, seed_token, start_position - 1u, false, stream);
        if (!seeded.ok()) return seeded.status();
    }
    if (drafter.sequence->position != start_position) {
        return Status::invalid_state(
            ("mtp_spec_prefill: drafter position is not the start (" +
             std::to_string(drafter.sequence->position) + " != " +
             std::to_string(start_position) + ")").c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<MtpDraftSnapshot> mtp_save_draft_snapshot_at_boundary(
    MtpDrafter& drafter,
    uint32_t boundary,
    uint32_t kv_valid_from,
    bool sink_valid,
    bool needs_block_align,
    uint64_t sample_index,
    hipStream_t stream) {
    if (!drafter.initialized || drafter.sequence == nullptr) {
        return Status::invalid_state("mtp boundary snapshot: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (boundary == 0u || drafter.ring_pages == 0u) {
        return Status::invalid_argument("mtp boundary snapshot: invalid boundary or ring",
                                        __FILE__, __LINE__);
    }
    if (needs_block_align) {
        return Status::out_of_range("mtp boundary snapshot: drafter has kv gap",
                                    __FILE__, __LINE__);
    }
    const state::PagedKVPool& pool = draft_kv_pool(drafter);
    const uint32_t page_tokens = pool.page_tokens();
    if (page_tokens == 0u) {
        return Status::invalid_state("mtp boundary snapshot: page_tokens is zero",
                                     __FILE__, __LINE__);
    }
    const uint32_t pinned_pages =
        draft_sink_pages(drafter.sink_tokens, page_tokens, drafter.ring_pages, pool.dtype());
    const uint32_t rolling_pages = drafter.ring_pages - pinned_pages;
    const bool wraps = drafter.ring_pages <
        ::shelf::runtime::kv_pages_for_context(drafter.max_seq_len, page_tokens);
    auto save_all_rings = [&](MtpDraftSnapshot& snapshot) -> Status {
        snapshot.ring_k.resize(1u + drafter.peers.size());
        snapshot.ring_v.resize(1u + drafter.peers.size());
        {
            auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
            if (!scope.ok()) return scope.status();
            Status st = save_mtp_ring(drafter, snapshot.ring_k[0], snapshot.ring_v[0], stream);
            if (!st.ok()) return st;
        }
        for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
            const MtpDraftPeer& peer = drafter.peers[r];
            if (peer.owner == nullptr) {
                return Status::invalid_state("mtp boundary snapshot peer is incomplete",
                                             __FILE__, __LINE__);
            }
            auto scope = shelf::gpu::ScopedDevice::create(peer.device);
            if (!scope.ok()) return scope.status();
            Status st = save_mtp_ring(*peer.owner, snapshot.ring_k[r + 1u],
                                      snapshot.ring_v[r + 1u], peer.stream);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    };
    if (drafter.last_position >= boundary) {
        if (drafter.sequence->position < boundary) {
            return Status::out_of_range("mtp boundary snapshot: incomplete ring",
                                        __FILE__, __LINE__);
        }
        if (wraps && rolling_pages != 0u && drafter.window_tokens != 0u) {
            const uint32_t first_token = boundary + 1u > drafter.window_tokens
                ? boundary + 1u - drafter.window_tokens
                : 0u;
            const uint32_t first_valid =
                (first_token / kDraftWindowBlockTokens) * kDraftWindowBlockTokens;
            const uint32_t first_page = std::max(pinned_pages, first_valid / page_tokens);
            const uint32_t max_pos = std::max(
                drafter.sequence->position,
                drafter.last_position + static_cast<uint32_t>(drafter.last_tokens.size()));
            const uint32_t max_page = max_pos > 0u ? (max_pos - 1u) / page_tokens : 0u;
            if (max_page >= first_page + rolling_pages) {
                return Status::out_of_range("mtp boundary snapshot ring overwritten",
                                            __FILE__, __LINE__);
            }
        }
        MtpDraftSnapshot snapshot;
        snapshot.prefix_position = boundary;
        snapshot.mtp_position = boundary;
        snapshot.kv_valid_from = kv_valid_from;
        snapshot.sink_valid = sink_valid;
        snapshot.needs_block_align = false;
        snapshot.last_position = boundary;
        snapshot.sample_index = sample_index;
        Status st = save_all_rings(snapshot);
        if (!st.ok()) return st;
        return snapshot;
    }
    const uint32_t covered_end =
        drafter.last_position + static_cast<uint32_t>(drafter.last_tokens.size());
    if (boundary <= covered_end && drafter.sequence->position >= drafter.last_position) {
        const uint32_t advance = (boundary - 1u) - drafter.last_position;
        if (drafter.hidden_cache.ndim() == 0u || advance >= drafter.hidden_cache.dim(0)) {
            return Status::out_of_range("mtp boundary snapshot hidden out of range",
                                        __FILE__, __LINE__);
        }
        if (drafter.sequence->position > drafter.last_position) {
            const uint32_t required_rewind = spec_pages_for_tokens(
                drafter.last_position, page_tokens);
            Status rewind = rewind_sequences(drafter, drafter.last_position,
                                             required_rewind, stream);
            if (!rewind.ok()) return rewind;
        }
        if (advance > 0u) {
            Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, advance, stream);
            if (!copy.ok()) return copy;
            std::vector<int32_t> step_tokens(
                drafter.last_tokens.begin() + 1,
                drafter.last_tokens.begin() + static_cast<std::ptrdiff_t>(advance + 1u));
            auto fwd = run_mtp_forward(drafter, step_tokens, drafter.last_position, false, stream);
            if (!fwd.ok()) return fwd.status();
        }
        MtpDraftSnapshot snapshot;
        snapshot.prefix_position = boundary;
        snapshot.mtp_position = boundary - 1u;
        snapshot.kv_valid_from = kv_valid_from;
        snapshot.sink_valid = sink_valid;
        snapshot.needs_block_align = false;
        snapshot.last_position = boundary - 1u;
        snapshot.sample_index = sample_index;
        snapshot.last_tokens.assign(1u, drafter.last_tokens[advance]);
        const std::size_t row_bytes = drafter.hidden_width * sizeof(bf16_t);
        snapshot.hidden.resize(row_bytes);
        {
            auto scope = shelf::gpu::ScopedDevice::create(drafter.target_device);
            if (!scope.ok()) return scope.status();
            const uint8_t* src = static_cast<const uint8_t*>(drafter.hidden_cache.data<void>()) +
                static_cast<std::size_t>(advance) * row_bytes;
            hipError_t copy = hipMemcpyAsync(snapshot.hidden.data(), src, row_bytes,
                                             hipMemcpyDeviceToHost, stream);
            if (copy == hipSuccess) copy = hipStreamSynchronize(stream);
            if (copy != hipSuccess) {
                return Status::hip_error("mtp boundary snapshot hidden", hipGetErrorString(copy),
                                         __FILE__, __LINE__);
            }
        }
        Status st = save_all_rings(snapshot);
        if (!st.ok()) return st;
        return snapshot;
    }
    return Status::out_of_range("mtp boundary snapshot unavailable", __FILE__, __LINE__);
}

uint32_t mtp_prefill_chunk_end(uint32_t begin, uint32_t prompt_count, uint32_t chunk_limit,
                               uint32_t tail_position, uint32_t junction_position,
                               uint32_t hint_position) noexcept {
    uint32_t end = begin + std::min(prompt_count - begin, chunk_limit);
    if (tail_position > begin) end = std::min(end, tail_position);
    if (junction_position > begin) end = std::min(end, junction_position);
    if (hint_position > begin) end = std::min(end, hint_position);
    return end;
}

static Result<int32_t> sample_target_token(
    MtpDrafter& drafter, const BatchExecutionOutput& output, hipStream_t stream) {
    namespace smp = gpu_mcu::sampling;
    if (drafter.constrained_sampling == nullptr) {
        return copy_sampled_token(output.sampled_tokens, stream);
    }
    auto state = *drafter.constrained_sampling;
    if (output.logits.ndim() != 2 || output.logits.dim(0) != 1u ||
        output.logits.dim(1) < state.vocab_size || output.logits.data<float>() == nullptr) {
        return Status::invalid_state("MCU host sampling requires full logits", __FILE__, __LINE__);
    }
    std::vector<float> logits(state.vocab_size);
    if (hipMemcpyAsync(logits.data(), output.logits.data<float>(), logits.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("MCU host sampling", "logits copy failed", __FILE__, __LINE__);
    }
    std::vector<int32_t> ring(state.layout.history_ring_len, -1);
    std::vector<uint32_t> bits((state.vocab_size + 31u) / 32u, 0u);
    state.history_ring = ring.data();
    state.history_ring_len = static_cast<uint32_t>(ring.size());
    state.presence_bitset = bits.data();
    state.presence_bitset_words = static_cast<uint32_t>(bits.size());
    for (uint32_t i = 0; i < drafter.presence_token_count; ++i) {
        const auto tok = drafter.presence_tokens[i];
        smp::in_wgp_history_ring_push(state.history_ring, state.history_ring_len,
                                      state.history_total_steps, tok);
        smp::presence_bitset_set(state.presence_bitset, state.presence_bitset_words, state.vocab_size, tok);
    }
    std::vector<smp::InWgpDryEntry> penalties(ring.size());
    uint32_t count = 0;
    if (!smp::dry_build_penalty_table_host(ring.data(), state.history_ring_len, state.history_total_steps,
            nullptr, 0u, state.dry, penalties.data(), state.history_ring_len, count)) {
        return Status::unsupported("invalid host DRY window", __FILE__, __LINE__);
    }
    float best = -INFINITY;
    int32_t token = -1;
    uint32_t next_state = state.dfa_current_state;
    for (uint32_t i = 0; i < state.vocab_size; ++i) {
        uint32_t next;
        bool presence_hit, dry_hit;
        const float score = smp::in_wgp_score_candidate(
            static_cast<int32_t>(i), logits[i], state, state.dfa_current_state, nullptr, 0u,
            penalties.data(), count, next, presence_hit, dry_hit);
        if (score > best) {
            best = score;
            token = static_cast<int32_t>(i);
            next_state = next;
        }
    }
    if (token < 0) {
        return Status::unsupported("host sampling found no valid token", __FILE__, __LINE__);
    }
    drafter.constrained_sampling->dfa_current_state = next_state;
    ++drafter.host_sampling_steps;
    return token;
}

Result<MtpPrefillOutput> mtp_spec_prefill(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    const int32_t* prompt_tokens,
    uint32_t prompt_count,
    const SamplingConfig& sampling,
    const MtpPrefillProgress* progress,
    const MtpPrefillBoundary* boundary,
    uint32_t start_position,
    uint32_t tail_position,
    uint32_t junction_position) {

    if (!drafter.initialized) {
        return Status::invalid_state("mtp_spec_prefill: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (prompt_tokens == nullptr || prompt_count == 0u) {
        return Status::invalid_argument("mtp_spec_prefill: empty prompt", __FILE__,
                                        __LINE__);
    }
    if (prompt_count >= drafter.max_seq_len) {
        return Status::out_of_range("mtp_spec_prefill: prompt leaves no room", __FILE__,
                                    __LINE__);
    }
    if (start_position >= prompt_count) {
        return Status::invalid_argument("mtp_spec_prefill: empty suffix", __FILE__,
                                        __LINE__);
    }
    if (target_sequence.position != start_position) {
        return Status::invalid_state("mtp_spec_prefill: target position is not the start",
                                     __FILE__, __LINE__);
    }
    if (start_position == 0u && drafter.sequence->position != 0u) {
        return Status::invalid_state("mtp_spec_prefill: drafter sequence is not empty",
                                     __FILE__, __LINE__);
    }

    const hipStream_t stream = drafter.target_stream;
    Status seeded = mtp_seed_drafter_after_restore(
        drafter, prompt_tokens[start_position], start_position, stream);
    if (!seeded.ok()) return seeded;
    const uint32_t chunk_limit =
        target.config.max_batch_rows != 0u ? target.config.max_batch_rows : prompt_count;
    drafter.sampling = sampling;
    drafter.presence_tokens = nullptr;
    drafter.presence_token_count = 0u;
    int32_t pending = -1;
    std::vector<int32_t> chunk_tokens;
    const auto prefill_started = std::chrono::steady_clock::now();
    auto report_progress = [&](uint32_t processed_tokens) {
        if (progress == nullptr || progress->report == nullptr) return;
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - prefill_started)
                                      .count();
        progress->report(progress->context, processed_tokens, elapsed_ms);
    };
    auto save_boundary = [&](uint32_t position) -> Status {
        if (boundary == nullptr || boundary->save == nullptr) return Status::make_ok();
        return boundary->save(boundary->context, position, stream);
    };

    std::optional<PlePrefetchWorker> ple_worker;
    std::vector<bf16_t> ple_buf;
    bool ple_used = false;
    const uint32_t ple_ranks = drafter.tp_hook != nullptr
        ? drafter.tp_hook->on_prefix_rank_count()
        : 1u;
    if (ple_prefetch_enabled() && target.external_input_stateless && target.external_prefix_restore) {
        ple_worker.emplace(target.external_input_stateless);
    }
    auto chunk_end_for = [&](uint32_t pos) -> uint32_t {
        return mtp_prefill_chunk_end(pos, prompt_count, chunk_limit, tail_position, junction_position);
    };

    for (uint32_t begin = start_position; begin < prompt_count;) {
        if (progress != nullptr && progress->should_stop != nullptr &&
            progress->should_stop(progress->stop_context)) {
            return Status::invalid_state("mtp prefill cancelled", __FILE__, __LINE__);
        }
        const uint32_t end = chunk_end_for(begin);
        const uint32_t rows = end - begin;
        const bool final_chunk = end == prompt_count;
        chunk_tokens.assign(prompt_tokens + begin, prompt_tokens + end);

        std::vector<ExecuteBatchOptions> per_rank_options;
        const std::vector<ExecuteBatchOptions>* options_ptr = nullptr;
        if (ple_worker.has_value()) {
            const std::vector<PlePrefetchKey> cur_keys{PlePrefetchKey{0u, begin, end}};
            Status ple_err = Status::make_ok();
            const bool taken = ple_worker->try_take(cur_keys, ple_buf, ple_err);
            if (!ple_err.ok()) return ple_err;
            if (end < prompt_count) {
                const uint32_t next_end = chunk_end_for(end);
                ple_worker->submit(
                    {PlePrefetchKey{0u, end, next_end}},
                    {PlePrefetchWorker::make_item(prompt_tokens, end, next_end, target.external_input_history_tokens)});
            }
            if (taken) {
                if (ple_buf.size() != static_cast<std::size_t>(rows) * target.model.geometry.hidden_size)
                    return Status::invalid_state("invalid PLE prefetch width", __FILE__, __LINE__);
                per_rank_options.resize(std::max(1u, ple_ranks));
                for (auto& opt : per_rank_options) {
                    opt.prepared_external_input = ple_buf.data();
                    opt.prepared_external_input_rows = rows;
                }
                options_ptr = &per_rank_options;
                ple_used = true;
            }
        }
        auto target_output = run_target(
            drafter, target, target_sequence, chunk_tokens, begin, final_chunk,
            final_chunk, 1u, ::shelf::runtime::ExecutionClass::PREFILL, false, sampling,
            drafter.sample_index, options_ptr, stream);
        if (!target_output.ok()) return target_output.status();
        if (final_chunk) {
            auto sampled = sample_target_token(drafter, target_output.value(), stream);
            if (!sampled.ok()) return sampled.status();
            pending = sampled.value();
            drafter.sample_index += 1u;
        }
        const bool before_suffix = !final_chunk && boundary != nullptr &&
            boundary->save_before_suffix != nullptr && boundary->save_before_suffix(boundary->context, end);
        const uint32_t warmup_count = !final_chunk && boundary != nullptr && boundary->save != nullptr
            ? end + 1u : prompt_count;
        const uint32_t build_end = final_chunk || before_suffix ? end - 1u : end;
        Status warmed = mtp_warmup_draft_from_hidden(
            drafter, target.normed_token_hidden, 0u, prompt_tokens, begin, build_end,
            before_suffix ? end : warmup_count, stream);
        if (!warmed.ok()) return warmed;
        if (final_chunk || before_suffix) {
            const uint32_t last_row = end - 1u;
            Status cache = cache_target_hidden(drafter, target, last_row - begin, 1u, 0u,
                                               stream);
            if (!cache.ok()) return cache;
            drafter.last_tokens.assign(1u, prompt_tokens[last_row]);
            drafter.last_position = last_row;
            drafter.last_hidden_offset = 0u;
        }
        Status saved = save_boundary(end);
        if (!saved.ok()) return saved;
        if (before_suffix) {
            warmed = mtp_warmup_draft_from_hidden(
                drafter, target.normed_token_hidden, rows - 1u, prompt_tokens, end - 1u,
                end, warmup_count, stream);
            if (!warmed.ok()) return warmed;
        }
        report_progress(end);
        begin = end;
    }

    if (ple_used) {
        const std::span<const int32_t> full_tokens(prompt_tokens, prompt_count);
        Status restored = Status::make_ok();
        if (drafter.tp_hook != nullptr) {
            restored = drafter.tp_hook->on_prefix_restored(target_sequence, full_tokens);
        } else if (target.external_prefix_restore) {
            restored = target.external_prefix_restore(target_sequence.slot, full_tokens);
        }
        if (!restored.ok()) return restored;
    }

    MtpPrefillOutput output;
    output.pending_token = pending;
    return output;
}

namespace {

Result<MtpIterationOutput> mtp_decode_only(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    hipStream_t stream, bool ignore_eos = false) {
    (void)remaining_tokens;
    const uint32_t position = sequence.position;
    std::vector<int32_t> tokens{pending_token};
    auto executed = run_target(
        drafter, target, sequence, tokens, position, true, true, 1u,
        ::shelf::runtime::ExecutionClass::DECODE, false, drafter.sampling,
        drafter.sample_index, nullptr, stream);
    if (!executed.ok()) return executed.status();
    drafter.sample_index += 1u;
    auto sampled = sample_target_token(drafter, executed.value(), stream);
    if (!sampled.ok()) return sampled.status();
    Status cache = cache_target_hidden(drafter, target, 0u, 1u, 0u, stream);
    if (!cache.ok()) return cache;
    drafter.last_tokens.assign(1u, pending_token);
    drafter.last_position = position;
    drafter.last_hidden_offset = 0u;
    MtpIterationOutput output;
    output.emitted[0] = sampled.value();
    output.emitted_count = 1u;
    output.pending_token = sampled.value();
    output.finished = !ignore_eos && shelf::scheduling::is_stop_token(target.config.stop_tokens,
                                                 sampled.value());
    return output;
}

Result<MtpIterationOutput> mtp_verify_serial(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    const MtpDraftResult& plan,
    hipStream_t stream, int32_t stop_after_token) {
    const uint32_t drafts = plan.drafts;
    std::vector<int32_t> verify_tokens(drafts + 1u);
    verify_tokens[0] = pending_token;
    for (uint32_t i = 0u; i < drafts; ++i) verify_tokens[i + 1u] = plan.proposals[i];

    MtpIterationOutput output;
    output.pending_token = pending_token;
    uint32_t accepted = 0u;
    uint32_t emitted = 0u;
    uint32_t committed = 0u;
    int32_t pending = pending_token;
    bool finished = false;
    std::vector<int32_t> serial_presence;
    const int32_t* saved_presence_tokens = drafter.presence_tokens;
    const uint32_t saved_presence_count = drafter.presence_token_count;
    const bool track_serial_presence = drafter.sampling.presence_penalty != 0.0f;
    if (track_serial_presence && saved_presence_tokens != nullptr && saved_presence_count > 0u) {
        serial_presence.assign(saved_presence_tokens,
                               saved_presence_tokens + saved_presence_count);
    }
    auto restore_presence = [&]() noexcept {
        drafter.presence_tokens = saved_presence_tokens;
        drafter.presence_token_count = saved_presence_count;
    };
    for (uint32_t i = 0u; i <= drafts; ++i) {
        if (track_serial_presence) {
            drafter.presence_tokens = serial_presence.data();
            drafter.presence_token_count = static_cast<uint32_t>(serial_presence.size());
        }
        std::vector<int32_t> row{verify_tokens[i]};
        auto step = run_target(
            drafter, target, sequence, row, plan.position + i, true, true, 1u,
            ::shelf::runtime::ExecutionClass::DECODE, false, drafter.sampling,
            drafter.sample_index + i, nullptr, stream, plan.coupled);
        if (!step.ok()) {
            restore_presence();
            return step.status();
        }
        Status cache = cache_target_hidden(drafter, target, 0u, 1u, i, stream);
        if (!cache.ok()) {
            restore_presence();
            return cache;
        }
        auto sampled = copy_sampled_token(step.value().sampled_tokens, stream);
        if (!sampled.ok()) {
            restore_presence();
            return sampled.status();
        }
        log_top2(step.value().logits, 0u, "safe", plan.position + i, 0u);
        committed = i + 1u;
        bool keep_verifying = false;
        if (i == drafts) {
            accepted = drafts;
            output.emitted[emitted++] = sampled.value();
            pending = sampled.value();
        } else if (spec_accept_serial_draft(sampled.value(), plan.proposals[i], stop_after_token)) {
            accepted = i + 1u;
            output.emitted[emitted++] = plan.proposals[i];
            pending = plan.proposals[i];
            keep_verifying = true;
        } else {
            output.emitted[emitted++] = sampled.value();
            pending = sampled.value();
        }
        if (track_serial_presence) {
            serial_presence.push_back(output.emitted[emitted - 1u]);
        }
        finished = shelf::scheduling::is_stop_token(target.config.stop_tokens,
                                              output.emitted[emitted - 1u]);
        if (!keep_verifying || finished || emitted >= remaining_tokens) break;
    }
    restore_presence();
    output.emitted_count = emitted;
    output.num_accepted = accepted;
    output.pending_token = pending;
    output.finished = finished;
    drafter.sample_index += committed;
    drafter.last_tokens.assign(verify_tokens.begin(), verify_tokens.begin() + committed);
    drafter.last_position = plan.position;
    drafter.last_hidden_offset = 0u;
    sequence.position = plan.position + committed;
    return output;
}

Result<MtpIterationOutput> accept_verified(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& sequence,
    uint32_t position,
    const int32_t* proposals,
    uint32_t drafts,
    const std::vector<int32_t>& verify_tokens,
    const int32_t* sampled,
    uint32_t remaining_tokens,
    std::vector<MtpGdnRankState>& request_ranks,
    const std::vector<MtpGdnRankState>& log_ranks,
    uint32_t row_base,
    hipStream_t stream, bool ignore_eos = false, int32_t stop_after_token = -1) {
    const auto stop_tokens = ignore_eos ? shelf::scheduling::StopTokens{} : target.config.stop_tokens;
    SpecVerifyResult accepted_result;
    Status accepted = spec_greedy_accept(proposals, drafts, sampled, true, accepted_result);
    if (!accepted.ok()) return accepted;
    spec_truncate_after_token(accepted_result, stop_after_token);
    // Cut at the first stop token before the state commit, so rows past it are not committed.
    const bool stopped = spec_bound_result(accepted_result, remaining_tokens,
        stop_tokens);
    const uint32_t accepted_drafts = accepted_result.num_accepted_drafts;
    MtpIterationOutput output;
    output.finished = stopped;
    output.num_accepted = accepted_drafts;
    output.emitted_count = std::min(
        static_cast<uint32_t>(accepted_result.emitted_tokens.size()), remaining_tokens);
    for (uint32_t i = 0u; i < output.emitted_count; ++i) {
        output.emitted[i] = accepted_result.emitted_tokens[i];
    }
    output.pending_token = accepted_result.correction_valid
        ? accepted_result.correction_token
        : accepted_result.bonus_token;

    const uint32_t page_tokens = sequence.kv_pool()->page_tokens();
    if (page_tokens == 0u) {
        return Status::invalid_state("mtp accept: page_tokens is zero", __FILE__, __LINE__);
    }
    const uint32_t committed = accepted_drafts + 1u;
    const auto restore_started = std::chrono::steady_clock::now();
    bool mcu_commit_all_done = false;
    bool mcu_hidden_copied = false;
    std::size_t submitted = 0u;
    const bool mcu_commit_eligible =
        !request_ranks.empty() &&
        drafter.hidden_cache.ndim() != 0u &&
        committed <= drafter.hidden_cache.dim(0) &&
        target.normed_token_hidden.data<void>() != nullptr &&
        std::all_of(request_ranks.begin(), request_ranks.end(), [](const MtpGdnRankState& rs) {
            return rs.target != nullptr && rs.target->custom_decode_cache != nullptr &&
                   rs.target->config.custom_decode.submit_mcu_mtp_commit != nullptr &&
                   rs.target->config.custom_decode.wait_mcu_mtp_commit != nullptr;
        });
    if (mcu_commit_eligible) {
        std::vector<uint32_t> epochs(request_ranks.size(), 0u);
        std::vector<bool> rank_copied_hidden(request_ranks.size(), false);
        bool all_peers_covered = true;
        Status submit_status = Status::make_ok();
        const std::size_t row_bytes = drafter.hidden_width * sizeof(bf16_t);
        for (std::size_t ri = 0u; ri < request_ranks.size(); ++ri) {
            const MtpGdnRankState& state = request_ranks[ri];
            const MtpGdnRankState& lstate = log_ranks[ri];
            ::shelf::runtime::ExecutorConfig::McuMtpCommitRequest creq{};
            creq.partial_accept = (accepted_drafts < drafts);
            creq.slot = sequence.slot;
            creq.gdn_conv_row = row_base + accepted_drafts;
            creq.qsa_row = row_base + accepted_drafts + 1u;
            creq.committed = committed;
            creq.row_begin = row_base;
            creq.request_handle = sequence.request_handle();
            creq.stream = state.stream;
            if (state.pool != nullptr && state.pool->num_gdn_states() > 0u) {
                const auto gview = state.pool->device_view();
                creq.has_gdn = true;
                creq.gdn_key_heads = state.gdn_key_heads;
                creq.gdn_num_v_heads = gview.num_v_heads;
                creq.gdn_head_k = gview.head_k;
                creq.gdn_head_v = gview.head_v;
                creq.gdn_num_states = gview.num_gdn_states;
                creq.gdn_max_sequences = gview.max_sequences;
                creq.gdn_conv_base = gview.conv_base;
                if (lstate.history.initialized && lstate.history.conv.ndim() >= 2u &&
                    creq.gdn_conv_row < lstate.history.rows) {
                    creq.gdn_hist_conv_base = lstate.history.conv.data<bf16_t>();
                    creq.gdn_hist_row_stride = static_cast<uint64_t>(lstate.history.conv.dim(1));
                }
                creq.gdn_conv_slot_stride = gview.conv_slot_stride;
                creq.gdn_recurrent_base = gview.recurrent_base;
                creq.gdn_recurrent_slot_stride = gview.recurrent_slot_stride;
                creq.gdn_recurrent_layer_stride = gview.recurrent_layer_stride;
                creq.gdn_compact_delta = lstate.compact_delta;
                creq.gdn_compact_k = lstate.compact_k;
                creq.gdn_compact_a = lstate.compact_a;
                creq.gdn_compact_delta_layer_stride = lstate.compact_delta_layer_stride;
                creq.gdn_compact_k_layer_stride = lstate.compact_k_layer_stride;
                creq.gdn_compact_a_layer_stride = lstate.compact_a_layer_stride;
            }
            if (lstate.spec_pools.qsa != nullptr &&
                lstate.spec_state.qsa.partial != nullptr &&
                lstate.spec_state.qsa.counts != nullptr &&
                lstate.spec_state.qsa.partial_state_stride != 0u &&
                lstate.spec_state.qsa.count_state_stride != 0u &&
                creq.qsa_row < lstate.spec_state.qsa.rows) {
                const auto qview = lstate.spec_pools.qsa->device_view();
                if (sequence.slot < qview.max_sequences) {
                    creq.qsa_partial_base = reinterpret_cast<uint16_t*>(qview.partial_base);
                    creq.qsa_hist_partial =
                        reinterpret_cast<const uint16_t*>(lstate.spec_state.qsa.partial);
                    creq.qsa_pool_count_base = qview.pool_count_base;
                    creq.qsa_partial_count_base = qview.partial_count_base;
                    creq.qsa_hist_counts = lstate.spec_state.qsa.counts;
                    creq.qsa_partial_slot_stride = qview.partial_slot_stride;
                    creq.qsa_partial_layer_stride = qview.partial_layer_stride;
                    creq.qsa_hist_partial_state_stride = lstate.spec_state.qsa.partial_state_stride;
                    creq.qsa_count_slot_stride = qview.count_slot_stride;
                    creq.qsa_count_layer_stride = qview.count_layer_stride;
                    creq.qsa_hist_count_state_stride = lstate.spec_state.qsa.count_state_stride;
                    creq.qsa_num_states = qview.num_qsa_states;
                    creq.qsa_partial_elems = qview.compress_ratio * qview.head_dim;
                }
            }
            if (lstate.spec_pools.ple != nullptr &&
                lstate.spec_state.ple.store != nullptr &&
                lstate.spec_state.ple.state_stride != 0u &&
                creq.qsa_row < lstate.spec_state.ple.rows) {
                const auto pview = lstate.spec_pools.ple->device_view();
                if (sequence.slot < pview.max_sequences) {
                    creq.ple_base = reinterpret_cast<uint16_t*>(pview.base);
                    creq.ple_hist_store =
                        reinterpret_cast<const uint16_t*>(lstate.spec_state.ple.store);
                    creq.ple_slot_stride = pview.slot_stride;
                    creq.ple_layer_stride = pview.layer_stride;
                    creq.ple_hist_state_stride = lstate.spec_state.ple.state_stride;
                    creq.ple_num_states = lstate.spec_pools.ple->num_ple_states();
                    creq.ple_history_elems =
                        static_cast<uint32_t>(pview.history_stride * ::shelf::kernel::kPleConvHistory);
                }
            }
            if (ri == 0u && committed > 0u) {
                creq.has_copy_hidden = true;
                creq.hidden_src =
                    static_cast<const uint8_t*>(target.normed_token_hidden.data<void>()) +
                    static_cast<std::size_t>(row_base) * row_bytes;
                creq.hidden_dst = static_cast<uint8_t*>(drafter.hidden_cache.data<void>());
                creq.hidden_row_bytes = static_cast<uint32_t>(row_bytes);
                creq.hidden_rows = committed;
                rank_copied_hidden[ri] = true;
            } else if (ri > 0u && committed > 0u &&
                       ri - 1u < drafter.peers.size() &&
                       drafter.peers[ri - 1u].owner != nullptr &&
                       drafter.peers[ri - 1u].owner->hidden_cache.ndim() != 0u &&
                       committed <= drafter.peers[ri - 1u].owner->hidden_cache.dim(0) &&
                       state.target->normed_token_hidden.data<void>() != nullptr) {
                creq.has_copy_hidden = true;
                creq.hidden_src =
                    static_cast<const uint8_t*>(state.target->normed_token_hidden.data<void>()) +
                    static_cast<std::size_t>(row_base) * row_bytes;
                creq.hidden_dst =
                    static_cast<uint8_t*>(drafter.peers[ri - 1u].owner->hidden_cache.data<void>());
                creq.hidden_row_bytes = static_cast<uint32_t>(row_bytes);
                creq.hidden_rows = committed;
                rank_copied_hidden[ri] = true;
            } else if (ri > 0u && ri - 1u < drafter.peers.size() &&
                       drafter.peers[ri - 1u].owner != nullptr &&
                       drafter.peers[ri - 1u].owner->target_executor != nullptr &&
                       drafter.peers[ri - 1u].owner->target_executor->normed_token_hidden.data<void>() != nullptr &&
                       drafter.peers[ri - 1u].owner->hidden_cache.ndim() != 0u &&
                       committed <= drafter.peers[ri - 1u].owner->hidden_cache.dim(0)) {
                all_peers_covered = false;
            }
            if (creq.partial_accept &&
                ((creq.has_gdn && (creq.gdn_hist_conv_base == nullptr ||
                                   creq.gdn_hist_row_stride < creq.gdn_conv_slot_stride)) ||
                 (lstate.spec_pools.qsa != nullptr && creq.qsa_num_states == 0u) ||
                 (lstate.spec_pools.ple != nullptr && creq.ple_num_states == 0u))) {
                break;
            }
            auto sub = state.target->config.custom_decode.submit_mcu_mtp_commit(
                state.target->custom_decode_cache, creq);
            if (!sub.ok()) {
                submit_status = sub.status();
                break;
            }
            if (sub.value() == 0u) break;
            epochs[ri] = sub.value();
            ++submitted;
        }
        for (std::size_t ri = 0u; ri < submitted; ++ri) {
            const Status wait_status =
                request_ranks[ri].target->config.custom_decode.wait_mcu_mtp_commit(
                    request_ranks[ri].target->custom_decode_cache, epochs[ri], 0u);
            if (submit_status.ok() && !wait_status.ok()) submit_status = wait_status;
        }
        if (!submit_status.ok()) return submit_status;
        mcu_commit_all_done = submitted == request_ranks.size();
        mcu_hidden_copied = mcu_commit_all_done && all_peers_covered &&
            drafter.peers.size() + 1u <= request_ranks.size() &&
            std::all_of(rank_copied_hidden.begin(),
                        rank_copied_hidden.begin() +
                            std::min(rank_copied_hidden.size(), drafter.peers.size() + 1u),
                        [](bool v) { return v; });
    }
    const auto restore_done = std::chrono::steady_clock::now();
    if (!mcu_commit_all_done) {
        if (accepted_drafts < drafts) {
            for (std::size_t ri = submitted; ri < request_ranks.size(); ++ri) {
                MtpGdnRankState& state = request_ranks[ri];
                auto scope = shelf::gpu::ScopedDevice::create(state.device);
                if (!scope.ok()) return scope.status();
                if (state.pool != nullptr && state.pool->num_gdn_states() > 0u) {
                    Status conv = restore_gdn_spec_conv(*state.pool, sequence.slot,
                                                        log_ranks[ri].history,
                                                        row_base + accepted_drafts, state.stream);
                    if (!conv.ok()) return conv;
                }
                Status spec_st = restore_rank_spec_state(
                    log_ranks[ri], sequence.slot, row_base + accepted_drafts + 1u);
                if (!spec_st.ok()) return spec_st;
            }
        }
        for (std::size_t ri = submitted; ri < request_ranks.size(); ++ri) {
            MtpGdnRankState& state = request_ranks[ri];
            if (state.pool == nullptr || state.pool->num_gdn_states() == 0u) continue;
            auto scope = shelf::gpu::ScopedDevice::create(state.device);
            if (!scope.ok()) return scope.status();
            ::shelf::runtime::DeviceRequestDescriptor& request =
                state.commit_request_pinned != nullptr
                    ? *state.commit_request_pinned
                    : (ri == 0u ? drafter.commit_request_host
                                : drafter.extra_ranks[ri - 1u].commit_request_host);
            request.request_handle = sequence.request_handle();
            request.row_begin = row_base;
            request.row_count = 0u;
            hipError_t upload = hipMemcpyAsync(state.commit_request, &request,
                                               sizeof(request), hipMemcpyHostToDevice,
                                               state.stream);
            if (upload != hipSuccess) {
                return Status::hip_error("mtp commit request upload",
                                         hipGetErrorString(upload), __FILE__, __LINE__);
            }
            GdnCompactLogDeviceView compact = make_gdn_compact_view(
                log_ranks[ri].compact_delta, log_ranks[ri].compact_k,
                log_ranks[ri].compact_a, log_ranks[ri].compact_delta_layer_stride,
                log_ranks[ri].compact_k_layer_stride, log_ranks[ri].compact_a_layer_stride);
            Status st = commit_gdn_compact_log(
                *state.pool, sequence.slot, compact, state.commit_request, committed,
                state.gdn_key_heads, state.stream, nullptr, 0u, true);
            if (!st.ok()) return st;
        }
    }
    const auto compact_done = std::chrono::steady_clock::now();
    if (!mcu_hidden_copied) {
        Status cache = cache_target_hidden(drafter, target, row_base, committed, 0u, stream);
        if (!cache.ok()) return cache;
    }
    if (accepted_drafts == drafts) {
        drafter.last_tokens = verify_tokens;
        drafter.last_position = position;
        drafter.last_hidden_offset = 0u;
        Status rollback = spec_trim_kv_to_position(sequence, page_tokens, stream);
        if (!rollback.ok()) return rollback;
        drafter.timing.full_accepts += 1u;
    } else {
        sequence.position = position + committed;
        Status rollback = spec_trim_kv_to_position(sequence, page_tokens, stream);
        if (!rollback.ok()) return rollback;
        drafter.last_tokens.assign(verify_tokens.begin(),
                                   verify_tokens.begin() + committed);
        drafter.last_position = position;
        drafter.last_hidden_offset = 0u;
        drafter.timing.partial_accepts += 1u;
        drafter.timing.gdn_restores += 1u;
        drafter.timing.gdn_restore_ms +=
            std::chrono::duration<double, std::milli>(restore_done - restore_started).count();
    }
    drafter.timing.compact_replay_ms +=
        std::chrono::duration<double, std::milli>(compact_done - restore_done).count();

    for (uint32_t i = 0u; i < output.emitted_count; ++i) {
        if (shelf::scheduling::is_stop_token(stop_tokens,
                                       output.emitted[i])) {
            output.emitted_count = i + 1u;
            output.finished = true;
            break;
        }
    }
    if (shelf::scheduling::is_stop_token(stop_tokens,
                                   output.pending_token)) {
        output.finished = true;
    }
    return output;
}

struct MultiRankDraftRankView {
    Executor* executor = nullptr;
    const MtpShardedHeadInfo* sharded_head = nullptr;
    int32_t* step_tokens_dev = nullptr;
    hipStream_t stream = nullptr;
    int device = -1;
    bool wide_hidden = false;
};

struct MultiRankAsyncDraftPlan {
    const MultiRankDraftRankView* ranks = nullptr;
    uint32_t num_ranks = 0u;
    const state::PagedSequenceState* const* const* rank_sequences = nullptr;
    const MtpDrafter* const* mask_drafters = nullptr;
    uint8_t* (*mask_staging_pinned)[2] = nullptr;
    std::size_t* mask_staging_bytes = nullptr;
    uint32_t mask_bytes = 0u;
    uint32_t active_count = 0u;
    uint32_t max_drafts = 0u;
    uint32_t row_bytes = 0u;
    const int32_t* d0_tokens = nullptr;
    uint32_t d0_token_count = 0u;
    const uint32_t* d0_row_counts = nullptr;
    const uint32_t* d0_prefixes = nullptr;
    const uint32_t* d0_src_rows = nullptr;
    const uint32_t* base_positions = nullptr;
    bool d0_force_prefill = false;
    int32_t* proposals_pinned = nullptr;
    int32_t* proposals_pinned_device = nullptr;
    uint32_t proposals_stride = 1u;
    MtpShardedArgmaxSync* sharded_sync = nullptr;
    MtpRankWorkerPool* workers = nullptr;
    uint32_t* draft_forwards = nullptr;
};

Status run_multi_rank_async_draft_pipeline(const MultiRankAsyncDraftPlan& plan) {
    if (plan.num_ranks < 2u || plan.num_ranks > ::shelf::kernel::kMtpMaxShardedRanks ||
        plan.active_count == 0u || plan.active_count > ::shelf::kernel::kMtpBatchOpMaxEntries ||
        plan.max_drafts == 0u || plan.workers == nullptr || plan.proposals_pinned == nullptr) {
        return Status::invalid_argument("mtp multi-rank async draft plan is incomplete",
                                        __FILE__, __LINE__);
    }
    const bool sharded = plan.ranks[0].sharded_head != nullptr && plan.ranks[0].sharded_head->enabled;
    for (uint32_t r = 0u; r < plan.num_ranks; ++r) {
        const MultiRankDraftRankView& rv = plan.ranks[r];
        if (rv.executor == nullptr || rv.step_tokens_dev == nullptr ||
            !rv.executor->config.pipeline_draft_depths) {
            return Status::invalid_state("mtp multi-rank async draft rank state missing",
                                         __FILE__, __LINE__);
        }
        const bool r_sharded = rv.sharded_head != nullptr && rv.sharded_head->enabled;
        if (r_sharded != sharded) {
            return Status::invalid_state("mtp sharded head mismatch across ranks",
                                         __FILE__, __LINE__);
        }
    }
    if (sharded && (plan.sharded_sync == nullptr || plan.sharded_sync->host_buffer == nullptr ||
                    plan.sharded_sync->num_ranks != plan.num_ranks ||
                    plan.proposals_pinned_device == nullptr)) {
        return Status::invalid_state("mtp sharded argmax sync not initialized",
                                     __FILE__, __LINE__);
    }

    auto compute_all_ones = [&](const uint32_t* prefixes, const uint32_t* row_counts) -> bool {
        for (uint32_t b = 0u; b < plan.active_count; ++b) {
            if (!draft_window_mask_is_all_ones(*plan.mask_drafters[b], prefixes[b], row_counts[b])) {
                return false;
            }
        }
        return true;
    };

    const bool d0_all_ones = compute_all_ones(plan.d0_prefixes, plan.d0_row_counts);
    MultiRankDraftGuard guard{};
    guard.num_ranks = plan.num_ranks;
    guard.sync = sharded ? plan.sharded_sync : nullptr;
    for (uint32_t r = 0u; r < plan.num_ranks; ++r) {
        guard.executors[r] = plan.ranks[r].executor;
        guard.streams[r] = plan.ranks[r].stream;
        guard.devices[r] = plan.ranks[r].device;
    }

    auto abort_ranks = [&](const Status& reason) { guard.abort(reason); };
    const uint32_t staging_slots = plan.ranks[0].executor->config.staging_slots();
    std::array<uint32_t, ::shelf::kernel::kMtpBatchOpMaxEntries> depth_row_counts{};
    std::array<uint32_t, ::shelf::kernel::kMtpBatchOpMaxEntries> depth_prefixes{};
    std::array<std::vector<ScheduledRequest>, ::shelf::kernel::kMtpMaxShardedRanks> rank_requests;
    for (uint32_t r = 0u; r < plan.num_ranks; ++r) {
        rank_requests[r].resize(plan.active_count);
    }

    for (uint32_t depth = 0u; depth < plan.max_drafts; ++depth) {
        const uint32_t sslot = depth % staging_slots;
        const bool is_last = (depth + 1u == plan.max_drafts);
        const bool force_prefill = (depth == 0u) ? plan.d0_force_prefill : false;
        const uint32_t token_count = (depth == 0u) ? plan.d0_token_count : plan.active_count;
        const uint32_t* cur_row_counts = nullptr;
        const uint32_t* cur_prefixes = nullptr;
        if (depth == 0u) {
            cur_row_counts = plan.d0_row_counts;
            cur_prefixes = plan.d0_prefixes;
        } else {
            for (uint32_t b = 0u; b < plan.active_count; ++b) {
                depth_row_counts[b] = 1u;
                depth_prefixes[b] = plan.base_positions[b] + depth - 1u;
            }
            cur_row_counts = depth_row_counts.data();
            cur_prefixes = depth_prefixes.data();
        }

        const bool all_ones =
            (depth == 0u) ? d0_all_ones : compute_all_ones(cur_prefixes, cur_row_counts);
        uint8_t* mask_pinned = nullptr;
        std::size_t mask_total_bytes = 0u;
        if (!all_ones && token_count != 0u && plan.mask_bytes != 0u &&
            plan.mask_staging_pinned != nullptr && plan.mask_staging_bytes != nullptr) {
            mask_total_bytes = static_cast<std::size_t>(token_count) * plan.mask_bytes;
            const std::size_t first_bytes = static_cast<std::size_t>(plan.d0_token_count) * plan.mask_bytes;
            const std::size_t later_bytes = static_cast<std::size_t>(plan.active_count) * plan.mask_bytes;
            Status alloc = ensure_pinned_mask_staging(
                *plan.mask_staging_pinned, *plan.mask_staging_bytes, first_bytes + later_bytes);
            if (!alloc.ok()) return alloc;
            mask_pinned = (*plan.mask_staging_pinned)[sslot & 1u] + (sslot >= 2u ? first_bytes : 0u);
            std::memset(mask_pinned, 0, mask_total_bytes);
            uint32_t row_off = 0u;
            for (uint32_t b = 0u; b < plan.active_count; ++b) {
                const MtpDrafter& d = *plan.mask_drafters[b];
                if (d.window_tokens == 0u) {
                    std::memset(
                        mask_pinned + static_cast<std::size_t>(row_off) * plan.mask_bytes,
                        0xFF, static_cast<std::size_t>(cur_row_counts[b]) * plan.mask_bytes);
                } else {
                    fill_draft_window_mask_rows(
                        mask_pinned + static_cast<std::size_t>(row_off) * plan.mask_bytes,
                        plan.mask_bytes, d.sink_tokens, d.window_tokens, cur_prefixes[b],
                        cur_row_counts[b], d.kv_valid_from, d.sink_valid);
                }
                row_off += cur_row_counts[b];
            }
        }

        const uint32_t argmax_slot =
            sharded ? (plan.sharded_sync->next_slot++) : 0u;
        const bool allow_graph =
            !force_prefill || plan.active_count <= 4u || mtp_draft0_graph_enabled();
        ::shelf::runtime::ExecuteBatchOptions options{};
        options.use_verify_graph =
            allow_graph && token_count <= 64u && plan.active_count <= 16u;
        options.mask_all_ones = all_ones;
        options.staging_slot = sslot;
        options.require_exact_logits = false;

        const bool finish_group = is_last || sslot + 1u == staging_slots;

        Status step_st = plan.workers->run([&](uint32_t r) -> Status {
            const MultiRankDraftRankView& rv = plan.ranks[r];
            Executor& exec_r = *rv.executor;
            const hipStream_t stream_r = rv.stream;
            auto scope = gpu::ScopedDevice::create(rv.device);
            if (!scope.ok()) return scope.status();

            if (mask_pinned != nullptr && exec_r.input_mask.data<void>() != nullptr) {
                const hipError_t merr = hipMemcpyAsync(
                    exec_r.input_mask.data<void>(), mask_pinned, mask_total_bytes,
                    hipMemcpyHostToDevice, stream_r);
                if (merr != hipSuccess) {
                    return Status::hip_error("mtp multi-rank async mask upload",
                                             hipGetErrorString(merr), __FILE__, __LINE__);
                }
            }

            auto& reqs = rank_requests[r];
            uint32_t token_begin = 0u;
            uint32_t num_decode = 0u;
            uint32_t num_prefill = 0u;
            for (uint32_t b = 0u; b < plan.active_count; ++b) {
                auto* seq = const_cast<state::PagedSequenceState*>(plan.rank_sequences[r][b]);
                if (cur_prefixes[b] != seq->position) {
                    if (plan.mask_drafters[b]->window_tokens == 0u ||
                        plan.mask_drafters[b]->ring_pages == 0u) {
                        return Status::invalid_state("mtp sequence position diverged from prefix",
                                                     __FILE__, __LINE__);
                    }
                    seq->position = cur_prefixes[b];
                }
                ScheduledRequest req{};
                req.sequence = seq;
                req.handle = seq->request_handle();
                req.execution_class = !force_prefill && cur_row_counts[b] == 1u
                    ? ::shelf::runtime::ExecutionClass::DECODE
                    : ::shelf::runtime::ExecutionClass::PREFILL;
                req.token_begin = token_begin;
                req.num_tokens = cur_row_counts[b];
                req.prefix_tokens = cur_prefixes[b];
                req.compute_logits = true;
                req.sample = true;
                req.num_output_rows = 1u;
                if (req.execution_class == ::shelf::runtime::ExecutionClass::DECODE)
                    ++num_decode;
                else
                    ++num_prefill;
                reqs[b] = req;
                token_begin += cur_row_counts[b];
            }

            ScheduledBatch batch{};
            batch.token_ids = (depth == 0u) ? plan.d0_tokens : rv.step_tokens_dev;
            batch.token_ids_location = (depth == 0u)
                ? ::shelf::runtime::TokenIdsLocation::Host
                : ::shelf::runtime::TokenIdsLocation::Device;
            batch.requests = reqs;
            batch.num_tokens = token_count;
            batch.num_requests = plan.active_count;
            batch.num_decode_requests = num_decode;
            batch.num_prefill_requests = num_prefill;
            batch.num_verify_requests = 0u;
            batch.sampled_ids_only = !sharded && !mtp_top2_enabled();

            auto pending = submit_batch(exec_r, batch, stream_r, options);
            if (!pending.ok()) return pending.status();

            const int32_t* sampled_ptr = pending.value().output.sampled_tokens.data<int32_t>();
            int32_t* prop_dev_dst = (r == 0u && plan.proposals_pinned_device != nullptr)
                ? (plan.proposals_pinned_device +
                   static_cast<std::size_t>(depth) * plan.proposals_stride)
                : nullptr;

            if (!is_last) {
                const void* hidden_src = rv.wide_hidden
                    ? exec_r.normed_token_hidden.data<void>()
                    : exec_r.output_hidden.data<void>();
                ::shelf::kernel::MtpDepthHandoffArgs h{};
                h.sampled_in = sharded ? nullptr : sampled_ptr;
                h.step_tokens_out = sharded ? nullptr : rv.step_tokens_dev;
                h.proposals_out = sharded ? nullptr : prop_dev_dst;
                h.hidden_src = static_cast<const uint8_t*>(hidden_src);
                h.hidden_dst = static_cast<uint8_t*>(exec_r.input_hidden.data<void>());
                h.count = plan.active_count;
                h.row_bytes = plan.row_bytes;
                for (uint32_t b = 0u; b < plan.active_count; ++b) {
                    h.src_rows[b] = (depth == 0u) ? plan.d0_src_rows[b] : b;
                }
                Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream_r);
                if (!hst.ok()) return hst;
                if (!sharded && r == 0u && prop_dev_dst == nullptr) {
                    const hipError_t cerr = hipMemcpyAsync(
                        plan.proposals_pinned +
                            static_cast<std::size_t>(depth) * plan.proposals_stride,
                        sampled_ptr, plan.active_count * sizeof(int32_t),
                        hipMemcpyDeviceToHost, stream_r);
                    if (cerr != hipSuccess) {
                        return Status::hip_error("mtp multi-rank proposal d2h",
                                                 hipGetErrorString(cerr), __FILE__, __LINE__);
                    }
                }
            }

            if (sharded) {
                auto* sync_base = static_cast<uint8_t*>(plan.sharded_sync->device_buffers[r]);
                ::shelf::kernel::MtpShardedArgmaxHandoffArgs sa{};
                sa.local_sampled = sampled_ptr;
                sa.local_logits = pending.value().output.logits.data<float>();
                sa.logits_row_stride =
                    static_cast<uint32_t>(pending.value().output.logits.strides_data()[0]);
                sa.local_vocab = rv.sharded_head->local_vocab;
                sa.local_offset = rv.sharded_head->local_offset;
                sa.count = plan.active_count;
                sa.rank = r;
                sa.num_ranks = plan.num_ranks;
                sa.slot = argmax_slot;
                sa.shared_pairs = reinterpret_cast<uint64_t*>(sync_base);
                sa.aborted = reinterpret_cast<const uint32_t*>(
                    sync_base + ::shelf::kernel::mtp_sharded_argmax_aborted_offset());
                sa.step_tokens_out = !is_last ? rv.step_tokens_dev : nullptr;
                sa.proposals_out = (r == 0u) ? prop_dev_dst : nullptr;
                Status sst = ::shelf::kernel::launch_mtp_sharded_argmax_handoff(sa, stream_r);
                if (!sst.ok()) return sst;
            } else if (is_last && r == 0u) {
                const hipError_t cerr = hipMemcpyAsync(
                    plan.proposals_pinned +
                        static_cast<std::size_t>(depth) * plan.proposals_stride,
                    sampled_ptr, plan.active_count * sizeof(int32_t),
                    hipMemcpyDeviceToHost, stream_r);
                if (cerr != hipSuccess) {
                    return Status::hip_error("mtp multi-rank final proposal d2h",
                                             hipGetErrorString(cerr), __FILE__, __LINE__);
                }
            }

            if (!finish_group) {
                return release_pending_batch_async(exec_r, std::move(pending.value()));
            }
            auto comp = complete_batch(exec_r, std::move(pending.value()), stream_r);
            if (!comp.ok()) return comp.status();
            for (uint32_t prior = 0u; prior < sslot; ++prior) {
                const auto* hs = static_cast<const uint32_t*>(exec_r.host_status_staging);
                if (hs != nullptr &&
                    hs[prior] !=
                        static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)) {
                    return Status::invalid_state("mtp multi-rank async draft did not complete",
                                                 __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }, abort_ranks);
        if (!step_st.ok()) return step_st;
        if (plan.draft_forwards != nullptr) ++(*plan.draft_forwards);
    }

    guard.completed = true;
    return Status::make_ok();
}

}  // namespace

static void capture_mtp_draft_boundary(MtpDrafter& drafter, MtpBoundaryCapture* boundary,
                                       uint32_t position, uint32_t page_tokens, hipStream_t stream) {
    if (!boundary || !boundary->capture || !page_tokens || position % page_tokens) return;
    auto snapshot = mtp_save_draft_snapshot(drafter, position, stream);
    if (snapshot.ok()) boundary->capture(boundary->context, position, snapshot.value());
}

static bool mtp_partitioned_topk_ready(const Executor& executor, uint32_t k) noexcept {
    return executor.stochastic_topk_ids.data<int32_t>() != nullptr &&
           executor.stochastic_topk_logits.data<float>() != nullptr &&
           executor.stochastic_topk_scratch.data<uint8_t>() != nullptr &&
           ::shelf::kernel::stochastic_partitioned_topk_partitions(
               static_cast<uint32_t>(executor.model.geometry.vocab_size),
               executor.config.max_scheduled_output_rows, k,
               executor.stochastic_topk_scratch_bytes) != 0u;
}

Result<MtpDraftResult> mtp_draft(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens, uint32_t page_tokens, MtpBoundaryCapture* boundary,
    const int32_t* precomputed_drafts, uint32_t precomputed_count,
    bool allow_auto_coupling) {
    if (!drafter.initialized) {
        return Status::invalid_state("mtp_draft: drafter is not initialized", __FILE__,
                                     __LINE__);
    }
    if (remaining_tokens == 0u) {
        return Status::invalid_argument("mtp_draft: remaining_tokens is zero", __FILE__,
                                        __LINE__);
    }
    if (target_sequence.position != drafter.last_position + drafter.last_tokens.size()) {
        return Status::invalid_state("mtp_draft: target sequence diverged from drafter",
                                     __FILE__, __LINE__);
    }

    const hipStream_t stream = drafter.target_stream;
    const uint32_t position = target_sequence.position;
    const uint32_t room = position < drafter.max_seq_len
        ? drafter.max_seq_len - position
        : 0u;
    const uint32_t target_drafts =
        precomputed_drafts != nullptr && precomputed_count != 0u
            ? std::min(precomputed_count, drafter.verify_capacity)
            : drafter.num_drafts;
    uint32_t drafts = std::min(target_drafts, remaining_tokens - 1u);
    if (room < 2u) drafts = 0u;
    else drafts = std::min(drafts, room - 1u);

    if (page_tokens && boundary)
        drafts = std::min(drafts, page_tokens - position % page_tokens - 1u);

    MtpDraftResult result;
    result.position = position;
    result.drafts = drafts;
    if (drafts == 0u) {
        result.decode_only = true;
        return result;
    }

    const uint32_t prefix_rows = target_sequence.position - drafter.last_position;
    if (prefix_rows == 0u || prefix_rows > drafter.last_tokens.size()) {
        return Status::invalid_state("mtp_draft: invalid target prefix", __FILE__,
                                     __LINE__);
    }
    const uint32_t required_rewind = spec_pages_for_tokens(drafter.last_position,
                                                  drafter.sequence->kv_pool()->page_tokens());
    Status rewind = rewind_sequences(drafter, drafter.last_position,
                                     required_rewind, stream);
    if (!rewind.ok()) return rewind;

    std::vector<int32_t> first_pass(prefix_rows);
    for (uint32_t i = 0u; i + 1u < prefix_rows; ++i) {
        first_pass[i] = drafter.last_tokens[i + 1u];
    }
    first_pass[prefix_rows - 1u] = pending_token;
    Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, prefix_rows,
                                       stream);
    if (!copy.ok()) return copy;
    const SpecCouplingPolicy coupling_policy = resolve_spec_coupling_policy();
    const MtpShardedHeadInfo& draft_sh = drafter.shared_draft != nullptr
        ? drafter.shared_draft->sharded_head
        : drafter.sharded_head;
    const bool coupled_draft =
        (!coupling_policy.is_auto() ||
         (allow_auto_coupling &&
          mtp_partitioned_topk_ready(draft_executor(drafter), drafter.sampling.top_k) &&
          mtp_partitioned_topk_ready(target, drafter.sampling.top_k))) &&
        mtp_coupling_eligible(
            drafter.sampling, coupling_policy, drafter.configured_drafts, draft_sh.enabled,
            drafter.tp_hook != nullptr || !drafter.peers.empty() || !target.tp_schedules.empty(),
            drafter.serial_verify, precomputed_drafts != nullptr);
    result.coupled = coupled_draft;
    const SamplingConfig draft_sampling =
        coupled_draft ? build_gumbel_drafter_sampling(
                            drafter.sampling, coupling_policy, SpecCouplingBackend::Mtp)
                      : SamplingConfig{};
    const SamplingConfig* draft_sampling_ptr = coupled_draft ? &draft_sampling : nullptr;
    if (precomputed_drafts != nullptr) {
        auto first = run_mtp_forward(drafter, first_pass, drafter.last_position, false,
                                     stream);
        if (!first.ok()) return first.status();
        std::copy_n(precomputed_drafts, drafts, result.proposals.begin());
    } else if (!coupled_draft && mtp_multi_rank_async_enabled() &&
               !drafter.peers.empty() && !draft_executor(drafter).cpu_moe &&
               (draft_executor(drafter).tp_schedules.empty() ||
                draft_executor(drafter).tp_barrier != nullptr) &&
               drafter.rank_workers != nullptr &&
               drafter.draft_step_tokens_device != nullptr &&
               drafter.proposals_pinned != nullptr &&
               !(boundary != nullptr && boundary->capture != nullptr &&
                 page_tokens != 0u && position % page_tokens == 0u)) {
        const uint32_t num_ranks = 1u + static_cast<uint32_t>(drafter.peers.size());
        std::array<MultiRankDraftRankView, ::shelf::kernel::kMtpMaxShardedRanks> rank_views{};
        std::array<const state::PagedSequenceState*, ::shelf::kernel::kMtpMaxShardedRanks> seq_ptrs{};
        std::array<const state::PagedSequenceState* const*, ::shelf::kernel::kMtpMaxShardedRanks> seq_rows{};
        rank_views[0] = MultiRankDraftRankView{
            &draft_executor(drafter),
            drafter.shared_draft != nullptr ? &drafter.shared_draft->sharded_head : &drafter.sharded_head,
            drafter.draft_step_tokens_device,
            stream,
            drafter.target_device,
            drafter.wide_hidden,
        };
        seq_ptrs[0] = drafter.sequence.get();
        seq_rows[0] = &seq_ptrs[0];
        for (std::size_t r = 0u; r < drafter.peers.size(); ++r) {
            const MtpDraftPeer& peer = drafter.peers[r];
            rank_views[r + 1u] = MultiRankDraftRankView{
                peer.executor,
                peer.owner->shared_draft != nullptr ? &peer.owner->shared_draft->sharded_head
                                                    : &peer.owner->sharded_head,
                peer.owner->draft_step_tokens_device,
                peer.stream,
                peer.device,
                peer.owner->wide_hidden,
            };
            seq_ptrs[r + 1u] = peer.sequence;
            seq_rows[r + 1u] = &seq_ptrs[r + 1u];
        }
        const MtpDrafter* mask_drafter_ptr = &drafter;
        const uint32_t d0_prefix = drafter.last_position;
        const uint32_t d0_src_row = drafter.wide_hidden ? prefix_rows - 1u : 0u;
        MultiRankAsyncDraftPlan plan{};
        plan.ranks = rank_views.data();
        plan.num_ranks = num_ranks;
        plan.rank_sequences = seq_rows.data();
        plan.mask_drafters = &mask_drafter_ptr;
        plan.mask_staging_pinned = drafter.shared_draft != nullptr
            ? &drafter.shared_draft->mask_staging_pinned
            : &drafter.mask_staging_pinned;
        plan.mask_staging_bytes = drafter.shared_draft != nullptr
            ? &drafter.shared_draft->mask_staging_bytes
            : &drafter.mask_staging_bytes;
        plan.mask_bytes = drafter.mask_bytes;
        plan.active_count = 1u;
        plan.max_drafts = drafts;
        plan.row_bytes = static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
        plan.d0_tokens = first_pass.data();
        plan.d0_token_count = prefix_rows;
        plan.d0_row_counts = &prefix_rows;
        plan.d0_prefixes = &d0_prefix;
        plan.d0_src_rows = &d0_src_row;
        plan.base_positions = &position;
        plan.d0_force_prefill = prefix_rows > 1u;
        plan.proposals_pinned = drafter.proposals_pinned;
        plan.proposals_pinned_device = drafter.proposals_pinned_device;
        plan.proposals_stride = 1u;
        plan.sharded_sync = &drafter.sharded_argmax_sync;
        plan.workers = drafter.rank_workers.get();
        Status st = run_multi_rank_async_draft_pipeline(plan);
        if (!st.ok()) return st;
        std::copy_n(drafter.proposals_pinned, drafts, result.proposals.begin());
    } else if (drafter.peers.empty() && !draft_executor(drafter).cpu_moe &&
               drafter.draft_step_tokens_device != nullptr &&
               drafter.proposals_pinned != nullptr &&
               !(boundary != nullptr && boundary->capture != nullptr &&
                 page_tokens != 0u && position % page_tokens == 0u)) {
        Executor& exec = draft_executor(drafter);
        int32_t* step_dev = drafter.draft_step_tokens_device;
        int32_t* pinned = drafter.proposals_pinned;
        auto check_async_slot0 = [&]() -> Status {
            const auto* host_status =
                static_cast<const uint32_t*>(exec.host_status_staging);
            if (host_status != nullptr &&
                host_status[0] !=
                    static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)) {
                return Status::invalid_state(
                    "mtp pipelined draft batch did not complete", __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
        auto first_pending = submit_mtp_forward_tokens(
            drafter, first_pass.data(), prefix_rows,
            ::shelf::runtime::TokenIdsLocation::Host, drafter.last_position, true,
            stream, 0u, draft_sampling_ptr,
            coupled_draft ? spec_step_sample_index(drafter.sample_index, 0u) : 0u);
        if (!first_pending.ok()) {
            (void)hipStreamSynchronize(stream);
            return first_pending.status();
        }
        DraftPipelineGuard pipeline{exec, stream};
        const int32_t* d0_sampled =
            first_pending.value().output.sampled_tokens.data<int32_t>();
        if (drafts == 1u) {
            hipError_t err = hipMemcpyAsync(
                pinned, d0_sampled, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp draft pinned proposal d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            auto completed = complete_batch(exec, std::move(first_pending.value()), stream);
            if (!completed.ok()) return completed.status();
            result.proposals[0] = pinned[0];
        } else {
            int32_t* pinned_dev = drafter.proposals_pinned_device;
            const bool fused_handoff =
                pinned_dev != nullptr && exec.input_hidden.data<void>() != nullptr;
            if (fused_handoff) {
                ::shelf::kernel::MtpDepthHandoffArgs h{};
                h.sampled_in = d0_sampled;
                h.step_tokens_out = step_dev;
                h.proposals_out = pinned_dev;
                h.hidden_src = static_cast<const uint8_t*>(
                    drafter_hidden_output(drafter).data<void>());
                h.hidden_dst = static_cast<uint8_t*>(exec.input_hidden.data<void>());
                h.count = 1u;
                h.row_bytes = static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
                h.src_rows[0] = drafter.wide_hidden ? prefix_rows - 1u : 0u;
                Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                if (!hst.ok()) return hst;
            } else {
                hipError_t err = hipMemcpyAsync(
                    pinned, d0_sampled, sizeof(int32_t), hipMemcpyDeviceToHost, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp draft pinned proposal d2h",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                err = hipMemcpyAsync(step_dev, d0_sampled, sizeof(int32_t),
                                     hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp draft device step token copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                copy = copy_hidden_to_input(drafter, drafter_hidden_output(drafter),
                                            drafter.wide_hidden ? prefix_rows - 1u : 0u,
                                            1u, stream);
                if (!copy.ok()) return copy;
            }
            Status rel0 = release_pending_batch_async(exec, std::move(first_pending.value()));
            if (!rel0.ok()) return rel0;
            bool slot0_unverified = true;
            for (uint32_t i = 1u; i < drafts; ++i) {
                const uint32_t slot_idx = i & 1u;
                auto step_pending = submit_mtp_forward_tokens(
                    drafter, step_dev, 1u, ::shelf::runtime::TokenIdsLocation::Device,
                    position + i - 1u, true, stream, slot_idx, draft_sampling_ptr,
                    coupled_draft ? spec_step_sample_index(drafter.sample_index, i) : 0u);
                if (!step_pending.ok()) return step_pending.status();
                const int32_t* di_sampled =
                    step_pending.value().output.sampled_tokens.data<int32_t>();
                const bool sync_now = (i + 1u == drafts) || (slot_idx == 1u);
                if (i + 1u < drafts) {
                    if (fused_handoff) {
                        ::shelf::kernel::MtpDepthHandoffArgs h{};
                        h.sampled_in = di_sampled;
                        h.step_tokens_out = step_dev;
                        h.proposals_out = pinned_dev + i;
                        h.hidden_src = static_cast<const uint8_t*>(
                            drafter_hidden_output(drafter).data<void>());
                        h.hidden_dst = static_cast<uint8_t*>(exec.input_hidden.data<void>());
                        h.count = 1u;
                        h.row_bytes =
                            static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
                        h.src_rows[0] = 0u;
                        Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                        if (!hst.ok()) return hst;
                    } else {
                        hipError_t err = hipMemcpyAsync(
                            pinned + i, di_sampled, sizeof(int32_t),
                            hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                        err = hipMemcpyAsync(step_dev, di_sampled, sizeof(int32_t),
                                             hipMemcpyDeviceToDevice, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp draft device step token copy",
                                                     hipGetErrorString(err), __FILE__,
                                                     __LINE__);
                        }
                        copy = copy_hidden_to_input(drafter, drafter_hidden_output(drafter),
                                                    0u, 1u, stream);
                        if (!copy.ok()) return copy;
                    }
                }
                if (sync_now) {
                    if (i + 1u == drafts) {
                        hipError_t err = hipMemcpyAsync(
                            pinned + i, di_sampled, sizeof(int32_t),
                            hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                    }
                    auto completed =
                        complete_batch(exec, std::move(step_pending.value()), stream);
                    if (!completed.ok()) return completed.status();
                    if (slot0_unverified) {
                        Status st = check_async_slot0();
                        if (!st.ok()) return st;
                        slot0_unverified = false;
                    }
                } else {
                    Status rel = release_pending_batch_async(exec, std::move(step_pending.value()));
                    if (!rel.ok()) return rel;
                    slot0_unverified = true;
                }
            }
            std::copy_n(pinned, drafts, result.proposals.begin());
        }
        pipeline.completed = true;
    } else if (drafts > 1u && drafter.peers.empty() &&
               drafter.draft_proposals_device != nullptr &&
               drafter.draft_step_tokens_device != nullptr) {
        auto first = run_mtp_forward(
            drafter, first_pass, drafter.last_position, true, stream, draft_sampling_ptr,
            coupled_draft ? spec_step_sample_index(drafter.sample_index, 0u) : 0u);
        if (!first.ok()) return first.status();
        int32_t* prop_dev = drafter.draft_proposals_device;
        int32_t* step_dev = drafter.draft_step_tokens_device;
        hipError_t err = hipMemcpyAsync(
            prop_dev, first.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
            hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("mtp draft device proposal copy",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipMemcpyAsync(
            step_dev, first.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
            hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("mtp draft device step token copy",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter),
                                  drafter.wide_hidden ? prefix_rows - 1u : 0u, 1u, stream);
        if (!copy.ok()) return copy;
        capture_mtp_draft_boundary(drafter, boundary, position, page_tokens, stream);
        for (uint32_t i = 1u; i < drafts; ++i) {
            auto step = run_mtp_forward_tokens(
                drafter, step_dev, 1u, ::shelf::runtime::TokenIdsLocation::Device,
                position + i - 1u, true, stream, draft_sampling_ptr,
                coupled_draft ? spec_step_sample_index(drafter.sample_index, i) : 0u);
            if (!step.ok()) return step.status();
            err = hipMemcpyAsync(
                prop_dev + i, step.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp draft device proposal copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            if (i + 1u < drafts) {
                err = hipMemcpyAsync(
                    step_dev, step.value().sampled_tokens.data<int32_t>(), sizeof(int32_t),
                    hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp draft device step token copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter), 0u, 1u,
                                          stream);
                if (!copy.ok()) return copy;
            }
        }
        err = hipMemcpy(result.proposals.data(), prop_dev,
                        static_cast<std::size_t>(drafts) * sizeof(int32_t),
                        hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("mtp draft proposals d2h", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    } else {
        auto first = run_mtp_forward(
            drafter, first_pass, drafter.last_position, true, stream, draft_sampling_ptr,
            coupled_draft ? spec_step_sample_index(drafter.sample_index, 0u) : 0u);
        if (!first.ok()) return first.status();
        auto first_sampled = copy_sampled_token(first.value().sampled_tokens, stream);
        if (!first_sampled.ok()) return first_sampled.status();

        result.proposals[0] = first_sampled.value();
        copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter),
                                  drafter.wide_hidden ? prefix_rows - 1u : 0u, 1u, stream);
        if (!copy.ok()) return copy;
        capture_mtp_draft_boundary(drafter, boundary, position, page_tokens, stream);
        for (uint32_t i = 1u; i < drafts; ++i) {
            std::vector<int32_t> step_tokens{result.proposals[i - 1u]};
            auto step = run_mtp_forward(
                drafter, step_tokens, position + i - 1u, true, stream, draft_sampling_ptr,
                coupled_draft ? spec_step_sample_index(drafter.sample_index, i) : 0u);
            if (!step.ok()) return step.status();
            auto sampled = copy_sampled_token(step.value().sampled_tokens, stream);
            if (!sampled.ok()) return sampled.status();
            result.proposals[i] = sampled.value();
            if (i + 1u < drafts) {
                copy = copy_hidden_to_all(drafter, drafter_hidden_output(drafter), 0u, 1u,
                                          stream);
                if (!copy.ok()) return copy;
            }
        }
    }

    return result;
}

static uint32_t mtp_copy_limit(const MtpDrafter& drafter, const Executor& target,
                               uint32_t position, uint32_t remaining, uint32_t page_tokens,
                               uint32_t max_rows = 0u) noexcept {
    if (remaining <= 1u || position >= drafter.max_seq_len) return 0u;
    uint32_t limit = std::min({drafter.verify_capacity, remaining - 1u,
                               drafter.max_seq_len - position - 1u, 15u});
    if (target.config.max_scheduled_output_rows > 0u) {
        limit = std::min(limit, target.config.max_scheduled_output_rows - 1u);
    }
    if (target.config.max_batch_rows > 0u) {
        limit = std::min(limit, target.config.max_batch_rows - 1u);
    }
    if (max_rows > 0u) {
        limit = std::min(limit, max_rows - 1u);
    }
    if (page_tokens != 0u) {
        limit = std::min(limit, page_tokens - position % page_tokens - 1u);
    }
    return limit;
}

static uint32_t mtp_page_tail(const MtpSpecBatchSlot& slot) noexcept {
    return slot.page_tokens ? slot.page_tokens - slot.sequence->position % slot.page_tokens - 1u : 0u;
}

static void extend_mtp_draft_from(const OnlineNgramHybridPrep& prep, OnlineNgramMatcher* matcher,
                                  const MtpDrafter& drafter, const Executor& target,
                                  MtpDraftResult& plan, uint32_t remaining, uint32_t page_tokens,
                                  uint32_t max_rows = 0u) {
    if (matcher == nullptr || plan.drafts == 0u || prep.skip_drafter) return;
    const uint32_t limit =
        mtp_copy_limit(drafter, target, plan.position, remaining, page_tokens, max_rows);
    if (limit < plan.drafts) return;
    plan.drafts = matcher->extend_draft_from(prep, std::span(plan.proposals).first(limit),
                                             plan.drafts, drafter.sampling.temperature != 0.0f);
}

static bool mcu_mtp_eligible(const MtpDrafter& drafter, const Executor& target) {
    return target.mcu_mtp_runtime != nullptr && !target.cvec_device.valid() &&
           drafter.sequence != nullptr && !drafter.sequence->has_multimodal &&
           drafter.sequence->mrope_delta == 0 &&
           target.tp_schedules.empty() &&
           target.config.target_hidden_tap_count == 0u && drafter.tp_hook == nullptr &&
           drafter.peers.empty() && !drafter.serial_verify && drafter.wide_hidden &&
           drafter.sampling.temperature == 0.0f &&
           std::isfinite(drafter.sampling.presence_penalty) &&
           drafter.sampling.presence_penalty >= ::shelf::scheduling::kMinPresencePenalty &&
           drafter.sampling.presence_penalty <= ::shelf::scheduling::kMaxPresencePenalty &&
           drafter.sampling.langmix_guard_flags == 0u && !ja_langmix_guard_enabled() &&
           !logit_bias_enabled() && (drafter.constrained_sampling == nullptr ||
           drafter.constrained_sampling->in_wgp_execution_allowed != 0u) &&
           target.config.stop_tokens.size() <= 8u && target.head_screen_source != nullptr &&
           target.head_screen_mode == ::shelf::kernel::HeadScreenMode::Bit3 &&
           !mtp_top2_enabled() && drafter.hidden_cache.ndim() != 0;
}

Result<MtpAutonomousOutput> mtp_spec_step_autonomous(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    int32_t stop_after_token,
    std::span<const int32_t> history_prefix,
    bool ngram_requested,
    std::span<const int32_t> history_suffix,
    uint32_t drafts_override,
    bool dyn_k_default,
    uint32_t verify_row_budget) {
    MtpAutonomousOutput out{};
    const bool auto_enabled = shelf::runtime::gpu_mcu::mcu_mtp_resolved_mode() == 2u;
    const uint32_t drafts = drafts_override != 0u ? drafts_override : drafter.num_drafts;
    if (!auto_enabled || !drafter.initialized || !mcu_mtp_eligible(drafter, target) ||
        drafts < 2u || drafts > 5u || remaining_tokens < 3u ||
        drafter.hidden_cache.dim(0) < drafts + 1u ||
        drafter.sequence == nullptr || target_sequence.kv_pool() == nullptr ||
        target_sequence.kv_pool()->is_tiered() || stop_after_token >= 0) {
        return out;
    }
    if (shelf::scheduling::is_stop_token(target.config.stop_tokens, pending_token)) {
        out.executed = true;
        out.finished = true;
        out.pending_token = pending_token;
        return out;
    }
    const uint32_t pos = target_sequence.position;
    if (pos != drafter.last_position + drafter.last_tokens.size()) {
        return out;
    }
    const uint32_t prefix_rows = pos - drafter.last_position;
    if (prefix_rows == 0u || prefix_rows > 16u || prefix_rows > drafter.last_tokens.size()) {
        return out;
    }
    Executor& draft_exec = draft_executor(drafter);
    state::PagedKVPool& draft_kv = draft_kv_pool(drafter);
    if (draft_kv.dtype() != ::shelf::kernel::KVCacheDType::FP8_E4M3 ||
        draft_exec.sequence_pool == nullptr ||
        draft_exec.host_weight_slots.empty() ||
        draft_exec.host_parameter_slots.empty()) {
        return out;
    }
    const uint32_t verify_count = drafts + 1u;
    const uint32_t target_page_tokens = target_sequence.kv_pool()->page_tokens();
    const uint32_t draft_page_tokens = draft_kv.page_tokens();
    if (target_page_tokens == 0u || draft_page_tokens == 0u) return out;
    uint32_t limit = std::min({drafter.max_seq_len, target_sequence.max_seq_len,
                               drafter.sequence->max_seq_len});
    const auto dtab_pre = draft_exec.sequence_pool->device_view();
    limit = std::min<uint64_t>(limit, uint64_t{dtab_pre.block_table_stride} * draft_page_tokens);
    const uint32_t logical_draft_pages =
        ::shelf::runtime::kv_pages_for_context(drafter.max_seq_len, draft_page_tokens);
    const bool draft_ring_wraps =
        drafter.ring_pages != 0u && drafter.ring_pages < logical_draft_pages;
    const uint32_t draft_pinned_pages = draft_ring_wraps
        ? draft_sink_pages(drafter.sink_tokens, draft_page_tokens, drafter.ring_pages, draft_kv.dtype())
        : 0u;
    const uint32_t draft_rolling_pages =
        (draft_ring_wraps && drafter.ring_pages > draft_pinned_pages)
            ? (drafter.ring_pages - draft_pinned_pages)
            : 0u;
    const auto ring_rolling_pages_needed = [&](uint32_t lookahead) noexcept -> uint64_t {
        const uint32_t max_offset = (draft_page_tokens % kDraftWindowBlockTokens == 0u)
            ? (draft_page_tokens - kDraftWindowBlockTokens)
            : (draft_page_tokens - 1u);
        return (uint64_t{max_offset} + drafter.window_tokens + lookahead +
                kDraftWindowBlockTokens - 1u) / draft_page_tokens + 1u;
    };
    const uint64_t linear_ring_cap = uint64_t{drafter.ring_pages} * draft_page_tokens;
    if (draft_ring_wraps) {
        const uint32_t min_lookahead = std::max(prefix_rows, verify_count);
        if (drafter.window_tokens == 0u ||
            draft_rolling_pages < ring_rolling_pages_needed(min_lookahead)) {
            limit = std::min<uint64_t>(limit, linear_ring_cap);
        }
    }
    const auto available = [](const state::PagedSequenceState& seq, uint32_t page_tokens) {
        return (uint64_t{seq.block_table.size()} + seq.kv_pool()->num_free_pages()) * page_tokens;
    };
    limit = std::min<uint64_t>(limit, available(target_sequence, target_page_tokens));
    limit = std::min<uint64_t>(limit, available(*drafter.sequence, draft_page_tokens));
    static const uint32_t elastic_k_env = mcu_elastic_k_cap();
    if (pos > limit || limit - pos < verify_count) return out;
    const uint32_t hidden_cap_rows = static_cast<uint32_t>(drafter.hidden_cache.dim(0));
    const uint32_t qsa_cap_rows =
        drafter.spec_state.qsa.rows != 0u ? drafter.spec_state.qsa.rows : hidden_cap_rows;
    const uint32_t ple_cap_rows =
        drafter.spec_state.ple.rows != 0u ? drafter.spec_state.ple.rows : hidden_cap_rows;
    const uint32_t spec_cap_rows = std::min(qsa_cap_rows, ple_cap_rows);
    uint32_t gdn_cap_rows =
        drafter.verify_capacity != 0u ? (drafter.verify_capacity + 1u) : hidden_cap_rows;
    if (drafter.gdn_history.initialized) {
        gdn_cap_rows = std::min(gdn_cap_rows, drafter.gdn_history.rows + 1u);
    }
    const uint32_t target_cap_rows =
        target.config.max_batch_rows != 0u ? target.config.max_batch_rows : hidden_cap_rows;
    const uint32_t room_cap_rows = limit - pos;
    uint32_t max_verify_rows = std::min({
        verify_row_budget == 0u ? 16u : std::min(16u, verify_row_budget),
        hidden_cap_rows, spec_cap_rows, gdn_cap_rows, target_cap_rows, room_cap_rows});
    if (draft_ring_wraps && pos + max_verify_rows > linear_ring_cap) {
        while (max_verify_rows > verify_count &&
               draft_rolling_pages <
                   ring_rolling_pages_needed(std::max(prefix_rows, max_verify_rows))) {
            --max_verify_rows;
        }
    }
    if (max_verify_rows < verify_count) return out;
    const bool effective_ngram = ngram_requested;
    const uint32_t shadow_cap = effective_ngram ? mcu_shadow_ngram_cap() : 0u;
    const uint32_t tree_m13_cap = mcu_tree_m13_drafts_cap();
    const uint32_t peak_verify_count =
        std::min(max_verify_rows, 1u + std::max({drafts, elastic_k_env, shadow_cap, tree_m13_cap}));
    ::shelf::execution::McuMtpVerifyTail mcu_tail{};
    mcu_tail.runtime = target.mcu_mtp_runtime;
    if (target.external_input_preparer) {
        if (!target.external_input_mcu_ple_provider || !target.external_input_mcu_ple_advance ||
            !target.external_input_mcu_ple_provider(target_sequence.slot, pos, mcu_tail.ple_gather)) {
            return out;
        }
        mcu_tail.has_ple_gather = true;
    }
    const hipStream_t stream = drafter.target_stream;
    const auto started = std::chrono::steady_clock::now();
    const uint32_t required_rewind = spec_pages_for_tokens(drafter.last_position, draft_page_tokens);
    Status rewind = rewind_sequences(drafter, drafter.last_position, required_rewind, stream);
    if (!rewind.ok()) return rewind;
    const uint32_t max_chunk_tokens = std::min({std::min(remaining_tokens, 256u) + peak_verify_count,
                                                256u, limit - pos});
    Status dr = state::reserve_sequence_append(*drafter.sequence, prefix_rows + max_chunk_tokens, stream);
    if (!dr.ok()) return dr;
    Status tr = state::reserve_sequence_append(target_sequence, max_chunk_tokens, stream);
    if (!tr.ok()) return tr;
    const uint32_t max_target_pos = pos + max_chunk_tokens;
    const uint32_t max_draft_pos = max_target_pos;

    mcu_tail.autonomous_loop = true;
    mcu_tail.dyn_k_enabled = dyn_k_default;
    mcu_tail.drafts = drafts;
    mcu_tail.remaining_tokens = remaining_tokens;
    mcu_tail.stop_after_token = stop_after_token;
    mcu_tail.stop_token_count = 0u;
    for (const int32_t id : target.config.stop_tokens) {
        if (id >= 0 && mcu_tail.stop_token_count < 8u) {
            mcu_tail.stop_tokens[mcu_tail.stop_token_count++] = id;
        }
    }
    mcu_tail.slot = target_sequence.slot;
    std::vector<MtpGdnRankState> rank_states = all_rank_states(drafter);
    mcu_tail.gdn_key_heads = !rank_states.empty() ? rank_states[0].gdn_key_heads : 16u;
    mcu_tail.hidden_cache_dst = drafter.hidden_cache.data<void>();
    mcu_tail.hidden_cache_row_bytes =
        static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
    mcu_tail.request_handle = target_sequence.request_handle();

    mcu_tail.draft_weights_host = draft_exec.host_weight_slots.data();
    mcu_tail.draft_weight_count = static_cast<uint32_t>(draft_exec.host_weight_slots.size());
    mcu_tail.draft_params_host = draft_exec.host_parameter_slots.data();
    mcu_tail.draft_param_count = static_cast<uint32_t>(draft_exec.host_parameter_slots.size());

    const auto fp8 = state::make_paged_kv_fp8_view(draft_kv);
    const auto dtab = draft_exec.sequence_pool->device_view();
    mcu_tail.draft_fp8_k_pool = reinterpret_cast<uint8_t*>(fp8.k_pool);
    mcu_tail.draft_fp8_v_pool = reinterpret_cast<uint8_t*>(fp8.v_pool);
    mcu_tail.draft_fp8_k_scale_pool = fp8.k_scale_pool;
    mcu_tail.draft_fp8_v_scale_pool = fp8.v_scale_pool;
    mcu_tail.draft_block_table_dev =
        dtab.block_tables + static_cast<size_t>(drafter.sequence->slot) * dtab.block_table_stride;
    mcu_tail.draft_block_table_stride = dtab.block_table_stride;
    mcu_tail.draft_num_pages = fp8.num_pages;
    mcu_tail.draft_page_tokens = fp8.page_tokens;
    mcu_tail.draft_sink_tokens = drafter.sink_tokens;
    mcu_tail.draft_window_tokens = drafter.window_tokens;
    mcu_tail.draft_kv_valid_from = drafter.kv_valid_from;
    mcu_tail.draft_sink_valid = drafter.sink_valid ? 1u : 0u;

    mcu_tail.draft0_rows = prefix_rows;
    for (uint32_t i = 0u; i + 1u < prefix_rows; ++i) {
        mcu_tail.draft0_tokens[i] = drafter.last_tokens[i + 1u];
    }
    mcu_tail.draft0_tokens[prefix_rows - 1u] = pending_token;
    for (uint32_t i = 0u; i < prefix_rows; ++i) {
        mcu_tail.draft0_positions[i] = drafter.last_position + i;
    }
    mcu_tail.initial_pending_token = pending_token;
    mcu_tail.cur_target_pos = pos;
    mcu_tail.max_target_pos = max_target_pos;
    mcu_tail.max_draft_pos = max_draft_pos;
    mcu_tail.max_loop_rounds = std::min<uint32_t>(remaining_tokens, 256u);
    mcu_tail.max_verify_rows = peak_verify_count;

    out.emitted.resize(std::min<uint32_t>(remaining_tokens, 512u), -1);
    mcu_tail.host_emitted_ring = out.emitted.data();
    mcu_tail.host_emitted_capacity = static_cast<uint32_t>(out.emitted.size());
    mcu_tail.presence_penalty = drafter.sampling.presence_penalty;
    mcu_tail.presence_tokens = drafter.presence_tokens;
    mcu_tail.presence_token_count = drafter.presence_token_count;
    if (const auto* state = drafter.constrained_sampling) {
        mcu_tail.in_wgp_dry_config = &state->dry;
        mcu_tail.in_wgp_dfa_desc = &state->dfa;
        mcu_tail.dfa_start_state = state->dfa_current_state;
        mcu_tail.dfa_upload_version = drafter.dfa_version;
    }
    mcu_tail.ngram_history_tokens = history_prefix.empty() ? nullptr : history_prefix.data();
    mcu_tail.ngram_history_len = static_cast<uint32_t>(history_prefix.size());
    mcu_tail.ngram_history_suffix_tokens = history_suffix.empty() ? nullptr : history_suffix.data();
    mcu_tail.ngram_history_suffix_len = static_cast<uint32_t>(history_suffix.size());
    mcu_tail.ngram_requested = ngram_requested;

    std::vector<int32_t> dummy_tokens(verify_count, pending_token);
    mcu_tail.host_verify_tokens = dummy_tokens.data();
    std::vector<ExecuteBatchOptions> verify_options =
        build_verify_options(drafter, peak_verify_count - 1u);
    verify_options[0].mcu_mtp_tail = &mcu_tail;

    std::vector<ScheduledRequest> requests;
    ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
        target_sequence, requests, dummy_tokens.data(), verify_count, pos,
        verify_count, true, true, ::shelf::runtime::ExecutionClass::SPEC_VERIFY,
        true, &drafter.sampling, drafter.sample_index);
    requests[0].presence_tokens = drafter.presence_tokens;
    requests[0].presence_token_count = drafter.presence_token_count;
    batch.sampled_ids_only = true;
    auto pending = submit_batch(target, batch, stream, verify_options[0]);
    if (!pending.ok()) return pending.status();
    auto completed = complete_batch(target, std::move(pending.value()), stream);
    if (!completed.ok()) return completed.status();

    if (!mcu_tail.executed) {
        Status draft_trim = spec_trim_kv_to_position(*drafter.sequence, draft_page_tokens, stream);
        if (!draft_trim.ok()) return draft_trim;
        Status trim_st = spec_trim_kv_to_position(target_sequence, target_page_tokens, stream);
        if (!trim_st.ok()) return trim_st;
        out.emitted.clear();
        return out;
    }

    out.executed = true;
    out.finished = mcu_tail.finished;
    out.pending_token = mcu_tail.pending_token;
    if (auto* state = drafter.constrained_sampling) {
        state->dfa_current_state = mcu_tail.dfa_final_state;
        if (mcu_tail.fallback_to_host) state->in_wgp_execution_allowed = 0u;
    }
    out.emitted.resize(mcu_tail.loop_total_emitted);

    target_sequence.position = mcu_tail.final_target_pos;
    Status trim_st = spec_trim_kv_to_position(target_sequence, target_page_tokens, stream);
    if (!trim_st.ok()) return trim_st;
    drafter.sequence->position = mcu_tail.final_last_pos;
    Status dtrim_st = spec_trim_kv_to_position(*drafter.sequence, draft_page_tokens, stream);
    if (!dtrim_st.ok()) return dtrim_st;
    drafter.last_position = mcu_tail.final_last_pos;
    drafter.last_tokens.assign(mcu_tail.final_last_tokens,
                               mcu_tail.final_last_tokens + mcu_tail.final_last_len);
    drafter.last_hidden_offset = 0u;
    drafter.sample_index += static_cast<uint64_t>(mcu_tail.loop_verify_rows);

    if (target.external_input_mcu_ple_advance && mcu_tail.final_target_pos > pos) {
        const uint32_t committed_total = mcu_tail.final_target_pos - pos;
        std::vector<int32_t> target_inputs;
        target_inputs.reserve(committed_total);
        target_inputs.push_back(pending_token);
        for (uint32_t i = 0u; i + 1u < committed_total && i < out.emitted.size(); ++i) {
            target_inputs.push_back(out.emitted[i]);
        }
        target.external_input_mcu_ple_advance(target_sequence.slot, pos, target_inputs);
    }

    const auto finished_at = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(finished_at - started).count();
    drafter.timing.mcu_auto_rounds += mcu_tail.loop_rounds;
    drafter.timing.mcu_ngram_replace_hits += mcu_tail.loop_ngram_replace_hits;
    drafter.timing.mcu_ngram_extend_hits += mcu_tail.loop_ngram_extend_hits;
    drafter.timing.mcu_ngram_full_skip_hits += mcu_tail.loop_ngram_full_skip_hits;
    drafter.timing.rounds += mcu_tail.loop_rounds;
    drafter.timing.full_accepts += mcu_tail.loop_full_accepts;
    drafter.timing.partial_accepts += mcu_tail.loop_partial_accepts;
    drafter.timing.gdn_restores += mcu_tail.loop_partial_accepts;
    drafter.timing.accepted_drafts += mcu_tail.loop_accepted_drafts;
    drafter.timing.generated_tokens += mcu_tail.loop_total_emitted;
    drafter.timing.verify_rows += mcu_tail.loop_verify_rows;
    drafter.timing.verify_ms += elapsed_ms;
    drafter.timing.round_ms += elapsed_ms;
    return out;
}

Result<MtpIterationOutput> mtp_spec_step(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    const int32_t* precomputed_drafts,
    int32_t stop_after_token, OnlineNgramMatcher* matcher) {
    if (shelf::scheduling::is_stop_token(target.config.stop_tokens, pending_token)) {
        MtpIterationOutput stopped;
        stopped.pending_token = pending_token;
        stopped.finished = true;
        return stopped;
    }
    const auto started = std::chrono::steady_clock::now();
    if (drafter.constrained_sampling != nullptr &&
        (!mcu_mtp_eligible(drafter, target) || matcher != nullptr || drafter.num_drafts > 4u)) {
        drafter.constrained_sampling->in_wgp_execution_allowed = 0u;
        return mtp_decode_only(drafter, target, target_sequence, pending_token,
                               remaining_tokens, drafter.target_stream);
    }
    OnlineNgramHybridPrep copy_prep{};
    const int32_t* active_precomputed = precomputed_drafts;
    uint32_t precomputed_count = 0u;
    if (active_precomputed == nullptr && matcher != nullptr) {
        const uint32_t limit =
            mtp_copy_limit(drafter, target, target_sequence.position, remaining_tokens, 0u);
        const uint32_t neural_k = std::min(drafter.num_drafts, limit);
        if (neural_k != 0u) {
            copy_prep = matcher->prepare_single_mtp_copy(
                limit, neural_k, drafter.sampling.temperature != 0.0f);
            if (copy_prep.skip_drafter) {
                active_precomputed = copy_prep.direct.tokens.data();
                precomputed_count = copy_prep.direct.count;
                matcher->note_drafter_skipped();
            }
        }
    }
    auto draft = mtp_draft(drafter, target, target_sequence, pending_token,
                           remaining_tokens, 0u, nullptr, active_precomputed, precomputed_count);
    if (!draft.ok()) return draft.status();
    MtpDraftResult& plan = draft.value();
    if (precomputed_drafts == nullptr) {
        extend_mtp_draft_from(copy_prep, matcher, drafter, target, plan, remaining_tokens, 0u);
    }
    const hipStream_t stream = drafter.target_stream;
    if (plan.decode_only) {
        auto output = mtp_decode_only(drafter, target, target_sequence, pending_token,
                                      remaining_tokens, stream);
        if (output.ok()) {
            drafter.timing.rounds += 1u;
            drafter.timing.generated_tokens += output.value().emitted_count;
            drafter.timing.verify_rows += 1u;
            drafter.timing.round_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - started).count();
        }
        return output;
    }

    const auto draft_done = std::chrono::steady_clock::now();
    if (drafter.serial_verify) {
        auto output = mtp_verify_serial(drafter, target, target_sequence, pending_token,
                                        remaining_tokens, plan, stream, stop_after_token);
        if (!output.ok()) return output.status();
        drafter.timing.rounds += 1u;
        drafter.timing.accepted_drafts += output.value().num_accepted;
        drafter.timing.generated_tokens += output.value().emitted_count;
        drafter.timing.verify_rows += static_cast<uint32_t>(drafter.last_tokens.size());
        if (output.value().num_accepted == plan.drafts)
            drafter.timing.full_accepts += 1u;
        else
            drafter.timing.partial_accepts += 1u;
        const auto finished_at = std::chrono::steady_clock::now();
        drafter.timing.draft_ms +=
            std::chrono::duration<double, std::milli>(draft_done - started).count();
        drafter.timing.verify_ms += std::chrono::duration<double, std::milli>(
            finished_at - draft_done).count();
        drafter.timing.round_ms += std::chrono::duration<double, std::milli>(
            finished_at - started).count();
        return output;
    }
    std::vector<MtpGdnRankState> rank_states = all_rank_states(drafter);
    std::vector<int32_t> verify_tokens(plan.drafts + 1u);
    verify_tokens[0] = pending_token;
    for (uint32_t i = 0u; i < plan.drafts; ++i) {
        verify_tokens[i + 1u] = plan.proposals[i];
    }
    std::vector<ExecuteBatchOptions> verify_options =
        build_verify_options(drafter, plan.drafts);
    const uint32_t verify_count = plan.drafts + 1u;
    const bool try_mcu_verify =
        mcu_mtp_eligible(drafter, target) &&
        plan.drafts >= 1u && plan.drafts <= 4u &&
        drafter.hidden_cache.dim(0) >= verify_count &&
        plan.position == target_sequence.position;

    if (try_mcu_verify) {
        ::shelf::execution::McuMtpVerifyTail mcu_tail{};
        mcu_tail.runtime = target.mcu_mtp_runtime;
        mcu_tail.host_verify_tokens = verify_tokens.data();
        mcu_tail.drafts = plan.drafts;
        mcu_tail.remaining_tokens = remaining_tokens;
        mcu_tail.stop_after_token = stop_after_token;
        mcu_tail.stop_token_count = 0u;
        for (const int32_t id : target.config.stop_tokens) {
            if (id >= 0 && mcu_tail.stop_token_count < 8u) {
                mcu_tail.stop_tokens[mcu_tail.stop_token_count++] = id;
            }
        }
        mcu_tail.slot = target_sequence.slot;
        mcu_tail.gdn_key_heads =
            !rank_states.empty() ? rank_states[0].gdn_key_heads : 16u;
        mcu_tail.hidden_cache_dst = drafter.hidden_cache.data<void>();
        mcu_tail.hidden_cache_row_bytes =
            static_cast<uint32_t>(drafter.hidden_width * sizeof(bf16_t));
        mcu_tail.request_handle = target_sequence.request_handle();
        mcu_tail.presence_penalty = drafter.sampling.presence_penalty;
        mcu_tail.presence_tokens = drafter.presence_tokens;
        mcu_tail.presence_token_count = drafter.presence_token_count;
        if (const auto* state = drafter.constrained_sampling) {
            mcu_tail.in_wgp_dry_config = &state->dry;
            mcu_tail.in_wgp_dfa_desc = &state->dfa;
            mcu_tail.dfa_start_state = state->dfa_current_state;
            mcu_tail.dfa_upload_version = drafter.dfa_version;
        }
        verify_options[0].mcu_mtp_tail = &mcu_tail;

        std::vector<ScheduledRequest> requests;
        ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
            target_sequence, requests, verify_tokens.data(), verify_count, plan.position,
            verify_count, true, true, ::shelf::runtime::ExecutionClass::SPEC_VERIFY,
            true, &drafter.sampling, drafter.sample_index);
        requests[0].presence_tokens = drafter.presence_tokens;
        requests[0].presence_token_count = drafter.presence_token_count;
        batch.sampled_ids_only = true;
        auto pending = submit_batch(target, batch, stream, verify_options[0]);
        if (!pending.ok()) return pending.status();
        auto completed = complete_batch(target, std::move(pending.value()), stream);
        if (!completed.ok()) return completed.status();
        if (mcu_tail.executed) {
            if (auto* state = drafter.constrained_sampling) {
                state->dfa_current_state = mcu_tail.dfa_final_state;
                if (mcu_tail.fallback_to_host) state->in_wgp_execution_allowed = 0u;
            }
            ++drafter.timing.mcu_verify_rounds;
            drafter.sample_index += static_cast<uint64_t>(verify_count);
            const auto verify_done = std::chrono::steady_clock::now();
            MtpIterationOutput output{};
            output.finished = mcu_tail.finished;
            output.num_accepted = mcu_tail.accepted_drafts;
            output.emitted_count = mcu_tail.emitted_count;
            output.pending_token = mcu_tail.pending_token;
            for (uint32_t i = 0u; i < output.emitted_count && i < 16u; ++i) {
                output.emitted[i] = mcu_tail.emitted[i];
            }
            const uint32_t page_tokens = target_sequence.kv_pool()->page_tokens();
            if (mcu_tail.accepted_drafts < plan.drafts) {
                target_sequence.position = plan.position + mcu_tail.committed;
                drafter.timing.partial_accepts += 1u;
                drafter.timing.gdn_restores += 1u;
            } else {
                drafter.timing.full_accepts += 1u;
            }
            Status rollback = spec_trim_kv_to_position(target_sequence, page_tokens, stream);
            if (!rollback.ok()) return rollback;
            drafter.last_tokens.assign(verify_tokens.begin(),
                                       verify_tokens.begin() + mcu_tail.committed);
            drafter.last_position = plan.position;
            drafter.last_hidden_offset = 0u;

            drafter.timing.rounds += 1u;
            drafter.timing.accepted_drafts += output.num_accepted;
            drafter.timing.generated_tokens += output.emitted_count;
            drafter.timing.verify_rows += verify_count;
            const auto finished_at = std::chrono::steady_clock::now();
            drafter.timing.draft_ms +=
                std::chrono::duration<double, std::milli>(draft_done - started).count();
            drafter.timing.verify_ms +=
                std::chrono::duration<double, std::milli>(verify_done - draft_done).count();
            drafter.timing.round_ms +=
                std::chrono::duration<double, std::milli>(finished_at - started).count();
            return output;
        }
        verify_options[0].mcu_mtp_tail = nullptr;
    }

    if (drafter.constrained_sampling != nullptr) {
        drafter.constrained_sampling->in_wgp_execution_allowed = 0u;
        return mtp_decode_only(drafter, target, target_sequence, pending_token, remaining_tokens, stream);
    }
    std::vector<int32_t> sampled_buf;
    const int32_t* sampled_ptr = nullptr;
    if (drafter.tp_hook == nullptr && target.host_sampled_staging != nullptr &&
        target.host_sampled_staging_bytes >=
            static_cast<std::size_t>(verify_count) * sizeof(int32_t)) {
        if (plan.position != target_sequence.position) {
            return Status::invalid_state("target sequence position diverged from prefix",
                                         __FILE__, __LINE__);
        }
        std::vector<ScheduledRequest> requests;
        ScheduledBatch batch = ::shelf::runtime::detail::make_single_request_batch(
            target_sequence, requests, verify_tokens.data(), verify_count, plan.position,
            verify_count, true, true,
            verify_count == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                               : ::shelf::runtime::ExecutionClass::SPEC_VERIFY,
            true, &drafter.sampling, drafter.sample_index);
        requests[0].presence_tokens = drafter.presence_tokens;
        requests[0].presence_token_count = drafter.presence_token_count;
        requests[0].mtp_coupled = plan.coupled;
        batch.sampled_ids_only = !mtp_top2_enabled();
        auto pending = submit_batch(target, batch, stream, verify_options[0]);
        if (!pending.ok()) return pending.status();
        auto* host_sampled = static_cast<int32_t*>(target.host_sampled_staging);
        auto verified = complete_batch_with_samples(
            target, std::move(pending.value()), stream, verify_count);
        if (!verified.ok()) return verified.status();
        sampled_ptr = host_sampled;
    } else {
        auto verified = run_target(
            drafter, target, target_sequence, verify_tokens, plan.position, true, true,
            verify_count,
            verify_count == 1u ? ::shelf::runtime::ExecutionClass::DECODE
                               : ::shelf::runtime::ExecutionClass::SPEC_VERIFY,
            true, drafter.sampling, drafter.sample_index, &verify_options, stream, plan.coupled);
        if (!verified.ok()) return verified.status();
        sampled_buf.assign(verify_count, -1);
        const hipError_t copy_err = hipMemcpy(
            sampled_buf.data(), verified.value().sampled_tokens.data<int32_t>(),
            sampled_buf.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
        if (copy_err != hipSuccess) {
            return Status::hip_error("mtp verify sample copy", hipGetErrorString(copy_err),
                                     __FILE__, __LINE__);
        }
        sampled_ptr = sampled_buf.data();
    }
    drafter.sample_index += static_cast<uint64_t>(verify_count);
    if (sampled_ptr[0] < 0) {
        return Status::invalid_state("mtp verify produced no sampled token", __FILE__,
                                     __LINE__);
    }
    const auto verify_done = std::chrono::steady_clock::now();
    auto output = accept_verified(
        drafter, target, target_sequence, plan.position, plan.proposals.data(),
        plan.drafts, verify_tokens, sampled_ptr, remaining_tokens, rank_states,
        rank_states, 0u, stream, false, stop_after_token);
    if (!output.ok()) return output.status();

    drafter.timing.rounds += 1u;
    drafter.timing.accepted_drafts += output.value().num_accepted;
    drafter.timing.generated_tokens += output.value().emitted_count;
    drafter.timing.verify_rows += plan.drafts + 1u;
    const auto finished_at = std::chrono::steady_clock::now();
    drafter.timing.draft_ms +=
        std::chrono::duration<double, std::milli>(draft_done - started).count();
    drafter.timing.verify_ms +=
        std::chrono::duration<double, std::milli>(verify_done - draft_done).count();
    drafter.timing.round_ms +=
        std::chrono::duration<double, std::milli>(finished_at - started).count();
    return output;
}

std::size_t mtp_batch_rank_state_reserve_bytes(
    const state::GdnStatePoolLayout& gdn, std::uint32_t spec_rows) noexcept {
    if (spec_rows == 0u) {
        return 0u;
    }
    const std::uint64_t rows = spec_rows;
    const std::size_t history = static_cast<std::size_t>(rows) * gdn.num_gdn_states *
        gdn.conv_history_stride * gdn.conv_history * sizeof(bf16_t);
    const std::uint64_t vdim = static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_v;
    const std::uint64_t qkdim = static_cast<std::uint64_t>(gdn.num_v_heads) * gdn.head_k;
    const std::size_t compact = static_cast<std::size_t>(gdn.num_gdn_states) * rows *
        (vdim + qkdim + gdn.num_v_heads) * sizeof(float);
    return history + compact;
}

Result<MtpSpecBatchContext> create_mtp_spec_batch_context(
    Executor& target,
    const MtpDrafterInput& input,
    const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const MtpDrafterConfig& options,
    uint32_t max_requests,
    const std::vector<MtpGdnRankBinding>* extra_ranks,
    TpBatchHook* tp_hook) {
    if (max_requests == 0u) {
        return Status::invalid_argument("mtp batch context needs a positive slot count",
                                        __FILE__, __LINE__);
    }
    if (options.max_batch_rows < options.verify_drafts() + 1u) {
        return Status::invalid_argument("mtp batch rows are below one verify round",
                                        __FILE__, __LINE__);
    }
    MtpSpecBatchContext context;
    context.target = &target;
    context.batch_backend = input.batch_backend;
    const std::uint32_t spec_rows = mtp_spec_rows(max_requests, options.num_drafts, options.copy_drafts);
    context.max_rows = spec_rows;
    context.max_requests = max_requests;
    context.num_drafts = options.num_drafts;
    context.gdn_spec_write = input.async_verify == AsyncVerifyProfile::FlashNext &&
        extra_ranks != nullptr && extra_ranks->size() == 3u;

    MtpDrafterConfig per_request = options;
    per_request.allocate_spec_buffers = false;
    const bool share_draft =
        target.qsa_state_pool != nullptr || target.ple_conv_state_pool != nullptr;

    auto make_shared = [&](const MtpDrafterInput& rank_input, gpu::GpuArena& rank_arena,
                           hipStream_t rank_stream,
                           uint32_t local_kv_heads,
                           uint32_t tp_rank, const TensorParallelContext* tp)
        -> Result<std::unique_ptr<MtpDraftShared>> {
        auto shared = std::make_unique<MtpDraftShared>();
        shared->geometry = rank_input.geometry;
        if (local_kv_heads != 0u)
            shared->geometry.num_key_value_heads = local_kv_heads;
        const uint32_t pages =
            ::shelf::runtime::kv_pages_for_context(options.max_seq_len, options.page_tokens);
        const uint32_t ring_pages = draft_ring_pages(options);
        auto slot_pool =
            state::SequenceSlotPool::create(rank_arena, max_requests, pages);
        if (!slot_pool.ok()) return slot_pool.status();
        shared->slot_pool =
            std::make_unique<state::SequenceSlotPool>(slot_pool.release());
        const state::GdnStatePoolLayout gdn_layout =
            mtp_draft_gdn_layout(shared->geometry);
        auto gdn_pool = state::GdnStatePool::create(rank_arena, max_requests, gdn_layout);
        if (!gdn_pool.ok()) return gdn_pool.status();
        shared->gdn_pool = std::make_unique<state::GdnStatePool>(gdn_pool.release());
        const uint32_t ring_scale = ring_pages != 0u ? max_requests + 1u : max_requests;
        auto kv_pool = state::PagedKVPool::create(
            rank_arena, (ring_pages != 0u ? ring_pages : pages) * ring_scale,
            options.page_tokens, kMtpKvLayers,
            static_cast<uint32_t>(shared->geometry.num_key_value_heads),
            static_cast<uint32_t>(shared->geometry.attention_head_dim), options.kv_dtype,
            kMtpDraftRotG4Format);
        if (!kv_pool.ok()) return kv_pool.status();
        shared->kv_pool = std::make_unique<state::PagedKVPool>(kv_pool.release());

        auto executor = create_draft_executor(rank_input, shared->geometry, options,
            max_requests, *shared->slot_pool, *shared->gdn_pool, *shared->kv_pool,
            rank_arena, tp, tp_hook, tp_rank,
            (tp == nullptr && tp_rank == 0u) ? &target : nullptr, rank_stream,
            &shared->sharded_head);
        if (!executor.ok()) return executor.status();
        shared->executor = executor.release();
        {
            const std::size_t step_bytes =
                static_cast<std::size_t>(max_requests) * sizeof(int32_t);
            auto step_view = rank_arena.allocate_aligned(step_bytes, 256u);
            if (!step_view.ok()) {
                (void)executor_shutdown(shared->executor);
                return step_view.status();
            }
            shared->draft_step_tokens_device =
                static_cast<int32_t*>(step_view.release().data());
        }
        if (tp_rank == 0u) {
            const std::size_t prop_bytes =
                static_cast<std::size_t>(max_requests) * kMtpMaxDrafts * sizeof(int32_t);
            auto prop_view = rank_arena.allocate_aligned(prop_bytes, 256u);
            if (!prop_view.ok()) {
                (void)executor_shutdown(shared->executor);
                return prop_view.status();
            }
            shared->draft_proposals_device = static_cast<int32_t*>(prop_view.release().data());
            shared->draft_proposals_stride = max_requests;
            const std::size_t prop_elems =
                static_cast<std::size_t>(max_requests) * kMtpMaxDrafts;
            hipError_t perr = alloc_mapped_pinned_int32(
                prop_elems, shared->proposals_pinned, shared->proposals_pinned_device);
            if (perr != hipSuccess) {
                (void)executor_shutdown(shared->executor);
                return Status::hip_error("hipHostMalloc mtp shared proposals",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
            shared->proposals_pinned_elems = prop_elems;
        }
        shared->initialized = true;
        return shared;
    };

    auto split_result = split_draft_ranks(&target, extra_ranks, tp_hook);
    if (!split_result.ok()) return split_result.status();
    const bool split = split_result.value();
    if (share_draft || split) {
        auto shared = make_shared(input, arena, stream, options.local_kv_heads, 0u,
                                  split ? target.config.tp : nullptr);
        if (!shared.ok()) return shared.status();
        context.shared_draft = shared.release();
    }
    if (extra_ranks != nullptr) {
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.mtp_input == nullptr) continue;
            auto peer_scope = shelf::gpu::ScopedDevice::create(binding.device);
            if (!peer_scope.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return peer_scope.status();
            }
            auto peer_shared = make_shared(*binding.mtp_input, *binding.arena,
                                           binding.stream,
                                           binding.local_kv_heads, binding.tp_rank,
                                           binding.executor->config.tp);
            if (!peer_shared.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return peer_shared.status();
            }
            context.peer_shared_drafts.push_back(peer_shared.release());
        }
    }
    context.drafters.reserve(max_requests);
    for (uint32_t i = 0u; i < max_requests; ++i) {
        const bool build_coarse = !split && context.shared_draft == nullptr && i == 0u;
        auto drafter = create_mtp_slot(input, &target, target_gdn_pool, arena, stream,
            per_request, extra_ranks, tp_hook, split, context.shared_draft.get(),
            context.peer_shared_drafts, build_coarse);
        if (!drafter.ok()) {
            (void)shutdown_mtp_spec_batch_context(context);
            return drafter.status();
        }
        if (!split && context.shared_draft == nullptr && i > 0u &&
            context.drafters[0]->executor.head_screen_source != nullptr) {
            Executor& dst_ex = drafter.value()->executor;
            const Executor& src_ex = context.drafters[0]->executor;
            dst_ex.head_screen_codes = src_ex.head_screen_codes;
            dst_ex.head_screen_scales = src_ex.head_screen_scales;
            dst_ex.head_screen_source = src_ex.head_screen_source;
            dst_ex.head_screen_mode = src_ex.head_screen_mode;
            dst_ex.head_screen_hot = src_ex.head_screen_hot;
        }
        context.drafters.push_back(std::move(drafter.value()));
    }

    int rank0_device = 0;
    const hipError_t rank0_device_err = hipGetDevice(&rank0_device);
    if (rank0_device_err != hipSuccess) {
        return Status::hip_error("hipGetDevice", hipGetErrorString(rank0_device_err),
                                 __FILE__, __LINE__);
    }
    if (mtp_multi_rank_async_enabled() && context.shared_draft != nullptr &&
        !context.peer_shared_drafts.empty() && extra_ranks != nullptr) {
        std::vector<int> all_devices;
        std::vector<int> peer_devices;
        all_devices.reserve(1u + context.peer_shared_drafts.size());
        peer_devices.reserve(context.peer_shared_drafts.size());
        all_devices.push_back(rank0_device);
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.mtp_input == nullptr) continue;
            all_devices.push_back(binding.device);
            peer_devices.push_back(binding.device);
        }
        if (context.shared_draft->sharded_head.enabled) {
            Status sync_st = init_sharded_argmax_sync(context.sharded_argmax_sync, all_devices);
            if (!sync_st.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return sync_st;
            }
        }
        context.rank_workers.reset(new MtpRankWorkerPool(std::move(peer_devices)));
        Status started = context.rank_workers->start();
        if (!started.ok()) {
            (void)shutdown_mtp_spec_batch_context(context);
            return started;
        }
    }
    if (context.shared_draft != nullptr && context.drafters.front()->serial_verify) {
        MtpGdnRankState rank0;
        rank0.pool = &target_gdn_pool;
        rank0.stream = stream;
        rank0.device = rank0_device;
        rank0.target = &target;
        context.ranks.push_back(std::move(rank0));
        context.initialized = true;
        return context;
    }
    auto make_rank = [&](const state::GdnStatePool& pool, gpu::GpuArena& rank_arena,
                         hipStream_t rank_stream, int device,
                         Executor* executor) -> Result<MtpGdnRankState> {
        MtpGdnRankState state;
        state.pool = &pool;
        state.stream = rank_stream;
        state.device = device;
        state.target = executor;
        state.spec_pools = make_spec_pools(executor);
        auto spec_st = ::shelf::state::create_spec_state_history(
            rank_arena, state.spec_pools, spec_rows, false);
        if (!spec_st.ok()) return spec_st.status();
        state.spec_state = spec_st.release();
        auto history = create_gdn_spec_history(rank_arena, pool, spec_rows, false);
        if (!history.ok()) return history.status();
        state.history = history.release();
        const auto view = pool.device_view();
        const std::uint64_t rows = spec_rows;
        const std::uint64_t vdim = static_cast<std::uint64_t>(view.num_v_heads) * view.head_v;
        const std::uint64_t qkdim = static_cast<std::uint64_t>(view.num_v_heads) * view.head_k;
        state.compact_delta_layer_stride = rows * vdim;
        state.compact_k_layer_stride = rows * qkdim;
        state.compact_a_layer_stride = rows * view.num_v_heads;
        const std::size_t delta_bytes = static_cast<std::size_t>(view.num_gdn_states) *
            state.compact_delta_layer_stride * sizeof(float);
        const std::size_t k_bytes = static_cast<std::size_t>(view.num_gdn_states) *
            state.compact_k_layer_stride * sizeof(float);
        const std::size_t a_bytes = static_cast<std::size_t>(view.num_gdn_states) *
            state.compact_a_layer_stride * sizeof(float);
        auto delta = rank_arena.allocate_aligned(delta_bytes, 256u);
        if (!delta.ok()) return delta.status();
        state.compact_delta = static_cast<float*>(delta.release().data());
        auto kb = rank_arena.allocate_aligned(k_bytes, 256u);
        if (!kb.ok()) return kb.status();
        state.compact_k = static_cast<float*>(kb.release().data());
        auto ab = rank_arena.allocate_aligned(a_bytes, 256u);
        if (!ab.ok()) return ab.status();
        state.compact_a = static_cast<float*>(ab.release().data());
        state.gdn_key_heads = target_gdn_key_heads(
            executor,
            input.geometry.linear_num_key_heads != 0u
                ? input.geometry.linear_num_key_heads
                : 16u);
        return state;
    };

    auto rank0 = make_rank(target_gdn_pool, arena, stream, rank0_device, &target);
    if (!rank0.ok()) {
        (void)shutdown_mtp_spec_batch_context(context);
        return rank0.status();
    }
    context.ranks.push_back(std::move(rank0.value()));
    if (extra_ranks != nullptr) {
        for (const MtpGdnRankBinding& binding : *extra_ranks) {
            if (binding.pool == nullptr || binding.arena == nullptr) {
                (void)shutdown_mtp_spec_batch_context(context);
                return Status::invalid_argument("mtp batch rank binding is incomplete",
                                                __FILE__, __LINE__);
            }
            auto state = make_rank(*binding.pool, *binding.arena, binding.stream,
                                   binding.device, binding.executor);
            if (!state.ok()) {
                (void)shutdown_mtp_spec_batch_context(context);
                return state.status();
            }
            context.ranks.push_back(std::move(state.value()));
        }
    }
    context.initialized = true;
    return context;
}

Status shutdown_mtp_spec_batch_context(MtpSpecBatchContext& context) noexcept {
    Status first_error = Status::make_ok();
    if (context.batch_backend && context.mcu_batch_runtime) {
        first_error = context.batch_backend->shutdown(context);
        if (context.mcu_batch_runtime) return first_error;
    }
    context.rank_workers.reset();
    free_sharded_argmax_sync(context.sharded_argmax_sync);
    for (MtpGdnRankState& rank : context.ranks) {
        Status st = shutdown_gdn_spec_history(rank.history);
        if (first_error.ok() && !st.ok()) first_error = st;
        rank.compact_delta = nullptr;
        rank.compact_k = nullptr;
        rank.compact_a = nullptr;
    }
    context.ranks.clear();
    for (std::size_t i = context.drafters.size(); i-- > 0u;) {
        if (context.drafters[i] == nullptr) continue;
        Status st = mtp_drafter_shutdown(*context.drafters[i], context.drafters[i]->target_stream);
        if (first_error.ok() && !st.ok()) first_error = st;
        context.drafters[i].reset();
    }
    auto release_shared = [&](std::unique_ptr<MtpDraftShared>& shared) {
        if (shared == nullptr) return;
        if (shared->proposals_pinned != nullptr) {
            (void)hipHostFree(shared->proposals_pinned);
            shared->proposals_pinned = nullptr;
            shared->proposals_pinned_device = nullptr;
            shared->proposals_pinned_elems = 0u;
        }
        free_pinned_mask_staging(shared->mask_staging_pinned, shared->mask_staging_bytes);
        free_pinned_ring_staging(shared->ring_staging_pinned, shared->ring_staging_bytes);
        const int dev = shared->executor.input_hidden.physical_device();
        auto scope = gpu::ScopedDevice::create(dev);
        Status st = scope.ok() ? executor_shutdown(shared->executor) : scope.status();
        if (first_error.ok() && !st.ok()) first_error = st;
        shared.reset();
    };
    for (auto& shared : context.peer_shared_drafts) release_shared(shared);
    context.peer_shared_drafts.clear();
    release_shared(context.shared_draft);
    context.initialized = false;
    return first_error;
}

bool mtp_drafter_can_draft_now(const MtpDrafter& drafter) noexcept {
    if (!drafter.needs_block_align) return true;
    return drafter.window_tokens != 0u && drafter.ring_pages != 0u &&
           drafter.last_position % kDraftWindowBlockTokens == 0u;
}

static uint32_t requested_slot_drafts(const MtpDrafter& drafter, const MtpSpecBatchSlot& slot) {
    const uint32_t cap =
        slot.precomputed_drafts != nullptr ? drafter.verify_capacity : drafter.num_drafts;
    return slot.use_slot_drafts ? std::min(slot.num_drafts, cap) : cap;
}

static uint32_t available_drafts(MtpDrafter& drafter, const MtpSpecBatchSlot& slot) {
    const uint32_t requested = requested_slot_drafts(drafter, slot);
    if (!drafter.needs_block_align || requested == 0u) return requested;
    if (drafter.window_tokens == 0u || drafter.ring_pages == 0u ||
        drafter.last_position % kDraftWindowBlockTokens != 0u) return 0u;
    drafter.kv_valid_from = drafter.last_position;
    drafter.needs_block_align = false;
    return requested;
}

static void record_decode_gap(MtpDrafter& drafter, uint32_t position) {
    drafter.kv_valid_from = position;
    drafter.needs_block_align = true;
    if (drafter.sequence->position < drafter.sink_tokens) drafter.sink_valid = false;
}

Status mtp_draft_batch(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots,
    std::vector<MtpDraftResult>& plans,
    std::vector<char>& stopped,
    uint32_t& draft_forwards,
    bool has_copy_override = false) {
    if (context.shared_draft == nullptr) {
        return Status::invalid_state("mtp batch draft needs a shared executor", __FILE__,
                                     __LINE__);
    }
    const std::size_t count = slots.size();
    plans.assign(count, MtpDraftResult{});
    stopped.assign(count, 0);
    Executor& executor = context.shared_draft->executor;
    const hipStream_t stream = context.ranks.empty() ? nullptr
                                                     : context.ranks.front().stream;
    auto& sc = context.scratch;
    auto& first_tokens = sc.draft_first_tokens;
    auto& prefix_rows = sc.draft_prefix_rows;
    auto& first_prefix = sc.draft_first_prefix;
    auto& row_begin = sc.draft_row_begin;
    auto& active = sc.draft_active;
    auto& tokens = sc.draft_tokens;
    auto& row_counts = sc.draft_row_counts;
    auto& prefixes = sc.draft_prefixes;
    auto& first_hidden_copies = sc.draft_hidden_copies;
    if (first_tokens.size() < count) first_tokens.resize(count);
    prefix_rows.assign(count, 0u);
    first_prefix.assign(count, 0u);
    row_begin.assign(count, 0u);
    active.clear();
    tokens.clear();
    row_counts.clear();
    prefixes.clear();
    first_hidden_copies.clear();
    uint32_t max_drafts = 0u;
    const bool batch_first_hidden =
        context.peer_shared_drafts.empty() && executor.input_hidden.data<void>() != nullptr;

    for (std::size_t i = 0u; i < count; ++i) {
        const MtpSpecBatchSlot& slot = slots[i];
        MtpDrafter& drafter = *slot.drafter;
        if (!slot.ignore_eos && shelf::scheduling::is_stop_token(
                                   context.target->config.stop_tokens,
                                   slot.pending_token)) {
            stopped[i] = 1;
            plans[i].decode_only = true;
            continue;
        }
        const uint32_t position = slot.sequence->position;
        if (position != drafter.last_position + drafter.last_tokens.size()) {
            return Status::invalid_state("mtp draft: target sequence diverged from drafter",
                                         __FILE__, __LINE__);
        }
        const uint32_t room = position < drafter.max_seq_len
            ? drafter.max_seq_len - position
            : 0u;
        const uint32_t requested_drafts = available_drafts(drafter, slot);
        uint32_t drafts = std::min(requested_drafts, slot.remaining_tokens - 1u);
        if (room < 2u) drafts = 0u;
        else drafts = std::min(drafts, room - 1u);
        if (slot.page_tokens != 0u) {
            const uint32_t to_boundary =
                slot.page_tokens - position % slot.page_tokens - 1u;
            drafts = std::min(drafts, to_boundary);
        }
        plans[i].position = position;
        plans[i].drafts = drafts;
        if (drafts == 0u) {
            plans[i].decode_only = true;
            continue;
        }
        const uint32_t rows = position - drafter.last_position;
        if (rows == 0u || rows > drafter.last_tokens.size()) {
            return Status::invalid_state("mtp draft: invalid target prefix", __FILE__,
                                         __LINE__);
        }
        const uint32_t required_rewind = spec_pages_for_tokens(
            drafter.last_position, drafter.sequence->kv_pool()->page_tokens());
        Status rewind = rewind_sequences(drafter, drafter.last_position,
                                         required_rewind, stream);
        if (!rewind.ok()) return rewind;
        prefix_rows[i] = rows;
        first_prefix[i] = drafter.last_position;
        first_tokens[i].resize(rows);
        for (uint32_t r = 0u; r + 1u < rows; ++r)
            first_tokens[i][r] = drafter.last_tokens[r + 1u];
        first_tokens[i][rows - 1u] = slot.pending_token;
        active.push_back(i);
        if (drafts > max_drafts) max_drafts = drafts;
    }
    if (active.empty()) return Status::make_ok();

    if (active.size() > 1u) {
        std::sort(active.begin(), active.end(), [&](std::size_t a, std::size_t b) {
            if (prefix_rows[a] != prefix_rows[b]) return prefix_rows[a] > prefix_rows[b];
            return a < b;
        });
    }

    bool all_precomputed = true;
    bool any_precomputed = false;
    bool uniform_drafts = true;
    bool any_boundary_due = false;
    uint32_t token_offset = 0u;
    bool all_peers_batch_hidden = batch_first_hidden && !context.peer_shared_drafts.empty();
    if (all_peers_batch_hidden) {
        for (std::size_t r = 0u; r < context.peer_shared_drafts.size() && all_peers_batch_hidden; ++r) {
            if (context.peer_shared_drafts[r]->executor.input_hidden.data<void>() == nullptr) {
                all_peers_batch_hidden = false;
                break;
            }
            for (std::size_t i : active) {
                const MtpDrafter& d = *slots[i].drafter;
                if (r >= d.peers.size() || d.peers[r].owner == nullptr ||
                    d.peers[r].owner->hidden_cache.ndim() == 0u ||
                    d.peers[r].owner->hidden_cache.data<void>() == nullptr ||
                    prefix_rows[i] > d.peers[r].owner->hidden_cache.dim(0)) {
                    all_peers_batch_hidden = false;
                    break;
                }
            }
        }
    }
    for (std::size_t i : active) {
        const MtpSpecBatchSlot& slot = slots[i];
        MtpDrafter& drafter = *slot.drafter;
        const uint32_t rows = prefix_rows[i];
        row_begin[i] = token_offset;
        token_offset += rows;
        if (slot.precomputed_drafts == nullptr) all_precomputed = false;
        else any_precomputed = true;
        if (plans[i].drafts != max_drafts) uniform_drafts = false;
        if (slot.boundary_capture != nullptr &&
            slot.boundary_capture->capture != nullptr &&
            slot.page_tokens != 0u &&
            plans[i].position % slot.page_tokens == 0u) {
            any_boundary_due = true;
        }
        tokens.insert(tokens.end(), first_tokens[i].begin(), first_tokens[i].end());
        row_counts.push_back(rows);
        prefixes.push_back(first_prefix[i]);
        if (batch_first_hidden && (drafter.peers.empty() || all_peers_batch_hidden)) {
            const std::size_t row_bytes = drafter.hidden_width * sizeof(bf16_t);
            first_hidden_copies.push_back(DeviceCopyRange{
                static_cast<uint8_t*>(executor.input_hidden.data<void>()) +
                    static_cast<std::size_t>(row_begin[i]) * row_bytes,
                drafter.hidden_cache.data<void>(),
                static_cast<std::size_t>(rows) * row_bytes,
            });
        } else {
            Status copy = copy_hidden_to_all(drafter, drafter.hidden_cache, 0u, rows,
                                               stream, row_begin[i]);
            if (!copy.ok()) return copy;
        }
    }
    if (!first_hidden_copies.empty()) {
        Status copy = copy_device_ranges_batch(
            first_hidden_copies.data(), static_cast<uint32_t>(first_hidden_copies.size()), stream);
        if (!copy.ok()) return copy;
        if (all_peers_batch_hidden) {
            for (std::size_t r = 0u; r < context.peer_shared_drafts.size(); ++r) {
                const MtpDraftPeer& peer0 = slots[active.front()].drafter->peers[r];
                auto scope = shelf::gpu::ScopedDevice::create(peer0.device);
                if (!scope.ok()) return scope.status();
                sc.copy_ranges.clear();
                auto* peer_dst = static_cast<uint8_t*>(
                    context.peer_shared_drafts[r]->executor.input_hidden.data<void>());
                for (std::size_t i : active) {
                    const MtpDrafter& d = *slots[i].drafter;
                    const std::size_t row_bytes = d.hidden_width * sizeof(bf16_t);
                    sc.copy_ranges.push_back(DeviceCopyRange{
                        peer_dst + static_cast<std::size_t>(row_begin[i]) * row_bytes,
                        d.peers[r].owner->hidden_cache.data<void>(),
                        static_cast<std::size_t>(prefix_rows[i]) * row_bytes,
                    });
                }
                Status pcopy = copy_device_ranges_batch(
                    sc.copy_ranges.data(), static_cast<uint32_t>(sc.copy_ranges.size()),
                    peer0.stream);
                if (!pcopy.ok()) return pcopy;
            }
        }
    }

    const SpecCouplingPolicy coupling_policy = resolve_spec_coupling_policy();
    bool batch_auto_eligible = true;
    if (coupling_policy.is_auto()) {
        std::vector<scheduling::SamplingConfig> non_stopped_samplings;
        non_stopped_samplings.reserve(count);
        for (std::size_t i = 0u; i < count; ++i) {
            if (stopped[i] != 0) continue;
            non_stopped_samplings.push_back(slots[i].drafter->sampling);
        }
        batch_auto_eligible =
            mtp_batch_auto_coupling_eligible(non_stopped_samplings, coupling_policy,
                                             has_copy_override) &&
            mtp_partitioned_topk_ready(executor, non_stopped_samplings.front().top_k) &&
            mtp_partitioned_topk_ready(*context.target, non_stopped_samplings.front().top_k);
    }
    bool any_coupled_draft = false;
    for (std::size_t i : active) {
        const auto& d = *slots[i].drafter;
        plans[i].coupled = mtp_coupling_eligible(
            d.sampling, coupling_policy, d.configured_drafts,
            context.shared_draft->sharded_head.enabled,
            d.tp_hook != nullptr || !context.peer_shared_drafts.empty() ||
                !context.target->tp_schedules.empty(),
            d.serial_verify, slots[i].precomputed_drafts != nullptr);
        if (coupling_policy.is_auto() && !plans[i].coupled) {
            batch_auto_eligible = false;
        }
        any_coupled_draft |= plans[i].coupled;
    }
    if (coupling_policy.is_auto() && !batch_auto_eligible) {
        for (std::size_t i : active) {
            plans[i].coupled = false;
        }
        any_coupled_draft = false;
    }

    auto build_depth_batch = [&](const std::vector<std::size_t>& depth_active,
                                 const int32_t* token_ptr,
                                 uint32_t token_count,
                                 ::shelf::runtime::TokenIdsLocation token_location,
                                 const std::vector<uint32_t>& depth_row_counts,
                                 const std::vector<uint32_t>& depth_prefixes,
                                 bool force_prefill,
                                 bool compute_logits,
                                 uint32_t staging_slot,
                                 std::vector<ScheduledRequest>& requests,
                                 ScheduledBatch& batch,
                                 ::shelf::runtime::ExecuteBatchOptions& options,
                                 uint32_t depth_idx = 0u) -> Status {
        requests.clear();
        requests.reserve(depth_active.size());
        uint32_t token_begin = 0u;
        for (std::size_t b = 0u; b < depth_active.size(); ++b) {
            const std::size_t i = depth_active[b];
            const MtpDrafter& d = *slots[i].drafter;
            ScheduledRequest req;
            req.sequence = d.sequence.get();
            req.handle = d.sequence->request_handle();
            req.execution_class = !force_prefill && depth_row_counts[b] == 1u
                ? ::shelf::runtime::ExecutionClass::DECODE
                : ::shelf::runtime::ExecutionClass::PREFILL;
            req.token_begin = token_begin;
            req.num_tokens = depth_row_counts[b];
            req.prefix_tokens = depth_prefixes[b];
            req.compute_logits = compute_logits;
            req.sample = compute_logits;
            req.num_output_rows = 1u;
            if (compute_logits && plans[i].coupled) {
                req.mtp_coupled = true;
                req.sampling = build_gumbel_drafter_sampling(
                    d.sampling, coupling_policy, SpecCouplingBackend::Mtp);
                req.sampling_index = spec_step_sample_index(d.sample_index, depth_idx);
            }
            requests.push_back(req);
            token_begin += depth_row_counts[b];
        }
        batch = ScheduledBatch{};
        batch.token_ids = token_ptr;
        batch.token_ids_location = token_location;
        batch.requests = requests;
        batch.num_tokens = token_count;
        batch.num_requests = static_cast<uint32_t>(requests.size());
        batch.num_decode_requests = 0u;
        batch.num_prefill_requests = 0u;
        for (const auto& req : requests) {
            if (req.execution_class == ::shelf::runtime::ExecutionClass::DECODE)
                ++batch.num_decode_requests;
            else
                ++batch.num_prefill_requests;
        }
        batch.num_verify_requests = 0u;
        batch.sampled_ids_only = !context.shared_draft->sharded_head.enabled && !mtp_top2_enabled();
        bool all_ones = true;
        for (std::size_t b = 0u; b < depth_active.size(); ++b) {
            if (!draft_window_mask_is_all_ones(
                    *slots[depth_active[b]].drafter, depth_prefixes[b],
                    depth_row_counts[b])) {
                all_ones = false;
                break;
            }
        }
        if (!all_ones && token_count != 0u) {
            const uint32_t mask_bytes = context.drafters.empty() ? 0u : context.drafters.front()->mask_bytes;
            void* dst = executor.input_mask.data<void>();
            if (dst != nullptr && mask_bytes != 0u) {
                const std::size_t total_bytes =
                    static_cast<std::size_t>(token_count) * mask_bytes;
                auto fill_into = [&](std::uint8_t* buffer) {
                    std::memset(buffer, 0, total_bytes);
                    uint32_t row_off = 0u;
                    for (std::size_t b = 0u; b < depth_active.size(); ++b) {
                        const MtpDrafter& d = *slots[depth_active[b]].drafter;
                        if (d.window_tokens == 0u) {
                            std::memset(
                                buffer + static_cast<std::size_t>(row_off) * mask_bytes,
                                0xFF, static_cast<std::size_t>(depth_row_counts[b]) * mask_bytes);
                        } else {
                            fill_draft_window_mask_rows(
                                buffer + static_cast<std::size_t>(row_off) * mask_bytes,
                                mask_bytes, d.sink_tokens, d.window_tokens, depth_prefixes[b],
                                depth_row_counts[b], d.kv_valid_from, d.sink_valid);
                        }
                        row_off += depth_row_counts[b];
                    }
                };
                Status alloc = ensure_pinned_mask_staging(
                    context.shared_draft->mask_staging_pinned,
                    context.shared_draft->mask_staging_bytes, total_bytes);
                if (!alloc.ok()) return alloc;
                uint8_t* pinned =
                    context.shared_draft->mask_staging_pinned[staging_slot & 1u];
                fill_into(pinned);
                Status st = upload_window_mask(
                    *slots[depth_active.front()].drafter, {pinned, total_bytes}, stream, false);
                if (!st.ok()) return st;
            }
        }
        const bool allow_graph =
            !force_prefill || depth_active.size() <= 4u || mtp_draft0_graph_enabled();
        options = ::shelf::runtime::ExecuteBatchOptions{};
        options.use_verify_graph =
            compute_logits && allow_graph && token_count <= 64u && depth_active.size() <= 16u;
        options.mask_all_ones = all_ones;
        options.staging_slot = staging_slot & 1u;
        options.require_exact_logits = !compute_logits;
        return Status::make_ok();
    };
    auto submit_depth = [&](const std::vector<std::size_t>& depth_active,
                            const int32_t* token_ptr,
                            uint32_t token_count,
                            ::shelf::runtime::TokenIdsLocation token_location,
                            const std::vector<uint32_t>& depth_row_counts,
                            const std::vector<uint32_t>& depth_prefixes,
                            bool force_prefill,
                            bool compute_logits,
                            uint32_t staging_slot,
                            uint32_t depth_idx = 0u) -> Result<PendingBatch> {
        ScheduledBatch batch;
        ::shelf::runtime::ExecuteBatchOptions options;
        Status built = build_depth_batch(depth_active, token_ptr, token_count, token_location,
                                         depth_row_counts, depth_prefixes, force_prefill,
                                         compute_logits, staging_slot, sc.draft_requests,
                                         batch, options, depth_idx);
        if (!built.ok()) return built;
        return submit_batch(executor, batch, stream, options);
    };
    auto execute_depth = [&](const std::vector<std::size_t>& depth_active,
                             const int32_t* token_ptr,
                             uint32_t token_count,
                             ::shelf::runtime::TokenIdsLocation token_location,
                             const std::vector<uint32_t>& depth_row_counts,
                             const std::vector<uint32_t>& depth_prefixes,
                             bool force_prefill,
                             bool compute_logits = true,
                             uint32_t depth_idx = 0u)
        -> Result<BatchExecutionOutput> {
        ScheduledBatch batch;
        ::shelf::runtime::ExecuteBatchOptions options;
        Status built = build_depth_batch(depth_active, token_ptr, token_count, token_location,
                                         depth_row_counts, depth_prefixes, force_prefill,
                                         compute_logits, 0u, sc.draft_requests, batch, options,
                                         depth_idx);
        if (!built.ok()) return built;
        if (context.peer_shared_drafts.empty()) {
            return execute_batch(executor, batch, stream, options);
        }
        auto* hook = context.drafters.empty()
            ? nullptr
            : context.drafters.front()->tp_hook;
        if (hook == nullptr) {
            return Status::invalid_state("mtp batch peers need a tp coordinator",
                                         __FILE__, __LINE__);
        }
        std::vector<::shelf::runtime::TpAuxRank> aux;
        aux.reserve(1u + context.peer_shared_drafts.size());
        ::shelf::runtime::TpAuxRank leader;
        leader.executor = &executor;
        leader.sequences.reserve(depth_active.size());
        for (std::size_t i : depth_active)
            leader.sequences.push_back(slots[i].drafter->sequence.get());
        aux.push_back(std::move(leader));
        for (std::size_t r = 0u; r < context.peer_shared_drafts.size(); ++r) {
            ::shelf::runtime::TpAuxRank peer;
            peer.executor = &context.peer_shared_drafts[r]->executor;
            peer.sequences.reserve(depth_active.size());
            for (std::size_t i : depth_active) {
                const MtpDrafter& leader_drafter = *slots[i].drafter;
                peer.sequences.push_back(leader_drafter.peers[r].sequence);
            }
            aux.push_back(std::move(peer));
        }
        auto res = ::shelf::runtime::detail::execute_aux_ranks(*hook, batch, aux, options);
        if (!res.ok()) return res;
        if (compute_logits && context.shared_draft->sharded_head.enabled) {
            const uint32_t num_ranks = 1u + static_cast<uint32_t>(context.peer_shared_drafts.size());
            std::array<const Executor*, ::shelf::kernel::kMtpMaxShardedRanks> execs{};
            std::array<const MtpShardedHeadInfo*, ::shelf::kernel::kMtpMaxShardedRanks> infos{};
            std::array<int, ::shelf::kernel::kMtpMaxShardedRanks> devs{};
            execs[0] = &executor;
            infos[0] = &context.shared_draft->sharded_head;
            devs[0] = slots[depth_active.front()].drafter->target_device;
            for (std::size_t r = 0u; r < context.peer_shared_drafts.size(); ++r) {
                execs[r + 1u] = &context.peer_shared_drafts[r]->executor;
                infos[r + 1u] = &context.peer_shared_drafts[r]->sharded_head;
                devs[r + 1u] = slots[depth_active.front()].drafter->peers[r].device;
            }
            Status red = reduce_sharded_sampled_tokens_host(
                execs.data(), infos.data(), devs.data(), num_ranks,
                static_cast<uint32_t>(depth_active.size()),
                res.value().sampled_tokens.data<int32_t>(), stream);
            if (!red.ok()) return red;
        }
        return res;
    };
    auto copy_sampled_host = [](const gpu::Tensor& tensor, std::size_t n)
        -> Result<std::vector<int32_t>> {
        std::vector<int32_t> sampled(n, -1);
        const hipError_t err = hipMemcpy(
            sampled.data(), tensor.data<int32_t>(), n * sizeof(int32_t),
            hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            return Status::hip_error("mtp batch draft sample copy",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return sampled;
    };

    const bool all_single_row = std::all_of(
        row_counts.begin(), row_counts.end(), [](uint32_t r) { return r == 1u; });
    const bool multi_rank_pipeline =
        !any_coupled_draft &&
        mtp_multi_rank_async_enabled() &&
        !all_precomputed && !any_precomputed && uniform_drafts &&
        !any_boundary_due && !executor.cpu_moe &&
        (executor.tp_schedules.empty() ||
         executor.tp_barrier != nullptr) &&
        !context.peer_shared_drafts.empty() &&
        context.rank_workers != nullptr &&
        context.shared_draft->proposals_pinned != nullptr &&
        context.shared_draft->draft_step_tokens_device != nullptr &&
        active.size() <= ::shelf::kernel::kMtpBatchOpMaxEntries &&
        max_drafts > 0u;
    if (multi_rank_pipeline) {
        const uint32_t num_ranks = 1u + static_cast<uint32_t>(context.peer_shared_drafts.size());
        std::array<MultiRankDraftRankView, ::shelf::kernel::kMtpMaxShardedRanks> rank_views{};
        std::array<std::array<const state::PagedSequenceState*, ::shelf::kernel::kMtpBatchOpMaxEntries>,
                   ::shelf::kernel::kMtpMaxShardedRanks> seq_storage{};
        std::array<const state::PagedSequenceState* const*, ::shelf::kernel::kMtpMaxShardedRanks> seq_rows{};
        std::array<const MtpDrafter*, ::shelf::kernel::kMtpBatchOpMaxEntries> mask_drafters{};
        std::array<uint32_t, ::shelf::kernel::kMtpBatchOpMaxEntries> d0_src_rows{};
        std::array<uint32_t, ::shelf::kernel::kMtpBatchOpMaxEntries> base_positions{};

        const MtpDrafter& ref0 = *slots[active.front()].drafter;
        rank_views[0] = MultiRankDraftRankView{
            &executor,
            &context.shared_draft->sharded_head,
            context.shared_draft->draft_step_tokens_device,
            stream,
            ref0.target_device,
            ref0.wide_hidden,
        };
        for (std::size_t r = 0u; r < context.peer_shared_drafts.size(); ++r) {
            const MtpDraftPeer& peer0 = ref0.peers[r];
            rank_views[r + 1u] = MultiRankDraftRankView{
                &context.peer_shared_drafts[r]->executor,
                &context.peer_shared_drafts[r]->sharded_head,
                context.peer_shared_drafts[r]->draft_step_tokens_device,
                peer0.stream,
                peer0.device,
                peer0.owner->wide_hidden,
            };
        }
        for (std::size_t b = 0u; b < active.size(); ++b) {
            const std::size_t i = active[b];
            const MtpDrafter& d = *slots[i].drafter;
            mask_drafters[b] = &d;
            d0_src_rows[b] = d.wide_hidden ? (row_begin[i] + prefix_rows[i] - 1u)
                                           : static_cast<uint32_t>(b);
            base_positions[b] = plans[i].position;
            seq_storage[0][b] = d.sequence.get();
            for (std::size_t r = 0u; r < context.peer_shared_drafts.size(); ++r) {
                seq_storage[r + 1u][b] = d.peers[r].sequence;
            }
        }
        for (uint32_t r = 0u; r < num_ranks; ++r) {
            seq_rows[r] = seq_storage[r].data();
        }
        MultiRankAsyncDraftPlan plan{};
        plan.ranks = rank_views.data();
        plan.num_ranks = num_ranks;
        plan.rank_sequences = seq_rows.data();
        plan.mask_drafters = mask_drafters.data();
        plan.mask_staging_pinned = &context.shared_draft->mask_staging_pinned;
        plan.mask_staging_bytes = &context.shared_draft->mask_staging_bytes;
        plan.mask_bytes = ref0.mask_bytes;
        plan.active_count = static_cast<uint32_t>(active.size());
        plan.max_drafts = max_drafts;
        plan.row_bytes = static_cast<uint32_t>(ref0.hidden_width * sizeof(bf16_t));
        plan.d0_tokens = tokens.data();
        plan.d0_token_count = static_cast<uint32_t>(tokens.size());
        plan.d0_row_counts = row_counts.data();
        plan.d0_prefixes = prefixes.data();
        plan.d0_src_rows = d0_src_rows.data();
        plan.base_positions = base_positions.data();
        plan.d0_force_prefill = !all_single_row;
        plan.proposals_pinned = context.shared_draft->proposals_pinned;
        plan.proposals_pinned_device = context.shared_draft->proposals_pinned_device;
        plan.proposals_stride = context.shared_draft->draft_proposals_stride;
        plan.sharded_sync = &context.sharded_argmax_sync;
        plan.workers = context.rank_workers.get();
        plan.draft_forwards = &draft_forwards;
        Status st = run_multi_rank_async_draft_pipeline(plan);
        if (!st.ok()) return st;
        const int32_t* pinned = context.shared_draft->proposals_pinned;
        const uint32_t stride = context.shared_draft->draft_proposals_stride;
        for (uint32_t depth = 0u; depth < max_drafts; ++depth) {
            for (std::size_t b = 0u; b < active.size(); ++b) {
                plans[active[b]].proposals[depth] =
                    pinned[static_cast<std::size_t>(depth) * stride + b];
            }
        }
        return Status::make_ok();
    }
    const bool device_pipeline =
        !all_precomputed && !any_precomputed && uniform_drafts &&
        context.peer_shared_drafts.empty() &&
        context.shared_draft->draft_proposals_device != nullptr &&
        context.shared_draft->draft_step_tokens_device != nullptr &&
        max_drafts > 0u;
    if (device_pipeline && !executor.cpu_moe && !any_boundary_due &&
        context.shared_draft->proposals_pinned != nullptr) {
        int32_t* step_dev = context.shared_draft->draft_step_tokens_device;
        int32_t* pinned = context.shared_draft->proposals_pinned;
        const uint32_t stride = context.shared_draft->draft_proposals_stride;
        const std::size_t active_bytes = active.size() * sizeof(int32_t);
        auto check_async_slot0 = [&]() -> Status {
            const auto* host_status =
                static_cast<const uint32_t*>(executor.host_status_staging);
            if (host_status != nullptr &&
                host_status[0] !=
                    static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)) {
                return Status::invalid_state(
                    "mtp pipelined batch draft did not complete", __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
        auto first_pending = submit_depth(
            active, tokens.data(), static_cast<uint32_t>(tokens.size()),
            ::shelf::runtime::TokenIdsLocation::Host, row_counts, prefixes,
            !all_single_row, true, 0u, 0u);
        if (!first_pending.ok()) {
            (void)hipStreamSynchronize(stream);
            return first_pending.status();
        }
        DraftPipelineGuard pipeline{executor, stream};
        ++draft_forwards;
        const int32_t* d0_sampled =
            first_pending.value().output.sampled_tokens.data<int32_t>();
        if (max_drafts == 1u) {
            hipError_t err = hipMemcpyAsync(
                pinned, d0_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft pinned proposal d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            auto completed = complete_batch(executor, std::move(first_pending.value()), stream);
            if (!completed.ok()) return completed.status();
            for (std::size_t b = 0u; b < active.size(); ++b) {
                plans[active[b]].proposals[0] = pinned[b];
            }
        } else {
            int32_t* pinned_dev = context.shared_draft->proposals_pinned_device;
            const bool fused_handoff =
                pinned_dev != nullptr &&
                executor.input_hidden.data<void>() != nullptr &&
                active.size() <= ::shelf::kernel::kMtpBatchOpMaxEntries;
            const uint32_t row_bytes = static_cast<uint32_t>(
                slots[active[0]].drafter->hidden_width * sizeof(bf16_t));
            if (fused_handoff) {
                ::shelf::kernel::MtpDepthHandoffArgs h{};
                h.sampled_in = d0_sampled;
                h.step_tokens_out = step_dev;
                h.proposals_out = pinned_dev;
                h.hidden_src = static_cast<const uint8_t*>(
                    executor.normed_token_hidden.data<void>());
                h.hidden_dst = static_cast<uint8_t*>(executor.input_hidden.data<void>());
                h.count = static_cast<uint32_t>(active.size());
                h.row_bytes = row_bytes;
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    const std::size_t i = active[b];
                    h.src_rows[b] = row_begin[i] + prefix_rows[i] - 1u;
                }
                Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                if (!hst.ok()) return hst;
            } else {
                hipError_t err = hipMemcpyAsync(
                    pinned, d0_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch draft pinned proposal d2h",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                err = hipMemcpyAsync(step_dev, d0_sampled, active_bytes,
                                     hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch draft step token copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                if (executor.input_hidden.data<void>() != nullptr && !active.empty()) {
                    sc.copy_ranges.clear();
                    auto* dst_base = static_cast<uint8_t*>(executor.input_hidden.data<void>());
                    const auto* src_base =
                        static_cast<const uint8_t*>(executor.normed_token_hidden.data<void>());
                    for (std::size_t b = 0u; b < active.size(); ++b) {
                        const std::size_t i = active[b];
                        const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                        sc.copy_ranges.push_back(DeviceCopyRange{
                            dst_base + b * row_bytes,
                            src_base + static_cast<std::size_t>(source_row) * row_bytes,
                            row_bytes,
                        });
                    }
                    Status copy = copy_device_ranges_batch(
                        sc.copy_ranges.data(), static_cast<uint32_t>(sc.copy_ranges.size()),
                        stream);
                    if (!copy.ok()) return copy;
                } else {
                    for (std::size_t b = 0u; b < active.size(); ++b) {
                        const std::size_t i = active[b];
                        const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                        Status copy = copy_hidden_to_input(
                            *slots[i].drafter, executor.normed_token_hidden, source_row, 1u,
                            stream, static_cast<uint32_t>(b));
                        if (!copy.ok()) return copy;
                    }
                }
            }
            Status rel0 = release_pending_batch_async(executor, std::move(first_pending.value()));
            if (!rel0.ok()) return rel0;
            bool slot0_unverified = true;
            row_counts.assign(active.size(), 1u);
            for (uint32_t depth = 1u; depth < max_drafts; ++depth) {
                const uint32_t slot_idx = depth & 1u;
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    prefixes[b] = plans[active[b]].position + depth - 1u;
                }
                auto depth_pending = submit_depth(
                    active, step_dev, static_cast<uint32_t>(active.size()),
                    ::shelf::runtime::TokenIdsLocation::Device, row_counts, prefixes,
                    false, true, slot_idx, depth);
                if (!depth_pending.ok()) return depth_pending.status();
                ++draft_forwards;
                const int32_t* dd_sampled =
                    depth_pending.value().output.sampled_tokens.data<int32_t>();
                const bool sync_now = (depth + 1u == max_drafts) || (slot_idx == 1u);
                if (depth + 1u < max_drafts) {
                    if (fused_handoff) {
                        ::shelf::kernel::MtpDepthHandoffArgs h{};
                        h.sampled_in = dd_sampled;
                        h.step_tokens_out = step_dev;
                        h.proposals_out =
                            pinned_dev + static_cast<std::size_t>(depth) * stride;
                        h.hidden_src = static_cast<const uint8_t*>(
                            executor.normed_token_hidden.data<void>());
                        h.hidden_dst = static_cast<uint8_t*>(executor.input_hidden.data<void>());
                        h.count = static_cast<uint32_t>(active.size());
                        h.row_bytes = row_bytes;
                        for (std::size_t b = 0u; b < active.size(); ++b) {
                            h.src_rows[b] = static_cast<uint32_t>(b);
                        }
                        Status hst = ::shelf::kernel::launch_mtp_depth_handoff(h, stream);
                        if (!hst.ok()) return hst;
                    } else {
                        hipError_t err = hipMemcpyAsync(
                            pinned + static_cast<std::size_t>(depth) * stride,
                            dd_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp batch draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                        err = hipMemcpyAsync(step_dev, dd_sampled, active_bytes,
                                             hipMemcpyDeviceToDevice, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp batch draft step token copy",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                        if (executor.input_hidden.data<void>() != nullptr && !active.empty()) {
                            const std::size_t total_copy_bytes =
                                active.size() * row_bytes;
                            err = hipMemcpyAsync(
                                executor.input_hidden.data<void>(),
                                executor.normed_token_hidden.data<void>(),
                                total_copy_bytes, hipMemcpyDeviceToDevice, stream);
                            if (err != hipSuccess) {
                                return Status::hip_error("mtp batch draft hidden copy",
                                                         hipGetErrorString(err), __FILE__,
                                                         __LINE__);
                            }
                        } else {
                            for (std::size_t b = 0u; b < active.size(); ++b) {
                                const std::size_t i = active[b];
                                Status copy = copy_hidden_to_input(
                                    *slots[i].drafter, executor.normed_token_hidden,
                                    static_cast<uint32_t>(b), 1u, stream,
                                    static_cast<uint32_t>(b));
                                if (!copy.ok()) return copy;
                            }
                        }
                    }
                }
                if (sync_now) {
                    if (depth + 1u == max_drafts) {
                        hipError_t err = hipMemcpyAsync(
                            pinned + static_cast<std::size_t>(depth) * stride,
                            dd_sampled, active_bytes, hipMemcpyDeviceToHost, stream);
                        if (err != hipSuccess) {
                            return Status::hip_error("mtp batch draft pinned proposal d2h",
                                                     hipGetErrorString(err), __FILE__, __LINE__);
                        }
                    }
                    auto completed =
                        complete_batch(executor, std::move(depth_pending.value()), stream);
                    if (!completed.ok()) return completed.status();
                    if (slot0_unverified) {
                        Status st = check_async_slot0();
                        if (!st.ok()) return st;
                        slot0_unverified = false;
                    }
                } else {
                    Status rel = release_pending_batch_async(executor, std::move(depth_pending.value()));
                    if (!rel.ok()) return rel;
                    slot0_unverified = true;
                }
            }
            for (uint32_t depth = 0u; depth < max_drafts; ++depth) {
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    plans[active[b]].proposals[depth] =
                        pinned[static_cast<std::size_t>(depth) * stride + b];
                }
            }
        }
        pipeline.completed = true;
        return Status::make_ok();
    }
    auto first = execute_depth(
        active, tokens.data(), static_cast<uint32_t>(tokens.size()),
        ::shelf::runtime::TokenIdsLocation::Host, row_counts, prefixes, !all_single_row,
        !all_precomputed);
    if (!first.ok()) return first.status();
    ++draft_forwards;
    if (device_pipeline) {
        int32_t* prop_dev = context.shared_draft->draft_proposals_device;
        int32_t* step_dev = context.shared_draft->draft_step_tokens_device;
        const uint32_t stride = context.shared_draft->draft_proposals_stride;
        const std::size_t active_bytes = active.size() * sizeof(int32_t);
        if (max_drafts == 1u) {
            auto sampled = copy_sampled_host(first.value().sampled_tokens, active.size());
            if (!sampled.ok()) return sampled.status();
            for (std::size_t b = 0u; b < active.size(); ++b) {
                plans[active[b]].proposals[0] = sampled.value()[b];
            }
            for (std::size_t i = 0u; i < count; ++i) {
                if (!stopped[i] && !plans[i].decode_only)
                    capture_mtp_draft_boundary(*slots[i].drafter, slots[i].boundary_capture,
                                               plans[i].position, slots[i].page_tokens, stream);
            }
        } else {
            hipError_t err = hipMemcpyAsync(
                prop_dev, first.value().sampled_tokens.data<int32_t>(), active_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft device proposal copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                step_dev, first.value().sampled_tokens.data<int32_t>(), active_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft step token copy",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            for (std::size_t b = 0u; b < active.size(); ++b) {
                const std::size_t i = active[b];
                const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                Status copy = copy_hidden_to_all(
                    *slots[i].drafter, executor.normed_token_hidden, source_row, 1u, stream,
                    static_cast<uint32_t>(b));
                if (!copy.ok()) return copy;
            }
            for (std::size_t i = 0u; i < count; ++i) {
                if (!stopped[i] && !plans[i].decode_only)
                    capture_mtp_draft_boundary(*slots[i].drafter, slots[i].boundary_capture,
                                               plans[i].position, slots[i].page_tokens, stream);
            }
            row_counts.assign(active.size(), 1u);
            for (uint32_t depth = 1u; depth < max_drafts; ++depth) {
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    prefixes[b] = plans[active[b]].position + depth - 1u;
                }
                auto sampled = execute_depth(
                    active, step_dev, static_cast<uint32_t>(active.size()),
                    ::shelf::runtime::TokenIdsLocation::Device, row_counts, prefixes, false, true,
                    depth);
                if (!sampled.ok()) return sampled.status();
                ++draft_forwards;
                err = hipMemcpyAsync(
                    prop_dev + static_cast<std::size_t>(depth) * stride,
                    sampled.value().sampled_tokens.data<int32_t>(), active_bytes,
                    hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch draft device proposal copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                if (depth + 1u < max_drafts) {
                    err = hipMemcpyAsync(
                        step_dev, sampled.value().sampled_tokens.data<int32_t>(), active_bytes,
                        hipMemcpyDeviceToDevice, stream);
                    if (err != hipSuccess) {
                        return Status::hip_error("mtp batch draft step token copy",
                                                 hipGetErrorString(err), __FILE__, __LINE__);
                    }
                    for (std::size_t b = 0u; b < active.size(); ++b) {
                        const std::size_t i = active[b];
                        Status copy = copy_hidden_to_all(
                            *slots[i].drafter, executor.normed_token_hidden,
                            static_cast<uint32_t>(b), 1u, stream,
                            static_cast<uint32_t>(b));
                        if (!copy.ok()) return copy;
                    }
                }
            }
            const std::size_t total_elems =
                static_cast<std::size_t>(max_drafts - 1u) * stride + active.size();
            std::vector<int32_t> host_proposals(total_elems, -1);
            err = hipMemcpy(host_proposals.data(), prop_dev,
                            total_elems * sizeof(int32_t), hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch draft proposals d2h",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            for (uint32_t depth = 0u; depth < max_drafts; ++depth) {
                for (std::size_t b = 0u; b < active.size(); ++b) {
                    plans[active[b]].proposals[depth] =
                        host_proposals[static_cast<std::size_t>(depth) * stride + b];
                }
            }
        }
    } else {
        std::vector<int32_t> first_sampled;
        if (!all_precomputed) {
            auto sampled = copy_sampled_host(first.value().sampled_tokens, active.size());
            if (!sampled.ok()) return sampled.status();
            first_sampled = sampled.release();
        }
        for (std::size_t b = 0u; b < active.size(); ++b) {
            const std::size_t i = active[b];
            if (slots[i].precomputed_drafts != nullptr) {
                std::copy_n(slots[i].precomputed_drafts, plans[i].drafts,
                            plans[i].proposals.begin());
                continue;
            }
            plans[i].proposals[0] = first_sampled[b];
            if (1u < plans[i].drafts) {
                const uint32_t source_row = row_begin[i] + prefix_rows[i] - 1u;
                Status copy = copy_hidden_to_all(
                    *slots[i].drafter, executor.normed_token_hidden, source_row, 1u, stream,
                    static_cast<uint32_t>(i));
                if (!copy.ok()) return copy;
            }
        }
        for (std::size_t i = 0u; i < count; ++i) {
            if (!stopped[i] && !plans[i].decode_only)
                capture_mtp_draft_boundary(*slots[i].drafter, slots[i].boundary_capture,
                                           plans[i].position, slots[i].page_tokens, stream);
        }
        for (uint32_t depth = 1u; depth < max_drafts; ++depth) {
            active.clear();
            tokens.clear();
            row_counts.clear();
            prefixes.clear();
            for (std::size_t i = 0u; i < count; ++i) {
                if (plans[i].decode_only || slots[i].precomputed_drafts != nullptr ||
                    depth >= plans[i].drafts) {
                    continue;
                }
                active.push_back(i);
                tokens.push_back(plans[i].proposals[depth - 1u]);
                row_counts.push_back(1u);
                prefixes.push_back(plans[i].position + depth - 1u);
            }
            if (active.empty()) break;
            for (std::size_t b = 0u; b < active.size(); ++b) {
                const std::size_t i = active[b];
                if (i == b) continue;
                Status compact = copy_hidden_to_all(
                    *slots[i].drafter, executor.input_hidden, static_cast<uint32_t>(i), 1u,
                    stream, static_cast<uint32_t>(b));
                if (!compact.ok()) return compact;
            }
            auto sampled_out = execute_depth(
                active, tokens.data(), static_cast<uint32_t>(tokens.size()),
                ::shelf::runtime::TokenIdsLocation::Host, row_counts, prefixes, false, true,
                depth);
            if (!sampled_out.ok()) return sampled_out.status();
            ++draft_forwards;
            auto sampled = copy_sampled_host(sampled_out.value().sampled_tokens, active.size());
            if (!sampled.ok()) return sampled.status();
            for (std::size_t b = 0u; b < active.size(); ++b) {
                const std::size_t i = active[b];
                plans[i].proposals[depth] = sampled.value()[b];
                if (depth + 1u < plans[i].drafts) {
                    Status copy = copy_hidden_to_all(
                        *slots[i].drafter, executor.normed_token_hidden,
                        static_cast<uint32_t>(b), 1u, stream, static_cast<uint32_t>(i));
                    if (!copy.ok()) return copy;
                }
            }
        }
    }
    return Status::make_ok();
}

Result<MtpSpecBatchOutput> mtp_verify_wavefront(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots) {
    const std::size_t count = slots.size();
    MtpSpecBatchOutput out;
    out.slots.resize(count);
    std::vector<MtpDraftResult> plans(count);
    std::vector<std::vector<int32_t>> verify_tokens(count);
    std::vector<MtpIterationOutput> results(count);
    std::vector<uint32_t> accepted(count, 0u);
    std::vector<uint32_t> committed(count, 0u);
    std::vector<char> active(count, 0);
    std::vector<char> stopped(count, 0);
    uint32_t max_drafts = 0u;

    for (std::size_t i = 0u; i < count; ++i) {
        if (slots[i].drafter == nullptr || slots[i].sequence == nullptr) {
            return Status::invalid_argument("mtp batch: slot is incomplete", __FILE__,
                                            __LINE__);
        }
    }
    uint32_t draft_forwards = 0u;
    OnlineNgramHybridPrep copy_prep{};
    MtpSpecBatchSlot hybrid_slot{};
    std::span<const MtpSpecBatchSlot> draft_slots = slots;
    const uint32_t copy_max_rows = context.verify_row_budget != 0u
        ? std::min(context.max_rows, context.verify_row_budget) : context.max_rows;
    if (count == 1u && slots[0].matcher != nullptr && slots[0].precomputed_drafts == nullptr &&
        (slots[0].ignore_eos ||
         !shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                           slots[0].pending_token))) {
        const uint32_t limit = mtp_copy_limit(*slots[0].drafter, *context.target,
                                              slots[0].sequence->position,
                                              slots[0].remaining_tokens, slots[0].page_tokens,
                                              copy_max_rows);
        const uint32_t neural_k = std::min(available_drafts(*slots[0].drafter, slots[0]), limit);
        if (neural_k != 0u) {
            copy_prep = slots[0].matcher->prepare_single_mtp_copy(
                limit, neural_k, slots[0].drafter->sampling.temperature != 0.0f, mtp_page_tail(slots[0]));
            if (copy_prep.skip_drafter) {
                hybrid_slot = slots[0];
                hybrid_slot.precomputed_drafts = copy_prep.direct.tokens.data();
                hybrid_slot.num_drafts = copy_prep.direct.count;
                hybrid_slot.use_slot_drafts = true;
                draft_slots = std::span<const MtpSpecBatchSlot>(&hybrid_slot, 1u);
                slots[0].matcher->note_drafter_skipped();
            }
        }
    }
    Status drafted = mtp_draft_batch(context, draft_slots, plans, stopped, draft_forwards);
    if (!drafted.ok()) return drafted;
    if (count == 1u && slots[0].precomputed_drafts == nullptr) {
        extend_mtp_draft_from(copy_prep, slots[0].matcher, *slots[0].drafter, *context.target,
                              plans[0], slots[0].remaining_tokens, slots[0].page_tokens,
                              copy_max_rows);
    }
    for (std::size_t i = 0u; i < count; ++i) {
        const MtpSpecBatchSlot& slot = slots[i];
        results[i].pending_token = slot.pending_token;
        if (stopped[i] != 0) {
            results[i].finished = true;
            continue;
        }
        if (plans[i].decode_only) {
            verify_tokens[i].assign(1u, slot.pending_token);
        } else {
            verify_tokens[i].resize(plans[i].drafts + 1u);
            verify_tokens[i][0] = slot.pending_token;
            for (uint32_t d = 0u; d < plans[i].drafts; ++d)
                verify_tokens[i][d + 1u] = plans[i].proposals[d];
        }
        if (plans[i].drafts > max_drafts) max_drafts = plans[i].drafts;
        active[i] = 1;
    }

    const hipStream_t stream = context.ranks.empty() ? nullptr
                                                     : context.ranks.front().stream;
    const auto started = std::chrono::steady_clock::now();
    const std::size_t kWavefrontChunk = mtp_wavefront_enabled() ? 4u : 1u;
    std::vector<std::vector<int32_t>> serial_presence;
    if (std::any_of(slots.begin(), slots.end(), [](const auto& slot) {
            return slot.drafter->sampling.presence_penalty != 0.0f;
        })) serial_presence.resize(count);
    for (std::size_t i = 0u; i < count; ++i) {
        if (slots[i].drafter->sampling.presence_penalty != 0.0f &&
            slots[i].drafter->presence_tokens != nullptr &&
            slots[i].drafter->presence_token_count > 0u) {
            serial_presence[i].assign(
                slots[i].drafter->presence_tokens,
                slots[i].drafter->presence_tokens + slots[i].drafter->presence_token_count);
        }
    }
    for (uint32_t depth = 0u; depth <= max_drafts; ++depth) {
        std::vector<std::size_t> depth_slots;
        for (std::size_t i = 0u; i < count; ++i) {
            if (active[i] != 0 && depth <= plans[i].drafts) depth_slots.push_back(i);
        }
        for (std::size_t begin = 0u; begin < depth_slots.size();
             begin += kWavefrontChunk) {
            const std::size_t end = std::min(begin + kWavefrontChunk, depth_slots.size());
            std::vector<int32_t> token_ids;
            std::vector<ScheduledRequest> requests;
            for (std::size_t k = begin; k < end; ++k) {
                const std::size_t i = depth_slots[k];
                ScheduledRequest req;
                req.sequence = slots[i].sequence;
                req.handle = slots[i].sequence->request_handle();
                req.execution_class = ::shelf::runtime::ExecutionClass::DECODE;
                req.token_begin = static_cast<uint32_t>(token_ids.size());
                req.num_tokens = 1u;
                req.prefix_tokens = plans[i].position + depth;
                req.compute_logits = true;
                req.sample = true;
                req.num_output_rows = 1u;
                req.sampling = slots[i].drafter->sampling;
                req.sampling_index = slots[i].drafter->sample_index + depth;
                req.mtp_coupled = plans[i].coupled;
                if (req.sampling.presence_penalty != 0.0f) {
                    req.presence_tokens = serial_presence[i].data();
                    req.presence_token_count = static_cast<uint32_t>(serial_presence[i].size());
                }
                token_ids.push_back(verify_tokens[i][depth]);
                requests.push_back(req);
            }

            ScheduledBatch batch;
            batch.token_ids = token_ids.data();
            batch.token_ids_location = ::shelf::runtime::TokenIdsLocation::Host;
            batch.requests = requests;
            batch.num_tokens = static_cast<uint32_t>(token_ids.size());
            batch.num_requests = static_cast<uint32_t>(requests.size());
            batch.num_decode_requests = batch.num_requests;
            batch.num_verify_requests = 0u;
            batch.num_prefill_requests = 0u;
            batch.speculative_verify = false;
            batch.sampled_ids_only = !mtp_top2_enabled();

            MtpDrafter& leader = *slots[depth_slots[begin]].drafter;
            auto executed = leader.tp_hook != nullptr
                ? leader.tp_hook->on_execute(batch)
                : execute_batch(*context.target, batch, stream);
            if (!executed.ok()) return executed.status();
            const BatchExecutionOutput output = executed.release();
            if (output.num_outputs < requests.size()) {
                return Status::invalid_state("mtp wavefront output rows mismatch",
                                             __FILE__, __LINE__);
            }
            std::vector<int32_t> sampled(requests.size(), -1);
            const hipError_t copy = hipMemcpy(
                sampled.data(), output.sampled_tokens.data<int32_t>(),
                sampled.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
            if (copy != hipSuccess) {
                return Status::hip_error("mtp wavefront sample copy",
                                         hipGetErrorString(copy), __FILE__, __LINE__);
            }
            for (std::size_t b = 0u; b < requests.size(); ++b) {
                const std::size_t i = depth_slots[begin + b];
                log_top2(output.logits, static_cast<uint32_t>(b), "safe",
                         plans[i].position + depth, static_cast<uint32_t>(i));
            }
            ++out.verify_chunks;
            for (std::size_t b = 0u; b < requests.size(); ++b) {
                const std::size_t i = depth_slots[begin + b];
                MtpDrafter& drafter = *slots[i].drafter;
                Status cache = cache_target_hidden(drafter, *context.target, b, 1u, depth,
                                                   stream);
                if (!cache.ok()) return cache;
                committed[i] = depth + 1u;
                if (slots[i].capture_target_boundary != nullptr &&
                    slots[i].capture_page_tokens != 0u &&
                    (!plans[i].decode_only ||
                     (!drafter.needs_block_align && drafter.sequence->position == plans[i].position)) &&
                    (plans[i].position + committed[i]) % slots[i].capture_page_tokens == 0u) {
                    const uint32_t boundary = plans[i].position + committed[i];
                    const uint32_t saved_pos = slots[i].sequence->position;
                    slots[i].sequence->position = boundary;
                    slots[i].capture_target_boundary(slots[i].capture_target_context, boundary);
                    slots[i].sequence->position = saved_pos;
                }
                bool keep_verifying = false;
                if (depth == plans[i].drafts) {
                    accepted[i] = plans[i].drafts;
                    results[i].emitted[results[i].emitted_count++] = sampled[b];
                    results[i].pending_token = sampled[b];
                } else if (spec_accept_serial_draft(sampled[b], plans[i].proposals[depth], slots[i].stop_after_token)) {
                    accepted[i] = depth + 1u;
                    results[i].emitted[results[i].emitted_count++] =
                        plans[i].proposals[depth];
                    results[i].pending_token = plans[i].proposals[depth];
                    keep_verifying = true;
                } else {
                    results[i].emitted[results[i].emitted_count++] = sampled[b];
                    results[i].pending_token = sampled[b];
                }
                if (drafter.sampling.presence_penalty != 0.0f) {
                    serial_presence[i].push_back(
                        results[i].emitted[results[i].emitted_count - 1u]);
                }
                results[i].finished = !slots[i].ignore_eos && shelf::scheduling::is_stop_token(
                    context.target->config.stop_tokens,
                    results[i].emitted[results[i].emitted_count - 1u]);
                if (!keep_verifying || results[i].finished ||
                    results[i].emitted_count >= slots[i].remaining_tokens) {
                    active[i] = 0;
                }
            }
        }
    }

    for (std::size_t i = 0u; i < count; ++i) {
        MtpDrafter& drafter = *slots[i].drafter;
        results[i].num_drafts = plans[i].decode_only ? 0u : plans[i].drafts;
        results[i].num_accepted = accepted[i];
        if (stopped[i] == 0) {
            drafter.sample_index += committed[i];
            drafter.last_tokens.assign(verify_tokens[i].begin(),
                                       verify_tokens[i].begin() + committed[i]);
            drafter.last_position = plans[i].position;
            drafter.last_hidden_offset = 0u;
            if (plans[i].decode_only) record_decode_gap(drafter, plans[i].position);
            slots[i].sequence->position = plans[i].position + committed[i];
            drafter.timing.rounds += 1u;
            drafter.timing.accepted_drafts += accepted[i];
            drafter.timing.generated_tokens += results[i].emitted_count;
            drafter.timing.verify_rows += committed[i];
            if (accepted[i] == plans[i].drafts)
                drafter.timing.full_accepts += 1u;
            else
                drafter.timing.partial_accepts += 1u;
        }
        out.slots[i] = results[i];
        out.total_rows += committed[i];
    }
    out.rounds = 1u;
    out.draft_forwards = draft_forwards;
    out.round_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - started)
                       .count();
    return out;
}

Result<MtpSpecBatchOutput> mtp_spec_step_batch(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots) {
    if (!context.initialized || context.target == nullptr) {
        return Status::invalid_state("mtp batch: context is not initialized", __FILE__,
                                     __LINE__);
    }
    if (slots.empty()) {
        return Status::invalid_argument("mtp batch: no slots", __FILE__, __LINE__);
    }
    if (slots.size() > context.max_requests) {
        return Status::out_of_range("mtp batch: more slots than the context holds",
                                    __FILE__, __LINE__);
    }
    bool multimodal = false;
    for (const auto& slot : slots) {
        if (slot.drafter == nullptr || slot.sequence == nullptr || slot.remaining_tokens == 0u) {
            return Status::invalid_argument("mtp batch: no runnable request in slot", __FILE__, __LINE__);
        }
        multimodal |= slot.sequence->has_multimodal || slot.sequence->mrope_delta != 0;
    }
    if (multimodal) {
        if (const Status st = context.pause_batch(); !st.ok()) return st;
    } else if (context.batch_backend) {
        auto result = context.batch_backend->step(context, slots);
        if (result.ok() && result.value().executed) return std::move(result.value().output);
        if (const Status st = context.pause_batch(); !st.ok()) return st;
        if (!result.ok()) return result.status();
    }
    if (slots.front().drafter->serial_verify) {
        return mtp_verify_wavefront(context, slots);
    }
    const auto started = std::chrono::steady_clock::now();
    MtpSpecBatchOutput out;
    out.slots.resize(slots.size());
    auto& sc = context.scratch;
    auto& drafts = sc.drafts;
    auto& stopped_slot = sc.stopped_slot;
    auto& batch_stopped = sc.batch_stopped;
    drafts.assign(slots.size(), MtpDraftResult{});
    stopped_slot.assign(slots.size(), 0);
    batch_stopped.assign(slots.size(), 0);
    uint32_t total_rows = 0u;
    uint32_t draft_forwards = 0u;
    const auto& target_config = context.target->config;
    const uint32_t verify_row_budget = context.target->verify_batch_row_budget();
    const std::size_t chunk_max_requests = verify_row_budget != 0u
        ? kernel::GdnCommitBatch::capacity : ::shelf::kernel::kGdnRecurrenceVerifyMaxRequests;
    const uint32_t kernel_max_rows = verify_row_budget != 0u
        ? verify_row_budget : ::shelf::kernel::kGdnRecurrenceVerifyBatchRows;
    const uint32_t chunk_max_rows = std::min({kernel_max_rows, context.max_rows,
        target_config.max_batch_rows, target_config.max_scheduled_output_rows});
    const uint32_t copy_max_rows = context.verify_row_budget != 0u
        ? std::min(context.max_rows, context.verify_row_budget)
        : context.max_rows;
    const uint32_t copy_chunk_cap = context.verify_row_budget != 0u
        ? std::min(chunk_max_rows, context.verify_row_budget)
        : chunk_max_rows;
    auto snap_multi_copy_count = [](uint32_t count, uint32_t base_k) noexcept -> uint32_t {
        if (count <= base_k) return count;
        if (count >= 15u) return 15u;
        if (count >= 7u && 7u >= base_k) return 7u;
        return base_k;
    };
    if (context.shared_draft != nullptr) {
        auto& copy_preps = sc.copy_preps;
        auto& hybrid_slots = sc.hybrid_slots;
        auto& base_drafts = sc.base_drafts;
        copy_preps.assign(slots.size(), OnlineNgramHybridPrep{});
        base_drafts.assign(slots.size(), 0u);
        std::span<const MtpSpecBatchSlot> draft_slots = slots;
        bool all_skip_applied = false;
        bool has_copy_override = false;
        if (slots.size() == 1u) {
            if (slots[0].matcher != nullptr && slots[0].precomputed_drafts == nullptr &&
                (slots[0].ignore_eos ||
                 !shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                   slots[0].pending_token))) {
                const uint32_t limit = mtp_copy_limit(*slots[0].drafter, *context.target,
                                                      slots[0].sequence->position,
                                                      slots[0].remaining_tokens,
                                                      slots[0].page_tokens, copy_max_rows);
                const uint32_t neural_k =
                    std::min(available_drafts(*slots[0].drafter, slots[0]), limit);
                if (neural_k != 0u) {
                    copy_preps[0] = slots[0].matcher->prepare_single_mtp_copy(
                        limit, neural_k, slots[0].drafter->sampling.temperature != 0.0f, mtp_page_tail(slots[0]));
                    if (copy_preps[0].skip_drafter) {
                        hybrid_slots.assign(1u, slots[0]);
                        hybrid_slots[0].precomputed_drafts = copy_preps[0].direct.tokens.data();
                        hybrid_slots[0].num_drafts = copy_preps[0].direct.count;
                        hybrid_slots[0].use_slot_drafts = true;
                        draft_slots = hybrid_slots;
                        slots[0].matcher->note_drafter_skipped();
                        all_skip_applied = true;
                    }
                }
            }
        } else if (slots.size() <= 4u) {
            uint32_t active_draft_slots = 0u;
            uint32_t skip_slots = 0u;
            bool all_have_matcher = true;
            for (std::size_t i = 0u; i < slots.size(); ++i) {
                const MtpSpecBatchSlot& slot = slots[i];
                if (!slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                     slot.pending_token)) {
                    continue;
                }
                const uint32_t position = slot.sequence->position;
                const uint32_t room = position < slot.drafter->max_seq_len
                    ? slot.drafter->max_seq_len - position
                    : 0u;
                uint32_t d = std::min(available_drafts(*slot.drafter, slot),
                                      slot.remaining_tokens - 1u);
                if (room < 2u) d = 0u;
                else d = std::min(d, room - 1u);
                if (slot.page_tokens != 0u) {
                    d = std::min(d, slot.page_tokens - position % slot.page_tokens - 1u);
                }
                base_drafts[i] = d;
                if (d > 0u) {
                    ++active_draft_slots;
                    if (slot.matcher == nullptr || slot.precomputed_drafts != nullptr) {
                        all_have_matcher = false;
                    }
                }
            }
            if (active_draft_slots > 0u && all_have_matcher) {
                const uint32_t uniform_cap =
                    copy_chunk_cap >= active_draft_slots * 2u
                        ? copy_chunk_cap / active_draft_slots - 1u
                        : 0u;
                uint32_t skip_total_rows = static_cast<uint32_t>(slots.size()) - active_draft_slots;
                for (std::size_t i = 0u; i < slots.size(); ++i) {
                    if (base_drafts[i] == 0u) continue;
                    const uint32_t single_limit = mtp_copy_limit(
                        *slots[i].drafter, *context.target, slots[i].sequence->position,
                        slots[i].remaining_tokens, slots[i].page_tokens, copy_max_rows);
                    const uint32_t max_k = uniform_cap > base_drafts[i]
                        ? std::min(single_limit, uniform_cap)
                        : std::min(single_limit, base_drafts[i]);
                    const uint32_t neural_k = std::min(base_drafts[i], max_k);
                    if (neural_k != base_drafts[i]) continue;
                    copy_preps[i] = slots[i].matcher->prepare_hybrid_copy(
                        max_k, neural_k, slots[i].drafter->sampling.temperature != 0.0f);
                    if (!copy_preps[i].skip_drafter) continue;
                    ++skip_slots;
                    const uint32_t snapped = uniform_cap > base_drafts[i]
                        ? snap_multi_copy_count(copy_preps[i].direct.count, neural_k)
                        : neural_k;
                    slots[i].matcher->trim_hybrid_copy(copy_preps[i], snapped);
                    skip_total_rows += snapped + 1u;
                }
                has_copy_override = skip_slots != 0u;
                if (skip_slots == active_draft_slots && skip_total_rows <= copy_chunk_cap) {
                    hybrid_slots.assign(slots.begin(), slots.end());
                    for (std::size_t i = 0u; i < slots.size(); ++i) {
                        if (copy_preps[i].skip_drafter) {
                            hybrid_slots[i].precomputed_drafts = copy_preps[i].direct.tokens.data();
                            hybrid_slots[i].num_drafts = copy_preps[i].direct.count;
                            hybrid_slots[i].use_slot_drafts = true;
                            slots[i].matcher->note_drafter_skipped();
                        }
                    }
                    draft_slots = hybrid_slots;
                    all_skip_applied = true;
                }
            }
        }
        Status drafted = mtp_draft_batch(context, draft_slots, drafts, batch_stopped,
                                         draft_forwards, has_copy_override);
        if (!drafted.ok()) return drafted;
        if (slots.size() == 1u) {
            if (slots[0].precomputed_drafts == nullptr) {
                extend_mtp_draft_from(copy_preps[0], slots[0].matcher, *slots[0].drafter,
                                      *context.target, drafts[0], slots[0].remaining_tokens,
                                      slots[0].page_tokens, copy_max_rows);
            }
        } else if (!all_skip_applied && slots.size() <= 4u) {
            for (std::size_t i = 0u; i < slots.size(); ++i) {
                if (batch_stopped[i] != 0 || drafts[i].decode_only ||
                    !copy_preps[i].skip_drafter) {
                    continue;
                }
                const uint32_t orig_drafts = drafts[i].drafts;
                if (orig_drafts > 0u && orig_drafts <= copy_preps[i].direct.count) {
                    slots[i].matcher->trim_hybrid_copy(copy_preps[i], orig_drafts);
                    std::copy_n(copy_preps[i].direct.tokens.begin(), orig_drafts,
                                drafts[i].proposals.begin());
                }
            }
        }
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            if (batch_stopped[i] != 0) {
                stopped_slot[i] = 1;
                out.slots[i].pending_token = slots[i].pending_token;
                out.slots[i].finished = true;
                continue;
            }
            if (!drafts[i].decode_only) total_rows += drafts[i].drafts + 1u;
        }
    } else {
        const SpecCouplingPolicy coupling_policy = resolve_spec_coupling_policy();
        bool batch_auto_eligible = true;
        if (coupling_policy.is_auto()) {
            std::vector<scheduling::SamplingConfig> non_stopped_samplings;
            non_stopped_samplings.reserve(slots.size());
            for (std::size_t i = 0u; i < slots.size(); ++i) {
                const MtpSpecBatchSlot& slot = slots[i];
                if (slot.drafter == nullptr || slot.sequence == nullptr) {
                    return Status::invalid_argument("mtp batch: slot is incomplete", __FILE__,
                                                    __LINE__);
                }
                if (!slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                     slot.pending_token)) {
                    continue;
                }
                non_stopped_samplings.push_back(slot.drafter->sampling);
                if (mtp_drafter_can_draft_now(*slot.drafter) &&
                    requested_slot_drafts(*slot.drafter, slot) > 0u) {
                    const MtpDrafter& d = *slot.drafter;
                    const MtpShardedHeadInfo& draft_sh = d.shared_draft != nullptr
                        ? d.shared_draft->sharded_head
                        : d.sharded_head;
                    if (!mtp_coupling_eligible(
                            d.sampling, coupling_policy, d.configured_drafts, draft_sh.enabled,
                            d.tp_hook != nullptr || !d.peers.empty() ||
                                !context.target->tp_schedules.empty(),
                            d.serial_verify, slot.precomputed_drafts != nullptr)) {
                        batch_auto_eligible = false;
                    }
                }
            }
            batch_auto_eligible =
                batch_auto_eligible &&
                mtp_batch_auto_coupling_eligible(non_stopped_samplings, coupling_policy);
        }
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            const MtpSpecBatchSlot& slot = slots[i];
            if (slot.drafter == nullptr || slot.sequence == nullptr) {
                return Status::invalid_argument("mtp batch: slot is incomplete",
                                                __FILE__, __LINE__);
            }
            if (!slot.ignore_eos && shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                           slot.pending_token)) {
                stopped_slot[i] = 1;
                drafts[i].decode_only = true;
                out.slots[i].pending_token = slot.pending_token;
                out.slots[i].finished = true;
                continue;
            }
            const uint32_t saved_drafts = slot.drafter->num_drafts;
            const uint32_t effective = available_drafts(*slot.drafter, slot);
            if (effective == 0u) {
                drafts[i].position = slot.sequence->position;
                drafts[i].decode_only = true;
                continue;
            }
            OnlineNgramHybridPrep copy_prep{};
            const int32_t* active_precomputed = slot.precomputed_drafts;
            uint32_t precomputed_count = 0u;
            if (slots.size() == 1u && active_precomputed == nullptr && slot.matcher != nullptr) {
                const uint32_t limit = mtp_copy_limit(*slot.drafter, *context.target,
                                                      slot.sequence->position,
                                                      slot.remaining_tokens, slot.page_tokens,
                                                      copy_max_rows);
                const uint32_t neural_k = std::min(effective, limit);
                if (neural_k != 0u) {
                    copy_prep = slot.matcher->prepare_single_mtp_copy(
                        limit, neural_k, slot.drafter->sampling.temperature != 0.0f, mtp_page_tail(slot));
                    if (copy_prep.skip_drafter) {
                        active_precomputed = copy_prep.direct.tokens.data();
                        precomputed_count = copy_prep.direct.count;
                        slot.matcher->note_drafter_skipped();
                    }
                }
            }
            slot.drafter->num_drafts = effective;
            auto draft = mtp_draft(*slot.drafter, *context.target, *slot.sequence,
                                   slot.pending_token, slot.remaining_tokens, slot.page_tokens,
                                   slot.boundary_capture, active_precomputed, precomputed_count,
                                   batch_auto_eligible);
            slot.drafter->num_drafts = saved_drafts;
            if (!draft.ok()) return draft.status();
            drafts[i] = draft.value();
            if (active_precomputed == nullptr) draft_forwards += drafts[i].drafts;
            if (slots.size() == 1u && slot.precomputed_drafts == nullptr) {
                extend_mtp_draft_from(copy_prep, slot.matcher, *slot.drafter, *context.target,
                                      drafts[i], slot.remaining_tokens, slot.page_tokens,
                                      copy_max_rows);
            }
            if (!drafts[i].decode_only) total_rows += drafts[i].drafts + 1u;
        }
    }
    if (total_rows > context.max_rows) {
        return Status::out_of_range("mtp batch: rows exceed the context capacity",
                                    __FILE__, __LINE__);
    }
    const hipStream_t stream = context.ranks.empty() ? nullptr
                                                     : context.ranks.front().stream;
    auto& pending = sc.pending;
    auto& decode_candidates = sc.decode_candidates;
    pending.clear();
    decode_candidates.clear();
    for (std::size_t i = 0u; i < slots.size(); ++i) {
        if (stopped_slot[i] != 0) continue;
        if (!drafts[i].decode_only) pending.push_back(i);
        else decode_candidates.push_back(i);
    }

    auto& chunk = sc.chunk;
    auto& chunk_row_begin = sc.chunk_row_begin;
    auto& token_ids = sc.token_ids;
    auto& requests = sc.requests;
    auto& sampled = sc.sampled;
    auto& options = sc.verify_options;
    auto& chunk_outs = sc.chunk_outs;
    auto& chunk_accepted = sc.chunk_accepted;
    auto& chunk_committed = sc.chunk_committed;
    auto& chunk_drafts = sc.chunk_drafts;
    auto& conv_entries = sc.conv_entries;
    auto& spec_entries = sc.spec_entries;
    auto& cache_copies = sc.copy_ranges;
    std::size_t cursor = 0u;
    std::size_t decode_cursor = 0u;
    while (cursor < pending.size()) {
        chunk.clear();
        chunk_row_begin.clear();
        uint32_t chunk_rows = 0u;
        while (cursor < pending.size() && chunk.size() < chunk_max_requests) {
            const std::size_t i = pending[cursor];
            const uint32_t rows = drafts[i].drafts + 1u;
            if (!chunk.empty() && chunk_rows + rows > chunk_max_rows) {
                break;
            }
            chunk.push_back(i);
            chunk_row_begin.push_back(chunk_rows);
            chunk_rows += rows;
            ++cursor;
        }
        while (decode_cursor < decode_candidates.size() &&
               chunk.size() < chunk_max_requests &&
               chunk_rows + 1u <= chunk_max_rows &&
               total_rows + 1u <= context.max_rows) {
            const std::size_t i = decode_candidates[decode_cursor++];
            chunk.push_back(i);
            chunk_row_begin.push_back(chunk_rows);
            chunk_rows += 1u;
            total_rows += 1u;
        }
        if (chunk.empty()) {
            return Status::invalid_state("mtp batch verify chunk is empty", __FILE__,
                                         __LINE__);
        }
        token_ids.clear();
        token_ids.reserve(chunk_rows);
        requests.clear();
        requests.reserve(chunk.size());
        for (std::size_t c = 0u; c < chunk.size(); ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            const uint32_t slot_drafts = drafts[i].decode_only ? 0u : drafts[i].drafts;
            token_ids.push_back(slot.pending_token);
            for (uint32_t j = 0u; j < slot_drafts; ++j) {
                token_ids.push_back(drafts[i].proposals[j]);
            }
            ScheduledRequest req;
            req.sequence = slot.sequence;
            req.handle = slot.sequence->request_handle();
            req.execution_class = ::shelf::runtime::ExecutionClass::SPEC_VERIFY;
            req.token_begin = chunk_row_begin[c];
            req.num_tokens = slot_drafts + 1u;
            req.prefix_tokens = drafts[i].position;
            req.compute_logits = true;
            req.sample = true;
            req.num_output_rows = slot_drafts + 1u;
            req.mtp_coupled = drafts[i].coupled;
            req.sampling = slot.drafter->sampling;
            req.sampling_index = slot.drafter->sample_index;
            req.presence_tokens = slot.drafter->presence_tokens;
            req.presence_token_count = slot.drafter->presence_token_count;
            requests.push_back(req);
        }

        ScheduledBatch batch;
        batch.token_ids = token_ids.data();
        batch.token_ids_location = ::shelf::runtime::TokenIdsLocation::Host;
        batch.requests = requests;
        batch.num_tokens = chunk_rows;
        batch.num_requests = static_cast<uint32_t>(requests.size());
        batch.num_decode_requests = 0u;
        batch.num_verify_requests = static_cast<uint32_t>(requests.size());
        batch.num_prefill_requests = 0u;
        batch.speculative_verify = true;
        batch.sampled_ids_only = !mtp_top2_enabled();

        options.resize(context.ranks.size());
        for (std::size_t r = 0u; r < options.size(); ++r) {
            const MtpGdnRankState& rank = context.ranks[r];
            SpecVerifyStateView view;
            view.gdn_history = gdn_spec_history_view(rank.history, chunk_rows);
            view.gdn_compact = make_gdn_compact_view(
                rank.compact_delta, rank.compact_k, rank.compact_a,
                rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                rank.compact_a_layer_stride, context.gdn_spec_write ? 2u : 1u);
            view.qsa_history = rank.spec_state.qsa;
            view.ple_history = rank.spec_state.ple;
            options[r] = make_verify_options(view, true);
        }
        MtpDrafter& leader = *slots[chunk.front()].drafter;
        BatchExecutionOutput output;
        const int32_t* sampled_ptr = nullptr;
        if (leader.tp_hook == nullptr && context.target->host_sampled_staging != nullptr &&
            context.target->host_sampled_staging_bytes >=
                static_cast<std::size_t>(chunk_rows) * sizeof(int32_t)) {
            auto submitted = submit_batch(*context.target, batch, stream, options[0]);
            if (!submitted.ok()) return submitted.status();
            auto* host_sampled =
                static_cast<int32_t*>(context.target->host_sampled_staging);
            auto completed = complete_batch_with_samples(
                *context.target, std::move(submitted.value()), stream, chunk_rows);
            if (!completed.ok()) return completed.status();
            output = completed.release();
            sampled_ptr = host_sampled;
        } else {
            auto executed = leader.tp_hook != nullptr
                ? leader.tp_hook->on_execute(batch, options.data())
                : execute_batch(*context.target, batch, stream, options[0]);
            if (!executed.ok()) return executed.status();
            output = executed.release();
            sampled.assign(chunk_rows, -1);
            const hipError_t err = hipMemcpy(
                sampled.data(), output.sampled_tokens.data<int32_t>(),
                static_cast<std::size_t>(chunk_rows) * sizeof(int32_t),
                hipMemcpyDeviceToHost);
            if (err != hipSuccess) {
                return Status::hip_error("mtp batch sample copy", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
            sampled_ptr = sampled.data();
        }
        ++out.verify_chunks;
        if (output.num_outputs < chunk_rows) {
            return Status::invalid_state("mtp batch verify output rows mismatch", __FILE__,
                                         __LINE__);
        }
        for (std::size_t c = 0u; c < chunk.size(); ++c) {
            const std::size_t i = chunk[c];
            const uint32_t slot_drafts = drafts[i].decode_only ? 0u : drafts[i].drafts;
            for (uint32_t r = 0u; r <= slot_drafts; ++r) {
                log_top2(output.logits, chunk_row_begin[c] + r, "fused",
                         drafts[i].position + r, static_cast<uint32_t>(i));
                if (mtp_top2_enabled()) {
                    std::fprintf(stderr,
                                 "MTP_SAMPLED slot=%u pos=%u token=%d\n",
                                 static_cast<uint32_t>(i), drafts[i].position + r,
                                 sampled_ptr[chunk_row_begin[c] + r]);
                }
            }
        }

        const std::size_t cn = chunk.size();
        chunk_outs.resize(cn);
        chunk_accepted.assign(cn, 0u);
        chunk_committed.assign(cn, 0u);
        chunk_drafts.assign(cn, 0u);
        kernel::GdnCommitBatch commits{};
        commits.count = static_cast<uint32_t>(cn);
        commits.anchor_write = context.gdn_spec_write;
        for (std::size_t c = 0u; c < cn; ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            const auto stop_tokens =
                slot.ignore_eos ? shelf::scheduling::StopTokens{} : context.target->config.stop_tokens;
            if (drafts[i].decode_only) {
                chunk_drafts[c] = 0u;
                chunk_accepted[c] = 0u;
                chunk_committed[c] = 1u;
                const int32_t tok = sampled_ptr[chunk_row_begin[c]];
                MtpIterationOutput slot_out;
                slot_out.emitted[0] = tok;
                slot_out.emitted_count = 1u;
                slot_out.pending_token = tok;
                slot_out.num_drafts = 0u;
                slot_out.num_accepted = 0u;
                slot_out.finished = !slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens, tok);
                chunk_outs[c] = slot_out;
            } else {
                SpecVerifyResult accepted_result;
                Status accepted = spec_greedy_accept(
                    drafts[i].proposals.data(), drafts[i].drafts,
                    sampled_ptr + chunk_row_begin[c], true, accepted_result);
                if (!accepted.ok()) return accepted;
                spec_truncate_after_token(accepted_result, slot.stop_after_token);
                const bool stopped = spec_bound_result(
                    accepted_result, slot.remaining_tokens, stop_tokens);
                const uint32_t accepted_drafts = accepted_result.num_accepted_drafts;
                chunk_drafts[c] = drafts[i].drafts;
                chunk_accepted[c] = accepted_drafts;
                chunk_committed[c] = accepted_drafts + 1u;
                MtpIterationOutput slot_out;
                slot_out.finished = stopped;
                slot_out.num_drafts = drafts[i].drafts;
                slot_out.num_accepted = accepted_drafts;
                slot_out.emitted_count = std::min(
                    static_cast<uint32_t>(accepted_result.emitted_tokens.size()),
                    slot.remaining_tokens);
                for (uint32_t j = 0u; j < slot_out.emitted_count; ++j) {
                    slot_out.emitted[j] = accepted_result.emitted_tokens[j];
                }
                slot_out.pending_token = accepted_result.correction_valid
                    ? accepted_result.correction_token
                    : accepted_result.bonus_token;
                for (uint32_t j = 0u; j < slot_out.emitted_count; ++j) {
                    if (shelf::scheduling::is_stop_token(stop_tokens, slot_out.emitted[j])) {
                        slot_out.emitted_count = j + 1u;
                        slot_out.finished = true;
                        break;
                    }
                }
                if (shelf::scheduling::is_stop_token(stop_tokens, slot_out.pending_token)) {
                    slot_out.finished = true;
                }
                chunk_outs[c] = slot_out;
            }
            commits.entries[c] = {slot.sequence->slot, chunk_row_begin[c], chunk_committed[c]};
        }

        bool any_rank_extra_spec = false;
        for (const MtpGdnRankState& rank : context.ranks) {
            if (rank.spec_pools.qsa != nullptr || rank.spec_pools.ple != nullptr) {
                any_rank_extra_spec = true;
                break;
            }
        }
        std::vector<uint32_t> mid_boundary_pos(cn, 0u);
        std::vector<uint32_t> end_boundary_pos(cn, 0u);
        bool has_mid_boundary = false;
        for (std::size_t c = 0u; c < cn; ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            if (slot.capture_target_boundary == nullptr || slot.capture_page_tokens == 0u) {
                continue;
            }
            const uint32_t start_pos = drafts[i].position;
            const uint32_t end_pos = start_pos + chunk_committed[c];
            const uint32_t boundary =
                (end_pos / slot.capture_page_tokens) * slot.capture_page_tokens;
            if (boundary <= start_pos) continue;
            if (drafts[i].decode_only) {
                const MtpDrafter& d = *slot.drafter;
                if (!d.needs_block_align && d.sequence->position == start_pos &&
                    boundary == end_pos) {
                    end_boundary_pos[c] = boundary;
                }
                continue;
            }
            if (boundary < end_pos) {
                if (!any_rank_extra_spec || chunk_accepted[c] < chunk_drafts[c]) {
                    mid_boundary_pos[c] = boundary;
                    has_mid_boundary = true;
                }
            } else {
                end_boundary_pos[c] = boundary;
            }
        }

        const auto restore_started = std::chrono::steady_clock::now();
        auto restore_done = restore_started;
        auto compact_done = restore_started;
        bool mcu_batch_commit_all_done = false;
        bool mcu_batch_hidden_copied = false;
        if (!has_mid_boundary) {
            using BatchCommitReq = ::shelf::runtime::ExecutorConfig::McuMtpBatchCommitRequest;
            const bool mcu_batch_eligible =
                cn > 0u && cn <= BatchCommitReq::kMaxEntries &&
                !context.ranks.empty() &&
                std::all_of(context.ranks.begin(), context.ranks.end(), [](const MtpGdnRankState& rs) {
                    return rs.target != nullptr && rs.target->custom_decode_cache != nullptr &&
                           rs.target->config.custom_decode.submit_mcu_mtp_batch_commit != nullptr &&
                           rs.target->config.custom_decode.wait_mcu_mtp_commit != nullptr;
                });
            if (mcu_batch_eligible) {
                bool all_hidden_ready = context.target->normed_token_hidden.data<void>() != nullptr;
                const int target_dev_chk = slots[chunk[0]].drafter->target_device;
                for (std::size_t c = 0u; c < cn && all_hidden_ready; ++c) {
                    const MtpDrafter& d = *slots[chunk[c]].drafter;
                    if (d.target_device != target_dev_chk || d.hidden_cache.ndim() == 0u ||
                        chunk_committed[c] > d.hidden_cache.dim(0)) {
                        all_hidden_ready = false;
                    }
                }
                std::vector<uint32_t> epochs(context.ranks.size(), 0u);
                std::vector<bool> rank_copied_hidden(context.ranks.size(), false);
                Status submit_status = Status::make_ok();
                std::size_t submitted = 0u;
                for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                    MtpGdnRankState& rank = context.ranks[ri];
                    BatchCommitReq breq{};
                    breq.stream = rank.stream;
                    breq.anchor_write = commits.anchor_write;
                    if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                        const auto gview = rank.pool->device_view();
                        breq.has_gdn = true;
                        breq.gdn_num_v_heads = gview.num_v_heads;
                        breq.gdn_head_k = gview.head_k;
                        breq.gdn_head_v = gview.head_v;
                        breq.gdn_num_states = gview.num_gdn_states;
                        breq.gdn_max_sequences = gview.max_sequences;
                        breq.gdn_conv_base = gview.conv_base;
                        breq.gdn_conv_slot_stride = gview.conv_slot_stride;
                        if (rank.history.initialized && rank.history.conv.ndim() >= 2u) {
                            breq.gdn_hist_conv_base = rank.history.conv.data<bf16_t>();
                            breq.gdn_hist_row_stride =
                                static_cast<uint64_t>(rank.history.conv.dim(1));
                        }
                        breq.gdn_recurrent_base = gview.recurrent_base;
                        breq.gdn_recurrent_slot_stride = gview.recurrent_slot_stride;
                        breq.gdn_recurrent_layer_stride = gview.recurrent_layer_stride;
                        breq.gdn_compact_delta = rank.compact_delta;
                        breq.gdn_compact_k = rank.compact_k;
                        breq.gdn_compact_a = rank.compact_a;
                        breq.gdn_compact_delta_layer_stride = rank.compact_delta_layer_stride;
                        breq.gdn_compact_k_layer_stride = rank.compact_k_layer_stride;
                        breq.gdn_compact_a_layer_stride = rank.compact_a_layer_stride;
                        breq.gdn_compact_row_capacity = std::min({
                            rank.compact_delta_layer_stride / gview.num_v_heads / gview.head_v,
                            rank.compact_k_layer_stride / gview.num_v_heads / gview.head_k,
                            rank.compact_a_layer_stride / gview.num_v_heads});
                        for (uint32_t c = 0u; c < commits.count; ++c) {
                            breq.commit_slots[c] = commits.entries[c].slot;
                            breq.commit_row_begins[c] = commits.entries[c].row_begin;
                            breq.commit_row_counts[c] = commits.entries[c].row_count;
                        }
                        breq.gdn_commit_count = commits.count;
                    }
                    bool qsa_ok = false;
                    if (rank.spec_pools.qsa != nullptr &&
                        rank.spec_state.qsa.partial != nullptr &&
                        rank.spec_state.qsa.counts != nullptr &&
                        rank.spec_state.qsa.partial_state_stride != 0u &&
                        rank.spec_state.qsa.count_state_stride != 0u) {
                        const auto qview = rank.spec_pools.qsa->device_view();
                        breq.qsa_partial_base = reinterpret_cast<uint16_t*>(qview.partial_base);
                        breq.qsa_hist_partial =
                            reinterpret_cast<const uint16_t*>(rank.spec_state.qsa.partial);
                        breq.qsa_pool_count_base = qview.pool_count_base;
                        breq.qsa_partial_count_base = qview.partial_count_base;
                        breq.qsa_hist_counts = rank.spec_state.qsa.counts;
                        breq.qsa_partial_slot_stride = qview.partial_slot_stride;
                        breq.qsa_partial_layer_stride = qview.partial_layer_stride;
                        breq.qsa_hist_partial_state_stride =
                            rank.spec_state.qsa.partial_state_stride;
                        breq.qsa_count_slot_stride = qview.count_slot_stride;
                        breq.qsa_count_layer_stride = qview.count_layer_stride;
                        breq.qsa_hist_count_state_stride =
                            rank.spec_state.qsa.count_state_stride;
                        breq.qsa_num_states = qview.num_qsa_states;
                        breq.qsa_partial_elems = qview.compress_ratio * qview.head_dim;
                        qsa_ok = breq.qsa_num_states > 0u;
                    }
                    bool ple_ok = false;
                    if (rank.spec_pools.ple != nullptr &&
                        rank.spec_state.ple.store != nullptr &&
                        rank.spec_state.ple.state_stride != 0u) {
                        const auto pview = rank.spec_pools.ple->device_view();
                        breq.ple_base = reinterpret_cast<uint16_t*>(pview.base);
                        breq.ple_hist_store =
                            reinterpret_cast<const uint16_t*>(rank.spec_state.ple.store);
                        breq.ple_slot_stride = pview.slot_stride;
                        breq.ple_layer_stride = pview.layer_stride;
                        breq.ple_hist_state_stride = rank.spec_state.ple.state_stride;
                        breq.ple_num_states = rank.spec_pools.ple->num_ple_states();
                        breq.ple_history_elems = static_cast<uint32_t>(
                            pview.history_stride * ::shelf::kernel::kPleConvHistory);
                        ple_ok = breq.ple_num_states > 0u;
                    }
                    bool rb_valid = true;
                    for (std::size_t c = 0u; c < cn; ++c) {
                        if (chunk_accepted[c] >= chunk_drafts[c]) continue;
                        const MtpSpecBatchSlot& slot = slots[chunk[c]];
                        const uint32_t rb_idx = breq.rollback_count;
                        const uint32_t conv_r = chunk_row_begin[c] + chunk_accepted[c];
                        const uint32_t qsa_r = chunk_row_begin[c] + chunk_accepted[c] + 1u;
                        uint32_t rflags = 0u;
                        if (breq.has_gdn) {
                            if (breq.gdn_hist_conv_base == nullptr ||
                                breq.gdn_hist_row_stride < breq.gdn_conv_slot_stride ||
                                conv_r >= rank.history.rows) {
                                rb_valid = false;
                                break;
                            }
                            rflags |= 1u;
                        }
                        if (rank.spec_pools.qsa != nullptr) {
                            if (!qsa_ok || qsa_r >= rank.spec_state.qsa.rows) {
                                rb_valid = false;
                                break;
                            }
                            rflags |= 2u;
                        }
                        if (rank.spec_pools.ple != nullptr) {
                            if (!ple_ok || qsa_r >= rank.spec_state.ple.rows) {
                                rb_valid = false;
                                break;
                            }
                            rflags |= 2u;
                        }
                        breq.rollback_slots[rb_idx] = slot.sequence->slot;
                        breq.rollback_gdn_conv_rows[rb_idx] = conv_r;
                        breq.rollback_qsa_rows[rb_idx] = qsa_r;
                        breq.rollback_flags[rb_idx] = rflags;
                        ++breq.rollback_count;
                    }
                    if (!rb_valid) break;

                    if (all_hidden_ready) {
                        if (ri == 0u) {
                            const auto* src_base = static_cast<const uint8_t*>(
                                context.target->normed_token_hidden.data<void>());
                            for (std::size_t c = 0u; c < cn; ++c) {
                                MtpDrafter& d = *slots[chunk[c]].drafter;
                                const std::size_t row_bytes = d.hidden_width * sizeof(bf16_t);
                                breq.copy_srcs[c] = src_base +
                                    static_cast<std::size_t>(chunk_row_begin[c]) * row_bytes;
                                breq.copy_dsts[c] =
                                    static_cast<uint8_t*>(d.hidden_cache.data<void>());
                                breq.copy_bytes[c] =
                                    static_cast<uint32_t>(chunk_committed[c] * row_bytes);
                            }
                            breq.copy_hidden_count = static_cast<uint32_t>(cn);
                            rank_copied_hidden[ri] = true;
                        } else if (rank.target != nullptr &&
                                   rank.target->normed_token_hidden.data<void>() != nullptr) {
                            bool peer_ok = true;
                            for (std::size_t c = 0u; c < cn; ++c) {
                                const MtpDrafter& d = *slots[chunk[c]].drafter;
                                if (ri - 1u >= d.peers.size() ||
                                    d.peers[ri - 1u].owner == nullptr ||
                                    d.peers[ri - 1u].owner->hidden_cache.ndim() == 0u ||
                                    chunk_committed[c] >
                                        d.peers[ri - 1u].owner->hidden_cache.dim(0)) {
                                    peer_ok = false;
                                    break;
                                }
                            }
                            if (peer_ok) {
                                const auto* peer_src = static_cast<const uint8_t*>(
                                    rank.target->normed_token_hidden.data<void>());
                                for (std::size_t c = 0u; c < cn; ++c) {
                                    MtpDrafter& d = *slots[chunk[c]].drafter;
                                    const std::size_t row_bytes = d.hidden_width * sizeof(bf16_t);
                                    breq.copy_srcs[c] = peer_src +
                                        static_cast<std::size_t>(chunk_row_begin[c]) * row_bytes;
                                    breq.copy_dsts[c] = static_cast<uint8_t*>(
                                        d.peers[ri - 1u].owner->hidden_cache.data<void>());
                                    breq.copy_bytes[c] =
                                        static_cast<uint32_t>(chunk_committed[c] * row_bytes);
                                }
                                breq.copy_hidden_count = static_cast<uint32_t>(cn);
                                rank_copied_hidden[ri] = true;
                            }
                        }
                    }

                    auto sub = rank.target->config.custom_decode.submit_mcu_mtp_batch_commit(
                        rank.target->custom_decode_cache, breq);
                    if (!sub.ok()) {
                        submit_status = sub.status();
                        break;
                    }
                    if (sub.value() == 0u) break;
                    epochs[ri] = sub.value();
                    ++submitted;
                }
                for (std::size_t ri = 0u; ri < submitted; ++ri) {
                    const Status wst =
                        context.ranks[ri].target->config.custom_decode.wait_mcu_mtp_batch_commit(
                            context.ranks[ri].target->custom_decode_cache, epochs[ri], 0u);
                    if (!wst.ok() && submit_status.ok()) submit_status = wst;
                }
                if (!submit_status.ok()) return submit_status;
                if (submitted == context.ranks.size()) {
                    mcu_batch_commit_all_done = true;
                    mcu_batch_hidden_copied = all_hidden_ready &&
                        std::all_of(rank_copied_hidden.begin(), rank_copied_hidden.end(),
                                    [](bool v) { return v; });
                    restore_done = std::chrono::steady_clock::now();
                    compact_done = restore_done;
                } else if (submitted > 0u) {
                    for (std::size_t ri = submitted; ri < context.ranks.size(); ++ri) {
                        MtpGdnRankState& rank = context.ranks[ri];
                        auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                        if (!scope.ok()) return scope.status();
                        conv_entries.clear();
                        spec_entries.clear();
                        for (std::size_t c = 0u; c < cn; ++c) {
                            if (chunk_accepted[c] >= chunk_drafts[c]) continue;
                            const MtpSpecBatchSlot& slot = slots[chunk[c]];
                            if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                                conv_entries.push_back(GdnConvRestoreEntry{
                                    slot.sequence->slot,
                                    chunk_row_begin[c] + chunk_accepted[c],
                                });
                            }
                            spec_entries.emplace_back(
                                slot.sequence->slot,
                                chunk_row_begin[c] + chunk_accepted[c] + 1u);
                        }
                        if (!conv_entries.empty()) {
                            Status conv = restore_gdn_spec_conv_batch(
                                *rank.pool, rank.history, conv_entries.data(),
                                static_cast<uint32_t>(conv_entries.size()), rank.stream);
                            if (!conv.ok()) return conv;
                        }
                        if (!spec_entries.empty()) {
                            Status spec_st = restore_rank_spec_state_batch(rank, spec_entries);
                            if (!spec_st.ok()) return spec_st;
                        }
                        if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                            GdnCompactLogDeviceView compact = make_gdn_compact_view(
                                rank.compact_delta, rank.compact_k, rank.compact_a,
                                rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                                rank.compact_a_layer_stride);
                            Status st = commit_gdn_compact_log_batch(
                                *rank.pool, compact, commits, rank.gdn_key_heads,
                                rank.stream, true);
                            if (!st.ok()) return st;
                        }
                    }
                    mcu_batch_commit_all_done = true;
                    restore_done = std::chrono::steady_clock::now();
                    compact_done = restore_done;
                }
            }
            if (!mcu_batch_commit_all_done) {
                for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                    MtpGdnRankState& rank = context.ranks[ri];
                    auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                    if (!scope.ok()) return scope.status();
                    conv_entries.clear();
                    spec_entries.clear();
                    for (std::size_t c = 0u; c < cn; ++c) {
                        if (chunk_accepted[c] >= chunk_drafts[c]) continue;
                        const MtpSpecBatchSlot& slot = slots[chunk[c]];
                        if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                            conv_entries.push_back(GdnConvRestoreEntry{
                                slot.sequence->slot,
                                chunk_row_begin[c] + chunk_accepted[c],
                            });
                        }
                        spec_entries.emplace_back(
                            slot.sequence->slot,
                            chunk_row_begin[c] + chunk_accepted[c] + 1u);
                    }
                    if (!conv_entries.empty()) {
                        Status conv = restore_gdn_spec_conv_batch(
                            *rank.pool, rank.history, conv_entries.data(),
                            static_cast<uint32_t>(conv_entries.size()), rank.stream);
                        if (!conv.ok()) return conv;
                    }
                    if (!spec_entries.empty()) {
                        Status spec_st = restore_rank_spec_state_batch(rank, spec_entries);
                        if (!spec_st.ok()) return spec_st;
                    }
                }
                restore_done = std::chrono::steady_clock::now();
                for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                    MtpGdnRankState& rank = context.ranks[ri];
                    if (rank.pool == nullptr || rank.pool->num_gdn_states() == 0u) {
                        continue;
                    }
                    auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                    if (!scope.ok()) return scope.status();
                    GdnCompactLogDeviceView compact = make_gdn_compact_view(
                        rank.compact_delta, rank.compact_k, rank.compact_a,
                        rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                        rank.compact_a_layer_stride);
                    Status st = commit_gdn_compact_log_batch(
                        *rank.pool, compact, commits, rank.gdn_key_heads, rank.stream, true);
                    if (!st.ok()) return st;
                }
                compact_done = std::chrono::steady_clock::now();
            }
        } else {
            kernel::GdnCommitBatch pre_commits = commits;
            kernel::GdnCommitBatch post_commits{};
            post_commits.anchor_write = false;
            for (std::size_t c = 0u; c < cn; ++c) {
                if (mid_boundary_pos[c] == 0u) continue;
                const std::size_t i = chunk[c];
                const uint32_t prefix = mid_boundary_pos[c] - drafts[i].position;
                pre_commits.entries[c].row_count = prefix;
                post_commits.entries[post_commits.count++] = {
                    slots[i].sequence->slot,
                    chunk_row_begin[c] + prefix,
                    chunk_committed[c] - prefix,
                };
            }
            for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                MtpGdnRankState& rank = context.ranks[ri];
                auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                if (!scope.ok()) return scope.status();
                conv_entries.clear();
                spec_entries.clear();
                for (std::size_t c = 0u; c < cn; ++c) {
                    const std::size_t i = chunk[c];
                    const MtpSpecBatchSlot& slot = slots[i];
                    if (mid_boundary_pos[c] != 0u) {
                        const uint32_t prefix = mid_boundary_pos[c] - drafts[i].position;
                        if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                            conv_entries.push_back(GdnConvRestoreEntry{
                                slot.sequence->slot,
                                chunk_row_begin[c] + prefix - 1u,
                            });
                        }
                        spec_entries.emplace_back(
                            slot.sequence->slot,
                            chunk_row_begin[c] + prefix);
                    } else if (chunk_accepted[c] < chunk_drafts[c]) {
                        if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                            conv_entries.push_back(GdnConvRestoreEntry{
                                slot.sequence->slot,
                                chunk_row_begin[c] + chunk_accepted[c],
                            });
                        }
                        spec_entries.emplace_back(
                            slot.sequence->slot,
                            chunk_row_begin[c] + chunk_accepted[c] + 1u);
                    }
                }
                if (!conv_entries.empty()) {
                    Status conv = restore_gdn_spec_conv_batch(
                        *rank.pool, rank.history, conv_entries.data(),
                        static_cast<uint32_t>(conv_entries.size()), rank.stream);
                    if (!conv.ok()) return conv;
                }
                if (!spec_entries.empty()) {
                    Status spec_st = restore_rank_spec_state_batch(rank, spec_entries);
                    if (!spec_st.ok()) return spec_st;
                }
            }
            for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                MtpGdnRankState& rank = context.ranks[ri];
                if (rank.pool == nullptr || rank.pool->num_gdn_states() == 0u) {
                    continue;
                }
                auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                if (!scope.ok()) return scope.status();
                GdnCompactLogDeviceView compact = make_gdn_compact_view(
                    rank.compact_delta, rank.compact_k, rank.compact_a,
                    rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                    rank.compact_a_layer_stride);
                Status st = commit_gdn_compact_log_batch(
                    *rank.pool, compact, pre_commits, rank.gdn_key_heads, rank.stream, true);
                if (!st.ok()) return st;
            }
            for (std::size_t c = 0u; c < cn; ++c) {
                if (mid_boundary_pos[c] == 0u) continue;
                const MtpSpecBatchSlot& slot = slots[chunk[c]];
                const uint32_t saved_pos = slot.sequence->position;
                slot.sequence->position = mid_boundary_pos[c];
                slot.capture_target_boundary(slot.capture_target_context, mid_boundary_pos[c]);
                slot.sequence->position = saved_pos;
            }
            for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                MtpGdnRankState& rank = context.ranks[ri];
                auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                if (!scope.ok()) return scope.status();
                conv_entries.clear();
                spec_entries.clear();
                for (std::size_t c = 0u; c < cn; ++c) {
                    if (mid_boundary_pos[c] == 0u) continue;
                    const MtpSpecBatchSlot& slot = slots[chunk[c]];
                    if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) {
                        conv_entries.push_back(GdnConvRestoreEntry{
                            slot.sequence->slot,
                            chunk_row_begin[c] + chunk_accepted[c],
                        });
                    }
                    if (chunk_accepted[c] < chunk_drafts[c]) {
                        spec_entries.emplace_back(
                            slot.sequence->slot,
                            chunk_row_begin[c] + chunk_accepted[c] + 1u);
                    }
                }
                if (!conv_entries.empty()) {
                    Status conv = restore_gdn_spec_conv_batch(
                        *rank.pool, rank.history, conv_entries.data(),
                        static_cast<uint32_t>(conv_entries.size()), rank.stream);
                    if (!conv.ok()) return conv;
                }
                if (!spec_entries.empty()) {
                    Status spec_st = restore_rank_spec_state_batch(rank, spec_entries);
                    if (!spec_st.ok()) return spec_st;
                }
            }
            restore_done = std::chrono::steady_clock::now();
            for (std::size_t ri = 0u; ri < context.ranks.size(); ++ri) {
                MtpGdnRankState& rank = context.ranks[ri];
                if (rank.pool == nullptr || rank.pool->num_gdn_states() == 0u) {
                    continue;
                }
                auto scope = shelf::gpu::ScopedDevice::create(rank.device);
                if (!scope.ok()) return scope.status();
                GdnCompactLogDeviceView compact = make_gdn_compact_view(
                    rank.compact_delta, rank.compact_k, rank.compact_a,
                    rank.compact_delta_layer_stride, rank.compact_k_layer_stride,
                    rank.compact_a_layer_stride);
                Status st = commit_gdn_compact_log_batch(
                    *rank.pool, compact, post_commits, rank.gdn_key_heads, rank.stream, true);
                if (!st.ok()) return st;
            }
            compact_done = std::chrono::steady_clock::now();
        }
        const double restore_ms =
            std::chrono::duration<double, std::milli>(restore_done - restore_started).count();
        const double compact_ms =
            std::chrono::duration<double, std::milli>(compact_done - restore_done).count();

        cache_copies.clear();
        const int target_dev = slots[chunk[0]].drafter->target_device;
        bool batch_cache_ok =
            mcu_batch_hidden_copied || context.target->normed_token_hidden.data<void>() != nullptr;
        for (std::size_t c = 0u; c < cn && batch_cache_ok && !mcu_batch_hidden_copied; ++c) {
            const MtpDrafter& d = *slots[chunk[c]].drafter;
            if (d.target_device != target_dev || d.hidden_cache.ndim() == 0 ||
                chunk_committed[c] > d.hidden_cache.dim(0)) {
                batch_cache_ok = false;
            }
        }
        if (batch_cache_ok && !mcu_batch_hidden_copied) {
            auto scope = shelf::gpu::ScopedDevice::create(target_dev);
            if (!scope.ok()) return scope.status();
            const auto* src_base =
                static_cast<const uint8_t*>(context.target->normed_token_hidden.data<void>());
            for (std::size_t c = 0u; c < cn; ++c) {
                MtpDrafter& drafter = *slots[chunk[c]].drafter;
                const std::size_t row_bytes = drafter.hidden_width * sizeof(bf16_t);
                cache_copies.push_back(DeviceCopyRange{
                    drafter.hidden_cache.data<void>(),
                    src_base + static_cast<std::size_t>(chunk_row_begin[c]) * row_bytes,
                    static_cast<std::size_t>(chunk_committed[c]) * row_bytes,
                });
            }
            Status copy = copy_device_ranges_batch(
                cache_copies.data(), static_cast<uint32_t>(cache_copies.size()), stream);
            if (!copy.ok()) return copy;
            if (context.ranks.size() > 1u) {
                for (std::size_t ri = 1u; ri < context.ranks.size(); ++ri) {
                    const MtpGdnRankState& rank = context.ranks[ri];
                    if (rank.target == nullptr ||
                        rank.target->normed_token_hidden.data<void>() == nullptr) {
                        continue;
                    }
                    bool peer_cache_ok = true;
                    for (std::size_t c = 0u; c < cn; ++c) {
                        const MtpDrafter& d = *slots[chunk[c]].drafter;
                        if (ri - 1u >= d.peers.size() || d.peers[ri - 1u].owner == nullptr ||
                            d.peers[ri - 1u].owner->hidden_cache.ndim() == 0u ||
                            chunk_committed[c] > d.peers[ri - 1u].owner->hidden_cache.dim(0)) {
                            peer_cache_ok = false;
                            break;
                        }
                    }
                    if (!peer_cache_ok) continue;
                    auto peer_scope = shelf::gpu::ScopedDevice::create(rank.device);
                    if (!peer_scope.ok()) return peer_scope.status();
                    cache_copies.clear();
                    const auto* peer_src = static_cast<const uint8_t*>(
                        rank.target->normed_token_hidden.data<void>());
                    for (std::size_t c = 0u; c < cn; ++c) {
                        MtpDrafter& d = *slots[chunk[c]].drafter;
                        const std::size_t row_bytes = d.hidden_width * sizeof(bf16_t);
                        cache_copies.push_back(DeviceCopyRange{
                            d.peers[ri - 1u].owner->hidden_cache.data<void>(),
                            peer_src + static_cast<std::size_t>(chunk_row_begin[c]) * row_bytes,
                            static_cast<std::size_t>(chunk_committed[c]) * row_bytes,
                        });
                    }
                    Status pcopy = copy_device_ranges_batch(
                        cache_copies.data(), static_cast<uint32_t>(cache_copies.size()),
                        rank.stream);
                    if (!pcopy.ok()) return pcopy;
                }
            }
        }
        for (std::size_t c = 0u; c < cn; ++c) {
            const std::size_t i = chunk[c];
            const MtpSpecBatchSlot& slot = slots[i];
            MtpDrafter& drafter = *slot.drafter;
            const uint32_t page_tokens = slot.sequence->kv_pool()->page_tokens();
            if (page_tokens == 0u) {
                return Status::invalid_state("mtp accept: page_tokens is zero", __FILE__, __LINE__);
            }
            if (!batch_cache_ok) {
                Status cache = cache_target_hidden(
                    drafter, *context.target, chunk_row_begin[c], chunk_committed[c], 0u, stream);
                if (!cache.ok()) return cache;
            }
            if (drafts[i].decode_only) {
                drafter.sample_index += 1u;
                drafter.last_tokens.assign(1u, slot.pending_token);
                drafter.last_position = drafts[i].position;
                drafter.last_hidden_offset = 0u;
                Status rollback = spec_trim_kv_to_position(*slot.sequence, page_tokens, stream);
                if (!rollback.ok()) return rollback;
                if (end_boundary_pos[c] != 0u) {
                    slot.capture_target_boundary(slot.capture_target_context, end_boundary_pos[c]);
                }
                record_decode_gap(drafter, drafts[i].position);
                drafter.timing.rounds += 1u;
                drafter.timing.generated_tokens += 1u;
                drafter.timing.verify_rows += 1u;
            } else {
                drafter.sample_index += static_cast<uint64_t>(drafts[i].drafts) + 1u;
                drafter.last_tokens.resize(chunk_committed[c]);
                drafter.last_tokens[0] = slot.pending_token;
                for (uint32_t j = 0u; j < chunk_accepted[c]; ++j) {
                    drafter.last_tokens[j + 1u] = drafts[i].proposals[j];
                }
                drafter.last_position = drafts[i].position;
                drafter.last_hidden_offset = 0u;
                if (chunk_accepted[c] == chunk_drafts[c]) {
                    Status rollback = spec_trim_kv_to_position(*slot.sequence, page_tokens, stream);
                    if (!rollback.ok()) return rollback;
                    drafter.timing.full_accepts += 1u;
                } else {
                    slot.sequence->position = drafts[i].position + chunk_committed[c];
                    Status rollback = spec_trim_kv_to_position(*slot.sequence, page_tokens, stream);
                    if (!rollback.ok()) return rollback;
                    drafter.timing.partial_accepts += 1u;
                    drafter.timing.gdn_restores += 1u;
                    drafter.timing.gdn_restore_ms += restore_ms;
                }
                if (end_boundary_pos[c] != 0u) {
                    slot.capture_target_boundary(slot.capture_target_context, end_boundary_pos[c]);
                }
                drafter.timing.compact_replay_ms += compact_ms;
            }
            out.slots[i] = chunk_outs[c];
        }
    }

    std::vector<std::size_t> decode_pending;
    decode_pending.reserve(decode_candidates.size() - decode_cursor);
    for (std::size_t idx = decode_cursor; idx < decode_candidates.size(); ++idx) {
        decode_pending.push_back(decode_candidates[idx]);
    }
    if (!decode_pending.empty()) {
        uint32_t decode_cap = context.target->config.max_batch_rows;
        if (context.target->config.max_scheduled_requests != 0u) {
            decode_cap = std::min(decode_cap, context.target->config.max_scheduled_requests);
        }
        if (context.target->config.max_scheduled_output_rows != 0u) {
            decode_cap = std::min(decode_cap, context.target->config.max_scheduled_output_rows);
        }
        if (decode_cap == 0u) decode_cap = 1u;
        for (std::size_t begin = 0u; begin < decode_pending.size(); begin += decode_cap) {
            const std::size_t end =
                std::min(begin + static_cast<std::size_t>(decode_cap), decode_pending.size());
            const uint32_t n = static_cast<uint32_t>(end - begin);
            token_ids.clear();
            token_ids.reserve(n);
            requests.clear();
            requests.reserve(n);
            std::vector<uint32_t> positions(n, 0u);
            for (uint32_t b = 0u; b < n; ++b) {
                const MtpSpecBatchSlot& slot = slots[decode_pending[begin + b]];
                positions[b] = slot.sequence->position;
                token_ids.push_back(slot.pending_token);
                ScheduledRequest req;
                req.sequence = slot.sequence;
                req.handle = slot.sequence->request_handle();
                req.execution_class = ::shelf::runtime::ExecutionClass::DECODE;
                req.token_begin = b;
                req.num_tokens = 1u;
                req.prefix_tokens = positions[b];
                req.compute_logits = true;
                req.sample = true;
                req.num_output_rows = 1u;
                req.sampling = slot.drafter->sampling;
                req.sampling_index = slot.drafter->sample_index;
                req.presence_tokens = slot.drafter->presence_tokens;
                req.presence_token_count = slot.drafter->presence_token_count;
                requests.push_back(req);
            }
            ScheduledBatch batch;
            batch.token_ids = token_ids.data();
            batch.token_ids_location = ::shelf::runtime::TokenIdsLocation::Host;
            batch.requests = requests;
            batch.num_tokens = n;
            batch.num_requests = n;
            batch.num_decode_requests = n;
            batch.num_verify_requests = 0u;
            batch.num_prefill_requests = 0u;
            batch.speculative_verify = false;
            batch.sampled_ids_only = !mtp_top2_enabled();

            MtpDrafter& leader = *slots[decode_pending[begin]].drafter;
            BatchExecutionOutput dec_output;
            const int32_t* dec_sampled = nullptr;
            if (leader.tp_hook == nullptr && context.target->host_sampled_staging != nullptr &&
                context.target->host_sampled_staging_bytes >=
                    static_cast<std::size_t>(n) * sizeof(int32_t)) {
                auto submitted = submit_batch(*context.target, batch, stream);
                if (!submitted.ok()) return submitted.status();
                auto* host_sampled =
                    static_cast<int32_t*>(context.target->host_sampled_staging);
                auto completed = complete_batch_with_samples(
                    *context.target, std::move(submitted.value()), stream, n);
                if (!completed.ok()) return completed.status();
                dec_output = completed.release();
                dec_sampled = host_sampled;
            } else {
                auto executed = leader.tp_hook != nullptr
                    ? leader.tp_hook->on_execute(batch)
                    : execute_batch(*context.target, batch, stream);
                if (!executed.ok()) return executed.status();
                dec_output = executed.release();
                sampled.assign(n, -1);
                const hipError_t err = hipMemcpy(
                    sampled.data(), dec_output.sampled_tokens.data<int32_t>(),
                    static_cast<std::size_t>(n) * sizeof(int32_t),
                    hipMemcpyDeviceToHost);
                if (err != hipSuccess) {
                    return Status::hip_error("mtp batch decode sample copy",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                dec_sampled = sampled.data();
            }
            if (dec_output.num_outputs < n) {
                return Status::invalid_state("mtp batch decode output rows mismatch",
                                             __FILE__, __LINE__);
            }
            ++out.verify_chunks;
            total_rows += n;
            bool dec_batch_cache_ok = context.target->normed_token_hidden.data<void>() != nullptr;
            const int dec_target_dev = slots[decode_pending[begin]].drafter->target_device;
            for (uint32_t b = 0u; b < n && dec_batch_cache_ok; ++b) {
                const MtpDrafter& d = *slots[decode_pending[begin + b]].drafter;
                if (d.target_device != dec_target_dev || d.hidden_cache.ndim() == 0u ||
                    d.hidden_cache.dim(0) < 1u) {
                    dec_batch_cache_ok = false;
                }
            }
            if (dec_batch_cache_ok) {
                auto scope = shelf::gpu::ScopedDevice::create(dec_target_dev);
                if (!scope.ok()) return scope.status();
                cache_copies.clear();
                const auto* src_base = static_cast<const uint8_t*>(
                    context.target->normed_token_hidden.data<void>());
                for (uint32_t b = 0u; b < n; ++b) {
                    MtpDrafter& d = *slots[decode_pending[begin + b]].drafter;
                    const std::size_t row_bytes = d.hidden_width * sizeof(bf16_t);
                    cache_copies.push_back(DeviceCopyRange{
                        d.hidden_cache.data<void>(),
                        src_base + static_cast<std::size_t>(b) * row_bytes,
                        row_bytes,
                    });
                }
                Status copy = copy_device_ranges_batch(
                    cache_copies.data(), static_cast<uint32_t>(cache_copies.size()), stream);
                if (!copy.ok()) return copy;
                for (std::size_t ri = 1u; ri < context.ranks.size(); ++ri) {
                    const MtpGdnRankState& rank = context.ranks[ri];
                    if (rank.target == nullptr ||
                        rank.target->normed_token_hidden.data<void>() == nullptr) {
                        continue;
                    }
                    bool peer_ok = true;
                    for (uint32_t b = 0u; b < n; ++b) {
                        const MtpDrafter& d = *slots[decode_pending[begin + b]].drafter;
                        if (ri - 1u >= d.peers.size() || d.peers[ri - 1u].owner == nullptr ||
                            d.peers[ri - 1u].owner->hidden_cache.ndim() == 0u ||
                            d.peers[ri - 1u].owner->hidden_cache.dim(0) < 1u) {
                            peer_ok = false;
                            break;
                        }
                    }
                    if (!peer_ok) continue;
                    auto peer_scope = shelf::gpu::ScopedDevice::create(rank.device);
                    if (!peer_scope.ok()) return peer_scope.status();
                    cache_copies.clear();
                    const auto* peer_src = static_cast<const uint8_t*>(
                        rank.target->normed_token_hidden.data<void>());
                    for (uint32_t b = 0u; b < n; ++b) {
                        MtpDrafter& d = *slots[decode_pending[begin + b]].drafter;
                        const std::size_t row_bytes = d.hidden_width * sizeof(bf16_t);
                        cache_copies.push_back(DeviceCopyRange{
                            d.peers[ri - 1u].owner->hidden_cache.data<void>(),
                            peer_src + static_cast<std::size_t>(b) * row_bytes,
                            row_bytes,
                        });
                    }
                    Status pcopy = copy_device_ranges_batch(
                        cache_copies.data(), static_cast<uint32_t>(cache_copies.size()),
                        rank.stream);
                    if (!pcopy.ok()) return pcopy;
                }
            }
            for (uint32_t b = 0u; b < n; ++b) {
                const std::size_t i = decode_pending[begin + b];
                const MtpSpecBatchSlot& slot = slots[i];
                MtpDrafter& drafter = *slot.drafter;
                const uint32_t pos = positions[b];
                if (!dec_batch_cache_ok) {
                    Status cache = cache_target_hidden(drafter, *context.target, b, 1u, 0u, stream);
                    if (!cache.ok()) return cache;
                }
                drafter.sample_index += 1u;
                drafter.last_tokens.assign(1u, slot.pending_token);
                drafter.last_position = pos;
                drafter.last_hidden_offset = 0u;
                if (slot.capture_target_boundary != nullptr &&
                    slot.capture_page_tokens != 0u &&
                    !drafter.needs_block_align &&
                    drafter.sequence->position == pos &&
                    (pos + 1u) % slot.capture_page_tokens == 0u) {
                    slot.capture_target_boundary(slot.capture_target_context, pos + 1u);
                }
                record_decode_gap(drafter, pos);
                drafter.timing.rounds += 1u;
                drafter.timing.generated_tokens += 1u;
                drafter.timing.verify_rows += 1u;
                MtpIterationOutput slot_out;
                slot_out.emitted[0] = dec_sampled[b];
                slot_out.emitted_count = 1u;
                slot_out.pending_token = dec_sampled[b];
                slot_out.finished =
                    !slot.ignore_eos &&
                    shelf::scheduling::is_stop_token(context.target->config.stop_tokens,
                                                     dec_sampled[b]);
                out.slots[i] = slot_out;
            }
        }
    }
    out.total_rows = total_rows;
    out.draft_forwards = draft_forwards;
    out.rounds = 1u;
    out.round_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    return out;
}

Status mtp_warmup_draft_from_hidden(
    MtpDrafter& drafter,
    const gpu::Tensor& target_hidden,
    uint32_t target_row_begin,
    const int32_t* prompt_tokens,
    uint32_t prompt_begin,
    uint32_t prompt_end,
    uint32_t prompt_count,
    hipStream_t stream) {
    if (!drafter.initialized) {
        return Status::invalid_state("mtp warmup: drafter is not initialized",
                                     __FILE__, __LINE__);
    }
    if (prompt_end > prompt_begin && (prompt_tokens == nullptr || prompt_end >= prompt_count ||
        target_hidden.ndim() == 0u || target_row_begin > target_hidden.dim(0) ||
        prompt_end - prompt_begin > target_hidden.dim(0) - target_row_begin)) {
        return Status::invalid_argument("mtp warmup range exceeds prompt or hidden rows", __FILE__, __LINE__);
    }
    if (prompt_begin >= prompt_end) {
        return Status::make_ok();
    }
    const uint32_t mtp_limit = draft_executor(drafter).config.max_batch_rows;
    if (mtp_limit == 0u) {
        return Status::invalid_state("mtp warmup: zero draft batch rows",
                                     __FILE__, __LINE__);
    }
    std::vector<int32_t> mtp_tokens;
    const uint32_t page_tokens = draft_kv_pool(drafter).page_tokens();
    const uint32_t pinned_pages = draft_sink_pages(
        drafter.sink_tokens, page_tokens, drafter.ring_pages, draft_kv_pool(drafter).dtype());
    const bool wraps = drafter.ring_pages != 0u &&
        drafter.ring_pages < ::shelf::runtime::kv_pages_for_context(drafter.max_seq_len, page_tokens);
    const uint64_t pinned_end = static_cast<uint64_t>(pinned_pages) * page_tokens;
    const uint64_t rolling_capacity = static_cast<uint64_t>(drafter.ring_pages - pinned_pages) * page_tokens;
    const uint32_t window_begin = prompt_count - std::min(prompt_count, drafter.window_tokens);
    const uint32_t tail_begin = window_begin / kDraftWindowBlockTokens * kDraftWindowBlockTokens;
    const uint64_t sink_end = draft_sink_rows(drafter.sink_tokens);
    for (uint32_t mtp_begin = prompt_begin, mtp_end; mtp_begin < prompt_end; mtp_begin = mtp_end) {
        mtp_end = mtp_begin + std::min(prompt_end - mtp_begin, mtp_limit);
        if (drafter.ring_pages != 0u) {
            if (mtp_begin >= sink_end && mtp_begin < tail_begin) {
                if (drafter.kv_valid_from < tail_begin) drafter.kv_valid_from = tail_begin;
                mtp_end = std::min(prompt_end, tail_begin);
                continue;
            }
            if (mtp_begin < sink_end && sink_end < tail_begin) {
                mtp_end = static_cast<uint32_t>(std::min<uint64_t>(mtp_end, sink_end));
            }
        }
        if (wraps) {
            const uint64_t first = static_cast<uint64_t>(mtp_begin) + 1u;
            uint64_t first_visible = (first - std::min<uint64_t>(first, drafter.window_tokens)) /
                kDraftWindowBlockTokens * kDraftWindowBlockTokens;
            if (drafter.kv_valid_from > first_visible) first_visible = drafter.kv_valid_from;
            mtp_end = static_cast<uint32_t>(std::min<uint64_t>(
                mtp_end, std::max(pinned_end, first_visible) + rolling_capacity));
        }
        const uint32_t mtp_rows = mtp_end - mtp_begin;
        mtp_tokens.resize(mtp_rows);
        for (uint32_t i = 0u; i < mtp_rows; ++i) {
            mtp_tokens[i] = prompt_tokens[mtp_begin + i + 1u];
        }
        Status copy = copy_hidden_to_all(
            drafter, target_hidden, target_row_begin + (mtp_begin - prompt_begin),
            mtp_rows, stream);
        if (!copy.ok()) return copy;
        auto mtp_output = run_mtp_forward(drafter, mtp_tokens, mtp_begin, false, stream);
        if (!mtp_output.ok()) return mtp_output.status();
    }
    return Status::make_ok();
}

Status mtp_warmup_startup_draft(MtpDrafter& drafter, hipStream_t stream) {
    if (!drafter.initialized || !drafter.sequence || drafter.tp_hook || !drafter.peers.empty() ||
        !drafter.sequence->is_usable() || drafter.sequence->position != 0u) {
        return Status::invalid_state("MTP warmup requires an empty single-device slot", __FILE__, __LINE__);
    }
    auto& exec = draft_executor(drafter);
    auto& pool = draft_kv_pool(drafter);
    auto& seq = *drafter.sequence;
    const auto& hidden = exec.input_hidden;
    if (hidden.ndim() != 2u || !pool.page_tokens() || pool.sink_slots()) return Status::make_ok();
    const uint32_t first = std::min<uint32_t>({exec.config.max_batch_rows,
        static_cast<uint32_t>(hidden.dim(0)), 512u});
    const uint32_t second = std::min(first, 192u);
    const uint32_t count = first + second;
    const uint32_t pages = drafter.ring_pages ? drafter.ring_pages : pool.num_truly_free_pages();
    if (first < 16u || count >= drafter.max_seq_len ||
        count > static_cast<uint64_t>(pages) * pool.page_tokens() ||
        !draft_window_mask_is_all_ones(drafter, 0u, first) ||
        !draft_window_mask_is_all_ones(drafter, first, second)) return Status::make_ok();
    if (seq.block_table.size() < drafter.ring_pages ||
        (!drafter.ring_pages && !seq.block_table.empty()))
        return Status::invalid_state("MTP warmup has an inconsistent block table", __FILE__, __LINE__);

    WarmupStorage storage;
    storage.slot(hidden.data<bf16_t>(), static_cast<std::size_t>(first) * hidden.strides_data()[0], 0u);
    storage.recurrent(draft_gdn_pool(drafter), seq.slot);
    storage.tensor(draft_slot_pool(drafter).device_block_table(seq.slot));
    Status st = storage.pages(pool, std::span(seq.block_table).first(drafter.ring_pages), count);
    if (!st.ok()) return st;
    std::optional<state::PagedKVPool> initial_pool;
    if (!drafter.ring_pages) initial_pool.emplace(pool);
    st = storage.save(stream);
    if (st.code() == Status::Code::insufficient_memory) return Status::make_ok();
    if (!st.ok()) return st;

    const int32_t dummy = exec.model.geometry.vocab_size > 1u ? 1 : 0;
    const std::vector<int32_t> tokens(first, dummy);
    const auto zero = hipMemsetAsync(hidden.data<void>(), 0,
        static_cast<std::size_t>(first) * hidden.strides_data()[0] * sizeof(bf16_t), stream);
    if (zero == hipSuccess) {
        auto warmed = run_mtp_forward_tokens(drafter, tokens.data(), first,
            TokenIdsLocation::Host, 0u, false, stream);
        st = warmed.status();
        if (st.ok()) {
            st = run_mtp_forward_tokens(drafter, tokens.data(), second,
                TokenIdsLocation::Host, first, false, stream).status();
        }
    } else {
        st = Status::hip_error("MTP warmup input", hipGetErrorString(zero), __FILE__, __LINE__);
    }

    const auto sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess)
        return Status::hip_error("MTP warmup", hipGetErrorString(sync), __FILE__, __LINE__);
    const Status rewind = rewind_one_sequence(seq, 0u, 0u, stream);
    if (!rewind.ok()) return rewind;
    if (initial_pool) pool = std::move(*initial_pool);
    const auto clear = hipStreamSynchronize(stream);
    if (clear != hipSuccess)
        return Status::hip_error("MTP warmup rewind", hipGetErrorString(clear), __FILE__, __LINE__);
    const Status restored = storage.restore();
    return restored.ok() ? st : restored;
}

Status mtp_cache_target_hidden(
    MtpDrafter& drafter,
    const Executor& target,
    uint32_t row_base,
    uint32_t rows,
    uint32_t dst_row,
    hipStream_t stream) {
    return cache_target_hidden(drafter, target, row_base, rows, dst_row, stream);
}

}  // namespace shelf::runtime::mtp

namespace shelf::runtime::detail {

ScheduledBatch make_single_request_batch(
    state::PagedSequenceState& sequence,
    std::vector<ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t prefix_tokens,
    uint32_t num_output_rows,
    bool compute_logits,
    bool sample,
    ::shelf::runtime::ExecutionClass execution_class,
    bool speculative_verify,
    const SamplingConfig* sampling,
    uint64_t sampling_index,
    ::shelf::runtime::TokenIdsLocation token_location) {
    ScheduledRequest request;
    request.sequence = &sequence;
    request.handle = sequence.request_handle();
    request.execution_class = execution_class;
    request.token_begin = 0u;
    request.num_tokens = num_tokens;
    request.prefix_tokens = prefix_tokens;
    request.compute_logits = compute_logits;
    request.sample = compute_logits && sample;
    request.num_output_rows = num_output_rows;
    if (sampling != nullptr) {
        request.sampling = *sampling;
        request.sampling_index = sampling_index;
    }
    requests.clear();
    requests.push_back(request);

    ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.token_ids_location = token_location;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests =
        execution_class == ::shelf::runtime::ExecutionClass::DECODE ? 1u : 0u;
    batch.num_verify_requests =
        execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY ? 1u : 0u;
    batch.num_prefill_requests =
        execution_class == ::shelf::runtime::ExecutionClass::PREFILL ? 1u : 0u;
    batch.speculative_verify = speculative_verify;
    return batch;
}

Result<BatchExecutionOutput> execute_aux_ranks(
    TpBatchHook& hook,
    const ScheduledBatch& batch,
    std::span<const TpAuxRank> aux,
    const ExecuteBatchOptions& options) {
    std::vector<ExecuteBatchOptions> per_rank(aux.size(), options);
    return hook.on_execute_aux(batch, aux, per_rank.data());
}

}  // namespace shelf::runtime::detail
