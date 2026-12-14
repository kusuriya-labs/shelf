#include <shelf/runtime/kv_tier_adapter.h>

#if defined(SHELF_HAS_KV_TIER) && SHELF_HAS_KV_TIER
#include <kv_tier.h>
#endif

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/prefix_cache.h>
#include <algorithm>
#include <array>
#include <limits>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sys/stat.h>
#include <nlohmann/json.hpp>
#include <cstring>
#include <utility>

namespace shelf {
namespace runtime {
namespace {

uint64_t fnv1a_mix(uint64_t hash, uint64_t value) noexcept {
    constexpr uint64_t kPrime = 1099511628211ull;
    for (int i = 0; i < 8; ++i) {
        hash ^= static_cast<uint8_t>((value >> (i * 8)) & 0xffu);
        hash *= kPrime;
    }
    return hash;
}

#if defined(SHELF_HAS_KV_TIER) && SHELF_HAS_KV_TIER
kv_tier_scope_t to_c_scope(KvTierTenantScope scope) noexcept {
    kv_tier_scope_t out{};
    out.tenant_id = scope.tenant_id;
    out.shared_namespace = scope.shared_namespace;
    return out;
}

Status status_from_rc(int32_t rc, const char* op, int line) {
    if (rc == KV_TIER_OK) return Status::make_ok();
    const char* detail = "unknown";
    switch (rc) {
        case KV_TIER_ERR_INVALID_ARG: detail = "invalid_arg"; break;
        case KV_TIER_ERR_NOT_FOUND: detail = "not_found"; break;
        case KV_TIER_ERR_OOM: detail = "oom"; break;
        case KV_TIER_ERR_IO: detail = "io"; break;
        case KV_TIER_ERR_CRC: detail = "crc"; break;
        case KV_TIER_ERR_DEADLINE: detail = "deadline"; break;
        case KV_TIER_ERR_COST_ABORTED: detail = "cost_aborted"; break;
        case KV_TIER_ERR_INTERNAL: detail = "internal"; break;
        default: break;
    }
    const std::string text = std::string(op) + " (" + detail + ")";
    switch (rc) {
        case KV_TIER_ERR_INVALID_ARG:
            return Status::invalid_argument(text.c_str(), __FILE__, line);
        case KV_TIER_ERR_CRC:
        case KV_TIER_ERR_NOT_FOUND:
            return Status::out_of_range(text.c_str(), __FILE__, line);
        case KV_TIER_ERR_OOM:
            return Status::insufficient_memory(text.c_str(), __FILE__, line);
        default:
            return Status::invalid_state(text.c_str(), __FILE__, line);
    }
}

struct LeaseVecGuard {
    std::vector<kv_tier_lease_t*> leases;
    ~LeaseVecGuard() {
        for (kv_tier_lease_t* lease : leases) {
            if (lease != nullptr) kv_tier_release_lease(lease);
        }
    }
};

struct SingleLeaseGuard {
    kv_tier_lease_t* lease = nullptr;
    ~SingleLeaseGuard() {
        if (lease != nullptr) kv_tier_release_lease(lease);
    }
};

uint64_t chunk_key_prefix64(const std::array<uint8_t, 32>& key) noexcept {
    uint64_t h = 0u;
    std::memcpy(&h, key.data(), sizeof(h));
    return h;
}

constexpr std::size_t kMaxPromotedTrackedKeys = 131072u;
#endif

}

uint64_t kv_tier_execution_tag(const ExecutorConfig& config) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) { h = fnv1a_mix(h, v); };
    auto rope = [&](const EffectiveRopeProfile& p) {
        mix(static_cast<uint64_t>(p.type));
        mix(p.rotary_dim);
        mix(p.original_max_position_embeddings);
        for (double v : {p.theta, p.factor, p.attention_factor, p.beta_fast, p.beta_slow, p.alpha})
            mix(std::bit_cast<uint64_t>(v));
        mix(p.truncate);
        mix(p.float32_frequencies);
    };
    rope(config.rope_profile);
    for (const auto& p : config.rope_profiles) rope(p);
    mix(config.rope.rotary_dim);
    mix(std::bit_cast<uint32_t>(config.rope.legacy_theta));
    mix(config.loop_depth);
    mix(static_cast<uint64_t>(config.loop_gate));
    mix(std::bit_cast<uint32_t>(config.loop_cd_alpha));
    mix(config.loop_core_start);
    mix(config.loop_core_end);
    mix(config.target_hidden_tap_count);
    for (auto tap : config.target_hidden_taps) mix(tap);
    return h;
}

Result<uint64_t> kv_tier_model_namespace(uint64_t shared_namespace, uint64_t state_tag,
                                         uint64_t execution_tag, const std::string& model_dir,
                                         const std::string& adapter, const std::string& draft) {
    namespace fs = std::filesystem;
    if (model_dir.empty()) return Status::invalid_argument("missing tier model directory", __FILE__, __LINE__);
    uint64_t h = fnv1a_mix(fnv1a_mix(shared_namespace, state_tag), execution_tag);
    try {
        for (const auto* input : {&model_dir, &adapter, &draft}) {
            h = fnv1a_mix(h, input->empty());
            if (input->empty()) continue;
            const auto root = fs::canonical(*input);
            std::set<fs::path> files;
            if (fs::is_directory(root)) {
                for (const auto& entry : fs::directory_iterator(root)) {
                    const auto& path = entry.path();
                    if (path.extension() == ".safetensors" || path.extension() == ".json")
                        files.insert(path);
                }
                const auto index = root / "model.safetensors.index.json";
                if (files.contains(index)) {
                    std::ifstream stream(index);
                    const auto json = nlohmann::json::parse(stream);
                    for (const auto& name : json.at("weight_map"))
                        files.insert(root / name.get<std::string>());
                }
            } else {
                files.insert(root);
                auto sidecar = root;
                files.insert(sidecar.replace_extension(".json"));
            }
            if (files.empty()) return Status::invalid_argument("no tier model files", __FILE__, __LINE__);
            for (const auto& path : files) {
                struct stat info{};
                if (::stat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode))
                    return Status::invalid_argument("unreadable tier model file", __FILE__, __LINE__);
                h = fnv1a_mix(h, path.native().size());
                for (unsigned char c : path.native()) h = fnv1a_mix(h, c);
                h = fnv1a_mix(h, info.st_dev);
                h = fnv1a_mix(h, info.st_ino);
                h = fnv1a_mix(h, info.st_size);
                h = fnv1a_mix(h, info.st_ctim.tv_sec);
                h = fnv1a_mix(h, info.st_ctim.tv_nsec);
            }
        }
    } catch (const fs::filesystem_error& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__);
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__);
    }
    return h;
}

uint64_t compute_kv_tier_state_tag(
    const PagedKVPool& pool,
    std::size_t state_bytes, const PrefixStateBindings* bindings, uint32_t ring_bytes) noexcept {
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_mix(h, static_cast<uint64_t>(pool.dtype()));
    h = fnv1a_mix(h, pool.page_tokens());
    h = fnv1a_mix(h, pool.num_attention_layers());
    h = fnv1a_mix(h, pool.kv_heads());
    h = fnv1a_mix(h, pool.head_dim());
    if (pool.dtype() == ::shelf::kernel::KVCacheDType::ROTG4) {
        const auto fmt = pool.rotg4_format();
        const uint64_t packed_fmt =
            static_cast<uint64_t>(fmt.k_bits) |
            (static_cast<uint64_t>(fmt.v_bits) << 8) |
            (static_cast<uint64_t>(fmt.sink_tokens) << 16);
        h = fnv1a_mix(h, packed_fmt);
    }
    h = fnv1a_mix(h, static_cast<uint64_t>(state_bytes));
    h = fnv1a_mix(h, ring_bytes);
    if (bindings) {
        if (bindings->gdn) {
            const auto& g = bindings->gdn->layout();
            for (auto v : {g.num_gdn_states, g.conv_dim, g.conv_dim_padded, g.conv_history,
                           g.conv_history_stride, g.num_v_heads, g.head_k, g.head_v}) h = fnv1a_mix(h, v);
        }
        if (bindings->qsa) {
            const auto& q = bindings->qsa->layout();
            for (auto v : {q.num_qsa_states, q.head_dim, q.compress_ratio, q.max_blocks,
                           static_cast<uint32_t>(q.index_dtype)}) h = fnv1a_mix(h, v);
        }
        if (bindings->ple) {
            const auto& p = bindings->ple->layout();
            for (auto v : {p.num_ple_states, p.channels, p.history}) h = fnv1a_mix(h, v);
        }
    }
    return h;
}

bool KvTierAdapter::is_compiled_in() noexcept {
#if defined(SHELF_HAS_KV_TIER) && SHELF_HAS_KV_TIER
    return true;
#else
    return false;
#endif
}

Result<std::unique_ptr<KvTierAdapter>> KvTierAdapter::create(
    const KvTierAdapterConfig& config,
    uint32_t page_tokens) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)config;
    (void)page_tokens;
    return Status::unsupported(
        "kv-tier support is disabled at compile time (SHELF_ENABLE_KV_TIER=OFF)",
        __FILE__, __LINE__);
#else
    if (config.l3_dir.empty()) {
        return Status::invalid_argument("kv-tier l3_dir must not be empty", __FILE__, __LINE__);
    }
    if (page_tokens == 0u || config.page_size_bytes == 0u) {
        return Status::invalid_argument("kv-tier page_tokens and page_size_bytes must be > 0",
                                        __FILE__, __LINE__);
    }
    kv_tier_config_t c_cfg{};
    kv_tier_config_default(&c_cfg);
    c_cfg.page_size_bytes = config.page_size_bytes;
    c_cfg.l1_capacity_bytes = config.l1_capacity_bytes;
    c_cfg.l2_capacity_bytes = config.l2_capacity_bytes;
    c_cfg.staging_pool_bytes = config.staging_pool_bytes;
    c_cfg.l3_dir = config.l3_dir.c_str();
    c_cfg.l3_capacity_bytes = config.l3_capacity_bytes;
    c_cfg.l3_slab_size_bytes = config.l3_slab_size_bytes;
    c_cfg.l3_queue_depth = config.l3_queue_depth;
    c_cfg.l3_ring_count = config.l3_ring_count;
    c_cfg.l3_o_direct = config.l3_o_direct;
    c_cfg.l3_io_backend = config.l3_sync_io ? 1u : 0u;
    c_cfg.two_hit_admission = config.two_hit_admission;
    c_cfg.enable_crc32 = config.enable_crc32;
    c_cfg.enable_prefetch_cost_cutoff = config.enable_prefetch_cost_cutoff;
    c_cfg.cleanup_l3_on_drop = config.cleanup_l3_on_drop;

    kv_tier_handle_t* raw = nullptr;
    const int32_t rc = kv_tier_create(&c_cfg, &raw);
    if (rc != KV_TIER_OK || raw == nullptr) {
        return status_from_rc(rc, "kv_tier_create failed", __LINE__);
    }
    auto adapter = std::unique_ptr<KvTierAdapter>(new KvTierAdapter());
    adapter->config_ = config;
    adapter->page_tokens_ = page_tokens;
    adapter->handle_ = raw;
    return adapter;
#endif
}

KvTierAdapter::~KvTierAdapter() noexcept {
    (void)shutdown();
}

Status KvTierAdapter::shutdown() noexcept {
    Status first_error = Status::make_ok();
#if defined(SHELF_HAS_KV_TIER) && SHELF_HAS_KV_TIER
    std::lock_guard<std::mutex> lock(io_mutex_);
    const Status pin_st = release_pinned_ring_locked();
    if (!pin_st.ok() && first_error.ok()) first_error = pin_st;
    if (handle_ != nullptr) {
        kv_tier_destroy(handle_);
        handle_ = nullptr;
    }
    if (state_staging_ != nullptr) {
        std::free(state_staging_);
        state_staging_ = nullptr;
        state_staging_cap_ = 0u;
    }
    batch_ptrs_.clear();
    batch_ptrs_.shrink_to_fit();
    batch_caps_.clear();
    batch_caps_.shrink_to_fit();
    batch_lens_.clear();
    batch_lens_.shrink_to_fit();
    batch_tiers_.clear();
    batch_tiers_.shrink_to_fit();
    l2_promoted_keys_.clear();
#endif
    return first_error;
}

Status KvTierAdapter::ensure_state_staging_locked(std::size_t required_bytes) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)required_bytes;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (required_bytes == 0u || required_bytes <= state_staging_cap_) {
        return Status::make_ok();
    }
    void* raw = std::malloc(required_bytes);
    if (raw == nullptr) {
        return Status::insufficient_memory("kv-tier state staging allocation failed",
                                           __FILE__, __LINE__);
    }
    if (state_staging_ != nullptr) {
        std::free(state_staging_);
    }
    state_staging_ = static_cast<uint8_t*>(raw);
    state_staging_cap_ = required_bytes;
    return Status::make_ok();
#endif
}

Status KvTierAdapter::sync_pinned_ring_locked() noexcept {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    return Status::make_ok();
#else
    Status first_error = Status::make_ok();
    for (uint32_t s = 0u; s < kPinnedSlots; ++s) {
        if (pinned_event_recorded_[s] && pinned_events_[s] != nullptr) {
            const hipError_t wait = hipEventSynchronize(pinned_events_[s]);
            pinned_event_recorded_[s] = false;
            if (wait != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("kv-tier pinned event sync",
                                                hipGetErrorString(wait), __FILE__, __LINE__);
            }
        }
    }
    return first_error;
#endif
}

Status KvTierAdapter::release_pinned_ring_locked() noexcept {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    return Status::make_ok();
#else
    bool any = false;
    for (uint32_t s = 0u; s < kPinnedSlots; ++s) {
        if (pinned_host_[s] != nullptr || pinned_events_[s] != nullptr) {
            any = true;
            break;
        }
    }
    if (!any) {
        pinned_slot_bytes_ = 0u;
        pinned_device_ = -1;
        return Status::make_ok();
    }
    Status first_error = Status::make_ok();
    std::optional<gpu::ScopedDevice> scope;
    if (pinned_device_ >= 0) {
        auto created = gpu::ScopedDevice::create(pinned_device_);
        if (created.ok()) {
            scope.emplace(created.release());
        } else if (first_error.ok()) {
            first_error = created.status();
        }
    }
    const Status sync_st = sync_pinned_ring_locked();
    if (!sync_st.ok() && first_error.ok()) first_error = sync_st;
    for (uint32_t s = 0u; s < kPinnedSlots; ++s) {
        if (pinned_events_[s] != nullptr) {
            const hipError_t err = hipEventDestroy(pinned_events_[s]);
            pinned_events_[s] = nullptr;
            pinned_event_recorded_[s] = false;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("kv-tier pinned event destroy",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (pinned_host_[s] != nullptr) {
            const hipError_t err = hipHostFree(pinned_host_[s]);
            pinned_host_[s] = nullptr;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("kv-tier pinned host free",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }
    pinned_slot_bytes_ = 0u;
    pinned_device_ = -1;
    return first_error;
#endif
}

Status KvTierAdapter::ensure_pinned_ring_locked(std::size_t required_bytes) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)required_bytes;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (required_bytes == 0u) return Status::make_ok();
    int dev = -1;
    hipError_t err = hipGetDevice(&dev);
    if (err != hipSuccess) {
        return Status::hip_error("kv-tier hipGetDevice", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (pinned_device_ == dev && pinned_slot_bytes_ >= required_bytes &&
        pinned_host_[0] != nullptr && pinned_host_[1] != nullptr &&
        pinned_events_[0] != nullptr && pinned_events_[1] != nullptr) {
        return Status::make_ok();
    }
    const Status rel = release_pinned_ring_locked();
    if (!rel.ok()) return rel;

    pinned_device_ = dev;
    for (uint32_t s = 0u; s < kPinnedSlots; ++s) {
        err = hipHostMalloc(&pinned_host_[s], required_bytes, hipHostMallocDefault);
        if (err != hipSuccess || pinned_host_[s] == nullptr) {
            (void)release_pinned_ring_locked();
            return Status::hip_error("kv-tier hipHostMalloc staging", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = hipEventCreateWithFlags(&pinned_events_[s], hipEventDisableTiming);
        if (err != hipSuccess || pinned_events_[s] == nullptr) {
            (void)release_pinned_ring_locked();
            return Status::hip_error("kv-tier hipEventCreate staging", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        pinned_event_recorded_[s] = false;
    }
    pinned_slot_bytes_ = required_bytes;
    pinned_buffer_allocations_.fetch_add(1u, std::memory_order_relaxed);
    return Status::make_ok();
#endif
}

Status KvTierAdapter::put_pages_with_keys(
    KvTierTenantScope scope,
    std::span<const std::array<uint8_t, 32>> keys,
    const void* packed_pages,
    std::size_t page_bytes) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)keys;
    (void)packed_pages;
    (void)page_bytes;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (keys.empty()) return Status::make_ok();
    if (packed_pages == nullptr || page_bytes == 0u) {
        return Status::invalid_argument("invalid packed page payload", __FILE__, __LINE__);
    }
    const kv_tier_scope_t c_scope = to_c_scope(scope);
    const uint8_t* bytes = static_cast<const uint8_t*>(packed_pages);
    for (std::size_t i = 0u; i < keys.size(); ++i) {
        SingleLeaseGuard guard;
        const int32_t rc = kv_tier_put_page(
            handle_, c_scope, keys[i].data(), bytes + i * page_bytes, page_bytes,
            page_tokens_, -1, false, &guard.lease);
        if (rc != KV_TIER_OK) {
            return status_from_rc(rc, "kv_tier_put_page failed", __LINE__);
        }
    }
    return Status::make_ok();
#endif
}

Status KvTierAdapter::get_pages_with_keys(
    KvTierTenantScope scope,
    std::span<const std::array<uint8_t, 32>> keys,
    void* out_packed_pages,
    std::size_t page_bytes,
    uint8_t* deepest_tier) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)keys;
    (void)out_packed_pages;
    (void)page_bytes;
    (void)deepest_tier;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    const std::size_t num_pages = keys.size();
    if (num_pages == 0u) return Status::make_ok();
    if (out_packed_pages == nullptr || page_bytes == 0u) {
        return Status::invalid_argument("invalid output packed page buffer", __FILE__, __LINE__);
    }
    uint8_t* out_base = static_cast<uint8_t*>(out_packed_pages);
    const std::size_t staging_page = (page_bytes + 4095u) & ~std::size_t(4095u);
    if (staging_page < page_bytes) {
        return Status::invalid_argument("kv-tier page size overflow", __FILE__, __LINE__);
    }
    const auto budget = std::min(config_.l2_capacity_bytes, config_.staging_pool_bytes);
    const auto batch = std::min(num_pages, std::max<std::size_t>(1u, budget / staging_page));
    std::vector<uint8_t*> out_ptrs(batch);
    std::vector<std::size_t> out_caps(batch, page_bytes);
    std::vector<std::size_t> out_lens(batch);
    std::vector<uint8_t> out_tiers(batch);
    for (std::size_t first = 0u; first < num_pages; first += batch) {
        const auto count = std::min(batch, num_pages - first);
        for (std::size_t i = 0u; i < count; ++i) {
            out_ptrs[i] = out_base + (first + i) * page_bytes;
        }
        LeaseVecGuard guard;
        guard.leases.resize(count);
        const int32_t rc = kv_tier_get_pages_batch(
            handle_, to_c_scope(scope), keys[first].data(), count,
            out_ptrs.data(), out_caps.data(), out_lens.data(), out_tiers.data(),
            0u, guard.leases.data());
        if (rc != KV_TIER_OK) {
            return status_from_rc(rc, "kv_tier_get_pages_batch failed", __LINE__);
        }
        for (std::size_t i = 0u; i < count; ++i) {
            if (deepest_tier) *deepest_tier = std::max(*deepest_tier, out_tiers[i]);
            if (out_tiers[i] == KV_TIER_NONE || out_lens[i] != page_bytes) {
                return Status::out_of_range("kv_tier_get_pages_batch incomplete hit",
                                            __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
#endif
}

Status KvTierAdapter::put_state_with_key_locked(
    KvTierTenantScope scope,
    const std::array<uint8_t, 32>& prefix_key,
    uint64_t state_tag,
    std::span<const std::byte> state_bytes,
    uint32_t ring_length,
    uint32_t ring_next_position,
    KvTierStateFormat format) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)prefix_key;
    (void)state_tag;
    (void)state_bytes;
    (void)ring_length;
    (void)ring_next_position;
    (void)format;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    const kv_tier_scope_t c_scope = to_c_scope(scope);
    uint8_t state_key[32]{};
    int32_t rc = kv_tier_compute_state_key(
        c_scope, prefix_key.data(), state_tag, state_key);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_compute_state_key failed", __LINE__);
    }
    if (state_bytes.size() > std::numeric_limits<std::size_t>::max() - sizeof(KvTierStateBlobHeader))
        return Status::overflow("kv-tier state blob size overflow", __FILE__, __LINE__);
    const std::size_t total_len = sizeof(KvTierStateBlobHeader) + state_bytes.size();
    const Status st = ensure_state_staging_locked(total_len);
    if (!st.ok()) return st;

    std::size_t written = 0u;
    const Status enc = encode_kv_tier_state_blob(
        state_bytes, ring_length, ring_next_position, format,
        std::span<uint8_t>(state_staging_, total_len), written);
    if (!enc.ok()) return enc;

    SingleLeaseGuard guard;
    rc = kv_tier_put_state(
        handle_, c_scope, state_key, state_staging_, written,
        -1, false, &guard.lease);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_put_state failed", __LINE__);
    }
    return Status::make_ok();
#endif
}

Status KvTierAdapter::get_state_with_key_locked(
    KvTierTenantScope scope,
    const std::array<uint8_t, 32>& prefix_key,
    uint64_t state_tag,
    std::span<std::byte> out_state_bytes,
    uint32_t& out_ring_length,
    uint32_t& out_ring_next_position,
    KvTierStateFormat format,
    uint8_t* deepest_tier) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)prefix_key;
    (void)state_tag;
    (void)out_state_bytes;
    (void)out_ring_length;
    (void)out_ring_next_position;
    (void)format;
    (void)deepest_tier;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    const kv_tier_scope_t c_scope = to_c_scope(scope);
    uint8_t state_key[32]{};
    int32_t rc = kv_tier_compute_state_key(
        c_scope, prefix_key.data(), state_tag, state_key);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_compute_state_key failed", __LINE__);
    }
    if (out_state_bytes.size() > std::numeric_limits<std::size_t>::max() - sizeof(KvTierStateBlobHeader))
        return Status::overflow("kv-tier state blob size overflow", __FILE__, __LINE__);
    const std::size_t cap = sizeof(KvTierStateBlobHeader) + out_state_bytes.size();
    const Status st = ensure_state_staging_locked(cap);
    if (!st.ok()) return st;

    std::size_t got_len = 0u;
    uint8_t got_tier = 0u;
    SingleLeaseGuard guard;
    rc = kv_tier_get_state(
        handle_, c_scope, state_key, state_staging_, cap,
        &got_len, &got_tier, 0u, &guard.lease);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_get_state failed", __LINE__);
    }
    if (got_len > cap)
        return Status::invalid_state("kv-tier state exceeds staging buffer", __FILE__, __LINE__);
    const Status dec = decode_kv_tier_state_blob(
        std::span<const uint8_t>(state_staging_, got_len), format,
        out_state_bytes, out_ring_length, out_ring_next_position);
    if (!dec.ok()) return dec;
    if (deepest_tier) *deepest_tier = std::max(*deepest_tier, got_tier);
    return Status::make_ok();
#endif
}

Status KvTierAdapter::compute_chunk_keys(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    std::vector<std::array<uint8_t, 32>>& out_keys) const {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)tokens;
    (void)out_keys;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    const std::size_t chunks = tokens.size() / page_tokens_;
    out_keys.resize(chunks);
    const kv_tier_scope_t c_scope = to_c_scope(scope);
    for (std::size_t i = 0u; i < chunks; ++i) {
        const uint8_t* parent = (i == 0u) ? nullptr : out_keys[i - 1u].data();
        const int32_t rc = kv_tier_compute_chunk_key(
            c_scope, parent, tokens.data() + i * page_tokens_, page_tokens_,
            out_keys[i].data());
        if (rc != KV_TIER_OK) {
            return status_from_rc(rc, "kv_tier_compute_chunk_key failed", __LINE__);
        }
    }
    return Status::make_ok();
#endif
}

Result<KvTierPrefixHit> KvTierAdapter::lookup_prefix(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    uint64_t state_tag,
    uint32_t max_position,
    std::vector<std::array<uint8_t, 32>>* out_matched_keys) const {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)tokens;
    (void)state_tag;
    (void)max_position;
    (void)out_matched_keys;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    const std::size_t capped_tokens = std::min<std::size_t>(tokens.size(), max_position);
    const std::size_t max_chunks = capped_tokens / page_tokens_;
    KvTierPrefixHit out{};
    if (out_matched_keys != nullptr) out_matched_keys->clear();
    if (max_chunks == 0u) return out;

    lookup_prefix_calls_.fetch_add(1u, std::memory_order_relaxed);
    const kv_tier_scope_t c_scope = to_c_scope(scope);

    std::array<uint8_t, 32> key0{};
    int32_t rc = kv_tier_compute_chunk_key(
        c_scope, nullptr, tokens.data(), page_tokens_, key0.data());
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_compute_chunk_key failed", __LINE__);
    }
    uint8_t tier0 = KV_TIER_NONE;
    kv_tier_prefix_result_t res0{};
    rc = kv_tier_lookup_prefix(
        handle_, c_scope, key0.data(), 1u, false, 0u, &tier0, &res0);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_lookup_prefix failed", __LINE__);
    }
    if (res0.matched_chunks == 0u) {
        return out;
    }

    std::vector<std::array<uint8_t, 32>> matched_keys;
    std::vector<uint8_t> matched_tiers;
    matched_keys.reserve(max_chunks);
    matched_tiers.reserve(max_chunks);
    matched_keys.push_back(key0);
    matched_tiers.push_back(tier0);

    constexpr std::size_t kLookupBatch = 256u;
    std::vector<std::array<uint8_t, 32>> batch_keys;
    std::vector<uint8_t> batch_tiers;
    for (std::size_t start = 1u; start < max_chunks; start += kLookupBatch) {
        const std::size_t batch_len = std::min(kLookupBatch, max_chunks - start);
        batch_keys.resize(batch_len);
        batch_tiers.resize(batch_len);
        for (std::size_t i = 0u; i < batch_len; ++i) {
            const uint8_t* parent = (i == 0u) ? matched_keys.back().data()
                                              : batch_keys[i - 1u].data();
            rc = kv_tier_compute_chunk_key(
                c_scope, parent, tokens.data() + (start + i) * page_tokens_,
                page_tokens_, batch_keys[i].data());
            if (rc != KV_TIER_OK) {
                return status_from_rc(rc, "kv_tier_compute_chunk_key failed", __LINE__);
            }
        }
        kv_tier_prefix_result_t batch_res{};
        rc = kv_tier_lookup_prefix(
            handle_, c_scope, batch_keys.data()->data(), batch_len, false, 0u,
            batch_tiers.data(), &batch_res);
        if (rc != KV_TIER_OK) {
            return status_from_rc(rc, "kv_tier_lookup_prefix failed", __LINE__);
        }
        const std::size_t got = std::min(batch_res.matched_chunks, batch_len);
        matched_keys.insert(matched_keys.end(), batch_keys.begin(), batch_keys.begin() + got);
        matched_tiers.insert(matched_tiers.end(), batch_tiers.begin(), batch_tiers.begin() + got);
        if (got < batch_len) break;
    }

    std::size_t final_chunks = matched_keys.size();
    bool has_state_hit = false;
    uint8_t state_tier = KV_TIER_NONE;
    for (std::size_t k = matched_keys.size(); k >= 1u; --k) {
        kv_tier_prefix_result_t st_res{};
        rc = kv_tier_lookup_prefix(
            handle_, c_scope, matched_keys[k - 1u].data(), 1u, true, state_tag,
            nullptr, &st_res);
        if (rc != KV_TIER_OK) {
            if (k == matched_keys.size()) {
                return status_from_rc(rc, "kv_tier_lookup_prefix failed", __LINE__);
            }
            continue;
        }
        if (st_res.has_state_hit) {
            final_chunks = k;
            has_state_hit = true;
            state_tier = st_res.state_tier;
            break;
        }
    }

    out.matched_chunks = final_chunks;
    out.has_state_hit = has_state_hit;
    out.state_tier = state_tier;
    for (std::size_t i = 0u; i < final_chunks; ++i) {
        if (matched_tiers[i] == KV_TIER_L1_VRAM) ++out.l1_chunks;
        else if (matched_tiers[i] == KV_TIER_L2_RAM) ++out.l2_chunks;
        else if (matched_tiers[i] == KV_TIER_L3_SSD) ++out.l3_chunks;
    }
    if (out_matched_keys != nullptr) {
        matched_keys.resize(final_chunks);
        *out_matched_keys = std::move(matched_keys);
    }
    return out;
#endif
}

Status KvTierAdapter::put_pages_raw(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    const void* packed_pages,
    std::size_t page_bytes,
    std::size_t num_pages) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)tokens;
    (void)packed_pages;
    (void)page_bytes;
    (void)num_pages;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (num_pages == 0u) return Status::make_ok();
    if (packed_pages == nullptr || page_bytes == 0u) {
        return Status::invalid_argument("invalid packed page payload", __FILE__, __LINE__);
    }
    if (tokens.size() < num_pages * page_tokens_) {
        return Status::invalid_argument("insufficient tokens for num_pages", __FILE__, __LINE__);
    }
    std::vector<std::array<uint8_t, 32>> keys;
    const Status key_st = compute_chunk_keys(
        scope, tokens.subspan(0u, num_pages * page_tokens_), keys);
    if (!key_st.ok()) return key_st;
    return put_pages_with_keys(scope, keys, packed_pages, page_bytes);
#endif
}

Status KvTierAdapter::get_pages_raw(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    std::size_t num_pages,
    void* out_packed_pages,
    std::size_t page_bytes,
    uint8_t* deepest_tier) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)deepest_tier;
    (void)scope;
    (void)tokens;
    (void)num_pages;
    (void)out_packed_pages;
    (void)page_bytes;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (num_pages == 0u) return Status::make_ok();
    if (out_packed_pages == nullptr || page_bytes == 0u) {
        return Status::invalid_argument("invalid output packed page buffer", __FILE__, __LINE__);
    }
    if (tokens.size() < num_pages * page_tokens_) {
        return Status::invalid_argument("insufficient tokens for num_pages", __FILE__, __LINE__);
    }
    std::vector<std::array<uint8_t, 32>> keys;
    const Status key_st = compute_chunk_keys(
        scope, tokens.subspan(0u, num_pages * page_tokens_), keys);
    if (!key_st.ok()) return key_st;
    return get_pages_with_keys(scope, keys, out_packed_pages, page_bytes, deepest_tier);
#endif
}

Status KvTierAdapter::put_state_raw(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    uint64_t state_tag,
    std::span<const std::byte> state_bytes,
    uint32_t ring_length,
    uint32_t ring_next_position,
    KvTierStateFormat format) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)format;
    (void)scope;
    (void)tokens;
    (void)state_tag;
    (void)state_bytes;
    (void)ring_length;
    (void)ring_next_position;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (tokens.size() < page_tokens_) {
        return Status::invalid_argument("state checkpoint requires at least 1 page of tokens",
                                        __FILE__, __LINE__);
    }
    std::vector<std::array<uint8_t, 32>> keys;
    const Status key_st = compute_chunk_keys(scope, tokens, keys);
    if (!key_st.ok()) return key_st;
    return put_state_with_key_locked(
        scope, keys.back(), state_tag, state_bytes, ring_length, ring_next_position, format);
#endif
}

Status KvTierAdapter::get_state_raw(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    uint64_t state_tag,
    std::span<std::byte> out_state_bytes,
    uint32_t& out_ring_length,
    uint32_t& out_ring_next_position,
    KvTierStateFormat format,
    uint8_t* deepest_tier) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)deepest_tier;
    (void)format;
    (void)scope;
    (void)tokens;
    (void)state_tag;
    (void)out_state_bytes;
    (void)out_ring_length;
    (void)out_ring_next_position;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (tokens.size() < page_tokens_) {
        return Status::invalid_argument("state checkpoint requires at least 1 page of tokens",
                                        __FILE__, __LINE__);
    }
    std::vector<std::array<uint8_t, 32>> keys;
    const Status key_st = compute_chunk_keys(scope, tokens, keys);
    if (!key_st.ok()) return key_st;
    return get_state_with_key_locked(
        scope, keys.back(), state_tag, out_state_bytes,
        out_ring_length, out_ring_next_position, format, deepest_tier);
#endif
}

Status KvTierAdapter::offload_checkpoint(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    uint64_t state_tag,
    const PagedKVPool& kv_pool,
    std::span<const PageId> page_ids,
    ColdPageCodec& codec,
    std::span<const std::byte> state_bytes,
    uint32_t ring_length,
    uint32_t ring_next_position,
    hipStream_t stream,
    KvTierStateFormat format) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)format;
    (void)scope;
    (void)tokens;
    (void)state_tag;
    (void)kv_pool;
    (void)page_ids;
    (void)codec;
    (void)state_bytes;
    (void)ring_length;
    (void)ring_next_position;
    (void)stream;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (page_ids.empty()) return Status::make_ok();
    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(kv_pool);
    if (page_bytes == 0u) {
        return Status::invalid_argument("kv-tier packed page size is zero", __FILE__, __LINE__);
    }
    const std::size_t needed_tokens = page_ids.size() * page_tokens_;
    if (tokens.size() < needed_tokens) {
        return Status::invalid_argument("insufficient tokens for offload_checkpoint",
                                        __FILE__, __LINE__);
    }
    std::vector<std::array<uint8_t, 32>> keys;
    const Status key_st = compute_chunk_keys(scope, tokens.subspan(0u, needed_tokens), keys);
    if (!key_st.ok()) return key_st;

    const kv_tier_scope_t c_scope = to_c_scope(scope);
    std::vector<uint8_t> probe_tiers(keys.size(), KV_TIER_NONE);
    kv_tier_prefix_result_t existing{};
    const int32_t probe_rc = kv_tier_lookup_prefix(
        handle_, c_scope, keys.data()->data(), keys.size(), true, state_tag,
        probe_tiers.data(), &existing);

    std::vector<std::size_t> put_indices;
    std::vector<uint8_t> put_was_l2;
    put_indices.reserve(page_ids.size());
    put_was_l2.reserve(page_ids.size());
    const std::size_t matched = (probe_rc == KV_TIER_OK)
        ? std::min<std::size_t>(existing.matched_chunks, page_ids.size())
        : 0u;
    for (std::size_t i = 0u; i < page_ids.size(); ++i) {
        uint8_t tier = KV_TIER_NONE;
        if (i < matched) {
            tier = probe_tiers[i];
        } else if (probe_rc == KV_TIER_OK && i > matched) {
            kv_tier_prefix_result_t single_res{};
            uint8_t single_tier = KV_TIER_NONE;
            const int32_t s_rc = kv_tier_lookup_prefix(
                handle_, c_scope, keys[i].data(), 1u, false, 0u, &single_tier, &single_res);
            if (s_rc == KV_TIER_OK && single_res.matched_chunks > 0u) {
                tier = single_tier;
            }
        }
        if (tier == KV_TIER_L3_SSD) {
            continue;
        }
        const bool is_l2 = (tier == KV_TIER_L1_VRAM || tier == KV_TIER_L2_RAM);
        if (is_l2 && l2_promoted_keys_.contains(chunk_key_prefix64(keys[i]))) {
            continue;
        }
        put_indices.push_back(i);
        put_was_l2.push_back(is_l2 ? 1u : 0u);
    }

    if (probe_rc == KV_TIER_OK && existing.matched_chunks == page_ids.size() &&
        put_indices.empty() && existing.has_state_hit) {
        return Status::make_ok();
    }

    const std::size_t delta_pages = put_indices.size();
    if (delta_pages > 0u) {
        constexpr std::size_t kMaxPinnedSlotBytes = 32ull * 1024ull * 1024ull;
        const std::size_t pinned_max_pages =
            std::max<std::size_t>(1u, kMaxPinnedSlotBytes / page_bytes);
        const std::size_t codec_max_pages = std::max<std::size_t>(1u, codec.max_batch_pages());
        const std::size_t chunk_pages =
            std::min<std::size_t>(delta_pages, std::min(pinned_max_pages, codec_max_pages));

        const Status pin_st = ensure_pinned_ring_locked(chunk_pages * page_bytes);
        if (!pin_st.ok()) return pin_st;

        std::vector<PageId> delta_page_ids(delta_pages);
        std::vector<std::array<uint8_t, 32>> delta_keys(delta_pages);
        for (std::size_t k = 0u; k < delta_pages; ++k) {
            const std::size_t idx = put_indices[k];
            delta_page_ids[k] = page_ids[idx];
            delta_keys[k] = keys[idx];
        }
        const std::size_t num_chunks = (delta_pages + chunk_pages - 1u) / chunk_pages;
        auto launch_chunk = [&](std::size_t c) -> Status {
            const std::size_t first = c * chunk_pages;
            const std::size_t count = std::min(chunk_pages, delta_pages - first);
            const uint32_t slot = static_cast<uint32_t>(c % kPinnedSlots);
            const Status pack_st = codec.pack_pages_to_host_async(
                kv_pool, std::span<const PageId>(delta_page_ids.data() + first, count),
                pinned_host_[slot], count * page_bytes, stream);
            if (!pack_st.ok()) return pack_st;
            const hipError_t rec = hipEventRecord(pinned_events_[slot], stream);
            if (rec != hipSuccess) {
                return Status::hip_error("kv-tier offload record", hipGetErrorString(rec),
                                         __FILE__, __LINE__);
            }
            pinned_event_recorded_[slot] = true;
            return Status::make_ok();
        };

        Status st = launch_chunk(0u);
        for (std::size_t c = 0u; c < num_chunks && st.ok(); ++c) {
            const std::size_t first = c * chunk_pages;
            const std::size_t count = std::min(chunk_pages, delta_pages - first);
            const uint32_t slot = static_cast<uint32_t>(c % kPinnedSlots);
            const hipError_t wait = hipEventSynchronize(pinned_events_[slot]);
            pinned_event_recorded_[slot] = false;
            if (wait != hipSuccess) {
                st = Status::hip_error("kv-tier offload wait", hipGetErrorString(wait),
                                       __FILE__, __LINE__);
                break;
            }
            if (c + 1u < num_chunks) {
                st = launch_chunk(c + 1u);
                if (!st.ok()) break;
            }
            st = put_pages_with_keys(
                scope,
                std::span<const std::array<uint8_t, 32>>(delta_keys.data() + first, count),
                pinned_host_[slot], page_bytes);
            if (st.ok()) {
                for (std::size_t i = 0u; i < count; ++i) {
                    const uint64_t kh = chunk_key_prefix64(delta_keys[first + i]);
                    if (put_was_l2[first + i] != 0u) {
                        if (l2_promoted_keys_.size() >= kMaxPromotedTrackedKeys) {
                            l2_promoted_keys_.clear();
                        }
                        l2_promoted_keys_.insert(kh);
                    } else {
                        l2_promoted_keys_.erase(kh);
                    }
                }
            }
        }
        const Status sync_st = sync_pinned_ring_locked();
        if (!st.ok() || !sync_st.ok()) {
            const hipError_t drained = hipStreamSynchronize(stream);
            if (drained != hipSuccess)
                return Status::hip_error("kv-tier offload sync", hipGetErrorString(drained),
                                         __FILE__, __LINE__);
            return !sync_st.ok() ? sync_st : st;
        }
    }

    if (probe_rc == KV_TIER_OK && existing.matched_chunks == page_ids.size() &&
        existing.has_state_hit) {
        return Status::make_ok();
    }

    return put_state_with_key_locked(
        scope, keys.back(), state_tag, state_bytes, ring_length, ring_next_position, format);
#endif
}

Status KvTierAdapter::restore_checkpoint(
    KvTierTenantScope scope,
    std::span<const uint32_t> tokens,
    uint32_t matched_pages,
    uint64_t state_tag,
    PagedKVPool& kv_pool,
    std::span<const PageId> dst_page_ids,
    ColdPageCodec& codec,
    std::span<std::byte> out_state_bytes,
    uint32_t& out_ring_length,
    uint32_t& out_ring_next_position,
    hipStream_t stream,
    KvTierStateFormat format,
    uint8_t* deepest_tier,
    std::span<const std::array<uint8_t, 32>> precomputed_keys) {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)deepest_tier;
    (void)format;
    (void)scope;
    (void)tokens;
    (void)matched_pages;
    (void)state_tag;
    (void)kv_pool;
    (void)dst_page_ids;
    (void)codec;
    (void)out_state_bytes;
    (void)out_ring_length;
    (void)out_ring_next_position;
    (void)stream;
    (void)precomputed_keys;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    if (dst_page_ids.size() != matched_pages) {
        return Status::invalid_argument("dst_page_ids size mismatch", __FILE__, __LINE__);
    }
    if (matched_pages == 0u) return Status::make_ok();
    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(kv_pool);
    if (page_bytes == 0u) {
        return Status::invalid_argument("kv-tier packed page size is zero", __FILE__, __LINE__);
    }
    const std::size_t staging_page = (page_bytes + 4095u) & ~std::size_t(4095u);
    if (staging_page < page_bytes) {
        return Status::invalid_argument("kv-tier page size overflow", __FILE__, __LINE__);
    }

    std::vector<std::array<uint8_t, 32>> computed_keys;
    std::span<const std::array<uint8_t, 32>> keys_span;
    if (precomputed_keys.size() >= matched_pages) {
        keys_span = precomputed_keys.subspan(0u, matched_pages);
    } else {
        const std::size_t needed_tokens = static_cast<std::size_t>(matched_pages) * page_tokens_;
        if (tokens.size() < needed_tokens) {
            return Status::invalid_argument("insufficient tokens for restore_checkpoint",
                                            __FILE__, __LINE__);
        }
        const Status key_st = compute_chunk_keys(
            scope, tokens.subspan(0u, needed_tokens), computed_keys);
        if (!key_st.ok()) return key_st;
        keys_span = computed_keys;
    }

    constexpr std::size_t kMaxPinnedSlotBytes = 32ull * 1024ull * 1024ull;
    const std::size_t tier_budget = std::min(config_.l2_capacity_bytes, config_.staging_pool_bytes);
    const std::size_t tier_max_pages = std::max<std::size_t>(1u, tier_budget / staging_page);
    const std::size_t pinned_max_pages = std::max<std::size_t>(1u, kMaxPinnedSlotBytes / page_bytes);
    const std::size_t codec_max_pages = std::max<std::size_t>(1u, codec.max_batch_pages());
    const std::size_t chunk_pages = std::min<std::size_t>(
        matched_pages, std::min({tier_max_pages, pinned_max_pages, codec_max_pages}));

    const Status pin_st = ensure_pinned_ring_locked(chunk_pages * page_bytes);
    if (!pin_st.ok()) return pin_st;

    if (batch_ptrs_.size() < chunk_pages) {
        batch_ptrs_.resize(chunk_pages);
        batch_caps_.assign(chunk_pages, page_bytes);
        batch_lens_.resize(chunk_pages);
        batch_tiers_.resize(chunk_pages);
    } else if (batch_caps_[0] != page_bytes) {
        std::fill(batch_caps_.begin(), batch_caps_.end(), page_bytes);
    }

    const kv_tier_scope_t c_scope = to_c_scope(scope);
    constexpr uint8_t kRestorePinSlot = 7u;
    uint8_t state_key[32]{};
    const int32_t sk_rc = kv_tier_compute_state_key(
        c_scope, keys_span[matched_pages - 1u].data(), state_tag, state_key);
    if (sk_rc != KV_TIER_OK) {
        return status_from_rc(sk_rc, "kv_tier_compute_state_key failed", __LINE__);
    }
    struct RestorePinGuard {
        kv_tier_handle_t* handle = nullptr;
        kv_tier_scope_t scope{};
        std::span<const std::array<uint8_t, 32>> keys;
        std::size_t pinned_begin = 0u;
        std::size_t pinned_end = 0u;
        const uint8_t* state_key_ptr = nullptr;
        bool state_pinned = false;
        void unpin_range(std::size_t upto) {
            while (pinned_begin < upto && pinned_begin < pinned_end) {
                (void)kv_tier_unpin_block(
                    handle, scope, keys[pinned_begin].data(), kRestorePinSlot);
                ++pinned_begin;
            }
        }
        ~RestorePinGuard() {
            unpin_range(pinned_end);
            if (state_pinned && state_key_ptr != nullptr) {
                (void)kv_tier_unpin_block(handle, scope, state_key_ptr, kRestorePinSlot);
            }
        }
    };
    RestorePinGuard pin_guard;
    pin_guard.handle = handle_;
    pin_guard.scope = c_scope;
    pin_guard.keys = keys_span;
    pin_guard.state_key_ptr = state_key;
    if (kv_tier_pin_block(handle_, c_scope, state_key, kRestorePinSlot) == KV_TIER_OK) {
        pin_guard.state_pinned = true;
    } else {
        return Status::out_of_range("kv-tier restore state evicted before read",
                                    __FILE__, __LINE__);
    }
    for (std::size_t i = 0u; i < matched_pages; ++i) {
        if (kv_tier_pin_block(handle_, c_scope, keys_span[i].data(), kRestorePinSlot) !=
            KV_TIER_OK) {
            return Status::out_of_range("kv-tier restore page evicted before read",
                                        __FILE__, __LINE__);
        }
        pin_guard.pinned_end = i + 1u;
    }

    Status st = Status::make_ok();
    std::size_t chunk_idx = 0u;
    for (std::size_t first = 0u; first < matched_pages; first += chunk_pages) {
        const std::size_t count = std::min<std::size_t>(chunk_pages, matched_pages - first);
        const uint32_t slot = static_cast<uint32_t>((chunk_idx++) % kPinnedSlots);
        if (pinned_event_recorded_[slot]) {
            const hipError_t wait = hipEventSynchronize(pinned_events_[slot]);
            pinned_event_recorded_[slot] = false;
            if (wait != hipSuccess) {
                st = Status::hip_error("kv-tier restore pinned wait", hipGetErrorString(wait),
                                       __FILE__, __LINE__);
                break;
            }
        }
        uint8_t* slot_base = static_cast<uint8_t*>(pinned_host_[slot]);
        for (std::size_t i = 0u; i < count; ++i) {
            batch_ptrs_[i] = slot_base + i * page_bytes;
        }
        {
            LeaseVecGuard guard;
            guard.leases.resize(count);
            const int32_t rc = kv_tier_get_pages_batch(
                handle_, c_scope, keys_span[first].data(), count,
                batch_ptrs_.data(), batch_caps_.data(), batch_lens_.data(), batch_tiers_.data(),
                0u, guard.leases.data());
            if (rc != KV_TIER_OK) {
                st = status_from_rc(rc, "kv_tier_get_pages_batch failed", __LINE__);
                break;
            }
            for (std::size_t i = 0u; i < count; ++i) {
                if (deepest_tier) *deepest_tier = std::max(*deepest_tier, batch_tiers_[i]);
                if (batch_tiers_[i] == KV_TIER_NONE || batch_lens_[i] != page_bytes) {
                    st = Status::out_of_range("kv_tier_get_pages_batch incomplete hit",
                                              __FILE__, __LINE__);
                    break;
                }
                if (batch_tiers_[i] == KV_TIER_L1_VRAM || batch_tiers_[i] == KV_TIER_L2_RAM) {
                    if (l2_promoted_keys_.size() >= kMaxPromotedTrackedKeys) {
                        l2_promoted_keys_.clear();
                    }
                    l2_promoted_keys_.insert(chunk_key_prefix64(keys_span[first + i]));
                } else {
                    l2_promoted_keys_.erase(chunk_key_prefix64(keys_span[first + i]));
                }
            }
        }
        pin_guard.unpin_range(first + count);
        if (!st.ok()) break;

        st = codec.unpack_pages_from_host_async(
            kv_pool, dst_page_ids.subspan(first, count), slot_base, count * page_bytes, stream);
        if (!st.ok()) break;
        const hipError_t rec = hipEventRecord(pinned_events_[slot], stream);
        if (rec != hipSuccess) {
            st = Status::hip_error("kv-tier restore record", hipGetErrorString(rec),
                                   __FILE__, __LINE__);
            break;
        }
        pinned_event_recorded_[slot] = true;
    }

    if (st.ok()) {
        st = get_state_with_key_locked(
            scope, keys_span[matched_pages - 1u], state_tag, out_state_bytes,
            out_ring_length, out_ring_next_position, format, deepest_tier);
    }
    const Status sync_st = sync_pinned_ring_locked();
    if (!st.ok() || !sync_st.ok()) {
        const hipError_t drained = hipStreamSynchronize(stream);
        if (drained != hipSuccess)
            return Status::hip_error("kv-tier restore sync", hipGetErrorString(drained),
                                     __FILE__, __LINE__);
    }
    return !sync_st.ok() ? sync_st : st;
#endif
}

Result<std::size_t> KvTierAdapter::drain_l2_to_l3() {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    std::size_t drained = 0u;
    const int32_t rc = kv_tier_drain_l2_to_l3(handle_, &drained);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_drain_l2_to_l3 failed", __LINE__);
    }
    l2_promoted_keys_.clear();
    return drained;
#endif
}

Result<KvTierStats> KvTierAdapter::stats() const {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    kv_tier_stats_t raw{};
    const int32_t rc = kv_tier_stats(handle_, &raw);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_stats failed", __LINE__);
    }
    KvTierStats out{};
    out.l1_hits = raw.l1_hits;
    out.l2_hits = raw.l2_hits;
    out.l3_hits = raw.l3_hits;
    out.misses = raw.misses;
    out.l1_entries = raw.l1_entries;
    out.l2_entries = raw.l2_entries;
    out.l3_entries = raw.l3_entries;
    out.l1_bytes_used = raw.l1_bytes_used;
    out.l2_bytes_used = raw.l2_bytes_used;
    out.l3_bytes_used = raw.l3_bytes_used;
    out.l3_bytes_written = raw.l3_bytes_written;
    out.l3_bytes_read = raw.l3_bytes_read;
    out.lazy_spills = raw.lazy_spills;
    out.two_hit_skipped_spills = raw.two_hit_skipped_spills;
    out.l2_evictions = raw.l2_evictions;
    out.l3_evictions = raw.l3_evictions;
    out.prefetch_aborted_deadline = raw.prefetch_aborted_deadline;
    out.prefetch_aborted_cost = raw.prefetch_aborted_cost;
    out.crc_failures = raw.crc_failures;
    out.active_leases = raw.active_leases;
    return out;
#endif
}

uint32_t kv_tier_payload_crc32(const void* data, std::size_t bytes) noexcept {
    static const auto table = []() noexcept {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) != 0u ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFu;
    if (data != nullptr) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (std::size_t i = 0u; i < bytes; ++i) {
            crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8u);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

Status verify_kv_tier_payload_crc32(
    const void* data, std::size_t bytes, uint32_t expected_crc32) {
    if (bytes != 0u && data == nullptr) {
        return Status::invalid_argument("kv-tier crc32 payload pointer is null", __FILE__, __LINE__);
    }
    const uint32_t actual = kv_tier_payload_crc32(data, bytes);
    if (actual != expected_crc32) {
        return Status::out_of_range("kv-tier crc32 mismatch", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status encode_kv_tier_state_blob(
    std::span<const std::byte> state_bytes,
    uint32_t ring_length,
    uint32_t ring_next_position,
    KvTierStateFormat format,
    std::span<uint8_t> out_blob,
    std::size_t& out_written) {
    out_written = 0u;
    if (format != KvTierStateFormat::Fp32 && format != KvTierStateFormat::GdnInt8) {
        return Status::invalid_argument("invalid kv-tier state format", __FILE__, __LINE__);
    }
    if (state_bytes.size() > std::numeric_limits<std::size_t>::max() - sizeof(KvTierStateBlobHeader)) {
        return Status::overflow("kv-tier state blob size overflow", __FILE__, __LINE__);
    }
    const std::size_t total = sizeof(KvTierStateBlobHeader) + state_bytes.size();
    if (out_blob.size() < total) {
        return Status::insufficient_memory("kv-tier state blob buffer too small", __FILE__, __LINE__);
    }
    KvTierStateBlobHeader hdr{};
    hdr.magic = kKvTierStateBlobMagic;
    hdr.version = static_cast<uint32_t>(format);
    hdr.ring_length = ring_length;
    hdr.ring_next_position = ring_next_position;
    hdr.payload_bytes = static_cast<uint64_t>(state_bytes.size());
    std::memcpy(out_blob.data(), &hdr, sizeof(hdr));
    if (!state_bytes.empty()) {
        std::memcpy(out_blob.data() + sizeof(hdr), state_bytes.data(), state_bytes.size());
    }
    out_written = total;
    return Status::make_ok();
}

Status decode_kv_tier_state_blob(
    std::span<const uint8_t> blob,
    KvTierStateFormat expected_format,
    std::span<std::byte> out_state_bytes,
    uint32_t& out_ring_length,
    uint32_t& out_ring_next_position) {
    if (expected_format != KvTierStateFormat::Fp32 && expected_format != KvTierStateFormat::GdnInt8)
        return Status::invalid_argument("invalid kv-tier state format", __FILE__, __LINE__);
    if (blob.size() < sizeof(KvTierStateBlobHeader)) {
        return Status::invalid_state("corrupt kv-tier state header", __FILE__, __LINE__);
    }
    KvTierStateBlobHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (hdr.magic != kKvTierStateBlobMagic ||
        hdr.version != static_cast<uint32_t>(expected_format) ||
        hdr.payload_bytes != out_state_bytes.size() ||
        blob.size() - sizeof(hdr) != hdr.payload_bytes) {
        return Status::invalid_state("kv-tier state payload mismatch", __FILE__, __LINE__);
    }
    if (!out_state_bytes.empty()) {
        std::memcpy(out_state_bytes.data(), blob.data() + sizeof(hdr), out_state_bytes.size());
    }
    out_ring_length = hdr.ring_length;
    out_ring_next_position = hdr.ring_next_position;
    return Status::make_ok();
}

}
}
