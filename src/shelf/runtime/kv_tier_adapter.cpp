#include <shelf/runtime/kv_tier_adapter.h>

#if defined(SHELF_HAS_KV_TIER) && SHELF_HAS_KV_TIER
#include <kv_tier.h>
#endif

#include <shelf/runtime/executor.h>
#include <shelf/runtime/prefix_cache.h>
#include <algorithm>
#include <bit>
#include <filesystem>
#include <fstream>
#include <set>
#include <sys/stat.h>
#include <nlohmann/json.hpp>
#include <cstring>
#include <utility>

namespace shelf {
namespace runtime {
namespace {

constexpr uint32_t kStateBlobMagic = 0x534B5654u;

struct KvTierStateHeader {
    uint32_t magic = kStateBlobMagic;
    uint32_t version = static_cast<uint32_t>(KvTierStateFormat::Fp32);
    uint32_t ring_length = 0u;
    uint32_t ring_next_position = 0u;
    uint64_t payload_bytes = 0u;
};

static_assert(sizeof(KvTierStateHeader) == 24);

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
    switch (rc) {
        case KV_TIER_ERR_INVALID_ARG:
            return Status::invalid_argument(op, __FILE__, line);
        case KV_TIER_ERR_NOT_FOUND:
            return Status::out_of_range(op, __FILE__, line);
        case KV_TIER_ERR_OOM:
            return Status::insufficient_memory(op, __FILE__, line);
        case KV_TIER_ERR_IO:
        case KV_TIER_ERR_CRC:
        case KV_TIER_ERR_DEADLINE:
        case KV_TIER_ERR_COST_ABORTED:
        case KV_TIER_ERR_INTERNAL:
        default:
            return Status::invalid_state(op, __FILE__, line);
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
#if defined(SHELF_HAS_KV_TIER) && SHELF_HAS_KV_TIER
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (handle_ != nullptr) {
        kv_tier_destroy(handle_);
        handle_ = nullptr;
    }
    page_staging_.clear();
    page_staging_.shrink_to_fit();
    state_staging_.clear();
    state_staging_.shrink_to_fit();
#endif
    return Status::make_ok();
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
    uint32_t max_position) const {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    (void)scope;
    (void)tokens;
    (void)state_tag;
    (void)max_position;
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    const std::size_t capped_tokens = std::min<std::size_t>(tokens.size(), max_position);
    const std::size_t max_chunks = capped_tokens / page_tokens_;
    KvTierPrefixHit out{};
    if (max_chunks == 0u) return out;

    std::vector<std::array<uint8_t, 32>> keys;
    const Status key_st = compute_chunk_keys(scope, tokens.subspan(0u, max_chunks * page_tokens_), keys);
    if (!key_st.ok()) return key_st;

    const kv_tier_scope_t c_scope = to_c_scope(scope);
    kv_tier_prefix_result_t res{};
    int32_t rc = kv_tier_lookup_prefix(
        handle_, c_scope, keys.data()->data(), keys.size(), true, state_tag,
        nullptr, &res);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_lookup_prefix failed", __LINE__);
    }
    if (res.matched_chunks > 0u && !res.has_state_hit) {
        for (std::size_t k = res.matched_chunks - 1u; k >= 1u; --k) {
            kv_tier_prefix_result_t back_res{};
            rc = kv_tier_lookup_prefix(
                handle_, c_scope, keys.data()->data(), k, true, state_tag,
                nullptr, &back_res);
            if (rc == KV_TIER_OK && back_res.has_state_hit) {
                res = back_res;
                break;
            }
        }
    }
    out.matched_chunks = res.matched_chunks;
    out.l1_chunks = res.l1_chunks;
    out.l2_chunks = res.l2_chunks;
    out.l3_chunks = res.l3_chunks;
    out.has_state_hit = res.has_state_hit;
    out.state_tier = res.state_tier;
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

    const kv_tier_scope_t c_scope = to_c_scope(scope);
    const uint8_t* bytes = static_cast<const uint8_t*>(packed_pages);
    for (std::size_t i = 0u; i < num_pages; ++i) {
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

    uint8_t* out_base = static_cast<uint8_t*>(out_packed_pages);
    const std::size_t staging_page = (page_bytes + 4095u) & ~std::size_t(4095u);
    if (staging_page < page_bytes)
        return Status::invalid_argument("kv-tier page size overflow", __FILE__, __LINE__);
    const auto budget = std::min(config_.l2_capacity_bytes, config_.staging_pool_bytes);
    const auto batch = std::min(num_pages, std::max<std::size_t>(1, budget / staging_page));
    std::vector<uint8_t*> out_ptrs(batch);
    std::vector<std::size_t> out_caps(batch, page_bytes);
    std::vector<std::size_t> out_lens(batch);
    std::vector<uint8_t> out_tiers(batch);
    for (std::size_t first = 0; first < num_pages; first += batch) {
        const auto count = std::min(batch, num_pages - first);
        for (std::size_t i = 0; i < count; ++i)
            out_ptrs[i] = out_base + (first + i) * page_bytes;

        LeaseVecGuard guard;
        guard.leases.resize(count);
        const int32_t rc = kv_tier_get_pages_batch(
            handle_, to_c_scope(scope), keys[first].data(), count,
            out_ptrs.data(), out_caps.data(), out_lens.data(), out_tiers.data(),
            0u, guard.leases.data());
        if (rc != KV_TIER_OK)
            return status_from_rc(rc, "kv_tier_get_pages_batch failed", __LINE__);
        for (std::size_t i = 0; i < count; ++i) {
            if (deepest_tier) *deepest_tier = std::max(*deepest_tier, out_tiers[i]);
            if (out_tiers[i] == KV_TIER_NONE || out_lens[i] != page_bytes)
                return Status::out_of_range("kv_tier_get_pages_batch incomplete hit", __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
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

    const kv_tier_scope_t c_scope = to_c_scope(scope);
    uint8_t state_key[32]{};
    int32_t rc = kv_tier_compute_state_key(
        c_scope, keys.back().data(), state_tag, state_key);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_compute_state_key failed", __LINE__);
    }

    const std::size_t total_len = sizeof(KvTierStateHeader) + state_bytes.size();
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (state_staging_.size() < total_len) state_staging_.resize(total_len);
    KvTierStateHeader hdr{};
    hdr.magic = kStateBlobMagic;
    hdr.version = static_cast<uint32_t>(format);
    hdr.ring_length = ring_length;
    hdr.ring_next_position = ring_next_position;
    hdr.payload_bytes = static_cast<uint64_t>(state_bytes.size());
    std::memcpy(state_staging_.data(), &hdr, sizeof(hdr));
    if (!state_bytes.empty()) {
        std::memcpy(state_staging_.data() + sizeof(hdr),
                    state_bytes.data(), state_bytes.size());
    }

    SingleLeaseGuard guard;
    rc = kv_tier_put_state(
        handle_, c_scope, state_key, state_staging_.data(), total_len,
        -1, false, &guard.lease);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_put_state failed", __LINE__);
    }
    return Status::make_ok();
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

    const kv_tier_scope_t c_scope = to_c_scope(scope);
    uint8_t state_key[32]{};
    int32_t rc = kv_tier_compute_state_key(
        c_scope, keys.back().data(), state_tag, state_key);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_compute_state_key failed", __LINE__);
    }

    const std::size_t cap = sizeof(KvTierStateHeader) + out_state_bytes.size();
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (state_staging_.size() < cap) state_staging_.resize(cap);
    std::size_t got_len = 0u;
    uint8_t got_tier = 0u;
    SingleLeaseGuard guard;
    rc = kv_tier_get_state(
        handle_, c_scope, state_key, state_staging_.data(), cap,
        &got_len, &got_tier, 0u, &guard.lease);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_get_state failed", __LINE__);
    }
    if (got_len < sizeof(KvTierStateHeader)) {
        return Status::invalid_state("corrupt kv-tier state header", __FILE__, __LINE__);
    }
    KvTierStateHeader hdr{};
    std::memcpy(&hdr, state_staging_.data(), sizeof(hdr));
    if (hdr.magic != kStateBlobMagic || hdr.version != static_cast<uint32_t>(format) ||
        hdr.payload_bytes != out_state_bytes.size() ||
        got_len != sizeof(hdr) + hdr.payload_bytes) {
        return Status::invalid_state("kv-tier state payload mismatch", __FILE__, __LINE__);
    }
    if (!out_state_bytes.empty()) {
        std::memcpy(out_state_bytes.data(),
                    state_staging_.data() + sizeof(hdr), out_state_bytes.size());
    }
    if (deepest_tier) *deepest_tier = std::max(*deepest_tier, got_tier);
    out_ring_length = hdr.ring_length;
    out_ring_next_position = hdr.ring_next_position;
    return Status::make_ok();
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
    if (page_ids.empty()) return Status::make_ok();
    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(kv_pool);
    const std::size_t total_kv_bytes = page_ids.size() * page_bytes;
    {
        std::lock_guard<std::mutex> lock(io_mutex_);
        if (page_staging_.size() < total_kv_bytes) {
            page_staging_.resize(total_kv_bytes);
        }
        const Status pack_st = codec.pack_pages_to_host(
            kv_pool, page_ids, page_staging_.data(), total_kv_bytes, stream);
        if (!pack_st.ok()) return pack_st;
        // put_pages_raw は io_mutex_ を取らないため、staging 読み出し中も保持して並行利用の競合を防ぐ。
        const Status put_kv_st = put_pages_raw(
            scope, tokens, page_staging_.data(), page_bytes, page_ids.size());
        if (!put_kv_st.ok()) return put_kv_st;
    }
    return put_state_raw(
        scope, tokens.subspan(0u, page_ids.size() * page_tokens_), state_tag,
        state_bytes, ring_length, ring_next_position, format);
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
    uint8_t* deepest_tier) {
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
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (dst_page_ids.size() != matched_pages) {
        return Status::invalid_argument("dst_page_ids size mismatch", __FILE__, __LINE__);
    }
    if (matched_pages == 0u) return Status::make_ok();
    const std::size_t page_bytes = ColdPageCodec::packed_page_bytes(kv_pool);
    const std::size_t total_kv_bytes = static_cast<std::size_t>(matched_pages) * page_bytes;
    const std::span<const uint32_t> matched_tokens =
        tokens.subspan(0u, static_cast<std::size_t>(matched_pages) * page_tokens_);
    std::vector<uint8_t> local_pages(total_kv_bytes);
    const Status get_kv_st = get_pages_raw(
        scope, matched_tokens, matched_pages, local_pages.data(), page_bytes, deepest_tier);
    if (!get_kv_st.ok()) return get_kv_st;

    const Status unpack_st = codec.unpack_pages_from_host(
        kv_pool, dst_page_ids, local_pages.data(), total_kv_bytes, stream);
    if (!unpack_st.ok()) return unpack_st;

    return get_state_raw(
        scope, matched_tokens, state_tag, out_state_bytes,
        out_ring_length, out_ring_next_position, format, deepest_tier);
#endif
}

Result<std::size_t> KvTierAdapter::drain_l2_to_l3() {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
    if (handle_ == nullptr) {
        return Status::invalid_state("kv-tier adapter is closed", __FILE__, __LINE__);
    }
    std::size_t drained = 0u;
    const int32_t rc = kv_tier_drain_l2_to_l3(handle_, &drained);
    if (rc != KV_TIER_OK) {
        return status_from_rc(rc, "kv_tier_drain_l2_to_l3 failed", __LINE__);
    }
    return drained;
#endif
}

Result<KvTierStats> KvTierAdapter::stats() const {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    return Status::unsupported("kv-tier disabled", __FILE__, __LINE__);
#else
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

}
}
