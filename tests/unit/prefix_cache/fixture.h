#pragma once

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <vector>
#include "../../support/test_harness.h"

namespace prefix_cache_test {

using shelf::bf16_t;
using shelf::state::GdnStatePool;
using shelf::state::GdnStatePoolLayout;
using shelf::kernel::KVCacheDType;
using shelf::state::PageId;
using shelf::state::PagedKVPool;
using shelf::state::PagedSequenceState;
using shelf::state::SequenceSlotPool;
using shelf::state::commit_sequence_append;
using shelf::state::create_paged_sequence_state;
using shelf::state::release_paged_sequence_state;
using shelf::state::reserve_sequence_append;
using shelf::state::rollback_sequence_append;
using shelf::runtime::kInvalidReuseSlot;
using shelf::runtime::PrefixCache;
using shelf::runtime::PrefixStateBindings;
using shelf::runtime::PrefixCacheConfig;
using shelf::runtime::PrefixCacheStats;
using shelf::runtime::PrefixCacheStrategy;
using shelf::runtime::PrefixHit;

inline shelf_test::TestContext result;

inline void check(bool cond, const char* name) {
    if (result.check(cond, name)) std::printf("PASS: %s\n", name);
}

constexpr uint32_t kPageTokens = 4;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 4;
constexpr uint32_t kAttnLayers = 2;
constexpr uint32_t kMaxSeqLen = 64;

struct Env {
    shelf::gpu::GpuArena* arena = nullptr;
    PagedKVPool* kv_bf16 = nullptr;
    PagedKVPool* kv_fp8 = nullptr;
    PagedKVPool* kv_rotg4 = nullptr;
    GdnStatePool* gdn = nullptr;
    SequenceSlotPool* slots = nullptr;
    hipStream_t stream = nullptr;
};

std::optional<PagedSequenceState> make_seq(Env& env, PagedKVPool& kv);
std::optional<PrefixCache> make_cache(
    Env& env,
    PagedKVPool& kv,
    const PrefixCacheConfig& config);
bool append_tokens(PagedSequenceState& seq, uint32_t count, hipStream_t stream);
std::vector<uint32_t> make_tokens(uint32_t count, uint32_t base);
bool seed_kv(
    PagedKVPool& pool,
    const PagedSequenceState& seq,
    uint32_t tag,
    hipStream_t stream);
bool verify_kv(
    PagedKVPool& pool,
    const PagedSequenceState& seq,
    uint32_t tag,
    hipStream_t stream);
bool seed_state(
    GdnStatePool& pool,
    shelf::state::SequenceSlotId slot,
    uint32_t tag,
    hipStream_t stream);
bool verify_state(
    GdnStatePool& pool,
    shelf::state::SequenceSlotId slot,
    uint32_t tag,
    hipStream_t stream);
void free_seq(std::optional<PagedSequenceState>& seq, hipStream_t stream);
void test_qsa_ple(Env& env);
void test_radix(Env& env);
void test_refcount_share(Env& env);
void test_hit_rule(Env& env);
void test_rotg4_mirror_rollback(Env& env);
void test_roundtrip(Env& env, PagedKVPool& kv, uint32_t tag);
void test_packed_rank_capture(Env& env);
void test_capture(Env& env);
void test_captured_boundary(Env& env);
void test_eviction(Env& env);
void test_pin(Env& env);
void test_slot(Env& env);
void test_geometric_retention(Env& env);
void test_auto_checkpoints(Env& env);
void test_tier_formats(Env& env);
void test_sequence_ring_rewind(Env& env);
void test_spec_ring(Env& env);

}
