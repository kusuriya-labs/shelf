#include <shelf/runtime/memory_plan.h>

#include <shelf/core/memory/size_format.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>

namespace shelf {
namespace runtime {

namespace {

constexpr std::size_t kPipelineKvSafetyBytes = 2ull * 1024ull * 1024ull * 1024ull;
constexpr std::size_t kTpRankSafetyMarginBytes = 16ull * 1024ull * 1024ull;

std::uint64_t ceil_div_u64(std::uint64_t value, std::uint64_t divisor) {
    return divisor == 0u ? 0u : value / divisor + (value % divisor != 0u);
}

}  // namespace

std::size_t topology_safety_margin(MemoryTopology topology) noexcept {
    return topology == MemoryTopology::PipelineParallel ? kPipelineKvSafetyBytes : 0u;
}

std::size_t tp_rank_safety_margin_bytes() noexcept {
    return kTpRankSafetyMarginBytes;
}

std::size_t auto_arena_p2p_margin_bytes(const AutoArenaP2pInputs& inputs) noexcept {
    const std::uint32_t tp = std::max<std::uint32_t>(1u, inputs.tp_size);
    const std::uint32_t ep = std::max<std::uint32_t>(1u, inputs.ep_size);
    if (tp <= 1u && ep <= 1u) return 0u;

    const bool hybrid_backbone_tp =
        tp == 1u && ep > 1u && inputs.backbone_tp_size > 1u && inputs.backbone_tp_size < ep &&
        (ep % inputs.backbone_tp_size) == 0u;
    std::size_t peer_slots = 0u;
    if (hybrid_backbone_tp) {
        peer_slots = static_cast<std::size_t>(inputs.backbone_tp_size - 1u) +
                     static_cast<std::size_t>(ep - 1u);
    } else if (tp == 1u && ep > 1u) {
        peer_slots = static_cast<std::size_t>(ep - 1u);
    } else if (tp > 1u && ep > 1u) {
        peer_slots = static_cast<std::size_t>(tp - 1u) + static_cast<std::size_t>(ep - 1u);
    } else {
        peer_slots = static_cast<std::size_t>(tp - 1u);
    }
    if (peer_slots == 0u) return 0u;

    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    auto multiply = [](std::size_t a, std::size_t b) {
        return b != 0u && a > limit / b ? limit : a * b;
    };
    const auto output_bytes = multiply(multiply(inputs.max_output_rows, inputs.vocab_size), sizeof(float));
    const auto token_bytes = multiply(multiply(inputs.max_batch_rows, inputs.hidden_size), 8u);
    const auto inbox = std::max(output_bytes, token_bytes);
    constexpr std::size_t probe = 1u << 20;
    std::size_t per_peer = probe + sizeof(void*);
    if (inbox > probe) {
        if (inbox > limit - per_peer - sizeof(void*)) return limit;
        per_peer += inbox + sizeof(void*);
    }
    return multiply(2u * peer_slots, per_peer);
}

Result<std::size_t> arena_free_bytes(std::size_t capacity, std::size_t used) noexcept {
    if (used > capacity) {
        return Status::invalid_argument("arena used exceeds capacity", __FILE__, __LINE__);
    }
    return capacity - used;
}

std::uint32_t resolve_auto_max_seq_len(
    std::uint32_t target_cap,
    std::uint32_t usable_kv_tokens,
    std::uint32_t page_tokens) noexcept {
    if (target_cap == 0u || usable_kv_tokens <= 1u || page_tokens == 0u) {
        return 0u;
    }
    const std::uint32_t fit_limit = usable_kv_tokens - 1u;
    if (target_cap <= fit_limit) {
        return target_cap;
    }
    if (fit_limit >= 1024u) {
        return (fit_limit / 1024u) * 1024u;
    }
    if (fit_limit >= page_tokens) {
        return (fit_limit / page_tokens) * page_tokens;
    }
    return fit_limit;
}

Result<MemoryBudgetDecision> plan_memory_budget(const MemoryPlanInputs& inputs,
                                                MemoryTopology topology) {
    auto free_result = arena_free_bytes(inputs.arena_capacity, inputs.arena_used);
    if (!free_result.ok()) return free_result.status();
    const std::size_t free_bytes = free_result.value();

    MemoryBudgetDecision decision;
    decision.arena_free_bytes = free_bytes;

    // The executor requirement is the compiled plan. TP/PP let an explicit reserve override
    // it; Single keeps the larger of the two. That difference exists today and is preserved.
    if (inputs.explicit_workspace_reserve != 0u) {
        decision.executor_reserve_bytes =
            topology == MemoryTopology::Single
                ? std::max(inputs.required_executor_bytes,
                           inputs.explicit_workspace_reserve)
                : inputs.explicit_workspace_reserve;
    } else {
        decision.executor_reserve_bytes = inputs.required_executor_bytes;
    }

    const std::size_t safety = inputs.use_topology_safety_margin
        ? (inputs.safety_margin_bytes != 0u ? inputs.safety_margin_bytes
                                            : topology_safety_margin(topology))
        : inputs.safety_margin_bytes;

    MemoryReserveTerms& terms = decision.reserve;
    terms.executor = decision.executor_reserve_bytes;
    // The capture state is a slice of the prefix input, not an extra term.
    const std::size_t capture =
        inputs.prefix_capture_bytes < inputs.prefix_bytes ? inputs.prefix_capture_bytes
                                                          : inputs.prefix_bytes;
    terms.prefix_capture = capture;
    terms.prefix_state = inputs.prefix_bytes - capture;
    terms.draft_runtime = inputs.draft_runtime_bytes;
    // The MTP part is a slice of the draft runtime, not an extra term.
    terms.mtp = inputs.mtp_reserve_bytes < inputs.draft_runtime_bytes
        ? inputs.mtp_reserve_bytes
        : inputs.draft_runtime_bytes;
    terms.spec = inputs.spec_bytes;
    terms.transport = inputs.transport_bytes;
    terms.optional = inputs.optional_reserve_bytes;
    terms.safety = safety;

    decision.future_reserve_bytes = terms.total();

    if (free_bytes <= decision.future_reserve_bytes) {
        return Status::insufficient_memory(
            "arena has less free space than the runtime reserves", __FILE__, __LINE__);
    }
    decision.kv_budget_bytes = free_bytes - decision.future_reserve_bytes;

    decision.page_bytes = state::PagedKVPool::page_bytes(
        inputs.page_tokens, inputs.num_attention_layers, inputs.kv_heads, inputs.head_dim,
        inputs.dtype, inputs.rotg4_format);
    if (decision.page_bytes == 0u) {
        return Status::invalid_state("KV page geometry is zero", __FILE__, __LINE__);
    }

    const std::uint32_t pages_fit = state::PagedKVPool::pages_for_budget(
        decision.kv_budget_bytes, inputs.page_tokens, inputs.num_attention_layers,
        inputs.kv_heads, inputs.head_dim, inputs.dtype, inputs.rotg4_format);
    if (pages_fit <= 1u) {
        return Status::insufficient_memory("arena budget cannot hold any KV page", __FILE__,
                                           __LINE__);
    }

    const std::uint32_t fit_usable = pages_fit - 1u;
    const std::uint64_t requested = inputs.requested_context_tokens;
    const std::uint64_t required_pages = ceil_div_u64(requested, inputs.page_tokens);
    const std::uint32_t vram_tokens_cap =
        (inputs.dtype == kernel::KVCacheDType::ROTG4 && inputs.explicit_pages == 0u)
            ? inputs.kv_vram_tokens
            : 0u;
    if (vram_tokens_cap > 0u) {
        const std::uint64_t vram_usable_req =
            ceil_div_u64(vram_tokens_cap, inputs.page_tokens);
        if (vram_usable_req == 0u || static_cast<std::uint64_t>(fit_usable) < vram_usable_req) {
            return Status::insufficient_memory(
                "the arena budget fits " +
                    std::to_string(static_cast<std::uint64_t>(fit_usable) * inputs.page_tokens) +
                    " VRAM KV tokens but kv_vram_tokens needs " +
                    std::to_string(vram_tokens_cap),
                __FILE__, __LINE__);
        }
        decision.physical_pages = static_cast<std::uint32_t>(vram_usable_req + 1u);
        const std::uint64_t seqs = std::max<std::uint32_t>(1u, inputs.max_concurrent_requests);
        if (required_pages > (UINT32_MAX - 256u) / seqs) {
            return Status::overflow("tiered KV host page count", __FILE__, __LINE__);
        }
        const std::uint64_t host_pages_req =
            required_pages > 0u ? (required_pages * seqs + 256u) : vram_usable_req;
        if (vram_usable_req + host_pages_req > UINT32_MAX / inputs.page_tokens ||
            vram_usable_req + host_pages_req >= UINT32_MAX) {
            return Status::overflow("tiered KV token capacity", __FILE__, __LINE__);
        }
        if (host_pages_req > SIZE_MAX / decision.page_bytes) {
            return Status::overflow("Host L2 KV bytes", __FILE__, __LINE__);
        }
        decision.host_pages = static_cast<std::uint32_t>(host_pages_req);
        decision.vram_sink_tokens =
            inputs.kv_vram_sink_tokens == state::kDefaultVramSinkTokens
                ? state::kv_sink_tokens_override()
                : inputs.kv_vram_sink_tokens;
        const std::size_t host_sink_id_bytes =
            inputs.rotg4_format.sink_tokens > 0u
                ? ((static_cast<std::size_t>(decision.host_pages) * sizeof(std::uint32_t) + 255u) &
                   ~static_cast<std::size_t>(255u))
                : 0u;
        const std::size_t vram_kv_actual =
            static_cast<std::size_t>(decision.physical_pages) * decision.page_bytes +
            state::PagedKVPool::sink_overhead_bytes(
                decision.physical_pages, inputs.page_tokens, inputs.num_attention_layers,
                inputs.kv_heads, inputs.head_dim, inputs.dtype, inputs.rotg4_format) +
            host_sink_id_bytes +
            state::PagedKVPool::host_epoch_bytes(decision.host_pages);
        if (vram_kv_actual > decision.kv_budget_bytes) {
            return Status::insufficient_memory(
                "tiered VRAM KV + host epoch metadata exceeds arena KV budget",
                __FILE__, __LINE__);
        }
        const std::size_t remaining_free_vram = decision.kv_budget_bytes - vram_kv_actual;
        state::FarLruPlanInputs lru_in{};
        lru_in.host_num_pages = decision.host_pages;
        lru_in.num_layers = inputs.num_attention_layers;
        lru_in.active_seqs = std::max<std::uint32_t>(1u, inputs.max_concurrent_requests);
        lru_in.kv_heads = inputs.kv_heads;
        lru_in.compress_ratio = 4u;
        lru_in.rotg4_format = inputs.rotg4_format;
        lru_in.free_vram_bytes = remaining_free_vram;
        lru_in.config = inputs.kv_l2_cache;
        decision.far_lru = state::plan_rotg4_far_lru(lru_in);
        decision.usable_pages =
            static_cast<std::uint32_t>(vram_usable_req) + decision.host_pages;
        decision.usable_tokens = decision.usable_pages * inputs.page_tokens;
        return decision;
    }
    if (!inputs.allow_auto_shrink_context &&
        static_cast<std::uint64_t>(fit_usable) < required_pages) {
        return Status::insufficient_memory(
            "the arena budget fits " +
                std::to_string(static_cast<std::uint64_t>(fit_usable) * inputs.page_tokens) +
                " KV tokens but the request needs " + std::to_string(requested),
            __FILE__, __LINE__);
    }

    if (inputs.allow_auto_shrink_context && inputs.explicit_pages != 0u) {
        decision.explicit_pages = true;
        decision.physical_pages = std::min(inputs.explicit_pages, pages_fit);
    } else if (inputs.explicit_pages != 0u) {
        // Only the tensor-parallel launch path validated a requested page count against the
        // budget. Single and pipeline-parallel kept the caller's count as-is, so a count the
        // budget cannot hold is left to the pool allocation to reject.
        if (topology == MemoryTopology::TensorParallel && inputs.explicit_pages > pages_fit) {
            return Status::insufficient_memory("requested KV page count exceeds the budget",
                                               __FILE__, __LINE__);
        }
        decision.explicit_pages = true;
        decision.physical_pages = inputs.explicit_pages;
    } else {
        decision.physical_pages = pages_fit;
    }
    decision.usable_pages =
        decision.physical_pages > 0u ? decision.physical_pages - 1u : 0u;
    if (decision.usable_pages > UINT32_MAX / inputs.page_tokens) {
        return Status::overflow("KV token capacity", __FILE__, __LINE__);
    }
    decision.usable_tokens = decision.usable_pages * inputs.page_tokens;
    return decision;
}

Result<TopologyCapacity> topology_capacity(const TopologyCapacityMember* members,
                                           std::size_t count, std::uint32_t page_tokens) {
    if (members == nullptr || count == 0u) {
        return Status::invalid_argument("topology capacity needs at least one member",
                                        __FILE__, __LINE__);
    }
    if (page_tokens == 0u) {
        return Status::invalid_argument("page_tokens must be positive", __FILE__, __LINE__);
    }
    bool any_tiered = false;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t usable_pages =
            members[i].physical_pages > 0u ? members[i].physical_pages - 1u : 0u;
        if (members[i].usable_tokens != static_cast<std::uint64_t>(usable_pages) * page_tokens) {
            return Status::invalid_state(
                "a rank's usable tokens do not match its physical pages", __FILE__,
                __LINE__);
        }
        if (members[i].host_pages > 0u) {
            any_tiered = true;
        } else if (members[i].far_lru_slots_per_layer != 0u ||
                   (members[i].vram_pages != 0u && members[i].vram_pages != members[i].physical_pages)) {
            return Status::invalid_state("invalid full-VRAM KV capacity", __FILE__, __LINE__);
        }
    }
    if (any_tiered) {
        for (std::size_t i = 0; i < count; ++i) {
            if (members[i].vram_pages == 0u || members[i].host_pages == 0u) {
                return Status::invalid_state(
                    "tiered KV offload must be enabled uniformly across all ranks",
                    __FILE__, __LINE__);
            }
            if (static_cast<std::uint64_t>(members[i].vram_pages) + members[i].host_pages !=
                members[i].physical_pages) {
                return Status::invalid_state(
                    "tiered KV physical pages do not equal vram_pages + host_pages",
                    __FILE__, __LINE__);
            }
            if (members[i].vram_pages != members[0].vram_pages ||
                members[i].host_pages != members[0].host_pages ||
                members[i].far_lru_slots_per_layer != members[0].far_lru_slots_per_layer) {
                return Status::invalid_state(
                    "tiered KV vram_pages / host_pages / far_lru capacities diverge across ranks",
                    __FILE__, __LINE__);
            }
        }
    }
    TopologyCapacity capacity;
    capacity.kv_budget_bytes = members[0].kv_budget_bytes;
    capacity.physical_pages = members[0].physical_pages;
    capacity.usable_tokens = members[0].usable_tokens;
    capacity.vram_pages = members[0].vram_pages;
    capacity.host_pages = members[0].host_pages;
    capacity.far_lru_slots_per_layer = members[0].far_lru_slots_per_layer;
    for (std::size_t i = 1; i < count; ++i) {
        capacity.kv_budget_bytes = std::min(capacity.kv_budget_bytes, members[i].kv_budget_bytes);
        if (members[i].usable_tokens < capacity.usable_tokens) {
            capacity.usable_tokens = members[i].usable_tokens;
            capacity.limiting_member = static_cast<std::uint32_t>(i);
        }
        if (members[i].physical_pages < capacity.physical_pages) {
            capacity.physical_pages = members[i].physical_pages;
        }
    }
    if (!any_tiered) capacity.vram_pages = capacity.physical_pages;
    return capacity;
}

Status check_inherited_pages(std::size_t budget_bytes, std::uint32_t inherited_pages,
                             std::uint32_t page_tokens, std::uint32_t num_attention_layers,
                             std::uint32_t kv_heads, std::uint32_t head_dim,
                             kernel::KVCacheDType dtype,
                             kernel::RotG4KVCacheFormat rotg4_format) {
    const std::size_t page = state::PagedKVPool::page_bytes(
        page_tokens, num_attention_layers, kv_heads, head_dim, dtype, rotg4_format);
    if (page == 0u) {
        return Status::invalid_state("KV page geometry is zero", __FILE__, __LINE__);
    }
    const std::uint64_t needed =
        static_cast<std::uint64_t>(inherited_pages) * static_cast<std::uint64_t>(page);
    if (needed > budget_bytes) {
        return Status::insufficient_memory(
            "an inherited KV page count does not fit this member's budget", __FILE__,
            __LINE__);
    }
    return Status::make_ok();
}

bool host_kv_overcommit_allowed() noexcept {
    const char* env = std::getenv("SHELF_KV_HOST_ALLOW_OVERCOMMIT");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

std::size_t read_available_host_memory_bytes() noexcept {
    std::ifstream in("/proc/meminfo");
    if (!in.is_open()) return 0u;
    std::string line;
    std::size_t mem_available_kib = 0u;

    while (std::getline(in, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::sscanf(line.c_str() + 13, "%zu", &mem_available_kib);
            return mem_available_kib * 1024ull;
        }
    }
    return 0u;
}

Status HostKVMemoryBudget::reserve(std::size_t bytes, std::size_t available) {
    if (bytes == 0u) return Status::make_ok();
    if (bytes > SIZE_MAX - reserved) {
        return Status::overflow("total Host L2 KV bytes", __FILE__, __LINE__);
    }
    if (reserved == 0u) initial_available = available;
    auto st = check_host_kv_memory_budget(bytes, available);
    if (!st.ok()) return st;
    if (reserved != 0u) {
        st = check_host_kv_memory_budget(reserved + bytes, initial_available);
        if (!st.ok()) return st;
    }
    reserved += bytes;
    return Status::make_ok();
}

Status check_host_kv_memory_budget(std::size_t requested_bytes,
                                   std::size_t available_host_bytes,
                                   bool allow_overcommit) {
    if (requested_bytes == 0u || allow_overcommit) {
        return Status::make_ok();
    }
    constexpr std::size_t kMinHostHeadroomBytes = 4ull * 1024ull * 1024ull * 1024ull;
    const std::size_t headroom =
        std::max<std::size_t>(kMinHostHeadroomBytes, available_host_bytes / 10u);
    const std::size_t usable_host =
        available_host_bytes > headroom ? available_host_bytes - headroom : 0u;
    if (requested_bytes > usable_host) {
        return Status::insufficient_memory(
            "tiered Host L2 KV needs " + gpu::format_gib(requested_bytes) +
                " pinned host RAM but safe available host budget is " +
                gpu::format_gib(usable_host) + " (available " +
                gpu::format_gib(available_host_bytes) +
                "; lower --max-seq-len / --max-concurrent-requests or set "
                "SHELF_KV_HOST_ALLOW_OVERCOMMIT=1)",
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

MemoryPlanReport make_memory_plan_report(const MemoryPlanReport& rank_report,
                                         std::size_t arena_capacity,
                                         std::size_t available_bytes,
                                         bool auto_mode) {
    MemoryPlanReport report = rank_report;
    report.arena_capacity = arena_capacity;
    report.available_bytes = available_bytes;
    report.auto_mode = auto_mode;
    report.measured_left = true;
    report.left_bytes = arena_capacity > report.required_bytes()
        ? arena_capacity - report.required_bytes()
        : 0u;
    return report;
}

void print_memory_plan(const MemoryPlanReport& report, const char* scope) {
    const std::size_t required = report.required_bytes();
    const std::size_t derived_left = report.arena_capacity > required
        ? report.arena_capacity - required
        : 0;
    const std::size_t left = report.measured_left ? report.left_bytes : derived_left;
    const char* zero = "0.00 GiB";
    std::fprintf(stderr,
                 "MEMORY_PLAN mode=%s%s\n"
                 "  target weights    %s\n"
                 "  draft weights     %s\n"
                 "  drafter runtime   %s\n"
                 "  runtime workspace %s\n"
                 "  KV budget         %s (%u tokens)\n"
                 "  prefix cache      %s (state %s + capture %s)\n"
                 "  ------------------------------\n"
                 "  required          %s\n"
                 "  available         %s\n"
                 "  arena capacity    %s\n"
                 "  left              %s\n",
                 report.auto_mode ? "auto" : "fixed", scope,
                 gpu::format_gib(report.target_weights).c_str(),
                 gpu::format_gib(report.draft_weights).c_str(),
                 gpu::format_gib(report.draft_runtime).c_str(),
                 gpu::format_gib(report.workspace).c_str(),
                 gpu::format_gib(report.kv).c_str(), report.kv_tokens,
                 report.prefix_enabled ? gpu::format_gib(report.prefix_bytes()).c_str() : zero,
                 report.prefix_enabled ? gpu::format_gib(report.prefix_state).c_str() : zero,
                 report.prefix_enabled ? gpu::format_gib(report.prefix_capture).c_str() : zero,
                 gpu::format_gib(required).c_str(),
                 gpu::format_gib(report.available_bytes).c_str(),
                 gpu::format_gib(report.arena_capacity).c_str(),
                 gpu::format_gib(left).c_str());
    if (report.kv_host_pages > 0u) {
        std::fprintf(stderr,
                     "  KV tiered VRAM    %s (%u tokens) + Host L2 %s (%u pages)\n",
                     gpu::format_gib(report.kv).c_str(), report.kv_vram_tokens,
                     gpu::format_gib(report.kv_host_bytes).c_str(), report.kv_host_pages);
        if (report.far_lru_slots_per_layer > 0u) {
            const double mib =
                static_cast<double>(report.far_lru_bytes) / (1024.0 * 1024.0);
            std::fprintf(stderr,
                         "  kv l2 far-lru     %.2f MiB (%u blks/layer, %u sets x 8-way, mode=%s)\n",
                         mib, report.far_lru_slots_per_layer, report.far_lru_num_sets,
                         state::far_lru_mode_name(report.far_lru_mode));
        } else {
            std::fprintf(stderr,
                         "  kv l2 far-lru     off (mode=%s, reason=%s)\n",
                         state::far_lru_mode_name(report.far_lru_mode),
                         report.far_lru_reason != nullptr ? report.far_lru_reason : "off");
        }
    }
    std::fflush(stderr);
}

}  // namespace runtime
}  // namespace shelf
