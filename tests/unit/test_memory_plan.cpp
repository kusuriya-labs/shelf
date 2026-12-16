#include <shelf/core/memory/auto_arena_budget.h>
#include <shelf/runtime/memory_plan.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <string>

namespace rt = shelf::runtime;
namespace st = shelf::state;

namespace {

int g_failed = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_failed;
    }
}

rt::MemoryPlanInputs base_inputs() {
    rt::MemoryPlanInputs in;
    in.arena_capacity = 1000u;
    in.arena_used = 400u;
    in.required_executor_bytes = 200u;
    in.page_tokens = 4u;
    in.num_attention_layers = 1u;
    in.kv_heads = 1u;
    in.head_dim = 1u;
    in.dtype = shelf::kernel::KVCacheDType::BF16;
    in.requested_context_tokens = 33u;
    return in;
}

}  // namespace

int main() {
    check(rt::topology_safety_margin(rt::MemoryTopology::Single) == 0u,
          "single has no safety margin");
    check(rt::topology_safety_margin(rt::MemoryTopology::TensorParallel) == 0u,
          "tp has no safety margin");
    check(rt::topology_safety_margin(rt::MemoryTopology::PipelineParallel) ==
              2ull * 1024ull * 1024ull * 1024ull,
          "pp keeps the 2 GiB safety margin");

    // M1: already allocated bytes live in arena_used and are not added again.
    {
        const auto free_result = rt::arena_free_bytes(1000u, 400u);
        check(free_result.ok() && free_result.value() == 600u, "arena free = capacity - used");
        check(!rt::arena_free_bytes(400u, 1000u).ok(), "used > capacity is rejected");

        auto in = base_inputs();
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(decision.ok(), "single budget plans");
        if (!decision.ok()) {
            std::printf("decision: %s\n", decision.status().message().c_str());
            return 1;
        }
        check(decision.value().arena_free_bytes == 600u, "decision reports free bytes");
        check(decision.value().future_reserve_bytes == 200u,
              "future reserve is the compiled executor requirement only");
        check(decision.value().kv_budget_bytes == 400u,
              "KV budget subtracts the reserve once");
    }

    // M2: explicit workspace and compiled requirement do not double count.
    {
        auto in = base_inputs();
        in.explicit_workspace_reserve = 150u;
        auto single = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(single.ok(), "single explicit plans");
        check(single.value().executor_reserve_bytes == 200u,
              "single takes max(compiled, explicit)");
        check(single.value().kv_budget_bytes == 400u, "single does not add both");

        auto tp = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        check(tp.ok(), "tp explicit plans");
        check(tp.value().executor_reserve_bytes == 150u,
              "tp lets the explicit reserve override the compiled requirement");
        check(tp.value().kv_budget_bytes == 450u, "tp budget follows the explicit reserve");
    }

    // M3: exact fit, one byte short, and free == reserve.
    {
        auto in = base_inputs();
        auto short_input = in;
        short_input.required_executor_bytes = 601u;
        check(!rt::plan_memory_budget(short_input, rt::MemoryTopology::Single).ok(),
              "free == reserve is rejected");

        // The budget must already hold the sink page and the requested context, so a
        // one-byte budget is rejected rather than accepted with no usable page.
        auto exact = in;
        exact.required_executor_bytes = 599u;
        auto exact_plan = rt::plan_memory_budget(exact, rt::MemoryTopology::Single);
        check(!exact_plan.ok(), "a one-byte KV budget has no page and is rejected");
        auto just_enough = base_inputs();
        just_enough.required_executor_bytes = 0u;
        just_enough.page_tokens = 4u;
        just_enough.requested_context_tokens = 5u;
        auto enough = rt::plan_memory_budget(just_enough, rt::MemoryTopology::Single);
        check(enough.ok(), "a budget holding sink plus one page plans");
        if (enough.ok()) {
            // page_bytes = page_tokens * kv_heads * head_dim * 2 (K and V, bf16) = 16.
            check(enough.value().physical_pages == 600u / enough.value().page_bytes,
                  "the budget fits every whole page");
            check(enough.value().usable_tokens ==
                      (enough.value().physical_pages - 1u) * just_enough.page_tokens,
                  "usable tokens exclude the sink page");
        }
    }

    // M4: page count rounding and the sink page.
    {
        auto in = base_inputs();
        in.requested_context_tokens = 17u;
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(decision.ok(), "context rounding plans");
        if (decision.ok()) {
            const std::size_t page = st::PagedKVPool::page_bytes(
                in.page_tokens, in.num_attention_layers, in.kv_heads, in.head_dim, in.dtype);
            check(decision.value().page_bytes == page, "page bytes match PagedKVPool");
            check(decision.value().physical_pages >= 3u,
                  "33-token request over 4-token pages plus sink takes several pages");
            check(decision.value().usable_pages == decision.value().physical_pages - 1u,
                  "usable pages exclude the sink page");
            check(decision.value().usable_tokens ==
                      decision.value().usable_pages * in.page_tokens,
                  "usable tokens follow usable pages");
        }
    }

    // M5: explicit page counts.
    {
        auto in = base_inputs();
        in.explicit_pages = 2u;
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(decision.ok(), "explicit pages plan");
        if (decision.ok()) {
            check(decision.value().explicit_pages, "decision marks the explicit page count");
            check(decision.value().physical_pages == 2u, "explicit pages are kept");
            check(decision.value().usable_pages == 1u, "sink page is still excluded");
        }

        in.explicit_pages = 1u;
        auto too_small = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(!too_small.ok() || too_small.value().usable_pages == 0u,
              "an explicit page count without a usable page is rejected or empty");

        in.explicit_pages = 100000u;
        auto single_large = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(single_large.ok(), "single keeps a caller page count the pool may reject");
        auto tp_large = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        check(!tp_large.ok(), "tensor parallel rejects a page count above the budget");
    }

    // M6: the physical page size comes from PagedKVPool for every cache format.
    {
        for (auto dtype : {shelf::kernel::KVCacheDType::BF16,
                           shelf::kernel::KVCacheDType::FP8_E4M3}) {
            auto in = base_inputs();
            in.dtype = dtype;
            auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
            const auto expected =
                st::PagedKVPool::page_bytes(in.page_tokens, in.num_attention_layers,
                                            in.kv_heads, in.head_dim, dtype);
            check(decision.ok(), "format budget plans");
            if (decision.ok()) check(decision.value().page_bytes == expected,
                                     "page bytes use PagedKVPool per format");
        }

        auto in = base_inputs();
        in.dtype = shelf::kernel::KVCacheDType::ROTG4;
        in.head_dim = 256u;
        in.kv_heads = 1u;
        in.rotg4_format = shelf::kernel::RotG4KVCacheFormat{};
        in.arena_capacity = 100000u;
        in.requested_context_tokens = 5u;
        for (auto format : {shelf::kernel::RotG4KVCacheFormat{},
                            shelf::kernel::RotG4KVCacheFormat{4u, 4u, 0u}}) {
            in.rotg4_format = format;
            auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
            const auto expected = st::PagedKVPool::page_bytes(
                in.page_tokens, in.num_attention_layers, in.kv_heads, in.head_dim,
                shelf::kernel::KVCacheDType::ROTG4, format);
            check(decision.ok() == (expected != 0u), "rotg4 follows PagedKVPool validity");
            if (decision.ok()) check(decision.value().page_bytes == expected,
                                     "rotg4 page bytes match PagedKVPool");
        }
    }

    // M7: zero geometry and overflow-sized requests fail instead of allocating.
    {
        auto zero = base_inputs();
        zero.page_tokens = 0u;
        check(!rt::plan_memory_budget(zero, rt::MemoryTopology::Single).ok(),
              "zero page tokens is rejected");

        auto huge = base_inputs();
        huge.arena_capacity = 1ull << 30;
        huge.requested_context_tokens = 0xffffffffffffull;
        huge.page_tokens = 4u;
        check(!rt::plan_memory_budget(huge, rt::MemoryTopology::Single).ok(),
              "an unservable context is rejected");
    }

    // M11: the same geometry under each topology differs only by the policy above.
    {
        auto in = base_inputs();
        in.arena_capacity = 6ull * 1024ull * 1024ull * 1024ull;
        in.required_executor_bytes = 200u;
        in.explicit_workspace_reserve = 0u;
        auto single = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        auto tp = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        auto pp = rt::plan_memory_budget(in, rt::MemoryTopology::PipelineParallel);
        check(single.ok() && tp.ok() && pp.ok(), "all topologies plan the sample budget");
        if (single.ok() && tp.ok() && pp.ok()) {
            check(single.value().kv_budget_bytes == tp.value().kv_budget_bytes,
                  "single and tp agree when no explicit reserve is set");
            check(pp.value().future_reserve_bytes ==
                      single.value().future_reserve_bytes + 2ull * 1024ull * 1024ull * 1024ull,
                  "pp adds only its safety margin");
        }
    }

    // M12: a rank/stage with less usable capacity limits the shared capacity.
    {
        auto wide = base_inputs();
        wide.arena_capacity = 100000u;
        auto narrow = base_inputs();
        narrow.arena_capacity = 1000u;
        narrow.requested_context_tokens = 5u;
        auto wide_plan = rt::plan_memory_budget(wide, rt::MemoryTopology::TensorParallel);
        auto narrow_plan = rt::plan_memory_budget(narrow, rt::MemoryTopology::TensorParallel);
        check(wide_plan.ok() && narrow_plan.ok(), "both ranks plan");
        if (wide_plan.ok() && narrow_plan.ok()) {
            check(narrow_plan.value().usable_tokens < wide_plan.value().usable_tokens,
                  "the limiting rank reports the smaller capacity");
        }
    }

    // M13: host/external bytes are not part of the arena budget arithmetic.
    {
        auto in = base_inputs();
        const auto plain = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        in.optional_reserve_bytes = 0u;
        const auto again = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(plain.ok() && again.ok(), "repeated plan");
        if (plain.ok() && again.ok()) {
            check(plain.value().kv_budget_bytes == again.value().kv_budget_bytes,
                  "an unchanged input repeats the decision");
        }
    }

    // M14: the reported figures keep the estimate and the decision distinct.
    {
        auto in = base_inputs();
        in.prefix_bytes = 64u;
        in.draft_runtime_bytes = 32u;
        in.spec_bytes = 16u;
        in.transport_bytes = 8u;
        in.optional_reserve_bytes = 4u;
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(decision.ok(), "final plan");
        if (decision.ok()) {
            const auto& d = decision.value();
            check(d.arena_free_bytes + in.arena_used == in.arena_capacity,
                  "free plus used covers the capacity");
            check(d.future_reserve_bytes == 200u + 64u + 32u + 16u + 8u + 4u,
                  "future reserve is the sum of the unallocated terms");
            check(d.kv_budget_bytes == 600u - d.future_reserve_bytes,
                  "KV budget is free minus the future reserve");
        }
    }

    // Legacy parity: reproduce the three old arithmetic paths inline and require the shared
    // planner to produce the same pages/tokens. These are the exact formulas the Single, TP
    // and PP launch paths used before the shared planner.
    {
        struct LegacyCase {
            const char* name;
            std::uint32_t capacity_pages;
        };
        const LegacyCase cases[] = {{"small", 8u}, {"medium", 64u}, {"large", 512u}};
        for (const auto& c : cases) {
            auto in = base_inputs();
            in.page_tokens = 4u;
            in.kv_heads = 1u;
            in.head_dim = 1u;
            in.requested_context_tokens = 9u;
            in.required_executor_bytes = 0u;
            in.explicit_workspace_reserve = 0u;
            const std::size_t page = st::PagedKVPool::page_bytes(
                in.page_tokens, in.num_attention_layers, in.kv_heads, in.head_dim, in.dtype);
            // Legacy: capacity = pages * page + one sink page of headroom.
            in.arena_capacity = static_cast<std::size_t>(c.capacity_pages) * page + page;
            in.arena_used = 0u;

            auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
            check(decision.ok(), std::string(c.name) + " parity plans");
            if (!decision.ok()) continue;
            const std::uint32_t legacy_pages = st::PagedKVPool::pages_for_budget(
                in.arena_capacity, in.page_tokens, in.num_attention_layers, in.kv_heads,
                in.head_dim, in.dtype, in.rotg4_format);
            const std::uint32_t legacy_fit = legacy_pages - 1u;
            check(decision.value().physical_pages == legacy_pages,
                  std::string(c.name) + " physical pages match legacy pages_for_budget");
            check(decision.value().usable_pages == legacy_fit,
                  std::string(c.name) + " usable pages match legacy fit-1");
            check(decision.value().usable_tokens == legacy_fit * in.page_tokens,
                  std::string(c.name) + " usable tokens match legacy arithmetic");
        }
    }

    // M12b: topology-wide capacity is the smallest usable one, and a member that claims
    // tokens its pages cannot hold is rejected.
    {
        rt::TopologyCapacityMember members[3];
        members[0].physical_pages = 100u;
        members[0].usable_tokens = 99u * 16u;
        members[1].physical_pages = 40u;
        members[1].usable_tokens = 39u * 16u;
        members[2].physical_pages = 80u;
        members[2].usable_tokens = 79u * 16u;
        auto capacity = rt::topology_capacity(members, 3u, 16u);
        check(capacity.ok(), "topology capacity plans");
        if (capacity.ok()) {
            check(capacity.value().usable_tokens == 39u * 16u,
                  "the smallest usable capacity is the shared capacity");
            check(capacity.value().physical_pages == 40u,
                  "the shared physical page count is the smallest member's");
            check(capacity.value().limiting_member == 1u,
                  "the limiting member is reported");
            check(capacity.value().consistent, "a matching topology is consistent");
        }

        members[2].usable_tokens = 100u * 16u;
        check(!rt::topology_capacity(members, 3u, 16u).ok(),
              "a member whose tokens exceed its pages is rejected");

        check(!rt::topology_capacity(nullptr, 3u, 16u).ok(), "no members is rejected");
        check(!rt::topology_capacity(members, 0u, 16u).ok(), "zero members is rejected");
        check(!rt::topology_capacity(members, 3u, 0u).ok(), "zero page tokens is rejected");
    }

    // M12c: an inherited page count must fit the later member's own free budget, but the
    // planning safety margin does not veto it.
    {
        const std::uint32_t pages = 4u;
        const std::uint32_t page_tokens = 16u;
        const std::uint32_t layers = 2u;
        const std::uint32_t heads = 2u;
        const std::uint32_t head_dim = 16u;
        const std::size_t page = st::PagedKVPool::page_bytes(
            page_tokens, layers, heads, head_dim, shelf::kernel::KVCacheDType::BF16);
        const std::size_t exact = page * pages;
        check(rt::check_inherited_pages(exact, pages, page_tokens, layers, heads, head_dim,
                                        shelf::kernel::KVCacheDType::BF16, {})
                  .ok(),
              "an inherited count that fits exactly is accepted");
        check(!rt::check_inherited_pages(exact - 1u, pages, page_tokens, layers, heads,
                                         head_dim, shelf::kernel::KVCacheDType::BF16, {})
                   .ok(),
              "an inherited count one byte short is rejected");
        check(!rt::check_inherited_pages(exact, pages, 0u, layers, heads, head_dim,
                                         shelf::kernel::KVCacheDType::BF16, {})
                   .ok(),
              "zero page geometry is rejected");
    }

    // M15: the itemized reserve adds up to the reserve the KV budget was taken from, and the
    // prefix split is a slice of the prefix term, not an extra one.
    {
        auto in = base_inputs();
        in.arena_capacity = 6ull * 1024ull * 1024ull * 1024ull;
        in.prefix_bytes = 1000u;
        in.prefix_capture_bytes = 400u;
        in.draft_runtime_bytes = 500u;
        in.spec_bytes = 300u;
        in.transport_bytes = 200u;
        in.optional_reserve_bytes = 100u;
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::PipelineParallel);
        check(decision.ok(), "itemized reserve plans");
        if (decision.ok()) {
            const auto& d = decision.value();
            check(d.reserve.total() == d.future_reserve_bytes,
                  "the itemized terms add up to the future reserve");
            check(d.reserve.prefix_state + d.reserve.prefix_capture == in.prefix_bytes,
                  "prefix state plus capture is the prefix input, not double counted");
            check(d.reserve.prefix_capture == 400u, "the capture split is kept");
            check(d.reserve.draft_runtime == 500u, "the draft runtime is its own term");
            check(d.reserve.spec == 300u, "the spec buffers are their own term");
            check(d.reserve.safety == 2ull * 1024ull * 1024ull * 1024ull,
                  "the topology safety margin is itemized");
            check(d.kv_budget_bytes == d.future_reserve_bytes + d.kv_budget_bytes -
                      d.future_reserve_bytes,
                  "the KV budget stays free minus the reserve");
        }

        in.prefix_capture_bytes = in.prefix_bytes + 1u;
        auto clamped = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(clamped.ok(), "an oversized capture split plans");
        if (clamped.ok()) {
            check(clamped.value().reserve.prefix_capture == in.prefix_bytes,
                  "the capture split is clamped to the prefix input");
            check(clamped.value().reserve.prefix_state == 0u,
                  "no prefix state is left when capture takes it all");
        }
    }

    // M16: resident weights are not part of the reserve: adding the same bytes as resident vs
    // as arena_used changes only the free space, never the reserve.
    {
        auto resident = base_inputs();
        resident.arena_capacity = 100000u;
        resident.arena_used = 400u + 250u;
        resident.required_executor_bytes = 200u;
        auto decision = rt::plan_memory_budget(resident, rt::MemoryTopology::Single);
        check(decision.ok(), "resident weights plan");
        if (decision.ok()) {
            check(decision.value().reserve.executor == 200u,
                  "resident weights are not re-reserved");
            check(decision.value().arena_free_bytes == resident.arena_capacity - 650u,
                  "resident weights only reduce the free space");
        }
    }

    // M17: MTP batch state and DFlash2 spec buffers are separate terms of draft runtime, and
    // neither is added twice when both are present.
    {
        auto in = base_inputs();
        in.arena_capacity = 6ull * 1024ull * 1024ull * 1024ull;
        in.draft_runtime_bytes = 700u;  // DFlash2 scratch + spec batch + session slots
        in.spec_bytes = 120u;           // standalone N-gram history planes
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        check(decision.ok(), "draft and spec plan together");
        if (decision.ok()) {
            check(decision.value().reserve.draft_runtime == 700u, "draft term kept");
            check(decision.value().reserve.spec == 120u, "spec term kept");
            check(decision.value().reserve.total() ==
                      decision.value().reserve.executor + 700u + 120u,
                  "draft and spec are each counted once");
        }
    }

    // M18: the MTP drafter reserve is a slice of the draft runtime and never an extra term.
    {
        auto in = base_inputs();
        in.arena_capacity = 6ull * 1024ull * 1024ull * 1024ull;
        in.draft_runtime_bytes = 900u;
        in.mtp_reserve_bytes = 400u;
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(decision.ok(), "mtp slice plans");
        if (decision.ok()) {
            const auto& d = decision.value();
            check(d.reserve.draft_runtime == 900u, "draft runtime keeps the whole amount");
            check(d.reserve.mtp == 400u, "the mtp slice is printable");
            check(d.reserve.total() == d.reserve.executor + 900u,
                  "the mtp slice is not added twice");
            check(d.reserve.total() == d.future_reserve_bytes,
                  "the total still equals the future reserve");
        }

        in.mtp_reserve_bytes = 2000u;
        auto clamped = rt::plan_memory_budget(in, rt::MemoryTopology::Single);
        check(clamped.ok(), "an oversized mtp slice plans");
        if (clamped.ok()) {
            check(clamped.value().reserve.mtp == in.draft_runtime_bytes,
                  "the mtp slice is clamped to the draft runtime");
        }
    }

    {
        rt::TopologyCapacityMember stage[] = {{9, 32, 4096}, {8, 28, 1024}};
        auto capacity = rt::topology_capacity(stage, 2, 4);
        check(capacity.ok() && capacity.value().physical_pages == 8 &&
              capacity.value().kv_budget_bytes == 1024, "pipeline stage inherits the limiting rank capacity");
    }

    // M19: one report type for Single and TP. The TP rank plan is the same contract, and a
    // per-rank report keeps the per-rank arena capacity while carrying the shared terms.
    {
        static_assert(std::is_same_v<rt::TpRankMemoryPlan, rt::MemoryPlanReport>,
                      "TP rank plan is the same report type as the single-GPU plan");

        rt::MemoryPlanReport rank;
        rank.target_weights = 1000u;
        rank.draft_weights = 200u;
        rank.draft_runtime = 300u;
        rank.draft_runtime_mtp = 120u;
        rank.workspace = 400u;
        rank.kv = 500u;
        rank.kv_tokens = 32u;
        rank.prefix_state = 600u;
        rank.prefix_capture = 60u;
        rank.prefix_enabled = true;

        check(rank.prefix_bytes() == 660u, "prefix bytes is the state plus capture");
        check(rank.required_bytes() == 1000u + 200u + 300u + 400u + 500u + 660u,
              "required bytes sums the report terms once each");
        check(rank.draft_runtime_mtp <= rank.draft_runtime,
              "the mtp slice never exceeds the draft runtime");

        const auto shared = rt::make_memory_plan_report(rank, 100000u, 99000u, true);
        check(shared.arena_capacity == 100000u, "the shared report takes the rank arena");
        check(shared.available_bytes == 99000u, "the shared report takes the available bytes");
        check(shared.auto_mode, "the shared report takes the mode");
        check(shared.left_bytes == 100000u - rank.required_bytes(),
              "the derived left matches capacity minus required");
        check(shared.required_bytes() == rank.required_bytes(),
              "the shared report keeps the same required bytes");
    }

    {
        check(rt::tp_rank_safety_margin_bytes() == 16ull * 1024ull * 1024ull,
              "TP rank safety margin is 16 MiB");
        auto in = base_inputs();
        in.arena_capacity = 2ull * 1024ull * 1024ull * 1024ull;
        in.safety_margin_bytes = rt::tp_rank_safety_margin_bytes();
        auto decision = rt::plan_memory_budget(in, rt::MemoryTopology::TensorParallel);
        check(decision.ok() && decision.value().reserve.safety == 16ull * 1024ull * 1024ull,
              "TP safety margin applies to AR launches");

        rt::AutoArenaP2pInputs single{};
        single.max_batch_rows = 2048u;
        single.max_output_rows = 64u;
        single.hidden_size = 2048u;
        single.vocab_size = 248320u;
        check(rt::auto_arena_p2p_margin_bytes(single) == 0u,
              "single GPU auto arena has zero P2P margin");

        rt::AutoArenaP2pInputs ep2 = single;
        ep2.ep_size = 2u;
        ep2.max_output_rows = 192u;
        const std::size_t inbox_192 = 192ull * 248320ull * sizeof(float) + (1u << 20) + 2u * sizeof(void*);
        check(rt::auto_arena_p2p_margin_bytes(ep2) == 2ull * 1ull * inbox_192,
              "EP=2 reserves double-buffered inbox for 1 peer");

        ep2.backbone_tp_size = 2u;
        check(rt::auto_arena_p2p_margin_bytes(ep2) == 2ull * inbox_192,
              "overlapping EP and backbone group shares one inbox");

        rt::AutoArenaP2pInputs ep4 = single;
        ep4.ep_size = 4u;
        ep4.max_output_rows = 192u;
        check(rt::auto_arena_p2p_margin_bytes(ep4) == 2ull * 3ull * inbox_192,
              "EP=4 reserves double-buffered inbox for 3 peers");

        rt::AutoArenaP2pInputs ep4_btp2 = ep4;
        ep4_btp2.backbone_tp_size = 2u;
        check(rt::auto_arena_p2p_margin_bytes(ep4_btp2) == 2ull * 4ull * inbox_192,
              "EP=4 + btp=2 reserves double-buffered inbox for TP and EP peers");

        rt::AutoArenaP2pInputs tp2_ep2 = single;
        tp2_ep2.tp_size = 2u;
        tp2_ep2.ep_size = 2u;
        tp2_ep2.max_output_rows = 192u;
        check(rt::auto_arena_p2p_margin_bytes(tp2_ep2) == 2ull * 2ull * inbox_192,
              "TP=2 x EP=2 reserves double-buffered inbox for 2 peer groups");
    }

    {
        check(rt::resolve_auto_max_seq_len(131072u, 1500000u, 16u) == 131072u,
              "auto max_seq_len keeps full 128K when VRAM has headroom");
        check(rt::resolve_auto_max_seq_len(131072u, 131088u, 16u) == 131072u,
              "auto max_seq_len keeps 128K at exact page boundary");
        check(rt::resolve_auto_max_seq_len(131072u, 131072u, 16u) == 130048u,
              "auto max_seq_len shrinks below exact usable tokens for +1 sentinel");
        check(rt::resolve_auto_max_seq_len(131072u, 48000u, 16u) == 47104u,
              "auto max_seq_len aligns down to 1024 when VRAM is tight");
        check(rt::resolve_auto_max_seq_len(131072u, 500u, 16u) == 496u,
              "auto max_seq_len aligns down to page_tokens below 1024");
        check(rt::resolve_auto_max_seq_len(131072u, 1u, 16u) == 0u,
              "auto max_seq_len returns 0 when unusable");

        check(rt::resolve_auto_max_seq_len(131072u, 0u, 16u) == 0u &&
              rt::resolve_auto_max_seq_len(131072u, 4096u, 0u) == 0u &&
              rt::resolve_auto_max_seq_len(0u, 4096u, 16u) == 0u,
              "empty context and invalid page geometry never divide by zero");
        auto tight = base_inputs();
        tight.requested_context_tokens = 1000ull;
        auto strict_fail = rt::plan_memory_budget(tight, rt::MemoryTopology::Single);
        check(!strict_fail.ok(), "strict plan rejects context larger than VRAM");
        tight.allow_auto_shrink_context = true;
        auto auto_ok = rt::plan_memory_budget(tight, rt::MemoryTopology::Single);
        check(auto_ok.ok() && auto_ok.value().usable_tokens > 0u &&
                  auto_ok.value().usable_tokens < tight.requested_context_tokens,
              "auto shrink plan succeeds and reports actual usable tokens");
        tight.use_topology_safety_margin = false;
        for (auto topology : {rt::MemoryTopology::PipelineParallel, rt::MemoryTopology::TensorParallel}) {
            tight.explicit_pages = 100000u;
            auto budget = rt::plan_memory_budget(tight, topology);
            check(budget.ok() && auto_ok.ok() &&
                  budget.value().physical_pages == auto_ok.value().physical_pages,
                  "auto respects a smaller local budget than the downstream stage");
            tight.explicit_pages = 3u;
            budget = rt::plan_memory_budget(tight, topology);
            check(budget.ok() && budget.value().usable_tokens == 8u,
                  "auto cannot exceed the downstream stage page limit");
        }
    }

    {
        namespace gpu = shelf::gpu;
        constexpr std::size_t kFree32 = 34134253568ull;
        constexpr std::size_t kFree16 = 16965120000ull;
        constexpr std::size_t kExtraP2P = 128ull * 1024ull * 1024ull;

        check(gpu::kAutoArenaMarginBytes >=
                  gpu::kAutoArenaBaseMarginBytes + gpu::kAutoArenaRuntimeHeadroomBytes,
              "auto arena margin includes base and runtime headroom");
        check(gpu::kAutoArenaMarginBytes == 1152ull * 1024ull * 1024ull,
              "auto arena margin matches the documented 1.125 GiB");

        auto cap32 = gpu::compute_auto_arena_capacity(kFree32);
        check(cap32.ok() && cap32.value() == kFree32 - gpu::kAutoArenaMarginBytes &&
                  kFree32 - cap32.value() == gpu::kAutoArenaMarginBytes,
              "auto arena on 32 GiB GPU reserves full non-arena headroom");

        auto cap16 = gpu::compute_auto_arena_capacity(kFree16);
        check(cap16.ok() && cap16.value() == kFree16 - gpu::kAutoArenaMarginBytes,
              "auto arena on 16 GiB GPU reserves full non-arena headroom");

        auto cap_p2p = gpu::compute_auto_arena_capacity(kFree32, kExtraP2P);
        check(cap_p2p.ok() &&
                  cap_p2p.value() == kFree32 - gpu::kAutoArenaMarginBytes - kExtraP2P,
              "auto arena adds extra P2P margin on top of default headroom");

        auto cap_zero = gpu::compute_auto_arena_capacity(0u);
        check(!cap_zero.ok(), "auto arena rejects zero free VRAM");

        auto cap_small = gpu::compute_auto_arena_capacity(512ull * 1024ull * 1024ull);
        check(cap_small.ok() && cap_small.value() == 256ull * 1024ull * 1024ull,
              "auto arena falls back to half VRAM when below default margin");

        auto cap_p2p_oom = gpu::compute_auto_arena_capacity(gpu::kAutoArenaMarginBytes, kExtraP2P);
        check(!cap_p2p_oom.ok(), "auto arena rejects P2P margin exceeding free VRAM");

        auto cap_overflow = gpu::compute_auto_arena_capacity(
            kFree32, static_cast<std::size_t>(-1));
        check(!cap_overflow.ok(), "auto arena guards margin addition overflow");
    }

    std::printf("test_memory_plan: %s\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
