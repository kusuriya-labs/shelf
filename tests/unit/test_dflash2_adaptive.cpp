#include <shelf/runtime/dflash2/dflash2_adaptive_batch.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace rt = shelf::runtime;

static int g_failures = 0;

static void check(bool condition, const char* name) {
    if (!condition) {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

static int controller_tests() {
    rt::DFlash2AdaptiveController ctrl;
    check(ctrl.current_k == 5u && ctrl.switches == 0 && ctrl.rounds == 0, "initial state");
    bool rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(4u, 0u, 0.25);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject zero interval");
    rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(4u, 8u, 0.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject zero alpha");
    ctrl.observe(1u, 5u, false, 0u);
    ctrl.observe(6u, 5u, false, 1u);
    check(ctrl.rounds == 0 && ctrl.current_k == 5u, "reject bad observations");

    for (uint32_t configured : {1u, 4u, 5u, 7u, 15u}) {
        for (uint32_t batch : {1u, 8u, 11u, 12u, 16u, 32u}) {
            rt::DFlash2AdaptiveController c(configured);
            const auto ceiling = batch >= 12u ? std::min(configured, 4u) : configured;
            c.apply_batch_limit(batch);
            for (int r = 0; r < 32; ++r) c.observe(0u, c.current_k, false, batch);
            check(c.current_k == std::min(2u, configured), "low acceptance reaches floor");
            const auto before = c.switches;
            for (int r = 0; r < 128; ++r) c.observe(c.current_k, c.current_k, false, batch);
            check(c.current_k == ceiling, "full acceptance reaches configured ceiling");
            check(c.switches - before == ceiling - std::min(2u, configured), "one step per switch");
            const auto at_ceiling = c.switches;
            for (uint32_t r = 0; r < 64; ++r)
                c.observe((ceiling + r % 2u) / 2u, ceiling, false, batch);
            check(c.switches == at_ceiling, "steady half acceptance holds the ceiling");
            for (int r = 0; r < 128; ++r) c.observe(0u, c.current_k, false, batch);
            check(c.current_k == std::min(2u, configured), "returns to floor");
        }
    }
    for (uint32_t batch : {11u, 12u}) {
        rt::DFlash2AdaptiveController c(7u, 2u);
        check(c.apply_batch_limit(batch) == (batch == 11u ? 5u : 4u), "cap before first verify");
        c.apply_batch_limit(12u);
        for (int r = 0; r < 2; ++r) c.observe(1u, 4u, false, batch);
        check(c.current_k == (batch == 11u ? 4u : 3u), "demotion at the batch boundary");
        rt::DFlash2AdaptiveController promote(4u, 2u);
        for (int r = 0; r < 2; ++r) promote.observe(0u, 4u, false, batch);
        promote.observe(2u, 3u, false, batch);
        promote.observe(1u, 3u, false, batch);
        check(promote.current_k == (batch == 11u ? 4u : 3u), "promotion at the batch boundary");
    }
    rt::DFlash2AdaptiveController zero(0u);
    zero.observe(0u, 0u, false, 1u);
    check(zero.current_k == 0u && zero.rounds == 0u, "zero drafts guard");

    rt::DFlash2AdaptiveController half(7u);
    for (int r = 0; r < 24; ++r) half.observe(0u, half.current_k, false, 1u);
    for (int r = 0; r < 7; ++r) half.observe(1u, 2u, false, 32u);
    check(half.current_k == 2u, "minimum switch interval");
    half.observe(1u, 2u, false, 32u);
    check(half.current_k == 3u, "one accepted out of two promotes K");
    half.observe(1u, 3u, false, 32u);
    check(half.acc_ema == 1.0 / 3.0, "new width seeds a fresh EMA");
    for (int r = 0; r < 64; ++r) half.observe(1u, 3u, false, 32u);
    check(half.current_k == 3u && half.switches == 4u, "steady acceptance avoids oscillation");
    const auto before = half;
    for (int r = 0; r < 32; ++r) {
        half.observe(3u, 3u, true, 1u);
        half.observe(1u, 1u, false, 1u);
    }
    check(half.acc_ema == before.acc_ema && half.switches == before.switches &&
          half.rounds_since_switch == before.rounds_since_switch && half.rounds == before.rounds,
          "ngram hits and clipped rounds do not train or advance dwell time");
    return g_failures;
}

static void mixed_tree_preview() {
    namespace runtime = shelf::runtime;
    runtime::Executor target{};
    runtime::dflash2::DFlash2Executor drafter{};
    runtime::dflash2::DFlash2ContextState context{};
    runtime::PagedSequenceState sequence{};
    sequence.max_seq_len = 64u;
    runtime::DFlash2SpecDecoder decoder{};
    decoder.target = &target;
    decoder.draft = &drafter;
    decoder.context = &context;
    decoder.sequence = &sequence;
    decoder.gdn_ranks.resize(1u);
    decoder.config.num_drafts = 7u;
    decoder.initialized = true;
    runtime::DFlash2SpecBatchContext batch{};
    batch.initialized = true;
    batch.max_rows = 32u;
    batch.tree_budget = 10u;
    std::array<int32_t, 15> tokens{};
    std::array<runtime::DFlash2SpecBatchSlot, 2> slots{};
    for (auto& slot : slots) {
        slot.decoder = &decoder;
        slot.num_drafts = 7u;
        slot.remaining_tokens = 32u;
        slot.anchor_token = 1;
    }
    slots.front().precomputed_drafts = tokens.data();
    slots.front().num_drafts = 15u;
    auto preview = runtime::dflash2_spec_preview_batch(batch, slots, 0u);
    check(preview.ok() && preview.value().tree_mode && preview.value().verify_rows == 24u,
          "事前計算した長い鎖と DFlash2 の木を同じバッチに載せる");
    slots.back().precomputed_drafts = tokens.data();
    auto chains = runtime::dflash2_spec_preview_batch(batch, slots, 0u);
    check(chains.ok() && !chains.value().tree_mode, "全スロットが事前計算済みなら線形検証する");
}

static int batch_tests() {
    std::list<rt::RuntimeRequest> ready(5);
    for (auto& request : ready) {
        request.state = rt::RequestState::Active;
        request.max_new_tokens = 32u;
        request.dflash = std::make_unique<rt::DFlash2RequestSession>();
        request.dflash->ready = true;
    }
    check(rt::dflash2_prefill_auto_ar(ready, 16u), "6 件目の事前充填で自動 AR に移行");
    check(!rt::dflash2_prefill_auto_ar(ready, 0u), "自動予算なし");
    auto& fifth = ready.back();
    fifth.waiting_for_token_bitmask = true;
    check(!rt::dflash2_prefill_auto_ar(ready, 16u), "マスク待ちを除外");
    fifth.waiting_for_token_bitmask = false;
    fifth.dflash->ready = false;
    check(!rt::dflash2_prefill_auto_ar(ready, 16u), "事前充填中の要求を除外");
    fifth.dflash->ready = true;
    fifth.generated_tokens = fifth.max_new_tokens;
    check(!rt::dflash2_prefill_auto_ar(ready, 16u), "生成完了した要求を除外");
    rt::DFlash2BatcherStats stats;
    rt::DFlash2BatcherBinding binding;
    binding.num_drafts = 15u;
    binding.stats = &stats;
    rt::ContinuousBatcherConfig config;
    config.page_tokens = 16u;
    std::vector<rt::RuntimeRequest> live(32);
    std::vector<rt::RuntimeRequest*> active;
    for (auto& request : live) {
        request.state = rt::RequestState::Active;
        request.max_new_tokens = 100u;
        request.sequence.position = 20u;
        request.sequence.max_seq_len = 512u;
        request.dflash = std::make_unique<rt::DFlash2RequestSession>();
        request.dflash->ready = true;
        request.dflash->adaptive = rt::DFlash2AdaptiveController(binding.num_drafts);
        active.push_back(&request);
    }
    uint64_t round = 0;
    rt::select_dflash2_adaptive(active, binding, config, round);
    uint32_t total_rows = 0;
    for (const auto& request : live) {
        check(request.dflash->adaptive_rows >= 2u && request.dflash->adaptive_rows <= 5u,
              "c=32 sessions all speculate");
        total_rows += request.dflash->adaptive_rows;
    }
    check(round == 1u && stats.adaptive_rounds == 1u, "c=32 round recorded");
    check(total_rows / live.size() == 5u, "c=32 caps K at four drafts");
    check(total_rows <= rt::kDFlash2SpecMaxVerifyRows, "c=32 verify rows fit the cap");
    check(rt::dflash2_session_rows(16u, 5u) * 32u <= rt::kDFlash2SpecMaxVerifyRows,
          "c=32 reserved rows fit the cap");

    active.resize(2);
    rt::DFlash2AdaptiveController single(binding.num_drafts);
    for (int r = 0; r < 100; ++r) {
        const uint32_t batch = rt::select_dflash2_adaptive(active, binding, config, round);
        for (auto* request : active) {
            auto& session = *request->dflash;
            const uint32_t k = session.adaptive_rows - 1u;
            session.adaptive.observe(request == active.front() ? k : 0u, k, false, batch);
        }
        single.observe(single.current_k, single.current_k, false, 1u);
    }
    rt::select_dflash2_adaptive(active, binding, config, round);
    check(active[0]->dflash->adaptive_rows == 16u && active[1]->dflash->adaptive_rows == 3u,
          "mixed sessions verify independently at K=15 and K=2");
    check(single.current_k == 15u && single.switches == 10u && single.rounds == 100u,
          "single request has independent history");
    check(stats.adaptive_k_counts.size() == 16u && stats.adaptive_k_counts[15] > 0u,
          "histogram includes configured ceiling");
    const auto switches = active.front()->dflash->adaptive.switches;
    for (std::size_t i = active.size(); i < live.size(); ++i) active.push_back(&live[i]);
    rt::select_dflash2_adaptive(active, binding, config, round);
    check(active.front()->dflash->adaptive_rows == 5u &&
          active.front()->dflash->adaptive.switches == switches + 1u,
          "new high concurrency cap applies before verify");
    active.resize(2);
    binding.num_drafts = 1u;
    for (auto* request : active)
        request->dflash->adaptive = rt::DFlash2AdaptiveController(binding.num_drafts);
    rt::select_dflash2_adaptive(active, binding, config, round);
    for (const auto* request : active)
        check(request->dflash->adaptive_rows == 2u, "one draft stays within the budget");
    auto& tail = live.front();
    tail.generated_tokens = tail.max_new_tokens - 1u;
    rt::select_dflash2_adaptive(active, binding, config, round);
    check(tail.dflash->adaptive_rows == 1u, "an admitted tail runs one target row in its own session");
    tail.generated_tokens = 0u;
    tail.prefix_capture = 1u;
    tail.sequence.position = config.page_tokens - 1u;
    rt::select_dflash2_adaptive(active, binding, config, round);
    check(tail.dflash->adaptive_rows == 1u, "a boundary without replay support keeps the anchor");
    return g_failures;
}

static void executor_verify_budget_tests() {
    struct PeerBarrier final : rt::TpBarrierHook {
        rt::TpFineGrainedP2PView view{};
        rt::TpFineGrainedP2PView fine_grained_p2p_view(int) const noexcept override { return view; }
        shelf::Status arrive(int, const rt::TpSumTarget&, hipStream_t, bool) override {
            return shelf::Status::make_ok();
        }
    } peer, separate_ep;
    rt::TensorParallelContext tp{};
    rt::Executor executor;
    auto& hooks = executor.config.custom_decode;
    hooks.verify_batch_row_budget = [](uint32_t) noexcept { return 64u; };
    hooks.whole_program_dispatch = [](const rt::Program&, rt::HostExecutionContext&,
                                      hipStream_t) -> shelf::Result<bool> { return true; };
    check(executor.verify_batch_row_budget() == 64u, "single rank verify budget");
    tp.tp_size = 2u;
    executor.config.tp = &tp;
    executor.tp_barrier = &peer;
    executor.tp_schedules.resize(1);
    hooks.tp_whole_program_dispatch = [](const rt::Program&, rt::HostExecutionContext&,
        hipStream_t, size_t*, rt::TpBarrierHook*) -> shelf::Result<bool> { return true; };
    check(executor.verify_batch_row_budget() == 0u, "host transport uses standard verify budget");
    uint32_t storage[4]{};
    peer.view = {storage, storage + 1, storage + 2, storage + 3};
    check(executor.verify_batch_row_budget() == 64u, "peer pair verify budget");
    tp.ep_enabled = true;
    tp.axes_overlap = true;
    executor.ep_barrier = &peer;
    check(executor.verify_batch_row_budget() == 64u, "overlapping expert pair verify budget");
    executor.ep_barrier = &separate_ep;
    check(executor.verify_batch_row_budget() == 0u, "separate expert group uses standard verify budget");
    executor.ep_barrier = nullptr;
    tp.tp_size = 4u;
    tp.ep_enabled = false;
    tp.axes_overlap = false;
    check(executor.verify_batch_row_budget() == 0u, "four ranks without transport use standard verify budget");
    for (uint32_t r = 0u; r < 4u; ++r) {
        peer.view.fg4_inbox[r] = storage;
        peer.view.fg4_flags[r] = storage;
    }
    peer.view.fg4_seq = storage;
    peer.view.fg4_aborted = storage;
    check(executor.verify_batch_row_budget() == 0u, "four ranks require model support");
    hooks.tp4_verify_batch = true;
    check(executor.verify_batch_row_budget() == 64u, "four peers with model support");
    tp.tp_rank = 4u;
    check(executor.verify_batch_row_budget() == 0u, "four peers reject invalid rank");
    tp.tp_rank = 0u;
    tp.ep_enabled = true;
    tp.axes_overlap = true;
    check(executor.verify_batch_row_budget() == 0u, "four peers reject overlapping expert group");
    tp.ep_enabled = false;
    tp.axes_overlap = false;
    peer.view.fg4_flags[3] = nullptr;
    check(executor.verify_batch_row_budget() == 0u, "four peers require all flags");
    peer.view.fg4_flags[3] = storage;
    peer.view.fg4_aborted = nullptr;
    check(executor.verify_batch_row_budget() == 0u, "four peers require abort notification");
    tp.tp_size = 2u;
    hooks.tp_whole_program_dispatch = nullptr;
    check(executor.verify_batch_row_budget() == 0u, "missing collective hook uses standard verify budget");
}

static int verify_budget_tests() {
    constexpr uint32_t kBudget = 64u;
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(1u, kBudget) == 63u, "budget c=1");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(8u, kBudget) == 7u, "budget c=8");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(12u, kBudget) == 4u, "budget c=12");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(16u, kBudget) == 3u, "budget c=16");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(32u, kBudget) == 1u, "budget c=32");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(40u, kBudget) == 0u, "budget c=40");

    for (uint32_t c : {33u, 64u, 65u, UINT32_MAX})
        check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(c, kBudget) == 0u, "saturated budget");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(0u, kBudget) == UINT32_MAX, "empty batch");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(64u, 0u) == UINT32_MAX, "disabled budget");
    rt::DFlash2AdaptiveController ctrl(7u, 2u);
    check(ctrl.apply_batch_limit(16u, kBudget) == 3u, "c=16 caps initial K to 3 within 64 rows");
    for (int r = 0; r < 2; ++r) ctrl.observe(0u, 3u, false, 16u, kBudget);
    check(ctrl.current_k == 2u, "c=16 demotes 3 to 2 on low acceptance");
    for (int r = 0; r < 2; ++r) ctrl.observe(2u, 2u, false, 16u, kBudget);
    check(ctrl.current_k == 3u, "c=16 promotes 2 back to 3 on high acceptance");
    for (int r = 0; r < 8; ++r) ctrl.observe(3u, 3u, false, 16u, kBudget);
    check(ctrl.current_k == 3u, "c=16 does not exceed budget ceiling 3");
    for (int r = 0; r < 8; ++r) ctrl.observe(ctrl.current_k, ctrl.current_k, false, 4u, kBudget);
    check(ctrl.current_k == 7u, "concurrency drop to c=4 recovers up to K=7");
    check(ctrl.apply_batch_limit(40u, kBudget) == 0u && ctrl.current_k == 7u,
          "over-budget concurrency returns 0 drafts without clobbering current_k");

    rt::DFlash2BatcherBinding binding;
    binding.num_drafts = 7u;
    rt::ContinuousBatcherConfig config;
    config.page_tokens = 16u;
    uint64_t round = 0u;
    for (uint32_t c : {1u, 2u, 4u, 8u, 12u, 16u, 24u, 32u, 33u, 64u, 65u}) {
        std::vector<rt::RuntimeRequest> reqs(c);
        std::vector<rt::RuntimeRequest*> active;
        active.reserve(c);
        for (uint32_t i = 0u; i < c; ++i) {
            reqs[i].id = i + 1u;
            reqs[i].state = rt::RequestState::Active;
            reqs[i].max_new_tokens = 128u;
            reqs[i].sequence.position = 20u;
            reqs[i].sequence.max_seq_len = 512u;
            reqs[i].dflash = std::make_unique<rt::DFlash2RequestSession>();
            reqs[i].dflash->ready = true;
            reqs[i].dflash->adaptive = rt::DFlash2AdaptiveController(binding.num_drafts);
            active.push_back(&reqs[i]);
        }
        rt::select_dflash2_adaptive(active, binding, config, round, kBudget);
        uint32_t total_rows = 0u;
        uint32_t overflow = 0u;
        uint32_t speculating = 0u;
        for (const auto& req : reqs) {
            total_rows += req.dflash->adaptive_rows;
            if (req.dflash->adaptive_rows == 0u) ++overflow;
            if (req.dflash->adaptive_rows > 1u) ++speculating;
            if (c == 16u) {
                check(req.dflash->adaptive_rows == 4u, "c=16 selects K=3 (4 rows)");
            }
        }
        if (c == 33u) {
            check(speculating > 0u && total_rows + overflow <= kBudget,
                  "c=33 concentrates remaining budget instead of dropping all to AR");
        }
        if (c >= 64u) check(total_rows == 32u, "saturated budget keeps admitted anchors only");
        check(total_rows <= kBudget, "total verify rows stay within 64-row megakernel budget");
    }

    constexpr uint32_t kAutoBudget = 16u;
    for (uint32_t c : {1u, 2u, 4u, 5u, 6u, 8u, 16u}) {
        std::vector<rt::RuntimeRequest> reqs(c);
        std::vector<rt::RuntimeRequest*> active;
        active.reserve(c);
        for (uint32_t i = 0u; i < c; ++i) {
            reqs[i].id = i + 1u;
            reqs[i].state = rt::RequestState::Active;
            reqs[i].max_new_tokens = 128u;
            reqs[i].sequence.position = 20u;
            reqs[i].sequence.max_seq_len = 512u;
            reqs[i].dflash = std::make_unique<rt::DFlash2RequestSession>();
            reqs[i].dflash->ready = true;
            reqs[i].dflash->adaptive = rt::DFlash2AdaptiveController(binding.num_drafts);
            active.push_back(&reqs[i]);
        }
        rt::select_dflash2_adaptive(active, binding, config, round, kAutoBudget, true);
        uint32_t total_rows = 0u;
        uint32_t speculating = 0u;
        for (const auto& req : reqs) {
            total_rows += req.dflash->adaptive_rows;
            if (req.dflash->adaptive_rows > 1u) ++speculating;
            if (c == 4u) {
                check(req.dflash->adaptive_rows == 4u, "auto B=16 c=4 balances K=3 (4 rows)");
            } else if (c == 5u) {
                check(req.dflash->adaptive_rows == 3u || req.dflash->adaptive_rows == 4u,
                      "auto B=16 c=5 balances K=2..3");
            }
        }
        if (c == 6u) {
            check(speculating == 0u && total_rows == 6u,
                  "auto B=16 c=6 falls back cleanly to AR");
            reqs.back().dflash.reset();
            reqs.back().pending_decode_token = 42;
            rt::select_dflash2_adaptive(active, binding, config, round, kAutoBudget, true);
            check(std::all_of(active.begin(), active.end() - 1, [](const auto* r) {
                      return r->dflash->adaptive_rows == 1u;
                  }), "ordinary decode requests count toward the AR threshold");
            active.pop_back();
            rt::select_dflash2_adaptive(active, binding, config, round, kAutoBudget, true);
            check(std::all_of(active.begin(), active.end(), [](const auto* r) {
                      return r->dflash->adaptive_rows >= 3u;
                  }), "the same sessions resume drafting when concurrency returns to 5");
        } else if (c >= 8u) {
            check(speculating == 0u && total_rows == c,
                  "auto B=16 c>=8 stays in clean AR fallback");
        }
        check(total_rows <= std::max(kAutoBudget, c), "auto B=16 stays within 16-row budget");
    }
    return g_failures;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check-cap-override") == 0)
        return shelf::runtime::dflash2_policy_max_sessions() == 4u ? 0 : 1;
    unsetenv("SHELF_DFLASH2_POLICY_MAX_SESSIONS");
    check(shelf::runtime::dflash2_policy_max_sessions() == 32u, "default capacity is c=32");
    controller_tests();
    mixed_tree_preview();
    batch_tests();
    executor_verify_budget_tests();
    verify_budget_tests();
    return g_failures ? 1 : 0;
}
