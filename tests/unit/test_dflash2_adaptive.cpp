#include <shelf/runtime/dflash2/dflash2_adaptive_batch.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
    check(ctrl.current_k == rt::kDFlash2AdaptiveInitialK &&
          ctrl.min_switch_interval == 4u && ctrl.switches == 0 && ctrl.rounds == 0,
          "initial state");
    bool rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(4u, 0u, 0.25);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject zero interval");
    rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(4u, 4u, 0.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject zero alpha");
    rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(4u, 4u, std::numeric_limits<double>::quiet_NaN());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject nan alpha");
    rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(4u, 4u, std::numeric_limits<double>::infinity());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "reject inf alpha");
    rejected = false;
    try {
        rt::DFlash2AdaptiveController bad(UINT32_MAX);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "候補数のオーバーフローを拒否する");
    check(ctrl.apply_batch_limit(0u, 64u) == 0u && ctrl.current_k == 4u,
          "空バッチでは幅を変更しない");
    check(ctrl.ceiling(1u, 1u) == 0u && ctrl.ceiling(1u, 2u) == 0u &&
          ctrl.ceiling(1u, 3u) == 2u, "予算が 3 行未満なら通常生成を選ぶ");
    rt::DFlash2AdaptiveController one(1u);
    check(one.ceiling(1u, 2u) == 1u, "明示した 1 候補は 2 行で検証可能");
    ctrl.ar_low_streak = 1u;
    ctrl.on_phase_boundary();
    check(ctrl.ar_low_streak == 0u, "思考区間の低受理判定を次の区間へ持ち越さない");

    check(rt::DFlash2AdaptiveController::clamp_prob(-0.5) == 0.0, "clamp negative");
    check(rt::DFlash2AdaptiveController::clamp_prob(1.5) == 1.0, "clamp above one");
    check(rt::DFlash2AdaptiveController::clamp_prob(std::numeric_limits<double>::quiet_NaN()) == 0.0,
          "clamp nan");
    check(rt::DFlash2AdaptiveController::clamp_prob(std::numeric_limits<double>::infinity()) == 0.0,
          "clamp inf");

    ctrl.observe(1u, 4u, false, 0u);
    ctrl.observe(5u, 4u, false, 1u);
    ctrl.observe(4u, 4u, true, 1u);
    check(ctrl.rounds == 0 && ctrl.current_k == rt::kDFlash2AdaptiveInitialK,
          "reject bad or ngram observations");

    {
        rt::DFlash2AdaptiveController mle(6u, 4u, 1.0);
        mle.observe(2u, 2u, false, 1u, 64u);
        check(std::fabs(mle.acc_ema - 1.0) < 1e-9, "full accept K=2 gives p_hat=1.0");
        mle.observe(0u, 2u, false, 1u, 64u);
        check(std::fabs(mle.acc_ema - 0.0) < 1e-9, "zero accept gives p_hat=0.0");
        mle.observe(3u, 6u, false, 1u, 64u);
        check(std::fabs(mle.acc_ema - 0.75) < 1e-9, "3/6 gives truncated geometric MLE 3/4=0.75");
        mle.observe(1u, 4u, false, 1u, 64u);
        check(std::fabs(mle.acc_ema - 0.50) < 1e-9, "1/4 gives truncated geometric MLE 1/2=0.50");
    }

    {
        rt::DFlash2AdaptiveController clamped(6u, 2u, 0.25);
        for (int r = 0; r < 6; ++r) clamped.observe(2u, 2u, false, 1u, 64u);
        check(clamped.rounds == 6u && std::fabs(clamped.acc_ema - 1.0) < 1e-9 &&
              clamped.current_k == 6u,
              "budget-clamped rounds still update geometric MLE and promote");
    }

    {
        rt::DFlash2AdaptiveController c6(6u);
        check(c6.ceiling(1u, 64u) == 6u, "K_max(1, 64) == 6");
        check(c6.ceiling(2u, 64u) == 3u, "K_max(2, 64) == 3");
        check(c6.ceiling(3u, 64u) == 3u, "K_max(3, 64) == 3");
        check(c6.ceiling(4u, 64u) == 3u, "K_max(4, 64) == 3");
        for (uint32_t c = 5u; c <= 16u; ++c) {
            check(c6.ceiling(c, 64u) == 2u, "K_max(5..16, 64) == 2");
        }
        for (uint32_t c = 17u; c <= 21u; ++c) {
            check(c6.ceiling(c, 64u) == 2u, "K_max(17..21, 64) == 2");
        }
        for (uint32_t c = 22u; c <= 32u; ++c) {
            check(c6.ceiling(c, 64u) == 0u, "K_max(22..32, 64) == 0 (AR)");
        }
        for (uint32_t c = 1u; c <= 32u; ++c) {
            const uint32_t kmax = c6.ceiling(c, 64u);
            check(kmax == 0u || kmax >= 2u, "K=1 excluded for configured >= 2");
            if (kmax > 0u) {
                check(static_cast<uint64_t>(c) * (static_cast<uint64_t>(kmax) + 1ull) <= 64ull,
                      "c*(K_max+1) <= 64 strictly held");
            }
            for (int pi = 0; pi <= 10; ++pi) {
                const double p = static_cast<double>(pi) / 10.0;
                const uint32_t opt = c6.optimal_k(p, c, 64u);
                check(opt == 0u || (opt >= 2u && opt <= kmax),
                      "optimal_k stays in {0} U [2, K_max]");
                if (opt > 0u) {
                    check(static_cast<uint64_t>(c) * (static_cast<uint64_t>(opt) + 1ull) <= 64ull,
                          "optimal_k never crosses M=64 cliff");
                }
            }
        }
        check(c6.optimal_k(0.20, 1u, 64u) == 0u, "c=1 low p selects AR");
        check(c6.optimal_k(0.60, 1u, 64u) == 4u, "c=1 medium p selects K=4");
        check(c6.optimal_k(0.80, 1u, 64u) == 6u, "c=1 high p selects K=6");
        check(c6.optimal_k(0.75, 4u, 64u) == 3u, "c=4 high p selects K=3");
        check(c6.optimal_k(0.75, 8u, 64u) == 2u, "c=8 high p selects K=2");
        check(c6.optimal_k(0.75, 16u, 64u) == 2u, "c=16 high p selects K=2");
        check(c6.optimal_k(0.95, 22u, 64u) == 0u, "c=22 forces AR even at p=0.95");
    }

    {
        rt::DFlash2AdaptiveController hyst(6u, 4u, 0.25);
        for (int r = 0; r < 12; ++r) {
            hyst.observe(r % 2 == 0 ? 2u : 1u, 4u, false, 1u, 64u);
        }
        const uint32_t settled_k = hyst.current_k;
        const uint64_t sw_before = hyst.switches;
        for (int r = 0; r < 24; ++r) {
            hyst.observe(r % 2 == 0 ? 2u : 1u, 4u, false, 1u, 64u);
        }
        check(hyst.switches == sw_before && hyst.current_k == settled_k &&
              hyst.current_k >= 3u && hyst.current_k <= 5u,
              "hysteresis prevents oscillation under steady medium acceptance");
    }

    {
        rt::DFlash2AdaptiveController staged(3u, 1u, 0.01);
        staged.mle_num_ema = 0.28;
        staged.mle_den_ema = 1.0;
        staged.observe(0u, 3u, false, 1u, 64u);
        check(staged.current_k == 2u, "通常生成が有利なら 4% 未満の差でも中間の幅を経由する");
        staged.observe(0u, 2u, false, 1u, 64u);
        check(staged.current_k == 2u, "通常生成への移行には連続判定が必要");
        staged.observe(0u, 2u, false, 1u, 64u);
        check(staged.current_k == 0u, "幅 3 に固定されず通常生成に移る");
        staged = rt::DFlash2AdaptiveController(6u);
        check(staged.current_k == 4u && !staged.ar_probe_pending && staged.ar_low_streak == 0u &&
              staged.rounds == 0u && staged.mle_den_ema == 0.0 && staged.switches == 0u,
              "新しい要求に推定値やプローブの状態を引き継がない");
    }

    {
        rt::DFlash2AdaptiveController ar_ctrl(6u, 4u, 0.25);
        for (int r = 0; r < 24 && ar_ctrl.current_k != 0u; ++r) {
            const uint32_t k = ar_ctrl.apply_batch_limit(1u, 64u);
            ar_ctrl.observe(0u, k, false, 1u, 64u);
        }
        check(ar_ctrl.current_k == 0u && ar_ctrl.ar_probe_interval == rt::kDFlash2AdaptiveArProbeInitial,
              "sustained zero acceptance drops to dynamic AR (K=0)");
        ar_ctrl.observe(1u, 0u, false, 1u, 64u);
        check(ar_ctrl.ar_probe_countdown == rt::kDFlash2AdaptiveArProbeInitial,
              "不正な観測でプローブを早めない");
        bool saw_probe = false;
        uint32_t probe_width = 0u;
        for (uint32_t r = 0u; r < rt::kDFlash2AdaptiveArProbeInitial + 2u; ++r) {
            const uint32_t k = ar_ctrl.apply_batch_limit(1u, 64u);
            if (k > 0u) {
                saw_probe = true;
                probe_width = k;
                ar_ctrl.observe(0u, k, false, 1u, 64u);
                break;
            }
            ar_ctrl.observe(0u, 0u, false, 1u, 64u);
        }
        check(saw_probe && probe_width == 2u && ar_ctrl.current_k == 0u &&
              ar_ctrl.ar_probe_interval == rt::kDFlash2AdaptiveArProbeInitial * 2u,
              "failed probe keeps AR and doubles probe backoff interval");
        bool recovered = false;
        for (uint32_t r = 0u; r < rt::kDFlash2AdaptiveArProbeMax + 4u; ++r) {
            const uint32_t k = ar_ctrl.apply_batch_limit(1u, 64u);
            if (k > 0u) {
                ar_ctrl.observe(k, k, false, 1u, 64u);
                if (ar_ctrl.current_k >= 2u) {
                    recovered = true;
                    break;
                }
            } else {
                ar_ctrl.observe(0u, 0u, false, 1u, 64u);
            }
        }
        check(recovered && ar_ctrl.ar_probe_interval == rt::kDFlash2AdaptiveArProbeInitial,
              "successful probe exits dynamic AR lock-in and resets probe interval");
    }

    {
        rt::DFlash2AdaptiveController phase(6u, 4u, 0.25);
        for (int r = 0; r < 8; ++r) phase.observe(6u, 6u, false, 1u, 64u);
        const double p_before = phase.acc_ema;
        const double den_before = phase.mle_den_ema;
        phase.on_phase_boundary();
        check(std::fabs(phase.acc_ema - p_before) < 1e-9 &&
              phase.mle_den_ema < den_before * 0.51,
              "phase boundary halves EMA weight while preserving current p_hat");
        phase.observe(0u, 6u, false, 1u, 64u);
        const double p_decayed = phase.acc_ema;
        rt::DFlash2AdaptiveController no_phase(6u, 4u, 0.25);
        for (int r = 0; r < 8; ++r) no_phase.observe(6u, 6u, false, 1u, 64u);
        no_phase.observe(0u, 6u, false, 1u, 64u);
        check(p_decayed < no_phase.acc_ema,
              "phase boundary accelerates adaptation to post-think drop");
        for (int r = 0; r < 64; ++r) phase.on_phase_boundary();
        check(std::isfinite(phase.acc_ema) && phase.acc_ema >= 0.0 && phase.acc_ema <= 1.0,
              "repeated phase boundary calls remain finite and clamped");

        rt::DFlash2AdaptiveController ar_phase(6u, 4u, 0.25);
        for (int r = 0; r < 24 && ar_phase.current_k != 0u; ++r) {
            const uint32_t k = ar_phase.apply_batch_limit(1u, 64u);
            ar_phase.observe(0u, k, false, 1u, 64u);
        }
        check(ar_phase.current_k == 0u, "ar_phase entered AR");
        ar_phase.on_phase_boundary();
        check(ar_phase.apply_batch_limit(1u, 64u) == 2u,
              "phase boundary arms immediate probe when in dynamic AR");
    }

    {
        rt::DFlash2AdaptiveController zero(0u);
        zero.observe(0u, 0u, false, 1u);
        check(zero.current_k == 0u && zero.rounds == 0u, "zero drafts guard");
    }

    return g_failures;
}

static void mixed_tree_preview() {
    namespace runtime = shelf::runtime;
    runtime::Executor target{};
    runtime::dflash2::DFlash2Executor drafter{};
    runtime::dflash2::DFlash2ContextState context{};
    shelf::state::PagedSequenceState sequence{};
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
    std::list<rt::RuntimeRequest> ready(21);
    for (auto& request : ready) {
        request.state = rt::RequestState::Active;
        request.max_new_tokens = 32u;
        request.dflash = std::make_unique<rt::DFlash2RequestSession>();
        request.dflash->ready = true;
    }
    check(rt::dflash2_prefill_auto_ar(ready, 64u), "22 件目の事前充填で自動 AR に移行");
    check(!rt::dflash2_prefill_auto_ar(ready, 0u), "自動予算なし");
    auto& last = ready.back();
    last.waiting_for_token_bitmask = true;
    check(!rt::dflash2_prefill_auto_ar(ready, 64u), "マスク待ちを除外");
    last.waiting_for_token_bitmask = false;
    last.dflash->ready = false;
    check(!rt::dflash2_prefill_auto_ar(ready, 64u), "事前充填中の要求を除外");
    last.dflash->ready = true;
    last.generated_tokens = last.max_new_tokens;
    check(!rt::dflash2_prefill_auto_ar(ready, 64u), "生成完了した要求を除外");

    std::list<rt::RuntimeRequest> ready16(5);
    for (auto& request : ready16) {
        request.state = rt::RequestState::Active;
        request.max_new_tokens = 32u;
        request.dflash = std::make_unique<rt::DFlash2RequestSession>();
        request.dflash->ready = true;
    }
    check(rt::dflash2_prefill_auto_ar(ready16, 16u), "B=16 では 6 件目の事前充填で自動 AR に移行");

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
        check(request.dflash->adaptive_rows == 3u, "c=32 non-budget caps K at 2 (3 rows)");
        total_rows += request.dflash->adaptive_rows;
    }
    check(round == 1u && stats.adaptive_rounds == 1u, "c=32 round recorded");
    check(total_rows <= rt::kDFlash2SpecMaxVerifyRows, "c=32 verify rows fit the cap");

    active.resize(2);
    for (auto* request : active)
        request->dflash->adaptive = rt::DFlash2AdaptiveController(binding.num_drafts);
    rt::DFlash2AdaptiveController single(binding.num_drafts);
    for (int r = 0; r < 40; ++r) {
        const uint32_t batch = rt::select_dflash2_adaptive(active, binding, config, round);
        for (auto* request : active) {
            auto& session = *request->dflash;
            const uint32_t k = session.adaptive_rows - 1u;
            session.adaptive.observe(request == active.front() ? k : 0u, k, false, batch);
        }
        const uint32_t sk = single.apply_batch_limit(1u, 0u);
        single.observe(sk, sk, false, 1u, 0u);
    }
    rt::select_dflash2_adaptive(active, binding, config, round);
    check(active[0]->dflash->adaptive_rows == 4u &&
          (active[1]->dflash->adaptive_rows == 1u || active[1]->dflash->adaptive_rows == 3u),
          "mixed c=2 sessions run independently at K=3 vs AR/probe");
    check(single.current_k == 15u && single.rounds == 40u,
          "single request reaches configured ceiling independently");

    const auto switches = active.front()->dflash->adaptive.switches;
    for (std::size_t i = active.size(); i < live.size(); ++i) active.push_back(&live[i]);
    rt::select_dflash2_adaptive(active, binding, config, round);
    check(active.front()->dflash->adaptive_rows == 3u &&
          active.front()->dflash->adaptive.switches == switches + 1u,
          "new high concurrency cap K=2 applies before verify");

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
    } peer;
    rt::TensorParallelContext tp{};
    rt::Executor executor;
    auto& hooks = executor.config.custom_decode;
    hooks.verify_batch_row_budget = [](uint32_t) noexcept { return 64u; };
    hooks.whole_program_dispatch = [](rt::HostExecutionContext&,
                                      hipStream_t) -> shelf::Result<bool> { return true; };
    check(executor.verify_batch_row_budget() == 64u, "single rank verify budget");
    tp.tp_size = 2u;
    executor.config.tp = &tp;
    executor.tp_barrier = &peer;
    hooks.tp_whole_program_dispatch = [](rt::HostExecutionContext&,
        hipStream_t, size_t*, rt::TpBarrierHook*) -> shelf::Result<bool> { return true; };
    check(executor.verify_batch_row_budget() == 0u, "host transport uses standard verify budget");
    uint32_t storage[4]{};
    peer.view = {storage, storage + 1, storage + 2, storage + 3};
    check(executor.verify_batch_row_budget() == 64u, "peer pair verify budget");
    tp.tp_size = 4u;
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
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(21u, kBudget) == 2u, "budget c=21");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(22u, kBudget) == 1u, "budget c=22");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(32u, kBudget) == 1u, "budget c=32");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(40u, kBudget) == 0u, "budget c=40");

    for (uint32_t c : {33u, 64u, 65u, UINT32_MAX})
        check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(c, kBudget) == 0u, "saturated budget");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(0u, kBudget) == UINT32_MAX, "empty batch");
    check(rt::DFlash2AdaptiveController::verify_budget_draft_cap(64u, 0u) == UINT32_MAX, "disabled budget");

    rt::DFlash2AdaptiveController ctrl(6u, 2u);
    check(ctrl.apply_batch_limit(16u, kBudget) == 2u, "c=16 caps initial K to 2 (48 rows <= 64)");
    for (int r = 0; r < 6; ++r) ctrl.observe(2u, 2u, false, 16u, kBudget);
    check(ctrl.current_k == 2u, "c=16 does not exceed K_max(16)=2");
    for (int r = 0; r < 6; ++r) ctrl.observe(ctrl.current_k, ctrl.current_k, false, 4u, kBudget);
    check(ctrl.current_k == 3u, "concurrency drop to c=4 recovers to K_max(4)=3");
    for (int r = 0; r < 6; ++r) ctrl.observe(ctrl.current_k, ctrl.current_k, false, 1u, kBudget);
    check(ctrl.current_k == 6u, "concurrency drop to c=1 recovers to K_max(1)=6");
    check(ctrl.apply_batch_limit(22u, kBudget) == 0u && ctrl.current_k == 6u,
          "over-budget concurrency c=22 returns 0 drafts without clobbering current_k");

    rt::DFlash2BatcherBinding binding;
    binding.num_drafts = 6u;
    rt::ContinuousBatcherConfig config;
    config.page_tokens = 16u;
    uint64_t round = 0u;
    for (uint32_t c : {1u, 2u, 4u, 8u, 12u, 16u, 21u, 22u, 24u, 32u, 33u, 64u, 65u}) {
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
        rt::select_dflash2_adaptive(active, binding, config, round, kBudget, false);
        uint32_t total_rows = 0u;
        uint32_t overflow = 0u;
        uint32_t speculating = 0u;
        for (const auto& req : reqs) {
            total_rows += req.dflash->adaptive_rows;
            if (req.dflash->adaptive_rows == 0u) ++overflow;
            if (req.dflash->adaptive_rows > 1u) ++speculating;
            if (c == 4u) {
                check(req.dflash->adaptive_rows == 4u, "explicit B=64 c=4 selects K=3 (16 rows)");
            } else if (c == 8u || c == 16u || c == 21u) {
                check(req.dflash->adaptive_rows == 3u, "explicit B=64 c=8/16/21 selects K=2");
            }
        }
        if (c == 33u) {
            check(speculating > 0u && total_rows + overflow <= kBudget,
                  "c=33 explicit budget concentrates remaining budget instead of dropping all to AR");
        }
        if (c >= 64u) check(total_rows == 32u, "saturated budget keeps admitted anchors only");
        check(total_rows <= kBudget, "total verify rows stay within 64-row megakernel budget");
    }

    for (uint32_t c = 1u; c <= 32u; ++c) {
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
        rt::select_dflash2_adaptive(active, binding, config, round, kBudget, true);
        uint32_t total_rows = 0u;
        uint32_t speculating = 0u;
        for (const auto& req : reqs) {
            total_rows += req.dflash->adaptive_rows;
            if (req.dflash->adaptive_rows > 1u) ++speculating;
        }
        if (c <= 21u) {
            check(speculating == c && total_rows <= kBudget,
                  "auto B=64 c<=21 speculates within M<=64");
        } else {
            check(speculating == 0u && total_rows == c,
                  "auto B=64 c>=22 falls back cleanly to AR");
        }
        if (c == 22u) {
            reqs.back().dflash.reset();
            reqs.back().pending_decode_token = 42;
            rt::select_dflash2_adaptive(active, binding, config, round, kBudget, true);
            check(std::all_of(active.begin(), active.end() - 1, [](const auto* r) {
                      return r->dflash->adaptive_rows == 1u;
                  }), "ordinary decode requests count toward the B=64 AR threshold");
            active.pop_back();
            rt::select_dflash2_adaptive(active, binding, config, round, kBudget, true);
            check(std::all_of(active.begin(), active.end(), [](const auto* r) {
                      return r->dflash->adaptive_rows == 3u;
                  }), "the same sessions resume K=2 drafting when concurrency returns to 21");
        }
    }
    {
        bool active = false;
        uint32_t low = 0u;
        check(!rt::dflash2_auto_ar_hysteresis_update(8u, 24u, active, low) && !active,
              "hysteresis stays off at c=8 for B=24");
        check(rt::dflash2_auto_ar_hysteresis_update(9u, 24u, active, low) && active,
              "hysteresis enters auto-AR at c=9 for B=24");
        check(rt::dflash2_auto_ar_hysteresis_update(8u, 24u, active, low) && active && low == 0u,
              "hysteresis holds auto-AR when c drops to 8");
        check(rt::dflash2_auto_ar_hysteresis_update(2u, 24u, active, low) && active && low == 0u,
              "hysteresis holds auto-AR at c=2 above exit threshold 1");
        check(rt::dflash2_auto_ar_hysteresis_update(1u, 24u, active, low) && active && low == 1u,
              "hysteresis requires 16 consecutive rounds at c<=1");
        check(rt::dflash2_auto_ar_hysteresis_update(4u, 24u, active, low) && active && low == 0u,
              "hysteresis resets low streak on concurrency spike");
        for (uint32_t r = 1u; r <= 15u; ++r) {
            check(rt::dflash2_auto_ar_hysteresis_update(1u, 24u, active, low) && active && low == r,
                  "hysteresis holds during low streak before 16 rounds");
        }
        check(!rt::dflash2_auto_ar_hysteresis_update(1u, 24u, active, low) && !active && low == 0u,
              "hysteresis exits auto-AR after 16 consecutive low rounds");
        check(rt::dflash2_auto_ar_hysteresis_update(9u, 24u, active, low) && active,
              "hysteresis re-enters auto-AR at c=9");
        check(!rt::dflash2_auto_ar_hysteresis_update(0u, 24u, active, low) && !active && low == 0u,
              "hysteresis resets immediately when batch drains to 0");
        check(!rt::dflash2_auto_ar_hysteresis_update(16u, 0u, active, low) && !active,
              "hysteresis disabled when budget is zero");

        std::list<rt::RuntimeRequest> queued(10);
        for (auto& q : queued) {
            q.state = rt::RequestState::Active;
            q.max_new_tokens = 32u;
            q.dflash = std::make_unique<rt::DFlash2RequestSession>();
            q.dflash->ready = false;
        }
        check(rt::dflash2_batch_auto_ar_active(queued, 24u),
              "batch auto-AR counts pending prefill requests");
        check(!rt::dflash2_batch_auto_ar_active(queued, 36u),
              "batch auto-AR stays off when count fits budget");
        queued.front().structured_dflash = true;
        check(!rt::dflash2_batch_auto_ar_active(queued, 27u),
              "batch auto-AR skips structured_dflash requests");
        queued.front().structured_dflash = false;
        queued.front().finish_reason = rt::FinishReason::Eos;
        check(!rt::dflash2_batch_auto_ar_active(queued, 27u),
              "batch auto-AR skips finished requests");

        bool active32 = false;
        uint32_t low32 = 0u;
        check(!rt::dflash2_auto_ar_hysteresis_update(10u, 32u, active32, low32) && !active32,
              "B=32 hysteresis stays off at c=10");
        check(rt::dflash2_auto_ar_hysteresis_update(11u, 32u, active32, low32) && active32,
              "B=32 hysteresis enters auto-AR at c=11");
        check(rt::dflash2_auto_ar_hysteresis_update(2u, 32u, active32, low32) && active32 && low32 == 0u,
              "B=32 hysteresis holds auto-AR at c=2");
        for (uint32_t r = 1u; r <= 15u; ++r) {
            check(rt::dflash2_auto_ar_hysteresis_update(1u, 32u, active32, low32) && active32 && low32 == r,
                  "B=32 hysteresis holds before 16 low rounds");
        }
        check(!rt::dflash2_auto_ar_hysteresis_update(1u, 32u, active32, low32) && !active32 && low32 == 0u,
              "B=32 hysteresis exits auto-AR after 16 low rounds");

        rt::DFlash2AdaptiveController fast_ctrl(7u);
        rt::DFlash2AdaptiveCostProfile fast_profile{
            7u,
            7u,
            5u,
            3u,
            {
                {1.0, 3.05, 4.10, 0.04},
                {2.0, 3.50, 4.30, 0.06},
                {4.0, 4.01, 4.80, 0.22},
                {8.0, 4.90, 5.10, 0.48},
                {16.0, 6.55, 6.10, 0.85},
            },
        };
        fast_ctrl.set_cost_profile(fast_profile);
        check(fast_ctrl.current_k == 7u, "custom profile sets initial_k=7");
        check(fast_ctrl.optimal_k(0.62, 1u, 48u) == 7u, "custom profile keeps K=7 at c=1");
        check(fast_ctrl.ceiling(2u, 48u) == 7u, "custom profile allows K=7 at c=2");
        check(fast_ctrl.ceiling(4u, 48u) == 5u, "custom profile caps K=5 at c=4");
        check(fast_ctrl.ceiling(8u, 48u) == 3u, "custom profile caps K=3 at c=8");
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
