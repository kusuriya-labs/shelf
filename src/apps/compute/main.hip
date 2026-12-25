#include <shelf/inference/state/qsa_state_pool.h>
#include "arena_budget.h"
#include "compute_cli.h"
#include "serve_host_memory.h"
#include "single_request.h"
#include "stdio_server.h"

#include <shelf/engine/compute_session.h>
#include <shelf/engine/legacy_graph_model_runner.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/scheduler/batch_scheduler.h>
#include <shelf/io/token_ids.h>
#include <shelf/models/model_policy.h>
#include <charconv>
#include <string_view>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/dflash2/dflash2_footprint.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/memory_plan.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shelf::hy4 {
int compute(int argc, char** argv);
}
namespace shelf::mistral5 {
int compute(int argc, char** argv);
}
namespace shelf::inkling2 {
int compute(int argc, char** argv);
}

namespace {

bool parse_positive_size(std::string_view arg, std::size_t& out) {
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), out);
    return parsed.ec == std::errc{} && parsed.ptr == arg.data() + arg.size() && out > 0u;
}

int run_registered_single_runner(int argc, char** argv) {
    const bool help_all = argc == 2 && std::string_view(argv[1]) == "--help-all";
    const bool help = argc == 2 && (std::string_view(argv[1]) == "--help" || help_all);
    if (help || argc != 5) {
        std::fprintf(help ? stdout : stderr,
                     "usage: shelf-compute inkling2 MODEL_DIR INPUT_IDS_FILE NEW_TOKENS ARENA_MIB\n");
        if (help_all) {
            std::fprintf(stdout, "Positional arguments are identical in all help tiers.\n");
        }
        return help ? 0 : 2;
    }
    constexpr std::size_t kMib = 1024u * 1024u;
    std::size_t count = 0u;
    std::size_t capacity_mib = 0u;
    if (!parse_positive_size(argv[3], count) ||
        !parse_positive_size(argv[4], capacity_mib) ||
        capacity_mib > SIZE_MAX / kMib) {
        std::fprintf(stderr, "inkling2: invalid generation length or arena size\n");
        return 2;
    }
    const auto ids = shelf::io::read_input_ids(argv[2]);
    if (ids.empty() ||
        std::any_of(ids.begin(), ids.end(), [](std::int32_t x) { return x < 0; })) {
        std::fprintf(stderr, "inkling2: invalid prompt or context length\n");
        return 1;
    }
    auto& registry = shelf::engine::ModelRegistry::instance();
    const auto reg_st = shelf::engine::register_all_runners(registry);
    if (!reg_st.ok()) {
        std::fprintf(stderr, "%s\n", reg_st.message().c_str());
        return 1;
    }
    shelf::engine::RunnerOpenConfig cfg{};
    cfg.model_dir = argv[1];
    cfg.devices = {0};
    cfg.max_seq_len = static_cast<std::uint32_t>(ids.size() + count - 1u);
    cfg.max_concurrent_requests = 1u;
    cfg.arena_bytes = capacity_mib * kMib;
    cfg.enable_prefix_cache = false;
    auto runner_res = registry.create_for_model_dir(cfg.model_dir, cfg);
    if (!runner_res.ok()) {
        std::fprintf(stderr, "%s\n", runner_res.status().message().c_str());
        return 1;
    }
    auto runner = runner_res.release();
    shelf::engine::scheduler::BatchSchedulerConfig sched_cfg{};
    sched_cfg.max_concurrent_requests = 1u;
    sched_cfg.max_seq_len = static_cast<std::uint32_t>(ids.size() + count);
    sched_cfg.enable_prefix_cache = false;
    auto sched_res = shelf::engine::scheduler::BatchScheduler::create(*runner, sched_cfg);
    if (!sched_res.ok()) {
        (void)runner->shutdown();
        std::fprintf(stderr, "%s\n", sched_res.status().message().c_str());
        return 1;
    }
    auto sched = sched_res.release();
    shelf::engine::scheduler::BatchRequest req{};
    req.prompt_tokens.assign(ids.begin(), ids.end());
    req.max_new_tokens = static_cast<std::uint32_t>(count);
    auto admit_res = sched->admit(std::move(req));
    if (!admit_res.ok()) {
        (void)sched->shutdown();
        (void)runner->shutdown();
        std::fprintf(stderr, "%s\n", admit_res.status().message().c_str());
        return 1;
    }
    std::vector<std::uint32_t> generated;
    generated.reserve(count);
    while (sched->has_pending()) {
        auto step_res = sched->step();
        if (!step_res.ok()) {
            (void)sched->shutdown();
            (void)runner->shutdown();
            std::fprintf(stderr, "%s\n", step_res.status().message().c_str());
            return 1;
        }
        for (const auto& ev : step_res.value().events) {
            if (ev.token >= 0) {
                generated.push_back(static_cast<std::uint32_t>(ev.token));
            }
        }
    }
    (void)sched->shutdown();
    const auto closed = runner->shutdown();
    if (!closed.ok()) {
        std::fprintf(stderr, "%s\n", closed.message().c_str());
        return 1;
    }
    std::printf("GENERATED_IDS=");
    for (std::size_t i = 0u; i < generated.size(); ++i) {
        std::printf("%s%u", i ? "," : "", generated[i]);
    }
    std::printf("\nGENERATED_TOKENS=%zu\n", generated.size());
    return 0;
}

}

int main(int argc, char** argv) {
    const auto qsa_dtype = shelf::state::resolve_qsa_index_dtype();
    if (!qsa_dtype.ok()) {
        std::fprintf(stderr, "%s\n", qsa_dtype.status().message().c_str());
        return 2;
    }
    if (argc > 1 && std::string_view(argv[1]) == "hy4") return shelf::hy4::compute(argc - 1, argv + 1);
    if (argc > 1 && std::string_view(argv[1]) == "mistral5") return shelf::mistral5::compute(argc - 1, argv + 1);
    if (argc > 1 && std::string_view(argv[1]) == "inkling2") {
        if (argc > 2 &&
            (std::string_view(argv[2]) == "--meta-batch" ||
             std::string_view(argv[2]) == "serve")) {
            return shelf::inkling2::compute(argc - 1, argv + 1);
        }
        return run_registered_single_runner(argc - 1, argv + 1);
    }
    shelf::app::ComputeOptions opt;
    const int parse_rc = shelf::app::parse_compute_options(argc, argv, opt);
    if (parse_rc == shelf::app::kComputeParseHelp) {
        return 0;
    }
    if (parse_rc != shelf::app::kComputeParseOk) return parse_rc;
    const int resolve_rc = shelf::app::resolve_compute_parallel_options(opt);
    if (resolve_rc != shelf::app::kComputeParseOk) return resolve_rc;
    const int validate_rc = shelf::app::validate_compute_options(opt);
    if (validate_rc != shelf::app::kComputeParseOk) return validate_rc;
    if (opt.resolve_parallel_only) {
        std::printf("{\"tensor_parallel\":%lu}\n", opt.tp);
        return 0;
    }
    if (opt.parallel_auto) {
        fprintf(stderr, "AUTO_PARALLEL: devices=%zu tp=%lu\n", opt.devices.size(), opt.tp);
    }
    shelf::core::set_process_runtime_tuning(opt.tuning);

    if (opt.serve_stdio && !shelf::app::configure_serve_host_memory()) {
        std::perror("ROCr host memory configuration");
        return 1;
    }

    shelf::models::ModelRuntimeRequest requested;
    shelf::models::ResolvedModelOptions resolved;
    std::string resolve_error;
    if (shelf::app::resolve_compute_default_options(opt, requested, resolved, &resolve_error) !=
        shelf::app::kComputeParseOk) {
        fprintf(stderr, "%s\n", resolve_error.c_str());
        return 1;
    }

    shelf::engine::ComputeConfig config;
    config.model_dir = opt.model_dir;
    config.requested = requested;
    config.resolved = resolved;
    config.resolved_ready = true;
    config.dflash2_model_dir = shelf::app::compute_dflash_enabled(opt)
        ? opt.dflash2_model_dir : std::string();
    config.enable_vision = shelf::app::compute_vision_enabled(opt);
    config.vision_cpu = config.enable_vision && shelf::app::compute_vision_cpu_enabled(opt);
    config.mtp = opt.mtp;
    config.mtp_auto = opt.mtp_auto;
    config.mtp_serve = opt.serve_stdio;
    config.sampled_ids_only =
        opt.serve_stdio || (opt.tp > 1 && opt.dump_logits_path.empty());
    config.require_exact_logits = !opt.dump_logits_path.empty();
    config.mtp_drafts = resolved.mtp_drafts;
    config.mtp_drafts_explicit = opt.mtp_drafts_explicit && !opt.mtp_drafts_zero;
    config.mtp_window = 4096u;
    config.mtp_sink = 64u;
    config.spec_verify_budget = static_cast<uint32_t>(opt.spec_verify_budget);
    config.spec_budget_policy = opt.spec_budget_policy;
    config.ngram.enabled = shelf::app::compute_ngram_enabled(opt);
    config.ngram.num_drafts = 15u;
    config.ngram.min_match = 0u;
    config.ngram.max_match = 32u;
    config.ngram.stats = true;
    config.max_seq_len = static_cast<uint32_t>(opt.max_seq_len);
    config.max_seq_len_auto = opt.max_seq_len_auto && !resolved.fixed_auto_context;
    config.max_seq_len_requested_auto = opt.max_seq_len_auto;
    config.max_concurrent_requests = static_cast<uint32_t>(opt.max_concurrent_requests);
    config.prefill_decode_interval = static_cast<uint32_t>(opt.prefill_decode_interval);
    if (opt.arena_gib_auto) {
        config.arena_mode = shelf::engine::ArenaBudgetMode::Auto;
        config.arena_bytes = 0u;
    } else {
        config.arena_mode = opt.arena_gib < 0.0
            ? shelf::engine::ArenaBudgetMode::TotalMinus
            : shelf::engine::ArenaBudgetMode::Fixed;
        if (!shelf::app::arena_budget_bytes(opt.arena_gib, config.arena_bytes)) {
            fprintf(stderr, "bad --arena-gib: adjusted capacity is invalid\n");
            return 1;
        }
    }
    config.page_tokens = static_cast<uint32_t>(opt.page_tokens);
    config.devices = opt.devices;
    config.tp = static_cast<uint32_t>(opt.tp);
    config.private_target_weights = resolved.private_target_weights;
    config.private_target_lm_head = resolved.private_target_lm_head;
    if (shelf::kernel::parse_rotg4_kv_cache_format(
            opt.kv_cache_dtype, config.rotg4_kv_format)) {
        config.kv_cache_dtype = shelf::kernel::KVCacheDType::ROTG4;
    } else {
        config.kv_cache_dtype = opt.kv_cache_dtype == "fp8"
            ? shelf::kernel::KVCacheDType::FP8_E4M3
            : shelf::kernel::KVCacheDType::BF16;
    }
    config.kv_cache_dtype_auto = opt.kv_cache_dtype_auto;
    config.verify_weights = false;
    config.tp_combine_f32 = 0u;
    config.prefix_cache = opt.prefix_cache_enabled != 0;
    config.prefix_cache_checkpoints =
        static_cast<uint32_t>(opt.prefix_cache_max_entries);
    config.prefix_cache_strategy = shelf::runtime::PrefixCacheStrategy::Radix;
    config.prefix_cache_policy = opt.prefix_cache_policy;
    config.prefix_cache_slot_count = 0u;
    config.prefix_cache_save_interval =
        static_cast<uint32_t>(opt.prefix_cache_save_interval);
    config.kv_tier_dir = opt.kv_tier_dir;
    config.kv_tier_l2_bytes = 1024ull * 1024ull * 1024ull;
    config.kv_tier_l3_bytes = 8192ull * 1024ull * 1024ull;
    config.kv_vram_tokens = static_cast<uint32_t>(opt.kv_vram_tokens);
    config.kv_vram_sink_tokens = shelf::state::kDefaultVramSinkTokens;
    config.kv_l2_cache = opt.kv_l2_cache_set
        ? opt.kv_l2_cache
        : shelf::state::default_kv_l2_cache_config();
    config.working_set_reserve_bytes =
        static_cast<std::size_t>(opt.working_set_reserve_gib) * 1024ull * 1024ull * 1024ull;
    unsigned long sidecar_reserve_mb = opt.sidecar_vram_reserve_mb;
    if (sidecar_reserve_mb == 0u) {
        if (const char* env = std::getenv("SHELF_SIDECAR_VRAM_RESERVE_MB")) {
            const unsigned long parsed = std::strtoul(env, nullptr, 10);
            if (parsed > 0u) sidecar_reserve_mb = parsed;
        }
    }
    config.sidecar_vram_reserve_bytes =
        static_cast<std::size_t>(sidecar_reserve_mb) * 1024ull * 1024ull;
    config.ja_langmix_guard = opt.ja_langmix_guard;
    config.logit_bias_file = opt.logit_bias_file;
    if (resolved.has_rope_profile) config.rope_profile = resolved.rope_profile;
    if (resolved.has_rope_profile) {
        const auto& rope_profile = resolved.rope_profile;
        fprintf(stderr, "ROPE profile: type=%s factor=%g theta=%g rotary_dim=%u "
                        "original_max_position_embeddings=%u attention_factor=%.9f "
                        "beta_fast=%g beta_slow=%g truncate=%d source=%s\n",
                rope_profile.type == shelf::runtime::EffectiveRopeProfile::Type::Yarn
                    ? "yarn"
                    : (rope_profile.type == shelf::runtime::EffectiveRopeProfile::Type::NtkAlpha
                           ? "ntk_alpha"
                           : "default"),
                rope_profile.factor, rope_profile.theta, rope_profile.rotary_dim,
                rope_profile.original_max_position_embeddings,
                rope_profile.attention_factor, rope_profile.beta_fast,
                rope_profile.beta_slow, rope_profile.truncate ? 1 : 0,
                rope_profile.from_cli ? "cli" : "config");
    }
    ::shelf::runtime::DFlash2Config dflash_config;
    if (shelf::app::compute_dflash_enabled(opt)) {
        auto dflash_config_result =
            ::shelf::runtime::read_dflash2_config(opt.dflash2_model_dir);
        if (!dflash_config_result.ok()) {
            fprintf(stderr, "dflash2 config read failed: %s\n",
                    dflash_config_result.status().message().c_str());
            return 1;
        }
        dflash_config = dflash_config_result.release();
        if (!shelf::runtime::dflash2_prefill_rows(
                dflash_config, config.tp, nullptr, config.dflash2_prefill_rows)) {
            fprintf(stderr, "invalid dflash2 prefill rows\n");
            return 2;
        }
        if (config.dflash2_prefill_rows == 0u) {
            fprintf(stderr, "DFLASH2 prefill feature rows: legacy\n");
        } else {
            fprintf(stderr, "DFLASH2 prefill feature rows: %u\n",
                    config.dflash2_prefill_rows);
        }
        fprintf(stderr, "DFLASH2 rope: type=default theta=%g source=checkpoint\n",
                dflash_config.rope_theta);
        if (opt.dflash2_drafts > dflash_config.max_draft_tokens()) {
            if (!opt.dflash2_drafts_explicit) {
                opt.dflash2_drafts = static_cast<unsigned long>(dflash_config.max_draft_tokens());
                resolved.dflash2_drafts = static_cast<uint32_t>(opt.dflash2_drafts);
            } else {
                fprintf(stderr, "--dflash2-drafts %lu exceeds block_size-1 %zu\n", opt.dflash2_drafts,
                        dflash_config.max_draft_tokens());
                return 2;
            }
        }
        if (opt.serve_stdio && config.prefix_cache &&
            config.prefix_cache_strategy == shelf::runtime::PrefixCacheStrategy::Radix &&
            config.max_seq_len > dflash_config.sliding_window) {
            dflash_config.prefix_tail_rows = std::min<std::size_t>(
                config.page_tokens - 1u, config.max_seq_len - dflash_config.sliding_window);
        }
        if (dflash_config.context_ring_bytes() > UINT32_MAX) {
            fprintf(stderr, "dflash2 ring exceeds checkpoint size limit\n");
            return 2;
        }
        config.prefix_cache_spec_ring_bytes =
            static_cast<uint32_t>(dflash_config.context_ring_bytes());
        config.draft_bytes = shelf::app::safetensors_dir_bytes(opt.dflash2_model_dir);
        config.draft_config = dflash_config;
        config.draft_config_ready = true;
        config.dflash2_drafts = resolved.dflash2_drafts;
        config.dflash2_tree = opt.dflash2_tree && !opt.serve_stdio;
        config.dflash2_tree_budget = static_cast<uint32_t>(opt.dflash2_tree_budget);
        config.dflash2_tree_budget_auto = opt.dflash2_tree_budget_auto;
        config.dflash2_tree_extra = opt.serve_stdio ? 0u
            : static_cast<uint32_t>(opt.dflash2_tree_budget > config.dflash2_drafts + 1u
                                        ? opt.dflash2_tree_budget - config.dflash2_drafts - 1u
                                        : 0u);
        config.dflash2_max_sessions = static_cast<uint32_t>(opt.dflash2_max_sessions);
    }

    std::vector<int32_t> prompt_ids;
    if (opt.serve_stdio) {
        config.max_num_batched_tokens = static_cast<uint32_t>(opt.max_num_batched_tokens);
        if (opt.prefill_chunk_set) {
            const uint32_t chunk = static_cast<uint32_t>(opt.prefill_chunk);
            if (config.max_num_batched_tokens > chunk) {
                config.max_num_batched_tokens = chunk;
            }
        }
        if (config.max_num_batched_tokens < config.max_concurrent_requests) {
            config.max_num_batched_tokens = config.max_concurrent_requests;
        }
        if (config.mtp) {
            const uint32_t verify_rows = config.mtp_drafts + 1u;
            const uint32_t batch_rows = std::max(config.max_concurrent_requests * verify_rows,
                                                 config.mtp_verify_extra_drafts() + 1u);
            if (config.max_num_batched_tokens < batch_rows) {
                config.max_num_batched_tokens = batch_rows;
            }
            config.max_scheduled_output_rows = batch_rows;
        } else if (opt.ngram && !shelf::app::compute_dflash_enabled(opt)) {
            const uint32_t batch_rows = std::max(config.max_concurrent_requests,
                shelf::runtime::standalone_ngram_max_rows(
                    config.max_concurrent_requests, 15u));
            if (config.max_num_batched_tokens < batch_rows) {
                config.max_num_batched_tokens = batch_rows;
            }
            config.max_scheduled_output_rows = batch_rows;
        }
        if (shelf::app::compute_dflash_enabled(opt)) {
            const uint32_t batch_rows = shelf::runtime::dflash2_batch_max_rows(
                dflash_config.block_size, config.dflash2_drafts, config.dflash2_sessions(),
                config.max_concurrent_requests, config.dflash2_tree_budget, config.hybrid_copy_drafts());
            if (config.max_num_batched_tokens < batch_rows) {
                config.max_num_batched_tokens = batch_rows;
            }
            if (config.max_scheduled_output_rows < batch_rows) {
                config.max_scheduled_output_rows = batch_rows;
            }
            config.target_hidden_tap_count =
                static_cast<uint32_t>(dflash_config.num_target_layer_ids);
            for (std::size_t t = 0; t < dflash_config.num_target_layer_ids; ++t) {
                config.target_hidden_taps[t] =
                    static_cast<uint32_t>(dflash_config.target_layer_ids[t]);
            }
        }
    } else {
        if (!opt.input_ids_file.empty()) {
            prompt_ids = shelf::app::read_input_ids(opt.input_ids_file);
            if (prompt_ids.empty()) {
                fprintf(stderr, "no prompt ids read from %s\n", opt.input_ids_file.c_str());
                return 1;
            }
        } else {
            prompt_ids = {248041, 77091};
        }
        if (prompt_ids.size() > opt.max_seq_len ||
            opt.max_new_tokens > opt.max_seq_len - prompt_ids.size()) {
            fprintf(stderr, "prompt + generation exceeds max_seq_len %lu\n", opt.max_seq_len);
            return 2;
        }
        if (shelf::app::compute_dflash_enabled(opt)) {
            const unsigned long dflash_rows =
                std::max({static_cast<unsigned long>(dflash_config.block_size),
                          opt.dflash2_tree_budget, static_cast<unsigned long>(config.hybrid_copy_drafts()) + 1ul});
            unsigned long dflash_tokens =
                std::max<unsigned long>(prompt_ids.size(), dflash_rows);
            dflash_tokens = std::min<unsigned long>(dflash_tokens, 2048UL);
            config.max_num_batched_tokens = static_cast<uint32_t>(dflash_tokens);
            config.max_scheduled_output_rows = static_cast<uint32_t>(dflash_rows);
            config.target_hidden_tap_count =
                static_cast<uint32_t>(dflash_config.num_target_layer_ids);
            for (std::size_t t = 0; t < dflash_config.num_target_layer_ids; ++t) {
                config.target_hidden_taps[t] =
                    static_cast<uint32_t>(dflash_config.target_layer_ids[t]);
            }
        } else {
            const unsigned long chunk = std::max<unsigned long>(opt.prefill_chunk, 16UL);
            unsigned long rows =
                std::min<unsigned long>(prompt_ids.size() + 1UL, chunk);
            rows = std::max<unsigned long>(rows, 16UL);
            if (opt.mtp) {
                rows = std::max<unsigned long>(
                    rows,
                    static_cast<unsigned long>(std::max(config.mtp_drafts, config.mtp_verify_extra_drafts())) + 1UL);
            } else if (opt.ngram) {
                rows = std::max<unsigned long>(rows, 16UL);
            }
            config.max_num_batched_tokens = static_cast<uint32_t>(rows);
            config.max_scheduled_output_rows = opt.mtp
                ? std::max(config.mtp_drafts, config.mtp_verify_extra_drafts()) + 1u
                : (opt.ngram ? 16u : 0u);
        }
    }

    if (!opt.hidden_taps.empty()) {
        config.target_hidden_tap_count = 0;
        std::size_t pos = 0;
        while (pos <= opt.hidden_taps.size()) {
            const std::size_t comma = opt.hidden_taps.find(',', pos);
            const std::string tok = opt.hidden_taps.substr(
                pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!tok.empty()) {
                if (config.target_hidden_tap_count >= shelf::runtime::kMaxTargetHiddenTaps) {
                    fprintf(stderr, "--hidden-taps exceeds %u entries\n",
                            shelf::runtime::kMaxTargetHiddenTaps);
                    return 2;
                }
                char* end = nullptr;
                const unsigned long v = std::strtoul(tok.c_str(), &end, 10);
                if (end == tok.c_str() || *end != '\0') {
                    fprintf(stderr, "bad --hidden-taps entry: %s\n", tok.c_str());
                    return 2;
                }
                config.target_hidden_taps[config.target_hidden_tap_count++] =
                    static_cast<uint32_t>(v);
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }

    auto runtime_result = shelf::engine::ComputeSession::create(config);
    if (!runtime_result.ok()) {
        fprintf(stderr, "runtime create failed: %s\n",
                runtime_result.status().message().c_str());
        return 1;
    }
    std::unique_ptr<shelf::engine::ComputeSession> runtime = runtime_result.release();

    if (config.prefix_cache && !runtime->prefix_cache_active()) {
        fprintf(opt.serve_stdio ? stderr : stdout,
                "warning: prefix cache unavailable, continuing without prefix cache: %s\n",
                runtime->prefix_cache_error().c_str());
    }

    shelf::app::DFlashServeContext dflash_serve;
    if (shelf::app::compute_dflash_enabled(opt)) {
        dflash_serve.enabled = true;
        dflash_serve.config = dflash_config;
        dflash_serve.model_dir = opt.dflash2_model_dir;
        dflash_serve.drafts = config.dflash2_drafts;
        dflash_serve.adaptive = opt.dflash2_adaptive;
    }
    dflash_serve.spec_verify_budget = config.spec_verify_budget;
    dflash_serve.spec_budget_policy = config.spec_budget_policy;

    if (opt.serve_stdio) {
        return shelf::app::run_serve_stdio(*runtime, dflash_serve);
    }
    if (opt.max_seq_len_auto &&
        prompt_ids.size() + opt.max_new_tokens > runtime->config().max_seq_len) {
        fprintf(stderr, "prompt + generation exceeds fitted max_seq_len %u\n",
                runtime->config().max_seq_len);
        (void)runtime->shutdown();
        return shelf::app::kComputeParseError;
    }
    printf("DECODE_BACKEND=%s\n",
           shelf::runtime::decode_backend_name(
               runtime->config().decode_backend));
    if (opt.mtp) {
        return shelf::app::run_mtp_shot(*runtime, prompt_ids, opt.max_new_tokens,
                                        runtime->config().mtp_drafts,
                                        1, opt.kv_cache_dtype, opt.sampling);
    }
    if (shelf::app::compute_dflash_enabled(opt)) {
        return shelf::app::run_dflash2_shot(*runtime, prompt_ids, opt.max_new_tokens, dflash_config,
                                opt.dflash2_model_dir, runtime->config().dflash2_drafts,
                                1, opt.dflash2_adaptive,
                                opt.dflash2_tree && opt.dflash2_tree_budget != runtime->config().dflash2_drafts + 1,
                                opt.dflash2_tree_budget > runtime->config().dflash2_drafts + 1
                                    ? opt.dflash2_tree_budget - runtime->config().dflash2_drafts - 1
                                    : 0u,
                                opt.dflash2_tree_budget, opt.kv_cache_dtype, opt.sampling);
    }
    return shelf::app::run_single_shot(*runtime, prompt_ids, opt.max_new_tokens,
                                    opt.sampling, opt.kv_cache_dtype,
                                    opt.dump_logits_path);
}
