#include <shelf/engine/compute_session.h>

#include "compute_session_impl.h"

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/size_format.h>
#include <shelf/inference/execution/gemm_lt.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_descriptor.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/private_target_weights.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/models/tp_group.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/dflash2/dflash2_footprint.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/runtime/local_runtime_prepare.h>
#include <shelf/runtime/memory_plan.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/gdn_state_layout.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/spec/spec_decode.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <utility>

namespace shelf {
namespace engine {

namespace {

constexpr std::size_t kAutoWorkspaceMinimumBytes = 128ull * 1024ull * 1024ull;

uint32_t ceil_div(uint32_t a, uint32_t b) {
    return a / b + (a % b != 0u);
}

bool can_shrink_context(const ComputeConfig& config) {
    return config.max_seq_len_auto &&
           (config.kv_cache_dtype != kernel::KVCacheDType::ROTG4 || config.kv_vram_tokens == 0u);
}

Status fit_auto_context(ComputeConfig& config, uint32_t usable_tokens) {
    if (!can_shrink_context(config)) return Status::make_ok();
    const uint32_t fitted = runtime::resolve_auto_max_seq_len(
        config.max_seq_len, usable_tokens, config.page_tokens);
    if (fitted == 0u) {
        return Status::insufficient_memory(
            "arena budget cannot hold a valid sequence for --max-seq-len auto",
            __FILE__, __LINE__);
    }
    if (fitted < config.max_seq_len) {
        fprintf(stderr, "AUTO_MAX_SEQ_LEN: %u -> %u (usable_kv_tokens=%u)\n",
                config.max_seq_len, fitted, usable_tokens);
        config.max_seq_len = fitted;
        config.resolved.max_seq_len = fitted;
    }
    return Status::make_ok();
}

using MemoryPlan = runtime::MemoryPlanReport;

void print_host_memory(const std::vector<std::size_t>& embeddings,
                       std::size_t ple_bytes, std::size_t offload_bytes,
                       std::size_t prefix_bytes, std::size_t kv_host_bytes = 0u,
                       const char* scope = "", const char* unit = "rank") {
    std::size_t total = prefix_bytes + ple_bytes + offload_bytes + kv_host_bytes;
    for (std::size_t bytes : embeddings) total += bytes;
    if (total == 0u) return;
    fprintf(stderr, "MEMORY_PLAN host memory%s\n", scope);
    if (embeddings.size() <= 1u) {
        const std::size_t embedding = embeddings.empty() ? 0u : embeddings[0];
        fprintf(stderr, "  embedding (pinned)   %s\n",
                gpu::format_gib(embedding).c_str());
    } else {
        for (std::size_t index = 0; index < embeddings.size(); ++index) {
            fprintf(stderr, "  embedding %s %zu     %s\n", unit, index,
                    gpu::format_gib(embeddings[index]).c_str());
        }
    }
    if (ple_bytes != 0u) {
        fprintf(stderr, "  PLE table            %s\n", gpu::format_gib(ple_bytes).c_str());
    }
    if (offload_bytes != 0u) {
        fprintf(stderr, "  offload experts      %s\n",
                gpu::format_gib(offload_bytes).c_str());
    }
    if (kv_host_bytes != 0u) {
        fprintf(stderr, "  KV Host L2 (pinned)  %s\n",
                gpu::format_gib(kv_host_bytes).c_str());
    }
    if (prefix_bytes != 0u) {
        fprintf(stderr, "  prefix checkpoint    %s\n",
                gpu::format_gib(prefix_bytes).c_str());
    }
    fprintf(stderr, "  total                %s\n", gpu::format_gib(total).c_str());
    fflush(stderr);
}

}  // namespace


Result<std::unique_ptr<ComputeSession>> ComputeSession::create(
    const ComputeConfig& config) {
    std::unique_ptr<ComputeSession> session(new ComputeSession());
    Status status = session->initialize(config);
    if (!status.ok()) {
        return status;
    }
    return session;
}

Result<std::unique_ptr<ComputeSession>> ComputeSession::create_borrowed(
    const ComputeConfig& config,
    const models::LoadedModel& model,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    std::unique_ptr<ComputeSession> session(new ComputeSession());
    Status status = session->initialize(config, &model, &arena, stream);
    if (!status.ok()) {
        return status;
    }
    return session;
}

ComputeSession::~ComputeSession() noexcept {
    if (impl_ != nullptr && !impl_->shutdown_) {
        const auto st = shutdown();
        if (!st.ok() && !impl_->shutdown_) {
            std::fprintf(stderr, "retaining live GPU session: %s\n", st.message().c_str());
            (void)impl_.release();
        }
    }
}

Status ComputeSession::initialize(const ComputeConfig& config,
                                  const models::LoadedModel* borrowed_model,
                                  gpu::GpuArena* borrowed_arena,
                                  hipStream_t borrowed_stream) {
    impl_.reset(new Impl());
    Impl& state = *impl_;
    state.config_ = config;
    if (!state.config_.resolved_ready) {
        state.config_.requested.mtp_drafts = state.config_.mtp_drafts;
        auto resolved = models::resolve_model_options(state.config_.requested);
        if (!resolved.ok()) return resolved.status();
        state.config_.resolved = resolved.release();
        state.config_.resolved_ready = true;
    }
    if (state.config_.requested.mtp_drafts != 0u) {
        state.config_.mtp_drafts_explicit = true;
    }
    if (state.config_.mtp_drafts == 0u) {
        state.config_.mtp_drafts = state.config_.resolved.mtp_drafts;
    }
    for (const auto& notice : state.config_.resolved.notices) {
        std::fprintf(stderr, "%s\n", notice.c_str());
    }
    state.config_.dflash2_host_token_ids = state.config_.resolved.dflash2_host_token_ids;
    state.config_.private_target_weights = state.config_.resolved.private_target_weights;
    state.config_.private_target_lm_head = state.config_.resolved.private_target_lm_head;
    state.config_.dflash2_drafts = state.config_.resolved.dflash2_drafts;
    if (state.config_.resolved.has_rope_profile) {
        state.config_.rope_profile = state.config_.resolved.rope_profile;
    }
    const Status policy = models::validate_model_runtime_options(
        state.config_.requested, state.config_.resolved);
    if (!policy.ok()) return policy;

    if (state.config_.page_tokens == 0u || state.config_.max_seq_len >= UINT32_MAX - 1u) {
        return Status::invalid_argument("invalid KV page or context size", __FILE__, __LINE__);
    }
    if (state.config_.max_seq_len == 0) {
        return Status::invalid_argument("max_seq_len must be positive", __FILE__, __LINE__);
    }
    if (state.config_.max_concurrent_requests == 0) {
        return Status::invalid_argument(
            "max_concurrent_requests must be positive", __FILE__, __LINE__);
    }
    if (!models::is_power_of_two_degree(state.config_.tp)) {
        return Status::unsupported(
            "--tensor-parallel must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    if (state.config_.kv_vram_tokens > 0u &&
        state.config_.kv_cache_dtype != kernel::KVCacheDType::ROTG4) {
        std::fprintf(stderr,
                     "[kv_l2] --kv-vram-tokens=%u ignored: host L2 KV offload requires --kv-cache-dtype rotg4\n",
                     state.config_.kv_vram_tokens);
    }
    if (state.config_.mtp &&
        state.config_.kv_cache_dtype == kernel::KVCacheDType::ROTG4) {
        const auto draft_kv = runtime::mtp::mtp_drafter_kv_dtype(state.config_.kv_cache_dtype);
        const char* name = draft_kv == kernel::KVCacheDType::FP8_E4M3
            ? "FP8"
            : (draft_kv == kernel::KVCacheDType::ROTG4 ? "RotG4" : "BF16");
        std::fprintf(stderr,
                     "MTP with rotg4 KV: the drafter runs with %s KV "
                     "(the target keeps rotg4)\n",
                     name);
    }

    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
        return Status::invalid_state("no GPU available", __FILE__, __LINE__);
    }
    for (int device : state.config_.devices) {
        if (device < 0 || device >= dev_count) {
            return Status::out_of_range("device out of range", __FILE__, __LINE__);
        }
    }
    runtime::ParallelShape topology_shape;
    topology_shape.tp = state.config_.tp;
    auto topology_result =
        runtime::ParallelTopology::create(topology_shape, state.config_.devices);
    if (!topology_result.ok()) {
        return Status::invalid_argument(
            (std::string("--device count must match tensor_parallel: ") +
             topology_result.status().message()).c_str(),
            __FILE__, __LINE__);
    }
    state.topology_.emplace(topology_result.release());

    hipError_t herr = hipSetDevice(state.config_.devices[0]);
    if (herr != hipSuccess) {
        return Status::hip_error("hipSetDevice", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    if (state.config_.ja_langmix_guard) {
        auto tables = runtime::acquire_ja_langmix_tables(state.config_.model_dir, state.config_.devices);
        if (!tables.ok()) return tables.status();
        state.langmix_ = tables.release();
    }
    if (!state.config_.logit_bias_file.empty()) {
        auto probe = models::probe_model(state.config_.model_dir);
        if (!probe.ok()) return probe.status();
        auto tables = runtime::acquire_logit_bias_tables(
            state.config_.logit_bias_file, state.config_.devices, probe.value().geometry.vocab_size);
        if (!tables.ok()) return tables.status();
        state.logit_bias_ = tables.release();
    }
    runtime::ScopedJaLangMixTables langmix(state.langmix_);
    runtime::ScopedLogitBiasTables logit_bias(state.logit_bias_);

    const bool auto_arena = state.config_.arena_mode == ArenaBudgetMode::Auto;
    state.auto_arena_ = auto_arena;
    state.exec_max_tokens_ = state.config_.max_num_batched_tokens;
    if (state.exec_max_tokens_ == 0) {
        state.exec_max_tokens_ = state.config_.max_seq_len;
    }
    const uint32_t row_bucket_max =
        runtime::row_bucket_limit(runtime::RowBucket::R8192);
    if (state.exec_max_tokens_ > row_bucket_max) {
        state.exec_max_tokens_ = row_bucket_max;
    }
    if (state.exec_max_tokens_ == 0) {
        state.exec_max_tokens_ = 1;
    }

    if (borrowed_model != nullptr) {
        if (config.tp != 1u ||
            config.devices.size() != 1u || borrowed_arena->device() != config.devices.front() ||
            borrowed_arena->is_shutdown()) {
            return Status::invalid_argument("borrowed session requires the model's single GPU arena",
                                            __FILE__, __LINE__);
        }
        Status st = shelf::execution::prepare_gemm_lt(config.devices.front());
        if (!st.ok()) return st;
        state.startup_available_bytes_ = borrowed_arena->capacity();
        state.arena_ = borrowed_arena;
        state.stream_ = borrowed_stream;
        state.borrowed_model_ = borrowed_model;
        return initialize_single_gpu_runtime();
    }

    std::size_t memory_capacity = state.config_.arena_bytes;
    if (state.config_.arena_mode == ArenaBudgetMode::Fixed) {
        if (state.config_.arena_bytes == 0u) {
            return Status::insufficient_memory(
                "arena capacity is zero", __FILE__, __LINE__);
        }
        fprintf(stderr, "ARENA fixed: capacity=%s (includes 0.3 GiB external overhead adjustment)\n",
                gpu::format_gib(memory_capacity).c_str());
    } else if (!auto_arena) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        herr = hipMemGetInfo(&free_bytes, &total_bytes);
        if (herr != hipSuccess) {
            return Status::hip_error("hipMemGetInfo", hipGetErrorString(herr), __FILE__,
                                     __LINE__);
        }
        const std::size_t margin = state.config_.arena_bytes;
        if (margin >= total_bytes) {
            return Status::invalid_argument(
                "--arena-gib margin including 0.3 GiB overhead must be less than total VRAM", __FILE__, __LINE__);
        }
        memory_capacity = total_bytes - margin;
        fprintf(stderr, "ARENA total-minus: total=%s margin=%s capacity=%s\n",
                gpu::format_gib(total_bytes).c_str(),
                gpu::format_gib(margin).c_str(),
                gpu::format_gib(memory_capacity).c_str());
    }

    std::vector<int> memory_devices;
    if (state.config_.tp > 1u) {
        memory_devices = state.config_.devices;
    } else {
        memory_devices.push_back(state.config_.devices[0]);
    }
    std::size_t extra_auto_margin = 0u;
    if (auto_arena && state.config_.tp > 1u) {
        auto probe = models::probe_model(state.config_.model_dir);
        if (!probe.ok()) return probe.status();
        runtime::AutoArenaP2pInputs p2p;
        p2p.tp_size = state.config_.tp;
        p2p.max_batch_rows = state.exec_max_tokens_;
        p2p.max_output_rows = std::min(state.exec_max_tokens_, std::max(
            state.config_.max_concurrent_requests, state.config_.max_scheduled_output_rows));
        p2p.hidden_size = probe.value().geometry.hidden_size;
        p2p.vocab_size = probe.value().geometry.vocab_size;
        extra_auto_margin = runtime::auto_arena_p2p_margin_bytes(p2p);
    }
    if (auto_arena && state.config_.sidecar_vram_reserve_bytes > 0u) {
        extra_auto_margin += state.config_.sidecar_vram_reserve_bytes;
        fprintf(stderr, "ARENA sidecar reserve: %s\n",
                gpu::format_gib(state.config_.sidecar_vram_reserve_bytes).c_str());
    }
    auto memory_result = gpu::GpuMemoryManager::create(
        memory_devices, memory_capacity, extra_auto_margin);
    if (!memory_result.ok()) return memory_result.status();
    state.memory_.emplace(memory_result.release());
    for (int device : memory_devices) {
        Status prepare_status = shelf::execution::prepare_gemm_lt(device);
        if (!prepare_status.ok()) return prepare_status;
    }
    auto arena0 = state.memory_->arena_for(state.config_.devices[0]);
    if (!arena0.ok()) return arena0.status();
    state.startup_available_bytes_ = arena0.value()->capacity();
    fflush(stderr);

    if (state.config_.tp > 1) {
        return initialize_tensor_parallel();
    }

    auto arena_ptr = state.memory_->arena_for(state.config_.devices[0]);
    if (!arena_ptr.ok()) return arena_ptr.status();
    state.arena_ = arena_ptr.value();
    auto stream_ptr = state.memory_->stream_for(state.config_.devices[0]);
    if (!stream_ptr.ok()) return stream_ptr.status();
    state.stream_ = stream_ptr.value();

    const auto t_load_start = std::chrono::steady_clock::now();
    auto model_result = models::LoadedModel::load(
        state.config_.model_dir, *state.arena_, state.stream_, state.config_.verify_weights,
        state.config_.mtp);
    if (!model_result.ok()) {
        return model_result.status();
    }
    state.model_ = std::make_unique<models::LoadedModel>(model_result.release());
    const auto t_load_end = std::chrono::steady_clock::now();
    state.model_load_ms_ =
        std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();

    return initialize_single_gpu_runtime();
}

Status ComputeSession::initialize_single_gpu_runtime() {
    Impl& state = *impl_;
    const bool auto_arena = state.auto_arena_;
    const models::LoadedModel& loaded_model = state.model();

    const auto& rt_info = loaded_model.runtime_info();
    const std::size_t used_after_weights = state.arena_->used();
    const uint32_t kv_heads = rt_info.num_kv_heads;
    const uint32_t head_dim = rt_info.head_dim;
    if (state.config_.kv_cache_dtype == kernel::KVCacheDType::ROTG4 &&
        !kernel::rotg4_head_dim_supported(head_dim)) {
        return Status::unsupported("RotG4 KV cache requires head_dim 128 or 256", __FILE__, __LINE__);
    }
    const uint32_t num_attn_layers = loaded_model.effective_attention_layers();
    const auto gdn_layout = loaded_model.gdn_state_layout();

    uint32_t max_seq = state.config_.max_seq_len;
    const uint32_t max_blocks_per_sequence =
        ceil_div(max_seq + 1, state.config_.page_tokens) + 1;
    const uint32_t max_concurrent = state.config_.max_concurrent_requests;

    state.local_.bind(state.config_.devices[0], state.stream_, *state.arena_);
    Status pools = state.local_.create_state_pools(max_concurrent, max_blocks_per_sequence,
                                                   gdn_layout);
    if (!pools.ok()) return pools;

    runtime::PrefixCacheConfig prefix_config;
    prefix_config.checkpoints = state.config_.prefix_cache_checkpoints;
    prefix_config.capture_slots = state.config_.max_concurrent_requests;
    prefix_config.spec_ring_bytes = state.config_.prefix_cache_spec_ring_bytes;
    prefix_config.strategy = state.config_.prefix_cache_strategy;
    prefix_config.policy = state.config_.prefix_cache_policy;
    prefix_config.slot_count = state.config_.prefix_cache_slot_count;
    prefix_config.save_interval = state.config_.prefix_cache_save_interval;
    prefix_config.auto_max_concurrent_requests = state.config_.max_concurrent_requests;
    prefix_config.auto_max_seq_len = state.config_.max_seq_len;
    prefix_config.kv_tier_dir = state.config_.kv_tier_dir;
    prefix_config.kv_tier_l2_bytes = state.config_.kv_tier_l2_bytes;
    prefix_config.kv_tier_l3_bytes = state.config_.kv_tier_l3_bytes;
    prefix_config.kv_tier_tenant_id = state.config_.kv_tier_tenant_id;
    prefix_config.kv_tier_shared_namespace = state.config_.kv_tier_shared_namespace;
    prefix_config.kv_tier_two_hit_admission = state.config_.kv_tier_two_hit_admission;
    prefix_config.kv_tier_cleanup_l3_on_drop = state.config_.kv_tier_cleanup_l3_on_drop;
    prefix_config.shared_kv_tier = state.config_.shared_kv_tier;
    prefix_config.model_dir = state.config_.model_dir;
    prefix_config.draft_model_dir = state.config_.dflash2_model_dir;
    if (prefix_config.strategy == runtime::PrefixCacheStrategy::Slot) {
        prefix_config.checkpoints = prefix_config.slot_count + 1u;
        prefix_config.capture_slots = 0u;
    }

    auto prefix_bytes_for =
        [&](const shelf::state::QsaKeyStatePoolLayout* qsa,
            const shelf::state::PleConvStatePoolLayout* ple) {
            return runtime::prefix_cache_bytes(prefix_config, gdn_layout, qsa, ple);
        };

    models::VisionReservePlan vision_plan{};
    {
        const bool vision_enabled = state.borrowed_model_ == nullptr &&
            state.config_.enable_vision;
        if (vision_enabled) {
            auto vplan_res = models::VisionEncoderSession::plan_reserve(
                state.config_.model_dir, rt_info.hidden_size);
            if (!vplan_res.ok()) return vplan_res.status();
            vision_plan = vplan_res.value();
            state.vision_available_ = vision_plan.enabled;
            state.vision_uses_mrope_ = vision_plan.uses_mrope;
            if (state.config_.vision_cpu) vision_plan.reserve_bytes = 0u;
        }
    }

    runtime::ExecutorConfig exec_config;
    exec_config.max_batch_rows = state.exec_max_tokens_;
    exec_config.max_scheduled_requests = max_concurrent;
    exec_config.max_scheduled_output_rows = state.config_.max_scheduled_output_rows;
    const bool is_muse_glimmer_family =
        (models::make_model_info(loaded_model).family_name == "muse_glimmer");
    if (is_muse_glimmer_family && !state.config_.draft_config_ready && !state.config_.mtp) {
        const uint32_t min_ds_rows = std::min<uint32_t>(
            state.exec_max_tokens_,
            std::max<uint32_t>(32u, max_concurrent * 4u));
        if (exec_config.max_scheduled_output_rows < min_ds_rows) {
            exec_config.max_scheduled_output_rows = min_ds_rows;
        }
    }
    exec_config.target_hidden_taps = state.config_.target_hidden_taps;
    exec_config.target_hidden_tap_count = state.config_.target_hidden_tap_count;
    exec_config.tp_combine_f32 = state.config_.tp_combine_f32;
    exec_config.max_context_tokens = state.config_.max_seq_len + 1u;
    exec_config.kv_page_tokens = state.config_.page_tokens;
    exec_config.kv_cache_dtype = state.config_.kv_cache_dtype;
    exec_config.rotg4_kv_format = state.config_.rotg4_kv_format;
    exec_config.backend = state.config_.decode_backend;
    exec_config.disable_head_screen = state.config_.require_exact_logits || runtime::logit_bias_enabled();
    exec_config.allocate_rope_positions = vision_plan.enabled && vision_plan.uses_mrope;
    exec_config.emit_normed_token_hidden = state.config_.mtp;
    if (exec_config.emit_normed_token_hidden) {
        const std::uint32_t width = loaded_model.mtp_token_hidden_width();
        if (width != 0u) exec_config.normed_token_hidden_width = width;
    }
    if (state.config_.rope_profile.has_value()) {
        exec_config.rope_profile = *state.config_.rope_profile;
    }

    auto definition_res = loaded_model.build_model_definition(exec_config);
    if (!definition_res.ok()) return definition_res.status();
    auto exec_plan_res = runtime::compile_local_plan(std::move(definition_res.value()),
                                                     max_concurrent);
    if (!exec_plan_res.ok()) return exec_plan_res.status();
    runtime::ExecutorPlan exec_plan = exec_plan_res.release();

    runtime::PrefixCacheBytes prefix_bytes{};
    std::size_t prefix_capture_bytes = 0u;
    if (state.config_.prefix_cache) {
        std::optional<shelf::state::QsaKeyStatePoolLayout> qsa_layout;
        std::optional<shelf::state::PleConvStatePoolLayout> ple_layout;
        if (exec_plan.uses_qsa_state) {
            qsa_layout = shelf::state::QsaKeyStatePoolLayout::make(
                exec_plan.qsa_layers, exec_plan.qsa_head_dim,
                exec_plan.qsa_compress_ratio, exec_plan.qsa_max_blocks,
                exec_plan.qsa_index_dtype);
        }
        if (exec_plan.uses_ple_conv_state) {
            ple_layout = shelf::state::PleConvStatePoolLayout::make(
                exec_plan.ple_conv_layers, exec_plan.ple_conv_channels);
        }
        prefix_bytes = prefix_bytes_for(
            qsa_layout.has_value() ? &*qsa_layout : nullptr,
            ple_layout.has_value() ? &*ple_layout : nullptr);
        prefix_capture_bytes = loaded_model.prefix_capture_state_bytes(
            prefix_config.capture_slots, max_seq + 1u);
    }

    const std::size_t kv_page_bytes = state::PagedKVPool::page_bytes(
        state.config_.page_tokens, num_attn_layers, kv_heads, head_dim,
        state.config_.kv_cache_dtype, state.config_.rotg4_kv_format);
    if (kv_page_bytes == 0u) {
        return Status::invalid_state("KV page geometry is zero", __FILE__, __LINE__);
    }
    const uint32_t vram_tokens_cap =
        state.config_.kv_cache_dtype == kernel::KVCacheDType::ROTG4
            ? state.config_.kv_vram_tokens
            : 0u;
    const bool auto_shrink_context = can_shrink_context(state.config_);
    const uint32_t required_pages = vram_tokens_cap > 0u
        ? (ceil_div(vram_tokens_cap, state.config_.page_tokens) + 1u)
        : (auto_shrink_context ? 2u : (ceil_div(max_seq + 1u, state.config_.page_tokens) + 1u));
    const std::size_t kv_required_bytes = required_pages * kv_page_bytes +
        state::PagedKVPool::sink_overhead_bytes(required_pages, state.config_.page_tokens,
            num_attn_layers, kv_heads, head_dim, state.config_.kv_cache_dtype,
            state.config_.rotg4_kv_format);

    const bool explicit_workspace = state.config_.working_set_reserve_bytes != 0u;
    if (!explicit_workspace) {
        state.config_.working_set_reserve_bytes = exec_plan.arena_bytes;
        fprintf(stderr, "MEMORY_PLAN auto: working set reserve %s (row bucket %u)\n",
                gpu::format_gib(state.config_.working_set_reserve_bytes).c_str(),
                static_cast<unsigned>(state.exec_max_tokens_));
        fflush(stderr);
    } else if (exec_plan.arena_bytes > state.config_.working_set_reserve_bytes) {
        state.config_.working_set_reserve_bytes = exec_plan.arena_bytes;
    }
    const std::size_t drafter_total_bytes = drafter_reserve_bytes(gdn_layout, exec_plan);
    std::size_t drafter_runtime_bytes = drafter_total_bytes > state.config_.draft_bytes
        ? drafter_total_bytes - state.config_.draft_bytes
        : 0u;

    auto clef_plan_res = models::ClefHeadSession::plan_reserve(
        state.config_.model_dir, rt_info.hidden_size, max_seq,
        state.config_.prefix_cache, state.config_.page_tokens);
    if (!clef_plan_res.ok()) return clef_plan_res.status();
    const models::ClefHeadReservePlan clef_plan = clef_plan_res.value();
    if (clef_plan.enabled && loaded_model.lm_head().encoding != weights::MatrixEncoding::Bf16) {
        return Status::unsupported(
            "Clef-2 joint_head requires BF16 lm_head.weight (--head-bits 16, --lm-head-int8 0)",
            __FILE__, __LINE__);
    }
    const std::size_t clef_reserve_bytes = clef_plan.reserve_bytes;
    const std::size_t vision_reserve_bytes = vision_plan.reserve_bytes;

    if (vision_plan.enabled) {
        fprintf(stderr, "MEMORY_PLAN vision_reserve_bytes=%zu\n", vision_reserve_bytes);
    }
    if (auto_arena) {
        const std::size_t arena_free_now = state.arena_->capacity() - state.arena_->used();
        const std::size_t fixed_bytes =
            kv_required_bytes + drafter_total_bytes + clef_reserve_bytes + vision_reserve_bytes;
        const std::size_t available_for_runtime =
            arena_free_now > fixed_bytes ? arena_free_now - fixed_bytes : 0u;
        if (state.config_.working_set_reserve_bytes > available_for_runtime) {
            const std::size_t min_workspace =
                std::max<std::size_t>(kAutoWorkspaceMinimumBytes, exec_plan.arena_bytes);
            if (available_for_runtime < min_workspace) {
                fprintf(stderr,
                        "MEMORY_PLAN auto: %s free after weights, but KV %s + drafter %s + "
                        "minimum workspace %s already exceed it\n",
                        gpu::format_gib(arena_free_now).c_str(),
                        gpu::format_gib(kv_required_bytes).c_str(),
                        gpu::format_gib(drafter_total_bytes).c_str(),
                        gpu::format_gib(min_workspace).c_str());
                fflush(stderr);
                return Status::insufficient_memory(
                    "free VRAM after weights cannot hold the required KV and workspace "
                    "(lower --max-seq-len or lower --max-concurrent-requests, or disable "
                    "--dflash2-model-dir)",
                    __FILE__, __LINE__);
            }
            fprintf(stderr, "MEMORY_PLAN auto: workspace %s -> %s\n",
                    gpu::format_gib(state.config_.working_set_reserve_bytes).c_str(),
                    gpu::format_gib(available_for_runtime).c_str());
            fflush(stderr);
            state.config_.working_set_reserve_bytes = available_for_runtime;
        }
    }

    auto make_plan = [&](std::size_t kv_bytes, uint32_t kv_tokens) {
        MemoryPlan plan;
        plan.auto_mode = auto_arena;
        plan.available_bytes = auto_arena ? state.startup_available_bytes_ : state.arena_->capacity();
        plan.arena_capacity = state.arena_->capacity();
        plan.target_weights = used_after_weights;
        plan.draft_weights = state.config_.draft_bytes;
        plan.draft_runtime = drafter_runtime_bytes;
        plan.workspace = state.config_.working_set_reserve_bytes;
        plan.kv = kv_bytes;
        plan.kv_tokens = kv_tokens;
        plan.prefix_state = prefix_bytes.total();
        plan.prefix_capture = prefix_capture_bytes;
        plan.prefix_enabled = state.config_.prefix_cache;
        return plan;
    };

    runtime::LocalRuntimePrepareRequest prepare_request;
    prepare_request.plan = std::move(exec_plan);
    prepare_request.topology = runtime::MemoryTopology::Single;
    prepare_request.auto_mode = auto_arena;
    prepare_request.resident_target_weights = used_after_weights;
    prepare_request.resident_draft_weights = state.config_.draft_bytes;
    prepare_request.prefix_enabled = state.config_.prefix_cache;
    prepare_request.draft_runtime_mtp =
        state.config_.mtp ? drafter_total_bytes : 0u;
    prepare_request.budget.arena_capacity = state.arena_->capacity();
    prepare_request.budget.arena_used = state.arena_->used();
    prepare_request.budget.explicit_workspace_reserve =
        state.config_.working_set_reserve_bytes;
    prepare_request.budget.prefix_bytes = prefix_bytes.total() + prefix_capture_bytes;
    prepare_request.budget.prefix_capture_bytes = prefix_capture_bytes;
    prepare_request.budget.draft_runtime_bytes = drafter_total_bytes;
    prepare_request.budget.optional_reserve_bytes += clef_reserve_bytes + vision_reserve_bytes;
    if (state.config_.draft_config_ready &&
        prepare_request.budget.safety_margin_bytes == 0u) {
        prepare_request.budget.safety_margin_bytes = 16ull * 1024ull * 1024ull;
    }
    const std::size_t kv_aux_per_page = loaded_model.kv_aux_bytes_per_page(
        state.config_.kv_cache_dtype, state.config_.page_tokens);
    const std::size_t kv_aux_fixed = loaded_model.kv_aux_fixed_bytes(
        state.config_.kv_cache_dtype, max_blocks_per_sequence, state.exec_max_tokens_);
    if (kv_aux_per_page > 0u || kv_aux_fixed > 0u) {
        const std::size_t base_used =
            prepare_request.budget.arena_used +
            prepare_request.budget.explicit_workspace_reserve +
            prepare_request.budget.prefix_bytes +
            prepare_request.budget.draft_runtime_bytes +
            prepare_request.budget.optional_reserve_bytes +
            prepare_request.budget.safety_margin_bytes;
        const std::size_t avail_for_kv =
            prepare_request.budget.arena_capacity > base_used
                ? (prepare_request.budget.arena_capacity - base_used)
                : 0u;
        const std::size_t eff_page = kv_page_bytes + kv_aux_per_page;
        const std::size_t est_pages =
            (avail_for_kv > kv_aux_fixed && eff_page > 0u)
                ? ((avail_for_kv - kv_aux_fixed) / eff_page)
                : 0u;
        const std::size_t kv_aux_reserve =
            kv_aux_fixed + (est_pages + 64u) * kv_aux_per_page + 4096u;
        prepare_request.budget.optional_reserve_bytes += kv_aux_reserve;
    }
    prepare_request.budget.page_tokens = state.config_.page_tokens;
    prepare_request.budget.num_attention_layers = num_attn_layers;
    prepare_request.budget.kv_heads = kv_heads;
    prepare_request.budget.head_dim = head_dim;
    prepare_request.budget.dtype = state.config_.kv_cache_dtype;
    prepare_request.budget.rotg4_format = state.config_.rotg4_kv_format;
    prepare_request.budget.requested_context_tokens =
        static_cast<std::uint64_t>(max_seq) + 1u;
    prepare_request.budget.allow_auto_shrink_context = auto_shrink_context;
    prepare_request.budget.kv_vram_tokens = state.config_.kv_vram_tokens;
    prepare_request.budget.kv_vram_sink_tokens = state.config_.kv_vram_sink_tokens;
    prepare_request.budget.max_concurrent_requests = max_concurrent;
    prepare_request.budget.kv_l2_cache = state.config_.kv_l2_cache;

    auto prepared = runtime::prepare_local_runtime(std::move(prepare_request));
    if (!prepared.ok()) {
        runtime::print_memory_plan(make_plan(kv_required_bytes, max_seq + 1u));
        return prepared.status();
    }
    const runtime::MemoryBudgetDecision& budget = prepared.value().budget;
    Status fit = fit_auto_context(state.config_, budget.usable_tokens);
    if (!fit.ok()) return fit;
    max_seq = state.config_.max_seq_len;
    prefix_config.auto_max_seq_len = max_seq;
    if (budget.host_pages > 0u) {
        const std::size_t host_kv_bytes =
            static_cast<std::size_t>(budget.host_pages) * budget.page_bytes;
        Status host_ok = runtime::check_host_kv_memory_budget(
            host_kv_bytes, runtime::read_available_host_memory_bytes());
        if (!host_ok.ok()) return host_ok;
    }
    const uint32_t physical_capacity_tokens = budget.usable_tokens;
    fprintf(stderr,
            "MEMORY_PLAN reserve: executor=%s prefix=%s (state %s capture %s) draft=%s "
            "(mtp %s) spec=%s transport=%s optional=%s safety=%s total=%s\n",
            gpu::format_gib(budget.reserve.executor).c_str(),
            gpu::format_gib(budget.reserve.prefix_state + budget.reserve.prefix_capture)
                .c_str(),
            gpu::format_gib(budget.reserve.prefix_state).c_str(),
            gpu::format_gib(budget.reserve.prefix_capture).c_str(),
            gpu::format_gib(budget.reserve.draft_runtime).c_str(),
            gpu::format_gib(budget.reserve.mtp).c_str(),
            gpu::format_gib(budget.reserve.spec).c_str(),
            gpu::format_gib(budget.reserve.transport).c_str(),
            gpu::format_gib(budget.reserve.optional).c_str(),
            gpu::format_gib(budget.reserve.safety).c_str(),
            gpu::format_gib(budget.future_reserve_bytes).c_str());
    fflush(stderr);

    auto finalized = runtime::finalize_local_runtime(
        state.local_, std::move(prepared.value()), max_concurrent, max_blocks_per_sequence,
        gdn_layout, state.config_.page_tokens, num_attn_layers, kv_heads, head_dim,
        state.config_.kv_cache_dtype, state.config_.rotg4_kv_format);
    if (!finalized.ok()) return finalized.status();
    const std::size_t executor_bytes = finalized.value();
    if (executor_bytes > state.config_.working_set_reserve_bytes) {
        state.config_.working_set_reserve_bytes = executor_bytes;
    }
    fprintf(stderr,
            "MEMORY_PLAN executor footprint: %s (reserve %s)\n",
            gpu::format_gib(executor_bytes).c_str(),
            gpu::format_gib(state.config_.working_set_reserve_bytes).c_str());
    fflush(stderr);

    runtime::ContinuousBatcherConfig batcher_config;
    batcher_config.max_num_batched_tokens = state.exec_max_tokens_;
    batcher_config.max_scheduled_requests = exec_config.max_scheduled_requests;
    batcher_config.max_seq_len = max_seq;
    batcher_config.page_tokens = state.config_.page_tokens;
    batcher_config.sampled_ids_only = state.config_.sampled_ids_only && !state.config_.require_exact_logits;
    batcher_config.prefill_decode_interval = state.config_.prefill_decode_interval;
    batcher_config.eos_token_ids = rt_info.stop_tokens;
    batcher_config.ngram = state.config_.ngram;
    batcher_config.enable_muse_reasoning_guard =
        (models::make_model_info(state.model()).family_name == "muse_glimmer");

    state.batcher_ = std::make_unique<runtime::ContinuousBatcher>(
        state.local_.executor(), state.local_.sequence_pool(), state.local_.gdn_pool(),
        state.local_.kv_pool(), batcher_config,
        state.stream_);
    if ((state.config_.ngram.enabled || batcher_config.enable_muse_reasoning_guard) &&
        !state.config_.draft_config_ready && !state.config_.mtp) {
        const Status ngram_bind = state.batcher_->set_ngram_verify(state.arena_);
        if (!ngram_bind.ok()) return ngram_bind;
    }

    if (state.config_.prefix_cache) {
        auto bindings_res = runtime::make_prefix_state_bindings(state.local_.executor());
        if (!bindings_res.ok()) return bindings_res.status();
        auto prefix_result = runtime::PrefixCache::create(
            *state.arena_, bindings_res.value(), prefix_config);
        if (!prefix_result.ok())
            return prefix_result.status();
        state.prefix_cache_.emplace(prefix_result.release());
        state.batcher_->set_prefix_cache(&state.prefix_cache_.value());
    }

    if (batcher_config.enable_muse_reasoning_guard) {
        const int kv_fork_dev = state.config_.devices.empty() ? 0 : state.config_.devices.front();
        const Status kfst = ensure_muse_kv_fork_scratch(state.kv_fork_scratch_, kv_fork_dev);
        if (!kfst.ok()) return kfst;
    }

    if (clef_plan.enabled) {
        const std::uint32_t eff_max_prompt =
            std::min<std::uint32_t>(max_seq, runtime::kClefMaxPromptTokens);
        auto clef_res = models::ClefHeadSession::create(
            state.config_.model_dir, rt_info.hidden_size, eff_max_prompt,
            clef_plan.cache_pages, state.config_.page_tokens, *state.arena_, state.stream());
        if (!clef_res.ok()) return clef_res.status();
        state.clef_head_ = clef_res.release();
    }

    if (vision_plan.enabled && !state.config_.vision_cpu) {
        const auto v_t0 = std::chrono::steady_clock::now();
        auto venc_res = models::VisionEncoderSession::create(
            state.config_.model_dir, *state.arena_, state.stream(), rt_info.hidden_size);
        if (!venc_res.ok()) return venc_res.status();
        state.vision_encoder_ = venc_res.release();
        if (state.batcher_ != nullptr) {
            models::VisionEncoderSession* enc = state.vision_encoder_.get();
            state.batcher_->set_vision_encoder(
                [enc](const bf16_t* pixel_values_host, uint32_t num_patches,
                      const uint32_t* grid_thw_host, uint32_t num_images,
                      bf16_t* out_embeds_dev, uint32_t out_embed_rows,
                      hipStream_t stream, double* encode_ms_out) -> Status {
                    return enc->encode(
                        pixel_values_host, num_patches, grid_thw_host, num_images,
                        out_embeds_dev, out_embed_rows, stream, encode_ms_out);
                });
        }
        const auto v_t1 = std::chrono::steady_clock::now();
        const double v_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();
        fprintf(stderr,
                "VISION_GPU_READY weights_mib=%.2f workspace_mib=%.2f total_mib=%.2f load_ms=%.1f\n",
                static_cast<double>(state.vision_encoder_->weights_arena_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(state.vision_encoder_->workspace_arena_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(state.vision_encoder_->total_arena_bytes()) / (1024.0 * 1024.0),
                v_ms);
        fflush(stderr);
    }

    MemoryPlan final_plan = make_plan(
        state.local_.kv_pool().reserved_bytes(), physical_capacity_tokens);
    final_plan.workspace += vision_reserve_bytes;
    final_plan.kv_vram_tokens =
        (state.local_.kv_pool().vram_num_pages() > 0u
             ? state.local_.kv_pool().vram_num_pages() - 1u
             : 0u) *
        state.config_.page_tokens;
    final_plan.kv_host_bytes = state.local_.kv_pool().host_reserved_bytes();
    final_plan.kv_host_pages = state.local_.kv_pool().host_num_pages();
    final_plan.far_lru_bytes = state.local_.kv_pool().far_lru_reserved_bytes();
    final_plan.far_lru_slots_per_layer = state.local_.kv_pool().far_lru_view().slots_per_layer;
    final_plan.far_lru_num_sets = state.local_.kv_pool().far_lru_view().num_sets;
    final_plan.far_lru_mode = budget.far_lru.mode;
    final_plan.far_lru_reason = budget.far_lru.reason;
    final_plan.measured_left = true;
    final_plan.left_bytes = state.arena_->capacity() - state.arena_->used();
    runtime::print_memory_plan(final_plan);

    const models::HostMemoryBytes host_bytes = loaded_model.host_memory_bytes();
    print_host_memory({static_cast<std::size_t>(host_bytes.embedding)},
                      static_cast<std::size_t>(host_bytes.ple_table),
                      static_cast<std::size_t>(host_bytes.offload_experts),
                      state.prefix_cache_.has_value() ? state.prefix_cache_->reserved_bytes() : 0u,
                      state.local_.kv_pool().host_reserved_bytes());

    return Status::make_ok();
}

std::size_t ComputeSession::drafter_reserve_bytes(
    const ::shelf::state::GdnStatePoolLayout& layout, const runtime::ExecutorPlan& target_plan) const {
    const Impl& state = *impl_;
    const ::shelf::state::GdnStatePoolDeviceView gdn_view = layout.geometry_view();
    if (state.config_.mtp) {
        models::MtpReserveRequest mtp_request;
        mtp_request.num_drafts =
            state.config_.mtp_drafts == 0u ? state.config_.resolved.mtp_drafts
                                          : state.config_.mtp_drafts;
        mtp_request.copy_drafts = state.config_.mtp_verify_extra_drafts();
        mtp_request.max_seq_len = state.config_.max_seq_len;
        mtp_request.page_tokens = state.config_.page_tokens;
        mtp_request.max_batch_rows = std::min(
            state.exec_max_tokens_, models::max_mtp_prefill_rows());
        mtp_request.window_tokens = state.config_.mtp_window;
        mtp_request.sink_tokens = state.config_.mtp_sink;
        mtp_request.kv_dtype =
            runtime::mtp::mtp_drafter_kv_dtype(state.config_.kv_cache_dtype);
        if (state.config_.rope_profile.has_value()) {
            mtp_request.rope_profile = *state.config_.rope_profile;
        }
        if (state.model_ == nullptr && state.borrowed_model_ == nullptr) return 0u;
        auto bytes = models::mtp_drafter_reserve_bytes(
            state.model(), mtp_request, state.config_.mtp_serve,
            mtp_batch_requests(mtp_request.num_drafts));
        if (bytes != 0u && target_plan.head_screen_mode == kernel::HeadScreenMode::Bit3 &&
            runtime::mtp::mtp_coarse_head_enabled() &&
            kernel::default_draft_head_screen_mode() == kernel::HeadScreenMode::Bit2) {
            const auto& head = target_plan.host_weight_slots[target_plan.head_screen_weight_slot];
            bytes += kernel::head_screen_table_bytes(head.rows, head.cols, kernel::HeadScreenMode::Bit2) + 512u;
        }
        return bytes;
    }
    if (!state.config_.draft_config_ready) {
        if (state.config_.ngram.enabled &&
            runtime::supports_ngram_history_layout(gdn_view)) {
            const uint32_t max_reqs = std::max(1u, state.config_.max_concurrent_requests);
            const uint32_t ngram_k =
                state.config_.ngram.num_drafts != 0u ? state.config_.ngram.num_drafts : 15u;
            const uint32_t rows = runtime::standalone_ngram_max_rows(max_reqs, ngram_k);
            return static_cast<std::size_t>(rows) *
                static_cast<std::size_t>(gdn_view.conv_slot_stride) * sizeof(bf16_t) +
                runtime::gdn_compact_log_bytes(gdn_view, rows) +
                4096u;
        }
        return 0u;
    }
    runtime::DFlash2SpecDecoderConfig spec_config;
    spec_config.num_drafts = state.config_.dflash2_drafts == 0u ? 7u : state.config_.dflash2_drafts;
    spec_config.copy_drafts = state.config_.hybrid_copy_drafts();
    spec_config.tree = state.config_.dflash2_tree;
    spec_config.tree_extra = state.config_.dflash2_tree_extra;
    spec_config.tree_budget = state.config_.dflash2_tree_budget;
    std::size_t lm_head_k = 0u;
    bool exl3_mul24_head = false;
    if (state.model_ != nullptr || state.borrowed_model_ != nullptr) {
        lm_head_k = static_cast<std::size_t>(state.model().lm_head().k_padded);
        exl3_mul24_head = state.model().lm_head().quant_spec ==
            quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    }
    const bool quantized_drafter =
        !state.config_.dflash2_model_dir.empty() &&
        shelf::weights::is_quantized_model_dir(state.config_.dflash2_model_dir);
    return runtime::dflash2_footprint(
        state.config_.draft_config, spec_config, gdn_view, state.config_.draft_bytes, lm_head_k,
        state.config_.dflash2_sessions(), state.config_.dflash2_prefill_rows,
        exl3_mul24_head, quantized_drafter, state.config_.max_concurrent_requests, &target_plan).total();
}

std::size_t ComputeSession::mtp_batch_requests(uint32_t num_drafts) const {
    const Impl& state = *impl_;
    const uint32_t verify_rows = num_drafts + 1u;
    uint32_t rows = std::min(state.exec_max_tokens_, models::max_mtp_prefill_rows());
    uint32_t slots = state.config_.max_concurrent_requests;
    if (slots == 0u) slots = 1u;
    if (verify_rows == 0u) return slots;
    if (rows / verify_rows < slots) slots = rows / verify_rows;
    return slots == 0u ? 1u : slots;
}

Status ComputeSession::initialize_tensor_parallel() {
    Impl& state = *impl_;
    runtime::TpCoordinatorConfig tp_config;
    uint32_t vision_hidden_size = 0u;
    const bool tp_vision_requested = state.borrowed_model_ == nullptr &&
        state.config_.enable_vision;
    if (tp_vision_requested) {
        auto vision_plan = models::VisionEncoderSession::plan_reserve(
            state.config_.model_dir, 0u, models::VisionEncoderSession::kDefaultChunkMaxPatches,
            state.config_.tp);
        if (!vision_plan.ok()) return vision_plan.status();
        tp_config.enable_vision = vision_plan.value().enabled;
        state.vision_available_ = tp_config.enable_vision;
        state.vision_uses_mrope_ = vision_plan.value().uses_mrope;
        vision_hidden_size = vision_plan.value().out_hidden_size;
        if (!state.config_.vision_cpu) {
            tp_config.vision_reserve_bytes = vision_plan.value().rank_reserve_bytes.empty()
                ? vision_plan.value().reserve_bytes
                : vision_plan.value().rank_reserve_bytes[0];
            tp_config.vision_reserve_bytes_per_rank = vision_plan.value().rank_reserve_bytes;
        }
    }
    tp_config.model_dir = state.config_.model_dir;
    tp_config.devices = state.config_.devices;
    tp_config.tensor_parallel = state.config_.tp;
    tp_config.max_batch_rows = state.exec_max_tokens_;
    tp_config.max_scheduled_requests = state.config_.max_concurrent_requests;
    tp_config.max_scheduled_output_rows = state.config_.max_scheduled_output_rows;
    tp_config.max_seq_len = state.config_.max_seq_len;
    tp_config.allow_auto_shrink_context = can_shrink_context(state.config_);
    tp_config.page_tokens = state.config_.page_tokens;
    tp_config.kv_cache_dtype = state.config_.kv_cache_dtype;
    tp_config.rotg4_kv_format = state.config_.rotg4_kv_format;
    tp_config.memory = &*state.memory_;
    tp_config.working_set_reserve_bytes = state.config_.working_set_reserve_bytes;
    tp_config.kv_vram_tokens = state.config_.kv_vram_tokens;
    tp_config.kv_vram_sink_tokens = state.config_.kv_vram_sink_tokens;
    tp_config.kv_l2_cache = state.config_.kv_l2_cache;
    tp_config.prefix_cache = state.config_.prefix_cache;
    tp_config.prefix_checkpoints = state.config_.prefix_cache_checkpoints;
    tp_config.prefix_spec_ring_bytes = state.config_.prefix_cache_spec_ring_bytes;
    tp_config.prefix_strategy = state.config_.prefix_cache_strategy;
    tp_config.prefix_policy = state.config_.prefix_cache_policy;
    tp_config.prefix_slot_count = state.config_.prefix_cache_slot_count;
    tp_config.prefix_save_interval = state.config_.prefix_cache_save_interval;
    tp_config.require_exact_logits = state.config_.require_exact_logits;
    if (state.config_.draft_config_ready) {
        tp_config.drafter_config = &state.config_.draft_config;
        const bool quantized_drafter =
            !state.config_.dflash2_model_dir.empty() &&
            shelf::weights::is_quantized_model_dir(state.config_.dflash2_model_dir);
        tp_config.drafter_footprint = [quantized_drafter, max_requests = state.config_.max_concurrent_requests](
                                         const shelf::runtime::DFlash2Config& cfg,
                                         const shelf::runtime::DFlash2SpecDecoderConfig& spec,
                                         shelf::state::GdnStatePool& pool,
                                         std::size_t weights, std::size_t lm_head_k,
                                         uint32_t sessions, std::size_t prefill_rows,
                                         bool exl3_mul24_head, const runtime::ExecutorPlan& target_plan) {
            return runtime::dflash2_footprint(
                cfg, spec, pool, weights, lm_head_k, sessions, prefill_rows,
                exl3_mul24_head, quantized_drafter, max_requests, &target_plan);
        };
        tp_config.drafter_weights_bytes = state.config_.draft_bytes;
        tp_config.drafter_drafts =
            state.config_.dflash2_drafts == 0u ? 7u : state.config_.dflash2_drafts;
        tp_config.drafter_copy_drafts = state.config_.hybrid_copy_drafts();
        tp_config.drafter_tree = state.config_.dflash2_tree;
        tp_config.drafter_tree_extra = state.config_.dflash2_tree_extra;
        tp_config.drafter_tree_budget = state.config_.dflash2_tree_budget;
        tp_config.drafter_sessions = state.config_.dflash2_sessions();
        tp_config.drafter_prefill_rows = state.config_.dflash2_prefill_rows;
    }
    const bool tensor_parallel = state.config_.tp > 1u;
    if (tensor_parallel && state.config_.private_target_weights) {
        const bool load_lm_head = state.config_.private_target_lm_head;
        const std::string model_dir = state.config_.model_dir;
        tp_config.load_private_weights =
            [model_dir, load_lm_head](gpu::GpuArena& rank_arena,
                                                  hipStream_t rank_stream,
                                                  weights::MatrixWeight& lm_head,
                                                  weights::MatrixWeight& embed_tokens) {
                return models::load_private_target_weights(
                    model_dir, rank_arena, rank_stream, lm_head, embed_tokens,
                    load_lm_head, true);
            };
    }
    tp_config.target_hidden_taps = state.config_.target_hidden_taps;
    tp_config.target_hidden_tap_count = state.config_.target_hidden_tap_count;
    tp_config.tp_combine_f32 = state.config_.tp_combine_f32;
    tp_config.emit_normed_token_hidden = state.config_.mtp;
    if (state.config_.rope_profile.has_value()) {
        tp_config.rope_profile = *state.config_.rope_profile;
    }
    tp_config.load_options.verify_quantized_payload_crc = state.config_.verify_weights;
    tp_config.load_mtp_layers = state.config_.mtp;
    tp_config.mtp_split = state.config_.mtp && tensor_parallel;
    if (state.config_.mtp) {
        const uint32_t num_drafts =
            state.config_.mtp_drafts == 0u ? state.config_.resolved.mtp_drafts
                                          : state.config_.mtp_drafts;
        const uint32_t max_batch_rows = std::min(
            state.exec_max_tokens_, models::max_mtp_prefill_rows());
        tp_config.mtp_batch.enabled = true;
        tp_config.mtp_batch.num_drafts = num_drafts;
        tp_config.mtp_batch.max_seq_len = state.config_.max_seq_len;
        tp_config.mtp_batch.page_tokens = state.config_.page_tokens;
        tp_config.mtp_batch.max_batch_rows = max_batch_rows;
        tp_config.mtp_batch.window_tokens = state.config_.mtp_window;
        tp_config.mtp_batch.sink_tokens = state.config_.mtp_sink;
        tp_config.mtp_batch.kv_dtype =
            runtime::mtp::mtp_drafter_kv_dtype(state.config_.kv_cache_dtype);
        tp_config.mtp_batch.max_requests =
            state.config_.mtp_serve ? mtp_batch_requests(num_drafts) : 1u;
        tp_config.mtp_reserve = [require_exact = state.config_.require_exact_logits](
                                    const shelf::runtime::TpRankModel& model,
                                    const shelf::runtime::mtp::MtpDraftGeometry& geometry,
                                    const runtime::MtpBatchReserveConfig& cfg,
                                    const shelf::state::GdnStatePoolLayout& layout,
                                    uint32_t tp_rank) {
            std::size_t bytes =
                models::mtp_batch_reserve_bytes(model, geometry, cfg, layout, tp_rank);
            if (bytes != 0u && !require_exact && runtime::mtp::mtp_coarse_head_enabled()) {
                const auto* head = model.lm_head();
                if (head != nullptr && head->encoding == weights::MatrixEncoding::Exl3 &&
                    head->exl3_ka == 6u && !head->exl3_half &&
                    head->exl3_rate_blocks.ndim() == 0u &&
                    head->k_padded == head->cols && !head->cpu_moe_nmajor &&
                    (model.mtp_uses_per_rank_input() ? head->partition.has_value() : tp_rank == 0u)) {
                    const std::size_t table = kernel::head_screen_table_bytes(
                        static_cast<uint32_t>(head->rows),
                        static_cast<uint32_t>(head->cols),
                        kernel::default_head_screen_mode());
                    if (table != 0u) bytes += table + 1024u;
                }
            }
            return bytes;
        };
    }

    const auto t_load_start = std::chrono::steady_clock::now();
    auto group_result = models::TpGroup::create(tp_config);
    if (!group_result.ok()) {
        return group_result.status();
    }
    state.tp_group_ = std::make_unique<models::TpGroup>(group_result.release());
    state.tp_coordinator_ = &state.tp_group_->coordinator();
    const auto t_load_end = std::chrono::steady_clock::now();
    state.model_load_ms_ =
        std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();

    runtime::TpRankRuntime& rank0 = state.tp_coordinator_->rank(0);
    state.borrowed_local_ = &rank0.local();
    if (tp_config.enable_vision && vision_hidden_size != rank0.geometry().hidden_size) {
        return Status::unsupported("vision output width differs from text hidden size", __FILE__, __LINE__);
    }
    if (tp_config.enable_vision && !state.config_.vision_cpu) {
        std::vector<models::VisionRankTarget> vision_ranks;
        vision_ranks.reserve(static_cast<std::size_t>(state.tp_coordinator_->tp_size()));
        for (int r = 0; r < state.tp_coordinator_->tp_size(); ++r) {
            runtime::TpRankRuntime& rr = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            vision_ranks.push_back(models::VisionRankTarget{
                rr.device_id(), &rr.arena(), rr.stream()});
        }
        const auto v_t0 = std::chrono::steady_clock::now();
        auto venc_res = models::VisionEncoderSession::create_for_ranks(
            state.config_.model_dir, vision_ranks, rank0.geometry().hidden_size);
        if (!venc_res.ok()) return venc_res.status();
        state.vision_encoder_ = venc_res.release();
        if (state.batcher_ != nullptr) {
            models::VisionEncoderSession* enc = state.vision_encoder_.get();
            state.batcher_->set_vision_encoder(
                [enc](const bf16_t* pixel_values_host, uint32_t num_patches,
                      const uint32_t* grid_thw_host, uint32_t num_images,
                      bf16_t* out_embeds_dev, uint32_t out_embed_rows,
                      hipStream_t stream, double* encode_ms_out) -> Status {
                    return enc->encode(
                        pixel_values_host, num_patches, grid_thw_host, num_images,
                        out_embeds_dev, out_embed_rows, stream, encode_ms_out);
                });
        }
        const auto v_t1 = std::chrono::steady_clock::now();
        const double v_ms = std::chrono::duration<double, std::milli>(v_t1 - v_t0).count();
        if (state.vision_encoder_->is_pipelined()) {
            fprintf(stderr,
                    "VISION_GPU_READY pp=2 split_layer=%u rank0_mib=%.2f rank1_mib=%.2f "
                    "weights_mib=%.2f workspace_mib=%.2f total_mib=%.2f load_ms=%.1f\n",
                    state.vision_encoder_->pipeline_split_layer(),
                    static_cast<double>(state.vision_encoder_->stage_arena_bytes(0u)) / (1024.0 * 1024.0),
                    static_cast<double>(state.vision_encoder_->stage_arena_bytes(1u)) / (1024.0 * 1024.0),
                    static_cast<double>(state.vision_encoder_->weights_arena_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(state.vision_encoder_->workspace_arena_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(state.vision_encoder_->total_arena_bytes()) / (1024.0 * 1024.0),
                    v_ms);
        } else {
            fprintf(stderr,
                    "VISION_GPU_READY rank=0 weights_mib=%.2f workspace_mib=%.2f total_mib=%.2f load_ms=%.1f\n",
                    static_cast<double>(state.vision_encoder_->weights_arena_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(state.vision_encoder_->workspace_arena_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(state.vision_encoder_->total_arena_bytes()) / (1024.0 * 1024.0),
                    v_ms);
        }
        fflush(stderr);
    }

    for (int r = 0; r < state.tp_coordinator_->tp_size(); ++r) {
        runtime::TpRankRuntime& rank =
            state.tp_coordinator_->rank(static_cast<std::size_t>(r));
        const runtime::TpRankMemoryPlan& rank_plan = rank.memory_plan();
        MemoryPlan plan = runtime::make_memory_plan_report(
            rank_plan, rank.arena().capacity(), state.startup_available_bytes_,
            state.auto_arena_);
        plan.target_weights = rank_plan.target_weights;
        plan.draft_weights = rank_plan.draft_weights;
        plan.draft_runtime = rank_plan.draft_runtime;
        plan.draft_runtime_mtp = rank_plan.draft_runtime_mtp;
        plan.workspace = rank_plan.workspace;
        plan.kv = rank_plan.kv;
        plan.kv_tokens = rank_plan.kv_tokens;
        plan.prefix_state = rank_plan.prefix_state;
        plan.prefix_capture = rank_plan.prefix_capture;
        plan.prefix_enabled = state.config_.prefix_cache;
        char scope[32];
        std::snprintf(scope, sizeof(scope), " tp=%d rank=%d", state.config_.tp, r);
        runtime::print_memory_plan(plan, scope);
    }
    const std::uint32_t tp_usable_tokens = state.tp_coordinator_->usable_kv_tokens();
    fprintf(stderr, "MEMORY_PLAN tp capacity: usable %u tokens on every rank\n",
            tp_usable_tokens);
    Status fit = fit_auto_context(state.config_, tp_usable_tokens);
    if (!fit.ok()) return fit;

    if (state.config_.defer_parallel_requests) {
        for (int r = 0; r < state.tp_coordinator_->tp_size(); ++r) {
            state.parallel_case_marks_.push_back(state.tp_coordinator_->rank(r).arena().used());
        }
    } else {
        Status st = initialize_parallel_requests();
        if (!st.ok()) return st;
    }

    std::vector<std::size_t> host_embeddings;
    host_embeddings.reserve(static_cast<std::size_t>(state.tp_coordinator_->tp_size()));
    std::uint64_t host_ple = 0u;
    std::uint64_t host_offload = 0u;
    std::size_t total_kv_host_bytes = 0u;
    for (int r = 0; r < state.tp_coordinator_->tp_size(); ++r) {
        const shelf::runtime::TpRankModel* rank_model =
            state.tp_coordinator_->rank(static_cast<std::size_t>(r)).rank_model();
        host_embeddings.push_back(rank_model != nullptr ? rank_model->host_pinned_bytes() : 0u);
        total_kv_host_bytes +=
            state.tp_coordinator_->rank(static_cast<std::size_t>(r)).kv_pool().host_reserved_bytes();
        if (rank_model == nullptr) continue;
        host_offload += rank_model->host_offload_expert_bytes();
        if (r == 0) host_ple = rank_model->host_ple_table_bytes();
    }
    char host_scope[32];
    std::snprintf(host_scope, sizeof(host_scope), " tp=%d", state.config_.tp);
    print_host_memory(host_embeddings, static_cast<std::size_t>(host_ple),
                      static_cast<std::size_t>(host_offload),
                      state.prefix_cache_.has_value() ? state.prefix_cache_->reserved_bytes() : 0u,
                      total_kv_host_bytes, host_scope);

    return Status::make_ok();
}

Status ComputeSession::initialize_parallel_requests() {
    Impl& state = *impl_;
    runtime::ContinuousBatcherConfig batcher_config;
    batcher_config.max_num_batched_tokens = state.exec_max_tokens_;
    batcher_config.max_scheduled_requests = state.config_.max_concurrent_requests;
    batcher_config.max_seq_len = state.config_.max_seq_len;
    batcher_config.page_tokens = state.config_.page_tokens;
    batcher_config.sampled_ids_only = state.config_.sampled_ids_only && !state.config_.require_exact_logits;
    batcher_config.prefill_decode_interval = state.config_.prefill_decode_interval;
    batcher_config.eos_token_ids = state.tp_coordinator_->rank(0).stop_tokens();
    batcher_config.ngram = state.config_.ngram;
    batcher_config.enable_muse_reasoning_guard =
        (models::make_model_info(state.model()).family_name == "muse_glimmer");

    state.batcher_ = std::make_unique<runtime::ContinuousBatcher>(
        state.executor(), state.slot_pool(), state.gdn_pool(), state.kv_pool(), batcher_config,
        state.stream());
    state.batcher_->set_tp_batch_hook(state.tp_coordinator_);
    if (state.vision_encoder_ != nullptr) {
        models::VisionEncoderSession* enc = state.vision_encoder_.get();
        state.batcher_->set_vision_encoder(
            [enc](const bf16_t* pixel_values_host, uint32_t num_patches,
                  const uint32_t* grid_thw_host, uint32_t num_images,
                  bf16_t* out_embeds_dev, uint32_t out_embed_rows,
                  hipStream_t stream, double* encode_ms_out) -> Status {
                return enc->encode(
                    pixel_values_host, num_patches, grid_thw_host, num_images,
                    out_embeds_dev, out_embed_rows, stream, encode_ms_out);
            });
    }
    if (state.config_.ngram.enabled && !state.config_.draft_config_ready && !state.config_.mtp) {
        std::vector<runtime::NgramVerifyRankBinding> rank_bindings;
        rank_bindings.reserve(static_cast<std::size_t>(state.tp_coordinator_->tp_size()));
        for (int r = 0; r < state.tp_coordinator_->tp_size(); ++r) {
            auto& rank = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            rank_bindings.push_back(runtime::NgramVerifyRankBinding{
                &rank.gdn_pool(), &rank.arena(), rank.stream(), rank.device_id(),
                rank.executor().batch_context_storage.requests.data<runtime::DeviceRequestDescriptor>()});
        }
        const Status ngram_bind = state.batcher_->set_ngram_verify(&state.arena(), &rank_bindings);
        if (!ngram_bind.ok()) return ngram_bind;
    }

    if (state.config_.prefix_cache) {
        runtime::PrefixCacheConfig prefix_config;
        prefix_config.checkpoints = state.config_.prefix_cache_checkpoints;
        prefix_config.capture_slots = state.config_.max_concurrent_requests;
        prefix_config.spec_ring_bytes = state.config_.prefix_cache_spec_ring_bytes;
        prefix_config.strategy = state.config_.prefix_cache_strategy;
        prefix_config.policy = state.config_.prefix_cache_policy;
        prefix_config.slot_count = state.config_.prefix_cache_slot_count;
        prefix_config.save_interval = state.config_.prefix_cache_save_interval;
        prefix_config.auto_max_concurrent_requests = state.config_.max_concurrent_requests;
        prefix_config.auto_max_seq_len = state.config_.max_seq_len;
        if (prefix_config.strategy == runtime::PrefixCacheStrategy::Slot) {
            prefix_config.checkpoints = prefix_config.slot_count + 1u;
            prefix_config.capture_slots = 0u;
        }

        std::vector<runtime::PrefixCacheRankContext> extra_ranks;
        for (int r = 1; r < state.tp_coordinator_->tp_size(); ++r) {
            auto& rank = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            extra_ranks.push_back(runtime::PrefixCacheRankContext{
                &rank.kv_pool(), &rank.gdn_pool(), &rank.arena(), rank.stream(),
                rank.device_id(), rank.executor().qsa_state_pool.get(),
                rank.executor().ple_conv_state_pool.get(),
                &rank.executor().state_pools});
        }
        auto bindings_res = runtime::make_prefix_state_bindings(state.executor());
        if (!bindings_res.ok()) return bindings_res.status();
        auto prefix_result = runtime::PrefixCache::create(
            state.arena(), bindings_res.value(), prefix_config, extra_ranks);
        if (!prefix_result.ok())
            return prefix_result.status();
        state.prefix_cache_.emplace(prefix_result.release());
        const auto hook = state.prefix_cache_->set_tp_hook(state.tp_coordinator_);
        if (!hook.ok()) return hook;
        state.batcher_->set_prefix_cache(&state.prefix_cache_.value());
    }

    if (batcher_config.enable_muse_reasoning_guard && state.tp_coordinator_ != nullptr) {
        const Status kfst = ensure_muse_kv_fork_scratch(
            state.kv_fork_scratch_, state.tp_coordinator_->tp_rank_device(0u));
        if (!kfst.ok()) return kfst;
    }

    return Status::make_ok();
}

Result<uint64_t> ComputeSession::submit(
    std::vector<int32_t> input_ids,
    uint32_t max_new_tokens,
    const scheduling::SamplingConfig& sampling) {
    return submit(std::move(input_ids), max_new_tokens, sampling,
                  runtime::ThinkingBudget{});
}

Result<uint64_t> ComputeSession::submit(
    std::vector<int32_t> input_ids,
    uint32_t max_new_tokens,
    const scheduling::SamplingConfig& sampling,
    const runtime::ThinkingBudget& thinking,
    const scheduling::PostThinkingSampling& post_thinking) {
    Impl& state = *impl_;
    runtime::ScopedJaLangMixTables langmix(state.langmix_);
    runtime::ScopedLogitBiasTables logit_bias(state.logit_bias_);
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    const bool any_stochastic =
        sampling.temperature != 0.0f ||
        (post_thinking.enabled && post_thinking.sampling.temperature != 0.0f);
    if (state.config_.dflash2_tree_budget_auto && any_stochastic) {
        return state.batcher_->submit(std::move(input_ids), max_new_tokens, sampling, false,
                                      thinking, post_thinking);
    }
    return state.batcher_->submit(std::move(input_ids), max_new_tokens, sampling, thinking,
                                  post_thinking);
}

Result<uint64_t> ComputeSession::submit_unconstrained_decode(
    std::vector<int32_t> input_ids, uint32_t max_new_tokens,
    const scheduling::SamplingConfig& sampling,
    const runtime::ThinkingBudget& thinking,
    const scheduling::PostThinkingSampling& post_thinking) {
    Impl& state = *impl_;
    runtime::ScopedJaLangMixTables langmix(state.langmix_);
    runtime::ScopedLogitBiasTables logit_bias(state.logit_bias_);
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->submit(std::move(input_ids), max_new_tokens, sampling, false,
                                  thinking, post_thinking);
}

Status ComputeSession::set_token_bitmask(uint64_t id, const uint32_t* mask,
                                         bool waiting) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->set_token_bitmask(id, mask, waiting);
}

Result<uint64_t> ComputeSession::submit_structured_dflash(
    std::vector<int32_t> input_ids, uint32_t max_new_tokens,
    const scheduling::SamplingConfig& sampling,
    const runtime::ThinkingBudget& thinking,
    const scheduling::PostThinkingSampling& post_thinking) {
    Impl& state = *impl_;
    runtime::ScopedJaLangMixTables langmix(state.langmix_);
    runtime::ScopedLogitBiasTables logit_bias(state.logit_bias_);
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->submit(std::move(input_ids), max_new_tokens, sampling, true,
                                  thinking, post_thinking);
}

Status ComputeSession::set_structured_dflash(uint64_t id, bool delayed,
                                             int32_t close_token) {
    return impl_->batcher_->set_structured_dflash(id, delayed, close_token);
}

Status ComputeSession::activate_grammar(uint64_t id) {
    return impl_->batcher_->activate_grammar(id);
}

Status ComputeSession::set_draft_masks(uint64_t id, uint64_t round, const uint32_t* mask,
                                       uint32_t stride, uint32_t valid_prefix) {
    return impl_->batcher_->set_draft_masks(id, round, mask, stride, valid_prefix);
}

Result<runtime::StepResult> ComputeSession::step() {
    Impl& state = *impl_;
    runtime::ScopedJaLangMixTables langmix(state.langmix_);
    runtime::ScopedLogitBiasTables logit_bias(state.logit_bias_);
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->step();
}

bool ComputeSession::has_pending() const {
    return impl_->batcher_ != nullptr && impl_->batcher_->has_pending();
}

bool ComputeSession::has_active_requests() const {
    if (impl_->batcher_ == nullptr) return false;
    return impl_->batcher_->active_count() != 0u || impl_->batcher_->queued_count() != 0u;
}

RequestView ComputeSession::request(uint64_t id) const {
    RequestView view;
    if (impl_->batcher_ == nullptr) return view;
    const runtime::RuntimeRequest* request = impl_->batcher_->request(id);
    if (request == nullptr) return view;
    view.found = true;
    view.state = request->state;
    view.finish_reason = request->finish_reason;
    view.generated = request->generated.data();
    view.generated_size = request->generated.size();
    view.input_tokens = request->input_tokens.data();
    view.input_tokens_size = request->input_tokens.size();
    view.sequence_position = request->sequence.position;
    view.restored_tokens = request->restored_tokens;
    view.restore_tier = request->restore_tier;
    view.restore_ms = request->restore_ms;
    view.generated_tokens = request->generated_tokens;
    view.dflash_used = request->dflash_used;
    view.dflash_stats = &request->dflash_stats;
    view.structured_dflash = request->structured_dflash;
    view.draft_mask_state = request->draft_mask_state;
    view.draft_round_id = request->draft_round_id;
    view.pending_drafts = request->pending_drafts.data();
    view.pending_drafts_size = request->pending_drafts.size();
    view.prefill_ms = request->prefill_ms;
    view.hold_emitted = request->muse_guard.should_hold_emitted(request->generated_tokens);
    view.error_message = request->error_message.c_str();
    return view;
}

Status ComputeSession::set_external_request_id(uint64_t id,
                                               int64_t external_request_id) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->set_external_request_id(id, external_request_id);
}

Status ComputeSession::set_ignore_eos(uint64_t id, bool ignore_eos) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->set_ignore_eos(id, ignore_eos);
}

Status ComputeSession::set_prefix_cache_save_hint(uint64_t id, uint32_t hint_position) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->set_prefix_cache_save_hint(id, hint_position);
}

Status ComputeSession::set_multimodal_prefill(
    uint64_t id,
    std::shared_ptr<runtime::MultimodalPrefillState> mm,
    int32_t mrope_delta) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->set_multimodal_prefill(id, std::move(mm), mrope_delta);
}

Status ComputeSession::cancel_all() {
    if (impl_->batcher_ == nullptr) {
        return Status::make_ok();
    }
    return impl_->batcher_->cancel_all();
}

Status ComputeSession::mount_muse_kv_bank() {
    Impl& state = *impl_;
    std::vector<shelf::muse_glimmer::MuseKvBankMountTarget> targets;
    uint32_t page_toks = 16u;
    if (state.tp_coordinator_ != nullptr) {
        const Status rst = state.tp_coordinator_->release_resident_decode();
        if (!rst.ok()) return rst;
        const int tp_n = state.tp_coordinator_->tp_size();
        targets.reserve(static_cast<std::size_t>(tp_n));
        for (int r = 0; r < tp_n; ++r) {
            auto& rank = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            if (!rank.local().kv_pool_ready()) {
                return Status::invalid_state("kv_bank: tp rank kv_pool not ready", __FILE__, __LINE__);
            }
            if (r == 0) page_toks = std::max<uint32_t>(1u, rank.kv_pool().page_tokens());
            targets.push_back(shelf::muse_glimmer::MuseKvBankMountTarget{
                &rank.kv_pool(), rank.device_id(), rank.stream(),
                static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(tp_n)});
        }
    } else {
        if (!state.local_.kv_pool_ready()) {
            return Status::invalid_state("kv_bank: kv_pool not ready", __FILE__, __LINE__);
        }
        if (state.local_.executor_ready()) {
            const Status rst = state.local_.executor().release_resident_decode();
            if (!rst.ok()) return rst;
        }
        page_toks = std::max<uint32_t>(1u, state.local_.kv_pool().page_tokens());
        const int dev = state.config_.devices.empty() ? 0 : state.config_.devices.front();
        targets.push_back(shelf::muse_glimmer::MuseKvBankMountTarget{
            &state.local_.kv_pool(), dev, state.stream_, 0u, 1u});
    }
    uint32_t pre_seq = 1u;
    uint32_t pre_len = 4096u;
    uint32_t pre_rows = 8192u;
    sidecar_prealloc_bounds(pre_seq, pre_len, pre_rows);
    const uint32_t pre_stride = (pre_len + page_toks - 1u) / page_toks;
    return shelf::muse_glimmer::global_muse_kv_bank().mount_ranks(
        targets, pre_seq, pre_stride, pre_rows);
}

Status ComputeSession::mount_muse_kv_bank_chunks(const std::vector<std::uint64_t>& chunk_ids) {
    Impl& state = *impl_;
    auto& bank = shelf::muse_glimmer::global_muse_kv_bank();
    if (bank.mounted_matches(chunk_ids)) {
        return Status::make_ok();
    }
    uint32_t pre_seq = 1u;
    uint32_t pre_len = 4096u;
    uint32_t pre_rows = 8192u;
    sidecar_prealloc_bounds(pre_seq, pre_len, pre_rows);
    if (state.tp_coordinator_ != nullptr) {
        const Status rst = state.tp_coordinator_->release_resident_decode();
        if (!rst.ok()) return rst;
        if (chunk_ids.empty()) {
            return bank.unmount_all();
        }
        const int tp_n = state.tp_coordinator_->tp_size();
        std::vector<shelf::muse_glimmer::MuseKvBankMountTarget> targets;
        targets.reserve(static_cast<std::size_t>(tp_n));
        uint32_t page_toks = 16u;
        for (int r = 0; r < tp_n; ++r) {
            auto& rank = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            if (!rank.local().kv_pool_ready()) {
                return Status::invalid_state("kv_bank: tp rank kv_pool not ready", __FILE__, __LINE__);
            }
            if (r == 0) page_toks = std::max<uint32_t>(1u, rank.kv_pool().page_tokens());
            targets.push_back(shelf::muse_glimmer::MuseKvBankMountTarget{
                &rank.kv_pool(), rank.device_id(), rank.stream(),
                static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(tp_n)});
        }
        const uint32_t pre_stride = (pre_len + page_toks - 1u) / page_toks;
        return bank.mount_chunks_ranks(targets, chunk_ids, pre_seq, pre_stride, pre_rows);
    }
    if (!state.local_.kv_pool_ready()) {
        return Status::invalid_state("kv_bank: kv_pool not ready", __FILE__, __LINE__);
    }
    if (state.local_.executor_ready()) {
        const Status rst = state.local_.executor().release_resident_decode();
        if (!rst.ok()) return rst;
    }
    if (chunk_ids.empty()) {
        return bank.unmount(&state.local_.kv_pool());
    }
    const int dev = state.config_.devices.empty() ? 0 : state.config_.devices.front();
    const uint32_t page_toks = std::max<uint32_t>(1u, state.local_.kv_pool().page_tokens());
    const uint32_t pre_stride = (pre_len + page_toks - 1u) / page_toks;
    return bank.mount_chunks(
        state.local_.kv_pool(), dev, state.stream_, chunk_ids, pre_seq, pre_stride, pre_rows);
}

Status ComputeSession::unmount_muse_kv_bank() {
    Impl& state = *impl_;
    if (state.tp_coordinator_ != nullptr) {
        const Status rst = state.tp_coordinator_->release_resident_decode();
        if (!rst.ok()) return rst;
        return shelf::muse_glimmer::global_muse_kv_bank().unmount_all();
    }
    if (state.local_.executor_ready()) {
        const Status rst = state.local_.executor().release_resident_decode();
        if (!rst.ok()) return rst;
    }
    auto* pool = state.local_.kv_pool_ready() ? &state.local_.kv_pool() : nullptr;
    return shelf::muse_glimmer::global_muse_kv_bank().unmount(pool);
}

Status ComputeSession::clear_muse_kv_bank() {
    Impl& state = *impl_;
    if (state.tp_coordinator_ != nullptr) {
        const Status rst = state.tp_coordinator_->release_resident_decode();
        if (!rst.ok()) return rst;
        return shelf::muse_glimmer::global_muse_kv_bank().clear_all();
    }
    if (state.local_.executor_ready()) {
        const Status rst = state.local_.executor().release_resident_decode();
        if (!rst.ok()) return rst;
    }
    auto* pool = state.local_.kv_pool_ready() ? &state.local_.kv_pool() : nullptr;
    return shelf::muse_glimmer::global_muse_kv_bank().clear(pool);
}

Status ComputeSession::cancel(uint64_t id) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->cancel(id);
}

Status ComputeSession::retire(uint64_t id) {
    Impl& state = *impl_;
    if (state.batcher_ == nullptr) {
        return Status::invalid_state("runtime not initialized", __FILE__, __LINE__);
    }
    return state.batcher_->retire(id);
}

Status ComputeSession::release_requests() {
    Impl& state = *impl_;
    Status first_error = Status::make_ok();
    if (state.batcher_ != nullptr) {
        Status st = state.batcher_->cancel_all();
        if (!st.ok() && first_error.ok()) first_error = st;
        state.batcher_->set_prefix_cache(nullptr);
        state.batcher_->set_vision_encoder({});
    }

    if (state.prefix_cache_.has_value()) {
        Status st = state.prefix_cache_->shutdown();
        if (!st.ok() && first_error.ok()) first_error = st;
        state.prefix_cache_.reset();
    }
    state.batcher_.reset();

    return first_error;
}

Status ComputeSession::shutdown() {
    Impl& state = *impl_;
    runtime::ScopedJaLangMixTables langmix(state.langmix_);
    if (state.shutdown_) {
        return Status::make_ok();
    }
    Status first_error = Status::make_ok();

    if (state.tp_coordinator_ != nullptr) {
        const auto st = state.tp_coordinator_->release_resident_decode();
        if (!st.ok()) return st;
    }
    if (state.local_.executor_ready()) {
        const auto st = state.local_.executor().release_resident_decode();
        if (!st.ok()) return st;
    }
    first_error = release_requests();
    {
        const Status kfst = shutdown_muse_kv_fork_scratch(state.kv_fork_scratch_);
        if (!kfst.ok() && first_error.ok()) first_error = kfst;
    }
    {
        const Status kbst = shelf::muse_glimmer::global_muse_kv_bank().shutdown();
        if (!kbst.ok() && first_error.ok()) first_error = kbst;
    }
    state.vision_encoder_.reset();
    state.vision_available_ = false;

    if (state.tp_coordinator_ != nullptr) {
        for (int r = 0; r < state.tp_coordinator_->tp_size(); ++r) {
            auto& rank = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            if (!rank.local().kv_pool_ready() || !rank.kv_pool().is_tiered()) continue;
            fprintf(stderr, "kv l2 shutdown [rank=%d]: used_pages=%u cached_pages=%u\n",
                    r, rank.kv_pool().num_used_pages(), rank.kv_pool().num_cached_pages());
            if (!rank.kv_pool().has_far_lru()) continue;
            auto scope = shelf::gpu::ScopedDevice::create(rank.device_id());
            if (!scope.ok()) continue;
            const auto lru_res = rank.kv_pool().read_far_lru_stats(rank.stream());
            if (lru_res.ok() && lru_res.value().total_lookups > 0u) {
                const auto& st = lru_res.value();
                const double rate = 100.0 * static_cast<double>(st.hits) /
                                    static_cast<double>(st.total_lookups);
                fprintf(stderr,
                        "kv l2 far-lru stats [rank=%d]: lookups=%llu hits=%llu (%.2f%%) misses=%llu overflows=%llu\n",
                        r,
                        static_cast<unsigned long long>(st.total_lookups),
                        static_cast<unsigned long long>(st.hits),
                        rate,
                        static_cast<unsigned long long>(st.misses),
                        static_cast<unsigned long long>(st.overflow_fallbacks));
                fflush(stderr);
            }
        }
        Status st = state.tp_coordinator_->shutdown();
        if (!st.ok() && first_error.ok()) first_error = st;
        state.tp_coordinator_ = nullptr;
        state.borrowed_local_ = nullptr;
        state.tp_group_.reset();
    }
    if (state.local_.kv_pool_ready() && state.local_.kv_pool().has_far_lru()) {
        const auto lru_res = state.local_.kv_pool().read_far_lru_stats(state.stream_);
        if (lru_res.ok() && lru_res.value().total_lookups > 0u) {
            const auto& st = lru_res.value();
            const double rate = 100.0 * static_cast<double>(st.hits) /
                                static_cast<double>(st.total_lookups);
            fprintf(stderr,
                    "kv l2 far-lru stats: lookups=%llu hits=%llu (%.2f%%) misses=%llu overflows=%llu\n",
                    static_cast<unsigned long long>(st.total_lookups),
                    static_cast<unsigned long long>(st.hits),
                    rate,
                    static_cast<unsigned long long>(st.misses),
                    static_cast<unsigned long long>(st.overflow_fallbacks));
            fflush(stderr);
        }
    }
    Status local_st = state.local_.shutdown();
    if (!local_st.ok() && first_error.ok()) first_error = local_st;
    state.clef_head_.reset();
    state.model_.reset();
    state.borrowed_model_ = nullptr;
    state.langmix_.reset();
    Status bias_st = runtime::release_logit_bias_tables(state.logit_bias_);
    if (!bias_st.ok() && first_error.ok()) first_error = bias_st;

    if (state.memory_.has_value()) {
        Status st = state.memory_->shutdown();
        if (!st.ok() && first_error.ok()) first_error = st;
    }
    state.arena_ = nullptr;
    state.stream_ = nullptr;

    state.shutdown_ = true;
    return first_error;
}

bool ComputeSession::is_shutdown() const noexcept { return impl_->shutdown_; }

const ComputeConfig& ComputeSession::config() const noexcept { return impl_->config_; }

double ComputeSession::model_load_ms() const noexcept { return impl_->model_load_ms_; }

uint32_t ComputeSession::max_num_batched_tokens() const noexcept {
    return impl_->exec_max_tokens_;
}

bool ComputeSession::dflash2_host_token_ids() const noexcept {
    return impl_->config_.dflash2_host_token_ids;
}

bool ComputeSession::dflash2_batcher_active() const noexcept {
    return impl_->batcher_ != nullptr && impl_->batcher_->dflash2_available();
}

bool ComputeSession::prefix_cache_active() const noexcept {
    return impl_->prefix_cache_.has_value();
}

uint32_t ComputeSession::prefix_cache_checkpoints() const noexcept {
    if (impl_->prefix_cache_.has_value()) {
        return impl_->prefix_cache_->checkpoints();
    }
    return 0u;
}

bool ComputeSession::prefix_cache_checkpoints_auto() const noexcept {
    if (impl_->prefix_cache_.has_value()) {
        return impl_->prefix_cache_->checkpoints_auto();
    }
    return impl_->config_.prefix_cache_checkpoints == 0u;
}

runtime::PrefixCachePolicy ComputeSession::prefix_cache_policy() const noexcept {
    if (impl_->prefix_cache_.has_value()) {
        return impl_->prefix_cache_->policy();
    }
    return impl_->config_.prefix_cache_policy;
}

std::size_t ComputeSession::prefix_cache_host_bytes() const noexcept {
    if (impl_->prefix_cache_.has_value()) {
        return impl_->prefix_cache_->reserved_bytes();
    }
    return 0u;
}

bool ComputeSession::kv_tier_active() const noexcept {
    return impl_->prefix_cache_.has_value() && impl_->prefix_cache_->kv_tier_active();
}

Result<std::size_t> ComputeSession::drain_kv_tier_l2_to_l3() {
    if (!impl_->prefix_cache_.has_value()) {
        return Status::invalid_state("prefix cache is not active", __FILE__, __LINE__);
    }
    return impl_->prefix_cache_->drain_tier_l2_to_l3();
}

Status ComputeSession::evict_hot_prefix_cache() {
    if (!impl_->prefix_cache_.has_value()) {
        return Status::invalid_state("prefix cache is not active", __FILE__, __LINE__);
    }
    return impl_->prefix_cache_->evict_all_hot(impl_->stream());
}

std::shared_ptr<runtime::KvTierAdapter> ComputeSession::kv_tier_adapter() const noexcept {
    if (!impl_->prefix_cache_.has_value()) return nullptr;
    return impl_->prefix_cache_->kv_tier_adapter();
}

Result<runtime::KvTierStats> ComputeSession::kv_tier_stats() const {
    if (!impl_->prefix_cache_.has_value()) {
        return Status::invalid_state("prefix cache is not active", __FILE__, __LINE__);
    }
    return impl_->prefix_cache_->kv_tier_stats();
}

runtime::PrefixCacheStats ComputeSession::prefix_cache_stats() const {
    if (!impl_->prefix_cache_.has_value()) {
        return runtime::PrefixCacheStats{};
    }
    return impl_->prefix_cache_->stats();
}

runtime::OnlineNgramStats ComputeSession::ngram_stats() const noexcept {
    if (impl_ == nullptr || impl_->batcher_ == nullptr) {
        return runtime::OnlineNgramStats{};
    }
    return impl_->batcher_->ngram_stats();
}

std::string ComputeSession::prefix_cache_error() const {
    return impl_->prefix_cache_error_;
}

scheduling::KVCapacitySnapshot ComputeSession::kv_capacity_snapshot() const {
    if (impl_->batcher_ == nullptr) {
        return {};
    }
    return impl_->batcher_->kv_capacity_snapshot();
}

bool ComputeSession::far_lru_active() const noexcept {
    if (!impl_ || impl_->shutdown_) {
        return false;
    }
    if (impl_->borrowed_local_ != nullptr) {
        return impl_->borrowed_local_->kv_pool_ready() && impl_->borrowed_local_->kv_pool().has_far_lru();
    }
    if (!impl_->local_.kv_pool_ready()) {
        return false;
    }
    return impl_->local_.kv_pool().has_far_lru();
}

Result<state::FarLruStats> ComputeSession::far_lru_stats() const {
    if (!impl_ || impl_->shutdown_) {
        return state::FarLruStats{};
    }
    if (impl_->borrowed_local_ != nullptr) {
        if (!impl_->borrowed_local_->kv_pool_ready()) return state::FarLruStats{};
        auto scope = shelf::gpu::ScopedDevice::create(impl_->borrowed_local_->device_id());
        if (!scope.ok()) return scope.status();
        return impl_->borrowed_local_->kv_pool().read_far_lru_stats(impl_->borrowed_local_->stream());
    }
    if (!impl_->local_.kv_pool_ready()) {
        return state::FarLruStats{};
    }
    return impl_->local_.kv_pool().read_far_lru_stats(impl_->stream_);
}

std::size_t ComputeSession::queued_request_count() const noexcept {
    return impl_->batcher_ == nullptr ? 0 : impl_->batcher_->queued_count();
}

bool ComputeSession::systemone_active() const noexcept {
    return impl_->clef_head_ != nullptr;
}

bool ComputeSession::vision_gpu_active() const noexcept {
    return impl_->vision_encoder_ != nullptr;
}

uint32_t ComputeSession::clef_max_prompt_tokens() const noexcept {
    return impl_->clef_head_ != nullptr ? impl_->clef_head_->max_prompt_tokens() : 0u;
}

Result<runtime::ClefDecideResult> ComputeSession::clef_decide(
    const runtime::ClefDecideRequest& request) {
    Impl& state = *impl_;
    if (state.shutdown_) {
        return Status::invalid_state("ComputeSession is shut down", __FILE__, __LINE__);
    }
    if (state.clef_head_ == nullptr) {
        return Status::unsupported("systemone joint_head is not available on this model",
                                   __FILE__, __LINE__);
    }
    const std::size_t vocab = model_info().vocab_size;
    Status st = state.clef_head_->validate_request(request, vocab);
    if (!st.ok()) return st;

    const auto& lm_head = state.model().lm_head();
    if (lm_head.encoding != weights::MatrixEncoding::Bf16) {
        return Status::unsupported("Clef-2 requires BF16 lm_head.weight", __FILE__, __LINE__);
    }
    const auto* lm_head_ptr =
        static_cast<const bf16_t*>(weights::matrix_payload(lm_head));
    if (lm_head_ptr == nullptr || lm_head.rows < vocab ||
        lm_head.cols != state.clef_head_->hidden_size()) {
        return Status::invalid_state("invalid Clef lm_head payload or dimensions", __FILE__, __LINE__);
    }

    auto& executor = state.executor();
    const std::uint32_t seq_len = static_cast<std::uint32_t>(request.input_ids.size());
    const std::uint32_t page_tokens = state.config_.page_tokens;

    auto seq_res = state::create_paged_sequence_state(
        state.slot_pool(), executor.state_pools, state.kv_pool(),
        state.config_.max_seq_len, state.stream());
    if (!seq_res.ok()) return seq_res.status();
    state::PagedSequenceState seq = seq_res.release();
    struct SeqGuard {
        state::PagedSequenceState& seq;
        hipStream_t stream;
        bool active = true;
        ~SeqGuard() { if (active) (void)state::release_paged_sequence_state(seq, stream); }
    } seq_guard{seq, state.stream()};

    std::vector<std::uint32_t> u32_tokens;
    std::vector<std::uint32_t> cached_slots;
    std::uint32_t restored_tokens = 0u;
    std::uint32_t save_checkpoint_pos = 0u;

    const bool use_prefix =
        state.prefix_cache_.has_value() && state.clef_head_->hidden_cache_enabled() &&
        page_tokens != 0u;
    if (use_prefix) {
        u32_tokens.resize(seq_len);
        for (std::uint32_t i = 0u; i < seq_len; ++i) {
            u32_tokens[i] = static_cast<std::uint32_t>(request.input_ids[i]);
        }
        const runtime::PrefixHit hit = state.prefix_cache_->lookup(u32_tokens);
        if (hit.hit() && hit.state_position > 0u && hit.state_position < seq_len &&
            (hit.state_position % page_tokens) == 0u) {
            const std::uint32_t hit_pages = hit.state_position / page_tokens;
            if (state.clef_head_->lookup_cached_prefix(
                    request.input_ids, page_tokens, hit_pages, cached_slots)) {
                auto restored = state.prefix_cache_->try_restore(
                    hit.entry_id, seq, state.stream());
                if (!restored.ok()) return restored.status();
                if (restored.value()) {
                    restored_tokens = hit.state_position;
                    if (executor.external_prefix_restore) {
                        st = executor.external_prefix_restore(
                            seq.slot,
                            std::span<const std::int32_t>(request.input_ids.data(), restored_tokens));
                        if (!st.ok()) return st;
                    }
                }
            }
        }
        if (request.prefix_cache_save_hint != 0u &&
            state.prefix_cache_->strategy() == runtime::PrefixCacheStrategy::Radix) {
            const std::uint32_t aligned =
                (request.prefix_cache_save_hint / page_tokens) * page_tokens;
            if (aligned >= state.prefix_cache_->min_prefix_tokens() &&
                aligned > restored_tokens && aligned < seq_len) {
                save_checkpoint_pos = aligned;
            }
        }
    }

    if (restored_tokens > 0u) {
        st = state.clef_head_->gather_cached_pages(cached_slots, state.stream());
        if (!st.ok()) return st;
    }

    std::uint32_t pos = restored_tokens;
    const std::uint32_t chunk_cap = std::max<std::uint32_t>(1u, state.exec_max_tokens_);
    while (pos < seq_len) {
        std::uint32_t chunk_end = std::min<std::uint32_t>(seq_len, pos + chunk_cap);
        if (save_checkpoint_pos > pos && save_checkpoint_pos < chunk_end) {
            chunk_end = save_checkpoint_pos;
        }
        const std::uint32_t chunk_len = chunk_end - pos;

        scheduling::ScheduledRequest req_item{};
        req_item.sequence = &seq;
        req_item.handle = seq.request_handle();
        req_item.execution_class = runtime::ExecutionClass::PREFILL;
        req_item.token_begin = 0u;
        req_item.num_tokens = chunk_len;
        req_item.prefix_tokens = pos;
        req_item.compute_logits = false;
        req_item.sample = false;
        req_item.num_output_rows = 1u;

        scheduling::ScheduledBatch batch{};
        batch.token_ids = request.input_ids.data() + pos;
        batch.token_ids_location = scheduling::TokenIdsLocation::Host;
        batch.requests = std::span<const scheduling::ScheduledRequest>(&req_item, 1u);
        batch.num_tokens = chunk_len;
        batch.num_requests = 1u;
        batch.num_prefill_requests = 1u;

        auto exec_out = runtime::execute_batch(executor, batch, state.stream());
        if (!exec_out.ok()) return exec_out.status();

        st = state.clef_head_->normalize_hidden_chunk(
            exec_out.value().token_hidden.data<bf16_t>(), pos, chunk_len, state.stream());
        if (!st.ok()) return st;

        if (use_prefix && save_checkpoint_pos != 0u && chunk_end == save_checkpoint_pos) {
            const std::uint32_t first_new_page = restored_tokens / page_tokens;
            const std::uint32_t save_pages = save_checkpoint_pos / page_tokens;
            if (save_pages > first_new_page) {
                st = state.clef_head_->store_cached_pages(
                    request.input_ids, page_tokens, first_new_page,
                    save_pages - first_new_page, state.stream());
                if (!st.ok()) return st;
            }
            const std::vector<std::uint32_t> save_tokens(
                u32_tokens.begin(), u32_tokens.begin() + save_checkpoint_pos);
            st = state.prefix_cache_->save_input_boundary(
                seq, save_tokens, save_checkpoint_pos, state.stream());
            if (!st.ok()) return st;
        }
        pos = chunk_end;
    }

    double head_ms = 0.0;
    auto logits_res = state.clef_head_->forward_normalized(
        seq_len, request, lm_head_ptr, vocab, state.stream(), &head_ms);
    if (!logits_res.ok()) return logits_res.status();

    st = state::release_paged_sequence_state(seq, state.stream());
    seq_guard.active = false;
    if (!st.ok()) return st;
    runtime::ClefDecideResult result;
    result.logits = logits_res.release();
    result.prompt_tokens = seq_len;
    result.restored_tokens = restored_tokens;
    result.prefill_tokens = seq_len - restored_tokens;
    result.head_ms = head_ms;
    return result;
}

models::ModelInfo ComputeSession::model_info() const {
    return models::make_model_info(impl_->model());
}

PoolUsage ComputeSession::pool_usage() const {
    PoolUsage usage;
    const Impl& state = *impl_;
    usage.arena_used_bytes = state.arena().used();
    usage.arena_committed_bytes = state.arena().committed();
    usage.arena_capacity_bytes = state.arena().capacity();
    usage.kv_reserved_bytes = state.kv_pool().reserved_bytes();
    usage.kv_used_pages = state.kv_pool().num_used_pages();
    usage.kv_total_pages = state.kv_pool().num_pages();
    usage.sequence_used_slots = state.slot_pool().num_used_slots();
    usage.gdn_used_slots = state.gdn_pool().num_used_slots();
    return usage;
}

MemoryDebugInfo ComputeSession::memory_debug() {
    Impl& state = *impl_;
    MemoryDebugInfo info;
    info.has_dense_weight_view = models::has_dense_weight_view(state.model());
    info.dense_weights = models::dense_weight_bytes(state.model());
    runtime::Executor& executor = state.executor();
    info.row_bucket_workspace_bytes.assign(runtime::kRowBucketCount, executor.direct_workspace_bytes);
    info.staging_device_bytes = 0u;
    info.staging_host_bytes = executor.dispatch_staging_bytes;
    info.execution_workspace_bytes = executor.execution_workspace.allocation_bytes();
    info.gdn_state_bytes = state.gdn_pool().reserved_bytes();
    return info;
}

bool ComputeSession::has_target_hidden_taps() const noexcept {
    return impl_->executor().config.target_hidden_tap_count > 0;
}

Status ComputeSession::begin_parallel_case(const ComputeConfig& config) {
    Impl& state = *impl_;
    if (state.parallel_case_marks_.empty() || state.batcher_ || state.shutdown_) {
        return Status::invalid_state("parallel case runtime is unavailable", __FILE__, __LINE__);
    }
    state.config_.ngram = config.ngram;
    state.config_.mtp = config.mtp;
    state.config_.mtp_window = config.mtp_window;
    state.config_.mtp_sink = config.mtp_sink;
    state.config_.draft_config_ready = config.draft_config_ready;
    state.config_.prefix_cache = config.prefix_cache;
    state.config_.prefill_decode_interval = config.prefill_decode_interval;
    state.exec_max_tokens_ = std::min(config.max_num_batched_tokens,
                                       state.executor().config.max_batch_rows);
    state.config_.max_num_batched_tokens = state.exec_max_tokens_;
    state.config_.dflash2_max_sessions = config.dflash2_max_sessions;
    return initialize_parallel_requests();
}

Status ComputeSession::sync_all_ranks() const {
    const Impl& state = *impl_;
    if (state.tp_coordinator_ != nullptr) {
        const int n = state.tp_coordinator_->tp_size();
        for (int r = 0; r < n; ++r) {
            auto& rank = state.tp_coordinator_->rank(static_cast<std::size_t>(r));
            auto device = gpu::ScopedDevice::create(rank.device_id());
            if (!device.ok()) return device.status();
            hipError_t err = hipStreamSynchronize(rank.stream());
            if (err != hipSuccess) {
                return Status::hip_error("hipStreamSynchronize", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    }
    return synchronize();
}

Status ComputeSession::finish_parallel_case() {
    Impl& state = *impl_;
    if (state.parallel_case_marks_.empty() || state.shutdown_) {
        return Status::invalid_state("parallel case runtime is unavailable", __FILE__, __LINE__);
    }
    Status st = sync_all_ranks();
    if (!st.ok()) return st;
    st = release_requests();
    if (!st.ok()) return st;
    for (std::size_t r = 0; r < state.parallel_case_marks_.size(); ++r) {
        auto& rank = state.tp_coordinator_->rank(r);
        auto device = gpu::ScopedDevice::create(rank.device_id());
        if (!device.ok()) return device.status();
        st = runtime::executor_clear_graphs(rank.executor());
        if (!st.ok()) return st;
        st = rank.arena().rewind(state.parallel_case_marks_[r], rank.stream());
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

runtime::TpCoordinator* ComputeSession::tp_coordinator() noexcept {
    return impl_ != nullptr ? impl_->tp_coordinator_ : nullptr;
}

Status ComputeSession::synchronize() const {
    const hipError_t error = hipStreamSynchronize(impl_->stream());
    if (error != hipSuccess) {
        return Status::hip_error("hipStreamSynchronize", hipGetErrorString(error), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status ComputeSession::copy_logits(std::vector<float>& out, std::size_t& rows,
                                   std::size_t row_limit) {
    if (impl_->config_.sampled_ids_only)
        return Status::invalid_state("session returns sampled IDs only", __FILE__, __LINE__);
    const auto& logits = impl_->executor().logits;
    const std::size_t vocab = impl_->model().runtime_info().vocab_size;
    const std::size_t logits_stride = logits.ndim() == 2 ? logits.strides_data()[0] : 0;
    if (logits.ndim() != 2 || logits.dim(1) < vocab || logits_stride < vocab ||
        logits.element_size() != sizeof(float)) {
        char message[256];
        std::snprintf(
            message, sizeof(message),
            "unexpected logits shape ndim=%zu dim0=%zu dim1=%zu elem=%zu (vocab=%zu)",
            logits.ndim(), logits.ndim() > 0 ? logits.dim(0) : 0,
            logits.ndim() > 1 ? logits.dim(1) : 0, logits.element_size(), vocab);
        return Status::invalid_state(message, __FILE__, __LINE__);
    }
    rows = std::min(row_limit, static_cast<std::size_t>(logits.dim(0)));
    out.resize(rows * vocab);
    if (rows == 0u) return Status::make_ok();
    const hipError_t error = logits_stride == vocab
        ? hipMemcpy(out.data(), logits.data<float>(),
                    out.size() * sizeof(float), hipMemcpyDeviceToHost)
        : hipMemcpy2D(out.data(), vocab * sizeof(float),
                      logits.data<float>(), logits_stride * sizeof(float),
                      vocab * sizeof(float), rows, hipMemcpyDeviceToHost);
    if (error != hipSuccess) {
        return Status::hip_error(logits_stride == vocab ? "hipMemcpy" : "hipMemcpy2D",
                                 hipGetErrorString(error), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ComputeSession::copy_hidden(std::size_t which, std::vector<float>& out,
                                   std::size_t& rows, std::size_t& cols) {
    runtime::Executor& executor = impl_->executor();
    const auto& tensor = which == 0 ? executor.output_hidden : executor.token_hidden;
    if (tensor.ndim() != 2 || tensor.element_size() != sizeof(std::uint16_t)) {
        return Status::invalid_state("hidden tensor has an unexpected shape", __FILE__,
                                     __LINE__);
    }
    rows = tensor.dim(0);
    cols = tensor.dim(1);
    std::vector<std::uint16_t> raw(rows * cols);
    const hipError_t error = hipMemcpy(raw.data(), tensor.data<void>(),
                                       raw.size() * sizeof(std::uint16_t),
                                       hipMemcpyDeviceToHost);
    if (error != hipSuccess) {
        return Status::hip_error("hipMemcpy", hipGetErrorString(error), __FILE__, __LINE__);
    }
    out.resize(raw.size());
    for (std::size_t index = 0; index < raw.size(); ++index) {
        const std::uint32_t bits = static_cast<std::uint32_t>(raw[index]) << 16;
        std::memcpy(&out[index], &bits, sizeof(float));
    }
    return Status::make_ok();
}

Status ComputeSession::copy_target_hidden(std::size_t index, std::vector<float>& out,
                                          std::size_t& rows, std::size_t& cols,
                                          std::size_t& layer) {
    runtime::Executor& executor = impl_->executor();
    if (index >= executor.config.target_hidden_tap_count) {
        return Status::out_of_range("target hidden tap index out of range", __FILE__,
                                    __LINE__);
    }
    const auto& tensor = executor.dflash_target_hidden[index];
    layer = executor.config.target_hidden_taps[index];
    if (tensor.ndim() != 2 || tensor.element_size() != sizeof(std::uint16_t)) {
        return Status::invalid_state("target hidden tensor has an unexpected shape",
                                     __FILE__, __LINE__);
    }
    rows = tensor.dim(0);
    cols = tensor.dim(1);
    std::vector<std::uint16_t> raw(rows * cols);
    const hipError_t error = hipMemcpy(raw.data(), tensor.data<void>(),
                                       raw.size() * sizeof(std::uint16_t),
                                       hipMemcpyDeviceToHost);
    if (error != hipSuccess) {
        return Status::hip_error("hipMemcpy", hipGetErrorString(error), __FILE__, __LINE__);
    }
    out.resize(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
    return Status::make_ok();
}

void ComputeSession::sidecar_prealloc_bounds(
    uint32_t& max_sequences,
    uint32_t& max_seq_len,
    uint32_t& max_batch_rows) const noexcept {
    max_sequences = 1u;
    max_seq_len = 4096u;
    max_batch_rows = 8192u;
    if (!impl_) return;
    Impl& state = *impl_;
    max_sequences = std::max<uint32_t>(1u, state.config_.max_concurrent_requests);
    max_seq_len = std::max<uint32_t>(4096u, state.config_.max_seq_len);
    max_batch_rows = std::max<uint32_t>(state.exec_max_tokens_, 8192u);
    if (state.local_.executor_ready()) {
        const auto& ex = state.local_.executor();
        max_batch_rows = std::max(max_batch_rows, ex.config.max_batch_rows);
        if (ex.sequence_pool != nullptr) {
            const auto bt = ex.sequence_pool->device_view();
            max_sequences = std::max(max_sequences, bt.max_sequences);
            const uint32_t page_toks = ex.kv_pool != nullptr
                ? std::max<uint32_t>(1u, ex.kv_pool->page_tokens())
                : 16u;
            max_seq_len = std::max(
                max_seq_len,
                (bt.block_table_stride + shelf::muse_glimmer::kKvBankPreallocMaxPages) * page_toks);
        }
    }
    if (state.tp_coordinator_ != nullptr && state.tp_coordinator_->tp_size() > 0) {
        auto& rank0 = state.tp_coordinator_->rank(0u);
        const auto bt = rank0.sequence_pool().device_view();
        max_sequences = std::max(max_sequences, bt.max_sequences);
        const uint32_t page_toks = std::max<uint32_t>(1u, rank0.kv_pool().page_tokens());
        max_seq_len = std::max(
            max_seq_len,
            (bt.block_table_stride + shelf::muse_glimmer::kKvBankPreallocMaxPages) * page_toks);
        max_batch_rows = std::max(max_batch_rows, rank0.executor().config.max_batch_rows);
    }
}

Status ComputeSession::release_resident_decode() noexcept {
    if (!impl_) return Status::make_ok();
    if (impl_->tp_coordinator_ != nullptr) {
        return impl_->tp_coordinator_->release_resident_decode();
    }
    if (impl_->local_.executor_ready()) {
        return impl_->local_.executor().release_resident_decode();
    }
    return Status::make_ok();
}

}  // namespace engine
}  // namespace shelf
