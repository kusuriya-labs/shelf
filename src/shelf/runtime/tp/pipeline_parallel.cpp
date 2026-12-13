#include <shelf/runtime/tp/pipeline_parallel.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/size_format.h>
#include <shelf/runtime/gdn_state_layout.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/runtime/memory_plan.h>
#include <shelf/runtime/local_runtime_prepare.h>
#include <shelf/runtime/kv_pages.h>
#include <shelf/weights/weight_bytes.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <shelf/runtime/request_handle.h>

#include <algorithm>
#include <cstdio>
#include <span>
#include <sstream>
#include <utility>

namespace shelf {
namespace runtime {

PipelineStageRuntime::~PipelineStageRuntime() noexcept {
    if (device_id_ >= 0) {
        auto scope = shelf::gpu::ScopedDevice::create(device_id_);
        (void)scope;
        (void)local_.shutdown();
        return;
    }
    (void)local_.shutdown();
}

Result<std::unique_ptr<PipelineStageRuntime>> PipelineStageRuntime::create(
    const PipelineStageRuntimeConfig& config) {
    if (!config.stage.enabled ||
        config.stage.layers.layer_lo >= config.stage.layers.layer_hi) {
        return Status::invalid_argument("invalid pipeline stage", __FILE__, __LINE__);
    }
    if (config.max_scheduled_requests == 0 || config.max_seq_len == 0) {
        return Status::invalid_argument(
            "max_scheduled_requests and max_seq_len must be > 0", __FILE__, __LINE__);
    }

    auto scope = shelf::gpu::ScopedDevice::create(config.device_id);
    if (!scope.ok()) return scope.status();

    std::unique_ptr<PipelineStageRuntime> stage(new PipelineStageRuntime());
    stage->device_id_ = config.device_id;
    stage->stage_ = config.stage;

    if (!config.tp.devices.empty()) {
        TpCoordinatorConfig tp_config = config.tp;
        tp_config.pipeline_stage = config.stage;
        if (tp_config.build_rank_model == nullptr) {
            return Status::invalid_argument(
                "pipeline stage tensor parallel requires a rank model builder",
                __FILE__, __LINE__);
        }
        auto tp_result = TpCoordinator::create(tp_config);
        if (!tp_result.ok()) return tp_result.status();
        stage->tp_ = tp_result.release();
        stage->device_id_ = stage->tp_->rank(0).device_id();
        stage->stream_ = stage->tp_->rank(0).stream();
        stage->kv_budget_bytes_ = stage->tp_->kv_budget_bytes();
        return stage;
    }

    if (config.arena == nullptr || config.stream == nullptr) {
        return Status::invalid_argument(
            "pipeline stage requires a borrowed arena and stream", __FILE__, __LINE__);
    }
    stage->stream_ = config.stream;
    stage->local_.bind(config.device_id, config.stream, *config.arena);

    if (config.build_stage_model == nullptr) {
        return Status::invalid_argument("pipeline stage runtime needs a stage model builder",
                                        __FILE__, __LINE__);
    }
    auto model_result = config.build_stage_model(config.model_dir, config.stage,
                                                 stage->local_.arena(), stage->stream_,
                                                 config.load_options);
    if (!model_result.ok()) return model_result.status();
    stage->model_ = std::move(model_result.value());

    const std::uint32_t max_blocks_per_sequence =
        kv_pages_for_context(config.max_seq_len, config.page_tokens);
    const KvGeometry kv_geometry = stage->model_->kv_geometry();
    const std::uint32_t attention_layers = kv_geometry.num_attention_layers;
    if (attention_layers == 0) {
        return Status::unsupported(
            "pipeline stage has no full-attention layer", __FILE__, __LINE__);
    }
    const std::uint32_t kv_heads = kv_geometry.kv_heads;
    const std::uint32_t head_dim = kv_geometry.head_dim;

    const std::size_t kv_page_bytes = PagedKVPool::page_bytes(
        config.page_tokens, attention_layers, kv_heads, head_dim, config.kv_cache_dtype,
        config.rotg4_kv_format);
    if (kv_page_bytes == 0u) {
        return Status::invalid_state("KV page geometry is zero", __FILE__, __LINE__);
    }

    const state::GdnStatePoolLayout gdn_layout = stage->model_->gdn_layout();

    Status pools = stage->local_.create_state_pools(
        config.max_scheduled_requests, max_blocks_per_sequence, gdn_layout);
    if (!pools.ok()) return pools;

    const std::size_t arena_free_now =
        stage->local_.arena().capacity() - stage->local_.arena().used();
    std::size_t reserved = config.working_set_reserve_bytes;
    ExecutorConfig exec_config;
    exec_config.max_batch_rows = config.max_batch_rows;
    exec_config.max_scheduled_requests = config.max_scheduled_requests;
    exec_config.max_scheduled_output_rows = config.max_scheduled_output_rows;
    exec_config.rope_profile = config.rope_profile;
    exec_config.stage = config.stage;
    exec_config.max_context_tokens = config.max_seq_len + 1u;
    exec_config.pipeline_hidden_width = config.pipeline_hidden_width;
    auto definition_res = stage->model_->build_model_definition(exec_config);
    if (!definition_res.ok()) return definition_res.status();
    auto exec_plan_res =
        plan_executor(std::move(definition_res.value()), config.max_scheduled_requests);
    if (!exec_plan_res.ok()) return exec_plan_res.status();
    ExecutorPlan exec_plan = exec_plan_res.release();
    if (reserved == 0u) {
        reserved = exec_plan.arena_bytes;
        std::fprintf(stderr,
                     "MEMORY_PLAN auto pipeline stage %u..%u: working set reserve %s "
                     "(row bucket %u)\n",
                     config.stage.layers.layer_lo, config.stage.layers.layer_hi,
                     gpu::format_gib(reserved).c_str(),
                     static_cast<unsigned>(config.max_batch_rows));
    }
    if (arena_free_now <= reserved) {
        return Status::insufficient_memory(
            "pipeline stage arena has " + gpu::format_gib(arena_free_now) +
                " free after weights but the runtime reserves " +
                gpu::format_gib(reserved),
            __FILE__, __LINE__);
    }

    MemoryPlanInputs budget_inputs;
    budget_inputs.arena_capacity = stage->local_.arena().capacity();
    budget_inputs.arena_used = stage->local_.arena().used();
    budget_inputs.required_executor_bytes = exec_plan.arena_bytes;
    budget_inputs.explicit_workspace_reserve = config.working_set_reserve_bytes;
    budget_inputs.page_tokens = config.page_tokens;
    budget_inputs.num_attention_layers = attention_layers;
    budget_inputs.kv_heads = kv_heads;
    budget_inputs.head_dim = head_dim;
    budget_inputs.dtype = config.kv_cache_dtype;
    budget_inputs.rotg4_format = config.rotg4_kv_format;
    budget_inputs.explicit_pages = config.kv_pool_pages;
    budget_inputs.requested_context_tokens =
        static_cast<std::uint64_t>(config.max_seq_len) + 1u;
    budget_inputs.allow_auto_shrink_context = config.allow_auto_shrink_context;
    budget_inputs.kv_vram_tokens = config.kv_vram_tokens;
    budget_inputs.kv_vram_sink_tokens = config.kv_vram_sink_tokens;
    budget_inputs.max_concurrent_requests = config.max_scheduled_requests;
    budget_inputs.kv_l2_cache = config.kv_l2_cache;

    runtime::LocalRuntimePrepareRequest prepare_request;
    prepare_request.plan = std::move(exec_plan);
    prepare_request.budget = std::move(budget_inputs);
    prepare_request.topology = MemoryTopology::PipelineParallel;
    prepare_request.resident_target_weights = stage->local_.arena().used();
    auto prepared = prepare_local_runtime(std::move(prepare_request));
    if (!prepared.ok()) return prepared.status();
    const auto& budget = prepared.value().budget;
    if (budget.host_pages != 0u) {
        HostKVMemoryBudget standalone;
        auto& host = config.tp.pipeline_host_budget ? *config.tp.pipeline_host_budget : standalone;
        Status st = host.reserve(budget.host_pages * budget.page_bytes, read_available_host_memory_bytes());
        if (!st.ok()) return st;
    }
    // The inherited page check uses the real ceiling, not the safety-margined decision.
    stage->kv_budget_bytes_ = prepared.value().budget.kv_budget_bytes +
        topology_safety_margin(MemoryTopology::PipelineParallel);

    auto finalized = finalize_local_runtime(
        stage->local_, std::move(prepared.value()), config.max_scheduled_requests,
        max_blocks_per_sequence, gdn_layout, config.page_tokens, attention_layers, kv_heads,
        head_dim, config.kv_cache_dtype, config.rotg4_kv_format);
    if (!finalized.ok()) return finalized.status();

    std::fprintf(stderr,
                 "MEMORY_PLAN pipeline stage %u..%u device=%d executor footprint: %s\n",
                 config.stage.layers.layer_lo, config.stage.layers.layer_hi,
                 config.device_id, gpu::format_gib(finalized.value()).c_str());

    return stage;
}

std::uint32_t PipelineStageRuntime::kv_pool_pages() const {
    if (tp_) return tp_->usable_kv_pages();
    return local_.kv_pool_ready() ? local_.kv_pool().num_pages() : 0u;
}

std::uint32_t PipelineStageRuntime::kv_usable_tokens() const {
    if (tp_) return tp_->usable_kv_tokens();
    auto* self = const_cast<PipelineStageRuntime*>(this);
    const std::uint32_t pages = kv_pool_pages();
    const std::uint32_t tokens_per_page = self->kv_pool().page_tokens();
    if (pages == 0u || tokens_per_page == 0u) return 0u;
    return (pages - 1u) * tokens_per_page;
}

const ModelGeometry& PipelineStageRuntime::geometry() const {
    if (tp_) return const_cast<TpCoordinator*>(tp_.get())->rank(0).geometry();
    return model_->geometry();
}

const KvGeometry& PipelineStageRuntime::kv_geometry() const {
    if (tp_) return const_cast<TpCoordinator*>(tp_.get())->rank(0).kv_geometry();
    return model_->kv_geometry();
}

const state::GdnStatePoolLayout& PipelineStageRuntime::gdn_layout() const {
    if (tp_) return const_cast<TpCoordinator*>(tp_.get())->rank(0).gdn_layout();
    return model_->gdn_layout();
}

const scheduling::StopTokens& PipelineStageRuntime::stop_tokens() const {
    if (tp_) return const_cast<TpCoordinator*>(tp_.get())->rank(0).stop_tokens();
    return model_->stop_tokens();
}

std::size_t PipelineStageRuntime::host_pinned_bytes() const {
    if (tp_) {
        const auto* rank_model = const_cast<TpCoordinator*>(tp_.get())->rank(0).rank_model();
        return rank_model != nullptr ? rank_model->host_pinned_bytes() : 0u;
    }
    return model_->host_pinned_bytes();
}

PipelineParallelCoordinator::~PipelineParallelCoordinator() noexcept {
    for (auto& stage : stages_) stage.reset();
    stages_.clear();
    mirrors_.clear();
    if (!devices_.empty()) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_.front());
        (void)scope;
    }
    if (host_hidden_ != nullptr) {
        shelf::gpu::discard_cleanup_result(hipHostFree(host_hidden_));
        host_hidden_ = nullptr;
    }
    if (host_sampled_ != nullptr) {
        shelf::gpu::discard_cleanup_result(hipHostFree(host_sampled_));
        host_sampled_ = nullptr;
    }
}

Result<std::unique_ptr<PipelineParallelCoordinator>> PipelineParallelCoordinator::create(
    const PipelineParallelConfig& config) {
    if (config.stages.empty() || config.stages.size() != config.devices.size()) {
        return Status::invalid_argument(
            "pipeline stages and devices must be non-empty and the same size",
            __FILE__, __LINE__);
    }
    if (config.max_batch_rows == 0 || config.max_scheduled_requests == 0) {
        return Status::invalid_argument(
            "max_batch_rows and max_scheduled_requests must be > 0",
            __FILE__, __LINE__);
    }

    std::unique_ptr<PipelineParallelCoordinator> coordinator(
        new PipelineParallelCoordinator());
    const Status init = coordinator->initialize(config);
    if (!init.ok()) return init;
    return coordinator;
}

Status PipelineParallelCoordinator::initialize(const PipelineParallelConfig& config) {
    devices_ = config.devices;
    if (config.memory == nullptr) {
        return Status::invalid_argument(
            "pipeline coordinator requires a GpuMemoryManager", __FILE__, __LINE__);
    }

    std::uint32_t kv_pages = 0;
    bool stage0_tiered = false;
    HostKVMemoryBudget host_budget;
    const bool fit_stages = config.allow_auto_shrink_context &&
        (config.kv_cache_dtype != kernel::KVCacheDType::ROTG4 || config.kv_vram_tokens == 0u);
    stages_.resize(config.stages.size());
    for (std::size_t step = 0; step < config.stages.size(); ++step) {
        const std::size_t i = fit_stages ? config.stages.size() - 1u - step : step;
        auto arena = config.memory->arena_for(config.devices[i]);
        if (!arena.ok()) return arena.status();
        auto stream = config.memory->stream_for(config.devices[i]);
        if (!stream.ok()) return stream.status();
        PipelineStageRuntimeConfig stage_config;
        stage_config.model_dir = config.model_dir;
        stage_config.stage.enabled = true;
        stage_config.stage.layers = config.stages[i];
        if (i < config.stage_tp.size()) stage_config.tp = config.stage_tp[i];
        stage_config.pipeline_hidden_width = config.pipeline_hidden_width;
        stage_config.tp.pipeline_hidden_width = config.pipeline_hidden_width;
        stage_config.arena = arena.value();
        stage_config.stream = stream.value();
        stage_config.tp.memory = config.memory;
        stage_config.tp.pipeline_host_budget = &host_budget;
        stage_config.device_id = config.devices[i];
        stage_config.max_batch_rows = config.max_batch_rows;
        stage_config.max_scheduled_requests = config.max_scheduled_requests;
        stage_config.max_scheduled_output_rows = config.max_scheduled_output_rows;
        stage_config.max_seq_len = config.max_seq_len;
        stage_config.allow_auto_shrink_context = config.allow_auto_shrink_context;
        stage_config.page_tokens = config.page_tokens;
        stage_config.kv_cache_dtype = config.kv_cache_dtype;
        stage_config.rotg4_kv_format = config.rotg4_kv_format;
        stage_config.working_set_reserve_bytes = config.working_set_reserve_bytes;
        stage_config.kv_vram_tokens = config.kv_vram_tokens;
        stage_config.kv_vram_sink_tokens = config.kv_vram_sink_tokens;
        stage_config.kv_l2_cache = config.kv_l2_cache;
        stage_config.kv_pool_pages = stage0_tiered ? 0u : kv_pages;
        if (!stage_config.tp.devices.empty()) {
            stage_config.tp.allow_auto_shrink_context = config.allow_auto_shrink_context;
            stage_config.tp.kv_vram_tokens = config.kv_vram_tokens;
            stage_config.tp.kv_vram_sink_tokens = config.kv_vram_sink_tokens;
            stage_config.tp.kv_l2_cache = config.kv_l2_cache;
            if (!stage0_tiered && (stage_config.tp.kv_pool_pages == 0u ||
                (fit_stages && kv_pages && kv_pages < stage_config.tp.kv_pool_pages))) {
                stage_config.tp.kv_pool_pages = kv_pages;
            }
        }
        stage_config.rope_profile = config.rope_profile;
        stage_config.load_options = config.load_options;
        stage_config.build_stage_model = config.build_stage_model;
        auto stage_result = PipelineStageRuntime::create(stage_config);
        if (!stage_result.ok()) return stage_result.status();
        stages_[i] = stage_result.release();
        if (fit_stages) {
            kv_pages = stages_[i]->kv_pool_pages();
            continue;
        }
        if (i == 0) {
            kv_pages = stages_[i]->kv_pool_pages();
            stage0_tiered = stages_[i]->kv_pool().is_tiered();
        } else {
            if (stages_[i]->kv_pool_pages() < kv_pages)
                return Status::insufficient_memory("pipeline stage KV pool is too small", __FILE__, __LINE__);
            const std::uint32_t vram_check_pages =
                stage0_tiered ? stages_[i]->kv_pool().vram_num_pages() : kv_pages;
            Status fits = check_inherited_pages(
                stages_[i]->kv_budget_bytes(), vram_check_pages, config.page_tokens,
                stages_[i]->kv_geometry().num_attention_layers,
                stages_[i]->kv_geometry().kv_heads,
                stages_[i]->kv_geometry().head_dim, config.kv_cache_dtype,
                config.rotg4_kv_format);
            if (!fits.ok()) return fits;
        }
    }
    for (const auto& rank : stages_) {
        mirror_ranks_.push_back({rank->device_id(), rank->stream(), rank->sequence_pool(),
                                 rank->gdn_pool(), rank->kv_pool(), rank->tp()});
    }
    page_tokens_ = config.page_tokens;
    std::vector<TopologyCapacityMember> members(stages_.size());
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        members[i].kv_budget_bytes = stages_[i]->kv_budget_bytes();
        members[i].physical_pages = stages_[i]->kv_pool_pages();
        members[i].usable_tokens = stages_[i]->kv_usable_tokens();
        members[i].vram_pages = stages_[i]->kv_pool().vram_num_pages();
        members[i].host_pages = stages_[i]->kv_pool().host_num_pages();
        members[i].far_lru_slots_per_layer = stages_[i]->kv_pool().far_lru_view().slots_per_layer;
    }
    auto capacity = topology_capacity(members.data(), members.size(), page_tokens_);
    if (!capacity.ok()) return capacity.status();
    usable_tokens_ = capacity.value().usable_tokens;

    hidden_size_ = config.pipeline_hidden_width != 0u
        ? config.pipeline_hidden_width
        : static_cast<std::uint32_t>(stages_.front()->geometry().hidden_size);
    max_rows_ = config.max_batch_rows;
    max_outputs_ = config.max_scheduled_output_rows > config.max_scheduled_requests
        ? config.max_scheduled_output_rows
        : config.max_scheduled_requests;
    if (max_outputs_ > max_rows_) max_outputs_ = max_rows_;

    host_hidden_bytes_ = static_cast<std::size_t>(max_rows_) * hidden_size_ * sizeof(uint16_t);
    if (host_hidden_bytes_ > 0) {
        void* ptr = nullptr;
        hipError_t err = hipHostMalloc(&ptr, host_hidden_bytes_);
        if (err != hipSuccess) {
            return Status::hip_error("hipHostMalloc pipeline hidden",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        host_hidden_ = ptr;
    }
    host_sampled_bytes_ = static_cast<std::size_t>(max_outputs_) * sizeof(int32_t);
    if (host_sampled_bytes_ > 0) {
        void* ptr = nullptr;
        hipError_t err = hipHostMalloc(&ptr, host_sampled_bytes_);
        if (err != hipSuccess) {
            return Status::hip_error("hipHostMalloc pipeline sampled",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        host_sampled_ = ptr;
    }

    std::fprintf(stderr,
                 "PIPELINE parallel: %zu stages, devices",
                 stages_.size());
    for (int device : devices_) std::fprintf(stderr, " %d", device);
    std::fprintf(stderr, "\n");
    return Status::make_ok();
}

bool PipelineParallelCoordinator::has_sequence_registration(const PagedSequenceState& source) const {
    return mirrors_.contains(request_handle_key(source.request_handle()));
}

Status PipelineParallelCoordinator::on_sequence_created(const PagedSequenceState& source) {
    return register_sequence_mirrors(mirrors_, mirror_ranks_, source);
}

Status PipelineParallelCoordinator::on_sequence_released(const PagedSequenceState& source) {
    return release_sequence_mirrors(mirrors_, mirror_ranks_, source);
}

Status PipelineParallelCoordinator::sync_mirror_state(const ScheduledBatch& batch) {
    for (const ScheduledRequest& req : batch.requests) {
        if (req.sequence == nullptr) continue;
        const std::uint64_t key = ::shelf::runtime::request_handle_key(req.handle);
        auto it = mirrors_.find(key);
        if (it == mirrors_.end()) continue;
        const std::size_t want_blocks = req.sequence->block_table.size();
        for (std::size_t i = 0; i < it->second.states.size(); ++i) {
            PagedSequenceState& mirror = it->second.states[i];
            PipelineStageRuntime& stage = *stages_[i + 1];
            auto scope = shelf::gpu::ScopedDevice::create(stage.device_id());
            if (!scope.ok()) return scope.status();
            Status st = import_sequence_block_table(mirror, *req.sequence, stage.stream());
            if (!st.ok()) return st;
            if (mirror.block_table.size() != want_blocks) {
                return Status::invalid_state(
                    "pipeline mirror block table size mismatch", __FILE__, __LINE__);
            }
            mirror.position = req.sequence->position;
        }
    }
    return Status::make_ok();
}

Result<BatchExecutionOutput> PipelineParallelCoordinator::on_execute(
    const ScheduledBatch& batch) {
    return on_execute(batch, nullptr);
}

Result<BatchExecutionOutput> PipelineParallelCoordinator::on_execute(
    const ScheduledBatch& batch, const ExecuteBatchOptions* per_rank) {
    for (const auto& request : batch.requests) {
        if (request.token_bitmask != nullptr) {
            return Status::unsupported("token bitmask requires single-device execution", __FILE__, __LINE__);
        }
    }
    if (stages_.size() < 2) {
        return Status::invalid_state("pipeline coordinator has no stages", __FILE__,
                                     __LINE__);
    }
    if (batch.token_ids_location != TokenIdsLocation::Host) {
        return Status::unsupported(
            "pipeline execution requires host token ids", __FILE__, __LINE__);
    }
    if (batch.speculative_verify || per_rank != nullptr) {
        return Status::unsupported(
            "pipeline execution does not support speculative verify", __FILE__,
            __LINE__);
    }
    if (batch.num_decode_requests > 0u && batch.num_prefill_requests > 0u) {
        return Status::unsupported(
            "pipeline execution does not support a mixed decode/prefill batch",
            __FILE__, __LINE__);
    }
    const Status sync_st = sync_mirror_state(batch);
    if (!sync_st.ok()) return sync_st;

    const std::uint32_t rows = batch.num_tokens;
    if (rows == 0 || rows > max_rows_) {
        return Status::invalid_argument("pipeline batch rows out of range", __FILE__,
                                        __LINE__);
    }

    std::vector<std::vector<ScheduledRequest>> request_storage(stages_.size());
    std::vector<ScheduledBatch> stage_batches(stages_.size());
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        stage_batches[i] = batch;
        request_storage[i].assign(batch.requests.begin(), batch.requests.end());
        if (i > 0) {
            for (ScheduledRequest& request : request_storage[i]) {
                const std::uint64_t key =
                    ::shelf::runtime::request_handle_key(request.handle);
                auto it = mirrors_.find(key);
                if (it == mirrors_.end()) {
                    return Status::invalid_state(
                        "pipeline mirror sequence missing for scheduled request",
                        __FILE__, __LINE__);
                }
                if (i - 1 >= it->second.states.size()) {
                    return Status::invalid_state(
                        "pipeline mirror sequence stage out of range", __FILE__,
                        __LINE__);
                }
                request.sequence = &it->second.states[i - 1];
                request.handle = request.sequence->request_handle();
            }
        }
        stage_batches[i].requests =
            std::span<const ScheduledRequest>(request_storage[i]);
    }

    auto output = run_stages(stage_batches, rows);
    if (!output.ok()) {
        for (const auto& request : batch.requests) {
            if (request.sequence && request.sequence->position != request.prefix_tokens)
                request.sequence->mark_poisoned();
        }
    }
    return output;
}

Result<BatchExecutionOutput> PipelineParallelCoordinator::run_stages(
    std::span<const ScheduledBatch> batches, uint32_t rows) {
    BatchExecutionOutput output;
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        const uint16_t* input_hidden =
            i == 0 ? nullptr : static_cast<const uint16_t*>(host_hidden_);
        Status st = run_stage(i, batches[i], input_hidden, rows, output);
        if (!st.ok()) return st;
        if (i + 1 < stages_.size()) {
            PipelineStageRuntime& stage = *stages_[i];
            auto scope = shelf::gpu::ScopedDevice::create(stage.device_id());
            if (!scope.ok()) return scope.status();
            const std::size_t bytes =
                static_cast<std::size_t>(rows) * hidden_size_ * sizeof(uint16_t);
            if (bytes > host_hidden_bytes_) {
                return Status::invalid_state("pipeline hidden buffer too small",
                                             __FILE__, __LINE__);
            }
            hipError_t err = hipMemcpyAsync(
                host_hidden_, output.final_hidden.data(), bytes,
                hipMemcpyDeviceToHost, stage.stream());
            if (err != hipSuccess) {
                return Status::hip_error("pipeline hidden copy D2H",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipStreamSynchronize(stage.stream());
            if (err != hipSuccess) {
                return Status::hip_error("pipeline hidden sync",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }

    const std::uint32_t num_outputs = output.num_outputs;
    if (num_outputs > max_outputs_) {
        return Status::invalid_state("pipeline sampled output too large", __FILE__,
                                     __LINE__);
    }
    if (num_outputs > 0) {
        PipelineStageRuntime& last = *stages_.back();
        {
            auto scope = shelf::gpu::ScopedDevice::create(last.device_id());
            if (!scope.ok()) return scope.status();
            const std::size_t bytes =
                static_cast<std::size_t>(num_outputs) * sizeof(int32_t);
            hipError_t err = hipMemcpyAsync(
                host_sampled_, output.sampled_tokens.data<int32_t>(), bytes,
                hipMemcpyDeviceToHost, last.stream());
            if (err != hipSuccess) {
                return Status::hip_error("pipeline sampled copy D2H",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipStreamSynchronize(last.stream());
            if (err != hipSuccess) {
                return Status::hip_error("pipeline sampled sync",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        PipelineStageRuntime& first = *stages_.front();
        auto scope = shelf::gpu::ScopedDevice::create(first.device_id());
        if (!scope.ok()) return scope.status();
        const std::size_t bytes =
            static_cast<std::size_t>(num_outputs) * sizeof(int32_t);
        hipError_t err = hipMemcpyAsync(
            first.executor().sampled_tokens.data<int32_t>(), host_sampled_, bytes,
            hipMemcpyHostToDevice, first.stream());
        if (err != hipSuccess) {
            return Status::hip_error("pipeline sampled copy H2D",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipStreamSynchronize(first.stream());
        if (err != hipSuccess) {
            return Status::hip_error("pipeline sampled sync stage0",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        auto sampled = first.executor().sampled_tokens.slice(0, 0, num_outputs);
        if (!sampled.ok()) return sampled.status();
        output.sampled_tokens = sampled.release();
    }
    return output;
}

Status PipelineParallelCoordinator::run_stage(
    std::size_t index, const ScheduledBatch& batch, const uint16_t* input_hidden,
    std::size_t rows, BatchExecutionOutput& output) {
    PipelineStageRuntime& stage = *stages_[index];
    auto scope = shelf::gpu::ScopedDevice::create(stage.device_id());
    if (!scope.ok()) return scope.status();
    if (index > 0) {
        if (input_hidden == nullptr) {
            return Status::invalid_state("pipeline stage has no hidden input",
                                         __FILE__, __LINE__);
        }
        const std::size_t bytes = rows * hidden_size_ * sizeof(uint16_t);
        if (stage.tp() != nullptr) {
            for (int r = 0; r < stage.tp()->tp_size(); ++r) {
                TpRankRuntime& rank = stage.tp()->rank(static_cast<std::size_t>(r));
                auto rank_scope = shelf::gpu::ScopedDevice::create(rank.device_id());
                if (!rank_scope.ok()) return rank_scope.status();
                hipError_t err = hipMemcpyAsync(
                    const_cast<void*>(rank.executor().pipeline_input_hidden.data()),
                    input_hidden, bytes, hipMemcpyHostToDevice, rank.stream());
                if (err != hipSuccess) {
                    return Status::hip_error("pipeline hidden copy H2D",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
            }
        } else {
            hipError_t err = hipMemcpyAsync(
                const_cast<void*>(stage.executor().pipeline_input_hidden.data()),
                input_hidden, bytes, hipMemcpyHostToDevice, stage.stream());
            if (err != hipSuccess) {
                return Status::hip_error("pipeline hidden copy H2D",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }
    auto result = stage.tp() != nullptr
        ? stage.tp()->on_execute(batch)
        : execute_batch(stage.executor(), batch, stage.stream());
    if (!result.ok()) return result.status();
    output = result.release();
    return Status::make_ok();
}

std::string PipelineParallelCoordinator::debug_report() const {
    std::ostringstream out;
    out << "pipeline_stages=" << stages_.size() << " hidden=" << hidden_size_ << "\n";
    for (std::size_t i = 0; i < stages_.size(); ++i) {
        const PipelineStageRuntime& stage = *stages_[i];
        out << "  stage" << i
            << " device=" << stage.device_id()
            << " layers=[" << stage.stage().layers.layer_lo << ","
            << stage.stage().layers.layer_hi << ")"
            << " weight_bytes="
            << (stage.tp() != nullptr
                    ? const_cast<TpCoordinator*>(stage.tp())->rank(0).weight_bytes()
                    : stage.model().weight_bytes())
            << " kv_pages=" << stage.kv_pool_pages() << "\n";
    }
    return out.str();
}

}  // namespace runtime
}  // namespace shelf
