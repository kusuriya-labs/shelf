#include <shelf/engine/scheduler/batch_scheduler.h>

#include <algorithm>
#include <utility>

namespace shelf::engine::scheduler {

BatchScheduler::BatchScheduler(IModelRunner& runner, BatchSchedulerConfig config)
    : runner_(&runner),
      config_(std::move(config)) {
    if (config_.max_concurrent_requests == 0u) {
        config_.max_concurrent_requests = 1u;
    }
    if (config_.page_tokens == 0u) {
        config_.page_tokens = 16u;
    }
    local_slot_used_.assign(config_.max_concurrent_requests, 0u);
}

BatchScheduler::~BatchScheduler() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<BatchScheduler>> BatchScheduler::create(
    IModelRunner& runner,
    const BatchSchedulerConfig& config) {
    std::unique_ptr<BatchScheduler> scheduler(new BatchScheduler(runner, config));
    if (scheduler->config_.enable_prefix_cache) {
        auto pool_cfg = scheduler->config_.prefix_pool_config;
        if (pool_cfg.max_slots == 0u) {
            pool_cfg.max_slots = scheduler->config_.max_concurrent_requests;
        }
        if (pool_cfg.max_seq_len == 0u) {
            pool_cfg.max_seq_len = scheduler->config_.max_seq_len;
        }
        if (pool_cfg.page_size == 0u) {
            pool_cfg.page_size = scheduler->config_.page_tokens;
        }
        if (pool_cfg.total_local_pages_per_rank == 0u) {
            const std::uint32_t pages_per_slot =
                (pool_cfg.max_seq_len + pool_cfg.page_size - 1u) / pool_cfg.page_size;
            pool_cfg.total_local_pages_per_rank =
                std::max<std::uint32_t>(pages_per_slot * pool_cfg.max_slots, 16u);
        }
        Status st = scheduler->prefix_mgr_.init(pool_cfg, scheduler->config_.prefix_cache_config);
        if (!st.ok()) {
            return st;
        }
        scheduler->use_prefix_mgr_ = true;
    }
    return scheduler;
}

bool BatchScheduler::is_stop_token(std::int32_t token) const noexcept {
    if (runner_ == nullptr) {
        return false;
    }
    const auto& stops = runner_->runtime_info().stop_tokens;
    for (const int stop_id : stops) {
        if (stop_id == token) {
            return true;
        }
    }
    return false;
}

void BatchScheduler::release_slot_id(std::uint32_t slot_id) {
    if (use_prefix_mgr_) {
        (void)prefix_mgr_.release_slot(slot_id);
    } else if (slot_id < local_slot_used_.size()) {
        local_slot_used_[slot_id] = 0u;
    }
}

Result<std::uint64_t> BatchScheduler::admit(BatchRequest&& request) {
    if (shut_down_) {
        return Status::invalid_state("BatchScheduler is shut down", __FILE__, __LINE__);
    }
    if (request.prompt_tokens.empty() || request.max_new_tokens == 0u) {
        return Status::invalid_argument(
            "BatchScheduler request must have non-empty prompt and max_new_tokens > 0",
            __FILE__,
            __LINE__);
    }
    if (config_.max_seq_len != 0u &&
        request.prompt_tokens.size() + request.max_new_tokens > config_.max_seq_len) {
        return Status::invalid_argument(
            "BatchScheduler request exceeds max_seq_len", __FILE__, __LINE__);
    }
    const std::uint64_t id = next_request_id_++;
    queued_.push_back(QueuedEntry{id, std::move(request)});
    return id;
}

Status BatchScheduler::cancel(std::uint64_t request_id) {
    for (auto it = queued_.begin(); it != queued_.end(); ++it) {
        if (it->request_id == request_id) {
            queued_.erase(it);
            return Status::make_ok();
        }
    }
    for (auto it = active_.begin(); it != active_.end(); ++it) {
        if (it->request_id == request_id) {
            release_slot_id(it->slot_id);
            active_.erase(it);
            return Status::make_ok();
        }
    }
    return Status::make_ok();
}

Status BatchScheduler::try_admit_queued() {
    while (!queued_.empty() && active_.size() < config_.max_concurrent_requests) {
        auto& front = queued_.front();
        const std::uint32_t prompt_len = static_cast<std::uint32_t>(front.request.prompt_tokens.size());
        std::uint32_t slot_id = 0u;
        std::uint32_t restored = 0u;

        if (use_prefix_mgr_) {
            if (!prefix_mgr_.can_admit(prompt_len, front.request.max_new_tokens)) {
                break;
            }
            auto slot_res = prefix_mgr_.acquire_slot(prompt_len, front.request.max_new_tokens);
            if (!slot_res.ok()) {
                return slot_res.status();
            }
            slot_id = slot_res.value();
            auto restore_res = prefix_mgr_.restore_prefix_for_slot(
                slot_id, front.request.prompt_tokens, *runner_);
            if (!restore_res.ok()) {
                release_slot_id(slot_id);
                return restore_res.status();
            }
            if (restore_res.value().hit) {
                restored = std::min(restore_res.value().restored_tokens, prompt_len);
                if (restored == prompt_len && restored > 0u) {
                    --restored;
                }
                ++prefix_hits_;
            }
            Status page_st = prefix_mgr_.ensure_pages(slot_id, prompt_len);
            if (!page_st.ok()) {
                release_slot_id(slot_id);
                return page_st;
            }
        } else {
            bool found = false;
            for (std::uint32_t s = 0u; s < local_slot_used_.size(); ++s) {
                if (local_slot_used_[s] == 0u) {
                    local_slot_used_[s] = 1u;
                    slot_id = s;
                    found = true;
                    break;
                }
            }
            if (!found) {
                break;
            }
        }

        ActiveSlot active{};
        active.request_id = front.request_id;
        active.slot_id = slot_id;
        active.tokens = std::move(front.request.prompt_tokens);
        active.prompt_len = prompt_len;
        active.cursor = restored;
        active.max_new_tokens = front.request.max_new_tokens;
        active.ignore_eos = front.request.ignore_eos;
        active.sampling = front.request.sampling;
        active_.push_back(std::move(active));
        queued_.pop_front();
    }
    return Status::make_ok();
}

Result<BatchStepEvents> BatchScheduler::step() {
    if (shut_down_) {
        return Status::invalid_state("BatchScheduler is shut down", __FILE__, __LINE__);
    }
    Status admit_st = try_admit_queued();
    if (!admit_st.ok()) {
        return admit_st;
    }

    BatchStepEvents out{};
    if (active_.empty()) {
        out.idle = queued_.empty();
        return out;
    }

    const std::uint32_t num_seqs = static_cast<std::uint32_t>(active_.size());
    std::vector<std::uint32_t> slot_ids;
    std::vector<std::int32_t> token_ids;
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> seq_offsets;
    std::vector<scheduling::SamplingConfig> sampling_configs;

    slot_ids.reserve(num_seqs);
    seq_offsets.reserve(num_seqs + 1u);
    sampling_configs.reserve(num_seqs);

    bool decode_only = true;
    seq_offsets.push_back(0u);
    for (auto& slot : active_) {
        slot_ids.push_back(slot.slot_id);
        sampling_configs.push_back(slot.sampling);
        if (!slot.prefill_done) {
            const std::uint32_t start = slot.cursor;
            const std::uint32_t count = slot.prompt_len - start;
            if (count > 1u) {
                decode_only = false;
            }
            for (std::uint32_t i = start; i < slot.prompt_len; ++i) {
                token_ids.push_back(slot.tokens[i]);
                positions.push_back(i);
            }
        } else {
            token_ids.push_back(slot.last_token);
            positions.push_back(slot.cursor);
            if (use_prefix_mgr_) {
                Status page_st = prefix_mgr_.ensure_pages(slot.slot_id, slot.cursor + 1u);
                if (!page_st.ok()) {
                    return page_st;
                }
            }
        }
        seq_offsets.push_back(static_cast<std::uint32_t>(token_ids.size()));
    }

    BatchSamplingView sampling_view{};
    sampling_view.per_seq_configs = sampling_configs.data();
    sampling_view.num_seqs = num_seqs;
    sampling_view.allow_fused_gpu_sampling = runner_->capabilities().supports_fused_sampling;

    StepBatch batch{};
    batch.slot_ids = slot_ids.data();
    batch.token_ids = token_ids.data();
    batch.positions = positions.data();
    batch.seq_offsets = seq_offsets.data();
    batch.num_seqs = num_seqs;
    batch.total_tokens = static_cast<std::uint32_t>(token_ids.size());
    batch.is_decode_only = decode_only;
    batch.sampling = &sampling_view;

    std::vector<std::int32_t> sampled(num_seqs, -1);
    StepOutput step_out{};
    step_out.sampled_tokens_host = sampled.data();

    Status fwd_st = runner_->forward_step(batch, step_out);
    if (!fwd_st.ok()) {
        return fwd_st;
    }
    ++total_steps_;

    std::vector<std::size_t> finished_indices;
    out.events.reserve(num_seqs);
    for (std::size_t i = 0u; i < active_.size(); ++i) {
        auto& slot = active_[i];
        const std::int32_t tok = sampled[i];
        if (!slot.prefill_done) {
            slot.prefill_done = true;
            slot.cursor = slot.prompt_len;
            if (use_prefix_mgr_) {
                prefix_mgr_.set_slot_seq_len(slot.slot_id, slot.prompt_len);
                (void)prefix_mgr_.capture_prefix_for_slot(
                    slot.slot_id, slot.tokens, tok, *runner_);
            }
        } else {
            ++slot.cursor;
            if (use_prefix_mgr_) {
                prefix_mgr_.set_slot_seq_len(slot.slot_id, slot.cursor);
            }
        }
        slot.last_token = tok;
        slot.tokens.push_back(tok);
        ++slot.generated;

        const bool hit_eos = !slot.ignore_eos && is_stop_token(tok);
        const bool hit_limit = slot.generated >= slot.max_new_tokens;
        BatchTokenEvent ev{};
        ev.request_id = slot.request_id;
        ev.token = tok;
        ev.finished = hit_eos || hit_limit;
        if (hit_eos) {
            ev.finish_reason = BatchFinishReason::Eos;
        } else if (hit_limit) {
            ev.finish_reason = BatchFinishReason::MaxNewTokens;
        }
        out.events.push_back(std::move(ev));
        if (hit_eos || hit_limit) {
            finished_indices.push_back(i);
        }
    }

    for (auto it = finished_indices.rbegin(); it != finished_indices.rend(); ++it) {
        release_slot_id(active_[*it].slot_id);
        active_.erase(active_.begin() + static_cast<std::ptrdiff_t>(*it));
    }

    out.idle = active_.empty() && queued_.empty();
    return out;
}

Status BatchScheduler::shutdown() noexcept {
    if (shut_down_) {
        return Status::make_ok();
    }
    for (const auto& slot : active_) {
        release_slot_id(slot.slot_id);
    }
    active_.clear();
    queued_.clear();
    if (use_prefix_mgr_) {
        prefix_mgr_.reset_all();
    }
    shut_down_ = true;
    return Status::make_ok();
}

bool BatchScheduler::has_pending() const noexcept {
    return !active_.empty() || !queued_.empty();
}

BatchSchedulerDiagnostics BatchScheduler::diagnostics() const noexcept {
    return BatchSchedulerDiagnostics{
        .active_requests = active_.size(),
        .queued_requests = queued_.size(),
        .total_steps = total_steps_,
        .prefix_hits = prefix_hits_,
    };
}

}
