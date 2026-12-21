#include <shelf/models/mistral5/runner.h>

#include <algorithm>
#include <utility>

namespace shelf::mistral5 {

Mistral5Runner::~Mistral5Runner() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<Mistral5Runner>> Mistral5Runner::create(
    const engine::RunnerOpenConfig& config) {
    if (config.model_dir.empty()) {
        return Status::invalid_argument(
            "mistral5: model_dir must not be empty", __FILE__, __LINE__);
    }
    ResidencyOptions opts{};
    if (config.ext_options != nullptr) {
        opts = *static_cast<const ResidencyOptions*>(config.ext_options);
    } else {
        opts.devices = config.devices.empty() ? std::vector<int>{0} : config.devices;
        opts.max_seq_len = config.max_seq_len != 0u ? config.max_seq_len : 4096u;
        opts.max_concurrent_requests =
            config.max_concurrent_requests != 0u ? config.max_concurrent_requests : 4u;
        opts.arena_bytes_per_rank = config.arena_bytes;
        opts.enable_mtp = config.enable_mtp;
    }

    auto res = Residency::load(config.model_dir, opts);
    if (!res.ok()) {
        return res.status();
    }
    auto exec = Executor::create(res.release());
    if (!exec.ok()) {
        return exec.status();
    }

    std::unique_ptr<Mistral5Runner> runner(new Mistral5Runner());
    runner->executor_ = exec.release();
    if (config.enable_mtp) {
        runner->executor_->configure_mtp(
            config.mtp_drafts != 0u ? static_cast<std::int32_t>(config.mtp_drafts) : -1,
            DynKMode::Auto);
    } else {
        runner->executor_->configure_mtp(0, DynKMode::Off);
    }

    const auto& cfg = runner->executor_->config();
    runner->runtime_info_.vocab_size = cfg.vocab_size;
    runner->runtime_info_.hidden_size = cfg.dim;
    runner->runtime_info_.num_layers = cfg.n_layers;
    runner->runtime_info_.num_attention_heads = cfg.n_heads;
    runner->runtime_info_.num_kv_heads = cfg.n_kv_heads;
    runner->runtime_info_.head_dim = cfg.head_dim;
    runner->runtime_info_.page_size = kDcpPageSize;
    runner->runtime_info_.mtp_num_heads = cfg.mtp.depth;
    runner->runtime_info_.stop_tokens.push_back(kMistral5EosTokenId);
    runner->runtime_info_.supports_prefix_cache = true;
    runner->runtime_info_.supports_hip_graph = true;
    runner->runtime_info_.has_recurrent_state = true;

    runner->capabilities_.supports_speculative_decode = runner->executor_->mtp_enabled();
    runner->capabilities_.supports_fused_sampling = true;
    runner->capabilities_.supports_prefix_state_snapshot = true;
    runner->capabilities_.supports_multimodal = cfg.vision_layers > 0u;
    runner->capabilities_.max_tp_size = 4u;
    runner->shut_down_ = false;
    return runner;
}

Status Mistral5Runner::bind_resources(
    state::OpaqueStatePool*,
    engine::tp::P2pRingGroup*,
    std::span<const int>) {
    if (shut_down_ || !executor_) {
        return Status::invalid_state("Mistral5Runner is shut down", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status Mistral5Runner::shutdown() noexcept {
    if (shut_down_) {
        return Status::make_ok();
    }
    shut_down_ = true;
    slot_map_.clear();
    if (executor_) {
        Status st = executor_->shutdown();
        executor_.reset();
        return st;
    }
    return Status::make_ok();
}

Status Mistral5Runner::forward_step(
    const engine::StepBatch& batch,
    engine::StepOutput& output) {
    if (shut_down_ || !executor_) {
        return Status::invalid_state("Mistral5Runner is shut down", __FILE__, __LINE__);
    }
    if (batch.num_seqs == 0u || batch.slot_ids == nullptr ||
        batch.token_ids == nullptr || batch.seq_offsets == nullptr) {
        return Status::invalid_argument(
            "Mistral5Runner::forward_step invalid batch", __FILE__, __LINE__);
    }

    output.already_sampled = true;
    output.num_output_rows = 0u;

    std::vector<BatchDecodeLaneInput> decode_lanes;
    std::vector<std::uint32_t> decode_output_indices;

    for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
        const std::uint32_t ext_slot = batch.slot_ids[i];
        const std::uint32_t begin = batch.seq_offsets[i];
        const std::uint32_t end = batch.seq_offsets[i + 1u];
        if (end <= begin || end > batch.total_tokens) {
            return Status::out_of_range("Mistral5Runner invalid seq_offsets", __FILE__, __LINE__);
        }
        scheduling::SamplingConfig sc{};
        if (batch.sampling != nullptr && batch.sampling->per_seq_configs != nullptr &&
            i < batch.sampling->num_seqs) {
            sc = batch.sampling->per_seq_configs[i];
        }

        auto it = slot_map_.find(ext_slot);
        if (it == slot_map_.end() || !it->second.prefilled) {
            const std::uint32_t prompt_len = end - begin;
            const std::uint32_t max_seq = executor_->slot_pool().max_seq_len();
            auto slot_res = executor_->acquire_slot(
                prompt_len, max_seq > prompt_len ? max_seq - prompt_len : 1u);
            if (!slot_res.ok()) {
                return slot_res.status();
            }
            const std::uint32_t exec_slot = slot_res.value();
            auto tok_res = executor_->prefill_slot(
                exec_slot,
                std::span<const std::int32_t>(batch.token_ids + begin, prompt_len),
                sc,
                0u,
                false);
            if (!tok_res.ok()) {
                (void)executor_->release_slot(exec_slot);
                return tok_res.status();
            }
            slot_map_[ext_slot] = SlotMapping{exec_slot, 1u, true};
            if (output.sampled_tokens_host != nullptr) {
                output.sampled_tokens_host[i] = tok_res.value();
                ++output.num_output_rows;
            }
        } else {
            BatchDecodeLaneInput lane{};
            lane.slot_id = it->second.exec_slot;
            lane.pending_token = batch.token_ids[end - 1u];
            lane.max_remaining_tokens = 1u;
            lane.sampling = sc;
            lane.sample_index = it->second.sample_index++;
            decode_lanes.push_back(lane);
            decode_output_indices.push_back(i);
        }
    }

    if (!decode_lanes.empty()) {
        auto dec_res = executor_->batched_ar_decode_step(decode_lanes);
        if (!dec_res.ok()) {
            return dec_res.status();
        }
        const auto& outs = dec_res.value();
        for (std::size_t j = 0u; j < outs.size() && j < decode_output_indices.size(); ++j) {
            const std::uint32_t out_idx = decode_output_indices[j];
            if (output.sampled_tokens_host != nullptr && !outs[j].emitted_tokens.empty()) {
                output.sampled_tokens_host[out_idx] = outs[j].emitted_tokens[0];
                ++output.num_output_rows;
            }
        }
    }

    return Status::make_ok();
}

Status register_mistral5_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("mistral5")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "mistral5";
    reg.model_types = {"mistral5"};
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto res = Mistral5Runner::create(cfg);
        if (!res.ok()) {
            return res.status();
        }
        return std::unique_ptr<engine::IModelRunner>(res.release());
    };
    return registry.register_model(std::move(reg));
}

}
