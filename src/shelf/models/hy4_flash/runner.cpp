#include <shelf/models/hy4_flash/runner.h>

#include <algorithm>
#include <exception>
#include <utility>

namespace shelf::hy4 {

Hy4Runner::~Hy4Runner() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<Hy4Runner>> Hy4Runner::create(const engine::RunnerOpenConfig& config) {
    if (config.model_dir.empty()) {
        return Status::invalid_argument("hy4: model_dir must not be empty", __FILE__, __LINE__);
    }
    Hy4RunnerOpenExt ext{};
    if (config.ext_options != nullptr) {
        ext = *static_cast<const Hy4RunnerOpenExt*>(config.ext_options);
    }
    if (ext.engram_dir.empty()) {
        ext.engram_dir = config.model_dir;
    }
    const int tp_size = config.devices.empty() ? 1 : static_cast<int>(config.devices.size());

    try {
        std::unique_ptr<Hy4Runner> runner(new Hy4Runner());
        runner->checkpoint_ = std::make_unique<Checkpoint>(
            Path(config.model_dir),
            Path(ext.engram_dir),
            ext.draft_dir.empty() ? Path() : Path(ext.draft_dir),
            ext.owners,
            tp_size,
            ext.host_experts,
            ext.moe_cpu,
            config.devices);

        const std::size_t max_tokens =
            config.max_seq_len != 0u ? static_cast<std::size_t>(config.max_seq_len) : 4096u;
        const int max_slots =
            config.max_concurrent_requests != 0u
                ? static_cast<int>(config.max_concurrent_requests)
                : 4;
        runner->residency_ = std::make_unique<Residency>(
            *runner->checkpoint_, max_tokens, max_slots, ext.draft_tokens);
        runner->chunk_size_ = ext.prefill_chunk > 0 ? ext.prefill_chunk : 1024;

        Hy4Runner* raw = runner.get();
        runner->session_ = std::make_unique<Hy4BatchSession>(
            *runner->residency_,
            [raw](int req_id, int token) {
                raw->latest_emitted_[req_id] = static_cast<std::int32_t>(token);
            },
            [](int, const std::vector<int>&, const char*) {},
            ext.draft_tokens,
            ext.adaptive);
        runner->session_->set_prefix_cache(config.enable_prefix_cache);

        runner->runtime_info_.vocab_size = static_cast<std::uint32_t>(hy4_vocab_size);
        runner->runtime_info_.hidden_size = 3072u;
        runner->runtime_info_.num_layers = 42u;
        runner->runtime_info_.page_size = static_cast<std::uint32_t>(kv_page_tokens);
        runner->runtime_info_.supports_prefix_cache = true;
        runner->runtime_info_.supports_hip_graph = true;
        runner->runtime_info_.has_recurrent_state = true;

        runner->capabilities_.supports_speculative_decode = ext.draft_tokens > 0;
        runner->capabilities_.supports_fused_sampling = true;
        runner->capabilities_.supports_prefix_state_snapshot = true;
        runner->capabilities_.max_tp_size = 4u;
        runner->shut_down_ = false;
        return runner;
    } catch (const std::exception& e) {
        return Status::invalid_state(e.what(), __FILE__, __LINE__);
    }
}

Status Hy4Runner::bind_resources(
    state::OpaqueStatePool*,
    engine::tp::P2pRingGroup*,
    std::span<const int>) {
    if (shut_down_ || !session_) {
        return Status::invalid_state("Hy4Runner is shut down", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status Hy4Runner::shutdown() noexcept {
    if (shut_down_) {
        return Status::make_ok();
    }
    shut_down_ = true;
    slot_to_req_.clear();
    latest_emitted_.clear();
    if (session_) {
        try {
            session_->shutdown();
        } catch (...) {
        }
        session_.reset();
    }
    if (residency_) {
        try {
            residency_->shutdown();
        } catch (...) {
        }
        residency_.reset();
    }
    checkpoint_.reset();
    return Status::make_ok();
}

Status Hy4Runner::forward_step(
    const engine::StepBatch& batch,
    engine::StepOutput& output) {
    if (shut_down_ || !session_) {
        return Status::invalid_state("Hy4Runner is shut down", __FILE__, __LINE__);
    }
    if (batch.num_seqs == 0u || batch.slot_ids == nullptr ||
        batch.token_ids == nullptr || batch.seq_offsets == nullptr) {
        return Status::invalid_argument("Hy4Runner::forward_step invalid batch", __FILE__, __LINE__);
    }

    try {
        for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
            const std::uint32_t slot = batch.slot_ids[i];
            if (slot_to_req_.find(slot) != slot_to_req_.end()) {
                continue;
            }
            const std::uint32_t begin = batch.seq_offsets[i];
            const std::uint32_t end = batch.seq_offsets[i + 1u];
            if (end < begin || end > batch.total_tokens) {
                return Status::out_of_range("Hy4Runner invalid seq_offsets", __FILE__, __LINE__);
            }
            Hy4Request req{};
            req.id = next_req_id_++;
            req.input_ids.assign(batch.token_ids + begin, batch.token_ids + end);
            req.count = static_cast<int>(residency_->tokens);
            req.options.chunk = chunk_size_;
            if (batch.sampling != nullptr && batch.sampling->per_seq_configs != nullptr &&
                i < batch.sampling->num_seqs) {
                const auto& sc = batch.sampling->per_seq_configs[i];
                req.options.temperature = sc.temperature;
                req.options.top_k = static_cast<int>(sc.top_k);
                req.options.top_p = sc.top_p;
                req.options.seed = sc.seed;
            }
            slot_to_req_.emplace(slot, req.id);
            session_->admit(std::move(req));
        }

        latest_emitted_.clear();
        session_->step();

        output.already_sampled = true;
        output.num_output_rows = 0u;
        if (output.sampled_tokens_host != nullptr) {
            for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
                const auto it = slot_to_req_.find(batch.slot_ids[i]);
                if (it != slot_to_req_.end()) {
                    const auto em = latest_emitted_.find(it->second);
                    if (em != latest_emitted_.end()) {
                        output.sampled_tokens_host[i] = em->second;
                        ++output.num_output_rows;
                        continue;
                    }
                }
                output.sampled_tokens_host[i] = -1;
            }
        }
        return Status::make_ok();
    } catch (const std::exception& e) {
        return Status::invalid_state(e.what(), __FILE__, __LINE__);
    }
}

Status register_hy4_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("hy4_flash")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "hy4_flash";
    reg.model_types = {"hy_v4_flash"};
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto res = Hy4Runner::create(cfg);
        if (!res.ok()) {
            return res.status();
        }
        return std::unique_ptr<engine::IModelRunner>(res.release());
    };
    return registry.register_model(std::move(reg));
}

}
