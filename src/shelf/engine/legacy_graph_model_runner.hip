#include <shelf/engine/legacy_graph_model_runner.h>

#include <shelf/models/model_classification.h>
#include <shelf/models/register_runners.h>

#include <algorithm>
#include <utility>

namespace shelf::engine {

namespace {

ComputeConfig build_compute_config(const RunnerOpenConfig& cfg) {
    if (cfg.ext_options != nullptr) {
        return *static_cast<const ComputeConfig*>(cfg.ext_options);
    }
    ComputeConfig out{};
    out.model_dir = cfg.model_dir;
    out.requested.model_dir = cfg.model_dir;
    out.devices = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    out.tp = static_cast<std::uint32_t>(out.devices.size());
    if (cfg.max_seq_len != 0u) {
        out.max_seq_len = cfg.max_seq_len;
        out.requested.max_seq_len = cfg.max_seq_len;
        out.max_seq_len_auto = false;
    } else {
        out.max_seq_len_auto = true;
    }
    out.max_concurrent_requests =
        cfg.max_concurrent_requests == 0u ? 1u : cfg.max_concurrent_requests;
    out.page_tokens = cfg.page_tokens == 0u ? 16u : cfg.page_tokens;
    if (cfg.arena_bytes != 0u) {
        out.arena_mode = ArenaBudgetMode::Fixed;
        out.arena_bytes = cfg.arena_bytes;
    } else {
        out.arena_mode = ArenaBudgetMode::Auto;
    }
    out.prefix_cache = cfg.enable_prefix_cache;
    out.mtp = cfg.enable_mtp;
    out.mtp_drafts = cfg.mtp_drafts;
    out.mtp_drafts_explicit = cfg.mtp_drafts != 0u;
    return out;
}

models::ModelRuntimeInfo extract_runtime_info(const ComputeSession& session) {
    const auto info = session.model_info();
    models::ModelRuntimeInfo out{};
    out.vocab_size = static_cast<std::uint32_t>(info.vocab_size);
    out.hidden_size = static_cast<std::uint32_t>(info.hidden_size);
    out.num_layers = static_cast<std::uint32_t>(info.num_hidden_layers);
    out.num_full_attention_layers = static_cast<std::uint32_t>(info.attention_layers);
    out.num_attention_heads = static_cast<std::uint32_t>(info.num_attention_heads);
    out.num_kv_heads = static_cast<std::uint32_t>(info.num_key_value_heads);
    out.head_dim = static_cast<std::uint32_t>(info.attention_head_dim);
    out.page_size = session.config().page_tokens;
    out.supports_prefix_cache = session.config().prefix_cache;
    out.supports_hip_graph = true;
    out.has_recurrent_state = info.gdn_layers > 0u;
    return out;
}

RunnerCapabilities extract_capabilities(const ComputeSession& session) {
    RunnerCapabilities caps{};
    caps.supports_speculative_decode =
        session.config().mtp || !session.config().dflash2_model_dir.empty();
    caps.supports_tree_verify = session.config().dflash2_tree;
    caps.supports_fused_sampling = true;
    caps.supports_prefix_state_snapshot = session.prefix_cache_active();
    caps.supports_multimodal = session.vision_gpu_active();
    caps.max_tp_size = 4u;
    return caps;
}

bool is_legacy_graph_dir(const std::string& model_dir) {
    auto res = models::classify_model_dir(model_dir);
    return res.ok() && models::is_legacy_graph_architecture(res.value().architecture);
}

}

LegacyGraphModelRunner::~LegacyGraphModelRunner() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<LegacyGraphModelRunner>> LegacyGraphModelRunner::create(
    const RunnerOpenConfig& config) {
    return create_from_compute_config(build_compute_config(config));
}

Result<std::unique_ptr<LegacyGraphModelRunner>>
LegacyGraphModelRunner::create_from_compute_config(const ComputeConfig& config) {
    auto session_res = ComputeSession::create(config);
    if (!session_res.ok()) {
        return session_res.status();
    }
    std::unique_ptr<LegacyGraphModelRunner> runner(new LegacyGraphModelRunner());
    runner->session_ = session_res.release();
    runner->runtime_info_ = extract_runtime_info(*runner->session_);
    runner->capabilities_ = extract_capabilities(*runner->session_);
    runner->shutdown_ = false;
    return runner;
}

Status LegacyGraphModelRunner::bind_resources(
    state::OpaqueStatePool*,
    tp::P2pRingGroup*,
    std::span<const int>) {
    if (shutdown_ || !session_) {
        return Status::invalid_state(
            "LegacyGraphModelRunner is shutdown", __FILE__, __LINE__);
    }
    bound_ = true;
    return Status::make_ok();
}

Status LegacyGraphModelRunner::shutdown() noexcept {
    if (shutdown_) {
        return Status::make_ok();
    }
    slot_to_request_.clear();
    Status st = Status::make_ok();
    if (session_) {
        st = session_->shutdown();
        session_.reset();
    }
    bound_ = false;
    shutdown_ = true;
    return st;
}

Status LegacyGraphModelRunner::forward_step(
    const StepBatch& batch,
    StepOutput& output) {
    if (shutdown_ || !session_) {
        return Status::invalid_state(
            "LegacyGraphModelRunner is shutdown", __FILE__, __LINE__);
    }
    if (batch.num_seqs == 0u || batch.slot_ids == nullptr ||
        batch.token_ids == nullptr || batch.seq_offsets == nullptr) {
        return Status::invalid_argument(
            "LegacyGraphModelRunner::forward_step invalid batch", __FILE__, __LINE__);
    }

    for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
        const std::uint32_t slot = batch.slot_ids[i];
        if (slot_to_request_.find(slot) != slot_to_request_.end()) {
            continue;
        }
        const std::uint32_t begin = batch.seq_offsets[i];
        const std::uint32_t end = batch.seq_offsets[i + 1u];
        if (end < begin || end > batch.total_tokens) {
            return Status::out_of_range(
                "LegacyGraphModelRunner::forward_step invalid seq_offsets", __FILE__, __LINE__);
        }
        std::vector<std::int32_t> prompt(
            batch.token_ids + begin, batch.token_ids + end);
        scheduling::SamplingConfig sampling{};
        if (batch.sampling != nullptr && batch.sampling->per_seq_configs != nullptr &&
            i < batch.sampling->num_seqs) {
            sampling = batch.sampling->per_seq_configs[i];
        }
        auto req_id = session_->submit(
            std::move(prompt), session_->config().max_seq_len, sampling);
        if (!req_id.ok()) {
            return req_id.status();
        }
        slot_to_request_.emplace(slot, req_id.value());
    }

    auto step_res = session_->step();
    if (!step_res.ok()) {
        return step_res.status();
    }

    output.num_output_rows = 0u;
    output.already_sampled = true;
    if (output.sampled_tokens_host != nullptr) {
        for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
            const std::uint32_t slot = batch.slot_ids[i];
            const auto it = slot_to_request_.find(slot);
            if (it == slot_to_request_.end()) {
                output.sampled_tokens_host[i] = -1;
                continue;
            }
            const auto view = session_->request(it->second);
            if (view.found && view.generated != nullptr && view.generated_size > 0u) {
                output.sampled_tokens_host[i] = view.generated[view.generated_size - 1u];
                ++output.num_output_rows;
            } else {
                output.sampled_tokens_host[i] = -1;
            }
        }
    }
    return Status::make_ok();
}

Status register_standard_legacy_runners(ModelRegistry& registry) {
    if (registry.has_key("legacy_graph")) {
        return Status::make_ok();
    }
    ModelRegistration reg;
    reg.key = "legacy_graph";
    reg.dir_matcher = [](const std::string& dir) {
        return is_legacy_graph_dir(dir);
    };
    reg.factory = [](const RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<IModelRunner>> {
        auto created = LegacyGraphModelRunner::create(cfg);
        if (!created.ok()) {
            return created.status();
        }
        return std::unique_ptr<IModelRunner>(created.release());
    };
    return registry.register_model(std::move(reg));
}

Status register_all_runners(ModelRegistry& registry) {
    Status st = register_standard_legacy_runners(registry);
    if (!st.ok()) {
        return st;
    }
    return models::register_builtin_runners(registry);
}

}
