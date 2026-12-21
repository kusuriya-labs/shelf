#include <shelf/models/inkling2/runner.h>

#include <shelf/core/gpu/gfx_arch.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>

namespace shelf::inkling2 {

Inkling2Runner::Inkling2Runner(
    gpu::ScopedDevice device,
    gpu::GpuArena arena,
    Config config,
    Executor executor)
    : device_(std::move(device)),
      arena_(std::move(arena)),
      config_(std::move(config)),
      executor_(std::move(executor)) {
    runtime_info_.vocab_size = static_cast<std::uint32_t>(config_.unpadded_vocab);
    runtime_info_.hidden_size = static_cast<std::uint32_t>(config_.hidden);
    runtime_info_.num_layers = static_cast<std::uint32_t>(Config::layers);
    runtime_info_.max_position_embeddings = static_cast<std::uint32_t>(config_.max_length);
    runtime_info_.supports_prefix_cache = false;
    runtime_info_.supports_hip_graph = false;
    runtime_info_.has_recurrent_state = true;
    if (config_.eos_token.has_value() && *config_.eos_token < config_.unpadded_vocab) {
        runtime_info_.stop_tokens.push_back(static_cast<int>(*config_.eos_token));
    }
    capabilities_.supports_fused_sampling = true;
    capabilities_.max_tp_size = 1u;
}

Inkling2Runner::~Inkling2Runner() noexcept {
    (void)shutdown();
}

Result<std::unique_ptr<Inkling2Runner>> Inkling2Runner::create(
    const engine::RunnerOpenConfig& config) {
    auto probed = probe_config(config.model_dir);
    if (!probed.ok()) {
        return probed.status();
    }
    if (!probed.value()) {
        return Status::unsupported("not an inkling2 model", __FILE__, __LINE__);
    }
    const std::size_t max_tokens =
        config.max_seq_len != 0u ? static_cast<std::size_t>(config.max_seq_len)
                                 : probed.value()->max_length;
    if (max_tokens == 0u || max_tokens > probed.value()->max_length) {
        return Status::invalid_argument(
            "inkling2: invalid prompt or context length", __FILE__, __LINE__);
    }
    const int dev_id = config.devices.empty() ? 0 : config.devices[0];
    std::size_t free_bytes = 0u;
    std::size_t total_bytes = 0u;
    hipDeviceProp_t props{};
    hipError_t check = hipGetDeviceProperties(&props, dev_id);
    auto device = gpu::ScopedDevice::create(dev_id);
    if (!device.ok()) {
        return device.status();
    }
    if (check == hipSuccess) {
        check = hipMemGetInfo(&free_bytes, &total_bytes);
    }
    if (check != hipSuccess) {
        return Status::hip_error(
            "inkling2: inspect GPU", hipGetErrorString(check), __FILE__, __LINE__);
    }
    if (!gpu::is_rdna4_arch_name(props.gcnArchName)) {
        return Status::unsupported(
            "inkling2: GPU must be RDNA4 (gfx1201 / gfx1200)", __FILE__, __LINE__);
    }
    const std::size_t arena_bytes =
        config.arena_bytes != 0u ? config.arena_bytes : (free_bytes * 8u) / 10u;
    if (arena_bytes > free_bytes) {
        return Status::insufficient_memory(
            "inkling2: arena exceeds free VRAM", __FILE__, __LINE__);
    }
    auto arena = gpu::GpuArena::create(dev_id, arena_bytes);
    if (!arena.ok()) {
        return arena.status();
    }
    auto weights_res = ModelWeights::load(config.model_dir, arena.value(), nullptr);
    if (!weights_res.ok()) {
        (void)arena.value().shutdown();
        return weights_res.status();
    }
    auto weights = std::make_shared<ModelWeights>(weights_res.release());
    auto executor = Executor::create(weights, arena.value(), max_tokens, nullptr);
    if (!executor.ok()) {
        (void)arena.value().shutdown();
        return executor.status();
    }
    return std::unique_ptr<Inkling2Runner>(new Inkling2Runner(
        device.release(), arena.release(), *probed.value(), executor.release()));
}

Status Inkling2Runner::bind_resources(
    state::OpaqueStatePool*,
    engine::tp::P2pRingGroup*,
    std::span<const int>) {
    if (shut_down_) {
        return Status::invalid_state("inkling2 runner is shut down", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status Inkling2Runner::shutdown() noexcept {
    if (shut_down_) {
        return Status::make_ok();
    }
    shut_down_ = true;
    active_slot_ = 0xFFFFFFFFu;
    const Status ex_st = executor_.shutdown();
    const Status arena_st = arena_.shutdown();
    if (!ex_st.ok()) {
        return ex_st;
    }
    return arena_st;
}

Status Inkling2Runner::forward_step(
    const engine::StepBatch& batch,
    engine::StepOutput& output) {
    if (shut_down_) {
        return Status::invalid_state("inkling2 runner is shut down", __FILE__, __LINE__);
    }
    if (batch.num_seqs != 1u || batch.slot_ids == nullptr ||
        batch.token_ids == nullptr || batch.seq_offsets == nullptr) {
        return Status::unsupported(
            "inkling2 runner supports single active sequence per step", __FILE__, __LINE__);
    }
    const std::uint32_t slot = batch.slot_ids[0];
    const std::uint32_t begin = batch.seq_offsets[0];
    const std::uint32_t end = batch.seq_offsets[1];
    if (end <= begin || end > batch.total_tokens) {
        return Status::invalid_argument(
            "inkling2: invalid batch seq_offsets", __FILE__, __LINE__);
    }
    const bool starts_at_zero = batch.positions != nullptr && batch.positions[begin] == 0u;
    if (slot != active_slot_ || starts_at_zero) {
        executor_.reset();
        active_slot_ = slot;
    }

    std::vector<std::uint32_t> tokens;
    tokens.reserve(end - begin);
    for (std::uint32_t i = begin; i < end; ++i) {
        const std::int32_t t = batch.token_ids[i];
        if (t < 0 || static_cast<std::size_t>(t) >= config_.unpadded_vocab) {
            return Status::invalid_argument(
                "inkling2: token id out of vocabulary range", __FILE__, __LINE__);
        }
        tokens.push_back(static_cast<std::uint32_t>(t));
    }

    auto logits = executor_.forward(tokens, Executor::Output::Last);
    if (!logits.ok()) {
        return logits.status();
    }
    const std::size_t vocab = config_.unpadded_vocab;
    const auto v_begin = logits.value().end() - static_cast<std::ptrdiff_t>(vocab);
    const auto v_end = logits.value().end();
    if (std::any_of(v_begin, v_end, [](float x) { return !std::isfinite(x); })) {
        return Status::invalid_state("inkling2: non-finite logits", __FILE__, __LINE__);
    }
    const auto tok = static_cast<std::int32_t>(std::max_element(v_begin, v_end) - v_begin);
    output.already_sampled = true;
    output.num_output_rows = 1u;
    if (output.sampled_tokens_host != nullptr) {
        output.sampled_tokens_host[0] = tok;
    }
    return Status::make_ok();
}

Status register_inkling2_runner(engine::ModelRegistry& registry) {
    if (registry.has_key("inkling2")) {
        return Status::make_ok();
    }
    engine::ModelRegistration reg;
    reg.key = "inkling2";
    reg.model_types = {"inkling2_loop"};
    reg.dir_matcher = [](const std::string& dir) {
        auto probed = probe_config(dir);
        return probed.ok() && probed.value().has_value();
    };
    reg.factory = [](const engine::RunnerOpenConfig& cfg)
        -> Result<std::unique_ptr<engine::IModelRunner>> {
        auto res = Inkling2Runner::create(cfg);
        if (!res.ok()) {
            return res.status();
        }
        return std::unique_ptr<engine::IModelRunner>(res.release());
    };
    return registry.register_model(std::move(reg));
}

}
