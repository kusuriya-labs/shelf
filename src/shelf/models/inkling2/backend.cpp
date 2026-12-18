#include <shelf/models/backend_factory.h>

#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/arena.h>
#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/models/inkling2/executor.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace shelf::models {
namespace {

class Inkling2Backend final : public runtime::IInferenceBackend {
public:
    Inkling2Backend(gpu::ScopedDevice device,
                    gpu::GpuArena arena,
                    inkling2::Config config,
                    inkling2::Executor executor)
        : device_(std::move(device)),
          arena_(std::move(arena)),
          config_(std::move(config)),
          executor_(std::move(executor)) {}

    ~Inkling2Backend() override {
        (void)shutdown();
    }

    Result<runtime::BackendRequestId> admit(runtime::GenerationRequest&& req) override {
        if (shut_down_) {
            return Status::invalid_state("inkling2 backend is shut down", __FILE__, __LINE__);
        }
        if (active_.has_value()) {
            return Status::unsupported("inkling2 backend supports one active request at a time",
                                       __FILE__, __LINE__);
        }
        if (req.max_new_tokens == 0u || req.prompt_tokens.empty() ||
            req.prompt_tokens.size() > config_.max_length ||
            req.max_new_tokens - 1u > config_.max_length - req.prompt_tokens.size() ||
            std::any_of(req.prompt_tokens.begin(), req.prompt_tokens.end(), [&](std::int32_t x) {
                return x < 0 || static_cast<std::size_t>(x) >= config_.unpadded_vocab;
            })) {
            return Status::invalid_argument(
                "inkling2: invalid prompt or context length", __FILE__, __LINE__);
        }
        ActiveRequest state;
        state.id = next_id_++;
        state.prompt.assign(req.prompt_tokens.begin(), req.prompt_tokens.end());
        state.max_new_tokens = req.max_new_tokens;
        executor_.reset();
        active_ = std::move(state);
        return active_->id;
    }

    Status cancel(runtime::BackendRequestId id) override {
        if (active_.has_value() && active_->id == id) {
            active_.reset();
            executor_.reset();
        }
        return Status::make_ok();
    }

    Result<runtime::StepEvents> step() override {
        if (shut_down_) {
            return Status::invalid_state("inkling2 backend is shut down", __FILE__, __LINE__);
        }
        runtime::StepEvents out;
        if (!active_.has_value()) {
            out.idle = true;
            return out;
        }
        auto& req = *active_;
        if (req.generated > 0u && executor_.mcu_decode()) {
            const std::size_t rem = req.max_new_tokens - req.generated;
            const std::size_t steps = std::min<std::size_t>(rem, inkling2::inkling2_mcu_burst_cap());
            auto burst = executor_.decode_greedy_burst(req.last_token, steps, true);
            if (!burst.ok()) return burst.status();
            const auto& toks = burst.value();
            for (std::size_t i = 0; i < toks.size(); ++i) {
                const std::uint32_t token = toks[i];
                req.last_token = token;
                ++req.generated;
                const bool hit_eos = config_.eos_token == token;
                const bool hit_limit = req.generated >= req.max_new_tokens;
                runtime::StepTokenEvent ev;
                ev.id = req.id;
                ev.token = static_cast<std::int32_t>(token);
                ev.finished = hit_eos || hit_limit;
                if (hit_eos) {
                    ev.finish_reason = runtime::FinishReason::Eos;
                } else if (hit_limit) {
                    ev.finish_reason = runtime::FinishReason::MaxNewTokens;
                }
                out.events.push_back(std::move(ev));
                if (hit_eos || hit_limit) {
                    active_.reset();
                    out.idle = true;
                    break;
                }
            }
            return out;
        }
        Result<std::vector<float>> logits = req.generated == 0u
            ? executor_.forward(req.prompt, inkling2::Executor::Output::Last)
            : executor_.forward(std::span<const std::uint32_t>(&req.last_token, 1u),
                                inkling2::Executor::Output::Last);
        if (!logits.ok()) return logits.status();

        const std::size_t vocab = config_.unpadded_vocab;
        const auto begin = logits.value().end() - static_cast<std::ptrdiff_t>(vocab);
        const auto end = logits.value().end();
        if (std::any_of(begin, end, [](float x) { return !std::isfinite(x); })) {
            return Status::invalid_state("inkling2: non-finite logits", __FILE__, __LINE__);
        }
        const auto token = static_cast<std::uint32_t>(std::max_element(begin, end) - begin);
        req.last_token = token;
        ++req.generated;

        const bool hit_eos = config_.eos_token == token;
        const bool hit_limit = req.generated >= req.max_new_tokens;
        runtime::StepTokenEvent ev;
        ev.id = req.id;
        ev.token = static_cast<std::int32_t>(token);
        ev.finished = hit_eos || hit_limit;
        if (hit_eos) {
            ev.finish_reason = runtime::FinishReason::Eos;
        } else if (hit_limit) {
            ev.finish_reason = runtime::FinishReason::MaxNewTokens;
        }
        out.events.push_back(std::move(ev));

        if (hit_eos || hit_limit) {
            active_.reset();
            out.idle = true;
        }
        return out;
    }

    runtime::BackendDiagnostics diagnostics() const override {
        runtime::BackendDiagnostics d;
        d.backend_name = "inkling2";
        d.active_requests = active_.has_value() ? 1u : 0u;
        d.arena_used_bytes = arena_.used();
        d.arena_capacity_bytes = arena_.capacity();
        return d;
    }

    Status shutdown() noexcept override {
        if (shut_down_) return Status::make_ok();
        shut_down_ = true;
        active_.reset();
        const Status ex_st = executor_.shutdown();
        const Status arena_st = arena_.shutdown();
        if (!ex_st.ok()) return ex_st;
        return arena_st;
    }

private:
    struct ActiveRequest {
        runtime::BackendRequestId id = 0u;
        std::vector<std::uint32_t> prompt;
        std::uint32_t max_new_tokens = 0u;
        std::uint32_t generated = 0u;
        std::uint32_t last_token = 0u;
    };

    gpu::ScopedDevice device_;
    gpu::GpuArena arena_;
    inkling2::Config config_;
    inkling2::Executor executor_;
    std::optional<ActiveRequest> active_;
    runtime::BackendRequestId next_id_ = 1u;
    bool shut_down_ = false;
};

}

Result<std::unique_ptr<runtime::IInferenceBackend>> create_inkling2_backend(
    const std::string& model_dir,
    std::size_t max_tokens,
    std::size_t arena_bytes) {
    auto c = inkling2::probe_config(model_dir);
    if (!c.ok()) return c.status();
    if (!c.value()) return Status::unsupported("not an inkling2 model", __FILE__, __LINE__);
    if (max_tokens == 0u || max_tokens > c.value()->max_length) {
        return Status::invalid_argument(
            "inkling2: invalid prompt or context length", __FILE__, __LINE__);
    }
    std::size_t free_bytes = 0u;
    std::size_t total_bytes = 0u;
    hipDeviceProp_t props{};
    hipError_t check = hipGetDeviceProperties(&props, 0);
    auto device = gpu::ScopedDevice::create(0);
    if (!device.ok()) return device.status();
    if (check == hipSuccess) check = hipMemGetInfo(&free_bytes, &total_bytes);
    if (check != hipSuccess) {
        return Status::hip_error("inkling2: inspect GPU 0", hipGetErrorString(check),
                                 __FILE__, __LINE__);
    }
    if (!gpu::is_rdna4_arch_name(props.gcnArchName)) {
        return Status::unsupported("inkling2: GPU 0 must be RDNA4 (gfx1201 / gfx1200)", __FILE__, __LINE__);
    }
    if (arena_bytes > free_bytes) {
        return Status::insufficient_memory("inkling2: arena exceeds free VRAM", __FILE__, __LINE__);
    }
    auto arena = gpu::GpuArena::create(0, arena_bytes);
    if (!arena.ok()) return arena.status();
    auto weights_res = inkling2::ModelWeights::load(model_dir, arena.value(), nullptr);
    if (!weights_res.ok()) {
        (void)arena.value().shutdown();
        return weights_res.status();
    }
    auto weights = std::make_shared<inkling2::ModelWeights>(weights_res.release());
    auto executor = inkling2::Executor::create(weights, arena.value(), max_tokens, nullptr);
    if (!executor.ok()) {
        (void)arena.value().shutdown();
        return executor.status();
    }
    return std::unique_ptr<runtime::IInferenceBackend>(
        std::make_unique<Inkling2Backend>(
            device.release(), arena.release(), *c.value(), executor.release()));
}

}
