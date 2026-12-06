#include <shelf/engine/inkling2_generation.h>

#include <shelf/engine/inference_backend.h>
#include <shelf/models/backend_factory.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

namespace shelf::engine {

Result<std::unique_ptr<IInferenceBackend>> create_inkling2_backend(
    const std::string& model_dir,
    std::size_t max_tokens,
    std::size_t arena_bytes) {
    return models::create_inkling2_backend(model_dir, max_tokens, arena_bytes);
}

Result<std::vector<std::uint32_t>> generate_inkling2(
    const std::string& dir, std::span<const std::int32_t> ids, std::size_t count,
    std::size_t arena_bytes) {
    if (!count || ids.empty() ||
        std::any_of(ids.begin(), ids.end(), [](std::int32_t x) { return x < 0; })) {
        return Status::invalid_argument(
            "inkling2: invalid prompt or context length", __FILE__, __LINE__);
    }
    auto backend_res = create_inkling2_backend(dir, ids.size() + count - 1u, arena_bytes);
    if (!backend_res.ok()) return backend_res.status();
    auto backend = backend_res.release();
    GenerationRequest req;
    req.prompt_tokens.assign(ids.begin(), ids.end());
    req.max_new_tokens = static_cast<std::uint32_t>(count);
    auto admit_res = backend->admit(std::move(req));
    if (!admit_res.ok()) {
        (void)backend->shutdown();
        return admit_res.status();
    }
    std::vector<std::uint32_t> generated;
    generated.reserve(count);
    while (true) {
        auto step_res = backend->step();
        if (!step_res.ok()) {
            const Status sd = backend->shutdown();
            return sd.ok() ? step_res.status() : sd.with_context(step_res.status().message());
        }
        for (const auto& ev : step_res.value().events) {
            if (ev.token >= 0) generated.push_back(static_cast<std::uint32_t>(ev.token));
        }
        if (step_res.value().idle) break;
    }
    const Status closed = backend->shutdown();
    if (!closed.ok()) return closed;
    return generated;
}

}
