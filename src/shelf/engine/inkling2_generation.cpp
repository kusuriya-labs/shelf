#include <shelf/engine/inkling2_generation.h>
#include <shelf/models/loaded_model.h>

#include <algorithm>
#include <cmath>
#include <string_view>

namespace shelf::engine {
namespace {

Result<std::vector<std::uint32_t>> generate(const std::string& dir, std::span<const std::uint32_t> prompt,
                                            std::size_t count, const inkling2::Config& config,
                                            gpu::GpuArena& arena) {
    auto model = models::LoadedModel::load(dir, arena, nullptr);
    if (!model.ok()) return model.status();
    auto executor = model.value().create_inkling2_executor(arena, prompt.size() + count - 1, nullptr);
    if (!executor.ok()) return executor.status();
    auto& e = executor.value();
    auto logits = e.forward(prompt, inkling2::Executor::Output::Last);
    if (!logits.ok()) return logits.status();
    const auto vocab = config.unpadded_vocab;
    std::vector<std::uint32_t> generated;
    for (std::size_t i = 0; i < count; ++i) {
        const auto begin = logits.value().end() - vocab;
        const auto end = logits.value().end();
        if (std::any_of(begin, end, [](float x) { return !std::isfinite(x); }))
            return Status::invalid_state("inkling2: non-finite logits", __FILE__, __LINE__);
        generated.push_back(static_cast<std::uint32_t>(std::max_element(begin, end) - begin));
        if (config.eos_token == generated.back()) break;
        if (i + 1 < count) {
            logits = e.forward(std::span(generated).last(1));
            if (!logits.ok()) return logits.status();
        }
    }
    const auto closed = e.shutdown();
    if (!closed.ok()) return closed;
    return generated;
}

}

Result<std::vector<std::uint32_t>> generate_inkling2(
    const std::string& dir, std::span<const std::int32_t> ids, std::size_t count,
    std::size_t arena_bytes) {
    auto c = inkling2::probe_config(dir);
    if (!c.ok()) return c.status();
    if (!c.value()) return Status::unsupported("not an inkling2 model", __FILE__, __LINE__);
    if (!count || ids.empty() || ids.size() > c.value()->max_length ||
        count - 1 > c.value()->max_length - ids.size() ||
        std::any_of(ids.begin(), ids.end(), [&](auto x) {
            return x < 0 || static_cast<std::size_t>(x) >= c.value()->unpadded_vocab;
        }))
        return Status::invalid_argument("inkling2: invalid prompt or context length", __FILE__, __LINE__);
    std::size_t free = 0, total = 0;
    hipDeviceProp_t props{};
    auto check = hipGetDeviceProperties(&props, 0);
    auto device = gpu::ScopedDevice::create(0);
    if (!device.ok()) return device.status();
    if (check == hipSuccess) check = hipMemGetInfo(&free, &total);
    if (check != hipSuccess)
        return Status::hip_error("inkling2: inspect GPU 0", hipGetErrorString(check), __FILE__, __LINE__);
    if (!std::string_view(props.gcnArchName).starts_with("gfx1201"))
        return Status::unsupported("inkling2: GPU 0 must be gfx1201", __FILE__, __LINE__);
    if (arena_bytes > free)
        return Status::insufficient_memory("inkling2: arena exceeds free VRAM", __FILE__, __LINE__);
    auto arena = gpu::GpuArena::create(0, arena_bytes);
    if (!arena.ok()) return arena.status();
    const std::vector<std::uint32_t> prompt(ids.begin(), ids.end());
    auto result = generate(dir, prompt, count, *c.value(), arena.value());
    const auto shutdown = arena.value().shutdown();
    if (!shutdown.ok()) return result.ok() ? shutdown : shutdown.with_context(result.status().message());
    return result;
}

}
