#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/models/qwen4/moe/weights.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace shelf {
namespace qwen4 {
namespace moe {

// One tensor-parallel rank of a Qwen4-35B-A3B checkpoint. The config and weights are the
// shared Qwen4 ones, so the family shares the GDN+QSA+PLE layer stack; only the PLE table
// and the FP8 routed-expert loader are family-specific.
class Qwen4MoeModel final {
 public:
    Qwen4MoeModel(const Qwen4MoeModel&) = delete;
    Qwen4MoeModel& operator=(const Qwen4MoeModel&) = delete;
    Qwen4MoeModel(Qwen4MoeModel&&) noexcept = default;
    Qwen4MoeModel& operator=(Qwen4MoeModel&&) noexcept = default;
    ~Qwen4MoeModel() = default;

    static Result<Qwen4MoeModel> load_from_safetensors(
        const std::string& model_dir, std::uint32_t tp_size, std::uint32_t tp_rank,
        gpu::GpuArena& arena, hipStream_t stream, const LoadOptions& options = {},
        std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u);

    static Result<Qwen4MoeModel> adopt(RankWeights&& weights,
                                       qwen4::Qwen4TextConfig config,
                                       const std::string& model_dir = {});

    [[nodiscard]] const qwen4::Qwen4TextConfig& text_config() const noexcept {
        return config_;
    }
    [[nodiscard]] const RankWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const std::shared_ptr<const qwen_backbone::PleTable>& ple_table() const noexcept {
        return ple_table_;
    }

 private:
    Qwen4MoeModel(RankWeights&& weights, qwen4::Qwen4TextConfig config);

    RankWeights weights_;
    qwen4::Qwen4TextConfig config_;
    std::shared_ptr<const qwen_backbone::PleTable> ple_table_;
};

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
