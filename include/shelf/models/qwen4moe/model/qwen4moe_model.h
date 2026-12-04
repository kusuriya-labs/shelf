#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/models/common/qwen4_hybrid/ple_table.h>
#include <shelf/models/qwen4exp/model/qwen4exp_config.h>
#include <shelf/models/qwen4moe/weights/qwen4moe_weights.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace shelf {
namespace qwen4moe {

// One tensor-parallel rank of a Qwen4-35B-A3B checkpoint. The config and weights are held
// in the shared Qwen4 / Qwen4Exp lowering types so the family shares the GDN+QSA+PLE
// layer stack; only the PLE table and the FP8 routed-expert loader are family-specific.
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
                                       qwen4_hybrid::Qwen4TextConfig config,
                                       const std::string& model_dir = {});

    [[nodiscard]] const qwen4_hybrid::Qwen4TextConfig& text_config() const noexcept {
        return config_;
    }
    [[nodiscard]] const qwen4exp::Qwen4ExpTextConfig& lowering_config() const noexcept {
        return lowering_;
    }
    [[nodiscard]] const RankWeights& weights() const noexcept { return weights_; }
    [[nodiscard]] const std::shared_ptr<const qwen4_hybrid::PleTable>& ple_table() const noexcept {
        return ple_table_;
    }

 private:
    Qwen4MoeModel(RankWeights&& weights, qwen4_hybrid::Qwen4TextConfig config);

    RankWeights weights_;
    qwen4_hybrid::Qwen4TextConfig config_;
    qwen4exp::Qwen4ExpTextConfig lowering_;
    std::shared_ptr<const qwen4_hybrid::PleTable> ple_table_;
};

}  // namespace qwen4moe
}  // namespace shelf
