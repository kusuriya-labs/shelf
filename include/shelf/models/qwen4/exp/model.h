#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/models/qwen4/exp/looped_adapter.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/qwen4/exp/weights.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace shelf {
namespace qwen4 {
namespace exp {

using PleTable = ::shelf::qwen_backbone::PleTable;

class Qwen4ExpModel final {
 public:
    Qwen4ExpModel(const Qwen4ExpModel&) = delete;
    Qwen4ExpModel& operator=(const Qwen4ExpModel&) = delete;
    Qwen4ExpModel(Qwen4ExpModel&&) noexcept = default;
    Qwen4ExpModel& operator=(Qwen4ExpModel&&) noexcept = default;
    ~Qwen4ExpModel() = default;

    static Result<Qwen4ExpModel> load_from_safetensors(
        const std::string& model_dir, std::uint32_t tp_size, std::uint32_t tp_rank,
        gpu::GpuArena& arena, hipStream_t stream,
        const Qwen4ExpLoadOptions& options = {},
        std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u);

    static Result<Qwen4ExpModel> adopt(Qwen4ExpRankWeights&& weights,
                                       Qwen4TextConfig config,
                                       const std::string& model_dir = {});

    [[nodiscard]] const Qwen4TextConfig& text_config() const noexcept { return config_; }
    [[nodiscard]] const Qwen4ExpRankWeights& weights() const noexcept { return weights_; }

    [[nodiscard]] const std::shared_ptr<const PleTable>& ple_table() const noexcept { return ple_table_; }

    void set_looped_adapter(std::shared_ptr<const Qwen4ExpLoopedAdapterWeights> adapter) noexcept {
        looped_adapter_ = std::move(adapter);
    }

    [[nodiscard]] const Qwen4ExpLoopedAdapterWeights* looped_adapter() const noexcept {
        return looped_adapter_.get();
    }

 private:
    Qwen4ExpModel(Qwen4ExpRankWeights&& weights, Qwen4TextConfig config);

    Qwen4ExpRankWeights weights_;
    Qwen4TextConfig config_;
    std::shared_ptr<const PleTable> ple_table_;
    std::shared_ptr<const Qwen4ExpLoopedAdapterWeights> looped_adapter_;
};

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
