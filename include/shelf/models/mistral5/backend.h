#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/graph.h>
#include <shelf/models/mistral5/residency.h>
#include <shelf/models/mistral5/tp_team.h>
#include <shelf/runtime/inference_backend.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::int32_t kMistral5BosTokenId = 1;
inline constexpr std::int32_t kMistral5EosTokenId = 2;

struct BackendConfig {
    std::vector<int> devices;
    std::uint32_t max_seq_len = 2048u;
    std::uint32_t max_batch_rows = 64u;
    std::size_t arena_bytes_per_rank = 0u;
    bool force_bf16_kv = false;
    bool validate_qscales = true;
    DcpMode dcp_mode = DcpMode::Auto;
    std::uint32_t dcp_page_size = kDcpPageSize;
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto;
    GraphMode graph_mode = GraphMode::Auto;
};

class Executor {
public:
    static Result<std::unique_ptr<Executor>> create(std::unique_ptr<Residency> residency);
    ~Executor();

    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

    Status reset();
    Result<std::vector<float>> forward_last_logits(std::span<const std::int32_t> tokens);
    Result<std::vector<float>> forward_all_logits(std::span<const std::int32_t> tokens);
    Result<std::int32_t> forward_last_argmax(std::span<const std::int32_t> tokens);
    std::uint32_t seq_len() const noexcept;
    const Mistral5Config& config() const noexcept;
    const Residency& residency() const noexcept { return *residency_; }
    const Mistral5GraphCache& graph_cache() const noexcept { return *graph_cache_; }
    Status shutdown() noexcept;

private:
    explicit Executor(std::unique_ptr<Residency> residency);
    Status validate_tokens(std::span<const std::int32_t> tokens) const;
    Status forward_chunk(
        std::span<const std::int32_t> chunk,
        bool all_logits = false,
        bool include_argmax = false);
    Status run_rank_chunk(
        std::uint32_t rank,
        std::uint32_t rows,
        std::uint32_t base_pos,
        bool all_logits = false,
        bool include_argmax = false,
        bool capturing = false,
        const Mistral5StepDescriptor* step_desc = nullptr,
        bool dcp_sparse_topk = false);

    std::unique_ptr<Residency> residency_;
    std::unique_ptr<TpTeam> team_;
    std::unique_ptr<Mistral5GraphCache> graph_cache_;
    bool shut_down_ = false;
};

std::int32_t sample_logits_cpu(
    std::span<const float> logits,
    const runtime::SamplingConfig& sampling,
    std::uint64_t& rng_state);

Result<std::unique_ptr<runtime::IInferenceBackend>> create_mistral5_backend(
    const std::string& model_dir,
    const BackendConfig& config = {});

}
