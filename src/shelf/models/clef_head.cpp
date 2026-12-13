#include <shelf/models/clef_head.h>

#include <shelf/models/qwen4/clef/clef_head_config.h>
#include <shelf/models/qwen4/clef/clef_head_executor.h>

#include <algorithm>
#include <utility>

namespace shelf::models {

struct ClefHeadSession::Impl {
    qwen4::clef::ClefHeadRuntime runtime;
};

ClefHeadSession::ClefHeadSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

ClefHeadSession::~ClefHeadSession() noexcept = default;

Result<ClefHeadReservePlan> ClefHeadSession::plan_reserve(
    const std::string& model_dir,
    std::uint32_t expected_hidden_size,
    std::uint32_t max_seq_len,
    bool prefix_cache_enabled,
    std::uint32_t page_tokens) {
    ClefHeadReservePlan plan{};
    if (!qwen4::clef::has_clef_head_files(model_dir)) return plan;

    const std::string cfg_path = model_dir + "/joint_head_config.json";
    auto cfg_res = qwen4::clef::load_clef_head_config(cfg_path);
    if (!cfg_res.ok()) return cfg_res.status();
    const qwen4::clef::ClefHeadConfig& cfg = cfg_res.value();
    if (expected_hidden_size != 0u && cfg.hidden_size != expected_hidden_size) {
        return Status::invalid_argument(
            "joint_head_config.json hidden_size does not match backbone",
            __FILE__, __LINE__);
    }

    plan.enabled = true;
    plan.hidden_size = cfg.hidden_size;
    plan.max_prompt_tokens = std::min<std::uint32_t>(max_seq_len, runtime::kClefMaxPromptTokens);
    if (prefix_cache_enabled && page_tokens != 0u) {
        const std::uint32_t prompt_pages =
            (plan.max_prompt_tokens + page_tokens - 1u) / page_tokens;
        plan.cache_pages = std::min<std::uint32_t>(4096u, prompt_pages * 2u);
    }
    plan.reserve_bytes = qwen4::clef::ClefHeadRuntime::total_reserve_bytes(
        cfg, plan.max_prompt_tokens, plan.cache_pages, page_tokens);
    return plan;
}

Result<std::unique_ptr<ClefHeadSession>> ClefHeadSession::create(
    const std::string& model_dir,
    std::uint32_t expected_hidden_size,
    std::uint32_t max_prompt_tokens,
    std::uint32_t cache_pages,
    std::uint32_t page_tokens,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    auto weights_res = qwen4::clef::load_clef_head_gpu_weights(
        model_dir, expected_hidden_size, arena, stream);
    if (!weights_res.ok()) return weights_res.status();
    auto impl = std::make_unique<Impl>();
    impl->runtime.weights = weights_res.release();
    auto exec_res = qwen4::clef::ClefHeadExecutor::create(
        &impl->runtime.weights, max_prompt_tokens, arena);
    if (!exec_res.ok()) return exec_res.status();
    impl->runtime.executor = exec_res.release();
    auto cache_res = qwen4::clef::ClefHiddenCache::create(
        arena, cache_pages, page_tokens, impl->runtime.weights.config.hidden_size);
    if (!cache_res.ok()) return cache_res.status();
    impl->runtime.hidden_cache = cache_res.release();
    return std::unique_ptr<ClefHeadSession>(new ClefHeadSession(std::move(impl)));
}

std::uint32_t ClefHeadSession::max_prompt_tokens() const noexcept {
    return impl_->runtime.executor.max_prompt_tokens();
}

std::uint32_t ClefHeadSession::hidden_size() const noexcept {
    return impl_->runtime.weights.config.hidden_size;
}

bool ClefHeadSession::hidden_cache_enabled() const noexcept {
    return impl_->runtime.hidden_cache.enabled();
}

bf16_t* ClefHeadSession::normalized_hidden_buffer() const noexcept {
    return impl_->runtime.executor.normalized_hidden_buffer();
}

Status ClefHeadSession::validate_request(
    const runtime::ClefDecideRequest& request,
    std::size_t vocab_size) const {
    return qwen4::clef::validate_clef_decide_request(
        request, max_prompt_tokens(), vocab_size);
}

bool ClefHeadSession::lookup_cached_prefix(
    std::span<const std::int32_t> tokens,
    std::uint32_t page_tokens,
    std::uint32_t num_pages,
    std::vector<std::uint32_t>& out_slots) {
    const auto keys = qwen4::clef::compute_clef_page_keys(tokens, page_tokens);
    return impl_->runtime.hidden_cache.lookup_prefix(keys, num_pages, out_slots);
}

Status ClefHeadSession::gather_cached_pages(
    std::span<const std::uint32_t> slots,
    hipStream_t stream) {
    if (!hidden_cache_enabled() ||
        slots.size() > max_prompt_tokens() / impl_->runtime.hidden_cache.page_tokens()) {
        return Status::invalid_argument("invalid Clef cache gather range", __FILE__, __LINE__);
    }
    return impl_->runtime.hidden_cache.gather_pages(
        slots, impl_->runtime.executor.normalized_hidden_buffer(), stream);
}

Status ClefHeadSession::store_cached_pages(
    std::span<const std::int32_t> tokens,
    std::uint32_t page_tokens,
    std::uint32_t first_page,
    std::uint32_t page_count,
    hipStream_t stream) {
    if (page_count == 0u || !hidden_cache_enabled()) return Status::make_ok();
    const auto keys = qwen4::clef::compute_clef_page_keys(tokens, page_tokens);
    if (page_tokens != impl_->runtime.hidden_cache.page_tokens() ||
        first_page > keys.size() || page_count > keys.size() - first_page ||
        first_page + page_count > max_prompt_tokens() / page_tokens) {
        return Status::invalid_argument("invalid Clef cache page range", __FILE__, __LINE__);
    }
    const bf16_t* src_hn =
        impl_->runtime.executor.normalized_hidden_buffer() +
        static_cast<std::size_t>(first_page) * page_tokens * hidden_size();
    return impl_->runtime.hidden_cache.store_pages(
        std::span<const qwen4::clef::ClefPageKey>(keys.data() + first_page, page_count),
        src_hn, stream);
}

Status ClefHeadSession::normalize_hidden_chunk(
    const bf16_t* raw_hidden,
    std::uint32_t dst_offset,
    std::uint32_t rows,
    hipStream_t stream) {
    return impl_->runtime.executor.normalize_hidden_chunk(raw_hidden, dst_offset, rows, stream);
}

Result<std::vector<std::vector<float>>> ClefHeadSession::forward_normalized(
    std::uint32_t seq_len,
    const runtime::ClefDecideRequest& request,
    const bf16_t* lm_head_weight,
    std::size_t vocab_size,
    hipStream_t stream,
    double* out_head_ms) {
    return impl_->runtime.executor.forward_normalized(
        seq_len, request, lm_head_weight, vocab_size, stream, out_head_ms);
}

}
