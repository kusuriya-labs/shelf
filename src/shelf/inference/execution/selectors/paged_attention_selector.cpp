#include <shelf/inference/execution/selectors/paged_attention_selector.h>
#include <shelf/inference/execution/selectors/selector_limits.h>

namespace shelf::execution {
namespace {

constexpr uint32_t kSupportedPageTokens = 16u;
constexpr uint32_t kSupportedMaxVisibleTokens = 6291456u;

}

PagedAttentionImplementation
select_paged_attention_implementation(const PagedAttentionSelectorInput& input) {
    if (input.rows == 0u || input.rows > kOptimizedMaxRows)
        return PagedAttentionImplementation::Correctness;
    if (input.max_visible_tokens == 0u || input.max_visible_tokens > kSupportedMaxVisibleTokens)
        return PagedAttentionImplementation::Correctness;
    if (input.page_tokens != kSupportedPageTokens)
        return PagedAttentionImplementation::Correctness;
    if (input.q_heads == 0u || input.kv_heads == 0u || (input.q_heads % input.kv_heads) != 0u)
        return PagedAttentionImplementation::Correctness;

    if (input.head_dim == 128u) {
        if ((input.output_dtype == ::shelf::runtime::ValueDType::BF16 ||
             input.output_dtype == ::shelf::runtime::ValueDType::F32) &&
            (input.kv_dtype == ::shelf::kernel::KVCacheDType::BF16 ||
             input.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3 ||
             input.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4 ||
             input.kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV)) {
            return PagedAttentionImplementation::Optimized;
        }
        return PagedAttentionImplementation::Correctness;
    }

    if (input.head_dim == 256u) {
        if (input.output_dtype == ::shelf::runtime::ValueDType::F32 &&
            (input.kv_dtype == ::shelf::kernel::KVCacheDType::BF16 ||
             input.kv_dtype == ::shelf::kernel::KVCacheDType::FP8_E4M3 ||
             input.kv_dtype == ::shelf::kernel::KVCacheDType::ROTG4 ||
             input.kv_dtype == ::shelf::kernel::KVCacheDType::SR_KV)) {
            return PagedAttentionImplementation::Optimized;
        }
        return PagedAttentionImplementation::Correctness;
    }

    return PagedAttentionImplementation::Correctness;
}

}
