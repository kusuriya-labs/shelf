#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace shelf::runtime {

struct TokenPrefetchKey {
    uint64_t request_id = 0u;
    uint32_t begin = 0u;
    uint32_t end = 0u;

    bool operator==(const TokenPrefetchKey& other) const noexcept {
        return request_id == other.request_id && begin == other.begin && end == other.end;
    }
};

struct TokenPrefetchItem {
    std::vector<int32_t> prefix_tail;
    std::vector<int32_t> tokens;
};

inline TokenPrefetchItem make_token_prefetch_item(
    const int32_t* prompt_tokens, uint32_t begin, uint32_t end, uint32_t history_tokens) {
    const uint32_t tail = std::min(history_tokens, begin);
    TokenPrefetchItem item;
    item.prefix_tail.assign(prompt_tokens + (begin - tail), prompt_tokens + begin);
    item.tokens.assign(prompt_tokens + begin, prompt_tokens + end);
    return item;
}

class ITokenPrefetcher {
 public:
    virtual ~ITokenPrefetcher() = default;
    virtual void submit(std::vector<TokenPrefetchKey> keys,
                        std::vector<TokenPrefetchItem> items) = 0;
    virtual bool try_take(const std::vector<TokenPrefetchKey>& keys,
                          std::vector<bf16_t>& out,
                          Status& error) = 0;
    virtual void clear_pending() noexcept = 0;
};

using TokenPrefetchStatelessFn = std::function<Status(
    std::span<const int32_t>, std::span<const int32_t>, std::vector<bf16_t>&)>;
using TokenPrefetcherFactory = std::function<std::unique_ptr<ITokenPrefetcher>(
    TokenPrefetchStatelessFn)>;
using TokenPrefetchEnabledFn = bool (*)() noexcept;

}
