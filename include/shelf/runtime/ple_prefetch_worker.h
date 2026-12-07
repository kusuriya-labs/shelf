#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/runtime_tuning.h>
#include <shelf/core/status.h>
#include <shelf/runtime/executor.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <future>
#include <new>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace shelf {
namespace runtime {

inline bool ple_prefetch_enabled() noexcept {
    const auto& proc_tuning = ::shelf::core::process_runtime_tuning();
    if (proc_tuning.ple_prefetch.has_value()) return *proc_tuning.ple_prefetch;
    const char* env = std::getenv("SHELF_PLE_PREFETCH");
    return env == nullptr || env[0] == '\0' || env[0] != '0';
}

struct PlePrefetchKey {
    uint64_t request_id = 0u;
    uint32_t begin = 0u;
    uint32_t end = 0u;

    bool operator==(const PlePrefetchKey& other) const noexcept {
        return request_id == other.request_id && begin == other.begin && end == other.end;
    }
};

struct PlePrefetchItem {
    std::vector<int32_t> prefix_tail;
    std::vector<int32_t> tokens;
};

class PlePrefetchWorker {
 public:
    explicit PlePrefetchWorker(ExternalInputStatelessFn gather) : gather_(std::move(gather)) {
        worker_ = std::thread([this] { run(); });
    }

    ~PlePrefetchWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            job_.reset();
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    PlePrefetchWorker(const PlePrefetchWorker&) = delete;
    PlePrefetchWorker& operator=(const PlePrefetchWorker&) = delete;

    void submit(std::vector<PlePrefetchKey> keys, std::vector<PlePrefetchItem> items) {
        if (keys.empty() || keys.size() != items.size() || !gather_) {
            clear_pending();
            return;
        }
        Job next([this, items = std::move(items)]() -> Result<std::vector<bf16_t>> {
            try {
                return gather_rows(items);
            } catch (const std::bad_alloc&) {
                return Status::insufficient_memory("PLE prefetch", __FILE__, __LINE__);
            } catch (const std::exception& e) {
                return Status::invalid_state(e.what(), __FILE__, __LINE__);
            } catch (...) {
                return Status::invalid_state("PLE prefetch failed", __FILE__, __LINE__);
            }
        });
        pending_future_ = next.get_future();
        pending_keys_ = std::move(keys);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = std::move(next);
        }
        cv_.notify_one();
    }

    bool try_take(const std::vector<PlePrefetchKey>& keys,
                  std::vector<bf16_t>& out,
                  Status& error) {
        error = Status::make_ok();
        if (!pending_future_.valid() || pending_keys_ != keys) {
            clear_pending();
            return false;
        }
        auto fut = std::move(pending_future_);
        pending_keys_.clear();
        auto res = fut.get();
        if (!res.ok()) {
            error = res.status();
            return false;
        }
        out = std::move(res.value());
        return true;
    }

    void clear_pending() noexcept {
        pending_keys_.clear();
        pending_future_ = {};
        std::lock_guard<std::mutex> lock(mutex_);
        job_.reset();
    }

    static PlePrefetchItem make_item(const int32_t* prompt_tokens, uint32_t begin, uint32_t end,
                                     uint32_t history_tokens) {
        const uint32_t tail = std::min(history_tokens, begin);
        PlePrefetchItem item;
        item.prefix_tail.assign(prompt_tokens + (begin - tail), prompt_tokens + begin);
        item.tokens.assign(prompt_tokens + begin, prompt_tokens + end);
        return item;
    }

 private:
    using Job = std::packaged_task<Result<std::vector<bf16_t>>()>;

    Result<std::vector<bf16_t>> gather_rows(const std::vector<PlePrefetchItem>& items) {
        std::vector<bf16_t> combined;
        std::vector<bf16_t> piece;
        std::size_t total_rows = 0u;
        for (const auto& item : items) total_rows += item.tokens.size();
        std::size_t width = 0u;
        for (const auto& item : items) {
            piece.clear();
            const auto st = gather_(item.prefix_tail, item.tokens, piece);
            if (!st.ok()) return st;
            const auto rows = item.tokens.size();
            if (rows == 0u || piece.empty() || piece.size() % rows != 0u ||
                (width != 0u && piece.size() / rows != width))
                return Status::invalid_state("invalid PLE prefetch shape", __FILE__, __LINE__);
            if (items.size() == 1u) return piece;
            if (width == 0u) {
                width = piece.size() / rows;
                if (total_rows > combined.max_size() / width)
                    return Status::overflow("PLE prefetch rows", __FILE__, __LINE__);
                combined.reserve(total_rows * width);
            }
            combined.insert(combined.end(), piece.begin(), piece.end());
        }
        return combined;
    }

    void run() {
        while (true) {
            Job local;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || job_.has_value(); });
                if (stop_) return;
                local = std::move(*job_);
                job_.reset();
            }
            local();
        }
    }

    ExternalInputStatelessFn gather_;
    std::thread worker_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::optional<Job> job_;
    bool stop_ = false;
    std::vector<PlePrefetchKey> pending_keys_;
    std::future<Result<std::vector<bf16_t>>> pending_future_;
};

}
}
