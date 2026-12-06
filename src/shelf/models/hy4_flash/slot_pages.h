#pragma once

#include <cstddef>
#include <cstdio>
#include <stdexcept>

namespace shelf::hy4 {

class PageReleaseResult {
public:
    template<class Release>
    void attempt(Release release) noexcept {
        try {
            release();
        } catch (const std::exception& error) {
            if (ok()) {
                const char* reason = *error.what() ? error.what() : "KV ページの解放に失敗しました";
                std::snprintf(message_, sizeof(message_), "%s", reason);
            }
        } catch (...) {
            if (ok()) std::snprintf(message_, sizeof(message_), "KV ページの解放に失敗しました");
        }
    }
    bool ok() const noexcept { return !message_[0]; }
    void check() const {
        if (!ok()) throw std::runtime_error(message_);
    }
private:
    char message_[256]{};
};

template<class Release>
struct SlotPages {
    std::size_t count;
    Release release_slot;

    PageReleaseResult release() noexcept {
        PageReleaseResult result;
        for (auto slot = count; slot > 0; --slot)
            result.attempt([&] { release_slot(slot - 1); });
        if (result.ok()) count = 0;
        return result;
    }
    ~SlotPages() { release(); }
};

}
