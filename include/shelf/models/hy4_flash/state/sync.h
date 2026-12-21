#pragma once

#include <shelf/components/tp/abortable_barrier.h>

#include <cstdio>
#include <stdexcept>

namespace shelf::hy4 {
class CollectiveAborted : public std::runtime_error {
public:
    CollectiveAborted() : std::runtime_error("collective が中断されました") {}
};

struct WorkerError {
    char message[512]{};

    void capture() noexcept {
        try {
            throw;
        } catch (const std::exception &e) {
            std::snprintf(message, sizeof(message), "%s", *e.what() ? e.what() : "ワーカーで例外が発生しました");
        } catch (...) {
            std::snprintf(message, sizeof(message), "ワーカーで不明な例外が発生しました");
        }
    }
};

class SyncBarrier {
    runtime::AbortableBarrier barrier_;
public:
    explicit SyncBarrier(int participants)
        : barrier_(participants > 0 ? static_cast<std::uint32_t>(participants) : 1u) {}
    void arrive_and_wait() {
        if (!barrier_.arrive_and_wait())
            throw CollectiveAborted();
    }
    void abort() { barrier_.abort(); }
    void reset() { barrier_.reset(); }
};

enum class ReduceTransport { push, peer, host };
inline ReduceTransport select_reduce_transport(bool push, bool source_access, bool destination_access) {
    switch (runtime::select_reduce_transport(push, source_access, destination_access)) {
        case runtime::ReduceTransport::Push: return ReduceTransport::push;
        case runtime::ReduceTransport::Peer: return ReduceTransport::peer;
        case runtime::ReduceTransport::Host: return ReduceTransport::host;
    }
    return ReduceTransport::host;
}
}
