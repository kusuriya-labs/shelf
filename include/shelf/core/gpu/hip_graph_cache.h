#pragma once

#include <shelf/core/status.h>

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace shelf::gpu {

struct DefaultHipGraphOps {
    static hipError_t set_device(int device_id) noexcept {
        return hipSetDevice(device_id);
    }
    static hipError_t destroy_exec(hipGraphExec_t exec) noexcept {
        return hipGraphExecDestroy(exec);
    }
    static hipError_t begin_capture(hipStream_t stream, hipStreamCaptureMode mode) noexcept {
        return hipStreamBeginCapture(stream, mode);
    }
    static hipError_t end_capture(hipStream_t stream, hipGraph_t* graph) noexcept {
        return hipStreamEndCapture(stream, graph);
    }
    static hipError_t instantiate(hipGraphExec_t* exec, hipGraph_t graph) noexcept {
        return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0u);
    }
    static hipError_t destroy_graph(hipGraph_t graph) noexcept {
        return hipGraphDestroy(graph);
    }
};

template <class Ops = DefaultHipGraphOps>
inline Status destroy_graph_exec_on_device(int device_id, hipGraphExec_t& exec) noexcept {
    if (exec == nullptr) return Status::make_ok();
    const hipGraphExec_t handle = std::exchange(exec, nullptr);
    const hipError_t dev_err = Ops::set_device(device_id);
    const hipError_t err = Ops::destroy_exec(handle);
    if (dev_err != hipSuccess) {
        return Status::hip_error("hipSetDevice failed during graph exec destroy",
                                 hipGetErrorString(dev_err), __FILE__, __LINE__);
    }
    if (err != hipSuccess) {
        return Status::hip_error("hipGraphExecDestroy failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

template <class Ops = DefaultHipGraphOps>
class OwnedGraphExec {
public:
    OwnedGraphExec() = default;
    OwnedGraphExec(int device_id, hipGraphExec_t exec) noexcept
        : device_id_(device_id), exec_(exec) {}
    ~OwnedGraphExec() { (void)destroy(); }

    OwnedGraphExec(const OwnedGraphExec&) = delete;
    OwnedGraphExec& operator=(const OwnedGraphExec&) = delete;

    OwnedGraphExec(OwnedGraphExec&& other) noexcept
        : device_id_(other.device_id_), exec_(std::exchange(other.exec_, nullptr)) {}

    OwnedGraphExec& operator=(OwnedGraphExec&& other) noexcept {
        if (this != &other) {
            (void)destroy();
            device_id_ = other.device_id_;
            exec_ = std::exchange(other.exec_, nullptr);
        }
        return *this;
    }

    Status destroy() noexcept {
        return destroy_graph_exec_on_device<Ops>(device_id_, exec_);
    }

    void reset(int device_id, hipGraphExec_t exec) noexcept {
        (void)destroy();
        device_id_ = device_id;
        exec_ = exec;
    }

    hipGraphExec_t get() const noexcept { return exec_; }
    int device_id() const noexcept { return device_id_; }
    explicit operator bool() const noexcept { return exec_ != nullptr; }

private:
    int device_id_ = -1;
    hipGraphExec_t exec_ = nullptr;
};

template <class Ops = DefaultHipGraphOps>
class ScopedGraphCapture {
public:
    ScopedGraphCapture() = default;
    ~ScopedGraphCapture() { (void)cancel(); }

    ScopedGraphCapture(const ScopedGraphCapture&) = delete;
    ScopedGraphCapture& operator=(const ScopedGraphCapture&) = delete;

    bool active() const noexcept { return active_; }
    int device_id() const noexcept { return device_id_; }

    Status begin(int device_id,
                 hipStream_t stream,
                 hipStreamCaptureMode mode = hipStreamCaptureModeThreadLocal) noexcept {
        if (active_) {
            return Status::invalid_state("graph capture already active", __FILE__, __LINE__);
        }
        const hipError_t dev_err = Ops::set_device(device_id);
        if (dev_err != hipSuccess) {
            return Status::hip_error("hipSetDevice failed before capture",
                                     hipGetErrorString(dev_err), __FILE__, __LINE__);
        }
        const hipError_t err = Ops::begin_capture(stream, mode);
        if (err != hipSuccess) {
            return Status::hip_error("hipStreamBeginCapture failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        device_id_ = device_id;
        stream_ = stream;
        active_ = true;
        return Status::make_ok();
    }

    Status finish(hipGraphExec_t& out_exec) noexcept {
        if (!active_) {
            return Status::invalid_state("graph capture is not active", __FILE__, __LINE__);
        }
        active_ = false;
        hipGraph_t graph = nullptr;
        const hipError_t end_err = Ops::end_capture(stream_, &graph);
        if (end_err != hipSuccess) {
            if (graph != nullptr) (void)Ops::destroy_graph(graph);
            return Status::hip_error("hipStreamEndCapture failed",
                                     hipGetErrorString(end_err), __FILE__, __LINE__);
        }
        hipGraphExec_t exec = nullptr;
        const hipError_t inst_err = Ops::instantiate(&exec, graph);
        const hipError_t destroy_err = Ops::destroy_graph(graph);
        if (inst_err != hipSuccess) {
            if (exec != nullptr) (void)Ops::destroy_exec(exec);
            return Status::hip_error("hipGraphInstantiate failed",
                                     hipGetErrorString(inst_err), __FILE__, __LINE__);
        }
        if (destroy_err != hipSuccess) {
            (void)Ops::destroy_exec(exec);
            return Status::hip_error("hipGraphDestroy failed",
                                     hipGetErrorString(destroy_err), __FILE__, __LINE__);
        }
        out_exec = exec;
        return Status::make_ok();
    }

    Status cancel() noexcept {
        if (!active_) return Status::make_ok();
        active_ = false;
        Status first_err = Status::make_ok();
        const hipError_t dev_err = Ops::set_device(device_id_);
        if (dev_err != hipSuccess && first_err.ok()) {
            first_err = Status::hip_error("hipSetDevice failed during capture cancel",
                                          hipGetErrorString(dev_err), __FILE__, __LINE__);
        }
        hipGraph_t graph = nullptr;
        const hipError_t end_err = Ops::end_capture(stream_, &graph);
        if (graph != nullptr) {
            const hipError_t destroy_err = Ops::destroy_graph(graph);
            if (destroy_err != hipSuccess && first_err.ok()) {
                first_err = Status::hip_error("hipGraphDestroy failed during capture cancel",
                                              hipGetErrorString(destroy_err), __FILE__, __LINE__);
            }
        }
        if (end_err != hipSuccess && end_err != hipErrorStreamCaptureInvalidated && first_err.ok()) {
            first_err = Status::hip_error("hipStreamEndCapture failed during capture cancel",
                                          hipGetErrorString(end_err), __FILE__, __LINE__);
        }
        return first_err;
    }

private:
    int device_id_ = -1;
    hipStream_t stream_ = nullptr;
    bool active_ = false;
};

template <class Key, std::size_t MaxRanks = 4u>
struct HipGraphCacheEntry {
    Key key{};
    std::array<hipGraphExec_t, MaxRanks> exec{};
    std::array<int, MaxRanks> device_ids{};
    std::uint32_t tp_size = 0u;
    std::uint64_t last_use = 0u;
};

template <class Key, std::size_t MaxRanks = 4u, class Ops = DefaultHipGraphOps>
class HipGraphLruCache {
public:
    using Entry = HipGraphCacheEntry<Key, MaxRanks>;

    explicit HipGraphLruCache(std::size_t max_entries = 96u)
        : max_entries_(max_entries > 0u ? max_entries : 1u) {
        entries_.reserve(max_entries_);
    }

    ~HipGraphLruCache() { (void)invalidate_and_destroy(); }

    HipGraphLruCache(const HipGraphLruCache&) = delete;
    HipGraphLruCache& operator=(const HipGraphLruCache&) = delete;

    Entry* find(const Key& key) noexcept {
        for (auto& e : entries_) {
            if (e.key == key) return &e;
        }
        return nullptr;
    }

    const Entry* find(const Key& key) const noexcept {
        for (const auto& e : entries_) {
            if (e.key == key) return &e;
        }
        return nullptr;
    }

    void prepare_insert() { entries_.reserve(entries_.size() + 1u); }

    Entry& insert(Entry&& entry) {
        entry.last_use = captures_ + replays_ + 1u;
        for (auto& e : entries_) {
            if (e.key == entry.key) {
                (void)destroy_entry(e);
                e = std::move(entry);
                ++captures_;
                return e;
            }
        }
        if (entries_.size() >= max_entries_) {
            std::size_t victim = 0u;
            for (std::size_t i = 1u; i < entries_.size(); ++i) {
                if (entries_[i].last_use < entries_[victim].last_use) victim = i;
            }
            (void)destroy_entry(entries_[victim]);
            entries_[victim] = std::move(entry);
            ++captures_;
            ++evictions_;
            return entries_[victim];
        }
        entries_.push_back(std::move(entry));
        ++captures_;
        return entries_.back();
    }

    Status invalidate_and_destroy() noexcept {
        Status first_err = Status::make_ok();
        for (auto& e : entries_) {
            Status st = destroy_entry(e);
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        entries_.clear();
        return first_err;
    }

    std::size_t size() const noexcept { return entries_.size(); }
    std::size_t max_entries() const noexcept { return max_entries_; }
    std::uint64_t captures() const noexcept { return captures_; }
    std::uint64_t replays() const noexcept { return replays_; }
    std::uint64_t fallbacks() const noexcept { return fallbacks_; }
    std::uint64_t evictions() const noexcept { return evictions_; }
    bool is_capture_disabled() const noexcept { return capture_disabled_; }

    void record_replay(Entry& entry) noexcept {
        ++replays_;
        entry.last_use = captures_ + replays_;
    }
    void record_fallback() noexcept { ++fallbacks_; }
    void disable_capture() noexcept { capture_disabled_ = true; }

private:
    static Status destroy_entry(Entry& e) noexcept {
        Status first_err = Status::make_ok();
        for (std::uint32_t r = 0u; r < e.tp_size && r < MaxRanks; ++r) {
            Status st = destroy_graph_exec_on_device<Ops>(e.device_ids[r], e.exec[r]);
            if (!st.ok() && first_err.ok()) first_err = st;
        }
        return first_err;
    }

    std::size_t max_entries_ = 96u;
    std::vector<Entry> entries_;
    std::uint64_t captures_ = 0u;
    std::uint64_t replays_ = 0u;
    std::uint64_t fallbacks_ = 0u;
    std::uint64_t evictions_ = 0u;
    bool capture_disabled_ = false;
};

}
