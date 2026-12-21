#include <shelf/core/memory/arena.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include "support/temp_dir.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {

using namespace shelf;
using namespace shelf::engine;
using namespace shelf::state;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <class T>
T take(Result<T> res) {
    require(res.ok(), res.status().message().c_str());
    return res.release();
}

std::map<void*, std::size_t> allocations;

class StubModelRunner final : public IModelRunner {
 public:
    explicit StubModelRunner(std::uint32_t vocab) {
        info_.vocab_size = vocab;
        info_.hidden_size = 256u;
        info_.num_layers = 4u;
        info_.page_size = 16u;
        info_.supports_prefix_cache = true;
        caps_.supports_speculative_decode = true;
        caps_.supports_fused_sampling = true;
        caps_.supports_prefix_state_snapshot = true;
        caps_.max_tp_size = 2u;
    }

    const models::ModelRuntimeInfo& runtime_info() const noexcept override { return info_; }
    RunnerCapabilities capabilities() const noexcept override { return caps_; }
    std::vector<StateSlotSpec> state_specs() const override {
        return {
            StateSlotSpec{
                .channel_id = 1u,
                .bytes_per_slot = 512u,
                .alignment = 256u,
                .lifetime = StateLifetime::PerSequenceFixed,
                .prefix_cache_serializable = true,
            },
        };
    }

    Status bind_resources(
        OpaqueStatePool* state_pool,
        tp::P2pRingGroup*,
        std::span<const int> devices) override {
        if (state_pool == nullptr || devices.empty()) {
            return Status::invalid_argument("bind_resources missing pool or devices", __FILE__, __LINE__);
        }
        pool_ = state_pool;
        devices_.assign(devices.begin(), devices.end());
        return Status::make_ok();
    }

    Status shutdown() noexcept override {
        pool_ = nullptr;
        devices_.clear();
        shutdown_called_ = true;
        return Status::make_ok();
    }

    Status forward_step(const StepBatch& batch, StepOutput& output) override {
        if (pool_ == nullptr || batch.num_seqs == 0u) {
            return Status::invalid_state("runner not bound or empty batch", __FILE__, __LINE__);
        }
        output.already_sampled = true;
        output.num_output_rows = batch.num_seqs;
        for (std::uint32_t i = 0u; i < batch.num_seqs; ++i) {
            const auto handle = pool_->slot_handle(1u, batch.slot_ids[i]);
            if (!handle.valid()) {
                return Status::invalid_state("slot not allocated in OpaqueStatePool", __FILE__, __LINE__);
            }
            auto* bytes = static_cast<std::uint8_t*>(handle.device_ptr);
            bytes[0] = static_cast<std::uint8_t>((batch.token_ids[batch.seq_offsets[i]] + 1) & 0xFF);
            if (output.sampled_tokens_host != nullptr) {
                output.sampled_tokens_host[i] = static_cast<std::int32_t>(bytes[0]);
            }
        }
        return Status::make_ok();
    }

    Status export_slot_state(std::uint32_t slot_id, std::vector<std::uint8_t>& out_blob) override {
        if (pool_ == nullptr) {
            return Status::invalid_state("runner not bound", __FILE__, __LINE__);
        }
        out_blob.assign(static_cast<std::size_t>(pool_->prefix_cache_export_bytes()), 0u);
        return pool_->export_slot_to_host(slot_id, out_blob.data(), out_blob.size(), nullptr);
    }

    Status import_slot_state(std::uint32_t slot_id, std::span<const std::uint8_t> blob) override {
        if (pool_ == nullptr) {
            return Status::invalid_state("runner not bound", __FILE__, __LINE__);
        }
        return pool_->import_slot_from_host(slot_id, blob.data(), blob.size(), nullptr);
    }

    bool shutdown_called() const noexcept { return shutdown_called_; }

 private:
    models::ModelRuntimeInfo info_{};
    RunnerCapabilities caps_{};
    OpaqueStatePool* pool_ = nullptr;
    std::vector<int> devices_;
    bool shutdown_called_ = false;
};

void test_registry_and_runner_lifecycle() {
    ModelRegistry registry;
    require(registry.register_model(ModelRegistration{
                .key = "stub_a",
                .model_types = {"stub_arch_v1"},
                .factory = [](const RunnerOpenConfig&) -> Result<std::unique_ptr<IModelRunner>> {
                    return std::unique_ptr<IModelRunner>(new StubModelRunner(32000u));
                },
            }).ok(),
            "register stub_a");

    require(registry.register_model(ModelRegistration{
                .key = "stub_a",
                .model_types = {"other"},
                .factory = [](const RunnerOpenConfig&) -> Result<std::unique_ptr<IModelRunner>> {
                    return std::unique_ptr<IModelRunner>(new StubModelRunner(1000u));
                },
            }).code() == Status::Code::invalid_state,
            "reject duplicate key");

    shelf_test::ScopedTempDir tmp("shelf-engine-core-");
    require(tmp.ok(), "temp dir");
    require(shelf_test::write_text_file(
                tmp.path() / "config.json", R"({"model_type":"stub_arch_v1","vocab_size":32000})"),
            "write config.json");

    const std::string resolved = take(registry.resolve_key_for_model_dir(tmp.path().string()));
    require(resolved == "stub_a", "resolve model_type -> stub_a");

    RunnerOpenConfig cfg;
    cfg.model_dir = tmp.path().string();
    cfg.devices = {0};
    auto runner = take(registry.create_for_model_dir(tmp.path().string(), cfg));
    require(runner->runtime_info().vocab_size == 32000u, "runtime_info vocab");
    require(runner->capabilities().supports_fused_sampling, "capabilities");

    auto arena = take(gpu::GpuArena::create(0, 4u << 20));
    const auto specs = runner->state_specs();
    auto pool = take(OpaqueStatePool::create(arena, specs, 4u));
    require(pool.allocate(0u).ok() && pool.allocate(1u).ok(), "allocate slots");

    const int devs[] = {0};
    require(runner->bind_resources(&pool, nullptr, devs).ok(), "bind_resources");

    const std::uint32_t slot_ids[] = {0u};
    const std::int32_t tokens[] = {41};
    const std::uint32_t positions[] = {0u};
    const std::uint32_t offsets[] = {0u, 1u};
    StepBatch batch{};
    batch.slot_ids = slot_ids;
    batch.token_ids = tokens;
    batch.positions = positions;
    batch.seq_offsets = offsets;
    batch.num_seqs = 1u;
    batch.total_tokens = 1u;

    std::int32_t sampled[1] = {-1};
    StepOutput out{};
    out.sampled_tokens_host = sampled;
    require(runner->forward_step(batch, out).ok(), "forward_step");
    require(out.already_sampled && out.num_output_rows == 1u && sampled[0] == 42,
            "forward_step sampled output");

    std::vector<std::uint8_t> blob;
    require(runner->export_slot_state(0u, blob).ok() && !blob.empty(), "export_slot_state");
    require(runner->import_slot_state(1u, blob).ok(), "import_slot_state");
    const auto h1 = pool.slot_handle(1u, 1u);
    require(static_cast<const std::uint8_t*>(h1.device_ptr)[0] == 42u,
            "imported state matches exported state");

    std::int32_t draft_out[2] = {0, 0};
    require(runner->draft_propose(batch, 2u, draft_out).code() == Status::Code::unsupported,
            "default draft_propose unsupported");
    require(runner->verify_batch(batch, nullptr, out).ok(), "default verify_batch delegates");
    require(runner->commit_or_rollback(CommitPlan{}).ok(), "default commit_or_rollback ok");

    require(runner->shutdown().ok(), "runner shutdown");
    require(pool.shutdown().ok(), "pool shutdown");
    require(arena.shutdown().ok(), "arena shutdown");
}

}

extern "C" {
hipError_t hipGetDeviceCount(int* count) { *count = 1; return hipSuccess; }
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_t* props, int) {
    std::strcpy(props->gcnArchName, "gfx1201");
    return hipSuccess;
}
hipError_t hipGetDevice(int* device) { *device = 0; return hipSuccess; }
hipError_t hipSetDevice(int) { return hipSuccess; }
hipError_t hipDeviceGetAttribute(int* out, hipDeviceAttribute_t, int) { *out = 1; return hipSuccess; }
hipError_t hipMalloc(void** ptr, std::size_t bytes) {
    *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (*ptr == MAP_FAILED) return hipErrorOutOfMemory;
    allocations[*ptr] = bytes;
    return hipSuccess;
}
hipError_t hipFree(void* ptr) {
    require(allocations.contains(ptr), "free known allocation");
    munmap(ptr, allocations.at(ptr));
    allocations.erase(ptr);
    return hipSuccess;
}
hipError_t hipMemsetAsync(void* ptr, int value, std::size_t bytes, hipStream_t) {
    std::memset(ptr, value, bytes);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void* dst, const void* src, std::size_t bytes, hipMemcpyKind, hipStream_t) {
    std::memcpy(dst, src, bytes);
    return hipSuccess;
}
}

int main() try {
    unsetenv("SHELF_ARENA_VMM");
    test_registry_and_runner_lifecycle();
    require(allocations.empty(), "all test allocations released");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "test_model_runner_registry_cpu failed: %s\n", error.what());
    return 1;
}
