#pragma once

#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/infrastructure/device_completion.h>
#include <shelf/components/gpu_mcu/infrastructure/fsm_worker.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/infrastructure/retained_packet.h>
#include <shelf/components/gpu_mcu/infrastructure/wall_clock.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace shelf_gpu_mcu_test {

namespace mcu = shelf::runtime::gpu_mcu;

struct ProbeRig {
    mcu::GpuMcuCuPartition partition;
    mcu::GpuMcuAqlQueue queue;
    mcu::GpuMcuAqlCodeObject fsm_code;
    mcu::GpuMcuAqlCodeObject chained_code;
    mcu::GpuMcuAqlCodeObject scalar_writer_code;
    mcu::GpuMcuAqlCodeObject scalar_reader_code;
    mcu::GpuMcuKernargRegion region{};
    mcu::GpuAqlKernelMetadata fsm_meta{};
    mcu::GpuAqlKernelMetadata chained_meta{};
    mcu::GpuAqlKernelMetadata scalar_writer_meta{};
    mcu::GpuAqlKernelMetadata scalar_reader_meta{};

    uint32_t* output = nullptr;
    uint64_t* timestamps = nullptr;
    uint64_t* chain_counter = nullptr;
    mcu::GpuMcuDeviceCompletion* completions = nullptr;
    mcu::McuPlanNode* plan = nullptr;
    mcu::McuKernelVariantDesc* variants = nullptr;
    mcu::GpuMcuRetainedPacket* retained = nullptr;
    mcu::McuKernargSourceDesc* kernarg_sources = nullptr;
    mcu::McuDispatchTiming* timing = nullptr;
    mcu::McuDispatchRecord* records = nullptr;

    mcu::GpuMcuFsm fsm;
    hipStream_t copy_stream = nullptr;
    uint32_t node_cap = 0;
    uint32_t node_count = 0;
    uint32_t variant_cap = 0;
    uint32_t variant_count = 0;
    uint32_t completion_cap = 0;
    uint32_t timing_cap = 0;
    uint32_t record_cap = 0;
    uint32_t kernarg_source_count = 0;

    bool open(int device,
              uint32_t max_nodes,
              uint32_t max_variants,
              uint32_t max_completions,
              uint32_t max_timing = 0u,
              uint32_t max_records = 0u,
              uint32_t queue_size = mcu::kAqlDefaultQueueSize,
              std::size_t min_slot_stride = 0u) {
        node_cap = max_nodes;
        variant_cap = max_variants;
        completion_cap = max_completions;
        timing_cap = max_timing;
        record_cap = max_records;

        auto part = mcu::GpuMcuCuPartition::create(device, 1u);
        if (!part.ok()) {
            std::printf("FAIL: partition create: %s\n", part.status().message().c_str());
            return false;
        }
        partition = part.release();

        if (hipStreamCreateWithFlags(&copy_stream, hipStreamNonBlocking) != hipSuccess) {
            return false;
        }

        auto q = mcu::GpuMcuAqlQueue::create_with_mask(
            device, mcu::AqlQueueOwner::GpuMcu, queue_size,
            partition.hsa_worker_cu_mask_view());
        if (!q.ok()) {
            std::printf("FAIL: aql queue create: %s\n", q.status().message().c_str());
            return false;
        }
        queue = q.release();

        const mcu::GpuMcuWorkerImage img = mcu::gpu_mcu_worker_image();
        auto c0 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, mcu::kGpuMcuFsmWorkerSymbol);
        if (!c0.ok()) {
            std::printf("FAIL: load fsm worker: %s\n", c0.status().message().c_str());
            return false;
        }
        fsm_code = c0.release();
        fsm_meta = fsm_code.metadata();

        auto c1 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, mcu::kGpuMcuChainedWorkerSymbol);
        if (!c1.ok()) {
            std::printf("FAIL: load chained worker: %s\n", c1.status().message().c_str());
            return false;
        }
        chained_code = c1.release();
        chained_meta = chained_code.metadata();

        auto c2 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, mcu::kGpuMcuScalarWriterSymbol);
        if (!c2.ok()) {
            std::printf("FAIL: load scalar writer: %s\n", c2.status().message().c_str());
            return false;
        }
        scalar_writer_code = c2.release();
        scalar_writer_meta = scalar_writer_code.metadata();

        auto c3 = mcu::GpuMcuAqlCodeObject::load_memory(
            queue, img.data, img.bytes, mcu::kGpuMcuScalarReaderSymbol);
        if (!c3.ok()) {
            std::printf("FAIL: load scalar reader: %s\n", c3.status().message().c_str());
            return false;
        }
        scalar_reader_code = c3.release();
        scalar_reader_meta = scalar_reader_code.metadata();

        if (hipMalloc(reinterpret_cast<void**>(&output),
                      static_cast<std::size_t>(max_nodes) * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&timestamps),
                      static_cast<std::size_t>(max_nodes) * 2u * sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&chain_counter), sizeof(uint64_t)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&completions),
                      static_cast<std::size_t>(max_completions) *
                          sizeof(mcu::GpuMcuDeviceCompletion)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&plan),
                      static_cast<std::size_t>(max_nodes) * sizeof(mcu::McuPlanNode)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&variants),
                      static_cast<std::size_t>(max_variants) *
                          sizeof(mcu::McuKernelVariantDesc)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&retained),
                      static_cast<std::size_t>(max_variants) *
                          sizeof(mcu::GpuMcuRetainedPacket)) != hipSuccess) {
            return false;
        }

        if (max_timing != 0u) {
            if (hipMalloc(reinterpret_cast<void**>(&timing),
                          static_cast<std::size_t>(max_timing) *
                              sizeof(mcu::McuDispatchTiming)) != hipSuccess) {
                return false;
            }
            (void)hipMemset(timing, 0,
                            static_cast<std::size_t>(max_timing) *
                                sizeof(mcu::McuDispatchTiming));
        }
        if (max_records != 0u) {
            if (hipMalloc(reinterpret_cast<void**>(&records),
                          static_cast<std::size_t>(max_records) *
                              sizeof(mcu::McuDispatchRecord)) != hipSuccess) {
                return false;
            }
            (void)hipMemset(records, 0,
                            static_cast<std::size_t>(max_records) *
                                sizeof(mcu::McuDispatchRecord));
        }

        (void)hipMemset(output, 0, static_cast<std::size_t>(max_nodes) * sizeof(uint32_t));
        (void)hipMemset(timestamps, 0,
                        static_cast<std::size_t>(max_nodes) * 2u * sizeof(uint64_t));
        (void)hipMemset(chain_counter, 0, sizeof(uint64_t));
        (void)hipMemset(completions, 0,
                        static_cast<std::size_t>(max_completions) *
                            sizeof(mcu::GpuMcuDeviceCompletion));

        std::size_t slot_bytes = std::max(
            mcu::aql_kernarg_slot_stride(fsm_meta.kernarg_segment_size),
            mcu::aql_kernarg_slot_stride(chained_meta.kernarg_segment_size));
        slot_bytes = std::max(
            slot_bytes,
            static_cast<std::size_t>(mcu::kMcuChainRecOffset) + sizeof(mcu::McuChainRec));
        slot_bytes = std::max(slot_bytes, min_slot_stride);

        auto r = queue.allocate_kernarg(slot_bytes, max_nodes);
        if (!r.ok()) {
            std::printf("FAIL: allocate_kernarg: %s\n", r.status().message().c_str());
            return false;
        }
        region = r.release();
        return true;
    }

    bool upload_plan(const std::vector<mcu::McuPlanNode>& nodes,
                     const std::vector<mcu::McuKernelVariantDesc>& vars,
                     const std::vector<mcu::McuKernargSourceDesc>* custom_sources = nullptr) {
        node_count = static_cast<uint32_t>(nodes.size());
        variant_count = static_cast<uint32_t>(vars.size());
        if (node_count > node_cap || variant_count > variant_cap) return false;

        std::vector<mcu::GpuMcuRetainedPacket> host_retained(vars.size());
        for (std::size_t i = 0; i < vars.size(); ++i) {
            host_retained[i] = vars[i].packet;
        }
        if (hipMemcpy(plan, nodes.data(),
                      nodes.size() * sizeof(mcu::McuPlanNode),
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(variants, vars.data(),
                      vars.size() * sizeof(mcu::McuKernelVariantDesc),
                      hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(retained, host_retained.data(),
                      host_retained.size() * sizeof(mcu::GpuMcuRetainedPacket),
                      hipMemcpyHostToDevice) != hipSuccess) {
            return false;
        }

        std::vector<mcu::McuKernargSourceDesc> sources;
        if (custom_sources != nullptr) {
            sources = *custom_sources;
        } else {
            sources.resize(nodes.size());
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                sources[i].flags = mcu::kMcuKernargSourceSupervisorProbe;
                sources[i].explicit_args_bytes =
                    static_cast<uint32_t>(sizeof(mcu::GpuMcuFsmWorkerArgs));
            }
        }
        if (kernarg_sources != nullptr) {
            (void)hipFree(kernarg_sources);
            kernarg_sources = nullptr;
        }
        if (!sources.empty()) {
            const std::size_t bytes = sources.size() * sizeof(mcu::McuKernargSourceDesc);
            if (hipMalloc(reinterpret_cast<void**>(&kernarg_sources), bytes) != hipSuccess) {
                return false;
            }
            if (hipMemcpy(kernarg_sources, sources.data(), bytes,
                          hipMemcpyHostToDevice) != hipSuccess) {
                return false;
            }
        }
        kernarg_source_count = static_cast<uint32_t>(sources.size());
        return true;
    }

    mcu::GpuMcuFsmConfig make_config(const mcu::GpuMcuFsmConfig& overrides) const {
        mcu::GpuMcuFsmConfig c = overrides;
        c.queue = queue.device_queue_view();
        c.plan = plan;
        c.node_count = node_count;
        c.variants = variants;
        c.variant_count = variant_count;
        c.kernarg_sources = kernarg_sources;
        c.kernarg_source_count = kernarg_source_count;
        c.retained = retained;
        c.retained_count = variant_count;
        c.completions = completions;
        c.completion_count = completion_cap;
        c.output_base = reinterpret_cast<uint64_t>(output);
        c.timestamps_base = reinterpret_cast<uint64_t>(timestamps);
        c.kernarg_base = reinterpret_cast<uint64_t>(region.base);
        if (c.kernarg_slot_stride == 0u) {
            c.kernarg_slot_stride = region.slot_stride;
        }
        if (c.kernarg_slot_count == 0u) {
            c.kernarg_slot_count = region.slot_count;
        }
        c.timing = timing_cap != 0u ? timing : nullptr;
        c.timing_count = timing_cap;
        c.debug_records = record_cap != 0u ? records : nullptr;
        c.debug_record_count = record_cap;
        return c;
    }

    bool start_fsm(const mcu::GpuMcuFsmConfig& overrides) {
        auto f = mcu::GpuMcuFsm::create(0, partition.control_stream());
        if (!f.ok()) {
            std::printf("FAIL: fsm create: %s\n", f.status().message().c_str());
            return false;
        }
        fsm = f.release();
        const shelf::Status cfg = fsm.configure(make_config(overrides));
        if (!cfg.ok()) {
            std::printf("FAIL: fsm configure: %s\n", cfg.message().c_str());
            return false;
        }
        const shelf::Status st = fsm.start();
        if (!st.ok()) {
            std::printf("FAIL: fsm start: %s\n", st.message().c_str());
            return false;
        }
        return true;
    }

    bool drain_queue(uint32_t timeout_ms) const {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!mcu::aql_index_reached(queue.host_consumed_index(), queue.host_queued_index())) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        return true;
    }

    bool device_to_host(void* dst, const void* src, std::size_t bytes) const {
        if (bytes == 0u) return true;
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, copy_stream) == hipSuccess &&
               hipStreamSynchronize(copy_stream) == hipSuccess;
    }

    bool host_to_device(void* dst, const void* src, std::size_t bytes) const {
        if (bytes == 0u) return true;
        return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, copy_stream) == hipSuccess &&
               hipStreamSynchronize(copy_stream) == hipSuccess;
    }

    uint64_t read_chain_counter() const {
        uint64_t val = 0;
        (void)device_to_host(&val, chain_counter, sizeof(val));
        return val;
    }

    std::vector<uint32_t> read_outputs(const std::vector<uint32_t>& pcs) const {
        std::vector<uint32_t> all(node_cap, 0u);
        (void)device_to_host(all.data(), output,
                             static_cast<std::size_t>(node_cap) * sizeof(uint32_t));
        std::vector<uint32_t> out;
        out.reserve(pcs.size());
        for (uint32_t pc : pcs) {
            out.push_back(pc < all.size() ? all[pc] : 0u);
        }
        return out;
    }

    std::vector<mcu::McuDispatchRecord> read_records(uint32_t count) const {
        std::vector<mcu::McuDispatchRecord> out(count);
        if (records != nullptr && count != 0u) {
            (void)device_to_host(out.data(), records,
                                 static_cast<std::size_t>(count) * sizeof(mcu::McuDispatchRecord));
        }
        return out;
    }

    bool close() {
        bool ok = true;
        if (fsm.valid()) {
            if (!fsm.shutdown(&queue).ok()) ok = false;
        }
        if (copy_stream != nullptr) {
            if (hipStreamDestroy(copy_stream) != hipSuccess) ok = false;
            copy_stream = nullptr;
        }
        auto free_dev = [](auto*& ptr) {
            if (ptr != nullptr) {
                (void)hipFree(ptr);
                ptr = nullptr;
            }
        };
        free_dev(output);
        free_dev(timestamps);
        free_dev(chain_counter);
        free_dev(completions);
        free_dev(plan);
        free_dev(variants);
        free_dev(retained);
        free_dev(kernarg_sources);
        free_dev(timing);
        free_dev(records);
        if (!scalar_reader_code.shutdown().ok()) ok = false;
        if (!scalar_writer_code.shutdown().ok()) ok = false;
        if (!chained_code.shutdown().ok()) ok = false;
        if (!fsm_code.shutdown().ok()) ok = false;
        if (!queue.shutdown().ok()) ok = false;
        if (!partition.shutdown().ok()) ok = false;
        return ok;
    }

    ~ProbeRig() { (void)close(); }
};

}
