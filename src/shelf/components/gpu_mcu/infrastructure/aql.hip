#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/components/gpu_mcu/infrastructure/aql.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/infrastructure/retained_packet.h>

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/amd_hsa_signal.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace shelf::runtime::gpu_mcu {

namespace {

constexpr uint64_t kAmdQueueWriteIndexOffset = 56;
constexpr uint64_t kAmdQueueReadIndexOffset = 128;

static_assert(offsetof(amd_queue_v2_t, write_dispatch_id) == kAmdQueueWriteIndexOffset);
static_assert(offsetof(amd_queue_v2_t, read_dispatch_id) == kAmdQueueReadIndexOffset);
static_assert(AMD_SIGNAL_KIND_DOORBELL == -1);
static_assert(sizeof(AmdSignalDoorbell) == sizeof(amd_signal_t));
static_assert(offsetof(AmdSignalDoorbell, hardware_doorbell_ptr) ==
              offsetof(amd_signal_t, hardware_doorbell_ptr));
static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);
static_assert(offsetof(hsa_queue_t, base_address) == 8);
static_assert(offsetof(hsa_queue_t, doorbell_signal) == 16);
static_assert(offsetof(hsa_queue_t, size) == 24);

static_assert(offsetof(hsa_kernel_dispatch_packet_t, full_header) == kAqlDw0Offset);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_x) == kAqlOffWgX);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_y) == kAqlOffWgY);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, workgroup_size_z) == kAqlOffWgZ);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, grid_size_x) == kAqlOffGridX);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, grid_size_y) == kAqlOffGridY);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, grid_size_z) == kAqlOffGridZ);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, private_segment_size) ==
              kAqlOffPrivateSegment);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, group_segment_size) ==
              kAqlOffGroupSegment);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, kernel_object) == kAqlOffKernelObject);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, kernarg_address) ==
              kAqlOffKernargAddress);
static_assert(offsetof(hsa_kernel_dispatch_packet_t, completion_signal) ==
              kAqlOffCompletionSignal);
static_assert(sizeof(hsa_kernel_dispatch_packet_t) == kAqlPacketBytes);

Status hsa_status_error(hsa_status_t s, const char* what) {
    if (s == HSA_STATUS_SUCCESS) return Status::make_ok();
    const char* name = nullptr;
    (void)hsa_status_string(s, &name);
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s failed: %s", what,
                  name != nullptr ? name : "unknown hsa error");
    return Status::invalid_state(buf, __FILE__, __LINE__);
}

uint32_t parse_bdfid(const std::string& pci) {
    unsigned domain = 0;
    unsigned bus = 0;
    unsigned dev = 0;
    unsigned func = 0;
    if (std::sscanf(pci.c_str(), "%x:%x:%x.%x", &domain, &bus, &dev, &func) != 4) {
        return 0;
    }
    return (domain << 16) | (bus << 8) | (dev << 3) | func;
}

struct AgentMatch {
    hsa_agent_t agent{};
    char name[128] = {};
    bool found = false;
    int hip_device = 0;
};

hsa_status_t agent_match_cb(hsa_agent_t agent, void* data) {
    auto* match = static_cast<AgentMatch*>(data);
    hsa_device_type_t dev = HSA_DEVICE_TYPE_CPU;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev) != HSA_STATUS_SUCCESS ||
        dev != HSA_DEVICE_TYPE_GPU) {
        return HSA_STATUS_SUCCESS;
    }
    uint32_t features = 0;
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_FEATURE, &features) !=
            HSA_STATUS_SUCCESS ||
        (features & HSA_AGENT_FEATURE_KERNEL_DISPATCH) == 0) {
        return HSA_STATUS_SUCCESS;
    }
    char name[128] = {};
    if (hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    const char* gfx = std::strstr(name, "gfx");
    if (gfx == nullptr || !::shelf::gpu::is_rdna4_arch_name(gfx)) {
        return HSA_STATUS_SUCCESS;
    }
    uint32_t bdfid = 0;
    if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID),
                           &bdfid) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    char pci[64] = {};
    if (hipDeviceGetPCIBusId(pci, sizeof(pci), match->hip_device) != hipSuccess) {
        return HSA_STATUS_SUCCESS;
    }
    const uint32_t hip_bdf = parse_bdfid(pci);
    if (hip_bdf == 0 || bdfid != hip_bdf) {
        return HSA_STATUS_SUCCESS;
    }
    match->agent = agent;
    match->found = true;
    std::strncpy(match->name, name, sizeof(match->name) - 1);
    return HSA_STATUS_INFO_BREAK;
}

hsa_status_t kernarg_region_cb(hsa_region_t region, void* data) {
    auto* out = static_cast<hsa_region_t*>(data);
    hsa_region_segment_t segment = HSA_REGION_SEGMENT_GLOBAL;
    if (hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment) !=
            HSA_STATUS_SUCCESS ||
        segment != HSA_REGION_SEGMENT_GLOBAL) {
        return HSA_STATUS_SUCCESS;
    }
    uint32_t flags = 0;
    if (hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags) !=
        HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    bool alloc_allowed = false;
    if (hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED,
                            &alloc_allowed) != HSA_STATUS_SUCCESS ||
        !alloc_allowed) {
        return HSA_STATUS_SUCCESS;
    }
    if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) != 0) {
        *out = region;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

void extract_arch_name(const char* agent_name, char* out, size_t out_size) {
    const char* gfx = std::strstr(agent_name, "gfx");
    std::snprintf(out, out_size, "%s", gfx != nullptr ? gfx : "unknown");
}

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    if (alignment <= 1) return value;
    return (value + alignment - 1) / alignment * alignment;
}

}

Status validate_aql_kernarg_buffer(
    const GpuAqlKernelMetadata& meta,
    const void* kernarg_ptr,
    std::size_t kernarg_buffer_bytes,
    std::size_t explicit_args_bytes,
    AqlHiddenArgsPolicy hidden_policy,
    bool chained_kernel) noexcept {
    if (meta.kernel_object == 0u) {
        return Status::invalid_argument("AQL kernel_object is zero", __FILE__, __LINE__);
    }
    static_assert(kAqlChainedKernargMinBytes == kMcuChainRecOffset + sizeof(McuChainRec));
    if (hidden_policy > AqlHiddenArgsPolicy::Required ||
        (reinterpret_cast<uintptr_t>(kernarg_ptr) % alignof(uint32_t)) != 0u ||
        (chained_kernel && meta.kernarg_segment_size > kMcuChainRecOffset)) {
        return Status::invalid_argument("invalid AQL kernarg layout", __FILE__, __LINE__);
    }
    const std::size_t required = aql_required_kernarg_bytes(meta, chained_kernel);
    if (required > 0u && kernarg_ptr == nullptr) {
        return Status::invalid_argument("AQL kernarg buffer is null", __FILE__, __LINE__);
    }
    if (explicit_args_bytes > static_cast<std::size_t>(meta.kernarg_segment_size)) {
        return Status::invalid_argument(
            "AQL explicit args exceed kernel kernarg_segment_size", __FILE__, __LINE__);
    }
    if (hidden_policy == AqlHiddenArgsPolicy::Required &&
        !aql_hidden_args_fits(explicit_args_bytes, meta.kernarg_segment_size)) {
        return Status::invalid_argument(
            "AQL kernel kernarg_segment_size too small for required hidden args",
            __FILE__, __LINE__);
    }
    if (kernarg_buffer_bytes < required) {
        char buf[192];
        std::snprintf(
            buf, sizeof(buf),
            "AQL kernarg buffer too small: provided=%zu required=%zu (kernarg_segment_size=%u chained=%u)",
            kernarg_buffer_bytes, required, meta.kernarg_segment_size,
            chained_kernel ? 1u : 0u);
        return Status::invalid_argument(buf, __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<GpuAqlPacketTemplate> prepare_and_build_aql_packet(
    const GpuAqlKernelMetadata& meta,
    const GpuAqlDispatchDesc& desc,
    const AqlMemoryPolicy& policy,
    std::size_t kernarg_buffer_bytes,
    std::size_t explicit_args_bytes,
    AqlHiddenArgsPolicy hidden_policy,
    bool chained_kernel) {
    if (desc.workgroup_size_x == 0u || desc.workgroup_size_y == 0u || desc.workgroup_size_z == 0u ||
        desc.global_work_items_x == 0u || desc.global_work_items_y == 0u ||
        desc.global_work_items_z == 0u) {
        return Status::invalid_argument(
            "AQL dispatch grid and workgroup sizes must be nonzero", __FILE__, __LINE__);
    }
    if (desc.kernel_object != 0u && desc.kernel_object != meta.kernel_object) {
        return Status::invalid_argument(
            "AQL dispatch kernel_object does not match code object metadata", __FILE__, __LINE__);
    }
    if (const Status st = validate_aql_kernarg_buffer(
            meta, desc.kernarg_address, kernarg_buffer_bytes, explicit_args_bytes,
            hidden_policy, chained_kernel);
        !st.ok()) {
        return st;
    }
    GpuAqlDispatchDesc resolved = desc;
    if (resolved.kernel_object == 0u) resolved.kernel_object = meta.kernel_object;
    if (resolved.private_segment_size < meta.private_segment_size) {
        resolved.private_segment_size = meta.private_segment_size;
    }
    if (resolved.group_segment_size < meta.static_group_segment_size) {
        resolved.group_segment_size = meta.static_group_segment_size;
    }
    if (resolved.kernarg_address != nullptr && hidden_policy != AqlHiddenArgsPolicy::None) {
        const bool wrote = build_aql_hidden_args(
            resolved.kernarg_address, explicit_args_bytes, meta.kernarg_segment_size,
            hidden_policy, resolved);
        if (hidden_policy == AqlHiddenArgsPolicy::Required && !wrote) {
            return Status::invalid_argument(
                "failed to populate required AQL hidden args", __FILE__, __LINE__);
        }
    }
    return build_aql_packet_template(resolved, policy);
}

GpuMcuStreamWait::GpuMcuStreamWait() noexcept {
    static constexpr GpuMcuStreamWaitOps kDefaultOps{
        [](void*, hipEvent_t* out_event) noexcept -> hipError_t {
            return hipEventCreateWithFlags(out_event, hipEventDisableTiming);
        },
        [](void*, hipEvent_t event, hipStream_t s) noexcept -> hipError_t {
            return hipEventRecord(event, s);
        },
        [](void*, hipEvent_t event) noexcept -> hipError_t {
            return hipEventQuery(event);
        },
        [](void*, hipEvent_t event) noexcept -> hipError_t {
            return hipEventDestroy(event);
        },
        nullptr,
    };
    ops_ = kDefaultOps;
}

Status GpuMcuStreamWait::reset() noexcept {
    if (!event_) return Status::make_ok();
    const auto rc = ops_.destroy_event(ops_.user_data, std::exchange(event_, nullptr));
    if (rc != hipSuccess) {
        return Status::hip_error("hipEventDestroy(mcu stream wait)",
                                 hipGetErrorString(rc), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status GpuMcuStreamWait::wait(hipStream_t stream, uint32_t timeout_ms) noexcept {
    if (poisoned_) {
        return Status::invalid_state("GPU-MCU stream completion unknown", __FILE__, __LINE__);
    }
    if (!ops_.create_event || !ops_.record_event || !ops_.query_event || !ops_.destroy_event) {
        return Status::invalid_argument("invalid GPU-MCU stream wait ops", __FILE__, __LINE__);
    }
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    if (!event_) {
        hipEvent_t event = nullptr;
        const auto rc = ops_.create_event(ops_.user_data, &event);
        if (rc != hipSuccess || !event) {
            return Status::hip_error("hipEventCreateWithFlags(mcu stream wait)",
                                     hipGetErrorString(rc), __FILE__, __LINE__);
        }
        event_ = event;
    }
    const auto rc = ops_.record_event(ops_.user_data, event_, stream);
    if (rc != hipSuccess) {
        (void)reset();
        return Status::hip_error("hipEventRecord(mcu stream wait)",
                                 hipGetErrorString(rc), __FILE__, __LINE__);
    }
    const auto spin_end = Clock::now() + std::chrono::microseconds(400);
    auto delay = std::chrono::microseconds(2);
    for (;;) {
        const auto qe = ops_.query_event(ops_.user_data, event_);
        if (qe == hipSuccess) return Status::make_ok();
        const auto now = Clock::now();
        if (qe != hipErrorNotReady || now >= deadline) {
            event_ = nullptr;
            poisoned_ = true;
            if (qe != hipErrorNotReady) {
                return Status::hip_error("hipEventQuery(mcu stream wait)",
                                         hipGetErrorString(qe), __FILE__, __LINE__);
            }
            return Status::invalid_state("GPU-MCU stream wait timed out", __FILE__, __LINE__);
        }
        if (now >= spin_end) {
            std::this_thread::sleep_until(std::min(deadline, now + delay));
            delay = std::min(delay * 2, std::chrono::microseconds(50));
        }
    }
}

Status gpu_mcu_wait_stream_bounded_with_ops(
    hipStream_t stream, uint32_t timeout_ms, const GpuMcuStreamWaitOps& ops) noexcept {
    GpuMcuStreamWait waiter(ops);
    const Status st = waiter.wait(stream, timeout_ms);
    return st.ok() ? waiter.reset() : st;
}

Status gpu_mcu_wait_stream_bounded(hipStream_t stream, uint32_t timeout_ms) noexcept {
    GpuMcuStreamWait waiter;
    const Status st = waiter.wait(stream, timeout_ms);
    return st.ok() ? waiter.reset() : st;
}

GpuAqlPacketTemplate build_aql_packet_template(
    const GpuAqlDispatchDesc& desc,
    const AqlMemoryPolicy& policy) {
    GpuAqlPacketTemplate out{};
    auto* raw = reinterpret_cast<unsigned char*>(out.bytes);
    const uint32_t invalid_dw0 = kAqlInvalidDw0;
    std::memcpy(raw + kAqlDw0Offset, &invalid_dw0, sizeof(invalid_dw0));
    std::memcpy(raw + kAqlOffWgX, &desc.workgroup_size_x, sizeof(desc.workgroup_size_x));
    std::memcpy(raw + kAqlOffWgY, &desc.workgroup_size_y, sizeof(desc.workgroup_size_y));
    std::memcpy(raw + kAqlOffWgZ, &desc.workgroup_size_z, sizeof(desc.workgroup_size_z));
    std::memcpy(raw + kAqlOffGridX, &desc.global_work_items_x,
                sizeof(desc.global_work_items_x));
    std::memcpy(raw + kAqlOffGridY, &desc.global_work_items_y,
                sizeof(desc.global_work_items_y));
    std::memcpy(raw + kAqlOffGridZ, &desc.global_work_items_z,
                sizeof(desc.global_work_items_z));
    std::memcpy(raw + kAqlOffPrivateSegment, &desc.private_segment_size,
                sizeof(desc.private_segment_size));
    std::memcpy(raw + kAqlOffGroupSegment, &desc.group_segment_size,
                sizeof(desc.group_segment_size));
    std::memcpy(raw + kAqlOffKernelObject, &desc.kernel_object, sizeof(desc.kernel_object));
    std::memcpy(raw + kAqlOffKernargAddress, &desc.kernarg_address,
                sizeof(desc.kernarg_address));
    std::memcpy(raw + kAqlOffCompletionSignal, &desc.completion_signal,
                sizeof(desc.completion_signal));
    const uint64_t reserved1 = 0;
    std::memcpy(raw + kAqlOffReserved1, &reserved1, sizeof(reserved1));
    out.publish_dw0 =
        make_kernel_dispatch_dw0(policy.acquire_scope, policy.release_scope,
                                 aql_dispatch_dimensions(
                                     desc.global_work_items_y,
                                     desc.global_work_items_z));
    return out;
}

GpuMcuRetainedPacket make_retained_packet(const GpuAqlPacketTemplate& templ) {
    const AqlPacketBodyBundle body = make_body_bundle(templ.bytes);
    GpuMcuRetainedPacket out{};
    out.publish_dw0 = templ.publish_dw0;
    out.at4 = body.at4;
    out.at8 = body.at8;
    out.at16 = body.at16;
    out.at32 = body.at32;
    out.at48 = body.at48;
    return out;
}

AqlPacketBodyBundle make_body_bundle(const std::byte image[kAqlPacketBytes]) {
    AqlPacketBodyBundle b{};
    std::memcpy(&b.at4, image + kAqlOffWgX, sizeof(b.at4));
    std::memcpy(&b.at8, image + 8, sizeof(b.at8));
    std::memcpy(&b.at16, image + 16, sizeof(b.at16));
    std::memcpy(&b.at32, image + 32, sizeof(b.at32));
    std::memcpy(&b.at48, image + 48, sizeof(b.at48));
    return b;
}

const char* gpu_mcu_aql_status_name(uint32_t status) {
    switch (status) {
        case 0: return "COMPLETE";
        case 1: return "INVALID_PARAMS";
        case 2: return "RESERVE_TIMEOUT";
        default: return "UNKNOWN";
    }
}

bool aql_cu_mask_is_wgp_paired(const uint32_t* words, uint32_t cu_count) noexcept {
    if (words == nullptr || cu_count == 0u || (cu_count & 1u) != 0u) {
        return false;
    }
    const auto enabled = [&](uint32_t index) {
        return (words[index / 32u] & (1u << (index % 32u))) != 0u;
    };
    for (uint32_t cu = 0; cu < cu_count; cu += 2u) {
        if (enabled(cu) != enabled(cu + 1u)) {
            return false;
        }
    }
    return true;
}

Result<uint32_t> gpu_mcu_hsa_compute_unit_count(int device) {
    int hip_device = device;
    if (hip_device < 0 && hipGetDevice(&hip_device) != hipSuccess) {
        return Status::invalid_state("hipGetDevice failed", __FILE__, __LINE__);
    }
    if (hsa_init() != HSA_STATUS_SUCCESS) {
        return Status::invalid_state("hsa_init failed", __FILE__, __LINE__);
    }
    AgentMatch match{};
    match.hip_device = hip_device;
    const hsa_status_t it = hsa_iterate_agents(agent_match_cb, &match);
    if (it != HSA_STATUS_SUCCESS && it != HSA_STATUS_INFO_BREAK) {
        return Status::invalid_state("hsa_iterate_agents failed", __FILE__, __LINE__);
    }
    if (!match.found) {
        return Status::invalid_state("no RDNA4 HSA agent matching the HIP device",
                                     __FILE__, __LINE__);
    }
    uint32_t cu_count = 0;
    const hsa_status_t st = hsa_agent_get_info(
        match.agent,
        static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
        &cu_count);
    if (st != HSA_STATUS_SUCCESS) {
        return Status::invalid_state("hsa_agent_get_info(COMPUTE_UNIT_COUNT) failed",
                                     __FILE__, __LINE__);
    }
    return cu_count;
}

struct GpuMcuAqlQueue::Internal {
    hsa_agent_t agent{};
    hsa_region_t kernarg_region{};
    hsa_queue_t* queue = nullptr;
    char arch_name[32] = {};
    DeviceAqlQueueView view{};
    std::mutex host_submit_mutex;
    hsa_signal_t pending_drain{};
    bool created = false;
    AqlQueuePriority priority = AqlQueuePriority::Normal;
    bool priority_applied = false;
    std::vector<uint32_t> requested_mask;
    uint32_t mask_bit_count = 0;
    std::vector<GpuMcuKernargRegion> kernarg_allocations;

    Status shutdown_noexcept() noexcept {
        Status first_error = Status::make_ok();
        auto note = [&](Status s) {
            if (!s.ok() && first_error.ok()) first_error = s;
        };
        if (queue) {
            note(hsa_status_error(hsa_queue_destroy(queue), "hsa_queue_destroy"));
            queue = nullptr;
        }
        // キュー破棄後に、停止・退役の待機中に残ったシグナルを回収する。
        if (first_error.ok() && pending_drain.handle != 0u) {
            note(hsa_status_error(hsa_signal_destroy(pending_drain), "hsa_signal_destroy(shutdown)"));
            pending_drain = {};
        }
        for (auto& alloc : kernarg_allocations) {
            if (alloc.base) {
                note(hsa_status_error(hsa_memory_free(alloc.base), "hsa_memory_free"));
                alloc.base = nullptr;
            }
        }
        kernarg_allocations.clear();
        created = false;
        return first_error;
    }
};

GpuMcuAqlQueue::GpuMcuAqlQueue(GpuMcuAqlQueue&& other) noexcept {
    move_from(std::move(other));
}

GpuMcuAqlQueue& GpuMcuAqlQueue::operator=(GpuMcuAqlQueue&& other) noexcept {
    if (this != &other) {
        (void)shutdown();
        move_from(std::move(other));
    }
    return *this;
}

void GpuMcuAqlQueue::move_from(GpuMcuAqlQueue&& other) noexcept {
    impl_ = other.impl_;
    other.impl_ = nullptr;
}

GpuMcuAqlQueue::~GpuMcuAqlQueue() noexcept {
    if (impl_) {
        (void)impl_->shutdown_noexcept();
        delete impl_;
        impl_ = nullptr;
    }
}

bool GpuMcuAqlQueue::valid() const noexcept {
    return impl_ != nullptr && impl_->created;
}

const DeviceAqlQueueView& GpuMcuAqlQueue::device_queue_view() const noexcept {
    static const DeviceAqlQueueView empty{};
    if (!valid()) return empty;
    return impl_->view;
}

const char* GpuMcuAqlQueue::arch_name() const noexcept {
    if (!valid()) return "none";
    return impl_->arch_name;
}

uint32_t GpuMcuAqlQueue::size() const noexcept {
    if (!valid()) return 0;
    return impl_->view.size;
}

AqlQueueOwner GpuMcuAqlQueue::owner() const noexcept {
    if (!valid()) return AqlQueueOwner::Host;
    return impl_->view.owner;
}

AqlQueuePriority GpuMcuAqlQueue::priority() const noexcept {
    if (!valid()) return AqlQueuePriority::Normal;
    return impl_->priority;
}

bool GpuMcuAqlQueue::priority_applied() const noexcept {
    if (!valid()) return false;
    return impl_->priority_applied;
}

uint64_t GpuMcuAqlQueue::hsa_agent_handle() const noexcept {
    if (!valid()) return 0;
    return impl_->agent.handle;
}

Result<std::vector<uint32_t>> GpuMcuAqlQueue::requested_mask() const {
    if (!valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    return impl_->requested_mask;
}

Result<std::vector<uint32_t>> GpuMcuAqlQueue::readback_mask() const {
    if (!valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    if (impl_->mask_bit_count == 0u) {
        return std::vector<uint32_t>{};
    }
    std::vector<uint32_t> actual(impl_->mask_bit_count / 32u, 0u);
    if (const Status s = hsa_status_error(
            hsa_amd_queue_cu_get_mask(impl_->queue, impl_->mask_bit_count, actual.data()),
            "hsa_amd_queue_cu_get_mask"); !s.ok()) {
        return s;
    }
    return actual;
}

Result<std::size_t> GpuMcuAqlQueue::kernarg_granule() const {
    if (!valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    std::size_t granule = 0;
    if (const Status st = hsa_status_error(
            hsa_region_get_info(impl_->kernarg_region,
                                HSA_REGION_INFO_RUNTIME_ALLOC_GRANULE, &granule),
            "hsa_region_get_info(granule)"); !st.ok()) {
        return st;
    }
    return granule;
}

Result<GpuMcuKernargRegion> GpuMcuAqlQueue::allocate_kernarg(
    std::size_t slot_bytes,
    uint32_t slot_count) {
    if (!valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    if (slot_bytes == 0 || slot_count == 0) {
        return Status::invalid_argument("kernarg slot size and count must be nonzero",
                                        __FILE__, __LINE__);
    }
    auto granule_res = kernarg_granule();
    if (!granule_res.ok()) {
        return granule_res.status();
    }
    const std::size_t granule = granule_res.value();
    const std::size_t alignment = std::max<std::size_t>(granule, 16u);
    if (slot_bytes > SIZE_MAX - 15u ||
        align_up(slot_bytes, 16) > (SIZE_MAX - (alignment - 1u)) / slot_count) {
        return Status::invalid_argument("kernarg allocation size overflow", __FILE__, __LINE__);
    }
    const std::size_t stride = align_up(slot_bytes, 16);
    const std::size_t raw = stride * static_cast<std::size_t>(slot_count);
    const std::size_t actual = align_up(raw, granule > 16 ? granule : 16);

    void* ptr = nullptr;
    if (const Status st = hsa_status_error(
            hsa_memory_allocate(impl_->kernarg_region, actual, &ptr),
            "hsa_memory_allocate"); !st.ok()) {
        return st;
    }
    std::memset(ptr, 0, actual);

    GpuMcuKernargRegion region{};
    region.base = static_cast<unsigned char*>(ptr);
    region.requested_slot_bytes = slot_bytes;
    region.granule = granule;
    region.actual_size = actual;
    region.slot_stride = stride;
    region.slot_count = slot_count;
    impl_->kernarg_allocations.push_back(region);
    return region;
}

Result<GpuMcuKernargRegion> GpuMcuAqlQueue::allocate_log_region(
    std::size_t bytes) {
    if (bytes == 0) {
        return Status::invalid_argument("log region size must be nonzero",
                                        __FILE__, __LINE__);
    }
    return allocate_kernarg(bytes, 1u);
}

Status GpuMcuAqlQueue::submit_host_checked(
    const GpuAqlKernelMetadata& meta,
    const GpuAqlDispatchDesc& desc,
    const AqlMemoryPolicy& policy,
    std::size_t kernarg_buffer_bytes,
    std::size_t explicit_args_bytes,
    AqlHiddenArgsPolicy hidden_policy,
    bool chained_kernel) {
    if (!valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    std::size_t effective_bytes = kernarg_buffer_bytes;
    if (desc.kernarg_address != nullptr) {
        effective_bytes = 0u;
        for (const auto& alloc : impl_->kernarg_allocations) {
            const auto remaining = alloc.remaining_slot_bytes(desc.kernarg_address);
            if (remaining != 0u) {
                effective_bytes = std::min(kernarg_buffer_bytes, remaining);
                break;
            }
        }
        if (!effective_bytes) {
            return Status::invalid_argument("AQL kernarg outside queue slots", __FILE__, __LINE__);
        }
    }
    auto pkt_res = prepare_and_build_aql_packet(
        meta, desc, policy, effective_bytes, explicit_args_bytes, hidden_policy, chained_kernel);
    if (!pkt_res.ok()) {
        return pkt_res.status();
    }
    const GpuAqlPacketTemplate pkt = pkt_res.value();
    return submit_host(&pkt, 1u);
}

Status GpuMcuAqlQueue::submit_host(
    const GpuAqlPacketTemplate* packets,
    uint32_t count) {
    if (!valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    if (packets == nullptr || count == 0 || count > impl_->view.size) {
        return Status::invalid_argument("invalid host submit batch", __FILE__, __LINE__);
    }
    const std::lock_guard lock(impl_->host_submit_mutex);
    uint32_t spins = 0;
    while (!aql_has_packet_space(host_queued_index(), host_consumed_index(), count, impl_->view.size)) {
        if (++spins >= 50000000u) {
            return Status::invalid_state("host submit queue full", __FILE__, __LINE__);
        }
        __builtin_ia32_pause();
    }
    const uint64_t base = hsa_queue_add_write_index_scacq_screl(impl_->queue, count);
    auto* ring = static_cast<unsigned char*>(impl_->queue->base_address);
    for (uint32_t i = 0; i < count; ++i) {
        unsigned char* pkt =
            ring + aql_ring_slot_index(base + i, impl_->view.size) * kAqlPacketBytes;
        std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(pkt + kAqlDw0Offset))
            .store(kAqlInvalidDw0, std::memory_order_relaxed);
        std::memcpy(pkt + 4, packets[i].bytes + 4, kAqlBodyBytes);
    }
    std::atomic_thread_fence(std::memory_order_release);
    for (uint32_t i = 0; i < count; ++i) {
        unsigned char* pkt =
            ring + aql_ring_slot_index(base + i, impl_->view.size) * kAqlPacketBytes;
        std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(pkt + kAqlDw0Offset))
            .store(packets[i].publish_dw0, std::memory_order_release);
    }
    std::atomic_thread_fence(std::memory_order_release);
    hsa_signal_store_screlease(impl_->queue->doorbell_signal, base + count - 1u);
    return Status::make_ok();
}

Status GpuMcuAqlQueue::drain_after_producer_stop(uint32_t timeout_ms) noexcept {
    if (!valid()) return Status::make_ok();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    auto& signal = impl_->pending_drain;
    if (signal.handle == 0u) {
        const uint64_t write = host_queued_index();
        while (!aql_has_packet_space(write, host_consumed_index(), 1u, impl_->view.size)) {
            if (std::chrono::steady_clock::now() >= deadline) {
                return Status::invalid_state("AQL drain queue full", __FILE__, __LINE__);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        const auto created = hsa_signal_create(1, 0, nullptr, &signal);
        if (created != HSA_STATUS_SUCCESS) return hsa_status_error(created, "hsa_signal_create(drain)");
        GpuAqlPacketTemplate packet{};
        static_assert(offsetof(hsa_barrier_and_packet_t, completion_signal) == kAqlOffCompletionSignal);
        packet.publish_dw0 = static_cast<uint32_t>(HSA_PACKET_TYPE_BARRIER_AND) |
            (1u << kAqlDw0BarrierBit) |
            (static_cast<uint32_t>(AqlFenceScope::System) << kAqlDw0AcquireBit) |
            (static_cast<uint32_t>(AqlFenceScope::System) << kAqlDw0ReleaseBit);
        std::memcpy(packet.bytes + kAqlOffCompletionSignal, &signal, sizeof(signal));
        if (const auto st = submit_host(&packet, 1u); !st.ok()) {
            (void)hsa_signal_destroy(std::exchange(signal, hsa_signal_t{}));
            return st;
        }
    }
    const uint64_t drain_target = host_queued_index();
    const auto spin_end = std::chrono::steady_clock::now() + std::chrono::microseconds(50);
    while (hsa_signal_load_scacquire(signal) != 0) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::invalid_state("AQL worker completion unconfirmed", __FILE__, __LINE__);
        }
        if (std::chrono::steady_clock::now() >= spin_end) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    while (!aql_index_reached(host_consumed_index(), drain_target)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return Status::invalid_state("AQL ring slot retirement unconfirmed", __FILE__, __LINE__);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    const auto destroyed = hsa_signal_destroy(signal);
    if (destroyed == HSA_STATUS_SUCCESS) signal = {};
    return hsa_status_error(destroyed, "hsa_signal_destroy(drain)");
}

Result<uint64_t> GpuMcuAqlQueue::create_drain_signal() noexcept {
    if (!valid()) return uint64_t{0u};
    // 制御 CTA の停止待ちでもタイムアウトするため、発行前からキューが所有する。
    auto& signal = impl_->pending_drain;
    if (signal.handle != 0u) {
        return Status::invalid_state("AQL drain already pending", __FILE__, __LINE__);
    }
    const auto created = hsa_signal_create(1, 0, nullptr, &signal);
    if (created != HSA_STATUS_SUCCESS) {
        return hsa_status_error(created, "hsa_signal_create(gpu_drain)");
    }
    return signal.handle;
}

Status GpuMcuAqlQueue::wait_gpu_drain_signal(
    uint64_t signal_handle,
    uint64_t drain_target,
    uint32_t timeout_ms) noexcept {
    if (!valid() || signal_handle == 0u || impl_->pending_drain.handle != signal_handle) {
        return Status::invalid_state("unknown AQL drain signal", __FILE__, __LINE__);
    }
    if (host_queued_index() != drain_target) {
        return Status::invalid_state("AQL drain target mismatch", __FILE__, __LINE__);
    }
    // 生産側の停止を確認済み。既存のシグナルを待ち、バリアを二重発行しない。
    return drain_after_producer_stop(timeout_ms);
}

Status GpuMcuAqlQueue::destroy_drain_signal(uint64_t signal_handle) noexcept {
    if (!valid() || signal_handle == 0u || impl_->pending_drain.handle != signal_handle) {
        return Status::invalid_state("unknown AQL drain signal", __FILE__, __LINE__);
    }
    auto& signal = impl_->pending_drain;
    const auto destroyed = hsa_signal_destroy(signal);
    if (destroyed == HSA_STATUS_SUCCESS) signal = {};
    return hsa_status_error(destroyed, "hsa_signal_destroy(unsubmitted)");
}

bool GpuMcuAqlQueue::ring_host_doorbell_if_pending(uint64_t expected_doorbell) noexcept {
    if (!valid()) return false;
    const uint64_t read = host_consumed_index();
    const uint64_t write = host_queued_index();
    uint64_t doorbell = 0u;
    if (!aql_pending_doorbell_value(read, write, &doorbell) || doorbell != expected_doorbell) {
        return false;
    }
    hsa_signal_store_screlease(impl_->queue->doorbell_signal, static_cast<hsa_signal_value_t>(doorbell));
    return true;
}

uint64_t GpuMcuAqlQueue::host_queued_index() const noexcept {
    if (!valid()) return 0;
    return hsa_queue_load_write_index_scacquire(impl_->queue);
}

uint64_t GpuMcuAqlQueue::host_consumed_index() const noexcept {
    if (!valid()) return 0;
    return hsa_queue_load_read_index_scacquire(impl_->queue);
}

Status GpuMcuAqlQueue::shutdown() noexcept {
    if (!impl_) return Status::make_ok();
    auto* impl = impl_;
    impl_ = nullptr;
    const Status st = impl->shutdown_noexcept();
    delete impl;
    return st;
}

Result<GpuMcuAqlQueue> GpuMcuAqlQueue::create(
    int device,
    AqlQueueOwner owner,
    uint32_t size,
    AqlQueuePriority priority) {
    return create_impl(device, owner, size, AqlCuMaskView{}, priority);
}

Result<GpuMcuAqlQueue> GpuMcuAqlQueue::create_with_mask(
    int device,
    AqlQueueOwner owner,
    uint32_t size,
    AqlCuMaskView mask,
    AqlQueuePriority priority) {
    return create_impl(device, owner, size, mask, priority);
}

Result<GpuMcuAqlQueue> GpuMcuAqlQueue::create_impl(
    int device,
    AqlQueueOwner owner,
    uint32_t size,
    AqlCuMaskView mask,
    AqlQueuePriority priority) {
    int hip_device = device;
    if (hip_device < 0 && hipGetDevice(&hip_device) != hipSuccess) {
        return Status::invalid_state("hipGetDevice failed", __FILE__, __LINE__);
    }

    auto* impl = new Internal();
    if (hsa_init() != HSA_STATUS_SUCCESS) {
        delete impl;
        return Status::invalid_state("hsa_init failed", __FILE__, __LINE__);
    }
    auto fail = [&](const std::string& msg) -> Result<GpuMcuAqlQueue> {
        (void)impl->shutdown_noexcept();
        delete impl;
        return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
    };

    AgentMatch match{};
    match.hip_device = hip_device;
    const hsa_status_t it = hsa_iterate_agents(agent_match_cb, &match);
    if (it != HSA_STATUS_SUCCESS && it != HSA_STATUS_INFO_BREAK) {
        return fail("hsa_iterate_agents failed");
    }
    if (!match.found) {
        return fail("no RDNA4 HSA agent matching the HIP device PCI BDF");
    }
    impl->agent = match.agent;
    extract_arch_name(match.name, impl->arch_name, sizeof(impl->arch_name));

    hsa_region_t kernarg_region{};
    const hsa_status_t rit = hsa_agent_iterate_regions(
        impl->agent, kernarg_region_cb, &kernarg_region);
    if (rit != HSA_STATUS_SUCCESS && rit != HSA_STATUS_INFO_BREAK) {
        return fail("hsa_agent_iterate_regions failed");
    }
    if (!kernarg_region.handle) {
        return fail("no kernarg region on RDNA4 agent");
    }
    impl->kernarg_region = kernarg_region;

    if (hsa_queue_create(
            impl->agent, size, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr,
            UINT32_MAX, UINT32_MAX, &impl->queue) != HSA_STATUS_SUCCESS) {
        return fail("hsa_queue_create failed");
    }

    impl->priority = priority;
    impl->priority_applied = false;
    if (priority != AqlQueuePriority::Normal) {
        const hsa_amd_queue_priority_t hsa_prio =
            priority == AqlQueuePriority::High
                ? HSA_AMD_QUEUE_PRIORITY_HIGH
                : HSA_AMD_QUEUE_PRIORITY_LOW;
        const hsa_status_t prio_st =
            hsa_amd_queue_set_priority(impl->queue, hsa_prio);
        if (prio_st == HSA_STATUS_SUCCESS) {
            impl->priority_applied = true;
        }
    }

    if (mask.words != nullptr && mask.bit_count != 0u) {
        if ((mask.bit_count & 31u) != 0u) {
            return fail("AQL mask bit count must be a multiple of 32");
        }
        if (!aql_cu_mask_is_wgp_paired(mask.words, mask.bit_count)) {
            return fail("AQL CU mask violates WGP pairwise enable");
        }
        const hsa_status_t set_st = hsa_amd_queue_cu_set_mask(
            impl->queue, mask.bit_count, mask.words);
        if (set_st == static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED)) {
            return fail("hsa_amd_queue_cu_set_mask reduced");
        }
        if (set_st != HSA_STATUS_SUCCESS) {
            const char* name = nullptr;
            (void)hsa_status_string(set_st, &name);
            return fail(std::string("hsa_amd_queue_cu_set_mask failed: ") +
                        (name != nullptr ? name : "unknown"));
        }
        impl->requested_mask.assign(mask.words, mask.words + mask.bit_count / 32u);
        impl->mask_bit_count = mask.bit_count;
    }

    impl->view.queue_ptr = impl->queue;
    impl->view.ring_base = impl->queue->base_address;
    impl->view.doorbell_handle = impl->queue->doorbell_signal.handle;
    impl->view.hw_doorbell_addr = 0ull;
    if (impl->view.doorbell_handle != 0ull) {
        const auto* sig =
            reinterpret_cast<const AmdSignalDoorbell*>(impl->view.doorbell_handle);
        if (sig->kind == -1) {
            impl->view.hw_doorbell_addr =
                reinterpret_cast<uint64_t>(sig->hardware_doorbell_ptr);
        }
    }
    impl->view.size = impl->queue->size;
    impl->view.write_index = reinterpret_cast<volatile uint64_t*>(
        reinterpret_cast<char*>(impl->queue) + kAmdQueueWriteIndexOffset);
    impl->view.read_index = reinterpret_cast<volatile uint64_t*>(
        reinterpret_cast<char*>(impl->queue) + kAmdQueueReadIndexOffset);
    impl->view.owner = owner;
    impl->created = true;

    return GpuMcuAqlQueue(impl);
}

struct GpuMcuAqlCodeObject::Internal {
    int fd = -1;
    uint64_t loaded_agent = 0;
    hsa_code_object_reader_t reader{};
    hsa_executable_t executable{};
    GpuAqlKernelMetadata meta{};
    bool valid = false;

    Status shutdown_noexcept() noexcept {
        Status first_error = Status::make_ok();
        auto note = [&](Status s) {
            if (!s.ok() && first_error.ok()) first_error = s;
        };
        if (executable.handle) {
            note(hsa_status_error(hsa_executable_destroy(executable),
                                  "hsa_executable_destroy"));
            executable = hsa_executable_t{};
        }
        if (reader.handle) {
            note(hsa_status_error(hsa_code_object_reader_destroy(reader),
                                  "hsa_code_object_reader_destroy"));
            reader = hsa_code_object_reader_t{};
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        valid = false;
        return first_error;
    }

    Result<GpuAqlKernelMetadata> resolve_symbol(
        uint64_t agent_handle, const char* symbol_name) const {
        if (agent_handle != loaded_agent) {
            return Status::invalid_argument("kernel and queue agents differ", __FILE__, __LINE__);
        }
        if (symbol_name == nullptr || symbol_name[0] == '\0') {
            return Status::invalid_argument("empty kernel symbol name", __FILE__, __LINE__);
        }
        hsa_agent_t agent{};
        agent.handle = agent_handle;
        hsa_executable_symbol_t symbol{};
        hsa_status_t s = hsa_executable_get_symbol_by_name(
            executable, symbol_name, &agent, &symbol);
        if (s != HSA_STATUS_SUCCESS) {
            const std::string kd = std::string(symbol_name) + ".kd";
            s = hsa_executable_get_symbol_by_name(executable, kd.c_str(), &agent, &symbol);
        }
        if (s != HSA_STATUS_SUCCESS) {
            struct IterateData {
                std::string name;
                hsa_executable_symbol_t symbol{};
                bool found = false;
            } data{symbol_name, {}, false};
            hsa_executable_iterate_symbols(
                executable,
                [](hsa_executable_t, hsa_executable_symbol_t sym, void* d) {
                    auto* p = static_cast<IterateData*>(d);
                    hsa_symbol_kind_t kind = HSA_SYMBOL_KIND_VARIABLE;
                    if (hsa_executable_symbol_get_info(
                            sym, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind) !=
                        HSA_STATUS_SUCCESS) {
                        return HSA_STATUS_SUCCESS;
                    }
                    if (kind != HSA_SYMBOL_KIND_KERNEL) return HSA_STATUS_SUCCESS;
                    uint32_t len = 0;
                    hsa_executable_symbol_get_info(
                        sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len);
                    std::vector<char> name(len + 1);
                    hsa_executable_symbol_get_info(
                        sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME, name.data());
                    name[len] = 0;
                    if (p->name == name.data()) {
                        p->symbol = sym;
                        p->found = true;
                        return HSA_STATUS_INFO_BREAK;
                    }
                    return HSA_STATUS_SUCCESS;
                },
                &data);
            if (!data.found) {
                char buf[256];
                std::snprintf(buf, sizeof(buf), "kernel symbol not found: %s", symbol_name);
                return Status::invalid_state(buf, __FILE__, __LINE__);
            }
            symbol = data.symbol;
        }

        hsa_symbol_kind_t kind{};
        if (const Status st = hsa_status_error(
                hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind),
                "symbol type"); !st.ok()) return st;
        if (kind != HSA_SYMBOL_KIND_KERNEL) {
            return Status::invalid_argument("symbol is not a kernel", __FILE__, __LINE__);
        }
        GpuAqlKernelMetadata meta{};
        if (const Status st = hsa_status_error(
                hsa_executable_symbol_get_info(
                    symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                    &meta.kernel_object),
                "symbol kernel_object"); !st.ok()) {
            return st;
        }
        if (const Status st = hsa_status_error(
                hsa_executable_symbol_get_info(
                    symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                    &meta.kernarg_segment_size),
                "symbol kernarg segment size"); !st.ok()) {
            return st;
        }
        if (const Status st = hsa_status_error(
                hsa_executable_symbol_get_info(
                    symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                    &meta.static_group_segment_size),
                "symbol group segment size"); !st.ok()) {
            return st;
        }
        if (const Status st = hsa_status_error(
                hsa_executable_symbol_get_info(
                    symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                    &meta.private_segment_size),
                "symbol private segment size"); !st.ok()) {
            return st;
        }
        return meta;
    }
};

GpuMcuAqlCodeObject::GpuMcuAqlCodeObject(GpuMcuAqlCodeObject&& other) noexcept {
    move_from(std::move(other));
}

GpuMcuAqlCodeObject& GpuMcuAqlCodeObject::operator=(
    GpuMcuAqlCodeObject&& other) noexcept {
    if (this != &other) {
        (void)shutdown();
        move_from(std::move(other));
    }
    return *this;
}

void GpuMcuAqlCodeObject::move_from(GpuMcuAqlCodeObject&& other) noexcept {
    impl_ = other.impl_;
    other.impl_ = nullptr;
}

GpuMcuAqlCodeObject::~GpuMcuAqlCodeObject() noexcept {
    if (impl_) {
        (void)impl_->shutdown_noexcept();
        delete impl_;
        impl_ = nullptr;
    }
}

const GpuAqlKernelMetadata& GpuMcuAqlCodeObject::metadata() const noexcept {
    static const GpuAqlKernelMetadata empty{};
    if (!impl_ || !impl_->valid) return empty;
    return impl_->meta;
}

Status GpuMcuAqlCodeObject::shutdown() noexcept {
    if (!impl_) return Status::make_ok();
    auto* impl = impl_;
    impl_ = nullptr;
    const Status st = impl->shutdown_noexcept();
    delete impl;
    return st;
}

Result<GpuMcuAqlCodeObject> GpuMcuAqlCodeObject::load(
    const GpuMcuAqlQueue& queue,
    const char* hsaco_path,
    const char* symbol_name) {
    if (!queue.valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    const uint64_t agent_handle = queue.hsa_agent_handle();
    hsa_agent_t agent{};
    agent.handle = agent_handle;
    auto* impl = new Internal();
    impl->loaded_agent = agent_handle;
    impl->fd = ::open(hsaco_path, O_RDONLY);
    if (impl->fd < 0) {
        delete impl;
        return Status::invalid_state("cannot open hsaco", __FILE__, __LINE__);
    }
    auto fail = [&](const std::string& msg) -> Result<GpuMcuAqlCodeObject> {
        (void)impl->shutdown_noexcept();
        delete impl;
        return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
    };
    if (const Status s = hsa_status_error(
            hsa_code_object_reader_create_from_file(impl->fd, &impl->reader),
            "code object reader from file"); !s.ok()) {
        return fail(s.message());
    }
    if (const Status s = hsa_status_error(
            hsa_executable_create_alt(HSA_PROFILE_BASE,
                                      HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, nullptr,
                                      &impl->executable),
            "hsa_executable_create_alt"); !s.ok()) {
        return fail(s.message());
    }
    if (const Status s = hsa_status_error(
            hsa_executable_load_agent_code_object(impl->executable, agent,
                                                  impl->reader, nullptr, nullptr),
            "load agent code object"); !s.ok()) {
        return fail(s.message());
    }
    if (const Status s = hsa_status_error(
            hsa_executable_freeze(impl->executable, nullptr),
            "hsa_executable_freeze"); !s.ok()) {
        return fail(s.message());
    }
    auto meta = impl->resolve_symbol(agent_handle, symbol_name);
    if (!meta.ok()) {
        return fail(meta.status().message());
    }
    impl->meta = meta.release();
    if (impl->meta.kernel_object == 0) {
        return fail("aql kernel_object resolved to zero");
    }
    impl->valid = true;
    return GpuMcuAqlCodeObject(impl);
}

Result<GpuMcuAqlCodeObject> GpuMcuAqlCodeObject::load_memory(
    const GpuMcuAqlQueue& queue,
    const void* code_object,
    std::size_t code_object_size,
    const char* symbol_name) {
    if (!queue.valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    if (code_object == nullptr || code_object_size == 0) {
        return Status::invalid_argument("empty code object image", __FILE__, __LINE__);
    }
    const uint64_t agent_handle = queue.hsa_agent_handle();
    hsa_agent_t agent{};
    agent.handle = agent_handle;
    auto* impl = new Internal();
    impl->loaded_agent = agent_handle;
    auto fail = [&](const std::string& msg) -> Result<GpuMcuAqlCodeObject> {
        (void)impl->shutdown_noexcept();
        delete impl;
        return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
    };
    if (const Status s = hsa_status_error(
            hsa_code_object_reader_create_from_memory(code_object, code_object_size,
                                                      &impl->reader),
            "code object reader from memory"); !s.ok()) {
        return fail(s.message());
    }
    if (const Status s = hsa_status_error(
            hsa_executable_create_alt(HSA_PROFILE_BASE,
                                      HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, nullptr,
                                      &impl->executable),
            "hsa_executable_create_alt"); !s.ok()) {
        return fail(s.message());
    }
    if (const Status s = hsa_status_error(
            hsa_executable_load_agent_code_object(impl->executable, agent,
                                                  impl->reader, nullptr, nullptr),
            "load agent code object"); !s.ok()) {
        return fail(s.message());
    }
    if (const Status s = hsa_status_error(
            hsa_executable_freeze(impl->executable, nullptr),
            "hsa_executable_freeze"); !s.ok()) {
        return fail(s.message());
    }
    auto meta = impl->resolve_symbol(agent_handle, symbol_name);
    if (!meta.ok()) {
        return fail(meta.status().message());
    }
    impl->meta = meta.release();
    if (impl->meta.kernel_object == 0) {
        return fail("aql kernel_object resolved to zero");
    }
    impl->valid = true;
    return GpuMcuAqlCodeObject(impl);
}

Result<GpuAqlKernelMetadata> GpuMcuAqlCodeObject::resolve_symbol(
    const GpuMcuAqlQueue& queue,
    const char* symbol_name) const {
    if (!queue.valid()) {
        return Status::invalid_state("aql queue not created", __FILE__, __LINE__);
    }
    if (impl_ == nullptr || !impl_->valid) {
        return Status::invalid_state("aql code object not loaded", __FILE__, __LINE__);
    }
    auto meta = impl_->resolve_symbol(queue.hsa_agent_handle(), symbol_name);
    if (!meta.ok()) {
        return meta.status();
    }
    if (meta.value().kernel_object == 0) {
        return Status::invalid_state("aql kernel_object resolved to zero", __FILE__, __LINE__);
    }
    return meta;
}

}
