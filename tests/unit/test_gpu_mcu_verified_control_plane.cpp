#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>
#include <shelf/components/gpu_mcu/generated/verified_sync_ops.h>

#include <cstdint>

namespace verified = shelf::runtime::gpu_mcu::verified;

static_assert(verified::sync::kVerifiedAqlInvalidDw0 == 1u);
static_assert(verified::sync::kVerifiedAqlDw0WidthBits == 32u);
static_assert(verified::sync::kVerifiedAqlDoorbellWidthBits == 64u);
static_assert(verified::sync::kVerifiedAqlOffCompletionSignal == 56u);
static_assert(verified::sync::kVerifiedP2pAbortGuarded);
static_assert(verified::sync::kVerifiedShutdownAbortGuarded);

static_assert(verified::kVerifiedMcuChainRecOffset == 384u);
static_assert(verified::kVerifiedMcuChainSlotMinStride == 416u);
static_assert(verified::aqlFlushLimit(64u, 0u) == 63u);
static_assert(verified::aqlEffectiveLimit(64u, 128u) == 64u);
static_assert(verified::aqlRingSlotIndex(4096u, 1024u) == 0u);
static_assert(verified::aqlRingSlotIndex(17u, 10u) == 7u);
static_assert(verified::aqlHasPacketSpace(0xFFFFFFFFu, 0xFFFFFFFEu, 2u, 4u));
static_assert(!verified::p2pGenReached32(0xFFFFFFFFu, 0u));
static_assert(verified::p2pGenReached32(0u, 0xFFFFFFFFu));
static_assert(verified::nextNonzeroGeneration(0xFFFFFFFFu) == 1u);
static_assert(verified::nextNonzeroGeneration(0u) == 1u);

static_assert(sizeof(verified::FsmPhase) == 4 && sizeof(verified::FsmAction) == 4);
static_assert(verified::aqlNextWriteIndex(UINT64_MAX) == 0);
static_assert(verified::aqlDoorbellIdx(0, 1) == UINT64_MAX);
static_assert(!verified::aqlHasQueueSpace(0, UINT64_MAX - 3, 4, 0));
static_assert(verified::aqlHasPacketSpace(0, UINT64_MAX - 1, 2, 4));
static_assert(!verified::aqlHasPacketSpace(0, 1, 1, 4));
static_assert(!verified::aqlHasPacketSpace(0, 0, 0, 4));
static_assert(verified::aqlRingSlotIndex(UINT64_MAX, 1024) == 1023);
static_assert(verified::aqlRingSlotIndex(1, 0) == 0);
static_assert(verified::aqlLaunchMetadataOffset(UINT32_MAX) == (1ull << 32));
static_assert(verified::aqlKernargSlotStride(UINT32_MAX) == (1ull << 32) + 16);
static_assert(verified::aqlLaunchMetadataOffset(UINT64_MAX) == 0);
static_assert(verified::aqlIndexReached(0, UINT64_MAX));
static_assert(verified::mcuChainPending(1ull << 63, 0));
static_assert(verified::p2pGenReached32(0, 0));
static_assert(verified::p2pGenReached64(0, 0));
static_assert(verified::p2pGenReached32((1u << 31) - 1, 0));
static_assert(verified::p2pGenReached64((1ull << 63) - 1, 0));
static_assert(!verified::p2pGenReached32(1u << 31, 0));
static_assert(!verified::p2pGenReached64(1ull << 63, 0));
static_assert(verified::p2pGenReached64(0, UINT64_MAX));
static_assert(verified::p2pSlotForEpoch(UINT64_MAX, 0) == 0);
static_assert(verified::p2pSlotForEpoch(UINT64_MAX, 2) == 1);
static_assert(verified::p2pSlotForEpoch(UINT64_MAX, 7) == UINT64_MAX % 7);

int main() {
    verified::FsmPhase next = verified::FsmPhase::uninitialized;
    if (!verified::fsmPhaseStep(
            verified::FsmPhase::uninitialized, verified::FsmAction::init, next)) {
        return 1;
    }
    if (next != verified::FsmPhase::initialized_idle) {
        return 2;
    }
    if (verified::fsmPhaseStep(
            verified::FsmPhase::poisoned, verified::FsmAction::begin_start, next)) {
        return 3;
    }
    if (!verified::fsmPhaseStep(
            verified::FsmPhase::initialized_idle,
            verified::FsmAction::free_gpu_resources, next)) {
        return 4;
    }
    if (next != verified::FsmPhase::destroyed) {
        return 5;
    }

    uint32_t stop_req = 0u;
    uint32_t started = 1u;
    uint64_t stop_sig = 0ull;
    uint64_t stop_target = 99ull;
    uint32_t stop_submitted = 1u;
    verified::sync::host_arm_stop_barrier(&stop_sig, &stop_target, &stop_submitted, 0x1234ull);
    if (verified::sync::host_load_u64_acquire(&stop_sig) != 0x1234ull ||
        verified::sync::host_load_u64_acquire(&stop_target) != 0ull ||
        verified::sync::host_stop_barrier_submitted(&stop_submitted)) {
        return 6;
    }
    verified::sync::host_publish_stop_request(&stop_req);
    if (verified::sync::host_load_u32_acquire(&stop_req) != 1u) {
        return 7;
    }
    if (verified::sync::host_observe_cta_stopped(&started)) {
        return 8;
    }
    verified::sync::host_store_u64_release(&stop_target, 42ull);
    verified::sync::host_store_u32_release(&stop_submitted, 1u);
    verified::sync::host_store_u32_release(&started, 0u);
    if (!verified::sync::host_observe_cta_stopped(&started) ||
        !verified::sync::host_stop_barrier_submitted(&stop_submitted) ||
        verified::sync::host_load_u64_acquire(&stop_target) != 42ull) {
        return 9;
    }
    verified::sync::host_clear_stop_barrier(&stop_sig, &stop_submitted);
    if (verified::sync::host_load_u64_acquire(&stop_sig) != 0ull ||
        verified::sync::host_stop_barrier_submitted(&stop_submitted)) {
        return 10;
    }

    verified::FsmPhase phase = verified::FsmPhase::running;
    if (verified::sync::host_can_free_gpu_resources(phase)) return 11;
    if (!verified::sync::host_shutdown_step(phase, verified::FsmAction::request_stop) ||
        phase != verified::FsmPhase::stop_requested ||
        verified::sync::host_can_free_gpu_resources(phase)) {
        return 12;
    }
    if (verified::sync::host_shutdown_step(phase, verified::FsmAction::ctrl_barrier_complete)) {
        return 13;
    }
    if (!verified::sync::host_shutdown_step(phase, verified::FsmAction::cta_stopped_ack) ||
        phase != verified::FsmPhase::cta_stopped ||
        verified::sync::host_can_free_gpu_resources(phase)) {
        return 14;
    }
    if (verified::sync::host_shutdown_step(phase, verified::FsmAction::worker_barrier_complete)) {
        return 15;
    }
    if (!verified::sync::host_shutdown_step(phase, verified::FsmAction::ctrl_barrier_complete) ||
        phase != verified::FsmPhase::ctrl_barrier_done ||
        verified::sync::host_can_free_gpu_resources(phase)) {
        return 16;
    }
    if (verified::sync::host_shutdown_step(phase, verified::FsmAction::finish_stop_reuse)) {
        return 17;
    }
    if (!verified::sync::host_shutdown_step(phase, verified::FsmAction::worker_barrier_complete) ||
        phase != verified::FsmPhase::worker_barrier_done ||
        verified::sync::host_can_free_gpu_resources(phase)) {
        return 18;
    }
    if (!verified::sync::host_shutdown_step(phase, verified::FsmAction::finish_stop_reuse) ||
        phase != verified::FsmPhase::initialized_idle ||
        !verified::sync::host_can_free_gpu_resources(phase)) {
        return 19;
    }

    constexpr verified::FsmAction kTimeoutCases[3] = {
        verified::FsmAction::stop_timeout,
        verified::FsmAction::ctrl_barrier_timeout,
        verified::FsmAction::worker_barrier_timeout,
    };
    for (const verified::FsmAction timeout_case : kTimeoutCases) {
        verified::FsmPhase p = verified::FsmPhase::running;
        if (!verified::sync::host_shutdown_step(p, verified::FsmAction::request_stop)) return 20;
        if (timeout_case != verified::FsmAction::stop_timeout) {
            if (!verified::sync::host_shutdown_step(p, verified::FsmAction::cta_stopped_ack)) return 21;
        }
        if (timeout_case == verified::FsmAction::worker_barrier_timeout) {
            if (!verified::sync::host_shutdown_step(p, verified::FsmAction::ctrl_barrier_complete)) return 22;
        }
        if (!verified::sync::host_shutdown_step(p, timeout_case) ||
            p != verified::FsmPhase::poisoned ||
            verified::sync::host_can_free_gpu_resources(p) ||
            verified::sync::host_shutdown_step(p, verified::FsmAction::finish_stop_reuse) ||
            verified::sync::host_shutdown_step(p, verified::FsmAction::free_gpu_resources)) {
            return 23;
        }
    }
    return 0;
}
