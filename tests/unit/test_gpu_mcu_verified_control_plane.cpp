#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>
#include <shelf/components/gpu_mcu/generated/verified_sync_ops.h>

#include <cstdint>

namespace verified = shelf::runtime::gpu_mcu::verified;

static_assert(verified::sync::kVerifiedAqlInvalidDw0 == 1u);
static_assert(verified::sync::kVerifiedAqlDw0WidthBits == 32u);
static_assert(verified::sync::kVerifiedAqlDoorbellWidthBits == 64u);
static_assert(verified::sync::kVerifiedAqlOffCompletionSignal == 56u);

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
    return next == verified::FsmPhase::destroyed ? 0 : 5;
}
