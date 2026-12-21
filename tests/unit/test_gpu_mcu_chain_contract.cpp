#include "support/test_harness.h"

#include <shelf/components/gpu_mcu/execution/fsm_contract.h>
#include <shelf/components/gpu_mcu/execution/micro_fsm.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>

#include <cstdint>

int main() {
    namespace mcu = shelf::runtime::gpu_mcu;
    shelf_test::TestContext ctx;

    ctx.check(sizeof(mcu::McuChainRec) == 32u, "McuChainRec size is 32B");
    ctx.check(alignof(mcu::McuChainRec) == 16u, "McuChainRec alignment is 16B");
    ctx.check(mcu::kMcuChainRecOffset == 384u, "kMcuChainRecOffset is 384B");
    ctx.check((mcu::kMcuChainRecOffset % 16u) == 0u, "kMcuChainRecOffset is 16B aligned");
    ctx.check(mcu::kMcuChainDefaultMaxRows == 32u, "default max rows is 32");

    ctx.check(mcu::mcu_chain_pending(UINT64_MAX, 0u), "wrapped target still pending");
    ctx.check(!mcu::mcu_chain_pending(0u, UINT64_MAX), "wrapped completion passed target");
    ctx.check(!mcu::mcu_chain_pending(42u, 42u), "chain target reached");
    uint64_t dummy_counter = 0;
    const uint64_t check0 =
        mcu::mcu_chain_compute_check(mcu::kMcuChainMagic, 0ull, &dummy_counter);
    const uint64_t check1 =
        mcu::mcu_chain_compute_check(mcu::kMcuChainMagic, 1ull, &dummy_counter);
    const uint64_t check_bad_magic =
        mcu::mcu_chain_compute_check(mcu::kMcuChainMagic ^ 1ull, 0ull, &dummy_counter);
    const uint64_t check_bad_ptr =
        mcu::mcu_chain_compute_check(mcu::kMcuChainMagic, 0ull, &dummy_counter + 1);
    ctx.check(check0 != 0ull, "check value is non-trivial");
    ctx.check(check0 != check1, "check changes when target changes");
    ctx.check(check0 != check_bad_magic, "check changes when magic changes");
    ctx.check(check0 != check_bad_ptr, "check changes when counter pointer changes");

    ctx.check((mcu::kMcuNodeDispatch & mcu::kMcuNodeChainCapable) == 0u,
              "ChainCapable bit distinct from Dispatch");
    ctx.check((mcu::kMcuNodeWait & mcu::kMcuNodeChainCapable) == 0u,
              "ChainCapable bit distinct from Wait");
    ctx.check((mcu::kMcuNodeEnd & mcu::kMcuNodeChainCapable) == 0u,
              "ChainCapable bit distinct from End");
    ctx.check((mcu::kMcuNodeChainCapable & mcu::kMcuNodeForceBarrier) == 0u,
              "ForceBarrier bit distinct from ChainCapable");
    ctx.check((mcu::kMcuRecordChained &
               (mcu::kMcuRecordDoorbell | mcu::kMcuRecordAppendAhead |
                mcu::kMcuRecordQueueEmpty | mcu::kMcuRecordRefill |
                mcu::kMcuRecordBackpressure | mcu::kMcuRecordWrap)) == 0u,
              "kMcuRecordChained bit distinct from existing record flags");

    mcu::GpuMcuFsmState state{};
    ctx.check(state.chain_enabled == 0u, "state chain_enabled default is 0");
    ctx.check(state.chain_counter == nullptr, "state chain_counter default is null");
    ctx.check(state.chain_max_rows == mcu::kMcuChainDefaultMaxRows,
              "state chain_max_rows default is 32");
    ctx.check(state.active_rows == 1u, "state active_rows default is 1");
    ctx.check(state.run_ctx.chain_issued_blocks == 0ull,
              "run_ctx chain_issued_blocks default is 0");
    ctx.check(state.run_ctx.chain_prev_was_chained == 0u,
              "run_ctx chain_prev_was_chained default is 0");

    mcu::GpuMcuFsmConfig cfg{};
    ctx.check(cfg.chain_enabled == 0u, "config chain_enabled default is 0");
    ctx.check(cfg.chain_counter == nullptr, "config chain_counter default is null");
    ctx.check(cfg.chain_max_rows == mcu::kMcuChainDefaultMaxRows,
              "config chain_max_rows default is 32");
    ctx.check(cfg.active_rows == 1u, "config active_rows default is 1");

    return ctx.finish("test_gpu_mcu_chain_contract");
}
