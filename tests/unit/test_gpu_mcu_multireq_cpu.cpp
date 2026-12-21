#include "support/test_harness.h"

#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_symbols.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_options.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace {

namespace mcu = shelf::runtime::gpu_mcu;

mcu::McuMultiReqPlanSpec make_valid_plan(uint32_t cap) {
    mcu::McuMultiReqPlanSpec spec{};
    spec.table.capacity = cap;
    spec.table.output_ring_cap = mcu::kMultiReqDefaultOutputRingCap;
    spec.table.max_gdn_slots = mcu::kMultiReqMaxSlots;
    spec.table.max_kv_pages = 1024u;
    spec.table.max_output_slots = mcu::kMultiReqMaxSlots;
    spec.table.slots.resize(cap);
    for (uint32_t i = 0u; i < cap; ++i) {
        auto& s = spec.table.slots[i];
        s.active = true;
        s.seq_id = 100ull + i;
        s.gdn_state_slot = i;
        s.kv_write_page = 10u * (i + 1u);
        s.kv_pages = {10u * (i + 1u), 10u * (i + 1u) + 1u};
        s.output_ring_slot = i;
        s.output_ring_pos = i * 3u;
        s.active_rows = 1u;
    }
    spec.table.active_mask = spec.table.compute_active_mask();
    spec.max_batch_rows = mcu::kMultiReqMaxBatchRows;
    spec.total_wgps = mcu::kMultiReqR9700TotalWgps;
    spec.mcu_wgps = mcu::kMultiReqR9700McuWgps;
    spec.max_coop_per_wgp = mcu::kMultiReqR9700MaxCoopPerWgp;
    spec.worker_wgps_used = mcu::kMultiReqR9700WorkerWgps;
    spec.worker_cus_used = mcu::kMultiReqR9700WorkerCus;
    spec.worker_grid_blocks = mcu::kMultiReqR9700MaxCoopGrid;
    spec.coop_launch = true;
    return spec;
}

mcu::McuMultiReqPlanSpec make_valid_c4_plan() {
    return make_valid_plan(4u);
}

bool write_text(const std::string& path, const std::string& content) {
    std::ofstream f(path, std::ios::out | std::ios::trunc);
    if (!f.is_open()) return false;
    f << content;
    return f.good();
}

}

int main(int argc, char** argv) {
    shelf_test::TestContext ctx;
    setenv("SHELF_MCU", "0", 1);
    unsetenv("SHELF_MCU_BATCH_DECODE");
    unsetenv("SHELF_MCU_BATCH_DECODE_MIN_ROWS");
    unsetenv("SHELF_MCU_BATCH_BURST");
    unsetenv("SHELF_HEAD_SCREEN_HOT");
    ctx.check(mcu::mcu_batch_decode_hot(1u, 32u, 1940u) == 32u, "single GPU hot default");
    ctx.check(mcu::mcu_batch_decode_hot(2u, 32u, 970u) == 64u, "TP2 hot default");
    ctx.check(mcu::mcu_batch_decode_hot(2u, 32u, 31u) == 31u, "TP2 short vocabulary");
    ctx.check(mcu::mcu_batch_decode_hot(2u, 0u, 970u) == 0u, "TP2 disabled refinement");
    setenv("SHELF_HEAD_SCREEN_HOT", "32", 1);
    ctx.check(mcu::mcu_batch_decode_hot(2u, 32u, 970u) == 32u, "TP2 explicit override");
    unsetenv("SHELF_HEAD_SCREEN_HOT");
    ctx.check(!mcu::mcu_batch_decode_enabled() && mcu::mcu_batch_decode_min_rows() == 2u &&
              mcu::mcu_batch_decode_burst_cap() == 16u, "default batch options under SHELF_MCU=0");
    setenv("SHELF_MCU", "1", 1);
    ctx.check(!mcu::mcu_batch_decode_enabled(true), "TP2 FP8 requires explicit batch decode");
    setenv("SHELF_MCU_BATCH_DECODE", "0", 1);
    ctx.check(!mcu::mcu_batch_decode_enabled(true), "TP2 FP8 disabled");
    setenv("SHELF_MCU", "0", 1);
    setenv("SHELF_MCU_BATCH_DECODE", "1", 1);
    ctx.check(mcu::mcu_batch_decode_enabled(true), "TP2 FP8 explicit batch decode");
    setenv("SHELF_MCU_BATCH_DECODE_MIN_ROWS", "1", 1);
    ctx.check(mcu::mcu_batch_decode_enabled() && mcu::mcu_batch_decode_min_rows() == 1u,
              "explicit single request");
    unsetenv("SHELF_MCU");
    for (uint32_t n = 1u; n <= 32u; ++n) {
        setenv("SHELF_MCU_BATCH_BURST", std::to_string(n).c_str(), 1);
        ctx.check(mcu::mcu_batch_decode_burst_cap() == n, "valid burst length");
    }
    for (const auto* invalid : {"", "0", "-1", "33", "2oops", "99999999999999999999"}) {
        setenv("SHELF_MCU_BATCH_BURST", invalid, 1);
        ctx.check(mcu::mcu_batch_decode_burst_cap() == 16u, "invalid burst length");
    }

    ctx.check(sizeof(mcu::McuMultiReqSlotDesc) == 64u, "McuMultiReqSlotDesc is 64B");
    ctx.check(alignof(mcu::McuMultiReqSlotDesc) == 16u, "McuMultiReqSlotDesc is 16B aligned");
    ctx.check(sizeof(mcu::McuMultiReqStepOutput) == 192u, "McuMultiReqStepOutput is 192B");
    ctx.check(alignof(mcu::McuMultiReqStepOutput) == 64u, "McuMultiReqStepOutput is 64B aligned");
    ctx.check(sizeof(mcu::McuMultiReqFinalizeArgs) <= 512u, "McuMultiReqFinalizeArgs fits <=512B");
    ctx.check(mcu::kMultiReqPrimaryMaxConcurrency == 16u, "kMultiReqPrimaryMaxConcurrency == 16");
    ctx.check(sizeof(mcu::McuMultiReqInt8LmHeadArgs) <= 128u, "McuMultiReqInt8LmHeadArgs fits <=128B");
    ctx.check(alignof(mcu::McuMultiReqInt8LmHeadArgs) == 16u, "McuMultiReqInt8LmHeadArgs is 16B aligned");
    ctx.check(alignof(mcu::McuMultiReqPleGatherArgs) == 16u, "McuMultiReqPleGatherArgs is 16B aligned");
    ctx.check(alignof(mcu::McuMultiReqLoopState) == 64u, "McuMultiReqLoopState is 64B aligned");
    ctx.check(alignof(mcu::McuMultiReqLoopStepArgs) == 16u, "McuMultiReqLoopStepArgs is 16B aligned");
    ctx.check(mcu::kMultiReqMaxBurstSteps == 32u, "kMultiReqMaxBurstSteps == 32");
    ctx.check(mcu::kMultiReqInt8LmHeadBlocks == 216u, "kMultiReqInt8LmHeadBlocks == 216");
    ctx.check(mcu::kMultiReqMaxSlots == 16u, "kMultiReqMaxSlots == 16");
    ctx.check(mcu::kMultiReqMaxBatchRows == 64u, "kMultiReqMaxBatchRows == 64");
    ctx.check(mcu::kMultiReqR9700TotalWgps == 32u, "R9700 total WGPs == 32");
    ctx.check(mcu::kMultiReqR9700WorkerWgps == 31u, "R9700 worker WGPs == 31");
    ctx.check(mcu::kMultiReqR9700WorkerCus == 62u, "R9700 worker CUs == 62");
    ctx.check(mcu::kMultiReqR9700MaxCoopGrid == 124u, "R9700 max coop grid == 124");

    const auto c4 = make_valid_c4_plan();
    ctx.check(c4.table.active_mask == 0xFu, "c4 active_mask == 15");
    ctx.check(c4.table.active_count() == 4u, "c4 active_count == 4");
    ctx.check(c4.table.free_count() == 0u, "c4 free_count == 0");
    ctx.check(c4.table.total_active_rows() == 4u, "c4 total_active_rows == 4");
    ctx.check(mcu::validate_multireq_plan(c4) == mcu::MultiReqCheckError::Ok, "c4 valid plan passes");

    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t j = i + 1u; j < 4u; ++j) {
            ctx.check(
                c4.table.slots[i].output_flat_pos(c4.table.output_ring_cap) !=
                    c4.table.slots[j].output_flat_pos(c4.table.output_ring_cap),
                "distinct active slots have disjoint flat output ring positions");
        }
    }

    {
        auto bad = c4;
        bad.table.capacity = 0u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::InvalidCapacity, "reject cap=0");
        bad.table.capacity = 17u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::InvalidCapacity, "reject cap=17");
    }
    {
        auto bad = c4;
        bad.table.active_mask = 7u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::ActiveMaskMismatch, "reject mask mismatch");
    }
    {
        auto bad = c4;
        bad.worker_grid_blocks = 128u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::CoopGridExceedsWorkerCap, "reject coop 128");
    }
    {
        auto bad = c4;
        bad.worker_wgps_used = 32u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::WorkerWgpsExceedsPartition, "reject 32 worker WGPs");
    }
    {
        auto bad = c4;
        bad.worker_cus_used = 63u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::WorkerCusExceedsPartition, "reject 63 worker CUs");
    }
    {
        auto bad = c4;
        bad.table.slots[0].active_rows = 62u;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::TotalRowsExceedsLimit, "reject rows=65");
    }
    {
        auto bad = c4;
        bad.table.slots[1].gdn_state_slot = bad.table.slots[0].gdn_state_slot;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::SlotAliasingConflict, "reject gdn aliasing");
    }
    {
        auto bad = c4;
        bad.table.slots[2].output_ring_slot = bad.table.slots[0].output_ring_slot;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::SlotAliasingConflict, "reject output ring aliasing");
    }
    {
        auto bad = c4;
        bad.table.slots[3].kv_pages.push_back(bad.table.slots[0].kv_pages[1]);
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::SlotAliasingConflict, "reject kv page overlap");
    }
    {
        auto bad = c4;
        bad.table.slots[0].kv_pages = {10u, 10u};
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::SlotInvalidBounds, "reject dup kv pages");
    }

    {
        auto bad = c4;
        bad.table.slots[0].active_rows = UINT32_MAX;
        ctx.check(mcu::validate_multireq_plan(bad) == mcu::MultiReqCheckError::TotalRowsExceedsLimit,
                  "reject wrapped row sum");
        auto entry = bad.table.slots[0];
        bad.table.release_eos(0u);
        ctx.check(bad.table.insert_request(0u, entry) == mcu::MultiReqSlotOpError::BatchTooLarge,
                  "reject overflowing insert");
    }

    auto dyn = make_valid_c4_plan();
    const auto saved_s0 = dyn.table.slots[0];
    const auto saved_s2 = dyn.table.slots[2];

    ctx.check(dyn.table.release_eos(1u) == mcu::MultiReqSlotOpError::Ok, "release slot 1 on EOS");
    ctx.check(dyn.table.release_eos(1u) == mcu::MultiReqSlotOpError::DoubleFreeOrInactive, "reject double-free slot 1");
    ctx.check(dyn.table.active_mask == 0xDu, "active_mask after slot 1 EOS == 0b1101");
    ctx.check(dyn.table.active_count() == 3u && dyn.table.free_count() == 1u, "active=3 free=1");
    ctx.check(dyn.table.slots[0] == saved_s0 && dyn.table.slots[2] == saved_s2, "survivors preserved after slot 1 EOS");
    ctx.check(mcu::validate_multireq_plan(dyn) == mcu::MultiReqCheckError::Ok, "plan valid after slot 1 EOS");
    const auto after_eos1 = dyn;

    ctx.check(dyn.table.release_eos(3u) == mcu::MultiReqSlotOpError::Ok, "release slot 3 on EOS");
    ctx.check(dyn.table.active_mask == 0x5u, "active_mask after slot 3 EOS == 0b0101");
    ctx.check(dyn.table.active_count() == 2u && dyn.table.free_count() == 2u, "active=2 free=2");
    ctx.check(mcu::validate_multireq_plan(dyn) == mcu::MultiReqCheckError::Ok, "plan valid after slot 3 EOS");

    dyn.table.compact_slots();
    ctx.check(dyn.table.active_mask == 0x3u, "compacted active_mask == 0b0011");
    ctx.check(dyn.table.slots[0] == saved_s0 && dyn.table.slots[1] == saved_s2, "compaction preserves survivor order");
    ctx.check(!dyn.table.slots[2].active && !dyn.table.slots[3].active, "trailing slots free after compaction");
    ctx.check(mcu::validate_multireq_plan(dyn) == mcu::MultiReqCheckError::Ok, "compacted c2 plan valid");
    const auto after_compact_c2 = dyn;

    mcu::McuMultiReqHostSlot conflict_req{};
    conflict_req.active = true;
    conflict_req.seq_id = 200u;
    conflict_req.gdn_state_slot = saved_s0.gdn_state_slot;
    conflict_req.kv_write_page = 50u;
    conflict_req.kv_pages = {50u, 51u};
    conflict_req.output_ring_slot = 5u;
    conflict_req.output_ring_pos = 0u;
    conflict_req.active_rows = 1u;
    ctx.check(dyn.table.insert_request(2u, conflict_req) == mcu::MultiReqSlotOpError::ResourceConflict,
              "reject conflicting insert into free slot");

    mcu::McuMultiReqHostSlot reuse_req{};
    reuse_req.active = true;
    reuse_req.seq_id = 201u;
    reuse_req.gdn_state_slot = 1u;
    reuse_req.kv_write_page = 50u;
    reuse_req.kv_pages = {50u, 51u};
    reuse_req.output_ring_slot = 1u;
    reuse_req.output_ring_pos = 0u;
    reuse_req.active_rows = 1u;
    ctx.check(dyn.table.insert_request(0u, reuse_req) == mcu::MultiReqSlotOpError::SlotAlreadyActive,
              "reject insert into occupied slot");
    ctx.check(dyn.table.insert_request(2u, reuse_req) == mcu::MultiReqSlotOpError::Ok,
              "reuse free slot 2 for new request");
    ctx.check(dyn.table.active_mask == 0x7u && dyn.table.active_count() == 3u, "reused active_mask == 0b0111");
    ctx.check(dyn.table.slots[0] == saved_s0 && dyn.table.slots[1] == saved_s2, "existing survivors untouched on reuse");
    ctx.check(mcu::validate_multireq_plan(dyn) == mcu::MultiReqCheckError::Ok, "plan valid after slot reuse");
    const auto after_reuse_c3 = dyn;

    for (uint32_t cap : {8u, 16u}) {
        auto plan_hi = make_valid_plan(cap);
        const uint32_t expected_mask = (cap == 16u) ? 0xFFFFu : ((1u << cap) - 1u);
        ctx.check(plan_hi.table.active_mask == expected_mask, "high-c active_mask exact");
        ctx.check(plan_hi.table.active_count() == cap && plan_hi.table.total_active_rows() == cap,
                  "high-c active counts exact");
        ctx.check(mcu::validate_multireq_plan(plan_hi) == mcu::MultiReqCheckError::Ok, "high-c valid plan passes");
        const auto saved_last = plan_hi.table.slots[cap - 1u];
        ctx.check(plan_hi.table.release_eos(cap - 2u) == mcu::MultiReqSlotOpError::Ok, "high-c release EOS");
        ctx.check(plan_hi.table.release_eos(cap - 2u) == mcu::MultiReqSlotOpError::DoubleFreeOrInactive,
                  "high-c reject double-free");
        ctx.check(plan_hi.table.slots[cap - 1u] == saved_last, "high-c survivor preserved");
        ctx.check(mcu::validate_multireq_plan(plan_hi) == mcu::MultiReqCheckError::Ok, "high-c valid after EOS");
        plan_hi.table.compact_slots();
        ctx.check(plan_hi.table.active_count() == cap - 1u && plan_hi.table.slots[cap - 2u] == saved_last &&
                      !plan_hi.table.slots[cap - 1u].active,
                  "high-c compaction preserves tail survivor");
        mcu::McuMultiReqHostSlot hi_reuse{};
        hi_reuse.active = true;
        hi_reuse.seq_id = 900u + cap;
        hi_reuse.gdn_state_slot = cap - 2u;
        hi_reuse.kv_write_page = 500u + cap;
        hi_reuse.kv_pages = {500u + cap, 501u + cap};
        hi_reuse.output_ring_slot = cap - 2u;
        hi_reuse.output_ring_pos = 0u;
        hi_reuse.active_rows = 1u;
        ctx.check(plan_hi.table.insert_request(cap - 1u, hi_reuse) == mcu::MultiReqSlotOpError::Ok,
                  "high-c reuse free tail slot");
        ctx.check(plan_hi.table.active_count() == cap &&
                      mcu::validate_multireq_plan(plan_hi) == mcu::MultiReqCheckError::Ok,
                  "high-c valid after reuse");
    }

    const std::string j4 = mcu::format_multireq_plan_json(c4);
    ctx.check(j4.find("\"worker_cus_used\": 62") != std::string::npos, "json has worker_cus_used=62");
    ctx.check(j4.find("\"worker_grid_blocks\": 124") != std::string::npos, "json has worker_grid_blocks=124");

    ctx.check(std::strcmp(mcu::kGpuMcuQwen4BatchDecodeTp2SingleRotG4Symbol,
                          "shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_single_rotg4") == 0,
              "TP=2 single rotg4 symbol");
    ctx.check(std::strcmp(mcu::kGpuMcuQwen4BatchDecodeM16Tp2RotG4Symbol,
                          "shelf_gpu_mcu_qwen4_35b_batch_decode_m16_tp2_rotg4") == 0,
              "TP=2 m16 rotg4 symbol");
    mcu::McuMultiReqFinalizeArgs fin{};
    mcu::McuMultiReqLoopStepArgs ls{};
    ctx.check(fin.tp_size == 1u && fin.vocab_col_offset == 0u, "finalize default tp_size=1");
    ctx.check(ls.tp_size == 1u && ls.vocab_col_offset == 0u, "loop step default tp_size=1");

    ctx.check(!mcu::mcu_tp2_burst_ready(16u, 4u, true), "prefill interrupt must yield after one step");
    ctx.check(!mcu::mcu_tp2_burst_ready(16u, 4u, false), "unscheduled requests prevent a burst");
    ctx.check(!mcu::mcu_tp2_burst_ready(4u, 4u, true), "interrupt takes precedence over row count");
    ctx.check(mcu::mcu_tp2_burst_ready(16u, 16u, false), "all decode rows can advance together");
    mcu::McuMultiReqBurstContext a{}, b{};
    a.executed = b.executed = true;
    a.max_burst_steps = b.max_burst_steps = mcu::kMultiReqMaxBurstSteps;
    a.steps_executed = b.steps_executed = mcu::kMultiReqMaxBurstSteps;
    for (uint32_t rows = 1u; rows <= mcu::kMultiReqPrimaryMaxConcurrency; ++rows) {
        ctx.check(mcu::mcu_tp2_burst_matches(a, b, rows), "TP2 matching burst");
        auto& last = b.step_tokens[b.steps_executed - 1u][rows - 1u];
        last = 1;
        ctx.check(!mcu::mcu_tp2_burst_matches(a, b, rows), "TP2 final token mismatch");
        last = 0;
    }
    b.executed = false;
    ctx.check(!mcu::mcu_tp2_burst_matches(a, b, 1u), "TP2 asymmetric burst");
    b.executed = true;
    a.steps_executed = b.steps_executed = mcu::kMultiReqMaxBurstSteps + 1u;
    ctx.check(!mcu::mcu_tp2_burst_matches(a, b, 1u), "TP2 invalid burst length");

    if (argc == 3 && std::strcmp(argv[1], "--dump-plans") == 0) {
        const std::string dir = argv[2];
        ctx.check(write_text(dir + "/plan_c4_init.json", mcu::format_multireq_plan_json(c4)), "dump c4 plan");
        ctx.check(write_text(dir + "/plan_c3_eos1.json", mcu::format_multireq_plan_json(after_eos1)), "dump c3 eos plan");
        ctx.check(write_text(dir + "/plan_c2_compact.json", mcu::format_multireq_plan_json(after_compact_c2)), "dump c2 compact plan");
        ctx.check(write_text(dir + "/plan_c3_reuse.json", mcu::format_multireq_plan_json(after_reuse_c3)), "dump c3 reuse plan");
    }

    return ctx.finish("test_gpu_mcu_multireq_cpu");
}
