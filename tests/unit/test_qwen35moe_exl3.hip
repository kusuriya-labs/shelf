#include "support/model_executor.h"
#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/weight_slot_validation.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/qwen35/moe/model/lower_to_primitives.h>
#include <shelf/models/qwen35/moe/weights/moe_ffn_weights.h>
#include <shelf/models/qwen35/moe/weights/qwen35moe_model_load.h>
#include <shelf/runtime/graph/primitive_graph.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/runtime/state_types.h>

#include <hip/hip_runtime.h>

#include "exl3_moe_fixture.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace moe = shelf::qwen35::moe;
namespace q35 = shelf::qwen35;
namespace rt = shelf::runtime;
namespace st = shelf::state;

namespace {

int failed = 0;

void check(bool cond, const std::string& what) {
    if (!cond) {
        ++failed;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

std::size_t dispatch_count(const rt::Program& p, rt::KernelId id) {
    std::size_t n = 0;
    for (const auto& b : p.dispatches)
        if (b.kernel_id == id) ++n;
    return n;
}

rt::ScheduledBatch make_batch(st::PagedSequenceState& sequence,
                              std::vector<rt::ScheduledRequest>& requests,
                              const int32_t* tokens, uint32_t count) {
    rt::ScheduledRequest req;
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = count == 1u ? rt::ExecutionClass::DECODE : rt::ExecutionClass::PREFILL;
    req.token_begin = 0u;
    req.num_tokens = count;
    req.prefix_tokens = sequence.position;
    req.compute_logits = true;
    req.sample = true;
    req.num_output_rows = 1u;
    requests.clear();
    requests.push_back(req);
    rt::ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.requests = requests;
    batch.num_tokens = count;
    batch.num_requests = 1u;
    batch.num_decode_requests = count == 1u ? 1u : 0u;
    batch.num_verify_requests = 0u;
    batch.num_prefill_requests = count == 1u ? 0u : 1u;
    return batch;
}

bool hidden_finite(const ::shelf::runtime::BatchExecutionOutput& out) {
    if (out.num_token_rows == 0u || out.token_hidden.ndim() < 2) return false;
    const std::size_t cols = static_cast<std::size_t>(out.token_hidden.dim(1));
    const std::size_t count = static_cast<std::size_t>(out.num_token_rows) * cols;
    std::vector<uint16_t> host(count);
    if (hipMemcpy(host.data(), out.token_hidden.data(), count * sizeof(uint16_t),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    uint16_t max_abs = 0u;
    for (const uint16_t v : host) {
        if (((v >> 7u) & 0xffu) == 0xffu) return false;
        const uint16_t a = static_cast<uint16_t>(v & 0x7fffu);
        if (a > max_abs) max_abs = a;
    }
    return max_abs != 0u;
}

}

int main() {
    std::printf("=== qwen35moe EXL3 mul24 routed experts (GPU) ===\n");
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    std::error_code ec;
    const fs::path root =
        fs::temp_directory_path(ec) / ("shelf_moe_exl3_" + std::to_string(::getpid()));
    fs::remove_all(root, ec);
    exl3_moe_fixture::Fixture f;
    if (!exl3_moe_fixture::write_fixture(f, root / "exl3", false, true)) {
        std::printf("FAIL: fixture write\n");
        return 1;
    }
    auto arena_result = shelf::gpu::GpuArena::create(0, 2ull * 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) return 1;
    shelf::gpu::GpuArena arena = arena_result.release();

    auto loaded = moe::load_qwen35moe_weights((root / "exl3").string(), arena, stream);
    if (!loaded.ok()) {
        std::printf("FAIL: load: %s\n", loaded.status().message().c_str());
        return 1;
    }
    moe::Qwen35MoeModelWeights& weights = loaded.value();
    check(moe::ffn_uses_exl3_experts(weights.layers[0].ffn), "the FFN carries EXL3 experts");
    for (const auto& layer : weights.layers) {
        const auto& ffn = layer.ffn;
        check(ffn.expert_gate.encoding == shelf::weights::MatrixEncoding::Exl3 &&
                  ffn.expert_up.encoding == shelf::weights::MatrixEncoding::Exl3 &&
                  ffn.expert_w2.encoding == shelf::weights::MatrixEncoding::Exl3,
              "gate, up and down are all EXL3 planes");
        check(ffn.expert_w13.encoding == shelf::weights::MatrixEncoding::Bf16 &&
                  ffn.expert_w13.codes.ndim() == 0u,
              "no fused MXFP4 plane is materialized");
        check(ffn.expert_gate.experts == 4u && ffn.expert_up.experts == 4u &&
                  ffn.expert_w2.experts == 4u,
              "every plane carries the plan's expert count");
        check(ffn.expert_gate.rows == exl3_moe_fixture::kRoutedIntermediate && ffn.expert_gate.cols == 256u &&
                  ffn.expert_up.rows == exl3_moe_fixture::kRoutedIntermediate && ffn.expert_up.cols == 256u &&
                  ffn.expert_w2.rows == 256u && ffn.expert_w2.cols == exl3_moe_fixture::kRoutedIntermediate,
              "gate/up/down geometry follows the MoE config");
        check(ffn.expert_gate.exl3_ka == exl3_moe_fixture::kGateKa &&
                  ffn.expert_up.exl3_ka == exl3_moe_fixture::kUpKa && ffn.expert_up.exl3_half,
              "gate and up keep their own bit rates");
        check(ffn.expert_gate.codes.data<void>() != ffn.expert_up.codes.data<void>() &&
                  ffn.expert_gate.exl3_suh.data<void>() != ffn.expert_up.exl3_suh.data<void>() &&
                  ffn.expert_gate.exl3_svh.data<void>() != ffn.expert_up.exl3_svh.data<void>(),
              "gate and up own separate trellis, suh and svh planes");
        for (uint32_t expert = 0; expert < ffn.expert_gate.experts; ++expert) {
            uint16_t gate = 0;
            uint16_t up = 0;
            const size_t offset = static_cast<size_t>(expert) * ffn.expert_gate.rows;
            check(hipMemcpy(&gate, ffn.expert_gate.exl3_svh.data<uint16_t>() + offset,
                            sizeof(gate), hipMemcpyDeviceToHost) == hipSuccess &&
                      hipMemcpy(&up, ffn.expert_up.exl3_svh.data<uint16_t>() + offset,
                                sizeof(up), hipMemcpyDeviceToHost) == hipSuccess,
                  "read per-expert rotation scales");
            check(gate == exl3_moe_fixture::f16_bits(0.5f + ((200u + expert) % 7u) * 0.125f) &&
                      up == exl3_moe_fixture::f16_bits(0.5f + ((300u + expert) % 7u) * 0.125f),
                  "gate and up retain their source scale at each expert offset");
        }
        const auto gate_slot = shelf::qwen_backbone::make_weight_slot(ffn.expert_gate);
        const auto up_slot = shelf::qwen_backbone::make_weight_slot(ffn.expert_up);
        check(ffn.expert_w2.exl3_rate_blocks.ndim() == 1u && ffn.expert_w2.codes_batch_stride_bytes == 0,
              "expert ごとの可変長トレリスを保持する");
        const auto down_slot = shelf::qwen_backbone::make_weight_slot(ffn.expert_w2);
        check(shelf::execution::validate_host_weight_slot(gate_slot, 0u).ok() &&
                  shelf::execution::validate_host_weight_slot(up_slot, 0u).ok() &&
                  shelf::execution::validate_host_weight_slot(down_slot, 0u).ok(),
              "all three rank-3 EXL3 slots pass the host contract");
    }
    check(moe::validate_qwen35moe_weights(weights, f.config).ok(), "weight invariants hold");

    {
        auto plan = moe::build_moe_expert_group_plan(f.config, 0u);
        auto reader_result = shelf::qwen_hybrid::open_quantized_model_reader(
            (root / "exl3").string(), moe::moe_layer_logical_names(plan.value()), false);
        if (!reader_result.ok()) {
            check(false, "reader for the TP rejection probe");
        } else {
            auto wide = f.config;
            wide.ffn.moe_intermediate_size = 256u;
            auto tp2 = moe::build_moe_expert_group_plan(wide, 0u, 2u, 0u);
            if (!tp2.ok()) {
                std::fprintf(stderr, "fixture TP plan: %s\n", tp2.status().message().c_str());
                return 1;
            }
            auto rejected = moe::load_moe_expert_group(reader_result.value(), tp2.value(),
                                                       arena, stream);
            check(!rejected.ok(), "an EXL3 tensor split along TP is rejected");
            if (!rejected.ok())
                check(std::string(rejected.status().message()).find("TP=1") != std::string::npos,
                      "the rejection names the supported configuration");
        }
    }

    auto lowered = moe::lower_qwen35_moe_to_primitives(f.config, weights);
    if (!lowered.ok()) {
        std::printf("FAIL: lower: %s\n", lowered.status().message().c_str());
        return 1;
    }
    std::size_t grouped = 0;
    for (const auto& node : lowered.value().graph.nodes)
        if (rt::primitive_kind_of(node.node) == rt::PrimitiveKind::MOE_GROUPED_LINEAR) ++grouped;
    check(grouped == 3u * f.config.num_hidden_layers,
          "each layer lowers to separate gate, up and down grouped projections");
    const auto& slots = lowered.value().weights;
    const rt::WeightTableView view{slots.data(), slots.size()};
    auto built = rt::build_program(lowered.value().graph, view, rt::RowBucket::R16,
                                   rt::ExecutionClass::DECODE, rt::ProgramBuildOptions{});
    if (!built.ok()) {
        std::printf("FAIL: build_program: %s\n", built.status().message().c_str());
        return 1;
    }
    check(dispatch_count(built.value(), rt::KernelId::LINEAR_EXL3_INT8_GROUPED) ==
                  3u * f.config.num_hidden_layers,
          "production program dispatches three grouped mul24 projections per layer");
    check(dispatch_count(built.value(), rt::KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF) == 0u,
          "no MXFP4 activation quantization appears in the EXL3 path");

    exl3_moe_fixture::Fixture mcg;
    if (!exl3_moe_fixture::write_fixture(mcg, root / "mcg", true)) {
        check(false, "mcg fixture write");
    } else {
        auto rejected = moe::load_qwen35moe_weights((root / "mcg").string(), arena, stream);
        check(!rejected.ok(), "an MCG codebook checkpoint is rejected");
        if (!rejected.ok())
            check(std::string(rejected.status().message()).find("mcg codebook") !=
                      std::string::npos,
                  "the MCG rejection names the unsupported codebook");
    }

    auto model_result = shelf::models::LoadedModel::load((root / "exl3").string(), arena, stream);
    if (!model_result.ok()) {
        std::printf("FAIL: LoadedModel::load: %s\n", model_result.status().message().c_str());
        return 1;
    }
    shelf::models::LoadedModel model = model_result.release();
    check(model.runs_grouped_experts(), "the EXL3 model loads through the normal entrypoint");
    const auto& tc = model.hybrid_config();
    const uint32_t page_tokens = 16u;
    const uint32_t max_tokens = 64u;
    const uint32_t num_pages = (max_tokens + page_tokens) / page_tokens + 8u;
    auto seq_pool = st::SequenceSlotPool::create(arena, 2u, num_pages + 8u);
    auto gdn_pool = st::GdnStatePool::create(arena, 2u, q35::make_qwen35_gdn_state_layout(tc));
    auto kv_pool = st::PagedKVPool::create(arena, num_pages, page_tokens, 2u,
                                          static_cast<uint32_t>(tc.num_key_value_heads),
                                          static_cast<uint32_t>(tc.attention_head_dim),
                                          shelf::kernel::KVCacheDType::BF16);
    if (!seq_pool.ok() || !gdn_pool.ok() || !kv_pool.ok()) {
        std::printf("FAIL: pool create\n");
        return 1;
    }
    auto seqs = seq_pool.release();
    auto gdns = gdn_pool.release();
    auto kvs = kv_pool.release();
    ::shelf::runtime::ExecutorConfig exec_config;
    exec_config.max_batch_rows = 16u;
    exec_config.max_scheduled_requests = 1u;
    exec_config.max_scheduled_output_rows = 1u;
    auto executor_result = shelf_test::create_model_executor(model, seqs, gdns, kvs, arena, exec_config);
    if (!executor_result.ok()) {
        std::printf("FAIL: create_executor: %s\n", executor_result.status().message().c_str());
        return 1;
    }
    ::shelf::runtime::Executor executor = executor_result.release();
    auto sequence_result = st::create_paged_sequence_state(seqs, gdns, kvs, max_tokens, stream);
    if (!sequence_result.ok()) {
        std::printf("FAIL: sequence create\n");
        return 1;
    }
    auto sequence = sequence_result.release();
    std::vector<rt::ScheduledRequest> requests;
    const std::vector<int32_t> prompt{3, 17, 41};
    auto prefill = ::shelf::runtime::execute_batch(executor, make_batch(sequence, requests, prompt.data(),
                                                           static_cast<uint32_t>(prompt.size())),
                                      stream);
    if (!prefill.ok()) {
        std::printf("FAIL: prefill: %s\n", prefill.status().message().c_str());
        return 1;
    }
    auto pre = prefill.release();
    check(hidden_finite(pre), "a real EXL3 prefill produces finite nonzero hidden rows");
    int32_t next = 5;
    if (pre.sampled_tokens.ndim() > 0u && pre.sampled_tokens.dim(0) > 0u)
        (void)hipMemcpy(&next, pre.sampled_tokens.data<int32_t>(), sizeof(next),
                        hipMemcpyDeviceToHost);
    const int32_t decode_token = next;
    auto decode = ::shelf::runtime::execute_batch(executor, make_batch(sequence, requests, &decode_token, 1u),
                                     stream);
    if (!decode.ok()) {
        std::printf("FAIL: decode: %s\n", decode.status().message().c_str());
        return 1;
    }
    auto dec = decode.release();
    check(hidden_finite(dec), "a real EXL3 decode step produces finite nonzero hidden rows");
    (void)st::release_paged_sequence_state(sequence, stream);
    check(::shelf::runtime::executor_shutdown(executor).ok(), "executor shutdown");

    {
        exl3_moe_fixture::Fixture ov_fix;
        if (!exl3_moe_fixture::write_fixture(ov_fix, root / "exl3_ov", false, false, true)) {
            check(false, "overlap fixture write");
        } else {
            auto ov_model_res = shelf::models::LoadedModel::load((root / "exl3_ov").string(), arena, stream);
            check(ov_model_res.ok(), "overlap model load");
            if (ov_model_res.ok()) {
                shelf::models::LoadedModel ov_model = ov_model_res.release();
                const auto& ov_tc = ov_model.hybrid_config();
                const uint32_t ov_tokens = 256u;
                const uint32_t ov_pages = (ov_tokens + page_tokens) / page_tokens + 16u;
                auto ov_seqs = st::SequenceSlotPool::create(arena, 2u, ov_pages + 8u);
                auto ov_gdns = st::GdnStatePool::create(arena, 2u, q35::make_qwen35_gdn_state_layout(ov_tc));
                auto ov_kvs = st::PagedKVPool::create(
                    arena, ov_pages, page_tokens, 2u,
                    static_cast<uint32_t>(ov_tc.num_key_value_heads),
                    static_cast<uint32_t>(ov_tc.attention_head_dim),
                    shelf::kernel::KVCacheDType::BF16);
                check(ov_seqs.ok() && ov_gdns.ok() && ov_kvs.ok(), "overlap pools create");
                if (ov_seqs.ok() && ov_gdns.ok() && ov_kvs.ok()) {
                    auto sq = ov_seqs.release();
                    auto gd = ov_gdns.release();
                    auto kv = ov_kvs.release();
                    ::shelf::runtime::ExecutorConfig ov_cfg;
                    ov_cfg.max_batch_rows = ov_tokens;
                    ov_cfg.max_scheduled_requests = 1u;
                    ov_cfg.max_scheduled_output_rows = ov_tokens;
                    auto ov_ex_res = shelf_test::create_model_executor(ov_model, sq, gd, kv, arena, ov_cfg);
                    check(ov_ex_res.ok(), "overlap executor create");
                    if (ov_ex_res.ok()) {
                        auto ov_ex = ov_ex_res.release();
                        std::vector<int32_t> ov_prompt(ov_tokens);
                        for (uint32_t i = 0u; i < ov_tokens; ++i)
                            ov_prompt[i] = static_cast<int32_t>((i * 29u + 7u) % 1024u);
                        auto run_prefill = [&](bool enable_overlap, bool disable_overlap, std::vector<uint16_t>& out_h) -> bool {
                            if (enable_overlap) ::setenv("SHELF_MOE_SHARED_OVERLAP", "1", 1);
                            else ::unsetenv("SHELF_MOE_SHARED_OVERLAP");
                            if (disable_overlap) ::setenv("SHELF_DISABLE_MOE_SHARED_OVERLAP", "1", 1);
                            else ::unsetenv("SHELF_DISABLE_MOE_SHARED_OVERLAP");
                            auto sres = st::create_paged_sequence_state(sq, gd, kv, ov_tokens + 16u, stream);
                            if (!sres.ok()) return false;
                            auto s = sres.release();
                            std::vector<rt::ScheduledRequest> reqs;
                            auto batch = make_batch(s, reqs, ov_prompt.data(), ov_tokens);
                            reqs[0].num_output_rows = ov_tokens;
                            batch.requests = reqs;
                            auto res = ::shelf::runtime::execute_batch(ov_ex, batch, stream);
                            if (!res.ok()) {
                                (void)st::release_paged_sequence_state(s, stream);
                                return false;
                            }
                            auto out = res.release();
                            const bool fin = hidden_finite(out);
                            const std::size_t cols = static_cast<std::size_t>(out.token_hidden.dim(1));
                            out_h.resize(static_cast<std::size_t>(out.num_token_rows) * cols);
                            const bool copied = hipMemcpy(out_h.data(), out.token_hidden.data(),
                                                          out_h.size() * sizeof(uint16_t),
                                                          hipMemcpyDeviceToHost) == hipSuccess;
                            (void)st::release_paged_sequence_state(s, stream);
                            return fin && copied;
                        };
                        std::vector<uint16_t> h_serial, h_disabled, h_overlap;
                        const bool ok_serial = run_prefill(false, false, h_serial);
                        check(ov_ex.moe_aux.stream == nullptr, "default serial run uses the main stream");
                        const bool ok_disabled = run_prefill(true, true, h_disabled);
                        check(ov_ex.moe_aux.stream == nullptr, "disable flag overrides opt-in overlap");
                        const bool ok_overlap = run_prefill(true, false, h_overlap);
                        check(ov_ex.moe_aux.stream != nullptr, "opt-in shared expert uses an auxiliary stream");
                        ::unsetenv("SHELF_MOE_SHARED_OVERLAP");
                        ::unsetenv("SHELF_DISABLE_MOE_SHARED_OVERLAP");
                        check(ok_serial && ok_disabled && ok_overlap,
                              "256-row EXL3 MoE prefill serial and overlap succeed");
                        check(h_serial == h_disabled && h_serial == h_overlap && !h_serial.empty(),
                              "256-row EXL3 MoE prefill aux-stream shared overlap matches serial bit-for-bit");
                        check(::shelf::runtime::executor_shutdown(ov_ex).ok(), "overlap executor shutdown");
                        check(ov_ex.moe_aux.stream == nullptr, "executor released auxiliary stream");
                    }
                }
            }
        }
    }

    fs::remove_all(root, ec);
    std::printf("%s: %d failures\n", failed == 0 ? "PASS" : "FAIL", failed);
    return failed == 0 ? 0 : 1;
}
