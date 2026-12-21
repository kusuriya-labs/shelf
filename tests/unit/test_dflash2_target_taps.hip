#include "support/model_executor.h"
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/runtime/executor.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <hip/hip_runtime.h>


#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static uint32_t count_attention_layers(const shelf::qwen35::Qwen35TextConfig& tc) {
    uint32_t n = 0;
    for (int lt : tc.layer_types) {
        if (lt != 0) ++n;
    }
    return n;
}

static ::shelf::scheduling::ScheduledBatch make_batch(
    shelf::state::PagedSequenceState& sequence,
    std::vector<::shelf::scheduling::ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t prefix_tokens,
    uint32_t output_rows) {
    ::shelf::scheduling::ScheduledRequest req;
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = num_tokens == 1u ? shelf::runtime::ExecutionClass::DECODE
                                           : shelf::runtime::ExecutionClass::PREFILL;
    req.token_begin = 0u;
    req.num_tokens = num_tokens;
    req.prefix_tokens = prefix_tokens;
    req.compute_logits = true;
    req.sample = true;
    req.num_output_rows = output_rows;
    requests.clear();
    requests.push_back(req);
    ::shelf::scheduling::ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests = num_tokens == 1u ? 1u : 0u;
    batch.num_verify_requests = 0u;
    batch.num_prefill_requests = num_tokens == 1u ? 0u : 1u;
    return batch;
}

struct Captured {
    std::vector<uint8_t> bytes;
    uint32_t row_stride = 0;
    uint32_t feature_count = 0;
    uint32_t rows = 0;
};

int main() {
    const char* target_dir = std::getenv("SHELF_MODEL_DIR_DFLASH2_TARGET");
    if (target_dir == nullptr || target_dir[0] == '\0') {
        std::printf("SKIP: set SHELF_MODEL_DIR_DFLASH2_TARGET\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    std::array<uint32_t, ::shelf::runtime::kMaxTargetHiddenTaps> taps{};
    uint32_t tap_count = 0;
    {
        const char* dflash_dir = std::getenv("SHELF_MODEL_DIR_DFLASH2");
        if (dflash_dir != nullptr && dflash_dir[0] != '\0') {
            auto cfg = ::shelf::runtime::read_dflash2_config(dflash_dir);
            if (cfg.ok() && cfg.value().num_target_layer_ids <= taps.size()) {
                for (std::size_t i = 0; i < cfg.value().num_target_layer_ids; ++i) {
                    taps[i] = static_cast<uint32_t>(cfg.value().target_layer_ids[i]);
                }
                tap_count = static_cast<uint32_t>(cfg.value().num_target_layer_ids);
            }
        }
        if (tap_count == 0u) {
            taps = {5u, 19u, 33u, 47u, 61u};
            tap_count = 5u;
        }
    }

    auto arena_result = shelf::gpu::GpuArena::create(0, 30ull * 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("SKIP: arena (%s)\n", arena_result.status().message().c_str());
        return 77;
    }
    shelf::gpu::GpuArena arena = arena_result.release();
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        return 1;
    }

    auto model_result = shelf::qwen35::Qwen35Model::load_from_safetensors(target_dir, arena,
                                                                       stream);
    check(model_result.ok(), "model load: " +
                                 (model_result.ok() ? ""
                                                    : model_result.status().message()));
    if (!model_result.ok()) {
        std::printf("test_dflash2_target_taps: failed=%d\n", g_fail);
        return 1;
    }
    shelf::qwen35::Qwen35Model model = model_result.release();
    const shelf::qwen35::Qwen35TextConfig& tc = model.text_config();

    uint32_t max_tap = 0;
    for (uint32_t t = 0; t < tap_count; ++t) max_tap = taps[t] > max_tap ? taps[t] : max_tap;
    if (tc.num_hidden_layers <= max_tap) {
        std::printf("SKIP: model has %zu layers, tap %u out of range\n",
                    tc.num_hidden_layers, max_tap);
        return 77;
    }

    {
        auto direct_off = shelf::qwen35::build_qwen35_direct_forward(tc, model.weights());
        check(direct_off.ok(), "direct build (no taps)");
        if (direct_off.ok()) {
            check(direct_off.value().hooks.plan_spec.external_output_count == 4u,
                  "no-tap direct keeps 4 external outputs");
        }
    }

    {
        shelf::qwen35::Qwen35DirectOptions options;
        options.hidden_taps = std::span<const uint32_t>(taps.data(), tap_count);
        auto direct_on = shelf::qwen35::build_qwen35_direct_forward(tc, model.weights(), options);
        check(direct_on.ok(), "direct build (taps): " +
                                  (direct_on.ok() ? "" : direct_on.status().message()));
        if (!direct_on.ok()) {
            std::printf("test_dflash2_target_taps: failed=%d\n", g_fail);
            return 1;
        }
        check(direct_on.value().hooks.plan_spec.external_output_count == 4u + tap_count,
              "tap direct build adds one external output per tap");
    }

    const uint32_t kv_heads = static_cast<uint32_t>(tc.num_key_value_heads);
    const uint32_t head_dim = static_cast<uint32_t>(tc.attention_head_dim);
    const uint32_t num_attn_layers = count_attention_layers(tc);
    const uint32_t page_tokens = 16u;
    const uint32_t max_tokens = 32u;
    const uint32_t num_pages = ceil_div(max_tokens + 16u, page_tokens) + 8u;

    auto seq_pool_result = shelf::state::SequenceSlotPool::create(arena, 2u, num_pages + 8u);
    auto gdn_pool_result = shelf::state::GdnStatePool::create(
        arena, 2u, shelf::qwen35::make_qwen35_gdn_state_layout(tc));
    auto kv_pool_result = shelf::state::PagedKVPool::create(
        arena, num_pages, page_tokens, num_attn_layers, kv_heads, head_dim,
        shelf::kernel::KVCacheDType::BF16);
    check(seq_pool_result.ok() && gdn_pool_result.ok() && kv_pool_result.ok(),
          "pool create");
    if (!seq_pool_result.ok() || !gdn_pool_result.ok() || !kv_pool_result.ok()) {
        std::printf("test_dflash2_target_taps: failed=%d\n", g_fail);
        return 1;
    }
    shelf::state::SequenceSlotPool seq_pool = seq_pool_result.release();
    shelf::state::GdnStatePool gdn_pool = gdn_pool_result.release();
    shelf::state::PagedKVPool kv_pool = kv_pool_result.release();

    std::vector<int32_t> prompt(max_tokens);
    for (uint32_t i = 0; i < max_tokens; ++i) {
        prompt[i] = static_cast<int32_t>(100u + (i * 37u + 11u) % 2000u);
    }

    std::vector<int32_t> off_tokens;
    {
        ::shelf::runtime::ExecutorConfig ec;
        ec.max_batch_rows = max_tokens;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        auto exec_result =
            shelf_test::create_model_executor(model, seq_pool, gdn_pool, kv_pool, arena, ec);
        check(exec_result.ok(), "create executor (no taps): " +
                                    (exec_result.ok() ? ""
                                                      : exec_result.status().message()));
        if (exec_result.ok()) {
            ::shelf::runtime::Executor ex = exec_result.release();
            for (const auto& tap : ex.dflash_target_hidden) {
                check(tap.ndim() == 0u, "no tap buffers without taps");
            }
            auto seq_result = shelf::state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_tokens + 16u, stream);
            check(seq_result.ok(), "sequence create (no taps)");
            if (seq_result.ok()) {
                shelf::state::PagedSequenceState seq = seq_result.release();
                std::vector<::shelf::scheduling::ScheduledRequest> requests;
                ::shelf::scheduling::ScheduledBatch batch = make_batch(
                    seq, requests, prompt.data(), max_tokens, 0u, 1u);
                auto executed = ::shelf::runtime::execute_batch(ex, batch, stream);
                check(executed.ok(), "execute (no taps): " +
                                         (executed.ok() ? ""
                                                        : executed.status().message()));
                if (executed.ok()) {
                    ::shelf::runtime::BatchExecutionOutput out = executed.release();
                    off_tokens.resize(out.sampled_tokens.dim(0));
                    if (!off_tokens.empty()) {
                        check(hipMemcpy(off_tokens.data(),
                                        out.sampled_tokens.data<int32_t>(),
                                        off_tokens.size() * sizeof(int32_t),
                                        hipMemcpyDeviceToHost) == hipSuccess,
                              "sampled tokens copy (no taps)");
                    }
                }
                (void)shelf::state::release_paged_sequence_state(seq, stream);
            }
            const shelf::Status st = ::shelf::runtime::executor_shutdown(ex);
            check(st.ok(), "executor shutdown (no taps): " + st.message());
        }
    }

    {
        ::shelf::runtime::ExecutorConfig ec;
        ec.max_batch_rows = max_tokens;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 1u;
        ec.target_hidden_taps = taps;
        ec.target_hidden_tap_count = tap_count;
        auto exec_result =
            shelf_test::create_model_executor(model, seq_pool, gdn_pool, kv_pool, arena, ec);
        check(exec_result.ok(), "create executor (taps): " +
                                    (exec_result.ok() ? ""
                                                      : exec_result.status().message()));
        if (!exec_result.ok()) {
            std::printf("test_dflash2_target_taps: failed=%d\n", g_fail);
            return 1;
        }
        ::shelf::runtime::Executor ex = exec_result.release();

        const uint32_t hidden = static_cast<uint32_t>(tc.hidden_size);
        for (uint32_t t = 0; t < tap_count; ++t) {
            const auto& tap = ex.dflash_target_hidden[t];
            check(tap.ndim() == 2u && tap.dim(0) >= max_tokens && tap.dim(1) == hidden,
                  "tap buffer shape " + std::to_string(t));
        }

        const uint32_t sizes[] = {32u, 8u, 1u};
        std::vector<std::vector<uint8_t>> ref_taps(tap_count);
        for (uint32_t si = 0; si < 3u; ++si) {
            const uint32_t n = sizes[si];
            auto seq_result = shelf::state::create_paged_sequence_state(
                seq_pool, gdn_pool, kv_pool, max_tokens + 16u, stream);
            check(seq_result.ok(), "sequence create (taps)");
            if (!seq_result.ok()) continue;
            shelf::state::PagedSequenceState seq = seq_result.release();

            std::vector<::shelf::scheduling::ScheduledRequest> requests;
            ::shelf::scheduling::ScheduledBatch batch =
                make_batch(seq, requests, prompt.data(), n, 0u, 1u);
            auto executed = ::shelf::runtime::execute_batch(ex, batch, stream);
            check(executed.ok(), "execute (taps, n=" + std::to_string(n) +
                                     "): " +
                                     (executed.ok() ? "" : executed.status().message()));
            if (executed.ok()) {
                ::shelf::runtime::BatchExecutionOutput out = executed.release();
                if (n == 32u) {
                    std::vector<int32_t> on_tokens(out.sampled_tokens.dim(0));
                    if (!on_tokens.empty()) {
                        check(hipMemcpy(on_tokens.data(),
                                        out.sampled_tokens.data<int32_t>(),
                                        on_tokens.size() * sizeof(int32_t),
                                        hipMemcpyDeviceToHost) == hipSuccess,
                              "sampled tokens copy (taps)");
                    }
                    check(on_tokens.size() == off_tokens.size(),
                          "sampled token count matches taps OFF");
                    if (on_tokens.size() == off_tokens.size()) {
                        check(std::memcmp(on_tokens.data(), off_tokens.data(),
                                          on_tokens.size() * sizeof(int32_t)) == 0,
                              "sampled tokens match taps OFF");
                    }
                }
            }

            const std::size_t tap_stride = static_cast<std::size_t>(hidden) * 2u;
            for (uint32_t t = 0; t < tap_count; ++t) {
                const auto* tap_base =
                    ex.dflash_target_hidden[t].data<shelf::bf16_t>();
                std::vector<uint8_t> tap_host(static_cast<std::size_t>(n) * tap_stride);
                if (!tap_host.empty()) {
                    check(hipMemcpy(tap_host.data(), tap_base, tap_host.size(),
                                    hipMemcpyDeviceToHost) == hipSuccess,
                          "tap readback " + std::to_string(t));
                }
                bool any_nonzero = false;
                for (uint8_t b : tap_host) {
                    if (b != 0u) {
                        any_nonzero = true;
                        break;
                    }
                }
                check(any_nonzero, "tap " + std::to_string(t) + " is non-zero (n=" + std::to_string(n) + ")");
                if (si == 0u) {
                    ref_taps[t] = std::move(tap_host);
                } else if (!ref_taps[t].empty()) {
                    check(std::memcmp(ref_taps[t].data(), tap_host.data(), tap_host.size()) == 0,
                          "tap " + std::to_string(t) + " prefix rows match (n=" + std::to_string(n) + ")");
                }
            }

            (void)shelf::state::release_paged_sequence_state(seq, stream);
        }

        const shelf::Status st = ::shelf::runtime::executor_shutdown(ex);
        check(st.ok(), "executor shutdown (taps): " + st.message());
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    {
        const shelf::Status shutdown = arena.shutdown();
        check(shutdown.ok(), "arena shutdown: " + shutdown.message());
    }

    std::printf("test_dflash2_target_taps: failed=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
