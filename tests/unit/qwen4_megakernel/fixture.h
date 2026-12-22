#pragma once

#include "support/test_harness.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/models/qwen4/model/megakernel_dispatch.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/gdn_state_layout.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/runtime/spec/spec_verify_options.h>
#include <shelf/models/qwen4/model/direct_forward.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/megakernel_eligibility.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/runtime/exl3_dense_workspace.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace qwen4_megakernel_test {

inline shelf_test::TestContext context;

inline void check(bool condition, const char* message) {
    context.check(condition, message);
}

inline void report_allocation_failure(int device, size_t bytes, const char* error) {
    auto scope = shelf::gpu::ScopedDevice::create(device);
    size_t free = 0, total = 0;
    const auto info = scope.ok() ? hipMemGetInfo(&free, &total) : hipErrorInvalidDevice;
    std::fprintf(stderr, "GPU %d allocation of %zu bytes failed: %s, VRAM free=%zu total=%zu (hipMemGetInfo: %s)\n",
                 device, bytes, error, free, total, hipGetErrorString(info));
}

inline auto create_test_arena(int device, size_t bytes) {
    auto result = shelf::gpu::GpuArena::create(device, bytes);
    if (!result.ok()) report_allocation_failure(device, bytes, result.status().message().c_str());
    return result;
}

inline auto allocate_test_buffer(shelf::gpu::GpuArena& arena, size_t bytes, size_t alignment) {
    auto result = arena.allocate_aligned(bytes, alignment);
    if (!result.ok()) {
        report_allocation_failure(arena.device(), bytes, result.status().message().c_str());
        std::abort();
    }
    return result;
}

inline bool check_allocation(hipError_t error, size_t bytes) {
    if (error == hipSuccess) return true;
    int device = -1;
    (void)hipGetDevice(&device);
    report_allocation_failure(device, bytes, hipGetErrorString(error));
    return false;
}

namespace q35 = shelf::runtime;
namespace q4 = shelf::qwen4::exp;
namespace rt = shelf::runtime;
namespace st = shelf::state;

template <typename T>
shelf::Result<shelf::gpu::Tensor> upload_tensor(shelf::gpu::GpuArena& arena,
                                                const std::vector<size_t>& shape,
                                                const std::vector<T>& host) {
    size_t elems = 1u;
    for (size_t d : shape) elems *= d;
    if (host.size() != elems) {
        return shelf::Status::invalid_argument("host size mismatch", __FILE__, __LINE__);
    }
    std::vector<size_t> strides(shape.size(), 1u);
    for (size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    auto view = allocate_test_buffer(arena, elems * sizeof(T), 256u);
    if (!view.ok()) return view.status();
    auto t = shelf::gpu::Tensor::create<T>(view.value(), shape, strides);
    if (!t.ok()) return t.status();
    if (hipMemcpy(t.value().template data<void>(), host.data(), elems * sizeof(T), hipMemcpyHostToDevice) !=
        hipSuccess) {
        return shelf::Status::hip_error("upload_tensor hipMemcpy", "copy failed", __FILE__, __LINE__);
    }
    return t;
}

inline shelf::qwen4::Qwen4DirectOptions make_qwen4_direct_opts(
    uint32_t max_context_tokens,
    uint32_t max_batch_rows = 64u,
    uint32_t max_output_rows = 64u,
    std::span<const uint32_t> hidden_taps = {}) {
    shelf::qwen4::Qwen4DirectOptions opts;
    opts.max_context_tokens = max_context_tokens;
    opts.max_batch_rows = max_batch_rows;
    opts.max_output_rows = max_output_rows;
    opts.hidden_taps = hidden_taps;
    return opts;
}

inline void apply_direct_build(
    shelf::runtime::ExecutorModelInput& input,
    shelf::runtime::ExecutorConfig& ec,
    const shelf::qwen4::Qwen4DirectBuildResult& built) {
    input.lowered.weights = built.weights;
    input.lowered.parameters = built.parameters;
    ec.direct_forward = built.hooks;
}

void test_batch_qsa_sparse_over_512_blocks_parity(
    const char* tag,
    uint32_t num_seqs,
    uint32_t verify_seqs,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    bool test_boundaries = false);
void test_verify_tp2_allreduce_f32_precision(hipStream_t stream);
void test_tp4_allreduce_f32_precision_and_p2p(hipStream_t stream);
void run_batch_decode_parity_suite(
    shelf::gpu::GpuArena& arena,
    const char* tag,
    uint32_t m_rows,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream);
void run_multi_verify_parity_suite(
    shelf::gpu::GpuArena& arena,
    const char* tag,
    uint32_t num_reqs,
    uint32_t m_rows,
    shelf::kernel::KVCacheDType kv_dtype,
    shelf::kernel::RotG4KVCacheFormat rot_fmt,
    hipStream_t stream,
    const std::vector<uint32_t>& tap_layers = {},
    bool hybrid_hc = false, uint32_t bits = 4u);
void run_verify_parity_suite(const char* tag,
                             uint32_t m_rows,
                             shelf::kernel::KVCacheDType kv_dtype,
                             shelf::kernel::RotG4KVCacheFormat rot_fmt,
                             hipStream_t stream,
                             bool hybrid_hc = false,
                             uint32_t prefill_len = 4u,
                             const std::vector<uint32_t>& tap_layers = {});
void test_verify_qsa_batch_size_invariance(hipStream_t stream);
void test_int8_w32_embed_tokens_megakernel(hipStream_t stream);
void apply_hybrid_hc_bf16_int8_w32_weights(
    shelf::gpu::GpuArena& arena,
    const shelf::qwen4::Qwen4TextConfig& cfg,
    q4::Qwen4ExpRankWeights& weights,
    std::mt19937& rng,
    float bf16_scale = 0.004f);
void test_hybrid_hc_bf16_int8_w32_megakernel(hipStream_t stream);
void test_qsa_long_context_rope_and_over_512_blocks(hipStream_t stream);
void test_qsa_compacted_rotg4_long_context_parity(hipStream_t stream, uint32_t k_bits);
void test_contract_fallbacks_result_and_vram_cleanup(hipStream_t stream);
void test_eligibility_contract();
void run_parity_suite(const char* tag,
                      uint32_t exl3_ka, bool exl3_half,
                      shelf::kernel::KVCacheDType kv_dtype,
                      shelf::kernel::RotG4KVCacheFormat rot_fmt,
                      bool measure_perf,
                      hipStream_t stream,
                      bool mixed_grouped_exl3 = false,
                      float rope_attention_factor = 1.0f,
                      bool use_alt_rope_positions = false,
                      float rms_norm_eps = 1e-6f,
                      bool enable_cvec = false);
void test_wide_hidden_and_tap_rejection(hipStream_t stream);
void test_invalid_token_id_bounds(hipStream_t stream);
void apply_qwen4_config(shelf::runtime::ExecutorConfig& ec,
                        const shelf::qwen4::Qwen4TextConfig& cfg,
                        const q4::Qwen4ExpRankWeights& weights);
shelf::qwen4::Qwen4TextConfig make_qwen4_35b_synthetic_config(uint32_t vocab_size);
shelf::weights::MatrixWeight make_bf16_matrix_gpu(shelf::gpu::GpuArena& arena,
                                                   uint32_t rows, uint32_t cols,
                                                   std::mt19937& rng, float scale);
shelf::weights::MatrixWeight make_int8_w32_matrix_gpu(shelf::gpu::GpuArena& arena,
                                                       uint32_t rows, uint32_t cols,
                                                       std::mt19937& rng);
rt::ScheduledBatch make_batch(st::PagedSequenceState& seq,
                              std::vector<rt::ScheduledRequest>& requests,
                              const std::vector<int32_t>& tokens);
void build_synthetic_weights(shelf::gpu::GpuArena& arena,
                             const shelf::qwen4::Qwen4TextConfig& cfg,
                             uint32_t exl3_ka, bool exl3_half,
                             q4::Qwen4ExpRankWeights& weights,
                             std::mt19937& rng,
                             bool mixed_grouped_exl3 = false);

}
