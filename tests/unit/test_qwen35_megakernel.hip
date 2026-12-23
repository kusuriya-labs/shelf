#include "support/test_harness.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/qwen35/kernels/megakernel.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen35/model/megakernel_dispatch.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/quantization/fp8/fp8_native.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/runtime/spec/spec_verify_options.h>

#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

shelf_test::TestContext g_ctx;

void check(bool cond, const char* msg) {
    g_ctx.check(cond, msg);
}

namespace q35 = shelf::qwen35;
namespace rt = shelf::runtime;
namespace st = shelf::state;
namespace ex = shelf::execution;

template <typename T>
shelf::Result<shelf::gpu::Tensor> upload_tensor(shelf::gpu::GpuArena& arena,
                                                const std::vector<size_t>& shape,
                                                const std::vector<T>& host) {
    size_t elems = 1u;
    for (size_t d : shape) elems *= d;
    std::vector<size_t> strides(shape.size(), 1u);
    for (size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    auto view = arena.allocate_aligned(elems * sizeof(T), 256u);
    if (!view.ok()) return view.status();
    auto t = shelf::gpu::Tensor::create<T>(view.value(), shape, strides);
    if (!t.ok()) return t.status();
    if (hipMemcpy(t.value().template data<void>(), host.data(), elems * sizeof(T),
                  hipMemcpyHostToDevice) != hipSuccess) {
        return shelf::Status::hip_error("upload_tensor", "hipMemcpy failed", __FILE__, __LINE__);
    }
    return t;
}

shelf::gpu::Tensor make_bf16_gpu(shelf::gpu::GpuArena& arena,
                                 const std::vector<size_t>& shape,
                                 std::mt19937& rng, float scale, float offset = 0.0f) {
    size_t n = 1u;
    for (size_t d : shape) n *= d;
    std::vector<uint16_t> host(n);
    for (size_t i = 0u; i < n; ++i) {
        const float v = offset +
                        (static_cast<float>(static_cast<int32_t>(rng() % 2001u) - 1000) * scale);
        host[i] = shelf::f32_to_bf16_rne(v);
    }
    return upload_tensor<uint16_t>(arena, shape, host).release();
}

shelf::weights::MatrixWeight make_bf16_matrix(shelf::gpu::GpuArena& arena,
                                              uint32_t rows, uint32_t cols,
                                              std::mt19937& rng, float scale) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.bf16 = make_bf16_gpu(arena, {rows, cols}, rng, scale);
    return w;
}

shelf::weights::MatrixWeight make_exl3_matrix(shelf::gpu::GpuArena& arena,
                                              uint32_t rows, uint32_t cols,
                                              uint32_t rate_x2,
                                              std::mt19937& rng, float svh_scale) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.exl3_ka = rate_x2 / 2u;
    w.exl3_half = (rate_x2 & 1u) != 0u;
    const size_t tile_words = 4u * rate_x2;
    const size_t n_tiles = rows / 16u;
    const size_t k_tiles = cols / 16u;
    const size_t total_words = n_tiles * k_tiles * tile_words;

    std::vector<uint32_t> codes(total_words);
    for (size_t i = 0u; i < total_words; ++i) codes[i] = rng();
    auto codes_t = upload_tensor<uint32_t>(arena, {k_tiles, n_tiles, tile_words}, codes).release();

    std::vector<uint16_t> suh(cols);
    std::vector<uint16_t> svh(rows);
    for (auto& s : suh) s = (rng() & 1u) ? 0x3c00u : 0xbc00u;
    for (auto& s : svh) {
        const float mag = svh_scale * (0.5f + static_cast<float>(rng() % 1001u) * 0.001f);
        const float val = (rng() & 1u) ? mag : -mag;
        s = static_cast<uint16_t>(__half_as_ushort(__float2half(val)));
    }
    std::vector<uint32_t> marker(1u, 0xDCD12Du);
    w.codes = codes_t;
    w.codes_row_stride_bytes = static_cast<uint32_t>(n_tiles * tile_words * sizeof(uint32_t));
    w.exl3_suh = upload_tensor<uint16_t>(arena, {cols}, suh).release();
    w.exl3_svh = upload_tensor<uint16_t>(arena, {rows}, svh).release();
    w.exl3_marker = upload_tensor<uint32_t>(arena, {1u}, marker).release();
    return w;
}

shelf::weights::MatrixWeight make_fp8_matrix(shelf::gpu::GpuArena& arena,
                                             uint32_t rows, uint32_t cols,
                                             std::mt19937& rng, float scale,
                                             uint32_t scale_block_k = 128u) {
    shelf::weights::MatrixWeight w;
    w.quant_spec = shelf::quantization::QuantSpecId::FP8_FINEGRAINED_F32_V1;
    w.compute_spec = shelf::quantization::ComputeSpecId::FP8_FINEGRAINED_W8A8_F32_BF16;
    w.encoding = shelf::weights::MatrixEncoding::Fp8Finegrained;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.weight_scale_group = scale_block_k;
    const uint32_t sn = rows / 128u;
    const uint32_t sk = cols / scale_block_k;
    std::vector<uint8_t> canon_codes(static_cast<size_t>(rows) * cols, 0u);
    std::vector<float> canon_scales(static_cast<size_t>(sn) * sk, 0.0f);
    std::vector<float> block_vals(static_cast<size_t>(128u) * scale_block_k);
    for (uint32_t bn = 0u; bn < sn; ++bn) {
        for (uint32_t bk = 0u; bk < sk; ++bk) {
            float peak = 0.0f;
            const float block_gain = scale * (0.5f + static_cast<float>(rng() % 1001u) * 0.001f);
            for (uint32_t idx = 0u; idx < 128u * scale_block_k; ++idx) {
                const float v = (static_cast<float>(static_cast<int32_t>(rng() % 2001u) - 1000) * 0.001f) * block_gain;
                block_vals[idx] = v;
                peak = std::max(peak, std::fabs(v));
            }
            const float s = peak > 0.0f ? (peak / 448.0f) : 1.0f;
            const float inv = 1.0f / s;
            canon_scales[static_cast<size_t>(bn) * sk + bk] = s;
            for (uint32_t r = 0u; r < 128u; ++r) {
                const size_t dst_row = static_cast<size_t>(bn * 128u + r) * cols + bk * scale_block_k;
                for (uint32_t c = 0u; c < scale_block_k; ++c) {
                    const float sv = block_vals[static_cast<size_t>(r) * scale_block_k + c] * inv;
                    canon_codes[dst_row + c] = static_cast<uint8_t>(
                        __hip_cvt_float_to_fp8(sv, __HIP_SATFINITE, __HIP_E4M3));
                }
            }
        }
    }
    shelf::quantization::fp8::Fp8BlockCanonicalView cv{};
    cv.batch = 1u;
    cv.n = rows;
    cv.padded_k = cols;
    cv.codes = canon_codes.data();
    cv.codes_bytes = canon_codes.size();
    cv.scale_n = sn;
    cv.scale_k = sk;
    cv.scale_block_k = scale_block_k;
    cv.scales = canon_scales.data();
    cv.scales_bytes = canon_scales.size() * sizeof(float);

    shelf::quantization::fp8::Fp8NativeHost native{};
    check(shelf::quantization::fp8::preshuffle_fp8_native(cv, native), "preshuffle_fp8_native");
    const size_t tiles = native.rows / 16u;
    std::vector<uint8_t> codes_vec(native.codes.get(), native.codes.get() + native.codes_bytes);
    std::vector<float> scales_vec(native.scales.get(), native.scales.get() + native.scale_count);
    w.codes = upload_tensor<uint8_t>(arena, {tiles, native.codes_row_stride_bytes}, codes_vec).release();
    w.scales = upload_tensor<float>(arena, {native.scale_n, native.scale_k}, scales_vec).release();
    w.codes_row_stride_bytes = static_cast<uint32_t>(native.codes_row_stride_bytes);
    w.scale_row_stride_bytes = static_cast<uint32_t>(native.scale_k * sizeof(float));
    w.storage_scale_stride_bytes = static_cast<uint32_t>(native.scale_k * sizeof(float));
    w.preshuffled = true;
    return w;
}

q35::Qwen35TextConfig make_synthetic_config(uint32_t vocab_size) {
    q35::Qwen35TextConfig cfg;
    cfg.declared_model_type = "qwen3_5";
    cfg.declared_text_model_type = "qwen3_5";
    cfg.vocab_size = vocab_size;
    cfg.hidden_size = 512u;
    cfg.ffn.intermediate_size = 1024u;
    cfg.num_hidden_layers = 4u;
    cfg.full_attention_interval = 4u;
    cfg.linear_num_key_heads = 4u;
    cfg.linear_num_value_heads = 12u;
    cfg.linear_key_head_dim = 128u;
    cfg.linear_value_head_dim = 128u;
    cfg.linear_conv_kernel_dim = 4u;
    cfg.num_attention_heads = 8u;
    cfg.num_key_value_heads = 2u;
    cfg.attention_head_dim = 256u;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000000.0f;
    cfg.partial_rotary_factor = 0.25f;
    cfg.layer_types = {0, 0, 0, 1};
    return cfg;
}

void build_synthetic_weights(shelf::gpu::GpuArena& arena,
                             const q35::Qwen35TextConfig& cfg,
                             q35::Qwen35ModelWeights& weights,
                             uint32_t rate_x2,
                             std::mt19937& rng) {
    const uint32_t H = static_cast<uint32_t>(cfg.hidden_size);
    const uint32_t Inter = static_cast<uint32_t>(cfg.ffn.intermediate_size);
    const uint32_t qkv_dim = static_cast<uint32_t>((2u * cfg.linear_num_key_heads + cfg.linear_num_value_heads) * 128u);
    const uint32_t val_dim = static_cast<uint32_t>(cfg.linear_num_value_heads * 128u);
    const uint32_t val_heads = static_cast<uint32_t>(cfg.linear_num_value_heads);
    const uint32_t q_dim = static_cast<uint32_t>(cfg.num_attention_heads * 256u);
    const uint32_t kv_dim = static_cast<uint32_t>(cfg.num_key_value_heads * 256u);

    weights.embed_tokens = make_bf16_matrix(arena, static_cast<uint32_t>(cfg.vocab_size), H, rng, 0.0005f);
    weights.lm_head = make_bf16_matrix(arena, static_cast<uint32_t>(cfg.vocab_size), H, rng, 0.0005f);
    weights.lm_head_tied = false;
    weights.final_norm_weight = make_bf16_gpu(arena, {H}, rng, 0.0001f, 0.0f);

    auto make_lin = [&](uint32_t r, uint32_t c) {
        if (rate_x2 == 0u) return make_fp8_matrix(arena, r, c, rng, 0.006f, 128u);
        if (rate_x2 == 1u) return make_fp8_matrix(arena, r, c, rng, 0.006f, 64u);
        return make_exl3_matrix(arena, r, c, rate_x2, rng, 0.004f);
    };

    weights.layers.resize(cfg.num_hidden_layers);
    for (uint32_t li = 0u; li < cfg.num_hidden_layers; ++li) {
        auto& lw = weights.layers[li];
        lw.is_gdn = (cfg.layer_types[li] == 0);
        lw.input_layernorm_weight = make_bf16_gpu(arena, {H}, rng, 0.0001f, 0.0f);
        lw.post_attention_layernorm_weight = make_bf16_gpu(arena, {H}, rng, 0.0001f, 0.0f);
        if (lw.is_gdn) {
            lw.attn_in_proj_qkv = make_lin(qkv_dim, H);
            lw.attn_in_proj_z = make_lin(val_dim, H);
            lw.attn_in_proj_b = make_bf16_matrix(arena, val_heads, H, rng, 0.00004f);
            lw.attn_in_proj_a = make_bf16_matrix(arena, val_heads, H, rng, 0.00004f);
            lw.attn_out_proj = make_lin(H, val_dim);
            lw.attn_conv1d_weight = make_bf16_gpu(arena, {qkv_dim, 4u}, rng, 0.0005f, 0.25f);
            std::vector<uint16_t> dt_host(val_heads);
            for (uint32_t h = 0u; h < val_heads; ++h) {
                dt_host[h] = shelf::f32_to_bf16_rne((h & 1u) == 0u ? -6.0f : 3.0f);
            }
            lw.attn_dt_bias = upload_tensor<uint16_t>(arena, {val_heads}, dt_host).release();
            lw.attn_A_log = make_bf16_gpu(arena, {val_heads}, rng, 0.0005f, -0.5f);
            lw.attn_norm_weight = make_bf16_gpu(arena, {128u}, rng, 0.0001f, 1.0f);
        } else {
            lw.attn_q_proj = make_lin(2u * q_dim, H);
            lw.attn_k_proj = make_lin(kv_dim, H);
            lw.attn_v_proj = make_lin(kv_dim, H);
            lw.attn_o_proj = make_lin(H, q_dim);
            lw.attn_q_norm_weight = make_bf16_gpu(arena, {256u}, rng, 0.0001f, 0.0f);
            lw.attn_k_norm_weight = make_bf16_gpu(arena, {256u}, rng, 0.0001f, 0.0f);
        }
        lw.ffn.gate = make_lin(Inter, H);
        lw.ffn.up = make_lin(Inter, H);
        lw.ffn.down = make_lin(H, Inter);
    }
}

void apply_qwen35_hooks(rt::ExecutorConfig& ec,
                        const q35::Qwen35TextConfig& cfg,
                        const q35::Qwen35ModelWeights& weights) {
    ec.rope.rotary_dim = 64u;
    ec.rope.legacy_theta = cfg.rope_theta;
    ec.kv.head_dim = 256u;
    ec.kv.kv_heads = static_cast<uint32_t>(cfg.num_key_value_heads);
    ec.kv.num_attention_layers = 1u;
    ec.gdn_key_heads = static_cast<uint32_t>(cfg.linear_num_key_heads);
    check(q35::qwen35_dense_megakernel_capable(cfg, weights),
          "qwen35_dense_megakernel_capable true");
    ec.custom_decode.dispatch_tag = 5u;
    ec.custom_decode.whole_program_dispatch = &q35::try_qwen35_dense_megakernel_single;
    ec.custom_decode.whole_program_eligible = &q35::qwen35_dense_megakernel_eligible;
    ec.custom_decode.program_fingerprint = &q35::qwen35_dense_megakernel_program_fingerprint;
    ec.custom_decode.graph_compatible = &q35::qwen35_dense_megakernel_graph_compatible;
    ec.custom_decode.destroy_cache = &q35::destroy_qwen35_dense_megakernel_cache_opaque;
    ec.custom_decode.verify_batch_row_budget = &q35::qwen35_dense_verify_batch_row_budget;
    ec.custom_decode.require_zero_target_taps = false;
    ec.custom_decode.verify_draft_cap = 7u;
    ec.custom_decode.max_decode_graph_requests = shelf::kernel::kGdnDenseVerifyMaxM;
}

rt::ScheduledBatch make_batch(st::PagedSequenceState& seq,
                              std::vector<rt::ScheduledRequest>& reqs,
                              const std::vector<int32_t>& tokens) {
    rt::ScheduledRequest req;
    req.sequence = &seq;
    req.handle = seq.request_handle();
    req.execution_class = tokens.size() > 1u ? rt::ExecutionClass::PREFILL : rt::ExecutionClass::DECODE;
    req.token_begin = 0u;
    req.num_tokens = static_cast<uint32_t>(tokens.size());
    req.prefix_tokens = seq.position;
    req.compute_logits = true;
    req.sample = true;
    req.sampling.temperature = 0.0f;
    req.num_output_rows = 1u;
    reqs.assign(1u, req);

    rt::ScheduledBatch batch;
    batch.token_ids = tokens.data();
    batch.token_ids_location = rt::TokenIdsLocation::Host;
    batch.requests = reqs;
    batch.num_tokens = static_cast<uint32_t>(tokens.size());
    batch.num_requests = 1u;
    batch.num_decode_requests = tokens.size() == 1u ? 1u : 0u;
    batch.num_prefill_requests = tokens.size() > 1u ? 1u : 0u;
    return batch;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b, float& max_diff) {
    max_diff = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

void run_parity_for_config(hipStream_t stream,
                           uint32_t rate_x2,
                           shelf::kernel::KVCacheDType kv_dtype,
                           shelf::kernel::RotG4KVCacheFormat rot_fmt,
                           const char* label) {
    std::printf("--- parity %s (rate_x2=%u) ---\n", label, rate_x2);
    constexpr uint32_t kVocab = 512u;
    constexpr uint32_t kMaxSeq = 128u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = 64u;
    const auto cfg = make_synthetic_config(kVocab);

    auto w_arena_res = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    check(w_arena_res.ok(), "weights arena create");
    if (!w_arena_res.ok()) return;
    shelf::gpu::GpuArena weights_arena = w_arena_res.release();

    q35::Qwen35ModelWeights weights;
    std::mt19937 rng(35000u + rate_x2 * 101u + static_cast<uint32_t>(kv_dtype) * 17u);
    build_synthetic_weights(weights_arena, cfg, weights, rate_x2, rng);

    const std::array<uint32_t, 2u> tap_layers = {0u, 2u};
    q35::Qwen35DirectOptions dopts;
    dopts.hidden_taps = std::span<const uint32_t>(tap_layers.data(), tap_layers.size());
    dopts.emit_normed_token_hidden = true;
    dopts.max_batch_rows = 64u;
    dopts.max_output_rows = 64u;
    auto direct = q35::build_qwen35_direct_forward(cfg, weights, dopts);
    check(direct.ok(), "build_qwen35_direct_forward");
    if (!direct.ok()) return;

    const auto gdn_layout = q35::make_qwen35_gdn_state_layout_local(cfg, 3u, 4u, 12u);

    {
        auto run_m1 = [&](bool enable_mk, std::vector<float>& logits_out, uint64_t& launches) {
            setenv("SHELF_QWEN35_MEGAKERNEL", enable_mk ? "1" : "0", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            auto a_res = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
            check(a_res.ok(), "m1 arena");
            shelf::gpu::GpuArena arena = a_res.release();
            auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
            auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
            auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 1u, 2u, 256u, kv_dtype, rot_fmt);
            auto seq = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
            check(slots.ok() && gdn.ok() && kv.ok() && seq.ok(), "m1 pools");

            rt::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
            input.model.embed_tokens = &weights.embed_tokens;
            input.lowered.weights = direct.value().weights;
            input.lowered.parameters = direct.value().parameters;

            rt::ExecutorConfig ec;
            ec.direct_forward = direct.value().hooks;
            apply_qwen35_hooks(ec, cfg, weights);
            ec.max_batch_rows = 32u;
            ec.max_scheduled_requests = 1u;
            ec.max_scheduled_output_rows = 8u;
            ec.max_context_tokens = kMaxSeq;
            ec.emit_normed_token_hidden = true;
            ec.target_hidden_tap_count = 2u;
            ec.target_hidden_taps[0] = 0u;
            ec.target_hidden_taps[1] = 2u;

            auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                              kv.value(), arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "  m1 create_executor err: %s\n", ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "m1 create_executor");
            if (!ex_res.ok()) return;
            rt::Executor exec = ex_res.release();

            std::vector<rt::ScheduledRequest> reqs;
            std::vector<int32_t> prompt = {11, 23, 37, 51, 67, 89, 101, 131, 149, 173,
                                           191, 211, 229, 251, 271, 293, 311, 331};
            check(rt::execute_batch(exec, make_batch(seq.value(), reqs, prompt), stream).ok(),
                  "m1 prefill");
            ex::perf_stats_reset();
            logits_out.clear();
            for (int32_t step = 0; step < 5; ++step) {
                auto dr = rt::execute_batch(exec, make_batch(seq.value(), reqs, {40 + step * 17}), stream);
                check(dr.ok(), "m1 decode step");
                check(hipStreamSynchronize(stream) == hipSuccess, "m1 sync");
                std::vector<float> step_l(kVocab);
                check(hipMemcpy(step_l.data(), dr.value().logits.data(),
                                kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                      "m1 copy logits");
                logits_out.insert(logits_out.end(), step_l.begin(), step_l.end());
            }
            launches = ex::perf_stats_instance().physical_kernel_launches;
        };

        std::vector<float> ref_l, mk_l;
        uint64_t ref_launches = 0u, mk_launches = 0u;
        run_m1(false, ref_l, ref_launches);
        run_m1(true, mk_l, mk_launches);
        float max_diff = 0.0f;
        const double cos = cosine_sim(ref_l, mk_l, max_diff);
        std::printf("  M=1 Decode (5 steps, taps+normed): cos=%.6f max_diff=%.6f launches=%llu -> %llu\n",
                    cos, max_diff, static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mk_launches));
        check(cos >= 0.9999 && max_diff < 0.05f, "M=1 Decode parity");
        check(mk_launches < ref_launches / 5u, "M=1 Decode launch reduction");
    }

    for (uint32_t kReqs : {4u, 16u}) {
        auto run_batch = [&](bool enable_mk, std::vector<float>& logits_out, uint64_t& launches) {
            setenv("SHELF_QWEN35_MEGAKERNEL", enable_mk ? "1" : "0", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            auto a_res = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
            check(a_res.ok(), "batch arena");
            shelf::gpu::GpuArena arena = a_res.release();
            auto slots = st::SequenceSlotPool::create(arena, kReqs + 1u, kPages);
            auto gdn = st::GdnStatePool::create(arena, kReqs + 1u, gdn_layout);
            auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 1u, 2u, 256u, kv_dtype, rot_fmt);
            check(slots.ok() && gdn.ok() && kv.ok(), "batch pools");

            std::vector<st::PagedSequenceState> seqs;
            seqs.reserve(kReqs);
            for (uint32_t r = 0u; r < kReqs; ++r) {
                auto sr = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                check(sr.ok(), "batch seq");
                seqs.push_back(sr.release());
            }

            rt::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
            input.model.embed_tokens = &weights.embed_tokens;
            input.lowered.weights = direct.value().weights;
            input.lowered.parameters = direct.value().parameters;

            rt::ExecutorConfig ec;
            ec.direct_forward = direct.value().hooks;
            apply_qwen35_hooks(ec, cfg, weights);
            ec.max_batch_rows = 64u;
            ec.max_scheduled_requests = kReqs;
            ec.max_scheduled_output_rows = kReqs;
            ec.max_context_tokens = kMaxSeq;
            ec.emit_normed_token_hidden = true;
            ec.target_hidden_tap_count = 2u;
            ec.target_hidden_taps[0] = 0u;
            ec.target_hidden_taps[1] = 2u;

            auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                              kv.value(), arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "  batch create_executor err: %s\n", ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "batch create_executor");
            if (!ex_res.ok()) return;
            rt::Executor exec = ex_res.release();

            std::vector<rt::ScheduledRequest> pre_reqs;
            for (uint32_t r = 0u; r < kReqs; ++r) {
                check(rt::execute_batch(exec, make_batch(seqs[r], pre_reqs, {7 + static_cast<int32_t>(r), 19 + static_cast<int32_t>(r), 31}), stream).ok(),
                      "batch prefill");
            }

            std::vector<int32_t> dtoks(kReqs);
            std::vector<rt::ScheduledRequest> dreqs(kReqs);
            for (uint32_t r = 0u; r < kReqs; ++r) {
                dtoks[r] = static_cast<int32_t>(100 + r * 11u);
                dreqs[r].sequence = &seqs[r];
                dreqs[r].handle = seqs[r].request_handle();
                dreqs[r].execution_class = rt::ExecutionClass::DECODE;
                dreqs[r].token_begin = r;
                dreqs[r].num_tokens = 1u;
                dreqs[r].prefix_tokens = seqs[r].position;
                dreqs[r].compute_logits = true;
                dreqs[r].sample = true;
                dreqs[r].sampling.temperature = 0.0f;
                dreqs[r].num_output_rows = 1u;
            }
            rt::ScheduledBatch dbatch;
            dbatch.token_ids = dtoks.data();
            dbatch.token_ids_location = rt::TokenIdsLocation::Host;
            dbatch.requests = dreqs;
            dbatch.num_tokens = kReqs;
            dbatch.num_requests = kReqs;
            dbatch.num_decode_requests = kReqs;

            ex::perf_stats_reset();
            auto dr = rt::execute_batch(exec, dbatch, stream);
            check(dr.ok(), "batch decode");
            check(hipStreamSynchronize(stream) == hipSuccess, "batch sync");
            launches = ex::perf_stats_instance().physical_kernel_launches;
            logits_out.resize(static_cast<size_t>(kReqs) * kVocab);
            check(hipMemcpy(logits_out.data(), dr.value().logits.data(),
                            logits_out.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "batch copy logits");
        };

        std::vector<float> ref_l, mk_l;
        uint64_t ref_launches = 0u, mk_launches = 0u;
        run_batch(false, ref_l, ref_launches);
        run_batch(true, mk_l, mk_launches);
        float max_diff = 0.0f;
        const double cos = cosine_sim(ref_l, mk_l, max_diff);
        std::printf("  M=%u BatchDecode: cos=%.6f max_diff=%.6f launches=%llu -> %llu\n",
                    kReqs, cos, max_diff, static_cast<unsigned long long>(ref_launches),
                    static_cast<unsigned long long>(mk_launches));
        check(cos >= 0.9999 && max_diff < 0.05f, "BatchDecode parity");
        check(mk_launches < ref_launches / 5u, "BatchDecode launch reduction");
    }

    for (uint32_t m_rows : {2u, 8u, 24u, 32u, 64u}) {
        const uint32_t num_reqs = (m_rows >= 32u) ? (m_rows / 8u) : 1u;
        const uint32_t toks_per_req = m_rows / num_reqs;
        struct VerifyOut {
            std::vector<float> logits;
            std::vector<float> compact_a;
            std::vector<float> gdn_rec;
            uint64_t launches = 0u;
        };
        auto run_verify = [&](bool enable_mk, VerifyOut& out) {
            setenv("SHELF_QWEN35_MEGAKERNEL", enable_mk ? "1" : "0", 1);
            setenv("SHELF_QWEN35_PERF_STATS", "1", 1);
            auto a_res = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
            check(a_res.ok(), "verify arena");
            shelf::gpu::GpuArena arena = a_res.release();
            auto slots = st::SequenceSlotPool::create(arena, num_reqs + 1u, kPages);
            auto gdn = st::GdnStatePool::create(arena, num_reqs + 1u, gdn_layout);
            auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 1u, 2u, 256u, kv_dtype, rot_fmt);
            check(slots.ok() && gdn.ok() && kv.ok(), "verify pools");
            std::vector<st::PagedSequenceState> seqs;
            seqs.reserve(num_reqs);
            for (uint32_t r = 0u; r < num_reqs; ++r) {
                auto sr = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
                check(sr.ok(), "verify seq");
                seqs.push_back(sr.release());
            }

            rt::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
            input.model.embed_tokens = &weights.embed_tokens;
            input.lowered.weights = direct.value().weights;
            input.lowered.parameters = direct.value().parameters;

            rt::ExecutorConfig ec;
            ec.direct_forward = direct.value().hooks;
            apply_qwen35_hooks(ec, cfg, weights);
            ec.max_batch_rows = 64u;
            ec.max_scheduled_requests = num_reqs;
            ec.max_scheduled_output_rows = 64u;
            ec.max_context_tokens = kMaxSeq;
            ec.emit_normed_token_hidden = true;
            ec.target_hidden_tap_count = 2u;
            ec.target_hidden_taps[0] = 0u;
            ec.target_hidden_taps[1] = 2u;

            auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                              kv.value(), arena, ec);
            if (!ex_res.ok()) {
                std::fprintf(stderr, "  verify create_executor err: %s\n", ex_res.status().message().c_str());
            }
            check(ex_res.ok(), "verify create_executor");
            if (!ex_res.ok()) return;
            rt::Executor exec = ex_res.release();

            std::vector<rt::ScheduledRequest> reqs;
            for (uint32_t r = 0u; r < num_reqs; ++r) {
                std::vector<int32_t> ptoks = {
                    static_cast<int32_t>(5 + r * 3u), static_cast<int32_t>(13 + r * 3u),
                    static_cast<int32_t>(29 + r * 3u), static_cast<int32_t>(41 + r * 3u)};
                check(rt::execute_batch(exec, make_batch(seqs[r], reqs, ptoks), stream).ok(),
                      "verify prefill");
            }

            const uint32_t capture_rows = m_rows - 1u;
            auto gdn_hist = rt::create_gdn_spec_history(arena, gdn.value(), capture_rows, false).release();
            auto gdn_dev = gdn.value().device_view();
            auto compact_view = rt::create_gdn_compact_log(arena, gdn_dev, m_rows).release();
            const uint32_t slot = seqs[0].slot;
            float* state = gdn_dev.recurrent_base + slot * gdn_dev.recurrent_slot_stride;
            const size_t bytes = gdn_dev.recurrent_slot_stride * sizeof(float);
            std::vector<float> original(gdn_dev.recurrent_slot_stride);
            check(hipMemcpy(original.data(), state, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                  "read initial GDN state");
            compact_view.defer_state_store = 2u;

            rt::SpecVerifyStateView view;
            view.gdn_history = rt::gdn_spec_history_view(gdn_hist, capture_rows);
            view.gdn_compact = compact_view;
            rt::ExecuteBatchOptions opts = rt::make_verify_options(view, false);

            std::vector<int32_t> vtoks(m_rows);
            for (uint32_t m = 0u; m < m_rows; ++m) vtoks[m] = static_cast<int32_t>(120 + m * 5u);
            reqs.clear();
            for (uint32_t r = 0u; r < num_reqs; ++r) {
                rt::ScheduledRequest vreq;
                vreq.sequence = &seqs[r];
                vreq.handle = seqs[r].request_handle();
                vreq.execution_class = rt::ExecutionClass::SPEC_VERIFY;
                vreq.token_begin = r * toks_per_req;
                vreq.num_tokens = toks_per_req;
                vreq.prefix_tokens = seqs[r].position;
                vreq.compute_logits = true;
                vreq.sample = true;
                vreq.sampling.temperature = 0.0f;
                vreq.num_output_rows = toks_per_req;
                reqs.push_back(vreq);
            }

            rt::ScheduledBatch vbatch;
            vbatch.token_ids = vtoks.data();
            vbatch.token_ids_location = rt::TokenIdsLocation::Host;
            vbatch.requests = reqs;
            vbatch.num_tokens = m_rows;
            vbatch.num_requests = num_reqs;
            vbatch.num_verify_requests = num_reqs;
            vbatch.speculative_verify = true;

            ex::perf_stats_reset();
            auto vr = rt::execute_batch(exec, vbatch, stream, opts);
            if (!vr.ok()) {
                std::fprintf(stderr, "  verify M=%u mk=%d execute_batch err: %s\n",
                             m_rows, enable_mk ? 1 : 0, vr.status().message().c_str());
            }
            check(vr.ok(), "verify execute_batch");
            if (!vr.ok()) return;
            check(hipStreamSynchronize(stream) == hipSuccess, "verify sync");
            out.launches = ex::perf_stats_instance().physical_kernel_launches;

            out.logits.resize(static_cast<size_t>(m_rows) * kVocab);
            check(hipMemcpy(out.logits.data(), vr.value().logits.data(),
                            out.logits.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "verify copy logits");
            out.compact_a.resize(3u * m_rows * 12u);
            check(hipMemcpy(out.compact_a.data(), compact_view.a,
                            out.compact_a.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
                  "verify copy compact_a");
            const size_t rec_floats = 12u * 128u * 128u;
            out.gdn_rec.resize(rec_floats);
            check(hipMemcpy(out.gdn_rec.data(), state, rec_floats * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "verify copy gdn_rec");

            if (enable_mk) {
                std::vector<float> anchored(original.size()), expected(original.size()), actual(original.size());
                check(hipMemcpy(anchored.data(), state, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                      "read anchored GDN state");
                auto replay = [&](uint32_t committed, bool early, std::vector<float>& result) {
                    auto decay = out.compact_a;
                    if (!early) for (auto& v : decay) v = std::fabs(v);
                    check(hipMemcpy(state, early ? anchored.data() : original.data(), bytes,
                                    hipMemcpyHostToDevice) == hipSuccess, "reset GDN state");
                    check(hipMemcpy(compact_view.a, decay.data(), decay.size() * sizeof(float),
                                    hipMemcpyHostToDevice) == hipSuccess, "restore compact_a");
                    shelf::kernel::GdnCommitBatch cbatch{};
                    cbatch.count = 1u;
                    cbatch.anchor_write = early;
                    cbatch.entries[0] = {slot, 0u, committed};
                    check(rt::commit_gdn_compact_log_batch(gdn.value(), compact_view, cbatch,
                                                           16u, stream, true).ok(), "GDN replay");
                    check(hipStreamSynchronize(stream) == hipSuccess &&
                          hipMemcpy(result.data(), state, bytes, hipMemcpyDeviceToHost) == hipSuccess,
                          "copy committed GDN state");
                };
                for (uint32_t committed : {1u, (toks_per_req + 1u) / 2u, toks_per_req}) {
                    replay(committed, false, expected);
                    replay(committed, true, actual);
                    check(std::memcmp(actual.data(), expected.data(), bytes) == 0,
                          "GDN replay bit-exact");
                }
            }
        };

        VerifyOut ref_v, mk_v;
        run_verify(false, ref_v);
        run_verify(true, mk_v);
        float max_diff = 0.0f;
        const double cos = cosine_sim(ref_v.logits, mk_v.logits, max_diff);
        uint32_t sign_mismatch = 0u;
        uint32_t neg_count = 0u;
        for (size_t i = 0u; i < ref_v.compact_a.size(); ++i) {
            const bool rn = std::signbit(ref_v.compact_a[i]);
            const bool mn = std::signbit(mk_v.compact_a[i]);
            if (rn) ++neg_count;
            if (rn != mn) ++sign_mismatch;
        }
        float max_rec_diff = 0.0f;
        for (size_t i = 0u; i < ref_v.gdn_rec.size(); ++i) {
            max_rec_diff = std::max(max_rec_diff, std::fabs(ref_v.gdn_rec[i] - mk_v.gdn_rec[i]));
        }
        std::printf("  M=%u (%ux%u) Verify defer=2: cos=%.6f max_diff=%.6f rec_diff=%.9g neg=%u sign_mis=%u launches=%llu -> %llu\n",
                    m_rows, num_reqs, toks_per_req, cos, max_diff, max_rec_diff, neg_count, sign_mismatch,
                    static_cast<unsigned long long>(ref_v.launches),
                    static_cast<unsigned long long>(mk_v.launches));
        check(cos >= 0.9999 && max_diff < 0.1f, "Verify logits parity");
        check(max_rec_diff < 1e-6f, "Verify GDN state parity");
        check((neg_count > 0u) == (toks_per_req <= 8u), "GDN anchor length limit");
        check(sign_mismatch == 0u, "Verify compact_a anchor sign exact parity");
        check(mk_v.launches < ref_v.launches / 5u, "Verify launch reduction");
    }

    unsetenv("SHELF_QWEN35_MEGAKERNEL");
}

void run_fp8_subnormal_chunk_test(hipStream_t stream) {
    constexpr uint32_t kVocab = 512u;
    constexpr uint32_t kMaxSeq = 32u;
    constexpr uint32_t kPageTokens = 16u;
    constexpr uint32_t kPages = 16u;

    const auto cfg = make_synthetic_config(kVocab);
    const auto gdn_layout = q35::make_qwen35_gdn_state_layout_local(cfg, 3u, 4u, 12u);
    auto w_arena_r = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    check(w_arena_r.ok(), "subnormal weight arena");
    shelf::gpu::GpuArena w_arena = w_arena_r.release();

    q35::Qwen35ModelWeights weights;
    std::mt19937 rng(92401u);
    build_synthetic_weights(w_arena, cfg, weights, 0u, rng);

    const uint32_t H = cfg.hidden_size;
    std::vector<uint16_t> emb_host(static_cast<size_t>(kVocab) * H, 0u);
    const uint16_t big_bf16 = __bfloat16_as_ushort(__float2bfloat16(100.0f));
    const uint16_t tiny_bf16 = __bfloat16_as_ushort(__float2bfloat16(1.0e-36f));
    for (uint32_t t = 0u; t < kVocab; ++t) {
        for (uint32_t c = 0u; c < 128u; ++c) {
            emb_host[static_cast<size_t>(t) * H + c] = big_bf16;
        }
        emb_host[static_cast<size_t>(t) * H + 128u] = tiny_bf16;
    }
    weights.embed_tokens.codes =
        upload_tensor<uint16_t>(w_arena, {kVocab, H}, emb_host).release();

    q35::Qwen35DirectOptions dopts;
    dopts.emit_normed_token_hidden = true;
    dopts.max_batch_rows = 8u;
    dopts.max_output_rows = 8u;
    auto direct = q35::build_qwen35_direct_forward(cfg, weights, dopts);
    check(direct.ok(), "subnormal build_qwen35_direct_forward");

    auto check_finite = [&](const std::vector<float>& v, const char* label) {
        for (float x : v) {
            if (!std::isfinite(x)) {
                check(false, label);
                return;
            }
        }
        check(true, label);
    };

    for (bool use_mk : {false, true}) {
        setenv("SHELF_QWEN35_MEGAKERNEL", use_mk ? "1" : "0", 1);
        auto a_res = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
        check(a_res.ok(), "subnormal arena");
        shelf::gpu::GpuArena arena = a_res.release();
        auto slots = st::SequenceSlotPool::create(arena, 2u, kPages);
        auto gdn = st::GdnStatePool::create(arena, 2u, gdn_layout);
        auto kv = st::PagedKVPool::create(arena, kPages, kPageTokens, 1u, 2u, 256u,
                                          shelf::kernel::KVCacheDType::FP8_E4M3,
                                          shelf::kernel::RotG4KVCacheFormat{});
        check(slots.ok() && gdn.ok() && kv.ok(), "subnormal pools");
        auto sr = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(), kMaxSeq, stream);
        check(sr.ok(), "subnormal seq");
        auto seq = sr.release();

        rt::ExecutorModelInput input;
        input.model.geometry.hidden_size = cfg.hidden_size;
        input.model.geometry.vocab_size = cfg.vocab_size;
        input.model.geometry.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
        input.model.embed_tokens = &weights.embed_tokens;
        input.lowered.weights = direct.value().weights;
        input.lowered.parameters = direct.value().parameters;

        rt::ExecutorConfig ec;
        ec.direct_forward = direct.value().hooks;
        apply_qwen35_hooks(ec, cfg, weights);
        ec.max_batch_rows = 8u;
        ec.max_scheduled_requests = 1u;
        ec.max_scheduled_output_rows = 8u;
        ec.max_context_tokens = kMaxSeq;
        ec.emit_normed_token_hidden = true;
        auto ex_res = rt::create_executor(std::move(input), slots.value(), gdn.value(),
                                          kv.value(), arena, ec);
        check(ex_res.ok(), "subnormal create_executor");
        rt::Executor exec = ex_res.release();

        std::vector<rt::ScheduledRequest> reqs;
        check(rt::execute_batch(exec, make_batch(seq, reqs, {1, 2, 3, 4}), stream).ok(),
              "subnormal prefill");
        auto d1 = rt::execute_batch(exec, make_batch(seq, reqs, {5}), stream);
        check(d1.ok(), "subnormal decode M=1");
        check(hipStreamSynchronize(stream) == hipSuccess, "subnormal decode sync");
        std::vector<float> logits1(kVocab, 0.0f);
        check(hipMemcpy(logits1.data(), d1.value().logits.data(),
                        logits1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "subnormal copy logits M=1");
        check_finite(logits1, use_mk ? "subnormal chunk M=1 MK finite" : "subnormal chunk M=1 ref finite");

        auto gdn_hist = rt::create_gdn_spec_history(arena, gdn.value(), 3u, false).release();
        auto compact_view = rt::create_gdn_compact_log(arena, gdn.value().device_view(), 4u).release();
        compact_view.defer_state_store = 2u;
        rt::SpecVerifyStateView view;
        view.gdn_history = rt::gdn_spec_history_view(gdn_hist, 3u);
        view.gdn_compact = compact_view;
        std::vector<int32_t> vtoks = {6, 7, 8, 9};
        rt::ScheduledRequest vreq;
        vreq.sequence = &seq;
        vreq.handle = seq.request_handle();
        vreq.execution_class = rt::ExecutionClass::SPEC_VERIFY;
        vreq.token_begin = 0u;
        vreq.num_tokens = 4u;
        vreq.prefix_tokens = seq.position;
        vreq.compute_logits = true;
        vreq.sample = true;
        vreq.sampling.temperature = 0.0f;
        vreq.num_output_rows = 4u;
        std::vector<rt::ScheduledRequest> vreqs = {vreq};
        rt::ScheduledBatch vbatch;
        vbatch.token_ids = vtoks.data();
        vbatch.token_ids_location = rt::TokenIdsLocation::Host;
        vbatch.requests = vreqs;
        vbatch.num_tokens = 4u;
        vbatch.num_requests = 1u;
        vbatch.num_verify_requests = 1u;
        vbatch.speculative_verify = true;
        auto dv = rt::execute_batch(exec, vbatch, stream, rt::make_verify_options(view, false));
        check(dv.ok(), "subnormal verify M=4");
        check(hipStreamSynchronize(stream) == hipSuccess, "subnormal verify sync");
        std::vector<float> logits4(4u * kVocab, 0.0f);
        check(hipMemcpy(logits4.data(), dv.value().logits.data(),
                        logits4.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "subnormal copy logits M=4");
        check_finite(logits4, use_mk ? "subnormal chunk M=4 MK finite" : "subnormal chunk M=4 ref finite");
    }
    unsetenv("SHELF_QWEN35_MEGAKERNEL");
    std::printf("  FP8 subnormal-chunk end-to-end (M=1, M=4): finite PASS\n");
}

}

int main() {
    if (!shelf::kernel::gdn_dense_megakernel_supported() ||
        !shelf::kernel::gdn_dense_verify_megakernel_supported()) {
        std::printf("SKIP qwen35 megakernel not supported on this GPU\n");
        return 77;
    }

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "hipStreamCreate");

    run_parity_for_config(stream, 9u, shelf::kernel::KVCacheDType::ROTG4,
                          shelf::kernel::RotG4KVCacheFormat{4u, 4u, 16u}, "ROTG4-k4v4-4.5bpw");
    run_parity_for_config(stream, 9u, shelf::kernel::KVCacheDType::ROTG4,
                          shelf::kernel::RotG4KVCacheFormat{5u, 4u, 16u}, "ROTG4-k5v4-4.5bpw");
    run_parity_for_config(stream, 8u, shelf::kernel::KVCacheDType::FP8_E4M3,
                          shelf::kernel::RotG4KVCacheFormat{}, "FP8-4.0bpw");
    run_parity_for_config(stream, 7u, shelf::kernel::KVCacheDType::BF16,
                          shelf::kernel::RotG4KVCacheFormat{}, "BF16-3.5bpw");
    run_parity_for_config(stream, 0u, shelf::kernel::KVCacheDType::FP8_E4M3,
                          shelf::kernel::RotG4KVCacheFormat{}, "FP8-KV-FP8-W");
    run_parity_for_config(stream, 1u, shelf::kernel::KVCacheDType::FP8_E4M3,
                          shelf::kernel::RotG4KVCacheFormat{}, "FP8-KV-FP8-W-G64");
    run_parity_for_config(stream, 0u, shelf::kernel::KVCacheDType::ROTG4,
                          shelf::kernel::RotG4KVCacheFormat{4u, 4u, 16u}, "ROTG4-k4v4-FP8-W");
    run_parity_for_config(stream, 0u, shelf::kernel::KVCacheDType::BF16,
                          shelf::kernel::RotG4KVCacheFormat{}, "BF16-KV-FP8-W");
    run_fp8_subnormal_chunk_test(stream);

    check(hipStreamDestroy(stream) == hipSuccess, "hipStreamDestroy");
    return g_ctx.finish("test_qwen35_megakernel");
}
