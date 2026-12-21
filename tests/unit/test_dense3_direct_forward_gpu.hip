#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/plamo3/model/executor_definition.h>
#include <shelf/runtime/executor.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using shelf::bf16_t;
namespace rt = shelf::runtime;
namespace st = shelf::state;
namespace sc = shelf::scheduling;

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

shelf::gpu::Tensor make_bf16_tensor(
    shelf::gpu::GpuArena& arena,
    const std::vector<std::size_t>& shape,
    std::mt19937& rng,
    float scale) {
    std::size_t count = 1u;
    for (std::size_t d : shape) count *= d;
    std::vector<std::size_t> strides(shape.size(), 1u);
    for (std::size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    auto alloc = arena.allocate_aligned(count * sizeof(bf16_t), 256u);
    CHECK(alloc.ok());
    auto tensor_res = shelf::gpu::Tensor::create<bf16_t>(
        alloc.value(), shape, strides);
    CHECK(tensor_res.ok());
    shelf::gpu::Tensor t = tensor_res.release();
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<bf16_t> host(count);
    for (std::size_t i = 0u; i < count; ++i) {
        const __hip_bfloat16 b = __float2bfloat16(dist(rng));
        host[i].data = *reinterpret_cast<const std::uint16_t*>(&b);
    }
    CHECK(hipMemcpy(t.data<void>(), host.data(), count * sizeof(bf16_t), hipMemcpyHostToDevice) == hipSuccess);
    return t;
}

shelf::weights::MatrixWeight make_bf16_weight(
    shelf::gpu::GpuArena& arena,
    std::uint32_t rows,
    std::uint32_t cols,
    std::mt19937& rng,
    float scale) {
    shelf::weights::MatrixWeight w;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    w.bf16 = make_bf16_tensor(arena, {rows, cols}, rng, scale);
    return w;
}

struct RunTrace {
    std::vector<std::vector<float>> step_logits;
    std::vector<std::int32_t> step_tokens;
};

RunTrace run_sequence(
    rt::ModelDefinition&& def,
    std::uint32_t kv_layers,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    hipStream_t stream) {
    auto arena_res = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    CHECK(arena_res.ok());
    shelf::gpu::GpuArena arena = arena_res.release();

    auto slots_res = st::SequenceSlotPool::create(arena, 4u, 8u);
    CHECK(slots_res.ok());
    st::SequenceSlotPool slots = slots_res.release();

    auto gdn_layout = st::GdnStatePoolLayout::make(0u, 16u, 128u, 16u, 128u, 4u);
    auto gdn_res = st::GdnStatePool::create(arena, 4u, gdn_layout);
    CHECK(gdn_res.ok());
    st::GdnStatePool gdn = gdn_res.release();

    auto kv_res = st::PagedKVPool::create(
        arena, 32u, 16u, kv_layers, kv_heads, head_dim, shelf::kernel::KVCacheDType::BF16);
    CHECK(kv_res.ok());
    st::PagedKVPool kv = kv_res.release();

    auto ex_res = rt::create_executor(std::move(def), slots, gdn, kv, arena);
    CHECK(ex_res.ok());
    rt::Executor ex = ex_res.release();
    CHECK(ex.direct_only);
    CHECK(ex.program_set.programs[0].dispatches.empty());

    auto seq_res = st::create_paged_sequence_state(slots, gdn, kv, 128u, stream);
    CHECK(seq_res.ok());
    st::PagedSequenceState seq = seq_res.release();

    RunTrace trace;
    auto run_step = [&](const std::vector<std::int32_t>& tokens, rt::ExecutionClass cls) {
        rt::ScheduledRequest req{};
        req.sequence = &seq;
        req.handle = seq.request_handle();
        req.execution_class = cls;
        req.token_begin = 0u;
        req.num_tokens = static_cast<std::uint32_t>(tokens.size());
        req.prefix_tokens = seq.position;
        req.compute_logits = true;
        req.sample = true;
        req.sampling.temperature = 0.0f;
        req.num_output_rows = 1u;

        rt::ScheduledBatch batch{};
        batch.token_ids = tokens.data();
        batch.token_ids_location = rt::TokenIdsLocation::Host;
        batch.requests = std::span<const rt::ScheduledRequest>(&req, 1u);
        batch.num_tokens = static_cast<std::uint32_t>(tokens.size());
        batch.num_requests = 1u;
        batch.num_prefill_requests = cls == rt::ExecutionClass::PREFILL ? 1u : 0u;
        batch.num_decode_requests = cls == rt::ExecutionClass::DECODE ? 1u : 0u;

        auto out_res = rt::execute_batch(ex, batch, stream);
        if (!out_res.ok()) {
            std::fprintf(stderr, "execute_batch failed: %s\n", out_res.status().message().c_str());
        }
        CHECK(out_res.ok());
        auto out = out_res.release();
        CHECK(out.num_outputs == 1u);
        const std::size_t vocab_cols = out.logits.dim(1);
        std::vector<float> logits(vocab_cols);
        std::int32_t sampled = -1;
        CHECK(hipMemcpy(logits.data(), out.logits.data<float>(),
                        vocab_cols * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
        CHECK(hipMemcpy(&sampled, out.sampled_tokens.data<std::int32_t>(),
                        sizeof(std::int32_t), hipMemcpyDeviceToHost) == hipSuccess);
        float max_abs = 0.0f;
        for (float v : logits) {
            CHECK(std::isfinite(v));
            max_abs = std::max(max_abs, std::fabs(v));
        }
        CHECK(max_abs > 0.0f);
        CHECK(sampled >= 0 && static_cast<std::size_t>(sampled) < vocab_cols);
        if (ex.config.target_hidden_tap_count > 0u) {
            const std::size_t tap_elems =
                static_cast<std::size_t>(tokens.size()) * ex.model.geometry.hidden_size;
            std::vector<bf16_t> tap_host(tap_elems);
            CHECK(hipMemcpy(tap_host.data(), ex.dflash_target_hidden[0].data<void>(),
                            tap_elems * sizeof(bf16_t), hipMemcpyDeviceToHost) == hipSuccess);
            bool any_nonzero = false;
            for (bf16_t b : tap_host) {
                const float f = __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(&b.data));
                CHECK(std::isfinite(f));
                if (f != 0.0f) any_nonzero = true;
            }
            CHECK(any_nonzero);
        }
        trace.step_logits.push_back(std::move(logits));
        trace.step_tokens.push_back(sampled);
    };

    run_step({1, 5, 9, 13, 17, 21}, rt::ExecutionClass::PREFILL);
    for (int step = 0; step < 3; ++step) {
        run_step({trace.step_tokens.back()}, rt::ExecutionClass::DECODE);
    }

    CHECK(st::release_paged_sequence_state(seq, stream).ok());
    CHECK(rt::executor_shutdown(ex).ok());
    return trace;
}

void test_hunyuan_dense(hipStream_t stream) {
    auto w_arena_res = shelf::gpu::GpuArena::create(0, 128ull * 1024ull * 1024ull);
    CHECK(w_arena_res.ok());
    auto w_arena = w_arena_res.release();
    std::mt19937 rng(101);

    shelf::hunyuan_dense::Config c;
    c.num_hidden_layers = 2;
    c.hidden_size = 256;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 2;
    c.head_dim = 128;
    c.intermediate_size = 512;
    c.vocab_size = 256;
    c.max_position_embeddings = 2048;
    c.rms_norm_eps = 1e-5;
    c.rope_theta = 10000.0;

    shelf::hunyuan_dense::ModelWeights w;
    w.embed_tokens = make_bf16_weight(w_arena, 256, 256, rng, 0.2f);
    w.final_norm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
    w.lm_head = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
    w.layers.resize(2);
    for (auto& l : w.layers) {
        l.input_layernorm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
        l.q_proj = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
        l.k_proj = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
        l.v_proj = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
        l.query_layernorm = make_bf16_tensor(w_arena, {128}, rng, 0.1f);
        l.key_layernorm = make_bf16_tensor(w_arena, {128}, rng, 0.1f);
        l.o_proj = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
        l.post_attention_layernorm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
        l.gate_proj = make_bf16_weight(w_arena, 512, 256, rng, 0.05f);
        l.up_proj = make_bf16_weight(w_arena, 512, 256, rng, 0.05f);
        l.down_proj = make_bf16_weight(w_arena, 256, 512, rng, 0.05f);
    }

    rt::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 2u;
    ecfg.max_scheduled_output_rows = 2u;
    shelf::weights::Exl3LinearShape exl3;

    auto def_direct = shelf::hunyuan_dense::build_model_definition(c, w, ecfg, exl3);
    CHECK(def_direct.ok());
    CHECK(def_direct.value().input.lowered.graph.nodes.empty());
    const RunTrace direct = run_sequence(def_direct.release(), 2u, 2u, 128u, stream);
    std::printf("hunyuan_dense direct-only: tokens=[%d,%d,%d,%d] PASS\n",
                direct.step_tokens[0], direct.step_tokens[1],
                direct.step_tokens[2], direct.step_tokens[3]);
}

void test_plamo3(hipStream_t stream, bool split_projections) {
    auto w_arena_res = shelf::gpu::GpuArena::create(0, 128ull * 1024ull * 1024ull);
    CHECK(w_arena_res.ok());
    auto w_arena = w_arena_res.release();
    std::mt19937 rng(split_projections ? 202 : 203);

    shelf::plamo3::Config c;
    c.num_hidden_layers = 2;
    c.hidden_size = 256;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.head_dim = 128;
    c.intermediate_size = 512;
    c.vocab_size = 256;
    c.sliding_window_pattern = 2;
    c.max_position_embeddings = 2048;
    c.rms_norm_eps = 1e-6;
    c.local_rope.theta = 10000.0;
    c.full_rope.theta = 1000000.0;
    c.full_rope.factor = 1.0;

    shelf::plamo3::ModelWeights w;
    w.embed_tokens = make_bf16_weight(w_arena, 256, 256, rng, 0.2f);
    w.final_norm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
    w.lm_head = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
    w.layers.resize(2);
    for (auto& l : w.layers) {
        l.split_projections = split_projections;
        l.pre_mixer_norm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
        if (split_projections) {
            l.q = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
            l.k = make_bf16_weight(w_arena, 128, 256, rng, 0.05f);
            l.v = make_bf16_weight(w_arena, 128, 256, rng, 0.05f);
            l.gate = make_bf16_weight(w_arena, 512, 256, rng, 0.05f);
            l.up = make_bf16_weight(w_arena, 512, 256, rng, 0.05f);
        } else {
            l.qkv = make_bf16_weight(w_arena, 512, 256, rng, 0.05f);
            l.gate_up = make_bf16_weight(w_arena, 1024, 256, rng, 0.05f);
        }
        l.q_norm = make_bf16_tensor(w_arena, {128}, rng, 0.1f);
        l.k_norm = make_bf16_tensor(w_arena, {128}, rng, 0.1f);
        l.o_proj = make_bf16_weight(w_arena, 256, 256, rng, 0.05f);
        l.post_mixer_norm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
        l.pre_mlp_norm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
        l.down = make_bf16_weight(w_arena, 256, 512, rng, 0.05f);
        l.post_mlp_norm = make_bf16_tensor(w_arena, {256}, rng, 0.1f);
    }

    rt::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 2u;
    ecfg.max_scheduled_output_rows = 2u;
    shelf::weights::Exl3LinearShape exl3;

    auto def_direct = shelf::plamo3::build_model_definition(c, w, ecfg, exl3);
    CHECK(def_direct.ok());
    CHECK(def_direct.value().input.lowered.graph.nodes.empty());
    const RunTrace direct = run_sequence(def_direct.release(), 2u, 1u, 128u, stream);
    std::printf("plamo3 %s direct-only: tokens=[%d,%d,%d,%d] PASS\n",
                split_projections ? "split" : "fused",
                direct.step_tokens[0], direct.step_tokens[1],
                direct.step_tokens[2], direct.step_tokens[3]);
}

void test_muse_glimmer(hipStream_t stream) {
    auto w_arena_res = shelf::gpu::GpuArena::create(0, 256ull * 1024ull * 1024ull);
    CHECK(w_arena_res.ok());
    auto w_arena = w_arena_res.release();
    std::mt19937 rng(303);

    shelf::muse_glimmer::Config c;
    c.num_hidden_layers = 2;
    c.hidden_size = 6656;
    c.intermediate_size = 512;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 2;
    c.head_dim = 128;
    c.vocab_size = 256;
    c.max_position_embeddings = 2048;
    c.sliding_window = 4;
    c.rms_norm_eps = 1e-5;
    c.post_norm_eps = 1e-8;
    c.qk_scale_factor = 1.5;
    c.output_multiplier = 0.5;
    c.final_logit_softcapping = 20.0;
    c.rope_theta = 500000.0;
    c.is_sliding_layer = {1, 0};
    c.layer_rope_theta = {500000.0, 0.0};

    shelf::muse_glimmer::ModelWeights w;
    w.embed_tokens = make_bf16_weight(w_arena, 256, 6656, rng, 0.2f);
    w.final_norm = make_bf16_tensor(w_arena, {6656}, rng, 0.1f);
    w.lm_head = make_bf16_weight(w_arena, 256, 6656, rng, 0.05f);
    w.layers.resize(2);
    for (auto& l : w.layers) {
        l.input_layernorm = make_bf16_tensor(w_arena, {6656}, rng, 0.1f);
        l.q_proj = make_bf16_weight(w_arena, 256, 6656, rng, 0.05f);
        l.k_proj = make_bf16_weight(w_arena, 256, 6656, rng, 0.05f);
        l.v_proj = make_bf16_weight(w_arena, 256, 6656, rng, 0.05f);
        l.attn_gate_proj = make_bf16_weight(w_arena, 256, 6656, rng, 0.05f);
        l.o_proj = make_bf16_weight(w_arena, 6656, 256, rng, 0.05f);
        l.post_attention_layernorm = make_bf16_tensor(w_arena, {6656}, rng, 0.1f);
        l.pre_feedforward_layernorm = make_bf16_tensor(w_arena, {6656}, rng, 0.1f);
        l.mlp_gate_proj = make_bf16_weight(w_arena, 512, 6656, rng, 0.05f);
        l.mlp_up_proj = make_bf16_weight(w_arena, 512, 6656, rng, 0.05f);
        l.mlp_down_proj = make_bf16_weight(w_arena, 6656, 512, rng, 0.05f);
        l.post_feedforward_layernorm = make_bf16_tensor(w_arena, {6656}, rng, 0.1f);
    }

    rt::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 2u;
    ecfg.max_scheduled_output_rows = 2u;
    ecfg.target_hidden_tap_count = 1u;
    ecfg.target_hidden_taps[0] = 0u;
    shelf::weights::Exl3LinearShape exl3;

    auto def_direct = shelf::muse_glimmer::build_model_definition(c, w, ecfg, exl3);
    CHECK(def_direct.ok());
    CHECK(def_direct.value().input.lowered.graph.nodes.empty());
    const RunTrace direct = run_sequence(def_direct.release(), 2u, 2u, 128u, stream);
    std::printf("muse_glimmer direct-only: tokens=[%d,%d,%d,%d] PASS\n",
                direct.step_tokens[0], direct.step_tokens[1],
                direct.step_tokens[2], direct.step_tokens[3]);
}

}

int main() {
    if (hipSetDevice(0) != hipSuccess) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    test_hunyuan_dense(stream);
    test_plamo3(stream, false);
    test_plamo3(stream, true);
    test_muse_glimmer(stream);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
    std::printf("test_dense3_direct_forward_gpu: PASS\n");
    return 0;
}
