#include <shelf/core/memory/arena.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/executor_definition.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/tensor_parallel_context.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace shelf;

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

weights::MatrixWeight make_bf16_matrix(gpu::GpuArena& arena, uint32_t rows, uint32_t cols) {
    weights::MatrixWeight m;
    m.encoding = weights::MatrixEncoding::Bf16;
    m.rows = rows;
    m.cols = cols;
    const std::size_t bytes = static_cast<std::size_t>(rows) * cols * sizeof(bf16_t);
    auto v = arena.allocate_aligned(bytes, 128);
    if (v.ok()) {
        auto t = gpu::Tensor::create<bf16_t>(v.release(), {rows, cols}, {cols, 1u});
        if (t.ok()) m.bf16 = t.release();
    }
    return m;
}

gpu::Tensor make_bf16_vec(gpu::GpuArena& arena, uint32_t elems) {
    auto v = arena.allocate_aligned(static_cast<std::size_t>(elems) * sizeof(bf16_t), 128);
    if (!v.ok()) return gpu::Tensor{};
    auto t = gpu::Tensor::create<bf16_t>(v.release(), {elems}, {1u});
    return t.ok() ? t.release() : gpu::Tensor{};
}

gpu::Tensor make_f32_vec(gpu::GpuArena& arena, uint32_t elems) {
    auto v = arena.allocate_aligned(static_cast<std::size_t>(elems) * sizeof(float), 128);
    if (!v.ok()) return gpu::Tensor{};
    auto t = gpu::Tensor::create<float>(v.release(), {elems}, {1u});
    return t.ok() ? t.release() : gpu::Tensor{};
}

qwen35::Qwen35TextConfig make_cfg() {
    qwen35::Qwen35TextConfig c;
    c.vocab_size = 512;
    c.hidden_size = 256;
    c.ffn.intermediate_size = 512;
    c.num_hidden_layers = 2;
    c.layer_types = {0, 1};
    c.linear_num_key_heads = 2;
    c.linear_num_value_heads = 4;
    c.linear_key_head_dim = 64;
    c.linear_value_head_dim = 64;
    c.linear_conv_kernel_dim = 4;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.attention_head_dim = 64;
    c.partial_rotary_factor = 0.25f;
    c.rms_norm_eps = 1e-6f;
    c.rope_theta = 10000000.0f;
    return c;
}

qwen35::Qwen35ModelWeights make_weights(gpu::GpuArena& arena, const qwen35::Qwen35TextConfig& c,
                                        bool vocab_sharded = false, uint32_t tp_size = 1u,
                                        uint32_t tp_rank = 0u) {
    const uint32_t h = static_cast<uint32_t>(c.hidden_size);
    const uint32_t f = static_cast<uint32_t>(c.ffn.intermediate_size) / tp_size;
    const uint32_t qk = static_cast<uint32_t>(c.linear_num_key_heads / tp_size * c.linear_key_head_dim);
    const uint32_t v = static_cast<uint32_t>(c.linear_num_value_heads / tp_size * c.linear_value_head_dim);
    const uint32_t vh = static_cast<uint32_t>(c.linear_num_value_heads / tp_size);
    const uint32_t conv = 2u * qk + v;
    const uint32_t qf = static_cast<uint32_t>(c.num_attention_heads / tp_size * c.attention_head_dim);
    const uint32_t kvf = static_cast<uint32_t>(c.num_key_value_heads / tp_size * c.attention_head_dim);
    const uint32_t hd = static_cast<uint32_t>(c.attention_head_dim);

    qwen35::Qwen35ModelWeights w;
    w.embed_tokens = make_bf16_matrix(arena, static_cast<uint32_t>(c.vocab_size), h);
    w.final_norm_weight = make_bf16_vec(arena, h);
    w.lm_head_tied = false;
    const uint32_t lm_rows = vocab_sharded ? static_cast<uint32_t>(c.vocab_size / tp_size)
                                           : static_cast<uint32_t>(c.vocab_size);
    w.lm_head = make_bf16_matrix(arena, lm_rows, h);
    if (vocab_sharded) {
        weights::TensorPartitionDesc part{};
        part.axis = 0;
        part.index = tp_rank;
        part.count = tp_size;
        w.lm_head.partition = std::move(part);
    }

    w.layers.resize(2u);
    {
        auto& l = w.layers[0];
        l.is_gdn = true;
        l.input_layernorm_weight = make_bf16_vec(arena, h);
        l.post_attention_layernorm_weight = make_bf16_vec(arena, h);
        l.attn_in_proj_qkv = make_bf16_matrix(arena, conv, h);
        l.attn_in_proj_z = make_bf16_matrix(arena, v, h);
        l.attn_in_proj_b = make_bf16_matrix(arena, vh, h);
        l.attn_in_proj_a = make_bf16_matrix(arena, vh, h);
        l.attn_out_proj = make_bf16_matrix(arena, h, v);
        l.attn_conv1d_weight = make_bf16_vec(arena, conv * static_cast<uint32_t>(c.linear_conv_kernel_dim));
        l.attn_norm_weight = make_bf16_vec(arena, static_cast<uint32_t>(c.linear_value_head_dim));
        l.attn_dt_bias = make_bf16_vec(arena, vh);
        l.attn_A_log = make_f32_vec(arena, vh);
        l.ffn.gate = make_bf16_matrix(arena, f, h);
        l.ffn.up = make_bf16_matrix(arena, f, h);
        l.ffn.down = make_bf16_matrix(arena, h, f);
    }
    {
        auto& l = w.layers[1];
        l.is_gdn = false;
        l.input_layernorm_weight = make_bf16_vec(arena, h);
        l.post_attention_layernorm_weight = make_bf16_vec(arena, h);
        l.attn_q_proj = make_bf16_matrix(arena, 2u * qf, h);
        l.attn_k_proj = make_bf16_matrix(arena, kvf, h);
        l.attn_v_proj = make_bf16_matrix(arena, kvf, h);
        l.attn_o_proj = make_bf16_matrix(arena, h, qf);
        l.attn_q_norm_weight = make_bf16_vec(arena, hd);
        l.attn_k_norm_weight = make_bf16_vec(arena, hd);
        l.ffn.gate = make_bf16_matrix(arena, f, h);
        l.ffn.up = make_bf16_matrix(arena, f, h);
        l.ffn.down = make_bf16_matrix(arena, h, f);
    }
    return w;
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP GPU\n");
        return 77;
    }
    auto ar = shelf::gpu::GpuArena::create(0, 64ull * 1024ull * 1024ull);
    check(ar.ok(), "arena create");
    if (!ar.ok()) return 1;
    auto arena = ar.release();

    const auto cfg = make_cfg();
    const auto w = make_weights(arena, cfg);

    {
        auto res = shelf::qwen35::build_qwen35_direct_forward(cfg, w);
        check(res.ok(), "basic direct build ok");
        if (res.ok()) {
            const auto& r = res.value();
            check(r.hooks.active(), "hooks active");
            check(r.hooks.run != nullptr && r.hooks.run_tp != nullptr, "run and run_tp bound");
            check(r.hooks.plan_spec.external_input_count == 1u, "ext in == 1");
            check(r.hooks.plan_spec.external_output_count == 4u, "ext out == 4");
            check(r.hooks.plan_spec.logits_width == 512u, "logits width == 512");
            check(r.hooks.plan_spec.workspace_bytes > 0u, "workspace bytes > 0");
            check(!r.weights.empty() && !r.parameters.empty(), "weights and parameters populated");
        }
    }

    {
        shelf::qwen35::Qwen35DirectOptions opts;
        opts.emit_normed_token_hidden = true;
        const uint32_t taps[] = {0u, 1u};
        opts.hidden_taps = std::span<const uint32_t>(taps, 2u);
        auto res = shelf::qwen35::build_qwen35_direct_forward(cfg, w, opts);
        check(res.ok(), "normed + taps build ok");
        if (res.ok()) {
            check(res.value().hooks.plan_spec.external_output_count == 7u, "ext out == 4 + 2 + 1");
        }
    }

    {
        shelf::qwen35::Qwen35DirectOptions bad;
        const uint32_t taps[] = {0u, 0u};
        bad.hidden_taps = std::span<const uint32_t>(taps, 2u);
        auto res = shelf::qwen35::build_qwen35_direct_forward(cfg, w, bad);
        check(!res.ok(), "duplicate tap rejected");
    }

    {
        auto tp_w = make_weights(arena, cfg, true, 2u, 1u);
        shelf::qwen35::Qwen35TensorParallelContext tp{};
        tp.tp_size = 2u;
        tp.tp_rank = 1u;
        tp.local_gdn_key_heads = 1u;
        tp.local_gdn_value_heads = 2u;
        tp.local_attention_heads = 2u;
        tp.local_key_value_heads = 1u;
        tp.local_intermediate_size = 256u;
        tp.vocab_parallel_lm_head = true;
        tp.local_vocab_size = 256u;
        shelf::qwen35::Qwen35DirectOptions opts;
        opts.tp = &tp;
        auto res = shelf::qwen35::build_qwen35_direct_forward(cfg, tp_w, opts);
        check(res.ok(), "vocab-parallel TP build ok");
        if (res.ok()) {
            const auto& r = res.value();
            check(r.hooks.plan_spec.tp_has_vocab_argmax, "tp_has_vocab_argmax set");
            check(r.hooks.plan_spec.logits_width == 512u, "global vocab width preserved");
            const auto& lm = r.weights[r.hooks.plan_spec.head_screen_weight_slot];
            check(lm.output_col_offset == 256u && lm.output_col_total == 512u, "lm_head shard offset/total");
        }
    }

    {
        auto built = shelf::qwen35::build_qwen35_direct_forward(cfg, w);
        check(built.ok(), "plan_executor direct_only build ok");
        if (built.ok()) {
            auto b = built.release();
            shelf::runtime::ExecutorModelInput input;
            input.model.geometry.hidden_size = cfg.hidden_size;
            input.model.geometry.vocab_size = cfg.vocab_size;
            input.model.geometry.num_layers = 2u;
            input.model.embed_tokens = &w.embed_tokens;
            input.lowered.weights = std::move(b.weights);
            input.lowered.parameters = std::move(b.parameters);
            shelf::runtime::ExecutorConfig ec;
            ec.max_batch_rows = 16u;
            ec.max_scheduled_requests = 2u;
            ec.kv.head_dim = 64u;
            ec.kv.kv_heads = 2u;
            ec.kv.num_attention_layers = 1u;
            ec.rope.rotary_dim = 16u;
            ec.rope.legacy_theta = 10000000.0f;
            ec.direct_forward = std::move(b.hooks);
            auto plan = shelf::runtime::plan_executor(std::move(input), 2u, ec);
            check(plan.ok(), std::string("plan_executor ok: ") + (plan.ok() ? "" : plan.status().message()));
            if (plan.ok()) {
                check(plan.value().direct_only, "plan is direct_only");
                check(plan.value().program_set.programs[0].dispatches.empty(), "no IR dispatches");
            }
        }
    }

    (void)arena.shutdown();
    return g_fail == 0 ? 0 : 1;
}
