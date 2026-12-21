#include <shelf/core/memory/arena.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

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
    auto v = arena.allocate_aligned(static_cast<std::size_t>(rows) * cols * sizeof(bf16_t), 128);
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

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP GPU\n");
        return 77;
    }
    auto ar = shelf::gpu::GpuArena::create(0, 32ull * 1024ull * 1024ull);
    check(ar.ok(), "arena create");
    if (!ar.ok()) return 1;
    auto arena = ar.release();

    qwen35::Qwen35TextConfig cfg;
    cfg.vocab_size = 512;
    cfg.hidden_size = 128;
    cfg.ffn.intermediate_size = 256;
    cfg.num_hidden_layers = 1;
    cfg.layer_types = {1};
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.attention_head_dim = 64;
    cfg.partial_rotary_factor = 0.25f;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000000.0f;

    qwen35::Qwen35ModelWeights w;
    w.embed_tokens = make_bf16_matrix(arena, 512u, 128u);
    w.lm_head = make_bf16_matrix(arena, 512u, 128u);
    w.lm_head_tied = false;
    w.mtp.present = true;
    w.mtp.pre_fc_norm_embedding_weight = make_bf16_vec(arena, 128u);
    w.mtp.pre_fc_norm_hidden_weight = make_bf16_vec(arena, 128u);
    w.mtp.final_norm_weight = make_bf16_vec(arena, 128u);
    w.mtp.fc = make_bf16_matrix(arena, 128u, 256u);
    w.mtp.layer.input_layernorm_weight = make_bf16_vec(arena, 128u);
    w.mtp.layer.post_attention_layernorm_weight = make_bf16_vec(arena, 128u);
    w.mtp.layer.attn_q_proj = make_bf16_matrix(arena, 256u, 128u);
    w.mtp.layer.attn_k_proj = make_bf16_matrix(arena, 64u, 128u);
    w.mtp.layer.attn_v_proj = make_bf16_matrix(arena, 64u, 128u);
    w.mtp.layer.attn_o_proj = make_bf16_matrix(arena, 128u, 128u);
    w.mtp.layer.attn_q_norm_weight = make_bf16_vec(arena, 64u);
    w.mtp.layer.attn_k_norm_weight = make_bf16_vec(arena, 64u);
    w.mtp.layer.ffn.gate = make_bf16_matrix(arena, 256u, 128u);
    w.mtp.layer.ffn.up = make_bf16_matrix(arena, 256u, 128u);
    w.mtp.layer.ffn.down = make_bf16_matrix(arena, 128u, 256u);

    auto res = shelf::qwen35::build_qwen35_mtp_direct_forward(cfg, w, {}, nullptr, 16u, 4u);
    check(res.ok(), "mtp direct build ok");
    if (res.ok()) {
        auto built = res.release();
        check(built.hooks.active(), "mtp hooks active");
        check(built.hooks.plan_spec.external_input_count == 2u, "mtp ext in == 2");
        check(built.hooks.plan_spec.external_output_count == 4u, "mtp ext out == 4");
        check(built.hooks.plan_spec.logits_width == 512u, "mtp logits width == 512");

        shelf::runtime::ExecutorModelInput input;
        input.model.geometry.hidden_size = 128u;
        input.model.geometry.vocab_size = 512u;
        input.model.geometry.num_layers = 1u;
        input.model.embed_tokens = &w.embed_tokens;
        input.lowered.weights = std::move(built.weights);
        input.lowered.parameters = std::move(built.parameters);
        shelf::runtime::ExecutorConfig ec;
        ec.max_batch_rows = 16u;
        ec.max_scheduled_requests = 2u;
        ec.kv.head_dim = 64u;
        ec.kv.kv_heads = 1u;
        ec.kv.num_attention_layers = 1u;
        ec.rope.rotary_dim = 16u;
        ec.rope.legacy_theta = 10000000.0f;
        ec.direct_forward = std::move(built.hooks);
        auto plan = shelf::runtime::plan_executor(std::move(input), 2u, ec);
        check(plan.ok(), std::string("mtp plan_executor ok: ") + (plan.ok() ? "" : plan.status().message()));
        if (plan.ok()) {
            check(plan.value().direct_only, "mtp plan is direct_only");
            check(plan.value().program_set.programs[0].dispatches.empty(), "mtp no IR dispatches");
        }
    }

    w.mtp.present = false;
    auto absent = shelf::qwen35::build_qwen35_mtp_direct_forward(cfg, w);
    check(!absent.ok(), "absent mtp rejected");

    (void)arena.shutdown();
    return g_fail == 0 ? 0 : 1;
}
