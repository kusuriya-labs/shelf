#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/model/executor_footprint.h>
#include <shelf/runtime/exl3_dense_workspace.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/program/program.h>

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

using shelf::qwen35::Qwen35TextConfig;
using ::shelf::runtime::ExecutorConfig;
using shelf::qwen35::qwen35_executor_reserve_bytes;
using shelf::runtime::padded_row_count;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static Qwen35TextConfig reference_text_config() {
    Qwen35TextConfig config;
    config.hidden_size = 5120;
    config.vocab_size = 248320;
    config.ffn.intermediate_size = 17408;
    config.num_key_value_heads = 4;
    return config;
}

static ExecutorConfig exec_config(std::uint32_t tokens, std::uint32_t requests,
                                  std::uint32_t output_rows, std::uint32_t taps = 0u) {
    ExecutorConfig config;
    config.max_batch_rows = tokens;
    config.max_scheduled_requests = requests;
    config.max_scheduled_output_rows = output_rows;
    config.target_hidden_tap_count = taps;
    return config;
}

constexpr std::size_t kMiB = 1024ull * 1024ull;

int main() {
    const Qwen35TextConfig text = reference_text_config();

    Qwen35TextConfig rope64 = text;
    rope64.attention_head_dim = 256u;
    rope64.partial_rotary_factor = 0.25f;
    Qwen35TextConfig rope128 = rope64;
    rope128.partial_rotary_factor = 0.5f;
    const ExecutorConfig rope_config = exec_config(1u, 1u, 1u);
    check(qwen35_executor_reserve_bytes(rope128, text.ffn.intermediate_size, rope_config, 1u, false) ==
              qwen35_executor_reserve_bytes(rope64, text.ffn.intermediate_size, rope_config, 1u, false) + 256u,
          "reserve covers the 128-dimensional rotary frequency table");

    check(::shelf::runtime::padded_row_count(512u) >= 512u, "row padding keeps the requested rows");
    check(::shelf::runtime::padded_row_count(8192u) >= 8192u, "row padding covers the largest bucket");

    const std::size_t rows512 = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(512u, 4u, 0u), 1u, false);
    const std::size_t rows2048 = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(2048u, 4u, 0u), 1u, false);
    const std::size_t rows4096 = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(4096u, 4u, 0u), 1u, false);

    check((rows512 % 256u) == 0u, "reserve is alignment padded");
    check(rows4096 > rows2048 && rows2048 > rows512, "reserve grows with the row bucket");

    // Lower bounds are the executor footprints measured on gfx1201 with the 27B FP8
    // target (0.25 / 0.91 / 1.78 GiB). The reserve must never fall below them.
    check(rows512 >= 256ull * kMiB, "reserve covers the measured 512 bucket");
    check(rows2048 >= 932ull * kMiB, "reserve covers the measured 2048 bucket");
    check(rows4096 >= 1823ull * kMiB, "reserve covers the measured 4096 bucket");
    check(rows4096 < 2048ull * kMiB, "reserve stays within 15 percent of the measurement");

    const std::size_t taps = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(4096u, 4u, 0u, 5u), 1u, false);
    const std::size_t tap_bytes = 5ull * 4096ull * text.hidden_size * sizeof(shelf::bf16_t);
    check(taps >= rows4096 + tap_bytes, "reserve covers the target hidden tap buffers");

    const std::size_t wide = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(4096u, 4u, 1024u), 1u, false);
    const std::size_t logits = 1020ull * text.vocab_size * sizeof(float);
    check(wide >= rows4096 + logits, "reserve covers the extra logits for large output rows");

    const std::size_t clamped = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(64u, 4u, 4096u), 1u, false);
    const std::size_t base = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(64u, 4u, 0u), 1u, false);
    const std::size_t clamped_logits = 60ull * text.vocab_size * sizeof(float);
    check(clamped >= base + clamped_logits,
          "output rows are clamped to the scheduled token count");

    const std::size_t tp2 = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(8192u, 4u, 0u), 2u, false);
    const std::size_t tp1 = qwen35_executor_reserve_bytes(text, text.ffn.intermediate_size, exec_config(8192u, 4u, 0u), 1u, false);
    check(tp2 < tp1, "reserve shrinks when intermediate_size is sharded");
    check(tp2 >= 1885ull * kMiB, "reserve covers the measured tp2 executor footprint");

    // The rotated-domain trellis term is large and only a model that carries its linears in
    // that form pays for it: the KV pool is sized from what the reserve leaves behind.
    const std::size_t exl3_4096 = qwen35_executor_reserve_bytes(
        text, text.ffn.intermediate_size, exec_config(4096u, 4u, 0u), 1u, true);
    check(exl3_4096 - rows4096 ==
              shelf::runtime::exl3_workspace_bytes(
                  ::shelf::runtime::padded_row_count(4096u)).total(),
          "reserve adds the trellis staging term only when the model uses it");

    shelf::weights::Exl3LinearShape exl3_shape;
    exl3_shape.max_k = 5120u;
    exl3_shape.max_out_features = 17408u;
    exl3_shape.max_dense_bytes = 5120ull * 17408ull * 2ull;
    shelf::weights::MatrixWeight head;
    head.encoding = shelf::weights::MatrixEncoding::Exl3;
    head.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    head.rows = 248320u;
    head.cols = 5120u;
    shelf::weights::note_exl3_int8_decode_accum(head, exl3_shape);
    check(exl3_shape.max_int8_decode_accum_bytes == 16ull * 5u * 248320u * sizeof(float),
          "EXL3 INT8 decode scratch covers every split for sixteen head rows");
    check(shelf::runtime::exl3_workspace_bytes(16u, exl3_shape).accum >=
              exl3_shape.max_int8_decode_accum_bytes,
          "EXL3 workspace preserves the decode split capacity");
    exl3_shape.max_int8_decode_accum_bytes = 0u;
    ExecutorConfig shaped_config = exec_config(4096u, 4u, 0u);
    shaped_config.exl3_linear_shape = exl3_shape;
    const std::size_t exl3_shaped = qwen35_executor_reserve_bytes(
        text, text.ffn.intermediate_size, shaped_config, 1u, true);
    check(exl3_shaped <= exl3_4096, "a model-sized trellis shape does not grow the reserve");
    check(exl3_4096 - exl3_shaped ==
              shelf::runtime::exl3_workspace_bytes(
                  ::shelf::runtime::padded_row_count(4096u)).total() -
                  shelf::runtime::exl3_workspace_bytes(
                      ::shelf::runtime::padded_row_count(4096u), exl3_shape).total(),
          "the trellis term follows the model shape");

    const auto binding = [](::shelf::runtime::KernelId id) {
        ::shelf::runtime::DispatchBinding b;
        b.kernel_id = id;
        return b;
    };
    const ::shelf::runtime::Program plain_program = [&binding] {
        ::shelf::runtime::Program p;
        p.dispatches.push_back(binding(::shelf::runtime::KernelId::LINEAR_BF16));
        return p;
    }();
    check(!::shelf::runtime::program_needs_exl3_workspace(plain_program),
          "no trellis workspace for a program that never runs one");
    const ::shelf::runtime::Program trellis_program = [&binding] {
        ::shelf::runtime::Program p;
        p.dispatches.push_back(binding(::shelf::runtime::KernelId::LINEAR_BF16));
        p.dispatches.push_back(binding(::shelf::runtime::KernelId::LINEAR_EXL3_INT8));
        return p;
    }();
    check(::shelf::runtime::program_needs_exl3_workspace(trellis_program),
          "trellis workspace for a program that runs one");
    ::shelf::runtime::ProgramSet plain;
    plain.programs[0] = plain_program;
    check(!::shelf::runtime::program_set_needs_exl3_workspace(plain),
          "no trellis workspace for a program set without one");
    ::shelf::runtime::ProgramSet trellis;
    trellis.programs[3] = plain_program;
    trellis.programs[7] = trellis_program;
    check(::shelf::runtime::program_set_needs_exl3_workspace(trellis),
          "trellis workspace when any bucket runs such a linear");

    ExecutorConfig wide_hidden_cfg = exec_config(512u, 4u, 1u);
    wide_hidden_cfg.external_hidden_input = true;
    wide_hidden_cfg.emit_normed_token_hidden = true;
    const std::size_t narrow_ext = qwen35_executor_reserve_bytes(
        text, text.ffn.intermediate_size, wide_hidden_cfg, 1u, false);
    wide_hidden_cfg.external_hidden_width = text.hidden_size * 4u;
    wide_hidden_cfg.normed_token_hidden_width = text.hidden_size * 4u;
    const std::size_t wide_ext = qwen35_executor_reserve_bytes(
        text, text.ffn.intermediate_size, wide_hidden_cfg, 1u, false);
    const std::size_t wide_delta =
        2ull * 512ull * (text.hidden_size * 3u) * sizeof(shelf::bf16_t);
    check(wide_ext == narrow_ext + wide_delta,
          "external_hidden_width and normed_token_hidden_width scale wide residual buffers");

    {
        const char* prev_env = std::getenv("SHELF_QSA_INDEX_DTYPE");
        const std::optional<std::string> saved =
            prev_env != nullptr ? std::optional<std::string>(prev_env) : std::nullopt;
        unsetenv("SHELF_QSA_INDEX_DTYPE");
        const auto def_res = shelf::state::resolve_qsa_index_dtype();
        check(def_res.ok() && def_res.value() == shelf::state::QsaIndexDType::INT8_SCALED,
              "unset SHELF_QSA_INDEX_DTYPE defaults to int8");
        setenv("SHELF_QSA_INDEX_DTYPE", "", 1);
        const auto empty_res = shelf::state::resolve_qsa_index_dtype();
        check(!empty_res.ok(),
              "reject empty SHELF_QSA_INDEX_DTYPE");
        setenv("SHELF_QSA_INDEX_DTYPE", "int8", 1);
        const auto int8_res = shelf::state::resolve_qsa_index_dtype();
        check(int8_res.ok() && int8_res.value() == shelf::state::QsaIndexDType::INT8_SCALED,
              "SHELF_QSA_INDEX_DTYPE=int8 resolves to INT8_SCALED");
        setenv("SHELF_QSA_INDEX_DTYPE", "bf16", 1);
        const auto bf16_res = shelf::state::resolve_qsa_index_dtype();
        check(bf16_res.ok() && bf16_res.value() == shelf::state::QsaIndexDType::BF16,
              "SHELF_QSA_INDEX_DTYPE=bf16 resolves to BF16");
        for (const char* bad : {"fp8", "fp8_blk", "fp8_scaled", "invalid", "INT8", "BF16"}) {
            setenv("SHELF_QSA_INDEX_DTYPE", bad, 1);
            const auto bad_res = shelf::state::resolve_qsa_index_dtype();
            check(!bad_res.ok(), std::string("reject invalid SHELF_QSA_INDEX_DTYPE=") + bad);
        }
        if (saved.has_value()) {
            setenv("SHELF_QSA_INDEX_DTYPE", saved->c_str(), 1);
        } else {
            unsetenv("SHELF_QSA_INDEX_DTYPE");
        }

        const auto check_savings = [&](std::uint32_t ctx_tokens, std::size_t expected_mib,
                                       const char* label) {
            const std::uint32_t blocks = ctx_tokens / 4u;
            const auto l_bf16 = shelf::state::QsaKeyStatePoolLayout::make(
                10u, 128u, 4u, blocks, shelf::state::QsaIndexDType::BF16);
            const auto l_int8 = shelf::state::QsaKeyStatePoolLayout::make(
                10u, 128u, 4u, blocks, shelf::state::QsaIndexDType::INT8_SCALED);
            const auto b_bf16 = shelf::state::qsa_key_state_pool_bytes(1u, l_bf16);
            const auto b_int8 = shelf::state::qsa_key_state_pool_bytes(1u, l_int8);
            check(b_bf16.pooled_scales == 0u && b_int8.pooled_scales > 0u,
                  std::string(label) + " scales presence");
            check(b_bf16.total() - b_int8.total() == expected_mib * kMiB,
                  std::string(label) + " exact VRAM savings");
            const auto cap_bf16 = shelf::state::qsa_key_state_pool_bytes(
                2u, l_bf16, shelf::state::QsaPoolStorage::PrefixCapture);
            const auto cap_int8 = shelf::state::qsa_key_state_pool_bytes(
                2u, l_int8, shelf::state::QsaPoolStorage::PrefixCapture);
            check(cap_int8.pooled == 0u && cap_int8.pooled_scales == 0u &&
                      cap_int8.total() == cap_bf16.total(),
                  std::string(label) + " prefix capture omits pooled keys and scales");
        };
        for (const auto ctx : {131072u, 1048576u, 2097152u, 6291456u}) {
            for (const auto slots : {1u, 4u, 16u}) {
                for (const auto dtype : {shelf::state::QsaIndexDType::BF16,
                                         shelf::state::QsaIndexDType::INT8_SCALED}) {
                    const auto layout = shelf::state::QsaKeyStatePoolLayout::make(
                        10u, 128u, 4u, ctx / 4u, dtype);
                    const auto bytes = shelf::state::qsa_key_state_pool_bytes(slots, layout);
                    const std::uint64_t blocks = static_cast<std::uint64_t>(slots) * 10u * (ctx / 4u);
                    const bool scaled = dtype == shelf::state::QsaIndexDType::INT8_SCALED;
                    check(bytes.pooled == blocks * (scaled ? 128u : 256u) &&
                          bytes.pooled_scales == blocks * (scaled ? 2u : 0u) &&
                          bytes.partial == slots * 10u * 4u * 128u * 2u &&
                          bytes.counts == ((slots * 10u * 8u + 255u) / 256u) * 256u,
                          "per-rank QSA allocation covers all slots and layers");
                }
            }
        }
        check_savings(1048576u, 315u, "qsa 1Mi");
        check_savings(2097152u, 630u, "qsa 2Mi");
        check_savings(6291456u, 1890u, "qsa 6Mi");
    }

    if (g_fail != 0) {
        std::printf("executor footprint: failed=%d\n", g_fail);
        return 1;
    }
    std::printf("executor footprint: ok\n");
    return 0;
}
