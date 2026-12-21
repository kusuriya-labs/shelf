#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/qwen4/exp/weights.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace q35 = shelf::qwen35;
namespace q4 = shelf::qwen4::exp;
namespace rt = shelf::runtime;
namespace st = shelf::state;

namespace {

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what);
    }
}

::shelf::scheduling::ScheduledBatch make_batch(st::PagedSequenceState& sequence,
                               std::vector<::shelf::scheduling::ScheduledRequest>& requests,
                               const std::vector<int32_t>& tokens, uint32_t output_rows) {
    ::shelf::scheduling::ScheduledRequest req;
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = tokens.size() == 1u ? rt::ExecutionClass::DECODE
                                              : rt::ExecutionClass::PREFILL;
    req.token_begin = 0u;
    req.num_tokens = static_cast<uint32_t>(tokens.size());
    req.prefix_tokens = 0u;
    req.compute_logits = true;
    req.sample = true;
    req.num_output_rows = output_rows;
    requests.clear();
    requests.push_back(req);

    ::shelf::scheduling::ScheduledBatch batch;
    batch.token_ids = tokens.data();
    batch.token_ids_location = ::shelf::scheduling::TokenIdsLocation::Host;
    batch.requests = requests;
    batch.num_tokens = static_cast<uint32_t>(tokens.size());
    batch.num_requests = 1u;
    batch.num_decode_requests = tokens.size() == 1u ? 1u : 0u;
    batch.num_verify_requests = 0u;
    batch.num_prefill_requests = tokens.size() == 1u ? 0u : 1u;
    return batch;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    int device = 0;
    unsigned arena_gib = 8u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::stoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--arena-gib") == 0 && i + 1 < argc) {
            arena_gib = static_cast<unsigned>(std::stoul(argv[++i]));
        }
    }
    if (model_dir.empty()) {
        model_dir = std::getenv("SHELF_MODEL_DIR_QWEN4EXP") != nullptr
            ? std::getenv("SHELF_MODEL_DIR_QWEN4EXP")
            : "";
    }
    if (model_dir.empty()) {
        std::fprintf(stderr, "SHELF_MODEL_DIR_QWEN4EXP is not set\n");
        return 77;
    }

    if (hipSetDevice(device) != hipSuccess) {
        std::fprintf(stderr, "hipSetDevice failed\n");
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "hipStreamCreate failed\n");
        return 1;
    }

    auto config_result = shelf::qwen4::moe::read_qwen4_moe_text_config(model_dir);
    if (!config_result.ok()) {
        std::fprintf(stderr, "config: %s\n", config_result.status().message().c_str());
        return 1;
    }
    const shelf::qwen4::Qwen4TextConfig config = config_result.value();
    const std::uint32_t hc = static_cast<std::uint32_t>(config.hc_count);
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t wide = hc * hidden;
    std::fprintf(stderr, "mtp: hidden=%u hc=%u wide=%u\n", hidden, hc, wide);

    auto arena_result = shelf::gpu::GpuArena::create(
        device, static_cast<std::size_t>(arena_gib) * 1024ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::fprintf(stderr, "arena: %s\n", arena_result.status().message().c_str());
        return 1;
    }
    shelf::gpu::GpuArena arena = arena_result.release();

    q4::Qwen4ExpLoadOptions load_options;
    load_options.tp_size = 1u;
    load_options.tp_rank = 0u;
    load_options.load_mtp = true;
    load_options.mtp_only = true;
    auto loaded = q4::load_qwen4exp_rank(model_dir, arena, stream, load_options);
    if (!loaded.ok()) {
        std::fprintf(stderr, "mtp load: %s\n", loaded.status().message().c_str());
        return 1;
    }
    q4::Qwen4ExpRankWeights weights = loaded.release();
    check(weights.mtp.present, "MTP block loaded");
    check(weights.mtp_ffn.num_experts == config.ffn.num_experts,
          "MTP block owns the unsharded expert range");
    check(weights.mtp.layer.attention.q_proj.rows == 2u * 24u * 256u,
          "MTP gated query width");

    shelf::qwen4::Qwen4LowerOptions lower_options;
    lower_options.max_context_tokens = 64u;
    auto lowered = shelf::qwen4::lower_qwen4_mtp_to_primitives(config, weights, lower_options);
    if (!lowered.ok()) {
        std::fprintf(stderr, "mtp lower: %s\n", lowered.status().message().c_str());
        return 1;
    }
    check(lowered.value().graph.external_inputs.size() == 3u,
          "MTP graph takes tokens, the wide hidden and the window mask");
    check(lowered.value().graph.external_outputs.size() == 5u,
          "MTP graph returns logits and the wide residual");

    shelf::qwen_hybrid::QwenHybridConfig mtp_config = config;
    mtp_config.num_hidden_layers = 1u;
    mtp_config.layer_types = {1u};
    mtp_config.full_attention_interval = 1u;

    constexpr std::uint32_t kPageTokens = 16u;
    constexpr std::uint32_t kMaxSeq = 64u;
    const std::uint32_t pages = (kMaxSeq + 1u + kPageTokens - 1u) / kPageTokens + 1u;
    auto slots = st::SequenceSlotPool::create(arena, 1u, pages);
    if (!slots.ok()) {
        std::fprintf(stderr, "slot pool: %s\n", slots.status().message().c_str());
        return 1;
    }
    const st::GdnStatePoolLayout gdn_layout = q35::make_qwen35_gdn_state_layout(mtp_config);
    auto gdn = st::GdnStatePool::create(arena, 1u, gdn_layout);
    if (!gdn.ok()) {
        std::fprintf(stderr, "gdn pool: %s\n", gdn.status().message().c_str());
        return 1;
    }
    auto kv = st::PagedKVPool::create(
        arena, pages, kPageTokens, 1u,
        static_cast<std::uint32_t>(mtp_config.num_key_value_heads),
        static_cast<std::uint32_t>(mtp_config.attention_head_dim),
        shelf::kernel::KVCacheDType::BF16);
    if (!kv.ok()) {
        std::fprintf(stderr, "kv pool: %s\n", kv.status().message().c_str());
        return 1;
    }
    auto sequence = st::create_paged_sequence_state(slots.value(), gdn.value(), kv.value(),
                                                    kMaxSeq, stream);
    if (!sequence.ok()) {
        std::fprintf(stderr, "sequence: %s\n", sequence.status().message().c_str());
        return 1;
    }

    ::shelf::runtime::ExecutorModelInput input;
    input.model.geometry.hidden_size = mtp_config.hidden_size;
    input.model.geometry.vocab_size = mtp_config.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(
        mtp_config.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered = lowered.release();

    ::shelf::runtime::ExecutorConfig exec_config;
    exec_config.max_batch_rows = 8u;
    exec_config.max_scheduled_requests = 1u;
    exec_config.max_scheduled_output_rows = 1u;
    exec_config.max_context_tokens = kMaxSeq;
    exec_config.external_hidden_input = true;
    exec_config.external_hidden_width = wide;
    constexpr std::uint32_t kMaskBlockTokens = 4u;
    const std::uint32_t mask_blocks =
        (kMaxSeq + 1u + kMaskBlockTokens - 1u) / kMaskBlockTokens;
    exec_config.external_mask_bytes = ((mask_blocks + 7u) / 8u + 3u) & ~3u;
    exec_config.emit_normed_token_hidden = true;
    exec_config.normed_token_hidden_width = wide;
    exec_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(mtp_config.attention_head_dim) *
        mtp_config.partial_rotary_factor);
    exec_config.rope.legacy_theta = mtp_config.rope_theta;
    exec_config.kv.head_dim = static_cast<std::uint32_t>(mtp_config.attention_head_dim);
    exec_config.kv.kv_heads = static_cast<std::uint32_t>(mtp_config.num_key_value_heads);
    exec_config.kv.num_attention_layers = 1u;
    exec_config.gdn_key_heads = mtp_config.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(mtp_config.linear_num_key_heads) : 16u;
    auto executor = ::shelf::runtime::create_executor(std::move(input), slots.value(), gdn.value(),
                                         kv.value(), arena, exec_config);
    if (!executor.ok()) {
        std::fprintf(stderr, "executor: %s\n", executor.status().message().c_str());
        return 1;
    }
    ::shelf::runtime::Executor ex = executor.release();
    if (ex.input_mask.data() != nullptr) {
        std::size_t mask_bytes = 0u;
        if (ex.input_mask.required_span_bytes(mask_bytes).ok() && mask_bytes != 0u) {
            if (hipMemset(ex.input_mask.data<void>(), 0xFF, mask_bytes) != hipSuccess) {
                std::fprintf(stderr, "mask upload failed\n");
                return 1;
            }
        }
    }

    std::vector<uint16_t> hidden_host(static_cast<std::size_t>(wide) * 4u);
    for (std::size_t i = 0; i < hidden_host.size(); ++i) {
        const float value = 0.02f * static_cast<float>((i % 17u) + 1u) - 0.15f;
        hidden_host[i] = shelf::f32_to_bf16_rne(value);
    }
    if (hipMemcpy(ex.input_hidden.data<void>(), hidden_host.data(),
                  hidden_host.size() * sizeof(uint16_t), hipMemcpyHostToDevice) !=
        hipSuccess) {
        std::fprintf(stderr, "hidden upload failed\n");
        return 1;
    }

    std::vector<::shelf::scheduling::ScheduledRequest> requests;
    const std::vector<int32_t> tokens{248041, 77091, 279, 2614};
    auto out = ::shelf::runtime::execute_batch(
        ex, make_batch(sequence.value(), requests, tokens, 1u), stream);
    if (!out.ok()) {
        std::fprintf(stderr, "execute: %s\n", out.status().message().c_str());
        return 1;
    }
    check(out.value().logits.data() != nullptr, "MTP graph produced logits");
    check(ex.normed_token_hidden.data() != nullptr, "MTP graph produced the wide residual");

    std::vector<float> logits(static_cast<std::size_t>(static_cast<std::uint32_t>(
        config.vocab_size)));
    if (hipMemcpy(logits.data(), out.value().logits.data(), logits.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "logits readback failed\n");
        return 1;
    }
    bool finite = true;
    bool nonzero = false;
    for (float value : logits) {
        if (!std::isfinite(value)) finite = false;
        if (value != 0.0f) nonzero = true;
    }
    check(finite, "MTP logits are finite");
    check(nonzero, "MTP logits are non-zero");

    std::vector<uint16_t> wide_host(static_cast<std::size_t>(wide));
    if (hipMemcpy(wide_host.data(), ex.normed_token_hidden.data(),
                  wide_host.size() * sizeof(uint16_t), hipMemcpyDeviceToHost) !=
        hipSuccess) {
        std::fprintf(stderr, "wide residual readback failed\n");
        return 1;
    }
    bool wide_nonzero = false;
    for (uint16_t value : wide_host) {
        if (value != 0u) wide_nonzero = true;
    }
    check(wide_nonzero, "MTP wide residual is non-zero");

    (void)::shelf::runtime::executor_shutdown(ex);
    (void)st::release_paged_sequence_state(sequence.value(), stream);
    (void)hipStreamSynchronize(stream);
    (void)hipStreamDestroy(stream);

    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAILURES=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
