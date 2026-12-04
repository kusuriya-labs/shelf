#include "support/model_executor.h"
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/gdn_spec_history.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/runtime/state_types.h>
#include <hip/hip_runtime.h>

#include "moe_expert_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace q35 = shelf::qwen35;
namespace rt = shelf::runtime;
namespace st = shelf::state;
using namespace moe_expert_fixture;

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL: %s\n", msg.c_str());
    }
}

uint32_t ceil_div_u32(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

std::vector<std::uint8_t> make_small_bf16(std::size_t count, std::uint32_t seed, float amp = 0.02f) {
    std::vector<std::uint8_t> out(count * 2u);
    for (std::size_t i = 0; i < count; ++i) {
        const float value = ((i + seed) % 7u == 0u) ? -amp : (amp * 0.5f);
        reinterpret_cast<std::uint16_t*>(out.data())[i] = shelf::f32_to_bf16_rne(value);
    }
    return out;
}

std::vector<std::uint8_t> make_const_bf16(std::size_t count, float value) {
    std::vector<std::uint8_t> out(count * 2u);
    const std::uint16_t raw = shelf::f32_to_bf16_rne(value);
    for (std::size_t i = 0; i < count; ++i) {
        reinterpret_cast<std::uint16_t*>(out.data())[i] = raw;
    }
    return out;
}

bool write_spec_moe_fixture(const fs::path& dir) {
    constexpr std::uint32_t key_heads = 8u;
    constexpr std::uint32_t value_heads = 16u;
    constexpr std::uint32_t key_dim = 128u;
    constexpr std::uint32_t value_dim = 128u;
    constexpr std::uint32_t qk_feat = key_heads * key_dim;
    constexpr std::uint32_t v_feat = value_heads * value_dim;
    constexpr std::uint32_t conv_feat = 2u * qk_feat + v_feat;

    std::error_code ec;
    fs::create_directories(dir, ec);
    std::vector<PlannedTensor> planned;
    planned.push_back({"model.language_model.embed_tokens.weight", shelf::io::SType::BF16,
                       {kVocab, kHidden}, make_small_bf16(kVocab * kHidden, 3u, 0.25f)});
    planned.push_back({"model.language_model.lm_head.weight", shelf::io::SType::BF16,
                       {kVocab, kHidden}, make_small_bf16(kVocab * kHidden, 5u, 0.1f)});
    planned.push_back({"model.language_model.norm.weight", shelf::io::SType::BF16, {kHidden},
                       make_const_bf16(kHidden, 1.0f)});

    for (std::size_t layer = 0; layer < kLayers; ++layer) {
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            const auto push = [&](const char* projection, std::size_t rows, std::size_t cols,
                                  std::uint32_t seed) {
                const std::string base =
                    shelf::qwen35::moe::moe_expert_tensor_name(layer, e, projection, false);
                planned.push_back({base, shelf::io::SType::U8, {rows, cols / 2u},
                                   make_codes(rows, cols / 2u, seed, true)});
                planned.push_back({base + "_scale", shelf::io::SType::U8, {rows, cols / 32u},
                                   make_scales(rows, cols / 32u, seed, true, false, false)});
            };
            push("down_proj", kHidden, kInter, 100u + e);
            push("gate_proj", kInter, kHidden, 200u + e);
            push("up_proj", kInter, kHidden, 300u + e);
        }
        const std::string mp = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
        planned.push_back({mp + "gate.weight", shelf::io::SType::BF16, {kExperts, kHidden},
                           make_small_bf16(kExperts * kHidden, 7u + static_cast<std::uint32_t>(layer))});
        planned.push_back({mp + "shared_expert_gate.weight", shelf::io::SType::BF16,
                           {1, kHidden}, make_small_bf16(kHidden, 13u)});
        planned.push_back({mp + "shared_expert.gate_proj.weight", shelf::io::SType::BF16,
                           {kInter, kHidden}, make_small_bf16(kInter * kHidden, 17u)});
        planned.push_back({mp + "shared_expert.up_proj.weight", shelf::io::SType::BF16,
                           {kInter, kHidden}, make_small_bf16(kInter * kHidden, 19u)});
        planned.push_back({mp + "shared_expert.down_proj.weight", shelf::io::SType::BF16,
                           {kHidden, kInter}, make_small_bf16(kHidden * kInter, 23u)});

        const std::string lp = "model.language_model.layers." + std::to_string(layer) + ".";
        planned.push_back({lp + "input_layernorm.weight", shelf::io::SType::BF16, {kHidden},
                           make_const_bf16(kHidden, 1.0f)});
        planned.push_back({lp + "post_attention_layernorm.weight", shelf::io::SType::BF16,
                           {kHidden}, make_const_bf16(kHidden, 1.0f)});
        if (layer % 2u == 0u) {
            planned.push_back({lp + "linear_attn.in_proj_a.weight", shelf::io::SType::BF16,
                               {value_heads, kHidden}, make_small_bf16(value_heads * kHidden, 41u)});
            planned.push_back({lp + "linear_attn.in_proj_b.weight", shelf::io::SType::BF16,
                               {value_heads, kHidden}, make_small_bf16(value_heads * kHidden, 43u)});
            planned.push_back({lp + "linear_attn.in_proj_qkv.weight", shelf::io::SType::BF16,
                               {conv_feat, kHidden}, make_small_bf16(conv_feat * kHidden, 47u)});
            planned.push_back({lp + "linear_attn.in_proj_z.weight", shelf::io::SType::BF16,
                               {v_feat, kHidden}, make_small_bf16(v_feat * kHidden, 53u)});
            planned.push_back({lp + "linear_attn.conv1d.weight", shelf::io::SType::BF16,
                               {conv_feat, 1u, kConvKernel}, make_small_bf16(conv_feat * kConvKernel, 59u)});
            planned.push_back({lp + "linear_attn.out_proj.weight", shelf::io::SType::BF16,
                               {kHidden, v_feat}, make_small_bf16(kHidden * v_feat, 61u)});
            planned.push_back({lp + "linear_attn.norm.weight", shelf::io::SType::BF16,
                               {value_dim}, make_const_bf16(value_dim, 1.0f)});
            planned.push_back({lp + "linear_attn.dt_bias", shelf::io::SType::BF16,
                               {value_heads}, make_const_bf16(value_heads, -0.5f)});
            planned.push_back({lp + "linear_attn.A_log", shelf::io::SType::BF16,
                               {value_heads}, make_const_bf16(value_heads, -1.0f)});
        } else {
            planned.push_back({lp + "self_attn.q_proj.weight", shelf::io::SType::BF16,
                               {kAttnQRows, kHidden}, make_small_bf16(kAttnQRows * kHidden, 79u)});
            planned.push_back({lp + "self_attn.k_proj.weight", shelf::io::SType::BF16,
                               {kAttnKvRows, kHidden}, make_small_bf16(kAttnKvRows * kHidden, 83u)});
            planned.push_back({lp + "self_attn.v_proj.weight", shelf::io::SType::BF16,
                               {kAttnKvRows, kHidden}, make_small_bf16(kAttnKvRows * kHidden, 89u)});
            planned.push_back({lp + "self_attn.o_proj.weight", shelf::io::SType::BF16,
                               {kHidden, kAttnHeadFeatures}, make_small_bf16(kHidden * kAttnHeadFeatures, 97u)});
            planned.push_back({lp + "self_attn.q_norm.weight", shelf::io::SType::BF16,
                               {kAttnHeadDim}, make_const_bf16(kAttnHeadDim, 1.0f)});
            planned.push_back({lp + "self_attn.k_norm.weight", shelf::io::SType::BF16,
                               {kAttnHeadDim}, make_const_bf16(kAttnHeadDim, 1.0f)});
        }
    }

    auto writer = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    if (!writer.ok()) return false;
    for (const auto& t : planned) {
        if (!writer.value().plan_tensor(t.name, t.dtype, t.shape).ok()) return false;
    }
    if (!writer.value().write_header().ok()) return false;
    for (const auto& t : planned) {
        if (!writer.value().write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok()) return false;
    }
    if (!writer.value().finish().ok()) return false;

    std::string json = R"json({"model_type":"qwen3_5_moe","tie_word_embeddings":false,"text_config":{)json";
    json += R"json("model_type":"qwen3_5_moe_text","vocab_size":)json" + std::to_string(kVocab);
    json += R"json(,"hidden_size":)json" + std::to_string(kHidden);
    json += R"json(,"num_hidden_layers":)json" + std::to_string(kLayers);
    json += R"json(,"num_experts":)json" + std::to_string(kExperts);
    json += R"json(,"num_experts_per_tok":2,"moe_intermediate_size":)json" + std::to_string(kInter);
    json += R"json(,"shared_expert_intermediate_size":)json" + std::to_string(kInter);
    json += R"json(,"num_attention_heads":)json" + std::to_string(kAttnHeads);
    json += R"json(,"num_key_value_heads":)json" + std::to_string(kKvHeads);
    json += R"json(,"head_dim":)json" + std::to_string(kAttnHeadDim);
    json += R"json(,"linear_num_key_heads":)json" + std::to_string(key_heads);
    json += R"json(,"linear_key_head_dim":)json" + std::to_string(key_dim);
    json += R"json(,"linear_num_value_heads":)json" + std::to_string(value_heads);
    json += R"json(,"linear_value_head_dim":)json" + std::to_string(value_dim);
    json += R"json(,"linear_conv_kernel_dim":)json" + std::to_string(kConvKernel);
    json += R"json(,"full_attention_interval":2,"layer_types":["linear_attention","full_attention"]},)json";
    json += R"json("quantization_config":{"quant_method":"quark","version":"0.13","global_quant_config":{)json";
    json += R"json("weight":{"dtype":"fp4","qscheme":"per_group","group_size":32,"is_dynamic":false,"scale_format":"e8m0","ch_axis":-1},)json";
    json += R"json("input_tensors":{"dtype":"fp4","qscheme":"per_group","group_size":32,"is_dynamic":true,"scale_format":"e8m0"}},)json";
    json += R"json("export":{"weight_format":"real_quantized","pack_method":"reorder"}}})json";
    std::ofstream cfg(dir / "config.json", std::ios::binary | std::ios::trunc);
    cfg << json;
    return cfg.good();
}

rt::ScheduledBatch make_batch(
    st::PagedSequenceState& sequence,
    std::vector<rt::ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t output_rows,
    rt::ExecutionClass exec_class) {
    rt::ScheduledRequest req;
    req.sequence = &sequence;
    req.handle = sequence.request_handle();
    req.execution_class = exec_class;
    req.token_begin = 0u;
    req.num_tokens = num_tokens;
    req.prefix_tokens = sequence.position;
    req.compute_logits = true;
    req.sample = true;
    req.num_output_rows = output_rows;
    requests.clear();
    requests.push_back(req);

    rt::ScheduledBatch batch;
    batch.token_ids = tokens;
    batch.requests = requests;
    batch.num_tokens = num_tokens;
    batch.num_requests = 1u;
    batch.num_decode_requests = exec_class == rt::ExecutionClass::DECODE ? 1u : 0u;
    batch.num_verify_requests = exec_class == rt::ExecutionClass::SPEC_VERIFY ? 1u : 0u;
    batch.num_prefill_requests = exec_class == rt::ExecutionClass::PREFILL ? 1u : 0u;
    batch.speculative_verify = exec_class == rt::ExecutionClass::SPEC_VERIFY;
    return batch;
}

double rel_l2_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double err = 0.0;
    double norm = 0.0;
    for (std::size_t i = 0; i < b.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        err += d * d;
        norm += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return norm > 0.0 ? std::sqrt(err / norm) : std::sqrt(err);
}

bool read_logits_and_tokens(
    const ::shelf::runtime::BatchExecutionOutput& out,
    uint32_t rows,
    uint32_t vocab,
    std::vector<float>& logits,
    std::vector<int32_t>& tokens) {
    logits.resize(static_cast<std::size_t>(rows) * vocab);
    tokens.resize(rows);
    if (out.logits.element_size() == sizeof(float)) {
        if (hipMemcpy(logits.data(), out.logits.data<float>(), logits.size() * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess)
            return false;
    } else {
        std::vector<shelf::bf16_t> raw(logits.size());
        if (hipMemcpy(raw.data(), out.logits.data<shelf::bf16_t>(), raw.size() * sizeof(shelf::bf16_t),
                      hipMemcpyDeviceToHost) != hipSuccess)
            return false;
        for (std::size_t i = 0; i < raw.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(raw[i].data) << 16u;
            std::memcpy(&logits[i], &bits, sizeof(float));
        }
    }
    if (hipMemcpy(tokens.data(), out.sampled_tokens.data<int32_t>(), rows * sizeof(int32_t),
                  hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    return true;
}

}  // namespace

int main() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    std::error_code ec;
    const fs::path root =
        fs::temp_directory_path(ec) / ("shelf_moe_spec_rollback_" + std::to_string(::getpid()));
    fs::remove_all(root, ec);

    if (!write_spec_moe_fixture(root / "moe")) {
        std::printf("FAIL: write_spec_moe_fixture\n");
        return 1;
    }

    auto arena_res = shelf::gpu::GpuArena::create(0, 2ull * 1024ull * 1024ull * 1024ull);
    check(arena_res.ok(), "GpuArena::create");
    if (!arena_res.ok()) return 1;
    auto gpu_arena = arena_res.release();

    auto loaded = shelf::models::LoadedModel::load((root / "moe").string(), gpu_arena, stream);
    check(loaded.ok(), "LoadedModel::load");
    if (!loaded.ok()) return 1;
    auto model = loaded.release();

    const auto& tc = model.hybrid_config();
    const auto gdn_layout = q35::make_qwen35_gdn_state_layout(tc);
    const uint32_t kv_heads = static_cast<uint32_t>(tc.num_key_value_heads);
    const uint32_t head_dim = static_cast<uint32_t>(tc.attention_head_dim);
    uint32_t attn_layers = 0u;
    for (int lt : tc.layer_types) {
        if (lt != 0) ++attn_layers;
    }
    const uint32_t page_tokens = 16u;
    const uint32_t max_tokens = 128u;
    const uint32_t num_pages = ceil_div_u32(max_tokens + 32u, page_tokens) * 2u;

    auto seq_pool_res = st::SequenceSlotPool::create(gpu_arena, 2u, num_pages);
    auto gdn_pool_res = st::GdnStatePool::create(gpu_arena, 2u, gdn_layout);
    auto kv_pool_res = st::PagedKVPool::create(gpu_arena, num_pages, page_tokens,
                                               attn_layers, kv_heads, head_dim,
                                               shelf::kernel::KVCacheDType::BF16);
    check(seq_pool_res.ok() && gdn_pool_res.ok() && kv_pool_res.ok(), "pool create");
    if (!seq_pool_res.ok() || !gdn_pool_res.ok() || !kv_pool_res.ok()) return 1;
    auto seq_pool = seq_pool_res.release();
    auto gdn_pool = gdn_pool_res.release();
    auto kv_pool = kv_pool_res.release();

    ::shelf::runtime::ExecutorConfig cfg;
    cfg.max_batch_rows = 16u;
    cfg.max_scheduled_requests = 1u;
    cfg.max_scheduled_output_rows = 8u;
    auto exec_res = shelf_test::create_model_executor(model, seq_pool, gdn_pool, kv_pool, gpu_arena, cfg);
    check(exec_res.ok(), "create_executor");
    if (!exec_res.ok()) return 1;
    auto ex = exec_res.release();

    constexpr uint32_t kVerifyRows = 8u;
    auto hist_res = rt::create_gdn_spec_history(gpu_arena, gdn_pool, kVerifyRows, false);
    check(hist_res.ok(), "create_gdn_spec_history");
    if (!hist_res.ok()) return 1;
    auto gdn_hist = hist_res.release();

    const uint32_t gdn_states = gdn_layout.num_gdn_states;
    const uint64_t vdim = static_cast<uint64_t>(gdn_layout.num_v_heads) * gdn_layout.head_v;
    const uint64_t qkdim = static_cast<uint64_t>(gdn_layout.num_v_heads) * gdn_layout.head_k;
    const uint64_t dper = kVerifyRows * vdim;
    const uint64_t kper = kVerifyRows * qkdim;
    const uint64_t aper = kVerifyRows * gdn_layout.num_v_heads;

    auto d_alloc = gpu_arena.allocate_aligned(gdn_states * dper * sizeof(float), 256u);
    auto k_alloc = gpu_arena.allocate_aligned(gdn_states * kper * sizeof(float), 256u);
    auto a_alloc = gpu_arena.allocate_aligned(gdn_states * aper * sizeof(float), 256u);
    auto req_alloc = gpu_arena.allocate_aligned(sizeof(rt::DeviceRequestDescriptor), 256u);
    check(d_alloc.ok() && k_alloc.ok() && a_alloc.ok() && req_alloc.ok(), "compact log alloc");
    if (!d_alloc.ok() || !k_alloc.ok() || !a_alloc.ok() || !req_alloc.ok()) return 1;

    float* compact_delta = static_cast<float*>(d_alloc.release().data());
    float* compact_k = static_cast<float*>(k_alloc.release().data());
    float* compact_a = static_cast<float*>(a_alloc.release().data());
    auto* commit_req = static_cast<rt::DeviceRequestDescriptor*>(req_alloc.release().data());

    const auto gdn_view = gdn_pool.device_view();
    const uint64_t slot_conv_bytes =
        static_cast<uint64_t>(gdn_view.conv_slot_stride) * sizeof(shelf::bf16_t);
    const uint64_t slot_rec_bytes =
        static_cast<uint64_t>(gdn_view.recurrent_slot_stride) * sizeof(st::GdnStateScalar);
    auto conv_snap_alloc = gpu_arena.allocate_aligned(slot_conv_bytes, 256u);
    auto rec_snap_alloc = gpu_arena.allocate_aligned(slot_rec_bytes, 256u);
    check(conv_snap_alloc.ok() && rec_snap_alloc.ok(), "gdn snap alloc");
    if (!conv_snap_alloc.ok() || !rec_snap_alloc.ok()) return 1;
    void* conv_snap = conv_snap_alloc.release().data();
    void* rec_snap = rec_snap_alloc.release().data();

    const std::vector<int32_t> prompt = {3, 7, 11, 15, 19, 23, 27, 31};
    const std::vector<uint32_t> accept_cases = {0u, 1u, 3u, 7u};

    for (uint32_t accepted : accept_cases) {
        auto seq_ar_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        auto seq_sp_res = st::create_paged_sequence_state(seq_pool, gdn_pool, kv_pool, max_tokens, stream);
        check(seq_ar_res.ok() && seq_sp_res.ok(), "seq create");
        if (!seq_ar_res.ok() || !seq_sp_res.ok()) break;
        auto seq_ar = seq_ar_res.release();
        auto seq_sp = seq_sp_res.release();

        std::vector<rt::ScheduledRequest> reqs;
        auto p_ar = ::shelf::runtime::execute_batch(
            ex, make_batch(seq_ar, reqs, prompt.data(), static_cast<uint32_t>(prompt.size()), 1u,
                           rt::ExecutionClass::PREFILL),
            stream);
        auto p_sp = ::shelf::runtime::execute_batch(
            ex, make_batch(seq_sp, reqs, prompt.data(), static_cast<uint32_t>(prompt.size()), 1u,
                           rt::ExecutionClass::PREFILL),
            stream);
        check(p_ar.ok() && p_sp.ok(), "prefill parity sequences");
        if (!p_ar.ok() || !p_sp.ok()) {
            std::printf("p_ar err: %s\np_sp err: %s\n",
                        p_ar.ok() ? "ok" : p_ar.status().message().c_str(),
                        p_sp.ok() ? "ok" : p_sp.status().message().c_str());
            (void)st::release_paged_sequence_state(seq_ar, stream);
            (void)st::release_paged_sequence_state(seq_sp, stream);
            break;
        }
        auto p_ar_out = p_ar.release();
        auto p_sp_out = p_sp.release();
        std::vector<float> l_ar, l_sp;
        std::vector<int32_t> t_ar, t_sp;
        check(read_logits_and_tokens(p_ar_out, 1u, kVocab, l_ar, t_ar), "read prefill ar");
        check(read_logits_and_tokens(p_sp_out, 1u, kVocab, l_sp, t_sp), "read prefill sp");
        check(t_ar[0] == t_sp[0], "prefill anchor token matches");

        std::vector<int32_t> batch_tokens(kVerifyRows);
        batch_tokens[0] = t_ar[0];
        for (uint32_t d = 1u; d < kVerifyRows; ++d) {
            batch_tokens[d] = static_cast<int32_t>((t_ar[0] + d * 9u) % kVocab);
        }

        const uint32_t pos_before = seq_sp.position;
        const void* slot_conv_ptr = gdn_view.conv_base +
            static_cast<std::size_t>(seq_sp.slot) * gdn_view.conv_slot_stride;
        const void* slot_rec_ptr = gdn_view.recurrent_base +
            static_cast<std::size_t>(seq_sp.slot) * gdn_view.recurrent_slot_stride;
        check(hipMemcpyAsync(conv_snap, slot_conv_ptr, slot_conv_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "snapshot gdn conv");
        check(hipMemcpyAsync(rec_snap, slot_rec_ptr, slot_rec_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "snapshot gdn rec");

        ::shelf::runtime::ExecuteBatchOptions opts;
        opts.gdn_spec_history = rt::gdn_spec_history_view(gdn_hist, kVerifyRows);
        opts.gdn_compact.delta = compact_delta;
        opts.gdn_compact.k = compact_k;
        opts.gdn_compact.a = compact_a;
        opts.gdn_compact.delta_layer_stride = dper;
        opts.gdn_compact.k_layer_stride = kper;
        opts.gdn_compact.a_layer_stride = aper;
        opts.gdn_compact.defer_state_store = 1u;

        auto sp_res = ::shelf::runtime::execute_batch(
            ex, make_batch(seq_sp, reqs, batch_tokens.data(), kVerifyRows, kVerifyRows,
                           rt::ExecutionClass::SPEC_VERIFY),
            stream, opts);
        check(sp_res.ok(), "SPEC_VERIFY B=8 execute_batch");
        if (!sp_res.ok()) {
            std::printf("SPEC_VERIFY B=8 err: %s\n", sp_res.status().message().c_str());
            (void)st::release_paged_sequence_state(seq_ar, stream);
            (void)st::release_paged_sequence_state(seq_sp, stream);
            break;
        }
        auto sp_out = sp_res.release();
        check(read_logits_and_tokens(sp_out, kVerifyRows, kVocab, l_sp, t_sp), "read verify logits");

        const uint32_t kept = accepted + 1u;
        std::vector<float> ar_logits_seq(kept * kVocab);
        std::vector<int32_t> ar_tokens_seq(kept);
        for (uint32_t step = 0u; step < kept; ++step) {
            auto dec = ::shelf::runtime::execute_batch(
                ex, make_batch(seq_ar, reqs, &batch_tokens[step], 1u, 1u,
                               rt::ExecutionClass::DECODE),
                stream);
            check(dec.ok(), "reference DECODE B=1 step");
            if (!dec.ok()) break;
            std::vector<float> sl;
            std::vector<int32_t> st_tok;
            check(read_logits_and_tokens(dec.value(), 1u, kVocab, sl, st_tok), "read ar decode");
            std::copy(sl.begin(), sl.end(), ar_logits_seq.begin() + step * kVocab);
            ar_tokens_seq[step] = st_tok[0];
        }

        for (uint32_t step = 0u; step < kept; ++step) {
            std::vector<float> a(ar_logits_seq.begin() + step * kVocab,
                                 ar_logits_seq.begin() + (step + 1u) * kVocab);
            std::vector<float> b(l_sp.begin() + step * kVocab,
                                 l_sp.begin() + (step + 1u) * kVocab);
            const double rel = rel_l2_f32(b, a);
            check(std::isfinite(rel) && rel < 5e-3,
                  "SPEC_VERIFY logit parity accept=" + std::to_string(accepted) +
                      " row=" + std::to_string(step));
            check(t_sp[step] == ar_tokens_seq[step],
                  "SPEC_VERIFY argmax parity accept=" + std::to_string(accepted) +
                      " row=" + std::to_string(step));
        }

        void* mut_conv_ptr = const_cast<void*>(slot_conv_ptr);
        void* mut_rec_ptr = const_cast<void*>(slot_rec_ptr);
        check(hipMemcpyAsync(mut_conv_ptr, conv_snap, slot_conv_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "restore conv snapshot");
        check(hipMemcpyAsync(mut_rec_ptr, rec_snap, slot_rec_bytes, hipMemcpyDeviceToDevice,
                             stream) == hipSuccess,
              "restore rec snapshot");
        check(rt::restore_gdn_spec_conv(gdn_pool, seq_sp.slot, gdn_hist, accepted, stream).ok(),
              "restore_gdn_spec_conv");

        rt::DeviceRequestDescriptor hreq{};
        hreq.request_handle = seq_sp.request_handle();
        hreq.row_begin = 0u;
        hreq.row_count = kept;
        hreq.prefix_length = pos_before;
        hreq.sequence_length = pos_before + kept;
        check(hipMemcpyAsync(commit_req, &hreq, sizeof(hreq), hipMemcpyHostToDevice,
                             stream) == hipSuccess,
              "upload commit_req");
        check(rt::commit_gdn_compact_log(gdn_pool, seq_sp.slot, opts.gdn_compact, commit_req,
                                         kept, static_cast<uint32_t>(tc.linear_num_key_heads),
                                         stream, nullptr, 0u, true).ok(),
              "commit_gdn_compact_log");
        seq_sp.position = pos_before + kept;
        check(st::rollback_sequence_append(seq_sp, ceil_div_u32(seq_sp.position, page_tokens),
                                           stream).ok(),
              "rollback_sequence_append");

        const int32_t next_tok = ar_tokens_seq.back();
        auto n_ar = ::shelf::runtime::execute_batch(
            ex, make_batch(seq_ar, reqs, &next_tok, 1u, 1u, rt::ExecutionClass::DECODE), stream);
        auto n_sp = ::shelf::runtime::execute_batch(
            ex, make_batch(seq_sp, reqs, &next_tok, 1u, 1u, rt::ExecutionClass::DECODE), stream);
        check(n_ar.ok() && n_sp.ok(), "post-rollback next DECODE step");
        if (n_ar.ok() && n_sp.ok()) {
            std::vector<float> nl_ar, nl_sp;
            std::vector<int32_t> nt_ar, nt_sp;
            check(read_logits_and_tokens(n_ar.value(), 1u, kVocab, nl_ar, nt_ar), "read next ar");
            check(read_logits_and_tokens(n_sp.value(), 1u, kVocab, nl_sp, nt_sp), "read next sp");
            const double rel_post = rel_l2_f32(nl_sp, nl_ar);
            std::printf("accept=%u post-rollback next_step rel_l2=%.6f ar_tok=%d sp_tok=%d\n",
                        accepted, rel_post, nt_ar[0], nt_sp[0]);
            check(std::isfinite(rel_post) && rel_post < 5e-3, "post-rollback logit parity");
            check(nt_ar[0] == nt_sp[0], "post-rollback token parity");
        }

        (void)st::release_paged_sequence_state(seq_ar, stream);
        (void)st::release_paged_sequence_state(seq_sp, stream);
    }

    check(rt::shutdown_gdn_spec_history(gdn_hist).ok(), "shutdown_gdn_spec_history");
    check(::shelf::runtime::executor_shutdown(ex).ok(), "executor_shutdown");
    check(gpu_arena.shutdown().ok(), "arena_shutdown");
    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));
    fs::remove_all(root, ec);

    std::printf("test_qwen35moe_spec_verify_rollback: %s (fail=%d)\n",
                g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
