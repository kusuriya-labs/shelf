#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/engine/legacy_graph_model_runner.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/runtime/executor.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

shelf::bf16_t f32_to_bf16(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(float));
    const uint32_t lsb = (bits >> 16u) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return shelf::bf16_t{static_cast<uint16_t>(rounded >> 16u)};
}

struct TensorSpecWrite {
    std::string name;
    std::vector<std::size_t> shape;
    std::vector<shelf::bf16_t> data;
};

std::vector<shelf::bf16_t> make_matrix(std::size_t rows, std::size_t cols, uint32_t seed,
                                       float scale) {
    std::vector<shelf::bf16_t> out(rows * cols);
    uint64_t s = seed * 0x9E3779B97F4A7C15ull + 1ull;
    for (std::size_t i = 0u; i < out.size(); ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t v = static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 40);
        const float f = (static_cast<float>(v) / 8388608.0f - 1.0f) * scale;
        out[i] = f32_to_bf16(f);
    }
    return out;
}

std::vector<shelf::bf16_t> make_vector(std::size_t n, uint32_t seed, float base, float spread) {
    std::vector<shelf::bf16_t> out(n);
    uint64_t s = seed * 0xBF58476D1CE4E5B9ull + 7ull;
    for (std::size_t i = 0u; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t v = static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 40);
        const float f = base + (static_cast<float>(v) / 8388608.0f - 1.0f) * spread;
        out[i] = f32_to_bf16(f);
    }
    return out;
}

bool write_safetensors(const fs::path& path, const std::vector<TensorSpecWrite>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    std::size_t offset = 0u;
    for (std::size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const std::size_t nbytes = t.data.size() * sizeof(shelf::bf16_t);
        if (i > 0u) {
            hdr << ",";
        }
        hdr << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (std::size_t d = 0u; d < t.shape.size(); ++d) {
            if (d > 0u) {
                hdr << ",";
            }
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + nbytes) << "]}";
        offset += nbytes;
    }
    hdr << "}";
    std::string header = hdr.str();
    while ((header.size() % 8u) != 0u) {
        header.push_back(' ');
    }
    const uint64_t header_len = header.size();
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& t : tensors) {
        ofs.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size() * sizeof(shelf::bf16_t)));
    }
    return ofs.good();
}

bool write_text(const fs::path& path, const std::string& content) {
    std::ofstream ofs(path);
    if (!ofs) {
        return false;
    }
    ofs << content;
    return ofs.good();
}

bool build_hunyuan_checkpoint(const fs::path& dir) {
    fs::create_directories(dir);
    const std::string cfg = R"({
  "model_type": "hunyuan_v1_dense",
  "num_hidden_layers": 2,
  "hidden_size": 128,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 128,
  "intermediate_size": 256,
  "vocab_size": 256,
  "max_position_embeddings": 512,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "tie_word_embeddings": false
})";
    if (!write_text(dir / "config.json", cfg)) {
        return false;
    }
    std::vector<TensorSpecWrite> ts;
    uint32_t seed = 100u;
    ts.push_back({"model.embed_tokens.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({"lm_head.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({"model.norm.weight", {128}, make_vector(128, seed++, 1.0f, 0.05f)});
    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        ts.push_back({p + "input_layernorm.weight", {128}, make_vector(128, seed++, 1.0f, 0.05f)});
        ts.push_back(
            {p + "post_attention_layernorm.weight", {128}, make_vector(128, seed++, 1.0f, 0.05f)});
        ts.push_back(
            {p + "self_attn.query_layernorm.weight", {128}, make_vector(128, seed++, 1.0f, 0.05f)});
        ts.push_back(
            {p + "self_attn.key_layernorm.weight", {128}, make_vector(128, seed++, 1.0f, 0.05f)});
        ts.push_back(
            {p + "self_attn.q_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back(
            {p + "self_attn.k_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.12f)});
        ts.push_back(
            {p + "self_attn.v_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.12f)});
        ts.push_back(
            {p + "self_attn.o_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
        ts.push_back(
            {p + "mlp.gate_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.up_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back(
            {p + "mlp.down_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
    }
    return write_safetensors(dir / "model.safetensors", ts);
}

bool build_plamo3_checkpoint(const fs::path& dir, bool split_projections) {
    fs::create_directories(dir);
    const std::string cfg = R"({
  "model_type": "plamo3",
  "num_hidden_layers": 2,
  "hidden_size": 128,
  "num_attention_heads": 2,
  "num_key_value_heads": 1,
  "head_dim": 128,
  "intermediate_size": 256,
  "vocab_size": 256,
  "window_size": 128,
  "sliding_window_pattern": 2,
  "max_position_embeddings": 512,
  "rms_norm_eps": 1e-6,
  "rope_local_theta": 10000.0,
  "rope_theta": 100000.0,
  "rope_scaling_factor": 1.0
})";
    if (!write_text(dir / "config.json", cfg)) {
        return false;
    }
    std::vector<TensorSpecWrite> ts;
    uint32_t seed = split_projections ? 300u : 400u;
    ts.push_back({"model.embed_tokens.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({"lm_head.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({"model.norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
    for (int l = 0; l < 2; ++l) {
        const std::string p = "model.layers.layers." + std::to_string(l) + ".";
        ts.push_back({p + "pre_mixer_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "post_mixer_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "pre_mlp_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "post_mlp_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "mixer.q_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "mixer.k_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        if (split_projections) {
            ts.push_back({p + "mixer.q_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
            ts.push_back({p + "mixer.k_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.12f)});
            ts.push_back({p + "mixer.v_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.12f)});
            ts.push_back({p + "mlp.gate_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
            ts.push_back({p + "mlp.up_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        } else {
            ts.push_back({p + "mixer.qkv_proj.weight", {512, 128}, make_matrix(512, 128, seed++, 0.12f)});
            ts.push_back({p + "mlp.gate_up_proj.weight", {512, 128}, make_matrix(512, 128, seed++, 0.12f)});
        }
        ts.push_back({p + "mixer.o_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
        ts.push_back({p + "mlp.down_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
    }
    return write_safetensors(dir / "model.safetensors", ts);
}

bool build_muse_glimmer_checkpoint(const fs::path& dir) {
    fs::create_directories(dir);
    const std::string cfg = R"({
  "model_type": "muse_glimmer",
  "text_config": {
    "model_type": "muse_glimmer_text",
    "num_hidden_layers": 2,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "vocab_size": 256,
    "max_position_embeddings": 512,
    "sliding_window": 4,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "qk_scale_factor": 1.5,
    "output_multiplier": 0.5,
    "final_logit_softcapping": 20.0,
    "rope_theta": 500000.0,
    "layer_types": ["sliding_attention", "full_attention"],
    "no_rope_layers": [0, 1]
  }
})";
    if (!write_text(dir / "config.json", cfg)) {
        return false;
    }
    std::vector<TensorSpecWrite> ts;
    uint32_t seed = 500u;
    const std::string base = "model.language_model.";
    ts.push_back({base + "embed_tokens.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({"lm_head.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({base + "norm.weight", {128}, make_vector(128, seed++, 1.0f, 0.05f)});
    for (int l = 0; l < 2; ++l) {
        const std::string p = base + "layers." + std::to_string(l) + ".";
        ts.push_back({p + "input_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "post_attention_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "pre_feedforward_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "post_feedforward_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "self_attn.q_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "self_attn.k_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.12f)});
        ts.push_back({p + "self_attn.v_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.12f)});
        ts.push_back({p + "self_attn.gate_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "self_attn.o_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
        ts.push_back({p + "mlp.gate_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.up_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.down_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
    }
    return write_safetensors(dir / "model.safetensors", ts);
}

struct RunTrace {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;
};

bool run_legacy_executor(const fs::path& dir, const std::vector<int32_t>& prompt,
                         uint32_t decode_steps, RunTrace& trace) {
    trace.tokens.clear();
    trace.logits.clear();

    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
        return false;
    }
    auto arena_res = shelf::gpu::GpuArena::create(0, 128ull * 1024ull * 1024ull);
    if (!arena_res.ok()) {
        (void)hipStreamDestroy(stream);
        std::fprintf(stderr, "legacy arena create failed: %s\n",
                     arena_res.status().message().c_str());
        return false;
    }
    auto arena = arena_res.release();

    auto lm_res = shelf::models::LoadedModel::load(dir.string(), arena, stream);
    if (!lm_res.ok()) {
        std::fprintf(stderr, "legacy LoadedModel::load failed: %s\n",
                     lm_res.status().message().c_str());
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto lm = lm_res.release();

    shelf::runtime::ExecutorConfig ecfg{};
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 2u;
    ecfg.max_scheduled_output_rows = 2u;
    ecfg.max_context_tokens = 64u;
    auto def_res = lm.build_model_definition(ecfg);
    if (!def_res.ok()) {
        std::fprintf(stderr, "legacy build_model_definition failed: %s\n",
                     def_res.status().message().c_str());
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto def = def_res.release();

    auto kv_res = shelf::state::PagedKVPool::create(
        arena, 16u, 16u, def.config.kv.num_attention_layers, def.config.kv.kv_heads,
        def.config.kv.head_dim, shelf::kernel::KVCacheDType::BF16);
    if (!kv_res.ok()) {
        std::fprintf(stderr, "legacy kv pool failed: %s\n", kv_res.status().message().c_str());
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto kv_pool = kv_res.release();

    auto slot_res = shelf::state::SequenceSlotPool::create(arena, 2u, 8u);
    if (!slot_res.ok()) {
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto slot_pool = slot_res.release();

    auto gdn_res = shelf::state::GdnStatePool::create(arena, 2u, lm.gdn_state_layout());
    if (!gdn_res.ok()) {
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto gdn_pool = gdn_res.release();

    auto ex_res = shelf::runtime::create_executor(std::move(def), slot_pool, gdn_pool, kv_pool,
                                                  arena);
    if (!ex_res.ok()) {
        std::fprintf(stderr, "legacy create_executor failed: %s\n",
                     ex_res.status().message().c_str());
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto ex = ex_res.release();

    auto seq_res = shelf::state::create_paged_sequence_state(slot_pool, gdn_pool, kv_pool, 64u,
                                                             stream);
    if (!seq_res.ok()) {
        (void)shelf::runtime::executor_shutdown(ex);
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto seq = seq_res.release();

    const uint32_t vocab = static_cast<uint32_t>(lm.geometry().vocab_size);
    auto step_fn = [&](const std::vector<int32_t>& toks, bool is_decode) -> bool {
        const uint32_t ntok = static_cast<uint32_t>(toks.size());
        auto reserve_st = shelf::state::reserve_sequence_append(seq, ntok, stream);
        if (!reserve_st.ok()) {
            std::fprintf(stderr, "legacy reserve_sequence_append failed: %s\n",
                         reserve_st.message().c_str());
            return false;
        }
        shelf::scheduling::ScheduledRequest sr{};
        sr.sequence = &seq;
        sr.handle = seq.request_handle();
        sr.execution_class = is_decode ? shelf::runtime::ExecutionClass::DECODE
                                       : shelf::runtime::ExecutionClass::PREFILL;
        sr.token_begin = 0u;
        sr.num_tokens = ntok;
        sr.prefix_tokens = seq.position;
        sr.compute_logits = true;
        sr.sample = true;
        sr.num_output_rows = 1u;
        shelf::scheduling::ScheduledBatch sb{};
        sb.token_ids = toks.data();
        sb.token_ids_location = shelf::scheduling::TokenIdsLocation::Host;
        sb.requests = std::span<const shelf::scheduling::ScheduledRequest>(&sr, 1u);
        sb.num_tokens = ntok;
        sb.num_requests = 1u;
        sb.num_decode_requests = is_decode ? 1u : 0u;
        sb.num_prefill_requests = is_decode ? 0u : 1u;

        auto out_res = shelf::runtime::execute_batch(ex, sb, stream);
        if (!out_res.ok()) {
            std::fprintf(stderr, "legacy execute_batch failed: %s\n",
                         out_res.status().message().c_str());
            return false;
        }
        auto out = out_res.release();
        int32_t sampled = -1;
        std::vector<float> host_logits(vocab, 0.0f);
        if (hipMemcpyAsync(&sampled, out.sampled_tokens.data<int32_t>(), sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(host_logits.data(), out.logits.data<float>(), vocab * sizeof(float),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipStreamSynchronize(stream) != hipSuccess) {
            return false;
        }
        trace.tokens.push_back(sampled);
        trace.logits.push_back(std::move(host_logits));
        return true;
    };

    bool ok = step_fn(prompt, false);
    for (uint32_t s = 0u; ok && s < decode_steps; ++s) {
        ok = step_fn({trace.tokens.back()}, true);
    }

    (void)shelf::state::release_paged_sequence_state(seq, stream);
    (void)shelf::runtime::executor_shutdown(ex);
    (void)arena.shutdown();
    (void)hipStreamDestroy(stream);
    return ok;
}

bool run_direct_runner(shelf::engine::IModelRunner& runner, const std::vector<int32_t>& prompt,
                       uint32_t decode_steps, RunTrace& trace) {
    trace.tokens.clear();
    trace.logits.clear();

    const uint32_t vocab = runner.runtime_info().vocab_size;
    float* dev_logits = nullptr;
    if (hipMalloc(&dev_logits, vocab * sizeof(float)) != hipSuccess) {
        return false;
    }

    const uint32_t slot_id = 0u;
    std::vector<uint32_t> pos(prompt.size());
    for (std::size_t i = 0u; i < prompt.size(); ++i) {
        pos[i] = static_cast<uint32_t>(i);
    }
    uint32_t offsets[2] = {0u, static_cast<uint32_t>(prompt.size())};
    int32_t tok = -1;

    shelf::engine::StepBatch prefill{};
    prefill.slot_ids = &slot_id;
    prefill.token_ids = prompt.data();
    prefill.positions = pos.data();
    prefill.seq_offsets = offsets;
    prefill.num_seqs = 1u;
    prefill.total_tokens = static_cast<uint32_t>(prompt.size());
    prefill.is_decode_only = false;

    shelf::engine::StepOutput out{};
    out.logits_device = dev_logits;
    out.sampled_tokens_host = &tok;
    auto st = runner.forward_step(prefill, out);
    if (!st.ok()) {
        std::fprintf(stderr, "direct prefill failed: %s\n", st.message().c_str());
        (void)hipFree(dev_logits);
        return false;
    }
    std::vector<float> host_logits(vocab, 0.0f);
    if (hipMemcpy(host_logits.data(), dev_logits, vocab * sizeof(float), hipMemcpyDeviceToHost) !=
        hipSuccess) {
        (void)hipFree(dev_logits);
        return false;
    }
    trace.tokens.push_back(tok);
    trace.logits.push_back(std::move(host_logits));

    for (uint32_t step = 0u; step < decode_steps; ++step) {
        const uint32_t cur_pos = static_cast<uint32_t>(prompt.size()) + step;
        const int32_t cur_tok = trace.tokens.back();
        uint32_t dec_offsets[2] = {0u, 1u};
        shelf::engine::StepBatch dec{};
        dec.slot_ids = &slot_id;
        dec.token_ids = &cur_tok;
        dec.positions = &cur_pos;
        dec.seq_offsets = dec_offsets;
        dec.num_seqs = 1u;
        dec.total_tokens = 1u;
        dec.is_decode_only = true;
        int32_t next_tok = -1;
        shelf::engine::StepOutput dec_out{};
        dec_out.logits_device = dev_logits;
        dec_out.sampled_tokens_host = &next_tok;
        st = runner.forward_step(dec, dec_out);
        if (!st.ok()) {
            std::fprintf(stderr, "direct decode step %u failed: %s\n", step, st.message().c_str());
            (void)hipFree(dev_logits);
            return false;
        }
        std::vector<float> step_logits(vocab, 0.0f);
        if (hipMemcpy(step_logits.data(), dev_logits, vocab * sizeof(float),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            (void)hipFree(dev_logits);
            return false;
        }
        trace.tokens.push_back(next_tok);
        trace.logits.push_back(std::move(step_logits));
    }
    (void)hipFree(dev_logits);
    return true;
}

bool verify_family_parity(const std::string& label, const fs::path& dir,
                          const std::string& expected_registry_key) {
    shelf::engine::ModelRegistry reg;
    auto st = shelf::engine::register_all_runners(reg);
    if (!st.ok()) {
        std::fprintf(stderr, "[%s] register_all_runners failed: %s\n", label.c_str(),
                     st.message().c_str());
        return false;
    }
    auto key_res = reg.resolve_key_for_model_dir(dir.string());
    if (!key_res.ok() || key_res.value() != expected_registry_key) {
        std::fprintf(stderr, "[%s] registry resolved '%s', expected '%s'\n", label.c_str(),
                     key_res.ok() ? key_res.value().c_str() : "<err>",
                     expected_registry_key.c_str());
        return false;
    }

    const std::vector<int32_t> prompt = {1, 7, 13, 29};
    RunTrace legacy_trace{};
    if (!run_legacy_executor(dir, prompt, 4u, legacy_trace)) {
        return false;
    }

    shelf::engine::RunnerOpenConfig cfg{};
    cfg.model_dir = dir.string();
    cfg.devices = {0};
    cfg.max_seq_len = 64u;
    cfg.max_concurrent_requests = 2u;
    cfg.page_tokens = 16u;
    cfg.arena_bytes = 128ull * 1024ull * 1024ull;
    cfg.kv_cache_dtype = "bf16";
    cfg.enable_prefix_cache = false;

    auto direct_res = reg.create_for_model_dir(dir.string(), cfg);
    if (!direct_res.ok()) {
        std::fprintf(stderr, "[%s] direct runner open failed: %s\n", label.c_str(),
                     direct_res.status().message().c_str());
        return false;
    }
    auto direct = direct_res.release();

    RunTrace direct_trace{};
    if (!run_direct_runner(*direct, prompt, 4u, direct_trace)) {
        (void)direct->shutdown();
        return false;
    }

    const uint32_t slot = 0u;
    const uint32_t zero_len = 0u;
    shelf::engine::CommitPlan reset_plan{};
    reset_plan.slot_ids = &slot;
    reset_plan.new_seq_lengths = &zero_len;
    reset_plan.num_seqs = 1u;
    st = direct->commit_or_rollback(reset_plan);
    if (!st.ok()) {
        std::fprintf(stderr, "[%s] commit_or_rollback failed: %s\n", label.c_str(),
                     st.message().c_str());
        (void)direct->shutdown();
        return false;
    }
    RunTrace repeat_trace{};
    if (!run_direct_runner(*direct, prompt, 4u, repeat_trace)) {
        (void)direct->shutdown();
        return false;
    }
    (void)direct->shutdown();

    float max_abs_diff = 0.0f;
    for (std::size_t step = 0u; step < legacy_trace.logits.size(); ++step) {
        const auto& a = legacy_trace.logits[step];
        const auto& b = direct_trace.logits[step];
        float step_diff = 0.0f;
        for (std::size_t i = 0u; i < a.size(); ++i) {
            step_diff = std::max(step_diff, std::fabs(a[i] - b[i]));
        }
        std::printf("  [%s] step %zu: legacy_tok=%d direct_tok=%d max_abs_diff=%.6g\n",
                    label.c_str(), step, legacy_trace.tokens[step], direct_trace.tokens[step],
                    static_cast<double>(step_diff));
        max_abs_diff = std::max(max_abs_diff, step_diff);
    }

    if (legacy_trace.tokens != direct_trace.tokens ||
        direct_trace.tokens != repeat_trace.tokens ||
        !(max_abs_diff < 1e-4f)) {
        std::fprintf(stderr, "[%s] PARITY FAILED! max_abs_diff=%.6g\n", label.c_str(),
                     static_cast<double>(max_abs_diff));
        std::fprintf(stderr, "  legacy: ");
        for (int32_t t : legacy_trace.tokens) std::fprintf(stderr, "%d ", t);
        std::fprintf(stderr, "\n  direct: ");
        for (int32_t t : direct_trace.tokens) std::fprintf(stderr, "%d ", t);
        std::fprintf(stderr, "\n  repeat: ");
        for (int32_t t : repeat_trace.tokens) std::fprintf(stderr, "%d ", t);
        std::fprintf(stderr, "\n");
        return false;
    }
    std::printf("[%s] PASS (max_abs_diff=%.6g, tokens:", label.c_str(),
                static_cast<double>(max_abs_diff));
    for (int32_t t : direct_trace.tokens) {
        std::printf(" %d", t);
    }
    std::printf(")\n");
    return true;
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::puts("skip: no HIP device available");
        return 77;
    }
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, 0) != hipSuccess ||
        !shelf::gpu::is_rdna4_arch_name(props.gcnArchName)) {
        std::puts("skip: requires RDNA4 GPU");
        return 77;
    }

    const fs::path root =
        fs::temp_directory_path() / ("shelf_s5_1_parity_" + std::to_string(getpid()));
    bool ok = true;
    if (!build_hunyuan_checkpoint(root / "hunyuan") ||
        !build_plamo3_checkpoint(root / "plamo3_fused", false) ||
        !build_plamo3_checkpoint(root / "plamo3_split", true) ||
        !build_muse_glimmer_checkpoint(root / "muse_glimmer")) {
        std::fprintf(stderr, "failed to write synthetic checkpoints\n");
        ok = false;
    }
    if (ok) {
        ok = verify_family_parity("hunyuan_v1_dense", root / "hunyuan", "hunyuan_v1_dense") && ok;
        ok = verify_family_parity("plamo3_fused", root / "plamo3_fused", "plamo3") && ok;
        ok = verify_family_parity("muse_glimmer", root / "muse_glimmer", "muse_glimmer") && ok;
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    return ok ? 0 : 1;
}
