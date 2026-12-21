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

bool build_qwen35_checkpoint(const fs::path& dir) {
    fs::create_directories(dir);
    const std::string cfg = R"({
  "model_type": "qwen3_5",
  "tie_word_embeddings": false,
  "text_config": {
    "model_type": "qwen3_5_text",
    "vocab_size": 256,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "full_attention_interval": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_key_head_dim": 64,
    "linear_value_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
      "rope_theta": 10000000.0,
      "partial_rotary_factor": 0.25
    }
  }
})";
    if (!write_text(dir / "config.json", cfg)) {
        return false;
    }

    std::vector<TensorSpecWrite> ts;
    uint32_t seed = 700u;
    const std::string base = "model.language_model.";
    ts.push_back({base + "embed_tokens.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({"lm_head.weight", {256, 128}, make_matrix(256, 128, seed++, 0.25f)});
    ts.push_back({base + "norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});

    {
        const std::string p = base + "layers.0.";
        ts.push_back({p + "input_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back(
            {p + "post_attention_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back(
            {p + "linear_attn.in_proj_a.weight", {2, 128}, make_matrix(2, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "linear_attn.in_proj_b.weight", {2, 128}, make_matrix(2, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "linear_attn.in_proj_qkv.weight", {384, 128}, make_matrix(384, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "linear_attn.in_proj_z.weight", {128, 128}, make_matrix(128, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "linear_attn.conv1d.weight", {384, 1, 4}, make_matrix(384, 4, seed++, 0.10f)});
        ts.push_back(
            {p + "linear_attn.out_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "linear_attn.norm.weight", {64}, make_vector(64, seed++, 1.0f, 0.05f)});
        ts.push_back({p + "linear_attn.dt_bias", {2}, make_vector(2, seed++, 0.5f, 0.1f)});
        ts.push_back({p + "linear_attn.A_log", {2}, make_vector(2, seed++, -1.0f, 0.1f)});
        ts.push_back({p + "mlp.gate_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.up_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.down_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
    }

    {
        const std::string p = base + "layers.1.";
        ts.push_back({p + "input_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back(
            {p + "post_attention_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back(
            {p + "self_attn.q_proj.weight", {512, 128}, make_matrix(512, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "self_attn.k_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "self_attn.v_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "self_attn.o_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.10f)});
        ts.push_back({p + "self_attn.q_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "self_attn.k_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "mlp.gate_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.up_proj.weight", {256, 128}, make_matrix(256, 128, seed++, 0.12f)});
        ts.push_back({p + "mlp.down_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.12f)});
    }

    {
        ts.push_back({"mtp.pre_fc_norm_embedding.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({"mtp.pre_fc_norm_hidden.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({"mtp.norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({"mtp.fc.weight", {128, 256}, make_matrix(128, 256, seed++, 0.10f)});
        const std::string p = "mtp.layers.0.";
        ts.push_back({p + "input_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back(
            {p + "post_attention_layernorm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back(
            {p + "self_attn.q_proj.weight", {512, 128}, make_matrix(512, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "self_attn.k_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "self_attn.v_proj.weight", {128, 128}, make_matrix(128, 128, seed++, 0.10f)});
        ts.push_back(
            {p + "self_attn.o_proj.weight", {128, 256}, make_matrix(128, 256, seed++, 0.10f)});
        ts.push_back({p + "self_attn.q_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
        ts.push_back({p + "self_attn.k_norm.weight", {128}, make_vector(128, seed++, 0.0f, 0.05f)});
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
    auto slot_res = shelf::state::SequenceSlotPool::create(arena, 2u, 8u);
    auto gdn_res = shelf::state::GdnStatePool::create(arena, 2u, lm.gdn_state_layout());
    if (!kv_res.ok() || !slot_res.ok() || !gdn_res.ok()) {
        (void)arena.shutdown();
        (void)hipStreamDestroy(stream);
        return false;
    }
    auto kv_pool = kv_res.release();
    auto slot_pool = slot_res.release();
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

    auto seq_res =
        shelf::state::create_paged_sequence_state(slot_pool, gdn_pool, kv_pool, 64u, stream);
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
        fs::temp_directory_path() / ("shelf_s5_2_qwen35_parity_" + std::to_string(getpid()));
    if (!build_qwen35_checkpoint(root)) {
        std::fprintf(stderr, "failed to write qwen35 checkpoint\n");
        return 1;
    }

    bool ok = true;
    shelf::engine::ModelRegistry reg;
    auto st = shelf::engine::register_all_runners(reg);
    if (!st.ok()) {
        std::fprintf(stderr, "register_all_runners failed: %s\n", st.message().c_str());
        ok = false;
    }
    if (ok) {
        auto key_res = reg.resolve_key_for_model_dir(root.string());
        if (!key_res.ok() || key_res.value() != "qwen35") {
            std::fprintf(stderr, "expected registry key 'qwen35', got '%s'\n",
                         key_res.ok() ? key_res.value().c_str() : "<err>");
            ok = false;
        }
    }

    const std::vector<int32_t> prompt = {2, 11, 23, 41};
    RunTrace legacy_trace{};
    if (ok && !run_legacy_executor(root, prompt, 4u, legacy_trace)) {
        ok = false;
    }

    if (ok) {
        shelf::engine::RunnerOpenConfig cfg{};
        cfg.model_dir = root.string();
        cfg.devices = {0};
        cfg.max_seq_len = 64u;
        cfg.max_concurrent_requests = 2u;
        cfg.page_tokens = 16u;
        cfg.arena_bytes = 128ull * 1024ull * 1024ull;
        cfg.kv_cache_dtype = "bf16";
        cfg.enable_mtp = true;

        auto direct_res = reg.create_for_model_dir(root.string(), cfg);
        if (!direct_res.ok()) {
            std::fprintf(stderr, "qwen35 direct runner open failed: %s\n",
                         direct_res.status().message().c_str());
            ok = false;
        } else {
            auto direct = direct_res.release();
            const uint32_t vocab = direct->runtime_info().vocab_size;
            float* dev_logits = nullptr;
            if (hipMalloc(&dev_logits, vocab * sizeof(float)) != hipSuccess) {
                ok = false;
            }

            RunTrace direct_trace{};
            std::vector<uint8_t> snapshot_after_prefill;
            if (ok) {
                const uint32_t slot = 0u;
                std::vector<uint32_t> pos = {0u, 1u, 2u, 3u};
                uint32_t offsets[2] = {0u, 4u};
                int32_t tok = -1;
                shelf::engine::StepBatch prefill{};
                prefill.slot_ids = &slot;
                prefill.token_ids = prompt.data();
                prefill.positions = pos.data();
                prefill.seq_offsets = offsets;
                prefill.num_seqs = 1u;
                prefill.total_tokens = 4u;
                prefill.is_decode_only = false;

                shelf::engine::StepOutput out{};
                out.logits_device = dev_logits;
                out.sampled_tokens_host = &tok;
                st = direct->forward_step(prefill, out);
                if (!st.ok()) {
                    std::fprintf(stderr, "qwen35 prefill failed: %s\n", st.message().c_str());
                    ok = false;
                } else {
                    std::vector<float> hl(vocab);
                    (void)hipMemcpy(hl.data(), dev_logits, vocab * sizeof(float),
                                    hipMemcpyDeviceToHost);
                    direct_trace.tokens.push_back(tok);
                    direct_trace.logits.push_back(std::move(hl));
                }

                if (ok) {
                    st = direct->export_slot_state(slot, snapshot_after_prefill);
                    if (!st.ok() || snapshot_after_prefill.empty()) {
                        std::fprintf(stderr, "qwen35 export_slot_state failed\n");
                        ok = false;
                    }
                }

                if (ok) {
                    int32_t draft_toks[2] = {-1, -1};
                    const uint32_t dpos = 4u;
                    const uint32_t doff[2] = {0u, 1u};
                    shelf::engine::StepBatch db{};
                    db.slot_ids = &slot;
                    db.token_ids = &tok;
                    db.positions = &dpos;
                    db.seq_offsets = doff;
                    db.num_seqs = 1u;
                    db.total_tokens = 1u;
                    db.is_decode_only = true;
                    st = direct->draft_propose(db, 2u, draft_toks);
                    if (!st.ok() || draft_toks[0] < 0 || draft_toks[1] < 0) {
                        std::fprintf(stderr, "qwen35 draft_propose failed: %s\n",
                                     st.message().c_str());
                        ok = false;
                    } else {
                        std::printf("[qwen35] MTP draft_propose OK: %d %d\n", draft_toks[0],
                                    draft_toks[1]);
                    }
                }

                for (uint32_t step = 0u; ok && step < 4u; ++step) {
                    const uint32_t cur_pos = 4u + step;
                    const int32_t cur_tok = direct_trace.tokens.back();
                    uint32_t doff[2] = {0u, 1u};
                    shelf::engine::StepBatch dec{};
                    dec.slot_ids = &slot;
                    dec.token_ids = &cur_tok;
                    dec.positions = &cur_pos;
                    dec.seq_offsets = doff;
                    dec.num_seqs = 1u;
                    dec.total_tokens = 1u;
                    dec.is_decode_only = true;
                    int32_t next_tok = -1;
                    shelf::engine::StepOutput dout{};
                    dout.logits_device = dev_logits;
                    dout.sampled_tokens_host = &next_tok;
                    st = direct->forward_step(dec, dout);
                    if (!st.ok()) {
                        std::fprintf(stderr, "qwen35 decode %u failed: %s\n", step,
                                     st.message().c_str());
                        ok = false;
                    } else {
                        std::vector<float> hl(vocab);
                        (void)hipMemcpy(hl.data(), dev_logits, vocab * sizeof(float),
                                        hipMemcpyDeviceToHost);
                        direct_trace.tokens.push_back(next_tok);
                        direct_trace.logits.push_back(std::move(hl));
                    }
                }

                if (ok) {
                    st = direct->import_slot_state(slot, snapshot_after_prefill);
                    if (!st.ok()) {
                        std::fprintf(stderr, "qwen35 import_slot_state failed\n");
                        ok = false;
                    } else {
                        const uint32_t cur_pos = 4u;
                        const int32_t cur_tok = direct_trace.tokens[0];
                        uint32_t doff[2] = {0u, 1u};
                        shelf::engine::StepBatch dec{};
                        dec.slot_ids = &slot;
                        dec.token_ids = &cur_tok;
                        dec.positions = &cur_pos;
                        dec.seq_offsets = doff;
                        dec.num_seqs = 1u;
                        dec.total_tokens = 1u;
                        dec.is_decode_only = true;
                        int32_t restored_tok = -1;
                        shelf::engine::StepOutput dout{};
                        dout.logits_device = dev_logits;
                        dout.sampled_tokens_host = &restored_tok;
                        st = direct->forward_step(dec, dout);
                        if (!st.ok() || restored_tok != direct_trace.tokens[1]) {
                            std::fprintf(stderr,
                                         "qwen35 state snapshot restore mismatch: got=%d exp=%d\n",
                                         restored_tok, direct_trace.tokens[1]);
                            ok = false;
                        }
                    }
                }
            }

            if (dev_logits != nullptr) {
                (void)hipFree(dev_logits);
            }
            (void)direct->shutdown();

            if (ok) {
                float max_abs_diff = 0.0f;
                for (std::size_t step = 0u; step < legacy_trace.logits.size(); ++step) {
                    float sd = 0.0f;
                    for (std::size_t i = 0u; i < legacy_trace.logits[step].size(); ++i) {
                        sd = std::max(
                            sd, std::fabs(legacy_trace.logits[step][i] - direct_trace.logits[step][i]));
                    }
                    std::printf("  [qwen35] step %zu: legacy_tok=%d direct_tok=%d max_abs_diff=%.6g\n",
                                step, legacy_trace.tokens[step], direct_trace.tokens[step],
                                static_cast<double>(sd));
                    max_abs_diff = std::max(max_abs_diff, sd);
                }
                if (legacy_trace.tokens != direct_trace.tokens || !(max_abs_diff < 1e-4f)) {
                    std::fprintf(stderr, "[qwen35] PARITY FAILED! max_abs_diff=%.6g\n",
                                 static_cast<double>(max_abs_diff));
                    ok = false;
                } else {
                    std::printf("[qwen35] PASS (max_abs_diff=%.6g, snapshot_bytes=%zu)\n",
                                static_cast<double>(max_abs_diff), snapshot_after_prefill.size());
                }
            }
        }
    }

    std::error_code ec;
    fs::remove_all(root, ec);
    return ok ? 0 : 1;
}
