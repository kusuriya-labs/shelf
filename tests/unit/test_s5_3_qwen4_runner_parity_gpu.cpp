#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/register_runners.h>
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

struct TensorEntry {
    std::string name;
    std::string dtype;
    std::vector<std::size_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
TensorEntry make_entry(std::string name, std::string dtype, std::vector<std::size_t> shape,
                       const std::vector<T>& vals) {
    TensorEntry e;
    e.name = std::move(name);
    e.dtype = std::move(dtype);
    e.shape = std::move(shape);
    e.bytes.resize(vals.size() * sizeof(T));
    if (!vals.empty()) {
        std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
    }
    return e;
}

std::vector<shelf::bf16_t> make_bf16_matrix(std::size_t rows, std::size_t cols, uint32_t seed,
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

std::vector<shelf::bf16_t> make_bf16_vec(std::size_t n, uint32_t seed, float base, float spread) {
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

std::vector<uint8_t> make_fp8_codes(std::size_t rows, std::size_t cols, uint32_t seed) {
    std::vector<uint8_t> out(rows * cols);
    uint64_t s = seed * 0x94D049BB133111EBull + 13ull;
    static constexpr uint8_t kSafeFp8[8] = {0x30u, 0x34u, 0x38u, 0x3Cu, 0xB0u, 0xB4u, 0xB8u, 0xBCu};
    for (std::size_t i = 0u; i < out.size(); ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        out[i] = kSafeFp8[(s >> 5) & 7u];
    }
    return out;
}

bool write_safetensors(const fs::path& path, const std::vector<TensorEntry>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    std::size_t offset = 0u;
    for (std::size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0u) {
            hdr << ",";
        }
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (std::size_t d = 0u; d < t.shape.size(); ++d) {
            if (d > 0u) {
                hdr << ",";
            }
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + t.bytes.size()) << "]}";
        offset += t.bytes.size();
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
        if (!t.bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(t.bytes.data()),
                      static_cast<std::streamsize>(t.bytes.size()));
        }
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

bool build_qwen4_moe_checkpoint(const fs::path& dir) {
    fs::create_directories(dir);
    const std::string cfg = R"({
  "model_type": "qwen4_moe",
  "tie_word_embeddings": false,
  "quantization_config": {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128]
  },
  "text_config": {
    "model_type": "qwen4_moe_text",
    "vocab_size": 256,
    "hidden_size": 128,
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
    },
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "norm_topk_prob": true,
    "hc_count": 2,
    "hc_lowrank": 32,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 64,
    "indexer_compress_ratio": 4,
    "ple_layer_ids": [1],
    "ple_embed_dim": 128,
    "ngram_size": 2,
    "heads_per_ngram": 1,
    "ngram_vocab_size_base": 128,
    "make_ngram_vocab_size_divisible_by": 128,
    "split_ngram_parts": 1,
    "ple_conv_kernel_size": 4,
    "eos_token_id": 2
  }
})";
    if (!write_text(dir / "config.json", cfg)) {
        return false;
    }
    auto parsed_cfg = shelf::qwen4::read_qwen4_text_config(dir.string());
    if (!parsed_cfg.ok()) {
        std::fprintf(stderr, "read_qwen4_text_config failed: %s\n",
                     parsed_cfg.status().message().c_str());
        return false;
    }
    auto padded_rows_res = shelf::qwen4::qwen4_ple_padded_rows(parsed_cfg.value(), 0u);
    if (!padded_rows_res.ok()) {
        return false;
    }
    const std::size_t ple_rows = padded_rows_res.value();

    constexpr std::size_t V = 256;
    constexpr std::size_t H = 128;
    constexpr std::size_t HC = 2;
    constexpr std::size_t W = HC * H;
    constexpr std::size_t LR = 32;
    constexpr std::size_t E = 4;
    constexpr std::size_t I = 128;
    constexpr std::size_t SI = 128;
    constexpr std::size_t CONV = 384;
    constexpr std::size_t VAL = 128;
    constexpr std::size_t VH = 2;
    constexpr std::size_t Q = 256;
    constexpr std::size_t KV = 128;
    constexpr std::size_t HD = 128;
    constexpr std::size_t IDX_QK = 4 * 128 + 128;

    std::vector<TensorEntry> ts;
    uint32_t seed = 900u;
    const std::string base = "model.language_model.";
    auto add_bf16 = [&](const std::string& name, std::vector<std::size_t> shape,
                        const std::vector<shelf::bf16_t>& data) {
        ts.push_back(make_entry(name, "BF16", std::move(shape), data));
    };

    add_bf16(base + "embed_tokens.weight", {V, H}, make_bf16_matrix(V, H, seed++, 0.25f));
    add_bf16(base + "lm_head.weight", {V, H}, make_bf16_matrix(V, H, seed++, 0.15f));
    add_bf16(base + "hyper_connection_mixer.input_mix_weight_down.weight", {LR, W},
             make_bf16_matrix(LR, W, seed++, 0.1f));
    add_bf16(base + "hyper_connection_mixer.input_mix_weight_up.weight", {W, LR},
             make_bf16_matrix(W, LR, seed++, 0.1f));
    add_bf16(base + "hyper_connection_mixer.hc_norm.weight", {W},
             make_bf16_vec(W, seed++, 0.0f, 0.05f));

    for (std::size_t li = 0u; li < 2u; ++li) {
        const std::string p = base + "layers." + std::to_string(li) + ".";
        for (const char* hc_sub : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
            const std::string hp = p + hc_sub;
            add_bf16(hp + "input_mix_weight_down.weight", {LR, W},
                     make_bf16_matrix(LR, W, seed++, 0.08f));
            add_bf16(hp + "input_mix_weight_up.weight", {W, LR},
                     make_bf16_matrix(W, LR, seed++, 0.08f));
            add_bf16(hp + "block_inject_weight.weight", {HC, W},
                     make_bf16_matrix(HC, W, seed++, 0.08f));
            add_bf16(hp + "hc_norm.weight", {W}, make_bf16_vec(W, seed++, 0.0f, 0.05f));
        }

        if (li == 0u) {
            add_bf16(p + "linear_attn.in_proj_qkv.weight", {CONV, H},
                     make_bf16_matrix(CONV, H, seed++, 0.08f));
            add_bf16(p + "linear_attn.in_proj_z.weight", {VAL, H},
                     make_bf16_matrix(VAL, H, seed++, 0.08f));
            add_bf16(p + "linear_attn.in_proj_a.weight", {VH, H},
                     make_bf16_matrix(VH, H, seed++, 0.08f));
            add_bf16(p + "linear_attn.in_proj_b.weight", {VH, H},
                     make_bf16_matrix(VH, H, seed++, 0.08f));
            add_bf16(p + "linear_attn.out_proj.weight", {H, VAL},
                     make_bf16_matrix(H, VAL, seed++, 0.08f));
            add_bf16(p + "linear_attn.conv1d.weight", {CONV, 1, 4},
                     make_bf16_matrix(CONV, 4, seed++, 0.1f));
            add_bf16(p + "linear_attn.norm.weight", {64}, make_bf16_vec(64, seed++, 1.0f, 0.05f));
            add_bf16(p + "linear_attn.A_log", {VH}, make_bf16_vec(VH, seed++, -1.0f, 0.1f));
            add_bf16(p + "linear_attn.dt_bias", {VH}, make_bf16_vec(VH, seed++, 0.0f, 0.1f));
            add_bf16(p + "ple.key_proj.weight", {W, H}, make_bf16_matrix(W, H, seed++, 0.08f));
            add_bf16(p + "ple.value_proj.weight", {H, H}, make_bf16_matrix(H, H, seed++, 0.08f));
            add_bf16(p + "ple.conv1d.weight", {W, 1, 4}, make_bf16_matrix(W, 4, seed++, 0.08f));
            add_bf16(p + "ple.norm_key.weight", {W}, make_bf16_vec(W, seed++, 0.0f, 0.05f));
            add_bf16(p + "ple.norm_query.weight", {W}, make_bf16_vec(W, seed++, 0.0f, 0.05f));
            add_bf16(p + "ple.norm_conv.weight", {W}, make_bf16_vec(W, seed++, 0.0f, 0.05f));
            ts.push_back(make_entry(p + "ple.ple_embedding.ngram_embedding.shard_0.weight",
                                    "F8_E4M3", {ple_rows, H}, make_fp8_codes(ple_rows, H, seed++)));
            add_bf16(p + "ple.ple_embedding.ngram_embedding.weight_scale", {1},
                     {f32_to_bf16(0.25f)});
        } else {
            add_bf16(p + "self_attn.q_proj.weight", {2 * Q, H},
                     make_bf16_matrix(2 * Q, H, seed++, 0.08f));
            add_bf16(p + "self_attn.k_proj.weight", {KV, H},
                     make_bf16_matrix(KV, H, seed++, 0.08f));
            add_bf16(p + "self_attn.v_proj.weight", {KV, H},
                     make_bf16_matrix(KV, H, seed++, 0.08f));
            add_bf16(p + "self_attn.o_proj.weight", {H, Q},
                     make_bf16_matrix(H, Q, seed++, 0.08f));
            add_bf16(p + "self_attn.q_norm.weight", {HD}, make_bf16_vec(HD, seed++, 0.0f, 0.05f));
            add_bf16(p + "self_attn.k_norm.weight", {HD}, make_bf16_vec(HD, seed++, 0.0f, 0.05f));
            add_bf16(p + "self_attn.indexer.index_qk_proj.weight", {IDX_QK, H},
                     make_bf16_matrix(IDX_QK, H, seed++, 0.08f));
            add_bf16(p + "self_attn.indexer.q_layernorm.weight", {HD},
                     make_bf16_vec(HD, seed++, 0.0f, 0.05f));
            add_bf16(p + "self_attn.indexer.k_layernorm.weight", {HD},
                     make_bf16_vec(HD, seed++, 0.0f, 0.05f));
        }

        add_bf16(p + "mlp.gate.weight", {E, H}, make_bf16_matrix(E, H, seed++, 0.12f));
        add_bf16(p + "mlp.shared_expert_gate.weight", {1, H},
                 make_bf16_matrix(1, H, seed++, 0.12f));
        add_bf16(p + "mlp.shared_expert.gate_proj.weight", {SI, H},
                 make_bf16_matrix(SI, H, seed++, 0.08f));
        add_bf16(p + "mlp.shared_expert.up_proj.weight", {SI, H},
                 make_bf16_matrix(SI, H, seed++, 0.08f));
        add_bf16(p + "mlp.shared_expert.down_proj.weight", {H, SI},
                 make_bf16_matrix(H, SI, seed++, 0.08f));

        for (std::size_t ex = 0u; ex < E; ++ex) {
            const std::string ep = p + "mlp.experts." + std::to_string(ex) + ".";
            for (const char* proj : {"gate_proj", "up_proj", "down_proj"}) {
                const std::size_t rows = (std::strcmp(proj, "down_proj") == 0) ? H : I;
                const std::size_t cols = (std::strcmp(proj, "down_proj") == 0) ? I : H;
                ts.push_back(make_entry(ep + proj + ".weight", "F8_E4M3", {rows, cols},
                                        make_fp8_codes(rows, cols, seed++)));
                const std::vector<float> scale_inv = {0.0625f + 0.01f * static_cast<float>(ex)};
                ts.push_back(make_entry(ep + proj + ".weight_scale_inv", "F32", {1, 1}, scale_inv));
            }
        }
    }

    std::ostringstream idx;
    idx << "{\"metadata\":{},\"weight_map\":{";
    for (std::size_t i = 0u; i < ts.size(); ++i) {
        if (i > 0u) {
            idx << ",";
        }
        idx << "\"" << ts[i].name << "\":\"model.safetensors\"";
    }
    idx << "}}";
    if (!write_text(dir / "model.safetensors.index.json", idx.str())) {
        return false;
    }
    return write_safetensors(dir / "model.safetensors", ts);
}

struct RunTrace {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> logits;
};

int32_t argmax_host(const std::vector<float>& logits) {
    int32_t best = 0;
    float best_v = logits[0];
    for (std::size_t i = 1u; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = static_cast<int32_t>(i);
        }
    }
    return best;
}

shelf::Result<RunTrace> run_legacy_qwen4(const std::string& model_dir,
                                         const std::vector<int32_t>& prompt,
                                         uint32_t decode_steps) {
    auto arena_res = shelf::gpu::GpuArena::create(0, 384ull * 1024ull * 1024ull);
    if (!arena_res.ok()) {
        return arena_res.status();
    }
    auto arena = arena_res.release();
    hipStream_t stream = nullptr;
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) {
        (void)arena.shutdown();
        return shelf::Status::hip_error("legacy stream", "create failed", __FILE__, __LINE__);
    }

    shelf::models::ModelLoadConfig load_cfg{};
    load_cfg.model_dir = model_dir;
    load_cfg.lm_head_int8_w32 = false;
    auto loaded_res = shelf::models::LoadedModel::load(load_cfg, arena, stream);
    if (!loaded_res.ok()) {
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        return loaded_res.status();
    }
    auto loaded = loaded_res.release();

    shelf::runtime::ExecutorConfig ecfg{};
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 2u;
    ecfg.max_scheduled_output_rows = 2u;
    ecfg.max_context_tokens = 128u;

    auto def_res = loaded.build_model_definition(ecfg);
    if (!def_res.ok()) {
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        return def_res.status();
    }
    auto def = def_res.release();

    auto kv_res = shelf::state::PagedKVPool::create(
        arena, 32u, 16u, def.config.kv.num_attention_layers, def.config.kv.kv_heads,
        def.config.kv.head_dim, shelf::kernel::KVCacheDType::BF16);
    auto slot_res = shelf::state::SequenceSlotPool::create(arena, 2u, 16u);
    auto gdn_res = shelf::state::GdnStatePool::create(arena, 2u, loaded.gdn_state_layout());
    if (!kv_res.ok() || !slot_res.ok() || !gdn_res.ok()) {
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        return shelf::Status::invalid_state("legacy state pool create failed", __FILE__, __LINE__);
    }
    auto kv_pool = kv_res.release();
    auto slot_pool = slot_res.release();
    auto gdn_pool = gdn_res.release();

    auto ex_res = shelf::runtime::create_executor(std::move(def), slot_pool, gdn_pool, kv_pool,
                                                  arena);
    if (!ex_res.ok()) {
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        return ex_res.status();
    }
    auto ex = ex_res.release();

    auto seq_res =
        shelf::state::create_paged_sequence_state(slot_pool, gdn_pool, kv_pool, 128u, stream);
    if (!seq_res.ok()) {
        (void)shelf::runtime::executor_shutdown(ex);
        (void)hipStreamDestroy(stream);
        (void)arena.shutdown();
        return seq_res.status();
    }
    auto seq = seq_res.release();
    if (ex.qsa_state_pool) {
        auto st = ex.qsa_state_pool->initialize(seq.slot, stream);
        if (!st.ok()) {
            (void)shelf::state::release_paged_sequence_state(seq, stream);
            (void)shelf::runtime::executor_shutdown(ex);
            (void)hipStreamDestroy(stream);
            (void)arena.shutdown();
            return st;
        }
    }
    if (ex.ple_conv_state_pool) {
        auto st = ex.ple_conv_state_pool->initialize(seq.slot, stream);
        if (!st.ok()) {
            (void)shelf::state::release_paged_sequence_state(seq, stream);
            (void)shelf::runtime::executor_shutdown(ex);
            (void)hipStreamDestroy(stream);
            (void)arena.shutdown();
            return st;
        }
    }

    RunTrace trace;
    std::vector<int32_t> step_tokens = prompt;
    const uint32_t vocab = 256u;

    for (uint32_t step = 0u; step <= decode_steps; ++step) {
        const bool is_decode = step > 0u;
        const uint32_t ntok = static_cast<uint32_t>(step_tokens.size());
        auto rsv = shelf::state::reserve_sequence_append(seq, ntok, stream);
        if (!rsv.ok()) {
            (void)shelf::state::release_paged_sequence_state(seq, stream);
            (void)shelf::runtime::executor_shutdown(ex);
            (void)hipStreamDestroy(stream);
            (void)arena.shutdown();
            return rsv;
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
        sb.token_ids = step_tokens.data();
        sb.token_ids_location = shelf::scheduling::TokenIdsLocation::Host;
        sb.requests = std::span<const shelf::scheduling::ScheduledRequest>(&sr, 1u);
        sb.num_tokens = ntok;
        sb.num_requests = 1u;
        sb.num_decode_requests = is_decode ? 1u : 0u;
        sb.num_prefill_requests = is_decode ? 0u : 1u;

        auto out_res = shelf::runtime::execute_batch(ex, sb, stream);
        if (!out_res.ok()) {
            (void)shelf::state::release_paged_sequence_state(seq, stream);
            (void)shelf::runtime::executor_shutdown(ex);
            (void)hipStreamDestroy(stream);
            (void)arena.shutdown();
            return out_res.status();
        }
        auto out = out_res.release();
        int32_t sampled = -1;
        std::vector<float> logits(vocab, 0.0f);
        (void)hipMemcpyAsync(&sampled, out.sampled_tokens.data<int32_t>(), sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream);
        (void)hipMemcpyAsync(logits.data(), out.logits.data<float>(), vocab * sizeof(float),
                             hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        trace.tokens.push_back(sampled);
        trace.logits.push_back(std::move(logits));
        step_tokens = {sampled};
    }

    (void)shelf::state::release_paged_sequence_state(seq, stream);
    (void)shelf::runtime::executor_shutdown(ex);
    (void)hipStreamDestroy(stream);
    (void)arena.shutdown();
    return trace;
}

shelf::Result<RunTrace> run_direct_qwen4(const std::string& model_dir,
                                         const std::vector<int32_t>& prompt,
                                         uint32_t decode_steps,
                                         bool test_snapshot_restore) {
    shelf::engine::ModelRegistry reg;
    auto st = shelf::models::register_builtin_runners(reg);
    if (!st.ok()) {
        return st;
    }
    shelf::engine::RunnerOpenConfig cfg{};
    cfg.model_dir = model_dir;
    cfg.devices = {0};
    cfg.max_seq_len = 128u;
    cfg.max_concurrent_requests = 2u;
    cfg.page_tokens = 16u;
    cfg.arena_bytes = 256ull * 1024ull * 1024ull;
    cfg.kv_cache_dtype = "bf16";

    auto runner_res = reg.create_for_model_dir(model_dir, cfg);
    if (!runner_res.ok()) {
        return runner_res.status();
    }
    auto runner = runner_res.release();

    const uint32_t vocab = 256u;
    float* logits_dev = nullptr;
    if (hipMalloc(&logits_dev, vocab * sizeof(float)) != hipSuccess) {
        (void)runner->shutdown();
        return shelf::Status::hip_error("alloc logits", "hipMalloc failed", __FILE__, __LINE__);
    }

    RunTrace trace;
    std::vector<int32_t> step_tokens = prompt;
    uint32_t pos = 0u;
    std::vector<uint8_t> snapshot;
    int32_t token_after_step0 = -1;

    for (uint32_t step = 0u; step <= decode_steps; ++step) {
        std::vector<uint32_t> positions(step_tokens.size());
        for (std::size_t i = 0u; i < step_tokens.size(); ++i) {
            positions[i] = pos + static_cast<uint32_t>(i);
        }
        uint32_t slot_id = 0u;
        uint32_t offsets[2] = {0u, static_cast<uint32_t>(step_tokens.size())};
        shelf::scheduling::SamplingConfig samp{};
        samp.temperature = 0.0f;
        uint64_t seed = 0u;
        shelf::engine::BatchSamplingView sview{};
        sview.per_seq_configs = &samp;
        sview.per_seq_rng_seeds = &seed;
        sview.num_seqs = 1u;

        shelf::engine::StepBatch batch{};
        batch.slot_ids = &slot_id;
        batch.token_ids = step_tokens.data();
        batch.positions = positions.data();
        batch.seq_offsets = offsets;
        batch.num_seqs = 1u;
        batch.total_tokens = static_cast<uint32_t>(step_tokens.size());
        batch.is_decode_only = (step > 0u);
        batch.sampling = &sview;

        int32_t sampled = -1;
        shelf::engine::StepOutput out{};
        out.logits_device = logits_dev;
        out.sampled_tokens_host = &sampled;
        out.num_output_rows = 1u;

        st = runner->forward_step(batch, out);
        if (!st.ok()) {
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return st;
        }

        std::vector<float> logits(vocab, 0.0f);
        (void)hipMemcpy(logits.data(), logits_dev, vocab * sizeof(float), hipMemcpyDeviceToHost);
        const int32_t argmax_tok = argmax_host(logits);
        if (sampled != argmax_tok) {
            std::fprintf(stderr, "qwen4 direct sampled=%d != argmax=%d at step %u\n", sampled,
                         argmax_tok, step);
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return shelf::Status::invalid_state("sampled mismatch", __FILE__, __LINE__);
        }

        pos += static_cast<uint32_t>(step_tokens.size());
        shelf::engine::CommitPlan commit{};
        commit.slot_ids = &slot_id;
        commit.new_seq_lengths = &pos;
        commit.num_seqs = 1u;
        st = runner->commit_or_rollback(commit);
        if (!st.ok()) {
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return st;
        }

        if (test_snapshot_restore && step == 0u) {
            st = runner->export_slot_state(0u, snapshot);
            if (!st.ok() || snapshot.empty()) {
                (void)hipFree(logits_dev);
                (void)runner->shutdown();
                return shelf::Status::invalid_state("export_slot_state failed", __FILE__, __LINE__);
            }
            token_after_step0 = sampled;
        }

        trace.tokens.push_back(sampled);
        trace.logits.push_back(std::move(logits));
        step_tokens = {sampled};
    }

    if (test_snapshot_restore) {
        uint32_t slot1 = 1u;
        std::vector<uint32_t> p0(prompt.size());
        for (std::size_t i = 0u; i < prompt.size(); ++i) {
            p0[i] = static_cast<uint32_t>(i);
        }
        uint32_t off0[2] = {0u, static_cast<uint32_t>(prompt.size())};
        shelf::scheduling::SamplingConfig samp{};
        samp.temperature = 0.0f;
        uint64_t seed = 0u;
        shelf::engine::BatchSamplingView sview{};
        sview.per_seq_configs = &samp;
        sview.per_seq_rng_seeds = &seed;
        sview.num_seqs = 1u;
        shelf::engine::StepBatch b0{};
        b0.slot_ids = &slot1;
        b0.token_ids = prompt.data();
        b0.positions = p0.data();
        b0.seq_offsets = off0;
        b0.num_seqs = 1u;
        b0.total_tokens = static_cast<uint32_t>(prompt.size());
        b0.sampling = &sview;
        int32_t s0 = -1;
        shelf::engine::StepOutput o0{};
        o0.sampled_tokens_host = &s0;
        o0.num_output_rows = 1u;
        st = runner->forward_step(b0, o0);
        if (!st.ok()) {
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return st;
        }
        uint32_t len1 = static_cast<uint32_t>(prompt.size());
        shelf::engine::CommitPlan c0{};
        c0.slot_ids = &slot1;
        c0.new_seq_lengths = &len1;
        c0.num_seqs = 1u;
        st = runner->commit_or_rollback(c0);
        if (!st.ok()) {
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return st;
        }

        st = runner->import_slot_state(1u, snapshot);
        if (!st.ok()) {
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return st;
        }

        uint32_t pos1 = static_cast<uint32_t>(prompt.size());
        uint32_t off1[2] = {0u, 1u};
        shelf::engine::StepBatch b1{};
        b1.slot_ids = &slot1;
        b1.token_ids = &token_after_step0;
        b1.positions = &pos1;
        b1.seq_offsets = off1;
        b1.num_seqs = 1u;
        b1.total_tokens = 1u;
        b1.is_decode_only = true;
        b1.sampling = &sview;
        int32_t s1 = -1;
        shelf::engine::StepOutput o1{};
        o1.sampled_tokens_host = &s1;
        o1.num_output_rows = 1u;
        st = runner->forward_step(b1, o1);
        if (!st.ok()) {
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return st;
        }
        if (s1 != trace.tokens[1]) {
            std::fprintf(stderr, "qwen4 snapshot restore mismatch: got=%d expected=%d\n", s1,
                         trace.tokens[1]);
            (void)hipFree(logits_dev);
            (void)runner->shutdown();
            return shelf::Status::invalid_state("snapshot mismatch", __FILE__, __LINE__);
        }
        std::printf("  [PASS] qwen4 snapshot export/import: %zu bytes, restored token=%d\n",
                    snapshot.size(), s1);
    }

    (void)hipFree(logits_dev);
    (void)runner->shutdown();
    return trace;
}

}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::printf("SKIP: no HIP device\n");
        return 77;
    }
    const fs::path tmp =
        fs::temp_directory_path() / ("shelf_s5_3_qwen4_" + std::to_string(::getpid()));
    if (!build_qwen4_moe_checkpoint(tmp)) {
        std::fprintf(stderr, "FAIL: build_qwen4_moe_checkpoint\n");
        return 1;
    }

    const std::vector<int32_t> prompt = {5, 19, 42, 77, 103};
    constexpr uint32_t kDecodeSteps = 4u;

    ::setenv("SHELF_LM_HEAD_INT8", "0", 1);
    ::setenv("SHELF_QSA_INDEX_DTYPE", "bf16", 1);

    auto leg_res = run_legacy_qwen4(tmp.string(), prompt, kDecodeSteps);
    if (!leg_res.ok()) {
        std::fprintf(stderr, "FAIL: legacy qwen4: %s\n", leg_res.status().message().c_str());
        fs::remove_all(tmp);
        return 1;
    }
    auto dir_res = run_direct_qwen4(tmp.string(), prompt, kDecodeSteps, true);
    if (!dir_res.ok()) {
        std::fprintf(stderr, "FAIL: direct qwen4: %s\n", dir_res.status().message().c_str());
        fs::remove_all(tmp);
        return 1;
    }

    const auto& leg = leg_res.value();
    const auto& dir = dir_res.value();
    float max_diff = 0.0f;
    for (std::size_t s = 0u; s < leg.logits.size(); ++s) {
        float step_diff = 0.0f;
        for (std::size_t i = 0u; i < leg.logits[s].size(); ++i) {
            step_diff = std::max(step_diff, std::fabs(leg.logits[s][i] - dir.logits[s][i]));
        }
        std::printf("  [qwen4] step %zu: legacy_tok=%d direct_tok=%d max_abs_diff=%.6g\n",
                    s, leg.tokens[s], dir.tokens[s], static_cast<double>(step_diff));
        max_diff = std::max(max_diff, step_diff);
        if (leg.tokens[s] != dir.tokens[s]) {
            std::fprintf(stderr, "FAIL: qwen4 token mismatch at step %zu: legacy=%d direct=%d\n",
                         s, leg.tokens[s], dir.tokens[s]);
            fs::remove_all(tmp);
            return 1;
        }
    }
    if (max_diff > 1e-3f) {
        std::fprintf(stderr, "FAIL: qwen4 max_abs_diff=%g exceeds 1e-3\n", max_diff);
        fs::remove_all(tmp);
        return 1;
    }

    std::printf("[PASS] qwen4_moe (GDN+QSA+HC+MoE-FP8) parity: max_abs_diff=%g tokens=", max_diff);
    for (int32_t t : dir.tokens) {
        std::printf(" %d", t);
    }
    std::printf("\n");
    fs::remove_all(tmp);
    return 0;
}
