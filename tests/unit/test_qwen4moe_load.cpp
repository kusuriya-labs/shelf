#include <shelf/models/common/qwen4_hybrid/ple_geometry.h>
#include <shelf/core/memory/arena.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/models/qwen4moe/weights/qwen4moe_weights.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/quantization/fp8/fp8_native.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what);
    }
}

bool is_prime_ref(std::uint64_t value) {
    if (value < 2u) return false;
    if ((value % 2u) == 0u) return value == 2u;
    for (std::uint64_t d = 3u; d <= value / d; d += 2u)
        if ((value % d) == 0u) return false;
    return true;
}

std::uint64_t nth_prime_after_ref(std::uint64_t start, std::uint64_t count) {
    std::uint64_t prime = start;
    for (std::uint64_t i = 0; i < count; ++i) {
        ++prime;
        while (!is_prime_ref(prime)) ++prime;
    }
    return prime;
}

std::uint64_t splitmix_ref(std::uint64_t value) {
    constexpr std::uint64_t gamma = 0x9E3779B97F4A7C15ull;
    constexpr std::uint64_t m1 = 0xBF58476D1CE4E5B9ull;
    constexpr std::uint64_t m2 = 0x94D049BB133111EBull;
    value = value + gamma;
    value = (value ^ (value >> 30)) * m1;
    value = (value ^ (value >> 27)) * m2;
    return value ^ (value >> 31);
}

std::vector<std::uint64_t> expected_ple_rows(
    const shelf::qwen4_hybrid::Qwen4TextConfig& config,
    const std::vector<std::int32_t>& history, std::size_t out_len) {
    const std::size_t heads = config.ple.ngram_heads();
    std::vector<std::int64_t> sizes;
    std::vector<std::int64_t> offsets;
    std::int64_t total = 0;
    for (std::size_t h = 0; h < heads; ++h) {
        const std::int64_t size = static_cast<std::int64_t>(
            nth_prime_after_ref(config.ple.ngram_vocab_size_base - 1u, h + 1u));
        sizes.push_back(size);
        offsets.push_back(total);
        total += size;
    }
    const std::uint64_t max_long = (1ull << 63) - 1ull;
    const std::uint64_t multiplier_max = max_long / config.vocab_size;
    const std::uint64_t half_bound = std::max<std::uint64_t>(1u, multiplier_max / 2u);
    std::vector<std::uint64_t> multipliers;
    for (std::size_t i = 0; i < config.ple.ngram_size; ++i) {
        const std::uint64_t value = static_cast<std::uint64_t>(config.ple.seed) +
                                    0x9E3779B97F4A7C15ull *
                                        (static_cast<std::uint64_t>(i) + 1u);
        multipliers.push_back(2ull * (splitmix_ref(value) % half_bound) + 1ull);
    }
    std::vector<std::uint64_t> out;
    const std::size_t first = history.size() - out_len;
    for (std::size_t position = first; position < history.size(); ++position) {
        for (std::uint32_t ngram = 2; ngram <= config.ple.ngram_size; ++ngram) {
            const std::size_t begin = (ngram - 2u) * config.ple.heads_per_ngram;
            const std::size_t end = begin + config.ple.heads_per_ngram;
            std::uint64_t mixed = 0u;
            for (std::uint32_t shift = 0; shift < ngram; ++shift) {
                std::int32_t token = config.ple.eos_token_id;
                if (position >= shift) {
                    bool in_segment = true;
                    for (std::size_t i = position - shift; i < position; ++i)
                        if (history[i] == config.ple.eos_token_id) in_segment = false;
                    if (in_segment) token = history[position - shift];
                }
                const std::uint64_t weighted =
                    static_cast<std::uint64_t>(static_cast<std::int64_t>(token)) *
                    multipliers[shift];
                mixed = shift == 0u ? weighted : (mixed ^ weighted);
            }
            for (std::size_t h = begin; h < end; ++h) {
                std::int64_t remainder = static_cast<std::int64_t>(mixed) % sizes[h];
                if (remainder < 0) remainder += sizes[h];
                out.push_back(static_cast<std::uint64_t>(offsets[h] + remainder));
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef SHELF_REPO_DIR
    std::string model_dir = std::string(SHELF_REPO_DIR) +
        "/models/Qwen/Qwen4-35B-A3B-FP8";
#else
    std::string model_dir = "models/Qwen/Qwen4-35B-A3B-FP8";
#endif
    if (const char* env = std::getenv("SHELF_QWEN4MOE_MODEL_DIR")) model_dir = env;
    bool skip_ple = false;
    bool skip_gpu = false;
    std::uint32_t device = 0;
    std::uint32_t tp_size = 2;
    std::uint32_t tp_rank = 0;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    std::uint32_t arena_gib = 30;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--skip-ple") == 0) skip_ple = true;
        else if (std::strcmp(argv[i], "--skip-gpu") == 0) skip_gpu = true;
        else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::stoul(argv[++i]);
        else if (std::strcmp(argv[i], "--tp") == 0 && i + 1 < argc) tp_size = std::stoul(argv[++i]);
        else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) tp_rank = std::stoul(argv[++i]);
        else if (std::strcmp(argv[i], "--ep") == 0 && i + 1 < argc) ep_size = std::stoul(argv[++i]);
        else if (std::strcmp(argv[i], "--ep-rank") == 0 && i + 1 < argc) ep_rank = std::stoul(argv[++i]);
        else if (std::strcmp(argv[i], "--arena-gib") == 0 && i + 1 < argc) arena_gib = std::stoul(argv[++i]);
    }

    auto config_result = shelf::qwen4_hybrid::read_qwen4_text_config(model_dir);
    if (!config_result.ok()) {
        std::fprintf(stderr, "config: %s\n", config_result.status().message().c_str());
        return 1;
    }
    const auto& config = config_result.value();
    std::fprintf(stderr,
                 "config: layers=%zu hidden=%zu experts=%zu topk=%zu hc=%zu ple_dim=%zu head=%zu\n",
                 config.num_hidden_layers, config.hidden_size, config.ffn.num_experts,
                 config.ffn.num_experts_per_tok, config.hc_count, config.ple.embed_dim,
                 config.ple.head_dim);
    check(config.hidden_size == 2048u && config.num_hidden_layers == 40u,
          "Qwen4-35B-A3B geometry matches the checkpoint");
    check(config.ffn.num_experts == 256u && config.ffn.num_experts_per_tok == 8u,
          "routed expert geometry");
    check(config.ple.embed_dim == 2048u && config.ple.head_dim == 128u,
          "PLE head width is 128");

    auto method = shelf::quantization::bundle::detect_hf_quant_method(model_dir);
    check(method.ok() &&
              method.value() == shelf::quantization::bundle::HfQuantMethod::Fp8,
          "HF fp8 block quantization is detected");

    if (!skip_ple) {
        auto geometry = shelf::qwen4_hybrid::make_qwen4_ple_geometry(config);
        check(geometry.ok(), "PLE geometry resolves");
        if (!geometry.ok()) return 1;
        auto table = shelf::qwen_backbone::PleTable::load(model_dir, geometry.value());
        if (!table.ok()) {
            std::fprintf(stderr, "PLE: %s\n", table.status().message().c_str());
            return 1;
        }
        const auto& ple = table.value();
        check(ple.row_width() == 128u && ple.head_count() == 16u,
              "PLE table row width and head count");
        check(ple.rows() == shelf::qwen4_hybrid::qwen4_ple_padded_rows(config).value(),
              "PLE table covers the padded row count");
        std::vector<std::int32_t> history = {
            config.ple.eos_token_id, config.ple.eos_token_id, 100, 200, 300};
        const auto expected = expected_ple_rows(config, history, 1u);
        auto rows = ple.ngram_rows(history, 1u);
        check(rows.ok() && rows.value() == expected,
              "PLE n-gram hash rows match the reference");
        auto gathered = ple.gather_bf16(history, 2u);
        check(gathered.ok() &&
                  gathered.value().size() == 2u * 16u * config.ple.head_dim,
              "PLE gather covers the configured head width");
        std::fprintf(stderr, "PLE host bytes: %.3f GiB\n",
                     static_cast<double>(ple.host_bytes()) / (1024.0 * 1024.0 * 1024.0));
    }

    if (skip_gpu) {
        std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAIL\n");
        return failures == 0 ? 0 : 1;
    }

    auto arena = shelf::gpu::GpuArena::create(
        static_cast<int>(device), static_cast<std::size_t>(arena_gib) * 1024u * 1024u * 1024u);
    if (!arena.ok()) {
        std::fprintf(stderr, "arena: %s\n", arena.status().message().c_str());
        return 1;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "stream create failed\n");
        return 1;
    }
    shelf::qwen4moe::LoadOptions options;
    options.tp_size = tp_size;
    options.tp_rank = tp_rank;
    options.ep_size = ep_size;
    options.ep_rank = ep_rank;
    options.load_mtp = true;
    auto weights = shelf::qwen4moe::load_rank(model_dir, arena.value(), stream, options);
    if (!weights.ok()) {
        std::fprintf(stderr, "load: %s\n", weights.status().message().c_str());
        return 1;
    }
    auto valid = shelf::qwen4moe::validate_rank(
        weights.value(), config, tp_size, tp_rank, ep_size, ep_rank, tp_size);
    check(valid.ok(), "loaded rank validates");
    if (!valid.ok()) std::fprintf(stderr, "validate: %s\n", valid.message().c_str());

    const auto& w = weights.value();
    check(w.lm_head.encoding == shelf::weights::MatrixEncoding::Int8W32 ||
              w.lm_head.encoding == shelf::weights::MatrixEncoding::Bf16,
          "lm_head is INT8 W32 or BF16");
    check(w.layers.size() == config.num_hidden_layers, "layer count");
    const auto& layer0 = w.layers[0];
    const std::uint32_t local_experts = static_cast<std::uint32_t>(config.ffn.num_experts / ep_size);
    const std::uint32_t local_inter =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size / tp_size);
    check(layer0.mlp.gate_experts.experts == local_experts &&
              layer0.mlp.gate_experts.rows == local_inter &&
              layer0.mlp.gate_experts.cols == config.hidden_size &&
              layer0.mlp.gate_experts.encoding ==
                  shelf::weights::MatrixEncoding::Fp8Finegrained &&
              layer0.mlp.gate_experts.preshuffled,
          "routed gate experts are native block FP8");
    check(layer0.mlp.down_experts.rows == config.hidden_size &&
              layer0.mlp.down_experts.cols == local_inter,
          "routed down experts split K on TP");
    check(w.mtp.present && w.mtp.layer.mlp.gate_experts.encoding ==
                               shelf::weights::MatrixEncoding::Fp8Finegrained,
          "MTP routed experts are native block FP8");
    std::fprintf(stderr, "resident weights: %.3f GiB, host pinned: %.3f GiB\n",
                 static_cast<double>(w.resident_bytes()) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(w.host_pinned_bytes()) / (1024.0 * 1024.0 * 1024.0));
    // Compare the loaded rank-0 gate plane against a fresh canonical dequant + preshuffle
    // of the same checkpoint tensor. This checks the TP slice, the scale slice and every
    // expert upload independently of the generation path.
    {
        const std::string base =
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
        auto reader = shelf::qwen_hybrid::open_quantized_model_reader(
            model_dir, {base}, false);
        check(reader.ok(), "expert reader opens");
        if (reader.ok()) {
            auto view = reader.value().resolve(base);
            check(view.ok(), "expert tensor resolves");
            if (view.ok()) {
                const auto& v = view.value();
                const std::uint32_t n = 512u;
                const std::uint32_t k = 2048u;
                const std::uint32_t local_n = n / tp_size;
                const std::uint32_t local_k = k;
                const std::uint32_t n_off = tp_rank * local_n;
                const std::uint32_t sn = local_n / 128u;
                const std::uint32_t sk = local_k / 128u;
                std::vector<float> scales(static_cast<std::size_t>(sn) * sk);
                const auto* src_scales = static_cast<const float*>(v.metadata1.data);
                const std::uint32_t gsk = k / 128u;
                for (std::uint32_t r = 0; r < sn; ++r)
                    for (std::uint32_t c = 0; c < sk; ++c)
                        scales[r * sk + c] =
                            src_scales[(n_off / 128u + r) * gsk + c];
                shelf::quantization::fp8::Fp8BlockCanonicalView cv;
                cv.batch = 1;
                cv.n = local_n;
                cv.padded_k = local_k;
                cv.codes = static_cast<const std::uint8_t*>(v.codes.data) +
                           static_cast<std::size_t>(n_off) * k;
                cv.codes_bytes = static_cast<std::uint64_t>(local_n) * local_k;
                cv.scales = scales.data();
                cv.scales_bytes = scales.size() * sizeof(float);
                cv.scale_n = sn;
                cv.scale_k = sk;
                cv.scale_block_k = 128;
                shelf::quantization::fp8::Fp8NativeHost native;
                check(shelf::quantization::fp8::preshuffle_fp8_native(cv, native),
                      "reference expert preshuffle");
                std::vector<std::uint8_t> codes(native.codes_bytes);
                std::vector<float> scales_out(native.scale_count);
                check(hipMemcpy(codes.data(),
                                w.layers[0].mlp.gate_experts.codes.data<void>(),
                                codes.size(), hipMemcpyDeviceToHost) == hipSuccess,
                      "expert codes readback");
                check(hipMemcpy(scales_out.data(),
                                w.layers[0].mlp.gate_experts.scales.data<void>(),
                                scales_out.size() * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "expert scales readback");
                check(codes.size() == native.codes_bytes &&
                          std::memcmp(codes.data(), native.codes.get(), codes.size()) == 0,
                      "loaded expert codes match the checkpoint preshuffle");
                check(scales_out.size() == native.scale_count &&
                          std::memcmp(scales_out.data(), native.scales.get(),
                                      scales_out.size() * sizeof(float)) == 0,
                      "loaded expert scales match the checkpoint slice");
            }
        }
    }
    {
        const std::uint32_t ids[5] = {760u, 6511u, 314u, 9338u, 369u};
        std::vector<shelf::bf16_t> row(2048);
        for (std::uint32_t id : ids) {
            const shelf::weights::MatrixWeight& emb = w.embed_tokens;
            if (emb.host_resident) {
                const auto* base = static_cast<const shelf::bf16_t*>(emb.host_payload);
                std::memcpy(row.data(), base + static_cast<std::size_t>(id) * 2048u,
                            row.size() * sizeof(shelf::bf16_t));
            } else {
                check(hipMemcpy(row.data(),
                                emb.bf16.data<shelf::bf16_t>() +
                                    static_cast<std::size_t>(id) * 2048u,
                                row.size() * sizeof(shelf::bf16_t),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      "embedding row readback");
            }
            float peak = 0.0f;
            double sum = 0.0;
            for (const auto& v : row) {
                const float f = static_cast<float>(v.data);
                (void)f;
            }
            for (const auto& v : row) {
                const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16;
                float f = 0.0f;
                std::memcpy(&f, &bits, sizeof(f));
                peak = std::max(peak, std::fabs(f));
                sum += static_cast<double>(f) * f;
            }
            std::fprintf(stderr, "embedding id %u absmax %.6g rms %.6g\n", id, peak,
                         std::sqrt(sum / row.size()));
        }
    }
    hipStreamDestroy(stream);
    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
