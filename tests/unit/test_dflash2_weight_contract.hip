#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/quantization/manifest/crc32.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/dflash2/weights.h>
#include <shelf/weights/weight_loader.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

using shelf::io::SType;
using ::shelf::runtime::DFlash2Config;
using ::shelf::runtime::dflash2::DFlash2Weights;
using ::shelf::runtime::dflash2::dflash2_expected_tensors;
using ::shelf::runtime::dflash2::load_dflash2_weights;
using ::shelf::runtime::read_dflash2_config;
using ::shelf::runtime::dflash2::validate_dflash2_tensor_contract;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static fs::path g_root;

static const char* kSmallConfig = R"json({
  "architectures": ["DFlash2DraftModel"],
  "is_causal": false,
  "dflash_config": {
    "block_size": 4,
    "conv_group_size": 2,
    "conv_kernel_size": 2,
    "mask_token_id": 7,
    "selector_rank": 4,
    "selector_top_k": 2,
    "target_layer_ids": [1, 2]
  },
  "head_dim": 4,
  "hidden_size": 8,
  "intermediate_size": 16,
  "layer_types": ["sliding_attention"],
  "num_attention_heads": 2,
  "num_hidden_layers": 1,
  "num_key_value_heads": 1,
  "num_target_layers": 4,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
  "sliding_window": 8,
  "tie_word_embeddings": false,
  "vocab_size": 32
}
)json";

struct TensorPlan {
    std::string name;
    SType dtype = SType::BF16;
    std::vector<std::size_t> shape;
    std::vector<uint8_t> bytes;
};

static std::size_t numel(const std::vector<std::size_t>& shape) {
    std::size_t n = 1;
    for (std::size_t d : shape) n *= d;
    return n;
}

static std::vector<TensorPlan> expected_checkpoint(const DFlash2Config& config) {
    std::vector<TensorPlan> out;
    for (const auto& e : dflash2_expected_tensors(config)) {
        TensorPlan t;
        t.name = e.name;
        t.shape = e.shape;
        t.dtype = SType::BF16;
        const std::size_t n = numel(e.shape);
        t.bytes.resize(n * 2u);
        auto* u = reinterpret_cast<uint16_t*>(t.bytes.data());
        for (std::size_t i = 0; i < n; ++i) {
            u[i] = static_cast<uint16_t>(0x3C00u + static_cast<uint16_t>(i % 64u));
        }
        out.push_back(std::move(t));
    }
    return out;
}

static bool write_shard(
    const fs::path& path,
    std::vector<TensorPlan>& tensors,
    const std::vector<std::pair<std::string, std::string>>& metadata = {}) {
    auto w = shelf::io::SafetensorsWriter::create(path.string());
    if (!w.ok()) {
        check(false, "writer create: " + w.status().message());
        return false;
    }
    shelf::io::SafetensorsWriter writer = w.release();
    for (const auto& [k, v] : metadata) {
        if (!writer.set_metadata(k, v).ok()) {
            check(false, "set_metadata " + k);
            return false;
        }
    }
    for (TensorPlan& t : tensors) {
        if (!writer.plan_tensor(t.name, t.dtype, t.shape).ok()) {
            check(false, "plan " + t.name);
            return false;
        }
    }
    auto hdr = writer.write_header();
    if (!hdr.ok()) {
        check(false, "write_header");
        return false;
    }
    for (TensorPlan& t : tensors) {
        if (!writer.write_tensor(t.name, t.bytes.data(), t.bytes.size()).ok()) {
            check(false, "write " + t.name);
            return false;
        }
    }
    if (!writer.finish().ok()) {
        check(false, "finish");
        return false;
    }
    return true;
}

static bool write_model(
    const std::string& name,
    const std::string& config_text,
    std::vector<TensorPlan>& tensors,
    const std::vector<std::pair<std::string, std::string>>& metadata = {}) {
    const fs::path dir = g_root / name;
    fs::create_directories(dir);
    {
        std::ofstream f(dir / "config.json", std::ios::binary | std::ios::trunc);
        f << config_text;
    }
    return write_shard(dir / "model.safetensors", tensors, metadata);
}

static DFlash2Config small_config() {
    auto r = read_dflash2_config((g_root / "valid").string());
    check(r.ok(), "small config must parse");
    return r.ok() ? r.value() : DFlash2Config{};
}

static std::vector<uint8_t> d2h(const void* dev, std::size_t bytes) {
    std::vector<uint8_t> host(bytes);
    if (bytes == 0) return host;
    const hipError_t e = hipMemcpy(host.data(), dev, bytes, hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
        check(false, std::string("d2h ") + hipGetErrorString(e));
        host.assign(bytes, 0);
    }
    return host;
}

int main() {
    char tmpl[] = "/tmp/dflash2_weights_XXXXXX";
    const char* dir = mkdtemp(tmpl);
    if (dir == nullptr) {
        std::printf("FAIL mkdtemp\n");
        return 1;
    }
    g_root = fs::path(dir);

    {
        const fs::path d = g_root / "valid";
        fs::create_directories(d);
        std::ofstream f(d / "config.json", std::ios::binary | std::ios::trunc);
        f << kSmallConfig;
    }
    const DFlash2Config config = small_config();
    if (g_fail != 0) {
        std::printf("test_dflash2_weight_contract: failed=%d\n", g_fail);
        return 1;
    }

    {
        const auto expected = dflash2_expected_tensors(config);
        check(expected.size() == 21u, "expected tensor count 21");
        std::size_t fc_index = expected.size();
        std::size_t base_index = expected.size();
        std::size_t codebook_index = expected.size();
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (expected[i].name == "fc.weight") fc_index = i;
            if (expected[i].name == "layers.0.attention_conv.base_kernel") base_index = i;
            if (expected[i].name == "candidate_selector.successor_codebook") codebook_index = i;
        }
        check(fc_index < expected.size(), "fc.weight in expected list");
        check(base_index < expected.size(), "attention_conv.base_kernel in expected list");
        check(codebook_index < expected.size(), "successor_codebook in expected list");
        if (fc_index < expected.size()) {
            check(expected[fc_index].shape == std::vector<std::size_t>({8u, 16u}),
                  "fc.weight shape [8,16]");
        }
        if (base_index < expected.size()) {
            check(expected[base_index].shape == std::vector<std::size_t>({2u, 2u, 8u}),
                  "base_kernel shape [2,2,8]");
        }
        if (codebook_index < expected.size()) {
            check(expected[codebook_index].shape == std::vector<std::size_t>({32u, 4u}),
                  "successor_codebook shape [32,4]");
        }
        check(config.conv_projection_rows() == 16u, "conv_projection_rows 16");
        check(config.tap_feature_size() == 16u, "tap_feature_size 16");
    }

    auto arena_result = shelf::gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    if (!arena_result.ok()) {
        std::printf("SKIP: arena (%s)\n", arena_result.status().message().c_str());
        return 77;
    }
    shelf::gpu::GpuArena arena = arena_result.release();
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::printf("FAIL hipStreamCreate\n");
        return 1;
    }

    std::vector<TensorPlan> valid = expected_checkpoint(config);
    check(write_model("valid", kSmallConfig, valid), "write valid checkpoint");

    {
        auto st = validate_dflash2_tensor_contract((g_root / "valid").string(), config);
        check(st.ok(), "valid contract: " + (st.ok() ? "" : st.message()));
    }

    {
        const std::size_t used_before = arena.used();
        auto loaded = load_dflash2_weights((g_root / "valid").string(), config, arena, stream);
        check(loaded.ok(), "valid load: " +
                               (loaded.ok() ? "" : loaded.status().message()));
        if (loaded.ok()) {
            DFlash2Weights w = loaded.release();
            check(w.present, "present flag");
            check(w.layers.size() == 1u, "layer count");
            check(w.fc.rows == 8u && w.fc.cols == 16u, "fc rows/cols");
            check(w.fc.bf16.ndim() == 2u && w.fc.bf16.dim(0) == 8u && w.fc.bf16.dim(1) == 16u,
                  "fc tensor shape");
            check(w.selector.hidden_projection.rows == 4u &&
                      w.selector.hidden_projection.cols == 8u,
                  "selector hidden_projection rows/cols");
            check(w.selector.predecessor_codebook.encoding ==
                          shelf::weights::MatrixEncoding::Bf16 &&
                      w.selector.predecessor_codebook.rows == 32u &&
                      w.selector.predecessor_codebook.cols == 4u &&
                      w.selector.predecessor_codebook.bf16.ndim() == 2u &&
                      w.selector.predecessor_codebook.bf16.dim(0) == 32u &&
                      w.selector.predecessor_codebook.bf16.dim(1) == 4u,
                  "predecessor_codebook shape");
            check(w.selector.successor_codebook.encoding ==
                          shelf::weights::MatrixEncoding::Bf16 &&
                      w.selector.successor_codebook.rows == 32u &&
                      w.selector.successor_codebook.cols == 4u &&
                      w.selector.successor_codebook.bf16.ndim() == 2u &&
                      w.selector.successor_codebook.bf16.dim(0) == 32u &&
                      w.selector.successor_codebook.bf16.dim(1) == 4u,
                  "successor_codebook shape");
            check(w.hidden_norm_weight.ndim() == 1u && w.hidden_norm_weight.dim(0) == 8u,
                  "hidden_norm shape");
            check(w.final_norm_weight.ndim() == 1u && w.final_norm_weight.dim(0) == 8u,
                  "final_norm shape");
            if (!w.layers.empty()) {
                const auto& lw = w.layers[0];
                check(lw.attn_q_proj.rows == 8u && lw.attn_q_proj.cols == 8u,
                      "q_proj rows/cols");
                check(lw.attn_k_proj.rows == 4u && lw.attn_k_proj.cols == 8u,
                      "k_proj rows/cols");
                check(lw.attn_o_proj.rows == 8u && lw.attn_o_proj.cols == 8u,
                      "o_proj rows/cols");
                check(lw.mlp_down_proj.rows == 8u && lw.mlp_down_proj.cols == 16u,
                      "down_proj rows/cols");
                check(lw.attention_conv_base_kernel.ndim() == 3u &&
                          lw.attention_conv_base_kernel.dim(0) == 2u &&
                          lw.attention_conv_base_kernel.dim(1) == 2u &&
                          lw.attention_conv_base_kernel.dim(2) == 8u,
                      "attention_conv base_kernel shape");
                check(lw.attention_conv_kernel_projection.rows == 16u &&
                          lw.attention_conv_kernel_projection.cols == 8u,
                      "attention_conv kernel_projection rows/cols");
                check(lw.mlp_conv_kernel_projection.rows == 16u &&
                          lw.mlp_conv_kernel_projection.cols == 8u,
                      "mlp_conv kernel_projection rows/cols");
                check(lw.attn_q_norm_weight.ndim() == 1u && lw.attn_q_norm_weight.dim(0) == 4u,
                      "q_norm shape");
            }

            std::size_t fc_bytes = 0;
            for (const TensorPlan& t : valid) {
                if (t.name == "fc.weight") fc_bytes = t.bytes.size();
            }
            const std::vector<uint8_t> got_fc =
                d2h(w.fc.bf16.data<void>(), fc_bytes);
            std::vector<uint8_t> want_fc;
            for (const TensorPlan& t : valid) {
                if (t.name == "fc.weight") want_fc = t.bytes;
            }
            check(got_fc.size() == want_fc.size() &&
                      std::memcmp(got_fc.data(), want_fc.data(), want_fc.size()) == 0,
                  "fc payload round-trip");
        }
        check(arena.used() > used_before, "arena grew after load");
    }

    {
        std::vector<TensorPlan> tensors = expected_checkpoint(config);
        std::vector<TensorPlan> mutated;
        for (TensorPlan& t : tensors) {
            if (t.name != "layers.0.mlp.up_proj.weight") mutated.push_back(std::move(t));
        }
        check(mutated.size() + 1u == tensors.size(), "removed exactly one tensor");
        check(write_model("missing", kSmallConfig, mutated), "write missing checkpoint");
        auto st = validate_dflash2_tensor_contract((g_root / "missing").string(), config);
        check(!st.ok(), "missing tensor must fail the contract");
        check(st.message().find("layers.0.mlp.up_proj.weight") != std::string::npos,
              "missing tensor error names the tensor");
    }

    {
        std::vector<TensorPlan> tensors = expected_checkpoint(config);
        TensorPlan extra;
        extra.name = "layers.0.bogus.weight";
        extra.dtype = SType::BF16;
        extra.shape = {2u, 2u};
        extra.bytes.resize(8u, 0x11u);
        tensors.push_back(std::move(extra));
        check(write_model("unexpected", kSmallConfig, tensors), "write unexpected checkpoint");
        auto st = validate_dflash2_tensor_contract((g_root / "unexpected").string(), config);
        check(!st.ok(), "unexpected tensor must fail the contract");
        check(st.message().find("layers.0.bogus.weight") != std::string::npos,
              "unexpected tensor error names the tensor");
    }

    {
        std::vector<TensorPlan> tensors = expected_checkpoint(config);
        for (TensorPlan& t : tensors) {
            if (t.name == "fc.weight") {
                t.shape = {8u, 15u};
                t.bytes.resize(8u * 15u * 2u, 0x22u);
            }
        }
        check(write_model("bad_shape", kSmallConfig, tensors), "write bad shape checkpoint");
        auto st = validate_dflash2_tensor_contract((g_root / "bad_shape").string(), config);
        check(!st.ok(), "shape mismatch must fail the contract");
        check(st.message().find("fc.weight") != std::string::npos,
              "shape error names the tensor");
    }

    {
        std::vector<TensorPlan> tensors = expected_checkpoint(config);
        for (TensorPlan& t : tensors) {
            if (t.name == "layers.0.self_attn.q_norm.weight") {
                t.dtype = SType::F32;
                t.bytes.resize(4u * 4u, 0u);
            }
        }
        check(write_model("bad_dtype", kSmallConfig, tensors), "write bad dtype checkpoint");
        auto st = validate_dflash2_tensor_contract((g_root / "bad_dtype").string(), config);
        check(!st.ok(), "dtype mismatch must fail the contract");
        check(st.message().find("layers.0.self_attn.q_norm.weight") != std::string::npos,
              "dtype error names the tensor");
    }

    {
        std::vector<TensorPlan> tensors = expected_checkpoint(config);
        check(write_model("quantized", kSmallConfig, tensors), "write quantized checkpoint");
        {
            std::ofstream f(g_root / "quantized" / "shelf_quantization.json",
                            std::ios::binary | std::ios::trunc);
            f << "{\"format\":\"bogus\"}\n";
        }
        auto st = validate_dflash2_tensor_contract((g_root / "quantized").string(), config);
        check(!st.ok(), "quantized checkpoint must be rejected");
    }

    {
        std::string bad = kSmallConfig;
        const std::size_t pos = bad.find("\"hidden_size\": 8");
        check(pos != std::string::npos, "bad config pattern");
        if (pos != std::string::npos) bad.replace(pos, std::strlen("\"hidden_size\": 8"), "");
        const fs::path d = g_root / "bad_config";
        fs::create_directories(d);
        std::ofstream f(d / "config.json", std::ios::binary | std::ios::trunc);
        f << bad;
        auto r = read_dflash2_config(d.string());
        check(!r.ok(), "config missing hidden_size must fail");
    }

    // No on-the-fly quantization when loading BF16 checkpoint even if quantize_int8_w32=true.
    {
        shelf::weights::WeightLoadOptions opts;
        opts.quantize_int8_w32 = true;
        auto loaded = load_dflash2_weights((g_root / "valid").string(), config, arena, stream, opts);
        check(loaded.ok(), "bf16 load with quantize_int8_w32=true succeeds");
        if (loaded.ok()) {
            DFlash2Weights w = loaded.release();
            check(w.selector.predecessor_codebook.encoding ==
                      shelf::weights::MatrixEncoding::Bf16,
                  "predecessor_codebook stays BF16 (no on-the-fly quantization)");
            check(w.selector.successor_codebook.encoding ==
                      shelf::weights::MatrixEncoding::Bf16,
                  "successor_codebook stays BF16 (no on-the-fly quantization)");
        }
    }

    // Int8W32 codebook tests with selector_rank = 32
    {
        const std::string kRank32Config = R"json({
  "architectures": ["DFlash2DraftModel"],
  "is_causal": false,
  "dflash_config": {
    "block_size": 4,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 7,
    "selector_rank": 32,
    "selector_top_k": 2,
    "target_layer_ids": [1, 2]
  },
  "head_dim": 16,
  "hidden_size": 32,
  "intermediate_size": 64,
  "layer_types": ["sliding_attention"],
  "num_attention_heads": 2,
  "num_hidden_layers": 1,
  "num_key_value_heads": 1,
  "num_target_layers": 4,
  "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
  "sliding_window": 8,
  "tie_word_embeddings": false,
  "vocab_size": 32
})json";
        {
            const fs::path d = g_root / "rank32_cfg";
            fs::create_directories(d);
            std::ofstream f(d / "config.json", std::ios::binary | std::ios::trunc);
            f << kRank32Config;
        }
        auto cfg32_r = read_dflash2_config((g_root / "rank32_cfg").string());
        check(cfg32_r.ok(), "rank32 config parse");
        const DFlash2Config cfg32 = cfg32_r.value();

        auto make_int8_codebook_checkpoint = [&](bool pred_int8, bool succ_int8) {
            std::vector<TensorPlan> out;
            for (const auto& e : dflash2_expected_tensors(cfg32)) {
                const bool is_pred = e.name == "candidate_selector.predecessor_codebook";
                const bool is_succ = e.name == "candidate_selector.successor_codebook";
                if ((is_pred && pred_int8) || (is_succ && succ_int8)) {
                    TensorPlan codes;
                    codes.name = e.name + ".int8_w32";
                    codes.dtype = SType::I8;
                    codes.shape = e.shape;
                    const std::size_t n = numel(e.shape);
                    codes.bytes.resize(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        codes.bytes[i] = static_cast<uint8_t>(static_cast<int8_t>((i % 25u) - 12));
                    }
                    out.push_back(std::move(codes));

                    TensorPlan scales;
                    scales.name = e.name + ".int8_w32_scales";
                    scales.dtype = SType::F16;
                    scales.shape = {e.shape[0], e.shape[1] / 32u};
                    const std::size_t sn = numel(scales.shape);
                    scales.bytes.resize(sn * 2u);
                    auto* sw = reinterpret_cast<uint16_t*>(scales.bytes.data());
                    for (std::size_t i = 0; i < sn; ++i) {
                        const shelf::fp16_t s = shelf::f32_to_fp16(0.01f * static_cast<float>((i % 7u) + 1u));
                        std::memcpy(&sw[i], &s.value, sizeof(uint16_t));
                    }
                    out.push_back(std::move(scales));
                } else {
                    TensorPlan t;
                    t.name = e.name;
                    t.shape = e.shape;
                    t.dtype = SType::BF16;
                    const std::size_t n = numel(e.shape);
                    t.bytes.resize(n * 2u);
                    auto* u = reinterpret_cast<uint16_t*>(t.bytes.data());
                    for (std::size_t i = 0; i < n; ++i) {
                        u[i] = static_cast<uint16_t>(0x3C00u + static_cast<uint16_t>(i % 64u));
                    }
                    out.push_back(std::move(t));
                }
            }
            return out;
        };

        // Valid Int8W32 codebooks in HF-style BF16 + int8_w32 checkpoint
        {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            check(write_model("int8_valid", kRank32Config, tensors), "write int8_valid");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_valid").string(), cfg32);
            check(st.ok(), "int8_valid contract: " + (st.ok() ? "" : st.message()));
            auto loaded = load_dflash2_weights((g_root / "int8_valid").string(), cfg32, arena, stream);
            check(loaded.ok(), "int8_valid load: " + (loaded.ok() ? "" : loaded.status().message()));
            if (loaded.ok()) {
                DFlash2Weights w = loaded.release();
                check(w.selector.predecessor_codebook.encoding ==
                          shelf::weights::MatrixEncoding::Int8W32 &&
                      w.selector.predecessor_codebook.rows == 32u &&
                      w.selector.predecessor_codebook.cols == 32u &&
                      w.selector.predecessor_codebook.codes.ndim() == 2u &&
                      w.selector.predecessor_codebook.codes.dim(0) == 32u &&
                      w.selector.predecessor_codebook.codes.dim(1) == 32u &&
                      w.selector.predecessor_codebook.scales.ndim() == 2u &&
                      w.selector.predecessor_codebook.scales.dim(0) == 32u &&
                      w.selector.predecessor_codebook.scales.dim(1) == 1u,
                      "int8_valid predecessor shape & encoding");
                check(w.selector.successor_codebook.encoding ==
                          shelf::weights::MatrixEncoding::Int8W32 &&
                      w.selector.successor_codebook.codes.dim(0) == 32u &&
                      w.selector.successor_codebook.codes.dim(1) == 32u &&
                      w.selector.successor_codebook.scales.dim(0) == 32u &&
                      w.selector.successor_codebook.scales.dim(1) == 1u,
                      "int8_valid successor shape & encoding");
                std::vector<uint8_t> want_codes;
                for (const auto& t : tensors) {
                    if (t.name == "candidate_selector.predecessor_codebook.int8_w32") {
                        want_codes = t.bytes;
                    }
                }
                const auto got_codes =
                    d2h(w.selector.predecessor_codebook.codes.data<void>(), want_codes.size());
                check(got_codes == want_codes, "int8_valid codes payload round-trip");
            }
        }

        // Valid Shelf v4 bundle (shelf_quantization.json) with Int8W32 codebooks
        {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            const std::vector<std::pair<std::string, std::string>> shelf_md = {
                {"shelf.format", "shelf-fpx-safetensors"},
                {"shelf.format_version", "4"},
                {"shelf.quantization_metadata", "shelf_quantization.json"},
            };
            check(write_model("int8_shelf_v4", kRank32Config, tensors, shelf_md), "write int8_shelf_v4");
            auto crc_hex = [](const std::vector<uint8_t>& bytes) {
                char buf[16];
                std::snprintf(buf, sizeof(buf), "0x%08x",
                              shelf::quantization::manifest::crc32_iso_hdlc(bytes.data(), bytes.size()));
                return std::string(buf);
            };
            std::string json = "{\n"
                               "  \"format\": \"shelf-fpx-safetensors\",\n"
                               "  \"format_version\": 4,\n"
                               "  \"architecture\": \"dflash2_draft\",\n"
                               "  \"preset\": \"bf16\",\n"
                               "  \"scope\": \"dflash2_linears\",\n"
                               "  \"source_dtype\": \"bf16\",\n"
                               "  \"logical_parameter_count\": 1,\n"
                               "  \"payload_bytes\": 1,\n"
                               "  \"padding_bytes\": 0,\n"
                               "  \"tensors\": {\n";
            bool first_entry = true;
            for (const auto& e : dflash2_expected_tensors(cfg32)) {
                if (!first_entry) json += ",\n";
                first_entry = false;
                if (e.name == "candidate_selector.predecessor_codebook" ||
                    e.name == "candidate_selector.successor_codebook") {
                    const TensorPlan* cp = nullptr;
                    const TensorPlan* sp = nullptr;
                    for (const auto& t : tensors) {
                        if (t.name == e.name + ".int8_w32") cp = &t;
                        if (t.name == e.name + ".int8_w32_scales") sp = &t;
                    }
                    json += "    \"" + e.name + "\": {\n"
                            "      \"domain\": \"weight\",\n"
                            "      \"logical_shape\": [32, 32],\n"
                            "      \"quant\": {\"encoding\": \"int8_w32_fp16_g32\", \"scale\": {\"granularity\": \"matrix_block\", \"block_shape\": {\"n\": 1, \"k\": 32}, \"dtype\": \"FP16\", \"application\": \"multiply\"}},\n"
                            "      \"layout\": {\"layout_id\": \"int8_w32_row_major_block32_v1\", \"storage_order\": \"row_major\", \"physical_shape\": [32, 32], \"k_padded\": 32},\n"
                            "      \"payloads\": [\n"
                            "        {\"role\": \"codes\", \"tensor\": \"" + cp->name + "\", \"dtype\": \"I8\", \"shape\": [32, 32], \"crc32\": \"" + crc_hex(cp->bytes) + "\"},\n"
                            "        {\"role\": \"scale\", \"tensor\": \"" + sp->name + "\", \"dtype\": \"FP16\", \"shape\": [32, 1], \"crc32\": \"" + crc_hex(sp->bytes) + "\"}\n"
                            "      ]\n"
                            "    }";
                } else {
                    const TensorPlan* tp = nullptr;
                    for (const auto& t : tensors) {
                        if (t.name == e.name) tp = &t;
                    }
                    std::string shape_str = "[";
                    for (std::size_t i = 0; i < tp->shape.size(); ++i) {
                        if (i) shape_str += ", ";
                        shape_str += std::to_string(tp->shape[i]);
                    }
                    shape_str += "]";
                    json += "    \"" + e.name + "\": {\n"
                            "      \"domain\": \"weight\",\n"
                            "      \"logical_shape\": " + shape_str + ",\n"
                            "      \"quant\": {\"encoding\": \"bf16\"},\n"
                            "      \"layout\": {\"layout_id\": \"\", \"storage_order\": \"row_major\", \"physical_shape\": " + shape_str + ", \"k_padded\": " + std::to_string(tp->shape.back()) + "},\n"
                            "      \"payloads\": [{\"role\": \"data\", \"tensor\": \"" + tp->name + "\", \"dtype\": \"BF16\", \"shape\": " + shape_str + ", \"crc32\": \"" + crc_hex(tp->bytes) + "\"}]\n"
                            "    }";
                }
            }
            json += "\n  }\n}\n";
            {
                std::ofstream f(g_root / "int8_shelf_v4" / "shelf_quantization.json",
                                std::ios::binary | std::ios::trunc);
                f << json;
            }
            auto st = validate_dflash2_tensor_contract((g_root / "int8_shelf_v4").string(), cfg32);
            check(st.ok(), "int8_shelf_v4 contract: " + (st.ok() ? "" : st.message()));
            auto loaded = load_dflash2_weights((g_root / "int8_shelf_v4").string(), cfg32, arena, stream);
            check(loaded.ok(), "int8_shelf_v4 load: " + (loaded.ok() ? "" : loaded.status().message()));
        }

        // Negative cases:
        // 1. cols % 32 != 0 (rank 4 with int8_w32)
        {
            std::vector<TensorPlan> bad;
            for (const auto& e : dflash2_expected_tensors(config)) {
                if (e.name == "candidate_selector.predecessor_codebook") {
                    TensorPlan c{e.name + ".int8_w32", SType::I8, {32u, 4u}, std::vector<uint8_t>(32u * 4u, 1u)};
                    TensorPlan s{e.name + ".int8_w32_scales", SType::F16, {32u, 1u}, std::vector<uint8_t>(32u * 2u, 0x3cu)};
                    bad.push_back(std::move(c));
                    bad.push_back(std::move(s));
                } else {
                    TensorPlan t{e.name, SType::BF16, e.shape, std::vector<uint8_t>(numel(e.shape) * 2u, 0x3cu)};
                    bad.push_back(std::move(t));
                }
            }
            check(write_model("int8_bad_mod32", kSmallConfig, bad), "write int8_bad_mod32");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_bad_mod32").string(), config);
            check(!st.ok(), "int8_w32 cols % 32 != 0 must fail");
        }

        // 2. Partial pair (missing scales)
        {
            auto tensors = make_int8_codebook_checkpoint(true, false);
            std::vector<TensorPlan> partial;
            for (auto& t : tensors) {
                if (t.name != "candidate_selector.predecessor_codebook.int8_w32_scales") {
                    partial.push_back(std::move(t));
                }
            }
            check(write_model("int8_missing_scales", kRank32Config, partial), "write int8_missing_scales");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_missing_scales").string(), cfg32);
            check(!st.ok(), "int8_w32 missing scales must fail");
        }

        // 3. Partial pair (missing codes)
        {
            auto tensors = make_int8_codebook_checkpoint(true, false);
            std::vector<TensorPlan> partial;
            for (auto& t : tensors) {
                if (t.name != "candidate_selector.predecessor_codebook.int8_w32") {
                    partial.push_back(std::move(t));
                }
            }
            check(write_model("int8_missing_codes", kRank32Config, partial), "write int8_missing_codes");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_missing_codes").string(), cfg32);
            check(!st.ok(), "int8_w32 missing codes must fail");
        }

        // 4. Conflicting BF16 + int8_w32
        {
            auto tensors = make_int8_codebook_checkpoint(true, false);
            tensors.push_back(TensorPlan{"candidate_selector.predecessor_codebook", SType::BF16,
                                         {32u, 32u}, std::vector<uint8_t>(32u * 32u * 2u, 0)});
            check(write_model("int8_conflict_bf16", kRank32Config, tensors), "write int8_conflict_bf16");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_conflict_bf16").string(), cfg32);
            check(!st.ok(), "conflicting BF16 + int8_w32 must fail");
        }

        // 5. Codes dtype mismatch (U8 instead of I8)
        {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            for (auto& t : tensors) {
                if (t.name == "candidate_selector.predecessor_codebook.int8_w32") {
                    t.dtype = SType::U8;
                }
            }
            check(write_model("int8_bad_codes_dtype", kRank32Config, tensors), "write int8_bad_codes_dtype");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_bad_codes_dtype").string(), cfg32);
            check(!st.ok(), "int8_w32 U8 codes dtype must fail");
        }

        // 6. Scales dtype mismatch (BF16 instead of F16)
        {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            for (auto& t : tensors) {
                if (t.name == "candidate_selector.predecessor_codebook.int8_w32_scales") {
                    t.dtype = SType::BF16;
                }
            }
            check(write_model("int8_bad_scales_dtype", kRank32Config, tensors), "write int8_bad_scales_dtype");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_bad_scales_dtype").string(), cfg32);
            check(!st.ok(), "int8_w32 BF16 scales dtype must fail");
        }

        // 7. Scales shape mismatch ([32, 2] instead of [32, 1])
        {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            for (auto& t : tensors) {
                if (t.name == "candidate_selector.predecessor_codebook.int8_w32_scales") {
                    t.shape = {32u, 2u};
                    t.bytes.assign(32u * 2u * 2u, 0u);
                }
            }
            check(write_model("int8_bad_scales_shape", kRank32Config, tensors), "write int8_bad_scales_shape");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_bad_scales_shape").string(), cfg32);
            check(!st.ok(), "int8_w32 scales shape mismatch must fail");
        }

        // 8. Codes shape mismatch ([31, 32] instead of [32, 32])
        {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            for (auto& t : tensors) {
                if (t.name == "candidate_selector.predecessor_codebook.int8_w32") {
                    t.shape = {31u, 32u};
                    t.bytes.resize(31u * 32u);
                }
                if (t.name == "candidate_selector.predecessor_codebook.int8_w32_scales") {
                    t.shape = {31u, 1u};
                    t.bytes.resize(31u * 2u);
                }
            }
            check(write_model("int8_bad_codes_shape", kRank32Config, tensors), "write int8_bad_codes_shape");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_bad_codes_shape").string(), cfg32);
            check(!st.ok(), "int8_w32 codes shape mismatch must fail");
        }

        // 9. Non-finite and negative FP16 scales
        for (const auto& [label, bits] : std::vector<std::pair<std::string, uint16_t>>{
                 {"nan_scale", 0x7E00u}, {"neg_scale", 0xBC00u}}) {
            auto tensors = make_int8_codebook_checkpoint(true, true);
            for (auto& t : tensors) {
                if (t.name == "candidate_selector.successor_codebook.int8_w32_scales") {
                    std::memcpy(t.bytes.data(), &bits, sizeof(bits));
                }
            }
            check(write_model("int8_" + label, kRank32Config, tensors), "write int8_" + label);
            auto st = validate_dflash2_tensor_contract((g_root / ("int8_" + label)).string(), cfg32);
            check(!st.ok(), "int8_w32 " + label + " must fail");
        }

        // 10. Int8W32 on non-codebook tensor (e.g. fc.weight) must fail
        {
            std::vector<TensorPlan> bad;
            for (const auto& e : dflash2_expected_tensors(cfg32)) {
                if (e.name == "fc.weight") {
                    bad.push_back(TensorPlan{"fc.int8_w32", SType::I8, e.shape,
                                             std::vector<uint8_t>(numel(e.shape), 1u)});
                    bad.push_back(TensorPlan{"fc.int8_w32_scales", SType::F16,
                                             {e.shape[0], e.shape[1] / 32u},
                                             std::vector<uint8_t>(e.shape[0] * (e.shape[1] / 32u) * 2u, 0x3cu)});
                } else {
                    bad.push_back(TensorPlan{e.name, SType::BF16, e.shape,
                                             std::vector<uint8_t>(numel(e.shape) * 2u, 0x3cu)});
                }
            }
            check(write_model("int8_non_codebook", kRank32Config, bad), "write int8_non_codebook");
            auto st = validate_dflash2_tensor_contract((g_root / "int8_non_codebook").string(), cfg32);
            check(!st.ok(), "int8_w32 on non-codebook tensor must fail");
        }
    }

    {
        const shelf::Status shutdown = arena.shutdown();
        check(shutdown.ok(), "arena shutdown: " + shutdown.message());
        check(arena.is_shutdown(), "arena reports shutdown");
    }

    const fs::path real_muse_draft =
        "/home/homelab1/datapool/ai_models/exl3/Muse-Glimmer-1.5-30B-assistant-exl3-int8-4bpw";
    if (fs::exists(real_muse_draft / "config.json")) {
        auto real_cfg = read_dflash2_config(real_muse_draft.string());
        check(real_cfg.ok(), "real muse exl3 read_dflash2_config");
        if (real_cfg.ok()) {
            const auto contract =
                validate_dflash2_tensor_contract(real_muse_draft.string(), real_cfg.value());
            check(contract.ok(), "real muse exl3 contract: " + contract.message());
            auto big_arena_res = shelf::gpu::GpuArena::create(0, 2ull * 1024ull * 1024ull * 1024ull);
            if (big_arena_res.ok()) {
                shelf::gpu::GpuArena big_arena = big_arena_res.release();
                auto loaded = load_dflash2_weights(
                    real_muse_draft.string(), real_cfg.value(), big_arena, stream);
                check(loaded.ok(), "real muse exl3 load_dflash2_weights: " +
                                       (loaded.ok() ? "" : loaded.status().message()));
                if (loaded.ok()) {
                    const auto& w = loaded.value();
                    check(w.fc.encoding == shelf::weights::MatrixEncoding::Exl3 &&
                              w.fc.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1,
                          "real muse exl3 fc mul24");
                    check(w.layers.size() == 5u, "real muse exl3 5 layers");
                    for (std::size_t i = 0; i < w.layers.size(); ++i) {
                        const auto& l = w.layers[i];
                        check(l.attention_conv_kernel_projection.encoding ==
                                      shelf::weights::MatrixEncoding::Exl3 &&
                                  l.attention_conv_kernel_projection.quant_spec ==
                                      shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1,
                              "real muse exl3 attn conv kernel_projection mul24");
                        check(l.mlp_conv_kernel_projection.encoding ==
                                      shelf::weights::MatrixEncoding::Exl3 &&
                                  l.mlp_conv_kernel_projection.quant_spec ==
                                      shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1,
                              "real muse exl3 mlp conv kernel_projection mul24");
                    }
                }
                const shelf::Status bshut = big_arena.shutdown();
                check(bshut.ok(), "real muse exl3 arena shutdown: " + bshut.message());
            } else {
                check(false, "real muse exl3 arena create: " + big_arena_res.status().message());
            }
        }
    }

    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));

    std::printf("test_dflash2_weight_contract: failed=%d\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
