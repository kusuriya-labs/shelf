#include <shelf/io/safetensors_writer.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include "support/temp_dir.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>

// 重みの検証は GPU 転送前に終わる。テスト用 arena にはホストメモリを使う。
extern "C" hipError_t hipGetDeviceCount(int* count) { *count = 1; return hipSuccess; }
extern "C" hipError_t hipGetDevice(int* device) { *device = 0; return hipSuccess; }
extern "C" hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* props, int) {
    std::strcpy(props->gcnArchName, "gfx1201");
    return hipSuccess;
}
extern "C" hipError_t hipMalloc(void** ptr, std::size_t size) {
    *ptr = std::malloc(size);
    return *ptr ? hipSuccess : hipErrorOutOfMemory;
}
extern "C" hipError_t hipFree(void* ptr) { std::free(ptr); return hipSuccess; }

namespace {
namespace fs = std::filesystem;
namespace manifest = shelf::quantization::manifest;

void write_config(const fs::path& dir, unsigned window, unsigned positions) {
    std::ofstream(dir / "config.json") << R"({"model_type":"plamo3","num_hidden_layers":1,
        "hidden_size":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":2,
        "intermediate_size":2,"vocab_size":2,"sliding_window_pattern":2,"rms_norm_eps":0.00001,
        "rope_local_theta":10000,"rope_theta":10000,"rope_scaling_factor":1,"window_size":)"
        << window << R"(,"max_position_embeddings":)" << positions << "}";
}

bool length_limits(const fs::path& dir, unsigned window, unsigned positions, unsigned limit) {
    write_config(dir, window, positions);
    shelf::models::ModelRuntimeRequest request;
    request.model_dir = dir.string();
    request.max_seq_len = limit;
    auto resolved = shelf::models::resolve_model_options(request);
    if (!resolved.ok() || !shelf::models::validate_model_runtime_options(request, resolved.value()).ok())
        return false;
    if (resolved.value().native_max_seq_len != limit || resolved.value().supports_rotg4_kv ||
        !resolved.value().fixed_auto_context)
        return false;
    ++request.max_seq_len;
    return !shelf::models::resolve_model_options(request).ok() &&
           !shelf::models::validate_model_runtime_options(request, resolved.value()).ok();
}

bool verify_crc(const fs::path& dir) {
    manifest::QuantizedManifest metadata;
    metadata.architecture = "plamo3";
    metadata.preset = "mixed";
    metadata.source_dtype = "BF16";
    uint16_t payload = 0;
    metadata.payload_bytes = sizeof(payload);
    auto& tensor = metadata.tensors["model.norm.weight"];
    tensor.role = "norm";
    tensor.encoding = manifest::QuantizedEncoding::Bf16;
    tensor.logical_shape = {1};
    tensor.k_padded = 1;
    tensor.data = manifest::QuantizedTensorRef{"norm", "BF16", "0x00000000"};
    auto serialized = manifest::serialize_quantized_manifest(metadata);
    if (!serialized.ok()) return false;
    std::ofstream(dir / manifest::kQuantizedMetadataFile) << serialized.value();
    auto shard = shelf::io::SafetensorsWriter::create((dir / "model.safetensors").string());
    if (!shard.ok()) return false;
    auto& writer = shard.value();
    if (!writer.plan_tensor("norm", shelf::io::SType::BF16, {1}).ok() ||
        !writer.set_metadata("shelf.format", metadata.format).ok() ||
        !writer.set_metadata("shelf.format_version", std::to_string(metadata.format_version)).ok() ||
        !writer.set_metadata("shelf.quantization_metadata", manifest::kQuantizedMetadataFile).ok() ||
        !writer.write_header().ok() ||
        !writer.write_tensor("norm", &payload, sizeof(payload)).ok() || !writer.finish().ok())
        return false;
    unsetenv("SHELF_ARENA_VMM");
    auto arena = shelf::gpu::GpuArena::create(0, sizeof(payload));
    if (!arena.ok()) return false;
    for (bool verify : {true, false}) {
        shelf::qwen35::Qwen35LoadOptions options;
        options.verify_quantized_payload_crc = verify;
        auto weights = shelf::models::load_model_weights(dir.string(), arena.value(), nullptr, options);
        auto loaded = shelf::models::LoadedModel::load(dir.string(), arena.value(), nullptr, verify);
        for (const auto& status : {weights.status(), loaded.status()}) {
            // CRC が無効な場合は、後続の必須テンソル検査まで進む。
            if (status.ok() || ((status.message().find("CRC32 mismatch") != std::string::npos) != verify)) {
                std::fprintf(stderr, "verify=%d: %s\n", verify, status.message().c_str());
                return false;
            }
        }
    }
    return true;
}
}

int main() {
    shelf_test::ScopedTempDir temp_dir("shelf-plamo3-policy-");
    if (!temp_dir.ok()) return 1;
    const fs::path& temp = temp_dir.path();
    const bool ok = length_limits(temp, 8, 64, 8) && length_limits(temp, 64, 16, 16)
                 && length_limits(temp, 8192, 8192, 2048) && verify_crc(temp);
    return ok ? 0 : 1;
}
