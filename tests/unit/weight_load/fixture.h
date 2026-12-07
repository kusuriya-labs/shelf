#pragma once

#include "support/test_harness.h"

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/models/hunyuan_dense/weights/model_weights.h>
#include <shelf/models/plamo3/weights/model_weights.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/quantization/manifest/crc32.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/quantization/fp8/fp8.h>
#include <shelf/quantization/fp8/fp8_native.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/weight_bytes.h>
#include <shelf/weights/weight_loader.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

namespace weight_load_test {

namespace fs = std::filesystem;
using namespace shelf;

inline fs::path g_root;
inline shelf_test::TestContext context;

inline void fail(const std::string& message) { context.check(false, message); }
inline void check(bool condition, const std::string& message) { context.check(condition, message); }

struct Planned {
    std::string name;
    io::SType dtype;
    std::vector<std::size_t> shape;
    std::vector<uint8_t> bytes;
};

struct QTensor {
    std::string physical;
    io::SType dtype;
    std::vector<std::size_t> shape;
    std::vector<uint8_t> bytes;
};

struct QMatrixPlan {
    quantization::manifest::QuantizedTensorMetadata meta;
    std::vector<QTensor> physical;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> metadata1;
};

void test_int8_w32_direct_load_vram_and_pinned(gpu::GpuArena& arena, hipStream_t stream);
void test_bf16_model_with_int8_w32_embed_no_quant_config(
    gpu::GpuArena& arena, hipStream_t stream);
void test_hunyuan_dense_standalone_lm_head_int8_w32(
    gpu::GpuArena& arena, hipStream_t stream);
void test_plamo3_bf16_fused_with_int8_w32_embed(
    gpu::GpuArena& arena, hipStream_t stream);
void test_hf_exl3_mul24_matrix_load(gpu::GpuArena& arena, hipStream_t stream);
void test_hf_exl3_unknown_multiplier_rejected();
void test_qwen35_hf_fp8_model_load(gpu::GpuArena& arena, hipStream_t stream);
void test_hf_mxfp4_matrix_load(gpu::GpuArena& arena, hipStream_t stream);
void test_qwen35_hf_fp8_model_load_without_mtp(
    gpu::GpuArena& arena, hipStream_t stream);
void test_standalone_quantized_reader(gpu::GpuArena& arena, hipStream_t stream);
void test_qwen35_quantized_model_load(gpu::GpuArena& arena, hipStream_t stream);
void test_bf16_matrix_load(gpu::GpuArena& arena, hipStream_t stream);
void test_bf16_payload_dtype_guard(gpu::GpuArena& arena, hipStream_t stream);
void test_bf16_model_load(gpu::GpuArena& arena, hipStream_t stream);
void test_bf16_model_load_bare_lm_head(gpu::GpuArena& arena, hipStream_t stream);
void check_eq_u64(uint64_t got, uint64_t want, const std::string& msg);
std::vector<uint8_t> d2h(const void* dev, std::size_t bytes);
std::string crc_hex(const std::vector<uint8_t>& bytes);
void write_text(const std::string& path, const std::string& text);
std::vector<uint8_t> bf16_bytes(uint64_t n, uint32_t seed);
std::vector<uint8_t> f32_bytes(uint64_t n, uint32_t seed);
bool bf16_convert_matches(const std::vector<uint8_t>& got, const std::vector<uint8_t>& src);
uint64_t numel(const std::vector<std::size_t>& shape);
bool write_shard(const std::string& path, std::vector<Planned>& tensors,
                        const std::vector<std::pair<std::string, std::string>>& metadata);
std::string config_json(uint32_t layers, const std::string& layer_types);
fs::path make_case_dir(const std::string& name);
void write_index(const std::string& dir, const std::string& shard,
                        const std::vector<Planned>& tensors);
std::vector<uint8_t> as_bytes(std::span<const float> v);
QMatrixPlan make_matrix(quantization::manifest::QuantizedEncoding enc, uint64_t rows,
                               uint64_t k, const std::string& logical);
quantization::fp8::Fp8NativeHost expect_native_fp8(
    const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales_bytes,
    uint64_t rows, uint64_t kp);
QTensor make_small(uint64_t n, const std::string& logical, std::vector<std::size_t> shape);
quantization::manifest::QuantizedTensorMetadata small_meta(const QTensor& t, const std::string& role);
void check_matrix_bytes(const weights::MatrixWeight& w, std::span<const uint8_t> want_codes,
                               std::span<const uint8_t> want_scales, const std::string& tag);

}
