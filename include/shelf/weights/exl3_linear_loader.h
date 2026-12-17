#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace shelf::weights {

struct Exl3LinearSpec {
    uint32_t in_padded = 0u;
    uint32_t out_padded = 0u;
    uint32_t bits = 0u;
    std::size_t arena_bytes = 0u;
};

struct Exl3LinearUploadResult {
    uint16_t* trellis = nullptr;
    uint16_t* suh = nullptr;
    uint16_t* svh = nullptr;
    uint32_t bits = 0u;
    uint32_t in_padded = 0u;
    uint32_t out_padded = 0u;
};

struct Exl3LinearTensorNames {
    std::string trellis;
    std::string suh;
    std::string svh;
    std::string mul1;
};

Exl3LinearTensorNames make_exl3_linear_tensor_names(const std::string& prefix);

bool has_exl3_linear_prefix(
    const std::unordered_map<std::string, std::string>& key_to_path,
    const std::string& prefix);

Result<Exl3LinearSpec> inspect_exl3_linear_from_reader(
    io::SafetensorsReader& trellis_reader,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    bool allow_in_padding,
    bool allow_out_padding);

Result<Exl3LinearUploadResult> load_exl3_linear_from_readers(
    io::SafetensorsReader& trellis_reader,
    io::SafetensorsReader& suh_reader,
    io::SafetensorsReader& svh_reader,
    io::SafetensorsReader* mul1_reader,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    bool allow_in_padding,
    bool allow_out_padding,
    gpu::GpuArena& arena,
    hipStream_t stream,
    unsigned repack_threads,
    std::vector<std::vector<uint8_t>>& host_staging);

}  // namespace shelf::weights
