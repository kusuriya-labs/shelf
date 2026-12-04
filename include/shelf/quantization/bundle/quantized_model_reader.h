#pragma once
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/core/status.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::quantization::bundle {

using shelf::quantization::manifest::QuantizedEncoding;
using shelf::quantization::manifest::QuantizedManifest;

struct HfQuantizedSource;

struct ByteSpan {
    const void* data = nullptr;
    std::size_t size = 0;
};

struct QuantizedTensorView {
    std::string name;
    QuantizedEncoding encoding = QuantizedEncoding::Bf16;
    std::vector<int64_t> logical_shape;
    int64_t k_padded = 0;
    uint32_t scale_block_n = 0;
    uint32_t scale_block_k = 0;
    uint32_t exl3_ka = 0;
    bool exl3_half = false;
    std::vector<::shelf::quantization::exl3::RateBlock> row_blocks;
    ByteSpan data;
    ByteSpan codes;
    ByteSpan metadata1;
    ByteSpan metadata2;
    ByteSpan metadata3;
    ByteSpan metadata4;
    ByteSpan suh;
    ByteSpan svh;
    ByteSpan marker;
};

// Output-only reader for a self-contained Shelf quantized safetensors
// model directory. The input is the finished model directory alone; no source
// BF16 model path, bundle dir, or manifest is required.
class QuantizedModelReader {
 public:
    static Result<QuantizedModelReader> open(
        const std::string& output_dir, bool verify_payload_crc = true);

    static Result<QuantizedModelReader> open_hf_source(
        HfQuantizedSource&& source, bool verify_payload_crc = true);

    ~QuantizedModelReader() noexcept;
    QuantizedModelReader(QuantizedModelReader&& other) noexcept;
    QuantizedModelReader& operator=(QuantizedModelReader&& other) noexcept;
    QuantizedModelReader(const QuantizedModelReader&) = delete;
    QuantizedModelReader& operator=(const QuantizedModelReader&) = delete;

    const QuantizedManifest& manifest() const;

    // Resolves a logical tensor (after alias resolution) to its physical bytes.
    Result<QuantizedTensorView> resolve(const std::string& logical_name) const;

    bool has_tensor(const std::string& logical_name) const;

    // Enumerates all logical tensor names in stable (lexical) order.
    Result<std::vector<std::string>> list_logical_tensors() const;

    // Resolves an alias target (follows aliases to the canonical tensor name).
    Result<std::string> resolve_alias(const std::string& name) const;

    // Total payload bytes across all shards referenced by the manifest.
    uint64_t payload_bytes() const;

 private:
    QuantizedModelReader() noexcept : pimpl_(nullptr) {}

    struct Impl;
    Impl* pimpl_;
};

}
