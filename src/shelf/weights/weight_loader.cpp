#include <shelf/core/gpu/staged_upload.h>
#include <shelf/core/memory/size_format.h>
#include <shelf/weights/weight_loader.h>

#include <shelf/core/memory/types.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/manifest/runtime_resolution.h>
#include <shelf/quantization/fp8/fp8_native.h>
#include <shelf/quantization/mxfp4/mxfp4.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/quantization/srd/srd.h>
#include <shelf/weights/canonical_partition.h>
#include <shelf/weights/pinned_host_arena.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace shelf::weights {
namespace {

namespace {

constexpr std::uint64_t kInt8W32Block = 32u;
constexpr float kInt8W32Max = 127.0f;
constexpr float kInt8W32MinScale = 0x1p-24f;

float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16u;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

// Host-side conversion for the lm_head. The source is the mmap'd checkpoint row, so
// quantizing here keeps the BF16 payload off the device entirely.
Status quantize_bf16_to_int8_w32_host(const std::string& name, const void* src, std::uint64_t rows,
                                     std::uint64_t k, std::uint8_t* codes,
                                     shelf::fp16_t* scales) {
    const auto* in = static_cast<const shelf::bf16_t*>(src);
    const std::uint64_t blocks = k / kInt8W32Block;
    for (std::uint64_t r = 0; r < rows; ++r) {
        const shelf::bf16_t* row = in + r * k;
        for (std::uint64_t b = 0; b < blocks; ++b) {
            float values[kInt8W32Block];
            float amax = 0.0f;
            for (std::uint32_t i = 0; i < kInt8W32Block; ++i) {
                const float val = bf16_bits_to_f32(row[b * kInt8W32Block + i].data);
                if (!std::isfinite(val)) {
                    return Status::invalid_argument(
                        ("int8_w32 quantization encountered non-finite input: " + name).c_str(),
                        __FILE__, __LINE__);
                }
                values[i] = val;
                amax = std::max(amax, std::fabs(val));
            }
            const float raw = amax > 0.0f ? amax / kInt8W32Max : 1.0f;
            const shelf::fp16_t stored =
                shelf::f32_to_fp16(amax > 0.0f ? std::max(raw, kInt8W32MinScale) : 1.0f);
            const float stored_f32 = shelf::fp16_to_f32(stored);
            std::uint16_t stored_bits = 0u;
            std::memcpy(&stored_bits, &stored.value, sizeof(stored_bits));
            if ((stored_bits & 0x7C00u) == 0x7C00u || !std::isfinite(stored_f32) ||
                stored_f32 <= 0.0f) {
                return Status::invalid_argument(
                    ("int8_w32 quantization scale overflowed FP16: " + name).c_str(),
                    __FILE__, __LINE__);
            }
            const float inv = 1.0f / stored_f32;
            scales[r * blocks + b] = stored;
            std::uint8_t* out = codes + r * k + b * kInt8W32Block;
            for (std::uint32_t i = 0; i < kInt8W32Block; ++i) {
                const float scaled =
                    std::fmin(std::fmax(std::nearbyintf(values[i] * inv), -127.0f), 127.0f);
                out[i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    static_cast<std::int32_t>(scaled)));
            }
        }
    }
    return Status::make_ok();
}

}  // namespace

using shelf::quantization::manifest::QuantizedEncoding;
using shelf::quantization::bundle::QuantizedModelReader;
using shelf::quantization::bundle::QuantizedTensorView;
using Tensor = gpu::Tensor;
namespace fs = std::filesystem;

Tensor alloc_tensor(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& strides, gpu::GpuArena& arena) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    auto v = arena.allocate_aligned(n * sizeof(std::uint16_t), 16);
    if (!v.ok()) return {};
    auto t = Tensor::create<std::uint16_t>(v.release(), shape, strides);
    if (!t.ok()) return {};
    return t.release();
}

Tensor alloc_tensor_f32(const std::vector<std::size_t>& shape, const std::vector<std::size_t>& strides, gpu::GpuArena& arena) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    auto v = arena.allocate_aligned(n * sizeof(float), 16);
    if (!v.ok()) return {};
    auto t = Tensor::create<float>(v.release(), shape, strides);
    if (!t.ok()) return {};
    return t.release();
}

gpu::Tensor alloc_bytes(
    std::size_t bytes,
    const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& strides,
    gpu::GpuArena& arena)
{
    auto v = arena.allocate_aligned(bytes, 16);
    if (!v.ok()) return {};
    auto t = gpu::Tensor::create<uint8_t>(v.release(), shape, strides);
    if (!t.ok()) return {};
    return t.release();
}

gpu::Tensor alloc_bytes16(
    std::size_t bytes,
    const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& strides,
    gpu::GpuArena& arena)
{
    auto v = arena.allocate_aligned(bytes, 16);
    if (!v.ok()) return {};
    auto t = gpu::Tensor::create<std::uint16_t>(v.release(), shape, strides);
    if (!t.ok()) return {};
    return t.release();
}

Status copy_to_device(void* dst, const void* src, std::size_t bytes, hipStream_t stream) {
    return gpu::staged_upload_h2d(dst, src, bytes, stream);
}

Status copy_to_device_blocking(void* dst, const void* src, std::size_t bytes,
                               hipStream_t stream) {
    return gpu::staged_upload_h2d_blocking(dst, src, bytes, stream);
}

Status expect_bytes(const std::string& name, const quantization::bundle::ByteSpan& span, std::size_t expected) {
    if ((expected > 0 && span.data == nullptr) || span.size != expected) {
        return Status::invalid_argument(
            ("quantized tensor byte count mismatch: " + name).c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

std::vector<std::size_t> contiguous_strides(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t i = shape.size(); i-- > 1u;) strides[i - 1u] = strides[i] * shape[i];
    return strides;
}

Status upload_tensor_direct(const SafetensorsCollection& reader, const std::string& name, void* dst, hipStream_t stream) {
    std::size_t bytes = 0;
    auto ptr_result = reader.tensor_data(name, bytes);
    if (!ptr_result.ok()) return ptr_result.status();
    return gpu::staged_upload_h2d(dst, ptr_result.value(), bytes, stream);
}

Status upload_tensor_f32_to_bf16(const SafetensorsCollection& reader, const std::string& name, void* dst, std::size_t n, hipStream_t stream) {
    std::size_t bytes = 0;
    auto ptr_result = reader.tensor_data(name, bytes);
    if (!ptr_result.ok()) return ptr_result.status();
    const void* src = ptr_result.value();

    std::vector<bf16_t> converted(n);
    const float* src_f = static_cast<const float*>(src);
    for (std::size_t i = 0; i < n; ++i) {
        converted[i].data = f32_to_bf16_rne(src_f[i]);
    }

    return gpu::staged_upload_h2d(dst, converted.data(), n * sizeof(bf16_t), stream);
}

Result<MatrixWeight> load_bf16_matrix_raw(
    const SafetensorsCollection& reader,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream,
    PinnedHostArena* pinned_host = nullptr)
{
    auto spec_result = reader.tensor_spec(name);
    if (!spec_result.ok()) return spec_result.status();
    const auto& spec = spec_result.value();
    const auto shape = spec.shape;
    if (shape.size() != 2) {
        return Status::invalid_argument(
            ("matrix weight must be 2D: " + name).c_str(), __FILE__, __LINE__);
    }

    if (spec.dtype != io::SType::BF16 && spec.dtype != io::SType::F32) {
        return Status::invalid_argument(
            ("bf16 matrix payload must be BF16 or F32: " + name + " is " +
             io::stype_name(spec.dtype)).c_str(),
            __FILE__, __LINE__);
    }

    MatrixWeight w;
    w.encoding = MatrixEncoding::Bf16;
    w.rows = static_cast<uint32_t>(shape[0]);
    w.cols = static_cast<uint32_t>(shape[1]);
    w.k_padded = w.cols;

    const std::size_t want_bytes =
        static_cast<std::size_t>(shape[0]) * shape[1] * sizeof(bf16_t);
    if (pinned_host != nullptr) {
        std::size_t source_bytes = 0;
        auto data_result = reader.tensor_data(name, source_bytes);
        if (!data_result.ok()) return data_result.status();
        void* host = nullptr;
        Status st = pinned_host->allocate(want_bytes, &host);
        if (!st.ok()) return st;
        if (spec.dtype == io::SType::F32) {
            const std::size_t elements = static_cast<std::size_t>(shape[0]) * shape[1];
            const float* src = static_cast<const float*>(data_result.value());
            auto* dst = static_cast<bf16_t*>(host);
            for (std::size_t i = 0; i < elements; ++i) dst[i].data = f32_to_bf16_rne(src[i]);
        } else {
            std::memcpy(host, data_result.value(), want_bytes);
        }
        w.host_resident = true;
        w.host_payload = host;
        apply_default_compute_spec(w);
        return w;
    }

    std::vector<std::size_t> strides = {shape[1], 1};
    const std::size_t arena_used_before = arena.used();
    w.bf16 = alloc_tensor(shape, strides, arena);
    if (w.bf16.ndim() == 0) {
        return Status::insufficient_memory(
            "matrix allocation failed: " + name + " want " + gpu::format_gib(want_bytes) +
                " arena used " + gpu::format_gib(arena_used_before) + " / capacity " +
                gpu::format_gib(arena.capacity()),
            __FILE__, __LINE__);
    }
    if (spec.dtype == io::SType::F32) {
        const std::size_t elements = static_cast<std::size_t>(shape[0]) * shape[1];
        if (!upload_tensor_f32_to_bf16(reader, name, w.bf16.data<void>(), elements, stream).ok()) {
            return Status::invalid_state(
                ("matrix upload failed: " + name).c_str(), __FILE__, __LINE__);
        }
    } else if (!upload_tensor_direct(reader, name, w.bf16.data<void>(), stream).ok()) {
        return Status::invalid_state(
            ("matrix upload failed: " + name).c_str(), __FILE__, __LINE__);
    }
    return w;
}

Result<MatrixWeight> load_quantized_view(
    const QuantizedTensorView& v,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    const std::string& name = v.name;

    if (v.logical_shape.size() != 2) {
        return Status::invalid_argument(
            ("quantized matrix weight must be 2D: " + name).c_str(), __FILE__, __LINE__);
    }
    const uint64_t m = static_cast<uint64_t>(v.logical_shape[0]);
    const uint64_t k = static_cast<uint64_t>(v.logical_shape[1]);
    if (m == 0 || k == 0) {
        return Status::invalid_argument(
            ("quantized matrix weight must be non-empty: " + name).c_str(), __FILE__, __LINE__);
    }
    const uint64_t kp = static_cast<uint64_t>(v.k_padded);

    MatrixWeight w;
    w.rows = static_cast<uint32_t>(m);
    w.cols = static_cast<uint32_t>(k);

    if (v.encoding == QuantizedEncoding::Bf16) {
        if (v.codes.data != nullptr || v.metadata1.data != nullptr) {
            return Status::invalid_argument(
                ("quantized bf16 tensor must not carry codes/scales: " + name).c_str(), __FILE__, __LINE__);
        }
        auto st = expect_bytes(name + " data", v.data, m * k * 2);
        if (!st.ok()) return st;
        const std::uint64_t k_align = options.allow_int8_w32_k32 ? kInt8W32Block : 128u;
        if (options.quantize_int8_w32 && (k % k_align) == 0u) {
            const std::uint64_t blocks = k / kInt8W32Block;
            std::vector<std::uint8_t> codes(static_cast<std::size_t>(m * k));
            std::vector<shelf::fp16_t> scales(static_cast<std::size_t>(m * blocks));
            st = quantize_bf16_to_int8_w32_host(name, v.data.data, m, k, codes.data(),
                                                scales.data());
            if (!st.ok()) return st;
            w.encoding = MatrixEncoding::Int8W32;
            w.k_padded = static_cast<uint32_t>(k);
            std::vector<std::size_t> code_shape = {m, k};
            std::vector<std::size_t> code_strides = {k, 1};
            w.codes = alloc_bytes(m * k, code_shape, code_strides, arena);
            if (w.codes.ndim() == 0) {
                return Status::insufficient_memory(
                    ("int8 w32 codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.codes.data<void>(), codes.data(), codes.size(), stream);
            if (!st.ok()) return st;
            std::vector<std::size_t> scale_shape = {m, blocks};
            std::vector<std::size_t> scale_strides = {blocks, 1};
            w.scales = alloc_bytes(m * blocks * sizeof(shelf::fp16_t), scale_shape,
                                   scale_strides, arena);
            if (w.scales.ndim() == 0) {
                return Status::insufficient_memory(
                    ("int8 w32 scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.scales.data<void>(), scales.data(),
                                scales.size() * sizeof(shelf::fp16_t), stream);
            if (!st.ok()) return st;
            w.storage_scale_stride_bytes =
                static_cast<std::uint32_t>(blocks * sizeof(shelf::fp16_t));
            apply_default_compute_spec(w);
            return w;
        }
        w.encoding = MatrixEncoding::Bf16;
        w.k_padded = static_cast<uint32_t>(k);
        if (options.pinned_host != nullptr) {
            void* host = nullptr;
            st = options.pinned_host->allocate(static_cast<std::size_t>(m * k * 2), &host);
            if (!st.ok()) return st;
            std::memcpy(host, v.data.data, static_cast<std::size_t>(m * k * 2));
            w.host_resident = true;
            w.host_payload = host;
            apply_default_compute_spec(w);
            return w;
        }
        std::vector<std::size_t> shape = {m, k};
        std::vector<std::size_t> strides = {k, 1};
        w.bf16 = alloc_bytes(m * k * 2, shape, strides, arena);
        if (w.bf16.ndim() == 0) {
            return Status::insufficient_memory(
                ("quantized matrix allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.bf16.data<void>(), v.data.data, v.data.size, stream);
        if (!st.ok()) return st;
        apply_default_compute_spec(w);
        return w;
    }

    if (kp < k || kp % 32 != 0) {
        return Status::invalid_argument(
            ("quantized matrix k_padded invalid: " + name).c_str(), __FILE__, __LINE__);
    }
    if (v.data.data != nullptr) {
        return Status::invalid_argument(
            ("quantized tensor must not carry bf16 data: " + name).c_str(), __FILE__, __LINE__);
    }
    w.k_padded = static_cast<uint32_t>(kp);

    if (v.encoding == QuantizedEncoding::Fp8) {
        if ((kp % 128u) != 0u) {
            return Status::invalid_argument(
                ("fp8 block128 k_padded must be a multiple of 128: " + name).c_str(),
                __FILE__, __LINE__);
        }
        const uint64_t scale_block_k = v.scale_block_k != 0 ? v.scale_block_k : 128u;
        const uint64_t scale_n = (m + 127u) / 128u;
        const uint64_t scale_k = kp / scale_block_k;
        auto st = expect_bytes(name + " codes", v.codes, m * kp);
        if (!st.ok()) return st;
        st = expect_bytes(name + " scales", v.metadata1, scale_n * scale_k * sizeof(float));
        if (!st.ok()) return st;

        quantization::fp8::Fp8BlockCanonicalView cv;
        cv.batch = 1;
        cv.n = m;
        cv.padded_k = kp;
        cv.codes = static_cast<const uint8_t*>(v.codes.data);
        cv.codes_bytes = v.codes.size;
        cv.scales = reinterpret_cast<const float*>(v.metadata1.data);
        cv.scales_bytes = v.metadata1.size;
        cv.scale_n = scale_n;
        cv.scale_k = scale_k;
        cv.scale_block_k = scale_block_k;
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("fp8 block128 canonical payload invalid: " + name).c_str(), __FILE__, __LINE__);
        }
        w.encoding = MatrixEncoding::Fp8Finegrained;
        w.weight_scale_group = static_cast<uint32_t>(scale_block_k);

        if (!options.preshuffle) {
            std::vector<std::size_t> cshape = {m, kp};
            std::vector<std::size_t> cstrides = {kp, 1};
            w.codes = alloc_bytes(v.codes.size, cshape, cstrides, arena);
            if (w.codes.ndim() == 0) {
                return Status::insufficient_memory(
                    ("quantized matrix codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.codes.data<void>(), v.codes.data, v.codes.size, stream);
            if (!st.ok()) return st;
            std::vector<std::size_t> sshape = {scale_n, scale_k};
            std::vector<std::size_t> sstrides = {scale_k, 1};
            w.scales = alloc_tensor_f32(sshape, sstrides, arena);
            if (w.scales.ndim() == 0) {
                return Status::insufficient_memory(
                    ("quantized matrix scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.scales.data<void>(), v.metadata1.data, v.metadata1.size, stream);
            if (!st.ok()) return st;
            w.storage_scale_stride_bytes = static_cast<uint32_t>(scale_k * sizeof(float));
            w.codes_row_stride_bytes = static_cast<uint32_t>(kp);
            w.scale_row_stride_bytes = static_cast<uint32_t>(scale_k * sizeof(float));
            apply_default_compute_spec(w);
            return w;
        }

        quantization::fp8::Fp8NativeHost native;
        if (!quantization::fp8::preshuffle_fp8_native(cv, native)) {
            return Status::invalid_argument(
                ("fp8 block128 payload not supported for arch: " + name).c_str(), __FILE__, __LINE__);
        }
        std::vector<std::size_t> cshape = {native.rows / 16u, native.codes_row_stride_bytes};
        std::vector<std::size_t> cstrides = {native.codes_row_stride_bytes, 1};
        w.codes = alloc_bytes(native.codes_bytes, cshape, cstrides, arena);
        if (w.codes.ndim() == 0) {
            return Status::insufficient_memory(
                ("quantized matrix codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device_blocking(w.codes.data<void>(), native.codes.get(),
                                     native.codes_bytes, stream);
        if (!st.ok()) return st;
        std::vector<std::size_t> sshape = {native.scale_n, native.scale_k};
        std::vector<std::size_t> sstrides = {native.scale_k, 1};
        w.scales = alloc_tensor_f32(sshape, sstrides, arena);
        if (w.scales.ndim() == 0) {
            return Status::insufficient_memory(
                ("quantized matrix scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device_blocking(w.scales.data<void>(), native.scales.get(),
                                     native.scale_count * sizeof(float), stream);
        if (!st.ok()) return st;
        w.storage_scale_stride_bytes = static_cast<uint32_t>(native.scale_k * sizeof(float));
        w.codes_row_stride_bytes = static_cast<uint32_t>(native.codes_row_stride_bytes);
        w.scale_row_stride_bytes = static_cast<uint32_t>(native.scale_k * sizeof(float));
        w.preshuffled = true;
        apply_default_compute_spec(w);
        return w;
    }

    if (v.encoding == QuantizedEncoding::Fp8PerChannel) {
        auto st = expect_bytes(name + " codes", v.codes, m * kp);
        if (!st.ok()) return st;
        st = expect_bytes(name + " scales", v.metadata1, m * sizeof(float));
        if (!st.ok()) return st;
        if ((kp % 64u) != 0u) {
            return Status::unsupported(
                ("fp8 per-channel k must be a multiple of 64: " + name).c_str(),
                __FILE__, __LINE__);
        }
        quantization::fp8::Fp8BlockCanonicalView cv;
        cv.batch = 1;
        cv.n = m;
        cv.padded_k = kp;
        cv.codes = static_cast<const std::uint8_t*>(v.codes.data);
        cv.codes_bytes = v.codes.size;
        cv.scale_n = (m + 127u) / 128u;
        cv.scale_k = kp / 128u;
        cv.scale_block_k = 128u;
        std::vector<float> dummy_scales(
            static_cast<std::size_t>(cv.scale_n * cv.scale_k), 0.0f);
        cv.scales = dummy_scales.data();
        cv.scales_bytes = dummy_scales.size() * sizeof(float);
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("fp8 per-channel canonical payload invalid: " + name).c_str(),
                __FILE__, __LINE__);
        }
        quantization::fp8::Fp8NativeHost native;
        if (!quantization::fp8::preshuffle_fp8_native(cv, native)) {
            return Status::invalid_argument(
                ("fp8 per-channel payload not supported for arch: " + name).c_str(),
                __FILE__, __LINE__);
        }
        w.encoding = MatrixEncoding::Fp8PerChannel;
        w.weight_scale_group = 0;
        std::vector<std::size_t> cshape = {native.rows / 16u,
                                           static_cast<std::size_t>(
                                               native.codes_row_stride_bytes)};
        std::vector<std::size_t> cstrides = {
            static_cast<std::size_t>(native.codes_row_stride_bytes), 1u};
        w.codes = alloc_bytes(native.codes_bytes, cshape, cstrides, arena);
        if (w.codes.ndim() == 0) {
            return Status::insufficient_memory(
                ("fp8 per-channel codes allocation failed: " + name).c_str(), __FILE__,
                __LINE__);
        }
        st = copy_to_device_blocking(w.codes.data<void>(), native.codes.get(),
                                     native.codes_bytes, stream);
        if (!st.ok()) return st;
        std::vector<std::size_t> sshape = {static_cast<std::size_t>(m)};
        std::vector<std::size_t> sstrides = {1u};
        w.scales = alloc_tensor_f32(sshape, sstrides, arena);
        if (w.scales.ndim() == 0) {
            return Status::insufficient_memory(
                ("fp8 per-channel scales allocation failed: " + name).c_str(), __FILE__,
                __LINE__);
        }
        st = copy_to_device_blocking(w.scales.data<void>(), v.metadata1.data,
                                     v.metadata1.size, stream);
        if (!st.ok()) return st;
        w.codes_row_stride_bytes =
            static_cast<uint32_t>(native.codes_row_stride_bytes);
        w.scale_row_stride_bytes = static_cast<uint32_t>(sizeof(float));
        w.storage_scale_stride_bytes = static_cast<uint32_t>(sizeof(float));
        w.preshuffled = true;
        apply_default_compute_spec(w);
        return w;
    }

    if (v.encoding == QuantizedEncoding::Mxfp4) {
        if ((kp % 64u) != 0u) {
            return Status::unsupported(
                ("mxfp4 matrix weight k_padded must be a multiple of 64: " + name).c_str(),
                __FILE__, __LINE__);
        }
        const uint64_t packed_k = kp / quantization::kMxfp4WeightsPerCode;
        const uint64_t scale_k = kp / quantization::kMxfp4ScaleBlockK;
        auto st = expect_bytes(name + " codes", v.codes, m * packed_k);
        if (!st.ok()) return st;
        st = expect_bytes(name + " scales", v.metadata1, m * scale_k);
        if (!st.ok()) return st;

        quantization::mxfp4::Mxfp4CanonicalView cv;
        cv.batch = 1;
        cv.n = m;
        cv.padded_k = kp;
        cv.codes = static_cast<const uint8_t*>(v.codes.data);
        cv.codes_bytes = v.codes.size;
        cv.scales = static_cast<const uint8_t*>(v.metadata1.data);
        cv.scales_bytes = v.metadata1.size;
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("mxfp4 canonical payload invalid: " + name).c_str(), __FILE__, __LINE__);
        }
        const uint64_t scale_count = m * scale_k;
        for (uint64_t i = 0; i < scale_count; ++i) {
            if (cv.scales[i] == quantization::mxfp4::kE8m0NanByte) {
                return Status::invalid_argument(
                    ("mxfp4 scale stream carries an E8M0 NaN byte: " + name).c_str(),
                    __FILE__, __LINE__);
            }
        }

        w.encoding = MatrixEncoding::Mxfp4;
        w.weight_scale_group = quantization::kMxfp4ScaleBlockK;

        if (options.preshuffle) {
            quantization::mxfp4::Mxfp4NativeHost native;
            if (!quantization::mxfp4::preshuffle_mxfp4_native(cv, native)) {
                return Status::invalid_argument(
                    ("mxfp4 native payload not supported for arch: " + name).c_str(),
                    __FILE__, __LINE__);
            }
            const uint64_t tiles = native.rows / 16u;
            std::vector<std::size_t> cshape = {tiles, native.codes_row_stride_bytes};
            std::vector<std::size_t> cstrides = {native.codes_row_stride_bytes, 1};
            w.codes = alloc_bytes(native.codes.size(), cshape, cstrides, arena);
            if (w.codes.ndim() == 0) {
                return Status::insufficient_memory(
                    ("mxfp4 native codes allocation failed: " + name).c_str(),
                    __FILE__, __LINE__);
            }
            st = copy_to_device_blocking(w.codes.data<void>(), native.codes.data(),
                                         native.codes.size(), stream);
            if (!st.ok()) return st;

            std::vector<std::size_t> sshape = {m, scale_k};
            std::vector<std::size_t> sstrides = {scale_k, 1};
            w.scales = alloc_bytes(native.scales.size(), sshape, sstrides, arena);
            if (w.scales.ndim() == 0) {
                return Status::insufficient_memory(
                    ("mxfp4 native scales allocation failed: " + name).c_str(),
                    __FILE__, __LINE__);
            }
            st = copy_to_device_blocking(w.scales.data<void>(), native.scales.data(),
                                         native.scales.size(), stream);
            if (!st.ok()) return st;

            std::vector<std::size_t> rshape = {m, 1};
            std::vector<std::size_t> rstrides = {1, 1};
            w.row_ref = alloc_bytes(native.row_ref.size(), rshape, rstrides, arena);
            if (w.row_ref.ndim() == 0) {
                return Status::insufficient_memory(
                    ("mxfp4 row reference allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device_blocking(w.row_ref.data<void>(), native.row_ref.data(),
                                         native.row_ref.size(), stream);
            if (!st.ok()) return st;

            w.codes_row_stride_bytes = static_cast<uint32_t>(native.codes_row_stride_bytes);
            w.scale_row_stride_bytes = static_cast<uint32_t>(native.scale_row_stride_bytes);
            w.storage_scale_stride_bytes = static_cast<uint32_t>(native.scale_row_stride_bytes);
            w.preshuffled = true;
            w.row_ref_exact = native.row_ref_exact;
            apply_default_compute_spec(w);
            return w;
        }

        std::vector<std::size_t> cshape = {m, packed_k};
        std::vector<std::size_t> cstrides = {packed_k, 1};
        w.codes = alloc_bytes(v.codes.size, cshape, cstrides, arena);
        if (w.codes.ndim() == 0) {
            return Status::insufficient_memory(
                ("mxfp4 codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.codes.data<void>(), v.codes.data, v.codes.size, stream);
        if (!st.ok()) return st;

        std::vector<std::size_t> sshape = {m, scale_k};
        std::vector<std::size_t> sstrides = {scale_k, 1};
        w.scales = alloc_bytes(v.metadata1.size, sshape, sstrides, arena);
        if (w.scales.ndim() == 0) {
            return Status::insufficient_memory(
                ("mxfp4 scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.scales.data<void>(), v.metadata1.data, v.metadata1.size, stream);
        if (!st.ok()) return st;

        w.codes_row_stride_bytes = static_cast<uint32_t>(packed_k);
        w.scale_row_stride_bytes = static_cast<uint32_t>(scale_k);
        w.storage_scale_stride_bytes = static_cast<uint32_t>(scale_k);
        w.preshuffled = options.preshuffle;
        apply_default_compute_spec(w);
        return w;
    }

    if (v.encoding == QuantizedEncoding::Exl3) {
        if ((kp % 128u) != 0u || (m % 128u) != 0u) {
            return Status::unsupported(
                ("exl3 matrix shape must be 128-aligned: " + name).c_str(), __FILE__,
                __LINE__);
        }

        if (v.data.data != nullptr || v.metadata1.data != nullptr) {
            return Status::invalid_argument(
                ("exl3 tensor must not carry data or scale: " + name).c_str(), __FILE__,
                __LINE__);
        }
        if (v.suh.data == nullptr || v.svh.data == nullptr || v.marker.data == nullptr) {
            return Status::invalid_argument(
                ("exl3 tensor is missing suh/svh/marker: " + name).c_str(), __FILE__,
                __LINE__);
        }
        const uint32_t ka = v.exl3_ka;
        const bool mixed = !v.row_blocks.empty();
        if (!mixed && (ka < 1u || ka > 8u || (v.exl3_half && (ka < 2u || ka > 4u)))) {
            return Status::invalid_argument(
                ("exl3 bit rate is invalid: " + name).c_str(), __FILE__, __LINE__);
        }
        const uint64_t words = 16u * ka + (v.exl3_half ? 8u : 0u);
        const uint64_t kt = kp / 16u;
        const uint64_t nt = m / 16u;
        const uint64_t trellis_bytes = mixed ? v.row_blocks.back().word_offset * 4u : kt * nt * words * 2u;
        auto st = expect_bytes(name + " trellis", v.codes, trellis_bytes);
        if (!st.ok()) return st;
        st = expect_bytes(name + " suh", v.suh, kp * 2u);
        if (!st.ok()) return st;
        st = expect_bytes(name + " svh", v.svh, m * 2u);
        if (!st.ok()) return st;
        st = expect_bytes(name + " marker", v.marker, 4u);
        if (!st.ok()) return st;

        w.encoding = MatrixEncoding::Exl3;
        w.exl3_ka = ka;
        w.exl3_half = v.exl3_half;

        const uint64_t codes_row_bytes = nt * words * 2u;
        std::vector<std::size_t> cshape = {static_cast<std::size_t>(kt),
                                           static_cast<std::size_t>(nt),
                                           static_cast<std::size_t>(words * 2u)};
        std::vector<std::size_t> cstrides = {static_cast<std::size_t>(codes_row_bytes),
                                             static_cast<std::size_t>(words * 2u), 1u};
        if (mixed) {
            cshape = {v.codes.size};
            cstrides = {1u};
            const size_t bytes = v.row_blocks.size() * sizeof(quantization::exl3::RateBlock);
            w.exl3_rate_blocks = alloc_bytes(bytes, {bytes}, {1u}, arena);
            if (!w.exl3_rate_blocks.ndim())
                return Status::insufficient_memory("EXL3 row block table", __FILE__, __LINE__);
            st = copy_to_device_blocking(w.exl3_rate_blocks.data<void>(), v.row_blocks.data(), bytes, stream);
            if (!st.ok()) return st;
        }
        w.codes = alloc_bytes(v.codes.size, cshape, cstrides, arena);
        if (w.codes.ndim() == 0) {
            return Status::insufficient_memory(
                ("exl3 trellis allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        if (v.marker.size != 4u || v.marker.data == nullptr) {
            return Status::invalid_argument(
                ("exl3 marker must be 4 bytes: " + name).c_str(), __FILE__, __LINE__);
        }
        uint32_t multiplier = 0;
        std::memcpy(&multiplier, v.marker.data, sizeof(multiplier));
        if (multiplier != quantization::exl3::kExl3Mul24Multiplier) {
            return Status::unsupported(
                ("exl3 codebook is not mul24: " + name).c_str(), __FILE__, __LINE__);
        }
        std::vector<uint16_t> resident;
        const void* payload = v.codes.data;
        if (!mixed) {
            resident.resize(trellis_bytes / 2u);
            if (!quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                    static_cast<const uint16_t*>(v.codes.data), kt, nt, 2u * ka + v.exl3_half, resident.data(),
                    std::max(1u, std::thread::hardware_concurrency()))) {
                return Status::invalid_argument(
                    ("exl3 tile repack failed: " + name).c_str(), __FILE__, __LINE__);
            }
            payload = resident.data();
        }
        st = copy_to_device(w.codes.data<void>(), payload, trellis_bytes, stream);
        if (st.ok()) {
            const hipError_t synced = hipStreamSynchronize(stream);
            if (synced != hipSuccess)
                return Status::hip_error("hipStreamSynchronize", hipGetErrorString(synced), __FILE__, __LINE__);
        }
        if (!st.ok()) return st;
        w.quant_spec = quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
        w.compute_spec = quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;

        std::vector<std::size_t> suh_shape = {static_cast<std::size_t>(kp)};
        std::vector<std::size_t> suh_strides = {1};
        w.exl3_suh = alloc_tensor(suh_shape, suh_strides, arena);
        if (w.exl3_suh.ndim() == 0) {
            return Status::insufficient_memory(
                ("exl3 suh allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.exl3_suh.data<void>(), v.suh.data, v.suh.size, stream);
        if (!st.ok()) return st;

        std::vector<std::size_t> svh_shape = {static_cast<std::size_t>(m)};
        std::vector<std::size_t> svh_strides = {1};
        w.exl3_svh = alloc_tensor(svh_shape, svh_strides, arena);
        if (w.exl3_svh.ndim() == 0) {
            return Status::insufficient_memory(
                ("exl3 svh allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.exl3_svh.data<void>(), v.svh.data, v.svh.size, stream);
        if (!st.ok()) return st;

        std::vector<std::size_t> marker_shape = {4};
        std::vector<std::size_t> marker_strides = {1};
        w.exl3_marker = alloc_bytes(4, marker_shape, marker_strides, arena);
        if (w.exl3_marker.ndim() == 0) {
            return Status::insufficient_memory(
                ("exl3 marker allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.exl3_marker.data<void>(), v.marker.data, v.marker.size, stream);
        if (!st.ok()) return st;

        w.codes_row_stride_bytes = static_cast<uint32_t>(codes_row_bytes);
        w.preshuffled = false;
        return w;
    }

    if (v.encoding == QuantizedEncoding::Int8W32) {
        if ((k % kInt8W32Block) != 0u || kp != k) {
            return Status::invalid_argument(
                ("int8_w32 matrix k must be nonzero multiple of 32 and k_padded == k: " + name)
                    .c_str(),
                __FILE__, __LINE__);
        }
        if (v.data.data != nullptr) {
            return Status::invalid_argument(
                ("int8_w32 matrix must not carry bf16 data: " + name).c_str(), __FILE__, __LINE__);
        }
        const std::uint64_t blocks = k / kInt8W32Block;
        auto st = expect_bytes(name + " int8_w32 codes", v.codes, m * k);
        if (!st.ok()) return st;
        st = expect_bytes(name + " int8_w32 scales", v.metadata1, m * blocks * sizeof(shelf::fp16_t));
        if (!st.ok()) return st;
        const auto* scale_words = reinterpret_cast<const std::uint16_t*>(v.metadata1.data);
        const std::uint64_t scale_count = m * blocks;
        for (std::uint64_t i = 0; i < scale_count; ++i) {
            const std::uint16_t bits = scale_words[i];
            if ((bits & 0x7C00u) == 0x7C00u ||
                ((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u)) {
                return Status::invalid_argument(
                    ("int8_w32 scale is non-finite or negative: " + name).c_str(),
                    __FILE__, __LINE__);
            }
        }
        w.encoding = MatrixEncoding::Int8W32;
        w.k_padded = static_cast<uint32_t>(k);
        w.codes_row_stride_bytes = static_cast<uint32_t>(k);
        w.scale_row_stride_bytes = static_cast<uint32_t>(blocks * sizeof(shelf::fp16_t));
        w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
        if (options.pinned_host != nullptr) {
            void* host_codes = nullptr;
            void* host_scales = nullptr;
            st = options.pinned_host->allocate(static_cast<std::size_t>(m * k), &host_codes);
            if (!st.ok()) return st;
            st = options.pinned_host->allocate(
                static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)), &host_scales);
            if (!st.ok()) return st;
            std::memcpy(host_codes, v.codes.data, static_cast<std::size_t>(m * k));
            std::memcpy(host_scales, v.metadata1.data,
                        static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)));
            w.host_resident = true;
            w.host_codes = host_codes;
            w.host_scales = host_scales;
            apply_default_compute_spec(w);
            return w;
        }
        std::vector<std::size_t> code_shape = {m, k};
        std::vector<std::size_t> code_strides = {k, 1};
        w.codes = alloc_bytes(m * k, code_shape, code_strides, arena);
        if (w.codes.ndim() == 0) {
            return Status::insufficient_memory(
                ("int8_w32 codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.codes.data<void>(), v.codes.data, static_cast<std::size_t>(m * k),
                            stream);
        if (!st.ok()) return st;
        std::vector<std::size_t> scale_shape = {m, blocks};
        std::vector<std::size_t> scale_strides = {blocks, 1};
        w.scales = alloc_bytes16(scale_count * sizeof(shelf::fp16_t), scale_shape,
                                 scale_strides, arena);
        if (w.scales.ndim() == 0) {
            return Status::insufficient_memory(
                ("int8_w32 scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        st = copy_to_device(w.scales.data<void>(), v.metadata1.data,
                            static_cast<std::size_t>(scale_count * sizeof(shelf::fp16_t)), stream);
        if (!st.ok()) return st;
        apply_default_compute_spec(w);
        return w;
    }

    if (v.encoding == QuantizedEncoding::Srd) {
        using namespace quantization::srd;
        const bool is_v3 = v.srd_trellis_version == 3u;
        const uint32_t tile_n = is_v3 ? kSrdtV3TileN : kSrdTileN;
        if (kp != k || (m % tile_n) != 0u || (k % kSrdBlockWeights) != 0u) {
            return Status::unsupported(
                ("srd matrix shape invalid: " + name).c_str(), __FILE__, __LINE__);
        }
        const uint32_t dense_rows = v.srd_dense_rows;
        const uint32_t had_k = v.srd_had_k;
        const uint32_t had_n = v.srd_had_n;
        const uint32_t dmode = v.srd_dmode;
        if (dense_rows > m || (dense_rows % tile_n) != 0u ||
            !srd_valid_had_k(had_k) || !srd_valid_had_n(had_n) ||
            dmode > 1u || (k % had_k) != 0u || (m % had_n) != 0u) {
            return Status::invalid_argument(
                ("srd matrix metadata invalid: " + name).c_str(), __FILE__, __LINE__);
        }
        const uint64_t k_blocks = k / kSrdBlockWeights;
        Status st = expect_bytes(name + " srd tp_biased", v.marker,
                                 kSrdCodebookSize * sizeof(int32_t));
        if (!st.ok()) return st;

        if (is_v3) {
            const uint32_t base_bits = v.srd_base_bits;
            const uint32_t mid_rows = v.srd_mid_rows;
            const uint32_t base_rows = v.srd_base_rows;
            if ((base_bits != 3u && base_bits != 4u) ||
                (mid_rows % tile_n) != 0u || (base_rows % tile_n) != 0u ||
                static_cast<uint64_t>(dense_rows) + static_cast<uint64_t>(mid_rows) +
                    static_cast<uint64_t>(base_rows) != m) {
                return Status::invalid_argument(
                    ("srdt_v3 band metadata invalid: " + name).c_str(), __FILE__, __LINE__);
            }
            const uint64_t payload_bytes = srdt_v3_payload_bytes(
                k, dense_rows, mid_rows, base_rows, base_bits);
            st = expect_bytes(name + " srdt_v3 codes", v.codes, payload_bytes);
            if (!st.ok()) return st;
            st = expect_bytes(name + " srdt_v3 scales", v.metadata1,
                              static_cast<uint64_t>(m) * sizeof(uint16_t));
            if (!st.ok()) return st;
            w.codes = alloc_bytes(
                static_cast<std::size_t>(payload_bytes),
                {static_cast<std::size_t>(payload_bytes)}, {1u}, arena);
            if (w.codes.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srdt_v3 codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(
                w.codes.data<void>(), v.codes.data, static_cast<std::size_t>(payload_bytes), stream);
            if (!st.ok()) return st;
            w.scales = alloc_bytes16(
                static_cast<std::size_t>(m * sizeof(uint16_t)),
                {static_cast<std::size_t>(m)}, {1u}, arena);
            if (w.scales.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srdt_v3 scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(
                w.scales.data<void>(), v.metadata1.data,
                static_cast<std::size_t>(m * sizeof(uint16_t)), stream);
            if (!st.ok()) return st;
            w.srd_trellis_version = 3u;
            w.srd_base_bits = base_bits;
            w.srd_mid_rows = mid_rows;
            w.srd_base_rows = base_rows;
        } else {
            const uint64_t n_srd = m - dense_rows;
            if (n_srd > 0u) {
                const uint64_t payload_bytes = n_srd * k_blocks * 16u;
                st = expect_bytes(name + " srd codes", v.codes, payload_bytes);
                if (!st.ok()) return st;
                st = expect_bytes(name + " srd scales", v.metadata1, n_srd * 2u);
                if (!st.ok()) return st;
                std::vector<uint32_t> tiled(static_cast<std::size_t>(n_srd * k_blocks * 4u));
                srd_repack_payload_to_tiles(
                    static_cast<const uint32_t*>(v.codes.data), tiled.data(), n_srd, k_blocks);
                const std::size_t tile_row_bytes = static_cast<std::size_t>(k_blocks * kSrdTileN * 16u);
                w.codes = alloc_bytes(
                    static_cast<std::size_t>(payload_bytes),
                    {static_cast<std::size_t>(n_srd / kSrdTileN), tile_row_bytes},
                    {tile_row_bytes, 1u}, arena);
                if (w.codes.ndim() == 0) {
                    return Status::insufficient_memory(
                        ("srd codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
                }
                st = copy_to_device_blocking(
                    w.codes.data<void>(), tiled.data(), static_cast<std::size_t>(payload_bytes), stream);
                if (!st.ok()) return st;
            }

            if (dense_rows > 0u) {
                const uint64_t dense_bytes = static_cast<uint64_t>(dense_rows) * k;
                st = expect_bytes(name + " srd dense codes", v.metadata2, dense_bytes);
                if (!st.ok()) return st;
                st = expect_bytes(name + " srd dense scales", v.metadata3,
                                  static_cast<uint64_t>(dense_rows) * 2u);
                if (!st.ok()) return st;
                std::vector<uint8_t> dense_tiled(static_cast<std::size_t>(dense_bytes));
                srd_repack_dense_to_tiles(
                    static_cast<const int8_t*>(v.metadata2.data), dense_tiled.data(), dense_rows, k);
                const std::size_t dense_tile_bytes = static_cast<std::size_t>(k_blocks * 32u * 16u);
                w.srd_dense_codes = alloc_bytes(
                    static_cast<std::size_t>(dense_bytes),
                    {static_cast<std::size_t>(dense_rows / kSrdTileN), dense_tile_bytes},
                    {dense_tile_bytes, 1u}, arena);
                if (w.srd_dense_codes.ndim() == 0) {
                    return Status::insufficient_memory(
                        ("srd dense codes allocation failed: " + name).c_str(), __FILE__, __LINE__);
                }
                st = copy_to_device_blocking(
                    w.srd_dense_codes.data<void>(), dense_tiled.data(), dense_tiled.size(), stream);
                if (!st.ok()) return st;
            }

            std::vector<uint16_t> all_scales(static_cast<std::size_t>(m));
            if (dense_rows > 0u) {
                std::memcpy(all_scales.data(), v.metadata3.data,
                            static_cast<std::size_t>(dense_rows) * sizeof(uint16_t));
            }
            if (n_srd > 0u) {
                std::memcpy(all_scales.data() + dense_rows, v.metadata1.data,
                            static_cast<std::size_t>(n_srd) * sizeof(uint16_t));
            }
            w.scales = alloc_bytes16(
                static_cast<std::size_t>(m * sizeof(uint16_t)),
                {static_cast<std::size_t>(m)}, {1u}, arena);
            if (w.scales.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srd scales allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device_blocking(
                w.scales.data<void>(), all_scales.data(),
                static_cast<std::size_t>(m * sizeof(uint16_t)), stream);
            if (!st.ok()) return st;
        }

        if (v.suh.data != nullptr) {
            st = expect_bytes(name + " srd su", v.suh, k * sizeof(uint16_t));
            if (!st.ok()) return st;
            w.srd_su = alloc_bytes16(
                static_cast<std::size_t>(k * sizeof(uint16_t)),
                {static_cast<std::size_t>(k)}, {1u}, arena);
            if (w.srd_su.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srd su allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.srd_su.data<void>(), v.suh.data, v.suh.size, stream);
            if (!st.ok()) return st;
        }

        if (v.svh.data != nullptr) {
            st = expect_bytes(name + " srd sv", v.svh, m * sizeof(uint16_t));
            if (!st.ok()) return st;
            w.srd_sv = alloc_bytes16(
                static_cast<std::size_t>(m * sizeof(uint16_t)),
                {static_cast<std::size_t>(m)}, {1u}, arena);
            if (w.srd_sv.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srd sv allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.srd_sv.data<void>(), v.svh.data, v.svh.size, stream);
            if (!st.ok()) return st;
        }

        std::vector<int32_t> row_perm;
        bool has_non_identity_perm = false;
        if (v.metadata4.data != nullptr) {
            st = expect_bytes(name + " srd inv_row_perm", v.metadata4, m * sizeof(int64_t));
            if (!st.ok()) return st;
            row_perm.resize(static_cast<std::size_t>(m));
            if (!srd_invert_row_perm(
                    static_cast<const int64_t*>(v.metadata4.data), row_perm.data(), m)) {
                return Status::invalid_argument(
                    ("srd inv_row_perm is not a valid permutation: " + name).c_str(),
                    __FILE__, __LINE__);
            }
            for (uint32_t i = 0u; i < m; ++i) {
                if (row_perm[i] != static_cast<int32_t>(i)) {
                    has_non_identity_perm = true;
                    break;
                }
            }
            if (has_non_identity_perm) {
                const std::size_t perm_bytes = static_cast<std::size_t>(m * sizeof(int32_t));
                w.srd_row_perm = alloc_bytes(perm_bytes, {perm_bytes}, {1u}, arena);
                if (w.srd_row_perm.ndim() == 0) {
                    return Status::insufficient_memory(
                        ("srd row_perm allocation failed: " + name).c_str(), __FILE__, __LINE__);
                }
                st = copy_to_device_blocking(
                    w.srd_row_perm.data<void>(), row_perm.data(), perm_bytes, stream);
                if (!st.ok()) return st;
            }
        }

        if (v.srd_act_mu.data != nullptr) {
            const std::size_t mu_bytes = static_cast<std::size_t>(k * sizeof(float));
            st = expect_bytes(name + " srd act_mu", v.srd_act_mu, mu_bytes);
            if (!st.ok()) return st;
            w.srd_act_mu = alloc_bytes(mu_bytes, {mu_bytes}, {1u}, arena);
            if (w.srd_act_mu.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srd act_mu allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device(w.srd_act_mu.data<void>(), v.srd_act_mu.data, mu_bytes, stream);
            if (!st.ok()) return st;
        }

        if (v.srd_mean_bias.data != nullptr) {
            const std::size_t mb_bytes = static_cast<std::size_t>(m * sizeof(float));
            st = expect_bytes(name + " srd mean_bias", v.srd_mean_bias, mb_bytes);
            if (!st.ok()) return st;
            w.srd_mean_bias = alloc_bytes(mb_bytes, {mb_bytes}, {1u}, arena);
            if (w.srd_mean_bias.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srd mean_bias allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            if (has_non_identity_perm) {
                const auto* mb_orig = static_cast<const float*>(v.srd_mean_bias.data);
                std::vector<float> mb_perm(static_cast<std::size_t>(m));
                for (uint32_t i = 0u; i < m; ++i) {
                    mb_perm[i] = mb_orig[static_cast<uint32_t>(row_perm[i])];
                }
                st = copy_to_device_blocking(
                    w.srd_mean_bias.data<void>(), mb_perm.data(), mb_bytes, stream);
            } else {
                st = copy_to_device(
                    w.srd_mean_bias.data<void>(), v.srd_mean_bias.data, mb_bytes, stream);
            }
            if (!st.ok()) return st;
        }

        if (options.shared_srd_tp_biased != nullptr) {
            if (options.shared_srd_tp_biased->ndim() == 0) {
                *options.shared_srd_tp_biased =
                    alloc_bytes(v.marker.size, {v.marker.size}, {1u}, arena);
                if (options.shared_srd_tp_biased->ndim() == 0) {
                    return Status::insufficient_memory(
                        ("srd tp_biased allocation failed: " + name).c_str(), __FILE__, __LINE__);
                }
                st = copy_to_device_blocking(
                    options.shared_srd_tp_biased->data<void>(),
                    v.marker.data, v.marker.size, stream);
                if (!st.ok()) return st;
            }
            w.srd_tp_biased = *options.shared_srd_tp_biased;
        } else {
            w.srd_tp_biased = alloc_bytes(v.marker.size, {v.marker.size}, {1u}, arena);
            if (w.srd_tp_biased.ndim() == 0) {
                return Status::insufficient_memory(
                    ("srd tp_biased allocation failed: " + name).c_str(), __FILE__, __LINE__);
            }
            st = copy_to_device_blocking(
                w.srd_tp_biased.data<void>(), v.marker.data, v.marker.size, stream);
            if (!st.ok()) return st;
        }

        w.encoding = MatrixEncoding::Srd;
        w.srd_dense_rows = dense_rows;
        w.srd_had_k = had_k;
        w.srd_had_n = had_n;
        w.srd_dmode = dmode;
        w.srd_two_pass_h128 = v.srd_two_pass_h128;
        w.codes_row_stride_bytes = static_cast<uint32_t>(k_blocks * kSrdTileN * 16u);
        w.scale_row_stride_bytes = static_cast<uint32_t>(sizeof(uint16_t));
        w.storage_scale_stride_bytes = static_cast<uint32_t>(sizeof(uint16_t));
        w.preshuffled = true;
        apply_default_compute_spec(w);
        return w;
    }

    return Status::invalid_argument(
        ("quantized matrix unknown encoding: " + name).c_str(), __FILE__, __LINE__);
}

Result<MatrixWeight> load_quantized_matrix_impl(
    const QuantizedModelReader& reader,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    auto view_result = reader.resolve(name);
    if (!view_result.ok()) return view_result.status();

    OwnedCanonicalTensor partitioned_payload;
    QuantizedTensorView partitioned_view;
    const QuantizedTensorView* resolved = &view_result.value();
    const TensorPartitionDesc* applied_partition = nullptr;
    if (options.partition_plan != nullptr) {
        auto it = options.partition_plan->tensors.find(resolved->name);
        if (it != options.partition_plan->tensors.end()) {
            Status partition_status = materialize_rank_local_canonical(
                it->second, *resolved, partitioned_payload, partitioned_view);
            if (!partition_status.ok()) return partition_status;
            resolved = &partitioned_view;
            applied_partition = &it->second;
        }
    }

    Result<MatrixWeight> loaded = load_quantized_view(*resolved, arena, stream, options);
    if (!loaded.ok()) return loaded.status();
    if (applied_partition != nullptr) loaded.value().partition = *applied_partition;
    return loaded;
}

}

namespace {

bool safe_shard_name(const std::string& shard) {
    const fs::path path(shard);
    return !shard.empty() && shard.find(char{0}) == std::string::npos &&
           shard.find('\\') == std::string::npos && path.is_relative() &&
           !path.filename().empty() && std::find(path.begin(), path.end(), "..") == path.end();
}

Result<fs::path> resolve_shard(const std::string& directory, const std::string& name) {
    if (!safe_shard_name(name)) {
        return Status::invalid_argument("invalid shard name", __FILE__, __LINE__);
    }
    std::error_code ec;
    const auto root = fs::canonical(directory, ec);
    if (ec) return Status::invalid_argument("invalid model directory", __FILE__, __LINE__);
    const auto path = fs::weakly_canonical(root / name, ec);
    const auto relative = path.lexically_relative(root);
    if (ec || relative.empty() || *relative.begin() == "..") {
        return Status::invalid_argument("shard escapes model directory", __FILE__, __LINE__);
    }
    return path;
}

}

Result<SafetensorsCollection> SafetensorsCollection::open(const std::string& model_dir) {
    SafetensorsCollection col;
    col.model_dir_ = model_dir;

    std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream index_f(index_path);
    bool has_index = index_f.is_open();
    if (has_index) {
        nlohmann::json index_json;
        try {
            index_f >> index_json;
        } catch (const nlohmann::json::exception& e) {
            return Status::invalid_argument(
                ("bad safetensors index: " + std::string(e.what())).c_str(),
                __FILE__, __LINE__);
        }
        if (!index_json.contains("weight_map") || !index_json["weight_map"].is_object()) {
            return Status::invalid_argument(
                "bad safetensors index: missing weight_map", __FILE__, __LINE__);
        }
        for (auto it = index_json["weight_map"].begin();
             it != index_json["weight_map"].end(); ++it) {
            if (!it.value().is_string()) {
                return Status::invalid_argument("shard name must be a string", __FILE__, __LINE__);
            }
            const auto& shard = it.value().get_ref<const std::string&>();
            if (!safe_shard_name(shard)) {
                return Status::invalid_argument("invalid shard name in index", __FILE__, __LINE__);
            }
            col.weight_map_[it.key()] = shard;
        }
    } else {
        const fs::path single = fs::path(model_dir) / "model.safetensors";
        const fs::path srd_single = fs::path(model_dir) / "srd_model.safetensors";
        if (fs::exists(single)) {
            col.single_shard_ = "model.safetensors";
        } else if (fs::exists(srd_single) &&
                   fs::exists(fs::path(model_dir) / "srd_config.json")) {
            col.single_shard_ = "srd_model.safetensors";
        }
    }

    return col;
}

Result<io::StTensorSpec> SafetensorsCollection::tensor_spec(const std::string& name) const {
    auto reader_result = reader_for(name);
    if (!reader_result.ok()) return reader_result.status();
    return reader_result.value()->tensor_spec(name);
}

Result<const void*> SafetensorsCollection::tensor_data(const std::string& name, std::size_t& out_bytes) const {
    auto reader_result = reader_for(name);
    if (!reader_result.ok()) return reader_result.status();
    return reader_result.value()->tensor_data(name, out_bytes);
}

Result<std::string> SafetensorsCollection::tensor_shard(const std::string& name) const {
    std::string shard = shard_for(name);
    if (shard.empty()) {
        return Status::invalid_argument(
            ("tensor not found: " + name).c_str(), __FILE__, __LINE__);
    }
    auto path = resolve_shard(model_dir_, shard);
    if (!path.ok()) return path.status();
    return shard;
}

Result<io::StAxisSpan> SafetensorsCollection::tensor_span(const std::string& name) const {
    auto reader_result = reader_for(name);
    if (!reader_result.ok()) return reader_result.status();
    return reader_result.value()->tensor_span(name);
}

Result<io::StAxisSpan> SafetensorsCollection::axis_span(const std::string& name,
                                                         std::uint64_t unit_begin,
                                                         std::uint64_t unit_count) const {
    auto reader_result = reader_for(name);
    if (!reader_result.ok()) return reader_result.status();
    return reader_result.value()->axis_span(name, unit_begin, unit_count);
}

Result<std::uint64_t> SafetensorsCollection::shard_file_size(const std::string& shard) const {
    auto reader_result = open_shard(shard);
    if (!reader_result.ok()) return reader_result.status();
    return reader_result.value()->file_size();
}

std::string SafetensorsCollection::shard_for(const std::string& name) const {
    if (weight_map_.empty()) {
        if (!single_shard_.empty()) return single_shard_;
        return "model.safetensors-00001-of-00001.safetensors";
    }
    auto it = weight_map_.find(name);
    if (it == weight_map_.end()) return "";
    return it->second;
}

Result<const io::SafetensorsReader*> SafetensorsCollection::reader_for(const std::string& name) const {
    std::string shard = shard_for(name);
    if (shard.empty()) {
        return Status::invalid_argument(
            ("tensor not found: " + name).c_str(), __FILE__, __LINE__);
    }
    return open_shard(shard);
}

Result<const io::SafetensorsReader*> SafetensorsCollection::open_shard(const std::string& shard) const {
    auto existing = shard_readers_.find(shard);
    if (existing != shard_readers_.end()) {
        return &existing->second;
    }

    auto path = resolve_shard(model_dir_, shard);
    if (!path.ok()) return path.status();
    auto reader_result = io::SafetensorsReader::open(path.value().string());
    if (!reader_result.ok()) return reader_result.status();

    auto inserted = shard_readers_.emplace(shard, reader_result.release());
    return &inserted.first->second;
}

Result<std::vector<std::string>> SafetensorsCollection::tensor_names() const {
    std::vector<std::string> shards;
    if (weight_map_.empty()) {
        shards.push_back(single_shard_.empty()
                             ? "model.safetensors-00001-of-00001.safetensors"
                             : single_shard_);
    } else {
        std::map<std::string, bool> seen;
        for (const auto& kv : weight_map_) seen[kv.second] = true;
        shards.reserve(seen.size());
        for (const auto& kv : seen) shards.push_back(kv.first);
    }

    std::vector<std::string> names;
    for (const auto& shard : shards) {
        auto reader_result = open_shard(shard);
        if (!reader_result.ok()) return reader_result.status();
        auto list = reader_result.value()->list_tensors();
        if (!list.ok()) return list.status();
        for (auto& n : list.value()) names.push_back(std::move(n));
    }
    return names;
}

bool is_quantized_model_dir(const std::string& model_dir) {
    const fs::path dir(model_dir);
    if (fs::exists(dir / quantization::manifest::kQuantizedMetadataFile)) {
        return true;
    }
    const fs::path config_path = dir / "config.json";
    if (fs::exists(config_path)) {
        std::ifstream cf(config_path, std::ios::binary);
        if (cf) {
            nlohmann::json config;
            try {
                cf >> config;
            } catch (const nlohmann::json::exception&) {
                return false;
            }
            if (config.is_object() && config.contains("shelf_quantization")) {
                return true;
            }
        }
    }
    return quantization::bundle::is_hf_quantized_model_dir(model_dir);
}

Status validate_quantized_model(const QuantizedModelReader& reader) {
    using quantization::manifest::QuantizedManifest;
    using quantization::manifest::validate_quantized_manifest_contract;

    const QuantizedManifest& manifest = reader.manifest();

    Status contract = validate_quantized_manifest_contract(manifest);
    if (!contract.ok()) {
        return contract;
    }

    for (const auto& kv : manifest.aliases) {
        auto target = reader.resolve_alias(kv.first);
        if (!target.ok()) {
            return target.status();
        }
        if (manifest.tensors.find(target.value()) == manifest.tensors.end()) {
            return Status::invalid_argument(
                ("quantized manifest alias target missing: " + target.value()).c_str(),
                __FILE__, __LINE__);
        }
    }

    return Status::make_ok();
}

Result<Tensor> load_bf16_tensor(
    const SafetensorsCollection& collection,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    auto spec_result = collection.tensor_spec(name);
    if (!spec_result.ok()) return spec_result.status();
    const auto& spec = spec_result.value();

    if (spec.dtype != io::SType::BF16 && spec.dtype != io::SType::F32) {
        return Status::invalid_argument(
            ("bf16 vector payload must be BF16 or F32: " + name + " is " +
             io::stype_name(spec.dtype)).c_str(),
            __FILE__, __LINE__);
    }

    const TensorPartitionDesc* partition = nullptr;
    if (options.partition_plan != nullptr) {
        auto it = options.partition_plan->tensors.find(name);
        if (it != options.partition_plan->tensors.end()) {
            partition = &it->second;
        }
    }

    if (partition == nullptr) {
        const auto shape = spec.shape;
        const auto strides = contiguous_strides(shape);
        std::size_t n = 1;
        for (auto d : shape) n *= d;
        Tensor t = alloc_tensor(shape, strides, arena);
        if (t.ndim() == 0) {
            return Status::insufficient_memory(
                ("tensor allocation failed: " + name).c_str(), __FILE__, __LINE__);
        }
        Status st = (spec.dtype == io::SType::F32)
            ? upload_tensor_f32_to_bf16(collection, name, t.data<void>(), n, stream)
            : upload_tensor_direct(collection, name, t.data<void>(), stream);
        if (!st.ok()) {
            return Status::invalid_state(
                ("tensor upload failed: " + name).c_str(), __FILE__, __LINE__);
        }
        return t;
    }

    Status valid = validate_tensor_partition(*partition);
    if (!valid.ok()) return valid;
    if (partition->global_shape.size() != spec.shape.size()) {
        return Status::invalid_argument(
            ("partitioned tensor rank mismatch: " + name).c_str(), __FILE__, __LINE__);
    }
    for (std::size_t d = 0; d < spec.shape.size(); ++d) {
        if (static_cast<std::size_t>(partition->global_shape[d]) != spec.shape[d]) {
            return Status::invalid_argument(
                ("partitioned tensor shape mismatch: " + name).c_str(), __FILE__, __LINE__);
        }
    }
    auto local_result = tensor_partition_local_shape(*partition);
    if (!local_result.ok()) return local_result.status();
    std::vector<std::size_t> local_shape;
    local_shape.reserve(local_result.value().size());
    for (int64_t d : local_result.value()) local_shape.push_back(static_cast<std::size_t>(d));
    const auto strides = contiguous_strides(local_shape);

    std::size_t bytes = 0;
    auto data_result = collection.tensor_data(name, bytes);
    if (!data_result.ok()) return data_result.status();
    const void* src = data_result.value();

    const std::size_t elem_bytes =
        (spec.dtype == io::SType::F32) ? sizeof(float) : sizeof(bf16_t);
    std::size_t global_elems = 1;
    for (auto d : spec.shape) global_elems *= d;
    if (bytes != global_elems * elem_bytes) {
        return Status::invalid_state(
            ("partitioned tensor payload size mismatch: " + name).c_str(), __FILE__, __LINE__);
    }

    const std::size_t axis = static_cast<std::size_t>(partition->axis);
    std::size_t outer_elems = 1;
    for (std::size_t d = 0; d < axis; ++d) outer_elems *= spec.shape[d];
    const std::size_t axis_global = spec.shape[axis];
    const std::size_t axis_local = local_shape[axis];
    std::size_t inner_elems = 1;
    for (std::size_t d = axis + 1; d < spec.shape.size(); ++d) inner_elems *= spec.shape[d];

    Tensor t = alloc_tensor(local_shape, strides, arena);
    if (t.ndim() == 0) {
        return Status::insufficient_memory(
            ("partitioned tensor allocation failed: " + name).c_str(), __FILE__, __LINE__);
    }

    if (spec.dtype == io::SType::F32) {
        std::vector<bf16_t> converted(outer_elems * axis_local * inner_elems);
        const float* src_f = static_cast<const float*>(src);
        for (std::size_t o = 0; o < outer_elems; ++o) {
            std::size_t dst_pos = 0;
            for (const TensorPartitionRange& range : partition->ranges) {
                const float* s =
                    src_f + (o * axis_global + static_cast<std::size_t>(range.global_offset)) * inner_elems;
                bf16_t* d = converted.data() + (o * axis_local + dst_pos) * inner_elems;
                const std::size_t count = static_cast<std::size_t>(range.extent) * inner_elems;
                for (std::size_t i = 0; i < count; ++i) d[i].data = f32_to_bf16_rne(s[i]);
                dst_pos += static_cast<std::size_t>(range.extent);
            }
        }
        Status st = gpu::staged_upload_h2d(
            t.data<void>(), converted.data(), converted.size() * sizeof(bf16_t), stream);
        if (!st.ok()) return st;
        return t;
    }

    auto* dst = static_cast<char*>(t.data<void>());
    const auto* src_base = static_cast<const char*>(src);
    const std::size_t inner_bytes = inner_elems * sizeof(bf16_t);
    std::size_t dst_pos = 0;
    if (outer_elems == 1) {
        for (const TensorPartitionRange& range : partition->ranges) {
            const char* slice_src = src_base + range.global_offset * inner_bytes;
            const std::size_t copy_bytes = range.extent * inner_bytes;
            Status st = gpu::staged_upload_h2d(
                dst + dst_pos * inner_bytes, slice_src, copy_bytes, stream);
            if (!st.ok()) return st;
            dst_pos += static_cast<std::size_t>(range.extent);
        }
    } else {
        const std::size_t dst_pitch = axis_local * inner_bytes;
        const std::size_t src_pitch = axis_global * inner_bytes;
        for (const TensorPartitionRange& range : partition->ranges) {
            const char* slice_src = src_base + range.global_offset * inner_bytes;
            Status st = gpu::staged_upload_h2d_2d(
                dst + dst_pos * inner_bytes, dst_pitch, slice_src, src_pitch,
                range.extent * inner_bytes, outer_elems, stream);
            if (!st.ok()) return st;
            dst_pos += static_cast<std::size_t>(range.extent);
        }
    }
    return t;
}

Result<Tensor> load_bf16_or_f32_tensor(
    const SafetensorsCollection& collection,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream)
{
    auto spec_result = collection.tensor_spec(name);
    if (!spec_result.ok()) return spec_result.status();
    const auto& spec = spec_result.value();
    const auto shape = spec.shape;
    const auto strides = contiguous_strides(shape);

    if (spec.dtype != io::SType::BF16 && spec.dtype != io::SType::F32) {
        return Status::invalid_argument(
            ("norm payload must be BF16 or F32: " + name + " is " +
             io::stype_name(spec.dtype)).c_str(),
            __FILE__, __LINE__);
    }
    Tensor t = spec.dtype == io::SType::BF16 ? alloc_tensor(shape, strides, arena)
                                             : alloc_tensor_f32(shape, strides, arena);
    if (t.ndim() == 0) {
        return Status::insufficient_memory(
            ("tensor allocation failed: " + name).c_str(), __FILE__, __LINE__);
    }
    Status st = upload_tensor_direct(collection, name, t.data<void>(), stream);
    if (!st.ok()) {
        return Status::invalid_state(
            ("tensor upload failed: " + name).c_str(), __FILE__, __LINE__);
    }
    return t;
}

Result<MatrixWeight> load_bf16_matrix(
    const SafetensorsCollection& collection,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    if (options.partition_plan == nullptr) {
        return load_bf16_matrix_raw(collection, name, arena, stream, options.pinned_host);
    }
    auto it = options.partition_plan->tensors.find(name);
    if (it == options.partition_plan->tensors.end()) {
        return load_bf16_matrix_raw(collection, name, arena, stream, options.pinned_host);
    }
    const shelf::weights::TensorPartitionDesc& partition = it->second;
    Status valid = validate_tensor_partition(partition);
    if (!valid.ok()) return valid;
    auto spec_result = collection.tensor_spec(name);
    if (!spec_result.ok()) return spec_result.status();
    const io::StTensorSpec& spec = spec_result.value();
    if (spec.shape.size() != 2) {
        return Status::invalid_argument(
            ("partitioned matrix weight must be 2D: " + name).c_str(), __FILE__, __LINE__);
    }
    if (spec.dtype != io::SType::BF16 && spec.dtype != io::SType::F32) {
        return Status::invalid_argument(
            ("bf16 matrix payload must be BF16 or F32: " + name + " is " +
             io::stype_name(spec.dtype)).c_str(),
            __FILE__, __LINE__);
    }
    if (partition.global_shape.size() != 2 ||
        static_cast<std::size_t>(partition.global_shape[0]) != spec.shape[0] ||
        static_cast<std::size_t>(partition.global_shape[1]) != spec.shape[1]) {
        return Status::invalid_argument(
            ("partitioned matrix shape mismatch: " + name).c_str(), __FILE__, __LINE__);
    }
    if (partition.axis != 0 && partition.axis != 1) {
        return Status::unsupported("partition axis for raw bf16 matrix must be 0 or 1",
                                   __FILE__, __LINE__);
    }
    auto local_result = shelf::weights::tensor_partition_local_shape(partition);
    if (!local_result.ok()) return local_result.status();
    const std::vector<int64_t>& local = local_result.value();
    const std::size_t local_rows = static_cast<std::size_t>(local[0]);
    const std::size_t local_cols = static_cast<std::size_t>(local[1]);

    std::size_t bytes = 0;
    auto data_result = collection.tensor_data(name, bytes);
    if (!data_result.ok()) return data_result.status();
    const void* src = data_result.value();

    const std::size_t rows = spec.shape[0];
    const std::size_t cols = spec.shape[1];
    constexpr std::size_t kElem = sizeof(bf16_t);
    const std::size_t src_elem_bytes = (spec.dtype == io::SType::F32) ? sizeof(float) : kElem;
    if (bytes != rows * cols * src_elem_bytes) {
        return Status::invalid_state(
            ("partitioned matrix payload size mismatch: " + name).c_str(), __FILE__,
            __LINE__);
    }

    auto copy_partition_to_host = [&](bf16_t* dst_bf16) {
        if (spec.dtype == io::SType::F32) {
            const float* src_f = static_cast<const float*>(src);
            if (partition.axis == 0) {
                std::size_t dst_row = 0;
                for (const TensorPartitionRange& range : partition.ranges) {
                    const float* s = src_f + static_cast<std::size_t>(range.global_offset) * cols;
                    bf16_t* d = dst_bf16 + dst_row * cols;
                    const std::size_t count = static_cast<std::size_t>(range.extent) * cols;
                    for (std::size_t i = 0; i < count; ++i) d[i].data = f32_to_bf16_rne(s[i]);
                    dst_row += static_cast<std::size_t>(range.extent);
                }
            } else {
                for (std::size_t r = 0; r < rows; ++r) {
                    const float* src_row = src_f + r * cols;
                    bf16_t* dst_row = dst_bf16 + r * local_cols;
                    std::size_t dst_col = 0;
                    for (const TensorPartitionRange& range : partition.ranges) {
                        const float* s = src_row + static_cast<std::size_t>(range.global_offset);
                        const std::size_t count = static_cast<std::size_t>(range.extent);
                        for (std::size_t i = 0; i < count; ++i) {
                            dst_row[dst_col + i].data = f32_to_bf16_rne(s[i]);
                        }
                        dst_col += count;
                    }
                }
            }
            return;
        }
        const auto* src_base = static_cast<const char*>(src);
        auto* dst_base = reinterpret_cast<char*>(dst_bf16);
        if (partition.axis == 0) {
            std::size_t dst_row = 0;
            for (const TensorPartitionRange& range : partition.ranges) {
                const char* row_src = src_base + range.global_offset * cols * kElem;
                const std::size_t copy_bytes = range.extent * cols * kElem;
                std::memcpy(dst_base + dst_row * cols * kElem, row_src, copy_bytes);
                dst_row += static_cast<std::size_t>(range.extent);
            }
        } else {
            for (std::size_t r = 0; r < rows; ++r) {
                const char* src_row = src_base + r * cols * kElem;
                char* dst_row = dst_base + r * local_cols * kElem;
                std::size_t dst_col = 0;
                for (const TensorPartitionRange& range : partition.ranges) {
                    const std::size_t copy_bytes = range.extent * kElem;
                    std::memcpy(dst_row + dst_col * kElem,
                                src_row + range.global_offset * kElem, copy_bytes);
                    dst_col += static_cast<std::size_t>(range.extent);
                }
            }
        }
    };

    MatrixWeight w;
    w.encoding = MatrixEncoding::Bf16;
    w.rows = static_cast<uint32_t>(local_rows);
    w.cols = static_cast<uint32_t>(local_cols);
    w.k_padded = w.cols;
    w.partition = partition;

    if (options.pinned_host != nullptr) {
        const std::size_t want_bytes = local_rows * local_cols * kElem;
        void* host = nullptr;
        Status st = options.pinned_host->allocate(want_bytes, &host);
        if (!st.ok()) return st;
        copy_partition_to_host(static_cast<bf16_t*>(host));
        w.host_resident = true;
        w.host_payload = host;
        apply_default_compute_spec(w);
        return w;
    }

    std::vector<std::size_t> strides = {local_cols, 1};
    w.bf16 = alloc_tensor({local_rows, local_cols}, strides, arena);
    if (w.bf16.ndim() == 0) {
        return Status::insufficient_memory(
            ("partitioned matrix allocation failed: " + name).c_str(), __FILE__, __LINE__);
    }

    if (spec.dtype == io::SType::F32) {
        std::vector<bf16_t> converted(local_rows * local_cols);
        copy_partition_to_host(converted.data());
        Status st = gpu::staged_upload_h2d(
            w.bf16.data<void>(), converted.data(), converted.size() * kElem, stream);
        if (!st.ok()) return st;
        apply_default_compute_spec(w);
        return w;
    }

    auto* dst = static_cast<char*>(w.bf16.data<void>());
    const auto* src_base = static_cast<const char*>(src);
    if (partition.axis == 0) {
        std::size_t dst_row = 0;
        for (const shelf::weights::TensorPartitionRange& range : partition.ranges) {
            const char* row_src = src_base + range.global_offset * cols * kElem;
            const std::size_t copy_bytes = range.extent * cols * kElem;
            Status st = gpu::staged_upload_h2d(
                dst + dst_row * cols * kElem, row_src, copy_bytes, stream);
            if (!st.ok()) return st;
            dst_row += static_cast<std::size_t>(range.extent);
        }
    } else {
        std::size_t dst_col = 0;
        const std::size_t dst_pitch = local_cols * kElem;
        for (const shelf::weights::TensorPartitionRange& range : partition.ranges) {
            const char* col_src = src_base + range.global_offset * kElem;
            Status st = gpu::staged_upload_h2d_2d(
                dst + dst_col * kElem, dst_pitch, col_src, cols * kElem,
                range.extent * kElem, rows, stream);
            if (!st.ok()) return st;
            dst_col += static_cast<std::size_t>(range.extent);
        }
    }
    apply_default_compute_spec(w);
    return w;
}

Result<MatrixWeight> load_exl3_expert_plane(
    const QuantizedModelReader& reader, const std::vector<std::string>& names, uint32_t rows,
    uint32_t cols, gpu::GpuArena& arena, hipStream_t stream) {
    using quantization::exl3::RateBlock;
    if (names.empty() || names.size() > UINT32_MAX || !rows || !cols || rows % 128u || cols % 128u)
        return Status::invalid_argument("invalid EXL3 expert dimensions", __FILE__, __LINE__);
    const size_t experts = names.size();
    const size_t tiles = size_t(cols / 16u) * (rows / 16u);
    if (tiles > SIZE_MAX / 256u || experts > SIZE_MAX / (2ull * std::max(rows, cols)))
        return Status::overflow("EXL3 expert dimensions", __FILE__, __LINE__);
    std::vector<QuantizedTensorView> views;
    views.reserve(experts);
    std::vector<RateBlock> table(experts + 1u);
    bool mixed = false;
    for (size_t e = 0; e < experts; ++e) {
        auto resolved = reader.resolve(names[e]);
        if (!resolved.ok()) return resolved.status();
        views.push_back(resolved.release());
        const auto& v = views.back();
        const uint32_t rate = 2u * v.exl3_ka + v.exl3_half;
        if (v.encoding != QuantizedEncoding::Exl3 || !v.row_blocks.empty() ||
            v.logical_shape.size() != 2 || v.logical_shape[0] != rows || v.logical_shape[1] != cols ||
            v.k_padded != cols || v.exl3_ka > 8u || !quantization::exl3::exl3_valid_rate_x2(rate) ||
            !v.codes.data || v.codes.size != tiles * 16u * rate ||
            !v.suh.data || v.suh.size != 2ull * cols || !v.svh.data || v.svh.size != 2ull * rows ||
            !v.marker.data || v.marker.size != 4u)
            return Status::invalid_argument(("invalid EXL3 expert: " + names[e]).c_str(), __FILE__, __LINE__);
        uint32_t multiplier;
        std::memcpy(&multiplier, v.marker.data, 4u);
        if (multiplier != quantization::exl3::kExl3Mul24Multiplier)
            return Status::unsupported(("EXL3 expert codebook is not mul24: " + names[e]).c_str(), __FILE__, __LINE__);
        table[e].rate_x2 = rate;
        mixed |= rate != table[0].rate_x2;
        if (table[e].word_offset > SIZE_MAX / 4u - v.codes.size / 4u)
            return Status::overflow("EXL3 expert payload size", __FILE__, __LINE__);
        table[e+1].word_offset = table[e].word_offset + v.codes.size / 4u;
    }

    MatrixWeight w;
    w.encoding = MatrixEncoding::Exl3;
    w.experts = static_cast<uint32_t>(experts);
    w.rows = rows;
    w.cols = w.k_padded = cols;
    w.exl3_suh_batch_stride_bytes = 2ull * cols;
    w.exl3_svh_batch_stride_bytes = 2ull * rows;
    w.exl3_marker_batch_stride_bytes = 4u;
    const size_t bytes = table.back().word_offset * 4u;
    if (mixed) {
        w.codes = alloc_bytes(bytes, {bytes}, {1u}, arena);
        const size_t meta = table.size() * sizeof(RateBlock);
        w.exl3_rate_blocks = alloc_bytes(meta, {meta}, {1u}, arena);
        if (!w.exl3_rate_blocks.ndim())
            return Status::insufficient_memory("EXL3 expert rate table", __FILE__, __LINE__);
        auto st = copy_to_device_blocking(w.exl3_rate_blocks.data<void>(), table.data(), meta, stream);
        if (!st.ok()) return st;
    } else {
        w.exl3_ka = views[0].exl3_ka;
        w.exl3_half = views[0].exl3_half;
        const auto stride = views[0].codes.size;
        w.codes_batch_stride_bytes = stride;
        const uint64_t row_bytes = uint64_t(rows) * table[0].rate_x2;
        if (row_bytes > UINT32_MAX) return Status::overflow("EXL3 expert row stride", __FILE__, __LINE__);
        w.codes_row_stride_bytes = static_cast<uint32_t>(row_bytes);
        w.codes = alloc_bytes(bytes, {experts, stride}, {stride, 1u}, arena);
    }
    w.exl3_suh = alloc_tensor({experts, cols}, {cols, 1u}, arena);
    w.exl3_svh = alloc_tensor({experts, rows}, {rows, 1u}, arena);
    w.exl3_marker = alloc_bytes(experts * 4u, {experts, 4u}, {4u, 1u}, arena);
    if (!w.codes.ndim() || !w.exl3_suh.ndim() || !w.exl3_svh.ndim() || !w.exl3_marker.ndim())
        return Status::insufficient_memory("EXL3 expert plane", __FILE__, __LINE__);
    gpu::ScopedStagedH2DUploader upload_scope;
    for (size_t e = 0; e < experts; ++e) {
        const auto& v = views[e];
        auto st = copy_to_device(w.codes.data<uint32_t>() + table[e].word_offset, v.codes.data, v.codes.size, stream);
        if (!st.ok()) return st;
        st = copy_to_device(w.exl3_suh.data<uint16_t>() + e * cols, v.suh.data, v.suh.size, stream);
        if (!st.ok()) return st;
        st = copy_to_device(w.exl3_svh.data<uint16_t>() + e * rows, v.svh.data, v.svh.size, stream);
        if (!st.ok()) return st;
        st = copy_to_device(w.exl3_marker.data<uint32_t>() + e, v.marker.data, v.marker.size, stream);
        if (!st.ok()) return st;
    }
    Status scope_st = upload_scope.shutdown();
    if (!scope_st.ok()) return scope_st;
    apply_default_compute_spec(w);
    return w;
}

Result<MatrixWeight> load_quantized_matrix(
    const QuantizedModelReader& reader,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    return load_quantized_matrix_impl(reader, name, arena, stream, options);
}

Result<gpu::Tensor> load_quantized_small(
    const QuantizedModelReader& reader,
    const std::string& name,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    auto view_result = reader.resolve(name);
    if (!view_result.ok()) return view_result.status();

    OwnedCanonicalTensor partitioned_payload;
    QuantizedTensorView partitioned_view;
    const QuantizedTensorView* resolved = &view_result.value();
    if (options.partition_plan != nullptr) {
        auto it = options.partition_plan->tensors.find(resolved->name);
        if (it != options.partition_plan->tensors.end()) {
            Status partition_status = materialize_rank_local_canonical(
                it->second, *resolved, partitioned_payload, partitioned_view);
            if (!partition_status.ok()) return partition_status;
            resolved = &partitioned_view;
        }
    }
    const QuantizedTensorView& v = *resolved;

    if (v.encoding != QuantizedEncoding::Bf16) {
        return Status::invalid_argument(
            ("non-matrix tensor must be bf16: " + name).c_str(), __FILE__, __LINE__);
    }
    if (v.codes.data != nullptr || v.metadata1.data != nullptr) {
        return Status::invalid_argument(
            ("non-matrix tensor must not carry codes/scales: " + name).c_str(), __FILE__, __LINE__);
    }
    if (v.logical_shape.size() < 1 || v.logical_shape.size() > 3) {
        return Status::invalid_argument(
            ("non-matrix tensor ndim unsupported: " + name).c_str(), __FILE__, __LINE__);
    }

    std::size_t n = 1;
    for (auto d : v.logical_shape) {
        if (d <= 0) {
            return Status::invalid_argument(
                ("non-matrix tensor shape invalid: " + name).c_str(), __FILE__, __LINE__);
        }
        n *= static_cast<std::size_t>(d);
    }
    auto st = expect_bytes(name + " data", v.data, n * 2);
    if (!st.ok()) return st;

    std::vector<std::size_t> shape;
    shape.reserve(v.logical_shape.size());
    for (auto d : v.logical_shape) shape.push_back(static_cast<std::size_t>(d));
    std::vector<std::size_t> strides = contiguous_strides(shape);

    gpu::Tensor t = alloc_bytes16(n * 2, shape, strides, arena);
    if (t.ndim() == 0) {
        return Status::insufficient_memory(
            ("non-matrix tensor allocation failed: " + name).c_str(), __FILE__, __LINE__);
    }
    st = copy_to_device(t.data<void>(), v.data.data, v.data.size, stream);
    if (!st.ok()) return st;
    return t;
}

namespace {

Result<const std::uint8_t*> slice_payload_pointer(
    const SafetensorsCollection& collection,
    const std::string& name,
    const io::StAxisSpan& span)
{
    std::size_t total_bytes = 0;
    auto data_result = collection.tensor_data(name, total_bytes);
    if (!data_result.ok()) return data_result.status();
    auto base_result = collection.tensor_span(name);
    if (!base_result.ok()) return base_result.status();
    const std::uint64_t base_offset = base_result.value().absolute_offset;
    const std::uint64_t total = static_cast<std::uint64_t>(total_bytes);
    if (span.absolute_offset < base_offset || span.byte_length > total ||
        span.absolute_offset - base_offset > total - span.byte_length) {
        return Status::invalid_argument(
            ("axis slice payload out of range: " + name).c_str(), __FILE__, __LINE__);
    }
    return static_cast<const std::uint8_t*>(data_result.value()) +
           (span.absolute_offset - base_offset);
}

}

Result<MatrixWeight> load_bf16_matrix_axis_slice(
    const SafetensorsCollection& collection,
    const std::string& name,
    std::uint64_t unit_begin,
    std::uint64_t unit_count,
    gpu::GpuArena& arena,
    hipStream_t stream)
{
    auto spec_result = collection.tensor_spec(name);
    if (!spec_result.ok()) return spec_result.status();
    const io::StTensorSpec& spec = spec_result.value();
    if (spec.dtype != io::SType::BF16 || spec.shape.size() != 3) {
        return Status::invalid_argument(
            ("bf16 axis slice requires a rank-3 BF16 tensor: " + name).c_str(),
            __FILE__, __LINE__);
    }
    const std::uint64_t experts = spec.shape[0];
    if (unit_count == 0 || unit_begin >= experts || unit_count > experts - unit_begin) {
        return Status::invalid_argument(
            ("bf16 axis slice range out of bounds: " + name).c_str(), __FILE__, __LINE__);
    }
    const std::uint64_t rows = unit_count * spec.shape[1];
    const std::uint64_t cols = spec.shape[2];
    if (rows > UINT32_MAX || cols > UINT32_MAX) {
        return Status::invalid_argument(
            ("bf16 axis slice geometry too large: " + name).c_str(), __FILE__, __LINE__);
    }

    auto span_result = collection.axis_span(name, unit_begin, unit_count);
    if (!span_result.ok()) return span_result.status();
    const io::StAxisSpan& span = span_result.value();
    if (span.unit_bytes != spec.shape[1] * cols * sizeof(std::uint16_t) ||
        span.byte_length != rows * cols * sizeof(std::uint16_t)) {
        return Status::invalid_argument(
            ("bf16 axis slice byte count mismatch: " + name).c_str(), __FILE__, __LINE__);
    }
    auto src_result = slice_payload_pointer(collection, name, span);
    if (!src_result.ok()) return src_result.status();

    MatrixWeight w;
    w.encoding = MatrixEncoding::Bf16;
    w.rows = static_cast<uint32_t>(rows);
    w.cols = static_cast<uint32_t>(cols);
    w.k_padded = static_cast<uint32_t>(cols);
    std::vector<std::size_t> shape = {
        static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)};
    std::vector<std::size_t> strides = {static_cast<std::size_t>(cols), 1};
    w.bf16 = alloc_tensor(shape, strides, arena);
    if (w.bf16.ndim() == 0) {
        return Status::insufficient_memory(
            ("bf16 axis slice allocation failed: " + name).c_str(), __FILE__, __LINE__);
    }
    Status st = copy_to_device(w.bf16.data<void>(), src_result.value(),
                              static_cast<std::size_t>(span.byte_length), stream);
    if (!st.ok()) return st;
    apply_default_compute_spec(w);
    return w;
}

Result<MatrixWeight> load_fp8_matrix_axis_slice(
    const SafetensorsCollection& collection,
    const std::string& codes_name,
    const std::string& scale_name,
    std::uint64_t unit_begin,
    std::uint64_t unit_count,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const WeightLoadOptions& options)
{
    auto codes_spec_result = collection.tensor_spec(codes_name);
    if (!codes_spec_result.ok()) return codes_spec_result.status();
    const io::StTensorSpec& codes_spec = codes_spec_result.value();
    if ((codes_spec.dtype != io::SType::F8_E4M3 && codes_spec.dtype != io::SType::U8) ||
        codes_spec.shape.size() != 3) {
        return Status::invalid_argument(
            ("fp8 axis slice requires a rank-3 F8_E4M3 codes tensor: " + codes_name).c_str(),
            __FILE__, __LINE__);
    }
    const std::uint64_t experts = codes_spec.shape[0];
    const std::uint64_t n = codes_spec.shape[1];
    const std::uint64_t k = codes_spec.shape[2];
    if (n == 0 || k == 0 || (k % quantization::kFp8ScaleBlockK) != 0u) {
        return Status::invalid_argument(
            ("fp8 axis slice K is not a multiple of 128: " + codes_name).c_str(),
            __FILE__, __LINE__);
    }
    if (unit_count == 0 || unit_begin >= experts || unit_count > experts - unit_begin) {
        return Status::invalid_argument(
            ("fp8 axis slice range out of bounds: " + codes_name).c_str(),
            __FILE__, __LINE__);
    }

    auto scale_spec_result = collection.tensor_spec(scale_name);
    if (!scale_spec_result.ok()) return scale_spec_result.status();
    const io::StTensorSpec& scale_spec = scale_spec_result.value();
    const std::uint64_t scale_n =
        (n + quantization::kFp8ScaleBlockN - 1u) / quantization::kFp8ScaleBlockN;
    const std::uint64_t scale_k = k / quantization::kFp8ScaleBlockK;
    if (scale_spec.dtype != io::SType::BF16 || scale_spec.shape.size() != 3 ||
        scale_spec.shape[0] != experts || scale_spec.shape[1] != scale_n ||
        scale_spec.shape[2] != scale_k) {
        return Status::invalid_argument(
            ("fp8 axis slice scale grid mismatch: " + scale_name).c_str(),
            __FILE__, __LINE__);
    }

    auto codes_span_result = collection.axis_span(codes_name, unit_begin, unit_count);
    if (!codes_span_result.ok()) return codes_span_result.status();
    const io::StAxisSpan& codes_span = codes_span_result.value();
    if (codes_span.byte_length != unit_count * n * k) {
        return Status::invalid_argument(
            ("fp8 axis slice byte count mismatch: " + codes_name).c_str(),
            __FILE__, __LINE__);
    }
    auto scale_span_result = collection.axis_span(scale_name, unit_begin, unit_count);
    if (!scale_span_result.ok()) return scale_span_result.status();
    const io::StAxisSpan& scale_span = scale_span_result.value();
    if (scale_span.byte_length != unit_count * scale_n * scale_k * sizeof(std::uint16_t)) {
        return Status::invalid_argument(
            ("fp8 axis slice scale byte count mismatch: " + scale_name).c_str(),
            __FILE__, __LINE__);
    }

    auto codes_src = slice_payload_pointer(collection, codes_name, codes_span);
    if (!codes_src.ok()) return codes_src.status();
    auto scale_src = slice_payload_pointer(collection, scale_name, scale_span);
    if (!scale_src.ok()) return scale_src.status();

    const std::size_t scale_count = static_cast<std::size_t>(unit_count * scale_n * scale_k);
    std::vector<float> scale_staging(scale_count);
    const auto* scale_bf16 = reinterpret_cast<const std::uint16_t*>(scale_src.value());
    for (std::size_t i = 0; i < scale_count; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(scale_bf16[i]) << 16;
        std::memcpy(&scale_staging[i], &bits, sizeof(bits));
    }

    QuantizedTensorView v;
    v.name = codes_name;
    v.encoding = QuantizedEncoding::Fp8;
    v.logical_shape = {static_cast<int64_t>(unit_count * n), static_cast<int64_t>(k)};
    v.k_padded = static_cast<int64_t>(k);
    v.scale_block_n = quantization::kFp8ScaleBlockN;
    v.scale_block_k = quantization::kFp8ScaleBlockK;
    v.codes = quantization::bundle::ByteSpan{
        codes_src.value(), static_cast<std::size_t>(codes_span.byte_length)};
    v.metadata1 = quantization::bundle::ByteSpan{
        scale_staging.data(), scale_staging.size() * sizeof(float)};

    Result<MatrixWeight> loaded = load_quantized_view(v, arena, stream, options);
    if (!loaded.ok()) return loaded.status();
    if (!options.preshuffle) {
        const hipError_t synced = hipStreamSynchronize(stream);
        if (synced != hipSuccess) {
            return Status::hip_error("hipStreamSynchronize", hipGetErrorString(synced),
                                     __FILE__, __LINE__);
        }
    }
    return loaded;
}

}  // namespace shelf::weights
