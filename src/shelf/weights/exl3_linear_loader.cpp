#include <shelf/weights/exl3_linear_loader.h>

#include <shelf/quantization/exl3/exl3_int8.h>

#include <cstring>
#include <limits>

namespace shelf::weights {

namespace {

std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~static_cast<std::size_t>(255u);
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

template <typename T>
Result<T*> upload_staged_to_arena(
    gpu::GpuArena& arena,
    const void* src_bytes,
    std::size_t count,
    hipStream_t stream,
    std::vector<std::vector<uint8_t>>& host_staging) {
    const std::size_t bytes = count * sizeof(T);
    auto alloc = arena.allocate_aligned(bytes, 256u);
    if (!alloc.ok()) return alloc.status();
    std::vector<uint8_t> copy(bytes);
    if (bytes > 0u) {
        std::memcpy(copy.data(), src_bytes, bytes);
    }
    void* dev_ptr = alloc.value().data();
    const hipError_t herr =
        hipMemcpyAsync(dev_ptr, copy.data(), bytes, hipMemcpyHostToDevice, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("exl3 linear H2D", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    host_staging.push_back(std::move(copy));
    return static_cast<T*>(dev_ptr);
}

}  // namespace

Exl3LinearTensorNames make_exl3_linear_tensor_names(const std::string& prefix) {
    return Exl3LinearTensorNames{
        prefix + ".trellis",
        prefix + ".suh",
        prefix + ".svh",
        prefix + ".mul1",
    };
}

bool has_exl3_linear_prefix(
    const std::unordered_map<std::string, std::string>& key_to_path,
    const std::string& prefix) {
    const Exl3LinearTensorNames names = make_exl3_linear_tensor_names(prefix);
    return key_to_path.find(names.trellis) != key_to_path.end();
}

Result<Exl3LinearSpec> inspect_exl3_linear_from_reader(
    io::SafetensorsReader& trellis_reader,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    bool allow_in_padding,
    bool allow_out_padding) {
    const Exl3LinearTensorNames names = make_exl3_linear_tensor_names(prefix);
    auto spec = trellis_reader.tensor_spec(names.trellis);
    if (!spec.ok()) return spec.status();
    if (spec.value().shape.size() != 3u) {
        return Status::invalid_argument(
            ("exl3 trellis must be 3D: " + names.trellis).c_str(), __FILE__, __LINE__);
    }
    const uint64_t kt = spec.value().shape[0];
    const uint64_t nt = spec.value().shape[1];
    const uint64_t words_per_tile = spec.value().shape[2];
    if (kt == 0u || nt == 0u || words_per_tile == 0u || (words_per_tile % 16u) != 0u) {
        return Status::unsupported(
            ("exl3 trellis rate unsupported: " + names.trellis).c_str(), __FILE__, __LINE__);
    }
    const uint64_t bits64 = words_per_tile / 16u;
    if (bits64 != 4u && bits64 != 5u && bits64 != 6u) {
        return Status::unsupported(
            ("exl3 trellis bits unsupported (expected 4/5/6): " + names.trellis).c_str(),
            __FILE__, __LINE__);
    }
    uint64_t in_pad64 = 0u;
    uint64_t out_pad64 = 0u;
    if (!checked_mul_u64(kt, 16u, in_pad64) || !checked_mul_u64(nt, 16u, out_pad64) ||
        in_pad64 > std::numeric_limits<uint32_t>::max() ||
        out_pad64 > std::numeric_limits<uint32_t>::max()) {
        return Status::invalid_argument(
            ("exl3 trellis dimensions overflow: " + names.trellis).c_str(), __FILE__, __LINE__);
    }
    const uint32_t in_padded = static_cast<uint32_t>(in_pad64);
    const uint32_t out_padded = static_cast<uint32_t>(out_pad64);
    if (in_padded < in_features || out_padded < out_features ||
        (in_padded % 128u) != 0u || (out_padded % 128u) != 0u) {
        return Status::invalid_argument(
            ("exl3 trellis shape invalid: " + names.trellis).c_str(), __FILE__, __LINE__);
    }
    if (!allow_in_padding && in_padded != in_features) {
        return Status::unsupported(
            ("exl3 trellis input stride padding mismatch: " + names.trellis).c_str(),
            __FILE__, __LINE__);
    }
    if (!allow_out_padding && out_padded != out_features) {
        return Status::unsupported(
            ("exl3 trellis output stride padding mismatch: " + names.trellis).c_str(),
            __FILE__, __LINE__);
    }
    uint64_t elems = 0u;
    uint64_t tbytes = 0u;
    if (!checked_mul_u64(kt, nt, elems) ||
        !checked_mul_u64(elems, words_per_tile, elems) ||
        !checked_mul_u64(elems, 2u, tbytes)) {
        return Status::invalid_argument(
            ("exl3 trellis byte size overflow: " + names.trellis).c_str(), __FILE__, __LINE__);
    }
    Exl3LinearSpec out{};
    out.in_padded = in_padded;
    out.out_padded = out_padded;
    out.bits = static_cast<uint32_t>(bits64);
    out.arena_bytes = align_up_256(static_cast<std::size_t>(tbytes)) +
                      align_up_256(static_cast<std::size_t>(in_padded) * 2u) +
                      align_up_256(static_cast<std::size_t>(out_padded) * 2u);
    return out;
}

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
    std::vector<std::vector<uint8_t>>& host_staging) {
    auto spec_res = inspect_exl3_linear_from_reader(
        trellis_reader, prefix, out_features, in_features, allow_in_padding, allow_out_padding);
    if (!spec_res.ok()) return spec_res.status();
    const Exl3LinearSpec& lspec = spec_res.value();
    const Exl3LinearTensorNames names = make_exl3_linear_tensor_names(prefix);

    if (mul1_reader != nullptr) {
        std::size_t mbytes = 0u;
        auto mdata = mul1_reader->tensor_data(names.mul1, mbytes);
        if (!mdata.ok()) return mdata.status();
        if (mbytes != 4u) {
            return Status::invalid_argument(
                ("invalid mul1 size: " + names.mul1).c_str(), __FILE__, __LINE__);
        }
        uint32_t mul1_val = 0u;
        std::memcpy(&mul1_val, mdata.value(), 4u);
        if (mul1_val != quantization::exl3::kExl3Mul24Multiplier) {
            return Status::unsupported(
                ("exl3 mul1 mismatch: " + names.mul1).c_str(), __FILE__, __LINE__);
        }
    }

    const uint64_t kt = static_cast<uint64_t>(lspec.in_padded) / 16u;
    const uint64_t nt = static_cast<uint64_t>(lspec.out_padded) / 16u;
    const uint64_t words_per_tile = static_cast<uint64_t>(lspec.bits) * 16u;
    const std::size_t expected_tbytes = static_cast<std::size_t>(kt * nt * words_per_tile * 2u);

    std::size_t tbytes = 0u;
    auto tdata = trellis_reader.tensor_data(names.trellis, tbytes);
    if (!tdata.ok()) return tdata.status();
    if (tbytes != expected_tbytes) {
        return Status::invalid_argument(
            ("exl3 trellis byte size mismatch: " + names.trellis).c_str(), __FILE__, __LINE__);
    }

    std::vector<uint8_t> repacked_bytes(tbytes);
    if (!quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
            static_cast<const uint16_t*>(tdata.value()), kt, nt, 2u * lspec.bits,
            reinterpret_cast<uint16_t*>(repacked_bytes.data()), repack_threads)) {
        return Status::invalid_argument(
            ("exl3 trellis repack failed: " + names.trellis).c_str(), __FILE__, __LINE__);
    }

    auto trellis_alloc = arena.allocate_aligned(tbytes, 256u);
    if (!trellis_alloc.ok()) return trellis_alloc.status();
    void* trellis_dev = trellis_alloc.value().data();
    const hipError_t terr = hipMemcpyAsync(
        trellis_dev, repacked_bytes.data(), tbytes, hipMemcpyHostToDevice, stream);
    if (terr != hipSuccess) {
        return Status::hip_error("exl3 trellis H2D", hipGetErrorString(terr), __FILE__, __LINE__);
    }
    host_staging.push_back(std::move(repacked_bytes));

    std::size_t suh_bytes = 0u;
    auto suh_data = suh_reader.tensor_data(names.suh, suh_bytes);
    if (!suh_data.ok()) return suh_data.status();
    if (suh_bytes != static_cast<std::size_t>(lspec.in_padded) * 2u) {
        return Status::invalid_argument(
            ("exl3 suh size mismatch: " + names.suh).c_str(), __FILE__, __LINE__);
    }
    auto dev_suh = upload_staged_to_arena<uint16_t>(
        arena, suh_data.value(), lspec.in_padded, stream, host_staging);
    if (!dev_suh.ok()) return dev_suh.status();

    std::size_t svh_bytes = 0u;
    auto svh_data = svh_reader.tensor_data(names.svh, svh_bytes);
    if (!svh_data.ok()) return svh_data.status();
    if (svh_bytes != static_cast<std::size_t>(lspec.out_padded) * 2u) {
        return Status::invalid_argument(
            ("exl3 svh size mismatch: " + names.svh).c_str(), __FILE__, __LINE__);
    }
    auto dev_svh = upload_staged_to_arena<uint16_t>(
        arena, svh_data.value(), lspec.out_padded, stream, host_staging);
    if (!dev_svh.ok()) return dev_svh.status();

    Exl3LinearUploadResult result{};
    result.trellis = static_cast<uint16_t*>(trellis_dev);
    result.suh = dev_suh.value();
    result.svh = dev_svh.value();
    result.bits = lspec.bits;
    result.in_padded = lspec.in_padded;
    result.out_padded = lspec.out_padded;
    return result;
}

}  // namespace shelf::weights
