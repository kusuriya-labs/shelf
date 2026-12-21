#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/io/safetensors_writer.h>
#include <shelf/kernels/arch/ple/ple_gather.h>
#include <shelf/models/common/qwen_backbone/ple/input.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/quantization/ngram/ngram.h>
#include "support/temp_dir.h"

#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
namespace nq = shelf::quantization::ngram;

namespace {
enum class MappingFailure { None, Register, GetPointer, Descriptor, TableMalloc, Advice, SharedRegister };
MappingFailure mapping_failure = MappingFailure::None;
int registrations = 0;
int pinned_table_allocs = 0;
int live_allocs = 0;
int large_attempts = 0;
int shared_registrations = 0;
int smaps_thp_violations = 0;
int huge_eligible_registrations = 0;

void verify_vma_nohugepage(const void* host, std::size_t bytes) {
    const auto addr = reinterpret_cast<std::uintptr_t>(host);
    std::ifstream smaps("/proc/self/smaps");
    std::string line;
    bool in_vma = false;
    bool is_private_anon = false;
    bool found_flags = false;
    while (std::getline(smaps, line)) {
        const std::size_t dash = line.find('-');
        const std::size_t space = line.find(' ');
        const std::size_t colon = line.find(':');
        if (dash != std::string::npos && space != std::string::npos && dash < space &&
            (colon == std::string::npos || colon > space)) {
            if (in_vma) break;
            char* end1 = nullptr;
            char* end2 = nullptr;
            const unsigned long long start = std::strtoull(line.c_str(), &end1, 16);
            const unsigned long long finish = std::strtoull(line.c_str() + dash + 1u, &end2, 16);
            if (end1 == line.c_str() + dash && end2 == line.c_str() + space &&
                addr >= start && addr < finish) {
                in_vma = true;
                is_private_anon = line.find(" rw-p 00000000 00:00 0") != std::string::npos;
            }
            continue;
        }
        if (in_vma && line.rfind("VmFlags:", 0) == 0) {
            found_flags = true;
            const std::string padded = " " + line.substr(8u) + " ";
            const bool has_hg = padded.find(" hg ") != std::string::npos;
            const bool has_nh = padded.find(" nh ") != std::string::npos;
            if (has_hg || !has_nh) {
                ++smaps_thp_violations;
                std::fprintf(stderr, "FAIL: registered PLE VMA flags unexpected: %s\n",
                             line.c_str());
            }
            if (is_private_anon && bytes >= (2u << 20)) {
                ++huge_eligible_registrations;
            }
            break;
        }
    }
    if (!found_flags) {
        ++smaps_thp_violations;
        std::fprintf(stderr, "FAIL: registered PLE VMA missing from /proc/self/smaps\n");
    }
}
}

extern "C" hipError_t __real_hipHostRegister(void*, std::size_t, unsigned);
extern "C" hipError_t __real_hipHostUnregister(void*);
extern "C" hipError_t __real_hipHostGetDevicePointer(void**, void*, unsigned);
extern "C" hipError_t __real_hipHostFree(void*);
extern "C" int __real_madvise(void*, std::size_t, int);

extern "C" int __wrap_madvise(void* ptr, std::size_t bytes, int advice) {
    if (mapping_failure == MappingFailure::Advice && advice == MADV_NOHUGEPAGE) return -1;
    return __real_madvise(ptr, bytes, advice);
}

extern "C" hipError_t __wrap_hipHostFree(void* host) {
    const auto err = __real_hipHostFree(host);
    if (err == hipSuccess && host != nullptr) --live_allocs;
    return err;
}

extern "C" hipError_t __real_hipHostMalloc(void**, std::size_t, unsigned);

extern "C" hipError_t __wrap_hipHostRegister(void* host, std::size_t bytes, unsigned flags) {
    if (mapping_failure == MappingFailure::Register ||
        mapping_failure == MappingFailure::SharedRegister) return hipErrorOutOfMemory;
    verify_vma_nohugepage(host, bytes);
    auto err = __real_hipHostRegister(host, bytes, flags);
    if (err == hipSuccess) {
        ++registrations;
        if (std::getenv("SHELF_PLE_SHARED_FD")) ++shared_registrations;
    }
    return err;
}

extern "C" hipError_t __wrap_hipHostUnregister(void* host) {
    auto err = __real_hipHostUnregister(host);
    if (err == hipSuccess) --registrations;
    return err;
}

extern "C" hipError_t __wrap_hipHostGetDevicePointer(void** device, void* host, unsigned flags) {
    if (mapping_failure == MappingFailure::GetPointer) return hipErrorInvalidValue;
    return __real_hipHostGetDevicePointer(device, host, flags);
}

extern "C" hipError_t __wrap_hipHostMalloc(void** host, std::size_t bytes, unsigned flags) {
    if (bytes >= (2u << 20)) ++large_attempts;
    if (mapping_failure == MappingFailure::Descriptor ||
        mapping_failure == MappingFailure::Register) {
        return hipErrorOutOfMemory;
    }
    if (mapping_failure == MappingFailure::TableMalloc && bytes >= (2u << 20)) {
        return hipErrorOutOfMemory;
    }
    auto err = __real_hipHostMalloc(host, bytes, flags);
    if (err == hipSuccess) {
        ++live_allocs;
        if (bytes >= 4096u) ++pinned_table_allocs;
    }
    return err;
}

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

void write_ngram_fixture(const fs::path& dir,
                         const std::vector<std::size_t>& sizes,
                         std::size_t dim,
                         const std::string& profile) {
    fs::create_directories(dir);
    nq::Manifest manifest;
    manifest.profile = profile;
    manifest.codec = profile == "ngram6" ? "int6-w32-f16"
                   : (profile == "ngram8" ? "int8-row-f16" : "lloyd-row-f16");
    manifest.source_model = "test";
    for (std::size_t h = 0u; h < sizes.size(); ++h) {
        nq::Table t;
        t.id = "head_" + std::to_string(h);
        t.name = t.id;
        t.shard = t.id + ".safetensors";
        t.codes_tensor = t.id + ".codes";
        t.scale_tensor = t.id + ".scale";
        t.layer = 1u;
        t.head = h;
        t.ngram_order = 2u + h / 8u;
        t.rows = sizes[h];
        t.dim = dim;
        t.bits = profile == "ngram4" ? 4u
               : (profile == "ngram5" ? 5u
               : (profile == "ngram6" ? 6u
               : (profile == "ngram8" ? 8u : (h < 8u ? 4u : 5u))));
        const bool is_lloyd = (t.bits == 4u || t.bits == 5u);
        if (is_lloyd) t.codebook_tensor = t.id + ".codebook";
        if (t.bits == 6u) t.group_size = nq::kInt6GroupSize;
        const auto width = nq::row_bytes(t.dim, t.bits).value();
        const auto groups = nq::scale_count(t.dim, t.bits).value();
        std::vector<std::uint8_t> codes(t.rows * width, 0u);
        std::vector<std::uint16_t> scales(t.rows * groups, 0u);
        std::vector<std::uint16_t> book;
        if (is_lloyd) {
            std::vector<std::uint8_t> indices(t.dim);
            for (std::size_t r = 0u; r < t.rows; ++r) {
                const bool zero_row = ((r + h) % 19u == 0u);
                if (zero_row) {
                    scales[r] = 0u;
                    continue;
                }
                const float s_val = 0.05f + 0.03f * static_cast<float>((r * 7u + h * 3u) % 31u);
                scales[r] = std::bit_cast<std::uint16_t>(_Float16(s_val));
                for (std::size_t j = 0u; j < t.dim; ++j) {
                    indices[j] = static_cast<std::uint8_t>(
                        (h * 11u + r * 5u + j * 3u) % (1u << t.bits));
                }
                check(nq::pack(indices, t.bits, {codes.data() + r * width, width}).ok(),
                      "pack fixture");
            }
            book.resize(1u << t.bits);
            for (std::size_t i = 0u; i < book.size(); ++i) {
                const float v = -1.0f + 2.0f * static_cast<float>(i) /
                                            static_cast<float>(book.size() - 1u);
                book[i] = std::bit_cast<std::uint16_t>(_Float16(v));
            }
        } else if (t.bits == 6u) {
            std::vector<std::uint8_t> indices(t.dim);
            for (std::size_t r = 0u; r < t.rows; ++r) {
                for (std::size_t g = 0u; g < groups; ++g) {
                    const bool zero_blk = ((r + h + g) % 13u == 0u);
                    if (zero_blk) {
                        scales[r * groups + g] = 0u;
                    } else {
                        const float s_val = 0.05f + 0.03f * static_cast<float>((r * 7u + h * 3u + g * 5u) % 31u);
                        scales[r * groups + g] = std::bit_cast<std::uint16_t>(_Float16(s_val));
                    }
                    const std::size_t j_end = std::min((g + 1u) * 32u, t.dim);
                    for (std::size_t j = g * 32u; j < j_end; ++j) {
                        indices[j] = zero_blk ? 31u : static_cast<std::uint8_t>((h * 11u + r * 5u + j * 3u) % 63u);
                    }
                }
                check(nq::pack(indices, 6u, {codes.data() + r * width, width}).ok(),
                      "pack6 fixture");
            }
        } else {
            for (std::size_t r = 0u; r < t.rows; ++r) {
                const bool zero_row = ((r + h) % 19u == 0u);
                if (zero_row) {
                    scales[r] = 0u;
                    continue;
                }
                const float s_val = 0.05f + 0.03f * static_cast<float>((r * 7u + h * 3u) % 31u);
                scales[r] = std::bit_cast<std::uint16_t>(_Float16(s_val));
                for (std::size_t j = 0u; j < t.dim; ++j) {
                    const int q = static_cast<int>((h * 11u + r * 5u + j * 3u) % 255u) - 127;
                    codes[r * width + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
                }
            }
        }
        auto writer = shelf::io::SafetensorsWriter::create((dir / t.shard).string());
        check(writer.ok(), "writer create");
        auto& w = writer.value();
        check(w.plan_tensor(t.codes_tensor, t.bits == 8u ? shelf::io::SType::I8 : shelf::io::SType::U8, {t.rows, width}).ok(), "p0");
        if (t.bits == 6u) {
            check(w.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows, groups}).ok(), "p1");
        } else {
            check(w.plan_tensor(t.scale_tensor, shelf::io::SType::F16, {t.rows}).ok(), "p1");
        }
        if (is_lloyd) check(w.plan_tensor(t.codebook_tensor, shelf::io::SType::F16, {book.size()}).ok(), "p2");
        check(w.write_header().ok(), "hdr");
        check(w.write_tensor(t.codes_tensor, codes.data(), codes.size()).ok(), "w0");
        check(w.write_tensor(t.scale_tensor, scales.data(), scales.size() * 2u).ok(), "w1");
        if (is_lloyd) check(w.write_tensor(t.codebook_tensor, book.data(), book.size() * 2u).ok(), "w2");
        check(w.finish().ok(), "fin");
        manifest.tables.push_back(t);
    }
    auto json = nq::serialize_manifest(manifest);
    check(json.ok(), "serialize manifest");
    std::ofstream(dir / "ngram_manifest.json") << json.value();
}

void verify_general_layouts(std::uint32_t dim, unsigned first_bits, unsigned second_bits,
                           bool interleaved, hipStream_t stream) {
    using namespace shelf::kernel;
    constexpr unsigned heads = 2, rows = 3, tokens = 4;
    const std::uint64_t ids[tokens * heads] = {0, 2, 1, 0, 2, 1, rows, UINT64_MAX};
    const unsigned output_stride = dim * heads + 1u;
    std::vector<std::uint16_t> expected(tokens * output_stride, 0xa5a5);
    PleGatherNgramHead descriptors[heads]{};
    std::vector<std::uint8_t> data(1u);
    std::size_t codes_offset[heads], scales_offset[heads];
    for (unsigned h = 0; h < heads; ++h) {
        auto& d = descriptors[h];
        d.bits = h == 0 ? first_bits : second_bits;
        d.rows = rows;
        d.row_bytes = nq::row_bytes(dim, d.bits).value();
        const auto groups = nq::scale_count(dim, d.bits).value();
        d.scale_bytes = groups * sizeof(std::uint16_t);
        d.interleaved_stride = interleaved ? d.row_bytes + d.scale_bytes : 0;
        codes_offset[h] = data.size();
        scales_offset[h] = data.size() + rows * d.row_bytes;
        data.resize(data.size() + rows * (d.row_bytes + d.scale_bytes));
        std::vector<std::uint16_t> book;
        if (d.bits <= 5u) {
            book.resize(1u << d.bits);
            for (unsigned i = 0; i < book.size(); ++i) {
                const _Float16 x = static_cast<_Float16>(2.0f * i / (book.size() - 1) - 1.0f);
                book[i] = std::bit_cast<std::uint16_t>(x);
                d.codebook[i] = static_cast<float>(x);
            }
        }
        for (unsigned r = 0; r < rows; ++r) {
            std::vector<std::uint16_t> scales(groups), decoded(dim);
            std::vector<std::uint8_t> indices(dim);
            for (unsigned g = 0; g < groups; ++g) {
                scales[g] = r == 0 || (r == 1 && g % 2 == 1) ? 0 :
                    (r == 1 ? 1u : static_cast<std::uint16_t>(0x3555u + 17u * g));
            }
            for (unsigned j = 0; j < dim; ++j) {
                const bool zero = scales[d.bits == 6u ? j / 32u : 0u] == 0;
                const unsigned value = j * 7u + h + r;
                if (d.bits == 6u) indices[j] = zero ? 31u : value % 63u;
                else if (d.bits == 8u) indices[j] = zero ? 0u : static_cast<std::uint8_t>(int(value % 255u) - 127);
                else indices[j] = zero ? 0u : value % book.size();
            }
            auto* codes = data.data() + codes_offset[h] + r * (interleaved ? d.interleaved_stride : d.row_bytes);
            auto* scale = interleaved ? codes + d.row_bytes : data.data() + scales_offset[h] + r * d.scale_bytes;
            std::memcpy(scale, scales.data(), d.scale_bytes);
            check(nq::pack(indices, d.bits, {codes, d.row_bytes}).ok(), "pack general layout");
            check(nq::decode_bf16({codes, d.row_bytes}, scales, book, d.bits, decoded).ok(), "reference decode_bf16");
            for (unsigned t = 0; t < tokens; ++t) {
                auto out = expected.begin() + t * output_stride + h * dim;
                if (ids[t * heads + h] == r) std::copy(decoded.begin(), decoded.end(), out);
                if (ids[t * heads + h] >= rows) std::fill_n(out, dim, 0);
            }
        }
    }
    const auto data_offset = sizeof(descriptors) + sizeof(ids);
    const auto output_offset = (data_offset + data.size() + 7u) & ~std::size_t{7};
    const auto output_bytes = expected.size() * sizeof(std::uint16_t);
    std::uint8_t* device = nullptr;
    if (hipMalloc(&device, output_offset + output_bytes) != hipSuccess) {
        check(false, "allocate general layout");
        return;
    }
    for (unsigned h = 0; h < heads; ++h) {
        descriptors[h].codes = device + data_offset + codes_offset[h];
        if (!interleaved) descriptors[h].scales = device + data_offset + scales_offset[h];
    }
    check(hipMemcpy(device, descriptors, sizeof(descriptors), hipMemcpyHostToDevice) == hipSuccess, "upload descriptors");
    check(hipMemcpy(device + sizeof(descriptors), ids, sizeof(ids), hipMemcpyHostToDevice) == hipSuccess, "upload row IDs");
    check(hipMemcpy(device + data_offset, data.data(), data.size(), hipMemcpyHostToDevice) == hipSuccess, "upload packed rows");
    check(hipMemsetAsync(device + output_offset, 0xa5, output_bytes, stream) == hipSuccess, "initialize output");
    PleGatherArgs args{};
    args.ngram_heads = reinterpret_cast<PleGatherNgramHead*>(device);
    args.row_ids = reinterpret_cast<std::uint64_t*>(device + sizeof(descriptors));
    args.output = reinterpret_cast<shelf::bf16_t*>(device + output_offset);
    args.num_tokens = tokens;
    args.head_count = heads;
    args.row_width = dim;
    args.output_row_stride = output_stride;
    check(launch_ple_gather(args, stream) == hipSuccess, "launch general gather");
    check(hipStreamSynchronize(stream) == hipSuccess, "synchronize general gather");
    std::vector<std::uint16_t> actual(expected.size());
    check(hipMemcpy(actual.data(), args.output, output_bytes, hipMemcpyDeviceToHost) == hipSuccess, "download general gather");
    if (actual != expected) {
        std::fprintf(stderr, "dim=%u bits=%u/%u interleaved=%d\n", dim, first_bits, second_bits, int(interleaved));
        check(false, "general gather differs from decode_bf16");
    }
    check(hipFree(device) == hipSuccess, "free general layout");
}

void write_fp8_fixture(const fs::path& dir,
                       const shelf::qwen4::Qwen4TextConfig& config,
                       std::size_t dim) {
    fs::create_directories(dir);
    const std::size_t padded = shelf::qwen4::qwen4_ple_padded_rows(config).value();
    const std::size_t parts = config.ple.split_ngram_parts;
    const std::size_t shard_rows = padded / parts;
    const std::string shard_file = "fp8.safetensors";
    auto wres = shelf::io::SafetensorsWriter::create((dir / shard_file).string());
    check(wres.ok(), "fp8 writer");
    auto& w = wres.value();
    nlohmann::json weight_map = nlohmann::json::object();
    const std::string prefix =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    const std::string scale_name = prefix + "weight_scale";
    check(w.plan_tensor(scale_name, shelf::io::SType::BF16, {1u}).ok(), "fp8 plan scale");
    weight_map[scale_name] = shard_file;
    std::vector<std::string> names;
    for (std::size_t s = 0u; s < parts; ++s) {
        std::string nm = prefix + "shard_" + std::to_string(s) + ".weight";
        names.push_back(nm);
        weight_map[nm] = shard_file;
        check(w.plan_tensor(nm, shelf::io::SType::F8_E4M3, {shard_rows, dim}).ok(), "fp8 plan");
    }
    check(w.write_header().ok(), "fp8 header");
    const std::uint16_t scale_bits = shelf::f32_to_bf16_rne(0.375f);
    check(w.write_tensor(scale_name, &scale_bits, sizeof(scale_bits)).ok(), "fp8 write scale");
    std::vector<std::uint8_t> buf(shard_rows * dim);
    for (std::size_t s = 0u; s < parts; ++s) {
        for (std::size_t i = 0u; i < buf.size(); ++i) {
            buf[i] = static_cast<std::uint8_t>((s * 37u + i) & 0xFFu);
        }
        check(w.write_tensor(names[s], buf.data(), buf.size()).ok(), "fp8 write shard");
    }
    check(w.finish().ok(), "fp8 finish");
    std::ofstream(dir / "model.safetensors.index.json")
        << nlohmann::json{{"weight_map", weight_map}}.dump();
}

void verify_table_gpu_vs_cpu(const shelf::qwen_backbone::PleTable& table,
                             const std::vector<std::int32_t>& prefix,
                             const std::vector<std::int32_t>& tokens,
                             hipStream_t stream,
                             const char* label) {
    check(table.gpu_gather_ready(), label);
    const std::size_t n = tokens.size();
    const std::size_t hc = table.head_count();
    const std::size_t rw = table.row_width();
    const std::size_t elems = n * hc * rw;

    auto cpu_res = table.gather_bf16_batch(prefix, tokens);
    check(cpu_res.ok() && cpu_res.value().size() == elems, label);
    if (!cpu_res.ok()) return;

    void* row_ids_host = nullptr;
    void* row_ids_dev = nullptr;
    check(hipHostMalloc(&row_ids_host, n * hc * sizeof(std::uint64_t),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess,
          "alloc row_ids");
    check(hipHostGetDevicePointer(&row_ids_dev, row_ids_host, 0) == hipSuccess, "dev ptr");
    shelf::bf16_t* d_out = nullptr;
    check(hipMalloc(&d_out, elems * sizeof(shelf::bf16_t)) == hipSuccess, "alloc d_out");

    shelf::Status fill_st = table.fill_row_ids_into(
        prefix, tokens,
        std::span<std::uint64_t>(static_cast<std::uint64_t*>(row_ids_host), n * hc));
    check(fill_st.ok(), "fill_row_ids_into");
    shelf::Status launch_st = table.launch_gpu_gather(
        static_cast<const std::uint64_t*>(row_ids_dev), d_out,
        static_cast<std::uint32_t>(n), stream);
    check(launch_st.ok(), "launch_gpu_gather");
    check(hipStreamSynchronize(stream) == hipSuccess, "sync");

    std::vector<shelf::bf16_t> gpu_out(elems);
    check(hipMemcpy(gpu_out.data(), d_out, elems * sizeof(shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "d2h");

    std::size_t bit_diffs = 0u;
    for (std::size_t i = 0u; i < elems; ++i) {
        if (gpu_out[i].data != cpu_res.value()[i].data) {
            if (bit_diffs == 0u) {
                std::fprintf(stderr, "DIFF %s at %zu: gpu=0x%04x cpu=0x%04x\n",
                             label, i, gpu_out[i].data, cpu_res.value()[i].data);
            }
            ++bit_diffs;
        }
    }
    check(bit_diffs == 0u, label);

    (void)hipFree(d_out);
    (void)hipHostFree(row_ids_host);
}

void verify_shared_mapping(const fs::path& dir, const shelf::qwen_backbone::PleGeometry& geom,
                           hipStream_t stream) {
    using shelf::qwen_backbone::PleTable;
    const int fd = ::memfd_create("shelf_ple_table", MFD_CLOEXEC);
    check(fd >= 0, "create shared table");
    if (fd < 0) return;
    setenv("SHELF_PLE_SHARED_FD", std::to_string(fd).c_str(), 1);
    const int before = shared_registrations;
    const int attempts = large_attempts;
    const int live = live_allocs;
    const int regs = registrations;
    for (int i = 0; i < 2; ++i) {
        auto table = PleTable::load(dir.string(), geom);
        check(table.ok() && table.value().gpu_gather_ready(), "shared table creation and reuse");
        if (table.ok() && table.value().gpu_gather_ready())
            verify_table_gpu_vs_cpu(table.value(), {42, 7}, {1, 2, 3, 42}, stream, "shared table");
    }
    check(shared_registrations == before + 2, "both loads registered the shared mapping");
    for (auto failure : {MappingFailure::Advice, MappingFailure::SharedRegister}) {
        mapping_failure = failure;
        auto fallback = PleTable::load(dir.string(), geom);
        mapping_failure = MappingFailure::None;
        check(fallback.ok() && !fallback.value().gpu_gather_ready() &&
              fallback.value().gather_bf16({1, 2, 3}, 1u).ok(), "shared failure uses CPU rows");
        check(hipGetLastError() == hipSuccess, "no pending HIP error after shared fallback");
    }
    setenv("SHELF_PLE_PREFAULT", "0", 1);
    auto disabled = PleTable::load(dir.string(), geom);
    unsetenv("SHELF_PLE_PREFAULT");
    check(disabled.ok() && !disabled.value().gpu_gather_ready(), "shared mapping respects prefault opt-out");
    unsetenv("SHELF_PLE_SHARED_FD");
    ::close(fd);
    check(large_attempts == attempts && live_allocs == live && registrations == regs,
          "no private table allocation or leaked shared resources");
}

void verify_oob_row_ids_zero(const shelf::qwen_backbone::PleTable& table,
                             hipStream_t stream,
                             const char* label) {
    const std::size_t hc = table.head_count();
    const std::size_t rw = table.row_width();
    const std::size_t elems = hc * rw;
    void* row_ids_host = nullptr;
    void* row_ids_dev = nullptr;
    check(hipHostMalloc(&row_ids_host, hc * sizeof(std::uint64_t),
                        hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess,
          "oob alloc");
    check(hipHostGetDevicePointer(&row_ids_dev, row_ids_host, 0) == hipSuccess, "oob ptr");
    auto* rids = static_cast<std::uint64_t*>(row_ids_host);
    for (std::size_t h = 0u; h < hc; ++h) {
        rids[h] = h % 2u == 0u ? UINT64_MAX : table.rows() + h;
    }
    shelf::bf16_t* d_out = nullptr;
    check(hipMalloc(&d_out, elems * sizeof(shelf::bf16_t)) == hipSuccess, "oob d_out");
    check(hipMemset(d_out, 0xAA, elems * sizeof(shelf::bf16_t)) == hipSuccess, "oob memset");
    check(table.launch_gpu_gather(static_cast<const std::uint64_t*>(row_ids_dev), d_out, 1u,
                                  stream)
              .ok(),
          label);
    check(hipStreamSynchronize(stream) == hipSuccess, "oob sync");
    std::vector<shelf::bf16_t> out(elems);
    check(hipMemcpy(out.data(), d_out, elems * sizeof(shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "oob d2h");
    bool all_zero = true;
    for (const auto& v : out) {
        if (v.data != 0u) {
            all_zero = false;
            break;
        }
    }
    check(all_zero, label);
    (void)hipFree(d_out);
    (void)hipHostFree(row_ids_host);
}

void verify_device_history(const std::shared_ptr<const shelf::qwen_backbone::PleTable>& table,
                           hipStream_t stream) {
    using namespace shelf;
    constexpr uint32_t count = 8u;
    const uint32_t heads = table->head_count();
    auto rt = qwen_backbone::PleInputRuntime::create(table, heads * table->row_width());
    std::vector<int32_t> history(65539u, 17);
    history[65536] = 42;
    history[65537] = 19;
    history[65538] = 27;
    check(rt->seed(1u, history).ok(), "seed long prefix");
    const std::vector<int32_t> tokens{0, 42, 42, -1, INT_MIN, INT_MAX, 3, 7};
    state::PagedSequenceState seq[2]{};
    scheduling::ScheduledRequest req[2]{};
    for (uint32_t i = 0u; i < 2u; ++i) {
        seq[i].slot = i;
        req[i].sequence = &seq[i];
        req[i].token_begin = i * 4u;
        req[i].num_tokens = 4u;
    }
    kernel::PleDeviceReqSlice slices[2]{};
    kernel::PleDeviceReqSlice* ds = nullptr;
    int32_t* dt = nullptr;
    uint64_t* dr = nullptr;
    std::vector<uint64_t> got(count * heads);
    const bool allocated = hipMalloc(&ds, sizeof(slices)) == hipSuccess &&
        hipMalloc(&dt, count * sizeof(int32_t)) == hipSuccess &&
        hipMalloc(&dr, got.size() * sizeof(uint64_t)) == hipSuccess;
    check(allocated, "device hash allocations");
    if (allocated) {
        check(hipMemcpy(dt, tokens.data(), count * sizeof(int32_t), hipMemcpyHostToDevice)
                  == hipSuccess, "device hash tokens");
        scheduling::ScheduledBatch batch{};
        batch.token_ids = dt;
        batch.token_ids_location = scheduling::TokenIdsLocation::Device;
        batch.requests = {req, 2u};
        batch.num_requests = 2u;
        batch.num_tokens = count;
        std::vector<int32_t> first;
        for (const uint32_t pos : {65539u, 65537u, 65541u, 0u}) {
            history.resize(pos);
            seq[0].position = static_cast<uint32_t>(first.size());
            seq[1].position = pos;
            check(rt->prepare_device_slices(batch, slices, 2u).ok(), "prepare device slices");
            check(hipMemcpy(ds, slices, sizeof(slices), hipMemcpyHostToDevice) == hipSuccess,
                  "copy device slices");
            check(table->launch_gpu_fill_row_ids(ds, 2u, dt, dr, stream).ok(), "hash mixed slots");
            check(hipStreamSynchronize(stream) == hipSuccess, "sync mixed slots");
            check(hipMemcpy(got.data(), dr, got.size() * sizeof(uint64_t),
                            hipMemcpyDeviceToHost) == hipSuccess, "read mixed slots");
            for (uint32_t i = 0u; i < 2u; ++i) {
                auto& prefix = i == 0u ? first : history;
                const auto input = std::span<const int32_t>(tokens).subspan(i * 4u, 4u);
                std::vector<uint64_t> expected(4u * heads);
                check(table->fill_row_ids_into(prefix, input, expected).ok() &&
                      std::equal(expected.begin(), expected.end(), got.begin() + i * 4u * heads),
                      "device hash BOS EOS rollback long prefix");
                check(rt->append_history(i, seq[i].position, input).ok(), "append accepted tokens");
                prefix.insert(prefix.end(), input.begin(), input.end());
            }
        }
    }
    if (dr) (void)hipFree(dr);
    if (dt) (void)hipFree(dt);
    if (ds) (void)hipFree(ds);
}

void verify_hip_graph_replay(const std::shared_ptr<const shelf::qwen_backbone::PleTable>& table,
                             hipStream_t stream) {
    const std::uint32_t hc = table->head_count();
    const std::uint32_t rw = table->row_width();
    const std::uint32_t hidden = hc * rw;
    for (const std::uint32_t m : {1u, 16u, 48u}) {
        auto rt_cpu = shelf::qwen_backbone::PleInputRuntime::create(table, hidden);
        auto rt_gpu = shelf::qwen_backbone::PleInputRuntime::create(table, hidden);
        void* row_ids_host = nullptr;
        void* row_ids_dev = nullptr;
        check(hipHostMalloc(&row_ids_host, static_cast<std::size_t>(m) * hc * sizeof(std::uint64_t),
                            hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess,
              "graph row_ids alloc");
        check(hipHostGetDevicePointer(&row_ids_dev, row_ids_host, 0) == hipSuccess,
              "graph row_ids dev");
        shelf::bf16_t* d_out = nullptr;
        check(hipMalloc(&d_out, static_cast<std::size_t>(m) * hidden * sizeof(shelf::bf16_t)) ==
                  hipSuccess,
              "graph d_out");

        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess,
              "graph begin capture");
        check(table->launch_gpu_gather(static_cast<const std::uint64_t*>(row_ids_dev), d_out, m,
                                       stream)
                  .ok(),
              "graph launch in capture");
        check(hipStreamEndCapture(stream, &graph) == hipSuccess && graph != nullptr,
              "graph end capture");
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess &&
                  exec != nullptr,
              "graph instantiate");
        (void)hipGraphDestroy(graph);

        shelf::state::PagedSequenceState seq{};
        seq.slot = 0u;
        seq.position = 0u;
        std::vector<shelf::bf16_t> gpu_out(static_cast<std::size_t>(m) * hidden);
        for (std::uint32_t step = 0u; step < 5u; ++step) {
            std::vector<std::int32_t> toks(m);
            for (std::uint32_t i = 0u; i < m; ++i) {
                toks[i] = static_cast<std::int32_t>((step * 97u + i * 13u) % 248320u);
            }
            seq.position = (step < 3u ? step : step - 1u) * m;
            shelf::scheduling::ScheduledRequest req{};
            req.sequence = &seq;
            req.token_begin = 0u;
            req.num_tokens = m;
            req.prefix_tokens = seq.position;
            shelf::scheduling::ScheduledBatch batch{};
            batch.token_ids = toks.data();
            batch.token_ids_location = shelf::scheduling::TokenIdsLocation::Host;
            batch.requests = {&req, 1u};
            batch.num_tokens = m;
            batch.num_requests = 1u;
            batch.num_decode_requests = m == 1u ? 1u : 0u;
            batch.num_verify_requests = m > 1u ? 1u : 0u;

            std::vector<shelf::bf16_t> cpu_out;
            check(rt_cpu->prepare(batch, cpu_out).ok(), "graph cpu prepare");
            check(rt_gpu->prepare_row_ids(batch, static_cast<std::uint64_t*>(row_ids_host),
                                          static_cast<std::size_t>(m) * hc)
                      .ok(),
                  "graph gpu prepare_row_ids");
            check(hipGraphLaunch(exec, stream) == hipSuccess, "graph launch");
            check(hipStreamSynchronize(stream) == hipSuccess, "graph sync");
            check(hipMemcpy(gpu_out.data(), d_out, gpu_out.size() * sizeof(shelf::bf16_t),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "graph d2h");
            check(cpu_out.size() == gpu_out.size() &&
                      std::memcmp(cpu_out.data(), gpu_out.data(),
                                  gpu_out.size() * sizeof(shelf::bf16_t)) == 0,
                  "graph replay bit-exact");
        }

        (void)hipGraphExecDestroy(exec);
        (void)hipFree(d_out);
        (void)hipHostFree(row_ids_host);
    }
}

}

int main() {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::fprintf(stderr, "SKIP: no HIP device\n");
        return 77;
    }
    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipStreamCreate\n");
        return 1;
    }

    unsetenv("SHELF_PLE_SHARED_FD");
    unsetenv("SHELF_PLE_GPU_GATHER");
    unsetenv("SHELF_PLE_PREFAULT");
    unsetenv("SHELF_PLE_HOT_CACHE_GIB");

    for (unsigned dim : {1u, 33u, 96u, 128u, 131u, 160u}) {
        for (bool interleaved : {false, true}) {
            for (unsigned bits : {4u, 5u, 6u, 8u}) {
                verify_general_layouts(dim, bits, bits, interleaved, stream);
            }
            verify_general_layouts(dim, 4u, 5u, interleaved, stream);
        }
    }

    shelf_test::ScopedTempDir temp_dir("shelf-ple-gpu-gather-");
    check(temp_dir.ok(), "temp dir");
    if (!temp_dir.ok()) return 1;
    const fs::path& root = temp_dir.path();

    for (const std::size_t dim : {std::size_t{128u}, std::size_t{160u}, std::size_t{131u}}) {
        for (const std::string profile : {"ngram4", "ngram5", "mixed", "ngram6", "ngram8"}) {
            shelf::qwen4::Qwen4TextConfig cfg;
            cfg.vocab_size = 128u;
            cfg.ple.layer_ids = {2u};
            cfg.ple.embed_dim = static_cast<std::uint32_t>(dim * 16u);
            cfg.ple.head_dim = static_cast<std::uint32_t>(dim);
            cfg.ple.ngram_size = 3u;
            cfg.ple.heads_per_ngram = 8u;
            cfg.ple.ngram_vocab_size_base = 2u;
            cfg.ple.eos_token_id = 42;
            auto sizes = shelf::qwen4::qwen4_ple_head_vocab_sizes(cfg).value();
            const fs::path dir = root / (profile + "_" + std::to_string(dim));
            write_ngram_fixture(dir, sizes, dim, profile);
            auto geom = shelf::qwen4::make_qwen4_ple_geometry(cfg).value();
            auto loaded = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
            check(loaded.ok(), "load ngram fixture");
            if (!loaded.ok()) continue;
            auto table = std::make_shared<const shelf::qwen_backbone::PleTable>(loaded.release());
            const std::vector<std::int32_t> oob_tokens = {
                -1, INT_MIN, INT_MAX, 0, 42, 42, 127, 999999, 1, 2, 3, 42, -99999};
            verify_table_gpu_vs_cpu(*table, {}, oob_tokens, stream, "ngram oob/eos");
            verify_table_gpu_vs_cpu(*table, {42, 7}, oob_tokens, stream, "ngram prefix");
            std::vector<std::int32_t> batch_2048(2048u);
            for (std::size_t i = 0u; i < batch_2048.size(); ++i) {
                batch_2048[i] = (i % 53u == 0u) ? 42 : static_cast<std::int32_t>(i * 19u - 500);
            }
            verify_table_gpu_vs_cpu(*table, {5, 6}, batch_2048, stream, "ngram 2048");
            verify_oob_row_ids_zero(*table, stream, "ngram oob row ids");
            if (dim == 128u && (profile == "ngram4" || profile == "ngram6" || profile == "ngram8")) {
                verify_device_history(table, stream);
                verify_hip_graph_replay(table, stream);
            }
        }
    }

    for (const std::size_t dim : {std::size_t{128u}, std::size_t{131u}}) {
        shelf::qwen4::Qwen4TextConfig cfg;
        cfg.vocab_size = 128u;
        cfg.ple.layer_ids = {2u};
        cfg.ple.embed_dim = static_cast<std::uint32_t>(dim * 16u);
        cfg.ple.head_dim = static_cast<std::uint32_t>(dim);
        cfg.ple.ngram_size = 3u;
        cfg.ple.heads_per_ngram = 8u;
        cfg.ple.ngram_vocab_size_base = 2u;
        cfg.ple.split_ngram_parts = 4u;
        cfg.ple.eos_token_id = 42;
        const fs::path dir = root / ("fp8_" + std::to_string(dim));
        write_fp8_fixture(dir, cfg, dim);
        auto geom = shelf::qwen4::make_qwen4_ple_geometry(cfg).value();
        auto loaded = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
        verify_shared_mapping(dir, geom, stream);
        check(loaded.ok(), "load fp8 fixture");
        if (loaded.ok()) {
            auto shared = std::make_shared<const shelf::qwen_backbone::PleTable>(loaded.release());
            verify_device_history(shared, stream);
            const auto& table = *shared;
            const std::vector<std::int32_t> tokens = {-1, 0, 42, 1, 2, 3, INT_MAX, 50, 51, 52};
            verify_table_gpu_vs_cpu(table, {9, 10}, tokens, stream, "fp8 gpu vs cpu");
            verify_oob_row_ids_zero(table, stream, "fp8 oob row ids");
            const auto expected = table.gather_bf16_batch({}, tokens);
            for (const auto key : {"SHELF_PLE_PREFAULT", "SHELF_PLE_HOT_CACHE_GIB", "SHELF_PLE_GPU_GATHER"}) {
                setenv(key, std::strcmp(key, "SHELF_PLE_HOT_CACHE_GIB") == 0 ? "1" : "0", 1);
                auto fallback = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
                unsetenv(key);
                check(fallback.ok() && !fallback.value().gpu_gather_ready(), "FP8 CPU fallback");
                if (!fallback.ok()) continue;
                const auto rows = fallback.value().gather_bf16_batch({}, tokens);
                check(rows.ok() && expected.ok() && rows.value().size() == expected.value().size() &&
                      std::memcmp(rows.value().data(), expected.value().data(),
                                  rows.value().size() * sizeof(shelf::bf16_t)) == 0,
                      "FP8 CPU fallback bit-exact");
            }
        }
    }

    {
        shelf::qwen4::Qwen4TextConfig cfg;
        cfg.vocab_size = 128u;
        cfg.ple.layer_ids = {2u};
        cfg.ple.embed_dim = 2048u;
        cfg.ple.head_dim = 128u;
        cfg.ple.ngram_size = 3u;
        cfg.ple.heads_per_ngram = 8u;
        cfg.ple.ngram_vocab_size_base = 2u;
        cfg.ple.eos_token_id = 42;
        auto geom = shelf::qwen4::make_qwen4_ple_geometry(cfg).value();
        const fs::path dir = root / "ngram4_128";

        setenv("SHELF_PLE_GPU_GATHER", "0", 1);
        auto disabled = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
        check(disabled.ok() && !disabled.value().gpu_gather_ready() &&
                  disabled.value().prefaulted(),
              "SHELF_PLE_GPU_GATHER=0 disables gpu gather");
        unsetenv("SHELF_PLE_GPU_GATHER");

        if (disabled.ok()) {
            const std::vector<std::int32_t> tokens = {9, -1, 42, 51};
            const auto expected = disabled.value().gather_bf16_batch({}, tokens);
            for (const auto failure : {MappingFailure::Register, MappingFailure::GetPointer,
                                       MappingFailure::Descriptor}) {
                mapping_failure = failure;
                auto table = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
                mapping_failure = MappingFailure::None;
                check(table.ok() && !table.value().gpu_gather_ready() && registrations == 0,
                      "failed mapping restores original table");
                if (!table.ok()) continue;
                const auto rows = table.value().gather_bf16_batch({}, tokens);
                check(rows.ok() && expected.ok() && rows.value().size() == expected.value().size() &&
                      std::memcmp(rows.value().data(), expected.value().data(),
                                  rows.value().size() * sizeof(shelf::bf16_t)) == 0,
                      "mapping failure CPU rows bit-exact");
            }
            auto enabled = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
            check(enabled.ok() && enabled.value().gpu_gather_ready(),
                  "re-enabled gpu gather loads");
            if (enabled.ok()) {
                const std::vector<std::int32_t> cross_tokens = {1, 2, 42, 7, 9, -1, 100};
                auto raw_cpu = disabled.value().gather_bf16_batch({5, 6}, cross_tokens);
                auto thp_cpu = enabled.value().gather_bf16_batch({5, 6}, cross_tokens);
                check(raw_cpu.ok() && thp_cpu.ok() &&
                          raw_cpu.value().size() == thp_cpu.value().size() &&
                          std::memcmp(raw_cpu.value().data(), thp_cpu.value().data(),
                                      raw_cpu.value().size() * sizeof(shelf::bf16_t)) == 0,
                      "interleaved THP table matches raw mmap CPU gather bitwise");
            }
        }

        setenv("SHELF_PLE_PREFAULT", "0", 1);
        auto no_prefault = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
        check(no_prefault.ok() && !no_prefault.value().gpu_gather_ready() &&
                  !no_prefault.value().prefaulted(),
              "SHELF_PLE_PREFAULT=0 disables gpu gather");
        unsetenv("SHELF_PLE_PREFAULT");

        setenv("SHELF_PLE_HOT_CACHE_GIB", "0.001", 1);
        auto hot_cache = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
        check(hot_cache.ok() && !hot_cache.value().gpu_gather_ready() &&
                  !hot_cache.value().prefaulted(),
              "hot cache disables gpu gather");
        unsetenv("SHELF_PLE_HOT_CACHE_GIB");
    }

    {
        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) == hipSuccess && dev_count >= 1) {
            shelf::qwen4::Qwen4TextConfig cfg;
            cfg.vocab_size = 128u;
            cfg.ple.layer_ids = {2u};
            cfg.ple.embed_dim = 2560u;
            cfg.ple.head_dim = 160u;
            cfg.ple.ngram_size = 3u;
            cfg.ple.heads_per_ngram = 8u;
            cfg.ple.ngram_vocab_size_base = 2u;
            cfg.ple.eos_token_id = 42;
            auto geom = shelf::qwen4::make_qwen4_ple_geometry(cfg).value();
            const fs::path dir = root / "ngram4_160_multi";
            std::vector<std::size_t> sizes;
            for (auto s : geom.head_vocab_sizes) sizes.push_back(static_cast<std::size_t>(s));
            write_ngram_fixture(dir, sizes, 160u, "ngram4");

            check(hipSetDevice(0) == hipSuccess, "set dev 0");
            const int regs_before = registrations;
            const int allocs_before = pinned_table_allocs;
            auto loaded = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
            check(loaded.ok(), "load ngram4_160_multi");
            if (loaded.ok()) {
                const auto& table = loaded.value();
                check(table.gpu_gather_ready(), "multi-gpu table ready");
                check(table.gpu_gather_portable(), "multi-gpu table portable");
                check((registrations - regs_before) + (pinned_table_allocs - allocs_before) == 1,
                      "single pinned host table mapping shared across gpus");
                const std::vector<std::int32_t> prefix = {3, 17};
                const std::vector<std::int32_t> tokens = {-1, 0, 42, 1, 2, 7, 19, 99};
                const auto cpu_res = table.gather_bf16_batch(prefix, tokens);
                check(cpu_res.ok(), "multi-gpu cpu ref");
                const std::size_t n = tokens.size();
                const std::size_t hc = table.head_count();
                const std::size_t rw = table.row_width();
                const std::size_t elems = n * hc * rw;
                for (int d = 0; d < dev_count && cpu_res.ok(); ++d) {
                    check(table.gpu_gather_ready_for_device(d), "gpu_gather_ready_for_device");
                    auto view = table.resolve_gpu_gather_view(d);
                    check(view.ok(), "resolve_gpu_gather_view");
                    if (!view.ok()) continue;
                    check(hipSetDevice(d) == hipSuccess, "set rank dev");
                    hipStream_t rstream = nullptr;
                    check(hipStreamCreate(&rstream) == hipSuccess, "rank stream");
                    void* r_host = nullptr;
                    void* r_dev = nullptr;
                    shelf::bf16_t* d_out = nullptr;
                    check(hipHostMalloc(&r_host, n * hc * sizeof(std::uint64_t),
                                        hipHostMallocMapped | hipHostMallocCoherent |
                                            hipHostMallocPortable) == hipSuccess,
                          "rank row_ids malloc");
                    check(hipHostGetDevicePointer(&r_dev, r_host, 0) == hipSuccess,
                          "rank row_ids dev ptr");
                    check(hipMalloc(&d_out, elems * sizeof(shelf::bf16_t)) == hipSuccess,
                          "rank d_out malloc");
                    if (r_host != nullptr && r_dev != nullptr && d_out != nullptr &&
                        rstream != nullptr) {
                        check(table.fill_row_ids_into(
                                  prefix, tokens,
                                  {static_cast<std::uint64_t*>(r_host), n * hc})
                                  .ok(),
                              "rank fill_row_ids");
                        if (d != 0) {
                            const auto wrong_view = table.resolve_gpu_gather_view(0);
                            check(wrong_view.ok() && !table.launch_gpu_gather_with_view(
                                      wrong_view.value(), static_cast<const std::uint64_t*>(r_dev),
                                      d_out, static_cast<std::uint32_t>(n), rstream).ok(),
                                  "reject view for another rank");
                        }
                        hipGraph_t g = nullptr;
                        hipGraphExec_t ge = nullptr;
                        check(hipStreamBeginCapture(rstream, hipStreamCaptureModeGlobal) == hipSuccess,
                              "rank graph begin");
                        check(table.launch_gpu_gather_with_view(
                                  view.value(), static_cast<const std::uint64_t*>(r_dev),
                                  d_out, static_cast<std::uint32_t>(n), rstream)
                                  .ok(),
                              "rank launch_gpu_gather_with_view");
                        check(hipStreamEndCapture(rstream, &g) == hipSuccess, "rank graph end");
                        check(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0) == hipSuccess,
                              "rank graph inst");
                        check(hipGraphLaunch(ge, rstream) == hipSuccess, "rank graph launch");
                        check(hipStreamSynchronize(rstream) == hipSuccess, "rank sync");
                        std::vector<shelf::bf16_t> got(elems);
                        check(hipMemcpy(got.data(), d_out, elems * sizeof(shelf::bf16_t),
                                        hipMemcpyDeviceToHost) == hipSuccess,
                              "rank d2h");
                        check(std::memcmp(got.data(), cpu_res.value().data(),
                                          elems * sizeof(shelf::bf16_t)) == 0,
                              "rank ple gather bit-exact");
                        if (d == 0 && table.device_row_id_hash_supported()) {
                            void* d_slices_host = nullptr;
                            void* d_slices_dev = nullptr;
                            std::int32_t* d_toks = nullptr;
                            std::uint64_t* d_hashed_ids = nullptr;
                            check(hipHostMalloc(&d_slices_host, sizeof(shelf::kernel::PleDeviceReqSlice),
                                                hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess,
                                  "dev hash slice malloc");
                            check(hipHostGetDevicePointer(&d_slices_dev, d_slices_host, 0) == hipSuccess,
                                  "dev hash slice ptr");
                            check(hipMalloc(&d_toks, n * sizeof(std::int32_t)) == hipSuccess,
                                  "dev hash toks malloc");
                            check(hipMalloc(&d_hashed_ids, n * hc * sizeof(std::uint64_t)) == hipSuccess,
                                  "dev hash ids malloc");
                            if (d_slices_host && d_slices_dev && d_toks && d_hashed_ids) {
                                auto* sl = static_cast<shelf::kernel::PleDeviceReqSlice*>(d_slices_host);
                                *sl = shelf::kernel::PleDeviceReqSlice{};
                                sl->token_begin = 0u;
                                sl->num_tokens = static_cast<std::uint32_t>(n);
                                sl->row_offset = 0u;
                                sl->tail_count = static_cast<std::uint32_t>(prefix.size());
                                for (std::size_t t = 0u; t < prefix.size(); ++t) sl->tail[t] = prefix[t];
                                check(hipMemcpy(d_toks, tokens.data(), n * sizeof(std::int32_t),
                                                hipMemcpyHostToDevice) == hipSuccess,
                                      "dev hash toks upload");
                                check(table.launch_gpu_fill_row_ids(d_slices_dev, 1u, d_toks,
                                                                    d_hashed_ids, rstream).ok(),
                                      "launch_gpu_fill_row_ids");
                                check(hipMemsetAsync(d_out, 0, elems * sizeof(shelf::bf16_t), rstream) == hipSuccess,
                                      "dev hash clear out");
                                check(table.launch_gpu_gather_with_view(
                                          view.value(), d_hashed_ids, d_out,
                                          static_cast<std::uint32_t>(n), rstream).ok(),
                                      "dev hash gather");
                                check(hipStreamSynchronize(rstream) == hipSuccess, "dev hash sync");
                                std::vector<std::uint64_t> got_ids(n * hc);
                                check(hipMemcpy(got_ids.data(), d_hashed_ids,
                                                n * hc * sizeof(std::uint64_t),
                                                hipMemcpyDeviceToHost) == hipSuccess,
                                      "dev hash ids d2h");
                                check(std::memcmp(got_ids.data(), r_host,
                                                  n * hc * sizeof(std::uint64_t)) == 0,
                                      "dev hash row_ids bit-exact");
                                std::vector<shelf::bf16_t> got_dev_hash(elems);
                                check(hipMemcpy(got_dev_hash.data(), d_out,
                                                elems * sizeof(shelf::bf16_t),
                                                hipMemcpyDeviceToHost) == hipSuccess,
                                      "dev hash gather d2h");
                                check(std::memcmp(got_dev_hash.data(), cpu_res.value().data(),
                                                  elems * sizeof(shelf::bf16_t)) == 0,
                                      "dev hash ple gather bit-exact");
                            }
                            if (d_hashed_ids) (void)hipFree(d_hashed_ids);
                            if (d_toks) (void)hipFree(d_toks);
                            if (d_slices_host) (void)hipHostFree(d_slices_host);
                        }
                        if (ge != nullptr) (void)hipGraphExecDestroy(ge);
                        if (g != nullptr) (void)hipGraphDestroy(g);
                    }
                    if (d_out != nullptr) (void)hipFree(d_out);
                    if (r_host != nullptr) (void)hipHostFree(r_host);
                    if (rstream != nullptr) (void)hipStreamDestroy(rstream);
                }

            }
        }
    }

    {
        shelf::qwen4::Qwen4TextConfig cfg;
        cfg.vocab_size = 2048u;
        cfg.ple.layer_ids = {2u};
        cfg.ple.embed_dim = 128u * 16u;
        cfg.ple.head_dim = 128u;
        cfg.ple.ngram_size = 3u;
        cfg.ple.heads_per_ngram = 8u;
        cfg.ple.ngram_vocab_size_base = 2048u;
        cfg.ple.eos_token_id = 42;
        auto sizes = shelf::qwen4::qwen4_ple_head_vocab_sizes(cfg).value();
        const fs::path dir = root / "ngram4_2mib_nohugepage";
        write_ngram_fixture(dir, sizes, 128u, "ngram4");
        auto geom = shelf::qwen4::make_qwen4_ple_geometry(cfg).value();
        const int attempts = large_attempts;
        auto loaded = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
        check(loaded.ok() && loaded.value().gpu_gather_ready() && large_attempts == attempts + 1 &&
              registrations == 0, "large ngram table uses pinned allocation");
        verify_shared_mapping(dir, geom, stream);
        if (loaded.ok()) {
            verify_table_gpu_vs_cpu(loaded.value(), {42, 7}, {1, 2, 3, 42}, stream, "ngram4 >=2MiB pinned");
        }
        mapping_failure = MappingFailure::TableMalloc;
        auto fallback_reg = shelf::qwen_backbone::PleTable::load(dir.string(), geom);
        mapping_failure = MappingFailure::None;
        check(hipGetLastError() == hipSuccess && large_attempts == attempts + 2 && registrations == 1,
              "OOM avoids duplicate allocation and clears HIP error");
        check(fallback_reg.ok() && fallback_reg.value().gpu_gather_ready(),
              "load >=2MiB ngram4 gpu gather (mmap+MADV_NOHUGEPAGE fallback)");
        if (fallback_reg.ok()) {
            verify_table_gpu_vs_cpu(fallback_reg.value(), {42, 7}, {1, 2, 3, 42}, stream,
                                    "ngram4 >=2MiB fallback");
        }
    }

    check(hipSetDevice(0) == hipSuccess, "restore dev 0");
    check(live_allocs == 0, "all pinned allocations freed");
    check(registrations == 0, "all host mappings unregistered");
    check(huge_eligible_registrations > 0, "verified >=2MiB PLE mapping switched to MADV_NOHUGEPAGE");
    check(smaps_thp_violations == 0, "no registered PLE VMA has VM_HUGEPAGE or lacks VM_NOHUGEPAGE");
    (void)hipStreamDestroy(stream);
    std::fprintf(stderr, g_failures == 0 ? "PASS\n" : "FAILURES=%d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
