#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/runtime_tuning.h>
#include <shelf/kernels/fused/ple_gather.h>

#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/ngram/ngram.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include <shelf/io/safetensors_reader.h>

namespace shelf {
namespace qwen_backbone {

namespace {

float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

std::uint64_t ple_hot_cache_bytes() noexcept {
    const auto& tuning = shelf::core::process_runtime_tuning();
    if (tuning.ple_hot_cache_gib.has_value()) {
        return static_cast<std::uint64_t>(*tuning.ple_hot_cache_gib) *
            1024ULL * 1024ULL * 1024ULL;
    }
    const char* value = std::getenv("SHELF_PLE_HOT_CACHE_GIB");
    if (value == nullptr || *value == '\0') return 0u;
    const double gib = std::strtod(value, nullptr);
    if (gib <= 0.0) return 0u;
    return static_cast<std::uint64_t>(gib * 1024.0 * 1024.0 * 1024.0);
}

constexpr std::uint32_t kHotBlockRows = 2048u;
constexpr std::size_t kHugePageBytes = 2ULL << 20;
constexpr std::size_t kPageBytes = 4096u;
constexpr std::uint64_t kPleSharedMagic = 0x53484C46504C4531ULL;
constexpr std::uint32_t kPleSharedVersion = 1u;
constexpr std::size_t kPleSharedDataOffset = kPageBytes;

struct PleSharedHeader {
    std::uint64_t magic = 0u;
    std::uint32_t version = 0u;
    std::uint32_t ready = 0u;
    std::uint64_t payload_bytes = 0u;
    std::uint64_t manifest_hash = 0u;
    std::uint32_t head_count = 0u;
    std::uint32_t reserved = 0u;
};

std::uint64_t fnv1a_64_mix(std::uint64_t hash, const void* data, std::size_t len) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0u; i < len; ++i) {
        hash ^= static_cast<std::uint64_t>(p[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

int shared_ple_fd_from_env() noexcept {
    const char* value = std::getenv("SHELF_PLE_SHARED_FD");
    if (value == nullptr || *value == '\0') return -1;
    int fd = -1;
    const auto parsed = std::from_chars(value, value + std::strlen(value), fd);
    if (parsed.ec != std::errc{} || *parsed.ptr != '\0' || fd <= STDERR_FILENO) return -1;
    const int flags = ::fcntl(fd, F_GETFD);
    if (flags == -1 || ::fcntl(fd, F_GET_SEALS) == -1) return -1;
    char path[64]{};
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    char name[128]{};
    const ssize_t n = ::readlink(path, name, sizeof(name) - 1u);
    if (n <= 0 || std::strcmp(name, "/memfd:shelf_ple_table (deleted)") != 0 ||
        ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == -1) return -1;
    return fd;
}

bool pread_exact(int fd, void* dst, std::size_t bytes, off_t offset) noexcept {
    auto* out = static_cast<std::uint8_t*>(dst);
    std::size_t done = 0u;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, std::size_t bytes, off_t offset) noexcept {
    const auto* in = static_cast<const std::uint8_t*>(src);
    std::size_t done = 0u;
    while (done < bytes) {
        const ssize_t n = ::pwrite(fd, in + done, bytes - done, offset + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

struct ScopedFlock {
    int fd = -1;
    bool locked = false;
    explicit ScopedFlock(int target_fd) noexcept {
        char path[64]{};
        std::snprintf(path, sizeof(path), "/proc/self/fd/%d", target_fd);
        fd = ::open(path, O_RDWR | O_CLOEXEC);
        if (fd < 0) return;
        while (::flock(fd, LOCK_EX) != 0) {
            if (errno != EINTR) return;
        }
        locked = true;
    }
    void unlock() noexcept {
        if (locked) {
            (void)::flock(fd, LOCK_UN);
            locked = false;
        }
    }
    ~ScopedFlock() noexcept {
        if (fd >= 0) ::close(fd);
    }
};

std::size_t align_up(std::size_t value, std::size_t align) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

std::uint64_t ple_prefault_safety_margin_bytes(std::uint64_t table_bytes) noexcept {
    constexpr std::uint64_t kOneGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr std::uint64_t kMinMargin = 8ULL * kOneGiB;
    if (table_bytes >= kOneGiB) {
        return std::max<std::uint64_t>(kMinMargin, table_bytes / 4u);
    }
    return std::max<std::uint64_t>(table_bytes, 64ULL * 1024ULL * 1024ULL);
}

std::optional<std::uint64_t> read_mem_available_bytes() noexcept {
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return std::nullopt;
    char buf[4096];
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    ::close(fd);
    if (n <= 0) return std::nullopt;
    return parse_mem_available_bytes(
        std::string_view(buf, static_cast<std::size_t>(n)));
}

int current_hip_device() noexcept {
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess) {
        (void)hipGetLastError();
        return -1;
    }
    return device;
}

bool can_prefault(std::uint64_t bytes) noexcept {
    if (!ple_prefault_enabled() || ple_hot_cache_bytes() != 0u) return false;
    const auto available = read_mem_available_bytes();
    return available && should_prefault_ple_table(bytes, *available);
}

bool allocate_mapped_small(std::size_t bytes, void*& host_out, void*& device_out,
                           bool& portable_out) noexcept {
    host_out = nullptr;
    device_out = nullptr;
    portable_out = false;
    if (bytes == 0u) return false;
    hipError_t err = hipHostMalloc(
        &host_out, bytes, hipHostMallocMapped | hipHostMallocPortable);
    if (err == hipSuccess && host_out != nullptr) {
        portable_out = true;
    } else {
        (void)hipGetLastError();
        host_out = nullptr;
        err = hipHostMalloc(&host_out, bytes, hipHostMallocMapped);
        if (err != hipSuccess || host_out == nullptr) {
            (void)hipGetLastError();
            host_out = nullptr;
            return false;
        }
    }
    err = hipHostGetDevicePointer(&device_out, host_out, 0);
    if (err != hipSuccess || device_out == nullptr) {
        (void)hipGetLastError();
        shelf::gpu::discard_cleanup_result(hipHostFree(host_out));
        host_out = nullptr;
        device_out = nullptr;
        portable_out = false;
        return false;
    }
    return true;
}

template<class Work>
void run_load_workers(std::size_t count, Work work) {
    std::vector<std::future<void>> workers;
    workers.reserve(count - 1u);
    for (std::size_t i = 1u; i < count; ++i) {
        workers.push_back(std::async(std::launch::async | std::launch::deferred, work, i));
    }
    work(0u);
    for (auto& worker : workers) worker.get();
}

void drop_file_page_cache(const std::string& path, off_t offset = 0, off_t length = 0) noexcept {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    (void)::posix_fadvise(fd, offset, length, POSIX_FADV_DONTNEED);
    ::close(fd);
}

}

bool defer_ple_prefetch(const PleGeometry& geometry) noexcept {
    constexpr std::uint64_t threshold = 12ull << 30;
    const std::uint64_t row_bytes = (static_cast<std::uint64_t>(geometry.row_width) + 1u) / 2u + 2u;
    return geometry.padded_rows >= (threshold + row_bytes - 1u) / row_bytes;
}

std::optional<std::uint64_t> parse_mem_available_bytes(
    std::string_view meminfo) noexcept {
    std::size_t pos = 0;
    while (pos < meminfo.size()) {
        const std::size_t nl = meminfo.find('\n', pos);
        const std::string_view line = meminfo.substr(
            pos, nl == std::string_view::npos ? meminfo.size() - pos : nl - pos);
        if (line.rfind("MemAvailable:", 0) == 0) {
            std::size_t cur = 13u;
            while (cur < line.size() && (line[cur] == ' ' || line[cur] == '\t')) ++cur;
            std::uint64_t kb = 0;
            const auto parsed =
                std::from_chars(line.data() + cur, line.data() + line.size(), kb);
            if (parsed.ec != std::errc{} || parsed.ptr == line.data() + cur) {
                return std::nullopt;
            }
            if (kb > std::numeric_limits<std::uint64_t>::max() / 1024ULL) {
                return std::nullopt;
            }
            return kb * 1024ULL;
        }
        if (nl == std::string_view::npos) break;
        pos = nl + 1u;
    }
    return std::nullopt;
}

bool should_prefault_ple_table(std::uint64_t table_bytes,
                               std::uint64_t mem_available_bytes) noexcept {
    if (table_bytes == 0u) return false;
    const std::uint64_t margin = ple_prefault_safety_margin_bytes(table_bytes);
    if (table_bytes > std::numeric_limits<std::uint64_t>::max() - margin) return false;
    return mem_available_bytes >= table_bytes + margin;
}

bool ple_prefault_enabled() noexcept {
    const auto& tuning = shelf::core::process_runtime_tuning();
    if (tuning.ple_prefault.has_value()) return *tuning.ple_prefault;
    const char* value = std::getenv("SHELF_PLE_PREFAULT");
    if (value == nullptr || *value == '\0') return true;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "no") != 0;
}

bool ple_gpu_gather_enabled() noexcept {
    const char* value = std::getenv("SHELF_PLE_GPU_GATHER");
    if (value == nullptr || *value == '\0') return true;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "no") != 0;
}

PleTable::PinnedHostMapping::~PinnedHostMapping() noexcept {
    release();
}

PleTable::PinnedHostMapping::PinnedHostMapping(PinnedHostMapping&& other) noexcept {
    *this = std::move(other);
}

PleTable::PinnedHostMapping& PleTable::PinnedHostMapping::operator=(
    PinnedHostMapping&& other) noexcept {
    if (this != &other) {
        std::swap(host, other.host);
        std::swap(device, other.device);
        std::swap(bytes, other.bytes);
        std::swap(owner_device, other.owner_device);
        std::swap(registered, other.registered);
        std::swap(hip_malloc, other.hip_malloc);
        std::swap(portable, other.portable);
        other.release();
    }
    return *this;
}

bool PleTable::PinnedHostMapping::allocate(std::size_t payload) noexcept {
    if (payload == 0 || payload > std::numeric_limits<std::size_t>::max() - kHugePageBytes)
        return false;
    const std::size_t used = align_up(payload, kPageBytes);
    const std::size_t reserved = align_up(used, used >= kHugePageBytes ? kHugePageBytes : kPageBytes);
    void* ptr = ::mmap(nullptr, reserved, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return false;
    if (used < reserved && ::munmap(static_cast<std::uint8_t*>(ptr) + used, reserved - used) != 0) {
        (void)::munmap(ptr, reserved);
        return false;
    }
    if (used >= kHugePageBytes) (void)::madvise(ptr, used, MADV_HUGEPAGE);
    host = ptr;
    bytes = used;
    return true;
}

bool PleTable::PinnedHostMapping::map_shared_fd(int fd, std::size_t offset, std::size_t payload,
                                                bool writable) noexcept {
    if (fd < 0 || payload == 0 || (offset % kPageBytes) != 0u ||
        payload > std::numeric_limits<std::size_t>::max() - kPageBytes) {
        return false;
    }
    const std::size_t used = align_up(payload, kPageBytes);
    const int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
    void* ptr = ::mmap(nullptr, used, prot, MAP_SHARED, fd, static_cast<off_t>(offset));
    if (ptr == MAP_FAILED) return false;
    host = ptr;
    bytes = used;
    return true;
}

bool PleTable::PinnedHostMapping::register_mapped() noexcept {
    device = nullptr;
    portable = false;
    if (host == nullptr || bytes == 0u) return false;
    owner_device = current_hip_device();
    if (owner_device < 0) return false;
    hipError_t err = hipHostRegister(
        host, bytes, hipHostRegisterMapped | hipHostRegisterPortable);
    if (err == hipSuccess) {
        portable = true;
    } else {
        (void)hipGetLastError();
        err = hipHostRegister(host, bytes, hipHostRegisterMapped);
        if (err != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    registered = true;
    err = hipHostGetDevicePointer(&device, host, 0);
    if (err != hipSuccess || device == nullptr) {
        (void)hipGetLastError();
        if (hipHostUnregister(host) == hipSuccess) registered = false;
        device = nullptr;
        portable = false;
        return false;
    }
    return true;
}

void* PleTable::PinnedHostMapping::current_device_pointer() const noexcept {
    void* ptr = nullptr;
    const hipError_t err = hipHostGetDevicePointer(&ptr, host, 0);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        ptr = nullptr;
    }
    return ptr;
}

void PleTable::PinnedHostMapping::release() noexcept {
    if (host == nullptr) return;
    std::optional<gpu::ScopedDevice> device_guard;
    if ((registered || hip_malloc) && current_hip_device() != owner_device) {
        auto guard = gpu::ScopedDevice::create(owner_device);
        if (guard.ok()) device_guard.emplace(guard.release());
    }
    if (hip_malloc) {
        if (host != nullptr) {
            shelf::gpu::discard_cleanup_result(hipHostFree(host));
        }
    } else {
        if (registered && host != nullptr) {
            const hipError_t error = hipHostUnregister(host);
            if (error != hipSuccess && error != hipErrorHostMemoryNotRegistered &&
                error != hipErrorDeinitialized) {
                std::fprintf(stderr, "PLE hipHostUnregister: %s\n", hipGetErrorString(error));
                return;
            }
        }
        if (host != nullptr && bytes > 0u) {
            (void)::munmap(host, bytes);
        }
    }
    host = nullptr;
    device = nullptr;
    bytes = 0u;
    registered = false;
    hip_malloc = false;
    portable = false;
}

void PleTable::FreeDeleter::operator()(void* p) const noexcept {
    std::free(p);
}

Result<PleTable> PleTable::load_ngram(const std::string& root,
                                      const PleGeometry& geometry) {
    namespace nq = shelf::quantization::ngram;
    std::ifstream input(root + "/ngram_manifest.json");
    if (!input) return Status::invalid_argument("cannot open ngram manifest", __FILE__, __LINE__);
    std::string json((std::istreambuf_iterator<char>(input)), {});
    auto manifest = nq::parse_manifest(json);
    if (!manifest.ok()) return manifest.status();
    auto valid = nq::validate_bundle(root, manifest.value());
    if (!valid.ok()) return valid;
    const auto& sizes = geometry.head_vocab_sizes;
    const auto& offsets = geometry.head_offsets;
    if (manifest.value().tables.size() != sizes.size() ||
        manifest.value().tables.size() != offsets.size()) {
        return Status::invalid_argument("ngram PLE geometry differs from the resolved geometry",
                                        __FILE__, __LINE__);
    }
    PleTable result;
    result.format_ = TableFormat::Ngram;
    result.row_width_ = geometry.row_width;
    result.ngram_size_ = geometry.ngram_size;
    result.heads_per_ngram_ = geometry.heads_per_ngram;
    result.eos_token_id_ = geometry.eos_token_id;
    result.head_offsets_ = offsets;
    result.head_vocab_sizes_ = sizes;
    result.layer_multipliers_ = geometry.layer_multipliers;
    result.rows_ = static_cast<std::uint64_t>(offsets.back() + sizes.back());
    result.shard_count_ = static_cast<std::uint32_t>(sizes.size());
    result.ngram_ = std::make_shared<NgramState>();
    result.ngram_->heads.resize(sizes.size());
    std::size_t max_row_bytes = 0;
    std::vector<std::string> shard_paths(sizes.size());
    std::uint64_t total_file_bytes = 0u;
    for (const auto& t : manifest.value().tables) {
        if (t.head >= result.ngram_->heads.size() ||
            t.layer != static_cast<std::size_t>(geometry.layer) ||
            t.ngram_order != 2u + t.head / geometry.heads_per_ngram ||
            t.dim != static_cast<std::size_t>(result.row_width_) ||
            t.rows != static_cast<std::size_t>(sizes[t.head]) ||
            result.ngram_->heads[t.head].reader) {
            return Status::invalid_argument("ngram PLE table differs from the resolved geometry",
                                            __FILE__, __LINE__);
        }
        const std::string shard_path = (std::filesystem::path(root) / t.shard).string();
        auto opened = io::SafetensorsReader::open(shard_path);
        if (!opened.ok()) return opened.status();
        auto& head = result.ngram_->heads[t.head];
        head.reader = std::make_unique<io::SafetensorsReader>(opened.release());
        shard_paths[t.head] = shard_path;
        total_file_bytes += head.reader->file_size();
        std::size_t bytes = 0;
        auto codes = head.reader->tensor_data(t.codes_tensor, bytes);
        if (!codes.ok()) return codes.status();
        head.codes = static_cast<const std::uint8_t*>(codes.value());
        auto scales = head.reader->tensor_data(t.scale_tensor, bytes);
        if (!scales.ok()) return scales.status();
        head.scales = static_cast<const std::uint8_t*>(scales.value());
        std::size_t book_bytes = 0u;
        if (!t.codebook_tensor.empty()) {
            auto book = head.reader->tensor_data(t.codebook_tensor, book_bytes);
            if (!book.ok()) return book.status();
            head.codebook.resize(1u << t.bits);
            std::memcpy(head.codebook.data(), book.value(), book_bytes);
        }
        head.rows = t.rows;
        head.bits = t.bits;
        head.width = nq::row_bytes(t.dim, t.bits).value();
        head.scale_bytes = nq::scale_count(t.dim, t.bits).value() * 2u;
        const std::size_t stride = head.width + head.scale_bytes;
        max_row_bytes = std::max(max_row_bytes, stride);
        result.payload_bytes_ += t.rows * stride + book_bytes;
    }
    result.ngram_->capacity = ple_hot_cache_bytes() / max_row_bytes / kHotBlockRows;

    const bool do_prefault = can_prefault(total_file_bytes);
    const int shared_fd = shared_ple_fd_from_env();
    const int device = (do_prefault || shared_fd >= 0) && ple_gpu_gather_enabled()
        ? current_hip_device()
        : -1;
    if (device >= 0 && !result.ngram_->heads.empty()) {
        const std::size_t head_count = result.ngram_->heads.size();
        std::vector<std::size_t> head_offsets_bytes(head_count, 0u);
        std::vector<std::size_t> head_strides(head_count, 0u);
        std::size_t total_packed_bytes = 0u;
        bool overflow = false;
        for (std::size_t h = 0u; h < head_count; ++h) {
            const auto& head = result.ngram_->heads[h];
            const std::size_t stride = head.width + head.scale_bytes;
            if (head.rows > (std::numeric_limits<std::size_t>::max() - 63u) / stride) {
                overflow = true;
                break;
            }
            const std::size_t span = align_up(head.rows * stride, 64u);
            if (span > std::numeric_limits<std::size_t>::max() - total_packed_bytes) {
                overflow = true;
                break;
            }
            head_offsets_bytes[h] = total_packed_bytes;
            head_strides[h] = stride;
            total_packed_bytes += span;
        }
        auto repack_into = [&](std::uint8_t* dst_base) {
            const std::size_t max_workers = total_packed_bytes >= (8ULL << 30) ? 4u : 16u;
            const std::size_t worker_count = std::min<std::size_t>(max_workers, head_count);
            run_load_workers(worker_count, [&](std::size_t w) {
                for (std::size_t h = w; h < head_count; h += worker_count) {
                    const auto& head = result.ngram_->heads[h];
                    const std::size_t width = head.width;
                    const std::size_t scale_bytes = head.scale_bytes;
                    const std::size_t stride = head_strides[h];
                    std::uint8_t* dst = dst_base + head_offsets_bytes[h];
                    const std::uint8_t* src_codes = head.codes;
                    const std::uint8_t* src_scales = head.scales;
                    for (std::size_t r = 0u; r < head.rows; ++r) {
                        std::memcpy(dst, src_codes, width);
                        std::memcpy(dst + width, src_scales, scale_bytes);
                        dst += stride;
                        src_codes += width;
                        src_scales += scale_bytes;
                    }
                    if (total_packed_bytes >= (8ULL << 30)) {
                        (void)head.reader->advise_dontneed();
                        drop_file_page_cache(shard_paths[h]);
                    }
                }
            });
        };
        PinnedHostMapping table_map;
        bool registered_ok = false;
        if (!overflow && shared_fd >= 0 &&
            total_packed_bytes <= static_cast<std::size_t>(std::numeric_limits<off_t>::max()) - 2u * kPageBytes) {
            const std::size_t used = align_up(total_packed_bytes, kPageBytes);
            std::uint64_t manifest_hash = 14695981039346656037ULL;
            manifest_hash = fnv1a_64_mix(manifest_hash, root.data(), root.size());
            manifest_hash = fnv1a_64_mix(manifest_hash, json.data(), json.size());
            manifest_hash = fnv1a_64_mix(manifest_hash, &total_packed_bytes, sizeof(total_packed_bytes));
            manifest_hash = fnv1a_64_mix(manifest_hash, &head_count, sizeof(head_count));
            ScopedFlock lock(shared_fd);
            if (lock.locked) {
                struct stat st{};
                PleSharedHeader hdr{};
                const bool valid_stat = ::fstat(shared_fd, &st) == 0;
                const bool has_hdr = valid_stat && st.st_size >= static_cast<off_t>(sizeof(hdr)) &&
                    pread_exact(shared_fd, &hdr, sizeof(hdr), 0);
                if (has_hdr && hdr.magic == kPleSharedMagic && hdr.version == kPleSharedVersion &&
                    hdr.ready == 1u && hdr.payload_bytes == used &&
                    st.st_size == static_cast<off_t>(kPleSharedDataOffset + used) &&
                    hdr.manifest_hash == manifest_hash && hdr.head_count == head_count) {
                    lock.unlock();
                    if (table_map.map_shared_fd(shared_fd, kPleSharedDataOffset, total_packed_bytes, true)) {
                        if (table_map.register_mapped()) {
                            registered_ok = true;
                        } else {
                            table_map.release();
                        }
                    }
                } else if (do_prefault && valid_stat && (st.st_size == 0 || (has_hdr && hdr.ready == 0u))) {
                    const off_t total_fd_bytes = static_cast<off_t>(kPleSharedDataOffset + used);
                    if (::ftruncate(shared_fd, total_fd_bytes) == 0 &&
                        table_map.map_shared_fd(shared_fd, kPleSharedDataOffset, total_packed_bytes, true)) {
                        repack_into(static_cast<std::uint8_t*>(table_map.host));
                        PleSharedHeader ready_hdr{};
                        ready_hdr.magic = kPleSharedMagic;
                        ready_hdr.version = kPleSharedVersion;
                        ready_hdr.payload_bytes = used;
                        ready_hdr.manifest_hash = manifest_hash;
                        ready_hdr.head_count = static_cast<std::uint32_t>(head_count);
                        const std::uint32_t ready = 1u;
                        const bool wrote = pwrite_exact(shared_fd, &ready_hdr, sizeof(ready_hdr), 0) &&
                            pwrite_exact(shared_fd, &ready, sizeof(ready), offsetof(PleSharedHeader, ready));
                        lock.unlock();
                        if (wrote && table_map.register_mapped()) {
                            registered_ok = true;
                        } else {
                            table_map.release();
                        }
                    }
                }
            }
        }
        if (!registered_ok && !overflow && do_prefault && table_map.allocate(total_packed_bytes)) {
            repack_into(static_cast<std::uint8_t*>(table_map.host));
            registered_ok = table_map.register_mapped();
            if (!registered_ok) table_map.release();
        }
        if (registered_ok) {
            auto* dst_base = static_cast<std::uint8_t*>(table_map.host);

            const std::size_t desc_bytes =
                head_count * sizeof(shelf::kernel::PleGatherNgramHead);
            void* desc_host = nullptr;
            void* desc_dev = nullptr;
            bool desc_portable = false;
            if (allocate_mapped_small(desc_bytes, desc_host, desc_dev, desc_portable)) {
                PinnedHostMapping heads_map;
                heads_map.host = desc_host;
                heads_map.device = desc_dev;
                heads_map.bytes = desc_bytes;
                heads_map.owner_device = device;
                heads_map.hip_malloc = true;
                heads_map.portable = desc_portable;

                auto* descs = static_cast<shelf::kernel::PleGatherNgramHead*>(desc_host);
                const auto* dev_bytes = static_cast<const std::uint8_t*>(table_map.device);
                bool all_4bit = true;
                for (std::size_t h = 0u; h < head_count; ++h) {
                    auto& head = result.ngram_->heads[h];
                    shelf::kernel::PleGatherNgramHead d{};
                    d.codes = dev_bytes + head_offsets_bytes[h];
                    d.scales = nullptr;
                    d.rows = head.rows;
                    d.row_bytes = static_cast<std::uint32_t>(head.width);
                    d.interleaved_stride = static_cast<std::uint32_t>(head_strides[h]);
                    d.bits = head.bits;
                    d.scale_bytes = static_cast<std::uint32_t>(head.scale_bytes);
                    if (head.bits != 4u) all_4bit = false;
                    for (std::size_t c = 0u; c < head.codebook.size() &&
                                            c < shelf::kernel::kPleGatherMaxCodebook;
                         ++c) {
                        d.codebook[c] =
                            static_cast<float>(std::bit_cast<_Float16>(head.codebook[c]));
                    }
                    descs[h] = d;
                    head.codes = dst_base + head_offsets_bytes[h];
                    head.scales = nullptr;
                    head.interleaved_stride = head_strides[h];
                    head.reader.reset();
                    drop_file_page_cache(shard_paths[h]);
                }
                result.ngram_->pinned_table = std::move(table_map);
                result.ngram_->pinned_heads = std::move(heads_map);
                result.ngram_->head_offsets_bytes = std::move(head_offsets_bytes);
                result.ngram_->all_heads_4bit = all_4bit;
                result.prefaulted_ = true;
                result.gather_portable_ =
                    result.ngram_->pinned_table.portable && result.ngram_->pinned_heads.portable;
                result.gather_device_ = device;
                result.device_views_ = std::make_shared<DeviceViewCache>();
                return result;
            }
        }
    }

    if (do_prefault && !result.ngram_->heads.empty()) {
        const std::size_t worker_count =
            std::min<std::size_t>(16u, result.ngram_->heads.size());
        std::vector<std::uint8_t> worker_ok(worker_count, 1u);
        run_load_workers(worker_count, [&](std::size_t worker) {
            for (std::size_t h = worker; h < result.ngram_->heads.size();
                 h += worker_count) {
                const auto& reader = result.ngram_->heads[h].reader;
                if (!reader) continue;
                (void)reader->advise_willneed();
                if (!reader->populate_read().ok()) {
                    worker_ok[worker] = 0u;
                }
                (void)reader->advise_random();
            }
        });
        bool all_ok = true;
        for (std::uint8_t ok : worker_ok) {
            if (ok == 0u) all_ok = false;
        }
        result.prefaulted_ = all_ok;
    } else {
        for (const auto& head : result.ngram_->heads) {
            if (head.reader) (void)head.reader->advise_random();
        }
        result.prefaulted_ = false;
    }
    return result;
}

Result<PleTable> PleTable::load_index_shards(const std::string& model_dir,
                                             const PleGeometry& geometry) {
    if (geometry.split_ngram_parts == 0u || geometry.padded_rows == 0u) {
        return Status::invalid_argument("FP8 PLE geometry is incomplete", __FILE__,
                                        __LINE__);
    }
    const std::string prefix = "model.language_model.layers." +
                               std::to_string(geometry.layer) +
                               ".ple.ple_embedding.";
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream index_file(index_path);
    if (!index_file.is_open()) {
        return Status::invalid_argument("PLE table index is missing", __FILE__, __LINE__);
    }
    nlohmann::json index;
    try {
        index_file >> index;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            (std::string("bad PLE index: ") + e.what()).c_str(), __FILE__, __LINE__);
    }
    if (!index.contains("weight_map") || !index["weight_map"].is_object()) {
        return Status::invalid_argument("PLE index has no weight_map", __FILE__, __LINE__);
    }
    const auto& weight_map = index["weight_map"];
    const std::string shard_prefix = prefix + "ngram_embedding.shard_";
    std::map<std::uint32_t, std::string> shards;
    for (auto it = weight_map.begin(); it != weight_map.end(); ++it) {
        const std::string name = it.key();
        if (name.size() < shard_prefix.size() + 7u ||
            name.compare(0, shard_prefix.size(), shard_prefix) != 0 ||
            name.compare(name.size() - 7u, 7u, ".weight") != 0) {
            continue;
        }
        const std::string digits =
            name.substr(shard_prefix.size(), name.size() - shard_prefix.size() - 7u);
        std::uint32_t id;
        const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() ||
            !shards.emplace(id, name).second)
            return Status::invalid_argument("invalid PLE shard index", __FILE__, __LINE__);
    }
    if (shards.empty() || shards.size() != geometry.split_ngram_parts) {
        return Status::invalid_argument("PLE shard count differs from split_ngram_parts",
                                        __FILE__, __LINE__);
    }
    PleTable table;
    table.rows_ = geometry.padded_rows;
    table.row_width_ = geometry.row_width;
    table.shard_count_ = static_cast<std::uint32_t>(shards.size());
    table.ngram_size_ = geometry.ngram_size;
    table.heads_per_ngram_ = geometry.heads_per_ngram;
    table.eos_token_id_ = geometry.eos_token_id;
    table.head_offsets_ = geometry.head_offsets;
    table.head_vocab_sizes_ = geometry.head_vocab_sizes;
    table.layer_multipliers_ = geometry.layer_multipliers;

    std::map<std::string, std::unique_ptr<shelf::io::SafetensorsReader>> readers;
    std::mutex readers_mutex;
    auto reader_for = [&](const std::string& shard)
        -> Result<const shelf::io::SafetensorsReader*> {
        std::lock_guard<std::mutex> lock(readers_mutex);
        auto it = readers.find(shard);
        if (it != readers.end()) return it->second.get();
        auto opened = shelf::io::SafetensorsReader::open(model_dir + "/" + shard);
        if (!opened.ok()) return opened.status();
        auto inserted = readers.emplace(
            shard, std::make_unique<shelf::io::SafetensorsReader>(opened.release()));
        return inserted.first->second.get();
    };

    auto first_shard_it = weight_map.find(shards.begin()->second);
    if (first_shard_it == weight_map.end() || !first_shard_it.value().is_string()) {
        return Status::invalid_argument("PLE shard is missing from the index", __FILE__,
                                        __LINE__);
    }
    auto first_reader = reader_for(first_shard_it.value().get<std::string>());
    if (!first_reader.ok()) return first_reader.status();
    auto first_spec = first_reader.value()->tensor_spec(shards.begin()->second);
    if (!first_spec.ok() || first_spec.value().shape.size() != 2u ||
        first_spec.value().shape[1] != table.row_width_) {
        return Status::invalid_argument("PLE shard shape is invalid", __FILE__, __LINE__);
    }
    const shelf::io::SType source_dtype = first_spec.value().dtype;
    table.shard_rows_ = static_cast<std::uint32_t>(first_spec.value().shape[0]);
    if (table.shard_rows_ == 0u ||
        static_cast<std::uint64_t>(table.shard_rows_) * table.shard_count_ != table.rows_) {
        return Status::invalid_argument(
            "PLE shard rows do not cover the padded row count", __FILE__, __LINE__);
    }
    if (source_dtype == shelf::io::SType::BF16) {
        return Status::unsupported(
            "BF16 PLE tables require online INT6 quantization, which is disabled",
            __FILE__, __LINE__);
    }
    if (source_dtype != shelf::io::SType::F8_E4M3) {
        return Status::unsupported("PLE shards are not FP8 E4M3", __FILE__, __LINE__);
    }
    table.format_ = TableFormat::Fp8E4M3;
    table.row_bytes_ = table.row_width_;

    {
        auto scale_name = prefix + "ngram_embedding.weight_scale";
        auto scale_it = weight_map.find(scale_name);
        if (scale_it == weight_map.end() || !scale_it.value().is_string()) {
            return Status::invalid_argument("PLE FP8 weight_scale is missing", __FILE__,
                                            __LINE__);
        }
        auto scale_reader = reader_for(scale_it.value().get<std::string>());
        if (!scale_reader.ok()) return scale_reader.status();
        auto scale_spec = scale_reader.value()->tensor_spec(scale_name);
        if (!scale_spec.ok() || scale_spec.value().dtype != shelf::io::SType::BF16) {
            return Status::invalid_argument("PLE FP8 weight_scale is not BF16", __FILE__,
                                            __LINE__);
        }
        std::size_t scale_bytes = 0;
        auto scale_data = scale_reader.value()->tensor_data(scale_name, scale_bytes);
        if (!scale_data.ok() || scale_bytes != 2u) {
            return Status::invalid_argument("PLE FP8 weight_scale size is invalid", __FILE__,
                                            __LINE__);
        }
        std::uint16_t scale_bits;
        std::memcpy(&scale_bits, scale_data.value(), sizeof(scale_bits));
        table.fp8_scale_ = bf16_bits_to_f32(scale_bits);
    }

    if (table.rows_ > std::numeric_limits<std::size_t>::max() / table.row_bytes_) {
        return Status::insufficient_memory("FP8 PLE table exceeds address space", __FILE__, __LINE__);
    }
    const std::uint64_t total_payload_u64 =
        static_cast<std::uint64_t>(table.shard_count_) * table.shard_rows_ * table.row_bytes_;
    if (total_payload_u64 == 0u ||
        total_payload_u64 > std::numeric_limits<std::size_t>::max() - kHugePageBytes) {
        return Status::insufficient_memory("cannot allocate FP8 PLE table", __FILE__, __LINE__);
    }
    const std::size_t total_payload = static_cast<std::size_t>(total_payload_u64);
    const int device = ple_gpu_gather_enabled() && can_prefault(total_payload)
        ? current_hip_device() : -1;
    if (device >= 0) table.fp8_mapping_.allocate(total_payload);
    auto* fp8_base = static_cast<std::uint8_t*>(table.fp8_mapping_.host);
    if (fp8_base == nullptr) table.shards_.resize(table.shard_count_);

    const std::size_t shard_bytes =
        static_cast<std::size_t>(table.shard_rows_) * table.row_bytes_;
    std::vector<std::pair<std::string, off_t>> copied_ranges;
    if (fp8_base != nullptr) copied_ranges.resize(table.shard_count_);
    auto load_shard = [&](std::uint32_t id) -> Status {
        auto name_it = shards.find(id);
        if (name_it == shards.end()) {
            return Status::invalid_argument("PLE shard index is not contiguous",
                                            __FILE__, __LINE__);
        }
        auto shard_it = weight_map.find(name_it->second);
        if (shard_it == weight_map.end() || !shard_it.value().is_string()) {
            return Status::invalid_argument("PLE shard is missing from the index",
                                            __FILE__, __LINE__);
        }
        const std::string shard_file = shard_it.value().get<std::string>();
        auto reader = reader_for(shard_file);
        if (!reader.ok()) return reader.status();
        auto spec = reader.value()->tensor_spec(name_it->second);
        if (!spec.ok() || spec.value().dtype != source_dtype ||
            spec.value().shape.size() != 2u ||
            spec.value().shape[0] != table.shard_rows_ ||
            spec.value().shape[1] != table.row_width_) {
            return Status::invalid_argument("PLE shard shape is invalid", __FILE__,
                                            __LINE__);
        }
        std::size_t bytes = 0;
        auto data = reader.value()->tensor_data(name_it->second, bytes);
        if (!data.ok()) return data.status();
        if (bytes != shard_bytes) {
            return Status::invalid_argument("PLE shard byte count is invalid", __FILE__,
                                            __LINE__);
        }
        if (fp8_base != nullptr) {
            copied_ranges[id] = {model_dir + "/" + shard_file,
                                 static_cast<off_t>(reader.value()->data_base_offset() + spec.value().data_begin)};
            std::memcpy(fp8_base + static_cast<std::size_t>(id) * shard_bytes, data.value(), bytes);
        } else {
            void* memory = nullptr;
            if (::posix_memalign(&memory, 64u, bytes) != 0)
                return Status::insufficient_memory("cannot allocate PLE shard", __FILE__, __LINE__);
            table.shards_[id].data.reset(static_cast<std::uint8_t*>(memory));
            table.shards_[id].bytes = bytes;
            std::memcpy(memory, data.value(), bytes);
        }
        return Status::make_ok();
    };
    const std::uint32_t worker_count =
        std::min<std::uint32_t>(16u, table.shard_count_);
    std::vector<Status> errors(worker_count, Status::make_ok());
    run_load_workers(worker_count, [&](std::uint32_t worker) {
        for (std::uint32_t id = worker; id < table.shard_count_; id += worker_count) {
            Status status = load_shard(id);
            if (!status.ok()) {
                errors[worker] = status;
                return;
            }
        }
    });
    for (const Status& error : errors) {
        if (!error.ok()) return error;
    }
    table.payload_bytes_ = total_payload_u64;

    readers.clear();
    for (const auto& [path, offset] : copied_ranges)
        drop_file_page_cache(path, offset, static_cast<off_t>(shard_bytes));

    if (fp8_base != nullptr) {
        if (table.fp8_mapping_.register_mapped()) {
            bool bias_ok = true;
            bool bias_portable = true;
            if (!table.head_bias_f16_.empty()) {
                const std::size_t bias_bytes =
                    table.head_bias_f16_.size() * sizeof(std::uint16_t);
                void* bh = nullptr;
                void* bd = nullptr;
                if (allocate_mapped_small(bias_bytes, bh, bd, bias_portable)) {
                    std::memcpy(bh, table.head_bias_f16_.data(), bias_bytes);
                    table.fp8_bias_mapping_.host = bh;
                    table.fp8_bias_mapping_.device = bd;
                    table.fp8_bias_mapping_.bytes = bias_bytes;
                    table.fp8_bias_mapping_.owner_device = device;
                    table.fp8_bias_mapping_.hip_malloc = true;
                    table.fp8_bias_mapping_.portable = bias_portable;
                } else {
                    bias_ok = false;
                }
            }
            if (bias_ok) {
                table.gather_portable_ = table.fp8_mapping_.portable && bias_portable;
                table.gather_device_ = device;
                table.device_views_ = std::make_shared<DeviceViewCache>();
            } else {
                const auto err = hipHostUnregister(table.fp8_mapping_.host);
                if (err != hipSuccess)
                    return Status::hip_error("PLE hipHostUnregister", hipGetErrorString(err), __FILE__, __LINE__);
                table.fp8_mapping_.device = nullptr;
                table.fp8_mapping_.registered = false;
                table.fp8_mapping_.portable = false;
            }
        }
    }
    return table;
}

Result<PleTable> PleTable::load(const std::string& model_dir,
                                const PleGeometry& geometry) {
    Status valid = validate_ple_geometry(geometry);
    if (!valid.ok()) return valid;
    const char* ple_dir_env = std::getenv("SHELF_PLE_DIR");
    const std::string root_dir =
        (ple_dir_env != nullptr && ple_dir_env[0] != '\0') ? std::string(ple_dir_env) : model_dir;
    const std::string manifest_path = root_dir + "/ngram_manifest.json";
    std::error_code manifest_error;
    const auto manifest_status = std::filesystem::symlink_status(manifest_path, manifest_error);
    if (manifest_error && manifest_error != std::errc::no_such_file_or_directory) {
        return Status::invalid_argument(manifest_error.message().c_str(), __FILE__, __LINE__)
            .with_context(manifest_path);
    }
    if (manifest_status.type() != std::filesystem::file_type::not_found) {
        auto loaded = load_ngram(root_dir, geometry);
        if (!loaded.ok()) return loaded.status().with_context(manifest_path);
        return loaded;
    }
    const std::string path = root_dir + "/ngram_embedding.safetensors";
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno != ENOENT) {
            return Status::invalid_argument(std::strerror(errno), __FILE__, __LINE__)
                .with_context(path);
        }
        auto loaded = load_index_shards(root_dir, geometry);
        if (!loaded.ok()) {
            return loaded.status().with_context(root_dir + "/model.safetensors.index.json");
        }
        return loaded;
    }
    ::close(fd);
    return Status::unsupported(
        "EXL3 PLE tables are not supported. Install Ngram4, Ngram5, Ngram6, or Ngram8 table shards "
        "and ngram_manifest.json in the model directory.", __FILE__, __LINE__)
        .with_context(path);
}

Result<std::shared_ptr<const PleTable>> PleTable::load_shared(
    const std::string& model_dir, const PleGeometry& geometry) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<const PleTable>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    const char* ple_dir_env = std::getenv("SHELF_PLE_DIR");
    const std::string cache_key =
        (ple_dir_env != nullptr && ple_dir_env[0] != '\0') ? std::string(ple_dir_env) : model_dir;
    auto& entry = cache[model_dir + '\0' + cache_key];
    if (auto existing = entry.lock()) return existing;
    if (defer_ple_prefetch(geometry) && ple_gpu_gather_enabled() && ple_prefault_enabled() &&
        ple_hot_cache_bytes() == 0u) {
        std::error_code ec;
        for (std::filesystem::directory_iterator it(model_dir, ec), end;
             !ec && it != end; it.increment(ec)) {
            const auto& path = it->path();
            const auto name = path.filename().string();
            if (name == "model.safetensors" ||
                (name.starts_with("model-") && name.ends_with(".safetensors"))) {
                if (it->is_regular_file(ec)) drop_file_page_cache(path.string());
            }
        }
    }
    auto loaded = load(model_dir, geometry);
    if (!loaded.ok()) return loaded.status();
    auto table = std::make_shared<const PleTable>(loaded.release());
    entry = table;
    return table;
}

std::uint64_t PleTable::host_bytes() const noexcept {
    if (ngram_) {
        std::lock_guard<std::mutex> lock(ngram_->mutex);
        if (ngram_->capacity == 0u) return payload_bytes_;
        std::uint64_t bytes = 0;
        for (const auto& head : ngram_->heads) bytes += head.codebook.size() * 2u;
        for (const auto& block : ngram_->blocks) bytes += block.data.capacity();
        return bytes;
    }
    return payload_bytes_;
}

std::size_t PleTable::cached_blocks() const noexcept {
    if (!ngram_) return 0u;
    std::lock_guard<std::mutex> lock(ngram_->mutex);
    return ngram_->blocks.size();
}

const std::uint8_t* PleTable::row_ptr(std::uint64_t row) const noexcept {
    if (row >= rows_ || row_bytes_ == 0u) return nullptr;
    if (fp8_mapping_.host != nullptr) {
        return static_cast<const std::uint8_t*>(fp8_mapping_.host) +
               static_cast<std::size_t>(row) * row_bytes_;
    }
    if (shard_rows_ == 0u) return nullptr;
    const std::uint64_t shard = row / shard_rows_;
    const std::uint64_t local = row % shard_rows_;
    if (shard >= shards_.size()) return nullptr;
    return shards_[static_cast<std::size_t>(shard)].data.get() +
           static_cast<std::size_t>(local) * row_bytes_;
}

std::size_t PleTable::head_for_row(std::uint64_t row) const noexcept {
    const std::size_t heads = head_offsets_.size();
    if (heads == 0u) return 0u;
    auto upper = std::upper_bound(head_offsets_.begin(), head_offsets_.end(),
                                  static_cast<std::int64_t>(row));
    std::size_t head = 0u;
    if (upper != head_offsets_.begin()) {
        head = static_cast<std::size_t>(upper - head_offsets_.begin() - 1);
    }
    if (head >= heads) head = heads - 1u;
    return head;
}

Result<std::vector<float>> PleTable::decode_row(std::uint64_t row,
                                                bool include_head_bias) const {
    std::vector<float> out(row_width_);
    auto status = decode_row_into(row, include_head_bias, out);
    if (!status.ok()) return status;
    return out;
}

Status PleTable::decode_row_into(std::uint64_t row, bool include_head_bias, std::span<float> out) const {
    if (ngram_) {
        if (row >= rows_) return Status::out_of_range("PLE row is out of range", __FILE__, __LINE__);
        auto& state = *ngram_;
        std::unique_lock<std::mutex> lock(state.mutex, std::defer_lock);
        const std::size_t h = head_for_row(row);
        const auto& head = state.heads[h];
        const std::size_t local = static_cast<std::size_t>(row - head_offsets_[h]);
        if (local >= head.rows)
            return Status::out_of_range("PLE head row is out of range", __FILE__, __LINE__);
        const std::size_t block = local / kHotBlockRows;
        const std::uint64_t key = (static_cast<std::uint64_t>(h) << 48u) | block;
        const std::uint8_t* codes = nullptr;
        const std::uint8_t* scale = nullptr;
        if (head.interleaved_stride != 0u) {
            codes = head.codes + local * head.interleaved_stride;
            scale = codes + head.width;
        } else {
            codes = head.codes + local * head.width;
            scale = head.scales + local * head.scale_bytes;
        }
        if (state.capacity != 0u) {
            lock.lock();
            auto found = state.index.find(key);
            if (found == state.index.end()) {
                std::size_t slot;
                if (state.blocks.size() < state.capacity) {
                    slot = state.blocks.size();
                    state.blocks.emplace_back();
                } else {
                    slot = state.next++ % state.capacity;
                    state.index.erase(state.blocks[slot].key);
                }
                auto& entry = state.blocks[slot];
                entry.key = key;
                const std::size_t first = block * kHotBlockRows;
                const std::size_t count = std::min<std::size_t>(kHotBlockRows, head.rows - first);
                entry.data.resize(count * (head.width + head.scale_bytes));
                std::memcpy(entry.data.data(), head.codes + first * head.width, count * head.width);
                std::memcpy(entry.data.data() + count * head.width, head.scales + first * head.scale_bytes, count * head.scale_bytes);
                state.index[key] = slot;
                found = state.index.find(key);
            }
            const auto& entry = state.blocks[found->second];
            const std::size_t first = block * kHotBlockRows;
            const std::size_t count = std::min<std::size_t>(kHotBlockRows, head.rows - first);
            const std::size_t within = local - first;
            codes = entry.data.data() + within * head.width;
            scale = entry.data.data() + count * head.width + within * head.scale_bytes;
        }
        const std::size_t scale_count = head.scale_bytes / 2u;
        std::array<std::uint16_t, 32> stack_scales{};
        std::vector<std::uint16_t> heap_scales;
        std::span<std::uint16_t> scale_words;
        if (scale_count <= stack_scales.size()) {
            scale_words = {stack_scales.data(), scale_count};
        } else {
            heap_scales.resize(scale_count);
            scale_words = heap_scales;
        }
        std::memcpy(scale_words.data(), scale, head.scale_bytes);
        return shelf::quantization::ngram::decode(
            {codes, head.width}, scale_words, head.codebook, head.bits, out);
    }
    const std::uint8_t* packed = row_ptr(row);
    if (packed == nullptr) {
        return Status::out_of_range("PLE row is out of range", __FILE__, __LINE__);
    }
    if (format_ == TableFormat::Fp8E4M3) {
        static const auto decoded = [] {
            std::array<float, 256> values;
            for (unsigned i = 0; i < values.size(); ++i)
                values[i] = shelf::quantization::codec::e4m3_decode_f32(static_cast<uint8_t>(i));
            return values;
        }();
        const std::size_t head = head_for_row(row);
        for (std::uint32_t i = 0; i < row_width_; ++i) {
            float value = decoded[packed[i]] * fp8_scale_;
            if (include_head_bias && !head_bias_f16_.empty())
                value += shelf::quantization::exl3::f32_from_f16_bits(
                    head_bias_f16_[head * row_width_ + i]);
            out[i] = value;
        }
        return Status::make_ok();
    }
    return Status::unsupported("PLE table format is not supported", __FILE__, __LINE__);
}

Result<std::vector<std::uint64_t>> PleTable::ngram_rows(
    const std::vector<std::int32_t>& history, std::size_t out_len) const {
    if (out_len == 0u || out_len > history.size()) {
        return Status::invalid_argument("PLE hash output length is invalid", __FILE__,
                                        __LINE__);
    }
    if (ngram_size_ < 2u || heads_per_ngram_ == 0u) {
        return Status::invalid_argument("PLE hash geometry is invalid", __FILE__, __LINE__);
    }
    const std::size_t head_count = head_offsets_.size();
    if (head_count != (ngram_size_ - 1u) * heads_per_ngram_) {
        return Status::invalid_argument("PLE head count differs from the hash geometry",
                                        __FILE__, __LINE__);
    }

    const std::size_t n = history.size();
    std::vector<std::uint64_t> rows;
    rows.reserve(out_len * head_count);
    const std::size_t first = n - out_len;
    for (std::size_t position = first; position < n; ++position) {
        for (std::uint32_t ngram = 2; ngram <= ngram_size_; ++ngram) {
            const std::size_t head_begin = (ngram - 2u) * heads_per_ngram_;
            const std::size_t head_end = head_begin + heads_per_ngram_;
            std::uint64_t mixed = 0u;
            for (std::uint32_t shift = 0; shift < ngram; ++shift) {
                std::int32_t token = eos_token_id_;
                if (position >= shift) {
                    bool in_segment = true;
                    for (std::size_t i = position - shift; i < position; ++i) {
                        if (history[i] == eos_token_id_) {
                            in_segment = false;
                            break;
                        }
                    }
                    if (in_segment) token = history[position - shift];
                }
                const std::uint64_t weighted =
                    static_cast<std::uint64_t>(static_cast<std::int64_t>(token)) *
                    static_cast<std::uint64_t>(layer_multipliers_[shift]);
                if (shift == 0u) mixed = weighted;
                else mixed ^= weighted;
            }
            for (std::size_t head = head_begin; head < head_end; ++head) {
                const std::int64_t size = head_vocab_sizes_[head];
                if (size <= 0) {
                    return Status::invalid_argument(
                        "PLE head vocab size is not positive", __FILE__, __LINE__);
                }
                std::int64_t remainder = static_cast<std::int64_t>(mixed) % size;
                if (remainder < 0) remainder += size;
                rows.push_back(static_cast<std::uint64_t>(head_offsets_[head]) +
                               static_cast<std::uint64_t>(remainder));
            }
        }
    }
    return rows;
}

Status PleTable::fill_row_ids_into(const std::vector<std::int32_t>& prefix_tail,
                                   std::span<const std::int32_t> tokens,
                                   std::span<std::uint64_t> out_row_ids) const {
    const std::size_t head_count = head_offsets_.size();
    if (tokens.empty()) {
        if (!out_row_ids.empty()) {
            return Status::invalid_argument("PLE row id output must be empty",
                                            __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (ngram_size_ < 2u || heads_per_ngram_ == 0u ||
        head_count != (ngram_size_ - 1u) * heads_per_ngram_) {
        return Status::invalid_argument("PLE hash geometry is invalid", __FILE__, __LINE__);
    }
    if (out_row_ids.size() != tokens.size() * head_count) {
        return Status::invalid_argument("PLE row id buffer size mismatch", __FILE__, __LINE__);
    }
    const std::size_t tail = std::min<std::size_t>(prefix_tail.size(), ngram_size_ - 1u);
    const std::int32_t* tail_ptr =
        tail != 0u ? (prefix_tail.data() + (prefix_tail.size() - tail)) : nullptr;
    const std::int32_t* tok_ptr = tokens.data();
    auto hist_at = [&](std::size_t idx) noexcept -> std::int32_t {
        return idx < tail ? tail_ptr[idx] : tok_ptr[idx - tail];
    };
    const bool local_for_ngram = (format_ == TableFormat::Ngram);
    std::uint64_t* dst = out_row_ids.data();
    const std::size_t total = tail + tokens.size();
    for (std::size_t position = tail; position < total; ++position) {
        for (std::uint32_t ngram = 2u; ngram <= ngram_size_; ++ngram) {
            const std::size_t head_begin = (ngram - 2u) * heads_per_ngram_;
            const std::size_t head_end = head_begin + heads_per_ngram_;
            std::uint64_t mixed = 0u;
            for (std::uint32_t shift = 0u; shift < ngram; ++shift) {
                std::int32_t token = eos_token_id_;
                if (position >= shift) {
                    bool in_segment = true;
                    for (std::size_t i = position - shift; i < position; ++i) {
                        if (hist_at(i) == eos_token_id_) {
                            in_segment = false;
                            break;
                        }
                    }
                    if (in_segment) token = hist_at(position - shift);
                }
                const std::uint64_t weighted =
                    static_cast<std::uint64_t>(static_cast<std::int64_t>(token)) *
                    static_cast<std::uint64_t>(layer_multipliers_[shift]);
                if (shift == 0u) mixed = weighted;
                else mixed ^= weighted;
            }
            for (std::size_t head = head_begin; head < head_end; ++head) {
                const std::int64_t size = head_vocab_sizes_[head];
                if (size <= 0) {
                    return Status::invalid_argument(
                        "PLE head vocab size is not positive", __FILE__, __LINE__);
                }
                std::int64_t remainder = static_cast<std::int64_t>(mixed) % size;
                if (remainder < 0) remainder += size;
                if (local_for_ngram) {
                    *dst++ = static_cast<std::uint64_t>(remainder);
                } else {
                    const std::uint64_t global_row =
                        static_cast<std::uint64_t>(head_offsets_[head]) +
                        static_cast<std::uint64_t>(remainder);
                    if (global_row >= rows_) {
                        return Status::out_of_range("PLE row is out of range",
                                                    __FILE__, __LINE__);
                    }
                    *dst++ = global_row;
                }
            }
        }
    }
    return Status::make_ok();
}

Result<PleTable::GpuGatherDeviceView> PleTable::resolve_gpu_gather_view(int device) const {
    if (!gpu_gather_ready_for_device(device)) {
        return Status::unsupported("PLE GPU gather is not enabled for device", __FILE__, __LINE__);
    }
    if (device == gather_device_) {
        GpuGatherDeviceView view{};
        view.table = this;
        view.device = device;
        if (format_ == TableFormat::Ngram) {
            if (!ngram_ || ngram_->pinned_heads.device == nullptr) {
                return Status::invalid_state("PLE ngram GPU descriptor missing", __FILE__, __LINE__);
            }
            view.ngram_heads = ngram_->pinned_heads.device;
        } else if (format_ == TableFormat::Fp8E4M3) {
            if (fp8_mapping_.device == nullptr) {
                return Status::invalid_state("PLE FP8 GPU mapping missing", __FILE__, __LINE__);
            }
            view.fp8_table = static_cast<const std::uint8_t*>(fp8_mapping_.device);
            view.fp8_head_bias_f16 = static_cast<const std::uint16_t*>(fp8_bias_mapping_.device);
        } else {
            return Status::unsupported("PLE GPU gather format is not supported", __FILE__, __LINE__);
        }
        return view;
    }
    if (!device_views_) {
        return Status::invalid_state("PLE device view cache missing", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(device_views_->mutex);
    auto found = device_views_->entries.find(device);
    if (found != device_views_->entries.end()) return found->second.view;

    auto guard = gpu::ScopedDevice::create(device);
    if (!guard.ok()) return guard.status();
    DeviceViewEntry entry;
    entry.view.table = this;
    entry.view.device = device;
    if (format_ == TableFormat::Ngram) {
        if (!ngram_ || ngram_->pinned_table.host == nullptr || ngram_->pinned_heads.host == nullptr) {
            return Status::invalid_state("PLE ngram GPU descriptor missing", __FILE__, __LINE__);
        }
        void* dev_table = ngram_->pinned_table.current_device_pointer();
        if (dev_table == nullptr) {
            return Status::unsupported("PLE table device pointer unavailable for rank",
                                       __FILE__, __LINE__);
        }
        if (dev_table == ngram_->pinned_table.device) {
            void* dev_heads = ngram_->pinned_heads.current_device_pointer();
            if (dev_heads == nullptr) {
                return Status::unsupported("PLE descriptor device pointer unavailable for rank",
                                           __FILE__, __LINE__);
            }
            entry.view.ngram_heads = dev_heads;
        } else {
            const std::size_t head_count = ngram_->heads.size();
            const std::size_t desc_bytes = head_count * sizeof(shelf::kernel::PleGatherNgramHead);
            void* dh = nullptr;
            void* dd = nullptr;
            bool dp = false;
            const bool ok = allocate_mapped_small(desc_bytes, dh, dd, dp);
            if (!ok) {
                return Status::unsupported("PLE per-device descriptor allocation failed", __FILE__,
                                           __LINE__);
            }
            std::memcpy(dh, ngram_->pinned_heads.host, desc_bytes);
            auto* descs = static_cast<shelf::kernel::PleGatherNgramHead*>(dh);
            const auto* dev_bytes = static_cast<const std::uint8_t*>(dev_table);
            for (std::size_t h = 0u; h < head_count; ++h) {
                descs[h].codes = dev_bytes + ngram_->head_offsets_bytes[h];
            }
            entry.owned_heads.host = dh;
            entry.owned_heads.device = dd;
            entry.owned_heads.bytes = desc_bytes;
            entry.owned_heads.owner_device = device;
            entry.owned_heads.hip_malloc = true;
            entry.owned_heads.portable = dp;
            entry.view.ngram_heads = dd;
        }
    } else if (format_ == TableFormat::Fp8E4M3) {
        void* dev_table = fp8_mapping_.current_device_pointer();
        if (dev_table == nullptr) {
            return Status::unsupported("PLE FP8 device pointer unavailable for rank",
                                       __FILE__, __LINE__);
        }
        entry.view.fp8_table = static_cast<const std::uint8_t*>(dev_table);
        if (fp8_bias_mapping_.host != nullptr) {
            void* dev_bias = fp8_bias_mapping_.current_device_pointer();
            if (dev_bias == nullptr) {
                return Status::unsupported("PLE FP8 bias device pointer unavailable for rank",
                                           __FILE__, __LINE__);
            }
            entry.view.fp8_head_bias_f16 = static_cast<const std::uint16_t*>(dev_bias);
        }
    } else {
        return Status::unsupported("PLE GPU gather format is not supported", __FILE__, __LINE__);
    }
    const GpuGatherDeviceView out = entry.view;
    device_views_->entries.emplace(device, std::move(entry));
    return out;
}

Status PleTable::launch_gpu_gather_with_view(const GpuGatherDeviceView& view,
                                             const std::uint64_t* row_ids_device,
                                             bf16_t* output_device,
                                             std::uint32_t num_tokens,
                                             hipStream_t stream) const {
    if (!gpu_gather_ready()) {
        return Status::unsupported("PLE GPU gather is not enabled", __FILE__, __LINE__);
    }
    int stream_device = -1;
    const auto status = stream != nullptr ? hipStreamGetDevice(stream, &stream_device)
                                          : hipGetDevice(&stream_device);
    if (status != hipSuccess || view.table != this || view.device != stream_device) {
        return Status::invalid_argument("PLE gather view does not match table or stream device",
                                        __FILE__, __LINE__);
    }
    if (num_tokens == 0u) return Status::make_ok();
    if (row_ids_device == nullptr || output_device == nullptr) {
        return Status::invalid_argument("PLE GPU gather pointers are null", __FILE__, __LINE__);
    }
    shelf::kernel::PleGatherArgs args;
    args.row_ids = row_ids_device;
    args.output = output_device;
    args.num_tokens = num_tokens;
    args.head_count = head_count();
    args.row_width = row_width_;
    args.output_row_stride = head_count() * row_width_;
    if (format_ == TableFormat::Ngram) {
        if (!ngram_ || view.ngram_heads == nullptr) {
            return Status::invalid_state("PLE ngram GPU descriptor missing", __FILE__, __LINE__);
        }
        args.format = shelf::kernel::PleGatherFormat::Ngram;
        args.ngram_heads = static_cast<const shelf::kernel::PleGatherNgramHead*>(view.ngram_heads);
        args.all_heads_4bit = ngram_->all_heads_4bit ? 1u : 0u;
    } else if (format_ == TableFormat::Fp8E4M3) {
        if (view.fp8_table == nullptr) {
            return Status::invalid_state("PLE FP8 GPU mapping missing", __FILE__, __LINE__);
        }
        args.format = shelf::kernel::PleGatherFormat::Fp8E4M3;
        args.fp8_table = view.fp8_table;
        args.fp8_head_bias_f16 = view.fp8_head_bias_f16;
        args.fp8_scale = fp8_scale_;
        args.fp8_total_rows = rows_;
    } else {
        return Status::unsupported("PLE GPU gather format is not supported", __FILE__, __LINE__);
    }
    const hipError_t err = shelf::kernel::launch_ple_gather(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("launch_ple_gather", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status PleTable::launch_gpu_gather(const std::uint64_t* row_ids_device,
                                   bf16_t* output_device,
                                   std::uint32_t num_tokens,
                                   hipStream_t stream) const {
    if (!gpu_gather_ready()) {
        return Status::unsupported("PLE GPU gather is not enabled", __FILE__, __LINE__);
    }
    const int dev = current_hip_device();
    auto view = resolve_gpu_gather_view(dev);
    if (!view.ok()) return view.status();
    return launch_gpu_gather_with_view(view.value(), row_ids_device, output_device, num_tokens,
                                       stream);
}

bool PleTable::device_row_id_hash_supported() const noexcept {
    if (ngram_size_ < 2u || ngram_size_ > shelf::kernel::kPleDeviceMaxNgram ||
        heads_per_ngram_ == 0u || head_offsets_.empty() ||
        head_offsets_.size() > shelf::kernel::kPleDeviceMaxHeads ||
        head_offsets_.size() != (ngram_size_ - 1u) * heads_per_ngram_ ||
        head_vocab_sizes_.size() != head_offsets_.size() ||
        layer_multipliers_.size() < ngram_size_) {
        return false;
    }
    for (std::int64_t sz : head_vocab_sizes_) {
        if (sz <= 0) return false;
    }
    return true;
}

Status PleTable::launch_gpu_fill_row_ids(const void* slices_device,
                                         std::uint32_t request_count,
                                         const std::int32_t* token_ids_device,
                                         std::uint64_t* out_row_ids_device,
                                         hipStream_t stream) const {
    if (!device_row_id_hash_supported()) {
        return Status::unsupported("PLE device row id hash is not supported", __FILE__, __LINE__);
    }
    shelf::kernel::PleDeviceHashParams params{};
    params.ngram_size = ngram_size_;
    params.heads_per_ngram = heads_per_ngram_;
    params.head_count = static_cast<std::uint32_t>(head_offsets_.size());
    params.eos_token_id = eos_token_id_;
    params.local_for_ngram = (format_ == TableFormat::Ngram) ? 1u : 0u;
    for (std::uint32_t i = 0u; i < ngram_size_; ++i) {
        params.layer_multipliers[i] = layer_multipliers_[i];
    }
    for (std::size_t i = 0u; i < head_offsets_.size(); ++i) {
        params.head_vocab_sizes[i] = head_vocab_sizes_[i];
        params.head_offsets[i] = head_offsets_[i];
    }
    const hipError_t err = shelf::kernel::launch_ple_fill_row_ids_device(
        params,
        static_cast<const shelf::kernel::PleDeviceReqSlice*>(slices_device),
        request_count, token_ids_device, out_row_ids_device, stream);
    if (err != hipSuccess) {
        return Status::hip_error("launch_ple_fill_row_ids_device", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<std::vector<float>> PleTable::gather(const std::vector<std::int32_t>& history,
                                            std::size_t out_len) const {
    auto rows = ngram_rows(history, out_len);
    if (!rows.ok()) return rows.status();
    const std::size_t head_count = head_offsets_.size();
    std::vector<float> out;
    out.reserve(rows.value().size() * row_width_);
    for (const std::uint64_t row : rows.value()) {
        auto decoded = decode_row(row);
        if (!decoded.ok()) return decoded.status();
        out.insert(out.end(), decoded.value().begin(), decoded.value().end());
    }
    if (out.size() != out_len * head_count * row_width_) {
        return Status::invalid_argument("PLE gather size is inconsistent", __FILE__, __LINE__);
    }
    return out;
}

Status PleTable::gather_bf16_into(
    const std::vector<std::int32_t>& history, std::size_t out_len,
    std::span<bf16_t> out) const {
    auto rows = ngram_rows(history, out_len);
    if (!rows.ok()) return rows.status();
    const auto& row_ids = rows.value();
    const std::size_t total_rows = row_ids.size();
    const std::size_t expected = total_rows * row_width_;
    if (out.size() != expected) {
        return Status::invalid_argument("PLE gather_bf16_into buffer size mismatch",
                                        __FILE__, __LINE__);
    }
    const bool parallel_ok =
        out_len >= 64u && total_rows >= 256u && (!ngram_ || ngram_->capacity == 0u);
    if (parallel_ok) {
        const std::size_t worker_count = std::min<std::size_t>(8u, out_len / 32u);
        std::vector<Status> errors(worker_count, Status::make_ok());
        std::vector<float> scratch(worker_count * row_width_);
        std::vector<std::jthread> workers;
        workers.reserve(worker_count);
        auto decode_range = [&](std::size_t w) {
            const std::size_t begin = total_rows * w / worker_count;
            const std::size_t end = total_rows * (w + 1u) / worker_count;
            std::span<float> decoded(scratch.data() + w * row_width_, row_width_);
            for (std::size_t i = begin; i < end; ++i) {
                Status st = decode_row_into(row_ids[i], true, decoded);
                if (!st.ok()) {
                    errors[w] = std::move(st);
                    return;
                }
                bf16_t* dst = out.data() + i * row_width_;
                for (std::uint32_t j = 0u; j < row_width_; ++j) {
                    dst[j] = bf16_t{shelf::f32_to_bf16_rne(decoded[j])};
                }
            }
        };
        try {
            for (std::size_t w = 1u; w < worker_count; ++w) {
                workers.emplace_back(decode_range, w);
            }
        } catch (const std::system_error&) {
            for (std::size_t w = workers.size() + 1u; w < worker_count; ++w) decode_range(w);
        }
        decode_range(0u);
        for (auto& worker : workers) worker.join();
        for (const Status& err : errors) {
            if (!err.ok()) return err;
        }
        return Status::make_ok();
    }
    std::array<float, 64> stack_decoded{};
    std::vector<float> heap_decoded;
    std::span<float> decoded;
    if (row_width_ <= stack_decoded.size()) {
        decoded = std::span<float>(stack_decoded.data(), row_width_);
    } else {
        heap_decoded.resize(row_width_);
        decoded = heap_decoded;
    }
    bf16_t* dst = out.data();
    for (const auto row : row_ids) {
        auto status = decode_row_into(row, true, decoded);
        if (!status.ok()) return status;
        for (std::uint32_t j = 0u; j < row_width_; ++j) {
            dst[j] = bf16_t{shelf::f32_to_bf16_rne(decoded[j])};
        }
        dst += row_width_;
    }
    return Status::make_ok();
}

Result<std::vector<bf16_t>> PleTable::gather_bf16(
    const std::vector<std::int32_t>& history, std::size_t out_len) const {
    if (out_len == 0u || out_len > history.size()) {
        return Status::invalid_argument("PLE hash output length is invalid", __FILE__, __LINE__);
    }
    const std::size_t head_count = head_offsets_.size();
    std::vector<bf16_t> out(out_len * head_count * row_width_);
    Status st = gather_bf16_into(history, out_len, out);
    if (!st.ok()) return st;
    return out;
}

Status PleTable::gather_bf16_batch_into(
    const std::vector<std::int32_t>& prefix_tail,
    std::span<const std::int32_t> tokens,
    std::span<bf16_t> out) const {
    if (tokens.empty()) {
        if (!out.empty()) {
            return Status::invalid_argument("PLE gather_bf16_batch_into non-empty output",
                                            __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    const auto tail = std::min<std::size_t>(prefix_tail.size(), ngram_size_ - 1u);
    std::vector<std::int32_t> history;
    history.reserve(tail + tokens.size());
    history.insert(history.end(), prefix_tail.end() - tail, prefix_tail.end());
    history.insert(history.end(), tokens.begin(), tokens.end());
    return gather_bf16_into(history, tokens.size(), out);
}

Result<std::vector<bf16_t>> PleTable::gather_bf16_batch(
    const std::vector<std::int32_t>& prefix_tail,
    std::span<const std::int32_t> tokens) const {
    if (tokens.empty()) return std::vector<bf16_t>{};
    const std::size_t head_count = head_offsets_.size();
    std::vector<bf16_t> out(tokens.size() * head_count * row_width_);
    Status st = gather_bf16_batch_into(prefix_tail, tokens, out);
    if (!st.ok()) return st;
    return out;
}

Result<std::vector<bf16_t>> PleTable::gather_bf16_stateless(
    const std::vector<std::int32_t>& prefix_tail,
    std::span<const std::int32_t> tokens) const {
    return gather_bf16_batch(prefix_tail, tokens);
}

}
}
