#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/core/runtime_tuning.h>

#include <shelf/quantization/codec/e4m3.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/ngram/ngram.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <limits>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <map>
#include <mutex>
#include <thread>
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
}  // namespace
namespace {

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

}  // namespace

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
    result.ngram_->capacity = static_cast<std::size_t>(ple_hot_cache_bytes() / (static_cast<std::uint64_t>(kHotBlockRows) * result.row_width_));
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
        auto opened = io::SafetensorsReader::open((std::filesystem::path(root) / t.shard).string());
        if (!opened.ok()) return opened.status();
        auto& head = result.ngram_->heads[t.head];
        head.reader = std::make_unique<io::SafetensorsReader>(opened.release());
        total_file_bytes += head.reader->file_size();
        std::size_t bytes = 0;
        auto codes = head.reader->tensor_data(t.codes_tensor, bytes);
        if (!codes.ok()) return codes.status();
        head.codes = static_cast<const std::uint8_t*>(codes.value());
        auto scales = head.reader->tensor_data(t.scale_tensor, bytes);
        if (!scales.ok()) return scales.status();
        head.scales = static_cast<const std::uint8_t*>(scales.value());
        auto book = head.reader->tensor_data(t.codebook_tensor, bytes);
        if (!book.ok()) return book.status();
        head.codebook.resize(1u << t.bits);
        std::memcpy(head.codebook.data(), book.value(), bytes);
        head.rows = t.rows;
        head.bits = t.bits;
        head.width = nq::row_bytes(t.dim, t.bits).value();
        result.payload_bytes_ += t.rows * (head.width + 2u) + bytes;
    }
    bool do_prefault = false;
    if (result.ngram_->capacity == 0u && ple_prefault_enabled()) {
        const auto mem_avail = read_mem_available_bytes();
        if (mem_avail.has_value() &&
            should_prefault_ple_table(total_file_bytes, *mem_avail)) {
            do_prefault = true;
        }
    }
    if (do_prefault && !result.ngram_->heads.empty()) {
        const std::size_t worker_count =
            std::min<std::size_t>(16u, result.ngram_->heads.size());
        std::vector<std::uint8_t> worker_ok(worker_count, 1u);
        std::vector<std::thread> workers;
        workers.reserve(worker_count);
        for (std::size_t worker = 0; worker < worker_count; ++worker) {
            workers.emplace_back([&, worker]() {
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
        }
        for (auto& w : workers) w.join();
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
    if (first_shard_it == weight_map.end()) {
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
        if (scale_it == weight_map.end()) {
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
        const std::uint16_t scale_bits = *static_cast<const std::uint16_t*>(scale_data.value());
        table.fp8_scale_ = bf16_bits_to_f32(scale_bits);
    }

    table.shards_.resize(table.shard_count_);
    auto load_shard = [&](std::uint32_t id) -> Status {
        auto name_it = shards.find(id);
        if (name_it == shards.end()) {
            return Status::invalid_argument("PLE shard index is not contiguous",
                                            __FILE__, __LINE__);
        }
        auto shard_it = weight_map.find(name_it->second);
        if (shard_it == weight_map.end()) {
            return Status::invalid_argument("PLE shard is missing from the index",
                                            __FILE__, __LINE__);
        }
        const std::string shard_file = shard_it.value().get<std::string>();
        const std::string shard_path = model_dir + "/" + shard_file;
        const std::size_t row_bytes_in = static_cast<std::size_t>(table.row_width_);
        const std::size_t out_bytes =
            static_cast<std::size_t>(table.shard_rows_) * table.row_bytes_;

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
        if (bytes != static_cast<std::size_t>(table.shard_rows_) * row_bytes_in) {
            return Status::invalid_argument("PLE shard byte count is invalid", __FILE__,
                                            __LINE__);
        }
        void* memory = nullptr;
        if (::posix_memalign(&memory, 64u, out_bytes) != 0) {
            return Status::insufficient_memory("cannot allocate PLE shard", __FILE__,
                                               __LINE__);
        }
        std::memcpy(memory, data.value(), bytes);
        table.shards_[id].data.reset(static_cast<std::uint8_t*>(memory));
        table.shards_[id].bytes = out_bytes;
        return Status::make_ok();
    };
    const std::uint32_t worker_count =
        std::min<std::uint32_t>(16u, table.shard_count_);
    std::vector<Status> errors(worker_count, Status::make_ok());
    std::vector<std::thread> workers;
    workers.reserve(worker_count);
    for (std::uint32_t worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back([&, worker]() {
            for (std::uint32_t id = worker; id < table.shard_count_; id += worker_count) {
                Status status = load_shard(id);
                if (!status.ok()) {
                    errors[worker] = status;
                    return;
                }
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
    for (const Status& error : errors) {
        if (!error.ok()) return error;
    }
    table.payload_bytes_ = static_cast<std::uint64_t>(table.shard_count_) *
                           table.shard_rows_ * table.row_bytes_;
    return table;
}

Result<PleTable> PleTable::load(const std::string& model_dir,
                                const PleGeometry& geometry) {
    Status valid = validate_ple_geometry(geometry);
    if (!valid.ok()) return valid;
    const std::string manifest_path = model_dir + "/ngram_manifest.json";
    std::error_code manifest_error;
    const auto manifest_status = std::filesystem::symlink_status(manifest_path, manifest_error);
    if (manifest_error && manifest_error != std::errc::no_such_file_or_directory) {
        return Status::invalid_argument(manifest_error.message().c_str(), __FILE__, __LINE__)
            .with_context(manifest_path);
    }
    if (manifest_status.type() != std::filesystem::file_type::not_found) {
        auto loaded = load_ngram(model_dir, geometry);
        if (!loaded.ok()) return loaded.status().with_context(manifest_path);
        return loaded;
    }
    const std::string path = model_dir + "/ngram_embedding.safetensors";
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (errno != ENOENT) {
            return Status::invalid_argument(std::strerror(errno), __FILE__, __LINE__)
                .with_context(path);
        }
        auto loaded = load_index_shards(model_dir, geometry);
        if (!loaded.ok()) {
            return loaded.status().with_context(model_dir + "/model.safetensors.index.json");
        }
        return loaded;
    }
    ::close(fd);
    return Status::unsupported(
        "EXL3 PLE tables are not supported. Install Ngram4 or Ngram5 table shards "
        "and ngram_manifest.json in the model directory.", __FILE__, __LINE__)
        .with_context(path);
}

Result<std::shared_ptr<const PleTable>> PleTable::load_shared(
    const std::string& model_dir, const PleGeometry& geometry) {
    static std::mutex mutex;
    static std::unordered_map<std::string, std::weak_ptr<const PleTable>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto& entry = cache[model_dir];
    if (auto existing = entry.lock()) return existing;
    auto loaded = load(model_dir, geometry);
    if (!loaded.ok()) return loaded.status();
    auto table = std::make_shared<const PleTable>(loaded.release());
    entry = table;
    return table;
}

std::uint64_t PleTable::host_bytes() const noexcept {
    if (ngram_) {
        std::lock_guard<std::mutex> lock(ngram_->mutex);
        // Without a hot cache the whole n-gram payload stays mapped and is read through
        // the page cache. With a hot cache only the taken blocks are host-resident and
        // the cold mapping is left out, so the codebooks and blocks are what it holds.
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
    if (row >= rows_ || shard_rows_ == 0u) return nullptr;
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
        const std::size_t block = local / kHotBlockRows;
        const std::uint64_t key = (static_cast<std::uint64_t>(h) << 48u) | block;
        const std::uint8_t* codes = head.codes + local * head.width;
        const std::uint8_t* scale = head.scales + local * 2u;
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
                entry.data.resize(count * (head.width + 2u));
                std::memcpy(entry.data.data(), head.codes + first * head.width, count * head.width);
                std::memcpy(entry.data.data() + count * head.width, head.scales + first * 2u, count * 2u);
                state.index[key] = slot;
                found = state.index.find(key);
            }
            const auto& entry = state.blocks[found->second];
            const std::size_t first = block * kHotBlockRows;
            const std::size_t count = std::min<std::size_t>(kHotBlockRows, head.rows - first);
            const std::size_t within = local - first;
            codes = entry.data.data() + within * head.width;
            scale = entry.data.data() + count * head.width + within * 2u;
        }
        std::uint16_t scale_bits;
        std::memcpy(&scale_bits, scale, sizeof(scale_bits));
        return shelf::quantization::ngram::decode(
            {codes, head.width}, scale_bits, head.codebook, head.bits, out);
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

}  // namespace qwen_backbone
}  // namespace shelf
