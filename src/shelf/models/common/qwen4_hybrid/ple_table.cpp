#include <shelf/models/common/qwen4_hybrid/ple_table.h>

#include <shelf/quantization/codec/e4m3.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

namespace shelf {
namespace qwen4_hybrid {
namespace {

float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

std::string ple_prefix(const Qwen4TextConfig& config) {
    const std::vector<std::size_t> layers = config.ple_layers();
    if (layers.size() != 1u) return {};
    return "model.language_model.layers." + std::to_string(layers[0]) +
           ".ple.ple_embedding.";
}

}  // namespace

void PleTable::FreeDeleter::operator()(void* p) const noexcept {
    std::free(p);
}

Result<PleTable> PleTable::load(const std::string& model_dir,
                                const Qwen4TextConfig& config) {
    const std::string prefix = ple_prefix(config);
    if (prefix.empty()) {
        return Status::unsupported(
            "qwen4moe PLE table load expects exactly one ple_layer_ids entry", __FILE__,
            __LINE__);
    }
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
        std::uint32_t id = 0;
        const auto parsed =
            std::from_chars(digits.data(), digits.data() + digits.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() ||
            !shards.emplace(id, name).second) {
            return Status::invalid_argument("invalid PLE shard index", __FILE__, __LINE__);
        }
    }
    if (shards.empty() || shards.size() != config.ple.split_ngram_parts) {
        return Status::invalid_argument("PLE shard count differs from split_ngram_parts",
                                        __FILE__, __LINE__);
    }

    auto head_sizes = qwen4_ple_head_vocab_sizes(config, 0u);
    auto head_offsets = qwen4_ple_head_offsets(config, 0u);
    auto multipliers = qwen4_ple_layer_multipliers(config, 0u);
    auto padded_rows = qwen4_ple_padded_rows(config, 0u);
    if (!head_sizes.ok()) return head_sizes.status();
    if (!head_offsets.ok()) return head_offsets.status();
    if (!multipliers.ok()) return multipliers.status();
    if (!padded_rows.ok()) return padded_rows.status();

    PleTable table;
    table.rows_ = padded_rows.value();
    table.row_width_ = static_cast<std::uint32_t>(config.ple.head_dim);
    table.row_bytes_ = table.row_width_;
    table.shard_count_ = static_cast<std::uint32_t>(shards.size());
    table.ngram_size_ = static_cast<std::uint32_t>(config.ple.ngram_size);
    table.heads_per_ngram_ = static_cast<std::uint32_t>(config.ple.heads_per_ngram);
    table.eos_token_id_ = config.ple.eos_token_id;
    table.head_offsets_.assign(head_offsets.value().begin(), head_offsets.value().end());
    table.head_vocab_sizes_.assign(head_sizes.value().begin(), head_sizes.value().end());
    table.layer_multipliers_.assign(multipliers.value().begin(), multipliers.value().end());
    if (table.row_width_ == 0u) {
        return Status::invalid_argument("PLE row width is zero", __FILE__, __LINE__);
    }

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

    auto first_it = weight_map.find(shards.begin()->second);
    if (first_it == weight_map.end()) {
        return Status::invalid_argument("PLE shard is missing from the index", __FILE__,
                                        __LINE__);
    }
    auto first_reader = reader_for(first_it.value().get<std::string>());
    if (!first_reader.ok()) return first_reader.status();
    auto first_spec = first_reader.value()->tensor_spec(shards.begin()->second);
    if (!first_spec.ok() || first_spec.value().shape.size() != 2u ||
        first_spec.value().shape[1] != table.row_width_) {
        return Status::invalid_argument("PLE shard shape is invalid", __FILE__, __LINE__);
    }
    if (first_spec.value().dtype != shelf::io::SType::F8_E4M3) {
        return Status::unsupported(
            "qwen4moe PLE shards must be FP8 E4M3", __FILE__, __LINE__);
    }
    table.shard_rows_ = static_cast<std::uint32_t>(first_spec.value().shape[0]);
    if (table.shard_rows_ == 0u ||
        static_cast<std::uint64_t>(table.shard_rows_) * table.shard_count_ != table.rows_) {
        return Status::invalid_argument(
            "PLE shard rows do not cover the padded row count", __FILE__, __LINE__);
    }

    // Validate the hash metadata when the checkpoint stores it; the derived values stay
    // authoritative so a stale config cannot silently read different rows.
    {
        const auto check_i64 = [&](const std::string& name,
                                   const std::vector<std::int64_t>& expected) -> Status {
            auto it = weight_map.find(name);
            if (it == weight_map.end()) return Status::make_ok();
            auto reader = reader_for(it.value().get<std::string>());
            if (!reader.ok()) return reader.status();
            auto spec = reader.value()->tensor_spec(name);
            if (!spec.ok() || spec.value().dtype != shelf::io::SType::I64 ||
                spec.value().shape.size() != 1u ||
                spec.value().shape[0] != expected.size()) {
                return Status::invalid_argument(
                    ("PLE hash metadata shape is invalid: " + name).c_str(), __FILE__,
                    __LINE__);
            }
            std::size_t bytes = 0;
            auto data = reader.value()->tensor_data(name, bytes);
            if (!data.ok() || bytes != expected.size() * sizeof(std::int64_t)) {
                return Status::invalid_argument(
                    ("PLE hash metadata payload is invalid: " + name).c_str(), __FILE__,
                    __LINE__);
            }
            const auto* values = static_cast<const std::int64_t*>(data.value());
            for (std::size_t i = 0; i < expected.size(); ++i) {
                if (values[i] != expected[i]) {
                    return Status::invalid_argument(
                        ("PLE hash metadata differs from config.json: " + name).c_str(),
                        __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        };
        std::vector<std::int64_t> expected_offsets;
        for (const std::size_t v : head_offsets.value())
            expected_offsets.push_back(static_cast<std::int64_t>(v));
        std::vector<std::int64_t> expected_sizes;
        for (const std::size_t v : head_sizes.value())
            expected_sizes.push_back(static_cast<std::int64_t>(v));
        Status st = check_i64(prefix + "layer_multipliers", multipliers.value());
        if (!st.ok()) return st;
        st = check_i64(prefix + "ngram_heads_offsets", expected_offsets);
        if (!st.ok()) return st;
        st = check_i64(prefix + "ngram_heads_vocab_sizes", expected_sizes);
        if (!st.ok()) return st;
    }

    {
        const std::string scale_name = prefix + "ngram_embedding.weight_scale";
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
            return Status::invalid_argument("PLE FP8 weight_scale size is invalid",
                                            __FILE__, __LINE__);
        }
        const std::uint16_t bits = *static_cast<const std::uint16_t*>(scale_data.value());
        table.fp8_scale_ = bf16_bits_to_f32(bits);
    }

    table.shards_.resize(table.shard_count_);
    const std::uint32_t row_width = table.row_width_;
    const std::uint32_t shard_rows = table.shard_rows_;
    const shelf::io::SType source_dtype = first_spec.value().dtype;
    auto load_shard = [&](std::uint32_t id) -> Status {
        auto name_it = shards.find(id);
        if (name_it == shards.end()) {
            return Status::invalid_argument("PLE shard index is not contiguous", __FILE__,
                                            __LINE__);
        }
        auto shard_it = weight_map.find(name_it->second);
        if (shard_it == weight_map.end()) {
            return Status::invalid_argument("PLE shard is missing from the index", __FILE__,
                                            __LINE__);
        }
        const std::string shard_file = shard_it.value().get<std::string>();
        auto reader = reader_for(shard_file);
        if (!reader.ok()) return reader.status();
        auto spec = reader.value()->tensor_spec(name_it->second);
        if (!spec.ok() || spec.value().dtype != source_dtype ||
            spec.value().shape.size() != 2u || spec.value().shape[0] != shard_rows ||
            spec.value().shape[1] != row_width) {
            return Status::invalid_argument("PLE shard shape is invalid", __FILE__,
                                            __LINE__);
        }
        std::size_t bytes = 0;
        auto data = reader.value()->tensor_data(name_it->second, bytes);
        if (!data.ok()) return data.status();
        const std::size_t expected_bytes =
            static_cast<std::size_t>(shard_rows) * row_width;
        if (bytes != expected_bytes) {
            return Status::invalid_argument("PLE shard byte count is invalid", __FILE__,
                                            __LINE__);
        }
        void* memory = nullptr;
        if (::posix_memalign(&memory, 64u, bytes) != 0) {
            return Status::insufficient_memory("cannot allocate PLE shard", __FILE__,
                                               __LINE__);
        }
        std::memcpy(memory, data.value(), bytes);
        table.shards_[id].data.reset(static_cast<std::uint8_t*>(memory));
        table.shards_[id].bytes = bytes;
        return Status::make_ok();
    };

    const std::uint32_t worker_count = std::min<std::uint32_t>(16u, table.shard_count_);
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

Result<std::shared_ptr<const PleTable>> PleTable::load_shared(
    const std::string& model_dir, const Qwen4TextConfig& config) {
    auto loaded = load(model_dir, config);
    if (!loaded.ok()) return loaded.status();
    return std::make_shared<const PleTable>(loaded.release());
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

Status PleTable::decode_row_into(std::uint64_t row, std::span<float> out) const {
    if (out.size() != row_width_) {
        return Status::invalid_argument("PLE decode width mismatch", __FILE__, __LINE__);
    }
    const std::uint8_t* packed = row_ptr(row);
    if (packed == nullptr) {
        return Status::out_of_range("PLE row is out of range", __FILE__, __LINE__);
    }
    static const auto decoded = [] {
        std::array<float, 256> values;
        for (unsigned i = 0; i < values.size(); ++i)
            values[i] = shelf::quantization::codec::e4m3_decode_f32(
                static_cast<std::uint8_t>(i));
        return values;
    }();
    for (std::uint32_t i = 0; i < row_width_; ++i) {
        out[i] = decoded[packed[i]] * fp8_scale_;
    }
    return Status::make_ok();
}

Result<std::vector<float>> PleTable::decode_row(std::uint64_t row) const {
    std::vector<float> out(row_width_);
    Status status = decode_row_into(row, out);
    if (!status.ok()) return status;
    return out;
}

Result<std::vector<std::uint64_t>> PleTable::ngram_rows(
    const std::vector<std::int32_t>& history, std::size_t out_len) const {
    if (out_len == 0u || out_len > history.size()) {
        return Status::invalid_argument("PLE hash output length is invalid", __FILE__,
                                        __LINE__);
    }
    if (ngram_size_ < 2u || heads_per_ngram_ == 0u) {
        return Status::invalid_argument("PLE hash geometry is invalid", __FILE__,
                                        __LINE__);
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
        return Status::invalid_argument("PLE gather size is inconsistent", __FILE__,
                                        __LINE__);
    }
    return out;
}

Result<std::vector<bf16_t>> PleTable::gather_bf16(
    const std::vector<std::int32_t>& history, std::size_t out_len) const {
    auto rows = ngram_rows(history, out_len);
    if (!rows.ok()) return rows.status();
    std::vector<bf16_t> out(rows.value().size() * row_width_);
    std::vector<float> decoded(row_width_);
    auto dst = out.begin();
    for (const auto row : rows.value()) {
        Status status = decode_row_into(row, decoded);
        if (!status.ok()) return status;
        dst = std::transform(decoded.begin(), decoded.end(), dst, [](float value) {
            return bf16_t{shelf::f32_to_bf16_rne(value)};
        });
    }
    return out;
}

Result<std::vector<bf16_t>> PleTable::gather_bf16_batch(
    const std::vector<std::int32_t>& prefix_tail,
    std::span<const std::int32_t> tokens) const {
    if (tokens.empty()) return std::vector<bf16_t>{};
    const auto tail = std::min<std::size_t>(prefix_tail.size(), ngram_size_ - 1u);
    std::vector<std::int32_t> history;
    history.reserve(tail + tokens.size());
    history.insert(history.end(), prefix_tail.end() - tail, prefix_tail.end());
    history.insert(history.end(), tokens.begin(), tokens.end());
    return gather_bf16(history, tokens.size());
}

Result<std::vector<bf16_t>> PleTable::gather_bf16_stateless(
    const std::vector<std::int32_t>& prefix_tail,
    std::span<const std::int32_t> tokens) const {
    return gather_bf16_batch(prefix_tail, tokens);
}

}  // namespace qwen4_hybrid
}  // namespace shelf
