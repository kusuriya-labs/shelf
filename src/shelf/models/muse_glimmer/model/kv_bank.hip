#include <shelf/models/muse_glimmer/kv_bank.h>
#include <shelf/models/muse_glimmer/qsa_sidecar.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_set>

namespace shelf::muse_glimmer {

namespace {

constexpr char kSfkbMagic[8] = {'S', 'F', 'K', 'B', '0', '0', '0', '1'};
constexpr std::uint32_t kSfkbVersion = 1u;
constexpr std::int32_t kSpecialTokenCutoff = 200000;

struct SfkbFileHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t num_chunks;
    std::uint64_t next_chunk_id;
    std::uint64_t captures_completed;
    std::uint32_t flags;
    std::uint32_t reserved[7];
};
static_assert(sizeof(SfkbFileHeader) == 64u);

struct SfkbChunkHeader {
    std::uint64_t chunk_id;
    std::uint64_t timestamp_unix;
    std::uint64_t hit_count;
    std::uint64_t last_hit_ts;
    std::uint32_t num_pages;
    std::uint32_t page_tokens;
    std::uint32_t num_layers;
    std::uint32_t kv_heads;
    std::uint32_t head_dim;
    std::uint32_t k_bytes_per_page;
    std::uint32_t v_bytes_per_page;
    std::uint32_t dtype;
    std::uint8_t k_bits;
    std::uint8_t v_bits;
    std::uint8_t sink_tokens;
    std::uint8_t tombstone;
    std::uint8_t has_qsa;
    std::uint8_t pad[3];
    std::uint32_t tag_len;
    std::uint32_t token_count;
    std::uint64_t k_bytes_len;
    std::uint64_t v_bytes_len;
    std::uint64_t qsa_i8_len;
    std::uint64_t qsa_sc_len;
    std::uint32_t centroid_len;
    std::uint32_t reserved[3];
};
static_assert(sizeof(SfkbChunkHeader) == 128u);

inline std::uint64_t pack_bigram(std::int32_t a, std::int32_t b) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32u) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(b));
}

inline bool is_indexable_token(std::int32_t tok) noexcept {
    return tok >= 0 && tok < kSpecialTokenCutoff;
}

__global__ __launch_bounds__(256)
void muse_kv_bank_build_step_kernel(
    const std::uint32_t* row_slots,
    const std::uint32_t* src_block_tables,
    std::uint32_t src_stride,
    std::uint32_t max_sequences,
    const std::uint32_t* bank_pages,
    std::uint32_t num_bank_pages,
    std::uint32_t* dst_block_tables,
    std::uint32_t dst_stride,
    const std::uint32_t* src_positions,
    std::uint32_t* dst_positions,
    std::uint32_t num_rows,
    std::uint32_t pos_offset) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t slot = (row_slots != nullptr) ? row_slots[0] : 0u;
    if (slot < max_sequences && dst_block_tables != nullptr && src_block_tables != nullptr) {
        std::uint32_t* dst_row =
            dst_block_tables + static_cast<std::size_t>(slot) * dst_stride;
        const std::uint32_t* src_row =
            src_block_tables + static_cast<std::size_t>(slot) * src_stride;
        for (std::uint32_t i = tid; i < num_bank_pages && i < dst_stride; i += blockDim.x) {
            dst_row[i] = bank_pages[i];
        }
        const std::uint32_t tail_cap =
            (dst_stride > num_bank_pages) ? (dst_stride - num_bank_pages) : 0u;
        const std::uint32_t copy_n = (src_stride < tail_cap) ? src_stride : tail_cap;
        for (std::uint32_t i = tid; i < copy_n; i += blockDim.x) {
            dst_row[num_bank_pages + i] = src_row[i];
        }
    }
    if (dst_positions != nullptr && src_positions != nullptr) {
        for (std::uint32_t r = tid; r < num_rows; r += blockDim.x) {
            dst_positions[r] = src_positions[r] + pos_offset;
        }
    }
}

__global__ __launch_bounds__(256)
void muse_kv_bank_copy_qsa_keys_kernel(
    const std::uint32_t* row_slots,
    const std::uint32_t* row_positions,
    const std::int8_t* bank_k_i8,
    const float* bank_k_scale,
    std::uint32_t num_bank_blocks,
    std::int8_t* dst_k_i8,
    float* dst_k_scale,
    std::uint32_t max_sequences,
    std::uint32_t max_blocks) {
    if (row_positions == nullptr || row_positions[0] != 0u) return;
    const std::uint32_t slot = (row_slots != nullptr) ? row_slots[0] : 0u;
    if (slot >= max_sequences) return;
    const std::uint32_t gl = blockIdx.x;
    if (gl >= kMuseQsaGlobalLayers) return;
    const std::uint32_t nblk = (num_bank_blocks < max_blocks) ? num_bank_blocks : max_blocks;
    const std::size_t dst_base =
        (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + gl) * max_blocks;
    const std::size_t src_base = static_cast<std::size_t>(gl) * num_bank_blocks;
    const std::uint32_t tid = threadIdx.x;
    for (std::uint32_t b = tid; b < nblk; b += blockDim.x) {
        dst_k_scale[dst_base + b] = bank_k_scale[src_base + b];
    }
    const std::size_t total_i8 = static_cast<std::size_t>(nblk) * kMuseQsaHeadDim;
    const std::int8_t* s_ptr = bank_k_i8 + src_base * kMuseQsaHeadDim;
    std::int8_t* d_ptr = dst_k_i8 + dst_base * kMuseQsaHeadDim;
    for (std::size_t i = tid; i < total_i8; i += blockDim.x) {
        d_ptr[i] = s_ptr[i];
    }
}

}

std::uint64_t MuseKvBankRuntime::now_unix_seconds() noexcept {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(now).count());
}

void MuseKvBankRuntime::compute_qsa_centroid(MuseKvBankChunk& chunk) {
    chunk.qsa_centroid.clear();
    if (!chunk.has_qsa || chunk.num_pages == 0u) return;
    const std::uint32_t blk_count = chunk.num_pages * 4u;
    const std::size_t expected_i8 =
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count * kMuseQsaHeadDim;
    const std::size_t expected_sc =
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count;
    if (chunk.qsa_k_i8.size() < expected_i8 || chunk.qsa_k_scale.size() < expected_sc) {
        return;
    }
    chunk.qsa_centroid.assign(
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaHeadDim, 0.0f);
    for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
        float* dst = chunk.qsa_centroid.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        for (std::uint32_t b = 0u; b < blk_count; ++b) {
            const float sc = chunk.qsa_k_scale[static_cast<std::size_t>(gl) * blk_count + b];
            const std::int8_t* kv = chunk.qsa_k_i8.data() +
                (static_cast<std::size_t>(gl) * blk_count + b) * kMuseQsaHeadDim;
            for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
                dst[d] += static_cast<float>(kv[d]) * sc;
            }
        }
        float norm2 = 0.0f;
        for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
            norm2 += dst[d] * dst[d];
        }
        if (norm2 > 1e-12f) {
            const float inv = 1.0f / std::sqrt(norm2);
            for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
                dst[d] *= inv;
            }
        }
    }
}

float MuseKvBankRuntime::cosine_qsa_centroid(
    const std::vector<float>& a,
    const std::vector<float>& b) noexcept {
    constexpr std::size_t kExpected =
        static_cast<std::size_t>(kMuseQsaGlobalLayers) * kMuseQsaHeadDim;
    if (a.size() != kExpected || b.size() != kExpected) return 0.0f;
    float sum = 0.0f;
    for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
        const float* pa = a.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        const float* pb = b.data() + static_cast<std::size_t>(gl) * kMuseQsaHeadDim;
        float dot = 0.0f;
        for (std::uint32_t d = 0u; d < kMuseQsaHeadDim; ++d) {
            dot += pa[d] * pb[d];
        }
        sum += dot;
    }
    return sum / static_cast<float>(kMuseQsaGlobalLayers);
}

void MuseKvBankRuntime::rebuild_index_locked() {
    token_to_chunks_.clear();
    bigram_to_chunks_.clear();
    indexed_live_chunks_ = 0u;
    std::vector<std::int32_t> uniq_u;
    std::vector<std::uint64_t> uniq_b;
    for (std::uint32_t ci = 0u; ci < static_cast<std::uint32_t>(chunks_.size()); ++ci) {
        const auto& c = chunks_[ci];
        if (c.tombstone || c.num_pages == 0u) continue;
        ++indexed_live_chunks_;
        if (c.token_ids.empty()) continue;
        uniq_u.clear();
        uniq_b.clear();
        uniq_u.reserve(c.token_ids.size());
        uniq_b.reserve(c.token_ids.size());
        for (std::size_t i = 0u; i < c.token_ids.size(); ++i) {
            const std::int32_t t0 = c.token_ids[i];
            if (!is_indexable_token(t0)) continue;
            uniq_u.push_back(t0);
            if (i + 1u < c.token_ids.size()) {
                const std::int32_t t1 = c.token_ids[i + 1u];
                if (is_indexable_token(t1)) {
                    uniq_b.push_back(pack_bigram(t0, t1));
                }
            }
        }
        std::sort(uniq_u.begin(), uniq_u.end());
        uniq_u.erase(std::unique(uniq_u.begin(), uniq_u.end()), uniq_u.end());
        for (std::int32_t t : uniq_u) {
            token_to_chunks_[t].push_back(ci);
        }
        std::sort(uniq_b.begin(), uniq_b.end());
        uniq_b.erase(std::unique(uniq_b.begin(), uniq_b.end()), uniq_b.end());
        for (std::uint64_t bg : uniq_b) {
            bigram_to_chunks_[bg].push_back(ci);
        }
    }
    index_dirty_ = false;
}

void MuseKvBankRuntime::arm_capture(
    std::uint32_t start_page,
    std::uint32_t num_pages,
    bool append,
    std::string tag,
    bool auto_tombstone_tag,
    float auto_tombstone_qsa_th,
    std::vector<std::int32_t> explicit_token_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    capture_start_page_ = start_page;
    capture_num_pages_ = num_pages;
    capture_append_ = append;
    capture_tag_ = std::move(tag);
    capture_auto_tombstone_tag_ = auto_tombstone_tag;
    capture_auto_tombstone_qsa_th_ = auto_tombstone_qsa_th;
    capture_explicit_tokens_ = std::move(explicit_token_ids);
    capture_armed_ = (num_pages > 0u);
    capture_flag_.store(capture_armed_, std::memory_order_release);
}

void MuseKvBankRuntime::disarm_capture() {
    std::lock_guard<std::mutex> lk(mu_);
    capture_armed_ = false;
    capture_tag_.clear();
    capture_explicit_tokens_.clear();
    capture_flag_.store(false, std::memory_order_release);
}

bool MuseKvBankRuntime::set_tombstone(std::uint64_t chunk_id, bool tombstone) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& c : chunks_) {
        if (c.chunk_id == chunk_id) {
            if (c.tombstone != tombstone) {
                c.tombstone = tombstone;
                index_dirty_ = true;
            }
            return true;
        }
    }
    return false;
}

std::uint32_t MuseKvBankRuntime::set_tombstone_by_tag(const std::string& tag, bool tombstone) {
    if (tag.empty()) return 0u;
    std::lock_guard<std::mutex> lk(mu_);
    std::uint32_t count = 0u;
    for (auto& c : chunks_) {
        if (c.tag == tag && c.tombstone != tombstone) {
            c.tombstone = tombstone;
            index_dirty_ = true;
            ++count;
        }
    }
    return count;
}

Status MuseKvBankRuntime::add_host_chunk_for_test(MuseKvBankChunk chunk, std::uint64_t& out_chunk_id) {
    if (chunk.num_pages == 0u || chunk.num_layers == 0u) {
        return Status::invalid_argument("kv_bank: empty test chunk", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lk(mu_);
    chunk.chunk_id = next_chunk_id_++;
    if (chunk.timestamp_unix == 0u) {
        chunk.timestamp_unix = now_unix_seconds();
    }
    if (chunk.has_qsa && chunk.qsa_centroid.empty()) {
        compute_qsa_centroid(chunk);
    }
    out_chunk_id = chunk.chunk_id;
    last_captured_chunk_id_ = chunk.chunk_id;
    captures_completed_ += 1u;
    chunks_.push_back(std::move(chunk));
    index_dirty_ = true;
    return Status::make_ok();
}

Status MuseKvBankRuntime::save_file(const std::string& path) const {
    if (path.empty()) {
        return Status::invalid_argument("kv_bank: empty save path", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lk(mu_);
    namespace fs = std::filesystem;
    const fs::path dst_path(path);
    if (dst_path.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst_path.parent_path(), ec);
    }
    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::invalid_state("kv_bank: failed to open temp file for write", __FILE__, __LINE__);
    }

    SfkbFileHeader fhdr{};
    std::memcpy(fhdr.magic, kSfkbMagic, sizeof(kSfkbMagic));
    fhdr.version = kSfkbVersion;
    fhdr.num_chunks = static_cast<std::uint32_t>(chunks_.size());
    fhdr.next_chunk_id = next_chunk_id_;
    fhdr.captures_completed = captures_completed_;
    ofs.write(reinterpret_cast<const char*>(&fhdr), sizeof(fhdr));

    for (const auto& c : chunks_) {
        SfkbChunkHeader ch{};
        ch.chunk_id = c.chunk_id;
        ch.timestamp_unix = c.timestamp_unix;
        ch.hit_count = c.hit_count;
        ch.last_hit_ts = c.last_hit_ts;
        ch.num_pages = c.num_pages;
        ch.page_tokens = c.page_tokens;
        ch.num_layers = c.num_layers;
        ch.kv_heads = c.kv_heads;
        ch.head_dim = c.head_dim;
        ch.k_bytes_per_page = c.k_bytes_per_page;
        ch.v_bytes_per_page = c.v_bytes_per_page;
        ch.dtype = static_cast<std::uint32_t>(c.dtype);
        ch.k_bits = c.rotg4_format.k_bits;
        ch.v_bits = c.rotg4_format.v_bits;
        ch.sink_tokens = c.rotg4_format.sink_tokens;
        ch.tombstone = c.tombstone ? 1u : 0u;
        ch.has_qsa = c.has_qsa ? 1u : 0u;
        ch.tag_len = static_cast<std::uint32_t>(c.tag.size());
        ch.token_count = static_cast<std::uint32_t>(c.token_ids.size());
        ch.k_bytes_len = static_cast<std::uint64_t>(c.k_bytes.size());
        ch.v_bytes_len = static_cast<std::uint64_t>(c.v_bytes.size());
        ch.qsa_i8_len = static_cast<std::uint64_t>(c.qsa_k_i8.size());
        ch.qsa_sc_len = static_cast<std::uint64_t>(c.qsa_k_scale.size());
        ch.centroid_len = static_cast<std::uint32_t>(c.qsa_centroid.size());
        ofs.write(reinterpret_cast<const char*>(&ch), sizeof(ch));
        if (!c.tag.empty()) {
            ofs.write(c.tag.data(), static_cast<std::streamsize>(c.tag.size()));
        }
        if (!c.token_ids.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.token_ids.data()),
                      static_cast<std::streamsize>(c.token_ids.size() * sizeof(std::int32_t)));
        }
        if (!c.k_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.k_bytes.data()),
                      static_cast<std::streamsize>(c.k_bytes.size()));
        }
        if (!c.v_bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.v_bytes.data()),
                      static_cast<std::streamsize>(c.v_bytes.size()));
        }
        if (!c.qsa_k_i8.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.qsa_k_i8.data()),
                      static_cast<std::streamsize>(c.qsa_k_i8.size() * sizeof(std::int8_t)));
        }
        if (!c.qsa_k_scale.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.qsa_k_scale.data()),
                      static_cast<std::streamsize>(c.qsa_k_scale.size() * sizeof(float)));
        }
        if (!c.qsa_centroid.empty()) {
            ofs.write(reinterpret_cast<const char*>(c.qsa_centroid.data()),
                      static_cast<std::streamsize>(c.qsa_centroid.size() * sizeof(float)));
        }
    }

    ofs.flush();
    if (!ofs.good()) {
        ofs.close();
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return Status::invalid_state("kv_bank: write failed", __FILE__, __LINE__);
    }
    ofs.close();
    std::error_code ec;
    fs::rename(tmp_path, dst_path, ec);
    if (ec) {
        fs::remove(tmp_path, ec);
        return Status::invalid_state("kv_bank: atomic rename failed", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status MuseKvBankRuntime::load_file(const std::string& path) {
    if (path.empty()) {
        return Status::invalid_argument("kv_bank: empty load path", __FILE__, __LINE__);
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::invalid_argument("kv_bank: cannot open .sfkvbank file", __FILE__, __LINE__);
    }
    SfkbFileHeader fhdr{};
    ifs.read(reinterpret_cast<char*>(&fhdr), sizeof(fhdr));
    if (!ifs.good() || std::memcmp(fhdr.magic, kSfkbMagic, sizeof(kSfkbMagic)) != 0 ||
        fhdr.version != kSfkbVersion) {
        return Status::invalid_argument("kv_bank: invalid SFKB0001 header", __FILE__, __LINE__);
    }

    std::vector<MuseKvBankChunk> loaded;
    loaded.reserve(fhdr.num_chunks);
    std::uint64_t max_id = 0u;
    for (std::uint32_t i = 0u; i < fhdr.num_chunks; ++i) {
        SfkbChunkHeader ch{};
        ifs.read(reinterpret_cast<char*>(&ch), sizeof(ch));
        if (!ifs.good()) {
            return Status::invalid_argument("kv_bank: truncated chunk header", __FILE__, __LINE__);
        }
        if (ch.num_pages == 0u || ch.num_layers == 0u || ch.page_tokens == 0u ||
            ch.tag_len > (1u << 20u) || ch.token_count > (1u << 24u)) {
            return Status::invalid_argument("kv_bank: corrupt chunk metadata", __FILE__, __LINE__);
        }
        MuseKvBankChunk c{};
        c.chunk_id = ch.chunk_id;
        c.timestamp_unix = ch.timestamp_unix;
        c.hit_count = ch.hit_count;
        c.last_hit_ts = ch.last_hit_ts;
        c.num_pages = ch.num_pages;
        c.page_tokens = ch.page_tokens;
        c.num_layers = ch.num_layers;
        c.kv_heads = ch.kv_heads;
        c.head_dim = ch.head_dim;
        c.k_bytes_per_page = ch.k_bytes_per_page;
        c.v_bytes_per_page = ch.v_bytes_per_page;
        c.dtype = static_cast<::shelf::kernel::KVCacheDType>(ch.dtype);
        c.rotg4_format.k_bits = ch.k_bits;
        c.rotg4_format.v_bits = ch.v_bits;
        c.rotg4_format.sink_tokens = ch.sink_tokens;
        c.tombstone = (ch.tombstone != 0u);
        c.has_qsa = (ch.has_qsa != 0u);

        if (ch.tag_len > 0u) {
            c.tag.resize(ch.tag_len);
            ifs.read(c.tag.data(), static_cast<std::streamsize>(ch.tag_len));
        }
        if (ch.token_count > 0u) {
            c.token_ids.resize(ch.token_count);
            ifs.read(reinterpret_cast<char*>(c.token_ids.data()),
                     static_cast<std::streamsize>(ch.token_count * sizeof(std::int32_t)));
        }
        if (ch.k_bytes_len > 0u) {
            c.k_bytes.resize(static_cast<std::size_t>(ch.k_bytes_len));
            ifs.read(reinterpret_cast<char*>(c.k_bytes.data()),
                     static_cast<std::streamsize>(ch.k_bytes_len));
        }
        if (ch.v_bytes_len > 0u) {
            c.v_bytes.resize(static_cast<std::size_t>(ch.v_bytes_len));
            ifs.read(reinterpret_cast<char*>(c.v_bytes.data()),
                     static_cast<std::streamsize>(ch.v_bytes_len));
        }
        if (ch.qsa_i8_len > 0u) {
            c.qsa_k_i8.resize(static_cast<std::size_t>(ch.qsa_i8_len));
            ifs.read(reinterpret_cast<char*>(c.qsa_k_i8.data()),
                     static_cast<std::streamsize>(ch.qsa_i8_len * sizeof(std::int8_t)));
        }
        if (ch.qsa_sc_len > 0u) {
            c.qsa_k_scale.resize(static_cast<std::size_t>(ch.qsa_sc_len));
            ifs.read(reinterpret_cast<char*>(c.qsa_k_scale.data()),
                     static_cast<std::streamsize>(ch.qsa_sc_len * sizeof(float)));
        }
        if (ch.centroid_len > 0u) {
            c.qsa_centroid.resize(ch.centroid_len);
            ifs.read(reinterpret_cast<char*>(c.qsa_centroid.data()),
                     static_cast<std::streamsize>(ch.centroid_len * sizeof(float)));
        } else if (c.has_qsa) {
            compute_qsa_centroid(c);
        }
        if (!ifs.good()) {
            return Status::invalid_argument("kv_bank: truncated chunk payload", __FILE__, __LINE__);
        }
        if (c.chunk_id > max_id) max_id = c.chunk_id;
        loaded.push_back(std::move(c));
    }

    std::lock_guard<std::mutex> lk(mu_);
    chunks_ = std::move(loaded);
    next_chunk_id_ = std::max<std::uint64_t>(fhdr.next_chunk_id, max_id + 1u);
    captures_completed_ = fhdr.captures_completed;
    last_captured_chunk_id_ = max_id;
    index_dirty_ = true;
    return Status::make_ok();
}

MuseKvBankSelectResult MuseKvBankRuntime::select_chunks(
    const std::vector<std::int32_t>& query_token_ids,
    std::uint32_t top_k,
    float min_score,
    std::uint32_t max_pages) {
    const auto t0 = std::chrono::steady_clock::now();
    MuseKvBankSelectResult res{};
    if (query_token_ids.empty() || top_k == 0u) {
        res.zero_fired = true;
        return res;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (index_dirty_) {
        rebuild_index_locked();
    }
    if (indexed_live_chunks_ == 0u) {
        res.zero_fired = true;
        return res;
    }

    std::vector<std::int32_t> q_uni;
    std::vector<std::pair<std::int32_t, std::int32_t>> q_bi;
    q_uni.reserve(query_token_ids.size());
    q_bi.reserve(query_token_ids.size());
    for (std::size_t i = 0u; i < query_token_ids.size(); ++i) {
        const std::int32_t t0_id = query_token_ids[i];
        if (!is_indexable_token(t0_id)) continue;
        q_uni.push_back(t0_id);
        if (i + 1u < query_token_ids.size()) {
            const std::int32_t t1_id = query_token_ids[i + 1u];
            if (is_indexable_token(t1_id)) {
                q_bi.emplace_back(t0_id, t1_id);
            }
        }
    }
    std::sort(q_uni.begin(), q_uni.end());
    q_uni.erase(std::unique(q_uni.begin(), q_uni.end()), q_uni.end());
    if (q_uni.empty()) {
        res.zero_fired = true;
        return res;
    }

    const float n_docs = static_cast<float>(indexed_live_chunks_);
    const float eff_n = std::max(n_docs, 16.0f);
    auto bpe_prior = [](std::int32_t tok) -> float {
        if (tok < 512) return 0.15f;
        if (tok < 1024) return 0.40f;
        return 1.0f;
    };
    auto token_weight = [&](std::int32_t tok) -> float {
        const auto it = token_to_chunks_.find(tok);
        if (it == token_to_chunks_.end() || it->second.empty()) return 0.0f;
        const float df = static_cast<float>(it->second.size());
        if (indexed_live_chunks_ >= 4u && (df / n_docs) > 0.45f) {
            return 0.05f * bpe_prior(tok);
        }
        const float raw = std::log((eff_n + 2.0f) / (df + 1.0f));
        return std::max(0.5f, std::min(6.0f, raw)) * bpe_prior(tok);
    };

    std::unordered_map<std::uint32_t, float> raw_scores;
    std::unordered_map<std::uint32_t, std::uint32_t> rare_uni_hits;
    std::unordered_map<std::uint32_t, std::uint32_t> rare_bi_hits;
    raw_scores.reserve(64u);
    for (std::int32_t tok : q_uni) {
        const auto it = token_to_chunks_.find(tok);
        if (it == token_to_chunks_.end()) continue;
        const float df_ratio = static_cast<float>(it->second.size()) / n_docs;
        const bool is_rare = (tok >= 512) && ((indexed_live_chunks_ < 4u) || (df_ratio <= 0.25f));
        const float w = token_weight(tok);
        for (std::uint32_t ci : it->second) {
            raw_scores[ci] += w;
            if (is_rare) rare_uni_hits[ci] += 1u;
        }
    }

    std::unordered_set<std::uint64_t> seen_bi;
    seen_bi.reserve(q_bi.size() * 2u + 1u);
    for (const auto& [t0_id, t1_id] : q_bi) {
        const std::uint64_t bg = pack_bigram(t0_id, t1_id);
        if (!seen_bi.insert(bg).second) continue;
        const auto it = bigram_to_chunks_.find(bg);
        if (it == bigram_to_chunks_.end()) continue;
        const float w = 1.5f * std::max(token_weight(t0_id), token_weight(t1_id));
        const float df_b = static_cast<float>(it->second.size());
        const bool is_rare_bi =
            (t0_id >= 512 || t1_id >= 512) &&
            ((indexed_live_chunks_ < 4u) || ((df_b / n_docs) <= 0.25f));
        const float bi_mult =
            (indexed_live_chunks_ >= 4u && (df_b / n_docs) > 0.35f) ? 0.1f : 1.0f;
        for (std::uint32_t ci : it->second) {
            raw_scores[ci] += w * bi_mult;
            if (is_rare_bi) rare_bi_hits[ci] += 1u;
        }
    }

    const float denom = std::sqrt(static_cast<float>(q_uni.size())) + 1.0f;
    struct ScoredChunk {
        std::uint32_t idx;
        float score;
    };
    std::vector<ScoredChunk> cands;
    cands.reserve(raw_scores.size());
    for (const auto& [ci, sc] : raw_scores) {
        const std::uint32_t ru = rare_uni_hits.count(ci) ? rare_uni_hits[ci] : 0u;
        const std::uint32_t rb = rare_bi_hits.count(ci) ? rare_bi_hits[ci] : 0u;
        if (rb == 0u && ru < 2u) continue;
        const float norm_sc = sc / denom;
        if (norm_sc > res.best_score) {
            res.best_score = norm_sc;
        }
        if (norm_sc >= min_score) {
            cands.push_back(ScoredChunk{ci, norm_sc});
        }
    }

    std::sort(cands.begin(), cands.end(), [&](const ScoredChunk& a, const ScoredChunk& b) {
        if (std::fabs(a.score - b.score) > 1e-5f) return a.score > b.score;
        return chunks_[a.idx].chunk_id > chunks_[b.idx].chunk_id;
    });

    const std::uint64_t now_ts = now_unix_seconds();
    for (const auto& c : cands) {
        if (res.chunk_ids.size() >= top_k) break;
        auto& chunk = chunks_[c.idx];
        if (max_pages > 0u && res.selected_pages + chunk.num_pages > max_pages) {
            continue;
        }
        chunk.hit_count += 1u;
        chunk.last_hit_ts = now_ts;
        res.chunk_ids.push_back(chunk.chunk_id);
        res.scores.push_back(c.score);
        res.selected_pages += chunk.num_pages;
    }

    res.zero_fired = res.chunk_ids.empty();
    const auto t1 = std::chrono::steady_clock::now();
    res.search_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

MuseKvBankCompactResult MuseKvBankRuntime::compact(std::uint32_t max_live_pages) {
    std::lock_guard<std::mutex> lk(mu_);
    MuseKvBankCompactResult out{};
    std::vector<MuseKvBankChunk> kept;
    kept.reserve(chunks_.size());
    std::uint32_t live_pages = 0u;
    for (auto& c : chunks_) {
        if (c.tombstone || c.num_pages == 0u) {
            out.removed_tombstones += 1u;
            out.freed_pages += c.num_pages;
            continue;
        }
        live_pages += c.num_pages;
        kept.push_back(std::move(c));
    }

    if (max_live_pages > 0u && live_pages > max_live_pages && !kept.empty()) {
        std::vector<std::size_t> order(kept.size());
        for (std::size_t i = 0u; i < kept.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const std::uint64_t ta = std::max(kept[a].last_hit_ts, kept[a].timestamp_unix);
            const std::uint64_t tb = std::max(kept[b].last_hit_ts, kept[b].timestamp_unix);
            if (ta != tb) return ta < tb;
            if (kept[a].hit_count != kept[b].hit_count) return kept[a].hit_count < kept[b].hit_count;
            return kept[a].chunk_id < kept[b].chunk_id;
        });
        std::vector<std::uint8_t> drop(kept.size(), 0u);
        for (std::size_t idx : order) {
            if (live_pages <= max_live_pages) break;
            drop[idx] = 1u;
            live_pages -= kept[idx].num_pages;
            out.evicted_lru += 1u;
            out.freed_pages += kept[idx].num_pages;
        }
        std::vector<MuseKvBankChunk> final_kept;
        final_kept.reserve(kept.size() - out.evicted_lru);
        for (std::size_t i = 0u; i < kept.size(); ++i) {
            if (!drop[i]) final_kept.push_back(std::move(kept[i]));
        }
        kept = std::move(final_kept);
    }

    chunks_ = std::move(kept);
    index_dirty_ = true;
    out.remaining_chunks = static_cast<std::uint32_t>(chunks_.size());
    out.remaining_pages = live_pages;
    return out;
}

std::vector<MuseKvBankChunkSummary> MuseKvBankRuntime::list_chunks() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<MuseKvBankChunkSummary> out;
    out.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        MuseKvBankChunkSummary s{};
        s.chunk_id = c.chunk_id;
        s.timestamp_unix = c.timestamp_unix;
        s.hit_count = c.hit_count;
        s.last_hit_ts = c.last_hit_ts;
        s.num_pages = c.num_pages;
        s.token_count = static_cast<std::uint32_t>(c.token_ids.size());
        s.tombstone = c.tombstone;
        s.has_qsa = c.has_qsa;
        s.tag = c.tag;
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<MuseKvBankHotChunk> MuseKvBankRuntime::export_hot_chunks(
    std::uint64_t min_hits,
    std::uint32_t max_chunks) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const MuseKvBankChunk*> cands;
    cands.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        if (c.tombstone || c.num_pages == 0u || c.token_ids.empty()) continue;
        if (c.hit_count < min_hits) continue;
        cands.push_back(&c);
    }
    std::sort(cands.begin(), cands.end(), [](const MuseKvBankChunk* a, const MuseKvBankChunk* b) {
        if (a->hit_count != b->hit_count) return a->hit_count > b->hit_count;
        if (a->last_hit_ts != b->last_hit_ts) return a->last_hit_ts > b->last_hit_ts;
        return a->chunk_id > b->chunk_id;
    });
    const std::size_t limit =
        (max_chunks > 0u) ? std::min<std::size_t>(cands.size(), max_chunks) : cands.size();
    std::vector<MuseKvBankHotChunk> out;
    out.reserve(limit);
    for (std::size_t i = 0u; i < limit; ++i) {
        const auto& c = *cands[i];
        MuseKvBankHotChunk h{};
        h.chunk_id = c.chunk_id;
        h.timestamp_unix = c.timestamp_unix;
        h.hit_count = c.hit_count;
        h.last_hit_ts = c.last_hit_ts;
        h.num_pages = c.num_pages;
        h.tag = c.tag;
        h.token_ids = c.token_ids;
        out.push_back(std::move(h));
    }
    return out;
}

bool MuseKvBankRuntime::mounted_matches(const std::vector<std::uint64_t>& chunk_ids) const {
    std::lock_guard<std::mutex> lk(mu_);
    return mounted_chunk_ids_ == chunk_ids;
}

Status MuseKvBankRuntime::release_device_scratch_locked() noexcept {
    Status first = Status::make_ok();
    auto free_ptr = [&](void* ptr) {
        if (ptr == nullptr) return;
        const hipError_t err = hipFree(ptr);
        if (err != hipSuccess && first.ok()) {
            first = Status::hip_error("kv_bank hipFree", hipGetErrorString(err), __FILE__, __LINE__);
        }
    };
    if (mounted_device_ >= 0) {
        (void)hipSetDevice(mounted_device_);
    }
    free_ptr(scratch_.d_bank_pages);
    free_ptr(scratch_.d_block_tables);
    free_ptr(scratch_.d_shifted_pos);
    free_ptr(scratch_.d_qsa_k_i8);
    free_ptr(scratch_.d_qsa_k_scale);
    scratch_ = DeviceScratch{};
    return first;
}

Status MuseKvBankRuntime::maybe_capture_prefill(
    const ::shelf::runtime::HostExecutionContext& ctx,
    int device_id,
    hipStream_t stream) {
    if (!capture_armed()) return Status::make_ok();
    std::lock_guard<std::mutex> lk(mu_);
    if (!capture_armed_) return Status::make_ok();
    if (ctx.num_requests != 1u || ctx.actual_rows <= 1u ||
        ctx.row_sequence_slots == nullptr || ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }
    if (ctx.model_state.kv_dtype != static_cast<std::uint32_t>(::shelf::kernel::KVCacheDType::ROTG4)) {
        capture_armed_ = false;
        capture_flag_.store(false, std::memory_order_release);
        return Status::unsupported("kv_bank: only RotG4 KV capture is supported", __FILE__, __LINE__);
    }
    const auto& rkv = ctx.model_state.kv_rotg4;
    if (rkv.num_attention_layers == 0u || rkv.page_tokens == 0u ||
        rkv.k_bytes_per_page == 0u || rkv.v_bytes_per_page == 0u) {
        return Status::invalid_state("kv_bank: invalid RotG4 KV view", __FILE__, __LINE__);
    }
    const std::uint32_t stride = ctx.model_state.block_table.block_table_stride;
    if (capture_start_page_ >= stride ||
        capture_num_pages_ == 0u ||
        capture_start_page_ + capture_num_pages_ > stride) {
        capture_armed_ = false;
        capture_flag_.store(false, std::memory_order_release);
        return Status::invalid_argument("kv_bank: capture page range exceeds stride", __FILE__, __LINE__);
    }

    if (hipStreamSynchronize(stream) != hipSuccess) {
        return Status::hip_error("kv_bank capture sync", "hipStreamSynchronize failed", __FILE__, __LINE__);
    }

    std::uint32_t slot = 0u;
    if (hipMemcpy(&slot, ctx.row_sequence_slots, sizeof(slot), hipMemcpyDeviceToHost) != hipSuccess) {
        return Status::hip_error("kv_bank capture slot", "hipMemcpy failed", __FILE__, __LINE__);
    }
    if (slot >= ctx.model_state.block_table.max_sequences) {
        return Status::invalid_state("kv_bank: sequence slot out of range", __FILE__, __LINE__);
    }

    std::vector<std::uint32_t> src_pages(capture_num_pages_, 0u);
    const std::uint32_t* bt_row =
        ctx.model_state.block_table.block_tables + static_cast<std::size_t>(slot) * stride +
        capture_start_page_;
    if (hipMemcpy(src_pages.data(), bt_row,
                  static_cast<std::size_t>(capture_num_pages_) * sizeof(std::uint32_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        return Status::hip_error("kv_bank capture block_table", "hipMemcpy failed", __FILE__, __LINE__);
    }

    MuseKvBankChunk chunk{};
    chunk.chunk_id = next_chunk_id_++;
    chunk.timestamp_unix = now_unix_seconds();
    chunk.num_pages = capture_num_pages_;
    chunk.page_tokens = rkv.page_tokens;
    chunk.num_layers = rkv.num_attention_layers;
    chunk.kv_heads = rkv.kv_heads;
    chunk.head_dim = rkv.head_dim;
    chunk.k_bytes_per_page = rkv.k_bytes_per_page;
    chunk.v_bytes_per_page = rkv.v_bytes_per_page;
    chunk.dtype = ::shelf::kernel::KVCacheDType::ROTG4;
    chunk.rotg4_format = rkv.format;
    chunk.tag = capture_tag_;

    if (!capture_explicit_tokens_.empty()) {
        chunk.token_ids = capture_explicit_tokens_;
    } else if (ctx.external_input_count >= 1u && ctx.external_inputs[0] != nullptr &&
               ctx.row_positions != nullptr) {
        std::uint32_t first_pos = 0u;
        if (hipMemcpy(&first_pos, ctx.row_positions, sizeof(first_pos), hipMemcpyDeviceToHost) == hipSuccess) {
            const std::uint32_t cap_begin = capture_start_page_ * rkv.page_tokens;
            const std::uint32_t cap_end = (capture_start_page_ + capture_num_pages_) * rkv.page_tokens;
            const std::uint32_t batch_end = first_pos + ctx.actual_rows;
            const std::uint32_t ov_begin = std::max(cap_begin, first_pos);
            const std::uint32_t ov_end = std::min(cap_end, batch_end);
            if (ov_end > ov_begin) {
                const std::uint32_t cnt = ov_end - ov_begin;
                const std::uint32_t off = ov_begin - first_pos;
                chunk.token_ids.resize(cnt);
                const auto* dev_toks = static_cast<const std::int32_t*>(ctx.external_inputs[0]) + off;
                if (hipMemcpy(chunk.token_ids.data(), dev_toks,
                              static_cast<std::size_t>(cnt) * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost) != hipSuccess) {
                    chunk.token_ids.clear();
                }
            }
        }
    }

    const std::size_t k_layer_stride = static_cast<std::size_t>(rkv.k_bytes_per_layer);
    const std::size_t v_layer_stride = static_cast<std::size_t>(rkv.v_bytes_per_layer);
    const std::size_t k_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.k_bytes_per_page;
    const std::size_t v_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.v_bytes_per_page;

    chunk.k_bytes.resize(static_cast<std::size_t>(chunk.num_layers) * chunk.num_pages * chunk.k_bytes_per_page);
    chunk.v_bytes.resize(static_cast<std::size_t>(chunk.num_layers) * chunk.num_pages * chunk.v_bytes_per_page);

    for (std::uint32_t l = 0u; l < chunk.num_layers; ++l) {
        for (std::uint32_t p = 0u; p < chunk.num_pages; ++p) {
            const std::uint32_t phys = src_pages[p];
            if (phys >= rkv.num_pages) {
                capture_armed_ = false;
                capture_flag_.store(false, std::memory_order_release);
                return Status::invalid_state("kv_bank: captured page out of range", __FILE__, __LINE__);
            }
            const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr &&
                                  phys >= rkv.vram_num_pages);
            const std::uint32_t lp = is_host ? (phys - rkv.vram_num_pages) : phys;
            const std::uint8_t* src_k = is_host
                ? (rkv.k_host_pool + static_cast<std::size_t>(l) * k_host_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.k_bytes_per_page)
                : (rkv.k_pool + static_cast<std::size_t>(l) * k_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.k_bytes_per_page);
            const std::uint8_t* src_v = is_host
                ? (rkv.v_host_pool + static_cast<std::size_t>(l) * v_host_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.v_bytes_per_page)
                : (rkv.v_pool + static_cast<std::size_t>(l) * v_layer_stride +
                   static_cast<std::size_t>(lp) * rkv.v_bytes_per_page);
            std::uint8_t* dst_k = chunk.k_bytes.data() +
                (static_cast<std::size_t>(l) * chunk.num_pages + p) * chunk.k_bytes_per_page;
            std::uint8_t* dst_v = chunk.v_bytes.data() +
                (static_cast<std::size_t>(l) * chunk.num_pages + p) * chunk.v_bytes_per_page;
            if (hipMemcpy(dst_k, src_k, chunk.k_bytes_per_page, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(dst_v, src_v, chunk.v_bytes_per_page, hipMemcpyDeviceToHost) != hipSuccess) {
                return Status::hip_error("kv_bank capture page D2H", "hipMemcpy failed", __FILE__, __LINE__);
            }
        }
    }

    if (global_muse_qsa_sidecar().fast_active()) {
        const MuseQsaDeviceView qv = global_muse_qsa_sidecar().device_view(device_id);
        const std::uint32_t blk_start = capture_start_page_ * 4u;
        const std::uint32_t blk_count = capture_num_pages_ * 4u;
        if (qv.k_cache_i8 != nullptr && qv.k_cache_scale != nullptr &&
            slot < qv.max_sequences && blk_start + blk_count <= qv.max_blocks) {
            chunk.has_qsa = true;
            chunk.qsa_k_i8.resize(
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count * kMuseQsaHeadDim);
            chunk.qsa_k_scale.resize(
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * blk_count);
            for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
                const std::size_t src_base =
                    (static_cast<std::size_t>(slot) * kMuseQsaGlobalLayers + gl) * qv.max_blocks +
                    blk_start;
                const std::size_t dst_base = static_cast<std::size_t>(gl) * blk_count;
                if (hipMemcpy(chunk.qsa_k_i8.data() + dst_base * kMuseQsaHeadDim,
                              qv.k_cache_i8 + src_base * kMuseQsaHeadDim,
                              static_cast<std::size_t>(blk_count) * kMuseQsaHeadDim * sizeof(std::int8_t),
                              hipMemcpyDeviceToHost) != hipSuccess ||
                    hipMemcpy(chunk.qsa_k_scale.data() + dst_base,
                              qv.k_cache_scale + src_base,
                              static_cast<std::size_t>(blk_count) * sizeof(float),
                              hipMemcpyDeviceToHost) != hipSuccess) {
                    return Status::hip_error("kv_bank capture QSA D2H", "hipMemcpy failed", __FILE__, __LINE__);
                }
            }
            compute_qsa_centroid(chunk);
        }
    }

    if (!capture_append_) {
        chunks_.clear();
    } else {
        if (capture_auto_tombstone_tag_ && !chunk.tag.empty()) {
            for (auto& prev : chunks_) {
                if (!prev.tombstone && prev.tag == chunk.tag) {
                    prev.tombstone = true;
                }
            }
        }
        if (capture_auto_tombstone_qsa_th_ > 0.0f && !chunk.qsa_centroid.empty()) {
            for (auto& prev : chunks_) {
                if (!prev.tombstone && !prev.qsa_centroid.empty()) {
                    const float sim = cosine_qsa_centroid(prev.qsa_centroid, chunk.qsa_centroid);
                    if (sim >= capture_auto_tombstone_qsa_th_) {
                        prev.tombstone = true;
                    }
                }
            }
        }
    }

    last_captured_chunk_id_ = chunk.chunk_id;
    captures_completed_ += 1u;
    chunks_.push_back(std::move(chunk));
    index_dirty_ = true;
    capture_armed_ = false;
    capture_tag_.clear();
    capture_explicit_tokens_.clear();
    capture_flag_.store(false, std::memory_order_release);
    return Status::make_ok();
}

Status MuseKvBankRuntime::mount_selected_locked(
    ::shelf::state::PagedKVPool& kv_pool,
    int device_id,
    hipStream_t stream,
    const std::vector<const MuseKvBankChunk*>& selected) {
    std::vector<std::uint64_t> want_ids;
    want_ids.reserve(selected.size());
    for (const auto* c : selected) {
        if (c != nullptr) want_ids.push_back(c->chunk_id);
    }
    if (mounted_pool_ == &kv_pool && mounted_device_ == device_id &&
        mounted_chunk_ids_ == want_ids &&
        (!want_ids.empty() || mounted_pages_.empty())) {
        return Status::make_ok();
    }

    if (!mounted_pages_.empty()) {
        auto* prev_pool = (mounted_pool_ != nullptr) ? mounted_pool_ : &kv_pool;
        const Status ust = prev_pool->release_many(mounted_pages_);
        mounted_pages_.clear();
        mounted_chunk_ids_.clear();
        mounted_pool_ = nullptr;
        mount_flag_.store(false, std::memory_order_release);
        mounted_tokens_.store(0u, std::memory_order_release);
        if (!ust.ok()) return ust;
    }

    std::uint32_t total_pages = 0u;
    bool all_have_qsa = !selected.empty();
    const MuseKvBankChunk* first_live = nullptr;
    for (const auto* c : selected) {
        if (c == nullptr || c->tombstone || c->num_pages == 0u) continue;
        if (first_live == nullptr) first_live = c;
        total_pages += c->num_pages;
        if (!c->has_qsa) all_have_qsa = false;
    }
    if (total_pages == 0u || first_live == nullptr) {
        mounted_qsa_blocks_ = 0u;
        scratch_.qsa_uploaded = false;
        mounted_chunk_ids_.clear();
        return Status::make_ok();
    }

    if (kv_pool.dtype() != ::shelf::kernel::KVCacheDType::ROTG4 ||
        kv_pool.num_attention_layers() != first_live->num_layers ||
        kv_pool.page_tokens() != first_live->page_tokens) {
        return Status::invalid_argument("kv_bank: mount pool layout mismatch", __FILE__, __LINE__);
    }
    if (device_id >= 0 && hipSetDevice(device_id) != hipSuccess) {
        return Status::hip_error("kv_bank mount hipSetDevice", "failed", __FILE__, __LINE__);
    }

    std::vector<::shelf::state::PageId> alloc_pages;
    alloc_pages.reserve(total_pages);
    for (std::uint32_t i = 0u; i < total_pages; ++i) {
        auto res = kv_pool.allocate();
        if (!res.ok()) {
            (void)kv_pool.release_many(alloc_pages);
            return res.status();
        }
        alloc_pages.push_back(res.value());
    }

    const auto rkv = ::shelf::state::make_paged_kv_rotg4_view(kv_pool);
    const std::size_t k_layer_stride = static_cast<std::size_t>(rkv.k_bytes_per_layer);
    const std::size_t v_layer_stride = static_cast<std::size_t>(rkv.v_bytes_per_layer);
    const std::size_t k_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.k_bytes_per_page;
    const std::size_t v_host_layer_stride =
        static_cast<std::size_t>(rkv.host_num_pages) * rkv.v_bytes_per_page;

    std::uint32_t page_cursor = 0u;
    for (const auto* cp : selected) {
        if (cp == nullptr || cp->tombstone || cp->num_pages == 0u) continue;
        const auto& c = *cp;
        for (std::uint32_t p = 0u; p < c.num_pages; ++p) {
            const std::uint32_t dst_page = alloc_pages[page_cursor + p];
            const Status cst = kv_pool.clear_sink_device_if_dirty(dst_page, stream);
            if (!cst.ok()) {
                (void)kv_pool.release_many(alloc_pages);
                return cst;
            }
            const bool is_host = (rkv.k_host_pool != nullptr && rkv.v_host_pool != nullptr &&
                                  dst_page >= rkv.vram_num_pages);
            const std::uint32_t lp = is_host ? (dst_page - rkv.vram_num_pages) : dst_page;
            for (std::uint32_t l = 0u; l < c.num_layers; ++l) {
                std::uint8_t* dst_k = is_host
                    ? (rkv.k_host_pool + static_cast<std::size_t>(l) * k_host_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.k_bytes_per_page)
                    : (rkv.k_pool + static_cast<std::size_t>(l) * k_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.k_bytes_per_page);
                std::uint8_t* dst_v = is_host
                    ? (rkv.v_host_pool + static_cast<std::size_t>(l) * v_host_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.v_bytes_per_page)
                    : (rkv.v_pool + static_cast<std::size_t>(l) * v_layer_stride +
                       static_cast<std::size_t>(lp) * rkv.v_bytes_per_page);
                const std::uint8_t* src_k = c.k_bytes.data() +
                    (static_cast<std::size_t>(l) * c.num_pages + p) * c.k_bytes_per_page;
                const std::uint8_t* src_v = c.v_bytes.data() +
                    (static_cast<std::size_t>(l) * c.num_pages + p) * c.v_bytes_per_page;
                if (hipMemcpyAsync(dst_k, src_k, c.k_bytes_per_page, hipMemcpyHostToDevice, stream) != hipSuccess ||
                    hipMemcpyAsync(dst_v, src_v, c.v_bytes_per_page, hipMemcpyHostToDevice, stream) != hipSuccess) {
                    (void)kv_pool.release_many(alloc_pages);
                    return Status::hip_error("kv_bank mount page H2D", "hipMemcpyAsync failed", __FILE__, __LINE__);
                }
            }
        }
        page_cursor += c.num_pages;
    }

    if (mounted_device_ != device_id) {
        (void)release_device_scratch_locked();
        mounted_device_ = device_id;
    }
    if (scratch_.bank_pages_cap < total_pages) {
        if (scratch_.d_bank_pages != nullptr) (void)hipFree(scratch_.d_bank_pages);
        scratch_.d_bank_pages = nullptr;
        scratch_.bank_pages_cap = 0u;
        if (hipMalloc(&scratch_.d_bank_pages,
                      static_cast<std::size_t>(total_pages) * sizeof(std::uint32_t)) != hipSuccess) {
            (void)kv_pool.release_many(alloc_pages);
            return Status::hip_error("kv_bank alloc d_bank_pages", "hipMalloc failed", __FILE__, __LINE__);
        }
        scratch_.bank_pages_cap = total_pages;
    }
    if (hipMemcpyAsync(scratch_.d_bank_pages, alloc_pages.data(),
                       static_cast<std::size_t>(total_pages) * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        (void)kv_pool.release_many(alloc_pages);
        return Status::hip_error("kv_bank upload d_bank_pages", "hipMemcpyAsync failed", __FILE__, __LINE__);
    }

    mounted_qsa_blocks_ = 0u;
    scratch_.qsa_uploaded = false;
    if (all_have_qsa) {
        const std::uint32_t total_qsa_blocks = total_pages * 4u;
        if (scratch_.qsa_blocks_cap < total_qsa_blocks) {
            if (scratch_.d_qsa_k_i8 != nullptr) (void)hipFree(scratch_.d_qsa_k_i8);
            if (scratch_.d_qsa_k_scale != nullptr) (void)hipFree(scratch_.d_qsa_k_scale);
            scratch_.d_qsa_k_i8 = nullptr;
            scratch_.d_qsa_k_scale = nullptr;
            scratch_.qsa_blocks_cap = 0u;
            const std::size_t i8_bytes =
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * kMuseQsaHeadDim;
            const std::size_t sc_bytes =
                static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * sizeof(float);
            if (hipMalloc(&scratch_.d_qsa_k_i8, i8_bytes) != hipSuccess ||
                hipMalloc(&scratch_.d_qsa_k_scale, sc_bytes) != hipSuccess) {
                (void)kv_pool.release_many(alloc_pages);
                return Status::hip_error("kv_bank alloc QSA scratch", "hipMalloc failed", __FILE__, __LINE__);
            }
            scratch_.qsa_blocks_cap = total_qsa_blocks;
        }
        std::vector<std::int8_t> merged_i8(
            static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks * kMuseQsaHeadDim);
        std::vector<float> merged_sc(
            static_cast<std::size_t>(kMuseQsaGlobalLayers) * total_qsa_blocks);
        std::uint32_t blk_cursor = 0u;
        for (const auto* cp : selected) {
            if (cp == nullptr || cp->tombstone || cp->num_pages == 0u) continue;
            const auto& c = *cp;
            const std::uint32_t cb = c.num_pages * 4u;
            for (std::uint32_t gl = 0u; gl < kMuseQsaGlobalLayers; ++gl) {
                std::memcpy(
                    merged_i8.data() + (static_cast<std::size_t>(gl) * total_qsa_blocks + blk_cursor) * kMuseQsaHeadDim,
                    c.qsa_k_i8.data() + static_cast<std::size_t>(gl) * cb * kMuseQsaHeadDim,
                    static_cast<std::size_t>(cb) * kMuseQsaHeadDim);
                std::memcpy(
                    merged_sc.data() + static_cast<std::size_t>(gl) * total_qsa_blocks + blk_cursor,
                    c.qsa_k_scale.data() + static_cast<std::size_t>(gl) * cb,
                    static_cast<std::size_t>(cb) * sizeof(float));
            }
            blk_cursor += cb;
        }
        if (hipMemcpyAsync(scratch_.d_qsa_k_i8, merged_i8.data(), merged_i8.size(),
                           hipMemcpyHostToDevice, stream) != hipSuccess ||
            hipMemcpyAsync(scratch_.d_qsa_k_scale, merged_sc.data(), merged_sc.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
            (void)kv_pool.release_many(alloc_pages);
            return Status::hip_error("kv_bank upload QSA keys", "hipMemcpyAsync failed", __FILE__, __LINE__);
        }
        mounted_qsa_blocks_ = total_qsa_blocks;
        scratch_.qsa_uploaded = true;
    }

    if (hipStreamSynchronize(stream) != hipSuccess) {
        (void)kv_pool.release_many(alloc_pages);
        return Status::hip_error("kv_bank mount sync", "hipStreamSynchronize failed", __FILE__, __LINE__);
    }

    mounted_pages_ = std::move(alloc_pages);
    mounted_chunk_ids_ = std::move(want_ids);
    mounted_pool_ = &kv_pool;
    mounted_tokens_.store(total_pages * first_live->page_tokens, std::memory_order_release);
    mount_flag_.store(true, std::memory_order_release);
    return Status::make_ok();
}

Status MuseKvBankRuntime::mount(
    ::shelf::state::PagedKVPool& kv_pool,
    int device_id,
    hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const MuseKvBankChunk*> live;
    live.reserve(chunks_.size());
    for (const auto& c : chunks_) {
        if (!c.tombstone && c.num_pages > 0u) {
            live.push_back(&c);
        }
    }
    return mount_selected_locked(kv_pool, device_id, stream, live);
}

Status MuseKvBankRuntime::mount_chunks(
    ::shelf::state::PagedKVPool& kv_pool,
    int device_id,
    hipStream_t stream,
    const std::vector<std::uint64_t>& chunk_ids) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<const MuseKvBankChunk*> selected;
    selected.reserve(chunk_ids.size());
    for (std::uint64_t cid : chunk_ids) {
        for (const auto& c : chunks_) {
            if (c.chunk_id == cid && !c.tombstone && c.num_pages > 0u) {
                selected.push_back(&c);
                break;
            }
        }
    }
    return mount_selected_locked(kv_pool, device_id, stream, selected);
}

Status MuseKvBankRuntime::unmount(::shelf::state::PagedKVPool* kv_pool) {
    std::lock_guard<std::mutex> lk(mu_);
    Status st = Status::make_ok();
    auto* target_pool = (kv_pool != nullptr) ? kv_pool : mounted_pool_;
    if (!mounted_pages_.empty() && target_pool != nullptr) {
        st = target_pool->release_many(mounted_pages_);
    }
    mounted_pages_.clear();
    mounted_chunk_ids_.clear();
    mounted_pool_ = nullptr;
    mounted_qsa_blocks_ = 0u;
    scratch_.qsa_uploaded = false;
    mount_flag_.store(false, std::memory_order_release);
    mounted_tokens_.store(0u, std::memory_order_release);
    return st;
}

Status MuseKvBankRuntime::clear(::shelf::state::PagedKVPool* kv_pool) {
    Status first = unmount(kv_pool);
    std::lock_guard<std::mutex> lk(mu_);
    capture_armed_ = false;
    capture_tag_.clear();
    capture_explicit_tokens_.clear();
    capture_flag_.store(false, std::memory_order_release);
    chunks_.clear();
    token_to_chunks_.clear();
    bigram_to_chunks_.clear();
    indexed_live_chunks_ = 0u;
    index_dirty_ = true;
    const Status sst = release_device_scratch_locked();
    if (first.ok() && !sst.ok()) first = sst;
    return first;
}

Status MuseKvBankRuntime::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    Status first = Status::make_ok();
    if (!mounted_pages_.empty() && mounted_pool_ != nullptr) {
        first = mounted_pool_->release_many(mounted_pages_);
    }
    mounted_pages_.clear();
    mounted_chunk_ids_.clear();
    mounted_pool_ = nullptr;
    mounted_qsa_blocks_ = 0u;
    mount_flag_.store(false, std::memory_order_release);
    mounted_tokens_.store(0u, std::memory_order_release);
    capture_armed_ = false;
    capture_tag_.clear();
    capture_explicit_tokens_.clear();
    capture_flag_.store(false, std::memory_order_release);
    chunks_.clear();
    token_to_chunks_.clear();
    bigram_to_chunks_.clear();
    indexed_live_chunks_ = 0u;
    index_dirty_ = true;
    const Status sst = release_device_scratch_locked();
    if (first.ok() && !sst.ok()) first = sst;
    return first;
}

Status MuseKvBankRuntime::prepare_step_view(
    const ::shelf::runtime::HostExecutionContext& ctx,
    int device_id,
    bool build_shifted_positions,
    hipStream_t stream,
    MuseKvBankStepView& out_view) {
    out_view = MuseKvBankStepView{};
    if (!mount_active()) return Status::make_ok();
    std::lock_guard<std::mutex> lk(mu_);
    if (mounted_pages_.empty() || ctx.num_requests != 1u ||
        ctx.actual_rows == 0u || ctx.row_sequence_slots == nullptr ||
        ctx.row_positions == nullptr || ctx.model_state.block_table.block_tables == nullptr) {
        return Status::make_ok();
    }
    if (mounted_device_ >= 0 && device_id >= 0 && mounted_device_ != device_id) {
        return Status::make_ok();
    }

    const std::uint32_t m_pages = static_cast<std::uint32_t>(mounted_pages_.size());
    const std::uint32_t orig_stride = ctx.model_state.block_table.block_table_stride;
    const std::uint32_t max_seq = std::max<std::uint32_t>(1u, ctx.model_state.block_table.max_sequences);
    const std::uint32_t dst_stride = orig_stride + m_pages;
    if (scratch_.bt_max_seq < max_seq || scratch_.bt_stride < dst_stride) {
        if (scratch_.d_block_tables != nullptr) (void)hipFree(scratch_.d_block_tables);
        scratch_.d_block_tables = nullptr;
        scratch_.bt_max_seq = 0u;
        scratch_.bt_stride = 0u;
        const std::size_t bytes =
            static_cast<std::size_t>(max_seq) * dst_stride * sizeof(std::uint32_t);
        if (hipMalloc(&scratch_.d_block_tables, bytes) != hipSuccess) {
            return Status::hip_error("kv_bank alloc d_block_tables", "hipMalloc failed", __FILE__, __LINE__);
        }
        scratch_.bt_max_seq = max_seq;
        scratch_.bt_stride = dst_stride;
    }

    if (build_shifted_positions && scratch_.pos_cap < ctx.actual_rows) {
        if (scratch_.d_shifted_pos != nullptr) (void)hipFree(scratch_.d_shifted_pos);
        scratch_.d_shifted_pos = nullptr;
        scratch_.pos_cap = 0u;
        if (hipMalloc(&scratch_.d_shifted_pos,
                      static_cast<std::size_t>(ctx.actual_rows) * sizeof(std::uint32_t)) != hipSuccess) {
            return Status::hip_error("kv_bank alloc d_shifted_pos", "hipMalloc failed", __FILE__, __LINE__);
        }
        scratch_.pos_cap = ctx.actual_rows;
    }

    const std::uint32_t pos_offset = mounted_tokens_.load(std::memory_order_acquire);
    hipLaunchKernelGGL(
        muse_kv_bank_build_step_kernel,
        dim3(1u), dim3(256u), 0u, stream,
        ctx.row_sequence_slots,
        ctx.model_state.block_table.block_tables,
        orig_stride,
        max_seq,
        scratch_.d_bank_pages,
        m_pages,
        scratch_.d_block_tables,
        scratch_.bt_stride,
        build_shifted_positions ? ctx.row_positions : nullptr,
        build_shifted_positions ? scratch_.d_shifted_pos : nullptr,
        ctx.actual_rows,
        pos_offset);
    if (hipGetLastError() != hipSuccess) {
        return Status::hip_error("kv_bank build_step kernel", "launch failed", __FILE__, __LINE__);
    }

    if (build_shifted_positions && scratch_.qsa_uploaded && mounted_qsa_blocks_ > 0u &&
        global_muse_qsa_sidecar().fast_active()) {
        const std::uint32_t max_seq_len = std::max<std::uint32_t>(4096u, scratch_.bt_stride * 16u);
        const Status qst = global_muse_qsa_sidecar().ensure_device_ready(device_id, max_seq, max_seq_len);
        if (!qst.ok()) return qst;
        const MuseQsaDeviceView qv = global_muse_qsa_sidecar().device_view(device_id);
        if (qv.k_cache_i8 != nullptr && qv.k_cache_scale != nullptr &&
            mounted_qsa_blocks_ <= qv.max_blocks) {
            hipLaunchKernelGGL(
                muse_kv_bank_copy_qsa_keys_kernel,
                dim3(kMuseQsaGlobalLayers), dim3(256u), 0u, stream,
                ctx.row_sequence_slots,
                ctx.row_positions,
                scratch_.d_qsa_k_i8,
                scratch_.d_qsa_k_scale,
                mounted_qsa_blocks_,
                qv.k_cache_i8,
                qv.k_cache_scale,
                qv.max_sequences,
                qv.max_blocks);
            if (hipGetLastError() != hipSuccess) {
                return Status::hip_error("kv_bank copy_qsa kernel", "launch failed", __FILE__, __LINE__);
            }
        }
    }

    out_view.active = true;
    out_view.table.block_tables = scratch_.d_block_tables;
    out_view.table.max_sequences = max_seq;
    out_view.table.block_table_stride = scratch_.bt_stride;
    out_view.shifted_positions = build_shifted_positions ? scratch_.d_shifted_pos : nullptr;
    out_view.pos_offset = pos_offset;
    out_view.bank_pages = m_pages;
    return Status::make_ok();
}

MuseKvBankSnapshot MuseKvBankRuntime::snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    MuseKvBankSnapshot s{};
    s.capture_armed = capture_armed_;
    s.mounted = !mounted_pages_.empty();
    s.total_chunks = static_cast<std::uint32_t>(chunks_.size());
    std::uint32_t live = 0u;
    std::uint32_t lpages = 0u;
    std::uint64_t bytes = 0u;
    for (const auto& c : chunks_) {
        bytes += c.k_bytes.size() + c.v_bytes.size() +
                 c.qsa_k_i8.size() + c.qsa_k_scale.size() * sizeof(float) +
                 c.token_ids.size() * sizeof(std::int32_t);
        if (!c.tombstone && c.num_pages > 0u) {
            ++live;
            lpages += c.num_pages;
        }
    }
    s.live_chunks = live;
    s.live_pages = lpages;
    s.mounted_pages = static_cast<std::uint32_t>(mounted_pages_.size());
    s.mounted_tokens = mounted_tokens_.load(std::memory_order_acquire);
    s.total_bytes = bytes;
    s.last_captured_chunk_id = last_captured_chunk_id_;
    s.captures_completed = captures_completed_;
    s.mounted_chunk_ids = mounted_chunk_ids_;
    return s;
}

MuseKvBankRuntime& global_muse_kv_bank() noexcept {
    static MuseKvBankRuntime instance;
    return instance;
}

}
