#include <shelf/engine/mm_payload.h>

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
#include <limits>

namespace shelf::engine {

namespace {

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

bool validate_mrope_section(const uint32_t sec[3], uint32_t max_sum, std::string& error_out) {
    uint64_t sum = static_cast<uint64_t>(sec[0]) +
                   static_cast<uint64_t>(sec[1]) +
                   static_cast<uint64_t>(sec[2]);
    if (sum == 0u || sum > static_cast<uint64_t>(max_sum)) {
        error_out = "mm_payload invalid mrope_section";
        return false;
    }
    if (static_cast<uint64_t>(sec[1]) * 3u > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(sec[2]) * 3u > std::numeric_limits<uint32_t>::max()) {
        error_out = "mm_payload mrope_section overflow";
        return false;
    }
    return true;
}

bool validate_mrope_positions(const MmPayloadHostData& data, std::string& error_out) {
    if (std::any_of(data.pos_3d.begin(), data.pos_3d.end(),
                    [&](uint32_t pos) { return pos >= data.seq_len; })) {
        error_out = "mm_payload 3D position out of range";
        return false;
    }
    return true;
}

bool validate_embed_positions(
    const std::vector<uint32_t>& positions,
    uint32_t seq_len,
    std::string& error_out) {
    for (std::size_t i = 0u; i < positions.size(); ++i) {
        if (positions[i] >= seq_len) {
            error_out = "mm_payload embed position out of range";
            return false;
        }
        if (i > 0u && positions[i] <= positions[i - 1u]) {
            error_out = "mm_payload embed positions must be strictly increasing";
            return false;
        }
    }
    return true;
}

}  // namespace

bool load_mm_payload_host(
    const std::string& path,
    const MmPayloadExpectation& expected,
    MmPayloadHostData& out,
    std::string& error_out) {
    out = MmPayloadHostData{};
    error_out.clear();

    if (expected.seq_len == 0u || expected.hidden_size == 0u) {
        error_out = "invalid expected mm_payload dimensions";
        return false;
    }

    const int fd = path.find('\0') == std::string::npos
        ? ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) : -1;
    if (fd < 0) {
        error_out = "failed to open mm_payload_path";
        return false;
    }
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(::fdopen(fd, "rb"), std::fclose);
    if (!file) {
        ::close(fd);
        error_out = "failed to open mm_payload stream";
        return false;
    }
    struct stat info{};
    if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
        error_out = "mm_payload must be a regular file";
        return false;
    }
    if (info.st_size < 40) {
        error_out = "mm_payload file truncated (header)";
        return false;
    }
    const uint64_t total_bytes = static_cast<uint64_t>(info.st_size);
    if (expected.max_payload_bytes > 0u && total_bytes > expected.max_payload_bytes) {
        error_out = "mm_payload exceeds maximum allowed byte size";
        return false;
    }
    const auto read_bytes = [&](void* dst, std::size_t size) {
        return std::fread(dst, 1, size, file.get()) == size;
    };
    char magic[8]{};
    if (!read_bytes(magic, 8)) {
        error_out = "failed reading mm_payload magic";
        return false;
    }

    const bool is_v1 = (std::memcmp(magic, "SHLFMM01", 8) == 0);
    const bool is_v2 = (std::memcmp(magic, "SHLFMM02", 8) == 0);
    if (!is_v1 && !is_v2) {
        error_out = "invalid mm_payload magic";
        return false;
    }

    if (is_v1) {
        constexpr uint64_t kHeaderBytes = 40u;
        uint32_t hdr[8]{};
        if (!read_bytes(hdr, 32)) {
            error_out = "failed reading mm_payload header";
            return false;
        }
        const uint32_t version = hdr[0];
        const uint32_t num_embeds = hdr[1];
        const uint32_t hidden_size = hdr[2];
        const uint32_t seq_len = hdr[3];
        const uint32_t sec[3] = {hdr[4], hdr[5], hdr[6]};
        const uint32_t reserved = hdr[7];
        if (version != 1u || reserved != 0u) {
            error_out = "unsupported mm_payload version";
            return false;
        }
        if (seq_len != expected.seq_len) {
            error_out = "mm_payload seq_len mismatch";
            return false;
        }
        if (hidden_size != expected.hidden_size) {
            error_out = "mm_payload hidden_size mismatch";
            return false;
        }
        if (num_embeds == 0u || num_embeds > seq_len) {
            error_out = "mm_payload invalid num_embeds";
            return false;
        }
        if (!validate_mrope_section(sec, expected.max_mrope_section_sum, error_out)) {
            return false;
        }

        uint64_t pos_bytes = 0u;
        uint64_t mrope_elems = 0u;
        uint64_t mrope_bytes = 0u;
        uint64_t emb_elems = 0u;
        uint64_t emb_bytes = 0u;
        uint64_t expected_bytes = kHeaderBytes;
        if (!checked_mul_u64(num_embeds, sizeof(uint32_t), pos_bytes) ||
            !checked_mul_u64(3u, seq_len, mrope_elems) ||
            !checked_mul_u64(mrope_elems, sizeof(uint32_t), mrope_bytes) ||
            !checked_mul_u64(num_embeds, hidden_size, emb_elems) ||
            !checked_mul_u64(emb_elems, sizeof(bf16_t), emb_bytes) ||
            !checked_add_u64(expected_bytes, pos_bytes, expected_bytes) ||
            !checked_add_u64(expected_bytes, mrope_bytes, expected_bytes) ||
            !checked_add_u64(expected_bytes, emb_bytes, expected_bytes)) {
            error_out = "mm_payload size overflow";
            return false;
        }
        if (total_bytes != expected_bytes) {
            error_out = "mm_payload size mismatch";
            return false;
        }

        out.num_embeds = num_embeds;
        out.hidden_size = hidden_size;
        out.seq_len = seq_len;
        out.mrope_section[0] = sec[0];
        out.mrope_section[1] = sec[1];
        out.mrope_section[2] = sec[2];
        out.needs_gpu_encode = false;

        out.embed_positions.resize(num_embeds);
        if (!read_bytes(out.embed_positions.data(), pos_bytes)) {
            error_out = "failed reading mm_payload embed_positions";
            return false;
        }
        if (!validate_embed_positions(out.embed_positions, seq_len, error_out)) {
            return false;
        }

        out.pos_3d.resize(static_cast<std::size_t>(mrope_elems));
        out.embeds_bf16.resize(static_cast<std::size_t>(emb_elems));
        if (!read_bytes(out.pos_3d.data(), mrope_bytes) ||
            !read_bytes(out.embeds_bf16.data(), emb_bytes)) {
            error_out = "failed reading mm_payload body";
            return false;
        }
        if (std::any_of(out.embeds_bf16.begin(), out.embeds_bf16.end(),
                        [](bf16_t value) { return (value.data & 0x7f80u) == 0x7f80u; })) {
            error_out = "mm_payload non-finite embedding";
            return false;
        }
        return validate_mrope_positions(out, error_out);
    }

    if (!expected.allow_v2) {
        error_out = "SHLFMM02 payload requires native GPU vision encoder";
        return false;
    }
    constexpr uint64_t kHeaderBytes = 48u;
    if (total_bytes < kHeaderBytes) {
        error_out = "mm_payload v2 file truncated (header)";
        return false;
    }
    uint32_t hdr[10]{};
    if (!read_bytes(hdr, 40)) {
        error_out = "failed reading mm_payload v2 header";
        return false;
    }
    const uint32_t version = hdr[0];
    const uint32_t num_embeds = hdr[1];
    const uint32_t hidden_size = hdr[2];
    const uint32_t seq_len = hdr[3];
    const uint32_t sec[3] = {hdr[4], hdr[5], hdr[6]};
    const uint32_t num_images = hdr[7];
    const uint32_t num_patches = hdr[8];
    const uint32_t patch_dim = hdr[9];
    if (version != 2u) {
        error_out = "unsupported mm_payload v2 version";
        return false;
    }
    if (seq_len != expected.seq_len) {
        error_out = "mm_payload v2 seq_len mismatch";
        return false;
    }
    if (hidden_size != expected.hidden_size) {
        error_out = "mm_payload v2 hidden_size mismatch";
        return false;
    }
    if (expected.expected_out_hidden_size != 0u &&
        hidden_size != expected.expected_out_hidden_size) {
        error_out = "mm_payload v2 hidden_size does not match vision encoder output";
        return false;
    }
    if (num_embeds == 0u || num_embeds > seq_len) {
        error_out = "mm_payload v2 invalid num_embeds";
        return false;
    }
    if (!validate_mrope_section(sec, expected.max_mrope_section_sum, error_out)) {
        return false;
    }
    if (num_images == 0u || (expected.max_images > 0u && num_images > expected.max_images)) {
        error_out = "mm_payload v2 invalid num_images";
        return false;
    }
    if (num_patches == 0u || (expected.max_patches > 0u && num_patches > expected.max_patches)) {
        error_out = "mm_payload v2 invalid num_patches";
        return false;
    }
    if (patch_dim == 0u || (expected.max_patch_dim > 0u && patch_dim > expected.max_patch_dim)) {
        error_out = "mm_payload v2 invalid patch_dim";
        return false;
    }
    if (expected.expected_patch_dim != 0u && patch_dim != expected.expected_patch_dim) {
        error_out = "mm_payload v2 patch_dim mismatch";
        return false;
    }
    const uint32_t merge = expected.expected_spatial_merge_size;
    if (merge == 0u) {
        error_out = "mm_payload v2 invalid spatial_merge_size";
        return false;
    }

    uint64_t pos_bytes = 0u;
    uint64_t mrope_elems = 0u;
    uint64_t mrope_bytes = 0u;
    uint64_t grid_elems = 0u;
    uint64_t grid_bytes = 0u;
    uint64_t pix_elems = 0u;
    uint64_t pix_bytes = 0u;
    uint64_t expected_bytes = kHeaderBytes;
    if (!checked_mul_u64(num_embeds, sizeof(uint32_t), pos_bytes) ||
        !checked_mul_u64(3u, seq_len, mrope_elems) ||
        !checked_mul_u64(mrope_elems, sizeof(uint32_t), mrope_bytes) ||
        !checked_mul_u64(3u, num_images, grid_elems) ||
        !checked_mul_u64(grid_elems, sizeof(uint32_t), grid_bytes) ||
        !checked_mul_u64(num_patches, patch_dim, pix_elems) ||
        !checked_mul_u64(pix_elems, sizeof(bf16_t), pix_bytes) ||
        !checked_add_u64(expected_bytes, pos_bytes, expected_bytes) ||
        !checked_add_u64(expected_bytes, mrope_bytes, expected_bytes) ||
        !checked_add_u64(expected_bytes, grid_bytes, expected_bytes) ||
        !checked_add_u64(expected_bytes, pix_bytes, expected_bytes)) {
        error_out = "mm_payload v2 size overflow";
        return false;
    }
    if (total_bytes != expected_bytes) {
        error_out = "mm_payload v2 size mismatch";
        return false;
    }

    out.num_embeds = num_embeds;
    out.hidden_size = hidden_size;
    out.seq_len = seq_len;
    out.mrope_section[0] = sec[0];
    out.mrope_section[1] = sec[1];
    out.mrope_section[2] = sec[2];
    out.needs_gpu_encode = true;
    out.num_images = num_images;
    out.num_patches = num_patches;
    out.patch_dim = patch_dim;

    out.embed_positions.resize(num_embeds);
    if (!read_bytes(out.embed_positions.data(), pos_bytes)) {
        error_out = "failed reading mm_payload v2 embed_positions";
        return false;
    }
    if (!validate_embed_positions(out.embed_positions, seq_len, error_out)) {
        return false;
    }

    out.pos_3d.resize(static_cast<std::size_t>(mrope_elems));
    if (!read_bytes(out.pos_3d.data(), mrope_bytes)) {
        error_out = "failed reading mm_payload v2 pos_3d";
        return false;
    }

    if (!validate_mrope_positions(out, error_out)) return false;

    out.grid_thw.resize(static_cast<std::size_t>(grid_elems));
    if (!read_bytes(out.grid_thw.data(), grid_bytes)) {
        error_out = "failed reading mm_payload v2 grid_thw";
        return false;
    }

    uint64_t sum_patches = 0u;
    uint64_t sum_merged = 0u;
    for (uint32_t i = 0u; i < num_images; ++i) {
        const uint32_t gt = out.grid_thw[static_cast<std::size_t>(i) * 3u + 0u];
        const uint32_t gh = out.grid_thw[static_cast<std::size_t>(i) * 3u + 1u];
        const uint32_t gw = out.grid_thw[static_cast<std::size_t>(i) * 3u + 2u];
        if (gt == 0u || gh == 0u || gw == 0u || (gh % merge) != 0u || (gw % merge) != 0u) {
            error_out = "mm_payload v2 invalid grid_thw dimensions";
            return false;
        }
        uint64_t hw = 0u;
        uint64_t img_patches = 0u;
        uint64_t mhw = 0u;
        uint64_t img_merged = 0u;
        if (!checked_mul_u64(gh, gw, hw) ||
            !checked_mul_u64(gt, hw, img_patches) ||
            !checked_add_u64(sum_patches, img_patches, sum_patches) ||
            !checked_mul_u64(gh / merge, gw / merge, mhw) ||
            !checked_mul_u64(gt, mhw, img_merged) ||
            !checked_add_u64(sum_merged, img_merged, sum_merged)) {
            error_out = "mm_payload v2 grid_thw overflow";
            return false;
        }
    }
    if (sum_patches != num_patches) {
        error_out = "mm_payload v2 grid_thw patch sum mismatch";
        return false;
    }
    if (sum_merged != num_embeds) {
        error_out = "mm_payload v2 num_embeds does not match merged grid output rows";
        return false;
    }

    out.pixel_values_bf16.resize(static_cast<std::size_t>(pix_elems));
    if (!read_bytes(out.pixel_values_bf16.data(), pix_bytes)) {
        error_out = "failed reading mm_payload v2 pixel_values";
        return false;
    }
    return true;
}

}  // namespace shelf::engine
