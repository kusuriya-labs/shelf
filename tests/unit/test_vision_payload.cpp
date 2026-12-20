#include <shelf/engine/mm_payload.h>
#include "shelf/models/qwen4/vision/vision_weights.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_failed = 0;
int g_passed = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s%s%s\n", name, detail.empty() ? "" : " -> ", detail.c_str());
    }
}

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    buf.insert(buf.end(), b, b + 4);
}

std::vector<uint8_t> make_v1(
    uint32_t num_embeds,
    uint32_t hidden_size,
    uint32_t seq_len,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    uint32_t reserved,
    const std::vector<uint32_t>& positions) {
    std::vector<uint8_t> buf;
    const char magic[8] = {'S', 'H', 'L', 'F', 'M', 'M', '0', '1'};
    buf.insert(buf.end(), magic, magic + 8);
    write_u32(buf, 1u);
    write_u32(buf, num_embeds);
    write_u32(buf, hidden_size);
    write_u32(buf, seq_len);
    write_u32(buf, s0);
    write_u32(buf, s1);
    write_u32(buf, s2);
    write_u32(buf, reserved);
    for (uint32_t p : positions) write_u32(buf, p);
    buf.resize(buf.size() + static_cast<std::size_t>(3u) * seq_len * 4u, 0u);
    buf.resize(buf.size() + static_cast<std::size_t>(num_embeds) * hidden_size * 2u, 0u);
    return buf;
}

std::vector<uint8_t> make_v2(
    uint32_t num_embeds,
    uint32_t hidden_size,
    uint32_t seq_len,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    uint32_t num_images,
    uint32_t num_patches,
    uint32_t patch_dim,
    const std::vector<uint32_t>& positions,
    const std::vector<uint32_t>& grid_thw) {
    std::vector<uint8_t> buf;
    const char magic[8] = {'S', 'H', 'L', 'F', 'M', 'M', '0', '2'};
    buf.insert(buf.end(), magic, magic + 8);
    write_u32(buf, 2u);
    write_u32(buf, num_embeds);
    write_u32(buf, hidden_size);
    write_u32(buf, seq_len);
    write_u32(buf, s0);
    write_u32(buf, s1);
    write_u32(buf, s2);
    write_u32(buf, num_images);
    write_u32(buf, num_patches);
    write_u32(buf, patch_dim);
    for (uint32_t p : positions) write_u32(buf, p);
    buf.resize(buf.size() + static_cast<std::size_t>(3u) * seq_len * 4u, 0u);
    for (uint32_t g : grid_thw) write_u32(buf, g);
    buf.resize(buf.size() + static_cast<std::size_t>(num_patches) * patch_dim * 2u, 0u);
    return buf;
}

std::string write_temp_file(const fs::path& dir, const char* name, const std::vector<uint8_t>& bytes) {
    fs::path p = dir / name;
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return p.string();
}

void test_payloads(const fs::path& tmp) {
    using namespace shelf::engine;

    MmPayloadExpectation exp{};
    exp.seq_len = 8u;
    exp.hidden_size = 2048u;
    exp.allow_v2 = true;
    exp.expected_patch_dim = 1536u;
    exp.expected_spatial_merge_size = 2u;
    exp.expected_out_hidden_size = 2048u;

    MmPayloadHostData out;
    std::string err;

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 2u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_valid.bin", raw);
        bool ok = load_mm_payload_host(p, exp, out, err);
        check(ok, "v2_valid", err);
        check(out.num_embeds == 2u && out.num_patches == 8u && out.patch_dim == 1536u, "v2_valid_fields");
        auto limits = exp;
        limits.max_mrope_section_sum = 31u;
        check(!load_mm_payload_host(p, limits, out, err), "v2_reject_excess_rotary_pairs", err);
        limits = exp;
        limits.max_payload_bytes = raw.size() - 1u;
        check(!load_mm_payload_host(p, limits, out, err), "v2_reject_byte_limit", err);
        raw[48u + 2u * 4u + 23u * 4u] = 8u;
        p = write_temp_file(tmp, "v2_bad_axis.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_3d_position_out_of_range", err);
        raw.push_back(0u);
        p = write_temp_file(tmp, "v2_trailing.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err) && err.find("size mismatch") != std::string::npos,
              "v2_reject_trailing_bytes", err);
        check(!load_mm_payload_host(p + ".missing", exp, out, err) && err.find(p) == std::string::npos,
              "payload_error_omits_path", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 2u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_disallowed.bin", raw);
        MmPayloadExpectation no_v2 = exp;
        no_v2.allow_v2 = false;
        check(!load_mm_payload_host(p, no_v2, out, err), "v2_rejected_when_disallowed", err);
    }

    {
        auto raw = make_v2(1u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_bad_rows.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_wrong_output_rows", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 768u, {1u, 2u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_bad_patch_dim.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_wrong_patch_dim", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 1u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_dup_pos.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_duplicate_positions", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {3u, 2u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_unsorted_pos.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_unsorted_positions", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 8u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_oob_pos.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_oob_positions", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 2u}, {1u, 2u, 4u});
        raw.resize(46u);
        std::string p = write_temp_file(tmp, "v2_trunc_hdr.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_truncated_header", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 2u}, {1u, 3u, 4u});
        std::string p = write_temp_file(tmp, "v2_odd_grid.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_indivisible_grid", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 11u, 11u, 10u, 1u, 8u, 1536u, {1u, 2u}, {1u, 65536u, 65536u});
        std::string p = write_temp_file(tmp, "v2_grid_overflow.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_grid_overflow", err);
    }

    {
        auto raw = make_v2(2u, 2048u, 8u, 0u, 0u, 0u, 1u, 8u, 1536u, {1u, 2u}, {1u, 2u, 4u});
        std::string p = write_temp_file(tmp, "v2_bad_mrope.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v2_reject_zero_mrope_section", err);
    }

    {
        auto raw = make_v1(2u, 2048u, 8u, 11u, 11u, 10u, 0u, {1u, 4u});
        std::string p = write_temp_file(tmp, "v1_valid.bin", raw);
        bool ok = load_mm_payload_host(p, exp, out, err);
        check(ok, "v1_valid", err);
        check(!out.needs_gpu_encode && out.num_embeds == 2u, "v1_valid_fields");
        fs::create_symlink(p, tmp / "link");
        check(!load_mm_payload_host(tmp / "link", exp, out, err), "v1_reject_symlink");
        check(::mkfifo((tmp / "fifo").c_str(), 0600) == 0 &&
              !load_mm_payload_host(tmp / "fifo", exp, out, err), "v1_reject_fifo");
        auto limits = exp;
        limits.max_payload_bytes = raw.size() - 1u;
        check(!load_mm_payload_host(p, limits, out, err), "v1_reject_byte_limit");
        raw.back() = 0x7fu;
        raw[raw.size() - 2u] = 0x80u;
        check(!load_mm_payload_host(write_temp_file(tmp, "v1_inf.bin", raw), exp, out, err),
              "v1_reject_nonfinite");
        raw.back() = 0u;
        raw[40u + 8u + 23u * 4u] = 8u;
        check(!load_mm_payload_host(write_temp_file(tmp, "v1_bad_axis.bin", raw), exp, out, err),
              "v1_reject_bad_last_axis");
    }

    {
        auto raw = make_v1(2u, 2048u, 8u, 11u, 11u, 10u, 0u, {2u, 2u});
        std::string p = write_temp_file(tmp, "v1_dup.bin", raw);
        check(!load_mm_payload_host(p, exp, out, err), "v1_reject_duplicate_positions", err);
    }
}

void test_vision_config_bounds(const fs::path& tmp) {
    using namespace shelf::models::qwen4::vision;

    VisionConfig ok_cfg{};
    check(validate_vision_config(ok_cfg, 2048u).ok(), "vision_cfg_default_72");

    VisionConfig bad_channels = ok_cfg;
    bad_channels.in_channels = 4u;
    check(!validate_vision_config(bad_channels).ok(), "vision_cfg_reject_non_rgb");
    VisionConfig bad_patch = ok_cfg;
    bad_patch.patch_size = 64u;
    check(!validate_vision_config(bad_patch).ok(), "vision_cfg_reject_oversized_patch");

    VisionConfig hd80 = ok_cfg;
    hd80.num_heads = 16u;
    hd80.hidden_size = 1280u;
    check(validate_vision_config(hd80).ok(), "vision_cfg_head_dim_80");

    VisionConfig hd84 = ok_cfg;
    hd84.num_heads = 16u;
    hd84.hidden_size = 1344u;
    check(!validate_vision_config(hd84).ok(), "vision_cfg_reject_head_dim_84");

    VisionConfig hd96 = ok_cfg;
    hd96.num_heads = 16u;
    hd96.hidden_size = 1536u;
    check(!validate_vision_config(hd96).ok(), "vision_cfg_reject_head_dim_96");

    VisionConfig zero_merge = ok_cfg;
    zero_merge.spatial_merge_size = 0u;
    check(!validate_vision_config(zero_merge).ok(), "vision_cfg_reject_merge_0");

    VisionConfig zero_pos = ok_cfg;
    zero_pos.num_position_embeddings = 0u;
    check(!validate_vision_config(zero_pos).ok(), "vision_cfg_reject_num_pos_0");

    VisionConfig nonsq_pos = ok_cfg;
    nonsq_pos.num_position_embeddings = 2305u;
    check(!validate_vision_config(nonsq_pos).ok(), "vision_cfg_reject_nonsquare_pos");

    check(!validate_vision_config(ok_cfg, 4096u).ok(), "vision_cfg_reject_out_hidden_mismatch");

    fs::path lm_only_dir = tmp / "lm_only";
    fs::create_directories(lm_only_dir);
    {
        std::ofstream f(lm_only_dir / "config.json");
        f << R"({"language_model_only": true, "vision_config": {"model_type": "qwen4_moe_vision"}})";
    }
    auto lm_res = detect_vision_config(lm_only_dir.string());
    check(lm_res.ok() && !lm_res.value().has_value(), "detect_ignores_language_model_only");

    fs::path empty_type_dir = tmp / "empty_type";
    fs::create_directories(empty_type_dir);
    {
        std::ofstream f(empty_type_dir / "config.json");
        f << R"({"vision_config": {"model_type": ""}})";
    }
    auto et_res = detect_vision_config(empty_type_dir.string());
    check(et_res.ok() && !et_res.value().has_value(), "detect_ignores_empty_model_type");
}

}  // namespace

int main() {
    std::string tmpl = (fs::temp_directory_path() / "shelf_vision_payload_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    char* created = ::mkdtemp(tmpl_buf.data());
    if (created == nullptr) {
        std::perror("mkdtemp");
        return 1;
    }
    fs::path tmp(created);
    std::error_code ec;

    test_payloads(tmp);
    test_vision_config_bounds(tmp);

    fs::remove_all(tmp, ec);
    std::printf("test_vision_payload: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
