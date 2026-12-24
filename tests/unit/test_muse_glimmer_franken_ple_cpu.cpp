#include <shelf/models/muse_glimmer/franken_ple.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

struct TestSfmpHeader {
    char magic[8];
    std::uint32_t version;
    std::uint32_t hidden_size;
    std::uint32_t ple_dim;
    std::uint32_t num_heads;
    std::uint32_t gate_dim;
    std::uint32_t conv_width;
    std::uint64_t num_slots;
    std::uint64_t table_offset;
    std::uint32_t inject_layer;
    float default_alpha;
    float gate_scale;
    float gate_bias;
};
static_assert(sizeof(TestSfmpHeader) == 64u);

bool write_synthetic_sfmp(const std::string& path, std::uint64_t num_slots) {
    constexpr std::uint32_t kHidden = shelf::muse_glimmer::kFrankenHiddenDim;
    constexpr std::uint32_t kPleDim = 1024u;
    constexpr std::uint32_t kHeads = 8u;
    constexpr std::uint32_t kGateDim = 64u;
    constexpr std::uint32_t kConvW = 4u;
    constexpr std::uint32_t kHeadDim = kPleDim / kHeads;
    constexpr std::uint32_t kSlotStride = ((4u + kHeadDim / 2u) + 7u) & ~7u;
    const std::size_t wv_b = static_cast<std::size_t>(kHidden) * kPleDim * 2u;
    const std::size_t wk_b = static_cast<std::size_t>(kGateDim) * kPleDim * 2u;
    const std::size_t wq_b = static_cast<std::size_t>(kGateDim) * kHidden * 2u;
    const std::size_t cw_b = static_cast<std::size_t>(kConvW) * kPleDim * 4u;
    const std::size_t lut_b = 16u * 4u;
    const std::uint64_t tbl_off = ((sizeof(TestSfmpHeader) + wv_b + wk_b + wq_b + cw_b + lut_b) + 63u) & ~63ULL;
    TestSfmpHeader hdr{};
    std::memcpy(hdr.magic, "SFMP0001", 8u);
    hdr.version = 1u;
    hdr.hidden_size = kHidden;
    hdr.ple_dim = kPleDim;
    hdr.num_heads = kHeads;
    hdr.gate_dim = kGateDim;
    hdr.conv_width = kConvW;
    hdr.inject_layer = 1u;
    hdr.num_slots = num_slots;
    hdr.default_alpha = 0.25f;
    hdr.gate_scale = 4.0f;
    hdr.gate_bias = 0.0f;
    hdr.table_offset = tbl_off;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    std::vector<std::uint8_t> zeros(tbl_off - sizeof(TestSfmpHeader), 0u);
    ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    const std::uint64_t total_size = tbl_off + num_slots * kSlotStride;
    ofs.seekp(static_cast<std::streamoff>(total_size - 1u));
    const char z = 0;
    ofs.write(&z, 1);
    return static_cast<bool>(ofs);
}

}

int main() {
    shelf::muse_glimmer::FrankenPleRuntime rt;
    if (rt.shallow_ple_active()) return fail("default FrankenPleRuntime must be inactive");
    if (rt.shallow_ple_loaded()) return fail("default FrankenPleRuntime must not be loaded");

    const std::string sh_path =
        "/tmp/test_franken_ple_sfmp_" + std::to_string(static_cast<long>(getpid())) + ".sfmp";
    constexpr std::uint64_t kShSlots = 262144u;
    if (!write_synthetic_sfmp(sh_path, kShSlots)) {
        return fail("failed to write synthetic SFMP0001");
    }
    auto shst = rt.load_shallow_ple_file(sh_path, -1);
    std::filesystem::remove(sh_path);
    if (!shst.ok()) return fail("load_shallow_ple_file failed");
    if (!rt.shallow_ple_loaded() || !rt.shallow_ple_is_mmap() ||
        rt.shallow_ple_num_slots() != kShSlots || rt.shallow_ple_dim() != 1024u ||
        rt.shallow_ple_inject_layer() != 1u) {
        return fail("SFMP0001 metadata mismatch");
    }

    auto pcfg = rt.config();
    pcfg.shallow_ple_enabled = true;
    pcfg.shallow_ple_shuffled = false;
    rt.set_config(pcfg);
    if (!rt.shallow_ple_active()) return fail("shallow_ple_active must be true when enabled");

    pcfg.shallow_ple_enabled = false;
    rt.set_config(pcfg);
    if (rt.shallow_ple_active()) return fail("shallow_ple_active must be false when disabled");

    if (!rt.shutdown().ok()) return fail("shutdown failed");
    if (rt.shallow_ple_loaded() || rt.shallow_ple_active()) {
        return fail("after shutdown runtime must be unloaded and inactive");
    }
    std::printf("PASS test_muse_glimmer_franken_ple_cpu\n");
    return 0;
}
