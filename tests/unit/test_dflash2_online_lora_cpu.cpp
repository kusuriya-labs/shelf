#include <shelf/runtime/dflash2/dflash2_online_lora.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

using namespace shelf::runtime::dflash2;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void write_sfdl(const std::string& path, std::uint32_t hidden, std::uint32_t rank, float alpha) {
    DFlash2OnlineLoraHeader hdr{};
    std::memcpy(hdr.magic, "SFDL0001", 8u);
    hdr.version = 1u;
    hdr.hidden_size = hidden;
    hdr.rank = rank;
    hdr.default_alpha = alpha;
    const std::size_t elems = static_cast<std::size_t>(rank) * hidden;
    std::vector<shelf::bf16_t> buf(elems);
    for (std::size_t i = 0u; i < elems; ++i) {
        buf[i] = shelf::bf16_t{0x3C24u};
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(elems * sizeof(shelf::bf16_t)));
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(elems * sizeof(shelf::bf16_t)));
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(elems * sizeof(shelf::bf16_t)));
}

}

int main() {
    DFlash2OnlineLoraController ctrl;
    check(!ctrl.fast_active(), "default offline");
    check(!ctrl.capture_active(), "default capture off");
    check(ctrl.graph_generation() == 0u, "initial gen 0");

    const std::string tmp = "/tmp/test_dflash2_online_lora_cpu.sfdl";
    write_sfdl(tmp, 128u, 8u, 0.75f);

    const auto st = ctrl.load_file_cpu_only(tmp);
    check(st.ok(), "load_file_cpu_only ok");
    check(!ctrl.fast_active(), "still inactive until enabled=true");

    DFlash2OnlineLoraConfig cfg = ctrl.config();
    cfg.enabled = true;
    ctrl.set_config(cfg);
    check(ctrl.fast_active(), "active when enabled and loaded");
    check(ctrl.graph_generation() >= 1u, "graph_generation increments on enable");

    const auto s = ctrl.stats();
    check(s.loaded && s.active && s.hidden_size == 128u && s.rank == 8u, "stats match");
    check(std::fabs(s.alpha - 0.75f) < 1e-5f, "default alpha preserved");

    cfg.enabled = false;
    ctrl.set_config(cfg);
    check(!ctrl.fast_active(), "inactive after disable");
    check(ctrl.shutdown().ok(), "shutdown ok");

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    std::printf("test_dflash2_online_lora_cpu: OK\n");
    return 0;
}
