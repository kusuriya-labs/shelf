#include <shelf/models/muse_glimmer/dstreamer.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

using namespace shelf::muse_glimmer;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void write_sfds(const std::string& path, std::uint32_t h, std::uint32_t nl,
                std::uint32_t max_k, std::uint32_t lr, std::uint32_t cr) {
    DStreamerHeader hdr{};
    std::memcpy(hdr.magic, "SFDS0001", 8u);
    hdr.version = 1u;
    hdr.hidden_size = h;
    hdr.num_layers = nl;
    hdr.max_draft_tokens = max_k;
    hdr.lora_rank = lr;
    hdr.cond_rank = cr;
    hdr.mask_token_id = 201818;
    hdr.default_alpha = 0.85f;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    auto write_zeros = [&](std::size_t n) {
        std::vector<shelf::bf16_t> v(n, shelf::bf16_t{0u});
        ofs.write(reinterpret_cast<const char*>(v.data()),
                  static_cast<std::streamsize>(n * sizeof(shelf::bf16_t)));
    };
    write_zeros(static_cast<std::size_t>(max_k) * h);
    write_zeros(static_cast<std::size_t>(cr) * h);
    write_zeros(static_cast<std::size_t>(cr) * h);
    write_zeros(static_cast<std::size_t>(nl) * 2u * lr * h);
    write_zeros(static_cast<std::size_t>(nl) * 2u * lr * h);
}

}

int main() {
    MuseDStreamerController ctrl;
    check(!ctrl.fast_active(), "default inactive");
    const std::string p = "/tmp/test_muse_glimmer_dstreamer_cpu.sfds";
    write_sfds(p, 256u, 4u, 7u, 16u, 16u);
    check(ctrl.load_file_cpu_only(p).ok(), "load_file_cpu_only ok");
    check(!ctrl.fast_active(), "still inactive until enabled");
    auto cfg = ctrl.config();
    cfg.enabled = true;
    cfg.draft_tokens = 12u;
    ctrl.set_config(cfg);
    check(ctrl.fast_active(), "active when enabled");
    const auto st = ctrl.stats();
    check(st.loaded && st.active && st.num_layers == 4u && st.draft_tokens == 7u, "draft_tokens clamped to max");
    check(std::fabs(st.alpha - 0.85f) < 1e-5f, "default alpha preserved");
    ctrl.record_round_stats(7u, 4u, 2.5, 34.0);
    const auto st2 = ctrl.stats();
    check(st2.rounds == 1u && st2.proposed_tokens == 7u && st2.accepted_tokens == 4u, "stats recorded");
    ctrl.reset_stats();
    check(ctrl.stats().rounds == 0u, "stats reset");
    check(ctrl.shutdown().ok(), "shutdown ok");
    std::error_code ec;
    std::filesystem::remove(p, ec);
    std::printf("test_muse_glimmer_dstreamer_cpu: OK\n");
    return 0;
}
