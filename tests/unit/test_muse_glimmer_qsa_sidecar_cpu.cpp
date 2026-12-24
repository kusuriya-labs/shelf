#include <shelf/models/muse_glimmer/qsa_sidecar.h>

#include <cstdio>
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

}

int main() {
    shelf::muse_glimmer::MuseQsaSidecarRuntime rt;
    if (rt.fast_active() || rt.weights_loaded()) {
        return fail("default QSA sidecar must be inactive and unloaded");
    }
    const auto v0 = rt.device_view();
    if (v0.w_q != nullptr || v0.w_k != nullptr) {
        return fail("default device view must be null");
    }

    const std::filesystem::path bad_path =
        std::filesystem::temp_directory_path() /
        ("shelf_test_qsa_bad_" + std::to_string(static_cast<long>(getpid())) + ".sfqsa");
    {
        std::ofstream ofs(bad_path, std::ios::binary);
        const char bad[64] = "BADMAGIC";
        ofs.write(bad, sizeof(bad));
    }
    if (rt.load_file(bad_path.string()).ok()) {
        std::filesystem::remove(bad_path);
        return fail("bad magic should fail");
    }
    std::filesystem::remove(bad_path);

    shelf::muse_glimmer::MuseQsaConfig cfg{};
    cfg.enabled = true;
    cfg.local_blocks = 99999u;
    cfg.budget_blocks = 99999u;
    cfg.fallback_mass_th = 2.5f;
    rt.set_config(cfg);
    const auto clamped = rt.config();
    if (clamped.local_blocks != 3072u) return fail("local_blocks clamp failed");
    if (clamped.budget_blocks != 2048u) return fail("budget_blocks clamp failed");
    if (clamped.fallback_mass_th != 1.0f) return fail("fallback_mass_th clamp failed");
    if (rt.fast_active()) return fail("active must remain false without loaded weights");

    if (!rt.shutdown().ok()) return fail("shutdown on empty runtime failed");
    std::printf("test_muse_glimmer_qsa_sidecar_cpu: OK\n");
    return 0;
}
