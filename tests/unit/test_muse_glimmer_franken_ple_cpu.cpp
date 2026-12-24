#include <shelf/models/muse_glimmer/franken_ple.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

}

int main() {
    shelf::muse_glimmer::FrankenPleRuntime rt;
    if (rt.fast_active()) return fail("default FrankenPleRuntime must be inactive");
    if (!rt.apply_readout_injection(nullptr, 0u, false, 0, nullptr).ok()) {
        return fail("inactive apply_readout_injection must succeed as no-op");
    }

    const std::string muse_tok =
        "/home/zen/work/shelf/models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/tokenizer.json";
    const std::string q4_tok =
        "/home/zen/work/shelf/models/kusuriya-labs/Qwen4-35B-A3B-EXL3-INT8-4bpw/tokenizer.json";
    if (std::filesystem::exists(muse_tok) && std::filesystem::exists(q4_tok)) {
        shelf::muse_glimmer::CausalUtf8SuffixBridge br;
        auto st = br.load_tokenizers(muse_tok, q4_tok);
        if (!st.ok()) {
            std::fprintf(stderr, "load_tokenizers err: %s\n", st.message().c_str());
            return fail("load_tokenizers failed");
        }
        if (!br.loaded() || br.muse_vocab_size() < 200000u) {
            return fail("unexpected muse vocab size");
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::int32_t out3[3]{};
        for (int i = 0; i < 200; ++i) {
            br.push_muse_token(1000 + (i % 500));
            br.resolve_qwen4_tail3(out3);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
        std::printf("CausalUtf8SuffixBridge avg=%.2f us/tok tail3=(%d,%d,%d)\n",
                    us, out3[0], out3[1], out3[2]);
        if (out3[2] == 248044) return fail("resolved tail token should not remain eos");
    }

    if (!rt.shutdown().ok()) return fail("shutdown failed");
    std::printf("test_muse_glimmer_franken_ple_cpu: OK\n");
    return 0;
}
