#include <shelf/models/muse_glimmer/kv_bank.h>

#include <cstdio>
#include <cstdlib>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

}

int main() {
    using namespace shelf::muse_glimmer;

    MuseKvBankRuntime bank;
    check(!bank.mount_active(), "default unmounted");
    check(!bank.capture_armed(), "default unarmed");
    check(bank.mounted_tokens() == 0u, "default mounted_tokens 0");

    bank.arm_capture(1u, 18u, true);
    check(bank.capture_armed(), "armed after arm_capture");
    bank.disarm_capture();
    check(!bank.capture_armed(), "disarmed after disarm_capture");

    MuseKvBankChunk c1{};
    c1.num_pages = 4u;
    c1.num_layers = 13u;
    c1.kv_heads = 4u;
    c1.head_dim = 128u;
    c1.k_bytes_per_page = 64u;
    c1.v_bytes_per_page = 64u;
    std::uint64_t id1 = 0u;
    check(bank.add_host_chunk_for_test(std::move(c1), id1).ok(), "add chunk 1");
    check(id1 == 1u, "chunk 1 id");

    MuseKvBankChunk c2{};
    c2.num_pages = 6u;
    c2.num_layers = 13u;
    c2.kv_heads = 4u;
    c2.head_dim = 128u;
    c2.k_bytes_per_page = 64u;
    c2.v_bytes_per_page = 64u;
    std::uint64_t id2 = 0u;
    check(bank.add_host_chunk_for_test(std::move(c2), id2).ok(), "add chunk 2");
    check(id2 == 2u, "chunk 2 id");

    const auto s1 = bank.snapshot();
    check(s1.total_chunks == 2u && s1.live_chunks == 2u, "2 live chunks");
    check(bank.set_tombstone(id1, true), "tombstone chunk 1");
    check(!bank.set_tombstone(999u, true), "tombstone missing chunk returns false");
    const auto s2 = bank.snapshot();
    check(s2.total_chunks == 2u && s2.live_chunks == 1u, "1 live chunk after tombstone");

    check(bank.clear(nullptr).ok(), "clear ok");
    const auto s3 = bank.snapshot();
    check(s3.total_chunks == 0u && s3.live_chunks == 0u, "empty after clear");
    check(bank.shutdown().ok(), "shutdown ok");

    std::printf("test_muse_glimmer_kv_bank_cpu: PASS\n");
    return 0;
}
