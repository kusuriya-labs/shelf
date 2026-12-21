#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/weights/quant_tensor_io.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

void test_shard_filename_validation() {
    check(shelf::weights::validate_safetensors_shard_filename("model-00001-of-00004.safetensors"),
          "normal shard filename valid");
    check(!shelf::weights::validate_safetensors_shard_filename("../evil.safetensors"),
          "parent traversal rejected");
    check(!shelf::weights::validate_safetensors_shard_filename("sub/model.safetensors"),
          "slash path rejected");
    check(!shelf::weights::validate_safetensors_shard_filename(".safetensors"),
          "empty stem rejected");
    check(!shelf::weights::validate_safetensors_shard_filename("weights.bin"),
          "non-safetensors extension rejected");
}

void test_exl3_validation() {
    const std::uint32_t good_mult = shelf::quantization::exl3::kExl3Mul24Multiplier;
    const std::uint32_t bad_mult = 0x12345678u;
    check(shelf::weights::validate_exl3_mul1_bytes(
              shelf::io::SType::I32, &good_mult, sizeof(good_mult), "w").ok(),
          "valid mul1 accepted");
    check(!shelf::weights::validate_exl3_mul1_bytes(
               shelf::io::SType::I32, &bad_mult, sizeof(bad_mult), "w").ok(),
          "wrong mul1 rejected");
    check(!shelf::weights::validate_exl3_mul1_bytes(
               shelf::io::SType::F16, &good_mult, sizeof(good_mult), "w").ok(),
          "wrong dtype rejected");
    check(!shelf::weights::validate_exl3_mul1_bytes(
               shelf::io::SType::I32, &good_mult, 2u, "w").ok(),
          "wrong byte size rejected");

    shelf::io::StTensorSpec tspec{};
    tspec.dtype = shelf::io::SType::I16;
    tspec.shape = {16u, 32u, 64u};
    std::uint32_t bits = 0u;
    check(shelf::weights::resolve_exl3_trellis_bits(tspec, bits, "w").ok() && bits == 4u,
          "4-bit trellis resolved");
    tspec.shape = {16u, 32u, 80u};
    check(shelf::weights::resolve_exl3_trellis_bits(tspec, bits, "w").ok() && bits == 5u,
          "5-bit trellis resolved");
    tspec.shape = {16u, 32u, 144u};
    check(!shelf::weights::resolve_exl3_trellis_bits(tspec, bits, "w").ok(),
          "9-bit trellis rejected");

    check(shelf::weights::validate_exl3_slice_alignment(512u, 256u, 0u, 256u, 0u, 256u, "w").ok(),
          "aligned N-slice accepted");
    check(!shelf::weights::validate_exl3_slice_alignment(512u, 256u, 64u, 128u, 0u, 256u, "w").ok(),
          "unaligned N-slice rejected");
    check(!shelf::weights::validate_exl3_slice_alignment(512u, 256u, 0u, 512u, 64u, 128u, "w").ok(),
          "unaligned K-slice rejected");
    check(shelf::weights::validate_exl3_slice_alignment(100u, 100u, 0u, 100u, 0u, 100u, "w").ok(),
          "unsliced non-multiple-of-128 full matrix accepted");
}

void test_int8_w32_and_estimates_and_autotrim() {
    shelf::io::StTensorSpec cspec{shelf::io::SType::I8, {128u, 256u}, 0u, 0u};
    shelf::io::StTensorSpec sspec{shelf::io::SType::F16, {128u, 8u}, 0u, 0u};
    check(shelf::weights::validate_int8_w32_specs(cspec, sspec, 128u, 256u, "lm_head").ok(),
          "valid int8_w32 specs accepted");
    sspec.shape = {128u, 4u};
    check(!shelf::weights::validate_int8_w32_specs(cspec, sspec, 128u, 256u, "lm_head").ok(),
          "mismatched int8_w32 scale shape rejected");

    check(shelf::weights::estimate_int8_w32_matrix_bytes(128u, 256u) == 128u * 256u + 128u * 8u * 2u,
          "int8_w32 byte estimate exact");
    check(shelf::weights::estimate_exl3_matrix_bytes(256u, 256u, 4.0f) ==
              (256u / 16u) * (256u / 16u) * 64u * 2u + 512u * 2u,
          "exl3 4bpw byte estimate exact");

    auto trim = shelf::weights::plan_kv_auto_trim(
        8u, 64u, 10000u, 1000u, 1000u, 500u,
        [](std::uint32_t pages) noexcept -> std::size_t { return 2000u + static_cast<std::size_t>(pages) * 200u; });
    check(trim.fits && trim.total_local_pages == 30u && trim.arena_bytes == 8000u,
          "kv auto trim finds exact maximum fitting page count");

    auto no_fit = shelf::weights::plan_kv_auto_trim(
        8u, 64u, 3000u, 1000u, 1000u, 500u,
        [](std::uint32_t pages) noexcept -> std::size_t { return 2000u + static_cast<std::size_t>(pages) * 200u; });
    check(!no_fit.fits && no_fit.total_local_pages == 8u,
          "kv auto trim reports !fits when minimum pages exceed budget");
}

}

int main() {
    test_shard_filename_validation();
    test_exl3_validation();
    test_int8_w32_and_estimates_and_autotrim();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_quant_io_cpu\n");
    return 0;
}
