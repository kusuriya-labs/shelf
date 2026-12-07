#include "weight_load/fixture.h"

int main() {
    using namespace weight_load_test;
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP: no GPU available\n");
        return 77;
    }
    if (hipSetDevice(0) != hipSuccess) return 1;

    hipStream_t stream = nullptr;
    if (hipStreamCreate(&stream) != hipSuccess) return 1;

    auto ar = gpu::GpuArena::create(0, 512ull * 1024ull * 1024ull);
    if (!ar.ok()) { fail("arena"); return 1; }
    gpu::GpuArena arena = ar.release();

    std::error_code ec;
    g_root = fs::temp_directory_path(ec) / ("shelf_weight_load_" + std::to_string(::getpid()));
    fs::create_directories(g_root, ec);

    test_bf16_matrix_load(arena, stream);
    test_bf16_payload_dtype_guard(arena, stream);
    test_bf16_model_load(arena, stream);
    test_bf16_model_load_bare_lm_head(arena, stream);
    test_standalone_quantized_reader(arena, stream);
    test_qwen35_quantized_model_load(arena, stream);
    test_qwen35_hf_fp8_model_load(arena, stream);
    test_qwen35_hf_fp8_model_load_without_mtp(arena, stream);
    test_hf_mxfp4_matrix_load(arena, stream);
    test_hf_exl3_mul24_matrix_load(arena, stream);
    test_hf_exl3_unknown_multiplier_rejected();
    test_int8_w32_direct_load_vram_and_pinned(arena, stream);
    test_bf16_model_with_int8_w32_embed_no_quant_config(arena, stream);
    test_hunyuan_dense_standalone_lm_head_int8_w32(arena, stream);
    test_plamo3_bf16_fused_with_int8_w32_embed(arena, stream);

    fs::remove_all(g_root, ec);
    arena.shutdown();
    shelf::gpu::discard_cleanup_result(hipStreamDestroy(stream));

    std::printf("test_weight_load: %s (fail=%d)\n", context.failed == 0 ? "PASS" : "FAIL", context.failed);
    return context.failed == 0 ? 0 : 1;
}
