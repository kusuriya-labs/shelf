#include <shelf/kernels/optimized/sampling.h>
#include <shelf/runtime/ja_langmix_guard.h>
#include "support/temp_dir.h"
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) ++g_fail;
    std::printf("  [%-50s] %s\n", msg, cond ? "PASS" : "FAIL");
}

void test_gpu_kernel() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP GPU kernel check: no GPU available\n");
        return;
    }
    if (hipSetDevice(0) != hipSuccess) {
        ++g_fail;
        return;
    }

    constexpr uint32_t kOutputs = 7;
    constexpr uint32_t kVocab = 16;
    constexpr uint32_t kStride = 16;

    std::vector<uint8_t> h_classes(kVocab, 0u);
    h_classes[1] = static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::JisJa);
    h_classes[2] = static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::NonJisHanzi);
    h_classes[3] = static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Hangul);
    h_classes[4] = static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::CyrillicOther);

    std::vector<float> h_logits(kOutputs * kStride, -10.0f);
    h_logits[0 * kStride + 2] = 10.0f;
    h_logits[0 * kStride + 1] = 7.0f;

    h_logits[1 * kStride + 2] = 10.0f;
    h_logits[1 * kStride + 1] = 7.0f;

    h_logits[2 * kStride + 2] = 20.0f;
    h_logits[2 * kStride + 1] = 5.0f;

    h_logits[3 * kStride + 3] = 10.0f;
    h_logits[3 * kStride + 1] = 5.0f;

    h_logits[4 * kStride + 4] = 10.0f;
    h_logits[4 * kStride + 1] = 5.0f;

    h_logits[5 * kStride + 1] = 10.0f;
    h_logits[5 * kStride + 2] = 9.5f;
    h_logits[5 * kStride + 0] = 8.0f;

    h_logits[6 * kStride + 1] = 20.0f;
    h_logits[6 * kStride + 2] = 2.0f;

    std::vector<shelf::runtime::DeviceSamplingParams> h_params(kOutputs);
    for (uint32_t r = 0; r < kOutputs; ++r) {
        h_params[r].mode = 1u;
        h_params[r].reserved[1] = shelf::runtime::kLangMixGuardActiveBit;
    }
    h_params[0].reserved[1] = 0u;

    float* d_logits = nullptr;
    uint8_t* d_classes = nullptr;
    shelf::runtime::DeviceSamplingParams* d_params = nullptr;
    int32_t* d_out = nullptr;

    check(hipMalloc(&d_logits, h_logits.size() * sizeof(float)) == hipSuccess, "hipMalloc logits");
    check(hipMalloc(&d_classes, h_classes.size()) == hipSuccess, "hipMalloc classes");
    check(hipMalloc(&d_params, h_params.size() * sizeof(shelf::runtime::DeviceSamplingParams)) == hipSuccess,
          "hipMalloc params");
    check(hipMalloc(&d_out, kOutputs * sizeof(int32_t)) == hipSuccess, "hipMalloc out");

    check(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy logits");
    check(hipMemcpy(d_classes, h_classes.data(), h_classes.size(),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy classes");
    check(hipMemcpy(d_params, h_params.data(),
                    h_params.size() * sizeof(shelf::runtime::DeviceSamplingParams),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy params");

    shelf::kernel::JaLangMixGuardKernelArgs gargs;
    gargs.logits = d_logits;
    gargs.sampling = d_params;
    gargs.token_classes = d_classes;
    gargs.outputs = kOutputs;
    gargs.vocab_size = kVocab;
    gargs.logits_row_stride = kStride;
    gargs.tau_hanzi = 6.0f;
    gargs.delta_hanzi = 12.0f;
    gargs.tau_other = 8.0f;
    gargs.delta_other = 12.0f;
    check(shelf::kernel::launch_apply_ja_langmix_guard_f32(gargs, nullptr) == hipSuccess,
          "launch guard kernel");

    shelf::kernel::ArgmaxF32Args aargs;
    aargs.logits = d_logits;
    aargs.sampling = d_params;
    aargs.sampled_tokens = d_out;
    aargs.outputs = kOutputs;
    aargs.vocab_size = kVocab;
    aargs.logits_row_stride = kStride;
    check(shelf::kernel::launch_argmax_f32_single(aargs, nullptr) == hipSuccess,
          "launch argmax kernel");

    std::vector<int32_t> h_out(kOutputs, -1);
    check(hipMemcpy(h_out.data(), d_out, kOutputs * sizeof(int32_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "copy out");

    check(h_out[0] == 2, "row 0 pre-think/protected untouched -> NonJisHanzi");
    check(h_out[1] == 1, "row 1 margin<=tau_hanzi -> suppressed to JisJa");
    check(h_out[2] == 2, "row 2 margin>tau_hanzi -> high-conf NonJisHanzi preserved");
    check(h_out[3] == 1, "row 3 margin<=tau_other -> Hangul suppressed to JisJa");
    check(h_out[4] == 1, "row 4 margin<=tau_other -> CyrillicOther suppressed to JisJa");
    check(h_out[5] == 1, "row 5 rank2 NonJisHanzi suppressed");
    check(h_out[6] == 1, "row 6 top1 JisJa");

    std::vector<float> h_logits_after(h_logits.size(), 0.0f);
    check(hipMemcpy(h_logits_after.data(), d_logits, h_logits.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "copy logits after");
    check(std::fabs(h_logits_after[5 * kStride + 2] - (-2.5f)) < 1e-5f,
          "row 5 rank2 NonJisHanzi logit dropped by delta_hanzi");
    check(std::fabs(h_logits_after[5 * kStride + 0] - 8.0f) < 1e-5f,
          "row 5 Neutral logit untouched");
    check(std::fabs(h_logits_after[6 * kStride + 2] - 2.0f) < 1e-5f,
          "row 6 outside top1-16 window untouched");

    (void)hipFree(d_logits);
    (void)hipFree(d_classes);
    (void)hipFree(d_params);
    (void)hipFree(d_out);
}

void test_device_table_lifecycle() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP multi-device lifecycle check: no GPU available\n");
        return;
    }

    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_test_langmix_gpu_devices_");
    check(temp_dir.ok(), "create temp dir");
    if (!temp_dir.ok()) return;
    const fs::path& model_dir = temp_dir.path();
    {
        std::ofstream cfg(model_dir / "config.json");
        cfg << R"({"text_config":{"vocab_size":8}})";
    }
    {
        std::ofstream tj(model_dir / "tokenizer.json");
        tj << R"({"model":{"type":"BPE","vocab":{"hello":0,"\u8fd9":1}}})";
    }

    shelf::runtime::shutdown_ja_langmix_guard();
    check(!shelf::runtime::ja_langmix_guard_enabled(), "disabled before init");
    check(shelf::runtime::ja_langmix_device_classes() == nullptr, "device classes null before init");

    std::vector<int> target_devices = {0, 0};
    if (device_count >= 2) {
        target_devices.push_back(1);
    }

    const shelf::Status init_st =
        shelf::runtime::init_ja_langmix_guard(model_dir.string(), target_devices);
    check(init_st.ok(), "init_ja_langmix_guard multi-device target");
    check(shelf::runtime::ja_langmix_guard_enabled(), "enabled after init");
    check(shelf::runtime::ja_langmix_device_vocab_size() == 8u, "device vocab size matches");
    check(hipSetDevice(0) == hipSuccess, "hipSetDevice(0)");
    const uint8_t* ptr0 = shelf::runtime::ja_langmix_device_classes_for_device(0);
    check(ptr0 != nullptr, "device 0 table allocated");
    check(shelf::runtime::ja_langmix_device_classes() == ptr0,
          "active device 0 resolves device 0 pointer");
    check(shelf::runtime::ja_langmix_device_classes_for_device(63) == nullptr,
          "uninitialized fast-slot device returns nullptr");
    check(shelf::runtime::ja_langmix_device_classes_for_device(99) == nullptr,
          "uninitialized high device id returns nullptr");

    if (device_count >= 2) {
        const uint8_t* ptr1 = shelf::runtime::ja_langmix_device_classes_for_device(1);
        check(ptr1 != nullptr && ptr1 != ptr0, "device 1 gets its own device pointer");
        check(hipSetDevice(1) == hipSuccess, "hipSetDevice(1)");
        check(shelf::runtime::ja_langmix_device_classes() == ptr1,
              "active device 1 resolves device 1 pointer");
        (void)hipSetDevice(0);
    }

    uint8_t* graph_copy = nullptr;
    hipStream_t graph_stream = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hipMalloc(&graph_copy, 8) == hipSuccess && hipStreamCreate(&graph_stream) == hipSuccess &&
          hipStreamBeginCapture(graph_stream, hipStreamCaptureModeThreadLocal) == hipSuccess &&
          hipMemcpyAsync(graph_copy, ptr0, 8, hipMemcpyDeviceToDevice, graph_stream) == hipSuccess &&
          hipStreamEndCapture(graph_stream, &graph) == hipSuccess &&
          hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess,
          "capture a graph using the shared table");
    auto second = shelf::runtime::acquire_ja_langmix_tables(model_dir.string(), {0});
    check(second.ok(), "acquire a second owner");
    shelf::runtime::shutdown_ja_langmix_guard();
    {
        shelf::runtime::ScopedJaLangMixTables use(second.value());
        check(shelf::runtime::ja_langmix_device_classes_for_device(0) == ptr0,
              "closing the first owner preserves the shared allocation");
    }
    std::vector<uint8_t> roundtrip(8u, 255u);
    check(exec && hipGraphLaunch(exec, graph_stream) == hipSuccess &&
          hipStreamSynchronize(graph_stream) == hipSuccess &&
          hipMemcpy(roundtrip.data(), graph_copy, 8u, hipMemcpyDeviceToHost) == hipSuccess &&
              roundtrip[0] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Neutral) &&
              roundtrip[1] == static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::NonJisHanzi),
          "graph retains correct classes after the first owner shuts down");
    if (exec) check(hipGraphExecDestroy(exec) == hipSuccess, "release graph executable");
    if (graph) check(hipGraphDestroy(graph) == hipSuccess, "release graph");
    if (graph_stream) check(hipStreamDestroy(graph_stream) == hipSuccess, "release graph stream");
    if (graph_copy) check(hipFree(graph_copy) == hipSuccess, "release graph output");

    shelf::runtime::shutdown_ja_langmix_guard();
    check(!shelf::runtime::ja_langmix_guard_enabled(), "disabled after shutdown");
    check(shelf::runtime::ja_langmix_device_classes_for_device(0) == nullptr,
          "device 0 cleared after shutdown");
    if (device_count >= 2) {
        check(shelf::runtime::ja_langmix_device_classes_for_device(1) == nullptr,
              "device 1 cleared after shutdown");
    }
    check(shelf::runtime::ja_langmix_device_vocab_size() == 0u, "vocab size cleared");
}

}  // namespace

int main() {
    std::printf("ja_langmix_guard GPU unit tests\n");
    test_gpu_kernel();
    test_device_table_lifecycle();
    std::printf("%s: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
