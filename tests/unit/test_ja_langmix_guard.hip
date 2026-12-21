#include <shelf/kernels/optimized/sampling.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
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

void test_logit_bias_gpu_and_lifecycle() {
    int device_count = 0;
    if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
        std::printf("SKIP logit bias GPU check: no GPU available\n");
        return;
    }
    if (hipSetDevice(0) != hipSuccess) {
        ++g_fail;
        return;
    }

    namespace fs = std::filesystem;
    shelf_test::ScopedTempDir temp_dir("shelf_test_logit_bias_gpu_");
    check(temp_dir.ok(), "create logit bias gpu temp dir");
    if (!temp_dir.ok()) return;

    const fs::path empty_file = temp_dir.path() / "empty.txt";
    {
        std::ofstream out(empty_file);
        out << "# empty\n";
    }
    auto empty = shelf::runtime::acquire_logit_bias_tables(empty_file.string(), {0}, 8u);
    check(empty.ok(), "load empty logit bias");
    if (!empty.ok()) return;
    shelf::runtime::ScopedLogitBiasTables empty_scope(empty.release());
    check(!shelf::runtime::logit_bias_enabled(), "empty bias file stays disabled");
    check(shelf::runtime::logit_bias_device_entries() == nullptr, "empty bias allocates no GPU memory");

    const fs::path bias_file = temp_dir.path() / "bias.txt";
    {
        std::ofstream out(bias_file);
        out << "2:-100.0\n"
            << "3:5.0\n"
            << "4:-6.0\n"
            << "99:10.0\n";
    }
    auto tables = shelf::runtime::acquire_logit_bias_tables(bias_file.string(), {0}, 100u);
    check(tables.ok(), "load logit bias table");
    if (!tables.ok()) return;
    shelf::runtime::ScopedLogitBiasTables scope(tables.release());
    check(shelf::runtime::logit_bias_enabled(), "logit bias enabled after init");
    check(shelf::runtime::logit_bias_applies_to_vocab(100u) &&
          !shelf::runtime::logit_bias_applies_to_vocab(50u), "global token IDs apply only to the full vocabulary");
    check(shelf::runtime::logit_bias_entry_count() == 4u, "logit bias entry count");
    const auto* d_entries = shelf::runtime::logit_bias_device_entries();
    check(d_entries != nullptr, "logit bias device pointer non-null");

    constexpr uint32_t kOutputs = 3;
    constexpr uint32_t kVocab = 8;
    constexpr uint32_t kStride = 8;
    std::vector<float> h_logits(kOutputs * kStride, 0.0f);
    h_logits[0 * kStride + 2] = 10.0f;
    h_logits[0 * kStride + 1] = 8.0f;
    h_logits[1 * kStride + 2] = 10.0f;
    h_logits[1 * kStride + 3] = 4.0f;
    h_logits[1 * kStride + 4] = 9.0f;
    h_logits[2 * kStride + 3] = -INFINITY;
    h_logits[2 * kStride + 1] = 2.0f;

    std::vector<shelf::runtime::DeviceSamplingParams> h_params(kOutputs);
    h_params[0].mode = 0u;
    h_params[1].mode = 1u;
    h_params[2].mode = 1u;

    float* d_logits = nullptr;
    shelf::runtime::DeviceSamplingParams* d_params = nullptr;
    int32_t* d_out = nullptr;
    check(hipMalloc(&d_logits, h_logits.size() * sizeof(float)) == hipSuccess, "hipMalloc bias logits");
    check(hipMalloc(&d_params, h_params.size() * sizeof(shelf::runtime::DeviceSamplingParams)) == hipSuccess,
          "hipMalloc bias params");
    check(hipMalloc(&d_out, kOutputs * sizeof(int32_t)) == hipSuccess, "hipMalloc bias out");
    check(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy bias logits");
    check(hipMemcpy(d_params, h_params.data(),
                    h_params.size() * sizeof(shelf::runtime::DeviceSamplingParams),
                    hipMemcpyHostToDevice) == hipSuccess,
          "copy bias params");

    hipStream_t stream = nullptr;
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess &&
          hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess &&
          shelf::kernel::launch_apply_logit_bias_f32(
              d_logits, d_params, d_entries, shelf::runtime::logit_bias_entry_count(),
              kOutputs, kVocab, kStride, stream) == hipSuccess &&
          hipStreamEndCapture(stream, &graph) == hipSuccess &&
          hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess &&
          hipGraphLaunch(exec, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess,
          "capture and launch logit bias kernel in HIP Graph");

    shelf::kernel::ArgmaxF32Args aargs;
    aargs.logits = d_logits;
    aargs.sampling = d_params;
    aargs.sampled_tokens = d_out;
    aargs.outputs = kOutputs;
    aargs.vocab_size = kVocab;
    aargs.logits_row_stride = kStride;
    check(shelf::kernel::launch_argmax_f32_single(aargs, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess,
          "launch argmax after logit bias");

    std::vector<float> h_after(h_logits.size(), 0.0f);
    std::vector<int32_t> h_out(kOutputs, -99);
    check(hipMemcpy(h_after.data(), d_logits, h_after.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "copy bias logits back");
    check(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(int32_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "copy bias argmax out");

    check(std::fabs(h_after[0 * kStride + 2] - 10.0f) < 1e-5f, "row 0 mode==0 untouched");
    check(std::isinf(h_after[1 * kStride + 2]) && h_after[1 * kStride + 2] < 0.0f,
          "row 1 token 2 hard banned to -inf");
    check(std::fabs(h_after[1 * kStride + 3] - 9.0f) < 1e-5f,
          "row 1 token 3 boosted by +5.0");
    check(std::fabs(h_after[1 * kStride + 4] - 3.0f) < 1e-5f,
          "row 1 token 4 penalized by -6.0");
    check(h_out[1] == 3, "row 1 argmax selects boosted token 3");
    check(std::isinf(h_after[2 * kStride + 3]) && h_after[2 * kStride + 3] < 0.0f,
          "row 2 -inf masked token stays -inf despite positive bias");
    check(h_out[2] == 1, "row 2 argmax keeps unmasked token 1");

    std::vector<uint8_t> h_comp_classes(kVocab, 0u);
    h_comp_classes[1] = static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::JisJa);
    h_comp_classes[4] = static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::NonJisHanzi);
    std::vector<float> h_comp_logits(kVocab, -10.0f);
    h_comp_logits[1] = 6.0f;
    h_comp_logits[2] = 15.0f;
    h_comp_logits[4] = 14.0f;
    shelf::runtime::DeviceSamplingParams comp_param{};
    comp_param.mode = 1u;
    comp_param.reserved[1] = shelf::runtime::kLangMixGuardActiveBit;
    uint8_t* d_comp_classes = nullptr;
    check(hipMalloc(&d_comp_classes, kVocab) == hipSuccess &&
          hipMemcpy(d_comp_classes, h_comp_classes.data(), kVocab, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_logits, h_comp_logits.data(), kVocab * sizeof(float), hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(d_params, &comp_param, sizeof(comp_param), hipMemcpyHostToDevice) == hipSuccess,
          "prepare composed logit bias + langmix guard");
    shelf::kernel::JaLangMixGuardKernelArgs cgargs;
    cgargs.logits = d_logits;
    cgargs.sampling = d_params;
    cgargs.token_classes = d_comp_classes;
    cgargs.outputs = 1u;
    cgargs.vocab_size = kVocab;
    cgargs.logits_row_stride = kStride;
    cgargs.tau_hanzi = 6.0f;
    cgargs.delta_hanzi = 12.0f;
    cgargs.tau_other = 8.0f;
    cgargs.delta_other = 12.0f;
    aargs.outputs = 1u;
    check(shelf::kernel::launch_apply_logit_bias_f32(
              d_logits, d_params, d_entries, shelf::runtime::logit_bias_entry_count(),
              1u, kVocab, kStride, stream) == hipSuccess &&
          shelf::kernel::launch_apply_ja_langmix_guard_f32(cgargs, stream) == hipSuccess &&
          shelf::kernel::launch_argmax_f32_single(aargs, stream) == hipSuccess &&
          hipStreamSynchronize(stream) == hipSuccess,
          "composed logit bias then langmix guard then argmax");
    int32_t comp_tok = -1;
    std::vector<float> h_comp_after(kVocab, 0.0f);
    check(hipMemcpy(&comp_tok, d_out, sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess &&
          hipMemcpy(h_comp_after.data(), d_logits, kVocab * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
          "copy composed outputs");
    check(std::isinf(h_comp_after[2]) && h_comp_after[2] < 0.0f &&
          std::fabs(h_comp_after[4] - (-4.0f)) < 1e-5f && comp_tok == 1,
          "composed hard ban + bias + langmix guard selects JisJa");
    if (d_comp_classes) (void)hipFree(d_comp_classes);

    if (exec) (void)hipGraphExecDestroy(exec);
    if (graph) (void)hipGraphDestroy(graph);
    if (stream) (void)hipStreamDestroy(stream);
    (void)hipFree(d_logits);
    (void)hipFree(d_params);
    (void)hipFree(d_out);


}

}  // namespace

int main() {
    std::printf("ja_langmix_guard GPU unit tests\n");
    test_gpu_kernel();
    test_device_table_lifecycle();
    test_logit_bias_gpu_and_lifecycle();
    std::printf("%s: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
