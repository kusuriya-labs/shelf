#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/elementwise_dispatch.h>
#include <shelf/inference/execution/embedding_dispatch.h>
#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/inference/execution/gdn_recurrence_dispatch.h>
#include <shelf/inference/execution/kv_append_dispatch.h>
#include <shelf/inference/execution/kv_calib_dump.h>
#include <shelf/inference/execution/l2_normalize_dispatch.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/rope_dispatch.h>
#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/core/status.h>
#include <cstdio>
#include <cstdlib>

namespace {

int passed = 0;
int failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        passed++;
        std::printf("PASS: %s\n", name);
    } else {
        failed++;
        std::printf("FAIL: %s\n", name);
    }
}

}  // namespace

int main() {
    using shelf::execution::KernelMode;
    using shelf::execution::read_kernel_mode;

    unsetenv("SHELF_QWEN35_KERNEL_MODE");
    auto r0 = read_kernel_mode();
    check(r0.ok() && r0.value() == KernelMode::Auto, "unset -> Auto");

    setenv("SHELF_QWEN35_KERNEL_MODE", "auto", 1);
    auto r1 = read_kernel_mode();
    check(r1.ok() && r1.value() == KernelMode::Auto, "auto -> Auto");

    setenv("SHELF_QWEN35_KERNEL_MODE", "correctness", 1);
    auto r2 = read_kernel_mode();
    check(r2.ok() && r2.value() == KernelMode::Correctness, "correctness -> Correctness");

    setenv("SHELF_QWEN35_KERNEL_MODE", "bogus", 1);
    auto r3 = read_kernel_mode();
    check(!r3.ok() && r3.status().code() == shelf::Status::Code::invalid_argument,
          "invalid string -> invalid_argument");

    unsetenv("SHELF_QWEN35_KERNEL_MODE");
    std::printf("\nResults: %d passed, %d failed\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
