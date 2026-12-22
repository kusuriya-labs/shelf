#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/inference/execution/gdn_recurrence_dispatch.h>
#include <shelf/inference/execution/kv_append_dispatch.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/execution_context.h>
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
    using shelf::execution::ScopedKernelModeOverride;
    using shelf::execution::current_kernel_mode;
    using shelf::execution::read_kernel_mode;

    auto r0 = read_kernel_mode();
    check(r0.ok() && r0.value() == KernelMode::Auto && current_kernel_mode() == KernelMode::Auto,
          "default -> Auto");

    {
        ScopedKernelModeOverride guard(KernelMode::Correctness);
        auto r1 = read_kernel_mode();
        check(r1.ok() && r1.value() == KernelMode::Correctness &&
              current_kernel_mode() == KernelMode::Correctness,
              "scoped Correctness -> Correctness");
        {
            ScopedKernelModeOverride inner(KernelMode::Auto);
            auto r2 = read_kernel_mode();
            check(r2.ok() && r2.value() == KernelMode::Auto, "nested Auto -> Auto");
        }
        check(current_kernel_mode() == KernelMode::Correctness, "restored Correctness");
    }

    auto r3 = read_kernel_mode();
    check(r3.ok() && r3.value() == KernelMode::Auto, "restored default Auto");

    std::printf("\nResults: %d passed, %d failed\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
