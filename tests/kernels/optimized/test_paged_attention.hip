#include "paged_attention/fixture.h"

using namespace paged_attention_test;

int main() {
    g_wmma12 = true;
    basic();
    long_decode();
    qsa();
    prefill_tiles();
    qsa_mask_word_boundary();

    std::printf("\nResults: %d passed, %d failed, %d skipped\n", result.passed, result.failed, skipped_cases);
    if (result.failed == 0 && result.passed == 0)
        return 77;
    return result.failed > 0 ? 1 : 0;
}
