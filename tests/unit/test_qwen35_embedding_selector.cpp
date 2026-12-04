#include <shelf/inference/execution/selectors/embedding_selector.h>

#include <cstdio>

using ::shelf::execution::EmbeddingImplementation;
using ::shelf::execution::EmbeddingSelectorInput;
using ::shelf::execution::EmbeddingStorage;
using ::shelf::execution::select_embedding_implementation;

static int g_fail = 0;

static EmbeddingSelectorInput mk(EmbeddingStorage s, uint32_t rows, uint32_t hidden) {
    EmbeddingSelectorInput in;
    in.storage = s;
    in.rows = rows;
    in.hidden_size = hidden;
    return in;
}

static void expect(EmbeddingImplementation got, EmbeddingImplementation want, const char* msg) {
    const bool ok = got == want;
    if (!ok) ++g_fail;
    std::printf("  [%s] got=%d want=%d %s\n", msg, (int)got, (int)want, ok ? "PASS" : "FAIL");
}

int main() {
    const EmbeddingImplementation C = EmbeddingImplementation::Correctness;
    const EmbeddingImplementation O = EmbeddingImplementation::Optimized;
    const EmbeddingStorage BF = EmbeddingStorage::Bf16;
    expect(select_embedding_implementation(mk(BF, 4, 2560u)), O, "bf16 2560 rows=4 in range");
    expect(select_embedding_implementation(mk(BF, 512, 5120u)), O, "bf16 5120 rows=512 in range");
    expect(select_embedding_implementation(mk(BF, 1, 2048u)), O, "bf16 hidden 2048 rows=1");
    expect(select_embedding_implementation(mk(BF, 2048, 2048u)), O, "bf16 hidden 2048 rows=2048");
    expect(select_embedding_implementation(mk(BF, 8193, 2048u)), C,
           "bf16 hidden 2048 rows=8193 above measured");
    expect(select_embedding_implementation(mk(BF, 0, 5120u)), C, "bf16 rows=0");
    expect(select_embedding_implementation(mk(BF, 4, 123456789u)), C, "bf16 unknown hidden");
    const EmbeddingStorage I8 = EmbeddingStorage::Int8W32;
    expect(select_embedding_implementation(mk(I8, 1, 2048u)), O, "int8_w32 2048 rows=1");
    expect(select_embedding_implementation(mk(I8, 8, 5120u)), O, "int8_w32 5120 rows=8");
    expect(select_embedding_implementation(mk(I8, 4, 96u)), O, "int8_w32 96 rows=4");
    expect(select_embedding_implementation(mk(I8, 8192, 3072u)), O, "int8_w32 3072 rows=8192");
    expect(select_embedding_implementation(mk(I8, 8193, 3072u)), C, "int8_w32 rows=8193 above measured");
    expect(select_embedding_implementation(mk(I8, 4, 100u)), C, "int8_w32 unaligned hidden");
    expect(select_embedding_implementation(mk(I8, 0, 2048u)), C, "int8_w32 rows=0");
    std::printf("%s: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
