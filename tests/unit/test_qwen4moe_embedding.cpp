#include <shelf/core/memory/arena.h>
#include <shelf/kernels/optimized/embedding.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/models/qwen4moe/weights/qwen4moe_weights.h>
#include <shelf/quantization/bundle/hf_manifest.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    } else {
        std::fprintf(stderr, "ok: %s\n", what);
    }
}
float bf16_value(shelf::bf16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "/opt/zen/work/shelf/models/Qwen/Qwen4-35B-A3B-FP8";
    if (const char* env = std::getenv("SHELF_QWEN4MOE_MODEL_DIR")) model_dir = env;
    std::uint32_t device = 0;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = std::stoul(argv[++i]);

    check(hipSetDevice(static_cast<int>(device)) == hipSuccess, "device");
    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream) == hipSuccess, "stream");
    auto arena = shelf::gpu::GpuArena::create(static_cast<int>(device), 2ull << 30);
    check(arena.ok(), "arena");
    if (!arena.ok()) return 1;

    auto config = shelf::qwen4_hybrid::read_qwen4_text_config(model_dir);
    check(config.ok(), "config");
    shelf::qwen4moe::LoadOptions options;
    options.tp_size = 2;
    options.tp_rank = 0;
    options.mtp_only = true;
    auto weights = shelf::qwen4moe::load_rank(model_dir, arena.value(), stream, options);
    check(weights.ok(), "load rank");
    if (!weights.ok()) return 1;
    const auto& emb = weights.value().embed_tokens;
    check(emb.host_resident, "embedding is host resident");

    const std::uint32_t hidden = 2048;
    const std::uint32_t ids[5] = {760u, 6511u, 314u, 9338u, 369u};
    std::vector<std::int32_t> host_ids(ids, ids + 5);
    auto* d_ids = static_cast<std::int32_t*>(
        arena.value().allocate_aligned(host_ids.size() * sizeof(std::int32_t), 256).value().data());
    check(hipMemcpyAsync(d_ids, host_ids.data(), host_ids.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream) == hipSuccess,
          "ids upload");
    auto* d_out = static_cast<shelf::bf16_t*>(
        arena.value().allocate_aligned(host_ids.size() * hidden * sizeof(shelf::bf16_t), 256)
            .value()
            .data());
    const hipError_t err = shelf::kernel::launch_embedding_bf16(
        static_cast<const shelf::bf16_t*>(emb.host_payload), d_ids, d_out,
        static_cast<std::uint32_t>(host_ids.size()),
        static_cast<std::uint32_t>(emb.rows), hidden, hidden, nullptr, stream);
    check(err == hipSuccess, "embedding launch");
    check(hipStreamSynchronize(stream) == hipSuccess, "sync");
    std::vector<shelf::bf16_t> out(host_ids.size() * hidden);
    check(hipMemcpy(out.data(), d_out, out.size() * sizeof(shelf::bf16_t),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "output readback");

    const auto* table = static_cast<const shelf::bf16_t*>(emb.host_payload);
    for (std::size_t r = 0; r < host_ids.size(); ++r) {
        const std::uint32_t id = ids[r];
        double maxdiff = 0.0;
        double ref_rms = 0.0;
        for (std::uint32_t i = 0; i < hidden; ++i) {
            const float want = bf16_value(table[static_cast<std::size_t>(id) * hidden + i]);
            const float got = bf16_value(out[r * hidden + i]);
            maxdiff = std::fmax(maxdiff, std::fabs(got - want));
            ref_rms += static_cast<double>(want) * want;
        }
        std::fprintf(stderr, "id %u maxdiff %.6g ref_rms %.6g\n", id, maxdiff,
                     std::sqrt(ref_rms / hidden));
        check(maxdiff == 0.0, "embedding row matches the table");
    }
    check(hipStreamDestroy(stream) == hipSuccess, "stream destroy");
    std::fprintf(stderr, failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
