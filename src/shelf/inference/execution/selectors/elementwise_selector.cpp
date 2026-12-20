#include <shelf/inference/execution/selectors/elementwise_selector.h>
#include <shelf/inference/execution/selectors/selector_limits.h>

namespace shelf::execution {
namespace {

struct Rule {
    ElementwiseProfile profile;
    uint32_t features;
    uint32_t aux;
    uint32_t min_rows;
    uint32_t max_rows;
};

// The elementwise kernels address rows with blockIdx.y + blockIdx.z * gridDim.y, so the
// hardware bound on grid.y (65535) is not the limit here. Group rows grow with tokens * top_k,
// so the MoE FFN needs a bound above the token row cap. 131072 covers the 8192 token bucket
// (Qwen4Exp: experts 512, top_k 10 -> 89600 group rows) and was measured with the SwiGLU
// kernel: p50 571 us at 89600 rows / 640 features, linear in rows and ~5.8x faster than the
// correctness path. Raising the bucket above 8192 tokens has to come with a measurement of
// that bucket, not with this bound.
constexpr uint32_t kMeasuredMaxGroupRows = 131072u;

constexpr Rule kRules[] = {
    // PLaMo 3 BF16 residuals, SwiGLU components and contiguous halves.
    {ElementwiseProfile::ScaleBf16ToF32, 107520u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulBf16, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulBf16, 16384u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 1536u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 4096u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 16384u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16Halves, 128u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16Halves, 512u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16Halves, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16Halves, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16Halves, 16384u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 2560u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 9216u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 4096u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulF32F32ToBf16, 4096u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16InterleavedHeads, 4096u, 256u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 5120u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 17408u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulF32F32ToBf16, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16InterleavedHeads, 6144u, 256u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluF32ToBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluF32ToBf16, 8192u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 4096u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleF32, 2048u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 3072u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluF32ToBf16, 5120u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 3072u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulF32F32ToBf16, 3072u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 8704u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleF32, 1024u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16InterleavedHeads, 3072u, 256u, 1u, kOptimizedMaxRows},
    // Hybrid MoE FFN: the routed gate / up fusion and the shared expert work on
    // group rows, whose count grows with tokens * top_k.
    {ElementwiseProfile::SwigluBf16, 512u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::SwigluBf16, 128u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 1u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 2048u, 0u, 1u, kOptimizedMaxRows},
    // Hybrid MoE at tp_size 2: the GDN gate / conv planes and the shared expert are
    // half as wide on a rank. Group rows and the routed expert widths do not change.
    {ElementwiseProfile::SiluF32ToBf16, 4096u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 2048u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulF32F32ToBf16, 2048u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 256u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::SplitBf16InterleavedHeads, 2048u, 256u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 2048u, 0u, 1u, kOptimizedMaxRows},
    // Qwen4Exp / Qwen4-35B-A3B hyper-connections and PLE elementwise widths.
    {ElementwiseProfile::ScaleBf16, 2048u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleBf16, 320u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleBf16, 256u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleBf16, 4u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleBf16, 8192u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 640u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::SwigluBf16, 384u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::SwigluBf16, 320u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::SwigluBf16, 160u, 0u, 1u, kMeasuredMaxGroupRows},
    {ElementwiseProfile::ResidualBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 8192u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 4u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 320u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleBf16, 2560u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16, 10240u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16, 4u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16, 1u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidF32, 1u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16, 2560u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 320u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 256u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 2560u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 6144u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 14336u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16, 14336u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulBf16, 14336u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluF32ToBf16, 2560u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluF32ToBf16, 2048u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 1536u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SiluBf16ToF32, 1024u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulF32F32ToBf16, 1536u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::MulF32F32ToBf16, 1024u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 4352u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleF32, 512u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16InterleavedHeads, 1536u, 256u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SplitBf16InterleavedHeads, 1024u, 256u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 1536u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SigmoidBf16ToF32, 1024u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ResidualBf16, 6656u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::SwigluBf16, 19968u, 0u, 1u, kOptimizedMaxRows},
    {ElementwiseProfile::ScaleF32, 202048u, 0u, 1u, kOptimizedMaxRows},
};

}  // namespace

ElementwiseImplementation select_elementwise_implementation(
    const ElementwiseSelectorInput& in) {
    for (const auto& r : kRules) {
        if (r.profile != in.profile) continue;
        if (r.features != in.features) continue;
        if (r.aux != in.aux) continue;
        if (in.rows < r.min_rows || in.rows > r.max_rows) continue;
        return ElementwiseImplementation::Optimized;
    }
    return ElementwiseImplementation::Correctness;
}

}  // namespace shelf::execution
