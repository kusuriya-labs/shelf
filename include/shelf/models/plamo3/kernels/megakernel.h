#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/execution/weight_table.h>
#include <hip/hip_runtime.h>

namespace shelf::kernel {

inline constexpr uint32_t kPlamo3MaxLayers = 32u;
inline constexpr uint32_t kPlamo3MaxVisible = 2048u;
inline constexpr uint64_t kPlamo3MegakernelWorkspaceBytes08 = 1ull * 1024ull * 1024ull;
inline constexpr uint64_t kPlamo3MegakernelWorkspaceBytes2b = 512ull * 1024ull;
inline constexpr uint64_t kPlamo3MegakernelWorkspaceBytes8b = 4ull * 1024ull * 1024ull;
inline constexpr uint64_t kPlamo3MegakernelWorkspaceBytes = kPlamo3MegakernelWorkspaceBytes8b;

struct Plamo3Geometry {
    uint32_t hidden = 2560u;
    uint32_t query = 3072u;
    uint32_t kv = 512u;
    uint32_t intermediate = 10240u;
};

inline constexpr Plamo3Geometry kPlamo3Geometry08{1536u, 2048u, 128u, 6144u};
inline constexpr Plamo3Geometry kPlamo3Geometry2b{2560u, 3072u, 512u, 10240u};
inline constexpr Plamo3Geometry kPlamo3Geometry8b{4096u, 4096u, 512u, 16384u};

inline constexpr bool operator==(const Plamo3Geometry& a, const Plamo3Geometry& b) {
    return a.hidden == b.hidden && a.query == b.query && a.kv == b.kv &&
           a.intermediate == b.intermediate;
}

inline constexpr bool plamo3_geometry_supported(const Plamo3Geometry& g) {
    return g == kPlamo3Geometry08 || g == kPlamo3Geometry2b || g == kPlamo3Geometry8b;
}

inline constexpr uint32_t plamo3_geometry_index(const Plamo3Geometry& g) {
    if (g == kPlamo3Geometry08) return 0u;
    if (g == kPlamo3Geometry2b) return 1u;
    if (g == kPlamo3Geometry8b) return 2u;
    return UINT32_MAX;
}

inline constexpr uint64_t plamo3_megakernel_workspace_bytes(const Plamo3Geometry& g) {
    if (g == kPlamo3Geometry08) return kPlamo3MegakernelWorkspaceBytes08;
    if (g == kPlamo3Geometry2b) return kPlamo3MegakernelWorkspaceBytes2b;
    if (g == kPlamo3Geometry8b) return kPlamo3MegakernelWorkspaceBytes8b;
    return 0u;
}

inline constexpr uint32_t plamo3_megakernel_accum_floats(const Plamo3Geometry& g) {
    if (g == kPlamo3Geometry08 || g == kPlamo3Geometry8b) return 32u * g.intermediate;
    if (g == kPlamo3Geometry2b) return 65536u;
    return 0u;
}

inline constexpr uint32_t kPlamo3Bf16 = 1u << 0u;

enum Plamo3Projection { PlamoQ, PlamoK, PlamoV, PlamoO, PlamoGate, PlamoUp, PlamoDown };
enum Plamo3Norm { PlamoPreMixer, PlamoQNorm, PlamoKNorm, PlamoPostMixer, PlamoPreMlp, PlamoPostMlp };

struct Plamo3Layer {
    uint16_t weights[7];
    uint16_t params[6];
    uint8_t bits[7];
    uint8_t splits[7];
    uint8_t grouped_qkv = 0u;
    uint8_t grouped_mlp = 0u;
    uint8_t bf16 = 0u;
    const double* rope;
    float rope_scale;
};

struct Plamo3MegakernelArgs {
    Plamo3Layer layers[kPlamo3MaxLayers];
    uint32_t layer_count;
    float eps;
    Plamo3Geometry geometry;
    uint32_t flags;
    const runtime::WeightSlot* weights;
    const runtime::StaticParameterSlot* params;
    const bf16_t* input;
    bf16_t* output;
    const uint32_t* positions;
    const uint32_t* slots;
    state::SequenceBlockTableDeviceView table;
    state::PagedKVPoolBF16View kv;
    void* workspace;
    uint32_t* error_word;
    uint64_t workspace_bytes = 0u;
};

bool plamo3_megakernel_supported();
bool plamo3_megakernel_supported(const Plamo3Geometry& geometry, bool bf16);
hipError_t launch_plamo3_megakernel(const Plamo3MegakernelArgs&, hipStream_t);

}  // namespace shelf::kernel
