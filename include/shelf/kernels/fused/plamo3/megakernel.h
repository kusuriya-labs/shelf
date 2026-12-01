#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

namespace shelf::kernel {

inline constexpr uint32_t kPlamo3MaxLayers = 24u;
inline constexpr uint32_t kPlamo3MaxVisible = 2048u;
inline constexpr uint32_t kPlamo3MegakernelWorkspaceBytes = 512u * 1024u;

enum Plamo3Projection { PlamoQ, PlamoK, PlamoV, PlamoO, PlamoGate, PlamoUp, PlamoDown };
enum Plamo3Norm { PlamoPreMixer, PlamoQNorm, PlamoKNorm, PlamoPostMixer, PlamoPreMlp, PlamoPostMlp };

struct Plamo3Layer {
    uint32_t weights[7];
    uint32_t params[6];
    uint8_t bits[7];
    uint8_t splits[7];
    const double* rope;
    float rope_scale;
};

struct Plamo3MegakernelArgs {
    Plamo3Layer layers[kPlamo3MaxLayers];
    uint32_t layer_count;
    float eps;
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
};

bool plamo3_megakernel_supported();
hipError_t launch_plamo3_megakernel(const Plamo3MegakernelArgs&, hipStream_t);

}
