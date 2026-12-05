#pragma once

#include <shelf/kernels/optimized/qsa.h>

#include <hip/hip_runtime.h>

namespace shelf::kernel {

struct QsaDecodePrep {
    const bf16_t* query = nullptr;
    const bf16_t* query_norm = nullptr;
    bf16_t* output = nullptr;
    uint32_t query_stride = 0;
    uint32_t output_stride = 0;
    float query_eps = kQsaKeyCacheEps;
};

hipError_t launch_qsa_decode_prep(const QsaKeyCacheBatchArgs& args,
                                  const QsaDecodePrep& prep,
                                  hipStream_t stream);

hipError_t launch_qsa_key_cache(const QsaKeyCacheArgs& args, hipStream_t stream);
hipError_t launch_qsa_key_cache_batch(const QsaKeyCacheBatchArgs& args,
                                      hipStream_t stream);
hipError_t launch_qsa_key_cache_blocks(const QsaKeyCacheBatchArgs& args,
                                       hipStream_t stream);

}  // namespace shelf::kernel
