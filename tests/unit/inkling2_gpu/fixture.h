#pragma once

#include "support/test_harness.h"
#include "../inkling2_oracle.h"

#include <shelf/models/inkling2/decode_ops.h>
#include <shelf/models/inkling2/exl3_decode.h>
#include <shelf/models/inkling2/executor.h>
#include <shelf/models/loaded_model.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <bit>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string_view>

namespace inkling2_gpu_test {

using namespace shelf;
using namespace shelf::inkling2;
using namespace inkling2_test;

void hip(hipError_t error);

template <class T>
T* buffer(gpu::GpuArena& arena, std::size_t count) {
    return static_cast<T*>(require(arena.allocate_aligned(count * sizeof(T), 16)).data());
}

template <class T>
T* upload(gpu::GpuArena& arena, std::span<const T> source) {
    auto* dst = buffer<T>(arena, source.size());
    hip(hipMemcpy(dst, source.data(), source.size_bytes(), hipMemcpyHostToDevice));
    return dst;
}

template <class T>
std::vector<T> download(const T* p, std::size_t size) {
    std::vector<T> data(size);
    hip(hipGetLastError());
    hip(hipDeviceSynchronize());
    hip(hipMemcpy(data.data(), p, size * sizeof(T), hipMemcpyDeviceToHost));
    return data;
}

struct Int8W32Host {
    std::vector<std::int8_t> codes;
    std::vector<fp16_t> scales;
    Row dequant;
    Row dequant_bf16;
};

void end_to_end(const std::string& dir, const HostCheckpoint& host, gpu::GpuArena& arena);
void real_end_to_end(const std::string& dir, gpu::GpuArena& arena, bool expect_exl, bool exl_fixture);
void decode_mixing(gpu::GpuArena& arena);
void decode_projections(gpu::GpuArena& arena);
void decode_attention_state(gpu::GpuArena& arena);
void decode_tail(gpu::GpuArena& arena);
void decode_experts(gpu::GpuArena& arena);
void flash_precision(bool sliding);
void flash_pv_cancellation(gpu::GpuArena& arena);
void flash_bias_rounding(gpu::GpuArena& arena);
void batched_kernels(const HostCheckpoint& host);
void kernels(const HostCheckpoint& host, gpu::GpuArena& arena);
void check(bool passed, const char* message);
void check(Status status);
float f16_value(std::uint16_t bits);
std::vector<bf16_t> encoded(const Row& input);
float max_error(const Row& actual, const Row& expected);
gpu_ops::Packed load_packed(const HostCheckpoint& host, gpu::GpuArena& arena, const std::string& name);
Row noise(std::size_t n, unsigned seed, float scale);
double bf16_ulp(double x);
void match_bf16(const Row& actual, const std::vector<double>& expected, double flip_limit, const char* message);
Int8W32Host quantize_host_int8_w32(const Row& src, int rows, int cols);

}
