#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "exl3_devctx.cuh"
#include "../util.h"
#include "../util.cuh"

//DevCtx::DevCtc()
//{
//    int num_sms[MAX_DEVICES] = {};
//    int cc[MAX_DEVICES] = {};
//    void* locks[MAX_DEVICES] = {};
//    std::mutex mtx;
//}

DevCtx& DevCtx::instance()
{
    static DevCtx ctx;
    return ctx;
}

int DevCtx::get_num_sms(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!num_sms[device])
        cuda_check(cudaDeviceGetAttribute(&num_sms[device], cudaDevAttrMultiProcessorCount, device));
    return num_sms[device];
}

#if !defined(USE_ROCM)
__global__ void exl3_ampere_probe_kernel(int* ok)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    *ok = 1;
#else
    (void) ok;
#endif
}

static bool probe_ampere_kernels(int device)
{
    const c10::cuda::CUDAGuard guard(device);
    cudaFuncAttributes attr{};
    cudaError_t attr_err = cudaFuncGetAttributes(&attr, exl3_ampere_probe_kernel);
    TORCH_CHECK(
        attr_err == cudaSuccess,
        "exl3_ampere_probe_kernel: cudaFuncGetAttributes failed on device ",
        device,
        ": ",
        cudaGetErrorString(attr_err)
    );
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaError_t cap_err = cudaThreadExchangeStreamCaptureMode(&mode);
    cudaError_t err = cap_err;
    cudaStream_t stream = nullptr;
    int* dev_flag = nullptr;
    int ok = 0;
    if (err == cudaSuccess) err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (err == cudaSuccess) err = cudaMalloc(&dev_flag, sizeof(int));
    if (err == cudaSuccess) err = cudaMemsetAsync(dev_flag, 0, sizeof(int), stream);
    if (err == cudaSuccess)
    {
        exl3_ampere_probe_kernel<<<1, 1, 0, stream>>>(dev_flag);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaMemcpyAsync(&ok, dev_flag, sizeof(int), cudaMemcpyDeviceToHost, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (dev_flag)
    {
        cudaError_t free_err = cudaFree(dev_flag);
        if (err == cudaSuccess) err = free_err;
    }
    if (stream)
    {
        cudaError_t destroy_err = cudaStreamDestroy(stream);
        if (err == cudaSuccess) err = destroy_err;
    }
    if (cap_err == cudaSuccess)
    {
        cudaError_t restore_err = cudaThreadExchangeStreamCaptureMode(&mode);
        if (err == cudaSuccess) err = restore_err;
    }
    TORCH_CHECK(
        err == cudaSuccess,
        "exl3_ampere_probe_kernel failed on device ",
        device,
        ": ",
        cudaGetErrorString(err)
    );
    return ok == 1;
}
#endif

bool DevCtx::has_ampere_kernels_locked(int device)
{
#if defined(USE_ROCM)
    (void) device;
    return true;
#else
    if (!ampere_ok[device])
    {
        cudaDeviceProp prop;
        cuda_check(cudaGetDeviceProperties(&prop, device));
        ampere_ok[device] = (prop.major >= 8 && probe_ampere_kernels(device)) ? 2 : 1;
    }
    return ampere_ok[device] == 2;
#endif
}

bool DevCtx::has_ampere_kernels(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    return has_ampere_kernels_locked(device);
}

int DevCtx::get_cc(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!cc[device])
    {
        cudaDeviceProp prop;
        cuda_check(cudaGetDeviceProperties(&prop, device));
#if !defined(USE_ROCM)
        if (prop.major < 8 || !has_ampere_kernels_locked(device)) cc[device] = CC_OLD;
        else
#endif
        if (prop.major >= 10) cc[device] = CC_BLACKWELL;
        else if (prop.major >= 9) cc[device] = CC_HOPPER;
        else if (prop.major >= 8 && prop.minor >= 9) cc[device] = CC_ADA;
        else if (prop.major >= 8) cc[device] = CC_AMPERE;
        else cc[device] = CC_OLD;
    }
    return cc[device];
}

void* DevCtx::get_ws(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!ws[device])
    {
        c10::cuda::CUDAGuard guard(device);
        cudaError_t e = cudaMalloc(&ws[device], WORKSPACE_SIZE);
        TORCH_CHECK(e == cudaSuccess, "exl3 workspace allocation failed on device ", device, ": ", cudaGetErrorString(e));
    }
    return ws[device];
}

int* DevCtx::get_locks(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!locks[device])
    {
        c10::cuda::CUDAGuard guard(device);
        size_t size = (MAX_TILES_C + MAX_BARRIERS * 2 + MOE_SCHED_INTS) * sizeof(int);
        cudaError_t e = cudaMalloc(&locks[device], size);
        TORCH_CHECK(e == cudaSuccess, "exl3 lock buffer allocation failed on device ", device, ": ", cudaGetErrorString(e));
        e = cudaMemset(locks[device], 0, size);
        TORCH_CHECK(e == cudaSuccess, "exl3 lock buffer memset failed: ", cudaGetErrorString(e));
    }
    return (int*) locks[device];
}

int g_get_cc(int device)
{
    return DevCtx::instance().get_cc(device);
}

int g_get_num_sms(int device)
{
    return DevCtx::instance().get_num_sms(device);
}

void prepare_ctx(int device)
{
    DevCtx::instance().get_num_sms(device);
    DevCtx::instance().get_cc(device);
    DevCtx::instance().get_locks(device);
}
