#pragma once
// Minimal CUDA runtime spelling aliases for compiling shared host/runtime code on AMD ROCm/HIP.
// Isolated BEFORE PRIVATE on HIP targets so mixed CUDA+ROCm hosts never resolve NVIDIA headers here.
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <hip/hip_runtime_api.h>
#endif

#ifndef CUDART_CB
#define CUDART_CB
#endif

// Types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaMemPool_t = hipMemPool_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;

// Status & error codes
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorOperatingSystem hipErrorOperatingSystem
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled

// Flags, enums, and device attributes
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamPerThread hipStreamPerThread
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrMemoryPoolsSupported hipDeviceAttributeMemoryPoolsSupported
#define cudaDevAttrPageableMemoryAccessUsesHostPageTables hipDeviceAttributePageableMemoryAccessUsesHostPageTables
#define cudaMemPoolAttrReservedMemCurrent hipMemPoolAttrReservedMemCurrent
#define cudaMemPoolAttrUsedMemCurrent hipMemPoolAttrUsedMemCurrent

// Signature-adapted wrappers (CUDA 12.x -> ROCm/HIP 7.x)
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t * out, cudaGraph_t graph, unsigned long long flags = 0) {
    (void) flags;
    return hipGraphInstantiate(out, graph, nullptr, nullptr, 0);
}
// hipEventRecordWithFlags is not remapped under HIP_API_PER_THREAD_DEFAULT_STREAM, so route null stream explicitly.
inline cudaError_t cudaEventRecordWithFlags(cudaEvent_t ev, cudaStream_t s = nullptr, unsigned int flags = 0) {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) s = hipStreamPerThread;
#endif
    return hipEventRecordWithFlags(ev, s, flags);
}
// hipMallocAsync / hipFreeAsync are not remapped under HIP_API_PER_THREAD_DEFAULT_STREAM in ROCm 7.1.
inline cudaError_t cudaMallocAsync(void ** ptr, size_t bytes, cudaStream_t s) {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) s = hipStreamPerThread;
#endif
    return hipMallocAsync(ptr, bytes, s);
}
inline cudaError_t cudaFreeAsync(void * ptr, cudaStream_t s) {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) s = hipStreamPerThread;
#endif
    return hipFreeAsync(ptr, s);
}
inline cudaError_t cudaStreamGetCaptureInfo(cudaStream_t stream, cudaStreamCaptureStatus * status,
                                            unsigned long long * id = nullptr, cudaGraph_t * graph = nullptr,
                                            const cudaGraphNode_t ** deps = nullptr, size_t * ndeps = nullptr) {
    return hipStreamGetCaptureInfo_v2(stream, status, id, graph, deps, ndeps);
}
// ROCm 7.1.1 hipStreamEndCapture writes an uninitialized Graph* into *out on non-invalidated errors;
// always clear *out on failure so callers like abort_stream_capture() never pass garbage to hipGraphDestroy.
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t * out) {
    cudaGraph_t g = nullptr;
    const cudaError_t e = hipStreamEndCapture(s, out ? &g : nullptr);
    if (out) *out = (e == hipSuccess) ? g : nullptr;
    return e;
}
// hipMemcpyPeerAsync is neither PTDS-remapped nor graph-captured in ROCm 7.1.1: route null stream explicitly, use
// capture-aware D2D hipMemcpyAsync on valid same-device copies, and invalidate capture + set last error on cross-device
// peer copies inside active capture.
inline cudaError_t cudaMemcpyPeerAsync(void * dst, int dst_dev, const void * src, int src_dev, size_t bytes,
                                       cudaStream_t s = nullptr) {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) s = hipStreamPerThread;
#endif
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (const cudaError_t qe = hipStreamIsCapturing(s, &st); qe != hipSuccess) return qe;
    if (dst_dev != src_dev) {
        if (st == hipStreamCaptureStatusActive) return hipStreamQuery(s);  // invalidates s + sets hipGetLastError()
        if (st != hipStreamCaptureStatusNone) return hipMemcpyAsync(nullptr, nullptr, 0, hipMemcpyDeviceToDevice, s);
        return hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, s);
    }
    int count = 0;
    if (const cudaError_t ce = hipGetDeviceCount(&count); ce != hipSuccess) return ce;
    if (dst_dev < 0 || dst_dev >= count) return hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, s);
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, s);
}

// 1:1 runtime API aliases (hipMalloc / hipHostMalloc provide C++ T** overloads and default flags = 0)
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostMalloc
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define cudaMemPoolGetAttribute hipMemPoolGetAttribute
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventQuery hipEventQuery
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphLaunch hipGraphLaunch

#if defined(__HIPCC__)
#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__GFX11__) && !defined(__GFX12__)
#error "tqLLM HIP device code requires wave32 RDNA3/RDNA4 (gfx11xx / gfx12xx)"
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#endif
#if !defined(__AMDGCN_WAVEFRONT_SIZE__) || __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "tqLLM HIP device code requires wave32 compilation"
#endif
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
// Wave32 32-bit mask forwarding overloads for shared CUDA kernels compiled as HIP on RDNA3/RDNA4.
// Unqualified calls preserve ADL for types whose warp-sync overloads are declared in headers included later (e.g. BF16/FP16).
template <class T>
__device__ __forceinline__ T __shfl_sync(unsigned int mask, T val, int src_lane, int width = 32) {
    return __shfl_sync(static_cast<unsigned long long>(mask), val, src_lane, width);
}
template <class T>
__device__ __forceinline__ T __shfl_up_sync(unsigned int mask, T val, unsigned int delta, int width = 32) {
    return __shfl_up_sync(static_cast<unsigned long long>(mask), val, delta, width);
}
template <class T>
__device__ __forceinline__ T __shfl_down_sync(unsigned int mask, T val, unsigned int delta, int width = 32) {
    return __shfl_down_sync(static_cast<unsigned long long>(mask), val, delta, width);
}
template <class T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned int mask, T val, int lane_mask, int width = 32) {
    return __shfl_xor_sync(static_cast<unsigned long long>(mask), val, lane_mask, width);
}
__device__ __forceinline__ unsigned int __ballot_sync(unsigned int mask, int pred) {
    return static_cast<unsigned int>(::__ballot_sync(static_cast<unsigned long long>(mask), pred));
}
template <class T>
__device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, T val) {
    return static_cast<unsigned int>(::__match_any_sync(static_cast<unsigned long long>(mask), val));
}
#endif
