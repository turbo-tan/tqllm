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
using cudaMemPool_t = hipMemPool_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;

// Status & error codes
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorOperatingSystem hipErrorOperatingSystem
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorInvalidConfiguration hipErrorInvalidConfiguration
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled

// Flags, enums, and device attributes
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecordExternal hipEventRecordExternal
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrPageableMemoryAccessUsesHostPageTables hipDeviceAttributePageableMemoryAccessUsesHostPageTables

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
// hipMemcpyPeerAsync is neither PTDS-remapped nor graph-captured in ROCm 7.1.1: route null stream explicitly, use
// capture-aware D2D hipMemcpyAsync on same-device copies, and refuse cross-device peer copies during active capture.
inline cudaError_t cudaMemcpyPeerAsync(void * dst, int dst_dev, const void * src, int src_dev, size_t bytes,
                                       cudaStream_t s = nullptr) {
#ifdef HIP_API_PER_THREAD_DEFAULT_STREAM
    if (!s) s = hipStreamPerThread;
#endif
    if (dst_dev == src_dev) return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, s);
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(s, &st) == hipSuccess && st != hipStreamCaptureStatusNone)
        return hipErrorStreamCaptureUnsupported;
    return hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, s);
}

// 1:1 runtime API aliases (hipMalloc / hipHostMalloc provide C++ T** overloads and default flags = 0)
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostMalloc
#define cudaMallocHost hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaMemset hipMemset
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceGetDefaultMemPool hipDeviceGetDefaultMemPool
#define cudaMemPoolTrimTo hipMemPoolTrimTo
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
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
