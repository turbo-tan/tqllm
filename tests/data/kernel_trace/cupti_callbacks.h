#pragma once
// Stand-in for the CUPTI and driver headers in tests/test_kernel_tests.py: only what tools/dev/kernel_trace.cpp uses.
#include <cstdint>
#define CUPTIAPI
typedef struct CUctx_st * CUcontext;
typedef int CUdevice;
enum CUresult { CUDA_SUCCESS = 0 };
enum CUdevice_attribute { CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76 };
enum CUptiResult { CUPTI_SUCCESS = 0 };
enum CUpti_CallbackDomain { CUPTI_CB_DOMAIN_DRIVER_API = 1 };
enum CUpti_ApiCallbackSite { CUPTI_API_ENTER = 0, CUPTI_API_EXIT = 1 };
typedef uint32_t CUpti_CallbackId;
typedef struct CUpti_Subscriber_st * CUpti_SubscriberHandle;
typedef void (*CUpti_CallbackFunc)(void *, CUpti_CallbackDomain, CUpti_CallbackId, const void *);
struct CUpti_CallbackData {
    CUpti_ApiCallbackSite callbackSite;
    const char * functionName;
    const void * functionParams;
    void * functionReturnValue;
    const char * symbolName;
    uint32_t correlationId;
    CUcontext context;
};
extern "C" {
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *, CUpti_CallbackFunc, void *);
CUptiResult cuptiEnableCallback(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId);
}
