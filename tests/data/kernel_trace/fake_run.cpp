// For tests/test_kernel_tests.py, no GPU. With FAKE_CUPTI: a libcupti that only keeps the callback and what was enabled. With
// FAKE_CUDA: a libcuda.so.1 whose contexts are the numbers of their architecture (86: sm_86, 1: the driver call fails).
// Without: a program that loads the trace library (argv[1]) as the CUDA driver does and reports launches through that
// libcupti (argv[2]); argv[3] is that libcuda, argv[4] what to report: launches, contexts, or the number of one call.
#include "cupti_callbacks.h"
#include "cupti_driver_cbid.h"
#if defined(FAKE_CUPTI)
extern "C" {
CUpti_CallbackFunc fake_callback;
bool fake_enabled[4096];
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *, CUpti_CallbackFunc f, void *) { fake_callback = f; return CUPTI_SUCCESS; }
CUptiResult cuptiEnableCallback(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId id) { fake_enabled[id] = true; return CUPTI_SUCCESS; }
}
#elif defined(FAKE_CUDA)
extern "C" {
CUdevice fake_context;
CUresult cuCtxGetDevice(CUdevice * d) { *d = fake_context; return fake_context == 1 ? CUresult(201) : CUDA_SUCCESS; }
CUresult cuDeviceGetAttribute(int * v, CUdevice_attribute a, CUdevice d) {
    *v = a == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? d / 10 : d % 10;
    return CUDA_SUCCESS;
}
}
#else
#include <dlfcn.h>
#include <cstdio>
#include <string>
int main(int, char ** argv) {
    void * cuda = dlopen(argv[3], RTLD_NOW), * trace = dlopen(argv[1], RTLD_NOW), * cupti = dlopen(argv[2], RTLD_NOW);
    if (!trace || !cupti || !cuda) return std::fprintf(stderr, "%s\n", dlerror()), 1;
    const auto init = reinterpret_cast<int (*)()>(dlsym(trace, "InitializeInjection"));
    if (!init || !init()) return 2;
    const CUpti_CallbackFunc callback = *static_cast<CUpti_CallbackFunc *>(dlsym(cupti, "fake_callback"));
    const bool * enabled = static_cast<bool *>(dlsym(cupti, "fake_enabled"));
    auto * current = static_cast<CUdevice *>(dlsym(cuda, "fake_context"));
    static char contexts[2];
    const auto say = [&](CUpti_CallbackId id, const char * name, CUpti_ApiCallbackSite site, int arch, int context = 0) {
        *current = arch;
        const CUpti_CallbackData d{site, "", nullptr, nullptr, name, 0, arch ? reinterpret_cast<CUcontext>(&contexts[context]) : nullptr};
        if (callback && enabled[id]) callback(nullptr, CUPTI_CB_DOMAIN_DRIVER_API, id, &d);
    };
    const std::string what = argv[4];
    if (what == "launches") {
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z5sum_kv", CUPTI_API_ENTER, 86);
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z5sum_kv", CUPTI_API_EXIT, 86);
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz, "_Z5sum_kv", CUPTI_API_ENTER, 86);
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, "_Z7scale_kv", CUPTI_API_ENTER, 86);
    } else if (what == "contexts") {
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z6none_kv", CUPTI_API_ENTER, 0);
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z6fail_kv", CUPTI_API_ENTER, 1);
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z5sum_kv", CUPTI_API_ENTER, 86);   // after a failed question: asked again
        say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z5sum_kv", CUPTI_API_ENTER, 120);  // another card, the same address
    } else {
        say(CUpti_CallbackId(std::stoi(what)), "not to be read", CUPTI_API_ENTER, 86);
    }
}
#endif
