// For tests/test_kernel_tests.py, no GPU. With FAKE_CUPTI: a libcupti that only keeps the callback. Without: a program that
// loads the trace library (argv[1]) as the CUDA driver does and reports launches through that libcupti (argv[2]).
#include "cupti_callbacks.h"
#include "cupti_driver_cbid.h"
#ifdef FAKE_CUPTI
extern "C" {
CUpti_CallbackFunc fake_callback;
CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *, CUpti_CallbackFunc f, void *) { fake_callback = f; return CUPTI_SUCCESS; }
CUptiResult cuptiEnableCallback(uint32_t, CUpti_SubscriberHandle, CUpti_CallbackDomain, CUpti_CallbackId) { return CUPTI_SUCCESS; }
}
#else
#include <dlfcn.h>
#include <cstdio>
int main(int, char ** argv) {
    void * trace = dlopen(argv[1], RTLD_NOW), * cupti = dlopen(argv[2], RTLD_NOW);
    if (!trace || !cupti) return std::fprintf(stderr, "%s\n", dlerror()), 1;
    const auto init = reinterpret_cast<int (*)()>(dlsym(trace, "InitializeInjection"));
    if (!init || !init()) return 2;
    const CUpti_CallbackFunc callback = *static_cast<CUpti_CallbackFunc *>(dlsym(cupti, "fake_callback"));
    const auto say = [&](CUpti_CallbackId id, const char * name, CUpti_ApiCallbackSite site) {
        const CUpti_CallbackData d{site, "", nullptr, nullptr, name, 0, nullptr};
        if (callback) callback(nullptr, CUPTI_CB_DOMAIN_DRIVER_API, id, &d);
    };
    say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z5sum_kv", CUPTI_API_ENTER);
    say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, "_Z5sum_kv", CUPTI_API_EXIT);
    say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz, "_Z5sum_kv", CUPTI_API_ENTER);
    say(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, "_Z7scale_kv", CUPTI_API_ENTER);
    say(CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode, "not to be read", CUPTI_API_ENTER);
}
#endif
