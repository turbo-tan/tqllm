// Records which CUDA kernels a process launches: one text file per process, read by tools/kernel_tests.py. It is a CUPTI
// injection library: the CUDA driver loads it when CUDA_INJECTION64_PATH names it, so the engine and the tests are the
// normal build, and without that variable nothing of it exists in the process.
//
//   g++ -std=c++17 -O2 -fPIC -shared -I$CUDA/include tools/dev/kernel_trace.cpp -o libkernel_trace.so -ldl
//   CUDA_INJECTION64_PATH=$PWD/libkernel_trace.so TQLLM_KERNEL_TRACE_DIR=/dir ctest ...
//
// TQLLM_KERNEL_TRACE_DIR    existing folder for the files (needed)
// TQLLM_KERNEL_TRACE_LABEL  a name for this run, for example "model:Qwen4-35B TQT" (a server run that is no ctest)
// TQLLM_KERNEL_TRACE_CUPTI  libcupti.so to load (default: libcupti.so of the library path; it must support the card)
//
// Lines: "p <command>" this process and its parents (names the ctest), "l <label>", "k <arch> <mangled kernel>" at the first
// launch of each kernel, "? <arch>" (0: not known) a kernel that a graph call adds or replaces without naming it, or a launch
// whose card is not known, "e" the normal end. A kernel recorded into a CUDA graph passes the launch call while the graph is captured, so replays need no line of their own.
#include <cupti_callbacks.h>
#include <cupti_driver_cbid.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <utility>

namespace {
struct Trace {
    int fd = -1;
    std::mutex lock;
    std::set<std::pair<int, std::string>> seen;
    CUresult (*attribute)(int *, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*device)(CUdevice *) = nullptr;
};
Trace & trace() {
    static Trace * t = new Trace;  // never destroyed: kernels may still run while the process ends
    return *t;
}

void line(char kind, const std::string & text) {
    std::string s(1, kind);
    if (!text.empty()) s += " " + text;
    s += "\n";
    if (write(trace().fd, s.data(), s.size()) != ssize_t(s.size())) std::perror("kernel_trace");
}

// a /proc file with its NUL separators as tabs
std::string proc(int pid, const char * what) {
    std::string out;
    if (FILE * f = std::fopen(("/proc/" + std::to_string(pid) + "/" + what).c_str(), "r")) {
        char b[4096];
        for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) out.append(b, n);
        std::fclose(f);
    }
    for (char & c : out) c = c == '\0' ? '\t' : c == '\n' ? ' ' : c;
    while (!out.empty() && out.back() == '\t') out.pop_back();
    return out;
}
int parent(int pid) {
    const std::string s = proc(pid, "stat");  // pid (name) state ppid: the name may hold spaces and brackets
    const size_t at = s.rfind(')');
    return at == std::string::npos || at + 4 > s.size() ? 0 : std::atoi(s.c_str() + at + 4);
}

int arch_of(CUcontext c) {  // 86 for sm_86; 0: not known
    // asked each time, never kept by context: a new context can get the address of a destroyed one
    Trace & t = trace();
    CUdevice d;
    int major = 0, minor = 0;
    if (!c || !t.device || !t.attribute || t.device(&d) != CUDA_SUCCESS ||
        t.attribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d) != CUDA_SUCCESS ||
        t.attribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d) != CUDA_SUCCESS)
        return 0;
    return major * 10 + minor;
}

constexpr CUpti_CallbackId LAUNCH[] = {
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
    CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz};
// calls that put a kernel into a graph without a launch: CUPTI documents the kernel's name for launch calls only. The general
// ones (NodeSetParams, AddNode) also serve copies; they count as well. Needs the headers of CUDA 12.9 or newer
constexpr CUpti_CallbackId GRAPH[] = {
    CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode, CUPTI_DRIVER_TRACE_CBID_cuGraphAddKernelNode_v2,
    CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode, CUPTI_DRIVER_TRACE_CBID_cuGraphAddNode_v2,
    CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams, CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetParams_v2,
    CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams, CUPTI_DRIVER_TRACE_CBID_cuGraphExecKernelNodeSetParams_v2,
    CUPTI_DRIVER_TRACE_CBID_cuGraphNodeSetParams, CUPTI_DRIVER_TRACE_CBID_cuGraphExecNodeSetParams};

void CUPTIAPI on_launch(void *, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void * data) {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API) return;
    const auto * d = static_cast<const CUpti_CallbackData *>(data);
    if (d->callbackSite != CUPTI_API_ENTER) return;
    std::lock_guard<std::mutex> hold(trace().lock);
    const int arch = arch_of(d->context);
    const bool launch = std::find(std::begin(LAUNCH), std::end(LAUNCH), id) != std::end(LAUNCH);
    const std::string name = launch && arch && d->symbolName ? d->symbolName : "";
    if (trace().seen.emplace(arch, name).second) line(name.empty() ? '?' : 'k', std::to_string(arch) + (name.empty() ? "" : " " + name));
}
}  // namespace

extern "C" int InitializeInjection(void) {  // called by the driver in cuInit
    const char * dir = std::getenv("TQLLM_KERNEL_TRACE_DIR");
    if (!dir || trace().fd >= 0) return 1;
    timespec now{};
    clock_gettime(CLOCK_REALTIME, &now);
    char path[4096];
    std::snprintf(path, sizeof path, "%s/%lld%09ld-%d.trace", dir, static_cast<long long>(now.tv_sec), now.tv_nsec, int(getpid()));
    const char * lib = std::getenv("TQLLM_KERNEL_TRACE_CUPTI");
    void * h = dlopen(lib ? lib : "libcupti.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "kernel_trace: %s\n", dlerror());
        return 0;
    }
    const auto subscribe = reinterpret_cast<decltype(&cuptiSubscribe)>(dlsym(h, "cuptiSubscribe"));
    const auto enable = reinterpret_cast<decltype(&cuptiEnableCallback)>(dlsym(h, "cuptiEnableCallback"));
    CUpti_SubscriberHandle who;
    if (!subscribe || !enable || subscribe(&who, CUpti_CallbackFunc(on_launch), nullptr) != CUPTI_SUCCESS) {
        std::fprintf(stderr, "kernel_trace: cannot subscribe to CUPTI (another profiler, or a card this CUPTI does not know)\n");
        return 0;
    }
    trace().fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (trace().fd < 0) {
        std::perror(path);
        return 0;
    }
    if (void * cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD)) {
        trace().device = reinterpret_cast<decltype(trace().device)>(dlsym(cuda, "cuCtxGetDevice"));
        trace().attribute = reinterpret_cast<decltype(trace().attribute)>(dlsym(cuda, "cuDeviceGetAttribute"));
    }
    std::lock_guard<std::mutex> hold(trace().lock);
    int pid = getpid();
    for (int i = 0; i < 16 && pid > 1; ++i, pid = parent(pid)) line('p', proc(pid, "cmdline"));
    if (const char * label = std::getenv("TQLLM_KERNEL_TRACE_LABEL")) line('l', label);
    const auto on = [&](CUpti_CallbackId id) {
        if (enable(1, who, CUPTI_CB_DOMAIN_DRIVER_API, id) == CUPTI_SUCCESS) return;
        std::fprintf(stderr, "kernel_trace: CUPTI callback %d not available\n", int(id));
        line('?', "0");  // the record may miss kernels: the plan then runs this test always
    };
    for (CUpti_CallbackId id : LAUNCH) on(id);
    for (CUpti_CallbackId id : GRAPH) on(id);
    std::atexit([] {
        std::lock_guard<std::mutex> hold(trace().lock);
        line('e', "");
    });
    return 1;
}
