#pragma once
// Thin Vulkan compute layer for the Vulkan backend: one device, one compute queue, storage buffers, compute pipelines
// built from SPIR-V compiled at build time (shaders/*.comp), and recorded command sequences ("graphs") that are
// submitted again and again (a decode step reads its position from a host-written buffer, so it is recorded once).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace tqllm::vk {

void check(VkResult r, const char * what);

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    size_t bytes = 0;
    void * mapped = nullptr;  // host-visible buffers only
};

struct Pipeline {
    std::string name;
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    int buffers = 0;
    uint32_t push_bytes = 0;
};

// One bound storage range of a dispatch.
struct Arg {
    const Buffer * b;
    size_t offset = 0, bytes = 0;  // bytes 0: to the end of the buffer
    Arg(const Buffer & buf) : b(&buf) {}
    Arg(const Buffer & buf, size_t off, size_t n) : b(&buf), offset(off), bytes(n) {}
};

class Device;

// A recorded command sequence. Dispatches are separated by a compute -> compute memory barrier unless the caller
// groups independent dispatches with barrier(false) between them.
class Graph {
public:
    explicit Graph(Device & d);
    ~Graph();
    Graph(const Graph &) = delete;
    Graph & operator=(const Graph &) = delete;
    void dispatch(const Pipeline & p, const std::vector<Arg> & args, const void * push, uint32_t push_bytes, uint32_t gx,
                  uint32_t gy = 1, uint32_t gz = 1);
    void barrier();                                   // compute writes visible to the next dispatches
    // the next dispatch does not read what the dispatches since the last barrier write (no barrier before it)
    void parallel() { dirty_ = false; }
    void copy(const Buffer & src, size_t so, const Buffer & dst, size_t dst_off, size_t bytes);
    void timestamp(uint32_t index);                   // GPU clock into the device's query pool (profiling)
    void finish();                                    // ends recording
    void run();                                       // submit and wait
    // submit without waiting: a later run() on the same queue waits for it too (its first dispatch needs a barrier)
    void submit();
    // submit with the graph's own fence; wait() blocks until that submission is done
    void submit_fenced();
    void wait();
    size_t dispatches() const { return dispatches_; }
    // profiling: a timestamp after each of the first 1023 dispatches (each then waits for the one before it);
    // stamps() names the dispatch each timestamp closes
    void profile() { profile_ = true; timestamp(0); }
    const std::vector<std::string> & stamps() const { return stamps_; }
private:
    Device & d_;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> pools_;
    uint32_t pool_left_ = 0;
    size_t dispatches_ = 0;
    bool open_ = true, dirty_ = false, profile_ = false, pending_ = false;
    VkFence fence_ = VK_NULL_HANDLE;
    std::vector<std::string> stamps_;
    VkDescriptorSet allocate(const Pipeline & p);
};

class Device {
public:
    // index: which Vulkan physical device (-1: the first discrete GPU, else the first device)
    explicit Device(int index = -1);
    ~Device();
    Device(const Device &) = delete;
    Device & operator=(const Device &) = delete;
    Buffer device_buffer(size_t bytes);               // device-local storage buffer
    Buffer host_buffer(size_t bytes);                 // host-visible, coherent, mapped (readback / per-step inputs)
    Buffer gtt_buffer(size_t bytes);                  // write-combined host-visible GTT storage buffer (GPU-read weights, no CPU cache snoop)
    void release(Buffer & b);
    void upload(const Buffer & dst, size_t offset, const void * src, size_t bytes);  // chunked through a staging buffer
    struct CopyOp { size_t dst_offset; const void * src; size_t bytes; };
    // copy all regions into staging and issue one batched transfer + compute barrier (async when wait=false; drains before next use)
    void upload_batch(const Buffer & dst, const std::vector<CopyOp> & ops, bool wait = true);
    void download(const Buffer & src, size_t offset, void * dst, size_t bytes);
    void fill_zero(const Buffer & dst);
    const Pipeline & pipeline(const std::string & name);  // built-in shader by name (vk_shaders.hpp), built on first use
    std::string name() const { return name_; }
    uint32_t subgroup() const { return subgroup_; }
    size_t device_bytes() const { return device_bytes_; }  // device-local bytes allocated by this process
    size_t device_heap() const;                             // the largest device-local heap
    double timestamp_ns() const { return ts_period_; }
    std::vector<uint64_t> timestamps(uint32_t count);
private:
    friend class Graph;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t family_ = 0, subgroup_ = 0;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkCommandBuffer batch_cmd_ = VK_NULL_HANDLE;
    VkFence batch_fence_ = VK_NULL_HANDLE;
    bool batch_pending_ = false;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_{};
    Buffer staging_;
    std::string name_;
    size_t device_bytes_ = 0;
    double ts_period_ = 1.0;
    std::vector<std::unique_ptr<Pipeline>> pipelines_;
    std::vector<Buffer> live_;  // every buffer not yet released, freed with the device
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) const;
    Buffer make(size_t bytes, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, bool map);
    void submit(VkCommandBuffer cmd, bool wait = true);
    VkCommandBuffer begin_once();
    void end_once(VkCommandBuffer cmd);
};

}  // namespace tqllm::vk
