#include "vk_device.hpp"
#include "vk_shaders.hpp"
#include "env_flags.hpp"
#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace tqllm::vk {

void check(VkResult r, const char * what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan: ") + what + " failed (VkResult " + std::to_string(int(r)) + ")");
}

namespace {
constexpr size_t kStaging = size_t(64) << 20;
constexpr uint32_t kSetsPerPool = 1024;
constexpr uint32_t kQueries = 1024;
}

Device::Device(int index) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "tqllm";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    check(vkCreateInstance(&ici, nullptr, &instance_), "vkCreateInstance");
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    if (!n) throw std::runtime_error("Vulkan: no physical device (is the user in the render group?)");
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance_, &n, devs.data());
    index = int(tqllm::env_int("TQLLM_VK_DEVICE", index, INT_MIN, INT_MAX));
    if (index >= int(n)) throw std::runtime_error("Vulkan: device index " + std::to_string(index) + " of " + std::to_string(n));
    if (index < 0) {
        index = 0;
        for (uint32_t i = 0; i < n; ++i) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { index = int(i); break; }
        }
    }
    phys_ = devs[index];
    VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props.pNext = &sub;
    vkGetPhysicalDeviceProperties2(phys_, &props);
    name_ = props.properties.deviceName;
    subgroup_ = sub.subgroupSize;
    ts_period_ = props.properties.limits.timestampPeriod;
    if (subgroup_ != 64 && subgroup_ != 32)
        throw std::runtime_error("Vulkan: subgroup size " + std::to_string(subgroup_) + " (the shaders need 32 or 64)");
    if (!(sub.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) || !(sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT))
        throw std::runtime_error("Vulkan: device has no subgroup arithmetic in compute shaders");
    vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qf(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &qn, qf.data());
    family_ = UINT32_MAX;
    for (uint32_t i = 0; i < qn; ++i)  // prefer the universal queue: its timestamps are valid and it is the fastest path
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) { family_ = i; break; }
    if (family_ == UINT32_MAX)
        for (uint32_t i = 0; i < qn; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { family_ = i; break; }
    if (family_ == UINT32_MAX) throw std::runtime_error("Vulkan: no compute queue");

    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 have{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    have.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(phys_, &have);
    if (!f11.storageBuffer16BitAccess || !f12.storageBuffer8BitAccess || !f12.shaderInt8 || !have.features.shaderInt16)
        throw std::runtime_error("Vulkan: device lacks 8/16-bit storage or int8/int16 shader types");
    VkPhysicalDeviceVulkan12Features w12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    w12.storageBuffer8BitAccess = VK_TRUE; w12.shaderInt8 = VK_TRUE;
    VkPhysicalDeviceVulkan11Features w11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    w11.storageBuffer16BitAccess = VK_TRUE; w11.pNext = &w12;
    VkPhysicalDeviceFeatures2 want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    want.features.shaderInt16 = VK_TRUE;
    want.pNext = &w11;
    const float prio = 1.f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family_; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &want; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    check(vkCreateDevice(phys_, &dci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, family_, 0, &queue_);
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; pci.queueFamilyIndex = family_;
    check(vkCreateCommandPool(device_, &pci, nullptr, &cmd_pool_), "vkCreateCommandPool");
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    check(vkCreateFence(device_, &fci, nullptr, &fence_), "vkCreateFence");
    check(vkCreateFence(device_, &fci, nullptr, &batch_fence_), "vkCreateFence(batch)");
    VkCommandBufferAllocateInfo bcai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    bcai.commandPool = cmd_pool_; bcai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; bcai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device_, &bcai, &batch_cmd_), "vkAllocateCommandBuffers(batch)");
    VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP; qpi.queryCount = kQueries;
    check(vkCreateQueryPool(device_, &qpi, nullptr, &queries_), "vkCreateQueryPool");
    staging_ = host_buffer(kStaging);
}

Device::~Device() {
    if (!device_) { if (instance_) vkDestroyInstance(instance_, nullptr); return; }
    vkDeviceWaitIdle(device_);
    while (!live_.empty()) { Buffer b = live_.back(); release(b); }
    for (auto & p : pipelines_) {
        vkDestroyPipeline(device_, p->pipeline, nullptr);
        vkDestroyPipelineLayout(device_, p->layout, nullptr);
        vkDestroyDescriptorSetLayout(device_, p->set_layout, nullptr);
        vkDestroyShaderModule(device_, p->module, nullptr);
    }
    vkDestroyQueryPool(device_, queries_, nullptr);
    vkDestroyFence(device_, batch_fence_, nullptr);
    vkDestroyFence(device_, fence_, nullptr);
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &batch_cmd_);
    vkDestroyCommandPool(device_, cmd_pool_, nullptr);
    vkDestroyDevice(device_, nullptr);
    vkDestroyInstance(instance_, nullptr);
}

uint32_t Device::memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const {
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mem_.memoryTypes[i].propertyFlags & want) == want && !(mem_.memoryTypes[i].propertyFlags & avoid))
            return i;
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mem_.memoryTypes[i].propertyFlags & want) == want) return i;
    throw std::runtime_error("Vulkan: no memory type with the asked properties");
}

Buffer Device::make(size_t bytes, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, bool map) {
    Buffer b;
    b.bytes = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<size_t>(bytes, 16);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bci, nullptr, &b.buffer), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, b.buffer, &req);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memory_type(req.memoryTypeBits, want, avoid);
    const VkResult r = vkAllocateMemory(device_, &mai, nullptr, &b.memory);
    if (r != VK_SUCCESS) {
        vkDestroyBuffer(device_, b.buffer, nullptr);
        throw std::runtime_error("Vulkan: cannot allocate " + std::to_string(bytes >> 20) + " MiB (" +
                                 ((want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "device" : "host") + " memory, " +
                                 std::to_string(device_bytes_ >> 20) + " MiB device memory in use)");
    }
    check(vkBindBufferMemory(device_, b.buffer, b.memory, 0), "vkBindBufferMemory");
    if (map) check(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
    if (want & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) device_bytes_ += req.size;
    live_.push_back(b);
    return b;
}

Buffer Device::device_buffer(size_t bytes) {
    // device-local without host visibility: the 256 MiB BAR window stays free for host buffers that want it
    return make(bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, false);
}
Buffer Device::host_buffer(size_t bytes) {
    // host-cached where the device has it: the host reads these (results, MoE activations) and an uncached read-modify-write
    // costs a bus round trip per access
    for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
        const auto f = mem_.memoryTypes[i].propertyFlags;
        const auto want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if ((f & want) == want && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return make(bytes, want, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }
    return make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
}
Buffer Device::gtt_buffer(size_t bytes) {
    // Write-combined (non-HOST_CACHED) GTT where available: on amdgpu/RADV this clears AMDGPU_PTE_SNOOPED so GPU
    // weight reads burst directly from DRAM without snooping CPU caches over HyperTransport/PCIe.
    return make(bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
}
void Device::release(Buffer & b) {
    if (!b.buffer) return;
    for (size_t i = 0; i < live_.size(); ++i)
        if (live_[i].buffer == b.buffer) { live_.erase(live_.begin() + long(i)); break; }
    if (b.mapped) vkUnmapMemory(device_, b.memory);
    vkDestroyBuffer(device_, b.buffer, nullptr);
    vkFreeMemory(device_, b.memory, nullptr);
    b = Buffer{};
}

VkCommandBuffer Device::begin_once() {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = cmd_pool_; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device_, &cai, &cmd), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &bi), "vkBeginCommandBuffer");
    return cmd;
}
void Device::end_once(VkCommandBuffer cmd) {
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    submit(cmd);
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
}
void Device::submit(VkCommandBuffer cmd, bool wait) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    if (!wait) { check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit"); return; }
    check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
    check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    check(vkResetFences(device_, 1, &fence_), "vkResetFences");
}

void Device::upload(const Buffer & dst, size_t offset, const void * src, size_t bytes) {
    if (offset + bytes > dst.bytes) throw std::out_of_range("Vulkan upload past the buffer");
    if (dst.mapped) { std::memcpy(static_cast<char *>(dst.mapped) + offset, src, bytes); return; }
    if (batch_pending_) {
        check(vkWaitForFences(device_, 1, &batch_fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences(batch)");
        check(vkResetFences(device_, 1, &batch_fence_), "vkResetFences(batch)");
        batch_pending_ = false;
    }
    const char * p = static_cast<const char *>(src);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(kStaging, bytes - done);
        std::memcpy(staging_.mapped, p + done, n);
        VkCommandBuffer cmd = begin_once();
        VkBufferCopy c{0, offset + done, n};
        vkCmdCopyBuffer(cmd, staging_.buffer, dst.buffer, 1, &c);
        end_once(cmd);
        done += n;
    }
}
void Device::upload_batch(const Buffer & dst, const std::vector<CopyOp> & ops, bool wait) {
    if (ops.empty()) return;
    if (dst.mapped) {
        for (const auto & op : ops) {
            if (op.dst_offset + op.bytes > dst.bytes) throw std::out_of_range("Vulkan upload_batch past the buffer");
            std::memcpy(static_cast<char *>(dst.mapped) + op.dst_offset, op.src, op.bytes);
        }
        return;
    }
    if (batch_pending_) {
        check(vkWaitForFences(device_, 1, &batch_fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences(batch)");
        check(vkResetFences(device_, 1, &batch_fence_), "vkResetFences(batch)");
        batch_pending_ = false;
    }
    for (const auto & op : ops) {
        if (op.dst_offset + op.bytes > dst.bytes) throw std::out_of_range("Vulkan upload_batch past the buffer");
    }
    std::vector<VkBufferCopy> regions;
    regions.reserve(ops.size());
    size_t pos = 0;
    char * st = static_cast<char *>(staging_.mapped);
    auto flush = [&](bool sync) {
        if (regions.empty()) return;
        check(vkResetCommandBuffer(batch_cmd_, 0), "vkResetCommandBuffer(batch)");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(batch_cmd_, &bi), "vkBeginCommandBuffer(batch)");
        vkCmdCopyBuffer(batch_cmd_, staging_.buffer, dst.buffer, uint32_t(regions.size()), regions.data());
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(batch_cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(batch_cmd_), "vkEndCommandBuffer(batch)");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1; si.pCommandBuffers = &batch_cmd_;
        check(vkQueueSubmit(queue_, 1, &si, batch_fence_), "vkQueueSubmit(batch)");
        batch_pending_ = true;
        if (sync) {
            check(vkWaitForFences(device_, 1, &batch_fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences(batch)");
            check(vkResetFences(device_, 1, &batch_fence_), "vkResetFences(batch)");
            batch_pending_ = false;
        }
        regions.clear();
        pos = 0;
    };
    for (const auto & op : ops) {
        if (!op.bytes) continue;
        if (op.bytes > kStaging) {
            flush(true);
            upload(dst, op.dst_offset, op.src, op.bytes);
            continue;
        }
        if (pos + op.bytes > kStaging) flush(true);
        std::memcpy(st + pos, op.src, op.bytes);
        regions.push_back(VkBufferCopy{pos, op.dst_offset, op.bytes});
        pos += op.bytes;
    }
    flush(wait);
}
void Device::download(const Buffer & src, size_t offset, void * dst, size_t bytes) {
    if (offset + bytes > src.bytes) throw std::out_of_range("Vulkan download past the buffer");
    if (src.mapped) { std::memcpy(dst, static_cast<const char *>(src.mapped) + offset, bytes); return; }
    if (batch_pending_) {
        check(vkWaitForFences(device_, 1, &batch_fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences(batch)");
        check(vkResetFences(device_, 1, &batch_fence_), "vkResetFences(batch)");
        batch_pending_ = false;
    }
    char * p = static_cast<char *>(dst);
    for (size_t done = 0; done < bytes;) {
        const size_t n = std::min(kStaging, bytes - done);
        VkCommandBuffer cmd = begin_once();
        VkBufferCopy c{offset + done, 0, n};
        vkCmdCopyBuffer(cmd, src.buffer, staging_.buffer, 1, &c);
        end_once(cmd);
        std::memcpy(p + done, staging_.mapped, n);
        done += n;
    }
}
void Device::fill_zero(const Buffer & dst) {
    if (dst.mapped) { std::memset(dst.mapped, 0, dst.bytes); return; }
    VkCommandBuffer cmd = begin_once();
    vkCmdFillBuffer(cmd, dst.buffer, 0, VK_WHOLE_SIZE, 0);
    end_once(cmd);
}

const Pipeline & Device::pipeline(const std::string & name) {
    for (auto & p : pipelines_) if (p->name == name) return *p;
    const ShaderInfo * s = find_shader(name);
    if (!s) throw std::invalid_argument("Vulkan: no built-in shader " + name);
    auto p = std::make_unique<Pipeline>();
    p->name = name; p->buffers = s->buffers; p->push_bytes = s->push_bytes;
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = s->words * 4; smi.pCode = s->code;
    check(vkCreateShaderModule(device_, &smi, nullptr, &p->module), "vkCreateShaderModule");
    std::vector<VkDescriptorSetLayoutBinding> bind(s->buffers);
    for (int i = 0; i < s->buffers; ++i)
        bind[i] = {uint32_t(i), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = uint32_t(bind.size()); dli.pBindings = bind.data();
    check(vkCreateDescriptorSetLayout(device_, &dli, nullptr, &p->set_layout), "vkCreateDescriptorSetLayout");
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, s->push_bytes};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1; pli.pSetLayouts = &p->set_layout;
    pli.pushConstantRangeCount = s->push_bytes ? 1 : 0; pli.pPushConstantRanges = &pr;
    check(vkCreatePipelineLayout(device_, &pli, nullptr, &p->layout), "vkCreatePipelineLayout");
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, p->module, "main", nullptr};
    cpi.layout = p->layout;
    check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpi, nullptr, &p->pipeline), "vkCreateComputePipelines");
    pipelines_.push_back(std::move(p));
    return *pipelines_.back();
}

size_t Device::device_heap() const {
    size_t best = 0;
    for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i)
        if (mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) best = std::max<size_t>(best, mem_.memoryHeaps[i].size);
    return best;
}
std::vector<uint64_t> Device::timestamps(uint32_t count) {
    std::vector<uint64_t> t(count);
    check(vkGetQueryPoolResults(device_, queries_, 0, count, count * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
          "vkGetQueryPoolResults");
    return t;
}

Graph::Graph(Device & d) : d_(d) {
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = d_.cmd_pool_; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(d_.device_, &cai, &cmd_), "vkAllocateCommandBuffers");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd_, &bi), "vkBeginCommandBuffer");
    vkCmdResetQueryPool(cmd_, d_.queries_, 0, kQueries);
}
Graph::~Graph() {
    if (fence_) { if (pending_) vkWaitForFences(d_.device_, 1, &fence_, VK_TRUE, UINT64_MAX); vkDestroyFence(d_.device_, fence_, nullptr); }
    for (auto p : pools_) vkDestroyDescriptorPool(d_.device_, p, nullptr);
    vkFreeCommandBuffers(d_.device_, d_.cmd_pool_, 1, &cmd_);
}
VkDescriptorSet Graph::allocate(const Pipeline & p) {
    if (!pool_left_) {
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kSetsPerPool * 8};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = kSetsPerPool; dpi.poolSizeCount = 1; dpi.pPoolSizes = &size;
        check(vkCreateDescriptorPool(d_.device_, &dpi, nullptr, &pool_), "vkCreateDescriptorPool");
        pools_.push_back(pool_);
        pool_left_ = kSetsPerPool;
    }
    if (p.buffers > 8) throw std::logic_error("Vulkan: more than 8 buffers in one dispatch");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_; ai.descriptorSetCount = 1; ai.pSetLayouts = &p.set_layout;
    VkDescriptorSet set;
    check(vkAllocateDescriptorSets(d_.device_, &ai, &set), "vkAllocateDescriptorSets");
    --pool_left_;
    return set;
}
void Graph::dispatch(const Pipeline & p, const std::vector<Arg> & args, const void * push, uint32_t push_bytes, uint32_t gx,
                     uint32_t gy, uint32_t gz) {
    if (!open_) throw std::logic_error("Vulkan graph already finished");
    if (int(args.size()) != p.buffers) throw std::invalid_argument("Vulkan: " + p.name + " takes " + std::to_string(p.buffers) + " buffers");
    if (push_bytes != p.push_bytes) throw std::invalid_argument("Vulkan: " + p.name + " push constant size");
    if (!gx || !gy || !gz) return;
    if (dirty_) barrier();
    VkDescriptorSet set = allocate(p);
    std::vector<VkDescriptorBufferInfo> info(args.size());
    std::vector<VkWriteDescriptorSet> w(args.size());
    for (size_t i = 0; i < args.size(); ++i) {
        const auto & a = args[i];
        if (!a.b->buffer) throw std::invalid_argument("Vulkan: " + p.name + " buffer " + std::to_string(i) + " not allocated");
        info[i] = {a.b->buffer, a.offset, a.bytes ? a.bytes : VK_WHOLE_SIZE};
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, uint32_t(i), 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info[i], nullptr};
    }
    vkUpdateDescriptorSets(d_.device_, uint32_t(w.size()), w.data(), 0, nullptr);
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    if (push_bytes) vkCmdPushConstants(cmd_, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
    vkCmdDispatch(cmd_, gx, gy, gz);
    ++dispatches_;
    dirty_ = true;
    if (profile_ && stamps_.size() + 1 < kQueries) {
        barrier();
        stamps_.push_back(p.name);
        timestamp(uint32_t(stamps_.size()));
    }
}
void Graph::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    dirty_ = false;
}
void Graph::copy(const Buffer & src, size_t so, const Buffer & dst, size_t dst_off, size_t bytes) {
    if (dirty_) barrier();
    VkBufferCopy c{so, dst_off, bytes};
    vkCmdCopyBuffer(cmd_, src.buffer, dst.buffer, 1, &c);
    dirty_ = true;
}
void Graph::timestamp(uint32_t index) {
    if (index >= kQueries) throw std::out_of_range("Vulkan timestamp index");
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d_.queries_, index);
}
void Graph::finish() {
    if (!open_) return;
    if (dirty_) barrier();
    check(vkEndCommandBuffer(cmd_), "vkEndCommandBuffer");
    open_ = false;
}
void Graph::run() {
    finish();
    d_.submit(cmd_);
}
void Graph::submit() {
    finish();
    d_.submit(cmd_, false);
}
void Graph::submit_fenced() {
    finish();
    if (!fence_) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(d_.device_, &fci, nullptr, &fence_), "vkCreateFence");
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd_;
    check(vkQueueSubmit(d_.queue_, 1, &si, fence_), "vkQueueSubmit");
    pending_ = true;
}
void Graph::wait() {
    if (!pending_) return;
    check(vkWaitForFences(d_.device_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    check(vkResetFences(d_.device_, 1, &fence_), "vkResetFences");
    pending_ = false;
}

}  // namespace tqllm::vk
