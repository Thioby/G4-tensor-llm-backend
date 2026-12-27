#include "gpu.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace g4 {

namespace {

bool succeeded(VkResult result, const char* step, std::string* problem) {
    if (result == VK_SUCCESS) return true;
    *problem = std::string(step) + " failed with " + std::to_string(result);
    return false;
}

bool offers_cooperative_matrices(VkPhysicalDevice device) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data());
    return std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties& extension) {
        return std::strcmp(extension.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0;
    });
}

}

Gpu::~Gpu() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        for (VkPipeline pipeline : pipelines_) vkDestroyPipeline(device_, pipeline, nullptr);
        for (const Allocation& allocation : allocations_) {
            vkDestroyBuffer(device_, allocation.buffer, nullptr);
            vkFreeMemory(device_, allocation.memory, nullptr);
        }
        vkDestroyQueryPool(device_, marks_, nullptr);
        vkDestroyPipelineLayout(device_, layout_, nullptr);
        vkDestroyFence(device_, finished_, nullptr);
        vkDestroyCommandPool(device_, command_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

bool Gpu::open(std::string* problem) {
    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    if (!succeeded(vkCreateInstance(&instance_info, nullptr, &instance_), "vkCreateInstance", problem)) return false;
    uint32_t count = 1;
    vkEnumeratePhysicalDevices(instance_, &count, &physical_);
    if (count == 0) {
        *problem = "no Vulkan device";
        return false;
    }
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(physical_, &properties);
    seconds_per_tick_ = properties.limits.timestampPeriod * 1e-9;

    VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    features13.shaderIntegerDotProduct = VK_TRUE;
    features13.subgroupSizeControl = VK_TRUE;
    features13.computeFullSubgroups = VK_TRUE;
    VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    features12.pNext = &features13;
    features12.shaderFloat16 = VK_TRUE;
    features12.shaderInt8 = VK_TRUE;
    features12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceVulkan11Features features11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    features11.pNext = &features12;
    features11.storageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &features11;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    const char* matrix_extension = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    multiplies_matrices_ = offers_cooperative_matrices(physical_);
    if (multiplies_matrices_) {
        matrix_features.cooperativeMatrix = VK_TRUE;
        features12.vulkanMemoryModel = VK_TRUE;
        features12.storageBuffer8BitAccess = VK_TRUE;
        features13.pNext = &matrix_features;
    }
    features.features.shaderInt16 = VK_TRUE;
    features.features.shaderInt64 = VK_TRUE;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &features;
    device_info.enabledExtensionCount = multiplies_matrices_ ? 1 : 0;
    device_info.ppEnabledExtensionNames = &matrix_extension;
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (!succeeded(vkCreateDevice(physical_, &device_info, nullptr, &device_), "vkCreateDevice", problem)) return false;
    vkGetDeviceQueue(device_, 0, 0, &queue_);

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (!succeeded(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_), "command pool", problem)) return false;
    VkCommandBufferAllocateInfo commands_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    commands_info.commandPool = command_pool_;
    commands_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commands_info.commandBufferCount = 1;
    if (!succeeded(vkAllocateCommandBuffers(device_, &commands_info, &commands_), "command buffer", problem)) return false;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (!succeeded(vkCreateFence(device_, &fence_info, nullptr, &finished_), "fence", problem)) return false;
    VkQueryPoolCreateInfo marks_info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    marks_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    marks_info.queryCount = kMostMarks;
    if (!succeeded(vkCreateQueryPool(device_, &marks_info, nullptr, &marks_), "query pool", problem)) return false;

    const VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0, kMostWorkBytes};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &constants;
    return succeeded(vkCreatePipelineLayout(device_, &layout_info, nullptr, &layout_), "pipeline layout", problem);
}

bool Gpu::allocate(uint64_t bytes, VkMemoryPropertyFlags cpu_access, GpuBuffer* buffer) {
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = bytes;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    Allocation allocation{};
    if (vkCreateBuffer(device_, &buffer_info, nullptr, &allocation.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements needs;
    vkGetBufferMemoryRequirements(device_, allocation.buffer, &needs);
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
    const VkMemoryPropertyFlags wanted =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | cpu_access;
    uint32_t type = 0;
    while (type < memory.memoryTypeCount && (!(needs.memoryTypeBits >> type & 1) ||
                                             (memory.memoryTypes[type].propertyFlags & wanted) != wanted)) {
        ++type;
    }
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate_info.pNext = &flags;
    allocate_info.allocationSize = needs.size;
    allocate_info.memoryTypeIndex = type;
    if (type == memory.memoryTypeCount ||
        vkAllocateMemory(device_, &allocate_info, nullptr, &allocation.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, allocation.buffer, nullptr);
        return false;
    }
    allocations_.push_back(allocation);
    if (vkBindBufferMemory(device_, allocation.buffer, allocation.memory, 0) != VK_SUCCESS ||
        vkMapMemory(device_, allocation.memory, 0, VK_WHOLE_SIZE, 0, &buffer->mapped) != VK_SUCCESS) {
        return false;
    }
    VkBufferDeviceAddressInfo address_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address_info.buffer = allocation.buffer;
    buffer->address = vkGetBufferDeviceAddress(device_, &address_info);
    buffer->bytes = bytes;
    buffer->memory = allocation.memory;
    return true;
}

bool Gpu::build(const uint32_t* code, size_t code_bytes, GpuProgram* program) {
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = code_bytes;
    module_info.pCode = code;
    VkShaderModule shader;
    if (vkCreateShaderModule(device_, &module_info, nullptr, &shader) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = shader;
    pipeline_info.stage.pName = "main";
    const VkSpecializationMapEntry places[] = {
        {0, offsetof(ShaderSizes, memory_heads), sizeof(uint32_t)},
        {1, offsetof(ShaderSizes, stream_blocks), sizeof(uint32_t)},
    };
    const VkSpecializationInfo constants{2, places, sizeof(shader_sizes_), &shader_sizes_};
    pipeline_info.stage.pSpecializationInfo = &constants;
    pipeline_info.layout = layout_;
    const VkResult result =
        vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &program->pipeline);
    vkDestroyShaderModule(device_, shader, nullptr);
    if (result != VK_SUCCESS) return false;
    pipelines_.push_back(program->pipeline);
    return true;
}

void Gpu::start_recording() {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(commands_, &begin);
    vkCmdResetQueryPool(commands_, marks_, 0, kMostMarks);
    mark_count_ = 0;
}

void Gpu::dispatch_bytes(const GpuProgram& program, const void* work, uint32_t bytes, uint32_t x, uint32_t y,
                         uint32_t z) {
    vkCmdBindPipeline(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, program.pipeline);
    vkCmdPushConstants(commands_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, work);
    vkCmdDispatch(commands_, x, y, z);
}

void Gpu::wait_for_writes() {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &barrier, 0, nullptr, 0, nullptr);
}

void Gpu::show_gpu_writes_to_cpu(const GpuBuffer& buffer) const {
    VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
    range.memory = buffer.memory;
    range.size = VK_WHOLE_SIZE;
    vkInvalidateMappedMemoryRanges(device_, 1, &range);
}

void Gpu::mark_time() {
    if (mark_count_ < kMostMarks) {
        vkCmdWriteTimestamp(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, marks_, mark_count_++);
    }
}

bool Gpu::submit_recorded() {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0,
                         nullptr, 0, nullptr);
    if (vkEndCommandBuffer(commands_) != VK_SUCCESS) return false;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &commands_;
    return vkQueueSubmit(queue_, 1, &submit, finished_) == VK_SUCCESS;
}

bool Gpu::collect_marks() {
    if (vkWaitForFences(device_, 1, &finished_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    vkResetFences(device_, 1, &finished_);
    mark_values_.resize(mark_count_);
    if (mark_count_ == 0) return true;
    return vkGetQueryPoolResults(device_, marks_, 0, mark_count_, mark_count_ * sizeof(uint64_t), mark_values_.data(),
                                 sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS;
}

double Gpu::seconds_between_marks(uint32_t earlier, uint32_t later) const {
    return static_cast<double>(mark_values_[later] - mark_values_[earlier]) * seconds_per_tick_;
}

}
