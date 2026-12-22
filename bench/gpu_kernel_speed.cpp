#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kColumns = 2560;
constexpr uint32_t kRows = 10240;
constexpr uint32_t kLanes = 16;
constexpr uint32_t kBlockWidth = 32;
constexpr uint32_t kBlocksPerRow = kColumns / kBlockWidth;
constexpr uint32_t kBlocks = kRows * kBlocksPerRow;
constexpr uint32_t kPackedBlockBytes = 16;
constexpr uint32_t kBufferCount = 5;
constexpr double kMatrixGigabytes = kBlocks * 18.0 / 1e9;

struct MatrixPlace {
    uint32_t first_block;
    uint32_t blocks_per_row;
    uint32_t row_count;
};

struct InputScale {
    float scale;
    int32_t offset;
};

void require(VkResult result, const char* step) {
    if (result == VK_SUCCESS) return;
    std::fprintf(stderr, "%s failed with %d\n", step, result);
    std::exit(1);
}

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize bytes = 0;
};

class Gpu {
public:
    Gpu() {
        VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        application.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instance_info.pApplicationInfo = &application;
        VkInstance instance;
        require(vkCreateInstance(&instance_info, nullptr, &instance), "vkCreateInstance");
        uint32_t count = 1;
        vkEnumeratePhysicalDevices(instance, &count, &physical_);
        if (count == 0) std::exit(1);

        VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        features13.shaderIntegerDotProduct = VK_TRUE;
        features13.subgroupSizeControl = VK_TRUE;
        features13.computeFullSubgroups = VK_TRUE;
        VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        features12.pNext = &features13;
        features12.shaderFloat16 = VK_TRUE;
        features12.shaderInt8 = VK_TRUE;
        VkPhysicalDeviceVulkan11Features features11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        features11.pNext = &features12;
        features11.storageBuffer16BitAccess = VK_TRUE;
        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.pNext = &features11;
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        require(vkCreateDevice(physical_, &device_info, nullptr, &device_), "vkCreateDevice");
        vkGetDeviceQueue(device_, 0, 0, &queue_);

        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        require(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo commands_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        commands_info.commandPool = command_pool_;
        commands_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commands_info.commandBufferCount = 1;
        require(vkAllocateCommandBuffers(device_, &commands_info, &commands_), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        require(vkCreateFence(device_, &fence_info, nullptr, &finished_), "vkCreateFence");

        VkDescriptorSetLayoutBinding bindings[kBufferCount]{};
        for (uint32_t index = 0; index < kBufferCount; ++index) {
            bindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_info.bindingCount = kBufferCount;
        set_info.pBindings = bindings;
        require(vkCreateDescriptorSetLayout(device_, &set_info, nullptr, &set_layout_), "set layout");
        const VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MatrixPlace)};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout_;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &constants;
        require(vkCreatePipelineLayout(device_, &layout_info, nullptr, &layout_), "pipeline layout");
        const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kBufferCount};
        VkDescriptorPoolCreateInfo descriptors_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        descriptors_info.maxSets = 1;
        descriptors_info.poolSizeCount = 1;
        descriptors_info.pPoolSizes = &pool_size;
        VkDescriptorPool descriptor_pool;
        require(vkCreateDescriptorPool(device_, &descriptors_info, nullptr, &descriptor_pool), "descriptor pool");
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = descriptor_pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &set_layout_;
        require(vkAllocateDescriptorSets(device_, &allocate, &buffers_set_), "descriptor set");
    }

    Buffer allocate(VkDeviceSize bytes, uint32_t binding) {
        Buffer buffer;
        buffer.bytes = bytes;
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = bytes;
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        require(vkCreateBuffer(device_, &buffer_info, nullptr, &buffer.handle), "vkCreateBuffer");
        VkMemoryRequirements needs;
        vkGetBufferMemoryRequirements(device_, buffer.handle, &needs);
        VkPhysicalDeviceMemoryProperties memory;
        vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
        const VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t type = 0;
        while (!(needs.memoryTypeBits >> type & 1) || (memory.memoryTypes[type].propertyFlags & wanted) != wanted) ++type;
        VkMemoryAllocateInfo allocate_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate_info.allocationSize = needs.size;
        allocate_info.memoryTypeIndex = type;
        VkDeviceMemory backing;
        require(vkAllocateMemory(device_, &allocate_info, nullptr, &backing), "vkAllocateMemory");
        require(vkBindBufferMemory(device_, buffer.handle, backing, 0), "vkBindBufferMemory");
        require(vkMapMemory(device_, backing, 0, VK_WHOLE_SIZE, 0, &buffer.mapped), "vkMapMemory");
        const VkDescriptorBufferInfo whole{buffer.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = buffers_set_;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &whole;
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
        return buffer;
    }

    bool use_shader(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        const std::vector<char> code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (code.empty()) return false;
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = code.size();
        module_info.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule shader;
        require(vkCreateShaderModule(device_, &module_info, nullptr, &shader), "vkCreateShaderModule");
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = shader;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = layout_;
        require(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline_), "pipeline");
        vkDestroyShaderModule(device_, shader, nullptr);
        return true;
    }

    void record(uint32_t matrix_count, uint32_t rows_per_invocation, uint32_t dispatches_per_barrier) {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        require(vkBeginCommandBuffer(commands_, &begin), "vkBeginCommandBuffer");
        vkCmdBindPipeline(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vkCmdBindDescriptorSets(commands_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &buffers_set_, 0, nullptr);
        for (uint32_t matrix = 0; matrix < matrix_count; ++matrix) {
            const MatrixPlace place{matrix * kBlocks, kBlocksPerRow, kRows};
            vkCmdPushConstants(commands_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(place), &place);
            vkCmdDispatch(commands_, kRows / rows_per_invocation / (kLanes * 4), 1, 1);
            if ((matrix + 1) % dispatches_per_barrier) continue;
            VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(commands_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &barrier, 0, nullptr, 0, nullptr);
        }
        require(vkEndCommandBuffer(commands_), "vkEndCommandBuffer");
    }

    void run() {
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commands_;
        require(vkQueueSubmit(queue_, 1, &submit, finished_), "vkQueueSubmit");
        require(vkWaitForFences(device_, 1, &finished_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        vkResetFences(device_, 1, &finished_);
    }

private:
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer commands_ = VK_NULL_HANDLE;
    VkFence finished_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorSet buffers_set_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void fill_inputs(const Buffer& inputs, const Buffer& scales, uint32_t token_count) {
    int8_t* values = static_cast<int8_t*>(inputs.mapped);
    InputScale* input_scales = static_cast<InputScale*>(scales.mapped);
    for (uint32_t block = 0; block < kBlocksPerRow; ++block) {
        for (uint32_t token = 0; token < token_count; ++token) {
            const uint32_t place = block * token_count + token;
            int32_t sum = 0;
            for (uint32_t index = 0; index < kBlockWidth; ++index) {
                const int8_t value = static_cast<int8_t>((block * 7 + index * 13 + token * 31) % 251 - 125);
                values[place * kBlockWidth + index] = value;
                sum += value;
            }
            input_scales[place] = {0.01f * static_cast<float>(1 + (block + token) % 5), -8 * sum};
        }
    }
}

double largest_error(const Buffer* buffers, uint32_t rows_per_invocation, uint32_t token_count) {
    const uint8_t* weights = static_cast<const uint8_t*>(buffers[0].mapped);
    const __fp16* weight_scales = static_cast<const __fp16*>(buffers[1].mapped);
    const int8_t* inputs = static_cast<const int8_t*>(buffers[2].mapped);
    const InputScale* input_scales = static_cast<const InputScale*>(buffers[3].mapped);
    const float* outputs = static_cast<const float*>(buffers[4].mapped);
    double largest = 0;
    for (uint32_t token = 0; token < token_count; ++token) {
        for (uint32_t row = 0; row < kRows; row += 97) {
            const uint32_t invocation = row / rows_per_invocation;
            const uint32_t lane = invocation % kLanes;
            const uint32_t first = (invocation - lane) * rows_per_invocation * kBlocksPerRow + lane;
            double expected = 0;
            double magnitude = 0;
            for (uint32_t block = 0; block < kBlocksPerRow; ++block) {
                const uint32_t place = first + (block * rows_per_invocation + row % rows_per_invocation) * kLanes;
                const uint32_t input = block * token_count + token;
                int32_t sum = 0;
                for (uint32_t index = 0; index < 16; ++index) {
                    const uint8_t packed = weights[place * kPackedBlockBytes + index];
                    sum += ((packed & 15) - 8) * inputs[input * kBlockWidth + index];
                    sum += ((packed >> 4) - 8) * inputs[input * kBlockWidth + 16 + index];
                }
                const double term = static_cast<double>(sum) * static_cast<float>(weight_scales[place]) * input_scales[input].scale;
                expected += term;
                magnitude += std::fabs(term);
            }
            largest = std::max(largest, std::fabs(outputs[token * kRows + row] - expected) / magnitude);
        }
    }
    return largest;
}

}

int main(int argc, char** argv) {
    const std::string shader_directory = argc > 1 ? argv[1] : "shaders";
    const uint32_t matrix_count = argc > 2 ? std::atoi(argv[2]) : 36;
    const double seconds = argc > 3 ? std::atof(argv[3]) : 1.0;
    const uint32_t only_rows = argc > 4 ? std::atoi(argv[4]) : 0;
    const uint32_t only_tokens = argc > 5 ? std::atoi(argv[5]) : 0;
    const double report_every = argc > 6 ? std::atof(argv[6]) : seconds;
    constexpr uint32_t kMostTokens = 16;

    Gpu gpu;
    const VkDeviceSize all_blocks = static_cast<VkDeviceSize>(matrix_count) * kBlocks;
    Buffer buffers[kBufferCount];
    buffers[0] = gpu.allocate(all_blocks * kPackedBlockBytes, 0);
    buffers[1] = gpu.allocate(all_blocks * sizeof(__fp16), 1);
    buffers[2] = gpu.allocate(kBlocksPerRow * kBlockWidth * kMostTokens, 2);
    buffers[3] = gpu.allocate(kBlocksPerRow * sizeof(InputScale) * kMostTokens, 3);
    buffers[4] = gpu.allocate(kRows * sizeof(float) * kMostTokens, 4);
    uint32_t* weight_words = static_cast<uint32_t*>(buffers[0].mapped);
    uint32_t state = 777;
    for (VkDeviceSize index = 0; index < buffers[0].bytes / 4; ++index) {
        state = state * 1664525u + 1013904223u;
        weight_words[index] = state ^ state >> 16;
    }
    __fp16* weight_scales = static_cast<__fp16*>(buffers[1].mapped);
    for (VkDeviceSize index = 0; index < all_blocks; ++index) {
        weight_scales[index] = 0.001f * static_cast<float>(1 + index % 97);
    }

    for (uint32_t tokens : {1u, 2u, 4u, 8u, 16u}) {
        for (uint32_t rows : {1u, 2u, 4u, 8u}) {
            if ((only_rows && rows != only_rows) || (only_tokens && tokens != only_tokens)) continue;
            const std::string name = "q4_r" + std::to_string(rows) + "_t" + std::to_string(tokens);
            if (!gpu.use_shader(shader_directory + "/" + name + ".spv")) continue;
            fill_inputs(buffers[2], buffers[3], tokens);
            gpu.record(1, rows, 1);
            gpu.run();
            const double error = largest_error(buffers, rows, tokens);
            gpu.record(matrix_count, rows, 1);
            gpu.run();
            const auto started = Clock::now();
            while (seconds_since(started) < seconds) {
                const auto window = Clock::now();
                uint32_t passes = 0;
                while (seconds_since(window) < report_every) {
                    gpu.run();
                    ++passes;
                }
                std::printf("{\"rows\":%u,\"tokens\":%u,\"at_s\":%.0f,\"gb_per_s\":%.2f,\"error\":%.1e}\n", rows, tokens,
                            seconds_since(started), passes * matrix_count * kMatrixGigabytes / seconds_since(window), error);
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
