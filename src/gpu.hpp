#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>
#include <vector>

namespace g4 {

struct GpuBuffer {
    VkDeviceAddress address = 0;
    void* mapped = nullptr;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t bytes = 0;

    float* floats() const { return static_cast<float*>(mapped); }
    uint16_t* halves() const { return static_cast<uint16_t*>(mapped); }
};

struct ShaderSizes {
    uint32_t memory_heads = 0;
    uint32_t stream_blocks = 0;
};

struct GpuProgram {
    VkPipeline pipeline = VK_NULL_HANDLE;
};

class Gpu {
public:
    Gpu() = default;
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    bool open(std::string* problem);
    void build_shaders_for(const ShaderSizes& sizes) { shader_sizes_ = sizes; }
    bool allocate(uint64_t bytes, GpuBuffer* buffer) { return allocate(bytes, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buffer); }
    bool allocate_for_cpu_reads(uint64_t bytes, GpuBuffer* buffer) {
        return allocate(bytes, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, buffer);
    }
    bool build(const uint32_t* code, size_t code_bytes, GpuProgram* program);

    bool multiplies_matrices() const { return multiplies_matrices_; }

    void start_recording();
    template <typename Work>
    void dispatch(const GpuProgram& program, const Work& work, uint32_t x, uint32_t y = 1, uint32_t z = 1) {
        static_assert(sizeof(Work) <= kMostWorkBytes);
        dispatch_bytes(program, &work, sizeof(Work), x, y, z);
    }
    void wait_for_writes();
    void mark_time();
    bool submit_recorded();
    void show_gpu_writes_to_cpu(const GpuBuffer& buffer) const;
    bool is_busy() const { return vkGetFenceStatus(device_, finished_) == VK_NOT_READY; }
    bool collect_marks();
    double seconds_between_marks(uint32_t earlier, uint32_t later) const;

private:
    static constexpr uint32_t kMostWorkBytes = 128;
    static constexpr uint32_t kMostMarks = 512;

    bool allocate(uint64_t bytes, VkMemoryPropertyFlags cpu_access, GpuBuffer* buffer);
    void dispatch_bytes(const GpuProgram& program, const void* work, uint32_t bytes, uint32_t x, uint32_t y, uint32_t z);

    struct Allocation {
        VkBuffer buffer;
        VkDeviceMemory memory;
    };

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer commands_ = VK_NULL_HANDLE;
    VkFence finished_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkQueryPool marks_ = VK_NULL_HANDLE;
    ShaderSizes shader_sizes_;
    std::vector<Allocation> allocations_;
    std::vector<VkPipeline> pipelines_;
    std::vector<uint64_t> mark_values_;
    uint32_t mark_count_ = 0;
    double seconds_per_tick_ = 0;
    bool multiplies_matrices_ = false;
};

}
