#pragma once

#include <cstdint>
#include <cstddef>

namespace p10a {

constexpr uint32_t P10A_MAGIC = 0x41303150; // "P10A" little-endian
constexpr uint32_t P10A_VERSION = 1;
constexpr size_t   P10A_PAGE_ALIGN = 16384; // Android 15+ 16 KB page size
constexpr size_t   P10A_CACHE_LINE = 64;    // Cortex-X4 / A720 L1/L2 cache line

enum class DType : uint32_t {
    FP32      = 0,
    FP16      = 1,
    Q4_0      = 2, // 32 weights/block: 2B fp16 scale + 16B packed 4-bit (18B/32w = 4.5 bpw)
    Q2_LUT    = 3, // T-MAC style 2-bit bit-plane packed (4 weights -> 2x4-bit planes)
    INT8      = 4, // Symmetric per-block INT8 (used for activations & KV cache)
};

struct alignas(8) ModelConfig {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    float    rms_norm_eps;
    float    rope_theta;
    uint32_t weight_dtype;      // Default linear layer DType
    uint32_t reserved[5];
};
static_assert(sizeof(ModelConfig) == 64, "ModelConfig must be 64 bytes");

struct alignas(8) FileHeader {
    uint32_t    magic;
    uint32_t    version;
    uint32_t    tensor_count;
    uint32_t    flags;
    uint64_t    tensor_table_offset; // Always P10A_PAGE_ALIGN (16384)
    uint64_t    data_offset;         // 16 KB aligned start of weight blobs
    ModelConfig config;
};
static_assert(sizeof(FileHeader) == 96, "FileHeader must be 96 bytes");

struct alignas(8) TensorDesc {
    uint64_t name_hash;     // FNV-1a 64-bit hash of canonical tensor name
    uint32_t dtype;         // DType
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_offset;   // Byte offset from start of file (16 KB aligned)
    uint64_t data_size;     // Payload size in bytes
};
static_assert(sizeof(TensorDesc) == 48, "TensorDesc must be 48 bytes");

// Block format for Q4_0 (32 weights = 18 bytes)
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t scale_fp16;    // IEEE 754 binary16 scale
    uint8_t  qs[16];        // 32 4-bit unsigned values (q - 8)
};
#pragma pack(pop)
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

// Block format for Q2_LUT (32 weights = 10 bytes = 2.5 bpw incl. fp16 scale)
// Bit-plane layout: lo_plane[4] holds bit 0 of 32 weights, hi_plane[4] holds bit 1.
// Value mapping: 2-bit code c in {0,1,2,3} -> mapped weight w = (2*c - 3) in {-3, -1, +1, +3}
#pragma pack(push, 1)
struct BlockQ2_LUT {
    uint16_t scale_fp16;    // IEEE 754 binary16 scale
    uint8_t  lo_plane[4];   // 32 bits (bit 0 of 32 weights, 4 weights per nibble)
    uint8_t  hi_plane[4];   // 32 bits (bit 1 of 32 weights, 4 weights per nibble)
};
#pragma pack(pop)
static_assert(sizeof(BlockQ2_LUT) == 10, "BlockQ2_LUT must be 10 bytes");

constexpr uint64_t fnv1a_64(const char* str) {
    uint64_t hash = 14695981039346656037ULL;
    while (*str) {
        hash ^= static_cast<uint8_t>(*str++);
        hash *= 1099511628211ULL;
    }
    return hash;
}

constexpr size_t align_up(size_t val, size_t alignment) {
    return (val + alignment - 1) & ~(alignment - 1);
}

} // namespace p10a
