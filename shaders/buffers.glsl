#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#define LANES 16
#define BLOCK_WIDTH 32
#define VECTORS_PER_BLOCK 8
#define HEADS 8
#define HEAD_GROUPS 2
#define HEADS_PER_GROUP 4

layout(constant_id = 0) const uint MEMORY_HEADS = 2;

struct InputScale {
    float scale;
    int offset;
};

layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vectors { vec4 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Floats { float at[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer HalfVectors { f16vec4 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer Halves { float16_t at[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer PackedWeights { uvec4 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer PackedInputs { ivec4 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer InputScales { InputScale at[]; };
