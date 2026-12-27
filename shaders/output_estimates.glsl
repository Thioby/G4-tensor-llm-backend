#include "buffers.glsl"

#define MOST_TOKENS 8
#define SLICES 4
#define LEVEL_RAISE 8

layout(constant_id = 1) const uint BLOCKS = 80;
const uint SIGN_VECTORS = BLOCKS / 4;

layout(buffer_reference, std430, buffer_reference_align = 16) buffer BitSlices { uvec4 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Integers { int at[]; };

uint slice_place(uint sign_vector, uint token, uint slice) { return (sign_vector * MOST_TOKENS + token) * SLICES + slice; }
