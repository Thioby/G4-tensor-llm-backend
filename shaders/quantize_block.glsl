int packed_bytes(ivec4 values) {
    return (values.x & 255) | (values.y & 255) << 8 | (values.z & 255) << 16 | values.w << 24;
}

#ifdef FOR_PROMPT
#define QuantizedScales Floats
void store_scale(QuantizedScales input_scales, uint place, float scale, int sum) {
    const uint token = place % 16;
    input_scales.at[place - token + token % 4 * 4 + token / 4] = scale;
}
#else
#define QuantizedScales InputScales
void store_scale(QuantizedScales input_scales, uint place, float scale, int sum) {
    input_scales.at[place].scale = scale;
    input_scales.at[place].offset = -8 * sum;
}
#endif

void store_quantized_block(PackedInputs inputs, QuantizedScales input_scales, uint place, vec4 values[VECTORS_PER_BLOCK]) {
    vec4 largest = vec4(0);
    [[unroll]] for (uint index = 0; index < VECTORS_PER_BLOCK; ++index) largest = max(largest, abs(values[index]));
    const float step_size = max(max(largest.x, largest.y), max(largest.z, largest.w)) / 127.0;
    const float inverse_step = step_size != 0.0 ? 1.0 / step_size : 0.0;
    ivec4 front;
    ivec4 back;
    ivec4 sums = ivec4(0);
    [[unroll]] for (uint index = 0; index < 4; ++index) {
        const ivec4 early = ivec4(roundEven(values[index] * inverse_step));
        const ivec4 late = ivec4(roundEven(values[index + 4] * inverse_step));
        sums += early + late;
        front[index] = packed_bytes(early);
        back[index] = packed_bytes(late);
    }
    inputs.at[place * 2] = front;
    inputs.at[place * 2 + 1] = back;
    store_scale(input_scales, place, step_size, sums.x + sums.y + sums.z + sums.w);
}
