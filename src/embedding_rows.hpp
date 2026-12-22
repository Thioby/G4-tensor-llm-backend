#pragma once

#include "gguf_file.hpp"
#include "kernels.hpp"

#include <cstdint>

namespace g4 {

bool can_read_embedding_rows(const Tensor& embedding);
void expand_embedding_row(const Tensor& embedding, uint32_t row, float scale, float* output);
float dot_with_embedding_row(const Tensor& embedding, uint32_t row, const TokenPair& pair, uint32_t token);

}
