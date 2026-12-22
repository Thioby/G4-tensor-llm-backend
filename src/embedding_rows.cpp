#include "embedding_rows.hpp"

namespace g4 {

namespace {

const uint8_t* start_of(const Tensor& embedding, uint32_t row) {
    return embedding.data + row * (embedding.bytes / embedding.rows());
}

}

bool can_read_embedding_rows(const Tensor& embedding) {
    return embedding.type == TensorType::Q4_0 || embedding.type == TensorType::Q6_K ||
           embedding.type == TensorType::Q8_0;
}

void expand_embedding_row(const Tensor& embedding, uint32_t row, float scale, float* output) {
    const uint32_t columns = static_cast<uint32_t>(embedding.columns());
    const uint8_t* source = start_of(embedding, row);
    if (embedding.type == TensorType::Q4_0) {
        expand_q4_row(source, columns, scale, output);
    } else if (embedding.type == TensorType::Q6_K) {
        expand_q6_row(source, columns, scale, output);
    } else {
        expand_q8_row(source, columns, scale, output);
    }
}

float dot_with_embedding_row(const Tensor& embedding, uint32_t row, const TokenPair& pair, uint32_t token) {
    const uint32_t columns = static_cast<uint32_t>(embedding.columns());
    const uint8_t* source = start_of(embedding, row);
    return embedding.type == TensorType::Q6_K ? dot_q6_row(source, columns, pair, token)
                                              : dot_q8_row(source, columns, pair, token);
}

}
