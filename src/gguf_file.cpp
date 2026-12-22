#include "gguf_file.hpp"

#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g4 {

namespace {

enum ValueType : uint32_t {
    kUint8 = 0,
    kInt8 = 1,
    kUint16 = 2,
    kInt16 = 3,
    kUint32 = 4,
    kInt32 = 5,
    kFloat32 = 6,
    kBool = 7,
    kString = 8,
    kArray = 9,
    kUint64 = 10,
    kInt64 = 11,
    kFloat64 = 12,
};

constexpr size_t kLongestArrayKept = 1024;

class Cursor {
public:
    Cursor(const uint8_t* start, uint64_t size) : start_(start), size_(size) {}

    template <typename Value>
    Value read() {
        Value value{};
        if (offset_ + sizeof(Value) <= size_) std::memcpy(&value, start_ + offset_, sizeof(Value));
        offset_ += sizeof(Value);
        return value;
    }

    std::string_view read_text() {
        const uint64_t length = read<uint64_t>();
        const uint64_t begin = offset_;
        offset_ += length;
        if (offset_ > size_) return {};
        return {reinterpret_cast<const char*>(start_ + begin), length};
    }

    double read_number(uint32_t type) {
        switch (type) {
            case kUint8: return read<uint8_t>();
            case kInt8: return read<int8_t>();
            case kUint16: return read<uint16_t>();
            case kInt16: return read<int16_t>();
            case kUint32: return read<uint32_t>();
            case kInt32: return read<int32_t>();
            case kFloat32: return read<float>();
            case kBool: return read<uint8_t>();
            case kUint64: return static_cast<double>(read<uint64_t>());
            case kInt64: return static_cast<double>(read<int64_t>());
            case kFloat64: return read<double>();
            default: return 0;
        }
    }

    uint64_t offset() const { return offset_; }
    bool overran() const { return offset_ > size_; }

private:
    const uint8_t* start_;
    uint64_t size_;
    uint64_t offset_ = 0;
};

uint64_t bytes_for(TensorType type, uint64_t elements) {
    switch (type) {
        case TensorType::F32:
        case TensorType::I32: return elements * 4;
        case TensorType::F16:
        case TensorType::BF16: return elements * 2;
        case TensorType::Q4_0: return elements / 32 * 18;
        case TensorType::Q6_K: return elements / 256 * 210;
        case TensorType::Q8_0: return elements / 32 * 34;
    }
    return 0;
}

}

GgufFile::~GgufFile() {
    if (mapped_) munmap(const_cast<uint8_t*>(mapped_), mapped_bytes_);
}

bool GgufFile::open(const std::string& path) {
    const int descriptor = ::open(path.c_str(), O_RDONLY);
    if (descriptor < 0) return false;
    struct stat info {};
    if (fstat(descriptor, &info) != 0) {
        close(descriptor);
        return false;
    }
    mapped_bytes_ = static_cast<uint64_t>(info.st_size);
    void* mapping = mmap(nullptr, mapped_bytes_, PROT_READ, MAP_PRIVATE, descriptor, 0);
    close(descriptor);
    if (mapping == MAP_FAILED) return false;
    mapped_ = static_cast<const uint8_t*>(mapping);

    Cursor cursor(mapped_, mapped_bytes_);
    if (cursor.read<uint32_t>() != 0x46554747) return false;
    cursor.read<uint32_t>();
    const uint64_t tensor_count = cursor.read<uint64_t>();
    const uint64_t value_count = cursor.read<uint64_t>();

    for (uint64_t index = 0; index < value_count && !cursor.overran(); ++index) {
        const std::string key(cursor.read_text());
        const uint32_t type = cursor.read<uint32_t>();
        if (type == kString) {
            texts_[key] = cursor.read_text();
        } else if (type == kArray) {
            const uint32_t element_type = cursor.read<uint32_t>();
            const uint64_t count = cursor.read<uint64_t>();
            std::vector<std::string_view>* kept_texts = nullptr;
            if (element_type == kString && key == "tokenizer.ggml.tokens") kept_texts = &token_texts_;
            if (element_type == kString && key == "tokenizer.ggml.merges") kept_texts = &token_merges_;
            std::vector<double> kept;
            for (uint64_t element = 0; element < count && !cursor.overran(); ++element) {
                if (element_type == kString) {
                    const std::string_view text = cursor.read_text();
                    if (kept_texts) kept_texts->push_back(text);
                } else {
                    const double value = cursor.read_number(element_type);
                    if (count <= kLongestArrayKept) kept.push_back(value);
                }
            }
            if (!kept.empty()) short_arrays_[key] = std::move(kept);
        } else {
            scalars_[key] = cursor.read_number(type);
        }
    }

    struct PendingTensor {
        std::string name;
        Tensor tensor;
        uint64_t offset;
    };
    std::vector<PendingTensor> pending;
    for (uint64_t index = 0; index < tensor_count && !cursor.overran(); ++index) {
        PendingTensor entry;
        entry.name = std::string(cursor.read_text());
        const uint32_t dimension_count = cursor.read<uint32_t>();
        uint64_t elements = 1;
        for (uint32_t dimension = 0; dimension < dimension_count; ++dimension) {
            entry.tensor.shape.push_back(cursor.read<uint64_t>());
            elements *= entry.tensor.shape.back();
        }
        entry.tensor.type = static_cast<TensorType>(cursor.read<uint32_t>());
        entry.offset = cursor.read<uint64_t>();
        entry.tensor.bytes = bytes_for(entry.tensor.type, elements);
        pending.push_back(std::move(entry));
    }
    if (cursor.overran()) return false;

    const uint64_t alignment = static_cast<uint64_t>(number("general.alignment", 32));
    const uint64_t data_start = (cursor.offset() + alignment - 1) / alignment * alignment;
    for (auto& entry : pending) {
        if (data_start + entry.offset + entry.tensor.bytes > mapped_bytes_) return false;
        entry.tensor.data = mapped_ + data_start + entry.offset;
        tensors_.emplace(std::move(entry.name), std::move(entry.tensor));
    }
    return true;
}

const Tensor* GgufFile::tensor(const std::string& name) const {
    const auto found = tensors_.find(name);
    return found == tensors_.end() ? nullptr : &found->second;
}

double GgufFile::number(const std::string& key, double fallback) const {
    const auto found = scalars_.find(key);
    return found == scalars_.end() ? fallback : found->second;
}

const std::vector<double>& GgufFile::numbers(const std::string& key) const {
    static const std::vector<double> none;
    const auto found = short_arrays_.find(key);
    return found == short_arrays_.end() ? none : found->second;
}

std::string_view GgufFile::text(const std::string& key) const {
    const auto found = texts_.find(key);
    return found == texts_.end() ? std::string_view{} : found->second;
}

std::string_view GgufFile::token_text(uint32_t token) const {
    return token < token_texts_.size() ? token_texts_[token] : std::string_view{};
}

}
