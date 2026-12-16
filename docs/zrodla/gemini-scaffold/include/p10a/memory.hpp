#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace p10a {

struct MemoryStatus {
    uint64_t mem_total_kb = 0;
    uint64_t mem_available_kb = 0;
    uint64_t process_rss_kb = 0;
    float    psi_some_avg10 = 0.0f; // /proc/pressure/memory
    float    psi_full_avg10 = 0.0f;
};

MemoryStatus query_memory_status();

// RAII 16 KB-aligned mmap wrapper with madvise control for Android LMKD safety.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::string& path, bool advise_willneed = false);
    void close();

    void advise_sequential(size_t offset, size_t length);
    void advise_dontneed(size_t offset, size_t length);

    const uint8_t* data() const { return data_; }
    size_t         size() const { return size_; }
    bool           is_open() const { return data_ != nullptr; }

private:
    int      fd_ = -1;
    uint8_t* data_ = nullptr;
    size_t   size_ = 0;
};

// 64-byte cache-line aligned heap buffer (zero runtime malloc after init).
void* aligned_alloc_64(size_t bytes);
void  aligned_free_64(void* ptr);

} // namespace p10a
