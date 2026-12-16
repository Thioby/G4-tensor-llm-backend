#include "p10a/memory.hpp"
#include "p10a/format.hpp"

#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace p10a {

MemoryStatus query_memory_status() {
    MemoryStatus st;

    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    uint64_t val = 0;
    std::string unit;
    while (meminfo >> key >> val >> unit) {
        if (key == "MemTotal:")     st.mem_total_kb = val;
        if (key == "MemAvailable:") st.mem_available_kb = val;
    }

    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            iss >> st.process_rss_kb;
            break;
        }
    }

    std::ifstream psi("/proc/pressure/memory");
    while (std::getline(psi, line)) {
        auto pos = line.find("avg10=");
        if (pos != std::string::npos) {
            float v = std::strtof(line.c_str() + pos + 6, nullptr);
            if (line.rfind("some", 0) == 0) st.psi_some_avg10 = v;
            if (line.rfind("full", 0) == 0) st.psi_full_avg10 = v;
        }
    }

    return st;
}

MappedFile::~MappedFile() {
    close();
}

bool MappedFile::open(const std::string& path, bool advise_willneed) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;

    struct stat sb{};
    if (::fstat(fd_, &sb) != 0 || sb.st_size <= 0) {
        close();
        return false;
    }
    size_ = static_cast<size_t>(sb.st_size);

    void* ptr = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        close();
        return false;
    }
    data_ = static_cast<uint8_t*>(ptr);

    if (advise_willneed) {
        ::madvise(data_, size_, MADV_WILLNEED);
    } else {
        ::madvise(data_, size_, MADV_SEQUENTIAL);
    }
    return true;
}

void MappedFile::close() {
    if (data_) {
        ::munmap(data_, size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    size_ = 0;
}

void MappedFile::advise_sequential(size_t offset, size_t length) {
    if (!data_ || offset >= size_) return;
    size_t aligned_off = offset & ~(P10A_PAGE_ALIGN - 1);
    size_t end = offset + length;
    if (end > size_) end = size_;
    ::madvise(data_ + aligned_off, end - aligned_off, MADV_SEQUENTIAL);
}

void MappedFile::advise_dontneed(size_t offset, size_t length) {
    if (!data_ || offset >= size_) return;
    size_t aligned_off = offset & ~(P10A_PAGE_ALIGN - 1);
    size_t end = offset + length;
    if (end > size_) end = size_;
    ::madvise(data_ + aligned_off, end - aligned_off, MADV_DONTNEED);
}

void* aligned_alloc_64(size_t bytes) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, P10A_CACHE_LINE, align_up(bytes, P10A_CACHE_LINE)) != 0) {
        return nullptr;
    }
    return ptr;
}

void aligned_free_64(void* ptr) {
    std::free(ptr);
}

} // namespace p10a
