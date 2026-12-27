#include "stored_starts.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <system_error>

namespace g4 {

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kMemoryLayoutVersion = 1;
constexpr size_t kMostStoredStarts = 32;
constexpr const char* kExtension = ".start";

using File = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

File open_file(const fs::path& path, const char* mode) { return {std::fopen(path.c_str(), mode), std::fclose}; }

uint64_t mix(uint64_t hash, uint64_t value) { return (hash ^ value) * 1099511628211ull; }

}

void StoredStarts::open(const std::string& directory, const std::string& model_path) {
    std::error_code error;
    fs::create_directories(directory, error);
    if (!fs::is_directory(directory, error)) return;
    model_mark_ = mix(14695981039346656037ull, kMemoryLayoutVersion);
    model_mark_ = mix(model_mark_, fs::file_size(model_path, error));
    for (const char character : fs::path(model_path).filename().string()) model_mark_ = mix(model_mark_, character);
    directory_ = directory;
}

fs::path StoredStarts::file_for(const std::vector<uint32_t>& tokens) const {
    uint64_t hash = model_mark_;
    for (uint32_t token : tokens) hash = mix(hash, token);
    return directory_ / (std::to_string(hash) + kExtension);
}

bool StoredStarts::recall(const std::vector<uint32_t>& tokens, uint32_t first, Gemma4& model) const {
    const fs::path path = file_for(tokens);
    const File file = open_file(path, "rb");
    if (!file) return false;
    std::vector<uint32_t> stored(tokens.size());
    if (std::fread(stored.data(), sizeof(uint32_t), stored.size(), file.get()) != stored.size() || stored != tokens) return false;
    if (!model.read_memory(file.get(), first, static_cast<uint32_t>(tokens.size()))) return false;
    std::error_code error;
    fs::last_write_time(path, fs::file_time_type::clock::now(), error);
    return true;
}

void StoredStarts::store(const std::vector<uint32_t>& tokens, uint32_t first, const Gemma4& model) const {
    const fs::path path = file_for(tokens);
    const fs::path unfinished = path.string() + ".unfinished";
    File file = open_file(unfinished, "wb");
    if (!file) return;
    bool complete = std::fwrite(tokens.data(), sizeof(uint32_t), tokens.size(), file.get()) == tokens.size() &&
                    model.write_memory(file.get(), first, static_cast<uint32_t>(tokens.size()));
    complete = std::fclose(file.release()) == 0 && complete;
    std::error_code error;
    if (complete) fs::rename(unfinished, path, error);
    if (!complete || error) fs::remove(unfinished, error);
    remove_oldest();
}

void StoredStarts::remove_oldest() const {
    std::vector<std::pair<fs::file_time_type, fs::path>> starts;
    std::error_code error;
    for (const fs::directory_entry& entry : fs::directory_iterator(directory_, error)) {
        if (entry.path().extension() == kExtension) starts.emplace_back(entry.last_write_time(error), entry.path());
    }
    if (starts.size() <= kMostStoredStarts) return;
    std::sort(starts.begin(), starts.end());
    for (size_t index = 0; index < starts.size() - kMostStoredStarts; ++index) fs::remove(starts[index].second, error);
}

}
