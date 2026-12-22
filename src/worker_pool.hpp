#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "cpu_clusters.hpp"

namespace g4 {

class WorkerPool {
public:
    explicit WorkerPool(const std::vector<int>& cores) {
        if (!cores.empty()) pin_this_thread_to(cores[0]);
        for (size_t index = 1; index < cores.size(); ++index) {
            workers_.emplace_back([this, core = cores[index]] {
                pin_this_thread_to(core);
                work_until_stopped();
            });
        }
    }

    ~WorkerPool() {
        stopping_.store(true);
        wake_sleepers();
        for (auto& worker : workers_) worker.join();
    }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    size_t thread_count() const { return workers_.size() + 1; }

    template <typename Body>
    void for_each_tile(uint32_t tile_count, Body&& body) {
        if (tile_count == 0) return;
        job_context_ = &body;
        job_ = [](void* context, uint32_t tile) { (*static_cast<Body*>(context))(tile); };
        tile_count_ = tile_count;
        next_tile_.store(0, std::memory_order_relaxed);
        finished_workers_.store(0, std::memory_order_relaxed);
        generation_.fetch_add(1);
        wake_sleepers();
        claim_tiles();
        while (finished_workers_.load(std::memory_order_acquire) < workers_.size()) relax();
    }

    static void relax(uint32_t times = 1) {
#if defined(__aarch64__)
        for (uint32_t time = 0; time < times; ++time) __asm__ __volatile__("isb");
#endif
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr auto kSpinBeforeSleeping = std::chrono::milliseconds(2);

    void claim_tiles() {
        while (true) {
            const uint32_t tile = next_tile_.fetch_add(1, std::memory_order_relaxed);
            if (tile >= tile_count_) return;
            job_(job_context_, tile);
        }
    }

    void wake_sleepers() {
        if (sleepers_.load() == 0) return;
        { std::lock_guard<std::mutex> lock(sleep_mutex_); }
        wake_.notify_all();
    }

    bool wait_for_generation_after(uint64_t seen) {
        const auto spin_started = Clock::now();
        uint32_t spins = 0;
        while (generation_.load(std::memory_order_acquire) == seen && !stopping_.load(std::memory_order_relaxed)) {
            relax();
            if ((++spins & 1023) == 0 && Clock::now() - spin_started > kSpinBeforeSleeping) {
                std::unique_lock<std::mutex> lock(sleep_mutex_);
                sleepers_.fetch_add(1);
                wake_.wait(lock, [&] { return generation_.load() != seen || stopping_.load(); });
                sleepers_.fetch_sub(1);
            }
        }
        return !stopping_.load();
    }

    void work_until_stopped() {
        uint64_t seen = 0;
        while (wait_for_generation_after(seen)) {
            seen = generation_.load(std::memory_order_acquire);
            claim_tiles();
            finished_workers_.fetch_add(1, std::memory_order_release);
        }
    }

    std::vector<std::thread> workers_;
    std::atomic<uint64_t> generation_{0};
    std::atomic<uint32_t> next_tile_{0};
    std::atomic<size_t> finished_workers_{0};
    std::atomic<uint32_t> sleepers_{0};
    std::atomic<bool> stopping_{false};
    uint32_t tile_count_ = 0;
    void (*job_)(void*, uint32_t) = nullptr;
    void* job_context_ = nullptr;
    std::mutex sleep_mutex_;
    std::condition_variable wake_;
};

}
