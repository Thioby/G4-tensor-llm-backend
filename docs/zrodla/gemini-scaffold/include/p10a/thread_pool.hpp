#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>
#include "p10a/topology.hpp"

namespace p10a {

// Asymmetric work-stealing thread pool dedicated to Tensor G4 (1x Cortex-X4 + 3x Cortex-A720).
// Uses atomic tile claiming so Cortex-X4 naturally processes ~33% of rows while A720s take ~22% each.
// Spin-waits briefly between layers to avoid Android futex wake-up latency (~30 us/barrier).
class ThreadPool {
public:
    explicit ThreadPool(const std::vector<int>& core_ids, uint32_t spin_iters = 40000)
        : core_ids_(core_ids), spin_iters_(spin_iters) {
        const size_t n = core_ids_.size();
        if (n <= 1) {
            if (n == 1) pin_current_thread_to_core(core_ids_[0]);
            return;
        }

        // Main thread runs on core_ids_[0] (Cortex-X4, highest frequency)
        pin_current_thread_to_core(core_ids_[0]);

        workers_.reserve(n - 1);
        for (size_t i = 1; i < n; ++i) {
            workers_.emplace_back([this, tid = i, cid = core_ids_[i]]() {
                pin_current_thread_to_core(cid);
                worker_loop(tid);
            });
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t num_threads() const { return core_ids_.empty() ? 1 : core_ids_.size(); }

    // Execute `fn(tile_begin, tile_end)` across [0, total_items) in dynamic chunks of `tile_size`.
    template <typename Fn>
    void parallel_for_tiles(uint32_t total_items, uint32_t tile_size, Fn&& fn) {
        if (total_items == 0) return;
        if (workers_.empty() || total_items <= tile_size) {
            fn(0, total_items);
            return;
        }

        const uint32_t num_tiles = (total_items + tile_size - 1) / tile_size;
        current_fn_ = [&](uint32_t tile_idx) {
            uint32_t begin = tile_idx * tile_size;
            uint32_t end = begin + tile_size;
            if (end > total_items) end = total_items;
            fn(begin, end);
        };

        next_tile_.store(0, std::memory_order_relaxed);
        total_tiles_.store(num_tiles, std::memory_order_relaxed);
        active_workers_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_release);

        // Wake workers
        epoch_.fetch_add(1, std::memory_order_release);

        // Main thread (Cortex-X4) participates immediately
        run_tiles();

        // Wait for all A720 workers to finish
        while (active_workers_.load(std::memory_order_acquire) != 0) {
            cpu_relax();
        }
    }

private:
    static inline void cpu_relax() {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    void run_tiles() {
        const uint32_t total = total_tiles_.load(std::memory_order_relaxed);
        while (true) {
            uint32_t t = next_tile_.fetch_add(1, std::memory_order_relaxed);
            if (t >= total) break;
            current_fn_(t);
        }
    }

    void worker_loop(size_t /*tid*/) {
        uint64_t seen_epoch = 0;
        while (true) {
            uint32_t spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen_epoch) {
                if (stop_.load(std::memory_order_acquire)) return;
                if (++spins < spin_iters_) {
                    cpu_relax();
                } else {
                    std::this_thread::yield();
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen_epoch = epoch_.load(std::memory_order_acquire);

            run_tiles();
            active_workers_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::vector<int> core_ids_;
    uint32_t spin_iters_;
    std::vector<std::thread> workers_;

    std::function<void(uint32_t)> current_fn_;
    alignas(64) std::atomic<uint32_t> next_tile_{0};
    alignas(64) std::atomic<uint32_t> total_tiles_{0};
    alignas(64) std::atomic<uint32_t> active_workers_{0};
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<bool>     stop_{false};
};

} // namespace p10a
