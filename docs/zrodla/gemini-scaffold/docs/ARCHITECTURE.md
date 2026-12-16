# Architecture Specification: `p10a` Inference Engine

## 1. Design Philosophy
1. **Single-Silicon Specialization**: No runtime backend abstraction layers, no x86/CUDA dead code, no generic graph compiler. Every memory layout, tile size, and barrier is hardcoded for **Google Tensor G4** (`1×Cortex-X4 + 3×Cortex-A720` + `Mali-G715 MC7`).
2. **Zero-Copy Unified Memory**: CPU and GPU share the same 8 GB LPDDR5X-8533 physical RAM. Vulkan buffers use `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` so prefill outputs on Mali-G715 are immediately visible to CPU decode kernels without PCIe-style staging copies.
3. **Deterministic Memory Footprint**: All scratchpads and KV blocks are allocated once at initialization. Zero `malloc`/`new` calls during token generation.

---

## 2. Binary Container Format (`.p10a`)
Instead of parsing complex GGUF metadata at runtime and dealing with misaligned offsets on Android 15+ (16 KB page size), weights are converted offline by `tools/convert_gguf_to_p10a.py` into `.p10a`:

```text
[0x0000 .. 0x3FFF]  Header (16 KB padded): magic "P10A", version, ModelConfig, tensor_count, flags
[0x4000 .. ...]     TensorTable (16 KB padded): array of TensorDesc (name_hash, dtype, shape[4], offset, size_bytes)
[aligned 16 KB]     Tensor 0 payload (cache-line 64 B repacked for Tensor G4 NEON/SVE)
[aligned 16 KB]     Tensor 1 payload
...
```

### Supported Quantization Layouts
- **`Q4_0_P10A` (4.5 bpw)**: Blocks of 32 weights: `fp16 scale` (2 B) + `16 B` packed 4-bit unsigned nibbles (bias `-8`). In Stage 2, weights are interleaved by 4 rows so a single 64-byte cache line feeds 4 parallel `vdotq_s32` accumulators without strided loads.
- **`Q2_LUT_P10A` (2.25 bpw)**: T-MAC / LUT-style 2-bit weights packed into bit-planes (group size 4 weights -> 4-bit index into a 16-entry `int8`/`int16` LUT computed once per activation vector). Lookup executes via ARM NEON `vqtbl1q_s8` (`TBL` instruction), eliminating all dequantize + FMA instructions.
- **`FP16` / `BF16`**: Used for embeddings, output head (optional), and RMSNorm weights.

---

## 3. Asymmetric CPU Threading (`1×X4 + 3×A720`)
Tensor G4's core speeds are highly asymmetric:
- Core 7 (typically): `Cortex-X4` @ 3.1 GHz (wider decode/issue, ~1.35×–1.5× faster per thread than A720).
- Cores 4–6 (typically): `3× Cortex-A720` @ 2.6 GHz.
- Cores 0–3 (typically): `4× Cortex-A520` @ 1.95 GHz (**excluded**).

**Why static 25/25/25/25 splits fail**: Cortex-X4 finishes its 25% slice early and stalls at the barrier waiting for A720 cores.

**Solution in `include/p10a/thread_pool.hpp`**:
1. At startup, `detect_topology()` reads `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` and sorts cores descending by max frequency, selecting the top 4 (`1×X4 + 3×A720`).
2. Each worker thread pins itself via `sched_setaffinity()`.
3. Matrix rows `M` are divided into small tiles (e.g., `tile_rows = 32` or `64`). Workers claim tiles via `std::atomic<uint32_t>::fetch_add(1, std::memory_order_relaxed)`. Cortex-X4 naturally pulls ~32–35% of tiles while each A720 pulls ~21–23%, achieving near-zero barrier idle time.
4. Between layers inside a single token forward pass, workers spin briefly (`yield`/`wfe`) before sleeping to avoid Android futex wake-up latency (~20–50 µs per barrier × 112 barriers per token = 2–5 ms wasted!).

---

## 4. Mali-G715 MC7 Vulkan 1.3 Backend (Prefill & Optional Decode)
Empirically verified Mali-G715 constraints on Tensor G4:
- `subgroupSize == 16` (`minSubgroupSize == maxSubgroupSize == 16`).
- `VK_KHR_cooperative_matrix` is **NOT supported**.
- Native `VK_KHR_shader_float16_int8` and `VK_KHR_16bit_storage` are supported.

### Pipeline Configuration
- Attach `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` with `requiredSubgroupSize = 16`.
- Set `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`.
- In GLSL: `#extension GL_KHR_shader_subgroup_arithmetic : require`, use `subgroupAdd()` directly across the 16-lane subgroup without shared-memory tree reductions when `K` fits a single subgroup pass.
- Record all layers for a decode step into a reusable secondary/primary command buffer to minimize Vulkan driver submission overhead on Android.

---

## 5. Android LMKD & Paged KV Cache
- **LMKD Defense (`memory.hpp`)**:
  - Read `/proc/meminfo` (`MemAvailable`) and `/proc/pressure/memory` (`some avg10`).
  - If `MemAvailable > model_size + 1.2 GB`: advise `MADV_WILLNEED` (fast hot RAM).
  - If `MemAvailable` drops below safety margin (e.g., `< 800 MB`): cap KV cache growth, emit telemetry warning, and release cold pages via `MADV_DONTNEED`.
- **Paged KV Cache (`kv_cache.hpp`)**:
  - Fixed-size blocks (`BLOCK_TOKENS = 16`).
  - Per-head symmetric INT8 quantization: `k_q = round(k / scale)`, `scale = max(|k|) / 127.0f` stored as `fp16` per token-head. Cuts 8K context on 3B from 896 MiB (FP16) to 448 MiB (INT8).

---

## 6. Breaking the 68.26 GB/s Ceiling (Stage 5)
Once single-token decode (`L = 1`) hits ~70–75% of bus bandwidth (~48–52 GB/s):
1. **Prompt Lookup (n-gram) Speculation**: Zero extra RAM. Match last 3–4 tokens against prompt/history; verify `K = 4` candidate tokens in a single batched forward pass (memory-bound GEMM for `N = 4` takes nearly the same wall-clock time as GEMV `N = 1`).
2. **Micro-Drafter (0.6B Q2_LUT, ~170 MB RAM)**: Runs at >230 tok/s, drafts 4 tokens, target 3B/7B verifies in parallel with bit-exact greedy/rejection parity.
3. **Thermal Pacing**: Poll `/sys/class/thermal/thermal_zone*/temp`. When SoC skin/CPU temp exceeds 65–70 °C, smoothly reduce speculation window or insert micro-pacing rather than triggering Android's abrupt ~35% thermal frequency cliff.
