# CLAUDE.md — Operational Runbook for Pixel 10a Dedicated LLM Engine (`p10a`)

This repository contains the blueprint, calibration suite, and starter codebase for a bare-metal LLM inference engine dedicated exclusively to **Google Pixel 10a (SoC: Google Tensor G4, 8 GB LPDDR5X-8533, Mali-G715 MC7, Android 16/17)**.

## 1. Hard Hardware & System Constraints (DO NOT VIOLATE)
- **SoC**: Google Tensor G4 (`GS401` / `S5P9875`, Samsung 4 nm). **NOT Tensor G5.**
- **CPU Topology (ARMv9.2-A)**:
  - `1× Cortex-X4` @ 3.1 GHz (Big)
  - `3× Cortex-A720` @ 2.6 GHz (Mid)
  - `4× Cortex-A520` @ 1.92–1.95 GHz (Little) — **NEVER schedule decode GEMV threads on Cortex-A520.** They stall synchronization barriers and degrade `B_eff`.
  - **NO SME**: Do NOT pass `+sme` to Clang (causes `SIGILL`). Verify `/proc/cpuinfo` first (`asimddp`, `i8mm`, `sve`, `sve2`, `fp16`, `bf16`).
- **GPU**: ARM Mali-G715 MC7 (Valhall Gen 4, 7 cores @ 940 MHz, ~1.68 TFLOPS FP32 / ~3.37 TFLOPS FP16).
  - Vulkan 1.3, **strictly `subgroupSize = 16`** (`min == max == 16`).
  - **NO `VK_KHR_cooperative_matrix`**. Use `subgroupAdd` / `subgroupShuffleXor` over 16 lanes.
- **TPU (DarWINN)**: **DO NOT TARGET FOR DECODE.** Official Google Tensor SDK Beta supports G5/G6 only, NNAPI is deprecated post-Android 15, and DarWINN shares the LPDDR5X bus with CPU (no memory-bandwidth speedup for decode).
- **RAM & Android LMKD**: 8 GB LPDDR5X-8533 (68.26 GB/s peak). Safe RSS ceiling before `lmkd` kills the process is **3.2–4.2 GB**. Always monitor `/proc/meminfo` and `/proc/pressure/memory` (PSI).
- **16 KB Page Alignment**: Android 15+ Pixels use 16 KB memory pages.
  - Link all binaries/shared libs with `-Wl,-z,max-page-size=16384`.
  - Align all `.p10a` file headers and tensor offsets to `16384` bytes for `mmap()`.

## 2. Tech Stack Decision
- **Core Engine**: **C++20** (zero-exception, zero-RTTI, zero external runtime dependencies, direct `<arm_neon.h>` / `<arm_sve.h>` intrinsics).
- **GPU Compute**: **Vulkan 1.3** with precompiled GLSL -> SPIR-V (`glslc`) tuned for `subgroupSize = 16`.
- **Tooling / Converters**: **Python 3** (`tools/convert_gguf_to_p10a.py`, `tools/sol_calculator.py`).
- **Build**: CMake + Ninja + Android NDK r28+ (`aarch64-linux-android`, API 35).

## 3. Agent Workflow (Build -> Deploy -> Verify -> Benchmark)
Every architectural or kernel change MUST follow this closed loop on the connected Pixel 10a:

1. **Preflight check** (host + device):
   ```bash
   ./scripts/env_check.sh
   ```
2. **Cross-compile for Pixel 10a**:
   ```bash
   ./scripts/build_android.sh
   ```
3. **Deploy to `/data/local/tmp/p10a`, run parity tests, then benchmark**:
   ```bash
   ./scripts/deploy_and_bench.sh
   ```
4. **Analyze roofline gap**:
   ```bash
   python3 tools/sol_calculator.py benchmarks/calib_latest.json
   ```

## 4. Strict Engineering Rules for the Agent
1. **Parity before speed**: Every new NEON/SVE/Vulkan kernel MUST pass `p10a_test` against the scalar FP32 reference (`max_abs_err < 1e-3` for FP32/FP16, cosine similarity `> 0.999` for quantized GEMV) before benchmarking.
2. **No blind assumptions**: Never hardcode CPU core IDs (`0..7`) without verifying against `p10a::detect_topology()` (`cpuinfo_max_freq`).
3. **No runtime heap allocations in decode**: All activations, scratchpads, and KV blocks MUST be pre-allocated in aligned arenas during model load.
4. **Measure real sustained throughput**: Record thermal zone temperatures before and after 60-second runs. Note throttling drops.
5. **Commit discipline**: After each stage passes tests and improves measured `tok/s` or `GB/s` on hardware, save the benchmark JSON in `benchmarks/` and commit with the exact delta in the commit message.

## 5. Staged Implementation Roadmap
- **Stage 1 (Calibration — Ready to run)**: Run `p10a_calib` on Pixel 10a. Record exact ISA flags, `vulkaninfo`, and real `B_eff` for `1xX4`, `1xX4+3xA720`, and `8-core`.
- **Stage 2 (CPU Backend — Big/Mid Cluster)**: Optimize `q4_0` (`vdotq_s32` / SVE) and `q2_lut` (`vqtbl1q_s8` bit-plane LUT + FWHT) kernels with offline weight repacking and dynamic tile work-stealing across `1xX4+3xA720`. Target: 22–28 tok/s (3B Q4), 47–70+ tok/s (3B 2-bit LUT).
- **Stage 3 (Vulkan 1.3 Mali-G715 Prefill)**: Wire `shaders/gemm_fp16_prefill_mali16.comp` + FlashAttention with `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` and zero-copy `HOST_VISIBLE | HOST_COHERENT` buffers.
- **Stage 4 (LMKD Safety & Paged KV Cache)**: Enable INT8/INT4 Paged KV Cache (16–32 token blocks) and PSI-aware `madvise` controller. Verify 8K context on 3B model without `lmkd` termination.
- **Stage 5 (Breaking the 68.2 GB/s Ceiling)**: Implement zero-RAM Prompt Lookup (n-gram) speculative decoding with bit-exact verification, then optional 0.6B 2-bit drafter (~170 MB) + thermal pacing.
