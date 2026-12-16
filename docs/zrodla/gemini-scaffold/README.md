# Pixel 10a Dedicated LLM Engine (`p10a`)

Bare-metal LLM inference engine architected specifically for **Google Pixel 10a** (**Tensor G4**, 8 GB LPDDR5X-8533 @ 68.26 GB/s, `1×Cortex-X4 + 3×Cortex-A720 + 4×Cortex-A520`, **ARM Mali-G715 MC7** Vulkan 1.3).

## Why C++20 + Vulkan 1.3 instead of Rust or Pure C?

| Criterion | C++20 (Chosen) | Pure C11 | Rust |
| :--- | :--- | :--- | :--- |
| **ARM NEON / SVE2 / `i8mm` Intrinsics** | First-class, stable in Android NDK Clang (`<arm_neon.h>`, `<arm_sve.h>`). | First-class, but lacks templates/constexpr for unrolled tile variants. | NEON mostly stable, but **SVE/SVE2** and newer ARMv9.2 intrinsics remain nightly/incomplete; heavy `unsafe` boilerplate in inner loops. |
| **Android NDK r28+ & 16 KB Pages** | Zero-friction native toolchain (`CMAKE_TOOLCHAIN_FILE`, `-Wl,-z,max-page-size=16384`). | Same as C++20. | Extra `cargo-ndk` / linker config glue; harder for an autonomous CLI agent to debug ABI/linker quirks. |
| **Vulkan 1.3 & Shader Tooling** | Direct C header (`vulkan.h`) + `glslc` from NDK/Vulkan SDK. Zero wrapper overhead. | Direct C header, more verbose RAII cleanup. | `ash` crate adds compile-time and wrapper friction for quick shader iteration. |
| **Zero-Cost Abstractions** | `constexpr` tile sizes, `std::atomic` work-stealing, RAII `mmap` guards, templates without macro hell. | Relies on fragile C preprocessor macros for kernel specialization. | Strong type system, great for FFI (`uniffi-rs`), overkill for a 3,000-line kernel engine. |
| **App Integration (Flutter/Kotlin)** | Expose a 10-function `extern "C"` ABI (`p10a_api.h`) callable directly from Dart FFI or JNI. | Same. | Same. |

**Verdict**: **C++20** (compiled with `-fno-exceptions -fno-rtti`) gives bare-metal C performance and deterministic assembly inspection with clean `constexpr`/template kernel specialization, full NDK Clang SVE2/i8mm support, and a trivial `extern "C"` boundary for Flutter/Dart FFI or Kotlin JNI.

## Repository Layout

```text
pixel10a-llm-engine/
├── CLAUDE.md                        # Autonomous agent runbook (start here)
├── CMakeLists.txt                   # Android NDK r28+ & host build config (16 KB aligned)
├── docs/
│   ├── RESEARCH_REPORT.md           # Full catalog of mobile LLM engines & Tensor G4 analysis
│   └── ARCHITECTURE.md              # Detailed binary format, scheduler, LUT & Vulkan spec
├── include/p10a/
│   ├── format.hpp                   # 16 KB-aligned .p10a binary container spec
│   ├── topology.hpp                 # Tensor G4 dynamic core clustering & pinning
│   ├── thread_pool.hpp              # Asymmetric 1×X4 + 3×A720 work-stealing pool
│   ├── memory.hpp                   # mmap/madvise + Android LMKD/PSI monitor
│   ├── kernels_cpu.hpp              # Scalar, NEON sdot Q4_0, NEON TBL 2-bit LUT declarations
│   ├── kv_cache.hpp                 # Paged KV Cache (INT8 quantized)
│   └── model.hpp                    # Minimal deterministic Transformer forward pass
├── src/
│   ├── topology.cpp                 # /sys/devices/system/cpu + /proc/cpuinfo parser
│   ├── memory.cpp                   # 16 KB mmap + /proc/pressure/memory reader
│   ├── kernels_cpu.cpp              # Reference + NEON Q4_0 + NEON LUT-2bit kernels
│   ├── model.cpp                    # Transformer decode loop (zero malloc)
│   ├── bench_calibration.cpp        # Stage 1 hardware Speed-of-Light benchmark (p10a_calib)
│   └── test_parity.cpp              # Numerical parity unit tests (p10a_test)
├── shaders/
│   ├── gemv_q4_mali16.comp          # Vulkan 1.3 Q4 GEMV tuned for Mali-G715 subgroupSize=16
│   └── gemm_fp16_prefill_mali16.comp# Vulkan 1.3 FP16 tiled prefill GEMM (subgroupSize=16)
├── scripts/
│   ├── env_check.sh                 # Verify NDK, adb, Pixel 10a ISA & Vulkan caps
│   ├── build_android.sh             # Cross-compile for aarch64-linux-android (API 35)
│   └── deploy_and_bench.sh          # Push to /data/local/tmp/p10a, run tests & bench
└── tools/
    ├── convert_gguf_to_p10a.py      # GGUF -> .p10a converter (16 KB aligned) + dummy 3B generator
    └── sol_calculator.py            # Roofline & LMKD RAM budget calculator from bench JSON
```

## Quickstart (macOS Host + Pixel 10a via USB)

```bash
# 1. Initialize git repository
git init && git add . && git commit -m "Initial Pixel 10a LLM engine blueprint"

# 2. Verify Android NDK and connected Pixel 10a
export ANDROID_NDK_HOME="$HOME/Library/Android/sdk/ndk/28.0.13004108" # adjust version
./scripts/env_check.sh

# 3. Build for Tensor G4 (aarch64)
./scripts/build_android.sh

# 4. Run parity tests and Stage 1 Speed-of-Light calibration on device
./scripts/deploy_and_bench.sh
```
