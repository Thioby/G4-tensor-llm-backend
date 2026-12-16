> [!note] Pochodzenie
> Pierwsza, pełna wersja dokumentu Canvas „Projekt Silnika LLM dla Pixel 10a (Tensor G4)" z tej samej rozmowy
> (późniejsze wersje w Canvas urywają się w połowie sekcji 1). Zastąpiona przez paczkę ZIP — patrz
> [gemini-scaffold](gemini-scaffold/). Różnice między tym dokumentem a paczką opisuje
> [analiza rozmowy](../analiza-rozmowy.md).

# Projekt `p10a-llm`: Dedykowany Silnik Inferencji LLM dla Google Pixel 10a (Tensor G4)

**Przeznaczenie dokumentu:** Kompletna specyfikacja architektoniczna, kod startowy oraz instrukcja operacyjna (`CLAUDE.md` / `SPEC.md`) dla autonomicznego agenta programistycznego działającego lokalnie z dostępem do Git, Android NDK r28+ oraz fizycznego urządzenia **Google Pixel 10a** podpiętego przez `adb`.

## 1. Kontekst badawczy i fizyka inferencji (Synteza Raportu)

W latach 2025–2026 obserwuje się wyraźny zwrot od uniwersalnych runtime'ów (jak ogólne buildy `llama.cpp` czy `ONNX Runtime`) w stronę **silników pisanych ściśle pod jeden układ SoC** (tzw. *bare-metal single-SoC engines*). Powodem jest narzut abstrakcji: uniwersalne silniki nie wykorzystują specyficznej asymetrii rdzeni, dokładnego rozmiaru podgrup GPU (subgroups), lokalnych hierarchii cache L1/L2 ani specyfiki pamięci operacyjnej konkretnego telefonu.

### Model Roofline dla LLM na smartfonie

Inferencja modeli językowych (architektury typu Llama 3 / Qwen 2.5 / Gemma 2) dzieli się na dwie fizycznie odmienne fazy:

1. **Prefill(przetwarzanie promptu,**$N > 1$**tokenów):** Operacje macierz-macierz (GEMM). Intensywność arytmetyczna jest wysoka — wydajność ogranicza moc obliczeniowa (FLOPS/TOPS) CPU lub GPU (**Compute-bound**).
2. **Decode (generowanie kolejnych tokenów,**$N = 1$**):** Operacje macierz-wektor (GEMV). Dla każdego wygenerowanego tokena trzeba wczytać **wszystkie wagi modelu** z pamięci LPDDR5X do rejestrów. Wydajność jest niemal w 100% ograniczona efektywną przepustowością pamięci (**Memory-Bandwidth-bound**).

Teoretyczny sufit prędkości generowania (*Speed of Light*) wyraża się wzorem:

$\text{tok/s}_{\max} = \frac{B_{\text{eff}}}{S_{\text{weights}} + S_{\text{KV}}}$

gdzie:

- $B_{\text{eff}}$ — realna, zmierzona przepustowość pamięci LPDDR5X (w GB/s) osiągalna przez aktywne rdzenie/GPU,
- $S_{\text{weights}}$ — rozmiar wag modelu w pamięci (w GB) po kwantyzacji (np. Q4_0 / Q4_K / 4-bit LUT),
- $S_{\text{KV}}$ — rozmiar aktywnego cache'u KV odczytywanego w każdym kroku.

**Cel inżynieryjny `p10a-llm`:** Osiągnięcie $\ge 80\%$realnego $B_{\text{eff}}$ w fazie Decode przy zerowym narzucie frameworków i pełnej stabilności pod Android LMKD (Low Memory Killer Daemon).

## 2. Specyfikacja sprzętowa i systemowa celu: Pixel 10a (Tensor G4)

Wszystkie decyzje projektowe są podporządkowane dokładnie tej konfiguracji krzemu i systemu:

| Komponent | Specyfikacja Tensor G4 (Pixel 10a) | Implikacja dla silnika `p10a-llm` |
| --- | --- | --- |
| **CPU (klastry)** | **1× Cortex-X4** (~3.1 GHz) **3× Cortex-A720** (~2.6 GHz) **4× Cortex-A520** (~1.95 GHz) | **Asymetryczny podział pracy!** Równy podział wierszy (po 25%) powoduje, że X4 czeka na A720. Rdzenie A520 (LITTLE) w fazie Decode często degradują wydajność przez mniejszy cache i rywalizację o magistralę — domyślnie używamy klastra **1×X4 + 3×A720**. |
| **ISA CPU** | ARMv9.2-A (`asimd`, `fp16`, `dotprod`, `i8mm`, `bf16`) | Obowiązkowe kompilowanie pod `-march=armv9-a+i8mm+dotprod+fp16+bf16`. Flagi `SVE`/`SVE2` wymagają weryfikacji na docelowym jądrze w Etapie 1 (`soc_probe`). |
| **GPU** | ARM Mali-G715 MC7 (Valhall Gen 4) | Wsparcie **Vulkan 1.3**, natywny rozmiar podgrupy `subgroupSize = 16` (kluczowe dla redukcji w shaderach compute!). Świetne do fazy Prefill oraz opcjonalnie Decode. |
| **RAM** | 8 GB LPDDR5X | Android + usługi systemowe zajmują ok. 3.5–4.5 GB. **Bezpieczny budżet LMKD dla silnika to max 3.2–3.8 GB.** Docelowe modele: 1B–3B (Q4/Q8) oraz 4B (Q4). |
| **System / Strony** | Android 15/16, **strony pamięci 16 KB** | Wszystkie binarki muszą być linkowane z `-Wl,-z,max-page-size=16384`. Plik wag `.p10a` musi wyrównywać tensory do wielokrotności **16384 B**, aby `mmap()` działał bez błędów i z maksymalną wydajnością TLB. |
| **Termika** | Pasywne chłodzenie (smartfon) | Po 60–120 s pełnego obciążenia następuje throttling zegarów. Silnik musi minimalizować niepotrzebne rozgrzewanie (brak aktywnego spin-waitu między zadaniami, wyłączenie zbędnych rdzeni A520). |

## 3. Decyzja technologiczna: C++20 vs Rust

**Jednoznaczny wybór: C++20 (styl*****bare-metal*****/ C-with-classes, bez wyjątków i RTTI) + GLSL/SPIR-V (Vulkan 1.3) + Python 3 (narzędzia offline).**

### Dlaczego C++20 wygrywa z Rustem w tym konkretnym projekcie?

1. **Natywne intrynseki ARMv9.2-A bez tarcia:** Android NDK r28+ dostarcza `clang++` z pełnym, stabilnym wsparciem dla ARM ACLE (`<arm_neon.h>`, `vdotq_s32`, `vmmlaq_s32`, `vfmaq_f16`). W Ruście wiele intrynseków `i8mm`, `bf16` czy `fp16` na `aarch64` nadal wymaga niestabilnych flag nightly lub ręcznego `asm!`.
2. **Deterministyczna kompilacja dla Agenta:** `CMake` + standardowy `android.toolchain.cmake` z NDK to jedno polecenie bez dodatkowych wrapperów (`cargo-ndk`), problemów z linkowaniem stron 16 KB czy bindowaniem nagłówków Vulkana (`vulkan.h`).
3. **Kontrola nad pamięcią i wyrównaniem:** Bezpośrednie `mmap`, `madvise`, `posix_memalign`, `sched_setaffinity` oraz arytmetyka wskaźników w gorących pętlach GEMV są w C++20 czytelniejsze i nie wymagają obkładania połowy kodu blokami `unsafe`.
4. **Szybka iteracja:** Agent (Claude Code) może kompilować, wysyłać przez `adb push` i profilować pojedyncze binarki w mniej niż 3 sekundy.

## 4. Architektura silnika `p10a-llm`

### 4.1. Struktura repozytorium

```text
p10a-llm/
├── CLAUDE.md                    # Instrukcja operacyjna dla agenta (sekcja 6 tego dokumentu)
├── CMakeLists.txt               # Główny plik budowania pod Android NDK (aarch64, 16KB pages)
├── scripts/
│   ├── build_and_run.sh         # Kompilacja, adb push do /data/local/tmp/p10a, uruchomienie
│   └── device_info.sh           # Zrzut /proc/cpuinfo, vulkaninfo, pamięci i termiki
├── bench/
│   └── soc_probe.cpp            # Etap 1: Mikrobenchmark przepustowości RAM i flag CPU
├── src/
│   ├── main.cpp                 # CLI (inference + benchmark: TTFT, decode tok/s, RSS)
│   ├── core/
│   │   ├── mmap_loader.hpp      # Zero-copy ładowanie wag (wyrównanie 16 KB)
│   │   ├── thread_pool.hpp      # Asymetryczny scheduler (1xX4 + 3xA720)
│   │   └── kv_cache.hpp         # Prealokowany KV Cache (FP16 / Q8_0) pod limit LMKD
│   ├── model/
│   │   ├── format_p10a.hpp      # Specyfikacja binarnego formatu wag .p10a
│   │   ├── transformer.hpp      # Pętla forward (RMSNorm, RoPE, GQA, SwiGLU)
│   │   └── tokenizer.hpp        # Minimalny tokenizer BPE
│   ├── kernels/
│   │   ├── gemv_q4_neon.cpp     # Kernele CPU Decode (NEON dotprod / i8mm)
│   │   └── ops_neon.cpp         # RMSNorm, RoPE, Softmax, SiLU (NEON FP32/FP16)
│   └── vulkan/
│       ├── vk_context.hpp       # Minimalny kontekst Vulkan 1.3 Compute (bez swapchain)
│       └── shaders/
│           └── gemv_q4.comp     # Shader compute pod Mali-G715 (subgroupSize = 16)
└── tools/
    └── convert_gguf_to_p10a.py  # Konwerter modeli (GGUF/Safetensors -> .p10a 16KB-aligned)
```

### 4.2. Format binarny wag `.p10a`

Aby uniknąć narzutu parsowania i zmaksymalizować wydajność `mmap()` na Androidzie z 16 KB stronami:

- **Nagłówek (Header):** Stały rozmiar **16 384 B** (1 strona pamięci). Zawiera `magic = "P10A"`, wersję, hiperparametry modelu (`dim`, `hidden_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `vocab_size`, `rope_theta`, `quant_type`) oraz tablicę deskryptorów tensorów (`offset`, `size`, `shape`).
- **Wyrównanie tensorów:** Każdy tensor wagowy zaczyna się pod offsetem będącym wielokrotnością **16 384 B** (lub minimum 64 B wewnątrz warstwy, z wyrównaniem całych warstw do 16 KB).
- **Układ bloków Q4_0 (zoptymalizowany pod NEON `vdotq_s32`):**Rozmiar grupy: $32$ wagi 4-bitowe.Struktura bloku (18 bajtów): `uint16_t scale_fp16` (2 B) + `uint8_t qs[16]` (16 B, po 2 wagi w bajcie, rozdzielone na dolną i górną połówkę `lo[0..15]`, `hi[16..31]` dla błyskawicznego rozpakowania maską `0x0F` i przesunięciem `vshrq_n_u8`).

### 4.3. Asymetryczny podział pracy (1×X4 + 3×A720)

Standardowy podział równomierny (`rows / 4`) powoduje tzw. *tail latency* — rdzeń Cortex-X4 kończy pracę ~30–40% szybciej niż rdzenie Cortex-A720 i marnuje cykle na barierze synchronizacji.

- **Rozwiązanie:** Wagi podziału wierszy są konfigurowalne i kalibrowane w Etapie 1. Punkt startowy dla Tensor G4:Wątek 0 (CPU 7 — Cortex-X4): **34%** wierszyWątki 1–3 (CPU 4, 5, 6 — Cortex-A720): po **22%** wierszy każdy
- **Synchronizacja:** Krótki, aktywny `std::atomic` spin-wait z instrukcją `yield` (`__builtin_arm_yield()`) podczas pojedynczego tokena, a następnie uśpienie wątku po zakończeniu generowania, aby nie przegrzewać SoC.

## 5. Gotowy kod startowy dla Agenta

Poniższe pliki stanowią kompletny punkt startowy dla Etapu 0 i Etapu 1. Agent powinien zapisać je w repozytorium i od razu uruchomić kalibrację na podłączonym Pixelu 10a.

### 5.1. `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.22)
project(p10a_llm LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Flagi bare-metal dla Tensor G4 (ARMv9.2-A)
set(ARM_FLAGS "-O3 -march=armv9-a+i8mm+dotprod+fp16+bf16 -fno-exceptions -fno-rtti -fomit-frame-pointer -ffast-math")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${ARM_FLAGS} -Wall -Wextra")

# Wymagane przez Android 15/16 (strony pamięci 16 KB)
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-z,max-page-size=16384")

# Etap 1: Mikrobenchmark kalibracyjny SoC
add_executable(soc_probe bench/soc_probe.cpp)
target_link_libraries(soc_probe PRIVATE pthread)

# Główna binarka silnika (do rozbudowy w Etapie 2)
add_executable(p10a_cli
    src/main.cpp
    src/kernels/gemv_q4_neon.cpp
)
target_include_directories(p10a_cli PRIVATE src)
target_link_libraries(p10a_cli PRIVATE pthread)
```

### 5.2. `scripts/build_and_run.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

# Upewnij się, że zmienna ANDROID_NDK_HOME jest ustawiona (np. NDK r28+)
: "${ANDROID_NDK_HOME:?Ustaw zmienną środowiskową ANDROID_NDK_HOME}"

BUILD_DIR="build-android"
REMOTE_DIR="/data/local/tmp/p10a"
TARGET="${1:-soc_probe}"
shift || true

cmake -B "${BUILD_DIR}" \
    -DCMAKE_TOOLCHAIN_FILE="${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-35 \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" --target "${TARGET}" -j"$(nproc)"

adb shell "mkdir -p ${REMOTE_DIR}"
adb push "${BUILD_DIR}/${TARGET}" "${REMOTE_DIR}/${TARGET}"
adb shell "chmod +x ${REMOTE_DIR}/${TARGET}"
adb shell "${REMOTE_DIR}/${TARGET} $*"
```

### 5.3. `bench/soc_probe.cpp` (Etap 1 — Kalibracja krzemu)

Ten program wykrywa rzeczywiste flagi ISA, rozmiar strony pamięci oraz mierzy realne $B_{\text{eff}}$ dla różnych kombinacji rdzeni Tensor G4.

```cpp
#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#ifndef HWCAP2_SVE2
#define HWCAP2_SVE2 (1 << 1)
#endif
#ifndef HWCAP2_BF16
#define HWCAP2_BF16 (1 << 14)
#endif

static void pin_to_cpu(int cpu_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
}

struct BenchArgs {
    const uint8_t* ptr;
    size_t bytes;
    int cpu_id;
    int iters;
    uint64_t sink;
};

static void* read_worker(void* arg) {
    auto* a = static_cast<BenchArgs*>(arg);
    pin_to_cpu(a->cpu_id);

    uint64x2_t acc0 = vdupq_n_u64(0);
    uint64x2_t acc1 = vdupq_n_u64(0);
    uint64x2_t acc2 = vdupq_n_u64(0);
    uint64x2_t acc3 = vdupq_n_u64(0);

    for (int it = 0; it < a->iters; ++it) {
        const uint8_t* p = a->ptr;
        const uint8_t* end = p + (a->bytes & ~63ULL);
        while (p < end) {
            acc0 = vaddq_u64(acc0, vld1q_u64(reinterpret_cast<const uint64_t*>(p)));
            acc1 = vaddq_u64(acc1, vld1q_u64(reinterpret_cast<const uint64_t*>(p + 16)));
            acc2 = vaddq_u64(acc2, vld1q_u64(reinterpret_cast<const uint64_t*>(p + 32)));
            acc3 = vaddq_u64(acc3, vld1q_u64(reinterpret_cast<const uint64_t*>(p + 48)));
            p += 64;
        }
    }
    uint64x2_t sum = vaddq_u64(vaddq_u64(acc0, acc1), vaddq_u64(acc2, acc3));
    a->sink = vgetq_lane_u64(sum, 0) + vgetq_lane_u64(sum, 1);
    return nullptr;
}

static void run_bw_test(const char* name, const std::vector<int>& cpus,
                        const uint8_t* buf, size_t total_bytes, int iters) {
    size_t n = cpus.size();
    std::vector<pthread_t> threads(n);
    std::vector<BenchArgs> args(n);

    size_t chunk = (total_bytes / n) & ~63ULL;
    auto t0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < n; ++i) {
        args[i] = {buf + i * chunk, chunk, cpus[i], iters, 0};
        pthread_create(&threads[i], nullptr, read_worker, &args[i]);
    }
    uint64_t total_sink = 0;
    for (size_t i = 0; i < n; ++i) {
        pthread_join(threads[i], nullptr);
        total_sink += args[i].sink;
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double gb = (static_cast<double>(chunk * n) * iters) / 1e9;
    std::printf("[BW] %-26s | %6.2f GB/s | %.3f s (sink=%llu)\n",
                name, gb / sec, sec, static_cast<unsigned long long>(total_sink & 0xFF));
}

int main() {
    long page_size = sysconf(_SC_PAGESIZE);
    unsigned long hwcap = getauxval(AT_HWCAP);
    unsigned long hwcap2 = getauxval(AT_HWCAP2);

    std::printf("=== Pixel 10a (Tensor G4) SoC Probe ===\n");
    std::printf("Page size: %ld bytes\n", page_size);
    std::printf("ISA flags: ASIMD=%d FP16=%d DOTPROD=%d I8MM=%d BF16=%d SVE2=%d\n",
                !!(hwcap & HWCAP_ASIMD), !!(hwcap & HWCAP_FPHP),
                !!(hwcap & HWCAP_ASIMDDP), !!(hwcap2 & HWCAP2_I8MM),
                !!(hwcap2 & HWCAP2_BF16), !!(hwcap2 & HWCAP2_SVE2));

    // Alokacja 256 MB (przekracza cache SLC/L3, mierzy czysty LPDDR5X)
    constexpr size_t BUF_SIZE = 256ULL * 1024 * 1024;
    void* mem = mmap(nullptr, BUF_SIZE, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        std::perror("mmap");
        return 1;
    }
    std::memset(mem, 0x5A, BUF_SIZE); // Touch pages
    auto* buf = static_cast<const uint8_t*>(mem);

    constexpr int ITERS = 8;
    run_bw_test("1x Cortex-X4 (CPU 7)", {7}, buf, BUF_SIZE, ITERS);
    run_bw_test("3x Cortex-A720 (CPU 4-6)", {4, 5, 6}, buf, BUF_SIZE, ITERS);
    run_bw_test("1xX4 + 3xA720 (CPU 4-7)", {7, 4, 5, 6}, buf, BUF_SIZE, ITERS);
    run_bw_test("All 8 cores (CPU 0-7)", {7, 4, 5, 6, 0, 1, 2, 3}, buf, BUF_SIZE, ITERS);

    munmap(mem, BUF_SIZE);
    return 0;
}
```

### 5.4. `src/kernels/gemv_q4_neon.cpp` (Szkielet kernela Decode Q4_0)

Kluczowy kernel dla fazy Decode: mnożenie macierzy wag Q4_0 przez wektor aktywacji skwantyzowany w locie do Q8_0 z wykorzystaniem sprzętowej instrukcji `vdotq_s32` (ARMv8.2+ `dotprod`).

```cpp
#include <arm_neon.h>
#include <cstdint>
#include <cstddef>

struct alignas(2) BlockQ4_0 {
    uint16_t d;      // skala FP16
    uint8_t qs[16];  // 32 wagi 4-bitowe (0..15, przesunięcie -8)
};

struct alignas(4) BlockQ8_0 {
    float d;         // skala FP32
    int8_t qs[32];   // 32 aktywacje int8
};

static inline float fp16_to_fp32(uint16_t h) {
    __fp16 f;
    __builtin_memcpy(&f, &h, sizeof(f));
    return static_cast<float>(f);
}

// Oblicza zakres wierszy [row_start, row_end) dla jednego wątku
void gemv_q4_0_q8_0_neon(
    float* __restrict__ out,
    const BlockQ4_0* __restrict__ weights,
    const BlockQ8_0* __restrict__ x,
    size_t row_start,
    size_t row_end,
    size_t n_blocks_per_row)
{
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset_8  = vdupq_n_s8(8);

    for (size_t r = row_start; r < row_end; ++r) {
        const BlockQ4_0* w_row = weights + r * n_blocks_per_row;
        float row_sum = 0.0f;

        for (size_t b = 0; b < n_blocks_per_row; ++b) {
            // Prefetch kolejnego bloku wag do L1
            if (b + 2 < n_blocks_per_row) {
                __builtin_prefetch(&w_row[b + 2], 0, 0);
            }

            uint8x16_t q_packed = vld1q_u8(w_row[b].qs);
            int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q_packed, mask_low)), offset_8);
            int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q_packed, 4)), offset_8);

            int8x16_t x_lo = vld1q_s8(x[b].qs);
            int8x16_t x_hi = vld1q_s8(x[b].qs + 16);

            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, w_lo, x_lo);
            acc = vdotq_s32(acc, w_hi, x_hi);

            int32_t dot = vaddvq_s32(acc);
            row_sum += static_cast<float>(dot) * fp16_to_fp32(w_row[b].d) * x[b].d;
        }
        out[r] = row_sum;
    }
}
```

### 5.5. `src/vulkan/shaders/gemv_q4.comp` (Szkielet pod Mali-G715, `subgroupSize = 16`)

```glsl
#version 450
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

// Mali-G715 Valhall ma natywny rozmiar podgrupy = 16 wątków.
// Używamy 64 wątków (4 podgrupy) na grupę roboczą; 1 podgrupa = 1 wiersz macierzy.
layout(local_size_x = 16, local_size_y = 4, local_size_z = 1) in;

layout(push_constant) uniform Params {
    uint rows;
    uint cols;
} p;

layout(set = 0, binding = 0) readonly buffer Weights { uint data[]; } W;
layout(set = 0, binding = 1) readonly buffer Input   { float16_t x[]; } X;
layout(set = 0, binding = 2) writeonly buffer Output { float y[]; } Y;

void main() {
    uint row = gl_WorkGroupID.x * gl_WorkGroupSize.y + gl_LocalInvocationID.y;
    if (row >= p.rows) return;

    uint lane = gl_LocalInvocationID.x; // 0..15 (1 pełna podgrupa Mali)
    float sum = 0.0;

    // Pętla rozłożona po 16 wątkach podgrupy (coalesced memory reads)
    // TODO (Etap 4): Rozpakowanie Q4_0 i akumulacja w FP32
    for (uint c = lane; c < p.cols; c += 16) {
        // Placeholder dla struktury pamięciowej
        sum += float(X.x[c]) * 0.0;
    }

    // Sprzętowa redukcja wewnątrz podgrupy Mali (bez shared memory!)
    float row_total = subgroupAdd(sum);
    if (lane == 0) {
        Y.y[row] = row_total;
    }
}
```

## 6. Plan realizacji i protokół pracy dla Agenta (`CLAUDE.md`)

Poniższe kroki stanowią ścisłą ścieżkę wykonania dla agenta działającego na komputerze z podpiętym Pixelem 10a. **Nie przechodź do kolejnego etapu bez spełnienia kryteriów akceptacji (DoD).**

### Etap 1: Kalibracja sprzętu i repozytorium (Dzień 1)

1. Zainicjuj repozytorium Git i utwórz strukturę katalogów z sekcji 4.1.
2. Zapisz `CMakeLists.txt`, `scripts/build_and_run.sh` oraz `bench/soc_probe.cpp`.
3. Uruchom `./scripts/build_and_run.sh soc_probe` na Pixelu 10a.
4. Zapisz wynik `adb shell vulkaninfo --summary` oraz `cat /proc/cpuinfo` do pliku `docs/pixel10a_hardware_profile.md`.
5. **DoD Etapu 1:** Znamy dokładne $B_{\text{eff}}$ (w GB/s) dla `1×X4 + 3×A720` vs `8 rdzeni`, potwierdzony rozmiar strony `16384 B` oraz listę flag ISA.

### Etap 2: Minimalny działający silnik v0 na CPU (Dni 2–4)

1. Napisz `tools/convert_gguf_to_p10a.py` konwertujący mały model referencyjny (np. **Qwen2.5-1.5B-Instruct** lub **Llama-3.2-1B-Instruct** w Q4_0) do formatu `.p10a` z wyrównaniem 16 KB.
2. Zaimplementuj `mmap_loader.hpp`, `kv_cache.hpp`, `ops_neon.cpp` (RMSNorm, RoPE, GQA, SwiGLU) oraz pętlę transformera w `src/model/transformer.hpp`.
3. Zaimplementuj asymetryczny `thread_pool.hpp` przypinający wątki do najlepszego klastra wyznaczonego w Etapie 1.
4. **DoD Etapu 2:** Silnik generuje spójny tekst na Pixelu 10a. **Parity check:** różnica logitów względem `llama.cpp` na tym samym modelu i prompcie mieści się w normie numerycznej Q4_0 (identyczne zachłanne tokeny `temp=0` przez min. 32 kroki).

### Etap 3: Optymalizacja CPU Decode do sufitu $B_{\text{eff}}$ (Dni 5–7)

1. Dodaj wbudowany profiler w `p10a_cli` wypisujący: `TTFT (ms)`, `Decode (tok/s)`, `Effective BW (GB/s)`, `% of Speed of Light` oraz `Max RSS (MB)`.
2. Dostrój wagi podziału wierszy między Cortex-X4 a Cortex-A720 (np. sweep 30/23/23/23 vs 34/22/22/22 vs 38/21/21/20).
3. Zaimplementuj wielowierszowy kernel GEMV (przetwarzanie 2 lub 4 wierszy naraz, aby reużyć wektor aktywacji `x` w rejestrach NEON i zmniejszyć ciśnienie na L1).
4. **DoD Etapu 3:** Osiągnięcie $\ge 75\%$ zmierzonego w Etapie 1 $B_{\text{eff}}$ podczas generowania 256 tokenów.

### Etap 4: Akceleracja Prefill na Mali-G715 (Vulkan 1.3) (Dni 8–10)

1. Dodaj kompilację shaderów GLSL → SPIR-V (`glslangValidator`) do `CMakeLists.txt`.
2. Zaimplementuj minimalny `vk_context.hpp` (headless compute, kolejka compute, `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT` — pamięć współdzielona UMA na Tensor G4 pozwala na **zero-copy** między CPU a GPU!).
3. Przenieś mnożenia macierzowe fazy Prefill (prompt $\ge 64$ tokeny) na Mali-G715.
4. **DoD Etapu 4:** Co najmniej $2\times$ szybszy TTFT dla promptu 512 tokenów względem czystego CPU.

### Etap 5: Testy termiczne i stabilność LMKD (Dzień 11)

1. Uruchom test ciągłego generowania 1000 tokenów, logując co 100 tokenów prędkość (`tok/s`) oraz temperaturę z `/sys/class/thermal/thermal_zone*/temp`.
2. Zweryfikuj, że zużycie pamięci `VmRSS` dla modelu 3B Q4_0 + kontekstu 4096 tokenów nie przekracza 3.5 GB.
3. **DoD Etapu 5:** Brak zabicia procesu przez LMKD, pełny raport benchmarkowy w `README.md` gotowy do publikacji.
