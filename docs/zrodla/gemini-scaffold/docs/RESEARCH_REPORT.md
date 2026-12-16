# Dedykowane silniki LLM dla procesorów mobilnych: katalog projektów i architektura silnika pod Google Pixel 10a

Trend tworzenia wąsko wyspecjalizowanych silników inferencyjnych pisanych stricte pod jeden układ krzemowy — regularnie opisywany pod koniec 2026 roku przez Davida Hendricksona (`@TeksEdge`) — wynika z bezpośredniej walki o fizyczną przepustowość pamięci, z którą uniwersalne biblioteki nie radzą sobie optymalnie. Przykłady tego nurtu obejmują projekty takie jak **TritFabric** (gdzie według pomiarów autora 12-letni procesor i7 wsparty używaną płytką FPGA Microsoft 1768 za ok. 50 USD generuje 20,9–30,4 tok/s na trójwartościowym Qwen4-35B-A3B), **Basalt** (`jesdga95/basalt`, pod architekturę Blackwell), **Lucebox-hub** (strojony pod konkretny kwant 4-bitowy i pojedynczego RTX 3090/Blackwell z DFlash), a także jednoosobowe silniki **TensorFold** (`ashhart/TensorFold`) oraz **Strata** (`Niko1221/Strata`). W latach 2024–2026 ta sama fala objęła smartfony, gdzie fundamentalne różnice między Qualcomm Hexagon, Apple Neural Engine (ANE), MediaTek MDLA, Samsung Xclipse i Google DarWINN skłoniły inżynierów do porzucenia ogólnych abstrakcji na rzecz kodu dopasowanego do konkretnego krzemu.

Zanim rozpoczniesz prace nad własnym silnikiem dla **Google Pixel 10a**, musisz oprzeć projekt na dwóch kluczowych faktach sprzętowo-programowych, które całkowicie zmieniają dobór akceleratora:
1. Wbrew wcześniejszej praktyce serii „a”, wydany w marcu 2026 roku Pixel 10a **nie korzysta z układu Tensor G5**, lecz z **Google Tensor G4** (litografia Samsung 4 nm, 8 GB RAM LPDDR5X o szczytowej przepustowości 68,26 GB/s, GPU ARM Mali-G715 MC7, pamięć UFS 3.1).
2. Ogłoszone w maju 2026 roku oficjalne **Google Tensor SDK Beta** dla LiteRT obsługuje wyłącznie **Tensor G5 i G6** (flagową linię Pixel 10), z pominięciem G4, a niezależny projekt inżynierii wstecznej NPU DarWINN (`qbnasasn/Google-Tensor-Chips`) wykazał na układach G2–G4, że jednostka TPU współdzieli magistralę LPDDR5/5X z CPU i nie przyspiesza ograniczonej pamięcią fazy dekodowania LLM.

W rezultacie najbardziej racjonalny silnik dedykowany pod Pixela 10a nie powinien inwestować czasu w obchodzenie zamkniętego TPU do generowania tokenów, lecz maksymalnie wykorzystać **hybrydę 4 wydajnych rdzeni CPU ARMv9.2-A (`1× Cortex-X4 + 3× Cortex-A720`) z kernelami NEON LUT / SVE / `i8mm` oraz GPU Mali-G715 MC7 przez Vulkan 1.3** (ze sztywnym `subgroupSize = 16` i bez rozszerzenia `VK_KHR_cooperative_matrix`), zaprojektowaną ściśle pod bezpieczny budżet ok. 3,2–4,2 GB pamięci RAM przed interwencją Androidowego demona `lmkd`.

---

## 1. Fizyka magistrali i model Roofline

W fazie autoregresyjnego dekodowania każdy silnik LLM podlega ograniczeniu przepustowości pamięci:

```text
tok/s <= (B_eff / (D_weights + D_KV)) * L
```

- `B_eff` — efektywna, rzeczywiście osiągana przepustowość odczytu pamięci (GB/s).
- `D_weights + D_KV` — wolumen wag i bufora KV wczytywany podczas jednego przejścia w przód (GB).
- `L` — liczba zatwierdzonych tokenów na przejście (`L = 1` dla zwykłego dekodowania, `L > 1` przy spekulacji n-gramowej, MTP lub blokowej dyfuzji DFlash).

Uniwersalne środowiska wykonawcze płacą podatek za przenośność na każdej z tych trzech zmiennych:
- **Po stronie `B_eff`**: brak przepakowania wag pod hierarchię cache, angażowanie powolnych rdzeni energooszczędnych (np. Cortex-A520) opóźniających bariery wątków oraz ogólne shadery GPU niedopasowane do natywnej szerokości podgrupy (`subgroupSize = 16`).
- **Po stronie `D_weights`**: dominacja formatów 4-bitowych wymagających kosztownej dekwantyzacji w locie zamiast bezmnożeniowych obliczeń tablicowych (LUT) dla 1,58–2,5 bita lub kwantyzacji wektorowej (VQ).
- **Po stronie `L`**: rzadka integracja deterministycznej weryfikacji równoległej z lekkim draftingiem strojonym pod profil pamięci konkretnego układu.

---

## 2. Katalog dedykowanych silników LLM na procesory mobilne (2024–2026)

| Projekt / Repozytorium | Docelowy procesor / akcelerator | Główne techniki i mechanizmy | Raportowane wyniki i zastrzeżenia metodologiczne |
| :--- | :--- | :--- | :--- |
| **llm.npu** (`UbiquitousLearning/mllm`) | Qualcomm Snapdragon (Hexagon NPU przez QNN) + CPU/GPU | Chunk-sharing graph, *shadow outlier execution*, *out-of-order subgraph execution* | ASPLOS 2025: >1000 tok/s prefill dla modeli rzędu mld parametrów; 7,3×–18,4× szybciej od CPU, 1,9×–59,5× mniej energii (<1% straty vs FP16). |
| **snapdragon-npu-llm** (`avisre/snapdragon-npu-llm`) | Snapdragon 8 Gen 1 (Hexagon v69 / SM8450) | ExecuTorch QNN + `.pte` + `libQnnHtpV69Skel.so` | OnePlus 10 Pro: 31,3 tok/s i 107 ms TTFT (Qwen3-0.6B) na NPU; Llama-3.2-1B Q4_0 CPU 12,0 tok/s, Adreno 730 OpenCL 1,65 tok/s. |
| **T-MAN** (`microsoft/T-MAC`, moduł `t-man`) | Snapdragon 8 Gen 3 (Hexagon NPU) | Kwantyzacja LUT przeniesiona w całości na NPU (KV Cache Mode) | Microsoft: do 50 tok/s na BitNet-2B-4T (2× szybciej niż CPU T-MAC) i 1,4× szybciej niż QNN na Llama-3.1-8B; prefill wciąż wolny. |
| **llama.cpp-npu** (`haozixu/...`), **llama-cpp-hexagon-npu** (`ara142/...`), **ggml-hexagon** | Snapdragon 8 Gen 2+ (HTP v73+) / Snapdragon X | Backend `ggml-hexagon`, ręczne intrynseki HVX (DeltaNet), wielokrotne sesje `HTP0:0`/`HTP0:1` (obejście 32-bitowego okna ~3,5 GB cDSP) | Natywne GGUF na Hexagon DSP; dla modeli <2B główną przewagą NPU nad CPU Oryon jest energooszczędność. |
| **Qualcomm GenieX** (`qualcomm/GenieX`) i **npurun** (`bpbonker/npurun`) | Qualcomm Hexagon NPU | Rust FFI do Genie SDK, KV-cache rewind, `enable-graph-switching` | Włączenie przełączania grafów podbiło Qwen3-4B z 0,6 tok/s do 14,9 tok/s na 45-TOPS Hexagon NPU. |
| **MLC-LLM** (`mlc-ai/mlc-llm`) i **PocketOrca-LLM** (`PocketOrca/PocketOrca-LLM`) | Snapdragon (Hexagon / Adreno / CPU), iOS, WebGPU | MLC: TVM per SoC. PocketOrca: 3 silniki per kwant + streaming ekspertów MoE (35B) | Galaxy S25 Ultra (SD 8 Elite NPU): ~40 tok/s na Qwen3 1.7B i ~22 tok/s na Phi-4 Mini (2–3× szybciej od CPU). |
| **ANEMLL** (`Anemll/Anemll`) i **anemll-forge** (`Anemll/anemll-forge`) | Apple Silicon i iPhone (ANE) | Chunking grafu (1 GB iOS / 2 GB macOS), `IOSurface`, `anemll-profile`; w `forge`: 3-bit VQ + Hadamard + INT8 KV + drafter DFlash2 | W `anemll-forge` 27B Ternary-Bonsai-2.5 (2,15 bpw VQ) działa wyłącznie na M6 ANE przy 48K kontekstu na 16 GB RAM. |
| **maderix/ANE**, **autoresearch-ANE** (`ncdrone/autoresearch-ANE`) | Apple Silicon ANE (M4/M6) | Inżynieria wsteczna `_ANEClient`/`_ANECompiler`, `mil-hwx-compiler`, dynamiczne pakowanie wag w `IOSurface`, zero-copy GPU prefill -> ANE decode | Kod badawczy (MIT): niskie wykorzystanie w treningu (~5–9%), fallbacki CPU, ściana SRAM przy SEQ=1024. |
| **uzu** (`trymirai/uzu`) | Apple Silicon (Metal + MPSGraph) + eksperymentalnie Vulkan/Android | Autorski silnik w Ruście z wiązaniami Swift/Kotlin (`uniffi-rs`) | Wzorzec wieloplatformowego rdzenia w Ruście. |
| **MediaTek NeuroPilot / Neuron** (`MediaTek-NeuroPilot/tflite-neuron-delegate`, `KatayR/mediatek-npu-bridge`) | MediaTek Dimensity (MT6878, MT6989, MT6991) | Kompilacja AOT `.dla`/`.litertlm`, `sharedWeightsPaths`, `dlaPaths` hot-swap | Galaxy Tab S10+ (MT6989, Gemma3-1B): 115 ms TTFT, ~55 tok/s; kruchość wersji sterowników OEM w `/vendor/lib64`. |
| **Google-Tensor-Chips** (`qbnasasn/Google-Tensor-Chips`) | Google Tensor G2, G3, G4 | Bezpośredni dostęp do NPU DarWINN (C++ runner) | **Kluczowy wniosek**: DarWINN nie pomaga w dekodowaniu LLM (wspólna magistrala DRAM z CPU). |
| **MNN-LLM** (`alibaba/MNN`) | ARM CPU (asembler) + Metal/OpenCL/Vulkan + Hexagon DSP | Przeorganizowanie układu wag pod cache, kwantyzacja mieszana, hybrydowy storage DRAM-Flash | Alibaba: do 25,3× szybszy prefill i 7,1× szybsze dekodowanie vs starsze `llama.cpp`; wzorzec asemblera ARM (`sdot`/FP16). |
| **Cactus Engine** (`cactus-compute/engine`) | Smartfony i urządzenia noszone (ARM NEON) | `Cactus Kernels` (C++ ARM NEON SIMD), `Cactus Graph`, kwantyzacja codebook `CQ4`–`CQ2` | Brak ciężkich zależności, gotowe wiązania Kotlin/Swift/Rust/Flutter. |
| **T-MAC** (`microsoft/T-MAC`), **BitNet** (`microsoft/BitNet`), **lutmac** (`YASSERRMD/lutmac`), **vlut.cpp** (`Cipherxzc/vlut.cpp`) | ARM NEON (i x86 AVX2) | Tablice LUT (`TBL`), dekompozycja bit-plane, szybka transformata Walsha-Hadamarda (FWHT) | `bitnet.cpp`: 1,37×–5,07× szybciej na ARM CPU (-55–70% energii); `T-MAC`: do 4× wyższa przepustowość (2,8× e2e na 7B 2-bit). |
| **PowerInfer-2** (`Tiiny-AI/PowerInfer`) i **HeteroLLM** (SOSP 2025) | Smartfony (CPU + GPU + NPU + Flash UFS) | Klastry neuronów hot/cold, potok I/O-Compute z Flash, partycjonowanie tensorów | PowerInfer-2: 11,68 tok/s na TurboSparse-Mixtral-47B; wymaga modeli o wysokiej przewidywalnej rzadkości. |
| **TrueLarge-RT** (`nareshis21/Truelarge-RT`) | Android 4–8 GB RAM (NDK C++/Kotlin) | Turbo (`mlock`), Balanced (`mmap`), LBL (ping-pong + `madvise`) | Chroni przed LMKD; w LBL z Flash tempo spada do 0,1 tok/s (8B) — mechanizm anty-OOM, nie substytut RAM. |
| **calm** (`zeux/calm`), **yalm** (`andrewkchan/yalm`), **picolm** (`RightNow-AI/picolm`) | Projekty referencyjne (CUDA / CPU C11 NEON) | Minimalistyczne silniki od zera; `calm` ma `sol.ipynb` i kwant `gf4`; `picolm` ~2500 linii C11 | Najczystsze wzorce bazowej pętli transformera i metodyki Speed of Light. |

---

## 3. Anatomia sprzętowa Google Pixel 10a (Tensor G4)

| Podsystem | Specyfikacja Google Pixel 10a | Konsekwencje architektoniczne |
| :--- | :--- | :--- |
| **SoC** | Google Tensor G4 (`GS401` / `S5P9875`), Samsung 4 nm | Identyczny krzem jak w Pixelu 9/9a (nie G5). |
| **CPU (ARMv9.2-A)** | `1× Cortex-X4` @ 3,1 GHz + `3× Cortex-A720` @ 2,6 GHz + `4× Cortex-A520` @ 1,92–1,95 GHz | Potwierdzone SVE; brak SME. Dekodowanie wyłącznie na `1×X4 + 3×A720`. |
| **GPU** | ARM Mali-G715 MC7 (Valhall 4. gen.), 7 rdzeni @ 940 MHz, 1684 GFLOPS FP32 (~3,37 TFLOPS FP16) | Vulkan 1.3; sztywne `subgroupSize = 16`; **brak `VK_KHR_cooperative_matrix`**. |
| **RAM** | 8 GB LPDDR5X-8533 (64-bit), szczytowo **68,26 GB/s** | Wyższa magistrala niż A18 Pro (60,0 GB/s). Bezpieczny limit RSS procesu przed `lmkd`: **3,2–4,2 GB**. |
| **TPU (NPU)** | Google Tensor TPU 3. gen. (DarWINN) | Brak wsparcia w Google Tensor SDK Beta (tylko G5/G6); brak zysku w dekodowaniu LLM. |
| **Storage** | 128 / 256 GB UFS 3.1 | ~1,8–2,1 GB/s seq; zbyt wolna do gęstego dekodowania z dysku. |
| **System / Strony** | Android 16/17, **stronicowanie 16 KB** | Wymagane wyrównanie ELF i offsetów `mmap` do `16384` B. |
| **Termika** | Komora parowa + grafit; 81,6%–82,6% stabilności w 3DMark Wild Life Extreme | Lepiej niż Pixel 9a (76,4%), ale długie obciążenie nadal redukuje zegary (~65–77%). |

---

## 4. Model Roofline i budżet pamięci dla Pixela 10a

Założenia: szczyt magistrali **68,26 GB/s**, realistyczna ciągła przepustowość odczytu **40–52 GB/s** (59%–76% szczytu), czyste dekodowanie (`L = 1`, bez spekulacji). Punkt odniesienia ze stockowego `llama.cpp` z flagą SVE na Tensorze G4 to **12 tok/s** na Llama-3.2-3B-Q4_K_M.

| Klasa modelu | Kwantyzacja (efektywne bpw) | Rozmiar wag (GB) | Szczyt (68,3 GB/s) | Szacunek realny (40–52 GB/s) | Status w 8 GB RAM (LMKD) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **0,6B** (Qwen3-0.6B) | Q4_K_M / CQ2 / 1,58b | 0,36 / 0,17 / 0,13 | 187,7 / 404,5 / 520,1 | **110–143 / 237–308 / 305–396 tok/s** | Komfortowo (idealny drafter) |
| **1,0B** (Gemma 3 1B / Llama 3.2 1B) | Q4_K_M / CQ2 / 1,58b | 0,61 / 0,28 / 0,22 | 112,6 / 242,7 / 312,0 | **66–86 / 142–185 / 183–238 tok/s** | Komfortowo (`mlock` bezpieczny) |
| **1,7B** (Qwen3-1.7B) | Q4_K_M / CQ2 / 1,58b | 1,03 / 0,48 / 0,37 | 66,2 / 142,8 / 183,6 | **39–51 / 84–109 / 108–140 tok/s** | Komfortowo |
| **2,0B** (Gemma 4 E2B active) | Q4_K_M / CQ2 / 1,58b | 1,21 / 0,56 / 0,44 | 56,3 / 121,4 / 156,0 | **33–43 / 71–92 / 91–119 tok/s** | Komfortowo |
| **3,0B** (Llama 3.2 3B) | Q4_K_M / CQ2 / 1,58b | 1,82 / 0,84 / 0,66 | 37,5 / 80,9 / 104,0 | **22–29 / 47–62 / 61–79 tok/s** | Komfortowo (KV INT8/INT4) |
| **3,8–4,0B** (Qwen3-4B / Phi-4-mini) | Q4_K_M / CQ2 / 1,58b | 2,30 / 1,07 / 0,83 | 29,6 / 63,9 / 82,1 | **17–23 / 37–49 / 48–63 tok/s** | Komfortowo (Q4 z kontrolą KV) |
| **7,0B** (Qwen / Llama 7–8B) | Q4_K_M / CQ2 / 1,58b | 4,24 / 1,97 / 1,53 | 16,1 / 34,7 / 44,6 | **9–12 / 20–26 / 26–34 tok/s** | **Q4: OOM/LMKD**; CQ2/1,58b: OK |

### Budżet KV Cache (model 3B GQA: 28 warstw, 8 głów KV, `head_dim = 128`)
- **FP16**: 2K = 224 MiB | 4K = 448 MiB | 8K = 896 MiB | 16K = 1792 MiB
- **INT8**: 2K = 112 MiB | 4K = 224 MiB | 8K = 448 MiB | 16K = 896 MiB
- **INT4**: 2K = 56 MiB | 4K = 112 MiB | 8K = 224 MiB | 16K = 448 MiB

### Faza Prefill (ograniczona obliczeniowo)
- **CPU (`1×X4 + 3×A720`, INT8 `i8mm`, ~400–650 GOPS eff.)**: ~67–108 tok/s (3B), ~200–325 tok/s (1B).
- **GPU (Mali-G715 MC7, FP16, ~0,9–1,5 TFLOPS eff.)**: ~150–250 tok/s (3B), ~450–750 tok/s (1B).

---

## 5. Kluczowe repozytoria referencyjne
1. `https://github.com/zeux/calm` & `https://github.com/RightNow-AI/picolm` — minimalistyczne silniki, format binarny, `sol.ipynb`.
2. `https://github.com/microsoft/T-MAC` & `https://github.com/YASSERRMD/lutmac` — kernele LUT ARM NEON (`TBL`), bit-plane, FWHT.
3. `https://github.com/cactus-compute/engine` — separacja grafu i kerneli NEON SIMD, kwantyzacja codebook `CQ2`–`CQ4`.
4. `https://github.com/alibaba/MNN` — przepakowywanie wag pod cache, asembler ARM (`sdot`/FP16), `llm_bench`.
5. `https://github.com/nareshis21/Truelarge-RT` — zarządzanie pamięcią `mmap`/`madvise`/`mlock` pod Android LMKD.
6. `https://github.com/qbnasasn/Google-Tensor-Chips` — analiza DarWINN TPU na Tensor G2–G4.
7. `https://github.com/ggml-org/llama.cpp` — referencja KleidiAI (`i8mm`/SVE) oraz obejść Mali-G715 w `ggml-vulkan`.
8. `https://github.com/Anemll/anemll-forge`, `https://github.com/Niko1221/Strata`, `https://github.com/ashhart/TensorFold` — techniki VQ, cache ekspertów MoE, spekulacja DFlash/MTP i weryfikacja bit-exact.
