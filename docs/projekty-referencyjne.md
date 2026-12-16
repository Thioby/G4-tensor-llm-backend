# Projekty referencyjne

Katalog repozytoriów z raportu, uporządkowany według przydatności dla silnika pod Pixela 10a. Istnienie, liczbę gwiazdek i datę ostatniego pusha sprawdziłem przez API GitHuba 16 grudnia 2026. Opisy technik i wyniki pochodzą z raportu Gemini (deklaracje autorów, niezweryfikowane), chyba że zaznaczono inaczej. Pełne omówienie i ponad 200 pozostałych linków są w [raporcie](zrodla/raport-deep-research.md).

## Kolejność czytania

Sześć kroków pokrywających cały stos:

1. `zeux/calm`, `andrewkchan/yalm`, `RightNow-AI/picolm` — pętla transformera od zera, prosty format wag, metoda wyznaczania sufitu wydajności.
2. `microsoft/T-MAC`, `YASSERRMD/lutmac`, `OpenBitSys/vlut.cpp` — kernele tablicowe na NEON.
3. `cactus-compute/engine` — rozdział grafu od kerneli, kwanty kodowe 2–4 bity.
4. `alibaba/MNN` — przepakowanie wag pod cache, asembler ARM, `llm_bench`.
5. `nareshis21/Truelarge-RT` — `mmap`, `madvise`, `mlock` pod Androida i `lmkd`.
6. `ggml-org/llama.cpp` (KleidiAI, `ggml-vulkan`) oraz `xThr45hx-npu/pixel-tensor-npu` — punkt odniesienia i jedyne pomiary na Tensor G4.

## Bezpośrednio przydatne

### Minimalne silniki od zera

| Repozytorium | ★ | Ostatni push | Co wziąć |
| --- | --- | --- | --- |
| [zeux/calm](https://github.com/zeux/calm) | 644 | 2025-05-29, archiwum | Format `.calm`, arkusz `sol.ipynb` z rachunkiem sufitu, kwant `gf4` |
| [andrewkchan/yalm](https://github.com/andrewkchan/yalm) | 611 | 2025-09-13 | Czytelna pętla w C++, wbudowany benchmark |
| [RightNow-AI/picolm](https://github.com/RightNow-AI/picolm) | 2219 | 2026-02-22, archiwum | ~2500 linii C11 z NEON-em |
| [JonPark0/krafla](https://github.com/JonPark0/krafla) | 3 | 2026-12-07 | Przenośny silnik C11 na CPU; z listy źródeł niewykorzystanych w raporcie |

### Kernele niskobitowe na CPU

| Repozytorium | ★ | Ostatni push | Co wziąć |
| --- | --- | --- | --- |
| [microsoft/T-MAC](https://github.com/microsoft/T-MAC) | 1012 | 2026-12-04 | Tablice LUT, dekompozycja na płaszczyzny bitowe, instrukcja `TBL`; moduł `t-man` przenosi LUT na NPU Snapdragona |
| [microsoft/BitNet](https://github.com/microsoft/BitNet) | 42 877 | 2026-07-27 | `bitnet.cpp`, modele 1,58-bitowe jako źródło wag |
| [YASSERRMD/lutmac](https://github.com/YASSERRMD/lutmac) | 8 | 2025-12-29 | Kernele bit-serial, transformata Walsha-Hadamarda przeciw wartościom odstającym |
| [OpenBitSys/vlut.cpp](https://github.com/OpenBitSys/vlut.cpp) | 30 | 2026-11-28 | Wektorowe LUT, MobiSys 2026 (w raporcie jeszcze pod `Cipherxzc/vlut.cpp`) |
| [cactus-compute/engine](https://github.com/cactus-compute/engine) | 6210 | 2026-12-03 | Kernele NEON, kwanty CQ4–CQ2, wiązania Kotlin/Swift/Rust/Flutter |
| [cactus-compute/cactus](https://github.com/cactus-compute/cactus) | 15 481 | 2026-11-29 | Warstwa aplikacyjna nad silnikiem |

### Pamięć, układ wag, Android

| Repozytorium | ★ | Ostatni push | Co wziąć |
| --- | --- | --- | --- |
| [alibaba/MNN](https://github.com/alibaba/MNN) | 16 792 | 2026-12-16 | Przepakowanie wag, asembler `sdot`/FP16, hybryda DRAM–Flash, `llm_bench` |
| [nareshis21/Truelarge-RT](https://github.com/nareshis21/Truelarge-RT) | 15 | 2026-02-21 | Trzy tryby pamięci (mlock, mmap, strumieniowanie warstw) z progami |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | 139 366 | 2026-12-16 | Bazowy punkt odniesienia; KleidiAI (`i8mm`, SVE); obejścia dla Mali w `ggml-vulkan` |
| [Tiiny-AI/PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | 9917 | 2026-05-11 | Neurony gorące i zimne, potok odczytu z Flash; wymaga modeli o przewidywalnej rzadkości |
| [OswaldHe/HeteroLLM](https://github.com/OswaldHe/HeteroLLM) | 10 | 2026-12-13 | Repozytorium o tej samej nazwie co praca SOSP 2025 o podziale tensorów między CPU, GPU i NPU; opis mówi o ICML 2026, więc powiązanie z tą pracą wymaga sprawdzenia |

### Google Tensor

| Repozytorium | ★ | Ostatni push | Co wziąć |
| --- | --- | --- | --- |
| [qbnasasn/Google-Tensor-Chips](https://github.com/qbnasasn/Google-Tensor-Chips) | 15 | 2026-11-20 | Dostęp do NPU na G2–G4, pomiar NPU kontra CPU, bazowe wyniki llama.cpp bez roota |
| [xThr45hx-npu/pixel-tensor-npu](https://github.com/xThr45hx-npu/pixel-tensor-npu) | 1 | 2026-12-11 | Runtime NPU dla G6 i G4, protokół `ioctl`, pomiary ciągłe i termiczne, obserwacje o zarządcy częstotliwości |

Oba omówione w [sciezka-npu.md](sciezka-npu.md) na podstawie ich README.

## Wzorce z innych układów

Nie do bezpośredniego użycia na Tensor G4, ale z pomysłami wartymi przeniesienia.

### Qualcomm Snapdragon

| Repozytorium | ★ | Ostatni push | Pomysł |
| --- | --- | --- | --- |
| [UbiquitousLearning/mllm](https://github.com/UbiquitousLearning/mllm) | 1655 | 2026-12-14 | `llm.npu`: prompt cięty na stałe bloki ze wspólnym grafem, wartości odstające liczone osobno na CPU |
| [avisre/snapdragon-npu-llm](https://github.com/avisre/snapdragon-npu-llm) | 23 | 2026-06-15 | NPU na „niewspieranym" Snapdragonie 8 Gen 1; przykład, jak słabo wypada ogólny backend GPU |
| [haozixu/llama.cpp-npu](https://github.com/haozixu/llama.cpp-npu) | 100 | 2025-12-16 | Backend Hexagon dla llama.cpp, obejście 32-bitowej przestrzeni adresowej przez wiele sesji |
| [ara142/llama-cpp-hexagon-npu](https://github.com/ara142/llama-cpp-hexagon-npu) | 1 | 2026-03-31 | Jak dopisać brakujący operator ręcznymi intrynsekami |
| [qualcomm/GenieX](https://github.com/qualcomm/GenieX) | 8609 | 2026-12-16 | Oficjalny runtime Qualcomma |
| [bpbonker/npurun](https://github.com/bpbonker/npurun) | 37 | 2026-07-23 | Rust FFI do Genie, cofanie bufora KV |
| [mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) | 23 467 | 2026-12-12 | Kompilacja pod konkretny SoC przez TVM |
| [PocketOrca/PocketOrca-LLM](https://github.com/PocketOrca/PocketOrca-LLM) | 81 | 2026-12-10 | Strumieniowanie ekspertów MoE |

### Apple

| Repozytorium | ★ | Ostatni push | Pomysł |
| --- | --- | --- | --- |
| [Anemll/Anemll](https://github.com/Anemll/Anemll) | 1718 | 2026-10-31 | Dzielenie grafu na fragmenty pod limity akceleratora |
| [Anemll/anemll-forge](https://github.com/Anemll/anemll-forge) | 83 | 2026-12-15 | Kwantyzacja wektorowa 3-bit, rotacje Hadamarda, bufor KV w INT8, drafter |
| [Anemll/anemll-profile](https://github.com/Anemll/anemll-profile) | 38 | 2026-04-09 | Profiler wykrywający operatory spadające na CPU |
| [maderix/ANE](https://github.com/maderix/ANE) | 7334 | 2026-03-10 | Inżynieria wsteczna prywatnego API akceleratora; uczciwy opis ograniczeń |
| [maderix/mil-hwx-compiler](https://github.com/maderix/mil-hwx-compiler) | 23 | 2026-09-03 | Własny kompilator programów akceleratora |
| [ncdrone/autoresearch-ANE](https://github.com/ncdrone/autoresearch-ANE) | 59 | 2026-03-17 | Prefill na GPU, dekodowanie na akceleratorze bez kopiowania |
| [trymirai/uzu](https://github.com/trymirai/uzu) | 3653 | 2026-12-16 | Silnik od zera w Ruście z wiązaniami Swift/Kotlin; kontrprzykład dla wyboru C++ |

### MediaTek, Samsung, pozostałe

| Repozytorium | ★ | Ostatni push | Pomysł |
| --- | --- | --- | --- |
| [MediaTek-NeuroPilot/tflite-neuron-delegate](https://github.com/MediaTek-NeuroPilot/tflite-neuron-delegate) | 55 | 2025-12-08 | Oficjalny delegat NPU |
| [KatayR/mediatek-npu-bridge](https://github.com/KatayR/mediatek-npu-bridge) | 0 | 2026-11-09 | NPU z nieuprzywilejowanej aplikacji |
| [alpharomercoma/poco-phone-ai-training](https://github.com/alpharomercoma/poco-phone-ai-training) | 1 | 2026-07-13 | Raport z pułapek sterowników OEM; współdzielenie wag między grafem prefillu i dekodowania |
| [timmyy123/LLM-Hub](https://github.com/timmyy123/LLM-Hub) | 694 | 2026-12-13 | Bezpośrednie shadery Vulkana jako obejście wadliwych sterowników |

### Silniki desktopowe z wpisu, od którego zaczęła się rozmowa

| Repozytorium | ★ | Ostatni push | Pomysł |
| --- | --- | --- | --- |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | 64 543 | 2026-12-16 | Cache gorących ekspertów MoE, synchronizacja CPU–GPU bez sterownika, spekulacja MTP |
| [ashhart/TensorFold](https://github.com/ashhart/TensorFold) | 2765 | 2026-12-16 | Równoległa weryfikacja draftów z gwarancją identyczności bitowej |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) | 7529 | 2026-12-16 | Silnik pod jedną architekturę GPU |

## Ekosystem i listy

| Repozytorium | ★ | Ostatni push | Po co |
| --- | --- | --- | --- |
| [google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT) | 3705 | 2026-12-16 | Oficjalna droga Google; zgłoszenia o NPU na Pixelach |
| [google-ai-edge/LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | 7081 | 2026-12-16 | Runtime LLM od Google |
| [google-ai-edge/gallery](https://github.com/google-ai-edge/gallery) | 25 749 | 2026-12-16 | Aplikacja demonstracyjna, punkt odniesienia dla użytkownika |
| [a-ghorbani/pocketpal-ai](https://github.com/a-ghorbani/pocketpal-ai) | 10 438 | 2026-12-16 | Popularna aplikacja na llama.cpp; źródło benchmarków społeczności |
| [stevelaskaridis/awesome-mobile-llm](https://github.com/stevelaskaridis/awesome-mobile-llm) | 422 | 2026-12-02 | Lista prac i projektów |
| [jeho-lee/Awesome-On-Device-AI-Systems](https://github.com/jeho-lee/Awesome-On-Device-AI-Systems) | 196 | 2026-11-29 | Lista prac systemowych |

## Prace naukowe przywołane w raporcie

- **llm.npu** — „Fast On-device LLM Inference with NPUs", ASPLOS 2025.
- **T-MAC** — „CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge".
- **MNN-LLM** — „A Generic Inference Engine for Fast Large Language Model Deployment on Mobile Devices".
- **PowerInfer-2** — „Fast Large Language Model Inference on a Smartphone".
- **HeteroLLM** — arXiv:2501.14794, SOSP 2025.
- **PMR** — „Fast Application Response via Parallel Memory Reclaim on Mobile Devices", USENIX ATC 2025 (zachowanie odzyskiwania pamięci w Androidzie).

Linki do wszystkich są na liście źródeł w [raporcie](zrodla/raport-deep-research.md#źródła-wykorzystane-w-raporcie).
