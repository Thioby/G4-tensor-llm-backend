> [!note] Pochodzenie
> Pełny raport Gemini Deep Research „Dedykowane Silniki LLM na Smartfony" z 15 grudnia 2026, wyciągnięty z rozmowy
> „Silniki LLM dla Pixel 10a" i przekonwertowany do Markdowna (tabele, wzory, przypisy i linki zachowane; dziennik
> rozumowania modelu pominięty). Treść jest dziełem modelu i nie była redagowana — ocena wiarygodności i poprawki
> są w [analizie rozmowy](../analiza-rozmowy.md).

# Dedykowane silniki LLM dla procesorów mobilnych: katalog projektów i architektura silnika pod Google Pixel 10a

Trend tworzenia wąsko wyspecjalizowanych silników inferencyjnych pisanych stricte pod jeden układ krzemowy — regularnie opisywany pod koniec 2026 roku przez Davida Hendricksona (`@TeksEdge`) — wynika z bezpośredniej walki o fizyczną przepustowość pamięci, z którą uniwersalne biblioteki nie radzą sobie optymalnie[^1]. Bezpośrednia treść wskazanego wpisu z 14 grudnia 2026 roku na platformie X nie była możliwa do odczytania z powodu blokad dostępu serwisu[^4], jednak pozostałe materiały tego autora z ostatnich miesięcy rysują spójny obraz zjawiska: od **TritFabric** (gdzie według pomiarów autora 12-letni procesor i7 wsparty używaną płytką FPGA Microsoft 1768 za ok. 50 USD generuje 20,9–30,4 tok/s na trójwartościowym Qwen4-35B-A3B), przez **Basalt** (`jesdga95/basalt`, pod architekturę Blackwell) i **Lucebox-hub** (strojony pod konkretny kwant 4-bitowy i pojedynczego RTX 3090/Blackwell z DFlash), po jednoosobowe silniki **TensorFold** (`ashhart/TensorFold`) oraz **Strata** (`Niko1221/Strata`)[^1]. W latach 2024–2026 ta sama fala objęła smartfony, gdzie fundamentalne różnice między Qualcomm Hexagon, Apple Neural Engine (ANE), MediaTek MDLA, Samsung Xclipse i Google DarWINN skłoniły inżynierów do porzucenia ogólnych abstrakcji na rzecz kodu dopasowanego do konkretnego krzemu.

Zanim rozpoczniesz prace nad własnym silnikiem dla **Google Pixel 10a**, musisz oprzeć projekt na dwóch kluczowych faktach sprzętowo-programowych, które całkowicie zmieniają dobór akceleratora. Po pierwsze, wbrew wcześniejszej praktyce serii „a”, wydany w marcu 2026 roku Pixel 10a **nie korzysta z układu Tensor G5**, lecz z zeszłorocznego **Google Tensor G4** (litografia Samsung 4 nm, 8 GB RAM LPDDR5X o szczytowej przepustowości 68,2 GB/s, GPU ARM Mali-G715 MC7, pamięć UFS 3.1)[^7]. Po drugie, ogłoszone w maju 2026 roku oficjalne **Google Tensor SDK Beta** dla LiteRT obsługuje wyłącznie **Tensor G5 i G6** (flagową linię Pixel 10), z pominięciem G4, a niezależny projekt inżynierii wstecznej NPU DarWINN (`qbnasasn/Google-Tensor-Chips`) wykazał na układach G2–G4, że jednostka TPU współdzieli magistralę LPDDR5/5X z CPU i nie przyspiesza ograniczonej pamięcią fazy dekodowania LLM[^13].

W rezultacie najbardziej racjonalny silnik dedykowany pod Pixela 10a nie powinien inwestować czasu w obchodzenie zamkniętego TPU do generowania tokenów, lecz maksymalnie wykorzystać **hybrydę 4 wydajnych rdzeni CPU ARMv9.2-A (`1× Cortex-X4 + 3× Cortex-A720`) z kernelami NEON LUT / SVE / `i8mm` oraz GPU Mali-G715 MC7 przez Vulkan 1.3** (ze sztywnym `subgroupSize = 16` i bez rozszerzenia `VK_KHR_cooperative_matrix`), zaprojektowaną ściśle pod bezpieczny budżet ok. 3,2–4,2 GB pamięci RAM przed interwencją Androidowego demona `lmkd`[^8]. Poniższy przegląd gromadzi najszerszy zestaw otwartych projektów mobilnych na różne procesory telefonów jako bezpośrednie źródła kodu i technik, a następnie przekłada je na analizę roofline oraz praktyczny plan budowy silnika dla Pixela 10a.

## Dlaczego powstają silniki pod jeden procesor: fizyka magistrali i granice uniwersalności

Niezależnie od platformy sprzętowej, w fazie autoregresyjnego dekodowania każdy silnik LLM podlega prostemu ograniczeniu przepustowości pamięci (modelowi roofline), przytaczanemu m.in. w analizie porównawczej silników TensorFold i Strata[^2]:

$\text{tok/s} \le \frac{B_{\text{eff}}}{D_{\text{weights}} + D_{\text{KV}}} \cdot L$

W tym równaniu $B_{\text{eff}}$ oznacza efektywną, rzeczywiście osiąganą przepustowość odczytu pamięci, $D_{\text{weights}} + D_{\text{KV}}$ to wolumen wag i bufora KV wczytywany podczas jednego przejścia w przód (forward pass), a $L$ wyraża liczbę zatwierdzonych tokenów na przejście ($L = 1$ przy zwykłym dekodowaniu, $L > 1$ przy spekulacji n-gramowej, MTP lub blokowej dyfuzji DFlash)[^2]. Uniwersalne środowiska wykonawcze, takie jak domyślna konfiguracja `llama.cpp`, płacą podatek za przenośność na każdej z tych trzech zmiennych jednocześnie. Po stronie $B_{\text{eff}}$ tracą przepustowość przez brak przepakowania wag pod konkretną hierarchię pamięci podręcznej, angażowanie powolnych rdzeni energooszczędnych (np. Cortex-A520) opóźniających bariery wątków oraz ogólne shadery GPU niedopasowane do natywnej szerokości podgrupy (subgroup) mobilnej grafiki[^18]. Po stronie $D_{\text{weights}}$ dominują formaty 4-bitowe wymagające kosztownej dekwantyzacji w locie zamiast bezmnożeniowych obliczeń tablicowych (LUT) dla 1,58–2,5 bita lub kwantyzacji wektorowej (VQ)[^22]. Po stronie $L$ rzadko integrują deterministyczną weryfikację równoległą z lekkim draftingiem strojonym pod profil pamięci konkretnego układu[^1].

Niszowe silniki desktopowe z końca 2026 roku dobrze ilustrują skalę zysku z pociągnięcia tych trzech dźwigni. W **TritFabric** sam kod CPU bez płytki FPGA osiąga według pomiarów autora 15,30 tok/s przy kontekście 64K wobec 5,00 tok/s w `llama.cpp` przy 32K, a dodanie taniego FPGA i spekulacji n-gramowej podnosi ten wynik do 30,35 tok/s[^1]. Z kolei **Strata** (`Niko1221/Strata`, C++/CUDA/Metal) łączy adaptacyjny cache gorących ekspertów MoE (podnoszący trafienia w VRAM z 50% do 72% przy kontekście 4K), synchronizację CPU-GPU przez „doorbell” w przypiętej pamięci bez czekania na sterownik, ręcznie napisane kernele AVX-512 VNNI dla przepakowanego formatu `Q2_0` oraz spekulację MTP (zysk 1,6×–1,8× według pracy autorów)[^2]. Natomiast **TensorFold** (`ashhart/TensorFold`, pisany głównie w języku Zig dla Metal, CUDA i Vulkan) wykorzystuje równoległe tory weryfikacji draftów z gwarancją identyczności bitowej z dekodowaniem szeregowym — przy czym niezależna analiza magistrali pamięci zwraca uwagę, że deklarowane 120 tok/s na 27B MLX 4-bit przy 569 GB/s wymaga realnie ponad 3 zatwierdzonych tokenów na przejście[^2]. Na smartfonach ta sama fizyka dochodzi do głosu jeszcze ostrzej, ponieważ dochodzą ograniczenia zunifikowanej magistrali LPDDR5X, heterogeniczności rdzeni CPU/GPU/NPU, ciasnego budżetu termicznego oraz agresywnych mechanizmów zabijania procesów (Android LMKD i iOS Jetsam)[^19].

## Katalog dedykowanych silników LLM na procesory mobilne

Otwarte projekty z lat 2024–2026 dzielą się na pięć ścieżek producentów układów mobilnych (Qualcomm, Apple, MediaTek, Samsung, Google Tensor) oraz szóstą, szczególnie istotną dla projektu na Pixela 10a: niezależne, minimalistyczne silniki pisane od zera w C, C++ lub Ruście wokół kerneli SIMD/LUT i niestandardowego zarządzania pamięcią. Poniższa tabela zestawia kluczowe repozytoria i publikacje wraz z ich architekturą i zastrzeżeniami dotyczącymi źródeł pomiarów.

| Projekt / Repozytorium | Docelowy procesor / akcelerator | Główne techniki i mechanizmy | Raportowane wyniki i zastrzeżenia metodologiczne |
| --- | --- | --- | --- |
| **llm.npu** (`UbiquitousLearning/mllm`)[^28] | Qualcomm Snapdragon (Hexagon NPU przez QNN) + CPU/GPU | Chunk-sharing graph, *shadow outlier execution* (outliery liczone na CPU/GPU), *out-of-order subgraph execution* | Praca ASPLOS 2025: >1000 tok/s prefill dla modeli rzędu mld parametrów; 7,3×–18,4× szybciej od CPU, 1,9×–59,5× mniej energii przy <1% straty dokładności vs FP16[^28] |
| **snapdragon-npu-llm** (`avisre/snapdragon-npu-llm` + artefakty `K9FxNa`)[^20] | Snapdragon 8 Gen 1 (Hexagon v69 / SM8450) | ExecuTorch QNN backend + prekompilowany `.pte` + `libQnnHtpV69Skel.so` na uznawanym za niewspierany cDSP | OnePlus 10 Pro (pomiar społeczności): 31,3 tok/s i 107 ms TTFT (Qwen3-0.6B) na NPU; dla porównania na Llama-3.2-1B Q4_0 CPU osiągało 12,0 tok/s, a Adreno 730 OpenCL tylko 1,65 tok/s[^20] |
| **T-MAN** (`microsoft/T-MAC`, moduł `t-man`)[^30] | Snapdragon 8 Gen 3 (Hexagon NPU) | Kwantyzacja LUT przeniesiona w całości na NPU (KV Cache Mode, bez obciążania CPU i GPU) | Pomiar autorów (Microsoft): do 50 tok/s na BitNet-2B-4T (2× szybciej niż CPU T-MAC) i 1,4× szybciej niż QNN na Llama-3.1-8B; faza prefill pozostaje na razie wolna[^30] |
| **llama.cpp-npu** (`haozixu/llama.cpp-npu`), **llama-cpp-hexagon-npu** (`ara142/...`), **ggml-hexagon**[^31] | Snapdragon 8 Gen 2+ (HTP v73+) oraz Snapdragon X Elite | Backend `ggml-hexagon`, ręczne intrynseki wektorowe HVX (pierwszy kernel DeltaNet dla Qwen3.5), obejście 32-bitowej przestrzeni adresowej cDSP (~3,5 GB na sesję) przez wielokrotne sesje `HTP0:0`/`HTP0:1` | Natywne GGUF na Hexagon DSP; dla modeli <2B na Snapdragon X główną przewagą NPU nad szybkim CPU Oryon jest energooszczędność, nie surowa prędkość[^31] |
| **Qualcomm GenieX** (`qualcomm/GenieX`) i **npurun** (`bpbonker/npurun`)[^34] | Qualcomm Hexagon NPU (smartfony i Snapdragon X) | Natywne Rust FFI do Genie SDK, KV-cache rewind, automatyczne przełączanie multi-graph (`enable-graph-switching`) | W testach `npurun` na sprzęcie samo włączenie przełączania grafów podbiło Qwen3-4B z 0,6 tok/s do 14,9 tok/s na 45-TOPS Hexagon NPU[^34] |
| **MLC-LLM** (`mlc-ai/mlc-llm`) i **PocketOrca-LLM** (`PocketOrca/PocketOrca-LLM`)[^36] | Qualcomm Snapdragon (Hexagon NPU / Adreno OpenCL / CPU), iOS, WebGPU | MLC: kompilator TVM generujący kod per SoC. PocketOrca: dobór 1 z 3 silników per kwant + streaming ekspertów MoE (klasa 35B) | Niezależny test Android 2026 (PromptQuorum): MLC Chat osiąga na Galaxy S25 Ultra (SD 8 Elite NPU) ~40 tok/s na Qwen3 1.7B i ~22 tok/s na Phi-4 Mini (2–3× szybciej od CPU)[^36] |
| **ANEMLL** (`Anemll/Anemll`) i **anemll-forge** (`Anemll/anemll-forge`)[^22] | Apple Silicon i iPhone (Apple Neural Engine — ANE) | Dzielenie grafu (1 GB iOS / 2 GB macOS), `IOSurface`, profiler `anemll-profile`; w `forge`: 3-bit VQ MLP + Hadamard + GPTQ/QAT + INT8 KV (32,25 KiB/tok) + drafter DFlash2 | Pełny pipeline HF→CoreML/Core AI; w `anemll-forge` 27B Ternary-Bonsai-2.5 (2,15 bpw VQ + LoRA) działa wyłącznie na M6 ANE (0 B GPU) przy 48K kontekstu na 16 GB RAM[^22] |
| **maderix/ANE**, **autoresearch-ANE** (`ncdrone/autoresearch-ANE`), **coreml-llm-cli**, **ane-speculative-decoding**[^42] | Apple Silicon ANE (M4/M6) | Inżynieria wsteczna prywatnych API `_ANEClient`/`_ANECompiler`, kompilator `mil-hwx-compiler`, dynamiczne pakowanie wag w `IOSurface` (bez rekompilacji), zero-copy GPU prefill → ANE decode | Kod badawczy (MIT): autor `maderix` uczciwie zastrzega niskie wykorzystanie szczytowe w treningu (~5–9%) i fallbacki CPU dla operacji element-wise; ujawnia ścianę SRAM przy SEQ=1024[^42] |
| **uzu** (`trymirai/uzu`)[^46] | Apple Silicon (Metal + MPSGraph) + eksperymentalnie Vulkan/Android | Autorski silnik od zera w języku Rust z wiązaniami Swift/Kotlin (`uniffi-rs`), Python i TypeScript | Twórcy deklarują (Show HN) wyższą prędkość od `llama.cpp` w ich scenariuszach na Apple Silicon; wzorzec wieloplatformowego rdzenia w Ruście[^46] |
| **MediaTek NeuroPilot / Neuron** (`MediaTek-NeuroPilot/tflite-neuron-delegate`, `KatayR/mediatek-npu-bridge`)[^49] | MediaTek Dimensity (APU/MDLA: MT6878, MT6989, MT6991) | Kompilacja AOT do `.dla`/`.litertlm`, współdzielenie wag prefill/decode (`sharedWeightsPaths`), hot-swap kontekstu (`dlaPaths`), kompilacja `libLiteRtDispatch_MediaTek.so` ze źródeł | Test społeczności na Galaxy Tab S10+ (MT6989, Gemma3-1B): 115 ms TTFT, 48 tokenów w 867 ms (~55 tok/s); na MT6991 MDLA 5.5 ma 7 MB L1 i wspiera INT8/INT16/FP16 z Termuxa[^50] |
| **Google-Tensor-Chips** (`qbnasasn/Google-Tensor-Chips`)[^15] | Google Tensor G2 (Pixel 7), G3 (Pixel 8), G4 (Pixel 9 Pro XL) | Bezpośredni dostęp do NPU DarWINN poprzez inżynierię wsteczną (C++ runner, API buforów) | **Kluczowy wniosek dla Pixela 10a:** pomiary na G2 i G3 (bez zmian w G4) pokazują, że DarWINN nie pomaga w dekodowaniu LLM (wspólna magistrala LPDDR5 z CPU)[^15] |
| **MNN-LLM** (`alibaba/MNN`)[^21] | ARM CPU (ręczny asembler) + Metal/OpenCL/Vulkan + Hexagon DSP (od v3.6.1) | Przeorganizowanie układu danych pod sprzęt, kwantyzacja mieszana, hybrydowy storage DRAM-Flash | Raporty autorów (Alibaba): do 25,3× szybszy prefill i 7,1× szybsze dekodowanie vs starsze `llama.cpp` (2,8×/1,7× vs MLC-LLM); MNN-Pocket 173 MB W4A16 osiąga 350 tok/s na iPhone 18 Pro[^55] |
| **Cactus Engine** (`cactus-compute/engine`, `cactus-compute/cactus`)[^23] | Smartfony i urządzenia noszone (ARM NEON) | Własne kernele C++ ARM NEON SIMD (`Cactus Kernels`), graf `Cactus Graph`, kwantyzacja rotacyjno-kodowa 4–1 bit (`CQ4`/`CQ3.26`/`CQ2.54`/`CQ2`) | Brak ciężkich zależności, gotowe wiązania Kotlin/Swift/Rust/Flutter, wysoka gęstość na urządzeniach z małym RAM-em[^23] |
| **T-MAC** (`microsoft/T-MAC`), **BitNet** (`microsoft/BitNet`), **lutmac** (`YASSERRMD/lutmac`), **vlut.cpp** (`Cipherxzc/vlut.cpp`)[^24] | Procesory ARM NEON (i x86 AVX2) | Mnożenie macierzy przez tablice LUT bez dekwantyzacji, dekompozycja bit-plane, szybka transformata Walsha-Hadamarda (FWHT) | Wyniki autorów (Microsoft): `bitnet.cpp` przyspiesza ARM CPU o 1,37×–5,07× przy 55,4%–70,0% mniejszym zużyciu energii; `T-MAC` daje do 4× wyższą przepustowość (2,8× e2e na 7B 2-bit)[^24] |
| **PowerInfer-2** (`Tiiny-AI/PowerInfer`) i **HeteroLLM** (SOSP 2025, arXiv:2501.14794)[^26] | Smartfony (CPU + GPU + NPU + Flash UFS) | PowerInfer-2: klastry neuronów hot/cold, potok I/O-Compute z Flash, NPU prefill + CPU decode. HeteroLLM: partycjonowanie tensorów i szybka synchronizacja | PowerInfer-2 (autorzy): 11,68 tok/s na TurboSparse-Mixtral-47B (4B aktywnych) i ~40% mniej RAM dla 7B; **zastrzeżenie:** wymaga modeli o wysokiej przewidywalnej rzadkości (modyfikacja standardowych SwiGLU)[^63] |
| **TrueLarge-RT** (`nareshis21/Truelarge-RT`)[^66] | Android 4–8 GB RAM (NDK C++/Kotlin) | Tryby Turbo (`mlock`), Balanced (`mmap`) i LBL (strumieniowanie warstw z prefetchingiem 3–5 warstw, ping-pong i `madvise`) | Eliminuje ubijanie przez Android LMKD (według testów autora), ale w trybie LBL ze storage tempo spada do 0,1 tok/s (8B) i 0,04 tok/s (70B) — to wzorzec stabilności RAM, nie szybkiego dekodowania z Flash[^66] |
| **calm** (`zeux/calm`), **yalm** (`andrewkchan/yalm`), **picolm** (`RightNow-AI/picolm`)[^68] | Projekty referencyjne (CUDA / CPU C11 NEON) | Minimalistyczne silniki od zera bez zewnętrznych frameworków; `calm` zawiera arkusz *Speed of Light* (`sol.ipynb`) i kwant `gf4`; `picolm` to ok. 2500 linii C11 (zarchiwizowany 7 XII 2026) | Najczystsze wzorce bazowej architektury pętli transformera i narzędzi pomiaru magistrali na start własnego silnika[^68] |

### Qualcomm Snapdragon: od prywatnego SDK QNN do własnych intrynseków HVX na DSP

Największa koncentracja niskopoziomowych eksperymentów mobilnych dotyczy układów Qualcomm, ponieważ procesor **Hexagon NPU (cDSP/HTP)** doczekał się zarówno półotwartej ścieżki wykonawczej (QNN/Genie/GenieX), jak i bezpośrednich narzędzi kompilacji w `ggml-hexagon`[^31]. Fundamentem tej kategorii jest praca **llm.npu** (`UbiquitousLearning/mllm`, ASPLOS 2025), w której autorzy zdiagnozowali, dlaczego proste przeniesienie LLM-a na mobilne NPU zawodzi: sztywne kompilatory NPU nie tolerują zmiennych długości promptu, a wartości odstające (outliery) w aktywacjach niszczą precyzję INT8[^28]. Rozwiązanie polegało na cięciu promptu w stałe bloki ze współdzielonym grafem (*chunk-sharing*), wycinaniu kanałów odstających do równoległego policzenia na CPU/GPU (*shadow outlier execution*) oraz szeregowaniu podgrafów poza kolejnością, co pozwoliło po raz pierwszy przekroczyć 1000 tok/s w fazie prefill na komercyjnym smartfonie[^28]. Z kolei repozytorium **avisre/snapdragon-npu-llm** (wykorzystujące prekompilowane artefakty `K9FxNa` pod ExecuTorch QNN) pokazało, że nawet starszy Snapdragon 8 Gen 1 (Hexagon v69 z 8 MB VTCM i bez kwantyzacji blokowej 16a4w) potrafi generować 31,3 tok/s na Qwen3-0.6B — ujawniając przy okazji, jak zdradliwe bywają uniwersalne backendy GPU (Adreno 730 przez OpenCL uzyskało zaledwie 1,65 tok/s na Llama-3.2-1B Q4_0 wobec 12,0 tok/s na CPU)[^20].

Dla twórcy własnego silnika jeszcze cenniejsze są detale inżynierii „gołego metalu” na Hexagonie. Fork `haozixu/llama.cpp-npu` i dokumentacja upstreamowego `ggml-hexagon` ujawniają krytyczny limit sprzętowy: cDSP Hexagon jest procesorem 32-bitowym z oknem wirtualnej przestrzeni adresowej rzędu ok. 3,5 GB na sesję, przez co większe modele wymagają rozbijania na wiele sesji (`HTP0:0`, `HTP0:1`)[^31]. Projekt `ara142/llama-cpp-hexagon-npu` pokazuje z kolei, jak dopisać brakujący operator dla nowej architektury (mechanizm uwagi Gated Delta Net z Qwen3.5) w czystym C z użyciem wektorowych intrynseków HVX (32 floaty na cykl dla `hvx_dot_f32_uu` oraz wielomianowej aproksymacji `hvx_exp_f32_uu`)[^32]. Równie pouczające są wyniki rustowego `npurun` (`bpbonker/npurun`), gdzie samo włączenie przełączania wielografowego (*enable-graph-switching*) w Genie podniosło Qwen3-4B z 0,6 tok/s do 14,9 tok/s, oraz rozszerzenia Microsoftu **T-MAN** (`microsoft/T-MAC/t-man`), które przeniosło obliczenia LUT dla BitNet-2B-4T na NPU Snapdragona 8 Gen 3, osiągając 50 tok/s bez angażowania CPU i GPU[^30].

### Apple Silicon i iPhone: między ANE, inżynierią wsteczną a natywnym RuSTEM

W ekosystemie Apple inżynierowie balansują między GPU (Metal/MLX: wysoka przepustowość pamięci, ale znaczny pobór mocy sięgający ~20 W na Macach) a **Apple Neural Engine (ANE)**, który dysponuje ogromną mocą FLOPs i minimalnym poborem energii, lecz historycznie cierpiał na niższą przepustowość pamięci niż GPU (według pomiarów społeczności `anemll` poniżej 64 GB/s przed M3 Max/M4 Pro oraz ok. 120 GB/s na M4 Max wobec ponad 500 GB/s na GPU) i twarde limity rozmiaru pojedynczego modelu w CoreML (1 GB na iOS, 2 GB na macOS)[^41].

Otwarty projekt **ANEMLL** (`Anemll/Anemll`) obszedł te bariery przez automatyczne dzielenie grafu na fragmenty (*chunking*), użycie buforów pierścieniowych opartych na `IOSurface` oraz własny profiler `anemll-profile`, wykrywający kosztowne „wyspy przerwań” (*interruption islands*), w których kompilator zrzuca pojedynczy operator z powrotem na CPU lub GPU[^39]. Jeszcze dalej poszedł badawczy projekt **anemll-forge** (`Anemll/anemll-forge`), który jesienią 2026 roku na Apple M6 połączył 3-bitową kwantyzację wektorową (VQ) warstw MLP, rotacje Hadamarda online, dopasowanie GPTQ/QAT, pamięć KV w INT8 (32,25 KiB na token) oraz spekulatywny drafter **DFlash2**, uruchamiając 27-miliardowe modele gęste (Qwen3.8-27B oraz Ternary-Bonsai-2.5-27B) w całości na ANE[^22]. Równolegle projekty **maderix/ANE** (7,3 tys. gwiazdek), `maderix/mil-hwx-compiler` i `ncdrone/autoresearch-ANE` zreverse-engineerowały prywatne API `_ANEClient` i `_ANECompiler` oraz język pośredni MIL, demonstrując dynamiczne pakowanie wag w wymiary przestrzenne `IOSurface` (eliminujące rekompilację kerneli przy aktualizacji wag) oraz potok zero-copy GPU prefill → ANE decode[^42]. Warto docenić rzetelność autora `maderix/ANE`, który wprost studzi nadmierny entuzjazm mediów: jest to kod badawczy o niskiej utylizacji w treningu (~5–9% szczytu), z wieloma operacjami element-wise wracającymi na CPU i ścianą pamięci SRAM przy długości sekwencji 1024 w `autoresearch-ANE`[^42]. Dla projektanta aplikacji mobilnych równie inspirujący jest **uzu** (`trymirai/uzu`) — pisany od zera w Ruście silnik łączący własne kernele GPU z MPSGraph na Apple Silicon, a w 2026 roku rozwijający już eksperymentalny backend **Vulkan** oraz wiązania dla **Androida (Kotlin)** przez `uniffi-rs`[^46]. Na marginesie społecznościowych doniesień z końca 2026 roku pojawił się też głośny wątek na `r/LocalLLaMA` o uruchomieniu 35B MoE na iPhonie w tempie 20,5 tok/s „bez pomijania ekspertów”, jednak bez niezależnie zweryfikowanego kodu i metodologii należy go traktować wyłącznie jako niepotwierdzony sygnał[^73].

### MediaTek Dimensity i Samsung Exynos: pułapki sterowników OEM na Androidzie

Prace nad układami MediaTeka i Samsunga pokazują realia Androida poza flagowymi Snapdragonami. W układach **MediaTek Dimensity** (m.in. 7300 / MT6878, 9300+ / MT6989, 9500s / MT6991) NPU (APU/MDLA) można wywołać nawet z nieuprzywilejowanej aplikacji lub Termuxa przez preinstalowane biblioteki **NeuroPilot / Neuron** (`libneuronusdk*`, `libneuron_adapter_mgvi.so`), co dokumentują projekty `MediaTek-NeuroPilot/tflite-neuron-delegate`, `KatayR/mediatek-npu-bridge` oraz szczegółowy raport testowy z lipca 2026 roku dla POCO X8 Pro Max (`alpharomercoma/poco-phone-ai-training`)[^49]. Raport ten pokazuje zarazem największą bolączkę zamkniętych NPU na Androidzie: chociaż MDLA 5.5 (4 rdzenie, 7 MB L1) realnie obsługuje inferencję INT8/INT16/FP16, wagi są zamrażane w kompilacji AOT, a najmniejsza niezgodność wersji bajtkodu `.litertlm` z preinstalowanym przez producenta telefonu sterownikiem OEM w `/vendor/lib64` kończy się natychmiastowym crashem bez fallbacku (jak na OPPO Find X8s z Dimensity 9400+), zaś na MT6878 uruchomienie wymagało samodzielnej kompilacji `libLiteRtDispatch_MediaTek.so` ze źródeł LiteRT[^50]. Z notatek społeczności MediaTek Genio warto natomiast przenieść do własnego silnika dwa eleganckie mechanizmy pamięciowe: fizyczne współdzielenie wag między grafem prefill i decode (`sharedWeightsPaths`) oraz przełączanie rozmiaru bufora kontekstu na żądanie (`dlaPaths`: 512c → 1024c)[^54].

Doświadczenia z **Samsung Exynos** (Exynos 2400/Xclipse 940 oraz Exynos 2600/Xclipse 960 oparte na AMD RDNA) prowadzą do jeszcze bardziej jednoznacznego wniosku: na Galaxy S26 biblioteka `libOpenCL.so` okazała się nakładką `ANGLE-CL` bez natywnego OpenCL, a oficjalne Google AI Edge Gallery (LiteRT) wielokrotnie zawieszało się na ścieżce GPU Xclipse[^76]. Deweloperzy obejściowo postawili więc na bezpośrednie shadery **Vulkan** (m.in. w `LLM-Hub` i `llama.cpp`, a dla zaawansowanych użytkowników Exynosa 2400 pojawił się nawet eksperymentalny port otwartego sterownika **Mesa RADV**), bo jawne API Vulkan pozwala kontrolować błędy sterowników i układ pamięci bez polegania na czarnych skrzynkach OEM[^79].

### Silniki mobilne od zera: renesans CPU przez LUT, kwantyzacja 2-bitowa i walka z LMKD

Dla Twojego projektu na Pixelu 10a najbardziej użyteczną kategorią źródeł są projekty, które zamiast uzależniać się od zamkniętego NPU, przebudowują matematykę na rdzeniach ARM CPU oraz sposób alokacji pamięci w Androidzie. Największy przełom przyniosły bezmnożeniowe kernele tablicowe (LUT) spopularyzowane przez **`microsoft/T-MAC`**, **`microsoft/BitNet`** (`bitnet.cpp`), **`YASSERRMD/lutmac`** i **`Cipherxzc/vlut.cpp`**[^24]. Zamiast rozpakowywać wagi 1,58–4-bitowe do FP16/INT8 i wykonywać mnożenia FMA, podejście LUT rozkłada wagi na płaszczyzny bitowe (*bit-plane decomposition*), wylicza z góry 16 możliwych sum dla każdej grupy czterech aktywacji i zamienia mnożenie macierzy na ultraszybkie instrukcje przeszukiwania tablicy w rejestrach ARM NEON (`TBL`) oraz dodawania[^24]. Ponieważ małe tablice LUT idealnie mieszczą się w rejestrach i pamięci L1 procesora (w przeciwieństwie do GPU, gdzie pamięć dzielona cierpi na konflikty banków), CPU odzyskuje przewagę w dekodowaniu modeli niskobitowych: autorzy `T-MAC` raportują do 4× wyższą przepustowość i 70% mniejsze zużycie energii niż `llama.cpp`, a `lutmac` dokłada szybką transformatę Walsha-Hadamarda (FWHT) rozpraszającą outliery i chroniącą dokładność poniżej 2 bitów[^24].

Podobną filozofię czystej, wysokowydajnej implementacji bez ciężkich zależności prezentują **Cactus Engine** (`cactus-compute/engine`, 6,2 tys. gwiazdek) oraz **MNN-LLM** (`alibaba/MNN`, 16,8 tys. gwiazdek)[^23]. `Cactus Engine` rozdziela wysokopoziomowy graf (`Cactus Graph`) od ręcznie pisanych kerneli C++ ARM NEON (`Cactus Kernels`) i własnej kwantyzacji rotacyjno-kodowej (codebook) od 4 do 1 bita (`CQ4` do `CQ2`), dostarczając gotowe wiązania dla Kotlina, Swifta i Rusta[^23]. Z kolei `MNN-LLM` dowodzi, jak duży zysk na procesorach ARM daje ręczny asembler (m.in. instrukcje `sdot` i FP16) połączony z fizycznym przeorganizowaniem układu macierzy wag pod hierarchię cache procesora[^21]. Dopełnieniem od strony systemowej Androida jest **TrueLarge-RT** (`nareshis21/Truelarge-RT`), które rozbija zarządzanie pamięcią na trzy progi: **Turbo Mode** (`mlock()` przypinający cały model w RAM-ie przy zapasie powyżej `Model + 1 GB`), **Balanced Mode** (`mmap` zarządzany przez pager jądra przy wolnym RAM-ie >75% rozmiaru modelu) oraz **LBL Mode** (strumieniowanie warstw z pamięci Flash z prefetchingiem 3–5 warstw, buforowaniem ping-pong i podpowiedziami `madvise` zapobiegającymi interwencji `lmkd`)[^66]. Trzeba jednak wyraźnie zaznaczyć ograniczenie LBL: w testach twórcy strumieniowanie modeli gęstych z pamięci masowej daje zaledwie 0,1 tok/s dla 8B i 0,04 tok/s dla 70B — to mechanizm ratunkowy przeciwko OOM, nie substytut dopasowania wag do RAM-u[^67].

Porównanie magistrali pamięci ujawnia ważną przewagę, którą łatwo przeoczyć, patrząc wyłącznie na rankingi Geekbench (gdzie Tensor G4 notuje ok. 1716–1980 pkt Single-Core i 4385–4820 pkt Multi-Core, wyraźnie poniżej Snapdragona 8 Elite)[^16]. Jego **64-bitowa magistrala LPDDR5X-8533 zapewnia 68,2 GB/s — o 13,7% więcej niż Apple A18 Pro w iPhonie 16 Pro Max (60,0 GB/s)**, ustępując jedynie Snapdragonowi 8 Elite z LPDDR5X-10667 (84,8 GB/s)[^11]. Ponieważ generowanie tokenów w modelach gęstych jest ograniczone pamięcią, dobrze zoptymalizowany silnik na Pixelu 10a dysponuje realnym zapasem przepustowości, który pozwala nawiązać równorzędną walkę z droższymi smartfonami — pod warunkiem ominięcia czterech specyficznych ograniczeń tej platformy.

## Anatomia sprzętowa Google Pixel 10a: realia układu Tensor G4

Projektowanie pod jeden procesor zaczyna się od bezbłędnej mapy zasobów. Poniższa tabela zbiera zweryfikowane parametry **Google Pixel 10a** i układu **Tensor G4 (GS401 / S5P9875)** z oficjalnych kart produktu Google, baz sprzętowych oraz testów termicznych.

| Podsystem | Specyfikacja Google Pixel 10a | Konsekwencje dla architektury Twojego silnika |
| --- | --- | --- |
| **SoC i litografia** | Google Tensor G4 (`GS401` / `S5P9875`), Samsung 4 nm[^7] | Identyczny krzem jak w serii Pixel 9 i 9a (nie Tensor G5)[^10]; pomiary z Pixela 9/9a bezpośrednio przekładają się na moc obliczeniową. |
| **CPU (3 klastry ARMv9.2-A)** | `1× Cortex-X4` @ 3,1 GHz + `3× Cortex-A720` @ 2,6 GHz + `4× Cortex-A520` @ 1,92–1,95 GHz[^8] | Empirycznie potwierdzone wsparcie SVE na Tensorze G4[^17]; dokładny zestaw rozszerzeń (`dotprod`, `i8mm`, `sve2`, brak `sme`) należy zweryfikować w `/proc/cpuinfo` urządzenia. Wątki dekodowania należy ograniczyć do 4 rdzeni Big/Mid (`X4 + 3×A720`). |
| **GPU** | ARM Mali-G715 MC7 (MP7, Valhall 4. gen.), 7 rdzeni @ 940 MHz, 896 jednostek cieniujących, 1684,4 GFLOPS FP32[^11] (pojedyncze bazy omyłkowo podają 10 rdzeni[^8]) | Vulkan 1.3 i OpenCL 2.0 FP[^16]. Krytyczne właściwości Vulkana zmierzone na Pixelu 9 / Mali-G715: stałe `subgroupSize = 16` (`min = max = 16`) oraz **brak `VK_KHR_cooperative_matrix`**[^18]. Wysoki potencjał FP16 w fazie prefill. |
| **Pamięć RAM i magistrala** | 8 GB LPDDR5X @ 4266 MHz (8533 MT/s), magistrala 4×16 bit (64-bit), szczytowo **68,2 GB/s**[^8] | Najtwardsze ograniczenie projektu. Android 16/17 z usługami tła zajmuje ok. 3,0–3,8 GB; bezpieczny limit pojedynczego procesu przed interwencją `lmkd` wynosi ok. **3,2–4,2 GB**[^9]. |
| **TPU (NPU)** | Google Tensor TPU 3. generacji (DarWINN)[^15] | **Brak wsparcia w oficjalnym Google Tensor SDK Beta** (wyłącznie G5/G6)[^13]. NNAPI wycofane po Androidzie 15[^92]. Brak zysku w dekodowaniu LLM (wspólna magistrala DRAM z CPU)[^15]. |
| **Pamięć masowa** | 128 GB lub 256 GB **UFS 3.1**[^9] | Szacunkowy odczyt sekwencyjny ~1,8–2,1 GB/s, losowy znacznie poniżej 1 GB/s — zbyt wolna na płynne dekodowanie gęstych modeli z dysku, przydatna do `mmap` lub awaryjnego ładowania[^4]. |
| **System i stronicowanie** | Android 16 (premiera) / Android 17[^9]; nowsze Pixele od Androida 15+ stosują **strony pamięci 16 KB**[^93] | Wymaga wyrównania segmentów ELF oraz offsetów `mmap` do wielokrotności 16 KB (zamiast tradycyjnych 4 KB) dla poprawnego ładowania `.so` i mapowania pliku wag. |
| **Chłodzenie i stabilność** | Komora parowa + grafit; recenzje (XpertPick, Bandicootlab) raportują **81,6%–82,6%** stabilności w 3DMark Wild Life Extreme (vs 76,4% w Pixelu 9a)[^85] | Wyraźna poprawa termiki względem Pixela 9a, lecz Tensor G4 nadal redukuje zegary przy długim pełnym obciążeniu (w teście TechTrendBytes na Pixelu 9 spadek do ~77% po 10 min i ~65% po 20 min w 30–32 °C)[^96]. |

### Cztery twarde wnioski inżynieryjne dla Pixela 10a

Pierwszą strategiczną decyzją jest **świadome pominięcie TPU DarWINN w ścieżce dekodowania**. Choć w materiałach promocyjnych Google podaje dla Tensora G4 wydajność do 45 tokenów na sekundę na modelu Gemini Nano (ok. 3,5B parametrów)[^97], jest to zamknięty stos systemowy (AICore), a udostępnione w maju 2026 roku Google Tensor SDK Beta celowo zawęża oficjalny dostęp do TPU wyłącznie do układów **Tensor G5 i G6** (seria Pixel 10 bez wariantu 10a)[^13]. Co ważniejsze, pomiary wykonane w ramach otwartego projektu inżynierii wstecznej **Google-Tensor-Chips** (`qbnasasn/Google-Tensor-Chips`) na układach G2 i G3 — przy braku zmian architektonicznych w G4 w tym zakresie — wykazały, że DarWINN działa jako akcelerator obliczeniowy z małym lokalnym SRAM-em (świetny dla sieci CNN), ale przy dekodowaniu LLM i tak dławi się na tej samej magistrali LPDDR5/5X co procesor główny[^15]. Próba odblokowania DarWINN pod własne wagi na G4 nie przełamie więc fizyki 68,2 GB/s.

Drugim wnioskiem jest **wyraźna przewaga architektury hybrydowej CPU + Mali-G715 Vulkan nad podejściem jednowymiarowym**. Empiryczne pomiary społeczności na Tensorze G4 dają konkretne punkty odniesienia: na Pixelu 9 Pro samo skompilowanie `llama.cpp` z obsługą SVE (`-DGGML_SVE=TRUE`) podniosło generowanie Llama-3.2-3B-Q4_K_M z 9 do **12 tok/s** (+33%)[^17]. Z kolei w dyskusji `llama.cpp` na Pixelu 9 Pro XL (Mali-G715 w Termuxie) włączenie backendu **Vulkan** przyspieszyło generowanie z ~1–2 tok/s (CPU `-ngl 0 -t 8`) do **~7–8 tok/s** — przy czym warto zauważyć, że punkt odniesienia CPU z `-t 8` angażował również 4 wolne rdzenie Cortex-A520, co dodatkowo pogarszało wynik procesora[^100]. Jednocześnie GPU Valhall czwartej generacji (Mali-G715 MC7) narzuca ścisłe wymagania dla shaderów: brak `VK_KHR_cooperative_matrix` oraz sztywne `subgroupSize = 16`[^18]. Zaprojektowanie shaderów SPIR-V dokładnie pod 16-wątkowe redukcje (`subgroupAdd` / `subgroupShuffleXor`) i natywne typy FP16/INT8 omija narzut kodu pisanego uniwersalnie pod 32-wątkowe warpy NVIDII czy 64-wątkowe wavefronty AMD[^18].

Trzecią barierą jest **twardy sufit 8 GB RAM pod Androidem 16/17**. Pomiary zachowania Androida 17 wskazują, że system operacyjny wraz z buforem LMK rezerwuje ok. 3,8–4,2 GB na smartfonach z nakładką (na czystym Pixelu zwykle ok. 3,0–3,8 GB w zależności od aplikacji w tle i ZRAM)[^19]. Gdy Twój proces przekroczy próg ok. 3,8–4,2 GB fizycznej pamięci RSS (wagi + bufor KV + aktywacje), demon `lmkd` reagujący na sygnały PSI (*Pressure Stall Information*) zamyka aplikację, by odzyskać pamięć[^19]. Wyklucza to stabilne trzymanie w RAM-ie klasycznych modeli 7B w kwantyzacji `Q4_K_M` (4,24 GB samych wag), ale czyni **modele 3B–4B w Q4 oraz modele 7B w kwantyzacji 2-bitowej (1,97 GB) lub trójwartościowej 1,58-bit (1,53 GB)** w pełni osiągalnymi z bezpiecznym zapasem na kontekst[^4]. Czwartym czynnikiem jest **termika w dłuższych sesjach**: choć Pixel 10a dzięki poprawionemu odprowadzaniu ciepła notuje 81,6%–82,6% stabilności w 3DMark Wild Life Extreme, proces Samsung 4 nm wciąż obniża taktowanie przy ciągłym obciążeniu[^85]. Kernele LUT na czterech rdzeniach wydajnościowych generują istotnie mniej ciepła niż obciążanie całego SoC, bezpośrednio podnosząc utrzymywaną (sustained) prędkość generowania.

## Model roofline i budżet pamięci dla Pixela 10a

Aby móc obiektywnie ocenić skuteczność własnych kerneli, warto wyznaczyć teoretyczne i realistyczne granice („Speed of Light”) dla magistrali **68,26 GB/s** (4266 MHz DDR × 2 = 8533 MT/s × 8 B) oraz typowej ciągłej przepustowości odczytu osiąganej na mobilnym SoC (**40–52 GB/s**, tj. ok. 59%–76% szczytu po uwzględnieniu narzutu kontrolera DRAM i ograniczeń termicznych)[^4]. Poniższe wartości są **analitycznymi szacunkami roofline** dla czystego dekodowania ($L = 1$, bez spekulacji) — nie zmierzonymi wynikami konkretnego silnika — i wyznaczają cel, do którego Twój kod powinien się zbliżać.

Pełną matrycę kalkulacji dla siedmiu klas modeli (od 0,6B do 7B) zestawiono w tabeli poniżej[^4]. Wprowadzenie dekodowania spekulatywnego ($L > 1$) pozwala przeskalować kolumnę „Realnie” proporcjonalnie do średniej długości akceptowanego okna minus koszt weryfikacji.

| Klasa modelu | Kwantyzacja (efektywne bpw) | Rozmiar wag | Szczyt (68,3 GB/s) | Szacunek realny (40–52 GB/s) | Status w 8 GB RAM (Android LMKD) |
| --- | --- | --- | --- | --- | --- |
| **0,6B** (np. Qwen3-0.6B) | Q4_K_M (~4,85) / CQ2 (~2,25) / 1,58b (~1,75) | 0,36 / 0,17 / 0,13 GB | 187,7 / 404,5 / 520,1 tok/s | **110–143 / 237–308 / 305–396 tok/s** | Komfortowo (świetny kandydat na drafter) |
| **1,0B** (np. Gemma 3 1B / Llama 3.2 1B) | Q4_K_M / CQ2 / 1,58b | 0,61 / 0,28 / 0,22 GB | 112,6 / 242,7 / 312,0 tok/s | **66–86 / 142–185 / 183–238 tok/s** | Komfortowo (`mlock` bez ryzyka) |
| **1,7B** (np. Qwen3-1.7B) | Q4_K_M / CQ2 / 1,58b | 1,03 / 0,48 / 0,37 GB | 66,2 / 142,8 / 183,6 tok/s | **39–51 / 84–109 / 108–140 tok/s** | Komfortowo |
| **2,0B** (np. Gemma 4 E2B active) | Q4_K_M / CQ2 / 1,58b | 1,21 / 0,56 / 0,44 GB | 56,3 / 121,4 / 156,0 tok/s | **33–43 / 71–92 / 91–119 tok/s** | Komfortowo |
| **3,0B** (np. Llama 3.2 3B) | Q4_K_M / CQ2 / 1,58b | 1,82 / 0,84 / 0,66 GB | 37,5 / 80,9 / 104,0 tok/s | **22–29 / 47–62 / 61–79 tok/s** | Komfortowo (przy KV w INT8/INT4) |
| **3,8–4,0B** (np. Qwen3-4B / Phi-4-mini) | Q4_K_M / CQ2 / 1,58b | 2,30 / 1,07 / 0,83 GB | 29,6 / 63,9 / 82,1 tok/s | **17–23 / 37–49 / 48–63 tok/s** | Komfortowo (Q4 z kontrolą KV) |
| **7,0B** (np. Qwen / Llama 7–8B) | Q4_K_M / CQ2 / 1,58b | 4,24 / 1,97 / 1,53 GB | 16,1 / 34,7 / 44,6 tok/s | **9–12 / 20–26 / 26–34 tok/s** | **Q4: NIE (LMK/OOM)**; CQ2/1,58b: Komfortowo |

Wyliczenia analityczne na bazie przepustowości magistrali LPDDR5X-8533 w Tensor G4[^4].

Dwa uzupełniające rachunki pokazują, gdzie kryją się kolejne rezerwy. Po pierwsze, **bufor KV** dla typowego modelu 3B z GQA (28 warstw, 8 głów KV, `head_dim = 128`, czyli 57 344 elementów na token) zajmuje w precyzji FP16 odpowiednio 224 MiB (2K kontekstu), **448 MiB** (4K), **896 MiB** (8K) oraz aż **1792 MiB** (16K)[^4]. Kwantyzacja KV do INT8 tnie te liczby o połowę (224 MiB przy 4K, 448 MiB przy 8K), a INT4 czterokrotnie (112 MiB przy 4K, 224 MiB przy 8K), bezpośrednio ratując aplikację przed ubiciem przez `lmkd`[^4]. Po drugie, **faza prefill** (ok. 2 × liczba parametrów FLOPs na token) jest ograniczona mocą obliczeniową, nie magistralą: w modelu analitycznym dla Tensor G4 cztery wydajne rdzenie CPU z akceleracją INT8 (`i8mm`/KleidiAI, przy założeniu efektywnych 400–650 GOPS) dają szacunkowo **67–108 tok/s** na modelu 3B i **200–325 tok/s** na 1B, podczas gdy GPU **Mali-G715 MC7** w FP16 (przy założeniu 2× tempa FP32, tj. ~3,37 TFLOPS szczytowo i 0,9–1,5 TFLOPS efektywnie) może osiągnąć ok. **150–250 tok/s** na 3B i **450–750 tok/s** na 1B[^4]. Ta różnica czyni hybrydowy podział pracy (prefill na Mali-G715, dekodowanie na CPU lub dedykowanym GEMV) szczególnie opłacalnym przy długich promptach.

## Plan inżynieryjny: budowa własnego silnika LLM dla Pixela 10a

Aby stworzyć silnik, który realnie i powtarzalnie przewyższy ogólne środowiska na Pixelu 10a, warto realizować projekt w pięciu kolejnych etapach, przechodząc od pomiarów czystego krzemu do coraz bardziej wyspecjalizowanych optymalizacji.

### Etap 1: Kalibracja sprzętu i minimalny szkielet (C++20 / C11 lub Rust + Android NDK r28+)

Zanim napiszesz pierwszy kernel mnożenia macierzy, uruchom na fizycznym Pixelu 10a przez `adb shell` w `/data/local/tmp/` prosty zestaw mikrobenchmarków (wzorowany na `./build/test -b` z `yalm` oraz procedurze NDK r28 z poradników ARM i Qualcomma)[^69]:

1. **Odczytaj dokładne możliwości krzemu na swoim egzemplarzu:** sprawdź `/proc/cpuinfo` (zweryfikuj flagi `asimddp`, `i8mm`, `sve`, `sve2`, `bf16` oraz brak `sme`) i `vulkaninfo` (potwierdź `subgroupSize = 16`, brak `VK_KHR_cooperative_matrix`, dostępność rozszerzeń 8/16-bit storage, FP16, integer dot product oraz typów pamięci `HOST_VISIBLE | HOST_COHERENT` na zunifikowanym RAM-ie)[^18].
2. **Zmierz rzeczywiste $B_{\text{eff}}$ dla czterech konfiguracji:** napisz test sekwencyjnego odczytu bufora 512 MB dla samego `Cortex-X4` (1 wątek), klastra `1×X4 + 3×A720` (4 wątki z jawnym przypięciem koligacji rdzeni), wszystkich 8 rdzeni oraz prostego compute shadera Vulkan na Mali-G715. Zapisz te wartości jako własny „Speed of Light” (analogicznie do `sol.ipynb` w `zeux/calm`)[^71].
3. **Wyrównaj własny format wag do stron 16 KB:** zamiast w pierwszej iteracji pisać pełny parser GGUF, stwórz lekki binarny kontener (wzorem `.calm` lub `.yalm`) z nagłówkami i offsetami tensorów wyrównanymi do wielokrotności 16 KB, by uniknąć błędów `mmap()` na systemach Android 15+ ze stronicowaniem 16 KB[^69].
4. **Dobierz flagi kompilacji Clang w NDK:** kompiluj wyłącznie pod potwierdzone rozszerzenia z punktu 1 (typowo `-march=armv9.2-a+dotprod+i8mm+sve2+fp16` z `-O3` i `-flto`, bez flagi `+sme`, która wywołałaby `SIGILL` na Tensorze G4)[^16].

### Etap 2: Dedykowany backend CPU dla klastra Big/Mid (`1× Cortex-X4 + 3× Cortex-A720`)

W fazie dekodowania (GEMV: wektor × macierz) cztery wydajne rdzenie Tensor G4 oferują przewidywalną przepustowość i niższy pobór energii niż GPU, o ile wyeliminujesz typowe błędy równoległości. Ponieważ pojedynczy `Cortex-X4` (3,1 GHz, szersze potoki wykonania) przetwarza wiersze wyraźnie szybciej od trzech `Cortex-A720` (2,6 GHz), równe statyczne cięcie macierzy po 25% powoduje, że najszybszy rdzeń bezczynnie czeka na barierze. Zamiast tego zastosuj drobne kafle wierszy rozdzielane atomowym licznikiem pracy (dynamiczny *work-stealing*) albo asymetryczny podział statyczny (większa porcja dla X4) i **całkowicie wyklucz cztery rdzenie Cortex-A520** z puli wątków dekodowania. Równie istotne jest **przepakowanie wag offline (weight repacking)** w skrypcie konwersji tak, aby kolejność bajtów w pliku dokładnie odpowiadała kolejności ładowania wektorów SIMD i liniom cache 64 B (wzorzec z KleidiAI, `MNN-LLM` i `Strata`)[^2].

Na poziomie arytmetyki warto rozważyć dwie równoległe lub kolejne ścieżki kwantyzacji. Ścieżka 4-bitowa (`Q4_0` lub jednolity `gf4` z `calm`) powinna wykorzystywać instrukcje `sdot` (`dotprod`), `SMMLA` (`i8mm` w prefill) oraz `SVE` z fuzją dekwantyzacji w rejestrach — samo domknięcie luki między 12 tok/s z ogólnego `llama.cpp` a 70% przepustowości magistrali daje realistyczny cel **22–27 tok/s** na modelu 3B[^4]. Największy skok na telefonie z 8 GB RAM przyniesie jednak ścieżka **sub-4-bitowa oparta na tablicach LUT** wzorowana na `microsoft/T-MAC`, `YASSERRMD/lutmac` i `cactus-compute/engine`: połączenie instrukcji tablicowych ARM NEON (`TBL`), dekompozycji bit-plane i rotacji FWHT (Walsha-Hadamarda) pozwala celować w **47–79 tok/s na modelu 3B** i otwiera drzwi do modeli **7B (20–34 tok/s)** bez przekraczania 2 GB wagi w RAM-ie[^4].

### Etap 3: Backend Vulkan 1.3 pod Mali-G715 MC7 (Prefill i opcjonalny Decode)

Dzięki współdzielonej pamięci LPDDR5X w Tensorze G4 współpraca między Mali-G715 a CPU może odbywać się bez fizycznego kopiowania danych (*zero-copy*), przez bufory widoczne jednocześnie dla hosta i GPU. Głównym zadaniem Mali-G715 powinien być obliczeniowy **prefill** długich promptów w FP16 (szacunkowo 2×–2,5× szybszy od CPU na modelu 3B), oparty na kafelkowanych shaderach GEMM i FlashAttention z jawnie wymuszonym rozmiarem podgrupy **`RequiredSubgroupSize = 16`** oraz flagą pełnych podgrup (`VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`)[^4]. Ponieważ Mali-G715 nie wspiera `VK_KHR_cooperative_matrix`[^18], operacje redukcji warto oprzeć bezpośrednio na instrukcjach `subgroupAdd` i `subgroupShuffleXor` na 16 wątkach[^101]. Jeśli zechcesz uruchomić na GPU także dekodowanie GEMV, kluczowa jest agresywna fuzja operatorów (`RMSNorm + QKV`, `RoPE + zapis KV`, `SwiGLU`) i nagrywanie całego przejścia po warstwach w reużywanych buforach komend, aby zminimalizować koszt wywołań sterownika po stronie Androida.

### Etap 4: Odporność na Android LMKD, Paged KV Cache i opcjonalne MoE

Stabilność w 8 GB RAM jest równie ważna jak szczytowe tok/s. Przejmij z `TrueLarge-RT` adaptacyjny dobór strategii ładowania wag (`mmap` + kontrolowane `madvise` z progiem bezpieczeństwa monitorującym realną wolną pamięć przed progiem PSI/LMKD)[^19], a dla pamięci kontekstu wdróż wzorzec **PagedAttention** (alokacja nieciągłych bloków po 16–32 tokeny znana z `AICore`) połączony z domyślną kwantyzacją KV cache do **INT8 lub INT4**[^4]. Jeśli w kolejnej fazie zechcesz uruchamiać na Pixelu 10a rzadkie modele MoE (np. klasy 15B–35B z 2–3B aktywnych parametrów) nie mieszczące się w 8 GB RAM, konieczne będzie połączenie **adaptacyjnego cache'u gorących ekspertów w RAM** (jak w `Strata` i `PocketOrca`) z asynchronicznym doczytywaniem zimnych ekspertów z UFS 3.1 przez bufor ping-pong i natychmiastowym zwalnianiem zużytych stron przez `madvise(MADV_DONTNEED)`[^2]. Trzeba przy tym pamiętać, że przy relatywnie niskim losowym odczycie UFS 3.1 każde chybienie cache'u mocno degraduje czas generowania, więc bez wysokiego wskaźnika trafień (rzędu >75–85%) płynny czat pozostanie domeną modeli mieszczących się w RAM-ie.

### Etap 5: Przełamanie sufitu 68,2 GB/s (spekulacja) i zarządzanie termiką

Gdy pojedynczy krok dekodowania ($L = 1$) osiągnie 70%–75% przepustowości magistrali (~48–52 GB/s), dalszy wzrost prędkości bez ucinania kolejnych bitów precyzji wymaga zwiększenia $L > 1$[^2]. Najprostszy i całkowicie darmowy pamięciowo pierwszy krok to **spekulacja n-gramowa (Prompt Lookup)** znana z `TritFabric`: dopasowywanie powtarzających się sekwencji z kontekstu i jednoczesna weryfikacja 3–5 tokenów w jednym małym GEMM-ie (który w ograniczonym pamięcią dekodowaniu niemal nie zwiększa czasu odczytu wag)[^1]. W drugim kroku możesz dodać **natywne głowice MTP**, drafter blokowy **DFlash** (jak w `anemll-forge` i `Lucebox-hub`) albo mikro-drafter 0,6B w kwantyzacji 2-bitowej (zaledwie ~170 MB RAM przy szacunkowych >230 tok/s), co przy weryfikacji deterministycznej (bit-w-bit zgodnej z `draft=false`, wzorem `TensorFold`) przynosi 1,6×–2,5× przyspieszenia[^2]. Całość warto spiąć lekkim mechanizmem **thermal pacing**, który monitoruje stan termiczny Androida i przy wzroście temperatury łagodnie skraca okno spekulacji lub przenosi prefill na chłodniejszy tryb, zanim system gwałtownie obetnie zegary Tensor G4 o ok. 35%[^96].

### Od których repozytoriów zacząć analizę kodu — checklista startowa

Aby nie rozpraszać się na dziesiątki projektów jednocześnie, poniższa sekwencja sześciu źródeł pokrywa cały stos technologiczny potrzebny dla Pixela 10a:

1. **`zeux/calm` oraz `RightNow-AI/picolm`:** najszybsze wprowadzenie do czystej pętli transformera bez ciężkich frameworków, prostego formatu binarnego wag oraz metodyki wyznaczania „Speed of Light” (`sol.ipynb`)[^68].
2. **`microsoft/T-MAC` oraz `YASSERRMD/lutmac`:** kompletny wzorzec kerneli tablicowych LUT na ARM NEON (`TBL`), dekompozycji bit-plane oraz szybkiej transformaty Walsha-Hadamarda (FWHT) pod modele 1,58–2-bitowe[^24].
3. **`cactus-compute/engine`:** wzorzec separacji wysokopoziomowego grafu (`Cactus Graph`) od ręcznych kerneli ARM NEON SIMD (`Cactus Kernels`) i kwantyzacji codebookowej `CQ2`/`CQ3`/`CQ4` na smartfony[^23].
4. **`alibaba/MNN` (moduł `MNN-LLM`):** referencyjna implementacja przepakowywania wag pod hierarchię cache, asemblera ARM (`sdot`/FP16) oraz narzędzia `llm_bench` porównywalnego z `llama-bench`[^21].
5. **`nareshis21/Truelarge-RT`:** praktyczne wzorce wywołań `mmap`, `madvise`, `mlock` i buforowania ping-pong w Android NDK pod kątem ochrony przed `lmkd` w budżecie 8 GB RAM[^66].
6. **`qbnasasn/Google-Tensor-Chips` oraz `ggml-org/llama.cpp` (`ggml-vulkan` + `ggml-cpu` z KleidiAI):** pierwsze repozytorium zamyka temat ślepej uliczki DarWINN TPU w dekodowaniu na Tensorze G4, a drugie dostarcza sprawdzonych wzorców integracji KleidiAI (`i8mm`/SVE) oraz obejść specyfiki Mali-G715 w Vulkanie (`subgroupSize = 16`, brak `cooperative_matrix`)[^15].

## Źródła wykorzystane w raporcie

Numer przypisu w tekście odpowiada pozycji na tej liście.

[^1]: [An Old i7 and a $50 FPGA Run a 35B LLM at 20 Tokens/s](https://news.hamidun.com/en/news/19453/an-old-i7-and-a-50-fpga-run-a-35b-llm-at-20-tokens-s) — news.hamidun.com
[^2]: [TensorFold and Strata: two one-person inference engines, checked](https://ai.satyajit.si/articles/tensorfold-strata-engines) — ai.satyajit.si
[^3]: [Basalt Explained: Local LLM Inference Built Only for Blackwell](https://hoangyell.com/basalt-blackwell-inference-explained/) — hoangyell.com
[^4]: [Wpis @TeksEdge na X](https://x.com/TeksEdge/status/2132573844988653948) — x.com
[^5]: [DDTree plus diffusion drafting (DFlash) to optimize GB10](https://forums.developer.nvidia.com/t/ddtree-plus-diffusion-drafting-dflash-to-optimize-gb10/366643) — forums.developer.nvidia.com
[^6]: [Specyfikacje techniczne Google Pixel 10a | Google Store PL](https://store.google.com/pl/product/pixel_10a_specs?hl=pl) — store.google.com
[^7]: [Google Pixel 10a - Specifications - DeviceSpecifications](https://www.devicespecifications.com/en/model/6ac36679) — devicespecifications.com
[^8]: [Pixel 10a - Wikipedia](https://en.wikipedia.org/wiki/Pixel_10a) — en.wikipedia.org
[^9]: [Google Pixel 10a: These are the official technical specifications in](https://www.reddit.com/r/Android/comments/1r3v07k/google_pixel_10a_these_are_the_official_technical/?tl=en) — reddit.com
[^10]: [Tensor G4 Full Specs, Benchmarks & AnTuTu Score](https://fsl-specs.com/mobile-processor/tensor-g4-specs/) — fsl-specs.com
[^11]: [Pixel 10a Review: Comparing with iPhone 17e and 9a - note](https://note.com/kurashikilog/n/nf19a8ac93f57?hl=en) — note.com
[^12]: [Google Tensor with LiteRT | Google AI Edge](https://developers.google.com/edge/litert/next/tensor-sdk) — developers.google.com
[^13]: [Google Tensor SDK Beta with LiteRT](https://developers.googleblog.com/google-tensor-sdk-beta-with-litert/) — developers.googleblog.com
[^14]: [Google Tensor Chips — DarWINN NPU Access - GitHub](https://github.com/qbnasasn/Google-Tensor-Chips) — github.com
[^15]: [Google Tensor G4: Specifications and Benchmark | 91mobiles.com](https://www.91mobiles.com/processor/google-tensor-g4-pdp) — 91mobiles.com
[^16]: [Phone LLM's benchmarks? : r/LocalLLaMA - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1glx6a5/phone_llms_benchmarks/) — reddit.com
[^17]: [[590504076] - Issue Tracker - googleusercontent.com](https://doc-4n80-0a70-issuetracker.googleusercontent.com/issues/590504076) — doc-4n80-0a70-issuetracker.googleusercontent.com
[^18]: [Snapdragon 8 Elite vs A18 Pro: Local LLM & GGUF Benchmarks](https://techloverhd.com/2026/11/snapdragon-8-elite-a18-pro-llm/) — techloverhd.com
[^19]: [avisre/snapdragon-npu-llm - GitHub](https://github.com/avisre/snapdragon-npu-llm) — github.com
[^20]: [MNN-LLM: A Generic Inference Engine for Fast Large Language](https://arxiv.org/html/2506.10443v1) — arxiv.org
[^21]: [ANEMLL Forge - GitHub](https://github.com/Anemll/anemll-forge) — github.com
[^22]: [GitHub - cactus-compute/engine: 2bit quants, kernels and runtime](https://github.com/cactus-compute/engine) — github.com
[^23]: [T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM ... - arXiv](https://arxiv.org/html/2407.00088v1) — arxiv.org
[^24]: [GitHub - YASSERRMD/lutmac: Ultra-Low-Bit LLM Inference Engine](https://github.com/YASSERRMD/lutmac) — github.com
[^25]: [HeteroLLM: Accelerating Large Language Model Inference ... - arXiv](https://arxiv.org/html/2501.14794v1) — arxiv.org
[^26]: [PMR: Fast Application Response via Parallel Memory Reclaim on](https://www.usenix.org/system/files/atc25-li-wentong.pdf) — usenix.org
[^27]: [Fast On-device LLM Inference with NPUs - Mengwei Xu](https://xumengwei.github.io/files/ASPLOS25-NPU.pdf) — xumengwei.github.io
[^28]: [snapdragon-npu-llm/docs/AI_AGENTS_GUIDE.md at main - GitHub](https://github.com/avisre/snapdragon-npu-llm/blob/main/docs/AI_AGENTS_GUIDE.md) — github.com
[^29]: [T-MAC/t-man/README.md at main - GitHub](https://github.com/microsoft/T-MAC/blob/main/t-man/README.md) — github.com
[^30]: [haozixu/llama.cpp-npu - GitHub](https://github.com/haozixu/llama.cpp-npu) — github.com
[^31]: [llama.cpp Hexagon NPU on Snapdragon X Elite (Windows) - GitHub](https://github.com/ara142/llama-cpp-hexagon-npu) — github.com
[^32]: [Hexagon backend developer details - llama.cpp - GitHub](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md) — github.com
[^33]: [bpbonker/npurun: NPU-first local LLM runtime for Snapdragon X](https://github.com/bpbonker/npurun) — github.com
[^34]: [GitHub - qualcomm/GenieX: Run frontier LLMs and VLMs locally on](https://github.com/qualcomm/GenieX) — github.com
[^35]: [Android Local LLM Apps 2026: Speed, NPU & Setup Tested](https://www.promptquorum.com/power-local-llm/best-local-llm-apps-android-2026) — promptquorum.com
[^36]: [PocketOrca - A local LLM server built for Qualcomm chips - GitHub](https://github.com/PocketOrca/PocketOrca-LLM) — github.com
[^37]: [GitHub - mlc-ai/mlc-llm: Universal LLM Deployment Engine with ML](https://github.com/mlc-ai/mlc-llm) — github.com
[^38]: [Anemll - Artificial Neural Engine Machine Learning Library - GitHub](https://github.com/anemll/anemll) — github.com
[^39]: [Anemll/anemll-profile: ANE (Apple Neural Engine ... - GitHub](https://github.com/Anemll/anemll-profile) — github.com
[^40]: [ANEMLL — On-Device AI for Apple Silicon](https://www.anemll.com/) — anemll.com
[^41]: [GitHub - ncdrone/autoresearch-ANE: LLM training on Apple's Neural](https://github.com/ncdrone/autoresearch-ANE) — github.com
[^42]: [maderix/ANE: Training neural networks on Apple Neural Engine via](https://github.com/maderix/ANE) — github.com
[^43]: [Manjeet Singh maderix - GitHub](https://github.com/maderix) — github.com
[^44]: [[Feature] Apple Core ML / ANE backend support for on-device LLM](https://github.com/unslothai/unsloth/issues/6007) — github.com
[^45]: [trymirai/uzu: A high-performance inference engine for AI models](https://github.com/trymirai/uzu) — github.com
[^46]: [Show HN: We made our own inference engine for Apple Silicon](https://news.ycombinator.com/item?id=44570048) — news.ycombinator.com
[^47]: [uzu download | SourceForge.net](https://sourceforge.net/projects/uzu.mirror/) — sourceforge.net
[^48]: [neuropilot · GitHub Topics](https://github.com/topics/neuropilot) — github.com
[^49]: [poco-phone-ai-training/REPORT.md at main - GitHub](https://github.com/alpharomercoma/poco-phone-ai-training/blob/main/REPORT.md) — github.com
[^50]: [MediaTek-NeuroPilot repositories - GitHub](https://github.com/orgs/MediaTek-NeuroPilot/repositories) — github.com
[^51]: [NPU inference on MT6878 (Dimensity 7300) — without Play Store or](https://xdaforums.com/t/npu-inference-on-mt6878-dimensity-7300-without-play-store-or-a-google-account.4794299/) — xdaforums.com
[^52]: [Enable MediaTek NPU acceleration (Dimensity 9300+ / MT6989) via](https://github.com/google-ai-edge/LiteRT-LM/issues/2507) — github.com
[^53]: [MTK NPU LLM Deployment YAML – Notes from a Hobbyist Engineer](https://genio-community.mediatek.com/t/mtk-npu-llm-deployment-yaml-notes-from-a-hobbyist-engineer/2759) — genio-community.mediatek.com
[^54]: [GitHub - alibaba/MNN: MNN: A blazing-fast, lightweight inference](https://github.com/alibaba/mnn) — github.com
[^55]: [MNN/apps/Android/MnnLlmChat/README.md at master - GitHub](https://github.com/alibaba/MNN/blob/master/apps/Android/MnnLlmChat/README.md) — github.com
[^56]: [alibaba/MNN: guide, stars, growth - Top Repo](https://toprepo.dev/en/repo/alibaba/MNN) — toprepo.dev
[^57]: [cactus-compute/cactus: Sub-50mb agentic, voice and vision](https://github.com/cactus-compute/cactus) — github.com
[^58]: [Cactus Compute, Inc. - GitHub](https://github.com/cactus-compute) — github.com
[^59]: [GitHub - microsoft/T-MAC: Low-bit LLM inference on CPU/NPU with](https://github.com/microsoft/T-MAC/) — github.com
[^60]: [GitHub - OpenBitSys/vlut.cpp: [MobiSys 2026] On-device ultra-low](https://github.com/Cipherxzc/vlut.cpp) — github.com
[^61]: [GitHub - microsoft/BitNet: Official inference framework for 1-bit LLMs](https://github.com/microsoft/bitnet) — github.com
[^62]: [Tiiny-AI/PowerInfer: High-speed Large Language Model Serving for](https://github.com/Tiiny-AI/PowerInfer) — github.com
[^63]: [PowerInfer-2: Fast Large Language Model Inference on a Smartphone](https://arxiv.org/html/2406.06282v1) — arxiv.org
[^64]: [PowerInfer-2: Fast Large Language Model Inference on a Smartphone](https://powerinfer.ai/v2/) — powerinfer.ai
[^65]: [nareshis21/Truelarge-RT: Android inference engine ... - GitHub](https://github.com/nareshis21/Truelarge-RT) — github.com
[^66]: [TrueLarge-RT | Native LLM Engine](https://truelargert.vercel.app/) — truelargert.vercel.app
[^67]: [RightNow-AI/picolm: Run a 1-billion parameter LLM on a $10 board](https://github.com/RightNow-AI/picolm) — github.com
[^68]: [yalm - LLM inference in C++/CUDA, no libraries except for I/O - GitHub](https://github.com/andrewkchan/yalm) — github.com
[^69]: [zeux/calm: CUDA/Metal accelerated language model inference](https://github.com/zeux/calm) — github.com
[^70]: [calm/tools/sol.ipynb at main · zeux/calm - GitHub](https://github.com/zeux/calm/blob/main/tools/sol.ipynb) — github.com
[^71]: [Run LLMs on Apple Neural Engine (ANE) - Hacker News](https://news.ycombinator.com/item?id=43879702) — news.ycombinator.com
[^72]: [35B MoE running at 20.5 tok/s on an iPhone, without skipping experts](https://www.reddit.com/r/LocalLLaMA/comments/1xbmsgf/35b_moe_running_at_205_toks_on_an_iphone_without/) — reddit.com
[^73]: [Self-hosting a 35B MoE for a 20-person team on one desktop box](https://www.reddit.com/r/LocalLLM/comments/1wyruu5/selfhosting_a_35b_moe_for_a_20person_team_on_one/) — reddit.com
[^74]: [MediaTek NPU Fails to Run Gemma3-1B-IT - Context Creation Error](https://github.com/google-ai-edge/LiteRT-LM/issues/1268) — github.com
[^75]: [[BUG] "Failed to create engine" on Samsung Galaxy S26 (Exynos](https://github.com/google-ai-edge/gallery/issues/882) — github.com
[^76]: [Failed to create engine on Exynos 2600 (Galaxy S26 SM-S942N)](https://github.com/google-ai-edge/gallery/issues/548) — github.com
[^77]: [GPU Engine init fails on Galaxy S26 Exynos (Xclipse 960 + ANGLE](https://github.com/google-ai-edge/LiteRT-LM/issues/2114) — github.com
[^78]: [timmyy123/LLM-Hub: Local LLM, image&video&music generator](https://github.com/timmyy123/LLM-Hub) — github.com
[^79]: [Google, Red Hat and IBM release llm-d 1.0, an open-source ... - Reddit](https://www.reddit.com/r/machinelearningnews/comments/1xbdy0p/google_red_hat_and_ibm_release_llmd_10_an/) — reddit.com
[^80]: [Backend HRX maintenant sur le fork halo-box de llama.cpp ... - Reddit](https://www.reddit.com/r/StrixHalo/comments/1y6d1ts/hrx_backend_now_on_halobox_llamacpp_fork_with/?tl=fr) — reddit.com
[^81]: [Projects | Isaac Maple: TokForge, AI Server, Folio and More](https://isaacmaple.com/projects) — isaacmaple.com
[^82]: [T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM](https://github.com/ggml-org/llama.cpp/issues/8485) — github.com
[^83]: [Google Tensor G4 Processor - Benchmarks and Specs](https://www.notebookcheck.net/Google-Tensor-G4-Processor-Benchmarks-and-Specs.898962.0.html) — notebookcheck.net
[^84]: [Nothing Phone (4b) vs Google Pixel 10a - Bandicoot Lab](https://bandicootlab.com/guide/nothing-phone-4b-vs-google-pixel-10a) — bandicootlab.com
[^85]: [Google Tensor G4 Benchmarks and Specs - Beebom](https://beebom.com/google-tensor-g4-benchmarks/) — beebom.com
[^86]: [Google Pixel 10a (Android 16) Specifications | EE](https://deviceguides.ee.co.uk/google/pixel-10a-android-16/specifications/) — deviceguides.ee.co.uk
[^87]: [Mali GPU support · Issue #28 · tiann/iDroid - GitHub](https://github.com/tiann/iDroid/issues/28) — github.com
[^88]: [Google Tensor G4: specs and benchmarks - NanoReview](https://nanoreview.net/en/soc/google-tensor-g4) — nanoreview.net
[^89]: [Google Tensor G4 explained: Everything you need to know ... - Reddit](https://www.reddit.com/r/hardware/comments/1ere1zq/google_tensor_g4_explained_everything_you_need_to/) — reddit.com
[^90]: [Google Tensor G4 explained: Everything you need to know about](https://www.androidauthority.com/google-tensor-g4-explained-3466184/) — androidauthority.com
[^91]: [LiteRT delegate for Pixel Phones (Soc Tensor G2/G3/G4) TPUs #969](https://github.com/google-ai-edge/LiteRT/issues/969) — github.com
[^92]: [r/termux - Reddit](https://www.reddit.com/r/termux/hot/?tl=fr) — reddit.com
[^93]: [Google Pixel 10a Review: Is It Worth Buying Over the Pixel 9a?](https://www.xpertpick.com/mobiles/reviews/google-pixel-10a-review-is-it-worth-buying-over-the-pixel-9a/) — xpertpick.com
[^94]: [Google Pixel 9a Deep Dive: How Advanced Thermal Engineering](https://reinforz.net/4198) — reinforz.net
[^95]: [Is Pixel 10 Really Better Than Pixel 9? Here's the Truth](https://techtrendbytes.com/is-pixel-10-really-better-than-pixel-9-heres-the-truth/) — techtrendbytes.com
[^96]: [Google Tensor G4: 45 Tokens/s for 3.5B Parameters - SmBom](https://www.smbom.com/news/14019) — smbom.com
[^97]: [G4 TOPS performance lower than SDg3? : r/GooglePixel - Reddit](https://www.reddit.com/r/GooglePixel/comments/1f2vh3q/g4_tops_performance_lower_than_sdg3/) — reddit.com
[^98]: [Tensor G4 is not built for performance and might have inherited G3's](https://www.phonearena.com/news/Tensor-G4-is-not-built-for-performance-and-might-have-inherited-G3s-worst-problem_id161521) — phonearena.com
[^99]: [Running llama.cpp with Mali-G715 GPU on Pixel 9 Pro XL (Termux](https://github.com/ggml-org/llama.cpp/discussions/23193) — github.com
[^100]: [Vulkan Subgroup Tutorial - The Khronos Group](https://www.khronos.org/blog/vulkan-subgroup-tutorial) — khronos.org
[^101]: [Subgroups :: Vulkan Documentation Project](https://docs.vulkan.org/guide/latest/subgroups.html) — docs.vulkan.org
[^102]: [Run Benchmark on Android phone | Arm Learning Paths](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/build-llama3-chat-android-app-using-executorch-and-xnnpack/5-run-benchmark-on-android/) — learn.arm.com
[^103]: [Accelerating LLAMA inference on mobile CPUs using Qualcomm](https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx) — qualcomm.com
[^104]: [llama.cpp - Radxa Docs](https://docs.radxa.com/en/orion/o6/app-development/artificial-intelligence/llama-cpp) — docs.radxa.com
[^105]: [Mastering Memory-Efficient RAG on Android with Gemini Nano](https://programmingcentral.hashnode.dev/stop-the-low-memory-killer-mastering-memory-efficient-rag-on-android-with-gemini-nano) — programmingcentral.hashnode.dev
[^106]: [llm · alibaba/MNN Wiki - GitHub](https://github.com/alibaba/MNN/wiki/llm) — github.com

1. [An Old i7 and a $50 FPGA Run a 35B LLM at 20 Tokens/s](https://news.hamidun.com/en/news/19453/an-old-i7-and-a-50-fpga-run-a-35b-llm-at-20-tokens-s) — news.hamidun.com
2. [TensorFold and Strata: two one-person inference engines, checked](https://ai.satyajit.si/articles/tensorfold-strata-engines) — ai.satyajit.si
3. [Basalt Explained: Local LLM Inference Built Only for Blackwell](https://hoangyell.com/basalt-blackwell-inference-explained/) — hoangyell.com
4. [Wpis @TeksEdge na X](https://x.com/TeksEdge/status/2132573844988653948) — x.com
5. [DDTree plus diffusion drafting (DFlash) to optimize GB10](https://forums.developer.nvidia.com/t/ddtree-plus-diffusion-drafting-dflash-to-optimize-gb10/366643) — forums.developer.nvidia.com
6. [Specyfikacje techniczne Google Pixel 10a | Google Store PL](https://store.google.com/pl/product/pixel_10a_specs?hl=pl) — store.google.com
7. [Google Pixel 10a - Specifications - DeviceSpecifications](https://www.devicespecifications.com/en/model/6ac36679) — devicespecifications.com
8. [Pixel 10a - Wikipedia](https://en.wikipedia.org/wiki/Pixel_10a) — en.wikipedia.org
9. [Google Pixel 10a: These are the official technical specifications in](https://www.reddit.com/r/Android/comments/1r3v07k/google_pixel_10a_these_are_the_official_technical/?tl=en) — reddit.com
10. [Tensor G4 Full Specs, Benchmarks & AnTuTu Score](https://fsl-specs.com/mobile-processor/tensor-g4-specs/) — fsl-specs.com
11. [Pixel 10a Review: Comparing with iPhone 17e and 9a - note](https://note.com/kurashikilog/n/nf19a8ac93f57?hl=en) — note.com
12. [Google Tensor with LiteRT | Google AI Edge](https://developers.google.com/edge/litert/next/tensor-sdk) — developers.google.com
13. [Google Tensor SDK Beta with LiteRT](https://developers.googleblog.com/google-tensor-sdk-beta-with-litert/) — developers.googleblog.com
14. [Google Tensor Chips — DarWINN NPU Access - GitHub](https://github.com/qbnasasn/Google-Tensor-Chips) — github.com
15. [Google Tensor G4: Specifications and Benchmark | 91mobiles.com](https://www.91mobiles.com/processor/google-tensor-g4-pdp) — 91mobiles.com
16. [Phone LLM's benchmarks? : r/LocalLLaMA - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1glx6a5/phone_llms_benchmarks/) — reddit.com
17. [[590504076] - Issue Tracker - googleusercontent.com](https://doc-4n80-0a70-issuetracker.googleusercontent.com/issues/590504076) — doc-4n80-0a70-issuetracker.googleusercontent.com
18. [Snapdragon 8 Elite vs A18 Pro: Local LLM & GGUF Benchmarks](https://techloverhd.com/2026/11/snapdragon-8-elite-a18-pro-llm/) — techloverhd.com
19. [avisre/snapdragon-npu-llm - GitHub](https://github.com/avisre/snapdragon-npu-llm) — github.com
20. [MNN-LLM: A Generic Inference Engine for Fast Large Language](https://arxiv.org/html/2506.10443v1) — arxiv.org
21. [ANEMLL Forge - GitHub](https://github.com/Anemll/anemll-forge) — github.com
22. [GitHub - cactus-compute/engine: 2bit quants, kernels and runtime](https://github.com/cactus-compute/engine) — github.com
23. [T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM ... - arXiv](https://arxiv.org/html/2407.00088v1) — arxiv.org
24. [GitHub - YASSERRMD/lutmac: Ultra-Low-Bit LLM Inference Engine](https://github.com/YASSERRMD/lutmac) — github.com
25. [HeteroLLM: Accelerating Large Language Model Inference ... - arXiv](https://arxiv.org/html/2501.14794v1) — arxiv.org
26. [PMR: Fast Application Response via Parallel Memory Reclaim on](https://www.usenix.org/system/files/atc25-li-wentong.pdf) — usenix.org
27. [Fast On-device LLM Inference with NPUs - Mengwei Xu](https://xumengwei.github.io/files/ASPLOS25-NPU.pdf) — xumengwei.github.io
28. [snapdragon-npu-llm/docs/AI_AGENTS_GUIDE.md at main - GitHub](https://github.com/avisre/snapdragon-npu-llm/blob/main/docs/AI_AGENTS_GUIDE.md) — github.com
29. [T-MAC/t-man/README.md at main - GitHub](https://github.com/microsoft/T-MAC/blob/main/t-man/README.md) — github.com
30. [haozixu/llama.cpp-npu - GitHub](https://github.com/haozixu/llama.cpp-npu) — github.com
31. [llama.cpp Hexagon NPU on Snapdragon X Elite (Windows) - GitHub](https://github.com/ara142/llama-cpp-hexagon-npu) — github.com
32. [Hexagon backend developer details - llama.cpp - GitHub](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md) — github.com
33. [bpbonker/npurun: NPU-first local LLM runtime for Snapdragon X](https://github.com/bpbonker/npurun) — github.com
34. [GitHub - qualcomm/GenieX: Run frontier LLMs and VLMs locally on](https://github.com/qualcomm/GenieX) — github.com
35. [Android Local LLM Apps 2026: Speed, NPU & Setup Tested](https://www.promptquorum.com/power-local-llm/best-local-llm-apps-android-2026) — promptquorum.com
36. [PocketOrca - A local LLM server built for Qualcomm chips - GitHub](https://github.com/PocketOrca/PocketOrca-LLM) — github.com
37. [GitHub - mlc-ai/mlc-llm: Universal LLM Deployment Engine with ML](https://github.com/mlc-ai/mlc-llm) — github.com
38. [Anemll - Artificial Neural Engine Machine Learning Library - GitHub](https://github.com/anemll/anemll) — github.com
39. [Anemll/anemll-profile: ANE (Apple Neural Engine ... - GitHub](https://github.com/Anemll/anemll-profile) — github.com
40. [ANEMLL — On-Device AI for Apple Silicon](https://www.anemll.com/) — anemll.com
41. [GitHub - ncdrone/autoresearch-ANE: LLM training on Apple's Neural](https://github.com/ncdrone/autoresearch-ANE) — github.com
42. [maderix/ANE: Training neural networks on Apple Neural Engine via](https://github.com/maderix/ANE) — github.com
43. [Manjeet Singh maderix - GitHub](https://github.com/maderix) — github.com
44. [[Feature] Apple Core ML / ANE backend support for on-device LLM](https://github.com/unslothai/unsloth/issues/6007) — github.com
45. [trymirai/uzu: A high-performance inference engine for AI models](https://github.com/trymirai/uzu) — github.com
46. [Show HN: We made our own inference engine for Apple Silicon](https://news.ycombinator.com/item?id=44570048) — news.ycombinator.com
47. [uzu download | SourceForge.net](https://sourceforge.net/projects/uzu.mirror/) — sourceforge.net
48. [neuropilot · GitHub Topics](https://github.com/topics/neuropilot) — github.com
49. [poco-phone-ai-training/REPORT.md at main - GitHub](https://github.com/alpharomercoma/poco-phone-ai-training/blob/main/REPORT.md) — github.com
50. [MediaTek-NeuroPilot repositories - GitHub](https://github.com/orgs/MediaTek-NeuroPilot/repositories) — github.com
51. [NPU inference on MT6878 (Dimensity 7300) — without Play Store or](https://xdaforums.com/t/npu-inference-on-mt6878-dimensity-7300-without-play-store-or-a-google-account.4794299/) — xdaforums.com
52. [Enable MediaTek NPU acceleration (Dimensity 9300+ / MT6989) via](https://github.com/google-ai-edge/LiteRT-LM/issues/2507) — github.com
53. [MTK NPU LLM Deployment YAML – Notes from a Hobbyist Engineer](https://genio-community.mediatek.com/t/mtk-npu-llm-deployment-yaml-notes-from-a-hobbyist-engineer/2759) — genio-community.mediatek.com
54. [GitHub - alibaba/MNN: MNN: A blazing-fast, lightweight inference](https://github.com/alibaba/mnn) — github.com
55. [MNN/apps/Android/MnnLlmChat/README.md at master - GitHub](https://github.com/alibaba/MNN/blob/master/apps/Android/MnnLlmChat/README.md) — github.com
56. [alibaba/MNN: guide, stars, growth - Top Repo](https://toprepo.dev/en/repo/alibaba/MNN) — toprepo.dev
57. [cactus-compute/cactus: Sub-50mb agentic, voice and vision](https://github.com/cactus-compute/cactus) — github.com
58. [Cactus Compute, Inc. - GitHub](https://github.com/cactus-compute) — github.com
59. [GitHub - microsoft/T-MAC: Low-bit LLM inference on CPU/NPU with](https://github.com/microsoft/T-MAC/) — github.com
60. [GitHub - OpenBitSys/vlut.cpp: [MobiSys 2026] On-device ultra-low](https://github.com/Cipherxzc/vlut.cpp) — github.com
61. [GitHub - microsoft/BitNet: Official inference framework for 1-bit LLMs](https://github.com/microsoft/bitnet) — github.com
62. [Tiiny-AI/PowerInfer: High-speed Large Language Model Serving for](https://github.com/Tiiny-AI/PowerInfer) — github.com
63. [PowerInfer-2: Fast Large Language Model Inference on a Smartphone](https://arxiv.org/html/2406.06282v1) — arxiv.org
64. [PowerInfer-2: Fast Large Language Model Inference on a Smartphone](https://powerinfer.ai/v2/) — powerinfer.ai
65. [nareshis21/Truelarge-RT: Android inference engine ... - GitHub](https://github.com/nareshis21/Truelarge-RT) — github.com
66. [TrueLarge-RT | Native LLM Engine](https://truelargert.vercel.app/) — truelargert.vercel.app
67. [RightNow-AI/picolm: Run a 1-billion parameter LLM on a $10 board](https://github.com/RightNow-AI/picolm) — github.com
68. [yalm - LLM inference in C++/CUDA, no libraries except for I/O - GitHub](https://github.com/andrewkchan/yalm) — github.com
69. [zeux/calm: CUDA/Metal accelerated language model inference](https://github.com/zeux/calm) — github.com
70. [calm/tools/sol.ipynb at main · zeux/calm - GitHub](https://github.com/zeux/calm/blob/main/tools/sol.ipynb) — github.com
71. [Run LLMs on Apple Neural Engine (ANE) - Hacker News](https://news.ycombinator.com/item?id=43879702) — news.ycombinator.com
72. [35B MoE running at 20.5 tok/s on an iPhone, without skipping experts](https://www.reddit.com/r/LocalLLaMA/comments/1xbmsgf/35b_moe_running_at_205_toks_on_an_iphone_without/) — reddit.com
73. [Self-hosting a 35B MoE for a 20-person team on one desktop box](https://www.reddit.com/r/LocalLLM/comments/1wyruu5/selfhosting_a_35b_moe_for_a_20person_team_on_one/) — reddit.com
74. [MediaTek NPU Fails to Run Gemma3-1B-IT - Context Creation Error](https://github.com/google-ai-edge/LiteRT-LM/issues/1268) — github.com
75. [[BUG] "Failed to create engine" on Samsung Galaxy S26 (Exynos](https://github.com/google-ai-edge/gallery/issues/882) — github.com
76. [Failed to create engine on Exynos 2600 (Galaxy S26 SM-S942N)](https://github.com/google-ai-edge/gallery/issues/548) — github.com
77. [GPU Engine init fails on Galaxy S26 Exynos (Xclipse 960 + ANGLE](https://github.com/google-ai-edge/LiteRT-LM/issues/2114) — github.com
78. [timmyy123/LLM-Hub: Local LLM, image&video&music generator](https://github.com/timmyy123/LLM-Hub) — github.com
79. [Google, Red Hat and IBM release llm-d 1.0, an open-source ... - Reddit](https://www.reddit.com/r/machinelearningnews/comments/1xbdy0p/google_red_hat_and_ibm_release_llmd_10_an/) — reddit.com
80. [Backend HRX maintenant sur le fork halo-box de llama.cpp ... - Reddit](https://www.reddit.com/r/StrixHalo/comments/1y6d1ts/hrx_backend_now_on_halobox_llamacpp_fork_with/?tl=fr) — reddit.com
81. [Projects | Isaac Maple: TokForge, AI Server, Folio and More](https://isaacmaple.com/projects) — isaacmaple.com
82. [T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM](https://github.com/ggml-org/llama.cpp/issues/8485) — github.com
83. [Google Tensor G4 Processor - Benchmarks and Specs](https://www.notebookcheck.net/Google-Tensor-G4-Processor-Benchmarks-and-Specs.898962.0.html) — notebookcheck.net
84. [Nothing Phone (4b) vs Google Pixel 10a - Bandicoot Lab](https://bandicootlab.com/guide/nothing-phone-4b-vs-google-pixel-10a) — bandicootlab.com
85. [Google Tensor G4 Benchmarks and Specs - Beebom](https://beebom.com/google-tensor-g4-benchmarks/) — beebom.com
86. [Google Pixel 10a (Android 16) Specifications | EE](https://deviceguides.ee.co.uk/google/pixel-10a-android-16/specifications/) — deviceguides.ee.co.uk
87. [Mali GPU support · Issue #28 · tiann/iDroid - GitHub](https://github.com/tiann/iDroid/issues/28) — github.com
88. [Google Tensor G4: specs and benchmarks - NanoReview](https://nanoreview.net/en/soc/google-tensor-g4) — nanoreview.net
89. [Google Tensor G4 explained: Everything you need to know ... - Reddit](https://www.reddit.com/r/hardware/comments/1ere1zq/google_tensor_g4_explained_everything_you_need_to/) — reddit.com
90. [Google Tensor G4 explained: Everything you need to know about](https://www.androidauthority.com/google-tensor-g4-explained-3466184/) — androidauthority.com
91. [LiteRT delegate for Pixel Phones (Soc Tensor G2/G3/G4) TPUs #969](https://github.com/google-ai-edge/LiteRT/issues/969) — github.com
92. [r/termux - Reddit](https://www.reddit.com/r/termux/hot/?tl=fr) — reddit.com
93. [Google Pixel 10a Review: Is It Worth Buying Over the Pixel 9a?](https://www.xpertpick.com/mobiles/reviews/google-pixel-10a-review-is-it-worth-buying-over-the-pixel-9a/) — xpertpick.com
94. [Google Pixel 9a Deep Dive: How Advanced Thermal Engineering](https://reinforz.net/4198) — reinforz.net
95. [Is Pixel 10 Really Better Than Pixel 9? Here's the Truth](https://techtrendbytes.com/is-pixel-10-really-better-than-pixel-9-heres-the-truth/) — techtrendbytes.com
96. [Google Tensor G4: 45 Tokens/s for 3.5B Parameters - SmBom](https://www.smbom.com/news/14019) — smbom.com
97. [G4 TOPS performance lower than SDg3? : r/GooglePixel - Reddit](https://www.reddit.com/r/GooglePixel/comments/1f2vh3q/g4_tops_performance_lower_than_sdg3/) — reddit.com
98. [Tensor G4 is not built for performance and might have inherited G3's](https://www.phonearena.com/news/Tensor-G4-is-not-built-for-performance-and-might-have-inherited-G3s-worst-problem_id161521) — phonearena.com
99. [Running llama.cpp with Mali-G715 GPU on Pixel 9 Pro XL (Termux](https://github.com/ggml-org/llama.cpp/discussions/23193) — github.com
100. [Vulkan Subgroup Tutorial - The Khronos Group](https://www.khronos.org/blog/vulkan-subgroup-tutorial) — khronos.org
101. [Subgroups :: Vulkan Documentation Project](https://docs.vulkan.org/guide/latest/subgroups.html) — docs.vulkan.org
102. [Run Benchmark on Android phone | Arm Learning Paths](https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/build-llama3-chat-android-app-using-executorch-and-xnnpack/5-run-benchmark-on-android/) — learn.arm.com
103. [Accelerating LLAMA inference on mobile CPUs using Qualcomm](https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx) — qualcomm.com
104. [llama.cpp - Radxa Docs](https://docs.radxa.com/en/orion/o6/app-development/artificial-intelligence/llama-cpp) — docs.radxa.com
105. [Mastering Memory-Efficient RAG on Android with Gemini Nano](https://programmingcentral.hashnode.dev/stop-the-low-memory-killer-mastering-memory-efficient-rag-on-android-with-gemini-nano) — programmingcentral.hashnode.dev
106. [llm · alibaba/MNN Wiki - GitHub](https://github.com/alibaba/MNN/wiki/llm) — github.com

## Źródła przejrzane, ale niewykorzystane

- [guideboardlabs/Qwen3.8-27B-UD-IQ2_S-Monoglot-GGUF](https://huggingface.co/guideboardlabs/Qwen3.8-27B-UD-IQ2_S-Monoglot-GGUF) — huggingface.co
- [FiveTechSoft/weights: Weight-Space Programming: toolkit + WSP](https://github.com/FiveTechSoft/weights) — github.com
- [jevguide/categories/launch-news.md at main - GitHub](https://github.com/2456868764/jevguide/blob/main/categories/launch-news.md) — github.com
- [FreeToken VRAM Requirements: 35B to 753B, What You Need](https://vramcalculator.com/freetoken-vram-requirements/) — vramcalculator.com
- [Pixel 10a Tech Specs: Tensor G4, 48 MP Camera & Battery | Google Fi](https://fi.google.com/about/phones/pixel-10a-specs) — fi.google.com
- [Pixel phone hardware tech specs - Google Help](https://support.google.com/pixelphone/answer/7158570?hl=en) — support.google.com
- [Smartfon Google Pixel 10a GA09605-GB - ITnes.pl](https://itnes.pl/smartfony-google-pixel-10a/smartfon-google-pixel-10a-ga09605-gb-tensor-g4-6-3-2424x1080-256gb-ram-8gb-5g-czarny-48-13-13mpix-android-2-lata-carry-in.html) — itnes.pl
- [Qwen4-35B with Day-0 vLLM support: local AI without waits - file.cat](https://file.cat/en/blog/qwen4-35b-vllm-day0-ia-local/) — file.cat
- [Strata engine Dropped DeepSeek: What Your PC Runs Now](https://vramcalculator.com/strata-engine/) — vramcalculator.com
- [CPU 推理引擎「qe」在Intel Ultra 7 265 上双倍提升Qwen3.8-Flash](https://chatgpt-sites.lzw.me/best-blogs/article/2129366459977724303) — chatgpt-sites.lzw.me
- [Qwen4 35B Tesla P40: Is 41.8 Tokens a Second Real? - DigiAlps](https://digialps.com/qwen4-35b-tesla-p40-41-tokens-second-260k-context-claim/) — digialps.com
- [Qwen4-27B Deep Dive: Architecture, Specs, and VRAM - Kie.ai](https://kie.ai/blog/qwen4-27b-architecture-analysis) — kie.ai
- [Transformers loads packed GGUF on Apple Silicon via ggml Metal](https://github.com/evanwtf/local-llm/issues/748) — github.com
- [开源引擎PocketTitan 从SSD 流式读专家，自报5.3 tok/s](https://www.arex-research.com/articles/24ea35b1-4905-4cda-8cc9-dee823503198) — arex-research.com
- [Microsoft Build: MAI-Thinking-1 and MAI Family models - Latent Space](https://latent.space/p/ainews-microsoft-build-mai-thinking/) — latent.space
- [Ming-3.0 TTS Review: Strong Cloning, Rough Deployment - AIReiter](https://aireiter.com/blog/ming-3-0-tts-review-local-deployment) — aireiter.com
- [Subquadratic launches with a $29M seed and debuts SubQ, an LLM](https://www.techmeme.com/260505/p39) — techmeme.com
- [mllm-npu: training multimodal large language models on Ascend](https://github.com/TencentARC/mllm-npu) — github.com
- [Repository insights - TencentARC/mllm-npu - GitHub](https://github.com/TencentARC/mllm-npu/insights) — github.com
- [Ryzen AI — NPU M1.0.3 LLM Models - a amd Collection](https://huggingface.co/collections/amd/ryzen-ai-npu-m103-llm-models) — huggingface.co
- [All pull requests - TencentARC/mllm-npu - GitHub](https://github.com/TencentARC/mllm-npu/pulls) — github.com
- [Issues · TencentARC/mllm-npu - GitHub](https://github.com/TencentARC/mllm-npu/issues) — github.com
- [JonPark0/krafla: Portable C11 LLM inference engine for CPUs](https://github.com/JonPark0/krafla) — github.com
- [Morrowmake/fitq — GitHub trending stats & insights | Trendshift](https://trendshift.io/repositories/394208) — trendshift.io
- [Qwen3.8 27B Speed: Why the Same Model Runs 5 or 144 tok/s](https://vramcalculator.com/qwen3-8-27b-speed/) — vramcalculator.com
- [ByteDance is pretraining an AI model with up to 10T parameters](https://www.techmeme.com/260807/p2) — techmeme.com
- [实体库浏览· 关系图谱 - 小平的IO](https://xiaopingfeng.com/graph/explore/) — xiaopingfeng.com
- [Anthropic successfully completes largest IPO in history, valued at](https://latent.space/p/ainews-anthropic-successfully-completes-largest-ipo-in-history-valued-at-1-5t/) — latent.space
- [Qwen 4 35B Runs on a 16GB Mac Mini. It Shouldn't - YouTube](https://www.youtube.com/watch?v=QFWxR4Hcczc) — youtube.com
- [Speculative Decoding: Types and Optimizations - Aussie AI](https://www.aussieai.com/research/speculative-decoding) — aussieai.com
- [Hexagon NPU detection and working for llama.cpp natively in Termux.](https://www.reddit.com/r/termux/comments/1xvxiqh/hexagon_npu_detection_and_working_for_llamacpp/) — reddit.com
- [[Feature]: Qualcomm Hexagon NPU and Windows ARM64 — notes](https://github.com/tetherto/qvac/issues/6172) — github.com
- [measured answers to the open questions in Part 4 (dual ANE, clock](https://github.com/maderix/ANE/issues/55) — github.com
- [Tensor G4 Specs Review - Comparigon](https://comparigon.com/mobilesocs/tensor-g4) — comparigon.com
- [Tensor G4 vs Google Tensor: tests and benchmarks - NanoReview](https://nanoreview.net/en/soc-compare/google-tensor-g4-vs-google-tensor) — nanoreview.net
- [Google Tensor G4: specs, phone list, benchmarks and gaming](https://unite4buy.com/cpu/Google-Tensor-G4/) — unite4buy.com
- [Google Tensor - Wikipedia](https://en.wikipedia.org/wiki/Google_Tensor) — en.wikipedia.org
- [Google Tensor G4 wyjaśniony: Wszystko, co musisz wiedzieć o](https://www.reddit.com/r/hardware/comments/1ere1zq/google_tensor_g4_explained_everything_you_need_to/?tl=pl) — reddit.com
- [Google Tensor G4 to be manufactured on Samsung's 4LPP+ node](https://www.notebookcheck.net/Google-Tensor-G4-to-be-manufactured-on-Samsung-s-4LPP-node-with-the-same-GPU-and-newer-CPU-cores.752501.0.html) — notebookcheck.net
- [Subgroups :: Vulkan Documentation Project](https://vulkan.lunarg.com/doc/view/1.4.363.0/windows/antora/guide/latest/subgroups.html) — vulkan.lunarg.com
- [arm-gpu-processor-comparison-table.pdf](https://armkeil.blob.core.windows.net/developer/Files/pdf/product-brief/arm-gpu-processor-comparison-table.pdf) — armkeil.blob.core.windows.net
- [Why isn't NPU available for Pixel phones? - Google AI Edge](https://discuss.ai.google.dev/t/why-isnt-npu-available-for-pixel-phones/97941) — discuss.ai.google.dev
- [[LiteRT Play Services] inference on NPU · Issue #3936 - GitHub](https://github.com/google-ai-edge/LiteRT/issues/3936) — github.com
- [NPU acceleration with LiteRT | Google AI Edge](https://developers.google.com/edge/litert/next/npu) — developers.google.com
- [Inquiry about TPU support on Pixel 10 (Tensor G5) for Gemma 4 E2B](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/discussions/32) — huggingface.co
- [LiteRT delegate for NPUs | Google AI Edge](https://developers.google.com/edge/litert/android/npu/overview) — developers.google.com
- [Requesting guidance on Google Tensor SDK access for Pixel 10](https://discuss.ai.google.dev/t/requesting-guidance-on-google-tensor-sdk-access-for-pixel-10-npu-development/172580) — discuss.ai.google.dev
- [On-Device AI on Android (2026): LiteRT, Gemma 4, Nano - Fora Soft](https://www.forasoft.com/blog/article/neural-networks-on-android-369) — forasoft.com
- [FrederikRogalski/tinycoral: tinygrad on Google's Coral Edge TPU](https://github.com/FrederikRogalski/tinycoral) — github.com
- [Simulating Google TPUs - Gherkin Labs](https://gherkinlabs.com/simulating-google-tpus) — gherkinlabs.com
- [More Coral - Phoenix](https://phoenix4533.org/blog/vision-research-2/) — phoenix4533.org
- [awesome-mobile-llm - stevelaskaridis - GitHub](https://github.com/stevelaskaridis/awesome-mobile-llm) — github.com
- [Cloudflare open-sources Infire, its Rust LLM inference engine - MLQ.ai](https://mlq.ai/news/cloudflare-open-sources-infire-its-rust-llm-inference-engine-with-rdma-disaggregated-prefilldecode/) — mlq.ai
- [On-Device LLMs: State of the Union, 2026 - Vikas Chandra](https://v-chandra.github.io/on-device-llms/) — v-chandra.github.io
- [Best On-Device LLM Solutions for 2026 - CheckThat.ai](https://checkthat.ai/answers/what-are-the-best-on-device-llm-solutions) — checkthat.ai
- [GitHub - xLLM-AI/xllm: A high-performance inference engine for LLM](https://github.com/xLLM-AI/xllm) — github.com
- [A curated list of awesome LLM frameworks, libraries and software.](https://github.com/uhub/awesome-llm) — github.com
- [Large Language Model Performance Benchmarking on Mobile](https://arxiv.org/html/2410.03613v1) — arxiv.org
- [Benchmarking llama.cpp on Arm Neoverse-based AWS Graviton](https://clear.ml/blog/benchmarking-llama-cpp-on-arm-neoverse-based-aws-graviton-instances-with-clearml) — clear.ml
- [Full On-Device LLaMA 3.2 Inference on Android | by AiSee | Medium](https://medium.com/@hello_98300/full-on-device-llama-3-2-inference-on-android-c2e0509787f0) — medium.com
- [arm64 optimizations - llama.cpp : r/LocalLLaMA - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1p1fh9h/arm64_optimizations_llamacpp/) — reddit.com
- [Help Us Benchmark the Apple Neural Engine for the Open-Source](https://www.reddit.com/r/LocalLLaMA/comments/1j6ma8i/help_us_benchmark_the_apple_neural_engine_for_the/) — reddit.com
- [Releases · Anemll/Anemll - GitHub](https://github.com/Anemll/Anemll/releases) — github.com
- [anemll-flash-mlx - GitHub](https://github.com/Anemll/anemll-flash-mlx) — github.com
- [anemll (ANEMLL: Open Source project (pronounced as animal))](https://huggingface.co/anemll) — huggingface.co
- [MimiModel: Agentic LLM on a $5 chip. 100% on-device ... - GitHub](https://github.com/memovai/mimimodel) — github.com
- [Google Pixel 9 - Geekbench](https://browser.geekbench.com/v7/gpu/52607) — browser.geekbench.com
- [Google Pixel 9 Review - UL Benchmarks](https://benchmarks.ul.com/hardware/phone/Google+Pixel+9+review) — benchmarks.ul.com
- [Google Pixel 9 - poznaliśmy wydajność układu Tensor G4 dla](https://www.purepc.pl/google-pixel-9-poznalismy-wydajnosc-ukladu-tensor-g4-dla-nadchodzacych-smartfonow-krotko-mowiac-szalu-nie-ma) — purepc.pl
- [llama.cpp + Vulkan GPU Acceleration on Termux (Pixel 9 Pro XL](https://www.reddit.com/r/termux/comments/1tfhppq/guide_running_llamacpp_with_vulkan_gpu/) — reddit.com
- [Google Pixel 9 / Tensor G4 - AnTuTu Benchmark Test (v12.0.1-OB1)](https://www.youtube.com/watch?v=Ah2on_xxBBc) — youtube.com
- [Wydajność Google Pixel 9 to jego największa zmora. Oto testy](https://www.gsmmaniak.pl/1512099/procesor-google-tensor-g4-serii-google-pixel-9-wydajnosc-antutu-geekbench/) — gsmmaniak.pl
- [npu-inference · GitHub Topics](https://github.com/topics/npu-inference) — github.com
- [galaxy-a56 · GitHub Topics](https://github.com/topics/galaxy-a56) — github.com
- [Add gpu and npu compatibility for Exynos 1680 cpu / Xclipse 550](https://github.com/a-ghorbani/pocketpal-ai/issues/679) — github.com
- [Add NPU acceleration support for on-device AI inference #56 - GitHub](https://github.com/gergelyvagujhelyi/CalculatorM3/issues/56) — github.com
- [Omni GPU backend crashes on Exynos 2600 / Xclipse: SIGSEGV in](https://github.com/google-ai-edge/LiteRT-LM/issues/4423) — github.com
- [What local models do you currently use: December 2026 edition](https://www.reddit.com/r/LocalLLaMA/comments/1yhierz/what_local_models_do_you_currently_use_december/) — reddit.com
- [Smartphone SoC inference performance by year and series - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1lr0i8p/smartphone_soc_inference_performance_by_year_and/) — reddit.com
- [ModelScope DevCon 2026 - December 12, 2026 : r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1y7t7i6/modelscope_devcon_2026_december_12_2026/) — reddit.com
- [what's your favorite local model of 2026? : r/LocalLLaMA - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1ybp2ih/whats_your_favorite_local_model_of_2026/) — reddit.com
- [Fast local LLM inference on plain CPUs. No GPU, 8 GB of RAM](https://www.reddit.com/r/LocalLLaMA/comments/1y85doi/opensetllm_fast_local_llm_inference_on_plain_cpus/) — reddit.com
- [Fastest inference engine on MacOS right now? : r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1yjdjid/fastest_inference_engine_on_macos_right_now/) — reddit.com
- [Bare-Metal AI: Booting Directly Into LLM Inference ‚ No OS ... - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1rhg3p4/baremetal_ai_booting_directly_into_llm_inference/) — reddit.com
- [Inference Engines — Part I: How It Works a VISUAL DEEP DIVE](https://www.reddit.com/r/LocalLLaMA/comments/1s52srl/inference_engines_part_i_how_it_works_a_visual/) — reddit.com
- [Basalt: Vì Sao Engine LLM Cục Bộ Này Chỉ Chạy Trên Blackwell](https://hoangyell.com/vi/basalt-blackwell-inference-explained/) — hoangyell.com
- [What Is Nemotron 3.5 Bolt? NVIDIA's 74B Model in 24GB - Kie.ai](https://kie.ai/blog/what-is-nemotron-3-5-bolt) — kie.ai
- [David "FreeToken is a new open-source inference engine ... - Reddit](https://www.reddit.com/r/LovingOpenSourceAI/comments/1vy0zdo/david_freetoken_is_a_new_opensource_inference/) — reddit.com
- [AGI Radar：最新AIモデルの公開と評判まとめ - AGIラボ](https://agi-labo.com/radar) — agi-labo.com
- [Investigación - Hamidun News](https://news.hamidun.com/es/tag/research) — news.hamidun.com
- [Qwen4 35B TableFree: Does It Fit an 8 GB GPU? (Not Tested)](https://digialps.com/qwen4-35b-tablefree-gguf-41-gb-table-removed-8gb-fit/) — digialps.com
- [Na čínské Alibabě se objevila upravená RTX 5090 s 96 GB VRAM](https://pctuning.cz/article/na-cinske-alibabe-se-objevila-upravena-rtx-5090-s-96-gb-vram-za-super-cenu) — pctuning.cz
- [Strata 兩週發了44 版，模型一個都沒換：CPU 一起算、IQ3 量化](https://ai-coding.wiselychen.com/strata-two-weeks-cpu-moe-iq3-single-model/) — ai-coding.wiselychen.com
- [Local LLM vs Cloud: Is an $18,000 AI Server Worth It? - Tejas Kumar](https://tej.as/blog/local-llm-vs-cloud) — tej.as
- [World launches AgentKit, a software development tool ... - Techmeme](https://www.techmeme.com/260317/p28) — techmeme.com
- [Benchmark工具- alibaba/MNN Wiki - GitHub](https://github.com/alibaba/MNN/wiki/benchmark) — github.com
- [the MNN team at Alibaba has open-sourced multimodal Android app](https://www.reddit.com/r/LocalLLaMA/comments/1ia7v0x/the_mnn_team_at_alibaba_has_opensourced/) — reddit.com
- [llm inference benchmark reference #3681 - alibaba/MNN - GitHub](https://github.com/alibaba/MNN/issues/3681) — github.com
- [MNN/AGENTS.md at master - alibaba - GitHub](https://github.com/alibaba/MNN/blob/master/AGENTS.md) — github.com
- [MNN/benchmark/benchmark.cpp at master - alibaba - GitHub](https://github.com/alibaba/MNN/blob/master/benchmark/benchmark.cpp) — github.com
- [iamseonghoon/Awesome-On-Device-AI-Inference - GitHub](https://github.com/iamseonghoon/Awesome-On-Device-AI-Inference) — github.com
- [Awesome-On-Device-AI-Systems/README.md at main - GitHub](https://github.com/jeho-lee/Awesome-On-Device-AI-Systems/blob/main/README.md) — github.com
- [HeteroLLM - GitHub](https://github.com/OswaldHe/HeteroLLM) — github.com
- [neural-processing-unit · GitHub Topics](https://github.com/topics/neural-processing-unit) — github.com
- [Microsoft's TMAC (LUT BASED; lookup table based) Much Faster](https://github.com/ggml-org/llama.cpp/discussions/9140) — github.com
- [T-MAC/TRANSPARENCY.md at main · microsoft/T-MAC - GitHub](https://github.com/microsoft/T-MAC/blob/main/TRANSPARENCY.md) — github.com
- [T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM](https://www.microsoft.com/en-us/research/publication/t-mac-cpu-renaissance-via-table-lookup-for-low-bit-llm-deployment-on-edge/) — microsoft.com
- [[FCCM 2026] Official repository for LUT-LLM: Efficient Language](https://github.com/LUT-FPGA/LUT-LLM) — github.com
- [Andrew Chan andrewkchan - GitHub](https://github.com/andrewkchan) — github.com
- [从零实现极速LLM推理 - CSDN博客](https://blog.csdn.net/OneFlow_Official/article/details/144638917) — blog.csdn.net
- [Real-world coding benchmarks (Qwen vs Ornith vs KAT) : r/LocalLLM](https://www.reddit.com/r/LocalLLM/comments/1vflq5r/local_llm_35b_moe_realworld_coding_benchmarks/) — reddit.com
- [Running 35B MoE models on a Tesla K80 (2014) at ~21 tok/s, in](https://www.reddit.com/r/LocalAIServers/comments/1xaytz0/running_35b_moe_models_on_a_tesla_k80_2014_at_21/) — reddit.com
- [A 1B OCR model running locally on iPhone and iPad, with a second](https://www.reddit.com/r/LocalLLM/comments/1xhuog6/a_1b_ocr_model_running_locally_on_iphone_and_ipad/) — reddit.com
- [35B MOE may be abandoned : r/Qwen_AI - Reddit](https://www.reddit.com/r/Qwen_AI/comments/1wnyjo6/35b_moe_may_be_abandoned/) — reddit.com
- [I route MoE expert blocks to my deprecated GTX 1070 and get 81](https://www.reddit.com/r/LocalLLM/comments/1vg5v6p/i_route_moe_expert_blocks_to_my_deprecated_gtx/) — reddit.com
- [I Built a Model to Generate Heatmaps for any object or event - Reddit](https://www.reddit.com/r/LLMDevs/comments/1xch7qy/i_built_a_model_to_generate_heatmaps_for_any/) — reddit.com
- [are MoEs on phones viable via custom engines? : r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1xt2l8r/are_moes_on_phones_viable_via_custom_engines/) — reddit.com
- [120B parameters model on android phone, 1.3 tok/s - 2.2 ... - Reddit](https://www.reddit.com/r/LocalLLM/comments/1uz7rrv/120b_parameters_model_on_android_phone_13_toks_22/) — reddit.com
- [GameSummoner: ease of local use update : r/LocalLLaMA - Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1xa968x/gamesummoner_ease_of_local_use_update/) — reddit.com
- [r/rust - We made our own inference engine for Apple Silicone](https://www.reddit.com/r/rust/comments/1m0fk31/we_made_our_own_inference_engine_for_apple/) — reddit.com
- [dhilipsiva/awesome-rust-ai: A collectection of Rust AI / ML / LLM stuff](https://github.com/dhilipsiva/awesome-rust-ai) — github.com
- [api-evangelist/mirai: Mirai — independent third-party profile ... - GitHub](https://github.com/api-evangelist/mirai) — github.com
- [Local Qwen Inference with Apple Silicon Unified Memory - YouTube](https://www.youtube.com/watch?v=WlSGdF5z54c) — youtube.com
- [metal · GitHub Topics · GitHub](https://github.com/topics/metal?l=rust&o=desc&s=updated) — github.com
- [We Built the Fastest LLM Decode Engine for Apple Silicon. Here Are](https://runanywhere.ai/blog/metalrt-fastest-llm-decode-engine-apple-silicon) — runanywhere.ai
- [Meet The Google Tensor G4, The Brain Powering The Pixel 9 Series](https://dataconomy.com/2024/08/14/google-tensor-g4-pixel-9/) — dataconomy.com
- [Google Pixel 9 Pro Fold: Ultimate Buyers Guide – September 2026](https://www.androidheadlines.com/google-pixel-9pro-fold) — androidheadlines.com
- [The Pixel 9 family flexes its muscles with a new member - PhoneArena](https://www.phonearena.com/news/pixel-9-pro-fold-is-official_id161387) — phonearena.com
- [Google Pixel 9 unveiled: Here's all the details of the new Google](https://www.androidfaithful.com/google-pixel-9/) — androidfaithful.com
- [Tensor G4 - Pixel 9A : r/GooglePixel - Reddit](https://www.reddit.com/r/GooglePixel/comments/1l0sdda/tensor_g4_pixel_9a/) — reddit.com
- [Google Pixel 10 vs Pixel 9a: Main differences - PhoneArena](https://www.phonearena.com/reviews/google-pixel-10-vs-pixel-9a_id7550) — phonearena.com
- [Tensor G4 overheating : r/GooglePixel - Reddit](https://www.reddit.com/r/GooglePixel/comments/1tv2yir/tensor_g4_overheating/) — reddit.com
- [Can the $500 Pixel 9a outperform Google's $1100 flagship?](https://www.androidauthority.com/pixel-9a-tensor-g4-benchmarks-3542601/) — androidauthority.com
- [Google Pixel 10a review: Better than you've heard - 9to5Google](https://proudsigaramacademy.com/google-pixel-10a-review-better-than/) — proudsigaramacademy.com
- [Sponsor @uno-km & AMEVA On-Device AI - GitHub](https://github.com/sponsors/uno-km) — github.com
- [I tried the Vulkan GPU build of llama.cpp on my Galaxy Z Flip3, but it](https://note.com/hellohazime/n/nec2bf64ce8e5?hl=en) — note.com
- [Resume | Isaac Maple, AI Engineer, On-Device LLM Inference](https://isaacmaple.com/resume) — isaacmaple.com
- [Methodology of optimising Inkling-2-Mini to run at 513 tok/s on a](https://www.reddit.com/r/SelfHostedAI/comments/1y8lvxb/methodology_of_optimising_inkling2mini_to_run_at/) — reddit.com
- [PC Pro - Issue 380, May 26 | PDF | Apple Inc. | I Pad - Scribd](https://www.scribd.com/document/1019572578/PC-Pro-Issue-380-May-26) — scribd.com
- [BitNet, 1.58-bit LLMs, and the Coming Decentralization of Inference](https://www.continuumresourcesllc.com/continuum-edge-ai-bitnet-whitepaper.html) — continuumresourcesllc.com
- [Microsoft BitNet - Learn AI](https://ai.miraheze.org/wiki/Microsoft_BitNet) — ai.miraheze.org
- [Running 1-Bit LLMs Locally: A Practical Guide to BitNet Inference](https://machinelearningmastery.com/running-1-bit-llms-locally-a-practical-guide-to-bitnet-inference/) — machinelearningmastery.com
- [CPU-Only LLMs 2026: Real tok/s, Best Models, a 70B Xeon Build](https://insiderllm.com/guides/cpu-only-llms-what-actually-works/) — insiderllm.com
- [Ultra-Fast Ternary LLM Inference on CPUs with Litespark - Mindbeam](https://mindbeam.ai/research/litespark-inference) — mindbeam.ai
- [FastKernels: Benchmarking GPU Kernel Generation in Production](https://arxiv.org/html/2605.23215v2) — arxiv.org
- [Building a zero-dependency C inference engine for BitNet (1.58-bit)](https://www.reddit.com/r/LocalLLaMA/comments/1vj1cin/building_a_zerodependency_c_inference_engine_for/) — reddit.com
- [termux-diffusion - npm Package Security Analysis - Socket.dev](https://socket.dev/npm/package/termux-diffusion) — socket.dev
- [FlexServe: A Fast and Secure LLM Serving System for Mobile ... - arXiv](https://arxiv.org/pdf/2603.09046) — arxiv.org
- [GitHub - uno-km/amv-diffusion: Production On-Device AI Image](https://github.com/uno-km/amv-diffusion) — github.com
- [You can now run OpenAI's gpt-oss model on your local ... - Reddit](https://www.reddit.com/r/selfhosted/comments/1mjbwgn/you_can_now_run_openais_gptoss_model_on_your/) — reddit.com
- [Running Qwen3.8 27b on 12GB with full context, 70 TPS, MTP, and](https://www.reddit.com/r/LocalLLaMA/comments/1xytjrk/running_qwen38_27b_on_12gb_with_full_context_70/) — reddit.com
- [halt95/Qwen3.8-Flash-Next-W4A16-Merlin · TP2 and PP2 would be](https://huggingface.co/halt95/Qwen3.8-Flash-Next-W4A16-Merlin/discussions/2) — huggingface.co
- [Spacerobotproductions @quest_seeker_69 - Twitter Profile | Sotwe](https://www.sotwe.com/quest_seeker_69) — sotwe.com
- [Qwen 4 Deep Dive: Architecture and Benchmarks - Kie.ai](https://kie.ai/blog/qwen-4-architecture-shift-open-weight-engineering) — kie.ai
- [Sam Altman 预告 GPT-6.3 Astra 能力 | 向上研究所 - AmazingIndex](https://www.amazingindex.com/article/9afaf7838f051dcad9231aeb86407464) — amazingindex.com
- [Microsoft agrees to buy a record 2.85M soil carbon ... - Techmeme](https://techme.me/e3V9) — techme.me
- [Mastodon updates its terms to prohibit AI model training ... - Techmeme](https://www.techmeme.com/250617/p32) — techmeme.com
- [Pano AI, which uses AI and computer vision to offer ... - Techmeme](https://www.techmeme.com/250617/p35) — techmeme.com
- [Harmonic, a startup co-founded by Robinhood CEO Vlad Tenev that](https://www.techmeme.com/240923/p27) — techmeme.com
