# Przegląd szkieletu kodu z paczki Gemini

Dotyczy plików w [zrodla/gemini-scaffold/](zrodla/gemini-scaffold/) (25 plików, ~2400 linii). Ścieżki w tym dokumencie są względem tego katalogu.

## Zakres sprawdzenia

- Przeczytałem wszystkie pliki.
- Sześć plików C++ przechodzi kontrolę składni i typów (`clang++ -std=c++20 -fsyntax-only -Wall -Wextra`, macOS arm64) bez błędów i ostrzeżeń; skrypty powłoki i Pythona parsują się poprawnie.
- **Nie budowałem i nie uruchamiałem** kodu, ani na hoście, ani na telefonie. Shaderów nie sprawdzałem (brak `glslc`).

Wniosek ogólny: to porządny szkielet benchmarku kalibracyjnego z trzema testami kerneli, a nie zalążek silnika. Nazwy i dokumenty paczki obiecują więcej, niż jest w kodzie.

## Co jest, a czego nie ma

| Element | Stan |
| --- | --- |
| Wykrywanie topologii, flag ISA, temperatury | jest |
| `mmap` z `madvise`, odczyt PSI | jest; nikt nie wywołuje logiki progów |
| Pula wątków z atomowym licznikiem kafli | jest, z poważną wadą (niżej) |
| GEMV `Q4_0` na `sdot` | jest, wersja podstawowa |
| GEMV `Q2_LUT` | tylko skalarnie, mimo nazwy `neon_tbl` |
| RMSNorm NEON | jest |
| SwiGLU „NEON" | wywołuje wersję skalarną (`src/kernels_cpu.cpp:325`) |
| Pętla transformera | jest, dla jednego tokena, skalarna uwaga |
| Bufor KV w INT8 | jest, alokuje w trakcie dekodowania |
| Benchmark kalibracyjny `p10a_calib` | jest |
| Testy zgodności `p10a_test` | trzy testy kerneli na losowych danych |
| Konwerter GGUF | **brak** — tylko generator sztucznego modelu (`tools/convert_gguf_to_p10a.py:176`) |
| Tokenizer, sampler, szablon czatu | **brak** |
| Binarka uruchamiająca model | **brak** — `model.cpp` nie jest używany przez żaden program |
| Kod hosta Vulkana, kompilacja shaderów | **brak** — opcja `P10A_ENABLE_VULKAN` w `CMakeLists.txt:9` niczego nie włącza |
| Prefill wsadowy, spekulacja, regulator termiczny, FWHT | **brak**, choć wymienione w dokumentach paczki |
| Test zgodności z llama.cpp | **brak** |

## Wady do naprawienia przed użyciem

### Pula wątków

`include/p10a/thread_pool.hpp`

- **Wątki robocze nigdy nie zasypiają.** Po 40 000 obrotów pętli przechodzą na `std::this_thread::yield()` w nieskończoność (linia 110). Trzy rdzenie A720 pracują więc na 100% także wtedy, gdy silnik nic nie generuje. Na Tensor G6 zmierzono, że jeden taki wątek bierze ~2 W. To sprzeczne z dokumentem Canvas, który wymagał uśpienia po zakończeniu generowania. Potrzebne parkowanie na futeksie lub zmiennej warunkowej po przekroczeniu budżetu aktywnego czekania.
- Zadanie jest przechowywane w `std::function` przypisywanym przy każdym wywołaniu (linia 60). Przechwytuje trzy referencje, więc w libc++ mieści się w buforze wewnętrznym, ale to przypadek, a nie gwarancja braku alokacji.
- Wynik `sched_setaffinity` jest ignorowany przez pulę. W procesie aplikacji przypięcie może się nie udać i nikt się o tym nie dowie.
- Nazwa „work-stealing" jest na wyrost: to wspólny licznik kafli, nikt nikomu niczego nie podbiera. Mechanizm jest dobry, tylko nazwany inaczej, niż działa.

### Bufor KV

`include/p10a/kv_cache.hpp`

- `append_token` powiększa wektory w locie (linie 42–49), czyli alokuje pamięć co 16 tokenów w każdej warstwie. Łamie to zasadę „zero alokacji w dekodowaniu" zapisaną w runbooku paczki.
- `dot_key` i `accum_value` są skalarne i mnożą `float` przez `int8` element po elemencie. Dla długiego kontekstu to będzie dominujący koszt.

### Pętla modelu

`src/model.cpp`

- **RoPE obraca pary (i, i + połowa)** (`src/kernels_cpu.cpp:147–149`). To konwencja używana m.in. przez Qwen i Gemmę; Llama w GGUF używa par przeplatanych (2i, 2i + 1). Dla modelu, który generator sztucznych danych ma w nazwie (Llama-3.2-3B), wynik byłby błędny. Do potwierdzenia testem zgodności; konwencja powinna być polem konfiguracji.
- **Wymagany jest osobny tensor `output.weight`** (linie 25–26). Modele ze współdzielonymi embeddingami go nie mają i `load` zwróci błąd.
- Brak skalowania embeddingów, biasów i innych wariantów normalizacji, więc obsłużony jest tylko jeden kształt architektury.
- `K` musi być wielokrotnością 32; reszta nie jest obsługiwana ani sprawdzana.
- Uwaga jest liczona szeregowo po głowach i pozycjach, bez udziału puli wątków.

### Kernele

`src/kernels_cpu.cpp`

- `gemv_q2_lut_neon_tbl` (linia 257) nie zawiera ani jednej instrukcji NEON; właściwa implementacja jest oznaczona jako TODO (linia 273). Benchmark `Q2_LUT` mierzy więc pętlę skalarną i jego wynik nie mówi nic o potencjale tej ścieżki.
- GEMV `Q4_0` po każdym bloku redukuje wektor do skalara i dodaje zmiennoprzecinkowo (linia 207). To łańcuch zależności ograniczający przepustowość; wersja docelowa powinna akumulować w rejestrach i przetwarzać kilka wierszy naraz.
- Zapasowa konwersja `fp32_to_fp16` (linia 55) obcina zamiast zaokrąglać i zeruje liczby zdenormalizowane. Na aarch64 używana jest ścieżka sprzętowa, więc wynik na hoście x86 i na telefonie może się różnić w ostatnim bicie skali.

### Benchmark i testy

- `src/bench_calibration.cpp:33,51,57` — wątki piszą do wspólnej zmiennej `volatile sink` bez synchronizacji. Dla pomiaru nieszkodliwe, formalnie wyścig danych.
- Bufor 256 MB zamiast 512 MB zalecanych w raporcie; brak pomiaru Vulkana, choć plan Etapu 1 go wymaga.
- `read_max_thermal_c` (`src/topology.cpp:132`) bierze maksimum ze wszystkich stref 10–120 °C, bez rozróżnienia, co mierzy która strefa.
- Benchmark jest krótki; nie ma wariantu ciągłego, a to on jest istotny (patrz [termika](sprzet-i-roofline.md#termika-w-praktyce)).
- `scripts/deploy_and_bench.sh:17–18` uruchamia kalibrację dwa razy pod rząd (raz dla człowieka, raz do JSON-a), więc zapisany wynik pochodzi z rozgrzanego telefonu.
- `scripts/env_check.sh` mimo opisu nie sprawdza Vulkana.
- Testy zgodności działają na losowych danych jednostajnych. Nie ma testów konwersji FP16, RoPE, softmaksu, bufora KV, puli wątków ani całego przejścia modelu.

### Shadery

`shaders/` — niepodłączone do builda i niesprawdzone kompilatorem.

- `gemv_q4_mali16.comp` zakłada, że jeden wiersz `local_size_x = 16` to jedna podgrupa. Specyfikacja Vulkana tego nie gwarantuje nawet z flagą pełnych podgrup; trzeba to potwierdzić testem na urządzeniu.
- Zgodność układu struktury `BlockQ4` w `std430` (18 bajtów) z układem po stronie CPU jest prawdopodobna, ale niesprawdzona.
- `gemm_fp16_prefill_mali16.comp` to naiwny GEMM kafelkowy z dwiema barierami na każde 16 kolumn; nie używa operacji na podgrupach, wbrew opisowi w dokumentach.

### Narzędzia

- `tools/sol_calculator.py` ocenia ryzyko `lmkd` na podstawie `MemAvailable` z chwili kalibracji i samych wag, bez bufora KV.
- Generator sztucznego modelu zapisuje ~1,9 GB dla pełnych 28 warstw; domyślnie 4 warstwy.

## Rozjazdy między dokumentami a kodem paczki

| Dokument paczki twierdzi | W kodzie |
| --- | --- |
| `Q2_LUT` ma 2,25 bpw (`docs/ARCHITECTURE.md:23`) | 2,5 bpw (`include/p10a/format.hpp`, 10 B na 32 wagi) |
| Kernel LUT używa `vqtbl1q_s8` | pętla skalarna |
| Wagi `Q4_0` przeplatane po 4 wiersze | układ wiersz po wierszu |
| „Work-stealing" | wspólny licznik kafli |
| Zero alokacji w dekodowaniu | bufor KV alokuje |
| Konwerter GGUF → `.p10a` | tylko dane sztuczne |
| `p10a_api.h` z 10 funkcjami `extern "C"` | plik nie istnieje |
| Etap 1 „gotowy do uruchomienia" | prawda dla CPU; bez pomiaru Vulkana i bez biegu ciągłego |

## Co warto zachować

- Format `.p10a`: prosty, z asercjami rozmiarów struktur po obu stronach (C++ i Python).
- Wykrywanie topologii po częstotliwości zamiast numerów rdzeni wpisanych na sztywno.
- Podział na referencję skalarną i kernel zoptymalizowany z testem zgodności między nimi.
- Metryka benchmarku GEMV w GB/s przeczytanych wag i procent `B_eff` — dokładnie to, co trzeba optymalizować.
- Tożsamość płaszczyzn bitowych dla `Q2_LUT` (`src/kernels_cpu.cpp`, komentarz nad `build_lut_4x_int16`) — poprawna i gotowa do wektoryzacji.
- Z dokumentu Canvas: `soc_probe.cpp` czyta flagi przez `getauxval(AT_HWCAP)`, co jest pewniejsze niż parsowanie `/proc/cpuinfo`.

## Rekomendacja

Wziąć z paczki kalibrację (topologia, pamięć, benchmark strumieniowy) jako start Etapu 1, po trzech poprawkach: usypianie wątków puli, jeden przebieg kalibracji z wariantem ciągłym, pomiar parametrów Vulkana. Resztę (model, bufor KV, kernele LUT, shadery) traktować jako szkic do przepisania w kolejnych etapach, z testem zgodności z llama.cpp jako pierwszym wymaganiem.
