# Architektura silnika

Projekt docelowy złożony z raportu, dokumentu Canvas i paczki ZIP, z poprawkami wynikającymi z [analizy](analiza-rozmowy.md) i [przeglądu szkieletu](przeglad-szkieletu.md). Wszystko, co zależy od pomiaru, jest oznaczone jako założenie do potwierdzenia w Etapie 1.

## Zasady

1. **Jeden układ.** Żadnej warstwy abstrakcji backendów, żadnego kodu pod x86 poza buildem hosta do testów. Układ pamięci, rozmiary kafli i liczba wątków są dobierane pod Tensor G4.
2. **Pomiar przed optymalizacją.** Każda zmiana kernela przechodzi pętlę: build, test zgodności, benchmark na urządzeniu, zapis wyniku. Cel wyraża się jako procent zmierzonego `B_eff`, nie jako tok/s z tabeli.
3. **Zgodność przed szybkością.** Nowy kernel najpierw musi dać ten sam wynik co referencja skalarna, a cały model te same tokeny co llama.cpp przy `temp = 0`.
4. **Zero alokacji w dekodowaniu.** Aktywacje, bufory robocze i bloki KV są alokowane przy ładowaniu modelu.
5. **Wynik ciągły, nie szczytowy.** Miarą sukcesu jest tempo po 10 minutach pracy, razem z temperaturą i poborem.

## Wybór technologii

**C++20** bez wyjątków i RTTI, **Vulkan 1.3** z shaderami GLSL kompilowanymi do SPIR-V, **Python 3** do narzędzi offline, **CMake + Ninja + Android NDK r28+**.

| Kryterium | C++20 | C11 | Rust |
| --- | --- | --- | --- |
| Intrynseki NEON / SVE2 / `i8mm` | pełne w Clangu z NDK | pełne | NEON stabilny, SVE niepełne |
| Specjalizacja kerneli | szablony, `constexpr` | makra preprocesora | generics, makra |
| Toolchain NDK i strony 16 KB | jedna flaga linkera | to samo | dodatkowa warstwa (`cargo-ndk`) |
| Vulkan | nagłówek C wprost | to samo | crate `ash` |
| Przenoszenie kerneli z projektów referencyjnych | wprost — llama.cpp, T-MAC, MNN, Cactus są w C/C++ | wprost | przepisywanie |
| Integracja z aplikacją | `extern "C"`, Dart FFI lub JNI | to samo | to samo, plus `uniffi` |

Najmocniejszym argumentem jest przedostatni wiersz: prawie cały kod, z którego warto czerpać, jest w C/C++. Rust nie jest tu błędem (projekt `trymirai/uzu` pokazuje, że się da), ale wydłuża drogę.

## Przepływ danych

```mermaid
flowchart LR
    subgraph offline[Offline, host]
        GGUF[GGUF / safetensors] --> CONV[konwerter Python]
        CONV --> P10A[plik .p10a<br/>wyrównanie 16 KB]
    end
    subgraph device[Pixel 10a]
        P10A -->|mmap| W[wagi w pamięci]
        TOK[tokenizer] --> PRE
        W --> PRE[prefill<br/>GEMM: Mali-G715 lub CPU]
        PRE --> KV[(stronicowany bufor KV<br/>INT8)]
        W --> DEC[dekodowanie<br/>GEMV: X4 + 3× A720]
        KV <--> DEC
        DEC --> SAMP[sampler] --> OUT[tokeny]
        SAMP -->|kandydaci| SPEC[spekulacja n-gramowa]
        SPEC --> DEC
        MON[monitor pamięci i temperatury] -.-> DEC
        MON -.-> KV
    end
```

Pamięć jest wspólna dla CPU i GPU, więc bufory Vulkana z flagami `HOST_VISIBLE | HOST_COHERENT` pozwalają przekazać wynik prefillu do dekodowania bez kopiowania.

## Format wag `.p10a`

Powód istnienia: uniknąć parsowania GGUF w czasie działania i mieć pełną kontrolę nad wyrównaniem i kolejnością bajtów.

```text
[0x0000 .. 0x3FFF]  nagłówek, dopełniony do 16 KB: magic "P10A", wersja, liczba tensorów, flagi,
                    offset tablicy, offset danych, konfiguracja modelu
[0x4000 .. ]        tablica tensorów, dopełniona do 16 KB: hash nazwy (FNV-1a 64), typ, kształt, offset, rozmiar
[n × 16 KB]         dane tensora 0
[m × 16 KB]         dane tensora 1
...
```

| Typ | Układ bloku | bpw | Uwagi |
| --- | --- | --- | --- |
| `FP32` | — | 32 | wagi RMSNorm |
| `FP16` | — | 16 | embeddingi |
| `Q4_0` | 32 wagi: skala FP16 (2 B) + 16 B półbajtów, wartość = półbajt − 8 | 4,5 | zgodny z `Q4_0` z llama.cpp, co ułatwia konwersję i test zgodności |
| `Q2_LUT` | 32 wagi: skala FP16 (2 B) + dwie płaszczyzny bitowe po 4 B; waga = 2·kod − 3 ∈ {−3, −1, +1, +3} | 2,5 | patrz zastrzeżenie o pochodzeniu wag |
| `INT8` | symetryczny, skala na blok | 8 | aktywacje i bufor KV |

Do rozstrzygnięcia przed zamrożeniem formatu:

- **Kolejność wag w `Q4_0`.** Szkielet trzyma wiersz po wierszu. Raport proponuje przeplot po 4 wiersze, żeby jedna linia cache zasilała cztery akumulatory `sdot`. Zysk do zmierzenia w Etapie 3; format powinien mieć pole wersji układu.
- **Embeddingi współdzielone z głowicą wyjściową.** Część modeli (m.in. Llama 3.2) nie ma osobnego `output.weight`. Format i loader muszą to obsłużyć.
- **Konwencja RoPE** jako pole konfiguracji — pary przeplatane (Llama w GGUF) albo połówki (Qwen, Gemma).
- **Tokenizer i szablon czatu** w tym samym pliku albo obok; szkielet ich nie przewiduje.

> [!WARNING]
> **Skąd wziąć wagi 2-bitowe.** `Q2_LUT` to tylko sposób zapisu. Zaokrąglenie istniejącego modelu do czterech poziomów daje bełkot. Realne źródła to modele trenowane pod niski bit (BitNet b1.58, rodzina Bonsai), gotowe kwanty kodowe z `cactus-compute/engine` albo własny potok z rotacją Hadamarda i kalibracją, jak w `lutmac` i `pixel-tensor-npu`. Wybór modelu i źródła wag jest osobną decyzją i może wymusić inny układ bloku, np. trójwartościowy.

## Wątki i rdzenie

Tensor G4 jest silnie asymetryczny: X4 jest według raportu o 35–50% szybszy na wątek niż A720, a A520 są na tyle wolne, że opóźniają bariery i zabierają przepustowość magistrali.

- Topologia wykrywana przy starcie z `cpuinfo_max_freq`: najwyższa częstotliwość to klaster big, druga to mid, reszta little. Dekodowanie używa big + mid.
- Każdy wątek przypina się przez `sched_setaffinity`. W aplikacji działa to tylko w zakresie cpusetu, który system przydzielił procesowi; dla procesu w tle może to być sam klaster little.
- Praca dzielona na małe kafle wierszy (32–64), które wątki pobierają atomowym licznikiem. Szybszy rdzeń sam bierze więcej, bez strojenia proporcji. Alternatywą z dokumentu Canvas jest podział statyczny z wagami, punkt startowy 34/22/22/22.
- Między warstwami w obrębie tokena wątki czekają aktywnie, żeby nie płacić za budzenie przez futex i nie dać zarządcy częstotliwości powodu do zbicia zegara. **Między tokenami i po zakończeniu generowania muszą zasypiać** — aktywne czekanie grzeje telefon tak samo jak praca.

Token modelu 3B to 28 warstw × 4 bariery, czyli ponad sto synchronizacji. Koszt jednej trzeba zmierzyć, nie zakładać.

## Kernele CPU

| Kernel | Instrukcje | Etap |
| --- | --- | --- |
| GEMV `Q4_0` × aktywacje INT8 | `sdot` (`vdotq_s32`), później wariant wielowierszowy i SVE | 2 → 3 |
| GEMV `Q2_LUT` | tablice 16-elementowe na grupę 4 aktywacji, `TBL` (`vqtbl1q_s8`), bez mnożeń | 4 |
| GEMM do prefillu na CPU | `smmla` (`i8mm`) | 5, jeśli GPU zawiedzie |
| RMSNorm, SwiGLU, softmax, RoPE | NEON FP32 | 2 |
| Uwaga na buforze KV w INT8 | `sdot` na kluczach, akumulacja wartości | 2 → 3 |

Tożsamość, na której stoi `Q2_LUT`: dla wagi `w = (2·b0 − 1) + 2·(2·b1 − 1)` suma po czterech wagach równa się `LUT[półbajt b0] + 2·LUT[półbajt b1]`, gdzie `LUT[i]` to suma czterech aktywacji ze znakami wziętymi z bitów `i`. Tablice buduje się raz na wektor aktywacji i używa dla wszystkich wierszy macierzy.

Aktywacje są kwantyzowane do INT8 w locie, blokami po 32 z własną skalą. To źródło błędu numerycznego, którego llama.cpp w tej ścieżce nie ma w takiej postaci, więc test zgodności musi patrzeć na tokeny, nie tylko na podobieństwo kosinusowe wektorów.

## Backend Vulkan (prefill)

Założenia do potwierdzenia przez `vulkaninfo`: `subgroupSize = 16`, brak `VK_KHR_cooperative_matrix`, dostępne FP16 i pamięć 8/16-bitowa.

- Potok z `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (16) i `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`.
- Redukcje przez `subgroupAdd`. Uwaga: specyfikacja nie gwarantuje, że jeden wiersz `local_size_x = 16` to dokładnie jedna podgrupa; trzeba to sprawdzić testem zgodności z CPU.
- Kafelkowany GEMM w FP16 z akumulacją w FP32.
- Całe przejście po warstwach nagrane w jednym buforze komend, żeby ograniczyć koszt sterownika.
- Kompilacja shaderów (`glslc`) w CMake.

Dekodowanie na GPU jest opcją, nie celem: ogólny backend Vulkana w llama.cpp daje na tym GPU 7–8 tok/s, mniej niż CPU.

## Pamięć

**Bufor KV** w blokach po 16 tokenów, kwantyzowany symetrycznie do INT8 ze skalą FP16 na parę token–głowa. Bloki pochodzą z puli zaalokowanej przy starcie, żeby dopisanie tokena nie wołało alokatora.

**Ochrona przed `lmkd`.** Monitor czyta `MemAvailable` z `/proc/meminfo` i `some avg10` z `/proc/pressure/memory`:

| Stan | Reakcja |
| --- | --- |
| `MemAvailable` > rozmiar modelu + 1,2 GB | `MADV_WILLNEED` na wagach |
| pośrednio | zwykłe `mmap`, strony zarządza jądro |
| `MemAvailable` < ~800 MB albo rosnące PSI | stop dla wzrostu KV, ostrzeżenie, `MADV_DONTNEED` na zimnych stronach |

Progi są punktem startowym z raportu (wzorzec z `nareshis21/Truelarge-RT`), do kalibracji na urządzeniu.

## Spekulacja i termika

Gdy dekodowanie zbliży się do `B_eff`, jedyną dźwignią bez utraty jakości jest $L > 1$:

1. **Wyszukiwanie n-gramów w prompcie.** Zero dodatkowej pamięci: dopasować ostatnie 3–4 tokeny do kontekstu i zweryfikować kilku kandydatów w jednym przejściu wsadowym, które czyta wagi tylko raz.
2. **Mikro-drafter** (~0,6B w 2 bitach, ~170 MB) z weryfikacją dającą wynik identyczny z dekodowaniem bez spekulacji.

**Regulator termiczny** czyta `/sys/class/thermal/thermal_zone*/temp` i przy rosnącej temperaturze łagodnie zwalnia (krótsze okno spekulacji, przerwy między tokenami, mniej wątków), zanim system obetnie zegary skokowo. Ze względu na [pomiary ciągłe](sprzet-i-roofline.md#termika-w-praktyce) nie jest to dodatek na koniec — pomiar termiczny wchodzi do kryteriów od Etapu 1, a regulator od Etapu 3.

## Granica z aplikacją

Wąskie API w C (`extern "C"`): załaduj model, utwórz sesję, podaj tokeny lub tekst, odbierz tokeny przez wywołanie zwrotne, zwolnij. Do wołania z Dart FFI albo JNI. Kształt API zależy od [decyzji](../README.md#decyzje-do-podjęcia) o tym, czy silnik trafia do aplikacji, czy zostaje narzędziem wiersza poleceń.
