# Sprzęt i model roofline: Pixel 10a (Tensor G4)

> [!important]
> Etap 1 jest wykonany. Zmierzone wartości są w [profil-urzadzenia.md](profil-urzadzenia.md) i mają pierwszeństwo przed szacunkami z tego dokumentu: przepustowość to 30 GB/s na zimno i 21 GB/s w pracy ciągłej (nie 40–52), strony pamięci mają 4 KB (nie 16), system to Android 17.

Kolumna „Status" mówi, skąd pochodzi liczba: **potwierdzone** (sprawdzone niezależnie od raportu), **raport** (podane przez Gemini z przypisem, niezweryfikowane), **do pomiaru** (rozstrzyga Etap 1 na urządzeniu).

## Mapa zasobów

| Podsystem | Wartość | Status | Konsekwencja |
| --- | --- | --- | --- |
| SoC | Google Tensor G4, Samsung 4 nm | potwierdzone | Ten sam krzem co Pixel 9 i 9a, więc pomiary z tych telefonów się przenoszą |
| CPU big | 1× Cortex-X4 @ 3,1 GHz (zwykle `cpu7`) | potwierdzone | Wątek główny dekodowania |
| CPU mid | 3× Cortex-A720 @ 2,6 GHz (zwykle `cpu4–6`) | potwierdzone | Wątki robocze dekodowania |
| CPU little | 4× Cortex-A520 @ ~1,95 GHz (zwykle `cpu0–3`) | potwierdzone | Wyłączone z dekodowania |
| Numeracja rdzeni | jak wyżej | do pomiaru | Nigdy nie wpisywać na sztywno; czytać `cpuinfo_max_freq` |
| ISA | ARMv9.2-A: `asimd`, `asimddp`, `fphp`, `i8mm`, `bf16` | do pomiaru | Bazowe flagi kompilacji |
| SVE / SVE2 | dostępne | raport | Opcjonalna ścieżka kerneli; sprawdzić w `/proc/cpuinfo` |
| SME | brak; `+sme` kończy się `SIGILL` | raport | Nie dodawać flagi |
| GPU | ARM Mali-G715 MC7, Vulkan 1.3 | potwierdzone | Kandydat na prefill |
| Podgrupy Vulkana | `subgroupSize = 16`, min = max | raport | Kształt redukcji w shaderach |
| `VK_KHR_cooperative_matrix` | brak | raport | Redukcje przez `subgroupAdd` |
| FP16 i INT8 w shaderach | `VK_KHR_shader_float16_int8`, `VK_KHR_16bit_storage` | raport | Prefill w FP16 |
| RAM | 8 GB LPDDR5X-8533, szczyt 68,26 GB/s | raport | Podstawa modelu roofline |
| Budżet procesu | 3,2–4,2 GB RSS przed `lmkd` | raport | Górna granica wag + KV + aktywacji |
| NPU | DarWINN, sterownik `/dev/edgetpu` | potwierdzone dla Pixela 9 | Poza zakresem: wymaga roota, patrz [sciezka-npu.md](sciezka-npu.md) |
| Pamięć masowa | UFS 3.1, ~1,8–2,1 GB/s sekwencyjnie | raport | Za wolna na dekodowanie z dysku |
| Strony pamięci | 16 KB | do pomiaru | Wyrównanie ELF i pliku wag do 16 384 B |
| System | Android 16 przy premierze | raport | API 35+ |
| Termika | 81,6–82,6% stabilności w 3DMark Wild Life Extreme | raport | Patrz niżej — dla LLM to za optymistyczny obraz |

### Termika w praktyce

Benchmark graficzny obciąża GPU; dekodowanie LLM obciąża cztery rdzenie CPU i magistralę pamięci. Jedyny znany mi pomiar ciągłego dekodowania na Tensor G4 pochodzi z `xThr45hx-npu/pixel-tensor-npu` (Pixel 9 Pro XL, LFM2.5-8B-A1B, 4000 tokenów od zimnego startu):

| | CPU | NPU |
| --- | --- | --- |
| Czas całości | 899 s | 360 s |
| Temperatura rdzeni big | 75–91 °C | 28 → 40 °C |
| Zachowanie | dławienie po ~11 min, ostatnie 100 tokenów w 0,5 tok/s | płasko 11,2 tok/s |

Pixel 10a ma podobno lepsze odprowadzanie ciepła niż 9a, ale skala zjawiska jest taka, że **wynik z krótkiego biegu nie mówi nic o użyteczności silnika**. Każdy benchmark w tym projekcie powinien mieć wariant ciągły (co najmniej 10 minut lub 2000 tokenów) z zapisem temperatury i częstotliwości rdzeni.

## Model roofline

W dekodowaniu autoregresyjnym każdy token wymaga przeczytania wszystkich wag i całego używanego bufora KV, więc prędkość ogranicza przepustowość pamięci:

$$\text{tok/s} \le \frac{B_{\text{eff}}}{D_{\text{weights}} + D_{\text{KV}}} \cdot L$$

- $B_{\text{eff}}$ — efektywna przepustowość odczytu osiągana przez używane rdzenie (GB/s),
- $D_{\text{weights}} + D_{\text{KV}}$ — bajty czytane na jedno przejście (GB),
- $L$ — tokeny zatwierdzane na przejście; 1 dla zwykłego dekodowania, więcej przy spekulacji.

Trzy dźwignie to więc: zbliżyć $B_{\text{eff}}$ do sprzętowego sufitu, zmniejszyć liczbę bitów na wagę, zatwierdzać więcej niż jeden token na przejście.

Prefill jest inny: to mnożenie macierz–macierz ograniczone mocą obliczeniową, a nie pamięcią. Stąd pomysł podziału pracy — prefill na GPU, dekodowanie na CPU.

### Tabela z raportu

Szacunki analityczne dla $L = 1$ i krótkiego kontekstu ($D_{\text{KV}} \approx 0$). To nie są pomiary.

| Model | Kwantyzacja | Wagi (GB) | Sufit przy 68,3 GB/s (tok/s) | „Realnie" przy 40–52 GB/s (tok/s) | Mieści się w 8 GB |
| --- | --- | --- | --- | --- | --- |
| 0,6B | Q4_K_M / CQ2 / 1,58b | 0,36 / 0,17 / 0,13 | 188 / 405 / 520 | 110–143 / 237–308 / 305–396 | tak |
| 1,0B | Q4_K_M / CQ2 / 1,58b | 0,61 / 0,28 / 0,22 | 113 / 243 / 312 | 66–86 / 142–185 / 183–238 | tak |
| 1,7B | Q4_K_M / CQ2 / 1,58b | 1,03 / 0,48 / 0,37 | 66 / 143 / 184 | 39–51 / 84–109 / 108–140 | tak |
| 2,0B | Q4_K_M / CQ2 / 1,58b | 1,21 / 0,56 / 0,44 | 56 / 121 / 156 | 33–43 / 71–92 / 91–119 | tak |
| 3,0B | Q4_K_M / CQ2 / 1,58b | 1,82 / 0,84 / 0,66 | 38 / 81 / 104 | 22–29 / 47–62 / 61–79 | tak, z KV w INT8 |
| 4,0B | Q4_K_M / CQ2 / 1,58b | 2,30 / 1,07 / 0,83 | 30 / 64 / 82 | 17–23 / 37–49 / 48–63 | tak, z kontrolą KV |
| 7,0B | Q4_K_M / CQ2 / 1,58b | 4,24 / 1,97 / 1,53 | 16 / 35 / 45 | 9–12 / 20–26 / 26–34 | Q4 nie; niższy bit tak |

### Dlaczego kolumna „realnie" jest niepewna

Zakres 40–52 GB/s raport wyprowadza z założenia, że ciągły odczyt osiąga 59–76% szczytu. Nikt tego na Tensor G4 nie zmierzył. Dostępne pomiary mówią co innego:

| Pomiar | Źródło | Implikowane $B_{\text{eff}}$ |
| --- | --- | --- |
| llama.cpp z SVE, Llama-3.2-3B Q4_K_M, Pixel 9 Pro: 12 tok/s | raport (wątek Reddit) | ~22–24 GB/s |
| llama.cpp bez SVE, ten sam model: 9 tok/s | raport | ~16–18 GB/s |
| llama-bench, Qwen2.5-1.5B, Tensor G3: 19–22 tok/s | `qbnasasn/Google-Tensor-Chips` | ~20 GB/s, jeśli model był w Q4 (inny układ, tylko dla skali) |

Llama.cpp nie jest tu zły z powodu abstrakcji; kernele `sdot` ma dopracowane. Jeśli więc osiąga ~23 GB/s, to możliwe są dwa światy:

- **Świat A: sprzęt daje 40+ GB/s na czterech rdzeniach.** Wtedy llama.cpp traci połowę na wolnych rdzeniach, barierach i układzie wag, a dedykowany silnik może podwoić wynik Q4. Plan Gemini działa w całości.
- **Świat B: sprzęt daje 25–30 GB/s.** Wtedy llama.cpp jest już blisko sufitu, kernele Q4 dadzą 10–25%, a jedyne duże dźwignie to mniej bitów na wagę i $L > 1$.

Który świat jest prawdziwy, rozstrzyga jedna liczba z Etapu 1: odczyt strumieniowy bufora większego niż cache na rdzeniach X4 + 3× A720. Od niej zależy kolejność dalszych etapów.

Druga rzecz pominięta w tabeli to $D_{\text{KV}}$. Przy długim kontekście bufor KV przestaje być pomijalny:

| Kontekst (model 3B, GQA: 28 warstw, 8 głów KV, `head_dim` 128) | FP16 | INT8 | INT4 |
| --- | --- | --- | --- |
| 2K | 224 MiB | 112 MiB | 56 MiB |
| 4K | 448 MiB | 224 MiB | 112 MiB |
| 8K | 896 MiB | 448 MiB | 224 MiB |
| 16K | 1792 MiB | 896 MiB | 448 MiB |

Przy 8K kontekstu w FP16 na każdy token czyta się dodatkowo 0,9 GB, czyli połowę wag modelu 3B w Q4. Kwantyzacja KV do INT8 oszczędza więc nie tylko RAM, ale też przepustowość, i tempo dekodowania spada wraz z zapełnianiem kontekstu niezależnie od jakości kerneli.

### Prefill

| Ścieżka | Założenie raportu | Szacunek (3B / 1B) | Pomiar dla porównania |
| --- | --- | --- | --- |
| CPU, 4 rdzenie, INT8 `i8mm` | 400–650 GOPS efektywnie | 67–108 / 200–325 tok/s | CPU na G4, LFM2.5: `pp64` 80 tok/s |
| GPU Mali-G715, FP16 | 0,9–1,5 TFLOPS efektywnie | 150–250 / 450–750 tok/s | brak |
| NPU (wymaga roota, poza zakresem) | — | — | 112–142 tok/s na G4, LFM2.5 |

Szacunek dla GPU zakłada, że FP16 jest dwa razy szybsze niż FP32 i że shader osiąga 27–45% szczytu. To do zmierzenia; raport przytacza też wynik llama.cpp z Vulkanem na Pixelu 9 Pro XL: 7–8 tok/s dekodowania, co pokazuje, że ogólny backend Vulkana na Mali jest daleko od tych liczb.

## Lista pomiarów na Etap 1

1. `getprop ro.product.model`, `ro.hardware`, `ro.build.version.sdk`, `getconf PAGE_SIZE`.
2. `/proc/cpuinfo` (linia `Features`) i `cpuinfo_max_freq` każdego rdzenia.
3. `vulkaninfo`: `subgroupSize`, obsługiwane etapy i operacje podgrup, lista rozszerzeń, typy pamięci.
4. Odczyt strumieniowy 256–512 MB: sam X4; X4 + 3× A720; wszystkie 8 rdzeni. Każdy wariant przez 60 s z logiem temperatury.
5. `/proc/meminfo` i `/proc/pressure/memory` na świeżo uruchomionym telefonie i z kilkoma aplikacjami w tle.
6. Bazowy llama.cpp (z SVE i bez) na tym samym modelu, który będzie pierwszym celem silnika: tok/s w biegu krótkim i 10-minutowym.

Wyniki zapisać w `docs/profil-urzadzenia.md` i `benchmarks/`; dopiero z nimi aktualizować tabelę celów.
