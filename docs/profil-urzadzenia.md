# Profil urządzenia: Pixel 10a

Pomiary z 16 grudnia 2026 na docelowym telefonie, bez roota, przez `adb shell`. Surowe wyniki są w [benchmarks/](../benchmarks/). Ten dokument zastępuje szacunki z [sprzet-i-roofline.md](sprzet-i-roofline.md) tam, gdzie się różnią.

## Tożsamość

| | Wartość | Skąd |
| --- | --- | --- |
| Model | Pixel 10a (`stallion`) | `getprop ro.product.model` |
| SoC | Tensor G4 | `getprop ro.soc.model` |
| System | Android 17, SDK 37, build `CP2A.260605.012` | `getprop` |
| Rozmiar strony | **4096 B** | `getconf PAGE_SIZE` |
| RAM | 7,39 GiB (`MemTotal` 7 752 904 kB), zram 3,7 GiB | `/proc/meminfo` |
| Wolne po zamknięciu aplikacji | ~3,8 GB `MemAvailable` | `/proc/meminfo` |

## Procesor

| Klaster | Rdzenie | Część | Maks. częstotliwość |
| --- | --- | --- | --- |
| big | `cpu7` | Cortex-X4 (`0xd82`) | 3105 MHz |
| mid | `cpu4–6` | Cortex-A720 (`0xd81`) | 2600 MHz |
| little | `cpu0–3` | Cortex-A520 (`0xd80`) | 1950 MHz |

Flagi z `/proc/cpuinfo`: `asimd asimddp fphp asimdhp i8mm bf16 sve sve2 svei8mm svebf16 sha3 sm4 paca pacg bti` i inne. Jest SVE i SVE2, nie ma SME. Zarządca częstotliwości: `sched_pixel`.

## Co się różni od raportu Gemini

| Raport | Pomiar |
| --- | --- |
| Strony pamięci 16 KB | 4 KB |
| Android 16 | Android 17 |
| Przepustowość ciągła 40–52 GB/s | 30 GB/s na zimno, 21 GB/s po dwóch minutach |
| Bezpieczny RSS 3,2–4,2 GB | zależy od tego, co jeszcze działa: z otwartym POS-em (2,7 GB) zostaje ~1,1 GB i system stronicuje |

## Co widać bez roota

| Źródło | Dostęp z `adb shell` |
| --- | --- |
| `/sys/devices/system/cpu/*/cpufreq/*` | tak |
| `/sys/class/thermal/*` | **nie** |
| `/proc/pressure/memory` | **nie** |
| `dumpsys thermalservice` | tak: `BIG`, `MID`, `LITTLE`, `G3D`, `TPU`, `VIRTUAL-SKIN` |
| `sched_setaffinity` na dowolny rdzeń | tak (w powłoce; w aplikacji ogranicza cpuset) |

Temperatury i częstotliwości zbiera więc skrypt po stronie komputera ([scripts/run_on_device.py](../scripts/run_on_device.py)), co 5 s.

## Przepustowość pamięci

Narzędzie [bench/memory_bandwidth.cpp](../bench/memory_bandwidth.cpp): każdy wątek przypięty do rdzenia czyta w kółko własny bufor 128 MB instrukcjami NEON. Start od 36 °C, POS zamknięty, telefon na ładowarce. Plik: `benchmarks/memory-bandwidth.json`.

| Rdzenie | GB/s (3 s, na zimno) |
| --- | --- |
| X4 | 27,0 |
| jeden A720 | 26,6 |
| 3× A720 | 29,5 |
| **X4 + 3× A720** | **30,6** |
| 4× A520 | 9,6 |
| wszystkie 8 | 29,7 |

Wnioski:

- **Magistrala nasyca się przy ~30 GB/s**, czyli na 44% teoretycznego szczytu LPDDR5X-8533. Jeden duży rdzeń bierze z tego 88%; kolejne rdzenie prawie nic nie dodają.
- **Małe rdzenie nie pomagają.** Osiem wątków daje mniej niż cztery.
- To jest „świat B" z [sprzet-i-roofline.md](sprzet-i-roofline.md#dlaczego-kolumna-realnie-jest-niepewna): silnik ogólny nie traci połowy na abstrakcjach, bo nie ma czego tracić. Zysk trzeba brać z mniejszej liczby bajtów czytanych na token.

### Pod obciążeniem ciągłym

Trzy minuty na X4 + 3× A720:

| Czas | GB/s | X4 | A720 | Temp. big / mid |
| --- | --- | --- | --- | --- |
| 0–50 s | 28–30 | 3105 MHz | 2600 MHz | do 95 / 96 °C |
| 60–110 s | 23–25 | 1,9–2,4 GHz | 1795 MHz | ~80 / 76 °C |
| 120–180 s | ~21 | 0,7–1,6 GHz | 1795 MHz | ~67 / 68 °C |

- Rdzenie dochodzą do 95 °C w **20 sekund**. Po minucie system obcina zegary i przepustowość spada o 30%.
- Stan ustalony to ~21 GB/s przy ~67 °C. Skóra telefonu doszła do 37,7 °C.
- Dla modelu czytającego 3 GB na token oznacza to sufit ~10 tok/s w pierwszej minucie i ~7 tok/s potem dla każdego silnika na CPU.

### Temperatura obudowy

Budżet cieplny zależy od temperatury obudowy (`VIRTUAL-SKIN`), nie tylko rdzeni. Ten sam bieg 64 tokenów dał 10,4 tok/s przy starcie z 30,7 °C i 9,0 tok/s z 35,8 °C, choć rdzenie w obu przypadkach miały poniżej 45 °C. Po serii obciążeń obudowa stygnie z 36 do 33 °C przez kilka minut. Każde porównanie musi startować z tej samej temperatury obudowy.

GPU zachowuje się inaczej: trzy biegi LiteRT-LM na Mali-G715 podniosły obudowę z 32,8 do 34,3 °C i nie spowodowały dławienia.

## Kernel Q4 na tym układzie

Iloczyn macierz–wektor na wagach `Q4_0`, 2560 kolumn ([bench/kernel_speed.cpp](../bench/kernel_speed.cpp), `benchmarks/kernel-speed-v1.json`):

| Rdzenie | Dane w L2 | Strumień 128 MB na wątek |
| --- | --- | --- |
| X4 | 16,6–18,6 GB/s | 9,1 GB/s |
| jeden A720 | 10,7–11,2 GB/s | 9,3 GB/s |
| X4 + 3× A720 | — | 26,1–29,0 GB/s |

- Cortex-A720 ma dwa potoki wektorowe i to one ograniczają kernel: liczy się liczba operacji wektorowych na blok, nie liczba instrukcji.
- Cztery wątki razem dochodzą do granicy magistrali, więc pojedynczy wątek nie musi.
- SVE2 ma tu 128 bitów, czyli tyle co NEON, i nic nie przyspiesza.
