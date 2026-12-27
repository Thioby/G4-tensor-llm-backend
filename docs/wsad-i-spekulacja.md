# Przebieg wsadowy i drafter MTP

Pomiary z 22 grudnia 2026, Pixel 10a, ten sam protokół co w [benchmarkach](benchmarki.md#protokół). Surowe wyniki: [benchmarks/compare/](../benchmarks/compare/).

## Wynik

| Gemma 4 E4B, prompt czatu | 256 tokenów, biegi 1 / 2 / 3 | 1500 tokenów ciągiem | Szczyt: rdzenie / obudowa (256) |
| --- | --- | --- | --- |
| **Nasz silnik, CPU + drafter** | **17,4 / 16,8 / 16,6** | 13,1 | 91 / 37,1 °C |
| LiteRT-LM GPU, spekulacja | 11,9 / 13,4 / 13,5 | **13,3** | 74 / 33,7 °C |

- W odpowiedziach do 256 tokenów jesteśmy szybsi o 23–47%. Przy 1500 tokenach jest remis, bo CPU się dławi, a GPU nie.
- Prefill 512 tokenów: 57–66 tok/s (przedtem 14–17). GPU robi 255–309, więc przy długich promptach LiteRT nadal wygrywa.
- Wynik zależy od tekstu. Cztery prompty bez przerw: angielski 16,4, polski 12,6, kod 17,6, JSON 20,7 tok/s. LiteRT zmierzono tylko na angielskim.
- Pliki wag obu silników to różne kwantyzacje tego samego modelu; porównujemy szybkość, nie jakość.

## Co pokazało profilowanie

`simpleperf stat` starego silnika: A720 wykonywał ~1 operację wektorową na cykl z 2 możliwych i 31–36% cykli czekał na pamięć, X4 ~0,9 z 4. Obliczenia stały bezczynnie, więc kilka tokenów na jeden odczyt wag jest prawie darmowe. Kernel `Q4_0`, 2560 kolumn, X4 + 3× A720:

| Tokenów naraz | Odczyt wag | Praca względem jednego tokenu |
| --- | --- | --- |
| 1 | 27,5 GB/s | 1× |
| 2 | 27,0 GB/s | 2,0× |
| 4 | 24,3 GB/s | 3,5× |
| 6 | 20,0 GB/s | 4,4× |
| 8 | 16,1 GB/s | 4,7× |

## Co zmieniono

| Zmiana | Efekt |
| --- | --- |
| Kernel `smmla`: dwa wiersze × dwa tokeny | umożliwia wszystko poniżej |
| Drafter MTP Google (4 warstwy × 256, czyta KV modelu) | 1,8–4,3 tokenu na przebieg; krok draftu ~1,2 ms |
| Projekcja wejść warstw na `bfmmla` | 7,2 → 3,0 ms na przebieg 4-tokenowy |
| Leniwa warstwa wyjściowa (dalsze tokeny tylko po trafieniu) | 12–14 → 7,8 ms |
| Blokowanie kolumn w macierzy 10240 | ~5% kernela |
| Wspólny odczyt KV dla wsadu, `fmlal`, pomijanie wag równych zeru w FP16 | uwaga ~25% tańsza względem FFN przy kontekście 700 |
| GELU i softmax wektorowo, prace między mnożeniami równolegle | usuwa `tanhf`/`expm1f` z profilu |

Każdy token liczy się tak samo niezależnie od wielkości wsadu, więc **spekulacja nie zmienia wyniku**: sprawdzone token w token na 4 promptach (96–100 tokenów).

## Długość draftu

Koszt przebiegu dla 1 / 2 / 4 / 6 / 8 tokenów: 115 / 125 / 147 / 185 / 230 ms. Drugi token w parze jest prawie darmowy, więc draft ma zawsze nieparzystą długość. Kolejną parę dokładamy, gdy szansa na przyjęcie wszystkich dotychczasowych przekracza 0,55 (próg rośnie 1,25× na parę). W symulacji na 311 zapisanych draftach daje to ~7% względem stałych trzech.

Drafter jest zbyt pewny siebie: deklaruje 73%, trafia w 54% pierwszych zgadnięć. Tak samo zachowuje się para QAT (76% / 55%). Wejście, KV, pozycja i skala zgadzają się z kodem HF i llama.cpp, ale nie porównano liczb z działającą implementacją referencyjną, więc błędu nie da się w pełni wykluczyć.

## Co się nie sprawdziło

- **Mniej kandydatów w warstwie wyjściowej.** Na polskim tekście prawdziwy token był na 965. miejscu listy, więc zostaje 4096.
- **Bez X4 albo z dwoma A720.** Oba mniejsze zestawy rdzeni są wolniejsze o 13–27%, także na ciepło.
- **Stałe długie drafty (5–7).** Opłacają się tylko na JSON-ie.

## Model QAT

Silnik czyta też oficjalny `google/gemma-4-E4B-it-qat-q4_0-gguf` (embeddingi `Q6_K`). Czyta tyle samo bajtów na przebieg i ma podobną akceptację draftu, a był trenowany pod 4 bity.

## Jak powtórzyć

```sh
python3 tools/convert_drafter.py model.safetensors gemma-4-E4B-it-drafter.gguf
adb push gemma-4-E4B-it-drafter.gguf /data/local/tmp/g4bench/models/
adb push bench/prompts/. /data/local/tmp/g4bench/prompts/
./g4_run --model models/gemma-4-E4B-it-Q4_0.gguf --drafter models/gemma-4-E4B-it-drafter.gguf \
  --tokens $(cat prompts/english.txt) --generate 256 --threads 4 --output-candidates 4096
```

`model.safetensors` pochodzi z `google/gemma-4-E4B-it-assistant` (dla QAT: `google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant`). GGUF draftera z `ggml-org` nie zawiera centroidów i się nie nadaje.

## Backend GPU (Vulkan)

Flaga `--gpu`. Wszystkie warstwy transformera liczy Mali-G715; na CPU zostają osadzenia tokenów, projekcja wejść warstw, dokładny wybór tokenu i drafter. Prompt angielski, ten sam protokół:

| | 256 tokenów, biegi 1 / 2 / 3 | 1500 tokenów ciągiem | Prefill 512 | Szczyt: rdzenie / obudowa (256) |
| --- | --- | --- | --- | --- |
| **Nasz silnik, GPU + drafter** | **21,1 / 20,9 / 20,9** | **20,4** | **202–209** | 87 / 35,8 °C |
| Nasz silnik, CPU + drafter | 17,4 / 16,8 / 16,6 | 13,1 | 57–66 | 91 / 37,1 °C |
| LiteRT-LM GPU, spekulacja | 11,9 / 13,4 / 13,5 | 13,3 | 255–309 | 74 / 33,7 °C |

Krótkie biegi po 64 tokeny: angielski 17,9, polski 16,7, kod 23,6, JSON 28,5 tok/s.

### Zgodność

- Spekulacja nie zmienia wyniku na GPU: 4 prompty po 64 tokeny i 2 prompty po 32 tokeny za prefillem 700 (poza oknem 512) są identyczne z generowaniem po jednym tokenie.
- GPU i CPU dają te same tokeny do 226. włącznie na prompcie angielskim i na wszystkich 32 po prefillu 700 (angielski, polski). Zaokrąglenia są inne, więc przy prawie równych kandydatach mogą się rozejść.

### Co decydowało o szybkości

| Zmiana | Efekt (przebieg 8 tokenów) |
| --- | --- |
| Podział kolumn między 4 podgrupy w macierzach poniżej 8192 wierszy, 16 podgrup poniżej 1024 | `down` 50 → 23 ms, `egate` 17 → 3 ms, q/k/v 14 → 9 ms |
| Dwa czuwające wątki CPU w czasie pracy GPU | części na CPU 3–4× szybsze; bez tego rdzenie zrzucają taktowanie |
| Podział pozycji między podgrupy przy sumowaniu wartości | 19 → 7 ms przy kontekście 700 |
| Zapytania w rejestrach jako FP16, jedna pozycja naraz przy liczeniu wyników uwagi | 17,5 → 7 ms przy kontekście 700 |
| Każdy wątek liczy 4 kolumny klucza dla 4 pozycji, sumowanie między wątkami na końcu zamiast po każdej pozycji | uwaga 13,4 → 11,0 ms (E2B) i 14,6 → 12,0 ms (E4B) przy kontekście 800, prefill E2B ~4% szybszy |
| Wstępny ranking słownika na GPU, wszystkie tokeny paczki za jednym odczytem tabeli znaków | wybór tokenu na E2B: JSON 11,3 → 9,3 ms, kod 7,7 → 7,0 ms; pisanie średnio o ~2% szybsze, tokeny te same |

Ranking porównuje znaki wag z wartościami zaokrąglonymi do 4 bitów i uciętymi przy 5 odchyleniach. Skalowanie do największej wartości gubiło najlepszy token w 9 z 498 przypadków, z ucięciem w 4 z 478, a na CPU w 3 z 478. Shader liczy jeden wiersz na wątek: przy 2 lub 4 wierszach brakuje rejestrów i 8 tokenów trwa 53–129 ms zamiast 5.

Przebieg GPU na 2 / 8 tokenów: 84 / 95 ms (pomiar przed ostatnią zmianą uwagi). Dodatkowe tokeny są prawie darmowe, więc próg draftu na GPU to 0,35 zamiast 0,55.

### Sprawdzone i odrzucone (26 grudnia 2026, E2B)

| Pomysł | Wynik |
| --- | --- |
| Ładowanie wag o 1 / 2 bloki wcześniej | bez zmian / o 20% wolniej |
| `gate`, `up` i kwantyzacja w jednym shaderze | FFN 32,4 → 34 ms |
| `egate` i mieszanie wartości scalone z kwantyzacją | po ~0,3 ms, w granicach szumu |
| Mieszanie wartości w FP16 | o ~0,8 ms wolniej |
| CPU budzone na 1 ms co 4 ms zamiast stałego czuwania | 55 → 35 tok/s |
| Próg draftu 0,5 lub 0,65 zamiast 0,35 | angielski do 4% szybciej, polski i JSON wolniej |
| Wybór 4 tokenów naraz zamiast 2 | bez zmian |

Bariery kosztują same w sobie mało. Bez nich GPU jest szybsze o ~14 ms na przebieg, ale głównie dlatego, że kolejne kroki się nakładają.

### Ograniczenia

- Za oknem 512 tokenów spekulacja może zmienić wynik na prawie równych kandydatach: podział pozycji przy sumowaniu zależy wtedy od wielkości paczki. Na E2B widać to i w starym, i w nowym shaderze uwagi.
- Wagi leżą w pamięci GPU (~2,3 GB), której system nie może zwolnić tak jak stron pliku GGUF. Strony pliku zwalniamy po skopiowaniu.
- Prefill jest nadal ~1,2–1,5× wolniejszy od LiteRT (pomiar LiteRT z 16 grudnia).
- Czuwające wątki zużywają energię; poboru prądu nie mierzono.

### Czytanie promptu

Prompt nie jest ograniczony pamięcią, tylko obliczeniami, więc ma osobny shader [multiply_prompt.comp](../shaders/multiply_prompt.comp) na macierzach kooperacyjnych int8 (4×16×16, `VK_KHR_cooperative_matrix`), po 64 lub 32 tokeny. Wyniki: [g4-gpu-prefill.json](../benchmarks/compare/g4-gpu-prefill.json).

| Zmiana | Prefill 512 |
| --- | --- |
| Paczki po 8, shader dekodowania | 109–121 tok/s |
| Paczki po 64, macierze kooperacyjne; ostatnia warstwa liczy tylko klucze i wartości | 178–180 |
| CPU przygotowuje następną paczkę w trakcie pracy GPU, niepełne paczki dopełniane | **202–209** (1000 tokenów: 208) |

Sam kernel, 18 macierzy 10240 × 2560:

| Wariant | GMAC/s |
| --- | --- |
| Shader dekodowania, 8 tokenów (30 GB/s) | ~430 |
| Bez macierzy, 64 tokeny | 570 |
| Macierze int8, skale i przesunięcia po jednym elemencie | 407 |
| **Macierze int8, wagi ze znakiem, skale czwórkami** | **668** |
| Macierze int8 bez skal i rozpakowania (sufit, błędny wynik) | ~960 |
| Macierze FP16 16×32×32 | 104, wynik błędny, porzucone |

- Skala na każdy blok 32 wag kosztuje ~30% sufitu. Tego nie da się usunąć bez zmiany kwantyzacji.
- Shader zakłada, który wątek trzyma które elementy macierzy. Silnik sprawdza to przy starcie i przy innym układzie wraca do paczek po 8. Tej ścieżki awaryjnej nie dało się sprawdzić na innym urządzeniu.
- `glslang` 16.7 generuje niepoprawny SPIR-V, gdy macierz `const` czyta się stałym indeksem, a kompilator Mali się wtedy zawiesza. Nowe shadery trzeba sprawdzać `spirv-val`.
- Do budowania potrzebny jest `glslang` (`brew install glslang`); `glslc` z NDK nie zna macierzy kooperacyjnych.
- Zgodność: paczki po 8 i 64 dają te same tokeny dla promptów 42–241 (12 tokenów), także na końcu kontekstu. Spekulacja zgodna na 4 promptach po prefillu 300. Przy 512 i 300 tokenach angielskiego wynik rozchodzi się na prawie równych kandydatach (różnica 0,07–0,4).

## Test GPU: shader `Q4_0` na Vulkanie

[bench/multiply_q4.comp](../bench/multiply_q4.comp) i [bench/gpu_kernel_speed.cpp](../bench/gpu_kernel_speed.cpp), 530 MB losowych wag, bariera po każdej macierzy, wyniki zgodne z CPU (błąd względny ≤ 2,4·10⁻⁷). Surowe dane: [benchmarks/gpu-kernel-speed.json](../benchmarks/gpu-kernel-speed.json).

| Tokenów naraz | Mali-G715, 2 wiersze na wątek | CPU, X4 + 3× A720 |
| --- | --- | --- |
| 1 | 29,8 GB/s | 27,5 GB/s |
| 4 | 30,5 GB/s | 24,3 GB/s |
| 8 | 30,4 GB/s | 16,1 GB/s |
| 16 | 8,8 GB/s | nie mierzono |

- 3 minuty bez przerwy z 4 tokenami: 30,1 → 29,5 GB/s. Kolejna minuta z 8 tokenami: 30,1 GB/s. Obudowa doszła do 37,4 °C bez dławienia.
- Osiem tokenów kosztuje tyle co jeden, więc na GPU opłacają się pełne drafty po 7 tokenów.
- 16 tokenów w tym shaderze jest gorsze niż dwa razy po 8. Szybszy prefill wymaga innego shadera; sterownik ma `VK_KHR_cooperative_matrix`, jeszcze niesprawdzone.
