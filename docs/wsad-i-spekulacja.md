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

Flaga `--gpu`. Wszystkie warstwy transformera liczy Mali-G715; na CPU zostają osadzenia tokenów, projekcja wejść warstw, warstwa wyjściowa i drafter. Prompt angielski, ten sam protokół:

| | 256 tokenów, biegi 1 / 2 / 3 | 1500 tokenów ciągiem | Prefill 512 | Szczyt: rdzenie / obudowa (256) |
| --- | --- | --- | --- | --- |
| **Nasz silnik, GPU + drafter** | **21,1 / 20,9 / 20,9** | **20,4** | 109–113 | 87 / 35,8 °C |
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

Przebieg GPU na 2 / 8 tokenów: 84 / 95 ms (pomiar przed ostatnią zmianą uwagi). Dodatkowe tokeny są prawie darmowe, więc próg draftu na GPU to 0,35 zamiast 0,55.

### Ograniczenia

- Wagi leżą w pamięci GPU (~2,3 GB), której system nie może zwolnić tak jak stron pliku GGUF. Strony pliku zwalniamy po skopiowaniu.
- Prefill jest ~2,5× wolniejszy od LiteRT. Wsad ma najwyżej 8 tokenów, a shader na 16 zwalnia; potrzebny jest osobny.
- Czuwające wątki zużywają energię; poboru prądu nie mierzono.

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
