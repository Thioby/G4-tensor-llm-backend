# Benchmarki: silnik POS-a kontra własny silnik

Pomiary z 16 grudnia 2026 na Pixelu 10a (Tensor G4, Android 17, bez roota). Model: Gemma 4 E4B. Surowe wyniki z próbkami temperatur i częstotliwości są w [benchmarks/compare/](../benchmarks/compare/).

## Wynik

| Silnik | Dekodowanie, biegi 1 / 2 / 3 (tok/s) | Prefill (tok/s) | Czas do pierwszego tokenu | Szczyt: rdzenie / obudowa | RSS |
| --- | --- | --- | --- | --- | --- |
| **LiteRT-LM, GPU** (ścieżka POS-a) | **9,56 / 9,80 / 9,83** | **266 / 255 / 309** | ~1,0 s | 80 °C / 34,3 °C | 1,8 GB |
| LiteRT-LM, CPU | 8,63 / 8,56 / 6,52 | 49 / 73 / 69 | 3,6–5,3 s | 96 °C / 39,0 °C | 3,6 GB |
| Nasz silnik, CPU, 4 wątki | 8,11 / 7,27 / 6,62 | 14 / 16 / 14 | 16–19 s | 95 °C / 38,4 °C | 3,0 GB |
| Nasz silnik bez skróconej listy wyjściowej | 6,79 / 6,08 / 5,44 | 13 / 15 / 14 | 17–19 s | 97 °C / 38,8 °C | 2,9 GB |
| llama.cpp, CPU, 4 wątki | 5,61 ± 0,23 | 19,2 ± 1,2 | ~13 s | 99 °C / 38,0 °C | nie mierzono |

Wnioski:

1. **POS już używa najlepszej dostępnej ścieżki.** LiteRT-LM na GPU dekoduje najszybciej, robi prefill 4–20× szybciej niż cokolwiek na CPU i jako jedyny nie nagrzewa telefonu: obudowa rośnie o 1,5 °C, a wynik nie spada z biegu na bieg.
2. **Na CPU wszystkie silniki rozbijają się o termikę.** Rdzenie dochodzą do 95 °C w kilkanaście sekund, po czym system tnie zegary. Nasz silnik po jednym dniu pracy dekoduje na poziomie LiteRT-LM CPU (−6% w pierwszym biegu, +2% w trzecim) i 18–45% szybciej niż llama.cpp na tym samym pliku wag.
3. **Prefill to nasza największa strata.** Wczytujemy prompt token po tokenie: 14–16 tok/s przeciw 49–73 (LiteRT CPU) i 255–309 (GPU). Dla promptu 1000 tokenów to ponad minuta zamiast 4 sekund.
4. **Sufit z modelu roofline się potwierdza.** 9,8 tok/s na GPU to ~30 GB/s magistrali podzielone przez ~3 GB wag czytanych na token. Szybciej da się tylko czytając mniej bajtów.
5. **Założenie „dekodowanie na CPU, prefill na GPU" nie pasuje do tego telefonu.** CPU osiąga sufit tylko przez pierwsze sekundy; GPU trzyma go bez końca. Dekodowanie własnego silnika też powinno iść na GPU.

## Dekodowanie spekulatywne w LiteRT-LM

LiteRT-LM ma wbudowane dekodowanie spekulatywne: mały „drafter" (MTP) w pliku `.litertlm` zgaduje kolejny token, a model sprawdza go w tym samym przebiegu. POS go nie włącza: `llm_runner.dart` woła `FlutterEdgeAi.getActiveModel(maxTokens:, preferredBackend:)` bez `enableSpeculativeDecoding`, a domyślnie silnik nie spekuluje.

Pytanie czatu (20 tokenów promptu, przez API rozmowy z szablonem czatu), 256 tokenów odpowiedzi, zachłannie, 3 biegi. Surowe wyniki z tekstami odpowiedzi: [benchmarks/speculative/](../benchmarks/speculative/).

| LiteRT-LM, Gemma 4 E4B | Dekodowanie, biegi 1 / 2 / 3 (tok/s) | Czas 256 tokenów | Szczyt: rdzenie / obudowa | Szczyt RSS |
| --- | --- | --- | --- | --- |
| GPU, bez spekulacji (POS dziś) | 9,14 / 9,63 / 9,59 | 27,2–28,8 s | 70 °C / 34,6 °C | 2,5 GB |
| **GPU, spekulacja włączona** | **12,33 / 13,25 / 13,81** | **19,1–21,6 s** | 59 °C / 34,5 °C | 2,5 GB |
| GPU, spekulacja adaptacyjna | 11,96 / 12,64 / 13,06 | 20,3–22,2 s | 59 °C / 34,9 °C | 2,6 GB |
| CPU, bez spekulacji | 8,41 / 8,70 / 7,59 | 31,4–35,8 s | 97 °C / 37,7 °C | 4,3 GB |
| CPU, spekulacja włączona | 10,60 / 11,22 / 11,21 | 24,7–28,0 s | 97 °C / 36,9 °C | 4,6 GB |

- **Na GPU to +35–44% dekodowania bez zmiany modelu i bez własnego silnika.** Czas do pierwszego tokenu i prefill się nie zmieniają, pamięć rośnie o ~0,1 GB.
- **Na CPU odpowiedź jest identyczna znak w znak** z wersją bez spekulacji (+26–48%).
- **Na GPU odpowiedź nie jest identyczna**: pierwsze 186 znaków się zgadza, dalej tekst jest inny, choć równie sensowny. W trybie adaptacyjnym biegi różnią się też między sobą. Nagłówek API obiecuje bezstratność przy `lenience = 0`; na GPU sprawdzanie kilku tokenów naraz daje inne zaokrąglenia i przy prawie równych kandydatach wygrywa inny token. Przed włączeniem w POS-ie trzeba to ocenić na promptach asystenta, szczególnie na wywołaniach narzędzi.
- **Zysk zależy od tekstu.** Mierzony był jeden angielski prompt. Im bardziej przewidywalna odpowiedź, tym więcej trafionych zgadnięć: na zdegenerowanym wyjściu (same powtórzenia) GPU doszło do 22–23 tok/s, co jest górną granicą, nie wynikiem.

## Co porównano

| | Silnik | Wagi |
| --- | --- | --- |
| LiteRT-LM | `libLiteRtLm.so` wyjęty z aplikacji POS (`litertlm_dart 0.20.1+1`), wołany przez API w C ([bench/litertlm_baseline.cpp](../bench/litertlm_baseline.cpp)); GPU = ML Drift przez OpenCL, CPU = XNNPack | `gemma-4-E4B-it.litertlm`, 3,66 GB, ten sam plik, którego używa POS |
| Nasz silnik | [src/](../src/), `g4_run`, 4 wątki przypięte do X4 + 3× A720 | `gemma-4-E4B-it-Q4_0.gguf`, 4,59 GB (z czego 2,99 GB czytane na token) |
| llama.cpp | commit `7b923e6`, `llama-bench -t 4 -C f0 --cpu-strict 1` | ten sam GGUF |

Pliki wag LiteRT-LM i GGUF to różne kwantyzacje tego samego modelu. Porównanie dotyczy szybkości, nie jakości odpowiedzi.

### Protokół

- 256 tokenów promptu, 256 tokenów generowanych, 3 biegi z przerwą 20 s.
- Start każdej serii dopiero przy rdzeniach ≤ 45 °C **i obudowie ≤ 33 °C**.
- POS zamknięty (`am force-stop`), telefon na ładowarce, ekran włączony.
- Temperatury z `dumpsys thermalservice` i częstotliwości z `cpufreq` co 5 s.
- `llama-bench` mierzy prefill i generowanie w osobnych testach (po 3 powtórzenia), więc podaje średnią z odchyleniem zamiast trzech biegów.

## Gdzie idzie czas w naszym silniku

Jeden token na zimno, 4 wątki, krótki kontekst ([profil](../benchmarks/exploration/sweep/kernel-v1-profile-full.json), [z listą wyjściową](../benchmarks/exploration/sweep/kernel-v1-shortlist-v3-threads4.json)):

| Etap | Pełna warstwa wyjściowa | Ze skróconą listą |
| --- | --- | --- |
| Sieci FFN (1,86 GB wag) | 76,0 ms | 74,4 ms |
| Macierze uwagi Q/K/V/O (0,33 GB) | 12,8 ms | 12,6 ms |
| Warstwa wyjściowa (0,71 GB) | 24,9 ms | 4,0 ms |
| Uwaga, wejścia warstw, reszta | 5,0 ms | 5,0 ms |
| **Razem** | **118,7 ms (8,4 tok/s)** | **96,0 ms (10,4 tok/s)** |

FFN i macierze uwagi idą z prędkością 24–29 GB/s, czyli przy granicy magistrali (30,6 GB/s). W kernelu nie ma już czego szukać na zimno; po nagrzaniu ogranicza zegar, nie kod.

Przy kontekście ~500 tokenów sama uwaga rośnie z 0,8 do 6–8 ms na token.

## Co dało ile

| Zmiana | Efekt | Jak zmierzono |
| --- | --- | --- |
| Kernel Q4: nibble bez odejmowania ósemki, skale liczone raz na 4 bloki | X4: 14,2 → 16,6–18,6 GB/s, A720: 8,5 → 10,7–11,2 GB/s (dane w L2) | [bench/kernel_speed.cpp](../bench/kernel_speed.cpp) |
| Skrócona lista wyjściowa | +19–22% w dekodowaniu (8,11 / 7,27 / 6,62 przeciw 6,79 / 6,08 / 5,44) | protokół powyżej |
| Pomijanie warstw 24–41 i warstwy wyjściowej dla tokenów promptu | prefill ~7 → ~14 tok/s | biegi z [benchmarks/exploration/](../benchmarks/exploration/) |
| 4 wątki zamiast mniej | 3,1 / 5,2 / 6,3 / 7,4 tok/s dla 1 / 2 / 3 / 4 wątków (v0) | tamże |
| Liczenie 4 wierszy naraz, dłuższy prefetch | brak zysku na 4 wątkach, wycofane | tamże |

### Skrócona lista wyjściowa

Warstwa wyjściowa Gemmy 4 to 262 144 wiersze po 2560 wag w `Q8_0`: 713 MB, czyli 24% bajtów czytanych na token. Zamiast liczyć wszystkie wiersze:

1. Przy starcie zapisujemy sam znak każdej wagi (84 MB) i średnią wielkość wag wiersza.
2. Dla każdego tokenu szacujemy iloczyn skalarny z samych znaków, tablicami 16-elementowymi i instrukcją `tbl`, 16 wierszy naraz.
3. Około 4096 najlepszych wierszy liczymy dokładnie.

W 500 krokach generowania (tekst angielski, polski i JSON) prawdziwy zwycięzca był w rankingu szacunków najdalej na 280. miejscu z 262 144; mediana to miejsce pierwsze. Wynik generowania z listą i bez jest identyczny na 300 tokenach.

Ta technika nie zależy od CPU: zmniejsza liczbę bajtów na token, więc podniosłaby też sufit dla GPU.

## Poprawność

| Sprawdzenie | Wynik |
| --- | --- |
| Zachłanne generowanie kontra `llama-completion` na Macu, ten sam GGUF i prompt | pierwsze 21 tokenów identyczne; rozjazd na niemal remisie (przewaga 0,02 logitu) |
| Kernel Q4 kontra zwykła arytmetyka | błąd względny 5·10⁻⁸ |
| Generowanie z listą wyjściową kontra bez | identyczne, 300 tokenów |

Silnik v0 nie ma tokenizera (identyfikatory tokenów bierzemy z `llama-tokenize`), szablonu czatu, próbkowania innego niż zachłanne ani obsługi obrazu i dźwięku.

## Pułapki pomiarowe

- **Temperatura obudowy na starcie zmienia wynik o kilkanaście procent.** Ten sam kod dał 10,4 tok/s przy starcie z 30,7 °C i 9,0 tok/s z 35,8 °C. Schłodzenie samych rdzeni do 45 °C nie wystarcza. Serie z [benchmarks/exploration/](../benchmarks/exploration/) tego nie pilnowały i nie nadają się do porównań między silnikami.
- **Surowy prompt bez szablonu czatu daje bełkot.** `litert_lm_session_generate_content` nie nakłada szablonu; Gemma odpowiada wtedy powtórzeniami („11, 11, 11…"), a spekulacja na takim wyjściu pokazuje fałszywe 22 tok/s. Serie z [benchmarks/exploration/speculative-raw-prompt/](../benchmarks/exploration/speculative-raw-prompt/) są przez to nieważne. Prawdziwe odpowiedzi mierzy `litertlm_baseline --max-output-tokens N` (API rozmowy) z `--show-text 1` do kontroli tekstu.
- **Otwarty POS zabiera 2,7 GB.** Z modelem w tle zostaje ~1,1 GB wolnej pamięci, system stronicuje, a pomiar się zawiesza.
- **Pierwsze uruchomienie LiteRT-LM jest dużo wolniejsze**: ładowanie trwało 22,8 s (CPU) i 48,3 s (GPU), kolejne 2 s i 9 s.

## Jak powtórzyć

```sh
cmake -S . -B build/android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-35 \
  -DLITERT_LM_LIBRARY=/ścieżka/do/libLiteRtLm.so
cmake --build build/android
adb -s $SERIAL push build/android/g4_run build/android/litertlm_baseline /data/local/tmp/g4bench/

python3 scripts/run_on_device.py --serial $SERIAL --name compare/g4-cpu \
  --cool-below 45 --cool-skin-below 33 -- \
  "for run in 1 2 3; do ./g4_run --model models/gemma-4-E4B-it-Q4_0.gguf \
     --tokens 2,818,4083,529,506,10995,23436,12502,607 --prefill-tokens 256 \
     --generate 256 --threads 4 --output-candidates 4096; sleep 20; done"
```

`libLiteRtLm.so` i modele `.litertlm` pochodzą z zainstalowanej aplikacji POS; GGUF z `ggml-org/gemma-4-E4B-it-GGUF`.

## Co dalej

| Kierunek | Dlaczego | Koszt |
| --- | --- | --- |
| Zostać przy LiteRT-LM GPU w POS-ie i włączyć dekodowanie spekulatywne | wygrywa w każdej kolumnie; spekulacja daje +35–44% dekodowania | jeden parametr (`enableSpeculativeDecoding: true`) plus ocena jakości na promptach asystenta |
| Mniej bajtów na token | jedyna droga powyżej ~10 tok/s; lista wyjściowa daje −21% i jest sprawdzona, niski bit i spekulacja dałyby więcej | wymaga silnika, który to umie: własnego albo zmian w LiteRT-LM |
| Dekodowanie własnego silnika na GPU | CPU nie utrzymuje sufitu dłużej niż kilkanaście sekund | backend Vulkan albo OpenCL od zera |
| Prefill wsadowy | bez niego własny silnik jest nieużywalny przy długich promptach | średni na CPU, duży na GPU |
| Pomiar na prawdziwych promptach POS-a | prompty asystenta są długie, więc o odczuwalnej szybkości decyduje prefill | mały |

## TensorFold jako punkt odniesienia

[TensorFold](https://github.com/ThinkOffApp/tensorfold-android) uruchamia na telefonie model 35B i pisze 7–15 tok/s. Nie łamie sufitu z roofline, tylko czyta mniej bajtów na token, tymi samymi drogami, które są w tabeli wyżej:

- **Model MoE** (Qwen4-35B-A3B): z 35 mld parametrów na token pracuje ~3 mld. Wagi (43,7 GiB) leżą na dysku, wybrani eksperci są doczytywani do pamięci podręcznej 3,5–4,6 GB.
- **Niski bit**: 4 bity w trybie dokładnym, 2 bity w szybkim. Koszt jest zmierzony przez autorów: wagi 4-bitowe wybierają ten sam token co 8-bitowe w 85,9% przypadków (8-bitowe: 97,9%).
- **Dwa tokeny na przebieg** przez głowę draftującą, czyli to samo, co LiteRT-LM robi drafterem MTP.
- **Całość na GPU przez Vulkan**, bez ścieżki CPU. Czytanie promptu w trybie szybkim idzie przez NPU Qualcomma (Hexagon HMX).

Na Pixelu 10a nie da się tego uruchomić w obecnej postaci: aplikacja wymaga ~49 GB wolnego miejsca i 12 GB RAM (Pixel ma 8), działa dotąd tylko na Adreno 750–840, a `DeviceSupport.java` odnotowuje, że żaden telefon z Mali jeszcze nie przeszedł. Ścieżka NPU jest tylko dla Snapdragona. Silnik ([ThinkOffApp/TensorFold](https://github.com/ThinkOffApp/TensorFold), Apache 2.0) jest natomiast gotowym przykładem dekodowania na Vulkanie i strumieniowania ekspertów, gdyby własny silnik na GPU miał powstać.
