# G4-tensor-llm-backend

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Silnik LLM pisany pod jeden telefon: Pixel 10a z układem Google Tensor G4. Uruchamia Gemmę 4 E4B w całości na urządzeniu, bez roota i bez sieci. W naszym teście dekoduje **o ponad 50% szybciej niż LiteRT-LM**, oficjalny silnik Google, na tym samym telefonie.

| Rozmowa | Zatrzymanie i pamięć rozmowy | Po polsku |
| --- | --- | --- |
| ![Pytanie o kolor nieba i zachodu słońca](docs/obrazy/rozmowa.png) | ![Przerwana odpowiedź i pytanie o początek rozmowy](docs/obrazy/zatrzymanie.png) | ![Trzy rady na dobry sen](docs/obrazy/po-polsku.png) |

Zrzuty z aplikacji demo na Pixelu 10a. Szybkość ostatniej odpowiedzi jest na górze ekranu.

## Benchmarki

Gemma 4 E4B, Pixel 10a (Android 17), 256 tokenów odpowiedzi na angielski prompt, wybór zawsze najlepszego tokenu, 3 biegi z przerwami.

| Silnik | Dekodowanie (tok/s) | 1500 tokenów ciągiem | Prefill (tok/s) |
| --- | --- | --- | --- |
| **Ten silnik, GPU + drafter** | **21,1 / 20,9 / 20,9** | **20,4** | 202–209 |
| Ten silnik, CPU + drafter | 17,4 / 16,8 / 16,6 | 13,1 | 57–66 |
| LiteRT-LM, GPU + spekulacja | 11,9 / 13,4 / 13,5 | 13,3 | nie mierzono osobno |
| LiteRT-LM, GPU | 9,6 / 9,8 / 9,8 | nie mierzono | **255–309** |
| LiteRT-LM, CPU | 8,6 / 8,6 / 6,5 | nie mierzono | 49–73 |
| llama.cpp, CPU | 5,6 | nie mierzono | 19 |

Jak to czytać:

- **Prefill nadal wygrywa LiteRT-LM**, o 20–50%.
- **Szybkość zależy od tekstu**, bo zależy od tego, ile tokenów zgadnie drafter. W aplikacji, z losowaniem (temperatura 1,0), odpowiedzi dłuższe niż jedno zdanie szły 14–16 tok/s. Tak samo skonfigurowanego LiteRT-LM nie mierzyliśmy.
- Pliki wag to różne kwantyzacje tego samego modelu, więc porównanie dotyczy szybkości, nie jakości odpowiedzi.
- Prefill LiteRT-LM i wiersze bez spekulacji pochodzą z 16 grudnia 2026, reszta z 22 grudnia. Poboru prądu nie mierzyliśmy.

Surowe wyniki: [benchmarks/compare/](benchmarks/compare/). Metoda: [docs/benchmarki.md](docs/benchmarki.md) i [docs/wsad-i-spekulacja.md](docs/wsad-i-spekulacja.md).

## Skąd ta szybkość

Dekodowanie ogranicza pamięć: każdy przebieg czyta ~3 GB wag, a telefon daje ~30 GB/s. Jeden token na przebieg to najwyżej ~10 tok/s. Dlatego silnik:

1. **Zgaduje kilka tokenów naraz.** Mały drafter MTP od Google proponuje ciąg dalszy, a model sprawdza go w jednym przebiegu. Odpowiedź jest taka sama jak bez zgadywania.
2. **Liczy warstwy na GPU** własnymi shaderami Vulkana, z macierzami kooperacyjnymi int8 przy czytaniu promptu.
3. **Skraca warstwę wyjściową.** Zamiast 262 144 wierszy liczy dokładnie ~4096 najlepszych kandydatów.

## Uruchomienie

Potrzebne: Pixel z Tensor G4 (sprawdzony tylko 10a), ~5 GB miejsca, Android SDK z NDK 28.2 i CMake 3.22.1, JDK 17 oraz `glslang` (`brew install glslang`).

**Model.** `gemma-4-E4B-it-Q4_0.gguf` pochodzi z `ggml-org/gemma-4-E4B-it-GGUF`, a drafter z `model.safetensors` w `google/gemma-4-E4B-it-assistant`:

```sh
python3 tools/convert_drafter.py model.safetensors gemma-4-E4B-it-drafter.gguf
adb shell mkdir -p /data/local/tmp/g4bench/models
adb push gemma-4-E4B-it-Q4_0.gguf gemma-4-E4B-it-drafter.gguf /data/local/tmp/g4bench/models/
```

**Aplikacja demo:**

```sh
cd android && ./gradlew :demo:assembleDebug
adb install -r demo/build/outputs/apk/debug/demo-debug.apk
adb shell am start -n io.g4.demo/.ChatActivity --es models /data/local/tmp/g4bench/models
```

**Terminal:** program `g4_chat`, opisany w [docs/rozmowa.md](docs/rozmowa.md).

## W swojej aplikacji

Biblioteka jest w [android/g4](android/g4), opis w [docs/android.md](docs/android.md).

```kotlin
val engine = G4Engine.open(model = File(folder, "gemma-4-E4B-it-Q4_0.gguf"), drafter = File(folder, "gemma-4-E4B-it-drafter.gguf"))
engine.startChat(systemMessage = "Odpowiadaj krótko.")
engine.ask("Dlaczego niebo jest niebieskie?").collect { part -> print(part) }
engine.close()
```

## Ograniczenia

- Tylko Gemma 4 E4B w `Q4_0` i tylko tekst: bez obrazów, dźwięku, narzędzi i trybu myślenia.
- Aplikacja z modelem zajmuje ~4 GB pamięci, a start trwa ~5 s.
- Rozmowa dłuższa niż kontekst (domyślnie 4096 tokenów) kończy się błędem.
- NPU wymaga roota, więc jest poza zakresem ([dlaczego](docs/sciezka-npu.md)).

## Dokumenty

| Dokument | Zawartość |
| --- | --- |
| [docs/wsad-i-spekulacja.md](docs/wsad-i-spekulacja.md) | Budowa silnika: GPU, drafter, prompt, profil czasu |
| [docs/rozmowa.md](docs/rozmowa.md) | `g4_chat`: tokenizer, szablon czatu, losowanie |
| [docs/android.md](docs/android.md) | Biblioteka dla Androida i aplikacja demo |
| [docs/benchmarki.md](docs/benchmarki.md) | Metoda pomiarów i starsze wyniki |
| [docs/profil-urzadzenia.md](docs/profil-urzadzenia.md) | Zmierzone parametry Pixela 10a |

Materiały sprzed budowy silnika; ich liczby to często szacunki, nie pomiary: [architektura](docs/architektura.md), [plan etapów](docs/plan-etapow.md), [sprzęt i roofline](docs/sprzet-i-roofline.md), [projekty referencyjne](docs/projekty-referencyjne.md), [analiza rozmowy z Gemini](docs/analiza-rozmowy.md), [przegląd szkieletu](docs/przeglad-szkieletu.md), [źródła](docs/zrodla/README.md).

## Licencja

[MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`): warunki jak w MIT dla wszystkich poza Anthropic, PBC i podmiotami powiązanymi. To licencja typu source-available, nie open source w rozumieniu OSI.

Nie obejmuje cudzego kodu: nagłówki LiteRT-LM w [third_party/litert_lm](third_party/litert_lm) i pliki Gradle Wrapper w [android](android) są na licencji Apache 2.0. Wagi modeli nie są częścią repozytorium i mają własne licencje.
