# G4-tensor-llm-backend

Dedykowany silnik inferencji LLM dla jednego układu: Google Tensor G4 w Pixelu 10a. Zamiast przenośnego runtime'u — kod pisany pod konkretną topologię rdzeni, konkretne GPU i konkretną przepustowość pamięci tego telefonu.

## Stan

**Silnik generuje tekst o ponad 50% szybciej niż LiteRT-LM na GPU** (22 grudnia 2026). Uruchamia Gemmę 4 E4B z pliku GGUF `Q4_0` na GPU przez Vulkan albo na CPU, liczy kilka tokenów na jeden odczyt wag i zgaduje kolejne drafterem MTP Google. Spekulacja nie zmienia wyniku.

| Gemma 4 E4B na Pixelu 10a | Dekodowanie (tok/s) | Prefill (tok/s) |
| --- | --- | --- |
| **Nasz silnik, GPU + drafter** (`--gpu`) | **21,1 → 20,9**; 20,4 przy 1500 tokenach ciągiem | 202–209 |
| Nasz silnik, CPU + drafter | 17,4 → 16,6; 13,1 przy 1500 tokenach ciągiem | 57–66 |
| LiteRT-LM GPU (silnik aplikacji POS) | 9,6–9,8 | 255–309 |
| LiteRT-LM GPU z dekodowaniem spekulatywnym (POS go nie włącza) | 11,9–13,8; 13,3 przy 1500 tokenach ciągiem | bez zmian |
| LiteRT-LM CPU | 8,6 → 6,5 | 49–73 |
| Nasz silnik v0, CPU | 8,1 → 6,6 | 14–16 |
| llama.cpp, CPU | 5,6 | 19 |

Obecny silnik: [docs/wsad-i-spekulacja.md](docs/wsad-i-spekulacja.md). Metodologia i starsze pomiary: [docs/benchmarki.md](docs/benchmarki.md). Zmierzone parametry telefonu: [docs/profil-urzadzenia.md](docs/profil-urzadzenia.md).

Rozmowę tekstową prowadzi `g4_chat`: [docs/rozmowa.md](docs/rozmowa.md). Brakuje biblioteki dla aplikacji, narzędzi i multimediów. Pozostałe dokumenty to analiza rozmowy badawczej z Gemini; ich liczby wydajności są szacunkami sprzed pomiarów i tam, gdzie się różnią, obowiązuje profil urządzenia.

## Dokumenty

| Dokument | Zawartość |
| --- | --- |
| [docs/wsad-i-spekulacja.md](docs/wsad-i-spekulacja.md) | Obecny silnik: profil, przebieg wsadowy, drafter, wyniki wobec LiteRT-LM |
| [docs/rozmowa.md](docs/rozmowa.md) | `g4_chat`: tokenizer, szablon czatu, próbkowanie |
| [docs/benchmarki.md](docs/benchmarki.md) | Pomiary: LiteRT-LM (CPU i GPU), własny silnik i llama.cpp na Gemmie 4 E4B |
| [docs/profil-urzadzenia.md](docs/profil-urzadzenia.md) | Zmierzony profil Pixela 10a: procesor, pamięć, termika, co widać bez roota |
| [docs/analiza-rozmowy.md](docs/analiza-rozmowy.md) | Co powstało w rozmowie, co się potwierdziło, co trzeba sprostować, czego nie sprawdzono |
| [docs/sprzet-i-roofline.md](docs/sprzet-i-roofline.md) | Parametry Pixela 10a ze statusem weryfikacji, model sufitu wydajności, lista pomiarów |
| [docs/architektura.md](docs/architektura.md) | Docelowy projekt silnika: stos, format wag, wątki, kernele, Vulkan, pamięć |
| [docs/plan-etapow.md](docs/plan-etapow.md) | Osiem etapów z kryteriami ukończenia |
| [docs/przeglad-szkieletu.md](docs/przeglad-szkieletu.md) | Przegląd kodu z paczki Gemini: co działa, czego brakuje, co naprawić |
| [docs/sciezka-npu.md](docs/sciezka-npu.md) | NPU na Tensor G4: co naprawdę zmierzono i co to znaczy dla projektu |
| [docs/projekty-referencyjne.md](docs/projekty-referencyjne.md) | Katalog silników, z których warto czerpać, ze zweryfikowanymi linkami |
| [docs/zrodla/](docs/zrodla/README.md) | Surowe materiały: pełny raport, dokument Canvas, paczka ZIP |

## Najważniejsze wnioski

1. **Dekodowanie ogranicza pamięć, nie obliczenia.** Każdy token to odczyt wszystkich wag, więc sufit wynosi `przepustowość ÷ rozmiar wag`. Trzy dźwignie: zbliżyć się do sufitu, zmniejszyć liczbę bitów na wagę, zatwierdzać więcej niż jeden token na przejście.
2. **Sufit dla Pixela 10a to ~30 GB/s na zimno i ~21 GB/s po dwóch minutach** (zmierzone; raport zakładał 40–52). Dla Gemmy 4 E4B daje to ~10 tok/s i dokładnie tyle osiąga LiteRT-LM na GPU. Kernele 4-bitowe są już przy tym suficie, więc dalszy zysk wymaga mniejszej liczby bajtów na token.
3. **Termika decyduje o użyteczności.** Rdzenie CPU dochodzą do 95 °C w 20 sekund i po minucie system tnie zegary; każdy silnik na CPU traci wtedy około 20%. GPU trzyma wynik bez dławienia, więc także dekodowanie powinno iść na GPU.
4. **NPU jest poza zakresem, bo wymaga roota.** Na G4 wygrywa w prefillu i w pracy ciągłej, ale bez roota jest niedostępne. Gemini pomylił w tej sprawie pomiary z Tensor G6 z G4.
5. **Szkielet kodu z paczki to benchmark kalibracyjny, nie silnik.** Brakuje konwertera modeli, tokenizera, kodu Vulkana i testu zgodności z llama.cpp, a pula wątków nigdy nie zasypia.
6. **Stos: C++20 + Vulkan 1.3 + Python do narzędzi.** Głównie dlatego, że wszystkie projekty referencyjne są w C/C++.

## Następny krok

Etapy 1 i 2 z [planu](docs/plan-etapow.md) są zrobione w zakresie CPU (bez parametrów Vulkana). Pomiary zmieniają dalszą kolejność: zamiast dopieszczać CPU trzeba zdecydować, czy własny silnik ma sens wobec LiteRT-LM na GPU. Ma go tylko wtedy, gdy czyta mniej bajtów na token (skrócona lista wyjściowa, niski bit, spekulacja) i dekoduje na GPU. Opcje są rozpisane w [benchmarkach](docs/benchmarki.md#co-dalej).

## Decyzje podjęte

| Decyzja | Ustalenie | Skutek |
| --- | --- | --- |
| Root | **Odpada** (16 grudnia 2026). Silnik działa na niezrootowanym Pixelu 10a | NPU poza zakresem ([uzasadnienie](docs/sciezka-npu.md)); bez `uclamp` i zmian zarządcy częstotliwości; przypinanie wątków tylko w ramach cpusetu procesu |
| Akceleratory | CPU do dekodowania, Mali-G715 przez Vulkan do prefillu | Jak w [architekturze](docs/architektura.md). **Do ponownego rozważenia:** [pomiary](docs/benchmarki.md) pokazują, że GPU dekoduje szybciej i bez dławienia |
| Stos | C++20, Vulkan 1.3, Python do narzędzi | Jak w [architekturze](docs/architektura.md#wybór-technologii) |

## Decyzje do podjęcia

| Decyzja | Opcje | Na co wpływa |
| --- | --- | --- |
| Kierunek po pomiarach | zostać przy LiteRT-LM GPU / własny silnik na GPU z mniejszą liczbą bajtów na token | Cały dalszy plan |
| Przeznaczenie | narzędzie wiersza poleceń / biblioteka dla aplikacji (Dart FFI, JNI) | Kształt API, ograniczenia cpusetów i pamięci |

## Pochodzenie

Materiał wyjściowy pochodzi z rozmowy z Gemini z 15–16 grudnia 2026. Treści wygenerowane przez model są w [docs/zrodla/](docs/zrodla/README.md) w postaci oryginalnej; pozostałe dokumenty to ich analiza i korekta.
