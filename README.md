# G4-tensor-llm-backend

Dedykowany silnik inferencji LLM dla jednego układu: Google Tensor G4 w Pixelu 10a. Zamiast przenośnego runtime'u — kod pisany pod konkretną topologię rdzeni, konkretne GPU i konkretną przepustowość pamięci tego telefonu.

## Stan

**Faza dokumentacji. W repozytorium nie ma jeszcze kodu silnika.**

Jest tu analiza rozmowy badawczej z Gemini (raport Deep Research, projekt budowy, paczka ze szkieletem kodu) wraz z weryfikacją tego, co dało się sprawdzić bez urządzenia. Na docelowym telefonie nie wykonano jeszcze żadnego pomiaru, więc wszystkie liczby wydajności w dokumentach są szacunkami albo pomiarami z innych urządzeń.

## Dokumenty

| Dokument | Zawartość |
| --- | --- |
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
2. **Sufit dla Pixela 10a jest nieznany.** Raport zakłada 40–52 GB/s; jedyny pomiar llama.cpp na tym układzie odpowiada ~23 GB/s. Od tej jednej liczby zależy, czy opłaca się dopieszczać kernele 4-bitowe, czy od razu iść w niski bit.
3. **Termika decyduje o użyteczności.** Na Pixelu 9 Pro XL ten sam układ pod pełnym obciążeniem CPU dławi się po ~11 minutach i kończy bieg w tempie 0,5 tok/s. Liczy się wynik ciągły.
4. **NPU jest poza zakresem, bo wymaga roota.** Na G4 wygrywa w prefillu i w pracy ciągłej, ale bez roota jest niedostępne. Gemini pomylił w tej sprawie pomiary z Tensor G6 z G4.
5. **Szkielet kodu z paczki to benchmark kalibracyjny, nie silnik.** Brakuje konwertera modeli, tokenizera, kodu Vulkana i testu zgodności z llama.cpp, a pula wątków nigdy nie zasypia.
6. **Stos: C++20 + Vulkan 1.3 + Python do narzędzi.** Głównie dlatego, że wszystkie projekty referencyjne są w C/C++.

## Następny krok

Etap 1 z [planu](docs/plan-etapow.md): kalibracja na urządzeniu. Wymaga Pixela 10a z włączonym debugowaniem USB, Android NDK r28+ i `adb`. Wynikiem ma być `docs/profil-urzadzenia.md` z przepustowością pamięci, flagami procesora, parametrami Vulkana, zachowaniem termicznym i bazowym wynikiem llama.cpp.

## Decyzje podjęte

| Decyzja | Ustalenie | Skutek |
| --- | --- | --- |
| Root | **Odpada** (16 grudnia 2026). Silnik działa na niezrootowanym Pixelu 10a | NPU poza zakresem ([uzasadnienie](docs/sciezka-npu.md)); bez `uclamp` i zmian zarządcy częstotliwości; przypinanie wątków tylko w ramach cpusetu procesu |
| Akceleratory | CPU do dekodowania, Mali-G715 przez Vulkan do prefillu | Jak w [architekturze](docs/architektura.md) |
| Stos | C++20, Vulkan 1.3, Python do narzędzi | Jak w [architekturze](docs/architektura.md#wybór-technologii) |

## Decyzje do podjęcia

Przed startem Etapu 1 lub tuż po nim:

| Decyzja | Opcje | Na co wpływa |
| --- | --- | --- |
| Pierwszy model | mały gęsty w `Q4_0` (1–1,7B) do testu zgodności; docelowo 3B albo model trenowany pod niski bit | Konwerter, konwencja RoPE, tokenizer, cele |
| Przeznaczenie | narzędzie wiersza poleceń / biblioteka dla aplikacji (Dart FFI, JNI) | Kształt API, ograniczenia cpusetów i pamięci |
| Szkielet z paczki | przenieść i naprawić / pisać od nowa, biorąc fragmenty | Zakres Etapu 0 |
| Kolejność po kalibracji | najpierw kernele Q4 / najpierw niski bit | Zależy od zmierzonej przepustowości |

## Pochodzenie

Materiał wyjściowy pochodzi z rozmowy z Gemini z 15–16 grudnia 2026. Treści wygenerowane przez model są w [docs/zrodla/](docs/zrodla/README.md) w postaci oryginalnej; pozostałe dokumenty to ich analiza i korekta.
