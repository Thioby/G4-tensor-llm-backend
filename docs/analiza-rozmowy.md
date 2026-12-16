# Analiza rozmowy z Gemini „Silniki LLM dla Pixel 10a"

Źródło: rozmowa w Gemini z 15–16 grudnia 2026 (`gemini.google.com/app/a1dadc632cd17f1f`). Ten dokument opisuje, co w niej powstało, na ile można temu ufać i co z tego wynika dla projektu. Surowe materiały leżą w [zrodla/](zrodla/README.md).

## Przebieg rozmowy

| # | Prośba | Co zrobił Gemini | Artefakt |
| --- | --- | --- | --- |
| 1 | Znaleźć projekty dedykowanych silników LLM pisanych pod jeden procesor (punkt wyjścia: wpis @TeksEdge na X), z myślą o własnym silniku pod Pixela 10a | Plan badawczy w 6 punktach, potem Deep Research | [raport-deep-research.md](zrodla/raport-deep-research.md) — 106 źródeł użytych, 159 przejrzanych |
| 2 | Czy Gemini zbuduje silnik „w chmurze"? | Odmówił: brak urządzenia, NDK, kompilatora shaderów i pętli pomiarowej. Zaproponował kod do lokalnej kompilacji | — |
| 3 | Czy może założyć repo i commitować? | Nie ma Gita ani terminala; może wygenerować pliki albo specyfikację dla Claude Code | — |
| 4 | Jak najbardziej szczegółowy projekt budowy, z wyborem Rust czy C | Dokument Canvas: synteza raportu, wybór C++20, architektura, kod startowy, plan etapów z kryteriami akceptacji | [projekt-canvas-v1.md](zrodla/projekt-canvas-v1.md) |
| 5 | ZIP z dokumentami i kodem | Za pierwszym razem wypisał skrypt Pythona do czatu (tryb Canvas nie załącza plików). Po wyłączeniu Canvas wygenerował archiwum | [gemini-scaffold/](zrodla/gemini-scaffold/) — 25 plików, 43 944 B |
| 6 | „Widziałeś `xThr45hx-npu/pixel-tensor-npu`?" | Nie otworzył repozytorium; odpowiedział na podstawie „powiązanych publikacji" | Odpowiedź w czacie, sprostowana w [sciezka-npu.md](sciezka-npu.md) |

Dwie rzeczy warto wiedzieć o artefaktach:

- **Canvas i ZIP to dwa różne projekty.** Mają inną strukturę katalogów, inne nazwy binarek (`soc_probe` kontra `p10a_calib`), inny podział pracy między rdzeniami (statyczny 34/22/22/22 kontra atomowy licznik kafli) i inne etapy. ZIP jest nowszy i pełniejszy w kodzie, Canvas ma lepsze kryteria akceptacji etapów. [Plan etapów](plan-etapow.md) łączy oba.
- **Raport w ZIP-ie jest skrótem.** `docs/RESEARCH_REPORT.md` z paczki ma 14 KB i żadnych linków do źródeł; pełny raport ma ~97 KB i 265 linków. W repo jest wersja pełna.

## Ocena wiarygodności

Sprawdziłem to, co dało się sprawdzić bez urządzenia.

### Co się potwierdziło

- **Wszystkie repozytoria istnieją.** 66 z 66 adresów GitHub wymienionych w raporcie odpowiada prawdziwym repozytoriom (sprawdzone przez API GitHuba 16 grudnia 2026). Stan i aktywność każdego są w [projekty-referencyjne.md](projekty-referencyjne.md). Dwa są zarchiwizowane (`zeux/calm`, `RightNow-AI/picolm`), `Cipherxzc/vlut.cpp` przeniesiono do `OpenBitSys/vlut.cpp`.
- **Wniosek z `qbnasasn/Google-Tensor-Chips` jest oddany wiernie**, ale słabiej udokumentowany, niż sugeruje raport: pomiar „NPU nie pomaga w dekodowaniu" dotyczy jednego bloku FFN na Tensor G2 i G3. Część o G4 jest wkładem społeczności, której autor repozytorium sam nie weryfikował.
- **Podstawowa specyfikacja Tensor G4** (1× Cortex-X4, 3× Cortex-A720, 4× Cortex-A520, Mali-G715 MC7, Samsung 4 nm) zgadza się z powszechnie znanymi danymi układu.
- **Arytmetyka raportu jest spójna**: 8533 Mb/s × 64 bity ÷ 8 = 68,26 GB/s; bufor KV 28 warstw × 8 głów × 128 × 2 = 57 344 elementów na token, czyli 448 MiB w FP16 przy 4K kontekstu.

### Co trzeba sprostować

- **Liczby o NPU przypisane do złego układu.** W odpowiedzi nr 6 Gemini podał jako wyniki z Tensor G4 pomiary, które w README projektu dotyczą Tensor G6 (Pixel 11 Pro XL): 18,0 tok/s na CPU kontra 12,5–13,2 tok/s na NPU dla Llama-3.2-3B, narzut ~0,3 ms na wywołanie, 113 wywołań na token, podłoga `uclamp.min = 850`, pobór ~2 W przez kręcący się wątek OpenMP. Z G4 pochodzą tylko: ~11,4 tok/s dekodowania LFM2.5-8B-A1B na NPU i przewaga 2,5× w biegu na 4000 tokenów. **Nie wolno używać 18 tok/s jako punktu odniesienia CPU dla Pixela 10a.**
- **Dostęp do NPU bez roota.** Gemini napisał, że potrzebny jest root albo wpis na allowliście EdgeTPU. Dla G6 autor dodał 11 grudnia 2026 trzecią drogę (usługa Tachyon, zwykły UID aplikacji). Dla G4 README mówi wprost: „Runs as root". Szczegóły w [sciezka-npu.md](sciezka-npu.md).
- **„Pominąć TPU w całości" to za mocny wniosek.** Na G4 NPU przegrywa z chłodnym CPU w krótkim biegu (11,4 kontra 22,7 tok/s), ale wygrywa w prefillu (112–142 tok/s) i w pracy ciągłej, bo CPU się dławi termicznie. Raport tego nie rozróżnia. Dla tego projektu wniosek i tak się broni, ale z innego powodu: NPU na G4 wymaga roota, a root odpada.
- **`Q2_LUT` ma 2,5 bpw, nie 2,25.** `docs/ARCHITECTURE.md` z paczki podaje 2,25 bpw, a struktura `BlockQ2_LUT` zajmuje 10 bajtów na 32 wagi, czyli 2,5 bpw (tak liczy też `sol_calculator.py`).
- **Kernel „NEON TBL" nie używa NEON-u.** Funkcja `gemv_q2_lut_neon_tbl` to pętla skalarna z komentarzem „Stage 2 TODO". Pełna lista takich rozjazdów jest w [przegladzie szkieletu](przeglad-szkieletu.md).

### Czego nie dało się sprawdzić

Poniższe twierdzenia pochodzą z raportu i mają tam przypisy, ale nie weryfikowałem ich u źródła. Większość rozstrzyga Etap 1 na urządzeniu.

| Twierdzenie | Dlaczego ważne | Jak rozstrzygnąć |
| --- | --- | --- |
| Pixel 10a ma 8 GB LPDDR5X-8533 (szczyt 68,26 GB/s) | Cały model roofline stoi na tej liczbie | Karta produktu Google; pośrednio pomiar `B_eff` |
| Realna przepustowość ciągła 40–52 GB/s (59–76% szczytu) | Od niej zależą wszystkie cele tok/s | Pomiar `p10a_calib` — to założenie analityczne, nie pomiar |
| `subgroupSize = 16`, brak `VK_KHR_cooperative_matrix` na Mali-G715 | Kształt shaderów | `vulkaninfo` na urządzeniu |
| SVE i SVE2 dostępne, SME niedostępne | Flagi kompilacji | `/proc/cpuinfo` |
| Strony pamięci 16 KB na Pixelu 10a | Wyrównanie ELF i formatu wag | `getconf PAGE_SIZE`; wyrównanie do 16 KB jest bezpieczne także przy 4 KB |
| Bezpieczny RSS procesu 3,2–4,2 GB przed `lmkd` | Wybór modeli | Test obciążeniowy z odczytem PSI |
| llama.cpp z SVE: 9 → 12 tok/s na Llama-3.2-3B Q4_K_M (Pixel 9 Pro) | Jedyny punkt odniesienia CPU na G4 dla modelu gęstego | Własny pomiar llama.cpp na Pixelu 10a |
| Google Tensor SDK Beta obsługuje tylko G5/G6 | Zamyka oficjalną drogę do TPU | Dokumentacja Google AI Edge |
| Wyniki cudzych silników w katalogu (tok/s, przyspieszenia) | Tylko kontekst | Raport sam je oznacza jako deklaracje autorów |

Nazwy modeli i układów nowszych niż moja wiedza (Qwen 4, Tensor G6, Apple M6, Gemma 4) przyjąłem za raportem.

## Słabe punkty projektu Gemini

1. **Cele wydajności wiszą na niezmierzonym założeniu.** Jedyny pomiar na G4 dla modelu gęstego (12 tok/s na 3B Q4_K_M) oznacza ~22–24 GB/s efektywnej przepustowości, czyli około jednej trzeciej szczytu. Cel 22–28 tok/s wymaga 40–52 GB/s. Jeśli Etap 1 zmierzy 25–30 GB/s na czterech rdzeniach, sufit dla 3B w Q4 wyniesie 14–16 tok/s i zysk trzeba będzie brać z mniejszej liczby bitów i spekulacji, a nie z dopieszczania kerneli. Rozwinięcie w [sprzet-i-roofline.md](sprzet-i-roofline.md).
2. **Termika jest potraktowana jako ostatni etap, a jest ograniczeniem pierwszego rzędu.** Zmierzone na Pixelu 9 Pro XL: CPU na pełnych obrotach dochodzi do 75–91 °C, po ~11 minutach dławi się, a ostatnie 100 z 4000 tokenów idzie w tempie 0,5 tok/s. Pomiar ciągły powinien być w kryteriach każdego etapu.
3. **Nie ma skąd wziąć wag 2-bitowych.** Tabele obiecują 47–79 tok/s dla 3B w `CQ2` i 1,58 bita, ale kwantyzacja istniejącego modelu do 2 bitów metodą zaokrąglania niszczy jakość. Potrzebny jest model trenowany pod niski bit (BitNet, rodzina Bonsai) albo własny potok z rotacją Hadamarda i kalibracją. Projekt tego nie adresuje.
4. **Szkielet nie jest silnikiem.** Brakuje tokenizera, samplera, szablonu czatu, prawdziwego konwertera GGUF, kodu hosta Vulkana i testu zgodności z llama.cpp. Kod kompiluje benchmark i trzy testy kerneli.
5. **Wybór C++20 jest rozsądny, ale uzasadnienie częściowo nieaktualne.** Argument o niestabilnych intrynsekach w Ruście dotyczy głównie SVE; NEON jest stabilny. Mocniejszym argumentem jest to, że wszystkie projekty referencyjne (llama.cpp, T-MAC, MNN, Cactus) są w C/C++, więc kernele da się porównywać i przenosić wprost. Decyzja zostaje, patrz [architektura.md](architektura.md).

## Co z tego wynika

Rozmowa dała dobrą mapę terenu i sensowny plan, ale nie dała ani jednego pomiaru z docelowego urządzenia. Dlatego pierwszym krokiem nie jest pisanie kerneli, tylko kalibracja: przepustowość pamięci na czterech rdzeniach, flagi ISA, parametry Vulkana i zachowanie termiczne w biegu kilkunastominutowym, plus bazowy wynik llama.cpp na tym samym telefonie. Dopiero te liczby powiedzą, czy projekt ma sens w wariancie 4-bitowym, czy od razu trzeba iść w niski bit. Kolejność prac jest w [planie etapów](plan-etapow.md), a decyzje do podjęcia przed startem w [README](../README.md#decyzje-do-podjęcia).
