# Plan etapów

Połączenie planu z raportu (5 etapów), dokumentu Canvas (kryteria akceptacji) i paczki ZIP, przestawione tak, żeby najpierw kupić wiedzę, a dopiero potem pisać kernele. Nie przechodzić dalej bez spełnienia kryteriów etapu.

```mermaid
flowchart LR
    E0[0. Decyzje i repo] --> E1[1. Kalibracja]
    E1 --> E2[2. Silnik v0, zgodność z llama.cpp]
    E2 --> E3[3. CPU do sufitu]
    E3 --> E4[4. Niski bit]
    E3 --> E5[5. Prefill na GPU]
    E4 --> E6[6. Pamięć i długi kontekst]
    E5 --> E6
    E6 --> E7[7. Spekulacja]
    E1 -.->|B_eff poniżej ~30 GB/s| E4
```

Pętla pracy w każdym etapie: zmiana → build na Androida → wgranie przez `adb` do `/data/local/tmp` → testy zgodności → benchmark krótki i ciągły → zapis JSON w `benchmarks/` → commit z różnicą w komunikacie.

## Etap 0 — decyzje i repozytorium

- Rozstrzygnąć [decyzje przed startem](../README.md#decyzje-do-podjęcia): pierwszy model, przeznaczenie, los szkieletu z paczki.
- Zdecydować, co ze szkieletem z `docs/zrodla/gemini-scaffold/`: przenieść jako punkt wyjścia i naprawić według [przeglądu](przeglad-szkieletu.md), albo pisać od nowa, biorąc z niego fragmenty.
- Postawić toolchain: NDK r28+, CMake, Ninja, `adb`, `glslc`.

**Gotowe, gdy:** pusty projekt buduje się na hosta i na `arm64-v8a` i uruchamia „hello" na telefonie.

## Etap 1 — kalibracja urządzenia

Lista pomiarów jest w [sprzet-i-roofline.md](sprzet-i-roofline.md#lista-pomiarów-na-etap-1). W skrócie: tożsamość urządzenia i rozmiar strony, flagi ISA, parametry Vulkana, przepustowość odczytu w trzech konfiguracjach rdzeni, budżet pamięci, zachowanie termiczne i bazowy wynik llama.cpp.

**Gotowe, gdy:**

- istnieje `docs/profil-urzadzenia.md` z surowymi wynikami,
- znane jest `B_eff` dla X4 + 3× A720 i dla 8 rdzeni, w biegu krótkim i po 10 minutach,
- znany jest bazowy tok/s llama.cpp dla pierwszego modelu, krótki i ciągły,
- tabela celów w [sprzet-i-roofline.md](sprzet-i-roofline.md) jest przeliczona na zmierzone `B_eff`,
- zapadła decyzja o kolejności: jeśli `B_eff` wyszło poniżej ~30 GB/s, Etap 4 idzie przed dopieszczaniem Q4 w Etapie 3.

## Etap 2 — silnik v0 na CPU

- Konwerter GGUF → `.p10a` dla jednego małego modelu w `Q4_0` (1–1,7B).
- Loader `mmap`, tokenizer, szablon czatu, sampler zachłanny.
- Pętla transformera: RMSNorm, RoPE we właściwej konwencji, uwaga GQA, SwiGLU.
- Bufor KV z pulą bloków.
- Pula wątków przypięta do X4 + 3× A720, zasypiająca poza generowaniem.
- Narzędzie wiersza poleceń z pomiarem: czas do pierwszego tokena, tok/s, efektywne GB/s, procent `B_eff`, szczytowe RSS, temperatura.

**Gotowe, gdy:** silnik generuje sensowny tekst na telefonie, a przy `temp = 0` daje te same tokeny co llama.cpp na tym samym modelu i prompcie przez co najmniej 32 kroki (a jeśli nie, różnica logitów jest wyjaśniona kwantyzacją aktywacji).

## Etap 3 — CPU do sufitu

- Kernel GEMV wielowierszowy (2 lub 4 wiersze naraz), akumulacja całkowitoliczbowa w obrębie wiersza zamiast dodawania zmiennoprzecinkowego co blok.
- Przepakowanie wag offline pod kolejność ładowania SIMD; pomiar zysku z przeplotu wierszy.
- Strojenie rozmiaru kafla i sposobu czekania na barierze; pomiar kosztu jednej synchronizacji.
- Wariant SVE, jeśli Etap 1 potwierdził SVE i daje zysk.
- Uwaga na kluczach INT8 przez `sdot`.
- Pierwsza wersja regulatora termicznego.

**Gotowe, gdy:** dekodowanie 256 tokenów osiąga co najmniej 75% zmierzonego `B_eff`, wynik ciągły (10 minut) jest zmierzony i lepszy od bazowego llama.cpp, testy zgodności przechodzą.

## Etap 4 — niski bit

- Wybór źródła wag (model trenowany pod niski bit, gotowy kwant kodowy albo własny potok z rotacją i kalibracją) i dopasowanie układu bloku.
- Prawdziwy kernel tablicowy na `TBL`, 16 grup na instrukcję.
- Pomiar jakości: perplexity lub KLD względem modelu w wyższej precyzji.

**Gotowe, gdy:** model w niskim bicie daje akceptowalną jakość (próg ustalić przy wyborze modelu) i co najmniej 1,5× tok/s względem `Q4_0` tej samej wielkości w biegu ciągłym.

## Etap 5 — prefill na Mali-G715

- Kompilacja shaderów w CMake, minimalny kontekst Vulkana bez okna.
- Shader GEMM w FP16, potem uwaga; bufory współdzielone z CPU.
- Test zgodności wyniku GPU z CPU.

**Gotowe, gdy:** czas do pierwszego tokena dla promptu 512 tokenów jest co najmniej 2× krótszy niż na samym CPU, bez pogorszenia tekstu.

NPU nie jest alternatywą dla tego etapu: wymaga roota, a root [odpada](sciezka-npu.md). Jeśli GPU nie da zysku, ścieżką zapasową jest GEMM na CPU (`i8mm`).

## Etap 6 — pamięć i długi kontekst

- Bufor KV w INT8 jako domyślny, opcja INT4.
- Monitor pamięci z reakcją na PSI.
- Test 8K kontekstu na modelu 3B.

**Gotowe, gdy:** generowanie 1000 tokenów przy 8K kontekstu nie kończy się zabiciem procesu, RSS dla 3B w `Q4_0` z 4K kontekstu nie przekracza 3,5 GB, a spadek tok/s wraz z zapełnianiem kontekstu jest zmierzony.

## Etap 7 — spekulacja

- Wyszukiwanie n-gramów w prompcie z weryfikacją wsadową.
- Opcjonalnie mikro-drafter.
- Spięcie długości okna spekulacji z regulatorem termicznym.

**Gotowe, gdy:** wynik ze spekulacją jest identyczny token po tokenie z wynikiem bez niej, a zysk tok/s jest zmierzony na co najmniej dwóch typach promptów (powtarzalny, np. edycja kodu, i swobodny).

## Punkty odniesienia

Do porównań, nie jako cele. Cele ustala Etap 1.

| Co | Wartość | Skąd |
| --- | --- | --- |
| llama.cpp z SVE, Llama-3.2-3B Q4_K_M, Pixel 9 Pro | 12 tok/s | raport, niezweryfikowane |
| llama.cpp, LFM2.5-8B-A1B, Pixel 9 Pro XL, zimny | 22,7 tok/s, prefill 80 tok/s | `pixel-tensor-npu`, `g4/README.md` |
| To samo, 4000 tokenów ciągiem | średnio ~4,4 tok/s, na końcu 0,5 tok/s | tamże |
| Cel raportu dla 3B Q4 | 22–28 tok/s | założenie 40–52 GB/s |
| Cel raportu dla 3B w 2 bitach | 47–70 tok/s | to samo założenie plus istnienie wag |
