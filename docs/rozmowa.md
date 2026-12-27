# Rozmowa z modelem

`g4_chat` przyjmuje tekst, prowadzi rozmowę wieloturową i wypisuje odpowiedź na bieżąco. Domyślnie liczy na GPU.

```sh
adb push build/android/g4_chat /data/local/tmp/g4bench/
./g4_chat --model models/gemma-4-E4B-it-Q4_0.gguf --drafter models/gemma-4-E4B-it-drafter.gguf \
  --system "Odpowiadaj krótko." --show-speed
```

Pytania czyta z wejścia albo z powtarzanej flagi `--ask`. Pozostałe flagi: `--cpu`, `--context` (4096), `--longest-answer` (1024), `--temperature`, `--top-k`, `--top-p`, `--seed`. Bez nich bierze ustawienia z pliku modelu (1,0 / 64 / 0,95); `--temperature 0` wybiera zawsze najlepszy token.

## Części

| Plik | Rola |
| --- | --- |
| [src/tokenizer.cpp](../src/tokenizer.cpp) | BPE Gemmy 4 ze słownika i scaleń zapisanych w GGUF |
| [src/chat_format.cpp](../src/chat_format.cpp) | Tury system / użytkownik / model |
| [src/sampler.cpp](../src/sampler.cpp) | Temperatura, top-k, top-p |
| [src/chat_engine.cpp](../src/chat_engine.cpp) | Cała rozmowa w jednej klasie, wspólna z [biblioteką dla Androida](android.md) |
| [src/text_generator.hpp](../src/text_generator.hpp) | Pętla generowania ze spekulacją, wspólna z `g4_run` |

Znaczniki sterujące wpisane w treść wiadomości (np. `<|turn>`) są zwykłym tekstem, więc użytkownik nie może podrobić tury.

Przy losowaniu token wybiera zawsze model główny, a zgadnięcie draftera jest przyjmowane tylko wtedy, gdy trafiło w ten wybór. Rozkład odpowiedzi się więc nie zmienia.

## Pojedyncze zapytania

`ChatEngine::answer_once` odpowiada na jedno zapytanie bez historii: wiadomość systemowa, treść i opcjonalne pola JSON. Po nim trzeba zacząć rozmowę od nowa przez `start_chat`.

- **Wspólny początek.** Silnik zostawia w pamięci najdłuższy znany początek promptu, a dla 8 ostatnich wiadomości systemowych trzyma kopię kluczy i wartości. `learn_start` czyta taką wiadomość zawczasu, np. po załadowaniu modelu.
- **Początek promptu na dysku.** `Request::stored_prompt_start` to stały początek treści, np. pierwszy dokument pomocy. Jego klucze i wartości trafiają do pliku w `EngineSettings::stored_starts_directory` i następnym razem są wczytywane w 1–2 ms zamiast czytania od nowa. Plik ma ~18 KB na token (E2B), zostają 32 ostatnio używane. Podany tekst musi być początkiem `prompt`; część, która się różni, jest pomijana.
- **Pole z listą wyborów.** Model nie pisze, tylko porównujemy wyniki tokenów dozwolonych wartości.
- **Pole tekstowe.** Klucze i znaki JSON wstawia silnik, model pisze samą wartość do zamykającego cudzysłowu.

Wymuszany tekst musi wyglądać tak, jak model sam by go napisał: blok ```` ```json ````, wcięcia i te same granice tokenów. Zwarty JSON `{"pole":` i sam cudzysłów na wejściu sprawiały, że zamiast pustego pola model zmyślał wartości (15 z 70 odpowiedzi innych niż przy swobodnym pisaniu). Po zmianie różni się 5 z 70, i to tylko o pola, których nie było na liście.

Sprawdzone i odrzucone:

- Zgadywanie tokenów z powtórzeń w prompcie zamiast z draftera: ~5% na E2B, nic na E4B.
- Rozpakowanie wag raz na 32 tokeny w `multiply_prompt.comp`: 88 zamiast 205 tok/s, prawdopodobnie przez brak rejestrów.

Osiem pytań pomocy na E2B (1100–1385 tokenów, pierwszy dokument 138–279 tokenów): pierwsze słowo średnio po 1,32 zamiast 1,61 s. Inny podział promptu na paczki zmienia zaokrąglenia, więc 3 z 8 odpowiedzi były inaczej sformułowane.

Pomiar: `g4_calls` i `litertlm_calls` odtwarzają te same zapytania z katalogu plików. `g4_calls` ze zmienną `G4_STORED_STARTS` zapisuje początki z plików `*.start.txt` w podanym katalogu.

## Sprawdzone (22 grudnia 2026)

- Tokenizer: 2419 tekstów (polski, kod, emoji, pisma azjatyckie, losowe znaki) identycznie jak oficjalny `tokenizer.json`.
- Format: dwie tury z wiadomością systemową identyczne z szablonem Jinja z pliku modelu.
- To samo ziarno daje ten sam tekst z drafterem i bez (80 tokenów, jeden prompt) oraz przy 4096 kandydatach i pełnym słowniku (3 ziarna po 60 tokenów).

## Czego brakuje

- Narzędzia, obrazy, dźwięk i tryb myślenia. Tekst z kanału myśli jest ukrywany, ale zostaje w kontekście.
- Rozmowa dłuższa niż kontekst kończy się błędem; starych tur nie usuwamy.
- Start trwa ~5 s (przepakowanie wag na GPU, budowa listy kandydatów).
- Przy temperaturze 1,0 drafter trafia rzadziej: krótkie polskie odpowiedzi szły 12–16 tok/s.
