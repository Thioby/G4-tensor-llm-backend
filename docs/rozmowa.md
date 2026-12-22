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

## Sprawdzone (22 grudnia 2026)

- Tokenizer: 2419 tekstów (polski, kod, emoji, pisma azjatyckie, losowe znaki) identycznie jak oficjalny `tokenizer.json`.
- Format: dwie tury z wiadomością systemową identyczne z szablonem Jinja z pliku modelu.
- To samo ziarno daje ten sam tekst z drafterem i bez (80 tokenów, jeden prompt) oraz przy 4096 kandydatach i pełnym słowniku (3 ziarna po 60 tokenów).

## Czego brakuje

- Narzędzia, obrazy, dźwięk i tryb myślenia. Tekst z kanału myśli jest ukrywany, ale zostaje w kontekście.
- Rozmowa dłuższa niż kontekst kończy się błędem; starych tur nie usuwamy.
- Start trwa ~5 s (przepakowanie wag na GPU, budowa listy kandydatów).
- Przy temperaturze 1,0 drafter trafia rzadziej: krótkie polskie odpowiedzi szły 12–16 tok/s.
