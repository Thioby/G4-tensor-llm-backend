# Biblioteka dla Androida

Moduł [android/g4](../android/g4) buduje AAR z silnikiem (tylko `arm64-v8a`, od Androida 13). Moduł [android/demo](../android/demo) to prosty czat, który go używa.

```sh
cd android
./gradlew :g4:assembleRelease
```

Wynik: `android/g4/build/outputs/aar/g4-release.aar`. AAR dołączony jako plik nie niesie zależności, więc aplikacja musi sama dodać `kotlinx-coroutines-android`.

## API

| Wywołanie | Co robi |
| --- | --- |
| `G4Engine.open(model, drafter, contextTokens, gpu, storedStarts)` | Wczytuje model, ~5 s; `storedStarts` to katalog na zapamiętane początki promptów |
| `startChat(systemMessage, sampling)` | Zaczyna nową rozmowę bez ponownego wczytywania modelu |
| `ask(question, longestAnswer, onFinished)` | `Flow<String>` z kolejnymi kawałkami odpowiedzi; `onFinished` dostaje szybkość |
| `askOnce(prompt, systemMessage, jsonFields, longestAnswer, sampling, storedPromptStart, onFinished)` | Pojedyncze pytanie bez historii; z `jsonFields` odpowiedź jest zawsze poprawnym JSON-em z tymi polami |
| `learnStart(systemMessage)` | Czyta wiadomość systemową zawczasu, żeby pierwsze `askOnce` z nią było szybsze |
| `contextTokensLeft()` | Ile tokenów zmieści się jeszcze w rozmowie |
| `close()` | Zwalnia pamięć; po nim silnika nie można używać |

- Całą pracę wykonuje jeden własny wątek silnika, więc wywołania są bezpieczne z wątku głównego, a równoległe pytania czekają na swoją kolej.
- Anulowanie zbierania `Flow` zatrzymuje odpowiedź. Napisana część zostaje w rozmowie i można pytać dalej. Czytania promptu nie da się przerwać.
- `askOnce` domyślnie wybiera zawsze najlepszy token. Zapamiętuje przeczytane wiadomości systemowe, więc kolejne pytania z tą samą zaczynają się szybciej. Po `askOnce` rozmowę trzeba zacząć od nowa przez `startChat`.
- `storedPromptStart` to stały początek `prompt`, np. pierwszy dokument pomocy. Silnik zapisuje jego stan w `storedStarts` i przy następnym pytaniu nie czyta go od nowa, także po ponownym uruchomieniu aplikacji. Nie podawaj tam danych użytkownika: plik zostaje na dysku.
- Błędy (brak pliku, nieobsługiwany procesor lub GPU, pełny kontekst) to `G4Exception`.
- `Sampling()` bez wartości bierze ustawienia z pliku modelu; `Sampling(temperature = 0f)` wybiera zawsze najlepszy token.

## Aplikacja demo

Szuka modeli w swoim katalogu `Android/data/io.g4.demo/files` albo w katalogu z parametru `models`. Parametry `system` i `ask` ustawiają wiadomość systemową i pierwsze pytanie:

```sh
adb shell "am start -n io.g4.demo/.ChatActivity --es models /data/local/tmp/g4bench/models --es ask 'Dlaczego niebo jest niebieskie?'"
```

## Sprawdzone na Pixelu 10a (22 grudnia 2026)

- Cztery tury rozmowy, przerwanie odpowiedzi w połowie i pytanie po przerwaniu.
- Zamknięcie zwalnia całą pamięć GPU (z 4,1 GB na 0,1 GB w aplikacji), ponowne otwarcie działa.

Niesprawdzone: modele we własnym katalogu aplikacji, aplikacja z włączonym R8, inne telefony i praca w tle.
