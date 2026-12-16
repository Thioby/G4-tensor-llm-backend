# Materiały źródłowe

Surowe artefakty z rozmowy z Gemini „Silniki LLM dla Pixel 10a" (15–16 grudnia 2026), zachowane bez redakcji merytorycznej. To materiał referencyjny, a nie kod ani ustalenia projektu — ocena jest w [analizie rozmowy](../analiza-rozmowy.md).

| Plik | Co to jest | Jak powstał |
| --- | --- | --- |
| [raport-deep-research.md](raport-deep-research.md) | Pełny raport Gemini Deep Research: katalog projektów, model roofline, architektura, 106 źródeł użytych i 159 przejrzanych | Wyciągnięty z panelu raportu w przeglądarce i przekonwertowany do Markdowna; dziennik rozumowania modelu pominięty |
| [projekt-canvas-v1.md](projekt-canvas-v1.md) | Pierwsza, pełna wersja dokumentu Canvas z projektem budowy | Wyciągnięty z historii wersji Canvas; usunięte znaczniki „Edytowano" wstawiane przez widok różnic |
| [gemini-scaffold/](gemini-scaffold/) | Zawartość `pixel10a-llm-engine.zip` (25 plików, 43 944 B) | Rozpakowana bez zmian, poza jedną zmianą nazwy (niżej) |

## Uwagi

- **`gemini-scaffold/CLAUDE.gemini.md`** nazywał się w paczce `CLAUDE.md`. Nazwa została zmieniona, żeby narzędzia agentowe nie ładowały go automatycznie jako instrukcji dla tego repozytorium. Odwołania do `CLAUDE.md` wewnątrz paczki dotyczą tego pliku.
- **Kod z paczki nie był budowany ani uruchamiany.** Przeszedł tylko kontrolę składni; znane wady opisuje [przegląd szkieletu](../przeglad-szkieletu.md).
- **`gemini-scaffold/docs/RESEARCH_REPORT.md`** to skrót raportu bez linków do źródeł. Wersją pełną jest `raport-deep-research.md`.
- Kod wklejony przez Gemini bezpośrednio do czatu był uszkodzony przez renderowanie (znikały nazwy nagłówków w `#include` i argumenty szablonów), dlatego źródłem kodu jest wyłącznie paczka ZIP.
- Przypisy w raporcie prowadzą do stron zewnętrznych w stanie z grudnia 2026; ich treści nie archiwizowałem.
