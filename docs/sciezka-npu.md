# Ścieżka NPU (DarWINN) na Tensor G4

Raport Gemini zaleca całkowite pominięcie NPU. Po przeczytaniu obu repozytoriów, na które się powołuje, obraz jest bardziej zniuansowany. Ten dokument zbiera to, co faktycznie w nich napisano (stan na 16 grudnia 2026).

## Dwa źródła, dwa wnioski

### `qbnasasn/Google-Tensor-Chips`

- Narzędzia bezpośredniego dostępu do NPU dla Tensor G2 (Pixel 7), G3 (Pixel 8) i G4 (Pixel 9 Pro XL).
- Pomiar autora: pojedynczy blok FFN transformera liczy się na NPU **wolniej** niż na CPU — ~1,81 ms kontra ~1,57 ms na G2 i ~2,01 ms kontra ~1,66 ms na G3. Uzasadnienie: dekodowanie jest ograniczone przepustowością pamięci, a NPU dzieli magistralę z CPU.
- Część o G4 jest wkładem użytkownika Thr45hx i autor repozytorium zaznacza, że jej nie weryfikował. Pokazuje ona, że grafy z wagami poniżej bajta kompilują się i uruchamiają na NPU.
- Wymaga roota (Magisk) i podpięcia się pod proces aparatu.
- Katalog `on-device-llm/` podaje bazowe wyniki llama.cpp bez roota: ~13–21 tok/s na G2 i ~19–22 tok/s na G3 w `llama-bench` (Qwen2.5-1.5B), ale tylko ~9 i ~7 tok/s w prawdziwym `llama-server`.

### `xThr45hx-npu/pixel-tensor-npu`

Niezależny runtime w C dla NPU Tensor G6 (Pixel 11) i G4 (Pixel 9), z backendem do llama.cpp. Licencja MIT, opublikowany 5 grudnia 2026. Katalog `g4/` zawiera `libnpu_g4`: bibliotekę, która rozmawia ze sterownikiem wyłącznie przez `ioctl` na `/dev/edgetpu`, bez bibliotek producenta.

Wyniki na **Tensor G4** (Pixel 9 Pro XL), model LFM2.5-8B-A1B (MoE, ~1B aktywnych parametrów):

| | NPU | CPU |
| --- | --- | --- |
| Dekodowanie, krótki bieg | ~11,4 tok/s | 22,7 tok/s (`llama-bench tg32`, zimny telefon) |
| Prefill | 112 tok/s (3062 tokeny) do 142 tok/s (781 tokenów) | 80 tok/s (`pp64`) |
| 4000 tokenów od zimnego startu | 360 s, płasko 11,2 tok/s | 899 s, dławienie po ~11 min |
| Temperatura rdzeni big | 28 → 40 °C | 75–91 °C |
| Jakość (KLD względem BF16) | 0,271 średnio | 0,285 dla stockowego Q4_0 |

Czego na G4 brakuje:

- **Działa jako root.** README sekcji `g4/` nie opisuje żadnej drogi bez roota.
- **Skompilowane programy NPU nie są w repozytorium**, podobnie jak narzędzia, które je budują. Bez nich biblioteka nie ma czego uruchomić.
- Graf może mieć tylko jedną operację TPU; nie ma polecenia zwolnienia grafu w firmware.

Dla **Tensor G6** projekt jest znacznie dalej: dowolny GGUF przez kafle int4, łańcuchowanie (jedno wywołanie NPU na warstwę), uwaga na NPU, a od 11 grudnia 2026 transport przez usługę Tachyon bez roota i bez allowlisty. Te wyniki nie przenoszą się na G4.

## Sprostowanie odpowiedzi Gemini

Gemini nie otworzył repozytorium i zmieszał generacje układów. Poniższe liczby podał w kontekście Pixela 10a, a pochodzą z Pixela 11 Pro XL (Tensor G6):

| Liczba | Faktyczne źródło |
| --- | --- |
| 18,0 tok/s CPU Q4_0 kontra 12,5–13,2 tok/s NPU, Llama-3.2-3B | Tensor G6 |
| ~0,3 ms stałego kosztu wywołania NPU, 113 wywołań na token | Tensor G6 (na G4: 0,294 ms, po kolejkowaniu 0,086 ms dla FC 512×2048) |
| 0,02–0,05 J/token na rdzeniach CPU przy NPU kontra 0,33–0,36 J | Tensor G6 |
| Podłoga `uclamp.min = 850` i spadek rdzeni mid do ~0,5 GHz | Tensor G6 |
| Wątek OpenMP kręcący się w barierze, ~2 W | Tensor G6 |

## Dwie obserwacje, które dotyczą także silnika CPU

Zmierzone na G6, ale mechanizmy są wspólne dla jądra Androida na układach Tensor, więc warto je sprawdzić u siebie:

1. **Zarządca częstotliwości karze wątki, które śpią.** Jeśli wątek dekodujący czeka na akcelerator albo na barierę, rdzenie mid spadają do ~0,5 GHz i praca między oczekiwaniami idzie ~3× wolniej. Autor ustawia podłogę `uclamp.min`, co wymaga roota. Bez roota trzeba tak ułożyć pracę, żeby wątki nie zasypiały w środku tokena.
2. **Aktywne czekanie kosztuje tyle, co praca.** Wątek kręcący się w pętli w oczekiwaniu na barierę brał ~2 W i grzał telefon jak pełne obciążenie. Pula wątków ze szkieletu Gemini robi dokładnie to, i to bez końca — patrz [przegląd szkieletu](przeglad-szkieletu.md#pula-wątków).

## Co to znaczy dla projektu

```mermaid
flowchart TD
    A[Czy silnik ma działać na niezrootowanym Pixelu 10a?] -->|tak| B[CPU do dekodowania, Vulkan do prefillu]
    A -->|root dopuszczalny| C[Czy Pixel 10a ma ten sam sterownik /dev/edgetpu co Pixel 9?]
    C -->|nie wiadomo, sprawdzić w Etapie 1| D[Jeśli tak: NPU jako kandydat na prefill i pracę ciągłą]
    D --> E[Blokada: brak opublikowanych programów NPU dla G4]
    B --> F[Obserwować pixel-tensor-npu: czy Tachyon trafi na G4]
```

- **Wariant bez roota** (domyślny, jeśli silnik ma trafić do aplikacji): NPU odpada, zostaje architektura z raportu. Pomiar ciągły z projektu `pixel-tensor-npu` jest wtedy ostrzeżeniem: CPU na pełnych obrotach nie utrzyma tempa dłużej niż kilka minut, więc trzeba projektować pod wynik ciągły, a nie szczytowy.
- **Wariant z rootem**: NPU jest realnym kandydatem na prefill (do 142 tok/s kontra 80 na CPU) i na długie sesje. Koszt wejścia jest wysoki, bo trzeba odtworzyć lub pozyskać programy NPU.
- **Niezależnie od wariantu** warto w Etapie 1 sprawdzić obecność i uprawnienia `/dev/edgetpu` na Pixelu 10a oraz śledzić, czy autor przeniesie transport Tachyon na G4.

Nazwa repozytorium (`G4-tensor-llm-backend`) pasuje do obu wariantów; wybór należy do [decyzji przed startem](../README.md#decyzje-do-podjęcia).
