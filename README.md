# G4-tensor-llm-backend

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

An LLM engine written for one phone: the Pixel 10a with the Google Tensor G4 chip. It runs Gemma 4 E4B fully on the device, with no root and no network. In our test it generates text **more than 50% faster than LiteRT-LM**, Google's own engine, on the same phone.

| Chat | Stop and conversation memory | In Polish |
| --- | --- | --- |
| ![Questions about the blue sky and the red sunset](docs/obrazy/rozmowa.png) | ![A stopped answer and a question about the start of the chat](docs/obrazy/zatrzymanie.png) | ![Three tips for good sleep](docs/obrazy/po-polsku.png) |

Screenshots of the demo app on a Pixel 10a. The top line shows the speed of the last answer.

## Benchmarks

Gemma 4 E4B, Pixel 10a (Android 17), 256 answer tokens for an English prompt, greedy decoding, 3 runs with pauses.

| Engine | Decode (tok/s) | 1500 tokens in one go | Prefill (tok/s) |
| --- | --- | --- | --- |
| **This engine, GPU + drafter** | **21.1 / 20.9 / 20.9** | **20.4** | 202–209 |
| This engine, CPU + drafter | 17.4 / 16.8 / 16.6 | 13.1 | 57–66 |
| LiteRT-LM, GPU + speculative decoding | 11.9 / 13.4 / 13.5 | 13.3 | not measured separately |
| LiteRT-LM, GPU | 9.6 / 9.8 / 9.8 | not measured | **255–309** |
| LiteRT-LM, CPU | 8.6 / 8.6 / 6.5 | not measured | 49–73 |
| llama.cpp, CPU | 5.6 | not measured | 19 |

How to read this:

- **LiteRT-LM still wins at prefill**, by 20–50%.
- **Speed depends on the text**, because it depends on how many tokens the drafter guesses right. In the app, with sampling (temperature 1.0), answers longer than one sentence ran at 14–16 tok/s. We did not measure LiteRT-LM with the same settings.
- The weight files are different quantizations of the same model, so this compares speed, not answer quality.
- LiteRT-LM prefill and the rows without speculative decoding are from 16 December 2026, the rest from 22 December. Power draw was not measured.

### Short calls from a real app

13 calls recorded from an in-app assistant, replayed on the same phone. Average seconds per call, one run, greedy decoding, context 4096. This engine read the fixed system messages once after loading (2.4 s for E2B, 6.3 s for E4B; not included below).

| Call | E2B, this engine | E2B, LiteRT-LM | E4B, this engine | E4B, LiteRT-LM |
| --- | --- | --- | --- | --- |
| Choose one of a few options (6) | **1.23** | 3.42 | **3.30** | 5.00 |
| Fill a JSON field (1) | **0.34** | 1.89 | **0.83** | 2.45 |
| Answer from documents (6), first token | **1.18** | 1.73 | 3.18 | **2.67** |
| Answer from documents (6), whole answer | **2.89** | 3.98 | **5.06** | 7.43 |
| All 13 calls together | **25.1** | 46.3 | **51.0** | 77.0 |

- **On E4B, LiteRT-LM starts long answers sooner**, because it reads new text faster.
- Whole answers have different lengths in both engines (on E4B ours were often shorter), so compare the first token and the writing speed: 50 against 22 tok/s on E2B, 30 against 17 on E4B.
- LiteRT-LM ran E2B in float32 and E4B in float16, because E4B in float32 did not fit in memory.
- On 134 labelled choices E2B was right 95 times in both engines. The LiteRT-LM answers for that test were recorded on a Mac.

Raw results: [benchmarks/compare/](benchmarks/compare/). Method: [docs/benchmarki.md](docs/benchmarki.md) and [docs/wsad-i-spekulacja.md](docs/wsad-i-spekulacja.md) (in Polish).

## Where the speed comes from

Memory limits decoding: each pass reads about 3 GB of weights, and the phone delivers about 30 GB/s. One token per pass means about 10 tok/s at most. So the engine:

1. **Guesses several tokens at once.** Google's small MTP drafter proposes the next tokens and the model checks them in one pass. The answer is the same as without guessing.
2. **Runs the layers on the GPU** with its own Vulkan shaders, using int8 cooperative matrices to read the prompt.
3. **Shortens the output layer.** Instead of all 262,144 rows it computes only about 4096 best candidates exactly.
4. **Does not read the same start twice.** It keeps the memory of repeated system messages and reads only the new part.
5. **Does not write what is already known.** In JSON answers it puts the known text in itself, and picks from a list by comparing the options directly.

## Getting started

You need a Pixel with Tensor G4 (tested only on the 10a), about 5 GB of space, Android SDK with NDK 28.2 and CMake 3.22.1, JDK 17 and `glslang` (`brew install glslang`).

**Model.** `gemma-4-E4B-it-Q4_0.gguf` comes from `ggml-org/gemma-4-E4B-it-GGUF`. The drafter is made from `model.safetensors` in `google/gemma-4-E4B-it-assistant`:

```sh
python3 tools/convert_drafter.py model.safetensors gemma-4-E4B-it-drafter.gguf
adb shell mkdir -p /data/local/tmp/g4bench/models
adb push gemma-4-E4B-it-Q4_0.gguf gemma-4-E4B-it-drafter.gguf /data/local/tmp/g4bench/models/
```

**Demo app:**

```sh
cd android && ./gradlew :demo:assembleDebug
adb install -r demo/build/outputs/apk/debug/demo-debug.apk
adb shell am start -n io.g4.demo/.ChatActivity --es models /data/local/tmp/g4bench/models
```

**Terminal:** the `g4_chat` program, described in [docs/rozmowa.md](docs/rozmowa.md).

## In your own app

The library is in [android/g4](android/g4) and described in [docs/android.md](docs/android.md).

```kotlin
val engine = G4Engine.open(model = File(folder, "gemma-4-E4B-it-Q4_0.gguf"), drafter = File(folder, "gemma-4-E4B-it-drafter.gguf"))
engine.startChat(systemMessage = "Answer briefly.")
engine.ask("Why is the sky blue?").collect { part -> print(part) }
engine.close()
```

Single requests without history can also return JSON with fixed fields:

```kotlin
val fields = listOf(JsonField("target", choices = listOf("help", "search")), JsonField("query"))
engine.askOnce("Where is my order?", systemMessage = "Route the message.", jsonFields = fields).collect { part -> print(part) }
```

## Limits

- Only Gemma 4 E2B and E4B in `Q4_0`, and only text: no images, audio, tools or thinking mode.
- An app with the model loaded uses about 4 GB of memory, and loading takes about 5 s.
- A chat longer than the context (4096 tokens by default) ends with an error.
- The NPU needs root, so it is out of scope ([why](docs/sciezka-npu.md)).

## Documents

The documents are in Polish.

| Document | Contents |
| --- | --- |
| [docs/wsad-i-spekulacja.md](docs/wsad-i-spekulacja.md) | How the engine works: GPU, drafter, prompt, time profile |
| [docs/rozmowa.md](docs/rozmowa.md) | `g4_chat`: tokenizer, chat template, sampling |
| [docs/android.md](docs/android.md) | Android library and demo app |
| [docs/benchmarki.md](docs/benchmarki.md) | Measurement method and older results |
| [docs/profil-urzadzenia.md](docs/profil-urzadzenia.md) | Measured parameters of the Pixel 10a |

Material from before the engine was built; its numbers are often estimates, not measurements: [architecture](docs/architektura.md), [stages](docs/plan-etapow.md), [hardware and roofline](docs/sprzet-i-roofline.md), [reference projects](docs/projekty-referencyjne.md), [analysis of the Gemini conversation](docs/analiza-rozmowy.md), [scaffold review](docs/przeglad-szkieletu.md), [sources](docs/zrodla/README.md).

## Author and license

Made by [Thioby](https://github.com/Thioby). Licensed under [MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`): MIT-style terms for everyone except Anthropic, PBC and its affiliates. It is a source-available license, not open source as defined by the OSI.

It does not cover third-party code: the LiteRT-LM headers in [third_party/litert_lm](third_party/litert_lm) and the Gradle Wrapper files in [android](android) are under Apache 2.0. Model weights are not part of this repository and have their own licenses.
