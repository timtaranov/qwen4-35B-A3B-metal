# qwen4-35B-A3B-metal

A single-model inference server for [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
on Apple silicon, with an OpenAI-compatible API and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 4,470–5,120 tokens per
second and generates at 104–179 tokens per second, depending on the model file and context length.
On the same files llama.cpp does 1,630–2,020 and 77–120 with its own drafting on, 59–97 without.

![Speed on an M5 Max by model file, with llama.cpp in brackets. UD-Q8_K_XL: prompt processing 4,470–4,980 tok/s (1,680–1,890), generation 104–135 (77–90). UD-Q4_K_M: 4,560–5,120 (1,630–1,890), 121–171 (93–118). UD-IQ2_M: 4,600–5,020 (1,730–2,020), 108–179 (102–120).](docs/speed.png)

*Ranges over 2.3K–100K tokens of context, both with drafting on; the full tables are under [Speed](#speed).*

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: 57–73 GB depending on the model file on a Mac with 96 GB or more, 26–42 GB on smaller
  Macs and with `--low-mem`, plus the context cache
  ([by file](docs/design.md#model-files-and-memory)).
- A GGUF of Qwen4-35B-A3B (GGUF architecture `qwen4exp`), both shards in the same folder.

## Quick start

```sh
git clone https://github.com/timtaranov/qwen4-35B-A3B-metal && cd qwen4-35B-A3B-metal
make                                              # builds ./qwen4-server

mkdir -p models                                   # put both shards of a model file here, for example
#   Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
#   Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf
#   Qwen4-35B-A3B-mmproj-BF16.gguf      its image encoder, 0.9 GB (optional)
#   (from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

./qwen4-server --verbose --model models/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
               --mmproj models/Qwen4-35B-A3B-mmproj-BF16.gguf
```

The image encoder is optional: `--mmproj` lets chat requests carry images, sent as base64
`data:` URLs in the usual OpenAI form (see [docs/design.md](docs/design.md#images)); without it
the server is text-only.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.
[docs/design.md](docs/design.md#running-the-server) lists the endpoints and the other ways to
start the server.

## Model files

| File | Size on disk (both shards) |
|---|---|
| `Qwen4-35B-A3B-UD-Q8_K_XL` | 62 GB |
| `Qwen4-35B-A3B-UD-Q4_K_M` | 35 GB |
| `Qwen4-35B-A3B-UD-IQ2_M` | 27 GB |

These three files were tested; they come from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Pass the first
shard (`-00001-of-00002.gguf`); the second, which holds the model's n-gram embedding table, is
found next to it.

Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S. A file that uses any other format is refused.
[docs/design.md](docs/design.md#model-files-and-memory) has memory use by file and the notes on
the n-gram table (`--engram`) and the draft block (`--mtp-model`).

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | First shard of the model file |
| `--mtp-model PATH` | none | Take the draft block from this GGUF |
| `--engram FILE` | none | Take the n-gram embedding table from this GGUF instead of the second shard |
| `--mmproj PATH` | none | Image encoder of the model: accept images in chat requests |
| `--image-max-tokens N` | 2116 | Scale larger images down to N tokens (4–4096); more tokens keep more detail |
| `--image-min-tokens N` | 8 | Scale smaller images up to N tokens |
| `--draft N` | 3 | Tokens the model's draft block may guess per generation pass (0–3). A copy of earlier context can extend a pass to 11 guesses for any N above 0. Guesses are verified, so the output is the same for any N; 0 turns drafting off |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--low-mem` | off | Do not keep the [8-bit expert copies](docs/design.md#8-bit-experts-in-prompt-processing) (32 GB less) and do not read the n-gram table ahead. The experts are still multiplied in 8 bits; prompts are 30–45% slower. Macs with less than 96 GB always run this way |
| `--precise` | off | Process prompts with 16-bit weights instead of 8-bit copies: output closer to llama.cpp's, prompts slower, no extra memory |
| `--gen8` | off | Generate from 8-bit copies of the 16-bit layer matrices (excluding the output head): about 15% faster with `UD-Q8_K_XL` (~1.1 GB more memory, [not exact](docs/design.md#8-bit-generation---gen8)); no use with `UD-Q4_K_M` |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | `qwen4-35b-a3b` | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Thinking is on by default, so a short `max_tokens` can be used up before any answer text.
`"enable_thinking": false` (or `"reasoning_effort": "off"` / `"none"`) turns it off. The model's
template knows the efforts `low`, `high` and `xhigh`; `medium` is treated as `high`.

## Speed

Measured on an M5 Max against llama.cpp on the same file: a chat prompt of source code of the
given length, then 160 tokens of greedy generation. Expect less on smaller chips, and about 10%
variation with how warm the machine is. [docs/design.md](docs/design.md) has the method, the
comparison with earlier versions and what sets these numbers.

Prompt processing, by prompt length in tokens:

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **4,980 tok/s** | 1,890 tok/s | **4,620 tok/s** | 1,850 tok/s | **4,470 tok/s** | 1,680 tok/s |
| `UD-Q4_K_M` | **5,120 tok/s** | 1,870 tok/s | **4,730 tok/s** | 1,890 tok/s | **4,560 tok/s** | 1,630 tok/s |
| `UD-IQ2_M` | **5,020 tok/s** | 2,020 tok/s | **4,740 tok/s** | 1,960 tok/s | **4,600 tok/s** | 1,730 tok/s |

Generation after that prompt (range over two requests, run twice up to 40K). The llama.cpp column is with its
drafting on (`--spec-type draft-mtp`, which uses the same draft block); its default is in
brackets.

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **118–134 tok/s** | 81–85 (68) | **120–135 tok/s** | 79–90 (65) | **104–108 tok/s** | 77–86 (60) |
| `UD-Q4_K_M` | **158–171 tok/s** | 107 (82–86) | **147–166 tok/s** | 109–118 (81) | **121–122 tok/s** | 93–96 (73) |
| `UD-IQ2_M` | **150–179 tok/s** | 115–120 (97) | **131–173 tok/s** | 108–119 (91) | **108–122 tok/s** | 102–115 (82) |

- **Prompt processing is 2.4–2.8x llama.cpp.** The large matrices are multiplied in 8 bits, which
  is not exact: 4.9% error in the logits in a controlled comparison with llama.cpp. `--precise`
  selects 16 bits (0.7%) at 2,800–3,200 tok/s
  ([details](docs/design.md#8-bit-experts-in-prompt-processing)).
- **Generation is mostly 1.3–1.5x llama.cpp with its drafting on (about level for `UD-IQ2_M` at
  100K), and 1.4–2x its default.** Each
  pass evaluates the new token plus guesses for the ones after it; the gain comes from guesses
  being accepted, so it varies with the text. With `--draft 0` the three files generate at about
  79, 105 and 114 tok/s at 2.3K and 77, 102 and 111 at 40K.
- **Copying is fastest:** text that repeats a stretch of the context comes back at 260–290
  tok/s.
- **Short prompts** cost more per token than long ones: 49 tokens take 0.11–0.18 s, 200 tokens
  0.14 s, 575 tokens 0.19 s.
- **Follow-up turns:** adding a short message to a cached conversation re-processes only the new
  tokens (17 tokens: 0.07 s, 115 tokens: 0.14 s). Sending the same prompt again takes a
  millisecond.

## Limitations

- One model architecture, one request at a time. One conversation is cached, plus one set aside.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- An edit inside a long conversation re-processes from the nearest earlier snapshot.
- Output is close to llama.cpp's but not the same text, and the large matrices are multiplied in 8
  bits during prompt processing by default, which is not exact (`--precise` selects 16 bits).

[docs/design.md](docs/design.md#limitations-in-detail) has the details and the measurements.

## More

- [docs/design.md](docs/design.md): how the engine works, what sets the speed, code layout, and
  how it was validated against llama.cpp.
- Tests, which need a model file for its vocabulary:
  - `sh tests/build_server_mock.sh && python3 tests/server_test.py` runs the API tests against a
    mock engine, with no GPU work.
  - `tests/tok_compare.sh` compares the tokenizer with llama.cpp's and so also needs a built
    llama.cpp checkout (`LLAMA_DIR`).
  - `build/qw-test` (built by `make`) times the engine and compares logits with reference dumps
    made by `ref/tools/ref_logits.cpp`, which links llama.cpp.
  - `build/vision-test MMPROJ IMAGE` (built by `make`) runs the image encoder alone and can
    compare its output with a dump made by `ref/tools/ref_mtmd.cpp`, which links llama.cpp.

## License

MIT, see [LICENSE](LICENSE). Third-party components and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model files are not part of this
repository and have their own licenses.
