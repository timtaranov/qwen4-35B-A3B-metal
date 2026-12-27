# qwen4-35B-A3B-metal

A single-model inference server for [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
on Apple silicon, with an OpenAI-compatible API and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 5,090–5,940 tokens per
second and generates at 123–205 tokens per second for one request, depending on the model file and context length;
speeds above 188 need the less exact `--fast`. Eight requests at once reach up to 361 in total. On the same files
llama.cpp does 1,630–2,020, and 77–120 for one request with its own drafting on (59–97 without) or up to 324 in total for eight.

![Speed on an M5 Max by model file, with llama.cpp below. UD-Q8_K_XL: prompt processing 5,090–5,760 tok/s (1,680–1,890), generation 123–325 (77–216). UD-Q4_K_M: 5,120–5,890 (1,630–1,890), 134–356 (93–324). UD-IQ2_M: 5,260–5,940 (1,730–2,020), 152–361 (102–320). Generation runs from one request to the total of eight at once.](docs/speed.png)

*Generation: the lower value is one request, the slowest over 2.3K–100K tokens of context, with drafting on. The upper one is
eight requests at once with 2K-token prompts, all answers added up: here with `--fast`, which is less exact, and for llama.cpp with
drafting off, which is faster there. The full tables are under [Speed](#speed) and [Batched decode](#batched-decode-and-subagents).*

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: 26–40 GB depending on the model file, plus the context and prompt caches: 36–50 GB after
  requests of up to 100K tokens ([by file](docs/design.md#model-files-and-memory)), and
  [other cached conversations](#batched-decode-and-subagents).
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

./qwen4-server --verbose \
               --fast # optional fast mode with lossy 4-bit precision for higher performance
               --model models/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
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
| `--draft N` | 3 | Tokens the model's draft block may guess per generation pass (0–3). A copy of earlier context can extend a pass to 11 guesses for any N above 0. Guesses are verified, so the output is the same for any N (with `--fast` it can differ slightly); 0 turns drafting off |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `-np N`, `--parallel N` | auto | Requests answered at the same time, 1–12. `auto` is 8 on Macs with 96 GB of memory or more, 6 with 64 GB and 4 below that |
| `--precise` | off | Exact weights everywhere: prompts are processed in 16 bits, about 20% slower, and 16-bit matrices stay 16-bit in generation. Turns `--fast` off |
| `--fast` | off | Generate from [4-bit copies](docs/design.md#4-bit-generation---fast) of the output head and all large matrices except the experts: 11–25% faster without drafting, less exact. Prompt processing is unchanged. Turns `--precise` off |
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
| `UD-Q8_K_XL` | **5,760 tok/s** | 1,890 tok/s | **5,510 tok/s** | 1,850 tok/s | **5,090 tok/s** | 1,680 tok/s |
| `UD-Q4_K_M` | **5,890 tok/s** | 1,870 tok/s | **5,590 tok/s** | 1,890 tok/s | **5,120 tok/s** | 1,630 tok/s |
| `UD-IQ2_M` | **5,940 tok/s** | 2,020 tok/s | **5,640 tok/s** | 1,960 tok/s | **5,260 tok/s** | 1,730 tok/s |

Generation after that prompt (range over two requests, run twice up to 40K). The llama.cpp column is with its
drafting on (`--spec-type draft-mtp`, which uses the same draft block); its default is in
brackets.

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **133–146 tok/s** | 81–85 (68) | **123–138 tok/s** | 79–90 (65) | **132 tok/s** | 77–86 (60) |
| `UD-Q4_K_M` | **150–157 tok/s** | 107 (82–86) | **135–142 tok/s** | 109–118 (81) | **134–147 tok/s** | 93–96 (73) |
| `UD-IQ2_M` | **160–172 tok/s** | 115–120 (97) | **152–188 tok/s** | 108–119 (91) | **157 tok/s** | 102–115 (82) |

With `--fast`, the same requests:

| File | Prompt, 2.3K | Generation, 2.3K | Prompt, 40K | Generation, 40K | Prompt, 100K | Generation, 100K |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | 5,810 tok/s | **148–168 tok/s** | 5,450 tok/s | **152–189 tok/s** | 4,960 tok/s | **124–146 tok/s** |
| `UD-Q4_K_M` | 5,930 tok/s | **181–192 tok/s** | 5,630 tok/s | **160–197 tok/s** | 5,230 tok/s | **164–166 tok/s** |
| `UD-IQ2_M` | 5,970 tok/s | **167–187 tok/s** | 5,650 tok/s | **154–205 tok/s** | 5,210 tok/s | **137–153 tok/s** |

- **Prompt processing is 2.9–3.1x llama.cpp.** The large matrices other than the experts are
  multiplied in 8 bits, which is not exact: 5.7% error in the logits in a controlled comparison
  with llama.cpp. `--precise` selects 16 bits (0.6%) at 4,490–4,630 tok/s
  ([details](docs/design.md#8-bit-prompt-processing)).
- **Generation is 1.2–1.7x llama.cpp with its drafting on, and 1.7–2.2x its default.** Each
  pass evaluates the new token plus guesses for the ones after it; the gain comes from guesses
  being accepted, so it varies with the text.
- **`--fast` helps `UD-Q4_K_M` and `UD-Q8_K_XL` most.** Without drafting (`--draft 0`, 14K context)
  the three files generate at 97, 105 and 117 tok/s by default and at 116, 130 and 130 with
  `--fast`. With `UD-IQ2_M` the gain is small, and at 100K this test was slower with it. It costs
  accuracy: 10% error in the logits instead of 5.7%, and in a 64-token test the most likely token
  changed 2–7 times instead of 0–1.
- **Copying is fastest:** text that repeats a stretch of the context comes back at 275–303 tok/s
  (287–306 with `--fast`).
- **Short prompts** cost more per token than long ones: 32 tokens take 0.07 s, 155 tokens
  0.09 s, 495 tokens 0.13 s.
- **Follow-up turns:** adding a short message to a cached conversation re-processes only the new
  tokens (16 tokens: 0.06 s, 141 tokens: 0.09 s). Sending the same prompt again takes a
  millisecond.

## Batched decode and subagents

Clients can send several requests at once, and the model generates up to eight answers together
(six on Macs with 64 GB of memory, four below that; `-np N` changes it). Further requests wait in line.

Generation speed with several requests at once, all answers added up (2K-token prompts, default settings,
prompt processing not counted):

| File | 4 requests | 8 requests |
|---|---|---|
| `UD-Q8_K_XL` | **235–239 tok/s** | **296–301 tok/s** |
| `UD-Q4_K_M` | **257–292 tok/s** | **336–355 tok/s** |
| `UD-IQ2_M` | **278–299 tok/s** | **331–362 tok/s** |

- **The total goes up, each single answer slows down:** with `UD-Q4_K_M` to 51–74 tok/s each with four requests
  and 30–45 with eight. A single request runs at full speed, with drafting.
- **llama.cpp with eight slots** (`-np 8`) generates at 216, 295–324 and 319–320 tok/s in total on the three files. The whole
  set of eight, prompts included, finishes 1.6–1.9x sooner here.
- **Memory** grows with the number and length of the conversations: about 1.9 GB for one of 63K tokens.
  A lower `-np` keeps fewer of them on the GPU.

[docs/design.md](docs/design.md#several-conversations) has the measurements and the details.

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
