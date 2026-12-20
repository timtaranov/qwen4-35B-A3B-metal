# qwen4-35B-A3B-metal

A single-model inference server for [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
on Apple silicon, with an OpenAI-compatible API and image input.
It is written from scratch for this one model and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 1,800–2,500 tokens per
second and generates at 90–148 tokens per second, depending on the model file and context length.
On the same files llama.cpp does 1,500–2,050 and 68–115 with its own drafting on, 60–96 without.

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 26 / Metal 4.1 or later (built and tuned on M5 Max).
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: roughly the size of the first model shard plus ~32 GB for precomputed Hadamard-INT8 expert prefill buffers on Macs with ≥96 GB RAM (`--low-mem` disables them to run in the first shard's footprint plus a few GB), plus the context cache.
- A GGUF of Qwen4-35B-A3B (GGUF architecture `qwen4exp`), both shards in the same folder.

## Quick start

```sh
git clone https://github.com/timtaranov/qwen4-35B-A3B-metal && cd qwen4-35B-A3B-metal
make                                              # builds ./qwen4-server

mkdir -p models                                   # put both shards of a model file here, for example
#   Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
#   Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
#   Qwen4-35B-A3B-mmproj-BF16.gguf      its image encoder, 0.9 GB (optional)
#   (from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

./qwen4-server --verbose --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
               --mmproj models/Qwen4-35B-A3B-mmproj-BF16.gguf
```

The image encoder is optional: `--mmproj` lets chat requests carry images (see [Images](#images));
without it the server is text-only.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. One request runs at a time; others queue.

The server listens on localhost only by default. `--api-key` adds a bearer-token check, but it
is a plain HTTP server meant for local use: put it behind a proxy before exposing it to a network.

### Images

Start the server with the model's image encoder (`--mmproj models/Qwen4-35B-A3B-mmproj-BF16.gguf`,
or `$QWEN4_MMPROJ`; the F16 and F32 files load too) and send images as base64 `data:` URLs in the
usual OpenAI form:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "text", "text": "What is in this picture?"}]}
```

- Images are accepted in user messages and in tool results. Parts of type `image` with the data
  under `source.data`, `image`, `url` or `data` work as well.
- Any format macOS can decode works (JPEG, PNG, HEIC, WebP, …).
- An image costs one token per 32 × 32 pixels plus two, so 302 tokens for 640 × 480. Images above
  `--image-max-tokens` (default 2116, about 1472 × 1472) are scaled down first.
- Encoding takes 40 ms for 300 tokens, 0.4 s for 1,200 and 1.25 s for 2,100. After that the image
  is part of the cached conversation, so follow-up turns do not pay for it again.
- The encoder adds about 0.9 GB of memory. Text-only requests run exactly as without it.

`./run.sh [options]` rebuilds if sources changed and then starts the server. Without `--model`
the server looks at `$QWEN4_MODEL`, then for `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` in
`./models/` or next to this folder. Startup takes 4–10 seconds once the file is in the page cache.

## Model files

| File | Size on disk (both shards) |
|---|---|
| `Qwen4-35B-A3B-UD-Q8_K_XL` | 62 GB |
| `Qwen4-35B-A3B-UD-Q4_K_M` | 35 GB |
| `Qwen4-35B-A3B-UD-IQ2_M` | 27 GB |

These three files were tested; they come from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Pass the first shard (`-00001-of-00002.gguf`); the second, which
holds the model's n-gram embedding table (11–22 GB), is found next to it and is only memory-mapped:
a token reads a few rows of it.

- Supported tensor formats: F32, F16, BF16, Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q5_0, Q4_0, Q2_0, IQ4_XS,
  IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S. A file that uses any other format is refused.
- The weights are read in the bit width they are stored in (2–3 bit formats as 4-bit), so lower-bit
  files use less memory and generate faster.
- Memory use is about the size of the first shard plus 2–5 GB (an estimate, not a measured process
  size). It grows with the conversation: about 27 KB per token of context (2.7 GB at 100K tokens)
  and up to 1 GB of prompt-cache snapshots.
- `--engram FILE` (or `$QWEN4_ENGRAM`) takes the n-gram embedding table from another file instead
  of the second shard, which then need not be present. The model repository has the table on its
  own in several precisions (`engram/Qwen4-35B-A3B-engram-BF16.gguf_file`, 41 GB, is the lossless
  one; Q4_K_M comes with the 12 GB IQ4_NL table, whose rows are 7.6% RMS off). BF16, Q8_0 and
  IQ4_NL tables load; Q5_1 does not. A larger table costs disk space but hardly any memory or
  speed, because only the rows that are read get paged in. It works like llama.cpp's `--ple`,
  which is accepted as another name for the option.
- The files above contain the model's draft block. `--mtp-model` takes it from another GGUF
  instead (for example `Qwen4-35B-A3B-mtp-Q8_0.gguf`); that is only useful for a file without one.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | First shard of the model file |
| `--mtp-model PATH` | none | Take the draft block from this GGUF |
| `--engram FILE` | none | Take the n-gram embedding table from this GGUF instead of the second shard |
| `--mmproj PATH` | none | Image encoder of the model: accept images in chat requests |
| `--image-max-tokens N` | 2116 | Scale larger images down to N tokens (4–4096); more tokens keep more detail |
| `--image-min-tokens N` | 8 | Scale smaller images up to N tokens |
| `--draft N` | 3 | Max tokens drafted per generation pass (0–3). Drafts are verified, so the output is the same for any N; 0 turns drafting off |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--low-mem` | off | Skip persistent Hadamard-INT8 expert prefill buffers (~32 GB); expand experts on the fly during prefill |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | `qwen4-35b-a3b` | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Thinking is on by default, so a short `max_tokens` can be used up before any answer text.
`"enable_thinking": false` (or `"reasoning_effort": "off"` / `"none"`) turns it off. The model's
template knows the efforts `low`, `high` and `xhigh`; `medium` is treated as `high`.

## Speed

Measured on an M5 Max on 2026-12-04 against llama.cpp (build `c3e91d61a`, `llama-server`, all
layers on the GPU) on the same file: a chat prompt of the given length, then 160 tokens of greedy
generation. Expect less on smaller chips, and about 10% variation with how warm the machine is.

Prompt processing, by prompt length in tokens:

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **2,450 tok/s** | 2,010 tok/s | **2,200 tok/s** | 1,740 tok/s | **1,900 tok/s** | 1,650 tok/s |
| `UD-Q4_K_M` | **2,530 tok/s** | 2,050 tok/s | **2,350 tok/s** | 1,510 tok/s | **1,800 tok/s** | 1,510 tok/s |
| `UD-IQ2_M` | **2,530 tok/s** | 2,020 tok/s | **2,270 tok/s** | 1,820 tok/s | **2,000 tok/s** | 1,710 tok/s |

Generation after that prompt. The llama.cpp column is with its drafting on
(`--spec-type draft-mtp`, which uses the same draft block); its default is in brackets.

| File | 2.3K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **111 tok/s** | 85 (69) | **101 tok/s** | 84 (65) | **90 tok/s** | 68 (60) |
| `UD-Q4_K_M` | **148 tok/s** | 99 (85) | **125 tok/s** | 94 (75) | **110 tok/s** | 74 (72) |
| `UD-IQ2_M` | **144 tok/s** | 115 (96) | **128 tok/s** | 102 (91) | **117 tok/s** | 85 (82) |

- **Generation is 1.2–1.5x llama.cpp with its drafting on, 1.5–1.8x its default.** Each pass
  evaluates the new token plus up to three tokens guessed by the model's own draft block; the gain
  comes from guesses being accepted, so it varies with the text. With `--draft 0` the three files
  generate at about 74, 100 and 106 tok/s at short context and 65, 80 and 88 at 100K.
- **Prompt processing is 1.15–1.55x llama.cpp.**
- **Short prompts** cost more per token than long ones: 49 tokens take 90 ms, 205 tokens 250 ms,
  2,309 tokens 920 ms.
- **Follow-up turns:** adding a short message to a cached conversation re-processes only the new
  tokens (15 tokens: 75 ms). Sending the same prompt again takes a millisecond.

## Limitations

- One model architecture, one request at a time. Text and images only: video and audio parts
  return 400.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Large settings of `--image-max-tokens` are slow to encode (5 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- The engine holds one conversation. The recurrent layers of this model cannot be rewound, so an
  edit deep inside a long conversation re-processes from the nearest earlier snapshot (one about
  every 8K tokens).
- **Output is close to llama.cpp's but not the same text.** Each layer picks 8 of 256 experts per
  token, and many of those choices are near-ties that rounding differences flip. With the expert
  choices forced to llama.cpp's, logits agree to 0.4% (52 tokens) and 2% (2.3K tokens). Left free,
  they differ by 12–26% RMS (KL 0.005–0.08) and greedy continuations part ways after 13–115
  tokens. llama.cpp's own CPU and Metal back ends differ from each other by more than that.
- Not done: a faster attention kernel for prompt batches (about a quarter of the time at 4,096
  tokens), block selection on the GPU during prompt processing, an 8-bit attention cache.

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
