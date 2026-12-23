# Design, measurements and validation

Background for [README.md](../README.md): how the engine works, the measurements behind its
tables, what limits the speed, where the code is, and how it was checked against llama.cpp. All numbers are from one machine, an M5 Max
with 128 GB.

## The model

GGUF architecture `qwen4exp`; llama.cpp's `src/models/qwen4exp.cpp` was the reference.

- 40 blocks of width 2,048, plus a 41st that is the model's own draft ("MTP") block.
- **Four residual streams.** The residual is 4 x 2,048 wide. Before and after each sub-layer a
  low-rank mixer (rank 256) normalises the streams, reads the sub-layer's input from them and
  writes its output back to all four.
- **30 gated delta-net layers** carry a recurrent state instead of a cache; **10 attention layers**
  (16 heads, 2 key/value heads) attend to at most 512 blocks of 4 past positions, picked per token
  by a small indexer, plus the current block. Up to 2,052 positions attention is dense.
- **Mixture of experts:** each token uses 8 of 256 experts (512 wide) chosen by a router, plus a
  shared expert.
- **N-gram embeddings** at layer 1: hashes of the last 2–4 tokens look up rows of a large table,
  which is the second shard of the model file.
- The draft block takes the trunk's output and the embedding of the token just produced and
  predicts the token after it.
- **Images** come from a separate encoder file (`mmproj`): a 27-block vision transformer whose
  output rows, one per 32 × 32 pixels, take the place of token embeddings.

## Model files and memory

Process footprint after a 2.3K-token request:

| File | Size on disk (both shards) | First shard | Default, with the 8-bit copies kept | `--low-mem` or `--precise`, and smaller Macs |
|---|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q8_K_XL` | 62 GB | 40.5 GB | 73 GB | 42 GB |
| `Qwen4-35B-A3B-UD-Q4_K_M` | 35 GB | 23.7 GB | 60 GB | 29 GB |
| `Qwen4-35B-A3B-UD-IQ2_M` | 27 GB | 15.1 GB | 57 GB | 26 GB |

- The difference between the last two columns is the 8-bit copies of the experts ("8-bit experts
  in prompt processing" below). They are kept only when this Mac has 96 GB or more and the
  weights plus the copies still leave 30 GB free: with 96 GB that is the Q4_K_M and IQ2_M files
  but not Q8_K_XL, with 128 GB all three.
- The weights are read in the bit width they are stored in (2–3 bit formats as 4-bit), so
  lower-bit files use less memory and generate faster.
- Memory grows with the conversation: about 27 KB per token of context (4–5 GB measured at 100K
  tokens), up to 1.6 GB of prompt-cache snapshots and up to about 3 GB for a conversation that is set aside.
- The n-gram table in the second shard (11–22 GB) is memory-mapped and not counted above: a
  token reads a few rows of it. When it fits next to the weights with 16 GB to spare, the server
  asks the system at start-up to read all of it into the file cache, so that generation does
  not wait for the disk; that memory is given back when something else needs it. Otherwise, and
  with `--low-mem`, the table is read on demand.
- `--engram FILE` (or `$QWEN4_ENGRAM`) takes the n-gram embedding table from another file instead
  of the second shard, which then need not be present. The model repository has the table on its
  own in several precisions (`engram/Qwen4-35B-A3B-engram-BF16.gguf_file`, 41 GB, is the lossless
  one; Q4_K_M comes with the 12 GB IQ4_NL table, whose rows are 7.6% RMS off). BF16, Q8_0 and
  IQ4_NL tables load; Q5_1 does not. A larger table costs disk space and file cache but no speed. It works like llama.cpp's `--ple`,
  which is accepted as another name for the option.
- The files above contain the model's draft block. `--mtp-model` takes it from another GGUF
  instead (for example `Qwen4-35B-A3B-mtp-Q8_0.gguf`); that is only useful for a file without one.
- Start-up takes 13–40 seconds when the 8-bit copies are made, 4–10 seconds otherwise, depending on
  the file and on how much of it is in the page cache.

## Running the server

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. One request runs at a time; others queue.

The server listens on localhost only by default. `--api-key` adds a bearer-token check, but it
is a plain HTTP server meant for local use: put it behind a proxy before exposing it to a network.

`./run.sh [options]` rebuilds if sources changed and then starts the server. Without `--model`
the server looks at `$QWEN4_MODEL`, then for `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` in
`./models/` or next to this folder.

## Images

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

## How it works

- **Prompt processing** runs whole batches (4,096 tokens) on the Metal Performance Primitives
  matrix multiply. Routing is done on the CPU: tokens are sorted by expert so that each expert's
  rows form tiles for one multiply; the GPU computes the shared expert while the CPU sorts. The
  mixers and the router use 16- and 32-bit weights.
- **The 256 experts of a layer are multiplied in 8 bits.** Each expert row
  is rotated by a Hadamard transform, which spreads large weights over their neighbours, and
  rounded to 8-bit integers with a scale per row; the inputs of a batch are rotated and rounded
  the same way with a scale per token, and the product is the int8 × int8 → int32 multiply that
  Metal 4.1 added. On a Mac with enough memory (96 GB or more, and 30 GB left after the model
  file and the 30 GB of copies) the 8-bit copies of all 40 layers are made once at start-up and kept. Otherwise, and
  with `--low-mem`, they are made for one layer at a time while a batch runs. `--precise` (or
  `QW_FP16_EXP=1`) uses FP16 experts instead, as v0.3.0 did.
- **The large projections are multiplied in 8 bits too** (new in this version): the inputs and
  outputs of the attention and delta-net layers and the shared expert, in batches of more than 64
  tokens. This happens only where the expert copies are kept; the same memory check covers these
  copies and 16-bit ones of the mixers. Otherwise, and with `--low-mem` or `--precise`, these
  matrices are expanded to FP16 one layer at a time. `QW_NO_DENSE_I8=1` keeps them in FP16 and
  the experts in 8 bits.
- **The delta-net recurrence runs in chunks of 64 tokens** (new in this version). Within a chunk the
  64 state updates are folded into one matrix update, so that the state advances by three
  matrix multiplies per chunk instead of token by token. What is left over at the end of a batch, and the
  tokens around a snapshot, go through the token-by-token kernel. All modes use it.
- **Small batches multiply straight from the packed expert rows**, exactly: converting 256
  experts costs more than the few rows that use each. That covers batches of up to 384 tokens,
  or up to 64 when the 8-bit copies are kept in memory. So the same tokens can go through
  different arithmetic depending on how many arrive together.
- **Attention inside a batch** over the first 2,052 positions, where every position is
  attended to, runs as matrix multiplies (query × keys, weights × values) in 16-bit floats. Above
  that, block scores are a matrix multiply as well, a radix select on the GPU picks each token's
  512 blocks, and the selected cells are gathered 32 at a time for small matrix multiplies.
- **Generation** is bound by memory bandwidth: a token reads about 2.8 GB of weights in the Q4_K_M
  file (the 8 chosen experts, not all 256), about 7 ms at this GPU's 450 GB/s. Every kernel of a
  pass stays on the GPU, including the router's top-8 and the attention block ranking, so a pass
  has no round trip. It is submitted four layers at a time, so that the GPU starts while the rest is
  still being encoded, and kernels that do not depend on each other run side by side.
- **`--gen8`** makes generation read the 16-bit matrices of a file (the projections and mixers of
  UD-Q8_K_XL) as 8-bit integers with a scale per 16 weights. Prompt processing keeps the
  original weights, which is why it costs memory instead of saving it. The output head stays as it is.
- **Small kernels are spread over many threads.** On this GPU the latency of a small kernel is set
  by the longest serial loop in a thread, not by total work, so the mixers use one SIMD group per
  output element and wide rows are split one 32-weight unit per thread.
- **Drafting.** A pass evaluates up to twelve tokens: the new one and guesses for the ones after
  it. `append()` only uses a drafted row when the caller's token equals the guess, so sampling
  is untouched. The kernels are compiled with strict floating-point so that a drafted row is
  bit-identical to an undrafted one; that cost no speed. Guesses come from two places:
  - *The draft block*, which runs after each pass on a 4-bit copy of the output head and
    proposes up to three tokens. How many to use is decided per pass from running estimates of
    what a pass, a draft and an extra row cost and how often guesses were accepted.
  - *The context.* The engine keeps the last 8 places where every 3 consecutive tokens occurred
    and takes the one with the longest match. When at least the last 4 tokens repeat an earlier
    stretch, the 3, 7 or 11 tokens that followed there become the guesses and the draft block is
    skipped for that pass. This is what makes copying text from the prompt fast. In passes of 6 and more
    tokens the experts' weights are read once per expert, not once per token that uses it.
- **The n-gram table is read ahead.** At start-up the engine asks the system to read the whole
  table (11–41 GB, memory-mapped) into the file cache, so that generation does not wait for the
  disk on rows it has not touched. The pages stay reclaimable. It does so only when the table
  fits next to the weights and expert copies with 16 GB of memory to spare; otherwise, and with
  `--low-mem` or `QW_NO_PREFETCH=1`, the table is read on demand.
- **Block ranking.** Picking the best 512 blocks by comparing every pair is quadratic. Above 2,048
  blocks the blocks are cut into about 1,024 chunks; at least 512 blocks reach the 512th-largest
  chunk maximum, so only blocks that reach it are ranked. At 100K tokens that took generation
  from 69 to 84 tok/s without drafting.
- **Weight formats.** Every matrix is kept in one of a few row formats that the generation kernels
  read in place (`src/weights.h`): FP16, two 8-bit layouts, 5-bit, 4-bit linear, 4-bit codebooks,
  2-bit. The IQ3_S, IQ3_XXS and IQ2_S formats of the IQ2_M file store codebook indices; they are
  re-encoded at load as 4-bit signed magnitudes, which is exact up to the 16-bit scales and took
  that file from 97 to 106 tok/s without drafting.
- **Prompt cache.** The engine holds one conversation and reuses the longest matching prefix. The
  delta-net state cannot be rewound, so reuse works from snapshots (about 65 MB each): one at each
  prompt end, one 8 tokens before it (the chat template rewrites the last tokens of a prompt on
  the next turn), and one about every 4K tokens of a long prompt, at most 24 (with less than
  96 GB of memory every 8K, at most 16).
- **One conversation is set aside** (new in this version) when a request arrives that cannot continue it,
  such as a client's request for a title: a conversation of 1,024 to 65,536 tokens is copied to
  ordinary memory with its snapshots (up to about 3 GB) and copied back when a later request shares
  more with it than with the current one. A shorter conversation does not replace a longer one that is set aside.

- **The image encoder** (`--mmproj`, `src/vision.mm`) has width 1,152, 16-pixel patches, learned
  position embeddings resized to the image, 2-D rotary positions, a 2 × 2 patch merge and a
  two-layer projector to the model width. It runs in one GPU command buffer per image with FP16
  weights. The engine addresses the output rows through negative token ids, unique per distinct
  image, so the prompt cache treats an image like any other run of tokens. The server keeps the
  most recently used encoded images (keyed by a hash of the file bytes), so a conversation that
  is resent does not encode its images again.
- **Image rows in the language model.**
  - *Positions.* The rotary embedding has three interleaved position axes (time, height, width),
    equal for text. The rows of an image share one time position and take their row and column as
    height and width; the image then advances the position counter by the larger of its two
    sides, not by its token count. The engine therefore keeps a rotary position per token,
    separate from the index into the attention cache.
  - *Attention blocks* are still formed by sequence order, four cells at a time whatever their
    positions; a block's pooled index key is rotated to the position of its first cell.
  - *N-gram embeddings* see every image row as the `<|image_pad|>` token (`ple.image_token_id`),
    both as the current token and as a predecessor of the text that follows.
  - *The draft block* gets the image row as the embedding of that position.

## Measurements

The tables in the README were measured on 2026-12-22: a chat prompt built from source code
(2.3K, 40K and 100K tokens) with one of two requests, then 160 greedy tokens, one server after
the other with 25–40-second pauses. The two requests were run twice at 2.3K and 40K and once at 100K. Prompt
speeds are those of the first request, whose prompt is evaluated whole; at 40K and 100K the second
one reuses the first one's cache. A third request asks for the first 40 lines of the 2.3K-token file back
(thinking off). The llama.cpp figures are from 2026-12-20 with the same prompts (build
`f863e4313`, `llama-server`, all layers on the GPU, with and without `--spec-type draft-mtp`).
v0.4.0 was run again on 2026-12-22 up to 40K tokens and came within 4% of its earlier prompt speeds.

v0.4.0 on the same requests (prompt processing; range of generation; the copy request). The 100K
column is from 2026-12-20:

| File | 2.3K context | 40K context | 100K context | Copy |
|---|---|---|---|---|
| `UD-Q8_K_XL` | 4,020 tok/s; 124 | 3,340 tok/s; 118–119 | 2,700 tok/s; 97–120 | 196–222 tok/s |
| `UD-Q4_K_M` | 3,950 tok/s; 154–159 | 3,370 tok/s; 148–167 | 2,750 tok/s; 120–150 | 255–261 tok/s |
| `UD-IQ2_M` | 4,140 tok/s; 148–181 | 3,440 tok/s; 150–168 | 2,750 tok/s; 119 | 265 tok/s |

- **Prompt processing is 1.2–1.3x faster than v0.4.0 at 2.3K tokens, 1.4x at 40K and 1.65x at
  100K**, and 2.4–2.8x llama.cpp. The 8-bit projections give 6–10% of that on Q4_K_M (4,660 and
  4,410 tok/s at 2.3K and 40K with `QW_NO_DENSE_I8=1`); the rest does not depend on them.
- **Other modes** (Q4_K_M, 2.3K / 40K tokens): `--precise` 2,830 / 3,160 tok/s, `--low-mem`
  3,070 / 3,400.
- **Generation without drafting is about 6% faster than v0.4.0** (104 against 98 tok/s, Q4_K_M at
  2.3K tokens, `qw-test`). With drafting it is level within the spread between requests, since a
  different text also means different guesses.
- **Copying** runs at 263, 288 and 293 tok/s on the three files; llama.cpp does 118, 148 and 162 with
  drafting and 69, 83 and 99 without.
- **Short prompts and follow-up turns** (Q4_K_M): fresh prompts of 49, 200 and 575 tokens take
  0.11–0.18, 0.14 and 0.19 s. Adding 17 and 115 tokens to a cached 3K-token conversation takes
  0.07 and 0.14 s.
- **Setting a conversation aside** (Q4_K_M) adds 10 ms to the unrelated request after 2.3K tokens, 65 ms
  after 20K and 210 ms after 60K; coming back takes 16–36 ms instead of 0.4, 4 and 12 s.
- **Memory** (process footprint after the 2.3K-token requests): 73 / 60 / 57 GB for the three
  files, 42 / 29 / 26 GB with `--low-mem`, 30 GB with `--precise` (Q4_K_M), 74 GB with `--gen8` (Q8_K_XL).
- **Start-up** takes 13–40 s when the copies are made, 4–10 s with `--low-mem`.
- **macOS 27 is required in every mode:** all kernels are compiled as Metal 4.1. v0.3.0 is the
  last version that runs on macOS 26.

## 8-bit generation (`--gen8`)

Off by default. With `UD-Q8_K_XL` it generates at 137–153 tok/s at 2.3K tokens and 126–144 at 40K
(118–134 and 120–135 without), and copies at 276–278 (263). Over 64 teacher-forced steps after a
2.3K-token prompt the mean KL divergence from the default was 0.012 (largest 0.17) and the most
likely token changed in 4 steps. It has no use with files that hold few 16-bit matrices, such as Q4_K_M.

## 8-bit experts in prompt processing

"How it works" has the mechanics; this is what the default costs in accuracy.

- **What is affected:** the recurrent state and the attention cache that a prompt leaves behind
  are slightly different from the exact ones, and everything generated afterwards starts from
  them. Generation itself always uses the weights of the model file as they are. The large projections of the other layers
  are affected in the same way where the copies are kept. Small batches
  (up to 64 tokens, such as a short follow-up message; up to 384 when the copies are not kept)
  are processed exactly.
- **How much, against llama.cpp** (Q4_K_M, 2.3K-token prompt, expert choices forced to
  llama.cpp's): logits differ by 4.9% RMS (KL divergence 0.005) by default, 3.1% (0.002) with 8-bit
  experts only, as in v0.4.0 and with `--low-mem`, and 0.7% (0.00006) with `--precise`. With the
  choices left free the default differed by 28% (KL 0.40) and picked another first token, against
  10% (KL 0.015) and the same token with `--precise`. That is one position of one prompt: this model's text depends on
  near-tied expert choices more than on anything else.
- **How much, over a longer stretch:** over 64 teacher-forced steps after that prompt, against
  v0.4.0's `--precise`, the mean KL divergence was 0.019 for the default (largest 0.34, the most
  likely token changed in 1 step), 0.013 with `--low-mem`, 0.012 for v0.4.0's default, and 0.003
  with `--precise`, which is what near-ties alone produce.
- **It depends on batch size:** the same tokens can give slightly different logits depending on
  how many arrive together, because small and large batches use different arithmetic.
- **When the copies are kept.** On a Mac with 96 GB or more, where the model file plus 30 GB
  for the copies still leaves 30 GB free (on a 96 GB Mac: not with Q8_K_XL), the copies of all
  layers are made at start-up and kept. On smaller Macs, and with `--low-mem`, they are made for one layer at a time while a
  prompt of 385 tokens or more is processed: the same arithmetic for the experts, no extra memory,
  30–45% slower than the default.
- **To turn it off** start the server with `--precise` (or set `QW_FP16_EXP=1`): prompts run at
  16 bits as in v0.3.0, with no extra memory. `--low-mem` does not turn it off.

## Limitations in detail

- One model architecture, one request at a time. Text and images only: video and audio parts
  return 400.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Large settings of `--image-max-tokens` are slow to encode (5 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- The engine holds one conversation, plus one set aside. The recurrent layers of this model
  cannot be rewound, so an edit deep inside a long conversation re-processes from the nearest
  earlier snapshot (one about every 4K tokens, or 8K with less than 96 GB of memory). A request that
  shares its first 4K tokens or more with the conversation, such as a long system prompt, rewinds it to a
  snapshot and does not set it aside.
- **Output is close to llama.cpp's but not the same text.** Each layer picks 8 of 256 experts per
  token, and many of those choices are near-ties that rounding differences flip. With the
  choices forced to llama.cpp's, logits agree to 0.4–2% (16-bit experts); left free they differ
  by 10–26% RMS and greedy continuations part ways after 13–115 tokens. llama.cpp's own CPU and
  Metal back ends differ from each other by more than that. The default
  [8-bit experts](#8-bit-experts-in-prompt-processing) add to this.
- Not done: an 8-bit attention cache.

## What sets the speed

Profile of one generation pass, Q4_K_M at 100K tokens (profiling forces a GPU sync per stage, so
the total is inflated; shares are what matters):

| Stage (profiler label) | Share |
|---|---|
| Residual mixers, 82 per token (`mixer`) | 30% |
| Experts and router (`experts`) | 20% |
| Sub-layer output projections (`gemm out`) | 15% |
| Delta-net layers (`gdn`) | 15% |
| Attention: block ranking, input, scoring | 16% |
| Output head | 3% |

- **Drafting pays less here than on a dense model**: a pass is short (about 10 ms for one
  token, 16 ms for four), and each run of the draft block adds about 4 ms.
- **Prompt processing** at 4,096 tokens was about a quarter attention and a quarter expert
  multiplies in v0.3.0. The 8-bit experts and the matrix-multiply attention are what took a
  2.3K-token prompt from 2,500 to 4,400 tok/s in v0.4.0. The gain since then is largest in long prompts
  (see Measurements).
- **The GPU slows under sustained load**, and the first run after switching model files is 10–15%
  slower while the page cache refills.

## What was tried and dropped

- **Forcing the expert choice from llama.cpp's `ffn_moe_topk` debug record** to compare logits:
  that record is not the selection. Forcing from its router logits works.
- **32-bit mixers** to see whether rounding in the mixers explains the difference from llama.cpp:
  no change; the difference comes from expert near-ties.
- **Measuring draft costs once at startup:** unreliable; they are now learned while generating,
  with a single-draft pass forced every 16th pass.
- **CPU block selection during generation:** a round trip per attention layer; replaced by the GPU
  ranking above.
- **Relaxed-precision matrix multiplies** (the `relaxed_precision` flag of the primitive): no
  change in speed or in the logits on this GPU.
- **Matrix-multiplying the union of the blocks that neighbouring tokens select:** the union is 3–4.4
  times one token's selection at 12–20K tokens, so most of the work was masked out.
- **Overlapping the delta-net kernel with the history store in batches:** the kernel took almost twice as long.
- **Smaller expert tiles and a fused gate/up expert kernel:** no faster.
- **A background thread that reads the n-gram table at start-up:** it kept the process from
  exiting cleanly and touched the pages itself; replaced by one `madvise` call.

## Code layout

| Path | Contents |
|---|---|
| `src/engine.mm`, `src/kernels.metal` | The engine and all Metal kernels |
| `src/weights.h`, `src/quant_tables.h` | GGUF weight formats: CPU decoders and conversion to the engine's row formats |
| `src/gguf.*`, `src/tokenizer.*` | GGUF reader, BPE tokenizer |
| `src/chat.*`, `src/sampler.*`, `src/server.*`, `src/main.cpp` | Template, sampling, HTTP API |
| `src/vision.*`, `src/kernels_vision.metal` | Image decoding (ImageIO), resizing, and the image encoder |
| `src/qw_test.cpp`, `src/vision_test.cpp` | Developer tools: timing, logit and embedding comparison, cache tests (`build/qw-test`, `build/vision-test`) |
| `tools/cmp_dump.cpp` | Compares per-layer activation dumps (`QW_DUMP`) with llama.cpp's (`ref/tools/ref_dump.cpp`) |
| `tests/` | Tokenizer, chat-template and server tests |
| `ref/` | `ref_logits.cpp` runs llama.cpp on a token file for reference logits (`REF_SHARDS=file` adds a separate n-gram table), `ref_mtmd.cpp` on a prompt with images (and can dump its activations); test prompts |

`QW_PROF=1` prints a per-stage time breakdown; `--verbose` logs batches, which expert path is
in use and, at exit, how many drafts were accepted. `QW_ROUTE=dump` forces the expert choices
from a reference dump; it takes effect only together with `QW_DUMP=file` (add
`QW_DUMP_ONLY=none` to keep that file small). `QW_VPROF=1` gives the breakdown for the image
encoder.

## Validation

- **Layer by layer:** with the expert choices forced from llama.cpp's router logits, every dumped
  activation and the final logits agree with llama.cpp: 0.4% RMS at 52 tokens, 2% at 2.3K tokens
  (Q4_K_M). Both the batch path, the small-batch path and the generation path were checked.
  These figures are for FP16 experts, the only path up to v0.3.0.
- **8-bit prompt processing** (Q4_K_M, 2,273-token prompt), against llama.cpp:

  | Mode | Logits, expert choices forced | Logits, left free | KL, left free | Same greedy tokens |
  |---|---|---|---|---|
  | `--precise` | 0.75% RMS (KL 0.00006) | 10% RMS | 0.015 | 20 of 48 |
  | `--low-mem` (8-bit experts) | 3.1% RMS (KL 0.0016) | 20% RMS | 0.030 | 11 of 48 |
  | default (8-bit experts and projections) | 4.9% RMS (KL 0.0054) | 28% RMS | 0.40 | 0 of 48 |

  v0.4.0 with the choices forced: 0.68% with `--precise`, 3.1% by default.
- **Image encoder:** against llama.cpp (`libmtmd`) on the same pixels, the output embeddings of a
  300-token image differ by 2% RMS. This is the same encoder as Qwen3.8-27B's with another
  output width; there llama.cpp's own GPU and CPU back ends differ by 3% on such an image,
  because a few tokens carry very large activations and are sensitive to rounding. The BF16, F16
  and F32 files give the same result.
- **Image prompts,** on llama.cpp's embeddings with the expert choices forced (Q4_K_M):
  - 319 tokens with one 300-token image: every dumped activation within 0.7%, logits 0.4%.
  - 2,607 tokens with a 300-token image at the start and a 12-token image near the end, long
    enough for block selection: activations within 2.5%, logits 1.3%, also when split into
    batches of 64 or 128 tokens. The block scores of the indexer agree to 0.04–0.6%, and of the
    512 blocks a token selects fewer than one differs on average.
  - Generation path: evaluated one token at a time, the activations at an image row, at the first
    text token after the image and at the prompt end agree to 0.3% through layer 7 (later layers
    drift with the unforced expert choices, as for text).
  - Unforced and with this encoder, the 319-token prompt gives llama.cpp's greedy continuation
    for 24 tokens before the two part ways (logits 32% RMS, KL 0.07), in line with text prompts.
  - Text prompts give bit-identical logits with and without the image code.
- **Separate n-gram table** (`--engram`, BF16 table with the Q4_K_M weights), against llama.cpp
  loading the same two files: the embedding rows are bit-identical, and with the expert choices
  forced every dumped activation agrees to 0.6% and the final hidden state to 0.4% (52 tokens).
  With the bundled IQ4_NL table instead, the rows are 7.6% off and the final hidden state 3.4%.
  Left free at 2.3K tokens, all four pairings of table and engine give the same next token and
  differ by 10–27% RMS, so the effect of the table is inside the spread described below.
- **Unforced,** at 2.3K tokens against llama.cpp on Metal (measured on an earlier version):

  | File | Logit difference (RMS) | KL | Same greedy tokens |
  |---|---|---|---|
  | `UD-Q8_K_XL` | 18% | 0.065 | 13 of 128 |
  | `UD-Q4_K_M` | 26% | 0.081 | 20 of 128 |
  | `UD-IQ2_M` | 13% | 0.008 | 115 of 128 |

  llama.cpp on the CPU against llama.cpp on Metal (Q4_K_M): 43%, KL 0.11, 20 of 128. The spread
  comes from experts whose router scores are nearly tied.
- **Drafting:** the logits of 200 greedy steps on a copy request, which use passes of up to 12
  tokens, are bit-identical with and without drafting (Q4_K_M; 120 steps on Q8_K_XL, with and
  without `--gen8`).
- **Weight formats:** the re-encoded IQ3_S, IQ3_XXS and IQ2_S rows decode to within 0.02–0.07% of
  the reference decoder (the rounding of their scales to 16 bits).
- **Prompt cache:** a repeated prompt, an extended prompt, an edited tail and a deep edit give the
  same next token as fresh evaluation (`build/qw-test … --cachetest`). Logits are bit-identical
  when the same batches are replayed; an extension that goes through the small-batch path differs
  from a fresh full batch by rounding (KL below 0.001).
- **Tokenizer, chat template, server:** compared with llama.cpp's tokenizer and a jinja2 rendering
  of the model's template; 29 end-to-end server tests against a mock engine; multi-turn chat,
  streaming, thinking off and tool calls were also run against the real model.

To re-run the comparison:

```sh
L=../llama.cpp
clang++ -std=c++17 -O2 ref/tools/ref_logits.cpp -I$L/include -I$L/ggml/include $L/build/src/libllama.a \
  $(find $L/build/ggml -name '*.a') -framework Metal -framework Foundation -framework Accelerate \
  -framework MetalKit -o ref/tools/ref_logits
M=models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
./ref/tools/ref_logits $M ref/data/p_med.tok ref/data/p_med.ref 48
./build/qw-test $M ref/data/p_med.tok --ref ref/data/p_med.ref --greedy 48
```
