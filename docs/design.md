# Design, measurements and validation

Background for [README.md](../README.md): how the engine works, what limits the speed, where the
code is, and how it was checked against llama.cpp. All numbers are from one machine, an M5 Max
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

## How it works

- **Prompt processing** runs whole batches (4,096 tokens) on the Metal Performance Primitives
  matrix multiply with FP16 weights, expanded from the packed weights one layer at a time into a
  scratch buffer. Routing is done on the CPU: tokens are sorted by expert so that each expert's
  rows form tiles for one multiply.
- **Batches of up to 384 tokens skip the expansion** and multiply straight from the packed expert
  rows: converting 256 experts costs more than the few rows that use each. 49 tokens went from
  154 to 90 ms, 205 from 385 to 247 ms.
- **Generation** is bound by memory bandwidth: a token reads about 2.8 GB of weights in the Q4_K_M
  file (the 8 chosen experts, not all 256), about 7 ms at this GPU's 450 GB/s. Every kernel of a
  pass stays on the GPU, including the router's top-8 and the attention block ranking, so a pass
  is one command buffer with no round trip.
- **Small kernels are spread over many threads.** On this GPU the latency of a small kernel is set
  by the longest serial loop in a thread, not by total work, so the mixers use one SIMD group per
  output element and wide rows are split one 32-weight unit per thread.
- **Drafting.** A pass evaluates up to four tokens: the new one and up to three guessed by the
  draft block, which runs after each pass on a 4-bit copy of the output head. `append()` only uses
  a drafted row when the caller's token equals the guess, so sampling is untouched. The kernels
  are compiled with strict floating-point so that a drafted row is bit-identical to an undrafted
  one; that cost no speed. How many tokens to draft is decided per pass from running estimates of
  what a pass, a draft and an extra row cost and how often guesses were accepted.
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
  delta-net state cannot be rewound, so reuse works from snapshots (about 65 MB each, at most 16):
  one at each prompt end, one 8 tokens before it (the chat template rewrites the last tokens of a
  prompt on the next turn), and one about every 8K tokens of a long prompt.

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
- **Prompt processing** at 4,096 tokens is about a quarter attention, in a simple kernel that has
  not been tuned, and a quarter expert multiplies.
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

`QW_PROF=1` prints a per-stage time breakdown; `--verbose` logs batches and, at exit, how many
drafts were accepted. `QW_ROUTE=dump` forces the expert choices from a reference dump.
`QW_VPROF=1` gives the breakdown for the image encoder.

## Validation

- **Layer by layer:** with the expert choices forced from llama.cpp's router logits, every dumped
  activation and the final logits agree with llama.cpp: 0.4% RMS at 52 tokens, 2% at 2.3K tokens
  (Q4_K_M). Both the batch path, the small-batch path and the generation path were checked.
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
- **Unforced,** at 2.3K tokens against llama.cpp on Metal:

  | File | Logit difference (RMS) | KL | Same greedy tokens |
  |---|---|---|---|
  | `UD-Q8_K_XL` | 18% | 0.065 | 13 of 128 |
  | `UD-Q4_K_M` | 26% | 0.081 | 20 of 128 |
  | `UD-IQ2_M` | 13% | 0.008 | 115 of 128 |

  llama.cpp on the CPU against llama.cpp on Metal (Q4_K_M): 43%, KL 0.11, 20 of 128. The spread
  comes from experts whose router scores are nearly tied.
- **Drafting:** teacher-forced logits with and without drafting are bit-identical.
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
