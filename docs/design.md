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

| File | Size on disk (both shards) | First shard | After a 2.3K-token request | After requests of up to 100K tokens |
|---|---|---|---|---|
| `Qwen4-35B-A3B-UD-Q8_K_XL` | 62 GB | 40.5 GB | 40 GB | 50 GB |
| `Qwen4-35B-A3B-UD-Q4_K_M` | 35 GB | 23.7 GB | 29 GB | 39 GB |
| `Qwen4-35B-A3B-UD-IQ2_M` | 27 GB | 15.1 GB | 26 GB | 36 GB |

- `--fast` and `--precise` are within about 1 GB of this after a short prompt. v0.5.0 took 73, 60
  and 57 GB, because it kept 30 GB of 8-bit expert copies. Prompts now read the experts from their
  packed rows.
- 8-bit copies of the other large matrices (1.7 GiB) are kept for prompt processing when the Mac has the
  memory for them. Otherwise those matrices are expanded to FP16 one layer at a time.
- The weights are read in the bit width they are stored in (2–3 bit formats as 4-bit), so
  lower-bit files use less memory and generate faster.
- Memory grows with use: about 27 KB per token of context, prompt-cache snapshots of about 65 MB
  each, for each of up to eight [conversations](#several-conversations) on the GPU, and up to 24 GB for
  more that are set aside on a 128 GB Mac.
- The n-gram table in the second shard (11–22 GB) is memory-mapped and not counted above: a
  token reads a few rows of it. When it fits next to the weights with 16 GB to spare, the server
  asks the system at start-up to read all of it into the file cache, so that generation does
  not wait for the disk; that memory is given back when something else needs it. Otherwise the
  table is read on demand.
- `--engram FILE` (or `$QWEN4_ENGRAM`) takes the n-gram embedding table from another file instead
  of the second shard, which then need not be present. The model repository has the table on its
  own in several precisions (`engram/Qwen4-35B-A3B-engram-BF16.gguf_file`, 41 GB, is the lossless
  one; Q4_K_M comes with the 12 GB IQ4_NL table, whose rows are 7.6% RMS off). BF16, Q8_0 and
  IQ4_NL tables load; Q5_1 does not. A larger table costs disk space and file cache but no speed. It works like llama.cpp's `--ple`,
  which is accepted as another name for the option.
- The files above contain the model's draft block. `--mtp-model` takes it from another GGUF
  instead (for example `Qwen4-35B-A3B-mtp-Q8_0.gguf`); that is only useful for a file without one.
- Start-up takes 3–17 seconds, depending on the file and on how much of it is in the page cache.

## Running the server

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Responses carry a
llama.cpp-style `timings` object. Up to eight requests are answered together
([details](#several-conversations)).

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
  matrix multiply. Routing is done on the GPU too: it picks each token's experts, sorts the tokens by
  expert so that each expert's rows form tiles of up to 64 for one multiply, and sets the size of the
  dispatches that follow, so a batch does not wait for the CPU.
- **The 256 experts of a layer are read from their packed rows.** Each tile unpacks the rows of its
  expert, 64 weights at a time, to 16-bit floats in threadgroup memory and multiplies them there. Gate and up
  projection share one multiply. This is exact up to 16-bit rounding and needs no copies of the experts.
- **The other large matrices are multiplied in 8 bits:** the inputs and outputs of the attention
  and delta-net layers, the shared expert and the mixers, in batches of more than 64 tokens. Each row
  is rotated by a Hadamard transform, which spreads large weights over their neighbours, and
  rounded to 8-bit integers with a scale per row; the inputs of a batch are rotated and rounded
  the same way with a scale per token, and the product is the int8 × int8 → int32 multiply that
  Metal 4.1 added. `--precise` uses FP16 instead.
- **For experiments:** `QW_NO_DENSE_I8=1` keeps all of these matrices in FP16, `QW_NO_MIX_I8=1` only the mixers.
  `QW_PERSIST_EXP_I8=1` goes back to v0.5.0's 8-bit expert copies (30 GB), and
  `QW_CPU_ROUTE=1` sorts the tokens on the CPU.
- **The delta-net recurrence runs in chunks of 64 tokens.** Within a chunk the
  64 state updates are folded into one matrix update, so that the state advances by three
  matrix multiplies per chunk instead of token by token. What is left over at the end of a batch, and the
  tokens around a snapshot, go through the token-by-token kernel. All modes use it.
- **Batches of up to 64 tokens** use a separate expert kernel that also reads the packed rows, and the
  other matrices in 16 bits; with `--fast` they use the 8-bit copies, because the originals are
  not kept. Up to 12 tokens go through the generation kernels. So the same tokens can go through different
  arithmetic depending on how many arrive together.
- **Attention inside a batch** over the first 2,052 positions, where every position is
  attended to, runs as matrix multiplies (query × keys, weights × values) in 16-bit floats. Above
  that, block scores are a matrix multiply as well, a radix select on the GPU picks each token's
  512 blocks, and the selected cells are gathered 32 at a time for small matrix multiplies.
- **Generation** is bound by memory bandwidth: a token reads about 2.8 GB of weights in the Q4_K_M
  file (the 8 chosen experts, not all 256), about 7 ms at this GPU's 450 GB/s. Every kernel of a
  pass stays on the GPU, including the router's top-8 and the attention block ranking, so a pass
  has no round trip. It is submitted four layers at a time, so that the GPU starts while the rest is
  still being encoded, and kernels that do not depend on each other run side by side.
- **16-bit matrices are read as 8-bit integers** in generation, with a scale per 16 weights. That matters
  for UD-Q8_K_XL, whose projections and mixers are 16-bit; the other two files hold few such matrices.
  `--precise` keeps them in 16 bits.
- **`--fast`** generates from 4-bit copies of the output head and of all large matrices except the
  experts ([below](#4-bit-generation---fast)).
- **Small kernels are spread over many threads.** On this GPU the latency of a small kernel is set
  by the longest serial loop in a thread, not by total work, so the mixers use one SIMD group per
  output element and wide rows are split one 32-weight unit per thread.
- **Drafting.** A pass evaluates up to twelve tokens: the new one and guesses for the ones after
  it. `append()` only uses a drafted row when the caller's token equals the guess, so sampling
  is untouched. A drafted row is bit-identical to an undrafted one, except with `--fast`: there passes of two or more
  tokens multiply the large matrices in half precision (`QW_MV_HALF=0` turns that off), which is close but not
  identical ([Validation](#validation)). Guesses come from two places:
  - *The draft block*, which runs after each pass on a 4-bit copy of the output head and
    proposes up to three tokens. How many to use is decided per pass from running estimates of
    what a pass, a draft and an extra row cost and how often guesses were accepted.
  - *The context.* The engine keeps the last 8 places where every 3 consecutive tokens occurred
    and takes the one with the longest match. When at least the last 4 tokens repeat an earlier
    stretch, the 3, 7 or 11 tokens that followed there become the guesses and the draft block is
    skipped for that pass. This is what makes copying text from the prompt fast. In passes of 10 and more
    tokens the experts' weights are read once per expert, not once per token that uses it.
- **The n-gram table is read ahead.** At start-up the engine asks the system to read the whole
  table (11–41 GB, memory-mapped) into the file cache, so that generation does not wait for the
  disk on rows it has not touched. The pages stay reclaimable. It does so only when the table
  fits next to the weights with 16 GB of memory to spare; otherwise, and with
  `QW_NO_PREFETCH=1`, the table is read on demand.
- **Block ranking.** Each attention layer needs the best 512 blocks of a token. A radix select in one
  dispatch finds them in time proportional to the number of blocks, in prompts and in generation.
- **Weight formats.** Every matrix is kept in one of a few row formats that the generation kernels
  read in place (`src/weights.h`): FP16, two 8-bit layouts, 5-bit, 4-bit linear, 4-bit codebooks,
  2-bit. The IQ3_S, IQ3_XXS and IQ2_S formats of the IQ2_M file store codebook indices; they are
  re-encoded at load as 4-bit signed magnitudes, which is exact up to the 16-bit scales and took
  that file from 97 to 106 tok/s without drafting.
- **Prompt cache.** The engine holds [several conversations](#several-conversations) and reuses the longest matching prefix. The
  delta-net state cannot be rewound, so reuse works from snapshots (about 65 MB each): one at each
  prompt end, one 8 tokens before it (the chat template rewrites the last tokens of a prompt on
  the next turn), and one about every 4K tokens of a long prompt, at most 8 (every 8K on Macs with
  64 GB or less, at most 6 below 64 GB). When an answer ends normally, only the last one, the last prompt end, the one before it and
  those at shared beginnings are kept.
- **Conversations set aside** are copied to ordinary memory with up to three snapshots plus those at shared
  beginnings, and copied back when a later request shares more with them than with the current one.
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

The tables in the README were measured on 2026-12-24: a chat prompt built from source code
(2.3K, 40K and 100K tokens) with one of two requests, then up to 160 greedy tokens, one server after
the other with pauses. The two requests were run twice at 2.3K and 40K and once at 100K. Prompt
speeds are those of the first request, whose prompt is evaluated whole; at 40K and 100K the second
one reuses the first one's cache. A third request asks for the first 40 lines of the 2.3K-token file back
(thinking off). The llama.cpp figures are from 2026-12-20 with the same prompts (build
`f863e4313`, `llama-server`, all layers on the GPU, with and without `--spec-type draft-mtp`).

v0.5.0 on the same requests, measured on 2026-12-22 (prompt processing; range of generation; the copy
request):

| File | 2.3K context | 40K context | 100K context | Copy |
|---|---|---|---|---|
| `UD-Q8_K_XL` | 4,980 tok/s; 118–134 | 4,620 tok/s; 120–135 | 4,470 tok/s; 104–108 | 263 tok/s |
| `UD-Q4_K_M` | 5,120 tok/s; 158–171 | 4,730 tok/s; 147–166 | 4,560 tok/s; 121–122 | 288 tok/s |
| `UD-IQ2_M` | 5,020 tok/s; 150–179 | 4,740 tok/s; 131–173 | 4,600 tok/s; 108–122 | 293 tok/s |

- **Prompt processing is 1.1–1.2x faster than v0.5.0** at every length, with 31–33 GB less memory.
- **`--precise`** processes prompts at 4,630 and 4,580 tok/s (Q4_K_M, 2.3K / 40K tokens) and 4,550 and
  4,490 (Q8_K_XL), against 2,830 and 3,160 in v0.5.0 (Q4_K_M).
- **Generation** is faster than v0.5.0 with Q8_K_XL, which now reads its 16-bit matrices as 8-bit,
  and at 100K tokens. With Q4_K_M it is up to 10–15% lower than the v0.5.0 figures above at 2.3K and 40K; v0.5.0 run again
  on 2026-12-24 gave 146–159 and 126–170, so most of that is variation between runs and texts.
- **Without drafting** (`qw-test`, 14K tokens of context, 200 greedy tokens):

  | File | Default | `--fast` |
  |---|---|---|
  | `UD-Q8_K_XL` | 96.5 tok/s | 116.4 tok/s |
  | `UD-Q4_K_M` | 104.6 tok/s | 130.2 tok/s |
  | `UD-IQ2_M` | 117.4 tok/s | 130.1 tok/s |

- **Copying** runs at 275–278, 297–303 and 287–288 tok/s on the three files, and at 287–293, 300–306 and
  298–304 with `--fast`; llama.cpp does 118, 148 and 162 with drafting and 69, 83 and 99 without.
- **Short prompts and follow-up turns** (Q4_K_M): fresh prompts of 32, 155 and 495 tokens take
  0.07, 0.09 and 0.13 s. Adding 16 and 141 tokens to a cached 2.6K-token conversation takes
  0.06 and 0.09 s.
- **Going back to an earlier chat** (Q4_K_M, four chats of 2.2K–3K tokens): 65–86 ms including the
  17 new tokens, instead of 0.4–0.5 s.
- **macOS 27 is required in every mode:** all kernels are compiled as Metal 4.1. v0.3.0 is the
  last version that runs on macOS 26.

## 4-bit generation (`--fast`)

Off by default. The output head and the projections, mixers and shared experts that are stored in more than
4 bits are re-encoded as 4-bit rows (a scale and an offset per 32 weights) at load. The experts, which hold most of the
model, keep their own precision, and prompts of more than 64 new tokens are processed as without it.

- **Speed:** 25% (Q4_K_M), 21% (Q8_K_XL) and 11% (IQ2_M) faster without drafting. With drafting the gain varies with
  how many guesses are accepted; with IQ2_M at 100K tokens the two test requests were slower with it.
- **Accuracy:** see the table in the next section. The error in the logits is about twice the
  default's, and the most likely token changes more often.
- `QW_FAST_NO_MIX=1` leaves the mixers as they are.
- Passes of two or more tokens multiply in half precision. That is 3–4% faster with four and eight requests at once and no faster
  with one (six runs each, alternating); by default there was no clear gain, so it is off there. `QW_MV_HALF=0` or `1` sets it.

## 8-bit prompt processing

"How it works" has the mechanics; this is what the default and `--fast` cost in accuracy.

- **What is affected:** the recurrent state and the attention cache that a prompt leaves behind
  are slightly different from the exact ones, and everything generated afterwards starts from
  them. The experts are not affected.
- **How much, against llama.cpp** (Q4_K_M, 2.3K-token prompt, expert choices forced to
  llama.cpp's): logits differ by 5.7% RMS (KL divergence 0.007) by default, 0.6% (0.00006) with
  `--precise` and 10% (0.07) with `--fast`. That is one position of one prompt.
- **How much, over a longer stretch:** 64 teacher-forced steps against v0.5.0's `--precise`. Mean KL
  divergence, and in how many steps the most likely token changed:

  | File, prompt | Default | `--precise` | `--fast` |
  |---|---|---|---|
  | `UD-Q8_K_XL`, 2.3K tokens | 0.027; 1 | 0.006; 2 | 0.060; 5 |
  | `UD-Q4_K_M`, 2.3K tokens | 0.039; 1 | 0.003; 0 | 0.050; 7 |
  | `UD-Q4_K_M`, 14K tokens | 0.001; 0 | 0.001; 0 | 0.005; 1 |
  | `UD-IQ2_M`, 2.3K tokens | 0.006; 0 | 0.001; 1 | 0.024; 2 |

  What remains with `--precise` comes from near-tied expert choices, on which this model's text depends
  more than on anything else.
- **It depends on batch size:** the same tokens can give slightly different logits depending on
  how many arrive together, because small and large batches use different arithmetic.
- **To turn it off** start the server with `--precise`. That also keeps 16-bit matrices in 16 bits
  during generation.

## Several conversations

The engine has up to eight slots on the GPU, each with its own conversation: context cache, delta-net state and
snapshots (six slots on Macs with 64 GB of memory, four below that; `-np N` sets it, 1 to 12). Requests
beyond that wait in a first-come, first-served queue; one whose client goes away leaves it. One thread runs the engine.

- **Generating together.** With one request running, generation works as described above, with drafting. With two or more, each
  pass evaluates one token of every running answer, without drafting. The weights of the dense matrices are
  read once per pass for all of them, which is where the gain comes from.
- **How many.** `-np auto`, the default, goes by the Mac's memory as above. More than 8 is possible but was not faster: with UD-Q4_K_M, twelve
  requests generated at 337 tok/s in total and eight at 376 in the same session (one run each). With `-np 1` requests are answered one after the
  other, each to its end, with drafting.
- **Prompts** are processed one at a time, ahead of generation. Running answers pause meanwhile, and several waiting prompts
  are processed one after the other before they go on.
- **Choosing a slot.** A request that continues an idle conversation uses its slot as it is. Otherwise it gets an empty slot, or
  the slot of an idle conversation, which is then set aside in ordinary memory: first of those whose last answer ended normally, then the
  least recently used. At most eight are set aside, within 24 GB on Macs with 128 GB of memory, 12 GB with 96 GB,
  6 GB with 64 GB and 2 GB below that. Conversations in the slots do not count towards this limit: one takes about 1.9 GB at 63K tokens.
- **Expiry.** A conversation is dropped after some time without use, in a slot or set aside, the latest one included: 2 minutes when its last
  answer ended normally (`QW_STASH_STOP_TTL_S`, in seconds), so that finished subagents free their memory soon, and 5 minutes when it ended in a tool
  call or at the token limit (`QW_STASH_TTL_S`). 0 turns either off. The server cannot tell a subagent from a chat
  waiting for its user: a 42K-token chat continued after more than 2 minutes takes 7 s to evaluate again.
- **Shared beginnings.** A request that branches off a cached conversation gets a copy of the shared part, and the original stays
  as it is. When a new prompt shares at least 512 tokens with a cached or waiting one beyond the last snapshot, a
  snapshot is made where they part, so the requests after it can start there.
- **Status line.** While it is working, the server prints speeds, running requests and memory use every 3 seconds;
  `QW_STATS_INTERVAL_S` changes that, 0 turns it off.

Measured on 2026-12-26. Distinct 2K-token prompts sent at once, 300 greedy tokens each, all answers added up; the
ranges are over 2–6 runs. "Generation" leaves out the time the prompts took:

| | 1 request | 2 requests | 4 requests | 8 requests |
|---|---|---|---|---|
| UD-Q4_K_M, generation | 150–160 tok/s | 185–189 | 257–292 | 336–355 |
| UD-Q4_K_M, with prompts | 126–135 tok/s | 151–154 | 193–217 | 232–245 |
| v0.7.0 (one after the other), with prompts | 132–135 tok/s | 137–138 | 130–136 | 131–134 |
| UD-Q4_K_M `--fast`, generation | 181–197 tok/s | | 312–321 | 369–382 |
| UD-IQ2_M, generation | 163–176 tok/s | | 278–299 | 331–362 |
| UD-Q8_K_XL, generation | 141–147 tok/s | | 235–239 | 296–301 |

Against llama.cpp (`llama-server -np 8 -c 65536 -fa on`, build of 2026-12-19), the same requests streamed to both. This counts the tokens that arrive
while all requests are generating; the last column is all answers divided by the time for the whole set, prompts included. Two runs each:

| File | Server | 1 request | 8 requests | 8 requests, with prompts |
|---|---|---|---|---|
| UD-Q8_K_XL | default | 143–146 tok/s | 306–307 | 216–217 |
| | `--fast` | 168–179 tok/s | 323–325 | 225–226 |
| | llama.cpp | 70 tok/s | 216 | 116–117 |
| | llama.cpp, `draft-mtp` | 76–84 tok/s | 161–168 | 91–94 |
| UD-Q4_K_M | default | 154–159 tok/s | 340 | 231–233 |
| | `--fast` | 178–190 tok/s | 356 | 240–241 |
| | llama.cpp | 89 tok/s | 295–324 | 136–148 |
| | llama.cpp, `draft-mtp` | 105–106 tok/s | 182–183 | 101–104 |
| UD-IQ2_M | default | 169–172 tok/s | 342–346 | 233–235 |
| | `--fast` | 181–186 tok/s | 354–361 | 240–242 |
| | llama.cpp | 100 tok/s | 319–320 | 146–148 |
| | llama.cpp, `draft-mtp` | 106–120 tok/s | 186–189 | 104–105 |

With `draft-mtp` and four requests llama.cpp varied widely (102–144, 127–221 and 133–205 tok/s).

With UD-Q4_K_M:

| | Result |
|---|---|
| Eight 300-token answers generated together | same tokens and probabilities as each alone, and as v0.7.0 |
| 2,200-token answer with three short requests during it | same text as alone; 151 instead of 157 tok/s |
| Those short requests, from sending to complete answer | 0.4–0.5 s (v0.7.0: 4–5 s) |
| Pause of a running answer while a 42K-token prompt is processed | 8 s |
| Four subagents at once with 12K tokens in common, first turn | 12,554, 4,371, 470 and 506 tokens evaluated |
| Their second turn | 86–294 tokens evaluated, 0.1 s each |
| Return to a 60K-token conversation after an unrelated request | 0.1 s (12 s to evaluate it) |
| Edit in the middle of a 42K-token conversation whose answer had finished | all of it evaluated again, 7.5 s (v0.7.0: 21,555 tokens, 4.1 s) |
| Memory with four 60K-token conversations | 29 GB at start, 37 GB with all four, 30 GB once they have expired |

## Limitations in detail

- One model architecture; answers are generated together, prompts are processed one at a time. Text and images only: video and audio parts
  return 400.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Large settings of `--image-max-tokens` are slow to encode (5 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- The recurrent layers of this model
  cannot be rewound, so an edit deep inside a long conversation re-processes from the nearest
  earlier snapshot (at most 8 per conversation). After an answer that ended normally few are left, so such an edit often re-processes everything.
- **Output is close to llama.cpp's but not the same text.** Each layer picks 8 of 256 experts per
  token, and many of those choices are near-ties that rounding differences flip. With the
  choices forced to llama.cpp's, logits agree to 0.4–2% (16-bit experts); left free they differ
  by 10–26% RMS and greedy continuations part ways after 13–115 tokens. llama.cpp's own CPU and
  Metal back ends differ from each other by more than that. The default
  [8-bit prompt processing](#8-bit-prompt-processing) adds to this.
- Not done: an 8-bit attention cache.

## What sets the speed

Profile of one generation pass, Q4_K_M at 100K tokens, taken on an earlier version (profiling forces a GPU sync per stage, so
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
  multiplies in v0.3.0. 8-bit multiplies and the matrix-multiply attention took a
  2.3K-token prompt from 2,500 to 4,400 tok/s in v0.4.0.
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
  These figures are from v0.3.0, which did everything in 16 bits.
- **Each mode** (Q4_K_M, 2,273-token prompt), against llama.cpp:

  | Mode | Logits, expert choices forced | Logits, left free | KL, left free | Same greedy tokens |
  |---|---|---|---|---|
  | `--precise` | 0.6% RMS (KL 0.00006) | 18% RMS | 0.031 | 20 of 48 |
  | default | 5.7% RMS (KL 0.007) | 39% RMS | 0.25 | 20 of 48 |
  | `--fast` | 10% RMS (KL 0.07) | 40% RMS | 0.44 | 12 of 48 |

  With `--fast` and the last 40 or 60 tokens of the prompt sent as a batch of their own: 10%.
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
- **Drafting** (Q4_K_M, 128 teacher-forced steps after 2.3K tokens): by default and with `--precise`, logits are bit-identical to
  v0.7.0's (by default also to v0.7.0's without drafting). With `--fast`, against the same without drafting: mean KL 0.005, at most 0.43, and the most likely token
  changed in 2 of 128 steps; bit-identical with `QW_MV_HALF=0`. Against `--precise`, `--fast` is at a mean KL of 0.041 with half precision and 0.038 without.
- **Generating together** (Q4_K_M): eight requests at once gave the same 300 tokens and token probabilities each as alone.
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
