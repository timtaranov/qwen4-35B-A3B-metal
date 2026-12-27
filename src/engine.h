// Public interface of the Qwen4-35B-A3B inference engine (Metal, Apple M5 Max).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qw {

class GGUF;

struct EngineOptions {
    int max_ctx = 262144;      // hard limit on context length (tokens)
    int batch = 4096;          // prompt-processing batch size (tokens per GPU pass)
    int draft = 3;             // generation: tokens drafted by the model's MTP head per pass (0..3)
    int parallel = 0;          // requests answered together, 1..kMaxParallel (0 = by the memory of the Mac)
    static constexpr int kMaxParallel = 12;
    std::string mtp_model;     // optional GGUF holding the draft (MTP) block, for models that have none or to replace theirs
    std::string engram;        // optional GGUF holding the n-gram embedding table (per_layer_token_embd), used instead
                               // of the one that comes with the model (its second file)
    int keep_wired_s = 1800;   // keep GPU memory wired this long after the last request (0 = never unwire)
    int keep_warm_s = 600;     // keep the GPU out of its idle power state this long after the last request
                               // (a ~20 us workload every 100 ms; 0 = off)
    bool precise = false;      // exact weights everywhere: FP16 prefill (no INT8) and original GGUF decode weights
    bool fast = false;         // decode dense non-expert matrices & output head in 4-bit (faster decode, not exact)
    bool verbose = false;
};

struct EngineTimings {
    double prompt_ms = 0;      // wall time spent in the last set_prompt()
    int prompt_tokens = 0;     // tokens actually evaluated by the last set_prompt()
    int prompt_cached = 0;     // tokens reused from the cache by the last set_prompt()
};

struct EngineMemoryStats {
    size_t gpu_bytes = 0;        // Metal currentAllocatedSize
    size_t process_bytes = 0;    // macOS task phys_footprint (GPU + CPU physical RAM)
    size_t total_ram_bytes = 0;  // total system unified memory
    size_t avail_ram_bytes = 0;  // free + reclaimable system memory
    size_t model_bytes = 0;      // GPU weights
    size_t kv_bytes = 0;         // GPU KV + recurrent GDN/hist state across allocated slots
    size_t ckpt_bytes = 0;       // CPU DeltaNet checkpoints across allocated slots
    size_t stash_bytes = 0;      // CPU stashed sessions (KV + checkpoints)
    size_t working_bytes = 0;    // GPU scratch/activation buffers
    int active_slots = 0;        // slots currently in use
    int alloc_slots = 0;         // slots with GPU buffers allocated
    int stash_count = 0;         // sessions currently in CPU stash
    int total_ctx_tokens = 0;    // sum of tokens across allocated slots
};

// The engine holds exactly one sequence.  It is NOT thread-safe: callers serialize access.
class Engine {
public:
    static std::unique_ptr<Engine> create(const GGUF & gguf, const EngineOptions & opt);   // throws std::runtime_error
    virtual ~Engine() = default;

    virtual int n_vocab() const = 0;   // number of logits (unpadded vocabulary)
    virtual int max_ctx() const = 0;
    virtual int n_embd() const = 0;    // width of an input embedding

    // Image input.  A prompt may contain image tokens: image_token(image, row) stands for row `row` of the image
    // embedding (see vision.h) that was registered with set_image().  The prompt cache compares these ids like any
    // other token, so an id must never be reused for different content.  Rows of an image must appear in order;
    // they get the model's 2-D rotary positions (all rows share one time step, and the image advances the
    // position counter by max(nx, ny)).
    static const int kMaxImages = 262144, kMaxImageRows = 8192;
    static int32_t image_token(int image, int row) { return -1 - (image * kMaxImageRows + row); }
    static bool is_image_token(int32_t t) { return t < 0; }
    virtual void set_image(int image, int nx, int ny, std::vector<float> rows) = 0;   // nx * ny rows of n_embd() floats
    virtual void drop_image(int image) = 0;                  // tokens of the image must not be evaluated after this

    // Make the model state correspond to exactly `tokens` (must be non-empty), reusing the longest
    // prefix shared with the current state.  `progress(done, total)` is called between batches with
    // the number of tokens evaluated so far; returning false aborts (the state stays valid, shorter).
    // Returns false if aborted.  On success logits() is the distribution of the next token.
    virtual bool set_prompt(const std::vector<int32_t> & tokens,
                            const std::function<bool(int done, int total)> & progress = nullptr) = 0;

    // Optional hint before set_prompt(): pin a shared-prefix checkpoint at `pos` tokens (e.g. when
    // multiple queued requests share a system prompt on Turn 1).  Consumed by the next set_prompt().
    virtual void set_prompt_split_hint(int /*pos*/) {}

    // Append one token to the sequence and evaluate it; logits() then predicts the following token.
    virtual void append(int32_t token) = 0;

    // Hint whether the current sequence ended cleanly (finish=stop) vs expects an imminent next turn
    // (finish=tool_calls / length), used for stash eviction priority and tiered idle TTL.
    virtual void mark_finish(bool /*stop*/) {}

    // Reclaim any stashed sessions (and idle secondary GPU slots) that have exceeded their idle TTL.
    virtual void expire_stash() {}

    // Multi-slot continuous batched decode (default: single-slot fallback for mock engines).
    virtual int max_slots() const { return 1; }
    virtual int acquire_slot(const std::vector<int32_t> & /*tokens*/) { return 0; }
    virtual void select_slot(int /*slot*/) {}
    virtual void settle_slot(int /*slot*/) {}
    virtual void release_slot(int /*slot*/, bool finished_stop) { mark_finish(finished_stop); }
    virtual void step_batch(const int * slots, const int32_t * tokens, int n) {
        for (int i = 0; i < n; ++i) {
            select_slot(slots[i]);
            append(tokens[i]);
        }
    }
    virtual const float * batch_logits(int /*batch_idx*/) { return logits(); }

    // n_vocab() floats, valid until the next set_prompt()/append()/reset().
    virtual const float * logits() = 0;

    virtual int n_ctx_used() const = 0;       // tokens currently in the sequence
    virtual const std::vector<int32_t> & tokens() const = 0;
    virtual void reset() = 0;
    virtual EngineTimings timings() const = 0;
    virtual EngineMemoryStats memory_stats() const { return {}; }
    virtual int slot_ctx_used(int /*slot*/) const { return n_ctx_used(); }
};

}  // namespace qw
