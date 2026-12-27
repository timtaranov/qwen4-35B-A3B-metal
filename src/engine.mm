// Qwen4-35B-A3B inference engine for Apple silicon (Metal).
//
// Architecture (GGUF arch "qwen4exp"): 40 blocks on a residual of 4 parallel streams ("hyper-connections").
// Before each sub-block a low-rank mixer reads all streams and produces its 2048-wide input; the output is
// added back to every stream with a per-stream weight.  Every 4th block is attention (16 heads, 2 KV heads,
// sigmoid output gate) over a selection of earlier positions: an indexer scores blocks of 4 positions and
// the query attends to the best 512 blocks plus the incomplete tail block.  The other blocks are gated
// delta-net layers.  The feed-forward part is 8 of 256 experts plus a shared expert.  One layer adds n-gram
// hash embeddings (PLE) to the residual.  One extra block drafts next tokens (MTP).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Accelerate/Accelerate.h>

#include "engine.h"
#include "gguf.h"
#include "weights.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "kernels_metal.h"   // generated: kernels_metal_src[] / kernels_metal_src_len

namespace qw {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- argument structs (must match kernels.metal) -------------------------------------------------
struct XArgs { uint32_t rows, K, dstRow0, blk, blkStride, pad0, pad1, pad2; };
struct GemmArgs { uint32_t N, M, K, ldb, ldc, pad0, pad1, pad2; };
struct GemmSArgs { uint32_t N, M, K, ldb, ldc, k0, ks, acc; };
struct GatesArgs { uint32_t N, ldp, col, slot0, mask, pad0, pad1, pad2; };
struct GPrepArgs { uint32_t N; int32_t pos0; uint32_t ldp, slot0, mask; float eps; uint32_t pad0, pad1; };
struct HistArgs { uint32_t N, pos0, ldp, n0; };
struct GdnArgs { uint32_t nSteps, slot0, mask, storeAfter, outFrom, ldo; float scale; uint32_t snapAfter; };
struct GdnChunkArgs { uint32_t nChunks, ldo; float scale; uint32_t pad; };
struct GPostArgs { uint32_t N, ldp, zcol, ldo; float eps; uint32_t pad0, pad1, pad2; };
struct APrepArgs { uint32_t N, pos0, ldp, u0; float qscale, eps; uint32_t pad0, pad1; };
struct MvArgs { uint32_t K, ldx, ldy, pad; };
struct HcNormArgs { uint32_t N; float eps; uint32_t hasAdd, ldi, injCol, wantOut, pad1, pad2; };
struct HcLoArgs { uint32_t N, ldi, asFloat, pad1; };
struct HcMixArgs { uint32_t N, ldo, pad0, pad1; };
struct ASelArgs { uint32_t N, pos0, ldp, nDense, ldo, pad0, pad1, pad2; };
struct IdxArgs { uint32_t N, pos0, ldp; float eps; };
struct PoolArgs { uint32_t b0, nb; float eps; uint32_t pad; };
struct ScoreArgs { uint32_t n0, nTok, nPool, ldS; float scale; uint32_t pad0, pad1, pad2; };
struct RouterArgs { uint32_t N, rows, pad0, pad1; };
struct GatherArgs { uint32_t n, K, pad0, pad1; };
struct GemmEArgs { uint32_t M, K, ldb, ldc; };
struct ActArgs { uint32_t N, F, pad0, pad1; };
struct MergeArgs { uint32_t N, pad0, pad1, pad2; };
struct PleArgs { uint32_t N, pos0; float eps; uint32_t pad; };
struct PleHistArgs { uint32_t N, pos0, n0, pad; };
struct DMixArgs { uint32_t ldlo, ldo, pad0, pad1; };
struct RankArgs { uint32_t pos0, n0, ldS, pad; };
struct MtpInArgs { uint32_t N; float eps; uint32_t shift, pad; };
struct DAttnArgs { uint32_t N, pos0, nDense, ldp, ldo, ldS, pad0, pad1; };
struct MvXArgs { uint32_t K, ldx, ldy, rowsPer; };
struct RankFArgs { uint32_t pos0, n0, ldS, c, ldC, pad0, pad1, pad2; };
struct MvCArgs { uint32_t K, ldx, ldy, rowsPer; };
struct ExpDnArgs { uint32_t ldo, pad0, pad1, pad2; };
struct ArgProbArgs { uint32_t vocab, nch, pad0, pad1; };
struct PrefillRouteArgs { uint32_t N, step, gx0, gx1, gx2, gx3, pad0, pad1; };

struct B {
    id<MTLBuffer> buf;
    size_t off = 0;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

const int HSLOTS = 32;     // position ring slots (kernels.metal)
const int PSLOTS = 32;     // slots of the n-gram embedding ring (kernels.metal)
const int BMAX = 12;       // max tokens per generation pass (kernels.metal)
const int TILE = 64;       // GEMM tile (kernels.metal)

// ---- model description -----------------------------------------------------------------------------
struct HParams {
    int D = 0, HC = 0, LR = 0, NH = 0, NKV = 0, DH = 0, GKH = 0, GVH = 0, DS = 0, NCONV = 0;
    int NE = 0, NU = 0, FE = 0, FS = 0, IH = 0, ID = 0, KP = 0, TOPP = 0;
    int nLayers = 0, vocab = 0, ropeDims = 0;
    float eps = 1e-6f, ropeBase = 10000.0f;
    int ropeSec[3] = {11, 11, 10};   // rotary pairs that turn with the time / height / width position
    // n-gram hash embeddings
    int pleLayer = -1, pleGram = 0, plePer = 0, pleHeads = 0, pleDim = 0, pleKern = 0;
    int64_t pleEos = 0, pleImage = 0;   // pleImage: the token the hash embeddings see at an image row
    std::vector<uint64_t> pleMul, pleOff, pleVoc;
};

// A matrix: rows of K weights in one buffer, as runs of rows ("segments") that share a row format.
struct Seg {
    int fmt = F_H;
    uint32_t rows = 0, row0 = 0;     // row0: first row of the segment in the matrix
    size_t off = 0;                  // byte offset in the buffer
};
struct Mat {
    id<MTLBuffer> buf;
    std::vector<Seg> segs;
    uint32_t rows = 0, K = 0;
    id<MTLBuffer> f16;               // the whole matrix as FP16 rows, kept for prompt processing (nil: expanded per batch)
    id<MTLBuffer> i8, i8Sc;          // persistent Hadamard-INT8 copy for fast prefill (when persistExpI8)
    std::shared_ptr<Mat> exact;      // original matrix as loaded, kept for batches when decode uses re-encoded weights
    bool direct() const { return segs.size() == 1 && segs[0].fmt == F_H; }   // usable as an FP16 matrix as it is
};

struct LayerW {
    bool attn = false;
    int gi = -1;                     // index among delta-net layers
    int ai = -1;                     // index among attention layers (KV cache)
    Mat DIa, UPa, DIf, UPf;          // mixers before the token mixer / the experts: [down | inject] x W, up x LR
    Mat IN;                          // delta-net: [q|k|v | z | beta | alpha] x D; attention: [q/gate | k | v] x D
    Mat OUT;                         // output projection
    Mat IQK;                         // attention: indexer [q (IH x ID) | k (ID)] x D
    Mat EG, EU, EDN;                 // experts: gate / up [NE x FE] x D, down [NE x D] x FE
    id<MTLBuffer> guI8, guSc, dnI8, dnSc;   // persistent Hadamard-INT8 experts for fast prefill (only with QW_PERSIST_EXP_I8=1)
    Mat SGU, SDN;                    // shared expert: [gate | up] x D, down x FS
    Mat PK, PV;                      // PLE layer: key [W] x D, value [D] x D
    id<MTLBuffer> router;            // fp16 [NE + 1][D]: expert router rows, then the shared expert's gate row
    id<MTLBuffer> small;             // f32 parameters, element offsets below
    size_t oNa = 0, oNf = 0, oConv = 0, oDt = 0, oA = 0, oSN = 0, oQN = 0, oKN = 0, oIQN = 0, oIKN = 0;
    size_t oPk = 0, oPq = 0, oPc = 0, oPw = 0;
    // draft (MTP) block only
    Mat EH, hDI, hUP;                // [e | h] -> stream, and the mixer of its head
    size_t oEN = 0, oHN = 0, oHeadN = 0;
};

}  // namespace

// ====================================================================================================
class EngineImpl final : public Engine {
public:
    EngineImpl(const GGUF & gguf, const EngineOptions & opt);
    ~EngineImpl() override;

    int n_vocab() const override { return hp.vocab; }
    int max_ctx() const override { return opt.max_ctx; }
    int n_embd() const override { return hp.D; }
    void set_image(int image, int nx, int ny, std::vector<float> rows) override;
    void drop_image(int image) override;
    bool set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) override;
    void set_prompt_split_hint(int pos) override { promptSplitHint = pos; }
    void append(int32_t token) override;
    void mark_finish(bool stop) override { activeFinishedStop = stop; }
    void expire_stash() override;
    int max_slots() const override { return maxBatchSlots; }
    int acquire_slot(const std::vector<int32_t> & tokens) override;
    void select_slot(int slot) override;
    void settle_slot(int slot) override;
    void release_slot(int slot, bool finished_stop) override;
    void step_batch(const int * slots, const int32_t * tokens, int n) override;
    const float * batch_logits(int batch_idx) override { return (const float *) bLogits.contents + (size_t) batch_idx * hp.vocab; }
    const float * logits() override { return (const float *) bLogits.contents + (size_t) curRow * hp.vocab; }
    int n_ctx_used() const override { return (int) seq.size(); }
    const std::vector<int32_t> & tokens() const override { return seq; }
    void reset() override;
    EngineTimings timings() const override { return tm; }
    EngineMemoryStats memory_stats() const override;
    int slot_ctx_used(int slot) const override;

private:
    // ---- setup
    void load_hparams(const GGUF & g);
    void build_library();
    void load_weights(const GGUF & g);
    void alloc_state();
    id<MTLBuffer> new_buf(size_t bytes, bool touch = false) __attribute__((ns_returns_retained));
    id<MTLComputePipelineState> pipe(const char * name, int fcB = -1, int fcMode = 0, int fcFmt = 0);
    Mat load_mat(const std::vector<const GGTensor *> & ts, uint32_t K);
    Mat load_up_interleaved(const GGTensor * t, uint32_t K);
    std::vector<bool> recurrent;
    bool hasMtp = false;
    bool fastExpI8 = true;
    bool persistExpI8 = false;
    bool fusedMoeQ = true;
    bool ngOn = true;
    std::vector<int32_t> routeEx;
    std::map<int, std::vector<float>> routeRef;   // QW_ROUTE: expert choices of a reference dump, per layer
    int fwdPos0 = 0;                              // sequence index of the first token of the pass in progress

    // ---- dispatch helpers
    void begin();
    void flush(bool wait);
    template <typename T>
    void enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T>
    void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t threads);
    template <typename T>
    void groups_indirect(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLBuffer> indir, size_t indirOff, size_t threads);
    template <typename T>
    void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    void gemm_i8(B bBQ, B bBS, const Mat & A, B bC, uint32_t N, uint32_t ldb, uint32_t ldc);
    void gemm_i8_h(B bBQ, B bBS, const Mat & A, B bC, uint32_t N, uint32_t ldb, uint32_t ldc);
    int directMax = 384;                // batches up to this size use the experts without converting them to FP16
    int wideK = 2048;                   // generation mat-vec: rows at least this long use the one-unit-per-thread kernel
    int rankMax = 2048;                 // generation: with this many blocks or more, rank only the candidates
    int denseI8Min = 65;                // batches from this size on use the 8-bit copies of the dense matrices
    int coalMin = 10;                   // generation: coalesce expert reads only on large verbatim bursts (QW_COAL_MIN)
    int gcol = 8;                       // delta-net state columns per SIMD group (kernels.metal GCOL)
    int mvr = 2;                        // weight rows per SIMD group of the generation mat-vec (kernels.metal MVR)
    int fcB = -1, fcMode = 0, fcFmt = 0;   // function constants for the next dispatch
    const char * tag = "";              // stage of the pass, for QW_SKIP=stage/kernel (timing experiments: skips those dispatches)
    const char * skipKey = nullptr;
    bool skipped(const char * name) {
        if (!skipKey || !dec) return false;
        char k[96];
        snprintf(k, sizeof k, "%s/%s", tag, name);
        return strcmp(k, skipKey) == 0;
    }
    // Dispatches go to a concurrent encoder with a barrier before every one; par() drops the barrier before
    // the next one, which must then not touch what the dispatches since the last barrier write (nor write what they read).
    bool encConc = false, noBarrier = false;
    bool concOn = true;                 // QW_SERIAL=1: serial encoders
    int commitEvery = 4;                // generation: layers per command buffer, so that the GPU starts while the rest is encoded
    void par() { noBarrier = true; }
    void fc(int b, int mode = 0, int fmt = 0) { fcB = b; fcMode = mode; fcFmt = fmt; }

    // ---- forward
    void ensure_kv(int upto);
    void embed_rows(const int32_t * toks, int n, float * dst);
    void ple_rows(const int32_t * toks, int n, int pos0, float * dst);
    int32_t tok_at(const int32_t * toks, int pos0, int p) const { return p >= pos0 ? toks[p - pos0] : p >= 0 ? seq[p] : -1; }
    void fill_rope(const int32_t * toks, int pos0, int n);
    // images and rotary positions
    struct Image { int nx = 0, ny = 0; std::shared_ptr<const std::vector<float>> rows; };
    std::mutex imgMu;
    std::map<int, Image> images;
    struct RPos { int32_t t, h, w, after; };   // rotary position of a token; `after`: the counter once its item is complete
    std::vector<RPos> spos;                    // one per token of seq
    void positions(const int32_t * toks, int n, int idx0, RPos * out);
    void seq_push(const int32_t * toks, int n);
    void expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t rFrom = 0, uint32_t rCount = 0, uint32_t dstRow0 = 0,
                uint32_t blk = 0, uint32_t blkStride = 0);
    void expand_had_i8(const Mat & M, id<MTLBuffer> dstQ, id<MTLBuffer> dstS, uint32_t rFrom = 0, uint32_t rCount = 0, uint32_t dstRow0 = 0,
                       uint32_t blk = 0, uint32_t blkStride = 0);
    B fp32(const Mat & M);
    bool mixF32 = false;                // QW_MIX32=1: stream mixers in f32 (made no measurable difference)
    B fp16(const Mat & M);              // the matrix as FP16 rows: itself, or expanded into the layer scratch
    void mixer(const Mat & DI, const Mat & UP, B gamma, int N);
    bool dec = false;                   // the pass in progress is a generation pass (mat-vec kernels, position rings)
    int gdnPos = 0;                     // the delta-net states are those after this many tokens
    int passR = 0, passTrue = 0;        // generation pass: replayed steps, certain tokens
    void combine(int N);
    void ple(const LayerW & L, const int32_t * toks, int N, int pos0);
    void gdn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B CQ, B GB, uint32_t slot0, uint32_t mask);
    void attention(const LayerW & L, int N, int pos0, int il, bool kvOnly = false);
    void experts(const LayerW & L, int N, int il);
    void forward(const int32_t * toks, int N, int pos0, bool wantLogits, bool decode, int nTrue, int snapN = 0);
    int snapAt = 0;                     // batch: copy the delta-net states after this many tokens to bSnap (0 = no)
    void layer(const LayerW & L, int il, const int32_t * toks, int N, int pos0);
    int32_t mtp_run(const float * h, const int32_t * toks, int n, int pos0, bool full);
    int32_t mtp_catch_up(const int32_t * next, bool full);
    void settle();
    // Prompt cache: the delta-net states cannot be rewound, so snapshots of the recurrent state are kept
    // (the attention caches are indexed by position and stay valid below any position).
    struct Checkpoint {
        int pos = 0;
        bool promptEnd = false;
        bool pinned = false;         // shared prefix boundary: preserve across turns and stashes
        std::vector<float> S, hist, ple, h, logits;
    };
    std::vector<Checkpoint> ckpts;
    // Multi-slot LRU stashed sessions: protects active coding/chat conversations' KV cache & checkpoints
    // when auxiliary requests or parallel subagents interleave, with finish=stop priority eviction & TTL.
    struct SavedSession {
        int nTok = 0;
        size_t bytes = 0;
        bool finishedStop = false;   // true when session ended with finish=stop (evict first, own TTL)
        double lastUsed = 0.0;       // monotonic timestamp when stashed / last touched
        std::vector<int32_t> seq;
        std::vector<RPos> spos;
        std::vector<Checkpoint> ckpts;
        std::vector<std::vector<uint8_t>> kvK, kvV, kvI, kvP;
        void clear() { nTok = 0; bytes = 0; finishedStop = false; lastUsed = 0.0; seq.clear(); spos.clear(); ckpts.clear(); kvK.clear(); kvV.clear(); kvI.clear(); kvP.clear(); }
    };
    std::vector<SavedSession> stashes;
    size_t stashMaxSlots = 8;
    size_t stashMaxBytes = 2ull << 30;
    double stashTtlS = 300.0;        // idle TTL for unfinished / tool_calls stashed sessions (5 min; 0 = none)
    double stashStopTtlS = 120.0;    // the same for completed (finish=stop) ones, so finished subagents go sooner (2 min; 0 = none)
    bool activeFinishedStop = false; // set by mark_finish() at end of request
    // Context 3-gram index with multi-position recency ring for zero-draft-cost verbatim coding bursts
    struct NgSlot { int pos[8]; int n = 0; };
    // Multi-slot GPU pool for continuous batched decode (Slot 0 is always resident; Slots 1..N-1 allocate lazily).
    struct Slot {
        bool allocated = false;
        bool inUse = false;
        bool finishedStop = false;
        double lastUsed = 0.0;
        id<MTLBuffer> bS, bHist, bPleHist;
        int kvCap = 0;
        std::vector<id<MTLBuffer>> kvK, kvV, kvI, kvP;
        std::vector<int32_t> seq;
        std::vector<RPos> spos;
        std::vector<Checkpoint> ckpts;
        std::unordered_map<uint64_t, NgSlot> ngLast;
        int ngIndexed = 0;
        int gdnPos = 0, mtpPos = 0, passPos = 0, passN = 0, curRow = 0;
        bool passLookup = false;
        int32_t passTok[BMAX] = {};
        float passProb[BMAX] = {};
        std::vector<float> hTail;
    };
    std::vector<Slot> batchSlots;
    int maxBatchSlots = 8;
    int activeSlot = 0;
    int promptSplitHint = 0;
    void save_active_to_slot(int s);
    void load_active_from_slot(int s);
    void alloc_slot_buffers(int s);
    void free_slot_buffers(int s);
    void ensure_kv_slot(Slot & sl, int upto);
    bool fork_from_slot(const Slot & src, int maxPos, int targetLen, bool needLogits = false);
    void ple_row_slot(const Slot & sl, int32_t tok, int pos, float * dst);
    void forward_batch(const int * sids, const int32_t * toks, int Bn);
    void reset_active();
    bool stash_insert(SavedSession && s);
    bool stash_active();
    void restore_session(SavedSession s, int targetLen = 0);
    bool fork_from_stash(const SavedSession & s, int maxPos, int targetLen, bool needLogits = false);
    int ckptStride = 8192, ckptMax = 16;
    void save_checkpoint(bool promptEnd, bool pinned = false, bool saveLogits = false);
    void make_checkpoint(int pos, const float * S, const float * h, const float * lg, bool promptEnd = false, bool pinned = false);
    bool restore_checkpoint(int maxPos, bool needLogits = false);
    id<MTLBuffer> bR;                   // the residual the layer code works on (trunk: bRes, draft block: bMRes)
    // sequence state of the last pass: rows passPos .. passPos + passN - 1 were evaluated, row curRow is the
    // last one that is part of the sequence; the rows after it are unverified drafts
    int passPos = 0, passN = 0, curRow = 0;
    bool passLookup = false;         // the rows of the last pass came from the context lookup, not the draft block
    int32_t passTok[BMAX] = {};
    float passProb[BMAX] = {};
    std::vector<float> hTail;           // residual streams after the rows of the last pass [BMAX][W]
    int mtpPos = 0;                     // the draft block's cache holds the true inputs of positions < mtpPos
    float draftMin = 0.5f, draftProb = 0;
    // How often the k-th draft of a pass is accepted, relative to what the draft head's probabilities
    // promised (the product of the probabilities of the drafts before it); learned while generating.
    double drPred[BMAX] = {}, drAcc[BMAX] = {};
    double drPredIn[BMAX] = {};                    // same, for the drafts that went into a pass (their own probability included)
    double emaMtpMs = 1.2;                         // time to compute one further draft
    float draft_odds_in(int k) const { return (float) ((drAcc[k] + 4.0) / (drPredIn[k] + 4.0)); }
    // Cost model for drafting: a further draft costs draftCostMs (its own evaluation plus a row in the pass)
    // and is worth it when its chance of being accepted exceeds that cost times the current rate of tokens
    // per millisecond.
    double draftCostMs = 2.5, emaPassMs = 12.0, emaYield = 1.5, lastPassMs = 0;
    double emaRows[BMAX + 1] = {};                 // time of a pass with this many rows, drafting included
    int nRows[BMAX + 1] = {};
    // Context 3-gram index with multi-position recency ring for zero-draft-cost verbatim coding bursts
    std::unordered_map<uint64_t, NgSlot> ngLast;
    int ngIndexed = 0;
    void ng_sync();
    int ng_draft(int32_t token, int32_t * out, int maxn);
    float draft_odds(int k) const { return (float) ((drAcc[k] + 4.0) / (drPred[k] + 4.0)); }
    bool statOn = false;
    std::vector<float> draftTmp;
    Mat headDraft;
    void mv(int Bn, int mode, const Mat & Wm, B x, uint32_t ldx, B y, uint32_t ldy, B aux, uint32_t rFrom = 0, uint32_t rCount = 0);
    void mv(int Bn, int mode, const Mat & Wm, B x, uint32_t ldx, B y, uint32_t ldy) { mv(Bn, mode, Wm, x, ldx, y, ldy, B(bDummy)); }

    // optional stage profiler (QW_PROF=1): forces a GPU sync after each stage
    bool profOn = false;
    double profT = 0;
    std::map<std::string, double> profAcc;
    void prof(const char * label) {
        if (!profOn) return;
        flush(true);
        const double t = now_s();
        profAcc[label] += t - profT;
        profT = t;
    }
    void prof_report(const char * what, int n);

    // optional dump of intermediate values (QW_DUMP=file), in the record format of ref/tools/ref_dump.cpp
    FILE * dumpF = nullptr;
    void dump(const char * name, int il, B b, size_t rowElems, size_t ld, int N, bool half);

    // Residency set: without it macOS un-wires idle GPU buffers within a second or two and the next
    // large batch pays hundreds of milliseconds to map the weights again.
    id<MTLResidencySet> rset;
    std::mutex rsetMu;
    bool rsetDirty = false;
    std::thread heartbeat;
    std::atomic<bool> hbStop{false};
    std::atomic<double> lastUse{0};
    void rset_commit();
    void drop_buf(id<MTLBuffer> b);
    void touch_use() { lastUse.store(now_s()); }

    EngineOptions opt;
    HParams hp;
    EngineTimings tm;
    const GGTensor * tokEmbd = nullptr;
    const GGTensor * pleEmbd = nullptr;
    std::unique_ptr<GGUF> mtpFile;        // --mtp-model
    std::unique_ptr<GGUF> shard2;         // second file of a split model
    size_t fmtBytes[F_COUNT] = {};
    size_t weightGpuBytes = 0;
    long statPasses = 0, statDrafted = 0, statAccepted = 0;
    long statDr[BMAX] = {}, statAc[BMAX] = {};

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    std::vector<id<MTLCommandBuffer>> inflight;     // committed, not yet checked for errors
    id<MTLCommandBuffer> commit();
    void wait_for(id<MTLCommandBuffer> c);
    id<MTLComputeCommandEncoder> enc;

    // dimensions
    uint32_t D = 0, W = 0, LR = 0, LIW = 0, DQ = 0, DKV = 0, GQK = 0, GV = 0, GC = 0, GIN = 0, AIN = 0, IQW = 0;
    int nGdn = 0, nAttn = 0;

    // weights
    std::vector<LayerW> layers;
    Mat head, hDI, hUP;              // output head and the final mixer
    id<MTLBuffer> bHeadNorm;
    id<MTLBuffer> bWf;               // FP16 scratch for the matrices of the layer being processed
    size_t wfCur = 0, wfCap = 0;
    id<MTLBuffer> bWeGU, bWeDN;      // expert scratch: Hadamard-INT8 (or FP16) [NE][gate FE | up FE][D] and [NE][D][FE]
    id<MTLBuffer> bWeGUSc, bWeDNSc;  // per-row scales for bWeGU / bWeDN when fastExpI8
    id<MTLBuffer> bXhI8, bXhSc, bXsI8, bXsSc, bAeI8, bAeSc, bOhI8, bOhSc, bActSI8, bActSSc, bXnI8, bXnSc, bLoI8, bLoSc;
    id<MTLBuffer> bArgPart, bArgTok, bArgProb;

    // recurrent state
    id<MTLBuffer> bS;                // delta-net states [nGdn][GVH][DS][DS] f32
    id<MTLBuffer> bSnap;
    id<MTLBuffer> bHist;             // raw q|k|v projections of the last positions [nGdn][HSLOTS][GC]
    id<MTLBuffer> bPleHist;          // PLE conv inputs of the last positions [HSLOTS][W]
    int kvCap = 0;
    std::vector<id<MTLBuffer>> kvK, kvV, kvI, kvP;   // per attention layer: keys, values, raw indexer keys, pooled keys
    id<MTLBuffer> bScore, bSelP;
    std::vector<int32_t> seq;

    // scratch
    int NB_ = 0, maxSlots = 0;
    bool pending = false;            // the last block output (bA, weights in bLI) is not in the residual yet
    id<MTLBuffer> bRes, bXn, bXnF, bLoF, bInv, bLI, bLo, bG, bXh, bXf, bP, bCQ, bGB, bO, bOh, bA, bQG, bRope, bRopeP, bPI, bQI;
    id<MTLBuffer> bRL, bHs, bActS, bYsh, bSelf, bCMax, bThr, bSlot, bWg, bIdx, bTile, bXs, bHe, bAe, bYe;
    id<MTLBuffer> bCQr, bGBr;        // generation: delta-net inputs and gates of the last positions [nGdn][HSLOTS][..]
    id<MTLBuffer> bMRes, bMHin, bMEmb, bMX, bDraft;   // draft block: residual, inputs h and e, [e | h] rows, draft logits
    id<MTLBuffer> bTl, bSc;          // generation: logits of the chosen experts, attention scores [BMAX * NH][TOPP * KP + KP]
    id<MTLBuffer> bLoD, bEx;         // generation: mixer low-rank values [BMAX][LIW] half, chosen experts [BMAX][NU]
    id<MTLBuffer> bPleF, bPleE, bPKey, bPVal, bPG, bPN, bLogits, bDummy;
    id<MTLBuffer> bDChunk, bDSlot, bDActive;                    // decode coalesced experts for verbatim bursts
    id<MTLBuffer> bExCnt, bExOff, bExP, bIndir;                 // GPU prefill routing + indirect dispatch args
    id<MTLBuffer> bGdnU, bGdnW, bGdnKt, bGdnQt, bGdnM, bGdnG;   // chunkwise parallel GDN prefill scratch
};

// ----------------------------------------------------------------------------------------------------
id<MTLBuffer> EngineImpl::new_buf(size_t bytes, bool touch) {
    bytes = (bytes + 16383) & ~(size_t) 16383;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("engine: failed to allocate a " + std::to_string(bytes >> 20) + " MiB Metal buffer");
    if (rset) {
        std::lock_guard<std::mutex> lk(rsetMu);
        [rset addAllocation:b];
        rsetDirty = true;
    }
    // fault the pages in from the CPU: first-touch faults taken by GPU writes are far slower
    if (touch) {
        char * p = (char *) b.contents;
        const size_t chunk = 16u << 20, nch = (bytes + chunk - 1) / chunk;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memset(p + i * chunk, 0, std::min(chunk, bytes - i * chunk));
        });
    }
    return b;
}

void EngineImpl::rset_commit() {
    if (!rset) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    if (rsetDirty) {
        [rset commit];
        [rset requestResidency];
        rsetDirty = false;
    }
}

void EngineImpl::drop_buf(id<MTLBuffer> b) {
    if (!rset || !b) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    [rset removeAllocation:b];
    rsetDirty = true;
}

EngineImpl::~EngineImpl() {
    hbStop.store(true);
    if (heartbeat.joinable()) heartbeat.join();
    if (rset) [rset endResidency];
}

id<MTLComputePipelineState> EngineImpl::pipe(const char * name, int b, int mode, int fmt) {
    char key[96];
    snprintf(key, sizeof key, "%s/%d/%d/%d", name, b, mode, fmt);
    auto it = pipes.find(key);
    if (it != pipes.end()) return it->second;
    NSError * err = nil;
    id<MTLFunction> fn;
    if (b >= 0) {
        MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
        const uint32_t vals[3] = {(uint32_t) b, (uint32_t) mode, (uint32_t) fmt};
        for (int i = 0; i < 3; ++i) [cv setConstantValue:&vals[i] type:MTLDataTypeUInt atIndex:i];
        fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
    } else {
        fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    }
    if (!fn) throw std::runtime_error(std::string("engine: missing kernel ") + name);
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("engine: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[key] = ps;
    return ps;
}

void EngineImpl::begin() {
    if (!cb) {
        rset_commit();
        cb = [queue commandBuffer];
        encConc = concOn;
        enc = encConc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
        noBarrier = true;               // nothing to wait for yet inside this encoder
    }
}

id<MTLCommandBuffer> EngineImpl::commit() {
    if (!cb) return nil;
    [enc endEncoding];
    [cb commit];
    id<MTLCommandBuffer> c = cb;
    inflight.push_back(c);
    cb = nil;
    enc = nil;
    return c;
}

// wait for a command buffer (and so for all committed before it), and report the first failure among them
void EngineImpl::wait_for(id<MTLCommandBuffer> c) {
    auto it = std::find(inflight.begin(), inflight.end(), c);
    if (it == inflight.end()) return;
    const size_t n = (size_t) (it - inflight.begin()) + 1;
    [c waitUntilCompleted];
    std::string msg;
    for (size_t i = 0; i < n; ++i) {
        [inflight[i] waitUntilCompleted];
        if (inflight[i].status == MTLCommandBufferStatusError && msg.empty())
            msg = inflight[i].error ? inflight[i].error.localizedDescription.UTF8String : "unknown";
    }
    inflight.erase(inflight.begin(), inflight.begin() + n);
    if (!msg.empty()) throw std::runtime_error("engine: GPU command buffer failed: " + msg);
}

void EngineImpl::flush(bool wait) {
    commit();
    if (wait && !inflight.empty()) wait_for(inflight.back());
}

template <typename T>
void EngineImpl::enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
    id<MTLComputePipelineState> ps = pipe(name, fcB, fcMode, fcFmt);
    fcB = -1; fcMode = 0; fcFmt = 0;
    if (encConc && !noBarrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    noBarrier = false;
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:b.buf offset:b.off atIndex:i++];
    *out = ps;
}

template <typename T>
void EngineImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0 || skipped(name)) { fcB = -1; noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::groups_indirect(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLBuffer> indir, size_t indirOff, size_t nthreads) {
    if (skipped(name)) { fcB = -1; noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroupsWithIndirectBuffer:indir indirectBufferOffset:indirOff threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0 || skipped(name)) { fcB = -1; noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    const size_t w = ps.threadExecutionWidth;
    const size_t h = std::max<size_t>(1, ps.maxTotalThreadsPerThreadgroup / w);
    [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(std::min(w, tx), std::min(h, ty), 1)];
}

void EngineImpl::gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, M, K, ldb, ldc, 0, 0, 0};
    if (strcmp(name, "k_gemm_hh_f") == 0 && N > 64 && M >= 128) {
        groups("k_gemm_hh_128", a, {bB, bA, bC}, (M + 127) / 128, (N + 127) / 128, 256);
    } else if (strcmp(name, "k_gemm_hh_h") == 0 && N > 64 && M >= 128) {
        groups("k_gemm_hh_128_h", a, {bB, bA, bC}, (M + 127) / 128, (N + 127) / 128, 256);
    } else {
        groups(name, a, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
    }
}


void EngineImpl::gemm_i8(B bBQ, B bBS, const Mat & A, B bC, uint32_t N, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, A.rows, A.K, ldb, ldc, 0, 0, 0};
    groups("k_gemm_i8", a, {bBQ, bBS, B(A.i8), B(A.i8Sc), bC}, (A.rows + 127) / 128, (N + 127) / 128, 256);
}

void EngineImpl::gemm_i8_h(B bBQ, B bBS, const Mat & A, B bC, uint32_t N, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, A.rows, A.K, ldb, ldc, 0, 0, 0};
    groups("k_gemm_i8_h", a, {bBQ, bBS, B(A.i8), B(A.i8Sc), bC}, (A.rows + 127) / 128, (N + 127) / 128, 256);
}

void EngineImpl::load_hparams(const GGUF & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "qwen4exp") throw std::runtime_error("engine: unsupported architecture " + arch);
    auto key = [&](const char * k) { return arch + "." + k; };
    hp.D = (int) g.u64(key("embedding_length"));
    hp.HC = (int) g.u64(key("hyper_connection.count"));
    hp.LR = (int) g.u64(key("hyper_connection.low_rank"));
    hp.NH = (int) g.u64(key("attention.head_count"));
    hp.NKV = (int) g.u64(key("attention.head_count_kv"));
    hp.DH = (int) g.u64(key("attention.key_length"));
    hp.GKH = (int) g.u64(key("ssm.group_count"));
    hp.GVH = (int) g.u64(key("ssm.time_step_rank"));
    hp.DS = (int) g.u64(key("ssm.state_size"));
    hp.NCONV = (int) g.u64(key("ssm.conv_kernel"));
    hp.NE = (int) g.u64(key("expert_count"));
    hp.NU = (int) g.u64(key("expert_used_count"));
    hp.FE = (int) g.u64(key("expert_feed_forward_length"));
    hp.FS = (int) g.u64(key("expert_shared_feed_forward_length"));
    hp.IH = (int) g.u64(key("attention.indexer.head_count"));
    hp.ID = (int) g.u64(key("attention.indexer.key_length"));
    hp.ropeDims = (int) g.u64(key("rope.dimension_count"));
    hp.ropeBase = (float) g.f64(key("rope.freq_base"));
    if (g.has(key("rope.dimension_sections"))) {
        const std::vector<int64_t> sec = g.int_array(key("rope.dimension_sections"));
        if (sec.size() < 3 || sec[0] + sec[1] + sec[2] != hp.ropeDims / 2 || (sec.size() > 3 && sec[3] != 0))
            throw std::runtime_error("engine: unexpected rope.dimension_sections");
        for (int i = 0; i < 3; ++i) hp.ropeSec[i] = (int) sec[i];
    }
    hp.eps = (float) g.f64(key("attention.layer_norm_rms_epsilon"));
    const int nextn = (int) g.u64(key("nextn_predict_layers"), 0);
    const int nBlocks = (int) g.u64(key("block_count"));
    hp.nLayers = nBlocks - nextn;
    hp.vocab = (int) g.get("token_embd.weight").dims[1];

    const std::vector<int64_t> rec = g.int_array(key("attention.recurrent_layers"));
    const std::vector<int64_t> cr = g.int_array(key("attention.compress_ratios"));
    if ((int) rec.size() < nBlocks || (int) cr.size() < nBlocks) throw std::runtime_error("engine: bad per-layer metadata");
    recurrent.assign(rec.begin(), rec.end());
    hp.KP = 0;
    for (int il = 0; il < nBlocks; ++il) {
        if (rec[il]) continue;
        if (hp.KP == 0) hp.KP = (int) cr[il];
        if (cr[il] != hp.KP) throw std::runtime_error("engine: attention layers with different compress ratios are not supported");
    }
    const int topk = (int) g.u64(key("attention.indexer.top_k"));
    if (hp.KP < 2 || topk % hp.KP) throw std::runtime_error("engine: unsupported indexer configuration");
    hp.TOPP = topk / hp.KP;

    const std::vector<int64_t> pl = g.int_array(key("ple.layers"));
    if (pl.size() != 1) throw std::runtime_error("engine: expected one PLE layer");
    hp.pleLayer = (int) pl[0];
    hp.pleGram = (int) g.u64(key("ple.ngram_size"));
    hp.plePer = (int) g.u64(key("ple.heads_per_ngram"));
    hp.pleHeads = (hp.pleGram - 1) * hp.plePer;
    hp.pleDim = (int) g.u64(key("embedding_length_per_layer_input"));
    hp.pleKern = (int) g.u64(key("ple.conv_kernel"));
    hp.pleEos = (int64_t) g.u64(key("ple.eos_token_id"));
    hp.pleImage = (int64_t) g.u64(key("ple.image_token_id"), 0);
    if (hp.pleImage == 0) hp.pleImage = hp.pleEos;
    for (int64_t v : g.int_array(key("ple.layer_multipliers"))) hp.pleMul.push_back((uint64_t) v);
    for (int64_t v : g.int_array(key("ple.head_offsets"))) hp.pleOff.push_back((uint64_t) v);
    for (int64_t v : g.int_array(key("ple.head_vocab_sizes"))) hp.pleVoc.push_back((uint64_t) v);

    if (hp.D != 2048 || hp.HC != 4 || hp.LR != 256 || hp.NH != 16 || hp.NKV != 2 || hp.DH != 256 || hp.GKH != 16 || hp.GVH != 32 ||
        hp.DS != 128 || hp.NCONV != 4 || hp.NE != 256 || hp.NU != 8 || hp.FE != 512 || hp.FS != 512 || hp.IH != 4 || hp.ID != 128 ||
        hp.ropeDims != 64 || nextn > 1 || hp.pleHeads * hp.pleDim != hp.D || hp.pleGram < 2 || hp.pleGram > 4 ||
        (int) hp.pleMul.size() < hp.pleGram || (int) hp.pleOff.size() < hp.pleHeads || (int) hp.pleVoc.size() < hp.pleHeads ||
        (hp.pleKern - 1) * hp.pleGram + 8 + BMAX > PSLOTS || hp.pleLayer < 0 || hp.pleLayer >= hp.nLayers ||
        (int) g.u64(key("ssm.inner_size")) != hp.GVH * hp.DS || g.u64(key("attention.value_length")) != (uint64_t) hp.DH) {
        throw std::runtime_error("engine: this build is specialised for Qwen4-35B-A3B; unexpected model dimensions");
    }
    hasMtp = nextn == 1;
    // the draft block can come from its own file (the same block, usually at another bit width)
    if (!opt.mtp_model.empty()) {
        mtpFile = std::make_unique<GGUF>(opt.mtp_model);
        if (!mtpFile->find("blk." + std::to_string(hp.nLayers) + ".nextn.eh_proj.weight"))
            throw std::runtime_error("engine: " + opt.mtp_model + " holds no draft block for this model");
        hasMtp = true;
    }
    D = hp.D; W = hp.HC * hp.D; LR = hp.LR; LIW = hp.LR + hp.HC;
    DQ = hp.NH * hp.DH; DKV = hp.NKV * hp.DH;
    GQK = hp.GKH * hp.DS; GV = hp.GVH * hp.DS; GC = 2 * GQK + GV;
    GIN = GC + GV + 2 * hp.GVH;
    AIN = 2 * DQ + 2 * DKV;
    IQW = (hp.IH + 1) * hp.ID;
}

void EngineImpl::build_library() {
    NSString * src = [[NSString alloc] initWithBytes:kernels_metal_src length:kernels_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * o = [MTLCompileOptions new];
    if (@available(macOS 27.0, *)) {
    } else {
        throw std::runtime_error("engine: this build needs macOS 27 or later (its kernels use Metal 4.1)");
    }
    o.languageVersion = MTLLanguageVersion4_1;
    // Strict math: every specialisation of a kernel then computes a row with the same operations, so a pass
    // with drafted rows gives bit-identical results to passes without, and the output does not depend on
    // the draft setting.  It costs nothing measurable.
    if (!getenv("QW_FASTMATH")) o.mathMode = MTLMathModeSafe;
    o.preprocessorMacros = @{
        @"D": @(hp.D), @"HC": @(hp.HC), @"LR": @(hp.LR), @"NH": @(hp.NH), @"NKV": @(hp.NKV), @"DH": @(hp.DH), @"GKH": @(hp.GKH),
        @"GVH": @(hp.GVH), @"DS": @(hp.DS), @"NCONV": @(hp.NCONV), @"NE": @(hp.NE), @"NU": @(hp.NU), @"FE": @(hp.FE),
        @"IH": @(hp.IH), @"ID": @(hp.ID), @"KP": @(hp.KP), @"TOPP": @(hp.TOPP), @"PLEK": @(hp.pleKern), @"PLED": @(hp.pleGram),
        @"GCOL": @(gcol), @"MVR": @(mvr), @"MV_HALF": @(getenv("QW_MV_HALF") ? atoi(getenv("QW_MV_HALF")) : (opt.fast ? 1 : 0)),
    };
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib) throw std::runtime_error(std::string("engine: kernel compilation failed: ") + err.localizedDescription.UTF8String);
}

// ----------------------------------------------------------------------------------------------------
// Load the rows of several tensors (all K wide) as one matrix; adjacent tensors of one format share a segment.
// A 3-D tensor (experts) is the rows of all its slices.
Mat EngineImpl::load_mat(const std::vector<const GGTensor *> & ts, uint32_t K) {
    Mat M;
    M.K = K;
    struct Part { const GGTensor * t; int fmt; size_t off; size_t rows; };
    std::vector<Part> parts;
    size_t off = 0;
    for (const GGTensor * t : ts) {
        if (t->dims.size() < 2 || t->dims.size() > 3 || t->dims[0] != K || K % 256)
            throw std::runtime_error("engine: unexpected shape for tensor " + t->name);
        const uint32_t rows = (uint32_t) (t->dims[1] * (t->dims.size() == 3 ? t->dims[2] : 1));
        const int fmt = native_fmt(t->type, K, false);
        if (M.segs.empty() || M.segs.back().fmt != fmt) {
            off = (off + 15) & ~(size_t) 15;
            Seg sg;
            sg.fmt = fmt; sg.row0 = M.rows; sg.off = off;
            M.segs.push_back(sg);
        }
        M.segs.back().rows += rows;
        parts.push_back({t, fmt, off, rows});
        off += (size_t) rows * fmt_row_bytes(fmt, K);
        fmtBytes[fmt] += (size_t) rows * fmt_row_bytes(fmt, K);
        M.rows += rows;
    }
    M.buf = new_buf(off + 65536);
    uint8_t * base = (uint8_t *) M.buf.contents;
    for (const Part & pt : parts) {
        const size_t rows = pt.rows, rowB = fmt_row_bytes(pt.fmt, K), per = 64;
        const uint8_t * src = pt.t->data;
        const uint32_t type = pt.t->type;
        const int fmt = pt.fmt;
        uint8_t * dst = base + pt.off;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            std::vector<float> tmp(K);
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) encode_row(type, src, r, K, fmt, dst + r * rowB, tmp.data());
        });
    }
    return M;
}

// Load a mixer UP matrix [W=HC*D x LR] with streams interleaved per element ([D][HC] x LR) so d_hc_mix reads all 4 streams contiguously.
Mat EngineImpl::load_up_interleaved(const GGTensor * t, uint32_t K) {
    if (t->dims.size() != 2 || t->dims[0] != K || t->dims[1] != W || K % 256)
        throw std::runtime_error("engine: unexpected shape for tensor " + t->name);
    Mat M;
    M.K = K;
    M.rows = W;
    const int fmt = native_fmt(t->type, K, false);
    Seg sg;
    sg.fmt = fmt; sg.row0 = 0; sg.rows = W; sg.off = 0;
    M.segs.push_back(sg);
    const size_t rowB = fmt_row_bytes(fmt, K);
    const size_t bytes = (size_t) W * rowB;
    fmtBytes[fmt] += bytes;
    M.buf = new_buf(bytes + 65536);
    uint8_t * dst = (uint8_t *) M.buf.contents;
    const uint8_t * src = t->data;
    const uint32_t type = t->type, hc = hp.HC, d = D;
    const size_t per = 64;
    dispatch_apply((d + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        std::vector<float> tmp(K);
        for (size_t i = ci * per; i < std::min<size_t>(d, (ci + 1) * per); ++i) {
            for (uint32_t s = 0; s < hc; ++s) {
                const size_t sr = (size_t) s * d + i;
                const size_t dr = i * hc + s;
                encode_row(type, src, sr, K, fmt, dst + dr * rowB, tmp.data());
            }
        }
    });
    return M;
}

void EngineImpl::load_weights(const GGUF & g) {
    const double t0 = now_s();
    // f32 parameters of any float type
    const GGUF * from = &g;              // the file the tensors of the current block are read from
    auto copy_f = [&](const std::string & name, float * dst, size_t n) {
        const GGTensor & t = from->get(name);
        if ((t.type != GG_F32 && t.type != GG_F16 && t.type != GG_BF16) || t.nelements() != n)
            throw std::runtime_error("engine: unexpected type/shape for tensor " + t.name);
        dequant_range(t.type, t.data, 0, n, dst);
    };
    auto check = [&](const Mat & M, uint32_t rows, const std::string & what) {
        if (M.rows != rows) throw std::runtime_error("engine: unexpected shape for " + what);
    };

    tokEmbd = &g.get("token_embd.weight");
    if (tokEmbd->dims.size() != 2 || tokEmbd->dims[0] != D || !dequant_supported(tokEmbd->type))
        throw std::runtime_error("engine: unsupported token embedding tensor");

    // the n-gram embedding table is in the second file of a split model, or in a file of its own (--engram)
    pleEmbd = g.find("per_layer_token_embd.weight");
    if (!opt.engram.empty()) {
        shard2 = std::make_unique<GGUF>(opt.engram);
        pleEmbd = shard2->find("per_layer_token_embd.weight");
        if (!pleEmbd) throw std::runtime_error("engine: " + opt.engram + " has no per_layer_token_embd tensor");
    } else if (!pleEmbd) {
        std::string p2 = g.path();
        const size_t at = p2.find("-00001-of-");
        if (at == std::string::npos) throw std::runtime_error("engine: the model file has no per_layer_token_embd tensor");
        p2.replace(at, 10, "-00002-of-");
        if (access(p2.c_str(), R_OK) != 0)
            throw std::runtime_error("engine: cannot read " + p2 + " (the model's n-gram embedding table); "
                                     "put it next to the first file or pass a table with --engram");
        shard2 = std::make_unique<GGUF>(p2);
        pleEmbd = &shard2->get("per_layer_token_embd.weight");
    }
    uint64_t pleRows = 0;
    for (int h = 0; h < hp.pleHeads; ++h) pleRows = std::max(pleRows, hp.pleOff[h] + hp.pleVoc[h]);
    if (pleEmbd->dims.size() != 2 || pleEmbd->dims[0] != (uint64_t) hp.pleDim || pleEmbd->dims[1] < pleRows || !dequant_supported(pleEmbd->type))
        throw std::runtime_error("engine: unsupported per_layer_token_embd tensor");

    head = load_mat({&g.get("output.weight")}, D);
    check(head, hp.vocab, "output.weight");
    hDI = load_mat({&g.get("output_hc_down.weight")}, W);
    hUP = load_up_interleaved(&g.get("output_hc_up.weight"), LR);
    check(hDI, LR, "output_hc_down.weight");
    check(hUP, W, "output_hc_up.weight");
    bHeadNorm = new_buf(W * 4);
    copy_f("output_hc_norm.weight", (float *) bHeadNorm.contents, W);

    layers.resize(hp.nLayers + (hasMtp ? 1 : 0));
    nGdn = nAttn = 0;
    headDraft = head;
    const bool useFast = opt.fast && !opt.precise;
    const bool useGen8 = !opt.precise && !useFast;
    if ((hasMtp && opt.draft > 0 && !getenv("QW_DRAFT_HEAD8")) || useFast) {
        // Drafts are verified by the full head, so the draft head can be a 4-bit copy: half the bytes to read
        // per draft, and the head is the largest matrix of the model.  With --fast, decode uses it too.
        const GGTensor * t = &g.get("output.weight");
        headDraft = Mat();
        headDraft.K = D; headDraft.rows = hp.vocab;
        Seg sg;
        sg.fmt = F_N4; sg.rows = hp.vocab;
        headDraft.segs.push_back(sg);
        const size_t rowB = fmt_row_bytes(F_N4, D), rows = hp.vocab, per = 64;
        headDraft.buf = new_buf(rows * rowB + 65536);
        uint8_t * dst = (uint8_t *) headDraft.buf.contents;
        const uint8_t * src = t->data;
        const uint32_t type = t->type, K = D;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            std::vector<float> tmp(K);
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                dequant_range(type, src, r * K, (r + 1) * K, tmp.data());
                encode_f32(tmp.data(), K, F_N4, dst + r * rowB);
            }
        });
        if (useFast) {
            drop_buf(head.buf);
            head = headDraft;
            if (opt.verbose) fprintf(stderr, "engine: --fast: using 4-bit output head (%.2f GB)\n", (double) (rows * rowB) / 1e9);
        }
    }
    const uint64_t physMem = [NSProcessInfo processInfo].physicalMemory;
    if (physMem >= (128ull << 30)) { ckptStride = 4096; ckptMax = 8; stashMaxBytes = 24ull << 30; maxBatchSlots = 8; }
    else if (physMem >= (96ull << 30)) { ckptStride = 4096; ckptMax = 8; stashMaxBytes = 12ull << 30; maxBatchSlots = 8; }
    else if (physMem >= (64ull << 30)) { ckptStride = 8192; ckptMax = 8; stashMaxBytes = 6ull << 30; maxBatchSlots = 6; }
    else { ckptStride = 8192; ckptMax = 6; maxBatchSlots = 4; }
    static_assert(EngineOptions::kMaxParallel <= BMAX, "a batched pass holds one token per slot");
    if (opt.parallel > 0) maxBatchSlots = std::min(opt.parallel, EngineOptions::kMaxParallel);
    if (getenv("QW_STASH_TTL_S")) stashTtlS = std::max(0.0, atof(getenv("QW_STASH_TTL_S")));
    if (getenv("QW_STASH_STOP_TTL_S")) stashStopTtlS = std::max(0.0, atof(getenv("QW_STASH_STOP_TTL_S")));
    // Persistent 8-bit copies of the experts take 30 GiB on top of the weights: keep them when that still leaves
    // 30 GiB of this Mac's memory for the attention cache, snapshots and everything else, and never below 96 GB.
    // With 96 GB that means the Q4_K_M (22 + 30 + 30 = 82 GiB) and IQ2_M files but not Q8_K_XL (38 + 30 + 30 = 98).
    uint64_t weightBytes = 0;
    for (const GGTensor & t : g.tensors())
        if (&t != pleEmbd) weightBytes += t.nbytes;      // the n-gram table stays memory-mapped
    const uint64_t persistBytes = (uint64_t) hp.nLayers * hp.NE * hp.FE * hp.D * 3 + (uint64_t) hp.nLayers * hp.NE * (2 * hp.FE + hp.D) * 4;
    // Fused quantized MoE GEMM (k_gemm_moe_q_gu / k_gemm_moe_q_dn) reads packed experts directly in prefill,
    // saving 30.1 GiB of persistent INT8 expert copies while keeping exact FP16 expert math.
    // Set QW_PERSIST_EXP_I8=1 to opt back into persistent INT8 expert copies.
    const bool wantPersistExp = getenv("QW_PERSIST_EXP_I8") != nullptr;
    fusedMoeQ = !wantPersistExp && !getenv("QW_NO_FUSED_MOE");
    persistExpI8 = !fusedMoeQ && fastExpI8 && physMem >= (96ull << 30)
                   && physMem >= weightBytes + persistBytes + (30ull << 30);
    if (opt.verbose) {
        if (fusedMoeQ) fprintf(stderr, "engine: prompts with fused quantized experts (weights %.1f GiB, 0 GiB expert copies)\n",
                               (double) weightBytes / (1ull << 30));
        else if (!fastExpI8) fprintf(stderr, "engine: prompts with 16-bit experts (--precise)\n");
        else if (persistExpI8) fprintf(stderr, "engine: prompts with 8-bit experts, copies kept in memory (weights %.1f GiB + copies %.1f GiB)\n",
                                       (double) weightBytes / (1ull << 30), (double) persistBytes / (1ull << 30));
        else fprintf(stderr, "engine: prompts with 8-bit experts, made per layer for prompts of %d tokens and more (weights %.1f GiB, copies would take %.1f GiB)\n",
                     directMax + 1, (double) weightBytes / (1ull << 30), (double) persistBytes / (1ull << 30));
    }
    const uint32_t FE = hp.FE, FS = hp.FS, NE = hp.NE;
    for (int il = 0; il < (int) layers.size(); ++il) {
        LayerW & L = layers[il];
        const bool mtp = il == hp.nLayers;
        L.attn = mtp || !recurrent[il];
        from = mtp && mtpFile ? mtpFile.get() : &g;
        const std::string p = "blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) { return &from->get(p + n); };
        const bool ple = il == hp.pleLayer;
        L.small = new_buf((2 * W + GC * hp.NCONV + 2 * hp.GVH + hp.DS + 2 * hp.DH + 2 * hp.ID + (ple ? 3 * W + W * hp.pleKern : 0) +
                           (mtp ? D + 2 * W : 0)) * 4);
        float * sm = (float *) L.small.contents;
        size_t so = 0;
        L.oNa = so; so += W; L.oNf = so; so += W;
        copy_f(p + "hc_attn_norm.weight", sm + L.oNa, W);
        copy_f(p + "hc_ffn_norm.weight", sm + L.oNf, W);
        L.DIa = load_mat({T("hc_attn_down_inject.weight")}, W);
        L.UPa = load_up_interleaved(T("hc_attn_up.weight"), LR);
        L.DIf = load_mat({T("hc_ffn_down_inject.weight")}, W);
        L.UPf = load_up_interleaved(T("hc_ffn_up.weight"), LR);
        check(L.DIa, LIW, p + "hc_attn_down_inject.weight");
        check(L.DIf, LIW, p + "hc_ffn_down_inject.weight");
        check(L.UPa, W, p + "hc_attn_up.weight");
        check(L.UPf, W, p + "hc_ffn_up.weight");
        if (!L.attn) {
            L.gi = nGdn++;
            L.IN = load_mat({T("attn_qkv_gate.weight"), T("ssm_beta_alpha.weight")}, D);
            check(L.IN, GIN, p + "attn_qkv_gate/ssm_beta_alpha");
            L.OUT = load_mat({T("ssm_out.weight")}, GV);
            check(L.OUT, D, p + "ssm_out.weight");
            L.oConv = so; so += GC * hp.NCONV;
            L.oDt = so; so += hp.GVH; L.oA = so; so += hp.GVH; L.oSN = so; so += hp.DS;
            const GGTensor & tc = g.get(p + "ssm_conv1d.weight");
            if (tc.dims.size() != 2 || tc.dims[0] != (uint64_t) hp.NCONV || tc.dims[1] != GC)
                throw std::runtime_error("engine: unexpected shape for " + tc.name);
            copy_f(p + "ssm_conv1d.weight", sm + L.oConv, (size_t) GC * hp.NCONV);
            copy_f(p + "ssm_dt.bias", sm + L.oDt, hp.GVH);
            copy_f(p + "ssm_a", sm + L.oA, hp.GVH);
            copy_f(p + "ssm_norm.weight", sm + L.oSN, hp.DS);
        } else {
            L.ai = nAttn++;
            L.IN = load_mat({T("attn_q.weight"), T("attn_k.weight"), T("attn_v.weight")}, D);
            check(L.IN, AIN, p + "attn_q/attn_k/attn_v");
            L.OUT = load_mat({T("attn_output.weight")}, DQ);
            check(L.OUT, D, p + "attn_output.weight");
            L.IQK = load_mat({T("indexer.q_proj.weight"), T("indexer.k_proj.weight")}, D);
            check(L.IQK, IQW, p + "indexer.q_proj/k_proj");
            L.oQN = so; so += hp.DH; L.oKN = so; so += hp.DH; L.oIQN = so; so += hp.ID; L.oIKN = so; so += hp.ID;
            copy_f(p + "attn_q_norm.weight", sm + L.oQN, hp.DH);
            copy_f(p + "attn_k_norm.weight", sm + L.oKN, hp.DH);
            copy_f(p + "indexer.q_norm.weight", sm + L.oIQN, hp.ID);
            copy_f(p + "indexer.k_norm.weight", sm + L.oIKN, hp.ID);
        }
        if (mtp) {
            L.EH = load_mat({T("nextn.eh_proj.weight")}, 2 * D);
            L.hDI = load_mat({T("nextn.hc_head_down.weight")}, W);
            L.hUP = load_up_interleaved(T("nextn.hc_head_up.weight"), LR);
            check(L.EH, D, p + "nextn.eh_proj.weight");
            check(L.hDI, LR, p + "nextn.hc_head_down.weight");
            check(L.hUP, W, p + "nextn.hc_head_up.weight");
            L.oEN = so; so += D; L.oHN = so; so += W; L.oHeadN = so; so += W;
            copy_f(p + "nextn.enorm.weight", sm + L.oEN, D);
            copy_f(p + "nextn.hnorm.weight", sm + L.oHN, W);
            copy_f(p + "nextn.hc_head_norm.weight", sm + L.oHeadN, W);
        }
        if (ple) {
            L.PK = load_mat({T("ple_key.weight")}, D);
            L.PV = load_mat({T("ple_value.weight")}, D);
            check(L.PK, W, p + "ple_key.weight");
            check(L.PV, D, p + "ple_value.weight");
            L.oPk = so; so += W; L.oPq = so; so += W; L.oPc = so; so += W; L.oPw = so; so += W * hp.pleKern;
            copy_f(p + "ple_norm_key.weight", sm + L.oPk, W);
            copy_f(p + "ple_norm_query.weight", sm + L.oPq, W);
            copy_f(p + "ple_norm_conv.weight", sm + L.oPc, W);
            const GGTensor & tc = g.get(p + "ple_conv1d.weight");
            if (tc.dims.size() != 2 || tc.dims[0] != (uint64_t) hp.pleKern || tc.dims[1] != W)
                throw std::runtime_error("engine: unexpected shape for " + tc.name);
            copy_f(p + "ple_conv1d.weight", sm + L.oPw, (size_t) W * hp.pleKern);
        }
        // experts
        L.EG = load_mat({T("ffn_gate_exps.weight")}, D);
        L.EU = load_mat({T("ffn_up_exps.weight")}, D);
        L.EDN = load_mat({T("ffn_down_exps.weight")}, FE);
        check(L.EG, NE * FE, p + "ffn_gate_exps.weight");
        check(L.EU, NE * FE, p + "ffn_up_exps.weight");
        check(L.EDN, NE * D, p + "ffn_down_exps.weight");
        L.SGU = load_mat({T("ffn_gate_shexp.weight"), T("ffn_up_shexp.weight")}, D);
        L.SDN = load_mat({T("ffn_down_shexp.weight")}, FS);
        check(L.SGU, 2 * FS, p + "ffn_gate_shexp/ffn_up_shexp");
        check(L.SDN, D, p + "ffn_down_shexp.weight");
        L.router = new_buf((size_t) (NE + 1) * D * 2);
        const GGTensor & tr = g.get(p + "ffn_gate_inp.weight");
        if (tr.dims.size() != 2 || tr.dims[0] != D || tr.dims[1] != NE) throw std::runtime_error("engine: unexpected shape for " + tr.name);
        {
            std::vector<float> rtmp((size_t) (NE + 1) * D);
            copy_f(p + "ffn_gate_inp.weight", rtmp.data(), (size_t) NE * D);
            copy_f(p + "ffn_gate_inp_shexp.weight", rtmp.data() + (size_t) NE * D, D);
            __fp16 * dst = (__fp16 *) L.router.contents;
            for (size_t i = 0; i < rtmp.size(); ++i) dst[i] = (__fp16) rtmp[i];
        }
        if (persistExpI8 && !mtp) {
            L.guI8 = new_buf((size_t) NE * 2 * FE * D + 65536);
            L.guSc = new_buf((size_t) NE * 2 * FE * 4 + 4096);
            L.dnI8 = new_buf((size_t) NE * D * FE + 65536);
            L.dnSc = new_buf((size_t) NE * D * 4 + 4096);
            expand_had_i8(L.EG, L.guI8, L.guSc, 0, 0, 0, FE, 2 * FE);
            expand_had_i8(L.EU, L.guI8, L.guSc, 0, 0, FE, FE, 2 * FE);
            expand_had_i8(L.EDN, L.dnI8, L.dnSc, 0);
            flush(true);
        }
    }

    // --fast keeps no original of these matrices: short batches then use the 8-bit copies too, not the 4-bit ones.
    if (useFast) denseI8Min = 1;
    // Persistent copies of the non-expert matrices that batches use: Hadamard-INT8 for dense projections & mixers
    // (~1.7 GiB total, decoupled from persistent INT8 experts so fused-MoE mode keeps fast dense prefill).
    uint64_t keptF16 = 0;
    const bool persistDense = (persistExpI8 || (fusedMoeQ && fastExpI8)) && !getenv("QW_NO_F16");
    if (persistDense) {
        const bool denseI8 = !getenv("QW_NO_DENSE_I8");
        const bool mixI8 = denseI8 && !mixF32 && !getenv("QW_NO_MIX_I8");
        std::vector<Mat *> f16Ms, i8Ms;
        for (Mat * m : {&hDI, &hUP}) (mixI8 ? i8Ms : f16Ms).push_back(m);
        for (LayerW & L : layers) {
            const bool mtp = &L == &layers.back() && hasMtp;
            if (mtp) {
                for (Mat * m : {&L.DIa, &L.UPa, &L.IN, &L.IQK, &L.EH}) f16Ms.push_back(m);
            } else {
                for (Mat * m : {&L.PK, &L.PV}) f16Ms.push_back(m);
                for (Mat * m : {&L.DIa, &L.UPa, &L.DIf, &L.UPf}) (mixI8 ? i8Ms : f16Ms).push_back(m);
                for (Mat * m : {&L.IN, &L.IQK, &L.OUT, &L.SGU, &L.SDN}) (denseI8 ? i8Ms : f16Ms).push_back(m);
            }
        }
        uint64_t need = 0;
        for (Mat * m : f16Ms) if (m->rows && !m->direct()) need += (uint64_t) m->rows * m->K * 2;
        for (Mat * m : i8Ms) if (m->rows) need += (uint64_t) m->rows * m->K + (uint64_t) m->rows * 4;
        const uint64_t expCopyBytes = persistExpI8 ? persistBytes : 0;
        const uint64_t headroom = persistExpI8 ? (30ull << 30) : (12ull << 30);
        if (physMem >= weightBytes + expCopyBytes + need + headroom) {
            for (Mat * m : f16Ms) {
                if (!m->rows || m->direct()) continue;
                m->f16 = new_buf((size_t) m->rows * m->K * 2 + 65536);
                expand(*m, m->f16, 0);
            }
            for (Mat * m : i8Ms) {
                if (!m->rows) continue;
                m->i8 = new_buf((size_t) m->rows * m->K + 65536);
                m->i8Sc = new_buf((size_t) m->rows * 4 + 4096);
                expand_had_i8(*m, m->i8, m->i8Sc, 0);
            }
            flush(true);
            keptF16 = need;
        }
        if (opt.verbose) fprintf(stderr, "engine: persistent batch copies of non-expert matrices: %.1f GiB%s\n", (double) need / (1ull << 30), keptF16 ? "" : " (not kept)");
    }

    wfCap = (size_t) 160 << 20;
    bWf = new_buf(wfCap, true);
    if (fusedMoeQ) {
        for (int il = 0; il < hp.nLayers; ++il) {
            const LayerW & L = layers[il];
            if (L.EG.segs.size() != 1 || L.EU.segs.size() != 1 || L.EDN.segs.size() != 1 || L.EG.segs[0].fmt != L.EU.segs[0].fmt) {
                fusedMoeQ = false;
                break;
            }
        }
    }
    if (!persistExpI8 && !fusedMoeQ) {
        if (fastExpI8) {
            bWeGU = new_buf((size_t) NE * 2 * FE * D + 65536, true);
            bWeDN = new_buf((size_t) NE * D * FE + 65536, true);
            bWeGUSc = new_buf((size_t) NE * 2 * FE * 4 + 4096, true);
            bWeDNSc = new_buf((size_t) NE * D * 4 + 4096, true);
        } else {
            bWeGU = new_buf((size_t) NE * 2 * FE * D * 2 + 65536, true);
            bWeDN = new_buf((size_t) NE * D * FE * 2 + 65536, true);
        }
    }
    // Default mode (neither --precise nor --fast): decode reads 16-bit layer matrices as 8-bit integers
    // (scale per 16 weights); prefill keeps original/INT8 weights.  Big win on BF16/Q8_K_XL, no-op on Q4_K_M/IQ2_M.
    int64_t gen8Delta = 0;
    if (useGen8) {
        // {matrix, used in prompt batches, uses fp16() in batches}
        struct G8Entry { Mat * m; bool batchUsed; bool usesFp16; };
        std::vector<G8Entry> ms = {{&hDI, true, true}, {&hUP, true, true}};
        for (LayerW & L : layers) {
            const bool mtp = &L == &layers.back() && hasMtp;
            for (Mat * m : {&L.DIa, &L.UPa, &L.IN, &L.IQK}) ms.push_back({m, true, true});
            for (Mat * m : {&L.DIf, &L.UPf, &L.OUT, &L.SGU, &L.SDN}) ms.push_back({m, !mtp, true});
            for (Mat * m : {&L.EG, &L.EU, &L.EDN}) ms.push_back({m, !mtp, false});
            if (mtp) { ms.push_back({&L.EH, true, true}); ms.push_back({&L.hDI, false, false}); ms.push_back({&L.hUP, false, false}); }
        }
        size_t gen8Count = 0;
        for (auto [m, batchUsed, usesFp16] : ms) {
            // Skip matrices without large 16-bit segments (avoids duplicating 8192-row quantized L.IN just for 64-row ssm_beta_alpha)
            if (std::none_of(m->segs.begin(), m->segs.end(), [](const Seg & s) { return s.fmt == F_H && s.rows >= 256; })) continue;
            ++gen8Count;
            const size_t K = m->K, per = 64;
            Mat q;
            q.K = m->K; q.rows = m->rows;
            size_t off = 0;
            for (Seg sg : m->segs) {
                if (sg.fmt == F_H && sg.rows >= 256) sg.fmt = F_Q8S;
                sg.off = off = (off + 15) & ~(size_t) 15;
                off += (size_t) sg.rows * fmt_row_bytes(sg.fmt, K);
                q.segs.push_back(sg);
            }
            q.buf = new_buf(off + 65536);
            for (size_t i = 0; i < q.segs.size(); ++i) {
                const Seg & from = m->segs[i], & to = q.segs[i];
                const size_t rows = to.rows, rowB = fmt_row_bytes(to.fmt, K);
                const uint8_t * src = (const uint8_t *) m->buf.contents + from.off;
                uint8_t * dst = (uint8_t *) q.buf.contents + to.off;
                if (from.fmt == to.fmt) { memcpy(dst, src, rows * rowB); continue; }
                dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                    for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) encode_q8s((const __fp16 *) src + r * K, K, dst + r * rowB);
                });
            }
            // preserve persistent INT8 copy if built before 8-bit decode re-encoding
            q.i8 = m->i8; q.i8Sc = m->i8Sc;
            const size_t oldLen = m->buf.length;
            // batches go on with the exact weights (or persistent INT8 copy when kept)
            if (!batchUsed) { drop_buf(m->buf); gen8Delta += (int64_t) off - (int64_t) oldLen; }
            else if (usesFp16 && m->f16) { q.f16 = m->f16; drop_buf(m->buf); gen8Delta += (int64_t) off - (int64_t) oldLen; }
            else if (usesFp16 && m->i8) { drop_buf(m->buf); gen8Delta += (int64_t) off - (int64_t) oldLen; }
            else if (usesFp16 && m->direct() && m->segs[0].off == 0) { q.f16 = m->buf; gen8Delta += (int64_t) off; }
            else { q.exact = std::make_shared<Mat>(*m); gen8Delta += (int64_t) off; }
            *m = std::move(q);
        }
        if (opt.verbose && gen8Count > 0)
            fprintf(stderr, "engine: 8-bit decode of %zu 16-bit matrices: %+.2f GB net (pass --precise to keep 16-bit)\n", gen8Count, (double) gen8Delta / 1e9);
    }
    // --fast: generation reads dense non-expert layer matrices as 4-bit linear (F_N4, 4.5 bpw); batches keep originals.
    if (useFast) {
        struct G4Entry { Mat * m; bool batchUsed; bool usesFp16; };
        const bool quantMix = !getenv("QW_FAST_NO_MIX");
        std::vector<G4Entry> ms;
        if (quantMix) { ms.push_back({&hDI, true, true}); ms.push_back({&hUP, true, true}); }
        for (LayerW & L : layers) {
            const bool mtp = &L == &layers.back() && hasMtp;
            if (quantMix) {
                for (Mat * m : {&L.DIa, &L.UPa}) ms.push_back({m, true, true});
                for (Mat * m : {&L.DIf, &L.UPf}) ms.push_back({m, !mtp, true});
            }
            for (Mat * m : {&L.IN, &L.IQK}) ms.push_back({m, true, true});
            for (Mat * m : {&L.OUT, &L.SGU, &L.SDN}) ms.push_back({m, !mtp, true});
            if (mtp) {
                ms.push_back({&L.EH, true, true});
                if (quantMix) { ms.push_back({&L.hDI, false, false}); ms.push_back({&L.hUP, false, false}); }
            }
        }
        auto can4 = [](const Seg & s) {
            return (s.fmt == F_H || s.fmt == F_Q8 || s.fmt == F_Q8S || s.fmt == F_N5) && s.rows >= 256;
        };
        int64_t gen4Delta = 0;
        for (auto [m, batchUsed, usesFp16] : ms) {
            if (std::none_of(m->segs.begin(), m->segs.end(), can4)) continue;
            const size_t K = m->K, per = 64;
            Mat q;
            q.K = m->K; q.rows = m->rows;
            size_t off = 0;
            for (Seg sg : m->segs) {
                if (can4(sg)) sg.fmt = F_N4;
                sg.off = off = (off + 15) & ~(size_t) 15;
                off += (size_t) sg.rows * fmt_row_bytes(sg.fmt, K);
                q.segs.push_back(sg);
            }
            q.buf = new_buf(off + 65536);
            for (size_t i = 0; i < q.segs.size(); ++i) {
                const Seg & from = m->segs[i], & to = q.segs[i];
                const size_t rows = to.rows, fromB = fmt_row_bytes(from.fmt, K), toB = fmt_row_bytes(to.fmt, K);
                const uint8_t * src = (const uint8_t *) m->buf.contents + from.off;
                uint8_t * dst = (uint8_t *) q.buf.contents + to.off;
                if (from.fmt == to.fmt) { memcpy(dst, src, rows * toB); continue; }
                const int srcFmt = from.fmt;
                dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                    std::vector<float> tmp(K);
                    for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                        decode_engine_row(srcFmt, src + r * fromB, K, tmp.data());
                        encode_f32(tmp.data(), K, F_N4, dst + r * toB);
                    }
                });
            }
            q.i8 = m->i8; q.i8Sc = m->i8Sc;
            const size_t oldLen = m->buf.length;
            if (!batchUsed) { drop_buf(m->buf); gen4Delta += (int64_t) off - (int64_t) oldLen; }
            else if (usesFp16 && m->f16) { q.f16 = m->f16; drop_buf(m->buf); gen4Delta += (int64_t) off - (int64_t) oldLen; }
            else if (usesFp16 && m->i8) { drop_buf(m->buf); gen4Delta += (int64_t) off - (int64_t) oldLen; }
            else if (usesFp16 && m->direct() && m->segs[0].off == 0) { q.f16 = m->buf; gen4Delta += (int64_t) off; }
            else { q.exact = std::make_shared<Mat>(*m); gen4Delta += (int64_t) off; }
            *m = std::move(q);
        }
        gen8Delta += gen4Delta;
        if (opt.verbose) fprintf(stderr, "engine: --fast: %+.2f GB net for 4-bit generation copies of dense matrices\n", (double) gen4Delta / 1e9);
    }
    const uint64_t inUse = (uint64_t) std::max<int64_t>(0, (int64_t) (weightBytes + (persistExpI8 ? persistBytes : 0) + keptF16) + gen8Delta);
    if (pleEmbd && !getenv("QW_NO_PREFETCH") && physMem >= inUse + pleEmbd->nbytes + (16ull << 30)) {
        // Ask the OS to read the mmap'ed n-gram table into its page cache, so that generation does not wait for
        // the disk on a row it has not seen.  The call returns at once and the pages stay reclaimable.
        // When the table does not fit next to the weights with 16 GB to spare, it is left to be read on demand.
        const uintptr_t ps = (uintptr_t) getpagesize();
        const uintptr_t p0 = (uintptr_t) pleEmbd->data & ~(ps - 1);
        const size_t len = (size_t) (((uintptr_t) pleEmbd->data + pleEmbd->nbytes - p0 + ps - 1) & ~(ps - 1));
        madvise((void *) p0, len, MADV_WILLNEED);
    }
    if (opt.verbose) {
        fprintf(stderr, "engine: weights loaded in %.2fs:", now_s() - t0);
        for (int f = 0; f < F_COUNT; ++f)
            if (fmtBytes[f]) fprintf(stderr, " %s %.2f GB;", fmt_name(f), (double) fmtBytes[f] / 1e9);
        fprintf(stderr, "\n");
    }
}

void EngineImpl::alloc_state() {
    NB_ = std::max(64, opt.batch);
    const size_t N = NB_;
    maxSlots = (int) ((N * hp.NU + (size_t) hp.NE * (TILE - 1) + TILE - 1) / TILE * TILE);
    const size_t SL = maxSlots;
    bS = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
    bSnap = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
    bHist = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
    bPleHist = new_buf((size_t) PSLOTS * W * 4, true);
    bCQr = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
    bGBr = new_buf((size_t) nGdn * HSLOTS * 2 * hp.GVH * 4, true);
    bLoD = new_buf((size_t) (BMAX + 1) * LIW * 2, true);
    bEx = new_buf((size_t) (BMAX + 1) * hp.NU * 4, true);
    bTl = new_buf((size_t) (BMAX + 1) * hp.NU * 4, true);
    bSc = new_buf((size_t) (BMAX + 1) * hp.NH * (hp.TOPP * hp.KP + hp.KP + 4) * 4, true);
    bMRes = new_buf((size_t) (BMAX + 1) * W * 4, true);
    bMHin = new_buf((size_t) (BMAX + 1) * W * 4, true);
    bMEmb = new_buf((size_t) (BMAX + 1) * D * 4, true);
    bMX = new_buf((size_t) (BMAX + 1) * hp.HC * 2 * D * 2, true);
    bDraft = new_buf((size_t) hp.vocab * 4, true);
    hTail.assign((size_t) BMAX * W, 0.0f);
    kvK.resize(nAttn); kvV.resize(nAttn); kvI.resize(nAttn); kvP.resize(nAttn);

    bRes = new_buf(N * W * 4, true);
    bR = bRes;
    bXn = new_buf(N * W * 2, true);
    bInv = new_buf(N * hp.HC * 4, true);
    bXnF = new_buf(N * W * 4, true);
    bLoF = new_buf(N * LR * 4, true);
    bLI = new_buf(N * LIW * 4, true);
    bLo = new_buf(N * LR * 2, true);
    bG = new_buf(N * W * 4, true);
    bXh = new_buf(N * D * 2, true);
    bXf = new_buf(N * D * 4, true);
    bP = new_buf(N * std::max(GIN, AIN) * 4, true);
    bCQ = new_buf(N * GC * 4, true);
    bGB = new_buf(N * 2 * hp.GVH * 4, true);
    bO = new_buf(N * GV * 4, true);
    bOh = new_buf(N * std::max(DQ, GV) * 2, true);
    bA = new_buf(N * D * 4, true);
    bQG = new_buf(N * DQ * 2, true);
    bRope = new_buf(N * 64 * 4, true);
    bRopeP = new_buf((N / hp.KP + 2) * 64 * 4, true);
    bPI = new_buf(N * IQW * 4, true);
    bQI = new_buf(N * hp.IH * hp.ID * 2, true);
    bSelP = new_buf(N * hp.TOPP * 4, true);
    bRL = new_buf(N * (hp.NE + 1) * 4, true);
    bHs = new_buf(N * 2 * hp.FS * 4, true);
    bActS = new_buf(N * hp.FS * 2, true);
    bYsh = new_buf(N * D * 4, true);
    bSlot = new_buf(N * hp.NU * 4, true);
    bWg = new_buf(N * (hp.NU + 4) * 4, true);
    bIdx = new_buf(SL * 4, true);
    bTile = new_buf((SL / TILE + (size_t) hp.NE + N * hp.NU) * 4 * 4, true);
    bSelf = new_buf(SL * 4, true);
    bCMax = new_buf((size_t) BMAX * 4096 * 4);
    bThr = new_buf(BMAX * 4);
    bXs = new_buf(SL * D * 2 + 65536, true);
    bHe = new_buf((fusedMoeQ ? (size_t) std::max(64, BMAX) * hp.NU : SL) * 2 * hp.FE * 4 + 65536, true);
    bAe = new_buf(SL * hp.FE * 2 + 65536, true);
    bYe = new_buf(std::max(fusedMoeQ ? SL * D * 2 : SL * D * 4, (size_t) std::max(64, BMAX) * hp.NU * D * 4) + 65536, true);
    bPleF = new_buf(N * D * 4, true);
    bPleE = new_buf(N * D * 2, true);
    bPKey = new_buf(N * W * 4, true);
    bPVal = new_buf(N * D * 4, true);
    bPG = new_buf(N * hp.HC * 4, true);
    bPN = new_buf(N * W * 4, true);
    bLogits = new_buf((size_t) BMAX * hp.vocab * 4, true);
    bDummy = new_buf(65536, true);
    if (fastExpI8) {
        bXhI8 = new_buf(N * D + 65536, true);
        bXhSc = new_buf(N * 4 + 4096, true);
        if (!fusedMoeQ) {
            bXsI8 = new_buf(SL * D + 65536, true);
            bXsSc = new_buf(SL * 4 + 4096, true);
            bAeI8 = new_buf(SL * hp.FE + 65536, true);
            bAeSc = new_buf(SL * 4 + 4096, true);
        }
        bOhI8 = new_buf(N * std::max(DQ, GV) + 65536, true);
        bOhSc = new_buf(N * 4 + 4096, true);
        bActSI8 = new_buf(N * hp.FS + 65536, true);
        bActSSc = new_buf(N * 4 + 4096, true);
        bXnI8 = new_buf(N * W + 65536, true);
        bXnSc = new_buf(N * 4 + 4096, true);
        bLoI8 = new_buf(N * LR + 65536, true);
        bLoSc = new_buf(N * 4 + 4096, true);
    }
    bArgPart = new_buf(((size_t) hp.vocab / 1024 + 2) * 16, true);
    bArgTok = new_buf(64, true);
    bArgProb = new_buf(64, true);
    bDChunk = new_buf((size_t) BMAX * hp.NU * 4 * 4 + 256, true);
    bDSlot = new_buf((size_t) BMAX * hp.NU * 4 + 256, true);
    bDActive = new_buf(64, true);
    bExCnt = new_buf((size_t) hp.NE * 4 + 256, true);
    bExOff = new_buf((size_t) hp.NE * 4 + 256, true);
    bExP = new_buf(N * hp.NU * 4 + 256, true);
    bIndir = new_buf(256, true);
    {
        int32_t * self = (int32_t *) bSelf.contents;
        for (size_t i = 0; i < SL; ++i) self[i] = (int32_t) i;
    }
    {
        const size_t maxCh = N / 64;
        if (maxCh > 0) {
            bGdnU = new_buf(maxCh * hp.GVH * 64 * hp.DS * 2, true);
            bGdnW = new_buf(maxCh * hp.GVH * 64 * hp.DS * 2, true);
            bGdnKt = new_buf(maxCh * hp.GVH * 64 * hp.DS * 2, true);
            bGdnQt = new_buf(maxCh * hp.GVH * 64 * hp.DS * 2, true);
            bGdnM = new_buf(maxCh * hp.GVH * 64 * 64 * 2, true);
            bGdnG = new_buf(maxCh * hp.GVH * 4 + 4096, true);
        }
    }
    batchSlots.resize((size_t) maxBatchSlots);
    batchSlots[0].allocated = true;
    activeSlot = 0;
    reset();
}

void EngineImpl::save_active_to_slot(int s) {
    Slot & sl = batchSlots[s];
    sl.allocated = true;
    sl.finishedStop = activeFinishedStop;
    sl.bS = bS; sl.bHist = bHist; sl.bPleHist = bPleHist;
    sl.kvCap = kvCap;
    sl.kvK = std::move(kvK); sl.kvV = std::move(kvV); sl.kvI = std::move(kvI); sl.kvP = std::move(kvP);
    sl.seq = std::move(seq); sl.spos = std::move(spos); sl.ckpts = std::move(ckpts);
    sl.ngLast = std::move(ngLast); sl.ngIndexed = ngIndexed;
    sl.gdnPos = gdnPos; sl.mtpPos = mtpPos;
    sl.passPos = passPos; sl.passN = passN; sl.curRow = curRow; sl.passLookup = passLookup;
    memcpy(sl.passTok, passTok, sizeof(passTok));
    memcpy(sl.passProb, passProb, sizeof(passProb));
    sl.hTail = std::move(hTail);
}

void EngineImpl::load_active_from_slot(int s) {
    Slot & sl = batchSlots[s];
    activeFinishedStop = sl.finishedStop;
    bS = sl.bS; bHist = sl.bHist; bPleHist = sl.bPleHist;
    kvCap = sl.kvCap;
    kvK = std::move(sl.kvK); kvV = std::move(sl.kvV); kvI = std::move(sl.kvI); kvP = std::move(sl.kvP);
    seq = std::move(sl.seq); spos = std::move(sl.spos); ckpts = std::move(sl.ckpts);
    ngLast = std::move(sl.ngLast); ngIndexed = sl.ngIndexed;
    gdnPos = sl.gdnPos; mtpPos = sl.mtpPos;
    passPos = sl.passPos; passN = sl.passN; curRow = sl.curRow; passLookup = sl.passLookup;
    memcpy(passTok, sl.passTok, sizeof(passTok));
    memcpy(passProb, sl.passProb, sizeof(passProb));
    hTail = std::move(sl.hTail);
    pending = false;
}

void EngineImpl::alloc_slot_buffers(int s) {
    @autoreleasepool {
        Slot & sl = batchSlots[s];
        if (sl.allocated) return;
        sl.bS = new_buf((size_t) nGdn * GV * hp.DS * 4, true);
        sl.bHist = new_buf((size_t) nGdn * HSLOTS * GC * 4, true);
        sl.bPleHist = new_buf((size_t) PSLOTS * W * 4, true);
        memset(sl.bS.contents, 0, sl.bS.length);
        memset(sl.bHist.contents, 0, sl.bHist.length);
        memset(sl.bPleHist.contents, 0, sl.bPleHist.length);
        sl.kvCap = 0;
        sl.kvK.assign(nAttn, nil); sl.kvV.assign(nAttn, nil); sl.kvI.assign(nAttn, nil); sl.kvP.assign(nAttn, nil);
        sl.hTail.assign((size_t) BMAX * W, 0.0f);
        sl.allocated = true;
        rset_commit();
    }
}

void EngineImpl::free_slot_buffers(int s) {
    @autoreleasepool {
        if (s <= 0 || s >= maxBatchSlots) return;
        if (activeSlot == s) select_slot(0);
        Slot & sl = batchSlots[s];
        if (!sl.allocated) return;
        flush(true);
        if (sl.bS) { drop_buf(sl.bS); sl.bS = nil; }
        if (sl.bHist) { drop_buf(sl.bHist); sl.bHist = nil; }
        if (sl.bPleHist) { drop_buf(sl.bPleHist); sl.bPleHist = nil; }
        for (int v = 0; v < (int) sl.kvK.size(); ++v) {
            if (sl.kvK[v]) drop_buf(sl.kvK[v]);
            if (sl.kvV[v]) drop_buf(sl.kvV[v]);
            if (sl.kvI[v]) drop_buf(sl.kvI[v]);
            if (sl.kvP[v]) drop_buf(sl.kvP[v]);
        }
        sl.kvK.clear(); sl.kvV.clear(); sl.kvI.clear(); sl.kvP.clear();
        sl.kvCap = 0;
        sl.seq.clear(); sl.spos.clear(); sl.ckpts.clear(); sl.ngLast.clear(); sl.hTail.clear();
        sl.ngIndexed = 0; sl.gdnPos = 0; sl.mtpPos = 0; sl.passPos = 0; sl.passN = 0; sl.curRow = 0;
        sl.inUse = false; sl.finishedStop = false; sl.lastUsed = 0.0; sl.allocated = false;
        rset_commit();
    }
}

void EngineImpl::select_slot(int slot) {
    if (slot < 0 || slot >= maxBatchSlots || slot == activeSlot) return;
    @autoreleasepool {
        flush(true);
        save_active_to_slot(activeSlot);
        if (!batchSlots[slot].allocated) alloc_slot_buffers(slot);
        load_active_from_slot(slot);
        activeSlot = slot;
    }
}

void EngineImpl::settle_slot(int slot) {
    @autoreleasepool {
        select_slot(slot);
        settle();
    }
}

void EngineImpl::release_slot(int slot, bool finished_stop) {
    if (slot < 0 || slot >= maxBatchSlots) return;
    @autoreleasepool {
        select_slot(slot);
        settle();
        // On finish=stop, immediately trim redundant intermediate DeltaNet checkpoints (~65 MB each)
        // while keeping pinned prefix boundaries, latest promptEnd, one pre-tail checkpoint, and latest.
        if (finished_stop && ckpts.size() > 3) {
            int lastIdx = (int) ckpts.size() - 1;
            int lastPromptEndIdx = -1, prevIdx = -1;
            for (int i = 0; i < (int) ckpts.size(); ++i) {
                if (ckpts[i].promptEnd) lastPromptEndIdx = i;
            }
            const int tailRef = lastPromptEndIdx >= 0 ? lastPromptEndIdx : lastIdx;
            if (tailRef > 0) prevIdx = tailRef - 1;
            std::vector<Checkpoint> kept;
            for (int i = 0; i < (int) ckpts.size(); ++i) {
                if (i == lastIdx || i == lastPromptEndIdx || i == prevIdx || ckpts[i].pinned) {
                    kept.push_back(std::move(ckpts[i]));
                }
            }
            ckpts.swap(kept);
        }
        activeFinishedStop = finished_stop;
        batchSlots[slot].inUse = false;
        batchSlots[slot].finishedStop = finished_stop;
        batchSlots[slot].lastUsed = now_s();
    }
}

int EngineImpl::acquire_slot(const std::vector<int32_t> & tokens) {
    int result = 0;
    @autoreleasepool {
    expire_stash();
    auto eval_usable = [&](const std::vector<int32_t> & sq, const std::vector<Checkpoint> & cks, bool & beyond, bool & exact) -> size_t {
        beyond = false; exact = false;
        size_t cm = 0;
        while (cm < sq.size() && cm < tokens.size() && sq[cm] == tokens[cm]) ++cm;
        size_t usable = 0;
        int ckIdx = -1;
        if (cm == tokens.size()) {
            for (int i = (int) cks.size() - 1; i >= 0; --i) {
                if (cks[i].pos == (int) cm && !cks[i].logits.empty()) { usable = cm; ckIdx = i; exact = true; break; }
            }
        }
        if (ckIdx < 0 && cm > 0) {
            const int lim = (int) std::min(cm, tokens.size() - 1);
            for (int i = (int) cks.size() - 1; i >= 0; --i) {
                if (cks[i].pos <= lim) { usable = (size_t) cks[i].pos; ckIdx = i; break; }
            }
        }
        if (ckIdx >= 0) {
            for (const auto & ck : cks) {
                if (ck.promptEnd && ck.pos > (int) usable) { beyond = true; break; }
            }
        }
        return usable;
    };

    // 1. Prefer an idle slot that directly continues this conversation (!beyond) for zero-copy 0 ms reuse
    int bestMatch = -1;
    size_t bestUsable = 0;
    bool bestExact = false;
    for (int s = 0; s < maxBatchSlots; ++s) {
        if (batchSlots[s].inUse) continue;
        const bool isAct = (s == activeSlot);
        if (!isAct && !batchSlots[s].allocated) continue;
        const auto & sq = isAct ? seq : batchSlots[s].seq;
        const auto & cks = isAct ? ckpts : batchSlots[s].ckpts;
        if (sq.empty()) continue;
        bool bey = false, ex = false;
        const size_t u = eval_usable(sq, cks, bey, ex);
        if (u > 0 && !bey && (u > bestUsable || (u == bestUsable && ex && !bestExact))) {
            bestMatch = s; bestUsable = u; bestExact = ex;
        }
    }
    if (bestMatch >= 0) {
        batchSlots[bestMatch].inUse = true;
        batchSlots[bestMatch].lastUsed = now_s();
        select_slot(bestMatch);
        result = bestMatch;
    } else {
        // 2. Pick an idle empty allocated slot, or an unallocated slot
        int emptyAlloc = -1, unalloc = -1;
        for (int s = 0; s < maxBatchSlots; ++s) {
            if (batchSlots[s].inUse) continue;
            const bool isAct = (s == activeSlot);
            if (!isAct && !batchSlots[s].allocated) { if (unalloc < 0) unalloc = s; continue; }
            const auto & sq = isAct ? seq : batchSlots[s].seq;
            if (sq.empty() && emptyAlloc < 0) emptyAlloc = s;
        }
        int picked = emptyAlloc >= 0 ? emptyAlloc : unalloc;

        // 3. Otherwise evict an idle cached slot to CPU stashes (finish=stop first, then oldest LRU)
        if (picked < 0) {
            double oldestStop = 1e30, oldestAny = 1e30;
            int vStop = -1, vAny = -1;
            for (int s = 0; s < maxBatchSlots; ++s) {
                if (batchSlots[s].inUse) continue;
                const bool fin = (s == activeSlot) ? activeFinishedStop : batchSlots[s].finishedStop;
                const double ts = batchSlots[s].lastUsed;
                if (fin && ts < oldestStop) { oldestStop = ts; vStop = s; }
                if (ts < oldestAny) { oldestAny = ts; vAny = s; }
            }
            picked = vStop >= 0 ? vStop : vAny;
            if (picked < 0) throw std::runtime_error("engine: no free batch slot available");
            select_slot(picked);
            stash_active();
            reset_active();
        }

        batchSlots[picked].inUse = true;
        batchSlots[picked].lastUsed = now_s();
        select_slot(picked);
        result = picked;
    }
    }
    return result;
}

void EngineImpl::reset_active() {
    flush(true);
    ckpts.clear();
    seq.clear();
    spos.clear();
    ngLast.clear();
    ngIndexed = 0;
    pending = false;
    gdnPos = 0;
    mtpPos = 0;
    passPos = 0; passN = 0; curRow = 0;
    activeFinishedStop = false;
    std::fill(hTail.begin(), hTail.end(), 0.0f);
    memset(bS.contents, 0, bS.length);
    memset(bHist.contents, 0, bHist.length);
    memset(bPleHist.contents, 0, bPleHist.length);
}

void EngineImpl::reset() {
    @autoreleasepool {
        select_slot(0);
        for (int s = 1; s < maxBatchSlots; ++s) free_slot_buffers(s);
        batchSlots[0].inUse = false;
        batchSlots[0].finishedStop = false;
        batchSlots[0].lastUsed = 0.0;
        reset_active();
        stashes.clear();
    }
}

int EngineImpl::slot_ctx_used(int slot) const {
    if (slot < 0 || slot >= maxBatchSlots) return 0;
    if (slot == activeSlot) return (int) seq.size();
    return batchSlots[slot].allocated ? (int) batchSlots[slot].seq.size() : 0;
}

EngineMemoryStats EngineImpl::memory_stats() const {
    EngineMemoryStats st;
    @autoreleasepool {
    st.gpu_bytes = (size_t) [dev currentAllocatedSize];
    st.total_ram_bytes = (size_t) [NSProcessInfo processInfo].physicalMemory;
    {
        task_vm_info_data_t vm{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vm, &count) == KERN_SUCCESS) {
            st.process_bytes = (size_t) vm.phys_footprint;
        }
    }
    {
        vm_statistics64_data_t vms{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vms, &count) == KERN_SUCCESS) {
            vm_size_t ps = 0;
            host_page_size(mach_host_self(), &ps);
            st.avail_ram_bytes = (size_t) (vms.free_count + vms.inactive_count + vms.speculative_count) * (size_t) ps;
        }
    }
    st.model_bytes = weightGpuBytes;
    auto add_buf = [](id<MTLBuffer> b) -> size_t { return b ? (size_t) b.length : 0; };
    auto ck_bytes = [](const std::vector<Checkpoint> & cks) -> size_t {
        size_t tot = 0;
        for (const Checkpoint & c : cks)
            tot += (c.S.size() + c.hist.size() + c.ple.size() + c.h.size() + c.logits.size()) * 4;
        return tot;
    };
    for (int s = 0; s < maxBatchSlots; ++s) {
        const bool isAct = (s == activeSlot);
        if (!isAct && !batchSlots[s].allocated) continue;
        ++st.alloc_slots;
        if (batchSlots[s].inUse) ++st.active_slots;
        if (isAct) {
            st.total_ctx_tokens += (int) seq.size();
            st.ckpt_bytes += ck_bytes(ckpts);
            st.kv_bytes += add_buf(bS) + add_buf(bHist) + add_buf(bPleHist);
            for (size_t v = 0; v < kvK.size(); ++v)
                st.kv_bytes += add_buf(kvK[v]) + add_buf(kvV[v]) + add_buf(kvI[v]) + add_buf(kvP[v]);
        } else {
            const Slot & sl = batchSlots[s];
            st.total_ctx_tokens += (int) sl.seq.size();
            st.ckpt_bytes += ck_bytes(sl.ckpts);
            st.kv_bytes += add_buf(sl.bS) + add_buf(sl.bHist) + add_buf(sl.bPleHist);
            for (size_t v = 0; v < sl.kvK.size(); ++v)
                st.kv_bytes += add_buf(sl.kvK[v]) + add_buf(sl.kvV[v]) + add_buf(sl.kvI[v]) + add_buf(sl.kvP[v]);
        }
    }
    st.stash_count = (int) stashes.size();
    for (const SavedSession & e : stashes) st.stash_bytes += e.bytes;
    st.working_bytes = st.gpu_bytes > (st.model_bytes + st.kv_bytes) ? (st.gpu_bytes - st.model_bytes - st.kv_bytes) : 0;
    }
    return st;
}

void EngineImpl::expire_stash() {
    @autoreleasepool {
    const double now = now_s();
    for (size_t i = 0; i < stashes.size();) {
        const double ttl = stashes[i].finishedStop ? stashStopTtlS : stashTtlS;
        const double age = now - stashes[i].lastUsed;
        if (ttl > 0 && age >= ttl) {
            if (opt.verbose) fprintf(stderr, "engine: expired stashed session (%zu tokens, %.1f MB, idle %.0fs, %s)\n",
                                     stashes[i].seq.size(), stashes[i].bytes / (1024.0 * 1024.0), age,
                                     stashes[i].finishedStop ? "finish=stop" : "ttl");
            stashes.erase(stashes.begin() + (ptrdiff_t) i);
        } else {
            ++i;
        }
    }
    // Reclaim idle GPU slots once they exceed their idle TTL (even while other slots are active).
    // Slot 0 keeps its fixed 91 MB GDN/hist state but drops its KV buffers and checkpoints; Slots 1..N-1 free all buffers.
    for (int s = 0; s < maxBatchSlots; ++s) {
        if (batchSlots[s].inUse || !batchSlots[s].allocated) continue;
        const bool isAct = (s == activeSlot);
        const bool fin = isAct ? activeFinishedStop : batchSlots[s].finishedStop;
        const double ttl = fin ? stashStopTtlS : stashTtlS;
        const double age = now - batchSlots[s].lastUsed;
        if (ttl <= 0 || batchSlots[s].lastUsed <= 0.0 || age < ttl) continue;
        const size_t nTok = isAct ? seq.size() : batchSlots[s].seq.size();
        const int cap = isAct ? kvCap : batchSlots[s].kvCap;
        if (s == 0) {
            if (nTok == 0 && cap == 0) { batchSlots[0].lastUsed = 0.0; continue; }
            if (opt.verbose) fprintf(stderr, "engine: freed idle GPU slot 0 KV (%zu tokens, idle %.0fs, %s)\n",
                                     nTok, age, fin ? "finish=stop" : "ttl");
            flush(true);
            if (isAct) {
                reset_active();
                for (int v = 0; v < (int) kvK.size(); ++v) {
                    if (kvK[v]) { drop_buf(kvK[v]); kvK[v] = nil; }
                    if (kvV[v]) { drop_buf(kvV[v]); kvV[v] = nil; }
                    if (kvI[v]) { drop_buf(kvI[v]); kvI[v] = nil; }
                    if (kvP[v]) { drop_buf(kvP[v]); kvP[v] = nil; }
                }
                kvCap = 0;
            } else {
                Slot & sl = batchSlots[0];
                sl.seq.clear(); sl.spos.clear(); sl.ckpts.clear(); sl.ngLast.clear();
                sl.ngIndexed = 0; sl.gdnPos = 0; sl.mtpPos = 0; sl.passPos = 0; sl.passN = 0; sl.curRow = 0;
                sl.finishedStop = false;
                memset(sl.bS.contents, 0, sl.bS.length);
                memset(sl.bHist.contents, 0, sl.bHist.length);
                memset(sl.bPleHist.contents, 0, sl.bPleHist.length);
                for (int v = 0; v < (int) sl.kvK.size(); ++v) {
                    if (sl.kvK[v]) { drop_buf(sl.kvK[v]); sl.kvK[v] = nil; }
                    if (sl.kvV[v]) { drop_buf(sl.kvV[v]); sl.kvV[v] = nil; }
                    if (sl.kvI[v]) { drop_buf(sl.kvI[v]); sl.kvI[v] = nil; }
                    if (sl.kvP[v]) { drop_buf(sl.kvP[v]); sl.kvP[v] = nil; }
                }
                sl.kvCap = 0;
            }
            batchSlots[0].lastUsed = 0.0;
            rset_commit();
        } else {
            if (opt.verbose) fprintf(stderr, "engine: freed idle GPU slot %d (%zu tokens, idle %.0fs, %s)\n",
                                     s, nTok, age, fin ? "finish=stop" : "ttl");
            free_slot_buffers(s);
        }
    }
    }
}

bool EngineImpl::stash_insert(SavedSession && s) {
    expire_stash();
    if (s.bytes > stashMaxBytes) {
        if (opt.verbose) fprintf(stderr, "engine: session not stashed (%zu tokens, %.1f MB is over the limit)\n",
                                 s.seq.size(), s.bytes / (1024.0 * 1024.0));
        return false;
    }
    // An older copy of the same conversation is replaced.  Sharing a prefix is not enough for that: different
    // subagents of one client start with the same long system prompt (often >90% of a short initial turn).
    for (size_t i = 0; i < stashes.size();) {
        size_t cm = 0;
        const size_t lim = std::min(stashes[i].seq.size(), s.seq.size());
        while (cm < lim && stashes[i].seq[cm] == s.seq[cm]) ++cm;
        size_t lastPromptEnd = 0;
        for (const auto & ck : stashes[i].ckpts) {
            if (ck.promptEnd) lastPromptEnd = (size_t) ck.pos;
        }
        const bool sameConv = cm == stashes[i].seq.size()
            || (lastPromptEnd > 0 && cm + 16 >= lastPromptEnd && cm * 10 >= stashes[i].seq.size() * 9);
        if (sameConv) stashes.erase(stashes.begin() + (ptrdiff_t) i);
        else ++i;
    }
    size_t totalBytes = s.bytes;
    for (const SavedSession & e : stashes) totalBytes += e.bytes;
    // Evict under count or memory budget: prioritize completed (finish=stop) sessions first, then LRU
    while (!stashes.empty() && (stashes.size() >= stashMaxSlots || totalBytes > stashMaxBytes)) {
        size_t victim = 0;
        for (size_t i = 0; i < stashes.size(); ++i) {
            if (stashes[i].finishedStop) { victim = i; break; }
        }
        if (opt.verbose) fprintf(stderr, "engine: evicted stashed session (%zu tokens, %.1f MB, %s)\n",
                                 stashes[victim].seq.size(), stashes[victim].bytes / (1024.0 * 1024.0),
                                 stashes[victim].finishedStop ? "finish=stop" : "lru");
        totalBytes -= stashes[victim].bytes;
        stashes.erase(stashes.begin() + (ptrdiff_t) victim);
    }
    if (opt.verbose) fprintf(stderr, "engine: stashed session (%zu tokens, %.1f MB%s; %zu in stash)\n",
                             s.seq.size(), s.bytes / (1024.0 * 1024.0),
                             s.finishedStop ? ", finish=stop" : "", stashes.size() + 1);
    stashes.push_back(std::move(s));
    return true;
}

bool EngineImpl::stash_active() {
    const int nTok = (int) seq.size();
    if (nTok < 512) return false;
    settle();
    if (ckpts.empty() || ckpts.back().pos != nTok) save_checkpoint(false);
    flush(true);
    SavedSession s;
    s.nTok = nTok;
    s.finishedStop = activeFinishedStop;
    s.lastUsed = now_s();
    s.seq = seq;
    s.spos = spos;
    // Trim redundant intermediate DeltaNet checkpoints (~65 MB each) on stash while preserving:
    // pinned shared-prefix boundaries, the newest prompt-end checkpoint (for <think>-stripped turns),
    // one pre-tail checkpoint (so small tail edits don't fall back to 0), and the final checkpoint.
    int lastIdx = (int) ckpts.size() - 1;
    int lastPromptEndIdx = -1, prevIdx = -1;
    for (int i = 0; i < (int) ckpts.size(); ++i) {
        if (ckpts[i].promptEnd) lastPromptEndIdx = i;
    }
    const int tailRef = lastPromptEndIdx >= 0 ? lastPromptEndIdx : lastIdx;
    if (tailRef > 0) prevIdx = tailRef - 1;
    for (int i = 0; i < (int) ckpts.size(); ++i) {
        if (i == lastIdx || i == lastPromptEndIdx || i == prevIdx || ckpts[i].pinned) {
            s.ckpts.push_back(ckpts[i]);
        }
    }
    s.kvK.resize(nAttn); s.kvV.resize(nAttn); s.kvI.resize(nAttn); s.kvP.resize(nAttn);
    const size_t bKV = (size_t) nTok * DKV * 2;
    const size_t bI = (size_t) nTok * hp.ID * 4;
    const size_t bP = (size_t) (nTok / hp.KP) * hp.ID * 2;
    for (int v = 0; v < nAttn; ++v) {
        s.kvK[v].resize(bKV); s.kvV[v].resize(bKV); s.kvI[v].resize(bI); s.kvP[v].resize(bP);
    }
    SavedSession * sp = &s;
    dispatch_apply(nAttn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t v) {
        memcpy(sp->kvK[v].data(), kvK[v].contents, bKV);
        memcpy(sp->kvV[v].data(), kvV[v].contents, bKV);
        memcpy(sp->kvI[v].data(), kvI[v].contents, bI);
        if (bP) memcpy(sp->kvP[v].data(), kvP[v].contents, bP);
    });
    s.bytes = (size_t) nAttn * (2 * bKV + bI + bP);
    auto ckBytes = [](const Checkpoint & c) { return (c.S.size() + c.hist.size() + c.ple.size() + c.h.size() + c.logits.size()) * 4; };
    for (const Checkpoint & c : s.ckpts) s.bytes += ckBytes(c);
    return stash_insert(std::move(s));
}

void EngineImpl::restore_session(SavedSession s, int targetLen) {
    if (s.nTok <= 0) return;
    flush(true);
    ensure_kv(std::max(targetLen, s.nTok));
    const size_t bKV = (size_t) s.nTok * DKV * 2;
    const size_t bI = (size_t) s.nTok * hp.ID * 4;
    const size_t bP = (size_t) (s.nTok / hp.KP) * hp.ID * 2;
    const SavedSession * sp = &s;
    dispatch_apply(nAttn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t v) {
        memcpy(kvK[v].contents, sp->kvK[v].data(), bKV);
        memcpy(kvV[v].contents, sp->kvV[v].data(), bKV);
        memcpy(kvI[v].contents, sp->kvI[v].data(), bI);
        if (bP) memcpy(kvP[v].contents, sp->kvP[v].data(), bP);
    });
    seq = std::move(s.seq);
    spos = std::move(s.spos);
    ckpts = std::move(s.ckpts);
    activeFinishedStop = false;
    const int nTok = s.nTok;
    restore_checkpoint(nTok);
}

bool EngineImpl::fork_from_stash(const SavedSession & s, int maxPos, int targetLen, bool needLogits) {
    const double t0 = now_s();
    int best = -1;
    for (int i = (int) s.ckpts.size() - 1; i >= 0; --i) {
        const Checkpoint & c = s.ckpts[i];
        if (c.pos > maxPos) continue;
        if (needLogits && (c.pos != maxPos || c.logits.empty())) break;
        best = i;
        break;
    }
    if (best < 0) return false;
    const int pos = s.ckpts[best].pos;
    flush(true);
    ensure_kv(std::max(targetLen, pos));
    const size_t bKV = (size_t) pos * DKV * 2;
    const size_t bI = (size_t) pos * hp.ID * 4;
    const size_t bP = (size_t) (pos / hp.KP) * hp.ID * 2;
    const SavedSession * sp = &s;
    dispatch_apply(nAttn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t v) {
        memcpy(kvK[v].contents, sp->kvK[v].data(), bKV);
        memcpy(kvV[v].contents, sp->kvV[v].data(), bKV);
        memcpy(kvI[v].contents, sp->kvI[v].data(), bI);
        if (bP) memcpy(kvP[v].contents, sp->kvP[v].data(), bP);
    });
    seq.assign(s.seq.begin(), s.seq.begin() + pos);
    spos.assign(s.spos.begin(), s.spos.begin() + pos);
    ckpts.assign(s.ckpts.begin(), s.ckpts.begin() + best + 1);
    activeFinishedStop = false;
    restore_checkpoint(pos, needLogits);
    if (opt.verbose) fprintf(stderr, "engine: forked prefix (%d / %zu tokens) from stashed session in %.1f ms\n",
                             pos, s.seq.size(), (now_s() - t0) * 1e3);
    return true;
}

bool EngineImpl::fork_from_slot(const Slot & src, int maxPos, int targetLen, bool needLogits) {
    const double t0 = now_s();
    int best = -1;
    for (int i = (int) src.ckpts.size() - 1; i >= 0; --i) {
        const Checkpoint & c = src.ckpts[i];
        if (c.pos > maxPos) continue;
        if (needLogits && (c.pos != maxPos || c.logits.empty())) break;
        best = i;
        break;
    }
    if (best < 0) return false;
    const int pos = src.ckpts[best].pos;
    flush(true);
    ensure_kv(std::max(targetLen, pos));
    const size_t bKV = (size_t) pos * DKV * 2;
    const size_t bI = (size_t) pos * hp.ID * 4;
    const size_t bP = (size_t) (pos / hp.KP) * hp.ID * 2;
    const Slot * sp = &src;
    dispatch_apply(nAttn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t v) {
        memcpy(kvK[v].contents, sp->kvK[v].contents, bKV);
        memcpy(kvV[v].contents, sp->kvV[v].contents, bKV);
        memcpy(kvI[v].contents, sp->kvI[v].contents, bI);
        if (bP) memcpy(kvP[v].contents, sp->kvP[v].contents, bP);
    });
    seq.assign(src.seq.begin(), src.seq.begin() + pos);
    spos.assign(src.spos.begin(), src.spos.begin() + pos);
    ckpts.assign(src.ckpts.begin(), src.ckpts.begin() + best + 1);
    activeFinishedStop = false;
    restore_checkpoint(pos, needLogits);
    if (opt.verbose) fprintf(stderr, "engine: forked prefix (%d / %zu tokens) from GPU slot in %.1f ms\n",
                             pos, src.seq.size(), (now_s() - t0) * 1e3);
    return true;
}

void EngineImpl::ensure_kv_slot(Slot & sl, int upto) {
    if (upto <= sl.kvCap) return;
    const int need = upto + 256;
    int cap = std::max(sl.kvCap, 8192);
    while (cap < need) {
        if (cap < 16384) cap *= 2;
        else if (cap < 65536) cap += 8192;
        else cap += 16384;
    }
    flush(true);
    const size_t KP = hp.KP, ID = hp.ID;
    struct CopyJob { void * dst; const void * src; size_t n; };
    std::vector<CopyJob> jobs;
    std::vector<id<MTLBuffer>> oldBufs;
    jobs.reserve((size_t) nAttn * 4);
    oldBufs.reserve((size_t) nAttn * 4);
    if ((int) sl.kvK.size() < nAttn) {
        sl.kvK.assign(nAttn, nil); sl.kvV.assign(nAttn, nil); sl.kvI.assign(nAttn, nil); sl.kvP.assign(nAttn, nil);
    }
    for (int v = 0; v < nAttn; ++v) {
        id<MTLBuffer> k = new_buf((size_t) cap * DKV * 2, true), vv = new_buf((size_t) cap * DKV * 2, true);
        id<MTLBuffer> ki = new_buf((size_t) cap * ID * 4, true), kp = new_buf((size_t) cap / KP * ID * 2, true);
        if (sl.kvCap > 0 && sl.kvK[v]) {
            jobs.push_back({k.contents, sl.kvK[v].contents, (size_t) sl.kvCap * DKV * 2});
            jobs.push_back({vv.contents, sl.kvV[v].contents, (size_t) sl.kvCap * DKV * 2});
            jobs.push_back({ki.contents, sl.kvI[v].contents, (size_t) sl.kvCap * ID * 4});
            jobs.push_back({kp.contents, sl.kvP[v].contents, (size_t) sl.kvCap / KP * ID * 2});
            oldBufs.push_back(sl.kvK[v]); oldBufs.push_back(sl.kvV[v]); oldBufs.push_back(sl.kvI[v]); oldBufs.push_back(sl.kvP[v]);
        }
        sl.kvK[v] = k; sl.kvV[v] = vv; sl.kvI[v] = ki; sl.kvP[v] = kp;
    }
    if (!jobs.empty()) {
        auto * jp = jobs.data();
        dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memcpy(jp[i].dst, jp[i].src, jp[i].n);
        });
    }
    for (auto & b : oldBufs) drop_buf(b);
    sl.kvCap = cap;
    rset_commit();
}

void EngineImpl::ensure_kv(int upto) {
    if (upto <= kvCap) return;
    // Grow in powers of 2 up to 16K, then 8K steps up to 64K and 16K steps beyond 64K
    const int need = upto + 256;
    int cap = std::max(kvCap, 8192);
    while (cap < need) {
        if (cap < 16384) cap *= 2;
        else if (cap < 65536) cap += 8192;
        else cap += 16384;
    }
    flush(true);
    const size_t KP = hp.KP, ID = hp.ID;
    struct CopyJob { void * dst; const void * src; size_t n; };
    std::vector<CopyJob> jobs;
    std::vector<id<MTLBuffer>> oldBufs;
    jobs.reserve((size_t) nAttn * 4);
    oldBufs.reserve((size_t) nAttn * 4);
    for (int v = 0; v < nAttn; ++v) {
        id<MTLBuffer> k = new_buf((size_t) cap * DKV * 2, true), vv = new_buf((size_t) cap * DKV * 2, true);
        id<MTLBuffer> ki = new_buf((size_t) cap * ID * 4, true), kp = new_buf((size_t) cap / KP * ID * 2, true);
        if (kvCap > 0 && kvK[v]) {
            jobs.push_back({k.contents, kvK[v].contents, (size_t) kvCap * DKV * 2});
            jobs.push_back({vv.contents, kvV[v].contents, (size_t) kvCap * DKV * 2});
            jobs.push_back({ki.contents, kvI[v].contents, (size_t) kvCap * ID * 4});
            jobs.push_back({kp.contents, kvP[v].contents, (size_t) kvCap / KP * ID * 2});
            oldBufs.push_back(kvK[v]); oldBufs.push_back(kvV[v]); oldBufs.push_back(kvI[v]); oldBufs.push_back(kvP[v]);
        }
        kvK[v] = k; kvV[v] = vv; kvI[v] = ki; kvP[v] = kp;
    }
    if (!jobs.empty()) {
        auto * jp = jobs.data();
        dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memcpy(jp[i].dst, jp[i].src, jp[i].n);
        });
    }
    for (auto & b : oldBufs) drop_buf(b);
    kvCap = cap;
}

// ----------------------------------------------------------------------------------------------------
// small host-side helpers
// ----------------------------------------------------------------------------------------------------
void EngineImpl::embed_rows(const int32_t * toks, int n, float * dst) {
    const uint8_t * base = tokEmbd->data;
    const uint32_t type = tokEmbd->type;
    const uint32_t d = D;
    const int vocab = hp.vocab;
    // rows of image embeddings are used as they are
    std::vector<const float *> rowv(n, nullptr);
    std::vector<std::shared_ptr<const std::vector<float>>> hold;
    {
        std::lock_guard<std::mutex> lk(imgMu);
        for (int i = 0; i < n; ++i) {
            if (toks[i] >= 0) continue;
            const int code = -1 - toks[i], image = code / kMaxImageRows, row = code % kMaxImageRows;
            auto it = images.find(image);
            if (it == images.end() || (size_t) (row + 1) * d > it->second.rows->size())
                throw std::runtime_error("engine: the prompt refers to an image that is not loaded");
            hold.push_back(it->second.rows);
            rowv[i] = it->second.rows->data() + (size_t) row * d;
        }
    }
    const float * const * imgRow = rowv.data();
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const int32_t t = toks[i];
        if (t < 0 && imgRow[i]) { memcpy(dst + i * d, imgRow[i], d * 4); return; }
        if (t < 0 || t >= vocab) { memset(dst + i * d, 0, d * 4); return; }
        dequant_range(type, base, (size_t) t * d, (size_t) (t + 1) * d, dst + i * d);
    });
}

void EngineImpl::set_image(int image, int nx, int ny, std::vector<float> rows) {
    if (image < 0 || image >= kMaxImages || nx <= 0 || ny <= 0 || (size_t) nx * ny > (size_t) kMaxImageRows || rows.size() != (size_t) nx * ny * D)
        throw std::runtime_error("engine: bad image embedding");
    std::lock_guard<std::mutex> lk(imgMu);
    images[image] = Image{nx, ny, std::make_shared<const std::vector<float>>(std::move(rows))};
}

void EngineImpl::drop_image(int image) {
    std::lock_guard<std::mutex> lk(imgMu);
    images.erase(image);
}

// Rotary positions of n tokens at sequence indices idx0...  Tokens already in the sequence keep the positions
// they were given; later ones continue from its end (indices past the end are preceded by text tokens: drafts).
// A text token takes one position.  The rows of an image share the time position p of its first row, row r is at
// height p + r / nx and width p + r % nx, and the image takes max(nx, ny) positions.
void EngineImpl::positions(const int32_t * toks, int n, int idx0, RPos * out) {
    const int have = (int) seq.size();
    int32_t prevTok = 0;
    RPos prev{0, 0, 0, 0};
    if (have > 0 && idx0 > 0) {
        const int last = std::min(idx0, have) - 1;
        prevTok = seq[last];
        prev = spos[last];
        const int gap = idx0 - have;                 // text tokens between the sequence end and idx0
        if (gap > 0) { const int32_t p = prev.after + gap - 1; prev = RPos{p, p, p, p + 1}; prevTok = 0; }
    }
    std::lock_guard<std::mutex> lk(imgMu);
    for (int i = 0; i < n; ++i) {
        const int idx = idx0 + i;
        if (idx < have) { out[i] = spos[idx]; prevTok = seq[idx]; prev = out[i]; continue; }
        const int32_t t = toks[i];
        RPos p;
        if (t >= 0) {
            p = RPos{prev.after, prev.after, prev.after, prev.after + 1};
        } else {
            const int code = -1 - t, image = code / kMaxImageRows, row = code % kMaxImageRows;
            auto it = images.find(image);
            if (it == images.end()) throw std::runtime_error("engine: the prompt refers to an image that is not loaded");
            const int nx = it->second.nx, ny = it->second.ny;
            const bool cont = prevTok < 0 && (-1 - prevTok) / kMaxImageRows == image && (-1 - prevTok) % kMaxImageRows == row - 1;
            const int32_t base = cont ? prev.t : prev.after;
            p = RPos{base, base + row / nx, base + row % nx, base + std::max(nx, ny)};
        }
        out[i] = p; prev = p; prevTok = t;
    }
}

void EngineImpl::seq_push(const int32_t * toks, int n) {
    std::vector<RPos> p(n);
    positions(toks, n, (int) seq.size(), p.data());
    seq.insert(seq.end(), toks, toks + n);
    spos.insert(spos.end(), p.begin(), p.end());
}

// n-gram hash embeddings: for every token, pleHeads table rows chosen by hashes of the token and its
// predecessors (2-grams for the first plePer heads, 3-grams for the next, ..), concatenated
void EngineImpl::ple_rows(const int32_t * toks, int n, int pos0, float * dst) {
    const uint8_t * base = pleEmbd->data;
    const uint32_t type = pleEmbd->type;
    const size_t pd = hp.pleDim;
    const HParams * h = &hp;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        // an image row counts as the image token
        int64_t ctx[4];
        ctx[0] = toks[i] < 0 ? h->pleImage : toks[i];
        bool cut = false;
        for (int s = 1; s < h->pleGram; ++s) {
            // an end-of-sequence token or the sequence start cuts the context: it and everything older read as EOS
            const int p = pos0 + (int) i - s;
            int64_t t = cut || p < 0 ? -1 : tok_at(toks, pos0, p);
            if (p >= 0 && t < 0) t = h->pleImage;
            cut = cut || p < 0 || t == h->pleEos;
            ctx[s] = cut ? h->pleEos : t;
        }
        for (int g = 2; g <= h->pleGram; ++g) {
            uint64_t mixed = (uint64_t) ctx[0] * h->pleMul[0];
            for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * h->pleMul[j];
            for (int k = 0; k < h->plePer; ++k) {
                const int hi = (g - 2) * h->plePer + k;
                const size_t row = (size_t) (mixed % h->pleVoc[hi] + h->pleOff[hi]);
                dequant_range(type, base, row * pd, (row + 1) * pd, dst + (i * h->pleHeads + hi) * pd);
            }
        }
    });
}

// Rotary tables, 32 x (cos, sin) per row: bRope for the n tokens at sequence indices pos0.., bRopeP for the
// blocks of KP tokens that they complete (a pooled key turns with the position of the block's first token).
// Pair i turns with the time, height or width position (i % 3, interleaved; all equal for text).
void EngineImpl::fill_rope(const int32_t * toks, int pos0, int n) {
    const int half = hp.ropeDims / 2, KP = hp.KP;
    double freq[64];
    for (int i = 0; i < half; ++i) freq[i] = pow((double) hp.ropeBase, -(double) i / half);
    std::vector<RPos> rp(n);
    positions(toks, n, pos0, rp.data());
    const int b0 = pos0 / KP, b1 = (pos0 + n) / KP;
    std::vector<RPos> pp(b1 - b0);
    for (int b = b0; b < b1; ++b) {
        const int j = b * KP, have = (int) seq.size();
        if (j >= pos0) pp[b - b0] = rp[j - pos0];
        else if (j < have) pp[b - b0] = spos[j];
        else {                                           // a draft before this pass: text
            const int32_t p = (have ? spos[have - 1].after : 0) + j - have;
            pp[b - b0] = RPos{p, p, p, p + 1};
        }
    }
    const HParams * h = &hp;
    auto table = [&](float * r, const std::vector<RPos> & v) {
        for (size_t t = 0; t < v.size(); ++t)
            for (int i = 0; i < half; ++i) {
                const int ax = i % 3;
                const int32_t pos = ax == 1 && i < 3 * h->ropeSec[1] ? v[t].h : ax == 2 && i < 3 * h->ropeSec[2] ? v[t].w : v[t].t;
                const double th = (double) pos * freq[i];
                double sn, cs;
                __sincos(th, &sn, &cs);
                r[t * 2 * half + 2 * i] = (float) cs;
                r[t * 2 * half + 2 * i + 1] = (float) sn;
            }
    };
    table((float *) bRope.contents, rp);
    table((float *) bRopeP.contents, pp);
}

// rows [rFrom, rFrom + rCount) of a matrix -> FP16 rows of dst.  Source row rFrom + i goes to row
// dstRow0 + (i / blk) * blkStride + i % blk (blk = 0: dstRow0 + i).
void EngineImpl::expand(const Mat & M, id<MTLBuffer> dst, size_t dstOff, uint32_t rFrom, uint32_t rCount, uint32_t dstRow0,
                        uint32_t blk, uint32_t blkStride) {
    if (rCount == 0) rCount = M.rows - rFrom;
    for (const Seg & sg : M.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        XArgs a{hi - lo, M.K, dstRow0 + (lo - rFrom), hi - lo, 0, 0, 0, 0};
        if (blk) {
            if ((lo - rFrom) % blk) throw std::runtime_error("engine: expand: segment is not aligned to blocks");
            a.dstRow0 = dstRow0 + (lo - rFrom) / blk * blkStride;
            a.blk = blk; a.blkStride = blkStride;
        }
        fc(0, 0, sg.fmt);
        threads("k_expand", a, {B(M.buf, sg.off + (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, M.K)), B(dst, dstOff)}, M.K / 32, hi - lo);
    }
}

void EngineImpl::expand_had_i8(const Mat & M, id<MTLBuffer> dstQ, id<MTLBuffer> dstS, uint32_t rFrom, uint32_t rCount,
                               uint32_t dstRow0, uint32_t blk, uint32_t blkStride) {
    if (rCount == 0) rCount = M.rows - rFrom;
    const char * kn = M.K == W ? "k_expand_had_i8_8192"
                    : M.K == 4096 ? "k_expand_had_i8_4096"
                    : M.K == D ? "k_expand_had_i8_d"
                    : M.K == LR ? "k_expand_had_i8_256"
                    : "k_expand_had_i8_fe";
    const size_t nt = M.K == LR ? 64 : M.K == (uint32_t) hp.FE ? 128 : 256;
    for (const Seg & sg : M.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        XArgs a{hi - lo, M.K, dstRow0 + (lo - rFrom), hi - lo, 0, 0, 0, 0};
        if (blk) {
            if ((lo - rFrom) % blk) throw std::runtime_error("engine: expand_had_i8: segment is not aligned to blocks");
            a.dstRow0 = dstRow0 + (lo - rFrom) / blk * blkStride;
            a.blk = blk; a.blkStride = blkStride;
        }
        fc(0, 0, sg.fmt);
        groups(kn, a, {B(M.buf, sg.off + (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, M.K)), B(dstQ), B(dstS)}, hi - lo, 1, nt);
    }
}

// the matrix as f32 rows in the layer scratch
B EngineImpl::fp32(const Mat & M) {
    if (M.exact) return fp32(*M.exact);
    const size_t off = wfCur, bytes = ((size_t) M.rows * M.K * 4 + 63) & ~(size_t) 63;
    if (off + bytes > wfCap) throw std::runtime_error("engine: weight scratch overflow");
    if (M.f16) {
        XArgs a{M.rows, M.K, 0, M.rows, 0, 0, 0, 0};
        fc(0, 0, F_H);
        threads("k_expand_f", a, {B(M.f16), B(bWf, off)}, M.K / 32, M.rows);
    } else {
        for (const Seg & sg : M.segs) {
            XArgs a{sg.rows, M.K, sg.row0, sg.rows, 0, 0, 0, 0};
            fc(0, 0, sg.fmt);
            threads("k_expand_f", a, {B(M.buf, sg.off), B(bWf, off)}, M.K / 32, sg.rows);
        }
    }
    wfCur += bytes;
    return B(bWf, off);
}

B EngineImpl::fp16(const Mat & M) {
    if (M.direct()) return B(M.buf, M.segs[0].off);
    if (M.f16) return B(M.f16);
    if (M.exact) return fp16(*M.exact);
    const size_t off = wfCur, bytes = ((size_t) M.rows * M.K * 2 + 63) & ~(size_t) 63;
    if (off + bytes > wfCap) throw std::runtime_error("engine: FP16 scratch overflow");
    expand(M, bWf, off);
    wfCur += bytes;
    return B(bWf, off);
}

void EngineImpl::dump(const char * name, int il, B b, size_t rowElems, size_t ld, int N, bool half) {
    if (!dumpF) return;
    flush(true);
    char nm[96];
    if (il >= 0) snprintf(nm, sizeof nm, "%s-%d", name, il);
    else snprintf(nm, sizeof nm, "%s", name);
    if (const char * only = getenv("QW_DUMP_ONLY")) {     // comma-separated name prefixes
        bool hit = false;
        for (const char * p = only; *p && !hit;) {
            const char * e = strchr(p, ',');
            const size_t len = e ? (size_t) (e - p) : strlen(p);
            hit = len > 0 && strncmp(nm, p, len) == 0;
            p += len + (e ? 1 : 0);
        }
        if (!hit) return;
    }
    const int32_t nl = (int32_t) strlen(nm), nd = 2;
    const int64_t dims[4] = {(int64_t) rowElems, N, 1, 1};
    fwrite(&nl, 4, 1, dumpF); fwrite(nm, 1, nl, dumpF); fwrite(&nd, 4, 1, dumpF); fwrite(dims, 8, 4, dumpF);
    std::vector<float> row(rowElems);
    const uint8_t * p = (const uint8_t *) b.buf.contents + b.off;
    for (int n = 0; n < N; ++n) {
        if (half) {
            const __fp16 * s = (const __fp16 *) p + (size_t) n * ld;
            for (size_t i = 0; i < rowElems; ++i) row[i] = (float) s[i];
        } else {
            memcpy(row.data(), (const float *) p + (size_t) n * ld, rowElems * 4);
        }
        fwrite(row.data(), 4, rowElems, dumpF);
    }
    fflush(dumpF);
}

// ----------------------------------------------------------------------------------------------------
// forward pass over N tokens at positions pos0..
// ----------------------------------------------------------------------------------------------------

// add the last block output to the residual streams without producing anything else
void EngineImpl::combine(int N) {
    if (!pending) return;
    HcNormArgs na{(uint32_t) N, hp.eps, 1, LIW, LR, 0, 0, 0};
    groups("k_hc_norm", na, {B(bR), B(bA), B(bLI), B(bDummy), B(bDummy), B(bDummy), B(bDummy)}, hp.HC, N, 128);
    pending = false;
}

// residual streams -> block input (bXh as halves, bXf as floats).  bLI keeps the per-stream weights of the
// block's output in columns LR.. (not for the head mixer)
void EngineImpl::mixer(const Mat & DI, const Mat & UP, B gamma, int N) {
    HcNormArgs na{(uint32_t) N, hp.eps, pending ? 1u : 0u, LIW, LR, mixF32 ? 2u : 1u, 0, 0};
    HcLoArgs la{(uint32_t) N, LIW, mixF32 ? 1u : 0u, 0};
    if (dec) {
        groups("d_hc_norm", na, {B(bR), B(bA), B(bLI), gamma, B(bXn), B(bInv)}, hp.HC, N, 256);
        pending = false;
        mv(N, 4, DI, B(bXn), W, B(bLI), LIW, B(bLoD));
        DMixArgs da{LIW, D, 0, 0};
        fc(N, 0, UP.segs[0].fmt);
        groups("d_hc_mix", da, {B(UP.buf, UP.segs[0].off), B(bLoD), B(bXn), B(bXh), B(bXf)}, D / 4, 1, 32);
        return;
    }
    HcMixArgs ma{(uint32_t) N, D, 0, 0};
    if (!mixF32 && N >= denseI8Min && DI.i8 && UP.i8 && !dumpF && !getenv("QW_OLD_MIXER")) {
        groups("k_hc_norm_had_i8", na, {B(bR), B(bA), B(bLI), gamma, B(bXn), B(bXnI8), B(bXnSc)}, N, 1, 256);
        pending = false;
        prof("mix norm+had");
        gemm_i8(B(bXnI8), B(bXnSc), DI, B(bLI), N, W, LIW);
        prof("mix DI");
        groups("k_hc_lo_i8", la, {B(bLI), B(bLoI8), B(bLoSc)}, N, 1, 64);
        prof("mix lo");
        GemmArgs ga{(uint32_t) N, W, LR, LR, D, 0, 0, 0};
        groups("k_gemm_i8_hc_mix", ga, {B(bLoI8), B(bLoSc), B(UP.i8), B(UP.i8Sc), B(bXn), B(bXh)}, (W + 127) / 128, (N + 63) / 64, 128);
        prof("mix UP+mix");
        return;
    }
    groups("k_hc_norm", na, {B(bR), B(bA), B(bLI), gamma, B(bXn), B(bInv), B(bXnF)}, hp.HC, N, 128);
    pending = false;
    if (mixF32) {
        gemm("k_gemm_ff_f", B(bXnF), fp32(DI), B(bLI), N, DI.rows, W, W, LIW);
        threads("k_hc_lo", la, {B(bLI), B(bLo), B(bLoF)}, LR / 4, N);
        gemm("k_gemm_ff_f", B(bLoF), fp32(UP), B(bG), N, W, LR, LR, W);
        threads("k_hc_mix", ma, {B(bR), gamma, B(bInv), B(bG), B(bXh), B(bXf)}, D / 4, N);
    } else if (N >= denseI8Min && DI.i8 && UP.i8) {
        prof("mix norm");
        XArgs qa{(uint32_t) N, W, 0, 0, 0, 0, 0, 0};
        groups("k_had_quant_h_8192", qa, {B(bXn), B(bXnI8), B(bXnSc)}, N, 1, 256);
        prof("mix hadq");
        gemm_i8(B(bXnI8), B(bXnSc), DI, B(bLI), N, W, LIW);
        prof("mix DI");
        groups("k_hc_lo_i8", la, {B(bLI), B(bLoI8), B(bLoSc)}, N, 1, 64);
        prof("mix lo");
        gemm_i8_h(B(bLoI8), B(bLoSc), UP, B(bG), N, LR, W);
        prof("mix UP");
        threads("k_hc_mix_h", ma, {B(bXn), B(bG), B(bXh), B(bXf)}, D / 4, N);
        prof("mix hcmix");
    } else {
        gemm("k_gemm_hh_f", B(bXn), fp16(DI), B(bLI), N, DI.rows, W, W, LIW);
        threads("k_hc_lo", la, {B(bLI), B(bLo), B(bLoF)}, LR / 4, N);
        gemm("k_gemm_hh_h", B(bLo), fp16(UP), B(bG), N, W, LR, LR, W);
        threads("k_hc_mix_h", ma, {B(bXn), B(bG), B(bXh), B(bXf)}, D / 4, N);
    }
}

// n-gram embeddings into the residual
void EngineImpl::ple(const LayerW & L, const int32_t * toks, int N, int pos0) {
    combine(N);
    XArgs xa{(uint32_t) N, D, 0, (uint32_t) N, 0, 0, 0, 0};
    threads("k_f2h", xa, {B(bPleF), B(bPleE)}, D / 4, N);
    gemm("k_gemm_hh_f", B(bPleE), fp16(L.PK), B(bPKey), N, W, D, D, W);
    gemm("k_gemm_hh_f", B(bPleE), fp16(L.PV), B(bPVal), N, D, D, D, D);
    PleArgs pa{(uint32_t) N, (uint32_t) pos0, hp.eps, 0};
    groups("k_ple_gate", pa, {B(bPKey), B(bPVal), B(bR), B(L.small, L.oPk * 4), B(L.small, L.oPq * 4), B(L.small, L.oPc * 4), B(bPG), B(bPN)},
           hp.HC, N, 32);
    threads("k_ple_apply", pa, {B(bPVal), B(bPG), B(bPN), B(bPleHist), B(L.small, L.oPw * 4), B(bR)}, W / 4, N);
    const int cnt = std::min(N, PSLOTS);
    PleHistArgs ha{(uint32_t) N, (uint32_t) pos0, (uint32_t) (N - cnt), 0};
    threads("k_ple_hist", ha, {B(bPN), B(bPleHist)}, W / 4, cnt);
}

// delta-net: gates, convolution + norms, history.  P rows = [q|k|v raw (GC) | z (GV) | beta | alpha]
void EngineImpl::gdn_front(const LayerW & L, int N, int pos0, B P, uint32_t ldp, B CQ, B GB, uint32_t slot0, uint32_t mask) {
    GatesArgs ga{(uint32_t) N, ldp, GC + GV, slot0, mask, 0, 0, 0};
    threads("k_gdn_gates", ga, {P, B(L.small, L.oDt * 4), B(L.small, L.oA * 4), GB}, hp.GVH, N);
    GPrepArgs pa{(uint32_t) N, pos0, ldp, slot0, mask, hp.eps, 0, 0};
    const size_t ho = (size_t) L.gi * HSLOTS * GC * 4;
    par();               // gates and prep only share inputs; in a generation pass the history store too (it writes ring
                         // slots prep does not read, in a batch it can overwrite them)
    groups("k_gdn_prep", pa, {P, B(L.small, L.oConv * 4), B(bHist, ho), CQ}, GC / hp.DS, N, 32);
    const int cnt = std::min(N, HSLOTS);
    HistArgs ha{(uint32_t) N, (uint32_t) pos0, ldp, (uint32_t) (N - cnt)};
    if (dec) par();
    threads("k_hist_store", ha, {P, B(bHist, ho)}, GC / 4, cnt);
}

// attention over the cells the indexer selects.  Input bXh, output bOh (before the output projection).
void EngineImpl::attention(const LayerW & L, int N, int pos0, int il, bool kvOnly) {
    const int KP = hp.KP, TOPP = hp.TOPP;
    if (dec) {
        mv(N, 0, L.IN, B(bXh), D, B(bP), AIN);
        par();
        mv(N, 0, L.IQK, B(bXh), D, B(bPI), IQW);
    } else if (N >= denseI8Min && L.IN.i8 && L.IQK.i8) {
        XArgs qa{(uint32_t) N, D, 0, 0, 0, 0, 0, 0};
        groups("k_had_quant_h_d", qa, {B(bXh), B(bXhI8), B(bXhSc)}, N, 1, 256);
        gemm_i8(B(bXhI8), B(bXhSc), L.IN, B(bP), N, D, AIN);
        par();
        gemm_i8(B(bXhI8), B(bXhSc), L.IQK, B(bPI), N, D, IQW);
    } else {
        const B wi = fp16(L.IN), wq = fp16(L.IQK);
        gemm("k_gemm_hh_f", B(bXh), wi, B(bP), N, AIN, D, D, AIN);
        par();
        gemm("k_gemm_hh_f", B(bXh), wq, B(bPI), N, IQW, D, D, IQW);
    }
    APrepArgs a{(uint32_t) N, (uint32_t) pos0, AIN, 0, 1.0f / sqrtf((float) hp.DH), hp.eps, 0, 0};
    groups("k_attn_prep", a, {B(bP), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4), B(bRope), B(bQG), B(kvK[L.ai]), B(kvV[L.ai])},
           hp.NH + 2 * hp.NKV, N, 32);
    prof("attn in");
    // indexer: queries, raw keys into the cache, pooled keys of the blocks this batch completes
    par();
    IdxArgs ia{(uint32_t) N, (uint32_t) pos0, IQW, hp.eps};
    groups("k_idx_prep", ia, {B(bPI), B(L.small, L.oIQN * 4), B(bRope), B(bQI), B(kvI[L.ai])}, hp.IH + 1, N, 32);
    const int b0 = pos0 / KP, b1 = (pos0 + N) / KP;
    if (b1 > b0) {
        PoolArgs pa{(uint32_t) b0, (uint32_t) (b1 - b0), hp.eps, 0};
        groups("k_idx_pool", pa, {B(kvI[L.ai]), B(L.small, L.oIKN * 4), B(bRopeP), B(kvP[L.ai])}, b1 - b0, 1, 32);
    }
    if (kvOnly) return;
    // tokens that see more than TOPP complete blocks pick the best TOPP
    const int nDense = std::max(0, std::min(N, (TOPP + 1) * KP - 1 - pos0));
    if (nDense < N) {
        const int nPool = b1, ldS = (nPool + 3) & ~3;
        const int chunk = std::max(1, std::min(N - nDense, (int) (((size_t) 256 << 20) / 4 / ldS)));
        if (!bScore || bScore.length < (size_t) chunk * ldS * 4) {
            flush(true);
            drop_buf(bScore);
            bScore = new_buf((size_t) chunk * ldS * 4 * 5 / 4 + 65536);
        }
        const bool gpuRank = dec;                          // generation: no round trip through the CPU
        for (int n0 = nDense; n0 < N; n0 += chunk) {
            const int cn = std::min(chunk, N - n0);
            ScoreArgs sa{(uint32_t) n0, (uint32_t) cn, (uint32_t) nPool, (uint32_t) ldS, 1.0f / sqrtf((float) hp.ID), 0, 0, 0};
            if (!dec && cn >= 16) {
                groups("k_idx_score_mpp", sa, {B(bQI), B(kvP[L.ai]), B(bScore)}, (nPool + 63) / 64, (cn + 63) / 64, 128);
            } else {
                groups("k_idx_score_dec", sa, {B(bQI), B(kvP[L.ai]), B(bScore)}, nPool, 1, 32);
            }
            if (gpuRank && !getenv("QW_OLD_RANK")) {
                RankArgs ra{(uint32_t) pos0, (uint32_t) n0, (uint32_t) ldS, (uint32_t) (n0 - nDense)};
                groups("d_idx_topk_fast", ra, {B(bScore), B(bSelP)}, cn, 1, 1024);
                continue;
            }
            if (gpuRank && nPool < rankMax) {
                RankArgs ra{(uint32_t) pos0, (uint32_t) n0, (uint32_t) ldS, 0};
                groups("d_idx_rank", ra, {B(bScore), B(bSelP)}, nPool, cn, 32);
                continue;
            }
            if (gpuRank) {      // many blocks: rank only those that can be among the best
                const uint32_t c = (uint32_t) std::max(1, nPool / 1024), nc = ((uint32_t) nPool + c - 1) / c;
                RankFArgs ra{(uint32_t) pos0, (uint32_t) n0, (uint32_t) ldS, c, 4096, 0, 0, 0};
                threads("d_idx_cmax", ra, {B(bScore), B(bCMax)}, nc, cn);
                groups("d_idx_thr", ra, {B(bCMax), B(bThr)}, nc, cn, 32);
                groups("d_idx_rankf", ra, {B(bScore), B(bSelP), B(bThr)}, nPool, cn, 32);
                continue;
            }
            RankArgs ra{(uint32_t) pos0, (uint32_t) n0, (uint32_t) ldS, (uint32_t) (n0 - nDense)};
            groups("k_idx_topk", ra, {B(bScore), B(bSelP)}, cn, 1, 256);
        }
        if (dumpF) dump("indexer_score", il, B(bScore), nPool, ldS, std::min(chunk, N - nDense), false);
    }
    prof("attn index");
    if (dec) {
        const uint32_t ldS = (uint32_t) (TOPP * KP + KP + 4);
        DAttnArgs da{(uint32_t) N, (uint32_t) pos0, (uint32_t) nDense, AIN, DQ, ldS, 0, 0};
        groups("d_attn_score_gqa", da, {B(bQG), B(kvK[L.ai]), B(bSelP), B(bSc)}, std::min<size_t>(ldS - 4, pos0 + N), (size_t) N * hp.NKV, 32);
        groups("d_attn_soft", da, {B(bSc)}, (size_t) N * hp.NH, 1, 32);
        groups("d_attn_out_gqa", da, {B(bSc), B(kvV[L.ai]), B(bSelP), B(bP), B(bOh)}, hp.DH / 8, (size_t) N * hp.NKV * 2, 32);
        return;
    }
    ASelArgs sa{(uint32_t) N, (uint32_t) pos0, AIN, (uint32_t) nDense, DQ, 0, 0, 0};
    if (nDense > 0) {
        groups("k_attn_mpp", sa, {B(bQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bP), B(bOh)}, (nDense + 31) / 32, hp.NH, 256);
    }
    if (nDense < N) {
        if (nDense > 0) par();
        const uint32_t nSparse = (uint32_t) (N - nDense);
        if (nSparse >= 2 && !getenv("QW_OLD_ATTN_SEL")) {
            const uint32_t nGroups = (nSparse + 1u) / 2u;
            groups("k_attn_sel_g2_32", sa, {B(bQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bP), B(bSelP), B(bOh)}, hp.NKV, nGroups, 256);
        } else {
            groups("k_attn_sel", sa, {B(bQG), B(kvK[L.ai]), B(kvV[L.ai]), B(bP), B(bSelP), B(bOh)}, hp.NKV, nSparse, 128);
        }
    }
}

// feed-forward: NU of NE experts chosen per token, plus the shared expert.  Input bXh / bXf, output bA.
void EngineImpl::experts(const LayerW & L, int N, int il) {
    const uint32_t NE = hp.NE, NU = hp.NU, FE = hp.FE, FS = hp.FS;
    if (dec) {
        // generation: everything stays on the GPU.  The shared expert runs beside the routing and the gate projection.
        RouterArgs ra{(uint32_t) N, NE + 1, 0, 0};
        MvXArgs xa{D, D, FE, FE};
        fc(N, 0, 0);
        groups("k_router_dec", ra, {B(bXh), B(L.router), B(bRL)}, NE + 1, 1, 32);
        par();
        mv(N, 0, L.SGU, B(bXh), D, B(bHs), FS, B(bDummy), 0, FS);
        groups("d_route", ra, {B(bRL), B(bEx), B(bTl)}, NE, N, 32);
        par();
        mv(N, 3, L.SGU, B(bXh), D, B(bActS), FS, B(bHs), FS, FS);
        threads("d_route_w", ra, {B(bRL), B(bTl), B(bWg)}, NU + 1, N);
        par();
        mv(N, 0, L.SDN, B(bActS), FS, B(bYsh), D);
        if (N >= coalMin) {
            // Verbatim burst pass (N >= 6): coalesce slots by expert so shared experts' weights are read once per pass
            par();
            groups("d_route_coalesce", ra, {B(bEx), B(bDChunk), B(bDSlot), B(bDActive)}, 1, 1, NE);
            fc(0, 0, L.EG.segs[0].fmt);
            groups("d_mv_x_coal", xa, {B(L.EG.buf, L.EG.segs[0].off), B(bXh), B(bHe), B(bDummy), B(bDChunk), B(bDSlot), B(bDActive)}, FE / mvr, (size_t) N * NU, 32);
            fc(0, 3, L.EU.segs[0].fmt);
            groups("d_mv_x_coal", xa, {B(L.EU.buf, L.EU.segs[0].off), B(bXh), B(bHe), B(bAe), B(bDChunk), B(bDSlot), B(bDActive)}, FE / mvr, (size_t) N * NU, 32);
            MvXArgs xb{FE, FE, D, D};
            fc(1, 0, L.EDN.segs[0].fmt);
            groups("d_mv_x_coal", xb, {B(L.EDN.buf, L.EDN.segs[0].off), B(bAe), B(bYe), B(bDummy), B(bDChunk), B(bDSlot), B(bDActive)}, D / mvr, (size_t) N * NU, 32);
            MergeArgs ma{(uint32_t) N, 0, 0, 0};
            threads("d_moe_merge", ma, {B(bYe), B(bYsh), B(bWg), B(bA)}, D / 4, N);
        } else {
            par();
            if (L.EG.segs[0].fmt == L.EU.segs[0].fmt) {
                fc(1, 0, L.EG.segs[0].fmt);
                groups("d_mv_x_gu", xa, {B(L.EG.buf, L.EG.segs[0].off), B(L.EU.buf, L.EU.segs[0].off), B(bXh), B(bAe), B(bEx)},
                       FE / mvr, (size_t) N * NU, 32);
            } else {
                fc(1, 0, L.EG.segs[0].fmt);
                groups("d_mv_x", xa, {B(L.EG.buf, L.EG.segs[0].off), B(bXh), B(bHe), B(bDummy), B(bEx)}, FE / mvr, (size_t) N * NU, 32);
                fc(1, 3, L.EU.segs[0].fmt);
                groups("d_mv_x", xa, {B(L.EU.buf, L.EU.segs[0].off), B(bXh), B(bHe), B(bAe), B(bEx)}, FE / mvr, (size_t) N * NU, 32);
            }
            ExpDnArgs ea{D, 0, 0, 0};
            fc(1, 0, L.EDN.segs[0].fmt);
            groups("d_exp_dn", ea, {B(L.EDN.buf, L.EDN.segs[0].off), B(bAe), B(bEx), B(bWg), B(bYsh), B(bA)}, D / mvr, N, 32);
        }
        return;
    }
    // Small batches use the experts straight from their quantized rows; larger ones use fused on-the-fly
    // quantized MoE GEMM (k_gemm_moe_q_gu/dn, 0 GiB extra RAM), persistent Hadamard-INT8, or expand.
    const Mat & EG = L.EG.exact ? *L.EG.exact : L.EG;
    const Mat & EU = L.EU.exact ? *L.EU.exact : L.EU;
    const Mat & EDN = L.EDN.exact ? *L.EDN.exact : L.EDN;
    const bool usePersist = persistExpI8 && L.guI8 && L.dnI8;
    const bool useFusedQ = fusedMoeQ && !usePersist && EG.segs.size() == 1 && EU.segs.size() == 1 && EDN.segs.size() == 1
                           && EG.segs[0].fmt == EU.segs[0].fmt;
    const bool direct = N <= ((usePersist || useFusedQ) ? 64 : directMax);
    const bool all = !direct && !usePersist && !useFusedQ && (size_t) N * NU >= (size_t) NE * 4;
    const bool shI8 = (!direct || N >= denseI8Min) && fastExpI8 && L.SGU.i8 && L.SDN.i8;
    const bool gpuRoute = (usePersist || useFusedQ || direct || all) && !(dumpF && routeRef.count(il)) && !getenv("QW_CPU_ROUTE");
    const B wgu = shI8 ? B(bDummy) : fp16(L.SGU);
    const B wdn = shI8 ? B(bDummy) : fp16(L.SDN);
    const uint32_t nSlots = (uint32_t) N * NU, step = direct ? (uint32_t) BMAX : (uint32_t) TILE;
    PrefillRouteArgs pra{(uint32_t) N, step, (2 * FE + 127) / 128, (D + 127) / 128, FE / 2, D / 2, 0, 0};
    if (gpuRoute && shI8 && !all) {
        // Overlap router/routing/gather with independent shared-expert GEMMs via par()
        threads("k_zero_u32", pra, {B(bExCnt)}, NE, 1);
        par();
        XArgs qa{(uint32_t) N, D, 0, 0, 0, 0, 0, 0};
        groups("k_had_quant_h_d", qa, {B(bXh), B(bXhI8), B(bXhSc)}, N, 1, 256);
        par();
        gemm("k_gemm_hh_f", B(bXh), B(L.router), B(bRL), N, NE + 1, D, D, NE + 1);
        prof("router");
        groups("k_prefill_route", pra, {B(bRL), B(bWg), B(bExP), B(bExCnt)}, N, 1, 32);
        par();
        gemm_i8(B(bXhI8), B(bXhSc), L.SGU, B(bHs), N, D, 2 * FS);
        groups("k_prefill_tiles", pra, {B(bExCnt), B(bExOff), B(bTile), B(bIndir)}, 1, 1, NE);
        par();
        ActArgs ca{(uint32_t) N, FS, 0, 0};
        groups("k_act_i8", ca, {B(bHs), B(bActSI8), B(bActSSc)}, N, 1, 128);
        threads("k_prefill_scatter", pra, {B(bExP), B(bExOff), B(bIdx), B(bSlot)}, NU, N);
        par();
        gemm_i8(B(bActSI8), B(bActSSc), L.SDN, B(bYsh), N, FS, D);
        prof("route+shared");
    } else {
        if (gpuRoute) {
            threads("k_zero_u32", pra, {B(bExCnt)}, NE, 1);
            par();
        }
        gemm("k_gemm_hh_f", B(bXh), B(L.router), B(bRL), N, NE + 1, D, D, NE + 1);
        id<MTLCommandBuffer> routerCb = gpuRoute ? nil : commit();
        prof("router");
        if (shI8) {
            XArgs qa{(uint32_t) N, D, 0, 0, 0, 0, 0, 0};
            if (gpuRoute) par();
            groups("k_had_quant_h_d", qa, {B(bXh), B(bXhI8), B(bXhSc)}, N, 1, 256);
            gemm_i8(B(bXhI8), B(bXhSc), L.SGU, B(bHs), N, D, 2 * FS);
            ActArgs ca{(uint32_t) N, FS, 0, 0};
            groups("k_act_i8", ca, {B(bHs), B(bActSI8), B(bActSSc)}, N, 1, 128);
            gemm_i8(B(bActSI8), B(bActSSc), L.SDN, B(bYsh), N, FS, D);
        } else {
            if (gpuRoute) par();
            gemm("k_gemm_hh_f", B(bXh), wgu, B(bHs), N, 2 * FS, D, D, 2 * FS);
            if (!direct && fastExpI8 && !useFusedQ) {
                XArgs qa{(uint32_t) N, D, 0, 0, 0, 0, 0, 0};
                par();
                groups("k_had_quant_h_d", qa, {B(bXh), B(bXhI8), B(bXhSc)}, N, 1, 256);
            }
            ActArgs ca{(uint32_t) N, FS, 0, 0};
            threads("k_act", ca, {B(bHs), B(bActS)}, FS / 4, N);
            gemm("k_gemm_hh_f", B(bActS), wdn, B(bYsh), N, D, FS, FS, D);
        }
        prof("shared exp");
        if (all) {
            if (fastExpI8) {
                expand_had_i8(EG, bWeGU, bWeGUSc, 0, 0, 0, FE, 2 * FE);
                expand_had_i8(EU, bWeGU, bWeGUSc, 0, 0, FE, FE, 2 * FE);
                expand_had_i8(EDN, bWeDN, bWeDNSc, 0);
            } else {
                expand(EG, bWeGU, 0, 0, 0, 0, FE, 2 * FE);
                expand(EU, bWeGU, 0, 0, 0, FE, FE, 2 * FE);
                expand(EDN, bWeDN, 0);
            }
        }
        if (gpuRoute) {
            prof("expand exp");
            groups("k_prefill_route", pra, {B(bRL), B(bWg), B(bExP), B(bExCnt)}, N, 1, 32);
            groups("k_prefill_tiles", pra, {B(bExCnt), B(bExOff), B(bTile), B(bIndir)}, 1, 1, NE);
            threads("k_prefill_scatter", pra, {B(bExP), B(bExOff), B(bIdx), B(bSlot)}, NU, N);
            prof("route gpu");
        } else {
            commit();
            if (routerCb && !inflight.empty()) wait_for(routerCb);
            prof("expand exp");
        }
    }
    if (gpuRoute) {
        if (direct) {
            MvCArgs c1{D, D, FE, FE};
            fc(0, 0, EG.segs[0].fmt);
            groups_indirect("k_mv_c", c1, {B(EG.buf, EG.segs[0].off), B(bXh), B(bHe), B(bDummy), B(bTile), B(bIdx)}, bIndir, 32, 32);
            fc(0, 3, EU.segs[0].fmt);
            groups_indirect("k_mv_c", c1, {B(EU.buf, EU.segs[0].off), B(bXh), B(bHe), B(bAe), B(bTile), B(bIdx)}, bIndir, 32, 32);
            prof("exp gemm gu");
            MvCArgs c2{FE, FE, D, D};
            fc(0, 0, EDN.segs[0].fmt);
            groups_indirect("k_mv_c", c2, {B(EDN.buf, EDN.segs[0].off), B(bAe), B(bYe), B(bDummy), B(bTile), B(bSelf)}, bIndir, 48, 32);
            prof("exp gemm dn");
        } else if (useFusedQ) {
            GatherArgs ga{nSlots, D, 0, 0};
            threads("k_gather", ga, {B(bIdx), B(bXh), B(bXs)}, D / 8, nSlots);
            prof("exp gather");
            GemmEArgs g1{FE, D, D, FE};
            fc(0, 0, EG.segs[0].fmt);
            groups_indirect("k_gemm_moe_q_gu", g1,
                            {B(bXs), B(EG.buf, EG.segs[0].off), B(EU.buf, EU.segs[0].off), B(bAe), B(bTile)}, bIndir, 0, 128);
            prof("exp gemm gu");
            GemmEArgs g2{D, FE, FE, D};
            fc(0, 0, EDN.segs[0].fmt);
            groups_indirect("k_gemm_moe_q_dn", g2,
                            {B(bAe), B(EDN.buf, EDN.segs[0].off), B(bYe), B(bTile)}, bIndir, 16, 128);
            prof("exp gemm dn");
        } else if (fastExpI8) {
            id<MTLBuffer> guQ = usePersist ? L.guI8 : bWeGU;
            id<MTLBuffer> guS = usePersist ? L.guSc : bWeGUSc;
            id<MTLBuffer> dnQ = usePersist ? L.dnI8 : bWeDN;
            id<MTLBuffer> dnS = usePersist ? L.dnSc : bWeDNSc;
            GatherArgs ga{nSlots, D, 0, 0};
            threads("k_gather_i8", ga, {B(bIdx), B(bXhI8), B(bXhSc), B(bXsI8), B(bXsSc)}, D / 8, nSlots);
            prof("exp gather");
            GemmEArgs g1{2 * FE, D, D, 2 * FE};
            groups_indirect("k_gemm_moe_i8", g1, {B(bXsI8), B(bXsSc), B(guQ), B(guS), B(bHe), B(bTile)}, bIndir, 0, 128);
            prof("exp gemm gu");
            ActArgs ea{nSlots, FE, 0, 0};
            groups("k_act_i8", ea, {B(bHe), B(bAeI8), B(bAeSc)}, nSlots, 1, 128);
            prof("exp act");
            GemmEArgs g2{D, FE, FE, D};
            groups_indirect("k_gemm_moe_i8", g2, {B(bAeI8), B(bAeSc), B(dnQ), B(dnS), B(bYe), B(bTile)}, bIndir, 16, 128);
            prof("exp gemm dn");
        } else {
            GatherArgs ga{nSlots, D, 0, 0};
            threads("k_gather", ga, {B(bIdx), B(bXh), B(bXs)}, D / 8, nSlots);
            prof("exp gather");
            GemmEArgs g1{2 * FE, D, D, 2 * FE};
            groups_indirect("k_gemm_moe", g1, {B(bXs), B(bWeGU), B(bHe), B(bTile)}, bIndir, 0, 128);
            prof("exp gemm gu");
            ActArgs ea{nSlots, FE, 0, 0};
            threads("k_act", ea, {B(bHe), B(bAe)}, FE / 4, nSlots);
            prof("exp act");
            GemmEArgs g2{D, FE, FE, D};
            groups_indirect("k_gemm_moe", g2, {B(bAe), B(bWeDN), B(bYe), B(bTile)}, bIndir, 16, 128);
            prof("exp gemm dn");
        }
        MergeArgs ma{(uint32_t) N, 0, 0, 0};
        threads((useFusedQ && !direct) ? "k_moe_merge_h" : "k_moe_merge", ma, {B(bYe), B(bYsh), B(bSlot), B(bWg), B(bA)}, D / 4, N);
        if (dumpF) dump("ffn_moe_logits", il, B(bRL), NE, NE + 1, N, false);
        return;
    }

    // CPU routing fallback (medium batches when the experts are expanded per layer, or QW_ROUTE/QW_CPU_ROUTE)
    const float * RL = (const float *) bRL.contents;
    float * wg = (float *) bWg.contents;
    int32_t * slot = (int32_t *) bSlot.contents;
    std::vector<int32_t> & ex = routeEx;
    ex.resize((size_t) N * NU);
    int32_t * exP = ex.data();
    const size_t per = 64;
    const float * forced = nullptr;
    if (dumpF && routeRef.count(il) && routeRef[il].size() >= (size_t) (fwdPos0 + N) * NE) forced = routeRef[il].data() + (size_t) fwdPos0 * NE;
    dispatch_apply(((size_t) N + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
        std::vector<int32_t> ix(NE);
        for (size_t n = ci * per; n < std::min((size_t) N, (ci + 1) * per); ++n) {
            const float * l = RL + n * (NE + 1);
            for (uint32_t e = 0; e < NE; ++e) ix[e] = (int32_t) e;
            std::partial_sort(ix.begin(), ix.begin() + NU, ix.end(), [l](int32_t x, int32_t y) { return l[x] != l[y] ? l[x] > l[y] : x < y; });
            if (forced) {
                const float * fl = forced + n * NE;
                for (uint32_t e = 0; e < NE; ++e) ix[e] = (int32_t) e;
                std::partial_sort(ix.begin(), ix.begin() + NU, ix.end(), [fl](int32_t x, int32_t y) { return fl[x] != fl[y] ? fl[x] > fl[y] : x < y; });
            }
            float mx = l[ix[0]], sum = 0, p[16];
            for (uint32_t k = 0; k < NU; ++k) { p[k] = expf(l[ix[k]] - mx); sum += p[k]; }
            for (uint32_t k = 0; k < NU; ++k) { wg[n * (NU + 4) + k] = p[k] / sum; exP[n * NU + k] = ix[k]; }
            wg[n * (NU + 4) + NU] = 1.0f / (1.0f + expf(-l[NE]));
        }
    });
    // rows sorted by expert; a tile / chunk is (expert, first slot, slots)
    std::vector<int32_t> cnt(NE, 0), start(NE, 0);
    for (size_t i = 0; i < nSlots; ++i) ++cnt[exP[i]];
    int32_t * tile = (int32_t *) bTile.contents;
    uint32_t nTiles = 0, at = 0;
    for (uint32_t e = 0; e < NE; ++e) {
        start[e] = (int32_t) at;
        for (uint32_t o = 0; o < (uint32_t) cnt[e]; o += step) {
            tile[nTiles * 4] = (int32_t) e;
            tile[nTiles * 4 + 1] = (int32_t) (at + o);
            tile[nTiles * 4 + 2] = (int32_t) std::min(step, (uint32_t) cnt[e] - o);
            ++nTiles;
        }
        at += (uint32_t) cnt[e];
    }
    int32_t * idx = (int32_t *) bIdx.contents;
    for (int n = 0; n < N; ++n)
        for (uint32_t k = 0; k < NU; ++k) {
            const int32_t s = start[exP[(size_t) n * NU + k]]++;
            idx[s] = n;
            slot[(size_t) n * NU + k] = s;
        }
    if (direct) {
        int32_t * self = (int32_t *) bSelf.contents;
        for (uint32_t i = 0; i < nSlots; ++i) self[i] = (int32_t) i;
        prof("route cpu");
        MvCArgs c1{D, D, FE, FE};
        fc(0, 0, EG.segs[0].fmt);
        groups("k_mv_c", c1, {B(EG.buf, EG.segs[0].off), B(bXh), B(bHe), B(bDummy), B(bTile), B(bIdx)}, FE / 2, nTiles, 32);
        fc(0, 3, EU.segs[0].fmt);
        groups("k_mv_c", c1, {B(EU.buf, EU.segs[0].off), B(bXh), B(bHe), B(bAe), B(bTile), B(bIdx)}, FE / 2, nTiles, 32);
        prof("exp gemm gu");
        MvCArgs c2{FE, FE, D, D};
        fc(0, 0, EDN.segs[0].fmt);
        groups("k_mv_c", c2, {B(EDN.buf, EDN.segs[0].off), B(bAe), B(bYe), B(bDummy), B(bTile), B(bSelf)}, D / 2, nTiles, 32);
        prof("exp gemm dn");
    } else if (useFusedQ) {
        prof("route cpu");
        GatherArgs ga{nSlots, D, 0, 0};
        threads("k_gather", ga, {B(bIdx), B(bXh), B(bXs)}, D / 8, nSlots);
        prof("exp gather");
        GemmEArgs g1{FE, D, D, FE};
        fc(0, 0, EG.segs[0].fmt);
        groups("k_gemm_moe_q_gu", g1,
               {B(bXs), B(EG.buf, EG.segs[0].off), B(EU.buf, EU.segs[0].off), B(bAe), B(bTile)}, FE / 64, nTiles, 128);
        prof("exp gemm gu");
        GemmEArgs g2{D, FE, FE, D};
        fc(0, 0, EDN.segs[0].fmt);
        groups("k_gemm_moe_q_dn", g2,
               {B(bAe), B(EDN.buf, EDN.segs[0].off), B(bYe), B(bTile)}, D / 128, nTiles, 128);
        prof("exp gemm dn");
    } else if (fastExpI8) {
        id<MTLBuffer> guQ = usePersist ? L.guI8 : bWeGU;
        id<MTLBuffer> guS = usePersist ? L.guSc : bWeGUSc;
        id<MTLBuffer> dnQ = usePersist ? L.dnI8 : bWeDN;
        id<MTLBuffer> dnS = usePersist ? L.dnSc : bWeDNSc;
        if (!usePersist && !all)
            for (uint32_t e = 0; e < NE; ++e) {
                if (!cnt[e]) continue;
                expand_had_i8(EG, bWeGU, bWeGUSc, e * FE, FE, e * 2 * FE);
                expand_had_i8(EU, bWeGU, bWeGUSc, e * FE, FE, e * 2 * FE + FE);
                expand_had_i8(EDN, bWeDN, bWeDNSc, e * D, D, e * D);
            }
        prof("route cpu");
        GatherArgs ga{nSlots, D, 0, 0};
        threads("k_gather_i8", ga, {B(bIdx), B(bXhI8), B(bXhSc), B(bXsI8), B(bXsSc)}, D / 8, nSlots);
        prof("exp gather");
        GemmEArgs g1{2 * FE, D, D, 2 * FE};
        groups("k_gemm_moe_i8", g1, {B(bXsI8), B(bXsSc), B(guQ), B(guS), B(bHe), B(bTile)}, (2 * FE + 127) / 128, nTiles, 128);
        prof("exp gemm gu");
        ActArgs ea{nSlots, FE, 0, 0};
        groups("k_act_i8", ea, {B(bHe), B(bAeI8), B(bAeSc)}, nSlots, 1, 128);
        prof("exp act");
        GemmEArgs g2{D, FE, FE, D};
        groups("k_gemm_moe_i8", g2, {B(bAeI8), B(bAeSc), B(dnQ), B(dnS), B(bYe), B(bTile)}, (D + 127) / 128, nTiles, 128);
        prof("exp gemm dn");
    } else {
        if (!all)
            for (uint32_t e = 0; e < NE; ++e) {
                if (!cnt[e]) continue;
                expand(EG, bWeGU, 0, e * FE, FE, e * 2 * FE);
                expand(EU, bWeGU, 0, e * FE, FE, e * 2 * FE + FE);
                expand(EDN, bWeDN, 0, e * D, D, e * D);
            }
        prof("route cpu");
        GatherArgs ga{nSlots, D, 0, 0};
        threads("k_gather", ga, {B(bIdx), B(bXh), B(bXs)}, D / 8, nSlots);
        prof("exp gather");
        GemmEArgs g1{2 * FE, D, D, 2 * FE};
        groups("k_gemm_moe", g1, {B(bXs), B(bWeGU), B(bHe), B(bTile)}, (2 * FE + 127) / 128, nTiles, 128);
        prof("exp gemm gu");
        ActArgs ea{nSlots, FE, 0, 0};
        threads("k_act", ea, {B(bHe), B(bAe)}, FE / 4, nSlots);
        prof("exp act");
        GemmEArgs g2{D, FE, FE, D};
        groups("k_gemm_moe", g2, {B(bAe), B(bWeDN), B(bYe), B(bTile)}, (D + 127) / 128, nTiles, 128);
        prof("exp gemm dn");
    }
    MergeArgs ma{(uint32_t) N, 0, 0, 0};
    threads((useFusedQ && !direct) ? "k_moe_merge_h" : "k_moe_merge", ma, {B(bYe), B(bYsh), B(bSlot), B(bWg), B(bA)}, D / 4, N);
    if (dumpF) dump("ffn_moe_logits", il, B(bRL), NE, NE + 1, N, false);
}

// one block: [n-gram embeddings] mixer -> delta-net or attention -> mixer -> experts.  The block outputs are
// added to the residual lazily (see `pending`).
void EngineImpl::layer(const LayerW & L, int il, const int32_t * toks, int N, int pos0) {
    wfCur = 0;
    if (il == hp.pleLayer) {
        tag = "ple";
        ple(L, toks, N, pos0);
        prof("ple");
        if (dumpF) dump("ple_gate", il, B(bPG), hp.HC, hp.HC, N, false);
    }
    tag = "mixa";
    mixer(L.DIa, L.UPa, B(L.small, L.oNa * 4), N);
    prof("mixer");
    tag = L.attn ? "attn" : "gdn";
    if (dumpF) dump("hc_mixed", il, B(bXf), D, D, N, false);
    if (!L.attn) {
        const B S(bS, (size_t) L.gi * GV * hp.DS * 4), snap(bSnap, (size_t) L.gi * GV * hp.DS * 4);
        if (dec) {
            mv(N, 0, L.IN, B(bXh), D, B(bP), GIN);
            const B CQ(bCQr, (size_t) L.gi * HSLOTS * GC * 4), GB(bGBr, (size_t) L.gi * HSLOTS * 2 * hp.GVH * 4);
            gdn_front(L, N, pos0, B(bP), GIN, CQ, GB, (uint32_t) pos0, HSLOTS - 1);
            GdnArgs ga{(uint32_t) (passR + N), (uint32_t) gdnPos, HSLOTS - 1, (uint32_t) (passR + passTrue), (uint32_t) passR, GV,
                       1.0f / sqrtf((float) hp.DS), 0};
            groups("k_gdn", ga, {CQ, GB, S, B(bO), snap}, hp.DS / gcol, hp.GVH, 32);
        } else {
            // (not overlapped with the history store: next to it k_gdn runs almost twice as long)
            if (N >= denseI8Min && L.IN.i8) {
                XArgs qa{(uint32_t) N, D, 0, 0, 0, 0, 0, 0};
                groups("k_had_quant_h_d", qa, {B(bXh), B(bXhI8), B(bXhSc)}, N, 1, 256);
                gemm_i8(B(bXhI8), B(bXhSc), L.IN, B(bP), N, D, GIN);
            } else {
                gemm("k_gemm_hh_f", B(bXh), fp16(L.IN), B(bP), N, GIN, D, D, GIN);
            }
            prof("gemm in");
            gdn_front(L, N, pos0, B(bP), GIN, B(bCQ), B(bGB), 0, 0xffffffffu);
            prof("gdn front");
            // the chunks end before the snapshot, which only k_gdn takes
            const uint32_t limit = snapAt > 0 ? (uint32_t) snapAt - 1 : (uint32_t) N;
            const uint32_t nChunks = limit / 64;
            const uint32_t nFull = nChunks * 64;
            if (nChunks >= 2) {
                GdnChunkArgs ca{nChunks, GV, 1.0f / sqrtf((float) hp.DS), 0};
                groups("k_gdn_chunk_prep", ca, {B(bCQ), B(bGB), B(bGdnU), B(bGdnW), B(bGdnKt), B(bGdnQt), B(bGdnM), B(bGdnG)}, nChunks, hp.GVH, 128);
                prof("gdn prep");
                groups("k_gdn_chunk_recur", ca, {B(bGdnU), B(bGdnW), B(bGdnKt), B(bGdnQt), B(bGdnM), B(bGdnG), S, B(bO)}, 4, hp.GVH, 128);
                prof("gdn recur");
            }
            const uint32_t done = nChunks >= 2 ? nFull : 0;
            if (done < (uint32_t) N) {
                const uint32_t rem = (uint32_t) N - done;
                const uint32_t remSnap = snapAt > (int) done ? (uint32_t) (snapAt - (int) done) : 0;
                GdnArgs ga{rem, done, 0xffffffffu, rem, 0, GV, 1.0f / sqrtf((float) hp.DS), remSnap};
                groups("k_gdn", ga, {B(bCQ), B(bGB), S, B(bO, (size_t) done * GV * 4), snap}, hp.DS / gcol, hp.GVH, 32);
            }
        }
        GPostArgs pa{(uint32_t) N, GIN, GC, GV, hp.eps, 0, 0, 0};
        const bool fusePostI8 = !dec && N >= denseI8Min && L.OUT.i8 && !dumpF;
        if (fusePostI8) {
            groups("k_gdn_post_i8", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bOhI8), B(bOhSc)}, N, 1, 256);
            prof("gdn post+had");
        } else {
            groups("k_gdn_post", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bOh)}, hp.GVH, N, 32);
            prof("gdn post");
        }
        if (dumpF) dump("final_output", il, B(bOh), GV, GV, N, true);
        if (dec) mv(N, 0, L.OUT, B(bOh), DQ, B(bA), D);
        else if (fusePostI8) gemm_i8(B(bOhI8), B(bOhSc), L.OUT, B(bA), N, DQ, D);
        else if (N >= denseI8Min && L.OUT.i8) {
            XArgs qa{(uint32_t) N, DQ, 0, 0, 0, 0, 0, 0};
            groups("k_had_quant_h_4096", qa, {B(bOh), B(bOhI8), B(bOhSc)}, N, 1, 256);
            gemm_i8(B(bOhI8), B(bOhSc), L.OUT, B(bA), N, DQ, D);
        } else gemm("k_gemm_hh_f", B(bOh), fp16(L.OUT), B(bA), N, D, DQ, DQ, D);
    } else {
        attention(L, N, pos0, il);
        prof("attention");
        if (dumpF) dump("attn_gated", il, B(bOh), DQ, DQ, N, true);
        if (dec) mv(N, 0, L.OUT, B(bOh), DQ, B(bA), D);
        else if (N >= denseI8Min && L.OUT.i8) {
            XArgs qa{(uint32_t) N, DQ, 0, 0, 0, 0, 0, 0};
            groups("k_had_quant_h_4096", qa, {B(bOh), B(bOhI8), B(bOhSc)}, N, 1, 256);
            gemm_i8(B(bOhI8), B(bOhSc), L.OUT, B(bA), N, DQ, D);
        } else gemm("k_gemm_hh_f", B(bOh), fp16(L.OUT), B(bA), N, D, DQ, DQ, D);
    }
    pending = true;
    prof("gemm out");
    if (dumpF) {
        dump(L.attn ? "attn_out" : "linear_attn_out", il, B(bA), D, D, N, false);
        combine(N);
        dump("hc_combine", il, B(bR), W, W, N, false);
    }
    tag = "mixf";
    mixer(L.DIf, L.UPf, B(L.small, L.oNf * 4), N);
    prof("mixer");
    tag = "exp";
    if (dumpF) dump("hc_mixed", il, B(bXf), D, D, N, false);
    experts(L, N, il);
    pending = true;
    prof("experts");
    if (dumpF) {
        dump("ffn_out", il, B(bA), D, D, N, false);
        combine(N);
        dump("l_last", il, B(bR), W, W, N, false);
    }
}

// decode: a generation pass of N <= BMAX tokens, of which the first nTrue are certain and the rest drafts;
// the delta-net state first replays the accepted tokens of the previous pass (gdnPos .. pos0 - 1).
void EngineImpl::forward(const int32_t * toks, int N, int pos0, bool wantLogits, bool decode, int nTrue, int snapN) {
    ensure_kv(pos0 + N);
    fwdPos0 = pos0;
    dec = decode;
    snapAt = decode ? 0 : snapN;
    passR = dec ? pos0 - gdnPos : 0;
    passTrue = nTrue;
    if (dec && (N > BMAX || passR < 0 || passR + N > HSLOTS)) throw std::runtime_error("engine: internal error (replay window)");
    if (!dec && gdnPos != pos0) throw std::runtime_error("engine: internal error (batch after an unsettled pass)");
    profT = now_s();
    const double profT0 = profT;
    // the residual starts as HC copies of the token embedding
    {
        float * r = (float *) bRes.contents;
        float * e = (float *) bXf.contents;
        embed_rows(toks, N, e);
        const uint32_t d = D, hc = hp.HC;
        dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
            for (uint32_t s = 0; s < hc; ++s) memcpy(r + (n * hc + s) * d, e + n * d, d * 4);
        });
    }
    ple_rows(toks, N, pos0, (float *) bPleF.contents);
    fill_rope(toks, pos0, N);
    pending = false;
    prof("embed");
    if (dumpF) dump("ple_embd", -1, B(bPleF), D, D, N, false);

    for (int il = 0; il < hp.nLayers; ++il) {
        layer(layers[il], il, toks, N, pos0);
        if (dec && commitEvery && il % commitEvery == commitEvery - 1) flush(false);
    }
    // the head has its own mixer in place of an output norm
    wfCur = 0;
    tag = "head";
    mixer(hDI, hUP, B(bHeadNorm), N);
    if (dumpF) dump("result_norm", -1, B(bXf), D, D, N, false);
    if (dec) mv(N, 0, head, B(bXh), D, B(bLogits), hp.vocab);
    else if (wantLogits) mv(1, 0, head, B(bXh, (size_t) (N - 1) * D * 2), D, B(bLogits), hp.vocab);
    prof("head");
    const double tEnc = now_s();
    flush(true);
    if (dec && getenv("QW_TIME")) fprintf(stderr, "[time] pass: encode %.2f ms, wait %.2f ms\n", (tEnc - profT0) * 1e3, (now_s() - tEnc) * 1e3);
    gdnPos = pos0 + (dec ? nTrue : N);
    if (dumpF && wantLogits) dump("result_output_last", -1, B(bLogits), hp.vocab, hp.vocab, 1, false);

    if (dec) {
        memcpy(hTail.data(), bRes.contents, (size_t) N * W * 4);
        passPos = pos0; passN = N; curRow = nTrue - 1;
        for (int i = 0; i < N; ++i) passTok[i] = toks[i];
        return;
    }
    // a batch: the draft block's cache needs every position.  Row n pairs the embedding of token n with the
    // residual streams after position n - 1.
    if (hasMtp) {
        const LayerW & M = layers[hp.nLayers];
        wfCur = 0;
        tag = "mtp";
        if (pos0 > 0) memcpy(bMHin.contents, hTail.data() + (size_t) curRow * W, (size_t) W * 4);
        else memset(bMHin.contents, 0, (size_t) W * 4);
        embed_rows(toks, N, (float *) bPleF.contents);
        MtpInArgs ia{(uint32_t) N, hp.eps, 1, 0};
        groups("d_mtp_in", ia, {B(bPleF), B(bRes), B(bMHin), B(M.small, M.oEN * 4), B(M.small, M.oHN * 4), B(bG)}, hp.HC, N, D / 4);
        gemm("k_gemm_hh_f", B(bG), fp16(M.EH), B(bPKey), N * hp.HC, D, 2 * D, 2 * D, D);
        bR = bPKey;
        mixer(M.DIa, M.UPa, B(M.small, M.oNa * 4), N);
        attention(M, N, pos0, hp.nLayers, true);
        bR = bRes;
        flush(true);
        prof("mtp");
    }
    // snapshot inside the batch (the rings still hold what the positions after it need)
    if (snapN > 0 && N - snapN <= HSLOTS - hp.NCONV && N - snapN + (hp.pleKern - 1) * hp.pleGram <= PSLOTS)
        make_checkpoint(pos0 + snapN, (const float *) bSnap.contents, (const float *) bRes.contents + (size_t) (snapN - 1) * W, nullptr);
    memcpy(hTail.data(), (const float *) bRes.contents + (size_t) (N - 1) * W, (size_t) W * 4);
    passPos = pos0 + N - 1; passN = 1; curRow = 0;
    passTok[0] = toks[N - 1];
    mtpPos = pos0 + N;
}

void EngineImpl::ple_row_slot(const Slot & sl, int32_t tok, int pos, float * dst) {
    const uint8_t * base = pleEmbd->data;
    const uint32_t type = pleEmbd->type;
    const size_t pd = hp.pleDim;
    int64_t ctx[4];
    ctx[0] = tok < 0 ? hp.pleImage : tok;
    bool cut = false;
    for (int s = 1; s < hp.pleGram; ++s) {
        const int p = pos - s;
        int64_t t = (cut || p < 0) ? -1 : sl.seq[p];
        if (p >= 0 && t < 0) t = hp.pleImage;
        cut = cut || p < 0 || t == hp.pleEos;
        ctx[s] = cut ? hp.pleEos : t;
    }
    for (int g = 2; g <= hp.pleGram; ++g) {
        uint64_t mixed = (uint64_t) ctx[0] * hp.pleMul[0];
        for (int j = 1; j < g; ++j) mixed ^= (uint64_t) ctx[j] * hp.pleMul[j];
        for (int k = 0; k < hp.plePer; ++k) {
            const int hi = (g - 2) * hp.plePer + k;
            const size_t row = (size_t) (mixed % hp.pleVoc[hi] + hp.pleOff[hi]);
            dequant_range(type, base, row * pd, (row + 1) * pd, dst + (size_t) hi * pd);
        }
    }
}

// Batched decode across B >= 2 independent settled GPU slots (1 token per slot per pass).
// Amortizes all dense, mixer, router, shared-expert, coalesced-MoE, and output-head weight reads across
// all B sequences in one GPU pass while keeping single-stream B == 1 completely untouched.
void EngineImpl::forward_batch(const int * sids, const int32_t * toks, int Bn) {
    const int KP = hp.KP, TOPP = hp.TOPP;
    int pos[BMAX];
    RPos nextRp[BMAX];
    int maxPool = 0;
    for (int b = 0; b < Bn; ++b) {
        Slot & sl = batchSlots[sids[b]];
        pos[b] = (int) sl.seq.size();
        if (pos[b] >= opt.max_ctx) throw std::runtime_error("engine: context is full");
        if (toks[b] < 0 || toks[b] >= hp.vocab) throw std::runtime_error("engine: step_batch() takes vocabulary tokens only");
        ensure_kv_slot(sl, pos[b] + 1);
        sl.finishedStop = false;
        const int32_t rp = sl.spos.empty() ? 0 : sl.spos.back().after;
        nextRp[b] = RPos{rp, rp, rp, rp + 1};
        if (pos[b] + 1 >= (TOPP + 1) * KP) maxPool = std::max(maxPool, (pos[b] + 1) / KP);
    }

    // Pre-size bScore before encoding so no mid-pass flush occurs
    const int maxLdS = maxPool > 0 ? ((maxPool + 3) & ~3) : 0;
    if (maxLdS > 0 && (!bScore || bScore.length < (size_t) Bn * maxLdS * 4)) {
        flush(true);
        drop_buf(bScore);
        bScore = new_buf((size_t) Bn * maxLdS * 4 * 5 / 4 + 65536);
        rset_commit();
    }

    dec = true;
    bR = bRes;
    pending = false;
    snapAt = 0;

    // 1. Embeddings -> bRes (and save raw embeddings + prior residuals for lightweight MTP KV update)
    {
        float * r = (float *) bRes.contents;
        float * e = (float *) bXf.contents;
        embed_rows(toks, Bn, e);
        if (hasMtp) {
            memcpy(bMEmb.contents, e, (size_t) Bn * D * 4);
            float * mh = (float *) bMHin.contents;
            for (int b = 0; b < Bn; ++b) {
                const Slot & sl = batchSlots[sids[b]];
                memcpy(mh + (size_t) b * W, sl.hTail.data() + (size_t) sl.curRow * W, (size_t) W * 4);
            }
        }
        for (int b = 0; b < Bn; ++b)
            for (uint32_t s = 0; s < (uint32_t) hp.HC; ++s)
                memcpy(r + ((size_t) b * hp.HC + s) * D, e + (size_t) b * D, (size_t) D * 4);
    }

    // 2. Per-slot PLE n-gram embeddings
    {
        float * pf = (float *) bPleF.contents;
        for (int b = 0; b < Bn; ++b) ple_row_slot(batchSlots[sids[b]], toks[b], pos[b], pf + (size_t) b * D);
    }

    // 3. Per-slot RoPE tables (bRope[b] for token pos[b]; bRopeP[b] when pos[b] completes a KP-token block)
    {
        const int half = hp.ropeDims / 2;
        double freq[64];
        for (int i = 0; i < half; ++i) freq[i] = pow((double) hp.ropeBase, -(double) i / half);
        float * rope = (float *) bRope.contents;
        float * ropeP = (float *) bRopeP.contents;
        auto fill_one = [&](float * dst, const RPos & v) {
            for (int i = 0; i < half; ++i) {
                const int ax = i % 3;
                const int32_t p = ax == 1 && i < 3 * hp.ropeSec[1] ? v.h : ax == 2 && i < 3 * hp.ropeSec[2] ? v.w : v.t;
                const double th = (double) p * freq[i];
                double sn, cs;
                __sincos(th, &sn, &cs);
                dst[2 * i] = (float) cs;
                dst[2 * i + 1] = (float) sn;
            }
        };
        for (int b = 0; b < Bn; ++b) {
            fill_one(rope + (size_t) b * 2 * half, nextRp[b]);
            if ((pos[b] + 1) % KP == 0) {
                const int blkStart = pos[b] - (KP - 1);
                const RPos & pv = (blkStart < pos[b]) ? batchSlots[sids[b]].spos[blkStart] : nextRp[b];
                fill_one(ropeP + (size_t) b * 2 * half, pv);
            }
        }
    }

    // Helper for batched attention (also reused for MTP kvOnly update)
    auto batch_attention = [&](const LayerW & L, bool kvOnly) {
        mv(Bn, 0, L.IN, B(bXh), D, B(bP), AIN);
        par();
        mv(Bn, 0, L.IQK, B(bXh), D, B(bPI), IQW);
        // k_attn_prep + k_idx_prep across all Bn slots concurrently
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            if (b > 0) par();
            APrepArgs a{1u, (uint32_t) pos[b], AIN, 0, 1.0f / sqrtf((float) hp.DH), hp.eps, 0, 0};
            groups("k_attn_prep", a,
                   {B(bP, (size_t) b * AIN * 4), B(L.small, L.oQN * 4), B(L.small, L.oKN * 4),
                    B(bRope, (size_t) b * hp.ropeDims * 4), B(bQG, (size_t) b * DQ * 2),
                    B(sl.kvK[L.ai]), B(sl.kvV[L.ai])},
                   hp.NH + 2 * hp.NKV, 1, 32);
            par();
            IdxArgs ia{1u, (uint32_t) pos[b], IQW, hp.eps};
            groups("k_idx_prep", ia,
                   {B(bPI, (size_t) b * IQW * 4), B(L.small, L.oIQN * 4),
                    B(bRope, (size_t) b * hp.ropeDims * 4), B(bQI, (size_t) b * hp.IH * hp.ID * 2),
                    B(sl.kvI[L.ai])},
                   hp.IH + 1, 1, 32);
        }
        // k_idx_pool for any slot completing a KP-token block
        bool firstPool = true;
        for (int b = 0; b < Bn; ++b) {
            if ((pos[b] + 1) % KP != 0) continue;
            Slot & sl = batchSlots[sids[b]];
            if (!firstPool) par();
            firstPool = false;
            PoolArgs pa{(uint32_t) (pos[b] / KP), 1u, hp.eps, 0};
            groups("k_idx_pool", pa,
                   {B(sl.kvI[L.ai]), B(L.small, L.oIKN * 4), B(bRopeP, (size_t) b * hp.ropeDims * 4), B(sl.kvP[L.ai])},
                   1, 1, 32);
        }
        if (kvOnly) return;

        // Indexer score + top-k for sparse slots
        bool anySparse = false;
        bool firstScore = true;
        for (int b = 0; b < Bn; ++b) {
            if (pos[b] + 1 < (TOPP + 1) * KP) continue;
            anySparse = true;
            Slot & sl = batchSlots[sids[b]];
            const int nPool = (pos[b] + 1) / KP;
            if (!firstScore) par();
            firstScore = false;
            ScoreArgs sa{0u, 1u, (uint32_t) nPool, (uint32_t) maxLdS, 1.0f / sqrtf((float) hp.ID), 0, 0, 0};
            groups("k_idx_score_dec", sa,
                   {B(bQI, (size_t) b * hp.IH * hp.ID * 2), B(sl.kvP[L.ai]), B(bScore, (size_t) b * maxLdS * 4)},
                   nPool, 1, 32);
        }
        if (anySparse) {
            bool firstTopk = true;
            for (int b = 0; b < Bn; ++b) {
                if (pos[b] + 1 < (TOPP + 1) * KP) continue;
                if (!firstTopk) par();
                firstTopk = false;
                RankArgs ra{(uint32_t) pos[b], 0u, (uint32_t) maxLdS, 0u};
                groups("d_idx_topk_fast", ra,
                       {B(bScore, (size_t) b * maxLdS * 4), B(bSelP, (size_t) b * TOPP * 4)},
                       1, 1, 1024);
            }
        }

        // GQA attention score -> softmax -> output (concurrent across all Bn slots at each stage)
        const uint32_t attnLdS = (uint32_t) (TOPP * KP + KP + 4);
        const size_t scStride = (size_t) hp.NH * attnLdS * 4;
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            const uint32_t isDense = (pos[b] + 1 < (TOPP + 1) * KP) ? 1u : 0u;
            DAttnArgs da{1u, (uint32_t) pos[b], isDense, AIN, DQ, attnLdS, 0, 0};
            if (b > 0) par();
            groups("d_attn_score_gqa", da,
                   {B(bQG, (size_t) b * DQ * 2), B(sl.kvK[L.ai]), B(bSelP, (size_t) b * TOPP * 4), B(bSc, (size_t) b * scStride)},
                   std::min<size_t>(attnLdS - 4, (size_t) pos[b] + 1), hp.NKV, 32);
        }
        for (int b = 0; b < Bn; ++b) {
            const uint32_t isDense = (pos[b] + 1 < (TOPP + 1) * KP) ? 1u : 0u;
            DAttnArgs da{1u, (uint32_t) pos[b], isDense, AIN, DQ, attnLdS, 0, 0};
            if (b > 0) par();
            groups("d_attn_soft", da, {B(bSc, (size_t) b * scStride)}, hp.NH, 1, 32);
        }
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            const uint32_t isDense = (pos[b] + 1 < (TOPP + 1) * KP) ? 1u : 0u;
            DAttnArgs da{1u, (uint32_t) pos[b], isDense, AIN, DQ, attnLdS, 0, 0};
            if (b > 0) par();
            groups("d_attn_out_gqa", da,
                   {B(bSc, (size_t) b * scStride), B(sl.kvV[L.ai]), B(bSelP, (size_t) b * TOPP * 4),
                    B(bP, (size_t) b * AIN * 4), B(bOh, (size_t) b * DQ * 2)},
                   hp.DH / 8, (size_t) hp.NKV * 2, 32);
        }
    };

    // 4. All 40 transformer layers
    for (int il = 0; il < hp.nLayers; ++il) {
        const LayerW & L = layers[il];
        wfCur = 0;
        if (il == hp.pleLayer) {
            tag = "ple";
            combine(Bn);
            XArgs xa{(uint32_t) Bn, D, 0, (uint32_t) Bn, 0, 0, 0, 0};
            threads("k_f2h", xa, {B(bPleF), B(bPleE)}, D / 4, Bn);
            gemm("k_gemm_hh_f", B(bPleE), fp16(L.PK), B(bPKey), Bn, W, D, D, W);
            gemm("k_gemm_hh_f", B(bPleE), fp16(L.PV), B(bPVal), Bn, D, D, D, D);
            PleArgs ga{(uint32_t) Bn, 0u, hp.eps, 0};
            groups("k_ple_gate", ga,
                   {B(bPKey), B(bPVal), B(bR), B(L.small, L.oPk * 4), B(L.small, L.oPq * 4), B(L.small, L.oPc * 4), B(bPG), B(bPN)},
                   hp.HC, Bn, 32);
            for (int b = 0; b < Bn; ++b) {
                Slot & sl = batchSlots[sids[b]];
                if (b > 0) par();
                PleArgs pa{1u, (uint32_t) pos[b], hp.eps, 0};
                threads("k_ple_apply", pa,
                        {B(bPVal, (size_t) b * D * 4), B(bPG, (size_t) b * hp.HC * 4), B(bPN, (size_t) b * W * 4),
                         B(sl.bPleHist), B(L.small, L.oPw * 4), B(bR, (size_t) b * W * 4)},
                        W / 4, 1);
                par();
                PleHistArgs ha{1u, (uint32_t) pos[b], 0u, 0};
                threads("k_ple_hist", ha, {B(bPN, (size_t) b * W * 4), B(sl.bPleHist)}, W / 4, 1);
            }
        }

        tag = "mixa";
        mixer(L.DIa, L.UPa, B(L.small, L.oNa * 4), Bn);
        tag = L.attn ? "attn" : "gdn";
        if (!L.attn) {
            mv(Bn, 0, L.IN, B(bXh), D, B(bP), GIN);
            GatesArgs gga{(uint32_t) Bn, GIN, GC + GV, 0u, 0xffffffffu, 0, 0, 0};
            threads("k_gdn_gates", gga, {B(bP), B(L.small, L.oDt * 4), B(L.small, L.oA * 4), B(bGB)}, hp.GVH, Bn);
            const size_t ho = (size_t) L.gi * HSLOTS * GC * 4;
            const size_t so = (size_t) L.gi * GV * hp.DS * 4;
            for (int b = 0; b < Bn; ++b) {
                Slot & sl = batchSlots[sids[b]];
                par();
                GPrepArgs pa{1u, pos[b], GIN, (uint32_t) b, 0xffffffffu, hp.eps, 0, 0};
                groups("k_gdn_prep", pa, {B(bP, (size_t) b * GIN * 4), B(L.small, L.oConv * 4), B(sl.bHist, ho), B(bCQ)},
                       GC / hp.DS, 1, 32);
                par();
                HistArgs ha{1u, (uint32_t) pos[b], GIN, 0u};
                threads("k_hist_store", ha, {B(bP, (size_t) b * GIN * 4), B(sl.bHist, ho)}, GC / 4, 1);
            }
            for (int b = 0; b < Bn; ++b) {
                Slot & sl = batchSlots[sids[b]];
                if (b > 0) par();
                GdnArgs ga{1u, (uint32_t) b, 0xffffffffu, 1u, 0u, GV, 1.0f / sqrtf((float) hp.DS), 0u};
                groups("k_gdn", ga, {B(bCQ), B(bGB), B(sl.bS, so), B(bO, (size_t) b * GV * 4), B(bSnap, so)},
                       hp.DS / gcol, hp.GVH, 32);
            }
            GPostArgs pa{(uint32_t) Bn, GIN, GC, GV, hp.eps, 0, 0, 0};
            groups("k_gdn_post", pa, {B(bO), B(bP), B(L.small, L.oSN * 4), B(bOh)}, hp.GVH, Bn, 32);
            mv(Bn, 0, L.OUT, B(bOh), DQ, B(bA), D);
        } else {
            batch_attention(L, false);
            mv(Bn, 0, L.OUT, B(bOh), DQ, B(bA), D);
        }
        pending = true;

        tag = "mixf";
        mixer(L.DIf, L.UPf, B(L.small, L.oNf * 4), Bn);
        tag = "exp";
        experts(L, Bn, il);
        pending = true;
        if (commitEvery && il % commitEvery == commitEvery - 1) flush(false);
    }

    // 5. Final head mixer + batched output logits (also commits final layer bA into bRes)
    wfCur = 0;
    tag = "head";
    mixer(hDI, hUP, B(bHeadNorm), Bn);
    mv(Bn, 0, head, B(bXh), D, B(bLogits), hp.vocab);

    // 6. Lightweight KV-only MTP update so every slot's mtpPos stays 100% synchronized when B drops back to 1
    if (hasMtp) {
        const LayerW & M = layers[hp.nLayers];
        wfCur = 0;
        tag = "mtp";
        MtpInArgs ia{(uint32_t) Bn, hp.eps, 0, 0};
        groups("d_mtp_in", ia, {B(bMEmb), B(bMHin), B(bMHin), B(M.small, M.oEN * 4), B(M.small, M.oHN * 4), B(bMX)}, hp.HC, Bn, D / 4);
        for (int b = 0; b < Bn; ++b) {
            if (b > 0) par();
            mv(hp.HC, 0, M.EH, B(bMX, (size_t) b * hp.HC * 2 * D * 2), 2 * D, B(bMRes, (size_t) b * W * 4), D);
        }
        bR = bMRes;
        pending = false;
        mixer(M.DIa, M.UPa, B(M.small, M.oNa * 4), Bn);
        batch_attention(M, true);
        bR = bRes;
    }

    flush(true);

    // 7. Commit per-slot residuals and sequence tails
    const float * resP = (const float *) bRes.contents;
    for (int b = 0; b < Bn; ++b) {
        Slot & sl = batchSlots[sids[b]];
        memcpy(sl.hTail.data(), resP + (size_t) b * W, (size_t) W * 4);
        sl.seq.push_back(toks[b]);
        sl.spos.push_back(nextRp[b]);
        sl.gdnPos = pos[b] + 1;
        sl.mtpPos = pos[b] + 1;
        sl.passPos = pos[b];
        sl.passN = 1;
        sl.curRow = 0;
        sl.passTok[0] = toks[b];
    }
}

void EngineImpl::step_batch(const int * sids, const int32_t * toks, int n) {
    if (n <= 0) return;
    if (n == 1) {
        select_slot(sids[0]);
        append(toks[0]);
        return;
    }
    if (n > BMAX) throw std::runtime_error("engine: batch size exceeds BMAX");
    @autoreleasepool {
        touch_use();
        // Ensure every participating slot is settled before entering batched decode
        for (int i = 0; i < n; ++i) {
            const int s = sids[i];
            const bool need = (s == activeSlot) ? (gdnPos != (int) seq.size())
                                                : (batchSlots[s].gdnPos != (int) batchSlots[s].seq.size());
            if (need) settle_slot(s);
        }
        save_active_to_slot(activeSlot);
        forward_batch(sids, toks, n);
        load_active_from_slot(activeSlot);
    }
}

// ----------------------------------------------------------------------------------------------------
// prompt cache
// ----------------------------------------------------------------------------------------------------
void EngineImpl::save_checkpoint(bool promptEnd, bool pinned, bool saveLogits) {
    const int pos = (int) seq.size();
    if (pos == 0 || gdnPos != pos) return;
    make_checkpoint(pos, (const float *) bS.contents, hTail.data() + (size_t) curRow * W,
                    (promptEnd || saveLogits) ? logits() : nullptr, promptEnd, pinned);
}

// Snapshot at `pos`: delta-net states S, the residual streams h after position pos - 1 and, for a prompt
// end, the logits.  What the convolutions need of the positions before `pos` must still be in the rings.
void EngineImpl::make_checkpoint(int pos, const float * S, const float * h, const float * lg, bool promptEnd, bool pinned) {
    bool keepPinned = pinned;
    for (size_t i = 0; i < ckpts.size();) {
        if (ckpts[i].pos == pos) {
            keepPinned = keepPinned || ckpts[i].pinned;
            ckpts.erase(ckpts.begin() + i);
        } else {
            ++i;
        }
    }
    Checkpoint c;
    c.pos = pos;
    c.promptEnd = promptEnd;
    c.pinned = keepPinned;
    const size_t ns = (size_t) nGdn * GV * hp.DS;
    c.S.resize(ns);
    float * dst = c.S.data();
    const int ng = nGdn;
    dispatch_apply(ng, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t per = ns / ng;
        memcpy(dst + i * per, S + i * per, per * 4);
    });
    const int nh = hp.NCONV - 1;
    c.hist.resize((size_t) nGdn * nh * GC);
    const float * H = (const float *) bHist.contents;
    for (int g = 0; g < nGdn; ++g)
        for (int j = 0; j < nh; ++j) {
            const int p = pos - nh + j;
            float * d = c.hist.data() + ((size_t) g * nh + j) * GC;
            if (p >= 0) memcpy(d, H + ((size_t) g * HSLOTS + (p & (HSLOTS - 1))) * GC, GC * 4);
            else memset(d, 0, GC * 4);
        }
    const int np = (hp.pleKern - 1) * hp.pleGram;
    c.ple.resize((size_t) np * W);
    const float * PH = (const float *) bPleHist.contents;
    for (int j = 0; j < np; ++j) {
        const int p = pos - np + j;
        if (p >= 0) memcpy(c.ple.data() + (size_t) j * W, PH + (size_t) (p & (PSLOTS - 1)) * W, (size_t) W * 4);
    }
    c.h.assign(h, h + W);
    if (lg) c.logits.assign(lg, lg + hp.vocab);
    ckpts.push_back(std::move(c));
    std::sort(ckpts.begin(), ckpts.end(), [](const Checkpoint & a, const Checkpoint & b) { return a.pos < b.pos; });
    // bound memory (about 65 MB each): keep the newest two and pinned prefix boundaries, thin out the rest
    while ((int) ckpts.size() > ckptMax) {
        size_t victim = ckpts.size();
        int best = INT32_MAX;
        for (size_t i = 0; i + 2 < ckpts.size(); ++i) {
            if (ckpts[i].pinned) continue;
            const int gap = ckpts[i].pos - (i ? ckpts[i - 1].pos : 0);
            if (gap < best) { best = gap; victim = i; }
        }
        if (victim == ckpts.size()) {
            for (size_t i = 0; i + 2 < ckpts.size(); ++i) {
                const int gap = ckpts[i].pos - (i ? ckpts[i - 1].pos : 0);
                if (gap < best) { best = gap; victim = i; }
            }
        }
        if (victim < ckpts.size()) ckpts.erase(ckpts.begin() + victim);
        else break;
    }
}

// restore the newest checkpoint at or below maxPos; false if there is none
bool EngineImpl::restore_checkpoint(int maxPos, bool needLogits) {
    int best = -1;
    for (int i = (int) ckpts.size() - 1; i >= 0; --i) {
        if (ckpts[i].pos > maxPos) continue;
        if (needLogits && (ckpts[i].pos != maxPos || ckpts[i].logits.empty())) break;
        best = i;
        break;
    }
    if (best < 0) return false;
    flush(true);
    const Checkpoint & c = ckpts[best];
    const size_t ns = c.S.size();
    float * S = (float *) bS.contents;
    const float * src = c.S.data();
    dispatch_apply(nGdn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        const size_t per = ns / nGdn;
        memcpy(S + i * per, src + i * per, per * 4);
    });
    const int nh = hp.NCONV - 1;
    float * H = (float *) bHist.contents;
    for (int g = 0; g < nGdn; ++g)
        for (int j = 0; j < nh; ++j) {
            const int p = c.pos - nh + j;
            if (p >= 0) memcpy(H + ((size_t) g * HSLOTS + (p & (HSLOTS - 1))) * GC, c.hist.data() + ((size_t) g * nh + j) * GC, GC * 4);
        }
    const int np = (hp.pleKern - 1) * hp.pleGram;
    float * PH = (float *) bPleHist.contents;
    for (int j = 0; j < np; ++j) {
        const int p = c.pos - np + j;
        if (p >= 0) memcpy(PH + (size_t) (p & (PSLOTS - 1)) * W, c.ple.data() + (size_t) j * W, (size_t) W * 4);
    }
    seq.resize(c.pos);
    spos.resize(c.pos);
    ngLast.clear();
    ngIndexed = 0;
    gdnPos = c.pos;
    mtpPos = c.pos;
    passPos = c.pos - 1; passN = 1; curRow = 0;
    passTok[0] = seq.back();
    memcpy(hTail.data(), c.h.data(), (size_t) W * 4);
    if (needLogits) memcpy(bLogits.contents, c.logits.data(), c.logits.size() * 4);
    pending = false;
    ckpts.erase(ckpts.begin() + best + 1, ckpts.end());
    return true;
}

// Draft block on n rows at positions pos0..: row i pairs the embedding of toks[i] with h[i] (the residual
// streams after the previous position).  Every row refreshes the block's caches; with `full` the rows run
// the whole block and the last one the draft head: its argmax is returned and its residual streams (the
// h of a following draft) are left in row n - 1 of bMRes.
int32_t EngineImpl::mtp_run(const float * h, const int32_t * toks, int n, int pos0, bool full) {
    const LayerW & M = layers[hp.nLayers];
    ensure_kv(pos0 + n);
    const bool wasDec = dec;
    dec = true;
    tag = "mtp";
    embed_rows(toks, n, (float *) bMEmb.contents);
    memmove(bMHin.contents, h, (size_t) n * W * 4);
    fill_rope(toks, pos0, n);
    MtpInArgs ia{(uint32_t) n, hp.eps, 0, 0};
    groups("d_mtp_in", ia, {B(bMEmb), B(bMHin), B(bMHin), B(M.small, M.oEN * 4), B(M.small, M.oHN * 4), B(bMX)}, hp.HC, n, D / 4);
    for (int i = 0; i < n; ++i)
        mv(hp.HC, 0, M.EH, B(bMX, (size_t) i * hp.HC * 2 * D * 2), 2 * D, B(bMRes, (size_t) i * W * 4), D);
    bR = bMRes;
    pending = false;
    int32_t out = -1;
    if (!full) {
        mixer(M.DIa, M.UPa, B(M.small, M.oNa * 4), n);
        attention(M, n, pos0, hp.nLayers, true);
        flush(true);
    } else {
        layer(M, hp.nLayers, toks, n, pos0);
        tag = "mtph";
        mixer(M.hDI, M.hUP, B(M.small, M.oHeadN * 4), n);
        mv(1, 0, headDraft, B(bXh, (size_t) (n - 1) * D * 2), D, B(bDraft), hp.vocab);
        const uint32_t nch = ((uint32_t) hp.vocab + 1023u) / 1024u;
        ArgProbArgs ap{(uint32_t) hp.vocab, nch, 0, 0};
        groups("k_argmax_prob_part", ap, {B(bDraft), B(bArgPart)}, nch, 1, 32);
        groups("k_argmax_prob_fin", ap, {B(bArgPart), B(bArgTok), B(bArgProb)}, 1, 1, 32);
        flush(true);
        draftProb = *(const float *) bArgProb.contents;
        out = (int32_t) (*(const uint32_t *) bArgTok.contents);
    }
    bR = bRes;
    dec = wasDec;
    return out;
}

// Bring the recurrent state up to the end of the sequence: replay accepted drafts into the delta-net
// state and give the draft block's cache the true inputs of those positions.
void EngineImpl::settle() {
    const int pos = (int) seq.size();
    const int R = pos - gdnPos;
    for (int il = 0; il < hp.nLayers && R > 0; ++il) {
        const LayerW & L = layers[il];
        if (L.attn) continue;
        const B CQ(bCQr, (size_t) L.gi * HSLOTS * GC * 4), GB(bGBr, (size_t) L.gi * HSLOTS * 2 * hp.GVH * 4);
        GdnArgs ga{(uint32_t) R, (uint32_t) gdnPos, HSLOTS - 1, (uint32_t) R, (uint32_t) R, GV, 1.0f, 0};
        groups("k_gdn", ga, {CQ, GB, B(bS, (size_t) L.gi * GV * hp.DS * 4), B(bO), B(bSnap, (size_t) L.gi * GV * hp.DS * 4)}, hp.DS / gcol, hp.GVH, 32);
    }
    flush(true);
    mtp_catch_up(nullptr, false);
    gdnPos = pos;
}

// Give the draft block the true inputs of the positions it has not seen yet (accepted drafts of the last
// pass): row p pairs token p with the residual after p - 1.  With `next` the token about to be appended
// is added as the last row, and with `full` its draft successor is returned.
int32_t EngineImpl::mtp_catch_up(const int32_t * next, bool full) {
    const int pos = (int) seq.size();
    if (!hasMtp) return -1;
    std::vector<float> hin((size_t) (BMAX + 1) * W, 0.0f);
    int32_t mt[BMAX + 1];
    int nr = 0;
    const int p0 = mtpPos;
    if (pos + (next ? 1 : 0) - p0 > BMAX) throw std::runtime_error("engine: internal error (draft block backlog)");
    for (int p = p0; p < pos + (next ? 1 : 0); ++p) {
        const int row = p - 1 - passPos;
        if (p > 0) {
            if (row < 0 || row >= passN) throw std::runtime_error("engine: internal error (draft block catch-up)");
            memcpy(hin.data() + (size_t) nr * W, hTail.data() + (size_t) row * W, (size_t) W * 4);
        }
        mt[nr++] = p < pos ? seq[p] : *next;
    }
    if (nr == 0) return -1;
    int off = 0;
    while (nr - off > 4) {
        mtp_run(hin.data() + (size_t) off * W, mt + off, 4, p0 + off, false);
        off += 4;
    }
    const int32_t d = mtp_run(hin.data() + (size_t) off * W, mt + off, nr - off, p0 + off, full);
    mtpPos = p0 + nr;
    return d;
}

// y[b][r - rFrom] (op)= <W_r, x_b> for rows [rFrom, rFrom + rCount) of W and Bn right-hand sides.  mode 0 stores
// f32, 1 adds, 3 stores silu(aux[b][r]) * <W_r, x_b> as halves, 4 stores f32 and silu(. / HC) as halves in aux.
void EngineImpl::mv(int Bn, int mode, const Mat & Wm, B x, uint32_t ldx, B y, uint32_t ldy, B aux, uint32_t rFrom, uint32_t rCount) {
    if (rCount == 0) rCount = Wm.rows - rFrom;
    MvArgs a{Wm.K, ldx, ldy, 0};
    bool first = true;
    for (const Seg & sg : Wm.segs) {
        const uint32_t lo = std::max(sg.row0, rFrom), hi = std::min(sg.row0 + sg.rows, rFrom + rCount);
        if (lo >= hi) continue;
        const B w(Wm.buf, sg.off + (size_t) (lo - sg.row0) * fmt_row_bytes(sg.fmt, Wm.K));
        const size_t rel = lo - rFrom;       // outputs start at the row rFrom
        fc(Bn, mode, sg.fmt);
        // long rows: one thread per 32 weights (a short loop per thread matters more than the thread count)
        const bool wide = (int) Wm.K >= wideK && Wm.K % 1024 == 0;
        const char * kn = wide ? "d_mv_w" : "d_mv";
        const size_t gx = wide ? hi - lo : (hi - lo) / mvr, nt = wide ? Wm.K / 32 : 32;
        if (!first) par();                   // segments write disjoint rows
        first = false;
        if (mode == 3) groups(kn, a, {w, x, B(aux.buf, aux.off + rel * 4), B(y.buf, y.off + rel * 2)}, gx, 1, nt);
        else groups(kn, a, {w, x, B(y.buf, y.off + rel * 4), B(aux.buf, mode == 4 ? aux.off + rel * 2 : aux.off)}, gx, 1, nt);
    }
}

void EngineImpl::prof_report(const char * what, int n) {
    if (!profOn) return;
    double tot = 0;
    for (auto & kv : profAcc) tot += kv.second;
    fprintf(stderr, "[prof] %s: %d tokens, %.1f ms\n", what, n, tot * 1e3);
    std::vector<std::pair<double, std::string>> v;
    for (auto & kv : profAcc) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (auto & e : v) fprintf(stderr, "[prof]   %-14s %8.2f ms  %5.1f%%\n", e.second.c_str(), e.first * 1e3, 100 * e.first / tot);
    profAcc.clear();
}

// ----------------------------------------------------------------------------------------------------
bool EngineImpl::set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) {
    if (tokens.empty()) throw std::runtime_error("engine: empty prompt");
    if ((int) tokens.size() > opt.max_ctx) throw std::runtime_error("engine: prompt exceeds the context limit");
    @autoreleasepool {
    touch_use();
    const double t0 = now_s();
    flush(true);
    expire_stash();
    tm = EngineTimings{};
    const int hintSplit = promptSplitHint;
    promptSplitHint = 0;

    struct MatchInfo {
        size_t common = 0;
        size_t usable = 0;
        int ckIdx = -1;
        bool exactLogits = false;
        bool beyond = false;   // session has a promptEnd checkpoint strictly past `usable` (live diverged branch)
    };
    auto eval_match = [&](const std::vector<int32_t> & sq, const std::vector<Checkpoint> & cks) -> MatchInfo {
        MatchInfo m;
        while (m.common < sq.size() && m.common < tokens.size() && sq[m.common] == tokens[m.common]) ++m.common;
        if (m.common == tokens.size()) {
            for (int i = (int) cks.size() - 1; i >= 0; --i) {
                if (cks[i].pos == (int) m.common && !cks[i].logits.empty()) {
                    m.usable = m.common;
                    m.ckIdx = i;
                    m.exactLogits = true;
                    break;
                }
            }
        }
        if (m.ckIdx < 0 && m.common > 0) {
            const int lim = (int) std::min(m.common, tokens.size() - 1);
            for (int i = (int) cks.size() - 1; i >= 0; --i) {
                if (cks[i].pos <= lim) {
                    m.usable = (size_t) cks[i].pos;
                    m.ckIdx = i;
                    break;
                }
            }
        }
        if (m.ckIdx >= 0) {
            for (const auto & ck : cks) {
                if (ck.promptEnd && ck.pos > (int) m.usable) { m.beyond = true; break; }
            }
        }
        return m;
    };

    MatchInfo act = eval_match(seq, ckpts);
    size_t bestCommon = std::min(act.common, tokens.size() - 1);
    if (hintSplit > 0) bestCommon = std::max(bestCommon, (size_t) std::min<int>(hintSplit, (int) tokens.size() - 1));

    // Check other live/idle GPU slots for a better usable prefix match (non-destructive cross-slot prefix fork)
    int bestSlotIdx = -1;
    MatchInfo bestSlotMatch;
    for (int s = 0; s < maxBatchSlots; ++s) {
        if (s == activeSlot || !batchSlots[s].allocated || batchSlots[s].seq.empty()) continue;
        MatchInfo sm = eval_match(batchSlots[s].seq, batchSlots[s].ckpts);
        bestCommon = std::max(bestCommon, std::min(sm.common, tokens.size() - 1));
        const size_t curBest = bestSlotIdx >= 0 ? bestSlotMatch.usable : act.usable;
        const bool curExact = bestSlotIdx >= 0 ? bestSlotMatch.exactLogits : act.exactLogits;
        if (sm.usable > curBest || (sm.usable == curBest && sm.exactLogits && !curExact)) {
            bestSlotIdx = s;
            bestSlotMatch = sm;
        }
    }

    // Check stashed sessions for a better usable prefix match (and track longest common prefix across all sessions
    // so we can pin a checkpoint at shared system-prompt / repo-context boundaries).
    size_t bestIdx = stashes.size();
    MatchInfo bestSt;
    for (size_t i = 0; i < stashes.size(); ++i) {
        MatchInfo st = eval_match(stashes[i].seq, stashes[i].ckpts);
        bestCommon = std::max(bestCommon, std::min(st.common, tokens.size() - 1));
        const size_t curBest = bestIdx < stashes.size() ? bestSt.usable
                             : (bestSlotIdx >= 0 ? bestSlotMatch.usable : act.usable);
        const bool curExact = bestIdx < stashes.size() ? bestSt.exactLogits
                            : (bestSlotIdx >= 0 ? bestSlotMatch.exactLogits : act.exactLogits);
        if (st.usable > curBest || (st.usable == curBest && st.exactLogits && !curExact)) {
            bestIdx = i;
            bestSt = st;
        }
    }

    if (bestIdx < stashes.size()) {
        const double tr = now_s();
        SavedSession target = std::move(stashes[bestIdx]);
        stashes.erase(stashes.begin() + (ptrdiff_t) bestIdx);
        if (!seq.empty()) stash_active();
        if (bestSt.beyond) {
            // Non-destructive fork: clone only [0..usable) and keep `target` intact in stashes
            fork_from_stash(target, (int) bestSt.usable, (int) tokens.size(), bestSt.exactLogits);
            target.lastUsed = now_s();
            stash_insert(std::move(target));
            if (bestSt.exactLogits && seq.size() == tokens.size()) {
                tm.prompt_cached = (int) seq.size();
                tm.prompt_ms = (now_s() - t0) * 1e3;
                return true;
            }
        } else {
            restore_session(std::move(target), (int) tokens.size());
            if (opt.verbose) fprintf(stderr, "engine: restored stashed session (%zu tokens, common prefix %zu, %zu stashed) in %.1f ms\n",
                                     seq.size(), bestSt.common, stashes.size(), (now_s() - tr) * 1e3);
        }
        act = eval_match(seq, ckpts);
    } else if (bestSlotIdx >= 0) {
        if (!seq.empty()) stash_active();
        if (fork_from_slot(batchSlots[bestSlotIdx], (int) bestSlotMatch.usable, (int) tokens.size(), bestSlotMatch.exactLogits)) {
            if (bestSlotMatch.exactLogits && seq.size() == tokens.size()) {
                tm.prompt_cached = (int) seq.size();
                tm.prompt_ms = (now_s() - t0) * 1e3;
                return true;
            }
            act = eval_match(seq, ckpts);
        }
    }

    const size_t common = act.common;
    // the same prompt again (regenerate / resumed yield): the checkpoint carries its logits
    if (common == tokens.size() && act.exactLogits) {
        if (act.beyond) {
            ckpts[act.ckIdx].pinned = true;
            stash_active();
        }
        if (restore_checkpoint((int) common, true)) {
            activeFinishedStop = false;
            tm.prompt_cached = (int) common;
            tm.prompt_ms = (now_s() - t0) * 1e3;
            return true;
        }
    }
    // otherwise at least the last prompt token must be evaluated to produce logits
    const size_t keep = std::min(common, tokens.size() - 1);
    if (keep < seq.size()) {
        const double tr = now_s();
        const size_t had = seq.size();
        if (act.usable == 0) {
            stash_active();
            reset_active();
        } else if (act.beyond) {
            // Active session has a diverged prompt beyond `usable`: stash it intact before rolling back
            ckpts[act.ckIdx].pinned = true;
            stash_active();
            if (!restore_checkpoint((int) keep)) reset_active();
        } else if (!restore_checkpoint((int) keep)) {
            stash_active();
            reset_active();
        }
        if (opt.verbose) fprintf(stderr, "engine: rollback %zu -> %zu tokens (common prefix %zu) in %.1f ms\n",
                                 had, seq.size(), common, (now_s() - tr) * 1e3);
    } else {
        settle();
    }
    const size_t start = seq.size();
    activeFinishedStop = false;
    const int total = (int) (tokens.size() - start);
    tm.prompt_cached = (int) start;
    // Automatically pin a checkpoint at shared un-checkpointed system-prompt / repo-context boundaries
    const int splitPos = (bestCommon > start && bestCommon - start >= 512 && tokens.size() - bestCommon >= 16)
                       ? (int) bestCommon : 0;
    if (total > 0) ensure_kv((int) tokens.size());
    const bool allDecode = getenv("QW_DECALL") != nullptr;      // debugging: the prompt through generation passes
    int done = 0;
    bool afterBatch = false;
    while (done < total) {
        const int pos = (int) seq.size();
        int chunk = total - done;
        if (splitPos > 0 && pos < splitPos) chunk = std::min(chunk, splitPos - pos);
        const bool viaDecode = allDecode || chunk <= 3 * 4;
        const int n = allDecode ? 1 : viaDecode ? std::min(4, chunk) : std::min(NB_, chunk);
        const bool last = done + n == total;
        const double tb = now_s();
        const int32_t * tk = tokens.data() + start + done;
        FILE * const df = dumpF;
        if (allDecode && !last) dumpF = nullptr;
        if (viaDecode) {
            // a short tail: remember the state before it (see TAIL below), also when a batch came first, which
            // then was not the last one and took no snapshot of its own
            if ((done == 0 || afterBatch) && pos > 0 && (ckpts.empty() || ckpts.back().pos != pos)) save_checkpoint(false);
            // the draft block's cache is kept in step by the catch-up before and after
            mtp_catch_up(tk, false);
            forward(tk, n, pos, true, true, n);
        } else {
            // TAIL: chat templates rewrite the last few tokens of a prompt on the next turn (the generation
            // prompt), and the delta-net state cannot be rewound, so the batch that ends the prompt also
            // snapshots the state TAIL tokens before its end
            const int TAIL = 8;
            forward(tk, n, pos, last, false, n, last && n > TAIL ? n - TAIL : 0);
        }
        dumpF = df;
        seq_push(tk, n);
        afterBatch = !viaDecode;
        if (viaDecode) mtp_catch_up(nullptr, false);
        done += n;
        prof_report(viaDecode ? "decode (prompt tail)" : "prefill batch", n);
        if (last) save_checkpoint(true);
        else if (splitPos > 0 && (int) seq.size() == splitPos) save_checkpoint(false, true, false);
        else if (!viaDecode && (ckpts.empty() || (int) seq.size() - ckpts.back().pos >= ckptStride)) save_checkpoint(false);
        if (opt.verbose) fprintf(stderr, "engine: %s %d tokens in %.1f ms\n", viaDecode ? "decoded" : "batch of", n, (now_s() - tb) * 1e3);
        tm.prompt_tokens = done;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        if (!last && progress && !progress(done, total)) return false;
    }
    tm.prompt_ms = (now_s() - t0) * 1e3;
    return true;
    }
}

static inline uint64_t ng_hash4(const int32_t * t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) { h ^= (uint32_t) t[i]; h *= 1099511628211ull; h ^= h >> 29; }
    return h;
}

void EngineImpl::ng_sync() {
    const int NG = 3;
    const int n = (int) seq.size();
    if (n < ngIndexed) { ngLast.clear(); ngIndexed = 0; }
    for (int e = std::max(ngIndexed, NG); e <= n; ++e) {
        if (e > ngIndexed) {
            NgSlot & sl = ngLast[ng_hash4(seq.data() + e - NG, NG)];
            sl.pos[sl.n & 7] = e;
            ++sl.n;
        }
    }
    ngIndexed = n;
}

int EngineImpl::ng_draft(int32_t token, int32_t * out, int maxn) {
    const int NG = 3;
    const int n = (int) seq.size();
    if (maxn <= 0 || n + 1 < 4) return 0;
    ng_sync();
    int32_t tail[NG];
    for (int i = 0; i < NG - 1; ++i) tail[i] = seq[n - (NG - 1) + i];
    tail[NG - 1] = token;
    auto it = ngLast.find(ng_hash4(tail, NG));
    if (it == ngLast.end()) return 0;
    const NgSlot & sl = it->second;
    const int cnt = std::min(sl.n, 8);
    int bestE = -1, bestLen = 0;
    for (int j = 0; j < cnt; ++j) {
        const int e = sl.pos[(sl.n - 1 - j) & 7];       // newest first
        if (e > n || e < NG) continue;
        int len = 0;
        while (len < 32 && e - 1 - len >= 0) {
            const int32_t a = seq[e - 1 - len];
            const int32_t b = len == 0 ? token : seq[n - len];
            if (a != b) break;
            ++len;
        }
        if (len > bestLen) { bestLen = len; bestE = e; }
    }
    if (bestLen < 4 || bestE < 0) return 0;
    const int lim = std::min(maxn, bestLen >= 5 ? maxn : 4);
    int k = 0;
    while (k < lim && bestE + k < n && seq[bestE + k] >= 0) { out[k] = seq[bestE + k]; ++k; }
    return k;
}

void EngineImpl::append(int32_t token) {
    if ((int) seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
    if (token < 0 || token >= hp.vocab) throw std::runtime_error("engine: append() takes vocabulary tokens only");
    touch_use();
    activeFinishedStop = false;
    const int pos = (int) seq.size();
    // a verified draft: its logits are already there
    if (statOn && pos == passPos + curRow + 1 && curRow + 1 < passN && passTok[curRow + 1] != token)
        fprintf(stderr, "[draft] row %d p=%.3f rejected\n", curRow + 1, passProb[curRow + 1]);
    if (pos == passPos + curRow + 1 && curRow + 1 < passN && passTok[curRow + 1] == token) {
        ++curRow;
        ++statAccepted;
        ++statAc[curRow];
        if (!passLookup) drAcc[curRow] += 1.0;      // the odds are those of the draft block's own drafts
        if (statOn) fprintf(stderr, "[draft] row %d p=%.3f accepted\n", curRow, passProb[curRow]);
        seq_push(&token, 1);
        return;
    }
    @autoreleasepool {
        int32_t toks[BMAX];
        toks[0] = token;
        int n = 1;
        const int room = std::min(opt.max_ctx - pos, BMAX);
        // Zero-draft-cost verbatim context burst (e.g. code copying/editing): when context matches >= 4 tokens
        // across the recent occurrence ring and yields >= 3 continuations, skip the full MTP draft block and
        // verify up to BMAX-1 (11) tokens in one pass.
        int ngK = (ngOn && opt.draft > 0 && room >= 4) ? ng_draft(token, toks + 1, room - 1) : 0;
        ngK = ngK >= 11 ? 11 : ngK >= 7 ? 7 : ngK >= 3 ? 3 : 0;
        profT = now_s();
        if (ngK >= 3) {
            if (hasMtp) mtp_catch_up(&token, false);
            for (int k = 1; k <= ngK; ++k) { passProb[k] = 1.0f; ++statDr[k]; }
            n += ngK;
            const double tDraft = now_s() - profT;
            const double tp = now_s();
            forward(toks, n, pos, true, true, 1);
            passLookup = true;
            lastPassMs = 0;                 // not a pass of the draft block: keep it out of its yield and cost averages
            if (getenv("QW_TIME")) fprintf(stderr, "[time] append (ngram): %d rows, catchup %.2f ms, pass %.2f ms\n", n, tDraft * 1e3, (now_s() - tp) * 1e3);
            if (profOn) profAcc["draft"] += tDraft;
            ++statPasses;
            statDrafted += n - 1;
            prof_report("pass", n);
        } else {
            int nDraft = hasMtp ? std::max(0, std::min({opt.draft, 3, room - 1})) : 0;
            // now and then a pass with a single draft, so that the cost of the further ones stays measured
            if (nDraft > 1 && statPasses % 16 == 5 && !getenv("QW_DRAFT_MIN")) nDraft = 1;
            // the draft block first sees the true inputs up to this token, then drafts its successors
            // (the first draft is always worth its cost; later ones only while the chain is likely to hold)
            int32_t d = mtp_catch_up(&token, nDraft > 0);
            float joint = 1.0f;
            for (int k = 1; k < BMAX; ++k) { drPred[k] *= 0.98; drAcc[k] *= 0.98; }
            if (lastPassMs > 0 && pos == passPos + curRow + 1) {      // the last pass gave curRow + 1 tokens
                emaPassMs += 0.05 * (lastPassMs - emaPassMs);
                emaYield += 0.05 * (curRow + 1 - emaYield);
            }
            const double tAppend = now_s();
            const float minOdds = getenv("QW_DRAFT_MIN") ? draftMin : (float) (draftCostMs * emaYield / emaPassMs);
            const double rate = emaYield / emaPassMs;       // tokens per millisecond at the moment
            const bool fixedMin = getenv("QW_DRAFT_MIN") != nullptr;
            for (int k = 1; k < BMAX; ++k) drPredIn[k] *= 0.98;
            while (nDraft > 0 && d >= 0) {
                // the draft just computed goes into the pass if its row is likely to pay for itself
                // (the first one always does: its evaluation came with the cache update)
                const float jn = joint * draftProb;
                if (n > 1 && !fixedMin && jn * draft_odds_in(n) < (float) (std::max(0.3, draftCostMs - emaMtpMs) * rate)) break;
                passProb[n] = draftProb;
                ++statDr[n];
                drPredIn[n] += jn;
                toks[n++] = d;
                joint = jn;
                // another draft costs its evaluation and a row
                if (n > nDraft || joint * draft_odds(n) < minOdds) break;
                drPred[n] += joint;
                const double tm0 = now_s();
                d = mtp_run((const float *) bMRes.contents, &toks[n - 1], 1, pos + n - 1, true);
                emaMtpMs += 0.1 * ((now_s() - tm0) * 1e3 - emaMtpMs);
            }
            const double tDraft = now_s() - profT;
            const double tp = now_s();
            forward(toks, n, pos, true, true, 1);
            passLookup = false;
            if (getenv("QW_TIME")) fprintf(stderr, "[time] append: %d rows, drafting %.2f ms, pass %.2f ms\n", n, tDraft * 1e3, (now_s() - tp) * 1e3);
            if (profOn) profAcc["draft"] += tDraft;
            lastPassMs = (now_s() - tAppend) * 1e3;
            emaRows[n] = nRows[n] ? emaRows[n] + 0.1 * (lastPassMs - emaRows[n]) : lastPassMs;
            ++nRows[n];
            // what a draft beyond the first costs, from the passes seen so far
            if (nRows[2] >= 2) {
                double c = 0;
                for (int k = 3; k <= 4; ++k)
                    if (nRows[k] >= 3) c = std::max(c, (emaRows[k] - emaRows[2]) / (k - 2));
                if (c > 0) draftCostMs = std::max(0.5, c);
            }
            ++statPasses;
            statDrafted += n - 1;
            prof_report("pass", n);
        }
    }
    seq_push(&token, 1);
}

// ----------------------------------------------------------------------------------------------------
EngineImpl::EngineImpl(const GGUF & gguf, const EngineOptions & o) : opt(o) {
    profOn = getenv("QW_PROF") != nullptr;
    skipKey = getenv("QW_SKIP");
    statOn = getenv("QW_STATS") != nullptr;
    if (getenv("QW_DRAFT_MIN")) draftMin = (float) atof(getenv("QW_DRAFT_MIN"));
    if (getenv("QW_RANKMAX")) rankMax = atoi(getenv("QW_RANKMAX"));
    if (getenv("QW_COAL_MIN")) coalMin = atoi(getenv("QW_COAL_MIN"));
    if (getenv("QW_WIDEK")) wideK = atoi(getenv("QW_WIDEK"));
    if (getenv("QW_DIRECTMAX")) directMax = atoi(getenv("QW_DIRECTMAX"));
    if (getenv("QW_COMMIT")) commitEvery = atoi(getenv("QW_COMMIT"));
    concOn = getenv("QW_SERIAL") == nullptr;
    mixF32 = getenv("QW_MIX32") != nullptr;
    fastExpI8 = !opt.precise && getenv("QW_FP16_EXP") == nullptr;
    if (getenv("QW_GCOL")) {
        gcol = atoi(getenv("QW_GCOL"));
        if (gcol < 4 || gcol % 4 != 0 || 128 % gcol != 0)
            throw std::runtime_error("engine: QW_GCOL must be a multiple of 4 dividing 128");
    }
    if (getenv("QW_MVR")) mvr = atoi(getenv("QW_MVR"));
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("engine: no Metal device");
    queue = [dev newCommandQueue];
    {
        MTLResidencySetDescriptor * d = [MTLResidencySetDescriptor new];
        d.label = @"qwen4";
        d.initialCapacity = 2048;
        NSError * err = nil;
        rset = [dev newResidencySetWithDescriptor:d error:&err];
        if (rset) [queue addResidencySet:rset];
        else if (opt.verbose) fprintf(stderr, "engine: no residency set (%s)\n", err.localizedDescription.UTF8String);
    }
    load_hparams(gguf);
    build_library();
    load_weights(gguf);
    weightGpuBytes = (size_t) [dev currentAllocatedSize];
    alloc_state();
    // warm up: build the pipelines and fault in the scratch buffers so the first request is not slow
    {
        const double t0 = now_s();
        std::vector<int32_t> warm(96);
        for (size_t i = 0; i < warm.size(); ++i) warm[i] = (int32_t) (1000 + 37 * i);
        const bool p = profOn;
        profOn = false;
        ngOn = false;
        set_prompt(warm, nullptr);
        for (int i = 0; i < 6; ++i) append(warm[i]);
        for (int n : {4, 3, 2}) {
            std::vector<int32_t> w2(warm.begin(), warm.begin() + n);
            set_prompt(w2, nullptr);
            for (int i = 0; i < 3; ++i) append(warm[i]);
            reset();
        }
        if (opt.draft > 0) {
            for (int n : {8, BMAX}) {
                forward(warm.data(), n, 0, true, true, n);
                reset();
            }
        }
        // Pre-compile long-context decode top-K pipeline so first >2K decode token pays zero shader compile latency
        pipe("d_idx_topk_fast");
        // Drafting pays while the chance that a draft is accepted exceeds what it costs relative to a pass.
        // Measure both on this machine.
        if (hasMtp && opt.draft > 0 && !getenv("QW_DRAFT_MIN")) {
            set_prompt(warm, nullptr);
            const int userDraft = opt.draft;
            int k = 0;
            auto time_append = [&](int nd) {
                opt.draft = nd;
                draftMin = 0.0f;
                double best = 1e9;
                for (int rep = 0; rep < 4; ++rep) {
                    const long before = statPasses;
                    const double t = now_s();
                    append(warm[40 + k++]);
                    if (statPasses > before) best = std::min(best, now_s() - t);
                }
                return best;
            };
            const double t1 = time_append(0), t2 = time_append(1), t4 = time_append(3);
            opt.draft = userDraft;
            draftCostMs = std::max(0.5, (t4 - t2) / 2.0 * 1e3);
            emaPassMs = t2 * 1e3;
            emaYield = 1.8;
            lastPassMs = 0;
            for (int k = 0; k < BMAX; ++k) drPred[k] = drAcc[k] = drPredIn[k] = 0;
            for (int k = 0; k <= BMAX; ++k) { emaRows[k] = 0; nRows[k] = 0; }
            draftMin = 0.5f;
            if (opt.verbose) fprintf(stderr, "engine: pass %.1f ms, with one draft %.1f ms, +%.1f ms per further draft\n", t1 * 1e3, t2 * 1e3, draftCostMs);
            reset();
        }
        statPasses = statDrafted = statAccepted = 0;
        for (int i = 0; i < BMAX; ++i) statDr[i] = statAc[i] = 0;
        ngOn = true;
        profOn = p;
        if (opt.verbose) fprintf(stderr, "engine: warm-up %.2fs\n", now_s() - t0);
    }
    if (const char * df = getenv("QW_DUMP")) dumpF = fopen(df, "wb");
    if (const char * rf = getenv("QW_ROUTE")) {
        // validation: take the expert choices from the router logits of a reference dump, so that near-ties in the router do not hide other differences
        FILE * f = fopen(rf, "rb");
        int32_t nl;
        while (f && fread(&nl, 4, 1, f) == 1) {
            std::string nm(nl, 0);
            int32_t nd; int64_t d[4];
            if (fread(&nm[0], 1, nl, f) != (size_t) nl || fread(&nd, 4, 1, f) != 1 || fread(d, 8, 4, f) != 4) break;
            const size_t n = (size_t) (d[0] * d[1] * d[2] * d[3]);
            if (nm.rfind("ffn_moe_logits-", 0) == 0) {
                // a prompt evaluated in several parts has one record per part
                std::vector<float> & v = routeRef[atoi(nm.c_str() + 15)];
                const size_t had = v.size();
                v.resize(had + n);
                if (fread(v.data() + had, 4, n, f) != n) break;
            } else {
                fseek(f, (long) n * 4, SEEK_CUR);
            }
        }
        if (f) fclose(f);
    }
    touch_use();
    if (rset) {
        // warm-keeping workload: a small GEMM on its own queue and buffers
        id<MTLCommandQueue> hbQueue = [dev newCommandQueue];
        id<MTLComputePipelineState> hbPipe = pipe("k_gemm_hh_f");
        static const uint32_t hn = 256, hm = 512, hk = 2304;
        id<MTLBuffer> hbB = [dev newBufferWithLength:hn * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbA = [dev newBufferWithLength:hm * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbC = [dev newBufferWithLength:hn * hm * 4 options:MTLResourceStorageModeShared];
        heartbeat = std::thread([this, hbQueue, hbPipe, hbB, hbA, hbC] {
            int tick = 0;
            while (!hbStop.load()) {
                const double idle = now_s() - lastUse.load();
                const bool active = opt.keep_wired_s <= 0 || idle < (double) opt.keep_wired_s;
                if (active && tick % 5 == 0) {
                    std::lock_guard<std::mutex> lk(rsetMu);
                    [rset requestResidency];
                }
                // after idling the GPU drops to a low power state and the next batch runs ~2x slower for a
                // few hundred milliseconds; a tiny periodic workload prevents that
                if (idle > 0.05 && idle < (double) opt.keep_warm_s) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> c = [hbQueue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        [e setComputePipelineState:hbPipe];
                        GemmArgs a{hn, hm, hk, hk, hm, 0, 0, 0};
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:hbB offset:0 atIndex:1];
                        [e setBuffer:hbA offset:0 atIndex:2];
                        [e setBuffer:hbC offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(hm / 64, hn / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                        [c commit];
                    }
                }
                ++tick;
                usleep(100 * 1000);
            }
            if (opt.verbose && statPasses)
                fprintf(stderr, "engine: draft cost %.2f ms, pass %.2f ms for %.2f tokens, odds %.2f %.2f %.2f; rows 1-4: %.1f %.1f %.1f %.1f ms\n", draftCostMs,
                        emaPassMs, emaYield, draft_odds(1), draft_odds(2), draft_odds(3), emaRows[1], emaRows[2], emaRows[3], emaRows[4]);
            if (opt.verbose && statPasses)
                fprintf(stderr, "engine: %ld passes, %ld drafted, %ld accepted (by draft position: %ld/%ld %ld/%ld %ld/%ld)\n", statPasses,
                        statDrafted, statAccepted, statAc[1], statDr[1], statAc[2], statDr[2], statAc[3], statDr[3]);
        });
    }
}


std::unique_ptr<Engine> Engine::create(const GGUF & gguf, const EngineOptions & opt) {
    @autoreleasepool {
        return std::make_unique<EngineImpl>(gguf, opt);
    }
}

}  // namespace qw
