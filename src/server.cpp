#include "server.h"

#include "chat.h"
#include "engine.h"
#include "gguf.h"
#include "sampler.h"
#include "tokenizer.h"
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

namespace qw {

namespace {

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------------------------
// errors / JSON helpers
// ---------------------------------------------------------------------------------------------

struct HttpError : std::runtime_error {
    int status;
    const char * type;
    HttpError(int status_, const char * type_, const std::string & msg) : std::runtime_error(msg), status(status_), type(type_) {}
};

[[noreturn]] void bad_request(const std::string & msg) { throw HttpError(400, "invalid_request_error", msg); }

std::string dumps(const ojson & j) { return j.dump(-1, ' ', false, ojson::error_handler_t::replace); }

ojson error_body(int status, const char * type, const std::string & msg) {
    return ojson{{"error", {{"message", msg}, {"type", type}, {"code", status}}}};
}

void set_json(httplib::Response & res, const ojson & j, int status = 200) {
    res.status = status;
    res.set_content(dumps(j), "application/json; charset=utf-8");
}

void set_error(httplib::Response & res, int status, const char * type, const std::string & msg) {
    set_json(res, error_body(status, type, msg), status);
}

// Typed access to optional request fields: returns false when absent or null, 400 on a wrong type.
bool get_number(const ojson & body, const char * key, double & out) {
    auto it = body.find(key);
    if (it == body.end() || it->is_null()) return false;
    if (!it->is_number()) bad_request(std::string("'") + key + "' must be a number");
    out = it->get<double>();
    return true;
}

bool get_int(const ojson & body, const char * key, int64_t & out) {
    auto it = body.find(key);
    if (it == body.end() || it->is_null()) return false;
    if (it->is_number_integer()) {
        out = it->is_number_unsigned() ? (int64_t) std::min<uint64_t>(it->get<uint64_t>(), (uint64_t) INT64_MAX) : it->get<int64_t>();
        return true;
    }
    if (it->is_number_float()) {
        double d = it->get<double>();
        if (d == std::floor(d) && std::fabs(d) < 9e18) {
            out = (int64_t) d;
            return true;
        }
    }
    bad_request(std::string("'") + key + "' must be an integer");
}

bool get_bool(const ojson & body, const char * key, bool def) {
    auto it = body.find(key);
    if (it == body.end() || it->is_null()) return def;
    if (!it->is_boolean()) bad_request(std::string("'") + key + "' must be a boolean");
    return it->get<bool>();
}

std::string random_id(const char * prefix) {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char alphabet[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id = prefix;
    for (int i = 0; i < 24; i++) id += alphabet[rng() % 62];
    return id;
}

// ---------------------------------------------------------------------------------------------
// stop strings
// ---------------------------------------------------------------------------------------------

// Streams text through while withholding any tail that could be the beginning of a stop string.
class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {}

    bool active() const { return !stops_.empty(); }

    // Appends the emit-safe part of held+text to `out`.  Returns true when a stop string was found
    // (text before it is emitted, the stop string and everything after are dropped).
    bool push(std::string_view text, std::string & out) {
        held_.append(text);
        size_t best = std::string::npos;
        for (const auto & s : stops_) best = std::min(best, held_.find(s));
        if (best != std::string::npos) {
            out.append(held_, 0, best);
            held_.clear();
            return true;
        }
        size_t keep = 0;
        for (const auto & s : stops_) {
            for (size_t len = std::min(s.size() - 1, held_.size()); len > keep; len--) {
                if (held_.compare(held_.size() - len, len, s, 0, len) == 0) {
                    keep = len;
                    break;
                }
            }
        }
        out.append(held_, 0, held_.size() - keep);
        held_.erase(0, held_.size() - keep);
        return false;
    }

    void flush(std::string & out) {
        out += held_;
        held_.clear();
    }

private:
    std::vector<std::string> stops_;
    std::string held_;
};

// ---------------------------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------------------------

// An image of a request after encoding: the engine holds its embedding under `id`.
struct LoadedImage {
    int id = 0;
    int n_tokens = 0;
    uint64_t h1 = 0, h2 = 0;         // hash of the image file
};

struct BatchScheduler;

struct Context {
    Engine & engine;
    Tokenizer & tok;
    ServerOptions opt;
    SamplerParams default_sampling;
    BatchScheduler * scheduler = nullptr;   // continuous-batching scheduler (works for 1..N slots)
    int n_vocab;
    int max_ctx;
    std::vector<int32_t> eog;        // tokens that end a generation: tokenizer.ggml.eos_token_id (<|im_end|>), <|endoftext|>
                                     // and kEndOfGenerationExtra (the same set as the llama.cpp reference)
    bool is_eog(int32_t id) const { return std::find(eog.begin(), eog.end(), id) != eog.end(); }
    int32_t image_pad = -1;          // <|image_pad|>
    Vision * vision = nullptr;       // image encoder, or null
    // Encoded images, most recently used first.  A request holds a reference to each of its images until it is
    // done; an image is only forgotten when no request holds it.  Ids are never reused for other content (the
    // engine's prompt cache compares them), except after a full reset.
    std::mutex image_mutex;
    std::list<std::shared_ptr<LoadedImage>> images;
    int next_image_id = 0;
};

struct GenParams {
    std::vector<int32_t> prompt;
    std::vector<std::shared_ptr<LoadedImage>> images;   // keeps the images of the prompt loaded
    SamplerParams sampling;
    int max_tokens = -1;             // -1: until EOS / context limit
    std::vector<std::string> stop;
    bool chat = true;                // parse the output as chat messages; false: raw text
    bool parse_tools = false;
    bool thinking_open = false;      // the prompt ends inside an open <think> block
    ToolParamKinds tool_kinds;       // declared parameter types, for typing tool-call arguments
    int top_logprobs = -1;           // >= 0: report per-token logprobs with this many alternatives
    bool stream = false;
    bool include_usage = false;
};

struct GenStats {
    int n_prompt = 0;
    int n_cached = 0;
    int n_prompt_eval = 0;
    double prompt_ms = 0;
    int n_gen = 0;
    double gen_ms = 0;
    const char * finish = "stop";    // "stop" | "length" | "tool_calls"
    bool cancelled = false;
};

using CancelFn = std::function<bool()>;
// Receives each non-empty delta (and, when requested, the logprob entries of the tokens generated
// since the previous call).  Returns false if the client is gone.
using EmitFn = std::function<bool(ChatDelta & delta, ojson & logprobs)>;

std::atomic<bool> g_shutdown{false};

ojson logprob_entry(const Tokenizer & tok, int32_t id, float logprob) {
    const std::string & piece = tok.piece(id);
    ojson bytes = ojson::array();
    for (unsigned char c : piece) bytes.push_back((int) c);
    return ojson{{"token", piece}, {"logprob", logprob}, {"bytes", std::move(bytes)}};
}

// ---------------------------------------------------------------------------------------------
// Continuous-batching scheduler (active when engine.max_slots() > 1)
//
// Owns all calls to Engine on a single dedicated worker thread:
//   - When 1 request is active: runs the exact single-stream path (MTP speculative decoding + n-gram bursts).
//   - When >= 2 requests are active: runs step_batch() across all active GPU slots so dense, mixer,
//     router, shared-expert, coalesced-MoE, and output-head weights are read once per step for the batch.
//   - Computes shared-prefix split hints across simultaneously queued requests so even Turn 1 pins
//     common system prompts once instead of prefilling them multiple times.
// ---------------------------------------------------------------------------------------------
struct EmitChunk {
    ChatDelta delta;
    ojson logprobs;
};

struct BatchJob {
    const GenParams & gp;
    int limit = 0;
    GenStats st;

    std::mutex mu;
    std::condition_variable cv;
    std::deque<EmitChunk> out_q;
    std::atomic<bool> cancel{false};
    bool done = false;
    std::exception_ptr error;

    // Engine-thread-only state
    int slot = -1;
    int32_t next_tok = -1;
    bool stop_hit = false;
    Clock::time_point gen_start;
    std::unique_ptr<Sampler> sampler;
    std::unique_ptr<ChatOutputParser> parser;
    std::unique_ptr<StopFilter> stop;
    std::string raw_pending;
    std::string filtered;
    std::vector<TokenProb> top;

    explicit BatchJob(const GenParams & p) : gp(p) {}
};

struct BatchScheduler {
    Context & ctx;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<BatchJob>> pending;
    std::atomic<bool> stop_flag{false};
    bool reset_req = false;
    std::thread worker;

    explicit BatchScheduler(Context & c) : ctx(c) {
        worker = std::thread([this] { run(); });
    }
    ~BatchScheduler() { shutdown(); }

    void shutdown() {
        if (!worker.joinable()) return;
        stop_flag.store(true);
        cv.notify_all();
        worker.join();
    }

    void reset_engine() {
        std::unique_lock<std::mutex> lk(mu);
        reset_req = true;
        cv.notify_all();
        cv.wait(lk, [this] { return !reset_req || stop_flag.load(); });
    }

    void submit(const std::shared_ptr<BatchJob> & job) {
        {
            std::lock_guard<std::mutex> lk(mu);
            pending.push_back(job);
        }
        cv.notify_one();
    }

    void finish_job(const std::shared_ptr<BatchJob> & job, bool cancelled, bool release_now) {
        if (!cancelled && !job->stop_hit && job->parser) {
            ChatDelta delta;
            if (job->gp.chat) job->parser->finish(delta);
            else if (!job->raw_pending.empty()) delta.content = "\xEF\xBF\xBD";
            bool end_stop = false;
            if (job->stop && job->stop->active() && !delta.content.empty()) {
                job->filtered.clear();
                end_stop = job->stop->push(delta.content, job->filtered);
                delta.content.swap(job->filtered);
            }
            if (end_stop) job->st.finish = "stop";
            else if (job->stop && job->stop->active()) job->stop->flush(delta.content);
            if (!delta.empty()) {
                std::lock_guard<std::mutex> lk(job->mu);
                job->out_q.push_back(EmitChunk{std::move(delta), ojson::array()});
                job->cv.notify_one();
            }
        }
        if (!cancelled && job->gp.chat && job->parser && job->parser->n_tool_calls() > 0 && std::strcmp(job->st.finish, "stop") == 0) {
            job->st.finish = "tool_calls";
        }
        if (job->st.n_gen > 0 || job->parser) {
            job->st.gen_ms = std::chrono::duration<double, std::milli>(Clock::now() - job->gen_start).count();
        }
        job->st.cancelled = cancelled;
        if (release_now && job->slot >= 0) {
            ctx.engine.release_slot(job->slot, !cancelled && std::strcmp(job->st.finish, "stop") == 0);
            job->slot = -1;
        }
        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->done = true;
        }
        job->cv.notify_all();
    }

    // Sample one token from `logits`, emit delta, and return true if `job` continues decoding.
    bool consume_logits(const std::shared_ptr<BatchJob> & job, const float * logits, bool release_now) {
        if (job->cancel.load(std::memory_order_relaxed) || g_shutdown.load(std::memory_order_relaxed)) {
            finish_job(job, true, release_now);
            return false;
        }
        const int32_t id = job->sampler->sample(logits);
        if (ctx.is_eog(id)) {
            job->st.finish = "stop";
            finish_job(job, false, release_now);
            return false;
        }
        ChatDelta delta;
        bool more = true;
        if (job->gp.chat) {
            more = job->parser->feed(id, delta);
        } else {
            const std::string & piece = ctx.tok.piece(id);
            job->raw_pending += piece;
            const size_t n = utf8_complete_len(job->raw_pending);
            delta.content.assign(job->raw_pending, 0, n);
            job->raw_pending.erase(0, n);
        }
        if (!more) {
            job->st.finish = "stop";
            finish_job(job, false, release_now);
            return false;
        }
        job->st.n_gen++;
        ojson lp = ojson::array();
        if (job->gp.top_logprobs >= 0) {
            float tok_lp = 0;
            job->sampler->top_logprobs(logits, job->gp.top_logprobs, job->top, id, &tok_lp);
            ojson entry = logprob_entry(ctx.tok, id, tok_lp);
            ojson alts = ojson::array();
            for (const TokenProb & t : job->top) alts.push_back(logprob_entry(ctx.tok, t.id, t.logprob));
            entry["top_logprobs"] = std::move(alts);
            lp.push_back(std::move(entry));
        }
        if (job->stop->active() && !delta.content.empty()) {
            job->filtered.clear();
            job->stop_hit = job->stop->push(delta.content, job->filtered);
            delta.content.swap(job->filtered);
        }
        if (!delta.empty() || !lp.empty()) {
            std::lock_guard<std::mutex> lk(job->mu);
            job->out_q.push_back(EmitChunk{std::move(delta), std::move(lp)});
            job->cv.notify_one();
        }
        if (job->stop_hit) {
            job->st.finish = "stop";
            finish_job(job, false, release_now);
            return false;
        }
        if (job->st.n_gen >= job->limit) {
            finish_job(job, false, release_now);
            return false;
        }
        if (job->cancel.load(std::memory_order_relaxed) || g_shutdown.load(std::memory_order_relaxed)) {
            finish_job(job, true, release_now);
            return false;
        }
        job->next_tok = id;
        return true;
    }

    struct MetricsTracker {
        double interval_s = 3.0;
        Clock::time_point last_print = Clock::now();
        int64_t total_gen_tok = 0;
        double total_gen_ms = 0.0;
        int64_t total_prefill_tok = 0;
        double total_prefill_ms = 0.0;
        int64_t win_gen_tok = 0;
        double win_gen_ms = 0.0;
        int64_t win_prefill_tok = 0;
        double win_prefill_ms = 0.0;

        MetricsTracker() {
            if (const char * env = getenv("QW_STATS_INTERVAL_S")) interval_s = std::max(0.0, atof(env));
        }

        void reset_window() {
            last_print = Clock::now();
            win_gen_tok = 0; win_gen_ms = 0.0;
            win_prefill_tok = 0; win_prefill_ms = 0.0;
        }

        static std::string fmt_bytes(size_t b) {
            char buf[32];
            if (b >= (1ull << 30)) snprintf(buf, sizeof(buf), "%.1f GB", b / (1024.0 * 1024.0 * 1024.0));
            else snprintf(buf, sizeof(buf), "%.0f MB", b / (1024.0 * 1024.0));
            return buf;
        }

        static std::string fmt_tok(int n) {
            char buf[32];
            if (n >= 1000) snprintf(buf, sizeof(buf), "%.1fK", n / 1000.0);
            else snprintf(buf, sizeof(buf), "%d", n);
            return buf;
        }

        void maybe_print(const Engine & engine, const std::vector<std::shared_ptr<BatchJob>> & active,
                         int queued, bool prefilling, int pf_done = 0, int pf_total = 0) {
            if (interval_s <= 0.0) return;
            const auto now = Clock::now();
            const double elapsed_s = std::chrono::duration<double>(now - last_print).count();
            if (elapsed_s < interval_s) return;

            char ts[32];
            time_t tnow = time(nullptr);
            struct tm tmv;
            localtime_r(&tnow, &tmv);
            strftime(ts, sizeof(ts), "%H:%M:%S", &tmv);

            const EngineMemoryStats ms = engine.memory_stats();
            const int max_s = engine.max_slots();

            // Activity / context summary
            std::string act_str;
            if (prefilling) {
                char buf[96];
                snprintf(buf, sizeof(buf), "prefill %d/%d (%s/%s tok, q %d)",
                         (int) active.size() + 1, max_s, fmt_tok(pf_done).c_str(), fmt_tok(pf_total).c_str(), queued);
                act_str = buf;
            } else {
                std::string ctxs;
                int sum_ctx = 0;
                const int n_act = (int) active.size();
                for (int i = 0; i < n_act; ++i) {
                    const int c = engine.slot_ctx_used(active[i]->slot);
                    sum_ctx += c;
                    if (i < 4) {
                        if (i > 0) ctxs += '+';
                        ctxs += fmt_tok(c);
                    }
                }
                if (n_act > 4) ctxs += "+..";
                char buf[128];
                if (n_act > 1) {
                    snprintf(buf, sizeof(buf), "active %d/%d (ctx %s=%s, q %d)", n_act, max_s, ctxs.c_str(), fmt_tok(sum_ctx).c_str(), queued);
                } else {
                    snprintf(buf, sizeof(buf), "active %d/%d (ctx %s, q %d)", n_act, max_s, ctxs.c_str(), queued);
                }
                act_str = buf;
            }

            // Decode rate (now / avg)
            char dec_str[96];
            const double dec_avg = total_gen_ms > 0 ? total_gen_tok * 1000.0 / total_gen_ms : 0.0;
            if (win_gen_tok > 0 && win_gen_ms > 0) {
                const double dec_now = win_gen_tok * 1000.0 / win_gen_ms;
                snprintf(dec_str, sizeof(dec_str), "%.1f now / %.1f avg tok/s (%lld gen)", dec_now, dec_avg, (long long) total_gen_tok);
            } else if (total_gen_tok > 0) {
                snprintf(dec_str, sizeof(dec_str), "— now / %.1f avg tok/s (%lld gen)", dec_avg, (long long) total_gen_tok);
            } else {
                snprintf(dec_str, sizeof(dec_str), "—");
            }

            // Prefill rate (now / avg)
            char pf_str[96];
            const double pf_avg = total_prefill_ms > 0 ? total_prefill_tok * 1000.0 / total_prefill_ms : 0.0;
            if (win_prefill_tok > 0 && win_prefill_ms > 0) {
                const double pf_now = win_prefill_tok * 1000.0 / win_prefill_ms;
                snprintf(pf_str, sizeof(pf_str), "%.0f now / %.0f avg tok/s", pf_now, pf_avg);
            } else if (total_prefill_tok > 0) {
                snprintf(pf_str, sizeof(pf_str), "%.0f avg tok/s", pf_avg);
            } else {
                snprintf(pf_str, sizeof(pf_str), "—");
            }

            // Memory summary (matching GPU / model / KV / checkpoints / working / stash / free / total)
            if (ms.total_ram_bytes > 0) {
                const size_t used_bytes = ms.process_bytes ? ms.process_bytes : ms.gpu_bytes;
                fprintf(stderr, "[%s] stats | %s | decode %s | prefill %s | mem %s (model %s, kv %s, ckpt %s, work %s, stash %s [%d], free %s / %s)\n",
                        ts, act_str.c_str(), dec_str, pf_str,
                        fmt_bytes(used_bytes).c_str(), fmt_bytes(ms.model_bytes).c_str(),
                        fmt_bytes(ms.kv_bytes).c_str(), fmt_bytes(ms.ckpt_bytes).c_str(),
                        fmt_bytes(ms.working_bytes).c_str(),
                        fmt_bytes(ms.stash_bytes).c_str(), ms.stash_count,
                        fmt_bytes(ms.avail_ram_bytes).c_str(), fmt_bytes(ms.total_ram_bytes).c_str());
            }

            reset_window();
        }
    };

    void run() {
        Engine & engine = ctx.engine;
        const int max_slots = engine.max_slots();
        std::vector<std::shared_ptr<BatchJob>> active;
        active.reserve((size_t) max_slots);
        MetricsTracker metrics;
        bool was_idle = true;
        auto last_sweep = Clock::now();

        while (true) {
            // 1. Drop cancelled active and queued jobs immediately
            for (size_t i = 0; i < active.size();) {
                if (active[i]->cancel.load(std::memory_order_relaxed) || g_shutdown.load(std::memory_order_relaxed)) {
                    finish_job(active[i], true, true);
                    active.erase(active.begin() + (ptrdiff_t) i);
                } else {
                    ++i;
                }
            }
            {
                std::vector<std::shared_ptr<BatchJob>> cancelled_pending;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    for (auto it = pending.begin(); it != pending.end();) {
                        if ((*it)->cancel.load(std::memory_order_relaxed) || g_shutdown.load(std::memory_order_relaxed)) {
                            cancelled_pending.push_back(std::move(*it));
                            it = pending.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
                for (auto & j : cancelled_pending) finish_job(j, true, false);
            }

            // 2. Handle deferred engine reset (when idle) or wait for work / sweep TTL every 5s
            if (active.empty()) {
                std::unique_lock<std::mutex> lk(mu);
                if (reset_req) {
                    lk.unlock();
                    engine.reset();
                    lk.lock();
                    reset_req = false;
                    cv.notify_all();
                    continue;
                }
                if (pending.empty()) {
                    was_idle = true;
                    if (stop_flag.load() || g_shutdown.load()) break;
                    cv.wait_for(lk, std::chrono::seconds(5), [this] {
                        return !pending.empty() || reset_req || stop_flag.load() || g_shutdown.load();
                    });
                    if (reset_req) continue;
                    if (pending.empty()) {
                        lk.unlock();
                        if (!stop_flag.load() && !g_shutdown.load()) engine.expire_stash();
                        continue;
                    }
                }
            }
            if (was_idle) {
                metrics.reset_window();
                was_idle = false;
            }

            // 3. Admit waiting jobs into free GPU slots (up to max_slots; pause admissions if a reset is pending)
            while ((int) active.size() < max_slots) {
                std::shared_ptr<BatchJob> job;
                int hint_split = 0;
                int queued_after = 0;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (reset_req) break;
                    while (!pending.empty()) {
                        auto cand = pending.front();
                        pending.pop_front();
                        if (cand->cancel.load(std::memory_order_relaxed) || g_shutdown.load(std::memory_order_relaxed)) {
                            finish_job(cand, true, false);
                            continue;
                        }
                        job = std::move(cand);
                        queued_after = (int) pending.size();
                        // Compute shared-prefix hint against other queued requests so Turn 1 auto-pins once
                        for (const auto & other : pending) {
                            if (other->cancel.load(std::memory_order_relaxed)) continue;
                            const auto & a = job->gp.prompt;
                            const auto & b = other->gp.prompt;
                            const size_t lim = std::min(a.size(), b.size());
                            size_t cm = 0;
                            while (cm < lim && a[cm] == b[cm]) ++cm;
                            if (cm > 0 && cm < a.size()) hint_split = std::max(hint_split, (int) cm);
                        }
                        break;
                    }
                }
                if (!job) break;

                try {
                    if (active.size() == 1) engine.settle_slot(active[0]->slot);
                    job->slot = engine.acquire_slot(job->gp.prompt);
                    if (hint_split >= 512) engine.set_prompt_split_hint(hint_split);
                    int last_done = 0;
                    auto pf_prev = Clock::now();
                    const bool ok = engine.set_prompt(job->gp.prompt, [&](int done, int total) {
                        const auto now = Clock::now();
                        const int delta_tok = done - last_done;
                        const double delta_ms = std::chrono::duration<double, std::milli>(now - pf_prev).count();
                        if (delta_tok > 0 && delta_ms > 0) {
                            metrics.total_prefill_tok += delta_tok;
                            metrics.total_prefill_ms += delta_ms;
                            metrics.win_prefill_tok += delta_tok;
                            metrics.win_prefill_ms += delta_ms;
                        }
                        last_done = done;
                        pf_prev = now;
                        int q_now = queued_after;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            q_now = (int) pending.size();
                        }
                        metrics.maybe_print(engine, active, q_now, true, done, total);
                        return !job->cancel.load(std::memory_order_relaxed) && !g_shutdown.load(std::memory_order_relaxed);
                    });
                    const EngineTimings tm = engine.timings();
                    const int rem_tok = tm.prompt_tokens - last_done;
                    const double rem_ms = std::chrono::duration<double, std::milli>(Clock::now() - pf_prev).count();
                    if (rem_tok > 0 && rem_ms > 0) {
                        metrics.total_prefill_tok += rem_tok;
                        metrics.total_prefill_ms += rem_ms;
                        metrics.win_prefill_tok += rem_tok;
                        metrics.win_prefill_ms += rem_ms;
                    }
                    job->st.prompt_ms = tm.prompt_ms;
                    job->st.n_prompt_eval = tm.prompt_tokens;
                    job->st.n_cached = tm.prompt_cached;
                    if (!ok) {
                        finish_job(job, true, true);
                        continue;
                    }
                    job->sampler = std::make_unique<Sampler>(job->gp.sampling, ctx.n_vocab);
                    job->parser = std::make_unique<ChatOutputParser>(ctx.tok, job->gp.parse_tools, job->gp.thinking_open, job->gp.tool_kinds);
                    job->stop = std::make_unique<StopFilter>(job->gp.stop);
                    job->st.finish = "length";
                    job->gen_start = Clock::now();
                    if (job->limit <= 0) {
                        finish_job(job, false, true);
                        continue;
                    }
                    if (consume_logits(job, engine.logits(), true)) {
                        active.push_back(std::move(job));
                    }
                } catch (...) {
                    if (job->slot >= 0) {
                        engine.release_slot(job->slot, false);
                        job->slot = -1;
                    }
                    {
                        std::lock_guard<std::mutex> lk(job->mu);
                        job->error = std::current_exception();
                        job->done = true;
                    }
                    job->cv.notify_all();
                }
            }

            if (active.empty()) continue;

            // 4. Advance active requests: exact single-stream MTP path when B == 1, batched decode when B >= 2
            if (active.size() == 1) {
                auto & j = active[0];
                try {
                    const auto t_step = Clock::now();
                    engine.select_slot(j->slot);
                    engine.append(j->next_tok);
                    const double step_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_step).count();
                    metrics.total_gen_tok += 1;
                    metrics.total_gen_ms += step_ms;
                    metrics.win_gen_tok += 1;
                    metrics.win_gen_ms += step_ms;
                    if (!consume_logits(j, engine.logits(), true)) active.clear();
                } catch (...) {
                    if (j->slot >= 0) {
                        engine.release_slot(j->slot, false);
                        j->slot = -1;
                    }
                    {
                        std::lock_guard<std::mutex> lk(j->mu);
                        j->error = std::current_exception();
                        j->done = true;
                    }
                    j->cv.notify_all();
                    active.clear();
                }
            } else {
                const int B = (int) active.size();
                int sids[16];
                int32_t toks[16];
                for (int b = 0; b < B; ++b) {
                    sids[b] = active[b]->slot;
                    toks[b] = active[b]->next_tok;
                }
                try {
                    const auto t_step = Clock::now();
                    engine.step_batch(sids, toks, B);
                    const double step_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_step).count();
                    metrics.total_gen_tok += B;
                    metrics.total_gen_ms += step_ms;
                    metrics.win_gen_tok += B;
                    metrics.win_gen_ms += step_ms;
                    // Sample all B rows before releasing any finished slot so bLogits stays intact
                    struct ToRelease { int slot; bool stop; };
                    std::vector<ToRelease> rels;
                    std::vector<std::shared_ptr<BatchJob>> next_active;
                    next_active.reserve((size_t) B);
                    for (int b = 0; b < B; ++b) {
                        auto & j = active[b];
                        const int s = j->slot;
                        if (consume_logits(j, engine.batch_logits(b), false)) {
                            next_active.push_back(j);
                        } else {
                            rels.push_back({s, !j->st.cancelled && std::strcmp(j->st.finish, "stop") == 0});
                            j->slot = -1;
                        }
                    }
                    for (const auto & r : rels) engine.release_slot(r.slot, r.stop);
                    active.swap(next_active);
                } catch (...) {
                    auto ep = std::current_exception();
                    for (auto & j : active) {
                        if (j->slot >= 0) {
                            engine.release_slot(j->slot, false);
                            j->slot = -1;
                        }
                        {
                            std::lock_guard<std::mutex> lk(j->mu);
                            j->error = ep;
                            j->done = true;
                        }
                        j->cv.notify_all();
                    }
                    active.clear();
                }
            }
            if (!active.empty()) {
                const auto now = Clock::now();
                if (std::chrono::duration<double>(now - last_sweep).count() >= 10.0) {
                    engine.expire_stash();
                    last_sweep = now;
                }
                int q_now = 0;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    q_now = (int) pending.size();
                }
                metrics.maybe_print(engine, active, q_now, false);
            }
        }

        // Drain any leftover pending jobs on shutdown
        std::deque<std::shared_ptr<BatchJob>> rem;
        {
            std::lock_guard<std::mutex> lk(mu);
            rem.swap(pending);
        }
        for (auto & j : rem) finish_job(j, true, false);
    }
};

GenStats generate(Context & ctx, const GenParams & gp, const CancelFn & cancelled, const EmitFn & emit) {
    auto job = std::make_shared<BatchJob>(gp);
    job->st.n_prompt = (int) gp.prompt.size();
    job->limit = ctx.max_ctx - job->st.n_prompt;
    if (gp.max_tokens >= 0) job->limit = std::min(job->limit, gp.max_tokens);
    ctx.scheduler->submit(job);

    bool emit_failed = false;
    while (true) {
        std::deque<EmitChunk> local;
        bool is_done = false;
        {
            std::unique_lock<std::mutex> lk(job->mu);
            if (job->out_q.empty() && !job->done) {
                job->cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return !job->out_q.empty() || job->done; });
            }
            local.swap(job->out_q);
            is_done = job->done;
        }
        if (!emit_failed) {
            for (auto & item : local) {
                if (!emit(item.delta, item.logprobs)) {
                    emit_failed = true;
                    job->cancel.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }
        if (!emit_failed && !is_done && cancelled()) {
            job->cancel.store(true, std::memory_order_relaxed);
        }
        if (is_done && (emit_failed || local.empty())) {
            // Ensure no final chunk was raced right before done=true
            std::lock_guard<std::mutex> lk(job->mu);
            if (job->out_q.empty() || emit_failed) break;
        }
    }
    if (job->error) std::rethrow_exception(job->error);
    return job->st;
}

ojson usage_json(const GenStats & st) {
    return ojson{{"prompt_tokens", st.n_prompt},
                 {"completion_tokens", st.n_gen},
                 {"total_tokens", st.n_prompt + st.n_gen},
                 {"prompt_tokens_details", {{"cached_tokens", st.n_cached}}}};
}

ojson timings_json(const GenStats & st) {
    auto per_second = [](int n, double ms) { return ms > 0 ? n * 1000.0 / ms : 0.0; };
    return ojson{{"prompt_n", st.n_prompt_eval},
                 {"prompt_ms", st.prompt_ms},
                 {"prompt_per_second", per_second(st.n_prompt_eval, st.prompt_ms)},
                 {"predicted_n", st.n_gen},
                 {"predicted_ms", st.gen_ms},
                 {"predicted_per_second", per_second(st.n_gen, st.gen_ms)},
                 {"cache_n", st.n_cached}};
}

void log_request(const char * path, const GenStats & st) {
    auto per_second = [](int n, double ms) { return ms > 0 ? n * 1000.0 / ms : 0.0; };
    char ts[32];
    time_t now = time(nullptr);
    struct tm tmv;
    localtime_r(&now, &tmv);
    strftime(ts, sizeof(ts), "%H:%M:%S", &tmv);
    fprintf(stderr, "[%s] POST %s | prompt %d tok (cached %d, evaluated %d in %.1f ms, %.1f tok/s) | generated %d tok in %.1f ms (%.1f tok/s) | finish=%s\n",
            ts, path, st.n_prompt, st.n_cached, st.n_prompt_eval, st.prompt_ms, per_second(st.n_prompt_eval, st.prompt_ms), st.n_gen,
            st.gen_ms, per_second(st.n_gen, st.gen_ms), st.cancelled ? "cancelled" : st.finish);
}

// ---------------------------------------------------------------------------------------------
// request parsing
// ---------------------------------------------------------------------------------------------

ojson parse_body(const httplib::Request & req) {
    ojson body = ojson::parse(req.body, nullptr, /*allow_exceptions=*/false);
    if (body.is_discarded()) bad_request("request body is not valid JSON");
    if (!body.is_object()) bad_request("request body must be a JSON object");
    return body;
}

void parse_common(const Context & ctx, const ojson & body, GenParams & gp) {
    SamplerParams & sp = gp.sampling;
    sp = ctx.default_sampling;
    double d;
    int64_t i;
    if (get_number(body, "temperature", d)) sp.temperature = (float) d;
    if (get_number(body, "top_p", d)) sp.top_p = (float) d;
    if (get_number(body, "min_p", d)) sp.min_p = (float) d;
    if (get_int(body, "top_k", i)) sp.top_k = (int) std::clamp<int64_t>(i, 0, INT32_MAX);
    if (get_int(body, "seed", i) && i >= 0) {
        sp.has_seed = true;
        sp.seed = (uint64_t) i;
    }

    auto lb = body.find("logit_bias");
    if (lb != body.end() && !lb->is_null()) {
        auto add = [&](int64_t id, const ojson & v) {
            float bias;
            if (v.is_number()) bias = v.get<float>();
            else if (v.is_boolean() && !v.get<bool>()) bias = -std::numeric_limits<float>::infinity();   // llama.cpp: false bans the token
            else bad_request("'logit_bias' values must be numbers");
            if (id < 0 || id >= ctx.n_vocab) bad_request("'logit_bias' token id " + std::to_string(id) + " is out of range");
            sp.logit_bias.emplace_back((int32_t) id, bias);
        };
        if (lb->is_object()) {   // OpenAI: {"1234": -100}
            for (auto it = lb->begin(); it != lb->end(); ++it) {
                char * end = nullptr;
                long long id = strtoll(it.key().c_str(), &end, 10);
                if (it.key().empty() || *end) bad_request("'logit_bias' keys must be token ids");
                add(id, it.value());
            }
        } else if (lb->is_array()) {   // llama.cpp: [[1234, -100], ...]
            for (const auto & e : *lb) {
                if (!e.is_array() || e.size() != 2 || !e[0].is_number_integer()) bad_request("'logit_bias' entries must be [token_id, bias]");
                add(e[0].get<int64_t>(), e[1]);
            }
        } else {
            bad_request("'logit_bias' must be an object or an array");
        }
    }

    gp.max_tokens = ctx.opt.default_max_tokens;
    for (const char * key : {"n_predict", "max_tokens", "max_completion_tokens"}) {
        if (get_int(body, key, i)) gp.max_tokens = i < 0 ? -1 : (int) std::min<int64_t>(i, INT32_MAX);
    }

    auto stop = body.find("stop");
    if (stop != body.end() && !stop->is_null()) {
        if (stop->is_string()) {
            gp.stop.push_back(stop->get<std::string>());
        } else if (stop->is_array()) {
            for (const auto & s : *stop) {
                if (!s.is_string()) bad_request("'stop' must be a string or an array of strings");
                gp.stop.push_back(s.get<std::string>());
            }
        } else {
            bad_request("'stop' must be a string or an array of strings");
        }
        gp.stop.erase(std::remove(gp.stop.begin(), gp.stop.end(), std::string()), gp.stop.end());
    }

    gp.stream = get_bool(body, "stream", false);
    auto so = body.find("stream_options");
    if (so != body.end() && so->is_object()) gp.include_usage = get_bool(*so, "include_usage", false);
}

void check_context(const Context & ctx, GenParams & gp) {
    const long n = (long) gp.prompt.size();
    if (n == 0) bad_request("the prompt is empty");
    if (n >= ctx.max_ctx)
        bad_request("the prompt is too long: " + std::to_string(n) + " tokens, but the context size is " + std::to_string(ctx.max_ctx) + " tokens");
    // clients often send a very large max_tokens: clamp it to the room left in the context
    if (gp.max_tokens > 0 && n + gp.max_tokens > ctx.max_ctx) gp.max_tokens = (int) (ctx.max_ctx - n);
}

// ---------------------------------------------------------------------------------------------
// images
// ---------------------------------------------------------------------------------------------

std::string base64_decode(std::string_view in) {
    std::string out;
    out.reserve(in.size() / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : in) {
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        else bad_request("invalid base64 image data");
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char) ((acc >> bits) & 0xFF));
        }
    }
    return out;
}

// The bytes of the image file of a content part.  Accepted forms:
//   {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}   (OpenAI chat)
//   {"type": "image", "source": {"type": "base64", "data": "..."}}             (Anthropic)
//   {"type": "image", "url" | "image" | "data": "data:... or bare base64"}
// (the chat template accepts the part types "image" and "image_url" only)
std::string image_bytes(const ojson & part) {
    const ojson * src = nullptr;
    bool bare = false;     // bare base64 allowed (no data: prefix)
    if (auto it = part.find("image_url"); it != part.end()) {
        if (it->is_string()) src = &*it;
        else if (it->is_object()) { if (auto u = it->find("url"); u != it->end() && u->is_string()) src = &*u; }
    }
    if (!src) if (auto it = part.find("source"); it != part.end() && it->is_object()) {
        if (auto d = it->find("data"); d != it->end() && d->is_string()) { src = &*d; bare = true; }
        else if (auto u = it->find("url"); u != it->end() && u->is_string()) src = &*u;
    }
    if (!src) for (const char * key : {"url", "image", "data"}) {
        auto it = part.find(key);
        if (it != part.end() && it->is_string()) { src = &*it; bare = true; break; }
    }
    if (!src) bad_request("an image part needs an image_url with a data: URL (base64)");
    std::string_view s = src->get_ref<const std::string &>();
    if (s.substr(0, 5) == "data:") {
        const size_t comma = s.find(',');
        if (comma == std::string_view::npos || s.substr(0, comma).find(";base64") == std::string_view::npos)
            bad_request("image data: URLs must be base64-encoded");
        s = s.substr(comma + 1);
    } else if (!bare || s.find("://") != std::string_view::npos) {
        bad_request("only data: URLs (base64) are supported for images; this server does not fetch remote images");
    }
    std::string bytes = base64_decode(s);
    if (bytes.empty()) bad_request("empty image data");
    return bytes;
}

void hash_bytes(const std::string & b, uint64_t & h1, uint64_t & h2) {
    h1 = 1469598103934665603ull;                 // FNV-1a
    h2 = 0x9E3779B97F4A7C15ull ^ b.size();       // a second, independent mix
    for (unsigned char c : b) {
        h1 = (h1 ^ c) * 1099511628211ull;
        h2 = (h2 + c) * 0xFF51AFD7ED558CCDull;
        h2 ^= h2 >> 29;
    }
}

// Encode an image (or find it among the encoded ones) and hand its embedding to the engine.
std::shared_ptr<LoadedImage> load_image(Context & ctx, const ojson & part) {
    if (!ctx.vision) bad_request("image input needs the image encoder: start the server with --mmproj FILE");
    const std::string bytes = image_bytes(part);
    uint64_t h1, h2;
    hash_bytes(bytes, h1, h2);
    std::lock_guard<std::mutex> lk(ctx.image_mutex);
    for (auto it = ctx.images.begin(); it != ctx.images.end(); ++it)
        if ((*it)->h1 == h1 && (*it)->h2 == h2) {
            ctx.images.splice(ctx.images.begin(), ctx.images, it);
            return ctx.images.front();
        }
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    try {
        rgb = ctx.vision->decode((const uint8_t *) bytes.data(), bytes.size(), &w, &h);
    } catch (const std::exception & e) {
        bad_request(std::string("image: ") + e.what());
    }
    ImageEmbedding emb = ctx.vision->encode(rgb.data(), w, h);
    if (emb.dim != ctx.engine.n_embd()) throw std::runtime_error("the image encoder does not match this model");
    if (ctx.next_image_id >= Engine::kMaxImages) {
        // out of ids: start over with an empty engine (requests that are waiting with images fail)
        ctx.scheduler->reset_engine();
        for (auto & im : ctx.images) ctx.engine.drop_image(im->id);
        ctx.images.clear();
        ctx.next_image_id = 0;
    }
    auto im = std::make_shared<LoadedImage>();
    im->id = ctx.next_image_id++;
    im->n_tokens = emb.nx * emb.ny;
    im->h1 = h1; im->h2 = h2;
    ctx.engine.set_image(im->id, emb.nx, emb.ny, std::move(emb.data));
    ctx.images.push_front(im);
    // forget the least recently used images that no request is using
    size_t n = ctx.images.size();
    for (auto it = ctx.images.end(); n > (size_t) std::max(1, ctx.opt.image_cache) && it != ctx.images.begin();) {
        --it;
        if (it->use_count() == 1) {
            ctx.engine.drop_image((*it)->id);
            it = ctx.images.erase(it);
            --n;
        }
    }
    return im;
}

// Prompt parts -> token ids.  With `gp`, each image placeholder becomes the rows of the encoded image (and the
// image is kept loaded for the request); without it the placeholder token stays.
std::vector<int32_t> tokenize_parts(Context & ctx, const std::vector<PromptPart> & parts, GenParams * gp) {
    // one text, so that tokens form across template/request boundaries exactly as for the rendered string;
    // request-derived text cannot forge control tokens
    std::vector<Tokenizer::Span> spans;
    spans.reserve(parts.size());
    std::vector<const ojson *> images;
    for (const auto & p : parts) {
        spans.push_back({p.text, !p.is_input});
        if (p.image) images.push_back(p.image);
    }
    std::vector<int32_t> ids = ctx.tok.encode_spans(spans);
    if (images.empty() || !gp) return ids;
    // the placeholder token only comes from the template: the i-th one is the i-th image
    if ((size_t) std::count(ids.begin(), ids.end(), ctx.image_pad) != images.size())
        throw std::runtime_error("image placeholders do not match the images of the request");
    std::vector<int32_t> out;
    out.reserve(ids.size());
    size_t k = 0;
    for (int32_t id : ids) {
        if (id != ctx.image_pad) { out.push_back(id); continue; }
        std::shared_ptr<LoadedImage> im = load_image(ctx, *images[k++]);
        for (int r = 0; r < im->n_tokens; ++r) out.push_back(Engine::image_token(im->id, r));
        gp->images.push_back(std::move(im));
    }
    return out;
}

std::vector<PromptPart> prepare_chat(ojson & body, GenParams & gp) {
    auto msgs = body.find("messages");
    if (msgs == body.end() || !msgs->is_array()) bad_request("'messages' must be an array");
    // the Qwen4 template would render a lone system turn for an empty list; there is nothing to answer
    if (msgs->empty()) bad_request("'messages' must not be empty");
    gp.parse_tools = canonicalize_chat_request(body);
    RenderInfo info;
    std::vector<PromptPart> parts = render_chat_parts(body, &info);
    if (info.has_av) bad_request("video and audio input is not supported by this server");
    if (info.stray_image) bad_request("images are only supported in user and tool messages");
    gp.thinking_open = info.thinking_open;
    if (gp.parse_tools) gp.tool_kinds = tool_param_kinds(body);
    return parts;
}

// ---------------------------------------------------------------------------------------------
// response assembly
// ---------------------------------------------------------------------------------------------

struct ResponseMeta {
    std::string id;
    std::time_t created;
    std::string model;
    std::string path;
};

ojson tool_calls_json(const std::vector<ToolCallDelta> & calls, bool with_index) {
    ojson arr = ojson::array();
    for (const auto & tc : calls) {
        ojson j = ojson::object();
        if (with_index) j["index"] = tc.index;
        j["id"] = tc.id;
        j["type"] = "function";
        j["function"] = {{"name", tc.name}, {"arguments", tc.arguments}};
        arr.push_back(std::move(j));
    }
    return arr;
}

// Runs a blocking (non-streaming) request and fills `res`.
void run_blocking(Context & ctx, const GenParams & gp, const ResponseMeta & meta, const httplib::Request & req, httplib::Response & res) {
    ChatDelta all;
    ojson all_logprobs = ojson::array();
    GenStats st = generate(
        ctx, gp, [&]() { return g_shutdown.load(std::memory_order_relaxed) || req.is_connection_closed(); },
        [&](ChatDelta & d, ojson & lp) {
            all.reasoning += d.reasoning;
            all.content += d.content;
            for (auto & tc : d.tool_calls) all.tool_calls.push_back(std::move(tc));
            for (auto & e : lp) all_logprobs.push_back(std::move(e));
            return true;
        });
    log_request(meta.path.c_str(), st);
    if (st.cancelled) {
        set_error(res, 499, "request_cancelled", "client closed the connection");
        return;
    }

    ojson choice = ojson::object();
    choice["index"] = 0;
    if (gp.chat) {
        ojson msg = ojson::object();
        msg["role"] = "assistant";
        if (all.content.empty() && !all.tool_calls.empty()) msg["content"] = nullptr;
        else msg["content"] = all.content;
        if (!all.reasoning.empty()) msg["reasoning_content"] = all.reasoning;
        if (!all.tool_calls.empty()) msg["tool_calls"] = tool_calls_json(all.tool_calls, false);
        choice["message"] = std::move(msg);
        choice["logprobs"] = gp.top_logprobs >= 0 ? ojson{{"content", std::move(all_logprobs)}} : ojson(nullptr);
    } else {
        choice["text"] = all.content;
        choice["logprobs"] = nullptr;
    }
    choice["finish_reason"] = st.finish;

    ojson out = ojson::object();
    out["id"] = meta.id;
    out["object"] = gp.chat ? "chat.completion" : "text_completion";
    out["created"] = (int64_t) meta.created;
    out["model"] = meta.model;
    out["choices"] = ojson::array({std::move(choice)});
    out["usage"] = usage_json(st);
    out["timings"] = timings_json(st);
    set_json(res, out);
}

// Installs a chunked SSE provider that runs the whole generation, writing one event per delta.
void run_streaming(Context & ctx, std::shared_ptr<GenParams> gp, const ResponseMeta & meta, httplib::Response & res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    auto started = std::make_shared<bool>(false);
    res.set_chunked_content_provider("text/event-stream", [&ctx, gp, meta, started](size_t, httplib::DataSink & sink) {
        if (*started) {   // generation already ran in the first invocation
            sink.done();
            return true;
        }
        *started = true;

        const char * object = gp->chat ? "chat.completion.chunk" : "text_completion";
        const std::string head = "data: {\"id\":" + dumps(meta.id) + ",\"object\":\"" + object + "\",\"created\":" +
                                 std::to_string((int64_t) meta.created) + ",\"model\":" + dumps(meta.model);
        const std::string choice_head = head + ",\"choices\":[{\"index\":0,";
        std::string buf;
        bool alive = true;
        auto write = [&](const std::string & s) {
            if (alive && !sink.write(s.data(), s.size())) alive = false;
            return alive;
        };
        // one event: choice body is `"delta":{...}` (chat) or `"text":"..."` (completions)
        auto write_choice = [&](const std::string & payload, const ojson * logprobs, const char * finish, const std::string & extra) {
            buf.assign(choice_head);
            buf += payload;
            if (logprobs) {
                buf += ",\"logprobs\":";
                buf += dumps(*logprobs);
            } else if (!gp->chat) {
                buf += ",\"logprobs\":null";
            }
            buf += ",\"finish_reason\":";
            if (finish) {
                buf += '"';
                buf += finish;
                buf += '"';
            } else {
                buf += "null";
            }
            buf += "}]";
            buf += extra;
            buf += "}\n\n";
            return write(buf);
        };

        bool first = true;
        ojson d = ojson::object();
        try {
            GenStats st = generate(
                ctx, *gp, [&]() { return g_shutdown.load(std::memory_order_relaxed) || !alive || !sink.is_writable(); },
                [&](ChatDelta & delta, ojson & lp) {
                    ojson lp_obj;
                    const ojson * lp_ptr = nullptr;
                    if (gp->top_logprobs >= 0 && gp->chat) {
                        lp_obj = ojson{{"content", std::move(lp)}};
                        lp = ojson::array();
                        lp_ptr = &lp_obj;
                    }
                    if (!gp->chat) return write_choice("\"text\":" + dumps(delta.content), nullptr, nullptr, "");
                    d.clear();
                    if (first) {
                        d["role"] = "assistant";
                        first = false;
                    }
                    if (!delta.reasoning.empty()) d["reasoning_content"] = delta.reasoning;
                    if (!delta.content.empty()) d["content"] = delta.content;
                    if (!delta.tool_calls.empty()) d["tool_calls"] = tool_calls_json(delta.tool_calls, true);
                    return write_choice("\"delta\":" + dumps(d), lp_ptr, nullptr, "");
                });
            log_request(meta.path.c_str(), st);
            if (st.cancelled || !alive) return false;

            const std::string timings = ",\"timings\":" + dumps(timings_json(st));
            if (gp->chat) {
                // a generation that produced nothing still owes the client the role
                write_choice(first ? "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}" : "\"delta\":{}", nullptr, st.finish, timings);
            } else {
                write_choice("\"text\":\"\"", nullptr, st.finish, timings);
            }
            if (gp->include_usage) write(head + ",\"choices\":[],\"usage\":" + dumps(usage_json(st)) + timings + "}\n\n");
        } catch (const std::exception & e) {
            fprintf(stderr, "error during generation: %s\n", e.what());
            write("data: " + dumps(error_body(500, "server_error", e.what())) + "\n\n");
        }
        if (!write("data: [DONE]\n\n")) return false;
        sink.done();
        return true;
    });
}

void dispatch(Context & ctx, std::shared_ptr<GenParams> gp, const char * id_prefix, const httplib::Request & req, httplib::Response & res) {
    check_context(ctx, *gp);
    ResponseMeta meta{random_id(id_prefix), std::time(nullptr), ctx.opt.alias, req.path};
    if (gp->stream) run_streaming(ctx, std::move(gp), meta, res);
    else run_blocking(ctx, *gp, meta, req, res);
}

// ---------------------------------------------------------------------------------------------
// endpoints
// ---------------------------------------------------------------------------------------------

void handle_chat(Context & ctx, const httplib::Request & req, httplib::Response & res) {
    ojson body = parse_body(req);
    auto gp = std::make_shared<GenParams>();
    parse_common(ctx, body, *gp);
    gp->chat = true;
    gp->prompt = tokenize_parts(ctx, prepare_chat(body, *gp), gp.get());
    if (get_bool(body, "logprobs", false)) {
        int64_t n = 0;
        get_int(body, "top_logprobs", n);
        gp->top_logprobs = (int) std::clamp<int64_t>(n, 0, 20);
    }
    dispatch(ctx, std::move(gp), "chatcmpl-", req, res);
}

void handle_completions(Context & ctx, const httplib::Request & req, httplib::Response & res) {
    ojson body = parse_body(req);
    auto gp = std::make_shared<GenParams>();
    parse_common(ctx, body, *gp);
    gp->chat = false;

    auto p = body.find("prompt");
    if (p == body.end()) bad_request("'prompt' is required");
    auto all_ints = [](const ojson & a) {
        return std::all_of(a.begin(), a.end(), [](const ojson & e) { return e.is_number_integer(); });
    };
    if (p->is_string()) {
        gp->prompt = ctx.tok.encode(p->get_ref<const std::string &>(), /*parse_special=*/true);
    } else if (p->is_array() && !p->empty() && all_ints(*p)) {
        for (const auto & e : *p) {
            int64_t id = e.get<int64_t>();
            if (id < 0 || id >= ctx.n_vocab) bad_request("'prompt' token id " + std::to_string(id) + " is out of range");
            gp->prompt.push_back((int32_t) id);
        }
    } else if (p->is_array() && p->size() == 1 && (*p)[0].is_string()) {
        gp->prompt = ctx.tok.encode((*p)[0].get_ref<const std::string &>(), true);
    } else {
        bad_request("'prompt' must be a string or an array of token ids");
    }
    dispatch(ctx, std::move(gp), "cmpl-", req, res);
}

void handle_tokenize(Context & ctx, const httplib::Request & req, httplib::Response & res) {
    ojson body = parse_body(req);
    auto c = body.find("content");
    if (c == body.end() || !c->is_string()) bad_request("'content' must be a string");
    std::vector<int32_t> ids = ctx.tok.encode(c->get_ref<const std::string &>(), get_bool(body, "parse_special", true));
    ojson out = ojson::object();
    if (get_bool(body, "with_pieces", false)) {
        ojson arr = ojson::array();
        for (int32_t id : ids) arr.push_back({{"id", id}, {"piece", ctx.tok.piece(id)}});
        out["tokens"] = std::move(arr);
    } else {
        out["tokens"] = ids;
    }
    set_json(res, out);
}

void handle_detokenize(Context & ctx, const httplib::Request & req, httplib::Response & res) {
    ojson body = parse_body(req);
    auto t = body.find("tokens");
    if (t == body.end() || !t->is_array()) bad_request("'tokens' must be an array of token ids");
    std::vector<int32_t> ids;
    for (const auto & e : *t) {
        if (!e.is_number_integer()) bad_request("'tokens' must be an array of token ids");
        int64_t id = e.get<int64_t>();
        if (id < 0 || id >= ctx.n_vocab) bad_request("token id " + std::to_string(id) + " is out of range");
        ids.push_back((int32_t) id);
    }
    set_json(res, ojson{{"content", ctx.tok.decode(ids, /*render_special=*/true)}});
}

void handle_apply_template(Context & ctx, const httplib::Request & req, httplib::Response & res) {
    ojson body = parse_body(req);
    GenParams gp;
    std::vector<PromptPart> parts = prepare_chat(body, gp);
    std::string prompt;
    for (const auto & p : parts) prompt += p.text;
    ojson out = ojson{{"prompt", prompt}};
    if (get_bool(body, "tokenize", false)) out["tokens"] = tokenize_parts(ctx, parts, nullptr);
    set_json(res, out);
}

httplib::Server * g_server = nullptr;

void on_signal(int) {
    if (g_shutdown.exchange(true)) _exit(1);   // second signal: do not wait for a running request
    if (g_server) g_server->stop();
}

}  // namespace

int run_server(Engine & engine, Tokenizer & tokenizer, const GGUF & gguf, const ServerOptions & options, Vision * vision) {
    Context ctx{engine, tokenizer, options, SamplerParams::from_gguf(gguf), nullptr, engine.n_vocab(), engine.max_ctx(), {},
                tokenizer.token_id("<|image_pad|>"), vision, {}, {}, 0};
    for (int32_t id : {tokenizer.eos_id(), tokenizer.token_id("<|endoftext|>")}) {
        if (id >= 0 && !ctx.is_eog(id)) ctx.eog.push_back(id);
    }
    for (const char * text : kEndOfGenerationExtra) {
        const int32_t id = tokenizer.token_id(text);
        if (id >= 0 && !ctx.is_eog(id)) ctx.eog.push_back(id);
    }
    BatchScheduler scheduler(ctx);
    ctx.scheduler = &scheduler;

    httplib::Server svr;
    svr.new_task_queue = [] { return new httplib::ThreadPool(32); };   // queued requests each hold a thread
    svr.set_tcp_nodelay(true);
    svr.set_read_timeout(600);
    svr.set_write_timeout(600);
    svr.set_payload_max_length(1024ull * 1024 * 1024);
    svr.set_default_headers({{"Access-Control-Allow-Origin", "*"}});

    svr.set_pre_routing_handler([&ctx](const httplib::Request & req, httplib::Response & res) {
        if (req.method == "OPTIONS") {
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            res.set_header("Access-Control-Allow-Headers", "*");
            res.set_header("Access-Control-Max-Age", "86400");
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!ctx.opt.api_key.empty() && req.path != "/health" && req.path != "/v1/health") {
            std::string auth = req.get_header_value("Authorization");
            const std::string bearer = "Bearer ";
            bool ok = auth.compare(0, bearer.size(), bearer) == 0 && auth.substr(bearer.size()) == ctx.opt.api_key;
            if (!ok) ok = req.get_header_value("X-Api-Key") == ctx.opt.api_key;
            if (!ok) {
                set_error(res, 401, "authentication_error", "invalid or missing API key");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.set_error_handler([](const httplib::Request & req, httplib::Response & res) {
        if (!res.body.empty()) return;   // already a JSON error from a handler
        if (res.status == 404) set_error(res, 404, "not_found_error", "no such endpoint: " + req.method + " " + req.path);
        else set_error(res, res.status, res.status >= 500 ? "server_error" : "invalid_request_error", "HTTP error " + std::to_string(res.status));
    });

    using Handler = void (*)(Context &, const httplib::Request &, httplib::Response &);
    auto wrap = [&ctx](Handler h) {
        return [&ctx, h](const httplib::Request & req, httplib::Response & res) {
            try {
                h(ctx, req, res);
            } catch (const HttpError & e) {
                set_error(res, e.status, e.type, e.what());
            } catch (const ChatError & e) {
                set_error(res, 400, "invalid_request_error", e.what());
            } catch (const nlohmann::json::exception & e) {
                set_error(res, 400, "invalid_request_error", e.what());
            } catch (const std::exception & e) {
                fprintf(stderr, "internal error in %s: %s\n", req.path.c_str(), e.what());
                set_error(res, 500, "server_error", e.what());
            }
        };
    };

    auto health = [](const httplib::Request &, httplib::Response & res) { set_json(res, ojson{{"status", "ok"}}); };
    svr.Get("/health", health);
    svr.Get("/v1/health", health);

    auto models = [&ctx](const httplib::Request &, httplib::Response & res) {
        ojson model = {{"id", ctx.opt.alias}, {"object", "model"}, {"created", (int64_t) std::time(nullptr)}, {"owned_by", "qwen"},
                       {"meta", {{"n_vocab", ctx.n_vocab}, {"n_ctx", ctx.max_ctx}}}};
        set_json(res, ojson{{"object", "list"}, {"data", ojson::array({model})}});
    };
    svr.Get("/v1/models", models);
    svr.Get("/models", models);

    svr.Post("/v1/chat/completions", wrap(handle_chat));
    svr.Post("/chat/completions", wrap(handle_chat));
    svr.Post("/v1/completions", wrap(handle_completions));
    svr.Post("/completions", wrap(handle_completions));
    svr.Post("/tokenize", wrap(handle_tokenize));
    svr.Post("/detokenize", wrap(handle_detokenize));
    svr.Post("/apply-template", wrap(handle_apply_template));

    int port = options.port;
    if (port == 0) {
        port = svr.bind_to_any_port(options.host);
        if (port < 0) {
            fprintf(stderr, "error: cannot bind to %s\n", options.host.c_str());
            return 1;
        }
    } else if (!svr.bind_to_port(options.host, port)) {
        fprintf(stderr, "error: cannot bind to %s:%d\n", options.host.c_str(), port);
        return 1;
    }

    g_server = &svr;
    struct sigaction sa {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);

    printf("listening on http://%s:%d\n", options.host.c_str(), port);
    fflush(stdout);
    const bool ok = svr.listen_after_bind();
    scheduler.shutdown();
    g_server = nullptr;
    return ok || g_shutdown ? 0 : 1;
}

}  // namespace qw
