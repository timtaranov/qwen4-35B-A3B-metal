// qwen4-server: OpenAI-compatible HTTP server for Qwen4-35B-A3B.
#include "engine.h"
#include "gguf.h"
#include "server.h"
#include "tokenizer.h"
#include "vision.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

// The model ships as two GGUF shards; the first one is the file to pass (it holds all metadata).
const char * DEFAULT_MODEL_NAME = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";

// Directory containing the running executable ("." if it cannot be determined).
std::string executable_dir(const char * argv0) {
    char raw[PATH_MAX] = {0};
#if defined(__APPLE__)
    uint32_t size = sizeof(raw);
    if (_NSGetExecutablePath(raw, &size) != 0) raw[0] = 0;
#endif
    if (!raw[0] && argv0) snprintf(raw, sizeof(raw), "%s", argv0);
    char resolved[PATH_MAX];
    std::string path = realpath(raw, resolved) ? resolved : raw;
    size_t slash = path.rfind('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

const char * MODEL_HINT =
    "Pass one with --model PATH, or set QWEN4_MODEL, or put\n"
    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf (and its second shard) in ./models/, next to\n"
    "this folder, or next to the executable.\n";

void usage(const char * prog, const std::string & default_model) {
    printf("usage: %s [options]\n\n"
           "  --model PATH     GGUF model file of Qwen4-35B-A3B (the first shard, ...-00001-of-00002.gguf).\n"
           "                   Without it: $QWEN4_MODEL, then\n"
           "                   %s\n"
           "                   in ./models/, next to this folder, or next to the executable\n"
           "  --host HOST      address to listen on (default: 127.0.0.1)\n"
           "  --port N         port to listen on, 0 = any free port (default: 8080)\n"
           "  --ctx N          maximum context length in tokens (default: engine default)\n"
           "  --batch N        prompt-processing batch size (default: engine default)\n"
           "  -np N, --parallel N\n"
           "                   requests answered at the same time, 1-12, or auto (default: auto = 8 with 96 GB of\n"
           "                   memory or more, 6 with 64 GB, 4 below that).  Further requests wait in line; each\n"
           "                   conversation held takes memory\n"
           "  --precise        exact weights everywhere: FP16 prompt processing (no INT8) and original GGUF\n"
           "                   decode weights (turns off default 8-bit decode of 16-bit matrices and --fast)\n"
           "  --fast           fastest decode: generate from 4-bit copies of dense non-expert matrices and\n"
           "                   output head (keeps original expert weights and prefill precision; not exact)\n"
           "  --draft N        tokens drafted per generation pass by the draft (MTP) block, 0-3\n"
           "                   (default 3; a copy of earlier context can extend a pass to 11 tokens for any\n"
           "                   N > 0; 0 turns drafting off.  Drafts are verified: the output is the same)\n"
           "  --mtp-model FILE take the draft (MTP) block from this GGUF instead of the model file\n"
           "                   (e.g. Qwen4-35B-A3B-mtp-Q8_0.gguf; the model files tested include one)\n"
           "  --engram FILE    take the n-gram embedding table from this GGUF instead of the model's second file\n"
           "                   (e.g. Qwen4-35B-A3B-engram-BF16.gguf_file).  Without it: $QWEN4_ENGRAM, else the\n"
           "                   second file\n"
           "  --mmproj PATH    image encoder of the model (e.g. Qwen4-35B-A3B-mmproj-BF16.gguf): accept images in\n"
           "                   chat requests.  Without it: $QWEN4_MMPROJ, else image input is refused\n"
           "  --image-max-tokens N\n"
           "                   larger images are scaled down to at most N tokens, 4-4096 (default 2116; one token\n"
           "                   covers 32 x 32 pixels)\n"
           "  --image-min-tokens N\n"
           "                   smaller images are scaled up to at least N tokens (default 8)\n"
           "  --keep-wired S   keep GPU memory wired for S seconds after the last request, 0 = forever\n"
           "                   (default: 1800; the first request after that pays ~0.5 s to re-map)\n"
           "  --keep-warm S    keep the GPU out of its idle power state for S seconds after the last\n"
           "                   request (default: 600, 0 = off; avoids ~0.3 s of latency after idling)\n"
           "  --alias NAME     model id reported by the API (default: qwen4-35b-a3b)\n"
           "  --api-key KEY    require 'Authorization: Bearer KEY'\n"
           "  --verbose        verbose engine logging\n"
           "  --help           show this help\n",
           prog, default_model.c_str());
}

bool parse_int(const char * s, int & out) {
    char * end = nullptr;
    long v = strtol(s, &end, 10);
    if (!*s || *end || v < 0 || v > INT_MAX) return false;
    out = (int) v;
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string exe_dir = executable_dir(argv[0]);
    const std::string default_model = DEFAULT_MODEL_NAME;
    std::string model;
    qw::EngineOptions eopt;
    qw::ServerOptions sopt;
    qw::VisionOptions vopt;
    std::string mmproj;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s requires a value\n", arg.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto int_value = [&](int & out, int min) {
            const char * v = value();
            if (!parse_int(v, out) || out < min) {
                fprintf(stderr, "error: invalid value for %s: %s\n", arg.c_str(), v);
                exit(2);
            }
        };
        if (arg == "--help" || arg == "-h") {
            usage(argv[0], default_model);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            model = value();
        } else if (arg == "--host") {
            sopt.host = value();
        } else if (arg == "--port") {
            int_value(sopt.port, 0);
            if (sopt.port > 65535) {
                fprintf(stderr, "error: invalid port\n");
                return 2;
            }
        } else if (arg == "--ctx" || arg == "-c") {
            int_value(eopt.max_ctx, 1);
        } else if (arg == "--batch" || arg == "-b") {
            int_value(eopt.batch, 1);
        } else if (arg == "--parallel" || arg == "-np" || arg == "--np") {
            const std::string v = value();
            if (v == "auto" || v == "-1") {
                eopt.parallel = 0;
            } else if (!parse_int(v.c_str(), eopt.parallel) || eopt.parallel < 1 || eopt.parallel > qw::EngineOptions::kMaxParallel) {
                fprintf(stderr, "error: %s must be auto or 1-%d\n", arg.c_str(), qw::EngineOptions::kMaxParallel);
                return 2;
            }
        } else if (arg == "--fast") {
            eopt.fast = true;
            eopt.precise = false;
        } else if (arg == "--precise") {
            eopt.precise = true;
            eopt.fast = false;
        } else if (arg == "--keep-wired") {
            int_value(eopt.keep_wired_s, 0);
        } else if (arg == "--keep-warm") {
            int_value(eopt.keep_warm_s, 0);
        } else if (arg == "--mtp-model") {
            eopt.mtp_model = value();
        } else if (arg == "--engram" || arg == "--ple") {
            eopt.engram = value();
        } else if (arg == "--mmproj") {
            mmproj = value();
        } else if (arg == "--image-max-tokens") {
            int_value(vopt.max_tokens, 4);
            if (vopt.max_tokens > 4096) {
                fprintf(stderr, "error: --image-max-tokens must be 4-4096\n");
                return 2;
            }
        } else if (arg == "--image-min-tokens") {
            int_value(vopt.min_tokens, 1);
            if (vopt.min_tokens > 4096) {
                fprintf(stderr, "error: --image-min-tokens must be 1-4096\n");
                return 2;
            }
        } else if (arg == "--draft") {
            int_value(eopt.draft, 0);
            if (eopt.draft > 3) eopt.draft = 3;
        } else if (arg == "--alias") {
            sopt.alias = value();
        } else if (arg == "--api-key") {
            sopt.api_key = value();
        } else if (arg == "--verbose" || arg == "-v") {
            eopt.verbose = true;
            sopt.verbose = true;
            vopt.verbose = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n\n", arg.c_str());
            usage(argv[0], default_model);
            return 2;
        }
    }

    // no --model: the environment, then the default file in the usual places
    if (model.empty()) {
        const char * env = getenv("QWEN4_MODEL");
        if (env && *env) model = env;
    }
    if (model.empty()) {
        // ./models/ of the current directory, then relative to the executable (the project folder):
        // its models/ folder, next to the project folder, the executable's own folder
        for (const std::string & dir : {std::string("models/"), exe_dir + "/models/", exe_dir + "/../", exe_dir + "/"}) {
            const std::string cand = dir + DEFAULT_MODEL_NAME;
            if (access(cand.c_str(), R_OK) == 0) { model = cand; break; }
        }
    }
    if (model.empty() || access(model.c_str(), R_OK) != 0) {
        if (model.empty()) fprintf(stderr, "error: no model file given\n\n%s", MODEL_HINT);
        else fprintf(stderr, "error: cannot read model file %s\n\n%s", model.c_str(), MODEL_HINT);
        return 1;
    }

    if (eopt.engram.empty()) {
        const char * env = getenv("QWEN4_ENGRAM");
        if (env && *env) eopt.engram = env;
    }
    if (!eopt.engram.empty() && access(eopt.engram.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read n-gram embedding table file %s\n", eopt.engram.c_str());
        return 1;
    }

    if (mmproj.empty()) {
        const char * env = getenv("QWEN4_MMPROJ");
        if (env && *env) mmproj = env;
    }
    if (!mmproj.empty() && access(mmproj.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read image encoder file %s\n", mmproj.c_str());
        return 1;
    }
    if (vopt.min_tokens > vopt.max_tokens) {
        fprintf(stderr, "error: --image-min-tokens is larger than --image-max-tokens\n");
        return 2;
    }

    try {
        char resolved[PATH_MAX];
        if (realpath(model.c_str(), resolved)) model = resolved;
        fprintf(stderr, "loading %s\n", model.c_str());
        qw::GGUF gguf(model);
        qw::Tokenizer tokenizer(gguf);
        std::unique_ptr<qw::Engine> engine = qw::Engine::create(gguf, eopt);
        std::unique_ptr<qw::Vision> vision;
        if (!mmproj.empty()) {
            vision = qw::Vision::create(mmproj, vopt);
            if (vision->dim() != engine->n_embd()) {
                fprintf(stderr, "error: the image encoder %s does not match this model (width %d, model %d)\n", mmproj.c_str(), vision->dim(), engine->n_embd());
                return 1;
            }
        }
        if (!eopt.engram.empty()) fprintf(stderr, "n-gram embedding table: %s\n", eopt.engram.c_str());
        fprintf(stderr, "model ready: vocab %d, context %d tokens, up to %d requests at once%s\n", engine->n_vocab(), engine->max_ctx(), engine->max_slots(), vision ? ", image input on" : "");
        return qw::run_server(*engine, tokenizer, gguf, sopt, vision.get());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
