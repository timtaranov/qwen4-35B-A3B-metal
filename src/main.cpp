// qwen4-server: OpenAI-compatible HTTP server for Qwen4-35B-A3B.
#include "engine.h"
#include "gguf.h"
#include "server.h"
#include "tokenizer.h"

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
           "  --draft N        tokens drafted per generation pass by the draft (MTP) block, 0-3\n"
           "                   (default 3; drafts are verified, so the output is the same for any N)\n"
           "  --mtp-model FILE take the draft (MTP) block from this GGUF instead of the model file\n"
           "                   (e.g. Qwen4-35B-A3B-mtp-Q8_0.gguf; the model files tested include one)\n"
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
        } else if (arg == "--keep-wired") {
            int_value(eopt.keep_wired_s, 0);
        } else if (arg == "--keep-warm") {
            int_value(eopt.keep_warm_s, 0);
        } else if (arg == "--mtp-model") {
            eopt.mtp_model = value();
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

    try {
        char resolved[PATH_MAX];
        if (realpath(model.c_str(), resolved)) model = resolved;
        fprintf(stderr, "loading %s\n", model.c_str());
        qw::GGUF gguf(model);
        qw::Tokenizer tokenizer(gguf);
        std::unique_ptr<qw::Engine> engine = qw::Engine::create(gguf, eopt);
        fprintf(stderr, "model ready: vocab %d, context %d tokens\n", engine->n_vocab(), engine->max_ctx());
        return qw::run_server(*engine, tokenizer, gguf, sopt);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
