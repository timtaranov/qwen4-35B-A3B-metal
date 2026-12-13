// Dev-only reference tool: runs upstream llama.cpp on a token-id file and dumps named intermediate tensors.
//   ref_dump model.gguf tokens.txt out.bin prefix[,prefix...] [n_batch]
// Record: int32 name length, name, int32 n_dims, int64 dims[4], float32 data (F32 tensors only).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>
static std::vector<std::string> g_pre;
static FILE * g_out;
static bool want(const char * n) {
    for (auto & p : g_pre) if (strncmp(n, p.c_str(), p.size()) == 0) return true;
    return false;
}
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return want(t->name);
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return true;
    const size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    if (t->type == GGML_TYPE_F32) ggml_backend_tensor_get(t, buf.data(), 0, n * 4);
    else { std::vector<int32_t> ib(n); ggml_backend_tensor_get(t, ib.data(), 0, n * 4); for (size_t i = 0; i < n; ++i) buf[i] = (float) ib[i]; }
    int32_t nl = (int32_t) strlen(t->name), nd = ggml_n_dims(t);
    int64_t d[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    fwrite(&nl, 4, 1, g_out); fwrite(t->name, 1, nl, g_out); fwrite(&nd, 4, 1, g_out); fwrite(d, 8, 4, g_out);
    fwrite(buf.data(), 4, n, g_out);
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s model.gguf tokens.txt out.bin prefixes [n_batch]\n", argv[0]); return 1; }
    { std::string s = argv[4]; size_t p = 0; while (true) { size_t q = s.find(',', p); g_pre.push_back(s.substr(p, q - p)); if (q == std::string::npos) break; p = q + 1; } }
    int n_batch = argc > 5 ? atoi(argv[5]) : 2048;
    std::vector<llama_token> toks; { std::ifstream f(argv[2]); long long t; while (f >> t) toks.push_back((llama_token) t); }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 999;
    // REF_SHARDS=a.gguf[,b.gguf]: extra files of the model (llama.cpp's --shard / --ple), e.g. another n-gram table
    std::vector<std::string> shards = {argv[1]};
    if (const char * e = getenv("REF_SHARDS")) { std::string s = e; size_t p = 0; while (true) { size_t q = s.find(',', p); shards.push_back(s.substr(p, q - p)); if (q == std::string::npos) break; p = q + 1; } }
    std::vector<const char *> paths; for (auto & s : shards) paths.push_back(s.c_str());
    llama_model * model = paths.size() > 1 ? llama_model_load_from_splits(paths.data(), paths.size(), mp) : llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) toks.size() + 64; cp.n_batch = n_batch; cp.n_ubatch = n_batch;
    cp.cb_eval = cb;
    llama_context * ctx = llama_init_from_model(model, cp);
    g_out = fopen(argv[3], "wb");
    llama_batch b = llama_batch_init(n_batch, 0, 1);
    int pos = 0;
    while (pos < (int) toks.size()) {
        int n = std::min(n_batch, (int) toks.size() - pos);
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) { b.token[i] = toks[pos + i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        pos += n;
    }
    fclose(g_out);
    fprintf(stderr, "dumped\n");
    _exit(0);
}
