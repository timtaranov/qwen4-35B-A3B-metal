// Dev-only reference tool: runs upstream llama.cpp (libmtmd) on a prompt with images and dumps the image
// embeddings, the token layout and the logits after the prompt.  Not part of the engine; used to validate it.
//   ref_mtmd model.gguf mmproj.gguf image.ppm[,image2.ppm...] prompt.txt out.bin [n_greedy] [max_image_tokens]
// prompt.txt holds the rendered chat prompt with <|vision_start|><|image_pad|><|vision_end|> where the image goes.
// Environment: REF_TENSORS=file dumps the named tensors of the encoder graph ([i32 len][name][i32 ne[4]][i64 bytes][data]...);
//              REF_NO_LLM=1 stops after the image embeddings;
//              REF_DUMP=file dumps tensors of the language model while it reads the prompt, in the record format of
//              ref_dump.cpp (one record per chunk), REF_DUMP_PREFIXES=a,b,.. chooses them by name prefix.
// out.bin: [i32 n_chunks] then per chunk [i32 type (0 text, 1 image)][i32 n] and n token ids or n * n_embd floats
//          (image chunks: [i32 n_embd] first); then [i32 vocab][logits][i32 n_gen][gen tokens].
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static FILE * g_tensors = nullptr;
static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return t->name[0] != 0 && t->type == GGML_TYPE_F32;
    const int32_t len = (int32_t) strlen(t->name);
    int32_t ne[4] = {(int32_t) t->ne[0], (int32_t) t->ne[1], (int32_t) t->ne[2], (int32_t) t->ne[3]};
    std::vector<uint8_t> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    const int64_t nbytes = (int64_t) data.size();
    fwrite(&len, 4, 1, g_tensors); fwrite(t->name, 1, len, g_tensors); fwrite(ne, 4, 4, g_tensors); fwrite(&nbytes, 8, 1, g_tensors);
    fwrite(data.data(), 1, data.size(), g_tensors);
    return true;
}

static FILE * g_dump = nullptr;
static std::vector<std::string> g_pre;
static bool cb_dump(struct ggml_tensor * t, bool ask, void *) {
    if (!g_dump) return false;
    if (ask) { for (auto & p : g_pre) if (strncmp(t->name, p.c_str(), p.size()) == 0) return true; return false; }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return true;
    const size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    if (t->type == GGML_TYPE_F32) ggml_backend_tensor_get(t, buf.data(), 0, n * 4);
    else { std::vector<int32_t> ib(n); ggml_backend_tensor_get(t, ib.data(), 0, n * 4); for (size_t i = 0; i < n; ++i) buf[i] = (float) ib[i]; }
    int32_t nl = (int32_t) strlen(t->name), nd = ggml_n_dims(t);
    int64_t d[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    fwrite(&nl, 4, 1, g_dump); fwrite(t->name, 1, nl, g_dump); fwrite(&nd, 4, 1, g_dump); fwrite(d, 8, 4, g_dump);
    fwrite(buf.data(), 4, n, g_dump);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s model.gguf mmproj.gguf image.ppm[,image2.ppm...] prompt.txt out.bin [n_greedy] [max_image_tokens]\n", argv[0]); return 1; }
    const int n_greedy = argc > 6 ? atoi(argv[6]) : 0;
    // images: binary PPM files (P6, maxval 255), comma-separated, one per placeholder of the prompt
    struct Img { std::vector<unsigned char> rgb; int w = 0, h = 0; };
    std::vector<Img> imgs;
    {
        std::stringstream list(argv[3]);
        std::string path;
        while (std::getline(list, path, ',')) {
            Img im;
            std::ifstream f(path, std::ios::binary);
            std::string magic; int maxv = 0;
            f >> magic >> im.w >> im.h >> maxv; f.get();
            if (magic != "P6" || maxv != 255) { fprintf(stderr, "bad ppm %s\n", path.c_str()); return 1; }
            im.rgb.resize((size_t) im.w * im.h * 3);
            f.read((char *) im.rgb.data(), (std::streamsize) im.rgb.size());
            imgs.push_back(std::move(im));
        }
    }
    std::string prompt; { std::ifstream f(argv[4]); std::stringstream ss; ss << f.rdbuf(); prompt = ss.str(); }

    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 999;
    if (getenv("REF_NO_LLM")) mp.vocab_only = false;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto mcp = mtmd_context_params_default();
    mcp.use_gpu = !getenv("REF_CPU");
    mcp.print_timings = true;
    mcp.warmup = false;
    if (argc > 7) mcp.image_max_tokens = atoi(argv[7]);
    if (getenv("REF_TENSORS")) { g_tensors = fopen(getenv("REF_TENSORS"), "wb"); mcp.cb_eval = cb_eval; }
    mtmd_context * mctx = mtmd_init_from_file(argv[2], model, mcp);
    if (!mctx) return 1;
    {   // libmtmd writes the vision start and end tokens itself, and has its own marker text
        const std::string from = "<|vision_start|><|image_pad|><|vision_end|>", to = mtmd_get_marker(mctx);
        size_t n = 0;
        for (size_t at = prompt.find(from); at != std::string::npos; at = prompt.find(from, at + to.size())) { prompt.replace(at, from.size(), to); ++n; }
        if (n != imgs.size()) { fprintf(stderr, "the prompt has %zu image placeholders for %zu images\n", n, imgs.size()); return 1; }
    }

    std::vector<const mtmd_bitmap *> bmps;
    for (const Img & im : imgs) bmps.push_back(mtmd_bitmap_init((uint32_t) im.w, (uint32_t) im.h, im.rgb.data()));
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
    if (int r = mtmd_tokenize(mctx, chunks, &text, bmps.data(), bmps.size())) { fprintf(stderr, "tokenize failed: %d\n", r); return 1; }

    FILE * out = fopen(argv[5], "wb");
    const int32_t n_chunks = (int32_t) mtmd_input_chunks_size(chunks);
    const int32_t n_embd = llama_model_n_embd_inp(model);
    fwrite(&n_chunks, 4, 1, out);
    for (int32_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, (size_t) i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0; const llama_token * t = mtmd_input_chunk_get_tokens_text(c, &n);
            const int32_t hdr[2] = {0, (int32_t) n};
            fwrite(hdr, 4, 2, out); fwrite(t, 4, n, out);
            printf("chunk %d: text, %zu tokens:", i, n); for (size_t k = 0; k < n; ++k) printf(" %d", t[k]); printf("\n");
        } else {
            const int32_t n = (int32_t) mtmd_input_chunk_get_n_tokens(c);
            if (mtmd_encode_chunk(mctx, c)) { fprintf(stderr, "encode failed\n"); return 1; }
            const int32_t hdr[3] = {1, n, n_embd};
            fwrite(hdr, 4, 3, out); fwrite(mtmd_get_output_embd(mctx), 4, (size_t) n * n_embd, out);
            printf("chunk %d: image, %d tokens x %d\n", i, n, n_embd);
        }
    }
    if (g_tensors) fclose(g_tensors);
    if (getenv("REF_NO_LLM")) { fclose(out); return 0; }

    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) mtmd_helper_get_n_tokens(chunks) + n_greedy + 64; cp.n_batch = 2048; cp.n_ubatch = 2048;
    if (getenv("REF_DUMP")) {
        g_dump = fopen(getenv("REF_DUMP"), "wb");
        std::stringstream ps(getenv("REF_DUMP_PREFIXES") ? getenv("REF_DUMP_PREFIXES") : "ffn_moe_logits");
        std::string p;
        while (std::getline(ps, p, ',')) g_pre.push_back(p);
        cp.cb_eval = cb_dump;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    llama_pos pos = 0;
    if (mtmd_helper_eval_chunks(mctx, ctx, chunks, 0, 0, 2048, true, &pos)) { fprintf(stderr, "eval failed\n"); return 1; }
    if (g_dump) { fclose(g_dump); g_dump = nullptr; }
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    fwrite(&nv, 4, 1, out); fwrite(llama_get_logits_ith(ctx, -1), 4, nv, out);
    std::vector<llama_token> gen;
    llama_batch b = llama_batch_init(1, 0, 1);
    for (int g = 0; g < n_greedy; ++g) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        const int best = (int) (std::max_element(lg, lg + nv) - lg);
        gen.push_back(best);
        b.n_tokens = 1; b.token[0] = best; b.pos[0] = pos++; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
        if (llama_decode(ctx, b)) return 1;
    }
    const int32_t ng = (int32_t) gen.size(); fwrite(&ng, 4, 1, out); fwrite(gen.data(), 4, gen.size(), out);
    fclose(out);
    printf("positions: %d\ngreedy:", (int) pos); for (auto t : gen) printf(" %d", t); printf("\n");
    return 0;
}
