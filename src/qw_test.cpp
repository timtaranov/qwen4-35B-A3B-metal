// Developer tool: run the engine on a token-id file, compare logits with a reference dump, time it.
//   qw-test MODEL TOKENS [--ref FILE] [--greedy N] [--sample N] [--draft N] [--batch N] [--cachetest]
// Image prompts: qw-test MODEL - --mtmd-ref DUMP (--mmproj FILE --image A.ppm[,B.ppm] | --nx N[,N]) [--greedy N]
//   takes the token layout from a dump of ref/tools/ref_mtmd.cpp and compares logits and greedy tokens with it;
//   the image rows come from our encoder, or with --nx (image tokens per row) from the dump, which tests the
//   engine alone.  --upto K evaluates only the first K tokens (for QW_DUMP comparisons at that position).
#include "engine.h"
#include "gguf.h"
#include "vision.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#include <unistd.h>

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void compare(const float * a, const float * b, int n, const char * what) {
    double maxd = 0, sum2 = 0, ref2 = 0;
    for (int i = 0; i < n; ++i) { double d = (double) a[i] - b[i]; maxd = std::max(maxd, fabs(d)); sum2 += d * d; ref2 += (double) b[i] * b[i]; }
    // KL(ref || ours) over softmax
    double ma = *std::max_element(a, a + n), mb = *std::max_element(b, b + n), za = 0, zb = 0;
    for (int i = 0; i < n; ++i) { za += exp(a[i] - ma); zb += exp(b[i] - mb); }
    double kl = 0;
    for (int i = 0; i < n; ++i) { double pb = exp(b[i] - mb) / zb; if (pb > 1e-12) kl += pb * ((b[i] - mb - log(zb)) - (a[i] - ma - log(za))); }
    int aa = (int) (std::max_element(a, a + n) - a), ab = (int) (std::max_element(b, b + n) - b);
    printf("%s: argmax %d vs ref %d (%s)  max|d|=%.4f  rel.rms=%.5f  KL=%.3g\n", what, aa, ab, aa == ab ? "same" : "DIFF", maxd, sqrt(sum2 / ref2), kl);
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf tokens.txt [--ref f] [--greedy n] [--batch n] [--repeat n] [--split k]\n", argv[0]); return 1; }
    std::string ref; int greedy = 0, batch = 4096, repeat = 1, split = 0; bool verbose = false, cachetest = false, lowmem = false, precise = false, gen8 = false; std::string tfdump, tfref; int tfn = 64; int aftergen = -1, sleepms = 0, draft = 3, nsample = 0; unsigned seed = 1; std::string mtpPath, engram, mtmdRef, mmproj; int upto = 0; std::vector<std::string> images; std::vector<int> imgNx;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--ref") ref = argv[++i];
        else if (a == "--greedy") greedy = atoi(argv[++i]);
        else if (a == "--batch") batch = atoi(argv[++i]);
        else if (a == "--repeat") repeat = atoi(argv[++i]);
        else if (a == "--split") split = atoi(argv[++i]);
        else if (a == "-v") verbose = true;
        else if (a == "--cachetest") cachetest = true;
        else if (a == "--low-mem") lowmem = true;
        else if (a == "--precise") precise = true;
        else if (a == "--gen8") gen8 = true;
        else if (a == "--after-gen") aftergen = atoi(argv[++i]);
        else if (a == "--sleep-ms") sleepms = atoi(argv[++i]);
        else if (a == "--draft") draft = atoi(argv[++i]);
        else if (a == "--mtp") mtpPath = argv[++i];
        else if (a == "--engram") engram = argv[++i];
        else if (a == "--sample") nsample = atoi(argv[++i]);
        else if (a == "--seed") seed = (unsigned) atoi(argv[++i]);
        else if (a == "--tf-dump") tfdump = argv[++i];
        else if (a == "--tf-ref") tfref = argv[++i];
        else if (a == "--tf-n") tfn = atoi(argv[++i]);
        else if (a == "--mtmd-ref") mtmdRef = argv[++i];
        else if (a == "--mmproj") mmproj = argv[++i];
        else if (a == "--upto") upto = atoi(argv[++i]);
        else if (a == "--image") { std::string l = argv[++i]; for (size_t b = 0, e; b <= l.size(); b = e + 1) { e = std::min(l.find(',', b), l.size()); images.push_back(l.substr(b, e - b)); } }
        else if (a == "--nx") { std::string l = argv[++i]; for (size_t b = 0, e; b <= l.size(); b = e + 1) { e = std::min(l.find(',', b), l.size()); imgNx.push_back(atoi(l.substr(b, e - b).c_str())); } }
    }
    std::vector<int32_t> toks; { std::ifstream f(argv[2]); long long t; while (f >> t) toks.push_back((int32_t) t); }
    try {
        qw::GGUF gguf(argv[1]);
        qw::EngineOptions opt; opt.batch = batch; opt.verbose = verbose; opt.draft = draft; opt.mtp_model = mtpPath; opt.engram = engram; opt.low_mem = lowmem; opt.precise = precise; opt.gen8 = gen8;
        double t0 = now_s();
        auto eng = qw::Engine::create(gguf, opt);
        printf("load: %.2fs, %zu prompt tokens\n", now_s() - t0, toks.size());
        const int nv = eng->n_vocab();

        if (!mtmdRef.empty()) {
            FILE * f = fopen(mtmdRef.c_str(), "rb"); int32_t nch = 0;
            if (!f || fread(&nch, 4, 1, f) != 1) { fprintf(stderr, "bad mtmd ref\n"); return 1; }
            std::vector<int32_t> p; int nImg = 0;
            std::unique_ptr<qw::Vision> vision;
            for (int c = 0; c < nch; ++c) {
                int32_t hdr[2]; if (fread(hdr, 4, 2, f) != 2) return 1;
                if (hdr[0] == 0) {
                    std::vector<int32_t> t(hdr[1]); if (fread(t.data(), 4, t.size(), f) != t.size()) return 1;
                    p.insert(p.end(), t.begin(), t.end());
                    continue;
                }
                int32_t dim; if (fread(&dim, 4, 1, f) != 1) return 1;
                std::vector<float> rows((size_t) hdr[1] * dim);
                if (fread(rows.data(), 4, rows.size(), f) != rows.size()) return 1;
                int nx = nImg < (int) imgNx.size() ? imgNx[nImg] : 0;
                if (!mmproj.empty() && nImg < (int) images.size()) {
                    std::ifstream im(images[nImg], std::ios::binary); std::string magic; int w = 0, h = 0, maxv = 0;
                    im >> magic >> w >> h >> maxv; im.get();
                    std::vector<uint8_t> rgb((size_t) w * h * 3); im.read((char *) rgb.data(), (std::streamsize) rgb.size());
                    qw::VisionOptions vo; vo.verbose = true;
                    if (!vision) vision = qw::Vision::create(mmproj, vo);
                    qw::ImageEmbedding e = vision->encode(rgb.data(), w, h);
                    if (e.data.size() != rows.size()) { fprintf(stderr, "image tokens differ from the reference\n"); return 1; }
                    rows = std::move(e.data);
                    nx = e.nx;
                }
                if (nx <= 0 || hdr[1] % nx) { fprintf(stderr, "give --mmproj and --image, or --nx (image tokens per row)\n"); return 1; }
                eng->set_image(nImg, nx, hdr[1] / nx, std::move(rows));
                for (int r = 0; r < hdr[1]; ++r) p.push_back(qw::Engine::image_token(nImg, r));
                ++nImg;
            }
            int32_t rv = 0; if (fread(&rv, 4, 1, f) != 1 || rv != nv) { fprintf(stderr, "the dump has no logits\n"); return 1; }
            std::vector<float> rl(nv); if (fread(rl.data(), 4, nv, f) != (size_t) nv) return 1;
            int32_t ng = 0; std::vector<int32_t> rg;
            if (fread(&ng, 4, 1, f) == 1 && ng > 0) { rg.resize(ng); if (fread(rg.data(), 4, ng, f) != (size_t) ng) return 1; }
            fclose(f);
            if (upto > 0 && upto < (int) p.size()) {     // only the first tokens (to compare dumps at that position)
                p.resize(upto);
                eng->set_prompt(p);
                printf("prompt cut to %d tokens\n", upto);
                return 0;
            }
            eng->set_prompt(p);
            auto tm = eng->timings();
            printf("prompt: %d tokens (%d images) in %.1f ms\n", tm.prompt_tokens, nImg, tm.prompt_ms);
            compare(eng->logits(), rl.data(), nv, "last");
            std::vector<int32_t> gen;
            for (int g = 0; g < greedy; ++g) {
                const float * l = eng->logits();
                gen.push_back((int32_t) (std::max_element(l, l + nv) - l));
                eng->append(gen.back());
            }
            size_t same = 0; while (same < gen.size() && same < rg.size() && gen[same] == rg[same]) ++same;
            if (greedy) {
                printf(" ours:"); for (auto t : gen) printf(" %d", t); printf("\n");
                printf(" matching prefix: %zu / %zu\n", same, std::min(gen.size(), rg.size()));
            }
            // the same prompt again must come from the cache
            eng->set_prompt(p);
            printf("again: %d evaluated, %d cached\n", eng->timings().prompt_tokens, eng->timings().prompt_cached);
            return 0;
        }

        std::vector<float> refAll; int refPos = 0, refV = 0; std::vector<int32_t> refGen; std::vector<float> refLast;
        if (!ref.empty()) {
            FILE * f = fopen(ref.c_str(), "rb"); int32_t hdr[2];
            if (!f || fread(hdr, 4, 2, f) != 2) { fprintf(stderr, "bad ref\n"); return 1; }
            refPos = hdr[0]; refV = hdr[1];
            refAll.resize((size_t) refPos * refV);
            if (fread(refAll.data(), 4, refAll.size(), f) != refAll.size()) return 1;
            int32_t ng = 0;
            if (fread(&ng, 4, 1, f) == 1 && ng > 0) {
                refGen.resize(ng); if (fread(refGen.data(), 4, ng, f) != (size_t) ng) return 1;
                refLast.resize(refV); if (fread(refLast.data(), 4, refV, f) != (size_t) refV) refLast.clear();
            }
            fclose(f);
            if (refV != nv) { fprintf(stderr, "vocab mismatch %d vs %d\n", refV, nv); return 1; }
        }

        if (!tfdump.empty() || !tfref.empty()) {
            // teacher-forced decode: dump the token path + logits, or follow a dumped path and report the divergence
            eng->set_prompt(toks);
            if (!tfdump.empty()) {
                FILE * f = fopen(tfdump.c_str(), "wb");
                fwrite(&tfn, 4, 1, f);
                for (int g = 0; g < tfn; ++g) {
                    const float * l = eng->logits();
                    int32_t best = (int32_t) (std::max_element(l, l + nv) - l);
                    fwrite(&best, 4, 1, f); fwrite(l, 4, nv, f);
                    eng->append(best);
                }
                fclose(f);
                printf("dumped %d teacher-forced steps\n", tfn);
            } else {
                FILE * f = fopen(tfref.c_str(), "rb");
                int n = 0; if (!f || fread(&n, 4, 1, f) != 1) return 1;
                std::vector<float> rl(nv); double klsum = 0, klmax = 0; int flips = 0;
                for (int g = 0; g < n; ++g) {
                    int32_t tok; if (fread(&tok, 4, 1, f) != 1 || fread(rl.data(), 4, nv, f) != (size_t) nv) return 1;
                    const float * a = eng->logits();
                    double ma = *std::max_element(a, a + nv), mb = *std::max_element(rl.begin(), rl.end()), za = 0, zb = 0;
                    for (int i = 0; i < nv; ++i) { za += exp(a[i] - ma); zb += exp(rl[i] - mb); }
                    double kl = 0;
                    for (int i = 0; i < nv; ++i) { double pb = exp(rl[i] - mb) / zb; if (pb > 1e-12) kl += pb * ((rl[i] - mb - log(zb)) - (a[i] - ma - log(za))); }
                    klsum += kl; klmax = std::max(klmax, kl);
                    flips += (std::max_element(a, a + nv) - a) != tok;
                    eng->append(tok);
                }
                fclose(f);
                printf("teacher-forced over %d steps: mean KL %.3g, max KL %.3g, argmax flips %d\n", n, klsum / n, klmax, flips);
            }
            return 0;
        }
        if (aftergen >= 0) {
            // prompt minus 100 tokens, generate N, optional idle, then the full prompt (rollback + 100 new tokens)
            std::vector<int32_t> pre(toks.begin(), toks.end() - 100);
            eng->set_prompt(pre);
            for (int g = 0; g < aftergen; ++g) { const float * l = eng->logits(); eng->append((int32_t) (std::max_element(l, l + nv) - l)); }
            if (sleepms > 0) usleep(sleepms * 1000);
            for (int r = 0; r < 3; ++r) {
                double t1 = now_s();
                eng->set_prompt(r == 0 ? toks : (r == 1 ? pre : toks));
                auto tm = eng->timings();
                printf("after %d generated tokens%s: %d evaluated (%d cached) in %.1f ms\n", aftergen, sleepms ? " + idle" : "", tm.prompt_tokens, tm.prompt_cached, (now_s() - t1) * 1e3);
            }
            return 0;
        }
        if (cachetest) {
            auto run = [&](const std::vector<int32_t> & t, const char * what) {
                double t1 = now_s();
                eng->set_prompt(t);
                auto tm = eng->timings();
                printf("%-28s %6d evaluated, %6d cached, %8.1f ms\n", what, tm.prompt_tokens, tm.prompt_cached, (now_s() - t1) * 1e3);
                return std::vector<float>(eng->logits(), eng->logits() + nv);
            };
            auto greedyN = [&](int n) { for (int g = 0; g < n; ++g) { const float * l = eng->logits(); eng->append((int32_t) (std::max_element(l, l + nv) - l)); } };
            auto A = run(toks, "fresh");
            greedyN(40);
            auto B2 = run(toks, "same prompt after gen");
            compare(B2.data(), A.data(), nv, "  vs fresh");
            greedyN(40);
            // auxiliary unrelated request (e.g. title generation) must not wipe the cached conversation
            std::vector<int32_t> aux(64); for (int i = 0; i < 64; ++i) aux[i] = 500 + i;
            run(aux, "unrelated aux request");
            auto B3 = run(toks, "same prompt after aux");
            compare(B3.data(), A.data(), nv, "  vs fresh");
            // continuation: prompt + generated-like tail
            std::vector<int32_t> t2 = toks; for (int i = 0; i < 300; ++i) t2.push_back(toks[100 + i]);
            auto C = run(t2, "extended (rollback to end)");
            greedyN(10);
            // edit near the end: change the last 5 tokens
            std::vector<int32_t> t3(toks.begin(), toks.end() - 5); for (int i = 0; i < 12; ++i) t3.push_back(toks[200 + i]);
            auto Dd = run(t3, "edited tail (light ckpt)");
            // deep edit
            std::vector<int32_t> t4(toks.begin(), toks.begin() + toks.size() / 3); for (int i = 0; i < 50; ++i) t4.push_back(toks[300 + i]);
            auto E = run(t4, "deep edit");
            eng->reset(); auto C0 = run(t2, "fresh t2"); compare(C.data(), C0.data(), nv, "  extended vs fresh");
            eng->reset(); auto D0 = run(t3, "fresh t3"); compare(Dd.data(), D0.data(), nv, "  edited vs fresh");
            eng->reset(); auto E0 = run(t4, "fresh t4"); compare(E.data(), E0.data(), nv, "  deep vs fresh");
            return 0;
        }
        if (refPos > 1) {
            // per-position reference: feed the prompt one prefix at a time through append()
            eng->set_prompt({toks[0]});
            for (int i = 0; i < refPos; ++i) {
                if (i > 0) eng->append(toks[i]);
                if (i < 4 || i == refPos - 1 || i % 8 == 0) { char w[32]; snprintf(w, sizeof w, "pos %d", i); compare(eng->logits(), refAll.data() + (size_t) i * nv, nv, w); }
            }
            eng->reset();
        }
        for (int r = 0; r < repeat; ++r) {
            eng->reset();
            if (split > 0 && split < (int) toks.size()) {
                eng->set_prompt(std::vector<int32_t>(toks.begin(), toks.begin() + split));
            }
            t0 = now_s();
            eng->set_prompt(toks);
            double dt = now_s() - t0;
            auto tm = eng->timings();
            printf("prompt: %d tokens (%d cached) in %.1f ms -> %.1f tok/s\n", tm.prompt_tokens, tm.prompt_cached, dt * 1e3, tm.prompt_tokens / dt);
        }
        if (!refAll.empty()) compare(eng->logits(), refAll.data() + (size_t) (refPos - 1) * nv, nv, "last");
        if (nsample > 0) {
            // the model's default sampler: temperature 1, top-k 20, top-p 0.95
            uint64_t rs = seed * 0x9E3779B97F4A7C15ull + 1;
            auto rnd = [&]() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0; };
            t0 = now_s();
            int n = 0;
            for (; n < nsample; ++n) {
                const float * l = eng->logits();
                std::vector<int> idx(nv); std::iota(idx.begin(), idx.end(), 0);
                std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](int a, int b) { return l[a] > l[b]; });
                double p[20], z = 0;
                for (int i = 0; i < 20; ++i) { p[i] = exp((double) l[idx[i]] - l[idx[0]]); z += p[i]; }
                int keep = 0; double c = 0;
                while (keep < 20) { c += p[keep] / z; ++keep; if (c >= 0.95) break; }
                double z2 = 0; for (int i = 0; i < keep; ++i) z2 += p[i];
                double u = rnd() * z2; int pick = 0;
                for (; pick < keep - 1; ++pick) { u -= p[pick]; if (u < 0) break; }
                const int tok = idx[pick];
                if (tok == 248046 || tok == 248044) break;
                eng->append(tok);
            }
            double dt = now_s() - t0;
            printf("sampled: %d tokens in %.1f ms -> %.2f tok/s\n", n, dt * 1e3, n / dt);
        }
        if (greedy > 0) {
            std::vector<int32_t> gen;
            t0 = now_s();
            for (int g = 0; g < greedy; ++g) {
                const float * l = eng->logits();
                int best = (int) (std::max_element(l, l + nv) - l);
                gen.push_back(best);
                eng->append(best);
            }
            double dt = now_s() - t0;
            printf("greedy: %d tokens in %.1f ms -> %.2f tok/s\n ours:", greedy, dt * 1e3, greedy / dt);
            for (auto t : gen) printf(" %d", t);
            printf("\n");
            if (!refGen.empty()) {
                printf(" ref: "); for (auto t : refGen) printf(" %d", t); printf("\n");
                size_t same = 0; while (same < gen.size() && same < refGen.size() && gen[same] == refGen[same]) ++same;
                printf(" matching prefix: %zu / %zu\n", same, std::min(gen.size(), refGen.size()));
                if (same == refGen.size() && gen.size() == refGen.size() && !refLast.empty()) compare(eng->logits(), refLast.data(), nv, "after greedy");
            }
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
