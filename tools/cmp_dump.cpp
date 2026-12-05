// Developer tool: compare a QW_DUMP file of the engine with a dump made by ref/tools/ref_dump (llama.cpp).
//   cmp_dump ours.bin ref.bin [threshold]
// Records are matched by name; the k-th record of a name is compared with the k-th of the same name.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

struct Rec { std::string name; int64_t dims[4]; const float * data; size_t n; };

static std::vector<Rec> load(const char * path) {
    const int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) { perror(path); exit(1); }
    const uint8_t * p = (const uint8_t *) mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    std::vector<Rec> out;
    size_t o = 0;
    while (o + 4 <= (size_t) st.st_size) {
        Rec r;
        int32_t nl; memcpy(&nl, p + o, 4); o += 4;
        r.name.assign((const char *) p + o, nl); o += nl;
        o += 4;
        memcpy(r.dims, p + o, 32); o += 32;
        r.n = (size_t) (r.dims[0] * r.dims[1] * r.dims[2] * r.dims[3]);
        r.data = (const float *) (p + o);   // may be unaligned; read with memcpy
        o += r.n * 4;
        out.push_back(r);
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ours.bin ref.bin [threshold [record-for-per-row-errors]]\n", argv[0]); return 1; }
    const double thr = argc > 3 ? atof(argv[3]) : 0;
    std::vector<Rec> a = load(argv[1]), b = load(argv[2]);
    std::map<std::string, std::vector<const Rec *>> ref;
    for (const Rec & r : b) ref[r.name].push_back(&r);
    std::map<std::string, int> seen;
    for (const Rec & r : a) {
        const int k = seen[r.name]++;
        std::string rn = r.name;
        bool lastRow = false;
        if (rn == "result_output_last") { rn = "result_output"; lastRow = true; }
        auto it = ref.find(rn);
        if (it == ref.end() || k >= (int) it->second.size()) { if (thr == 0) printf("%-24s #%d  (no reference)\n", r.name.c_str(), k); continue; }
        const Rec & q = *it->second[k];
        size_t n = std::min(r.n, q.n), qo = 0;
        if (r.n < q.n && q.n % r.n == 0) lastRow = true;     // fewer rows than the reference: compare with its last rows
        if (lastRow) { n = r.n; qo = q.n - n; }
        double d2 = 0, r2 = 0, mx = 0;
        for (size_t i = 0; i < n; ++i) {
            float x, y; memcpy(&x, (const uint8_t *) r.data + i * 4, 4); memcpy(&y, (const uint8_t *) q.data + (qo + i) * 4, 4);
            const double d = (double) x - y;
            d2 += d * d; r2 += (double) y * y; mx = std::max(mx, fabs(d));
        }
        const double rel = sqrt(d2 / (r2 + 1e-30));
        if (argc > 5 && !lastRow) {
            // one row of every record
            const size_t re = (size_t) r.dims[0], row = (size_t) atol(argv[5]);
            if ((row + 1) * re > n) continue;
            double e2 = 0, q2 = 0, o2 = 0, mxo = 0;
            for (size_t i = row * re; i < (row + 1) * re; ++i) {
                float x, y; memcpy(&x, (const uint8_t *) r.data + i * 4, 4); memcpy(&y, (const uint8_t *) q.data + i * 4, 4);
                e2 += ((double) x - y) * ((double) x - y); q2 += (double) y * y; o2 += (double) x * x; mxo = std::max(mxo, (double) fabs(y));
            }
            printf("%-24s #%d row %zu: rel.rms=%.5f  ref.rms=%.4g ours.rms=%.4g ref.max=%.4g\n", r.name.c_str(), k, row, sqrt(e2 / (q2 + 1e-30)), sqrt(q2 / re), sqrt(o2 / re), mxo);
            continue;
        }
        if (argc > 4 && r.name == argv[4] && !lastRow) {
            // per-row errors of one record
            const size_t re = (size_t) r.dims[0];
            for (size_t row = 0; row < n / re; ++row) {
                double e2 = 0, q2 = 0;
                for (size_t i = row * re; i < (row + 1) * re; ++i) {
                    float x, y; memcpy(&x, (const uint8_t *) r.data + i * 4, 4); memcpy(&y, (const uint8_t *) q.data + i * 4, 4);
                    e2 += ((double) x - y) * ((double) x - y); q2 += (double) y * y;
                }
                printf("    row %zu: rel.rms=%.5f\n", row, sqrt(e2 / (q2 + 1e-30)));
            }
        }
        if (rel >= thr) printf("%-24s #%d  n=%zu%s  rel.rms=%.5f  max|d|=%.4g  ref.rms=%.4g\n", r.name.c_str(), k, n, r.n != q.n && !lastRow ? " (size differs)" : "", rel, mx, sqrt(r2 / n));
    }
    return 0;
}
