// Image encoder of Qwen4-35B-A3B (projector type "qwen3vl_merger"): a ViT with learned position embeddings resized
// to the image and 2-D rotary positions; 2 x 2 patches are merged and projected to the language model's width.
// Follows llama.cpp's tools/mtmd implementation.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include "vision.h"
#include "gguf.h"
#include "kernels_vision_metal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace qw {

namespace {

struct GemmArgs { uint32_t N, M, K, ldb, ldc, lda, pad1, pad2; };
struct LnArgs { uint32_t N, useAdd, inPlace; float eps; };
struct QkvArgs { uint32_t N, ldv; float qscale; uint32_t pad; };
struct SmArgs { uint32_t N, ldS, head, pad1; };
struct CvtArgs { uint32_t N, K, pad0, pad1; };
struct MergeArgs { uint32_t gw, gh, pad0, pad1; };

struct B {
    id<MTLBuffer> buf; size_t off;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline uint16_t f32_to_f16(float f) { __fp16 h = (__fp16) f; uint16_t u; memcpy(&u, &h, 2); return u; }

// tensor data -> floats (F32, F16, BF16, Q8_0)
void to_f32(const GGTensor & t, float * dst) {
    const size_t n = t.nelements();
    switch (t.type) {
        case GG_F32: memcpy(dst, t.data, n * 4); break;
        case GG_F16: for (size_t i = 0; i < n; ++i) { __fp16 h; memcpy(&h, t.data + i * 2, 2); dst[i] = (float) h; } break;
        case GG_BF16:
            for (size_t i = 0; i < n; ++i) { uint16_t b; memcpy(&b, t.data + i * 2, 2); const uint32_t u = (uint32_t) b << 16; memcpy(dst + i, &u, 4); }
            break;
        case GG_Q8_0:
            if (n % 32) throw std::runtime_error("vision: unexpected Q8_0 tensor size: " + t.name);
            for (size_t b = 0; b < n / 32; ++b) {
                const uint8_t * blk = t.data + b * 34;
                __fp16 d; memcpy(&d, blk, 2);
                for (int k = 0; k < 32; ++k) dst[b * 32 + k] = (float) d * (float) (int8_t) blk[2 + k];
            }
            break;
        default: throw std::runtime_error("vision: unsupported tensor type " + std::to_string(t.type) + " for " + t.name);
    }
}

// Pillow's separable bicubic resampling (a = -0.5, widened when shrinking, 22-bit fixed point), as llama.cpp uses
// it: rows first, then columns.
struct Resampler {
    int ksize = 0;
    std::vector<int> bounds;
    std::vector<int32_t> weights;
    Resampler(int inSize, int outSize) {
        const double scale = (double) inSize / outSize, fscale = std::max(1.0, scale), support = 2.0 * fscale;
        ksize = (int) std::ceil(support) * 2 + 1;
        bounds.resize((size_t) outSize * 2);
        weights.resize((size_t) outSize * ksize);
        std::vector<double> pre(ksize);
        auto filt = [](double x) {
            const double a = -0.5;
            if (x < 0) x = -x;
            if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
            if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
            return 0.0;
        };
        for (int xx = 0; xx < outSize; ++xx) {
            const double center = (xx + 0.5) * scale;
            int xmin = (int) (center - support + 0.5); if (xmin < 0) xmin = 0;
            int xmax = (int) (center + support + 0.5); if (xmax > inSize) xmax = inSize;
            xmax -= xmin;
            double ww = 0;
            for (int x = 0; x < xmax; ++x) { pre[x] = filt((x + xmin - center + 0.5) / fscale); ww += pre[x]; }
            for (int x = 0; x < ksize; ++x) {
                const double w = x < xmax ? (ww != 0.0 ? pre[x] / ww : pre[x]) : 0.0;
                weights[(size_t) xx * ksize + x] = (int32_t) (w * 4194304.0 + (w < 0 ? -0.5 : 0.5));
            }
            bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
        }
    }
};

inline uint8_t clip8(int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); }

std::vector<uint8_t> resize_bicubic(const uint8_t * src, int w, int h, int ow, int oh) {
    const Resampler rx(w, ow), ry(h, oh);
    std::vector<uint8_t> tmp((size_t) ow * h * 3), out((size_t) ow * oh * 3);
    const uint8_t * tp = tmp.data();
    uint8_t * tw = tmp.data(), * op = out.data();
    dispatch_apply((size_t) h, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t yy) {
        const uint8_t * row = src + yy * (size_t) w * 3;
        for (int xx = 0; xx < ow; ++xx) {
            const int32_t * k = &rx.weights[(size_t) xx * rx.ksize];
            const uint8_t * p = row + (size_t) rx.bounds[xx * 2] * 3;
            int32_t s0 = 1 << 21, s1 = 1 << 21, s2 = 1 << 21;
            for (int x = 0; x < rx.bounds[xx * 2 + 1]; ++x, p += 3) { s0 += p[0] * k[x]; s1 += p[1] * k[x]; s2 += p[2] * k[x]; }
            uint8_t * o = tw + (yy * (size_t) ow + xx) * 3;
            o[0] = clip8(s0 >> 22); o[1] = clip8(s1 >> 22); o[2] = clip8(s2 >> 22);
        }
    });
    dispatch_apply((size_t) oh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t yy) {
        const int32_t * k = &ry.weights[yy * (size_t) ry.ksize];
        const int ymin = ry.bounds[yy * 2], ycnt = ry.bounds[yy * 2 + 1];
        for (int xx = 0; xx < ow; ++xx) {
            int32_t s0 = 1 << 21, s1 = 1 << 21, s2 = 1 << 21;
            for (int y = 0; y < ycnt; ++y) {
                const uint8_t * p = tp + ((size_t) (ymin + y) * ow + xx) * 3;
                s0 += p[0] * k[y]; s1 += p[1] * k[y]; s2 += p[2] * k[y];
            }
            uint8_t * o = op + (yy * (size_t) ow + xx) * 3;
            o[0] = clip8(s0 >> 22); o[1] = clip8(s1 >> 22); o[2] = clip8(s2 >> 22);
        }
    });
    return out;
}

struct LayerV {
    id<MTLBuffer> qkv, out, up, down;     // FP16 weights
    size_t oLn1w, oLn1b, oLn2w, oLn2b, oQkvB, oOutB, oUpB, oDownB;   // float offsets into `small`
};

class VisionImpl : public Vision {
public:
    VisionImpl(const std::string & path, const VisionOptions & o);
    int dim() const override { return OUT; }
    int n_tokens(int w, int h) const override { int tw, th; target_size(w, h, &tw, &th); return (tw / (PS * MG)) * (th / (PS * MG)); }
    ImageEmbedding encode(const uint8_t * rgb, int w, int h) override;
    std::vector<uint8_t> decode(const uint8_t * data, size_t len, int * w, int * h) const override { return decode_image(data, len, w, h); }

private:
    VisionOptions opt;
    int VD = 0, VH = 0, VDH = 0, VF = 0, NL = 0, PS = 0, MG = 0, OUT = 0, GRID = 0, MMH = 0;
    float eps = 1e-6f, mean[3] = {0.5f, 0.5f, 0.5f}, stdv[3] = {0.5f, 0.5f, 0.5f};
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;

    std::vector<LayerV> layers;
    id<MTLBuffer> wPatch, wMM1, wMM2, small;
    size_t oPostW = 0, oPostB = 0, oMM1B = 0, oMM2B = 0, oOnes = 0, oZeros = 0;
    std::vector<float> posEmbd, patchBias;              // [GRID * GRID][VD], [VD]

    int cap = 0;                                         // positions the work buffers hold
    id<MTLBuffer> bX, bPatch, bY, bP, bQ, bK, bVt, bS, bPr, bInv, bO, bT, bF, bFh, bRope, bG, bG2, bOut;

    id<MTLBuffer> new_buf(size_t bytes);
    id<MTLBuffer> weight_f16(const GGUF & g, std::initializer_list<const char *> names, size_t rows, size_t K);
    id<MTLComputePipelineState> pipe(const char * name);
    void begin();
    void flush();
    template <typename T> void setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T> void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads);
    template <typename T> void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc, uint32_t lda);
    void ensure(int N);
    void target_size(int w, int h, int * tw, int * th) const;
    // QW_VPROF=1: time per stage (forces a GPU sync at each stage boundary)
    bool profOn = getenv("QW_VPROF") != nullptr;
    double profT = 0;
    std::map<std::string, double> profAcc;
    void prof(const char * label) {
        if (!profOn) return;
        flush();
        const double t = now_ms();
        profAcc[label] += t - profT;
        profT = t;
    }
};

id<MTLBuffer> VisionImpl::new_buf(size_t bytes) {
    bytes = (bytes + 16383) & ~(size_t) 16383;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("vision: failed to allocate a " + std::to_string(bytes >> 20) + " MiB Metal buffer");
    return b;
}

// rows of one or more [rows_i][K] tensors, concatenated, as FP16
id<MTLBuffer> VisionImpl::weight_f16(const GGUF & g, std::initializer_list<const char *> names, size_t rows, size_t K) {
    id<MTLBuffer> b = new_buf(rows * K * 2);
    uint16_t * dst = (uint16_t *) b.contents;
    size_t at = 0;
    for (const char * nm : names) {
        const GGTensor & t = g.get(nm);
        const size_t n = t.nelements();
        if (n % K || at + n > rows * K) throw std::runtime_error(std::string("vision: unexpected shape for ") + nm);
        if (t.type == GG_F16) memcpy(dst + at, t.data, n * 2);
        else {
            std::vector<float> f(n);
            to_f32(t, f.data());
            const float * fp = f.data();
            uint16_t * d = dst + at;
            const size_t chunk = 1 << 16;
            dispatch_apply((n + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                for (size_t i = c * chunk; i < std::min(n, (c + 1) * chunk); ++i) d[i] = f32_to_f16(fp[i]);
            });
        }
        at += n;
    }
    if (at != rows * K) throw std::runtime_error("vision: unexpected weight size");
    return b;
}

VisionImpl::VisionImpl(const std::string & path, const VisionOptions & o) : opt(o) {
    const GGUF g(path);
    if (g.str("general.architecture", "") != "clip" || g.str("clip.projector_type", "") != "qwen3vl_merger")
        throw std::runtime_error("vision: " + path + " is not a Qwen image encoder (projector type qwen3vl_merger)");
    if (g.has("clip.vision.is_deepstack_layers") && g.find("v.deepstack.0.fc1.weight"))
        throw std::runtime_error("vision: encoders with deepstack layers are not supported");
    VD = (int) g.u64("clip.vision.embedding_length");
    VF = (int) g.u64("clip.vision.feed_forward_length");
    VH = (int) g.u64("clip.vision.attention.head_count");
    NL = (int) g.u64("clip.vision.block_count");
    PS = (int) g.u64("clip.vision.patch_size");
    MG = (int) g.u64("clip.vision.spatial_merge_size", 2);
    OUT = (int) g.u64("clip.vision.projection_dim");
    eps = (float) g.f64("clip.vision.attention.layer_norm_epsilon", 1e-6);
    VDH = VD / VH;
    if (VD % VH || VDH % 8 || VD % 32 || VF % 4 || MG != 2 || PS <= 0 || NL <= 0) throw std::runtime_error("vision: unsupported encoder dimensions");
    for (int c = 0; c < 3; ++c) {
        if (g.has("clip.vision.image_mean")) mean[c] = (float) g.f64_array("clip.vision.image_mean").at(c);
        if (g.has("clip.vision.image_std")) stdv[c] = (float) g.f64_array("clip.vision.image_std").at(c);
    }
    opt.max_tokens = std::max(4, std::min(opt.max_tokens, 4096));
    opt.min_tokens = std::max(1, std::min(opt.min_tokens, opt.max_tokens));

    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("vision: no Metal device");
    queue = [dev newCommandQueue];
    NSString * src = [[NSString alloc] initWithBytes:kernels_vision_metal_src length:kernels_vision_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * co = [MTLCompileOptions new];
    co.languageVersion = MTLLanguageVersion4_0;
    co.mathMode = MTLMathModeSafe;
    co.preprocessorMacros = @{@"VD": @(VD), @"VH": @(VH), @"VDH": @(VDH), @"VF": @(VF), @"VMG": @(MG)};
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:co error:&err];
    if (!lib) throw std::runtime_error(std::string("vision: GPU kernel compilation failed: ") + err.localizedDescription.UTF8String);

    // small float tensors
    std::vector<float> sm;
    auto put = [&](const std::string & name, size_t n, bool optional = false) {
        const size_t at = sm.size();
        sm.resize(at + n, 0.0f);
        const GGTensor * t = g.find(name);
        if (!t) { if (!optional) throw std::runtime_error("vision: missing tensor " + name); return at; }
        if (t->nelements() != n) throw std::runtime_error("vision: unexpected shape for " + name);
        to_f32(*t, sm.data() + at);
        return at;
    };
    oPostW = put("v.post_ln.weight", VD); oPostB = put("v.post_ln.bias", VD);
    oZeros = put("", VD, true);
    oOnes = put("", VD, true);
    for (int i = 0; i < VD; ++i) sm[oOnes + i] = 1.0f;
    layers.resize(NL);
    for (int l = 0; l < NL; ++l) {
        LayerV & L = layers[l];
        const std::string p = "v.blk." + std::to_string(l) + ".";
        L.oLn1w = put(p + "ln1.weight", VD); L.oLn1b = put(p + "ln1.bias", VD);
        L.oLn2w = put(p + "ln2.weight", VD); L.oLn2b = put(p + "ln2.bias", VD);
        L.oQkvB = put(p + "attn_qkv.bias", 3 * (size_t) VD);
        L.oOutB = put(p + "attn_out.bias", VD);
        L.oUpB = put(p + "ffn_up.bias", VF); L.oDownB = put(p + "ffn_down.bias", VD);
        const std::string qkv = p + "attn_qkv.weight", ow = p + "attn_out.weight", up = p + "ffn_up.weight", dn = p + "ffn_down.weight";
        L.qkv = weight_f16(g, {qkv.c_str()}, 3 * (size_t) VD, VD);
        L.out = weight_f16(g, {ow.c_str()}, VD, VD);
        L.up = weight_f16(g, {up.c_str()}, VF, VD);
        L.down = weight_f16(g, {dn.c_str()}, VD, VF);
    }
    const GGTensor & m1 = g.get("mm.0.weight"), & m2 = g.get("mm.2.weight");
    const size_t MIN = (size_t) MG * MG * VD;
    if (m1.dims.size() != 2 || m1.dims[0] != MIN || m2.dims.size() != 2 || m2.dims[0] != m1.dims[1] || m2.dims[1] != (uint64_t) OUT)
        throw std::runtime_error("vision: unexpected projector shape");
    MMH = (int) m1.dims[1];
    wMM1 = weight_f16(g, {"mm.0.weight"}, MMH, MIN);
    wMM2 = weight_f16(g, {"mm.2.weight"}, OUT, MMH);
    oMM1B = put("mm.0.bias", MMH); oMM2B = put("mm.2.bias", OUT);
    small = new_buf(sm.size() * 4);
    memcpy(small.contents, sm.data(), sm.size() * 4);

    // a still image is the same frame twice, so the two temporal slices of the patch kernel are summed
    {
        const size_t PK = 3 * (size_t) PS * PS, n = (size_t) VD * PK;
        const GGTensor & p0 = g.get("v.patch_embd.weight"), & p1 = g.get("v.patch_embd.weight.1");
        if (p0.nelements() != n || p1.nelements() != n) throw std::runtime_error("vision: unexpected patch embedding shape");
        std::vector<float> a(n), b(n);
        to_f32(p0, a.data()); to_f32(p1, b.data());
        wPatch = new_buf(n * 2);
        uint16_t * d = (uint16_t *) wPatch.contents;
        for (size_t i = 0; i < n; ++i) d[i] = f32_to_f16(a[i] + b[i]);
    }
    patchBias.assign(VD, 0.0f);
    if (const GGTensor * pb = g.find("v.patch_embd.bias")) to_f32(*pb, patchBias.data());
    const GGTensor & pos = g.get("v.position_embd.weight");
    GRID = (int) std::lround(std::sqrt((double) (pos.nelements() / VD)));
    if (pos.nelements() != (size_t) GRID * GRID * VD) throw std::runtime_error("vision: unexpected position embedding shape");
    posEmbd.resize(pos.nelements());
    to_f32(pos, posEmbd.data());
    if (opt.verbose) fprintf(stderr, "vision: %d-block encoder loaded (%d wide, %d-pixel patches, %d to %d tokens per image)\n", NL, VD, PS, opt.min_tokens, opt.max_tokens);
}

id<MTLComputePipelineState> VisionImpl::pipe(const char * name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) throw std::runtime_error(std::string("vision: missing kernel ") + name);
    NSError * err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("vision: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[name] = ps;
    return ps;
}

void VisionImpl::begin() {
    if (!cb) { cb = [queue commandBuffer]; enc = [cb computeCommandEncoder]; }
}

void VisionImpl::flush() {
    if (!cb) return;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const bool bad = cb.status == MTLCommandBufferStatusError;
    const std::string msg = bad && cb.error ? cb.error.localizedDescription.UTF8String : "unknown";
    cb = nil; enc = nil;
    if (bad) throw std::runtime_error("vision: GPU command buffer failed: " + msg);
}

template <typename T>
void VisionImpl::setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    begin();
    id<MTLComputePipelineState> ps = pipe(name);
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:b.buf offset:b.off atIndex:i++];
    *out = ps;
}

template <typename T>
void VisionImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0) return;
    id<MTLComputePipelineState> ps;
    setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void VisionImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) return;
    id<MTLComputePipelineState> ps;
    setup(name, args, bufs, &ps);
    const size_t w = ps.threadExecutionWidth, h = std::max<size_t>(1, ps.maxTotalThreadsPerThreadgroup / w);
    [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(std::min(w, tx), std::min(h, ty), 1)];
}

void VisionImpl::gemm(B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc, uint32_t lda) {
    GemmArgs a{N, M, K, ldb, ldc, lda, 0, 0};
    groups("v_gemm_hh", a, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
}

void VisionImpl::ensure(int N) {
    if (N <= cap) return;
    cap = 0;
    const size_t n = (size_t) N, T = n / ((size_t) MG * MG) + 1, MIN = (size_t) MG * MG * VD;
    bX = new_buf(n * VD * 4); bPatch = new_buf(n * 3 * PS * PS * 2);
    bY = new_buf(n * VD * 2); bP = new_buf(n * 3 * VD * 4);
    bQ = new_buf(n * VD * 2); bK = new_buf(n * VD * 2); bVt = new_buf(n * VD * 2);
    bS = new_buf(n * n * 4); bPr = new_buf(n * n * 2); bInv = new_buf(n * VH * 4);
    bO = new_buf(n * VD * 4); bT = new_buf(n * VD * 4); bF = new_buf(n * VF * 4); bFh = new_buf(n * VF * 2);
    bRope = new_buf(n * VDH * 4);
    bG = new_buf(T * MIN * 2); bG2 = new_buf(T * std::max((size_t) MMH, MIN) * 4); bOut = new_buf(T * std::max(OUT, MMH) * 4);
    cap = N;
}

// the size an image is resized to: both sides rounded to whole merged patches (round half to even, as the
// reference preprocessing does), then scaled to fit the token limits
void VisionImpl::target_size(int w, int h, int * tw, int * th) const {
    const int align = PS * MG;
    const float fa = (float) align;
    int wb = std::max(align, (int) std::nearbyint((float) w / fa) * align);
    int hb = std::max(align, (int) std::nearbyint((float) h / fa) * align);
    const int64_t maxPix = (int64_t) opt.max_tokens * align * align, minPix = (int64_t) opt.min_tokens * align * align;
    if ((int64_t) hb * wb > maxPix) {
        const float beta = std::sqrt((float) h * (float) w / (float) maxPix);
        hb = std::max(align, (int) std::floor((float) h / beta / fa) * align);
        wb = std::max(align, (int) std::floor((float) w / beta / fa) * align);
    } else if ((int64_t) hb * wb < minPix) {
        const float beta = std::sqrt((float) minPix / ((float) h * (float) w));
        hb = (int) std::ceil((float) h * beta / fa) * align;
        wb = (int) std::ceil((float) w * beta / fa) * align;
    }
    *tw = wb; *th = hb;
}

ImageEmbedding VisionImpl::encode(const uint8_t * rgb, int w, int h) {
    const double t0 = now_ms();
    int W, H;
    target_size(w, h, &W, &H);
    std::vector<uint8_t> resized;
    if (W != w || H != h) { resized = resize_bicubic(rgb, w, h, W, H); rgb = resized.data(); }
    w = W; h = H;
    const int gw = W / PS, gh = H / PS, NP = gw * gh, N = NP, PK = 3 * PS * PS;
    const int tw = gw / MG, thh = gh / MG, T = tw * thh;
    if (NP > 4096 * MG * MG) throw std::runtime_error("vision: image too large");
    ensure(N);

    // patches: normalised pixels
    {
        uint16_t * pp = (uint16_t *) bPatch.contents;
        const int ps = PS, VDl = VD;
        const float * meanp = mean, * stdp = stdv;
        (void) VDl;
        dispatch_apply((size_t) gh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t py) {
            for (int px = 0; px < gw; ++px) {
                uint16_t * o = pp + (py * (size_t) gw + px) * PK;
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < ps; ++ky)
                        for (int kx = 0; kx < ps; ++kx) {
                            const int x = px * ps + kx, y = (int) py * ps + ky;
                            const float v = (float) rgb[((size_t) y * w + x) * 3 + c];
                            o[(c * ps + ky) * ps + kx] = f32_to_f16((v - meanp[c] * 255.0f) / (stdp[c] * 255.0f));
                        }
            }
        });
    }
    // x starts as the position embeddings resized to the patch grid (bilinear, corners aligned) plus the patch bias
    {
        float * pos = (float *) bX.contents;
        const int G = GRID, VDl = VD;
        const float * pe = posEmbd.data(), * pb = patchBias.data();
        const float sfx = gw > 1 && G > 1 ? (float) (gw - 1) / (float) (G - 1) : (float) gw / (float) G;
        const float sfy = gh > 1 && G > 1 ? (float) (gh - 1) / (float) (G - 1) : (float) gh / (float) G;
        dispatch_apply((size_t) gh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t py) {
            const float fy = (float) py / sfy;
            int y0 = (int) std::floor(fy), y1 = y0 + 1;
            y0 = std::max(0, std::min(y0, G - 1)); y1 = std::max(0, std::min(y1, G - 1));
            const float dy = std::max(0.0f, std::min(fy - (float) y0, 1.0f));
            for (int px = 0; px < gw; ++px) {
                const float fx = (float) px / sfx;
                int x0 = (int) std::floor(fx), x1 = x0 + 1;
                x0 = std::max(0, std::min(x0, G - 1)); x1 = std::max(0, std::min(x1, G - 1));
                const float dx = std::max(0.0f, std::min(fx - (float) x0, 1.0f));
                const float * a = pe + ((size_t) y0 * G + x0) * VDl, * b = pe + ((size_t) y0 * G + x1) * VDl;
                const float * c = pe + ((size_t) y1 * G + x0) * VDl, * d = pe + ((size_t) y1 * G + x1) * VDl;
                float * o = pos + (py * (size_t) gw + px) * VDl;
                if (gw == G && gh == G) for (int i = 0; i < VDl; ++i) o[i] = a[i] + pb[i];
                else for (int i = 0; i < VDl; ++i)
                    o[i] = a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy + pb[i];
            }
        });
    }
    // rotary table: pair j of a head is dims (j, j + VDH/2); the first half of the pairs turns with the row, the
    // second half with the column
    {
        float * r = (float *) bRope.contents;
        const int half = VDH / 2, nf = half / 2;
        std::vector<float> freq(nf);
        for (int i = 0; i < nf; ++i) freq[i] = std::pow(10000.0f, -(float) i / (float) nf);
        for (int n = 0; n < N; ++n) {
            const float posx = (float) (n % gw), posy = (float) (n / gw);
            for (int j = 0; j < half; ++j) {
                const float th = (j < nf ? posy : posx) * freq[j % nf];
                r[(size_t) n * VDH + 2 * j] = std::cos(th);
                r[(size_t) n * VDH + 2 * j + 1] = std::sin(th);
            }
        }
    }
    if (profOn) { profAcc.clear(); profAcc["cpu prep"] = now_ms() - t0; profT = now_ms(); }

    const uint32_t uN = (uint32_t) N, uD = (uint32_t) VD;
    const CvtArgs cD{uN, uD, 0, 0}, cF{uN, (uint32_t) VF, 0, 0};
    B ones(small, oOnes * 4), zeros(small, oZeros * 4);
    gemm(B(bPatch), B(wPatch), B(bT), (uint32_t) NP, uD, (uint32_t) PK, (uint32_t) PK, uD, (uint32_t) PK);
    threads("v_res", cD, {B(bT), zeros, ones, B(bX)}, (size_t) VD / 4, N);
    prof("patch embed");
    for (int l = 0; l < NL; ++l) {
        const LayerV & L = layers[l];
        LnArgs ln{uN, 0, 0, eps};
        groups("v_ln", ln, {B(bX), B(bX), B(small, L.oLn1w * 4), B(small, L.oLn1b * 4), B(bY)}, N, 1, 32);
        prof("norm");
        gemm(B(bY), B(L.qkv), B(bP), uN, 3 * uD, uD, uD, 3 * uD, uD);
        prof("gemm qkv");
        QkvArgs qa{uN, uN, 1.0f / std::sqrt((float) VDH), 0};
        threads("v_qkv", qa, {B(bP), B(small, L.oQkvB * 4), B(bRope), B(bQ), B(bK), B(bVt)}, (size_t) VD / 8, N);
        for (int hd = 0; hd < VH; ++hd) {
            const size_t ho = (size_t) hd * N * VDH * 2;
            if (hd == 0) prof("qkv prep");
            gemm(B(bQ, ho), B(bK, ho), B(bS), uN, uN, (uint32_t) VDH, (uint32_t) VDH, uN, (uint32_t) VDH);
            prof("attn scores");
            SmArgs sa{uN, uN, (uint32_t) hd, 0};
            groups("v_softmax", sa, {B(bS), B(bPr), B(bInv)}, N, 1, 32);
            prof("attn softmax");
            gemm(B(bPr), B(bVt, ho), B(bO, (size_t) hd * VDH * 4), uN, (uint32_t) VDH, uN, uN, uD, uN);
            prof("attn values");
        }
        threads("v_attn_out", cD, {B(bO), B(bInv), B(bY)}, (size_t) VD / 4, N);
        gemm(B(bY), B(L.out), B(bT), uN, uD, uD, uD, uD, uD);
        threads("v_res", cD, {B(bT), B(small, L.oOutB * 4), ones, B(bX)}, (size_t) VD / 4, N);
        prof("attn out");
        groups("v_ln", ln, {B(bX), B(bX), B(small, L.oLn2w * 4), B(small, L.oLn2b * 4), B(bY)}, N, 1, 32);
        prof("norm");
        gemm(B(bY), B(L.up), B(bF), uN, (uint32_t) VF, uD, uD, (uint32_t) VF, uD);
        prof("ffn up");
        threads("v_gelu", cF, {B(bF), B(small, L.oUpB * 4), B(bFh)}, (size_t) VF / 4, N);
        prof("ffn gelu");
        gemm(B(bFh), B(L.down), B(bT), uN, uD, (uint32_t) VF, (uint32_t) VF, uD, (uint32_t) VF);
        threads("v_res", cD, {B(bT), B(small, L.oDownB * 4), ones, B(bX)}, (size_t) VD / 4, N);
        prof("ffn down");
    }
    const uint32_t MIN = (uint32_t) (MG * MG * VD), uT = (uint32_t) T;
    LnArgs post{uN, 0, 1, eps};
    groups("v_ln", post, {B(bX), B(bX), B(small, oPostW * 4), B(small, oPostB * 4), B(bY)}, N, 1, 32);
    MergeArgs ma{(uint32_t) gw, (uint32_t) gh, 0, 0};
    threads("v_merge", ma, {B(bX), B(bG)}, MIN / 4, T);
    gemm(B(bG), B(wMM1), B(bG2), uT, (uint32_t) MMH, MIN, MIN, (uint32_t) MMH, MIN);
    CvtArgs cM{uT, (uint32_t) MMH, 0, 0};
    threads("v_gelu", cM, {B(bG2), B(small, oMM1B * 4), B(bG)}, (size_t) MMH / 4, T);
    gemm(B(bG), B(wMM2), B(bOut), uT, (uint32_t) OUT, (uint32_t) MMH, (uint32_t) MMH, (uint32_t) OUT, (uint32_t) MMH);
    flush();
    if (profOn) {
        profAcc["projector"] += now_ms() - profT;
        for (auto & kv : profAcc) fprintf(stderr, "[vprof] %-14s %8.1f ms\n", kv.first.c_str(), kv.second);
    }

    ImageEmbedding e;
    e.nx = tw; e.ny = thh; e.dim = OUT;
    e.data.resize((size_t) T * OUT);
    const float * o = (const float *) bOut.contents, * b2 = (const float *) small.contents + oMM2B;
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < OUT; ++i) e.data[(size_t) t * OUT + i] = o[(size_t) t * OUT + i] + b2[i];
    e.ms = now_ms() - t0;
    if (opt.verbose) fprintf(stderr, "vision: %d x %d image -> %d x %d tokens in %.0f ms\n", w, h, tw, thh, e.ms);
    return e;
}

}  // namespace

std::unique_ptr<Vision> Vision::create(const std::string & mmproj_path, const VisionOptions & opt) {
    @autoreleasepool { return std::make_unique<VisionImpl>(mmproj_path, opt); }
}

std::vector<uint8_t> decode_image(const uint8_t * data, size_t len, int * width, int * height) {
    @autoreleasepool {
        CFDataRef cf = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex) len, kCFAllocatorNull);
        CGImageSourceRef src = cf ? CGImageSourceCreateWithData(cf, nullptr) : nullptr;
        CGImageRef img = src ? CGImageSourceCreateImageAtIndex(src, 0, nullptr) : nullptr;
        if (src) CFRelease(src);
        if (cf) CFRelease(cf);
        if (!img) throw std::runtime_error("could not decode the image");
        const size_t w = CGImageGetWidth(img), h = CGImageGetHeight(img);
        if (w == 0 || h == 0 || w > 32768 || h > 32768 || w * h > ((size_t) 1 << 26)) { CGImageRelease(img); throw std::runtime_error("unsupported image size"); }
        std::vector<uint8_t> rgba(w * h * 4, 255);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs, (CGBitmapInfo) kCGImageAlphaNoneSkipLast | kCGBitmapByteOrderDefault);
        CGColorSpaceRelease(cs);
        if (!ctx) { CGImageRelease(img); throw std::runtime_error("could not decode the image"); }
        CGContextSetRGBFillColor(ctx, 1, 1, 1, 1);
        CGContextFillRect(ctx, CGRectMake(0, 0, (CGFloat) w, (CGFloat) h));
        CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
        CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat) w, (CGFloat) h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        std::vector<uint8_t> rgb(w * h * 3);
        for (size_t i = 0; i < w * h; ++i) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]; }
        *width = (int) w; *height = (int) h;
        return rgb;
    }
}

}  // namespace qw
