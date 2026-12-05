// Metal kernels for the Qwen4-35B-A3B engine.
// Model dimensions are injected as preprocessor macros by the host (see engine.mm):
//   D (2048)  HC (4)  LR (256)  NH (16)  NKV (2)  DH (256)  GKH (16)  GVH (32)  DS (128)  NCONV (4)
//   NE (256)  NU (8)  FE (512)  IH (4)  ID (128)  KP (4)  TOPP (512)  PLEK (4)  PLED (3)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SW 32                      // threads per SIMD group
#define W (HC * D)                 // residual width: HC parallel streams
#define DQ (NH * DH)               // attention output width
#define DKV (NKV * DH)             // K / V width per position
#define GQA (NH / NKV)             // query heads per KV head
#define GQK (GKH * DS)             // delta-net q / k width
#define GV (GVH * DS)              // delta-net v width
#define GC (2 * GQK + GV)          // delta-net convolution channels
#define HSLOTS 16                  // slots of the per-layer position rings (power of two)
#define PSLOTS 32                  // slots of the n-gram embedding ring
#define BMAX 4                     // max tokens per generation pass

// all float4 accesses are 16-byte aligned by construction (row lengths and offsets are multiples of 4 floats)
static inline float4 ld4(device const float * p) { return *(device const float4 *) p; }
static inline void st4(device float * p, float4 v) { *(device float4 *) p = v; }
static inline float4 silu4(float4 x) { return x / (1.0f + exp(-x)); }
static inline float silu1(float x) { return x / (1.0f + exp(-x)); }

// ------------------------------------------------------------------------------------------------
// weight conversion
// ------------------------------------------------------------------------------------------------

// Function constants (generation kernels and the format readers): loop counts and formats are compiled in.
constant uint FC_B [[function_constant(0)]];      // tokens in the pass
constant uint FC_MODE [[function_constant(1)]];   // mat-vec epilogue: 0 store, 1 add, 3 silu(gate) * up -> half
constant uint FC_FMT [[function_constant(2)]];    // weight row format (weights.h)

// Row formats: a row of K weights is [per-unit headers][codes], a unit being 32 weights (see weights.h).
#define F_H 0      // K halves
#define F_Q8 1     // K/32 half scales, K int8
#define F_N4 2     // K/32 x (half a, half b), K nibbles: w = a * n + b
#define F_N4T 3    // same layout: w = a * kIQ4NL[n]
#define F_N5 4     // K/32 x (a, b), K/32 uints of high bits, K nibbles: w = a * n + b
#define F_T2 5     // K/64 half scales, K 2-bit codes: w = s * (c - 1)
#define F_Q8S 6    // K/16 half scales, K int8
#define F_N4X 7    // layout of F_N4, (a, b) = scales of the unit's two halves: w = s * (+-(4, 12, .. 52, 62))[n]
#define F_N4D 8    // the same with magnitudes +-(8, 25, 43)

constant float kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline uint fmt_row_bytes(const uint K) {
    if (FC_FMT == F_H) return K * 2;
    if (FC_FMT == F_Q8) return K + K / 16;
    if (FC_FMT == F_N5) return K / 2 + K / 4;
    if (FC_FMT == F_T2) return K / 4 + K / 32;
    if (FC_FMT == F_Q8S) return K + K / 8;
    return K / 2 + K / 8;
}

// the 32 weights of unit u of a row (nb = K / 32 units) as 8 float4
static inline void unit_w(device const uchar * row, const uint nb, const uint u, thread float4 * w) {
    if (FC_FMT == F_H) {
        device const half4 * q = (device const half4 *) row + u * 8;
        for (uint i = 0; i < 8; ++i) w[i] = float4(q[i]);
    } else if (FC_FMT == F_Q8) {
        const float s = float(((device const half *) row)[u]);
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2) + u * 8;
        for (uint i = 0; i < 8; ++i) w[i] = float4(char4(q[i])) * s;
    } else if (FC_FMT == F_Q8S) {
        const float2 s = float2(((device const half2 *) row)[u]);
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 4) + u * 8;
        for (uint i = 0; i < 4; ++i) w[i] = float4(char4(q[i])) * s.x;
        for (uint i = 4; i < 8; ++i) w[i] = float4(char4(q[i])) * s.y;
    } else if (FC_FMT == F_T2) {
        const float s = float(((device const half *) row)[u >> 1]);
        device const packed_uchar4 * q = (device const packed_uchar4 *) (row + nb) + u * 2;
        for (uint c = 0; c < 2; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            w[c * 4 + 0] = (float4((uint4(by.x) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 1] = (float4((uint4(by.y) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 2] = (float4((uint4(by.z) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
            w[c * 4 + 3] = (float4((uint4(by.w) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
        }
    } else {
        const float2 ab = float2(((device const half2 *) row)[u]);
        device const uchar * codes = row + nb * 4 + (FC_FMT == F_N5 ? nb * 4 : 0);
        device const packed_uchar4 * q = (device const packed_uchar4 *) codes + u * 4;
        uint hb = 0;
        if (FC_FMT == F_N5) hb = ((device const uint *) (row + nb * 4))[u];
        for (uint c = 0; c < 4; ++c) {
            const uint4 by = uint4(uchar4(q[c]));
            uint4 lo = by & 15u, hi = by >> 4;
            if (FC_FMT == F_N5) {
                lo |= ((uint4(hb) >> (c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4;
                hi |= ((uint4(hb) >> (16 + c * 4 + uint4(0, 1, 2, 3))) & 1u) << 4;
            }
            if (FC_FMT == F_N4T) {
                w[c] = float4(kIQ4NL[lo.x], kIQ4NL[lo.y], kIQ4NL[lo.z], kIQ4NL[lo.w]) * ab.x;
                w[4 + c] = float4(kIQ4NL[hi.x], kIQ4NL[hi.y], kIQ4NL[hi.z], kIQ4NL[hi.w]) * ab.x;
            } else if (FC_FMT == F_N4X) {       // t = n - 7.5: 8 t, the largest magnitude 62 instead of 60
                const float4 tl = float4(lo) - 7.5f, th = float4(hi) - 7.5f;
                w[c] = (8.0f * tl + select(float4(0), 2.0f * sign(tl), abs(tl) > 7.0f)) * ab.x;
                w[4 + c] = (8.0f * th + select(float4(0), 2.0f * sign(th), abs(th) > 7.0f)) * ab.y;
            } else if (FC_FMT == F_N4D) {       // t = n - 2.5: |t| = 0.5, 1.5, 2.5 -> 8, 25, 43
                const float4 tl = float4(lo) - 2.5f, th = float4(hi) - 2.5f;
                w[c] = (tl * (0.5f * abs(tl) + 16.0f) - 0.125f * sign(tl)) * ab.x;
                w[4 + c] = (th * (0.5f * abs(th) + 16.0f) - 0.125f * sign(th)) * ab.y;
            } else {
                w[c] = float4(lo) * ab.x + ab.y;
                w[4 + c] = float4(hi) * ab.x + ab.y;
            }
        }
    }
}


// rows of any format -> FP16 rows (prompt processing weights).  One thread per unit; source row r goes to
// destination row dstRow0 + (r / blk) * blkStride + r % blk.
struct XArgs { uint rows; uint K; uint dstRow0; uint blk; uint blkStride; uint pad0; uint pad1; uint pad2; };

kernel void k_expand(constant XArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nb = a.K / 32;
    if (gid.x >= nb || gid.y >= a.rows) return;
    float4 w[8];
    unit_w(src + (ulong) gid.y * fmt_row_bytes(a.K), nb, gid.x, w);
    const ulong drow = a.dstRow0 + (ulong) (gid.y / a.blk) * a.blkStride + gid.y % a.blk;
    device half4 * o = (device half4 *) (dst + drow * a.K + gid.x * 32);
    for (uint i = 0; i < 8; ++i) o[i] = half4(w[i]);
}

kernel void k_expand_f(constant XArgs & a, device const uchar * src, device float * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nb = a.K / 32;
    if (gid.x >= nb || gid.y >= a.rows) return;
    float4 w[8];
    unit_w(src + (ulong) gid.y * fmt_row_bytes(a.K), nb, gid.x, w);
    const ulong drow = a.dstRow0 + (ulong) (gid.y / a.blk) * a.blkStride + gid.y % a.blk;
    device float4 * o = (device float4 *) (dst + drow * a.K + gid.x * 32);
    for (uint i = 0; i < 8; ++i) o[i] = w[i];
}

kernel void k_f2h(constant XArgs & a, device const float * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.K / 4 || gid.y >= a.rows) return;
    ((device half4 *) (dst + (ulong) gid.y * a.K))[gid.x] = half4(clamp(ld4(src + (ulong) gid.y * a.K + gid.x * 4), -65000.0f, 65000.0f));
}

// ------------------------------------------------------------------------------------------------
// GEMM (prompt processing): C[n, m] = sum_k B[n, k] * A[m, k]
// ------------------------------------------------------------------------------------------------

struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint pad0; uint pad1; uint pad2; };

#define TILE 64
#define GEMM_KERNEL(NAME, TB, TA, TC, NX, MX) \
kernel void NAME(constant GemmArgs & a, device const TB * Bp, device const TA * Ap, device TC * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.NX * TILE, m0 = tg.MX * TILE; \
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0); \
    auto tB = tensor((device TB *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb})); \
    auto tA = tensor((device TA *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), TC>(); \
    mm.run(tB, tA, cT); \
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc})); \
    cT.store(tD); \
}

// grid x (fastest) walks the weight tiles, so neighbouring threadgroups share the activation tile
GEMM_KERNEL(k_gemm_hh_f, half, half, float, y, x)
GEMM_KERNEL(k_gemm_ff_f, float, float, float, y, x)

// K-sliced variant for a long inner dimension: one dispatch per slice [k0, k0 + ks), accumulating into C
// (slices keep the operand tiles small enough to stay cached; 58 vs 38 TFLOPS at K = 17408)
struct GemmSArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint k0; uint ks; uint acc; };

kernel void k_gemm_hh_f_s(constant GemmSArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                          uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb + a.k0, dextents<int32_t, 2>((int) a.ks, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K + a.k0, dextents<int32_t, 2>((int) a.ks, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    if (a.acc) {
        cT.load(tD);
    } else {
        for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    mm.run(tB, tA, cT);
    cT.store(tD);
}

// delta-net gates.  P row holds [.. | beta (GVH) | alpha (GVH)] at a.col; GB slot = [decay (GVH) | beta (GVH)]
struct GatesArgs { uint N; uint ldp; uint col; uint slot0; uint mask; uint pad0; uint pad1; uint pad2; };

kernel void k_gdn_gates(constant GatesArgs & a, device const float * P, device const float * dtb, device const float * av,
                        device float * GB, uint2 gid [[thread_position_in_grid]]) {
    const uint h = gid.x, n = gid.y;
    if (h >= GVH || n >= a.N) return;
    device const float * row = P + (ulong) n * a.ldp + a.col;
    const float beta = 1.0f / (1.0f + exp(-row[h]));
    const float x = row[GVH + h] + dtb[h];
    const float sp = x > 20.0f ? x : log(1.0f + exp(x));
    device float * o = GB + (ulong) ((a.slot0 + n) & a.mask) * (2 * GVH);
    o[h] = exp(sp * av[h]);
    o[GVH + h] = beta;
}

// delta-net input: causal depthwise convolution over the raw q|k|v projections, SiLU, L2 norm of q / k heads.
// One SIMD group per (128-channel group, token).  Inputs before the batch come from the position ring.
struct GPrepArgs { uint N; int pos0; uint ldp; uint slot0; uint mask; float eps; uint pad0; uint pad1; };

kernel void k_gdn_prep(constant GPrepArgs & a, device const float * P, device const float * convw, device const float * hist,
                       device float * CQ, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint g = tg.x, n = tg.y;
    const uint c = g * DS + tis * 4;
    float4 acc = 0;
    for (uint j = 0; j < NCONV; ++j) {
        const int t = (int) n - (NCONV - 1) + (int) j;
        float4 x = 0;
        if (t >= 0) {
            x = ld4(P + (ulong) t * a.ldp + c);
        } else {
            const int ap = a.pos0 + t;
            if (ap >= 0) x = ld4(hist + (ulong) (ap & (HSLOTS - 1)) * GC + c);
        }
        const float4 wj = float4(convw[c * NCONV + j], convw[(c + 1) * NCONV + j], convw[(c + 2) * NCONV + j], convw[(c + 3) * NCONV + j]);
        acc += x * wj;
    }
    float4 y = silu4(acc);
    if (g < 2 * GKH) {
        const float ss = simd_sum(dot(y, y));
        y *= 1.0f / sqrt(ss + a.eps);
    }
    st4(CQ + (ulong) ((a.slot0 + n) & a.mask) * GC + c, y);
}

// remember the raw q|k|v projections of the last positions (convolution history)
struct HistArgs { uint N; uint pos0; uint ldp; uint n0; };

kernel void k_hist_store(constant HistArgs & a, device const float * P, device float * hist, uint2 gid [[thread_position_in_grid]]) {
    const uint n = a.n0 + gid.y;
    if (gid.x >= GC / 4 || n >= a.N) return;
    st4(hist + (ulong) ((a.pos0 + n) & (HSLOTS - 1)) * GC + gid.x * 4, ld4(P + (ulong) n * a.ldp + gid.x * 4));
}

// gated delta rule.  One SIMD group per (GCOL state columns, value head h); the 128 state elements of a
// column live in registers (one float4 per thread and column).  Per step:
//   s *= decay;  delta = (v_j - <s, k>) * beta;  s += k * delta;  out_j = <s, q> * scale
// Steps read slot (slot0 + t) & mask; the state is written back after `storeAfter` steps (steps past it
// are speculative) and outputs start at step `outFrom`.  `snapAfter` (0 = off) copies the state after that
// many steps to `snap` (prompt-cache checkpoint inside a batch).
struct GdnArgs { uint nSteps; uint slot0; uint mask; uint storeAfter; uint outFrom; uint ldo; float scale; uint snapAfter; };

#ifndef GCOL
#define GCOL 8                     // state columns per SIMD group
#endif

kernel void k_gdn(constant GdnArgs & a, device const float * CQ, device const float * GB, device float * S, device float * O,
                  device float * snap,
                  uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint j0 = tg.x * GCOL, h = tg.y, kh = h % GKH;
    device float * sp = S + ((ulong) (h * DS + j0) * DS + tis * 4);
    float4 s[GCOL];
    for (uint c = 0; c < GCOL; ++c) s[c] = ld4(sp + c * DS);
    for (uint t = 0; t < a.nSteps; ++t) {
        const uint slot = (a.slot0 + t) & a.mask;
        device const float * row = CQ + (ulong) slot * GC;
        const float4 k = ld4(row + GQK + kh * DS + tis * 4);
        device const float * vp = row + 2 * GQK + h * DS + j0;
        device const float * gb = GB + (ulong) slot * (2 * GVH);
        const float d = gb[h], beta = gb[GVH + h];
        for (uint c = 0; c < GCOL; ++c) {
            s[c] *= d;
            const float p = simd_sum(dot(s[c], k));
            s[c] += k * ((vp[c] - p) * beta);
        }
        if (t >= a.outFrom) {
            const float4 q = ld4(row + kh * DS + tis * 4);
            device float * op = O + (ulong) (t - a.outFrom) * a.ldo + h * DS + j0;
            for (uint c = 0; c < GCOL; ++c) {
                const float o = simd_sum(dot(s[c], q)) * a.scale;
                if (tis == 0) op[c] = o;
            }
        }
        if (t + 1 == a.storeAfter) for (uint c = 0; c < GCOL; ++c) st4(sp + c * DS, s[c]);
        if (t + 1 == a.snapAfter) for (uint c = 0; c < GCOL; ++c) st4(snap + ((ulong) (h * DS + j0 + c) * DS + tis * 4), s[c]);
    }
}

// attention inputs.  P row = [per head (q DH | gate DH) x NH | k DKV | v DKV].
// One SIMD group per (unit, token): units 0..NH-1 = query heads, then NKV key heads, then NKV value heads.
// Q and K: rmsnorm * w, rotary embedding on the first 64 dims (pairs i, i + 32); each thread holds
// dims {tis + 32 m}, so a rotary pair is thread-local.  rope[n] = 32 x (cos, sin).
// Q is stored pre-scaled, grouped by KV head: QG[hk][n][g][DH].
struct APrepArgs { uint N; uint pos0; uint ldp; uint u0; float qscale; float eps; uint pad0; uint pad1; };

kernel void k_attn_prep(constant APrepArgs & a, device const float * P, device const float * qn, device const float * kn,
                        device const float * rope, device half * QG, device half * Kc, device half * Vc,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint u = tg.x + a.u0, n = tg.y;
    const ulong pos = a.pos0 + n;
    device const float * row = P + (ulong) n * a.ldp;
    if (u < NH + NKV) {
        const bool isq = u < NH;
        const uint h = isq ? u : u - NH;
        device const float * src = row + (isq ? h * 2 * DH : 2 * DQ + h * DH);
        device const float * w = isq ? qn : kn;
        float x[DH / SW];
        float ss = 0;
        for (uint m = 0; m < DH / SW; ++m) { x[m] = src[tis + SW * m]; ss += x[m] * x[m]; }
        ss = simd_sum(ss);
        const float inv = 1.0f / sqrt(ss / DH + a.eps) * (isq ? a.qscale : 1.0f);
        for (uint m = 0; m < DH / SW; ++m) x[m] *= inv * w[tis + SW * m];
        const float2 cs = float2(rope[(ulong) n * 2 * SW + tis * 2], rope[(ulong) n * 2 * SW + tis * 2 + 1]);
        const float x0 = x[0] * cs.x - x[1] * cs.y, x1 = x[0] * cs.y + x[1] * cs.x;
        x[0] = x0; x[1] = x1;
        device half * o = isq ? QG + (((ulong) (h / GQA) * a.N + n) * GQA + (h % GQA)) * DH
                              : Kc + pos * DKV + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[tis + SW * m] = half(x[m]);
    } else {
        const uint h = u - NH - NKV;
        device const float * src = row + 2 * DQ + DKV + h * DH;
        device half * o = Vc + pos * DKV + h * DH;
        for (uint m = 0; m < DH / SW; ++m) o[tis + SW * m] = half(src[tis + SW * m]);
    }
}

// ------------------------------------------------------------------------------------------------
// hyper-connections: the residual is HC parallel streams [N][HC][D].  A mixer reads all streams and
// produces the D-wide input of a block; the block output is added to every stream with its own weight.
// ------------------------------------------------------------------------------------------------

// res[n][s] += add[n] * 2 sigmoid(inj[n][injCol + s] / HC)   (optional);  out = rmsnorm_per_stream(res) * gamma -> half
// One SIMD group per (stream, token).
struct HcNormArgs { uint N; float eps; uint hasAdd; uint ldi; uint injCol; uint wantOut; uint pad1; uint pad2; };

kernel void k_hc_norm(constant HcNormArgs & a, device float * res, device const float * add, device const float * inj,
                      device const float * gamma, device half * out, device float * invb, device float * outF,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint s = tg.x, n = tg.y;
    device float * c = res + ((ulong) n * HC + s) * D;
    float ss = 0;
    if (a.hasAdd) {
        const float wg = 2.0f / (1.0f + exp(-inj[(ulong) n * a.ldi + a.injCol + s] * (1.0f / HC)));
        device const float * ad = add + (ulong) n * D;
        for (uint i = ti; i < D; i += SW) { const float v = c[i] + ad[i] * wg; c[i] = v; ss += v * v; }
    } else {
        for (uint i = ti; i < D; i += SW) { const float v = c[i]; ss += v * v; }
    }
    if (!a.wantOut) return;
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / D + a.eps);
    if (ti == 0) invb[n * HC + s] = inv;
    device half * o = out + ((ulong) n * HC + s) * D;
    device const float * g = gamma + s * D;
    if (a.wantOut == 2) {
        device float * of = outF + ((ulong) n * HC + s) * D;
        for (uint i = ti; i < D; i += SW) of[i] = c[i] * inv * g[i];
    } else {
        for (uint i = ti; i < D; i += SW) o[i] = half(c[i] * inv * g[i]);
    }
}

// low-rank gate input: lo = silu(li / HC) as half
struct HcLoArgs { uint N; uint ldi; uint asFloat; uint pad1; };

kernel void k_hc_lo(constant HcLoArgs & a, device const float * li, device half * lo, device float * loF, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= LR / 4 || gid.y >= a.N) return;
    const float4 v = silu4(ld4(li + (ulong) gid.y * a.ldi + gid.x * 4) * (1.0f / HC));
    if (a.asFloat) st4(loF + (ulong) gid.y * LR + gid.x * 4, v);
    else ((device half4 *) (lo + (ulong) gid.y * LR))[gid.x] = half4(v);
}

// mixed[n][d] = mean_s xn[n][s][d] * sigmoid(gate[n][s][d])  -> half and f32.  xn is recomputed from the f32
// residual (inv = the norm factors k_hc_norm stored): the expert router reads the f32 result, and its
// choice of experts flips on small errors.
struct HcMixArgs { uint N; uint ldo; uint pad0; uint pad1; };

kernel void k_hc_mix(constant HcMixArgs & a, device const float * res, device const float * gamma, device const float * invb,
                     device const float * gate, device half * outH, device float * outF,
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D / 4 || gid.y >= a.N) return;
    float4 acc = 0;
    for (uint s = 0; s < HC; ++s) {
        const ulong o = ((ulong) gid.y * HC + s) * D + gid.x * 4;
        const float4 x = ld4(res + o) * ld4(gamma + s * D + gid.x * 4) * invb[gid.y * HC + s];
        acc += x / (1.0f + exp(-ld4(gate + o)));
    }
    acc *= 1.0f / HC;
    ((device half4 *) (outH + (ulong) gid.y * a.ldo))[gid.x] = half4(acc);
    st4(outF + (ulong) gid.y * D + gid.x * 4, acc);
}

// ------------------------------------------------------------------------------------------------
// delta-net output: rmsnorm per head * w * sigmoid(z) -> half.  One SIMD group per (head, token).
// ------------------------------------------------------------------------------------------------
struct GPostArgs { uint N; uint ldp; uint zcol; uint ldo; float eps; uint pad0; uint pad1; uint pad2; };

kernel void k_gdn_post(constant GPostArgs & a, device const float * O, device const float * P, device const float * w,
                       device half * outH, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, n = tg.y;
    const uint c = h * DS + tis * 4;
    const float4 o = ld4(O + (ulong) n * GV + c);
    const float ss = simd_sum(dot(o, o));
    const float inv = 1.0f / sqrt(ss / DS + a.eps);
    const float4 z = ld4(P + (ulong) n * a.ldp + a.zcol + c);
    const float4 y = o * inv * ld4(w + tis * 4) / (1.0f + exp(-z));
    *(device half4 *) (outH + (ulong) n * a.ldo + c) = half4(y);
}

// ------------------------------------------------------------------------------------------------
// attention over selected keys.  Every query attends to the cells of the best-scoring blocks of KP
// cells (chosen by the indexer) plus the incomplete tail block; while the context is short that is
// every earlier cell.  One threadgroup per (KV head, token): SIMD group g handles query head hk * GQA + g,
// each thread holding DH / 32 contiguous dims of q and of the output.
// Tokens n < nDense attend to cells 0..pos0+n.  The others read TOPP block ids from selp[n - nDense].
// ------------------------------------------------------------------------------------------------
struct ASelArgs { uint N; uint pos0; uint ldp; uint nDense; uint ldo; uint pad0; uint pad1; uint pad2; };

kernel void k_attn_sel(constant ASelArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                       device const float * P, device const int * selp, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort g [[simdgroup_index_in_threadgroup]],
                       ushort tis [[thread_index_in_simdgroup]]) {
    const uint hk = tg.x, n = tg.y, h = hk * GQA + g;
    const uint r = a.pos0 + n;
    device const half4 * qp = (device const half4 *) (QG + (((ulong) hk * a.N + n) * GQA + g) * DH) + tis * 2;
    const float4 q0 = float4(qp[0]), q1 = float4(qp[1]);
    const bool dense = n < a.nDense;
    const uint nt = (r + 1) % KP;
    const uint count = dense ? r + 1 : TOPP * KP + nt;
    device const int * sp = selp + (ulong) (dense ? 0 : n - a.nDense) * TOPP;
    float M = -1e30f, S = 0;
    float4 a0 = 0, a1 = 0;
    for (uint j = 0; j < count; ++j) {
        uint cell = j;
        if (!dense) cell = j < TOPP * KP ? (uint) sp[j / KP] * KP + j % KP : r - nt + 1 + (j - TOPP * KP);
        device const half4 * kp = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH) + tis * 2;
        const float s = simd_sum(dot(q0, float4(kp[0])) + dot(q1, float4(kp[1])));
        if (s > M) {
            const float sc = exp(M - s);
            a0 *= sc; a1 *= sc; S *= sc;
            M = s;
        }
        const float p = exp(s - M);
        S += p;
        device const half4 * vp = (device const half4 *) (Vc + (ulong) cell * DKV + hk * DH) + tis * 2;
        a0 += p * float4(vp[0]);
        a1 += p * float4(vp[1]);
    }
    const float inv = 1.0f / S;
    device const float * gp = P + (ulong) n * a.ldp + h * 2 * DH + DH + tis * 8;
    device half4 * o = (device half4 *) (Out + (ulong) n * a.ldo + h * DH) + tis * 2;
    o[0] = half4(a0 * inv / (1.0f + exp(-ld4(gp))));
    o[1] = half4(a1 * inv / (1.0f + exp(-ld4(gp + 4))));
}

// ---- indexer.  PI row = [q (IH heads x ID) | k (ID)].  Queries: rmsnorm * w, rotary embedding on the first
// 64 dims (pairs i, i + 32).  The raw key goes to the cache as it is.  One SIMD group per (unit, token).
struct IdxArgs { uint N; uint pos0; uint ldp; float eps; };

kernel void k_idx_prep(constant IdxArgs & a, device const float * PI, device const float * qn, device const float * rope,
                       device float * QI, device float * kraw,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint u = tg.x, n = tg.y;
    device const float * src = PI + (ulong) n * a.ldp + u * ID;
    float x[ID / SW];
    for (uint m = 0; m < ID / SW; ++m) x[m] = src[tis + SW * m];
    if (u == IH) {
        device float * o = kraw + (ulong) (a.pos0 + n) * ID;
        for (uint m = 0; m < ID / SW; ++m) o[tis + SW * m] = x[m];
        return;
    }
    float ss = 0;
    for (uint m = 0; m < ID / SW; ++m) ss += x[m] * x[m];
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / ID + a.eps);
    for (uint m = 0; m < ID / SW; ++m) x[m] *= inv * qn[tis + SW * m];
    const float2 cs = float2(rope[(ulong) n * 2 * SW + tis * 2], rope[(ulong) n * 2 * SW + tis * 2 + 1]);
    const float x0 = x[0] * cs.x - x[1] * cs.y, x1 = x[0] * cs.y + x[1] * cs.x;
    x[0] = x0; x[1] = x1;
    device float * o = QI + ((ulong) n * IH + u) * ID;
    for (uint m = 0; m < ID / SW; ++m) o[tis + SW * m] = x[m];
}

// pooled key of blocks b0..: mean of the block's raw keys, rmsnorm * w, rotary embedding at the block's first position
struct PoolArgs { uint b0; uint nb; float eps; uint pad; };

kernel void k_idx_pool(constant PoolArgs & a, device const float * kraw, device const float * kn, device const float * rope,
                       device float * pooled, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint b = a.b0 + tg.x;
    float x[ID / SW];
    float ss = 0;
    for (uint m = 0; m < ID / SW; ++m) {
        float v = 0;
        for (uint c = 0; c < KP; ++c) v += kraw[((ulong) b * KP + c) * ID + tis + SW * m];
        x[m] = v * (1.0f / KP);
        ss += x[m] * x[m];
    }
    ss = simd_sum(ss);
    const float inv = 1.0f / sqrt(ss / ID + a.eps);
    for (uint m = 0; m < ID / SW; ++m) x[m] *= inv * kn[tis + SW * m];
    const float2 cs = float2(rope[(ulong) tg.x * 2 * SW + tis * 2], rope[(ulong) tg.x * 2 * SW + tis * 2 + 1]);
    const float x0 = x[0] * cs.x - x[1] * cs.y, x1 = x[0] * cs.y + x[1] * cs.x;
    x[0] = x0; x[1] = x1;
    device float * o = pooled + (ulong) b * ID;
    for (uint m = 0; m < ID / SW; ++m) o[tis + SW * m] = x[m];
}

// score[n][b] = sum over indexer heads of relu(<q, pooled key>) * scale, for tokens n0.. and blocks 0..nPool-1
struct ScoreArgs { uint n0; uint nTok; uint nPool; uint ldS; float scale; uint pad0; uint pad1; uint pad2; };

kernel void k_idx_score(constant ScoreArgs & a, device const float * QI, device const float * pooled, device float * S,
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.nPool || gid.y >= a.nTok) return;
    device const float * k = pooled + (ulong) gid.x * ID;
    device const float * q = QI + (ulong) (a.n0 + gid.y) * IH * ID;
    float sc = 0;
    for (uint h = 0; h < IH; ++h) {
        float4 acc = 0;
        for (uint i = 0; i < ID; i += 4) acc += ld4(q + h * ID + i) * ld4(k + i);
        sc += max(acc.x + acc.y + acc.z + acc.w, 0.0f);
    }
    S[(ulong) gid.y * a.ldS + gid.x] = sc * a.scale;
}

// ------------------------------------------------------------------------------------------------
// experts
// ------------------------------------------------------------------------------------------------

// router logits in f32: out[n][r] = <x[n], w[r]>.  One SIMD group per (row, token).
struct RouterArgs { uint N; uint rows; uint pad0; uint pad1; };

kernel void k_router(constant RouterArgs & a, device const float * x, device const float * w, device float * out,
                     uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    device const float * xr = x + (ulong) tg.y * D;
    device const float * wr = w + (ulong) tg.x * D;
    float4 acc = 0;
    for (uint i = tis * 4; i < D; i += SW * 4) acc += ld4(xr + i) * ld4(wr + i);
    const float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if (tis == 0) out[(ulong) tg.y * a.rows + tg.x] = s;
}

// dst[i] = src[idx[i]] for half rows of K (idx < 0: zeros)
struct GatherArgs { uint n; uint K; uint pad0; uint pad1; };

kernel void k_gather(constant GatherArgs & a, device const int * idx, device const half * src, device half * dst,
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.K / 8 || gid.y >= a.n) return;
    const int t = idx[gid.y];
    half4 v0 = 0, v1 = 0;
    if (t >= 0) {
        device const half4 * p = (device const half4 *) (src + (ulong) t * a.K) + gid.x * 2;
        v0 = p[0]; v1 = p[1];
    }
    device half4 * o = (device half4 *) (dst + (ulong) gid.y * a.K) + gid.x * 2;
    o[0] = v0; o[1] = v1;
}

// GEMM over rows sorted by expert: tile t = (expert, first row, rows <= TILE), the expert's M x K weights
// start at Ap + expert * M * K.
struct GemmEArgs { uint M; uint K; uint ldb; uint ldc; };

kernel void k_gemm_moe(constant GemmEArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                       device const int * tiles, uint3 tg [[threadgroup_position_in_grid]]) {
    const int e = tiles[tg.y * 4], n0 = tiles[tg.y * 4 + 1], tn = tiles[tg.y * 4 + 2];
    const int m0 = tg.x * TILE;
    const int tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + ((ulong) e * a.M + m0) * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cT.store(tD);
}

// The same product straight from the quantized weights, for batches too small to be worth converting the
// experts: chunk c = (expert, first slot, slots <= BMAX); x row of a slot = xrow[slot].
//   FC_MODE 0: y[slot][r] = <w_r, x>;  3: yh[slot][r] = silu(y[slot][r]) * <w_r, x>
struct MvCArgs { uint K; uint ldx; uint ldy; uint rowsPer; };

kernel void k_mv_c(constant MvCArgs & a, device const uchar * Wt, device const half * x, device float * y, device half * yh,
                   device const int * chunks, device const int * xrow,
                   uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2;
    const uint e = (uint) chunks[tg.y * 4], s0 = (uint) chunks[tg.y * 4 + 1], n = (uint) chunks[tg.y * 4 + 2];
    const uint rowBytes = fmt_row_bytes(a.K), nb = a.K / 32;
    device const uchar * base = Wt + (ulong) e * a.rowsPer * rowBytes;
    for (uint r = 0; r < 2; ++r) {
        device const uchar * row = base + (ulong) (r0 + r) * rowBytes;
        float acc[BMAX];
        for (uint b = 0; b < BMAX; ++b) acc[b] = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w(row, nb, u, w);
            for (uint b = 0; b < n; ++b) {
                device const half4 * xv = (device const half4 *) (x + (ulong) xrow[s0 + b] * a.ldx) + u * 8;
                float4 t = 0;
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                acc[b] += t.x + t.y + t.z + t.w;
            }
        }
        for (uint b = 0; b < n; ++b) {
            const float v = simd_sum(acc[b]);
            if (tis != 0) continue;
            const ulong o = (ulong) (s0 + b) * a.ldy + r0 + r;
            if (FC_MODE == 0) y[o] = v;
            else yh[o] = half(clamp(silu1(y[o]) * v, -65000.0f, 65000.0f));
        }
    }
}

// SwiGLU: H rows = [gate (F) | up (F)];  A = silu(gate) * up as half
struct ActArgs { uint N; uint F; uint pad0; uint pad1; };

kernel void k_act(constant ActArgs & a, device const float * H, device half * A, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x >= a.F / 4) return;
    device const float * h = H + (ulong) gid.y * 2 * a.F + gid.x * 4;
    const float4 y = silu4(ld4(h)) * ld4(h + a.F);
    ((device half4 *) (A + (ulong) gid.y * a.F))[gid.x] = half4(clamp(y, -65000.0f, 65000.0f));
}

// out[n] = sum_k wg[n][k] * Y[slot[n][k]] + wg[n][NU] * Ysh[n]
struct MergeArgs { uint N; uint pad0; uint pad1; uint pad2; };

kernel void k_moe_merge(constant MergeArgs & a, device const float * Y, device const float * Ysh, device const int * slot,
                        device const float * wg, device float * out, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D / 4 || gid.y >= a.N) return;
    device const float * w = wg + (ulong) gid.y * (NU + 4);
    float4 acc = ld4(Ysh + (ulong) gid.y * D + gid.x * 4) * w[NU];
    for (uint k = 0; k < NU; ++k) acc += ld4(Y + (ulong) slot[gid.y * NU + k] * D + gid.x * 4) * w[k];
    st4(out + (ulong) gid.y * D + gid.x * 4, acc);
}

// ------------------------------------------------------------------------------------------------
// n-gram hash embeddings (PLE), added to the residual before one layer.
//   key = rmsnorm_s(Wk e) * gk;  query = rmsnorm_s(res) * gq;  s = <key, query> / sqrt(D)
//   gate_s = sigmoid(sign(s) sqrt(|s|));  gated_s = (Wv e) * gate_s
//   res_s += gated_s + silu(conv(rmsnorm_s(gated_s) * gc))     conv: causal depthwise, PLEK taps PLED apart
// ------------------------------------------------------------------------------------------------
struct PleArgs { uint N; uint pos0; float eps; uint pad; };

// One SIMD group per (stream, token): the gate and the normalized conv input
kernel void k_ple_gate(constant PleArgs & a, device const float * key, device const float * val, device const float * res,
                       device const float * gk, device const float * gq, device const float * gc,
                       device float * PG, device float * PN,
                       uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint s = tg.x, n = tg.y;
    device const float * kp = key + ((ulong) n * HC + s) * D;
    device const float * rp = res + ((ulong) n * HC + s) * D;
    device const float * vp = val + (ulong) n * D;
    float kss = 0, qss = 0, vss = 0, dt = 0;
    for (uint i = ti; i < D; i += SW) {
        const float k = kp[i], q = rp[i], v = vp[i];
        kss += k * k; qss += q * q; vss += v * v;
        dt += k * gk[s * D + i] * q * gq[s * D + i];
    }
    kss = simd_sum(kss); qss = simd_sum(qss); vss = simd_sum(vss); dt = simd_sum(dt);
    const float sc = dt / (sqrt(kss / D + a.eps) * sqrt(qss / D + a.eps)) / sqrt((float) D);
    const float mag = sqrt(max(abs(sc), 1e-6f));
    const float gate = 1.0f / (1.0f + exp(-(sc > 0 ? mag : sc < 0 ? -mag : 0.0f)));
    if (ti == 0) PG[(ulong) n * HC + s] = gate;
    const float inv = 1.0f / sqrt(gate * gate * vss / D + a.eps);
    device float * o = PN + ((ulong) n * HC + s) * D;
    for (uint i = ti; i < D; i += SW) o[i] = vp[i] * gate * inv * gc[s * D + i];
}

kernel void k_ple_apply(constant PleArgs & a, device const float * val, device const float * PG, device const float * PN,
                        device const float * hist, device const float * wc, device float * res,
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= W / 4 || gid.y >= a.N) return;
    const uint c = gid.x * 4, n = gid.y, s = c / D, d = c % D;
    float4 acc = 0;
    for (uint k = 0; k < PLEK; ++k) {
        const int t = (int) n - (int) (PLEK - 1 - k) * PLED;
        float4 x = 0;
        if (t >= 0) {
            x = ld4(PN + (ulong) t * W + c);
        } else {
            const int ap = (int) a.pos0 + t;
            if (ap >= 0) x = ld4(hist + (ulong) (ap & (PSLOTS - 1)) * W + c);
        }
        acc += x * float4(wc[c * PLEK + k], wc[(c + 1) * PLEK + k], wc[(c + 2) * PLEK + k], wc[(c + 3) * PLEK + k]);
    }
    device float * r = res + (ulong) n * W + c;
    st4(r, ld4(r) + ld4(val + (ulong) n * D + d) * PG[(ulong) n * HC + s] + silu4(acc));
}

// remember the conv inputs of the last positions; rows n0.. of PN
struct PleHistArgs { uint N; uint pos0; uint n0; uint pad; };

kernel void k_ple_hist(constant PleHistArgs & a, device const float * PN, device float * hist, uint2 gid [[thread_position_in_grid]]) {
    const uint n = a.n0 + gid.y;
    if (gid.x >= W / 4 || n >= a.N) return;
    st4(hist + (ulong) ((a.pos0 + n) & (PSLOTS - 1)) * W + gid.x * 4, ld4(PN + (ulong) n * W + gid.x * 4));
}

// ---- mat-vec with FC_B right-hand sides; weight rows in format FC_FMT, x rows are halves, ldx apart.
// One SIMD group per 2 weight rows.
//   FC_MODE 0: y[b * ldy + r]  = <w_r, x_b>
//   FC_MODE 1: y[b * ldy + r] += <w_r, x_b>
//   FC_MODE 3: yh[b * ldy + r] = silu(y[b * ldy + r]) * <w_r, x_b>      (y holds the gate projection)
//   FC_MODE 4: y[b * ldy + r]  = v = <w_r, x_b>;  yh[b * ldy + r] = silu(v / HC)   (stream mixer)
struct MvArgs { uint K; uint ldx; uint ldy; uint pad; };

#ifndef MV_HALF
#define MV_HALF 0                  // 1: products of drafted passes in half precision
#endif
#ifndef MVR
#define MVR 2                      // weight rows per SIMD group
#endif

// (The right-hand sides are read from memory inside the row loop on purpose: holding FC_B x 32 of them in
// registers next to the decoded weights spills, which is an order of magnitude slower.)
kernel void d_mv(constant MvArgs & a, device const uchar * Wt, device const half * x, device float * y, device half * yh,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR;
    const uint rowBytes = fmt_row_bytes(a.K);
    const uint nb = a.K / 32;
    float acc[MVR][BMAX];
    for (uint r = 0; r < MVR; ++r) {
        device const uchar * row = Wt + (ulong) (r0 + r) * rowBytes;
        for (uint b = 0; b < FC_B; ++b) acc[r][b] = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w(row, nb, u, w);
            if (FC_B > 1 && MV_HALF) {
                // Several right-hand sides: multiply in half precision, 8 products per sum, and
                // accumulate in float.  This is where a drafted pass spends its extra time, and
                // half products run markedly faster.  With one right-hand side the weights are
                // the cost and float is as fast.
                half4 wh[8];
                for (uint i = 0; i < 8; ++i) wh[i] = half4(w[i]);
                for (uint b = 0; b < FC_B; ++b) {
                    device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + u * 8;
                    const half4 t0 = wh[0] * xv[0] + wh[1] * xv[1], t1 = wh[2] * xv[2] + wh[3] * xv[3];
                    const half4 t2 = wh[4] * xv[4] + wh[5] * xv[5], t3 = wh[6] * xv[6] + wh[7] * xv[7];
                    const float4 t = float4((t0 + t1) + (t2 + t3));
                    acc[r][b] += t.x + t.y + t.z + t.w;
                }
            } else {
                for (uint b = 0; b < FC_B; ++b) {
                    device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + u * 8;
                    float4 t = 0;
                    for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                    acc[r][b] += t.x + t.y + t.z + t.w;
                }
            }
        }
    }
    for (uint b = 0; b < FC_B; ++b)
        for (uint r = 0; r < MVR; ++r) {
            const float v = simd_sum(acc[r][b]);
            if (tis != 0) continue;
            const ulong o = (ulong) b * a.ldy + r0 + r;
            if (FC_MODE == 0) y[o] = v;
            else if (FC_MODE == 1) y[o] += v;
            else if (FC_MODE == 4) { y[o] = v; yh[o] = half(silu1(v * (1.0f / HC))); }
            else yh[o] = half(clamp(silu1(y[o]) * v, -65000.0f, 65000.0f));
        }
}

// The same mat-vec for long rows: one threadgroup of K / 32 threads per weight row, one unit per thread.
kernel void d_mv_w(constant MvArgs & a, device const uchar * Wt, device const half * x, device float * y, device half * yh,
                   uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[BMAX][16];
    const uint r = tg.x, nb = a.K / 32;
    float4 w[8];
    unit_w(Wt + (ulong) r * fmt_row_bytes(a.K), nb, ti, w);
    for (uint b = 0; b < FC_B; ++b) {
        device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + ti * 8;
        float4 t = 0;
        for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
        const float v = simd_sum(t.x + t.y + t.z + t.w);
        if (lane == 0) part[b][sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti >= FC_B) return;
    float v = 0;
    for (uint g = 0; g < nb / SW; ++g) v += part[ti][g];
    const ulong o = (ulong) ti * a.ldy + r;
    if (FC_MODE == 0) y[o] = v;
    else if (FC_MODE == 1) y[o] += v;
    else if (FC_MODE == 4) { y[o] = v; yh[o] = half(silu1(v * (1.0f / HC))); }
    else yh[o] = half(clamp(silu1(y[o]) * v, -65000.0f, 65000.0f));
}

// ------------------------------------------------------------------------------------------------
// generation: kernels for FC_B tokens per pass
// ------------------------------------------------------------------------------------------------

// On this GPU a kernel's latency is set by the length of the serial loop of its threads, so the generation
// kernels below give every thread a few vector operations and combine across threads with SIMD-group reductions.

// stream mixer, first half (see k_hc_norm): one threadgroup of D / 4 threads per (stream, token)
kernel void d_hc_norm(constant HcNormArgs & a, device float * res, device const float * add, device const float * inj,
                      device const float * gamma, device half * out, device float * invb,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[D / 4 / SW];
    const uint s = tg.x, n = tg.y;
    device float * c = res + ((ulong) n * HC + s) * D + ti * 4;
    float4 v = ld4(c);
    if (a.hasAdd) {
        const float wg = 2.0f / (1.0f + exp(-inj[(ulong) n * a.ldi + a.injCol + s] * (1.0f / HC)));
        v += ld4(add + (ulong) n * D + ti * 4) * wg;
        st4(c, v);
    }
    const float ps = simd_sum(dot(v, v));
    if (lane == 0) part[sg] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ss = 0;
    for (uint i = 0; i < D / 4 / SW; ++i) ss += part[i];
    const float inv = 1.0f / sqrt(ss / D + a.eps);
    if (ti == 0) invb[n * HC + s] = inv;
    *(device half4 *) (out + ((ulong) n * HC + s) * D + ti * 4) = half4(v * inv * ld4(gamma + s * D + ti * 4));
}

// input of the draft (MTP) block: for token n and stream s, [rmsnorm(e_n) * en | rmsnorm(h_n[s]) * hn[s]] as
// halves, where e_n is the token's embedding and h_n the residual streams of the previous position (with
// `shift`: row n - 1 of hin, and h0 for n = 0).  One threadgroup of D / 4 threads per (stream, token).
struct MtpInArgs { uint N; float eps; uint shift; uint pad; };

kernel void d_mtp_in(constant MtpInArgs & a, device const float * emb, device const float * hin, device const float * h0,
                     device const float * en, device const float * hn, device half * out,
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float pe[D / 4 / SW];
    threadgroup float ph[D / 4 / SW];
    const uint s = tg.x, n = tg.y;
    const float4 e = ld4(emb + (ulong) n * D + ti * 4);
    device const float * hr = a.shift ? (n == 0 ? h0 : hin + (ulong) (n - 1) * W) : hin + (ulong) n * W;
    const float4 h = ld4(hr + s * D + ti * 4);
    const float se = simd_sum(dot(e, e)), sh = simd_sum(dot(h, h));
    if (lane == 0) { pe[sg] = se; ph[sg] = sh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sse = 0, ssh = 0;
    for (uint i = 0; i < D / 4 / SW; ++i) { sse += pe[i]; ssh += ph[i]; }
    device half * o = out + ((ulong) n * HC + s) * 2 * D + ti * 4;
    *(device half4 *) o = half4(e * (1.0f / sqrt(sse / D + a.eps)) * ld4(en + ti * 4));
    *(device half4 *) (o + D) = half4(h * (1.0f / sqrt(ssh / D + a.eps)) * ld4(hn + s * D + ti * 4));
}

// stream mixer, second half: gate[s][d] = <UP row s * D + d, lo>, mixed[d] = mean_s xn[s][d] * sigmoid(gate[s][d]).
// One SIMD group per output element (needs HC = 4 and LR = 256); UP rows are LR wide in format FC_FMT.
struct DMixArgs { uint ldlo; uint ldo; uint pad0; uint pad1; };

kernel void d_hc_mix(constant DMixArgs & a, device const uchar * Wt, device const half * lo, device const float * res,
                     device const float * gamma, device const float * invb, device half * outH, device float * outF,
                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    // lane = stream * 8 + unit: every thread decodes one unit (32 weights) of one of the element's HC rows
    const uint s = lane >> 3, u = lane & 7, d = tg.x;
    const uint nb = LR / 32;
    float4 w[8];
    unit_w(Wt + (ulong) (s * D + d) * fmt_row_bytes(LR), nb, u, w);
    for (uint b = 0; b < FC_B; ++b) {
        device const half4 * xv = (device const half4 *) (lo + (ulong) b * a.ldlo) + u * 8;
        float4 t = 0;
        for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
        float g = t.x + t.y + t.z + t.w;
        g += simd_shuffle_xor(g, (ushort) 1);
        g += simd_shuffle_xor(g, (ushort) 2);
        g += simd_shuffle_xor(g, (ushort) 4);            // the row's gate, in all 8 lanes of the stream
        float v = res[(b * HC + s) * D + d] * gamma[s * D + d] * invb[b * HC + s] / (1.0f + exp(-g));
        v += simd_shuffle_xor(v, (ushort) 8);
        v += simd_shuffle_xor(v, (ushort) 16);
        if (lane == 0) {
            v *= 1.0f / HC;
            outH[b * a.ldo + d] = half(v);
            outF[b * D + d] = v;
        }
    }
}

// expert routing: the NU best of NE router logits (rl row = NE logits, then the shared expert's gate logit).
// d_route: one SIMD group per (expert, token) ranks the expert; d_route_w: softmax weights of the chosen
// experts and the shared expert's gate.
kernel void d_route(constant RouterArgs & a, device const float * rl, device int * ex, device float * tl,
                    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint e = tg.x, b = tg.y;
    device const float * l = rl + (ulong) b * (NE + 1);
    const float me = l[e];
    uint rank = 0;
    for (uint j = lane; j < NE; j += SW) rank += (l[j] > me || (l[j] == me && j < e)) ? 1 : 0;
    rank = simd_sum(rank);
    if (lane == 0 && rank < NU) { ex[b * NU + rank] = e; tl[b * NU + rank] = me; }
}

kernel void d_route_w(constant RouterArgs & a, device const float * rl, device const float * tl, device float * wg,
                      uint2 gid [[thread_position_in_grid]]) {
    const uint k = gid.x, b = gid.y;
    if (b >= a.N) return;
    if (k < NU) {
        float sum = 0;
        for (uint i = 0; i < NU; ++i) sum += exp(tl[b * NU + i] - tl[b * NU]);
        wg[b * (NU + 4) + k] = exp(tl[b * NU + k] - tl[b * NU]) / sum;
    } else if (k == NU) {
        wg[b * (NU + 4) + NU] = 1.0f / (1.0f + exp(-rl[(ulong) b * (NE + 1) + NE]));
    }
}

// block selection on the GPU: rank every visible block of a token by its indexer score (ties: lower index
// first) and list the TOPP best.  One SIMD group per (block, token); S rows are ldS apart (a multiple of 4).
struct RankArgs { uint pos0; uint n0; uint ldS; uint pad; };

kernel void d_idx_rank(constant RankArgs & a, device const float * S, device int * selp,
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint b = tg.x;
    const uint nv = (a.pos0 + a.n0 + tg.y + 1) / KP;
    if (b >= nv) return;
    device const float * s = S + (ulong) tg.y * a.ldS;
    const float me = s[b];
    uint rank = 0;
    for (uint j = lane * 4; j < nv; j += SW * 4) {
        const float4 v = ld4(s + j);
        const uint4 ix = j + uint4(0, 1, 2, 3);
        const bool4 before = (v > me) || ((v == me) && (ix < b));
        const int4 c = select(int4(0), int4(1), before && (ix < nv));
        rank += (uint) (c.x + c.y + c.z + c.w);
    }
    rank = simd_sum(rank);
    if (lane == 0 && rank < TOPP) selp[(ulong) tg.y * TOPP + rank] = (int) b;
}

// The same for many blocks, where comparing every pair costs too much.  The blocks are cut into chunks of
// a.c; at least TOPP blocks reach the TOPP-th largest chunk maximum, so only blocks that reach it can be
// among the TOPP best, and only those are ranked.
//   d_idx_cmax: one thread per (chunk, token) -> the chunk's maximum
//   d_idx_thr:  one SIMD group per (chunk, token) -> thr[token] = the TOPP-th largest maximum
//   d_idx_rankf: d_idx_rank, skipping blocks below thr[token]
struct RankFArgs { uint pos0; uint n0; uint ldS; uint c; uint ldC; uint pad0; uint pad1; uint pad2; };

kernel void d_idx_cmax(constant RankFArgs & a, device const float * S, device float * cm, uint2 gid [[thread_position_in_grid]]) {
    const uint nv = (a.pos0 + a.n0 + gid.y + 1) / KP;
    device const float * s = S + (ulong) gid.y * a.ldS;
    float m = -INFINITY;
    for (uint j = gid.x * a.c; j < min(nv, (gid.x + 1) * a.c); ++j) m = max(m, s[j]);
    cm[(ulong) gid.y * a.ldC + gid.x] = m;
}

kernel void d_idx_thr(constant RankFArgs & a, device const float * cm, device float * thr,
                      uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint b = tg.x;
    const uint nc = ((a.pos0 + a.n0 + tg.y + 1) / KP + a.c - 1) / a.c;
    if (b >= nc) return;
    device const float * s = cm + (ulong) tg.y * a.ldC;
    const float me = s[b];
    uint rank = 0;
    for (uint j = lane * 4; j < nc; j += SW * 4) {
        const float4 v = ld4(s + j);
        const uint4 ix = j + uint4(0, 1, 2, 3);
        const bool4 before = (v > me) || ((v == me) && (ix < b));
        const int4 c = select(int4(0), int4(1), before && (ix < nc));
        rank += (uint) (c.x + c.y + c.z + c.w);
    }
    rank = simd_sum(rank);
    if (lane == 0 && rank == TOPP - 1) thr[tg.y] = me;
}

kernel void d_idx_rankf(constant RankFArgs & a, device const float * S, device int * selp, device const float * thr,
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint b = tg.x;
    const uint nv = (a.pos0 + a.n0 + tg.y + 1) / KP;
    if (b >= nv) return;
    device const float * s = S + (ulong) tg.y * a.ldS;
    const float me = s[b];
    if (me < thr[tg.y]) return;
    uint rank = 0;
    for (uint j = lane * 4; j < nv; j += SW * 4) {
        const float4 v = ld4(s + j);
        const uint4 ix = j + uint4(0, 1, 2, 3);
        const bool4 before = (v > me) || ((v == me) && (ix < b));
        const int4 c = select(int4(0), int4(1), before && (ix < nv));
        rank += (uint) (c.x + c.y + c.z + c.w);
    }
    rank = simd_sum(rank);
    if (lane == 0 && rank < TOPP) selp[(ulong) tg.y * TOPP + rank] = (int) b;
}

// attention for a few tokens (see k_attn_sel for which cells a token attends to), in two steps:
// d_attn_score: one thread per (cell, head, token) -> Sc[token * NH + head][j];
// d_attn_soft: softmax weights; d_attn_out: weighted sum of the values, output gate.
struct DAttnArgs { uint N; uint pos0; uint nDense; uint ldp; uint ldo; uint ldS; uint pad0; uint pad1; };

static inline uint sel_cell(const uint j, const uint r, const bool dense, device const int * sp) {
    if (dense) return j;
    const uint nt = (r + 1) % KP;
    return j < TOPP * KP ? (uint) sp[j / KP] * KP + j % KP : r - nt + 1 + (j - TOPP * KP);
}

kernel void d_attn_score(constant DAttnArgs & a, device const half * QG, device const half * Kc, device const int * selp,
                         device float * Sc, uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, n = gid.y / NH, h = gid.y % NH;
    if (n >= a.N) return;
    const uint r = a.pos0 + n;
    const bool dense = n < a.nDense;
    const uint count = dense ? r + 1 : TOPP * KP + (r + 1) % KP;
    if (j >= count) return;
    const uint cell = sel_cell(j, r, dense, selp + (ulong) (dense ? 0 : n - a.nDense) * TOPP);
    const uint hk = h / GQA, g = h % GQA;
    device const half4 * qp = (device const half4 *) (QG + (((ulong) hk * a.N + n) * GQA + g) * DH);
    device const half4 * kp = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH);
    float4 acc = 0;
    for (uint i = 0; i < DH / 4; ++i) acc += float4(qp[i]) * float4(kp[i]);
    Sc[(ulong) gid.y * a.ldS + j] = acc.x + acc.y + acc.z + acc.w;
}

// scores -> softmax weights in place; the sum of the weights goes to slot ldS - 1.  One SIMD group per (head, token).
kernel void d_attn_soft(constant DAttnArgs & a, device float * Sc,
                        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint n = tg.x / NH;
    const uint r = a.pos0 + n;
    const uint count = n < a.nDense ? r + 1 : TOPP * KP + (r + 1) % KP;
    device float * sc = Sc + (ulong) tg.x * a.ldS;
    float m = -1e30f;
    for (uint j = lane; j < count; j += SW) m = max(m, sc[j]);
    const float M = simd_max(m);
    float ps = 0;
    for (uint j = lane; j < count; j += SW) {
        const float p = exp(sc[j] - M);
        sc[j] = p;
        ps += p;
    }
    ps = simd_sum(ps);
    if (lane == 0) sc[a.ldS - 1] = ps;
}

// One SIMD group per (16 output dims, head, token)
kernel void d_attn_out(constant DAttnArgs & a, device const float * Sc, device const half * Vc, device const int * selp,
                       device const float * P, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint d16 = tg.x, n = tg.y / NH, h = tg.y % NH, hk = h / GQA;
    const uint r = a.pos0 + n;
    const bool dense = n < a.nDense;
    const uint count = dense ? r + 1 : TOPP * KP + (r + 1) % KP;
    device const int * sp = selp + (ulong) (dense ? 0 : n - a.nDense) * TOPP;
    device const float * sc = Sc + (ulong) tg.y * a.ldS;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint j = lane; j < count; j += SW) {
        const float p = sc[j];
        device const half4 * vp = (device const half4 *) (Vc + (ulong) sel_cell(j, r, dense, sp) * DKV + hk * DH) + d16 * 4;
        a0 += p * float4(vp[0]); a1 += p * float4(vp[1]); a2 += p * float4(vp[2]); a3 += p * float4(vp[3]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane != 0) return;
    const float inv = 1.0f / sc[a.ldS - 1];
    device const float * gp = P + (ulong) n * a.ldp + h * 2 * DH + DH + d16 * 16;
    device half4 * o = (device half4 *) (Out + (ulong) n * a.ldo + h * DH) + d16 * 4;
    o[0] = half4(a0 * inv / (1.0f + exp(-ld4(gp))));
    o[1] = half4(a1 * inv / (1.0f + exp(-ld4(gp + 4))));
    o[2] = half4(a2 * inv / (1.0f + exp(-ld4(gp + 8))));
    o[3] = half4(a3 * inv / (1.0f + exp(-ld4(gp + 12))));
}

// mat-vec with the weights of a chosen expert: slot j = token * NU + k uses expert ex[j], whose rowsPer rows
// start at Wt + ex[j] * rowsPer rows.  x row = token.  FC_MODE 0: y[j][r] = <w_r, x>;  3: yh[j][r] = silu(y[j][r]) * <w_r, x>
struct MvXArgs { uint K; uint ldx; uint ldy; uint rowsPer; };

kernel void d_mv_x(constant MvXArgs & a, device const uchar * Wt, device const half * x, device float * y, device half * yh,
                   device const int * ex, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR, j = tg.y;
    const uint rowBytes = fmt_row_bytes(a.K), nb = a.K / 32;
    device const uchar * base = Wt + (ulong) ex[j] * a.rowsPer * rowBytes;
    device const half4 * xr = (device const half4 *) (x + (ulong) (j / NU) * a.ldx);
    for (uint r = 0; r < MVR; ++r) {
        device const uchar * row = base + (ulong) (r0 + r) * rowBytes;
        float acc = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w(row, nb, u, w);
            float4 t = 0;
            for (uint i = 0; i < 8; ++i) t += w[i] * float4(xr[u * 8 + i]);
            acc += t.x + t.y + t.z + t.w;
        }
        const float v = simd_sum(acc);
        if (tis != 0) continue;
        const ulong o = (ulong) j * a.ldy + r0 + r;
        if (FC_MODE == 0) y[o] = v;
        else yh[o] = half(clamp(silu1(y[o]) * v, -65000.0f, 65000.0f));
    }
}

// expert output: out[b][d] = sum_k wg[b][k] <DN[ex[b][k]] row d, act[b][k]> + wg[b][NU] * ysh[b][d].
// One SIMD group per (MVR rows, token); the FE / 32 units of the NU experts are spread over the threads.
struct ExpDnArgs { uint ldo; uint pad0; uint pad1; uint pad2; };

kernel void d_exp_dn(constant ExpDnArgs & a, device const uchar * Wt, device const half * act, device const int * ex,
                     device const float * wg, device const float * ysh, device float * out,
                     uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR, b = tg.y;
    const uint nb = FE / 32, rowBytes = fmt_row_bytes(FE);
    for (uint r = 0; r < MVR; ++r) {
        float acc = 0;
        for (uint i = tis; i < nb * NU; i += SW) {
            const uint k = i / nb, u = i % nb;
            device const uchar * row = Wt + ((ulong) ex[b * NU + k] * D + r0 + r) * rowBytes;
            float4 w[8];
            unit_w(row, nb, u, w);
            device const half4 * xv = (device const half4 *) (act + (ulong) (b * NU + k) * FE) + u * 8;
            float4 t = 0;
            for (uint j = 0; j < 8; ++j) t += w[j] * float4(xv[j]);
            acc += (t.x + t.y + t.z + t.w) * wg[b * (NU + 4) + k];
        }
        const float v = simd_sum(acc);
        if (tis == 0) out[(ulong) b * a.ldo + r0 + r] = v + wg[b * (NU + 4) + NU] * ysh[(ulong) b * D + r0 + r];
    }
}

