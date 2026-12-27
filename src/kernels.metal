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
#define HSLOTS 32                  // slots of the per-layer position rings (power of two)
#define PSLOTS 32                  // slots of the n-gram embedding ring
#define BMAX 12                    // max tokens per generation pass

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
constant half kIQ4NL_h[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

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


// Extract float4 sub (0..7) of unit u (32 weights) of a row in format FC_FMT (zero-waste per-thread decode).
static inline float4 unit_w4(device const uchar * row, const uint nb, const uint u, const uint sub) {
    if (FC_FMT == F_H) {
        return float4(((device const half4 *) row)[u * 8 + sub]);
    } else if (FC_FMT == F_Q8) {
        const float s = float(((device const half *) row)[u]);
        return float4(char4(((device const packed_char4 *) (row + nb * 2))[u * 8 + sub])) * s;
    } else if (FC_FMT == F_Q8S) {
        const float2 s = float2(((device const half2 *) row)[u]);
        return float4(char4(((device const packed_char4 *) (row + nb * 4))[u * 8 + sub])) * (sub < 4 ? s.x : s.y);
    } else if (FC_FMT == F_T2) {
        const float s = float(((device const half *) row)[u >> 1]);
        const uint by = uint((row + nb)[u * 8 + sub]);
        return (float4((uint4(by) >> uint4(0, 2, 4, 6)) & 3u) - 1.0f) * s;
    } else {
        const float2 ab = float2(((device const half2 *) row)[u]);
        device const uchar * codes = row + nb * 4 + (FC_FMT == F_N5 ? nb * 4 : 0);
        const uint c = sub & 3u;
        const bool hiHalf = sub >= 4u;
        const uint4 by = uint4(uchar4(((device const packed_uchar4 *) codes)[u * 4 + c]));
        uint4 q = hiHalf ? (by >> 4) : (by & 15u);
        if (FC_FMT == F_N5) {
            const uint hb = ((device const uint *) (row + nb * 4))[u];
            const uint sh = (hiHalf ? 16u : 0u) + c * 4u;
            q |= ((uint4(hb) >> (sh + uint4(0, 1, 2, 3))) & 1u) << 4;
        }
        if (FC_FMT == F_N4T) {
            return float4(kIQ4NL[q.x], kIQ4NL[q.y], kIQ4NL[q.z], kIQ4NL[q.w]) * ab.x;
        } else if (FC_FMT == F_N4X) {
            const float4 t = float4(q) - 7.5f;
            return (8.0f * t + select(float4(0), 2.0f * sign(t), abs(t) > 7.0f)) * (hiHalf ? ab.y : ab.x);
        } else if (FC_FMT == F_N4D) {
            const float4 t = float4(q) - 2.5f;
            return (t * (0.5f * abs(t) + 16.0f) - 0.125f * sign(t)) * (hiHalf ? ab.y : ab.x);
        } else {
            return float4(q) * ab.x + ab.y;
        }
    }
}

// Coalesced 8-lanes/row quantized decode for K_step=64 (2 units = 64 weights -> 2 half4s per lane, zero inner loop).
// Lanes c8 = 0..7 read 32 contiguous packed bytes in one coalesced cache-line transaction (16x fewer cache-line misses).
static inline void unit_w_tg_h_c8(device const uchar * row, const uint nb, const uint uIdx, const uint c, threadgroup half4 * dst) {
    if (FC_FMT == F_N4) {
        const half2 ab = ((device const half2 *) row)[uIdx];
        const ushort4 by = ushort4(uchar4(((device const packed_uchar4 *) (row + nb * 4))[uIdx * 4u + c]));
        dst[c]     = half4(by & 15u) * ab.x + ab.y;
        dst[4 + c] = half4(by >> 4)  * ab.x + ab.y;
    } else if (FC_FMT == F_N5) {
        const half2 ab = ((device const half2 *) row)[uIdx];
        const uint hb = ((device const uint *) (row + nb * 4))[uIdx];
        const ushort hbl = ushort(hb), hbh = ushort(hb >> 16);
        const ushort4 by = ushort4(uchar4(((device const packed_uchar4 *) (row + nb * 8))[uIdx * 4u + c]));
        const ushort4 sh = ushort4(c * 4u) + ushort4(0, 1, 2, 3);
        dst[c]     = half4((by & 15u) | (((ushort4(hbl) >> sh) & 1u) << 4)) * ab.x + ab.y;
        dst[4 + c] = half4((by >> 4)  | (((ushort4(hbh) >> sh) & 1u) << 4)) * ab.x + ab.y;
    } else if (FC_FMT == F_N4T) {
        const half a = ((device const half2 *) row)[uIdx].x;
        const uchar4 by = uchar4(((device const packed_uchar4 *) (row + nb * 4))[uIdx * 4u + c]);
        const uchar4 lo = by & 15u, hi = by >> 4;
        dst[c]     = half4(kIQ4NL_h[lo.x], kIQ4NL_h[lo.y], kIQ4NL_h[lo.z], kIQ4NL_h[lo.w]) * a;
        dst[4 + c] = half4(kIQ4NL_h[hi.x], kIQ4NL_h[hi.y], kIQ4NL_h[hi.z], kIQ4NL_h[hi.w]) * a;
    } else if (FC_FMT == F_Q8) {
        const half s = ((device const half *) row)[uIdx];
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2) + uIdx * 8u;
        dst[c]     = half4(char4(q[c])) * s;
        dst[4 + c] = half4(char4(q[4u + c])) * s;
    } else if (FC_FMT == F_Q8S) {
        const half2 s = ((device const half2 *) row)[uIdx];
        device const packed_char4 * q = (device const packed_char4 *) (row + nb * 4) + uIdx * 8u;
        dst[c]     = half4(char4(q[c])) * s.x;
        dst[4 + c] = half4(char4(q[4u + c])) * s.y;
    } else if (FC_FMT == F_H) {
        device const half4 * q = (device const half4 *) row + uIdx * 8u;
        dst[c]     = q[c];
        dst[4 + c] = q[4u + c];
    } else {
        dst[c]     = half4(unit_w4(row, nb, uIdx, c));
        dst[4 + c] = half4(unit_w4(row, nb, uIdx, 4u + c));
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
#define GEMM_KERNEL(NAME, TB, TA, TC, NX, MX, RELAX) \
kernel void NAME(constant GemmArgs & a, device const TB * Bp, device const TA * Ap, device TC * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.NX * TILE, m0 = tg.MX * TILE; \
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0); \
    auto tB = tensor((device TB *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb})); \
    auto tA = tensor((device TA *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, RELAX, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), TC>(); \
    mm.run(tB, tA, cT); \
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc})); \
    cT.store(tD); \
}

// grid x (fastest) walks the weight tiles, so neighbouring threadgroups share the activation tile
GEMM_KERNEL(k_gemm_hh_f, half, half, float, y, x, true)
GEMM_KERNEL(k_gemm_hh_h, half, half, half, y, x, true)
GEMM_KERNEL(k_gemm_ff_f, float, float, float, y, x, false)

// 128x128 (8 SG) FP16 GEMM for large prefill batches
kernel void k_gemm_hh_128(constant GemmArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                          uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * 128, m0 = tg.x * 128;
    const int tn = min(128, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(128, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cT.store(tD);
}

kernel void k_gemm_hh_128_h(constant GemmArgs & a, device const half * Bp, device const half * Ap, device half * Cp,
                            uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * 128, m0 = tg.x * 128;
    const int tn = min(128, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(128, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto cH = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), half>();
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cH[i] = half(cT[i]);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cH.store(tD);
}

// 128x128 (8 SG) Hadamard-INT8 dense GEMM for large prefill batches
kernel void k_gemm_i8(constant GemmArgs & a, device int8_t * Bp, device const float * sx,
                      device int8_t * Ap, device const float * sw, device float * Cp,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    const int n0 = tg.y * 128, m0 = tg.x * 128;
    const int tn = min(128, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    if (tid < 128) {
        tsw[tid] = ((int) tid < tm) ? sw[m0 + tid] : 0.0f;
        tsx[tid] = ((int) tid < tn) ? sx[n0 + tid] : 0.0f;
    }
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(128, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mm;
    auto tB = tensor(Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor(Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cF = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        auto idx = cT.get_multidimensional_index(i);
        cF[i] = float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) 127)]);
    }
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cF.store(tD);
}

// 128x128 (8 SG) Hadamard-INT8 dense GEMM storing half output (halves DRAM writes for mixer UP gate [N x 8192])
kernel void k_gemm_i8_h(constant GemmArgs & a, device int8_t * Bp, device const float * sx,
                        device int8_t * Ap, device const float * sw, device half * Cp,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    const int n0 = tg.y * 128, m0 = tg.x * 128;
    const int tn = min(128, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    if (tid < 128) {
        tsw[tid] = ((int) tid < tm) ? sw[m0 + tid] : 0.0f;
        tsx[tid] = ((int) tid < tn) ? sx[n0 + tid] : 0.0f;
    }
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(128, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<8>> mm;
    auto tB = tensor(Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor(Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cH = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), half>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        auto idx = cT.get_multidimensional_index(i);
        cH[i] = half(float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) 127)]));
    }
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cH.store(tD);
}

// Fused mixer UP Hadamard-INT8 GEMM + k_hc_mix_h (64x128 tile, 4 SG = 128 threads, exact 16 KB TG staging).
// Eliminates the 67 MB bG write+read and dead bXf write completely (~13.4 GB saved per 4K chunk across 80 mixers).
kernel void k_gemm_i8_hc_mix(constant GemmArgs & a, device int8_t * Bp, device const float * sx,
                             device int8_t * Ap, device const float * sw, device const half * xn, device half * outH,
                             uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sG[64 * 128];
    const int n0 = tg.y * 64, m0 = tg.x * 128;
    const int tn = min(64, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto tB = tensor(Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor(Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    auto cH = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), half>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        auto idx = cT.get_multidimensional_index(i);
        const int col = min((int) idx[0], tm - 1);
        const int row = min((int) idx[1], tn - 1);
        cH[i] = half(float(cT[i]) * (sw[m0 + col] * sx[n0 + row]));
    }
    auto tOut = tensor(sG, dextents<int32_t, 2>(128, tn), array<int, 2>({1, 128}));
    cH.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads: col4 = 0..7 covers 32 output dims (d0..d0+31, 4 streams each = 128 gate cols)
    const uint d0 = (uint) m0 >> 2;
    const uint col4 = tid & 7u;
    const uint d4 = (d0 >> 2) + col4;
    for (uint row = tid >> 3; row < (uint) tn; row += 16u) {
        device const half4 * gp = (device const half4 *) 0;
        (void) gp;
        threadgroup const half4 * sp = (threadgroup const half4 *) (sG + row * 128u + col4 * 16u);
        const float4 g0 = float4(sp[0]), g1 = float4(sp[1]), g2 = float4(sp[2]), g3 = float4(sp[3]);
        const float4 gs[4] = {
            float4(g0.x, g1.x, g2.x, g3.x),
            float4(g0.y, g1.y, g2.y, g3.y),
            float4(g0.z, g1.z, g2.z, g3.z),
            float4(g0.w, g1.w, g2.w, g3.w),
        };
        const uint n = (uint) n0 + row;
        float4 acc = 0.0f;
        #pragma unroll
        for (uint s = 0; s < HC; ++s) {
            const float4 x = float4(((device const half4 *) (xn + ((ulong) n * HC + s) * D))[d4]);
            acc += x / (1.0f + exp(-gs[s]));
        }
        ((device half4 *) (outH + (ulong) n * a.ldc))[d4] = half4(acc * (1.0f / HC));
    }
}

// K-sliced variant for a long inner dimension: one dispatch per slice [k0, k0 + ks), accumulating into C
struct GemmSArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint k0; uint ks; uint acc; };

kernel void k_gemm_hh_f_s(constant GemmSArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                          uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * TILE, m0 = tg.x * TILE;
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb + a.k0, dextents<int32_t, 2>((int) a.ks, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K + a.k0, dextents<int32_t, 2>((int) a.ks, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, true,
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

// ------------------------------------------------------------------------------------------------
// Metal 4.1 on-the-fly Hadamard-INT8 expert prefill (halves expand DRAM writes & runs 120 TOPS INT8)
// ------------------------------------------------------------------------------------------------

static inline float4 rad4_sign(uint base_idx, uint salt) {
    uint4 idx = uint4(base_idx) + uint4(0, 1, 2, 3);
    uint4 h = (idx ^ salt) * 2654435761u;
    h ^= h >> 16;
    return select(float4(1.0f), float4(-1.0f), (h & 1u) != 0u);
}

static inline float4 fwht128_sg(float4 v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort d = 1; d < 32; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = (lane & d) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

template <uint B, uint NSG>
static inline void had2_quant(thread float4 * vals, ushort sg, ushort lane,
                              threadgroup half4 * smem, threadgroup float * smx,
                              device int8_t * dstQ, device float * dstS) {
    uint cnt = 0;
    for (uint b = sg; b < B; b += NSG, ++cnt) {
        float4 v = fwht128_sg(vals[cnt] * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        uint bp = (b + 17u * uint(lane)) % B;
        smem[bp * 32u + uint(lane)] = half4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = 0.0f;
    cnt = 0;
    for (uint b = sg; b < B; b += NSG, ++cnt) {
        float4 v = float4(smem[b * 32u + uint(lane)]);
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0x9E3779B9u), lane);
        vals[cnt] = v;
        float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = smx[0];
    for (uint g = 1; g < NSG; ++g) gmx = max(gmx, smx[g]);
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) *dstS = sc;
    cnt = 0;
    for (uint b = sg; b < B; b += NSG, ++cnt) {
        int4 qi = int4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
        *(device char4 *)(dstQ + b * 128u + uint(lane) * 4u) = char4(qi);
    }
}

// Quantized rows [rows x D=2048] -> Hadamard-INT8 rows + float scales (256 threads = 8 SG per row)
kernel void k_expand_had_i8_d(constant XArgs & a, device const uchar * src, device int8_t * dstQ, device float * dstS,
                              uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[16 * 32];
    threadgroup float smx[8];
    const uint r = tg.x;
    const uint nb = D / 32u;
    device const uchar * row = src + (ulong) r * fmt_row_bytes(D);
    float4 vals[2];
    uint cnt = 0;
    for (uint b = sg; b < D / 128u; b += 8, ++cnt) {
        vals[cnt] = unit_w4(row, nb, b * 4u + (lane >> 3), lane & 7u);
    }
    const ulong drow = a.dstRow0 + (ulong) (r / a.blk) * a.blkStride + r % a.blk;
    had2_quant<16, 8>(vals, sg, lane, smem, smx, dstQ + drow * D, dstS + drow);
}

// Quantized rows [rows x FE=512] -> Hadamard-INT8 rows + float scales (128 threads = 4 SG per row)
kernel void k_expand_had_i8_fe(constant XArgs & a, device const uchar * src, device int8_t * dstQ, device float * dstS,
                               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[4 * 32];
    threadgroup float smx[4];
    const uint r = tg.x;
    const uint nb = FE / 32u;
    device const uchar * row = src + (ulong) r * fmt_row_bytes(FE);
    float4 vals[1];
    vals[0] = unit_w4(row, nb, uint(sg) * 4u + (lane >> 3), lane & 7u);
    const ulong drow = a.dstRow0 + (ulong) (r / a.blk) * a.blkStride + r % a.blk;
    had2_quant<4, 4>(vals, sg, lane, smem, smx, dstQ + drow * FE, dstS + drow);
}

// Quantized rows [rows x 4096] -> Hadamard-INT8 rows + float scales (256 threads = 8 SG per row)
kernel void k_expand_had_i8_4096(constant XArgs & a, device const uchar * src, device int8_t * dstQ, device float * dstS,
                                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[32 * 32];
    threadgroup float smx[8];
    const uint r = tg.x;
    const uint nb = 4096u / 32u;
    device const uchar * row = src + (ulong) r * fmt_row_bytes(4096u);
    float4 vals[4];
    uint cnt = 0;
    for (uint b = sg; b < 32u; b += 8, ++cnt) {
        vals[cnt] = unit_w4(row, nb, b * 4u + (lane >> 3), lane & 7u);
    }
    const ulong drow = a.dstRow0 + (ulong) (r / a.blk) * a.blkStride + r % a.blk;
    had2_quant<32, 8>(vals, sg, lane, smem, smx, dstQ + drow * 4096u, dstS + drow);
}

// FP16 activation rows [N x 4096] -> Hadamard-INT8 rows + float scales (256 threads per row)
kernel void k_had_quant_h_4096(constant XArgs & a, device const half * src, device int8_t * dstQ, device float * dstS,
                               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[32 * 32];
    threadgroup float smx[8];
    const uint r = tg.x;
    device const half4 * sp = (device const half4 *)(src + (ulong) r * 4096u);
    float4 vals[4];
    uint cnt = 0;
    for (uint b = sg; b < 32u; b += 8, ++cnt) vals[cnt] = float4(sp[b * 32u + uint(lane)]);
    had2_quant<32, 8>(vals, sg, lane, smem, smx, dstQ + (ulong) r * 4096u, dstS + r);
}

// FP16 activation rows [N x D=2048] -> Hadamard-INT8 rows + float scales (256 threads per row)
kernel void k_had_quant_h_d(constant XArgs & a, device const half * src, device int8_t * dstQ, device float * dstS,
                            uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[16 * 32];
    threadgroup float smx[8];
    const uint r = tg.x;
    device const half4 * sp = (device const half4 *)(src + (ulong) r * D);
    float4 vals[2];
    uint cnt = 0;
    for (uint b = sg; b < D / 128u; b += 8, ++cnt) vals[cnt] = float4(sp[b * 32u + uint(lane)]);
    had2_quant<16, 8>(vals, sg, lane, smem, smx, dstQ + (ulong) r * D, dstS + r);
}

// Quantized rows [rows x W=8192] -> Hadamard-INT8 rows + float scales (256 threads = 8 SG per row, mixer DI)
kernel void k_expand_had_i8_8192(constant XArgs & a, device const uchar * src, device int8_t * dstQ, device float * dstS,
                                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[64 * 32];
    threadgroup float smx[8];
    const uint r = tg.x;
    const uint nb = W / 32u;
    device const uchar * row = src + (ulong) r * fmt_row_bytes(W);
    float4 vals[8];
    uint cnt = 0;
    for (uint b = sg; b < 64u; b += 8, ++cnt) {
        vals[cnt] = unit_w4(row, nb, b * 4u + (lane >> 3), lane & 7u);
    }
    const ulong drow = a.dstRow0 + (ulong) (r / a.blk) * a.blkStride + r % a.blk;
    had2_quant<64, 8>(vals, sg, lane, smem, smx, dstQ + drow * W, dstS + drow);
}

// Quantized rows [rows x LR=256] -> Hadamard-INT8 rows + float scales (64 threads = 2 SG per row, mixer UP)
kernel void k_expand_had_i8_256(constant XArgs & a, device const uchar * src, device int8_t * dstQ, device float * dstS,
                                uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[2 * 32];
    threadgroup float smx[2];
    const uint r = tg.x;
    const uint nb = LR / 32u;
    device const uchar * row = src + (ulong) r * fmt_row_bytes(LR);
    float4 vals[1];
    vals[0] = unit_w4(row, nb, uint(sg) * 4u + (lane >> 3), lane & 7u);
    const ulong drow = a.dstRow0 + (ulong) (r / a.blk) * a.blkStride + r % a.blk;
    had2_quant<2, 2>(vals, sg, lane, smem, smx, dstQ + drow * LR, dstS + drow);
}

// FP16 activation rows [N x W=8192] -> Hadamard-INT8 rows + float scales (256 threads per row, mixer DI input)
kernel void k_had_quant_h_8192(constant XArgs & a, device const half * src, device int8_t * dstQ, device float * dstS,
                               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[64 * 32];
    threadgroup float smx[8];
    const uint r = tg.x;
    device const half4 * sp = (device const half4 *)(src + (ulong) r * W);
    float4 vals[8];
    uint cnt = 0;
    for (uint b = sg; b < 64u; b += 8, ++cnt) vals[cnt] = float4(sp[b * 32u + uint(lane)]);
    had2_quant<64, 8>(vals, sg, lane, smem, smx, dstQ + (ulong) r * W, dstS + r);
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
        for (uint c = 0; c < GCOL; c += 4) {          // four columns per reduction
            for (uint i = 0; i < 4; ++i) s[c + i] *= d;
            const float4 p = simd_sum(float4(dot(s[c], k), dot(s[c + 1], k), dot(s[c + 2], k), dot(s[c + 3], k)));
            const float4 e = (ld4(vp + c) - p) * beta;
            for (uint i = 0; i < 4; ++i) s[c + i] += k * e[i];
        }
        if (t >= a.outFrom) {
            const float4 q = ld4(row + kh * DS + tis * 4);
            device float * op = O + (ulong) (t - a.outFrom) * a.ldo + h * DS + j0;
            for (uint c = 0; c < GCOL; c += 4) {
                const float4 o = simd_sum(float4(dot(s[c], q), dot(s[c + 1], q), dot(s[c + 2], q), dot(s[c + 3], q))) * a.scale;
                if (tis == 0) st4(op + c, o);
            }
        }
        if (t + 1 == a.storeAfter) for (uint c = 0; c < GCOL; ++c) st4(sp + c * DS, s[c]);
        if (t + 1 == a.snapAfter) for (uint c = 0; c < GCOL; ++c) st4(snap + ((ulong) (h * DS + j0 + c) * DS + tis * 4), s[c]);
    }
}

// Chunkwise parallel gated delta rule for prefill (chunk size C = 64, WY representation + FP16-input/FP32-accum MPP).
//   k_gdn_chunk_prep:  one 128-thread TG per (chunk, value head) -> half U, W, Kt, Qt, M + float Gend
//   k_gdn_chunk_recur: 4 TGs (32 value cols each) per value head -> FP32 state S, FP16-input MPP over nChunks
struct GdnChunkArgs { uint nChunks; uint ldo; float scale; uint pad; };

kernel void k_gdn_chunk_prep(constant GdnChunkArgs & a, device const float * CQ, device const float * GB,
                             device half * U, device half * Wout, device half * Kt, device half * Qt,
                             device half * M, device float * Gend,
                             uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup float sA[64 * 64];
    threadgroup half sTh[64 * 64];
    threadgroup float sG[64];
    threadgroup float sBeta[64];
    const uint c = tg.x, h = tg.y, kh = h % GKH;
    const uint t0 = c * 64;
    if (ti < 64) {
        device const float * gb = GB + (ulong) (t0 + ti) * (2 * GVH);
        const float d = gb[h];
        sG[ti] = d > 1e-37f ? log(d) : -100.0f;
        sBeta[ti] = gb[GVH + h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        float acc = 0.0f;
        for (uint i = 0; i < 64; ++i) { acc += sG[i]; sG[i] = acc; }
        Gend[(ulong) c * GVH + h] = exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Write half Bv -> U_ch, half Bk -> W_ch, half Kt_ch (also raw K in half for K@K^T), half Qt_ch
    const ulong off128 = ((ulong) c * GVH + h) * 64 * DS;
    device half * Uch = U + off128;
    device half * Wch = Wout + off128;
    device half * Ktch = Kt + off128;
    device half * Qtch = Qt + off128;
    const float gEnd = sG[63];
    for (uint idx = ti; idx < 64 * (DS / 4); idx += 128) {
        const uint i = idx >> 5, j4 = (idx & 31) * 4;
        device const float * row = CQ + (ulong) (t0 + i) * GC;
        const float4 qv = ld4(row + kh * DS + j4);
        const float4 kv = ld4(row + GQK + kh * DS + j4);
        const float4 vv = ld4(row + 2 * GQK + h * DS + j4);
        const float gi = sG[i], eg = exp(gi), bi = sBeta[i];
        ((device half4 *) (Uch + i * DS + j4))[0] = half4(clamp(vv * bi, -65000.0f, 65000.0f));
        ((device half4 *) (Wch + i * DS + j4))[0] = half4(clamp(kv * (bi * eg), -65000.0f, 65000.0f));
        ((device half4 *) (Ktch + i * DS + j4))[0] = half4(kv);
        ((device half4 *) (Qtch + i * DS + j4))[0] = half4(qv);
    }
    threadgroup_barrier(mem_flags::mem_device);

    // 2. K @ K^T -> sA (FP16 inputs, FP32 accum via MPP Neural Accelerators)
    auto tK = tensor(Ktch, extents<int32_t, DS, 64>(), array<int, 2>({1, DS}));
    auto tQ = tensor(Qtch, extents<int32_t, DS, 64>(), array<int, 2>({1, DS}));
    auto tA = tensor(sA, extents<int32_t, 64, 64>(), array<int, 2>({1, 64}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 64, DS, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm_kk;
    mm_kk.run(tK, tK, tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Strictly lower-triangular A_ij = beta_i * exp(G_i - G_j) * (k_i . k_j)
    for (uint idx = ti; idx < 64 * 64; idx += 128) {
        const uint i = idx >> 6, j = idx & 63;
        sA[idx] = (i > j) ? (sBeta[i] * exp(sG[i] - sG[j]) * sA[idx]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Blocked FP32 inversion (I + A)^-1 -> T in place in sA: 4x parallel 16x16 -> 2x 32x32 -> 64x64 (5 barriers vs 126)
    {
        const ushort sg = ti >> 5;
        const ushort lane = ti & 31u;
        const uint b0 = uint(sg) * 16u;
        if (lane < 16u) sA[b0 * 64u + b0 + lane] = (lane == 0u) ? 1.0f : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 1u; i < 16u; ++i) {
            float val = 0.0f;
            if (lane < i) {
                val = -sA[(b0 + i) * 64u + b0 + lane];
                for (uint m = lane + 1u; m < i; ++m) val -= sA[(b0 + i) * 64u + b0 + m] * sA[(b0 + m) * 64u + b0 + lane];
            } else if (lane == i) {
                val = 1.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16u) sA[(b0 + i) * 64u + b0 + lane] = val;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: T10 = -T11 * L10 * T00 and T32 = -T33 * L32 * T22 in parallel (reuse sTh as float[2048] scratch)
    threadgroup float * sTmp = (threadgroup float *) sTh;
    for (uint idx = ti; idx < 512u; idx += 128u) {
        const uint blk = idx >> 8;             // 0 -> (1,0), 1 -> (3,2)
        const uint r = (idx >> 4) & 15u;
        const uint c = idx & 15u;
        const uint row0 = blk * 32u + 16u;
        const uint col0 = blk * 32u;
        float acc = 0.0f;
        for (uint k = c; k < 16u; ++k) acc += sA[(row0 + r) * 64u + col0 + k] * sA[(col0 + k) * 64u + col0 + c];
        sTmp[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = ti; idx < 512u; idx += 128u) {
        const uint blk = idx >> 8;
        const uint r = (idx >> 4) & 15u;
        const uint c = idx & 15u;
        const uint row0 = blk * 32u + 16u;
        const uint col0 = blk * 32u;
        float acc = 0.0f;
        for (uint k = 0u; k <= r; ++k) acc += sA[(row0 + r) * 64u + row0 + k] * sTmp[blk * 256u + k * 16u + c];
        sA[(row0 + r) * 64u + col0 + c] = -acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: T_BA = -T_BB * L_BA * T_AA (32x32 bottom-left block)
    for (uint idx = ti; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        float acc = 0.0f;
        for (uint k = c; k < 32u; ++k) acc += sA[(32u + r) * 64u + k] * sA[k * 64u + c];
        sTmp[idx] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = ti; idx < 1024u; idx += 128u) {
        const uint r = idx >> 5;
        const uint c = idx & 31u;
        float acc = 0.0f;
        for (uint k = 0u; k <= r; ++k) acc += sA[(32u + r) * 64u + 32u + k] * sTmp[k * 32u + c];
        sA[(32u + r) * 64u + c] = -acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = ti; idx < 64 * 64; idx += 128) sTh[idx] = half(sA[idx]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. U = T @ Bv and W = T @ Bk in place (FP16 inputs, FP32 accum -> half)
    auto tTh = tensor(sTh, extents<int32_t, 64, 64>(), array<int, 2>({1, 64}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 64, 64, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm_tb;
    for (uint col = 0; col < DS; col += 64) {
        auto tB = tensor(Uch + col, extents<int32_t, 64, 64>(), array<int, 2>({1, DS}));
        auto cU = mm_tb.get_destination_cooperative_tensor<decltype(tTh), decltype(tB), float>();
        mm_tb.run(tTh, tB, cU);
        auto cH = mm_tb.get_destination_cooperative_tensor<decltype(tTh), decltype(tB), half>();
        for (ushort i = 0; i < cU.get_capacity(); ++i) if (cU.is_valid_element(i)) cH[i] = half(clamp(cU[i], -65000.0f, 65000.0f));
        threadgroup_barrier(mem_flags::mem_none);
        cH.store(tB);
    }
    for (uint col = 0; col < DS; col += 64) {
        auto tB = tensor(Wch + col, extents<int32_t, 64, 64>(), array<int, 2>({1, DS}));
        auto cW = mm_tb.get_destination_cooperative_tensor<decltype(tTh), decltype(tB), float>();
        mm_tb.run(tTh, tB, cW);
        auto cH = mm_tb.get_destination_cooperative_tensor<decltype(tTh), decltype(tB), half>();
        for (ushort i = 0; i < cW.get_capacity(); ++i) if (cW.is_valid_element(i)) cH[i] = half(clamp(cW[i], -65000.0f, 65000.0f));
        threadgroup_barrier(mem_flags::mem_none);
        cH.store(tB);
    }

    // 6. M = tril(exp(G_i - G_j) * (Q @ K^T)) -> M_ch (half), then scale Kt and Qt in place
    mm_kk.run(tQ, tK, tA);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half * Mch = M + ((ulong) c * GVH + h) * 64 * 64;
    for (uint idx = ti; idx < 64 * 64; idx += 128) {
        const uint i = idx >> 6, j = idx & 63;
        Mch[idx] = (i >= j) ? half(exp(sG[i] - sG[j]) * sA[idx]) : half(0);
    }
    for (uint idx = ti; idx < 64 * (DS / 4); idx += 128) {
        const uint i = idx >> 5, j4 = (idx & 31) * 4;
        const float gi = sG[i];
        ((device half4 *) (Ktch + i * DS + j4))[0] = half4(float4(((device half4 *) (Ktch + i * DS + j4))[0]) * exp(gEnd - gi));
        ((device half4 *) (Qtch + i * DS + j4))[0] = half4(float4(((device half4 *) (Qtch + i * DS + j4))[0]) * exp(gi));
    }
}

kernel void k_gdn_chunk_recur(constant GdnChunkArgs & a, device const half * U, device const half * Wout,
                              device const half * Kt, device const half * Qt, device const half * M,
                              device const float * Gend, device float * S, device float * O,
                              uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup float sS[32 * DS];
    threadgroup half sSh[32 * DS];
    threadgroup half sD[64 * 32];
    const uint j0 = tg.x * 32, h = tg.y;
    device float * sp = S + (ulong) (h * DS + j0) * DS;
    for (uint idx = ti; idx < 32 * (DS / 4); idx += 128) {
        const float4 v = ((device const float4 *) sp)[idx];
        ((threadgroup float4 *) sS)[idx] = v;
        ((threadgroup half4 *) sSh)[idx] = half4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tSf = tensor(sS, extents<int32_t, DS, 32>(), array<int, 2>({1, DS}));
    auto tSh = tensor(sSh, extents<int32_t, DS, 32>(), array<int, 2>({1, DS}));
    auto tD = tensor(sD, extents<int32_t, 32, 64>(), array<int, 2>({1, 32}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 32, DS, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm_ws;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 32, 64, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm_md;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(32, DS, 64, true, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm_dk;

    for (uint c = 0; c < a.nChunks; ++c) {
        const ulong off128 = ((ulong) c * GVH + h) * 64 * DS;
        const ulong offM = ((ulong) c * GVH + h) * 64 * 64;
        device const half * Uch = U + off128;
        auto tW = tensor((device half *) Wout + off128, extents<int32_t, DS, 64>(), array<int, 2>({1, DS}));
        auto tQt = tensor((device half *) Qt + off128, extents<int32_t, DS, 64>(), array<int, 2>({1, DS}));
        auto tKt = tensor((device half *) Kt + off128, extents<int32_t, DS, 64>(), array<int, 2>({1, DS}));
        auto tM = tensor((device half *) M + offM, extents<int32_t, 64, 64>(), array<int, 2>({1, 64}));

        // 1. Delta = U_slice - W @ S^T -> sD (half)
        auto cD = mm_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tSh), float>();
        mm_ws.run(tW, tSh, cD);
        auto cDh = mm_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tSh), half>();
        for (ushort i = 0; i < cD.get_capacity(); ++i) {
            if (cD.is_valid_element(i)) {
                const auto idx = cD.get_multidimensional_index(i);
                cDh[i] = half(clamp(float(Uch[idx[1] * DS + j0 + idx[0]]) - cD[i], -65000.0f, 65000.0f));
            }
        }
        cDh.store(tD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. O = scale * (Qt @ S^T + M @ Delta) -> O (float)
        auto cO = mm_ws.get_destination_cooperative_tensor<decltype(tQt), decltype(tSh), float>();
        mm_ws.run(tQt, tSh, cO);
        mm_md.run(tM, tD, cO);
        for (ushort i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] *= a.scale;
        auto tO = tensor(O + (ulong) (c * 64) * a.ldo + h * DS + j0, extents<int32_t, 32, 64>(), array<int, 2>({1, (int) a.ldo}));
        cO.store(tO);

        // 3. S = Gend * S + Delta^T @ Kt -> sS (FP32) + sSh (half)
        auto cS = mm_dk.get_destination_cooperative_tensor<decltype(tD), decltype(tKt), float>();
        cS.load(tSf);
        const float ge = Gend[(ulong) c * GVH + h];
        for (ushort i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] *= ge;
        mm_dk.run(tD, tKt, cS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cS.store(tSf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = ti; idx < 32 * (DS / 4); idx += 128) {
            ((threadgroup half4 *) sSh)[idx] = half4(((threadgroup float4 *) sS)[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = ti; idx < 32 * (DS / 4); idx += 128) {
        ((device float4 *) sp)[idx] = ((threadgroup float4 *) sS)[idx];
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
// One threadgroup of 128 threads (4 SIMD groups, 4 x float4 per thread) per (stream, token): single global memory pass.
struct HcNormArgs { uint N; float eps; uint hasAdd; uint ldi; uint injCol; uint wantOut; uint pad1; uint pad2; };

kernel void k_hc_norm(constant HcNormArgs & a, device float * res, device const float * add, device const float * inj,
                      device const float * gamma, device half * out, device float * invb, device float * outF,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[4];
    const uint s = tg.x, n = tg.y;
    device float4 * c = (device float4 *) (res + ((ulong) n * HC + s) * D);
    float4 v[4];
    float ss = 0;
    if (a.hasAdd) {
        const float wg = 2.0f / (1.0f + exp(-inj[(ulong) n * a.ldi + a.injCol + s] * (1.0f / HC)));
        device const float4 * ad = (device const float4 *) (add + (ulong) n * D);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            const uint i = k * 128u + ti;
            v[k] = c[i] + ad[i] * wg;
            c[i] = v[k];
            ss += dot(v[k], v[k]);
        }
    } else {
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            v[k] = c[k * 128u + ti];
            ss += dot(v[k], v[k]);
        }
    }
    if (!a.wantOut) return;
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = part[0] + part[1] + part[2] + part[3];
    const float inv = 1.0f / sqrt(tot / D + a.eps);
    if (ti == 0) invb[n * HC + s] = inv;
    device const float4 * g = (device const float4 *) (gamma + s * D);
    if (a.wantOut == 2) {
        device float4 * of = (device float4 *) (outF + ((ulong) n * HC + s) * D);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) { const uint i = k * 128u + ti; of[i] = v[k] * inv * g[i]; }
    } else {
        device half4 * o = (device half4 *) (out + ((ulong) n * HC + s) * D);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) { const uint i = k * 128u + ti; o[i] = half4(v[k] * inv * g[i]); }
    }
}

// Fused k_hc_norm + k_had_quant_h_8192 (1 TG of 256 threads = 8 SG per token, 2 SGs per stream).
// Updates residual res += add * wg, computes per-stream RMSNorm -> bXn (half), AND Hadamard-INT8 quantizes
// directly into bXnI8/bXnSc in one pass without reading bXn back from DRAM (-5.36 GB/chunk across 80 mixers).
kernel void k_hc_norm_had_i8(constant HcNormArgs & a, device float * res, device const float * add, device const float * inj,
                             device const float * gamma, device half * outXn, device int8_t * dstQ, device float * dstS,
                             uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[64 * 32];
    threadgroup float part[8];
    const uint n = tg.x;
    const uint s = uint(sg) >> 1;      // 0..3
    const uint sub = uint(sg) & 1u;    // 0..1 (2 SGs = 64 threads per stream)

    device float4 * c = (device float4 *) (res + ((ulong) n * HC + s) * D);
    float4 vals[8];
    float ss = 0.0f;
    if (a.hasAdd) {
        const float wg = 2.0f / (1.0f + exp(-inj[(ulong) n * a.ldi + a.injCol + s] * (1.0f / HC)));
        device const float4 * ad = (device const float4 *) (add + (ulong) n * D);
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            const uint i = (k * 2u + sub) * 32u + uint(lane);
            vals[k] = c[i] + ad[i] * wg;
            c[i] = vals[k];
            ss += dot(vals[k], vals[k]);
        }
    } else {
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            const uint i = (k * 2u + sub) * 32u + uint(lane);
            vals[k] = c[i];
            ss += dot(vals[k], vals[k]);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / sqrt((part[s * 2u] + part[s * 2u + 1u]) / D + a.eps);

    device const float4 * g = (device const float4 *) (gamma + s * D);
    device half4 * ox = (device half4 *) (outXn + ((ulong) n * HC + s) * D);
    // Normalize, write bXn (half), and execute Pass 1 of 2-pass Hadamard transform
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const uint bLocal = k * 2u + sub;
        const uint i = bLocal * 32u + uint(lane);
        const half4 xh = half4(vals[k] * inv * g[i]);
        ox[i] = xh;
        const uint b = s * 16u + bLocal;
        float4 v = fwht128_sg(float4(xh) * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        uint bp = (b + 17u * uint(lane)) % 64u;
        smem[bp * 32u + uint(lane)] = half4(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2 of Hadamard + per-row INT8 quantization (identical to had2_quant<64, 8>)
    float mx = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const uint b = uint(sg) + k * 8u;
        float4 v = float4(smem[b * 32u + uint(lane)]);
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0x9E3779B9u), lane);
        vals[k] = v;
        const float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0u) part[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = part[0];
    #pragma unroll
    for (uint gg = 1u; gg < 8u; ++gg) gmx = max(gmx, part[gg]);
    const float sc = gmx * (1.0f / 127.0f);
    const float qinv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0u && lane == 0u) dstS[n] = sc;
    device int8_t * dq = dstQ + (ulong) n * W;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const uint b = uint(sg) + k * 8u;
        *(device char4 *) (dq + b * 128u + uint(lane) * 4u) = char4(int4(rint(clamp(vals[k] * qinv, -127.0f, 127.0f))));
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

// Fused k_hc_lo + Hadamard-INT8 quant for LR=256 (64 threads = 2 SG per row, mixer UP input)
kernel void k_hc_lo_i8(constant HcLoArgs & a, device const float * li, device int8_t * dstQ, device float * dstS,
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[2 * 32];
    threadgroup float smx[2];
    const uint r = tg.x;
    const uint idx = uint(sg) * 128u + uint(lane) * 4u;
    float4 vals[1];
    vals[0] = silu4(ld4(li + (ulong) r * a.ldi + idx) * (1.0f / HC));
    had2_quant<2, 2>(vals, sg, lane, smem, smx, dstQ + (ulong) r * LR, dstS + r);
}

// mixed[n][d] = mean_s xn[n][s][d] * sigmoid(gate[n][d][s]) -> half and f32 (UP rows interleaved [D][HC]).
struct HcMixArgs { uint N; uint ldo; uint pad0; uint pad1; };

kernel void k_hc_mix(constant HcMixArgs & a, device const float * res, device const float * gamma, device const float * invb,
                     device const float * gate, device half * outH, device float * outF,
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D / 4 || gid.y >= a.N) return;
    const uint d0 = gid.x * 4;
    // gate[n] is [D][HC]: 4 consecutive float4s hold the HC=4 stream gates for d0..d0+3
    device const float4 * gp = (device const float4 *) (gate + (ulong) gid.y * W + (ulong) d0 * HC);
    const float4 g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3];
    const float4 gs[4] = {
        float4(g0.x, g1.x, g2.x, g3.x),
        float4(g0.y, g1.y, g2.y, g3.y),
        float4(g0.z, g1.z, g2.z, g3.z),
        float4(g0.w, g1.w, g2.w, g3.w),
    };
    float4 acc = 0;
    for (uint s = 0; s < HC; ++s) {
        const ulong o = ((ulong) gid.y * HC + s) * D + d0;
        const float4 x = ld4(res + o) * ld4(gamma + s * D + d0) * invb[gid.y * HC + s];
        acc += x / (1.0f + exp(-gs[s]));
    }
    acc *= 1.0f / HC;
    ((device half4 *) (outH + (ulong) gid.y * a.ldo))[gid.x] = half4(acc);
    st4(outF + (ulong) gid.y * D + d0, acc);
}

// Fast FP16 variant: reads pre-normalized bXn (half) and FP16 gate (half), halving mixer DRAM bandwidth
kernel void k_hc_mix_h(constant HcMixArgs & a, device const half * xn, device const half * gate,
                       device half * outH, device float * outF,
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D / 4 || gid.y >= a.N) return;
    const uint d0 = gid.x * 4;
    device const half4 * gp = (device const half4 *) (gate + (ulong) gid.y * W + (ulong) d0 * HC);
    const float4 g0 = float4(gp[0]), g1 = float4(gp[1]), g2 = float4(gp[2]), g3 = float4(gp[3]);
    const float4 gs[4] = {
        float4(g0.x, g1.x, g2.x, g3.x),
        float4(g0.y, g1.y, g2.y, g3.y),
        float4(g0.z, g1.z, g2.z, g3.z),
        float4(g0.w, g1.w, g2.w, g3.w),
    };
    float4 acc = 0;
    for (uint s = 0; s < HC; ++s) {
        const float4 x = float4(((device const half4 *) (xn + ((ulong) gid.y * HC + s) * D))[gid.x]);
        acc += x / (1.0f + exp(-gs[s]));
    }
    acc *= 1.0f / HC;
    ((device half4 *) (outH + (ulong) gid.y * a.ldo))[gid.x] = half4(acc);
    st4(outF + (ulong) gid.y * D + d0, acc);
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

// Fused k_gdn_post + k_had_quant_h_4096 (1 TG of 256 threads = 8 SG per token, 4 heads per SG).
// Eliminates bOh write+read (2.0 GB/chunk across 30 GDN layers) and is bit-identical to k_gdn_post + k_had_quant_h_4096.
kernel void k_gdn_post_i8(constant GPostArgs & a, device const float * O, device const float * P, device const float * w,
                          device int8_t * dstQ, device float * dstS,
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[32 * 32];
    threadgroup float smx[8];
    const uint n = tg.x;
    const float4 wv = ld4(w + uint(lane) * 4u);
    float4 vals[4];
    #pragma unroll
    for (uint k = 0; k < 4u; ++k) {
        const uint h = uint(sg) + k * 8u;
        const uint c = h * DS + uint(lane) * 4u;
        const float4 o = ld4(O + (ulong) n * GV + c);
        const float inv = 1.0f / sqrt(simd_sum(dot(o, o)) / DS + a.eps);
        const float4 z = ld4(P + (ulong) n * a.ldp + a.zcol + c);
        vals[k] = float4(half4(o * inv * wv / (1.0f + exp(-z))));
    }
    had2_quant<32, 8>(vals, sg, lane, smem, smx, dstQ + (ulong) n * GV, dstS + n);
}

// ------------------------------------------------------------------------------------------------
// attention (prompt processing):
//   * k_attn_mpp: Metal 4.1 MPP flash attention (AQ=32, AC=64, DH=256, 8 SG) for the dense prefix [0, nDense)
//   * k_attn_sel: block-of-4 batched sparse attention for tokens [nDense, N) selecting TOPP blocks
// ------------------------------------------------------------------------------------------------
#define AQ 32
#define AC 64
#define ANSG 8
#define ANQ (AQ / ANSG)

struct ASelArgs { uint N; uint pos0; uint ldp; uint nDense; uint ldo; uint pad0; uint pad1; uint pad2; };

kernel void k_attn_mpp(constant ASelArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                       device const float * P, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[AQ * AC];
    threadgroup half sp[AQ * AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint q0 = tg.x * AQ, h = tg.y, hk = h / GQA;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = min((uint) AQ, a.nDense - q0);
    const uint pFirst = a.pos0 + q0, pLast = pFirst + nq - 1;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * a.N + q0) * (GQA * DH) + (h % GQA) * DH,
                     dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, GQA * DH}));
    auto ts = tensor(ss, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] = 0.0f;
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int it = 0;
    for (uint kb = 0; kb <= pLast; kb += AC) {
        ++it;
        {
            auto tk = tensor((device half *) Kc + (ulong) kb * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            const uint p = pFirst + j;
            float s[AC / SW];
            bool ok[AC / SW];
            float m = M[jj];
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const uint c = ii * SW + tiisg;
                const uint kp = kb + c;
                ok[ii] = j < nq && kp <= p;
                s[ii] = ok[ii] ? ss[j * AC + c] : -FLT_MAX / 2;
                if (ok[ii]) m = max(m, s[ii]);
            }
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            float sum = 0;
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const half pr = ok[ii] ? half(exp(s[ii] - M[jj])) : half(0);
                sp[j * AC + ii * SW + tiisg] = pr;
                sum += float(pr);
            }
            S[jj] = S[jj] * ms + simd_sum(sum);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        {
            auto tv = tensor((device half *) Vc + (ulong) kb * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0 && j < nq) sr[j] = 1.0f / S[jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) {
                const float g = P[(ulong) (q0 + j) * a.ldp + h * 2 * DH + DH + idx[0]];
                Out[(ulong) (q0 + j) * a.ldo + h * DH + idx[0]] = half(co[i] * sr[j] / (1.0f + exp(-g)));
            }
        }
    }
}

// Sparse attention for tokens n = a.nDense + tg.y (grid: NKV x (N - nDense)); MPP 8x32 tiled over selected blocks.
kernel void k_attn_sel(constant ASelArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                       device const float * P, device const int * selp, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort sgitg [[simdgroup_index_in_threadgroup]],
                       ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup half skv[32 * DH];
    threadgroup float ss[GQA * 32];
    threadgroup half sp[GQA * 32];
    threadgroup float sr[GQA];
    threadgroup int sf[1];

    const uint hk = tg.x, n = a.nDense + tg.y;
    const uint r = a.pos0 + n;
    const uint nt = (r + 1) % KP;
    device const int * sel = selp + (ulong) tg.y * TOPP;

    float M[2] = {-FLT_MAX / 2, -FLT_MAX / 2};
    float S[2] = {0.0f, 0.0f};

    auto tq = tensor((device half *) QG + ((ulong) hk * a.N + n) * (GQA * DH), extents<int32_t, DH, GQA>(), array<int, 2>({1, DH}));
    auto tkv = tensor(skv, extents<int32_t, DH, 32>(), array<int, 2>({1, DH}));
    auto ts = tensor(ss, extents<int32_t, 32, GQA>(), array<int, 2>({1, 32}));
    auto tp = tensor(sp, extents<int32_t, 32, GQA>(), array<int, 2>({1, 32}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(GQA, 32, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(GQA, DH, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm_pv;

    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tkv), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] = 0.0f;
    if (sgitg == 0 && tiisg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int it = 0;
    for (uint b0 = 0; b0 < TOPP; b0 += 8) {
        ++it;
        for (uint row = sgitg; row < 32; row += 4) {
            const uint cell = (uint) sel[b0 + (row >> 2)] * KP + (row & 3u);
            device const half4 * src = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH);
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            dst[tiisg] = src[tiisg];
            dst[tiisg + 32] = src[tiisg + 32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_qk.run(tq, tkv, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < 2; ++jj) {
            const uint g = jj * 4 + sgitg;
            const float s = ss[g * 32 + tiisg];
            const float m = simd_max(max(M[jj], s));
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            const half pr = half(exp(s - M[jj]));
            sp[g * 32 + tiisg] = pr;
            S[jj] = S[jj] * ms + simd_sum(float(pr));
            if (tiisg == 0) sr[g] = ms;
        }
        for (uint row = sgitg; row < 32; row += 4) {
            const uint cell = (uint) sel[b0 + (row >> 2)] * KP + (row & 3u);
            device const half4 * src = (device const half4 *) (Vc + (ulong) cell * DKV + hk * DH);
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            dst[tiisg] = src[tiisg];
            dst[tiisg + 32] = src[tiisg + 32];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        mm_pv.run(tp, tkv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nt > 0) {
        ++it;
        for (uint row = sgitg; row < 32; row += 4) {
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            if (row < nt) {
                const uint cell = r - nt + 1 + row;
                device const half4 * src = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH);
                dst[tiisg] = src[tiisg];
                dst[tiisg + 32] = src[tiisg + 32];
            } else {
                dst[tiisg] = half4(0);
                dst[tiisg + 32] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_qk.run(tq, tkv, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < 2; ++jj) {
            const uint g = jj * 4 + sgitg;
            const bool ok = tiisg < nt;
            const float s = ok ? ss[g * 32 + tiisg] : -FLT_MAX / 2;
            const float m = simd_max(ok ? max(M[jj], s) : M[jj]);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            const half pr = ok ? half(exp(s - M[jj])) : half(0);
            sp[g * 32 + tiisg] = pr;
            S[jj] = S[jj] * ms + simd_sum(float(pr));
            if (tiisg == 0) sr[g] = ms;
        }
        for (uint row = sgitg; row < 32; row += 4) {
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            if (row < nt) {
                const uint cell = r - nt + 1 + row;
                device const half4 * src = (device const half4 *) (Vc + (ulong) cell * DKV + hk * DH);
                dst[tiisg] = src[tiisg];
                dst[tiisg + 32] = src[tiisg + 32];
            } else {
                dst[tiisg] = half4(0);
                dst[tiisg + 32] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        mm_pv.run(tp, tkv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint jj = 0; jj < 2; ++jj) {
        const uint g = jj * 4 + sgitg;
        if (tiisg == 0) sr[g] = 1.0f / S[jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint g = idx[1], h = hk * GQA + g;
            const float gt = P[(ulong) n * a.ldp + h * 2 * DH + DH + idx[0]];
            Out[(ulong) n * a.ldo + h * DH + idx[0]] = half(co[i] * sr[g] / (1.0f + exp(-gt)));
        }
    }
}

// 32-row G=2 streaming sorted-merge sparse attention (16 query heads, 8 SG = 256 threads, 19.6 KB TG).
// Double-buffers the next 8-block merge into sBlk[nxt]/sMask[nxt] alongside the Vc load (0 extra barriers),
// cutting KV loads by ~1.56x, doubling M=16 tensor-core utilization, and preserving 100% ascending block order.
kernel void k_attn_sel_g2_32(constant ASelArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                             device const float * P, device const int * selp, device half * Out,
                             uint3 tg [[threadgroup_position_in_grid]], ushort sgitg [[simdgroup_index_in_threadgroup]],
                             ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup half skv[32 * DH];
    threadgroup float ss[16 * 32];
    threadgroup half sp[16 * 32];
    threadgroup float sr[16];
    threadgroup int sBlk[2][8];
    threadgroup uchar sMask[2][8];
    threadgroup uint sPos[2];
    threadgroup uint sCnt[2];
    threadgroup int sf[1];

    const uint hk = tg.x, g = tg.y;
    const uint t0 = g * 2u;
    const uint n0 = a.nDense + t0;
    const uint ng = min(2u, a.N - n0);
    const uint nq = ng * GQA;

    if (sgitg == 0 && tiisg == 0u) {
        sf[0] = 0;
        uint p0 = 0u, p1 = (ng > 1u) ? 0u : TOPP;
        uint cnt = 0u;
        for (; cnt < 8u; ++cnt) {
            const int b0 = (p0 < TOPP) ? selp[(ulong) t0 * TOPP + p0] : 0x7fffffff;
            const int b1 = (p1 < TOPP) ? selp[(ulong) (t0 + 1u) * TOPP + p1] : 0x7fffffff;
            const int best = min(b0, b1);
            if (best == 0x7fffffff) break;
            uchar mask = 0u;
            if (b0 == best) { mask |= 1u; ++p0; }
            if (b1 == best) { mask |= 2u; ++p1; }
            sBlk[0][cnt] = best;
            sMask[0][cnt] = mask;
        }
        sPos[0] = p0; sPos[1] = p1; sCnt[0] = cnt;
    }

    float M[2] = {-FLT_MAX / 2, -FLT_MAX / 2};
    float S[2] = {0.0f, 0.0f};

    auto tq = tensor((device half *) QG + ((ulong) hk * a.N + n0) * (GQA * DH), dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto tkv = tensor(skv, extents<int32_t, DH, 32>(), array<int, 2>({1, DH}));
    auto ts = tensor(ss, extents<int32_t, 32, 16>(), array<int, 2>({1, 32}));
    auto tp = tensor(sp, extents<int32_t, 32, 16>(), array<int, 2>({1, 32}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<8>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, DH, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm_pv;

    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tkv), float>();
    #pragma unroll
    for (ushort i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int it = 0;
    while (true) {
        const uint cur = (uint) it & 1u;
        const uint nxt = cur ^ 1u;
        const uint nb = sCnt[cur];
        if (nb == 0u) break;
        ++it;

        for (uint row = sgitg; row < 32u; row += 8u) {
            const uint bi = row >> 2;
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            if (bi < nb) {
                const uint cell = (uint) sBlk[cur][bi] * KP + (row & 3u);
                device const half4 * src = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH);
                dst[tiisg] = src[tiisg];
                dst[tiisg + 32] = src[tiisg + 32];
            } else {
                dst[tiisg] = half4(0);
                dst[tiisg + 32] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_qk.run(tq, tkv, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bi = tiisg >> 2;
        const uchar bmask = (bi < nb) ? sMask[cur][bi] : uchar(0);
        #pragma unroll
        for (uint jj = 0; jj < 2u; ++jj) {
            const uint qRow = jj * 8u + sgitg;
            if (qRow < nq) {
                const bool ok = ((bmask >> jj) & 1u) != 0u;
                const float s = ok ? ss[qRow * 32u + tiisg] : -FLT_MAX / 2;
                const float m = simd_max(ok ? max(M[jj], s) : M[jj]);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = exp(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0u) sf[0] = it;
                }
                const half pr = ok ? half(exp(s - M[jj])) : half(0);
                sp[qRow * 32u + tiisg] = pr;
                S[jj] = S[jj] * ms + simd_sum(float(pr));
                if (tiisg == 0u) sr[qRow] = ms;
            } else {
                sp[qRow * 32u + tiisg] = half(0);
                if (tiisg == 0u) sr[qRow] = 1.0f;
            }
        }
        for (uint row = sgitg; row < 32u; row += 8u) {
            const uint bi2 = row >> 2;
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            if (bi2 < nb) {
                const uint cell = (uint) sBlk[cur][bi2] * KP + (row & 3u);
                device const half4 * src = (device const half4 *) (Vc + (ulong) cell * DKV + hk * DH);
                dst[tiisg] = src[tiisg];
                dst[tiisg + 32] = src[tiisg + 32];
            } else {
                dst[tiisg] = half4(0);
                dst[tiisg + 32] = half4(0);
            }
        }
        // Prefetch next 8 merged blocks into nxt buffer before the existing Vc barrier (zero extra barriers)
        if (sgitg == 0 && tiisg == 0u) {
            uint cnt = 0u;
            uint p0 = sPos[0], p1 = sPos[1];
            for (; cnt < 8u; ++cnt) {
                const int b0 = (p0 < TOPP) ? selp[(ulong) t0 * TOPP + p0] : 0x7fffffff;
                const int b1 = (p1 < TOPP) ? selp[(ulong) (t0 + 1u) * TOPP + p1] : 0x7fffffff;
                const int best = min(b0, b1);
                if (best == 0x7fffffff) break;
                uchar mask = 0u;
                if (b0 == best) { mask |= 1u; ++p0; }
                if (b1 == best) { mask |= 2u; ++p1; }
                sBlk[nxt][cnt] = best;
                sMask[nxt][cnt] = mask;
            }
            sPos[0] = p0; sPos[1] = p1; sCnt[nxt] = cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            #pragma unroll
            for (ushort i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        mm_pv.run(tp, tkv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint rStart = (a.pos0 + n0) & ~(KP - 1u);
    const uint rEnd = a.pos0 + n0 + ng - 1u;
    const uint nTail = rEnd - rStart + 1u;
    {
        ++it;
        for (uint row = sgitg; row < 32u; row += 8u) {
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            if (row < nTail) {
                const uint cell = rStart + row;
                device const half4 * src = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH);
                dst[tiisg] = src[tiisg];
                dst[tiisg + 32] = src[tiisg + 32];
            } else {
                dst[tiisg] = half4(0);
                dst[tiisg + 32] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_qk.run(tq, tkv, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cell = rStart + tiisg;
        #pragma unroll
        for (uint jj = 0; jj < 2u; ++jj) {
            const uint qRow = jj * 8u + sgitg;
            if (qRow < nq) {
                const uint rk = a.pos0 + n0 + jj;
                const uint nt = (rk + 1u) % KP;
                const uint tStart = ((rk + 1u) / KP) * KP;
                const bool ok = (nt > 0u) && (tiisg < nTail) && (cell >= tStart) && (cell <= rk);
                const float s = ok ? ss[qRow * 32u + tiisg] : -FLT_MAX / 2;
                const float m = simd_max(ok ? max(M[jj], s) : M[jj]);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = exp(M[jj] - m);
                    M[jj] = m;
                    if (tiisg == 0u) sf[0] = it;
                }
                const half pr = ok ? half(exp(s - M[jj])) : half(0);
                sp[qRow * 32u + tiisg] = pr;
                S[jj] = S[jj] * ms + simd_sum(float(pr));
                if (tiisg == 0u) sr[qRow] = ms;
            } else {
                sp[qRow * 32u + tiisg] = half(0);
                if (tiisg == 0u) sr[qRow] = 1.0f;
            }
        }
        for (uint row = sgitg; row < 32u; row += 8u) {
            threadgroup half4 * dst = (threadgroup half4 *) (skv + row * DH);
            if (row < nTail) {
                const uint cell = rStart + row;
                device const half4 * src = (device const half4 *) (Vc + (ulong) cell * DKV + hk * DH);
                dst[tiisg] = src[tiisg];
                dst[tiisg + 32] = src[tiisg + 32];
            } else {
                dst[tiisg] = half4(0);
                dst[tiisg + 32] = half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            #pragma unroll
            for (ushort i = 0; i < co.get_capacity(); ++i)
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
        mm_pv.run(tp, tkv, co);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint jj = 0; jj < 2u; ++jj) {
        const uint qRow = jj * 8u + sgitg;
        if (tiisg == 0u && qRow < nq) sr[qRow] = 1.0f / S[jj];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint qRow = idx[1];
            if (qRow < nq) {
                const uint n = n0 + (qRow >> 3);
                const uint h = hk * GQA + (qRow & 7u);
                const float gt = P[(ulong) n * a.ldp + h * 2 * DH + DH + idx[0]];
                Out[(ulong) n * a.ldo + h * DH + idx[0]] = half(co[i] * sr[qRow] / (1.0f + exp(-gt)));
            }
        }
    }
}

// ---- indexer.  PI row = [q (IH heads x ID) | k (ID)].  Queries: rmsnorm * w, rotary embedding on the first
// 64 dims (pairs i, i + 32).  The raw key goes to the cache as it is.  One SIMD group per (unit, token).
struct IdxArgs { uint N; uint pos0; uint ldp; float eps; };

kernel void k_idx_prep(constant IdxArgs & a, device const float * PI, device const float * qn, device const float * rope,
                       device half * QI, device float * kraw,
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
    device half * o = QI + ((ulong) n * IH + u) * ID;
    for (uint m = 0; m < ID / SW; ++m) o[tis + SW * m] = half(x[m]);
}

// pooled key of blocks b0..: mean of the block's raw keys, rmsnorm * w, rotary embedding at the block's first position
struct PoolArgs { uint b0; uint nb; float eps; uint pad; };

kernel void k_idx_pool(constant PoolArgs & a, device const float * kraw, device const float * kn, device const float * rope,
                       device half * pooled, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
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
    device half * o = pooled + (ulong) b * ID;
    for (uint m = 0; m < ID / SW; ++m) o[tis + SW * m] = half(x[m]);
}

// score[n][b] = sum over indexer heads of relu(<q, pooled key>) * scale, for tokens n0.. and blocks 0..nPool-1
struct ScoreArgs { uint n0; uint nTok; uint nPool; uint ldS; float scale; uint pad0; uint pad1; uint pad2; };

// Decode / small-batch indexer scoring: 1 SIMD group per block (100% coalesced FP16 loads, reuses k across all nTok)
kernel void k_idx_score_dec(constant ScoreArgs & a, device const half * QI, device const half * pooled, device float * S,
                            uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint b = tg.x;
    const float4 k = float4(((device const half4 *) (pooled + (ulong) b * ID))[tis]);
    for (uint t = 0; t < a.nTok; ++t) {
        device const half4 * q = (device const half4 *) (QI + (ulong) (a.n0 + t) * IH * ID);
        float sc = 0.0f;
        for (uint h = 0; h < IH; ++h) {
            const float d = simd_sum(dot(float4(q[h * SW + tis]), k));
            sc += max(d, 0.0f);
        }
        if (tis == 0) S[(ulong) t * a.ldS + b] = sc * a.scale;
    }
}

// Batch indexer scoring: MPP 64x64 FP16 matmul over the IH=4 heads, accumulating relu(Q_h @ K^T) in registers
kernel void k_idx_score_mpp(constant ScoreArgs & a, device const half * QI, device const half * pooled, device float * S,
                            uint3 tg [[threadgroup_position_in_grid]]) {
    const int b0 = tg.x * 64, t0 = tg.y * 64;
    const int tb = min(64, (int) a.nPool - b0), tn = min(64, (int) a.nTok - t0);
    auto tK = tensor((device half *) pooled + (ulong) b0 * ID, dextents<int32_t, 2>(ID, tb), array<int, 2>({1, ID}));
    auto tQ0 = tensor((device half *) QI + (ulong) (a.n0 + t0) * IH * ID, dextents<int32_t, 2>(ID, tn), array<int, 2>({1, IH * ID}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 64, ID, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto acc = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint h = 0; h < IH; ++h) {
        auto tQ = tensor((device half *) QI + ((ulong) (a.n0 + t0) * IH + h) * ID, dextents<int32_t, 2>(ID, tn), array<int, 2>({1, IH * ID}));
        auto cT = mm.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        mm.run(tQ, tK, cT);
        for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] += max(cT[i], 0.0f);
    }
    for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] *= a.scale;
    auto tD = tensor(S + (ulong) t0 * a.ldS + b0, dextents<int32_t, 2>(tb, tn), array<int, 2>({1, (int) a.ldS}));
    acc.store(tD);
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

// Batched FP16 decode router: reads each weight row once for all FC_B tokens (8x less bandwidth at N=4 vs F32 per-token).
// One SIMD group per row ((NE + 1) TGs total).
kernel void k_router_dec(constant RouterArgs & a, device const half * x, device const half * w, device float * out,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    device const half4 * wr = (device const half4 *) (w + (ulong) tg.x * D);
    float acc[BMAX];
    for (uint b = 0; b < FC_B; ++b) acc[b] = 0.0f;
    for (uint i = tis; i < D / 4; i += SW) {
        const float4 wv = float4(wr[i]);
        for (uint b = 0; b < FC_B; ++b) {
            device const half4 * xr = (device const half4 *) (x + (ulong) b * D);
            acc[b] += dot(float4(xr[i]), wv);
        }
    }
    for (uint b = 0; b < FC_B; ++b) {
        const float s = simd_sum(acc[b]);
        if (tis == 0) out[(ulong) b * a.rows + tg.x] = s;
    }
}

// ---- GPU prefill routing (eliminates 40x/batch GPU->CPU sync stalls) ----
struct PrefillRouteArgs { uint N; uint step; uint gx0; uint gx1; uint gx2; uint gx3; uint pad0; uint pad1; };

kernel void k_zero_u32(constant PrefillRouteArgs & a, device uint * buf, uint gid [[thread_position_in_grid]]) {
    if (gid < NE) buf[gid] = 0u;
}

// One SIMD group (32 threads) per token: finds exact top-NU of NE router logits (lowest index breaks ties),
// writes softmax weights to wg, expert ids to exP, and increments per-expert counts in exCnt.
kernel void k_prefill_route(constant PrefillRouteArgs & a, device const float * RL, device float * wg,
                            device int * exP, device atomic_uint * exCnt,
                            uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint n = tg.x;
    device const float * l = RL + (ulong) n * (NE + 1);
    float vals[NE / SW];
    uint ids[NE / SW];
    #pragma unroll
    for (uint i = 0; i < NE / SW; ++i) {
        const uint e = i * SW + lane;
        vals[i] = l[e];
        ids[i] = e;
    }
    float topV[NU];
    uint topI[NU];
    for (uint k = 0; k < NU; ++k) {
        float lv = -INFINITY;
        uint li = 0xffffffffu;
        #pragma unroll
        for (uint i = 0; i < NE / SW; ++i) {
            if (vals[i] > lv || (vals[i] == lv && ids[i] < li)) { lv = vals[i]; li = ids[i]; }
        }
        const float mv = simd_max(lv);
        const uint mi = simd_min(lv == mv ? li : 0xffffffffu);
        topV[k] = mv;
        topI[k] = min(mi, (uint) NE - 1u);     // (only NaN logits leave no maximum: stay inside the buffers)
        #pragma unroll
        for (uint i = 0; i < NE / SW; ++i) {
            if (ids[i] == mi) vals[i] = -INFINITY;
        }
    }
    if (lane == 0) {
        const float mx = topV[0];
        float p[NU], sum = 0.0f;
        for (uint k = 0; k < NU; ++k) { p[k] = exp(topV[k] - mx); sum += p[k]; }
        const float inv = 1.0f / sum;
        for (uint k = 0; k < NU; ++k) {
            wg[(ulong) n * (NU + 4) + k] = p[k] * inv;
            exP[(ulong) n * NU + k] = (int) topI[k];
            atomic_fetch_add_explicit(&exCnt[topI[k]], 1u, memory_order_relaxed);
        }
        wg[(ulong) n * (NU + 4) + NU] = 1.0f / (1.0f + exp(-l[NE]));
    }
}

// One 256-thread TG (one thread per expert): parallel prefix sums for expert offsets and tile list + indirect dispatch args.
kernel void k_prefill_tiles(constant PrefillRouteArgs & a, device const uint * exCnt, device uint * exOff,
                            device int * tiles, device uint * indir,
                            ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sgC[8], sgT[8], sgCOff[8], sgTOff[8];
    const uint c = exCnt[ti];
    const uint nt = (c + a.step - 1u) / a.step;
    const uint cIn = simd_prefix_exclusive_sum(c);
    const uint tIn = simd_prefix_exclusive_sum(nt);
    const uint cSum = simd_sum(c);
    const uint tSum = simd_sum(nt);
    if (lane == 0) { sgC[sg] = cSum; sgT[sg] = tSum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 8) {
        sgCOff[lane] = simd_prefix_exclusive_sum(sgC[lane]);
        sgTOff[lane] = simd_prefix_exclusive_sum(sgT[lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint start = sgCOff[sg] + cIn;
    const uint t0 = sgTOff[sg] + tIn;
    exOff[ti] = start;
    for (uint k = 0; k < nt; ++k) {
        const uint o = k * a.step;
        const uint idx = (t0 + k) * 4u;
        tiles[idx + 0u] = (int) ti;
        tiles[idx + 1u] = (int) (start + o);
        tiles[idx + 2u] = (int) min(a.step, c - o);
        tiles[idx + 3u] = 0;
    }
    if (ti == NE - 1u) {
        const uint totalTiles = t0 + nt;
        indir[0] = a.gx0; indir[1] = totalTiles; indir[2] = 1u; indir[3] = 0u;
        indir[4] = a.gx1; indir[5] = totalTiles; indir[6] = 1u; indir[7] = 0u;
        indir[8] = a.gx2; indir[9] = totalTiles; indir[10] = 1u; indir[11] = 0u;
        indir[12] = a.gx3; indir[13] = totalTiles; indir[14] = 1u; indir[15] = 0u;
    }
}

// Scatters each (token, k) slot into its expert's contiguous range in bIdx and records reverse mapping in bSlot.
kernel void k_prefill_scatter(constant PrefillRouteArgs & a, device const int * exP, device atomic_uint * exOff,
                              device int * idx, device int * slot, uint2 gid [[thread_position_in_grid]]) {
    const uint k = gid.x, n = gid.y;
    if (k >= NU || n >= a.N) return;
    const uint e = (uint) exP[(ulong) n * NU + k];
    const uint s = atomic_fetch_add_explicit(&exOff[e], 1u, memory_order_relaxed);
    idx[s] = (int) n;
    slot[(ulong) n * NU + k] = (int) s;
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

kernel void k_gather_i8(constant GatherArgs & a, device const int * idx, device const int8_t * srcQ, device const float * srcS,
                        device int8_t * dstQ, device float * dstS, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.K / 8 || gid.y >= a.n) return;
    const int t = idx[gid.y];
    if (gid.x == 0) dstS[gid.y] = t >= 0 ? srcS[t] : 0.0f;
    ulong v = 0;
    if (t >= 0) v = ((device const ulong *) (srcQ + (ulong) t * a.K))[gid.x];
    ((device ulong *) (dstQ + (ulong) gid.y * a.K))[gid.x] = v;
}

// GEMM over rows sorted by expert: tile t = (expert, first row, rows <= TILE), 64x128 (4 SG)
struct GemmEArgs { uint M; uint K; uint ldb; uint ldc; };

kernel void k_gemm_moe(constant GemmEArgs & a, device const half * Bp, device const half * Ap, device float * Cp,
                       device const int * tiles, uint3 tg [[threadgroup_position_in_grid]]) {
    const int e = tiles[tg.y * 4], n0 = tiles[tg.y * 4 + 1], tn = tiles[tg.y * 4 + 2];
    const int m0 = tg.x * 128;
    const int tm = min(128, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + ((ulong) e * a.M + m0) * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cT.store(tD);
}

// Per-expert INT8 GEMM (64x128 tile, 4 SG)
kernel void k_gemm_moe_i8(constant GemmEArgs & a, device int8_t * Bp, device const float * sx,
                          device int8_t * Ap, device const float * sw, device float * Cp,
                          device const int * tiles, uint3 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    const int e = tiles[tg.y * 4], n0 = tiles[tg.y * 4 + 1], tn = tiles[tg.y * 4 + 2];
    const int m0 = tg.x * 128;
    const int tm = min(128, (int) a.M - m0);
    if (tid < 128) tsw[tid] = ((int) tid < tm) ? sw[(ulong) e * a.M + m0 + tid] : 0.0f;
    if (tid < 64)  tsx[tid] = ((int) tid < tn) ? sx[n0 + tid] : 0.0f;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto tB = tensor(Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor(Ap + ((ulong) e * a.M + m0) * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cF = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        // clamped indices instead of a validity test per element, which is slower; elements outside the tile are not stored
        auto idx = cT.get_multidimensional_index(i);
        cF[i] = float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) 63)]);
    }
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cF.store(tD);
}

// Fused quantized MoE Gate + Up + SwiGLU GEMM (single 64x128x64 matmul, 4 SG = 128 threads, 16 KB TG staging).
// Stacks [64 Gate rows | 64 Up rows] into sW[128 x 64] so each K-step reads activation tBk once with only 2 barriers,
// then reuses the same 16 KB buffer for the fused SwiGLU epilogue (0 GiB persistent expert copies, no bHe/k_act).
kernel void k_gemm_moe_q_gu(constant GemmEArgs & a, device const half * Bp, device const uchar * EG, device const uchar * EU,
                            device half * Cp, device const int * tiles,
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sW[128 * 64];
    const int e = tiles[tg.y * 4], n0 = tiles[tg.y * 4 + 1], tn = tiles[tg.y * 4 + 2];
    const uint m0 = tg.x * 64u;
    const uint nb = a.K / 32u;
    const uint rowB = fmt_row_bytes(a.K);
    const ulong expOff = ((ulong) e * a.M + m0) * rowB;
    device const uchar * gBase = EG + expOff;
    device const uchar * uBase = EU + expOff;

    const uint rBase = tid >> 3;  // 0..15 (8 consecutive lanes per row = 32 contiguous packed bytes coalesced)
    const uint c8 = tid & 7u;     // 0..7
    const uint uOff = c8 >> 2;    // 0..1
    const uint c = c8 & 3u;       // 0..3

    auto tB0 = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.ldb}));
    auto tW = tensor(sW, extents<int32_t, 64, 128>(), array<int, 2>({1, 64}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cGU = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), float>();
    #pragma unroll
    for (ushort i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += 64u) {
        auto tBk = tensor((device half *) Bp + (ulong) n0 * a.ldb + k0, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.ldb}));
        const uint uIdx = (k0 >> 5) + uOff;
        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            const uint r = rBase + rr * 16u;
            unit_w_tg_h_c8(gBase + (ulong) r * rowB, nb, uIdx, c, (threadgroup half4 *) (sW + r * 64u + uOff * 32u));
            unit_w_tg_h_c8(uBase + (ulong) r * rowB, nb, uIdx, c, (threadgroup half4 *) (sW + (r + 64u) * 64u + uOff * 32u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tBk, tW, cGU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse sW as [64 tokens x 128 cols] half staging for fused silu(gate) * up epilogue
    auto cH = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), half>();
    #pragma unroll
    for (ushort i = 0; i < cGU.get_capacity(); ++i)
        if (cGU.is_valid_element(i)) cH[i] = half(clamp(cGU[i], -65000.0f, 65000.0f));
    auto tOut = tensor(sW, dextents<int32_t, 2>(128, tn), array<int, 2>({1, 128}));
    cH.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col4 = tid & 15u;  // 16 half4s = 64 cols
    for (uint row = tid >> 4; row < (uint) tn; row += 8u) {
        const float4 g = float4(((threadgroup half4 *) (sW + row * 128u))[col4]);
        const float4 up = float4(((threadgroup half4 *) (sW + row * 128u + 64u))[col4]);
        ((device half4 *) (Cp + (ulong) (n0 + row) * a.ldc + m0))[col4] = half4(clamp(silu4(g) * up, -65000.0f, 65000.0f));
    }
}

// Fused quantized MoE Down GEMM (64x128x64 tile, 4 SG = 128 threads, 16 KB TG staging -> half bYe).
// Reads packed EDN directly from DRAM and dequantizes on the fly into threadgroup half -> MPP Tensor Cores.
kernel void k_gemm_moe_q_dn(constant GemmEArgs & a, device const half * Bp, device const uchar * EDN,
                            device half * Cp, device const int * tiles,
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sW[128 * 64];
    const int e = tiles[tg.y * 4], n0 = tiles[tg.y * 4 + 1], tn = tiles[tg.y * 4 + 2];
    const uint m0 = tg.x * 128u;
    const uint nb = a.K / 32u;
    const uint rowB = fmt_row_bytes(a.K);
    device const uchar * dBase = EDN + ((ulong) e * a.M + m0) * rowB;

    const uint rBase = tid >> 3;  // 0..15 (8 consecutive lanes per row = coalesced 32B loads)
    const uint c8 = tid & 7u;     // 0..7
    const uint uOff = c8 >> 2;    // 0..1
    const uint c = c8 & 3u;       // 0..3

    auto tB0 = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.ldb}));
    auto tW = tensor(sW, extents<int32_t, 64, 128>(), array<int, 2>({1, 64}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += 64u) {
        auto tBk = tensor((device half *) Bp + (ulong) n0 * a.ldb + k0, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.ldb}));
        const uint uIdx = (k0 >> 5) + uOff;
        #pragma unroll
        for (uint rr = 0; rr < 8u; ++rr) {
            const uint r = rBase + rr * 16u;
            unit_w_tg_h_c8(dBase + (ulong) r * rowB, nb, uIdx, c, (threadgroup half4 *) (sW + r * 64u + uOff * 32u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tBk, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cH = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), half>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cH[i] = half(clamp(cT[i], -65000.0f, 65000.0f));
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(128, tn), array<int, 2>({1, (int) a.ldc}));
    cH.store(tD);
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

// Fused SwiGLU + 2-pass Hadamard-INT8 quantization for FE = 512 (128 threads = 4 SG per row)
kernel void k_act_i8(constant ActArgs & a, device const float * H, device int8_t * dstQ, device float * dstS,
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 smem[4 * 32];
    threadgroup float smx[4];
    const uint r = tg.x;
    const uint idx = uint(sg) * 32u + uint(lane);
    device const float4 * hg = (device const float4 *) (H + (ulong) r * 2 * FE);
    device const float4 * hu = (device const float4 *) (H + (ulong) r * 2 * FE + FE);
    float4 vals[1];
    vals[0] = clamp(silu4(hg[idx]) * hu[idx], -65000.0f, 65000.0f);      // as k_act: the rotation passes through halves
    had2_quant<4, 4>(vals, sg, lane, smem, smx, dstQ + (ulong) r * FE, dstS + r);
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

// Half-precision bYe merge (halves DRAM traffic for fused quantized MoE path)
kernel void k_moe_merge_h(constant MergeArgs & a, device const half * Y, device const float * Ysh, device const int * slot,
                          device const float * wg, device float * out, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D / 4 || gid.y >= a.N) return;
    device const float * w = wg + (ulong) gid.y * (NU + 4);
    float4 acc = ld4(Ysh + (ulong) gid.y * D + gid.x * 4) * w[NU];
    for (uint k = 0; k < NU; ++k)
        acc += float4(((device const half4 *) (Y + (ulong) slot[gid.y * NU + k] * D))[gid.x]) * w[k];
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
    if (FC_B > 1 && MV_HALF) {
        half4 wh[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) wh[i] = half4(w[i]);
        uint b = 0;
        for (; b + 4 <= FC_B; b += 4) {
            float4 vs = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                device const half4 * xv = (device const half4 *) (x + (ulong) (b + k) * a.ldx) + ti * 8;
                const half4 t0 = wh[0] * xv[0] + wh[1] * xv[1], t1 = wh[2] * xv[2] + wh[3] * xv[3];
                const half4 t2 = wh[4] * xv[4] + wh[5] * xv[5], t3 = wh[6] * xv[6] + wh[7] * xv[7];
                const float4 t = float4((t0 + t1) + (t2 + t3));
                vs[k] = t.x + t.y + t.z + t.w;
            }
            vs = simd_sum(vs);
            if (lane == 0) {
                part[b + 0][sg] = vs.x;
                part[b + 1][sg] = vs.y;
                part[b + 2][sg] = vs.z;
                part[b + 3][sg] = vs.w;
            }
        }
        for (; b < FC_B; ++b) {
            device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + ti * 8;
            const half4 t0 = wh[0] * xv[0] + wh[1] * xv[1], t1 = wh[2] * xv[2] + wh[3] * xv[3];
            const half4 t2 = wh[4] * xv[4] + wh[5] * xv[5], t3 = wh[6] * xv[6] + wh[7] * xv[7];
            const float4 t = float4((t0 + t1) + (t2 + t3));
            const float v = simd_sum(t.x + t.y + t.z + t.w);
            if (lane == 0) part[b][sg] = v;
        }
    } else {
        uint b = 0;
        for (; b + 4 <= FC_B; b += 4) {
            float4 vs = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 4; ++k) {
                device const half4 * xv = (device const half4 *) (x + (ulong) (b + k) * a.ldx) + ti * 8;
                float4 t = 0;
                #pragma unroll
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                vs[k] = t.x + t.y + t.z + t.w;
            }
            vs = simd_sum(vs);
            if (lane == 0) {
                part[b + 0][sg] = vs.x;
                part[b + 1][sg] = vs.y;
                part[b + 2][sg] = vs.z;
                part[b + 3][sg] = vs.w;
            }
        }
        for (; b < FC_B; ++b) {
            device const half4 * xv = (device const half4 *) (x + (ulong) b * a.ldx) + ti * 8;
            float4 t = 0;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
            const float v = simd_sum(t.x + t.y + t.z + t.w);
            if (lane == 0) part[b][sg] = v;
        }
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

// stream mixer, first half (see k_hc_norm): 256 threads (8 SG, 2 x float4/thread) per (stream, token)
kernel void d_hc_norm(constant HcNormArgs & a, device float * res, device const float * add, device const float * inj,
                      device const float * gamma, device half * out, device float * invb,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint s = tg.x, n = tg.y;
    device float4 * c = (device float4 *) (res + ((ulong) n * HC + s) * D);
    float4 v0, v1;
    float ss;
    const uint i0 = ti, i1 = 256u + ti;
    if (a.hasAdd) {
        const float wg = 2.0f / (1.0f + exp(-inj[(ulong) n * a.ldi + a.injCol + s] * (1.0f / HC)));
        device const float4 * ad = (device const float4 *) (add + (ulong) n * D);
        v0 = c[i0] + ad[i0] * wg;
        v1 = c[i1] + ad[i1] * wg;
        c[i0] = v0;
        c[i1] = v1;
        ss = dot(v0, v0) + dot(v1, v1);
    } else {
        v0 = c[i0];
        v1 = c[i1];
        ss = dot(v0, v0) + dot(v1, v1);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1]) + (part[2] + part[3]) + (part[4] + part[5]) + (part[6] + part[7]);
    const float inv = 1.0f / sqrt(tot / D + a.eps);
    device const float4 * g = (device const float4 *) (gamma + s * D);
    device half4 * o = (device half4 *) (out + ((ulong) n * HC + s) * D);
    o[i0] = half4(v0 * inv * g[i0]);
    o[i1] = half4(v1 * inv * g[i1]);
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

// stream mixer, second half: UP rows are interleaved [D][HC] so all 4 stream rows of element d sit contiguously.
// Processes 4 consecutive output elements per SIMD group (4x fewer TGs across 82 mixers, keeps lo in registers for B=1).
struct DMixArgs { uint ldlo; uint ldo; uint pad0; uint pad1; };

kernel void d_hc_mix(constant DMixArgs & a, device const uchar * Wt, device const half * lo, device const half * xn,
                     device half * outH, device float * outF,
                     uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    // lane = stream * 8 + unit: every thread decodes one unit (32 weights) of one contiguous stream row (d * HC + s)
    const uint s = lane >> 3, u = lane & 7, d0 = tg.x * 4u;
    const uint nb = LR / 32, rowB = fmt_row_bytes(LR);
    if (FC_B == 1) {
        device const half4 * xvp = (device const half4 *) lo + u * 8;
        float4 xv[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) xv[i] = float4(xvp[i]);
        for (uint k = 0; k < 4u; ++k) {
            const uint d = d0 + k;
            float4 w[8];
            unit_w(Wt + (ulong) (d * HC + s) * rowB, nb, u, w);
            float4 t = 0;
            for (uint i = 0; i < 8; ++i) t += w[i] * xv[i];
            float g = t.x + t.y + t.z + t.w;
            g += simd_shuffle_xor(g, (ushort) 1);
            g += simd_shuffle_xor(g, (ushort) 2);
            g += simd_shuffle_xor(g, (ushort) 4);
            float v = float(xn[s * D + d]) / (1.0f + exp(-g));
            v += simd_shuffle_xor(v, (ushort) 8);
            v += simd_shuffle_xor(v, (ushort) 16);
            if (lane == 0) {
                v *= 1.0f / HC;
                outH[d] = half(v);
                outF[d] = v;
            }
        }
        return;
    }
    for (uint k = 0; k < 4u; ++k) {
        const uint d = d0 + k;
        float4 w[8];
        unit_w(Wt + (ulong) (d * HC + s) * rowB, nb, u, w);
        if (MV_HALF) {
            half4 wh[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) wh[i] = half4(w[i]);
            for (uint b = 0; b < FC_B; ++b) {
                device const half4 * xv = (device const half4 *) (lo + (ulong) b * a.ldlo) + u * 8;
                const half4 t0 = wh[0] * xv[0] + wh[1] * xv[1], t1 = wh[2] * xv[2] + wh[3] * xv[3];
                const half4 t2 = wh[4] * xv[4] + wh[5] * xv[5], t3 = wh[6] * xv[6] + wh[7] * xv[7];
                const float4 t = float4((t0 + t1) + (t2 + t3));
                float g = t.x + t.y + t.z + t.w;
                g += simd_shuffle_xor(g, (ushort) 1);
                g += simd_shuffle_xor(g, (ushort) 2);
                g += simd_shuffle_xor(g, (ushort) 4);
                float v = float(xn[(b * HC + s) * D + d]) / (1.0f + exp(-g));
                v += simd_shuffle_xor(v, (ushort) 8);
                v += simd_shuffle_xor(v, (ushort) 16);
                if (lane == 0) {
                    v *= 1.0f / HC;
                    outH[b * a.ldo + d] = half(v);
                    outF[b * D + d] = v;
                }
            }
        } else {
            for (uint b = 0; b < FC_B; ++b) {
                device const half4 * xv = (device const half4 *) (lo + (ulong) b * a.ldlo) + u * 8;
                float4 t = 0;
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                float g = t.x + t.y + t.z + t.w;
                g += simd_shuffle_xor(g, (ushort) 1);
                g += simd_shuffle_xor(g, (ushort) 2);
                g += simd_shuffle_xor(g, (ushort) 4);
                float v = float(xn[(b * HC + s) * D + d]) / (1.0f + exp(-g));
                v += simd_shuffle_xor(v, (ushort) 8);
                v += simd_shuffle_xor(v, (ushort) 16);
                if (lane == 0) {
                    v *= 1.0f / HC;
                    outH[b * a.ldo + d] = half(v);
                    outF[b * D + d] = v;
                }
            }
        }
    }
}

// GPU argmax + softmax probability of the argmax for MTP draft head (eliminates CPU vDSP/vvexpf pass)
struct ArgProbArgs { uint vocab; uint nch; uint pad0; uint pad1; };

kernel void k_argmax_prob_part(constant ArgProbArgs & a, device const float * x, device float * part,
                               uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint c0 = tg.x * 1024u;
    float m = -1e30f;
    uint am = 0xffffffffu;
    float v[32];
    for (uint k = 0; k < 32; ++k) {
        const uint i = c0 + k * SW + tis;
        const float val = i < a.vocab ? x[i] : -1e30f;
        v[k] = val;
        if (val > m) { m = val; am = i; }
    }
    const float M = simd_max(m);
    const uint AM = simd_min(m == M ? am : 0xffffffffu);
    float s = 0;
    for (uint k = 0; k < 32; ++k) {
        if (c0 + k * SW + tis < a.vocab) s += exp(v[k] - M);
    }
    s = simd_sum(s);
    if (tis == 0) {
        device float * o = part + tg.x * 4u;
        o[0] = M; o[1] = s; ((device uint *) o)[2] = AM;
    }
}

kernel void k_argmax_prob_fin(constant ArgProbArgs & a, device const float * part, device uint * outTok, device float * outProb,
                              ushort tis [[thread_index_in_threadgroup]]) {
    float m = -1e30f;
    uint am = 0xffffffffu;
    for (uint c = tis; c < a.nch; c += SW) {
        const float val = part[c * 4u];
        const uint id = ((device const uint *) part)[c * 4u + 2u];
        if (val > m || (val == m && id < am)) { m = val; am = id; }
    }
    const float M = simd_max(m);
    const uint AM = simd_min(m == M ? am : 0xffffffffu);
    float s = 0;
    for (uint c = tis; c < a.nch; c += SW) s += part[c * 4u + 1u] * exp(part[c * 4u] - M);
    s = simd_sum(s);
    if (tis == 0) { outTok[0] = AM; outProb[0] = 1.0f / s; }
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

// block selection for a batch: the TOPP best of a token's visible blocks (ties: lower index first), listed by
// index.  One threadgroup of 256 threads per token: a radix select finds the TOPP-th largest score, then every
// thread lists its share of the blocks that reach it.  Scores are >= 0, so their bit patterns sort like the values.
kernel void k_idx_topk(constant RankArgs & a, device const float * S, device int * selp,
                       uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint ngt[256], neq[256];
    threadgroup uint found[2];
    const uint nv = (a.pos0 + a.n0 + tg.x + 1) / KP;
    device const float * s = S + (ulong) tg.x * a.ldS;
    const uint c = (nv + 255) / 256, j0 = min(ti * c, nv), j1 = min(j0 + c, nv);
    uint prefix = 0, need = TOPP;
    for (int sh = 24; sh >= 0; sh -= 8) {
        atomic_store_explicit(&hist[ti], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = j0; j < j1; ++j) {
            const uint b = as_type<uint>(s[j] + 0.0f);           // -0 -> +0
            if (sh == 24 || (b >> (sh + 8)) == prefix) atomic_fetch_add_explicit(&hist[(b >> sh) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ti == 0) {
            uint left = need;
            int d = 255;
            for (; d > 0; --d) {
                const uint h = atomic_load_explicit(&hist[d], memory_order_relaxed);
                if (h >= left) break;
                left -= h;
            }
            found[0] = (prefix << 8) | (uint) d;
            found[1] = left;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0];
        need = found[1];
    }
    // selected: every block above the value `prefix`, and the first `need` of those equal to it
    uint gt = 0, eq = 0;
    for (uint j = j0; j < j1; ++j) {
        const uint b = as_type<uint>(s[j] + 0.0f);
        gt += b > prefix ? 1 : 0;
        eq += b == prefix ? 1 : 0;
    }
    ngt[ti] = gt; neq[ti] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) {
        uint g = 0, e = 0;
        for (uint i = 0; i < 256; ++i) {
            const uint gi = ngt[i], ei = neq[i];
            ngt[i] = g; neq[i] = e;
            g += gi; e += ei;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gt = ngt[ti]; eq = neq[ti];
    device int * o = selp + (ulong) (a.pad + tg.x) * TOPP;
    for (uint j = j0; j < j1; ++j) {
        const uint b = as_type<uint>(s[j] + 0.0f);
        if (b > prefix) { o[gt + min(eq, need)] = (int) j; ++gt; }
        else if (b == prefix) { if (eq < need) o[gt + eq] = (int) j; ++eq; }
    }
}

// Fast single-dispatch O(nv) exact top-TOPP radix select for decode (1024 threads = 32 SG per token, 3 passes: 11+10+10 bits).
// Replaces 3-dispatch quadratic d_idx_cmax + d_idx_thr + d_idx_rankf at long context (40K-100K).
kernel void d_idx_topk_fast(constant RankArgs & a, device const float * S, device int * selp,
                            uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[2048];
    threadgroup uint sgSum[32], sgOff[32], sgGt[32], sgEq[32], sgGtOff[32], sgEqOff[32];
    threadgroup uint found[2];
    const uint nv = (a.pos0 + a.n0 + tg.x + 1u) / KP;
    device const float * s = S + (ulong) tg.x * a.ldS;
    const uint c = (nv + 1023u) / 1024u, j0 = min((uint) ti * c, nv), j1 = min(j0 + c, nv);
    uint prefix = 0u, need = TOPP;
    const uint shifts[3] = {20u, 10u, 0u};
    const uint bitsArr[3] = {11u, 10u, 10u};
    const uint prevSh[3] = {31u, 20u, 10u};
    for (uint p = 0; p < 3u; ++p) {
        const uint sh = shifts[p];
        const uint nbits = bitsArr[p];
        const uint nbins = 1u << nbits;
        const uint mask = nbins - 1u;
        atomic_store_explicit(&hist[ti], 0u, memory_order_relaxed);
        if (nbins == 2048u) atomic_store_explicit(&hist[ti + 1024u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = j0; j < j1; ++j) {
            const uint b = as_type<uint>(s[j] + 0.0f);
            if (p == 0u || (b >> prevSh[p]) == prefix)
                atomic_fetch_add_explicit(&hist[(b >> sh) & mask], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h0, h1 = 0u, my;
        if (nbins == 2048u) {
            h0 = atomic_load_explicit(&hist[2047u - (uint) ti * 2u], memory_order_relaxed);
            h1 = atomic_load_explicit(&hist[2046u - (uint) ti * 2u], memory_order_relaxed);
            my = h0 + h1;
        } else {
            h0 = atomic_load_explicit(&hist[1023u - (uint) ti], memory_order_relaxed);
            my = h0;
        }
        const uint inSg = simd_prefix_exclusive_sum(my);
        const uint totSg = simd_sum(my);
        if (lane == 0) sgSum[sg] = totSg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) sgOff[lane] = simd_prefix_exclusive_sum(sgSum[lane]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint before = sgOff[sg] + inSg;
        if (before < need && before + my >= need) {
            if (nbins == 2048u) {
                if (before + h0 >= need) {
                    found[0] = (prefix << nbits) | (2047u - (uint) ti * 2u);
                    found[1] = need - before;
                } else {
                    found[0] = (prefix << nbits) | (2046u - (uint) ti * 2u);
                    found[1] = need - (before + h0);
                }
            } else {
                found[0] = (prefix << nbits) | (1023u - (uint) ti);
                found[1] = need - before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = found[0];
        need = found[1];
    }
    uint gt = 0u, eq = 0u;
    for (uint j = j0; j < j1; ++j) {
        const uint b = as_type<uint>(s[j] + 0.0f);
        gt += b > prefix ? 1u : 0u;
        eq += b == prefix ? 1u : 0u;
    }
    const uint gtIn = simd_prefix_exclusive_sum(gt);
    const uint eqIn = simd_prefix_exclusive_sum(eq);
    const uint gtTot = simd_sum(gt);
    const uint eqTot = simd_sum(eq);
    if (lane == 0) { sgGt[sg] = gtTot; sgEq[sg] = eqTot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        sgGtOff[lane] = simd_prefix_exclusive_sum(sgGt[lane]);
        sgEqOff[lane] = simd_prefix_exclusive_sum(sgEq[lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gtOff = sgGtOff[sg] + gtIn;
    uint eqOff = sgEqOff[sg] + eqIn;
    device int * o = selp + (ulong) (a.pad + tg.x) * TOPP;
    for (uint j = j0; j < j1; ++j) {
        const uint b = as_type<uint>(s[j] + 0.0f);
        if (b > prefix) { o[gtOff + min(eqOff, need)] = (int) j; ++gtOff; }
        else if (b == prefix) { if (eqOff < need) o[gtOff + eqOff] = (int) j; ++eqOff; }
    }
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

// GQA-fused decode attention (zero serial cell loop in score; 4 heads/SG in out):
//   d_attn_score_gqa: 1 SIMD group per (cell j, KV head hk, token n) -> loads Kc once for all GQA=8 heads, 100% coalesced
//   d_attn_soft:      softmax weights in place
//   d_attn_out_gqa:   1 SIMD group per (8 dims, 4-head group, token n) -> loads Vc once for 4 heads (4x less V traffic)
kernel void d_attn_score_gqa(constant DAttnArgs & a, device const half * QG, device const half * Kc, device const int * selp,
                             device float * Sc, uint3 tg [[threadgroup_position_in_grid]],
                             ushort tis [[thread_index_in_threadgroup]]) {
    const uint j = tg.x, n = tg.y / NKV, hk = tg.y % NKV;
    const uint r = a.pos0 + n;
    const bool dense = n < a.nDense;
    const uint count = dense ? r + 1 : TOPP * KP + (r + 1) % KP;
    if (j >= count) return;
    const uint cell = sel_cell(j, r, dense, selp + (ulong) (dense ? 0 : n - a.nDense) * TOPP);
    device const half4 * kp = (device const half4 *) (Kc + (ulong) cell * DKV + hk * DH) + tis * 2;
    const float4 k0 = float4(kp[0]), k1 = float4(kp[1]);
    device const half4 * qbase = (device const half4 *) (QG + ((ulong) hk * a.N + n) * (GQA * DH)) + tis * 2;
    for (uint g = 0; g < GQA; g += 4) {
        float4 vs;
        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            device const half4 * qp = qbase + (g + u) * (DH / 4);
            vs[u] = dot(float4(qp[0]), k0) + dot(float4(qp[1]), k1);
        }
        vs = simd_sum(vs);
        if (tis == 0) {
            const uint h0 = hk * GQA + g;
            Sc[(ulong) (n * NH + h0 + 0) * a.ldS + j] = vs.x;
            Sc[(ulong) (n * NH + h0 + 1) * a.ldS + j] = vs.y;
            Sc[(ulong) (n * NH + h0 + 2) * a.ldS + j] = vs.z;
            Sc[(ulong) (n * NH + h0 + 3) * a.ldS + j] = vs.w;
        }
    }
}

kernel void d_attn_out_gqa(constant DAttnArgs & a, device const float * Sc, device const half * Vc, device const int * selp,
                           device const float * P, device half * Out,
                           uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    const uint d8 = tg.x, n = tg.y / (NKV * 2), hg = tg.y % (NKV * 2);
    const uint hk = hg >> 1, g0 = (hg & 1) * 4, h0 = hk * GQA + g0;
    const uint r = a.pos0 + n;
    const bool dense = n < a.nDense;
    const uint count = dense ? r + 1 : TOPP * KP + (r + 1) % KP;
    device const int * sp = selp + (ulong) (dense ? 0 : n - a.nDense) * TOPP;
    device const float * sc0 = Sc + (ulong) (n * NH + h0 + 0) * a.ldS;
    device const float * sc1 = Sc + (ulong) (n * NH + h0 + 1) * a.ldS;
    device const float * sc2 = Sc + (ulong) (n * NH + h0 + 2) * a.ldS;
    device const float * sc3 = Sc + (ulong) (n * NH + h0 + 3) * a.ldS;
    float4 a00 = 0, a01 = 0, a10 = 0, a11 = 0, a20 = 0, a21 = 0, a30 = 0, a31 = 0;
    for (uint j = lane; j < count; j += SW) {
        device const half4 * vp = (device const half4 *) (Vc + (ulong) sel_cell(j, r, dense, sp) * DKV + hk * DH) + d8 * 2;
        const float4 v0 = float4(vp[0]), v1 = float4(vp[1]);
        const float p0 = sc0[j], p1 = sc1[j], p2 = sc2[j], p3 = sc3[j];
        a00 += p0 * v0; a01 += p0 * v1;
        a10 += p1 * v0; a11 += p1 * v1;
        a20 += p2 * v0; a21 += p2 * v1;
        a30 += p3 * v0; a31 += p3 * v1;
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01);
    a10 = simd_sum(a10); a11 = simd_sum(a11);
    a20 = simd_sum(a20); a21 = simd_sum(a21);
    a30 = simd_sum(a30); a31 = simd_sum(a31);
    if (lane != 0) return;
    const float4 v0s[4] = {a00, a10, a20, a30};
    const float4 v1s[4] = {a01, a11, a21, a31};
    const float invs[4] = {1.0f / sc0[a.ldS - 1], 1.0f / sc1[a.ldS - 1], 1.0f / sc2[a.ldS - 1], 1.0f / sc3[a.ldS - 1]};
    for (uint u = 0; u < 4; ++u) {
        const uint h = h0 + u;
        device const float * gp = P + (ulong) n * a.ldp + h * 2 * DH + DH + d8 * 8;
        device half4 * o = (device half4 *) (Out + (ulong) n * a.ldo + h * DH) + d8 * 2;
        o[0] = half4(v0s[u] * invs[u] / (1.0f + exp(-ld4(gp))));
        o[1] = half4(v1s[u] * invs[u] / (1.0f + exp(-ld4(gp + 4))));
    }
}

// GPU expert coalescing for drafted generation passes (N >= 2): groups the N*NU slots by expert so each active
// expert's weights are loaded once instead of once per token.  One 256-thread TG (one thread per expert), parallel SIMD scan.
kernel void d_route_coalesce(constant RouterArgs & a, device const int * ex, device int * chunks,
                             device int * slotOut, device uint * activeOut,
                             ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sgC[8], sgA[8], sgCOff[8], sgAOff[8];
    const uint total = a.N * NU;
    uint mySlots[BMAX];
    uint cnt = 0;
    for (uint s = 0; s < total; ++s) {
        if ((uint) ex[s] == ti) mySlots[cnt++] = s;
    }
    const uint act = cnt > 0 ? 1u : 0u;
    const uint cIn = simd_prefix_exclusive_sum(cnt);
    const uint aIn = simd_prefix_exclusive_sum(act);
    const uint cSum = simd_sum(cnt);
    const uint aSum = simd_sum(act);
    if (lane == 0) { sgC[sg] = cSum; sgA[sg] = aSum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 8) {
        sgCOff[lane] = simd_prefix_exclusive_sum(sgC[lane]);
        sgAOff[lane] = simd_prefix_exclusive_sum(sgA[lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s0 = sgCOff[sg] + cIn;
    const uint aIdx = sgAOff[sg] + aIn;
    if (ti == NE - 1u) activeOut[0] = aIdx + act;
    if (cnt > 0) {
        chunks[aIdx * 4 + 0] = (int) ti;
        chunks[aIdx * 4 + 1] = (int) s0;
        chunks[aIdx * 4 + 2] = (int) cnt;
        chunks[aIdx * 4 + 3] = 0;
        for (uint i = 0; i < cnt; ++i) slotOut[s0 + i] = (int) mySlots[i];
    }
}

// mat-vec with the weights of a chosen expert: slot j = token * NU + k uses expert ex[j], whose rowsPer rows
// start at Wt + ex[j] * rowsPer rows.  x row = token.  FC_MODE 0: y[j][r] = <w_r, x>;  3: yh[j][r] = silu(y[j][r]) * <w_r, x>
struct MvXArgs { uint K; uint ldx; uint ldy; uint rowsPer; };

// Coalesced expert mat-vec for drafted passes: loads each active expert's row once for all tokens sharing it.
//   FC_B == 0: x indexed by slot / NU (EG, EU);  FC_B == 1: x indexed by slot (EDN)
//   FC_MODE 0: y[slot][r] = <w_r, x>;  3: yh[slot][r] = silu(y[slot][r]) * <w_r, x>
kernel void d_mv_x_coal(constant MvXArgs & a, device const uchar * Wt, device const half * x, device float * y,
                        device half * yh, device const int * chunks, device const int * slots, device const uint * active,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    if (tg.y >= active[0]) return;
    const uint r0 = tg.x * MVR;
    const uint e = (uint) chunks[tg.y * 4], s0 = (uint) chunks[tg.y * 4 + 1], cnt = (uint) chunks[tg.y * 4 + 2];
    const uint rowBytes = fmt_row_bytes(a.K), nb = a.K / 32;
    device const uchar * base = Wt + (ulong) e * a.rowsPer * rowBytes;
    uint orig[BMAX];
    for (uint b = 0; b < cnt; ++b) orig[b] = (uint) slots[s0 + b];
    for (uint r = 0; r < MVR; ++r) {
        device const uchar * row = base + (ulong) (r0 + r) * rowBytes;
        float acc[BMAX];
        for (uint b = 0; b < cnt; ++b) acc[b] = 0.0f;
        for (uint u = tis; u < nb; u += SW) {
            float4 w[8];
            unit_w(row, nb, u, w);
            for (uint b = 0; b < cnt; ++b) {
                const uint xr = FC_B == 0 ? (orig[b] / NU) : orig[b];
                device const half4 * xv = (device const half4 *) (x + (ulong) xr * a.ldx) + u * 8;
                float4 t = 0;
                #pragma unroll
                for (uint i = 0; i < 8; ++i) t += w[i] * float4(xv[i]);
                acc[b] += t.x + t.y + t.z + t.w;
            }
        }
        for (uint b = 0; b < cnt; ++b) {
            const float v = simd_sum(acc[b]);
            if (tis != 0) continue;
            const ulong o = (ulong) orig[b] * a.ldy + r0 + r;
            if (FC_MODE == 0) y[o] = v;
            else yh[o] = half(clamp(silu1(y[o]) * v, -65000.0f, 65000.0f));
        }
    }
}

// Merge coalesced expert down-projections: out[b][d] = sum_k wg[b][k] * Ye[b*NU + k][d] + wg[b][NU] * Ysh[b][d]
kernel void d_moe_merge(constant MergeArgs & a, device const float * Ye, device const float * Ysh,
                        device const float * wg, device float * out, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D / 4 || gid.y >= a.N) return;
    device const float * w = wg + (ulong) gid.y * (NU + 4);
    float4 acc = ld4(Ysh + (ulong) gid.y * D + gid.x * 4) * w[NU];
    for (uint k = 0; k < NU; ++k) acc += ld4(Ye + (ulong) (gid.y * NU + k) * D + gid.x * 4) * w[k];
    st4(out + (ulong) gid.y * D + gid.x * 4, acc);
}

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

// Fused expert Gate + Up + SwiGLU for decode: reads each input vector x once, eliminates bHe DRAM round-trip and barrier.
kernel void d_mv_x_gu(constant MvXArgs & a, device const uchar * Wg, device const uchar * Wu, device const half * x,
                      device half * yh, device const int * ex,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * MVR, j = tg.y;
    const uint rowBytes = fmt_row_bytes(a.K), nb = a.K / 32;
    const ulong expOff = (ulong) ex[j] * a.rowsPer * rowBytes;
    device const uchar * baseG = Wg + expOff;
    device const uchar * baseU = Wu + expOff;
    device const half4 * xr = (device const half4 *) (x + (ulong) (j / NU) * a.ldx);
    for (uint r = 0; r < MVR; ++r) {
        device const uchar * rowG = baseG + (ulong) (r0 + r) * rowBytes;
        device const uchar * rowU = baseU + (ulong) (r0 + r) * rowBytes;
        float accG = 0, accU = 0;
        for (uint u = tis; u < nb; u += SW) {
            float4 xv[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) xv[i] = float4(xr[u * 8 + i]);
            float4 w[8];
            unit_w(rowG, nb, u, w);
            float4 tg_ = 0;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) tg_ += w[i] * xv[i];
            accG += tg_.x + tg_.y + tg_.z + tg_.w;
            unit_w(rowU, nb, u, w);
            float4 tu_ = 0;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) tu_ += w[i] * xv[i];
            accU += tu_.x + tu_.y + tu_.z + tu_.w;
        }
        const float vg = simd_sum(accG);
        const float vu = simd_sum(accU);
        if (tis == 0) yh[(ulong) j * a.ldy + r0 + r] = half(clamp(silu1(vg) * vu, -65000.0f, 65000.0f));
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
    // One sum per expert, then the weighted sum in d_moe_merge's order: a pass that goes through the coalesced
    // kernels (d_mv_x_coal) must give the same bits as one that does not.  16 lanes hold one expert's row.
    for (uint r = 0; r < MVR; ++r) {
        float4 even = 0, odd = 0;                  // experts 0, 2, 4, 6 and 1, 3, 5, 7
        for (uint i = tis, m = 0; i < nb * NU; i += SW, ++m) {
            const uint k = i / nb, u = i % nb;
            device const uchar * row = Wt + ((ulong) ex[b * NU + k] * D + r0 + r) * rowBytes;
            float4 w[8];
            unit_w(row, nb, u, w);
            device const half4 * xv = (device const half4 *) (act + (ulong) (b * NU + k) * FE) + u * 8;
            float4 t = 0;
            for (uint j = 0; j < 8; ++j) t += w[j] * float4(xv[j]);
            const float v = t.x + t.y + t.z + t.w;
            if (tis < nb) even[m] = v; else odd[m] = v;
        }
        even = simd_sum(even);
        odd = simd_sum(odd);
        if (tis != 0) continue;
        device const float * g = wg + b * (NU + 4);
        float acc = ysh[(ulong) b * D + r0 + r] * g[NU];
        for (uint k = 0; k < NU; ++k) acc += (k & 1 ? odd[k >> 1] : even[k >> 1]) * g[k];
        out[(ulong) b * a.ldo + r0 + r] = acc;
    }
}

