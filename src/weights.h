// GGUF weight formats -> the engine's row formats (CPU, load time).
//
// The engine keeps every matrix in one of a few row formats that the GPU reads in place during generation and
// expands to FP16 for prompt processing.  A row of K weights is [per-unit headers][codes], a unit being 32
// weights:
//   F_H    K halves
//   F_Q8   K/32 half scales, K int8                          w = s * q               (Q8_0: exact)
//   F_N4   K/32 x (half a, half b), K nibbles                w = a * n + b           (Q4_K, Q4_0: exact)
//   F_N4T  same layout                                       w = a * kvalues[n]      (IQ4_NL, IQ4_XS: exact)
//   F_N5   K/32 x (a, b), K/32 uints of high bits, K nibbles w = a * n + b, n < 32   (Q5_K: exact)
//   F_T2   K/64 half scales, K 2-bit codes                   w = s * (c - 1)         (Q2_0: exact)
//   F_Q8S  K/16 half scales, K int8                          w = s * q               (Q6_K, Q3_K: exact)
//   F_N4X  layout of F_N4, (a, b) = the scales of the two halves of a unit; nibble n -> signed codebook
//          magnitude: +-(4, 12, .. 52, 62)                                           (IQ3_XXS: exact)
//   F_N4D  the same with magnitudes +-(8, 25, 43)                                    (IQ2_S: exact)
//   (IQ3_S is F_N4: its magnitudes 1, 3, .. 15 are linear in the nibble)
// In a unit the nibble of weight j (j < 16) is the low half of byte j and weight 16 + j the high half.
// Every other supported GGUF format is dequantized and stored as F_Q8 (finer than any of them).
#pragma once
#include "gguf.h"
#include "quant_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace qw {

enum Fmt : int { F_H = 0, F_Q8 = 1, F_N4 = 2, F_N4T = 3, F_N5 = 4, F_T2 = 5, F_Q8S = 6, F_N4X = 7, F_N4D = 8, F_COUNT = 9 };

inline size_t fmt_row_bytes(int fmt, size_t K) {
    switch (fmt) {
        case F_H: return K * 2;
        case F_Q8: return K + K / 16;
        case F_N5: return K / 2 + K / 4;
        case F_T2: return K / 4 + K / 32;
        case F_Q8S: return K + K / 8;
        default: return K / 2 + K / 8;
    }
}

inline const char * fmt_name(int fmt) {
    static const char * n[] = {"fp16", "8-bit", "4-bit", "4-bit (codebook)", "5-bit", "2-bit", "8-bit (16-weight scales)", "4-bit (IQ3_XXS codebook)",
                               "4-bit (IQ2_S codebook)"};
    return n[fmt];
}

inline float half_at(const uint8_t * p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float) h;
}

inline void put_half(uint8_t * p, float v) {
    const __fp16 h = (__fp16) v;
    memcpy(p, &h, 2);
}

// 6-bit scale / min number k of a K-quant super-block
inline void k4_scale_min(int k, const uint8_t * sc, uint8_t * s6, uint8_t * m6) {
    if (k < 4) { *s6 = sc[k] & 63; *m6 = sc[k + 4] & 63; }
    else { *s6 = (uint8_t) ((sc[k + 4] & 0xF) | ((sc[k - 4] >> 6) << 4)); *m6 = (uint8_t) ((sc[k + 4] >> 4) | ((sc[k] >> 6) << 4)); }
}

// the 16 6-bit scales of a Q3_K super-block
inline void q3k_scales(const uint8_t * p, int8_t * sc) {
    uint32_t aux[4];
    memcpy(aux, p, 12);
    const uint32_t tmp = aux[2], m1 = 0x03030303u, m2 = 0x0f0f0f0fu;
    aux[2] = ((aux[0] >> 4) & m2) | (((tmp >> 4) & m1) << 4);
    aux[3] = ((aux[1] >> 4) & m2) | (((tmp >> 6) & m1) << 4);
    aux[0] = (aux[0] & m2) | (((tmp >> 0) & m1) << 4);
    aux[1] = (aux[1] & m2) | (((tmp >> 2) & m1) << 4);
    memcpy(sc, aux, 16);
}

// the scales of the 16 groups of 16 weights of a super-block whose weights are small integers times them
inline void block_scales16(uint32_t type, const uint8_t * blk, float * s) {
    if (type == GG_Q6_K) {
        const float d = half_at(blk + 208);
        for (int g = 0; g < 16; ++g) s[g] = d * (float) (int8_t) blk[192 + g];
    } else if (type == GG_Q3_K) {
        int8_t sc[16];
        q3k_scales(blk + 96, sc);
        const float d = half_at(blk + 108);
        for (int g = 0; g < 16; ++g) s[g] = d * (float) (sc[g] - 32);
    } else if (type == GG_IQ2_S) {
        const float d = half_at(blk);
        for (int g = 0; g < 16; ++g) s[g] = d * (0.5f + (float) ((blk[74 + g / 2] >> (4 * (g % 2))) & 0xF)) * 0.25f;
    } else if (type == GG_IQ3_XXS) {
        const float d = half_at(blk);
        for (int g = 0; g < 16; ++g) {
            uint32_t aux; memcpy(&aux, blk + 66 + 4 * (g / 2), 4);
            s[g] = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        }
    } else {   // IQ3_S
        const float d = half_at(blk);
        for (int g = 0; g < 16; ++g) s[g] = d * (float) (1 + 2 * ((blk[106 + g / 4] >> (4 * ((g / 2) % 2))) & 0xF));
    }
}

inline bool dequant_supported(uint32_t type) {
    switch (type) {
        case GG_F32: case GG_F16: case GG_BF16: case GG_Q8_0: case GG_Q4_0: case GG_Q5_0: case GG_Q3_K: case GG_Q4_K: case GG_Q5_K:
        case GG_Q6_K: case GG_IQ4_NL: case GG_IQ4_XS: case GG_IQ3_S: case GG_Q2_0:
        case GG_IQ2_S: case GG_IQ3_XXS:
            return true;
        default: return false;
    }
}

// Elements [i0, i1) of a tensor's data -> f32; both bounds must be multiples of 256.
inline void dequant_range(uint32_t type, const uint8_t * src, size_t i0, size_t i1, float * y) {
    switch (type) {
        case GG_F32: memcpy(y, src + i0 * 4, (i1 - i0) * 4); break;
        case GG_F16: for (size_t i = i0; i < i1; ++i) *y++ = half_at(src + i * 2); break;
        case GG_BF16:
            for (size_t i = i0; i < i1; ++i) {
                uint16_t b; memcpy(&b, src + i * 2, 2);
                const uint32_t u = (uint32_t) b << 16;
                memcpy(y++, &u, 4);
            }
            break;
        case GG_Q8_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b) {
                const uint8_t * blk = src + b * 34;
                const float d = half_at(blk);
                const int8_t * q = (const int8_t *) (blk + 2);
                for (int k = 0; k < 32; ++k) *y++ = d * (float) q[k];
            }
            break;
        case GG_Q4_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 16; ++j) {
                    y[j] = (float) ((blk[2 + j] & 0x0F) - 8) * d;
                    y[j + 16] = (float) ((blk[2 + j] >> 4) - 8) * d;
                }
            }
            break;
        case GG_Q5_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 22;
                const float d = half_at(blk);
                uint32_t qh; memcpy(&qh, blk + 2, 4);
                const uint8_t * qs = blk + 6;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t h0 = (uint8_t) (((qh >> j) << 4) & 0x10), h1 = (uint8_t) ((qh >> (j + 12)) & 0x10);
                    y[j] = (float) (((qs[j] & 0x0F) | h0) - 16) * d;
                    y[j + 16] = (float) (((qs[j] >> 4) | h1) - 16) * d;
                }
            }
            break;
        case GG_Q2_0:   // {d, 16 bytes of 2-bit codes}: 00 = -1, 01 = 0, 10 = +1, 11 = +2
            for (size_t b = i0 / 64; b < i1 / 64; ++b) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 64; ++j) *y++ = (float) ((int) ((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
            }
            break;
        case GG_Q3_K:   // {32 bytes high bits, 64 bytes low 2 bits, 12 bytes of 6-bit scales, d}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 110;
                const uint8_t * hm = blk, * q = blk + 32;
                const float d = half_at(blk + 108);
                int8_t sc[16];
                q3k_scales(blk + 96, sc);
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128, q += 32) {
                    for (int j = 0, shift = 0; j < 4; ++j, shift += 2, m = (uint8_t) (m << 1)) {
                        float dl = d * (float) (sc[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int) ((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d * (float) (sc[is++] - 32);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float) ((int) ((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    }
                }
            }
            break;
        case GG_Q4_K:   // {d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 144;
                const float d = half_at(blk), mn = half_at(blk + 2);
                const uint8_t * sc = blk + 4, * q = blk + 16;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, q += 32) {
                    uint8_t s6, m6;
                    k4_scale_min(is, sc, &s6, &m6);
                    const float d1 = d * s6, m1 = mn * m6;
                    k4_scale_min(is + 1, sc, &s6, &m6);
                    const float d2 = d * s6, m2 = mn * m6;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) (q[l] >> 4) - m2;
                }
            }
            break;
        case GG_Q5_K:   // {d, dmin, 12 bytes of scales/mins, 32 bytes of high bits, 128 bytes of low nibbles}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 176;
                const float d = half_at(blk), mn = half_at(blk + 2);
                const uint8_t * sc = blk + 4, * qh = blk + 16, * ql = blk + 48;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
                    uint8_t s6, m6;
                    k4_scale_min(is, sc, &s6, &m6);
                    const float d1 = d * s6, m1 = mn * m6;
                    k4_scale_min(is + 1, sc, &s6, &m6);
                    const float d2 = d * s6, m2 = mn * m6;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
            }
            break;
        case GG_Q6_K:   // {128 bytes low nibbles, 64 bytes high 2 bits, 16 int8 scales, d}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 210;
                const uint8_t * ql = blk, * qh = blk + 128;
                const int8_t * sc = (const int8_t *) (blk + 192);
                const float d = half_at(blk + 208);
                for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * (float) sc[is] * (float) q1;
                        y[l + 32] = d * (float) sc[is + 2] * (float) q2;
                        y[l + 64] = d * (float) sc[is + 4] * (float) q3;
                        y[l + 96] = d * (float) sc[is + 6] * (float) q4;
                    }
                }
            }
            break;
        case GG_IQ4_NL:   // {d, 16 nibble bytes}
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 16; ++j) {
                    y[j] = d * (float) qt::kvalues_iq4nl[blk[2 + j] & 0xF];
                    y[j + 16] = d * (float) qt::kvalues_iq4nl[blk[2 + j] >> 4];
                }
            }
            break;
        case GG_IQ4_XS:   // {d, 16 bits of scale high bits, 4 bytes of scale low nibbles, 128 nibble bytes}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 136;
                const float d = half_at(blk);
                uint16_t sh; memcpy(&sh, blk + 2, 2);
                const uint8_t * sl = blk + 4, * qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib, y += 32, qs += 16) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    const float dl = d * (float) (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j] = dl * (float) qt::kvalues_iq4nl[qs[j] & 0xF];
                        y[j + 16] = dl * (float) qt::kvalues_iq4nl[qs[j] >> 4];
                    }
                }
            }
            break;
        case GG_IQ3_S:   // {d, 64 bytes grid indices, 8 bytes of index high bits, 32 bytes of signs, 4 bytes of scales}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 110;
                const float d = half_at(blk);
                const uint8_t * qs = blk + 2, * qh = blk + 66, * signs = blk + 74, * scales = blk + 106;
                for (int ib = 0; ib < 8; ++ib, qs += 8, signs += 4) {
                    const float db = d * (float) (1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xF));
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t g1 = qt::iq3s_grid[qs[2 * l] | ((qh[ib] << (8 - 2 * l)) & 256)];
                        const uint32_t g2 = qt::iq3s_grid[qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256)];
                        for (int j = 0; j < 4; ++j) {
                            y[j] = db * (float) ((g1 >> (8 * j)) & 255) * ((signs[l] & (1 << j)) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float) ((g2 >> (8 * j)) & 255) * ((signs[l] & (1 << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            break;
        case GG_IQ2_S:   // {d, 32 bytes grid indices, 32 bytes of signs, 8 bytes of index high bits, 8 bytes of scales}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 82;
                const float d = half_at(blk);
                const uint8_t * qs = blk + 2, * signs = blk + 34, * qh = blk + 66, * scales = blk + 74;
                for (int ib = 0; ib < 8; ++ib, qs += 4, signs += 4)
                    for (int l = 0; l < 4; ++l) {
                        const float dl = d * (0.5f + (float) ((scales[ib] >> (4 * (l / 2))) & 0xF)) * 0.25f;
                        const uint64_t g = qt::iq2s_grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)];
                        for (int j = 0; j < 8; ++j) y[j] = dl * (float) ((g >> (8 * j)) & 255) * ((signs[l] & (1 << j)) ? -1.0f : 1.0f);
                        y += 8;
                    }
            }
            break;
        case GG_IQ3_XXS:   // {d, 64 bytes grid indices, 8 words of 4 x 7 sign bits and a 4-bit scale}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 98;
                const float d = half_at(blk);
                const uint8_t * qs = blk + 2;
                for (int ib = 0; ib < 8; ++ib, qs += 8) {
                    uint32_t aux; memcpy(&aux, blk + 66 + 4 * ib, 4);
                    const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t sg = qt::ksigns_iq2xs[(aux >> (7 * l)) & 127];
                        const uint32_t g1 = qt::iq3xxs_grid[qs[2 * l]], g2 = qt::iq3xxs_grid[qs[2 * l + 1]];
                        for (int j = 0; j < 4; ++j) {
                            y[j] = db * (float) ((g1 >> (8 * j)) & 255) * ((sg & (1 << j)) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float) ((g2 >> (8 * j)) & 255) * ((sg & (1 << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            break;
        default: throw std::runtime_error("engine: unsupported tensor type " + std::to_string(type));
    }
}

// the row format a GGUF tensor type is stored in
inline int native_fmt(uint32_t type, size_t K, bool force8) {
    if (!dequant_supported(type)) throw std::runtime_error("engine: unsupported GGUF tensor type " + std::to_string(type));
    if (type == GG_F32 || type == GG_F16 || type == GG_BF16) return F_H;
    if (force8) return F_Q8;
    switch (type) {
        case GG_Q4_K: case GG_Q4_0: return F_N4;
        case GG_Q5_K: return F_N5;
        case GG_IQ4_NL: case GG_IQ4_XS: return F_N4T;
        case GG_Q2_0: return K % 128 == 0 ? F_T2 : F_Q8;
        case GG_Q6_K: case GG_Q3_K: return F_Q8S;
        case GG_IQ3_S: return F_N4;       // +-(1, 3, .. 15) times a scale per 32 weights
        case GG_IQ3_XXS: return F_N4X;
        case GG_IQ2_S: return F_N4D;
        default: return F_Q8;
    }
}

// 32 nibbles in "byte l = (weight l | weight l+16 << 4)" order from a K-quant half-block (32 bytes, one nibble each)
inline void pack_nibbles32(const uint8_t * q, int shift, uint8_t * o) {
    for (int l = 0; l < 16; ++l) o[l] = (uint8_t) (((q[l] >> shift) & 0xF) | (((q[l + 16] >> shift) & 0xF) << 4));
}

// a row of K halves -> F_Q8S: per 16 weights, integers up to 127 times a scale
inline void encode_q8s(const __fp16 * w, size_t K, uint8_t * dst) {
    const size_t ng = K / 16;
    int8_t * q = (int8_t *) (dst + ng * 2);
    for (size_t g = 0; g < ng; ++g) {
        float mx = 0;
        for (int i = 0; i < 16; ++i) mx = std::max(mx, std::fabs((float) w[g * 16 + i]));
        put_half(dst + g * 2, mx / 127.0f);
        const float s = half_at(dst + g * 2);
        for (int i = 0; i < 16; ++i) q[g * 16 + i] = (int8_t) (s > 0 ? std::max(-127.0f, std::min(127.0f, std::nearbyint((float) w[g * 16 + i] / s))) : 0);
    }
}

// a row of K f32 weights -> F_H or F_Q8
inline void encode_f32(const float * w, size_t K, int fmt, uint8_t * dst) {
    if (fmt == F_H) {
        for (size_t i = 0; i < K; ++i) put_half(dst + i * 2, w[i]);
        return;
    }
    const size_t nb = K / 32;
    if (fmt == F_N4) {      // 4 bits: w = a * n + b per 32 weights
        for (size_t u = 0; u < nb; ++u) {
            const float * v = w + u * 32;
            float lo = v[0], hi = v[0];
            for (int k = 1; k < 32; ++k) { lo = std::min(lo, v[k]); hi = std::max(hi, v[k]); }
            put_half(dst + u * 4, (hi - lo) / 15.0f);
            put_half(dst + u * 4 + 2, lo);
            const float a = half_at(dst + u * 4), b = half_at(dst + u * 4 + 2);
            const float inv = a > 0 ? 1.0f / a : 0.0f;
            uint8_t n[32];
            for (int k = 0; k < 32; ++k) n[k] = (uint8_t) std::max(0.0f, std::min(15.0f, roundf((v[k] - b) * inv)));
            uint8_t * q = dst + nb * 4 + u * 16;
            for (int l = 0; l < 16; ++l) q[l] = (uint8_t) (n[l] | (n[l + 16] << 4));
        }
        return;
    }
    for (size_t u = 0; u < nb; ++u) {
        const float * v = w + u * 32;
        float mx = 0;
        for (int k = 0; k < 32; ++k) mx = std::max(mx, fabsf(v[k]));
        put_half(dst + u * 2, mx / 127.0f);
        const float sc = half_at(dst + u * 2);
        const float inv = sc > 0 ? 1.0f / sc : 0.0f;
        int8_t * q = (int8_t *) (dst + nb * 2 + u * 32);
        for (int k = 0; k < 32; ++k) q[k] = (int8_t) std::max(-127.0f, std::min(127.0f, roundf(v[k] * inv)));
    }
}

// normalized Walsh-Hadamard transform (Sylvester order) of consecutive blocks of `bs` elements, in place
inline void fwht_blocks(float * x, size_t n, size_t bs) {
    const float sc = 1.0f / sqrtf((float) bs);
    for (size_t b0 = 0; b0 < n; b0 += bs) {
        float * v = x + b0;
        for (size_t h = 1; h < bs; h <<= 1)
            for (size_t i = 0; i < bs; i += h << 1)
                for (size_t j = i; j < i + h; ++j) {
                    const float p = v[j], q = v[j + h];
                    v[j] = p + q; v[j + h] = p - q;
                }
        for (size_t i = 0; i < bs; ++i) v[i] *= sc;
    }
}

// One row of K weights of tensor data `src` (row index r) -> the row format `fmt` at `dst`.  `tmp` holds K floats.
inline void encode_row(uint32_t type, const uint8_t * src, size_t r, size_t K, int fmt, uint8_t * dst, float * tmp) {
    const size_t nb = K / 32, e0 = r * K;
    if (fmt == F_H) {
        if (type == GG_F16) { memcpy(dst, src + e0 * 2, K * 2); return; }
        if (type == GG_BF16) {
            for (size_t i = 0; i < K; ++i) {
                uint16_t b; memcpy(&b, src + (e0 + i) * 2, 2);
                const uint32_t u = (uint32_t) b << 16;
                float f; memcpy(&f, &u, 4);
                put_half(dst + i * 2, f);
            }
            return;
        }
        dequant_range(type, src, e0, e0 + K, tmp);
        encode_f32(tmp, K, F_H, dst);
        return;
    }
    if (fmt == F_Q8) {
        if (type == GG_Q8_0) {
            const uint8_t * s = src + e0 / 32 * 34;
            for (size_t u = 0; u < nb; ++u) {
                memcpy(dst + u * 2, s + u * 34, 2);
                memcpy(dst + nb * 2 + u * 32, s + u * 34 + 2, 32);
            }
            return;
        }
        dequant_range(type, src, e0, e0 + K, tmp);
        encode_f32(tmp, K, F_Q8, dst);
        return;
    }
    if (fmt == F_Q8S) {     // integers times a scale per 16 weights
        dequant_range(type, src, e0, e0 + K, tmp);
        const size_t bsz = type == GG_Q6_K ? 210 : type == GG_IQ2_S ? 82 : type == GG_IQ3_XXS ? 98 : 110;
        for (size_t b = 0; b < K / 256; ++b) {
            float s[16];
            block_scales16(type, src + (e0 / 256 + b) * bsz, s);
            for (int g = 0; g < 16; ++g) {
                const size_t i0 = b * 256 + (size_t) g * 16;
                put_half(dst + i0 / 16 * 2, s[g]);
                int8_t * q = (int8_t *) (dst + nb * 4 + i0);
                for (int k = 0; k < 16; ++k) q[k] = s[g] != 0 ? (int8_t) std::max(-127L, std::min(127L, lroundf(tmp[i0 + k] / s[g]))) : 0;
            }
        }
        return;
    }
    if (type == GG_IQ3_S || type == GG_IQ3_XXS || type == GG_IQ2_S) {     // signed codebook magnitudes -> nibbles
        dequant_range(type, src, e0, e0 + K, tmp);
        const size_t bsz = type == GG_IQ2_S ? 82 : type == GG_IQ3_XXS ? 98 : 110;
        static const int mag3s[8] = {1, 3, 5, 7, 9, 11, 13, 15}, mag3x[8] = {4, 12, 20, 28, 36, 44, 52, 62}, mag2s[3] = {8, 25, 43};
        const int * mag = type == GG_IQ3_S ? mag3s : type == GG_IQ3_XXS ? mag3x : mag2s;
        const int nm = type == GG_IQ2_S ? 3 : 8;
        for (size_t b = 0; b < K / 256; ++b) {
            float s[16];
            block_scales16(type, src + (e0 / 256 + b) * bsz, s);
            for (int h = 0; h < 8; ++h) {
                const size_t u = b * 8 + (size_t) h;
                if (fmt == F_N4) { put_half(dst + u * 4, 2.0f * s[2 * h]); put_half(dst + u * 4 + 2, -15.0f * s[2 * h]); }
                else { put_half(dst + u * 4, s[2 * h]); put_half(dst + u * 4 + 2, s[2 * h + 1]); }
                uint8_t code[32];
                for (int k = 0; k < 32; ++k) {
                    const float sc = s[2 * h + k / 16], v = tmp[u * 32 + (size_t) k];
                    const float q = sc != 0 ? fabsf(v / sc) : (float) mag[0];
                    int m = 0;
                    for (int i = 1; i < nm; ++i) if (fabsf(q - (float) mag[i]) < fabsf(q - (float) mag[m])) m = i;
                    code[k] = (uint8_t) (v < 0 ? nm - 1 - m : nm + m);        // codes ascend with the value
                }
                for (int l = 0; l < 16; ++l) dst[nb * 4 + u * 16 + (size_t) l] = (uint8_t) (code[l] | (code[l + 16] << 4));
            }
        }
        return;
    }
    if (fmt == F_T2) {      // Q2_0
        const uint8_t * s = src + e0 / 64 * 18;
        for (size_t u = 0; u < nb / 2; ++u) {
            memcpy(dst + u * 2, s + u * 18, 2);
            memcpy(dst + nb + u * 16, s + u * 18 + 2, 16);
        }
        return;
    }
    uint8_t * hd = dst;                                            // (a, b) per unit
    uint8_t * qh = dst + nb * 4;                                   // F_N5 only
    uint8_t * qs = dst + nb * 4 + (fmt == F_N5 ? nb * 4 : 0);
    if (type == GG_IQ4_NL || type == GG_Q4_0) {
        const uint8_t * s = src + e0 / 32 * 18;
        for (size_t u = 0; u < nb; ++u) {
            memcpy(hd + u * 4, s + u * 18, 2);
            if (type == GG_Q4_0) put_half(hd + u * 4 + 2, -8.0f * half_at(s + u * 18));   // w = d * (n - 8)
            else memset(hd + u * 4 + 2, 0, 2);
            memcpy(qs + u * 16, s + u * 18 + 2, 16);
        }
        return;
    }
    for (size_t b = 0; b < K / 256; ++b) {
        const uint8_t * blk = src + (e0 / 256 + b) * (type == GG_Q4_K ? 144 : type == GG_Q5_K ? 176 : 136);
        const size_t u0 = b * 8;
        if (type == GG_IQ4_XS) {
            const float d = half_at(blk);
            uint16_t sh; memcpy(&sh, blk + 2, 2);
            const uint8_t * sl = blk + 4;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                put_half(hd + (u0 + ib) * 4, d * (float) (ls - 32));
                memset(hd + (u0 + ib) * 4 + 2, 0, 2);
            }
            memcpy(qs + u0 * 16, blk + 8, 128);
            continue;
        }
        const float d = half_at(blk), mn = half_at(blk + 2);
        const uint8_t * sc = blk + 4;
        const uint8_t * hb = blk + 16;                             // Q5_K high bits
        const uint8_t * ql = blk + (type == GG_Q5_K ? 48 : 16);
        for (int j = 0; j < 4; ++j) {
            for (int h = 0; h < 2; ++h) {
                const size_t u = u0 + j * 2 + h;
                uint8_t s6, m6;
                k4_scale_min(j * 2 + h, sc, &s6, &m6);
                put_half(hd + u * 4, d * (float) s6);
                put_half(hd + u * 4 + 2, -mn * (float) m6);
                pack_nibbles32(ql + j * 32, h * 4, qs + u * 16);
                if (fmt == F_N5) {
                    uint32_t bits = 0;
                    for (int l = 0; l < 32; ++l) bits |= (uint32_t) ((hb[l] >> (2 * j + h)) & 1) << l;
                    memcpy(qh + u * 4, &bits, 4);
                }
            }
        }
    }
}

// Decode one row of an engine row format (F_H, F_Q8, F_Q8S, F_N5) -> f32 (used by --fast load-time re-encoding).
inline void decode_engine_row(int fmt, const uint8_t * src, size_t K, float * out) {
    const size_t nb = K / 32;
    if (fmt == F_H) {
        for (size_t i = 0; i < K; ++i) out[i] = half_at(src + i * 2);
    } else if (fmt == F_Q8) {
        const int8_t * q = (const int8_t *) (src + nb * 2);
        for (size_t u = 0; u < nb; ++u) {
            const float s = half_at(src + u * 2);
            for (int k = 0; k < 32; ++k) out[u * 32 + k] = s * (float) q[u * 32 + k];
        }
    } else if (fmt == F_Q8S) {
        const int8_t * q = (const int8_t *) (src + nb * 4);
        for (size_t g = 0; g < K / 16; ++g) {
            const float s = half_at(src + g * 2);
            for (int k = 0; k < 16; ++k) out[g * 16 + k] = s * (float) q[g * 16 + k];
        }
    } else if (fmt == F_N5) {
        const uint8_t * hd = src;
        const uint8_t * qh = src + nb * 4;
        const uint8_t * qs = src + nb * 8;
        for (size_t u = 0; u < nb; ++u) {
            const float a = half_at(hd + u * 4), b = half_at(hd + u * 4 + 2);
            uint32_t hb; memcpy(&hb, qh + u * 4, 4);
            for (int l = 0; l < 16; ++l) {
                const uint8_t by = qs[u * 16 + l];
                const int n0 = (by & 0xF) | (((hb >> l) & 1u) << 4);
                const int n1 = (by >> 4) | (((hb >> (l + 16)) & 1u) << 4);
                out[u * 32 + l] = a * (float) n0 + b;
                out[u * 32 + l + 16] = a * (float) n1 + b;
            }
        }
    } else {
        throw std::runtime_error("engine: decode_engine_row unsupported format");
    }
}

}  // namespace qw
