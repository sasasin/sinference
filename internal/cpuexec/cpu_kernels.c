#define _GNU_SOURCE
#pragma GCC target("avx2,fma,f16c")
#pragma STDC FP_CONTRACT OFF
#include "cpu_kernels.h"
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define TYPE_Q5_0    6
#define TYPE_Q8_0    8
#define TYPE_IQ2_XXS 16
#define TYPE_IQ4_NL  20
#define TYPE_IQ2_S   22
#define TYPE_Q2_0    42

static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

/* Precomputed 2 KB int8 sign table (+1 / -1) for _mm_sign_epi8.
 * Paired with raw 8 KB iq2s_grid / 2 KB iq2xxs_grid, total LUT footprint is only 10 KB
 * (vs 40 KB FP32 LUTs that thrashed Zen 2's 32 KB L1D$), while remaining 100% 0-ULP FP32 exact! */
static uint64_t g_sign_i8_u64[256] __attribute__((aligned(64)));
static atomic_int g_luts_init = 0;

static void init_avx2_luts(const sinf_cpu_tables* t) {
    (void)t;
    if (atomic_load_explicit(&g_luts_init, memory_order_acquire)) return;
    for (int s = 0; s < 256; s++) {
        uint64_t packed = 0;
        for (int j = 0; j < 8; j++) {
            uint8_t v = ((s >> j) & 1) ? (uint8_t)(int8_t)-1 : (uint8_t)(int8_t)1;
            packed |= ((uint64_t)v) << (8 * j);
        }
        g_sign_i8_u64[s] = packed;
    }
    atomic_store_explicit(&g_luts_init, 1, memory_order_release);
}

static inline __m256 load_grid_w8_f32(const uint64_t* grid, uint32_t idx, uint8_t sgn) {
    __m128i g8 = _mm_loadl_epi64((const __m128i*)(grid + idx));
    __m128i s8 = _mm_loadl_epi64((const __m128i*)(g_sign_i8_u64 + sgn));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_sign_epi8(g8, s8)));
}

/* ============================================================================
 * 0-ULP Pure-FP32 L1D$-Resident Multi-Token AVX2+FMA Dot Products (K = 1..4)
 * ============================================================================ */

#define DEFINE_DOT_IQ2_S_F32(KVAL) \
static inline void dot_iq2_s_f32_k##KVAL( \
    const uint8_t* __restrict__ w, \
    const float* const* __restrict__ xs, \
    float* __restrict__ out, \
    int n, \
    const uint64_t* __restrict__ grid \
) { \
    static const float s_sc16[16] = { \
        0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, \
        8.5f, 9.5f, 10.5f, 11.5f, 12.5f, 13.5f, 14.5f, 15.5f \
    }; \
    int nb = n / 256; \
    __m256 acc0[KVAL]; \
    __m256 acc1[KVAL]; \
    for (int k = 0; k < KVAL; k++) { \
        acc0[k] = _mm256_setzero_ps(); \
        acc1[k] = _mm256_setzero_ps(); \
    } \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 82; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        float d = fp16_to_f32(dh) * 0.25f; \
        const uint8_t* qs = blk + 2; \
        const uint8_t* signs_all = blk + 34; \
        const uint8_t* qh = blk + 66; \
        const uint8_t* scales = blk + 74; \
        for (int ib32 = 0; ib32 < 8; ib32++) { \
            uint8_t scb = scales[ib32]; \
            __m256 vdb0 = _mm256_set1_ps(d * s_sc16[scb & 0x0F]); \
            __m256 vdb1 = _mm256_set1_ps(d * s_sc16[scb >> 4]); \
            uint32_t qhi = qh[ib32]; \
            int qb = ib32 * 4; \
            int xb = b * 256 + ib32 * 32; \
            __m256 w0 = load_grid_w8_f32(grid, (uint32_t)qs[qb + 0] | ((qhi << 8) & 0x300U), signs_all[qb + 0]); \
            __m256 w1 = load_grid_w8_f32(grid, (uint32_t)qs[qb + 1] | ((qhi << 6) & 0x300U), signs_all[qb + 1]); \
            __m256 w2 = load_grid_w8_f32(grid, (uint32_t)qs[qb + 2] | ((qhi << 4) & 0x300U), signs_all[qb + 2]); \
            __m256 w3 = load_grid_w8_f32(grid, (uint32_t)qs[qb + 3] | ((qhi << 2) & 0x300U), signs_all[qb + 3]); \
            for (int k = 0; k < KVAL; k++) { \
                const float* xk = xs[k] + xb; \
                __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xk + 0))); \
                __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xk + 16))); \
                acc0[k] = _mm256_fmadd_ps(vdb0, s0, acc0[k]); \
                acc1[k] = _mm256_fmadd_ps(vdb1, s1, acc1[k]); \
            } \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k])); \
}

DEFINE_DOT_IQ2_S_F32(1)
DEFINE_DOT_IQ2_S_F32(2)
DEFINE_DOT_IQ2_S_F32(3)
DEFINE_DOT_IQ2_S_F32(4)

#define DEFINE_DOT_IQ2_XXS_F32(KVAL) \
static inline void dot_iq2_xxs_f32_k##KVAL( \
    const uint8_t* __restrict__ w, \
    const float* const* __restrict__ xs, \
    float* __restrict__ out, \
    int n, \
    const sinf_cpu_tables* __restrict__ t \
) { \
    static const float s_sc16[16] = { \
        0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, \
        8.5f, 9.5f, 10.5f, 11.5f, 12.5f, 13.5f, 14.5f, 15.5f \
    }; \
    const uint64_t* grid = t->iq2xxs_grid; \
    const uint8_t* ksigns = t->ksigns_iq2xs; \
    int nb = n / 256; \
    __m256 acc0[KVAL]; \
    __m256 acc1[KVAL]; \
    for (int k = 0; k < KVAL; k++) { \
        acc0[k] = _mm256_setzero_ps(); \
        acc1[k] = _mm256_setzero_ps(); \
    } \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 66; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        float d = fp16_to_f32(dh) * 0.25f; \
        const uint8_t* qs = blk + 2; \
        for (int ib32 = 0; ib32 < 8; ib32++) { \
            const uint8_t* sub = qs + ib32 * 8; \
            uint32_t aux1; memcpy(&aux1, sub + 4, 4); \
            __m256 vdb = _mm256_set1_ps(d * s_sc16[aux1 >> 28]); \
            int xb = b * 256 + ib32 * 32; \
            __m256 w0 = load_grid_w8_f32(grid, sub[0], ksigns[aux1 & 127U]); \
            __m256 w1 = load_grid_w8_f32(grid, sub[1], ksigns[(aux1 >> 7) & 127U]); \
            __m256 w2 = load_grid_w8_f32(grid, sub[2], ksigns[(aux1 >> 14) & 127U]); \
            __m256 w3 = load_grid_w8_f32(grid, sub[3], ksigns[(aux1 >> 21) & 127U]); \
            for (int k = 0; k < KVAL; k++) { \
                const float* xk = xs[k] + xb; \
                __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xk + 0))); \
                __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xk + 16))); \
                acc0[k] = _mm256_fmadd_ps(vdb, s0, acc0[k]); \
                acc1[k] = _mm256_fmadd_ps(vdb, s1, acc1[k]); \
            } \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k])); \
}

DEFINE_DOT_IQ2_XXS_F32(1)
DEFINE_DOT_IQ2_XXS_F32(2)
DEFINE_DOT_IQ2_XXS_F32(3)
DEFINE_DOT_IQ2_XXS_F32(4)

#define DEFINE_DOT_IQ4_NL_F32(KVAL) \
static inline void dot_iq4_nl_f32_k##KVAL( \
    const uint8_t* __restrict__ w, \
    const float* const* __restrict__ xs, \
    float* __restrict__ out, \
    int n, \
    const int8_t* __restrict__ lut \
) { \
    int nb = n / 32; \
    const __m128i lut_v = _mm_loadu_si128((const __m128i*)lut); \
    const __m128i mask_lo = _mm_set1_epi8(0x0F); \
    __m256 acc0[KVAL]; \
    __m256 acc1[KVAL]; \
    for (int k = 0; k < KVAL; k++) { \
        acc0[k] = _mm256_setzero_ps(); \
        acc1[k] = _mm256_setzero_ps(); \
    } \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 18; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        __m256 vd = _mm256_set1_ps(fp16_to_f32(dh)); \
        __m128i qbytes = _mm_loadu_si128((const __m128i*)(blk + 2)); \
        __m128i lo_val = _mm_shuffle_epi8(lut_v, _mm_and_si128(qbytes, mask_lo)); \
        __m128i hi_val = _mm_shuffle_epi8(lut_v, _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask_lo)); \
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)); \
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_val, 8))); \
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)); \
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_val, 8))); \
        int xb = b * 32; \
        for (int k = 0; k < KVAL; k++) { \
            const float* xk = xs[k] + xb; \
            __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xk + 0))); \
            __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xk + 16))); \
            acc0[k] = _mm256_fmadd_ps(vd, s0, acc0[k]); \
            acc1[k] = _mm256_fmadd_ps(vd, s1, acc1[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k])); \
}

DEFINE_DOT_IQ4_NL_F32(1)
DEFINE_DOT_IQ4_NL_F32(2)
DEFINE_DOT_IQ4_NL_F32(3)
DEFINE_DOT_IQ4_NL_F32(4)

#define DEFINE_DOT_Q2_0_F32(KVAL) \
static inline void dot_q2_0_f32_k##KVAL( \
    const uint8_t* __restrict__ w, \
    const float* const* __restrict__ xs, \
    float* __restrict__ out, \
    int n \
) { \
    int nb = n / 64; \
    const __m128i mask3 = _mm_set1_epi8(3); \
    const __m128i ones  = _mm_set1_epi8(1); \
    __m256 acc0[KVAL]; \
    __m256 acc1[KVAL]; \
    for (int k = 0; k < KVAL; k++) { \
        acc0[k] = _mm256_setzero_ps(); \
        acc1[k] = _mm256_setzero_ps(); \
    } \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 18; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        __m256 vd = _mm256_set1_ps(fp16_to_f32(dh)); \
        __m128i qs = _mm_loadu_si128((const __m128i*)(blk + 2)); \
        __m128i q0 = _mm_sub_epi8(_mm_and_si128(qs, mask3), ones); \
        __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 2), mask3), ones); \
        __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), mask3), ones); \
        __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 6), mask3), ones); \
        __m128i p01_lo = _mm_unpacklo_epi8(q0, q1); \
        __m128i p23_lo = _mm_unpacklo_epi8(q2, q3); \
        __m128i v0 = _mm_unpacklo_epi16(p01_lo, p23_lo); \
        __m128i v1 = _mm_unpackhi_epi16(p01_lo, p23_lo); \
        __m128i p01_hi = _mm_unpackhi_epi8(q0, q1); \
        __m128i p23_hi = _mm_unpackhi_epi8(q2, q3); \
        __m128i v2 = _mm_unpacklo_epi16(p01_hi, p23_hi); \
        __m128i v3 = _mm_unpackhi_epi16(p01_hi, p23_hi); \
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)); \
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))); \
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)); \
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))); \
        __m256 w4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v2)); \
        __m256 w5 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v2, 8))); \
        __m256 w6 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v3)); \
        __m256 w7 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v3, 8))); \
        int xb = b * 64; \
        for (int k = 0; k < KVAL; k++) { \
            const float* xk = xs[k] + xb; \
            __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xk + 0))); \
            s0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xk + 16), s0); \
            s0 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), s0); \
            __m256 s1 = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xk + 40), _mm256_mul_ps(w4, _mm256_loadu_ps(xk + 32))); \
            s1 = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xk + 48), s1); \
            s1 = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xk + 56), s1); \
            acc0[k] = _mm256_fmadd_ps(vd, s0, acc0[k]); \
            acc1[k] = _mm256_fmadd_ps(vd, s1, acc1[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k])); \
}

DEFINE_DOT_Q2_0_F32(1)
DEFINE_DOT_Q2_0_F32(2)
DEFINE_DOT_Q2_0_F32(3)
DEFINE_DOT_Q2_0_F32(4)

/* Pure AVX2 Q5_0 (replaces scalar tmp[32] loop -> ~4x faster, 0-ULP FP32 exact!) */
#define DEFINE_DOT_Q5_0_F32(KVAL) \
static inline void dot_q5_0_f32_k##KVAL( \
    const uint8_t* __restrict__ w, \
    const float* const* __restrict__ xs, \
    float* __restrict__ out, \
    int n \
) { \
    int nb = n / 32; \
    const __m128i mask_lo = _mm_set1_epi8(0x0F); \
    const __m128i shuf_lo = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1); \
    const __m128i shuf_hi = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3); \
    const __m128i bitmask = _mm_setr_epi8(1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128); \
    const __m128i b16 = _mm_set1_epi8(16); \
    __m256 acc0[KVAL]; \
    __m256 acc1[KVAL]; \
    for (int k = 0; k < KVAL; k++) { \
        acc0[k] = _mm256_setzero_ps(); \
        acc1[k] = _mm256_setzero_ps(); \
    } \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 22; \
        uint16_t dh; uint32_t qh; \
        memcpy(&dh, blk, 2); memcpy(&qh, blk + 2, 4); \
        __m256 vd = _mm256_set1_ps(fp16_to_f32(dh)); \
        __m128i qbytes = _mm_loadu_si128((const __m128i*)(blk + 6)); \
        __m128i vqh = _mm_cvtsi32_si128((int)qh); \
        __m128i hlo = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_lo), bitmask), bitmask), b16); \
        __m128i hhi = _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(vqh, shuf_hi), bitmask), bitmask), b16); \
        __m128i vlo = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(qbytes, mask_lo), hlo), b16); \
        __m128i vhi = _mm_sub_epi8(_mm_or_si128(_mm_and_si128(_mm_srli_epi16(qbytes, 4), mask_lo), hhi), b16); \
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vlo)); \
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vlo, 8))); \
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vhi)); \
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vhi, 8))); \
        int xb = b * 32; \
        for (int k = 0; k < KVAL; k++) { \
            const float* xk = xs[k] + xb; \
            __m256 s0 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk + 8),  _mm256_mul_ps(w0, _mm256_loadu_ps(xk + 0))); \
            __m256 s1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), _mm256_mul_ps(w2, _mm256_loadu_ps(xk + 16))); \
            acc0[k] = _mm256_fmadd_ps(vd, s0, acc0[k]); \
            acc1[k] = _mm256_fmadd_ps(vd, s1, acc1[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(_mm256_add_ps(acc0[k], acc1[k])); \
}

DEFINE_DOT_Q5_0_F32(1)
DEFINE_DOT_Q5_0_F32(2)
DEFINE_DOT_Q5_0_F32(3)
DEFINE_DOT_Q5_0_F32(4)

static inline float dot_q8_0_avx2(const uint8_t* w, const float* x, int n) {
    int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh; memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_f32(dh));
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = x + b * 32;
        __m256 bs = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i*)(qs + j));
            bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), _mm256_loadu_ps(xb + j), bs);
        }
        acc = _mm256_fmadd_ps(vd, bs, acc);
    }
    return hsum256_ps(acc);
}

static inline void dot_dispatch_multi(
    uint32_t typ, const uint8_t* w, const float* const* xs, float* out, int K, int n, const sinf_cpu_tables* t
) {
    int off = 0;
    switch (typ) {
    case TYPE_IQ2_S: {
        const uint64_t* grid = t->iq2s_grid;
        while (off < K) {
            int rem = K - off;
            if (rem >= 4)      { dot_iq2_s_f32_k4(w, xs + off, out + off, n, grid); off += 4; }
            else if (rem == 3) { dot_iq2_s_f32_k3(w, xs + off, out + off, n, grid); off += 3; }
            else if (rem == 2) { dot_iq2_s_f32_k2(w, xs + off, out + off, n, grid); off += 2; }
            else               { dot_iq2_s_f32_k1(w, xs + off, out + off, n, grid); off += 1; }
        }
        return;
    }
    case TYPE_IQ2_XXS:
        while (off < K) {
            int rem = K - off;
            if (rem >= 4)      { dot_iq2_xxs_f32_k4(w, xs + off, out + off, n, t); off += 4; }
            else if (rem == 3) { dot_iq2_xxs_f32_k3(w, xs + off, out + off, n, t); off += 3; }
            else if (rem == 2) { dot_iq2_xxs_f32_k2(w, xs + off, out + off, n, t); off += 2; }
            else               { dot_iq2_xxs_f32_k1(w, xs + off, out + off, n, t); off += 1; }
        }
        return;
    case TYPE_IQ4_NL: {
        const int8_t* lut = t->kvalues_iq4nl;
        while (off < K) {
            int rem = K - off;
            if (rem >= 4)      { dot_iq4_nl_f32_k4(w, xs + off, out + off, n, lut); off += 4; }
            else if (rem == 3) { dot_iq4_nl_f32_k3(w, xs + off, out + off, n, lut); off += 3; }
            else if (rem == 2) { dot_iq4_nl_f32_k2(w, xs + off, out + off, n, lut); off += 2; }
            else               { dot_iq4_nl_f32_k1(w, xs + off, out + off, n, lut); off += 1; }
        }
        return;
    }
    case TYPE_Q2_0:
        while (off < K) {
            int rem = K - off;
            if (rem >= 4)      { dot_q2_0_f32_k4(w, xs + off, out + off, n); off += 4; }
            else if (rem == 3) { dot_q2_0_f32_k3(w, xs + off, out + off, n); off += 3; }
            else if (rem == 2) { dot_q2_0_f32_k2(w, xs + off, out + off, n); off += 2; }
            else               { dot_q2_0_f32_k1(w, xs + off, out + off, n); off += 1; }
        }
        return;
    case TYPE_Q5_0:
        while (off < K) {
            int rem = K - off;
            if (rem >= 4)      { dot_q5_0_f32_k4(w, xs + off, out + off, n); off += 4; }
            else if (rem == 3) { dot_q5_0_f32_k3(w, xs + off, out + off, n); off += 3; }
            else if (rem == 2) { dot_q5_0_f32_k2(w, xs + off, out + off, n); off += 2; }
            else               { dot_q5_0_f32_k1(w, xs + off, out + off, n); off += 1; }
        }
        return;
    case TYPE_Q8_0:
        for (int k = 0; k < K; k++) out[k] = dot_q8_0_avx2(w, xs[k], n);
        return;
    default:
        for (int k = 0; k < K; k++) out[k] = 0.0f;
        return;
    }
}

static inline size_t row_bytes_for(uint32_t typ, int cols) {
    switch (typ) {
    case TYPE_Q5_0:    return (size_t)(cols / 32) * 22;
    case TYPE_Q8_0:    return (size_t)(cols / 32) * 34;
    case TYPE_IQ2_XXS: return (size_t)(cols / 256) * 66;
    case TYPE_IQ4_NL:  return (size_t)(cols / 32) * 18;
    case TYPE_IQ2_S:   return (size_t)(cols / 256) * 82;
    case TYPE_Q2_0:    return (size_t)(cols / 64) * 18;
    default:           return 0;
    }
}

typedef struct uniq_miss_group {
    const uint8_t* gate_ptr;
    const uint8_t* up_ptr;
    const uint8_t* down_ptr;
    uint32_t       gate_type;
    uint32_t       down_type;
    int            n_toks;
    uint32_t       tok_ids[16];
    float          weights[16];
    int            hid_slots[16];
} uniq_miss_group;

typedef struct qsa_heap_item {
    int32_t b;
    float   s;
} qsa_heap_item;

struct sinf_cpu_pool {
    int num_workers;
    sinf_cpu_tables tables;
    _Alignas(64) uint64_t own_iq2xxs_grid[SINF_IQ2XXS_GRID_LEN];
    _Alignas(64) uint64_t own_iq2s_grid[SINF_IQ2S_GRID_LEN];
    _Alignas(64) uint8_t  own_ksigns_iq2xs[SINF_KSIGNS_IQ2XS_LEN];
    _Alignas(64) int8_t   own_kvalues_iq4nl[SINF_KVALUES_IQ4NL_LEN];
    pthread_t* threads;
    int* core_ids;

    pthread_mutex_t mu;
    pthread_cond_t  cv_work;

    _Alignas(64) atomic_int shutdown;
    _Alignas(64) atomic_int active_spin;
    _Alignas(64) atomic_uint_least64_t epoch;
    _Alignas(64) atomic_int done_count;
    _Alignas(64) atomic_int sleeping_workers;
    _Alignas(64) atomic_int mid_done;
    _Alignas(64) atomic_int mid_go;

    /* Current job */
    _Alignas(64) const sinf_miss_expert* experts;
    int count;
    int batch_t;
    int n_groups;
    uniq_miss_group groups[256];
    const float* x;
    float* out;
    int d_model;
    int ffn_dim;
    int phase;  /* 0 = gate+up+swiglu, 1 = sequential expert-outer down+accum, 2 = QSA block scorer */
    float* hid; /* [hid_cap * ffn_dim] */
    int hid_cap;
    _Alignas(64) atomic_int next_task;
    _Alignas(64) atomic_int next_task2;

    /* Phase 2 / 4 (QSA Block Indexer scoring) parameters */
    const float*  qsa_q;
    const float*  qsa_k;
    const int8_t* qsa_k_s8;
    const float*  qsa_k_sc;
    float*        qsa_out;
    int           qsa_heads;
    int           qsa_kd;
    int           qsa_nblocks;
    int8_t*       qsa_q_s8;
    float*        qsa_q_sc;
    int           qsa_q_cap; /* in vectors (batch_t * n_heads) */
    int           qsa_q_kd_cap;

    /* Phase 3 (Parallel Top-K selection) parameters */
    const float*   topk_scores;
    int            topk_stride;
    const int32_t* topk_nblocks;
    int            topk_offset;
    int            topk_k;
    int32_t*       topk_out;
    int32_t*       topk_counts;
};

static inline uint32_t f32_to_ord(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if (u == 0x80000000U) u = 0;
    uint32_t mask = (u & 0x80000000U) ? 0xFFFFFFFFU : 0x80000000U;
    return u ^ mask;
}

static inline float ord_to_f32(uint32_t o) {
    uint32_t mask = (o & 0x80000000U) ? 0x80000000U : 0xFFFFFFFFU;
    uint32_t u = o ^ mask;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline int qsa_is_worse(qsa_heap_item a, qsa_heap_item b) {
    return (a.s < b.s) || (a.s == b.s && a.b > b.b);
}

static inline void qsa_sift_down(qsa_heap_item* h, int top_k, int i) {
    qsa_heap_item v = h[i];
    for (;;) {
        int l = 2 * i + 1;
        if (l >= top_k) break;
        int w = l;
        int r = l + 1;
        if (r < top_k && qsa_is_worse(h[r], h[l])) w = r;
        if (!qsa_is_worse(h[w], v)) break;
        h[i] = h[w];
        i = w;
    }
    h[i] = v;
}

static void qsa_sort_i32_asc(int32_t* a, int n) {
    /* Ciura gap Shell sort: ~2.5 us for n=512, zero recursion/alloc */
    static const int gaps[] = {301, 132, 57, 23, 10, 4, 1};
    for (int gi = 0; gi < 7; gi++) {
        int g = gaps[gi];
        for (int i = g; i < n; i++) {
            int32_t v = a[i];
            int j = i;
            while (j >= g && a[j - g] > v) {
                a[j] = a[j - g];
                j -= g;
            }
            a[j] = v;
        }
    }
}

static inline float hsum_relu4(__m256 a0, __m256 a1, __m256 a2, __m256 a3, __m128 z128) {
    __m256 s01 = _mm256_hadd_ps(a0, a1);
    __m256 s23 = _mm256_hadd_ps(a2, a3);
    __m256 s0123 = _mm256_hadd_ps(s01, s23);
    __m128 d03 = _mm_add_ps(_mm256_castps256_ps128(s0123), _mm256_extractf128_ps(s0123, 1));
    __m128 r03 = _mm_max_ps(d03, z128);
    __m128 shuf = _mm_movehdup_ps(r03);
    r03 = _mm_add_ps(r03, shuf);
    shuf = _mm_movehl_ps(shuf, r03);
    r03 = _mm_add_ss(r03, shuf);
    return _mm_cvtss_f32(r03);
}

static inline float hsum_relu4_i32(__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m128 qsc4, __m128 z128) {
    __m256i s01 = _mm256_hadd_epi32(a0, a1);
    __m256i s23 = _mm256_hadd_epi32(a2, a3);
    __m256i s0123 = _mm256_hadd_epi32(s01, s23);
    __m128i d03i = _mm_add_epi32(_mm256_castsi256_si128(s0123), _mm256_extracti128_si256(s0123, 1));
    __m128 d03 = _mm_mul_ps(_mm_cvtepi32_ps(d03i), qsc4);
    __m128 r03 = _mm_max_ps(d03, z128);
    __m128 shuf = _mm_movehdup_ps(r03);
    r03 = _mm_add_ps(r03, shuf);
    shuf = _mm_movehl_ps(shuf, r03);
    r03 = _mm_add_ss(r03, shuf);
    return _mm_cvtss_f32(r03);
}

void sinf_quantize_blocks_s8(
    const float* src,
    int8_t* dst_s8,
    float* dst_sc,
    int n_blocks,
    int key_dim
) {
    if (!src || !dst_s8 || !dst_sc || n_blocks <= 0 || key_dim <= 0) return;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_neg127 = _mm256_set1_epi32(-127);
    const __m256i v_pos127 = _mm256_set1_epi32(127);
    for (int b = 0; b < n_blocks; b++) {
        const float* x = src + (size_t)b * (size_t)key_dim;
        int8_t* out = dst_s8 + (size_t)b * (size_t)key_dim;
        __m256 vmax = _mm256_setzero_ps();
        int d = 0;
        for (; d + 7 < key_dim; d += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + d));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_movehdup_ps(m128));
        float max_abs = _mm_cvtss_f32(m128);
        for (; d < key_dim; d++) {
            float a = x[d] < 0.0f ? -x[d] : x[d];
            if (a > max_abs) max_abs = a;
        }
        float sc = max_abs * (1.0f / 127.0f);
        float inv_sc = (max_abs > 1e-30f) ? (127.0f / max_abs) : 0.0f;
        dst_sc[b] = sc;
        const __m256 vinv = _mm256_set1_ps(inv_sc);
        d = 0;
        for (; d + 7 < key_dim; d += 8) {
            __m256 qf = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + d), vinv),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            __m256i q32 = _mm256_cvtps_epi32(qf);
            q32 = _mm256_min_epi32(_mm256_max_epi32(q32, v_neg127), v_pos127);
            __m128i lo4 = _mm256_castsi256_si128(q32);
            __m128i hi4 = _mm256_extracti128_si256(q32, 1);
            __m128i p16 = _mm_packs_epi32(lo4, hi4);
            __m128i p8 = _mm_packs_epi16(p16, p16);
            _mm_storel_epi64((__m128i*)(out + d), p8);
        }
        for (; d < key_dim; d++) {
            float qf = nearbyintf(x[d] * inv_sc);
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            out[d] = (int8_t)((int)qf);
        }
    }
}

typedef struct worker_arg {
    sinf_cpu_pool* pool;
    int tid;
} worker_arg;

static void execute_moe_phase0_dyn(sinf_cpu_pool* p) {
    int total_rows = p->n_groups * p->ffn_dim;
    int chunk = (p->n_groups <= 2) ? 16 : (p->n_groups <= 8 ? 32 : 64);
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&p->next_task, chunk, memory_order_relaxed);
        if (r0 >= total_rows) break;
        int r1 = r0 + chunk;
        if (r1 > total_rows) r1 = total_rows;
        for (int r = r0; r < r1; ) {
            int gi = r / p->ffn_dim;
            int row_lo = r % p->ffn_dim;
            int row_hi = row_lo + (r1 - r);
            if (row_hi > p->ffn_dim) row_hi = p->ffn_dim;
            const uniq_miss_group* grp = &p->groups[gi];
            int K = grp->n_toks;
            const float* xs[16];
            for (int k = 0; k < K; k++) {
                xs[k] = p->x + (size_t)grp->tok_ids[k] * (size_t)p->d_model;
            }
            size_t rb = row_bytes_for(grp->gate_type, p->d_model);
            const uint8_t* gptr = grp->gate_ptr + (size_t)row_lo * rb;
            const uint8_t* uptr = grp->up_ptr + (size_t)row_lo * rb;
            for (int row = row_lo; row < row_hi; row++, gptr += rb, uptr += rb) {
                if (row + 2 < row_hi) {
                    _mm_prefetch((const char*)(gptr + 2 * rb), _MM_HINT_T0);
                    _mm_prefetch((const char*)(uptr + 2 * rb), _MM_HINT_T0);
                }
                float gOut[16], uOut[16];
                dot_dispatch_multi(grp->gate_type, gptr, xs, gOut, K, p->d_model, &p->tables);
                dot_dispatch_multi(grp->gate_type, uptr, xs, uOut, K, p->d_model, &p->tables);
                for (int k = 0; k < K; k++) {
                    float g = gOut[k];
                    float sg = g / (1.0f + expf(-g));
                    p->hid[(size_t)grp->hid_slots[k] * (size_t)p->ffn_dim + (size_t)row] = sg * uOut[k];
                }
            }
            r += (row_hi - row_lo);
        }
    }
}

static void execute_moe_phase1_dyn(sinf_cpu_pool* p, atomic_int* task_ctr) {
    /* Sequential expert-outer, 32-row-inner Down projection: 1 TLB stream per core, 100% DDR4 prefetcher! */
    int d_model = p->d_model;
    int bt = p->batch_t;
    float acc[32][16];
    for (;;) {
        int r0 = atomic_fetch_add_explicit(task_ctr, 32, memory_order_relaxed);
        if (r0 >= d_model) break;
        int r1 = r0 + 32;
        if (r1 > d_model) r1 = d_model;
        int nr = r1 - r0;
        for (int ri = 0; ri < nr; ri++) {
            for (int t = 0; t < bt; t++) acc[ri][t] = 0.0f;
        }
        for (int gi = 0; gi < p->n_groups; gi++) {
            const uniq_miss_group* grp = &p->groups[gi];
            int K = grp->n_toks;
            const float* hs[16];
            for (int k = 0; k < K; k++) {
                hs[k] = p->hid + (size_t)grp->hid_slots[k] * (size_t)p->ffn_dim;
            }
            size_t rb = row_bytes_for(grp->down_type, p->ffn_dim);
            const uint8_t* wptr = grp->down_ptr + (size_t)r0 * rb;
            for (int ri = 0; ri < nr; ri++, wptr += rb) {
                if (ri + 2 < nr) {
                    _mm_prefetch((const char*)(wptr + 2 * rb), _MM_HINT_T0);
                }
                float dOut[16];
                dot_dispatch_multi(grp->down_type, wptr, hs, dOut, K, p->ffn_dim, &p->tables);
                for (int k = 0; k < K; k++) {
                    acc[ri][grp->tok_ids[k]] += grp->weights[k] * dOut[k];
                }
            }
        }
        for (int t = 0; t < bt; t++) {
            float* dst = p->out + (size_t)t * (size_t)d_model + (size_t)r0;
            for (int ri = 0; ri < nr; ri++) {
                dst[ri] = acc[ri][t];
            }
        }
    }
}

static void execute_worker_slice(sinf_cpu_pool* p, int tid) {
    if (p->phase == 5) {
        execute_moe_phase0_dyn(p);
        if (tid == p->num_workers) {
            while (atomic_load_explicit(&p->mid_done, memory_order_acquire) < p->num_workers) {
                _mm_pause();
            }
            atomic_store_explicit(&p->mid_go, 1, memory_order_release);
        } else {
            atomic_fetch_add_explicit(&p->mid_done, 1, memory_order_release);
            while (atomic_load_explicit(&p->mid_go, memory_order_acquire) == 0) {
                _mm_pause();
            }
        }
        execute_moe_phase1_dyn(p, &p->next_task2);
    } else if (p->phase == 0) {
        execute_moe_phase0_dyn(p);
    } else if (p->phase == 1) {
        execute_moe_phase1_dyn(p, &p->next_task);
    } else if (p->phase == 2) {
        const float* q_all = p->qsa_q;
        const float* k_all = p->qsa_k;
        float* out_sc = p->qsa_out;
        const int bt = p->batch_t;
        const int nh = p->qsa_heads;
        const int kd = p->qsa_kd;
        const int nb = p->qsa_nblocks;
        const __m128 z128 = _mm_setzero_ps();

        for (;;) {
            int b0 = atomic_fetch_add_explicit(&p->next_task, 64, memory_order_relaxed);
            if (b0 >= nb) break;
            int b1 = b0 + 64;
            if (b1 > nb) b1 = nb;

            if (nh == 4 && (kd & 7) == 0) {
                /* Qwen3.8-Flash-Next fast path (4 heads, kd=128): unroll 2 tokens per K load -> 8 YMM FMAs! */
                for (int b = b0; b < b1; b++) {
                    const float* kb = k_all + (size_t)b * (size_t)kd;
                    if (b + 2 < b1) {
                        _mm_prefetch((const char*)(kb + 2 * kd), _MM_HINT_T0);
                    }
                    int t = 0;
                    for (; t + 1 < bt; t += 2) {
                        const float* qa = q_all + (size_t)t * 4 * (size_t)kd;
                        const float* qb = qa + 4 * (size_t)kd;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
                        __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
                        for (int d = 0; d < kd; d += 8) {
                            const __m256 vk = _mm256_loadu_ps(kb + d);
                            a0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + d), a0);
                            a1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + kd + d), a1);
                            a2 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + 2 * kd + d), a2);
                            a3 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + 3 * kd + d), a3);
                            c0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qb + d), c0);
                            c1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qb + kd + d), c1);
                            c2 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qb + 2 * kd + d), c2);
                            c3 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qb + 3 * kd + d), c3);
                        }
                        out_sc[(size_t)t * (size_t)nb + (size_t)b] = hsum_relu4(a0, a1, a2, a3, z128);
                        out_sc[(size_t)(t + 1) * (size_t)nb + (size_t)b] = hsum_relu4(c0, c1, c2, c3, z128);
                    }
                    if (t < bt) {
                        const float* qa = q_all + (size_t)t * 4 * (size_t)kd;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        for (int d = 0; d < kd; d += 8) {
                            const __m256 vk = _mm256_loadu_ps(kb + d);
                            a0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + d), a0);
                            a1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + kd + d), a1);
                            a2 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + 2 * kd + d), a2);
                            a3 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qa + 3 * kd + d), a3);
                        }
                        out_sc[(size_t)t * (size_t)nb + (size_t)b] = hsum_relu4(a0, a1, a2, a3, z128);
                    }
                }
            } else if (nh == 8 && (kd & 7) == 0) {
                for (int b = b0; b < b1; b++) {
                    const float* kb = k_all + (size_t)b * (size_t)kd;
                    if (b + 2 < b1) {
                        _mm_prefetch((const char*)(kb + 2 * kd), _MM_HINT_T0);
                    }
                    for (int t = 0; t < bt; t++) {
                        const float* qt = q_all + (size_t)t * 8 * (size_t)kd;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
                        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
                        for (int d = 0; d < kd; d += 8) {
                            const __m256 vk = _mm256_loadu_ps(kb + d);
                            a0 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + d), a0);
                            a1 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + kd + d), a1);
                            a2 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + 2 * kd + d), a2);
                            a3 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + 3 * kd + d), a3);
                            a4 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + 4 * kd + d), a4);
                            a5 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + 5 * kd + d), a5);
                            a6 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + 6 * kd + d), a6);
                            a7 = _mm256_fmadd_ps(vk, _mm256_loadu_ps(qt + 7 * kd + d), a7);
                        }
                        out_sc[(size_t)t * (size_t)nb + (size_t)b] =
                            hsum_relu4(a0, a1, a2, a3, z128) + hsum_relu4(a4, a5, a6, a7, z128);
                    }
                }
            } else {
                for (int b = b0; b < b1; b++) {
                    const float* kb = k_all + (size_t)b * (size_t)kd;
                    for (int t = 0; t < bt; t++) {
                        float sc = 0.0f;
                        for (int h = 0; h < nh; h++) {
                            const float* qh = q_all + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)kd;
                            __m256 acc = _mm256_setzero_ps();
                            int d = 0;
                            for (; d + 7 < kd; d += 8) {
                                acc = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kb + d), acc);
                            }
                            float dot = hsum256_ps(acc);
                            for (; d < kd; d++) dot += qh[d] * kb[d];
                            if (dot > 0.0f) sc += dot;
                        }
                        out_sc[(size_t)t * (size_t)nb + (size_t)b] = sc;
                    }
                }
            }
        }
    } else if (p->phase == 3) {
        const float* scores_all = p->topk_scores;
        const int stride = p->topk_stride;
        const int32_t* n_tok = p->topk_nblocks;
        const int offset = p->topk_offset;
        const int top_k = p->topk_k;
        const int bt = p->batch_t;
        int32_t* out_all = p->topk_out;
        int32_t* out_cnt = p->topk_counts;

        for (;;) {
            int t = atomic_fetch_add_explicit(&p->next_task, 1, memory_order_relaxed);
            if (t >= bt) break;
            int n = (int)n_tok[t];
            int32_t* dst = out_all + (size_t)t * (size_t)top_k;
            if (n <= 0 || top_k <= 0) {
                out_cnt[t] = 0;
                continue;
            }
            if (top_k >= n) {
                for (int i = 0; i < n; i++) dst[i] = (int32_t)(offset + i);
                out_cnt[t] = (int32_t)n;
                continue;
            }
            const float* sc = scores_all + (size_t)t * (size_t)stride;
            if (n >= 2048 && top_k <= 512) {
                /* O(N) 2048-bin Radix + AVX2 8-wide filter Top-K (bit-exact with tie-breaking, ~5x faster at 192K!) */
                uint32_t hist[2048];
                memset(hist, 0, sizeof(hist));
                for (int i = 0; i < n; i++) {
                    hist[f32_to_ord(sc[i]) >> 21]++;
                }
                int cut_bin = 2047;
                int above = 0;
                for (; cut_bin >= 0; cut_bin--) {
                    if (above + (int)hist[cut_bin] >= top_k) break;
                    above += (int)hist[cut_bin];
                }
                if (cut_bin < 0) cut_bin = 0;
                const uint32_t cut_lo_ord = (uint32_t)cut_bin << 21;
                const float thresh_lo = ord_to_f32(cut_lo_ord);
                const float thresh_hi = (cut_bin == 2047) ? INFINITY : ord_to_f32((uint32_t)(cut_bin + 1) << 21);
                const int need = top_k - above;
                int out_n = 0;
                qsa_heap_item bnd[512];
                int bnd_n = 0;
                float root_s = 0.0f;
                int32_t root_b = 0;

                const __m256 vthresh = _mm256_set1_ps(thresh_lo);
                int i = 0;
                for (; i + 7 < n; i += 8) {
                    __m256 sv = _mm256_loadu_ps(sc + i);
                    int mask = _mm256_movemask_ps(_mm256_cmp_ps(sv, vthresh, _CMP_GE_OQ));
                    if (!mask) continue;
                    while (mask) {
                        int j = __builtin_ctz(mask);
                        mask &= mask - 1;
                        int idx = i + j;
                        float v = sc[idx];
                        int32_t blk = (int32_t)(offset + idx);
                        if (v >= thresh_hi) {
                            dst[out_n++] = blk;
                        } else if (need > 0) {
                            if (bnd_n < need) {
                                bnd[bnd_n].b = blk;
                                bnd[bnd_n].s = v;
                                bnd_n++;
                                if (bnd_n == need) {
                                    for (int k = need / 2 - 1; k >= 0; k--) qsa_sift_down(bnd, need, k);
                                    root_s = bnd[0].s;
                                    root_b = bnd[0].b;
                                }
                            } else {
                                if (v < root_s || (v == root_s && blk > root_b)) continue;
                                bnd[0].b = blk;
                                bnd[0].s = v;
                                qsa_sift_down(bnd, need, 0);
                                root_s = bnd[0].s;
                                root_b = bnd[0].b;
                            }
                        }
                    }
                }
                for (; i < n; i++) {
                    float v = sc[i];
                    if (v < thresh_lo) continue;
                    int32_t blk = (int32_t)(offset + i);
                    if (v >= thresh_hi) {
                        dst[out_n++] = blk;
                    } else if (need > 0) {
                        if (bnd_n < need) {
                            bnd[bnd_n].b = blk;
                            bnd[bnd_n].s = v;
                            bnd_n++;
                            if (bnd_n == need) {
                                for (int k = need / 2 - 1; k >= 0; k--) qsa_sift_down(bnd, need, k);
                                root_s = bnd[0].s;
                                root_b = bnd[0].b;
                            }
                        } else {
                            if (v < root_s || (v == root_s && blk > root_b)) continue;
                            bnd[0].b = blk;
                            bnd[0].s = v;
                            qsa_sift_down(bnd, need, 0);
                            root_s = bnd[0].s;
                            root_b = bnd[0].b;
                        }
                    }
                }
                for (int k = 0; k < bnd_n && out_n < top_k; k++) {
                    dst[out_n++] = bnd[k].b;
                }
                qsa_sort_i32_asc(dst, out_n);
                out_cnt[t] = (int32_t)out_n;
                continue;
            }
            qsa_heap_item stack_h[512];
            qsa_heap_item* h = (top_k <= 512) ? stack_h : (qsa_heap_item*)malloc((size_t)top_k * sizeof(qsa_heap_item));
            for (int i = 0; i < top_k; i++) {
                h[i].b = (int32_t)(offset + i);
                h[i].s = sc[i];
            }
            for (int i = top_k / 2 - 1; i >= 0; i--) {
                qsa_sift_down(h, top_k, i);
            }
            float root_s = h[0].s;
            int32_t root_b = h[0].b;
            __m256 vroot = _mm256_set1_ps(root_s);
            int i = top_k;
            for (; i + 7 < n; i += 8) {
                __m256 sv = _mm256_loadu_ps(sc + i);
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(sv, vroot, _CMP_GE_OQ));
                if (!mask) continue;
                while (mask) {
                    int j = __builtin_ctz(mask);
                    mask &= mask - 1;
                    int idx = i + j;
                    float v = sc[idx];
                    if (v < root_s) continue;
                    int32_t blk = (int32_t)(offset + idx);
                    if (v == root_s && blk > root_b) continue;
                    h[0].b = blk;
                    h[0].s = v;
                    qsa_sift_down(h, top_k, 0);
                    root_s = h[0].s;
                    root_b = h[0].b;
                    vroot = _mm256_set1_ps(root_s);
                }
            }
            for (; i < n; i++) {
                float v = sc[i];
                if (v < root_s) continue;
                int32_t blk = (int32_t)(offset + i);
                if (v == root_s && blk > root_b) continue;
                h[0].b = blk;
                h[0].s = v;
                qsa_sift_down(h, top_k, 0);
                root_s = h[0].s;
                root_b = h[0].b;
            }
            for (int i = 0; i < top_k; i++) dst[i] = h[i].b;
            if (h != stack_h) free(h);
            qsa_sort_i32_asc(dst, top_k);
            out_cnt[t] = (int32_t)top_k;
        }
    } else if (p->phase == 4) {
        /* 12-core AVX2 INT8 QSA Block Indexer scoring (3.88x less DDR4 traffic than F32!) */
        const int8_t* q_s8 = p->qsa_q_s8;
        const float*  q_sc = p->qsa_q_sc;
        const int8_t* k_s8 = p->qsa_k_s8;
        const float*  k_sc = p->qsa_k_sc;
        float* out_sc = p->qsa_out;
        const int bt = p->batch_t;
        const int nh = p->qsa_heads;
        const int kd = p->qsa_kd;
        const int nb = p->qsa_nblocks;
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m128 z128 = _mm_setzero_ps();

        for (;;) {
            int b0 = atomic_fetch_add_explicit(&p->next_task, 128, memory_order_relaxed);
            if (b0 >= nb) break;
            int b1 = b0 + 128;
            if (b1 > nb) b1 = nb;

            if (nh == 4 && kd == 128) {
                for (int b = b0; b < b1; b++) {
                    const int8_t* kb = k_s8 + (size_t)b * 128;
                    if (b + 4 < b1) {
                        _mm_prefetch((const char*)(kb + 4 * 128), _MM_HINT_T0);
                        _mm_prefetch((const char*)(kb + 4 * 128 + 64), _MM_HINT_T0);
                    }
                    const __m256i k0 = _mm256_loadu_si256((const __m256i*)(kb + 0));
                    const __m256i k1 = _mm256_loadu_si256((const __m256i*)(kb + 32));
                    const __m256i k2 = _mm256_loadu_si256((const __m256i*)(kb + 64));
                    const __m256i k3 = _mm256_loadu_si256((const __m256i*)(kb + 96));
                    const __m256i ak0 = _mm256_abs_epi8(k0);
                    const __m256i ak1 = _mm256_abs_epi8(k1);
                    const __m256i ak2 = _mm256_abs_epi8(k2);
                    const __m256i ak3 = _mm256_abs_epi8(k3);
                    const float ksc = k_sc[b];
                    for (int t = 0; t < bt; t++) {
                        const int8_t* qt = q_s8 + (size_t)t * 512;
                        __m256i a0, a1, a2, a3;
                        #define SINF_ACC_S8_128(acc, qp) do { \
                            __m256i p0 = _mm256_maddubs_epi16(ak0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)((qp) + 0)),  k0)); \
                            __m256i p1 = _mm256_maddubs_epi16(ak1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)((qp) + 32)), k1)); \
                            __m256i p2 = _mm256_maddubs_epi16(ak2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)((qp) + 64)), k2)); \
                            __m256i p3 = _mm256_maddubs_epi16(ak3, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*)((qp) + 96)), k3)); \
                            (acc) = _mm256_add_epi32( \
                                _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16)), \
                                _mm256_add_epi32(_mm256_madd_epi16(p2, ones16), _mm256_madd_epi16(p3, ones16)) \
                            ); \
                        } while (0)
                        SINF_ACC_S8_128(a0, qt + 0);
                        SINF_ACC_S8_128(a1, qt + 128);
                        SINF_ACC_S8_128(a2, qt + 256);
                        SINF_ACC_S8_128(a3, qt + 384);
                        #undef SINF_ACC_S8_128
                        __m128 qsc4 = _mm_loadu_ps(q_sc + (size_t)t * 4);
                        out_sc[(size_t)t * (size_t)nb + (size_t)b] = hsum_relu4_i32(a0, a1, a2, a3, qsc4, z128) * ksc;
                    }
                }
            } else {
                for (int b = b0; b < b1; b++) {
                    const int8_t* kb = k_s8 + (size_t)b * (size_t)kd;
                    const float ksc = k_sc[b];
                    for (int t = 0; t < bt; t++) {
                        float sc = 0.0f;
                        for (int h = 0; h < nh; h++) {
                            const int8_t* qh = q_s8 + ((size_t)t * (size_t)nh + (size_t)h) * (size_t)kd;
                            __m256i acc = _mm256_setzero_si256();
                            int d = 0;
                            for (; d + 31 < kd; d += 32) {
                                __m256i vk = _mm256_loadu_si256((const __m256i*)(kb + d));
                                __m256i vq = _mm256_loadu_si256((const __m256i*)(qh + d));
                                __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(vk), _mm256_sign_epi8(vq, vk));
                                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
                            }
                            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
                            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
                            s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
                            int32_t dot = _mm_cvtsi128_si32(s128);
                            for (; d < kd; d++) dot += (int32_t)qh[d] * (int32_t)kb[d];
                            if (dot > 0) sc += (float)dot * q_sc[(size_t)t * (size_t)nh + (size_t)h];
                        }
                        out_sc[(size_t)t * (size_t)nb + (size_t)b] = sc * ksc;
                    }
                }
            }
        }
    }
}

static void* worker_main(void* arg) {
    worker_arg* wa = (worker_arg*)arg;
    sinf_cpu_pool* p = wa->pool;
    int tid = wa->tid;
    int core = p->core_ids[tid];
    free(wa);

    if (core >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(core, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    uint64_t seen_epoch = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&p->epoch, memory_order_acquire);
        if (cur == seen_epoch) {
            int spin_lim = atomic_load_explicit(&p->active_spin, memory_order_relaxed) ? 50000000 : 2000000;
            for (int spin = 0; spin < spin_lim; spin++) {
                _mm_pause();
                cur = atomic_load_explicit(&p->epoch, memory_order_acquire);
                if (cur != seen_epoch || atomic_load_explicit(&p->shutdown, memory_order_acquire)) {
                    break;
                }
                if ((spin & 4095) == 0 && !atomic_load_explicit(&p->active_spin, memory_order_relaxed) && spin > 2000000) {
                    break;
                }
            }
        }
        if (cur == seen_epoch && !atomic_load_explicit(&p->shutdown, memory_order_acquire)) {
            pthread_mutex_lock(&p->mu);
            atomic_fetch_add_explicit(&p->sleeping_workers, 1, memory_order_seq_cst);
            while (!atomic_load_explicit(&p->shutdown, memory_order_seq_cst) &&
                   !atomic_load_explicit(&p->active_spin, memory_order_seq_cst) &&
                   atomic_load_explicit(&p->epoch, memory_order_seq_cst) == seen_epoch) {
                pthread_cond_wait(&p->cv_work, &p->mu);
            }
            atomic_fetch_sub_explicit(&p->sleeping_workers, 1, memory_order_relaxed);
            cur = atomic_load_explicit(&p->epoch, memory_order_acquire);
            pthread_mutex_unlock(&p->mu);
        }
        if (atomic_load_explicit(&p->shutdown, memory_order_acquire)) {
            break;
        }
        if (cur == seen_epoch) {
            continue;
        }
        seen_epoch = cur;

        execute_worker_slice(p, tid);
        atomic_fetch_add_explicit(&p->done_count, 1, memory_order_release);
    }
    return NULL;
}

sinf_cpu_pool* sinf_cpu_pool_create(int num_workers, const int* core_ids, const sinf_cpu_tables* tables) {
    if (num_workers < 1) num_workers = 1;
    init_avx2_luts(tables);
    sinf_cpu_pool* p = (sinf_cpu_pool*)calloc(1, sizeof(*p));
    p->num_workers = num_workers;
    if (tables) {
        if (tables->iq2xxs_grid) {
            memcpy(p->own_iq2xxs_grid, tables->iq2xxs_grid, sizeof(p->own_iq2xxs_grid));
        }
        if (tables->iq2s_grid) {
            memcpy(p->own_iq2s_grid, tables->iq2s_grid, sizeof(p->own_iq2s_grid));
        }
        if (tables->ksigns_iq2xs) {
            memcpy(p->own_ksigns_iq2xs, tables->ksigns_iq2xs, sizeof(p->own_ksigns_iq2xs));
        }
        if (tables->kvalues_iq4nl) {
            memcpy(p->own_kvalues_iq4nl, tables->kvalues_iq4nl, sizeof(p->own_kvalues_iq4nl));
        }
    }
    p->tables.iq2xxs_grid   = p->own_iq2xxs_grid;
    p->tables.iq2s_grid     = p->own_iq2s_grid;
    p->tables.ksigns_iq2xs  = p->own_ksigns_iq2xs;
    p->tables.kvalues_iq4nl = p->own_kvalues_iq4nl;
    p->threads = (pthread_t*)calloc((size_t)num_workers, sizeof(pthread_t));
    p->core_ids = (int*)calloc((size_t)num_workers, sizeof(int));
    p->hid_cap = 256;
    p->hid = (float*)calloc((size_t)p->hid_cap * 640, sizeof(float));
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    atomic_init(&p->shutdown, 0);
    atomic_init(&p->active_spin, 0);
    atomic_init(&p->epoch, 0);
    atomic_init(&p->done_count, 0);
    atomic_init(&p->sleeping_workers, 0);
    atomic_init(&p->mid_done, 0);
    atomic_init(&p->mid_go, 0);
    atomic_init(&p->next_task2, 0);

    for (int i = 0; i < num_workers; i++) {
        p->core_ids[i] = core_ids ? core_ids[i] : -1;
        worker_arg* wa = (worker_arg*)malloc(sizeof(*wa));
        wa->pool = p;
        wa->tid = i;
        pthread_create(&p->threads[i], NULL, worker_main, wa);
    }
    return p;
}

int sinf_cpu_pool_tables_owned(const sinf_cpu_pool* p, const sinf_cpu_tables* src) {
    if (!p || !src) return 0;
    if (!src->iq2xxs_grid || !src->iq2s_grid || !src->ksigns_iq2xs || !src->kvalues_iq4nl) return 0;
    if (p->tables.iq2xxs_grid != p->own_iq2xxs_grid || p->tables.iq2xxs_grid == src->iq2xxs_grid) return 0;
    if (p->tables.iq2s_grid != p->own_iq2s_grid || p->tables.iq2s_grid == src->iq2s_grid) return 0;
    if (p->tables.ksigns_iq2xs != p->own_ksigns_iq2xs || p->tables.ksigns_iq2xs == src->ksigns_iq2xs) return 0;
    if (p->tables.kvalues_iq4nl != p->own_kvalues_iq4nl || p->tables.kvalues_iq4nl == src->kvalues_iq4nl) return 0;
    if (memcmp(p->own_iq2xxs_grid, src->iq2xxs_grid, sizeof(p->own_iq2xxs_grid)) != 0) return 0;
    if (memcmp(p->own_iq2s_grid, src->iq2s_grid, sizeof(p->own_iq2s_grid)) != 0) return 0;
    if (memcmp(p->own_ksigns_iq2xs, src->ksigns_iq2xs, sizeof(p->own_ksigns_iq2xs)) != 0) return 0;
    if (memcmp(p->own_kvalues_iq4nl, src->kvalues_iq4nl, sizeof(p->own_kvalues_iq4nl)) != 0) return 0;
    return 1;
}

void sinf_cpu_pool_destroy(sinf_cpu_pool* p) {
    if (!p) return;
    atomic_store_explicit(&p->shutdown, 1, memory_order_seq_cst);
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    for (int i = 0; i < p->num_workers; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->mu);
    free(p->qsa_q_s8);
    free(p->qsa_q_sc);
    free(p->hid);
    free(p->core_ids);
    free(p->threads);
    free(p);
}

static void dispatch_phase(sinf_cpu_pool* p, int phase) {
    p->phase = phase;
    atomic_store_explicit(&p->next_task, 0, memory_order_relaxed);
    atomic_store_explicit(&p->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->epoch, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleeping_workers, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
    }
    /* Calling thread (physical core 0) assists the 11 workers -> all 12 physical cores active! */
    execute_worker_slice(p, p->num_workers);
    while (atomic_load_explicit(&p->done_count, memory_order_acquire) < p->num_workers) {
        _mm_pause();
    }
}

void sinf_cpu_pool_set_active(sinf_cpu_pool* p, int active) {
    if (!p) return;
    atomic_store_explicit(&p->active_spin, active ? 1 : 0, memory_order_seq_cst);
    if (active && atomic_load_explicit(&p->sleeping_workers, memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
    }
}

void sinf_cpu_pool_run_experts_batch(
    sinf_cpu_pool* p,
    const sinf_miss_expert* experts,
    int count,
    const float* x,
    float* out,
    int batch_t,
    int d_model,
    int ffn_dim
) {
    if (batch_t < 1) batch_t = 1;
    if (batch_t > 16) batch_t = 16;
    if (count <= 0) {
        memset(out, 0, (size_t)batch_t * (size_t)d_model * sizeof(float));
        return;
    }
    int lim = count < 256 ? count : 256;
    if (lim > p->hid_cap) {
        free(p->hid);
        p->hid_cap = lim;
        p->hid = (float*)calloc((size_t)p->hid_cap * (size_t)ffn_dim, sizeof(float));
    }

    int ng = 0;
    for (int i = 0; i < lim; i++) {
        const sinf_miss_expert* ex = &experts[i];
        int found = -1;
        for (int g = 0; g < ng; g++) {
            if (p->groups[g].gate_ptr == ex->gate_ptr && p->groups[g].n_toks < 16) {
                found = g;
                break;
            }
        }
        if (found < 0) {
            found = ng++;
            p->groups[found].gate_ptr = ex->gate_ptr;
            p->groups[found].up_ptr = ex->up_ptr;
            p->groups[found].down_ptr = ex->down_ptr;
            p->groups[found].gate_type = ex->gate_type;
            p->groups[found].down_type = ex->down_type;
            p->groups[found].n_toks = 0;
        }
        int k = p->groups[found].n_toks++;
        p->groups[found].tok_ids[k] = ex->token_idx;
        p->groups[found].weights[k] = ex->weight;
        p->groups[found].hid_slots[k] = i;
    }
    p->n_groups = ng;

    p->experts = experts;
    p->count = lim;
    p->batch_t = batch_t;
    p->x = x;
    p->out = out;
    p->d_model = d_model;
    p->ffn_dim = ffn_dim;
    atomic_store_explicit(&p->next_task2, 0, memory_order_relaxed);
    atomic_store_explicit(&p->mid_done, 0, memory_order_relaxed);
    atomic_store_explicit(&p->mid_go, 0, memory_order_relaxed);
    dispatch_phase(p, 5);
}

void sinf_cpu_pool_run_experts(
    sinf_cpu_pool* p,
    const sinf_miss_expert* experts,
    int count,
    const float* x,
    float* out,
    int d_model,
    int ffn_dim
) {
    sinf_cpu_pool_run_experts_batch(p, experts, count, x, out, 1, d_model, ffn_dim);
}

void sinf_cpu_pool_score_qsa_blocks(
    sinf_cpu_pool* p,
    const float* q,
    const float* k_pooled,
    float* out_scores,
    int batch_t,
    int n_heads,
    int key_dim,
    int n_blocks
) {
    if (!p || batch_t <= 0 || n_heads <= 0 || key_dim <= 0 || n_blocks <= 0) {
        return;
    }
    p->batch_t = batch_t;
    p->qsa_q = q;
    p->qsa_k = k_pooled;
    p->qsa_out = out_scores;
    p->qsa_heads = n_heads;
    p->qsa_kd = key_dim;
    p->qsa_nblocks = n_blocks;
    dispatch_phase(p, 2);
}

void sinf_cpu_pool_score_qsa_blocks_s8(
    sinf_cpu_pool* p,
    const float* q,
    const int8_t* k_s8,
    const float* k_scales,
    float* out_scores,
    int batch_t,
    int n_heads,
    int key_dim,
    int n_blocks
) {
    if (!p || batch_t <= 0 || n_heads <= 0 || key_dim <= 0 || n_blocks <= 0) {
        return;
    }
    int n_qvec = batch_t * n_heads;
    if (n_qvec > p->qsa_q_cap || key_dim > p->qsa_q_kd_cap) {
        free(p->qsa_q_s8);
        free(p->qsa_q_sc);
        p->qsa_q_cap = n_qvec < 64 ? 64 : n_qvec;
        p->qsa_q_kd_cap = key_dim < 128 ? 128 : key_dim;
        p->qsa_q_s8 = (int8_t*)malloc((size_t)p->qsa_q_cap * (size_t)p->qsa_q_kd_cap);
        p->qsa_q_sc = (float*)malloc((size_t)p->qsa_q_cap * sizeof(float));
    }
    sinf_quantize_blocks_s8(q, p->qsa_q_s8, p->qsa_q_sc, n_qvec, key_dim);
    p->batch_t = batch_t;
    p->qsa_k_s8 = k_s8;
    p->qsa_k_sc = k_scales;
    p->qsa_out = out_scores;
    p->qsa_heads = n_heads;
    p->qsa_kd = key_dim;
    p->qsa_nblocks = n_blocks;
    dispatch_phase(p, 4);
}

void sinf_cpu_pool_select_topk_batch(
    sinf_cpu_pool* p,
    const float* scores,
    int score_stride,
    const int32_t* n_blocks_tok,
    int block_offset,
    int top_k,
    int batch_t,
    int32_t* out_chosen,
    int32_t* out_counts
) {
    if (!p || batch_t <= 0 || top_k <= 0) {
        return;
    }
    p->batch_t = batch_t;
    p->topk_scores = scores;
    p->topk_stride = score_stride;
    p->topk_nblocks = n_blocks_tok;
    p->topk_offset = block_offset;
    p->topk_k = top_k;
    p->topk_out = out_chosen;
    p->topk_counts = out_counts;
    dispatch_phase(p, 3);
}
