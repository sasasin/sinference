#define _GNU_SOURCE
#pragma GCC target("avx2,fma,f16c")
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

static inline float dot_q8_0_avx2(const uint8_t* w, const float* x, int n) {
    int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_f32(dh));
        const int8_t* qs = (const int8_t*)(blk + 2);
        const float* xb = x + b * 32;
        __m256 bs = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i*)(qs + j));
            __m256i q32 = _mm256_cvtepi8_epi32(q8);
            __m256 qf = _mm256_cvtepi32_ps(q32);
            __m256 xv = _mm256_loadu_ps(xb + j);
            bs = _mm256_fmadd_ps(qf, xv, bs);
        }
        acc = _mm256_fmadd_ps(vd, bs, acc);
    }
    return hsum256_ps(acc);
}

static inline float dot_q5_0_avx2(const uint8_t* w, const float* x, int n) {
    int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 22;
        uint16_t dh;
        uint32_t qh;
        memcpy(&dh, blk, 2);
        memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        const float* xb = x + b * 32;
        float tmp[32];
        for (int j = 0; j < 16; j++) {
            int32_t xh0 = (int32_t)(((qh >> j) & 1U) << 4);
            int32_t xh1 = (int32_t)(((qh >> (j + 16)) & 1U) << 4);
            tmp[j]      = (float)((int32_t)(qs[j] & 0x0F) | xh0) - 16.0f;
            tmp[j + 16] = (float)((int32_t)(qs[j] >> 4)   | xh1) - 16.0f;
        }
        __m256 bs = _mm256_setzero_ps();
        for (int j = 0; j < 32; j += 8) {
            bs = _mm256_fmadd_ps(_mm256_loadu_ps(tmp + j), _mm256_loadu_ps(xb + j), bs);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_f32(dh)), bs, acc);
    }
    return hsum256_ps(acc);
}

static inline float dot_iq4_nl_avx2(const uint8_t* w, const float* x, int n, const int8_t* lut) {
    int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    const __m128i lut_v = _mm_loadu_si128((const __m128i*)lut);
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m128i qbytes = _mm_loadu_si128((const __m128i*)(blk + 2));
        __m128i lo_idx = _mm_and_si128(qbytes, mask_lo);
        __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(qbytes, 4), mask_lo);
        __m128i lo_val = _mm_shuffle_epi8(lut_v, lo_idx);
        __m128i hi_val = _mm_shuffle_epi8(lut_v, hi_idx);

        const float* xb = x + b * 32;
        __m256 bs = _mm256_setzero_ps();
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)), _mm256_loadu_ps(xb + 0), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_val, 8))), _mm256_loadu_ps(xb + 8), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)), _mm256_loadu_ps(xb + 16), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_val, 8))), _mm256_loadu_ps(xb + 24), bs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_f32(dh)), bs, acc);
    }
    return hsum256_ps(acc);
}

static inline float dot_q2_0_avx2(const uint8_t* w, const float* x, int n) {
    int nb = n / 64;
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask3 = _mm_set1_epi8(3);
    const __m128i ones  = _mm_set1_epi8(1);
    /* Reorder 4x16 planar -> 64 interleaved: each byte b gives 4 elems (v0,v1,v2,v3).
       Process 8 bytes (32 elems) per half using unpacklo/unpackhi! */
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m128i qs = _mm_loadu_si128((const __m128i*)(blk + 2));
        __m128i q0 = _mm_sub_epi8(_mm_and_si128(qs, mask3), ones);
        __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 2), mask3), ones);
        __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), mask3), ones);
        __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 6), mask3), ones);

        /* Interleave q0,q1,q2,q3 into contiguous 64 int8 elements across 4 x 16-byte vectors! */
        __m128i p01_lo = _mm_unpacklo_epi8(q0, q1);
        __m128i p23_lo = _mm_unpacklo_epi8(q2, q3);
        __m128i v0 = _mm_unpacklo_epi16(p01_lo, p23_lo); /* elems 0..15 */
        __m128i v1 = _mm_unpackhi_epi16(p01_lo, p23_lo); /* elems 16..31 */

        __m128i p01_hi = _mm_unpackhi_epi8(q0, q1);
        __m128i p23_hi = _mm_unpackhi_epi8(q2, q3);
        __m128i v2 = _mm_unpacklo_epi16(p01_hi, p23_hi); /* elems 32..47 */
        __m128i v3 = _mm_unpackhi_epi16(p01_hi, p23_hi); /* elems 48..63 */

        const float* xb = x + b * 64;
        __m256 bs = _mm256_setzero_ps();
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)), _mm256_loadu_ps(xb + 0), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))), _mm256_loadu_ps(xb + 8), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)), _mm256_loadu_ps(xb + 16), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))), _mm256_loadu_ps(xb + 24), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v2)), _mm256_loadu_ps(xb + 32), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v2, 8))), _mm256_loadu_ps(xb + 40), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v3)), _mm256_loadu_ps(xb + 48), bs);
        bs = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v3, 8))), _mm256_loadu_ps(xb + 56), bs);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_f32(dh)), bs, acc);
    }
    return hsum256_ps(acc);
}

/* Pre-expanded 32-byte-aligned AVX2 LUTs (0-ULP bit-identical to runtime unpack, 10x fewer instructions!) */
static float g_iq2s_f32[1024][8] __attribute__((aligned(32)));
static float g_iq2xxs_f32[256][8] __attribute__((aligned(32)));
static uint32_t g_sign_xor[256][8] __attribute__((aligned(32)));
static atomic_int g_luts_init = 0;

static void init_avx2_luts(const sinf_cpu_tables* t) {
    if (atomic_load_explicit(&g_luts_init, memory_order_acquire)) return;
    for (int s = 0; s < 256; s++) {
        for (int j = 0; j < 8; j++) {
            g_sign_xor[s][j] = ((s >> j) & 1) ? 0x80000000U : 0U;
        }
    }
    for (int i = 0; i < 1024; i++) {
        uint64_t g = t->iq2s_grid[i];
        for (int j = 0; j < 8; j++) {
            g_iq2s_f32[i][j] = (float)((g >> (8 * j)) & 0xFFU);
        }
    }
    for (int i = 0; i < 256; i++) {
        uint64_t g = t->iq2xxs_grid[i];
        for (int j = 0; j < 8; j++) {
            g_iq2xxs_f32[i][j] = (float)((g >> (8 * j)) & 0xFFU);
        }
    }
    atomic_store_explicit(&g_luts_init, 1, memory_order_release);
}

static inline __m256 load_iq2s_w8(uint32_t idx, uint8_t sgn) {
    return _mm256_xor_ps(_mm256_load_ps(g_iq2s_f32[idx]), _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)g_sign_xor[sgn])));
}

static inline __m256 load_iq2xxs_w8(uint32_t idx, uint8_t sgn) {
    return _mm256_xor_ps(_mm256_load_ps(g_iq2xxs_f32[idx]), _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)g_sign_xor[sgn])));
}

static inline float dot_iq2_xxs_avx2(const uint8_t* w, const float* x, int n, const sinf_cpu_tables* t) {
    int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 66;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float d = fp16_to_f32(dh);
        const uint8_t* qs = blk + 2;
        const float* xb = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint8_t* sub = qs + ib32 * 8;
            uint32_t aux1;
            memcpy(&aux1, sub + 4, 4);
            float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            __m256 s = _mm256_mul_ps(load_iq2xxs_w8(sub[0], t->ksigns_iq2xs[aux1 & 127U]), _mm256_loadu_ps(xb + ib32 * 32 + 0));
            s = _mm256_fmadd_ps(load_iq2xxs_w8(sub[1], t->ksigns_iq2xs[(aux1 >> 7) & 127U]), _mm256_loadu_ps(xb + ib32 * 32 + 8), s);
            s = _mm256_fmadd_ps(load_iq2xxs_w8(sub[2], t->ksigns_iq2xs[(aux1 >> 14) & 127U]), _mm256_loadu_ps(xb + ib32 * 32 + 16), s);
            s = _mm256_fmadd_ps(load_iq2xxs_w8(sub[3], t->ksigns_iq2xs[(aux1 >> 21) & 127U]), _mm256_loadu_ps(xb + ib32 * 32 + 24), s);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(db), s, acc);
        }
    }
    return hsum256_ps(acc);
}

static inline float dot_iq2_s_avx2(const uint8_t* w, const float* x, int n, const sinf_cpu_tables* t) {
    (void)t;
    int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 82;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float d = fp16_to_f32(dh);
        const uint8_t* qs = blk + 2;
        const uint8_t* signs_all = blk + 34;
        const uint8_t* qh = blk + 66;
        const uint8_t* scales = blk + 74;
        const float* xb = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            float db0 = d * (0.5f + (float)(scales[ib32] & 0x0F)) * 0.25f;
            float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
            uint32_t qhi = qh[ib32];
            int qBase = ib32 * 4;
            int xBase = ib32 * 32;
            uint32_t idx0 = (uint32_t)qs[qBase + 0] | ((qhi << 8) & 0x300U);
            uint32_t idx1 = (uint32_t)qs[qBase + 1] | ((qhi << 6) & 0x300U);
            uint32_t idx2 = (uint32_t)qs[qBase + 2] | ((qhi << 4) & 0x300U);
            uint32_t idx3 = (uint32_t)qs[qBase + 3] | ((qhi << 2) & 0x300U);
            __m256 s0 = _mm256_mul_ps(load_iq2s_w8(idx0, signs_all[qBase + 0]), _mm256_loadu_ps(xb + xBase + 0));
            s0 = _mm256_fmadd_ps(load_iq2s_w8(idx1, signs_all[qBase + 1]), _mm256_loadu_ps(xb + xBase + 8), s0);
            __m256 s1 = _mm256_mul_ps(load_iq2s_w8(idx2, signs_all[qBase + 2]), _mm256_loadu_ps(xb + xBase + 16));
            s1 = _mm256_fmadd_ps(load_iq2s_w8(idx3, signs_all[qBase + 3]), _mm256_loadu_ps(xb + xBase + 24), s1);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(db0), s0, acc);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(db1), s1, acc);
        }
    }
    return hsum256_ps(acc);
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

static inline float dot_dispatch(uint32_t typ, const uint8_t* w, const float* x, int n, const sinf_cpu_tables* t) {
    switch (typ) {
    case TYPE_IQ2_S:   return dot_iq2_s_avx2(w, x, n, t);
    case TYPE_IQ2_XXS: return dot_iq2_xxs_avx2(w, x, n, t);
    case TYPE_IQ4_NL:  return dot_iq4_nl_avx2(w, x, n, t->kvalues_iq4nl);
    case TYPE_Q2_0:    return dot_q2_0_avx2(w, x, n);
    case TYPE_Q5_0:    return dot_q5_0_avx2(w, x, n);
    case TYPE_Q8_0:    return dot_q8_0_avx2(w, x, n);
    default:           return 0.0f;
    }
}

/* Multi-token shared-weight AVX2 dot products: unpacks each block ONCE across K tokens sharing the same missed expert!
 * Compile-time K specialization eliminates stack spills of __m256 accumulators on x86_64's 16 YMM registers. */
#define DEFINE_DOT_IQ2_S_MULTI(KVAL) \
static inline void dot_iq2_s_multi_k##KVAL(const uint8_t* w, const float* const* xs, float* out, int n) { \
    int nb = n / 256; \
    __m256 acc[KVAL]; \
    for (int k = 0; k < KVAL; k++) acc[k] = _mm256_setzero_ps(); \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 82; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        float d = fp16_to_f32(dh); \
        const uint8_t* qs = blk + 2; \
        const uint8_t* signs_all = blk + 34; \
        const uint8_t* qh = blk + 66; \
        const uint8_t* scales = blk + 74; \
        for (int ib32 = 0; ib32 < 8; ib32++) { \
            __m256 vdb0 = _mm256_set1_ps(d * (0.5f + (float)(scales[ib32] & 0x0F)) * 0.25f); \
            __m256 vdb1 = _mm256_set1_ps(d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f); \
            uint32_t qhi = qh[ib32]; \
            int qb = ib32 * 4; \
            int xb = b * 256 + ib32 * 32; \
            __m256 s0[KVAL]; \
            __m256 w0 = load_iq2s_w8((uint32_t)qs[qb+0] | ((qhi << 8) & 0x300U), signs_all[qb+0]); \
            for (int k = 0; k < KVAL; k++) s0[k] = _mm256_mul_ps(w0, _mm256_loadu_ps(xs[k] + xb + 0)); \
            __m256 w1 = load_iq2s_w8((uint32_t)qs[qb+1] | ((qhi << 6) & 0x300U), signs_all[qb+1]); \
            for (int k = 0; k < KVAL; k++) s0[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xs[k] + xb + 8), s0[k]); \
            for (int k = 0; k < KVAL; k++) acc[k] = _mm256_fmadd_ps(vdb0, s0[k], acc[k]); \
            __m256 s1[KVAL]; \
            __m256 w2 = load_iq2s_w8((uint32_t)qs[qb+2] | ((qhi << 4) & 0x300U), signs_all[qb+2]); \
            for (int k = 0; k < KVAL; k++) s1[k] = _mm256_mul_ps(w2, _mm256_loadu_ps(xs[k] + xb + 16)); \
            __m256 w3 = load_iq2s_w8((uint32_t)qs[qb+3] | ((qhi << 2) & 0x300U), signs_all[qb+3]); \
            for (int k = 0; k < KVAL; k++) s1[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xs[k] + xb + 24), s1[k]); \
            for (int k = 0; k < KVAL; k++) acc[k] = _mm256_fmadd_ps(vdb1, s1[k], acc[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(acc[k]); \
}

DEFINE_DOT_IQ2_S_MULTI(2)
DEFINE_DOT_IQ2_S_MULTI(3)
DEFINE_DOT_IQ2_S_MULTI(4)

static inline void dot_iq2_s_multi_avx2(const uint8_t* w, const float* const* xs, float* out, int K, int n, const sinf_cpu_tables* t) {
    (void)t;
    for (int off = 0; off < K; ) {
        int rem = K - off;
        if (rem >= 4)      { dot_iq2_s_multi_k4(w, xs + off, out + off, n); off += 4; }
        else if (rem == 3) { dot_iq2_s_multi_k3(w, xs + off, out + off, n); off += 3; }
        else if (rem == 2) { dot_iq2_s_multi_k2(w, xs + off, out + off, n); off += 2; }
        else               { out[off] = dot_iq2_s_avx2(w, xs[off], n, t); off += 1; }
    }
}

#define DEFINE_DOT_IQ2_XXS_MULTI(KVAL) \
static inline void dot_iq2_xxs_multi_k##KVAL(const uint8_t* w, const float* const* xs, float* out, int n, const sinf_cpu_tables* t) { \
    int nb = n / 256; \
    __m256 acc[KVAL]; \
    for (int k = 0; k < KVAL; k++) acc[k] = _mm256_setzero_ps(); \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 66; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        float d = fp16_to_f32(dh); \
        const uint8_t* qs = blk + 2; \
        for (int ib32 = 0; ib32 < 8; ib32++) { \
            const uint8_t* sub = qs + ib32 * 8; \
            uint32_t aux1; memcpy(&aux1, sub + 4, 4); \
            __m256 vdb = _mm256_set1_ps(d * (0.5f + (float)(aux1 >> 28)) * 0.25f); \
            int xb = b * 256 + ib32 * 32; \
            __m256 s[KVAL]; \
            __m256 w0 = load_iq2xxs_w8(sub[0], t->ksigns_iq2xs[aux1 & 127U]); \
            for (int k = 0; k < KVAL; k++) s[k] = _mm256_mul_ps(w0, _mm256_loadu_ps(xs[k] + xb + 0)); \
            __m256 w1 = load_iq2xxs_w8(sub[1], t->ksigns_iq2xs[(aux1 >> 7) & 127U]); \
            for (int k = 0; k < KVAL; k++) s[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xs[k] + xb + 8), s[k]); \
            __m256 w2 = load_iq2xxs_w8(sub[2], t->ksigns_iq2xs[(aux1 >> 14) & 127U]); \
            for (int k = 0; k < KVAL; k++) s[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xs[k] + xb + 16), s[k]); \
            __m256 w3 = load_iq2xxs_w8(sub[3], t->ksigns_iq2xs[(aux1 >> 21) & 127U]); \
            for (int k = 0; k < KVAL; k++) s[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xs[k] + xb + 24), s[k]); \
            for (int k = 0; k < KVAL; k++) acc[k] = _mm256_fmadd_ps(vdb, s[k], acc[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(acc[k]); \
}

DEFINE_DOT_IQ2_XXS_MULTI(2)
DEFINE_DOT_IQ2_XXS_MULTI(3)
DEFINE_DOT_IQ2_XXS_MULTI(4)

static inline void dot_iq2_xxs_multi_avx2(const uint8_t* w, const float* const* xs, float* out, int K, int n, const sinf_cpu_tables* t) {
    for (int off = 0; off < K; ) {
        int rem = K - off;
        if (rem >= 4)      { dot_iq2_xxs_multi_k4(w, xs + off, out + off, n, t); off += 4; }
        else if (rem == 3) { dot_iq2_xxs_multi_k3(w, xs + off, out + off, n, t); off += 3; }
        else if (rem == 2) { dot_iq2_xxs_multi_k2(w, xs + off, out + off, n, t); off += 2; }
        else               { out[off] = dot_iq2_xxs_avx2(w, xs[off], n, t); off += 1; }
    }
}

#define DEFINE_DOT_IQ4_NL_MULTI(KVAL) \
static inline void dot_iq4_nl_multi_k##KVAL(const uint8_t* w, const float* const* xs, float* out, int n, const int8_t* lut) { \
    int nb = n / 32; \
    __m256 acc[KVAL]; \
    for (int k = 0; k < KVAL; k++) acc[k] = _mm256_setzero_ps(); \
    const __m128i lut_v = _mm_loadu_si128((const __m128i*)lut); \
    const __m128i mask_lo = _mm_set1_epi8(0x0F); \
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
        int xoff = b * 32; \
        for (int k = 0; k < KVAL; k++) { \
            const float* xb = xs[k] + xoff; \
            __m256 bs = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0)); \
            bs = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), bs); \
            bs = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), bs); \
            bs = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), bs); \
            acc[k] = _mm256_fmadd_ps(vd, bs, acc[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(acc[k]); \
}

DEFINE_DOT_IQ4_NL_MULTI(2)
DEFINE_DOT_IQ4_NL_MULTI(3)
DEFINE_DOT_IQ4_NL_MULTI(4)

static inline void dot_iq4_nl_multi_avx2(const uint8_t* w, const float* const* xs, float* out, int K, int n, const int8_t* lut) {
    for (int off = 0; off < K; ) {
        int rem = K - off;
        if (rem >= 4)      { dot_iq4_nl_multi_k4(w, xs + off, out + off, n, lut); off += 4; }
        else if (rem == 3) { dot_iq4_nl_multi_k3(w, xs + off, out + off, n, lut); off += 3; }
        else if (rem == 2) { dot_iq4_nl_multi_k2(w, xs + off, out + off, n, lut); off += 2; }
        else               { out[off] = dot_iq4_nl_avx2(w, xs[off], n, lut); off += 1; }
    }
}

#define DEFINE_DOT_Q2_0_MULTI(KVAL) \
static inline void dot_q2_0_multi_k##KVAL(const uint8_t* w, const float* const* xs, float* out, int n) { \
    int nb = n / 64; \
    __m256 acc[KVAL]; \
    for (int k = 0; k < KVAL; k++) acc[k] = _mm256_setzero_ps(); \
    const __m128i mask3 = _mm_set1_epi8(3); \
    const __m128i ones  = _mm_set1_epi8(1); \
    for (int b = 0; b < nb; b++) { \
        const uint8_t* blk = w + (size_t)b * 18; \
        uint16_t dh; memcpy(&dh, blk, 2); \
        __m256 vd = _mm256_set1_ps(fp16_to_f32(dh)); \
        __m128i qs = _mm_loadu_si128((const __m128i*)(blk + 2)); \
        __m128i q0 = _mm_sub_epi8(_mm_and_si128(qs, mask3), ones); \
        __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 2), mask3), ones); \
        __m128i q2 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 4), mask3), ones); \
        __m128i q3 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(qs, 6), mask3), ones); \
        __m128i p01_lo = _mm_unpacklo_epi8(q0, q1), p23_lo = _mm_unpacklo_epi8(q2, q3); \
        __m128i v0 = _mm_unpacklo_epi16(p01_lo, p23_lo), v1 = _mm_unpackhi_epi16(p01_lo, p23_lo); \
        __m128i p01_hi = _mm_unpackhi_epi8(q0, q1), p23_hi = _mm_unpackhi_epi8(q2, q3); \
        __m128i v2 = _mm_unpacklo_epi16(p01_hi, p23_hi), v3 = _mm_unpackhi_epi16(p01_hi, p23_hi); \
        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)); \
        __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))); \
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)); \
        __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))); \
        __m256 w4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v2)); \
        __m256 w5 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v2, 8))); \
        __m256 w6 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v3)); \
        __m256 w7 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v3, 8))); \
        int xoff = b * 64; \
        for (int k = 0; k < KVAL; k++) { \
            const float* xb = xs[k] + xoff; \
            __m256 bs = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0)); \
            bs = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), bs); \
            bs = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), bs); \
            bs = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), bs); \
            bs = _mm256_fmadd_ps(w4, _mm256_loadu_ps(xb + 32), bs); \
            bs = _mm256_fmadd_ps(w5, _mm256_loadu_ps(xb + 40), bs); \
            bs = _mm256_fmadd_ps(w6, _mm256_loadu_ps(xb + 48), bs); \
            bs = _mm256_fmadd_ps(w7, _mm256_loadu_ps(xb + 56), bs); \
            acc[k] = _mm256_fmadd_ps(vd, bs, acc[k]); \
        } \
    } \
    for (int k = 0; k < KVAL; k++) out[k] = hsum256_ps(acc[k]); \
}

DEFINE_DOT_Q2_0_MULTI(2)
DEFINE_DOT_Q2_0_MULTI(3)
DEFINE_DOT_Q2_0_MULTI(4)

static inline void dot_q2_0_multi_avx2(const uint8_t* w, const float* const* xs, float* out, int K, int n) {
    for (int off = 0; off < K; ) {
        int rem = K - off;
        if (rem >= 4)      { dot_q2_0_multi_k4(w, xs + off, out + off, n); off += 4; }
        else if (rem == 3) { dot_q2_0_multi_k3(w, xs + off, out + off, n); off += 3; }
        else if (rem == 2) { dot_q2_0_multi_k2(w, xs + off, out + off, n); off += 2; }
        else               { out[off] = dot_q2_0_avx2(w, xs[off], n); off += 1; }
    }
}

static inline void dot_dispatch_multi(uint32_t typ, const uint8_t* w, const float* const* xs, float* out, int K, int n, const sinf_cpu_tables* t) {
    if (K == 1) {
        out[0] = dot_dispatch(typ, w, xs[0], n, t);
        return;
    }
    switch (typ) {
    case TYPE_IQ2_S:   dot_iq2_s_multi_avx2(w, xs, out, K, n, t); return;
    case TYPE_IQ2_XXS: dot_iq2_xxs_multi_avx2(w, xs, out, K, n, t); return;
    case TYPE_IQ4_NL:  dot_iq4_nl_multi_avx2(w, xs, out, K, n, t->kvalues_iq4nl); return;
    case TYPE_Q2_0:    dot_q2_0_multi_avx2(w, xs, out, K, n); return;
    default:
        for (int k = 0; k < K; k++) out[k] = dot_dispatch(typ, w, xs[k], n, t);
        return;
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

/* Persistent physical-core pinned worker pool with lock-free spin-wait atomic doorbell */
struct sinf_cpu_pool {
    int num_workers;
    sinf_cpu_tables tables;
    pthread_t* threads;
    int* core_ids;

    pthread_mutex_t mu;
    pthread_cond_t  cv_work;

    atomic_int shutdown;
    atomic_int active_spin;
    atomic_uint_least64_t epoch;
    atomic_int done_count;
    atomic_int sleeping_workers;

    /* Current job */
    const sinf_miss_expert* experts;
    int count;
    int batch_t;
    int n_groups;
    uniq_miss_group groups[256];
    const float* x;
    float* out;
    int d_model;
    int ffn_dim;
    int phase; /* 0 = gate+up+swiglu, 1 = down+accum */
    float* hid; /* [256 * 640] */
    int hid_cap;
    atomic_int next_task;
};

typedef struct worker_arg {
    sinf_cpu_pool* pool;
    int tid;
} worker_arg;

static void execute_worker_slice(sinf_cpu_pool* p) {
    if (p->phase == 0) {
        int total_rows = p->n_groups * p->ffn_dim;
        for (;;) {
            int r0 = atomic_fetch_add_explicit(&p->next_task, 16, memory_order_relaxed);
            if (r0 >= total_rows) break;
            int r1 = r0 + 16;
            if (r1 > total_rows) r1 = total_rows;
            for (int r = r0; r < r1; r++) {
                int gi = r / p->ffn_dim;
                int row = r % p->ffn_dim;
                const uniq_miss_group* grp = &p->groups[gi];
                int K = grp->n_toks;
                const float* xs[16];
                for (int k = 0; k < K; k++) {
                    xs[k] = p->x + (size_t)grp->tok_ids[k] * (size_t)p->d_model;
                }
                size_t rb = row_bytes_for(grp->gate_type, p->d_model);
                float gOut[16], uOut[16];
                dot_dispatch_multi(grp->gate_type, grp->gate_ptr + (size_t)row * rb, xs, gOut, K, p->d_model, &p->tables);
                dot_dispatch_multi(grp->gate_type, grp->up_ptr + (size_t)row * rb, xs, uOut, K, p->d_model, &p->tables);
                for (int k = 0; k < K; k++) {
                    float g = gOut[k];
                    float sg = g / (1.0f + expf(-g));
                    p->hid[(size_t)grp->hid_slots[k] * (size_t)p->ffn_dim + (size_t)row] = sg * uOut[k];
                }
            }
        }
    } else {
        int d_model = p->d_model;
        int bt = p->batch_t;
        for (;;) {
            int r0 = atomic_fetch_add_explicit(&p->next_task, 32, memory_order_relaxed);
            if (r0 >= d_model) break;
            int r1 = r0 + 32;
            if (r1 > d_model) r1 = d_model;
            for (int row = r0; row < r1; row++) {
                float acc[16];
                for (int t = 0; t < bt; t++) acc[t] = 0.0f;
                for (int gi = 0; gi < p->n_groups; gi++) {
                    const uniq_miss_group* grp = &p->groups[gi];
                    int K = grp->n_toks;
                    const float* hs[16];
                    for (int k = 0; k < K; k++) {
                        hs[k] = p->hid + (size_t)grp->hid_slots[k] * (size_t)p->ffn_dim;
                    }
                    size_t rb = row_bytes_for(grp->down_type, p->ffn_dim);
                    float dOut[16];
                    dot_dispatch_multi(grp->down_type, grp->down_ptr + (size_t)row * rb, hs, dOut, K, p->ffn_dim, &p->tables);
                    for (int k = 0; k < K; k++) {
                        acc[grp->tok_ids[k]] += grp->weights[k] * dOut[k];
                    }
                }
                for (int t = 0; t < bt; t++) {
                    p->out[(size_t)t * (size_t)d_model + (size_t)row] = acc[t];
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
            /* While active_spin==1 (inside Generate), stay hot with zero futex sleep (<0.3us wakeup)! */
            int spin_lim = atomic_load_explicit(&p->active_spin, memory_order_relaxed) ? 50000000 : 200000;
            for (int spin = 0; spin < spin_lim; spin++) {
                _mm_pause();
                cur = atomic_load_explicit(&p->epoch, memory_order_acquire);
                if (cur != seen_epoch || atomic_load_explicit(&p->shutdown, memory_order_acquire)) {
                    break;
                }
                if ((spin & 4095) == 0 && !atomic_load_explicit(&p->active_spin, memory_order_relaxed) && spin > 200000) {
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

        execute_worker_slice(p);
        atomic_fetch_add_explicit(&p->done_count, 1, memory_order_release);
    }
    return NULL;
}

sinf_cpu_pool* sinf_cpu_pool_create(int num_workers, const int* core_ids, const sinf_cpu_tables* tables) {
    if (num_workers < 1) num_workers = 1;
    init_avx2_luts(tables);
    sinf_cpu_pool* p = (sinf_cpu_pool*)calloc(1, sizeof(*p));
    p->num_workers = num_workers;
    p->tables = *tables;
    p->threads = (pthread_t*)calloc((size_t)num_workers, sizeof(pthread_t));
    p->core_ids = (int*)calloc((size_t)num_workers, sizeof(int));
    p->hid_cap = 160;
    p->hid = (float*)calloc((size_t)p->hid_cap * 640, sizeof(float));
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    atomic_init(&p->shutdown, 0);
    atomic_init(&p->active_spin, 0);
    atomic_init(&p->epoch, 0);
    atomic_init(&p->done_count, 0);
    atomic_init(&p->sleeping_workers, 0);

    for (int i = 0; i < num_workers; i++) {
        p->core_ids[i] = core_ids ? core_ids[i] : -1;
        worker_arg* wa = (worker_arg*)malloc(sizeof(*wa));
        wa->pool = p;
        wa->tid = i;
        pthread_create(&p->threads[i], NULL, worker_main, wa);
    }
    return p;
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
    execute_worker_slice(p);
    while (atomic_load_explicit(&p->done_count, memory_order_acquire) < p->num_workers) {
        _mm_pause();
    }
}

void sinf_cpu_pool_set_active(sinf_cpu_pool* p, int active) {
    if (!p) return;
    atomic_store_explicit(&p->active_spin, active ? 1 : 0, memory_order_seq_cst);
    if (active && atomic_load_explicit(&p->sleeping_workers, memory_order_seq_cst) > 0) {
        /* Wake sleeping workers immediately so first miss has <0.3us latency! */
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
    if (count > p->hid_cap) {
        free(p->hid);
        p->hid_cap = count;
        p->hid = (float*)calloc((size_t)p->hid_cap * (size_t)ffn_dim, sizeof(float));
    }
    /* Group identical experts across tokens so each expert's weights are loaded ONCE from DDR4! */
    int lim = count < 256 ? count : 256;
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
    dispatch_phase(p, 0);
    dispatch_phase(p, 1);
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
