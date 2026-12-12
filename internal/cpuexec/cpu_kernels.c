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
    static const int8_t q2_map[4] = {-1, 0, 1, 2};
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = w + (size_t)b * 18;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const uint8_t* qs = blk + 2;
        const float* xb = x + b * 64;
        int8_t vals[64];
        for (int j = 0; j < 16; j++) {
            uint8_t v = qs[j];
            vals[4*j + 0] = q2_map[(v >> 0) & 3];
            vals[4*j + 1] = q2_map[(v >> 2) & 3];
            vals[4*j + 2] = q2_map[(v >> 4) & 3];
            vals[4*j + 3] = q2_map[(v >> 6) & 3];
        }
        __m256 bs = _mm256_setzero_ps();
        for (int j = 0; j < 64; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i*)(vals + j));
            __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
            bs = _mm256_fmadd_ps(qf, _mm256_loadu_ps(xb + j), bs);
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_f32(dh)), bs, acc);
    }
    return hsum256_ps(acc);
}

static inline __m256 apply_sign8_and_load_grid(uint64_t grid_val, uint8_t sign_mask) {
    __m128i g8 = _mm_cvtsi64_si128((long long)grid_val);
    __m256i g32 = _mm256_cvtepu8_epi32(g8);
    __m256 gf = _mm256_cvtepi32_ps(g32);
    static const uint32_t bit_lut[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    __m256i bits = _mm256_loadu_si256((const __m256i*)bit_lut);
    __m256i sm = _mm256_set1_epi32((int)sign_mask);
    __m256i nonzero = _mm256_cmpeq_epi32(_mm256_and_si256(sm, bits), bits);
    __m256 sign_bit = _mm256_castsi256_ps(_mm256_and_si256(nonzero, _mm256_set1_epi32((int)0x80000000U)));
    return _mm256_xor_ps(gf, sign_bit);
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
            __m256 s = _mm256_setzero_ps();
            for (int l = 0; l < 4; l++) {
                uint64_t gv = t->iq2xxs_grid[sub[l]];
                uint8_t sgn = t->ksigns_iq2xs[(aux1 >> (7 * l)) & 127U];
                __m256 wv = apply_sign8_and_load_grid(gv, sgn);
                s = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xb + ib32 * 32 + l * 8), s);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(db), s, acc);
        }
    }
    return hsum256_ps(acc);
}

static inline float dot_iq2_s_avx2(const uint8_t* w, const float* x, int n, const sinf_cpu_tables* t) {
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
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps();
            for (int l = 0; l < 2; l++) {
                uint32_t idx = (uint32_t)qs[ib32 * 4 + l] | ((qhi << (8 - 2 * l)) & 0x300U);
                __m256 wv = apply_sign8_and_load_grid(t->iq2s_grid[idx], signs_all[ib32 * 4 + l]);
                s0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xb + ib32 * 32 + l * 8), s0);
            }
            for (int l = 2; l < 4; l++) {
                uint32_t idx = (uint32_t)qs[ib32 * 4 + l] | ((qhi << (8 - 2 * l)) & 0x300U);
                __m256 wv = apply_sign8_and_load_grid(t->iq2s_grid[idx], signs_all[ib32 * 4 + l]);
                s1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xb + ib32 * 32 + l * 8), s1);
            }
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

/* Persistent physical-core pinned worker pool */
struct sinf_cpu_pool {
    int num_workers;
    sinf_cpu_tables tables;
    pthread_t* threads;
    int* core_ids;

    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;

    int shutdown;
    uint64_t epoch;
    int active_workers;

    /* Current job */
    const sinf_miss_expert* experts;
    int count;
    const float* x;
    float* out;
    int d_model;
    int ffn_dim;
    int phase; /* 0 = gate+up+swiglu, 1 = down+accum */
    float* hid; /* [count * ffn_dim] */
    atomic_int next_task;
};

typedef struct worker_arg {
    sinf_cpu_pool* pool;
    int tid;
} worker_arg;

static void execute_worker_slice(sinf_cpu_pool* p) {
    if (p->phase == 0) {
        int total_rows = p->count * p->ffn_dim;
        for (;;) {
            int r0 = atomic_fetch_add_explicit(&p->next_task, 16, memory_order_relaxed);
            if (r0 >= total_rows) break;
            int r1 = r0 + 16;
            if (r1 > total_rows) r1 = total_rows;
            for (int r = r0; r < r1; r++) {
                int e = r / p->ffn_dim;
                int row = r % p->ffn_dim;
                const sinf_miss_expert* ex = &p->experts[e];
                size_t rb = row_bytes_for(ex->gate_type, p->d_model);
                float g = dot_dispatch(ex->gate_type, ex->gate_ptr + (size_t)row * rb, p->x, p->d_model, &p->tables);
                float u = dot_dispatch(ex->gate_type, ex->up_ptr + (size_t)row * rb, p->x, p->d_model, &p->tables);
                float sg = g / (1.0f + expf(-g));
                p->hid[r] = sg * u;
            }
        }
    } else {
        int d_model = p->d_model;
        for (;;) {
            int r0 = atomic_fetch_add_explicit(&p->next_task, 32, memory_order_relaxed);
            if (r0 >= d_model) break;
            int r1 = r0 + 32;
            if (r1 > d_model) r1 = d_model;
            for (int row = r0; row < r1; row++) {
                float acc = 0.0f;
                for (int e = 0; e < p->count; e++) {
                    const sinf_miss_expert* ex = &p->experts[e];
                    size_t rb = row_bytes_for(ex->down_type, p->ffn_dim);
                    float v = dot_dispatch(ex->down_type, ex->down_ptr + (size_t)row * rb, p->hid + (size_t)e * p->ffn_dim, p->ffn_dim, &p->tables);
                    acc += ex->weight * v;
                }
                p->out[row] = acc;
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
        pthread_mutex_lock(&p->mu);
        while (!p->shutdown && p->epoch == seen_epoch) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->shutdown) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_epoch = p->epoch;
        pthread_mutex_unlock(&p->mu);

        execute_worker_slice(p);

        pthread_mutex_lock(&p->mu);
        p->active_workers--;
        if (p->active_workers == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

sinf_cpu_pool* sinf_cpu_pool_create(int num_workers, const int* core_ids, const sinf_cpu_tables* tables) {
    if (num_workers < 1) num_workers = 1;
    sinf_cpu_pool* p = (sinf_cpu_pool*)calloc(1, sizeof(*p));
    p->num_workers = num_workers;
    p->tables = *tables;
    p->threads = (pthread_t*)calloc((size_t)num_workers, sizeof(pthread_t));
    p->core_ids = (int*)calloc((size_t)num_workers, sizeof(int));
    p->hid = (float*)calloc(16 * 640, sizeof(float));
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);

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
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    for (int i = 0; i < p->num_workers; i++) {
        pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->mu);
    free(p->hid);
    free(p->core_ids);
    free(p->threads);
    free(p);
}

static void dispatch_phase(sinf_cpu_pool* p, int phase) {
    pthread_mutex_lock(&p->mu);
    p->phase = phase;
    atomic_store_explicit(&p->next_task, 0, memory_order_relaxed);
    p->active_workers = p->num_workers;
    p->epoch++;
    pthread_cond_broadcast(&p->cv_work);
    while (p->active_workers > 0) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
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
    if (count <= 0) {
        memset(out, 0, (size_t)d_model * sizeof(float));
        return;
    }
    p->experts = experts;
    p->count = count;
    p->x = x;
    p->out = out;
    p->d_model = d_model;
    p->ffn_dim = ffn_dim;
    dispatch_phase(p, 0);
    dispatch_phase(p, 1);
}
