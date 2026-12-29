#ifndef SINFERENCE_CPU_KERNELS_H
#define SINFERENCE_CPU_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SINF_IQ2XXS_GRID_LEN  256
#define SINF_IQ2S_GRID_LEN    1024
#define SINF_KSIGNS_IQ2XS_LEN 128
#define SINF_KVALUES_IQ4NL_LEN 16

typedef struct sinf_cpu_tables {
    const uint64_t* iq2xxs_grid;
    const uint64_t* iq2s_grid;
    const uint8_t*  ksigns_iq2xs;
    const int8_t*   kvalues_iq4nl;
} sinf_cpu_tables;

typedef struct sinf_miss_expert {
    const uint8_t* gate_ptr;
    const uint8_t* up_ptr;
    const uint8_t* down_ptr;
    uint32_t       gate_type; /* IQ2_XXS=16, IQ2_S=22, Q8_0=8 */
    uint32_t       down_type; /* IQ4_NL=20, Q2_0=42, Q5_0=6, Q8_0=8 */
    float          weight;
    uint32_t       token_idx; /* 0..T-1 for batched verify window */
} sinf_miss_expert;

typedef struct sinf_cpu_pool sinf_cpu_pool;

sinf_cpu_pool* sinf_cpu_pool_create(int num_workers, const int* core_ids, const sinf_cpu_tables* tables);
void           sinf_cpu_pool_destroy(sinf_cpu_pool* pool);
void           sinf_cpu_pool_set_active(sinf_cpu_pool* pool, int active);
/* Returns 1 if pool holds independent C-owned copies matching src_tables byte-for-byte
 * and none of the internal table pointers alias src_tables; otherwise returns 0. */
int            sinf_cpu_pool_tables_owned(const sinf_cpu_pool* pool, const sinf_cpu_tables* src_tables);

/* Executes count miss experts in parallel across pinned physical cores and accumulates into out[d_model]. */
void sinf_cpu_pool_run_experts(
    sinf_cpu_pool* pool,
    const sinf_miss_expert* experts,
    int count,
    const float* x,       /* [d_model] = [2560] */
    float* out,           /* [d_model] = [2560] (zeroed inside) */
    int d_model,          /* 2560 */
    int ffn_dim           /* 640 */
);

/* Batched multi-token miss execution (T in 1..16): executes count miss experts across all tokens in ONE call! */
void sinf_cpu_pool_run_experts_batch(
    sinf_cpu_pool* pool,
    const sinf_miss_expert* experts,
    int count,
    const float* x,       /* [batch_t * d_model] */
    float* out,           /* [batch_t * d_model] (zeroed inside) */
    int batch_t,
    int d_model,
    int ffn_dim
);

/* 12-core AVX2+FMA QSA Block Indexer scoring:
 * Computes out_scores[t * n_blocks + b] = sum_{h=0..n_heads-1} max(0, dot(q[(t*n_heads+h)*key_dim], k_pooled[b*key_dim])) */
void sinf_cpu_pool_score_qsa_blocks(
    sinf_cpu_pool* pool,
    const float* q,         /* [batch_t * n_heads * key_dim] */
    const float* k_pooled,  /* [n_blocks * key_dim] */
    float* out_scores,      /* [batch_t * n_blocks] */
    int batch_t,
    int n_heads,
    int key_dim,
    int n_blocks
);

/* 12-core AVX2 INT8 QSA Block Indexer scoring (3.88x less DDR4 traffic than F32 at 190K context!):
 * Quantizes q per-(t,h) on the fly to symmetric int8 [-127..127] and scores against k_s8 [n_blocks * key_dim]
 * + k_scales [n_blocks] using _mm256_abs_epi8 + _mm256_sign_epi8 + _mm256_maddubs_epi16 (zero saturation). */
void sinf_cpu_pool_score_qsa_blocks_s8(
    sinf_cpu_pool* pool,
    const float* q,         /* [batch_t * n_heads * key_dim] */
    const int8_t* k_s8,     /* [n_blocks * key_dim] */
    const float* k_scales,  /* [n_blocks] */
    float* out_scores,      /* [batch_t * n_blocks] */
    int batch_t,
    int n_heads,
    int key_dim,
    int n_blocks
);

/* AVX2 per-block symmetric INT8 quantization: src [n_blocks * key_dim] F32 -> dst_s8 + dst_sc [n_blocks]. */
void sinf_quantize_blocks_s8(
    const float* src,
    int8_t* dst_s8,
    float* dst_sc,
    int n_blocks,
    int key_dim
);

/* Parallel C O(N) Top-K block selection across all batch_t tokens (1 physical core per token).
 * For each token t in 0..batch_t-1: picks top_k blocks from scores[t*stride .. t*stride + n_blocks_per_tok[t] - 1]
 * with block IDs offset by block_offset, tie-breaking descending score then ascending block ID,
 * and writes them sorted in ascending block ID order into out_chosen[t*top_k ..] with actual count in out_counts[t]. */
void sinf_cpu_pool_select_topk_batch(
    sinf_cpu_pool* pool,
    const float* scores,          /* [batch_t * score_stride] */
    int score_stride,
    const int32_t* n_blocks_tok,  /* [batch_t] causal block count per token (<= 0 skips token) */
    int block_offset,
    int top_k,
    int batch_t,
    int32_t* out_chosen,          /* [batch_t * top_k] */
    int32_t* out_counts           /* [batch_t] */
);

#ifdef __cplusplus
}
#endif

#endif /* SINFERENCE_CPU_KERNELS_H */
