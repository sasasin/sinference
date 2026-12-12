#ifndef SINFERENCE_CPU_KERNELS_H
#define SINFERENCE_CPU_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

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
} sinf_miss_expert;

typedef struct sinf_cpu_pool sinf_cpu_pool;

sinf_cpu_pool* sinf_cpu_pool_create(int num_workers, const int* core_ids, const sinf_cpu_tables* tables);
void           sinf_cpu_pool_destroy(sinf_cpu_pool* pool);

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

#ifdef __cplusplus
}
#endif

#endif /* SINFERENCE_CPU_KERNELS_H */
