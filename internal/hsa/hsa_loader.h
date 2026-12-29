#ifndef SINFERENCE_HSA_LOADER_H
#define SINFERENCE_HSA_LOADER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char     err[256];
    char     hsa_so_path[256];
    char     gpu_name[64];
    uint64_t gpu_agent;
    uint64_t cpu_agent;
    uint64_t gpu_coarse_pool;
    uint64_t gpu_fine_pool;
    uint64_t cpu_fine_pool;
    uint64_t cpu_kernarg_pool;
    uint64_t gpu_vram_bytes;
    uint32_t gpu_cu_count;
    uint32_t gpu_wave_size;
    uint32_t gpu_max_queues;
    uint32_t gpu_pci_domain;
    uint32_t gpu_pci_bdfid;
    uint64_t timestamp_freq;
    int      gpu_has_fine_pool;
    uint32_t sdma_engine_mask;
    uint64_t gpu_pool_access_from_cpu;
} HsaEnv;

typedef struct {
    uint64_t executable;
    uint64_t load_base;
    uint64_t load_size;
} HsaExecutable;

typedef struct {
    uint64_t kernel_object;
    uint32_t kernarg_size;
    uint32_t group_size;
    uint32_t private_size;
} HsaKernelSymbol;

typedef struct {
    uint64_t start_ticks;
    uint64_t end_ticks;
    double   elapsed_us;
} HsaDispatchTiming;

typedef struct {
    uint64_t base_address;
    uint32_t size;
    uint32_t reserved0;
    uint64_t write_dispatch_id_addr;
    uint64_t read_dispatch_id_addr;
    uint64_t doorbell_signal_handle;
    int64_t  doorbell_kind;
    uint64_t doorbell_ptr;
} HsaQueueRingInfo;

int  hsa_rt_init(HsaEnv* env);
void hsa_rt_shutdown(void);

int  hsa_rt_load_executable(const void* elf_bytes, size_t elf_len, HsaExecutable* out, char* err, size_t err_len);
int  hsa_rt_resolve_symbol(uint64_t executable, const char* sym_name, HsaKernelSymbol* out, char* err, size_t err_len);
void hsa_rt_unload_executable(uint64_t executable);

void* hsa_rt_alloc_vram(size_t bytes);
void* hsa_rt_alloc_vram_exec(size_t bytes);
void* hsa_rt_alloc_host_fine(size_t bytes);
void* hsa_rt_alloc_kernarg(size_t bytes);
int   hsa_rt_free(void* ptr);
int   hsa_rt_allow_cpu_access(void* gpu_ptr);
int   hsa_rt_memory_lock(void* host_ptr, size_t bytes, void** dev_ptr);
int   hsa_rt_memory_unlock(void* host_ptr);

uint64_t hsa_rt_signal_create(int64_t initial);
void     hsa_rt_signal_destroy(uint64_t sig);
void     hsa_rt_signal_store_release(uint64_t sig, int64_t val);
int64_t  hsa_rt_signal_load_acquire(uint64_t sig);
int64_t  hsa_rt_signal_wait_eq(uint64_t sig, int64_t expect, uint64_t timeout_ticks, int active_spin);
int      hsa_rt_signal_dispatch_time(uint64_t sig, HsaDispatchTiming* timing);

void* hsa_rt_queue_create(uint32_t size, int enable_profiling);
void  hsa_rt_queue_destroy(void* q);
int   hsa_rt_queue_get_ring_info(void* q, HsaQueueRingInfo* out);
int   hsa_rt_queue_set_priority(void* q, int prio);
int   hsa_rt_queue_cu_set_mask(void* q, uint32_t num_bits, const uint32_t* mask);

int hsa_rt_dispatch_aql_async(
    void* q,
    uint64_t kernel_object,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
    uint32_t lds_bytes,
    void* kernarg_ptr,
    int barrier,
    uint16_t fence_acquire,
    uint16_t fence_release,
    uint64_t completion_signal);

int hsa_rt_queue_barrier_and(
    void* q,
    const uint64_t* dep_signals,
    int dep_count,
    uint64_t completion_signal);

int hsa_rt_dispatch_pm4_ib_async(
    void* q,
    void* ib_ptr,
    uint32_t ib_dwords,
    int barrier,
    uint16_t fence_acquire,
    uint16_t fence_release,
    uint64_t completion_signal);

int hsa_rt_sdma_copy_async(
    void* dst, int dst_is_gpu,
    const void* src, int src_is_gpu,
    size_t bytes,
    uint32_t engine_mask,
    const uint64_t* dep_signals, int dep_count,
    uint64_t completion_signal);

int hsa_rt_query_persisting_l2_cache(uint64_t* cur_bytes, uint64_t* max_bytes);
int hsa_rt_set_persisting_l2_cache(uint64_t bytes);
int hsa_rt_ais_file_read(int fd, void* device_ptr, uint64_t size, int64_t file_offset, uint64_t* size_copied, int32_t* ais_status);
int hsa_rt_memory_fill(void* ptr, uint32_t value, size_t count_dwords);
int hsa_rt_memory_async_batch_copy_linear(
    void* const* dsts, int dst_is_gpu,
    const void* const* srcs, int src_is_gpu,
    const size_t* sizes,
    int count,
    uint64_t completion_signal);

#ifdef __cplusplus
}
#endif

#endif
