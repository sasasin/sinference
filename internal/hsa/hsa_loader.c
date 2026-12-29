#define _GNU_SOURCE
#include "hsa_loader.h"
#include "hsa_abi.h"

#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void* g_hsa_dl = NULL;
static HsaEnv g_env;
static int g_hsa_inited = 0;
static hsa_ven_amd_loader_1_03_pfn_t g_loader_ext;
static int g_has_loader_ext = 0;

#define HSA_FN(ret, name, args) static ret (*p_##name) args = NULL;
HSA_FN(hsa_status_t, hsa_init, (void))
HSA_FN(hsa_status_t, hsa_shut_down, (void))
HSA_FN(hsa_status_t, hsa_system_get_info, (hsa_system_info_t, void*))
HSA_FN(hsa_status_t, hsa_iterate_agents, (hsa_status_t (*)(hsa_agent_t, void*), void*))
HSA_FN(hsa_status_t, hsa_agent_get_info, (hsa_agent_t, hsa_agent_info_t, void*))
HSA_FN(hsa_status_t, hsa_amd_agent_iterate_memory_pools, (hsa_agent_t, hsa_status_t (*)(hsa_amd_memory_pool_t, void*), void*))
HSA_FN(hsa_status_t, hsa_amd_memory_pool_get_info, (hsa_amd_memory_pool_t, hsa_amd_memory_pool_info_t, void*))
HSA_FN(hsa_status_t, hsa_amd_agent_memory_pool_get_info, (hsa_agent_t, hsa_amd_memory_pool_t, hsa_amd_agent_memory_pool_info_t, void*))
HSA_FN(hsa_status_t, hsa_amd_memory_pool_allocate, (hsa_amd_memory_pool_t, size_t, uint32_t, void**))
HSA_FN(hsa_status_t, hsa_amd_memory_pool_free, (void*))
HSA_FN(hsa_status_t, hsa_amd_agents_allow_access, (uint32_t, const hsa_agent_t*, const uint32_t*, const void*))
HSA_FN(hsa_status_t, hsa_amd_memory_lock, (void*, size_t, hsa_agent_t*, int, void**))
HSA_FN(hsa_status_t, hsa_amd_memory_unlock, (void*))
HSA_FN(hsa_status_t, hsa_amd_memory_async_copy, (void*, hsa_agent_t, const void*, hsa_agent_t, size_t, uint32_t, const hsa_signal_t*, hsa_signal_t))
HSA_FN(hsa_status_t, hsa_amd_memory_async_copy_on_engine, (void*, hsa_agent_t, const void*, hsa_agent_t, size_t, uint32_t, const hsa_signal_t*, hsa_signal_t, hsa_amd_sdma_engine_id_t, bool))
HSA_FN(hsa_status_t, hsa_amd_memory_fill, (void*, uint32_t, size_t))
typedef struct {
    uint16_t version;
    uint16_t type;
    uint16_t num_entries;
    uint16_t traffic_class;
    hsa_signal_t completion_signal;
    void* src;
    hsa_agent_t src_agent;
    hsa_agent_t dst_agent;
    void* dst;
    size_t size;
    size_t unused_size;
    struct {
        uint16_t function;
        uint16_t scope;
        uint32_t reserved;
        void* addr;
        uint64_t value;
        uint64_t mask;
    } wait;
    struct {
        uint16_t operation;
        uint16_t scope;
        uint32_t reserved;
        void* addr;
        uint64_t data;
    } signal;
    uint64_t reserved1[1];
} sinf_hsa_copy_op_t;
_Static_assert(sizeof(sinf_hsa_copy_op_t) == 128, "hsa_amd_memory_copy_op_t must be 128 bytes");
HSA_FN(hsa_status_t, hsa_amd_memory_async_batch_copy, (const sinf_hsa_copy_op_t*, uint32_t, uint32_t, const hsa_signal_t*))
HSA_FN(hsa_status_t, hsa_queue_create, (hsa_agent_t, uint32_t, hsa_queue_type32_t, void (*)(hsa_status_t, hsa_queue_t*, void*), void*, uint32_t, uint32_t, hsa_queue_t**))
HSA_FN(hsa_status_t, hsa_queue_destroy, (hsa_queue_t*))
HSA_FN(uint64_t, hsa_queue_add_write_index_relaxed, (const hsa_queue_t*, uint64_t))
HSA_FN(hsa_status_t, hsa_signal_create, (hsa_signal_value_t, uint32_t, const hsa_agent_t*, hsa_signal_t*))
HSA_FN(hsa_status_t, hsa_signal_destroy, (hsa_signal_t))
HSA_FN(void, hsa_signal_store_screlease, (hsa_signal_t, hsa_signal_value_t))
HSA_FN(hsa_signal_value_t, hsa_signal_load_scacquire, (hsa_signal_t))
HSA_FN(hsa_signal_value_t, hsa_signal_wait_scacquire, (hsa_signal_t, hsa_signal_condition_t, hsa_signal_value_t, uint64_t, hsa_wait_state_t))
HSA_FN(hsa_status_t, hsa_code_object_reader_create_from_memory, (const void*, size_t, hsa_code_object_reader_t*))
HSA_FN(hsa_status_t, hsa_code_object_reader_destroy, (hsa_code_object_reader_t))
HSA_FN(hsa_status_t, hsa_executable_create_alt, (hsa_profile_t, hsa_default_float_rounding_mode_t, const char*, hsa_executable_t*))
HSA_FN(hsa_status_t, hsa_executable_destroy, (hsa_executable_t))
HSA_FN(hsa_status_t, hsa_executable_load_agent_code_object, (hsa_executable_t, hsa_agent_t, hsa_code_object_reader_t, const char*, hsa_loaded_code_object_t*))
HSA_FN(hsa_status_t, hsa_executable_freeze, (hsa_executable_t, const char*))
HSA_FN(hsa_status_t, hsa_executable_get_symbol_by_name, (hsa_executable_t, const char*, const hsa_agent_t*, hsa_executable_symbol_t*))
HSA_FN(hsa_status_t, hsa_executable_symbol_get_info, (hsa_executable_symbol_t, hsa_executable_symbol_info_t, void*))
HSA_FN(hsa_status_t, hsa_amd_profiling_set_profiler_enabled, (hsa_queue_t*, int))
HSA_FN(hsa_status_t, hsa_amd_profiling_get_dispatch_time, (hsa_agent_t, hsa_signal_t, hsa_amd_profiling_dispatch_time_t*))
HSA_FN(hsa_status_t, hsa_system_get_major_extension_table, (uint16_t, uint16_t, size_t, void*))
HSA_FN(hsa_status_t, hsa_amd_memory_copy_engine_status, (hsa_agent_t, hsa_agent_t, uint32_t*))
HSA_FN(hsa_status_t, hsa_amd_queue_set_priority, (hsa_queue_t*, uint32_t))
HSA_FN(hsa_status_t, hsa_amd_queue_cu_set_mask, (const hsa_queue_t*, uint32_t, const uint32_t*))
HSA_FN(hsa_status_t, hsa_amd_agent_set_attribute, (hsa_agent_t, uint32_t, void*))
HSA_FN(hsa_status_t, hsa_amd_ais_file_read, (hsa_amd_ais_file_handle_t, void*, uint64_t, int64_t, uint64_t*, int32_t*))

static hsa_status_t find_agents_cb(hsa_agent_t agent, void* data) {
    HsaEnv* env = (HsaEnv*)data;
    hsa_device_type_t dtype = 0;
    if (p_hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dtype) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (dtype == HSA_DEVICE_TYPE_GPU && env->gpu_agent == 0) {
        env->gpu_agent = agent.handle;
        p_hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, env->gpu_name);
        p_hsa_agent_get_info(agent, HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &env->gpu_cu_count);
        p_hsa_agent_get_info(agent, HSA_AGENT_INFO_WAVEFRONT_SIZE, &env->gpu_wave_size);
        p_hsa_agent_get_info(agent, HSA_AGENT_INFO_QUEUES_MAX, &env->gpu_max_queues);
        p_hsa_agent_get_info(agent, HSA_AMD_AGENT_INFO_DOMAIN, &env->gpu_pci_domain);
        p_hsa_agent_get_info(agent, HSA_AMD_AGENT_INFO_BDFID, &env->gpu_pci_bdfid);
    } else if (dtype == HSA_DEVICE_TYPE_CPU && env->cpu_agent == 0) {
        env->cpu_agent = agent.handle;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_gpu_pools_cb(hsa_amd_memory_pool_t pool, void* data) {
    HsaEnv* env = (HsaEnv*)data;
    hsa_amd_segment_t seg = 0;
    if (p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool alloc_allowed = false;
    p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed);
    if (!alloc_allowed) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    size_t sz = 0;
    p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
    p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &sz);

    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && env->gpu_coarse_pool == 0) {
        env->gpu_coarse_pool = pool.handle;
        env->gpu_vram_bytes = sz;
    }
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && env->gpu_fine_pool == 0) {
        env->gpu_fine_pool = pool.handle;
        env->gpu_has_fine_pool = 1;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_cpu_pools_cb(hsa_amd_memory_pool_t pool, void* data) {
    HsaEnv* env = (HsaEnv*)data;
    hsa_amd_segment_t seg = 0;
    if (p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS) {
        return HSA_STATUS_SUCCESS;
    }
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    bool alloc_allowed = false;
    p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed);
    if (!alloc_allowed) return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    p_hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);

    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && env->cpu_kernarg_pool == 0) {
        env->cpu_kernarg_pool = pool.handle;
    } else if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && env->cpu_fine_pool == 0) {
        env->cpu_fine_pool = pool.handle;
    }
    return HSA_STATUS_SUCCESS;
}

static void* open_hsa_so(void) {
    const char* rocm_env = getenv("ROCM_PATH");
    if (rocm_env && rocm_env[0]) {
        char buf[512];
        snprintf(buf, sizeof(buf), "%s/lib/libhsa-runtime64.so.1", rocm_env);
        void* h = dlopen(buf, RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    const char* candidates[] = {
        "/opt/rocm/lib/libhsa-runtime64.so.1",
        "libhsa-runtime64.so.1",
        "/opt/rocm/core-10.2/lib/libhsa-runtime64.so.1",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        void* h = dlopen(candidates[i], RTLD_NOW | RTLD_GLOBAL);
        if (h) return h;
    }
    return NULL;
}

#define LOAD_SYM(name) do { \
    p_##name = dlsym(g_hsa_dl, #name); \
    if (!p_##name) { snprintf(env->err, sizeof(env->err), "dlsym failed: %s", #name); return -1; } \
} while (0)

int hsa_rt_init(HsaEnv* env) {
    memset(env, 0, sizeof(*env));
    if (g_hsa_inited) {
        *env = g_env;
        return 0;
    }
    if (!g_hsa_dl) {
        g_hsa_dl = open_hsa_so();
        if (!g_hsa_dl) {
            snprintf(env->err, sizeof(env->err), "dlopen libhsa-runtime64.so.1 failed: %s", dlerror());
            return -1;
        }
    }
    struct link_map* lm = NULL;
    if (dlinfo(g_hsa_dl, RTLD_DI_LINKMAP, &lm) == 0 && lm && lm->l_name) {
        snprintf(env->hsa_so_path, sizeof(env->hsa_so_path), "%s", lm->l_name);
    }

    LOAD_SYM(hsa_init);
    LOAD_SYM(hsa_shut_down);
    LOAD_SYM(hsa_system_get_info);
    LOAD_SYM(hsa_iterate_agents);
    LOAD_SYM(hsa_agent_get_info);
    LOAD_SYM(hsa_amd_agent_iterate_memory_pools);
    LOAD_SYM(hsa_amd_memory_pool_get_info);
    LOAD_SYM(hsa_amd_agent_memory_pool_get_info);
    LOAD_SYM(hsa_amd_memory_pool_allocate);
    LOAD_SYM(hsa_amd_memory_pool_free);
    LOAD_SYM(hsa_amd_agents_allow_access);
    LOAD_SYM(hsa_amd_memory_lock);
    LOAD_SYM(hsa_amd_memory_unlock);
    LOAD_SYM(hsa_amd_memory_async_copy);
    LOAD_SYM(hsa_amd_memory_async_copy_on_engine);
    LOAD_SYM(hsa_queue_create);
    LOAD_SYM(hsa_queue_destroy);
    LOAD_SYM(hsa_queue_add_write_index_relaxed);
    LOAD_SYM(hsa_signal_create);
    LOAD_SYM(hsa_signal_destroy);
    LOAD_SYM(hsa_signal_store_screlease);
    LOAD_SYM(hsa_signal_load_scacquire);
    LOAD_SYM(hsa_signal_wait_scacquire);
    LOAD_SYM(hsa_code_object_reader_create_from_memory);
    LOAD_SYM(hsa_code_object_reader_destroy);
    LOAD_SYM(hsa_executable_create_alt);
    LOAD_SYM(hsa_executable_destroy);
    LOAD_SYM(hsa_executable_load_agent_code_object);
    LOAD_SYM(hsa_executable_freeze);
    LOAD_SYM(hsa_executable_get_symbol_by_name);
    LOAD_SYM(hsa_executable_symbol_get_info);
    LOAD_SYM(hsa_amd_profiling_set_profiler_enabled);
    LOAD_SYM(hsa_amd_profiling_get_dispatch_time);
    LOAD_SYM(hsa_system_get_major_extension_table);
    p_hsa_amd_memory_copy_engine_status = dlsym(g_hsa_dl, "hsa_amd_memory_copy_engine_status");
    p_hsa_amd_queue_set_priority = dlsym(g_hsa_dl, "hsa_amd_queue_set_priority");
    p_hsa_amd_queue_cu_set_mask = dlsym(g_hsa_dl, "hsa_amd_queue_cu_set_mask");
    p_hsa_amd_agent_set_attribute = dlsym(g_hsa_dl, "hsa_amd_agent_set_attribute");
    p_hsa_amd_ais_file_read = dlsym(g_hsa_dl, "hsa_amd_ais_file_read");
    p_hsa_amd_memory_fill = dlsym(g_hsa_dl, "hsa_amd_memory_fill");
    p_hsa_amd_memory_async_batch_copy = dlsym(g_hsa_dl, "hsa_amd_memory_async_batch_copy");

    hsa_status_t st = p_hsa_init();
    if (st != HSA_STATUS_SUCCESS) {
        snprintf(env->err, sizeof(env->err), "hsa_init failed: 0x%x", (unsigned)st);
        return -1;
    }

    p_hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &env->timestamp_freq);
    p_hsa_iterate_agents(find_agents_cb, env);
    if (!env->gpu_agent || !env->cpu_agent) {
        snprintf(env->err, sizeof(env->err), "missing HSA agents (gpu=%llu cpu=%llu)",
                 (unsigned long long)env->gpu_agent, (unsigned long long)env->cpu_agent);
        p_hsa_shut_down();
        return -1;
    }

    hsa_agent_t gpu = { env->gpu_agent };
    hsa_agent_t cpu = { env->cpu_agent };
    p_hsa_amd_agent_iterate_memory_pools(gpu, find_gpu_pools_cb, env);
    p_hsa_amd_agent_iterate_memory_pools(cpu, find_cpu_pools_cb, env);

    if (env->gpu_coarse_pool) {
        hsa_amd_memory_pool_t gpool = { env->gpu_coarse_pool };
        hsa_amd_memory_pool_access_t acc = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
        p_hsa_amd_agent_memory_pool_get_info(cpu, gpool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &acc);
        env->gpu_pool_access_from_cpu = (uint64_t)acc;
    }

    memset(&g_loader_ext, 0, sizeof(g_loader_ext));
    if (p_hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof(g_loader_ext), &g_loader_ext) == HSA_STATUS_SUCCESS) {
        g_has_loader_ext = 1;
    }

    if (p_hsa_amd_memory_copy_engine_status) {
        p_hsa_amd_memory_copy_engine_status(gpu, cpu, &env->sdma_engine_mask);
    }

    g_env = *env;
    g_hsa_inited = 1;
    return 0;
}

void hsa_rt_shutdown(void) {
    // Keep hsa_init() alive for the process lifetime so repeated Context lifecycles
    // do not tear down and re-initialize ROCr/KFD mid-process. The OS cleans up on exit.
}

int hsa_rt_load_executable(const void* elf_bytes, size_t elf_len, HsaExecutable* out, char* err, size_t err_len) {
    memset(out, 0, sizeof(*out));
    hsa_agent_t gpu = { g_env.gpu_agent };

    hsa_code_object_reader_t reader;
    hsa_status_t st = p_hsa_code_object_reader_create_from_memory(elf_bytes, elf_len, &reader);
    if (st != HSA_STATUS_SUCCESS) {
        snprintf(err, err_len, "reader_create_from_memory failed: 0x%x", (unsigned)st);
        return -1;
    }

    hsa_executable_t exec;
    st = p_hsa_executable_create_alt(HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR, NULL, &exec);
    if (st != HSA_STATUS_SUCCESS) {
        p_hsa_code_object_reader_destroy(reader);
        snprintf(err, err_len, "executable_create_alt failed: 0x%x", (unsigned)st);
        return -1;
    }

    hsa_loaded_code_object_t lco = {0};
    st = p_hsa_executable_load_agent_code_object(exec, gpu, reader, NULL, &lco);
    p_hsa_code_object_reader_destroy(reader);
    if (st != HSA_STATUS_SUCCESS) {
        p_hsa_executable_destroy(exec);
        snprintf(err, err_len, "load_agent_code_object failed: 0x%x", (unsigned)st);
        return -1;
    }

    st = p_hsa_executable_freeze(exec, NULL);
    if (st != HSA_STATUS_SUCCESS) {
        p_hsa_executable_destroy(exec);
        snprintf(err, err_len, "executable_freeze failed: 0x%x", (unsigned)st);
        return -1;
    }

    if (g_has_loader_ext && g_loader_ext.hsa_ven_amd_loader_loaded_code_object_get_info) {
        g_loader_ext.hsa_ven_amd_loader_loaded_code_object_get_info(
            lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_BASE, &out->load_base);
        g_loader_ext.hsa_ven_amd_loader_loaded_code_object_get_info(
            lco, HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_SIZE, &out->load_size);
    }

    out->executable = exec.handle;
    return 0;
}

int hsa_rt_resolve_symbol(uint64_t executable, const char* sym_name, HsaKernelSymbol* out, char* err, size_t err_len) {
    memset(out, 0, sizeof(*out));
    hsa_executable_t exec = { executable };
    hsa_agent_t gpu = { g_env.gpu_agent };
    hsa_executable_symbol_t sym;
    hsa_status_t st = p_hsa_executable_get_symbol_by_name(exec, sym_name, &gpu, &sym);
    if (st != HSA_STATUS_SUCCESS) {
        snprintf(err, err_len, "get_symbol(%s) failed: 0x%x", sym_name, (unsigned)st);
        return -1;
    }
    p_hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &out->kernel_object);
    p_hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &out->kernarg_size);
    p_hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &out->group_size);
    p_hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &out->private_size);
    return 0;
}

void hsa_rt_unload_executable(uint64_t executable) {
    if (executable) {
        hsa_executable_t exec = { executable };
        p_hsa_executable_destroy(exec);
    }
}

void* hsa_rt_alloc_vram(size_t bytes) {
    hsa_amd_memory_pool_t pool = { g_env.gpu_coarse_pool };
    void* ptr = NULL;
    if (p_hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    return ptr;
}

void* hsa_rt_alloc_vram_exec(size_t bytes) {
    hsa_amd_memory_pool_t pool = { g_env.gpu_coarse_pool };
    void* ptr = NULL;
    if (p_hsa_amd_memory_pool_allocate(pool, bytes, HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    return ptr;
}

void* hsa_rt_alloc_host_fine(size_t bytes) {
    hsa_amd_memory_pool_t pool = { g_env.cpu_fine_pool };
    void* ptr = NULL;
    if (p_hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t gpu = { g_env.gpu_agent };
    p_hsa_amd_agents_allow_access(1, &gpu, NULL, ptr);
    return ptr;
}

void* hsa_rt_alloc_kernarg(size_t bytes) {
    hsa_amd_memory_pool_t pool = { g_env.cpu_kernarg_pool };
    void* ptr = NULL;
    if (p_hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr) != HSA_STATUS_SUCCESS) return NULL;
    hsa_agent_t gpu = { g_env.gpu_agent };
    p_hsa_amd_agents_allow_access(1, &gpu, NULL, ptr);
    return ptr;
}

int hsa_rt_free(void* ptr) {
    if (!ptr) return 0;
    return (int)p_hsa_amd_memory_pool_free(ptr);
}

int hsa_rt_allow_cpu_access(void* gpu_ptr) {
    hsa_agent_t cpu = { g_env.cpu_agent };
    return (int)p_hsa_amd_agents_allow_access(1, &cpu, NULL, gpu_ptr);
}

int hsa_rt_memory_lock(void* host_ptr, size_t bytes, void** dev_ptr) {
    hsa_agent_t gpu = { g_env.gpu_agent };
    return (int)p_hsa_amd_memory_lock(host_ptr, bytes, &gpu, 1, dev_ptr);
}

int hsa_rt_memory_unlock(void* host_ptr) {
    return (int)p_hsa_amd_memory_unlock(host_ptr);
}

uint64_t hsa_rt_signal_create(int64_t initial) {
    hsa_signal_t sig = {0};
    if (p_hsa_signal_create(initial, 0, NULL, &sig) != HSA_STATUS_SUCCESS) return 0;
    return sig.handle;
}

void hsa_rt_signal_destroy(uint64_t sig_h) {
    if (sig_h) {
        hsa_signal_t sig = { sig_h };
        p_hsa_signal_destroy(sig);
    }
}

void hsa_rt_signal_store_release(uint64_t sig_h, int64_t val) {
    hsa_signal_t sig = { sig_h };
    p_hsa_signal_store_screlease(sig, val);
}

int64_t hsa_rt_signal_load_acquire(uint64_t sig_h) {
    hsa_signal_t sig = { sig_h };
    return p_hsa_signal_load_scacquire(sig);
}

int64_t hsa_rt_signal_wait_eq(uint64_t sig_h, int64_t expect, uint64_t timeout_ticks, int active_spin) {
    hsa_signal_t sig = { sig_h };
    hsa_wait_state_t ws = active_spin ? HSA_WAIT_STATE_ACTIVE : HSA_WAIT_STATE_BLOCKED;
    return p_hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, expect, timeout_ticks, ws);
}

int hsa_rt_signal_dispatch_time(uint64_t sig_h, HsaDispatchTiming* timing) {
    if (!timing) return -1;
    hsa_agent_t gpu = { g_env.gpu_agent };
    hsa_signal_t sig = { sig_h };
    hsa_amd_profiling_dispatch_time_t dt = {0, 0};
    if (p_hsa_amd_profiling_get_dispatch_time(gpu, sig, &dt) != HSA_STATUS_SUCCESS || dt.end < dt.start) {
        return -1;
    }
    timing->start_ticks = dt.start;
    timing->end_ticks = dt.end;
    timing->elapsed_us = (double)(dt.end - dt.start) * 1e6 / (double)g_env.timestamp_freq;
    return 0;
}

static void queue_err_cb(hsa_status_t st, hsa_queue_t* q, void* data) {
    (void)q; (void)data;
    fprintf(stderr, "[sinference/hsa] queue error: status=0x%x\n", (unsigned)st);
}

void* hsa_rt_queue_create(uint32_t size, int enable_profiling) {
    hsa_agent_t gpu = { g_env.gpu_agent };
    hsa_queue_t* q = NULL;
    if (p_hsa_queue_create(gpu, size, HSA_QUEUE_TYPE_SINGLE, queue_err_cb, NULL, 0, 0, &q) != HSA_STATUS_SUCCESS) {
        return NULL;
    }
    if (enable_profiling) {
        p_hsa_amd_profiling_set_profiler_enabled(q, 1);
    }
    return q;
}

void hsa_rt_queue_destroy(void* q) {
    if (q) p_hsa_queue_destroy((hsa_queue_t*)q);
}

int hsa_rt_queue_set_priority(void* q, int prio) {
    if (!q || !p_hsa_amd_queue_set_priority) return -1;
    hsa_status_t st = p_hsa_amd_queue_set_priority((hsa_queue_t*)q, (uint32_t)prio);
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}

int hsa_rt_queue_cu_set_mask(void* q, uint32_t num_bits, const uint32_t* mask) {
    if (!q || !p_hsa_amd_queue_cu_set_mask) return -1;
    hsa_status_t st = p_hsa_amd_queue_cu_set_mask((const hsa_queue_t*)q, num_bits, mask);
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}

int hsa_rt_queue_get_ring_info(void* qv, HsaQueueRingInfo* out) {
    if (!qv || !out) return -1;
    memset(out, 0, sizeof(*out));
    typedef struct {
        hsa_queue_t       hsa_queue;
        uint32_t          caps;
        uint32_t          reserved1[3];
        volatile uint64_t write_dispatch_id;
        uint32_t          group_segment_aperture_base_hi;
        uint32_t          private_segment_aperture_base_hi;
        uint32_t          max_cu_id;
        uint32_t          max_wave_id;
        volatile uint64_t max_legacy_doorbell_dispatch_id_plus_1;
        volatile uint32_t legacy_doorbell_lock;
        uint32_t          reserved2[9];
        volatile uint64_t read_dispatch_id;
    } sinf_amd_queue_prefix_t;

    typedef struct {
        int64_t kind;
        union {
            volatile int64_t   value;
            volatile uint64_t* hardware_doorbell_ptr;
        };
    } sinf_amd_signal_prefix_t;

    _Static_assert(sizeof(hsa_queue_t) == 40, "hsa_queue_t size mismatch");
    _Static_assert(offsetof(sinf_amd_queue_prefix_t, write_dispatch_id) == 56, "write_dispatch_id offset mismatch");
    _Static_assert(offsetof(sinf_amd_queue_prefix_t, read_dispatch_id) == 128, "read_dispatch_id offset mismatch");

    sinf_amd_queue_prefix_t* aq = (sinf_amd_queue_prefix_t*)qv;
    out->base_address = (uint64_t)(uintptr_t)aq->hsa_queue.base_address;
    out->size = aq->hsa_queue.size;
    out->write_dispatch_id_addr = (uint64_t)(uintptr_t)&aq->write_dispatch_id;
    out->read_dispatch_id_addr = (uint64_t)(uintptr_t)&aq->read_dispatch_id;
    out->doorbell_signal_handle = aq->hsa_queue.doorbell_signal.handle;
    if (out->doorbell_signal_handle != 0) {
        sinf_amd_signal_prefix_t* sig = (sinf_amd_signal_prefix_t*)(uintptr_t)out->doorbell_signal_handle;
        out->doorbell_kind = sig->kind;
        out->doorbell_ptr = (uint64_t)(uintptr_t)sig->hardware_doorbell_ptr;
    }
    return 0;
}

static uint16_t make_aql_header(uint16_t pkt_type, int barrier, uint16_t acq, uint16_t rel) {
    uint16_t h = (pkt_type << HSA_PACKET_HEADER_TYPE);
    if (barrier) h |= (1u << HSA_PACKET_HEADER_BARRIER);
    h |= (acq << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
    h |= (rel << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    return h;
}

int hsa_rt_dispatch_aql_async(
    void* qv,
    uint64_t kernel_object,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
    uint32_t lds_bytes,
    void* kernarg_ptr,
    int barrier,
    uint16_t fence_acquire,
    uint16_t fence_release,
    uint64_t completion_signal)
{
    hsa_queue_t* q = (hsa_queue_t*)qv;
    uint64_t idx = p_hsa_queue_add_write_index_relaxed(q, 1);
    hsa_kernel_dispatch_packet_t* pkt = &((hsa_kernel_dispatch_packet_t*)q->base_address)[idx & (q->size - 1)];

    uint16_t dims = 1;
    if (grid_z > 1 || wg_z > 1) dims = 3;
    else if (grid_y > 1 || wg_y > 1) dims = 2;

    pkt->workgroup_size_x = wg_x;
    pkt->workgroup_size_y = wg_y;
    pkt->workgroup_size_z = wg_z;
    pkt->reserved0 = 0;
    pkt->grid_size_x = grid_x;
    pkt->grid_size_y = grid_y;
    pkt->grid_size_z = grid_z;
    pkt->private_segment_size = 0;
    pkt->group_segment_size = lds_bytes;
    pkt->kernel_object = kernel_object;
    pkt->kernarg_address = kernarg_ptr;
    pkt->reserved2 = 0;
    pkt->completion_signal.handle = completion_signal;

    uint16_t header = make_aql_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, fence_acquire, fence_release);
    uint16_t setup = (dims << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    uint32_t full = (uint32_t)header | ((uint32_t)setup << 16);
    __atomic_store_n(&pkt->full_header, full, __ATOMIC_RELEASE);
    p_hsa_signal_store_screlease(q->doorbell_signal, (hsa_signal_value_t)idx);
    return 0;
}

int hsa_rt_queue_barrier_and(
    void* qv,
    const uint64_t* dep_signals,
    int dep_count,
    uint64_t completion_signal)
{
    if (dep_count > 5) return -1;
    hsa_queue_t* q = (hsa_queue_t*)qv;
    uint64_t idx = p_hsa_queue_add_write_index_relaxed(q, 1);
    hsa_barrier_and_packet_t* bp = &((hsa_barrier_and_packet_t*)q->base_address)[idx & (q->size - 1)];
    memset(bp, 0, sizeof(*bp));
    for (int i = 0; i < dep_count; i++) {
        bp->dep_signal[i].handle = dep_signals[i];
    }
    bp->completion_signal.handle = completion_signal;
    uint16_t header = make_aql_header(HSA_PACKET_TYPE_BARRIER_AND, 1, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_AGENT);
    __atomic_store_n(&bp->header, header, __ATOMIC_RELEASE);
    p_hsa_signal_store_screlease(q->doorbell_signal, (hsa_signal_value_t)idx);
    return 0;
}

int hsa_rt_dispatch_pm4_ib_async(
    void* qv,
    void* ib_ptr,
    uint32_t ib_dwords,
    int barrier,
    uint16_t fence_acquire,
    uint16_t fence_release,
    uint64_t completion_signal)
{
    if (ib_dwords == 0 || ib_dwords > 0xFFFFFu) return -1;
    hsa_queue_t* q = (hsa_queue_t*)qv;
    uint64_t idx = p_hsa_queue_add_write_index_relaxed(q, 1);
    uint8_t* slot = ((uint8_t*)q->base_address) + ((idx & (q->size - 1)) * 64);

    // hsa_ext_amd_aql_pm4_packet_t (64 bytes) for gfx1201 Compute MEC:
    //   dw[0] = header(VENDOR_SPECIFIC=0, barrier, acq, rel) | (AMD_AQL_FORMAT_PM4IB=1 << 16)
    //   dw[1..4] = PACKET3_INDIRECT_BUFFER (0xC0023F00, addr_lo, addr_hi, ib_dwords | VALID | CACHE_POLICY)
    //   dw[5] = 10 (dw_count_remain)
    //   slot[56..63] = completion_signal
    uint64_t ib_addr = (uint64_t)(uintptr_t)ib_ptr;
    uint32_t* dw = (uint32_t*)slot;
    memset(slot + 4, 0, 60);
    dw[1] = 0xC0023F00u;
    dw[2] = (uint32_t)(ib_addr & 0xFFFFFFFCull);
    dw[3] = (uint32_t)(ib_addr >> 32);
    dw[4] = (ib_dwords & 0xFFFFFu) | 0x10800000u;
    dw[5] = 10u;
    *(uint64_t*)(slot + 56) = completion_signal;

    uint16_t header = make_aql_header(HSA_PACKET_TYPE_VENDOR_SPECIFIC, barrier, fence_acquire, fence_release);
    uint32_t full0 = (uint32_t)header | (0x0001u << 16);
    __atomic_store_n(&dw[0], full0, __ATOMIC_RELEASE);
    p_hsa_signal_store_screlease(q->doorbell_signal, (hsa_signal_value_t)idx);
    return 0;
}

int hsa_rt_sdma_copy_async(
    void* dst, int dst_is_gpu,
    const void* src, int src_is_gpu,
    size_t bytes,
    uint32_t engine_mask,
    const uint64_t* dep_signals, int dep_count,
    uint64_t completion_signal)
{
    hsa_agent_t gpu = { g_env.gpu_agent };
    hsa_agent_t cpu = { g_env.cpu_agent };
    hsa_agent_t da = dst_is_gpu ? gpu : cpu;
    hsa_agent_t sa = src_is_gpu ? gpu : cpu;
    hsa_signal_t sig = { completion_signal };

    hsa_signal_t deps[8];
    const hsa_signal_t* dep_ptr = NULL;
    if (dep_count > 0) {
        if (dep_count > 8) return -1;
        for (int i = 0; i < dep_count; i++) deps[i].handle = dep_signals[i];
        dep_ptr = deps;
    }

    hsa_status_t st;
    if (engine_mask != 0) {
        st = p_hsa_amd_memory_async_copy_on_engine(
            dst, da, src, sa, bytes, (uint32_t)dep_count, dep_ptr, sig,
            (hsa_amd_sdma_engine_id_t)engine_mask, true);
    } else {
        st = p_hsa_amd_memory_async_copy(
            dst, da, src, sa, bytes, (uint32_t)dep_count, dep_ptr, sig);
    }
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}

int hsa_rt_query_persisting_l2_cache(uint64_t* cur_bytes, uint64_t* max_bytes) {
    if (!g_env.gpu_agent) return -1;
    hsa_agent_t gpu = { g_env.gpu_agent };
    size_t cur = 0, mx = 0;
    hsa_status_t st1 = p_hsa_agent_get_info(gpu, HSA_AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE, &cur);
    hsa_status_t st2 = p_hsa_agent_get_info(gpu, HSA_AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE, &mx);
    if (cur_bytes) *cur_bytes = (uint64_t)cur;
    if (max_bytes) *max_bytes = (uint64_t)mx;
    if (st2 != HSA_STATUS_SUCCESS) return (int)st2;
    if (st1 != HSA_STATUS_SUCCESS) return (int)st1;
    return 0;
}

int hsa_rt_set_persisting_l2_cache(uint64_t bytes) {
    if (!g_env.gpu_agent || !p_hsa_amd_agent_set_attribute) return -1;
    hsa_agent_t gpu = { g_env.gpu_agent };
    size_t val = (size_t)bytes;
    hsa_status_t st = p_hsa_amd_agent_set_attribute(
        gpu, HSA_AMD_AGENT_ATTRIBUTE_REQUEST_PERSISTING_L2_CACHE_SIZE, &val);
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}

int hsa_rt_ais_file_read(int fd, void* device_ptr, uint64_t size, int64_t file_offset, uint64_t* size_copied, int32_t* ais_status) {
    if (!p_hsa_amd_ais_file_read) return -1;
    hsa_amd_ais_file_handle_t h;
    memset(&h, 0, sizeof(h));
    h.fd = fd;
    uint64_t copied = 0;
    int32_t ast = 0;
    hsa_status_t st = p_hsa_amd_ais_file_read(h, device_ptr, size, file_offset, &copied, &ast);
    if (size_copied) *size_copied = copied;
    if (ais_status) *ais_status = ast;
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}

int hsa_rt_memory_fill(void* ptr, uint32_t value, size_t count_dwords) {
    if (!p_hsa_amd_memory_fill) return -1;
    hsa_status_t st = p_hsa_amd_memory_fill(ptr, value, count_dwords);
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}

int hsa_rt_memory_async_batch_copy_linear(
    void* const* dsts, int dst_is_gpu,
    const void* const* srcs, int src_is_gpu,
    const size_t* sizes,
    int count,
    uint64_t completion_signal) {
    if (!p_hsa_amd_memory_async_batch_copy) return -1;
    if (count <= 0 || count > 256) return -2;
    sinf_hsa_copy_op_t ops[256];
    memset(ops, 0, (size_t)count * sizeof(ops[0]));
    hsa_agent_t da = { dst_is_gpu ? g_env.gpu_agent : g_env.cpu_agent };
    hsa_agent_t sa = { src_is_gpu ? g_env.gpu_agent : g_env.cpu_agent };
    hsa_signal_t sig = { completion_signal };
    for (int i = 0; i < count; i++) {
        ops[i].version = 1; // HSA_AMD_MEMORY_COPY_OP_VERSION
        ops[i].type = 0;    // HSA_AMD_MEMORY_COPY_OP_LINEAR
        ops[i].completion_signal = sig;
        ops[i].src = (void*)srcs[i];
        ops[i].src_agent = sa;
        ops[i].dst_agent = da;
        ops[i].dst = dsts[i];
        ops[i].size = sizes[i];
    }
    hsa_status_t st = p_hsa_amd_memory_async_batch_copy(ops, (uint32_t)count, 0, NULL);
    return (st == HSA_STATUS_SUCCESS) ? 0 : (int)st;
}
