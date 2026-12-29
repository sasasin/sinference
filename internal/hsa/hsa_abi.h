#ifndef SINFERENCE_HSA_ABI_H
#define SINFERENCE_HSA_ABI_H

/*
 * Minimal self-contained HSA 1.x / ROCr AMD extension ABI definitions.
 * Allows building sinference without ROCm SDK headers installed; the runtime
 * dynamically loads libhsa-runtime64.so.1 via dlopen().
 *
 * Conforms to the public HSA Runtime Specification & ROCR-Runtime ABI
 * (University of Illinois/NCSA Open Source License, AMD).
 */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t hsa_status_t;
#define HSA_STATUS_SUCCESS 0

typedef struct { uint64_t handle; } hsa_agent_t;
typedef struct { uint64_t handle; } hsa_signal_t;
typedef struct { uint64_t handle; } hsa_code_object_reader_t;
typedef struct { uint64_t handle; } hsa_executable_t;
typedef struct { uint64_t handle; } hsa_loaded_code_object_t;
typedef struct { uint64_t handle; } hsa_executable_symbol_t;
typedef struct { uint64_t handle; } hsa_amd_memory_pool_t;

typedef int64_t hsa_signal_value_t;
typedef uint32_t hsa_queue_type32_t;
typedef uint32_t hsa_system_info_t;
typedef uint32_t hsa_agent_info_t;
typedef uint32_t hsa_device_type_t;
typedef uint32_t hsa_signal_condition_t;
typedef uint32_t hsa_wait_state_t;
typedef uint32_t hsa_profile_t;
typedef uint32_t hsa_default_float_rounding_mode_t;
typedef uint32_t hsa_executable_symbol_info_t;
typedef uint32_t hsa_amd_segment_t;
typedef uint32_t hsa_amd_memory_pool_info_t;
typedef uint32_t hsa_amd_agent_memory_pool_info_t;
typedef uint32_t hsa_amd_memory_pool_access_t;
typedef uint32_t hsa_amd_sdma_engine_id_t;
typedef uint32_t hsa_ven_amd_loader_loaded_code_object_info_t;

/* System info */
#define HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY 3

/* Agent info */
#define HSA_AGENT_INFO_NAME                     0
#define HSA_AGENT_INFO_WAVEFRONT_SIZE           6
#define HSA_AGENT_INFO_QUEUES_MAX               12
#define HSA_AGENT_INFO_DEVICE                   17
#define HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT               40962
#define HSA_AMD_AGENT_INFO_BDFID                            40966
#define HSA_AMD_AGENT_INFO_DOMAIN                           40975
#define HSA_AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE 0xA125
#define HSA_AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE     0xA126

#define HSA_AMD_AGENT_ATTRIBUTE_REQUEST_PERSISTING_L2_CACHE_SIZE 0

typedef struct {
    union {
        void*   handle;
        int     fd;
        uint8_t pad[8];
    };
} hsa_amd_ais_file_handle_t;

/* Device types */
#define HSA_DEVICE_TYPE_CPU 0
#define HSA_DEVICE_TYPE_GPU 1

/* Queue types */
#define HSA_QUEUE_TYPE_MULTI  0
#define HSA_QUEUE_TYPE_SINGLE 1

/* Signal wait */
#define HSA_SIGNAL_CONDITION_EQ  0
#define HSA_SIGNAL_CONDITION_NE  1
#define HSA_SIGNAL_CONDITION_LT  2
#define HSA_SIGNAL_CONDITION_GTE 3

#define HSA_WAIT_STATE_BLOCKED 0
#define HSA_WAIT_STATE_ACTIVE  1

/* Executable profile / rounding */
#define HSA_PROFILE_BASE 0
#define HSA_DEFAULT_FLOAT_ROUNDING_MODE_NEAR 2

/* Executable symbol info */
#define HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE 11
#define HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE   13
#define HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE 14
#define HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT               22

/* AMD Memory Pool */
#define HSA_AMD_SEGMENT_GLOBAL 0
#define HSA_AMD_MEMORY_POOL_INFO_SEGMENT               0
#define HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS          1
#define HSA_AMD_MEMORY_POOL_INFO_SIZE                  2
#define HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED 5
#define HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS          0

#define HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT   1
#define HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED   2
#define HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED 4
#define HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG            4

#define HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED          0
#define HSA_AMD_MEMORY_POOL_ACCESS_ALLOWED_BY_DEFAULT     1
#define HSA_AMD_MEMORY_POOL_ACCESS_DISALLOWED_BY_DEFAULT  2

/* Extensions */
#define HSA_EXTENSION_AMD_LOADER 513
#define HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_BASE 9
#define HSA_VEN_AMD_LOADER_LOADED_CODE_OBJECT_INFO_LOAD_SIZE 10

/* AQL Packet Header bitfields */
#define HSA_PACKET_TYPE_VENDOR_SPECIFIC 0
#define HSA_PACKET_TYPE_INVALID         1
#define HSA_PACKET_TYPE_KERNEL_DISPATCH 2
#define HSA_PACKET_TYPE_BARRIER_AND     3

#define HSA_PACKET_HEADER_TYPE                  0
#define HSA_PACKET_HEADER_BARRIER               8
#define HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE 9
#define HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE 11

#define HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS 0

/* Fence scopes */
#define HSA_FENCE_SCOPE_NONE   0
#define HSA_FENCE_SCOPE_AGENT  1
#define HSA_FENCE_SCOPE_SYSTEM 2

/* ABI Structs (exact 64-bit Linux x86-64 layouts) */
typedef struct {
    hsa_queue_type32_t type;
    uint32_t           features;
    void*              base_address;
    hsa_signal_t       doorbell_signal;
    uint32_t           size;
    uint32_t           reserved1;
    uint64_t           id;
} hsa_queue_t;

typedef struct {
    union {
        struct {
            uint16_t header;
            uint16_t setup;
        };
        uint32_t full_header;
    };
    uint16_t     workgroup_size_x;
    uint16_t     workgroup_size_y;
    uint16_t     workgroup_size_z;
    uint16_t     reserved0;
    uint32_t     grid_size_x;
    uint32_t     grid_size_y;
    uint32_t     grid_size_z;
    uint32_t     private_segment_size;
    uint32_t     group_segment_size;
    uint64_t     kernel_object;
    void*        kernarg_address;
    uint64_t     reserved2;
    hsa_signal_t completion_signal;
} hsa_kernel_dispatch_packet_t;

typedef struct {
    uint16_t     header;
    uint16_t     reserved0;
    uint32_t     reserved1;
    hsa_signal_t dep_signal[5];
    uint64_t     reserved2;
    hsa_signal_t completion_signal;
} hsa_barrier_and_packet_t;

typedef struct {
    uint64_t start;
    uint64_t end;
} hsa_amd_profiling_dispatch_time_t;

typedef struct {
    hsa_status_t (*reserved0)(void);
    hsa_status_t (*reserved1)(void);
    hsa_status_t (*reserved2)(void);
    hsa_status_t (*reserved3)(void);
    hsa_status_t (*hsa_ven_amd_loader_loaded_code_object_get_info)(
        hsa_loaded_code_object_t loaded_code_object,
        hsa_ven_amd_loader_loaded_code_object_info_t attribute,
        void* value);
    hsa_status_t (*reserved5)(void);
    hsa_status_t (*reserved6)(void);
} hsa_ven_amd_loader_1_03_pfn_t;

_Static_assert(sizeof(hsa_queue_t) == 40, "hsa_queue_t ABI size mismatch");
_Static_assert(sizeof(hsa_kernel_dispatch_packet_t) == 64, "hsa_kernel_dispatch_packet_t ABI size mismatch");
_Static_assert(sizeof(hsa_barrier_and_packet_t) == 64, "hsa_barrier_and_packet_t ABI size mismatch");
_Static_assert(sizeof(hsa_ven_amd_loader_1_03_pfn_t) == 56, "hsa_ven_amd_loader_1_03_pfn_t ABI size mismatch");

#ifdef __cplusplus
}
#endif

#endif
