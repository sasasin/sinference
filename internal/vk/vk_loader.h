#ifndef SINFERENCE_VK_LOADER_H
#define SINFERENCE_VK_LOADER_H

#include "vk_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sinf_vk_ctx {
    void* lib;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;

    uint32_t queue_family;
    uint32_t queue_count;
    VkQueue queues[4];

    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkDeviceSize min_host_ptr_align;

    uint32_t has_coop_matrix;
    uint32_t has_float8;
    uint32_t has_float8_coop_matrix;
    uint32_t has_bfloat16;
    uint32_t has_bfloat16_coop_matrix;
    uint32_t has_memory_budget;
    uint32_t has_ext_mem_host;
    uint32_t has_sparse_residency;
    uint32_t has_subgroup_size_control;
    uint32_t has_debug_utils;
    uint32_t has_pipeline_exec_props;
    uint32_t capture_pipe_stats;
    uint32_t has_dgc;
    uint32_t has_dgc_dynamic_layout;
    uint32_t dgc_max_indirect_pipelines;
    uint32_t dgc_max_indirect_sequences;
    uint32_t dgc_max_indirect_tokens;
    uint32_t dgc_max_indirect_stride;
    uint32_t dgc_pipeline_bind_compute;

    /* Function pointers */
    void* (*GetInstanceProcAddr)(VkInstance, const char*);
    void* (*GetDeviceProcAddr)(VkDevice, const char*);

    VkResult (*EnumerateInstanceExtensionProperties)(const char*, uint32_t*, VkExtensionProperties*);
    VkResult (*CreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
    void     (*DestroyInstance)(VkInstance, const void*);
    VkResult (*EnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
    void     (*GetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
    void     (*GetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2*);
    void     (*GetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
    void     (*GetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
    void     (*GetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
    void     (*GetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
    VkResult (*EnumerateDeviceExtensionProperties)(VkPhysicalDevice, const char*, uint32_t*, VkExtensionProperties*);
    VkResult (*GetPhysicalDeviceCooperativeMatrixPropertiesKHR)(VkPhysicalDevice, uint32_t*, VkCooperativeMatrixPropertiesKHR*);
    VkResult (*CreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);

    void     (*DestroyDevice)(VkDevice, const void*);
    void     (*GetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue*);
    VkResult (*DeviceWaitIdle)(VkDevice);
    VkResult (*QueueWaitIdle)(VkQueue);

    VkResult (*CreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
    void     (*DestroyBuffer)(VkDevice, VkBuffer, const void*);
    void     (*GetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements*);
    VkResult (*BindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkDeviceAddress (*GetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*);

    VkResult (*AllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
    void     (*FreeMemory)(VkDevice, VkDeviceMemory, const void*);
    VkResult (*MapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
    void     (*UnmapMemory)(VkDevice, VkDeviceMemory);
    VkResult (*GetMemoryHostPointerPropertiesEXT)(VkDevice, VkFlags, const void*, VkMemoryHostPointerPropertiesEXT*);
    VkResult (*QueueBindSparse)(VkQueue, uint32_t, const VkBindSparseInfo*, VkFence);

    VkResult (*CreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
    void     (*DestroyShaderModule)(VkDevice, VkShaderModule, const void*);
    VkResult (*CreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
    void     (*DestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void*);
    VkResult (*CreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
    void     (*DestroyPipeline)(VkDevice, VkPipeline, const void*);

    VkResult (*CreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
    void     (*DestroyCommandPool)(VkDevice, VkCommandPool, const void*);
    VkResult (*AllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
    void     (*FreeCommandBuffers)(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*);
    VkResult (*ResetCommandBuffer)(VkCommandBuffer, VkFlags);
    VkResult (*BeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
    VkResult (*EndCommandBuffer)(VkCommandBuffer);
    void     (*CmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
    void     (*CmdPushConstants)(VkCommandBuffer, VkPipelineLayout, VkFlags, uint32_t, uint32_t, const void*);
    void     (*CmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
    void     (*CmdDispatchIndirect)(VkCommandBuffer, VkBuffer, VkDeviceSize);
    void     (*CmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
    void     (*CmdPipelineBarrier2)(VkCommandBuffer, const VkDependencyInfo*);
    void     (*CmdWaitEvents2)(VkCommandBuffer, uint32_t, const VkEvent*, const VkDependencyInfo*);
    void     (*CmdResetQueryPool)(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t);
    void     (*CmdWriteTimestamp2)(VkCommandBuffer, VkFlags64, VkQueryPool, uint32_t);

    VkResult (*CreateFence)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
    void     (*DestroyFence)(VkDevice, VkFence, const void*);
    VkResult (*WaitForFences)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
    VkResult (*ResetFences)(VkDevice, uint32_t, const VkFence*);

    VkResult (*CreateSemaphore)(VkDevice, const VkSemaphoreCreateInfo*, const void*, VkSemaphore*);
    void     (*DestroySemaphore)(VkDevice, VkSemaphore, const void*);
    VkResult (*CreateEvent)(VkDevice, const VkEventCreateInfo*, const void*, VkEvent*);
    void     (*DestroyEvent)(VkDevice, VkEvent, const void*);
    VkResult (*SetEvent)(VkDevice, VkEvent);
    VkResult (*ResetEvent)(VkDevice, VkEvent);
    VkResult (*WaitSemaphores)(VkDevice, const VkSemaphoreWaitInfo*, uint64_t);
    VkResult (*SignalSemaphore)(VkDevice, const VkSemaphoreSignalInfo*);
    VkResult (*GetSemaphoreCounterValue)(VkDevice, VkSemaphore, uint64_t*);
    VkResult (*QueueSubmit2)(VkQueue, uint32_t, const VkSubmitInfo2*, VkFence);

    VkResult (*CreateQueryPool)(VkDevice, const VkQueryPoolCreateInfo*, const void*, VkQueryPool*);
    void     (*DestroyQueryPool)(VkDevice, VkQueryPool, const void*);
    VkResult (*GetQueryPoolResults)(VkDevice, VkQueryPool, uint32_t, uint32_t, size_t, void*, VkDeviceSize, VkFlags);

    /* Optional profiling/debug extensions */
    VkResult (*SetDebugUtilsObjectNameEXT)(VkDevice, const VkDebugUtilsObjectNameInfoEXT*);
    void     (*CmdBeginDebugUtilsLabelEXT)(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
    void     (*CmdEndDebugUtilsLabelEXT)(VkCommandBuffer);
    void     (*CmdInsertDebugUtilsLabelEXT)(VkCommandBuffer, const VkDebugUtilsLabelEXT*);
    VkResult (*GetPipelineExecutablePropertiesKHR)(VkDevice, const VkPipelineInfoKHR*, uint32_t*, VkPipelineExecutablePropertiesKHR*);
    VkResult (*GetPipelineExecutableStatisticsKHR)(VkDevice, const VkPipelineExecutableInfoKHR*, uint32_t*, VkPipelineExecutableStatisticKHR*);

    /* VK_EXT_device_generated_commands */
    void     (*GetGeneratedCommandsMemoryRequirementsEXT)(VkDevice, const VkGeneratedCommandsMemoryRequirementsInfoEXT*, VkMemoryRequirements2*);
    void     (*CmdPreprocessGeneratedCommandsEXT)(VkCommandBuffer, const VkGeneratedCommandsInfoEXT*, VkCommandBuffer);
    void     (*CmdExecuteGeneratedCommandsEXT)(VkCommandBuffer, VkBool32, const VkGeneratedCommandsInfoEXT*);
    VkResult (*CreateIndirectCommandsLayoutEXT)(VkDevice, const VkIndirectCommandsLayoutCreateInfoEXT*, const void*, VkIndirectCommandsLayoutEXT*);
    void     (*DestroyIndirectCommandsLayoutEXT)(VkDevice, VkIndirectCommandsLayoutEXT, const void*);
    VkResult (*CreateIndirectExecutionSetEXT)(VkDevice, const VkIndirectExecutionSetCreateInfoEXT*, const void*, VkIndirectExecutionSetEXT*);
    void     (*DestroyIndirectExecutionSetEXT)(VkDevice, VkIndirectExecutionSetEXT, const void*);
    void     (*UpdateIndirectExecutionSetPipelineEXT)(VkDevice, VkIndirectExecutionSetEXT, uint32_t, const VkWriteIndirectExecutionSetPipelineEXT*);

    /* Reusable per-queue timeline semaphores for zero-allocation SubmitAndWait / SubmitPairAndWait */
    VkSemaphore fast_sem[4];
    uint64_t    fast_val[4];
} sinf_vk_ctx;

VkResult sinf_vk_init(sinf_vk_ctx* ctx, char* errbuf, size_t errbuf_sz);
void     sinf_vk_destroy(sinf_vk_ctx* ctx);

VkResult sinf_vk_query_memory_budget(sinf_vk_ctx* ctx, VkDeviceSize* budgets, VkDeviceSize* usages, uint32_t* heap_count);
VkResult sinf_vk_query_coop_matrix_props(sinf_vk_ctx* ctx, VkCooperativeMatrixPropertiesKHR* out, uint32_t* count);

VkResult sinf_vk_create_buffer(sinf_vk_ctx* ctx, VkDeviceSize size, VkFlags usage, VkFlags flags, uint32_t ext_host_mem, VkBuffer* out_buf, VkMemoryRequirements* out_req);
void     sinf_vk_destroy_buffer(sinf_vk_ctx* ctx, VkBuffer buf);
VkDeviceAddress sinf_vk_buffer_bda(sinf_vk_ctx* ctx, VkBuffer buf);

VkResult sinf_vk_alloc_memory(sinf_vk_ctx* ctx, VkDeviceSize size, uint32_t mem_type_idx, uint32_t bda, VkDeviceMemory* out_mem);
VkResult sinf_vk_import_host_memory(sinf_vk_ctx* ctx, void* host_ptr, VkDeviceSize size, uint32_t mem_type_mask, uint32_t bda, VkDeviceMemory* out_mem, uint32_t* out_mem_type);
VkResult sinf_vk_bind_buffer_memory(sinf_vk_ctx* ctx, VkBuffer buf, VkDeviceMemory mem, VkDeviceSize offset);
VkResult sinf_vk_map_memory(sinf_vk_ctx* ctx, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize size, void** out_ptr);
void     sinf_vk_unmap_memory(sinf_vk_ctx* ctx, VkDeviceMemory mem);
void     sinf_vk_free_memory(sinf_vk_ctx* ctx, VkDeviceMemory mem);

VkResult sinf_vk_bind_sparse_buffer(sinf_vk_ctx* ctx, uint32_t queue_idx, VkBuffer buf, VkDeviceSize res_offset, VkDeviceSize size, VkDeviceMemory mem, VkDeviceSize mem_offset);

VkResult sinf_vk_create_compute_pipeline(sinf_vk_ctx* ctx, const uint32_t* spirv, size_t spirv_bytes, uint32_t push_const_size, uint32_t req_subgroup_size, VkShaderModule* out_mod, VkPipelineLayout* out_layout, VkPipeline* out_pipe);
VkResult sinf_vk_create_compute_pipeline_ex(sinf_vk_ctx* ctx, const uint32_t* spirv, size_t spirv_bytes, uint32_t push_const_size, uint32_t req_subgroup_size, uint32_t indirect_bindable, VkShaderModule* out_mod, VkPipelineLayout* out_layout, VkPipeline* out_pipe);
void     sinf_vk_destroy_compute_pipeline(sinf_vk_ctx* ctx, VkShaderModule mod, VkPipelineLayout layout, VkPipeline pipe);

/* VK_EXT_device_generated_commands helpers */
typedef struct sinf_dgc_token_desc {
    uint32_t type;       /* VK_INDIRECT_COMMANDS_TOKEN_TYPE_* */
    uint32_t offset;     /* byte offset within per-sequence stride */
    uint32_t pc_offset;  /* push constant range offset (for PUSH_CONSTANT) */
    uint32_t pc_size;    /* push constant range size (for PUSH_CONSTANT) */
} sinf_dgc_token_desc;

VkResult sinf_vk_create_indirect_execution_set(sinf_vk_ctx* ctx, VkPipeline initial_pipe, uint32_t max_pipelines, VkIndirectExecutionSetEXT* out_set);
void     sinf_vk_update_indirect_execution_set_pipelines(sinf_vk_ctx* ctx, VkIndirectExecutionSetEXT set, uint32_t count, const uint32_t* indices, const VkPipeline* pipes);
void     sinf_vk_destroy_indirect_execution_set(sinf_vk_ctx* ctx, VkIndirectExecutionSetEXT set);
VkResult sinf_vk_create_indirect_commands_layout(sinf_vk_ctx* ctx, VkFlags usage_flags, uint32_t stride, VkPipelineLayout pipe_layout, uint32_t token_count, const sinf_dgc_token_desc* tokens, VkIndirectCommandsLayoutEXT* out_layout);
void     sinf_vk_destroy_indirect_commands_layout(sinf_vk_ctx* ctx, VkIndirectCommandsLayoutEXT layout);
void     sinf_vk_get_generated_commands_mem_req(sinf_vk_ctx* ctx, VkIndirectExecutionSetEXT exec_set, VkPipeline fixed_pipe, VkIndirectCommandsLayoutEXT cmd_layout, uint32_t max_seq_count, VkMemoryRequirements* out_req);
void     sinf_vk_cmd_preprocess_generated_commands(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkCommandBuffer state_cb, VkIndirectExecutionSetEXT exec_set, VkPipeline fixed_pipe, VkIndirectCommandsLayoutEXT cmd_layout, VkDeviceAddress indirect_addr, VkDeviceSize indirect_size, VkDeviceAddress preprocess_addr, VkDeviceSize preprocess_size, uint32_t max_seq_count, VkDeviceAddress seq_count_addr);
void     sinf_vk_cmd_execute_generated_commands(sinf_vk_ctx* ctx, VkCommandBuffer cb, uint32_t is_preprocessed, VkIndirectExecutionSetEXT exec_set, VkPipeline fixed_pipe, VkIndirectCommandsLayoutEXT cmd_layout, VkDeviceAddress indirect_addr, VkDeviceSize indirect_size, VkDeviceAddress preprocess_addr, VkDeviceSize preprocess_size, uint32_t max_seq_count, VkDeviceAddress seq_count_addr);
void     sinf_vk_cmd_barrier_compute_to_dgc(sinf_vk_ctx* ctx, VkCommandBuffer cb);
void     sinf_vk_cmd_barrier_dgc_preprocess_to_execute(sinf_vk_ctx* ctx, VkCommandBuffer cb);

VkResult sinf_vk_create_command_pool(sinf_vk_ctx* ctx, VkCommandPool* out_pool);
void     sinf_vk_destroy_command_pool(sinf_vk_ctx* ctx, VkCommandPool pool);
VkResult sinf_vk_alloc_command_buffer(sinf_vk_ctx* ctx, VkCommandPool pool, VkCommandBuffer* out_cb);
void     sinf_vk_free_command_buffer(sinf_vk_ctx* ctx, VkCommandPool pool, VkCommandBuffer cb);
VkResult sinf_vk_begin_cmd(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkFlags usage_flags);
VkResult sinf_vk_end_cmd(sinf_vk_ctx* ctx, VkCommandBuffer cb);
void     sinf_vk_cmd_bind_dispatch(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout, const void* push_data, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz);
void     sinf_vk_cmd_bind_dispatch_indirect(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout, const void* push_data, uint32_t push_size, VkBuffer indirect_buf, VkDeviceSize offset);
void     sinf_vk_cmd_barrier_compute(sinf_vk_ctx* ctx, VkCommandBuffer cb);
void     sinf_vk_cmd_barrier_compute_indirect(sinf_vk_ctx* ctx, VkCommandBuffer cb);
void     sinf_vk_cmd_barrier_host_to_compute(sinf_vk_ctx* ctx, VkCommandBuffer cb);
VkResult sinf_vk_create_event(sinf_vk_ctx* ctx, VkEvent* out_ev);
void     sinf_vk_destroy_event(sinf_vk_ctx* ctx, VkEvent ev);
VkResult sinf_vk_set_event(sinf_vk_ctx* ctx, VkEvent ev);
VkResult sinf_vk_reset_event(sinf_vk_ctx* ctx, VkEvent ev);
void     sinf_vk_cmd_wait_event_host(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkEvent ev);
void     sinf_vk_cmd_wait_event_host_noflush(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkEvent ev);
void     sinf_vk_cmd_copy_buffer(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize size);
void     sinf_vk_cmd_reset_queries(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkQueryPool qp, uint32_t first, uint32_t count);
void     sinf_vk_cmd_write_timestamp(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkFlags64 stage, VkQueryPool qp, uint32_t query);

VkResult sinf_vk_create_timeline_semaphore(sinf_vk_ctx* ctx, uint64_t initial_val, VkSemaphore* out_sem);
void     sinf_vk_destroy_semaphore(sinf_vk_ctx* ctx, VkSemaphore sem);
VkResult sinf_vk_wait_timeline_semaphore(sinf_vk_ctx* ctx, VkSemaphore sem, uint64_t val, uint64_t timeout_ns);
VkResult sinf_vk_get_semaphore_value(sinf_vk_ctx* ctx, VkSemaphore sem, uint64_t* out_val);

VkResult sinf_vk_submit_and_wait(sinf_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb);
VkResult sinf_vk_submit_pair_and_wait(sinf_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb1, VkCommandBuffer cb2);
VkResult sinf_vk_submit_timeline(sinf_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb,
                                 VkSemaphore wait_sem, uint64_t wait_val, VkFlags64 wait_stage,
                                 VkSemaphore sig_sem, uint64_t sig_val, VkFlags64 sig_stage);

VkResult sinf_vk_create_timestamp_pool(sinf_vk_ctx* ctx, uint32_t count, VkQueryPool* out_qp);
void     sinf_vk_destroy_query_pool(sinf_vk_ctx* ctx, VkQueryPool qp);
VkResult sinf_vk_get_timestamps(sinf_vk_ctx* ctx, VkQueryPool qp, uint32_t first, uint32_t count, uint64_t* out_vals);
VkResult sinf_vk_queue_wait_idle(sinf_vk_ctx* ctx, uint32_t queue_idx);
VkResult sinf_vk_device_wait_idle(sinf_vk_ctx* ctx);

typedef struct sinf_pipe_stat {
    char     name[256];
    uint32_t format; /* 0=bool, 1=i64, 2=u64, 3=f64 */
    int64_t  i64;
    uint64_t u64;
    double   f64;
} sinf_pipe_stat;

void     sinf_vk_set_capture_pipe_stats(sinf_vk_ctx* ctx, uint32_t enable);
VkResult sinf_vk_set_pipeline_name(sinf_vk_ctx* ctx, VkPipeline pipe, const char* name);
void     sinf_vk_cmd_begin_label(sinf_vk_ctx* ctx, VkCommandBuffer cb, const char* name, float r, float g, float b);
void     sinf_vk_cmd_end_label(sinf_vk_ctx* ctx, VkCommandBuffer cb);
VkResult sinf_vk_get_pipeline_stats(sinf_vk_ctx* ctx, VkPipeline pipe, uint32_t* out_subgroup_size, sinf_pipe_stat* out_stats, uint32_t* inout_count);

#ifdef __cplusplus
}
#endif

#endif /* SINFERENCE_VK_LOADER_H */
