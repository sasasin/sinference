#include "vk_loader.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int has_ext(const VkExtensionProperties* exts, uint32_t count, const char* name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) {
            return 1;
        }
    }
    return 0;
}

#define LOAD_INST(fn) \
    ctx->fn = ctx->GetInstanceProcAddr(ctx->instance, "vk" #fn); \
    if (!ctx->fn) { snprintf(errbuf, errbuf_sz, "missing instance proc vk" #fn); return -1; }

#define LOAD_DEV(fn) \
    ctx->fn = ctx->GetDeviceProcAddr(ctx->device, "vk" #fn); \
    if (!ctx->fn) { snprintf(errbuf, errbuf_sz, "missing device proc vk" #fn); return -1; }

VkResult sinf_vk_init(sinf_vk_ctx* ctx, char* errbuf, size_t errbuf_sz) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!ctx->lib) {
        snprintf(errbuf, errbuf_sz, "dlopen(libvulkan.so.1) failed: %s", dlerror());
        return -1;
    }

    ctx->GetInstanceProcAddr = dlsym(ctx->lib, "vkGetInstanceProcAddr");
    if (!ctx->GetInstanceProcAddr) {
        snprintf(errbuf, errbuf_sz, "dlsym(vkGetInstanceProcAddr) failed");
        return -1;
    }

    ctx->EnumerateInstanceExtensionProperties =
        ctx->GetInstanceProcAddr(NULL, "vkEnumerateInstanceExtensionProperties");
    ctx->CreateInstance = ctx->GetInstanceProcAddr(NULL, "vkCreateInstance");
    if (!ctx->CreateInstance) {
        snprintf(errbuf, errbuf_sz, "missing vkCreateInstance");
        return -1;
    }

    const char* inst_exts[4];
    uint32_t inst_ext_count = 0;
    if (ctx->EnumerateInstanceExtensionProperties) {
        uint32_t ie_count = 0;
        if (ctx->EnumerateInstanceExtensionProperties(NULL, &ie_count, NULL) == VK_SUCCESS && ie_count > 0) {
            VkExtensionProperties* ies = calloc(ie_count, sizeof(VkExtensionProperties));
            if (ies && ctx->EnumerateInstanceExtensionProperties(NULL, &ie_count, ies) == VK_SUCCESS) {
                if (has_ext(ies, ie_count, "VK_EXT_debug_utils")) {
                    inst_exts[inst_ext_count++] = "VK_EXT_debug_utils";
                    ctx->has_debug_utils = 1;
                }
            }
            free(ies);
        }
    }

    VkApplicationInfo app = {0};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "sinference";
    app.applicationVersion = 1;
    app.pEngineName = "sinference";
    app.engineVersion = 1;
    app.apiVersion = VK_API_VERSION_1_4;

    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = inst_ext_count;
    ici.ppEnabledExtensionNames = inst_exts;

    VkResult r = ctx->CreateInstance(&ici, NULL, &ctx->instance);
    if (r != VK_SUCCESS) {
        /* Fallback to 1.3 if loader caps instance API version */
        app.apiVersion = VK_API_VERSION_1_3;
        r = ctx->CreateInstance(&ici, NULL, &ctx->instance);
        if (r != VK_SUCCESS) {
            snprintf(errbuf, errbuf_sz, "vkCreateInstance failed: %d", r);
            return r;
        }
    }

    LOAD_INST(DestroyInstance);
    LOAD_INST(EnumeratePhysicalDevices);
    LOAD_INST(GetPhysicalDeviceProperties);
    LOAD_INST(GetPhysicalDeviceProperties2);
    LOAD_INST(GetPhysicalDeviceFeatures2);
    LOAD_INST(GetPhysicalDeviceMemoryProperties);
    LOAD_INST(GetPhysicalDeviceMemoryProperties2);
    LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(EnumerateDeviceExtensionProperties);
    LOAD_INST(CreateDevice);
    LOAD_INST(GetDeviceProcAddr);
    ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR =
        ctx->GetInstanceProcAddr(ctx->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    uint32_t pd_count = 0;
    r = ctx->EnumeratePhysicalDevices(ctx->instance, &pd_count, NULL);
    if (r != VK_SUCCESS || pd_count == 0) {
        snprintf(errbuf, errbuf_sz, "no Vulkan physical devices found (r=%d, count=%u)", r, pd_count);
        return -1;
    }
    VkPhysicalDevice* pds = calloc(pd_count, sizeof(VkPhysicalDevice));
    ctx->EnumeratePhysicalDevices(ctx->instance, &pd_count, pds);

    /* Prefer discrete AMD GPU (vendorID 0x1002, deviceType 2) */
    VkPhysicalDevice chosen = pds[0];
    for (uint32_t i = 0; i < pd_count; i++) {
        VkPhysicalDeviceProperties p = {0};
        ctx->GetPhysicalDeviceProperties(pds[i], &p);
        if (p.vendorID == 0x1002 && p.deviceType == 2) {
            chosen = pds[i];
            break;
        }
        if (p.deviceType == 2) {
            chosen = pds[i];
        }
    }
    free(pds);
    ctx->phys = chosen;

    /* Query properties + external memory host properties */
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_host_props = {0};
    ext_host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2 = {0};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &ext_host_props;
    ctx->GetPhysicalDeviceProperties2(ctx->phys, &props2);
    ctx->props = props2.properties;
    ctx->min_host_ptr_align = ext_host_props.minImportedHostPointerAlignment;

    ctx->GetPhysicalDeviceMemoryProperties(ctx->phys, &ctx->mem_props);

    /* Enumerate extensions */
    uint32_t ext_count = 0;
    ctx->EnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, NULL);
    VkExtensionProperties* exts = calloc(ext_count, sizeof(VkExtensionProperties));
    ctx->EnumerateDeviceExtensionProperties(ctx->phys, NULL, &ext_count, exts);

    const char* enabled_exts[16];
    uint32_t enabled_ext_count = 0;

    int ext_coop = has_ext(exts, ext_count, "VK_KHR_cooperative_matrix");
    int ext_f8   = has_ext(exts, ext_count, "VK_EXT_shader_float8");
    int ext_bf16 = has_ext(exts, ext_count, "VK_KHR_shader_bfloat16");
    int ext_mbud = has_ext(exts, ext_count, "VK_EXT_memory_budget");
    int ext_host = has_ext(exts, ext_count, "VK_EXT_external_memory_host");
    int ext_wmel = has_ext(exts, ext_count, "VK_KHR_workgroup_memory_explicit_layout");
    int ext_pexec = has_ext(exts, ext_count, "VK_KHR_pipeline_executable_properties");
    int ext_m5 = has_ext(exts, ext_count, "VK_KHR_maintenance5");
    int ext_dgc = has_ext(exts, ext_count, "VK_EXT_device_generated_commands");

    if (ext_coop) { enabled_exts[enabled_ext_count++] = "VK_KHR_cooperative_matrix"; }
    if (ext_f8)   { enabled_exts[enabled_ext_count++] = "VK_EXT_shader_float8"; }
    if (ext_bf16) { enabled_exts[enabled_ext_count++] = "VK_KHR_shader_bfloat16"; }
    if (ext_mbud) { enabled_exts[enabled_ext_count++] = "VK_EXT_memory_budget"; ctx->has_memory_budget = 1; }
    if (ext_host) { enabled_exts[enabled_ext_count++] = "VK_EXT_external_memory_host"; ctx->has_ext_mem_host = 1; }
    if (ext_wmel) { enabled_exts[enabled_ext_count++] = "VK_KHR_workgroup_memory_explicit_layout"; }
    if (ext_pexec) { enabled_exts[enabled_ext_count++] = "VK_KHR_pipeline_executable_properties"; }
    if (ext_dgc) {
        if (ext_m5 && ctx->props.apiVersion < VK_API_VERSION_1_4) {
            enabled_exts[enabled_ext_count++] = "VK_KHR_maintenance5";
        }
        enabled_exts[enabled_ext_count++] = "VK_EXT_device_generated_commands";
    }
    free(exts);

    if (ext_dgc) {
        VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgc_props = {0};
        dgc_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2dgc = {0};
        p2dgc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2dgc.pNext = &dgc_props;
        ctx->GetPhysicalDeviceProperties2(ctx->phys, &p2dgc);
        ctx->dgc_max_indirect_pipelines = dgc_props.maxIndirectPipelineCount;
        ctx->dgc_max_indirect_sequences = dgc_props.maxIndirectSequenceCount;
        ctx->dgc_max_indirect_tokens = dgc_props.maxIndirectCommandsTokenCount;
        ctx->dgc_max_indirect_stride = dgc_props.maxIndirectCommandsIndirectStride;
        ctx->dgc_pipeline_bind_compute = (dgc_props.supportedIndirectCommandsShaderStagesPipelineBinding & VK_SHADER_STAGE_COMPUTE_BIT) ? 1 : 0;
    }

    /* Query supported features via pNext chain */
    VkPhysicalDevice8BitStorageFeatures f_8bit = {0};
    f_8bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;

    VkPhysicalDevice16BitStorageFeatures f_16bit = {0};
    f_16bit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;

    VkPhysicalDeviceShaderFloat16Int8Features f_f16i8 = {0};
    f_f16i8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;

    VkPhysicalDeviceVulkanMemoryModelFeatures f_vmm = {0};
    f_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;

    VkPhysicalDeviceBufferDeviceAddressFeatures f_bda = {0};
    f_bda.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;

    VkPhysicalDeviceTimelineSemaphoreFeatures f_tl = {0};
    f_tl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;

    VkPhysicalDeviceSubgroupSizeControlFeatures f_sg = {0};
    f_sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;

    VkPhysicalDeviceSynchronization2Features f_sync2 = {0};
    f_sync2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES;

    VkPhysicalDeviceShaderIntegerDotProductFeatures f_idp = {0};
    f_idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;

    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR f_wmel = {0};
    f_wmel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coop = {0};
    f_coop.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceShaderFloat8FeaturesEXT f_f8 = {0};
    f_f8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;

    VkPhysicalDeviceShaderBfloat16FeaturesKHR f_bf16 = {0};
    f_bf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR f_pexec = {0};
    f_pexec.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;

    VkPhysicalDeviceMaintenance5Features f_m5 = {0};
    f_m5.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES;

    VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT f_dgc = {0};
    f_dgc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT;

    void** tail = NULL;
    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    tail = &f2.pNext;
    *tail = &f_8bit;  tail = &f_8bit.pNext;
    *tail = &f_16bit; tail = &f_16bit.pNext;
    *tail = &f_f16i8; tail = &f_f16i8.pNext;
    *tail = &f_vmm;   tail = &f_vmm.pNext;
    *tail = &f_bda;   tail = &f_bda.pNext;
    *tail = &f_tl;    tail = &f_tl.pNext;
    *tail = &f_sg;    tail = &f_sg.pNext;
    *tail = &f_sync2; tail = &f_sync2.pNext;
    *tail = &f_idp;   tail = &f_idp.pNext;
    if (ext_wmel)  { *tail = &f_wmel;  tail = &f_wmel.pNext; }
    if (ext_coop)  { *tail = &f_coop;  tail = &f_coop.pNext; }
    if (ext_f8)    { *tail = &f_f8;    tail = &f_f8.pNext; }
    if (ext_bf16)  { *tail = &f_bf16;  tail = &f_bf16.pNext; }
    if (ext_pexec) { *tail = &f_pexec; tail = &f_pexec.pNext; }
    if (ext_dgc) {
        if (ext_m5 || ctx->props.apiVersion >= VK_API_VERSION_1_4) {
            *tail = &f_m5; tail = &f_m5.pNext;
        }
        *tail = &f_dgc; tail = &f_dgc.pNext;
    }

    ctx->GetPhysicalDeviceFeatures2(ctx->phys, &f2);

    ctx->has_coop_matrix = (ext_coop && f_coop.cooperativeMatrix) ? 1 : 0;
    ctx->has_float8 = (ext_f8 && f_f8.shaderFloat8) ? 1 : 0;
    ctx->has_float8_coop_matrix = (ext_f8 && f_f8.shaderFloat8CooperativeMatrix) ? 1 : 0;
    ctx->has_bfloat16 = (ext_bf16 && f_bf16.shaderBFloat16Type) ? 1 : 0;
    ctx->has_bfloat16_coop_matrix = (ext_bf16 && f_bf16.shaderBFloat16CooperativeMatrix) ? 1 : 0;
    ctx->has_sparse_residency = (f2.features.sparseBinding && f2.features.sparseResidencyBuffer) ? 1 : 0;
    ctx->has_subgroup_size_control = (f_sg.subgroupSizeControl && f_sg.computeFullSubgroups) ? 1 : 0;
    ctx->has_pipeline_exec_props = (ext_pexec && f_pexec.pipelineExecutableInfo) ? 1 : 0;
    ctx->has_dgc = (ext_dgc && f_dgc.deviceGeneratedCommands && f_m5.maintenance5) ? 1 : 0;
    ctx->has_dgc_dynamic_layout = (ctx->has_dgc && f_dgc.dynamicGeneratedPipelineLayout) ? 1 : 0;

    /* Find best compute+transfer+sparse queue family (prefer dedicated async compute family with >=4 queues) */
    uint32_t qf_count = 0;
    ctx->GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, NULL);
    VkQueueFamilyProperties* qfs = calloc(qf_count, sizeof(VkQueueFamilyProperties));
    ctx->GetPhysicalDeviceQueueFamilyProperties(ctx->phys, &qf_count, qfs);

    uint32_t best_qf = UINT32_MAX;
    uint32_t best_qcount = 0;
    for (uint32_t i = 0; i < qf_count; i++) {
        VkFlags req = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
        if ((qfs[i].queueFlags & req) == req) {
            int is_dedicated_compute = ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0);
            if (best_qf == UINT32_MAX ||
                (is_dedicated_compute && qfs[i].queueCount >= best_qcount) ||
                qfs[i].queueCount > best_qcount) {
                best_qf = i;
                best_qcount = qfs[i].queueCount;
            }
        }
    }
    free(qfs);
    if (best_qf == UINT32_MAX) {
        snprintf(errbuf, errbuf_sz, "no compute+transfer queue family found");
        return -1;
    }

    ctx->queue_family = best_qf;
    ctx->queue_count = best_qcount > 4 ? 4 : best_qcount;

    float prios[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->queue_family;
    qci.queueCount = ctx->queue_count;
    qci.pQueuePriorities = prios;

    /* Enable only what we actually need, keeping queried feature chain clean */
    VkPhysicalDeviceFeatures core_feats = {0};
    core_feats.shaderInt64 = f2.features.shaderInt64;
    core_feats.shaderInt16 = f2.features.shaderInt16;
    core_feats.shaderFloat64 = f2.features.shaderFloat64;
    core_feats.sparseBinding = f2.features.sparseBinding;
    core_feats.sparseResidencyBuffer = f2.features.sparseResidencyBuffer;

    /* Clear captureReplay / multiDevice flags we don't need */
    f_bda.bufferDeviceAddressCaptureReplay = VK_FALSE;
    f_bda.bufferDeviceAddressMultiDevice = VK_FALSE;
    f_coop.cooperativeMatrixRobustBufferAccess = VK_FALSE;

    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = f2.pNext;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = enabled_ext_count;
    dci.ppEnabledExtensionNames = enabled_exts;
    dci.pEnabledFeatures = &core_feats;

    r = ctx->CreateDevice(ctx->phys, &dci, NULL, &ctx->device);
    if (r != VK_SUCCESS) {
        snprintf(errbuf, errbuf_sz, "vkCreateDevice failed: %d", r);
        return r;
    }

    LOAD_DEV(DestroyDevice);
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(DeviceWaitIdle);
    LOAD_DEV(QueueWaitIdle);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(GetBufferDeviceAddress);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    if (ctx->has_ext_mem_host) {
        LOAD_DEV(GetMemoryHostPointerPropertiesEXT);
    }
    LOAD_DEV(QueueBindSparse);
    LOAD_DEV(CreateShaderModule);
    LOAD_DEV(DestroyShaderModule);
    LOAD_DEV(CreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout);
    LOAD_DEV(CreateComputePipelines);
    LOAD_DEV(DestroyPipeline);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(FreeCommandBuffers);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(CmdBindPipeline);
    LOAD_DEV(CmdPushConstants);
    LOAD_DEV(CmdDispatch);
    LOAD_DEV(CmdDispatchIndirect);
    LOAD_DEV(CmdCopyBuffer);
    LOAD_DEV(CmdPipelineBarrier2);
    LOAD_DEV(CmdWaitEvents2);
    LOAD_DEV(CmdResetQueryPool);
    LOAD_DEV(CmdWriteTimestamp2);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(ResetFences);
    LOAD_DEV(CreateSemaphore);
    LOAD_DEV(DestroySemaphore);
    LOAD_DEV(CreateEvent);
    LOAD_DEV(DestroyEvent);
    LOAD_DEV(SetEvent);
    LOAD_DEV(ResetEvent);
    LOAD_DEV(WaitSemaphores);
    LOAD_DEV(SignalSemaphore);
    LOAD_DEV(GetSemaphoreCounterValue);
    LOAD_DEV(QueueSubmit2);
    LOAD_DEV(CreateQueryPool);
    LOAD_DEV(DestroyQueryPool);
    LOAD_DEV(GetQueryPoolResults);

    if (ctx->has_debug_utils) {
        ctx->SetDebugUtilsObjectNameEXT = ctx->GetDeviceProcAddr(ctx->device, "vkSetDebugUtilsObjectNameEXT");
        ctx->CmdBeginDebugUtilsLabelEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCmdBeginDebugUtilsLabelEXT");
        ctx->CmdEndDebugUtilsLabelEXT   = ctx->GetDeviceProcAddr(ctx->device, "vkCmdEndDebugUtilsLabelEXT");
        ctx->CmdInsertDebugUtilsLabelEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCmdInsertDebugUtilsLabelEXT");
    }
    if (ctx->has_pipeline_exec_props) {
        ctx->GetPipelineExecutablePropertiesKHR = ctx->GetDeviceProcAddr(ctx->device, "vkGetPipelineExecutablePropertiesKHR");
        ctx->GetPipelineExecutableStatisticsKHR = ctx->GetDeviceProcAddr(ctx->device, "vkGetPipelineExecutableStatisticsKHR");
        if (!ctx->GetPipelineExecutablePropertiesKHR || !ctx->GetPipelineExecutableStatisticsKHR) {
            ctx->has_pipeline_exec_props = 0;
        }
    }
    if (ctx->has_dgc) {
        ctx->GetGeneratedCommandsMemoryRequirementsEXT = ctx->GetDeviceProcAddr(ctx->device, "vkGetGeneratedCommandsMemoryRequirementsEXT");
        ctx->CmdPreprocessGeneratedCommandsEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCmdPreprocessGeneratedCommandsEXT");
        ctx->CmdExecuteGeneratedCommandsEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCmdExecuteGeneratedCommandsEXT");
        ctx->CreateIndirectCommandsLayoutEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCreateIndirectCommandsLayoutEXT");
        ctx->DestroyIndirectCommandsLayoutEXT = ctx->GetDeviceProcAddr(ctx->device, "vkDestroyIndirectCommandsLayoutEXT");
        ctx->CreateIndirectExecutionSetEXT = ctx->GetDeviceProcAddr(ctx->device, "vkCreateIndirectExecutionSetEXT");
        ctx->DestroyIndirectExecutionSetEXT = ctx->GetDeviceProcAddr(ctx->device, "vkDestroyIndirectExecutionSetEXT");
        ctx->UpdateIndirectExecutionSetPipelineEXT = ctx->GetDeviceProcAddr(ctx->device, "vkUpdateIndirectExecutionSetPipelineEXT");
        if (!ctx->GetGeneratedCommandsMemoryRequirementsEXT ||
            !ctx->CmdPreprocessGeneratedCommandsEXT ||
            !ctx->CmdExecuteGeneratedCommandsEXT ||
            !ctx->CreateIndirectCommandsLayoutEXT ||
            !ctx->DestroyIndirectCommandsLayoutEXT ||
            !ctx->CreateIndirectExecutionSetEXT ||
            !ctx->DestroyIndirectExecutionSetEXT ||
            !ctx->UpdateIndirectExecutionSetPipelineEXT) {
            ctx->has_dgc = 0;
            ctx->has_dgc_dynamic_layout = 0;
        }
    }

    for (uint32_t i = 0; i < ctx->queue_count; i++) {
        ctx->GetDeviceQueue(ctx->device, ctx->queue_family, i, &ctx->queues[i]);
        VkSemaphoreTypeCreateInfo st = {0};
        st.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        st.initialValue = 0;
        VkSemaphoreCreateInfo sci = {0};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &st;
        ctx->CreateSemaphore(ctx->device, &sci, NULL, &ctx->fast_sem[i]);
        ctx->fast_val[i] = 0;
    }

    return VK_SUCCESS;
}

void sinf_vk_destroy(sinf_vk_ctx* ctx) {
    if (!ctx) return;
    if (ctx->device && ctx->DeviceWaitIdle) {
        ctx->DeviceWaitIdle(ctx->device);
    }
    if (ctx->device && ctx->DestroySemaphore) {
        for (uint32_t i = 0; i < ctx->queue_count && i < 4; i++) {
            if (ctx->fast_sem[i]) {
                ctx->DestroySemaphore(ctx->device, ctx->fast_sem[i], NULL);
                ctx->fast_sem[i] = VK_NULL_HANDLE;
            }
        }
    }
    if (ctx->device && ctx->DestroyDevice) {
        ctx->DestroyDevice(ctx->device, NULL);
        ctx->device = NULL;
    }
    if (ctx->instance && ctx->DestroyInstance) {
        ctx->DestroyInstance(ctx->instance, NULL);
        ctx->instance = NULL;
    }
    if (ctx->lib) {
        dlclose(ctx->lib);
        ctx->lib = NULL;
    }
}

VkResult sinf_vk_query_memory_budget(sinf_vk_ctx* ctx, VkDeviceSize* budgets, VkDeviceSize* usages, uint32_t* heap_count) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2 = {0};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    if (ctx->has_memory_budget) {
        mp2.pNext = &mb;
    }
    ctx->GetPhysicalDeviceMemoryProperties2(ctx->phys, &mp2);
    uint32_t hc = mp2.memoryProperties.memoryHeapCount;
    if (heap_count) *heap_count = hc;
    for (uint32_t i = 0; i < hc; i++) {
        if (budgets) budgets[i] = ctx->has_memory_budget ? mb.heapBudget[i] : mp2.memoryProperties.memoryHeaps[i].size;
        if (usages)  usages[i]  = ctx->has_memory_budget ? mb.heapUsage[i] : 0;
    }
    return VK_SUCCESS;
}

VkResult sinf_vk_query_coop_matrix_props(sinf_vk_ctx* ctx, VkCooperativeMatrixPropertiesKHR* out, uint32_t* count) {
    if (!ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR) {
        *count = 0;
        return VK_SUCCESS;
    }
    if (out != NULL) {
        for (uint32_t i = 0; i < *count; i++) {
            memset(&out[i], 0, sizeof(out[i]));
            out[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        }
    }
    return ctx->GetPhysicalDeviceCooperativeMatrixPropertiesKHR(ctx->phys, count, out);
}

VkResult sinf_vk_create_buffer(sinf_vk_ctx* ctx, VkDeviceSize size, VkFlags usage, VkFlags flags, uint32_t ext_host_mem, VkBuffer* out_buf, VkMemoryRequirements* out_req) {
    VkExternalMemoryBufferCreateInfo ext_bi = {0};
    ext_bi.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_bi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferUsageFlags2CreateInfo usage2 = {0};
    usage2.sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO;
    usage2.usage = (VkFlags64)usage;

    VkBufferCreateInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    const void* pnext = NULL;
    if (ext_host_mem) {
        ext_bi.pNext = pnext;
        pnext = &ext_bi;
    }
    if ((usage & (VkFlags)VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT) != 0) {
        usage2.pNext = pnext;
        pnext = &usage2;
        bi.usage = usage & ~(VkFlags)VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT;
    } else {
        bi.usage = usage;
    }
    bi.pNext = pnext;
    bi.flags = flags;
    bi.size = size;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkResult r = ctx->CreateBuffer(ctx->device, &bi, NULL, out_buf);
    if (r != VK_SUCCESS) return r;
    if (out_req) {
        ctx->GetBufferMemoryRequirements(ctx->device, *out_buf, out_req);
    }
    return VK_SUCCESS;
}

void sinf_vk_destroy_buffer(sinf_vk_ctx* ctx, VkBuffer buf) {
    if (buf) ctx->DestroyBuffer(ctx->device, buf, NULL);
}

VkDeviceAddress sinf_vk_buffer_bda(sinf_vk_ctx* ctx, VkBuffer buf) {
    VkBufferDeviceAddressInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    ai.buffer = buf;
    return ctx->GetBufferDeviceAddress(ctx->device, &ai);
}

VkResult sinf_vk_alloc_memory(sinf_vk_ctx* ctx, VkDeviceSize size, uint32_t mem_type_idx, uint32_t bda, VkDeviceMemory* out_mem) {
    VkMemoryAllocateFlagsInfo fl = {0};
    fl.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = bda ? &fl : NULL;
    ai.allocationSize = size;
    ai.memoryTypeIndex = mem_type_idx;

    return ctx->AllocateMemory(ctx->device, &ai, NULL, out_mem);
}

VkResult sinf_vk_import_host_memory(sinf_vk_ctx* ctx, void* host_ptr, VkDeviceSize size, uint32_t mem_type_mask, uint32_t bda, VkDeviceMemory* out_mem, uint32_t* out_mem_type) {
    if (!ctx->has_ext_mem_host || !ctx->GetMemoryHostPointerPropertiesEXT) {
        return -1;
    }
    VkMemoryHostPointerPropertiesEXT hp = {0};
    hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    VkResult r = ctx->GetMemoryHostPointerPropertiesEXT(
        ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &hp);
    if (r != VK_SUCCESS) return r;

    uint32_t allowed = hp.memoryTypeBits & (mem_type_mask ? mem_type_mask : 0xFFFFFFFFU);
    uint32_t chosen = UINT32_MAX;
    /* Prefer HOST_CACHED | HOST_COHERENT | HOST_VISIBLE */
    for (uint32_t i = 0; i < ctx->mem_props.memoryTypeCount; i++) {
        if ((allowed & (1U << i)) != 0) {
            VkFlags f = ctx->mem_props.memoryTypes[i].propertyFlags;
            if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
                chosen = i;
                break;
            }
            if (chosen == UINT32_MAX) chosen = i;
        }
    }
    if (chosen == UINT32_MAX) return -2;

    VkMemoryAllocateFlagsInfo fl = {0};
    fl.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkImportMemoryHostPointerInfoEXT imp = {0};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.pNext = bda ? &fl : NULL;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = host_ptr;

    VkMemoryAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &imp;
    ai.allocationSize = size;
    ai.memoryTypeIndex = chosen;

    if (out_mem_type) *out_mem_type = chosen;
    return ctx->AllocateMemory(ctx->device, &ai, NULL, out_mem);
}

VkResult sinf_vk_bind_buffer_memory(sinf_vk_ctx* ctx, VkBuffer buf, VkDeviceMemory mem, VkDeviceSize offset) {
    return ctx->BindBufferMemory(ctx->device, buf, mem, offset);
}

VkResult sinf_vk_map_memory(sinf_vk_ctx* ctx, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize size, void** out_ptr) {
    return ctx->MapMemory(ctx->device, mem, offset, size, 0, out_ptr);
}

void sinf_vk_unmap_memory(sinf_vk_ctx* ctx, VkDeviceMemory mem) {
    ctx->UnmapMemory(ctx->device, mem);
}

void sinf_vk_free_memory(sinf_vk_ctx* ctx, VkDeviceMemory mem) {
    if (mem) ctx->FreeMemory(ctx->device, mem, NULL);
}

VkResult sinf_vk_bind_sparse_buffer(sinf_vk_ctx* ctx, uint32_t queue_idx, VkBuffer buf, VkDeviceSize res_offset, VkDeviceSize size, VkDeviceMemory mem, VkDeviceSize mem_offset) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;

    VkSparseMemoryBind bind = {0};
    bind.resourceOffset = res_offset;
    bind.size = size;
    bind.memory = mem;
    bind.memoryOffset = mem_offset;
    bind.flags = 0;

    VkSparseBufferMemoryBindInfo bbi = {0};
    bbi.buffer = buf;
    bbi.bindCount = 1;
    bbi.pBinds = &bind;

    VkBindSparseInfo bsi = {0};
    bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    bsi.bufferBindCount = 1;
    bsi.pBufferBinds = &bbi;

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VkResult r = ctx->CreateFence(ctx->device, &fci, NULL, &fence);
    if (r != VK_SUCCESS) return r;

    r = ctx->QueueBindSparse(ctx->queues[queue_idx], 1, &bsi, fence);
    if (r == VK_SUCCESS) {
        r = ctx->WaitForFences(ctx->device, 1, &fence, VK_TRUE, UINT64_MAX);
    }
    ctx->DestroyFence(ctx->device, fence, NULL);
    return r;
}

VkResult sinf_vk_create_compute_pipeline(sinf_vk_ctx* ctx, const uint32_t* spirv, size_t spirv_bytes, uint32_t push_const_size, uint32_t req_subgroup_size, VkShaderModule* out_mod, VkPipelineLayout* out_layout, VkPipeline* out_pipe) {
    return sinf_vk_create_compute_pipeline_ex(ctx, spirv, spirv_bytes, push_const_size, req_subgroup_size, 0, out_mod, out_layout, out_pipe);
}

VkResult sinf_vk_create_compute_pipeline_ex(sinf_vk_ctx* ctx, const uint32_t* spirv, size_t spirv_bytes, uint32_t push_const_size, uint32_t req_subgroup_size, uint32_t indirect_bindable, VkShaderModule* out_mod, VkPipelineLayout* out_layout, VkPipeline* out_pipe) {
    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv_bytes;
    smci.pCode = spirv;

    VkResult r = ctx->CreateShaderModule(ctx->device, &smci, NULL, out_mod);
    if (r != VK_SUCCESS) return r;

    VkPushConstantRange pcr = {0};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_const_size;

    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    if (push_const_size > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }

    r = ctx->CreatePipelineLayout(ctx->device, &plci, NULL, out_layout);
    if (r != VK_SUCCESS) {
        ctx->DestroyShaderModule(ctx->device, *out_mod, NULL);
        *out_mod = VK_NULL_HANDLE;
        return r;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci = {0};
    sgci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sgci.requiredSubgroupSize = req_subgroup_size;

    VkPipelineCreateFlags2CreateInfo flags2 = {0};
    flags2.sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;
    VkFlags64 pflags = 0;
    if (ctx->capture_pipe_stats && ctx->has_pipeline_exec_props) {
        pflags |= (VkFlags64)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    }
    if (indirect_bindable && ctx->has_dgc) {
        pflags |= VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT;
    }

    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    if (indirect_bindable && ctx->has_dgc) {
        flags2.flags = pflags;
        cpci.pNext = &flags2;
    } else {
        cpci.flags = (VkFlags)pflags;
    }
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = *out_mod;
    cpci.stage.pName = "main";
    if (req_subgroup_size > 0 && ctx->has_subgroup_size_control) {
        cpci.stage.pNext = &sgci;
        cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    cpci.layout = *out_layout;

    r = ctx->CreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, out_pipe);
    if (r != VK_SUCCESS) {
        ctx->DestroyPipelineLayout(ctx->device, *out_layout, NULL);
        ctx->DestroyShaderModule(ctx->device, *out_mod, NULL);
        *out_layout = VK_NULL_HANDLE;
        *out_mod = VK_NULL_HANDLE;
        return r;
    }
    return VK_SUCCESS;
}

VkResult sinf_vk_create_indirect_execution_set(sinf_vk_ctx* ctx, VkPipeline initial_pipe, uint32_t max_pipelines, VkIndirectExecutionSetEXT* out_set) {
    if (!ctx->has_dgc || !ctx->CreateIndirectExecutionSetEXT) return -1;
    VkIndirectExecutionSetPipelineInfoEXT pinfo = {0};
    pinfo.sType = VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT;
    pinfo.initialPipeline = initial_pipe;
    pinfo.maxPipelineCount = max_pipelines;

    VkIndirectExecutionSetCreateInfoEXT ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_CREATE_INFO_EXT;
    ci.type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
    ci.info.pPipelineInfo = &pinfo;
    return ctx->CreateIndirectExecutionSetEXT(ctx->device, &ci, NULL, out_set);
}

void sinf_vk_update_indirect_execution_set_pipelines(sinf_vk_ctx* ctx, VkIndirectExecutionSetEXT set, uint32_t count, const uint32_t* indices, const VkPipeline* pipes) {
    if (!ctx->has_dgc || !ctx->UpdateIndirectExecutionSetPipelineEXT || count == 0) return;
    VkWriteIndirectExecutionSetPipelineEXT stack_w[32];
    VkWriteIndirectExecutionSetPipelineEXT* ws = (count <= 32) ? stack_w : calloc(count, sizeof(*ws));
    for (uint32_t i = 0; i < count; i++) {
        ws[i].sType = VK_STRUCTURE_TYPE_WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT;
        ws[i].pNext = NULL;
        ws[i].index = indices[i];
        ws[i].pipeline = pipes[i];
    }
    ctx->UpdateIndirectExecutionSetPipelineEXT(ctx->device, set, count, ws);
    if (ws != stack_w) free(ws);
}

void sinf_vk_destroy_indirect_execution_set(sinf_vk_ctx* ctx, VkIndirectExecutionSetEXT set) {
    if (set && ctx->DestroyIndirectExecutionSetEXT) {
        ctx->DestroyIndirectExecutionSetEXT(ctx->device, set, NULL);
    }
}

VkResult sinf_vk_create_indirect_commands_layout(sinf_vk_ctx* ctx, VkFlags usage_flags, uint32_t stride, VkPipelineLayout pipe_layout, uint32_t token_count, const sinf_dgc_token_desc* tokens, VkIndirectCommandsLayoutEXT* out_layout) {
    if (!ctx->has_dgc || !ctx->CreateIndirectCommandsLayoutEXT || token_count == 0 || token_count > 16) return -1;
    VkIndirectCommandsLayoutTokenEXT toks[16];
    VkIndirectCommandsPushConstantTokenEXT pc_toks[16];
    VkIndirectCommandsExecutionSetTokenEXT es_toks[16];
    memset(toks, 0, sizeof(toks));
    memset(pc_toks, 0, sizeof(pc_toks));
    memset(es_toks, 0, sizeof(es_toks));
    for (uint32_t i = 0; i < token_count; i++) {
        toks[i].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
        toks[i].type = tokens[i].type;
        toks[i].offset = tokens[i].offset;
        if (tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT) {
            es_toks[i].type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
            es_toks[i].shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
            toks[i].data.pExecutionSet = &es_toks[i];
        } else if (tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT ||
                   tokens[i].type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT) {
            pc_toks[i].updateRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            pc_toks[i].updateRange.offset = tokens[i].pc_offset;
            pc_toks[i].updateRange.size = tokens[i].pc_size;
            toks[i].data.pPushConstant = &pc_toks[i];
        }
    }
    VkIndirectCommandsLayoutCreateInfoEXT ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT;
    ci.flags = usage_flags;
    ci.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.indirectStride = stride;
    ci.pipelineLayout = pipe_layout;
    ci.tokenCount = token_count;
    ci.pTokens = toks;
    return ctx->CreateIndirectCommandsLayoutEXT(ctx->device, &ci, NULL, out_layout);
}

void sinf_vk_destroy_indirect_commands_layout(sinf_vk_ctx* ctx, VkIndirectCommandsLayoutEXT layout) {
    if (layout && ctx->DestroyIndirectCommandsLayoutEXT) {
        ctx->DestroyIndirectCommandsLayoutEXT(ctx->device, layout, NULL);
    }
}

void sinf_vk_get_generated_commands_mem_req(sinf_vk_ctx* ctx, VkIndirectExecutionSetEXT exec_set, VkPipeline fixed_pipe, VkIndirectCommandsLayoutEXT cmd_layout, uint32_t max_seq_count, VkMemoryRequirements* out_req) {
    memset(out_req, 0, sizeof(*out_req));
    if (!ctx->has_dgc || !ctx->GetGeneratedCommandsMemoryRequirementsEXT) return;
    VkGeneratedCommandsPipelineInfoEXT pinfo = {0};
    pinfo.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT;
    pinfo.pipeline = fixed_pipe;

    VkGeneratedCommandsMemoryRequirementsInfoEXT ri = {0};
    ri.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT;
    if (exec_set == VK_NULL_HANDLE && fixed_pipe != VK_NULL_HANDLE) {
        ri.pNext = &pinfo;
    }
    ri.indirectExecutionSet = exec_set;
    ri.indirectCommandsLayout = cmd_layout;
    ri.maxSequenceCount = max_seq_count;
    ri.maxDrawCount = 0;

    VkMemoryRequirements2 mr2 = {0};
    mr2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    ctx->GetGeneratedCommandsMemoryRequirementsEXT(ctx->device, &ri, &mr2);
    *out_req = mr2.memoryRequirements;
}

void sinf_vk_cmd_preprocess_generated_commands(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkCommandBuffer state_cb, VkIndirectExecutionSetEXT exec_set, VkPipeline fixed_pipe, VkIndirectCommandsLayoutEXT cmd_layout, VkDeviceAddress indirect_addr, VkDeviceSize indirect_size, VkDeviceAddress preprocess_addr, VkDeviceSize preprocess_size, uint32_t max_seq_count, VkDeviceAddress seq_count_addr) {
    if (!ctx->has_dgc || !ctx->CmdPreprocessGeneratedCommandsEXT) return;
    VkGeneratedCommandsPipelineInfoEXT pinfo = {0};
    pinfo.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT;
    pinfo.pipeline = fixed_pipe;

    VkGeneratedCommandsInfoEXT gci = {0};
    gci.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT;
    if (exec_set == VK_NULL_HANDLE && fixed_pipe != VK_NULL_HANDLE) {
        gci.pNext = &pinfo;
    }
    gci.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
    gci.indirectExecutionSet = exec_set;
    gci.indirectCommandsLayout = cmd_layout;
    gci.indirectAddress = indirect_addr;
    gci.indirectAddressSize = indirect_size;
    gci.preprocessAddress = preprocess_addr;
    gci.preprocessSize = preprocess_size;
    gci.maxSequenceCount = max_seq_count;
    gci.sequenceCountAddress = seq_count_addr;
    gci.maxDrawCount = 0;
    ctx->CmdPreprocessGeneratedCommandsEXT(cb, &gci, state_cb);
}

void sinf_vk_cmd_execute_generated_commands(sinf_vk_ctx* ctx, VkCommandBuffer cb, uint32_t is_preprocessed, VkIndirectExecutionSetEXT exec_set, VkPipeline fixed_pipe, VkIndirectCommandsLayoutEXT cmd_layout, VkDeviceAddress indirect_addr, VkDeviceSize indirect_size, VkDeviceAddress preprocess_addr, VkDeviceSize preprocess_size, uint32_t max_seq_count, VkDeviceAddress seq_count_addr) {
    if (!ctx->has_dgc || !ctx->CmdExecuteGeneratedCommandsEXT) return;
    VkGeneratedCommandsPipelineInfoEXT pinfo = {0};
    pinfo.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_PIPELINE_INFO_EXT;
    pinfo.pipeline = fixed_pipe;

    VkGeneratedCommandsInfoEXT gci = {0};
    gci.sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT;
    if (exec_set == VK_NULL_HANDLE && fixed_pipe != VK_NULL_HANDLE) {
        gci.pNext = &pinfo;
    }
    gci.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
    gci.indirectExecutionSet = exec_set;
    gci.indirectCommandsLayout = cmd_layout;
    gci.indirectAddress = indirect_addr;
    gci.indirectAddressSize = indirect_size;
    gci.preprocessAddress = preprocess_addr;
    gci.preprocessSize = preprocess_size;
    gci.maxSequenceCount = max_seq_count;
    gci.sequenceCountAddress = seq_count_addr;
    gci.maxDrawCount = 0;
    ctx->CmdExecuteGeneratedCommandsEXT(cb, is_preprocessed ? VK_TRUE : VK_FALSE, &gci);
}

void sinf_vk_cmd_barrier_compute_to_dgc(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

void sinf_vk_cmd_barrier_dgc_preprocess_to_execute(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
    mb.srcAccessMask = VK_ACCESS_2_COMMAND_PREPROCESS_WRITE_BIT_EXT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT;
    mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

void sinf_vk_destroy_compute_pipeline(sinf_vk_ctx* ctx, VkShaderModule mod, VkPipelineLayout layout, VkPipeline pipe) {
    if (pipe) ctx->DestroyPipeline(ctx->device, pipe, NULL);
    if (layout) ctx->DestroyPipelineLayout(ctx->device, layout, NULL);
    if (mod) ctx->DestroyShaderModule(ctx->device, mod, NULL);
}

VkResult sinf_vk_create_command_pool(sinf_vk_ctx* ctx, VkCommandPool* out_pool) {
    VkCommandPoolCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    ci.queueFamilyIndex = ctx->queue_family;
    return ctx->CreateCommandPool(ctx->device, &ci, NULL, out_pool);
}

void sinf_vk_destroy_command_pool(sinf_vk_ctx* ctx, VkCommandPool pool) {
    if (pool) ctx->DestroyCommandPool(ctx->device, pool, NULL);
}

VkResult sinf_vk_alloc_command_buffer(sinf_vk_ctx* ctx, VkCommandPool pool, VkCommandBuffer* out_cb) {
    VkCommandBufferAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    return ctx->AllocateCommandBuffers(ctx->device, &ai, out_cb);
}

void sinf_vk_free_command_buffer(sinf_vk_ctx* ctx, VkCommandPool pool, VkCommandBuffer cb) {
    if (cb) ctx->FreeCommandBuffers(ctx->device, pool, 1, &cb);
}

VkResult sinf_vk_begin_cmd(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkFlags usage_flags) {
    VkResult r = ctx->ResetCommandBuffer(cb, 0);
    if (r != VK_SUCCESS) return r;
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = usage_flags;
    return ctx->BeginCommandBuffer(cb, &bi);
}

VkResult sinf_vk_end_cmd(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    return ctx->EndCommandBuffer(cb);
}

void sinf_vk_cmd_bind_dispatch(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout, const void* push_data, uint32_t push_size, uint32_t gx, uint32_t gy, uint32_t gz) {
    ctx->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (push_data && push_size > 0) {
        ctx->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    }
    ctx->CmdDispatch(cb, gx, gy, gz);
}

void sinf_vk_cmd_bind_dispatch_indirect(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout layout, const void* push_data, uint32_t push_size, VkBuffer indirect_buf, VkDeviceSize offset) {
    ctx->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    if (push_data && push_size > 0) {
        ctx->CmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push_data);
    }
    ctx->CmdDispatchIndirect(cb, indirect_buf, offset);
}

void sinf_vk_cmd_barrier_compute(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

void sinf_vk_cmd_barrier_compute_indirect(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

void sinf_vk_cmd_barrier_host_to_compute(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdPipelineBarrier2(cb, &di);
}

VkResult sinf_vk_create_event(sinf_vk_ctx* ctx, VkEvent* out_ev) {
    VkEventCreateInfo eci = {0};
    eci.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
    return ctx->CreateEvent(ctx->device, &eci, NULL, out_ev);
}

void sinf_vk_destroy_event(sinf_vk_ctx* ctx, VkEvent ev) {
    if (ev) ctx->DestroyEvent(ctx->device, ev, NULL);
}

VkResult sinf_vk_set_event(sinf_vk_ctx* ctx, VkEvent ev) {
    return ctx->SetEvent(ctx->device, ev);
}

VkResult sinf_vk_reset_event(sinf_vk_ctx* ctx, VkEvent ev) {
    return ctx->ResetEvent(ctx->device, ev);
}

void sinf_vk_cmd_wait_event_host(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkEvent ev) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdWaitEvents2(cb, 1, &ev, &di);
}

// Merged CP WAIT_REG_MEM host event wait + compute->compute memory barrier (ZERO 64 MB L2$ host-write flush!).
// Safe when each layer reads a disjoint page-aligned slot of scCPUMiss invalidated ONCE at Layer 0 start.
void sinf_vk_cmd_wait_event_host_noflush(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkEvent ev) {
    VkMemoryBarrier2 mb = {0};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo di = {0};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    ctx->CmdWaitEvents2(cb, 1, &ev, &di);
}

void sinf_vk_cmd_copy_buffer(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkBuffer src, VkDeviceSize src_off, VkBuffer dst, VkDeviceSize dst_off, VkDeviceSize size) {
    VkBufferCopy region = {src_off, dst_off, size};
    ctx->CmdCopyBuffer(cb, src, dst, 1, &region);
}

void sinf_vk_cmd_reset_queries(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkQueryPool qp, uint32_t first, uint32_t count) {
    ctx->CmdResetQueryPool(cb, qp, first, count);
}

void sinf_vk_cmd_write_timestamp(sinf_vk_ctx* ctx, VkCommandBuffer cb, VkFlags64 stage, VkQueryPool qp, uint32_t query) {
    ctx->CmdWriteTimestamp2(cb, stage, qp, query);
}

VkResult sinf_vk_create_timeline_semaphore(sinf_vk_ctx* ctx, uint64_t initial_val, VkSemaphore* out_sem) {
    VkSemaphoreTypeCreateInfo st = {0};
    st.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    st.initialValue = initial_val;

    VkSemaphoreCreateInfo sci = {0};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    sci.pNext = &st;
    return ctx->CreateSemaphore(ctx->device, &sci, NULL, out_sem);
}

void sinf_vk_destroy_semaphore(sinf_vk_ctx* ctx, VkSemaphore sem) {
    if (sem) ctx->DestroySemaphore(ctx->device, sem, NULL);
}

VkResult sinf_vk_wait_timeline_semaphore(sinf_vk_ctx* ctx, VkSemaphore sem, uint64_t val, uint64_t timeout_ns) {
    /* Fast user-space poll before entering kernel DRM syncobj wait */
    for (int i = 0; i < 64; i++) {
        uint64_t cur = 0;
        if (ctx->GetSemaphoreCounterValue(ctx->device, sem, &cur) == VK_SUCCESS && cur >= val) {
            return VK_SUCCESS;
        }
    }
    VkSemaphoreWaitInfo wi = {0};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &sem;
    wi.pValues = &val;
    return ctx->WaitSemaphores(ctx->device, &wi, timeout_ns);
}

VkResult sinf_vk_get_semaphore_value(sinf_vk_ctx* ctx, VkSemaphore sem, uint64_t* out_val) {
    return ctx->GetSemaphoreCounterValue(ctx->device, sem, out_val);
}

VkResult sinf_vk_submit_and_wait(sinf_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;

    VkSemaphore sem = ctx->fast_sem[queue_idx];
    uint64_t sig_val = ++ctx->fast_val[queue_idx];

    VkCommandBufferSubmitInfo cbsi = {0};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb;

    VkSemaphoreSubmitInfo ssi = {0};
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi.semaphore = sem;
    ssi.value = sig_val;
    ssi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &ssi;

    VkResult r = ctx->QueueSubmit2(ctx->queues[queue_idx], 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return r;
    return sinf_vk_wait_timeline_semaphore(ctx, sem, sig_val, UINT64_MAX);
}

VkResult sinf_vk_submit_pair_and_wait(sinf_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb1, VkCommandBuffer cb2) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;

    VkSemaphore sem = ctx->fast_sem[queue_idx];
    uint64_t sig_val = ++ctx->fast_val[queue_idx];

    VkCommandBufferSubmitInfo cbs[2];
    memset(cbs, 0, sizeof(cbs));
    cbs[0].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbs[0].commandBuffer = cb1;
    cbs[1].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbs[1].commandBuffer = cb2;

    VkSemaphoreSubmitInfo ssi = {0};
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi.semaphore = sem;
    ssi.value = sig_val;
    ssi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    si.commandBufferInfoCount = 2;
    si.pCommandBufferInfos = cbs;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &ssi;

    VkResult r = ctx->QueueSubmit2(ctx->queues[queue_idx], 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return r;
    return sinf_vk_wait_timeline_semaphore(ctx, sem, sig_val, UINT64_MAX);
}

VkResult sinf_vk_submit_timeline(sinf_vk_ctx* ctx, uint32_t queue_idx, VkCommandBuffer cb,
                                 VkSemaphore wait_sem, uint64_t wait_val, VkFlags64 wait_stage,
                                 VkSemaphore sig_sem, uint64_t sig_val, VkFlags64 sig_stage) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;

    VkCommandBufferSubmitInfo cbsi = {0};
    cbsi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cbsi.commandBuffer = cb;

    VkSemaphoreSubmitInfo wsi = {0};
    wsi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    wsi.semaphore = wait_sem;
    wsi.value = wait_val;
    wsi.stageMask = wait_stage;

    VkSemaphoreSubmitInfo ssi = {0};
    ssi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
    ssi.semaphore = sig_sem;
    ssi.value = sig_val;
    ssi.stageMask = sig_stage;

    VkSubmitInfo2 si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    if (wait_sem) {
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &wsi;
    }
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbsi;
    if (sig_sem) {
        si.signalSemaphoreInfoCount = 1;
        si.pSignalSemaphoreInfos = &ssi;
    }
    return ctx->QueueSubmit2(ctx->queues[queue_idx], 1, &si, VK_NULL_HANDLE);
}

VkResult sinf_vk_create_timestamp_pool(sinf_vk_ctx* ctx, uint32_t count, VkQueryPool* out_qp) {
    VkQueryPoolCreateInfo ci = {0};
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = count;
    return ctx->CreateQueryPool(ctx->device, &ci, NULL, out_qp);
}

void sinf_vk_destroy_query_pool(sinf_vk_ctx* ctx, VkQueryPool qp) {
    if (qp) ctx->DestroyQueryPool(ctx->device, qp, NULL);
}

VkResult sinf_vk_get_timestamps(sinf_vk_ctx* ctx, VkQueryPool qp, uint32_t first, uint32_t count, uint64_t* out_vals) {
    return ctx->GetQueryPoolResults(
        ctx->device, qp, first, count,
        (size_t)count * sizeof(uint64_t), out_vals, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
}

VkResult sinf_vk_queue_wait_idle(sinf_vk_ctx* ctx, uint32_t queue_idx) {
    if (queue_idx >= ctx->queue_count) queue_idx = 0;
    return ctx->QueueWaitIdle(ctx->queues[queue_idx]);
}

VkResult sinf_vk_device_wait_idle(sinf_vk_ctx* ctx) {
    return ctx->DeviceWaitIdle(ctx->device);
}

void sinf_vk_set_capture_pipe_stats(sinf_vk_ctx* ctx, uint32_t enable) {
    if (ctx) ctx->capture_pipe_stats = enable ? 1 : 0;
}

VkResult sinf_vk_set_pipeline_name(sinf_vk_ctx* ctx, VkPipeline pipe, const char* name) {
    if (!ctx || !ctx->has_debug_utils || !ctx->SetDebugUtilsObjectNameEXT || !pipe || !name) {
        return VK_SUCCESS;
    }
    VkDebugUtilsObjectNameInfoEXT info = {0};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = VK_OBJECT_TYPE_PIPELINE;
    info.objectHandle = (uint64_t)pipe;
    info.pObjectName = name;
    return ctx->SetDebugUtilsObjectNameEXT(ctx->device, &info);
}

void sinf_vk_cmd_begin_label(sinf_vk_ctx* ctx, VkCommandBuffer cb, const char* name, float r, float g, float b) {
    if (!ctx || !ctx->has_debug_utils || !ctx->CmdBeginDebugUtilsLabelEXT || !cb || !name) return;
    VkDebugUtilsLabelEXT lbl = {0};
    lbl.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT;
    lbl.pLabelName = name;
    lbl.color[0] = r;
    lbl.color[1] = g;
    lbl.color[2] = b;
    lbl.color[3] = 1.0f;
    ctx->CmdBeginDebugUtilsLabelEXT(cb, &lbl);
}

void sinf_vk_cmd_end_label(sinf_vk_ctx* ctx, VkCommandBuffer cb) {
    if (!ctx || !ctx->has_debug_utils || !ctx->CmdEndDebugUtilsLabelEXT || !cb) return;
    ctx->CmdEndDebugUtilsLabelEXT(cb);
}

VkResult sinf_vk_get_pipeline_stats(sinf_vk_ctx* ctx, VkPipeline pipe, uint32_t* out_subgroup_size, sinf_pipe_stat* out_stats, uint32_t* inout_count) {
    if (!ctx || !ctx->has_pipeline_exec_props || !pipe || !inout_count) {
        if (inout_count) *inout_count = 0;
        return -1;
    }
    VkPipelineInfoKHR pinfo = {0};
    pinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pinfo.pipeline = pipe;
    uint32_t exec_count = 0;
    VkResult r = ctx->GetPipelineExecutablePropertiesKHR(ctx->device, &pinfo, &exec_count, NULL);
    if (r != VK_SUCCESS || exec_count == 0) {
        *inout_count = 0;
        return r != VK_SUCCESS ? r : -1;
    }
    VkPipelineExecutablePropertiesKHR* execs = calloc(exec_count, sizeof(VkPipelineExecutablePropertiesKHR));
    if (!execs) return -1;
    for (uint32_t i = 0; i < exec_count; i++) {
        execs[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    }
    r = ctx->GetPipelineExecutablePropertiesKHR(ctx->device, &pinfo, &exec_count, execs);
    if (r == VK_SUCCESS && out_subgroup_size) {
        *out_subgroup_size = execs[0].subgroupSize;
    }
    free(execs);
    if (r != VK_SUCCESS) {
        *inout_count = 0;
        return r;
    }

    VkPipelineExecutableInfoKHR einfo = {0};
    einfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
    einfo.pipeline = pipe;
    einfo.executableIndex = 0;
    uint32_t stat_count = 0;
    r = ctx->GetPipelineExecutableStatisticsKHR(ctx->device, &einfo, &stat_count, NULL);
    if (r != VK_SUCCESS) {
        *inout_count = 0;
        return r;
    }
    if (stat_count == 0) {
        *inout_count = 0;
        return VK_SUCCESS;
    }
    VkPipelineExecutableStatisticKHR* raw = calloc(stat_count, sizeof(VkPipelineExecutableStatisticKHR));
    if (!raw) return -1;
    for (uint32_t i = 0; i < stat_count; i++) {
        raw[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
    }
    r = ctx->GetPipelineExecutableStatisticsKHR(ctx->device, &einfo, &stat_count, raw);
    if (r != VK_SUCCESS) {
        free(raw);
        *inout_count = 0;
        return r;
    }
    uint32_t cap = *inout_count;
    uint32_t n = stat_count < cap ? stat_count : cap;
    for (uint32_t i = 0; i < n; i++) {
        memset(&out_stats[i], 0, sizeof(sinf_pipe_stat));
        strncpy(out_stats[i].name, raw[i].name, sizeof(out_stats[i].name) - 1);
        out_stats[i].format = raw[i].format;
        switch (raw[i].format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            out_stats[i].u64 = raw[i].value.b32;
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            out_stats[i].i64 = raw[i].value.i64;
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
            out_stats[i].u64 = raw[i].value.u64;
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            out_stats[i].f64 = raw[i].value.f64;
            break;
        }
    }
    free(raw);
    *inout_count = n;
    return VK_SUCCESS;
}
