#include "vknumpy_context.h"
#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#ifndef VK_KHR_cooperative_matrix
#define VK_KHR_cooperative_matrix 1
#define VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "VK_KHR_cooperative_matrix"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR ((VkStructureType)1000506000)
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR ((VkStructureType)1000506001)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR ((VkStructureType)1000506002)

typedef enum VkComponentTypeKHR {
    VK_COMPONENT_TYPE_FLOAT16_KHR = 0,
    VK_COMPONENT_TYPE_FLOAT32_KHR = 1,
    VK_COMPONENT_TYPE_FLOAT64_KHR = 2,
    VK_COMPONENT_TYPE_SINT8_KHR = 3,
    VK_COMPONENT_TYPE_SINT16_KHR = 4,
    VK_COMPONENT_TYPE_SINT32_KHR = 5,
    VK_COMPONENT_TYPE_SINT64_KHR = 6,
    VK_COMPONENT_TYPE_UINT8_KHR = 7,
    VK_COMPONENT_TYPE_UINT16_KHR = 8,
    VK_COMPONENT_TYPE_UINT32_KHR = 9,
    VK_COMPONENT_TYPE_UINT64_KHR = 10,
    VK_COMPONENT_TYPE_MAX_ENUM_KHR = 0x7FFFFFFF
} VkComponentTypeKHR;

typedef enum VkScopeKHR {
    VK_SCOPE_DEVICE_KHR = 1,
    VK_SCOPE_WORKGROUP_KHR = 2,
    VK_SCOPE_SUBGROUP_KHR = 3,
    VK_SCOPE_QUEUE_FAMILY_KHR = 5,
    VK_SCOPE_MAX_ENUM_KHR = 0x7FFFFFFF
} VkScopeKHR;

typedef struct VkCooperativeMatrixPropertiesKHR {
    VkStructureType    sType;
    void*              pNext;
    uint32_t           MSize;
    uint32_t           NSize;
    uint32_t           KSize;
    VkComponentTypeKHR AType;
    VkComponentTypeKHR BType;
    VkComponentTypeKHR CType;
    VkComponentTypeKHR ResultType;
    VkBool32           saturatingAccumulation;
    VkScopeKHR         scope;
} VkCooperativeMatrixPropertiesKHR;

typedef struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        cooperativeMatrix;
    VkBool32        cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

typedef struct VkPhysicalDeviceCooperativeMatrixPropertiesKHR {
    VkStructureType    sType;
    void*              pNext;
    VkShaderStageFlags cooperativeMatrixSupportedStages;
} VkPhysicalDeviceCooperativeMatrixPropertiesKHR;

typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)(
    VkPhysicalDevice physicalDevice,
    uint32_t* pPropertyCount,
    VkCooperativeMatrixPropertiesKHR* pProperties
);
#endif

#ifndef VK_KHR_shader_bfloat16
#define VK_KHR_shader_bfloat16 1
#define VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME "VK_KHR_shader_bfloat16"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR ((VkStructureType)1000141000)
typedef struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderBFloat16Type;
    VkBool32        shaderBFloat16DotProduct;
    VkBool32        shaderBFloat16CooperativeMatrix;
} VkPhysicalDeviceShaderBfloat16FeaturesKHR;
#endif

namespace {

constexpr uint32_t kCompFloat16  = 0u;
constexpr uint32_t kCompFloat32  = 1u;
constexpr uint32_t kCompSint8    = 3u;
constexpr uint32_t kCompSint32   = 5u;
constexpr uint32_t kCompUint8    = 7u;
constexpr uint32_t kCompBFloat16 = 1000141000u;
constexpr int32_t  kScopeSubgroup = 3;

constexpr uint32_t kVendorAMD      = 0x1002u;
constexpr uint32_t kVendorApple    = 0x106bu;
constexpr uint32_t kVendorIntel    = 0x8086u;
constexpr uint32_t kVendorNvidia   = 0x10deu;
constexpr uint32_t kVendorQualcomm = 0x5143u;
constexpr uint32_t kVendorARM      = 0x13b5u;
constexpr uint32_t kVendorMesa     = 0x10005u;

constexpr uint32_t kDriverAmdProprietary = 1u;
constexpr uint32_t kDriverAmdOpenSource  = 2u;
constexpr uint32_t kDriverMesaLlvmpipe   = 13u;

std::mutex g_caps_mutex;
bool g_caps_cached = false;
VknDeviceCapabilities g_cached_caps{};

template <size_t N>
void copy_cstr(char (&dst)[N], const char* src) {
    if (!src) {
        dst[0] = '\0';
        return;
    }
    std::strncpy(dst, src, N - 1);
    dst[N - 1] = '\0';
}

void chain_struct(VkBaseOutStructure*& tail, void* node) {
    auto* base = static_cast<VkBaseOutStructure*>(node);
    base->pNext = nullptr;
    tail->pNext = base;
    tail = base;
}

int shape_priority(const VknCoopMatShape& s) {
    if (s.scope != kScopeSubgroup) return 100;
    if (s.a_type == kCompFloat16 && s.b_type == kCompFloat16 &&
        s.c_type == kCompFloat32 && s.result_type == kCompFloat32 && !s.saturating) return 0;
    if (s.a_type == kCompFloat16 && s.b_type == kCompFloat16 &&
        s.c_type == kCompFloat16 && s.result_type == kCompFloat16 && !s.saturating) return 1;
    if (s.a_type == kCompBFloat16 && s.b_type == kCompBFloat16 &&
        s.c_type == kCompFloat32 && s.result_type == kCompFloat32 && !s.saturating) return 2;
    if ((s.a_type == kCompSint8 || s.a_type == kCompUint8) &&
        (s.b_type == kCompSint8 || s.b_type == kCompUint8) &&
        s.c_type == kCompSint32 && s.result_type == kCompSint32 && !s.saturating) return 3;
    if (!s.saturating) return 4;
    return 5;
}

} // namespace

void vkn_caps_reset() {
    std::lock_guard<std::mutex> lock(g_caps_mutex);
    g_caps_cached = false;
    std::memset(&g_cached_caps, 0, sizeof(g_cached_caps));
}

extern "C" {

void vkn_eval_device_capabilities(const VknRawCapProbe* probe, VknDeviceCapabilities* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!probe) return;

    out->vendor_id                         = probe->vendor_id;
    out->device_id                         = probe->device_id;
    out->device_type                       = probe->device_type;
    out->api_version                       = probe->api_version;
    out->driver_id                         = probe->driver_id;
    out->driver_version                    = probe->driver_version;
    out->subgroup_size                     = probe->subgroup_size;
    out->min_subgroup_size                 = probe->min_subgroup_size;
    out->max_subgroup_size                 = probe->max_subgroup_size;
    out->max_compute_shared_memory_size    = probe->max_compute_shared_memory_size;
    out->max_compute_workgroup_invocations = probe->max_compute_workgroup_invocations;
    out->max_push_constants_size           = probe->max_push_constants_size;

    out->uma                   = probe->uma ? 1 : 0;
    out->rebar                 = probe->rebar ? 1 : 0;
    out->buffer_device_address = probe->buffer_device_address ? 1 : 0;
    out->vma_active            = probe->vma_active ? 1 : 0;
    out->fp16_compute          = probe->fp16_compute ? 1 : 0;
    out->int8_compute          = probe->int8_compute ? 1 : 0;
    out->bf16_compute          = probe->bf16_compute ? 1 : 0;

    out->effective_api_version = probe->effective_api_version ? probe->effective_api_version : probe->api_version;
    out->vk13_enabled          = (probe->vk13_enabled || out->effective_api_version >= VK_API_VERSION_1_3) ? 1 : 0;
#if defined(VK_VERSION_1_4)
    out->vk14_enabled          = (probe->vk14_enabled || out->effective_api_version >= VK_API_VERSION_1_4) ? 1 : 0;
#else
    out->vk14_enabled          = probe->vk14_enabled ? 1 : 0;
#endif
    out->max_push_descriptors  = probe->max_push_descriptors;

#define VKN_COPY_FLAG(field) out->field = probe->field ? 1 : 0
    VKN_COPY_FLAG(synchronization2);
    VKN_COPY_FLAG(maintenance4);
    VKN_COPY_FLAG(subgroup_size_control);
    VKN_COPY_FLAG(compute_full_subgroups);
    VKN_COPY_FLAG(timeline_semaphore);
    VKN_COPY_FLAG(push_descriptor);
    VKN_COPY_FLAG(push_descriptor_enabled);
    VKN_COPY_FLAG(maintenance5);
    VKN_COPY_FLAG(maintenance5_enabled);
    VKN_COPY_FLAG(maintenance6);
    VKN_COPY_FLAG(maintenance6_enabled);
    VKN_COPY_FLAG(shader_subgroup_rotate);
    VKN_COPY_FLAG(shader_subgroup_rotate_clustered);
    VKN_COPY_FLAG(shader_float_controls2);
    VKN_COPY_FLAG(shader_expect_assume);
    VKN_COPY_FLAG(host_image_copy);
    VKN_COPY_FLAG(pipeline_robustness);
    VKN_COPY_FLAG(global_priority_query);
    VKN_COPY_FLAG(fp64_compute);
    VKN_COPY_FLAG(int64_compute);
    VKN_COPY_FLAG(int64_atomics);
    VKN_COPY_FLAG(fp8_compute);
    VKN_COPY_FLAG(fp8_coopmat);
    VKN_COPY_FLAG(shader_atomic_float32_add);
    VKN_COPY_FLAG(shader_atomic_float16_add);
    VKN_COPY_FLAG(shader_atomic_float32_minmax);
    VKN_COPY_FLAG(shader_atomic_float64_add);
    VKN_COPY_FLAG(shader_64bit_indexing);
    VKN_COPY_FLAG(coopmat_maintenance1);
    VKN_COPY_FLAG(cooperative_vector);
    VKN_COPY_FLAG(shader_maximal_reconvergence);
    VKN_COPY_FLAG(shader_quad_control);
    VKN_COPY_FLAG(compute_shader_derivatives);
    VKN_COPY_FLAG(shader_clock);
    VKN_COPY_FLAG(workgroup_memory_explicit_layout);
    VKN_COPY_FLAG(descriptor_heap);
    VKN_COPY_FLAG(shader_object);
    VKN_COPY_FLAG(device_generated_commands);
    VKN_COPY_FLAG(external_memory);
#undef VKN_COPY_FLAG

    copy_cstr(out->driver_name, probe->driver_name);
    copy_cstr(out->driver_info, probe->driver_info);

    switch (probe->vendor_id) {
        case kVendorNvidia:   copy_cstr(out->vendor_name, "NVIDIA"); break;
        case kVendorAMD:      copy_cstr(out->vendor_name, "AMD"); break;
        case kVendorIntel:    copy_cstr(out->vendor_name, "Intel"); break;
        case kVendorApple:    copy_cstr(out->vendor_name, "Apple"); break;
        case kVendorQualcomm: copy_cstr(out->vendor_name, "Qualcomm"); break;
        case kVendorARM:      copy_cstr(out->vendor_name, "ARM"); break;
        case kVendorMesa:     copy_cstr(out->vendor_name, "Mesa/Software"); break;
        default:
            if (probe->device_type == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                copy_cstr(out->vendor_name, "Mesa/Software");
            } else {
                copy_cstr(out->vendor_name, "Unknown");
            }
            break;
    }

    if (probe->vendor_id == kVendorAMD) {
        if (probe->min_subgroup_size == 64 && probe->max_subgroup_size == 64) {
            copy_cstr(out->architecture, "AMD GCN");
        } else if (probe->min_subgroup_size == 32 && probe->max_subgroup_size == 64) {
            if (probe->amd_wavefronts_per_simd == 20) {
                copy_cstr(out->architecture, "AMD RDNA1");
            } else if (probe->ext_shader_float8) {
                copy_cstr(out->architecture, "AMD RDNA4");
            } else if (probe->accel_4x8_mixed) {
                copy_cstr(out->architecture, "AMD RDNA3");
            } else {
                copy_cstr(out->architecture, "AMD RDNA2");
            }
        } else if (probe->device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            copy_cstr(out->architecture, "AMD APU");
        } else {
            copy_cstr(out->architecture, "AMD");
        }
    } else if (probe->vendor_id == kVendorNvidia) {
        if (!probe->ext_coopmat) {
            copy_cstr(out->architecture, "NVIDIA Pre-Turing");
        } else if (probe->nv_shader_warps_per_sm == 32) {
            copy_cstr(out->architecture, "NVIDIA Turing");
        } else {
            copy_cstr(out->architecture, "NVIDIA Ampere+");
        }
    } else if (probe->vendor_id == kVendorIntel) {
        if (probe->min_subgroup_size == 16) {
            copy_cstr(out->architecture, "Intel Xe2+");
        } else if (probe->min_subgroup_size == 8 && probe->accel_4x8_signed) {
            copy_cstr(out->architecture, "Intel Xe1");
        } else {
            copy_cstr(out->architecture, "Intel");
        }
    } else if (probe->vendor_id == kVendorApple) {
        copy_cstr(out->architecture, "Apple Silicon");
    } else if (probe->vendor_id == kVendorQualcomm) {
        copy_cstr(out->architecture, "Qualcomm Adreno");
    } else if (probe->device_type == VK_PHYSICAL_DEVICE_TYPE_CPU || probe->driver_id == kDriverMesaLlvmpipe) {
        copy_cstr(out->architecture, "Software (CPU)");
    } else {
        copy_cstr(out->architecture, "Generic Vulkan");
    }

    // DP4a (VK_KHR_shader_integer_dot_product / Vulkan 1.3 core)
    out->dp4a_ext           = (probe->api_version >= VK_API_VERSION_1_3 || probe->ext_integer_dot_product) ? 1 : 0;
    out->dp4a_feature       = (out->dp4a_ext && probe->feat_integer_dot_product) ? 1 : 0;
    out->dp4a_signed        = (out->dp4a_feature && probe->accel_4x8_signed) ? 1 : 0;
    out->dp4a_unsigned      = (out->dp4a_feature && probe->accel_4x8_unsigned) ? 1 : 0;
    out->dp4a_mixed         = (out->dp4a_feature && probe->accel_4x8_mixed) ? 1 : 0;
    out->dp4a_8bit_signed   = (out->dp4a_feature && probe->accel_8_signed) ? 1 : 0;
    out->dp4a_8bit_unsigned = (out->dp4a_feature && probe->accel_8_unsigned) ? 1 : 0;
    out->dp4a_supported     = (out->dp4a_signed || out->dp4a_unsigned) ? 1 : 0;
    out->dp4a_enabled       = probe->dp4a_enabled ? 1 : 0;

    // VK_KHR_cooperative_matrix across NVIDIA, AMD, and Intel
    out->coopmat_ext     = probe->ext_coopmat ? 1 : 0;
    out->coopmat2_ext    = probe->ext_coopmat2 ? 1 : 0;
    out->coopmat_enabled = probe->coopmat_enabled ? 1 : 0;

    uint32_t raw_n = std::min<uint32_t>(probe->raw_shape_count, VKN_MAX_COOPMAT_SHAPES);
    std::vector<VknCoopMatShape> subgroup_shapes;
    subgroup_shapes.reserve(raw_n);
    for (uint32_t i = 0; i < raw_n; ++i) {
        const VknCoopMatShape& s = probe->raw_shapes[i];
        if (s.scope != kScopeSubgroup) continue;
        subgroup_shapes.push_back(s);
        if (s.a_type == kCompFloat16 && s.b_type == kCompFloat16 &&
            s.c_type == kCompFloat32 && s.result_type == kCompFloat32) {
            out->coopmat_fp16_f32 = 1;
        }
        if (s.a_type == kCompFloat16 && s.b_type == kCompFloat16 &&
            s.c_type == kCompFloat16 && s.result_type == kCompFloat16) {
            out->coopmat_fp16_f16 = 1;
        }
        if (s.a_type == kCompBFloat16 && s.b_type == kCompBFloat16 &&
            s.c_type == kCompFloat32 && s.result_type == kCompFloat32) {
            out->coopmat_bf16_f32 = 1;
        }
        if ((s.a_type == kCompSint8 || s.a_type == kCompUint8) &&
            (s.b_type == kCompSint8 || s.b_type == kCompUint8) &&
            s.c_type == kCompSint32 && s.result_type == kCompSint32) {
            out->coopmat_int8_int32 = 1;
        }
    }

    const bool compute_stage = (probe->coopmat_supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    const bool is_amd_prop = (probe->vendor_id == kVendorAMD) &&
                             (probe->driver_id == kDriverAmdProprietary || probe->driver_id == kDriverAmdOpenSource);
    const bool amd_emulated = is_amd_prop &&
                              std::strcmp(out->architecture, "AMD RDNA3") != 0 &&
                              std::strcmp(out->architecture, "AMD RDNA4") != 0;

    out->coopmat_supported = (probe->ext_coopmat && probe->feat_coopmat && compute_stage &&
                              !subgroup_shapes.empty() && !amd_emulated) ? 1 : 0;

    if (out->coopmat_supported) {
        std::stable_sort(subgroup_shapes.begin(), subgroup_shapes.end(),
            [](const VknCoopMatShape& a, const VknCoopMatShape& b) {
                return shape_priority(a) < shape_priority(b);
            });
        uint32_t out_n = std::min<uint32_t>(static_cast<uint32_t>(subgroup_shapes.size()), VKN_MAX_COOPMAT_SHAPES);
        out->coopmat_shape_count = out_n;
        for (uint32_t i = 0; i < out_n; ++i) {
            out->coopmat_shapes[i] = subgroup_shapes[i];
        }
    } else {
        out->coopmat_fp16_f32    = 0;
        out->coopmat_fp16_f16    = 0;
        out->coopmat_bf16_f32    = 0;
        out->coopmat_int8_int32  = 0;
        out->coopmat_shape_count = 0;
    }
}

int vkn_device_capabilities(VknDeviceCapabilities* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));

    if (vkn_init() != 0) {
        return -1;
    }

    const VknMemoryProfile* mp = vkn_ctx_memory_profile();
    if (!mp) {
        return -1;
    }
    const int uma = mp->uma ? 1 : 0;
    const int rebar = mp->rebar ? 1 : 0;
    const int bda = mp->buffer_device_address ? 1 : 0;
    const int coopmat_enabled = vkn_ctx_coopmat_enabled();
    const int int_dot_enabled = vkn_ctx_dp4a_enabled();
    const VknEnabledExtensions* en = vkn_ctx_enabled_extensions();
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();

    {
        std::lock_guard<std::mutex> lock(g_caps_mutex);
        if (g_caps_cached) {
            *out = g_cached_caps;
            out->vma_active              = vkn_vma_is_active() ? 1 : 0;
            out->coopmat_enabled         = coopmat_enabled ? 1 : 0;
            out->dp4a_enabled            = int_dot_enabled ? 1 : 0;
            out->vk13_enabled            = (en && en->vk_13) ? 1 : 0;
            out->vk14_enabled            = (en && en->vk_14) ? 1 : 0;
            out->push_descriptor_enabled = (en && en->khr_push_descriptor && disp && disp->cmdPushDescriptorSet != nullptr) ? 1 : 0;
            out->maintenance5_enabled    = (en && en->khr_maintenance5) ? 1 : 0;
            out->maintenance6_enabled    = (en && en->khr_maintenance6) ? 1 : 0;
            return 0;
        }
    }

    VkInstance inst = vkn_ctx_instance();
    VkPhysicalDevice phys_dev = vkn_ctx_physical_device();
    if (inst == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE) {
        return -1;
    }

    VkPhysicalDeviceProperties base_props{};
    vkGetPhysicalDeviceProperties(phys_dev, &base_props);

    const uint32_t eff_api = vkn_ctx_effective_api_version();
    const bool use_vk13 = (eff_api >= VK_API_VERSION_1_3);
#if defined(VK_VERSION_1_4)
    const bool use_vk14 = (eff_api >= VK_API_VERSION_1_4);
#else
    const bool use_vk14 = false;
#endif

    uint32_t ext_count = 0;
    std::vector<VkExtensionProperties> exts;
    if (vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_count, nullptr) == VK_SUCCESS && ext_count > 0) {
        exts.resize(ext_count);
        if (vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_count, exts.data()) != VK_SUCCESS) {
            exts.clear();
        }
    }

    bool ext_coopmat = false;
    bool ext_coopmat2 = false;
    bool ext_integer_dot_product = false;
    bool ext_subgroup_size_control = false;
    bool ext_bfloat16 = false;
    bool ext_amd_shader_core = false;
    bool ext_nv_sm_builtins = false;
    bool ext_shader_float8 = false;
    bool ext_synchronization2 = false;
    bool ext_maintenance4 = false;
    bool ext_push_descriptor = false;
    bool ext_maintenance5 = false;
    bool ext_maintenance6 = false;
    bool ext_subgroup_rotate = false;
    bool ext_float_controls2 = false;
    bool ext_expect_assume = false;
    bool ext_host_image_copy = false;
    bool ext_pipeline_robustness = false;
    bool ext_global_priority = false;
    bool ext_global_priority_query = false;
    bool ext_atomic_float = false;
    bool ext_atomic_float2 = false;
    bool ext_shader_64bit_indexing = false;
    bool ext_coopmat_maint1 = false;
    bool ext_coop_vec_ext = false;
    bool ext_coop_vec_nv = false;
    bool ext_max_reconvergence = false;
    bool ext_quad_control = false;
    bool ext_compute_derivs = false;
    bool ext_shader_clock = false;
    bool ext_wg_explicit_layout = false;
    bool ext_descriptor_heap = false;
    bool ext_shader_object = false;
    bool ext_dgc = false;
    bool ext_external_memory = false;
    bool ext_external_memory_host = false;

    const struct {
        const char* name;
        bool* flag;
    } kExtTable[] = {
        { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,            &ext_coopmat },
        { "VK_NV_cooperative_matrix2",                         &ext_coopmat2 },
        { VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,    &ext_integer_dot_product },
        { VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME,         &ext_subgroup_size_control },
        { VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME,               &ext_bfloat16 },
        { VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME,        &ext_amd_shader_core },
        { VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME,             &ext_nv_sm_builtins },
        { "VK_EXT_shader_float8",                              &ext_shader_float8 },
        { "VK_KHR_synchronization2",                           &ext_synchronization2 },
        { "VK_KHR_maintenance4",                               &ext_maintenance4 },
        { "VK_KHR_push_descriptor",                            &ext_push_descriptor },
        { "VK_KHR_maintenance5",                               &ext_maintenance5 },
        { "VK_KHR_maintenance6",                               &ext_maintenance6 },
        { "VK_KHR_shader_subgroup_rotate",                     &ext_subgroup_rotate },
        { "VK_KHR_shader_float_controls2",                     &ext_float_controls2 },
        { "VK_KHR_shader_expect_assume",                       &ext_expect_assume },
        { "VK_EXT_host_image_copy",                            &ext_host_image_copy },
        { "VK_EXT_pipeline_robustness",                        &ext_pipeline_robustness },
        { "VK_KHR_global_priority",                            &ext_global_priority },
        { "VK_EXT_global_priority_query",                      &ext_global_priority_query },
        { "VK_EXT_shader_atomic_float",                        &ext_atomic_float },
        { "VK_EXT_shader_atomic_float2",                       &ext_atomic_float2 },
        { "VK_EXT_shader_64bit_indexing",                      &ext_shader_64bit_indexing },
        { "VK_EXT_cooperative_matrix_maintenance1",            &ext_coopmat_maint1 },
        { "VK_EXT_cooperative_vector",                         &ext_coop_vec_ext },
        { "VK_NV_cooperative_vector",                          &ext_coop_vec_nv },
        { "VK_KHR_shader_maximal_reconvergence",               &ext_max_reconvergence },
        { "VK_KHR_shader_quad_control",                        &ext_quad_control },
        { "VK_KHR_compute_shader_derivatives",                 &ext_compute_derivs },
        { "VK_KHR_shader_clock",                               &ext_shader_clock },
        { "VK_KHR_workgroup_memory_explicit_layout",           &ext_wg_explicit_layout },
        { "VK_EXT_descriptor_heap",                            &ext_descriptor_heap },
        { "VK_EXT_shader_object",                              &ext_shader_object },
        { "VK_EXT_device_generated_commands",                  &ext_dgc },
        { "VK_KHR_external_memory",                            &ext_external_memory },
        { "VK_EXT_external_memory_host",                       &ext_external_memory_host },
    };

    for (const auto& e : exts) {
        for (const auto& item : kExtTable) {
            if (std::strcmp(e.extensionName, item.name) == 0) {
                *item.flag = true;
            }
        }
    }

    // Properties2 query (strictly avoid chaining Vulkan13/14Properties alongside KHR/EXT equivalents)
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;

    VkPhysicalDeviceVulkan11Properties vk11_props{};
    vk11_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;

    VkPhysicalDeviceVulkan12Properties vk12_props{};
    vk12_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;

    VkPhysicalDeviceVulkan13Properties vk13_props{};
    vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;

#if defined(VK_VERSION_1_4)
    VkPhysicalDeviceVulkan14Properties vk14_props{};
    vk14_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
    vk14_props.pCopySrcLayouts = nullptr;
    vk14_props.pCopyDstLayouts = nullptr;
#endif

    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;

    VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR idp_props{};
    idp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;

#ifdef VK_KHR_push_descriptor
    VkPhysicalDevicePushDescriptorPropertiesKHR push_desc_props{};
    push_desc_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
#endif

    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cm_props_hdr{};
    cm_props_hdr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;

    VkPhysicalDeviceShaderCorePropertiesAMD amd_core_props{};
    amd_core_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD;

    VkPhysicalDeviceShaderSMBuiltinsPropertiesNV nv_sm_props{};
    nv_sm_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;

    VkBaseOutStructure* prop_tail = reinterpret_cast<VkBaseOutStructure*>(&props2);
    chain_struct(prop_tail, &vk11_props);
    chain_struct(prop_tail, &vk12_props);
    if (use_vk13) {
        chain_struct(prop_tail, &vk13_props);
    } else {
        if (ext_subgroup_size_control) {
            chain_struct(prop_tail, &sg_ctrl_props);
        }
        if (ext_integer_dot_product) {
            chain_struct(prop_tail, &idp_props);
        }
    }
    if (use_vk14) {
#if defined(VK_VERSION_1_4)
        chain_struct(prop_tail, &vk14_props);
#endif
    } else {
#ifdef VK_KHR_push_descriptor
        if (ext_push_descriptor) {
            chain_struct(prop_tail, &push_desc_props);
        }
#endif
    }
    if (ext_coopmat) {
        chain_struct(prop_tail, &cm_props_hdr);
    }
    if (ext_amd_shader_core) {
        chain_struct(prop_tail, &amd_core_props);
    }
    if (ext_nv_sm_builtins) {
        chain_struct(prop_tail, &nv_sm_props);
    }

    auto pfn_get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
    if (pfn_get_props2) {
        pfn_get_props2(phys_dev, &props2);
    } else {
        vkGetPhysicalDeviceProperties2(phys_dev, &props2);
    }

    // Features2 query (strictly avoid chaining Vulkan13/14Features alongside KHR/EXT equivalents)
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

    VkPhysicalDeviceVulkan12Features vk12_feats{};
    vk12_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    VkPhysicalDeviceVulkan13Features vk13_feats{};
    vk13_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

#if defined(VK_VERSION_1_4)
    VkPhysicalDeviceVulkan14Features vk14_feats{};
    vk14_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
#endif

#ifdef VK_KHR_synchronization2
    VkPhysicalDeviceSynchronization2FeaturesKHR sync2_feats{};
    sync2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR;
#endif
    VkPhysicalDeviceMaintenance4Features maint4_feats{};
    maint4_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;

    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_ctrl_feats{};
    sg_ctrl_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;

    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_feats{};
    idp_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;

#ifdef VK_KHR_maintenance5
    VkPhysicalDeviceMaintenance5FeaturesKHR m5_feats{};
    m5_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
#endif
#ifdef VK_KHR_maintenance6
    VkPhysicalDeviceMaintenance6FeaturesKHR m6_feats{};
    m6_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
#endif
#ifdef VK_KHR_shader_subgroup_rotate
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR sgr_feats{};
    sgr_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
#endif
#ifdef VK_KHR_shader_float_controls2
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR fc2_feats{};
    fc2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR;
#endif
#ifdef VK_KHR_shader_expect_assume
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR ea_feats{};
    ea_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR;
#endif
#ifdef VK_EXT_host_image_copy
    VkPhysicalDeviceHostImageCopyFeaturesEXT hic_feats{};
    hic_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT;
#endif
#ifdef VK_EXT_pipeline_robustness
    VkPhysicalDevicePipelineRobustnessFeaturesEXT pr_feats{};
    pr_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
#endif
#ifdef VK_KHR_global_priority
    VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gpq_feats{};
    gpq_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
#endif

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{};
    cm_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16_feats{};
    bf16_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

#ifdef VK_EXT_shader_atomic_float
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af_feats{};
    af_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_atomic_float2
    VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT af2_feats{};
    af2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_float8
    VkPhysicalDeviceShaderFloat8FeaturesEXT fp8_feats{};
    fp8_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_64bit_indexing
    VkPhysicalDeviceShader64BitIndexingFeaturesEXT idx64_feats{};
    idx64_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT;
#endif
#ifdef VK_EXT_cooperative_matrix_maintenance1
    VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT cmm1_feats{};
    cmm1_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT;
#endif
#ifdef VK_NV_cooperative_vector
    VkPhysicalDeviceCooperativeVectorFeaturesNV cv_nv_feats{};
    cv_nv_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV;
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR mr_feats{};
    mr_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
#endif
#ifdef VK_KHR_shader_quad_control
    VkPhysicalDeviceShaderQuadControlFeaturesKHR qc_feats{};
    qc_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR;
#endif
#ifdef VK_KHR_compute_shader_derivatives
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR csd_feats{};
    csd_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
#endif
#ifdef VK_KHR_shader_clock
    VkPhysicalDeviceShaderClockFeaturesKHR clk_feats{};
    clk_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wgml_feats{};
    wgml_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
#endif
#ifdef VK_EXT_descriptor_heap
    VkPhysicalDeviceDescriptorHeapFeaturesEXT dh_feats{};
    dh_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_object
    VkPhysicalDeviceShaderObjectFeaturesEXT so_feats{};
    so_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT;
#endif
#ifdef VK_EXT_device_generated_commands
    VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgc_feats{};
    dgc_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT;
#endif

    VkBaseOutStructure* feat_tail = reinterpret_cast<VkBaseOutStructure*>(&feats2);
    chain_struct(feat_tail, &vk12_feats);
    if (use_vk13) {
        chain_struct(feat_tail, &vk13_feats);
    } else {
#ifdef VK_KHR_synchronization2
        if (ext_synchronization2) chain_struct(feat_tail, &sync2_feats);
#endif
        if (ext_maintenance4) chain_struct(feat_tail, &maint4_feats);
        if (ext_subgroup_size_control) chain_struct(feat_tail, &sg_ctrl_feats);
        if (ext_integer_dot_product) chain_struct(feat_tail, &idp_feats);
    }
    if (use_vk14) {
#if defined(VK_VERSION_1_4)
        chain_struct(feat_tail, &vk14_feats);
#endif
    } else {
#ifdef VK_KHR_maintenance5
        if (ext_maintenance5) chain_struct(feat_tail, &m5_feats);
#endif
#ifdef VK_KHR_maintenance6
        if (ext_maintenance6) chain_struct(feat_tail, &m6_feats);
#endif
#ifdef VK_KHR_shader_subgroup_rotate
        if (ext_subgroup_rotate) chain_struct(feat_tail, &sgr_feats);
#endif
#ifdef VK_KHR_shader_float_controls2
        if (ext_float_controls2) chain_struct(feat_tail, &fc2_feats);
#endif
#ifdef VK_KHR_shader_expect_assume
        if (ext_expect_assume) chain_struct(feat_tail, &ea_feats);
#endif
#ifdef VK_EXT_host_image_copy
        if (ext_host_image_copy) chain_struct(feat_tail, &hic_feats);
#endif
#ifdef VK_EXT_pipeline_robustness
        if (ext_pipeline_robustness) chain_struct(feat_tail, &pr_feats);
#endif
#ifdef VK_KHR_global_priority
        if (ext_global_priority || ext_global_priority_query) chain_struct(feat_tail, &gpq_feats);
#endif
    }
    if (ext_coopmat) chain_struct(feat_tail, &cm_feats);
    if (ext_bfloat16) chain_struct(feat_tail, &bf16_feats);
#ifdef VK_EXT_shader_atomic_float
    if (ext_atomic_float) chain_struct(feat_tail, &af_feats);
#endif
#ifdef VK_EXT_shader_atomic_float2
    if (ext_atomic_float2) chain_struct(feat_tail, &af2_feats);
#endif
#ifdef VK_EXT_shader_float8
    if (ext_shader_float8) chain_struct(feat_tail, &fp8_feats);
#endif
#ifdef VK_EXT_shader_64bit_indexing
    if (ext_shader_64bit_indexing) chain_struct(feat_tail, &idx64_feats);
#endif
#ifdef VK_EXT_cooperative_matrix_maintenance1
    if (ext_coopmat_maint1) chain_struct(feat_tail, &cmm1_feats);
#endif
#ifdef VK_NV_cooperative_vector
    if (ext_coop_vec_nv) chain_struct(feat_tail, &cv_nv_feats);
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    if (ext_max_reconvergence) chain_struct(feat_tail, &mr_feats);
#endif
#ifdef VK_KHR_shader_quad_control
    if (ext_quad_control) chain_struct(feat_tail, &qc_feats);
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (ext_compute_derivs) chain_struct(feat_tail, &csd_feats);
#endif
#ifdef VK_KHR_shader_clock
    if (ext_shader_clock) chain_struct(feat_tail, &clk_feats);
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    if (ext_wg_explicit_layout) chain_struct(feat_tail, &wgml_feats);
#endif
#ifdef VK_EXT_descriptor_heap
    if (ext_descriptor_heap) chain_struct(feat_tail, &dh_feats);
#endif
#ifdef VK_EXT_shader_object
    if (ext_shader_object) chain_struct(feat_tail, &so_feats);
#endif
#ifdef VK_EXT_device_generated_commands
    if (ext_dgc) chain_struct(feat_tail, &dgc_feats);
#endif

    auto pfn_get_feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2"));
    if (pfn_get_feats2) {
        pfn_get_feats2(phys_dev, &feats2);
    } else {
        vkGetPhysicalDeviceFeatures2(phys_dev, &feats2);
    }

    VknRawCapProbe probe{};
    probe.vendor_id      = base_props.vendorID;
    probe.device_id      = base_props.deviceID;
    probe.device_type    = static_cast<uint32_t>(base_props.deviceType);
    probe.api_version    = base_props.apiVersion;
    probe.driver_id      = static_cast<uint32_t>(vk12_props.driverID);
    probe.driver_version = base_props.driverVersion;
    copy_cstr(probe.driver_name, vk12_props.driverName);
    copy_cstr(probe.driver_info, vk12_props.driverInfo);

    probe.subgroup_size                     = vk11_props.subgroupSize;
    probe.min_subgroup_size                 = use_vk13 ? vk13_props.minSubgroupSize
                                                       : (ext_subgroup_size_control ? sg_ctrl_props.minSubgroupSize : vk11_props.subgroupSize);
    probe.max_subgroup_size                 = use_vk13 ? vk13_props.maxSubgroupSize
                                                       : (ext_subgroup_size_control ? sg_ctrl_props.maxSubgroupSize : vk11_props.subgroupSize);
    probe.max_compute_shared_memory_size    = base_props.limits.maxComputeSharedMemorySize;
    probe.max_compute_workgroup_invocations = base_props.limits.maxComputeWorkGroupInvocations;
    probe.max_push_constants_size           = base_props.limits.maxPushConstantsSize;

    probe.amd_wavefronts_per_simd = ext_amd_shader_core ? amd_core_props.wavefrontsPerSimd : 0u;
    probe.nv_shader_warps_per_sm  = ext_nv_sm_builtins ? nv_sm_props.shaderWarpsPerSM : 0u;
    probe.ext_shader_float8       = ext_shader_float8 ? 1 : 0;

    probe.uma                   = uma ? 1 : 0;
    probe.rebar                 = rebar ? 1 : 0;
    probe.buffer_device_address = (bda || vk12_feats.bufferDeviceAddress) ? 1 : 0;
    probe.vma_active            = vkn_vma_is_active() ? 1 : 0;
    probe.fp16_compute          = vk12_feats.shaderFloat16 ? 1 : 0;
    probe.int8_compute          = vk12_feats.shaderInt8 ? 1 : 0;
    probe.bf16_compute          = (ext_bfloat16 && bf16_feats.shaderBFloat16Type) ? 1 : 0;

    probe.ext_coopmat              = ext_coopmat ? 1 : 0;
    probe.feat_coopmat             = (ext_coopmat && cm_feats.cooperativeMatrix) ? 1 : 0;
    probe.coopmat_supported_stages = ext_coopmat ? static_cast<uint32_t>(cm_props_hdr.cooperativeMatrixSupportedStages) : 0u;
    probe.ext_coopmat2             = ext_coopmat2 ? 1 : 0;
    probe.coopmat_enabled          = coopmat_enabled ? 1 : 0;

    if (ext_coopmat && cm_feats.cooperativeMatrix) {
        auto pfn_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (pfn_cm_props) {
            uint32_t cm_count = 0;
            if (pfn_cm_props(phys_dev, &cm_count, nullptr) == VK_SUCCESS && cm_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cm_list(cm_count);
                for (auto& item : cm_list) {
                    item.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    item.pNext = nullptr;
                }
                if (pfn_cm_props(phys_dev, &cm_count, cm_list.data()) == VK_SUCCESS) {
                    std::vector<VknCoopMatShape> all_shapes;
                    all_shapes.reserve(cm_count);
                    for (uint32_t i = 0; i < cm_count; ++i) {
                        const auto& p = cm_list[i];
                        VknCoopMatShape s{};
                        s.m           = p.MSize;
                        s.n           = p.NSize;
                        s.k           = p.KSize;
                        s.a_type      = static_cast<uint32_t>(p.AType);
                        s.b_type      = static_cast<uint32_t>(p.BType);
                        s.c_type      = static_cast<uint32_t>(p.CType);
                        s.result_type = static_cast<uint32_t>(p.ResultType);
                        s.saturating  = p.saturatingAccumulation ? 1 : 0;
                        s.scope       = static_cast<int32_t>(p.scope);
                        all_shapes.push_back(s);
                    }
                    std::stable_sort(all_shapes.begin(), all_shapes.end(),
                        [](const VknCoopMatShape& a, const VknCoopMatShape& b) {
                            return shape_priority(a) < shape_priority(b);
                        });
                    uint32_t n_copy = std::min<uint32_t>(static_cast<uint32_t>(all_shapes.size()), VKN_MAX_COOPMAT_SHAPES);
                    probe.raw_shape_count = n_copy;
                    for (uint32_t i = 0; i < n_copy; ++i) {
                        probe.raw_shapes[i] = all_shapes[i];
                    }
                }
            }
        }
    }

    probe.ext_integer_dot_product = ext_integer_dot_product ? 1 : 0;
    if (use_vk13) {
        probe.feat_integer_dot_product = vk13_feats.shaderIntegerDotProduct ? 1 : 0;
        probe.accel_4x8_signed         = vk13_props.integerDotProduct4x8BitPackedSignedAccelerated ? 1 : 0;
        probe.accel_4x8_unsigned       = vk13_props.integerDotProduct4x8BitPackedUnsignedAccelerated ? 1 : 0;
        probe.accel_4x8_mixed          = vk13_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated ? 1 : 0;
        probe.accel_8_signed           = vk13_props.integerDotProduct8BitSignedAccelerated ? 1 : 0;
        probe.accel_8_unsigned         = vk13_props.integerDotProduct8BitUnsignedAccelerated ? 1 : 0;
    } else if (ext_integer_dot_product) {
        probe.feat_integer_dot_product = idp_feats.shaderIntegerDotProduct ? 1 : 0;
        probe.accel_4x8_signed         = idp_props.integerDotProduct4x8BitPackedSignedAccelerated ? 1 : 0;
        probe.accel_4x8_unsigned       = idp_props.integerDotProduct4x8BitPackedUnsignedAccelerated ? 1 : 0;
        probe.accel_4x8_mixed          = idp_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated ? 1 : 0;
        probe.accel_8_signed           = idp_props.integerDotProduct8BitSignedAccelerated ? 1 : 0;
        probe.accel_8_unsigned         = idp_props.integerDotProduct8BitUnsignedAccelerated ? 1 : 0;
    }
    probe.dp4a_enabled = int_dot_enabled ? 1 : 0;

    probe.effective_api_version = eff_api;
    probe.vk13_enabled          = (en && en->vk_13) ? 1 : 0;
    probe.vk14_enabled          = (en && en->vk_14) ? 1 : 0;

    probe.synchronization2 = use_vk13
        ? (vk13_feats.synchronization2 ? 1 : 0)
        :
#ifdef VK_KHR_synchronization2
          ((ext_synchronization2 && sync2_feats.synchronization2) ? 1 : 0);
#else
          0;
#endif
    probe.maintenance4 = use_vk13
        ? (vk13_feats.maintenance4 ? 1 : 0)
        : ((ext_maintenance4 && maint4_feats.maintenance4) ? 1 : 0);
    probe.subgroup_size_control = use_vk13
        ? (vk13_feats.subgroupSizeControl ? 1 : 0)
        : ((ext_subgroup_size_control && sg_ctrl_feats.subgroupSizeControl) ? 1 : 0);
    probe.compute_full_subgroups = use_vk13
        ? (vk13_feats.computeFullSubgroups ? 1 : 0)
        : ((ext_subgroup_size_control && sg_ctrl_feats.computeFullSubgroups) ? 1 : 0);
    probe.timeline_semaphore = vk12_feats.timelineSemaphore ? 1 : 0;

#if defined(VK_VERSION_1_4)
    if (use_vk14) {
        probe.max_push_descriptors             = vk14_props.maxPushDescriptors;
        probe.push_descriptor                  = vk14_feats.pushDescriptor ? 1 : 0;
        probe.maintenance5                     = vk14_feats.maintenance5 ? 1 : 0;
        probe.maintenance6                     = vk14_feats.maintenance6 ? 1 : 0;
        probe.shader_subgroup_rotate           = vk14_feats.shaderSubgroupRotate ? 1 : 0;
        probe.shader_subgroup_rotate_clustered = vk14_feats.shaderSubgroupRotateClustered ? 1 : 0;
        probe.shader_float_controls2           = vk14_feats.shaderFloatControls2 ? 1 : 0;
        probe.shader_expect_assume             = vk14_feats.shaderExpectAssume ? 1 : 0;
        probe.host_image_copy                  = vk14_feats.hostImageCopy ? 1 : 0;
        probe.pipeline_robustness              = vk14_feats.pipelineRobustness ? 1 : 0;
        probe.global_priority_query            = vk14_feats.globalPriorityQuery ? 1 : 0;
    } else
#endif
    {
#ifdef VK_KHR_push_descriptor
        probe.max_push_descriptors = ext_push_descriptor ? push_desc_props.maxPushDescriptors : 0u;
#endif
        probe.push_descriptor = ext_push_descriptor ? 1 : 0;
#ifdef VK_KHR_maintenance5
        probe.maintenance5 = (ext_maintenance5 && m5_feats.maintenance5) ? 1 : 0;
#endif
#ifdef VK_KHR_maintenance6
        probe.maintenance6 = (ext_maintenance6 && m6_feats.maintenance6) ? 1 : 0;
#endif
#ifdef VK_KHR_shader_subgroup_rotate
        probe.shader_subgroup_rotate           = (ext_subgroup_rotate && sgr_feats.shaderSubgroupRotate) ? 1 : 0;
        probe.shader_subgroup_rotate_clustered = (ext_subgroup_rotate && sgr_feats.shaderSubgroupRotateClustered) ? 1 : 0;
#endif
#ifdef VK_KHR_shader_float_controls2
        probe.shader_float_controls2 = (ext_float_controls2 && fc2_feats.shaderFloatControls2) ? 1 : 0;
#endif
#ifdef VK_KHR_shader_expect_assume
        probe.shader_expect_assume = (ext_expect_assume && ea_feats.shaderExpectAssume) ? 1 : 0;
#endif
#ifdef VK_EXT_host_image_copy
        probe.host_image_copy = (ext_host_image_copy && hic_feats.hostImageCopy) ? 1 : 0;
#endif
#ifdef VK_EXT_pipeline_robustness
        probe.pipeline_robustness = (ext_pipeline_robustness && pr_feats.pipelineRobustness) ? 1 : 0;
#endif
#ifdef VK_KHR_global_priority
        probe.global_priority_query = ((ext_global_priority || ext_global_priority_query) && gpq_feats.globalPriorityQuery) ? 1 : 0;
#endif
    }

    probe.push_descriptor_enabled = (en && en->khr_push_descriptor && disp && disp->cmdPushDescriptorSet != nullptr) ? 1 : 0;
    probe.maintenance5_enabled    = (en && en->khr_maintenance5) ? 1 : 0;
    probe.maintenance6_enabled    = (en && en->khr_maintenance6) ? 1 : 0;

    probe.fp64_compute  = feats2.features.shaderFloat64 ? 1 : 0;
    probe.int64_compute = feats2.features.shaderInt64 ? 1 : 0;
    probe.int64_atomics = vk12_feats.shaderBufferInt64Atomics ? 1 : 0;
#ifdef VK_EXT_shader_float8
    probe.fp8_compute   = (ext_shader_float8 && fp8_feats.shaderFloat8) ? 1 : 0;
    probe.fp8_coopmat   = (ext_shader_float8 && fp8_feats.shaderFloat8CooperativeMatrix) ? 1 : 0;
#endif
#ifdef VK_EXT_shader_atomic_float
    probe.shader_atomic_float32_add = (ext_atomic_float && af_feats.shaderBufferFloat32AtomicAdd) ? 1 : 0;
    probe.shader_atomic_float64_add = (ext_atomic_float && af_feats.shaderBufferFloat64AtomicAdd) ? 1 : 0;
#endif
#ifdef VK_EXT_shader_atomic_float2
    probe.shader_atomic_float16_add    = (ext_atomic_float2 && af2_feats.shaderBufferFloat16AtomicAdd) ? 1 : 0;
    probe.shader_atomic_float32_minmax = (ext_atomic_float2 && af2_feats.shaderBufferFloat32AtomicMinMax) ? 1 : 0;
#endif
#ifdef VK_EXT_shader_64bit_indexing
    probe.shader_64bit_indexing = (ext_shader_64bit_indexing && idx64_feats.shader64BitIndexing) ? 1 : 0;
#endif
#ifdef VK_EXT_cooperative_matrix_maintenance1
    probe.coopmat_maintenance1 = (ext_coopmat_maint1 && (
        cmm1_feats.cooperativeMatrixProperties2 ||
        cmm1_feats.cooperativeMatrixReductions ||
        cmm1_feats.cooperativeMatrixConversions ||
        cmm1_feats.cooperativeMatrixPerElementOperations)) ? 1 : 0;
#endif
    probe.cooperative_vector = (ext_coop_vec_ext
#ifdef VK_NV_cooperative_vector
        || (ext_coop_vec_nv && cv_nv_feats.cooperativeVector)
#endif
        ) ? 1 : 0;
#ifdef VK_KHR_shader_maximal_reconvergence
    probe.shader_maximal_reconvergence = (ext_max_reconvergence && mr_feats.shaderMaximalReconvergence) ? 1 : 0;
#endif
#ifdef VK_KHR_shader_quad_control
    probe.shader_quad_control = (ext_quad_control && qc_feats.shaderQuadControl) ? 1 : 0;
#endif
#ifdef VK_KHR_compute_shader_derivatives
    probe.compute_shader_derivatives = (ext_compute_derivs && (csd_feats.computeDerivativeGroupQuads || csd_feats.computeDerivativeGroupLinear)) ? 1 : 0;
#endif
#ifdef VK_KHR_shader_clock
    probe.shader_clock = (ext_shader_clock && (clk_feats.shaderSubgroupClock || clk_feats.shaderDeviceClock)) ? 1 : 0;
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    probe.workgroup_memory_explicit_layout = (ext_wg_explicit_layout && wgml_feats.workgroupMemoryExplicitLayout) ? 1 : 0;
#endif
#ifdef VK_EXT_descriptor_heap
    probe.descriptor_heap = (ext_descriptor_heap && dh_feats.descriptorHeap) ? 1 : 0;
#else
    probe.descriptor_heap = ext_descriptor_heap ? 1 : 0;
#endif
#ifdef VK_EXT_shader_object
    probe.shader_object = (ext_shader_object && so_feats.shaderObject) ? 1 : 0;
#else
    probe.shader_object = ext_shader_object ? 1 : 0;
#endif
#ifdef VK_EXT_device_generated_commands
    probe.device_generated_commands = (ext_dgc && dgc_feats.deviceGeneratedCommands) ? 1 : 0;
#else
    probe.device_generated_commands = ext_dgc ? 1 : 0;
#endif
    probe.external_memory = (ext_external_memory || ext_external_memory_host) ? 1 : 0;

    VknDeviceCapabilities evaluated{};
    vkn_eval_device_capabilities(&probe, &evaluated);

    {
        std::lock_guard<std::mutex> lock(g_caps_mutex);
        g_cached_caps = evaluated;
        g_caps_cached = true;
    }

    *out = evaluated;
    return 0;
}

} // extern "C"
