#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include "ggml-backend.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

extern "C" {
void* ggml_backend_vk_get_raw_instance(void);
void* ggml_backend_vk_get_raw_physical_device(ggml_backend_t backend);
int   ggml_backend_vk_get_device_alloc_flags(
    ggml_backend_t backend,
    int* out_uma,
    int* out_rebar,
    int* out_bda,
    int* out_prefer_host,
    int* out_disable_hvv,
    int* out_allow_sysmem,
    uint64_t* out_max_buffer_size,
    int* out_coopmat_enabled,
    int* out_int_dot_enabled
);
}

ggml_backend_t vkn_internal_get_backend();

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

    ggml_backend_t backend = vkn_internal_get_backend();
    if (!backend) {
        return -1;
    }

    int uma = 0, rebar = 0, bda = 0, coopmat_enabled = 0, int_dot_enabled = 0;
    ggml_backend_vk_get_device_alloc_flags(
        backend, &uma, &rebar, &bda, nullptr, nullptr, nullptr, nullptr, &coopmat_enabled, &int_dot_enabled);

    {
        std::lock_guard<std::mutex> lock(g_caps_mutex);
        if (g_caps_cached) {
            *out = g_cached_caps;
            out->vma_active      = vkn_vma_is_active() ? 1 : 0;
            out->coopmat_enabled = coopmat_enabled ? 1 : 0;
            out->dp4a_enabled    = int_dot_enabled ? 1 : 0;
            return 0;
        }
    }

    auto inst = static_cast<VkInstance>(ggml_backend_vk_get_raw_instance());
    auto phys_dev = static_cast<VkPhysicalDevice>(ggml_backend_vk_get_raw_physical_device(backend));
    if (inst == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE) {
        return -1;
    }

    VkPhysicalDeviceProperties base_props{};
    vkGetPhysicalDeviceProperties(phys_dev, &base_props);

    uint32_t inst_api = VK_API_VERSION_1_2;
    auto pfn_enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    if (pfn_enum_ver) {
        pfn_enum_ver(&inst_api);
    }
    const uint32_t eff_api = std::min(inst_api, base_props.apiVersion);
    const bool use_vk13 = (eff_api >= VK_API_VERSION_1_3);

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

    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
            ext_coopmat = true;
        } else if (std::strcmp(e.extensionName, "VK_NV_cooperative_matrix2") == 0) {
            ext_coopmat2 = true;
        } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) {
            ext_integer_dot_product = true;
        } else if (std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0) {
            ext_subgroup_size_control = true;
        } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME) == 0) {
            ext_bfloat16 = true;
        } else if (std::strcmp(e.extensionName, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME) == 0) {
            ext_amd_shader_core = true;
        } else if (std::strcmp(e.extensionName, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME) == 0) {
            ext_nv_sm_builtins = true;
        } else if (std::strcmp(e.extensionName, "VK_EXT_shader_float8") == 0) {
            ext_shader_float8 = true;
        }
    }

    // Properties2 query (strictly avoid chaining Vulkan13Properties alongside KHR/EXT equivalents)
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;

    VkPhysicalDeviceVulkan11Properties vk11_props{};
    vk11_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;

    VkPhysicalDeviceVulkan12Properties vk12_props{};
    vk12_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;

    VkPhysicalDeviceVulkan13Properties vk13_props{};
    vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;

    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;

    VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR idp_props{};
    idp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;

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

    // Features2 query (strictly avoid chaining Vulkan13Features alongside KHR/EXT equivalents)
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

    VkPhysicalDeviceVulkan12Features vk12_feats{};
    vk12_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    VkPhysicalDeviceVulkan13Features vk13_feats{};
    vk13_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_feats{};
    idp_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{};
    cm_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16_feats{};
    bf16_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

    VkBaseOutStructure* feat_tail = reinterpret_cast<VkBaseOutStructure*>(&feats2);
    chain_struct(feat_tail, &vk12_feats);
    if (use_vk13) {
        chain_struct(feat_tail, &vk13_feats);
    } else if (ext_integer_dot_product) {
        chain_struct(feat_tail, &idp_feats);
    }
    if (ext_coopmat) {
        chain_struct(feat_tail, &cm_feats);
    }
    if (ext_bfloat16) {
        chain_struct(feat_tail, &bf16_feats);
    }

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
