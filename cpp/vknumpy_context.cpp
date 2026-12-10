#include "vknumpy_context.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

extern "C" {

struct ggml_vk_external_instance_desc {
    uint32_t       struct_size;
    uint32_t       api_version;
    void         * instance;
    const size_t * physical_device_indices;
    size_t         physical_device_count;
    int            debug_utils_enabled;
    void         * pfn_set_debug_name;
    void         * pfn_queue_begin_label;
    void         * pfn_queue_end_label;
    void         * pfn_cmd_begin_label;
    void         * pfn_cmd_end_label;
    void         * pfn_cmd_insert_label;
};

struct ggml_vk_external_device_desc {
    uint32_t            struct_size;
    size_t              device_idx;
    uint32_t            effective_api_version;
    void              * physical_device;
    void              * device;
    uint32_t            compute_queue_family;
    uint32_t            compute_queue_index;
    void              * compute_queue;
    uint32_t            transfer_queue_family;
    uint32_t            transfer_queue_index;
    void              * transfer_queue;
    int                 single_queue;
    int                 async_use_transfer_queue;
    int                 internally_synchronized_queues;
    void              * external_compute_submit_mutex;
    void              * external_transfer_submit_mutex;
    const char * const* enabled_extensions;
    size_t              enabled_extension_count;
    const void        * enabled_features2_pnext;
};

int            ggml_backend_vk_set_external_instance(const ggml_vk_external_instance_desc* desc);
ggml_backend_t ggml_backend_vk_init_external_device(const ggml_vk_external_device_desc* desc);
void           ggml_backend_vk_release_device(size_t dev_idx);
void           ggml_backend_vk_reset_external_instance(void);

} // extern "C"

namespace {

constexpr uint32_t kVendorAMD      = 0x1002u;
constexpr uint32_t kVendorIntel    = 0x8086u;
constexpr uint32_t kVendorNvidia   = 0x10deu;
constexpr uint32_t kVendorQualcomm = 0x5143u;

constexpr uint32_t kDriverAmdProprietary = 1u;
constexpr uint32_t kDriverAmdOpenSource  = 2u;
constexpr uint32_t kDriverMesaRadv       = 3u;
constexpr uint32_t kDriverNvidiaProp     = 4u;
constexpr uint32_t kDriverIntelPropWin   = 5u;
constexpr uint32_t kDriverIntelMesa      = 6u;
constexpr uint32_t kDriverQualcommProp   = 8u;
constexpr uint32_t kDriverMesaTurnip     = 18u;
constexpr uint32_t kDriverMesaDozen      = 23u;
constexpr uint32_t kDriverMesaNvk        = 24u;
constexpr uint32_t kDriverMoltenVk       = 21u;

#ifndef VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR
#define VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR ((VkDeviceQueueCreateFlags)0x00000004)
#endif

#ifndef VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME
#define VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME "VK_KHR_internally_synchronized_queues"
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

#ifndef VK_KHR_cooperative_matrix
#define VK_KHR_cooperative_matrix 1
#define VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "VK_KHR_cooperative_matrix"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR ((VkStructureType)1000506000)
typedef struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        cooperativeMatrix;
    VkBool32        cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;
#endif

struct VknPhysicalDeviceEntry {
    size_t                             raw_vk_index                = 0;
    VkPhysicalDevice                   physical_device             = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties         properties{};
    VkPhysicalDeviceDriverProperties   driver_props{};
    VkPhysicalDeviceIDProperties       id_props{};
    uint32_t                           effective_api_version       = VK_API_VERSION_1_2;
    bool                               has_16bit_storage           = false;
    bool                               supports_memory_budget      = false;
    bool                               supports_host_mem_import    = false;
    bool                               uma                         = false;
    bool                               rebar                       = false;
    size_t                             min_imported_host_alignment = 0;
};

struct VknInstanceState {
    VkInstance                        instance             = VK_NULL_HANDLE;
    uint32_t                          instance_api_version = VK_API_VERSION_1_2;
    bool                              debug_utils_enabled  = false;
    bool                              portability_enabled  = false;
    bool                              ggml_injected        = false;

    PFN_vkSetDebugUtilsObjectNameEXT   pfn_set_debug_name  = nullptr;
    PFN_vkQueueBeginDebugUtilsLabelEXT pfn_queue_begin_lbl = nullptr;
    PFN_vkQueueEndDebugUtilsLabelEXT   pfn_queue_end_lbl   = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT   pfn_cmd_begin_lbl   = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT     pfn_cmd_end_lbl     = nullptr;
    PFN_vkCmdInsertDebugUtilsLabelEXT  pfn_cmd_insert_lbl  = nullptr;

    std::vector<VknPhysicalDeviceEntry> devices;
};

struct VknQueueState {
    uint32_t   compute_queue_family    = UINT32_MAX;
    uint32_t   compute_queue_index     = 0;
    VkQueue    compute_queue           = VK_NULL_HANDLE;

    uint32_t   transfer_queue_family   = UINT32_MAX;
    uint32_t   transfer_queue_index    = 0;
    VkQueue    transfer_queue          = VK_NULL_HANDLE;

    bool       single_queue            = true;
    bool       async_transfer_enabled  = false;
    bool       internally_synchronized = false;

    std::mutex compute_submit_mutex;
    std::mutex transfer_submit_mutex;
};

struct VknDeviceContext {
    bool                 active                = false;
    uint32_t             active_device_index   = 0;
    uint64_t             device_generation     = 0;
    VkPhysicalDevice     physical_device       = VK_NULL_HANDLE;
    VkDevice             device                = VK_NULL_HANDLE;
    uint32_t             effective_api_version = VK_API_VERSION_1_2;

    VknEnabledExtensions enabled_exts{};
    VknDeviceDispatch    dispatch{};
    VknQueueState        queues{};
    VknMemoryProfile     memory{};
    int                  coopmat_enabled                  = 0;
    int                  dp4a_enabled                     = 0;
    bool                 global_priority_applied          = false;
    int32_t              compute_queue_global_priority    = 256;
    int32_t              supported_global_priorities_mask = 0x2;
};

const char* const k_no_gpu_error =
    "No Vulkan GPU available on this machine. "
    "vkops is built for Vulkan 1.3+ GPUs (AMD, Intel, NVIDIA, Apple MoltenVK) "
    "and is not meant to run on CPU.";

VknInstanceState g_inst;
VknDeviceContext g_dev;
std::mutex g_hooks_mutex;
std::vector<void(*)(void)> g_shutdown_hooks;

const char* vkn_getenv(const char* primary) {
    if (const char* v = std::getenv(primary); v && v[0]) return v;
    return nullptr;
}

bool env_truthy(const char* name) {
    const char* v = vkn_getenv(name);
    if (!v || !v[0]) return false;
    return std::strcmp(v, "1") == 0 ||
           std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0;
}

uint32_t parse_max_api_version(const char* raw) {
    if (!raw || !raw[0]) return 0;
    char* end = nullptr;
    unsigned long major = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '.') return 0;
    const char* p2 = end + 1;
    unsigned long minor = std::strtoul(p2, &end, 10);
    if (end == p2) return 0;
    unsigned long patch = 0;
    if (*end == '.') {
        const char* p3 = end + 1;
        patch = std::strtoul(p3, &end, 10);
        if (end == p3) return 0;
    }
    if (*end != '\0' || major == 0) return 0;
    uint32_t ver = VK_MAKE_API_VERSION(0, static_cast<uint32_t>(major),
                                       static_cast<uint32_t>(minor),
                                       static_cast<uint32_t>(patch));
    return (ver >= VK_API_VERSION_1_2) ? ver : 0;
}

int32_t parse_queue_global_priority(const char* raw) {
    if (!raw || !raw[0]) return 0;
    std::string s(raw);
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    if (s == "low" || s == "128") return 128;
    if (s == "medium" || s == "256") return 256;
    if (s == "high" || s == "512") return 512;
    if (s == "realtime" || s == "1024") return 1024;
    return 0;
}

int32_t prio_to_mask_bit(int32_t p) {
    switch (p) {
        case 128:  return 0x1;
        case 256:  return 0x2;
        case 512:  return 0x4;
        case 1024: return 0x8;
        default:   return 0;
    }
}

int32_t clamp_prio_to_mask(int32_t req, int32_t mask) {
    if (req == 0) return 256;
    if ((mask & prio_to_mask_bit(req)) != 0) return req;
    const int32_t order[4] = { 1024, 512, 256, 128 };
    // Try highest supported priority <= req first, then fall back to medium or lowest supported
    for (int32_t cand : order) {
        if (cand <= req && (mask & prio_to_mask_bit(cand)) != 0) {
            return cand;
        }
    }
    if (mask & 0x2) return 256;
    for (int32_t cand : order) {
        if (mask & prio_to_mask_bit(cand)) return cand;
    }
    return 256;
}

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

bool has_ext_in_list(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

bool has_ext_str(const std::vector<const char*>& list, const char* name) {
    for (const char* s : list) {
        if (s && std::strcmp(s, name) == 0) {
            return true;
        }
    }
    return false;
}

bool probe_has_rebar(VkPhysicalDevice phys_dev) {
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev, &mem_props);
    const VkMemoryPropertyFlags hvv =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t vram_heap = UINT32_MAX;
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        const VkMemoryType& t = mem_props.memoryTypes[i];
        if (vram_heap == UINT32_MAX && (t.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            vram_heap = t.heapIndex;
        }
        if ((t.propertyFlags & hvv) == hvv && t.heapIndex == vram_heap) {
            return true;
        }
    }
    return false;
}

int driver_priority(uint32_t vendor_id, uint32_t driver_id) {
    if (driver_id == kDriverMesaDozen) return 100;
    switch (vendor_id) {
        case kVendorAMD:
            if (driver_id == kDriverMesaRadv) return 1;
            if (driver_id == kDriverAmdOpenSource) return 2;
            if (driver_id == kDriverAmdProprietary) return 3;
            break;
        case kVendorIntel:
            if (driver_id == kDriverIntelMesa) return 1;
            if (driver_id == kDriverIntelPropWin) return 2;
            break;
        case kVendorNvidia:
            if (driver_id == kDriverNvidiaProp) return 1;
            if (driver_id == kDriverMesaNvk) return 2;
            break;
        case kVendorQualcomm:
            if (driver_id == kDriverQualcommProp) return 1;
            if (driver_id == kDriverMesaTurnip) return 2;
            break;
        default:
            break;
    }
    return 1000;
}

bool check_16bit_storage(VkInstance inst, VkPhysicalDevice phys_dev) {
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan11Features vk11{};
    vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f2.pNext = &vk11;

    auto pfn_gf2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2"));
    if (pfn_gf2) {
        pfn_gf2(phys_dev, &f2);
    } else {
        vkGetPhysicalDeviceFeatures2(phys_dev, &f2);
    }
    return vk11.storageBuffer16BitAccess == VK_TRUE;
}

void query_phys_entry_metadata(
    VkInstance inst,
    uint32_t inst_api,
    size_t raw_idx,
    VkPhysicalDevice phys_dev,
    VknPhysicalDeviceEntry& out
) {
    out.raw_vk_index = raw_idx;
    out.physical_device = phys_dev;

    out.driver_props = {};
    out.driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    out.id_props = {};
    out.id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    out.driver_props.pNext = &out.id_props;

    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &out.driver_props;

    auto pfn_gp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
    if (pfn_gp2) {
        pfn_gp2(phys_dev, &p2);
    } else {
        vkGetPhysicalDeviceProperties2(phys_dev, &p2);
    }
    out.properties = p2.properties;
    out.effective_api_version = std::min(inst_api, out.properties.apiVersion);
    out.has_16bit_storage = check_16bit_storage(inst, phys_dev);
    out.uma = (out.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
    out.rebar = probe_has_rebar(phys_dev);

    uint32_t ext_cnt = 0;
    std::vector<VkExtensionProperties> exts;
    if (vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
        exts.resize(ext_cnt);
        if (vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_cnt, exts.data()) != VK_SUCCESS) {
            exts.clear();
        }
    }
    out.supports_memory_budget = has_ext_in_list(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    out.supports_host_mem_import = has_ext_in_list(exts, "VK_EXT_external_memory_host");

    if (out.supports_host_mem_import) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
        host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 hp2{};
        hp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        hp2.pNext = &host_props;
        if (pfn_gp2) {
            pfn_gp2(phys_dev, &hp2);
        } else {
            vkGetPhysicalDeviceProperties2(phys_dev, &hp2);
        }
        out.min_imported_host_alignment = host_props.minImportedHostPointerAlignment;
    }
}

uint32_t find_queue_family_index(
    const std::vector<VkQueueFamilyProperties>& props,
    VkQueueFlags required,
    VkQueueFlags avoid,
    int32_t avoid_idx,
    uint32_t min_count
) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(props.size()); ++i) {
        if (static_cast<int32_t>(i) == avoid_idx) continue;
        if ((props[i].queueFlags & required) == required &&
            (props[i].queueFlags & avoid) == 0 &&
            props[i].queueCount >= min_count) {
            return i;
        }
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(props.size()); ++i) {
        if ((props[i].queueFlags & required) == required && props[i].queueCount >= min_count) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool coopmat_driver_supported(
    uint32_t vendor_id,
    uint32_t device_type,
    uint32_t driver_id,
    uint32_t min_sg,
    uint32_t max_sg,
    bool accel_mixed,
    bool ext_fp8
) {
    if (vendor_id == kVendorAMD) {
        if (driver_id == kDriverAmdProprietary || driver_id == kDriverAmdOpenSource) {
            bool is_rdna3_or_4 = (min_sg == 32 && max_sg == 64) && (accel_mixed || ext_fp8);
            return is_rdna3_or_4;
        }
        return true;
    }
    if (vendor_id == kVendorIntel) {
        if (min_sg == 16) return true; // Xe2+
        if (min_sg == 8 && device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && driver_id == kDriverIntelPropWin) {
            return true;
        }
        return false;
    }
    return true;
}

} // namespace

int vkn_ctx_ensure_instance(std::string& err_out) {
    if (g_inst.instance != VK_NULL_HANDLE) {
        return 0;
    }

    auto pfn_enum_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"));
    if (!pfn_enum_ver) {
        err_out = std::string(k_no_gpu_error) + " (Vulkan 1.2+ loader required)";
        return -1;
    }

    uint32_t inst_api = 0;
    if (pfn_enum_ver(&inst_api) != VK_SUCCESS || inst_api < VK_API_VERSION_1_2) {
        err_out = std::string(k_no_gpu_error) + " (Vulkan 1.2+ instance required)";
        return -1;
    }
    if (const char* cap_env = vkn_getenv("VKOPS_MAX_API_VERSION"); cap_env && cap_env[0]) {
        uint32_t cap_ver = parse_max_api_version(cap_env);
        if (cap_ver >= VK_API_VERSION_1_2 && cap_ver < inst_api) {
            inst_api = cap_ver;
        }
    }

    uint32_t ext_cnt = 0;
    std::vector<VkExtensionProperties> inst_exts;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
        inst_exts.resize(ext_cnt);
        if (vkEnumerateInstanceExtensionProperties(nullptr, &ext_cnt, inst_exts.data()) != VK_SUCCESS) {
            inst_exts.clear();
        }
    }

    std::vector<const char*> enabled_inst_exts;
    bool portability = false;
#ifdef __APPLE__
    if (has_ext_in_list(inst_exts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        enabled_inst_exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        portability = true;
    }
#endif
    bool want_debug_utils = (std::getenv("GGML_VK_DEBUG_MARKERS") != nullptr) ||
                            (vkn_getenv("VKOPS_DEBUG_MARKERS") != nullptr);
    bool debug_utils = false;
    if (want_debug_utils && has_ext_in_list(inst_exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        enabled_inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        debug_utils = true;
    }

    // Optional WSI: lets a caller create a window surface on this instance.
    if (has_ext_in_list(inst_exts, VK_KHR_SURFACE_EXTENSION_NAME)) {
        enabled_inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        if (has_ext_in_list(inst_exts, "VK_KHR_wayland_surface")) {
            enabled_inst_exts.push_back("VK_KHR_wayland_surface");
        }
        if (has_ext_in_list(inst_exts, "VK_KHR_xlib_surface")) {
            enabled_inst_exts.push_back("VK_KHR_xlib_surface");
        }
    }

    VkApplicationInfo app_info{};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "vkops";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName        = "vknumpy";
    app_info.engineVersion      = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion         = inst_api;

    VkInstanceCreateInfo ici{};
    ici.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo        = &app_info;
    ici.enabledExtensionCount   = static_cast<uint32_t>(enabled_inst_exts.size());
    ici.ppEnabledExtensionNames = enabled_inst_exts.empty() ? nullptr : enabled_inst_exts.data();
#ifdef __APPLE__
    if (portability) {
        ici.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
#endif

    VkInstance inst = VK_NULL_HANDLE;
    VkResult rc = vkCreateInstance(&ici, nullptr, &inst);
    if (rc != VK_SUCCESS || inst == VK_NULL_HANDLE) {
        err_out = std::string(k_no_gpu_error) + " (vkCreateInstance failed, VkResult=" + std::to_string(static_cast<int>(rc)) + ")";
        return -1;
    }

    uint32_t phys_cnt = 0;
    rc = vkEnumeratePhysicalDevices(inst, &phys_cnt, nullptr);
    if (rc != VK_SUCCESS || phys_cnt == 0) {
        vkDestroyInstance(inst, nullptr);
        err_out = k_no_gpu_error;
        return -1;
    }
    std::vector<VkPhysicalDevice> raw_phys(phys_cnt);
    rc = vkEnumeratePhysicalDevices(inst, &phys_cnt, raw_phys.data());
    if (rc != VK_SUCCESS) {
        vkDestroyInstance(inst, nullptr);
        err_out = k_no_gpu_error;
        return -1;
    }

    std::vector<VknPhysicalDeviceEntry> all_entries(phys_cnt);
    for (uint32_t i = 0; i < phys_cnt; ++i) {
        query_phys_entry_metadata(inst, inst_api, i, raw_phys[i], all_entries[i]);
    }

    std::vector<VknPhysicalDeviceEntry> selected;
    const char* visible_env = vkn_getenv("VKOPS_VISIBLE_DEVICES");
    if (!visible_env || !visible_env[0]) {
        visible_env = std::getenv("GGML_VK_VISIBLE_DEVICES");
    }

    if (visible_env && visible_env[0]) {
        std::string s(visible_env);
        std::replace(s.begin(), s.end(), ',', ' ');
        std::stringstream ss(s);
        size_t idx = 0;
        while (ss >> idx) {
            if (idx >= all_entries.size()) {
                vkDestroyInstance(inst, nullptr);
                err_out = "Invalid device index " + std::to_string(idx) + " in VKOPS_VISIBLE_DEVICES / GGML_VK_VISIBLE_DEVICES";
                return -1;
            }
            if (all_entries[idx].has_16bit_storage) {
                selected.push_back(all_entries[idx]);
            }
        }
    } else {
        for (size_t i = 0; i < all_entries.size(); ++i) {
            const auto& cand = all_entries[i];
            if ((cand.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                 cand.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) &&
                cand.has_16bit_storage) {
                auto dup = std::find_if(selected.begin(), selected.end(), [&](const VknPhysicalDeviceEntry& prev) {
                    bool same_uuid = std::memcmp(prev.id_props.deviceUUID, cand.id_props.deviceUUID, VK_UUID_SIZE) == 0;
                    if (!same_uuid && prev.id_props.deviceLUIDValid && cand.id_props.deviceLUIDValid) {
                        same_uuid = std::memcmp(prev.id_props.deviceLUID, cand.id_props.deviceLUID, VK_LUID_SIZE) == 0;
                    }
                    bool both_molten = (static_cast<uint32_t>(prev.driver_props.driverID) == kDriverMoltenVk &&
                                        static_cast<uint32_t>(cand.driver_props.driverID) == kDriverMoltenVk);
                    return same_uuid && !both_molten;
                });
                if (dup == selected.end()) {
                    selected.push_back(cand);
                } else {
                    int old_prio = driver_priority(dup->properties.vendorID, static_cast<uint32_t>(dup->driver_props.driverID));
                    int new_prio = driver_priority(cand.properties.vendorID, static_cast<uint32_t>(cand.driver_props.driverID));
                    if (new_prio < old_prio) {
                        selected.erase(dup);
                        selected.push_back(cand);
                    }
                }
            }
        }

        if (selected.empty()) {
            for (const auto& cand : all_entries) {
                if (cand.properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && cand.has_16bit_storage) {
                    selected.push_back(cand);
                    break;
                }
            }
        }

        if (selected.empty() && env_truthy("VKOPS_ALLOW_CPU_VULKAN")) {
            for (const auto& cand : all_entries) {
                if (cand.has_16bit_storage) {
                    selected.push_back(cand);
                }
            }
        }
    }

    if (selected.empty()) {
        vkDestroyInstance(inst, nullptr);
        err_out = k_no_gpu_error;
        return -1;
    }

    g_inst.instance = inst;
    g_inst.instance_api_version = inst_api;
    g_inst.debug_utils_enabled = debug_utils;
    g_inst.portability_enabled = portability;
    g_inst.devices = std::move(selected);

    if (debug_utils) {
        g_inst.pfn_set_debug_name  = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(vkGetInstanceProcAddr(inst, "vkSetDebugUtilsObjectNameEXT"));
        g_inst.pfn_queue_begin_lbl = reinterpret_cast<PFN_vkQueueBeginDebugUtilsLabelEXT>(vkGetInstanceProcAddr(inst, "vkQueueBeginDebugUtilsLabelEXT"));
        g_inst.pfn_queue_end_lbl   = reinterpret_cast<PFN_vkQueueEndDebugUtilsLabelEXT>(vkGetInstanceProcAddr(inst, "vkQueueEndDebugUtilsLabelEXT"));
        g_inst.pfn_cmd_begin_lbl   = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(vkGetInstanceProcAddr(inst, "vkCmdBeginDebugUtilsLabelEXT"));
        g_inst.pfn_cmd_end_lbl     = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(vkGetInstanceProcAddr(inst, "vkCmdEndDebugUtilsLabelEXT"));
        g_inst.pfn_cmd_insert_lbl  = reinterpret_cast<PFN_vkCmdInsertDebugUtilsLabelEXT>(vkGetInstanceProcAddr(inst, "vkCmdInsertDebugUtilsLabelEXT"));
    }

    std::vector<size_t> raw_indices;
    raw_indices.reserve(g_inst.devices.size());
    for (const auto& d : g_inst.devices) {
        raw_indices.push_back(d.raw_vk_index);
    }

    ggml_vk_external_instance_desc ext_inst{};
    ext_inst.struct_size             = sizeof(ext_inst);
    ext_inst.api_version             = inst_api;
    ext_inst.instance                = static_cast<void*>(inst);
    ext_inst.physical_device_indices = raw_indices.data();
    ext_inst.physical_device_count   = raw_indices.size();
    ext_inst.debug_utils_enabled     = debug_utils ? 1 : 0;
    ext_inst.pfn_set_debug_name      = reinterpret_cast<void*>(g_inst.pfn_set_debug_name);
    ext_inst.pfn_queue_begin_label   = reinterpret_cast<void*>(g_inst.pfn_queue_begin_lbl);
    ext_inst.pfn_queue_end_label     = reinterpret_cast<void*>(g_inst.pfn_queue_end_lbl);
    ext_inst.pfn_cmd_begin_label     = reinterpret_cast<void*>(g_inst.pfn_cmd_begin_lbl);
    ext_inst.pfn_cmd_end_label       = reinterpret_cast<void*>(g_inst.pfn_cmd_end_lbl);
    ext_inst.pfn_cmd_insert_label    = reinterpret_cast<void*>(g_inst.pfn_cmd_insert_lbl);

    if (ggml_backend_vk_set_external_instance(&ext_inst) != 0) {
        vkDestroyInstance(inst, nullptr);
        g_inst = VknInstanceState{};
        err_out = "ggml_backend_vk_set_external_instance failed";
        return -1;
    }
    g_inst.ggml_injected = true;
    return 0;
}

void vkn_ctx_destroy_instance(void) {
    if (g_inst.ggml_injected) {
        ggml_backend_vk_reset_external_instance();
        g_inst.ggml_injected = false;
    }
    if (g_inst.instance != VK_NULL_HANDLE) {
        vkDestroyInstance(g_inst.instance, nullptr);
    }
    g_inst = VknInstanceState{};
}

int vkn_ctx_device_count(std::string& err_out) {
    if (vkn_ctx_ensure_instance(err_out) != 0) {
        return 0;
    }
    return static_cast<int>(g_inst.devices.size());
}

void vkn_ctx_query_device_memory(uint32_t dev_idx, size_t* out_free, size_t* out_total) {
    if (out_free) *out_free = 0;
    if (out_total) *out_total = 0;
    if (g_inst.instance == VK_NULL_HANDLE || dev_idx >= g_inst.devices.size()) {
        return;
    }
    const auto& entry = g_inst.devices[dev_idx];
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 mp2{};
    mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    if (entry.supports_memory_budget) {
        mp2.pNext = &budget;
    }

    auto pfn_gmp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
        vkGetInstanceProcAddr(g_inst.instance, "vkGetPhysicalDeviceMemoryProperties2"));
    if (pfn_gmp2) {
        pfn_gmp2(entry.physical_device, &mp2);
    } else {
        vkGetPhysicalDeviceMemoryProperties2(entry.physical_device, &mp2);
    }

    size_t total = 0;
    size_t free = 0;
    for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
        const VkMemoryHeap& heap = mp2.memoryProperties.memoryHeaps[i];
        if (entry.uma || (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
            total += static_cast<size_t>(heap.size);
            if (entry.supports_memory_budget && i < VK_MAX_MEMORY_HEAPS) {
                VkDeviceSize b = std::min(budget.heapBudget[i], heap.size);
                free += static_cast<size_t>(b > budget.heapUsage[i] ? (b - budget.heapUsage[i]) : 0);
            } else {
                free += static_cast<size_t>(heap.size);
            }
        }
    }
    if (total == 0 && mp2.memoryProperties.memoryHeapCount > 0) {
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
            total += static_cast<size_t>(mp2.memoryProperties.memoryHeaps[i].size);
            free += static_cast<size_t>(mp2.memoryProperties.memoryHeaps[i].size);
        }
    }
    if (out_free) *out_free = free;
    if (out_total) *out_total = total;
}

int vkn_ctx_list_devices(
    VknDeviceSummary* out_list,
    int max_count,
    int active_idx,
    bool active_initialized,
    std::string& err_out
) {
    if (vkn_ctx_ensure_instance(err_out) != 0) {
        return -1;
    }
    const int n = static_cast<int>(g_inst.devices.size());
    if (!out_list || max_count <= 0) {
        return n;
    }
    const int count = std::min(n, max_count);
    auto pfn_gp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(g_inst.instance, "vkGetPhysicalDeviceProperties2"));
    auto pfn_gf2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        vkGetInstanceProcAddr(g_inst.instance, "vkGetPhysicalDeviceFeatures2"));

    for (int i = 0; i < count; ++i) {
        const auto& entry = g_inst.devices[i];
        VknDeviceSummary& dst = out_list[i];
        std::memset(&dst, 0, sizeof(dst));

        uint32_t ext_cnt = 0;
        std::vector<VkExtensionProperties> exts;
        if (vkEnumerateDeviceExtensionProperties(entry.physical_device, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
            exts.resize(ext_cnt);
            if (vkEnumerateDeviceExtensionProperties(entry.physical_device, nullptr, &ext_cnt, exts.data()) != VK_SUCCESS) {
                exts.clear();
            }
        }

        const bool use_vk13 = (entry.effective_api_version >= VK_API_VERSION_1_3);
        const bool ext_sg_ctrl = has_ext_in_list(exts, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        const bool ext_idp = has_ext_in_list(exts, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
        const bool ext_amd_core = has_ext_in_list(exts, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME);
        const bool ext_nv_sm = has_ext_in_list(exts, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
        const bool ext_fp8 = has_ext_in_list(exts, "VK_EXT_shader_float8");

        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        VkPhysicalDeviceVulkan11Properties vk11_p{};
        vk11_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties vk13_p{};
        vk13_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_p{};
        sg_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
        VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR idp_p{};
        idp_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;
        VkPhysicalDeviceShaderCorePropertiesAMD amd_p{};
        amd_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD;
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV nv_p{};
        nv_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;

        VkBaseOutStructure* pt = reinterpret_cast<VkBaseOutStructure*>(&p2);
        chain_struct(pt, &vk11_p);
        if (use_vk13) {
            chain_struct(pt, &vk13_p);
        } else {
            if (ext_sg_ctrl) chain_struct(pt, &sg_p);
            if (ext_idp) chain_struct(pt, &idp_p);
        }
        if (ext_amd_core) chain_struct(pt, &amd_p);
        if (ext_nv_sm) chain_struct(pt, &nv_p);

        if (pfn_gp2) pfn_gp2(entry.physical_device, &p2);
        else vkGetPhysicalDeviceProperties2(entry.physical_device, &p2);

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        VkPhysicalDeviceVulkan13Features vk13_f{};
        vk13_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_f{};
        idp_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
        VkBaseOutStructure* ft = reinterpret_cast<VkBaseOutStructure*>(&f2);
        if (use_vk13) chain_struct(ft, &vk13_f);
        else if (ext_idp) chain_struct(ft, &idp_f);

        if (pfn_gf2) pfn_gf2(entry.physical_device, &f2);
        else vkGetPhysicalDeviceFeatures2(entry.physical_device, &f2);

        VknRawCapProbe probe{};
        probe.vendor_id      = entry.properties.vendorID;
        probe.device_id      = entry.properties.deviceID;
        probe.device_type    = static_cast<uint32_t>(entry.properties.deviceType);
        probe.api_version    = entry.properties.apiVersion;
        probe.driver_id      = static_cast<uint32_t>(entry.driver_props.driverID);
        probe.driver_version = entry.properties.driverVersion;
        copy_cstr(probe.driver_name, entry.driver_props.driverName);
        copy_cstr(probe.driver_info, entry.driver_props.driverInfo);
        probe.subgroup_size     = vk11_p.subgroupSize;
        probe.min_subgroup_size = use_vk13 ? vk13_p.minSubgroupSize : (ext_sg_ctrl ? sg_p.minSubgroupSize : vk11_p.subgroupSize);
        probe.max_subgroup_size = use_vk13 ? vk13_p.maxSubgroupSize : (ext_sg_ctrl ? sg_p.maxSubgroupSize : vk11_p.subgroupSize);
        probe.amd_wavefronts_per_simd = ext_amd_core ? amd_p.wavefrontsPerSimd : 0u;
        probe.nv_shader_warps_per_sm  = ext_nv_sm ? nv_p.shaderWarpsPerSM : 0u;
        probe.ext_shader_float8       = ext_fp8 ? 1 : 0;
        probe.ext_coopmat             = has_ext_in_list(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) ? 1 : 0;
        probe.accel_4x8_signed        = use_vk13 ? (vk13_p.integerDotProduct4x8BitPackedSignedAccelerated ? 1 : 0)
                                                 : (ext_idp && idp_p.integerDotProduct4x8BitPackedSignedAccelerated ? 1 : 0);
        probe.accel_4x8_mixed         = use_vk13 ? (vk13_p.integerDotProduct4x8BitPackedMixedSignednessAccelerated ? 1 : 0)
                                                 : (ext_idp && idp_p.integerDotProduct4x8BitPackedMixedSignednessAccelerated ? 1 : 0);

        VknDeviceCapabilities eval{};
        vkn_eval_device_capabilities(&probe, &eval);

        size_t free_b = 0, total_b = 0;
        vkn_ctx_query_device_memory(static_cast<uint32_t>(i), &free_b, &total_b);

        dst.index              = static_cast<uint32_t>(i);
        dst.vendor_id          = entry.properties.vendorID;
        dst.device_id          = entry.properties.deviceID;
        dst.device_type        = static_cast<uint32_t>(entry.properties.deviceType);
        dst.api_version        = entry.properties.apiVersion;
        dst.driver_id          = static_cast<uint32_t>(entry.driver_props.driverID);
        dst.total_memory_bytes = static_cast<uint64_t>(total_b);
        dst.free_memory_bytes  = static_cast<uint64_t>(free_b);
        dst.uma                = entry.uma ? 1 : 0;
        dst.rebar              = entry.rebar ? 1 : 0;
        dst.is_active          = (active_initialized && i == active_idx) ? 1 : 0;
        copy_cstr(dst.name, entry.properties.deviceName);
        copy_cstr(dst.vendor_name, eval.vendor_name);
        copy_cstr(dst.driver_name, entry.driver_props.driverName);
        copy_cstr(dst.architecture, eval.architecture);
    }
    return count;
}

int vkn_ctx_init_device(uint32_t dev_idx, ggml_backend_t* out_ggml_backend, std::string& err_out) {
    if (!out_ggml_backend) {
        err_out = "Internal error: null out_ggml_backend";
        return -1;
    }
    *out_ggml_backend = nullptr;

    if (vkn_ctx_ensure_instance(err_out) != 0) {
        return -1;
    }
    if (dev_idx >= g_inst.devices.size()) {
        err_out = "Vulkan device index " + std::to_string(dev_idx) + " out of range (count=" +
                  std::to_string(g_inst.devices.size()) + ")";
        return -1;
    }

    const VknPhysicalDeviceEntry& entry = g_inst.devices[dev_idx];
    VkPhysicalDevice phys_dev = entry.physical_device;
    const uint32_t eff_api = entry.effective_api_version;
    const bool use_vk13 = (eff_api >= VK_API_VERSION_1_3);
#if defined(VK_VERSION_1_4)
    const bool use_vk14 = (eff_api >= VK_API_VERSION_1_4);
#else
    const bool use_vk14 = false;
#endif

    uint32_t qf_cnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_cnt, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_cnt);
    if (qf_cnt > 0) {
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_cnt, qf_props.data());
    }

    const bool allow_gfx = (std::getenv("GGML_VK_ALLOW_GRAPHICS_QUEUE") != nullptr);
    const VkQueueFlags avoid_gfx = allow_gfx ? 0 : VK_QUEUE_GRAPHICS_BIT;
    uint32_t compute_qf = find_queue_family_index(qf_props, VK_QUEUE_COMPUTE_BIT, avoid_gfx, -1, 1);
    if (compute_qf == UINT32_MAX) {
        err_out = "No Vulkan compute queue family found on device";
        return -1;
    }
    uint32_t transfer_qf = find_queue_family_index(qf_props, VK_QUEUE_TRANSFER_BIT, VK_QUEUE_COMPUTE_BIT | avoid_gfx, static_cast<int32_t>(compute_qf), 1);
    if (transfer_qf == UINT32_MAX) {
        transfer_qf = compute_qf;
    }
    const bool single_queue = (compute_qf == transfer_qf) && (qf_props[compute_qf].queueCount == 1);
    const uint32_t compute_qi = 0;
    const uint32_t transfer_qi = (!single_queue && compute_qf == transfer_qf) ? 1 : 0;

    uint32_t ext_cnt = 0;
    std::vector<VkExtensionProperties> adv_exts;
    if (vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
        adv_exts.resize(ext_cnt);
        if (vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_cnt, adv_exts.data()) != VK_SUCCESS) {
            adv_exts.clear();
        }
    }

    auto adv = [&](const char* name) -> bool { return has_ext_in_list(adv_exts, name); };

    // Probe physical device properties & features (strictly avoiding duplicate core vs KHR/EXT structs)
    auto pfn_gp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(g_inst.instance, "vkGetPhysicalDeviceProperties2"));
    auto pfn_gf2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
        vkGetInstanceProcAddr(g_inst.instance, "vkGetPhysicalDeviceFeatures2"));

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceMaintenance3Properties props3{};
    props3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    VkPhysicalDeviceVulkan11Properties vk11_props{};
    vk11_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    VkPhysicalDeviceVulkan13Properties vk13_props{};
    vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceMaintenance4Properties maint4_props{};
    maint4_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
    VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR idp_props{};
    idp_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;

    VkBaseOutStructure* pt = reinterpret_cast<VkBaseOutStructure*>(&props2);
    chain_struct(pt, &props3);
    chain_struct(pt, &vk11_props);
    if (use_vk13) {
        chain_struct(pt, &vk13_props);
    } else {
        if (adv("VK_KHR_maintenance4")) chain_struct(pt, &maint4_props);
        if (adv(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) chain_struct(pt, &sg_props);
        if (adv(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) chain_struct(pt, &idp_props);
    }
    if (pfn_gp2) pfn_gp2(phys_dev, &props2);
    else vkGetPhysicalDeviceProperties2(phys_dev, &props2);

    // Features2 probe
    VkPhysicalDeviceFeatures2 feats2{};
    feats2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;

    VkPhysicalDeviceVulkan11Features vk11_feats{};
    vk11_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;

    VkPhysicalDeviceVulkan12Features vk12_feats{};
    vk12_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;

    VkPhysicalDeviceVulkan13Features vk13_feats{};
    vk13_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;

#if defined(VK_VERSION_1_4)
    VkPhysicalDeviceVulkan14Features vk14_feats{};
    vk14_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
#endif

    VkPhysicalDeviceMaintenance4Features maint4_feats{};
    maint4_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;

    VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sg_feats{};
    sg_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;

    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idp_feats{};
    idp_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;

#ifdef VK_EXT_pipeline_robustness
    VkPhysicalDevicePipelineRobustnessFeaturesEXT pr_feats{};
    pr_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT;
#endif
#ifdef VK_KHR_maintenance5
    VkPhysicalDeviceMaintenance5FeaturesKHR m5_feats{};
    m5_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR;
#endif
#ifdef VK_KHR_maintenance6
    VkPhysicalDeviceMaintenance6FeaturesKHR m6_feats{};
    m6_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
#endif
#ifdef VK_KHR_global_priority
    VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR gpq_feats{};
    gpq_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR;
#endif

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feats{};
    cm_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceShaderBfloat16FeaturesKHR bf16_feats{};
    bf16_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;

#ifdef VK_NV_cooperative_matrix2
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV cm2_feats{};
    cm2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV;
#endif
#ifdef VK_EXT_cooperative_matrix_maintenance1
    VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT cmm1_feats{};
    cmm1_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_MAINTENANCE_1_FEATURES_EXT;
#endif
#ifdef VK_NV_cooperative_matrix_decode_vector
    VkPhysicalDeviceCooperativeMatrixDecodeVectorFeaturesNV cm_dv_feats{};
    cm_dv_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV;
#endif
#ifdef VK_EXT_shader_float8
    VkPhysicalDeviceShaderFloat8FeaturesEXT fp8_feats{};
    fp8_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_ocp_microscaling_types
    VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT ocp_feats{};
    ocp_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OCP_MICROSCALING_TYPES_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_64bit_indexing
    VkPhysicalDeviceShader64BitIndexingFeaturesEXT idx64_feats{};
    idx64_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_64_BIT_INDEXING_FEATURES_EXT;
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wgml_feats{};
    wgml_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
#endif
#ifdef VK_KHR_shader_clock
    VkPhysicalDeviceShaderClockFeaturesKHR clock_feats{};
    clock_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR;
#endif
#ifdef VK_KHR_pipeline_executable_properties
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feats{};
    pep_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
#endif
#ifdef VK_VALVE_shader_mixed_float_dot_product
    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot2_feats{};
    dot2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE;
#endif
#ifdef VK_EXT_memory_priority
    VkPhysicalDeviceMemoryPriorityFeaturesEXT mp_feats{};
    mp_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
#endif
#ifdef VK_EXT_device_fault
    VkPhysicalDeviceFaultFeaturesEXT fault_feats{};
    fault_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_atomic_float
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af_feats{};
    af_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
#endif
#ifdef VK_EXT_shader_atomic_float2
    VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT af2_feats{};
    af2_feats.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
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
    struct LocalIntSyncFeats {
        VkStructureType sType;
        void*           pNext;
        VkBool32        internallySynchronizedQueues;
    } int_sync_feats{
        static_cast<VkStructureType>(1000504000), nullptr, VK_FALSE
    };

    const bool adv_16bit_storage   = adv("VK_KHR_16bit_storage");
    const bool adv_fp16_int8       = adv("VK_KHR_shader_float16_int8");
    const bool adv_maint4          = !use_vk13 && adv("VK_KHR_maintenance4");
    const bool adv_sg_ctrl         = !use_vk13 && adv(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    const bool adv_idp             = !use_vk13 && adv(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    const bool adv_push_desc       = !use_vk14 && adv("VK_KHR_push_descriptor");
    const bool adv_pipe_robust     = !use_vk14 && adv("VK_EXT_pipeline_robustness");
    const bool adv_maint5          = !use_vk14 && use_vk13 && adv("VK_KHR_maintenance5");
    const bool adv_maint6          = !use_vk14 && adv("VK_KHR_maintenance6");
    const bool adv_gp              = !use_vk14 && adv("VK_KHR_global_priority");
    const bool adv_swapchain       = adv("VK_KHR_swapchain");

    const bool disable_coopmat     = (std::getenv("GGML_VK_DISABLE_COOPMAT") != nullptr);
    const bool disable_coopmat2    = (std::getenv("GGML_VK_DISABLE_COOPMAT2") != nullptr);
    const bool disable_cmm1        = (std::getenv("GGML_VK_DISABLE_COOPMAT_MAINTENANCE1") != nullptr);
    const bool disable_dv          = (std::getenv("GGML_VK_DISABLE_COOPMAT2_DECODE_VECTOR") != nullptr);
    const bool disable_bf16        = (std::getenv("GGML_VK_DISABLE_BFLOAT16") != nullptr);
    const bool disable_idp         = (std::getenv("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT") != nullptr);
    const bool disable_clock       = (std::getenv("GGML_VK_DISABLE_SHADER_CLOCK") != nullptr) ||
                                     env_truthy("VKOPS_DISABLE_SHADER_CLOCK");
    const bool disable_dot2        = (std::getenv("GGML_VK_DISABLE_DOT2") != nullptr);
    const bool enable_mem_prio     = (std::getenv("GGML_VK_ENABLE_MEMORY_PRIORITY") != nullptr);
    const bool disable_f16         = (std::getenv("GGML_VK_DISABLE_F16") != nullptr);

    const bool adv_coopmat         = !disable_coopmat && adv(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool adv_coopmat2        = !disable_coopmat2 && adv("VK_NV_cooperative_matrix2");
    const bool adv_cmm1            = adv_coopmat && !disable_cmm1 && adv("VK_EXT_cooperative_matrix_maintenance1");
    const bool adv_cm_dv           = adv_coopmat2 && !disable_dv && adv("VK_NV_cooperative_matrix_decode_vector");
    const bool adv_bf16            = !disable_bf16 && adv(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    const bool adv_fp8             = adv("VK_EXT_shader_float8");
    const bool adv_ocp             = adv_fp8 && adv("VK_EXT_shader_ocp_microscaling_types");
    const bool adv_idx64           = adv("VK_EXT_shader_64bit_indexing");
    const bool adv_wgml            = adv("VK_KHR_workgroup_memory_explicit_layout");
    const bool adv_clock           = !disable_clock && adv("VK_KHR_shader_clock");
    const bool adv_pep             = adv("VK_KHR_pipeline_executable_properties");
    const bool adv_dot2            = !disable_dot2 && adv("VK_VALVE_shader_mixed_float_dot_product");
    const bool adv_mem_prio        = enable_mem_prio && adv("VK_EXT_memory_priority");
    const bool adv_fault           = adv("VK_EXT_device_fault");
    const bool adv_mem_budget      = adv(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool adv_ext_mem_host    = adv("VK_EXT_external_memory_host");
    const bool adv_ext_sem_fd      = adv("VK_KHR_external_semaphore_fd");
    const bool adv_int_sync        = adv(VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME);
    const bool disable_atomic_flt  = env_truthy("VKOPS_DISABLE_ATOMIC_FLOAT");
    const bool adv_atomic_float    = !disable_atomic_flt && adv("VK_EXT_shader_atomic_float");
    const bool adv_atomic_float2   = !disable_atomic_flt && adv_atomic_float && adv("VK_EXT_shader_atomic_float2");
    const bool adv_max_reconv      = !env_truthy("VKOPS_DISABLE_MAXIMAL_RECONVERGENCE") &&
                                     adv("VK_KHR_shader_maximal_reconvergence");
    const bool adv_quad_control    = !env_truthy("VKOPS_DISABLE_QUAD_CONTROL") &&
                                     adv_max_reconv && adv("VK_KHR_shader_quad_control");
    const bool adv_compute_derivs  = !env_truthy("VKOPS_DISABLE_COMPUTE_DERIVATIVES") &&
                                     adv("VK_KHR_compute_shader_derivatives");

    VkBaseOutStructure* ft = reinterpret_cast<VkBaseOutStructure*>(&feats2);
    chain_struct(ft, &vk11_feats);
    chain_struct(ft, &vk12_feats);
    if (use_vk13) {
        chain_struct(ft, &vk13_feats);
    } else {
        if (adv_maint4) chain_struct(ft, &maint4_feats);
        if (adv_sg_ctrl) chain_struct(ft, &sg_feats);
        if (adv_idp) chain_struct(ft, &idp_feats);
    }
#if defined(VK_VERSION_1_4)
    if (use_vk14) {
        chain_struct(ft, &vk14_feats);
    }
#endif
#ifdef VK_EXT_pipeline_robustness
    if (adv_pipe_robust) chain_struct(ft, &pr_feats);
#endif
#ifdef VK_KHR_maintenance5
    if (adv_maint5) chain_struct(ft, &m5_feats);
#endif
#ifdef VK_KHR_maintenance6
    if (adv_maint6) chain_struct(ft, &m6_feats);
#endif
#ifdef VK_KHR_global_priority
    if (adv_gp) chain_struct(ft, &gpq_feats);
#endif
    if (adv_coopmat) chain_struct(ft, &cm_feats);
    if (adv_bf16) chain_struct(ft, &bf16_feats);
#ifdef VK_NV_cooperative_matrix2
    if (adv_coopmat2) chain_struct(ft, &cm2_feats);
#endif
#ifdef VK_EXT_cooperative_matrix_maintenance1
    if (adv_cmm1) chain_struct(ft, &cmm1_feats);
#endif
#ifdef VK_NV_cooperative_matrix_decode_vector
    if (adv_cm_dv) chain_struct(ft, &cm_dv_feats);
#endif
#ifdef VK_EXT_shader_float8
    if (adv_fp8) chain_struct(ft, &fp8_feats);
#endif
#ifdef VK_EXT_shader_ocp_microscaling_types
    if (adv_ocp) chain_struct(ft, &ocp_feats);
#endif
#ifdef VK_EXT_shader_64bit_indexing
    if (adv_idx64) chain_struct(ft, &idx64_feats);
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    if (adv_wgml) chain_struct(ft, &wgml_feats);
#endif
#ifdef VK_KHR_shader_clock
    if (adv_clock) chain_struct(ft, &clock_feats);
#endif
#ifdef VK_KHR_pipeline_executable_properties
    if (adv_pep) chain_struct(ft, &pep_feats);
#endif
#ifdef VK_VALVE_shader_mixed_float_dot_product
    if (adv_dot2) chain_struct(ft, &dot2_feats);
#endif
#ifdef VK_EXT_memory_priority
    if (adv_mem_prio) chain_struct(ft, &mp_feats);
#endif
#ifdef VK_EXT_device_fault
    if (adv_fault) chain_struct(ft, &fault_feats);
#endif
#ifdef VK_EXT_shader_atomic_float
    if (adv_atomic_float) chain_struct(ft, &af_feats);
#endif
#ifdef VK_EXT_shader_atomic_float2
    if (adv_atomic_float2) chain_struct(ft, &af2_feats);
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    if (adv_max_reconv) chain_struct(ft, &mr_feats);
#endif
#ifdef VK_KHR_shader_quad_control
    if (adv_quad_control) chain_struct(ft, &qc_feats);
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (adv_compute_derivs) chain_struct(ft, &csd_feats);
#endif
    if (adv_int_sync) chain_struct(ft, &int_sync_feats);

    if (pfn_gf2) pfn_gf2(phys_dev, &feats2);
    else vkGetPhysicalDeviceFeatures2(phys_dev, &feats2);

    if (!vk11_feats.storageBuffer16BitAccess) {
        err_out = "Vulkan device does not support storageBuffer16BitAccess";
        return -1;
    }

    // Avoid protected-queue / protected-pipeline requirements unless explicitly needed
    vk11_feats.protectedMemory = VK_FALSE;
#if defined(VK_VERSION_1_4)
    if (use_vk14) {
        vk14_feats.pipelineProtectedAccess = VK_FALSE;
    }
#endif

    // Build exact device extensions list for vkCreateDevice
    std::vector<const char*> dev_exts;
    if (adv_16bit_storage) dev_exts.push_back("VK_KHR_16bit_storage");
    if (adv_fp16_int8 && (vk12_feats.shaderFloat16 || vk12_feats.shaderInt8)) {
        dev_exts.push_back("VK_KHR_shader_float16_int8");
    }
    if (adv_maint4) dev_exts.push_back("VK_KHR_maintenance4");
    if (adv_sg_ctrl) dev_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    if (adv_idp) dev_exts.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    if (adv_push_desc) dev_exts.push_back("VK_KHR_push_descriptor");
    if (adv_pipe_robust) dev_exts.push_back("VK_EXT_pipeline_robustness");
    if (adv_maint5) dev_exts.push_back("VK_KHR_maintenance5");
    if (adv_maint6) dev_exts.push_back("VK_KHR_maintenance6");
    if (adv_gp) dev_exts.push_back("VK_KHR_global_priority");
    if (adv_coopmat && cm_feats.cooperativeMatrix) dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (adv_bf16) dev_exts.push_back(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    if (adv_coopmat2) dev_exts.push_back("VK_NV_cooperative_matrix2");
    if (adv_cmm1 && cm_feats.cooperativeMatrix) dev_exts.push_back("VK_EXT_cooperative_matrix_maintenance1");
    if (adv_cm_dv && adv_coopmat2) dev_exts.push_back("VK_NV_cooperative_matrix_decode_vector");
    if (adv_fp8) dev_exts.push_back("VK_EXT_shader_float8");
    if (adv_ocp) dev_exts.push_back("VK_EXT_shader_ocp_microscaling_types");
    if (adv_idx64) dev_exts.push_back("VK_EXT_shader_64bit_indexing");
    if (adv_wgml) dev_exts.push_back("VK_KHR_workgroup_memory_explicit_layout");
    if (adv_swapchain) dev_exts.push_back("VK_KHR_swapchain");
#ifdef VK_KHR_shader_clock
    if (adv_clock && (clock_feats.shaderSubgroupClock || clock_feats.shaderDeviceClock)) {
        dev_exts.push_back("VK_KHR_shader_clock");
    }
#endif
    if (adv_pep) dev_exts.push_back("VK_KHR_pipeline_executable_properties");
    if (adv_dot2) dev_exts.push_back("VK_VALVE_shader_mixed_float_dot_product");
    if (adv_mem_prio) dev_exts.push_back("VK_EXT_memory_priority");
    if (adv_fault) dev_exts.push_back("VK_EXT_device_fault");
    if (adv_mem_budget) dev_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (adv_ext_mem_host) dev_exts.push_back("VK_EXT_external_memory_host");
    if (adv_ext_sem_fd) dev_exts.push_back("VK_KHR_external_semaphore_fd");
    if (adv_int_sync && int_sync_feats.internallySynchronizedQueues) {
        dev_exts.push_back(VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME);
    }
    if (adv_atomic_float) dev_exts.push_back("VK_EXT_shader_atomic_float");
    if (adv_atomic_float2) dev_exts.push_back("VK_EXT_shader_atomic_float2");
#ifdef VK_KHR_shader_maximal_reconvergence
    if (adv_max_reconv && mr_feats.shaderMaximalReconvergence) {
        dev_exts.push_back("VK_KHR_shader_maximal_reconvergence");
    }
#endif
#ifdef VK_KHR_shader_quad_control
    if (adv_quad_control &&
        has_ext_str(dev_exts, "VK_KHR_shader_maximal_reconvergence") &&
        qc_feats.shaderQuadControl &&
        (vk12_feats.vulkanMemoryModel == VK_TRUE) &&
        (vk11_props.subgroupQuadOperationsInAllStages == VK_TRUE)) {
        dev_exts.push_back("VK_KHR_shader_quad_control");
    }
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (adv_compute_derivs &&
        (csd_feats.computeDerivativeGroupQuads || csd_feats.computeDerivativeGroupLinear)) {
        dev_exts.push_back("VK_KHR_compute_shader_derivatives");
    }
#endif

    const bool int_sync_enabled = has_ext_str(dev_exts, VK_KHR_INTERNALLY_SYNCHRONIZED_QUEUES_EXTENSION_NAME);

    // Rebuild feats2.pNext strictly from core version structs + extensions actually in dev_exts
    ft = reinterpret_cast<VkBaseOutStructure*>(&feats2);
    ft->pNext = nullptr;
    chain_struct(ft, &vk11_feats);
    chain_struct(ft, &vk12_feats);
    if (use_vk13) {
        chain_struct(ft, &vk13_feats);
    } else {
        if (has_ext_str(dev_exts, "VK_KHR_maintenance4")) chain_struct(ft, &maint4_feats);
        if (has_ext_str(dev_exts, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME)) chain_struct(ft, &sg_feats);
        if (has_ext_str(dev_exts, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) chain_struct(ft, &idp_feats);
    }
#if defined(VK_VERSION_1_4)
    if (use_vk14) {
        chain_struct(ft, &vk14_feats);
    }
#endif
#ifdef VK_EXT_pipeline_robustness
    if (has_ext_str(dev_exts, "VK_EXT_pipeline_robustness")) chain_struct(ft, &pr_feats);
#endif
#ifdef VK_KHR_maintenance5
    if (has_ext_str(dev_exts, "VK_KHR_maintenance5")) chain_struct(ft, &m5_feats);
#endif
#ifdef VK_KHR_maintenance6
    if (has_ext_str(dev_exts, "VK_KHR_maintenance6")) chain_struct(ft, &m6_feats);
#endif
#ifdef VK_KHR_global_priority
    if (has_ext_str(dev_exts, "VK_KHR_global_priority") && gpq_feats.globalPriorityQuery) chain_struct(ft, &gpq_feats);
#endif
    if (has_ext_str(dev_exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) chain_struct(ft, &cm_feats);
    if (has_ext_str(dev_exts, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) chain_struct(ft, &bf16_feats);
#ifdef VK_NV_cooperative_matrix2
    if (has_ext_str(dev_exts, "VK_NV_cooperative_matrix2")) chain_struct(ft, &cm2_feats);
#endif
#ifdef VK_EXT_cooperative_matrix_maintenance1
    if (has_ext_str(dev_exts, "VK_EXT_cooperative_matrix_maintenance1")) chain_struct(ft, &cmm1_feats);
#endif
#ifdef VK_NV_cooperative_matrix_decode_vector
    if (has_ext_str(dev_exts, "VK_NV_cooperative_matrix_decode_vector")) chain_struct(ft, &cm_dv_feats);
#endif
#ifdef VK_EXT_shader_float8
    if (has_ext_str(dev_exts, "VK_EXT_shader_float8")) chain_struct(ft, &fp8_feats);
#endif
#ifdef VK_EXT_shader_ocp_microscaling_types
    if (has_ext_str(dev_exts, "VK_EXT_shader_ocp_microscaling_types")) chain_struct(ft, &ocp_feats);
#endif
#ifdef VK_EXT_shader_64bit_indexing
    if (has_ext_str(dev_exts, "VK_EXT_shader_64bit_indexing")) chain_struct(ft, &idx64_feats);
#endif
#ifdef VK_KHR_workgroup_memory_explicit_layout
    if (has_ext_str(dev_exts, "VK_KHR_workgroup_memory_explicit_layout")) chain_struct(ft, &wgml_feats);
#endif
#ifdef VK_KHR_shader_clock
    if (has_ext_str(dev_exts, "VK_KHR_shader_clock")) chain_struct(ft, &clock_feats);
#endif
#ifdef VK_KHR_pipeline_executable_properties
    if (has_ext_str(dev_exts, "VK_KHR_pipeline_executable_properties")) chain_struct(ft, &pep_feats);
#endif
#ifdef VK_VALVE_shader_mixed_float_dot_product
    if (has_ext_str(dev_exts, "VK_VALVE_shader_mixed_float_dot_product")) chain_struct(ft, &dot2_feats);
#endif
#ifdef VK_EXT_memory_priority
    if (has_ext_str(dev_exts, "VK_EXT_memory_priority")) chain_struct(ft, &mp_feats);
#endif
#ifdef VK_EXT_device_fault
    if (has_ext_str(dev_exts, "VK_EXT_device_fault")) chain_struct(ft, &fault_feats);
#endif
#ifdef VK_EXT_shader_atomic_float
    if (has_ext_str(dev_exts, "VK_EXT_shader_atomic_float")) chain_struct(ft, &af_feats);
#endif
#ifdef VK_EXT_shader_atomic_float2
    if (has_ext_str(dev_exts, "VK_EXT_shader_atomic_float2")) chain_struct(ft, &af2_feats);
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    if (has_ext_str(dev_exts, "VK_KHR_shader_maximal_reconvergence")) chain_struct(ft, &mr_feats);
#endif
#ifdef VK_KHR_shader_quad_control
    if (has_ext_str(dev_exts, "VK_KHR_shader_quad_control")) chain_struct(ft, &qc_feats);
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (has_ext_str(dev_exts, "VK_KHR_compute_shader_derivatives")) chain_struct(ft, &csd_feats);
#endif
    if (int_sync_enabled) chain_struct(ft, &int_sync_feats);

    const VkDeviceQueueCreateFlags q_flags =
        int_sync_enabled ? VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR : 0;

    bool has_gp = use_vk14 || has_ext_str(dev_exts, "VK_KHR_global_priority");
    if (env_truthy("VKOPS_DISABLE_GLOBAL_PRIORITY")) {
        has_gp = false;
    }
    bool has_gpq = false;
#if defined(VK_VERSION_1_4)
    if (use_vk14) {
        has_gpq = (vk14_feats.globalPriorityQuery == VK_TRUE);
    }
#endif
#ifdef VK_KHR_global_priority
    if (!use_vk14 && has_ext_str(dev_exts, "VK_KHR_global_priority")) {
        has_gpq = (gpq_feats.globalPriorityQuery == VK_TRUE);
    }
#endif

    int32_t supported_prio_mask = 0x2; // MEDIUM
#if defined(VK_VERSION_1_4) || defined(VK_KHR_global_priority)
    if (has_gp && has_gpq && qf_cnt > 0 && compute_qf < qf_cnt) {
        auto pfn_qfp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties2>(
            vkGetInstanceProcAddr(g_inst.instance, "vkGetPhysicalDeviceQueueFamilyProperties2"));
        if (pfn_qfp2) {
#if defined(VK_VERSION_1_4)
            using VknQueueGlobalPrioProps = VkQueueFamilyGlobalPriorityProperties;
            constexpr VkStructureType kQGPType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES;
#else
            using VknQueueGlobalPrioProps = VkQueueFamilyGlobalPriorityPropertiesKHR;
            constexpr VkStructureType kQGPType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR;
#endif
            std::vector<VkQueueFamilyProperties2> qfp2(qf_cnt);
            std::vector<VknQueueGlobalPrioProps> gpp(qf_cnt);
            for (uint32_t i = 0; i < qf_cnt; ++i) {
                qfp2[i] = {};
                qfp2[i].sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
                gpp[i] = {};
                gpp[i].sType = kQGPType;
                qfp2[i].pNext = &gpp[i];
            }
            uint32_t qcnt2 = qf_cnt;
            pfn_qfp2(phys_dev, &qcnt2, qfp2.data());
            if (compute_qf < qcnt2 && gpp[compute_qf].priorityCount > 0) {
                int32_t mask = 0;
                uint32_t n_p = std::min<uint32_t>(gpp[compute_qf].priorityCount, VK_MAX_GLOBAL_PRIORITY_SIZE);
                for (uint32_t i = 0; i < n_p; ++i) {
                    mask |= prio_to_mask_bit(static_cast<int32_t>(gpp[compute_qf].priorities[i]));
                }
                if (mask != 0) {
                    supported_prio_mask = mask;
                }
            }
        }
    }
#endif

    const int32_t req_prio = parse_queue_global_priority(vkn_getenv("VKOPS_QUEUE_PRIORITY"));
    int32_t applied_prio = 256;
    bool gp_applied = false;
#if defined(VK_VERSION_1_4) || defined(VK_KHR_global_priority)
#if defined(VK_VERSION_1_4)
    VkDeviceQueueGlobalPriorityCreateInfo gp_ci{};
    gp_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO;
#else
    VkDeviceQueueGlobalPriorityCreateInfoKHR gp_ci{};
    gp_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
#endif
    if (has_gp && req_prio != 0) {
        applied_prio = clamp_prio_to_mask(req_prio, supported_prio_mask);
        gp_ci.globalPriority = static_cast<VkQueueGlobalPriority>(applied_prio);
        gp_applied = true;
    }
#endif

    const float priorities[2] = { 1.0f, 1.0f };
    std::vector<VkDeviceQueueCreateInfo> q_cis;
    if (compute_qf != transfer_qf) {
        VkDeviceQueueCreateInfo cq{};
        cq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        cq.flags = q_flags;
        cq.queueFamilyIndex = compute_qf;
        cq.queueCount = 1;
        cq.pQueuePriorities = &priorities[0];
        q_cis.push_back(cq);

        VkDeviceQueueCreateInfo tq{};
        tq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        tq.flags = q_flags;
        tq.queueFamilyIndex = transfer_qf;
        tq.queueCount = 1;
        tq.pQueuePriorities = &priorities[1];
        q_cis.push_back(tq);
    } else if (!single_queue) {
        VkDeviceQueueCreateInfo cq{};
        cq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        cq.flags = q_flags;
        cq.queueFamilyIndex = compute_qf;
        cq.queueCount = 2;
        cq.pQueuePriorities = priorities;
        q_cis.push_back(cq);
    } else {
        VkDeviceQueueCreateInfo cq{};
        cq.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        cq.flags = q_flags;
        cq.queueFamilyIndex = compute_qf;
        cq.queueCount = 1;
        cq.pQueuePriorities = &priorities[0];
        q_cis.push_back(cq);
    }
#if defined(VK_VERSION_1_4) || defined(VK_KHR_global_priority)
    if (gp_applied && !q_cis.empty()) {
        q_cis[0].pNext = &gp_ci;
    }
#endif

    VkDeviceCreateInfo dci{};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &feats2;
    dci.queueCreateInfoCount    = static_cast<uint32_t>(q_cis.size());
    dci.pQueueCreateInfos       = q_cis.data();
    dci.enabledExtensionCount   = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    VkDevice dev = VK_NULL_HANDLE;
    VkResult rc = vkCreateDevice(phys_dev, &dci, nullptr, &dev);
#if defined(VK_VERSION_1_4)
    const bool not_permitted = (rc == VK_ERROR_NOT_PERMITTED);
#elif defined(VK_KHR_global_priority)
    const bool not_permitted = (rc == VK_ERROR_NOT_PERMITTED_KHR);
#else
    const bool not_permitted = false;
#endif
#if defined(VK_VERSION_1_4) || defined(VK_KHR_global_priority)
    if (not_permitted && gp_applied && (applied_prio == 512 || applied_prio == 1024)) {
        applied_prio = 256;
        gp_ci.globalPriority = static_cast<VkQueueGlobalPriority>(applied_prio);
        dev = VK_NULL_HANDLE;
        rc = vkCreateDevice(phys_dev, &dci, nullptr, &dev);
    }
#endif
    if (rc != VK_SUCCESS || dev == VK_NULL_HANDLE) {
        err_out = "vkCreateDevice failed (VkResult=" + std::to_string(static_cast<int>(rc)) + ")";
        return -1;
    }

    // Populate per-device function dispatch table
    VknDeviceDispatch disp{};
    disp.getDeviceQueue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(vkGetDeviceProcAddr(dev, "vkGetDeviceQueue2"));
    disp.deviceWaitIdle  = reinterpret_cast<PFN_vkDeviceWaitIdle>(vkGetDeviceProcAddr(dev, "vkDeviceWaitIdle"));
    disp.queueSubmit     = reinterpret_cast<PFN_vkQueueSubmit>(vkGetDeviceProcAddr(dev, "vkQueueSubmit"));
    disp.waitSemaphores  = reinterpret_cast<PFN_vkWaitSemaphores>(vkGetDeviceProcAddr(dev, "vkWaitSemaphores"));
    if (!disp.waitSemaphores) {
        disp.waitSemaphores = reinterpret_cast<PFN_vkWaitSemaphores>(vkGetDeviceProcAddr(dev, "vkWaitSemaphoresKHR"));
    }
    disp.getSemaphoreCounterValue = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(vkGetDeviceProcAddr(dev, "vkGetSemaphoreCounterValue"));
    if (!disp.getSemaphoreCounterValue) {
        disp.getSemaphoreCounterValue = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(vkGetDeviceProcAddr(dev, "vkGetSemaphoreCounterValueKHR"));
    }
    disp.signalSemaphore = reinterpret_cast<PFN_vkSignalSemaphore>(vkGetDeviceProcAddr(dev, "vkSignalSemaphore"));
    if (!disp.signalSemaphore) {
        disp.signalSemaphore = reinterpret_cast<PFN_vkSignalSemaphore>(vkGetDeviceProcAddr(dev, "vkSignalSemaphoreKHR"));
    }
    disp.getBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(vkGetDeviceProcAddr(dev, "vkGetBufferDeviceAddress"));
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    disp.queueSubmit2        = reinterpret_cast<PFN_vkQueueSubmit2>(vkGetDeviceProcAddr(dev, "vkQueueSubmit2"));
    if (!disp.queueSubmit2) {
        disp.queueSubmit2 = reinterpret_cast<PFN_vkQueueSubmit2>(vkGetDeviceProcAddr(dev, "vkQueueSubmit2KHR"));
    }
    disp.cmdPipelineBarrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(vkGetDeviceProcAddr(dev, "vkCmdPipelineBarrier2"));
    if (!disp.cmdPipelineBarrier2) {
        disp.cmdPipelineBarrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(vkGetDeviceProcAddr(dev, "vkCmdPipelineBarrier2KHR"));
    }
#endif
#if defined(VK_VERSION_1_4) || defined(VK_KHR_push_descriptor)
    disp.cmdPushDescriptorSet = reinterpret_cast<PFN_vkCmdPushDescriptorSet>(vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSet"));
    if (!disp.cmdPushDescriptorSet) {
        disp.cmdPushDescriptorSet = reinterpret_cast<PFN_vkCmdPushDescriptorSet>(vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR"));
    }
#endif
#if defined(VK_VERSION_1_4) || defined(VK_KHR_maintenance6)
    disp.cmdPushDescriptorSet2 = reinterpret_cast<PFN_vkCmdPushDescriptorSet2>(vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSet2"));
    if (!disp.cmdPushDescriptorSet2) {
        disp.cmdPushDescriptorSet2 = reinterpret_cast<PFN_vkCmdPushDescriptorSet2>(vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSet2KHR"));
    }
#endif
#if defined(VK_VERSION_1_4)
    disp.copyMemoryToImage = reinterpret_cast<PFN_vkCopyMemoryToImage>(vkGetDeviceProcAddr(dev, "vkCopyMemoryToImage"));
    if (!disp.copyMemoryToImage) {
        disp.copyMemoryToImage = reinterpret_cast<PFN_vkCopyMemoryToImage>(vkGetDeviceProcAddr(dev, "vkCopyMemoryToImageEXT"));
    }
    disp.copyImageToMemory = reinterpret_cast<PFN_vkCopyImageToMemory>(vkGetDeviceProcAddr(dev, "vkCopyImageToMemory"));
    if (!disp.copyImageToMemory) {
        disp.copyImageToMemory = reinterpret_cast<PFN_vkCopyImageToMemory>(vkGetDeviceProcAddr(dev, "vkCopyImageToMemoryEXT"));
    }
    disp.transitionImageLayout = reinterpret_cast<PFN_vkTransitionImageLayout>(vkGetDeviceProcAddr(dev, "vkTransitionImageLayout"));
    if (!disp.transitionImageLayout) {
        disp.transitionImageLayout = reinterpret_cast<PFN_vkTransitionImageLayout>(vkGetDeviceProcAddr(dev, "vkTransitionImageLayoutEXT"));
    }
#elif defined(VK_EXT_host_image_copy)
    disp.copyMemoryToImage     = reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(vkGetDeviceProcAddr(dev, "vkCopyMemoryToImageEXT"));
    disp.copyImageToMemory     = reinterpret_cast<PFN_vkCopyImageToMemoryEXT>(vkGetDeviceProcAddr(dev, "vkCopyImageToMemoryEXT"));
    disp.transitionImageLayout = reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(vkGetDeviceProcAddr(dev, "vkTransitionImageLayoutEXT"));
#endif

    VkQueue compute_q = VK_NULL_HANDLE;
    VkQueue transfer_q = VK_NULL_HANDLE;
    VkDeviceQueueInfo2 q_info{};
    q_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
    q_info.flags = q_flags;
    q_info.queueFamilyIndex = compute_qf;
    q_info.queueIndex = compute_qi;
    if (disp.getDeviceQueue2) {
        disp.getDeviceQueue2(dev, &q_info, &compute_q);
    } else {
        vkGetDeviceQueue2(dev, &q_info, &compute_q);
    }
    if (!single_queue) {
        q_info.queueFamilyIndex = transfer_qf;
        q_info.queueIndex = transfer_qi;
        if (disp.getDeviceQueue2) disp.getDeviceQueue2(dev, &q_info, &transfer_q);
        else vkGetDeviceQueue2(dev, &q_info, &transfer_q);
    } else {
        transfer_q = compute_q;
    }

    // Build extension list visible to ggml-vulkan (includes promoted 1.3/1.4 core names if active)
    std::vector<const char*> ggml_exts = dev_exts;
    auto push_ggml_ext = [&](const char* name) {
        if (!has_ext_str(ggml_exts, name) && adv(name)) {
            ggml_exts.push_back(name);
        }
    };
    if (use_vk13) {
        if (vk13_feats.maintenance4) push_ggml_ext("VK_KHR_maintenance4");
        if (vk13_feats.subgroupSizeControl) push_ggml_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        if (vk13_feats.shaderIntegerDotProduct && !disable_idp) push_ggml_ext(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    }
#if defined(VK_VERSION_1_4)
    if (use_vk14) {
        if (vk14_feats.pipelineRobustness) push_ggml_ext("VK_EXT_pipeline_robustness");
    }
#endif

    // Record memory profile & enabled extensions
    VknMemoryProfile mem{};
    mem.uma                         = entry.uma;
    mem.rebar                       = entry.rebar;
    mem.buffer_device_address       = (vk12_feats.bufferDeviceAddress == VK_TRUE);
    mem.prefer_host_memory          = (std::getenv("GGML_VK_PREFER_HOST_MEMORY") != nullptr);
    mem.disable_host_visible_vidmem = (std::getenv("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM") != nullptr);
    mem.allow_sysmem_fallback       = (std::getenv("GGML_VK_ALLOW_SYSMEM_FALLBACK") != nullptr);
    mem.has_memory_budget           = adv_mem_budget;
    if (const char* force_max = std::getenv("GGML_VK_FORCE_MAX_BUFFER_SIZE")) {
        mem.max_buffer_size = std::strtoull(force_max, nullptr, 10);
    } else if (use_vk13) {
        mem.max_buffer_size = vk13_props.maxBufferSize;
    } else if (adv("VK_KHR_maintenance4")) {
        mem.max_buffer_size = maint4_props.maxBufferSize;
    } else {
        mem.max_buffer_size = props3.maxMemoryAllocationSize;
    }

    VknEnabledExtensions en{};
    en.vk_13                          = use_vk13;
    en.vk_14                          = use_vk14;
    en.khr_16bit_storage              = has_ext_str(dev_exts, "VK_KHR_16bit_storage");
    en.khr_shader_float16_int8        = has_ext_str(dev_exts, "VK_KHR_shader_float16_int8");
    en.khr_maintenance4               = (use_vk13 && vk13_feats.maintenance4) || has_ext_str(dev_exts, "VK_KHR_maintenance4");
    en.ext_subgroup_size_control      = (use_vk13 && vk13_feats.subgroupSizeControl) || has_ext_str(dev_exts, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    en.compute_full_subgroups         = (use_vk13 && vk13_feats.computeFullSubgroups) ||
                                        (has_ext_str(dev_exts, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) && sg_feats.computeFullSubgroups);
    en.khr_timeline_semaphore         = (vk12_feats.timelineSemaphore == VK_TRUE);
    en.khr_shader_integer_dot_product = (use_vk13 && vk13_feats.shaderIntegerDotProduct) || has_ext_str(dev_exts, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    en.khr_synchronization2           = (use_vk13 && vk13_feats.synchronization2);
#if defined(VK_VERSION_1_4)
    en.khr_maintenance5               = (use_vk14 && vk14_feats.maintenance5) || has_ext_str(dev_exts, "VK_KHR_maintenance5");
    en.khr_maintenance6               = (use_vk14 && vk14_feats.maintenance6) || has_ext_str(dev_exts, "VK_KHR_maintenance6");
    en.khr_push_descriptor            = (use_vk14 && vk14_feats.pushDescriptor) || has_ext_str(dev_exts, "VK_KHR_push_descriptor");
    en.khr_shader_subgroup_rotate     = (use_vk14 && vk14_feats.shaderSubgroupRotate);
    en.khr_shader_subgroup_rotate_clustered = (use_vk14 && vk14_feats.shaderSubgroupRotateClustered);
    en.khr_shader_float_controls2     = (use_vk14 && vk14_feats.shaderFloatControls2);
    en.khr_shader_expect_assume       = (use_vk14 && vk14_feats.shaderExpectAssume);
    en.ext_host_image_copy            = (use_vk14 && vk14_feats.hostImageCopy);
    en.ext_pipeline_robustness        = (use_vk14 && vk14_feats.pipelineRobustness) || has_ext_str(dev_exts, "VK_EXT_pipeline_robustness");
#else
    en.khr_maintenance5               = has_ext_str(dev_exts, "VK_KHR_maintenance5");
    en.khr_maintenance6               = has_ext_str(dev_exts, "VK_KHR_maintenance6");
    en.khr_push_descriptor            = has_ext_str(dev_exts, "VK_KHR_push_descriptor");
    en.ext_pipeline_robustness        = has_ext_str(dev_exts, "VK_EXT_pipeline_robustness");
#endif
    en.robust_buffer_access           = (feats2.features.robustBufferAccess == VK_TRUE);
    en.khr_global_priority            = has_gp;
    en.khr_cooperative_matrix         = has_ext_str(dev_exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    en.nv_cooperative_matrix2         = has_ext_str(dev_exts, "VK_NV_cooperative_matrix2");
    en.ext_cooperative_matrix_maint1  = has_ext_str(dev_exts, "VK_EXT_cooperative_matrix_maintenance1");
    en.nv_coopmat_decode_vector       = has_ext_str(dev_exts, "VK_NV_cooperative_matrix_decode_vector");
    en.khr_shader_bfloat16            = has_ext_str(dev_exts, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
    en.ext_shader_float8              = has_ext_str(dev_exts, "VK_EXT_shader_float8");
    en.ext_shader_ocp_microscaling    = has_ext_str(dev_exts, "VK_EXT_shader_ocp_microscaling_types");
    en.ext_shader_64bit_indexing      = has_ext_str(dev_exts, "VK_EXT_shader_64bit_indexing");
    en.khr_workgroup_memory_explicit  = has_ext_str(dev_exts, "VK_KHR_workgroup_memory_explicit_layout");
    en.valve_mixed_float_dot_product  = has_ext_str(dev_exts, "VK_VALVE_shader_mixed_float_dot_product");
    en.khr_shader_clock               = has_ext_str(dev_exts, "VK_KHR_shader_clock");
    en.khr_pipeline_executable_props  = has_ext_str(dev_exts, "VK_KHR_pipeline_executable_properties");
    en.khr_internally_sync_queues     = int_sync_enabled;
    en.ext_memory_budget              = adv_mem_budget;
    en.ext_memory_priority            = has_ext_str(dev_exts, "VK_EXT_memory_priority");
    en.ext_external_memory_host       = has_ext_str(dev_exts, "VK_EXT_external_memory_host");
    en.khr_external_semaphore_fd      = has_ext_str(dev_exts, "VK_KHR_external_semaphore_fd");
    en.ext_device_fault               = has_ext_str(dev_exts, "VK_EXT_device_fault");
    en.ext_shader_atomic_float        = has_ext_str(dev_exts, "VK_EXT_shader_atomic_float");
    en.ext_shader_atomic_float2       = has_ext_str(dev_exts, "VK_EXT_shader_atomic_float2");
    en.khr_shader_maximal_reconvergence = has_ext_str(dev_exts, "VK_KHR_shader_maximal_reconvergence");
    en.khr_shader_quad_control        = has_ext_str(dev_exts, "VK_KHR_shader_quad_control");
    en.khr_compute_shader_derivatives = has_ext_str(dev_exts, "VK_KHR_compute_shader_derivatives");

    en.shader_float64                 = (feats2.features.shaderFloat64 == VK_TRUE);
    en.shader_int64                   = (feats2.features.shaderInt64 == VK_TRUE);
    en.shader_float16                 = (vk12_feats.shaderFloat16 == VK_TRUE);
    en.shader_int8                    = (vk12_feats.shaderInt8 == VK_TRUE);
    en.storage_buffer_8bit_access     = (vk12_feats.storageBuffer8BitAccess == VK_TRUE);
    en.shader_buffer_int64_atomics    = (vk12_feats.shaderBufferInt64Atomics == VK_TRUE);
    en.shader_shared_int64_atomics    = (vk12_feats.shaderSharedInt64Atomics == VK_TRUE);
#ifdef VK_EXT_shader_atomic_float
    if (en.ext_shader_atomic_float) {
        en.atomic_float32_add        = (af_feats.shaderBufferFloat32AtomicAdd == VK_TRUE);
        en.atomic_shared_float32_add = (af_feats.shaderSharedFloat32AtomicAdd == VK_TRUE);
        en.atomic_float64_add        = en.shader_float64 && (af_feats.shaderBufferFloat64AtomicAdd == VK_TRUE);
    }
#endif
#ifdef VK_EXT_shader_atomic_float2
    if (en.ext_shader_atomic_float2) {
        en.atomic_float16_add           = en.shader_float16 && (af2_feats.shaderBufferFloat16AtomicAdd == VK_TRUE);
        en.atomic_float32_minmax        = (af2_feats.shaderBufferFloat32AtomicMinMax == VK_TRUE);
        en.atomic_shared_float32_minmax = (af2_feats.shaderSharedFloat32AtomicMinMax == VK_TRUE);
        en.atomic_float64_minmax        = en.shader_float64 && (af2_feats.shaderBufferFloat64AtomicMinMax == VK_TRUE);
    }
#endif
#ifdef VK_KHR_shader_clock
    if (en.khr_shader_clock) {
        en.shader_subgroup_clock = (clock_feats.shaderSubgroupClock == VK_TRUE);
        en.shader_device_clock   = (clock_feats.shaderDeviceClock == VK_TRUE);
    }
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (en.khr_compute_shader_derivatives) {
        en.compute_derivative_group_quads  = (csd_feats.computeDerivativeGroupQuads == VK_TRUE);
        en.compute_derivative_group_linear = (csd_feats.computeDerivativeGroupLinear == VK_TRUE);
    }
#endif

    uint32_t min_sg = use_vk13 ? vk13_props.minSubgroupSize : (adv_sg_ctrl ? sg_props.minSubgroupSize : vk11_props.subgroupSize);
    uint32_t max_sg = use_vk13 ? vk13_props.maxSubgroupSize : (adv_sg_ctrl ? sg_props.maxSubgroupSize : vk11_props.subgroupSize);
    bool idp_signed = use_vk13 ? (vk13_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE)
                               : (adv_idp && idp_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);
    bool idp_mixed = use_vk13 ? (vk13_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated == VK_TRUE)
                              : (adv_idp && idp_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated == VK_TRUE);

    const bool accel_cm_hw = en.khr_cooperative_matrix && coopmat_driver_supported(
        entry.properties.vendorID,
        static_cast<uint32_t>(entry.properties.deviceType),
        static_cast<uint32_t>(entry.driver_props.driverID),
        min_sg, max_sg, idp_mixed, en.ext_shader_float8
    );

    g_dev.active                = true;
    g_dev.active_device_index   = dev_idx;
    g_dev.device_generation    += 1;
    g_dev.physical_device       = phys_dev;
    g_dev.device                = dev;
    g_dev.effective_api_version = eff_api;
    g_dev.enabled_exts          = en;
    g_dev.dispatch              = disp;
    g_dev.memory                = mem;
    g_dev.coopmat_enabled                  = accel_cm_hw ? 1 : 0;
    g_dev.dp4a_enabled                     = (en.khr_shader_integer_dot_product && !disable_idp && (idp_signed || idp_mixed)) ? 1 : 0;
    g_dev.global_priority_applied          = gp_applied;
    g_dev.compute_queue_global_priority    = applied_prio;
    g_dev.supported_global_priorities_mask = supported_prio_mask;

    g_dev.queues.compute_queue_family    = compute_qf;
    g_dev.queues.compute_queue_index     = compute_qi;
    g_dev.queues.compute_queue           = compute_q;
    g_dev.queues.transfer_queue_family   = transfer_qf;
    g_dev.queues.transfer_queue_index    = transfer_qi;
    g_dev.queues.transfer_queue          = transfer_q;
    g_dev.queues.single_queue            = single_queue;
    g_dev.queues.internally_synchronized = int_sync_enabled;

    const bool prefers_transfer = (entry.properties.vendorID == kVendorAMD) && !entry.uma && !allow_gfx;
    g_dev.queues.async_transfer_enabled = !single_queue && (prefers_transfer || std::getenv("GGML_VK_ASYNC_USE_TRANSFER_QUEUE") != nullptr);

    // Inject the VknContext-owned device & mutex into ggml-vulkan
    ggml_vk_external_device_desc ext_dev{};
    ext_dev.struct_size                   = sizeof(ext_dev);
    ext_dev.device_idx                    = static_cast<size_t>(dev_idx);
    ext_dev.effective_api_version         = eff_api;
    ext_dev.physical_device               = static_cast<void*>(phys_dev);
    ext_dev.device                        = static_cast<void*>(dev);
    ext_dev.compute_queue_family          = compute_qf;
    ext_dev.compute_queue_index           = compute_qi;
    ext_dev.compute_queue                 = static_cast<void*>(compute_q);
    ext_dev.transfer_queue_family         = transfer_qf;
    ext_dev.transfer_queue_index          = transfer_qi;
    ext_dev.transfer_queue                = static_cast<void*>(transfer_q);
    ext_dev.single_queue                  = single_queue ? 1 : 0;
    ext_dev.async_use_transfer_queue      = g_dev.queues.async_transfer_enabled ? 1 : 0;
    ext_dev.internally_synchronized_queues = int_sync_enabled ? 1 : 0;
    ext_dev.external_compute_submit_mutex = static_cast<void*>(&g_dev.queues.compute_submit_mutex);
    ext_dev.external_transfer_submit_mutex =
        (!single_queue && compute_qf != transfer_qf)
            ? static_cast<void*>(&g_dev.queues.transfer_submit_mutex)
            : static_cast<void*>(&g_dev.queues.compute_submit_mutex);
    ext_dev.enabled_extensions            = ggml_exts.empty() ? nullptr : ggml_exts.data();
    ext_dev.enabled_extension_count       = ggml_exts.size();
    ext_dev.enabled_features2_pnext       = &feats2;

    ggml_backend_t backend = ggml_backend_vk_init_external_device(&ext_dev);
    if (!backend) {
        ggml_backend_vk_release_device(static_cast<size_t>(dev_idx));
        vkDestroyDevice(dev, nullptr);
        g_dev.active = false;
        g_dev.physical_device = VK_NULL_HANDLE;
        g_dev.device = VK_NULL_HANDLE;
        g_dev.queues.compute_queue = VK_NULL_HANDLE;
        g_dev.queues.transfer_queue = VK_NULL_HANDLE;
        err_out = "ggml_backend_vk_init_external_device failed (disable_f16=" + std::to_string(disable_f16 ? 1 : 0) + ")";
        return -1;
    }

    *out_ggml_backend = backend;
    return 0;
}

void vkn_ctx_destroy_device(void) {
    if (g_dev.device != VK_NULL_HANDLE) {
        if (g_dev.dispatch.deviceWaitIdle) {
            g_dev.dispatch.deviceWaitIdle(g_dev.device);
        } else {
            vkDeviceWaitIdle(g_dev.device);
        }
        vkDestroyDevice(g_dev.device, nullptr);
    }
    uint64_t saved_gen = g_dev.device_generation;
    g_dev.active                = false;
    g_dev.active_device_index   = 0;
    g_dev.device_generation     = saved_gen;
    g_dev.physical_device       = VK_NULL_HANDLE;
    g_dev.device                = VK_NULL_HANDLE;
    g_dev.effective_api_version = VK_API_VERSION_1_2;
    g_dev.enabled_exts          = VknEnabledExtensions{};
    g_dev.dispatch              = VknDeviceDispatch{};
    g_dev.memory                = VknMemoryProfile{};
    g_dev.coopmat_enabled                  = 0;
    g_dev.dp4a_enabled                     = 0;
    g_dev.global_priority_applied          = false;
    g_dev.compute_queue_global_priority    = 256;
    g_dev.supported_global_priorities_mask = 0x2;
    g_dev.queues.compute_queue_family  = UINT32_MAX;
    g_dev.queues.compute_queue_index   = 0;
    g_dev.queues.compute_queue         = VK_NULL_HANDLE;
    g_dev.queues.transfer_queue_family = UINT32_MAX;
    g_dev.queues.transfer_queue_index  = 0;
    g_dev.queues.transfer_queue        = VK_NULL_HANDLE;
    g_dev.queues.single_queue          = true;
    g_dev.queues.async_transfer_enabled = false;
    g_dev.queues.internally_synchronized = false;
}

VkInstance vkn_ctx_instance(void) { return g_inst.instance; }
VkPhysicalDevice vkn_ctx_physical_device(void) { return g_dev.physical_device; }
VkDevice vkn_ctx_device(void) { return g_dev.device; }
uint32_t vkn_ctx_instance_api_version(void) { return g_inst.instance_api_version; }
uint32_t vkn_ctx_effective_api_version(void) { return g_dev.effective_api_version; }
uint32_t vkn_ctx_active_device_index(void) { return g_dev.active_device_index; }
uint64_t vkn_ctx_device_generation(void) { return g_dev.device_generation; }
uint32_t vkn_ctx_compute_queue_family(void) { return g_dev.queues.compute_queue_family; }
VkQueue vkn_ctx_compute_queue(void) { return g_dev.queues.compute_queue; }
uint32_t vkn_ctx_transfer_queue_family(void) { return g_dev.queues.transfer_queue_family; }
VkQueue vkn_ctx_transfer_queue(void) { return g_dev.queues.transfer_queue; }
bool vkn_ctx_has_dedicated_transfer_queue(void) {
    return g_dev.active &&
           !g_dev.queues.single_queue &&
           g_dev.queues.transfer_queue != VK_NULL_HANDLE &&
           g_dev.queues.transfer_queue != g_dev.queues.compute_queue;
}
int32_t vkn_ctx_compute_queue_global_priority(void) { return g_dev.compute_queue_global_priority; }
int32_t vkn_ctx_supported_global_priorities_mask(void) { return g_dev.supported_global_priorities_mask; }
bool vkn_ctx_global_priority_applied(void) { return g_dev.global_priority_applied; }
std::mutex* vkn_ctx_compute_submit_mutex(void) { return &g_dev.queues.compute_submit_mutex; }
const VknMemoryProfile* vkn_ctx_memory_profile(void) { return &g_dev.memory; }
const VknEnabledExtensions* vkn_ctx_enabled_extensions(void) { return &g_dev.enabled_exts; }
const VknDeviceDispatch* vkn_ctx_device_dispatch(void) { return &g_dev.dispatch; }
int vkn_ctx_coopmat_enabled(void) { return g_dev.coopmat_enabled; }
int vkn_ctx_dp4a_enabled(void) { return g_dev.dp4a_enabled; }

const char* vkn_ctx_device_name(uint32_t dev_idx) {
    if (dev_idx < g_inst.devices.size()) {
        return g_inst.devices[dev_idx].properties.deviceName;
    }
    return "uninitialized";
}

static VkPipelineStageFlags map_stage2_to_stage1(uint64_t s2) {
    if (s2 == 0) return VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkPipelineStageFlags out = 0;
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    if (s2 & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) out |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (s2 & (VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
              VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
              VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
        out |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    if (s2 & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) out |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (s2 & VK_PIPELINE_STAGE_2_HOST_BIT) out |= VK_PIPELINE_STAGE_HOST_BIT;
#endif
    return out ? out : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
}

static int submit_queue_sync2(
    VkQueue         q,
    std::mutex&     mtx,
    VkCommandBuffer cmd_buf,
    VkSemaphore     wait_sem,
    uint64_t        wait_value,
    uint64_t        wait_stage_mask,
    VkSemaphore     signal_sem,
    uint64_t        signal_value,
    uint64_t        signal_stage_mask,
    VkFence         fence,
    bool            allow_sync2
) {
    if (!g_dev.active || g_dev.device == VK_NULL_HANDLE || q == VK_NULL_HANDLE || !cmd_buf) {
        return -1;
    }

    std::lock_guard<std::mutex> q_guard(mtx);

#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    if (allow_sync2 && g_dev.enabled_exts.khr_synchronization2 && g_dev.dispatch.queueSubmit2) {
        VkCommandBufferSubmitInfo cmd_info{};
        cmd_info.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cmd_info.commandBuffer = cmd_buf;

        VkSemaphoreSubmitInfo wait_info{};
        if (wait_sem != VK_NULL_HANDLE) {
            wait_info.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            wait_info.semaphore = wait_sem;
            wait_info.value     = wait_value;
            wait_info.stageMask = wait_stage_mask
                ? static_cast<VkPipelineStageFlags2>(wait_stage_mask)
                : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        }

        VkSemaphoreSubmitInfo signal_info{};
        if (signal_sem != VK_NULL_HANDLE) {
            signal_info.sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
            signal_info.semaphore = signal_sem;
            signal_info.value     = signal_value;
            signal_info.stageMask = signal_stage_mask
                ? static_cast<VkPipelineStageFlags2>(signal_stage_mask)
                : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        }

        VkSubmitInfo2 si2{};
        si2.sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si2.waitSemaphoreInfoCount   = (wait_sem != VK_NULL_HANDLE) ? 1u : 0u;
        si2.pWaitSemaphoreInfos      = (wait_sem != VK_NULL_HANDLE) ? &wait_info : nullptr;
        si2.commandBufferInfoCount   = 1u;
        si2.pCommandBufferInfos      = &cmd_info;
        si2.signalSemaphoreInfoCount = (signal_sem != VK_NULL_HANDLE) ? 1u : 0u;
        si2.pSignalSemaphoreInfos    = (signal_sem != VK_NULL_HANDLE) ? &signal_info : nullptr;

        VkResult rc = g_dev.dispatch.queueSubmit2(q, 1, &si2, fence);
        return (rc == VK_SUCCESS) ? 0 : -1;
    }
#else
    (void)signal_stage_mask;
    (void)allow_sync2;
#endif

    VkPipelineStageFlags wait_stage = map_stage2_to_stage1(wait_stage_mask);
    VkTimelineSemaphoreSubmitInfo tsi{};
    tsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    tsi.waitSemaphoreValueCount   = (wait_sem != VK_NULL_HANDLE) ? 1u : 0u;
    tsi.pWaitSemaphoreValues      = (wait_sem != VK_NULL_HANDLE) ? &wait_value : nullptr;
    tsi.signalSemaphoreValueCount = (signal_sem != VK_NULL_HANDLE) ? 1u : 0u;
    tsi.pSignalSemaphoreValues    = (signal_sem != VK_NULL_HANDLE) ? &signal_value : nullptr;

    VkSubmitInfo si{};
    si.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext                = (wait_sem != VK_NULL_HANDLE || signal_sem != VK_NULL_HANDLE) ? &tsi : nullptr;
    si.waitSemaphoreCount   = (wait_sem != VK_NULL_HANDLE) ? 1u : 0u;
    si.pWaitSemaphores      = (wait_sem != VK_NULL_HANDLE) ? &wait_sem : nullptr;
    si.pWaitDstStageMask    = (wait_sem != VK_NULL_HANDLE) ? &wait_stage : nullptr;
    si.commandBufferCount   = 1u;
    si.pCommandBuffers      = &cmd_buf;
    si.signalSemaphoreCount = (signal_sem != VK_NULL_HANDLE) ? 1u : 0u;
    si.pSignalSemaphores    = (signal_sem != VK_NULL_HANDLE) ? &signal_sem : nullptr;

    PFN_vkQueueSubmit submit_fn = g_dev.dispatch.queueSubmit ? g_dev.dispatch.queueSubmit : &vkQueueSubmit;
    VkResult rc = submit_fn(q, 1, &si, fence);
    return (rc == VK_SUCCESS) ? 0 : -1;
}

int vkn_ctx_submit_compute(VkCommandBuffer cmd_buf, VkFence fence) {
    if (!g_dev.active || g_dev.device == VK_NULL_HANDLE || g_dev.queues.compute_queue == VK_NULL_HANDLE || !cmd_buf || !fence) {
        return -1;
    }
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cmd_buf;

    std::lock_guard<std::mutex> q_guard(g_dev.queues.compute_submit_mutex);
    PFN_vkQueueSubmit submit_fn = g_dev.dispatch.queueSubmit ? g_dev.dispatch.queueSubmit : &vkQueueSubmit;
    VkResult rc = submit_fn(g_dev.queues.compute_queue, 1, &si, fence);
    return (rc == VK_SUCCESS) ? 0 : -1;
}

int vkn_ctx_submit_compute_sync2(
    VkCommandBuffer cmd_buf,
    VkSemaphore     wait_sem,
    uint64_t        wait_value,
    uint64_t        wait_stage_mask,
    VkSemaphore     signal_sem,
    uint64_t        signal_value,
    uint64_t        signal_stage_mask,
    VkFence         fence,
    bool            allow_sync2
) {
    return submit_queue_sync2(
        g_dev.queues.compute_queue,
        g_dev.queues.compute_submit_mutex,
        cmd_buf,
        wait_sem,
        wait_value,
        wait_stage_mask,
        signal_sem,
        signal_value,
        signal_stage_mask,
        fence,
        allow_sync2
    );
}

int vkn_ctx_submit_transfer_sync2(
    VkCommandBuffer cmd_buf,
    VkSemaphore     wait_sem,
    uint64_t        wait_value,
    uint64_t        wait_stage_mask,
    VkSemaphore     signal_sem,
    uint64_t        signal_value,
    uint64_t        signal_stage_mask,
    VkFence         fence,
    bool            allow_sync2
) {
    std::mutex& mtx = (!g_dev.queues.single_queue &&
                       g_dev.queues.compute_queue_family != g_dev.queues.transfer_queue_family)
        ? g_dev.queues.transfer_submit_mutex
        : g_dev.queues.compute_submit_mutex;
    return submit_queue_sync2(
        g_dev.queues.transfer_queue,
        mtx,
        cmd_buf,
        wait_sem,
        wait_value,
        wait_stage_mask,
        signal_sem,
        signal_value,
        signal_stage_mask,
        fence,
        allow_sync2
    );
}

void vkn_ctx_device_wait_idle(void) {
    if (!g_dev.active || g_dev.device == VK_NULL_HANDLE) {
        return;
    }
    std::lock_guard<std::mutex> q_guard(g_dev.queues.compute_submit_mutex);
    if (g_dev.dispatch.deviceWaitIdle) {
        g_dev.dispatch.deviceWaitIdle(g_dev.device);
    } else {
        vkDeviceWaitIdle(g_dev.device);
    }
}

int vkn_ctx_register_shutdown_hook(void (*fn)(void)) {
    if (!fn) return -1;
    std::lock_guard<std::mutex> lock(g_hooks_mutex);
    for (auto* existing : g_shutdown_hooks) {
        if (existing == fn) return 0;
    }
    g_shutdown_hooks.push_back(fn);
    return 0;
}

void vkn_ctx_run_shutdown_hooks(void) {
    std::vector<void(*)(void)> hooks;
    {
        std::lock_guard<std::mutex> lock(g_hooks_mutex);
        hooks = g_shutdown_hooks;
    }
    for (auto it = hooks.rbegin(); it != hooks.rend(); ++it) {
        if (*it) {
            (*it)();
        }
    }
}
