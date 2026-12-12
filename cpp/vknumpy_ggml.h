#ifndef VKNUMPY_GGML_H
#define VKNUMPY_GGML_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    VKN_DTYPE_F32 = 0,
    VKN_DTYPE_F16 = 1,
    VKN_DTYPE_I32 = 2,
} VknDtype;

typedef enum {
    VKN_BIN_ADD = 0,
    VKN_BIN_SUB = 1,
    VKN_BIN_MUL = 2,
    VKN_BIN_DIV = 3,
    VKN_BIN_MAX = 4,
    VKN_BIN_MIN = 5,
    VKN_BIN_GT  = 6,
    VKN_BIN_LT  = 7,
    VKN_BIN_GE  = 8,
    VKN_BIN_LE  = 9,
    VKN_BIN_EQ  = 10,
    VKN_BIN_NE  = 11,
} VknBinaryOp;

typedef enum {
    VKN_UNARY_NEG     = 0,
    VKN_UNARY_ABS     = 1,
    VKN_UNARY_SQR     = 2,
    VKN_UNARY_SQRT    = 3,
    VKN_UNARY_EXP     = 4,
    VKN_UNARY_LOG     = 5,
    VKN_UNARY_SIN     = 6,
    VKN_UNARY_COS     = 7,
    VKN_UNARY_TANH    = 8,
    VKN_UNARY_RELU    = 9,
    VKN_UNARY_SIGMOID = 10,
    VKN_UNARY_SILU    = 11,
    VKN_UNARY_GELU    = 12,
    VKN_UNARY_FLOOR   = 13,
    VKN_UNARY_CEIL    = 14,
    VKN_UNARY_ROUND   = 15,
    VKN_UNARY_TRUNC   = 16,
    VKN_UNARY_SGN     = 17,
    VKN_UNARY_EXPM1   = 18,
    VKN_UNARY_STEP    = 19,
} VknUnaryOp;

typedef enum {
    VKN_TRI_UPPER_DIAG = 0,
    VKN_TRI_UPPER      = 1,
    VKN_TRI_LOWER_DIAG = 2,
    VKN_TRI_LOWER      = 3,
} VknTriType;

typedef struct VknBuffer VknBuffer;

/* Lifecycle & device info */
typedef struct {
    uint32_t index;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t device_type;
    uint32_t api_version;
    uint32_t driver_id;
    uint64_t total_memory_bytes;
    uint64_t free_memory_bytes;
    int32_t  uma;
    int32_t  rebar;
    int32_t  is_active;
    char     name[256];
    char     vendor_name[32];
    char     driver_name[256];
    char     architecture[64];
} VknDeviceSummary;

int         vkn_init(void);
void        vkn_shutdown(void);
int         vkn_is_vulkan(void);
const char* vkn_device_name(void);
size_t      vkn_device_free_memory(void);
size_t      vkn_device_total_memory(void);
const char* vkn_last_error(void);
int         vkn_device_count(void);
int         vkn_list_device_info(VknDeviceSummary* out_list, int max_count);
int         vkn_get_device(void);
int         vkn_set_device(int device_idx);

#define VKN_MAX_COOPMAT_SHAPES 32

typedef struct {
    int32_t  active;
    uint32_t block_count;
    uint32_t allocation_count;
    uint32_t _pad;
    uint64_t block_bytes;
    uint64_t allocation_bytes;
    uint64_t total_allocs;
    uint64_t total_frees;
} VknVmaStats;

/* Where one allocated buffer actually lives. Filled by vkn_vma_buffer_info. */
typedef struct {
    uint32_t memory_type_index;
    uint32_t heap_index;
    uint32_t flags;              /* VkMemoryPropertyFlags */
    uint32_t _pad;
    uint64_t allocation_size;
    uint64_t allocation_offset;
    uint64_t heap_size;
    uint64_t heap_usage;
    uint64_t heap_budget;
    int32_t  is_device_local;
    int32_t  is_host_visible;
    int32_t  is_host_coherent;
    int32_t  is_host_cached;
    int32_t  is_mapped;
    int32_t  _pad2;
} VknVmaBufferInfo;

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t a_type;
    uint32_t b_type;
    uint32_t c_type;
    uint32_t result_type;
    int32_t  saturating;
    int32_t  scope;
} VknCoopMatShape;

typedef struct {
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t device_type;
    uint32_t api_version;
    uint32_t driver_id;
    uint32_t driver_version;

    char     vendor_name[32];
    char     driver_name[256];
    char     driver_info[256];
    char     architecture[64];

    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t max_compute_shared_memory_size;
    uint32_t max_compute_workgroup_invocations;
    uint32_t max_push_constants_size;

    int32_t  uma;
    int32_t  rebar;
    int32_t  buffer_device_address;
    int32_t  vma_active;

    int32_t  fp16_compute;
    int32_t  int8_compute;
    int32_t  bf16_compute;

    int32_t  coopmat_ext;
    int32_t  coopmat_supported;
    int32_t  coopmat_enabled;
    int32_t  coopmat2_ext;
    int32_t  coopmat_fp16_f32;
    int32_t  coopmat_fp16_f16;
    int32_t  coopmat_bf16_f32;
    int32_t  coopmat_int8_int32;
    uint32_t coopmat_shape_count;
    VknCoopMatShape coopmat_shapes[VKN_MAX_COOPMAT_SHAPES];

    int32_t  dp4a_ext;
    int32_t  dp4a_feature;
    int32_t  dp4a_supported;
    int32_t  dp4a_signed;
    int32_t  dp4a_unsigned;
    int32_t  dp4a_mixed;
    int32_t  dp4a_8bit_signed;
    int32_t  dp4a_8bit_unsigned;
    int32_t  dp4a_enabled;

    uint32_t effective_api_version;
    int32_t  vk13_enabled;
    int32_t  vk14_enabled;
    uint32_t max_push_descriptors;

    int32_t  synchronization2;
    int32_t  maintenance4;
    int32_t  subgroup_size_control;
    int32_t  compute_full_subgroups;
    int32_t  timeline_semaphore;

    int32_t  push_descriptor;
    int32_t  push_descriptor_enabled;
    int32_t  maintenance5;
    int32_t  maintenance5_enabled;
    int32_t  maintenance6;
    int32_t  maintenance6_enabled;
    int32_t  shader_subgroup_rotate;
    int32_t  shader_subgroup_rotate_clustered;
    int32_t  shader_float_controls2;
    int32_t  shader_expect_assume;
    int32_t  host_image_copy;
    int32_t  pipeline_robustness;
    int32_t  global_priority_query;

    int32_t  fp64_compute;
    int32_t  int64_compute;
    int32_t  int64_atomics;
    int32_t  fp8_compute;
    int32_t  fp8_coopmat;
    int32_t  shader_atomic_float32_add;
    int32_t  shader_atomic_float16_add;
    int32_t  shader_atomic_float32_minmax;
    int32_t  shader_atomic_float64_add;
    int32_t  shader_64bit_indexing;
    int32_t  coopmat_maintenance1;
    int32_t  cooperative_vector;
    int32_t  shader_maximal_reconvergence;
    int32_t  shader_quad_control;
    int32_t  compute_shader_derivatives;
    int32_t  shader_clock;
    int32_t  workgroup_memory_explicit_layout;
    int32_t  descriptor_heap;
    int32_t  shader_object;
    int32_t  device_generated_commands;
    int32_t  external_memory;
} VknDeviceCapabilities;

typedef struct {
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t device_type;
    uint32_t api_version;
    uint32_t driver_id;
    uint32_t driver_version;
    char     driver_name[256];
    char     driver_info[256];

    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t max_compute_shared_memory_size;
    uint32_t max_compute_workgroup_invocations;
    uint32_t max_push_constants_size;

    uint32_t amd_wavefronts_per_simd;
    uint32_t nv_shader_warps_per_sm;
    int32_t  ext_shader_float8;

    int32_t  uma;
    int32_t  rebar;
    int32_t  buffer_device_address;
    int32_t  vma_active;
    int32_t  fp16_compute;
    int32_t  int8_compute;
    int32_t  bf16_compute;

    int32_t  ext_coopmat;
    int32_t  feat_coopmat;
    uint32_t coopmat_supported_stages;
    int32_t  ext_coopmat2;
    int32_t  coopmat_enabled;
    uint32_t raw_shape_count;
    VknCoopMatShape raw_shapes[VKN_MAX_COOPMAT_SHAPES];

    int32_t  ext_integer_dot_product;
    int32_t  feat_integer_dot_product;
    int32_t  accel_4x8_signed;
    int32_t  accel_4x8_unsigned;
    int32_t  accel_4x8_mixed;
    int32_t  accel_8_signed;
    int32_t  accel_8_unsigned;
    int32_t  dp4a_enabled;

    uint32_t effective_api_version;
    int32_t  vk13_enabled;
    int32_t  vk14_enabled;
    uint32_t max_push_descriptors;

    int32_t  synchronization2;
    int32_t  maintenance4;
    int32_t  subgroup_size_control;
    int32_t  compute_full_subgroups;
    int32_t  timeline_semaphore;

    int32_t  push_descriptor;
    int32_t  push_descriptor_enabled;
    int32_t  maintenance5;
    int32_t  maintenance5_enabled;
    int32_t  maintenance6;
    int32_t  maintenance6_enabled;
    int32_t  shader_subgroup_rotate;
    int32_t  shader_subgroup_rotate_clustered;
    int32_t  shader_float_controls2;
    int32_t  shader_expect_assume;
    int32_t  host_image_copy;
    int32_t  pipeline_robustness;
    int32_t  global_priority_query;

    int32_t  fp64_compute;
    int32_t  int64_compute;
    int32_t  int64_atomics;
    int32_t  fp8_compute;
    int32_t  fp8_coopmat;
    int32_t  shader_atomic_float32_add;
    int32_t  shader_atomic_float16_add;
    int32_t  shader_atomic_float32_minmax;
    int32_t  shader_atomic_float64_add;
    int32_t  shader_64bit_indexing;
    int32_t  coopmat_maintenance1;
    int32_t  cooperative_vector;
    int32_t  shader_maximal_reconvergence;
    int32_t  shader_quad_control;
    int32_t  compute_shader_derivatives;
    int32_t  shader_clock;
    int32_t  workgroup_memory_explicit_layout;
    int32_t  descriptor_heap;
    int32_t  shader_object;
    int32_t  device_generated_commands;
    int32_t  external_memory;
} VknRawCapProbe;

int  vkn_vma_stats(VknVmaStats* out);
int  vkn_vma_buffer_info(void* buf, VknVmaBufferInfo* out);
int  vkn_buf_memory_info(VknBuffer* buf, VknVmaBufferInfo* out);
int  vkn_device_capabilities(VknDeviceCapabilities* out);
void vkn_eval_device_capabilities(const VknRawCapProbe* probe, VknDeviceCapabilities* out);

/* Buffer management */
VknBuffer*  vkn_buf_alloc(size_t nbytes);
void        vkn_buf_free(VknBuffer* buf);
size_t      vkn_buf_size(const VknBuffer* buf);
extern "C" uint64_t vkn_buf_vk_handle(const VknBuffer* buf);
extern "C" uint64_t vkn_buf_host_ptr(const VknBuffer* buf);
extern "C" void*    vkn_buf_alloc_host(size_t nbytes);
int         vkn_buf_upload(VknBuffer* buf, size_t offset, const void* src, size_t nbytes);
int         vkn_buf_download(const VknBuffer* buf, size_t offset, void* dst, size_t nbytes);
int         vkn_buf_copy(const VknBuffer* src, size_t src_off, VknBuffer* dst, size_t dst_off, size_t nbytes);

/* GEMM & BLAS */
int vkn_matmul(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape, int a_ndim,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape, int b_ndim,
    int b_transposed,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_dot_1d(
    const VknBuffer* a, size_t a_off,
    const VknBuffer* b, size_t b_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_outer(
    const VknBuffer* a, size_t a_off, int64_t m,
    const VknBuffer* b, size_t b_off, int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

/* Elementwise ops */
int vkn_binary_op(
    int op,
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape,
    VknBuffer* out, size_t out_off, const int64_t* out_shape,
    int ndim,
    int dtype
);

int vkn_unary_op(
    int op,
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_scale_bias(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    float scale,
    float bias,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_clamp(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    float min_val,
    float max_val,
    VknBuffer* out, size_t out_off,
    int dtype
);

/* Reductions */
int vkn_sum_all(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_sum_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_mean_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_argmax_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out_i32, size_t out_off,
    int dtype
);

/* Layout & Cast */
int vkn_transpose_cont(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, const int* perm, int ndim,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_cast(
    const VknBuffer* a, size_t a_off, int src_dtype,
    int64_t n,
    VknBuffer* out, size_t out_off, int dst_dtype
);

/* Phase 1: Native ggml-vulkan creation, manipulation, sorting, gather & triangular solve */
int vkn_fill(
    VknBuffer* out, size_t out_off,
    int64_t n,
    float value,
    int dtype
);

int vkn_arange(
    float start, float stop, float step,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_diag(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_tri(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, int ndim,
    int tri_type,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_concat(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape,
    int ndim, int axis,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_pad(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, int ndim,
    const int* pad_before, const int* pad_after,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_roll(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, int ndim,
    const int* shifts,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_repeat(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    VknBuffer* out, size_t out_off, const int64_t* out_shape,
    int ndim,
    int dtype
);

int vkn_cumsum_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_argsort_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    int descending,
    VknBuffer* out_i32, size_t out_off,
    int dtype
);

int vkn_top_k_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    int k,
    VknBuffer* out_i32, size_t out_off,
    int dtype
);

int vkn_get_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    const VknBuffer* idx_i32, size_t idx_off,
    int64_t n_idx,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_solve_tri(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape,
    int ndim,
    int left, int lower, int unit_diag,
    VknBuffer* out, size_t out_off,
    int dtype
);

/* Phase 2A: Fused ggml-vulkan where (ternary select) */
int vkn_where(
    const VknBuffer* cond, size_t cond_off, const int64_t* cond_shape,
    const VknBuffer* x,    size_t x_off,    const int64_t* x_shape,
    const VknBuffer* y,    size_t y_off,    const int64_t* y_shape,
    VknBuffer* out,        size_t out_off,  const int64_t* out_shape,
    int ndim,
    int dtype
);

/* Phase 2B: Battle-tested Tencent/ncnn Vulkan kernels (POW, ATAN2, ASIN/ACOS/ATAN, MAX/MIN/PROD) */
int vkn_ncnn_available(void);

int vkn_ncnn_unary(
    int ncnn_op_type,
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_ncnn_binary(
    int ncnn_op_type,
    const VknBuffer* a, size_t a_off,
    const VknBuffer* b, size_t b_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
);

int vkn_ncnn_reduce_rows(
    int ncnn_reduce_op,
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
);

/* vkpandas Track A & B: GPU scatter (set_rows) and stream compaction (nonzero) */
int vkn_set_rows(
    VknBuffer* dst, size_t dst_off,
    int64_t rows, int64_t cols,
    const VknBuffer* src, size_t src_off,
    const VknBuffer* idx_i32, size_t idx_off,
    int64_t n_idx,
    int dtype
);

int vkn_scatter_nonzero(
    const VknBuffer* mask_f32, size_t mask_off,
    const VknBuffer* cumsum_f32, size_t cumsum_off,
    int64_t n, int64_t k,
    VknBuffer* out_idx_i32, size_t out_off
);

/* Zero-copy O(N) Vulkan atomicAdd bincount & 2D histogram directly on ggml-vulkan's VkDevice / VkBuffer */
int vkn_vk_direct_available(void);

int vkn_vk_bincount_i32(
    const VknBuffer* x_i32, size_t x_off,
    int64_t n,
    VknBuffer* out_i32, size_t out_off,
    int64_t out_len
);

int vkn_vk_bincount_weighted_f32(
    const VknBuffer* x_i32, size_t x_off,
    const VknBuffer* w_f32, size_t w_off,
    int64_t n,
    VknBuffer* out_f32, size_t out_off,
    int64_t out_len
);

int vkn_vk_histogram2d_f32(
    const VknBuffer* x_f32, size_t x_off,
    const VknBuffer* y_f32, size_t y_off,
    int64_t n,
    float xmin, float xmax,
    float ymin, float ymax,
    int width, int height,
    int flip_y,
    VknBuffer* out_i32, size_t out_off
);

int vkn_vk_histogram1d_f32(
    const VknBuffer* v_f32, size_t v_off,
    const VknBuffer* x_f32, size_t x_off,
    const VknBuffer* y_f32, size_t y_off,
    int64_t n,
    int bins,
    float vmin, float vmax,
    int has_bbox,
    float xmin, float xmax,
    float ymin, float ymax,
    VknBuffer* out_i32, size_t out_off
);

/* General-purpose zero-copy Vulkan interop for downstream libraries (e.g. vkshader) */
void*    vkn_vk_get_device(void);
uint32_t vkn_vk_get_compute_queue_family(void);
void*    vkn_vk_get_raw_buffer(const VknBuffer* buf);
int      vkn_vk_submit_compute(void* cmd_buf, void* fence);
void     vkn_vk_synchronize(void);
uint64_t vkn_vk_device_generation(void);
int      vkn_vk_register_shutdown_hook(void (*fn)(void));

/* Generic cached SPIR-V compute dispatcher with per-buffer byte offsets, specialization constants, subgroup control, Sync2 & async batching */
typedef enum {
    VKN_ROBUSTNESS_DEFAULT = 0,
    VKN_ROBUSTNESS_OFF     = 1,
    VKN_ROBUSTNESS_BOUNDS  = 2,
} VknRobustnessMode;

typedef struct {
    uint32_t constant_id;
    uint32_t offset;
    size_t   size;
} VknSpecMapEntry;

typedef struct {
    const VknSpecMapEntry* spec_entries;
    uint32_t               spec_entry_count;
    const void*            spec_data;
    size_t                 spec_data_bytes;
    uint32_t               required_subgroup_size;
    int32_t                require_full_subgroups;
    int32_t                robustness_mode;
    /* Optional module interface overrides (v2, appended fields):
       entry_point     - compute entry point name; NULL means "main".
       binding_numbers - one storage-buffer binding number per buffer; NULL means 0..num_bufs-1.
       binding_count   - must equal num_bufs when binding_numbers is non-NULL. */
    const char*            entry_point;
    const uint32_t*        binding_numbers;
    uint32_t               binding_count;
} VknDispatchOptions;

/* Pipeline introspection (VK_KHR_pipeline_executable_properties).
 * Returns 0 and a JSON document in out/out_len, -1 when the pipeline has not been
 * created yet, -2 when the extension is unavailable, -3 when the buffer is small
 * (out_len still reports the required size). */
int vkn_pipeline_stats(
    const uint32_t* spv_words,
    size_t          spv_bytes,
    uint32_t        num_bufs,
    uint32_t        push_bytes,
    char*           out,
    size_t          out_cap,
    size_t*         out_len
);

int vkn_dispatch_spv(
    const uint32_t* spv_words,
    size_t spv_bytes,
    const VknBuffer* const* bufs,
    const size_t* offsets,
    uint32_t num_bufs,
    const void* push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
);
int vkn_dispatch_spv_ex(
    const uint32_t* spv_words,
    size_t spv_bytes,
    const VknBuffer* const* bufs,
    const size_t* offsets,
    uint32_t num_bufs,
    const void* push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    const VknDispatchOptions* opts
);
int vkn_dispatch_spv_indirect(
    const uint32_t* spv_words,
    size_t spv_bytes,
    const VknBuffer* const* bufs,
    const size_t* offsets,
    uint32_t num_bufs,
    const void* push_data,
    uint32_t push_bytes,
    const VknBuffer* indirect_buf,
    size_t indirect_offset,
    const VknDispatchOptions* opts
);
uint64_t vkn_buf_device_address(const VknBuffer* buf, size_t offset);
int      vkn_spv_begin_batch(void);
int      vkn_spv_end_batch(void);
int      vkn_spv_flush(void);
int      vkn_spv_pending(void);
int      vkn_spv_submit_async(uint64_t* out_ticket);
int      vkn_spv_wait_timeline(uint64_t ticket);
uint64_t vkn_spv_completed_timeline(void);

/* Async transfer queue & Vulkan 1.4 VK_EXT_host_image_copy helpers */
int vkn_buf_upload_async(VknBuffer* buf, size_t offset, const void* src, size_t nbytes, uint64_t* out_ticket);
int vkn_buf_download_async(const VknBuffer* buf, size_t offset, void* dst, size_t nbytes, uint64_t* out_ticket);
int vkn_transfer_wait(uint64_t ticket);
int vkn_transfer_wait_all(void);

typedef enum {
    VKN_IMG_RGBA8_UNORM  = 0,
    VKN_IMG_R32_SFLOAT   = 1,
    VKN_IMG_RGBA32_SFLOAT = 2,
} VknImageFormat;

typedef struct VknImage2D VknImage2D;

VknImage2D* vkn_image2d_create(uint32_t width, uint32_t height, int format);
void        vkn_image2d_destroy(VknImage2D* img);
int         vkn_image2d_upload(VknImage2D* img, const void* host_data, size_t nbytes);
int         vkn_image2d_download(const VknImage2D* img, void* host_data, size_t nbytes);
int         vkn_image2d_copy_from_buffer(VknImage2D* img, const VknBuffer* buf, size_t offset);
int         vkn_image2d_copy_to_buffer(const VknImage2D* img, VknBuffer* buf, size_t offset);
int         vkn_image2d_uses_host_copy(const VknImage2D* img);

typedef struct {
    int32_t  push_descriptor_active;
    int32_t  push_descriptor2_active;
    uint32_t max_push_descriptors;
    int32_t  inline_shader_module_active;
    int32_t  pipeline_cache_active;
    uint64_t pipeline_cache_loaded_bytes;
    uint64_t push_descriptor_dispatches;
    uint64_t pool_descriptor_dispatches;
    uint64_t inline_pipelines_created;
    uint64_t module_pipelines_created;
    char     pipeline_cache_path[512];
    int32_t  sync2_active;
    int32_t  timeline_semaphore_active;
    int32_t  subgroup_size_control_active;
    int32_t  compute_full_subgroups_active;
    int32_t  dedicated_transfer_queue_active;
    int32_t  host_image_copy_active;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint64_t sync2_submits;
    uint64_t legacy_submits;
    uint64_t indirect_dispatches;
    uint64_t specialized_pipelines_created;
    uint64_t subgroup_size_controlled_pipelines;
    uint64_t ggml_syncs_skipped;
    uint64_t async_transfer_submits;
    uint64_t host_image_copy_ops;
    int32_t  subgroup_rotate_active;
    int32_t  subgroup_rotate_clustered_active;
    int32_t  float_controls2_active;
    int32_t  expect_assume_active;
    int32_t  pipeline_robustness_active;
    int32_t  global_priority_active;
    int32_t  compute_queue_global_priority;
    int32_t  supported_global_priorities_mask;
    uint64_t robust_bounds_pipelines_created;
    uint64_t robust_disabled_pipelines_created;
    int32_t  fp64_active;
    int32_t  int64_active;
    int32_t  fp16_active;
    int32_t  int8_active;
    int32_t  storage_8bit_active;
    int32_t  int64_atomics_active;
    int32_t  shared_int64_atomics_active;
    int32_t  atomic_float32_add_active;
    int32_t  atomic_shared_float32_add_active;
    int32_t  atomic_float64_add_active;
    int32_t  atomic_float16_add_active;
    int32_t  atomic_float32_minmax_active;
    int32_t  atomic_shared_float32_minmax_active;
    int32_t  atomic_float64_minmax_active;
    int32_t  shader_subgroup_clock_active;
    int32_t  shader_device_clock_active;
    int32_t  maximal_reconvergence_active;
    int32_t  quad_control_active;
    int32_t  compute_derivatives_quads_active;
    int32_t  compute_derivatives_linear_active;
    int32_t  bincount_wf32_uses_atomic_float;
} VknSpvRuntimeInfo;

int vkn_spv_runtime_info(VknSpvRuntimeInfo* out);
int vkn_spv_save_pipeline_cache(void);

/* Multi-op persistent ggml_cgraph builder & replay engine (llama.cpp / CUDA-Graph style) */
typedef struct VknGraph VknGraph;

VknGraph* vkn_graph_new(void);
void      vkn_graph_free(VknGraph* g);
int       vkn_graph_input(VknGraph* g, const VknBuffer* buf, size_t off, const int64_t* shape, int ndim, int dtype);
int       vkn_graph_rebind(VknGraph* g, int node_id, const VknBuffer* buf, size_t off);
int       vkn_graph_matmul(VknGraph* g, int a_id, int b_id, int b_transposed);
int       vkn_graph_binary(VknGraph* g, int op_code, int a_id, int b_id);
int       vkn_graph_unary(VknGraph* g, int op_code, int a_id);
int       vkn_graph_scale_bias(VknGraph* g, int a_id, float scale, float bias);
int       vkn_graph_rms_norm(VknGraph* g, int a_id, float eps);
int       vkn_graph_layer_norm(VknGraph* g, int a_id, float eps);
int       vkn_graph_softmax(VknGraph* g, int a_id);
int       vkn_graph_bind_output(VknGraph* g, int node_id, VknBuffer* out, size_t out_off);
int       vkn_graph_compile(VknGraph* g, const int* out_ids, int n_outs);
int       vkn_graph_execute(VknGraph* g);
int       vkn_graph_num_nodes(const VknGraph* g);

/* Fast O(N) Vulkan atomicAdd bincount & 2D histogram via ncnn Vulkan pipeline */
int vkn_ncnn_bincount_i32(
    const VknBuffer* x_i32, size_t x_off,
    int64_t n,
    VknBuffer* out_i32, size_t out_off,
    int64_t out_len
);

int vkn_ncnn_bincount_weighted_f32(
    const VknBuffer* x_i32, size_t x_off,
    const VknBuffer* w_f32, size_t w_off,
    int64_t n,
    VknBuffer* out_f32, size_t out_off,
    int64_t out_len
);

int vkn_ncnn_histogram2d_f32(
    const VknBuffer* x_f32, size_t x_off,
    const VknBuffer* y_f32, size_t y_off,
    int64_t n,
    float xmin, float xmax,
    float ymin, float ymax,
    int width, int height,
    int flip_y,
    VknBuffer* out_i32, size_t out_off
);

#ifdef __cplusplus
}
#endif

#endif /* VKNUMPY_GGML_H */
