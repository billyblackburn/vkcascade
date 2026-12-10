cmake_minimum_required(VERSION 3.20)
project(vknumpy LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

if(MSVC)
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
endif()

# Build ggml (with Vulkan backend) statically and embed into libvkcore.so
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN ON CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)

if(NOT Vulkan_INCLUDE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-include/vulkan/vulkan.h")
    set(Vulkan_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/vulkan-include" CACHE PATH "Vulkan 1.4+ headers")
endif()

add_subdirectory(third_party/llama.cpp/ggml)

find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)
set(VKN_SHADER_TARGET_ENV "vulkan1.2" CACHE STRING "glslangValidator --target-env for built-in AOT shaders (vulkan1.2 preserves 1.2/1.3/MoltenVK fallback; override with vulkan1.3/vulkan1.4 as needed)")

function(vkn_add_shader SHADER_SRC VAR_NAME OUT_HEADER)
    add_custom_command(
        OUTPUT "${OUT_HEADER}"
        COMMAND "${GLSLANG_VALIDATOR}" -V --target-env "${VKN_SHADER_TARGET_ENV}" --vn "${VAR_NAME}" -o "${OUT_HEADER}" "${SHADER_SRC}"
        DEPENDS "${SHADER_SRC}"
        COMMENT "Compiling Vulkan shader ${SHADER_SRC} -> ${OUT_HEADER}"
    )
endfunction()

set(VKN_SPV_HEADERS
    "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_bincount_i32.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_bincount_wf32.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_bincount_wf32_atomic.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_histogram2d_f32.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_histogram1d_f32.h"
)
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bincount_i32.comp"         vkn_spv_bincount_i32         "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_bincount_i32.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bincount_wf32.comp"        vkn_spv_bincount_wf32        "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_bincount_wf32.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bincount_wf32_atomic.comp" vkn_spv_bincount_wf32_atomic "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_bincount_wf32_atomic.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/histogram2d_f32.comp"      vkn_spv_histogram2d_f32      "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_histogram2d_f32.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/histogram1d_f32.comp"      vkn_spv_histogram1d_f32      "${CMAKE_CURRENT_BINARY_DIR}/vkn_spv_histogram1d_f32.h")

set(VKNUMPY_SOURCES
    cpp/vknumpy_context.cpp
    cpp/vknumpy_ggml.cpp
    cpp/vknumpy_ncnn.cpp
    cpp/vknumpy_transfer.cpp
    cpp/vknumpy_vk_direct.cpp
    cpp/vknumpy_vma.cpp
    cpp/vknumpy_present.cpp
    cpp/vknumpy_caps.cpp
    ${VKN_SPV_HEADERS}
)

find_package(Vulkan REQUIRED)

set(VKNUMPY_LIBS
    ggml
    ggml-vulkan
    Vulkan::Vulkan
)

add_library(vknumpy SHARED ${VKNUMPY_SOURCES})

target_include_directories(vknumpy PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/vendor
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/src/ggml-vulkan
    ${CMAKE_CURRENT_BINARY_DIR}/third_party/llama.cpp/ggml/src/ggml-vulkan
)

target_link_libraries(vknumpy PRIVATE ${VKNUMPY_LIBS})

# Output libvkcore.so / vkcore.dll directly into packages/vknumbers/_lib/ for immediate Python import
set_target_properties(vknumpy PROPERTIES
    OUTPUT_NAME vkcore
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packages/vknumbers/_lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packages/vknumbers/_lib"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/packages/vknumbers/_lib"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/packages/vknumbers/_lib"
)

# Build libvkshader.so (zero-copy GPU shading & basemap compositing on vknumpy's VkDevice)
set(VKS_SPV_HEADERS
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_stats.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_cdf.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_composite.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_line_raster.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_cat_composite.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_raster_3d.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_3d_composite.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_hdr_bloom_extract.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_hdr_bloom_blur.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_hdr_bloom_composite.h"
)
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/shade_stats.comp"         vks_spv_shade_stats         "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_stats.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/shade_cdf.comp"           vks_spv_shade_cdf           "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_cdf.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/shade_composite.comp"     vks_spv_shade_composite     "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_composite.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/line_raster.comp"         vks_spv_line_raster         "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_line_raster.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/shade_cat_composite.comp" vks_spv_shade_cat_composite "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_cat_composite.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/raster_3d.comp"           vks_spv_raster_3d           "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_raster_3d.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/shade_3d_composite.comp"  vks_spv_shade_3d_composite  "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_shade_3d_composite.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/hdr_bloom_extract.comp"   vks_spv_hdr_bloom_extract   "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_hdr_bloom_extract.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/hdr_bloom_blur.comp"      vks_spv_hdr_bloom_blur      "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_hdr_bloom_blur.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/hdr_bloom_composite.comp" vks_spv_hdr_bloom_composite "${CMAKE_CURRENT_BINARY_DIR}/vks_spv_hdr_bloom_composite.h")

add_library(vkshader SHARED
    cpp/vkshader.cpp
    ${VKS_SPV_HEADERS}
)

target_include_directories(vkshader PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_libraries(vkshader PRIVATE Vulkan::Vulkan)

set_target_properties(vkshader PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkshader/_lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkshader/_lib"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkshader/_lib"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkshader/_lib"
)

# Build libvkspatial.so (zero-copy GPU 2D Morton Z-order & point-in-polygon on vknumpy's VkDevice)
set(VKSP_SPV_HEADERS
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_morton_2d.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_point_in_polygon.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_sjoin_polygons.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_bin.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_leaves.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_reduce.h"
    "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_step.h"
)
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/morton_2d.comp"        vksp_spv_morton_2d        "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_morton_2d.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/point_in_polygon.comp" vksp_spv_point_in_polygon "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_point_in_polygon.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/sjoin_polygons.comp"   vksp_spv_sjoin_polygons   "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_sjoin_polygons.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bh_bin.comp"           vksp_spv_bh_bin           "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_bin.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bh_leaves.comp"        vksp_spv_bh_leaves        "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_leaves.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bh_reduce.comp"        vksp_spv_bh_reduce        "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_reduce.h")
vkn_add_shader("${CMAKE_CURRENT_SOURCE_DIR}/cpp/shaders/bh_step.comp"          vksp_spv_bh_step          "${CMAKE_CURRENT_BINARY_DIR}/vksp_spv_bh_step.h")

add_library(vkspatial SHARED
    cpp/vkspatial.cpp
    ${VKSP_SPV_HEADERS}
)

target_include_directories(vkspatial PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp
    ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_libraries(vkspatial PRIVATE Vulkan::Vulkan)

set_target_properties(vkspatial PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkspatial/_lib"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkspatial/_lib"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkspatial/_lib"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/packages/vkspatial/_lib"
)

# Install rules for scikit-build-core wheel packaging (only our shared libs, not static ggml/ncnn archives)
install(TARGETS vknumpy
    LIBRARY DESTINATION vknumbers/_lib COMPONENT vkops
    RUNTIME DESTINATION vknumbers/_lib COMPONENT vkops
)
install(TARGETS vkshader
    LIBRARY DESTINATION vkshader/_lib COMPONENT vkops
    RUNTIME DESTINATION vkshader/_lib COMPONENT vkops
)
install(TARGETS vkspatial
    LIBRARY DESTINATION vkspatial/_lib COMPONENT vkops
    RUNTIME DESTINATION vkspatial/_lib COMPONENT vkops
)
