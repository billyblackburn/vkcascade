#ifndef VKNUMPY_VMA_H
#define VKNUMPY_VMA_H

#include "ggml-backend.h"

#include <cstddef>
#include <string>

bool vkn_vma_init(ggml_backend_t backend);
void vkn_vma_shutdown();
bool vkn_vma_is_active();
ggml_backend_buffer_t vkn_vma_alloc_buffer(size_t alloc_size, std::string& err_out);
void vkn_caps_reset();
void vkn_direct_shutdown();

#endif /* VKNUMPY_VMA_H */
