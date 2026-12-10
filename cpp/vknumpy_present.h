#ifndef VKNUMPY_PRESENT_H
#define VKNUMPY_PRESENT_H

#include <cstdint>

// Minimal zero-copy presenter: a swapchain that copies a vkops buffer into the
// current swapchain image and presents it. The surface is created by the caller
// (SDL, GLFW, ...) on the vkops VkInstance.
extern "C" {
uint64_t    vkn_present_instance();
int         vkn_present_init(uint64_t surface, uint32_t width, uint32_t height);
int         vkn_present_frame(uint64_t vkbuffer);
int         vkn_present_recreate(uint32_t width, uint32_t height);
void        vkn_present_shutdown();
uint32_t    vkn_present_format();
const char* vkn_present_error();
}

#endif
