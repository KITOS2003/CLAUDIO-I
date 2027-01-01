#pragma once

#include "camera.h"
#include "memory_arena.h"

#include <stdint.h>
#include <vulkan/vulkan.h>

struct GLFWwindow;

enum ViewMode {
    VIEW_MODE_2D,
    VIEW_MODE_3D,
};

struct RenderSettings {
    uint32_t grid_size;               // vertices per side, up to the maximum of the renderer
    float viewport_x, viewport_y;     // part of the window where the grid is drawn,
    float viewport_width, viewport_height; // in pixels
    ViewMode view_mode;
    TopDownView top_down_view;        // only used in 2D mode
    Camera camera;                    // only used in 3D mode
    float height_scale;               // only used in 3D mode
    float ambient_occlusion_strength; // only used in 3D mode
    float solid_height;               // only used in 3D mode
    float light_strength;             // from 0 to 1, only used in 3D mode
    float amplitude_range;            // amplitude shown with the most intense color
    int palette;                      // see src/palettes.h
    // The color depends on asinh(curvature * amplitude / range) / asinh(curvature): linear for
    // weak waves and logarithmic for strong ones. With 0 everything is linear.
    float color_curvature;
    float max_amplitude;              // of all the vertices, without sign
    // Lines drawn over the colors, see FrameResources
    bool field_lines_enabled, equipotentials_enabled;
    float line_shift; // from the center of a vertex to where its phases are, in vertices
};

// Amplitude of the vertices that are not in the fluid. The ones at the boundary are moved to
// it, and the distance is in the mantissa. Must match the shaders
const float SOLID_AMPLITUDE = 0x1p100f;
// x and y are relative to the vertex, less than 1 in units of the distance between them
float solidAmplitude(double x, double y);

// Points per side where the ambient occlusion is computed. Smaller grids have one
// in each vertex, bigger ones interpolate.
const uint32_t MAX_OCCLUSION_SIZE = 512;

const uint32_t MAX_FRAMES_IN_FLIGHT = 2;
const uint32_t MAX_SWAPCHAIN_IMAGES = 16;

struct FrameResources {
    VkCommandPool command_pool;
    VkCommandBuffer command_buffer;
    VkSemaphore image_available;
    VkFence finished;
    VkBuffer amplitude_buffer;
    float* amplitudes; // persistently mapped
    // Two numbers for each vertex, of the field lines and of the equipotential ones, see linePhase. Only read if they are enabled
    VkBuffer phase_buffer;
    uint16_t* phases;
    VkDescriptorSet descriptor_set;
};

// The last image that was drawn
struct CapturedImage {
    const uint8_t* pixels; // 4 bytes each, without space between rows
    int width, height;
    bool is_bgr;
};

struct Renderer {
    GLFWwindow* window;
    uint32_t max_grid_size;

    VkInstance instance;
    VkDebugUtilsMessengerEXT debug_messenger;
    VkSurfaceKHR surface;
    VkPhysicalDevice physical_device;
    VkPhysicalDeviceMemoryProperties memory_properties;
    VkDevice device;
    uint32_t queue_family;
    VkQueue queue;

    VkSurfaceFormatKHR surface_format;
    VkSwapchainKHR swapchain;
    VkExtent2D swapchain_extent;
    uint32_t swapchain_image_count;
    bool can_capture;
    VkImage swapchain_images[MAX_SWAPCHAIN_IMAGES];
    VkImageView swapchain_views[MAX_SWAPCHAIN_IMAGES];
    VkSemaphore render_finished[MAX_SWAPCHAIN_IMAGES];
    bool swapchain_is_outdated;

    // Multisampled attachments. Created once with the size of the biggest
    // monitor, smaller windows only use a part of them.
    VkSampleCountFlagBits sample_count;
    VkExtent2D attachment_extent;
    VkImage color_image, depth_image;
    VkImageView color_view, depth_view;

    VkDeviceMemory attachment_memory;
    VkDeviceMemory amplitude_memory; // also of the phases

    // Ambient occlusion, computed by the graphics device before drawing. The
    // frames share it because they are drawn one after the other.
    VkBuffer occlusion_heights_buffer;
    VkBuffer occlusion_buffer;
    VkDeviceMemory occlusion_memory;

    // Copy of the image that is captured
    VkBuffer capture_buffer;
    VkDeviceMemory capture_memory;
    const uint8_t* captured_pixels;

    VkDescriptorSetLayout descriptor_set_layout;
    VkDescriptorPool descriptor_pool;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline;
    VkPipeline occlusion_heights_pipeline;
    VkPipeline occlusion_pipeline;

    // If they are not null, they add commands before and after the ones of each frame
    void (*record_start)(void* data, VkCommandBuffer commands, uint32_t frame_index);
    void (*record_end)(void* data, VkCommandBuffer commands, uint32_t frame_index);
    void* record_data;

    FrameResources frames[MAX_FRAMES_IN_FLIGHT];
    uint32_t frame_index;
    uint32_t image_index;
};

// Also initializes the Vulkan part of imgui, whose context must already exist.
// scratch is only used for temporary allocations, it is restored on return.
void rendererInitialize(Renderer* renderer, MemoryArena* scratch, GLFWwindow* window, uint32_t max_grid_size);

// Returns the grid_size * grid_size amplitudes (row major) of the new frame, to be
// written before rendererEndFrame. There is one array for each of the
// MAX_FRAMES_IN_FLIGHT, used in turns, and they keep what was written the last time.
// The memory is only meant to be written, reading it can be very slow. Returns null when there is nothing to
// draw to (minimized window), then rendererEndFrame must not be called.
float* rendererBeginFrame(Renderer* renderer);
// Draws the grid and, over it, the current draw data of imgui.
// capture can be null. With it the function waits until the image is drawn, and the pixels
// are valid until the next capture. They are null if the window system doesn't allow it.
void rendererEndFrame(Renderer* renderer, const RenderSettings* settings, CapturedImage* capture);

void rendererShutdown(Renderer* renderer);

// For what else uses the graphics device. The first one ends the program if the operation has failed
void vulkanCheck(VkResult result, const char* operation);
// Memory with the required properties, and the preferred ones if possible. Null if there isn't enough
VkDeviceMemory tryAllocateGpuMemory(const Renderer* renderer, VkDeviceSize size, uint32_t allowed_types, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred);
