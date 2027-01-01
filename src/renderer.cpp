#include "renderer.h"
#include "base.h"
#include "electric_lines.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_vulkan.h>

#include "grid_vert.spirv.h"
#include "grid_frag.spirv.h"
#include "occlusion_heights_comp.spirv.h"
#include "occlusion_comp.spirv.h"

// Must match the block in shaders/grid.vert and shaders/occlusion*.comp
struct GridPushConstants {
    Matrix4 view_projection;
    uint32_t grid_size;
    float height_scale;
    float amplitude_range;
    float ambient_occlusion_strength;
    uint32_t vertices_per_occlusion;
    uint32_t occlusion_size;
    uint32_t palette;
    float color_curvature;
    Vector3 camera_position;
    float solid_height;
    float light_strength;
    uint32_t shown_lines; // the first bit for the field lines and the second one for the equipotential ones
    float line_shift;
};

// The grid is drawn in blocks of this size, see shaders/grid.vert
static const int BLOCK_SIZE = 64;
static const int MAX_BLOCKS_PER_SIDE = 64;

static const VkFormat DEPTH_FORMAT = VK_FORMAT_D32_SFLOAT;

void vulkanCheck(VkResult result, const char* operation) {
    if (result < 0) fatalError("%s failed (VkResult %d)", operation, (int)result);
}

static VKAPI_ATTR VkBool32 VKAPI_CALL vulkanDebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                                          const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    fprintf(stderr, "vulkan: %s\n", data->pMessage);
    return VK_FALSE;
}

VkDeviceMemory tryAllocateGpuMemory(const Renderer* renderer, VkDeviceSize size, uint32_t allowed_types,
                                    VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) {
    const VkPhysicalDeviceMemoryProperties* properties = &renderer->memory_properties;
    VkMemoryPropertyFlags attempts[2] = {required | preferred, required};
    for (VkMemoryPropertyFlags wanted : attempts) {
        for (uint32_t i = 0; i < properties->memoryTypeCount; i++) {
            if (!(allowed_types & (1u << i)) || (properties->memoryTypes[i].propertyFlags & wanted) != wanted) continue;
            VkMemoryAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate_info.allocationSize = size;
            allocate_info.memoryTypeIndex = i;
            VkDeviceMemory memory;
            if (vkAllocateMemory(renderer->device, &allocate_info, nullptr, &memory) == VK_SUCCESS) return memory;
        }
    }
    return VK_NULL_HANDLE;
}

static VkDeviceMemory allocateGpuMemory(const Renderer* renderer, VkDeviceSize size, uint32_t allowed_types,
                                        VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) {
    const VkDeviceMemory memory = tryAllocateGpuMemory(renderer, size, allowed_types, required, preferred);
    if (!memory) fatalError("could not allocate %llu bytes of GPU memory", (unsigned long long)size);
    return memory;
}

static VkImageView createImageView(VkDevice device, VkImage image, VkFormat format, VkImageAspectFlags aspect) {
    VkImageViewCreateInfo view_info = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = {aspect, 0, 1, 0, 1};
    VkImageView view;
    vulkanCheck(vkCreateImageView(device, &view_info, nullptr, &view), "vkCreateImageView");
    return view;
}

static void destroySwapchainImageResources(Renderer* renderer) {
    for (uint32_t i = 0; i < renderer->swapchain_image_count; i++) {
        vkDestroyImageView(renderer->device, renderer->swapchain_views[i], nullptr);
        vkDestroySemaphore(renderer->device, renderer->render_finished[i], nullptr);
    }
    renderer->swapchain_image_count = 0;
}

// Returns false if the window has no area.
static bool recreateSwapchain(Renderer* renderer) {
    int width, height;
    glfwGetFramebufferSize(renderer->window, &width, &height);
    if (width <= 0 || height <= 0) return false;

    vkDeviceWaitIdle(renderer->device);
    destroySwapchainImageResources(renderer);

    VkSurfaceCapabilitiesKHR capabilities;
    vulkanCheck(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(renderer->physical_device, renderer->surface, &capabilities),
                "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");

    VkExtent2D extent = capabilities.currentExtent;
    if (extent.width == UINT32_MAX) extent = {(uint32_t)width, (uint32_t)height};
    if (extent.width > renderer->attachment_extent.width) extent.width = renderer->attachment_extent.width;
    if (extent.height > renderer->attachment_extent.height) extent.height = renderer->attachment_extent.height;
    if (extent.width == 0 || extent.height == 0) return false;

    uint32_t image_count = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount && image_count > capabilities.maxImageCount) image_count = capabilities.maxImageCount;

    VkSwapchainKHR old_swapchain = renderer->swapchain;
    VkSwapchainCreateInfoKHR swapchain_info = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swapchain_info.surface = renderer->surface;
    swapchain_info.minImageCount = image_count;
    swapchain_info.imageFormat = renderer->surface_format.format;
    swapchain_info.imageColorSpace = renderer->surface_format.colorSpace;
    swapchain_info.imageExtent = extent;
    swapchain_info.imageArrayLayers = 1;
    renderer->can_capture = capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    swapchain_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (renderer->can_capture ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
    swapchain_info.preTransform = capabilities.currentTransform;
    swapchain_info.compositeAlpha = (capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
        ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    swapchain_info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swapchain_info.clipped = VK_TRUE;
    swapchain_info.oldSwapchain = old_swapchain;
    vulkanCheck(vkCreateSwapchainKHR(renderer->device, &swapchain_info, nullptr, &renderer->swapchain), "vkCreateSwapchainKHR");
    vkDestroySwapchainKHR(renderer->device, old_swapchain, nullptr);

    vulkanCheck(vkGetSwapchainImagesKHR(renderer->device, renderer->swapchain, &image_count, nullptr), "vkGetSwapchainImagesKHR");
    if (image_count > MAX_SWAPCHAIN_IMAGES) fatalError("the swapchain has too many images (%u)", image_count);
    vulkanCheck(vkGetSwapchainImagesKHR(renderer->device, renderer->swapchain, &image_count, renderer->swapchain_images),
                "vkGetSwapchainImagesKHR");
    for (uint32_t i = 0; i < image_count; i++) {
        renderer->swapchain_views[i] = createImageView(renderer->device, renderer->swapchain_images[i],
                                                       renderer->surface_format.format, VK_IMAGE_ASPECT_COLOR_BIT);
        VkSemaphoreCreateInfo semaphore_info = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vulkanCheck(vkCreateSemaphore(renderer->device, &semaphore_info, nullptr, &renderer->render_finished[i]), "vkCreateSemaphore");
    }

    renderer->swapchain_image_count = image_count;
    renderer->swapchain_extent = extent;
    renderer->swapchain_is_outdated = false;
    return true;
}

void rendererInitialize(Renderer* renderer, MemoryArena* scratch, GLFWwindow* window, uint32_t max_grid_size) {
    size_t scratch_start = scratch->used;
    *renderer = {};
    renderer->window = window;
    renderer->max_grid_size = max_grid_size;
    if (max_grid_size > BLOCK_SIZE * MAX_BLOCKS_PER_SIDE) fatalError("the grid can't have more than %d vertices per side", BLOCK_SIZE * MAX_BLOCKS_PER_SIDE);

    // Instance
    {
        const char* extensions[16];
        uint32_t extension_count = 0;
        uint32_t window_extension_count = 0;
        const char** window_extensions = glfwGetRequiredInstanceExtensions(&window_extension_count);
        if (!window_extensions) fatalError("no Vulkan driver able to draw to a window was found");
        if (window_extension_count >= ARRAY_COUNT(extensions)) fatalError("too many instance extensions");
        for (uint32_t i = 0; i < window_extension_count; i++) extensions[extension_count++] = window_extensions[i];

        VkApplicationInfo application_info = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
        application_info.pApplicationName = "ondas";
        application_info.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instance_info.pApplicationInfo = &application_info;

        // Validation is used in debug builds when it is installed
        const char* validation_layer = "VK_LAYER_KHRONOS_validation";
        VkDebugUtilsMessengerCreateInfoEXT messenger_info = {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        messenger_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        messenger_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        messenger_info.pfnUserCallback = vulkanDebugCallback;
        bool use_validation = false;
        if (DEBUG_BUILD) {
            uint32_t layer_count = 0;
            vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
            VkLayerProperties* layers = memoryArenaPushArray<VkLayerProperties>(scratch, layer_count);
            vkEnumerateInstanceLayerProperties(&layer_count, layers);
            for (uint32_t i = 0; i < layer_count; i++) {
                if (strcmp(layers[i].layerName, validation_layer) == 0) use_validation = true;
            }
            fprintf(stderr, "vulkan validation: %s\n", use_validation ? "enabled" : "not installed");
        }
        if (use_validation) {
            extensions[extension_count++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
            instance_info.pNext = &messenger_info;
            instance_info.enabledLayerCount = 1;
            instance_info.ppEnabledLayerNames = &validation_layer;
        }

        instance_info.enabledExtensionCount = extension_count;
        instance_info.ppEnabledExtensionNames = extensions;
        vulkanCheck(vkCreateInstance(&instance_info, nullptr, &renderer->instance), "vkCreateInstance");

        if (use_validation) {
            PFN_vkCreateDebugUtilsMessengerEXT create_messenger =
                (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(renderer->instance, "vkCreateDebugUtilsMessengerEXT");
            vulkanCheck(create_messenger(renderer->instance, &messenger_info, nullptr, &renderer->debug_messenger),
                        "vkCreateDebugUtilsMessengerEXT");
        }
    }

    vulkanCheck(glfwCreateWindowSurface(renderer->instance, window, nullptr, &renderer->surface), "glfwCreateWindowSurface");

    // Physical device: the best one with everything that is needed
    {
        uint32_t device_count = 0;
        vulkanCheck(vkEnumeratePhysicalDevices(renderer->instance, &device_count, nullptr), "vkEnumeratePhysicalDevices");
        VkPhysicalDevice* devices = memoryArenaPushArray<VkPhysicalDevice>(scratch, device_count);
        vulkanCheck(vkEnumeratePhysicalDevices(renderer->instance, &device_count, devices), "vkEnumeratePhysicalDevices");

        int best_score = 0;
        for (uint32_t i = 0; i < device_count; i++) {
            VkPhysicalDeviceProperties properties;
            vkGetPhysicalDeviceProperties(devices[i], &properties);
            if (properties.apiVersion < VK_API_VERSION_1_3) continue;

            VkDeviceSize amplitude_size = (VkDeviceSize)max_grid_size * max_grid_size * sizeof(float);
            if (amplitude_size > properties.limits.maxStorageBufferRange) continue;

            uint32_t extension_count = 0;
            vkEnumerateDeviceExtensionProperties(devices[i], nullptr, &extension_count, nullptr);
            VkExtensionProperties* extensions = memoryArenaPushArray<VkExtensionProperties>(scratch, extension_count);
            vkEnumerateDeviceExtensionProperties(devices[i], nullptr, &extension_count, extensions);
            bool has_swapchain = false;
            for (uint32_t j = 0; j < extension_count; j++) {
                if (strcmp(extensions[j].extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) has_swapchain = true;
            }
            if (!has_swapchain) continue;

            int score = 1;
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 4;
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 3;
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 2;
            if (score <= best_score) continue;

            uint32_t family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count, nullptr);
            VkQueueFamilyProperties* families = memoryArenaPushArray<VkQueueFamilyProperties>(scratch, family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count, families);
            for (uint32_t j = 0; j < family_count; j++) {
                VkBool32 can_present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(devices[i], j, renderer->surface, &can_present);
                if (!can_present || !(families[j].queueFlags & VK_QUEUE_GRAPHICS_BIT) || !(families[j].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
                renderer->physical_device = devices[i];
                renderer->queue_family = j;
                best_score = score;
                break;
            }
        }
        if (!renderer->physical_device) fatalError("no graphics device supports Vulkan 1.3 and a grid of size %u", max_grid_size);

        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(renderer->physical_device, &properties);
        vkGetPhysicalDeviceMemoryProperties(renderer->physical_device, &renderer->memory_properties);
        VkSampleCountFlags sample_counts = properties.limits.framebufferColorSampleCounts & properties.limits.framebufferDepthSampleCounts;
        if (!(sample_counts & VK_SAMPLE_COUNT_4_BIT)) fatalError("the graphics device does not support 4x multisampling");
        renderer->sample_count = VK_SAMPLE_COUNT_4_BIT;
        printf("graphics device: %s\n", properties.deviceName);
    }

    // Device and queue
    {
        float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = renderer->queue_family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;

        VkPhysicalDeviceVulkan13Features features = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        features.dynamicRendering = VK_TRUE;
        features.synchronization2 = VK_TRUE;

        const char* extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.pNext = &features;
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        device_info.enabledExtensionCount = 1;
        device_info.ppEnabledExtensionNames = &extension;
        vulkanCheck(vkCreateDevice(renderer->physical_device, &device_info, nullptr, &renderer->device), "vkCreateDevice");
        vkGetDeviceQueue(renderer->device, renderer->queue_family, 0, &renderer->queue);
    }

    // Surface format without automatic conversions, the shaders output sRGB colors
    {
        uint32_t format_count = 0;
        vulkanCheck(vkGetPhysicalDeviceSurfaceFormatsKHR(renderer->physical_device, renderer->surface, &format_count, nullptr),
                    "vkGetPhysicalDeviceSurfaceFormatsKHR");
        VkSurfaceFormatKHR* formats = memoryArenaPushArray<VkSurfaceFormatKHR>(scratch, format_count);
        vulkanCheck(vkGetPhysicalDeviceSurfaceFormatsKHR(renderer->physical_device, renderer->surface, &format_count, formats),
                    "vkGetPhysicalDeviceSurfaceFormatsKHR");
        if (format_count == 0) fatalError("the window surface has no formats");
        renderer->surface_format = formats[0];
        for (uint32_t i = 0; i < format_count; i++) {
            if (formats[i].colorSpace != VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) continue;
            if (formats[i].format != VK_FORMAT_B8G8R8A8_UNORM && formats[i].format != VK_FORMAT_R8G8B8A8_UNORM) continue;
            renderer->surface_format = formats[i];
            break;
        }
    }

    // Multisampled color and depth attachments
    {
        VkExtent2D extent = {1920, 1080};
        int monitor_count = 0;
        GLFWmonitor** monitors = glfwGetMonitors(&monitor_count);
        for (int i = 0; i < monitor_count; i++) {
            const GLFWvidmode* video_mode = glfwGetVideoMode(monitors[i]);
            if (!video_mode) continue;
            if ((uint32_t)video_mode->width > extent.width) extent.width = (uint32_t)video_mode->width;
            if ((uint32_t)video_mode->height > extent.height) extent.height = (uint32_t)video_mode->height;
        }
        renderer->attachment_extent = extent;

        VkImageCreateInfo image_info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        image_info.imageType = VK_IMAGE_TYPE_2D;
        image_info.extent = {extent.width, extent.height, 1};
        image_info.mipLevels = 1;
        image_info.arrayLayers = 1;
        image_info.samples = renderer->sample_count;
        image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_info.format = renderer->surface_format.format;
        image_info.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        vulkanCheck(vkCreateImage(renderer->device, &image_info, nullptr, &renderer->color_image), "vkCreateImage");
        image_info.format = DEPTH_FORMAT;
        image_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        vulkanCheck(vkCreateImage(renderer->device, &image_info, nullptr, &renderer->depth_image), "vkCreateImage");

        VkMemoryRequirements color_requirements, depth_requirements;
        vkGetImageMemoryRequirements(renderer->device, renderer->color_image, &color_requirements);
        vkGetImageMemoryRequirements(renderer->device, renderer->depth_image, &depth_requirements);
        VkDeviceSize depth_offset = (color_requirements.size + depth_requirements.alignment - 1) & ~(depth_requirements.alignment - 1);
        renderer->attachment_memory = allocateGpuMemory(renderer, depth_offset + depth_requirements.size,
            color_requirements.memoryTypeBits & depth_requirements.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vulkanCheck(vkBindImageMemory(renderer->device, renderer->color_image, renderer->attachment_memory, 0), "vkBindImageMemory");
        vulkanCheck(vkBindImageMemory(renderer->device, renderer->depth_image, renderer->attachment_memory, depth_offset), "vkBindImageMemory");

        renderer->color_view = createImageView(renderer->device, renderer->color_image, renderer->surface_format.format, VK_IMAGE_ASPECT_COLOR_BIT);
        renderer->depth_view = createImageView(renderer->device, renderer->depth_image, DEPTH_FORMAT, VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    // Captures
    {
        VkBufferCreateInfo buffer_info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = (VkDeviceSize)renderer->attachment_extent.width * renderer->attachment_extent.height * 4;
        buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vulkanCheck(vkCreateBuffer(renderer->device, &buffer_info, nullptr, &renderer->capture_buffer), "vkCreateBuffer");
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(renderer->device, renderer->capture_buffer, &requirements);
        renderer->capture_memory = allocateGpuMemory(renderer, requirements.size, requirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        vulkanCheck(vkBindBufferMemory(renderer->device, renderer->capture_buffer, renderer->capture_memory, 0), "vkBindBufferMemory");
        void* mapped;
        vulkanCheck(vkMapMemory(renderer->device, renderer->capture_memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
        renderer->captured_pixels = (const uint8_t*)mapped;
    }

    // Amplitude buffers, one per frame in flight, all in the same allocation
    {
        VkBufferCreateInfo buffer_info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        const VkDeviceSize amplitude_size = (VkDeviceSize)max_grid_size * max_grid_size * sizeof(float);
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        for (FrameResources& frame : renderer->frames) {
            buffer_info.size = amplitude_size;
            vulkanCheck(vkCreateBuffer(renderer->device, &buffer_info, nullptr, &frame.amplitude_buffer), "vkCreateBuffer");
            buffer_info.size = amplitude_size + MAX_LINE_TILES * MAX_LINE_TILES * sizeof(LineTile); // two numbers of 16 bits, and the tiles
            vulkanCheck(vkCreateBuffer(renderer->device, &buffer_info, nullptr, &frame.phase_buffer), "vkCreateBuffer");
        }
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(renderer->device, renderer->frames[0].phase_buffer, &requirements); // the biggest ones
        VkDeviceSize stride = (requirements.size + requirements.alignment - 1) & ~(requirements.alignment - 1);
        renderer->amplitude_memory = allocateGpuMemory(renderer, 2 * stride * MAX_FRAMES_IN_FLIGHT, requirements.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        void* mapped;
        vulkanCheck(vkMapMemory(renderer->device, renderer->amplitude_memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
            vulkanCheck(vkBindBufferMemory(renderer->device, renderer->frames[i].amplitude_buffer, renderer->amplitude_memory, stride * i),
                        "vkBindBufferMemory");
            renderer->frames[i].amplitudes = (float*)((uint8_t*)mapped + stride * i);
            const VkDeviceSize phase_offset = stride * (MAX_FRAMES_IN_FLIGHT + i);
            vulkanCheck(vkBindBufferMemory(renderer->device, renderer->frames[i].phase_buffer, renderer->amplitude_memory, phase_offset), "vkBindBufferMemory");
            renderer->frames[i].phases = (uint16_t*)((uint8_t*)mapped + phase_offset);
        }
    }

    // Ambient occlusion buffers, both in the same allocation
    {
        VkBufferCreateInfo buffer_info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        // Interpolating needs one more point after the last interval
        buffer_info.size = (VkDeviceSize)(MAX_OCCLUSION_SIZE + 1) * (MAX_OCCLUSION_SIZE + 1) * sizeof(float);
        buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        vulkanCheck(vkCreateBuffer(renderer->device, &buffer_info, nullptr, &renderer->occlusion_heights_buffer), "vkCreateBuffer");
        vulkanCheck(vkCreateBuffer(renderer->device, &buffer_info, nullptr, &renderer->occlusion_buffer), "vkCreateBuffer");
        VkMemoryRequirements requirements;
        vkGetBufferMemoryRequirements(renderer->device, renderer->occlusion_buffer, &requirements);
        VkDeviceSize stride = (requirements.size + requirements.alignment - 1) & ~(requirements.alignment - 1);
        renderer->occlusion_memory = allocateGpuMemory(renderer, stride * 2, requirements.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        vulkanCheck(vkBindBufferMemory(renderer->device, renderer->occlusion_heights_buffer, renderer->occlusion_memory, 0), "vkBindBufferMemory");
        vulkanCheck(vkBindBufferMemory(renderer->device, renderer->occlusion_buffer, renderer->occlusion_memory, stride), "vkBindBufferMemory");
    }

    // Descriptors: the amplitudes, the ambient occlusion, its heights, and the phases of the lines
    {
        VkDescriptorSetLayoutBinding bindings[4] = {};
        for (uint32_t i = 0; i < ARRAY_COUNT(bindings); i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT; // all have to be the same, one write fills them
        }
        VkDescriptorSetLayoutCreateInfo layout_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout_info.bindingCount = ARRAY_COUNT(bindings);
        layout_info.pBindings = bindings;
        vulkanCheck(vkCreateDescriptorSetLayout(renderer->device, &layout_info, nullptr, &renderer->descriptor_set_layout),
                    "vkCreateDescriptorSetLayout");

        VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_FRAMES_IN_FLIGHT * ARRAY_COUNT(bindings)};
        VkDescriptorPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = MAX_FRAMES_IN_FLIGHT;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        vulkanCheck(vkCreateDescriptorPool(renderer->device, &pool_info, nullptr, &renderer->descriptor_pool), "vkCreateDescriptorPool");

        for (FrameResources& frame : renderer->frames) {
            VkDescriptorSetAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocate_info.descriptorPool = renderer->descriptor_pool;
            allocate_info.descriptorSetCount = 1;
            allocate_info.pSetLayouts = &renderer->descriptor_set_layout;
            vulkanCheck(vkAllocateDescriptorSets(renderer->device, &allocate_info, &frame.descriptor_set), "vkAllocateDescriptorSets");

            VkDescriptorBufferInfo buffer_infos[4] = {
                {frame.amplitude_buffer, 0, VK_WHOLE_SIZE},
                {renderer->occlusion_buffer, 0, VK_WHOLE_SIZE},
                {renderer->occlusion_heights_buffer, 0, VK_WHOLE_SIZE},
                {frame.phase_buffer, 0, VK_WHOLE_SIZE},
            };
            VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = frame.descriptor_set;
            write.descriptorCount = ARRAY_COUNT(buffer_infos); // continues in the next binding
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = buffer_infos;
            vkUpdateDescriptorSets(renderer->device, 1, &write, 0, nullptr);
        }
    }

    // Pipelines
    {
        VkPushConstantRange push_constants = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GridPushConstants)};
        VkPipelineLayoutCreateInfo layout_info = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &renderer->descriptor_set_layout;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push_constants;
        vulkanCheck(vkCreatePipelineLayout(renderer->device, &layout_info, nullptr, &renderer->pipeline_layout), "vkCreatePipelineLayout");

        VkShaderModule vertex_module, fragment_module;
        VkShaderModuleCreateInfo module_info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = sizeof(grid_vert_spirv);
        module_info.pCode = grid_vert_spirv;
        vulkanCheck(vkCreateShaderModule(renderer->device, &module_info, nullptr, &vertex_module), "vkCreateShaderModule");
        module_info.codeSize = sizeof(grid_frag_spirv);
        module_info.pCode = grid_frag_spirv;
        vulkanCheck(vkCreateShaderModule(renderer->device, &module_info, nullptr, &fragment_module), "vkCreateShaderModule");

        VkPipelineShaderStageCreateInfo stages[2] = {};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vertex_module;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fragment_module;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vertex_input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo input_assembly = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        VkPipelineViewportStateCreateInfo viewport = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rasterization = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rasterization.cullMode = VK_CULL_MODE_NONE;
        rasterization.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo multisample = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = renderer->sample_count;
        VkPipelineDepthStencilStateCreateInfo depth_stencil = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth_stencil.depthTestEnable = VK_TRUE;
        depth_stencil.depthWriteEnable = VK_TRUE;
        depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blend_attachment = {};
        blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = 1;
        blend.pAttachments = &blend_attachment;
        VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = ARRAY_COUNT(dynamic_states);
        dynamic.pDynamicStates = dynamic_states;

        VkPipelineRenderingCreateInfo rendering_info = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering_info.colorAttachmentCount = 1;
        rendering_info.pColorAttachmentFormats = &renderer->surface_format.format;
        rendering_info.depthAttachmentFormat = DEPTH_FORMAT;

        VkGraphicsPipelineCreateInfo pipeline_info = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipeline_info.pNext = &rendering_info;
        pipeline_info.stageCount = ARRAY_COUNT(stages);
        pipeline_info.pStages = stages;
        pipeline_info.pVertexInputState = &vertex_input;
        pipeline_info.pInputAssemblyState = &input_assembly;
        pipeline_info.pViewportState = &viewport;
        pipeline_info.pRasterizationState = &rasterization;
        pipeline_info.pMultisampleState = &multisample;
        pipeline_info.pDepthStencilState = &depth_stencil;
        pipeline_info.pColorBlendState = &blend;
        pipeline_info.pDynamicState = &dynamic;
        pipeline_info.layout = renderer->pipeline_layout;
        vulkanCheck(vkCreateGraphicsPipelines(renderer->device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &renderer->pipeline),
                    "vkCreateGraphicsPipelines");

        vkDestroyShaderModule(renderer->device, vertex_module, nullptr);
        vkDestroyShaderModule(renderer->device, fragment_module, nullptr);

        VkShaderModule heights_module, occlusion_module;
        module_info.codeSize = sizeof(occlusion_heights_comp_spirv);
        module_info.pCode = occlusion_heights_comp_spirv;
        vulkanCheck(vkCreateShaderModule(renderer->device, &module_info, nullptr, &heights_module), "vkCreateShaderModule");
        module_info.codeSize = sizeof(occlusion_comp_spirv);
        module_info.pCode = occlusion_comp_spirv;
        vulkanCheck(vkCreateShaderModule(renderer->device, &module_info, nullptr, &occlusion_module), "vkCreateShaderModule");
        VkComputePipelineCreateInfo occlusion_infos[2] = {};
        for (VkComputePipelineCreateInfo& info : occlusion_infos) {
            info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            info.stage.pName = "main";
            info.layout = renderer->pipeline_layout;
        }
        occlusion_infos[0].stage.module = heights_module;
        occlusion_infos[1].stage.module = occlusion_module;
        VkPipeline pipelines[2];
        vulkanCheck(vkCreateComputePipelines(renderer->device, VK_NULL_HANDLE, 2, occlusion_infos, nullptr, pipelines), "vkCreateComputePipelines");
        renderer->occlusion_heights_pipeline = pipelines[0];
        renderer->occlusion_pipeline = pipelines[1];
        vkDestroyShaderModule(renderer->device, heights_module, nullptr);
        vkDestroyShaderModule(renderer->device, occlusion_module, nullptr);
    }

    // Commands and synchronization. Every frame has its own command pool, so
    // that frames can be recorded from different threads.
    for (FrameResources& frame : renderer->frames) {
        VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool_info.queueFamilyIndex = renderer->queue_family;
        vulkanCheck(vkCreateCommandPool(renderer->device, &pool_info, nullptr, &frame.command_pool), "vkCreateCommandPool");

        VkCommandBufferAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate_info.commandPool = frame.command_pool;
        allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate_info.commandBufferCount = 1;
        vulkanCheck(vkAllocateCommandBuffers(renderer->device, &allocate_info, &frame.command_buffer), "vkAllocateCommandBuffers");

        VkSemaphoreCreateInfo semaphore_info = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vulkanCheck(vkCreateSemaphore(renderer->device, &semaphore_info, nullptr, &frame.image_available), "vkCreateSemaphore");
        VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vulkanCheck(vkCreateFence(renderer->device, &fence_info, nullptr, &frame.finished), "vkCreateFence");
    }

    // User interface, drawn in the same pass as the grid
    {
        ImGui_ImplVulkan_InitInfo interface_info = {};
        interface_info.ApiVersion = VK_API_VERSION_1_3;
        interface_info.Instance = renderer->instance;
        interface_info.PhysicalDevice = renderer->physical_device;
        interface_info.Device = renderer->device;
        interface_info.QueueFamily = renderer->queue_family;
        interface_info.Queue = renderer->queue;
        interface_info.DescriptorPoolSize = 64;
        interface_info.MinImageCount = MAX_FRAMES_IN_FLIGHT;
        interface_info.ImageCount = MAX_FRAMES_IN_FLIGHT;
        interface_info.UseDynamicRendering = true;
        interface_info.MinAllocationSize = 1024 * 1024;
        interface_info.PipelineInfoMain.MSAASamples = renderer->sample_count;
        VkPipelineRenderingCreateInfo* rendering_info = &interface_info.PipelineInfoMain.PipelineRenderingCreateInfo;
        rendering_info->sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering_info->colorAttachmentCount = 1;
        rendering_info->pColorAttachmentFormats = &renderer->surface_format.format;
        rendering_info->depthAttachmentFormat = DEPTH_FORMAT;
        if (!ImGui_ImplVulkan_Init(&interface_info)) fatalError("could not initialize the user interface");
    }

    renderer->swapchain_is_outdated = true; // created by the first frame
    scratch->used = scratch_start;
}

float solidAmplitude(double x, double y) {
    uint32_t bits;
    memcpy(&bits, &SOLID_AMPLITUDE, sizeof(bits));
    bits |= (uint32_t)(1024 + (int)lround(x * 1000.0)) | (uint32_t)(1024 + (int)lround(y * 1000.0)) << 11;
    float amplitude;
    memcpy(&amplitude, &bits, sizeof(amplitude));
    return amplitude;
}

float* rendererBeginFrame(Renderer* renderer) {
    FrameResources* frame = &renderer->frames[renderer->frame_index];
    vulkanCheck(vkWaitForFences(renderer->device, 1, &frame->finished, VK_TRUE, UINT64_MAX), "vkWaitForFences");

    // Some window systems never report the swapchain as outdated after a resize
    int width, height;
    glfwGetFramebufferSize(renderer->window, &width, &height);
    VkExtent2D wanted = {(uint32_t)width, (uint32_t)height};
    if (wanted.width > renderer->attachment_extent.width) wanted.width = renderer->attachment_extent.width;
    if (wanted.height > renderer->attachment_extent.height) wanted.height = renderer->attachment_extent.height;
    if (wanted.width != renderer->swapchain_extent.width || wanted.height != renderer->swapchain_extent.height) {
        renderer->swapchain_is_outdated = true;
    }

    for (int attempt = 0; attempt < 4; attempt++) {
        if (renderer->swapchain_is_outdated && !recreateSwapchain(renderer)) return nullptr;
        VkResult result = vkAcquireNextImageKHR(renderer->device, renderer->swapchain, UINT64_MAX, frame->image_available,
                                                VK_NULL_HANDLE, &renderer->image_index);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            renderer->swapchain_is_outdated = true;
            continue;
        }
        vulkanCheck(result, "vkAcquireNextImageKHR");
        return frame->amplitudes;
    }
    return nullptr;
}

void rendererEndFrame(Renderer* renderer, const RenderSettings* settings, CapturedImage* capture) {
    FrameResources* frame = &renderer->frames[renderer->frame_index];
    VkCommandBuffer commands = frame->command_buffer;
    VkExtent2D extent = renderer->swapchain_extent;

    vulkanCheck(vkResetFences(renderer->device, 1, &frame->finished), "vkResetFences");
    vulkanCheck(vkResetCommandPool(renderer->device, frame->command_pool, 0), "vkResetCommandPool");
    VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vulkanCheck(vkBeginCommandBuffer(commands, &begin_info), "vkBeginCommandBuffer");
    if (renderer->record_start) renderer->record_start(renderer->record_data, commands, renderer->frame_index);

    // The window could have changed of size since the settings were computed
    float left = fminf(fmaxf(settings->viewport_x, 0.0f), (float)extent.width - 1.0f);
    float top = fminf(fmaxf(settings->viewport_y, 0.0f), (float)extent.height - 1.0f);
    float width = fmaxf(fminf(settings->viewport_width, (float)extent.width - left), 1.0f);
    float height = fmaxf(fminf(settings->viewport_height, (float)extent.height - top), 1.0f);

    GridPushConstants push_constants = {};
    push_constants.grid_size = settings->grid_size;
    push_constants.amplitude_range = settings->amplitude_range;
    push_constants.palette = (uint32_t)settings->palette;
    push_constants.color_curvature = settings->color_curvature;
    push_constants.shown_lines = (uint32_t)settings->field_lines_enabled | (uint32_t)settings->equipotentials_enabled << 1;
    push_constants.line_shift = settings->line_shift;
    if (settings->view_mode == VIEW_MODE_3D) {
        push_constants.view_projection = cameraViewProjection(&settings->camera, width / height);
        push_constants.height_scale = settings->height_scale;
        push_constants.camera_position = settings->camera.position;
        push_constants.solid_height = settings->solid_height;
        push_constants.light_strength = settings->light_strength;
        push_constants.ambient_occlusion_strength = settings->ambient_occlusion_strength;
        push_constants.vertices_per_occlusion = (settings->grid_size + MAX_OCCLUSION_SIZE - 1) / MAX_OCCLUSION_SIZE;
        push_constants.occlusion_size = (settings->grid_size - 2 + push_constants.vertices_per_occlusion) / push_constants.vertices_per_occlusion + 1;
    } else {
        push_constants.view_projection = topDownViewProjection(&settings->top_down_view, width, height);
    }
    vkCmdPushConstants(commands, renderer->pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push_constants), &push_constants);

    // Ambient occlusion
    if (push_constants.ambient_occlusion_strength > 0.0f) {
        // The previous frame could still be reading the buffers
        VkMemoryBarrier2 barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        VkDependencyInfo dependency = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(commands, &dependency);

        const uint32_t group_count = (push_constants.occlusion_size + 7) / 8; // groups of 8x8 points
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, renderer->pipeline_layout, 0, 1, &frame->descriptor_set, 0, nullptr);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, renderer->occlusion_heights_pipeline);
        vkCmdDispatch(commands, group_count, group_count, 1);

        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        vkCmdPipelineBarrier2(commands, &dependency);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, renderer->occlusion_pipeline);
        vkCmdDispatch(commands, group_count, group_count, 1);

        barrier.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        vkCmdPipelineBarrier2(commands, &dependency);
    }

    // Transition the attachments, discarding their previous contents
    {
        VkImageMemoryBarrier2 barriers[3] = {};
        for (VkImageMemoryBarrier2& barrier : barriers) {
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        barriers[0].image = renderer->swapchain_images[renderer->image_index];
        barriers[0].srcAccessMask = 0;
        barriers[1].image = renderer->color_image;
        barriers[2].image = renderer->depth_image;
        barriers[2].srcStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        barriers[2].srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barriers[2].dstStageMask = barriers[2].srcStageMask;
        barriers[2].dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        barriers[2].newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        barriers[2].subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;

        VkDependencyInfo dependency = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = ARRAY_COUNT(barriers);
        dependency.pImageMemoryBarriers = barriers;
        vkCmdPipelineBarrier2(commands, &dependency);
    }

    // Draw
    {
        VkRenderingAttachmentInfo color_attachment = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color_attachment.imageView = renderer->color_view;
        color_attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_attachment.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        color_attachment.resolveImageView = renderer->swapchain_views[renderer->image_index];
        color_attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color_attachment.clearValue.color = {{0.085f, 0.09f, 0.105f, 1.0f}};
        VkRenderingAttachmentInfo depth_attachment = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth_attachment.imageView = renderer->depth_view;
        depth_attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth_attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth_attachment.clearValue.depthStencil.depth = 1.0f;
        VkRenderingInfo rendering_info = {VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering_info.renderArea.extent = extent;
        rendering_info.layerCount = 1;
        rendering_info.colorAttachmentCount = 1;
        rendering_info.pColorAttachments = &color_attachment;
        rendering_info.pDepthAttachment = &depth_attachment;
        vkCmdBeginRendering(commands, &rendering_info);

        VkViewport viewport = {left, top, width, height, 0.0f, 1.0f};
        VkRect2D scissor = {{(int32_t)left, (int32_t)top}, {(uint32_t)width, (uint32_t)height}};
        vkCmdSetViewport(commands, 0, 1, &viewport);
        vkCmdSetScissor(commands, 0, 1, &scissor);

        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer->pipeline);
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, renderer->pipeline_layout, 0, 1, &frame->descriptor_set, 0, nullptr);

        // The cost of the mesh is mostly its number of triangles, so vertices are
        // skipped in the blocks where they are closer than a pixel
        const float max_pixels_between_vertices = 1.0f;
        const float spacing = 2.0f / (float)settings->grid_size;
        const float max_height = push_constants.height_scale * settings->max_amplitude;
        const int blocks_per_side = ((int)settings->grid_size - 2) / BLOCK_SIZE + 1;
        uint8_t levels[MAX_BLOCKS_PER_SIDE + 2][MAX_BLOCKS_PER_SIDE + 2] = {}; // with a border
        bool is_visible[MAX_BLOCKS_PER_SIDE][MAX_BLOCKS_PER_SIDE];
        for (int row = 0; row < blocks_per_side; row++) {
            for (int column = 0; column < blocks_per_side; column++) {
                Vector3 low = {((float)(column * BLOCK_SIZE) + 0.5f) * spacing - 1.0f, ((float)(row * BLOCK_SIZE) + 0.5f) * spacing - 1.0f, -max_height};
                Vector3 high = {fminf(low.x + BLOCK_SIZE * spacing, 1.0f), fminf(low.y + BLOCK_SIZE * spacing, 1.0f), fmaxf(max_height, push_constants.solid_height)};

                float pixels_between_vertices;
                if (settings->view_mode == VIEW_MODE_3D) {
                    const Camera* camera = &settings->camera;
                    float x = camera->position.x - fminf(fmaxf(camera->position.x, low.x), high.x);
                    float y = camera->position.y - fminf(fmaxf(camera->position.y, low.y), high.y);
                    float z = camera->position.z - fminf(fmaxf(camera->position.z, low.z), high.z);
                    float distance = fmaxf(sqrtf(x * x + y * y + z * z), 1e-6f);
                    pixels_between_vertices = spacing * 0.5f * height / (tanf(0.5f * camera->vertical_field_of_view) * distance);
                } else {
                    pixels_between_vertices = spacing * topDownPixelsPerUnit(&settings->top_down_view, width, height);
                }
                int level = 0;
                while (level < 3 && pixels_between_vertices * (float)(2 << level) <= max_pixels_between_vertices) level++;
                levels[row + 1][column + 1] = (uint8_t)level;

                // Not visible if all the corners are at the wrong side of a plane
                int outside_counts[5] = {};
                for (int i = 0; i < 8; i++) {
                    float corner[3] = {i & 1 ? high.x : low.x, i & 2 ? high.y : low.y, i & 4 ? high.z : low.z};
                    float clip[4];
                    for (int j = 0; j < 4; j++) {
                        const float (*matrix)[4] = push_constants.view_projection.elements;
                        clip[j] = matrix[0][j] * corner[0] + matrix[1][j] * corner[1] + matrix[2][j] * corner[2] + matrix[3][j];
                    }
                    outside_counts[0] += clip[0] < -clip[3];
                    outside_counts[1] += clip[0] > clip[3];
                    outside_counts[2] += clip[1] < -clip[3];
                    outside_counts[3] += clip[1] > clip[3];
                    outside_counts[4] += clip[2] < 0.0f;
                }
                is_visible[row][column] = true;
                for (int count : outside_counts) is_visible[row][column] = is_visible[row][column] && count < 8;
            }
        }
        for (int row = 0; row < blocks_per_side; row++) {
            for (int column = 0; column < blocks_per_side; column++) {
                if (!is_visible[row][column]) continue;
                uint32_t level = levels[row + 1][column + 1];
                uint32_t first_instance = (uint32_t)(row * blocks_per_side + column) << 6 | level << 18
                    | (uint32_t)levels[row + 1][column] << 20 | (uint32_t)levels[row + 1][column + 2] << 22
                    | (uint32_t)levels[row][column + 1] << 24 | (uint32_t)levels[row + 2][column + 1] << 26;
                uint32_t quads_per_side = BLOCK_SIZE >> level;
                vkCmdDraw(commands, (quads_per_side + 1) * 2, quads_per_side, 0, first_instance);
            }
        }

        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commands);
        vkCmdEndRendering(commands);
    }

    {
        VkImageMemoryBarrier2 barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = renderer->swapchain_images[renderer->image_index];
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dependency = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(commands, &dependency);
    }
    if (capture && renderer->can_capture) {
        VkImageMemoryBarrier2 barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = renderer->swapchain_images[renderer->image_index];
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo dependency = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.imageMemoryBarrierCount = 1;
        dependency.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(commands, &dependency);

        VkBufferImageCopy region = {};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(commands, barrier.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, renderer->capture_buffer, 1, &region);

        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        barrier.dstAccessMask = 0;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkMemoryBarrier2 copy_barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        copy_barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        copy_barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        copy_barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        copy_barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &copy_barrier;
        vkCmdPipelineBarrier2(commands, &dependency);
    }
    if (renderer->record_end) renderer->record_end(renderer->record_data, commands, renderer->frame_index);
    vulkanCheck(vkEndCommandBuffer(commands), "vkEndCommandBuffer");

    // Submit and present
    {
        VkSemaphoreSubmitInfo wait_info = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        wait_info.semaphore = frame->image_available;
        wait_info.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSemaphoreSubmitInfo signal_info = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        signal_info.semaphore = renderer->render_finished[renderer->image_index];
        signal_info.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
        VkCommandBufferSubmitInfo command_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        command_info.commandBuffer = commands;
        VkSubmitInfo2 submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submit_info.waitSemaphoreInfoCount = 1;
        submit_info.pWaitSemaphoreInfos = &wait_info;
        submit_info.commandBufferInfoCount = 1;
        submit_info.pCommandBufferInfos = &command_info;
        submit_info.signalSemaphoreInfoCount = 1;
        submit_info.pSignalSemaphoreInfos = &signal_info;
        vulkanCheck(vkQueueSubmit2(renderer->queue, 1, &submit_info, frame->finished), "vkQueueSubmit2");

        VkPresentInfoKHR present_info = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        present_info.waitSemaphoreCount = 1;
        present_info.pWaitSemaphores = &renderer->render_finished[renderer->image_index];
        present_info.swapchainCount = 1;
        present_info.pSwapchains = &renderer->swapchain;
        present_info.pImageIndices = &renderer->image_index;
        VkResult result = vkQueuePresentKHR(renderer->queue, &present_info);
        if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
            renderer->swapchain_is_outdated = true;
        } else {
            vulkanCheck(result, "vkQueuePresentKHR");
        }
    }
    if (capture) {
        *capture = {};
        if (renderer->can_capture) {
            vulkanCheck(vkWaitForFences(renderer->device, 1, &frame->finished, VK_TRUE, UINT64_MAX), "vkWaitForFences");
            *capture = {renderer->captured_pixels, (int)extent.width, (int)extent.height, renderer->surface_format.format == VK_FORMAT_B8G8R8A8_UNORM};
        }
    }
    renderer->frame_index = (renderer->frame_index + 1) % MAX_FRAMES_IN_FLIGHT;
}

void rendererShutdown(Renderer* renderer) {
    VkDevice device = renderer->device;
    vkDeviceWaitIdle(device);
    ImGui_ImplVulkan_Shutdown();
    for (FrameResources& frame : renderer->frames) {
        vkDestroyCommandPool(device, frame.command_pool, nullptr);
        vkDestroySemaphore(device, frame.image_available, nullptr);
        vkDestroyFence(device, frame.finished, nullptr);
        vkDestroyBuffer(device, frame.amplitude_buffer, nullptr);
        vkDestroyBuffer(device, frame.phase_buffer, nullptr);
    }
    vkDestroyBuffer(device, renderer->capture_buffer, nullptr);
    vkFreeMemory(device, renderer->capture_memory, nullptr);
    vkDestroyBuffer(device, renderer->occlusion_heights_buffer, nullptr);
    vkDestroyBuffer(device, renderer->occlusion_buffer, nullptr);
    vkDestroyPipeline(device, renderer->pipeline, nullptr);
    vkDestroyPipeline(device, renderer->occlusion_heights_pipeline, nullptr);
    vkDestroyPipeline(device, renderer->occlusion_pipeline, nullptr);
    vkDestroyPipelineLayout(device, renderer->pipeline_layout, nullptr);
    vkDestroyDescriptorPool(device, renderer->descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(device, renderer->descriptor_set_layout, nullptr);
    vkDestroyImageView(device, renderer->color_view, nullptr);
    vkDestroyImageView(device, renderer->depth_view, nullptr);
    vkDestroyImage(device, renderer->color_image, nullptr);
    vkDestroyImage(device, renderer->depth_image, nullptr);
    vkFreeMemory(device, renderer->attachment_memory, nullptr);
    vkFreeMemory(device, renderer->amplitude_memory, nullptr);
    vkFreeMemory(device, renderer->occlusion_memory, nullptr);
    destroySwapchainImageResources(renderer);
    vkDestroySwapchainKHR(device, renderer->swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroySurfaceKHR(renderer->instance, renderer->surface, nullptr);
    if (renderer->debug_messenger) {
        PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger =
            (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(renderer->instance, "vkDestroyDebugUtilsMessengerEXT");
        destroy_messenger(renderer->instance, renderer->debug_messenger, nullptr);
    }
    vkDestroyInstance(renderer->instance, nullptr);
    *renderer = {};
}
