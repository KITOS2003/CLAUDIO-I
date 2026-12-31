// Prototype of the time steps in the graphics card, compared with the processor. See run.sh for the arguments.
//
// It has closed edges, obstacles, lenses and oscillating walls. What it doesn't have is taken out of the scenes: absorbing
// and periodic edges are closed, and there are no beams, charges nor motions.
#include <vulkan/vulkan.h>

#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"
#include "../prototypes/gpu/gpu_tables.cpp"

#include <stdlib.h>

struct Constants { int n; float time_step, damping; int first_tile, first_stage; };
struct Buffer { VkBuffer buffer; void* data; };

static const int MAX_PASSES = 200; // in each command buffer
static const int BINDINGS = 6;

static VkDevice device;
static VkQueue queue;
static VkPhysicalDeviceProperties properties;
static VkPhysicalDeviceMemoryProperties memory_properties;
static VkDescriptorSetLayout set_layout;
static VkPipelineLayout pipeline_layout;
static VkCommandBuffer commands;
static VkQueryPool queries;

static double seconds() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) fatalError("%s: %d", what, result);
}

static void createDevice() {
    VkApplicationInfo application = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    VkInstance instance;
    check(vkCreateInstance(&instance_info, nullptr, &instance), "vkCreateInstance");
    VkPhysicalDevice devices[8], physical_device = nullptr;
    uint32_t count = 8;
    vkEnumeratePhysicalDevices(instance, &count, devices);
    for (uint32_t i = 0; i < count && !physical_device; i++) {
        vkGetPhysicalDeviceProperties(devices[i], &properties);
        if (properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) physical_device = devices[i];
    }
    if (!physical_device) fatalError("there is no graphics device");
    vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueCount = 1; // of the first family, that here can do everything
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    check(vkCreateDevice(physical_device, &device_info, nullptr, &device), "vkCreateDevice");
    vkGetDeviceQueue(device, 0, 0, &queue);

    VkDescriptorSetLayoutBinding bindings[BINDINGS] = {};
    for (int i = 0; i < BINDINGS; i++) bindings[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_info.bindingCount = BINDINGS;
    set_info.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout), "vkCreateDescriptorSetLayout");
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Constants)};
    VkPipelineLayoutCreateInfo layout_info = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout), "vkCreatePipelineLayout");
    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    check(vkCreateCommandPool(device, &pool_info, nullptr, &pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate_info.commandPool = pool;
    allocate_info.commandBufferCount = 1;
    check(vkAllocateCommandBuffers(device, &allocate_info, &commands), "vkAllocateCommandBuffers");
    VkQueryPoolCreateInfo query_info = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = 2;
    check(vkCreateQueryPool(device, &query_info, nullptr, &queries), "vkCreateQueryPool");
}

// In memory of the graphics device that the processor also sees. On cards that would need a copy
static Buffer createBuffer(size_t size) {
    Buffer result;
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size > 64 ? size : 64;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    check(vkCreateBuffer(device, &info, nullptr, &result.buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(device, result.buffer, &requirements);
    const VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    while (type < memory_properties.memoryTypeCount && (!(requirements.memoryTypeBits >> type & 1) || (memory_properties.memoryTypes[type].propertyFlags & 0xff) != wanted)) type++;
    VkMemoryAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, requirements.size, type};
    VkDeviceMemory memory;
    check(vkAllocateMemory(device, &allocate_info, nullptr, &memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device, result.buffer, memory, 0), "vkBindBufferMemory");
    check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &result.data), "vkMapMemory");
    memset(result.data, 0, info.size);
    return result;
}

static VkPipeline createPipeline(const char* path) {
    static uint32_t code[1 << 20];
    FILE* file = fopen(path, "rb");
    if (!file) fatalError("%s is missing", path);
    VkShaderModuleCreateInfo module_info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = fread(code, 1, sizeof(code), file);
    module_info.pCode = code;
    fclose(file);
    VkComputePipelineCreateInfo info = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.pName = "main";
    info.layout = pipeline_layout;
    check(vkCreateShaderModule(device, &module_info, nullptr, &info.stage.module), "vkCreateShaderModule");
    VkPipeline pipeline;
    check(vkCreateComputePipelines(device, nullptr, 1, &info, nullptr, &pipeline), "vkCreateComputePipelines");
    return pipeline;
}

int main(int argument_count, char** arguments) {
    if (argument_count != 5) fatalError("see run.sh");
    const char* scene_path = arguments[1];
    const int n = atoi(arguments[2]), compared_steps = atoi(arguments[3]);
    int tile_size, steps_per_pass, format, loads_once;
    if (sscanf(arguments[4], "%d_%d_%d_%d", &tile_size, &steps_per_pass, &format, &loads_once) != 4) fatalError("wrong variant");
    if (n % 4 != 0 || compared_steps % 12 != 0) fatalError("cells must be multiple of 4, and steps of 12");

    const size_t scratch_size = simulationScratchSize(n), cell_count = (size_t)n * n;
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(n, 16) + scratch_size + cell_count * (16 + sizeof(MixedCell)) + (100 << 20));
    MemoryArena scratch = memoryArenaSplit(&arena, scratch_size);
    static ThreadPool pool;
    threadPoolInitialize(&pool, &arena, 16);
    pool.pins_threads = true;
    static Scene scene;
    static Simulation simulation;
    char error[256];
    if (!sceneFileLoad(&scene, scene_path, &scratch, error, sizeof(error))) fatalError("%s", error);
    gpuSimplifyScene(&scene);
    if (!simulationInitialize(&simulation, &arena, &scratch, &pool, 8, &scene, n, 16, error, sizeof(error))) fatalError("%s", error);
    GpuTables tables;
    if (!gpuBuildTables(&tables, &simulation, &arena, tile_size, steps_per_pass)) fatalError("the prototype can't do this scene");
    const bool has_slopes = tables.has_slopes;
    const int* tile_counts = tables.tile_counts;
    const int blocks_per_side = n / 4, tiles_per_side = tables.tiles_per_side, tile_count = tile_counts[0] + tile_counts[1];

    createDevice();
    Buffer blocks = createBuffer((size_t)blocks_per_side * blocks_per_side * sizeof(BlockInfo));
    memcpy(blocks.data, tables.blocks, (size_t)blocks_per_side * blocks_per_side * sizeof(BlockInfo));
    const size_t mixed_size = has_slopes ? sizeof(MixedCell) : offsetof(MixedCell, corners);
    Buffer mixed = createBuffer(tables.mixed_count * mixed_size);
    for (int i = 0; i < tables.mixed_count; i++) memcpy((uint8_t*)mixed.data + i * mixed_size, &tables.mixed_cells[i], mixed_size);
    Buffer tiles = createBuffer((size_t)tile_count * 4);
    memcpy(tiles.data, tables.tiles, (size_t)tile_count * 4);
    Buffer fields[2], values = createBuffer((size_t)MAX_PASSES * 4 * steps_per_pass * MAX_BOUNDARY_CONDITIONS * sizeof(float));
    for (Buffer& field : fields) field = createBuffer(cell_count * 8);
    VkDescriptorSet sets[2];
    {
        VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * BINDINGS};
        VkDescriptorPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = 2;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        VkDescriptorPool descriptor_pool;
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        const VkDescriptorSetLayout layouts[2] = {set_layout, set_layout};
        VkDescriptorSetAllocateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptor_pool, 2, layouts};
        check(vkAllocateDescriptorSets(device, &info, sets), "vkAllocateDescriptorSets");
        for (int i = 0; i < 2; i++) {
            const VkBuffer buffers[BINDINGS] = {fields[i].buffer, fields[1 - i].buffer, blocks.buffer, mixed.buffer, tiles.buffer, values.buffer};
            for (int j = 0; j < BINDINGS; j++) {
                VkDescriptorBufferInfo buffer_info = {buffers[j], 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[i], (uint32_t)j, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &buffer_info, nullptr};
                vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
            }
        }
    }
    VkPipeline pipelines[2];
    for (int kind = 0; kind < 2; kind++) {
        char path[128];
        snprintf(path, sizeof(path), "build/gpu_prototype/tile_%d_%d_%d_%d_%d_%d.spv", tile_size, steps_per_pass, format, kind, kind && has_slopes, kind && loads_once);
        pipelines[kind] = createPipeline(path);
    }

    gpuPackFields(&simulation, format, fields[0].data);

    const double time_step = simulation.time_step;
    double time = 0.0;
    int current = 0;
    auto run = [&](int pass_count) { // returns the milliseconds
        gpuBoundaryValues(&simulation, time, time_step, pass_count * 4 * steps_per_pass, (float*)values.data);
        time += pass_count * steps_per_pass * time_step;
        VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(commands, &begin_info), "vkBeginCommandBuffer");
        vkCmdResetQueryPool(commands, queries, 0, 2);
        vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 0);
        for (int pass = 0; pass < pass_count; pass++) {
            vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &sets[current], 0, nullptr);
            for (int kind = 0; kind < 2; kind++) {
                if (tile_counts[kind] == 0) continue;
                const Constants constants = {n, (float)time_step, (float)simulation.damping, kind * tile_counts[0], pass * 4 * steps_per_pass};
                vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[kind]);
                vkCmdPushConstants(commands, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
                vkCmdDispatch(commands, (uint32_t)tile_counts[kind], 1, 1);
            }
            VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
            current ^= 1;
        }
        vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, queries, 1);
        check(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
        VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit_info.commandBufferCount = 1;
        submit_info.pCommandBuffers = &commands;
        check(vkQueueSubmit(queue, 1, &submit_info, nullptr), "vkQueueSubmit");
        check(vkQueueWaitIdle(queue), "vkQueueWaitIdle");
        uint64_t times[2];
        check(vkGetQueryPoolResults(device, queries, 0, 2, sizeof(times), times, sizeof(times[0]), VK_QUERY_RESULT_64_BIT), "vkGetQueryPoolResults");
        return (double)(times[1] - times[0]) * properties.limits.timestampPeriod * 1e-6;
    };

    const char* name = strrchr(scene_path, '/') ? strrchr(scene_path, '/') + 1 : scene_path;
    printf("%-22s %4d %s, tiles: %4d plain %4d mixed %4d solid | ", name, n, arguments[4], tile_counts[0], tile_counts[1], tiles_per_side * tiles_per_side - tile_count);
    if (compared_steps > 0) {
        for (int passes = compared_steps / steps_per_pass; passes > 0; passes -= 20) run(passes < 20 ? passes : 20);
        for (int step = 0; step < compared_steps;) step += simulationAdvance(&simulation, &pool, 8, time_step, compared_steps - step, INFINITY);
        double errors[2] = {}, norms[2] = {};
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                float result[2];
                if (format == 2) {
                    const uint32_t* block = (const uint32_t*)fields[current].data + ((size_t)(row / 4) * blocks_per_side + column / 4) * 18;
                    const uint32_t bits = block[2 + row % 4 * 4 + column % 4];
                    memcpy(result, block, sizeof(result));
                    result[0] *= (float)(int16_t)(bits & 0xffff) / 32767.0f;
                    result[1] *= (float)(int16_t)(bits >> 16) / 32767.0f;
                } else memcpy(result, (const float*)fields[current].data + 2 * ((size_t)row * n + column), sizeof(result));
                const int cell = simulationCell(&simulation, column, row);
                const double expected[2] = {simulation.fields.displacement[cell], simulation.fields.velocity[cell]};
                for (int i = 0; i < 2; i++) {
                    errors[i] += (result[i] - expected[i]) * (result[i] - expected[i]);
                    norms[i] += expected[i] * expected[i];
                }
            }
        }
        printf("difference after %d steps: u %.1e v %.1e\n", compared_steps, sqrt(errors[0] / norms[0]), sqrt(errors[1] / norms[1]));
        return 0;
    }
    auto median = [](double* values) {
        for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) if (values[j] < values[i]) { double t = values[i]; values[i] = values[j]; values[j] = t; }
        return values[2];
    };
    double graphics[5], processor[5];
    int passes = (int)(50.0 / (run(4) / 4.0)) & ~1;
    passes = passes < 4 ? 4 : passes > MAX_PASSES ? MAX_PASSES : passes;
    run(passes);
    for (double& result : graphics) result = run(passes) / (passes * steps_per_pass);
    simulationAdvance(&simulation, &pool, 8, time_step, 4, INFINITY);
    for (double& result : processor) {
        const double start = seconds();
        const int steps = simulationAdvance(&simulation, &pool, 8, time_step, 1 << 30, 0.05);
        result = (seconds() - start) / steps * 1e3;
    }
    const double graphics_time = median(graphics), processor_time = median(processor);
    printf("ms per step: graphics %.3f, processor %.3f (%.2fx)\n", graphics_time, processor_time, processor_time / graphics_time);
}
