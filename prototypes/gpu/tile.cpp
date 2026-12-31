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

#include <stdlib.h>

struct BlockInfo { float coefficient; int mixed; };
struct MixedCell { float neighbors[4]; float diagonal, damping, source; int condition; float corners[4]; };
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

static int blockOutside(int block, int blocks_per_side) { return block < 0 ? -1 - block : block >= blocks_per_side ? 2 * blocks_per_side - 1 - block : block; }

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
    {
        const int closed = sceneAddBoundaryCondition(&scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "closed_edge"});
        for (int& condition : scene.edge_conditions) {
            const BoundaryType type = scene.boundary_conditions[condition].type;
            if (type == BOUNDARY_ABSORBING || type == BOUNDARY_PERIODIC) condition = closed;
        }
        int kept = 0;
        for (int i = 0; i < scene.pulse_count; i++) if (scene.pulses[i].angular_frequency == 0.0 && !scene.pulses[i].is_charge) scene.pulses[kept++] = scene.pulses[i];
        for (int i = kept; i < scene.pulse_count; i++) scene.pulses[i] = {};
        scene.pulse_count = kept;
        if (kept == 0) sceneAddPulse(&scene, {-0.6, -0.7}, 0.08, 1.0);
        for (int i = 0; i < scene.shape_count; i++) scene.shapes[i].motion = {};
    }
    if (!simulationInitialize(&simulation, &arena, &scratch, &pool, 8, &scene, n, 16, error, sizeof(error))) fatalError("%s", error);
    const bool has_slopes = simulation.has_slope_jumps;

    // The equation of every cell. Cells without fluid have zeros
    float* coefficients = memoryArenaPushArray<float>(&arena, cell_count); // of the regular ones
    int* irregular_of = memoryArenaPushArray<int>(&arena, cell_count);     // index plus 1
    for (int row = 1; row <= n; row++) {
        for (int run = simulation.row_first_run[row]; run < simulation.row_end_run[row]; run++) {
            const RegularRun* regular = &simulation.regular_runs[run];
            for (int i = 0; i < regular->cell_count; i++) coefficients[(size_t)(row - 1) * n + regular->first_cell + i - row * simulation.stride - 1] = regular->coefficient;
        }
        for (int i = simulation.row_first_irregular[row]; i < simulation.row_end_irregular[row]; i++) {
            const IrregularCell* irregular = &simulation.irregular_cells[i];
            const int column = irregular->cell - row * simulation.stride - 1;
            const size_t cell = (size_t)(row - 1) * n + column;
            // Next to a closed edge, a cell is a regular one whose neighbor outside is its own mirror image
            const bool is_outside[4] = {column == 0, column == n - 1, row == 1, row == n};
            int inside_count = 0;
            float coefficient = 0.0f;
            for (int j = 0; j < 4; j++) if (!is_outside[j]) { inside_count++; coefficient = irregular->neighbor_coefficients[j]; }
            bool is_regular = inside_count < 4 && irregular->source_count == 0 && irregular->damping == (Real)simulation.damping
                && fabsf(irregular->diagonal - (float)inside_count * coefficient) <= 1e-6f * irregular->diagonal;
            for (int j = 0; j < 4; j++) is_regular = is_regular && fabsf(irregular->neighbor_coefficients[j] - (is_outside[j] ? 0.0f : coefficient)) <= 1e-6f * coefficient && irregular->corner_coefficients[j] == 0.0f;
            if (is_regular) coefficients[cell] = coefficient;
            else irregular_of[cell] = i + 1;
        }
    }

    const int blocks_per_side = n / 4;
    createDevice();
    Buffer blocks = createBuffer((size_t)blocks_per_side * blocks_per_side * sizeof(BlockInfo));
    MixedCell* mixed_cells = memoryArenaPushArrayUncleared<MixedCell>(&arena, cell_count);
    int mixed_count = 0;
    bool* is_solid = memoryArenaPushArray<bool>(&arena, (size_t)blocks_per_side * blocks_per_side);
    for (int block = 0; block < blocks_per_side * blocks_per_side; block++) {
        const size_t first = (size_t)(block / blocks_per_side) * 4 * n + block % blocks_per_side * 4;
        BlockInfo* info = (BlockInfo*)blocks.data + block;
        *info = {coefficients[first], -1};
        bool is_uniform = true;
        for (int k = 0; k < 16; k++) {
            const size_t cell = first + (size_t)(k / 4) * n + k % 4;
            is_uniform = is_uniform && irregular_of[cell] == 0 && coefficients[cell] == info->coefficient;
        }
        is_solid[block] = is_uniform && info->coefficient == 0.0f;
        if (is_uniform) continue;
        info->mixed = mixed_count;
        for (int k = 0; k < 16; k++) {
            const size_t cell = first + (size_t)(k / 4) * n + k % 4;
            MixedCell* mixed = &mixed_cells[mixed_count++];
            const float c = coefficients[cell];
            *mixed = {{c, c, c, c}, 4.0f * c, c > 0.0f ? (float)simulation.damping : 0.0f, 0.0f, -1, {}};
            if (irregular_of[cell] == 0) continue;
            const IrregularCell* irregular = &simulation.irregular_cells[irregular_of[cell] - 1];
            memcpy(mixed->neighbors, irregular->neighbor_coefficients, sizeof(mixed->neighbors));
            memcpy(mixed->corners, irregular->corner_coefficients, sizeof(mixed->corners));
            mixed->diagonal = irregular->diagonal;
            mixed->damping = irregular->damping;
            for (int i = 0; i < irregular->source_count; i++) {
                const BoundarySource* source = &simulation.sources[irregular->first_source + i];
                const BoundaryCondition* condition = &simulation.boundary_conditions[source->boundary_condition];
                if (source->coefficient == 0.0 || (condition->offset == 0.0 && condition->amplitude == 0.0)) continue;
                if (mixed->condition >= 0 && mixed->condition != source->boundary_condition) fatalError("a cell has two walls that oscillate, the prototype doesn't have that");
                mixed->condition = source->boundary_condition;
                mixed->source += (float)source->coefficient;
            }
        }
    }
    const size_t mixed_size = has_slopes ? sizeof(MixedCell) : offsetof(MixedCell, corners);
    Buffer mixed = createBuffer(mixed_count * mixed_size);
    for (int i = 0; i < mixed_count; i++) memcpy((uint8_t*)mixed.data + i * mixed_size, &mixed_cells[i], mixed_size);

    // Tiles without boundaries first, and then the ones with them
    const int border = 4 * steps_per_pass, inner = tile_size - 2 * border, tiles_per_side = (n + inner - 1) / inner;
    Buffer tiles = createBuffer((size_t)tiles_per_side * tiles_per_side * 4);
    int tile_counts[2] = {}, tile_count = 0;
    for (int kind = 0; kind < 2; kind++) {
        for (int tile = 0; tile < tiles_per_side * tiles_per_side; tile++) {
            const int column = tile % tiles_per_side, row = tile / tiles_per_side;
            const int first_column = (column * inner - border) / 4, first_row = (row * inner - border) / 4;
            bool has_fluid = false, has_mixed = false;
            for (int i = 0; i < tile_size / 4; i++) {
                for (int j = 0; j < tile_size / 4; j++) {
                    const int y = first_row + i, x = first_column + j;
                    if (blockOutside(x, blocks_per_side) < 0 || blockOutside(y, blocks_per_side) < 0) continue; // far outside, not needed
                    const int block = blockOutside(y, blocks_per_side) * blocks_per_side + blockOutside(x, blocks_per_side);
                    const bool is_inner = i >= steps_per_pass && i < tile_size / 4 - steps_per_pass && j >= steps_per_pass && j < tile_size / 4 - steps_per_pass;
                    has_fluid = has_fluid || (is_inner && x < blocks_per_side && y < blocks_per_side && !is_solid[block]);
                    has_mixed = has_mixed || ((BlockInfo*)blocks.data)[block].mixed >= 0;
                }
            }
            if (!has_fluid || has_mixed != (kind == 1)) continue;
            ((uint32_t*)tiles.data)[tile_count++] = (uint32_t)column | (uint32_t)row << 16;
            tile_counts[kind]++;
        }
    }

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

    // The start
    for (int block = 0; block < blocks_per_side * blocks_per_side; block++) {
        float u[16], v[16], most[2] = {1e-30f, 1e-30f};
        for (int k = 0; k < 16; k++) {
            const int row = block / blocks_per_side * 4 + k / 4, column = block % blocks_per_side * 4 + k % 4, cell = simulationCell(&simulation, column, row);
            u[k] = simulation.fields.displacement[cell];
            v[k] = simulation.fields.velocity[cell];
            most[0] = fmaxf(most[0], fabsf(u[k]));
            most[1] = fmaxf(most[1], fabsf(v[k]));
            if (format == 0) {
                float* result = (float*)fields[0].data + 2 * ((size_t)row * n + column);
                result[0] = u[k];
                result[1] = v[k];
            }
        }
        if (format != 2) continue;
        uint32_t* result = (uint32_t*)fields[0].data + (size_t)block * 18;
        memcpy(result, most, sizeof(most));
        for (int k = 0; k < 16; k++) result[2 + k] = ((uint32_t)lrintf(u[k] / most[0] * 32767.0f) & 0xffff) | (uint32_t)lrintf(v[k] / most[1] * 32767.0f) << 16;
    }

    const double time_step = simulation.time_step;
    double time = 0.0;
    int current = 0;
    auto run = [&](int pass_count) { // returns the milliseconds
        for (int stage = 0; stage < pass_count * 4 * steps_per_pass; stage++) {
            for (int i = 0; i < simulation.boundary_condition_count; i++) {
                const BoundaryCondition* condition = &simulation.boundary_conditions[i];
                double value = condition->offset;
                for (int moment = 0; moment < 3; moment++) {
                    value += STAGE_WEIGHTS[stage % 4][moment] * condition->amplitude * sin(condition->angular_frequency * (time + (stage / 4 + 0.5 * moment) * time_step) + condition->phase * M_PI / 180.0);
                }
                ((float*)values.data)[stage * MAX_BOUNDARY_CONDITIONS + i] = (float)value;
            }
        }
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
