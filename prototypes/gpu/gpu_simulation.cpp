// The simulation in the graphics card inside the program, with --gpu-prototype. The commands go in the ones of each frame,
// before drawing. The simulation of the processor gives the start and the cells, and then it stays there.

#include "gpu_tables.cpp"

#include "gpu_32_plain.spirv.h"
#include "gpu_32_mixed.spirv.h"
#include "gpu_32_slopes.spirv.h"
#include "gpu_32_vertices.spirv.h"
#include "gpu_16_plain.spirv.h"
#include "gpu_16_mixed.spirv.h"
#include "gpu_16_slopes.spirv.h"
#include "gpu_16_vertices.spirv.h"

const int GPU_TILE_SIZE = 64; // with the border
const int GPU_MAX_STEPS_PER_FRAME = 64;
const int GPU_MAX_STEPS_PER_PASS = 3;
const int GPU_BINDINGS = 8;

struct GpuBuffer { VkBuffer buffer; VkDeviceMemory memory; void* data; };
struct GpuConstants { int n; float time_step, damping; int first_tile, first_stage; };

struct GpuSimulation {
    Renderer* renderer;
    const Simulation* simulation;
    MemoryArena arena; // only for the tables
    int format, steps_per_pass;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool descriptor_pool;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipelines[3][GPU_MAX_STEPS_PER_PASS]; // plain, mixed and with slopes. For each number of steps
    VkPipeline vertices_pipeline;
    VkQueryPool queries; // 4 for each frame: start, after the steps, after the vertices, and end
    double query_period; // in milliseconds

    GpuBuffer fields[2], blocks, mixed, tiles;
    GpuBuffer values[MAX_FRAMES_IN_FLIGHT], max_amplitudes[MAX_FRAMES_IN_FLIGHT];
    VkDescriptorSet sets[MAX_FRAMES_IN_FLIGHT][2];
    bool has_started, has_slopes;
    int tile_counts[2];
    int current; // of the fields

    double time;
    int64_t step_count;
    int requested_steps; // for the next frame
    int64_t frame_versions[MAX_FRAMES_IN_FLIGHT]; // step_count of the amplitudes of each frame, -1 if they have to be written
    bool has_max_amplitude[MAX_FRAMES_IN_FLIGHT];
    int frame_steps[MAX_FRAMES_IN_FLIGHT]; // -1 if there are no times
    double step_milliseconds, other_milliseconds; // smooth, 0 if they are not known yet
};

static GpuBuffer gpuCreateBuffer(const Renderer* renderer, size_t size) {
    GpuBuffer result;
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size > 64 ? size : 64;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    vulkanCheck(vkCreateBuffer(renderer->device, &info, nullptr, &result.buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(renderer->device, result.buffer, &requirements);
    result.memory = allocateGpuMemory(renderer, requirements.size, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vulkanCheck(vkBindBufferMemory(renderer->device, result.buffer, result.memory, 0), "vkBindBufferMemory");
    vulkanCheck(vkMapMemory(renderer->device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.data), "vkMapMemory");
    return result;
}

static void gpuDestroyBuffer(const Renderer* renderer, GpuBuffer* buffer) {
    vkDestroyBuffer(renderer->device, buffer->buffer, nullptr);
    vkFreeMemory(renderer->device, buffer->memory, nullptr);
    *buffer = {};
}

static VkPipeline gpuCreatePipeline(const GpuSimulation* gpu, const uint32_t* code, size_t size, int step_count) {
    VkDevice device = gpu->renderer->device;
    VkShaderModuleCreateInfo module_info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = size;
    module_info.pCode = code;
    const VkSpecializationMapEntry entry = {0, 0, sizeof(int)};
    const VkSpecializationInfo specialization = {1, &entry, sizeof(int), &step_count};
    VkComputePipelineCreateInfo info = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.pName = "main";
    if (step_count > 0) info.stage.pSpecializationInfo = &specialization;
    info.layout = gpu->pipeline_layout;
    vulkanCheck(vkCreateShaderModule(device, &module_info, nullptr, &info.stage.module), "vkCreateShaderModule");
    VkPipeline pipeline;
    vulkanCheck(vkCreateComputePipelines(device, nullptr, 1, &info, nullptr, &pipeline), "vkCreateComputePipelines");
    vkDestroyShaderModule(device, info.stage.module, nullptr);
    return pipeline;
}

static void gpuBarrier(VkCommandBuffer commands) {
    const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(commands, stages, stages | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

static void gpuRecordStart(void* data, VkCommandBuffer commands, uint32_t frame) {
    GpuSimulation* gpu = (GpuSimulation*)data;
    if (!gpu->has_started) return;
    const uint32_t first_query = 4 * frame;
    // The frame that used the same resources has already finished
    uint64_t times[4];
    if (gpu->frame_steps[frame] >= 0 && vkGetQueryPoolResults(gpu->renderer->device, gpu->queries, first_query, 4, sizeof(times), times, sizeof(times[0]), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        auto update = [](double* smooth, double value) { *smooth = *smooth == 0.0 ? value : *smooth + 0.1 * (value - *smooth); };
        if (gpu->frame_steps[frame] > 0) update(&gpu->step_milliseconds, (double)(times[1] - times[0]) * gpu->query_period / gpu->frame_steps[frame]);
        update(&gpu->other_milliseconds, (double)(times[3] - times[1]) * gpu->query_period);
    }
    vkCmdResetQueryPool(commands, gpu->queries, first_query, 4);
    gpuBarrier(commands); // the previous frame could still be reading
    vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, gpu->queries, first_query);

    const int step_count = gpu->requested_steps, n = gpu->simulation->cells_per_side;
    gpu->requested_steps = 0;
    gpu->frame_steps[frame] = step_count;
    gpuBoundaryValues(gpu->simulation, gpu->time, gpu->simulation->time_step, 4 * step_count, (float*)gpu->values[frame].data);
    for (int step = 0; step < step_count;) {
        const int steps = step_count - step < gpu->steps_per_pass ? step_count - step : gpu->steps_per_pass;
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->pipeline_layout, 0, 1, &gpu->sets[frame][gpu->current], 0, nullptr);
        for (int kind = 0; kind < 2; kind++) {
            if (gpu->tile_counts[kind] == 0) continue;
            const GpuConstants constants = {n, (float)gpu->simulation->time_step, (float)gpu->simulation->damping, kind * gpu->tile_counts[0], 4 * step};
            vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->pipelines[kind == 1 && gpu->has_slopes ? 2 : kind][steps - 1]);
            vkCmdPushConstants(commands, gpu->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
            vkCmdDispatch(commands, (uint32_t)gpu->tile_counts[kind], 1, 1);
        }
        gpuBarrier(commands);
        gpu->current ^= 1;
        step += steps;
    }
    gpu->time += step_count * gpu->simulation->time_step;
    gpu->step_count += step_count;
    vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, gpu->queries, first_query + 1);

    if (gpu->frame_versions[frame] != gpu->step_count) {
        gpu->frame_versions[frame] = gpu->step_count;
        gpu->has_max_amplitude[frame] = true;
        *(uint32_t*)gpu->max_amplitudes[frame].data = 0;
        const GpuConstants constants = {n, 0.0f, 0.0f, 0, 0};
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->pipeline_layout, 0, 1, &gpu->sets[frame][gpu->current], 0, nullptr);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->vertices_pipeline);
        vkCmdPushConstants(commands, gpu->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
        vkCmdDispatch(commands, (uint32_t)(n + 31) / 32, (uint32_t)(n + 31) / 32, 1);
        gpuBarrier(commands);
    }
    vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, gpu->queries, first_query + 2);
}

static void gpuRecordEnd(void* data, VkCommandBuffer commands, uint32_t frame) {
    GpuSimulation* gpu = (GpuSimulation*)data;
    if (gpu->has_started) vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, gpu->queries, 4 * frame + 3);
}

static void gpuSimulationInitialize(GpuSimulation* gpu, Renderer* renderer, int bits, int max_cells_per_side) {
    gpu->renderer = renderer;
    gpu->format = bits == 16 ? 2 : 0;
    gpu->steps_per_pass = bits == 16 ? 2 : 3;
    gpu->arena = memoryArenaCreateFromSystem((size_t)max_cells_per_side * max_cells_per_side * 64 + (1 << 20));
    VkDevice device = renderer->device;

    VkDescriptorSetLayoutBinding bindings[GPU_BINDINGS] = {};
    for (int i = 0; i < GPU_BINDINGS; i++) bindings[i] = {(uint32_t)i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_info.bindingCount = GPU_BINDINGS;
    set_info.pBindings = bindings;
    vulkanCheck(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &gpu->set_layout), "vkCreateDescriptorSetLayout");
    const uint32_t set_count = 2 * MAX_FRAMES_IN_FLIGHT;
    VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, set_count * GPU_BINDINGS};
    VkDescriptorPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = set_count;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    vulkanCheck(vkCreateDescriptorPool(device, &pool_info, nullptr, &gpu->descriptor_pool), "vkCreateDescriptorPool");
    for (auto& sets : gpu->sets) {
        for (VkDescriptorSet& set : sets) {
            VkDescriptorSetAllocateInfo info = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, gpu->descriptor_pool, 1, &gpu->set_layout};
            vulkanCheck(vkAllocateDescriptorSets(device, &info, &set), "vkAllocateDescriptorSets");
        }
    }
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GpuConstants)};
    VkPipelineLayoutCreateInfo layout_info = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &gpu->set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
    vulkanCheck(vkCreatePipelineLayout(device, &layout_info, nullptr, &gpu->pipeline_layout), "vkCreatePipelineLayout");

    const struct { const uint32_t* code; size_t size; } codes[2][4] = {
        {{gpu_32_plain_spirv, sizeof(gpu_32_plain_spirv)}, {gpu_32_mixed_spirv, sizeof(gpu_32_mixed_spirv)}, {gpu_32_slopes_spirv, sizeof(gpu_32_slopes_spirv)}, {gpu_32_vertices_spirv, sizeof(gpu_32_vertices_spirv)}},
        {{gpu_16_plain_spirv, sizeof(gpu_16_plain_spirv)}, {gpu_16_mixed_spirv, sizeof(gpu_16_mixed_spirv)}, {gpu_16_slopes_spirv, sizeof(gpu_16_slopes_spirv)}, {gpu_16_vertices_spirv, sizeof(gpu_16_vertices_spirv)}},
    };
    const auto& shaders = codes[bits == 16];
    for (int kind = 0; kind < 3; kind++) {
        for (int steps = 1; steps <= gpu->steps_per_pass; steps++) gpu->pipelines[kind][steps - 1] = gpuCreatePipeline(gpu, shaders[kind].code, shaders[kind].size, steps);
    }
    gpu->vertices_pipeline = gpuCreatePipeline(gpu, shaders[3].code, shaders[3].size, 0);

    VkQueryPoolCreateInfo query_info = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = 4 * MAX_FRAMES_IN_FLIGHT;
    vulkanCheck(vkCreateQueryPool(device, &query_info, nullptr, &gpu->queries), "vkCreateQueryPool");
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(renderer->physical_device, &properties);
    gpu->query_period = properties.limits.timestampPeriod * 1e-6;

    renderer->record_start = gpuRecordStart;
    renderer->record_end = gpuRecordEnd;
    renderer->record_data = gpu;
}

static void gpuSimulationStop(GpuSimulation* gpu) {
    if (!gpu->has_started) return;
    gpu->has_started = false;
    vkDeviceWaitIdle(gpu->renderer->device);
    GpuBuffer* buffers[] = {&gpu->fields[0], &gpu->fields[1], &gpu->blocks, &gpu->mixed, &gpu->tiles};
    for (GpuBuffer* buffer : buffers) gpuDestroyBuffer(gpu->renderer, buffer);
    for (GpuBuffer& buffer : gpu->values) gpuDestroyBuffer(gpu->renderer, &buffer);
    for (GpuBuffer& buffer : gpu->max_amplitudes) gpuDestroyBuffer(gpu->renderer, &buffer);
}

// From what the simulation has now. If it returns false it can't be done here
static bool gpuSimulationStart(GpuSimulation* gpu, const Simulation* simulation, int vertices_per_side) {
    gpuSimulationStop(gpu);
    const int n = simulation->cells_per_side;
    if (vertices_per_side != n || n % 4 != 0) return false;
    gpu->arena.used = 0;
    GpuTables tables;
    if (!gpuBuildTables(&tables, simulation, &gpu->arena, GPU_TILE_SIZE, gpu->steps_per_pass)) return false;
    const Renderer* renderer = gpu->renderer;
    const size_t cell_count = (size_t)n * n, blocks_size = cell_count / 16 * sizeof(BlockInfo), tiles_size = (size_t)(tables.tile_counts[0] + tables.tile_counts[1]) * sizeof(uint32_t);
    for (GpuBuffer& field : gpu->fields) {
        const size_t size = gpu->format == 2 ? cell_count / 16 * 72 : cell_count * 8;
        field = gpuCreateBuffer(renderer, size);
        memset(field.data, 0, size); // tiles without fluid are never written
    }
    gpuPackFields(simulation, gpu->format, gpu->fields[0].data);
    gpu->blocks = gpuCreateBuffer(renderer, blocks_size);
    memcpy(gpu->blocks.data, tables.blocks, blocks_size);
    gpu->tiles = gpuCreateBuffer(renderer, tiles_size);
    memcpy(gpu->tiles.data, tables.tiles, tiles_size);
    const size_t mixed_size = tables.has_slopes ? sizeof(MixedCell) : offsetof(MixedCell, corners);
    gpu->mixed = gpuCreateBuffer(renderer, tables.mixed_count * mixed_size);
    for (int i = 0; i < tables.mixed_count; i++) memcpy((uint8_t*)gpu->mixed.data + i * mixed_size, &tables.mixed_cells[i], mixed_size);
    for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++) {
        gpu->values[frame] = gpuCreateBuffer(renderer, GPU_MAX_STEPS_PER_FRAME * 4 * MAX_BOUNDARY_CONDITIONS * sizeof(float));
        gpu->max_amplitudes[frame] = gpuCreateBuffer(renderer, sizeof(uint32_t));
        gpu->frame_versions[frame] = -1;
        gpu->has_max_amplitude[frame] = false;
        gpu->frame_steps[frame] = -1;
        for (int i = 0; i < 2; i++) {
            const VkBuffer buffers[GPU_BINDINGS] = {gpu->fields[i].buffer, gpu->fields[1 - i].buffer, gpu->blocks.buffer, gpu->mixed.buffer, gpu->tiles.buffer,
                gpu->values[frame].buffer, renderer->frames[frame].amplitude_buffer, gpu->max_amplitudes[frame].buffer};
            for (uint32_t j = 0; j < GPU_BINDINGS; j++) {
                VkDescriptorBufferInfo info = {buffers[j], 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gpu->sets[frame][i], j, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info, nullptr};
                vkUpdateDescriptorSets(renderer->device, 1, &write, 0, nullptr);
            }
        }
    }
    gpu->simulation = simulation;
    gpu->has_slopes = tables.has_slopes;
    gpu->tile_counts[0] = tables.tile_counts[0];
    gpu->tile_counts[1] = tables.tile_counts[1];
    gpu->current = 0;
    gpu->time = simulation->time;
    gpu->step_count = 0;
    gpu->requested_steps = 0;
    gpu->step_milliseconds = gpu->other_milliseconds = 0.0;
    gpu->has_started = true;
    return true;
}

// Returns how many will be done in the next frame, less if they don't fit in one of a screen of 60 Hz with the drawing
static int gpuSimulationRequest(GpuSimulation* gpu, int wanted_steps) {
    int most = 12;
    if (gpu->step_milliseconds > 0.0) most = (int)fmin((15.0 - gpu->other_milliseconds) / gpu->step_milliseconds, GPU_MAX_STEPS_PER_FRAME);
    most -= most % gpu->steps_per_pass;
    if (most < gpu->steps_per_pass) most = gpu->steps_per_pass;
    gpu->requested_steps = wanted_steps < most ? wanted_steps : most;
    return gpu->requested_steps;
}

static void gpuSimulationShutdown(GpuSimulation* gpu) {
    VkDevice device = gpu->renderer->device;
    vkDeviceWaitIdle(device);
    gpuSimulationStop(gpu);
    for (auto& pipelines : gpu->pipelines) for (VkPipeline pipeline : pipelines) vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipeline(device, gpu->vertices_pipeline, nullptr);
    vkDestroyPipelineLayout(device, gpu->pipeline_layout, nullptr);
    vkDestroyDescriptorPool(device, gpu->descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(device, gpu->set_layout, nullptr);
    vkDestroyQueryPool(device, gpu->queries, nullptr);
}
