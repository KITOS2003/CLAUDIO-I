// The simulation in the graphics card inside the program, with --gpu-prototype. The commands go in the ones of each frame,
// before drawing. The simulation of the processor gives the start and the cells, and then it stays there.

#include "gpu_tables.cpp"

#include <time.h>

#include "gpu_32_plain.spirv.h"
#include "gpu_32_mixed.spirv.h"
#include "gpu_32_slopes.spirv.h"
#include "gpu_32_simple_layers.spirv.h"
#include "gpu_32_layers.spirv.h"
#include "gpu_32_layers_slopes.spirv.h"
#include "gpu_32_vertices.spirv.h"
#include "gpu_16_plain.spirv.h"
#include "gpu_16_mixed.spirv.h"
#include "gpu_16_slopes.spirv.h"
#include "gpu_16_simple_layers.spirv.h"
#include "gpu_16_layers.spirv.h"
#include "gpu_16_layers_slopes.spirv.h"
#include "gpu_16_vertices.spirv.h"

const int GPU_TILE_SIZE = 64; // with the border
const int GPU_MAX_STEPS_PER_FRAME = 64;
const int GPU_MAX_STEPS_PER_PASS = 3;
const int GPU_BINDINGS = 13;

struct GpuBuffer { VkBuffer buffer; VkDeviceMemory memory; void* data; };

struct GpuSimulation {
    Renderer* renderer;
    const Simulation* simulation;
    MemoryArena arena; // only for the tables
    int format, steps_per_pass;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool descriptor_pool;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipelines[6][2][GPU_MAX_STEPS_PER_PASS][2]; // plain, mixed, mixed with slopes, simple layers, layers, and layers with slopes. Without beams and with them, for each number
    // of steps, and if they write the vertices. Null until some scene needs them
    VkPipeline vertices_pipeline;
    VkQueryPool queries; // 4 for each frame: start, after the steps, after the vertices, and end
    double query_period; // in milliseconds

    GpuBuffer fields[2], layer_fluxes[2], blocks, mixed, layer_cells, tiles, beam_blocks, first_beams;
    GpuBuffer values[MAX_FRAMES_IN_FLIGHT], max_amplitudes[MAX_FRAMES_IN_FLIGHT];
    VkDescriptorSet sets[MAX_FRAMES_IN_FLIGHT][2];
    bool has_started, has_slopes, has_beams;
    int tile_counts[GPU_TILE_KINDS], tile_shift_x, tile_shift_y;
    size_t fields_size, layer_fluxes_size;
    const BlockInfo* block_infos; // in the arena
    int current; // of the fields

    double time;
    int64_t step_count;
    int requested_steps; // for the next frame
    int64_t frame_versions[MAX_FRAMES_IN_FLIGHT]; // step_count of the amplitudes of each frame, -1 if they have to be written
    bool has_max_amplitude[MAX_FRAMES_IN_FLIGHT];
    int frame_steps[MAX_FRAMES_IN_FLIGHT]; // -1 if there are no times
    double step_milliseconds, other_milliseconds; // smooth, 0 if they are not known yet

    // If the buffers don't fit in the memory of the graphics device, the driver moves them to the one of the system without
    // saying it, and there it can be slower than the processor. It is noticed comparing the times
    double processor_step_milliseconds, processor_vertices_milliseconds;
    double time_ratio; // smooth, of the frames with steps: the one here divided by the one of the processor
    int time_ratio_count;
    double simulation_milliseconds; // smooth, steps and vertices of those frames
    bool is_limited; // the last frame wanted more steps than the ones that fit
};

static GpuBuffer gpuCreateBuffer(const Renderer* renderer, size_t size, bool is_read_by_processor = false) {
    GpuBuffer result;
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size > 64 ? size : 64;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    vulkanCheck(vkCreateBuffer(renderer->device, &info, nullptr, &result.buffer), "vkCreateBuffer");
    VkMemoryRequirements requirements;
    vkGetBufferMemoryRequirements(renderer->device, result.buffer, &requirements);
    result.memory = allocateGpuMemory(renderer, requirements.size, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, is_read_by_processor ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vulkanCheck(vkBindBufferMemory(renderer->device, result.buffer, result.memory, 0), "vkBindBufferMemory");
    vulkanCheck(vkMapMemory(renderer->device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.data), "vkMapMemory");
    return result;
}

static void gpuDestroyBuffer(const Renderer* renderer, GpuBuffer* buffer) {
    vkDestroyBuffer(renderer->device, buffer->buffer, nullptr);
    vkFreeMemory(renderer->device, buffer->memory, nullptr);
    *buffer = {};
}

static VkPipeline gpuCreatePipeline(const GpuSimulation* gpu, const uint32_t* code, size_t size, int step_count, bool writes_vertices, bool has_beams) {
    VkDevice device = gpu->renderer->device;
    VkShaderModuleCreateInfo module_info = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = size;
    module_info.pCode = code;
    const uint32_t constants[3] = {(uint32_t)step_count, writes_vertices, has_beams};
    const VkSpecializationMapEntry entries[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
    const VkSpecializationInfo specialization = {3, entries, sizeof(constants), constants};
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

static int gpuVariant(const GpuSimulation* gpu, int kind) { return kind == 0 ? 0 : kind == 1 ? 1 + gpu->has_slopes : kind == 2 ? 3 : 4 + gpu->has_slopes; }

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
        if (gpu->frame_steps[frame] > 0) {
            const double processor_time = gpu->frame_steps[frame] * gpu->processor_step_milliseconds + gpu->processor_vertices_milliseconds;
            update(&gpu->time_ratio, (double)(times[2] - times[0]) * gpu->query_period / processor_time);
            update(&gpu->simulation_milliseconds, (double)(times[2] - times[0]) * gpu->query_period);
            gpu->time_ratio_count++;
        }
    }
    vkCmdResetQueryPool(commands, gpu->queries, first_query, 4);
    gpuBarrier(commands); // the previous frame could still be reading
    vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, gpu->queries, first_query);

    const Simulation* simulation = gpu->simulation;
    const int step_count = gpu->requested_steps, n = simulation->cells_per_side;
    GpuConstants constants = {n, (float)simulation->time_step, (float)simulation->damping, 0, 0, simulation->columns, simulation->rows, simulation->first_column, simulation->first_row, gpu->tile_shift_x, gpu->tile_shift_y, gpuPeriodicEdges(simulation)};
    gpu->requested_steps = 0;
    gpu->frame_steps[frame] = step_count;
    const bool needs_vertices = step_count > 0 || gpu->frame_versions[frame] != gpu->step_count;
    if (needs_vertices) {
        *(uint32_t*)gpu->max_amplitudes[frame].data = 0;
        gpu->has_max_amplitude[frame] = true;
    }
    gpuStageValues(gpu->simulation, gpu->time, gpu->simulation->time_step, 4 * step_count, (float*)gpu->values[frame].data);
    for (int step = 0; step < step_count;) {
        const int steps = step_count - step < gpu->steps_per_pass ? step_count - step : gpu->steps_per_pass;
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->pipeline_layout, 0, 1, &gpu->sets[frame][gpu->current], 0, nullptr);
        constants.first_tile = 0;
        constants.first_stage = 4 * step;
        for (int kind = 0; kind < GPU_TILE_KINDS; constants.first_tile += gpu->tile_counts[kind++]) {
            if (gpu->tile_counts[kind] == 0) continue;
            vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu->pipelines[gpuVariant(gpu, kind)][gpu->has_beams][steps - 1][step + steps == step_count]);
            vkCmdPushConstants(commands, gpu->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(constants), &constants);
            vkCmdDispatch(commands, (uint32_t)gpu->tile_counts[kind], 1, 1);
            if (DEBUG_BUILD) gpuBarrier(commands); // not needed, each tile writes its own cells, but the validation layers only see the whole buffer
        }
        gpuBarrier(commands);
        gpu->current ^= 1;
        step += steps;
    }
    gpu->time += step_count * gpu->simulation->time_step;
    gpu->step_count += step_count;
    vkCmdWriteTimestamp(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, gpu->queries, first_query + 1);

    gpu->frame_versions[frame] = gpu->step_count;
    if (needs_vertices && step_count == 0) { // the last pass has not written them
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
    gpu->arena = memoryArenaCreateFromSystem((size_t)(max_cells_per_side + 2 * LAYER_CELLS + 2) * (max_cells_per_side + 2 * LAYER_CELLS + 2) * 150 + (1 << 20));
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

    gpu->vertices_pipeline = bits == 16 ? gpuCreatePipeline(gpu, gpu_16_vertices_spirv, sizeof(gpu_16_vertices_spirv), 0, false, false) : gpuCreatePipeline(gpu, gpu_32_vertices_spirv, sizeof(gpu_32_vertices_spirv), 0, false, false);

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
    GpuBuffer* buffers[] = {&gpu->fields[0], &gpu->fields[1], &gpu->layer_fluxes[0], &gpu->layer_fluxes[1], &gpu->blocks, &gpu->mixed, &gpu->layer_cells, &gpu->tiles, &gpu->beam_blocks, &gpu->first_beams};
    for (GpuBuffer* buffer : buffers) gpuDestroyBuffer(gpu->renderer, buffer);
    for (GpuBuffer& buffer : gpu->values) gpuDestroyBuffer(gpu->renderer, &buffer);
    for (GpuBuffer& buffer : gpu->max_amplitudes) gpuDestroyBuffer(gpu->renderer, &buffer);
}

// The ones that the scene needs
static void gpuCreatePipelines(GpuSimulation* gpu) {
    const struct { const uint32_t* code; size_t size; } codes[2][6] = {
        {{gpu_32_plain_spirv, sizeof(gpu_32_plain_spirv)}, {gpu_32_mixed_spirv, sizeof(gpu_32_mixed_spirv)}, {gpu_32_slopes_spirv, sizeof(gpu_32_slopes_spirv)}, {gpu_32_simple_layers_spirv, sizeof(gpu_32_simple_layers_spirv)}, {gpu_32_layers_spirv, sizeof(gpu_32_layers_spirv)}, {gpu_32_layers_slopes_spirv, sizeof(gpu_32_layers_slopes_spirv)}},
        {{gpu_16_plain_spirv, sizeof(gpu_16_plain_spirv)}, {gpu_16_mixed_spirv, sizeof(gpu_16_mixed_spirv)}, {gpu_16_slopes_spirv, sizeof(gpu_16_slopes_spirv)}, {gpu_16_simple_layers_spirv, sizeof(gpu_16_simple_layers_spirv)}, {gpu_16_layers_spirv, sizeof(gpu_16_layers_spirv)}, {gpu_16_layers_slopes_spirv, sizeof(gpu_16_layers_slopes_spirv)}},
    };
    for (int kind = 0; kind < GPU_TILE_KINDS; kind++) {
        if (gpu->tile_counts[kind] == 0) continue;
        const int variant = gpuVariant(gpu, kind);
        const auto* shader = &codes[gpu->format == 2][variant];
        for (int steps = 1; steps <= gpu->steps_per_pass; steps++) {
            for (int writes = 0; writes < 2; writes++) {
                VkPipeline* pipeline = &gpu->pipelines[variant][gpu->has_beams][steps - 1][writes];
                if (!*pipeline) *pipeline = gpuCreatePipeline(gpu, shader->code, shader->size, steps, writes, gpu->has_beams);
            }
        }
    }
}

static double gpuMilliseconds() {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec * 1e3 + (double)now.tv_nsec * 1e-6;
}

// How long the processor would take. The simulation stays as it was
static void gpuMeasureProcessor(GpuSimulation* gpu, Simulation* simulation, ThreadPool* pool, int thread_count) {
    const int n = simulation->cells_per_side;
    const size_t arena_start = gpu->arena.used, grid_size = (size_t)simulation->stride * (simulation->rows + 2) * sizeof(Real);
    const size_t fluxes_size = simulation->has_layers ? layerRowOffset(simulation, simulation->rows + 1) * sizeof(Real) : 0;
    const double time = simulation->time;
    const int field_count = 2 + (simulation->has_layers ? LAYER_FIELDS : 0);
    void* start[2 + LAYER_FIELDS];
    // The arrays change places in each pass
    auto field = [&](int i) { return i == 0 ? simulation->fields.displacement : i == 1 ? simulation->fields.velocity : simulation->fields.layer_fluxes[i - 2]; };
    for (int i = 0; i < field_count; i++) {
        const size_t size = i < 2 ? grid_size : fluxes_size;
        start[i] = memoryArenaPushUncleared(&gpu->arena, size, 64);
        memcpy(start[i], field(i), size);
    }
    simulationAdvance(simulation, pool, thread_count, simulation->time_step, 4, INFINITY); // the first ones are slower
    double before = gpuMilliseconds();
    const int step_count = simulationAdvance(simulation, pool, thread_count, simulation->time_step, 1000, 0.006);
    gpu->processor_step_milliseconds = (gpuMilliseconds() - before) / step_count;
    before = gpuMilliseconds();
    simulationWriteVertices(simulation, pool, thread_count, gpu->renderer->frames[0].amplitudes, n, SOLID_AMPLITUDE); // the program writes them again
    gpu->processor_vertices_milliseconds = gpuMilliseconds() - before;
    for (int i = 0; i < field_count; i++) memcpy(field(i), start[i], i < 2 ? grid_size : fluxes_size);
    simulation->time = time;
    gpu->arena.used = arena_start;
}

// From what the simulation has now. If it returns false it can't be done here
static bool gpuSimulationStart(GpuSimulation* gpu, Simulation* simulation, ThreadPool* pool, int thread_count, int vertices_per_side) {
    gpuSimulationStop(gpu);
    const int n = simulation->cells_per_side;
    if (vertices_per_side != n) return false;
    gpu->arena.used = 0;
    GpuTables tables;
    if (!gpuBuildTables(&tables, simulation, &gpu->arena, GPU_TILE_SIZE, gpu->steps_per_pass)) return false;
    gpuMeasureProcessor(gpu, simulation, pool, thread_count);
    const Renderer* renderer = gpu->renderer;
    const size_t blocks_size = (size_t)(simulation->columns / 4) * (simulation->rows / 4) * sizeof(BlockInfo), tiles_size = (size_t)tables.tile_count * sizeof(uint32_t);
    const size_t layer_cells_size = tables.layer_cell_count * sizeof(LayerCell);
    gpu->fields_size = gpuFieldsSize(simulation, gpu->format);
    gpu->layer_fluxes_size = tables.layer_cell_count * sizeof(LayerFlux);
    gpu->block_infos = tables.blocks;
    for (GpuBuffer& field : gpu->fields) {
        field = gpuCreateBuffer(renderer, gpu->fields_size);
        memset(field.data, 0, gpu->fields_size); // tiles without fluid are never written
    }
    for (GpuBuffer& fluxes : gpu->layer_fluxes) fluxes = gpuCreateBuffer(renderer, gpu->layer_fluxes_size);
    gpuPackFields(simulation, tables.blocks, gpu->format, gpu->fields[0].data, (LayerFlux*)gpu->layer_fluxes[0].data);
    gpu->layer_cells = gpuCreateBuffer(renderer, layer_cells_size);
    memcpy(gpu->layer_cells.data, tables.layer_cells, layer_cells_size);
    gpu->blocks = gpuCreateBuffer(renderer, blocks_size);
    memcpy(gpu->blocks.data, tables.blocks, blocks_size);
    gpu->beam_blocks = gpuCreateBuffer(renderer, tables.beam_block_count * sizeof(BeamBlock));
    memcpy(gpu->beam_blocks.data, tables.beam_blocks, tables.beam_block_count * sizeof(BeamBlock));
    const size_t first_beams_size = (size_t)(simulation->columns / 4) * (simulation->rows / 4) * sizeof(int);
    gpu->first_beams = gpuCreateBuffer(renderer, first_beams_size);
    memcpy(gpu->first_beams.data, tables.first_beams, first_beams_size);
    gpu->tiles = gpuCreateBuffer(renderer, tiles_size);
    memcpy(gpu->tiles.data, tables.tiles, tiles_size);
    const size_t mixed_size = tables.has_slopes ? sizeof(MixedCell) : offsetof(MixedCell, corners);
    gpu->mixed = gpuCreateBuffer(renderer, tables.mixed_count * mixed_size);
    for (int i = 0; i < tables.mixed_count; i++) memcpy((uint8_t*)gpu->mixed.data + i * mixed_size, &tables.mixed_cells[i], mixed_size);
    for (uint32_t frame = 0; frame < MAX_FRAMES_IN_FLIGHT; frame++) {
        gpu->values[frame] = gpuCreateBuffer(renderer, GPU_MAX_STEPS_PER_FRAME * 4 * GPU_VALUES_PER_STAGE * sizeof(float));
        gpu->max_amplitudes[frame] = gpuCreateBuffer(renderer, sizeof(uint32_t));
        gpu->frame_versions[frame] = -1;
        gpu->has_max_amplitude[frame] = false;
        gpu->frame_steps[frame] = -1;
        for (int i = 0; i < 2; i++) {
            const VkBuffer buffers[GPU_BINDINGS] = {gpu->fields[i].buffer, gpu->fields[1 - i].buffer, gpu->blocks.buffer, gpu->mixed.buffer, gpu->tiles.buffer,
                gpu->values[frame].buffer, renderer->frames[frame].amplitude_buffer, gpu->max_amplitudes[frame].buffer,
                gpu->layer_cells.buffer, gpu->layer_fluxes[i].buffer, gpu->layer_fluxes[1 - i].buffer, gpu->beam_blocks.buffer, gpu->first_beams.buffer};
            for (uint32_t j = 0; j < GPU_BINDINGS; j++) {
                VkDescriptorBufferInfo info = {buffers[j], 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gpu->sets[frame][i], j, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &info, nullptr};
                vkUpdateDescriptorSets(renderer->device, 1, &write, 0, nullptr);
            }
        }
    }
    gpu->simulation = simulation;
    gpu->has_slopes = tables.has_slopes;
    gpu->has_beams = tables.beam_block_count > 0;
    memcpy(gpu->tile_counts, tables.tile_counts, sizeof(gpu->tile_counts));
    gpu->tile_shift_x = tables.tile_shift_x;
    gpu->tile_shift_y = tables.tile_shift_y;
    gpuCreatePipelines(gpu);
    gpu->current = 0;
    gpu->time = simulation->time;
    gpu->step_count = 0;
    gpu->requested_steps = 0;
    gpu->step_milliseconds = gpu->other_milliseconds = gpu->time_ratio = gpu->simulation_milliseconds = 0.0;
    gpu->is_limited = false;
    gpu->time_ratio_count = 0;
    gpu->has_started = true;
    return true;
}

static double gpuStepsPerFrame(const GpuSimulation* gpu) { return (15.0 - gpu->other_milliseconds) / gpu->step_milliseconds; }

// With margins, because the processor was measured without anything else to do and it loses frames when it has a lot
static bool gpuSimulationIsSlow(const GpuSimulation* gpu) {
    if (!gpu->has_started || gpu->time_ratio_count < 30 || gpu->simulation_milliseconds < 4.0) return false; // if it is little it doesn't matter
    const double processor_steps_per_frame = 12.0 / gpu->processor_step_milliseconds; // see the main loop
    return gpu->time_ratio > 1.25 || (gpu->is_limited && gpuStepsPerFrame(gpu) < 0.6 * processor_steps_per_frame);
}

// The simulation of the processor continues from where this one is
static void gpuSimulationMoveToProcessor(GpuSimulation* gpu, Simulation* simulation) {
    const Renderer* renderer = gpu->renderer;
    vkDeviceWaitIdle(renderer->device);
    // The processor reads the memory of the graphics device very slowly
    GpuBuffer copy = gpuCreateBuffer(renderer, gpu->fields_size, true), fluxes_copy = gpuCreateBuffer(renderer, gpu->layer_fluxes_size, true);
    const FrameResources* frame = &renderer->frames[renderer->frame_index]; // it is recorded again when the frame ends
    vulkanCheck(vkResetCommandPool(renderer->device, frame->command_pool, 0), "vkResetCommandPool");
    VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vulkanCheck(vkBeginCommandBuffer(frame->command_buffer, &begin_info), "vkBeginCommandBuffer");
    const VkBufferCopy region = {0, 0, gpu->fields_size}, fluxes_region = {0, 0, gpu->layer_fluxes_size};
    vkCmdCopyBuffer(frame->command_buffer, gpu->fields[gpu->current].buffer, copy.buffer, 1, &region);
    if (gpu->layer_fluxes_size > 0) vkCmdCopyBuffer(frame->command_buffer, gpu->layer_fluxes[gpu->current].buffer, fluxes_copy.buffer, 1, &fluxes_region);
    VkMemoryBarrier barrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(frame->command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    vulkanCheck(vkEndCommandBuffer(frame->command_buffer), "vkEndCommandBuffer");
    VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &frame->command_buffer;
    vulkanCheck(vkQueueSubmit(renderer->queue, 1, &submit_info, VK_NULL_HANDLE), "vkQueueSubmit");
    vulkanCheck(vkQueueWaitIdle(renderer->queue), "vkQueueWaitIdle");
    gpuUnpackFields(simulation, gpu->block_infos, gpu->format, copy.data, (const LayerFlux*)fluxes_copy.data);
    simulation->time = gpu->time;
    gpuDestroyBuffer(renderer, &copy);
    gpuDestroyBuffer(renderer, &fluxes_copy);
    gpuSimulationStop(gpu);
}

// Returns how many will be done in the next frame, less if they don't fit in one of a screen of 60 Hz with the drawing
static int gpuSimulationRequest(GpuSimulation* gpu, int wanted_steps) {
    int most = 12;
    if (gpu->step_milliseconds > 0.0) most = (int)fmin(gpuStepsPerFrame(gpu), GPU_MAX_STEPS_PER_FRAME);
    most -= most % gpu->steps_per_pass;
    if (most < gpu->steps_per_pass) most = gpu->steps_per_pass;
    gpu->requested_steps = wanted_steps < most ? wanted_steps : most;
    gpu->is_limited = wanted_steps > most;
    return gpu->requested_steps;
}

static void gpuSimulationShutdown(GpuSimulation* gpu) {
    VkDevice device = gpu->renderer->device;
    vkDeviceWaitIdle(device);
    gpuSimulationStop(gpu);
    for (auto& variant : gpu->pipelines) for (auto& beams : variant) for (auto& steps : beams) for (VkPipeline pipeline : steps) vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipeline(device, gpu->vertices_pipeline, nullptr);
    vkDestroyPipelineLayout(device, gpu->pipeline_layout, nullptr);
    vkDestroyDescriptorPool(device, gpu->descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(device, gpu->set_layout, nullptr);
    vkDestroyQueryPool(device, gpu->queries, nullptr);
}
