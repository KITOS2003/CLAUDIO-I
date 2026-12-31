#pragma once

#include "gpu_tables.h"
#include "renderer.h"
#include "thread_pool.h"

// The simulation in the graphics device. The one of the processor gives the start and the cells, and then it stays there
// until this one gives it back. The steps go in the commands of each frame, before drawing.

// Until it has the new equations. The processor does all the scenes
const bool GRAPHICS_DEVICE_ENABLED = false;

const int GPU_MAX_STEPS_PER_FRAME = 64;
const int GPU_MAX_STEPS_PER_PASS = 3;
const int GPU_BINDINGS = 13;

struct GpuBuffer { VkBuffer buffer; VkDeviceMemory memory; void* data; };

struct GpuSimulation {
    Renderer* renderer;
    const Simulation* simulation;
    MemoryArena arena; // only for the tables
    int bits, steps_per_pass; // bits of the fields
    uint64_t timestamp_mask;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool descriptor_pool;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipelines[6][2][GPU_MAX_STEPS_PER_PASS][2]; // plain, mixed, mixed with slopes, simple layers, layers, and layers with slopes. Without beams and with them, for each number
    // of steps, and if they write the vertices. Null until some scene needs them
    VkPipeline vertices_pipeline;
    VkQueryPool queries; // 4 for each frame: start, after the steps, after the vertices, and end
    double query_period; // in milliseconds
    size_t max_buffer_size;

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

// The fields can have 16 bits, that is faster, or 32. Returns false if the graphics device can't do it, and then gpu can only
// be given to gpuSimulationStop, gpuSimulationIsSlow and gpuSimulationShutdown, that do nothing
bool gpuSimulationInitialize(GpuSimulation* gpu, Renderer* renderer, int bits, int max_cells_per_side);
void gpuSimulationShutdown(GpuSimulation* gpu);

// From what the simulation has now, at any time. It returns false if this scene can't be done here, see gpuBuildTables, if there
// are more cells than vertices or if there is not enough memory. The amplitudes of all the frames have to be written after it, for the
// vertices that are not in the fluid
bool gpuSimulationStart(GpuSimulation* gpu, Simulation* simulation, ThreadPool* pool, int thread_count, int vertices_per_side);
void gpuSimulationStop(GpuSimulation* gpu);
// Stops it, and the simulation of the processor continues from the same time
void gpuSimulationMoveToProcessor(GpuSimulation* gpu, Simulation* simulation);

// Returns how many steps will be done in the next frame, less if they don't fit in one of a screen of 60 Hz with the drawing
int gpuSimulationRequest(GpuSimulation* gpu, int wanted_steps);
// If the processor would be clearly faster
bool gpuSimulationIsSlow(const GpuSimulation* gpu);
