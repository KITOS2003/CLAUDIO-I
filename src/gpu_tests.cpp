// Compares the simulation in the graphics device with the one of the processor, that src/tests.cpp compares with exact
// solutions. It has no window. With "--time CELLS [SCENES]" it measures the milliseconds per step instead.

#include "base.h"
#include "gpu_simulation.h"
#include "memory_arena.h"
#include "renderer.h"
#include "scene_file.h"
#include "simulation.h"
#include "thread_pool.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Unity build
#include "base.cpp"
#include "camera.cpp"
#include "cut_cells.cpp"
#include "gpu_simulation.cpp"
#include "gpu_tables.cpp"
#include "linear_algebra.cpp"
#include "memory_arena.cpp"
#include "renderer.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"

static int failed_check_count = 0;

static void check(bool condition, const char* scene, const char* description) {
    if (condition) return;
    failed_check_count++;
    printf("    FAILED: %s: %s\n", scene, description);
}

// Only the parts of the renderer that the simulation uses. Returns false if there is no graphics device
static bool createRendererWithoutWindow(Renderer* renderer, uint32_t max_grid_size) {
    renderer->max_grid_size = max_grid_size;
    VkApplicationInfo application = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    if (vkCreateInstance(&instance_info, nullptr, &renderer->instance) != VK_SUCCESS) return false;
    VkPhysicalDevice devices[16];
    uint32_t device_count = 16;
    vkEnumeratePhysicalDevices(renderer->instance, &device_count, devices);
    int best_score = 0;
    for (uint32_t i = 0; i < device_count; i++) {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(devices[i], &properties);
        const int score = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? 1 : 2;
        if (properties.apiVersion < VK_API_VERSION_1_3 || score <= best_score) continue;
        VkQueueFamilyProperties families[32];
        uint32_t family_count = 32;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &family_count, families);
        for (uint32_t j = 0; j < family_count; j++) {
            if (!(families[j].queueFlags & VK_QUEUE_GRAPHICS_BIT) || !(families[j].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
            renderer->physical_device = devices[i];
            renderer->queue_family = j;
            best_score = score;
            break;
        }
    }
    if (!renderer->physical_device) return false;
    VkPhysicalDeviceProperties properties;
    vkGetPhysicalDeviceProperties(renderer->physical_device, &properties);
    vkGetPhysicalDeviceMemoryProperties(renderer->physical_device, &renderer->memory_properties);
    printf("graphics device: %s\n", properties.deviceName);
    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = renderer->queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    vulkanCheck(vkCreateDevice(renderer->physical_device, &device_info, nullptr, &renderer->device), "vkCreateDevice");
    vkGetDeviceQueue(renderer->device, renderer->queue_family, 0, &renderer->queue);
    for (FrameResources& frame : renderer->frames) {
        VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.queueFamilyIndex = renderer->queue_family;
        vulkanCheck(vkCreateCommandPool(renderer->device, &pool_info, nullptr, &frame.command_pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo allocate_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, frame.command_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vulkanCheck(vkAllocateCommandBuffers(renderer->device, &allocate_info, &frame.command_buffer), "vkAllocateCommandBuffers");
        const GpuBuffer amplitudes = gpuCreateBuffer(renderer, (size_t)max_grid_size * max_grid_size * sizeof(float), true);
        if (!amplitudes.data) fatalError("there is not enough memory for the vertices");
        frame.amplitude_buffer = amplitudes.buffer;
        frame.amplitudes = (float*)amplitudes.data;
    }
    return true;
}

// Like a frame of the program, but it waits until it ends
static void runFrame(Renderer* renderer, GpuSimulation* gpu, int step_count) {
    const uint32_t frame = renderer->frame_index;
    VkCommandBuffer commands = renderer->frames[frame].command_buffer;
    gpu->requested_steps = step_count;
    vulkanCheck(vkResetCommandPool(renderer->device, renderer->frames[frame].command_pool, 0), "vkResetCommandPool");
    VkCommandBufferBeginInfo begin_info = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vulkanCheck(vkBeginCommandBuffer(commands, &begin_info), "vkBeginCommandBuffer");
    renderer->record_start(renderer->record_data, commands, frame);
    renderer->record_end(renderer->record_data, commands, frame);
    vulkanCheck(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
    VkSubmitInfo submit_info = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &commands;
    vulkanCheck(vkQueueSubmit(renderer->queue, 1, &submit_info, VK_NULL_HANDLE), "vkQueueSubmit");
    vulkanCheck(vkQueueWaitIdle(renderer->queue), "vkQueueWaitIdle");
    renderer->frame_index = (frame + 1) % MAX_FRAMES_IN_FLIGHT;
}

static void advance(Simulation* simulation, ThreadPool* pool, int thread_count, int step_count) {
    while (step_count > 0) step_count -= simulationAdvance(simulation, pool, thread_count, simulation->time_step, step_count, INFINITY);
}

// Of the displacement and the velocity in the fluid, also in the layers: root mean square of the difference over the one of the expected values
static double relativeDifference(const Simulation* simulation, const Simulation* expected) {
    double worst = 0.0;
    for (int field = 0; field < 2; field++) {
        const Real* values = field == 0 ? simulation->fields.displacement : simulation->fields.velocity;
        const Real* expected_values = field == 0 ? expected->fields.displacement : expected->fields.velocity;
        double error = 0.0, norm = 0.0;
        for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
            if (!simulation->has_fluid[cell]) continue;
            const double difference = (double)values[cell] - (double)expected_values[cell];
            error += difference * difference;
            norm += (double)expected_values[cell] * (double)expected_values[cell];
        }
        const double relative = sqrt(error / norm) * (field == 0 ? 1.0 : 0.1); // the velocity has 10 times more, see below
        if (!(relative <= worst)) worst = relative; // also if it is not a number
    }
    return worst;
}

int main(int argument_count, char** arguments) {
    const bool measures = argument_count > 2 && strcmp(arguments[1], "--time") == 0;
    if (argument_count > 1 && !measures) fatalError("usage: %s [--time CELLS [SCENES]]", arguments[0]);
    const int n = measures ? atoi(arguments[2]) : 256, thread_count = physicalCoreCount();
    if (n < GPU_TILE_SIZE || n > 4096 || n % 4 != 0) fatalError("the cells must be a multiple of 4 between %d and 4096", GPU_TILE_SIZE);
    const size_t scratch_size = simulationScratchSize(n), vertices_size = (size_t)n * n * sizeof(float);
    MemoryArena arena = memoryArenaCreateFromSystem(2 * simulationArenaSize(n, MAX_THREADS) + 2 * scratch_size + vertices_size + 64 * 1024 * 1024);
    MemoryArena scratch = memoryArenaSplit(&arena, scratch_size);
    ThreadPool* pool = memoryArenaPushArray<ThreadPool>(&arena, 1);
    threadPoolInitialize(pool, &arena, MAX_THREADS);
    pool->pins_threads = measures;
    Renderer* renderer = memoryArenaPushArray<Renderer>(&arena, 1);
    GpuSimulation* gpus = memoryArenaPushArray<GpuSimulation>(&arena, 2); // with 32 and 16 bits
    if (!createRendererWithoutWindow(renderer, (uint32_t)n) || !gpuSimulationInitialize(&gpus[0], renderer, 32, n) || !gpuSimulationInitialize(&gpus[1], renderer, 16, n)) {
        printf("NOTHING WAS TESTED: no graphics device can have the simulation\n");
        return 0;
    }

    // All the scenes, and others with edges that they don't have together. In the order of DomainEdge
    struct TestedScene { const char* name; bool changes_edges; BoundaryType edges[4]; };
    static const TestedScene OTHER_EDGES[] = {
        {"obstacles", true, {BOUNDARY_ABSORBING, BOUNDARY_NEUMANN, BOUNDARY_NEUMANN, BOUNDARY_ABSORBING}},
        {"obstacles", true, {BOUNDARY_DIRICHLET, BOUNDARY_ABSORBING, BOUNDARY_NEUMANN, BOUNDARY_ABSORBING}},
        {"obstacles", true, {BOUNDARY_NEUMANN, BOUNDARY_ABSORBING, BOUNDARY_ABSORBING, BOUNDARY_NEUMANN}},
        {"periodic", true, {BOUNDARY_PERIODIC, BOUNDARY_PERIODIC, BOUNDARY_ABSORBING, BOUNDARY_ABSORBING}},
        {"laser", true, {BOUNDARY_DIRICHLET, BOUNDARY_NEUMANN, BOUNDARY_PERIODIC, BOUNDARY_PERIODIC}},
        {"brewster", true, {BOUNDARY_NEUMANN, BOUNDARY_NEUMANN, BOUNDARY_NEUMANN, BOUNDARY_NEUMANN}},
        {"brewster", true, {BOUNDARY_PERIODIC, BOUNDARY_PERIODIC, BOUNDARY_PERIODIC, BOUNDARY_PERIODIC}},
    };
    SceneFileList* list = memoryArenaPushArray<SceneFileList>(&arena, 1);
    sceneDirectoryList(list);
    TestedScene tested_scenes[MAX_LISTED_SCENES + 16];
    int tested_scene_count = 0;
    if (argument_count > 3) for (int i = 3; i < argument_count; i++) tested_scenes[tested_scene_count++] = {arguments[i], false, {}};
    else for (int i = 0; i < list->count; i++) tested_scenes[tested_scene_count++] = {list->entries[i].name, false, {}};
    if (!measures) for (const TestedScene& tested : OTHER_EDGES) tested_scenes[tested_scene_count++] = tested;

    Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
    Simulation* simulations = memoryArenaPushArray<Simulation>(&arena, 2); // the one that goes through the graphics device, and the expected one
    float* expected_amplitudes = memoryArenaPushArray<float>(&arena, (size_t)n * n);
    MemoryArena arenas[2];
    for (MemoryArena& part : arenas) part = memoryArenaSplit(&arena, simulationArenaSize(n, MAX_THREADS));
    int done_count = 0;
    if (measures) printf("%-24s %10s %10s %10s   ms per step with %d cells per side\n", "scene", "processor", "32 bits", "16 bits", n);
    else printf("%-24s %4s %10s %10s %10s\n", "scene", "bits", "vertices", "fields", "later");
    for (int i = 0; i < tested_scene_count; i++) {
        const TestedScene* tested = &tested_scenes[i];
        char path[MAX_PATH_LENGTH + 256], error[512] = "";
        if (!sceneDirectoryFind(tested->name, path, sizeof(path))) fatalError("there is no scene called '%s'", tested->name);
        if (!sceneFileLoad(scene, path, &scratch, error, sizeof(error))) fatalError("%s: %s", path, error);
        for (int edge = 0; edge < 4 && tested->changes_edges; edge++) scene->edge_conditions[edge] = sceneAddBoundaryCondition(scene, {tested->edges[edge]});
        if (tested->changes_edges && scene->pulse_count == 0) { // the waves could come from an edge
            Pulse* pulse = &scene->pulses[scene->pulse_count++];
            *pulse = {};
            pulse->center = {-0.55, 0.4};
            pulse->radius = 0.08;
            pulse->height = 1.0;
            pulse->repeater.count = 1;
        }
        char name[64];
        snprintf(name, sizeof(name), "%s%s", tested->name, tested->changes_edges ? ", other edges" : "");
        bool can_be_done = true;
        for (int j = 0; j < scene->pulse_count; j++) can_be_done = can_be_done && !scene->pulses[j].is_charge;
        for (int j = 0; j < scene->shape_count; j++) can_be_done = can_be_done && motionIsStill(&scene->shapes[j].motion);

        double milliseconds[3] = {};
        for (int bits_index = 0; bits_index < 2; bits_index++) {
            GpuSimulation* gpu = &gpus[bits_index];
            renderer->record_data = gpu;
            // The processor does the first steps, to start in the middle
            for (int j = 0; j < 2; j++) {
                arenas[j].used = 0;
                if (!simulationInitialize(&simulations[j], &arenas[j], &scratch, pool, thread_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s: %s", name, error);
                advance(&simulations[j], pool, thread_count, 7);
            }
            Simulation *simulation = &simulations[0], *expected = &simulations[1];
            if (can_be_done && !measures) { // without enough memory nothing changes
                const size_t max_buffer_size = gpu->max_buffer_size;
                gpu->max_buffer_size = gpu->bits * 1024;
                check(!gpuSimulationStart(gpu, simulation, pool, thread_count, n) && !gpu->has_started, name, "it has started without memory");
                gpu->max_buffer_size = max_buffer_size;
            }
            const bool has_started = gpuSimulationStart(gpu, simulation, pool, thread_count, n);
            check(has_started == can_be_done, name, "the scenes that the graphics device can do are not the expected ones");
            if (!has_started) break;
            for (FrameResources& frame : renderer->frames) simulationWriteVertices(simulation, pool, thread_count, frame.amplitudes, n, SOLID_AMPLITUDE);

            if (measures) {
                for (int frame = 0; frame < 4; frame++) runFrame(renderer, gpu, 12);
                gpu->step_milliseconds = 0.0;
                for (int frame = 0; frame < 30; frame++) runFrame(renderer, gpu, 12);
                milliseconds[0] = gpu->processor_step_milliseconds;
                milliseconds[1 + bits_index] = gpu->step_milliseconds;
                gpuSimulationStop(gpu);
                continue;
            }

            // Frames with any number of steps, also none
            static const int FRAME_STEPS[] = {5, 1, 0, 12, 2, 3, 0, 0, 7, 10};
            int step_count = 0;
            for (int round = 0; round < 6; round++) {
                for (int steps : FRAME_STEPS) {
                    runFrame(renderer, gpu, steps);
                    step_count += steps;
                }
            }
            advance(expected, pool, thread_count, step_count);

            // What is drawn
            const uint32_t last_frame = (renderer->frame_index + 1) % MAX_FRAMES_IN_FLIGHT;
            const float* amplitudes = renderer->frames[last_frame].amplitudes;
            const float expected_max = simulationWriteVertices(expected, pool, thread_count, expected_amplitudes, n, SOLID_AMPLITUDE), max = *(const float*)gpu->max_amplitudes[last_frame].data;
            double square_error = 0.0, square_sum = 0.0;
            int wrong_solid_count = 0;
            for (int vertex = 0; vertex < n * n; vertex++) {
                const bool is_solid = expected_amplitudes[vertex] >= SOLID_AMPLITUDE;
                if (is_solid != (amplitudes[vertex] >= SOLID_AMPLITUDE)) wrong_solid_count++;
                if (is_solid || amplitudes[vertex] >= SOLID_AMPLITUDE) continue;
                const double difference = (double)amplitudes[vertex] - (double)expected_amplitudes[vertex];
                square_error += difference * difference;
                square_sum += (double)expected_amplitudes[vertex] * (double)expected_amplitudes[vertex];
            }
            check(expected_max > 1e-3f, name, "there are no waves to compare");
            const double vertices_difference = sqrt(square_error / square_sum);

            // And after going back to the processor
            gpuSimulationMoveToProcessor(gpu, simulation);
            const double fields_difference = relativeDifference(simulation, expected);
            for (int j = 0; j < 2; j++) advance(&simulations[j], pool, thread_count, 60);
            const double later_difference = relativeDifference(simulation, expected);
            printf("%-24s %4d %10.1e %10.1e %10.1e\n", bits_index == 0 ? name : "", gpu->bits, vertices_difference, fields_difference, later_difference);
            const double tolerance = gpu->bits == 16 ? 2e-4 : 1.5e-5; // about 2 times the worst one with 32
            check(vertices_difference < 10.0 * tolerance, // what is drawn is the velocity
                name, "what is drawn is different");
            check(wrong_solid_count == 0, name, "the solid vertices are different");
            check(fabs(max - expected_max) < 50.0 * tolerance * expected_max, name, "the maximum amplitude is different");
            check(fields_difference < tolerance, name, "the fields are different");
            check(later_difference < tolerance, name, "they are different after going back to the processor");
            check(fabs(simulation->time - expected->time) < 1e-9, name, "the time is different");
            done_count++;
        }
        if (!can_be_done) printf("%-24s only the processor\n", name);
        else if (measures) printf("%-24s %10.3f %10.3f %10.3f\n", name, milliseconds[0], milliseconds[1], milliseconds[2]);
    }
    check(measures || done_count >= 30, "all of them", "too few comparisons were done");

    for (int i = 0; i < 2; i++) gpuSimulationShutdown(&gpus[i]);
    if (failed_check_count > 0) {
        printf("\n%d checks failed\n", failed_check_count);
        return 1;
    }
    if (!measures) printf("\nall checks passed\n");
    return 0;
}
