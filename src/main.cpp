#include "base.h"
#include "interface.h"
#include "memory_arena.h"
#include "renderer.h"
#include "scene_file.h"
#include "simulation.h"
#include "thread_pool.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// Unity build
#include "alignment.cpp"
#include "base.cpp"
#include "block_allocator.cpp"
#include "camera.cpp"
#include "cut_cells.cpp"
#include "interface.cpp"
#include "linear_algebra.cpp"
#include "memory_arena.cpp"
#include "renderer.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"

static void glfwErrorCallback(int code, const char* description) {
    fprintf(stderr, "glfw error %d: %s\n", code, description);
}

int main(int argument_count, char** arguments) {
    int grid_size = 1024, cells_per_vertex = 1;
    double damping = -1.0;
    const int max_thread_count = logicalCoreCount();
    int thread_count = physicalCoreCount();
    bool pins_threads = true;
    bool starts_in_3d = false, starts_editing = false, ambient_occlusion_enabled = true;
    const char* scene_name = "obstacles";

    for (int i = 1; i < argument_count; i++) {
        if (strcmp(arguments[i], "--3d") == 0) {
            starts_in_3d = true;
        } else if (strcmp(arguments[i], "--edit") == 0) {
            starts_editing = true;
        } else if (strcmp(arguments[i], "--no-ao") == 0) {
            ambient_occlusion_enabled = false;
        } else if (strcmp(arguments[i], "--grid") == 0 && i + 1 < argument_count) {
            char* end;
            long value = strtol(arguments[++i], &end, 10);
            if (*end || value < MIN_CELLS_PER_SIDE || value > 4096) fatalError("the grid size must be a number between %d and 4096", MIN_CELLS_PER_SIDE);
            grid_size = (int)value;
        } else if (strcmp(arguments[i], "--cells-per-vertex") == 0 && i + 1 < argument_count) {
            char* end;
            long value = strtol(arguments[++i], &end, 10);
            if (*end || value < 1 || value > 16) fatalError("the cells per vertex must be a number between 1 and 16");
            cells_per_vertex = (int)value;
        } else if (strcmp(arguments[i], "--threads") == 0 && i + 1 < argument_count) {
            char* end;
            long value = strtol(arguments[++i], &end, 10);
            if (*end || value < 1 || value > max_thread_count) fatalError("the number of threads must be between 1 and %d", max_thread_count);
            thread_count = (int)value;
        } else if (strcmp(arguments[i], "--no-pinning") == 0) {
            pins_threads = false;
        } else if (strcmp(arguments[i], "--damping") == 0 && i + 1 < argument_count) {
            char* end;
            damping = strtod(arguments[++i], &end);
            if (*end || !(damping >= 0.0 && damping <= 100.0)) fatalError("the damping must be a number between 0 and 100");
        } else if (strcmp(arguments[i], "--scene") == 0 && i + 1 < argument_count) {
            scene_name = arguments[++i];
        } else {
            printf("usage: %s [--scene NAME_OR_FILE] [--edit] [--3d] [--no-ao] [--grid SIZE] [--cells-per-vertex COUNT] [--damping VALUE] [--threads COUNT] [--no-pinning]\nscenes:", arguments[0]);
            static SceneFileList list;
            sceneDirectoryList(&list);
            for (int j = 0; j < list.count; j++) printf(" %s", list.names[j]);
            printf("\n");
            return strcmp(arguments[i], "--help") == 0 ? 0 : 1;
        }
    }
    if (grid_size * cells_per_vertex > 8192) fatalError("the simulation can't have more than 8192 cells per side");

    // All the memory the program will ever use, enough for the biggest resolution
    // that can be chosen in the interface. The system only provides it when used.
    int max_cells_per_side = 4096;
    {
        const double physical_memory = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE);
        while (max_cells_per_side > 1024
               && (double)simulationArenaSize(max_cells_per_side, max_thread_count) + (double)simulationScratchSize(max_cells_per_side) > 0.5 * physical_memory) {
            max_cells_per_side /= 2;
        }
    }
    if (grid_size * cells_per_vertex > max_cells_per_side) max_cells_per_side = grid_size * cells_per_vertex;
    // More vertices than this don't fit in most screens
    int max_vertices_per_side = max_cells_per_side < 2048 ? max_cells_per_side : 2048;
    if (grid_size > max_vertices_per_side) max_vertices_per_side = grid_size;
    const size_t scratch_size = simulationScratchSize(max_cells_per_side);
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(max_cells_per_side, max_thread_count) + scratch_size + 300 * 1024 * 1024);
    MemoryArena scratch = memoryArenaSplit(&arena, scratch_size);
    ThreadPool* pool = memoryArenaPushArray<ThreadPool>(&arena, 1);
    threadPoolInitialize(pool, &arena, max_thread_count);

    glfwSetErrorCallback(glfwErrorCallback);
    glfwInitVulkanLoader(vkGetInstanceProcAddr);
    if (!glfwInit()) fatalError("could not initialize GLFW");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_SCALE_FRAMEBUFFER, GLFW_TRUE);
    GLFWwindow* window = glfwCreateWindow(1280, 800, "ondas", nullptr, nullptr);
    if (!window) fatalError("could not create the window");

    Interface* interface = memoryArenaPushArray<Interface>(&arena, 1);
    interface->settings.grid_size = (uint32_t)grid_size;
    interface->settings.view_mode = starts_in_3d && !starts_editing ? VIEW_MODE_3D : VIEW_MODE_2D;
    interface->settings.amplitude_range = 0.6f;
    interface->cells_per_vertex = cells_per_vertex;
    interface->max_cells_per_side = max_cells_per_side;
    interface->max_vertices_per_side = max_vertices_per_side;
    interface->thread_count = thread_count;
    interface->max_thread_count = max_thread_count;
    interface->pins_threads = pins_threads;
    interface->simulation_speed = 0.3;
    interface->height_scale = 0.12f;
    interface->ambient_occlusion_enabled = ambient_occlusion_enabled;
    interface->orbit_enabled = true;
    interface->is_editing = starts_editing;
    interface->damping_override = damping;
    interfaceInitialize(interface, &arena, window);

    Renderer* renderer = memoryArenaPushArray<Renderer>(&arena, 1);
    rendererInitialize(renderer, &scratch, window, (uint32_t)max_vertices_per_side);

    // Names without a slash or an extension are scenes of the project
    {
        char path[MAX_PATH_LENGTH + 256];
        if (strpbrk(scene_name, "/.")) {
            snprintf(path, sizeof(path), "%s", scene_name);
        } else {
            char directory[MAX_PATH_LENGTH - 80];
            sceneDirectoryPath(directory, sizeof(directory));
            snprintf(path, sizeof(path), "%s/%.200s.scene", directory, scene_name);
        }
        if (!interfaceOpenScene(interface, path, &scratch)) fatalError("%s", interface->file_error);
    }

    Simulation* simulation = memoryArenaPushArray<Simulation>(&arena, 1);
    const size_t simulation_arena_start = arena.used;
    SimulationStatus* status = &interface->status;
    double pending_time = 0.0; // time that the simulation still has to advance
    double previous_time = glfwGetTime();
    double last_change_time = previous_time; // of anything that is drawn
    int outdated_frame_count = MAX_FRAMES_IN_FLIGHT; // whose amplitudes are not the last ones of the simulation

    while (!interface->should_quit) {
        // While nothing changes, wait instead of drawing the same image again. The interface
        // needs some frames after each change, for instance to fade what is behind a dialog
        const bool is_still = (interface->is_paused || !status->is_valid) && !interface->is_moving && glfwGetTime() - last_change_time > 0.25;
        interface->has_waited = is_still;
        if (is_still) {
            interfaceWaitForChange(interface);
            previous_time = glfwGetTime();
        }
        glfwPollEvents();
        double current_time = glfwGetTime();
        double elapsed = fmin(current_time - previous_time, 0.1); // avoid jumps after a stall
        previous_time = current_time;
        interfaceUpdate(interface, &scratch, window);
        pool->pins_threads = interface->pins_threads;
        if (interface->has_input) last_change_time = current_time;

        // A scene with errors leaves the previous simulation as it was
        if (interface->should_restart) {
            const Scene* scene = &interface->history[interface->history_position];
            interface->should_restart = false;
            pending_time = 0.0;
            status->error[0] = '\0';
            bool resolution_changed = status->cells_per_side != (int)interface->settings.grid_size * interface->cells_per_vertex;
            if (sceneValidate(scene, status->error, sizeof(status->error)) || resolution_changed) {
                arena.used = simulation_arena_start;
                status->cells_per_side = (int)interface->settings.grid_size * interface->cells_per_vertex;
                status->is_valid = simulationInitialize(simulation, &arena, &scratch, pool, interface->thread_count, scene, status->cells_per_side, max_thread_count, status->error, sizeof(status->error));
                status->irregular_cell_count = simulation->irregular_cell_count;
                status->time_step = simulation->time_step;
                status->speed_ratio = 1.0;
            }
            previous_time = glfwGetTime();
            last_change_time = previous_time;
            outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        } else if (status->is_valid && interface->should_step) {
            simulationAdvance(simulation, pool, interface->thread_count, simulation->time_step, 1, INFINITY);
            last_change_time = glfwGetTime();
            outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        } else if (status->is_valid && !interface->is_paused) {
            // If the simulation can't keep up it runs in slow motion, the time
            // step never changes.
            const double max_seconds_per_frame = 0.012;
            pending_time += elapsed * interface->simulation_speed;
            int wanted_steps = (int)(pending_time / simulation->time_step);
            if (wanted_steps > 0) {
                int step_count = simulationAdvance(simulation, pool, interface->thread_count, simulation->time_step, wanted_steps, max_seconds_per_frame);
                outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
                // The time of the steps that didn't fit is lost
                pending_time -= wanted_steps * simulation->time_step;
                status->speed_ratio += 0.1 * ((double)step_count / wanted_steps - status->speed_ratio);
            }
        }
        interface->should_step = false;
        status->time = status->is_valid ? simulation->time : 0.0;

        float* amplitudes = rendererBeginFrame(renderer);
        if (!amplitudes) {
            glfwWaitEventsTimeout(0.1);
            continue;
        }
        if (outdated_frame_count == 0) {
            // This frame already has them
        } else if (status->is_valid) {
            interface->settings.max_amplitude = simulationWriteVertices(simulation, pool, interface->thread_count, amplitudes, (int)interface->settings.grid_size, SOLID_AMPLITUDE);
        } else {
            interface->settings.max_amplitude = 0.0f;
            memset(amplitudes, 0, (size_t)interface->settings.grid_size * interface->settings.grid_size * sizeof(float));
        }
        if (outdated_frame_count > 0) outdated_frame_count--;
        rendererEndFrame(renderer, &interface->settings);
    }

    rendererShutdown(renderer);
    interfaceShutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
