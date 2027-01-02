#include "base.h"
#include "charge_statistics.h"
#include "electric_lines.h"
#include "gpu_simulation.h"
#include "image_file.h"
#include "interface.h"
#include "memory_arena.h"
#include "potential.h"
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
#include "charge_statistics.cpp"
#include "cut_cells.cpp"
#include "electric_lines.cpp"
#include "gpu_simulation.cpp"
#include "gpu_tables.cpp"
#include "image_file.cpp"
#include "interface.cpp"
#include "linear_algebra.cpp"
#include "memory_arena.cpp"
#include "potential.cpp"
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
    SimulationDevice simulation_device = SIMULATION_DEVICE_PROCESSOR;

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
        } else if (strcmp(arguments[i], "--device") == 0 && i + 1 < argument_count) {
            const char* names[] = {"automatic", "processor", "graphics"}; // in the order of SimulationDevice
            int device = 0;
            i++;
            while (device < 3 && strcmp(arguments[i], names[device]) != 0) device++;
            if (device == 3) fatalError("the device must be automatic, processor or graphics");
            simulation_device = (SimulationDevice)device;
        } else if (strcmp(arguments[i], "--scene") == 0 && i + 1 < argument_count) {
            scene_name = arguments[++i];
        } else {
            printf("usage: %s [--scene NAME_OR_FILE] [--edit] [--3d] [--no-ao] [--grid SIZE] [--cells-per-vertex COUNT] [--damping VALUE] [--threads COUNT] [--no-pinning] [--device automatic|processor|graphics]\nscenes:", arguments[0]);
            static SceneFileList list;
            sceneDirectoryList(&list);
            for (int j = 0; j < list.count; j++) printf(" %s", list.entries[j].name);
            printf("\n");
            return strcmp(arguments[i], "--help") == 0 ? 0 : 1;
        }
    }
    if (grid_size * cells_per_vertex > MAX_CELLS_PER_SIDE) fatalError("the simulation can't have more than %d cells per side", MAX_CELLS_PER_SIDE);

    // All the memory the program will ever use, enough for the biggest resolution
    // that can be chosen in the interface. The system only provides it when used.
    int max_cells_per_side = 4096;
    {
        const double physical_memory = (double)sysconf(_SC_PHYS_PAGES) * (double)sysconf(_SC_PAGESIZE);
        while (max_cells_per_side > 1024
               && (double)simulationArenaSize(max_cells_per_side) + (double)simulationScratchSize(max_cells_per_side) > 0.5 * physical_memory) {
            max_cells_per_side /= 2;
        }
    }
    if (grid_size * cells_per_vertex > max_cells_per_side) max_cells_per_side = grid_size * cells_per_vertex;
    // More vertices than this don't fit in most screens
    int max_vertices_per_side = max_cells_per_side < 2048 ? max_cells_per_side : 2048;
    if (grid_size > max_vertices_per_side) max_vertices_per_side = grid_size;
    const size_t scratch_size = simulationScratchSize(max_cells_per_side);
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(max_cells_per_side) + scratch_size + 9 * (size_t)max_vertices_per_side * max_vertices_per_side * sizeof(float) + 450 * 1024 * 1024);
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
    interface->settings.amplitude_range = DEFAULT_AMPLITUDE_RANGE;
    interface->cells_per_vertex = cells_per_vertex;
    interface->max_cells_per_side = max_cells_per_side;
    interface->max_vertices_per_side = max_vertices_per_side;
    interface->thread_count = interface->default_thread_count = thread_count;
    interface->max_thread_count = max_thread_count;
    interface->pins_threads = pins_threads;
    interface->simulation_speed = DEFAULT_SIMULATION_SPEED;
    interface->height_scale = DEFAULT_HEIGHT_SCALE;
    interface->ambient_occlusion_enabled = ambient_occlusion_enabled;
    interface->orbit_enabled = true;
    interface->weak_wave_boost = 1.0f;
    interface->shown_probe_time = DEFAULT_PROBE_TIME;
    interface->shown_statistics_time = DEFAULT_STATISTICS_TIME;
    interface->spectrum_averaging_time = DEFAULT_SPECTRUM_TIME;
    interface->solid_height = DEFAULT_SOLID_HEIGHT;
    interface->light_enabled = true;
    interface->averaging_time = DEFAULT_AVERAGING_TIME;
    interface->lines_per_charge = DEFAULT_LINES_PER_CHARGE;
    for (bool& is_automatic : interface->other_automatic_ranges) is_automatic = true;
    interface->color_bar_enabled = true;
    interface->is_editing = starts_editing;
    interface->damping_override = damping;
    interfaceInitialize(interface, &arena, window);

    Renderer* renderer = memoryArenaPushArray<Renderer>(&arena, 1);
    rendererInitialize(renderer, &scratch, window, (uint32_t)max_vertices_per_side);
    GpuSimulation* gpu = memoryArenaPushArray<GpuSimulation>(&arena, 1);
    interface->can_use_graphics_device = GRAPHICS_DEVICE_ENABLED && gpuSimulationInitialize(gpu, renderer, USES_DOUBLE ? 32 : 16, max_vertices_per_side);
    if (!interface->can_use_graphics_device && simulation_device != SIMULATION_DEVICE_PROCESSOR) {
        if (GRAPHICS_DEVICE_ENABLED || simulation_device == SIMULATION_DEVICE_GRAPHICS) fprintf(stderr, "the graphics device can't have the simulation, the processor does it\n");
        simulation_device = SIMULATION_DEVICE_PROCESSOR;
    }
    interface->simulation_device = simulation_device;

    // Names without a slash or an extension are scenes of the project
    {
        char path[MAX_PATH_LENGTH + 256];
        if (strpbrk(scene_name, "/.")) {
            snprintf(path, sizeof(path), "%s", scene_name);
        } else if (!sceneDirectoryFind(scene_name, path, sizeof(path))) fatalError("there is no scene called '%s', --help lists them", scene_name);
        if (!interfaceOpenScene(interface, path, &scratch)) fatalError("%s", interface->file_error);
    }

    int boundary_vertex_count = 0;
    int* boundary_vertices = memoryArenaPushArrayUncleared<int>(&arena, (size_t)max_vertices_per_side * max_vertices_per_side);
    float* boundary_amplitudes = memoryArenaPushArrayUncleared<float>(&arena, (size_t)max_vertices_per_side * max_vertices_per_side);
    bool boundary_is_outdated = false;
    float* averages = memoryArenaPushArrayUncleared<float>(&arena, (size_t)max_vertices_per_side * max_vertices_per_side);
    float* flows = memoryArenaPushArrayUncleared<float>(&arena, 2 * (size_t)max_vertices_per_side * max_vertices_per_side);
    float* electric_field = memoryArenaPushArrayUncleared<float>(&arena, 2 * (size_t)max_vertices_per_side * max_vertices_per_side);
    float* displacement = memoryArenaPushArrayUncleared<float>(&arena, 2 * (size_t)max_vertices_per_side * max_vertices_per_side);
    double average_start_time = 0.0, average_last_time = 0.0, flow_start_time = 0.0, flow_last_time = 0.0;
    Quantity last_quantity = interface->quantity;
    Simulation* simulation = memoryArenaPushArray<Simulation>(&arena, 1);
    interface->simulation = simulation;
    interface->averages = averages;
    interface->flows = flows;
    interface->electric_field = electric_field;
    interface->displacement = displacement;
    Potential* potential = memoryArenaPushArray<Potential>(&arena, 1);
    potentialInitialize(potential, &arena);
    ElectricLines* electric_lines = memoryArenaPushArray<ElectricLines>(&arena, 1);
    electricLinesInitialize(electric_lines, &arena, max_cells_per_side, max_vertices_per_side, max_thread_count);
    ChargeStatistics* statistics = memoryArenaPushArray<ChargeStatistics>(&arena, 1);
    chargeStatisticsInitialize(statistics, &arena);
    interface->statistics = statistics;
    bool had_statistics = false, had_energies = false, had_spectrum = false;
    bool had_field_lines = false, had_equipotentials = false;
    double last_lines_per_charge = interface->lines_per_charge;
    const size_t simulation_arena_start = arena.used;
    const size_t simulation_scratch_start = scratch.used;
    SimulationStatus* status = &interface->status;
    int last_movement_count = 0; // of the simulation
    SimulationDevice last_simulation_device = simulation_device;
    bool should_start_gpu = false;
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
        if (interface->is_recording) elapsed = 1.0 / 60.0; // the images can take longer to be saved
        interface->drawn_amplitudes = gpu->has_started ? renderer->frames[renderer->frame_index].amplitudes : nullptr;
        interfaceUpdate(interface, &scratch, window);
        pool->pins_threads = interface->pins_threads;
        if (interface->has_input) last_change_time = current_time;

        // The graphics device only has the waves. What is asked for later moves the simulation to the processor
        {
            const bool needs_processor = interface->dragged_shape >= 0 || interface->quantity != QUANTITY_WAVE || interface->probe_count > 0 || interface->has_profile || interface->meter_count > 0 || interface->powers_are_shown || interface->flow_arrows_enabled || interface->field_arrows_enabled || interface->current_arrows_enabled
                || interface->settings.field_lines_enabled || interface->settings.equipotentials_enabled;
            const bool is_slow = interface->simulation_device == SIMULATION_DEVICE_AUTOMATIC && gpuSimulationIsSlow(gpu);
            if (interface->simulation_device != last_simulation_device) {
                last_simulation_device = interface->simulation_device;
                should_start_gpu = !gpu->has_started;
                status->notice = nullptr;
            }
            const bool uses_processor = interface->simulation_device == SIMULATION_DEVICE_PROCESSOR;
            const bool moves = gpu->has_started && (uses_processor || needs_processor || is_slow), starts = should_start_gpu && !uses_processor && status->is_valid;
            if (interface->should_restart) {
                // It starts after it
            } else if (moves) {
                gpuSimulationMoveToProcessor(gpu, simulation);
                status->notice = uses_processor ? nullptr
                    : is_slow ? "The graphics card was slower than the processor, that continues until the next restart. If its memory is full, closing other programs can help."
                    : "The processor continues until the next restart, the graphics card can only show the magnetic field.";
            } else if (starts) {
                should_start_gpu = false;
                if (needs_processor) status->notice = "The processor does it until the next restart, the graphics card can only show the magnetic field.";
                else if (!gpuSimulationStart(gpu, simulation, pool, interface->thread_count, (int)interface->settings.grid_size)) {
                    status->notice = "The processor does this one. The graphics card can't have charges, shapes that move, less than 64 cells per side, more than one per vertex, nor more than what fits in its memory.";
                }
            }
            if ((moves || starts) && !interface->should_restart) {
                outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
                if (moves) interface->should_restart_average = true;
                previous_time = last_change_time = glfwGetTime();
                elapsed = 0.0;
            }
            status->uses_graphics_device = gpu->has_started;
        }

        // What is dragged. The first time the simulation has to be prepared for it
        if (interface->dragged_shape >= 0 && status->is_valid && !interface->should_restart) {
            const Scene* scene = &interface->history[interface->history_position];
            if (!simulationIsMovable(simulation, interface->dragged_shape)) {
                status->is_valid = simulationMakeMovable(simulation, &arena, simulation_arena_start, &scratch, simulation_scratch_start, pool, interface->thread_count, scene, (uint64_t)1 << interface->dragged_shape, status->error, sizeof(status->error));
                status->time_step = simulation->time_step;
                boundary_is_outdated = true;
                outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
                // It can take longer than a frame
                previous_time = glfwGetTime();
                elapsed = 0.0;
            }
            if (status->is_valid) simulationDragShape(simulation, interface->dragged_shape, interface->dragged_shift);
        } else if (interface->dragged_shape < 0 && status->is_valid) {
            simulationReleaseShapes(simulation);
        }

        for (int i = 0; i < MAX_SHAPES && status->is_valid; i++) {
            if (interface->toggled_switches >> i & 1) simulationSetSwitch(simulation, i, !(simulation->closed_switches >> i & 1));
        }
        interface->toggled_switches = 0;

        // A scene with errors leaves the previous simulation as it was
        if (interface->should_restart) {
            const Scene* scene = &interface->history[interface->history_position];
            interface->should_restart = false;
            pending_time = 0.0;
            interface->should_restart_average = true;
            interface->probe_samples->count = 0;
            interface->meter_samples->count = interface->power_samples->count = 0;
            status->error[0] = '\0';
            bool resolution_changed = status->cells_per_side != (int)interface->settings.grid_size * interface->cells_per_vertex;
            if (sceneValidate(scene, status->error, sizeof(status->error)) || resolution_changed) {
                arena.used = simulation_arena_start;
                scratch.used = simulation_scratch_start; // the previous one may still have a part of it, if something moved
                status->cells_per_side = (int)interface->settings.grid_size * interface->cells_per_vertex;
                gpuSimulationStop(gpu); // it reads the simulation
                status->is_valid = simulationInitialize(simulation, &arena, &scratch, pool, interface->thread_count, scene, status->cells_per_side, max_thread_count, status->error, sizeof(status->error));
                if (status->is_valid) {
                    potentialStart(potential, &scratch, pool, interface->thread_count, simulation, scene);
                    electricLinesStart(electric_lines, &scratch, simulation);
                    chargeStatisticsStart(statistics, simulation);
                    interfaceStartMeasures(interface);
                }
                status->time_step = simulation->time_step;
                status->speed_ratio = 1.0;
                status->notice = nullptr;
                should_start_gpu = true;
                boundary_vertex_count = last_movement_count = 0;
                boundary_is_outdated = true;
            }
            previous_time = glfwGetTime();
            last_change_time = previous_time;
            outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        } else if (gpu->has_started && interface->should_step) {
            gpuSimulationRequest(gpu, 1);
            last_change_time = glfwGetTime();
        } else if (status->is_valid && interface->should_step) {
            simulationAdvance(simulation, pool, interface->thread_count, simulation->time_step, 1, INFINITY);
            interfaceSampleProbes(interface, pool);
            boundary_is_outdated = boundary_is_outdated || simulation->movement_count != last_movement_count;
            last_movement_count = simulation->movement_count;
            last_change_time = glfwGetTime();
            outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        } else if (status->is_valid && !interface->is_paused) {
            // If the simulation can't keep up it runs in slow motion, the time
            // step never changes.
            const double max_seconds_per_frame = interface->is_recording ? INFINITY : 0.012;
            pending_time += elapsed * interface->simulation_speed;
            int wanted_steps = (int)(pending_time / simulation->time_step);
            // A step alone takes almost as long as a whole pass, so what is left after the whole ones waits for the next frame
            const int steps_per_pass = gpu->has_started ? gpu->steps_per_pass : simulation->steps_per_pass;
            if (wanted_steps > steps_per_pass) wanted_steps -= wanted_steps % steps_per_pass;
            if (wanted_steps > 0) {
                int step_count = gpu->has_started ? gpuSimulationRequest(gpu, wanted_steps)
                    : simulationAdvance(simulation, pool, interface->thread_count, simulation->time_step, wanted_steps, max_seconds_per_frame);
                if (!gpu->has_started) interfaceSampleProbes(interface, pool);
                boundary_is_outdated = boundary_is_outdated || simulation->movement_count != last_movement_count;
                last_movement_count = simulation->movement_count;
                if (!gpu->has_started) outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
                // The time of the steps that didn't fit is lost
                pending_time -= wanted_steps * simulation->time_step;
                status->speed_ratio += 0.1 * ((double)step_count / wanted_steps - status->speed_ratio);
            }
        }
        interface->should_step = false;
        status->time = !status->is_valid ? 0.0 : gpu->has_started ? gpu->time : simulation->time;

        if (interface->quantity != last_quantity) {
            const bool had_averages = last_quantity == QUANTITY_AVERAGE_AMPLITUDE || last_quantity == QUANTITY_AVERAGE_ENERGY;
            // They are only computed when they are shown, and each one has its own
            if (!had_averages || interface->quantity == QUANTITY_AVERAGE_AMPLITUDE || interface->quantity == QUANTITY_AVERAGE_ENERGY) interface->should_restart_average = true;
            last_quantity = interface->quantity;
            outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        }
        {
            const RenderSettings* settings = &interface->settings;
            if (settings->field_lines_enabled != had_field_lines || settings->equipotentials_enabled != had_equipotentials || interface->lines_per_charge != last_lines_per_charge) outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
            had_field_lines = settings->field_lines_enabled;
            had_equipotentials = settings->equipotentials_enabled;
            last_lines_per_charge = interface->lines_per_charge;
        }
        if (interface->should_restart_average) outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        const bool restarts_flow = interface->should_restart_average || !interface->has_flows;

        float* amplitudes = rendererBeginFrame(renderer);
        if (!amplitudes) {
            glfwWaitEventsTimeout(0.1);
            continue;
        }
        const bool has_statistics = interface->statistics_are_shown && !interface->is_editing && status->is_valid && simulation->free_charge_count > 0 && !gpu->has_started;
        const bool has_energies = has_statistics && interface->energies_are_shown;
        const bool has_spectrum = has_statistics && interface->spectrum_is_shown;
        if (has_statistics != had_statistics || has_energies != had_energies || has_spectrum != had_spectrum) outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
        // Paused there is time for the exact static field
        const bool needs_correction = interface->is_paused && simulation->uncorrected_charge_count > 0;
        if (status->is_valid && (outdated_frame_count > 0 || needs_correction) && !gpu->has_started) {
            const bool has_vectors = interface->settings.view_mode == VIEW_MODE_2D && !interface->is_editing && (interface->flow_arrows_enabled || interface->field_arrows_enabled || interface->current_arrows_enabled || interface->has_profile);
            if (has_vectors || has_energies || interface->meter_count > 0 || interface->settings.field_lines_enabled || interface->quantity == QUANTITY_ENERGY || interface->quantity == QUANTITY_AVERAGE_ENERGY || interface->quantity == QUANTITY_ENERGY_FLOW || interface->quantity == QUANTITY_ELECTRIC_FIELD || interface->quantity == QUANTITY_CURRENT || interface->quantity == QUANTITY_WORK || interface->quantity == QUANTITY_CHARGE
                || (simulation->has_conductors && (interface->settings.equipotentials_enabled || interface->quantity == QUANTITY_POTENTIAL))) {
                simulationUpdateStaticField(simulation, pool, interface->thread_count, interface->is_paused);
                if (needs_correction) outdated_frame_count = MAX_FRAMES_IN_FLIGHT;
            }
        }
        if (has_statistics && outdated_frame_count > 0) {
            chargeStatisticsUpdate(statistics, pool, interface->thread_count, simulation, has_energies, had_statistics);
            if (has_spectrum) chargeStatisticsUpdateSpectrum(statistics, pool, interface->thread_count, simulation, interface->spectrum_averaging_time, had_spectrum);
            last_change_time = glfwGetTime(); // they are drawn in the next frame
        }
        had_statistics = has_statistics;
        had_energies = has_energies;
        had_spectrum = has_spectrum;
        // The lines, and the potential that they or the colors need
        if (status->is_valid && outdated_frame_count > 0 && !gpu->has_started) {
            RenderSettings* settings = &interface->settings;
            const int vertices_per_side = (int)settings->grid_size, cells_per_vertex = simulation->cells_per_side / vertices_per_side;
            uint16_t* phases = renderer->frames[renderer->frame_index].phases;
            settings->line_shift = cells_per_vertex % 2 ? 0.0f : 0.5f / (float)cells_per_vertex;
            if (settings->equipotentials_enabled || interface->quantity == QUANTITY_POTENTIAL) potentialUpdate(potential, pool, interface->thread_count, simulation);
            // Without charges the distance between lines comes from the values of the field lines, also for the equipotential ones
            const bool has_charges = simulation->charge_count + simulation->still_charge_count > 0;
            if (settings->field_lines_enabled || (settings->equipotentials_enabled && !has_charges)) electricLinesUpdate(electric_lines, pool, interface->thread_count, simulation, vertices_per_side);
            if (settings->field_lines_enabled || settings->equipotentials_enabled) {
                const double spacing = electricLinesSpacing(electric_lines, simulation, interface->lines_per_charge);
                if (settings->field_lines_enabled) electricLinesWritePhases(electric_lines, pool, interface->thread_count, simulation, spacing, phases, vertices_per_side);
                if (settings->equipotentials_enabled) potentialWritePhases(potential, pool, interface->thread_count, simulation, spacing, phases, vertices_per_side);
            }
            interface->line_notice = settings->field_lines_enabled && !electric_lines->is_valid ? "Too many obstacles for field lines" : nullptr;
        }
        if (outdated_frame_count == 0) {
            // This frame already has them
        } else if (status->is_valid && interface->quantity == QUANTITY_ENERGY_FLOW) {
            interface->should_restart_average = false; // see below
        } else if (status->is_valid && interface->quantity == QUANTITY_POTENTIAL) {
            interface->should_restart_average = false;
            interface->settings.max_amplitude = potentialWriteVertices(potential, pool, interface->thread_count, simulation, averages, amplitudes, (int)interface->settings.grid_size, SOLID_AMPLITUDE);
        } else if (status->is_valid && interface->quantity != QUANTITY_WAVE) {
            // All the time counts the same until the averages have as much as they remember
            float weight = 1.0f;
            if (interface->should_restart_average) average_start_time = simulation->time;
            else if (simulation->time > average_last_time) weight = (float)((simulation->time - average_last_time) / fmin(simulation->time - average_start_time, interface->averaging_time));
            else weight = 0.0f;
            interface->should_restart_average = false;
            average_last_time = simulation->time;
            interface->settings.max_amplitude = simulationWriteQuantity(simulation, pool, interface->thread_count, interface->quantity, averages, fminf(weight, 1.0f),
                amplitudes, (int)interface->settings.grid_size, SOLID_AMPLITUDE);
        } else if (status->is_valid) {
            interface->should_restart_average = false;
            interface->settings.max_amplitude = simulationWriteVertices(simulation, pool, interface->thread_count, amplitudes, (int)interface->settings.grid_size, SOLID_AMPLITUDE);
        } else {
            interface->should_restart_average = false;
            interface->settings.max_amplitude = 0.0f;
            memset(amplitudes, 0, (size_t)interface->settings.grid_size * interface->settings.grid_size * sizeof(float));
        }
        // The flow has its own average, that can start while the other one goes on
        {
            const bool is_shown = interface->quantity == QUANTITY_ENERGY_FLOW;
            const bool is_measured = !interface->is_editing && interface->settings.view_mode == VIEW_MODE_2D && (interface->flow_arrows_enabled || interface->has_profile);
            const bool is_needed = status->is_valid && (is_shown || is_measured), writes_vertices = is_shown && outdated_frame_count > 0;
            if (is_needed && (restarts_flow || simulation->time > flow_last_time || writes_vertices)) {
                float weight = 1.0f;
                if (restarts_flow) flow_start_time = simulation->time;
                else if (simulation->time > flow_last_time) weight = (float)((simulation->time - flow_last_time) / fmin(simulation->time - flow_start_time, interface->averaging_time));
                else weight = 0.0f;
                flow_last_time = simulation->time;
                const float max_strength = simulationAverageFlow(simulation, pool, interface->thread_count, flows, fminf(weight, 1.0f),
                    writes_vertices ? amplitudes : nullptr, (int)interface->settings.grid_size, SOLID_AMPLITUDE);
                if (writes_vertices) interface->settings.max_amplitude = max_strength;
                // What uses them is drawn in the next frame
                if (restarts_flow) last_change_time = glfwGetTime();
            }
            interface->has_flows = is_needed;
        }
        {
            const bool can_show = status->is_valid && !interface->is_editing && interface->settings.view_mode == VIEW_MODE_2D, needs_current = can_show && interface->current_arrows_enabled, needs_field = can_show && interface->field_arrows_enabled;
            if ((needs_field || needs_current) && (outdated_frame_count > 0 || !(needs_current ? interface->has_current : interface->has_electric_field))) {
                (needs_current ? simulationCurrent : simulationElectricField)(simulation, pool, interface->thread_count, electric_field, (int)interface->settings.grid_size);
                last_change_time = glfwGetTime(); // they are drawn in the next frame
            }
            interface->has_electric_field = needs_field;
            interface->has_current = needs_current;
        }
        {
            const bool is_needed = status->is_valid && !interface->is_editing && interface->settings.view_mode == VIEW_MODE_2D && interface->quantity == QUANTITY_CHARGE;
            if (is_needed && (outdated_frame_count > 0 || !interface->has_displacement)) {
                simulationUpdateSquareCharges(simulation, pool, interface->thread_count);
                interface->max_displacement = simulationDisplacement(simulation, pool, interface->thread_count, displacement, (int)interface->settings.grid_size);
                last_change_time = glfwGetTime(); // the surfaces are drawn in the next frame
            }
            interface->has_displacement = is_needed;
        }
        if (outdated_frame_count > 0 && boundary_is_outdated && status->is_valid) {
            const size_t scratch_start = scratch.used;
            simulationUpdateBoundaryPoints(simulation);
            status->irregular_cell_count = 0;
            for (int row = 1; row <= simulation->rows; row++) status->irregular_cell_count += simulation->row_end_irregular[row] - simulation->row_first_irregular[row];
            Vector2* offsets = memoryArenaPushArrayUncleared<Vector2>(&scratch, simulation->boundary_point_count);
            boundary_vertex_count = simulationBoundaryVertices(simulation, &scratch, (int)interface->settings.grid_size, boundary_vertices, offsets);
            for (int i = 0; i < boundary_vertex_count; i++) boundary_amplitudes[i] = solidAmplitude(offsets[i].x, offsets[i].y);
            scratch.used = scratch_start;
            boundary_is_outdated = false;
        }
        if (outdated_frame_count > 0) {
            for (int i = 0; i < boundary_vertex_count; i++) amplitudes[boundary_vertices[i]] = boundary_amplitudes[i];
            outdated_frame_count--;
            gpu->frame_versions[renderer->frame_index] = -1; // these are the ones of the start
            // It never decreases, not even with a restart: then what grows or decays can be seen
            RenderSettings* settings = &interface->settings;
            if (interface->automatic_range) settings->amplitude_range = fmaxf(fmaxf(settings->max_amplitude, settings->amplitude_range), lowestRange(interface->quantity));
        }
        // The ones of the last time that these amplitudes were written
        else if (gpu->has_started && gpu->has_max_amplitude[renderer->frame_index]) {
            RenderSettings* settings = &interface->settings;
            settings->max_amplitude = *(const float*)gpu->max_amplitudes[renderer->frame_index].data;
            if (interface->automatic_range) settings->amplitude_range = fmaxf(fmaxf(settings->max_amplitude, settings->amplitude_range), lowestRange(interface->quantity));
        }
        CapturedImage image;
        const bool saves_image = interface->image_countdown > 0 && --interface->image_countdown == 0, captures = saves_image || interface->is_recording;
        rendererEndFrame(renderer, &interface->settings, captures ? &image : nullptr);
        if (captures) {
            // Only the view, without the panel
            const RenderSettings* settings = &interface->settings;
            const int x = (int)fminf(fmaxf(settings->viewport_x, 0.0f), (float)image.width), y = (int)fminf(fmaxf(settings->viewport_y, 0.0f), (float)image.height);
            const int width = (int)fminf(settings->viewport_width, (float)(image.width - x)), height = (int)fminf(settings->viewport_height, (float)(image.height - y));
            const bool has_pixels = image.pixels && width > 0 && height > 0;
            const uint8_t* pixels = has_pixels ? image.pixels + 4 * ((size_t)y * image.width + x) : nullptr;
            char path[MAX_PATH_LENGTH + 32];
            if (saves_image) {
                interfaceCapturePath(interface, ".png", path, sizeof(path));
                const bool is_saved = has_pixels && imageFileSave(path, pixels, 4 * image.width, width, height, image.is_bgr, &scratch);
                snprintf(interface->saved_message, sizeof(interface->saved_message), is_saved ? "Saved %s" : "Could not save %s", path);
            }
            if (interface->is_recording) {
                snprintf(path, sizeof(path), "%s/%05d.png", interface->recording_path, interface->recorded_frame_count);
                if (has_pixels && imageFileSave(path, pixels, 4 * image.width, width, height, image.is_bgr, &scratch)) {
                    interface->recorded_frame_count++;
                } else {
                    interface->is_recording = false;
                    snprintf(interface->saved_message, sizeof(interface->saved_message), "Could not save %s", path);
                }
            }
            last_change_time = glfwGetTime();
        }
    }

    gpuSimulationShutdown(gpu);
    rendererShutdown(renderer);
    interfaceShutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
