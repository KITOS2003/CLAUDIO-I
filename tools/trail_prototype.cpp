// Compares the magnetic field of a scene computed directly with the one that is the velocity of its integral, see
// simulationUseTrail. Writes the field at some times, relative to nothing, as doubles.
// Arguments: scene, cells per side, threads, uses the trail (0 or 1, more: folds it each time that this number of steps pass), steps per unit of time (0: the most that is stable, only
// prints the milliseconds per step), output file, times...
#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"

#ifndef MAX_DISPLACEMENT
#define MAX_DISPLACEMENT 2.0
#endif

int main(int argument_count, char** arguments) {
    if (argument_count < 8) fatalError("see the comment at the start");
    const int n = atoi(arguments[2]), thread_count = atoi(arguments[3]), steps_per_time = atoi(arguments[5]);
    const int fold_steps = atoi(arguments[4]);
    const bool uses_trail = fold_steps > 0;
    const size_t scratch_size = simulationScratchSize(n);
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(n, 16) + scratch_size + 4 * (size_t)(n + 40) * (n + 40) * sizeof(Real) + (80 << 20));
    MemoryArena scratch = memoryArenaSplit(&arena, scratch_size);
    static ThreadPool pool;
    static Scene scene;
    static Simulation simulation;
    char error[256];
    threadPoolInitialize(&pool, &arena, 16);
    if (!sceneFileLoad(&scene, arguments[1], &scratch, error, sizeof(error))) fatalError("%s", error);
    if (!simulationInitialize(&simulation, &arena, &scratch, &pool, thread_count, &scene, n, 16, error, sizeof(error))) fatalError("%s", error);
    if (uses_trail) simulationUseTrail(&simulation, &arena);
    fprintf(stderr, "at least %.1f steps per unit of time\n", 1.0 / simulation.time_step);
    if (steps_per_time == 0) {
        // First until the trail is complete
        while (simulation.time < 0.5 || (fold_steps > 1 && simulation.time < 6.0)) simulationAdvance(&simulation, &pool, thread_count, simulation.time_step, 100, INFINITY);
        if (fold_steps > 1) {
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            simulationFoldTrail(&simulation, MAX_DISPLACEMENT);
            clock_gettime(CLOCK_MONOTONIC, &end);
            printf("one fold %.2f ms, then ", (double)(end.tv_sec - start.tv_sec) * 1e3 + (double)(end.tv_nsec - start.tv_nsec) * 1e-6);
        }
        for (int i = 0; i < 5; i++) {
            struct timespec start, end;
            clock_gettime(CLOCK_MONOTONIC, &start);
            const int count = simulationAdvance(&simulation, &pool, thread_count, simulation.time_step, 1 << 30, 0.6);
            clock_gettime(CLOCK_MONOTONIC, &end);
            printf("%.4f ", ((double)(end.tv_sec - start.tv_sec) + (double)(end.tv_nsec - start.tv_nsec) * 1e-9) / count * 1e3);
        }
        int trail_cells = 0;
        for (int row = 1; row <= simulation.rows && uses_trail; row++) trail_cells += simulation.trail_row_ends[row] ? simulation.trail_row_ends[row] - simulation.trail_row_starts[row] + 1 : 0;
        printf("ms per step, trail in %.0f%% of the grid\n", 100.0 * trail_cells / ((double)simulation.rows * simulation.columns));
        return 0;
    }
    if (steps_per_time * simulation.time_step < 1.0) fatalError("too few steps");
    FILE* file = fopen(arguments[6], "wb");
    int step = 0;
    for (int i = 7; i < argument_count; i++) {
        const int end = (int)lround(atof(arguments[i]) * steps_per_time);
        while (step < end) {
            const int until_fold = fold_steps > 1 ? fold_steps - step % fold_steps : end - step;
            step += simulationAdvance(&simulation, &pool, thread_count, 1.0 / steps_per_time, until_fold < end - step ? until_fold : end - step, INFINITY);
            if (fold_steps > 1 && step % fold_steps == 0) simulationFoldTrail(&simulation, MAX_DISPLACEMENT);
        }
        double max_integral = 0.0, max_trail = 0.0;
        for (int cell = 0; cell < n * n; cell++) {
            const int index = simulationCell(&simulation, cell % n, cell / n);
            const double value = uses_trail ? simulation.fields.velocity[index] : simulation.fields.displacement[index];
            fwrite(&value, sizeof(value), 1, file);
            max_integral = fmax(max_integral, fabs(simulation.fields.displacement[index]));
            // The faces inside of the metal grow too, and nothing reads them
            const bool is_open = simulation.has_fluid[index] && simulation.has_fluid[index - 1] && simulation.has_fluid[index - simulation.stride];
            if (uses_trail && is_open) max_trail = fmax(max_trail, fmax(fabs(simulation.trail[0][index]), fabs(simulation.trail[1][index])) / simulation.cell_size);
        }
        fprintf(stderr, "time %g: biggest displacement %.4g, trail %.4g\n", simulation.time, max_integral, max_trail);
    }
    fclose(file);
    return 0;
}
