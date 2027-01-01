// Prints the time of the preparation and the milliseconds per step.
// Arguments: cells per side, threads, seconds, scene, steps per pass (0 for automatic).
#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"

static Scene scene;
static Simulation simulation;
static ThreadPool pool;

static double secondsNow() {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

int main(int argument_count, char** arguments) {
    if (argument_count != 6) fatalError("usage: %s CELLS THREADS SECONDS SCENE_FILE STEPS_PER_PASS", arguments[0]);
    const int cells = atoi(arguments[1]), thread_count = atoi(arguments[2]), steps_per_pass = atoi(arguments[5]);
    const size_t scratch_size = simulationScratchSize(cells);
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(cells) + scratch_size + (80 << 20));
    MemoryArena scratch = memoryArenaSplit(&arena, scratch_size);
    threadPoolInitialize(&pool, &arena, thread_count);
    char error[256];
    double start = secondsNow();
    if (!sceneFileLoad(&scene, arguments[4], &scratch, error, sizeof(error))) fatalError("%s", error);
    if (!simulationInitialize(&simulation, &arena, &scratch, &pool, thread_count, &scene, cells, thread_count, error, sizeof(error))) fatalError("%s", error);
    printf("start %.2f s, ", secondsNow() - start);
    if (steps_per_pass > 0) simulation.steps_per_pass = steps_per_pass;
    // The first ones also wait for the memory
    simulationAdvance(&simulation, &pool, thread_count, simulation.time_step, 32, INFINITY);
    start = secondsNow();
    const int step_count = simulationAdvance(&simulation, &pool, thread_count, simulation.time_step, 1 << 30, atof(arguments[3]));
    printf("%.4f ms per step, %d steps per pass\n", (secondsNow() - start) / step_count * 1e3, simulation.steps_per_pass);
}
