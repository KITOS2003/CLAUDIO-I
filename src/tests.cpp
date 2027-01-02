// Compares the simulation with exact solutions of the wave equation. Doubling
// the resolution must divide the error by about 4.

#include "alignment.h"
#include "base.h"
#include "charge_statistics.h"
#include "cut_cells.h"
#include "memory_arena.h"
#include "scene.h"
#include "scene_file.h"
#include "simulation.h"
#include "thread_pool.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

// Unity build
#include "alignment.cpp"
#include "base.cpp"
#include "charge_statistics.cpp"
#include "cut_cells.cpp"
#include "electric_lines.cpp"
#include "memory_arena.cpp"
#include "potential.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"

struct ExactSolution {
    const char* name;
    double end_time;
    void (*createScene)(Scene* scene);
    double (*evaluate)(double x, double y, double t);
};

static const double DISC_X = 0.0137, DISC_Y = -0.0211, DISC_RADIUS = 0.7313;
static const double SQUARE_ANGLE = 0.41, SQUARE_SIDE = 1.1;
static const double WAVE_FREQUENCY = 3.0 * M_PI;

static Scene* emptyScene(Scene* scene, BoundaryCondition edges) {
    *scene = {};
    scene->wave_speed = 1.0;
    int condition = sceneAddBoundaryCondition(scene, edges);
    for (int& edge : scene->edge_conditions) edge = condition;
    return scene;
}

static void addTiltedSquare(Scene* scene, int condition) {
    double c = cos(SQUARE_ANGLE), s = sin(SQUARE_ANGLE), half = 0.5 * SQUARE_SIDE;
    Vector2 corners[4];
    for (int i = 0; i < 4; i++) {
        double x = (i == 0 || i == 3) ? -half : half, y = i < 2 ? -half : half;
        corners[i] = {x * c - y * s, x * s + y * c};
    }
    sceneBeginShape(scene, SHAPE_CONTAINER);
    for (int i = 0; i < 4; i++) {
        Vector2 a = corners[i], b = corners[(i + 1) % 4];
        // A Bezier curve with its control points in a line, but not evenly spaced
        Vector2 p1 = {a.x + 0.2 * (b.x - a.x), a.y + 0.2 * (b.y - a.y)}, p2 = {a.x + 0.5 * (b.x - a.x), a.y + 0.5 * (b.y - a.y)};
        sceneAddCurve(scene, condition, curveCubicBezier(a, p1, p2, b));
    }
}

static double squareMode(double x, double y, double t, bool is_fixed) {
    double c = cos(SQUARE_ANGLE), s = sin(SQUARE_ANGLE);
    double a = (x * c + y * s) / SQUARE_SIDE + 0.5, b = (-x * s + y * c) / SQUARE_SIDE + 0.5;
    double mode = is_fixed ? sin(M_PI * a) * sin(2.0 * M_PI * b) : cos(M_PI * a) * cos(2.0 * M_PI * b);
    return mode * cos(sqrt(5.0) * M_PI / SQUARE_SIDE * t);
}

static double discMode(double x, double y, double t, double root) {
    double k = root / DISC_RADIUS;
    return j0(k * hypot(x - DISC_X, y - DISC_Y)) * cos(k * t);
}

static double travellingWave(double x, double t) {
    return sin(WAVE_FREQUENCY * (t - x - 1.0));
}

// Axisymmetric mode of a disc with another one inside where the waves have other speed
static double lensMode(double x, double y, double t, double lens_radius, double lens_speed, double frequency) {
    const double r = hypot(x - DISC_X, y - DISC_Y), k = frequency / lens_speed;
    if (r <= lens_radius) return j0(k * r) * cos(frequency * t);
    // The value and the slope are continuous. The wronskian is 2 / (pi * lens_radius)
    const double value = j0(k * lens_radius), slope = -k * j1(k * lens_radius), z = frequency * lens_radius;
    const double a = 0.5 * M_PI * lens_radius * (-value * frequency * y1(z) - slope * y0(z));
    const double b = 0.5 * M_PI * lens_radius * (slope * j0(z) + value * frequency * j1(z));
    return (a * j0(frequency * r) + b * y0(frequency * r)) * cos(frequency * t);
}

static const double LENS_RADIUS = 0.4127, SLAB_START = 0.1371;

// The same with a jump of the slope, and with the shape cos(order * angle). The slope along
// the boundary is not zero, unlike in the axisymmetric ones.
static double kinkedLensMode(double x, double y, double t, int order, double lens_speed, double slope_ratio, double frequency) {
    const double r = hypot(x - DISC_X, y - DISC_Y), angle = atan2(y - DISC_Y, x - DISC_X), k = frequency / lens_speed;
    const double shape = cos(order * angle) * cos(frequency * t);
    if (r <= LENS_RADIUS) return jn(order, k * r) * shape;
    const double z = frequency * LENS_RADIUS, value = jn(order, k * LENS_RADIUS);
    const double slope = 0.5 * k * (jn(order - 1, k * LENS_RADIUS) - jn(order + 1, k * LENS_RADIUS)) / slope_ratio;
    const double slope_j = 0.5 * frequency * (jn(order - 1, z) - jn(order + 1, z)), slope_y = 0.5 * frequency * (yn(order - 1, z) - yn(order + 1, z));
    const double a = 0.5 * M_PI * LENS_RADIUS * (value * slope_y - slope * yn(order, z)), b = 0.5 * M_PI * LENS_RADIUS * (slope * jn(order, z) - value * slope_j);
    return (a * jn(order, frequency * r) + b * yn(order, frequency * r)) * shape;
}

static void createLensScene(Scene* scene, double lens_speed, double slope_ratio = 1.0) {
    emptyScene(scene, {BOUNDARY_NEUMANN});
    sceneAddEllipse(scene, SHAPE_CONTAINER, 0, {DISC_X, DISC_Y}, DISC_RADIUS, DISC_RADIUS, 17.0);
    sceneAddEllipse(scene, SHAPE_LENS, 0, {DISC_X, DISC_Y}, LENS_RADIUS, LENS_RADIUS, 5.0);
    scene->shapes[1].wave_speed = lens_speed;
    scene->shapes[1].slope_ratio = slope_ratio;
}

static const ExactSolution EXACT_SOLUTIONS[] = {
    {"disc, Dirichlet", 1.0,
     [](Scene* scene) { sceneAddEllipse(emptyScene(scene, {BOUNDARY_DIRICHLET}), SHAPE_CONTAINER, 0, {DISC_X, DISC_Y}, DISC_RADIUS, DISC_RADIUS, 17.0); },
     [](double x, double y, double t) { return discMode(x, y, t, 5.520078110286311); }},
    {"disc, Neumann", 1.0,
     [](Scene* scene) { sceneAddEllipse(emptyScene(scene, {BOUNDARY_NEUMANN}), SHAPE_CONTAINER, 0, {DISC_X, DISC_Y}, DISC_RADIUS, DISC_RADIUS, 17.0); },
     [](double x, double y, double t) { return discMode(x, y, t, 7.015586669815619); }},
    {"tilted Bezier square, Dirichlet", 1.0,
     [](Scene* scene) { addTiltedSquare(emptyScene(scene, {BOUNDARY_DIRICHLET}), 0); },
     [](double x, double y, double t) { return squareMode(x, y, t, true); }},
    {"tilted Bezier square, Neumann", 1.0,
     [](Scene* scene) { addTiltedSquare(emptyScene(scene, {BOUNDARY_NEUMANN}), 0); },
     [](double x, double y, double t) { return squareMode(x, y, t, false); }},
    {"domain edges, Dirichlet", 1.0,
     [](Scene* scene) { emptyScene(scene, {BOUNDARY_DIRICHLET}); },
     [](double x, double y, double t) { return sin(M_PI * x) * sin(1.5 * M_PI * (y + 1.0)) * cos(sqrt(3.25) * M_PI * t); }},
    {"periodic plane wave", 1.0,
     [](Scene* scene) { emptyScene(scene, {BOUNDARY_PERIODIC}); },
     [](double x, double y, double t) { return sin(M_PI * (2.0 * x + y) - sqrt(5.0) * M_PI * t); }},
    {"oscillating Dirichlet to absorbing", 1.5,
     [](Scene* scene) {
         emptyScene(scene, {BOUNDARY_PERIODIC});
         scene->edge_conditions[EDGE_LEFT] = sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 1.0, WAVE_FREQUENCY, 0.0});
         scene->edge_conditions[EDGE_RIGHT] = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING});
     },
     [](double x, double, double t) { return travellingWave(x, t); }},
    {"oscillating Neumann to absorbing", 1.5,
     [](Scene* scene) {
         emptyScene(scene, {BOUNDARY_PERIODIC});
         scene->edge_conditions[EDGE_LEFT] = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, WAVE_FREQUENCY, WAVE_FREQUENCY, 90.0});
         scene->edge_conditions[EDGE_RIGHT] = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING});
     },
     [](double x, double, double t) { return travellingWave(x, t); }},
    {"slow lens in a disc", 1.0,
     [](Scene* scene) { createLensScene(scene, 0.5); },
     [](double x, double y, double t) { return lensMode(x, y, t, LENS_RADIUS, 0.5, 5.81845533696308); }},
    {"fast lens in a disc", 1.0,
     [](Scene* scene) { createLensScene(scene, 2.0); },
     [](double x, double y, double t) { return lensMode(x, y, t, LENS_RADIUS, 2.0, 12.9813511793405); }},
    {"through a lens to absorbing", 1.0, // the lens goes out of the domain
     [](Scene* scene) {
         const double frequency = 2.0 * M_PI, z = frequency * (-1.0 - SLAB_START), a = cos(z), b = -2.0 * sin(z);
         emptyScene(scene, {BOUNDARY_PERIODIC});
         scene->edge_conditions[EDGE_LEFT] = sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, hypot(a, b), frequency, atan2(b, a) * 180.0 / M_PI});
         scene->edge_conditions[EDGE_RIGHT] = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING});
         sceneAddRectangle(scene, SHAPE_LENS, 1, {{SLAB_START + 1.0, 0.0}, 2.0, 3.0, 0.0});
         scene->shapes[0].wave_speed = 0.5;
     },
     [](double x, double, double t) {
         const double frequency = 2.0 * M_PI, z = frequency * (x - SLAB_START);
         return x > SLAB_START ? sin(frequency * t - 2.0 * z) : sin(frequency * t) * cos(z) - 2.0 * cos(frequency * t) * sin(z);
     }},
    {"light in a disc, magnetic field out", 1.0,
     [](Scene* scene) { createLensScene(scene, 1.0 / 1.5, 2.25); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 2, 1.0 / 1.5, 2.25, 7.464858096413637); }},
    {"slope 2.25 times smaller inside", 1.0,
     [](Scene* scene) { createLensScene(scene, 1.0 / 1.5, 1.0 / 2.25); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 2, 1.0 / 1.5, 1.0 / 2.25, 6.502654998491514); }},
    {"fast lens with a slope jump", 1.0,
     [](Scene* scene) { createLensScene(scene, 2.0, 1.0 / 0.3); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 3, 2.0, 1.0 / 0.3, 11.9053464181376); }},
    {"same speed, slope 10 times bigger", 1.0,
     [](Scene* scene) { createLensScene(scene, 1.0, 10.0); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 1, 1.0, 10.0, 8.753397265669884); }},
    {"same speed, slope 10 times smaller", 1.0,
     [](Scene* scene) { createLensScene(scene, 1.0, 0.1); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 1, 1.0, 0.1, 5.616128843233928); }},
    {"index 3, slope 100 times bigger", 1.0,
     [](Scene* scene) { createLensScene(scene, 1.0 / 3.0, 100.0); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 1, 1.0 / 3.0, 100.0, 5.659087542873291); }},
    {"same speed, slope 100 times smaller", 1.0,
     [](Scene* scene) { createLensScene(scene, 1.0, 0.01); },
     [](double x, double y, double t) { return kinkedLensMode(x, y, t, 1, 1.0, 0.01, 4.9081235314068605); }},
    {"slow slab without reflection", 1.0, // the density and the speed compensate each other
     [](Scene* scene) {
         emptyScene(scene, {BOUNDARY_PERIODIC});
         scene->edge_conditions[EDGE_LEFT] = sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 1.0, 2.0 * M_PI, 0.0});
         scene->edge_conditions[EDGE_RIGHT] = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING});
         sceneAddRectangle(scene, SHAPE_LENS, 1, {{SLAB_START + 1.0, 0.0}, 2.0, 3.0, 0.0});
         scene->shapes[0].wave_speed = 0.5;
         scene->shapes[0].slope_ratio = 2.0;
     },
     [](double x, double, double t) {
         const double before = fmin(x, SLAB_START) + 1.0, inside = fmax(x - SLAB_START, 0.0);
         return sin(2.0 * M_PI * (t - before - 2.0 * inside));
     }},
};

static int failure_count = 0;

static void check(bool condition, const char* description) {
    if (condition) return;
    printf("  FAILED: %s\n", description);
    failure_count++;
}

// The slopes of a displacement that was written in all the cells
static void setSlopes(Simulation* simulation) {
    const int rows = simulation->rows, columns = simulation->columns, stride = simulation->stride;
    const Real* u = simulation->fields.displacement;
    for (int row = 0; row <= rows + 1; row++) {
        for (int column = 0; column <= columns + 1; column++) {
            // Of the other side, or without slope
            const int x = simulation->is_periodic[0] ? (column + columns - 1) % columns + 1 : column, y = simulation->is_periodic[1] ? (row + rows - 1) % rows + 1 : row;
            const int before = simulation->is_periodic[0] && x == 1 ? columns : x - 1, below = simulation->is_periodic[1] && y == 1 ? rows : y - 1;
            const int cell = row * stride + column;
            simulation->slopes[0][cell] = before >= 1 && x <= columns && y >= 1 && y <= rows ? u[y * stride + x] - u[y * stride + before] : (Real)0;
            simulation->slopes[1][cell] = below >= 1 && y <= rows && x >= 1 && x <= columns ? u[y * stride + x] - u[below * stride + x] : (Real)0;
        }
    }
}

int main() {
    // Without optimizations the full tests would take minutes
    const int max_cells = DEBUG_BUILD ? 128 : 256;
    const int doubling_count = DEBUG_BUILD ? 2 : 3;
    const int stability_step_count = DEBUG_BUILD ? 2000 : 20000;
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(max_cells) + simulationArenaSize(max_cells / 2) + simulationScratchSize(max_cells) + 320 * 1024 * 1024);
    MemoryArena scratch = memoryArenaSplit(&arena, simulationScratchSize(max_cells));
    Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
    Simulation* simulation = memoryArenaPushArray<Simulation>(&arena, 1);
    ThreadPool* pool = memoryArenaPushArray<ThreadPool>(&arena, 1);
    threadPoolInitialize(pool, &arena, MAX_THREADS);
    const int core_count = physicalCoreCount();
    const size_t arena_start = arena.used;
    char error[512] = "";

    printf("main loop with %s\n\n", USES_DOUBLE ? "double" : "float");
    printf("%-36s %6s %11s %6s %11s %6s\n", "exact solution", "cells", "rms error", "order", "max error", "order");
    for (const ExactSolution& solution : EXACT_SOLUTIONS) {
        double previous_rms = 0.0, previous_max = 0.0, first_rms = 0.0, first_max = 0.0;
        for (int n = 32; n <= max_cells; n *= 2) {
            arena.used = arena_start;
            solution.createScene(scene);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            simulation->is_integrated = false; // the solution is of the displacement, with the boundaries as they are
            int step_count = (int)ceil(solution.end_time / simulation->time_step);
            double time_step = solution.end_time / step_count;

            double square_sum = 0.0, max_error = 0.0;
            int count = 0;
            const int cell_count = simulation->stride * (simulation->rows + 2);
            double* integral = memoryArenaPushArray<double>(&arena, cell_count);
            for (int pass = 0; pass < 2; pass++) {
                for (int cell = 0; cell < cell_count; cell++) {
                    if (!simulation->has_fluid[cell]) continue;
                    double x = -1.0 + (cell % simulation->stride - simulation->first_column - 0.5) * simulation->cell_size;
                    double y = -1.0 + (cell / simulation->stride - simulation->first_row - 0.5) * simulation->cell_size;
                    if (pass == 0) {
                        const double epsilon = 1e-4;
                        simulation->fields.displacement[cell] = solution.evaluate(x, y, 0.0);
                        simulation->fields.velocity[cell] = (solution.evaluate(x, y, epsilon) - solution.evaluate(x, y, -epsilon)) / (2.0 * epsilon);
                    } else if (!simulation->center_is_solid[cell]) {
                        double error = fabs(integral[cell] - solution.evaluate(x, y, solution.end_time));
                        square_sum += error * error;
                        max_error = fmax(max_error, error);
                        count++;
                    }
                }
                if (pass == 0) {
                    setSlopes(simulation);
                    // The simulation only has the displacement in some cells
                    for (int cell = 0; cell < cell_count; cell++) integral[cell] = simulation->fields.displacement[cell] + 0.5 * time_step * simulation->fields.velocity[cell];
                    for (int step = 1; step <= step_count; step++) {
                        simulationAdvance(simulation, pool, core_count, time_step, 1, INFINITY);
                        for (int cell = 0; cell < cell_count; cell++) integral[cell] += (step < step_count ? 1.0 : 0.5) * time_step * simulation->fields.velocity[cell];
                    }
                }
            }
            double rms_error = sqrt(square_sum / count);
            if (n == 32) {
                first_rms = rms_error;
                first_max = max_error;
                printf("%-36s %6d %11.3e %6s %11.3e\n", solution.name, n, rms_error, "", max_error);
            } else {
                printf("%-36s %6d %11.3e %6.2f %11.3e %6.2f\n", "", n, rms_error, log2(previous_rms / rms_error), max_error, log2(previous_max / max_error));
            }
            previous_rms = rms_error;
            previous_max = max_error;
        }
        check(log2(first_rms / previous_rms) / doubling_count > 1.8, "the average order of the rms error is below 1.8");
        check(log2(first_max / previous_max) / doubling_count > 1.6, "the average order of the maximum error is below 1.6");
    }

    // Beams, compared with their decomposition in plane waves of all the directions. The
    // second one is inside of a lens, with other speed and a slope jump. The third one converges
    for (int medium = 0; medium < 3; medium++) {
        printf("%s", medium == 0 ? "\nbeams\n" : "");
        const double speed = medium == 1 ? 0.5 : 1.0, wavelength = 0.2, k = 2.0 * M_PI / wavelength, radius = medium == 2 ? 0.28 : 0.2, height = 1.3, direction = 30.0;
        const double end_time = 1.9 / speed, c = cos(direction * M_PI / 180.0), s = sin(direction * M_PI / 180.0);
        const Vector2 center = {-0.5, -0.3};
        // What the source sends in each direction, without the length of the source: the Fourier transform of its width
        const int wave_count = 80, point_count = 400;
        const double focus_distance = 0.55, focus_radius = beamFocusRadius(radius, focus_distance, k), front_radius = focus_distance * (1.0 + pow(0.5 * k * focus_radius * focus_radius / focus_distance, 2.0));
        double sent[wave_count][2];
        for (int i = 0; i < wave_count; i++) {
            const double q = k * 0.9 * (2.0 * (i + 0.5) / wave_count - 1.0);
            sent[i][0] = medium == 2 ? 0.0 : radius / (2.0 * sqrt(M_PI)) * exp(-0.25 * q * q * radius * radius);
            sent[i][1] = 0.0;
            for (int j = 0; j < point_count && medium == 2; j++) {
                const double y = radius * 4.0 * (2.0 * (j + 0.5) / point_count - 1.0), advance = k * (hypot(front_radius, y) - front_radius);
                const double weight = exp(-y * y / (radius * radius)) * cos(q * y) * 8.0 * radius / point_count / (2.0 * M_PI);
                sent[i][0] += weight * cos(advance);
                sent[i][1] += weight * sin(advance);
            }
        }
        double first_error = 0.0, previous_error = 0.0;
        for (int n = 64; n <= max_cells; n *= 2) {
            arena.used = arena_start;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            if (medium == 1) {
                sceneAddRectangle(scene, SHAPE_LENS, 0, {{0.0, 0.0}, 3.0, 3.0, 0.0});
                scene->shapes[0].wave_speed = speed;
                scene->shapes[0].slope_ratio = 3.0;
            }
            sceneAddBeam(scene, center, radius, height, direction, k * speed);
            if (medium == 2) scene->pulses[0].focus_distance = focus_distance;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const int step_count = (int)ceil(end_time / simulation->time_step);
            simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
            double square_sum = 0.0, max_behind = 0.0;
            int count = 0;
            for (int row = 1; row <= n; row++) {
                for (int column = 1; column <= n; column++) {
                    const double x = -1.0 + (column - 0.5) * simulation->cell_size - center.x, y = -1.0 + (row - 0.5) * simulation->cell_size - center.y;
                    const double along = c * x + s * y, across = c * y - s * x, u = simulationWave(simulation)[simulationCell(simulation, column - 1, row - 1)];
                    if (along < -0.5) max_behind = fmax(max_behind, fabs(u) / height);
                    if (along < 0.6 || along > 1.0 || fabs(across) > 0.3) continue;
                    double exact = 0.0;
                    for (int i = 0; i < wave_count; i++) {
                        const double q = k * 0.9 * (2.0 * (i + 0.5) / wave_count - 1.0), p = sqrt(k * k - q * q), step = 1.8 * k / wave_count;
                        const double amplitude = k / p * exp(-0.5 * pow((p - k) * 0.4 * wavelength, 2.0));
                        const double phase = k * speed * end_time - p * along - q * across;
                        exact += height * step * amplitude * (sent[i][0] * sin(phase) + sent[i][1] * cos(phase));
                    }
                    square_sum += (u - exact) * (u - exact) / (height * height);
                    count++;
                }
            }
            const double rms_error = sqrt(square_sum / count);
            printf("%-36s %6d %11.3e %6.2f   behind %.1e\n", n > 64 ? "" : medium == 0 ? "oblique beam" : medium == 1 ? "inside of a lens" : "converging", n, rms_error, n == 64 ? 0.0 : log2(previous_error / rms_error), max_behind);
            if (n == 64) first_error = rms_error;
            previous_error = rms_error;
            check(max_behind < 2e-3, "a beam goes backwards");
        }
        check(log2(first_error / previous_error) / (doubling_count - 1) > 1.8, "the average order of the error of a beam is below 1.8");
    }

    // What absorbing edges reflect: the difference with a domain twice as big, where the waves
    // don't reach the edges. Everything else is the same, also the cells and the time steps
    {
        printf("\nintegrals of the sources\n");
        emptyScene(scene, {BOUNDARY_PERIODIC});
        sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.3, 0.7, 25.0, 50.0, "oscillating"});
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, -0.4, 2.0, 0.0, 30.0, "constant"});
        sceneAddPulse(scene, {0.0, 0.0}, 0.2, 1.0);
        scene->pulses[0].angular_frequency = 30.0;
        arena.used = arena_start;
        if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 32, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
        // The beam grows until 0.63
        double max_error = 0.0, max_start = 0.0;
        const double epsilon = USES_DOUBLE ? 1e-5 : 1e-3;
        for (int i = 0; i <= 200; i++) {
            const double time = i == 0 ? 0.0 : 0.01 * i + 0.0005;
            double walls[3][MAX_BOUNDARY_CONDITIONS];
            Real beams[3][MAX_PULSES][2];
            for (int j = 0; j < 3; j++) {
                simulation->is_integrated = j < 2;
                simulationSourceValues(simulation, i == 0 ? 0.0 : time + (j == 0 ? -epsilon : j == 1 ? epsilon : 0.0), walls[j], beams[j]);
            }
            for (int j = 0; j < 2; j++) {
                if (i == 0) {
                    max_start = fmax(max_start, fmax(fabs(walls[0][scene->boundary_condition_count - 1 - j]), fabs((double)beams[0][0][j])));
                    continue;
                }
                const int condition = scene->boundary_condition_count - 1 - j;
                max_error = fmax(max_error, fabs((walls[1][condition] - walls[0][condition]) / (2.0 * epsilon) - walls[2][condition]));
                max_error = fmax(max_error, fabs(((double)beams[1][0][j] - (double)beams[0][0][j]) / (2.0 * epsilon) - (double)beams[2][0][j]));
            }
        }
        printf("difference of their slope %.1e, at the start %.1e\n", max_error, max_start);
        check(max_error < 1e-3 && max_start < 1e-9, "the integrals of the sources are wrong");

        printf("\nabsorbing edges\n");
        arena.used = arena_start;
        Scene* scenes = memoryArenaPushArray<Scene>(&arena, 1);
        Simulation* big = memoryArenaPushArray<Simulation>(&arena, 1);
        const int n = max_cells / 2, waves_per_side = n / 8;
        const size_t reflection_start = arena.used;
        const double angles[] = {0.0, 30.0, 45.0, 60.0, 75.0, 0.0}, limits[] = {0.002, 0.003, 0.005, 0.01, 0.04, 0.01};
        for (int test = 0; test < 6; test++) {
            arena.used = reflection_start;
            const bool is_pulse = test == 5; // near a corner, with waves of every angle
            Simulation* both[2] = {simulation, big};
            const double angle = angles[test] * M_PI / 180.0;
            const double ky = test == 0 ? 0.0 : M_PI * waves_per_side, kx = test == 0 ? M_PI * waves_per_side : ky / tan(angle), frequency = hypot(kx, ky);
            for (int i = 0; i < 2; i++) {
                emptyScene(scenes, {BOUNDARY_ABSORBING});
                const int periodic = sceneAddBoundaryCondition(scenes, {BOUNDARY_PERIODIC});
                if (!is_pulse) scenes->edge_conditions[EDGE_BOTTOM] = scenes->edge_conditions[EDGE_TOP] = periodic;
                scenes->wave_speed = i == 0 ? 1.0 : 0.5;
                if (is_pulse) sceneAddPulse(scenes, {(i == 0 ? 1.0 : 0.5) * 0.7, (i == 0 ? 1.0 : 0.5) * 0.6}, i == 0 ? 0.08 : 0.04, 1.0);
                if (!simulationInitialize(both[i], &arena, &scratch, pool, core_count, scenes, n * (i + 1), MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                for (int row = 0; row < both[i]->cells_per_side && !is_pulse; row++) {
                    for (int column = 0; column < both[i]->cells_per_side; column++) {
                        const double x = (column + 0.5) * 2.0 / n - (i + 1), y = (row + 0.5) * 2.0 / n - (i + 1), envelope = exp(-(x - 0.4) * (x - 0.4) / 0.04);
                        const int cell = simulationCell(both[i], column, row);
                        both[i]->fields.displacement[cell] = (Real)(envelope * cos(kx * x) * cos(ky * y) / frequency); // the wave is the velocity
                        both[i]->fields.velocity[cell] = (Real)(envelope * sin(kx * x) * cos(ky * y));
                    }
                }
                setSlopes(both[i]);
            }
            const double time_step = fmin(simulation->time_step, big->time_step), end_time = is_pulse ? 1.3 : 1.6 / cos(angle);
            double reflected = 0.0;
            for (int step = 0; step < end_time / time_step; step += 10) {
                for (Simulation* one : both) simulationAdvance(one, pool, core_count, time_step, 10, INFINITY);
                for (int row = 0; row < n; row++) {
                    for (int column = 0; column < n; column++) {
                        reflected = fmax(reflected, fabs(simulationWave(simulation)[simulationCell(simulation, column, row)] - simulationWave(big)[simulationCell(big, column + n / 2, row + n / 2)]));
                    }
                }
            }
            if (is_pulse) printf("pulse near a corner: %.3f%% reflected\n", 100.0 * reflected);
            else printf("waves at %2.0f degrees: %.3f%% reflected\n", angles[test], 100.0 * reflected);
            check(reflected < limits[test], "an absorbing edge reflects too much");
        }

        // With everything that can cross an edge, for a long time. Nothing must be left
        for (int test = 0; test < 4; test++) {
            arena.used = reflection_start;
            emptyScene(scenes, {BOUNDARY_ABSORBING});
            const int wall = sceneAddBoundaryCondition(scenes, {test == 2 ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET});
            const Vector2 centers[] = {{-1.0, 0.1}, {0.98, -0.95}, {0.2, 1.0}, {0.3, -1.0}};
            for (int i = 0; i < 4; i++) {
                const bool is_lens = test == 0 || (test == 3 && i % 2 == 0);
                sceneAddEllipse(scenes, is_lens ? SHAPE_LENS : SHAPE_OBSTACLE, wall, centers[i], 0.5, 0.11, 35.0 * i + 10.0);
                if (!is_lens) continue;
                scenes->shapes[i].wave_speed = i % 2 == 0 ? 0.4 : 2.5;
                scenes->shapes[i].slope_ratio = i < 2 ? 5.0 : 0.2;
            }
            sceneAddPulse(scenes, {-0.2, -0.2}, 0.1, 1.0);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scenes, 48, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double highest[2] = {};
            for (int moment = 0; moment < 2; moment++) {
                simulationAdvance(simulation, pool, core_count, simulation->time_step, moment == 0 ? 20 : stability_step_count, INFINITY);
                for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
                    const double value = fabs(simulationWave(simulation)[cell]);
                    if (!(value <= highest[moment])) highest[moment] = value; // also NaN
                }
            }
            printf("shapes across the edges %d: highest %.2e -> %.2e after %.0f\n", test, highest[0], highest[1], simulation->time);
            check(highest[1] < 0.02, "the waves stay in the absorbing layers");
        }

        // Without charges there can't be a static field when the waves have gone away
        {
            arena.used = reflection_start;
            emptyScene(scenes, {BOUNDARY_ABSORBING});
            sceneAddPulse(scenes, {-0.5, 0.2}, 0.1, 1.0);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scenes, 64, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double highest[2][2] = {};
            for (int moment = 0; moment < 2; moment++) {
                const double end_time = moment == 0 ? 20.0 : 100.0;
                simulationAdvance(simulation, pool, core_count, simulation->time_step, (int)ceil((end_time - simulation->time) / simulation->time_step), INFINITY);
                static float electric_field[2 * 64 * 64];
                simulationElectricField(simulation, pool, core_count, electric_field, 64);
                for (int i = 0; i < 64 * 64; i++) {
                    const double values[2] = {hypot(electric_field[2 * i], electric_field[2 * i + 1]), fabs(simulationWave(simulation)[simulationCell(simulation, i % 64, i / 64)])};
                    for (int j = 0; j < 2; j++) {
                        if (!(values[j] <= highest[moment][j])) highest[moment][j] = values[j]; // also NaN
                    }
                }
            }
            printf("left by a pulse: electric field %.1e at 20 and %.1e at 100, magnetic field %.1e and %.1e\n", highest[0][0], highest[1][0], highest[0][1], highest[1][1]);
            check(highest[0][0] < 1e-5 && highest[1][0] < 2e-6 && highest[1][1] < 5e-5, "the absorbing edges leave a static field");
        }
    }

    // Scene files: the ones of the project, and errors that must be explained
    {
        printf("\nscene files\n");
        arena.used = arena_start;
        Scene* reloaded = memoryArenaPushArray<Scene>(&arena, 1);
        SceneFileList* list = memoryArenaPushArray<SceneFileList>(&arena, 1);
        const size_t files_start = arena.used;
        char path[MAX_PATH_LENGTH + 80], temporary_path[64];
        snprintf(temporary_path, sizeof(temporary_path), "/tmp/ondas_test_%d.scene", (int)getpid());
        sceneDirectoryList(list);
        check(list->count > 0, "no scene files were found");
        for (int i = 0; i < list->count; i++) {
            const SceneFileEntry *entry = &list->entries[i], *previous = &list->entries[i > 0 ? i - 1 : 0];
            check(entry->category[0] == '\0' || entry->description[0] != '\0', "a scene of the project has no description");
            check(i == 0 || (!previous->category[0] ? !entry->category[0] && strcmp(previous->name, entry->name) < 0 : !entry->category[0] || strcmp(previous->category, entry->category) < 0 || (strcmp(previous->category, entry->category) == 0 && strcmp(previous->name, entry->name) < 0)), "the scenes are not sorted");
        }
        check(!sceneDirectoryFind("nonexistent", path, sizeof(path)), "found a scene that does not exist");
        // Saving over a file keeps its description, with lines of any length
        {
            char long_line[700], description[1024], again[1024];
            memset(long_line, 'x', sizeof(long_line));
            long_line[sizeof(long_line) - 1] = '\0';
            FILE* file = fopen(temporary_path, "wb");
            fprintf(file, "# One\n#  paragraph.\n#     formula\n# %s\n%s\nwave_speed 1 # not this\n# nor this\n", "end", "# The format is described in src/scene_file.h");
            fclose(file);
            readDescription(temporary_path, description, sizeof(description));
            check(strcmp(description, "One paragraph.\n    formula\nend") == 0, "a description is not read well");
            emptyScene(scene, {BOUNDARY_NEUMANN});
            for (int i = 0; i < 2; i++) check(sceneFileSave(scene, temporary_path, error, sizeof(error)), "a scene is not saved over another");
            readDescription(temporary_path, again, sizeof(again));
            check(strcmp(description, again) == 0, "saving a scene changes its description");
            file = fopen(temporary_path, "wb");
            fprintf(file, "# %s", long_line);
            fclose(file);
            check(sceneFileSave(scene, temporary_path, error, sizeof(error)) && sceneFileLoad(reloaded, temporary_path, &scratch, error, sizeof(error)), "a long description breaks a scene file");
        }
        for (int i = 0; i < list->count; i++) {
            arena.used = files_start;
            sceneEntryPath(&list->entries[i], path, sizeof(path));
            bool is_loaded = sceneFileLoad(scene, path, &scratch, error, sizeof(error));
            bool is_simulated = is_loaded && simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 64, MAX_THREADS, error, sizeof(error));
            const bool is_disabled = is_loaded && !is_simulated && !MOVING_SHAPES_ENABLED && strstr(error, "disabled") != nullptr;
            bool is_saved = (is_simulated || is_disabled) && sceneFileSave(scene, temporary_path, error, sizeof(error));
            bool is_reloaded = is_saved && sceneFileLoad(reloaded, temporary_path, &scratch, error, sizeof(error));
            bool is_equal = is_reloaded && memcmp(scene, reloaded, sizeof(Scene)) == 0;
            printf("%-36s %s\n", list->entries[i].name, is_equal ? (is_disabled ? "ok, but its shapes that move are disabled" : "ok") : is_reloaded ? "changed when saved and loaded" : error);
            check(is_equal, "wrong scene file");
        }

        struct BadFile {
            const char* text;
            const char* expected_error;
        };
        const BadFile bad_files[] = {
            {"", "'edges' statement is missing"},
            {"boundary a neumann\nfoo 1\n", "line 2: unknown statement 'foo'"},
            {"boundary a neumann\nboundary a neumann\n", "two boundaries called 'a'"},
            {"boundary a wall\n", "'wall' is not a type of boundary"},
            {"boundary a dirichlet 1 2\n", "needs 2 or 6 values"},
            {"edges a a a a\n", "no boundary called 'a'"},
            {"boundary a neumann\nedges a a a\n", "'edges' needs 4 values, but there are 3"},
            {"wave_speed 1\nboundary a neumann\nedges a a a a\nshape obstacle\nspeed 2\n", "after a lens"},
            {"wave_speed 1\nboundary a neumann\nedges a a a a\nshape obstacle\nslope 2\n", "after a lens"},
            {"wave_speed 1\nboundary a neumann\nedges a a a a\nshape lens\nslope 0\nellipse a 0 0 1 1 0\n", "permittivity (slope)"},
            {"wave_speed 1\nboundary a neumann\nedges a a a a\nshape obstacle\nconductivity 2\n", "after a lens"},
            {"wave_speed 1\nboundary a neumann\nedges a a a a\nshape lens\nconductivity -1\nellipse a 0 0 1 1 0\n", "the conductivity of shape 1"},
            {"wave_speed fast\n", "'fast' is not a number"},
            {"wave_speed nan\n", "'nan' is not a number"},
            {"wave_speed -1\nboundary a neumann\nedges a a a a", "speed of light (wave_speed) must be"},
            {"boundary a neumann\nline a 0 0 1 1\n", "after a 'shape'"},
            {"boundary a neumann\nedges a a a a\nshape obstacle\nline a 0 0 1 1\n", "shape 1 is not closed"},
            {"boundary a neumann\nedges a a a a\nshape obstacle\n", "shape 1 has no curves"},
            {"boundary a neumann\nedges a a a a\nshape obstacle\nellipse a 0 0 0 1 0\n", "radii"},
            {"boundary a neumann\nedges a a a a\nshape obstacle\nellipse a 0 0 1e9 1 0\n", "too far"},
            {"boundary a neumann\nedges a a a a\nshape obstacle circle\nellipse a 0 0 0.2 0.1 0\n", "not a circle"},
            {"boundary a neumann\nedges a a a a\nshape obstacle circle\nellipse a 0 0 0.2 0.2 0 0 90\n", "not a circle"},
            {"boundary a neumann\nedges a a a a\nshape obstacle round\n", "'round' is not a form"},
            {"boundary a neumann\nboundary p periodic\nedges p a a a\n", "both opposite edges"},
            {"boundary p periodic\nedges p p p p\nshape obstacle\nellipse p 0 0 1 1 0\n", "only allowed at the edges"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 0 1\n", "positive radius"},
            {"beam 0 0 0.1 1 0 0\n", "positive frequency"},
            {"beam 0 0 0.1 1 0\n", "'beam' needs 6 or 7 values"},
            {"boundary a neumann\nedges a a a a\nbeam 0 0 0.1 1 0 9 -1\n", "in front of it"},
            {"repeat 3 1 0\n", "must come after"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrows grid 3 0 1\n", "after a 'repeat'"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrepeat 3 1 0\nrows round 3 0 1\n", "'round' is not a pattern"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrepeat 3 1 0\nrows grid 3 0 0\n", "need a distance"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrepeat 100 1 0\nrows grid 100 0 1\n", "places in total"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrepeat 3 1 0\ndisorder 2 1\n", "disorder"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrepeat 2.5 1 0\n", "copies"},
            {"boundary a neumann\nedges a a a a\npulse 0 0 1 1\nrepeat 3 0 0\n", "needs a distance"},
            {"boundary a neumann\nedges a a a a\nshape obstacle\nrepeat 50 1 0\nellipse a 0 0 0.1 0.1 0\n", "too far"},
            {"a a a a a a a a a a a a a a a a a a a a\n", "too many words"},
        };
        for (const BadFile& bad_file : bad_files) {
            FILE* file = fopen(temporary_path, "wb");
            if (!file) fatalError("can't write %s", temporary_path);
            fputs(bad_file.text, file);
            fclose(file);
            bool is_loaded = sceneFileLoad(scene, temporary_path, &scratch, error, sizeof(error));
            bool is_right = !is_loaded && strstr(error, bad_file.expected_error);
            if (!is_right) printf("expected '%s', got '%s'\n", bad_file.expected_error, is_loaded ? "success" : error);
            check(is_right, "wrong error message");
        }
        printf("%d wrong files rejected\n", (int)ARRAY_COUNT(bad_files));
        remove(temporary_path);
        check(!sceneFileLoad(scene, "/nonexistent.scene", &scratch, error, sizeof(error)), "loaded a file that does not exist");
    }

    // Lenses that conduct
    {
        printf("\nconductors\n");
        arena.used = arena_start;
        float* strengths = memoryArenaPushArray<float>(&arena, 4 * (size_t)max_cells * max_cells);
        const size_t conductors_start = arena.used;
        // All the domain: H and E decay as in an oscillator with friction
        for (double conductivity : (const double[]){1.0, 40.0, 1e5}) {
            double errors[2];
            for (int i = 0; i < 2; i++) {
                arena.used = conductors_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddRectangle(scene, SHAPE_LENS, wall, {{0.0, 0.0}, 3.0, 3.0, 0.0});
                scene->shapes[0].wave_speed = 0.5;
                scene->shapes[0].slope_ratio = 2.0;
                scene->shapes[0].conductivity = conductivity;
                const int n = 64 << i;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                for (int cell = 0; cell < n * n; cell++) simulation->fields.velocity[simulationCell(simulation, cell % n, cell / n)] = (Real)cos(2.0 * M_PI * (cell % n + 0.5) / n);
                const double end_time = conductivity > 1e3 ? 20.0 : 2.0, rate = conductivity / 2.0, frequency = 0.5 * M_PI, square = frequency * frequency - 0.25 * rate * rate;
                const int step_count = (int)ceil(end_time / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                // H_tt + rate H_t + frequency^2 H = 0 with H_t = 0 at the start
                double exact;
                if (square > 0.0) exact = exp(-0.5 * rate * end_time) * (cos(sqrt(square) * end_time) + 0.5 * rate / sqrt(square) * sin(sqrt(square) * end_time));
                else {
                    const double root = sqrt(-square), slow = -frequency * frequency / (0.5 * rate + root), fast = -0.5 * rate - root;
                    exact = (slow * exp(fast * end_time) - fast * exp(slow * end_time)) / (slow - fast);
                }
                errors[i] = fabs((double)simulationWave(simulation)[simulationCell(simulation, 0, 3)] / cos(M_PI / n) - exact);
            }
            printf("waves inside of a conductivity of %g: errors %.1e %.1e\n", conductivity, errors[0], errors[1]);
            check(errors[1] < 1e-3 && (errors[1] < 0.3 * errors[0] || errors[1] < 2e-5), "waves don't decay well in a conductor");
        }

        // A round one with a field like cos(angle): it has currents across the surface, so there is charge in it. The exact one has a single coordinate
        struct RoundTest {
            double conductivity, permittivity, permeability;
        };
        const RoundTest round_tests[] = {{5.0, 1.0, 1.0}, {50.0, 1.0, 1.0}, {300.0, 1.0, 1.0}, {30.0, 3.0, 2.0}, {1e5, 2.0, 1.0}};
        for (const RoundTest& test : round_tests) {
            const double radius = 0.25, end_time = 0.5, width = 0.1, start_radius = 0.5;
            const Vector2 center = {0.0137, -0.0211};
            const int inside_count = 800, count = 4160;
            const double size = radius / inside_count;
            double* wave = memoryArenaPushArray<double>(&arena, 3 * (count + 1));
            double *across = wave + count + 1, *along = across + count + 1; // the slopes
            {
                for (int i = 0; i < count; i++) wave[i] = (i + 0.5) * size * exp(-pow(((i + 0.5) * size - start_radius) / width, 2.0));
                const int step_count = (int)ceil(end_time / (0.4 * size));
                const double step = end_time / step_count, rate = test.conductivity / test.permittivity;
                for (int i = 0; i < step_count; i++) {
                    const double duration = i == 0 ? 0.5 * step : step;
                    const auto advance = [=](double slope, double change, double local_rate) { return local_rate > 0.0 ? exp(-local_rate * duration) * slope - expm1(-local_rate * duration) / local_rate * change : slope + duration * change; };
                    for (int j = 1; j < count; j++) across[j] = advance(across[j], (wave[j] - wave[j - 1]) / size, j < inside_count ? rate : j == inside_count ? test.conductivity / (test.permittivity + 1.0) : 0.0);
                    for (int j = 0; j < count; j++) along[j] = advance(along[j], -wave[j] / ((j + 0.5) * size), j < inside_count ? rate : 0.0);
                    const auto flux = [=](int j) { return j * across[j] / (j < inside_count ? test.permittivity : j == inside_count ? 0.5 * (test.permittivity + 1.0) : 1.0); };
                    for (int j = 0; j < count - 1; j++) {
                        const bool is_inside = j < inside_count;
                        wave[j] += step / (is_inside ? test.permeability : 1.0) * (flux(j + 1) - flux(j) + along[j] / (is_inside ? test.permittivity : 1.0)) / ((j + 0.5) * size);
                    }
                }
            }
            const size_t exact_end = arena.used;
            double errors[3];
            for (int i = 0; i < 3; i++) {
                arena.used = exact_end;
                scratch.used = 0;
                const int n = max_cells / 4 << i;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddCircle(scene, SHAPE_LENS, wall, center, radius);
                scene->shapes[0].slope_ratio = test.permittivity;
                scene->shapes[0].wave_speed = 1.0 / sqrt(test.permittivity * test.permeability);
                scene->shapes[0].conductivity = test.conductivity;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                double square_sum = 0.0, exact_sum = 0.0;
                for (int pass = 0; pass < 2; pass++) {
                    for (int cell = 0; cell < n * n; cell++) {
                        const double x = -1.0 + (cell % n + 0.5) * simulation->cell_size - center.x, y = -1.0 + (cell / n + 0.5) * simulation->cell_size - center.y, distance = hypot(x, y);
                        Real* value = &simulation->fields.velocity[simulationCell(simulation, cell % n, cell / n)];
                        if (pass == 0) *value = (Real)(x * exp(-pow((distance - start_radius) / width, 2.0)));
                        // Where H only enters much less than a cell, the ones of the surface have some mean
                        if (pass == 0 || distance > 0.6 || (test.conductivity > 1e3 && fabs(distance - radius) < 1.5 * simulation->cell_size)) continue;
                        const double place = fmax(distance / size - 0.5, 0.0);
                        const int j = (int)place;
                        const double exact = (wave[j] + (place - j) * (wave[j + 1] - wave[j])) * x / distance;
                        square_sum += pow((double)*value - exact, 2.0);
                        exact_sum += exact * exact;
                    }
                    const int step_count = (int)ceil(end_time / simulation->time_step);
                    if (pass == 0) simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                }
                errors[i] = sqrt(square_sum / exact_sum);
            }
            arena.used = conductors_start;
            const double order = log2(errors[1] / errors[2]);
            printf("round conductor of %g, permittivity %g and permeability %g: errors %.1e %.1e %.1e, order %.2f\n", test.conductivity, test.permittivity, test.permeability, errors[0], errors[1], errors[2], order);
            check(order > (test.conductivity > 1e3 ? 0.8 : 1.7), "the surface of a conductor is not of second order");
        }

        // A charge outside: with the opposite one in the inverse point, as next to a perfect conductor, and nothing moves. If the charges of the conductor
        // start to move at the start they have to arrive to the same. The absorbing edges don't let it be exact, and with a fixed value the waves go away slowly
        {
            double errors[3], difference = 0.0, largest = 0.0, highest = 0.0, strongest_inside = 0.0;
            for (int i = 0; i < 4; i++) {
                const int n = i < 3 ? 96 << (DEBUG_BUILD && i == 2 ? 1 : i) : 96;
                const double scale = i < 3 ? 1.0 / (1 << i) : 1.0, radius = 0.25 * scale, distance = 0.45 * scale, charge_radius = 0.05 * scale;
                arena.used = conductors_start;
                scratch.used = 0;
                emptyScene(scene, {i < 3 ? BOUNDARY_ABSORBING : BOUNDARY_DIRICHLET});
                const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddCircle(scene, SHAPE_LENS, wall, {0.0, 0.0}, radius);
                scene->shapes[0].slope_ratio = 2.0;
                scene->shapes[0].conductivity = 20.0;
                scene->conductors_start_unscreened = i == 3;
                sceneAddCharge(scene, {distance, 0.0}, charge_radius, 1.0, {});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const double end_time = i == 3 ? 40.0 : 0.5;
                while (simulation->time < end_time) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1, INFINITY);
                float* field = strengths + (i == 3 ? 2 * n * n : 0);
                simulationElectricField(simulation, pool, core_count, field, n);
                double square_sum = 0.0, exact_sum = 0.0;
                for (int cell = 0; cell < n * n; cell++) {
                    const double x = -1.0 + (cell % n + 0.5) * simulation->cell_size, y = -1.0 + (cell / n + 0.5) * simulation->cell_size;
                    if (i < 3) highest = fmax(highest, fabs(simulationWave(simulation)[simulationCell(simulation, cell % n, cell / n)]));
                    if (i == 3) {
                        difference += pow(field[2 * cell] - strengths[2 * cell], 2.0) + pow(field[2 * cell + 1] - strengths[2 * cell + 1], 2.0);
                        largest += pow(field[2 * cell], 2.0) + pow(field[2 * cell + 1], 2.0);
                    }
                    if (hypot(x, y) < radius - 2.0 * simulation->cell_size) strongest_inside = fmax(strongest_inside, hypotf(field[2 * cell], field[2 * cell + 1]));
                    if (hypot(x, y) < 1.12 * radius || hypot(x, y) > 0.6 * scale) continue;
                    const double places[3] = {distance, radius * radius / distance, 0.0}, charges[3] = {1.0, -1.0, 1.0};
                    Vector2 exact = {};
                    for (int j = 0; j < 3; j++) {
                        const double dx = x - places[j], square = dx * dx + y * y, factor = charges[j] * (j == 0 ? 1.0 - exp(-square / (charge_radius * charge_radius)) : 1.0) / (2.0 * M_PI * square);
                        exact = {exact.x + factor * dx, exact.y + factor * y};
                    }
                    square_sum += pow(field[2 * cell] - exact.x, 2.0) + pow(field[2 * cell + 1] - exact.y, 2.0);
                    exact_sum += exact.x * exact.x + exact.y * exact.y;
                }
                if (i < 3) errors[i] = sqrt(square_sum / exact_sum);
                if (i == 2) { // for the next one
                    arena.used = conductors_start;
                    scratch.used = 0;
                    emptyScene(scene, {BOUNDARY_DIRICHLET});
                    const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                    sceneAddCircle(scene, SHAPE_LENS, wall, {0.0, 0.0}, 0.25);
                    scene->shapes[0].slope_ratio = 2.0;
                    scene->shapes[0].conductivity = 20.0;
                    sceneAddCharge(scene, {0.45, 0.0}, 0.05, 1.0, {});
                    if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 96, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                    simulationElectricField(simulation, pool, core_count, strengths, 96);
                }
            }
            difference = sqrt(difference / largest);
            printf("a charge next to a round conductor: errors of the field %.1e %.1e %.1e, waves of %.1e and a field of %.1e inside. Without the charges in place at the start it arrives to %.1e of it\n", errors[0], errors[1], errors[2], highest, strongest_inside, difference);
            check(errors[2] < (DEBUG_BUILD ? 0.05 : 0.012) && (DEBUG_BUILD || errors[2] < 0.5 * errors[0]), "the static field next to a conductor is not right");
            check(highest < 1e-4 && strongest_inside < 1e-2, "the static field of a conductor moves");
            check(difference < 0.01, "a conductor does not arrive to its static field");
        }

        // Dynamic charges next to one that almost doesn't conduct: what they get is what the fields lose. If it conducts, the total only decreases
        for (double conductivity : (const double[]){1e-9, 10.0}) {
            double changes[2], moved = 0.0;
            bool increases = false;
            for (int i = 0; i < 2; i++) {
                arena.used = conductors_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                Motion motions[2] = {};
                motions[0].velocity = {0.25, 0.1};
                motions[1].velocity = {-0.15, 0.05};
                motions[0].free_mass = motions[1].free_mass = 2.0;
                sceneAddCharge(scene, {-0.2, 0.05}, 0.08, 0.5, motions[0]);
                sceneAddCharge(scene, {0.25, -0.03}, 0.08, -0.5, motions[1]);
                sceneAddCircle(scene, SHAPE_LENS, wall, {0.1, 0.35}, 0.3);
                scene->shapes[0].slope_ratio = 2.25;
                scene->shapes[0].conductivity = conductivity;
                scene->conductors_start_unscreened = true;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 64 << i, core_count, error, sizeof(error))) fatalError("%s", error);
                double first = 0.0, first_kinetic = 0.0, last = INFINITY;
                for (int part = 0; part <= 20; part++) {
                    while (simulation->time < 0.1 * part) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1000, 0.0);
                    double electric, magnetic, kinetic = 0.0;
                    simulationFieldEnergy(simulation, pool, core_count, &electric, &magnetic);
                    for (int c = 0; c < simulation->charge_count; c++) {
                        const Vector2 velocity = simulationProperVelocity(simulation, &simulation->charges[c]);
                        kinetic += 0.5 * simulation->charges[c].motion.free_mass * (velocity.x * velocity.x + velocity.y * velocity.y);
                    }
                    const double total = electric + magnetic + kinetic;
                    if (part == 0) first = total, first_kinetic = kinetic;
                    increases = increases || total > last * (1.0 + 1e-3);
                    last = total;
                    moved = fmax(moved, fabs(kinetic - first_kinetic));
                    changes[i] = last - first;
                }
            }
            printf("dynamic charges and a conductivity of %g: their energy changes %.4f, the total %.1e and %.1e\n", conductivity, moved, changes[0], changes[1]);
            if (conductivity < 1.0) check(fabs(changes[1]) < 1e-2 * moved, "dynamic charges next to the surface of a conductor don't keep the energy");
            else check(!increases && changes[1] < 0.0, "the energy increases in a conductor");
        }

        // A constant current through two conductors, one after the other: E is the current divided by each conductivity, and the charge between them is the jump of D
        {
            arena.used = conductors_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            scene->edge_conditions[EDGE_BOTTOM] = sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, -1.0, 0.0, 0.0, 0.0, "low"});
            scene->edge_conditions[EDGE_TOP] = sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 1.0, 0.0, 0.0, 0.0, "high"});
            const double conductivities[2] = {2.0, 6.0}, permittivities[2] = {1.0, 5.0};
            const int n = 64;
            sceneAddRectangle(scene, SHAPE_LENS, scene->edge_conditions[EDGE_TOP], {{0.0, 0.0}, 3.0, 3.0, 0.0});
            sceneAddRectangle(scene, SHAPE_LENS, scene->edge_conditions[EDGE_TOP], {{0.01, 0.0}, 1.0, 3.0, 0.0});
            for (int i = 0; i < 2; i++) scene->shapes[i].wave_speed = 1.0 / sqrt(permittivities[i]), scene->shapes[i].slope_ratio = permittivities[i], scene->shapes[i].conductivity = conductivities[i];
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            while (simulation->time < 60.0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1000, 0.0);
            simulationElectricField(simulation, pool, core_count, strengths, n);
            Real* charges = memoryArenaPushArray<Real>(&arena, (size_t)n * n);
            simulationConductorCharges(simulation, pool, core_count, nullptr, 0, n, charges);
            // H goes from -1 to 1 in 2
            const int middle = n / 2 * n;
            const double inside = fabs((double)strengths[2 * (middle + n / 2)]), outside = fabs((double)strengths[2 * (middle + 2)]), exact_charge = permittivities[1] / conductivities[1] - permittivities[0] / conductivities[0];
            double charge = 0.0;
            for (int column = n / 2; column < n; column++) charge += (double)charges[middle + column] / simulation->cell_size;
            printf("a current through two conductors: E of %.4f and %.4f, exact %.4f and %.4f. The charge between them is %.4f, exact %.4f\n", outside, inside, 1.0 / conductivities[0], 1.0 / conductivities[1], charge, -exact_charge * (strengths[2 * middle] < 0.0f ? -1.0 : 1.0));
            check(fabs(outside * conductivities[0] - 1.0) < 2e-3 && fabs(inside * conductivities[1] - 1.0) < 2e-3, "a constant current is not right");
            check(fabs(fabs(charge / exact_charge) - 1.0) < 5e-3, "the charge between two conductors is not right");
        }

        // With any shapes, conductivities and resolutions nothing grows
        {
            uint32_t random = 12345;
            const auto nextRandom = [&random]() { random = random * 1664525 + 1013904223; return (random >> 8) / 16777216.0; };
            double highest = 0.0;
            for (int test = 0; test < 24; test++) {
                arena.used = conductors_start;
                scratch.used = 0;
                const int edges = test % 4;
                emptyScene(scene, {edges == 0 ? BOUNDARY_PERIODIC : edges == 1 ? BOUNDARY_NEUMANN : edges == 2 ? BOUNDARY_ABSORBING : BOUNDARY_DIRICHLET});
                const int wall = sceneAddBoundaryCondition(scene, {test % 3 ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddCircle(scene, SHAPE_OBSTACLE, wall, {nextRandom() - 0.5, nextRandom() - 0.5}, 0.15);
                for (int i = 0; i < 5; i++) {
                    const Vector2 place = {2.0 * nextRandom() - 1.0, 2.0 * nextRandom() - 1.0};
                    if (i % 2) sceneAddRectangle(scene, SHAPE_LENS, wall, {place, 0.1 + nextRandom(), 0.02 + 0.5 * nextRandom(), 90.0 * nextRandom()});
                    else sceneAddCircle(scene, SHAPE_LENS, wall, place, 0.05 + 0.4 * nextRandom());
                    Shape* shape = &scene->shapes[scene->shape_count - 1];
                    shape->slope_ratio = pow(10.0, 1.5 * nextRandom() - 0.5);
                    shape->wave_speed = 1.0 / sqrt(shape->slope_ratio * (0.5 + 2.0 * nextRandom()));
                    shape->conductivity = i == 4 ? 0.0 : pow(10.0, 7.0 * nextRandom() - 1.0);
                }
                const int n = 24 + test;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                for (int cell = 0; cell < n * n; cell++) {
                    const int there = simulationCell(simulation, cell % n, cell / n);
                    if (simulation->has_fluid[there]) simulation->fields.velocity[there] = (Real)(2.0 * nextRandom() - 1.0);
                }
                simulationAdvance(simulation, pool, core_count, simulation->time_step, stability_step_count, INFINITY);
                double largest = 0.0;
                for (int cell = 0; cell < n * n; cell++) largest = fmax(largest, fabs((double)simulationWave(simulation)[simulationCell(simulation, cell % n, cell / n)]));
                if (!(largest < 3.0)) printf("random conductors %d, %d squares: maximum %.2e\n", test, simulation->square_count, largest);
                highest = largest > highest || largest != largest ? largest : highest;
            }
            printf("random conductors: maximum %.2f after %d steps\n", highest, stability_step_count);
            check(highest < 3.0, "random conductors are not stable");
        }

        // The same with any number of threads
        for (int test = 0; test < 2; test++) {
            const int n = 100;
            const int thread_counts[] = {1, 2, 3, 7, 16};
            arena.used = conductors_start;
            Real* expected = memoryArenaPushArray<Real>(&arena, 3 * (size_t)n * n);
            const size_t start = arena.used;
            bool is_equal = true;
            for (int thread_count : thread_counts) {
                arena.used = start;
                scratch.used = 0;
                emptyScene(scene, {test == 0 ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING});
                const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddCircle(scene, SHAPE_LENS, wall, {0.9, 0.95}, 0.5); // through the edges
                sceneAddRectangle(scene, SHAPE_LENS, wall, {{-0.3, -0.2}, 0.5, 0.3, 20.0});
                for (int i = 0; i < 2; i++) scene->shapes[i].slope_ratio = 1.0 + i, scene->shapes[i].wave_speed = 1.0, scene->shapes[i].conductivity = 3.0 + 50.0 * i;
                scene->shapes[1].electromotive_field = 1.5;
                scene->shapes[1].electromotive_direction = 40.0;
                scene->shapes[1].electromotive_frequency = 20.0;
                scene->shapes[1].electromotive_phase = -35.0;
                scene->shapes[1].electromotive_rise_time = 0.3;
                Motion motion = {};
                motion.velocity = {-0.4, -0.1};
                motion.free_mass = 1.0;
                sceneAddCharge(scene, {0.3, 0.1}, 0.07, 1.0, motion);
                sceneAddPulse(scene, {0.0, 0.5}, 0.1, 1.0);
                if (!simulationInitialize(simulation, &arena, &scratch, pool, thread_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                if (thread_count == 1) simulation->uses_avx2 = false;
                simulation->steps_per_pass = thread_count == 1 ? 1 : thread_count == 2 ? 16 : thread_count == 3 ? 3 : 8;
                for (int step_count = 0; step_count < 240;) step_count += simulationAdvance(simulation, pool, thread_count, simulation->time_step, 7 < 240 - step_count ? 7 : 240 - step_count, INFINITY);
                for (int cell = 0; cell < n * n; cell++) {
                    const int there = simulationCell(simulation, cell % n, cell / n);
                    const Real values[3] = {simulation->fields.velocity[there], simulation->slopes[0][there], simulation->slopes[1][there]};
                    for (int i = 0; i < 3; i++) {
                        if (thread_count == 1) expected[3 * cell + i] = values[i];
                        else is_equal = is_equal && expected[3 * cell + i] == values[i];
                    }
                }
            }
            printf("conductors with %s edges: %s with other threads\n", test == 0 ? "periodic" : "absorbing", is_equal ? "identical" : "DIFFERENT");
            check(is_equal, "conductors depend on the number of threads");
        }
    }

    // The result must be exactly the same with any number of threads, even with
    // more threads than the grid can use
    {
        printf("\nthreads (%d cores)\n", core_count);
        char path[MAX_PATH_LENGTH + 80];
        const char* const names[] = {"obstacles", "ellipse", "periodic", "lens", "brewster", "laser", "crystal", "grating"};
        const int sizes[] = {8, 17, 48, 100};
        const int thread_counts[] = {1, 2, 3, 7, 8, 16, MAX_THREADS};
        for (const char* name : names) {
            for (int n : sizes) {
                if (!sceneDirectoryFind(name, path, sizeof(path))) fatalError("%s is missing", name);
                arena.used = arena_start;
                if (!sceneFileLoad(scene, path, &scratch, error, sizeof(error))) fatalError("%s", error);
                size_t size = (size_t)(n + 2) * (n + 2) * sizeof(Real);
                Real* expected = memoryArenaPushArray<Real>(&arena, 4 * (size_t)(n + 2) * (n + 2));
                float* vertices = memoryArenaPushArray<float>(&arena, 2 * (size_t)n * n);
                const size_t simulation_start = arena.used;
                bool is_equal = true;
                for (int thread_count : thread_counts) {
                    arena.used = simulation_start;
                    if (!simulationInitialize(simulation, &arena, &scratch, pool, thread_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                    pool->pins_threads = thread_count % 2 == 0; // must not matter
                    // Neither the instructions: 1 thread without AVX2 against the others with it
                    if (thread_count == 1) simulation->uses_avx2 = false;
                    // Nor how many steps are done in each pass
                    simulation->steps_per_pass = thread_count == 1 ? 1 : thread_count == 2 ? 16 : thread_count == 3 ? 3 : 8;
                    int step_count = 0;
                    // Several calls, to test also waking up the threads
                    while (step_count < 120) step_count += simulationAdvance(simulation, pool, thread_count, simulation->time_step, 7 < 120 - step_count ? 7 : 120 - step_count, INFINITY);
                    check(step_count == 120, "wrong number of steps");
                    simulationWriteVertices(simulation, pool, thread_count, vertices + (thread_count == 1 ? 0 : n * n), n, 1e30f);
                    // Without the halo, it only matters inside of a step
                    for (int row = 1; row <= n; row++) {
                        const int cell = simulationCell(simulation, 0, row - 1);
                        Real* results[4] = {simulation->fields.displacement + cell, simulation->fields.velocity + cell, simulation->slopes[0] + cell, simulation->slopes[1] + cell};
                        for (int i = 0; i < 4; i++) {
                            Real* expected_row = expected + i * size / sizeof(Real) + row * (n + 2) + 1;
                            if (thread_count == 1) memcpy(expected_row, results[i], n * sizeof(Real));
                            else is_equal = is_equal && memcmp(expected_row, results[i], n * sizeof(Real)) == 0;
                        }
                    }
                    if (thread_count > 1) is_equal = is_equal && memcmp(vertices, vertices + n * n, n * n * sizeof(float)) == 0;
                }
                printf("%-28s %3d x %3d %s\n", name, n, n, is_equal ? "identical" : "DIFFERENT");
                check(is_equal, "the result depends on the number of threads");
            }
        }
        arena.used = arena_start;
        if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 48, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
        pool->pins_threads = true;
        // The time is checked after each pass, but it never does more steps than asked
        for (int steps_per_pass = 1; steps_per_pass <= 2; steps_per_pass++) {
            simulation->steps_per_pass = steps_per_pass;
            // The bands of many threads are too narrow here for more than one step
            check(simulationAdvance(simulation, pool, steps_per_pass == 1 ? core_count : 1, simulation->time_step, 1000000, 0.0) == steps_per_pass, "the time limit is ignored");
            check(simulationAdvance(simulation, pool, core_count, simulation->time_step, 1, INFINITY) == 1, "wrong number of steps when only one is asked");
        }
    }

    // What can be shown of the waves
    {
        printf("\nquantities\n");
        const int n = max_cells;
        const double cell_size = 2.0 / n;
        // The energy of a Gaussian of height 1 at rest, before it gets to a lens
        for (int test = 0; test < 3; test++) {
            arena.used = arena_start;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int unused_condition = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN});
            if (test > 0) sceneAddEllipse(scene, SHAPE_LENS, unused_condition, {0.3, 0.1}, 0.4, 0.3, 20.0);
            if (test > 0) scene->shapes[0].wave_speed = 0.5;
            if (test > 1) scene->shapes[0].slope_ratio = 3.0;
            sceneAddPulse(scene, {-0.4, 0.4}, 0.15, 1.0); // it goes through the edges later
            float* vertices = memoryArenaPushArray<float>(&arena, 2 * (size_t)n * n);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            for (int moment = 0; moment < 2; moment++) {
                double energy = 0.0;
                const float max_value = simulationWriteQuantity(simulation, pool, 1, QUANTITY_ENERGY, vertices, 0.0f, vertices, n, 1e30f);
                float highest = 0.0f;
                for (int i = 0; i < n * n; i++) {
                    energy += vertices[i] * cell_size * cell_size;
                    highest = fmaxf(highest, vertices[i]);
                }
                simulationWriteQuantity(simulation, pool, 7, QUANTITY_ENERGY, vertices, 0.0f, vertices + n * n, n, 1e30f);
                const double exact = 0.25 * M_PI * 0.15 * 0.15;
                printf("energy %d, time %.2f: %.6f, exact %.6f\n", test, simulation->time, energy, exact);
                check(fabs(energy / exact - 1.0) < 0.02, "wrong energy");
                check(max_value == highest, "wrong maximum of the energy");
                check(memcmp(vertices, vertices + n * n, n * n * sizeof(float)) == 0, "the energy depends on the number of threads");
                while (moment == 0 && simulation->time < 0.8) simulationAdvance(simulation, pool, core_count, simulation->time_step, 10, INFINITY);
            }
        }
        // Standing wave cos(pi x) cos(pi t), with 4 x 4 cells in each vertex
        {
            arena.used = arena_start;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int vertices_per_side = n / 4;
            const size_t vertex_count = (size_t)vertices_per_side * vertices_per_side;
            float* averages = memoryArenaPushArray<float>(&arena, 4 * vertex_count);
            float *vertices = averages + vertex_count, *energy_averages = averages + 2 * vertex_count, *energies = averages + 3 * vertex_count;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            for (int row = 1; row <= n; row++) {
                for (int column = 1; column <= n; column++) simulation->fields.velocity[simulationCell(simulation, column - 1, row - 1)] = (Real)cos(M_PI * ((column - 0.5) * cell_size - 1.0));
            }
            const int step_count = (int)ceil(2.0 / simulation->time_step);
            for (int i = 0; i < step_count; i++) {
                simulationWriteQuantity(simulation, pool, core_count, QUANTITY_AVERAGE_AMPLITUDE, averages, 1.0f / (float)(i + 1), vertices, vertices_per_side, 1e30f);
                simulationWriteQuantity(simulation, pool, core_count, QUANTITY_AVERAGE_ENERGY, energy_averages, 1.0f / (float)(i + 1), energies, vertices_per_side, 1e30f);
                simulationAdvance(simulation, pool, core_count, 2.0 / step_count, 1, INFINITY);
            }
            // Where there is no magnetic field the electric one is the strongest: the energy is the same everywhere
            double max_error = 0.0, max_energy_error = 0.0;
            for (int i = 0; i < vertices_per_side * vertices_per_side; i++) {
                const double x = (i % vertices_per_side + 0.5) * 2.0 / vertices_per_side - 1.0;
                max_error = fmax(max_error, fabs(vertices[i] * vertices[i] - cos(M_PI * x) * cos(M_PI * x)));
                max_energy_error = fmax(max_energy_error, fabs(energies[i] / 0.25 - 1.0));
            }
            printf("averages of a standing wave: max error of the square of the amplitude %.1e, of the energy %.1e\n", max_error, max_energy_error);
            check(max_error < 0.02, "wrong average amplitude");
            check(max_energy_error < 0.02, "wrong average energy");
        }
    }

    // The energy that crosses every vertical line must be the same on average, whatever is in the way. Both
    // sides absorb, or it would take long until the average doesn't change
    {
        printf("\nenergy flow\n");
        for (int test = 0; test < 4; test++) {
            arena.used = arena_start;
            const int n = test == 0 ? 128 : 64;
            const double period = 0.45;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN});
            scene->edge_conditions[EDGE_RIGHT] = scene->edge_conditions[EDGE_LEFT] = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING});
            if (test == 0) scene->edge_conditions[EDGE_LEFT] = sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 1.0, 2.0 * M_PI / period, 0.0});
            else sceneAddPulse(scene, {-0.75, 0.2}, 0.08, 1.0);
            if (test > 0) scene->pulses[0].angular_frequency = 2.0 * M_PI / period;
            if (test >= 1) sceneAddEllipse(scene, SHAPE_LENS, wall, {0.1, 0.1}, 0.4, 0.3, 20.0);
            if (test >= 1) scene->shapes[0].wave_speed = 0.6;
            if (test >= 2) scene->shapes[0].slope_ratio = 5.0;
            if (test >= 3) sceneAddEllipse(scene, SHAPE_OBSTACLE, wall, {-0.3, -0.6}, 0.3, 0.1, 65.0);
            const int vertices_per_side = test == 1 ? n / 2 : n;
            const size_t flow_count = 2 * (size_t)vertices_per_side * vertices_per_side;
            float* flows = memoryArenaPushArray<float>(&arena, 2 * flow_count);
            float* vertices = memoryArenaPushArray<float>(&arena, flow_count / 2);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const int steps_per_period = (int)ceil(period / simulation->time_step), step_count = 4 * steps_per_period;
            simulationAdvance(simulation, pool, core_count, period / steps_per_period, (test == 0 ? 10 : 80) * steps_per_period, INFINITY);
            float max_value = 0.0f;
            for (int i = 0; i < step_count; i++) {
                simulationAverageFlow(simulation, pool, 1, flows, 1.0f / (float)(i + 1), nullptr, vertices_per_side, 0.0f);
                max_value = simulationAverageFlow(simulation, pool, core_count, flows + flow_count, 1.0f / (float)(i + 1), vertices, vertices_per_side, 1e30f);
                simulationAdvance(simulation, pool, core_count, period / steps_per_period, 1, INFINITY);
            }
            double lowest = INFINITY, highest = 0.0;
            // After the source
            for (int column = test == 0 ? 1 : 9 * vertices_per_side / 20; column < vertices_per_side - 1; column++) {
                double power = 0.0;
                for (int row = 0; row < vertices_per_side; row++) power += flows[2 * (row * vertices_per_side + column)] * 2.0 / vertices_per_side;
                lowest = fmin(lowest, power);
                highest = fmax(highest, power);
            }
            float highest_vertex = 0.0f;
            for (size_t i = 0; i < flow_count / 2; i++) {
                if (vertices[i] < 1e30f) highest_vertex = fmaxf(highest_vertex, vertices[i]);
            }
            printf("flow %d: power from %.4f to %.4f", test, lowest, highest);
            // Of a plane wave: half of the square of its amplitude, in an edge of length 2
            const double exact = 1.0;
            printf(test == 0 ? ", exact %.4f\n" : "\n", exact);
            check((highest - lowest) < 0.01 * highest, "the energy flow is not conserved");
            check(test > 0 || (fabs(lowest / exact - 1.0) < 0.02 && fabs(highest / exact - 1.0) < 0.02), "wrong energy flow of a plane wave");
            check(max_value == highest_vertex && max_value > 0.0f, "wrong maximum of the energy flow");
            check(memcmp(flows, flows + flow_count, flow_count * sizeof(float)) == 0, "the energy flow depends on the number of threads");
        }
    }

    // Areas enclosed by the curves
    {
        printf("\nareas\n");
        struct AreaTest {
            const char* name;
            double exact;
        };
        const AreaTest tests[] = {{"ellipse", M_PI * 0.6 * 0.35}, {"parabola segment", 4.0 / 3.0 * 0.7 * 0.8 * 0.49}, {"quadratic Bezier segment", 0.0},
                                  {"two containers with an obstacle", 0.36 + 0.5 * 0.2 + 0.04 - 0.01}};
        for (int i = 0; i < 4; i++) {
            arena.used = arena_start;
            emptyScene(scene, {BOUNDARY_NEUMANN});
            double exact = tests[i].exact;
            if (i == 0) {
                sceneAddEllipse(scene, SHAPE_CONTAINER, 0, {0.1, 0.07}, 0.6, 0.35, 40.0);
            } else if (i == 1) {
                Curve parabola = curveParabolaArc({0.03, -0.3}, 29.0, 0.8, -0.7, 0.7);
                sceneBeginShape(scene, SHAPE_CONTAINER);
                sceneAddCurve(scene, 0, parabola);
                sceneAddCurve(scene, 0, curveLine(curveEvaluate(&parabola, 0.7), curveEvaluate(&parabola, -0.7)));
            } else if (i == 3) {
                // Two that overlap, another one alone, and an obstacle inside of the first
                sceneAddRectangle(scene, SHAPE_CONTAINER, 0, {{-0.2, 0.0}, 0.6, 0.6, 0.0});
                sceneAddRectangle(scene, SHAPE_CONTAINER, 0, {{0.3, 0.0}, 0.6, 0.2, 0.0});
                sceneAddRectangle(scene, SHAPE_CONTAINER, 0, {{0.7, 0.7}, 0.2, 0.2, 0.0});
                sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{-0.35, 0.1}, 0.1, 0.1, 0.0});
                // Areas are sampled, the errors of sides parallel to the grid don't cancel
                sceneRotateAndScaleItems(scene, {15, 0}, {0.0, 0.0}, 17.0, 1.0);
            } else {
                // Two thirds of the triangle of its control points
                Vector2 a = {-0.8, -0.6}, b = {0.1, 0.9}, c = {0.7, -0.4};
                exact = fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 3.0;
                sceneBeginShape(scene, SHAPE_CONTAINER);
                sceneAddCurve(scene, 0, curveQuadraticBezier(a, b, c));
                sceneAddCurve(scene, 0, curveLine(c, a));
            }
            CutCells cells;
            check(cutCellsCompute(&cells, &arena, pool, core_count, scene, 64), "the cut cells could not be computed");
            double area = 0.0;
            for (int j = 0; j < cells.stride * cells.stride; j++) area += cells.volume[j] / (32.0 * 32.0);
            printf("%-36s %.7f, exact %.7f\n", tests[i].name, area, exact);
            check(fabs(area - exact) < 1e-4 * exact, "wrong area");
        }
    }

    // Random obstacles with noise as the initial state. Without sources the
    // energy can never grow, however the grid is cut.
    {
        printf("\nstability with random obstacles, %d steps\n", stability_step_count);
        uint32_t random_state = 12345;
        const BoundaryType types[] = {BOUNDARY_DIRICHLET, BOUNDARY_NEUMANN, BOUNDARY_ABSORBING};
        for (int test = 0; test < 24; test++) {
            arena.used = arena_start;
            double random[64];
            for (double& value : random) {
                random_state ^= random_state << 13;
                random_state ^= random_state >> 17;
                random_state ^= random_state << 5;
                value = random_state / 4294967296.0;
            }
            emptyScene(scene, {test % 4 == 3 ? BOUNDARY_PERIODIC : types[test % 2]});
            for (int i = 0; i < 6; i++) {
                const double* r = random + 6 * i;
                // The first tests use a single type, the last ones mix them
                int condition = sceneAddBoundaryCondition(scene, {types[test % 12 < 6 ? test % 2 : i % 3]});
                sceneAddEllipse(scene, SHAPE_OBSTACLE, condition, {2.0 * r[0] - 1.0, 2.0 * r[1] - 1.0}, 0.05 + 0.3 * r[2], 0.05 + 0.3 * r[3], 180.0 * r[4]);
            }
            // Many small ones, some thinner than a cell
            for (int i = 0; i < 20 && test >= 12; i++) {
                const double* q = random + i;
                sceneAddEllipse(scene, SHAPE_LENS, 1, {2.0 * q[0] - 1.0, 2.0 * q[7] - 1.0}, 0.2 * q[13], 0.02 + 0.1 * q[20], 180.0 * q[27]);
                scene->shapes[scene->shape_count - 1].slope_ratio = pow(100.0, 2.0 * q[31] - 1.0);
            }
            // Fast and slow lenses, one over the other, that go out of the domain
            for (int i = 0; i < 2 && test % 2 == 1; i++) {
                sceneAddEllipse(scene, SHAPE_LENS, 1, {0.7 * i, 0.3 * i}, 0.6, 0.5, 20.0);
                scene->shapes[scene->shape_count - 1].wave_speed = i == 0 ? 2.5 : 0.4;
                // The second half of the tests is the same with slope jumps, up to the biggest ones
                if (test >= 12) scene->shapes[scene->shape_count - 1].slope_ratio = pow(test < 18 ? 4.0 : 100.0, i == 0 ? 1.0 : -1.0);
            }
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 48, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);

            // With K = -mass * coefficients, what the leapfrog keeps is (v M v + u K u) / 2 where the product has the u of half of a step before
            // the wave and the one of half of a step later. With the u of the same instant, that is u K u - (time_step / 2)^2 v K v
            const int stride = simulation->stride;
            const double regular = simulation->regular_coefficient;
            double energies[2] = {};
            double max_asymmetry = 0.0;
            for (int cell = 0; cell < stride * stride; cell++) {
                if (!simulation->has_fluid[cell]) continue;
                random_state ^= random_state << 13;
                random_state ^= random_state >> 17;
                random_state ^= random_state << 5;
                simulation->fields.displacement[cell] = random_state / 4294967296.0 - 0.5;
            }
            setSlopes(simulation);
            double* asymmetry = memoryArenaPushArray<double>(&arena, 4 * (size_t)stride * stride);
            double* corner_asymmetry = memoryArenaPushArray<double>(&arena, 4 * (size_t)stride * stride);
            for (int moment = 0; moment < 2; moment++) {
                simulationSynchronize(simulation, pool, core_count);
                const double lead = 0.5 * simulation->time_step;
                const Real *u = simulation->fields.displacement, *left = simulation->slopes[0];
                Real* bottom = simulation->slopes[1];
                Real* v = simulation->fields.velocity;
                const int n = simulation->cells_per_side;
                for (int i = 1; i <= n && simulation->is_periodic[0]; i++) {
                    v[i * stride] = v[i * stride + n];
                    v[i * stride + n + 1] = v[i * stride + 1];
                    v[i] = v[n * stride + i];
                    v[(n + 1) * stride + i] = v[stride + i];
                }
                // The simulation does not use this row, it reads the first one
                if (simulation->is_periodic[1]) memcpy(bottom + (n + 1) * stride, bottom + stride, stride * sizeof(Real));
                if (simulation->is_periodic[0]) {
                    v[0] = v[n * stride + n];
                    v[n + 1] = v[n * stride + 1];
                    v[(n + 1) * stride] = v[stride + n];
                    v[(n + 1) * stride + n + 1] = v[stride + 1];
                }
                for (int i = 0; i < simulation->regular_run_count; i++) {
                    for (int j = 0; j < simulation->regular_runs[i].cell_count; j++) {
                        int cell = simulation->regular_runs[i].first_cell + j;
                        const double coefficient = simulation->regular_runs[i].coefficient, force = coefficient * ((double)v[cell - 1] + v[cell + 1] + v[cell - stride] + v[cell + stride] - 4.0 * v[cell]);
                        const double slopes[4] = {left[cell], left[cell + 1], bottom[cell], bottom[cell + stride]};
                        // Half of each face is of the other cell
                        double square_sum = 0.0;
                        for (double slope : slopes) square_sum += 0.5 * coefficient * slope * slope;
                        energies[moment] += 0.5 * simulation->mass[cell] * (v[cell] * v[cell] + square_sum + lead * lead * v[cell] * force);
                        for (int side = 0; side < 4; side++) asymmetry[4 * cell + side] = simulation->regular_runs[i].coefficient * simulation->mass[cell];
                    }
                }
                for (int i = 0; i < simulation->irregular_cell_count; i++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[i];
                    int cell = irregular->cell;
                    const Real* c = irregular->neighbor_coefficients;
                    const Real* corners = irregular->corner_coefficients;
                    double force = c[0] * v[cell - 1] + c[1] * v[cell + 1] + c[2] * v[cell - stride] + c[3] * v[cell + stride] - irregular->diagonal * v[cell];
                    force += corners[0] * v[cell - stride - 1] + corners[1] * v[cell - stride + 1] + corners[2] * v[cell + stride - 1] + corners[3] * v[cell + stride + 1];
                    // Without charges the slope to a corner is the same by any path
                    const double slopes[4] = {left[cell], left[cell + 1], bottom[cell], bottom[cell + stride]};
                    const double corner_slopes[4] = {-(double)left[cell] - bottom[cell - 1], (double)left[cell + 1] - bottom[cell + 1], -(double)left[cell] + bottom[cell + stride - 1], (double)left[cell + 1] + bottom[cell + stride + 1]};
                    double square_sum = irregular->wall_coefficient * u[cell] * u[cell];
                    for (int k = 0; k < 4; k++) square_sum += 0.5 * (c[k] * slopes[k] * slopes[k] + corners[k] * corner_slopes[k] * corner_slopes[k]);
                    energies[moment] += 0.5 * simulation->mass[cell] * (v[cell] * v[cell] + square_sum + lead * lead * v[cell] * force);
                    for (int side = 0; side < 4; side++) {
                        asymmetry[4 * cell + side] = c[side] * simulation->mass[cell];
                        corner_asymmetry[4 * cell + side] = corners[side] * simulation->mass[cell];
                    }
                }
                if (moment == 0) simulationAdvance(simulation, pool, core_count, simulation->time_step, stability_step_count, INFINITY);
            }
            // Relative to the coefficients, that are rounded to Real and can be much bigger than the regular one
            auto measureAsymmetry = [&](double a, double b) { max_asymmetry = fmax(max_asymmetry, fabs(a - b) / fmax(regular, fmax(fabs(a), fabs(b)))); };
            for (int row = 1; row <= simulation->cells_per_side; row++) {
                for (int column = 1; column <= simulation->cells_per_side; column++) {
                    int cell = row * stride + column;
                    if (column > 1) measureAsymmetry(asymmetry[4 * cell], asymmetry[4 * (cell - 1) + 1]);
                    if (row > 1) measureAsymmetry(asymmetry[4 * cell + 2], asymmetry[4 * (cell - stride) + 3]);
                    if (row > 1 && column > 1) measureAsymmetry(corner_asymmetry[4 * cell], corner_asymmetry[4 * (cell - stride - 1) + 3]);
                    if (row > 1 && column < stride - 2) measureAsymmetry(corner_asymmetry[4 * cell + 1], corner_asymmetry[4 * (cell - stride + 1) + 2]);
                }
            }
            double relative_time_step = simulation->time_step / simulation->cell_size;
            printf("%2d: energy %.3e -> %.3e, asymmetry %.1e, time step %.2f cells\n", test, energies[0], energies[1], max_asymmetry, relative_time_step);
            // With float the rounding changes it up to 1e-5, the same with 4 times more steps
            check(energies[1] <= energies[0] * (1.0 + (USES_DOUBLE ? 1e-12 : 2e-5)) && energies[1] >= 0.0, "the energy grew");
            check(max_asymmetry < (USES_DOUBLE ? 1e-9 : 1e-6), "the discretization is not symmetric");
        }
    }

    // Rotating and scaling a shape moves every point of its curves the same way
    {
        printf("\nrotation and scale of shapes\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
        const Vector2 center = {0.2, -0.3};
        const double rotation = 37.0, scale = 1.7;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneBeginShape(scene, SHAPE_OBSTACLE);
        sceneAddCurve(scene, 0, curveLine({0.1, 0.2}, {0.5, -0.4}));
        sceneAddCurve(scene, 0, curveQuadraticBezier({0.1, 0.2}, {0.3, 0.9}, {0.5, -0.4}));
        sceneAddCurve(scene, 0, curveCubicBezier({0.1, 0.2}, {0.3, 0.9}, {-0.7, 0.1}, {0.5, -0.4}));
        sceneAddCurve(scene, 0, curveEllipseArc({-0.2, 0.3}, 0.4, 0.2, 25.0, 10.0, 200.0));
        sceneAddCurve(scene, 0, curveParabolaArc({0.3, 0.1}, -60.0, 1.5, -0.3, 0.4));
        double max_error = 0.0;
        for (int i = 0; i < scene->curve_count; i++) {
            Curve before = scene->curves[i];
            sceneRotateAndScaleShape(scene, 0, center, rotation, scale);
            const Curve* after = &scene->curves[i];
            for (int j = 0; j <= 10; j++) {
                Vector2 a = curveEvaluate(&before, before.t_start + (before.t_end - before.t_start) * j / 10.0);
                Vector2 b = curveEvaluate(after, after->t_start + (after->t_end - after->t_start) * j / 10.0);
                double c = scale * cos(rotation * M_PI / 180.0), s = scale * sin(rotation * M_PI / 180.0);
                double x = center.x + c * (a.x - center.x) - s * (a.y - center.y), y = center.y + s * (a.x - center.x) + c * (a.y - center.y);
                max_error = fmax(max_error, hypot(b.x - x, b.y - y));
            }
            sceneRotateAndScaleShape(scene, 0, center, -rotation, 1.0 / scale);
        }
        printf("max error %.1e\n", max_error);
        check(max_error < 1e-12, "a rotated shape is not in its place");
    }

    // Rectangles keep their sizes, and files keep their form
    {
        printf("\nrectangles\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 2);
        char path[64];
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        char error[256] = "";
        scene->wave_speed = 1.0;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{0.1, -0.2}, 0.7, 0.3, 0.0});
        sceneRotateAndScaleShape(scene, 0, {0.1, -0.2}, 130.0, 0.5);
        sceneTranslateShape(scene, 0, {0.2, 0.1});
        Rectangle rectangle = sceneGetRectangle(scene, 0);
        double difference = fabs(rectangle.center.x - 0.3) + fabs(rectangle.center.y + 0.1) + fabs(rectangle.width - 0.35) + fabs(rectangle.height - 0.15)
            + fabs(rectangle.rotation - 130.0);
        check(difference < 1e-12, "a rectangle has changed its form");
        bool is_saved = sceneFileSave(scene, path, error, sizeof(error)) && sceneFileLoad(&scene[1], path, &arena, error, sizeof(error));
        remove(path);
        bool is_equal = is_saved && scene[1].shape_count == 1 && scene[1].curve_count == 4 && scene[1].shapes[0].form == FORM_RECTANGLE;
        for (int i = 0; i < 4 && is_equal; i++) is_equal = memcmp(scene[0].curves[i].parameters, scene[1].curves[i].parameters, sizeof(Curve::parameters)) == 0;
        check(is_equal, "a rectangle is not read as it was written");
        scene->curves[1].parameters[0] = scene->curves[0].parameters[2] += 0.01;
        check(!sceneValidate(scene, error, sizeof(error)), "a deformed rectangle is accepted");
        scene->shapes[0].form = FORM_FREE;
        check(sceneValidate(scene, error, sizeof(error)), "a free contour is not accepted");
    }

    // Mirrors stay mirrors
    {
        printf("\nmirrors\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 2);
        char path[64], error[256] = "";
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        scene->wave_speed = 1.0;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddMirror(scene, SHAPE_OBSTACLE, 0, {{0.1, -0.2}, 0.2, 0.8, 0.1, 30.0});
        const Vector2 focus = alignmentFrame(scene, {1, 0}).points[1];
        check(sceneValidate(scene, error, sizeof(error)) && fabs(focus.x - 0.1 - 0.2 * cos(M_PI / 6.0)) + fabs(focus.y + 0.2 - 0.1) < 1e-12, "wrong mirror");
        for (int i = 0; i < 100; i++) sceneRotateAndScaleShape(scene, 0, {0.3, 0.1}, 37.0, i % 2 ? 1.25 : 0.8);
        sceneRotateAndScaleShape(scene, 0, {0.1, -0.2}, 100.0, 0.5);
        const Mirror mirror = sceneGetMirror(scene, 0);
        const double difference = fabs(mirror.focus - 0.1) + fabs(mirror.width - 0.4) + fabs(mirror.thickness - 0.05) + fabs(remainder(mirror.rotation - 230.0, 360.0));
        check(difference < 1e-9 && sceneValidate(scene, error, sizeof(error)), "a mirror has changed its form");
        check(scene->shapes[0].rotation == 0.0, "a mirror has two rotations");
        bool is_equal = sceneFileSave(scene, path, error, sizeof(error)) && sceneFileLoad(&scene[1], path, &arena, error, sizeof(error)) && scene[1].shapes[0].form == FORM_MIRROR;
        remove(path);
        for (int i = 0; i < 4 && is_equal; i++) is_equal = memcmp(scene[0].curves[i].parameters, scene[1].curves[i].parameters, sizeof(Curve::parameters)) == 0;
        check(is_equal, "a mirror is not read as it was written");
        sceneFreeForm(scene, 0);
        check(sceneIsMirror(scene, 0) && fabs(remainder(scene->shapes[0].rotation - 230.0, 360.0)) < 1e-9, "a free mirror is not recognized");
        scene->curves[1].parameters[2] = scene->curves[2].parameters[0] += 0.01;
        check(!sceneIsMirror(scene, 0) && sceneValidate(scene, error, sizeof(error)), "a deformed mirror is recognized");
        scene->shapes[0].form = FORM_MIRROR;
        check(!sceneValidate(scene, error, sizeof(error)), "a deformed mirror is accepted");
    }

    // Gratings keep their form, and the number of slits can change
    {
        printf("\ngratings\n");
        const size_t arena_used = arena.used;
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 2);
        char path[64], error[256] = "";
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        scene->wave_speed = 1.0;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddBoundaryCondition(scene, {BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "other"});
        sceneAddGrating(scene, SHAPE_OBSTACLE, 0, {{0.1, -0.2}, 3, 0.05, 0.15, 0.9, 0.04, 30.0});
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 1, {{0.7, 0.7}, 0.1, 0.2, 0.0});
        const auto isGrating = [&](int slit_count, double slit_width, double spacing, double length, double thickness, double rotation) {
            const Grating grating = sceneGetGrating(scene, 0);
            const double difference = fabs(grating.center.x - 0.1) + fabs(grating.center.y + 0.2) + fabs(grating.slit_width - slit_width) + fabs(grating.spacing - spacing)
                + fabs(grating.length - length) + fabs(grating.thickness - thickness) + fabs(remainder(grating.rotation - rotation, 360.0));
            const Rectangle rectangle = sceneGetRectangle(scene, 1);
            return sceneValidate(scene, error, sizeof(error)) && grating.slit_count == slit_count && difference < 1e-9 && scene->shapes[0].curve_count == 4 * (slit_count + 1)
                && scene->shapes[1].first_curve == 4 * (slit_count + 1) && scene->curve_count == 4 * (slit_count + 2) && fabs(rectangle.height - 0.2) < 1e-12
                && scene->curves[scene->curve_count - 1].boundary_condition == 1;
        };
        check(isGrating(3, 0.05, 0.15, 0.9, 0.04, 30.0), "wrong grating");
        for (int i = 0; i < 100; i++) sceneRotateAndScaleShape(scene, 0, {0.3, 0.1}, 37.0, i % 2 ? 1.25 : 0.8);
        sceneRotateAndScaleShape(scene, 0, {0.1, -0.2}, -3700.0, 1.0);
        scene->curves[12].boundary_condition = 1; // of the last wall
        Grating grating = {{0.1, -0.2}, 3, 0.05, 0.15, 0.9, 0.04, 30.0};
        const int counts[] = {1, 6, 2, 3};
        for (int count : counts) {
            grating.slit_count = count;
            sceneSetGrating(scene, 0, grating);
            check(isGrating(count, 0.05, count == 1 ? 0.1 : 0.15, 0.9, 0.04, 30.0) && scene->curves[4 * count].boundary_condition == 1 && scene->curves[4 * count - 4].boundary_condition == 0,
                  "wrong grating after changing its slits");
        }
        bool is_equal = sceneFileSave(scene, path, error, sizeof(error)) && sceneFileLoad(&scene[1], path, &arena, error, sizeof(error)) && scene[1].shapes[0].form == FORM_GRATING;
        remove(path);
        for (int i = 0; i < 16 && is_equal; i++) is_equal = memcmp(scene[0].curves[i].parameters, scene[1].curves[i].parameters, sizeof(Curve::parameters)) == 0;
        check(is_equal, "a grating is not read as it was written");
        // The same cells as with separate rectangles
        memcpy(&scene[1], scene, sizeof(Scene));
        SceneItems walls;
        check(sceneSeparateGrating(&scene[1], 0, &walls) && walls.shapes == 0b1111 && scene[1].shape_count == 5 && scene[1].shapes[4].first_curve == 16 && sceneValidate(&scene[1], error, sizeof(error)),
              "the walls of a grating are not rectangles");
        for (int type = SHAPE_OBSTACLE; type <= SHAPE_LENS; type += SHAPE_LENS - SHAPE_OBSTACLE) {
            const size_t cells_start = arena.used;
            CutCells cells[2] = {};
            double area = 0.0;
            bool are_equal = true;
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < scene[i].shape_count; j++) sceneSetShapeType(&scene[i], j, (ShapeType)type);
                check(cutCellsCompute(&cells[i], &arena, pool, core_count, &scene[i], 128), "the cut cells could not be computed");
            }
            for (int i = 0; i < cells[0].stride * cells[0].stride; i++) {
                are_equal = are_equal && cells[0].volume[i] == cells[1].volume[i] && cells[0].mass[i] == cells[1].mass[i];
                area += cells[0].mass[i] / (64.0 * 64.0);
            }
            // Of the grating and the rectangle. With the speed of new lenses the density is 1.5^2
            const double solid = 0.04 * (0.9 - 3.0 * 0.05) + 0.1 * 0.2;
            check(are_equal && fabs(area - (4.0 + (type == SHAPE_LENS ? 1.25 : -1.0) * solid)) < 1e-4, "a grating is not the same as its walls");
            arena.used = cells_start;
        }
        scene->curves[1].parameters[2] = scene->curves[2].parameters[0] += 0.01;
        check(!sceneValidate(scene, error, sizeof(error)), "a deformed grating is accepted");
        arena.used = arena_used;
    }

    // Lenses, and the ones that are biconvex
    {
        printf("\nlenses\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 2);
        char path[64], error[256] = "";
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        scene->wave_speed = 1.0;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddBiconvex(scene, SHAPE_LENS, 0, {{0.1, -0.2}, 0.8, 0.2, 30.0});
        check(sceneValidate(scene, error, sizeof(error)) && scene->shapes[0].wave_speed == 1.0 / 1.5, "wrong lens");
        sceneRotateAndScaleShape(scene, 0, {0.1, -0.2}, 100.0, 0.5);
        const Biconvex biconvex = sceneGetBiconvex(scene, 0);
        check(fabs(biconvex.height - 0.4) + fabs(biconvex.thickness - 0.1) + fabs(biconvex.rotation - 130.0) + fabs(biconvex.center.x - 0.1) < 1e-9, "a biconvex shape has changed its form");
        scene->shapes[0].wave_speed = 0.37;
        scene->shapes[0].slope_ratio = 2.3;
        bool is_equal = sceneFileSave(scene, path, error, sizeof(error)) && sceneFileLoad(&scene[1], path, &arena, error, sizeof(error));
        remove(path);
        is_equal = is_equal && scene[1].shapes[0].type == SHAPE_LENS && scene[1].shapes[0].form == FORM_BICONVEX && scene[1].shapes[0].wave_speed == 0.37 && scene[1].shapes[0].slope_ratio == 2.3 && memcmp(scene->curves[0].parameters, scene[1].curves[0].parameters, sizeof(Curve::parameters)) == 0;
        check(is_equal, "a lens is not read as it was written");
        // The focus of a whole circle is known: radius * index / (2 * (index - 1))
        sceneSetBiconvex(scene, 0, {{0.0, 0.0}, 0.6, 0.6, 0.0});
        scene->shapes[0].wave_speed = 0.8;
        check(fabs(sceneFocalDistance(scene, 0) - 0.3 * 1.25 / 0.5) < 1e-12, "wrong focal distance");
        scene->shapes[0].wave_speed = 1.0;
        check(isinf(sceneFocalDistance(scene, 0)), "something without index has a focus");
        scene->shapes[0].wave_speed = 20.0;
        check(!sceneValidate(scene, error, sizeof(error)), "a lens too fast is accepted");
        sceneSetShapeType(scene, 0, SHAPE_OBSTACLE);
        sceneFreeForm(scene, 0);
        double max_error = 0.0;
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j <= 10; j++) max_error = fmax(max_error, fabs(hypot(curveEvaluate(&scene->curves[i], 0.1 * j).x, curveEvaluate(&scene->curves[i], 0.1 * j).y) - 0.3));
        }
        check(scene->shapes[0].curve_count == 4 && scene->shapes[0].wave_speed == 0.0 && scene->shapes[0].slope_ratio == 0.0 && max_error < 1e-4 && sceneValidate(scene, error, sizeof(error)), "a free lens is not almost the same");
    }

    // The material of a concave lens is only inside of it, in any direction of its contour
    for (int direction = 0; direction < 2; direction++) {
        const size_t arena_used = arena.used, scratch_used = scratch.used;
        const Vector2 corners[4] = {{-0.35, -0.3}, {0.35, -0.3}, {0.35, 0.3}, {-0.35, 0.3}}, control = {0.0, -0.5}; // the top is a parabola 0.4 deep
        emptyScene(scene, {BOUNDARY_NEUMANN});
        sceneBeginShape(scene, SHAPE_LENS);
        for (int i = 0; i < 4; i++) {
            const int side = direction == 0 ? i : 3 - i;
            const Vector2 a = corners[direction == 0 ? side : (side + 1) % 4], b = corners[direction == 0 ? (side + 1) % 4 : side];
            sceneAddCurve(scene, 0, side == 2 ? curveQuadraticBezier(a, control, b) : curveLine(a, b));
        }
        scene->shapes[0].wave_speed = 0.5;
        CutCells cells;
        if (!cutCellsCompute(&cells, &scratch, pool, core_count, scene, 128)) fatalError("the shapes are too complex");
        double excess = 0.0;
        for (int i = 0; i < cells.stride * cells.stride; i++) excess += (cells.mass[i] - cells.volume[i]) / (64.0 * 64.0);
        const double area = 0.7 * 0.6 - 2.0 / 3.0 * 0.7 * 0.4;
        check(fabs(excess - 3.0 * area) < 1e-4, "wrong mass of a concave lens");
        arena.used = arena_used;
        scratch.used = scratch_used;
    }

    // Circles stay circles, and files keep their form
    {
        printf("\ncircles\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 2);
        char path[64];
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        char error[256] = "";
        scene->wave_speed = 1.0;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddCircle(scene, SHAPE_CONTAINER, 0, {0.1, -0.2}, 0.3);
        sceneRotateAndScaleShape(scene, 0, {0.0, 0.0}, 77.0, 0.7);
        const double* p = scene->curves[0].parameters;
        check(sceneValidate(scene, error, sizeof(error)) && p[2] == p[3] && fabs(p[2] - 0.21) < 1e-12, "a circle has changed its form");
        bool is_saved = sceneFileSave(scene, path, error, sizeof(error)) && sceneFileLoad(&scene[1], path, &arena, error, sizeof(error));
        remove(path);
        check(is_saved && scene[1].shapes[0].form == FORM_CIRCLE && memcmp(p, scene[1].curves[0].parameters, sizeof(Curve::parameters)) == 0, "a circle is not read as it was written");
        sceneAddEllipse(scene, SHAPE_OBSTACLE, 0, {0.0, 0.0}, 0.4, 0.1, 30.0);
        check(sceneIsEllipse(scene, 1), "an ellipse is not recognized");
        sceneTurnIntoCircle(scene, 1);
        check(fabs(scene->curves[1].parameters[2] - 0.2) < 1e-12 && sceneValidate(scene, error, sizeof(error)), "an ellipse is not turned into a circle");
    }

    // Alignments
    {
        printf("\nalignments\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
        // Angles and distances, everywhere around two points
        double max_error = 0.0;
        uint32_t random = 1;
        for (int i = 0; i < 1000; i++) {
            double r[6];
            for (double& value : r) {
                random = random * 1664525u + 1013904223u;
                value = (random >> 8) / 16777216.0;
            }
            const Vector2 a = {r[0], r[1]}, b = {r[2] - 1.0, r[3]};
            const double angle = i % 10 == 0 ? 180.0 : 1.0 + 178.0 * r[4], proportion = i % 7 == 0 ? 1.0 : 0.3 + 3.0 * r[5];
            const bool is_left = i % 2;
            const Vector2 p = alignmentPosition(a, b, angle, proportion, is_left);
            const double side = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            max_error = fmax(max_error, fabs(alignmentAngle(a, b, p) - angle));
            max_error = fmax(max_error, fabs(hypot(p.x - a.x, p.y - a.y) / hypot(p.x - b.x, p.y - b.y) - proportion));
            if (angle < 179.0) check((side > 0.0) == is_left, "wrong side");
        }
        printf("max error of angles and proportions %.1e\n", max_error);
        check(max_error < 1e-7, "wrong angle or proportion");

        // Two mirrors, one of them turned and out of place
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        for (int i = 0; i < 2; i++) {
            sceneBeginShape(scene, SHAPE_OBSTACLE);
            sceneAddCurve(scene, 0, curveParabolaArc({-0.5, 0.0}, -90.0, 1.25, -0.4, 0.4));
            sceneAddCurve(scene, 0, curveLine({-0.3, -0.4}, {-0.3, 0.4}));
            sceneJoinCurves(scene, i, 0);
        }
        sceneRotateAndScaleItems(scene, {3, 0}, {0.0, 0.0}, 20.0, 1.0);
        AlignmentFrame first = alignmentFrame(scene, {1, 0});
        check(first.is_mirror && fabs(first.axes[0] - 20.0) < 1e-12 && fabs(hypot(first.points[1].x - first.points[0].x, first.points[1].y - first.points[0].y) - 0.2) < 1e-12, "wrong axis or focus of a mirror");
        sceneRotateAndScaleItems(scene, {2, 0}, first.points[0], 130.0, 1.5);
        sceneTranslateItems(scene, {2, 0}, {0.9, 0.4});
        const SceneItems references[2] = {{1, 0}, {4, 0}};
        AlignmentGuides guides;
        alignmentSnap(scene, {2, 0}, references, 1, true, 0.2, &guides);
        AlignmentFrame second = alignmentFrame(scene, {2, 0});
        const Vector2 between = {second.points[0].x - first.points[0].x, second.points[0].y - first.points[0].y};
        const double axis_x = cos(first.axes[0] * M_PI / 180.0), axis_y = sin(first.axes[0] * M_PI / 180.0);
        check(fabs(axis_x * between.y - axis_y * between.x) < 1e-12 && fabs(fabs(remainder(second.axes[0] - first.axes[0], 360.0)) - 180.0) < 1e-9, "the mirrors are not face to face in one axis");
        // Near its focus they share it
        sceneTranslateItems(scene, {2, 0}, {first.points[1].x - second.points[1].x + 0.03, first.points[1].y - second.points[1].y});
        alignmentSnap(scene, {2, 0}, references, 1, true, 0.1, &guides);
        second = alignmentFrame(scene, {2, 0});
        check(guides.has_point && hypot(first.points[1].x - second.points[1].x, first.points[1].y - second.points[1].y) < 1e-12, "the mirrors don't share the focus");

        // A flat side between two circles, and two lines without references
        scene->shape_count = scene->curve_count = 0;
        sceneAddCircle(scene, SHAPE_OBSTACLE, 0, {-0.5, 0.1}, 0.1);
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{0.02, -0.41}, 0.5, 0.1, 25.0});
        sceneAddCircle(scene, SHAPE_OBSTACLE, 0, {0.5, 0.1}, 0.1);
        alignmentSnap(scene, {2, 0}, references, 2, true, 0.05, &guides);
        Rectangle rectangle = sceneGetRectangle(scene, 1);
        check(fabs(rectangle.center.x) < 1e-12 && fabs(rectangle.center.y + 0.4) < 1e-12 && fabs(rectangle.rotation) < 1e-9 && fabs(guides.angle - 90.0) < 1e-9 && guides.is_same_distance, "the angle is not 90 degrees");
        sceneSetRectangle(scene, 1, {{0.51, -0.02}, 0.3, 0.2, 0.0});
        alignmentSnap(scene, {2, 0}, nullptr, 0, true, 0.05, &guides);
        rectangle = sceneGetRectangle(scene, 1);
        check(guides.line_count == 2 && fabs(rectangle.center.x - 0.5) < 1e-12 && fabs(rectangle.center.y) < 1e-12, "it is not aligned with two things");
        sceneSetRectangle(scene, 1, {{0.3, -0.3}, 0.3, 0.2, 10.0});
        alignmentSnap(scene, {2, 0}, nullptr, 0, true, 0.05, &guides);
        check(guides.line_count == 0 && !guides.has_point && fabs(sceneGetRectangle(scene, 1).center.x - 0.3) < 1e-12, "it moves without anything near");
    }

    // The box of a shape turns with it: its center and size don't depend on the rotation
    {
        printf("\norientation\n");
        Scene* scenes = memoryArenaPushArray<Scene>(&arena, 2);
        Scene* scene = &scenes[0];
        char path[64], error[256] = "";
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        scene->wave_speed = 1.0;
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        const Vector2 points[3] = {{0.0, 0.0}, {0.6, 0.1}, {0.1, 0.4}};
        sceneBeginShape(scene, SHAPE_OBSTACLE);
        for (int i = 0; i < 3; i++) sceneAddCurve(scene, 0, curveLine(points[i], points[(i + 1) % 3]));
        const Vector2 center = alignmentFrame(scene, {1, 0}).points[0];
        for (int i = 1; i <= 7; i++) {
            sceneRotateAndScaleShape(scene, 0, center, 25.0, 1.0);
            const Vector2 rotated_center = alignmentFrame(scene, {1, 0}).points[0];
            Vector2 low, high;
            sceneItemsBounds(scene, {1, 0}, &low, &high, alignmentOrientation(scene, {1, 0}));
            check(fabs(alignmentOrientation(scene, {1, 0}) - 25.0 * i) < 1e-9, "wrong orientation");
            check(hypot(rotated_center.x - center.x, rotated_center.y - center.y) < 1e-12, "the center moves when rotating");
            check(fabs(high.x - low.x - 0.6) + fabs(high.y - low.y - 0.4) < 1e-12, "the box changes when rotating");
        }
        bool is_saved = sceneFileSave(scene, path, error, sizeof(error)) && sceneFileLoad(&scenes[1], path, &arena, error, sizeof(error));
        remove(path);
        check(is_saved && scenes[1].shapes[0].rotation == scene->shapes[0].rotation, "the orientation is not read as it was written");
        // It is kept when the form is not
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{0.0, 0.0}, 0.3, 0.1, 40.0});
        sceneFreeForm(scene, 1);
        sceneRotateAndScaleShape(scene, 1, {0.0, 0.0}, 5.0, 1.0);
        check(fabs(alignmentOrientation(scene, {2, 0}) - 45.0) < 1e-9, "a free rectangle forgets its orientation");
    }

    // Rotations into alignment, without moving what is rotated
    {
        printf("\naligned rotations\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{-0.5, 0.0}, 0.3, 0.1, 25.0});
        sceneAddEllipse(scene, SHAPE_OBSTACLE, 0, {0.0, -0.5}, 0.3, 0.1, 80.0);
        sceneAddCircle(scene, SHAPE_OBSTACLE, 0, {0.5, 0.0}, 0.1);
        const SceneItems references[2] = {{1, 0}, {4, 0}};
        struct RotationTest {
            int reference_count;
            double rotation, step, tolerance, expected;
            bool is_aligned;
        };
        // The ellipse starts at 80 degrees, and its other axis at 170
        const RotationTest tests[] = {
            {1, -53.0, 0.0, 3.0, -55.0, true}, // parallel to the rectangle
            {1, 33.0, 0.0, 3.0, 35.0, true}, // the same with its other axis
            {1, 56.0, 0.0, 3.0, 55.0, true}, // towards it, at 135 degrees
            {1, -40.0, 0.0, 3.0, -40.0, false},
            {1, -42.0, 15.0, 3.0, -40.0, false}, // 15 degrees from the rectangle
            {2, 9.0, 0.0, 3.0, 10.0, true}, // halfway between both
        };
        for (const RotationTest& test : tests) {
            const AlignedRotation result = alignmentRotation(scene, {2, 0}, references, test.reference_count, test.rotation, test.step, test.tolerance);
            const bool is_right = fabs(result.rotation - test.expected) < 1e-9 && (result.description != nullptr) == test.is_aligned;
            if (!is_right) printf("expected %g, got %g, %s\n", test.expected, result.rotation, result.description ? result.description : "not aligned");
            check(is_right, "wrong aligned rotation");
        }
    }

    // Alignments of a part of a repeater
    {
        printf("\naligned repeaters\n");
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
        sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
        sceneAddCircle(scene, SHAPE_OBSTACLE, 0, {0.5, 0.45}, 0.1);
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{0.0, 0.0}, 0.1, 0.05, 10.0});
        const SceneItems references[1] = {{1, 0}}, item = {2, 0};
        AlignmentGuides guides;
        Scene* previous = memoryArenaPushArray<Scene>(&arena, 1);
        memcpy(previous, scene, sizeof(Scene));
        previous->shapes[1].repeater = {{0.1, 0.3}, 4};
        struct StepTest {
            const char* name;
            Vector2 last; // copy of 4, the first one is at -0.6 -0.3
            Vector2 expected;
        };
        const StepTest tests[] = {
            {"last copy", {0.51, 0.44}, {0.5, 0.45}},
            {"center", {1.61, 1.19}, {1.6, 1.2}},
            {"direction towards it", {0.2, 0.25}, {0.0, 0.0}},
            {"not horizontal", {0.2, -0.29}, {0.2, -0.29}},
            {"nothing", {0.1, 0.05}, {0.1, 0.05}},
        };
        for (const StepTest& test : tests) {
            sceneSetRectangle(scene, 1, {{-0.6, -0.3}, 0.1, 0.05, 10.0});
            scene->shapes[1].repeater = {{(test.last.x + 0.6) / 3.0, (test.last.y + 0.3) / 3.0}, 4};
            alignmentSnapStep(scene, previous, item, references, 1, 0.03, &guides);
            const Vector2 first = alignmentFrame(scene, item, 0).points[0], last = alignmentFrame(scene, item, 3).points[0];
            check(hypot(first.x + 0.6, first.y + 0.3) < 1e-12, "the first copy moves");
            bool is_right = hypot(last.x - test.expected.x, last.y - test.expected.y) < 1e-9;
            // This one is only checked by its angle
            if (strcmp(test.name, "direction towards it") == 0) is_right = fabs((last.x + 0.6) * 0.75 - (last.y + 0.3) * 1.1) < 1e-9 && hypot(last.x - 0.2, last.y - 0.25) < 0.03;
            if (!is_right) printf("%s: last copy at %g %g\n", test.name, last.x, last.y);
            check(is_right, "wrong alignment of a step");
        }

        // Without references: its previous direction, and the axes of the first copy
        const double directions[3] = {atan2(0.3, 0.1) * 180.0 / M_PI, 10.0, 100.0};
        for (double direction : directions) {
            sceneSetRectangle(scene, 1, {{-0.6, -0.3}, 0.1, 0.05, 10.0});
            const double angle = (direction + 1.0) * M_PI / 180.0;
            scene->shapes[1].repeater = {{0.2 * cos(angle), 0.2 * sin(angle)}, 4};
            alignmentSnapStep(scene, previous, item, nullptr, 0, 0.03, &guides);
            check(fabs(alignmentFrame(scene, item).axes[0] - direction) < 1e-9, "the line is not aligned with its repeater");
        }

        // The first copy, only with its own line and with references
        sceneSetRectangle(scene, 1, {{0.2, 0.1}, 0.1, 0.05, 10.0});
        scene->shapes[1].repeater = {{0.15, 0.2}, 3};
        memcpy(previous, scene, sizeof(Scene));
        sceneTranslateItems(scene, item, {0.3 + 0.008, 0.4 - 0.006});
        alignmentSnapBase(scene, previous, item, nullptr, 0, 0.03, &guides);
        Vector2 base = alignmentFrame(scene, item, 0).points[0];
        check(hypot(base.x - 0.5, base.y - 0.5) < 1e-12, "the first copy is not aligned with its line");
        sceneTranslateItems(scene, item, {0.49 - base.x, 0.44 - base.y});
        memcpy(previous, scene, sizeof(Scene));
        sceneTranslateItems(scene, item, {0.1, 0.0});
        alignmentSnapBase(scene, previous, item, nullptr, 0, 0.03, &guides);
        base = alignmentFrame(scene, item, 0).points[0];
        check(hypot(base.x - 0.59, base.y - 0.44) < 1e-12 && guides.line_count == 0, "the first copy is aligned with something that is not a reference");
        alignmentSnapBase(scene, previous, item, references, 1, 0.03, &guides);
        base = alignmentFrame(scene, item, 0).points[0];
        check(hypot(base.x - 0.59, base.y - 0.45) < 1e-12, "the first copy is not aligned with the reference");

        // Drawn shapes don't have axes, but they are also turned to their line
        sceneFreeForm(scene, 1);
        scene->shapes[1].rotation = 10.0;
        check(alignmentRotation(scene, item, nullptr, 0, alignmentFrame(scene, item).axes[0] - 9.0, 0.0, 3.0, 0).description, "drawn copies are not aligned with their line");
        sceneSetRectangle(scene, 1, {{0.2, 0.1}, 0.1, 0.05, 10.0});
        scene->shapes[1].form = FORM_RECTANGLE;

        // Each copy in its place, parallel to its line
        const AlignmentFrame before = alignmentFrame(scene, item);
        const AlignedRotation rotation = alignmentRotation(scene, item, nullptr, 0, before.axes[0] - 10.0 + 1.0, 0.0, 3.0, 0);
        sceneRotateCopies(scene, 1, alignmentFrame(scene, item, 0).points[0], rotation.rotation);
        const AlignmentFrame after = alignmentFrame(scene, item);
        check(rotation.description && fabs(sceneGetRectangle(scene, 1).rotation - after.axes[0]) < 1e-9, "the copies are not along their line");
        check(after.axes[0] == before.axes[0] && hypot(after.points[0].x - before.points[0].x, after.points[0].y - before.points[0].y) < 1e-12, "rotating the copies moves the set");
    }

    // Repeaters are the same as separate shapes, also when their copies overlap
    {
        printf("\nrepeaters\n");
        Scene* scenes = memoryArenaPushArray<Scene>(&arena, 3);
        char error[256] = "", path[64];
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        const Vector2 step = {0.31, 0.12}, small_step = {0.05, -0.02};
        for (int i = 0; i < 2; i++) {
            Scene* scene = &scenes[i];
            scene->wave_speed = 1.0;
            sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            for (int copy = 0; copy < (i == 0 ? 1 : 5); copy++) {
                sceneAddEllipse(scene, SHAPE_CONTAINER, 0, {-0.7 + copy * step.x, -0.3 + copy * step.y}, 0.25, 0.2, 20.0);
                // A contour that crosses itself has parts with opposite windings
                sceneBeginShape(scene, SHAPE_OBSTACLE);
                const Vector2 corner = {-0.8 + copy * small_step.x, -0.35 + copy * small_step.y};
                const Vector2 points[4] = {corner, {corner.x + 0.2, corner.y + 0.1}, {corner.x + 0.2, corner.y}, {corner.x, corner.y + 0.1}};
                for (int j = 0; j < 4; j++) sceneAddCurve(scene, 0, curveLine(points[j], points[(j + 1) % 4]));
                sceneAddPulse(scene, {copy * step.x, copy * step.y}, 0.1, 1.0);
            }
        }
        for (int j = 0; j < 2; j++) scenes[0].shapes[j].repeater = {j == 0 ? step : small_step, 5};
        scenes[0].pulses[0].repeater = {step, 5};
        check(sceneValidate(&scenes[0], error, sizeof(error)), "a repeater is not valid");
        const size_t used = arena.used;
        CutCells cells[2];
        for (int i = 0; i < 2; i++) check(cutCellsCompute(&cells[i], &arena, pool, core_count, &scenes[i], 64), "the cut cells could not be computed");
        double max_difference = 0.0, total = 0.0;
        for (int i = 0; i < cells[0].stride * cells[0].stride; i++) {
            max_difference = fmax(max_difference, fabs(cells[0].volume[i] - cells[1].volume[i]));
            total += cells[0].volume[i];
        }
        printf("max difference with separate shapes %.1e\n", max_difference);
        check(max_difference < 1e-9 && total > 100.0, "a repeater is not the same as separate shapes");
        arena.used = used;

        bool is_saved = sceneFileSave(&scenes[0], path, error, sizeof(error)) && sceneFileLoad(&scenes[2], path, &arena, error, sizeof(error));
        remove(path);
        check(is_saved && memcmp(&scenes[0].shapes[1].repeater, &scenes[2].shapes[1].repeater, sizeof(Repeater)) == 0
                  && memcmp(&scenes[0].pulses[0].repeater, &scenes[2].pulses[0].repeater, sizeof(Repeater)) == 0, "a repeater is not read as it was written");

        // Its axes go through the center of the set, that doesn't change with the count
        Scene* scene = &scenes[0];
        scene->shape_count = scene->curve_count = scene->pulse_count = 0;
        sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{0.1, 0.2}, 0.1, 0.05, 70.0});
        for (int count = 1; count <= 7; count++) {
            sceneSetRepeater(scene, {1, 0}, {{0.2 * cos(M_PI / 6.0), 0.2 * sin(M_PI / 6.0)}, count});
            const AlignmentFrame frame = alignmentFrame(scene, {1, 0});
            const Vector2 first = sceneGetRectangle(scene, 0).center;
            check(hypot(frame.points[0].x - 0.1, frame.points[0].y - 0.2) < 1e-12, "the center of a repeater moves");
            check(fabs(hypot(first.x - 0.1, first.y - 0.2) - 0.1 * (count - 1)) < 1e-12, "the copies are not around the center");
            check(frame.axis_count == 2 && fabs(frame.axes[0] - (count == 1 ? 70.0 : 30.0)) < 1e-9 && fabs(frame.axes[1] - frame.axes[0] - 90.0) < 1e-9, "wrong axes of a repeater");
        }
        sceneRotateAndScaleItems(scene, {1, 0}, {0.1, 0.2}, 15.0, 2.0);
        const Repeater repeater = sceneGetRepeater(scene, {1, 0});
        check(fabs(hypot(repeater.step.x, repeater.step.y) - 0.4) < 1e-12 && fabs(alignmentFrame(scene, {1, 0}).axes[0] - 45.0) < 1e-9, "a repeater is not rotated and resized as a whole");
    }

    // Copies between scenes
    {
        printf("\ncopies between scenes\n");
        Scene* scenes = memoryArenaPushArray<Scene>(&arena, 3);
        Scene *from = &scenes[0], *copy = &scenes[1], *to = &scenes[2];
        const char* names[] = {"a", "b", "c", "d"};
        for (int i = 0; i < 4; i++) sceneAddBoundaryCondition(from, {BOUNDARY_DIRICHLET, (double)i, 0.0, 0.0, 0.0, {names[i][0]}});
        sceneAddEllipse(from, SHAPE_OBSTACLE, 0, {0.0, 0.0}, 0.1, 0.1, 0.0);
        sceneAddRectangle(from, SHAPE_CONTAINER, 1, {{0.3, 0.0}, 0.2, 0.1, 0.0});
        sceneAddEllipse(from, SHAPE_OBSTACLE, 2, {-0.5, 0.0}, 0.1, 0.1, 0.0);
        sceneAddPulse(from, {0.1, 0.5}, 0.1, 2.0);
        // In the other scene c exists in another position, and b is periodic
        sceneAddBoundaryCondition(to, {BOUNDARY_NEUMANN, 7.0, 0.0, 0.0, 0.0, "c"});
        sceneAddBoundaryCondition(to, {BOUNDARY_PERIODIC, 0.0, 0.0, 0.0, 0.0, "b"});
        sceneAddEllipse(to, SHAPE_OBSTACLE, 0, {0.0, 0.0}, 0.3, 0.3, 0.0);
        SceneItems pasted;
        sceneCopyItems(copy, from, {6, 1});
        check(copy->shape_count == 2 && copy->pulse_count == 1, "the copy doesn't have what was asked for");
        check(scenePasteItems(to, copy, {0.1, -0.2}, &pasted) && pasted.shapes == 6 && pasted.pulses == 1, "it can't be pasted");
        check(to->boundary_condition_count == 3 && strcmp(to->boundary_conditions[2].name, "b_2") == 0 && to->boundary_conditions[2].offset == 1.0, "wrong new boundaries");
        check(to->curves[to->shapes[1].first_curve].boundary_condition == 2 && to->curves[to->shapes[2].first_curve].boundary_condition == 0, "wrong boundary of a copy");
        Rectangle rectangle = sceneGetRectangle(to, 1);
        check(to->shapes[1].form == FORM_RECTANGLE && to->shapes[1].type == SHAPE_CONTAINER && fabs(rectangle.center.x - 0.4) + fabs(rectangle.center.y + 0.2) < 1e-12, "wrong copy of a shape");
        check(fabs(to->pulses[0].center.x - 0.2) + fabs(to->pulses[0].center.y - 0.3) < 1e-12, "wrong copy of a pulse");
        sceneRemoveItems(to, pasted);
        check(to->shape_count == 1 && to->curve_count == 1 && to->pulse_count == 0, "wrong items removed");
        while (to->pulse_count < MAX_PULSES) sceneAddPulse(to, {0.0, 0.0}, 0.1, 1.0);
        check(!scenePasteItems(to, copy, {0.0, 0.0}, &pasted) && to->shape_count == 1 && to->boundary_condition_count == 3, "it changes a scene without space");
    }

    // Repeaters with several rows
    {
        printf("\npatterns\n");
        arena.used = arena_start;
        // Every copy that is not in the border has the neighbors of its pattern, and none is closer
        const char* const names[4] = {"grid", "triangular", "honeycomb", "kagome"};
        const int expected_neighbors[4] = {4, 6, 3, 4};
        for (int pattern = 0; pattern < 4; pattern++) {
            Repeater repeater = {{0.3, 0.1}, 14};
            repeater.pattern = pattern;
            repeater.row_count = 13;
            repeater.row_step = repeaterRegularRowStep(&repeater);
            const double distance = hypot(0.3, 0.1);
            bool is_right = true;
            for (int i = 0; i < repeaterPlaceCount(&repeater); i++) {
                Vector2 a, b;
                if (!repeaterOffset(&repeater, i, &a)) continue;
                int neighbor_count = 0;
                for (int j = 0; j < repeaterPlaceCount(&repeater); j++) {
                    if (j == i || !repeaterOffset(&repeater, j, &b)) continue;
                    neighbor_count += fabs(hypot(b.x - a.x, b.y - a.y) - distance) < 1e-9;
                    is_right = is_right && hypot(b.x - a.x, b.y - a.y) > distance - 1e-9;
                }
                const int column = i % 14, row = i / 14;
                if (column > 0 && column < 13 && row > 0 && row < 12) is_right = is_right && neighbor_count == expected_neighbors[pattern];
            }
            printf("%-36s %d neighbors, %d copies in %d places %s\n", names[pattern], expected_neighbors[pattern], repeaterCopyCount(&repeater), repeaterPlaceCount(&repeater), is_right ? "ok" : "WRONG");
            check(is_right, "wrong neighbors in a pattern");
            Vector2 offset;
            check(repeaterOffset(&repeater, 0, &offset) && offset.x == 0.0 && offset.y == 0.0, "the first copy is not in its place");
        }

        Scene* scenes = memoryArenaPushArray<Scene>(&arena, 3);
        for (int i = 0; i < 2; i++) emptyScene(&scenes[i], {BOUNDARY_NEUMANN});
        Repeater repeater = {{0.31, 0.07}, 5, {}, 4, PATTERN_HONEYCOMB, 0.4, 7};
        repeater.row_step = repeaterRegularRowStep(&repeater);
        // The same in a scene with a shape for each copy. They overlap, and lenses are in the same order
        for (int type = 0; type < 2; type++) {
            const ShapeType shape_type = type == 0 ? SHAPE_LENS : SHAPE_OBSTACLE;
            const Vector2 center = {-0.7 + 0.1 * type, -0.6};
            for (int copy = 0; copy < repeaterPlaceCount(&repeater); copy++) {
                Vector2 offset;
                if (!repeaterOffset(&repeater, copy, &offset)) continue;
                sceneAddEllipse(&scenes[1], shape_type, 0, {center.x + offset.x, center.y + offset.y}, type == 0 ? 0.25 : 0.04, 0.05, 30.0);
                if (type == 0) scenes[1].shapes[scenes[1].shape_count - 1].slope_ratio = 2.0;
            }
            sceneAddEllipse(&scenes[0], shape_type, 0, center, type == 0 ? 0.25 : 0.04, 0.05, 30.0);
            if (type == 0) scenes[0].shapes[0].slope_ratio = 2.0;
            scenes[0].shapes[type].repeater = repeater;
        }
        sceneAddPulse(&scenes[0], {0.0, 0.1}, 0.05, 1.0);
        scenes[0].pulses[0].repeater = repeater;
        CutCells cells[2];
        double max_difference = 0.0, solid = 0.0;
        for (int i = 0; i < 2; i++) check(sceneValidate(&scenes[i], error, sizeof(error)) && cutCellsCompute(&cells[i], &arena, pool, core_count, &scenes[i], 96), "the cut cells could not be computed");
        for (int i = 0; i < cells[0].stride * cells[0].stride; i++) {
            max_difference = fmax(max_difference, fabs(cells[0].volume[i] - cells[1].volume[i]) + fabs(cells[0].mass[i] - cells[1].mass[i]) + fabs(cells[0].stiffness[i] - cells[1].stiffness[i]));
            solid += cells[1].volume[i];
        }
        printf("max difference with separate shapes %.1e\n", max_difference);
        check(max_difference < 1e-9 && solid < 96.0 * 96.0 - 50.0, "a pattern is not the same as separate shapes");

        char path[64];
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        const bool is_saved = sceneFileSave(&scenes[0], path, error, sizeof(error)) && sceneFileLoad(&scenes[2], path, &scratch, error, sizeof(error));
        remove(path);
        check(is_saved && memcmp(&scenes[0].shapes[0].repeater, &scenes[2].shapes[0].repeater, sizeof(Repeater)) == 0
                  && memcmp(&scenes[0].pulses[0].repeater, &scenes[2].pulses[0].repeater, sizeof(Repeater)) == 0, "a pattern is not read as it was written");

        // More columns and rows don't change the random places, and other seed does
        Repeater bigger = repeater, shuffled = repeater;
        bigger.count = 9;
        bigger.row_count = 8;
        shuffled.seed++;
        double max_move = 0.0, max_distance = 0.0, max_shuffle = 0.0;
        for (int i = 0; i < repeaterPlaceCount(&repeater); i++) {
            Vector2 a, b, c, exact;
            repeaterOffset(&repeater, i, &a);
            repeaterOffset(&bigger, i / 5 * 9 + i % 5, &b);
            repeaterOffset(&shuffled, i, &c);
            repeaterOffset(&repeater, i, &exact, true);
            max_move = fmax(max_move, hypot(a.x - b.x, a.y - b.y));
            max_shuffle = fmax(max_shuffle, hypot(a.x - c.x, a.y - c.y));
            max_distance = fmax(max_distance, hypot(a.x - exact.x, a.y - exact.y) / hypot(0.31, 0.07));
        }
        printf("random distances up to %.3f of 0.4\n", max_distance);
        check(max_move < 1e-12 && max_shuffle > 0.05 && max_distance <= 0.4 && max_distance > 0.25, "wrong random places");

        // Turning, resizing and changing the numbers keep the center and the pattern
        const SceneItems item = {1, 0};
        const Vector2 center = alignmentFrame(&scenes[0], item).points[0];
        sceneRotateAndScaleItems(&scenes[0], item, center, 25.0, 0.5);
        Repeater turned = sceneGetRepeater(&scenes[0], item);
        const Vector2 regular = repeaterRegularRowStep(&turned);
        check(hypot(turned.row_step.x - regular.x, turned.row_step.y - regular.y) < 1e-12 && fabs(hypot(turned.step.x, turned.step.y) - 0.5 * hypot(0.31, 0.07)) < 1e-12, "a pattern is not rotated and resized");
        turned.count = 7;
        turned.row_count = 3;
        repeaterSetStep(&turned, {0.1, 0.1});
        sceneSetRepeater(&scenes[0], item, turned);
        const Vector2 after = alignmentFrame(&scenes[0], item).points[0], regular_after = repeaterRegularRowStep(&turned);
        check(hypot(after.x - center.x, after.y - center.y) < 1e-12 && hypot(turned.row_step.x - regular_after.x, turned.row_step.y - regular_after.y) < 1e-12, "the center of a pattern moves");
        sceneSetRepeater(&scenes[0], item, {{0.0, 0.0}, 1});
        check(hypot(alignmentFrame(&scenes[0], item).points[0].x - center.x, alignmentFrame(&scenes[0], item).points[0].y - center.y) < 1e-12, "the last copy is not in the center");

        // As many as possible
        arena.used = arena_start;
        for (int type = 0; type < 2; type++) {
            arena.used = arena_start;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            sceneAddCircle(scene, type == 0 ? SHAPE_OBSTACLE : SHAPE_LENS, 0, {-0.98, -0.98}, 0.015);
            scene->shapes[0].repeater = {{0.04, 0.0}, 50, {0.0, 0.04}, 50, PATTERN_GRID, 0.5, 1};
            sceneAddPulse(scene, {-0.98, -0.98}, 0.02, 1.0);
            scene->pulses[0].repeater = scene->shapes[0].repeater;
            const bool is_simulated = simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, max_cells, MAX_THREADS, error, sizeof(error));
            printf("%d copies %s\n", repeaterCopyCount(&scene->shapes[0].repeater), is_simulated ? "ok" : error);
            check(is_simulated, "too many copies");
        }
        scene->shapes[0].repeater.row_count = 51;
        check(!sceneValidate(scene, error, sizeof(error)), "more copies than possible are accepted");
    }

    // While they are disabled, scenes with shapes that move explain it and the other ones work, also with charges
    {
        for (int test = 0; test < 3; test++) {
            arena.used = arena_start;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{0.3, 0.0}, 0.2, 0.2, 0.0});
            scene->pulses[scene->pulse_count] = {};
            Pulse* charge = &scene->pulses[scene->pulse_count++];
            charge->is_charge = true;
            charge->center = {-0.5, 0.0};
            charge->radius = 0.1;
            charge->height = 1.0;
            charge->repeater.count = 1;
            charge->motion.velocity.x = 0.3;
            if (test == 1) scene->shapes[0].motion.velocity.x = 0.1;
            if (test == 2) scene->shapes[0].motion.free_density = 10.0;
            const bool is_valid = simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 32, MAX_THREADS, error, sizeof(error));
            check(is_valid == (test == 0 || MOVING_SHAPES_ENABLED), "scenes with shapes that move are not the only ones that are disabled");
            check(is_valid || strstr(error, "disabled") != nullptr, "a disabled scene does not explain it");
        }
    }

    // Moving shapes. The exact solutions are a pulse reflected in a mirror that moves, and a mode of a round cavity
    // that moves too: in its own frame it is still, and there it is narrower because of the Lorentz contraction
    if (MOVING_SHAPES_ENABLED) {
        printf("\nmoving shapes\n");
        const double mirror_start = 0.2, radius = 0.35, cavity_start = -0.25;
        for (int test = 0; test < 8; test++) {
            const bool is_mirror = test < 4, is_neumann = test % 2 == 0;
            const double velocity = test % 4 < 2 ? 0.2 : is_mirror ? -0.2 : 0.45, end_time = is_mirror ? 1.0 : 1.4;
            const double root = is_neumann ? 1.8411837813406593 : 2.404825557695773; // of the derivative of J1, and of J0
            const double contraction = sqrt(1.0 - velocity * velocity);
            // The reflected pulse has the same height, and the Doppler effect makes it longer or shorter
            auto evaluate = [&](double x, double y, double time) {
                if (is_mirror) {
                    const double contact_time = (x + time - mirror_start) / (1.0 + velocity), start = mirror_start - (1.0 - velocity) * contact_time;
                    const double incident = (x - time + 0.35) / 0.2, reflected = (start + 0.35) / 0.2;
                    return exp(-incident * incident) + (is_neumann ? 1.0 : -1.0) * exp(-reflected * reflected);
                }
                const double own_x = (x - cavity_start - velocity * time) / contraction, own_time = (time - velocity * (x - cavity_start)) / contraction;
                const double distance = hypot(own_x, y), wave_number = root / radius;
                const double shape = !is_neumann ? j0(wave_number * distance) : distance > 0.0 ? jn(1, wave_number * distance) * own_x / distance : 0.0;
                return shape * cos(wave_number * own_time + 0.4);
            };
            double errors[2];
            for (int i = 0; i < 2; i++) {
                const int n = 64 << i;
                arena.used = arena_start;
                scratch.used = 0;
                emptyScene(scene, {is_neumann ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET});
                if (is_mirror) {
                    const int periodic = sceneAddBoundaryCondition(scene, {BOUNDARY_PERIODIC, 0.0, 0.0, 0.0, 0.0, "periodic"}), absorbing = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING, 0.0, 0.0, 0.0, 0.0, "absorbing"});
                    scene->edge_conditions[EDGE_LEFT] = scene->edge_conditions[EDGE_RIGHT] = absorbing;
                    scene->edge_conditions[EDGE_BOTTOM] = scene->edge_conditions[EDGE_TOP] = periodic;
                    sceneAddRectangle(scene, SHAPE_OBSTACLE, 0, {{mirror_start + 1.5, 0.0}, 3.0, 3.0, 0.0});
                } else {
                    sceneAddEllipse(scene, SHAPE_CONTAINER, 0, {cavity_start, 0.0}, radius * contraction, radius, 0.0);
                }
                scene->shapes[0].motion.velocity.x = velocity;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const int step_count = (int)ceil(end_time / simulation->time_step);
                double square_sum = 0.0;
                int count = 0;
                for (int pass = 0; pass < 2; pass++) {
                    for (int row = 0; row < n; row++) {
                        for (int column = 0; column < n; column++) {
                            const int cell = simulationCell(simulation, column, row);
                            if (!simulation->has_fluid[cell]) continue;
                            const double x = -1.0 + (column + 0.5) * simulation->cell_size, y = -1.0 + (row + 0.5) * simulation->cell_size, epsilon = 1e-4;
                            if (pass == 0) {
                                simulation->fields.displacement[cell] = evaluate(x, y, 0.0);
                                simulation->fields.velocity[cell] = (evaluate(x, y, epsilon) - evaluate(x, y, -epsilon)) / (2.0 * epsilon);
                            } else if (!simulation->center_is_solid[cell]) {
                                const double difference = simulation->fields.displacement[cell] - evaluate(x, y, end_time);
                                square_sum += difference * difference;
                                count++;
                            }
                        }
                    }
                    if (pass == 0) simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                }
                errors[i] = sqrt(square_sum / count);
            }
            const double order = log2(errors[0] / errors[1]);
            printf("%s %-9s at %5.2f: rms error %.2e with 64 cells, %.2e with 128, order %.2f\n", is_mirror ? "mirror" : "cavity", is_neumann ? "Neumann" : "Dirichlet", velocity, errors[0], errors[1], order);
            // Moving Neumann boundaries have a small error of first order too
            check(errors[1] < 0.01 && (order > 1.6 || errors[1] < 2e-3), "a moving boundary does not reflect waves as it should");
        }

        // A pulse that enters a lens that moves. The heights are the same as if it was still, and the lengths are not. Slow lenses drag
        // the waves: their speed inside is the relativistic sum of both
        for (int test = 0; test < 6; test++) {
            const double velocity = test % 2 == 0 ? 0.2 : -0.2, end_time = 1.0, lens_start = 0.2;
            const double lens_speed = test == 4 || test == 5 ? 1.8 : 1.0 / 1.5, slope_ratio = test == 2 || test == 3 ? 2.25 : 1.0;
            const double impedance = 1.0 / (slope_ratio * lens_speed), inner_speed = lens_speed < 1.0 ? (lens_speed + velocity) / (1.0 + lens_speed * velocity) : lens_speed;
            auto evaluate = [&](double x, double time) {
                auto pulse = [](double position) { return exp(-(position + 0.35) * (position + 0.35) / 0.04); };
                if (x < lens_start + velocity * time) {
                    const double contact_time = (x + time - lens_start) / (1.0 + velocity);
                    return pulse(x - time) + (1.0 - impedance) / (1.0 + impedance) * pulse(lens_start - (1.0 - velocity) * contact_time);
                }
                const double contact_time = (x - inner_speed * time - lens_start) / (velocity - inner_speed);
                return 2.0 / (1.0 + impedance) * pulse(lens_start - (1.0 - velocity) * contact_time);
            };
            double errors[3], wave_errors[3];
            for (int i = 0; i < 3; i++) {
                const int n = 64 << i;
                arena.used = arena_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_ABSORBING});
                const int periodic = sceneAddBoundaryCondition(scene, {BOUNDARY_PERIODIC, 0.0, 0.0, 0.0, 0.0, "periodic"});
                scene->edge_conditions[EDGE_BOTTOM] = scene->edge_conditions[EDGE_TOP] = periodic;
                sceneAddRectangle(scene, SHAPE_LENS, 0, {{lens_start + 1.5, 0.0}, 3.0, 3.0, 0.0});
                scene->shapes[0].wave_speed = lens_speed;
                scene->shapes[0].slope_ratio = slope_ratio;
                scene->shapes[0].motion.velocity.x = velocity;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const int step_count = (int)ceil(end_time / simulation->time_step);
                double square_sum = 0.0, wave_square_sum = 0.0;
                for (int pass = 0; pass < 2; pass++) {
                    for (int row = 0; row < n; row++) {
                        for (int column = 0; column < n; column++) {
                            const int cell = simulationCell(simulation, column, row);
                            const double x = -1.0 + (column + 0.5) * simulation->cell_size, epsilon = 1e-4;
                            if (pass == 0) {
                                simulation->fields.displacement[cell] = evaluate(x, 0.0);
                                simulation->fields.velocity[cell] = (evaluate(x, epsilon) - evaluate(x, -epsilon)) / (2.0 * epsilon);
                            } else {
                                const double difference = simulation->fields.displacement[cell] - evaluate(x, end_time);
                                square_sum += difference * difference;
                                // The velocity is the wave, and it jumps in the surface of the lens
                                if (fabs(x - lens_start - velocity * end_time) < LENS_SURFACE_CELLS * simulation->cell_size) continue;
                                const double wave_difference = simulation->fields.velocity[cell] - (evaluate(x, end_time + epsilon) - evaluate(x, end_time - epsilon)) / (2.0 * epsilon);
                                wave_square_sum += wave_difference * wave_difference;
                            }
                        }
                    }
                    if (pass == 0) simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                }
                errors[i] = sqrt(square_sum) / n;
                wave_errors[i] = sqrt(wave_square_sum) / n;
            }
            const double order = log2(errors[0] / errors[1]);
            printf("lens of speed %.2f and slope ratio %.2f at %5.2f: rms error %.2e with 64 cells, %.2e with 128, order %.2f. Of the velocity %.2e, %.2e, %.2e with 256\n", lens_speed, slope_ratio, velocity, errors[0], errors[1], order, wave_errors[0], wave_errors[1], wave_errors[2]);
            check(errors[1] < 0.01 && (order > 1.6 || errors[1] < 2e-3), "waves don't enter a moving lens as they should");
            // With a sharp surface the ripples would be 0.08 with any number of cells
            check(wave_errors[2] < 0.03 && wave_errors[2] < 0.35 * wave_errors[1], "a moving lens makes ripples");
        }

        // The same in other direction, where the edges have not arrived yet
        for (int test = 0; test < 2; test++) {
            const double velocity = test == 0 ? 0.25 : -0.25, side_velocity = 0.15, end_time = 0.5, slope_ratio = test == 0 ? 1.0 : 1.7, index = 1.5, x_part = 0.8, y_part = 0.6;
            // Being V the velocity across the surface, w the frequency and q the wave number inside: s (w^2 - q^2) + k (w - V q)^2 = 0
            const double stiffness = 1.0 / slope_ratio, drag = stiffness * (index * index - 1.0) / (1.0 - velocity * velocity - side_velocity * side_velocity);
            const double a = stiffness + drag, b = -2.0 * drag * velocity, c = drag * velocity * velocity - stiffness;
            const double inner_speed = (-b + sqrt(b * b - 4.0 * a * c)) / (2.0 * a);
            // In the surface u and its flux are continuous: the flux of a wave f(x - speed t), in units of f', less the momentum that the surface goes through
            const double inner_flux = stiffness + drag * velocity * (inner_speed - velocity) - velocity * (stiffness * inner_speed + drag * (inner_speed - velocity));
            const double inner_factor = 1.0 / (inner_speed - velocity), incident_factor = 1.0 / (1.0 - velocity), reflected_factor = 1.0 / (1.0 + velocity);
            const double inner_ratio = inner_flux * inner_factor, outer_ratio = (1.0 - velocity) * incident_factor, reflected_ratio = (1.0 + velocity) * reflected_factor;
            const double transmitted = (outer_ratio + reflected_ratio) / (inner_ratio + reflected_ratio), reflected = transmitted - 1.0;
            auto evaluate = [&](double x, double time) {
                auto pulse = [](double position) { return exp(-(position + 0.2) * (position + 0.2) / 0.0064); };
                if (x < velocity * time) return pulse(x - time) + reflected * pulse(-(1.0 - velocity) * (x + time) / (1.0 + velocity));
                return transmitted * pulse((1.0 - velocity) * (x - inner_speed * time) / (inner_speed - velocity));
            };
            double errors[2];
            for (int i = 0; i < 2; i++) {
                const int n = 128 << i;
                arena.used = arena_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_ABSORBING});
                sceneAddRectangle(scene, SHAPE_LENS, 0, {{2.0 * x_part, 2.0 * y_part}, 4.0, 6.0, atan2(y_part, x_part) * 180.0 / M_PI});
                scene->shapes[0].wave_speed = 1.0 / index;
                scene->shapes[0].slope_ratio = slope_ratio;
                scene->shapes[0].motion.velocity = {velocity * x_part - side_velocity * y_part, velocity * y_part + side_velocity * x_part};
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const int step_count = (int)ceil(end_time / simulation->time_step);
                double square_sum = 0.0;
                int count = 0;
                for (int pass = 0; pass < 2; pass++) {
                    for (int cell_index = 0; cell_index < n * n; cell_index++) {
                        const int cell = simulationCell(simulation, cell_index % n, cell_index / n);
                        const double x = -1.0 + (cell_index % n + 0.5) * simulation->cell_size, y = -1.0 + (cell_index / n + 0.5) * simulation->cell_size, across = x * x_part + y * y_part, epsilon = 1e-4;
                        if (pass == 0) {
                            simulation->fields.displacement[cell] = evaluate(across, 0.0);
                            simulation->fields.velocity[cell] = (evaluate(across, epsilon) - evaluate(across, -epsilon)) / (2.0 * epsilon);
                        } else if (hypot(x, y) < 0.45) {
                            const double difference = simulation->fields.displacement[cell] - evaluate(across, end_time);
                            square_sum += difference * difference;
                            count++;
                        }
                    }
                    if (pass == 0) simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                }
                errors[i] = sqrt(square_sum / count);
            }
            const double order = log2(errors[0] / errors[1]);
            printf("lens that moves at an angle, %5.2f across: rms error %.2e with 128 cells, %.2e with 256, order %.2f\n", velocity, errors[0], errors[1], order);
            check(errors[1] < 0.01 && (order > 1.6 || errors[1] < 2e-3), "a moving lens does not drag waves the same in all directions");
        }

        // Everything that can move, around a lens and through the edges
        auto createScene = [&](BoundaryType wall, BoundaryType edge, double speed) {
            emptyScene(scene, {edge});
            const int condition = sceneAddBoundaryCondition(scene, {wall, 0.0, 0.0, 0.0, 0.0, "moving"});
            sceneAddRectangle(scene, SHAPE_OBSTACLE, condition, {{0.1, 0.0}, 0.08, 1.1, 10.0});
            scene->shapes[0].motion = {{0.1 * speed, 0.0}, 0.0, 86.0 * speed, {0.05, 0.0}};
            sceneAddCircle(scene, SHAPE_OBSTACLE, condition, {-0.5, 0.4}, 0.2);
            scene->shapes[1].motion = {{0.9 * speed, 0.4 * speed}, 2.0 * speed, 0.0, {}};
            sceneAddCircle(scene, SHAPE_OBSTACLE, condition, {-0.2, -0.5}, 0.15);
            sceneAddCircle(scene, SHAPE_OBSTACLE, condition, {0.7, 0.7}, 0.15);
            scene->shapes[3].motion.velocity = {0.8 * speed, 0.3 * speed};
        };
        // Under and over the others
        auto addMovingLenses = [&](double speed) {
            sceneAddCircle(scene, SHAPE_LENS, 1, {0.3, -0.3}, 0.35);
            scene->shapes[scene->shape_count - 1].motion = {{-0.8 * speed, 0.5 * speed}, 1.5 * speed, 0.0, {}};
            sceneAddRectangle(scene, SHAPE_LENS, 1, {{-0.4, 0.1}, 0.3, 0.7, 20.0});
            scene->shapes[scene->shape_count - 1].motion = {{0.2 * speed, 0.0}, 0.0, 70.0 * speed, {}};
            for (int i = 1; i <= 2; i++) scene->shapes[scene->shape_count - i].wave_speed = i == 1 ? 0.8 : 1.3;
            scene->shapes[scene->shape_count - 1].slope_ratio = 1.6;
        };

        // Without waves they make no sound. A Neumann boundary doesn't notice a constant either
        for (int test = 0; test < 3; test++) {
            createScene(BOUNDARY_NEUMANN, test == 0 ? BOUNDARY_PERIODIC : BOUNDARY_NEUMANN, test == 2 ? 0.35 : 0.45);
            if (test == 2) addMovingLenses(0.35);
            arena.used = arena_start;
            scratch.used = 0;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 96, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) simulation->fields.displacement[cell] = simulation->has_fluid[cell];
            simulationAdvance(simulation, pool, core_count, simulation->time_step, 400, INFINITY);
            double max_error = 0.0;
            for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
                if (simulation->has_fluid[cell]) max_error = fmax(max_error, fabs(simulation->fields.displacement[cell] - 1.0));
            }
            printf("in a still medium, waves of %.1e\n", max_error);
            check(max_error < (USES_DOUBLE ? 1e-11 : 2e-4), "moving shapes make waves where there were not any");
        }

        // What is computed only near them is the same as computing everything again where they are now
        for (int test = 0; test < 4; test++) {
            createScene(test == 0 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, test >= 2 ? BOUNDARY_PERIODIC : BOUNDARY_NEUMANN, 0.3);
            if (test == 2) sceneAddCircle(scene, SHAPE_LENS, 1, {0.1, 0.1}, 0.4);
            if (test == 2) scene->shapes[4].wave_speed = 0.8;
            if (test == 3) addMovingLenses(0.3);
            arena.used = arena_start;
            scratch.used = 0;
            const int n = 92; // the last tiles are not complete
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const size_t simulation_end = arena.used, scratch_end = scratch.used;
            Simulation* rebuilt = memoryArenaPushArray<Simulation>(&arena, 1);
            double max_difference = 0.0;
            for (int moment = 0; moment < 6; moment++) {
                simulationAdvance(simulation, pool, core_count, simulation->time_step, 40, INFINITY);
                arena.used = simulation_end + sizeof(Simulation) + 64;
                scratch.used = scratch_end;
                if (!simulationInitialize(rebuilt, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                // Its next movement goes to the same place, and as if everything was near the shapes
                const MovingGeometry* moving = rebuilt->preparation->cells->moving;
                for (uint8_t* tiles : moving->near_tiles) memset(tiles, 1, (size_t)moving->tiles_per_side * moving->tiles_per_side);
                rebuilt->time = simulation->wall_time - 0.5 * rebuilt->preparation->steps_per_movement * simulation->time_step;
                simulationAdvance(rebuilt, pool, core_count, simulation->time_step, 1, INFINITY);
                bool has_same_cells = memcmp(rebuilt->has_fluid, simulation->has_fluid, (size_t)simulation->stride * (simulation->rows + 2)) == 0;
                for (int row = 1; row <= simulation->rows; row++) {
                    const int count = simulation->row_end_irregular[row] - simulation->row_first_irregular[row];
                    has_same_cells = has_same_cells && count == rebuilt->row_end_irregular[row] - rebuilt->row_first_irregular[row] && simulation->row_end_run[row] - simulation->row_first_run[row] == rebuilt->row_end_run[row] - rebuilt->row_first_run[row];
                    for (int i = 0; i < count && has_same_cells; i++) {
                        const IrregularCell *a = &simulation->irregular_cells[simulation->row_first_irregular[row] + i], *b = &rebuilt->irregular_cells[rebuilt->row_first_irregular[row] + i];
                        has_same_cells = a->cell == b->cell;
                        for (int j = 0; j < 4; j++) max_difference = fmax(max_difference, fabs(a->neighbor_coefficients[j] - b->neighbor_coefficients[j]) / simulation->regular_coefficient);
                        max_difference = fmax(max_difference, fabs(a->diagonal - b->diagonal) / simulation->regular_coefficient);
                        max_difference = fmax(max_difference, fabs(a->damping - b->damping) * simulation->cell_size);
                    }
                }
                check(has_same_cells, "what has not been computed again after moving a shape has changed");
            }
            printf("after moving, equations with a difference of %.1e\n", max_difference);
            check(max_difference < 1e-5, "the equations after moving a shape are not the ones of its place");
        }

        // It doesn't depend on the threads, nor on how many steps are asked for each time. And it does not explode
        for (int test = 0; test < 11; test++) {
            const BoundaryType wall = test % 3 == 0 ? BOUNDARY_NEUMANN : test % 3 == 1 ? BOUNDARY_DIRICHLET : BOUNDARY_ABSORBING;
            createScene(wall, test < 3 || test == 6 ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING, test < 3 ? 0.45 : test < 6 ? 0.12 : 0.35);
            if (test >= 6) addMovingLenses(0.35);
            // The waves push all of them, that also go through each other and out of the domain
            for (int i = 0; i < scene->shape_count && test >= 8; i++) {
                Motion* motion = &scene->shapes[i].motion;
                *motion = {{0.5 * motion->velocity.x, 0.5 * motion->velocity.y}, 0.0, 0.0, {}, 20.0};
            }
            sceneAddPulse(scene, {-0.6, -0.7}, 0.1, 1.0);
            const int thread_counts[] = {1, 3, 8, 16}, call_steps[] = {1, 7, 2, 50}, n = 96;
            uint64_t expected = 0;
            double max_height = 0.0;
            for (int i = 0; i < 4; i++) {
                arena.used = arena_start;
                scratch.used = 0;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, thread_counts[i], scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                simulation->uses_avx2 = simulation->uses_avx2 && i > 0;
                simulation->steps_per_pass = 1 + i % 2;
                const int total_steps = 400;
                for (int step = 0; step < total_steps;) step += simulationAdvance(simulation, pool, thread_counts[i], simulation->time_step, call_steps[i] < total_steps - step ? call_steps[i] : total_steps - step, INFINITY);
                uint64_t hash = 14695981039346656037u;
                for (int row = 0; row < n; row++) {
                    for (int column = 0; column < n; column++) {
                        const int cell = simulationCell(simulation, column, row);
                        const Real values[2] = {simulation->fields.displacement[cell], simulation->fields.velocity[cell]};
                        for (Real value : values) {
                            uint64_t bits = 0;
                            memcpy(&bits, &value, sizeof(value));
                            hash = (hash ^ bits) * 1099511628211u;
                        }
                        if (simulation->has_fluid[cell]) max_height = fmax(max_height, fabs(simulation->fields.displacement[cell]));
                    }
                }
                if (i == 0) expected = hash;
                check(hash == expected, "with moving shapes the result depends on the threads or the calls");
            }
            printf("%s%s, maximum %.2f after 400 steps\n", test >= 8 ? "pushed by the waves, " : test >= 6 ? "with moving lenses, " : "", test % 3 == 0 ? "Neumann" : test % 3 == 1 ? "Dirichlet" : "absorbing", max_height);
            check(max_height < 1.0, "moving shapes make the waves grow");
        }

        // Through absorbing edges, that repeat the last cells in their layers, while a beam reaches them
        for (int test = 0; test < 4; test++) {
            emptyScene(scene, {BOUNDARY_ABSORBING});
            const int condition = sceneAddBoundaryCondition(scene, {test != 1 ? BOUNDARY_NEUMANN : BOUNDARY_ABSORBING, 0.0, 0.0, 0.0, 0.0, "moving"});
            const double speed = 0.3;
            sceneAddCircle(scene, SHAPE_OBSTACLE, condition, {0.8, 0.1}, 0.2);
            scene->shapes[0].motion = {{speed, 0.1 * speed}, speed / 0.35, 0.0, {}};
            sceneAddRectangle(scene, SHAPE_OBSTACLE, condition, {{-0.85, -0.85}, 0.3, 0.2, 30.0});
            scene->shapes[1].motion = {{-0.6 * speed, -0.6 * speed}, speed / 0.2, 0.0, {}};
            sceneAddRectangle(scene, SHAPE_OBSTACLE, condition, {{0.0, -0.7}, 0.05, 0.9, 0.0});
            scene->shapes[2].motion = {{0.8 * speed, 0.0}, speed / 0.5, 0.0, {}};
            for (int i = 0; i < 3 && test >= 2; i++) {
                sceneSetShapeType(scene, i, SHAPE_LENS);
                scene->shapes[i].wave_speed = i == 1 ? 1.5 : 0.65;
                scene->shapes[i].slope_ratio = test == 3 ? 1.7 : 1.0;
            }
            sceneAddPulse(scene, {-0.3, 0.3}, 0.25, 1.0);
            scene->pulses[0].angular_frequency = 15.0;
            scene->pulses[0].direction = 200.0;
            arena.used = arena_start;
            scratch.used = 0;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 96, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double max_height = 0.0;
            for (int i = 0; i < 40; i++) {
                simulationAdvance(simulation, pool, core_count, simulation->time_step, 100, INFINITY);
                for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
                    if (simulation->has_fluid[cell]) max_height = fmax(max_height, fabs(simulation->fields.displacement[cell]));
                }
            }
            printf("%s through absorbing edges, maximum %.2f after 4000 steps\n", test < 2 ? "obstacles" : "lenses", max_height);
            check(max_height < 2.0, "shapes that move through absorbing edges make the waves grow");
        }

        // Shapes that are dragged. The scene is still until then, and at the end it is the one with them in the new place
        for (int test = 0; test < 4; test++) {
            const Vector2 shifts[2] = {{0.45, -0.2}, {-0.3, 0.25}};
            const int thread_counts[] = {1, 3, 8}, call_steps[] = {1, 7, 50}, n = 92;
            uint64_t expected = 0;
            double kept_error = 0.0, max_height = 0.0, geometry_error = 0.0;
            // The mass of cells next to a Dirichlet boundary does not matter, and depends a lot on the distance to it
            int changed_count = 0; // almost empty cells, moving curves have a bit less precision
            for (int i = 0; i < 3; i++) {
                createScene(test == 1 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, test < 2 ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING, 0.0);
                addMovingLenses(test == 3 ? 0.1 : 0.0);
                sceneAddPulse(scene, {-0.6, -0.7}, 0.1, 1.0);
                scene->pulses[0].angular_frequency = test == 2 ? 15.0 : 0.0;
                arena.used = arena_start;
                scratch.used = 0;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, thread_counts[i], scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const double time_step = 0.25 * simulation->cell_size;
                for (int step = 0; step < 120;) step += simulationAdvance(simulation, pool, thread_counts[i], time_step, call_steps[i] < 120 - step ? call_steps[i] : 120 - step, INFINITY);
                const size_t value_count = (size_t)simulation->stride * (simulation->rows + 2), copy_start = arena.used;
                // At the end of the arena, that is used again
                Real* previous = (Real*)(arena.base + arena.capacity - (value_count + 8) * sizeof(Real));
                previous = (Real*)((uintptr_t)previous & ~(uintptr_t)63);
                check((uint8_t*)previous > arena.base + copy_start, "there is no space for the test");
                memcpy(previous, simulation->fields.displacement, value_count * sizeof(Real));
                if (!simulationMakeMovable(simulation, &arena, arena_start, &scratch, 0, pool, thread_counts[i], scene, 0b100010, error, sizeof(error))) fatalError("%s", error);
                for (size_t cell = 0; cell < value_count; cell++) if (simulation->has_fluid[cell]) kept_error = fmax(kept_error, fabs(simulation->fields.displacement[cell] - previous[cell]));
                check(simulationIsMovable(simulation, 1) && simulationIsMovable(simulation, 5) && (test == 3 || !simulationIsMovable(simulation, 2)), "the shapes that were asked for can't be moved");
                // One of them changes its mind, and the other starts later
                const int total_steps = 700;
                for (int step = 0; step < total_steps;) {
                    simulationDragShape(simulation, 1, step < 150 ? Vector2{-0.4, -0.3} : shifts[0]);
                    if (step >= 100) simulationDragShape(simulation, 5, shifts[1]);
                    const int next_stop = step < 100 ? 100 : step < 150 ? 150 : total_steps;
                    step += simulationAdvance(simulation, pool, thread_counts[i], time_step, call_steps[i] < next_stop - step ? call_steps[i] : next_stop - step, INFINITY);
                }
                uint64_t hash = 14695981039346656037u;
                for (size_t cell = 0; cell < value_count; cell++) {
                    uint64_t bits = 0;
                    memcpy(&bits, &simulation->fields.displacement[cell], sizeof(Real));
                    hash = (hash ^ bits) * 1099511628211u;
                    max_height = fmax(max_height, fabs(simulation->fields.displacement[cell]));
                }
                if (i == 0) expected = hash;
                check(hash == expected, "what happens after dragging depends on the threads or the calls");
                if (test == 3) continue; // the others go on moving
                Vector2 shift, target;
                simulationShapeShifts(simulation, 1, &shift, &target);
                check(shift.x == shifts[0].x && shift.y == shifts[0].y && simulation->preparation->is_resting, "a shape has not arrived where it was dragged");
                sceneTranslateItems(scene, {0b10, 0}, shifts[0]);
                sceneTranslateItems(scene, {0b100000, 0}, shifts[1]);
                const size_t simulation_end = arena.used;
                Simulation* moved = memoryArenaPushArray<Simulation>(&arena, 1);
                if (!simulationInitialize(moved, &arena, &scratch, pool, thread_counts[i], scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                for (size_t cell = 0; cell < value_count; cell++) {
                    if (test != 1 && moved->has_fluid[cell] && simulation->has_fluid[cell]) geometry_error = fmax(geometry_error, fabs(moved->mass[cell] - simulation->mass[cell]));
                    changed_count += moved->has_fluid[cell] != simulation->has_fluid[cell];
                }
                arena.used = simulation_end;
            }
            printf("dragged %s: waves kept to %.1e, masses to %.1e, maximum %.2f\n", test == 0 ? "through periodic edges" : test == 1 ? "with Dirichlet" : test == 2 ? "with a beam and absorbing edges" : "while others move", kept_error, geometry_error, max_height);
            check(kept_error < 0.01 && geometry_error < 0.02 && changed_count <= 6 && max_height < 2.0, "dragging a shape does not work");
        }

        // Shapes that the waves push. A pulse hits a free slab, and nothing of its energy or its momentum is lost
        for (int test = 0; test < 6; test++) {
            const bool is_lens = test >= 3;
            const double width = 0.15, first_speed = test == 2 ? -0.1 : 0.0, thickness = 0.2, slab_density = is_lens ? 250.0 : 570.0;
            double final_speeds[2], energy_errors[2], momentum_errors[2];
            for (int i = 0; i < 2; i++) {
                const int n = 128 << i;
                arena.used = arena_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                const int condition = sceneAddBoundaryCondition(scene, {test == 1 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "slab"});
                sceneAddRectangle(scene, is_lens ? SHAPE_LENS : SHAPE_OBSTACLE, condition, {{0.0, 0.0}, thickness, 2.0, 0.0});
                if (is_lens) scene->shapes[0].wave_speed = test == 5 ? 1.5 : 1.0 / 1.5;
                if (test == 4) scene->shapes[0].slope_ratio = 2.25 * 1.5;
                scene->shapes[0].motion.velocity.x = first_speed;
                scene->shapes[0].motion.free_density = slab_density;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const double end_time = 1.0;
                const int step_count = (int)ceil(end_time / simulation->time_step);
                double energies[2] = {}, momenta[2] = {};
                for (int moment = 0; moment < 2; moment++) {
                    const PrepareTask* preparation = simulation->preparation;
                    for (int row = 0; row < n; row++) {
                        for (int column = 0; column < n; column++) {
                            const int cell = simulationCell(simulation, column, row);
                            const double position = -1.0 + (column + 0.5) * simulation->cell_size + 0.55;
                            if (moment > 0 || !simulation->has_fluid[cell]) continue;
                            simulation->fields.displacement[cell] = exp(-position * position / (width * width));
                            simulation->fields.velocity[cell] = 2.0 * position / (width * width) * exp(-position * position / (width * width));
                        }
                    }
                    // In a row, all of them are the same
                    const int row = n / 2 + 3;
                    for (int column = 0; column < n; column++) {
                        const int cell = simulationCell(simulation, column, row), next = simulationCell(simulation, (column + 1) % n, row), own_cell = (row + 1) * (n + 2) + column + 1, own_next = (row + 1) * (n + 2) + (column + 1) % n + 1;
                        const CutCells* cells = preparation->cells;
                        if (!simulation->has_fluid[cell]) continue;
                        const double rate = simulation->fields.velocity[cell];
                        energies[moment] += 0.5 * cells->mass[own_cell] * rate * rate * simulation->cell_size;
                        if (!simulation->has_fluid[next]) continue;
                        const double slope = (simulation->fields.displacement[next] - simulation->fields.displacement[cell]) / simulation->cell_size;
                        const double stiffness = cells->segment_stiffness[0] ? 1.0 / cells->segment_stiffness[0][own_next].inverse_mean : 1.0;
                        energies[moment] += 0.5 * stiffness * slope * slope * simulation->cell_size;
                        momenta[moment] -= 0.5 * (cells->mass[own_cell] * rate + cells->mass[own_next] * simulation->fields.velocity[next]) * slope * simulation->cell_size;
                    }
                    const double speed = preparation->free_velocities[0].x;
                    energies[moment] += 0.5 * slab_density * thickness * speed * speed;
                    momenta[moment] += slab_density * thickness * speed;
                    if (moment == 0) simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                }
                final_speeds[i] = simulation->preparation->free_velocities[0].x;
                energy_errors[i] = fabs(energies[1] / energies[0] - 1.0);
                momentum_errors[i] = fabs(momenta[1] - momenta[0]) / energies[0];
                check(fabs(simulation->preparation->free_velocities[0].y) < 1e-3 * fabs(final_speeds[i]), "a slab is pushed along itself");
            }
            printf("free %s, speed %.4f -> %.4f with 128 cells, %.4f with 256. Lost energy %.1e, %.1e, momentum %.1e, %.1e\n", test == 0 ? "Neumann slab" : test == 1 ? "Dirichlet slab" : test == 2 ? "slab that comes" : test == 3 ? "slow lens" : test == 4 ? "lens with a slope jump" : "fast lens",
                first_speed, final_speeds[0], final_speeds[1], energy_errors[0], energy_errors[1], momentum_errors[0], momentum_errors[1]);
            if (!is_lens) {
                // The reflected pulse has what is left of the energy and the opposite momentum
                const double mass = slab_density * thickness, pulse_energy = sqrt(0.5 * M_PI) / width, total = 2.0 * pulse_energy + mass * first_speed + 0.5 * mass * first_speed * first_speed;
                const double exact = sqrt(1.0 + 2.0 * total / mass) - 1.0;
                printf("    exact %.4f\n", exact);
                check(fabs(final_speeds[1] - exact) < 0.01 * fabs(exact), "a free slab does not end with the right speed");
            }
            check(energy_errors[1] < 0.005 && (momentum_errors[1] < 0.01 || (momentum_errors[1] < 0.04 && momentum_errors[1] < 0.4 * momentum_errors[0])), "energy or momentum are lost when waves push something");
        }
        // In any direction, also with the curves clockwise. The waves go up and to the right, and through the edges. Inside of a lens
        // that drags them, only this part of the momentum is not of the lens: stiffness * u_t * grad u
        for (int test = 0; test < 5; test++) {
            const int n = 192;
            arena.used = arena_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int condition = sceneAddBoundaryCondition(scene, {test == 1 || test == 4 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            if (test == 0 || test == 3) sceneAddCircle(scene, test == 3 ? SHAPE_LENS : SHAPE_OBSTACLE, condition, {0.15, -0.1}, 0.25);
            else if (test != 4) sceneAddRectangle(scene, SHAPE_OBSTACLE, condition, {{0.1, 0.0}, 0.2, 0.6, 25.0});
            else {
                const Vector2 corners[3] = {{-0.1, -0.2}, {0.0, 0.35}, {0.35, -0.1}};
                sceneBeginShape(scene, SHAPE_OBSTACLE);
                for (int i = 0; i < 3; i++) sceneAddCurve(scene, condition, curveLine(corners[i], corners[(i + 1) % 3]));
            }
            scene->shapes[0].motion.free_density = 100.0;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            Vector2 momenta[2] = {};
            for (int moment = 0; moment < 2; moment++) {
                for (int row = 0; row < n && moment == 0; row++) {
                    for (int column = 0; column < n; column++) {
                        const int cell = simulationCell(simulation, column, row);
                        const double x = -1.0 + (column + 0.5) * simulation->cell_size, y = -1.0 + (row + 0.5) * simulation->cell_size;
                        const double position = 0.8 * x + 0.6 * y + 0.55, side = 0.6 * x - 0.8 * y, height = exp(-position * position / 0.0225 - side * side / 0.09);
                        if (!simulation->has_fluid[cell]) continue;
                        simulation->fields.displacement[cell] = height;
                        simulation->fields.velocity[cell] = 2.0 * position / 0.0225 * height;
                    }
                }
                for (int row = 0; row < n; row++) {
                    for (int column = 0; column < n; column++) {
                        const int cell = simulationCell(simulation, column, row);
                        const int neighbors[4] = {simulationCell(simulation, (column + n - 1) % n, row), simulationCell(simulation, (column + 1) % n, row), simulationCell(simulation, column, (row + n - 1) % n), simulationCell(simulation, column, (row + 1) % n)};
                        if (!simulation->has_fluid[cell]) continue;
                        double slopes[2] = {};
                        for (int side = 0; side < 4; side++) {
                            const double difference = simulation->has_fluid[neighbors[side]] ? simulation->fields.displacement[neighbors[side]] - simulation->fields.displacement[cell] : condition < 0 || scene->boundary_conditions[condition].type == BOUNDARY_NEUMANN ? 0.0 : -simulation->fields.displacement[cell];
                            slopes[side / 2] += (side % 2 ? 0.5 : -0.5) * difference;
                        }
                        const CutCells* cells = simulation->preparation->cells;
                        const double factor = -(cells->mass[(row + 1) * (n + 2) + column + 1] - (cells->drag_density ? cells->drag_density[(row + 1) * (n + 2) + column + 1] : 0.0f)) * simulation->fields.velocity[cell] * simulation->cell_size;
                        momenta[moment] = {momenta[moment].x + factor * slopes[0], momenta[moment].y + factor * slopes[1]};
                    }
                }
                if (moment == 0) simulationAdvance(simulation, pool, core_count, simulation->time_step, (int)(0.95 / simulation->time_step), INFINITY);
            }
            const double areas[5] = {M_PI * 0.0625, 0.12, 0.12, M_PI * 0.0625, 0.11875}, mass = 100.0 * areas[test];
            const Vector2 velocity = simulation->preparation->free_velocities[0], gained = {mass * velocity.x, mass * velocity.y}, lost = {momenta[0].x - momenta[1].x, momenta[0].y - momenta[1].y};
            const double momentum_error = hypot(gained.x - lost.x, gained.y - lost.y) / hypot(momenta[0].x, momenta[0].y);
            printf("free %s: gained momentum %.3f, %.3f of %.3f, %.3f, lost by the waves %.3f, %.3f\n", test == 0 ? "circle" : test == 1 ? "Dirichlet rectangle" : test == 2 ? "rectangle" : test == 3 ? "round lens" : "clockwise triangle", gained.x, gained.y, momenta[0].x, momenta[0].y, lost.x, lost.y);
            check(momentum_error < 0.03, "the waves don't lose the momentum that a shape gets");
        }

        // A mirror that moves changes the height of a wave as much as its frequency, like the one of light
        for (int test = 0; test < 4; test++) {
            const double speed = test % 2 ? 0.24 : -0.24, ratio = (1.0 - speed) / (1.0 + speed), height = test < 2 ? ratio : -ratio, width = 0.1;
            const double end_time = speed < 0.0 ? 1.0 : 1.3, meeting_time = 0.65 / (1.0 - speed), reflected_center = 0.25 + speed * meeting_time - (end_time - meeting_time);
            double errors[2], heights[2];
            for (int i = 0; i < 2; i++) {
                const int n = 128 << i;
                arena.used = arena_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                scene->edge_conditions[EDGE_LEFT] = scene->edge_conditions[EDGE_RIGHT] = sceneAddBoundaryCondition(scene, {BOUNDARY_ABSORBING});
                const int condition = sceneAddBoundaryCondition(scene, {test < 2 ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "mirror"});
                sceneAddRectangle(scene, SHAPE_OBSTACLE, condition, {{0.4, 0.0}, 0.3, 2.5, 0.0});
                scene->shapes[0].motion.velocity.x = speed;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                // Behind the pulse the displacement is not zero, also in the layer
                for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
                    const double position = -1.0 + (cell % simulation->stride - simulation->first_column - 0.5) * simulation->cell_size + 0.4;
                    if (!simulation->has_fluid[cell] || position > 0.6) continue;
                    simulation->fields.displacement[cell] = 0.5 * sqrt(M_PI) * width * erfc(position / width);
                    simulation->fields.velocity[cell] = exp(-position * position / (width * width));
                }
                const int step_count = (int)ceil(end_time / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                double square_sum = 0.0;
                int count = 0;
                heights[i] = 0.0;
                for (int column = 0; column < n; column++) {
                    const int cell = simulationCell(simulation, column, n / 2);
                    const double x = -1.0 + (column + 0.5) * simulation->cell_size, position = (x - reflected_center) * ratio / width;
                    if (!simulation->has_fluid[cell] || simulation->center_is_solid[cell] || x > 0.25 + speed * end_time) continue;
                    const double value = simulationWave(simulation)[cell], difference = value - height * exp(-position * position);
                    square_sum += difference * difference;
                    count++;
                    if (fabs(value) > fabs(heights[i])) heights[i] = value;
                }
                errors[i] = sqrt(square_sum / count);
            }
            printf("%s mirror at %5.2f: reflected height %.4f, exact %.4f, rms error %.1e with 128 cells, %.1e with 256, order %.2f\n", test < 2 ? "Neumann" : "Dirichlet", speed, heights[1], height, errors[0], errors[1], log2(errors[0] / errors[1]));
            check(errors[1] < 0.01 * ratio && log2(errors[0] / errors[1]) > 1.8, "a mirror that moves does not reflect the right wave");
        }

        createScene(BOUNDARY_NEUMANN, BOUNDARY_NEUMANN, 0.6);
        arena.used = arena_start;
        scratch.used = 0;
        check(!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 32, MAX_THREADS, error, sizeof(error)), "a shape that moves too fast is accepted");
        scratch.used = 0;
    }

    // Charges, that move in the plane and make a magnetic field out of it
    {
        printf("\ncharges\n");
        float* const strengths = memoryArenaPushArray<float>(&arena, 384 * 384);
        float* const vectors = memoryArenaPushArray<float>(&arena, 2 * 384 * 384);
        const size_t charges_start = arena.used;
        // Without anything else and with periodic edges, each Fourier mode of the field is an oscillator with a known
        // force: exp(-i k.V t). Slower and faster than the waves
        for (int test = 0; test < 3; test++) {
            const Vector2 velocity = test == 0 ? Vector2{0.5, 0.3} : test == 1 ? Vector2{-1.1, 1.3} : Vector2{0.0, 2.6};
            const Vector2 start = {0.83, -0.4};
            const double radius = 0.08, charge = 0.7, wave_speed = test == 1 ? 1.4 : 1.0, end_time = 1.1;
            const int mode_count = 30, sample_side = 32;
            static double exact[sample_side * sample_side];
            static Vector2 fields[sample_side * sample_side];
            // The electric field has the average that the current has left
            for (int sample = 0; sample < sample_side * sample_side; sample++) exact[sample] = 0.0, fields[sample] = {-0.25 * charge * velocity.x * end_time, -0.25 * charge * velocity.y * end_time};
            for (int k = -mode_count; k <= mode_count; k++) {
                for (int l = -mode_count; l <= mode_count; l++) {
                    const double x = M_PI * k, y = M_PI * l, wave_frequency = wave_speed * hypot(x, y), frequency = x * velocity.x + y * velocity.y;
                    if (k == 0 && l == 0) continue;
                    // exp(i k.(r - start)) times the solution of a'' = -w^2 a + i F exp(-i f t), that starts at rest
                    const double force = wave_speed * charge * (x * velocity.y - y * velocity.x) * exp(-0.25 * radius * radius * (x * x + y * y)) / 4.0;
                    double real, imaginary, real_rate, imaginary_rate; // of a / (i F)
                    if (fabs(wave_frequency - fabs(frequency)) < 1e-6) {
                        real = sin(frequency * end_time) * end_time / (2.0 * frequency);
                        imaginary = (end_time * cos(frequency * end_time) - sin(frequency * end_time) / frequency) / (2.0 * frequency);
                        real_rate = (sin(frequency * end_time) + frequency * end_time * cos(frequency * end_time)) / (2.0 * frequency);
                        imaginary_rate = -0.5 * end_time * sin(frequency * end_time);
                    } else {
                        const double response = 1.0 / (wave_frequency * wave_frequency - frequency * frequency);
                        real = response * (cos(frequency * end_time) - cos(wave_frequency * end_time));
                        imaginary = response * (-sin(frequency * end_time) + frequency / wave_frequency * sin(wave_frequency * end_time));
                        real_rate = response * (-frequency * sin(frequency * end_time) + wave_frequency * sin(wave_frequency * end_time));
                        imaginary_rate = response * frequency * (cos(wave_frequency * end_time) - cos(frequency * end_time));
                    }
                    for (int sample = 0; sample < sample_side * sample_side; sample++) {
                        const double phase = x * (-1.0 + (sample % sample_side + 0.5) * 2.0 / sample_side - start.x) + y * (-1.0 + (sample / sample_side + 0.5) * 2.0 / sample_side - start.y);
                        exact[sample] -= force * (real * sin(phase) + imaginary * cos(phase));
                        // Along the wave vector it is the field of the density, and across it what changes the magnetic one
                        const double square = x * x + y * y, along = 0.25 * charge * exp(-0.25 * radius * radius * square) * sin(phase - frequency * end_time) / square;
                        const double across = -force * (real_rate * cos(phase) - imaginary_rate * sin(phase)) / (wave_speed * square);
                        fields[sample] = {fields[sample].x + along * x - across * y, fields[sample].y + along * y + across * x};
                    }
                }
            }
            double errors[3], field_errors[3] = {}, vector_errors[3] = {}, max_exact = 0.0, max_field = 0.0, total = 0.0;
            for (int i = 0; i < 3; i++) {
                const int n = 96 << i, cells_per_sample = n / sample_side;
                arena.used = charges_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                scene->wave_speed = wave_speed;
                sceneAddCharge(scene, start, radius, charge, {velocity, 0.0, 0.0, {}, 0.0});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const int step_count = (int)ceil(end_time / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                errors[i] = total = 0.0;
                simulationWriteQuantity(simulation, pool, core_count, QUANTITY_ELECTRIC_FIELD, strengths, 1.0f, strengths, n, 0.0f);
                simulationElectricField(simulation, pool, core_count, vectors, n);
                for (int sample = 0; sample < sample_side * sample_side; sample++) {
                    // Between the four cells around it, or in the center of one
                    const int column = (sample % sample_side) * cells_per_sample + cells_per_sample / 2, row = (sample / sample_side) * cells_per_sample + cells_per_sample / 2;
                    double value = 0.0;
                    for (int j = 0; j < 4; j++) value += 0.25 * simulationWave(simulation)[simulationCell(simulation, column - (cells_per_sample % 2 ? 0 : j % 2), row - (cells_per_sample % 2 ? 0 : j / 2))];
                    errors[i] = fmax(errors[i], fabs(value - exact[sample]));
                    // The squares, that are smooth where the field is 0
                    Vector2 vector = {};
                    for (int j = 0; j < 4; j++) {
                        const int cell = (row - (cells_per_sample % 2 ? 0 : j / 2)) * n + column - (cells_per_sample % 2 ? 0 : j % 2);
                        vector = {vector.x + 0.25 * vectors[2 * cell], vector.y + 0.25 * vectors[2 * cell + 1]};
                    }
                    vector_errors[i] = fmax(vector_errors[i], hypot(vector.x - fields[sample].x, vector.y - fields[sample].y));
                    double square = 0.0;
                    for (int j = 0; j < 4; j++) square += 0.25 * pow(strengths[(row - (cells_per_sample % 2 ? 0 : j / 2)) * n + column - (cells_per_sample % 2 ? 0 : j % 2)], 2.0);
                    const double exact_square = fields[sample].x * fields[sample].x + fields[sample].y * fields[sample].y;
                    field_errors[i] = fmax(field_errors[i], fabs(square - exact_square));
                    max_field = fmax(max_field, exact_square);
                    max_exact = fmax(max_exact, fabs(exact[sample]));
                }
                for (int cell = 0; cell < n * n; cell++) total += simulationWave(simulation)[simulationCell(simulation, cell % n, cell / n)] / (n * n);
            }
            printf("at %.2f times the speed of the waves: height %.3f, errors %.1e %.1e %.1e, order %.2f, average %.1e\n", hypot(velocity.x, velocity.y) / wave_speed, max_exact, errors[0], errors[1], errors[2], log2(errors[1] / errors[2]), total);
            check(errors[2] < 0.01 * max_exact && log2(errors[1] / errors[2]) > 1.8, "the field of a charge is not the exact one");
            printf("    square of the electric field: up to %.3f, errors %.1e %.1e %.1e, order %.2f\n", max_field, field_errors[0], field_errors[1], field_errors[2], log2(field_errors[1] / field_errors[2]));
            printf("    electric field: errors %.1e %.1e %.1e, order %.2f\n", vector_errors[0], vector_errors[1], vector_errors[2], log2(vector_errors[1] / vector_errors[2]));
            check(vector_errors[2] < 0.02 * sqrt(max_field) && log2(vector_errors[1] / vector_errors[2]) > 1.8, "the electric field of a charge does not point where it should");
            check(field_errors[2] < 0.02 * max_field && log2(field_errors[1] / field_errors[2]) > 1.8, "the electric field of a charge is not the exact one");
            check(fabs(total) < 1e-5 * max_exact, "a charge changes the average of the field");
        }

        // Next to a round conductor without charge: the field has the opposite charge inside, in the inverse point, and the same one in the
        // center. With a fixed value nothing crosses the wall, and they are the opposite ones. Each time everything is half as big with the same cells: only the edges are further, that is what has more error
        for (int test = 0; test < 2; test++) {
            double errors[3];
            for (int i = 0; i < 3; i++) {
                const int n = 96 << i;
                const double scale = 1.0 / (1 << i), radius = 0.25 * scale, distance = 0.45 * scale, charge_radius = 0.05 * scale;
                arena.used = charges_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_ABSORBING});
                const int wall = sceneAddBoundaryCondition(scene, {test == 0 ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddCircle(scene, SHAPE_OBSTACLE, wall, {0.0, 0.0}, radius);
                sceneAddCharge(scene, {distance, 0.0}, charge_radius, 1.0, {});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                simulationWriteQuantity(simulation, pool, core_count, QUANTITY_ELECTRIC_FIELD, strengths, 1.0f, strengths, n, 0.0f);
                double square_sum = 0.0, exact_sum = 0.0;
                for (int cell = 0; cell < n * n; cell++) {
                    const double x = -1.0 + (cell % n + 0.5) * simulation->cell_size, y = -1.0 + (cell / n + 0.5) * simulation->cell_size;
                    if (hypot(x, y) < 1.12 * radius || hypot(x, y) > 0.6 * scale) continue;
                    const double places[3] = {distance, radius * radius / distance, 0.0}, image = test == 0 ? -1.0 : 1.0, charges[3] = {1.0, image, -image};
                    Vector2 field = {};
                    for (int j = 0; j < 3; j++) {
                        const double dx = x - places[j], square = dx * dx + y * y, factor = charges[j] * (j == 0 ? 1.0 - exp(-square / (charge_radius * charge_radius)) : 1.0) / (2.0 * M_PI * square);
                        field = {field.x + factor * dx, field.y + factor * y};
                    }
                    const double difference = strengths[cell] - hypot(field.x, field.y);
                    square_sum += difference * difference;
                    exact_sum += field.x * field.x + field.y * field.y;
                }
                errors[i] = sqrt(square_sum / exact_sum);
            }
            printf("electric field next to a round %s: errors %.1e %.1e %.1e\n", test == 0 ? "conductor" : "wall with a fixed value", errors[0], errors[1], errors[2]);
            check(errors[2] < 0.01 && errors[2] < 0.5 * errors[0], "the static field next to a wall is not right");
        }

        // What comes out of a charge has to cross a wall that goes around it, everywhere the same
        {
            const int n = 192;
            arena.used = charges_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_DIRICHLET});
            sceneAddCircle(scene, SHAPE_CONTAINER, 0, {0.0, 0.0}, 0.8);
            sceneAddCharge(scene, {0.0, 0.0}, 0.1, 1.0, {});
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            simulationAdvance(simulation, pool, core_count, simulation->time_step, 100, INFINITY);
            simulationElectricField(simulation, pool, core_count, vectors, n);
            double max_error = 0.0, highest = 0.0;
            for (int cell = 0; cell < n * n; cell++) {
                const double x = -1.0 + (cell % n + 0.5) * simulation->cell_size, y = -1.0 + (cell / n + 0.5) * simulation->cell_size, square = x * x + y * y;
                highest = fmax(highest, fabs(simulationWave(simulation)[simulationCell(simulation, cell % n, cell / n)]));
                if (square > 0.75 * 0.75) continue;
                const double factor = (1.0 - exp(-square / 0.01)) / (2.0 * M_PI * square);
                max_error = fmax(max_error, hypot(vectors[2 * cell] - factor * x, vectors[2 * cell + 1] - factor * y));
            }
            printf("electric field of a charge with a wall with a fixed value around: error %.1e, waves of %.1e\n", max_error, highest);
            check(max_error < 0.02 && highest < (USES_DOUBLE ? 1e-7 : 1e-4), "the field of a charge inside of a wall is not right");
        }

        // It gets in through an absorbing edge, and leaves through the other one: its field has to do it too. The second time there is
        // something that could move
        for (int test = 0; test < (MOVING_SHAPES_ENABLED ? 2 : 1); test++) {
            const int n = 192;
            const double speed = 0.5, factor = 1.0 / sqrt(1.0 - speed * speed);
            arena.used = charges_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            sceneAddCharge(scene, {-1.2, 0.0}, 0.06, 1.0, {{speed, 0.0}, 0.0, 0.0, {}, 0.0});
            if (test == 1) {
                sceneAddCircle(scene, SHAPE_LENS, 0, {0.0, 0.6}, 0.1);
                scene->shapes[0].slope_ratio = 1.0001;
                scene->shapes[0].motion.free_density = 1e9;
            }
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double error_inside = 0.0, sum = 0.0;
            for (int part = 0; part < 2; part++) {
                const double end_time = part == 0 ? 2.8 : 8.0, position = -1.2 + speed * end_time;
                const int step_count = (int)ceil((end_time - simulation->time) / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, (end_time - simulation->time) / step_count, step_count, INFINITY);
                simulationUpdateStaticField(simulation, pool, core_count, true);
                simulationElectricField(simulation, pool, core_count, vectors, n);
                double left = 0.0;
                for (int cell = 0; cell < n * n; cell++) {
                    const double x = -1.0 + (cell % n + 0.5) * simulation->cell_size - position, y = -1.0 + (cell / n + 0.5) * simulation->cell_size;
                    if (part == 0 && (hypot(x, y) < 0.2 || hypot(x, y) > 0.6)) continue;
                    // Right at the edges the layers change static fields little by little
                    if (part == 1 && (fabs(x + position) > 0.8 || fabs(y) > 0.8)) continue;
                    // In two dimensions too it is narrower along the movement
                    const double strength = part == 0 ? factor / (2.0 * M_PI * (factor * factor * x * x + y * y)) : 0.0;
                    const double difference = hypot(vectors[2 * cell] - strength * x, vectors[2 * cell + 1] - strength * y);
                    if (part == 0) error_inside += difference * difference, sum += strength * strength * (x * x + y * y);
                    else left = fmax(left, difference);
                }
                if (part == 0) continue;
                printf("electric field of a charge that crosses the domain: error %.3f, and %.4f after it leaves\n", sqrt(error_inside / sum), left);
                check(sqrt(error_inside / sum) < 0.1 && left < 0.02, "a charge that goes through absorbing edges leaves its field there");
            }
        }

        // To show it while it leaves, what an obstacle changes is solved only from time to time. At the end it has to be the same field
        {
            const int n = 128, update_count = 40;
            float* fields[2] = {vectors, memoryArenaPushArray<float>(&scratch, 2 * n * n)};
            const size_t scratch_start = scratch.used;
            double highest = 0.0, max_error = 0.0, max_change = 0.0;
            for (int test = 0; test < 3; test++) {
                // Each time, only at the end, and never
                arena.used = charges_start;
                scratch.used = scratch_start;
                emptyScene(scene, {BOUNDARY_ABSORBING});
                sceneAddCircle(scene, SHAPE_OBSTACLE, sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "metal"}), {0.5, -0.4}, 0.2);
                sceneAddCharge(scene, {0.6, 0.1}, 0.06, 1.0, {{0.5, 0.0}, 0.0, 0.0, {}, 0.0});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                for (int i = 0; i < update_count; i++) {
                    simulationAdvance(simulation, pool, core_count, simulation->time_step, (int)ceil(1.2 / simulation->time_step / update_count), INFINITY);
                    if (test == 2) simulation->last_correction_end = INFINITY;
                    simulationUpdateStaticField(simulation, pool, core_count, test == 0 || (test == 1 && i == update_count - 1));
                }
                simulationElectricField(simulation, pool, core_count, fields[test > 0], n);
                for (int i = 0; i < 2 * n * n && test > 0; i++) {
                    highest = fmax(highest, fabs((double)fields[0][i]));
                    (test == 1 ? max_error : max_change) = fmax(test == 1 ? max_error : max_change, fabs((double)(fields[1][i] - fields[0][i])));
                }
            }
            printf("electric field left next to an obstacle, corrected at the end: difference %.1e of %.1e, and %.1e without it\n", max_error, highest, max_change);
            check(max_error < 0.05 * max_change, "the field of a charge that leaves is not corrected");
        }

        // It attracts what has no charge, like the images that it makes: the one of glass is (epsilon - 1) / (epsilon + 1) times the one of a conductor.
        // What nothing crosses is pushed away
        for (int test = 0; test < 3 && MOVING_SHAPES_ENABLED; test++) {
            const double radius = 0.2, distance = 0.4, density = 1e4, end_time = 0.1, epsilon = 3.0;
            const double exact_force = (distance / (distance * distance - radius * radius) - 1.0 / distance) / (2.0 * M_PI) * (test == 0 ? 1.0 : test == 2 ? -1.0 : (epsilon - 1.0) / (epsilon + 1.0));
            double forces[2];
            for (int i = 0; i < 2; i++) {
                arena.used = charges_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_ABSORBING});
                const int wall = sceneAddBoundaryCondition(scene, {test == 2 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                sceneAddCircle(scene, test == 1 ? SHAPE_LENS : SHAPE_OBSTACLE, wall, {0.0, 0.0}, radius);
                if (test == 1) scene->shapes[0].wave_speed = sqrt(1.0 / epsilon), scene->shapes[0].slope_ratio = epsilon;
                scene->shapes[0].motion.free_density = density;
                sceneAddCharge(scene, {distance, 0.0}, 0.05, 1.0, {});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128 << i, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const int step_count = 2 * (int)ceil(0.5 * end_time / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                // The velocity is the one of the middle of the last movement
                forces[i] = simulation->preparation->free_velocities[0].x * density * M_PI * radius * radius / (end_time - 0.5 * simulation->preparation->previous_duration);
            }
            printf("a charge attracts %s with %.4f and %.4f, exact %.4f\n", test == 0 ? "a conductor" : test == 1 ? "glass" : "a wall with a fixed value", forces[0], forces[1], exact_force);
            // The surface of a lens that moves is some cells wide, and that is an error of first order. The edges have the rest
            check(fabs((2.0 * forces[1] - forces[0]) / exact_force - 1.0) < 0.04 && fabs(forces[1] / exact_force - 1.0) < 0.08, "the static field does not push as it should");
        }

        // Still charges don't send anything
        for (int test = 0; test < 5; test++) {
            const int n = 128;
            arena.used = charges_start;
            scratch.used = 0;
            emptyScene(scene, {test == 1 ? BOUNDARY_PERIODIC : test == 2 ? BOUNDARY_NEUMANN : BOUNDARY_ABSORBING});
            const int wall = sceneAddBoundaryCondition(scene, {test >= 3 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            sceneAddCharge(scene, {0.1, 0.5}, 0.06, 1.0, {});
            sceneAddCharge(scene, {-0.6, -0.2}, 0.06, 0.5, {});
            sceneAddCircle(scene, SHAPE_LENS, wall, {0.35, 0.0}, 0.4);
            scene->shapes[0].wave_speed = 0.6;
            scene->shapes[0].slope_ratio = 1.0 / 0.36;
            sceneAddCircle(scene, SHAPE_OBSTACLE, wall, {-0.3, 0.3}, 0.2);
            sceneAddCircle(scene, SHAPE_LENS, wall, {0.9, -0.7}, 0.3); // through the edges
            scene->shapes[2].slope_ratio = 2.0;
            // So heavy that it doesn't move, but it could
            if (test % 2 == 0 && MOVING_SHAPES_ENABLED) scene->shapes[0].motion.free_density = 1e9;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            simulationAdvance(simulation, pool, core_count, simulation->time_step, 200, INFINITY);
            if ((test == 1 || test == 3) && MOVING_SHAPES_ENABLED) {
                // The first time that something is dragged
                if (!simulationMakeMovable(simulation, &arena, charges_start, &scratch, 0, pool, core_count, scene, 0b10, error, sizeof(error))) fatalError("%s", error);
                simulationAdvance(simulation, pool, core_count, simulation->time_step, 200, INFINITY);
            }
            double highest = 0.0;
            for (int cell = 0; cell < n * n; cell++) highest = fmax(highest, fabs(simulationWave(simulation)[simulationCell(simulation, cell % n, cell / n)]));
            const float strongest = simulationWriteQuantity(simulation, pool, core_count, QUANTITY_ELECTRIC_FIELD, strengths, 1.0f, strengths, n, 0.0f);
            printf("still charges, waves of %.1e with an electric field of %.2f\n", highest, strongest);
            // The curves of what can move have a bit less precision
            check(highest < (USES_DOUBLE && test % 2 == 0 ? 1e-7 : 1e-4) * strongest, "charges that don't move send waves");
        }

        // Far from the absorbing edges the charge does not notice them. It disappears before it goes through one, and
        // the weak wave that this sends leaves too. The same with everything half as big has them far away
        for (int test = 0; test < 2; test++) {
            const double radius = 0.06, speed = test == 0 ? 0.7 : 1.6;
            const int n = 192;
            arena.used = charges_start;
            Real* expected = memoryArenaPushArray<Real>(&arena, n * n);
            const size_t runs_start = arena.used;
            double max_error = 0.0, max_height = 0.0, heights_after[2] = {};
            for (int i = 0; i < 2; i++) {
                const double scale = i == 0 ? 0.5 : 1.0;
                const int side = i == 0 ? 2 * n : n;
                arena.used = runs_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_ABSORBING});
                sceneAddCharge(scene, {-0.3 * scale, 0.1 * scale}, scale * radius, scale, {{speed, 0.0}, 0.0, 0.0, {}, 0.0});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, side, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const double end_times[3] = {1.0 / speed, 1.0 / speed + 2.0, 1.0 / speed + 8.0};
                for (int moment = 0; moment < 1 + 2 * i; moment++) {
                    const double duration = end_times[moment] * scale - simulation->time;
                    const int step_count = (int)ceil(duration / simulation->time_step);
                    simulationAdvance(simulation, pool, core_count, duration / step_count, step_count, INFINITY);
                    for (int cell = 0; cell < n * n; cell++) {
                        const Real value = simulationWave(simulation)[simulationCell(simulation, cell % n + (side - n) / 2, cell / n + (side - n) / 2)];
                        if (moment > 0) {
                            heights_after[moment - 1] = fmax(heights_after[moment - 1], fabs(value));
                            continue;
                        }
                        if (i == 0) expected[cell] = value;
                        max_height = fmax(max_height, fabs(value));
                        if (i == 1) max_error = fmax(max_error, fabs(value - expected[cell]));
                    }
                }
            }
            printf("near absorbing edges, at %.1f: error %.1e of %.2f, and %.1e and %.1e after it leaves\n", speed, max_error, max_height, heights_after[0], heights_after[1]);
            check(max_error < 0.003 * max_height && heights_after[0] < 0.15 * max_height && heights_after[1] < 0.02 * max_height, "a charge is not right near absorbing edges");
        }

        // Into glass and out of it, and against a conductor. There is nothing exact, but it has to converge
        for (int test = 0; test < 2; test++) {
            const int sides[4] = {96, 192, 384, 768}, sample_side = 48;
            static double samples[4][sample_side * sample_side];
            for (int i = 0; i < 4; i++) {
                const int cells_per_sample = sides[i] / sample_side;
                arena.used = charges_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_NEUMANN});
                sceneAddCharge(scene, {-0.7, 0.05}, 0.1, 1.0, {{0.9, 0.1}, 0.0, 0.0, {}, 0.0});
                sceneAddCircle(scene, test == 0 ? SHAPE_LENS : SHAPE_OBSTACLE, 0, {0.0, 0.0}, 0.43);
                if (test == 0) {
                    scene->shapes[0].wave_speed = 0.5;
                    scene->shapes[0].slope_ratio = 4.0;
                }
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, sides[i], MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const double end_time = test == 0 ? 0.9 : 0.6;
                const int step_count = (int)ceil(end_time / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                for (int sample = 0; sample < sample_side * sample_side; sample++) {
                    const int column = (sample % sample_side) * cells_per_sample + cells_per_sample / 2, row = (sample / sample_side) * cells_per_sample + cells_per_sample / 2;
                    double value = 0.0;
                    for (int j = 0; j < 4; j++) value += 0.25 * simulationWave(simulation)[simulationCell(simulation, column - j % 2, row - j / 2)];
                    const double distance = hypot(-1.0 + (sample % sample_side + 0.5) * 2.0 / sample_side, -1.0 + (sample / sample_side + 0.5) * 2.0 / sample_side);
                    samples[i][sample] = test == 1 && distance < 0.47 ? 0.0 : value;
                }
            }
            double differences[3] = {}, height = 0.0;
            for (int sample = 0; sample < sample_side * sample_side; sample++) {
                height += samples[3][sample] * samples[3][sample];
                for (int i = 0; i < 3; i++) differences[i] += pow(samples[i][sample] - samples[i + 1][sample], 2.0);
            }
            for (double& difference : differences) difference = sqrt(difference / height);
            printf("%s: relative differences %.1e %.1e %.1e, order %.2f\n", test == 0 ? "through glass" : "against a conductor", differences[0], differences[1], differences[2], log2(differences[1] / differences[2]));
            check(differences[2] < 0.01 && log2(differences[1] / differences[2]) > 1.6, "the field of a charge does not converge");
        }

        // Against a conductor and through glass, that move and uncover places where the charge has been
        for (int test = 0; test < 2 && MOVING_SHAPES_ENABLED; test++) {
            const int sides[4] = {48, 96, 192, 384}, sample_side = 48;
            static double samples[4][sample_side * sample_side];
            for (int i = 0; i < 4; i++) {
                const int cells_per_sample = sides[i] / sample_side;
                arena.used = charges_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_NEUMANN});
                sceneAddCharge(scene, {-0.7, 0.05}, 0.1, 1.0, {{0.9, 0.1}, 0.0, 0.0, {}, 0.0});
                sceneAddCircle(scene, test == 0 ? SHAPE_LENS : SHAPE_OBSTACLE, 0, {0.1, 0.0}, 0.4);
                scene->shapes[0].motion.velocity = {-0.15, 0.2};
                if (test == 0) {
                    scene->shapes[0].wave_speed = 0.6;
                    scene->shapes[0].slope_ratio = 1.0 / 0.36;
                }
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, sides[i], MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const double end_time = 0.9;
                const int step_count = (int)ceil(end_time / simulation->time_step);
                simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count, INFINITY);
                for (int sample = 0; sample < sample_side * sample_side; sample++) {
                    const int column = (sample % sample_side) * cells_per_sample + cells_per_sample / 2, row = (sample / sample_side) * cells_per_sample + cells_per_sample / 2;
                    double value = 0.0;
                    for (int j = 0; j < 4; j++) value += 0.25 * simulationWave(simulation)[simulationCell(simulation, column - j % 2, row - j / 2)];
                    const double distance = hypot(-1.0 + (sample % sample_side + 0.5) * 2.0 / sample_side - 0.1 + 0.15 * end_time, -1.0 + (sample / sample_side + 0.5) * 2.0 / sample_side - 0.2 * end_time);
                    samples[i][sample] = distance < 0.5 && (test == 1 || distance > 0.3) ? 0.0 : value;
                }
            }
            double differences[3] = {}, height = 0.0;
            for (int sample = 0; sample < sample_side * sample_side; sample++) {
                height += samples[3][sample] * samples[3][sample];
                for (int i = 0; i < 3; i++) differences[i] += pow(samples[i][sample] - samples[i + 1][sample], 2.0);
            }
            for (double& difference : differences) difference = sqrt(difference / height);
            printf("%s that moves: relative differences %.1e %.1e %.1e, order %.2f\n", test == 0 ? "glass" : "conductor", differences[0], differences[1], differences[2], log2(differences[1] / differences[2]));
            check(differences[2] < 0.02 && differences[2] < 0.65 * differences[1], "the field of a charge does not converge next to something that moves");
        }

        // Dynamic charges. In constant fields one that is too small to change them turns and drifts. Pushed in each step, in both ways
        for (int method = CHARGES_CONSTANT_VELOCITY; method <= CHARGES_SINGLE_STEPS; method++) {
            double errors[3];
            for (int i = 0; i < 3; i++) {
                const double charge = 1e-6, field = 3.0, electric_field = 0.4, speed = 0.3, frequency = field, drift = electric_field / field;
                arena.used = charges_start;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                Motion motion = {{speed, 0.0}};
                motion.free_mass = charge;
                sceneAddCharge(scene, {0.1, 0.2}, 0.08, charge, motion);
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 48 << i, core_count, error, sizeof(error))) fatalError("%s", error);
                simulation->charge_method = (ChargeMethod)method;
                simulation->push_interval = 1;
                simulation->has_fixed_push_interval = true;
                for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
                    simulation->fields.velocity[cell] = (Real)field;
                    simulation->slopes[1][cell] += (Real)(electric_field * simulation->cell_size);
                }
                const int step_count = (int)ceil(1.7 / simulation->time_step);
                for (int step = 0; step < step_count;) step += simulationAdvance(simulation, pool, core_count, 1.7 / step_count, step_count - step, INFINITY);
                const double t = simulation->time, sine = sin(frequency * t), cosine = cos(frequency * t);
                Vector2 position = {}, velocity = {};
                check(simulationFreeCharge(simulation, 0, 0, &position, &velocity) && !simulationFreeCharge(simulation, 0, 1, &position, &velocity), "a dynamic charge is not found");
                errors[i] = hypot(position.x - 0.1 - (speed * sine + drift * (1.0 - cosine)) / frequency, position.y - 0.2 - (drift * sine - speed * (1.0 - cosine)) / frequency + drift * t);
            }
            printf("dynamic charge in constant fields: errors %.1e %.1e %.1e\n", errors[0], errors[1], errors[2]);
            check(errors[2] < 1e-4 && log2(errors[1] / errors[2]) > 1.8, "a dynamic charge does not follow the Lorentz force");
        }

        // With relativity. In a magnetic field it turns slower by its Lorentz factor, and in an electric one the momentum is the force by the time.
        // One that is slow does the same as without it
        for (int test = 0; test < 3; test++) {
            double errors[2];
            for (int i = 0; i < 2; i++) {
                const double charge = 1e-6, speed = test == 0 ? 0.95 : test == 1 ? 0.0 : 1e-3, field = test == 1 ? 0.0 : 8.0, electric_field = test == 1 ? 4.0 : 0.0;
                const double end_time = 1.7, factor = 1.0 / sqrt(1.0 - speed * speed), frequency = field / factor;
                arena.used = charges_start;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                scene->charges_are_relativistic = 1;
                Motion motion = {{speed, 0.0}};
                motion.free_mass = charge;
                sceneAddCharge(scene, {0.1, 0.2}, 0.08, charge, motion);
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 64 << i, core_count, error, sizeof(error))) fatalError("%s", error);
                for (int cell = 0; cell < simulation->stride * (simulation->rows + 2); cell++) {
                    simulation->fields.velocity[cell] = (Real)field;
                    simulation->slopes[1][cell] += (Real)(electric_field * simulation->cell_size);
                }
                const int step_count = (int)ceil(end_time / simulation->time_step);
                for (int step = 0; step < step_count;) step += simulationAdvance(simulation, pool, core_count, end_time / step_count, step_count - step, INFINITY);
                simulationSynchronize(simulation, pool, core_count);
                Vector2 position, velocity;
                if (!simulationFreeCharge(simulation, 0, 0, &position, &velocity)) fatalError("there is no dynamic charge");
                const double t = simulation->time, momentum = electric_field * t;
                const Vector2 exact = test == 1 ? Vector2{0.1 + (sqrt(1.0 + momentum * momentum) - 1.0) / electric_field, 0.2}
                                                : Vector2{0.1 + speed * sin(frequency * t) / frequency, 0.2 - speed * (1.0 - cos(frequency * t)) / frequency};
                errors[i] = hypot(position.x - exact.x, position.y - exact.y) / (test == 2 ? speed : 1.0);
                check(hypot(velocity.x, velocity.y) < 1.0, "a relativistic charge is faster than light");
            }
            printf("relativistic charge, %s: errors %.1e %.1e\n", test == 0 ? "turning at 0.95 c" : test == 1 ? "accelerated to 0.99 c" : "slow", errors[0], errors[1]);
            check(errors[1] < 2e-3 && errors[1] < 0.5 * errors[0], "a relativistic charge does not follow the Lorentz force");
        }

        // The force between two of them, and one alone that must not push itself
        {
            arena.used = charges_start;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            Motion motion = {};
            motion.free_mass = 1e6;
            sceneAddCharge(scene, {-0.2, 0.0}, 0.04, 0.5, motion);
            sceneAddCharge(scene, {0.2, 0.0}, 0.04, -0.7, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 256, core_count, error, sizeof(error))) fatalError("%s", error);
            simulationAdvance(simulation, pool, core_count, simulation->time_step, 1, INFINITY);
            const Vector2 forces[2] = {simulation->charges[0].force, simulation->charges[1].force};
            const double exact = 0.5 * 0.7 / (2.0 * M_PI * 0.4);
            arena.used = charges_start;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            motion.free_mass = 0.01;
            sceneAddCharge(scene, {0.123, 0.077}, 0.08, 0.5, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128, core_count, error, sizeof(error))) fatalError("%s", error);
            while (simulation->time < 3.0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 100, INFINITY);
            const double moved = hypot(simulation->charges[0].position.x - 0.123, simulation->charges[0].position.y - 0.077);
            printf("dynamic charges attract each other with %.5f and %.5f, exact %.5f. One alone moves %.1e\n", forces[0].x, -forces[1].x, exact, moved);
            check(fabs(forces[0].x / exact - 1.0) < 1e-3 && fabs(forces[1].x / exact + 1.0) < 1e-3 && fabs(forces[0].y) + fabs(forces[1].y) < 1e-5, "the force between two charges is not right");
            check(moved < 1e-4, "a charge pushes itself");
        }

        // What they get is what the waves lose, also when they go through glass and into a conductor
        for (int test = 0; test < 4; test++) {
            double changes[2], moved[2];
            for (int i = 0; i < 2; i++) {
                arena.used = charges_start;
                emptyScene(scene, {test == 1 ? BOUNDARY_NEUMANN : BOUNDARY_PERIODIC});
                Motion motions[2] = {{{0.0, 0.5}}, {{0.1, -0.4}}};
                motions[0].free_mass = 0.3, motions[1].free_mass = 0.2;
                if (test == 3) {
                    scene->charges_are_relativistic = 1;
                    motions[0].velocity = {0.0, 0.9}, motions[1].velocity = {0.2, -0.85};
                }
                sceneAddCharge(scene, {-0.2, 0.05}, 0.08, 0.5, motions[0]);
                sceneAddCharge(scene, {0.25, -0.03}, 0.08, -0.5, motions[1]);
                const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                if (test == 1) sceneAddCircle(scene, SHAPE_OBSTACLE, wall, {0.1, 0.45}, 0.2);
                if (test == 2) sceneAddCircle(scene, SHAPE_LENS, wall, {0.1, 0.35}, 0.3), scene->shapes[0].slope_ratio = 2.25;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 64 << i, core_count, error, sizeof(error))) fatalError("%s", error);
                double energies[2] = {}, kinetic[2] = {};
                for (int end = 0; end < 2; end++) {
                    while (end == 1 && simulation->time < 2.0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1000, 0.0);
                    simulationSynchronize(simulation, pool, core_count);
                    for (int c = 0; c < simulation->charge_count; c++) {
                        const Charge* charge = &simulation->charges[c];
                        const double square = charge->velocity.x * charge->velocity.x + charge->velocity.y * charge->velocity.y;
                        kinetic[end] += charge->motion.free_mass * (test == 3 ? 1.0 / sqrt(1.0 - square) - 1.0 : 0.5 * square);
                    }
                    // Of each flux half is in each of its cells
                    double sum = 0.0;
                    const int stride = simulation->stride, rows = simulation->rows;
                    for (int row = 1; row <= rows; row++) {
                        const int start = row * stride, above = simulation->is_periodic[1] && row == rows ? stride : start + stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : start - stride;
                        const Real *left = simulation->slopes[0] + start, *bottom = simulation->slopes[1] + start, *top = simulation->slopes[1] + above, *v = simulation->fields.velocity + start;
                        for (int j = simulation->row_first_run[row]; j < simulation->row_end_run[row]; j++) {
                            const RegularRun* run = &simulation->regular_runs[j];
                            for (int k = run->first_cell - start; k < run->first_cell - start + run->cell_count; k++) {
                                const double l = left[k], r = left[k + 1], b = bottom[k], u = top[k];
                                sum += simulation->mass[start + k] * (0.5 * v[k] * v[k] + 0.25 * run->coefficient * (l * l + r * r + b * b + u * u));
                            }
                        }
                        for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
                            const IrregularCell* irregular = &simulation->irregular_cells[j];
                            const int k = irregular->cell - start;
                            const double differences[4] = {left[k], left[k + 1], bottom[k], top[k]};
                            double corners[4], squares = 0.0;
                            cornerSlopes(corners, simulation->slopes[0] + below, left, simulation->slopes[0] + above, bottom, top, k);
                            for (int l = 0; l < 4; l++) squares += irregular->neighbor_coefficients[l] * differences[l] * differences[l] + irregular->corner_coefficients[l] * corners[l] * corners[l];
                            sum += simulation->mass[irregular->cell] * (0.5 * v[k] * v[k] + 0.25 * squares);
                        }
                    }
                    energies[end] = kinetic[end] + sum * simulation->cell_size * simulation->cell_size;
                    double electric, magnetic, other_electric, other_magnetic;
                    simulationFieldEnergy(simulation, pool, core_count, &electric, &magnetic);
                    simulationFieldEnergy(simulation, pool, 3, &other_electric, &other_magnetic);
                    check(fabs(kinetic[end] + electric + magnetic - energies[end]) < 1e-5 * energies[end], "the energy of the fields is not right");
                    check(electric == other_electric && magnetic == other_magnetic, "the energy of the fields depends on the number of threads");
                }
                changes[i] = fabs(energies[1] - energies[0]);
                moved[i] = fabs(kinetic[1] - kinetic[0]);
            }
            printf("dynamic charges %s: their energy changes %.4f, the total %.1e and %.1e\n", test == 0 ? "alone" : test == 1 ? "and a conductor" : test == 2 ? "and glass" : "with relativity", moved[1], changes[0], changes[1]);
            check(moved[1] > 1e-3 && changes[1] < 5e-3 * moved[1] && changes[0] < 1e-2 * moved[0], "dynamic charges and the waves don't keep their energy");
        }

        // One that leaves through an absorbing edge stops pulling the other one
        {
            arena.used = charges_start;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            Motion motions[2] = {{{0.8, 0.0}}, {}};
            motions[0].free_mass = 100.0, motions[1].free_mass = 1.0;
            sceneAddCharge(scene, {0.3, 0.1}, 0.06, 0.5, motions[0]);
            sceneAddCharge(scene, {-0.3, 0.0}, 0.06, 0.5, motions[1]);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128, core_count, error, sizeof(error))) fatalError("%s", error);
            simulationAdvance(simulation, pool, core_count, simulation->time_step, 1, INFINITY);
            const double first_force = hypot(simulation->charges[1].force.x, simulation->charges[1].force.y);
            while (simulation->time < 4.0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 100, INFINITY);
            const double last_force = hypot(simulation->charges[1].force.x, simulation->charges[1].force.y);
            printf("a charge pushes another one with %.4f, and %.4f after leaving\n", first_force, last_force);
            check(last_force < 0.05 * first_force && simulation->charges[0].presence == 0.0 && simulation->faded_charge_count == 0, "a charge that has left goes on pushing");
        }

        // When a charge goes away nothing stays where it was. What is inside of each square between four centers of cells, from the field in its sides. The second one has a path
        for (int test = 0; test < 2; test++) {
            arena.used = charges_start;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            Motion motion = {{0.4, 0.2}};
            motion.free_mass = test == 0 ? 1e6 : 0.0;
            const double radius = 0.05, charge = 0.5;
            sceneAddCharge(scene, {-0.4, 0.1}, radius, charge, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128, core_count, error, sizeof(error))) fatalError("%s", error);
            while (simulation->time < 2.0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1000, 0.0);
            double left_there = 0.0;
            for (int cell = 0; cell < 128 * 128; cell++) {
                const double x = -1.0 + (cell % 128) * simulation->cell_size, y = -1.0 + (cell / 128) * simulation->cell_size;
                if (hypot(x + 0.4, y - 0.1) > 5.0 * radius) continue;
                const int i = simulationCell(simulation, cell % 128, cell / 128);
                const double flux = (double)simulation->slopes[1][i] - (double)simulation->slopes[1][i - 1] - (double)simulation->slopes[0][i] + (double)simulation->slopes[0][i - simulation->stride];
                left_there += fabs(flux) * sqrt(simulation->regular_coefficient) * simulation->cell_size / charge;
            }
            printf("a charge that goes away %sleaves %.1e of it\n", test == 0 ? "" : "along a path ", left_there);
            check(left_there < 1e-3, "a charge leaves something where it starts");
        }

        // Thousands of them, that go through the edges. What decides the time between two pushes only looks for the close ones: here are all the pairs.
        // And the lists of the rows have the same with any number of threads
        for (int is_periodic = 0; is_periodic < 2; is_periodic++) {
            arena.used = charges_start;
            emptyScene(scene, {is_periodic ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING});
            for (int i = 0; i < 2; i++) {
                sceneAddCharge(scene, {0.9 + 0.002 * i, -0.98}, i == 0 ? 0.1 : 0.09, 0.0005, {});
                scene->pulses[i].motion.velocity = {i == 0 ? 0.7 : -0.5, 0.3};
                scene->pulses[i].motion.free_mass = 0.0005;
                scene->pulses[i].repeater = {{0.004, 0.0}, 50, {0.0, 0.08}, 25, PATTERN_GRID, 0.5, i + 1};
            }
            static Real slopes[2][130 * 130];
            const size_t many_start = arena.used;
            for (int run = 0; run < 2; run++) {
                arena.used = many_start;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128, core_count, error, sizeof(error))) fatalError("%s", error);
                check(simulation->charge_count == 2500, "there are not as many charges as in the scene");
                double largest = 0.0;
                for (int i = 0; i < simulation->charge_count && run == 0; i++) {
                    const Charge* charge = &simulation->charges[i];
                    double sum = 0.0;
                    for (int j = 0; j < simulation->charge_count; j++) {
                        const Charge* other = &simulation->charges[j];
                        double x = fabs(charge->position.x - other->position.x), y = fabs(charge->position.y - other->position.y);
                        if (is_periodic) x = fabs(x - 2.0 * floor(0.5 * x + 0.5)), y = fabs(y - 2.0 * floor(0.5 * y + 0.5));
                        const double square_radius = charge->radius * charge->radius + other->radius * other->radius;
                        if (x * x + y * y < 12.0 * square_radius) sum += other->charge * other->charge / other->motion.free_mass * exp(-(x * x + y * y) / square_radius) / (M_PI * square_radius);
                    }
                    largest = fmax(largest, sum);
                }
                if (run == 0) check(largest > 0.0 && fabs(simulation->max_plasma_stiffness / largest - 1.0) < 1e-4, "the density of many charges is not right");
                if (run == 0) printf("2500 charges, %s: stiffness %.6f, from all the pairs %.6f\n", is_periodic ? "periodic" : "absorbing", simulation->max_plasma_stiffness, largest);
                for (int steps = 0; steps < 48;) steps += simulationAdvance(simulation, pool, run == 0 ? 1 : core_count, simulation->time_step, 48 - steps, INFINITY);
                bool is_equal = true;
                for (int i = 0; i < 128 * 128; i++) for (int k = 0; k < 2; k++) {
                    const Real value = simulation->slopes[k][simulationCell(simulation, i % 128, i / 128)];
                    if (run == 0) slopes[k][i] = value;
                    else is_equal = is_equal && slopes[k][i] == value && isfinite(value);
                }
                check(is_equal, "many charges are not the same with other threads");
                Vector2 position, velocity;
                check(simulationFreeCharge(simulation, 1, 1249, &position, &velocity) && !simulationFreeCharge(simulation, 1, 1250, &position, &velocity) && !simulationFreeCharge(simulation, 2, 0, &position, &velocity), "the last charge is not found");
            }
        }

        // With many charges in a periodic domain the start does not add the field of each one. It has to have their charge in each square between four
        // centers of cells, no forces and no average
        {
            arena.used = charges_start;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int n = 128, groups = 4, copies = 6, count = groups * copies;
            for (int i = 0; i < groups; i++) {
                sceneAddCharge(scene, {-0.97 + 0.07 * i, 0.9 * sin(1.7 * i)}, 0.05 + 0.01 * i, i % 2 == 0 ? 0.3 : -0.2, {});
                scene->pulses[i].repeater = {{0.31, 0.03}, copies};
            }
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, core_count, error, sizeof(error))) fatalError("%s", error);
            double charge_error = 0.0, force = 0.0, largest = 0.0, sums[2] = {};
            const double size = simulation->cell_size;
            for (int cell = 0; cell < n * n; cell++) {
                const int column = cell % n, row = cell / n, i = simulationCell(simulation, column, row);
                const int before = simulationCell(simulation, (column + n - 1) % n, row), below = simulationCell(simulation, column, (row + n - 1) % n);
                const int after = simulationCell(simulation, (column + 1) % n, row), above = simulationCell(simulation, column, (row + 1) % n);
                const Real* const* slopes = simulation->slopes;
                const double flux = (double)slopes[1][i] - (double)slopes[1][before] - (double)slopes[0][i] + (double)slopes[0][below];
                double charge = -0.1 * (count / 2) / (n * n); // what is spread everywhere
                for (int k = 0; k < count; k++) {
                    const Pulse* pulse = &scene->pulses[k / copies];
                    const double high[2] = {-1.0 + (column + 0.5) * size, -1.0 + (row + 0.5) * size}, center[2] = {pulse->center.x + 0.31 * (k % copies), pulse->center.y + 0.03 * (k % copies)};
                    double parts[2] = {};
                    for (int axis = 0; axis < 2; axis++) for (int copy = -1; copy <= 1; copy++) {
                        const double distance = high[axis] - center[axis] + 2.0 * copy;
                        parts[axis] += 0.5 * (erf(distance / pulse->radius) - erf((distance - size) / pulse->radius));
                    }
                    charge += pulse->height * parts[0] * parts[1];
                }
                charge_error = fmax(charge_error, fabs(flux * sqrt(simulation->regular_coefficient) * size - charge));
                force = fmax(force, fabs((double)slopes[0][after] - (double)slopes[0][i] + (double)slopes[1][above] - (double)slopes[1][i]));
                for (int k = 0; k < 2; k++) sums[k] += (double)slopes[k][i] / (n * n), largest = fmax(largest, fabs((double)slopes[k][i]));
            }
            printf("static field of %d charges: charge of each square to %.1e, forces %.1e and averages %.1e %.1e of the largest slope\n", count, charge_error, force / largest, sums[0] / largest, sums[1] / largest);
            check(charge_error < 1e-7 && force < 1e-4 * largest && hypot(sums[0], sums[1]) < 1e-5 * largest, "the static field of many charges is not right");
        }

        // The time between two pushes depends on the density where they are, and not on how many there are far away. It follows them when they get closer
        {
            int intervals[3], last_interval = 0;
            Vector2 positions[2][2];
            for (int i = 0; i < 3; i++) {
                arena.used = charges_start;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                Motion motion = {};
                motion.free_mass = 0.005;
                sceneAddCharge(scene, {-0.9, -0.9}, 0.08, 0.1, motion);
                scene->pulses[0].repeater = {{i == 0 ? 0.2 : 0.02, 0.0}, i == 2 ? 1 : 10, {0.0, i == 0 ? 0.2 : 0.02}, i == 2 ? 0 : 10};
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 256, core_count, error, sizeof(error))) fatalError("%s", error);
                intervals[i] = simulation->push_interval;
            }
            for (int i = 0; i < 2; i++) {
                arena.used = charges_start;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                Motion motion = {};
                motion.free_mass = 0.004;
                sceneAddCharge(scene, {0.0, 0.0}, 0.08, 6.4, {});
                sceneAddCharge(scene, {-0.7, -0.7}, 0.08, -0.1, motion);
                scene->pulses[1].repeater = {{0.2, 0.0}, 8, {0.0, 0.2}, 8};
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 256, core_count, error, sizeof(error))) fatalError("%s", error);
                const int first_interval = simulation->push_interval, total_steps = 200;
                last_interval = first_interval;
                for (int step = 0; step < total_steps;) {
                    step += simulationAdvance(simulation, pool, i == 0 ? 1 : core_count, simulation->time_step, i == 0 || total_steps - step < 7 ? total_steps - step : 7, INFINITY);
                    last_interval = simulation->push_interval < last_interval ? simulation->push_interval : last_interval;
                }
                for (int j = 0; j < 2; j++) positions[i][j] = simulation->charges[20 * j].position;
                if (i == 1) printf("steps between two pushes: %d far away, %d together, %d alone. When they get closer from %d to %d\n", intervals[0], intervals[1], intervals[2], first_interval, last_interval);
                check(i == 0 || last_interval < first_interval, "the pushes don't follow the density");
            }
            check(intervals[0] == intervals[2] && intervals[1] < intervals[0], "the pushes depend on the charges that are far away");
            check(memcmp(positions[0], positions[1], sizeof(positions[0])) == 0, "pushes that change depend on the threads or the calls");
        }

        // At constant velocity it doesn't depend on the threads nor on the calls, and against pushing them in all the steps the error is of
        // order 2 in the interval
        for (int test = 0; test < 3; test++) {
            uint64_t hashes[5];
            Vector2 positions[5]; // every step, 12, 12 in another way, 6 and 3
            for (int i = 0; i < 5; i++) {
                const int thread_count = i == 1 ? 1 : core_count, call_steps[] = {240, 240, 5, 240, 240}, total_steps = 240;
                arena.used = charges_start;
                emptyScene(scene, {test == 0 ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING});
                const int wall = sceneAddBoundaryCondition(scene, {test == 2 ? BOUNDARY_DIRICHLET : BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
                Motion motions[3] = {{{0.9, 0.7}}, {{0.1, 0.3}}, {{-0.6, 0.0}}};
                for (Motion& motion : motions) motion.free_mass = 0.5;
                sceneAddCharge(scene, {0.75, 0.8}, 0.06, 0.6, motions[0]);
                sceneAddCharge(scene, {-0.3, 0.2}, 0.06, -0.6, motions[1]);
                sceneAddCharge(scene, {-0.2, 0.25}, 0.07, 0.4, motions[2]);
                sceneAddCharge(scene, {0.1, -0.7}, 0.06, 0.5, {{0.3, 0.0}});
                sceneAddCircle(scene, SHAPE_LENS, wall, {0.2, -0.1}, 0.4);
                scene->shapes[0].slope_ratio = 2.25;
                sceneAddRectangle(scene, SHAPE_OBSTACLE, wall, {{-0.6, -0.3}, 0.1, 0.8, 20.0});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 160, core_count, error, sizeof(error))) fatalError("%s", error);
                simulation->charge_method = i == 0 ? CHARGES_SINGLE_STEPS : CHARGES_CONSTANT_VELOCITY;
                simulation->push_interval = i < 3 ? 12 : i == 3 ? 6 : 3;
                simulation->has_fixed_push_interval = true;
                for (int step = 0; step < total_steps;) step += simulationAdvance(simulation, pool, thread_count, simulation->time_step, call_steps[i] < total_steps - step ? call_steps[i] : total_steps - step, INFINITY);
                uint64_t hash = 14695981039346656037u;
                for (int cell = 0; cell < 160 * 160; cell++) {
                    const int grid_cell = simulationCell(simulation, cell % 160, cell / 160);
                    const Real values[3] = {simulation->fields.velocity[grid_cell], simulation->slopes[0][grid_cell], simulation->slopes[1][grid_cell]};
                    for (Real value : values) {
                        uint64_t bits = 0;
                        memcpy(&bits, &value, sizeof(value));
                        hash = (hash ^ bits) * 1099511628211u;
                    }
                }
                hashes[i] = hash;
                positions[i] = simulation->charges[1].position;
            }
            double errors[3];
            for (int i = 0; i < 3; i++) errors[i] = hypot(positions[2 + i].x - positions[0].x, positions[2 + i].y - positions[0].y);
            printf("charges pushed every 12, 6 and 3 steps, difference with all of them: %.1e %.1e %.1e\n", errors[0], errors[1], errors[2]);
            check(hashes[2] == hashes[1], "charges at constant velocity depend on the threads or the calls");
            check(errors[0] < 1e-2 && errors[0] > 2.5 * errors[1] && errors[0] > 10.0 * errors[2], "charges at constant velocity don't converge");
        }

        // It doesn't depend on the threads, nor on how many steps are asked for each time, with everything together
        for (int i_test = 0; i_test < (MOVING_SHAPES_ENABLED ? 6 : 4); i_test++) {
            const int test = i_test / 2; // the odd ones have dynamic charges
            emptyScene(scene, {test == 0 ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING});
            const int condition = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            sceneAddCharge(scene, {0.7, 0.8}, 0.05, 1.0, {{0.9, 0.7}, 0.0, 0.0, {}, 0.0});
            sceneAddCharge(scene, {-0.3, 0.2}, 0.04, -1.0, {{}, 0.0, 200.0, {0.3, 0.1}, 0.0});
            sceneAddCharge(scene, {0.1, -0.8}, 0.06, 0.5, {{0.0, 0.8}, 8.0, 0.0, {}, 0.0});
            scene->pulses[2].repeater = {{0.25, 0.0}, 3};
            if (i_test % 2 == 1) scene->pulses[0].motion.free_mass = 0.5, scene->pulses[2].motion.free_mass = 0.1, scene->pulses[2].motion.angular_frequency = 0.0;
            sceneAddCircle(scene, SHAPE_LENS, condition, {0.2, -0.1}, 0.4);
            scene->shapes[0].slope_ratio = test == 1 ? 1.0 : 2.25;
            sceneAddRectangle(scene, SHAPE_OBSTACLE, condition, {{-0.6, -0.3}, 0.1, 0.8, 20.0});
            if (test == 2) scene->shapes[1].motion = {{0.2, 0.1}, 1.0, 0.0, {}, 0.0};
            const int thread_counts[] = {1, 3, 8, 16}, call_steps[] = {1, 7, 2, 50}, n = 96, total_steps = 300;
            uint64_t expected = 0;
            for (int i = 0; i < 4; i++) {
                arena.used = charges_start;
                scratch.used = 0;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, thread_counts[i], scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                simulation->uses_avx2 = simulation->uses_avx2 && i > 0;
                simulation->steps_per_pass = 1 + 5 * i;
                for (int step = 0; step < total_steps;) step += simulationAdvance(simulation, pool, thread_counts[i], simulation->time_step, call_steps[i] < total_steps - step ? call_steps[i] : total_steps - step, INFINITY);
                uint64_t hash = 14695981039346656037u;
                double max_height = 0.0;
                for (int cell = 0; cell < n * n; cell++) {
                    const int grid_cell = simulationCell(simulation, cell % n, cell / n);
                    const Real values[4] = {simulation->fields.displacement[grid_cell], simulation->fields.velocity[grid_cell], simulation->slopes[0][grid_cell], simulation->slopes[1][grid_cell]};
                    for (Real value : values) {
                        uint64_t bits = 0;
                        memcpy(&bits, &value, sizeof(value));
                        hash = (hash ^ bits) * 1099511628211u;
                    }
                    if (!(fabs(values[1]) <= max_height)) max_height = fabs(values[1]);
                }
                for (int c = 0; c < simulation->charge_count; c++) {
                    uint64_t bits[2];
                    memcpy(bits, &simulation->charges[c].position, sizeof(bits));
                    hash = ((hash ^ bits[0]) * 1099511628211u ^ bits[1]) * 1099511628211u;
                }
                if (i == 0) expected = hash;
                check(hash == expected, "with charges the result depends on the threads or the calls");
                check(max_height > 0.1 && max_height < 20.0, "the field of the charges grows");
            }
        }
        arena.used = charges_start;
    }

    // Motions in the editor and in the files
    {
        printf("\nmotions\n");
        arena.used = arena_start;
        scratch.used = 0;
        Scene* scenes = memoryArenaPushArray<Scene>(&arena, 4);
        const Motion motions[4] = {{{0.1, -0.2}, 0.0, 0.0, {}, 1234.5}, {{0.0, 0.3}, 1.7, 0.0, {}}, {{0.0, 0.0}, 0.0, 12.3, {}}, {{-0.05, 0.01}, 0.7, -20.0, {0.1, 1.0 / 3.0}}};
        emptyScene(&scenes[0], {BOUNDARY_NEUMANN});
        sceneAddCircle(&scenes[0], SHAPE_OBSTACLE, 0, {0.2, 0.1}, 0.1);
        sceneAddRectangle(&scenes[0], SHAPE_CONTAINER, 0, {{0.0, 0.0}, 1.0, 1.5, 20.0});
        sceneAddMirror(&scenes[0], SHAPE_OBSTACLE, 0, {{-0.3, 0.2}, 0.3, 0.6, 0.05, 35.0});
        sceneAddGrating(&scenes[0], SHAPE_OBSTACLE, 0, {{0.3, -0.2}, 3, 0.05, 0.15, 0.8, 0.04, 10.0});
        for (int i = 0; i < 4; i++) scenes[0].shapes[i].motion = motions[i];
        char path[64];
        snprintf(path, sizeof(path), "/tmp/ondas_test_%d.scene", (int)getpid());
        const bool is_saved = sceneFileSave(&scenes[0], path, error, sizeof(error)) && sceneFileLoad(&scenes[1], path, &scratch, error, sizeof(error));
        remove(path);
        bool is_equal = is_saved;
        for (int i = 0; i < 4 && is_saved; i++) is_equal = is_equal && memcmp(&scenes[0].shapes[i].motion, &scenes[1].shapes[i].motion, sizeof(Motion)) == 0;
        check(is_equal, "a motion is not read as it was written");
        // Charges, and where the motions are not allowed
        {
            scenes[1] = scenes[0];
            sceneAddPulse(&scenes[1], {0.1, 0.2}, 0.1, 1.0);
            sceneAddCharge(&scenes[1], {-0.3, 1.0 / 3.0}, 0.03, -0.2, {{0.5, 1.7}, 0.0, 0.0, {}, 0.0});
            sceneAddCharge(&scenes[1], {0.3, -0.1}, 0.02, 0.4, {{0.1, 0.0}, 3.0, 120.0, {0.1, 0.2}, 0.0});
            scenes[1].pulses[2].repeater = {{0.1, 0.05}, 3};
            Motion dynamic = {{0.2, -0.1}};
            dynamic.free_mass = 1.0 / 7.0;
            sceneAddCharge(&scenes[1], {0.5, 0.1}, 0.02, 0.4, dynamic);
            const bool is_kept = sceneFileSave(&scenes[1], path, error, sizeof(error)) && sceneFileLoad(&scenes[2], path, &scratch, error, sizeof(error)) && memcmp(scenes[1].pulses, scenes[2].pulses, sizeof(scenes[1].pulses)) == 0;
            remove(path);
            check(is_kept, "a charge is not read as it was written");
            for (int i = 0; i < 10; i++) {
                scenes[2] = scenes[1];
                if (i == 0) scenes[2].pulses[0].motion.velocity.x = 0.1; // not a charge
                if (i == 1) scenes[2].pulses[1].motion.velocity.x = 10.1;
                if (i == 2) scenes[2].pulses[1].motion.free_density = 100.0;
                if (i == 3) scenes[2].pulses[2].motion.angular_velocity = NAN;
                if (i == 4) scenes[2].pulses[2].angular_frequency = 10.0;
                if (i == 5) scenes[2].pulses[3].motion.free_mass = -1.0;
                if (i == 6) scenes[2].pulses[3].motion.free_mass = NAN;
                if (i == 7) scenes[2].pulses[3].motion.angular_velocity = 10.0;
                if (i == 8) scenes[2].pulses[0].motion.free_mass = 1.0; // not a charge
                if (i == 9) scenes[2].shapes[0].motion.free_mass = 1.0;
                check(!sceneValidate(&scenes[2], error, sizeof(error)), "a wrong charge is accepted");
            }
            // With relativity only the dynamic ones have to be slower than light
            scenes[2] = scenes[1];
            scenes[2].charges_are_relativistic = 1;
            scenes[2].pulses[1].motion.velocity.x = 1.5;
            const bool is_valid = sceneValidate(&scenes[2], error, sizeof(error));
            const bool is_option_kept = sceneFileSave(&scenes[2], path, error, sizeof(error)) && sceneFileLoad(&scenes[3], path, &scratch, error, sizeof(error)) && scenes[3].charges_are_relativistic == 1;
            remove(path);
            scenes[2].pulses[3].motion.velocity = {0.8, 0.61};
            check(is_valid && is_option_kept && !sceneValidate(&scenes[2], error, sizeof(error)), "the option of relativity is not right");
            // The collision core, that is not written when it does nothing
            scenes[2] = scenes[1];
            for (int i = 0; i < 4; i++) {
                const double cores[] = {0.3, 1.0, MIN_COLLISION_CORE, 0.0};
                scenes[2].collision_core = cores[i];
                const bool is_kept = sceneValidate(&scenes[2], error, sizeof(error)) && sceneFileSave(&scenes[2], path, error, sizeof(error)) && sceneFileLoad(&scenes[3], path, &scratch, error, sizeof(error));
                check(is_kept && scenes[3].collision_core == (cores[i] == 1.0 ? 0.0 : cores[i]), "the collision core is not kept in the file");
                remove(path);
            }
            for (int i = 0; i < 4; i++) {
                const double cores[] = {0.1, 1.1, -0.5, NAN};
                scenes[2].collision_core = cores[i];
                check(!sceneValidate(&scenes[2], error, sizeof(error)), "a wrong collision core is accepted");
            }
            // They turn and move with the rest
            scenes[2] = scenes[1];
            sceneRotateAndScaleItems(&scenes[2], {0, 4}, {0.0, 0.0}, 90.0, 1.0);
            const Pulse *pulse = &scenes[2].pulses[2], *original = &scenes[1].pulses[2];
            const Placement placement = motionPlacement(&pulse->motion, scenePulseCenter(pulse), 0.7), original_placement = motionPlacement(&original->motion, scenePulseCenter(original), 0.7);
            const Vector2 point = placementPoint(&placement, pulse->center), original_point = placementPoint(&original_placement, original->center);
            check(hypot(point.x + original_point.y, point.y - original_point.x) < 1e-12, "the path of a charge does not turn with it");
            const Placement later = motionPlacement(&original->motion, scenePulseCenter(original), 0.7 + 1e-6);
            const Vector2 velocity = placementVelocity(&original_placement, original->center), later_point = placementPoint(&later, original->center);
            check(hypot((later_point.x - original_point.x) / 1e-6 - velocity.x, (later_point.y - original_point.y) / 1e-6 - velocity.y) < 1e-4, "the velocity of a charge is not the one of its path");
        }
        for (int i = 0; i < 4; i++) {
            scenes[1] = scenes[0];
            Motion* motion = &scenes[1].shapes[0].motion;
            if (i == 0) motion->free_density = -1.0;
            if (i == 1) motion->free_density = NAN;
            if (i == 2) motion->angular_velocity = 10.0;
            if (i == 3) motion->angular_frequency = 1.0;
            check(sceneValidate(&scenes[0], error, sizeof(error)) && !sceneValidate(&scenes[1], error, sizeof(error)), "a wrong motion of something pushed by the waves is accepted");
        }

        // Moving, rotating and resizing the scene takes the paths with it: they end in the same place of the shape
        double max_error = 0.0;
        scenes[1] = scenes[0];
        const Vector2 center = {0.3, -0.4}, move = {0.11, 0.07};
        const double rotation = 50.0, scale = 1.3, c = scale * cos(rotation * M_PI / 180.0), d = scale * sin(rotation * M_PI / 180.0);
        sceneRotateAndScaleItems(&scenes[1], {15, 0}, center, rotation, scale);
        sceneTranslateItems(&scenes[1], {15, 0}, move);
        for (int i = 0; i < 4; i++) {
            const Placement before = motionPlacement(&scenes[0].shapes[i].motion, sceneShapeCenter(&scenes[0], i), 0.8), after = motionPlacement(&scenes[1].shapes[i].motion, sceneShapeCenter(&scenes[1], i), 0.8);
            const double x = before.center.x - center.x, y = before.center.y - center.y;
            max_error = fmax(max_error, hypot(center.x + c * x - d * y + move.x - after.center.x, center.y + d * x + c * y + move.y - after.center.y));
            max_error = fmax(max_error, hypot(c * before.offset.x - d * before.offset.y - scale * after.offset.x, d * before.offset.x + c * before.offset.y - scale * after.offset.y));
        }
        printf("paths after moving, rotating and resizing them: %.1e\n", max_error);
        check(max_error < 1e-12, "a path does not go with its shape");

        // The walls of a grating go on moving together when it is separated, and so do the copies in the clipboard
        SceneItems walls, pasted;
        scenes[1] = scenes[0];
        const Vector2 grating_center = sceneShapeCenter(&scenes[1], 3), turning_point = {grating_center.x + motions[3].center_offset.x, grating_center.y + motions[3].center_offset.y};
        check(sceneSeparateGrating(&scenes[1], 3, &walls) && scenes[1].shape_count == 7, "a moving grating is not separated");
        for (int i = 3; i < 7; i++) {
            const Vector2 wall_center = sceneShapeCenter(&scenes[1], i), offset = scenes[1].shapes[i].motion.center_offset;
            check(hypot(wall_center.x + offset.x - turning_point.x, wall_center.y + offset.y - turning_point.y) < 1e-12, "a wall turns around another point");
        }
        sceneCopyItems(&scenes[2], &scenes[0], {8, 0});
        check(scenePasteItems(&scenes[1], &scenes[2], {0.1, 0.0}, &pasted) && memcmp(&scenes[1].shapes[7].motion, &motions[3], sizeof(Motion)) == 0, "a copy has other motion");

        // The boundary that is drawn is the one of a shape in the new place, and it does not move without motion
        if (MOVING_SHAPES_ENABLED) {
        const int n = 96;
        emptyScene(&scenes[0], {BOUNDARY_NEUMANN});
        sceneAddCircle(&scenes[0], SHAPE_OBSTACLE, 0, {-0.3, 0.1}, 0.23);
        sceneAddRectangle(&scenes[0], SHAPE_OBSTACLE, 0, {{0.5, 0.2}, 0.2, 0.7, 0.0});
        scenes[0].shapes[0].motion.velocity = {0.2, 0.1};
        scenes[0].shapes[1].motion = {{0.0, 0.0}, 0.0, 20.0, {0.0, -0.1}};
        const int max_points = n * n;
        int* vertices[2];
        Vector2* offsets[2];
        int counts[2];
        for (int i = 0; i < 2; i++) {
            vertices[i] = memoryArenaPushArray<int>(&arena, max_points);
            offsets[i] = memoryArenaPushArray<Vector2>(&arena, max_points);
        }
        const size_t simulation_start = arena.used;
        if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, &scenes[0], n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
        const int start_count = simulationBoundaryVertices(simulation, &scratch, n, vertices[0], offsets[0]);
        simulationAdvance(simulation, pool, core_count, simulation->time_step, 60, INFINITY);
        simulationUpdateBoundaryPoints(simulation);
        counts[0] = simulationBoundaryVertices(simulation, &scratch, n, vertices[0], offsets[0]);
        const double time = simulation->wall_time;
        scenes[1] = scenes[0];
        for (int i = 0; i < 2; i++) scenes[1].shapes[i].motion = {};
        sceneTranslateShape(&scenes[1], 0, {0.2 * time, 0.1 * time});
        sceneRotateAndScaleShape(&scenes[1], 1, {0.5, 0.1}, 20.0 * time, 1.0);
        arena.used = simulation_start;
        scratch.used = 0;
        if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, &scenes[1], n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
        counts[1] = simulationBoundaryVertices(simulation, &scratch, n, vertices[1], offsets[1]);
        double square_sum = 0.0;
        int common_count = 0;
        for (int i = 0, j = 0; i < counts[0] && j < counts[1];) {
            if (vertices[0][i] == vertices[1][j]) {
                square_sum += pow(offsets[0][i].x - offsets[1][j].x, 2.0) + pow(offsets[0][i].y - offsets[1][j].y, 2.0);
                common_count++;
                i++, j++;
            } else if (vertices[0][i] < vertices[1][j]) i++;
            else j++;
        }
        printf("boundary drawn after moving: %d, %d and %d vertices, rms distance %.1e\n", start_count, counts[0], counts[1], sqrt(square_sum / common_count));
        check(start_count > 100 && abs(counts[0] - counts[1]) <= 2 && common_count >= counts[1] - 2 && sqrt(square_sum / common_count) < 0.01, "the boundary that is drawn is not where the shape is");
        }
        scratch.used = 0;
    }

    // The lines of the electric field and the potential, against exact solutions
    {
        Potential* potential = memoryArenaPushArray<Potential>(&arena, 1);
        potentialInitialize(potential, &arena);
        ElectricLines* lines = memoryArenaPushArray<ElectricLines>(&arena, 1);
        electricLinesInitialize(lines, &arena, max_cells, max_cells, MAX_THREADS);
        uint16_t* phases[2];
        for (uint16_t*& values : phases) values = memoryArenaPushArray<uint16_t>(&arena, 2 * (size_t)max_cells * max_cells + MAX_LINE_TILES * MAX_LINE_TILES * sizeof(LineTile) / sizeof(uint16_t));
        const size_t lines_start = arena.used;
        // Two charges of different sign, one moving. The stream function of each one at rest is the angle around it. With an obstacle only the values around both are checked
        for (int test = 0; test < 3; test++) {
            const int n = max_cells, vertices_per_side = test == 1 ? n / 2 : n;
            arena.used = lines_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            scene->wave_speed = 1.7;
            const Vector2 places[2] = {{-0.313, 0.021}, {0.287, -0.154}};
            const double charges[2] = {0.6, -0.3}, radius = 0.06;
            for (int i = 0; i < 2; i++) sceneAddCharge(scene, places[i], radius, charges[i], {});
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            if (test == 2) simulationAdvance(simulation, pool, core_count, simulation->time_step, 40, INFINITY); // nothing should change
            electricLinesStart(lines, &scratch, simulation);
            electricLinesUpdate(lines, pool, core_count, simulation, vertices_per_side);
            const double spacing = electricLinesSpacing(lines, simulation, 10.0);
            check(fabs(spacing - 0.06) < 1e-12, "the charges don't have a whole number of lines");
            electricLinesWritePhases(lines, pool, core_count, simulation, spacing, phases[0], vertices_per_side);
            electricLinesUpdate(lines, pool, 1, simulation, vertices_per_side);
            electricLinesWritePhases(lines, pool, 1, simulation, spacing, phases[1], vertices_per_side);
            double sine = 0.0, cosine = 0.0, max_error = 0.0, square_sum = 0.0, max_change = 0.0;
            int count = 0;
            for (int pass = 0; pass < 2; pass++) {
                for (int vertex = 0; vertex < vertices_per_side * vertices_per_side; vertex++) {
                    const double x = (linePhaseCell(vertex % vertices_per_side, n / vertices_per_side) + 0.5) * 2.0 / n - 1.0, y = (linePhaseCell(vertex / vertices_per_side, n / vertices_per_side) + 0.5) * 2.0 / n - 1.0;
                    double exact = 0.0, closest = INFINITY;
                    for (int i = 0; i < 2; i++) {
                        exact += charges[i] / spacing * atan2(y - places[i].y, x - places[i].x) / (2.0 * M_PI);
                        closest = fmin(closest, hypot(x - places[i].x, y - places[i].y));
                    }
                    if (closest < 6.0 / n) continue;
                    const double difference = phases[0][2 * vertex] / 65535.0 - exact;
                    if (pass == 0) { // the average, as an angle
                        sine += sin(2.0 * M_PI * difference);
                        cosine += cos(2.0 * M_PI * difference);
                        continue;
                    }
                    const double left = difference - atan2(sine, cosine) / (2.0 * M_PI), error = fabs(left - round(left)), change = (phases[0][2 * vertex] - phases[1][2 * vertex]) / 65535.0;
                    max_error = fmax(max_error, error);
                    square_sum += error * error;
                    max_change = fmax(max_change, fabs(change - round(change)));
                    count++;
                }
            }
            printf("electric field lines of two charges, %d cells per vertex%s: errors %.1e of their distance, rms %.1e, %.1e with other threads\n", n / vertices_per_side, test == 2 ? ", after some steps" : "", max_error, sqrt(square_sum / count), max_change);
            check(max_error < 0.05 && sqrt(square_sum / count) < 0.01 && max_change < 2e-3, "the lines of the electric field are not where they should");
        }
        // In a circuit the current ends up being constant, with a magnetic field inside that doesn't go away. Then the lines have to be still, and as close as before
        {
            arena.used = lines_start;
            scratch.used = 0;
            const int n = max_cells < 128 ? max_cells : 128;
            if (!sceneFileLoad(scene, "scenes/circuits/battery_and_resistor.scene", &scratch, error, sizeof(error))) fatalError("%s", error);
            scratch.used = 0;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            electricLinesStart(lines, &scratch, simulation);
            double spacings[2];
            for (int i = 0; i < 2; i++) {
                while (simulation->time < (i == 0 ? 35.0 : 45.0)) {
                    simulationAdvance(simulation, pool, core_count, simulation->time_step, 16, INFINITY);
                    electricLinesUpdate(lines, pool, core_count, simulation, n);
                }
                spacings[i] = electricLinesSpacing(lines, simulation, 16.0);
                electricLinesWritePhases(lines, pool, core_count, simulation, spacings[i], phases[i], n);
            }
            double max_change = 0.0;
            for (int cell = 0; cell < n * n; cell++) {
                if (phases[0][2 * cell] == INVALID_PHASE || phases[1][2 * cell] == INVALID_PHASE) continue;
                const double change = (phases[1][2 * cell] - phases[0][2 * cell]) / 65535.0;
                max_change = fmax(max_change, fabs(change - round(change)));
            }
            printf("electric field lines of a circuit: distance %.3f and %.3f, they move %.1e of it in 10 units of time\n", spacings[0], spacings[1], max_change);
            check(spacings[0] == spacings[1] && spacings[0] < 0.3 && max_change < 0.05, "the lines of a circuit with a constant current are not still");
        }
        // Without charges, the integral of the magnetic field
        {
            arena.used = lines_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_NEUMANN});
            sceneAddCircle(scene, SHAPE_OBSTACLE, scene->edge_conditions[0], {0.1, 0.05}, 0.3);
            sceneAddPulse(scene, {-0.5, -0.2}, 0.12, 1.0);
            const int n = max_cells;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            electricLinesStart(lines, &scratch, simulation);
            double* integrals = memoryArenaPushArray<double>(&arena, (size_t)n * n);
            electricLinesUpdate(lines, pool, core_count, simulation, n);
            for (int step = 0; step < 200; step++) {
                for (int side = 0; side < 2; side++) { // trapezoids
                    for (int cell = 0; cell < n * n; cell++) integrals[cell] += 0.5 * simulation->time_step * (double)simulationWave(simulation)[simulationCell(simulation, cell % n, cell / n)];
                    if (side == 0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1, INFINITY);
                }
                electricLinesUpdate(lines, pool, core_count, simulation, n);
            }
            const double spacing = electricLinesSpacing(lines, simulation, 16.0);
            electricLinesWritePhases(lines, pool, core_count, simulation, spacing, phases[0], n);
            const double scale = sqrt(simulation->regular_coefficient) * simulation->cell_size / spacing;
            double first = NAN, max_error = 0.0, lowest = INFINITY, highest = -INFINITY;
            for (int cell = 0; cell < n * n; cell++) {
                if (phases[0][2 * cell] == INVALID_PHASE) continue;
                const double value = scale * integrals[cell], difference = phases[0][2 * cell] / 65535.0 - value;
                if (isnan(first)) first = difference;
                max_error = fmax(max_error, fabs(difference - first - round(difference - first)));
                lowest = fmin(lowest, value);
                highest = fmax(highest, value);
            }
            printf("electric field lines of a wave around an obstacle: %.1f lines, error %.1e of their distance\n", highest - lowest, max_error);
            check(max_error < 0.05 && highest - lowest > 3.0, "the lines of a wave are not the integral of the magnetic field");
        }
        // The potential of a charge alone, next to a round conductor, next to a round wall with a fixed value, and next to an edge that conducts
        for (int test = 0; test < 4; test++) {
            double errors[2];
            for (int i = 0; i < 2; i++) {
                const int n = max_cells / 2 << i;
                arena.used = lines_start;
                scratch.used = 0;
                emptyScene(scene, {test == 3 ? BOUNDARY_NEUMANN : BOUNDARY_ABSORBING});
                const double wall_radius = 0.1, distance = 0.25, radius = 0.05;
                const int wall = sceneAddBoundaryCondition(scene, {test == 1 ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET, 0.0, 0.0, 0.0, 0.0, "wall"});
                if (test == 1 || test == 2) sceneAddCircle(scene, SHAPE_OBSTACLE, wall, {0.0, 0.0}, wall_radius);
                const Vector2 position = {distance, test == 3 ? -0.8 : 0.0};
                sceneAddCharge(scene, position, radius, 1.0, {});
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                potentialStart(potential, &scratch, pool, core_count, simulation, scene);
                potentialUpdate(potential, pool, core_count, simulation);
                const int iteration_count = potential->iteration_count;
                double sum = 0.0, exact_sum = 0.0, mean = 0.0;
                int count = 0;
                for (int pass = 0; pass < 2; pass++) {
                    for (int sample = 0; sample < 64 * 64; sample++) {
                        const double x = (sample % 64 + 0.5) / 64.0 - 0.5, y = (sample / 64 + 0.5) / 64.0 - 0.5 + (test == 3 ? -0.5 : 0.0);
                        const double from_wall = hypot(x, y), from_charge = hypot(x - position.x, y - position.y);
                        if (from_charge < 3.5 * radius || (test > 0 && test < 3 && from_wall < 1.15 * wall_radius)) continue;
                        double exact = -log(from_charge) / (2.0 * M_PI);
                        const double sign = test == 1 ? 1.0 : -1.0; // of the image in the inverse point, the one in the center is the opposite
                        if (test == 1 || test == 2) exact += sign * (log(hypot(x - wall_radius * wall_radius / distance, y)) - log(from_wall)) / (2.0 * M_PI);
                        if (test == 3) { // rows of images, close to enough
                            exact = 0.0;
                            for (int k = -60; k <= 60; k++) {
                                const double image_x = 4.0 * floor((k + 1) / 2.0) + (k % 2 ? 2.0 - 4.0 : 0.0) + (k % 2 ? 2.0 - position.x - 2.0 : position.x);
                                const double low = 0.25 * M_PI * (y - position.y), high = 0.25 * M_PI * (y + position.y - 2.0);
                                const double square = pow(sinh(0.25 * M_PI * (x - image_x)), 2.0);
                                exact += (k % 2 ? 1.0 : -1.0) * (log((square + pow(sin(low), 2.0)) / (square + pow(sin(high), 2.0)))) / (4.0 * M_PI);
                            }
                        }
                        const double value = potentialAt(potential, x, y);
                        if (pass == 0) {
                            mean += value - exact;
                            count++;
                        } else {
                            // A constant added changes nothing where no edge conducts
                            const double difference = value - exact - (test == 3 ? 0.0 : mean / count);
                            sum += difference * difference;
                            exact_sum += exact * exact;
                        }
                    }
                }
                errors[i] = sqrt(sum / exact_sum);
                // The same with other threads, and when nothing has changed it is already solved
                const size_t value_count = (size_t)(potential->side + 1) * (potential->side + 1);
                float* previous = memoryArenaPushArray<float>(&arena, value_count);
                potentialStart(potential, &scratch, pool, core_count, simulation, scene);
                potentialUpdate(potential, pool, core_count, simulation);
                memcpy(previous, potential->values, value_count * sizeof(float));
                potentialStart(potential, &scratch, pool, 3, simulation, scene);
                potentialUpdate(potential, pool, 3, simulation);
                check(memcmp(previous, potential->values, value_count * sizeof(float)) == 0, "the potential depends on the number of threads");
                potentialUpdate(potential, pool, core_count, simulation);
                check(iteration_count < 30 && potential->iteration_count <= 2, "the potential takes too many iterations");
                if (i == 1) printf("potential %s: errors %.1e %.1e, %d iterations\n", test == 0 ? "of a charge" : test == 1 ? "next to a conductor" : test == 2 ? "next to a wall with a fixed value" : "in a box that conducts", errors[0], errors[1], iteration_count);
            }
            check(errors[1] < (DEBUG_BUILD ? 0.03 : 0.02), "the potential is not the exact one");
        }
        arena.used = arena_start;
        scratch.used = 0;
    }

    // The potential, the lines and the heat of the lenses that conduct
    {
        arena.used = arena_start;
        scratch.used = 0;
        Potential* potential = memoryArenaPushArray<Potential>(&arena, 1);
        potentialInitialize(potential, &arena);
        ElectricLines* lines = memoryArenaPushArray<ElectricLines>(&arena, 1);
        electricLinesInitialize(lines, &arena, max_cells, max_cells, MAX_THREADS);
        uint16_t* phases[2];
        for (uint16_t*& values : phases) values = memoryArenaPushArray<uint16_t>(&arena, 2 * (size_t)max_cells * max_cells + MAX_LINE_TILES * MAX_LINE_TILES * sizeof(LineTile) / sizeof(uint16_t));
        float* field = memoryArenaPushArray<float>(&arena, 2 * (size_t)max_cells * max_cells);
        const size_t start = arena.used;
        // With edges that conduct, because the absorbing ones don't know the charge of what is inside. At the start with the charge in place, at the start without it, and some time later. At rest E is the slope of the potential, and the lines go along E
        for (int test = 0; test < 3; test++) {
            const int n = max_cells;
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_NEUMANN});
            const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            sceneAddCircle(scene, SHAPE_LENS, wall, {-0.1, 0.03}, 0.3);
            scene->shapes[0].slope_ratio = 3.0;
            scene->shapes[0].conductivity = 2.0;
            sceneAddCharge(scene, {0.4, 0.1}, 0.06, 1.0, {});
            scene->conductors_start_unscreened = test > 0;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            while (test == 2 && simulation->time < 40.0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1000, 0.0);
            potentialStart(potential, &scratch, pool, core_count, simulation, scene);
            potentialUpdate(potential, pool, core_count, simulation);
            electricLinesStart(lines, &scratch, simulation);
            for (int i = 0; i < 2; i++) {
                electricLinesUpdate(lines, pool, i == 0 ? core_count : 3, simulation, n);
                electricLinesWritePhases(lines, pool, i == 0 ? core_count : 3, simulation, 0.1, phases[i], n);
            }
            simulationElectricField(simulation, pool, core_count, field, n);
            const double size = simulation->cell_size;
            double square_sums[2] = {}, exact_sums[2] = {}, line_errors[2] = {}, line_sums[2] = {}, lowest = INFINITY, highest = -INFINITY, max_change = 0.0;
            for (int row = 2; row < n - 2; row++) {
                for (int column = 2; column < n - 2; column++) {
                    const double x = -1.0 + (column + 0.5) * size, y = -1.0 + (row + 0.5) * size, distance = hypot(x + 0.1, y - 0.03);
                    const int cell = row * n + column, side = distance < 0.3;
                    if (side) lowest = fmin(lowest, potentialAt(potential, x, y)), highest = fmax(highest, potentialAt(potential, x, y));
                    const double change = (phases[0][2 * cell] - phases[1][2 * cell]) / 65535.0;
                    max_change = fmax(max_change, fabs(change - round(change)));
                    if (fabs(distance - 0.3) < 3.0 * size) continue;
                    const Vector2 own = {field[2 * cell], field[2 * cell + 1]};
                    const double slope_x = (potentialAt(potential, x - size, y) - potentialAt(potential, x + size, y)) / (2.0 * size), slope_y = (potentialAt(potential, x, y - size) - potentialAt(potential, x, y + size)) / (2.0 * size);
                    square_sums[side] += pow(own.x - slope_x, 2.0) + pow(own.y - slope_y, 2.0);
                    exact_sums[side] += own.x * own.x + own.y * own.y;
                    // Inside of a charge the lines are of a point
                    if (hypot(x - 0.4, y - 0.1) < 0.2 || phases[0][2 * cell] == INVALID_PHASE || phases[0][2 * cell + 2] == INVALID_PHASE || phases[0][2 * (cell + n)] == INVALID_PHASE) continue;
                    double turn_x = (phases[0][2 * cell + 2] - phases[0][2 * cell]) / 65535.0, turn_y = (phases[0][2 * (cell + n)] - phases[0][2 * cell]) / 65535.0;
                    turn_x = 0.1 * (turn_x - round(turn_x)) / size, turn_y = 0.1 * (turn_y - round(turn_y)) / size;
                    // The stream function is D turned. At the middles of the faces
                    const double permittivity = side ? 3.0 : 1.0, exact_x = -0.5 * permittivity * (own.y + field[2 * cell + 3]), exact_y = 0.5 * permittivity * (own.x + field[2 * (cell + n)]);
                    line_errors[side] += pow(turn_x - exact_x, 2.0) + pow(turn_y - exact_y, 2.0);
                    line_sums[side] += exact_x * exact_x + exact_y * exact_y;
                }
            }
            const double errors[2] = {sqrt(square_sums[0] / exact_sums[0]), sqrt(square_sums[1] / exact_sums[0])}, lines_errors[2] = {sqrt(line_errors[0] / line_sums[0]), sqrt(line_errors[1] / line_sums[0])};
            printf("conductor %s: E against the potential %.1e, and %.1e inside, where it changes %.3f. Against the lines %.1e and %.1e, %.1e with other threads\n", test == 0 ? "with its charge in place" : test == 1 ? "without charge" : "that had none, after some time",
                errors[0], errors[1], highest - lowest, lines_errors[0], lines_errors[1], max_change);
            check(errors[0] < 0.02 && errors[1] < 0.02 && (test == 1 || highest - lowest < 0.01), "the potential of a conductor is not right");
            check(lines_errors[0] < 0.05 && lines_errors[1] < 0.05 && max_change < 2e-3, "the field lines of a conductor are not right");
        }
        // The heat is what the fields lose
        {
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            sceneAddCircle(scene, SHAPE_LENS, wall, {-0.1, 0.03}, 0.3);
            sceneAddRectangle(scene, SHAPE_LENS, wall, {{0.9, 0.3}, 0.5, 0.3, 20.0}); // through the edge
            for (int i = 0; i < 2; i++) scene->shapes[i].slope_ratio = 2.0, scene->shapes[i].conductivity = i == 0 ? 3.0 : 20.0;
            sceneAddPulse(scene, {0.3, -0.4}, 0.1, 1.0);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, max_cells / 2, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double heat = 0.0, first = 0.0, total = 0.0, power = 0.0;
            for (int step = 0; step <= 400; step++) {
                if (step > 0) simulationAdvance(simulation, pool, core_count, simulation->time_step, 1, INFINITY);
                const double previous = power;
                power = simulationHeatPower(simulation, pool, core_count);
                check(power == simulationHeatPower(simulation, pool, 3), "the heat depends on the number of threads");
                if (step > 0) heat += 0.5 * simulation->time_step * (previous + power);
                double electric, magnetic;
                simulationFieldEnergy(simulation, pool, core_count, &electric, &magnetic);
                total = electric + magnetic;
                if (step == 0) first = total;
            }
            printf("the fields lose %.5f of their energy of %.5f, and the heat is %.5f\n", first - total, first, heat);
            check(first - total > 0.2 * first && fabs(heat / (first - total) - 1.0) < (DEBUG_BUILD ? 0.04 : 0.015), "the heat is not what the fields lose");
        }
        // The maps of the current and of its work. The one of the charges is what they gain, and the one of the conductors is the heat
        float* maps[2];
        for (float*& values : maps) values = memoryArenaPushArray<float>(&arena, 2 * (size_t)max_cells * max_cells);
        const size_t maps_start = arena.used;
        double errors[2] = {};
        for (int test = 0; test < 4; test++) {
            // Dynamic charges with two resolutions, one that goes through a conductor, and only conductors
            const int n = test == 0 ? max_cells / 4 : max_cells / 2;
            arena.used = maps_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            Motion motions[2] = {};
            motions[0].velocity = {0.25, 0.1};
            motions[1].velocity = {-0.15, 0.05};
            if (test < 2) motions[0].free_mass = motions[1].free_mass = 0.5;
            for (int i = 0; i < 2 && test < 3; i++) sceneAddCharge(scene, i == 0 ? Vector2{-0.2, 0.05} : Vector2{0.9, 0.97}, 0.1, i == 0 ? 0.5 : -0.3, motions[i]); // one goes through the corner
            if (test >= 2) {
                sceneAddCircle(scene, SHAPE_LENS, wall, {-0.1, 0.03}, 0.3);
                scene->shapes[0].slope_ratio = 2.0;
                scene->shapes[0].conductivity = 3.0;
            }
            sceneAddPulse(scene, {0.3, -0.4}, 0.1, 1.0);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double work = 0.0, power = 0.0, first_kinetic = 0.0, kinetic = 0.0, scale = 0.0, current_error = 0.0, heat_error = 0.0;
            const int step_count = (int)ceil(1.0 / simulation->time_step);
            for (int step = 0; step <= step_count; step++) {
                if (step > 0) simulationAdvance(simulation, pool, core_count, 1.0 / step_count, 1, INFINITY);
                const double previous = power;
                simulationWriteQuantity(simulation, pool, core_count, QUANTITY_WORK, maps[0], 1.0f, maps[0], n, 0.0f);
                power = 0.0;
                for (int i = 0; i < n * n; i++) power += maps[0][i] * simulation->cell_size * simulation->cell_size;
                if (step > 0) work += 0.5 * (previous + power) / step_count;
                kinetic = 0.0;
                for (int i = 0; i < simulation->charge_count; i++) {
                    const Vector2 velocity = simulationProperVelocity(simulation, &simulation->charges[i]);
                    kinetic += 0.5 * simulation->charges[i].motion.free_mass * (velocity.x * velocity.x + velocity.y * velocity.y);
                }
                if (step == 0) first_kinetic = kinetic;
                scale = fmax(scale, fabs(kinetic - first_kinetic));
                if (test == 3) heat_error = fmax(heat_error, fabs(power / simulationHeatPower(simulation, pool, core_count) - 1.0) * (step > 20));
                if (step % 20 > 0) continue;
                simulationWriteQuantity(simulation, pool, 3, QUANTITY_WORK, maps[1], 1.0f, maps[1], n, 0.0f);
                check(memcmp(maps[0], maps[1], n * n * sizeof(float)) == 0, "the work depends on the number of threads");
                // J = sigma E in the centers that conduct, and the rest is the one of the charges
                simulationCurrent(simulation, pool, core_count, maps[0], n);
                simulationCurrent(simulation, pool, 3, maps[1], n);
                check(memcmp(maps[0], maps[1], 2 * n * n * sizeof(float)) == 0, "the current depends on the number of threads");
                simulationElectricField(simulation, pool, core_count, maps[1], n);
                Vector2 sum = {}, exact = {};
                for (int i = 0; i < n * n; i++) {
                    const double x = -1.0 + (i % n + 0.5) * simulation->cell_size, y = -1.0 + (i / n + 0.5) * simulation->cell_size, conductivity = test >= 2 && hypot(x + 0.1, y - 0.03) < 0.3 ? 3.0 : 0.0;
                    sum.x += (maps[0][2 * i] - conductivity * maps[1][2 * i]) * simulation->cell_size * simulation->cell_size;
                    sum.y += (maps[0][2 * i + 1] - conductivity * maps[1][2 * i + 1]) * simulation->cell_size * simulation->cell_size;
                }
                for (int i = 0; i < simulation->charge_count; i++) {
                    Vector2 velocity;
                    simulationChargePosition(simulation, &simulation->charges[i], simulation->time, &velocity);
                    exact = {exact.x + simulation->charges[i].charge * velocity.x, exact.y + simulation->charges[i].charge * velocity.y};
                }
                current_error = fmax(current_error, hypot(sum.x - exact.x, sum.y - exact.y));
            }
            if (test < 2) errors[test] = fabs(work - (kinetic - first_kinetic)) / scale;
            if (test < 2) printf("work on dynamic charges, %d cells: %.5f, they gain %.5f. ", n, work, kinetic - first_kinetic);
            if (test == 3) printf("sum of the map of the heat: %.1e away from the power. ", heat_error);
            printf("Current: %.1e away from the sum of q v and sigma E\n", current_error);
            check(current_error < 1e-4, "the current is not the one of the charges and the conductors");
            check(heat_error < 1e-3, "the map of the heat doesn't add up to it");
        }
        check(errors[1] < 0.02 && errors[1] < 0.5 * errors[0] + 2e-3, "the work is not what the charges gain");
        // Only the field of the others: the map of a charge alone is almost empty, and with another one that doesn't move it is the work of its Coulomb field. Without waves
        // from a sudden start the first one would be empty, that is why it is slow. The last one is wider than the periodic domain in its reach, and has to be symmetric
        for (int test = 0; test < 3; test++) {
            const int n = max_cells / 2;
            const double radius = test == 2 ? 0.35 : 0.08, speed = 0.1;
            arena.used = maps_start;
            scratch.used = 0;
            emptyScene(scene, {test == 2 ? BOUNDARY_PERIODIC : BOUNDARY_ABSORBING});
            Motion motion = {};
            motion.velocity = {0.8 * speed, 0.6 * speed};
            sceneAddCharge(scene, {-0.1, -0.05}, radius, 1.0, motion);
            if (test == 1) sceneAddCharge(scene, {0.1, 0.3}, 0.08, -2.0, {});
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const int step_count = (int)ceil(1.0 / simulation->time_step);
            simulationAdvance(simulation, pool, core_count, 1.0 / step_count, step_count, INFINITY);
            simulationWriteQuantity(simulation, pool, core_count, QUANTITY_WORK, maps[0], 1.0f, maps[0], n, 0.0f);
            simulationElectricField(simulation, pool, core_count, maps[1], n);
            double highest = 0.0, highest_whole = 0.0, highest_exact = 0.0, max_error = 0.0, sum = 0.0, whole_sum = 0.0;
            for (int i = 0; i < n * n; i++) {
                const double x = -1.0 + (i % n + 0.5) * simulation->cell_size, y = -1.0 + (i / n + 0.5) * simulation->cell_size, center_x = -0.1 + motion.velocity.x, center_y = -0.05 + motion.velocity.y;
                double density = 0.0;
                for (int image = 0; image < 25; image++) {
                    const double away_x = x - center_x - 2.0 * (image % 5 - 2), away_y = y - center_y - 2.0 * (image / 5 - 2);
                    if (test == 2 || image == 12) density += exp(-(away_x * away_x + away_y * away_y) / (radius * radius)) / (M_PI * radius * radius);
                }
                const double other_x = x - 0.1, other_y = y - 0.3, square = other_x * other_x + other_y * other_y;
                const double exact = test == 1 ? -2.0 * density * (motion.velocity.x * other_x + motion.velocity.y * other_y) * (1.0 - exp(-square / (0.08 * 0.08))) / (2.0 * M_PI * square) : 0.0;
                const double whole = density * (motion.velocity.x * maps[1][2 * i] + motion.velocity.y * maps[1][2 * i + 1]);
                highest = fmax(highest, fabs(maps[0][i]));
                highest_whole = fmax(highest_whole, fabs(whole));
                highest_exact = fmax(highest_exact, fabs(exact));
                max_error = fmax(max_error, fabs(maps[0][i] - exact));
                sum += maps[0][i] * simulation->cell_size * simulation->cell_size;
                whole_sum += whole * simulation->cell_size * simulation->cell_size;
            }
            printf("work on a charge %s: highest %.4f of %.4f with its own field, error %.4f of %.4f, sum %.1e and %.1e with it\n", test == 0 ? "alone" : test == 1 ? "next to another" : "as wide as the domain", highest, highest_whole, max_error, highest_exact, sum, whole_sum);
            if (test == 0) check(highest < (DEBUG_BUILD ? 0.04 : 0.02) * highest_whole, "the work of the own field of a charge is in the map");
            if (test == 1) check(max_error < 0.02 * highest_whole && max_error < 0.15 * highest_exact, "the work of the field of other charge is not right");
            check(fabs(sum - whole_sum) < 2e-3 * speed, "the work of the own field of a charge doesn't add up to 0");
        }
        arena.used = arena_start;
        scratch.used = 0;
    }

    // The density of charge and the one of the surfaces of the conductors
    {
        arena.used = arena_start;
        scratch.used = 0;
        float* maps[2];
        for (float*& values : maps) values = memoryArenaPushArray<float>(&arena, 2 * (size_t)max_cells * max_cells);
        const size_t start = arena.used;
        // With 64 cells the radius is less than 5, and what is in the surface comes from up to 6 cells away.
        // A round obstacle and a round lens that conducts, next to a charge. Both have the charges of a conductor in the field of a point: -2 a q (d cos - a) / (2 pi a (a^2 + d^2 - 2 a d cos)) + what makes it neutral
        for (int test = 0; test < 4; test++) {
            const int n = test % 2 ? max_cells : max_cells / 2;
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            const double radius = 0.15, distance = 0.4;
            sceneAddCircle(scene, test < 2 ? SHAPE_OBSTACLE : SHAPE_LENS, wall, {}, radius);
            if (test >= 2) scene->shapes[0].slope_ratio = 2.0, scene->shapes[0].conductivity = 20.0;
            sceneAddCharge(scene, {distance, 0.0}, 0.05, 1.0, {});
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const double highest_displacement = simulationDisplacement(simulation, pool, core_count, maps[0], n);
            check(highest_displacement > 1.5 && highest_displacement < 3.0, "the strongest displacement is not the one next to the charge"); // 0.638 / (2 pi radius) = 2.03 without anything else
            simulationUpdateSquareCharges(simulation, pool, core_count);
            simulationWriteQuantity(simulation, pool, core_count, QUANTITY_CHARGE, maps[1], 1.0f, maps[1], n, 0.0f);
            const auto surfaceCharge = [&](Vector2 point, Vector2 normal) { return test < 2 ? simulationSolidSurfaceCharge(simulation, maps[0], n, point, normal) : simulationConductorSurfaceCharge(simulation, maps[1], n, point, normal); };
            double max_error = 0.0, highest = 0.0, total = 0.0;
            const int point_count = 360;
            for (int i = 0; i < point_count; i++) {
                const double angle = 2.0 * M_PI * i / point_count;
                const Vector2 normal = {cos(angle), sin(angle)};
                const double value = surfaceCharge({radius * normal.x, radius * normal.y}, normal);
                const double exact = (1.0 - (distance * distance - radius * radius) / (radius * radius + distance * distance - 2.0 * radius * distance * cos(angle))) / (2.0 * M_PI * radius);
                check(fabs(value - surfaceCharge({radius * normal.x, radius * normal.y}, {-normal.x, -normal.y})) < 1e-5, "the charge of a surface depends on the direction of its normal");
                max_error = fmax(max_error, fabs(value - exact));
                highest = fmax(highest, fabs(exact));
                total += value * 2.0 * M_PI * radius / point_count;
            }
            simulationWriteQuantity(simulation, pool, core_count, QUANTITY_CHARGE, maps[0], 1.0f, maps[0], n, 0.0f);
            simulationWriteQuantity(simulation, pool, 3, QUANTITY_CHARGE, maps[1], 1.0f, maps[1], n, 0.0f);
            check(memcmp(maps[0], maps[1], n * n * sizeof(float)) == 0, "the density of charge depends on the number of threads");
            double density_error = 0.0;
            for (int i = 0; i < n * n; i++) {
                const double x = -1.0 + (i % n + 0.5) * simulation->cell_size - distance, y = -1.0 + (i / n + 0.5) * simulation->cell_size;
                density_error = fmax(density_error, fabs(maps[0][i] - exp(-(x * x + y * y) / (0.05 * 0.05)) / (M_PI * 0.05 * 0.05)));
            }
            printf("charge in the surface of a round %s, %d cells: error %.4f of %.4f, total %.1e. Density: error %.3f of %.1f\n", test < 2 ? "obstacle" : "lens", n, max_error, highest, total, density_error, 1.0 / (M_PI * 0.05 * 0.05));
            check(max_error < (n < 100 ? 0.4 : n < 200 ? 0.1 : 0.04) * highest && fabs(total) < (n < 100 ? 0.03 : 0.001), "the charge in the surface of a conductor is not right");
            check(density_error * M_PI * 0.05 * 0.05 < (n < 100 ? 0.25 : n < 200 ? 0.08 : 0.03), "the density of charge is not right");
        }
        // Inside of a conductor: what there is around a charge that starts there without anything else goes to the surface, at a rate of sigma / epsilon
        {
            const int n = max_cells / 2;
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_NEUMANN});
            const int wall = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "wall"});
            sceneAddCircle(scene, SHAPE_LENS, wall, {}, 0.5);
            scene->shapes[0].slope_ratio = 2.0;
            scene->shapes[0].conductivity = 2.0;
            scene->conductors_start_unscreened = true;
            sceneAddCharge(scene, {0.1, 0.05}, 0.08, 1.0, {});
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double first_charge = 0.0;
            for (int part = 0; part < 3; part++) {
                const int step_count = (int)ceil(0.7 / simulation->time_step);
                if (part > 0) simulationAdvance(simulation, pool, core_count, 0.7 / step_count, step_count, INFINITY);
                simulationWriteQuantity(simulation, pool, core_count, QUANTITY_CHARGE, maps[0], 1.0f, maps[0], n, 0.0f);
                double inside = 0.0, surface = 0.0;
                for (int i = 0; i < n * n; i++) inside += hypot(-1.0 + (i % n + 0.5) * simulation->cell_size, -1.0 + (i / n + 0.5) * simulation->cell_size) < 0.45 ? maps[0][i] * simulation->cell_size * simulation->cell_size : 0.0;
                simulationUpdateSquareCharges(simulation, pool, core_count);
                double highest = 0.0;
                for (int i = 0; i < 360; i++) {
                    const double value = simulationConductorSurfaceCharge(simulation, maps[0], n, {0.5 * cos(i * M_PI / 180.0), 0.5 * sin(i * M_PI / 180.0)}, {cos(i * M_PI / 180.0), sin(i * M_PI / 180.0)});
                    surface += value * 0.5 * M_PI / 180.0;
                    highest = fmax(highest, fabs(value));
                }
                if (part == 0) {
                    first_charge = inside;
                    printf("charge in a surface that has none yet: %.1e\n", highest);
                    check(highest < 1e-3, "there is charge in a surface before it arrives");
                }
                const double left = exp(-0.7 * part);
                printf("charge in a conductor after %.1f: %.4f inside and %.4f in the surface, exact %.4f and %.4f\n", 0.7 * part, inside, surface, left, 1.0 - left);
                check(fabs(inside - left) < 2e-3 && fabs(surface - (1.0 - left)) < (n < 100 ? 0.04 : 0.01), "the charge inside of a conductor doesn't go to its surface as it should");
            }
            check(first_charge > 0.99, "the charge inside of a conductor is not in the map");
            check(isnan(simulationConductorSurfaceCharge(simulation, maps[0], n, {0.1, 0.0}, {1.0, 0.0})) && isnan(simulationConductorSurfaceCharge(simulation, maps[0], n, {0.0, 0.8}, {0.0, 1.0})), "there is a surface where both sides are the same");
            check(isnan(simulationConductorSurfaceCharge(simulation, maps[0], n, {0.5, 1.2}, {1.0, 0.0})) && !isnan(simulationSolidSurfaceCharge(simulation, maps[0], n, {1.0, 0.3}, {1.0, 0.0})), "the surfaces at the edges of the domain are not right");
        }
        arena.used = arena_start;
        scratch.used = 0;
    }

    // Batteries: lenses that conduct with an electromotive field
    {
        arena.used = arena_start;
        scratch.used = 0;
        float* maps[2];
        for (float*& values : maps) values = memoryArenaPushArray<float>(&arena, 2 * (size_t)max_cells * max_cells);
        const size_t start = arena.used;
        const auto addBattery = [&](Rectangle rectangle, double conductivity, double field, double direction) {
            sceneAddRectangle(scene, SHAPE_LENS, 0, rectangle);
            Shape* shape = &scene->shapes[scene->shape_count - 1];
            shape->wave_speed = shape->slope_ratio = 1.0;
            shape->conductivity = conductivity;
            shape->electromotive_field = field;
            shape->electromotive_direction = direction;
        };
        const auto runUntil = [&](double time) {
            const int count = (int)ceil((time - simulation->time) / simulation->time_step - 1e-9);
            if (count > 0) simulationAdvance(simulation, pool, core_count, (time - simulation->time) / count, count, INFINITY);
        };

        // With nothing connected the charge goes to the ends until the electric field is the opposite of the electromotive one, with any shape and direction
        for (int test = 0; test < 6; test++) {
            const int n = test < 4 ? max_cells / 2 : max_cells / 2 - 7;
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {test == 2 ? BOUNDARY_DIRICHLET : BOUNDARY_ABSORBING});
            if (test == 0 || test > 3) addBattery({{0.1, 0.0}, 0.3, 0.6, test == 0 ? 20.0 : test == 4 ? 33.0 : 45.0}, 1000.0, 2.0, 90.0);
            else if (test == 1) {
                sceneAddCircle(scene, SHAPE_LENS, 0, {0.1, 0.0}, 0.3);
                Shape* shape = &scene->shapes[0];
                shape->wave_speed = shape->slope_ratio = 1.0, shape->conductivity = 1000.0, shape->electromotive_field = 2.0, shape->electromotive_direction = 35.0;
            } else if (test == 3) {
                // Part of a wire with the same width, where three media are in the same square
                addBattery({{0.1, 0.0}, 0.3, 1.2, 0.0}, 5000.0, 0.0, 0.0);
                addBattery({{0.1, 0.0}, 0.3, 0.6, 0.0}, 1000.0, 2.0, 90.0);
            }
            else addBattery({{0.0, 0.0}, 4.0, 4.0, 30.0}, 30.0, 2.0, 0.0); // the whole domain, with fixed edges
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            runUntil(test == 2 ? 3.0 : 60.0);
            simulationElectricField(simulation, pool, core_count, maps[0], n);
            const Vector2 field = sceneElectromotiveField(scene, scene->shape_count - 1);
            double inside = 0.0;
            for (int i = 0; i < n * n; i++) {
                const double x = -1.0 + (i % n + 0.5) * simulation->cell_size - 0.1, y = -1.0 + (i / n + 0.5) * simulation->cell_size;
                if (test == 2 || hypot(x, y) < 0.1) inside = fmax(inside, hypot(maps[0][2 * i] + field.x, maps[0][2 * i + 1] + field.y));
            }
            simulationCurrent(simulation, pool, core_count, maps[1], n);
            double highest_current = 0.0;
            for (int i = 0; i < n * n; i++) highest_current = fmax(highest_current, hypot(maps[1][2 * i], maps[1][2 * i + 1]));
            const double heat = simulationHeatPower(simulation, pool, core_count), power = simulationBatteryPower(simulation, pool, core_count);
            printf("battery %d without a circuit: E inside is %.1e away from the opposite of its field of 2. Current up to %.1e, heat %.1e, power %.1e\n", test, inside, highest_current, heat, power);
            // In short circuit it would be 2000
            check(inside < 1e-3 && highest_current < 0.5 && fabs(power) < 1e-3 && heat < 1e-3, "a battery without a circuit doesn't have its field");
        }

        // Alternating, in the whole domain, periodic or with fixed edges. There is no magnetic field, and the electric one follows E' = -conductivity * (E + e cos(w t + phase))
        for (int test = 0; test < 3; test++) {
            double errors[2];
            for (int i = 0; i < 2; i++) {
                const double conductivity = 12.0, frequency = 9.0, phase = 0.7, rise_time = test == 0 ? 0.0 : 0.5;
                const int n = 32 << i;
                arena.used = start;
                scratch.used = 0;
                emptyScene(scene, {test < 2 ? BOUNDARY_NEUMANN : BOUNDARY_DIRICHLET});
                if (test < 2) {
                    const int sides = sceneAddBoundaryCondition(scene, {BOUNDARY_PERIODIC, 0.0, 0.0, 0.0, 0.0, "sides"});
                    for (int& condition : scene->edge_conditions) condition = sides;
                }
                addBattery({{0.0, 0.0}, 4.0, 4.0, 30.0}, conductivity, 2.0, 0.0);
                Shape* shape = &scene->shapes[0];
                shape->electromotive_frequency = frequency, shape->electromotive_phase = phase * 180.0 / M_PI, shape->electromotive_rise_time = rise_time;
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                const Vector2 field = sceneElectromotiveField(scene, 0);
                double exact = 0.0;
                errors[i] = 0.0;
                for (int step = 1; step <= 40; step++) {
                    const double last_time = simulation->time;
                    simulationAdvance(simulation, pool, core_count, 0.05 / (2 << i), 2 << i, INFINITY);
                    for (int j = 0; j < 400; j++) { // the exponential with the middle of each part
                        const double part = (simulation->time - last_time) / 400, time = last_time + (j + 0.5) * part, growth = rise_time > 0.0 ? fmin(time / rise_time, 1.0) : 1.0;
                        exact = exp(-conductivity * part) * exact + expm1(-conductivity * part) * growth * growth * (3.0 - 2.0 * growth) * cos(frequency * time + phase);
                    }
                    simulationElectricField(simulation, pool, core_count, maps[0], n);
                    for (int cell = 0; cell < n * n; cell++) errors[i] = fmax(errors[i], hypot(maps[0][2 * cell] - exact * field.x, maps[0][2 * cell + 1] - exact * field.y));
                }
            }
            printf("alternating battery%s: errors %.1e and %.1e of 2, ratio %.2f\n", test == 0 ? "" : test == 1 ? " that starts smoothly" : " with fixed edges", errors[0], errors[1], errors[0] / errors[1]);
            check(errors[1] < 0.01 && errors[0] / errors[1] > 3.3, "an alternating battery is not of second order");
        }

        // A ring: a strip along a periodic domain, half of it a battery and the other half a resistor. The current goes up as 1 - exp(-t R / L) until the voltage divided by both resistances
        {
            const int n = max_cells / 2;
            const double width = 0.25, conductivities[2] = {400.0, 100.0}, voltage = 3.0;
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_NEUMANN});
            scene->edge_conditions[EDGE_LEFT] = scene->edge_conditions[EDGE_RIGHT] = sceneAddBoundaryCondition(scene, {BOUNDARY_PERIODIC, 0.0, 0.0, 0.0, 0.0, "sides"});
            addBattery({{0.0, 0.0}, 3.0, width, 0.0}, conductivities[1], 0.0, 0.0);
            addBattery({{0.003, 0.0}, 1.0, width, 0.0}, conductivities[0], voltage, 180.0);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const double resistance = (1.0 / conductivities[0] + 1.0 / conductivities[1]) / width, final_current = voltage / resistance;
            // Between the strip and the edges there is the same flux at both sides, and half of the field of a solenoid
            const double inductance = 0.5 * 2.0 * (0.5 * (2.0 - width) + width / 3.0 * 0.5);
            double given = 0.0, heated = 0.0, last_power = simulationBatteryPower(simulation, pool, core_count), last_heat = simulationHeatPower(simulation, pool, core_count), last_time = 0.0, electric, magnetic;
            simulationFieldEnergy(simulation, pool, core_count, &electric, &magnetic);
            const double first_energy = electric + magnetic;
            double rise_error = 0.0, balance_error = 0.0;
            for (int i = 1; i <= 800; i++) {
                runUntil(i * 10.0 * inductance / resistance / 800);
                const double power = simulationBatteryPower(simulation, pool, core_count), heat = simulationHeatPower(simulation, pool, core_count);
                given += 0.5 * (simulation->time - last_time) * (power + last_power);
                heated += 0.5 * (simulation->time - last_time) * (heat + last_heat);
                last_time = simulation->time, last_power = power, last_heat = heat;
                simulationFieldEnergy(simulation, pool, core_count, &electric, &magnetic);
                balance_error = fmax(balance_error, fabs(electric + magnetic - first_energy + heated - given));
                simulationCurrent(simulation, pool, core_count, maps[0], n);
                double current = 0.0;
                for (int row = 0; row < n; row++) current -= maps[0][2 * (row * n + n / 2)] * simulation->cell_size;
                const double exact = final_current * -expm1(-simulation->time * resistance / inductance);
                if (simulation->time > 0.3 * inductance / resistance) rise_error = fmax(rise_error, fabs(current - exact));
                if (i % 100 == 0) printf("ring at %.2f: current %.3f, exact %.3f. Battery %.3f, heat %.3f, energy %.4f\n", simulation->time, current, exact, power, heat, electric + magnetic);
            }
            // The meters, in lines across the strip and along it. The current goes to the left
            double total;
            const double currents[3] = {simulationLineCurrent(simulation, {0.7, 0.4}, {0.7, -0.4}, &total), simulationLineCurrent(simulation, {0.1, -0.3}, {-0.2, 0.3}, &total), simulationLineCurrent(simulation, {0.05, 0.6}, {0.35, 0.05}, &total)};
            const double voltages[2] = {simulationVoltage(simulation, {-0.375, 0.03}, {0.375, 0.03}), simulationVoltage(simulation, {0.625, -0.05}, {0.875, 0.05})};
            const double exact_voltages[2] = {0.75 * (voltage - final_current / (conductivities[0] * width)), -0.25 * final_current / (conductivities[1] * width)};
            printf("meters in the ring: currents %.4f, %.4f and in a part of it %.4f. Voltages %.5f (exact %.5f) and %.5f (exact %.5f)\n", currents[0], currents[1], currents[2], voltages[0], exact_voltages[0], voltages[1], exact_voltages[1]);
            check(fabs(currents[0] + final_current) < 2e-3 * final_current && fabs(currents[1] - final_current) < 2e-3 * final_current, "the current across a line is not right");
            check(fabs(voltages[0] - exact_voltages[0]) < 2e-3 * voltage && fabs(voltages[1] - exact_voltages[1]) < 2e-3 * voltage, "the voltage between two points is not right");
            simulationWriteQuantity(simulation, pool, core_count, QUANTITY_WORK, maps[0], 1.0f, maps[0], n, 0.0f);
            double work[2] = {};
            for (int i = 0; i < n * n; i++) work[fabs(-1.0 + (i % n + 0.5) * simulation->cell_size) < 0.5] += maps[0][i] * simulation->cell_size * simulation->cell_size;
            const double internal = final_current * final_current / (conductivities[0] * width), external = final_current * final_current / (conductivities[1] * width);
            printf("ring: rise error %.4f of %.2f, balance error %.1e of %.1f. Work in the battery %.3f (exact %.3f) and in the resistor %.3f (exact %.3f)\n", rise_error, final_current, balance_error, given, work[1], internal - voltage * final_current, work[0], external);
            check(rise_error < 0.03 * final_current, "the current of a battery and a resistor is not right");
            check(balance_error < 2e-3 * given, "a battery doesn't keep the energy");
            // What is in the cells at their ends is divided between both
            check(fabs(work[1] + external) < 2.0 / n * external && fabs(work[0] - external) < 2.0 / n * external && fabs(work[0] + work[1]) < 1e-3 * external, "the work in a battery is not right");
        }
        // While a capacitor is being charged nothing crosses the space between its plates, except the displacement current. And at the end it has the voltage of the battery
        {
            const int n = max_cells;
            arena.used = start;
            scratch.used = 0;
            if (!sceneFileLoad(scene, "scenes/circuits/capacitor.scene", &scratch, error, sizeof(error))) fatalError("%s", error);
            scratch.used = 0;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            runUntil(4.0);
            double totals[2];
            const double wire = simulationLineCurrent(simulation, {0.3, 0.3}, {0.3, 0.7}, &totals[0]), gap = simulationLineCurrent(simulation, {0.95, 0.0}, {0.25, 0.0}, &totals[1]);
            runUntil(60.0);
            const double voltages[3] = {simulationVoltage(simulation, {0.6, 0.06}, {0.6, -0.06}), simulationVoltage(simulation, {0.4, 0.06}, {0.4, -0.06}), simulationVoltage(simulation, {-0.6, 0.25}, {-0.6, -0.25})};
            printf("meters in a capacitor: current %.4f in the wire and %.1e between the plates, with the displacement %.4f and %.4f. Voltage %.5f, %.5f and %.5f in the battery, exact 0.48\n", wire, gap, totals[0], totals[1], voltages[0], voltages[1], voltages[2]);
            check(gap == 0.0 && fabs(totals[1] / wire + 1.0) < 0.05 && fabs(totals[0] / wire - 1.0) < 0.05, "the displacement current doesn't close the circuit");
            check(fabs(voltages[0] - 0.48) < 2e-3 && fabs(voltages[1] - 0.48) < 2e-3 && fabs(voltages[2] - 0.48) < 2e-3, "the capacitor doesn't have the voltage of the battery");
        }

        // A switch in the circuit of a capacitor, in a closed domain: with any speed of light the charge of a plate is all the current that has crossed its wire, the voltage around
        // a rectangle is what its flux decreases, the energy is all there, and the powers of the elements add up. The battery is a switch too
        double switch_wave = 0.0;
        for (int test = 0; test < 3; test++) {
            const int n = 128;
            const double speed = test == 1 ? 2.0 : 1.0, open_time = 3.0 / speed;
            arena.used = start;
            scratch.used = 0;
            if (!sceneFileLoad(scene, "scenes/circuits/capacitor.scene", &scratch, error, sizeof(error))) fatalError("%s", error);
            scratch.used = 0;
            const int closed_edge = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "closed"});
            for (int& condition : scene->edge_conditions) condition = closed_edge;
            scene->wave_speed *= speed;
            int battery = -1;
            for (int i = 0; i < scene->shape_count; i++) {
                scene->shapes[i].wave_speed *= speed;
                if (scene->shapes[i].electromotive_field > 0.0) battery = i;
            }
            scene->shapes[battery].electromotive_rise_time = 0.5;
            scene->shapes[battery].is_switch = 1;
            if (test < 2) scene->shapes[battery].switch_time = open_time; // the third one by hand
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, n, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const Vector2 plate[2] = {{0.3, 0.75}, {0.99, 0.0}}, corners[5] = {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}, {-0.5, -0.5}};
            double charge = 0.0, voltage_sum = 0.0, work = 0.0, previous[3] = {}, worst[4] = {}, largest[4] = {}, total_error = 0.0;
            bool was_right = true;
            const double time_step = 0.5 * simulation->time_step; // the error of the energy is from the start of the battery, and smaller with shorter steps
            for (int step = 0; simulation->time < 2.0 * open_time; step++) {
                const double before = simulation->time;
                if (test == 2 && before + 0.5 * time_step >= open_time) simulationSetSwitch(simulation, battery, false);
                simulationAdvance(simulation, pool, core_count, time_step, 1, INFINITY);
                const double duration = simulation->time - before, heat = simulationHeatPower(simulation, pool, core_count), given = simulationBatteryPower(simulation, pool, core_count);
                double total, values[3] = {simulationLineCurrent(simulation, {0.3, 0.75}, {0.3, 0.0}, &total), 0.0, given - heat};
                for (int i = 0; i < 4; i++) values[1] += simulationVoltage(simulation, corners[i], corners[i + 1]);
                charge += 0.5 * duration * (previous[0] + values[0]), voltage_sum += 0.5 * duration * (previous[1] + values[1]), work += 0.5 * duration * (previous[2] + values[2]);
                memcpy(previous, values, sizeof(previous));
                was_right = was_right && ((simulation->closed_switches >> battery & 1) != 0) == (simulation->time < open_time + 0.5 * time_step) && ((given == 0.0) == !(simulation->closed_switches >> battery & 1));
                if (step % 20 != 0) continue;
                double electric, magnetic, heats[MAX_SHAPES], batteries[MAX_SHAPES], sums[2] = {};
                simulationFieldEnergy(simulation, pool, core_count, &electric, &magnetic);
                simulationElementPowers(simulation, pool, core_count, heats, batteries);
                for (int i = 0; i < MAX_SHAPES; i++) sums[0] += heats[i], sums[1] += batteries[i];
                was_right = was_right && fabs(batteries[battery] - sums[1]) < 1e-9;
                const double pairs[4][2] = {{simulationAreaCharge(simulation, plate[0], plate[1]), charge}, {simulationAreaFlux(simulation, corners[0], corners[2]), -voltage_sum}, {electric + magnetic, work}, {sums[0] - sums[1], heat - given}};
                for (int i = 0; i < 4; i++) worst[i] = fmax(worst[i], fabs(pairs[i][0] - pairs[i][1])), largest[i] = fmax(largest[i], fabs(pairs[i][0]));
                if (simulation->time > 1.8 * open_time) total_error = fmax(total_error, fabs(total - values[0]));
            }
            printf("switch%s: errors of the charge %.1e of %.3f, of the flux %.1e of %.3f, of the energy %.1e of %.3f and of the elements %.1e of %.3f. Displacement current up to %.3f\n", test == 1 ? " with light twice as fast" : test == 2 ? " by hand" : "",
                worst[0], largest[0], worst[1], largest[1], worst[2], largest[2], worst[3], largest[3], total_error);
            check(was_right, "a switch doesn't open when it should");
            check(worst[0] < 5e-3 * largest[0], "the charge of a plate is not the current that gets to it");
            check(worst[1] < 5e-3 * largest[1], "the voltage around a circuit is not the change of its flux");
            check(worst[2] < 5e-3 * largest[2], "energy is lost when a switch opens");
            check(worst[3] < 1e-5 * largest[3], "the powers of the elements don't add up to the whole one");
            const double wave = (double)simulationWave(simulation)[simulationCell(simulation, n / 2, n / 2)];
            if (test == 0) switch_wave = wave;
            if (test == 2) check(wave == switch_wave, "a switch opened by hand is not the same as one that opens by itself");
        }

        // With light at another speed the current and the one that the magnetic field measures are still the same
        {
            arena.used = start;
            scratch.used = 0;
            if (!sceneFileLoad(scene, "scenes/circuits/battery_and_resistor.scene", &scratch, error, sizeof(error))) fatalError("%s", error);
            scratch.used = 0;
            scene->wave_speed *= 2.0;
            for (int i = 0; i < scene->shape_count; i++) scene->shapes[i].wave_speed *= 2.0;
            // And an open switch outside of the circuit, that has to do nothing
            sceneAddRectangle(scene, SHAPE_LENS, 0, {{0.0, 0.0}, 0.3, 0.2, 20.0});
            Shape* shape = &scene->shapes[scene->shape_count - 1];
            shape->wave_speed = scene->wave_speed, shape->slope_ratio = 1.0, shape->conductivity = 500.0, shape->is_switch = shape->starts_open = 1;
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            runUntil(20.0);
            double total, heats[MAX_SHAPES], batteries[MAX_SHAPES];
            const double current = simulationLineCurrent(simulation, {0.0, 0.75}, {0.0, 0.3}, &total);
            simulationElementPowers(simulation, pool, core_count, heats, batteries);
            printf("with light twice as fast: current %.4f, and %.4f from the magnetic field. Heat in an open switch %.1e\n", current, total, heats[scene->shape_count - 1]);
            check(fabs(current - total) < 0.01 * fabs(current) && fabs(current) > 1.0, "the displacement current is wrong with another speed of light");
            check(heats[scene->shape_count - 1] < 1e-12, "an open switch conducts");
            simulationSetSwitch(simulation, scene->shape_count - 1, true);
            runUntil(20.2);
            check(simulation->closed_switches == simulation->switches && isfinite((double)simulationWave(simulation)[simulationCell(simulation, 64, 64)]), "a switch can't be closed");
        }

        // All the charge that crosses a line, added up in time
        {
            arena.used = start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_ABSORBING});
            Motion motion = {};
            motion.velocity = {0.5, 0.2};
            sceneAddCharge(scene, {-0.4, -0.1}, 0.05, 0.7, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 64, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            double charge = 0.0, total, last_time = 0.0;
            for (int i = 1; i <= 300; i++) {
                runUntil(1.6 * i / 300);
                charge += (simulation->time - last_time) * simulationLineCurrent(simulation, {0.1, 0.6}, {0.0, -0.6}, &total);
                last_time = simulation->time;
            }
            printf("charge that crosses a line: %.6f of 0.7\n", charge);
            check(fabs(charge - 0.7) < 1e-4, "the current of a moving charge is not its charge");
        }
        arena.used = arena_start;
        scratch.used = 0;
    }

    // The cores of the charges
    {
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
        Simulation* simulation = memoryArenaPushArray<Simulation>(&arena, 1);
        ChargeStatistics* statistics = memoryArenaPushArray<ChargeStatistics>(&arena, 1);
        chargeStatisticsInitialize(statistics, &arena);
        const size_t arena_start = arena.used;
        char error[256] = {};
        // The force and the energy between two of them, of different radius and through a periodic corner
        for (int test = 0; test < 3; test++) {
            const double ratio = test == 0 ? 0.5 : test == 1 ? 0.25 : MIN_COLLISION_CORE, square_radius = 0.06 * 0.06 + 0.04 * 0.04;
            double max_error = 0.0, max_energy_error = 0.0, max_force = 0.0, sum = 0.0, last_energy = 0.0;
            const int count = 2000;
            arena.used = arena_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            scene->collision_core = ratio;
            Motion motion = {};
            motion.free_mass = 1.0;
            sceneAddCharge(scene, {0.97, 0.98}, 0.06, 0.5, motion);
            sceneAddCharge(scene, {-0.97, -0.98}, 0.04, -0.7, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 64, core_count, error, sizeof(error))) fatalError("%s", error);
            for (int i = 0; i <= count; i++) {
                const double distance = 0.24 * (1.0 - (double)i / count), x = 0.6 * distance, y = 0.8 * distance, square = distance * distance;
                simulation->charges[0].position = {1.0 - 0.5 * x, 1.0 - 0.5 * y};
                simulation->charges[1].position = {-1.0 + 0.5 * x + 2.0 * (i % 3), -1.0 + 0.5 * y};
                sortCores(simulation, simulation->time_step);
                const double energy = simulationCoreEnergy(simulation, pool, core_count);
                const int place = simulation->cores->order[0] == 0 ? 0 : 1;
                placeCores(simulation, 0, 2, 0.0);
                const Vector2 force = coreForce(simulation, place, nullptr), other = coreForce(simulation, 1 - place, nullptr);
                const double exact = distance == 0.0 ? 0.0 : -0.5 * 0.7 / (2.0 * M_PI * distance) * (exp(-square / square_radius) - exp(-square / (square_radius * ratio * ratio)));
                // The first one is at the lower left of the other one
                max_error = fmax(max_error, hypot(force.x + 0.6 * exact, force.y + 0.8 * exact));
                max_force = fmax(max_force, fabs(exact));
                check(force.x == -other.x && force.y == -other.y, "the forces between two cores are not opposite");
                // What it gains when they get closer, with the force in the middle
                if (i > 0) {
                    const double middle = distance + 0.5 * 0.24 / count;
                    sum += -0.5 * 0.7 / (2.0 * M_PI * middle) * (exp(-middle * middle / square_radius) - exp(-middle * middle / (square_radius * ratio * ratio))) * 0.24 / count;
                    max_energy_error = fmax(max_energy_error, fabs(energy - sum));
                }
                last_energy = energy;
            }
            const double deepest = -0.5 * 0.7 / (2.0 * M_PI) * log(1.0 / ratio);
            printf("cores of %.3f: errors of the force %.1e of %.2f, of the energy %.1e of %.3f\n", ratio, max_error, max_force, max_energy_error, deepest);
            check(max_error < 1e-4 * max_force && max_energy_error < 2e-4 * fabs(deepest) && fabs(last_energy / deepest - 1.0) < 1e-4, "the force between the cores is not right");
        }

        // Two that meet, against two that are really that small, in a finer grid. And their energy. The cores don't have the magnetic force between them, that is
        // (v / c)^2 of the other one: the error has to decrease like that, with charges that turn the same angle
        double missing_parts[3];
        for (int collision = 0; collision < 3; collision++) {
            const bool is_relativistic = collision == 2;
            const double speed = collision == 1 ? 0.25 : 0.5, charge = 0.7 * speed;
            Vector2 velocities[3];
            double changes[2] = {}, exchanged[2] = {};
            for (int test = 0; test < 3; test++) {
                arena.used = arena_start;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                scene->charges_are_relativistic = is_relativistic;
                if (test < 2) scene->collision_core = test == 0 ? 0.25 : 0.0;
                const double radius = test < 2 ? 0.08 : 0.02;
                Motion motion = {{speed, 0.0}};
                motion.free_mass = 0.5;
                sceneAddCharge(scene, {-0.3, 0.02}, radius, charge, motion);
                motion.velocity = {-speed, 0.0};
                sceneAddCharge(scene, {0.3, -0.02}, radius, charge, motion);
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, test < 2 ? 256 : 1024, core_count, error, sizeof(error))) fatalError("%s", error);
                chargeStatisticsStart(statistics, simulation);
                while (simulation->time < 0.6 / speed) {
                    if (test < 2) {
                        simulationUpdateStaticField(simulation, pool, core_count, true);
                        chargeStatisticsUpdate(statistics, pool, core_count, simulation, true, true);
                        changes[test] = fmax(changes[test], fabs(statistics->energies[ENERGY_TOTAL] - statistics->first_energies[ENERGY_TOTAL]));
                        exchanged[test] = fmax(exchanged[test], fabs(statistics->energies[ENERGY_KINETIC] - statistics->first_energies[ENERGY_KINETIC]));
                    }
                    simulationAdvance(simulation, pool, core_count, simulation->time_step, test < 2 ? 3 : 100, INFINITY);
                }
                velocities[test] = simulation->charges[0].velocity;
                check(hypot(simulation->charges[0].velocity.x + simulation->charges[1].velocity.x, simulation->charges[0].velocity.y + simulation->charges[1].velocity.y) < 1e-3, "a collision changes the momentum");
            }
            double angles[3];
            for (int test = 0; test < 3; test++) angles[test] = atan2(velocities[test].y, velocities[test].x);
            printf("collision at %.2f c%s: a core turns them %.3f, %.3f if they are small and %.3f without it. The total energy changes %.1e of %.2e, %.1e of %.2e without it\n", speed, is_relativistic ? " with relativity" : "",
                angles[0], angles[2], angles[1], changes[0], exchanged[0], changes[1], exchanged[1]);
            missing_parts[collision] = fabs(angles[0] - angles[2]) / fabs(angles[1] - angles[2]);
            check(changes[0] < 0.02 * exchanged[0], "the collisions with a core don't keep the energy");
        }
        printf("of what small charges turn more, the cores miss %.3f, and %.3f at half the speed\n", missing_parts[0], missing_parts[1]);
        check(missing_parts[0] < 0.25 && missing_parts[2] < 0.25 && missing_parts[1] < 0.07 && missing_parts[1] < 0.4 * missing_parts[0], "charges with a core don't collide like small ones");

        // The same with any number of threads, and with the steps in any parts
        {
            Charge* charges[3];
            for (int i = 0; i < 3; i++) charges[i] = memoryArenaPushArray<Charge>(&arena, 300);
            const size_t charges_end = arena.used;
            int interval = 0;
            for (int test = 0; test < 3; test++) {
                arena.used = charges_end;
                scratch.used = 0;
                emptyScene(scene, {BOUNDARY_PERIODIC});
                scene->collision_core = 0.25;
                Motion motion = {{0.2, 0.1}};
                motion.free_mass = 0.05;
                sceneAddCharge(scene, {-0.95, -0.95}, 0.04, 0.05, motion);
                scene->pulses[0].repeater = {{0.2, 0.0}, 10, {0.0, 0.13}, 15, 0, 0.5, 1};
                motion.velocity = {-0.3, 0.0};
                sceneAddCharge(scene, {-0.9, -0.9}, 0.03, -0.05, motion);
                scene->pulses[1].repeater = {{0.2, 0.0}, 10, {0.0, 0.13}, 15, 0, 0.5, 2};
                if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 512, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
                interval = simulation->push_interval;
                for (int step = 0; step < 300;) step += simulationAdvance(simulation, pool, test == 0 ? 1 : core_count, simulation->time_step, test == 2 && step < 299 ? 1 + step % 2 : 300 - step, INFINITY);
                check(simulation->charge_count == 300, "the test of the cores needs its charges");
                memcpy(charges[test], simulation->charges, 300 * sizeof(Charge));
            }
            int different[2] = {};
            for (int i = 0; i < 300; i++) {
                for (int j = 0; j < 2; j++) different[j] += memcmp(&charges[0][i].position, &charges[j + 1][i].position, sizeof(Vector2)) != 0 || memcmp(&charges[0][i].velocity, &charges[j + 1][i].velocity, sizeof(Vector2)) != 0;
            }
            printf("300 charges with cores, pushed every %d steps: %d are different with other threads, %d with the steps in parts\n", interval, different[0], different[1]);
            check(interval > 1 && different[0] == 0, "the cores depend on the number of threads");
            check(different[1] == 0, "the cores depend on how many steps are asked for");
        }
        arena.used = arena_start;
    }

    // Statistics of the charges
    {
        ChargeStatistics* statistics = memoryArenaPushArray<ChargeStatistics>(&arena, 1);
        chargeStatisticsInitialize(statistics, &arena);
        Scene* scene = memoryArenaPushArray<Scene>(&arena, 1);
        Simulation* simulation = memoryArenaPushArray<Simulation>(&arena, 1);
        const size_t arena_start = arena.used;
        char error[256] = {};
        // Charges in equilibrium at a known temperature, all of them going with some speed: it has to find both, and the distribution has to be the exact one.
        // The last time they are twice as hot along y
        for (int test = 0; test < 4; test++) {
            arena.used = arena_start;
            scratch.used = 0;
            const bool is_relativistic = test == 1 || test == 2;
            const double mass = 0.02, temperature = test == 0 ? 0.002 : test == 3 ? 0.001 : 0.03, drift = test == 1 ? 0.0 : test == 2 ? 0.8 : 0.3, ratio = mass / temperature;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            scene->charges_are_relativistic = is_relativistic;
            Motion motion = {};
            motion.free_mass = mass;
            sceneAddCharge(scene, {-0.98, -0.98}, 0.1, 1e-6, motion);
            scene->pulses[0].repeater = {{0.04, 0.0}, 50, {0.0, 0.04}, 50, 0, 0.0, 0};
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 32, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            check(simulation->charge_count == 2500, "the statistics need more charges");
            for (int i = 0; i < 2500; i++) {
                // The places of a spiral of Fermat have the same number of them in every direction. First the speed below which there is that part of them
                const double left = 1.0 - (i + 0.5) / 2500.0;
                double speed = sqrt(-2.0 * log(left) / ratio);
                if (is_relativistic) {
                    double low = 0.0, high = 1e3;
                    for (int j = 0; j < 60; j++) {
                        const double middle = 0.5 * (low + high), kinetic = sqrt(1.0 + middle * middle) - 1.0;
                        ((1.0 + ratio * kinetic / (1.0 + ratio)) * exp(-ratio * kinetic) > left ? low : high) = middle;
                    }
                    speed = 0.5 * (low + high);
                }
                const double factor = sqrt(1.0 + speed * speed), drift_factor = 1.0 / sqrt(1.0 - drift * drift);
                // With relativity, at the same time there are more of the ones that go with the drift: 1 + drift * velocity along it
                const double turn = fmod(i * M_PI * (3.0 - sqrt(5.0)), 2.0 * M_PI), excess = is_relativistic ? drift * speed / factor : 0.0;
                double angle = turn;
                for (int j = 0; j < 200; j++) angle = turn - excess * sin(angle);
                Vector2 velocity = {speed * cos(angle), speed * sin(angle) * (test == 3 ? sqrt(2.0) : 1.0)};
                velocity.x = is_relativistic ? drift_factor * (velocity.x + drift * factor) : velocity.x + drift;
                simulation->charges[i].velocity = simulation->charges[i].proper_velocity = velocity;
            }
            chargeStatisticsStart(statistics, simulation);
            chargeStatisticsUpdate(statistics, pool, core_count, simulation, false, true);
            const ChargeSpecies* species = &statistics->species[0];
            const double errors[2] = {species->temperatures[0] / temperature - 1.0, species->temperatures[1] / (test == 3 ? 2.0 * temperature : temperature) - 1.0};
            double difference = 0.0, total = 0.0;
            const double width = species->speed_range / species->bin_count;
            for (int i = 0; i < species->bin_count; i++) {
                double exact = 0.0;
                for (int j = 0; j < 20; j++) exact += equilibriumSpeedDensity(statistics, species, (i + (j + 0.5) / 20.0) * width) / 20.0;
                difference += fabs((double)species->densities[i] - exact) * width;
                total += (double)species->densities[i] * width;
            }
            printf("charges in equilibrium%s: drift %.4f, exact %.4f, temperatures with errors of %.1e and %.1e, distribution %.1e\n", test == 3 ? ", twice as hot along y" : is_relativistic ? " with relativity" : "", species->mean_velocity.x, drift, errors[0], errors[1], difference);
            check(statistics->species_count == 1 && species->count == 2500 && fabs(species->mean_velocity.x - drift) < 5e-3 && fabs(species->mean_velocity.y) < 5e-3, "wrong mean velocity");
            check(fabs(errors[0]) < 0.02 && fabs(errors[1]) < 0.02, "wrong temperature");
            check(fabs(total - 1.0) < 1e-4 && (test == 3 || difference < 0.03), "wrong distribution of the speeds");
        }

        // The temperature of some waves of known amplitude, also with grids that are reduced and with one that is not a power of two
        for (int cells_per_side = 128; cells_per_side <= 512; cells_per_side += 128) {
            arena.used = arena_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            Motion motion = {{0.3, 0.0}};
            motion.free_mass = 0.2;
            sceneAddCharge(scene, {-0.3, 0.05}, 0.08, 1e-6, motion);
            motion.velocity = {-0.3, 0.0};
            sceneAddCharge(scene, {0.3, 0.05}, 0.08, 1e-6, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, cells_per_side, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            const int waves[3][2] = {{1, 0}, {3, -4}, {20, 35}}, rings[3] = {1, 5, 40};
            const double amplitudes[3] = {0.3, 0.2, 0.1};
            for (int row = 0; row < cells_per_side; row++) {
                for (int column = 0; column < cells_per_side; column++) {
                    double value = 0.7; // it is not a wave
                    for (int i = 0; i < 3; i++) value += amplitudes[i] * cos(2.0 * M_PI * (waves[i][0] * (column + 0.5) + waves[i][1] * (row + 0.5)) / cells_per_side + i);
                    simulation->fields.velocity[(size_t)(row + 1 + simulation->first_row) * simulation->stride + simulation->first_column + column + 1] = (Real)value;
                }
            }
            chargeStatisticsStart(statistics, simulation);
            chargeStatisticsUpdate(statistics, pool, core_count, simulation, false, false);
            chargeStatisticsUpdateSpectrum(statistics, pool, 3, simulation, 1.0, false);
            double temperatures[MAX_SPECTRUM_SIDE / 2];
            memcpy(temperatures, statistics->mode_temperatures, sizeof(temperatures));
            chargeStatisticsUpdateSpectrum(statistics, pool, core_count, simulation, 1.0, false);
            check(memcmp(temperatures, statistics->mode_temperatures, sizeof(temperatures)) == 0, "the spectrum depends on the number of threads");
            // The magnetic energy of each one is its amplitude squared, half of the temperature of all the modes of its ring
            double error_sum = 0.0;
            for (int ring = 1; ring < statistics->mode_count; ring++) {
                int count = 0;
                for (int y = -ring - 1; y <= ring + 1; y++) {
                    for (int x = -ring - 1; x <= ring + 1; x++) count += (int)(hypot(x, y) + 0.5) == ring;
                }
                double exact = 0.0;
                for (int i = 0; i < 3; i++) exact += rings[i] == ring ? 2.0 * amplitudes[i] * amplitudes[i] : 0.0;
                error_sum += fabs(temperatures[ring] * count - exact);
            }
            printf("spectrum of %d cells, reduced to %d: errors of %.1e\n", cells_per_side, statistics->spectrum_side, error_sum);
            check(statistics->has_plane_waves && statistics->mode_count == statistics->spectrum_side / 2 && error_sum < 1e-5, "the temperature of the waves is not right");
            check(fabs(statistics->mode_charge_temperature - 0.5 * 0.2 * 0.3 * 0.3 * 2.0) < 1e-6, "wrong temperature of the charges for the waves");
        }

        // While they move the total energy stays the same, also between two pushes. There the velocities come from the last force, that is less precise
        for (int interval = 1; interval <= 2; interval++) {
            arena.used = arena_start;
            scratch.used = 0;
            emptyScene(scene, {BOUNDARY_PERIODIC});
            Motion motion = {{0.3, 0.0}};
            motion.free_mass = 0.2;
            sceneAddCharge(scene, {-0.3, 0.05}, 0.08, 0.5, motion);
            motion.velocity = {-0.3, 0.1};
            sceneAddCharge(scene, {0.3, -0.03}, 0.08, -0.5, motion);
            if (!simulationInitialize(simulation, &arena, &scratch, pool, core_count, scene, 128, MAX_THREADS, error, sizeof(error))) fatalError("%s", error);
            simulation->push_interval = interval;
            simulation->has_fixed_push_interval = true;
            chargeStatisticsStart(statistics, simulation);
            double highest_change = 0.0, highest_exchange = 0.0;
            while (simulation->time < 2.0) {
                chargeStatisticsUpdate(statistics, pool, core_count, simulation, true, true);
                highest_change = fmax(highest_change, fabs(statistics->energies[ENERGY_TOTAL] - statistics->first_energies[ENERGY_TOTAL]));
                highest_exchange = fmax(highest_exchange, fabs(statistics->energies[ENERGY_KINETIC] - statistics->first_energies[ENERGY_KINETIC]));
                simulationAdvance(simulation, pool, core_count, simulation->time_step, 3, INFINITY);
            }
            printf("energies of two charges, pushed every %d steps: they exchange %.1e, the total changes %.1e\n", simulation->push_interval, highest_exchange, highest_change);
            check(statistics->species_count == 2 && highest_change < (interval == 1 ? 0.001 : 0.015) * highest_exchange, "the total energy of the statistics is not constant");
        }
    }

    printf(failure_count ? "\n%d checks failed\n" : "\nall checks passed\n", failure_count);
    return failure_count != 0;
}
