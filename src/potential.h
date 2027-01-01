#pragma once

#include "memory_arena.h"
#include "scene.h"
#include "simulation.h"
#include "thread_pool.h"

#include <stdint.h>

// The electric potential of the charges where they are now, without the time that their field takes to arrive (Coulomb gauge):
//     div(permittivity * grad(potential)) = -density of charge
// It also has the charge of the lenses that conduct, as it is now: until it has moved to where it cancels the field inside, they are not at a single potential.
// With charges at rest E = -grad(potential). With waves the rest of E is not the slope of anything, and waves alone have no potential.
//
// Obstacles are perfect conductors. They are at the same potential everywhere and keep the charge that enters them, and nothing crosses a wall with a fixed field. An edge that conducts
// is at 0. Out of the absorbing ones there is empty space, but what the charges induce in glass and obstacles is not seen there.
//
// It is in the corners of a grid that can have less cells than the simulation, and the last solution is the start of the next one.

const int MAX_POTENTIAL_SIDE = 512;

struct Potential {
    int side; // corners in each direction, without the last ones: at x = -1 + 2 (i - 1) / side, for i from 1 to side
    bool is_periodic[2];
    bool is_fixed[4]; // edges whose value is known, indexed by DomainEdge
    bool is_grounded; // it is 0 in them
    FieldLevel levels[12];
    int level_count;
    Real *solution, *direction, *product;
    Real* edge_fluxes[4]; // between the corners of a fixed edge and the next ones
    double* edge_values[4];
    double* row_sums;
    float* values; // the result, side + 1 corners in each direction
    Real* conductor_charges; // around each corner, see simulationConductorCharges
    struct ChargeBlock* blocks; // the same ones seen from the edges
    int block_count;
    StillCharge* charges; // in the distance between corners, from the first one
    int iteration_count; // of the last time
};

void potentialInitialize(Potential* potential, MemoryArena* arena);
// When a simulation starts. scratch is restored
void potentialStart(Potential* potential, MemoryArena* scratch, ThreadPool* pool, int thread_count, const Simulation* simulation, const Scene* scene);
// For the charges at the instant of the wave. The result does not depend on the number of threads
void potentialUpdate(Potential* potential, ThreadPool* pool, int thread_count, const Simulation* simulation);
double potentialAt(const Potential* potential, double x, double y);
// Like simulationWriteQuantity, returns the maximum absolute value. values has a copy, without the solid
float potentialWriteVertices(const Potential* potential, ThreadPool* pool, int thread_count, const Simulation* simulation, float* values, float* vertices, int vertices_per_side, float solid_value);
// The phase of the equipotential lines, in the second one of each pair of numbers. See linePhase
void potentialWritePhases(const Potential* potential, ThreadPool* pool, int thread_count, const Simulation* simulation, double spacing, uint16_t* phases, int vertices_per_side);

// Lines are where a value is a multiple of their spacing. The graphics card only needs the value between two of them, and INVALID_PHASE where
// there is none. They are measured in the center of the cell of linePhaseCell, and not in the one of the vertex
const uint16_t INVALID_PHASE = 65535;
static inline uint16_t linePhase(double value, double lines_per_unit) {
    const double lines = value * lines_per_unit, part = lines - (double)(int64_t)lines; // floor is much slower
    const int phase = (int)((part < 0.0 ? part + 1.0 : part) * 65535.0);
    return (uint16_t)(phase < 65535 ? phase : 0);
}
static inline int linePhaseCell(int vertex, int cells_per_vertex) {
    return vertex * cells_per_vertex + cells_per_vertex / 2;
}
