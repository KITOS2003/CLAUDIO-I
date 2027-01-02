#pragma once

#include "memory_arena.h"
#include "scene.h"
#include "simulation.h"
#include "thread_pool.h"

#include <stdint.h>

// The charges that are closest to each square of vertices, for shaders/grid.frag. They go after the phases
const int MAX_LINE_TILES = 128; // per side
struct LineTileCharge {
    float x, y;       // in vertices, from where the phase of the first one is
    float line_count; // around it, with its sign. 0 if there are no more charges
};
struct LineTile {
    LineTileCharge charges[4];
};
static inline int lineTilesPerSide(int vertices_per_side) {
    return vertices_per_side / 4 < MAX_LINE_TILES ? vertices_per_side / 4 : MAX_LINE_TILES;
}

// Lines of the electric field. Where there is no charge nothing starts or ends in the electric displacement D, and it is the slope of a stream function turned
// by 90 degrees: the field lines are where it has a constant value, and between two of them there is always the same flux, so they are closer where D is stronger.
// Its slopes are the ones of the simulation, and without charges it is the integral of the magnetic field in time. In glass the lines of E are the same.
//
// The stream function is the sum of the slopes along any path that doesn't go through solids. Around a charge it doesn't come back to the same value, but
// the difference is the charge: if that is a whole number of lines they are the same with any path. Inside of a charge, that is not a point, the
// path matters. So what is shown there is the field that it would have with all of it in its center, where its lines end.
//
// The lines also start and end in the surface of the lenses that conduct, and each of them has a stream function of its own.
struct ElectricLines {
    bool is_valid; // false if the solids divide the grid in too many parts
    int cells_per_side;
    // The cells of a column without solids in between are a section, the sum goes up along them. Links join each one to another in the next column
    int section_count, link_count, charge_count, region_count;
    int* column_first_section; // the last one is the end
    struct LineSection* sections;
    struct SectionLink* links; // sorted by row
    struct LineRegion* regions;
    int* row_first_link;
    int* link_order;           // from the sections that are known to the ones that are not
    struct LineCharge* charges;
    StillCharge* shown_charges; // see simulationShownCharges
    int shown_charge_count;
    LineTile* tiles;
    int* row_first_charge;     // sorted by their first row
    double* column_sums;       // for each thread
    float* row_slopes;         // two rows for each thread
    int* active_charges;       // for each thread
    float* sums;               // for each vertex, from the first row of its thread
    int vertices_per_side, thread_count; // of the last time
    double time;               // of the last time
    double spacing;            // without charges, see electricLinesSpacing
};

void electricLinesInitialize(ElectricLines* lines, MemoryArena* arena, int max_cells_per_side, int max_vertices_per_side, int max_thread_count);
// When a simulation starts. scratch is restored
void electricLinesStart(ElectricLines* lines, MemoryArena* scratch, const Simulation* simulation);
// Sums the slopes as they are now
void electricLinesUpdate(ElectricLines* lines, ThreadPool* pool, int thread_count, const Simulation* simulation, int vertices_per_side);
// Flux of D between two lines, that is also the difference between two equipotential lines: then in empty space they make squares. With charges
// lines_per_charge are the ones of the strongest charge, or more if the others would not have a whole number, or less if there are many charges. Without them it follows
// the highest and lowest values of the region where they differ the most, not at every moment because all the lines move when it changes
double electricLinesSpacing(ElectricLines* lines, const Simulation* simulation, double lines_per_charge);
// The phase of the field lines, in the first one of each pair of numbers, see linePhase. After all the pairs, a LineTile for each square
void electricLinesWritePhases(const ElectricLines* lines, ThreadPool* pool, int thread_count, const Simulation* simulation, double spacing, uint16_t* phases, int vertices_per_side);
