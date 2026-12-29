#pragma once

#include "memory_arena.h"
#include "scene.h"
#include "thread_pool.h"

#include <stdint.h>

// Piece of the boundary inside of a cell. Lengths and positions are measured in
// cells, positions relative to the center of the cell.
struct BoundaryFragment {
    int boundary_condition;
    int next;       // next fragment of the same cell, -1 at the end
    Vector2 normal; // points out of the fluid, its norm is the length of the fragment
    Vector2 position_sum;
    double weight_sum;
};

// Where the segment between the centers of two neighboring cells crosses the
// boundary: 0 is the center of the lower cell and 1 the center of the upper one.
struct CenterCrossing {
    float first, last; // negative if there is no crossing
    int16_t first_condition, last_condition;
};

// Along the segment between the centers of two neighboring cells, or the part of it
// that has fluid. The stiffness is 1 / slope_ratio inside of a lens and 1 outside.
struct SegmentStiffness {
    double mean, inverse_mean;
    // The potential of a flux that crosses the lenses goes from 0 to 1 along the segment
    // with a slope proportional to 1 / stiffness. This is the integral of it by the stiffness
    double upper_share;
};

// Geometry of the fluid inside of every cell. Arrays have one extra cell in
// each side of the grid: cell (column, row) is at (row + 1) * stride + column + 1
struct CutCells {
    int cells_per_side;
    int stride;
    double* volume;                // fluid fraction of the cell
    double* mass;                  // integral of the density in the fluid, relative to the one outside of the lenses. The same array as volume without lenses
    double* aperture[2];           // fluid fraction of the left [0] and bottom [1] faces
    CenterCrossing* crossing[2];   // towards the left [0] and bottom [1] neighbors
    uint8_t* center_is_solid;
    // Both are null if the slope is continuous in the boundary of all the lenses
    double* stiffness;             // integral in the fluid
    SegmentStiffness* segment_stiffness[2]; // towards the left [0] and bottom [1] neighbors, also through the edges of the domain as if they were periodic
    int* first_fragment;           // -1 if the cell has none
    BoundaryFragment* fragments;
    int fragment_count;
};

// The result is allocated in arena. The scene must be valid. Returns false if its
// boundary is too complex for the available memory. The order of the fragments can
// change between calls, but not the order of the ones of each cell.
bool cutCellsCompute(CutCells* cells, MemoryArena* arena, ThreadPool* pool, int thread_count, const Scene* scene, int cells_per_side);
