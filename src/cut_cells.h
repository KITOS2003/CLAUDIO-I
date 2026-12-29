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
    int* first_fragment;           // -1 if the cell has none
    BoundaryFragment* fragments;
    int fragment_count;
};

// The result is allocated in arena. The scene must be valid. Returns false if its
// boundary is too complex for the available memory. The order of the fragments can
// change between calls, but not the order of the ones of each cell.
bool cutCellsCompute(CutCells* cells, MemoryArena* arena, ThreadPool* pool, int thread_count, const Scene* scene, int cells_per_side);
