#pragma once

#include "memory_arena.h"
#include "scene.h"
#include "thread_pool.h"

#include <stdint.h>

// The boundaries of moving shapes are different ones for each shape. A surface is a boundary
// condition, plus this number of them for each shape before it and one more. The ones of
// what does not move are only the condition.
static inline int surfaceOf(int boundary_condition, int moving_shape) { return boundary_condition + MAX_BOUNDARY_CONDITIONS * (moving_shape + 1); }
static inline int surfaceCondition(int surface) { return surface < 0 ? -1 : surface % MAX_BOUNDARY_CONDITIONS; }
static inline int surfaceMovingShape(int surface) { return surface < 0 ? -1 : surface / MAX_BOUNDARY_CONDITIONS - 1; } // -1 if it does not move

// Piece of the boundary inside of a cell. Lengths and positions are measured in
// cells, positions relative to the center of the cell.
struct BoundaryFragment {
    int surface;
    int next;       // next fragment of the same cell, -1 at the end
    Vector2 normal; // points out of the fluid, its norm is the length of the fragment
    Vector2 position_sum;
    double weight_sum;
};

// Where the segment between the centers of two neighboring cells crosses the
// boundary: 0 is the center of the lower cell and 1 the center of the upper one.
struct CenterCrossing {
    float first, last; // negative if there is no crossing
    int16_t first_surface, last_surface;
};

// Along the segment between the centers of two neighboring cells, or the part of it
// that has fluid. The stiffness is 1 / slope_ratio inside of a lens and 1 outside.
struct SegmentStiffness {
    double mean, inverse_mean;
    // The potential of a flux that crosses the lenses goes from 0 to 1 along the segment
    // with a slope proportional to 1 / stiffness. This is the integral of it by the stiffness
    double upper_share; // -1 where the stiffness changes little by little, next to a lens that moves
};

// What there is along the same segment, for lenses that conduct
struct SegmentMedia {
    float lower_part;      // of the fluid, that is of the first medium. 1 if there is only one, and negative if they change more than once
    float conductivity;    // mean in the fluid
    float push;            // the same for conductivity * push
    uint8_t lower, upper;  // the first and the last one, in CutCells.media
    uint8_t lower_shape, upper_shape; // of the scene, for those two. 0 outside of the lenses
    uint8_t switch_medium; // if there is a switch, or the one that conducts the most of them, 0 without any. And what it has of the means
    float switch_conductivity, switch_push;
    uint8_t push_medium;   // the one of push. If there are batteries that change in time in another way, only the strongest one counts
};

// The one outside of the lenses is the first one. Lenses that are equal are the same
struct Medium {
    double density, stiffness, conductivity;
    Vector2 push; // the electromotive field, turned like the slopes: E is the slope turned 90 degrees clockwise
    double frequency, phase, rise_time; // of push in time, see Shape. The phase is in radians
    int switch_shape; // one more than its index if it is a switch. Each one is another medium, they don't change together
};

static inline bool mediaChangeTogether(const Medium* a, const Medium* b) {
    return a->frequency == b->frequency && a->phase == b->phase && a->rise_time == b->rise_time;
}

// Geometry of the fluid inside of every cell. Arrays have one extra cell in
// each side of the grid: cell (column, row) is at (row + 1) * stride + column + 1
struct CutCells {
    struct MovingGeometry* moving; // null if nothing moves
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
    SegmentMedia* segment_media[2]; // the same segments. Null if no lens conducts
    int medium_count;
    Medium media[MAX_SHAPES + 1];
    // The surface of the lenses that can move is LENS_SURFACE_CELLS wide: a sharp one sends ripples each time that it crosses a
    // cell, and in the velocity they don't get smaller with more cells. They are over the ones that don't move. Null without them
    uint8_t* moving_lens;          // one more than the index of the shape, 0 without any
    float* drag_density;           // how much the density is over the stiffness, only the part of moving lenses. Never negative
    uint8_t* lens_tiles;           // the ones where some cell has moving_lens
    int* first_fragment;           // -1 if the cell has none
    BoundaryFragment* fragments;
    int fragment_count;
};

// When something moves only the cells near it are computed again, in squares of this many
// cells. The geometry can only change up to TRACED_MARGIN cells away from a moving boundary, and
// the equations up to TOUCHED_MARGIN: they depend on the neighbors, and the mass on the neighbors of those.
const int TILE_CELLS = 8;
const double LENS_SURFACE_CELLS = 4.0;
const int TRACED_MARGIN = 2;
const int TOUCHED_MARGIN = 6;

// To start with the shapes in other places
struct GeometryStart {
    double time;
    uint64_t movable_shapes;    // the ones that can be dragged, besides the ones with a motion
    Vector2 shifts[MAX_SHAPES]; // how far they have been dragged
};

struct MovingGeometry {
    Placement placements[MAX_SHAPES];
    Vector2 centers[MAX_SHAPES]; // of the shapes at the start
    uint64_t movable_shapes;
    Vector2 shifts[MAX_SHAPES], shift_velocities[MAX_SHAPES]; // added to the motions of the scene
    double own_speeds[MAX_SHAPES], max_speed; // of any point of the shapes, at any time, without what they are dragged
    int tiles_per_side;
    // Tiles near the shapes that have changed, before the last movement or after it: with the traced margin [0] and with the touched one [1]
    uint8_t* tiles[2];
    uint8_t* near_tiles[2]; // near them now
    struct EdgeBuckets* buckets;
    struct TraceTask* task;
    int* free_fragments;
};

// To go over a row of cells, from 0 to cells_per_side, where some tiles have been touched. They are
// tile_stride from each other, and tile starts at 0. Without tiles it is a single interval.
static inline bool nextTouchedCells(const uint8_t* tiles, int tile_stride, int cells_per_side, int* tile, int* first, int* last) {
    if (!tiles) {
        *first = 0;
        *last = cells_per_side;
        return (*tile)++ == 0;
    }
    const int tile_count = (cells_per_side + TILE_CELLS - 1) / TILE_CELLS;
    while (*tile < tile_count && !tiles[*tile * tile_stride]) (*tile)++;
    if (*tile >= tile_count) return false;
    *first = *tile * TILE_CELLS;
    while (*tile < tile_count && tiles[*tile * tile_stride]) (*tile)++;
    *last = *tile * TILE_CELLS < cells_per_side ? *tile * TILE_CELLS : cells_per_side;
    return true;
}

// The result is allocated in arena. The scene must be valid. Returns false if its
// boundary is too complex for the available memory. The order of the fragments can
// change between calls, but not the order of the ones of each cell.
bool cutCellsCompute(CutCells* cells, MemoryArena* arena, ThreadPool* pool, int thread_count, const Scene* scene, int cells_per_side, const GeometryStart* start = nullptr);
// Takes the moving shapes to where they are at some time, and computes the cells of the traced tiles
// again. Shapes must move less than a cell each time. Returns false if there are too many fragments, then some are missing.
bool cutCellsMove(CutCells* cells, ThreadPool* pool, int thread_count, const Scene* scene, double time);
