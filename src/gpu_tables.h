#pragma once

#include "memory_arena.h"
#include "simulation.h"

#include <stdint.h>

// What the shaders of the simulation read, made from the one of the processor. The cells go in blocks of 4 x 4, and the
// structs must match shaders/simulation_steps.comp

const int GPU_TILE_SIZE = 64; // cells per side of a tile with its border, that is lost in each pass

struct BlockInfo { float coefficient; int mixed; };
struct MixedCell { float neighbors[4]; float diagonal, damping, source; int condition; float corners[4]; };
struct LayerCell { float left, right, bottom, top, wall, factor, damping, absorption_x, absorption_y, face_absorption_x, face_absorption_y, source; int condition; };
struct LayerFlux { float left, bottom, wall; };
struct GpuConstants { int n; float time_step, damping; int first_tile, first_stage, columns, rows, first_column, first_row, tile_shift_x, tile_shift_y, periodic; }; // see gpuPeriodicEdges
struct BeamBlock { int pulse, next; float values[16][2]; }; // the cells that a beam pushes in a block

static_assert(MAX_BOUNDARY_CONDITIONS == 32 && MAX_PULSES == 16);
const int GPU_VALUES_PER_STAGE = MAX_BOUNDARY_CONDITIONS + 2 * MAX_PULSES;

const int GPU_TILE_KINDS = 4; // without boundaries, with them or beams, with simple absorbing layers and no boundaries, and with any layers and boundaries

struct GpuTables {
    BlockInfo* blocks; // of 4x4 cells
    MixedCell* mixed_cells;
    int mixed_count;
    bool has_slopes;
    LayerCell* layer_cells; // of the blocks behind the absorbing edges
    int layer_cell_count;
    uint32_t* tiles; // by kind. Column and row, 16 bits each
    int tile_counts[GPU_TILE_KINDS];
    int tile_count, solid_tile_count;
    BeamBlock* beam_blocks;
    int beam_block_count; // 0 without beams
    int* first_beams;     // for each block, or -1
    int tile_shift_x, tile_shift_y; // cells of the first tiles that are out of the grid, so that what is left over is at both sides
};

// 1 along x, 2 along y
int gpuPeriodicEdges(const Simulation* simulation);

// The arena needs room for GPU_TABLE_BYTES_PER_CELL, with the layers, although most of it is not touched. Returns false if the
// shaders can't do the scene: charges, shapes that move, a cell with two walls that oscillate, or a grid smaller than a tile
const size_t GPU_TABLE_BYTES_PER_CELL = 130;
bool gpuBuildTables(GpuTables* tables, const Simulation* simulation, MemoryArena* arena, int steps_per_pass);

// The fields, with 32 bits or with 16 and a scale for each block. The opposite only writes the cells with fluid, the others are always 0
size_t gpuFieldsSize(const Simulation* simulation, int bits);
void gpuPackFields(const Simulation* simulation, const BlockInfo* blocks, int bits, void* fields, LayerFlux* layer_fluxes);
void gpuUnpackFields(Simulation* simulation, const BlockInfo* blocks, int bits, const void* fields, const LayerFlux* layer_fluxes);

// GPU_VALUES_PER_STAGE for each stage of some steps, see simulationStageValues
void gpuStageValues(const Simulation* simulation, double time, double time_step, int step_count, float* values);
