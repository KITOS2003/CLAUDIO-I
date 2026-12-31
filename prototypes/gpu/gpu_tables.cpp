// What the shaders of the prototype read, made from a simulation of the processor. Used by tile.cpp and by the program

struct BlockInfo { float coefficient; int mixed; };
struct MixedCell { float neighbors[4]; float diagonal, damping, source; int condition; float corners[4]; };
struct LayerCell { float left, right, bottom, top, wall, factor, damping, absorption_x, absorption_y, face_absorption_x, face_absorption_y, source; int condition; };
struct LayerFlux { float left, bottom, wall; };
struct GpuConstants { int n; float time_step, damping; int first_tile, first_stage, columns, rows, first_column, first_row, tile_shift_x, tile_shift_y, periodic; };
struct BeamBlock { int pulse, next; float values[16][2]; }; // the cells that a beam pushes in a block

static_assert(MAX_BOUNDARY_CONDITIONS == 32 && MAX_PULSES == 16);
const int GPU_VALUES_PER_STAGE = MAX_BOUNDARY_CONDITIONS + 2 * MAX_PULSES;

const int GPU_TILE_KINDS = 4; // without boundaries, with them, with simple absorbing layers and no boundaries, and with any layers and boundaries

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

static int blockOutside(int block, int blocks_per_side, bool is_periodic) {
    if (is_periodic) return (block + blocks_per_side) % blocks_per_side;
    return block < 0 ? -1 - block : block >= blocks_per_side ? 2 * blocks_per_side - 1 - block : block;
}

static int gpuPeriodicEdges(const Simulation* simulation) { return (simulation->is_periodic[0] ? 1 : 0) | (simulation->is_periodic[1] ? 2 : 0); }

// Column and row of the grid, starting at 1. Returns false if it has two walls that oscillate
static bool gpuFillLayerCell(const Simulation* simulation, int column, int row, LayerCell* result) {
    const int n = simulation->cells_per_side;
    const bool is_below = row <= simulation->first_row, is_above = row > simulation->first_row + n, is_horizontal = is_below || is_above;
    const AbsorbingLayer* layer = &simulation->layers[is_below ? EDGE_BOTTOM : is_above ? EDGE_TOP : column <= simulation->first_column ? EDGE_LEFT : EDGE_RIGHT];
    const int position = is_horizontal ? column : row;
    *result = {};
    // Nothing comes from the end of the layer
    const float before = (float)layer->along[position], after = (float)layer->along[position + 1], across = (float)layer->across[position];
    result->left = is_horizontal ? before : column == 1 ? 0.0f : across;
    result->right = is_horizontal ? after : column == simulation->columns ? 0.0f : across;
    result->bottom = !is_horizontal ? before : row == 1 ? 0.0f : across;
    result->top = !is_horizontal ? after : row == simulation->rows ? 0.0f : across;
    result->wall = (float)layer->walls[position];
    result->factor = (float)layer->factors[position];
    result->damping = (float)layer->dampings[position];
    result->absorption_x = (float)simulation->column_absorptions[column];
    result->absorption_y = (float)simulation->row_absorptions[row];
    result->face_absorption_x = (float)simulation->column_face_absorptions[column];
    result->face_absorption_y = (float)simulation->row_face_absorptions[row];
    result->condition = -1;
    for (int i = 0; i < layer->source_count; i++) {
        const LayerSource* source = &layer->sources[i];
        const BoundaryCondition* condition = &simulation->boundary_conditions[source->boundary_condition];
        if (source->position != position || source->coefficient == 0.0 || (condition->offset == 0.0 && condition->amplitude == 0.0)) continue;
        if (result->condition >= 0 && result->condition != source->boundary_condition) return false;
        result->condition = source->boundary_condition;
        result->source += (float)source->coefficient;
    }
    return true;
}

// All its cells are of the same medium, without walls. See LAYERS in tile.comp
static bool gpuLayerBlockIsSimple(const Simulation* simulation, const LayerCell* cells, int first_column, int first_row) {
    const float flux = cells[5].left, factor = cells[5].factor;
    for (int k = 0; k < 16; k++) {
        const LayerCell* cell = &cells[k];
        const int column = first_column + k % 4, row = first_row + k / 4;
        if (cell->wall != 0.0f || cell->condition >= 0 || cell->factor != factor || cell->damping != (float)simulation->damping) return false;
        if (cell->left != (column == 0 && !simulation->is_periodic[0] ? 0.0f : flux) || cell->right != (column == simulation->columns - 1 && !simulation->is_periodic[0] ? 0.0f : flux)) return false;
        if (cell->bottom != (row == 0 && !simulation->is_periodic[1] ? 0.0f : flux) || cell->top != (row == simulation->rows - 1 && !simulation->is_periodic[1] ? 0.0f : flux)) return false;
    }
    return true;
}

// The arena needs room for 130 bytes per cell, although most of it is not touched
// Returns false if the prototype can't do the scene
static bool gpuBuildTables(GpuTables* tables, const Simulation* simulation, MemoryArena* arena, int tile_size, int steps_per_pass) {
    // With the layers
    const int columns = simulation->columns, rows = simulation->rows, blocks_x = columns / 4, blocks_y = rows / 4, border = 4 * steps_per_pass;
    const int first_column = simulation->first_column, first_row = simulation->first_row, n = simulation->cells_per_side;
    const size_t cell_count = (size_t)columns * rows;
    static_assert(LAYER_CELLS % 4 == 0);
    *tables = {};
    // Nor what moves. And a tile can't have both sides of the grid
    if (simulation->charge_count > 0 || simulation->preparation || n % 4 != 0 || n < tile_size) return false;
    tables->has_slopes = simulation->has_slope_jumps;

    // The equation of every cell. Cells without fluid have zeros
    float* coefficients = memoryArenaPushArray<float>(arena, cell_count); // of the regular ones
    int* irregular_of = memoryArenaPushArray<int>(arena, cell_count);     // index plus 1
    for (int row = first_row + 1; row <= first_row + n; row++) {
        for (int run = simulation->row_first_run[row]; run < simulation->row_end_run[row]; run++) {
            const RegularRun* regular = &simulation->regular_runs[run];
            for (int i = 0; i < regular->cell_count; i++) coefficients[(size_t)(row - 1) * columns + regular->first_cell + i - row * simulation->stride - 1] = regular->coefficient;
        }
        for (int i = simulation->row_first_irregular[row]; i < simulation->row_end_irregular[row]; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            const int column = irregular->cell - row * simulation->stride - 1;
            const size_t cell = (size_t)(row - 1) * columns + column;
            // Next to a closed edge, a cell is a regular one whose neighbor outside is its own mirror image
            const bool is_outside[4] = {column == 0 && !simulation->is_periodic[0], column == columns - 1 && !simulation->is_periodic[0], row == 1 && !simulation->is_periodic[1], row == rows && !simulation->is_periodic[1]};
            int inside_count = 0;
            float coefficient = 0.0f;
            for (int j = 0; j < 4; j++) if (!is_outside[j]) { inside_count++; coefficient = irregular->neighbor_coefficients[j]; }
            // But not near a layer, that doesn't have a mirror image. The other cells are far enough to not notice it
            const bool is_near_layer = column < first_column + (first_column > 0 ? border : 0) || column >= first_column + n - (columns > first_column + n ? border : 0)
                || row <= first_row + (first_row > 0 ? border : 0) || row > first_row + n - (rows > first_row + n ? border : 0);
            bool is_regular = !is_near_layer && inside_count < 4 && irregular->source_count == 0 && irregular->damping == (Real)simulation->damping
                && fabsf(irregular->diagonal - (float)inside_count * coefficient) <= 1e-6f * irregular->diagonal;
            for (int j = 0; j < 4; j++) is_regular = is_regular && fabsf(irregular->neighbor_coefficients[j] - (is_outside[j] ? 0.0f : coefficient)) <= 1e-6f * coefficient && irregular->corner_coefficients[j] == 0.0f;
            if (is_regular) coefficients[cell] = coefficient;
            else irregular_of[cell] = i + 1;
        }
    }

    tables->blocks = memoryArenaPushArray<BlockInfo>(arena, (size_t)blocks_x * blocks_y);
    MixedCell* mixed_cells = memoryArenaPushArrayUncleared<MixedCell>(arena, cell_count);
    int mixed_count = 0;
    tables->layer_cells = memoryArenaPushArrayUncleared<LayerCell>(arena, cell_count - (size_t)n * n);
    bool* is_simple = memoryArenaPushArray<bool>(arena, (size_t)blocks_x * blocks_y); // of the ones of the layers
    bool* is_solid = memoryArenaPushArray<bool>(arena, (size_t)blocks_x * blocks_y);
    for (int block = 0; block < blocks_x * blocks_y; block++) {
        const int first_block_column = block % blocks_x * 4, first_block_row = block / blocks_x * 4;
        const size_t first = (size_t)first_block_row * columns + first_block_column;
        BlockInfo* info = tables->blocks + block;
        if (first_block_column < first_column || first_block_column >= first_column + n || first_block_row < first_row || first_block_row >= first_row + n) {
            *info = {0.0f, -2 - tables->layer_cell_count};
            for (int k = 0; k < 16; k++) {
                if (!gpuFillLayerCell(simulation, first_block_column + k % 4 + 1, first_block_row + k / 4 + 1, &tables->layer_cells[tables->layer_cell_count++])) return false;
            }
            is_simple[tables->layer_cell_count / 16 - 1] = gpuLayerBlockIsSimple(simulation, &tables->layer_cells[tables->layer_cell_count - 16], first_block_column, first_block_row);
            continue;
        }
        *info = {coefficients[first], -1};
        bool is_uniform = true;
        for (int k = 0; k < 16; k++) {
            const size_t cell = first + (size_t)(k / 4) * columns + k % 4;
            is_uniform = is_uniform && irregular_of[cell] == 0 && coefficients[cell] == info->coefficient;
        }
        is_solid[block] = is_uniform && info->coefficient == 0.0f;
        if (is_uniform) continue;
        info->mixed = mixed_count;
        for (int k = 0; k < 16; k++) {
            const size_t cell = first + (size_t)(k / 4) * columns + k % 4;
            MixedCell* mixed = &mixed_cells[mixed_count++];
            const float c = coefficients[cell];
            *mixed = {{c, c, c, c}, 4.0f * c, c > 0.0f ? (float)simulation->damping : 0.0f, 0.0f, -1, {}};
            if (irregular_of[cell] == 0) continue;
            const IrregularCell* irregular = &simulation->irregular_cells[irregular_of[cell] - 1];
            for (int j = 0; j < 4; j++) {
                mixed->neighbors[j] = (float)irregular->neighbor_coefficients[j];
                mixed->corners[j] = (float)irregular->corner_coefficients[j];
            }
            mixed->diagonal = irregular->diagonal;
            mixed->damping = irregular->damping;
            for (int i = 0; i < irregular->source_count; i++) {
                const BoundarySource* source = &simulation->sources[irregular->first_source + i];
                const BoundaryCondition* condition = &simulation->boundary_conditions[source->boundary_condition];
                if (source->coefficient == 0.0 || (condition->offset == 0.0 && condition->amplitude == 0.0)) continue;
                if (mixed->condition >= 0 && mixed->condition != source->boundary_condition) return false; // two walls that oscillate
                mixed->condition = source->boundary_condition;
                mixed->source += (float)source->coefficient;
            }
        }
    }

    tables->mixed_cells = mixed_cells;
    tables->mixed_count = mixed_count;

    // Beams
    const int block_count = blocks_x * blocks_y;
    tables->first_beams = memoryArenaPushArrayUncleared<int>(arena, block_count);
    for (int block = 0; block < block_count; block++) tables->first_beams[block] = -1;
    const int beam_run_count = simulation->row_first_beam_run ? simulation->row_first_beam_run[rows + 1] : 0;
    size_t max_beam_blocks = 0;
    for (int i = 0; i < beam_run_count; i++) max_beam_blocks += simulation->beam_runs[i].cell_count / 4 + 2;
    tables->beam_blocks = memoryArenaPushArrayUncleared<BeamBlock>(arena, max_beam_blocks);
    for (int i = 0; i < beam_run_count; i++) {
        const BeamRun* run = &simulation->beam_runs[i];
        const int row = run->first_cell / simulation->stride - 1, run_column = run->first_cell % simulation->stride - 1;
        for (int j = 0; j < run->cell_count; j++) {
            const int column = run_column + j, block = row / 4 * blocks_x + column / 4;
            int index = tables->first_beams[block];
            while (index >= 0 && tables->beam_blocks[index].pulse != run->pulse) index = tables->beam_blocks[index].next;
            if (index < 0) {
                index = tables->beam_block_count++;
                tables->beam_blocks[index] = {run->pulse, tables->first_beams[block], {}};
                tables->first_beams[block] = index;
            }
            for (int k = 0; k < 2; k++) tables->beam_blocks[index].values[row % 4 * 4 + column % 4][k] += (float)simulation->beam_values[run->first_value + 2 * j + k];
        }
    }

    // Tiles without boundaries first, and then the ones with them
    const int inner = tile_size - 2 * border, tiles_x = (columns + inner - 1) / inner, tiles_y = (rows + inner - 1) / inner;
    tables->tile_shift_x = (tiles_x * inner - columns) / 8 * 4;
    tables->tile_shift_y = (tiles_y * inner - rows) / 8 * 4;
    tables->tiles = memoryArenaPushArray<uint32_t>(arena, (size_t)tiles_x * tiles_y);
    int tile_count = 0;
    for (int kind = 0; kind < GPU_TILE_KINDS; kind++) {
        for (int tile = 0; tile < tiles_x * tiles_y; tile++) {
            const int column = tile % tiles_x, row = tile / tiles_x;
            const int first_column = (column * inner - tables->tile_shift_x - border) / 4, first_row = (row * inner - tables->tile_shift_y - border) / 4;
            bool has_fluid = false, has_mixed = false, has_layer = false, has_complex_layer = false;
            for (int i = 0; i < tile_size / 4; i++) {
                for (int j = 0; j < tile_size / 4; j++) {
                    const int y = first_row + i, x = first_column + j;
                    if (blockOutside(x, blocks_x, simulation->is_periodic[0]) < 0 || blockOutside(y, blocks_y, simulation->is_periodic[1]) < 0) continue; // far outside, not needed
                    const int block = blockOutside(y, blocks_y, simulation->is_periodic[1]) * blocks_x + blockOutside(x, blocks_x, simulation->is_periodic[0]);
                    const bool is_inner = i >= steps_per_pass && i < tile_size / 4 - steps_per_pass && j >= steps_per_pass && j < tile_size / 4 - steps_per_pass;
                    has_fluid = has_fluid || (is_inner && x >= 0 && y >= 0 && x < blocks_x && y < blocks_y && !is_solid[block]);
                    has_mixed = has_mixed || tables->blocks[block].mixed >= 0 || tables->first_beams[block] >= 0;
                    if (tables->blocks[block].mixed < -1) {
                        has_layer = true;
                        has_complex_layer = has_complex_layer || !is_simple[(-2 - tables->blocks[block].mixed) / 16];
                    }
                }
            }
            if (!has_fluid || (has_layer ? (has_mixed || has_complex_layer ? 3 : 2) : has_mixed ? 1 : 0) != kind) continue;
            tables->tiles[tile_count++] = (uint32_t)column | (uint32_t)row << 16;
            tables->tile_counts[kind]++;
        }
    }
    tables->tile_count = tile_count;
    tables->solid_tile_count = tiles_x * tiles_y - tile_count;
    return true;
}

static size_t gpuFieldsSize(const Simulation* simulation, int format) {
    const size_t cell_count = (size_t)simulation->columns * simulation->rows;
    return format == 2 ? cell_count / 16 * 72 : cell_count * 8;
}

// Where the processor has the values that a layer adds to the fluxes of a cell of the grid, starting at 1
static size_t gpuLayerFluxIndex(const Simulation* simulation, int column, int row) {
    const bool is_in_row = row > simulation->first_row && row <= simulation->first_row + simulation->cells_per_side;
    return layerRowOffset(simulation, row) + column + (is_in_row && column > simulation->first_column ? rightLayerShift(simulation) : 0);
}

// Like the buffers of the shader: with format 2, blocks with a scale and 16 bits
static void gpuPackFields(const Simulation* simulation, const BlockInfo* blocks, int format, void* fields, LayerFlux* layer_fluxes) {
    const int columns = simulation->columns, blocks_x = columns / 4, block_count = blocks_x * (simulation->rows / 4);
    for (int block = 0; block < block_count; block++) {
        float u[16], v[16], most[2] = {1e-30f, 1e-30f};
        for (int k = 0; k < 16; k++) {
            const int row = block / blocks_x * 4 + k / 4, column = block % blocks_x * 4 + k % 4, cell = (row + 1) * simulation->stride + column + 1;
            u[k] = simulation->fields.displacement[cell];
            v[k] = simulation->fields.velocity[cell];
            most[0] = fmaxf(most[0], fabsf(u[k]));
            most[1] = fmaxf(most[1], fabsf(v[k]));
            if (format == 0) {
                float* result = (float*)fields + 2 * ((size_t)row * columns + column);
                result[0] = u[k];
                result[1] = v[k];
            }
            if (blocks[block].mixed < -1) {
                const size_t index = gpuLayerFluxIndex(simulation, column + 1, row + 1);
                Real* const* fluxes = simulation->fields.layer_fluxes;
                layer_fluxes[-2 - blocks[block].mixed + k] = {(float)fluxes[0][index], (float)fluxes[1][index], (float)fluxes[2][index]};
            }
        }
        if (format != 2) continue;
        uint32_t* result = (uint32_t*)fields + (size_t)block * 18;
        memcpy(result, most, sizeof(most));
        for (int k = 0; k < 16; k++) result[2 + k] = ((uint32_t)lrintf(u[k] / most[0] * 32767.0f) & 0xffff) | (uint32_t)lrintf(v[k] / most[1] * 32767.0f) << 16;
    }
}

// The opposite. Only the cells with fluid, the others are always 0
static void gpuUnpackFields(Simulation* simulation, const BlockInfo* blocks, int format, const void* fields, const LayerFlux* layer_fluxes) {
    const int columns = simulation->columns, blocks_x = columns / 4;
    for (int row = 0; row < simulation->rows; row++) {
        for (int column = 0; column < columns; column++) {
            const int cell = (row + 1) * simulation->stride + column + 1;
            if (!simulation->has_fluid[cell]) continue;
            const size_t block = (size_t)(row / 4) * blocks_x + column / 4;
            const int k = row % 4 * 4 + column % 4;
            float values[2];
            if (format == 2) {
                const uint32_t* start = (const uint32_t*)fields + block * 18;
                const uint32_t bits = start[2 + k];
                memcpy(values, start, sizeof(values));
                values[0] *= (float)(int16_t)(bits & 0xffff) / 32767.0f;
                values[1] *= (float)(int16_t)(bits >> 16) / 32767.0f;
            } else memcpy(values, (const float*)fields + 2 * ((size_t)row * columns + column), sizeof(values));
            simulation->fields.displacement[cell] = values[0];
            simulation->fields.velocity[cell] = values[1];
            if (blocks[block].mixed < -1) {
                const LayerFlux* flux = &layer_fluxes[-2 - blocks[block].mixed + k];
                const size_t index = gpuLayerFluxIndex(simulation, column + 1, row + 1);
                simulation->fields.layer_fluxes[0][index] = flux->left;
                simulation->fields.layer_fluxes[1][index] = flux->bottom;
                simulation->fields.layer_fluxes[2][index] = flux->wall;
            }
        }
    }
}

// Of the boundary conditions and the beams, for each stage from a time
static void gpuStageValues(const Simulation* simulation, double time, double time_step, int stage_count, float* values) {
    for (int stage = 0; stage < stage_count; stage++) {
        for (int i = 0; i < simulation->boundary_condition_count; i++) {
            const BoundaryCondition* condition = &simulation->boundary_conditions[i];
            double value = condition->offset;
            for (int moment = 0; moment < 3; moment++) {
                value += STAGE_WEIGHTS[stage % 4][moment] * condition->amplitude * sin(condition->angular_frequency * (time + (stage / 4 + 0.5 * moment) * time_step) + condition->phase * M_PI / 180.0);
            }
            values[stage * GPU_VALUES_PER_STAGE + i] = (float)value;
        }
        for (int i = 0; i < MAX_PULSES; i++) {
            double cosine = 0.0, sine = 0.0;
            for (int moment = 0; moment < 3 && simulation->beam_frequencies[i] != 0.0; moment++) {
                const double phase = simulation->beam_frequencies[i] * (time + (stage / 4 + 0.5 * moment) * time_step);
                const double growth = fmin(phase / (2.0 * M_PI * BEAM_START_PERIODS), 1.0), envelope = growth * growth * (3.0 - 2.0 * growth);
                cosine += STAGE_WEIGHTS[stage % 4][moment] * envelope * cos(phase);
                sine += STAGE_WEIGHTS[stage % 4][moment] * envelope * sin(phase);
            }
            values[stage * GPU_VALUES_PER_STAGE + MAX_BOUNDARY_CONDITIONS + 2 * i] = (float)cosine;
            values[stage * GPU_VALUES_PER_STAGE + MAX_BOUNDARY_CONDITIONS + 2 * i + 1] = (float)sine;
        }
    }
}
