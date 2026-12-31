// What the shaders of the prototype read, made from a simulation of the processor. Used by tile.cpp and by the program

struct BlockInfo { float coefficient; int mixed; };
struct MixedCell { float neighbors[4]; float diagonal, damping, source; int condition; float corners[4]; };

struct GpuTables {
    BlockInfo* blocks; // of 4x4 cells
    MixedCell* mixed_cells;
    int mixed_count;
    bool has_slopes;
    uint32_t* tiles;    // the ones without boundaries first. Column and row, 16 bits each
    int tile_counts[2]; // without boundaries and with them
    int tiles_per_side;
};

static int blockOutside(int block, int blocks_per_side) { return block < 0 ? -1 - block : block >= blocks_per_side ? 2 * blocks_per_side - 1 - block : block; }

// Takes out what the prototype doesn't have: absorbing and periodic edges are closed, and there are no beams, charges nor motions
static void gpuSimplifyScene(Scene* scene) {
    const int closed = sceneAddBoundaryCondition(scene, {BOUNDARY_NEUMANN, 0.0, 0.0, 0.0, 0.0, "closed_edge"});
    for (int& condition : scene->edge_conditions) {
        const BoundaryType type = scene->boundary_conditions[condition].type;
        if (type == BOUNDARY_ABSORBING || type == BOUNDARY_PERIODIC) condition = closed;
    }
    int kept = 0;
    for (int i = 0; i < scene->pulse_count; i++) if (scene->pulses[i].angular_frequency == 0.0 && !scene->pulses[i].is_charge) scene->pulses[kept++] = scene->pulses[i];
    for (int i = kept; i < scene->pulse_count; i++) scene->pulses[i] = {};
    scene->pulse_count = kept;
    if (kept == 0) sceneAddPulse(scene, {-0.6, -0.7}, 0.08, 1.0);
    for (int i = 0; i < scene->shape_count; i++) scene->shapes[i].motion = {};
}

// The arena needs room for 60 bytes per cell, although most of it is not touched
// Returns false if the prototype can't do the scene
static bool gpuBuildTables(GpuTables* tables, const Simulation* simulation, MemoryArena* arena, int tile_size, int steps_per_pass) {
    const int n = simulation->cells_per_side, blocks_per_side = n / 4;
    const size_t cell_count = (size_t)n * n;
    *tables = {};
    tables->has_slopes = simulation->has_slope_jumps;

    // The equation of every cell. Cells without fluid have zeros
    float* coefficients = memoryArenaPushArray<float>(arena, cell_count); // of the regular ones
    int* irregular_of = memoryArenaPushArray<int>(arena, cell_count);     // index plus 1
    for (int row = 1; row <= n; row++) {
        for (int run = simulation->row_first_run[row]; run < simulation->row_end_run[row]; run++) {
            const RegularRun* regular = &simulation->regular_runs[run];
            for (int i = 0; i < regular->cell_count; i++) coefficients[(size_t)(row - 1) * n + regular->first_cell + i - row * simulation->stride - 1] = regular->coefficient;
        }
        for (int i = simulation->row_first_irregular[row]; i < simulation->row_end_irregular[row]; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            const int column = irregular->cell - row * simulation->stride - 1;
            const size_t cell = (size_t)(row - 1) * n + column;
            // Next to a closed edge, a cell is a regular one whose neighbor outside is its own mirror image
            const bool is_outside[4] = {column == 0, column == n - 1, row == 1, row == n};
            int inside_count = 0;
            float coefficient = 0.0f;
            for (int j = 0; j < 4; j++) if (!is_outside[j]) { inside_count++; coefficient = irregular->neighbor_coefficients[j]; }
            bool is_regular = inside_count < 4 && irregular->source_count == 0 && irregular->damping == (Real)simulation->damping
                && fabsf(irregular->diagonal - (float)inside_count * coefficient) <= 1e-6f * irregular->diagonal;
            for (int j = 0; j < 4; j++) is_regular = is_regular && fabsf(irregular->neighbor_coefficients[j] - (is_outside[j] ? 0.0f : coefficient)) <= 1e-6f * coefficient && irregular->corner_coefficients[j] == 0.0f;
            if (is_regular) coefficients[cell] = coefficient;
            else irregular_of[cell] = i + 1;
        }
    }

    tables->blocks = memoryArenaPushArray<BlockInfo>(arena, (size_t)blocks_per_side * blocks_per_side);
    MixedCell* mixed_cells = memoryArenaPushArrayUncleared<MixedCell>(arena, cell_count);
    int mixed_count = 0;
    bool* is_solid = memoryArenaPushArray<bool>(arena, (size_t)blocks_per_side * blocks_per_side);
    for (int block = 0; block < blocks_per_side * blocks_per_side; block++) {
        const size_t first = (size_t)(block / blocks_per_side) * 4 * n + block % blocks_per_side * 4;
        BlockInfo* info = tables->blocks + block;
        *info = {coefficients[first], -1};
        bool is_uniform = true;
        for (int k = 0; k < 16; k++) {
            const size_t cell = first + (size_t)(k / 4) * n + k % 4;
            is_uniform = is_uniform && irregular_of[cell] == 0 && coefficients[cell] == info->coefficient;
        }
        is_solid[block] = is_uniform && info->coefficient == 0.0f;
        if (is_uniform) continue;
        info->mixed = mixed_count;
        for (int k = 0; k < 16; k++) {
            const size_t cell = first + (size_t)(k / 4) * n + k % 4;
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

    // Tiles without boundaries first, and then the ones with them
    const int border = 4 * steps_per_pass, inner = tile_size - 2 * border, tiles_per_side = (n + inner - 1) / inner;
    tables->tiles_per_side = tiles_per_side;
    tables->tiles = memoryArenaPushArray<uint32_t>(arena, (size_t)tiles_per_side * tiles_per_side);
    int tile_count = 0;
    for (int kind = 0; kind < 2; kind++) {
        for (int tile = 0; tile < tiles_per_side * tiles_per_side; tile++) {
            const int column = tile % tiles_per_side, row = tile / tiles_per_side;
            const int first_column = (column * inner - border) / 4, first_row = (row * inner - border) / 4;
            bool has_fluid = false, has_mixed = false;
            for (int i = 0; i < tile_size / 4; i++) {
                for (int j = 0; j < tile_size / 4; j++) {
                    const int y = first_row + i, x = first_column + j;
                    if (blockOutside(x, blocks_per_side) < 0 || blockOutside(y, blocks_per_side) < 0) continue; // far outside, not needed
                    const int block = blockOutside(y, blocks_per_side) * blocks_per_side + blockOutside(x, blocks_per_side);
                    const bool is_inner = i >= steps_per_pass && i < tile_size / 4 - steps_per_pass && j >= steps_per_pass && j < tile_size / 4 - steps_per_pass;
                    has_fluid = has_fluid || (is_inner && x < blocks_per_side && y < blocks_per_side && !is_solid[block]);
                    has_mixed = has_mixed || tables->blocks[block].mixed >= 0;
                }
            }
            if (!has_fluid || has_mixed != (kind == 1)) continue;
            tables->tiles[tile_count++] = (uint32_t)column | (uint32_t)row << 16;
            tables->tile_counts[kind]++;
        }
    }
    return true;
}

// Like the buffers of the shader: with format 2, blocks with a scale and 16 bits
static void gpuPackFields(const Simulation* simulation, int format, void* fields) {
    const int n = simulation->cells_per_side, blocks_per_side = n / 4;
    for (int block = 0; block < blocks_per_side * blocks_per_side; block++) {
        float u[16], v[16], most[2] = {1e-30f, 1e-30f};
        for (int k = 0; k < 16; k++) {
            const int row = block / blocks_per_side * 4 + k / 4, column = block % blocks_per_side * 4 + k % 4, cell = simulationCell(simulation, column, row);
            u[k] = simulation->fields.displacement[cell];
            v[k] = simulation->fields.velocity[cell];
            most[0] = fmaxf(most[0], fabsf(u[k]));
            most[1] = fmaxf(most[1], fabsf(v[k]));
            if (format == 0) {
                float* result = (float*)fields + 2 * ((size_t)row * n + column);
                result[0] = u[k];
                result[1] = v[k];
            }
        }
        if (format != 2) continue;
        uint32_t* result = (uint32_t*)fields + (size_t)block * 18;
        memcpy(result, most, sizeof(most));
        for (int k = 0; k < 16; k++) result[2 + k] = ((uint32_t)lrintf(u[k] / most[0] * 32767.0f) & 0xffff) | (uint32_t)lrintf(v[k] / most[1] * 32767.0f) << 16;
    }
}

// The opposite. Only the cells with fluid, the others are always 0
static void gpuUnpackFields(Simulation* simulation, int format, const void* fields) {
    const int n = simulation->cells_per_side;
    for (int row = 0; row < n; row++) {
        for (int column = 0; column < n; column++) {
            const int cell = simulationCell(simulation, column, row);
            if (!simulation->has_fluid[cell]) continue;
            float values[2];
            if (format == 2) {
                const uint32_t* block = (const uint32_t*)fields + ((size_t)(row / 4) * (n / 4) + column / 4) * 18;
                const uint32_t bits = block[2 + row % 4 * 4 + column % 4];
                memcpy(values, block, sizeof(values));
                values[0] *= (float)(int16_t)(bits & 0xffff) / 32767.0f;
                values[1] *= (float)(int16_t)(bits >> 16) / 32767.0f;
            } else memcpy(values, (const float*)fields + 2 * ((size_t)row * n + column), sizeof(values));
            simulation->fields.displacement[cell] = values[0];
            simulation->fields.velocity[cell] = values[1];
        }
    }
}

// Of the boundary conditions, for each stage from a time
static void gpuBoundaryValues(const Simulation* simulation, double time, double time_step, int stage_count, float* values) {
    for (int stage = 0; stage < stage_count; stage++) {
        for (int i = 0; i < simulation->boundary_condition_count; i++) {
            const BoundaryCondition* condition = &simulation->boundary_conditions[i];
            double value = condition->offset;
            for (int moment = 0; moment < 3; moment++) {
                value += STAGE_WEIGHTS[stage % 4][moment] * condition->amplitude * sin(condition->angular_frequency * (time + (stage / 4 + 0.5 * moment) * time_step) + condition->phase * M_PI / 180.0);
            }
            values[stage * MAX_BOUNDARY_CONDITIONS + i] = (float)value;
        }
    }
}
