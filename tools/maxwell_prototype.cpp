// Prototype: Maxwell's equations with the magnetic field H in the cells and the electric displacement D in their faces, in place
// of the integral of H and the trail of the charges. D is kept as the slope that it is in the simulation, turned by 90 degrees
// and with its units: slope_t = grad(H) + p, density H_t = div(stiffness * slope). The geometry, the coefficients and the static
// field are the ones of the simulation, and also what moves its shapes. The Runge-Kutta is only for shapes that don't move.
//
// It only compiles with the src of the commit a901d26. The simulation has this loop since then, but not the shapes that move, that are here
//
// Usage: maxwell_prototype compare SCENE CELLS TIME       the largest difference of H with the simulation, with the same time steps
//        maxwell_prototype converge SCENE CELLS TIME      errors of each one, against the simulation with 3 times more cells
//        maxwell_prototype time SCENE CELLS THREADS       milliseconds for each 0.01 units of time
//        maxwell_prototype check SCENE CELLS TIME         that the threads don't change the leapfrog, and its highest wave at the end
//
// The leapfrog can also use the integral of the wave in all the cells in place of the slopes, without charges: the same equations with
// two numbers in each cell and not three
#include "base.cpp"
#include "cut_cells.cpp"
#include "memory_arena.cpp"
#include "scene.cpp"
#include "scene_file.cpp"
#include "simulation.cpp"
#include "thread_pool.cpp"
#include <stdlib.h>

static const int MAX_PASS_STEPS = 16;

struct Maxwell {
    Simulation* simulation;
    Real* wave;
    Real* slopes[2];       // across the left and the lower faces, multiplied by the size of a cell
    Real* integral;        // of the wave in time. Only in the layers and next to walls with a fixed value, or in all the cells
    bool uses_integral;    // and the slopes only in the layers
    Real* layer_fluxes[3]; // see computeLayerCells
    Real* edge_slopes[4];  // the static ones, that the layers don't see
    double time;
    double time_step;      // of the leapfrog: the slopes are half of one ahead
    ChargeMoment* moments; // of each step of a pass
    Real* old_wave;        // of the start of the step and of the previous iteration, where some lens drags it
    Real* previous_wave;
    Real* iterated_wave;
    int drag_iterations;
    Real* wall_displacement; // zeros but while the shapes move, see leapfrogMoveShapes
    int* wall_cells;
    uint8_t* is_wall_cell;
    Real* current_rows;      // two of each thread
    uint8_t* shifted_tiles;  // where the movement of the shapes can change something
    Real* moment_values;
};

static bool isFixed(const IrregularCell* irregular) {
    double flux = irregular->diagonal;
    for (int i = 0; i < 4; i++) flux -= (double)irregular->neighbor_coefficients[i] + (double)irregular->corner_coefficients[i];
    return flux > 1e-5 * (double)irregular->diagonal;
}

static void maxwellInitialize(Maxwell* maxwell, Simulation* simulation, MemoryArena* arena) {
    *maxwell = {};
    maxwell->drag_iterations = 3;
    maxwell->simulation = simulation;
    const size_t count = (size_t)simulation->stride * (simulation->rows + 2);
    Real** const arrays[7] = {&maxwell->wave, &maxwell->slopes[0], &maxwell->slopes[1], &maxwell->integral, &maxwell->layer_fluxes[0], &maxwell->layer_fluxes[1], &maxwell->layer_fluxes[2]};
    for (Real** values : arrays) *values = memoryArenaPushArray<Real>(arena, count);
    memcpy(maxwell->wave, simulation->fields.velocity, count * sizeof(Real));
    for (Real*& values : maxwell->edge_slopes) values = memoryArenaPushArray<Real>(arena, simulation->cells_per_side + 1);
    maxwell->moments = memoryArenaPushArray<ChargeMoment>(arena, (size_t)MAX_PASS_STEPS * CHARGE_MOMENTS * (simulation->charge_count + 1));
    maxwell->moment_values = memoryArenaPushArray<Real>(arena, MAX_PASS_STEPS * (simulation->charge_value_count + 1));
    if (simulation->preparation) {
        maxwell->old_wave = memoryArenaPushArray<Real>(arena, count);
        maxwell->previous_wave = memoryArenaPushArray<Real>(arena, count);
        maxwell->iterated_wave = memoryArenaPushArray<Real>(arena, count);
        maxwell->wall_displacement = memoryArenaPushArray<Real>(arena, count);
        maxwell->wall_cells = memoryArenaPushArray<int>(arena, count);
        maxwell->is_wall_cell = memoryArenaPushArray<uint8_t>(arena, count);
        maxwell->shifted_tiles = memoryArenaPushArray<uint8_t>(arena, count);
        maxwell->current_rows = memoryArenaPushArray<Real>(arena, 4 * MAX_THREADS * (size_t)simulation->stride);
    }
    if (!simulation->trail[0]) return;
    const int n = simulation->cells_per_side;
    if (simulation->preparation) {
        // The static field is already in the trail
        for (int i = 0; i < 2; i++) memcpy(maxwell->slopes[i], simulation->trail[i], count * sizeof(Real));
        memcpy(maxwell->integral, simulation->fields.displacement, count * sizeof(Real));
        for (int i = 0; i < 4; i++) memcpy(maxwell->edge_slopes[i], simulation->edge_slopes[i], n * sizeof(Real));
        return;
    }
    for (int i = 0; i < 2; i++) memcpy(maxwell->slopes[i], simulation->static_slopes[i], count * sizeof(Real));
    for (int i = 0; i < simulation->irregular_cell_count; i++) {
        const IrregularCell* irregular = &simulation->irregular_cells[i];
        if (isFixed(irregular)) maxwell->integral[irregular->cell] = simulation->static_displacement[irregular->cell];
    }
    for (int i = 0; i < n; i++) {
        const int cell = simulationCell(simulation, 0, i), column_cell = simulationCell(simulation, i, 0);
        maxwell->edge_slopes[EDGE_LEFT][i] = maxwell->slopes[0][cell];
        maxwell->edge_slopes[EDGE_RIGHT][i] = maxwell->slopes[0][cell + n];
        maxwell->edge_slopes[EDGE_BOTTOM][i] = maxwell->slopes[1][column_cell];
        maxwell->edge_slopes[EDGE_TOP][i] = maxwell->slopes[1][column_cell + n * simulation->stride];
    }
}

// The same as in advanceTask, for one instant
static Real* chargeMoments(const Simulation* simulation, double time, int moment, ChargeMoment* moments, Real* values) {
    const int n = simulation->cells_per_side;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        const Placement placement = motionPlacement(&charge->motion, charge->center, time);
        const Vector2 position = placementPoint(&placement, charge->position), velocity = placementVelocity(&placement, charge->position);
        double column = (position.x + 1.0) / simulation->cell_size + 0.5, row = (position.y + 1.0) / simulation->cell_size + 0.5;
        if (simulation->is_periodic[0]) column -= n * floor((column - 0.5) / n);
        if (simulation->is_periodic[1]) row -= n * floor((row - 0.5) / n);
        column = fmin(fmax(column, -1e8), 1e8) + simulation->first_column;
        row = fmin(fmax(row, -1e8), 1e8) + simulation->first_row;
        const double radius = charge->radius / simulation->cell_size;
        const int reach = (int)ceil(CHARGE_REACH * radius);
        ChargeMoment* result = &moments[CHARGE_MOMENTS * i + moment];
        result->first_column = (int)floor(column) - reach;
        result->first_row = (int)floor(row) - reach;
        result->count = 2 * reach + 3;
        const double factor = chargePresence(simulation, position) * charge->charge / (M_PI * charge->radius * charge->radius * sqrt(simulation->regular_coefficient));
        result->push = {(Real)(factor * velocity.y), (Real)(-factor * velocity.x)};
        Real* const tables[4] = {values, values + result->count, values + 2 * result->count, values + 3 * result->count};
        values += 4 * result->count;
        for (int k = 0; k < result->count; k++) {
            const double distances[4] = {result->first_column + k - column, result->first_column + k - 0.5 - column, result->first_row + k - row, result->first_row + k - 0.5 - row};
            for (int table = 0; table < 4; table++) tables[table][k] = (Real)exp(-distances[table] * distances[table] / (radius * radius));
        }
        result->column_centers = tables[0];
        result->column_faces = tables[1];
        result->row_centers = tables[2];
        result->row_faces = tables[3];
    }
    return values;
}

// Coefficients of a cell of a layer, see computeLayerCells
struct LayerCell {
    const AbsorbingLayer* layer;
    int position;
    Real left, right, bottom, top, walls, factor, damping, absorption, face_absorption, row_absorption, row_face_absorption;
};

static inline LayerCell layerCell(const Simulation* simulation, int row, int i) {
    const bool is_in_row = row > simulation->first_row && row <= simulation->first_row + simulation->cells_per_side;
    const AbsorbingLayer* layer = &simulation->layers[!is_in_row ? (row <= simulation->first_row ? EDGE_BOTTOM : EDGE_TOP) : i <= simulation->first_column ? EDGE_LEFT : EDGE_RIGHT];
    LayerCell cell;
    cell.layer = layer;
    cell.position = is_in_row ? row : i;
    cell.left = is_in_row ? (i == 1 && !simulation->is_periodic[0] ? (Real)0 : layer->across[row]) : layer->along[i];
    cell.right = is_in_row ? (i == simulation->columns && !simulation->is_periodic[0] ? (Real)0 : layer->across[row]) : layer->along[i + 1];
    cell.bottom = is_in_row ? layer->along[row] : row == 1 ? (Real)0 : layer->across[i];
    cell.top = is_in_row ? layer->along[row + 1] : row == simulation->rows ? (Real)0 : layer->across[i];
    cell.walls = layer->walls[cell.position];
    cell.factor = layer->factors[cell.position];
    cell.damping = layer->dampings[cell.position];
    cell.absorption = simulation->column_absorptions[i];
    cell.face_absorption = simulation->column_face_absorptions[i];
    cell.row_absorption = simulation->row_absorptions[row];
    cell.row_face_absorption = simulation->row_face_absorptions[row];
    return cell;
}

static double layerSourceFlux(const LayerCell* cell, const double* boundary_values) {
    double flux = 0.0;
    for (int i = 0; i < cell->layer->source_count; i++) {
        if (cell->layer->sources[i].position == cell->position) flux += cell->layer->sources[i].coefficient * boundary_values[cell->layer->sources[i].boundary_condition];
    }
    return flux;
}

// The slopes that a cell of a layer sees in its left, right, lower and upper faces
static inline void layerSlopes(const Maxwell* maxwell, int row, int i, const Real* left, const Real* bottom, const Real* top, Real slopes[4]) {
    const Simulation* simulation = maxwell->simulation;
    const int n = simulation->cells_per_side, domain_row = row - simulation->first_row - 1, domain_column = i - simulation->first_column - 1;
    slopes[0] = left[i];
    slopes[1] = left[i + 1];
    slopes[2] = bottom[i];
    slopes[3] = top[i];
    if (domain_row >= 0 && domain_row < n && domain_column == n) slopes[0] -= maxwell->edge_slopes[EDGE_RIGHT][domain_row];
    if (domain_row >= 0 && domain_row < n && domain_column == -1) slopes[1] -= maxwell->edge_slopes[EDGE_LEFT][domain_row];
    if (domain_column >= 0 && domain_column < n && domain_row == n) slopes[2] -= maxwell->edge_slopes[EDGE_TOP][domain_column];
    if (domain_column >= 0 && domain_column < n && domain_row == -1) slopes[3] -= maxwell->edge_slopes[EDGE_BOTTOM][domain_column];
}

// All that a stage of the Runge-Kutta or half of a step of the leapfrog needs of the fields
struct FieldRows {
    Real *wave, *slopes[2], *integral, *layer_fluxes[3];
};

// Acceleration of an irregular cell without its damping
static inline Real irregularAcceleration(const Simulation* simulation, const IrregularCell* irregular, const FieldRows* fields, size_t below, size_t row_start, size_t above, const double* boundary_values) {
    const int i = (int)(irregular->cell - row_start);
    const Real *left = fields->slopes[0] + row_start, *bottom = fields->slopes[1] + row_start, *top = fields->slopes[1] + above;
    const Real* coefficients = irregular->neighbor_coefficients;
    Real acceleration = coefficients[EDGE_RIGHT] * left[i + 1] - coefficients[EDGE_LEFT] * left[i] + coefficients[EDGE_TOP] * top[i] - coefficients[EDGE_BOTTOM] * bottom[i];
    Real wall = irregular->diagonal;
    for (int k = 0; k < 4; k++) wall -= coefficients[k] + irregular->corner_coefficients[k];
    if (simulation->has_slope_jumps) {
        double corner_slopes[4];
        trailCornerSlopes(corner_slopes, fields->slopes[0] + below, left, fields->slopes[0] + above, bottom, top, i);
        for (int k = 0; k < 4; k++) acceleration += irregular->corner_coefficients[k] * (Real)corner_slopes[k];
    }
    acceleration -= wall * fields->integral[irregular->cell];
    for (int k = 0; k < irregular->source_count; k++) {
        const BoundarySource* source = &simulation->sources[irregular->first_source + k];
        acceleration += (Real)(source->coefficient * boundary_values[source->boundary_condition]);
    }
    return acceleration;
}

// Acceleration of a cell of a layer without what is proportional to the wave
static inline Real layerAcceleration(const Maxwell* maxwell, const LayerCell* cell, const FieldRows* fields, int row, int i, size_t row_start, size_t above, const double* boundary_values) {
    Real slopes[4];
    layerSlopes(maxwell, row, i, fields->slopes[0] + row_start, fields->slopes[1] + row_start, fields->slopes[1] + above, slopes);
    const Real *left_added = fields->layer_fluxes[0] + row_start, *bottom_added = fields->layer_fluxes[1] + row_start, *top_added = fields->layer_fluxes[1] + above;
    const Real integral = fields->integral[row_start + i];
    Real force = (cell->right * slopes[1] + left_added[i + 1]) - (cell->left * slopes[0] + left_added[i]) + (cell->top * slopes[3] + top_added[i]) - (cell->bottom * slopes[2] + bottom_added[i]);
    force -= cell->walls * integral + fields->layer_fluxes[2][row_start + i];
    if (cell->layer->source_count > 0) force += (Real)layerSourceFlux(cell, boundary_values);
    return cell->factor * force - cell->absorption * cell->row_absorption * integral;
}

// ---- Runge-Kutta, with the same stages as the simulation. Simple, only to compare the results ----

static void maxwellRungeKutta(Maxwell* maxwell, MemoryArena* arena, double time_step, int step_count) {
    const Simulation* simulation = maxwell->simulation;
    const int columns = simulation->columns, rows = simulation->rows;
    const size_t stride = simulation->stride, count = stride * (rows + 2), arena_start = arena->used;
    FieldRows states[3]; // the start of the step, the input of a stage and its result
    states[0] = {maxwell->wave, {maxwell->slopes[0], maxwell->slopes[1]}, maxwell->integral, {maxwell->layer_fluxes[0], maxwell->layer_fluxes[1], maxwell->layer_fluxes[2]}};
    for (int i = 1; i < 3; i++) {
        Real** const arrays[7] = {&states[i].wave, &states[i].slopes[0], &states[i].slopes[1], &states[i].integral, &states[i].layer_fluxes[0], &states[i].layer_fluxes[1], &states[i].layer_fluxes[2]};
        for (Real** values : arrays) *values = memoryArenaPushArray<Real>(arena, count);
    }
    const double until_middle[3] = {5.0 / 24.0, 8.0 / 24.0, -1.0 / 24.0}, until_end[3] = {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0}, fractions[4] = {1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0};
    for (int step_index = 0; step_index < step_count; step_index++) {
        double boundary_values[4][MAX_BOUNDARY_CONDITIONS];
        Real beam_factors[4][MAX_PULSES][2];
        simulationStageValues(simulation, maxwell->time, time_step, boundary_values, beam_factors);
        Real* values = maxwell->moment_values;
        for (int moment = 0; moment < 3; moment++) values = chargeMoments(simulation, maxwell->time + 0.5 * moment * time_step, moment, maxwell->moments, values);
        for (int stage = 0; stage < 4; stage++) {
            const FieldRows *start = &states[0], *input = stage == 0 ? &states[0] : &states[1 + (stage - 1) % 2], *result = stage == 3 ? &states[0] : &states[1 + stage % 2];
            const Real step = (Real)(fractions[stage] * time_step);
            double weights[3]; // of the currents until the next stage
            for (int i = 0; i < 3; i++) weights[i] = time_step * (stage == 3 ? until_end[i] : STAGE_WEIGHTS[stage + 1][1] * until_middle[i] + STAGE_WEIGHTS[stage + 1][2] * until_end[i]);
            // Backwards in the last stage nothing would be overwritten before it is read, but the wave of the start is only needed by its own cell
            for (int row = 1; row <= rows; row++) {
                const size_t row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride, above = simulation->is_periodic[1] && row == rows ? stride : row_start + stride;
                const Real *left = input->slopes[0] + row_start, *bottom = input->slopes[1] + row_start, *top = input->slopes[1] + above;
                for (int run = simulation->row_first_run[row]; run < simulation->row_end_run[row]; run++) {
                    const RegularRun* regular = &simulation->regular_runs[run];
                    for (int i = (int)(regular->first_cell - row_start), end = i + regular->cell_count; i < end; i++) {
                        const Real acceleration = regular->coefficient * ((left[i + 1] - left[i]) + (top[i] - bottom[i])) - (Real)simulation->damping * input->wave[row_start + i];
                        result->wave[row_start + i] = start->wave[row_start + i] + step * acceleration;
                    }
                }
                for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const Real acceleration = irregularAcceleration(simulation, irregular, input, below, row_start, above, boundary_values[stage]) - irregular->damping * input->wave[irregular->cell];
                    result->wave[irregular->cell] = start->wave[irregular->cell] + step * acceleration;
                }
                for (int run = simulation->row_first_beam_run ? simulation->row_first_beam_run[row] : 0; simulation->row_first_beam_run && run < simulation->row_first_beam_run[row + 1]; run++) {
                    const BeamRun* beam = &simulation->beam_runs[run];
                    const Real* beam_values = simulation->beam_values + beam->first_value;
                    for (int k = 0; k < beam->cell_count; k++) result->wave[beam->first_cell + k] += step * (beam_factors[stage][beam->pulse][0] * beam_values[2 * k] + beam_factors[stage][beam->pulse][1] * beam_values[2 * k + 1]);
                }
                for (int i = 1; i <= columns && simulation->has_layers; i++) {
                    if (row > simulation->first_row && row <= simulation->first_row + simulation->cells_per_side && i == simulation->first_column + 1) i += simulation->cells_per_side;
                    if (i > columns) break;
                    const LayerCell cell = layerCell(simulation, row, i);
                    const Real wave = input->wave[row_start + i];
                    result->wave[row_start + i] = start->wave[row_start + i] + step * (layerAcceleration(maxwell, &cell, input, row, i, row_start, above, boundary_values[stage]) - (cell.absorption + cell.row_absorption + cell.damping) * wave);
                }
            }
            // In the last stage the input is not the result, so the slopes can be done apart
            for (int row = 1; row <= rows + 1; row++) {
                const size_t row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride;
                if (row == rows + 1 && simulation->is_periodic[1]) break;
                Real* const waves = input->wave;
                if (simulation->is_periodic[0]) waves[row_start] = waves[row_start + columns], waves[row_start + columns + 1] = waves[row_start + 1], waves[below + columns + 1] = waves[below + 1], waves[below] = waves[below + columns];
                for (int i = 1; i <= columns + 1; i++) {
                    result->slopes[0][row_start + i] = start->slopes[0][row_start + i] + step * (waves[row_start + i] - waves[row_start + i - 1]);
                    result->slopes[1][row_start + i] = start->slopes[1][row_start + i] + step * (waves[row_start + i] - waves[below + i]);
                }
                addCurrents(simulation, maxwell->moments, weights, 3, row, 1, columns + 1, result->slopes[0] + row_start, result->slopes[1] + row_start);
                if (simulation->is_periodic[0]) {
                    for (Real* slopes : result->slopes) slopes[row_start] = slopes[row_start + columns], slopes[row_start + columns + 1] = slopes[row_start + 1];
                }
                for (int j = row <= rows ? simulation->row_first_irregular[row] : 0; row <= rows && j < simulation->row_end_irregular[row]; j++) {
                    const int cell = simulation->irregular_cells[j].cell;
                    if (isFixed(&simulation->irregular_cells[j])) result->integral[cell] = start->integral[cell] + step * waves[cell];
                }
                for (int i = 1; i <= columns && row <= rows && simulation->has_layers; i++) {
                    if (row > simulation->first_row && row <= simulation->first_row + simulation->cells_per_side && i == simulation->first_column + 1) i += simulation->cells_per_side;
                    if (i > columns) break;
                    const LayerCell cell = layerCell(simulation, row, i);
                    const size_t index = row_start + i;
                    Real slopes[4];
                    layerSlopes(maxwell, row, i, input->slopes[0] + row_start, input->slopes[1] + row_start, input->slopes[1] + row_start, slopes);
                    const Real wall = cell.walls * input->integral[index] - (Real)layerSourceFlux(&cell, boundary_values[stage]);
                    result->layer_fluxes[0][index] = start->layer_fluxes[0][index] + step * ((cell.row_absorption - cell.face_absorption) * cell.left * slopes[0] - cell.face_absorption * input->layer_fluxes[0][index]);
                    result->layer_fluxes[1][index] = start->layer_fluxes[1][index] + step * ((cell.absorption - cell.row_face_absorption) * cell.bottom * slopes[2] - cell.row_face_absorption * input->layer_fluxes[1][index]);
                    result->layer_fluxes[2][index] = start->layer_fluxes[2][index] + step * (cell.absorption + cell.row_absorption) * wall;
                    result->integral[index] = start->integral[index] + step * waves[index];
                    if (i == columns) result->layer_fluxes[0][index + 1] = simulation->is_periodic[0] ? result->layer_fluxes[0][row_start + 1] : (Real)0;
                }
            }
        }
        maxwell->time += time_step;
    }
    arena->used = arena_start;
}

// ---- Leapfrog: the wave at the end of each step and the slopes in the middle, over the previous ones ----

struct LeapfrogTask {
    Maxwell* maxwell;
    int step_count, steps_per_pass;
    double boundary_values[MAX_PASS_STEPS][MAX_BOUNDARY_CONDITIONS];
    double next_boundary_values[MAX_PASS_STEPS][MAX_BOUNDARY_CONDITIONS]; // at the end of the step
    Real beam_factors[MAX_PASS_STEPS][MAX_PULSES][2];
    Real wall_times[MAX_PASS_STEPS]; // in the middle of the step, since the one of the moving walls
    Real sign;                       // of leapfrogShiftTask
    bool uses_tiles;                 // the same
    int next_row;
};

#pragma GCC push_options
#pragma GCC target("avx2")

static void leapfrogWaveRow(const LeapfrogTask* task, int step, int row) {
    const Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const int columns = simulation->columns, rows = simulation->rows;
    if (simulation->is_periodic[1]) row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const FieldRows fields = {maxwell->wave, {maxwell->slopes[0], maxwell->slopes[1]}, maxwell->integral, {maxwell->layer_fluxes[0], maxwell->layer_fluxes[1], maxwell->layer_fluxes[2]}};
    const size_t stride = simulation->stride, row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride, above = simulation->is_periodic[1] && row == rows ? stride : row_start + stride;
    const Real time_step = (Real)maxwell->time_step, half_step = (Real)0.5 * time_step;
    Real* __restrict wave = fields.wave + row_start;
    const Real *__restrict left = fields.slopes[0] + row_start, *__restrict bottom = fields.slopes[1] + row_start, *__restrict top = fields.slopes[1] + above;
    const Real kept = (Real)((1.0 - 0.5 * maxwell->time_step * simulation->damping) / (1.0 + 0.5 * maxwell->time_step * simulation->damping)), regular_step = (Real)(maxwell->time_step / (1.0 + 0.5 * maxwell->time_step * simulation->damping));
    for (int run = simulation->row_first_run[row]; run < simulation->row_end_run[row]; run++) {
        const RegularRun* regular = &simulation->regular_runs[run];
        const Real factor = regular_step * regular->coefficient;
        if (maxwell->uses_integral) {
            const Real *__restrict u = maxwell->integral + row_start, *__restrict lower = maxwell->integral + below, *__restrict upper = maxwell->integral + above;
            for (int i = (int)(regular->first_cell - row_start), end = i + regular->cell_count; i < end; i++) wave[i] = kept * wave[i] + factor * ((u[i - 1] + u[i + 1]) + (lower[i] + upper[i]) - 4 * u[i]);
            continue;
        }
        for (int i = (int)(regular->first_cell - row_start), end = i + regular->cell_count; i < end; i++) wave[i] = kept * wave[i] + factor * ((left[i + 1] - left[i]) + (top[i] - bottom[i]));
    }
    const double* boundary_values = task->boundary_values[step];
    for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
        const IrregularCell* irregular = &simulation->irregular_cells[j];
        Real acceleration;
        if (maxwell->uses_integral) {
            const int i = (int)(irregular->cell - row_start);
            const Real *u = maxwell->integral + row_start, *lower = maxwell->integral + below, *upper = maxwell->integral + above, *coefficients = irregular->neighbor_coefficients, *corners = irregular->corner_coefficients;
            acceleration = coefficients[EDGE_LEFT] * u[i - 1] + coefficients[EDGE_RIGHT] * u[i + 1] + coefficients[EDGE_BOTTOM] * lower[i] + coefficients[EDGE_TOP] * upper[i] - irregular->diagonal * u[i];
            if (simulation->has_slope_jumps) acceleration += corners[0] * lower[i - 1] + corners[1] * lower[i + 1] + corners[2] * upper[i - 1] + corners[3] * upper[i + 1];
            for (int k = 0; k < irregular->source_count; k++) acceleration += (Real)(simulation->sources[irregular->first_source + k].coefficient * boundary_values[simulation->sources[irregular->first_source + k].boundary_condition]);
        } else acceleration = irregularAcceleration(simulation, irregular, &fields, below, row_start, above, boundary_values);
        if (simulation->preparation) acceleration += irregular->wall_push * task->wall_times[step];
        const Real damping = half_step * irregular->damping;
        Real* value = &fields.wave[irregular->cell];
        *value = ((1 - damping) * *value + time_step * acceleration) / (1 + damping);
    }
    for (int run = simulation->row_first_beam_run ? simulation->row_first_beam_run[row] : 0; simulation->row_first_beam_run && run < simulation->row_first_beam_run[row + 1]; run++) {
        const BeamRun* beam = &simulation->beam_runs[run];
        const Real* values = simulation->beam_values + beam->first_value;
        const Real cosine = time_step * task->beam_factors[step][beam->pulse][0], sine = time_step * task->beam_factors[step][beam->pulse][1];
        for (int k = 0; k < beam->cell_count; k++) fields.wave[beam->first_cell + k] += cosine * values[2 * k] + sine * values[2 * k + 1];
    }
    for (int i = 1; i <= columns && simulation->has_layers; i++) {
        if (row > simulation->first_row && row <= simulation->first_row + simulation->cells_per_side && i == simulation->first_column + 1) i += simulation->cells_per_side;
        if (i > columns) break;
        const LayerCell cell = layerCell(simulation, row, i);
        const Real damping = half_step * (cell.absorption + cell.row_absorption + cell.damping);
        wave[i] = ((1 - damping) * wave[i] + time_step * layerAcceleration(maxwell, &cell, &fields, row, i, row_start, above, boundary_values)) / (1 + damping);
    }
    if (simulation->is_periodic[0]) wave[0] = wave[columns], wave[columns + 1] = wave[1];
}

static void leapfrogSlopeRow(const LeapfrogTask* task, int step, int row) {
    const Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const int columns = simulation->columns, rows = simulation->rows;
    if (simulation->is_periodic[1]) row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const size_t stride = simulation->stride, row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride;
    const Real time_step = (Real)maxwell->time_step, half_step = (Real)0.5 * time_step;
    const Real *__restrict wave = maxwell->wave + row_start, *__restrict lower_wave = maxwell->wave + below;
    Real *__restrict left = maxwell->slopes[0] + row_start, *__restrict bottom = maxwell->slopes[1] + row_start;
    const bool is_layer_row = row <= simulation->first_row || row > simulation->first_row + simulation->cells_per_side;
    if (maxwell->uses_integral) {
        // The layers have the slopes too: they need the ones of the end of each step, and the neighbor row can be of another thread
        const int first_right = simulation->first_column + simulation->cells_per_side + 1;
        const bool is_whole = is_layer_row || row == simulation->first_row + 1;
        for (int i = 1; i <= columns + 1 && simulation->has_layers; i++) {
            if (!is_whole && i == simulation->first_column + 2) i = first_right;
            left[i] += time_step * (wave[i] - wave[i - 1]);
            bottom[i] += time_step * (wave[i] - lower_wave[i]);
        }
        if (simulation->is_periodic[0]) left[0] = left[columns], left[columns + 1] = left[1], bottom[0] = bottom[columns], bottom[columns + 1] = bottom[1];
        Real* __restrict u = maxwell->integral + row_start;
        if (row > rows) return;
        for (int i = 1; i <= columns; i++) u[i] += time_step * wave[i];
        if (simulation->is_periodic[0]) u[0] = u[columns], u[columns + 1] = u[1];
    } else {
        for (int i = 1; i <= columns + 1; i++) {
            left[i] += time_step * (wave[i] - wave[i - 1]);
            bottom[i] += time_step * (wave[i] - lower_wave[i]);
        }
        if (simulation->charge_count > 0) {
            const double weight = maxwell->time_step;
            addCurrents(simulation, maxwell->moments + (size_t)step * CHARGE_MOMENTS * simulation->charge_count, &weight, 1, row, 1, columns + 1, left, bottom);
        }
        if (simulation->is_periodic[0]) left[0] = left[columns], left[columns + 1] = left[1], bottom[0] = bottom[columns], bottom[columns + 1] = bottom[1];
        if (row > rows) return;
        for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
            const int cell = simulation->irregular_cells[j].cell;
            maxwell->integral[cell] += time_step * maxwell->wave[cell]; // only the ones next to fixed values are used
        }
    }
    // The fluxes of the layers change with the slopes of the end of the step, half of one before the ones that there are now
    for (int i = 1; i <= columns && simulation->has_layers; i++) {
        if (!is_layer_row && i == simulation->first_column + 1) i += simulation->cells_per_side;
        if (i > columns) break;
        const LayerCell cell = layerCell(simulation, row, i);
        const size_t index = row_start + i;
        if (!maxwell->uses_integral) maxwell->integral[index] += time_step * wave[i];
        Real slopes[4];
        layerSlopes(maxwell, row, i, left, bottom, bottom, slopes);
        slopes[0] -= half_step * (wave[i] - wave[i - 1]);
        slopes[2] -= half_step * (wave[i] - lower_wave[i]);
        const Real wall = cell.walls * (maxwell->integral[index] - half_step * wave[i]) - (cell.layer->source_count > 0 ? (Real)layerSourceFlux(&cell, task->next_boundary_values[step]) : (Real)0);
        const Real changes[3] = {time_step * (cell.row_absorption - cell.face_absorption) * cell.left * slopes[0], time_step * (cell.absorption - cell.row_face_absorption) * cell.bottom * slopes[2], time_step * (cell.absorption + cell.row_absorption) * wall};
        const Real decays[3] = {half_step * cell.face_absorption, half_step * cell.row_face_absorption, 0};
        for (int k = 0; k < 3; k++) {
            Real* flux = &maxwell->layer_fluxes[k][index];
            *flux = ((1 - decays[k]) * *flux + changes[k]) / (1 + decays[k]);
        }
        if (i == columns && simulation->is_periodic[0]) maxwell->layer_fluxes[0][index + 1] = maxwell->layer_fluxes[0][row_start + 1];
    }
}

// The rest of the equation of the cells that a moving lens drags, see drag_fluxes: how the wave changes has already been computed without it. What
// depends on the slopes is the same as in addCharges
static void leapfrogDragSlopes(const LeapfrogTask* task, int step, int thread_index, int row) {
    const Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const size_t stride = simulation->stride, row_start = row * stride;
    const size_t below = simulation->is_periodic[1] && row == 1 ? simulation->rows * stride : row_start - stride, above = simulation->is_periodic[1] && row == simulation->rows ? stride : row_start + stride;
    const Real *left = maxwell->slopes[0] + row_start, *left_below = maxwell->slopes[0] + below, *left_above = maxwell->slopes[0] + above, *bottom = maxwell->slopes[1] + row_start, *top = maxwell->slopes[1] + above;
    const Real *u = maxwell->integral + row_start, *lower = maxwell->integral + below, *upper = maxwell->integral + above;
    const Real *xx = simulation->drag_corners[0] + row_start, *xy = simulation->drag_corners[1] + row_start, *yy = simulation->drag_corners[2] + row_start;
    const Real *xx_above = xx + stride, *xy_above = xy + stride, *yy_above = yy + stride, *ratios = simulation->drag_ratios + row_start, *inverse_masses = simulation->drag_inverse_masses + row_start;
    const Real *old_wave = maxwell->old_wave + row_start, time_step = (Real)maxwell->time_step;
    Real* wave = maxwell->wave + row_start;
    const bool uses_integral = maxwell->uses_integral;
    #pragma GCC ivdep
    for (int i = simulation->drag_row_starts[row]; i <= simulation->drag_row_ends[row]; i++) {
        // Slopes in the four corners, of the two pairs of cells in each direction
        Real x0, y0, x1, y1, x2, y2, x3, y3;
        if (uses_integral) {
            const Real right = u[i + 1] - u[i], left_side = u[i] - u[i - 1], up = upper[i] - u[i], down = u[i] - lower[i];
            x0 = left_side + (lower[i] - lower[i - 1]), y0 = down + (u[i - 1] - lower[i - 1]), x1 = right + (lower[i + 1] - lower[i]), y1 = down + (u[i + 1] - lower[i + 1]);
            x2 = left_side + (upper[i] - upper[i - 1]), y2 = up + (upper[i - 1] - u[i - 1]), x3 = right + (upper[i + 1] - upper[i]), y3 = up + (upper[i + 1] - u[i + 1]);
        } else {
            x0 = left[i] + left_below[i], y0 = bottom[i] + bottom[i - 1], x1 = left[i + 1] + left_below[i + 1], y1 = bottom[i] + bottom[i + 1];
            x2 = left[i] + left_above[i], y2 = top[i] + top[i - 1], x3 = left[i + 1] + left_above[i + 1], y3 = top[i] + top[i + 1];
        }
        Real force = (xx[i] + xy[i]) * x0 + (xy[i] + yy[i]) * y0;
        force += (xy[i + 1] - xx[i + 1]) * x1 + (yy[i + 1] - xy[i + 1]) * y1;
        force += (xx_above[i] - xy_above[i]) * x2 + (xy_above[i] - yy_above[i]) * y2;
        force -= (xx_above[i + 1] + xy_above[i + 1]) * x3 + (xy_above[i + 1] + yy_above[i + 1]) * y3;
        wave[i] = old_wave[i] + (ratios[i] * (wave[i] - old_wave[i]) + time_step * inverse_masses[i] * force);
    }
    if (simulation->charge_count == 0) return;
    // The current in the middle of the step changes the slope, and with it the momentum
    Real* const currents = maxwell->current_rows + 4 * thread_index * stride;
    memset(currents, 0, 4 * stride * sizeof(Real));
    const double weight = 1.0;
    for (int i = 0; i < 2; i++) addCurrents(simulation, maxwell->moments + (size_t)step * CHARGE_MOMENTS * simulation->charge_count + 1, &weight, 1, row + i, 1, simulation->columns + 1, currents + 2 * i * stride, currents + (2 * i + 1) * stride);
    const Real *drag_left = simulation->drag_fluxes[0] + row_start, *drag_bottom = simulation->drag_fluxes[1] + row_start, *drag_top = drag_bottom + stride;
    for (int i = simulation->drag_row_starts[row]; i <= simulation->drag_row_ends[row]; i++) {
        wave[i] -= time_step * inverse_masses[i] * (Real)0.5 * (drag_left[i] * currents[i] + drag_left[i + 1] * currents[i + 1] + drag_bottom[i] * currents[stride + i] + drag_top[i] * currents[3 * stride + i]);
    }
}

// What depends on the wave has the average of the ones before and after the step. start_wave is the result without it, and each time it is computed
// with the previous result. After three, what is left always takes away energy and never adds it
static void leapfrogDragWaves(const LeapfrogTask* task, const Real* previous_wave, const Real* start_wave, Real* result_wave, int row) {
    const Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const size_t stride = simulation->stride, row_start = row * stride;
    const ptrdiff_t below = simulation->is_periodic[1] && row == 1 ? (ptrdiff_t)((simulation->rows - 1) * stride) : -(ptrdiff_t)stride, above = simulation->is_periodic[1] && row == simulation->rows ? -(ptrdiff_t)((simulation->rows - 1) * stride) : (ptrdiff_t)stride;
    const Real *left = simulation->drag_fluxes[0] + row_start, *bottom = simulation->drag_fluxes[1] + row_start, *top = bottom + stride, *inverse_masses = simulation->drag_inverse_masses + row_start;
    const Real *old_wave = maxwell->old_wave + row_start, half_step = (Real)(0.5 * maxwell->time_step);
    const Real *previous = previous_wave + row_start, *start = start_wave + row_start;
    Real* result = result_wave + row_start;
    #pragma GCC ivdep
    for (int i = simulation->drag_row_starts[row]; i <= simulation->drag_row_ends[row]; i++) {
        const Real force = (left[i] * (previous[i - 1] + old_wave[i - 1]) - left[i + 1] * (previous[i + 1] + old_wave[i + 1])) + (bottom[i] * (previous[i + below] + old_wave[i + below]) - top[i] * (previous[i + above] + old_wave[i + above]));
        result[i] = start[i] + half_step * inverse_masses[i] * force;
    }
}

#pragma GCC pop_options

// Several steps each time that the grid is read. The rows of each step go two behind the ones of the previous step, so all of it is done
// over the same values. First each thread leaves at both sides of its band the rows that need the ones of its neighbor, two more
// in each step, and then it does the ones between its band and the previous one
static void leapfrogTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    LeapfrogTask* task = (LeapfrogTask*)data;
    Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const int rows = simulation->rows;
    const int start = 1 + (int)((int64_t)rows * thread_index / thread_count), end = 1 + (int)((int64_t)rows * (thread_index + 1) / thread_count);
    const bool has_neighbor_below = thread_index > 0 || simulation->is_periodic[1], has_neighbor_above = thread_index < thread_count - 1 || simulation->is_periodic[1];
    for (int done = 0; done < task->step_count;) {
        const int steps = task->step_count - done < task->steps_per_pass ? task->step_count - done : task->steps_per_pass;
        if (thread_index == 0) {
            Real* values = maxwell->moment_values;
            for (int step = 0; step < steps; step++) {
                // The wave goes from the start to the end of the step with the slopes and the walls of its middle
                double boundary_values[4][MAX_BOUNDARY_CONDITIONS];
                Real beam_factors[4][MAX_PULSES][2];
                simulationStageValues(simulation, maxwell->time + 0.5 * maxwell->time_step, 0.0, boundary_values, beam_factors);
                memcpy(task->boundary_values[step], boundary_values[0], sizeof(boundary_values[0]));
                memcpy(task->beam_factors[step], beam_factors[0], sizeof(beam_factors[0]));
                task->wall_times[step] = (Real)(maxwell->time + 0.5 * maxwell->time_step - simulation->wall_time);
                maxwell->time += maxwell->time_step;
                simulationStageValues(simulation, maxwell->time, 0.0, boundary_values, beam_factors);
                memcpy(task->next_boundary_values[step], boundary_values[0], sizeof(boundary_values[0]));
                values = chargeMoments(simulation, maxwell->time, 0, maxwell->moments + (size_t)step * CHARGE_MOMENTS * simulation->charge_count, values);
            }
        }
        threadPoolBarrier(pool);
        for (int front = start; front < end + 2 * steps + 2; front++) {
            for (int step = 0; step < steps; step++) {
                const int row = front - 2 * step;
                const int first_wave = has_neighbor_below ? start + 2 * step : 1, last_wave = has_neighbor_above ? end - 1 - 2 * step : rows;
                if (row >= first_wave && row <= last_wave) leapfrogWaveRow(task, step, row);
                const int first_slope = has_neighbor_below ? start + 1 + 2 * step : 1, last_slope = has_neighbor_above ? end - 2 - 2 * step : rows + 1;
                if (row - 1 >= first_slope && row - 1 <= last_slope) leapfrogSlopeRow(task, step, row - 1);
            }
        }
        threadPoolBarrier(pool);
        for (int step = 0; step < steps && has_neighbor_below; step++) {
            for (int row = start - 2 * step; row < start + 2 * step; row++) leapfrogWaveRow(task, step, row);
            for (int row = start - 1 - 2 * step; row <= start + 2 * step; row++) leapfrogSlopeRow(task, step, row);
        }
        threadPoolBarrier(pool);
        done += steps;
    }
}

// One step each time that the grid is read, for the ones with drag
static void leapfrogDragTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    LeapfrogTask* task = (LeapfrogTask*)data;
    Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const int rows = simulation->rows, columns = simulation->columns;
    const size_t stride = simulation->stride;
    const int start = 1 + (int)((int64_t)rows * thread_index / thread_count), end = 1 + (int)((int64_t)rows * (thread_index + 1) / thread_count);
    // The rows that some row with drag reads
    auto isRead = [&](int row) {
        for (int i = row - 1; i <= row + 1; i++) {
            const int other = simulation->is_periodic[1] ? (i + rows - 1) % rows + 1 : i;
            if (other >= 1 && other <= rows && simulation->drag_row_ends[other] > 0) return true;
        }
        return false;
    };
    // Only the columns of the drag of the rows around, and one more at each side
    auto copyRow = [&](Real* result, const Real* values, int row) {
        int low = columns, high = 1;
        for (int i = row - 1; i <= row + 1; i++) {
            const int other = simulation->is_periodic[1] ? (i + rows - 1) % rows + 1 : i;
            if (other < 1 || other > rows || simulation->drag_row_ends[other] == 0) continue;
            low = low < simulation->drag_row_starts[other] ? low : simulation->drag_row_starts[other];
            high = high > simulation->drag_row_ends[other] ? high : simulation->drag_row_ends[other];
        }
        if (low <= high) memcpy(result + row * stride + low - 1, values + row * stride + low - 1, (high - low + 3) * sizeof(Real));
        // With periodic edges the copies of the last cells are read from the first ones
        if (low <= high && simulation->is_periodic[0] && (low == 1 || high == columns)) result[row * stride + 1] = values[row * stride + 1], result[row * stride + columns] = values[row * stride + columns];
    };
    for (int step = 0; step < task->step_count; step++) {
        for (int row = start; row < end; row++) {
            const bool is_read = isRead(row);
            if (is_read) copyRow(maxwell->old_wave, maxwell->wave, row);
            leapfrogWaveRow(task, step, row);
            if (simulation->drag_row_ends[row] > 0) leapfrogDragSlopes(task, step, thread_index, row);
            if (simulation->is_periodic[0]) maxwell->wave[row * stride] = maxwell->wave[row * stride + columns], maxwell->wave[row * stride + columns + 1] = maxwell->wave[row * stride + 1];
            if (is_read) copyRow(maxwell->previous_wave, maxwell->wave, row);
        }
        threadPoolBarrier(pool);
        // There are two arrays with the previous results, and the start is the wave without this until the end
        for (int i = 0; i < maxwell->drag_iterations; i++) {
            const Real* previous = i % 2 == 0 ? maxwell->previous_wave : maxwell->iterated_wave;
            Real* result = i % 2 == 0 ? maxwell->iterated_wave : maxwell->previous_wave;
            for (int row = start; row < end; row++) {
                if (!isRead(row)) continue;
                copyRow(result, maxwell->wave, row);
                if (simulation->drag_row_ends[row] > 0) leapfrogDragWaves(task, previous, maxwell->wave, result, row);
                if (simulation->is_periodic[0]) result[row * stride] = result[row * stride + columns], result[row * stride + columns + 1] = result[row * stride + 1];
            }
            threadPoolBarrier(pool);
        }
        for (int row = start; row < end; row++) {
            if (simulation->drag_row_ends[row] > 0) copyRow(maxwell->wave, maxwell->drag_iterations % 2 == 1 ? maxwell->iterated_wave : maxwell->previous_wave, row);
        }
        threadPoolBarrier(pool);
        for (int row = start; row < (end == rows + 1 && !simulation->is_periodic[1] ? end + 1 : end); row++) leapfrogSlopeRow(task, step, row);
        threadPoolBarrier(pool);
    }
}

// Takes the slopes to the instant of the wave, or half of a step ahead again
static void leapfrogShiftTask(ThreadPool*, int, int, void* data) {
    LeapfrogTask* task = (LeapfrogTask*)data;
    Maxwell* maxwell = task->maxwell;
    const Simulation* simulation = maxwell->simulation;
    const int columns = simulation->columns, rows = simulation->rows;
    const Real part = task->sign * (Real)(0.5 * maxwell->time_step);
    int first, last;
    // All of the grid at the start, and then only the tiles of the domain that are asked for
    const int n = simulation->cells_per_side, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    while (task->uses_tiles && threadPoolNextItems(&task->next_row, n, TILE_CELLS, &first, &last)) {
        const uint8_t* tiles = maxwell->shifted_tiles + first / TILE_CELLS * tiles_per_side;
        for (int tile = 0; tile < tiles_per_side; tile++) {
            if (!tiles[tile]) continue;
            int end_tile = tile;
            while (end_tile < tiles_per_side && tiles[end_tile]) end_tile++;
            const int start = simulation->first_column + 1 + tile * TILE_CELLS, end = simulation->first_column + 1 + (end_tile * TILE_CELLS < n ? end_tile * TILE_CELLS : n);
            for (int row = simulation->first_row + first + 1; row <= simulation->first_row + last; row++) {
                const size_t stride = simulation->stride, row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride;
                const Real *wave = maxwell->wave + row_start, *lower_wave = maxwell->wave + below;
                Real *__restrict left = maxwell->slopes[0] + row_start, *__restrict bottom = maxwell->slopes[1] + row_start, *__restrict u = maxwell->integral + row_start;
                if (maxwell->uses_integral) {
                    for (int i = start; i < end; i++) u[i] += part * wave[i];
                    continue;
                }
                for (int i = start; i < end; i++) left[i] += part * (wave[i] - wave[i - 1]);
                for (int i = start; i < end; i++) bottom[i] += part * (wave[i] - lower_wave[i]);
                const double weight = (double)part;
                if (simulation->charge_count > 0) addCurrents(simulation, maxwell->moments, &weight, 1, row, start, end - 1, left, bottom);
                for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
                    const int cell = simulation->irregular_cells[j].cell, i = cell - (int)row_start;
                    if (i >= start && i < end) maxwell->integral[cell] += part * maxwell->wave[cell];
                }
            }
            tile = end_tile;
        }
    }
    while (!task->uses_tiles && threadPoolNextItems(&task->next_row, simulation->is_periodic[1] ? rows : rows + 1, 16, &first, &last)) {
        for (int row = first + 1; row <= last; row++) {
            const size_t stride = simulation->stride, row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride;
            const Real *wave = maxwell->wave + row_start, *lower_wave = maxwell->wave + below;
            Real *__restrict left = maxwell->slopes[0] + row_start, *__restrict bottom = maxwell->slopes[1] + row_start, *__restrict u = maxwell->integral + row_start;
            if (maxwell->uses_integral) {
                for (int i = 0; i <= columns + 1; i++) u[i] += part * wave[i];
                continue;
            }
            for (int i = 1; i <= columns + 1; i++) {
                left[i] += part * (wave[i] - wave[i - 1]);
                bottom[i] += part * (wave[i] - lower_wave[i]);
            }
            const double weight = (double)part;
            if (simulation->charge_count > 0) addCurrents(simulation, maxwell->moments, &weight, 1, row, 1, columns + 1, left, bottom);
            if (simulation->is_periodic[0]) left[0] = left[columns], left[columns + 1] = left[1], bottom[0] = bottom[columns], bottom[columns + 1] = bottom[1];
            for (int j = row <= rows ? simulation->row_first_irregular[row] : 0; row <= rows && j < simulation->row_end_irregular[row]; j++) maxwell->integral[simulation->irregular_cells[j].cell] += part * maxwell->wave[simulation->irregular_cells[j].cell];
        }
    }
}

// The movement of the simulation, with these fields in place of its own. The slopes are like a trail that has everything, and then the displacement
// only is next to fixed values
static void leapfrogMoveShapes(Maxwell* maxwell, ThreadPool* pool, int thread_count) {
    Simulation* simulation = maxwell->simulation;
    static LeapfrogTask task;
    task = {};
    task.maxwell = maxwell;
    task.sign = -1;
    {
        // Where the shapes were touching something, what is inside of the lenses, and two tiles more at each side
        const PrepareTask* preparation = simulation->preparation;
        const int tiles_per_side = (simulation->cells_per_side + TILE_CELLS - 1) / TILE_CELLS;
        const uint8_t *touched = preparation->touched_tiles, *lens = preparation->cells->lens_tiles;
        task.uses_tiles = touched != nullptr;
        memset(maxwell->shifted_tiles, 0, (size_t)tiles_per_side * tiles_per_side);
        for (int i = 0; i < tiles_per_side * tiles_per_side && touched; i++) {
            if (!touched[i] && !(lens && lens[i])) continue;
            for (int j = 0; j < 25; j++) {
                int x = i % tiles_per_side + j % 5 - 2, y = i / tiles_per_side + j / 5 - 2;
                if (simulation->is_periodic[0]) x = (x + tiles_per_side) % tiles_per_side;
                if (simulation->is_periodic[1]) y = (y + tiles_per_side) % tiles_per_side;
                if (x >= 0 && x < tiles_per_side && y >= 0 && y < tiles_per_side) maxwell->shifted_tiles[y * tiles_per_side + x] = 1;
            }
        }
    }
    chargeMoments(simulation, maxwell->time + 0.25 * maxwell->time_step, 0, maxwell->moments, maxwell->moment_values);
    threadPoolRun(pool, thread_count, leapfrogShiftTask, &task);
    const PrepareTask* preparation = simulation->preparation;
    const int n = simulation->cells_per_side, stride = simulation->stride, domain_stride = preparation->cells->stride;
    // The four faces of a cell get the slope of a displacement that only it has
    auto addSlopes = [&](int cell, Real value) {
        const int right = simulation->is_periodic[0] && cell % stride == n ? cell + 1 - n : cell + 1, above = simulation->is_periodic[1] && cell / stride == n ? cell + stride - n * stride : cell + stride;
        maxwell->slopes[0][cell] += value;
        maxwell->slopes[0][right] -= value;
        maxwell->slopes[1][cell] += value;
        maxwell->slopes[1][above] -= value;
    };
    // Next to walls with a fixed value the movement needs the displacement from the wall, also in the cells where it is going to be. It comes from the
    // slopes, that lose it meanwhile
    Real* displacement = maxwell->wall_displacement;
    int wall_cell_count = 0;
    const int tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    for (int row = 0; row < n && !maxwell->uses_integral; row++) {
        // Only near the shapes, the rest does not change
        const uint8_t* tiles = maxwell->shifted_tiles + row / TILE_CELLS * tiles_per_side;
        if (task.uses_tiles && !memchr(tiles, 1, tiles_per_side)) continue;
        const int grid_row = row + simulation->first_row + 1;
        for (int i = simulation->row_first_irregular[grid_row]; i < simulation->row_end_irregular[grid_row]; i++) {
            const int cell = simulation->irregular_cells[i].cell, column = cell % stride - simulation->first_column - 1;
            if (column < 0 || column >= n || (task.uses_tiles && !tiles[column / TILE_CELLS])) continue;
            if (!isFixed(&simulation->irregular_cells[i])) continue;
            displacement[cell] = maxwell->integral[cell];
            maxwell->is_wall_cell[cell] = 1;
            maxwell->wall_cells[wall_cell_count++] = cell;
        }
    }
    for (int distance = 0, first = 0; distance < 3; distance++) {
        const int last = wall_cell_count;
        for (; first < last; first++) {
            const int cell = maxwell->wall_cells[first], column = cell % stride - simulation->first_column - 1, row = cell / stride - simulation->first_row - 1;
            for (int j = 0; j < 4; j++) {
                int x = column + (j == 0 ? -1 : j == 1), y = row + (j == 2 ? -1 : j == 3);
                if (simulation->is_periodic[0]) x = (x + n) % n;
                if (simulation->is_periodic[1]) y = (y + n) % n;
                if (x < 0 || x >= n || y < 0 || y >= n) continue;
                const int neighbor = simulationCell(simulation, x, y);
                if (maxwell->is_wall_cell[neighbor] || !simulation->has_fluid[neighbor]) continue;
                const Real slope = j % 2 == 0 ? -maxwell->slopes[j / 2][cell] : maxwell->slopes[j / 2][neighbor];
                displacement[neighbor] = displacement[cell] + slope;
                maxwell->is_wall_cell[neighbor] = 1;
                maxwell->wall_cells[wall_cell_count++] = neighbor;
            }
        }
    }
    for (int i = 0; i < wall_cell_count; i++) addSlopes(maxwell->wall_cells[i], -displacement[maxwell->wall_cells[i]]);
    const SimulationFields fields = simulation->fields;
    Real* const trail[2] = {simulation->trail[0], simulation->trail[1]};
    simulation->fields.velocity = maxwell->wave;
    if (!maxwell->uses_integral) simulation->trail[0] = maxwell->slopes[0], simulation->trail[1] = maxwell->slopes[1];
    simulation->fields.displacement = maxwell->uses_integral ? maxwell->integral : displacement;
    simulation->time = maxwell->time;
    const int previous_movement_count = simulation->movement_count;
    moveShapes(simulation, pool, thread_count, maxwell->time_step);
    // All of it goes back to the slopes, also the one of the cells that have been uncovered
    const int changed_cell_count = simulation->movement_count != previous_movement_count ? preparation->changed_cell_count : 0;
    // The threads find them in any order, and the rounding depends on it
    if (changed_cell_count > 1) qsort(preparation->changed_cells, changed_cell_count, sizeof(int), [](const void* a, const void* b) { return *(const int*)a - *(const int*)b; });
    for (int i = 0; i < wall_cell_count + changed_cell_count && !maxwell->uses_integral; i++) {
        const int changed = i < wall_cell_count ? 0 : preparation->changed_cells[i - wall_cell_count];
        const int cell = i < wall_cell_count ? maxwell->wall_cells[i] : simulationCell(simulation, changed % domain_stride - 1, changed / domain_stride - 1);
        maxwell->is_wall_cell[cell] = 0;
        maxwell->integral[cell] = 0;
        if (displacement[cell] == 0) continue;
        addSlopes(cell, displacement[cell]);
        int first = simulation->row_first_irregular[cell / stride], last = simulation->row_end_irregular[cell / stride] - 1;
        while (first < last) {
            const int middle = (first + last) / 2;
            if (simulation->irregular_cells[middle].cell < cell) first = middle + 1;
            else last = middle;
        }
        if (first == last && simulation->irregular_cells[first].cell == cell && isFixed(&simulation->irregular_cells[first])) maxwell->integral[cell] = displacement[cell];
        displacement[cell] = 0;
    }
    simulation->fields = fields;
    simulation->trail[0] = trail[0], simulation->trail[1] = trail[1];
    for (int row = 0; row <= simulation->rows + 1 && simulation->is_periodic[0]; row++) {
        Real* const arrays[4] = {maxwell->wave, maxwell->integral, maxwell->slopes[0], maxwell->slopes[1]};
        for (Real* values : arrays) values[row * stride] = values[row * stride + n], values[row * stride + n + 1] = values[row * stride + 1];
    }
    task.sign = 1;
    task.next_row = 0;
    threadPoolRun(pool, thread_count, leapfrogShiftTask, &task);
}

// Puts the slopes half of a step ahead
static void leapfrogStart(Maxwell* maxwell, double time_step) {
    const Simulation* simulation = maxwell->simulation;
    static LeapfrogTask task;
    task = {};
    task.maxwell = maxwell;
    double boundary_values[4][MAX_BOUNDARY_CONDITIONS];
    Real beam_factors[4][MAX_PULSES][2];
    simulationStageValues(simulation, 0.25 * time_step, 0.0, boundary_values, beam_factors);
    memcpy(task.next_boundary_values[0], boundary_values[0], sizeof(boundary_values[0]));
    maxwell->time_step = 0.5 * time_step;
    chargeMoments(simulation, 0.25 * time_step, 0, maxwell->moments, maxwell->moment_values);
    const int rows = simulation->rows, columns = simulation->columns;
    for (int row = 0; row <= rows + 1 && simulation->is_periodic[0]; row++) {
        Real* wave = maxwell->wave + (size_t)row * simulation->stride;
        wave[0] = wave[columns], wave[columns + 1] = wave[1];
    }
    for (int row = 1; row <= (simulation->is_periodic[1] ? rows : rows + 1); row++) leapfrogSlopeRow(&task, 0, row);
    maxwell->time_step = time_step;
}

static void leapfrogAdvance(Maxwell* maxwell, ThreadPool* pool, int thread_count, int step_count, int steps_per_pass) {
    static LeapfrogTask task;
    task = {};
    task.maxwell = maxwell;
    task.step_count = step_count;
    const int rows = maxwell->simulation->rows;
    if (thread_count > rows / 8) thread_count = rows / 8;
    if (steps_per_pass > (rows / thread_count - 4) / 4) steps_per_pass = (rows / thread_count - 4) / 4;
    task.steps_per_pass = steps_per_pass < 1 ? 1 : steps_per_pass > MAX_PASS_STEPS ? MAX_PASS_STEPS : steps_per_pass;
    Simulation* simulation = maxwell->simulation;
    PrepareTask* preparation = simulation->preparation;
    if (!preparation) {
        threadPoolRun(pool, thread_count, leapfrogTask, &task);
        return;
    }
    for (int done = 0; done < step_count;) {
        if (preparation->steps_left == 0) {
            if (!preparation->is_resting) leapfrogMoveShapes(maxwell, pool, thread_count);
            preparation->steps_left = preparation->is_resting ? step_count - done : preparation->steps_per_movement;
        }
        const int steps = step_count - done < preparation->steps_left ? step_count - done : preparation->steps_left;
        for (int first = 0; first < steps; first += MAX_PASS_STEPS) {
            task.step_count = steps - first < MAX_PASS_STEPS ? steps - first : MAX_PASS_STEPS;
            if (!simulation->drag_ratios) {
                threadPoolRun(pool, thread_count, leapfrogTask, &task);
                continue;
            }
            Real* values = maxwell->moment_values;
            for (int step = 0; step < task.step_count; step++) {
                ChargeMoment* moments = maxwell->moments + (size_t)step * CHARGE_MOMENTS * simulation->charge_count;
                values = chargeMoments(simulation, maxwell->time + 0.5 * maxwell->time_step, 1, moments, values);
                values = chargeMoments(simulation, maxwell->time + maxwell->time_step, 0, moments, values);
                static double boundary_values[4][MAX_BOUNDARY_CONDITIONS];
                static Real beam_factors[4][MAX_PULSES][2];
                simulationStageValues(simulation, maxwell->time + 0.5 * maxwell->time_step, 0.0, boundary_values, beam_factors);
                memcpy(task.boundary_values[step], boundary_values[0], sizeof(boundary_values[0]));
                memcpy(task.beam_factors[step], beam_factors[0], sizeof(beam_factors[0]));
                task.wall_times[step] = (Real)(maxwell->time + 0.5 * maxwell->time_step - simulation->wall_time);
                maxwell->time += maxwell->time_step;
                simulationStageValues(simulation, maxwell->time, 0.0, boundary_values, beam_factors);
                memcpy(task.next_boundary_values[step], boundary_values[0], sizeof(boundary_values[0]));
            }
            threadPoolRun(pool, thread_count, leapfrogDragTask, &task);
        }
        preparation->steps_left -= steps;
        done += steps;
    }
}

// The simulation can do steps of 2.5 or 2.7 divided by the highest frequency of the grid, and this of 2
static double leapfrogTimeStep(const Simulation* simulation) {
    return simulation->time_step * 0.72;
}

static double seconds() {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}

int main(int argument_count, char** arguments) {
    if (argument_count < 5) fatalError("see the start of the file");
    const char *mode = arguments[1], *path = arguments[2];
    const int cells = atoi(arguments[3]);
    const double end_time = atof(arguments[4]);
    const int max_cells = strcmp(mode, "converge") == 0 ? 3 * cells : cells;
    const bool uses_integral = argument_count > 5;
    const size_t scratch_size = simulationScratchSize(max_cells);
    MemoryArena arena = memoryArenaCreateFromSystem(simulationArenaSize(max_cells, 16) + scratch_size + (size_t)(max_cells + 32) * (max_cells + 32) * 32 * sizeof(Real) + (64 << 20));
    MemoryArena scratch = memoryArenaSplit(&arena, scratch_size);
    static ThreadPool pool;
    static Scene scene;
    static Simulation simulation;
    static Maxwell maxwell;
    char error[256];
    const int core_count = physicalCoreCount();
    threadPoolInitialize(&pool, &arena, 16);
    if (!sceneFileLoad(&scene, path, &scratch, error, sizeof(error))) fatalError("%s", error);
    const size_t arena_start = arena.used;
    auto start = [&](int cells_per_side) {
        arena.used = arena_start;
        scratch.used = 0;
        if (!simulationInitialize(&simulation, &arena, &scratch, &pool, core_count, &scene, cells_per_side, 16, error, sizeof(error))) fatalError("%s", error);
        maxwellInitialize(&maxwell, &simulation, &arena);
    };
    if (strcmp(mode, "check") == 0) {
        static uint64_t hashes[4];
        double highest[4] = {};
        for (int run = 0; run < 4; run++) {
            const int thread_counts[4] = {core_count, 1, 3, core_count}, steps_per_pass[4] = {8, 1, 5, 16};
            start(cells);
            maxwell.uses_integral = run == 3 && simulation.charge_count == 0;
            leapfrogStart(&maxwell, leapfrogTimeStep(&simulation));
            leapfrogAdvance(&maxwell, &pool, thread_counts[run], (int)ceil(end_time / maxwell.time_step), steps_per_pass[run]);
            for (int i = 0; i < cells * cells; i++) {
                const Real value = maxwell.wave[simulationCell(&simulation, i % cells, i / cells)];
                uint64_t bits = 0;
                memcpy(&bits, &value, sizeof(value));
                hashes[run] = (hashes[run] ^ bits) * 1099511628211u;
                highest[run] = fmax(highest[run], fabs((double)value));
            }
        }
        start(cells);
        simulationAdvance(&simulation, &pool, core_count, simulation.time_step, (int)ceil(end_time / simulation.time_step), INFINITY);
        double simulation_highest = 0.0;
        for (int i = 0; i < cells * cells; i++) simulation_highest = fmax(simulation_highest, fabs((double)simulation.fields.velocity[simulationCell(&simulation, i % cells, i / cells)]));
        printf("simulation %.4g, ", simulation_highest);
        printf("%s: %s with other threads, highest wave at %.0f %.4g, with %s %.4g\n", path, hashes[0] == hashes[1] && hashes[0] == hashes[2] ? "the same" : "DIFFERENT", end_time, highest[0], simulation.trail[0] ? "16 steps" : "the integral", highest[3]);
    } else if (strcmp(mode, "compare") == 0) {
        start(cells);
        const int step_count = (int)ceil(end_time / simulation.time_step);
        maxwellRungeKutta(&maxwell, &arena, end_time / step_count, step_count);
        simulationAdvance(&simulation, &pool, core_count, end_time / step_count, step_count, INFINITY);
        double difference = 0.0, highest = 0.0;
        for (int i = 0; i < cells * cells; i++) {
            const int cell = simulationCell(&simulation, i % cells, i / cells);
            difference = fmax(difference, fabs((double)maxwell.wave[cell] - (double)simulation.fields.velocity[cell]));
            highest = fmax(highest, fabs((double)simulation.fields.velocity[cell]));
        }
        printf("%s: difference %.1e of %.3g\n", path, difference, highest);
    } else if (strcmp(mode, "converge") == 0) {
        float* const reference = memoryArenaPushArrayUncleared<float>(&arena, (size_t)cells * cells);
        const size_t kept = arena.used;
        double errors[2] = {}, sum = 0.0;
        for (int run = 0; run < 3; run++) {
            const int side = run == 0 ? 3 * cells : cells;
            arena.used = kept;
            scratch.used = 0;
            if (!simulationInitialize(&simulation, &arena, &scratch, &pool, core_count, &scene, side, 16, error, sizeof(error))) fatalError("%s", error);
            const double max_step = run == 2 ? leapfrogTimeStep(&simulation) : simulation.time_step;
            const int step_count = (int)ceil(end_time / max_step);
            if (run == 2) {
                maxwellInitialize(&maxwell, &simulation, &arena);
                maxwell.uses_integral = uses_integral;
                leapfrogStart(&maxwell, end_time / step_count);
                leapfrogAdvance(&maxwell, &pool, core_count, step_count, 8);
            } else {
                simulationAdvance(&simulation, &pool, core_count, end_time / step_count, step_count, INFINITY);
            }
            const Real* wave = run == 2 ? maxwell.wave : simulation.fields.velocity;
            for (int i = 0; i < cells * cells; i++) {
                const int column = i % cells, row = i / cells, cell = run == 0 ? simulationCell(&simulation, 3 * column + 1, 3 * row + 1) : simulationCell(&simulation, column, row);
                if (run == 0) reference[i] = !simulation.has_fluid[cell] || simulation.center_is_solid[cell] ? NAN : (float)wave[cell], sum += isnan(reference[i]) ? 0.0 : reference[i] * reference[i];
                else if (!isnan(reference[i]) && simulation.has_fluid[cell] && !simulation.center_is_solid[cell]) errors[run - 1] += pow((double)wave[cell] - (double)reference[i], 2.0);
            }
        }
        printf("%s at %d: relative error %.2e with the simulation, %.2e with the leapfrog\n", path, cells, sqrt(errors[0] / sum), sqrt(errors[1] / sum));
    } else {
        const int thread_count = atoi(arguments[4]);
        start(cells);
        const int kind_count = simulation.trail[0] ? 1 : 2; // with slopes and with the integral
        double best = INFINITY, bests[2][3] = {{INFINITY, INFINITY, INFINITY}, {INFINITY, INFINITY, INFINITY}};
        for (int kind = 0; kind < kind_count; kind++) {
            start(cells);
            maxwell.uses_integral = kind == 1;
            // Both move the same geometry, so not at the same time
            for (int i = 0; i < 6; i++) {
                double start_time = seconds();
                simulationAdvance(&simulation, &pool, thread_count, simulation.time_step, 48, INFINITY);
                best = fmin(best, (seconds() - start_time) * 1e3 / (48 * simulation.time_step / 0.01));
            }
            if (simulation.preparation) {
                start(cells);
                maxwell.uses_integral = kind == 1;
            }
            leapfrogStart(&maxwell, leapfrogTimeStep(&simulation));
            for (int i = 0; i < 6; i++) {
                double start_time;
                for (int k = 0; k < 3; k++) {
                    start_time = seconds();
                    leapfrogAdvance(&maxwell, &pool, thread_count, 48, 4 << k);
                    bests[kind][k] = fmin(bests[kind][k], (seconds() - start_time) * 1e3 / (48 * maxwell.time_step / 0.01));
                }
            }
        }
        printf("%s at %d with %d threads, ms for each 0.01: simulation %.2f, leapfrog with 4, 8 or 16 steps in each pass %.2f %.2f %.2f", path, cells, thread_count, best, bests[0][0], bests[0][1], bests[0][2]);
        if (kind_count == 2) printf(", and with the integral %.2f %.2f %.2f", bests[1][0], bests[1][1], bests[1][2]);
        printf("\n");
    }
    return 0;
}
