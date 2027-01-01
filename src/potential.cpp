#include "potential.h"

#include <math.h>
#include <string.h>

// Of the inside of a conductor, against empty space
static const float CONDUCTOR_PERMITTIVITY = 1000.0f;
static const double POTENTIAL_CHARGE_REACH = 3.5; // in radii
static const int MAX_POTENTIAL_ITERATIONS = 40;
static const double POTENTIAL_TOLERANCE = 1e-6; // energy of the error, against the squares of the charges
static const int EDGE_SAMPLE_DISTANCE = 4;      // the values in between are interpolated

// The charge in a square of the grid, from far away: its sum, in a place, and how it is spread around it
struct ChargeBlock {
    double x, y, charge, dipole_x, dipole_y;
};
static const int CHARGE_BLOCKS_PER_SIDE = 32;

void potentialInitialize(Potential* potential, MemoryArena* arena) {
    *potential = {};
    const size_t stride = MAX_POTENTIAL_SIDE + 2, size = stride * stride;
    Real** const arrays[3] = {&potential->solution, &potential->direction, &potential->product};
    for (Real** values : arrays) *values = (Real*)memoryArenaPush(arena, size * sizeof(Real), 64);
    for (int i = 0, side = MAX_POTENTIAL_SIDE; i < (int)ARRAY_COUNT(potential->levels); i++, side = (side + 1) / 2) {
        FieldLevel* level = &potential->levels[i];
        Real** const level_arrays[7] = {&level->left, &level->bottom, &level->diagonal, &level->inverse_diagonal, &level->solution, &level->source, &level->residual};
        for (Real** values : level_arrays) *values = (Real*)memoryArenaPush(arena, (size_t)(side + 2) * (side + 2) * sizeof(Real), 64);
    }
    for (int i = 0; i < 4; i++) {
        potential->edge_fluxes[i] = memoryArenaPushArray<Real>(arena, stride);
        potential->edge_values[i] = memoryArenaPushArray<double>(arena, stride);
    }
    potential->row_sums = memoryArenaPushArray<double>(arena, stride);
    potential->values = memoryArenaPushArray<float>(arena, size);
    potential->conductor_charges = memoryArenaPushArray<Real>(arena, size);
    potential->blocks = memoryArenaPushArray<ChargeBlock>(arena, CHARGE_BLOCKS_PER_SIDE * CHARGE_BLOCKS_PER_SIDE);
    potential->charges = memoryArenaPushArray<StillCharge>(arena, MAX_TOTAL_COPIES);
}

struct PotentialTask {
    Potential* potential;
    const Simulation* simulation;
    int charge_count;
    double square_sum; // of the charges
    // Of what is written
    double spacing;
    uint16_t* phases;
    float *copies, *vertices;
    int vertices_per_side;
    float solid_value;
    float max_values[MAX_THREADS];
};

static void prepareLevelsTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    Potential* potential = ((PotentialTask*)data)->potential;
    fieldLevelsPrepare(pool, thread_index, thread_count, potential->levels, potential->level_count);
}

void potentialStart(Potential* potential, MemoryArena* scratch, ThreadPool* pool, int thread_count, const Simulation* simulation, const Scene* scene) {
    const size_t scratch_start = scratch->used;
    const int n = simulation->cells_per_side, side = n < MAX_POTENTIAL_SIDE ? n : MAX_POTENTIAL_SIDE;
    const size_t stride = side + 2;
    potential->side = side;
    potential->level_count = potential->block_count = 0;
    for (int level_side = side;; level_side = (level_side + 1) / 2) {
        FieldLevel* level = &potential->levels[potential->level_count++];
        level->cells_per_side = level_side;
        const size_t size = (size_t)(level_side + 2) * (level_side + 2) * sizeof(Real);
        Real* const arrays[7] = {level->left, level->bottom, level->diagonal, level->inverse_diagonal, level->solution, level->source, level->residual};
        for (Real* values : arrays) memset(values, 0, size);
        if (level_side <= 8) break;
    }
    memset(potential->solution, 0, stride * stride * sizeof(Real));
    memset(potential->direction, 0, stride * stride * sizeof(Real));
    potential->is_grounded = false;
    for (int edge = 0; edge < 4; edge++) {
        const BoundaryType type = scene->boundary_conditions[scene->edge_conditions[edge]].type;
        potential->is_periodic[edge / 2] = simulation->is_periodic[edge / 2];
        potential->is_fixed[edge] = type == BOUNDARY_NEUMANN || type == BOUNDARY_ABSORBING;
        potential->is_grounded = potential->is_grounded || type == BOUNDARY_NEUMANN;
        memset(potential->edge_fluxes[edge], 0, stride * sizeof(Real));
        memset(potential->edge_values[edge], 0, stride * sizeof(double));
    }

    // The electric field that goes along each face of a cell crosses between two corners
    float *left_faces = memoryArenaPushArrayUncleared<float>(scratch, (size_t)n * n), *bottom_faces = memoryArenaPushArrayUncleared<float>(scratch, (size_t)n * n);
    simulationFaceFluxes(simulation, left_faces, bottom_faces);
    // Solids are conductors, except the ones that have next to them a wall with a fixed field
    uint8_t* is_insulator = memoryArenaPushArray<uint8_t>(scratch, (size_t)n * n);
    {
        int* stack = memoryArenaPushArrayUncleared<int>(scratch, (size_t)n * n);
        int stack_count = 0;
        for (int i = 0; i < simulation->irregular_cell_count; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            double flux = irregular->diagonal;
            for (int j = 0; j < 4; j++) flux -= (double)irregular->neighbor_coefficients[j] + (double)irregular->corner_coefficients[j];
            const int column = irregular->cell % simulation->stride - simulation->first_column - 1, row = irregular->cell / simulation->stride - simulation->first_row - 1;
            if (flux <= 1e-5 * (double)irregular->diagonal || column < 0 || column >= n || row < 0 || row >= n) continue;
            for (int j = 0; j < 9; j++) {
                const int x = column + j % 3 - 1, y = row + j / 3 - 1;
                if (x < 0 || x >= n || y < 0 || y >= n || simulation->has_fluid[simulationCell(simulation, x, y)] || is_insulator[(size_t)y * n + x]) continue;
                is_insulator[(size_t)y * n + x] = 1;
                stack[stack_count++] = y * n + x;
            }
        }
        while (stack_count > 0) {
            const int cell = stack[--stack_count];
            for (int j = 0; j < 4; j++) {
                const int x = cell % n + (j == 0 ? -1 : j == 1), y = cell / n + (j == 2 ? -1 : j == 3);
                if (x < 0 || x >= n || y < 0 || y >= n || simulation->has_fluid[simulationCell(simulation, x, y)] || is_insulator[(size_t)y * n + x]) continue;
                is_insulator[(size_t)y * n + x] = 1;
                stack[stack_count++] = y * n + x;
            }
        }
    }
    // Permittivities between the corners, along x and along y: the ones of the faces on the way, one after the other
    FieldLevel* finest = &potential->levels[0];
    const int sample_count = (n + side - 1) / side;
    for (int axis = 0; axis < 2; axis++) {
        const float* faces = axis == 0 ? bottom_faces : left_faces;
        for (int row = 1; row <= side + 1; row++) {
            for (int column = 1; column <= side + 1; column++) {
                double sum = 0.0;
                int insulator_count = 0, count = 0;
                for (int i = 0; i < sample_count; i++) {
                    const double along = ((axis == 0 ? column : row) - 2 + (i + 0.5) / sample_count) * n / side; // from the previous corner
                    int cell_along = (int)floor(along), face = (int)lround((double)((axis == 0 ? row : column) - 1) * n / side);
                    if (cell_along < 0) cell_along = n - 1; // only used if it is periodic
                    // In the edges there are no faces, the next ones are the same
                    if (potential->is_periodic[1 - axis]) face %= n;
                    else face = face < 1 ? 1 : face > n - 1 ? n - 1 : face;
                    const int x = axis == 0 ? cell_along : face, y = axis == 0 ? face : cell_along;
                    const size_t cell = (size_t)y * n + x, before = axis == 0 ? (size_t)(y > 0 ? y - 1 : n - 1) * n + x : (size_t)y * n + (x > 0 ? x - 1 : n - 1);
                    const float flux = faces[cell];
                    if (flux <= 0.0f && is_insulator[cell] && is_insulator[before]) {
                        insulator_count++;
                        continue;
                    }
                    const bool is_next_to_insulator = flux <= 0.0f && (is_insulator[cell] || is_insulator[before]);
                    sum += is_next_to_insulator ? 1.0 : fmax((double)flux, 1.0 / CONDUCTOR_PERMITTIVITY);
                    count++;
                }
                (axis == 0 ? finest->left : finest->bottom)[row * stride + column] = 2 * insulator_count >= sample_count ? (Real)0 : (Real)(count / sum);
            }
        }
    }
    // The edges. What goes to the known values is in the diagonal
    for (int edge = 0; edge < 4; edge++) {
        const bool is_high = edge % 2;
        if (potential->is_periodic[edge / 2]) continue;
        const size_t across = edge < 2 ? 1 : stride, along = edge < 2 ? stride : 1;
        Real* links = edge < 2 ? finest->left : finest->bottom;
        for (int i = 1; i <= side; i++) {
            const size_t corner = i * along + (is_high ? side : 1) * across;
            if (!potential->is_fixed[edge]) {
                links[corner + (is_high ? across : 0)] = 0;
                continue;
            }
            const size_t link = corner + across, inside = is_high ? corner : corner + across; // the first corner of the lower edges is the one that is known
            potential->edge_fluxes[edge][i] = links[link];
            finest->diagonal[inside] += links[link];
            links[link] = 0;
            if (is_high) continue;
            links[corner] = 0;
        }
    }
    for (int edge = 0; edge < 4; edge += 2) {
        // Nothing goes along a known edge either
        if (!potential->is_fixed[edge]) continue;
        const size_t across = edge < 2 ? 1 : stride, along = edge < 2 ? stride : 1;
        Real* links = edge < 2 ? finest->bottom : finest->left;
        for (int i = 1; i <= side + 1; i++) links[i * along + across] = 0;
        for (int i = 1; i <= side; i++) finest->diagonal[i * along + across] = 0;
    }
    PotentialTask task = {};
    task.potential = potential;
    threadPoolRun(pool, thread_count < side ? thread_count : side, prepareLevelsTask, &task);
    scratch->used = scratch_start;
}

static double sumPotentialRows(ThreadPool* pool, const Potential* potential) {
    threadPoolBarrier(pool);
    double sum = 0.0;
    for (int row = 1; row <= potential->side; row++) sum += potential->row_sums[row];
    threadPoolBarrier(pool);
    return sum;
}

// Conjugate gradients, with a multigrid cycle as preconditioner
static void potentialTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    PotentialTask* task = (PotentialTask*)data;
    Potential* potential = task->potential;
    const int side = potential->side;
    const size_t stride = side + 2;
    const int first_row = 1 + side * thread_index / thread_count, last_row = side * (thread_index + 1) / thread_count;
    const FieldLevel* finest = &potential->levels[0];
    Real *residual = finest->source, *preconditioned = finest->solution, *solution = potential->solution, *direction = potential->direction, *product = potential->product;
    const StillCharge* charges = potential->charges;

    // The known edges. With a pair of periodic ones, the potential of a row of charges
    for (int edge = 0; edge < 4; edge++) {
        if (!potential->is_fixed[edge] || potential->is_grounded) continue;
        const int sample_count = (side + EDGE_SAMPLE_DISTANCE - 1) / EDGE_SAMPLE_DISTANCE + 1;
        double* values = potential->edge_values[edge];
        for (int sample = sample_count * thread_index / thread_count; sample < sample_count * (thread_index + 1) / thread_count; sample++) {
            const int i = sample * EDGE_SAMPLE_DISTANCE < side ? sample * EDGE_SAMPLE_DISTANCE : side;
            const double x = edge < 2 ? (edge % 2) * side : i, y = edge < 2 ? i : (edge % 2) * side, half_turn = M_PI / side;
            double sum = 0.0;
            for (int j = 0; j < task->charge_count; j++) {
                const double distance_x = x - charges[j].position.x, distance_y = y - charges[j].position.y;
                double square;
                if (potential->is_periodic[0]) square = pow(sin(half_turn * distance_x), 2.0) + pow(sinh(half_turn * distance_y), 2.0);
                else if (potential->is_periodic[1]) square = pow(sinh(half_turn * distance_x), 2.0) + pow(sin(half_turn * distance_y), 2.0);
                else square = (distance_x * distance_x + distance_y * distance_y) * 4.0 / ((double)side * side);
                sum -= charges[j].charge / (4.0 * M_PI) * log(fmax(square, 1e-12));
            }
            for (int j = 0; j < potential->block_count; j++) {
                // The logarithm of the distance, or of the one to a row of charges, and its slope
                const ChargeBlock* block = &potential->blocks[j];
                const double distance_x = x - block->x, distance_y = y - block->y;
                double square, slope_x, slope_y;
                if (potential->is_periodic[0] || potential->is_periodic[1]) {
                    const int axis = potential->is_periodic[0] ? 0 : 1;
                    const double around = half_turn * (axis == 0 ? distance_x : distance_y), across = half_turn * (axis == 0 ? distance_y : distance_x);
                    square = fmax(pow(sin(around), 2.0) + pow(sinh(across), 2.0), half_turn * half_turn);
                    const double slope_around = half_turn * sin(2.0 * around) / square, slope_across = half_turn * sinh(2.0 * across) / square;
                    slope_x = axis == 0 ? slope_around : slope_across, slope_y = axis == 0 ? slope_across : slope_around;
                } else {
                    const double own_square = fmax(distance_x * distance_x + distance_y * distance_y, 1.0);
                    square = own_square * 4.0 / ((double)side * side);
                    slope_x = 2.0 * distance_x / own_square, slope_y = 2.0 * distance_y / own_square;
                }
                sum -= (block->charge * log(square) - block->dipole_x * slope_x - block->dipole_y * slope_y) / (4.0 * M_PI);
            }
            values[i + 1] = sum;
        }
    }
    threadPoolBarrier(pool);
    if (thread_index == 0) {
        for (int edge = 0; edge < 4; edge++) {
            if (!potential->is_fixed[edge] || potential->is_grounded) continue;
            double* values = potential->edge_values[edge];
            for (int i = 0; i < side; i += EDGE_SAMPLE_DISTANCE) {
                const int next = i + EDGE_SAMPLE_DISTANCE < side ? i + EDGE_SAMPLE_DISTANCE : side;
                for (int j = i + 1; j < next; j++) values[j + 1] = values[i + 1] + (values[next + 1] - values[i + 1]) * (j - i) / (next - i);
            }
        }
    }

    threadPoolBarrier(pool);

    // The charge in the square around each corner
    for (int row = first_row; row <= last_row; row++) memset(residual + row * stride, 0, stride * sizeof(Real));
    for (int i = 0; i < task->charge_count; i++) {
        const StillCharge* charge = &charges[i];
        const double reach = POTENTIAL_CHARGE_REACH * charge->radius, charge_x = charge->position.x, charge_y = charge->position.y;
        const int start_row = (int)floor(charge_y - reach + 0.5), end_row = (int)floor(charge_y + reach + 0.5);
        const int start_column = (int)floor(charge_x - reach + 0.5), end_column = (int)floor(charge_x + reach + 0.5);
        if (start_row >= 0 && end_row < side && (end_row + 1 < first_row || start_row + 1 > last_row)) continue; // it is of other threads
        float parts[2 * (MAX_POTENTIAL_SIDE + 2)];
        int part_count = 0; // the columns are only computed if they are needed
        double below = -0.5;
        for (int j = start_row; j <= end_row; j++) {
            const int wrapped = potential->is_periodic[1] ? j - side * (int)floor((double)j / side) : j;
            const double above = j < end_row ? 0.5 * erf((j + 0.5 - charge_y) / charge->radius) : 0.5, part = above - below;
            below = above;
            if (wrapped + 1 < first_row || wrapped + 1 > last_row) continue;
            if (part_count == 0) {
                double before = -0.5;
                for (int k = start_column; k <= end_column && part_count < (int)ARRAY_COUNT(parts); k++) {
                    const double after = k < end_column ? 0.5 * erf((k + 0.5 - charge_x) / charge->radius) : 0.5;
                    parts[part_count++] = (float)(after - before);
                    before = after;
                }
            }
            Real* row = residual + (size_t)(wrapped + 1) * stride + 1;
            for (int k = 0; k < part_count; k++) {
                int column = start_column + k;
                if (potential->is_periodic[0]) column = column < 0 ? column + side : column >= side ? column - side : column;
                if (column >= 0 && column < side) row[column] += (Real)(charge->charge * part * parts[k]);
            }
        }
    }
    for (int row = first_row; row <= last_row && task->simulation->has_conductors; row++) {
        for (int column = 1; column <= side; column++) residual[row * stride + column] += potential->conductor_charges[(size_t)(row - 1) * side + column - 1];
    }
    // Periodic domains have an opposite charge spread everywhere, and their potential can have any constant added
    const bool has_constant = (!potential->is_fixed[0] && !potential->is_fixed[1] && !potential->is_fixed[2] && !potential->is_fixed[3]);
    if (has_constant) {
        for (int values = 0; values < 2; values++) {
            Real* array = values == 0 ? residual : solution;
            for (int row = first_row; row <= last_row; row++) {
                double sum = 0.0;
                for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) sum += (double)array[corner];
                potential->row_sums[row] = sum;
            }
            const Real mean = (Real)(sumPotentialRows(pool, potential) / ((double)side * side));
            for (int row = first_row; row <= last_row; row++) {
                for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) array[corner] -= mean;
            }
        }
    }
    for (int edge = 0; edge < 4; edge++) {
        if (!potential->is_fixed[edge]) continue;
        const size_t across = edge < 2 ? 1 : stride, along = edge < 2 ? stride : 1;
        const int line = edge % 2 ? side : 2;
        for (int i = edge < 2 ? first_row : 1; i <= (edge < 2 ? last_row : side); i++) {
            if (edge >= 2 && (line < first_row || line > last_row)) continue;
            residual[i * along + line * across] += potential->edge_fluxes[edge][i] * (Real)potential->edge_values[edge][i];
        }
    }
    // The corners whose value is known have no equation
    for (int row = first_row; row <= last_row; row++) {
        for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) {
            if (finest->diagonal[corner] == 0) residual[corner] = solution[corner] = 0;
        }
    }
    fieldWrapRows(potential->is_periodic, solution, side, first_row, last_row);
    threadPoolBarrier(pool);

    const auto multiplyRow = [=](const Real* values, int row) {
        #pragma GCC ivdep
        for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) {
            product[corner] = finest->diagonal[corner] * values[corner] - finest->left[corner] * values[corner - 1] - finest->left[corner + 1] * values[corner + 1]
                - finest->bottom[corner] * values[corner - stride] - finest->bottom[corner + stride] * values[corner + stride];
        }
    };
    for (int row = first_row; row <= last_row; row++) {
        multiplyRow(solution, row);
        for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) residual[corner] -= product[corner];
    }
    threadPoolBarrier(pool);
    double previous_product = 0.0;
    int iteration = 0;
    for (; iteration < MAX_POTENTIAL_ITERATIONS; iteration++) {
        fieldLevelsCycle(pool, thread_index, thread_count, potential->is_periodic, potential->levels, potential->level_count);
        for (int row = first_row; row <= last_row; row++) {
            double sum = 0.0;
            for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) sum += (double)residual[corner] * (double)preconditioned[corner];
            potential->row_sums[row] = sum;
        }
        const double sum = sumPotentialRows(pool, potential);
        if (!(sum > POTENTIAL_TOLERANCE * task->square_sum)) break;
        const Real ratio = iteration > 0 ? (Real)(sum / previous_product) : (Real)0;
        previous_product = sum;
        for (int row = first_row; row <= last_row; row++) {
            for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) direction[corner] = preconditioned[corner] + ratio * direction[corner];
        }
        fieldWrapRows(potential->is_periodic, direction, side, first_row, last_row);
        threadPoolBarrier(pool);
        for (int row = first_row; row <= last_row; row++) {
            multiplyRow(direction, row);
            double row_sum = 0.0;
            for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) row_sum += (double)direction[corner] * (double)product[corner];
            potential->row_sums[row] = row_sum;
        }
        const double direction_sum = sumPotentialRows(pool, potential);
        if (!(direction_sum > 0.0)) break;
        const Real length = (Real)(sum / direction_sum);
        for (int row = first_row; row <= last_row; row++) {
            for (size_t corner = row * stride + 1; corner <= row * stride + side; corner++) {
                solution[corner] += length * direction[corner];
                residual[corner] -= length * product[corner];
            }
        }
        threadPoolBarrier(pool);
    }
    if (thread_index == 0) potential->iteration_count = iteration;

    // The result, with the edges
    fieldWrapRows(potential->is_periodic, solution, side, first_row, last_row);
    threadPoolBarrier(pool);
    const size_t value_stride = side + 1;
    for (int row = first_row; row <= last_row + (last_row == side); row++) {
        for (int column = 1; column <= side + 1; column++) {
            double value;
            if (potential->is_fixed[EDGE_LEFT] && column == 1) value = potential->edge_values[EDGE_LEFT][row];
            else if (potential->is_fixed[EDGE_RIGHT] && column == side + 1) value = potential->edge_values[EDGE_RIGHT][row];
            else if (potential->is_fixed[EDGE_BOTTOM] && row == 1) value = potential->edge_values[EDGE_BOTTOM][column];
            else if (potential->is_fixed[EDGE_TOP] && row == side + 1) value = potential->edge_values[EDGE_TOP][column];
            else {
                // Without a known value the last ones are repeated
                const int x = column == side + 1 && !potential->is_periodic[0] ? side : column, y = row == side + 1 && !potential->is_periodic[1] ? side : row;
                value = solution[y * stride + x];
            }
            potential->values[(row - 1) * value_stride + column - 1] = (float)value;
        }
    }
}

void potentialUpdate(Potential* potential, ThreadPool* pool, int thread_count, const Simulation* simulation) {
    PotentialTask task = {};
    task.potential = potential;
    task.simulation = simulation;
    const double scale = 0.5 * potential->side;
    const int charge_count = simulationShownCharges(simulation, potential->charges);
    if (simulation->has_conductors) {
        simulationConductorCharges(simulation, pool, thread_count, potential->charges, charge_count, potential->side, potential->conductor_charges);
        double sum = 0.0;
        for (int i = 0; i < potential->side * potential->side; i++) sum += fabs((double)potential->conductor_charges[i]);
        task.square_sum += 0.25 * sum * sum;
        const int side = potential->side;
        potential->block_count = 0;
        for (int i = 0; i < CHARGE_BLOCKS_PER_SIDE * CHARGE_BLOCKS_PER_SIDE && !potential->is_grounded; i++) {
            const int column = i % CHARGE_BLOCKS_PER_SIDE, row = i / CHARGE_BLOCKS_PER_SIDE;
            const int first_column = side * column / CHARGE_BLOCKS_PER_SIDE, end_column = side * (column + 1) / CHARGE_BLOCKS_PER_SIDE, first_row = side * row / CHARGE_BLOCKS_PER_SIDE, end_row = side * (row + 1) / CHARGE_BLOCKS_PER_SIDE;
            ChargeBlock block = {0.5 * (first_column + end_column - 1), 0.5 * (first_row + end_row - 1), 0.0, 0.0, 0.0};
            bool is_empty = true;
            for (int y = first_row; y < end_row; y++) {
                for (int x = first_column; x < end_column; x++) {
                    const double charge = (double)potential->conductor_charges[(size_t)y * side + x];
                    block.charge += charge;
                    block.dipole_x += charge * (x - block.x);
                    block.dipole_y += charge * (y - block.y);
                    is_empty = is_empty && charge == 0.0;
                }
            }
            if (!is_empty) potential->blocks[potential->block_count++] = block;
        }
    }
    for (int i = 0; i < charge_count; i++) {
        const StillCharge charge = potential->charges[i];
        Vector2 position = charge.position;
        // Also what has faded at an absorbing edge, with almost nothing left the error doesn't have to be smaller
        const double whole_charge = i < simulation->still_charge_count ? charge.charge : simulation->charges[i - simulation->still_charge_count].charge;
        task.square_sum += whole_charge * whole_charge;
        if (charge.charge == 0.0) continue;
        if (potential->is_periodic[0]) position.x -= 2.0 * floor(0.5 * (position.x + 1.0));
        if (potential->is_periodic[1]) position.y -= 2.0 * floor(0.5 * (position.y + 1.0));
        potential->charges[task.charge_count++] = {{scale * (position.x + 1.0), scale * (position.y + 1.0)}, scale * charge.radius, charge.charge};
    }
    threadPoolRun(pool, thread_count < potential->side ? thread_count : potential->side, potentialTask, &task);
}

double potentialAt(const Potential* potential, double x, double y) {
    const int side = potential->side;
    const double column = fmin(fmax((x + 1.0) * 0.5 * side, 0.0), side), row = fmin(fmax((y + 1.0) * 0.5 * side, 0.0), side);
    const int left = column < side ? (int)column : side - 1, bottom = row < side ? (int)row : side - 1;
    const double s = column - left, t = row - bottom;
    const float *lower = potential->values + (size_t)bottom * (side + 1) + left, *upper = lower + side + 1;
    return (1.0 - t) * ((1.0 - s) * (double)lower[0] + s * (double)lower[1]) + t * ((1.0 - s) * (double)upper[0] + s * (double)upper[1]);
}

static void writePotentialTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    PotentialTask* task = (PotentialTask*)data;
    const Simulation* simulation = task->simulation;
    const int vertices_per_side = task->vertices_per_side, cells_per_vertex = simulation->cells_per_side / vertices_per_side;
    const int side = task->potential->side;
    const double lines_per_unit = 1.0 / task->spacing; // infinite without phases
    const double corners_per_cell = (double)side / simulation->cells_per_side;
    float max_value = 0.0f;
    for (int row = vertices_per_side * thread_index / thread_count; row < vertices_per_side * (thread_index + 1) / thread_count; row++) {
        // The same as potentialAt, a row at a time
        const double y = (linePhaseCell(row, cells_per_vertex) + 0.5) * corners_per_cell, t = y - (int)y;
        const float *lower = task->potential->values + (size_t)(int)y * (side + 1), *upper = lower + side + 1;
        for (int column = 0; column < vertices_per_side && task->phases; column++) {
            const double x = (linePhaseCell(column, cells_per_vertex) + 0.5) * corners_per_cell, s = x - (int)x;
            const int i = (int)x;
            const double value = (1.0 - t) * ((1.0 - s) * (double)lower[i] + s * (double)lower[i + 1]) + t * ((1.0 - s) * (double)upper[i] + s * (double)upper[i + 1]);
            task->phases[2 * ((size_t)row * vertices_per_side + column) + 1] = linePhase(value, lines_per_unit);
        }
        for (int column = 0; column < vertices_per_side && !task->phases; column++) {
            const size_t vertex = (size_t)row * vertices_per_side + column;
            int count = 0;
            for (int i = 0; i < cells_per_vertex * cells_per_vertex; i++) {
                const int cell = simulationCell(simulation, column * cells_per_vertex + i % cells_per_vertex, row * cells_per_vertex + i / cells_per_vertex);
                count += simulation->has_fluid[cell] && !simulation->center_is_solid[cell];
            }
            const bool is_solid = 2 * count < cells_per_vertex * cells_per_vertex;
            const float value = is_solid ? 0.0f : (float)potentialAt(task->potential, (column + 0.5) * 2.0 / vertices_per_side - 1.0, (row + 0.5) * 2.0 / vertices_per_side - 1.0);
            task->copies[vertex] = value;
            task->vertices[vertex] = is_solid ? task->solid_value : value;
            max_value = fabsf(value) > max_value ? fabsf(value) : max_value;
        }
    }
    task->max_values[thread_index] = max_value;
}

float potentialWriteVertices(const Potential* potential, ThreadPool* pool, int thread_count, const Simulation* simulation, float* values, float* vertices, int vertices_per_side, float solid_value) {
    PotentialTask task = {};
    task.potential = (Potential*)potential;
    task.simulation = simulation;
    task.copies = values;
    task.vertices = vertices;
    task.vertices_per_side = vertices_per_side;
    task.solid_value = solid_value;
    threadPoolRun(pool, thread_count, writePotentialTask, &task);
    float max_value = 0.0f;
    for (float value : task.max_values) max_value = fmaxf(max_value, value);
    return max_value;
}

void potentialWritePhases(const Potential* potential, ThreadPool* pool, int thread_count, const Simulation* simulation, double spacing, uint16_t* phases, int vertices_per_side) {
    PotentialTask task = {};
    task.potential = (Potential*)potential;
    task.simulation = simulation;
    task.spacing = spacing;
    task.phases = phases;
    task.vertices_per_side = vertices_per_side;
    threadPoolRun(pool, thread_count, writePotentialTask, &task);
}
