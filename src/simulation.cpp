#include "simulation.h"
#include "base.h"
#include "cut_cells.h"

#include <emmintrin.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

// The mass of every cell is at least K_ii / MAX_STIFFNESS_RATIO. It is 4 for a
// full cell, being bigger leaves it some mass to give to small cut cells.
static const double MAX_STIFFNESS_RATIO = 8.0;
static const double MAX_ABSORPTION_RATIO = 3.0;
static const double MIN_CELL_VOLUME = 1e-6;

// Length of the source of a beam, in wavelengths. What it sends backwards is
// exp(-(4 pi length)^2 / 2) = 3e-6 times the beam
static const double BEAM_SOURCE_LENGTH = 0.4;
static const double BEAM_START_PERIODS = 3.0; // it grows during this time. A sudden start sends waves everywhere
static const int BEAM_VALUES_PER_CELL = 4; // of the grid, for all the beams. One that covered all of it would need 2
static const int CELLS_PER_BEAM_RUN = 4;

// Waves that arrive at an absorbing edge go on in a layer of hidden cells, a perfectly matched
// layer. There the direction x across the edge is stretched by s = 1 + absorption / (i w):
//
//     (i w)^2 sx sy u = d/dx (sy / sx du/dx) + d/dy (sx / sy du/dy)
//
// so waves of any direction and frequency decrease without being reflected. Only the grid
// reflects something: less than 0.2% up to 60 degrees and 0.7% at 75. In time, each flux f has
// something added that starts at zero:
//
//     g_t = (absorption along the face - absorption across it) f - absorption across it * g
//
// This is only right if nothing changes across the edge, so the last cells of the domain are
// repeated in all the layer. The absorption is absorption(t) = MAX_LAYER_ABSORPTION * t^1.5
// from the edge, t = 0, to the end of the layer. With more, time steps would be smaller.
static const int LAYER_CELLS = 12;
static const double MAX_LAYER_ABSORPTION = 2.0; // c / cell_size
static const int PACKED_LAYER_COLUMNS = 32;     // of the left and right layers together, with the faces at both sides

enum CellState {
    CELL_SOLID,
    CELL_FLUID,
    CELL_ELIMINATED, // mostly solid cell cut by a Dirichlet boundary
};

struct CellFluxes {
    double neighbors[4]; // indexed by DomainEdge
    double corners[4];   // see IrregularCell
    double diagonal;
    double negative_sum; // of the negative ones of neighbors and corners, without sign
    double absorption;
    double absorbed_mass;
    bool is_fixed; // has a Dirichlet boundary
    BoundarySource sources[16];
    int source_count;
};

// A pass over the grid computes one or two time steps, of four stages each
static const int MAX_STEPS_PER_PASS = 2;
static const int MAX_STAGES = 4 * MAX_STEPS_PER_PASS;
static const int BUFFERED_STAGES = MAX_STAGES - 1; // the first one reads the grid

// Rows of the input of a stage that a thread keeps, for each field. Powers of two.
// The input of the first stage of a step is also its start, that all of them read.
static const int RING_ROWS = 4;
static const int START_RING_ROWS = 8;
static const int MIN_STREAMING_THREADS = 5; // less can't use all the bandwidth of the memory
static const int MIN_BAND_ROWS = 8; // with less, most of the work would be repeated

// Columns of the input of a stage that a block leaves to the next one, for each row and
// field. The last stage of a step is three columns behind the first one and reads its input.
static const int BLOCK_EDGE_INPUTS = 4;
static const int BLOCK_EDGE_STRIDE = MAX_STAGES * (2 + LAYER_FIELDS) * BLOCK_EDGE_INPUTS;
static const int MIN_BLOCK_COLUMNS = 32; // blocks can have two thirds of it, and all of a side layer must be in one
static_assert(MIN_BLOCK_COLUMNS * 2 / 3 - MAX_STAGES > LAYER_CELLS && PACKED_LAYER_COLUMNS >= 2 * (LAYER_CELLS + 2));

size_t simulationArenaSize(int cells_per_side, int max_thread_count) {
    const size_t side = cells_per_side + 2 * LAYER_CELLS + 2, cells = side * side;
    size_t row_buffers = (size_t)max_thread_count * (2 + (2 + LAYER_FIELDS) * BUFFERED_STAGES * START_RING_ROWS) * (side + 30) * sizeof(Real);
    row_buffers += (side + 2 * MAX_STAGES * max_thread_count) * BLOCK_EDGE_STRIDE * sizeof(Real);
    row_buffers += 2 * LAYER_FIELDS * (2 * LAYER_CELLS + PACKED_LAYER_COLUMNS) * side * sizeof(Real) + 4 * side * (6 * sizeof(Real) + 16 * sizeof(LayerSource));
    return row_buffers + cells * (4 * sizeof(Real) + sizeof(double) + 2 + sizeof(IrregularCell) + sizeof(RegularRun) + sizeof(CellRun) + sizeof(BoundarySource) + sizeof(BoundaryPoint)
        + BEAM_VALUES_PER_CELL * sizeof(Real)) + cells / CELLS_PER_BEAM_RUN * sizeof(BeamRun) + 1024 * 1024;
}

size_t simulationScratchSize(int cells_per_side) {
    size_t cells = (size_t)(cells_per_side + 2) * (cells_per_side + 2);
    return cells * 240 + 256 * 1024 * 1024; // the second part is for the curves, that can have many copies
}

// Forces between the centers of four neighboring cells where the boundary of a lens
// crosses the square between them. Corners go in this order: lower left, lower right,
// upper left, upper right. The force on corner i is the sum of stiffness[i][j] * u[j].
//
// The functions that are linear at each side, continuous and with a continuous flux
// are combinations of a constant, the distance along the boundary, and the potential of
// a unit flux across it. Being f_i the exact fluxes of the last two that belong to each
// corner, and d_i their values there, the matrix is
//
//     f (d^T f)^-1 f^T + s s^T
//
// where s is orthogonal to the constant and to d. Applied to d it gives exactly f, and
// it is positive if d^T f is symmetric and positive. The flux through an edge of the
// square can be divided between its two corners in any way, as long as the square at the
// other side does the same. upper_share is the only division that makes d^T f symmetric
// with a boundary in any direction. In a single medium this is the regular discretization.
//
// Returns false if the matrix would not be positive, that can only happen where the
// boundary is not almost straight inside of the square.
static bool computeKinkedSquare(double stiffness[4][4], const SegmentStiffness* bottom, const SegmentStiffness* top, const SegmentStiffness* left, const SegmentStiffness* right) {
    Vector2 normal = {right->mean - left->mean, top->mean - bottom->mean};
    const double norm = hypot(normal.x, normal.y);
    if (norm > 1e-9 * (bottom->mean + top->mean)) normal = {normal.x / norm, normal.y / norm};
    else normal = {1.0, 0.0};
    const Vector2 tangent = {-normal.y, normal.x};

    double values[2][4], fluxes[2][4]; // d and f: along the boundary, and across it
    {
        // The differences along the four edges must add up to zero. With a curved
        // boundary they don't exactly, and the error is divided between them.
        double differences[4] = {normal.x * bottom->inverse_mean, normal.x * top->inverse_mean, normal.y * left->inverse_mean, normal.y * right->inverse_mean};
        const double error = 0.25 * (differences[0] + differences[3] - differences[1] - differences[2]);
        const double across[4] = {0.0, differences[0] - error, differences[2] + error, differences[0] + differences[3] - 2.0 * error};
        for (int i = 0; i < 4; i++) {
            const double x = i % 2 ? 0.5 : -0.5, y = i / 2 ? 0.5 : -0.5;
            values[0][i] = tangent.x * x + tangent.y * y;
            values[1][i] = across[i] - 0.25 * (across[1] + across[2] + across[3]);
            fluxes[1][i] = normal.x * x + normal.y * y;
        }
        fluxes[0][0] = -tangent.y * (bottom->mean - bottom->upper_share) - tangent.x * (left->mean - left->upper_share);
        fluxes[0][1] = -tangent.y * bottom->upper_share + tangent.x * (right->mean - right->upper_share);
        fluxes[0][2] = tangent.y * (top->mean - top->upper_share) - tangent.x * left->upper_share;
        fluxes[0][3] = tangent.y * top->upper_share + tangent.x * right->upper_share;
    }

    double products[2][2] = {};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            for (int k = 0; k < 4; k++) products[i][j] += values[i][k] * fluxes[j][k];
        }
    }
    const double mixed = 0.5 * (products[0][1] + products[1][0]);
    const double determinant = products[0][0] * products[1][1] - mixed * mixed;
    const double mean = 0.25 * (bottom->mean + top->mean + left->mean + right->mean);
    const double inverse_mean = 0.25 * (bottom->inverse_mean + top->inverse_mean + left->inverse_mean + right->inverse_mean);
    if (!(products[0][0] > 0.0 && determinant > 1e-3 * mean * inverse_mean)) return false;

    double orthogonal[4], square_sum = 0.0;
    for (int i = 0; i < 4; i++) {
        // Cross product of the constant and the values, in four dimensions
        const int a = (i + 1) % 4, b = (i + 2) % 4, c = (i + 3) % 4;
        const double *p = values[0], *q = values[1];
        orthogonal[i] = (i % 2 ? -1.0 : 1.0) * (p[a] * q[b] - p[b] * q[a] + p[b] * q[c] - p[c] * q[b] + p[c] * q[a] - p[a] * q[c]);
        square_sum += orthogonal[i] * orthogonal[i];
    }
    if (!(square_sum > 1e-6 * inverse_mean * inverse_mean)) return false;
    const double orthogonal_factor = 2.0 / (inverse_mean * square_sum);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            const double along = fluxes[0][i] * fluxes[0][j], across = fluxes[1][i] * fluxes[1][j];
            const double both = fluxes[0][i] * fluxes[1][j] + fluxes[1][i] * fluxes[0][j];
            stiffness[i][j] = (products[1][1] * along + products[0][0] * across - mixed * both) / determinant + orthogonal_factor * orthogonal[i] * orthogonal[j];
        }
    }
    return true;
}

// Fluxes through the faces and the boundary of a cell, in units where the
// distance between cells is 1. All of them are exact for linear functions.
static void computeCellFluxes(CellFluxes* fluxes, const Scene* scene, const CutCells* cells, const uint8_t* states,
                              const int* main_conditions, int column, int row) {
    const int n = cells->cells_per_side;
    const int stride = cells->stride;
    const int cell = (row + 1) * stride + column + 1;
    const int neighbor_offsets[4] = {-1, 1, -stride, stride};
    const double apertures[4] = {cells->aperture[0][cell], cells->aperture[0][cell + 1],
                                 cells->aperture[1][cell], cells->aperture[1][cell + stride]};
    const bool is_domain_edge[4] = {column == 0, column == n - 1, row == 0, row == n - 1};
    *fluxes = {};

    // Boundary conditions discretized at some distance of the center of the cell
    struct BoundaryPiece {
        int boundary_condition;
        double length, distance;
    };
    BoundaryPiece pieces[8];
    int piece_count = 0;
    const double density = cells->mass[cell] / cells->volume[cell];
    const double stiffness = cells->stiffness ? cells->stiffness[cell] / cells->volume[cell] : 1.0;

    // Squares between the center of this cell and its neighbors, in the order of the
    // corners. The boundary of a lens is only treated exactly far from the walls, the
    // few cells where both meet have a bigger error.
    bool is_kinked[4] = {};
    for (int corner = 0; corner < 4 && cells->stiffness; corner++) {
        int columns[2] = {column - 1 + corner % 2, column + corner % 2}, rows[2] = {row - 1 + corner / 2, row + corner / 2};
        bool is_inside = true;
        for (int i = 0; i < 2; i++) {
            const bool is_out[2] = {columns[i] < 0 || columns[i] >= n, rows[i] < 0 || rows[i] >= n};
            is_inside = is_inside && !(is_out[0] && scene->boundary_conditions[scene->edge_conditions[EDGE_LEFT]].type != BOUNDARY_PERIODIC)
                && !(is_out[1] && scene->boundary_conditions[scene->edge_conditions[EDGE_BOTTOM]].type != BOUNDARY_PERIODIC);
            columns[i] = (columns[i] + n) % n;
            rows[i] = (rows[i] + n) % n;
        }
        int square[4];
        for (int i = 0; i < 4 && is_inside; i++) {
            square[i] = (rows[i / 2] + 1) * stride + columns[i % 2] + 1;
            is_inside = states[square[i]] == CELL_FLUID && cells->volume[square[i]] > 1.0 - 1e-9;
        }
        if (!is_inside) continue;
        const SegmentStiffness* segments[4] = {&cells->segment_stiffness[0][square[1]], &cells->segment_stiffness[0][square[3]],
                                               &cells->segment_stiffness[1][square[2]], &cells->segment_stiffness[1][square[3]]};
        bool is_uniform = true;
        for (const SegmentStiffness* segment : segments) {
            is_uniform = is_uniform && fabs(segment->mean * segment->inverse_mean - 1.0) < 1e-9 && fabs(segment->mean / segments[0]->mean - 1.0) < 1e-9;
        }
        double square_stiffness[4][4];
        if (is_uniform || !computeKinkedSquare(square_stiffness, segments[0], segments[1], segments[2], segments[3])) continue;
        is_kinked[corner] = true;
        const int own = 3 - corner;
        fluxes->neighbors[corner % 2] -= square_stiffness[own][own ^ 1];
        fluxes->neighbors[2 + corner / 2] -= square_stiffness[own][own ^ 2];
        fluxes->corners[corner] = -square_stiffness[own][own ^ 3];
    }

    for (int side = 0; side < 4; side++) {
        double aperture = apertures[side];
        if (aperture <= 0.0) continue;
        int edge_condition = scene->edge_conditions[side];
        bool is_periodic = scene->boundary_conditions[edge_condition].type == BOUNDARY_PERIODIC;
        if (is_domain_edge[side] && scene->boundary_conditions[edge_condition].type == BOUNDARY_ABSORBING) {
            fluxes->neighbors[side] += aperture * stiffness;
            continue;
        }
        if (is_domain_edge[side] && !is_periodic) {
            pieces[piece_count++] = {edge_condition, aperture, 0.5};
            continue;
        }
        int neighbor = cell + neighbor_offsets[side];
        if (is_domain_edge[side]) neighbor -= neighbor_offsets[side] * n;
        if (states[neighbor] == CELL_FLUID) {
            double flux = aperture;
            if (cells->stiffness) {
                // Half of the face is in each square. This is exact if the lens is parallel to it
                const int first_corner = side < 2 ? side : 2 * (side - 2), second_corner = side < 2 ? side + 2 : first_corner + 1;
                const SegmentStiffness* segment = &cells->segment_stiffness[side / 2][side % 2 ? neighbor : cell];
                const double neighbor_stiffness = cells->stiffness[neighbor] / cells->volume[neighbor];
                flux *= segment->inverse_mean > 0.0 ? 1.0 / segment->inverse_mean : 0.5 * (stiffness + neighbor_stiffness);
                flux *= 0.5 * (!is_kinked[first_corner] + !is_kinked[second_corner]);
            }
            fluxes->neighbors[side] += flux;
            continue;
        }

        // The center of the neighbor is behind a Dirichlet boundary, so the flux
        // goes from the point where the boundary cuts the line between centers.
        const CenterCrossing* crossing = &cells->crossing[side / 2][side % 2 ? neighbor : cell];
        bool is_upper = side % 2 == 1;
        double distance = 0.5;
        int condition = -1;
        if (crossing->first >= 0.0f) {
            distance = is_upper ? crossing->first : 1.0 - crossing->last;
            condition = is_upper ? crossing->first_condition : crossing->last_condition;
        }
        if (condition < 0 || scene->boundary_conditions[condition].type != BOUNDARY_DIRICHLET) condition = main_conditions[neighbor];
        pieces[piece_count++] = {condition, aperture, distance};
    }

    for (int i = 0; i < 4; i++) {
        fluxes->diagonal += fluxes->neighbors[i] + fluxes->corners[i];
        fluxes->negative_sum += fmax(-fluxes->neighbors[i], 0.0) + fmax(-fluxes->corners[i], 0.0);
    }

    // Boundary inside of the cell. The apertures give its exact normal vector,
    // the difference with the sampled one is given to the longest fragment.
    Vector2 total_normal = {apertures[0] - apertures[1], apertures[2] - apertures[3]};
    if (hypot(total_normal.x, total_normal.y) > 1e-9) {
        const int max_fragments = 4;
        BoundaryFragment fragments[max_fragments];
        int fragment_count = 0;
        int longest = 0;
        for (int i = cells->first_fragment[cell]; i >= 0 && fragment_count < max_fragments; i = cells->fragments[i].next) {
            fragments[fragment_count] = cells->fragments[i];
            const Vector2* normal = &fragments[fragment_count].normal;
            const Vector2* longest_normal = &fragments[longest].normal;
            if (hypot(normal->x, normal->y) > hypot(longest_normal->x, longest_normal->y)) longest = fragment_count;
            fragment_count++;
        }
        Vector2 sampled_normal = {};
        for (int i = 0; i < fragment_count; i++) {
            sampled_normal.x += fragments[i].normal.x;
            sampled_normal.y += fragments[i].normal.y;
        }
        if (fragment_count == 0) {
            // The boundary matches the faces, or only cuts a corner so small
            // that no sample found it
            fragments[0] = {};
            fragments[0].boundary_condition = main_conditions[cell];
            if (fabs(total_normal.x) > 1e-9) fragments[0].position_sum.x = copysign(0.5, total_normal.x);
            if (fabs(total_normal.y) > 1e-9) fragments[0].position_sum.y = copysign(0.5, total_normal.y);
            fragments[0].weight_sum = 1.0;
            fragment_count = 1;
        }
        fragments[longest].normal.x += total_normal.x - sampled_normal.x;
        fragments[longest].normal.y += total_normal.y - sampled_normal.y;

        for (int i = 0; i < fragment_count; i++) {
            const BoundaryFragment* fragment = &fragments[i];
            double length = hypot(fragment->normal.x, fragment->normal.y);
            if (length < 1e-9 || fragment->boundary_condition < 0) continue;
            double distance = (fragment->normal.x * fragment->position_sum.x + fragment->normal.y * fragment->position_sum.y)
                / (length * fragment->weight_sum);
            pieces[piece_count++] = {fragment->boundary_condition, length, distance};
        }
    }

    for (int i = 0; i < piece_count; i++) {
        const BoundaryPiece* piece = &pieces[i];
        const BoundaryCondition* condition = &scene->boundary_conditions[piece->boundary_condition];
        double coefficient = 0.0;
        if (condition->type == BOUNDARY_DIRICHLET) {
            // Very small distances only pin the cell to the value of the boundary
            double distance = piece->distance > 1e-3 ? piece->distance : 1e-3;
            coefficient = stiffness * piece->length / distance;
            fluxes->diagonal += coefficient;
            fluxes->is_fixed = true;
        } else if (condition->type == BOUNDARY_NEUMANN) {
            coefficient = stiffness * piece->length * 2.0 / n; // the value is a slope, measured in the units of the domain
        } else if (condition->type == BOUNDARY_ABSORBING) {
            // The flux is proportional to the velocity in the boundary, which is
            // v - distance / c * u_tt. The second term acts as a negative mass.
            fluxes->absorption += piece->length * sqrt(stiffness * density);
            fluxes->absorbed_mass += piece->length * piece->distance * density;
        }
        bool is_homogeneous = condition->offset == 0.0 && condition->amplitude == 0.0;
        if (coefficient != 0.0 && !is_homogeneous) {
            fluxes->sources[fluxes->source_count++] = {piece->boundary_condition, coefficient};
        }
    }
}

struct PulseCopy {
    Vector2 center;
    int pulse;
};

struct PrepareTask {
    Simulation* simulation;
    MemoryArena* arena; // of the simulation, only used by thread 0
    const Scene* scene;
    const CutCells* cells;

    uint8_t* states;
    int* main_conditions;
    uint8_t* is_irregular;
    uint8_t* media; // index of the density of regular cells
    double densities[MAX_SHAPES + 1]; // different ones, divided by the stiffness, first the one outside of the lenses
    int density_count;
    double min_density;
    double *mass, *spare_mass; // only in cells with fluid
    uint8_t* row_lacks_mass;
    int* row_first_source;
    PulseCopy* near_pulses; // pulse_copy_count for each thread
    int pulse_copy_count;

    // Rows still to do in each part, see threadPoolNextItems
    int next_cleared, next_classified, next_weighed, next_counted, next_written;
    double max_stiffness[MAX_THREADS], max_damping[MAX_THREADS];
};

// Computes the equations of all the cells from their geometry. Every part needs
// the previous one complete, and all of them go by rows.
static void prepareTask(ThreadPool* pool, int thread_index, int, void* data) {
    PrepareTask* task = (PrepareTask*)data;
    Simulation* simulation = task->simulation;
    const Scene* scene = task->scene;
    const CutCells* cells = task->cells;
    uint8_t* states = task->states;
    uint8_t* is_irregular = task->is_irregular;
    int* main_conditions = task->main_conditions;
    const int n = simulation->cells_per_side;
    const int stride = cells->stride; // of the domain. The indices of the results have the layers too
    const int rows_per_group = 8;
    int first_row, last_row;

    while (threadPoolNextItems(&task->next_cleared, simulation->rows + 2, rows_per_group, &first_row, &last_row)) {
        const size_t grid_first = (size_t)first_row * simulation->stride, grid_count = (size_t)(last_row - first_row) * simulation->stride;
        SimulationFields* all_fields[] = {&simulation->fields, &simulation->next_fields};
        for (SimulationFields* fields : all_fields) {
            memset(fields->displacement + grid_first, 0, grid_count * sizeof(Real));
            memset(fields->velocity + grid_first, 0, grid_count * sizeof(Real));
        }
        memset(simulation->mass + grid_first, 0, grid_count * sizeof(double));
        memset(simulation->has_fluid + grid_first, 0, grid_count);
        memset(simulation->center_is_solid + grid_first, 1, grid_count);
        // The grid has the same rows as the domain, or more
        if (first_row >= stride) continue;
        const size_t first = (size_t)first_row * stride, count = (size_t)((last_row < stride ? last_row : stride) - first_row) * stride;
        memset(states + first, 0, count);
        memset(is_irregular + first, 0, count);
        for (size_t i = first; i < first + count; i++) main_conditions[i] = -1;
    }
    threadPoolBarrier(pool);

    // Classify the cells
    while (threadPoolNextItems(&task->next_classified, n, rows_per_group, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            memcpy(simulation->center_is_solid + simulationCell(simulation, 0, row), cells->center_is_solid + (row + 1) * stride + 1, n);
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                // The condition of the longest fragment in the cell or, if it has
                // none, in its neighbors
                const int candidates[5] = {cell, cell - 1, cell + 1, cell - stride, cell + stride};
                double longest = -1.0;
                for (int i = 0; i < 5; i++) {
                    if (i == 1 && longest >= 0.0) break;
                    for (int j = cells->first_fragment[candidates[i]]; j >= 0; j = cells->fragments[j].next) {
                        const BoundaryFragment* fragment = &cells->fragments[j];
                        double length = hypot(fragment->normal.x, fragment->normal.y);
                        if (length <= longest) continue;
                        longest = length;
                        main_conditions[cell] = fragment->boundary_condition;
                    }
                }
                if (cells->volume[cell] == 0.0) continue;
                int condition = main_conditions[cell];
                bool is_eliminated = cells->center_is_solid[cell] && condition >= 0
                    && scene->boundary_conditions[condition].type == BOUNDARY_DIRICHLET;
                states[cell] = is_eliminated ? CELL_ELIMINATED : CELL_FLUID;
                simulation->has_fluid[simulationCell(simulation, column, row)] = !is_eliminated;
            }
        }
    }
    threadPoolBarrier(pool);

    // Mass. Cut cells can have little mass compared with their fluxes, which
    // would require a tiny time step. In that case they take some mass from their
    // neighbors. The total is conserved, so the error is of second order. Next to
    // a Dirichlet boundary mass has little effect and can simply be added.
    double* mass = task->mass;
    double* spare_mass = task->spare_mass;
    while (threadPoolNextItems(&task->next_weighed, n, rows_per_group, &first_row, &last_row)) {
        CellFluxes fluxes;
        for (int row = first_row; row < last_row; row++) {
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                if (states[cell] != CELL_FLUID) continue;
                computeCellFluxes(&fluxes, scene, cells, states, main_conditions, column, row);
                // The time step is already limited by the fastest medium
                double min_mass = fmax((fluxes.diagonal + fluxes.negative_sum) * task->min_density / MAX_STIFFNESS_RATIO, fluxes.absorption * sqrt(task->min_density) / MAX_ABSORPTION_RATIO);
                mass[cell] = cells->mass[cell] - fluxes.absorbed_mass;
                if (fluxes.is_fixed) mass[cell] = fmax(mass[cell], min_mass);
                spare_mass[cell] = mass[cell] - min_mass;
                if (spare_mass[cell] < 0.0) task->row_lacks_mass[row] = true;
                int medium = 0;
                const double stiffness = cells->stiffness ? cells->stiffness[cell] / cells->volume[cell] : 1.0;
                while (medium < task->density_count && fabs(mass[cell] / (stiffness * task->densities[medium]) - 1.0) >= 1e-9) medium++;
                task->media[cell] = (uint8_t)medium;
                bool is_regular = medium < task->density_count && fluxes.absorption == 0.0 && !fluxes.is_fixed && fluxes.source_count == 0;
                for (double neighbor : fluxes.neighbors) is_regular = is_regular && fabs(neighbor / stiffness - 1.0) < 1e-9;
                for (double corner : fluxes.corners) is_regular = is_regular && corner == 0.0;
                is_irregular[cell] = !is_regular;
            }
        }
    }
    threadPoolBarrier(pool);
    // What a cell takes depends on what the previous ones took, so the order must
    // be always the same. There are few of them.
    if (thread_index == 0) {
        CellFluxes fluxes;
        for (int row = 0; row < n; row++) {
            if (!task->row_lacks_mass[row]) continue;
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                if (states[cell] != CELL_FLUID || spare_mass[cell] >= 0.0) continue;
                computeCellFluxes(&fluxes, scene, cells, states, main_conditions, column, row);
                int neighbors[4] = {column > 0 ? cell - 1 : cell - 1 + n, column < n - 1 ? cell + 1 : cell + 1 - n,
                                    row > 0 ? cell - stride : cell + (n - 1) * stride, row < n - 1 ? cell + stride : cell - (n - 1) * stride};
                const bool is_domain_edge[4] = {column == 0, column == n - 1, row == 0, row == n - 1};
                double available = 0.0;
                for (int i = 0; i < 4; i++) {
                    // The cells of the layers have their own mass
                    if (is_domain_edge[i] && scene->boundary_conditions[scene->edge_conditions[i]].type == BOUNDARY_ABSORBING) fluxes.neighbors[i] = 0.0;
                    if (fluxes.neighbors[i] > 0.0 && spare_mass[neighbors[i]] > 0.0) available += fluxes.neighbors[i] * spare_mass[neighbors[i]];
                }
                double missing = -spare_mass[cell];
                double fraction = available > missing ? missing / available : 1.0;
                for (int i = 0; i < 4; i++) {
                    if (fluxes.neighbors[i] <= 0.0 || spare_mass[neighbors[i]] <= 0.0) continue;
                    double given = fraction * fluxes.neighbors[i] * spare_mass[neighbors[i]];
                    mass[neighbors[i]] -= given;
                    spare_mass[neighbors[i]] -= given;
                    is_irregular[neighbors[i]] = true;
                }
                mass[cell] += missing;
                spare_mass[cell] = 0.0;
            }
        }
    }
    threadPoolBarrier(pool);

    // Count what each row has, to know where to write it. Counts are stored in the
    // next row, so that adding them gives where each row starts.
    while (threadPoolNextItems(&task->next_counted, n, rows_per_group, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            int run_count = 0, irregular_count = 0, source_count = 0, fluid_run_count = (simulation->first_column > 0) + (simulation->columns > simulation->first_column + n);
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                if (states[cell] != CELL_FLUID) continue;
                fluid_run_count += states[cell - 1] != CELL_FLUID;
                if (!is_irregular[cell]) {
                    run_count += states[cell - 1] != CELL_FLUID || is_irregular[cell - 1] || task->media[cell - 1] != task->media[cell];
                    continue;
                }
                CellFluxes fluxes;
                computeCellFluxes(&fluxes, scene, cells, states, main_conditions, column, row);
                irregular_count++;
                source_count += fluxes.source_count;
            }
            // Row 0 of the domain is this one of the arrays. The last one is only a total
            const int grid_row = row + simulation->first_row + 1;
            simulation->row_first_run[grid_row + 1] = run_count;
            simulation->row_first_irregular[grid_row + 1] = irregular_count;
            simulation->row_first_fluid_run[grid_row + 1] = fluid_run_count;
            task->row_first_source[grid_row + 1] = source_count;
        }
    }
    threadPoolBarrier(pool);
    if (thread_index == 0) {
        const int rows = simulation->rows, first_top_row = simulation->first_row + n + 1;
        for (int row = 1; row <= rows; row++) {
            if (row <= simulation->first_row || row >= first_top_row) simulation->row_first_fluid_run[row + 1] = 1;
        }
        int* all_first[] = {simulation->row_first_run, simulation->row_first_irregular, simulation->row_first_fluid_run, task->row_first_source};
        for (int* row_first : all_first) {
            for (int row = 2; row <= rows + 1; row++) row_first[row] += row_first[row - 1];
        }
        simulation->regular_run_count = simulation->row_first_run[rows + 1];
        simulation->irregular_cell_count = simulation->row_first_irregular[rows + 1];
        simulation->fluid_run_count = simulation->row_first_fluid_run[rows + 1];
        simulation->source_count = task->row_first_source[rows + 1];
        simulation->regular_runs = memoryArenaPushArray<RegularRun>(task->arena, simulation->regular_run_count);
        simulation->irregular_cells = memoryArenaPushArray<IrregularCell>(task->arena, simulation->irregular_cell_count);
        simulation->sources = memoryArenaPushArray<BoundarySource>(task->arena, simulation->source_count);
        simulation->fluid_runs = memoryArenaPushArray<CellRun>(task->arena, simulation->fluid_run_count);
        for (int row = 1; row <= rows; row++) {
            if (row <= simulation->first_row || row >= first_top_row) simulation->fluid_runs[simulation->row_first_fluid_run[row]] = {row * simulation->stride + 1, simulation->columns};
        }
        const double inverse_cell_size = 1.0 / simulation->cell_size;
        simulation->regular_coefficient = scene->wave_speed * scene->wave_speed * inverse_cell_size * inverse_cell_size;
    }
    threadPoolBarrier(pool);

    // Final equations and initial state
    const double inverse_cell_size = 1.0 / simulation->cell_size;
    const double stiffness_factor = scene->wave_speed * scene->wave_speed * inverse_cell_size * inverse_cell_size;
    double max_stiffness = 0.0, max_damping = 0.0;
    PulseCopy* near_pulses = task->near_pulses + (size_t)thread_index * task->pulse_copy_count;
    while (threadPoolNextItems(&task->next_written, n, rows_per_group, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            // Where to write the next one of each
            const int grid_row = row + simulation->first_row + 1, right_layer_columns = simulation->columns - simulation->first_column - n;
            RegularRun* regular_run = simulation->regular_runs + simulation->row_first_run[grid_row] - 1;
            CellRun* fluid_run = simulation->fluid_runs + simulation->row_first_fluid_run[grid_row] - 1;
            IrregularCell* irregular = simulation->irregular_cells + simulation->row_first_irregular[grid_row];
            int source_index = task->row_first_source[grid_row];
            if (simulation->first_column > 0) *++fluid_run = {grid_row * simulation->stride + 1, simulation->first_column};
            // The copies of the pulses that reach this row
            const double y = -1.0 + (row + 0.5) * simulation->cell_size, max_distance = 10.5; // in radii. The exponential is 0 there, with float
            int near_count = 0;
            for (int i = 0; i < scene->pulse_count; i++) {
                const Pulse* pulse = &scene->pulses[i];
                for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater) && pulse->angular_frequency == 0.0; copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&pulse->repeater, copy, &offset) || fabs(y - (pulse->center.y + offset.y)) > max_distance * pulse->radius) continue;
                    near_pulses[near_count++] = {{pulse->center.x + offset.x, pulse->center.y + offset.y}, i};
                }
            }
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                if (states[cell] != CELL_FLUID) continue;
                const int grid_cell = simulationCell(simulation, column, row);
                simulation->mass[grid_cell] = task->mass[cell];
                if (states[cell - 1] != CELL_FLUID) *++fluid_run = {grid_cell, 0};
                fluid_run->cell_count++;

                const double x = -1.0 + (column + 0.5) * simulation->cell_size;
                for (int i = 0; i < near_count; i++) {
                    const Pulse* pulse = &scene->pulses[near_pulses[i].pulse];
                    const double dx = x - near_pulses[i].center.x, dy = y - near_pulses[i].center.y;
                    if (fabs(dx) > max_distance * pulse->radius) continue;
                    simulation->fields.displacement[grid_cell] += pulse->height * exp(-(dx * dx + dy * dy) / (pulse->radius * pulse->radius));
                }

                if (!is_irregular[cell]) {
                    bool continues_run = states[cell - 1] == CELL_FLUID && !is_irregular[cell - 1] && task->media[cell - 1] == task->media[cell];
                    if (!continues_run) *++regular_run = {grid_cell, 0, (Real)(simulation->regular_coefficient / task->densities[task->media[cell]])};
                    regular_run->cell_count++;
                    continue;
                }

                CellFluxes fluxes;
                computeCellFluxes(&fluxes, scene, cells, states, main_conditions, column, row);
                double mass = task->mass[cell];
                double factor = stiffness_factor / mass;
                double diagonal = fluxes.diagonal * factor;
                double damping = scene->damping + fluxes.absorption * scene->wave_speed * inverse_cell_size / mass;
                double row_sum = diagonal;
                irregular->cell = grid_cell;
                irregular->first_source = source_index;
                irregular->source_count = fluxes.source_count;
                irregular->diagonal = diagonal;
                irregular->damping = damping;
                for (int i = 0; i < 4; i++) {
                    irregular->neighbor_coefficients[i] = fluxes.neighbors[i] * factor;
                    irregular->corner_coefficients[i] = fluxes.corners[i] * factor;
                    row_sum += (fabs(fluxes.neighbors[i]) + fabs(fluxes.corners[i])) * factor;
                }
                for (int i = 0; i < fluxes.source_count; i++) {
                    simulation->sources[source_index++] = {fluxes.sources[i].boundary_condition, fluxes.sources[i].coefficient * factor};
                }
                irregular++;
                max_stiffness = fmax(max_stiffness, row_sum);
                max_damping = fmax(max_damping, damping);
            }
            if (right_layer_columns > 0) *++fluid_run = {simulationCell(simulation, n, row), right_layer_columns};
        }
    }
    task->max_stiffness[thread_index] = max_stiffness;
    task->max_damping[thread_index] = max_damping;
}

// In the arrays of the fluxes of the layers, where a row of the grid starts. In the rows of the domain
// there are only the left and right layers, together. Column i of the right one is at i + rightLayerShift.
static inline size_t layerRowOffset(const Simulation* simulation, int row) {
    const int n = simulation->cells_per_side, first_row = simulation->first_row;
    const int rows_in_domain = row <= first_row ? 0 : row > first_row + n ? n : row - first_row - 1;
    return (size_t)(row - 1 - rows_in_domain) * simulation->stride + (size_t)rows_in_domain * PACKED_LAYER_COLUMNS;
}

static inline int rightLayerShift(const Simulation* simulation) {
    return LAYER_CELLS + 1 - (simulation->first_column + simulation->cells_per_side);
}

bool simulationInitialize(Simulation* simulation, MemoryArena* arena, MemoryArena* scratch, ThreadPool* pool, int thread_count,
                          const Scene* scene, int cells_per_side, int max_thread_count, char* error, size_t error_size) {
    if (cells_per_side < MIN_CELLS_PER_SIDE) fatalError("the simulation needs at least %d cells per side", MIN_CELLS_PER_SIDE);
    if (!sceneValidate(scene, error, error_size)) return false;
    const size_t scratch_start = scratch->used;
    const int n = cells_per_side;
    const int stride = n + 2; // of the domain
    const size_t domain_cell_count = (size_t)stride * stride;

    *simulation = {};
    simulation->cells_per_side = n;
    int layer_cells[4];
    for (int side = 0; side < 4; side++) {
        layer_cells[side] = scene->boundary_conditions[scene->edge_conditions[side]].type == BOUNDARY_ABSORBING ? LAYER_CELLS : 0;
        simulation->has_layers = simulation->has_layers || layer_cells[side] > 0;
    }
    simulation->first_column = layer_cells[EDGE_LEFT];
    simulation->first_row = layer_cells[EDGE_BOTTOM];
    simulation->columns = n + layer_cells[EDGE_LEFT] + layer_cells[EDGE_RIGHT];
    simulation->rows = n + layer_cells[EDGE_BOTTOM] + layer_cells[EDGE_TOP];
    simulation->stride = simulation->columns + 2;
    const size_t cell_count = (size_t)simulation->stride * (simulation->rows + 2);
    simulation->cell_size = 2.0 / n;
    simulation->columns_per_block = 8192 / sizeof(Real); // measured
    simulation->uses_avx2 = __builtin_cpu_supports("avx2");
    {
        // Measured: both are faster when the start and the result of a pass are
        // somewhat bigger than the cache
        size_t cache_size = lastLevelCacheSize();
        if (cache_size == 0) cache_size = 8 * 1024 * 1024;
        simulation->steps_per_pass = n >= (int)sqrt(1.1 * cache_size / (4 * sizeof(Real))) ? 2 : 1;
        simulation->min_streaming_cells = (int)sqrt(1.25 * cache_size / (4 * sizeof(Real)));
    }
    simulation->damping = scene->damping;
    simulation->boundary_condition_count = scene->boundary_condition_count;
    memcpy(simulation->boundary_conditions, scene->boundary_conditions, sizeof(scene->boundary_conditions));

    for (int axis = 0; axis < 2; axis++) {
        simulation->is_periodic[axis] = scene->boundary_conditions[scene->edge_conditions[2 * axis]].type == BOUNDARY_PERIODIC;
    }

    // The big arrays are filled by the threads in prepareTask
    SimulationFields* all_fields[] = {&simulation->fields, &simulation->next_fields};
    for (SimulationFields* fields : all_fields) {
        fields->displacement = memoryArenaPushArrayUncleared<Real>(arena, cell_count);
        fields->velocity = memoryArenaPushArrayUncleared<Real>(arena, cell_count);
    }
    simulation->max_thread_count = max_thread_count;
    simulation->row_buffer_stride = (size_t)(simulation->stride + 15) & ~(size_t)15; // whole cache lines
    simulation->thread_rows = (Real*)memoryArenaPush(arena, BUFFERED_STAGES * 2 * START_RING_ROWS * simulation->row_buffer_stride * max_thread_count * sizeof(Real), 64);
    simulation->result_rows = (Real*)memoryArenaPush(arena, 2 * simulation->row_buffer_stride * max_thread_count * sizeof(Real), 64);
    simulation->block_edges = (Real*)memoryArenaPush(arena, (size_t)(simulation->rows + 2 + 2 * MAX_STAGES * max_thread_count) * BLOCK_EDGE_STRIDE * sizeof(Real), 64);
    simulation->has_fluid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    simulation->center_is_solid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    simulation->mass = memoryArenaPushArrayUncleared<double>(arena, cell_count);
    if (simulation->has_layers) {
        const size_t flux_count = layerRowOffset(simulation, simulation->rows + 1);
        for (SimulationFields* fields : all_fields) {
            for (Real*& fluxes : fields->layer_fluxes) fluxes = memoryArenaPushArray<Real>(arena, flux_count);
        }
        simulation->layer_rows = (Real*)memoryArenaPushUncleared(arena, BUFFERED_STAGES * LAYER_FIELDS * START_RING_ROWS * simulation->row_buffer_stride * max_thread_count * sizeof(Real), 64);
    }
    CutCells* cells = memoryArenaPushArray<CutCells>(scratch, 1);
    if (!cutCellsCompute(cells, scratch, pool, thread_count, scene, n)) {
        snprintf(error, error_size, "the shapes are too complex");
        scratch->used = scratch_start;
        return false;
    }
    simulation->has_slope_jumps = cells->stiffness != nullptr;
    double max_absorption = 0.0;
    {
        // The absorption can't change along an edge, so it follows the fastest medium there
        double edge_absorptions[4] = {};
        for (int side = 0; side < 4; side++) {
            double max_speed = 0.0; // relative to the one of the scene
            for (int i = 0; i < n && layer_cells[side] > 0; i++) {
                const int column = side < 2 ? (side == EDGE_LEFT ? 0 : n - 1) : i, row = side < 2 ? i : (side == EDGE_BOTTOM ? 0 : n - 1);
                const int cell = (row + 1) * stride + column + 1;
                if (cells->volume[cell] > 0.0) max_speed = fmax(max_speed, sqrt((cells->stiffness ? cells->stiffness[cell] : cells->volume[cell]) / cells->mass[cell]));
            }
            edge_absorptions[side] = MAX_LAYER_ABSORPTION * max_speed * scene->wave_speed / simulation->cell_size;
            max_absorption = fmax(max_absorption, edge_absorptions[side]);
        }
        Real** const absorptions[2][2] = {{&simulation->column_absorptions, &simulation->column_face_absorptions}, {&simulation->row_absorptions, &simulation->row_face_absorptions}};
        for (int axis = 0; axis < 2; axis++) {
            const int count = axis == 0 ? simulation->columns : simulation->rows, low_layer = layer_cells[2 * axis], first_high = low_layer + n;
            for (int i = 0; i < 2; i++) {
                Real* values = *absorptions[axis][i] = memoryArenaPushArray<Real>(arena, count + 2);
                for (int position = 1; position <= count; position++) {
                    // Distance to the edge of the domain of the center, or of the face before it
                    const double place = position - (i == 0 ? 0.5 : 1.0), depth = fmax(fmax(low_layer - place, place - first_high), 0.0) / LAYER_CELLS;
                    values[position] = (Real)(edge_absorptions[2 * axis + (place > low_layer)] * depth * sqrt(depth));
                }
            }
        }
    }
    // Clean the geometry
    {
        for (int axis = 0; axis < 2; axis++) {
            if (!simulation->is_periodic[axis]) continue;
            int step = axis == 0 ? 1 : stride, line_step = axis == 0 ? stride : 1;
            for (int line = 1; line <= n; line++) {
                double* low = &cells->aperture[axis][line * line_step + step];
                double* high = &cells->aperture[axis][line * line_step + (n + 1) * step];
                *low = *high = fmin(*low, *high);
            }
        }
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                if (cells->volume[cell] >= MIN_CELL_VOLUME) continue;
                cells->volume[cell] = cells->mass[cell] = 0.0;
                cells->aperture[0][cell] = cells->aperture[0][cell + 1] = 0.0;
                cells->aperture[1][cell] = cells->aperture[1][cell + stride] = 0.0;
                if (simulation->is_periodic[0] && column == 0) cells->aperture[0][cell + n] = 0.0;
                if (simulation->is_periodic[0] && column == n - 1) cells->aperture[0][cell + 1 - n] = 0.0;
                if (simulation->is_periodic[1] && row == 0) cells->aperture[1][cell + n * stride] = 0.0;
                if (simulation->is_periodic[1] && row == n - 1) cells->aperture[1][cell + (1 - n) * stride] = 0.0;
            }
        }
    }

    PrepareTask* task = memoryArenaPushArray<PrepareTask>(scratch, 1);
    task->simulation = simulation;
    task->arena = arena;
    task->scene = scene;
    task->cells = cells;
    task->states = memoryArenaPushArrayUncleared<uint8_t>(scratch, domain_cell_count);
    task->main_conditions = memoryArenaPushArrayUncleared<int>(scratch, domain_cell_count);
    task->is_irregular = memoryArenaPushArrayUncleared<uint8_t>(scratch, domain_cell_count);
    task->mass = memoryArenaPushArrayUncleared<double>(scratch, domain_cell_count);
    task->spare_mass = memoryArenaPushArrayUncleared<double>(scratch, domain_cell_count);
    task->media = memoryArenaPushArrayUncleared<uint8_t>(scratch, domain_cell_count);
    task->densities[task->density_count++] = task->min_density = 1.0;
    for (int i = 0; i < scene->shape_count; i++) {
        if (scene->shapes[i].type != SHAPE_LENS) continue;
        const double density = sceneLensDensity(scene, i);
        bool is_new = true;
        for (int j = 0; j < task->density_count; j++) is_new = is_new && density != task->densities[j];
        if (is_new) task->densities[task->density_count++] = density;
        task->min_density = fmin(task->min_density, density);
    }
    task->row_lacks_mass = memoryArenaPushArray<uint8_t>(scratch, n + 2);
    task->row_first_source = memoryArenaPushArray<int>(scratch, simulation->rows + 2);
    for (int i = 0; i < scene->pulse_count; i++) task->pulse_copy_count += repeaterPlaceCount(&scene->pulses[i].repeater);
    task->near_pulses = memoryArenaPushArray<PulseCopy>(scratch, (size_t)thread_count * task->pulse_copy_count);
    simulation->row_first_fluid_run = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    simulation->row_first_run = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    simulation->row_first_irregular = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    threadPoolRun(pool, thread_count, prepareTask, task);
    double max_layer_stiffness = 0.0;
    // The last cells of the domain, repeated in the layers
    if (simulation->has_layers) {
        const double stiffness_factor = simulation->regular_coefficient;
        double corner_masses[4] = {}; // lower left, lower right, upper left, upper right. Zero if they are solid
        for (int side = 0; side < 4; side++) {
            if (layer_cells[side] == 0) continue;
            AbsorbingLayer* layer = &simulation->layers[side];
            const int along_axis = side < 2 ? 1 : 0, count = along_axis == 0 ? simulation->columns : simulation->rows;
            const int first_position = 1 + layer_cells[2 * along_axis], sides_along[2] = {2 * along_axis, 2 * along_axis + 1};
            Real** const arrays[] = {&layer->along, &layer->across, &layer->walls, &layer->factors, &layer->dampings};
            for (Real** array : arrays) *array = memoryArenaPushArray<Real>(arena, count + 2);
            layer->sources = memoryArenaPushArray<LayerSource>(arena, 16 * (size_t)n);
            for (int i = 0; i < n; i++) {
                const int column = side < 2 ? (side == EDGE_LEFT ? 0 : n - 1) : i, row = side < 2 ? i : (side == EDGE_BOTTOM ? 0 : n - 1);
                const int cell = (row + 1) * stride + column + 1, position = first_position + i;
                if (task->states[cell] != CELL_FLUID) continue;
                CellFluxes fluxes;
                computeCellFluxes(&fluxes, scene, cells, task->states, task->main_conditions, column, row);
                double walls = fluxes.diagonal;
                for (int j = 0; j < 4; j++) {
                    walls -= fluxes.neighbors[j] + fluxes.corners[j];
                    fluxes.neighbors[j] = fmax(fluxes.neighbors[j], 0.0);
                }
                const double across = fluxes.neighbors[side], along = fluxes.neighbors[sides_along[0]] + fluxes.neighbors[sides_along[1]];
                walls = fmax(walls, 0.0);
                const double min_mass = fmax(2.0 * (along + 2.0 * across + walls) * task->min_density / (2.0 * MAX_STIFFNESS_RATIO), fluxes.absorption * sqrt(task->min_density) / MAX_ABSORPTION_RATIO);
                const double mass = fmax(cells->mass[cell] - fluxes.absorbed_mass, min_mass);
                if (mass <= 0.0) continue;
                layer->along[position] = (Real)fluxes.neighbors[sides_along[0]];
                layer->along[position + 1] = (Real)fluxes.neighbors[sides_along[1]];
                layer->across[position] = (Real)across;
                layer->walls[position] = (Real)walls;
                layer->factors[position] = (Real)(stiffness_factor / mass);
                layer->dampings[position] = (Real)(scene->damping + fluxes.absorption * scene->wave_speed / (simulation->cell_size * mass));
                layer->max_stiffness = fmax(layer->max_stiffness, stiffness_factor / mass * (2.0 * (along + 2.0 * across) + walls));
                for (int j = 0; j < fluxes.source_count; j++) layer->sources[layer->source_count++] = {position, fluxes.sources[j].boundary_condition, fluxes.sources[j].coefficient};
                if (side >= 2 && (i == 0 || i == n - 1)) corner_masses[2 * (side - 2) + (i > 0)] = mass;
            }
            // The other end, if both are the same
            if (simulation->is_periodic[along_axis]) layer->along[1] = layer->along[count + 1] = fmax(layer->along[1], layer->along[count + 1]);
        }
        for (int corner = 0; corner < 4; corner++) {
            const int side_x = corner % 2, side_y = 2 + corner / 2; // EDGE_LEFT or EDGE_RIGHT, EDGE_BOTTOM or EDGE_TOP
            if (layer_cells[side_x] == 0 || layer_cells[side_y] == 0 || corner_masses[corner] == 0.0) continue;
            // Only the lower and upper layers have the corners. There the flux along them is the
            // one across the other layer
            AbsorbingLayer* layer = &simulation->layers[side_y];
            const int nearest = side_x == EDGE_LEFT ? LAYER_CELLS + 1 : simulation->first_column + n;
            const double along = layer->along[side_x == EDGE_LEFT ? nearest : nearest + 1], across = layer->across[nearest];
            const double mass = fmax(corner_masses[corner], 2.0 * (along + across) * task->min_density / MAX_STIFFNESS_RATIO);
            for (int i = 1; i <= LAYER_CELLS; i++) {
                const int position = side_x == EDGE_LEFT ? i : simulation->columns + 1 - i;
                layer->along[side_x == EDGE_LEFT ? position : position + 1] = i == 1 ? (Real)0 : (Real)along;
                layer->across[position] = (Real)across;
                layer->factors[position] = (Real)(stiffness_factor / mass);
                layer->dampings[position] = (Real)scene->damping;
            }
            layer->max_stiffness = fmax(layer->max_stiffness, 4.0 * stiffness_factor / mass * (along + across));
        }
        for (const AbsorbingLayer& layer : simulation->layers) max_layer_stiffness = fmax(max_layer_stiffness, layer.max_stiffness);

        // Which cells have fluid, and the pulses that reach them
        for (int row = 1; row <= simulation->rows; row++) {
            for (int column = 1; column <= simulation->columns; column++) {
                const bool is_below = row <= simulation->first_row, is_above = row > simulation->first_row + n;
                const bool is_left = column <= simulation->first_column, is_right = column > simulation->first_column + n;
                if (!is_below && !is_above && !is_left && !is_right) {
                    column = simulation->first_column + n;
                    continue;
                }
                const AbsorbingLayer* layer = &simulation->layers[is_below ? EDGE_BOTTOM : is_above ? EDGE_TOP : is_left ? EDGE_LEFT : EDGE_RIGHT];
                const int cell = row * simulation->stride + column;
                simulation->has_fluid[cell] = layer->factors[is_below || is_above ? column : row] > 0;
            }
        }
        for (int i = 0; i < scene->pulse_count; i++) {
            const Pulse* pulse = &scene->pulses[i];
            for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater) && pulse->angular_frequency == 0.0; copy++) {
                Vector2 offset;
                if (!repeaterOffset(&pulse->repeater, copy, &offset)) continue;
                const double center_column = (pulse->center.x + offset.x + 1.0) / simulation->cell_size + simulation->first_column + 0.5;
                const double center_row = (pulse->center.y + offset.y + 1.0) / simulation->cell_size + simulation->first_row + 0.5;
                const double radius = pulse->radius / simulation->cell_size, reach = 10.5 * radius;
                const int first_column = (int)fmax(center_column - reach, 1.0), last_column = (int)fmin(center_column + reach, simulation->columns);
                for (int row = (int)fmax(center_row - reach, 1.0); row <= (int)fmin(center_row + reach, simulation->rows); row++) {
                    const bool is_in_domain = row > simulation->first_row && row <= simulation->first_row + n;
                    for (int column = first_column; column <= last_column; column++) {
                        if (is_in_domain && column > simulation->first_column && column <= simulation->first_column + n) {
                            column = simulation->first_column + n;
                            continue;
                        }
                        const int cell = row * simulation->stride + column;
                        const double dx = (column - center_column) / radius, dy = (row - center_row) / radius;
                        if (simulation->has_fluid[cell]) simulation->fields.displacement[cell] += pulse->height * exp(-(dx * dx + dy * dy));
                    }
                }
            }
        }
    }
    {
        // The time step comes from a bound of the eigenvalues, starting with the
        // Gershgorin circle of a regular cell. Runge-Kutta 4 is stable up to 2.82 in
        // the imaginary axis, and in a half disc of radius 2.6 of the complex plane
        double max_stiffness = 8.0 * simulation->regular_coefficient / task->min_density;
        double max_damping = scene->damping;
        for (int i = 0; i < MAX_THREADS; i++) {
            max_stiffness = fmax(max_stiffness, task->max_stiffness[i]);
            max_damping = fmax(max_damping, task->max_damping[i]);
        }
        // The layers turn some eigenvalues away from the imaginary axis. This is a bound of
        // what all the combinations of wave vectors and absorptions need
        if (simulation->has_layers) max_stiffness = fmax(max_stiffness, max_layer_stiffness + max_absorption * max_absorption);
        double max_eigenvalue = 0.5 * max_damping + sqrt(0.25 * max_damping * max_damping + max_stiffness);
        simulation->time_step = (max_damping > 0.0 || simulation->has_layers ? 2.5 : 2.7) / max_eigenvalue;
    }

    // Beams: first count what they need, then write it
    bool has_beams = false;
    for (int i = 0; i < scene->pulse_count; i++) {
        simulation->beam_frequencies[i] = scene->pulses[i].angular_frequency;
        has_beams = has_beams || scene->pulses[i].angular_frequency > 0.0;
    }
    if (has_beams) simulation->row_first_beam_run = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    for (int pass = 0; pass < 2 && has_beams; pass++) {
        size_t run_count = 0, value_count = 0;
        for (int row = 1; row <= n; row++) {
            const int grid_row = row + simulation->first_row;
            simulation->row_first_beam_run[grid_row] = (int)run_count;
            const double y = -1.0 + (row - 0.5) * simulation->cell_size;
            for (int i = 0; i < scene->pulse_count; i++) {
                const Pulse* pulse = &scene->pulses[i];
                if (pulse->angular_frequency == 0.0) continue;
                const double c = cos(pulse->direction * M_PI / 180.0), s = sin(pulse->direction * M_PI / 180.0);
                for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater); copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&pulse->repeater, copy, &offset)) continue;
                    const Vector2 center = {pulse->center.x + offset.x, pulse->center.y + offset.y};
                    // The wavelength is the one of the medium in its center
                    double wave_speed = scene->wave_speed;
                    const int center_column = (int)floor((center.x + 1.0) / simulation->cell_size), center_row = (int)floor((center.y + 1.0) / simulation->cell_size);
                    if (center_column >= 0 && center_column < n && center_row >= 0 && center_row < n) {
                        const int cell = (center_row + 1) * stride + center_column + 1;
                        const double stiffness = cells->stiffness ? cells->stiffness[cell] : cells->volume[cell];
                        if (cells->mass[cell] > 0.0) wave_speed *= sqrt(stiffness / cells->mass[cell]);
                    }
                    const double wave_number = pulse->angular_frequency / wave_speed, length = BEAM_SOURCE_LENGTH * 2.0 * M_PI / wave_number;
                    // A layer that pushes with the phase of the wave makes it grow until this height
                    const double strength = pulse->height * 2.0 * wave_number * wave_speed * wave_speed / (length * sqrt(2.0 * M_PI));
                    // To converge, the sides are ahead of the center: the wavefronts are circles with this radius,
                    // a bit bigger than the distance because a beam is narrowest before the center of its circles
                    double front_radius = 0.0;
                    if (pulse->focus_distance > 0.0) {
                        const double distance = fmin(pulse->focus_distance, beamMaxFocusDistance(pulse->radius, wave_number));
                        const double focus_radius = beamFocusRadius(pulse->radius, distance, wave_number), spread = 0.5 * wave_number * focus_radius * focus_radius / distance;
                        front_radius = distance * (1.0 + spread * spread);
                    }
                    // The exponent is a dx^2 + 2 b dx dy + d dy^2, and it is ignored where it is bigger than this
                    const double max_exponent = 18.0;
                    const double p = 0.5 / (length * length), q = 1.0 / (pulse->radius * pulse->radius);
                    const double a = p * c * c + q * s * s, b = (p - q) * c * s, d = p * s * s + q * c * c;

                    // It also goes through periodic edges
                    for (int image = 0; image < 9; image++) {
                        const int image_x = image % 3 - 1, image_y = image / 3 - 1;
                        if ((image_x != 0 && !simulation->is_periodic[0]) || (image_y != 0 && !simulation->is_periodic[1])) continue;
                        const double center_x = center.x + 2.0 * image_x, dy = y - center.y - 2.0 * image_y;
                        const double discriminant = b * b * dy * dy - a * (d * dy * dy - max_exponent);
                        if (discriminant <= 0.0) continue;
                        const double low = center_x + (-b * dy - sqrt(discriminant)) / a, high = center_x + (-b * dy + sqrt(discriminant)) / a;
                        const int first = (int)ceil(fmax((low + 1.0) / simulation->cell_size - 0.5, 0.0)), last = (int)floor(fmin((high + 1.0) / simulation->cell_size - 0.5, n - 1.0));
                        if (first > last) continue;
                        if (pass == 1) {
                            simulation->beam_runs[run_count] = {simulationCell(simulation, first, row - 1), last - first + 1, i, (int)value_count};
                            for (int column = first; column <= last; column++) {
                                const double dx = -1.0 + (column + 0.5) * simulation->cell_size - center_x;
                                const double across = c * dy - s * dx;
                                const double delay = front_radius > 0.0 ? hypot(front_radius, across) - front_radius : 0.0;
                                const double phase = wave_number * (c * dx + s * dy - delay);
                                const double value = simulation->has_fluid[simulationCell(simulation, column, row - 1)] ? strength * exp(-(a * dx * dx + 2.0 * b * dx * dy + d * dy * dy)) : 0.0;
                                Real* values = simulation->beam_values + value_count + 2 * (size_t)(column - first);
                                values[0] = value * cos(phase);
                                values[1] = value * sin(phase);
                            }
                        }
                        run_count++;
                        value_count += 2 * (size_t)(last - first + 1);
                    }
                }
            }
        }
        for (int row = simulation->first_row + n + 1; row <= simulation->rows + 1; row++) simulation->row_first_beam_run[row] = (int)run_count;
        if (pass == 1) break;
        if (value_count > BEAM_VALUES_PER_CELL * cell_count || run_count > cell_count / CELLS_PER_BEAM_RUN) {
            snprintf(error, error_size, "there are too many beams, or they are too wide");
            scratch->used = scratch_start;
            return false;
        }
        simulation->beam_runs = memoryArenaPushArray<BeamRun>(arena, run_count);
        simulation->beam_values = memoryArenaPushArrayUncleared<Real>(arena, value_count);
    }

    for (int pass = 0; pass < 2; pass++) {
        simulation->boundary_point_count = 0;
        for (int row = 1; row <= n; row++) {
            for (int cell = row * stride + 1; cell <= row * stride + n; cell++) {
                // The normals are as long as their fragments
                Vector2 normal = {}, position = {};
                double length_sum = 0.0;
                for (int i = cells->first_fragment[cell]; i >= 0; i = cells->fragments[i].next) {
                    const BoundaryFragment* fragment = &cells->fragments[i];
                    const double length = hypot(fragment->normal.x, fragment->normal.y);
                    if (length == 0.0 || fragment->weight_sum == 0.0) continue;
                    normal = {normal.x + fragment->normal.x, normal.y + fragment->normal.y};
                    position = {position.x + length * fragment->position_sum.x / fragment->weight_sum, position.y + length * fragment->position_sum.y / fragment->weight_sum};
                    length_sum += length;
                }
                // The sides of something thin cancel each other
                const double norm = hypot(normal.x, normal.y);
                if (norm < 0.05 || norm < 0.5 * length_sum) continue;
                if (pass == 1) {
                    const double distance = fmin(fmax((normal.x * position.x + normal.y * position.y) / (norm * length_sum), -0.7), 0.7);
                    simulation->boundary_points[simulation->boundary_point_count] = {(row - 1) * n + cell - row * stride - 1, (float)(normal.x / norm * distance), (float)(normal.y / norm * distance)};
                }
                simulation->boundary_point_count++;
            }
        }
        if (pass == 0) simulation->boundary_points = memoryArenaPushArrayUncleared<BoundaryPoint>(arena, simulation->boundary_point_count);
    }
    scratch->used = scratch_start;
    return true;
}

// All the stages of a step are computed in a single pass over the grid, because
// reading the memory of big grids is much slower than computing: when a row of a
// stage is ready, the previous row of the next stage is computed while its data is
// still in the cache. In grids that don't fit in the cache a pass does two steps, so
// the memory is read and written half of the times.
//
// The equation is linear, y' = A y + g(t), and then Runge-Kutta 4 can be nested:
//
//     y1     = y + h/4 (A y  + g0)
//     y2     = y + h/3 (A y1 + (g0 + gm) / 2)
//     y3     = y + h/2 (A y2 + (g0 + 2 gm) / 3)
//     result = y + h   (A y3 + (g0 + 4 gm + g1) / 6)
//
// with g0, gm and g1 at the start, middle and end of the step. Expanding it gives
// the same polynomial of A and the same weights of g as the usual formula, but no
// sum of the slopes has to be kept, and the result is only written in the last stage.
//
// Every thread has a band of rows. Each stage needs the neighboring rows of the
// previous one, so every stage does one row more than the next one at each side of the
// band, except at the edges of the domain. Those rows are computed twice, by both
// threads. That is faster than sharing them: what one thread has to keep for another
// takes more space than the cache has. With one step:
//
//     stage 3           A A A A A|B B B B B
//     stage 2         A A A A A A|A
//                               B|B B B B B B
//     stage 1       A A A A A A A|A A
//                             B B|B B B B B B B
//     stage 0     A A A A A A A A|A A A
//                           B B B|B B B B B B B B
//
// Only the start and the result of the pass are complete grids. The inputs of the
// other stages are needed for a few rows at a time, so every thread has some rows for
// them that it uses again and again without leaving the cache.
//
// Normally the processor reads from memory what it is going to overwrite. In grids
// that don't fit in the cache that takes a big part of the time, so the result is
// computed in a row apart, and copied with instructions that write directly to
// memory (streaming). In smaller grids that is slower.
//
// In big grids not even those few rows fit in the cache, so bands
// are divided in blocks of columns, computed one after another. A block is one
// column further to the left in every stage, because its last column needs the next
// one of the previous stage:
//
//     stage 3   1 1 1 1 1|2 2 2 2 2 2|3 3 3 3 3 3 3 3 3
//     stage 2   1 1 1 1 1 1|2 2 2 2 2 2|3 3 3 3 3 3 3 3
//     stage 1   1 1 1 1 1 1 1|2 2 2 2 2 2|3 3 3 3 3 3 3
//     stage 0   1 1 1 1 1 1 1 1|2 2 2 2 2 2|3 3 3 3 3 3
//
// The last columns of a block are stored for the next one, which finds the rows
// already reused. If the left and right edges are periodic the first column needs
// the last one, and there is only one block.
//
// Rows are reused without cleaning them, so cells without fluid contain old values.
// They are always multiplied by zero.

struct AdvanceTask {
    Simulation* simulation;
    double time_step;
    int max_step_count;
    double max_seconds;
    int band_starts[MAX_THREADS + 1]; // first row of the band of each thread
    bool is_streaming;
    int step_count;                   // result
    // After even and odd passes. Written by thread 0 before the barrier and read by all after
    // it, when thread 0 may already be in the next pass
    bool is_finished[2];
};

// What a thread needs to compute any row of any stage of a step
struct StepContext {
    const Simulation* simulation;
    SimulationFields start, result;
    bool is_streaming;
    int stage_count; // of the pass
    // Combined for the nested stages, see above
    double boundary_values[MAX_STAGES][MAX_BOUNDARY_CONDITIONS];
    Real beam_factors[MAX_STAGES][MAX_PULSES][2]; // of the two values of each cell

    // The same in every row, for each stage
    Real steps[MAX_STAGES], step_dampings[MAX_STAGES];
    Real* ring_rows[MAX_STAGES][2 + LAYER_FIELDS]; // of its input, for each field. Then the ones of layer_fluxes
    int ring_row_masks[MAX_STAGES];
    Real* result_rows; // a row of each field, when streaming
    Real* block_edges; // of row 0, the band and the rows around it have their own
};

// Row of the displacement (field 0) or the velocity (field 1) that a stage reads.
// Next to periodic edges, rows can be out of the grid. Every row of the displacement
// that is read has a copy of the opposite cells if the left and right edges are periodic.
static inline Real* stageInputRow(const StepContext* context, int stage, int field, int row) {
    const Simulation* simulation = context->simulation;
    const int n = simulation->rows;
    if (stage == 0) {
        if (simulation->is_periodic[1]) row = row < 1 ? row + n : row > n ? row - n : row;
        return (field == 0 ? context->start.displacement : context->start.velocity) + row * simulation->stride;
    }
    // Out of the domain there are only zeros
    if (!simulation->is_periodic[1] && (row < 1 || row > n)) return context->start.displacement;
    return context->ring_rows[stage][field] + (row & context->ring_row_masks[stage]) * simulation->row_buffer_stride;
}

// Fluxes of the layers that a stage reads, from a column of the left layer (part 0), the right one (2) or
// between them (1), where the rows of the domain have none
static inline Real* layerInputRow(const StepContext* context, int stage, int field, int row, int part, int first_column) {
    const Simulation* simulation = context->simulation;
    const int rows = simulation->rows, n = simulation->cells_per_side;
    if (!simulation->is_periodic[1] && (row < 1 || row > rows)) return context->start.displacement;
    const int grid_row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const bool is_in_domain = grid_row > simulation->first_row && grid_row <= simulation->first_row + n;
    if (is_in_domain && part == 1) return context->start.displacement;
    const int column = first_column + (is_in_domain && part == 2 ? rightLayerShift(simulation) : 0);
    if (stage == 0) return context->start.layer_fluxes[field] + layerRowOffset(simulation, grid_row) + column;
    return context->ring_rows[stage][2 + field] + (row & context->ring_row_masks[stage]) * simulation->row_buffer_stride + column;
}

// Not aligned. Without AVX2 the compiler uses two smaller ones
typedef Real RealVector __attribute__((vector_size(32), aligned(sizeof(Real)), may_alias));
static const int VECTOR_CELLS = sizeof(RealVector) / sizeof(Real);

// Some cells of a layer, all of them in the same part of a row. next_u and next_v start at the first column
static inline __attribute__((always_inline)) void computeLayerCells(const StepContext* context, int stage, int row, int part, int first_column, int last_column,
                                                                    Real* __restrict next_u, Real* __restrict next_v) {
    if (first_column > last_column) return;
    const Simulation* simulation = context->simulation;
    const int columns = simulation->columns, rows = simulation->rows, n = simulation->cells_per_side, count = last_column - first_column + 1;
    const int grid_row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const bool is_in_domain = grid_row > simulation->first_row && grid_row <= simulation->first_row + n;
    const int first_stage_of_step = stage / 4 * 4;
    const bool is_last_stage = stage == context->stage_count - 1;
    const Real step = context->steps[stage];
    const Real *u = stageInputRow(context, stage, 0, row) + first_column, *v = stageInputRow(context, stage, 1, row) + first_column;
    const Real *below = stageInputRow(context, stage, 0, row - 1) + first_column, *above = stageInputRow(context, stage, 0, row + 1) + first_column;
    const Real *start_u = stageInputRow(context, first_stage_of_step, 0, row) + first_column, *start_v = stageInputRow(context, first_stage_of_step, 1, row) + first_column;
    const Real* layer_inputs[LAYER_FIELDS];
    const Real* layer_starts[LAYER_FIELDS];
    Real* layer_results[LAYER_FIELDS];
    for (int field = 0; field < LAYER_FIELDS; field++) {
        layer_inputs[field] = layerInputRow(context, stage, field, row, part, first_column);
        layer_starts[field] = layerInputRow(context, first_stage_of_step, field, row, part, first_column);
        const int column = first_column + (is_in_domain && part == 2 ? rightLayerShift(simulation) : 0);
        layer_results[field] = is_last_stage ? context->result.layer_fluxes[field] + layerRowOffset(simulation, grid_row) + column : layerInputRow(context, stage + 1, field, row, part, first_column);
    }
    const Real *left_added = layer_inputs[0], *bottom_added = layer_inputs[1], *wall_added = layer_inputs[2];
    const Real* top_added = layerInputRow(context, stage, 1, row + 1, part, first_column);
    const Real *start_left = layer_starts[0], *start_bottom = layer_starts[1], *start_wall = layer_starts[2];
    Real *__restrict next_left = layer_results[0], *__restrict next_bottom = layer_results[1], *__restrict next_wall = layer_results[2];

    const AbsorbingLayer* layer = &simulation->layers[!is_in_domain ? (grid_row <= simulation->first_row ? EDGE_BOTTOM : EDGE_TOP) : part == 0 ? EDGE_LEFT : EDGE_RIGHT];
    const Real *absorptions = simulation->column_absorptions + first_column, *face_absorptions = simulation->column_face_absorptions + first_column;
    const Real row_absorption = simulation->row_absorptions[grid_row], row_face_absorption = simulation->row_face_absorptions[grid_row];
    // Fluxes with the cells of the left, one more than cells, and with the ones below and above
    const Real *left_fluxes, *bottom_fluxes, *top_fluxes, *walls, *factors, *dampings;
    Real side_values[6][LAYER_CELLS + 1];
    if (is_in_domain) {
        const Real values[6] = {layer->across[grid_row], layer->along[grid_row], layer->along[grid_row + 1], layer->walls[grid_row], layer->factors[grid_row], layer->dampings[grid_row]};
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j <= LAYER_CELLS; j++) side_values[i][j] = values[i];
        }
        // Nothing comes from the end of the layer
        side_values[0][part == 0 ? 0 : LAYER_CELLS] = 0;
        left_fluxes = side_values[0];
        bottom_fluxes = side_values[1];
        top_fluxes = side_values[2];
        walls = side_values[3];
        factors = side_values[4];
        dampings = side_values[5];
    } else {
        left_fluxes = layer->along + first_column;
        bottom_fluxes = grid_row == 1 ? context->start.displacement : layer->across + first_column; // zeros
        top_fluxes = grid_row == rows ? context->start.displacement : layer->across + first_column;
        walls = layer->walls + first_column;
        factors = layer->factors + first_column;
        dampings = layer->dampings + first_column;
    }
// The rows don't overlap, but there are too many for the compiler to check it
#pragma GCC ivdep
    for (int i = 0; i < count; i++) {
        const Real absorption = absorptions[i], face_absorption = face_absorptions[i];
        const Real left = left_fluxes[i] * (u[i] - u[i - 1]), right = left_fluxes[i + 1] * (u[i + 1] - u[i]);
        const Real bottom = bottom_fluxes[i] * (u[i] - below[i]), top = top_fluxes[i] * (above[i] - u[i]), wall = walls[i] * u[i];
        const Real force = (right + left_added[i + 1]) - (left + left_added[i]) + (top + top_added[i]) - (bottom + bottom_added[i]) - (wall + wall_added[i]);
        next_u[i] = start_u[i] + step * v[i];
        next_v[i] = start_v[i] + step * (factors[i] * force - (absorption + row_absorption + dampings[i]) * v[i] - absorption * row_absorption * u[i]);
        next_left[i] = start_left[i] + step * ((row_absorption - face_absorption) * left - face_absorption * left_added[i]);
        next_bottom[i] = start_bottom[i] + step * ((absorption - row_face_absorption) * bottom - row_face_absorption * bottom_added[i]);
        next_wall[i] = start_wall[i] + step * ((absorption + row_absorption) * wall);
    }
    // The walls that oscillate are the same with the difference to their value
    for (int j = 0; j < layer->source_count; j++) {
        const LayerSource* source = &layer->sources[j];
        if (is_in_domain && source->position != grid_row) continue;
        const int first = is_in_domain ? 0 : source->position - first_column, last = is_in_domain ? count - 1 : first;
        if (first < 0 || last >= count) continue;
        const Real flux = (Real)(source->coefficient * context->boundary_values[stage][source->boundary_condition]);
        for (int i = first; i <= last; i++) {
            next_v[i] += step * factors[i] * flux;
            next_wall[i] -= step * (absorptions[i] + row_absorption) * flux;
        }
    }
    // The face after the last cell
    if (last_column == columns || part == 0) next_left[count] = simulation->is_periodic[0] ? next_left[1 - first_column] : (Real)0;
}

static inline __attribute__((always_inline)) void computeStageRow(const StepContext* context, int stage, int row, int first_column, int last_column) {
    const Simulation* simulation = context->simulation;
    const int columns = simulation->columns, rows = simulation->rows;
    const Real step = context->steps[stage], step_damping = context->step_dampings[stage];

    // All of these are indexed by the column, starting at 1
    const Real* u = stageInputRow(context, stage, 0, row);
    const Real* v = stageInputRow(context, stage, 1, row);
    const Real* below = stageInputRow(context, stage, 0, row - 1);
    const Real* above = stageInputRow(context, stage, 0, row + 1);

    const int grid_row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const int first_cell = grid_row * simulation->stride;
    const int last_stage = context->stage_count - 1, first_stage_of_step = stage / 4 * 4;
    const Real* __restrict start_u = stageInputRow(context, first_stage_of_step, 0, row);
    const Real* __restrict start_v = stageInputRow(context, first_stage_of_step, 1, row);
    Real* result_u = context->result.displacement + first_cell;
    Real* result_v = context->result.velocity + first_cell;
    // The input of the next stage or, in the last one, the result
    Real* __restrict next_u = stage < last_stage ? stageInputRow(context, stage + 1, 0, row) : context->is_streaming ? context->result_rows : result_u;
    Real* __restrict next_v = stage < last_stage ? stageInputRow(context, stage + 1, 1, row) : context->is_streaming ? context->result_rows + simulation->row_buffer_stride : result_v;

    // What the previous block computed in this row, that has been reused since then
    const bool has_previous_block = first_column > 1;
    const bool has_next_block = last_column < columns;
    Real* input_edges = context->block_edges + row * BLOCK_EDGE_STRIDE + stage * (2 + LAYER_FIELDS) * BLOCK_EDGE_INPUTS;
    // The side layers are always complete in one block, only the rows of the other ones are divided
    const bool is_layer_row = grid_row <= simulation->first_row || grid_row > simulation->first_row + simulation->cells_per_side;
    if (has_previous_block && stage < last_stage) {
        for (int i = 0; i < BLOCK_EDGE_INPUTS; i++) {
            next_u[first_column - BLOCK_EDGE_INPUTS + i] = input_edges[i];
            next_v[first_column - BLOCK_EDGE_INPUTS + i] = input_edges[BLOCK_EDGE_INPUTS + i];
        }
        for (int field = 0; field < LAYER_FIELDS && is_layer_row; field++) {
            memcpy(layerInputRow(context, stage + 1, field, row, 0, first_column - BLOCK_EDGE_INPUTS), input_edges + (2 + field) * BLOCK_EDGE_INPUTS, BLOCK_EDGE_INPUTS * sizeof(Real));
        }
    }

    if (simulation->has_layers) {
        const int last_left = simulation->first_column, first_right = simulation->first_column + simulation->cells_per_side + 1;
        if (first_column <= last_left) computeLayerCells(context, stage, row, 0, first_column, last_left, next_u + first_column, next_v + first_column);
        if (is_layer_row) {
            const int first = first_column > last_left ? first_column : last_left + 1, last = last_column < first_right ? last_column : first_right - 1;
            computeLayerCells(context, stage, row, 1, first, last, next_u + first, next_v + first);
        }
        if (last_column >= first_right) {
            const int first = first_column > first_right ? first_column : first_right;
            computeLayerCells(context, stage, row, 2, first, last_column, next_u + first, next_v + first);
        }
    }

    for (int run = simulation->row_first_run[grid_row]; run < simulation->row_first_run[grid_row + 1]; run++) {
        const Real step_coefficient = step * simulation->regular_runs[run].coefficient;
        const int run_start = simulation->regular_runs[run].first_cell - first_cell;
        const int run_end = run_start + simulation->regular_runs[run].cell_count;
        const int first = run_start > first_column ? run_start : first_column;
        const int last = run_end < last_column + 1 ? run_end : last_column + 1;
        // Type is a vector or a single number. The first stage starts from its own input,
        // so it reads less.
        #define REGULAR_CELLS(Type, start_u, start_v)                                                                                       \
            {                                                                                                                               \
                const Type center_u = *(const Type*)(u + i), center_v = *(const Type*)(v + i);                                              \
                const Type neighbors = *(const Type*)(u + i - 1) + *(const Type*)(u + i + 1) + *(const Type*)(below + i) + *(const Type*)(above + i); \
                *(Type*)(next_u + i) = start_u + step * center_v;                                                                           \
                *(Type*)(next_v + i) = start_v + (step_coefficient * (neighbors - (Real)4 * center_u) - step_damping * center_v);           \
            }
        // The last cells of a run are done with a whole vector too, that repeats some of
        // the previous ones. Most of the runs of small grids are short.
        #define REGULAR_RUN(start_u_vector, start_v_vector, start_u_cell, start_v_cell)      \
            if (last - first >= VECTOR_CELLS) {                                              \
                int i = first;                                                               \
                for (; i < last - VECTOR_CELLS; i += VECTOR_CELLS) REGULAR_CELLS(RealVector, start_u_vector, start_v_vector) \
                i = last - VECTOR_CELLS;                                                     \
                REGULAR_CELLS(RealVector, start_u_vector, start_v_vector)                    \
            } else {                                                                         \
                for (int i = first; i < last; i++) REGULAR_CELLS(Real, start_u_cell, start_v_cell) \
            }
        if (stage % 4 == 0) {
            REGULAR_RUN(center_u, center_v, center_u, center_v)
        } else {
            REGULAR_RUN(*(const RealVector*)(start_u + i), *(const RealVector*)(start_v + i), start_u[i], start_v[i])
        }
        #undef REGULAR_RUN
        #undef REGULAR_CELLS
    }
    for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_first_irregular[grid_row + 1]; j++) {
        const IrregularCell* irregular = &simulation->irregular_cells[j];
        const int i = irregular->cell - first_cell;
        if (i < first_column) continue;
        if (i > last_column) break;
        const Real* coefficients = irregular->neighbor_coefficients;
        Real acceleration = coefficients[EDGE_LEFT] * u[i - 1] + coefficients[EDGE_RIGHT] * u[i + 1]
            + coefficients[EDGE_BOTTOM] * below[i] + coefficients[EDGE_TOP] * above[i]
            - irregular->diagonal * u[i] - irregular->damping * v[i];
        if (simulation->has_slope_jumps) {
            const Real* corners = irregular->corner_coefficients;
            acceleration += corners[0] * below[i - 1] + corners[1] * below[i + 1] + corners[2] * above[i - 1] + corners[3] * above[i + 1];
        }
        for (int k = 0; k < irregular->source_count; k++) {
            const BoundarySource* source = &simulation->sources[irregular->first_source + k];
            acceleration += source->coefficient * context->boundary_values[stage][source->boundary_condition];
        }
        next_u[i] = start_u[i] + step * v[i];
        next_v[i] = start_v[i] + step * acceleration;
    }
    // The beams add their acceleration after the rest. Their values are zero in the solid
    for (int run = simulation->row_first_beam_run ? simulation->row_first_beam_run[grid_row] : 0; simulation->row_first_beam_run && run < simulation->row_first_beam_run[grid_row + 1]; run++) {
        const BeamRun* beam = &simulation->beam_runs[run];
        const int run_start = beam->first_cell - first_cell, run_end = run_start + beam->cell_count;
        const int first = run_start > first_column ? run_start : first_column;
        const int last = run_end < last_column + 1 ? run_end : last_column + 1;
        const Real* values = simulation->beam_values + beam->first_value;
        const Real cosine = context->beam_factors[stage][beam->pulse][0], sine = context->beam_factors[stage][beam->pulse][1];
        for (int i = first; i < last; i++) {
            const Real acceleration = cosine * values[2 * (i - run_start)] + sine * values[2 * (i - run_start) + 1];
            next_v[i] += step * acceleration;
        }
    }

    if (simulation->is_periodic[0]) {
        next_u[0] = next_u[columns];
        next_u[columns + 1] = next_u[1];
    }
    if (stage < last_stage) {
        for (int i = 0; has_next_block && i < BLOCK_EDGE_INPUTS; i++) {
            input_edges[i] = next_u[last_column + 1 - BLOCK_EDGE_INPUTS + i];
            input_edges[BLOCK_EDGE_INPUTS + i] = next_v[last_column + 1 - BLOCK_EDGE_INPUTS + i];
        }
        for (int field = 0; field < LAYER_FIELDS && is_layer_row && has_next_block; field++) {
            memcpy(input_edges + (2 + field) * BLOCK_EDGE_INPUTS, layerInputRow(context, stage + 1, field, row, 0, last_column + 1 - BLOCK_EDGE_INPUTS), BLOCK_EDGE_INPUTS * sizeof(Real));
        }
        return;
    }
    if (!context->is_streaming) return;
    if (simulation->is_periodic[0]) {
        result_u[0] = next_u[0];
        result_u[columns + 1] = next_u[columns + 1];
    }
    for (int run = simulation->row_first_fluid_run[grid_row]; run < simulation->row_first_fluid_run[grid_row + 1]; run++) {
        const int run_start = simulation->fluid_runs[run].first_cell - first_cell;
        const int run_end = run_start + simulation->fluid_runs[run].cell_count;
        const int first = run_start > first_column ? run_start : first_column;
        const int last = run_end < last_column + 1 ? run_end : last_column + 1;
        for (int field = 0; field < 2; field++) {
            const Real* source = field == 0 ? next_u : next_v;
            Real* destination = field == 0 ? result_u : result_v;
            int i = first;
            for (; i < last && (uintptr_t)(destination + i) % 16 != 0; i++) destination[i] = source[i];
            const int count = 16 / sizeof(Real);
            for (; i + count <= last; i += count) _mm_stream_si128((__m128i*)(destination + i), _mm_loadu_si128((const __m128i*)(source + i)));
            for (; i < last; i++) destination[i] = source[i];
        }
    }
}

// The same code compiled for different processors. Without fused multiply-add,
// which rounds in a different way, so the results are identical.
typedef void ComputeStageRowFunction(const StepContext* context, int stage, int row, int first_column, int last_column);

static void computeStageRowSse2(const StepContext* context, int stage, int row, int first_column, int last_column) {
    computeStageRow(context, stage, row, first_column, last_column);
}

__attribute__((target("avx2"))) static void computeStageRowAvx2(const StepContext* context, int stage, int row, int first_column, int last_column) {
    computeStageRow(context, stage, row, first_column, last_column);
}

static void advanceTask(ThreadPool* pool, int thread_index, int, void* data) {
    AdvanceTask* task = (AdvanceTask*)data;
    Simulation* simulation = task->simulation;
    const double time_step = task->time_step;
    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    const int first_row = task->band_starts[thread_index], last_row = task->band_starts[thread_index + 1] - 1;

    // Every thread has its own context, and all of them swap the fields in the same way
    StepContext context;
    context.simulation = simulation;
    context.is_streaming = task->is_streaming;
    context.start = simulation->fields;
    context.result = simulation->next_fields;
    {
        const size_t rows_size = BUFFERED_STAGES * 2 * START_RING_ROWS * simulation->row_buffer_stride;
        const double step_fractions[4] = {1.0 / 4.0, 1.0 / 3.0, 1.0 / 2.0, 1.0};
        for (int stage = 0; stage < MAX_STAGES; stage++) {
            context.steps[stage] = step_fractions[stage % 4] * time_step;
            context.step_dampings[stage] = context.steps[stage] * (Real)simulation->damping;
            context.ring_row_masks[stage] = (stage % 4 == 0 ? START_RING_ROWS : RING_ROWS) - 1;
            for (int field = 0; field < 2 && stage > 0; field++) {
                context.ring_rows[stage][field] = simulation->thread_rows + thread_index * rows_size + ((stage - 1) * 2 + field) * START_RING_ROWS * simulation->row_buffer_stride;
            }
            for (int field = 0; field < LAYER_FIELDS && stage > 0 && simulation->has_layers; field++) {
                const size_t rows_before = (size_t)(thread_index * BUFFERED_STAGES + stage - 1) * LAYER_FIELDS + field;
                context.ring_rows[stage][2 + field] = simulation->layer_rows + rows_before * START_RING_ROWS * simulation->row_buffer_stride;
            }
        }
        context.result_rows = simulation->result_rows + thread_index * 2 * simulation->row_buffer_stride;
        context.block_edges = simulation->block_edges + (size_t)(2 * thread_index + 1) * MAX_STAGES * BLOCK_EDGE_STRIDE;
    }
    const int columns = simulation->columns, rows = simulation->rows;
    int block_count = 1;
    if (!simulation->is_periodic[0]) {
        const int columns_per_block = simulation->columns_per_block > MIN_BLOCK_COLUMNS ? simulation->columns_per_block : MIN_BLOCK_COLUMNS;
        block_count = columns > columns_per_block ? (columns + columns_per_block / 2) / columns_per_block : 1;
    }
    ComputeStageRowFunction* const compute_stage_row = simulation->uses_avx2 ? computeStageRowAvx2 : computeStageRowSse2;
    double time = simulation->time;

    for (int step = 0, pass = 0;; pass++) {
        const int steps_left = task->max_step_count - step;
        const int pass_steps = steps_left < simulation->steps_per_pass ? steps_left : simulation->steps_per_pass;
        const int stage_count = 4 * pass_steps;
        context.stage_count = stage_count;
        step += pass_steps;
        for (int pass_step = 0; pass_step < pass_steps; pass_step++) {
            // Weights of the values at the start, middle and end of the step
            const double stage_weights[4][3] = {{1.0, 0.0, 0.0}, {1.0 / 2.0, 1.0 / 2.0, 0.0}, {1.0 / 3.0, 2.0 / 3.0, 0.0}, {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0}};
            for (int i = 0; i < simulation->boundary_condition_count; i++) {
                const BoundaryCondition* condition = &simulation->boundary_conditions[i];
                double values[3];
                for (int moment = 0; moment < 3; moment++) {
                    values[moment] = condition->offset
                        + condition->amplitude * sin(condition->angular_frequency * (time + 0.5 * moment * time_step) + condition->phase * M_PI / 180.0);
                }
                for (int stage = 0; stage < 4; stage++) {
                    const double* weights = stage_weights[stage];
                    context.boundary_values[4 * pass_step + stage][i] = weights[0] * values[0] + weights[1] * values[1] + weights[2] * values[2];
                }
            }
            for (int i = 0; i < MAX_PULSES; i++) {
                if (simulation->beam_frequencies[i] == 0.0) continue;
                double cosines[3], sines[3];
                for (int moment = 0; moment < 3; moment++) {
                    const double phase = simulation->beam_frequencies[i] * (time + 0.5 * moment * time_step);
                    const double growth = fmin(phase / (2.0 * M_PI * BEAM_START_PERIODS), 1.0), envelope = growth * growth * (3.0 - 2.0 * growth);
                    cosines[moment] = envelope * cos(phase);
                    sines[moment] = envelope * sin(phase);
                }
                for (int stage = 0; stage < 4; stage++) {
                    const double* weights = stage_weights[stage];
                    context.beam_factors[4 * pass_step + stage][i][0] = weights[0] * cosines[0] + weights[1] * cosines[1] + weights[2] * cosines[2];
                    context.beam_factors[4 * pass_step + stage][i][1] = weights[0] * sines[0] + weights[1] * sines[1] + weights[2] * sines[2];
                }
            }
            time += time_step;
        }

        for (int block = 0; block < block_count; block++) {
            const int block_start = 1 + (int)((int64_t)columns * block / block_count), block_end = (int)((int64_t)columns * (block + 1) / block_count);
            for (int front = first_row - stage_count + 1; front < last_row + stage_count; front++) {
                for (int stage = 0; stage < stage_count; stage++) {
                    const int row = front - stage;
                    const int extra_rows = stage_count - 1 - stage;
                    if (row < first_row - extra_rows || row > last_row + extra_rows) continue;
                    if (!simulation->is_periodic[1] && (row < 1 || row > rows)) continue;
                    compute_stage_row(&context, stage, row, block == 0 ? 1 : block_start - stage, block == block_count - 1 ? columns : block_end - stage);
                }
            }
        }
        if (thread_index == 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            double seconds = (double)(now.tv_sec - start_time.tv_sec) + (double)(now.tv_nsec - start_time.tv_nsec) * 1e-9;
            task->step_count = step;
            task->is_finished[pass % 2] = step >= task->max_step_count || seconds >= task->max_seconds;
        }
        if (task->is_streaming) _mm_sfence(); // streamed data has its own order
        threadPoolBarrier(pool);

        SimulationFields previous_fields = context.start;
        context.start = context.result;
        context.result = previous_fields;
        if (task->is_finished[pass % 2]) break;
    }

    // The other threads don't read these again
    if (thread_index != 0) return;
    simulation->fields = context.start;
    simulation->next_fields = context.result;
    simulation->time = time;
}

int simulationAdvance(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds) {
    const int columns = simulation->columns, rows = simulation->rows;
    if (thread_count > pool->thread_count) thread_count = pool->thread_count;
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (thread_count > rows / MIN_BAND_ROWS) thread_count = rows / MIN_BAND_ROWS;
    if (thread_count < 1) thread_count = 1;
    if (max_step_count < 1) max_step_count = 1;
    AdvanceTask task = {};
    task.simulation = simulation;
    task.time_step = time_step;
    task.max_step_count = max_step_count;
    task.max_seconds = max_seconds;
    task.is_streaming = columns >= simulation->min_streaming_cells && thread_count >= MIN_STREAMING_THREADS;

    // Bands with a similar amount of work. Relative to a regular cell, measured
    {
        const double irregular_cost = 12.0, layer_cost = 4.0, row_cost = 150.0;
        // Each limit adds the rows that both bands compute, half of them for each one.
        // This is the average of the stages
        const double limit_cost = 0.5 * (4 * simulation->steps_per_pass - 1) * (columns + row_cost);
        double total_work = 0.0, work = 0.0;
        for (int round = 0; round < 2; round++) {
            // The first one only adds everything
            int band = 1;
            work = simulation->is_periodic[1] ? limit_cost : 0.0;
            task.band_starts[0] = 1;
            for (int row = 1; row <= rows; row++) {
                if (round == 1 && band < thread_count) {
                    const int min_start = task.band_starts[band - 1] + MIN_BAND_ROWS, max_start = rows + 1 - (thread_count - band) * MIN_BAND_ROWS;
                    if (row >= max_start || (row >= min_start && work + limit_cost >= total_work * band / thread_count)) {
                        task.band_starts[band++] = row;
                        work += 2.0 * limit_cost;
                    }
                }
                // Solid cells between others take almost as long as them
                const int first_run = simulation->row_first_fluid_run[row], last_run = simulation->row_first_fluid_run[row + 1] - 1;
                if (first_run > last_run) continue;
                const int span = simulation->fluid_runs[last_run].first_cell + simulation->fluid_runs[last_run].cell_count - simulation->fluid_runs[first_run].first_cell;
                const bool is_layer_row = row <= simulation->first_row || row > simulation->first_row + simulation->cells_per_side;
                work += (layer_cost - 1.0) * (is_layer_row ? columns : columns - simulation->cells_per_side);
                work += row_cost + span + irregular_cost * (simulation->row_first_irregular[row + 1] - simulation->row_first_irregular[row]);
            }
            if (round == 0) total_work = work + 2.0 * limit_cost * (thread_count - 1) + (simulation->is_periodic[1] ? limit_cost : 0.0);
        }
        task.band_starts[thread_count] = rows + 1;
    }

    // Passes leave these copies in their result, but the first one needs them too
    if (simulation->is_periodic[0]) {
        for (int row = 1; row <= rows; row++) {
            Real* u = simulation->fields.displacement + (size_t)row * simulation->stride;
            u[0] = u[columns];
            u[columns + 1] = u[1];
        }
    }
    threadPoolRun(pool, thread_count, advanceTask, &task);
    return task.step_count;
}

struct WriteVerticesTask {
    const Simulation* simulation;
    float* vertices;
    int vertices_per_side;
    float solid_value;
    float max_amplitudes[MAX_THREADS]; // of the vertices of each thread, without sign
};

static void writeVerticesTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    WriteVerticesTask* task = (WriteVerticesTask*)data;
    const Simulation* simulation = task->simulation;
    const int vertices_per_side = task->vertices_per_side;
    const int cells_per_vertex = simulation->cells_per_side / vertices_per_side;
    const int first_row = vertices_per_side * thread_index / thread_count, last_row = vertices_per_side * (thread_index + 1) / thread_count;
    float max_amplitude = 0.0f;
    for (int row = first_row; row < last_row; row++) {
        for (int column = 0; column < vertices_per_side; column++) {
            double sum = 0.0;
            int count = 0;
            for (int i = 0; i < cells_per_vertex; i++) {
                int cell = simulationCell(simulation, column * cells_per_vertex, row * cells_per_vertex + i);
                for (int j = 0; j < cells_per_vertex; j++, cell++) {
                    if (!simulation->has_fluid[cell] || simulation->center_is_solid[cell]) continue;
                    sum += simulation->fields.displacement[cell];
                    count++;
                }
            }
            bool is_solid = 2 * count < cells_per_vertex * cells_per_vertex;
            float amplitude = is_solid ? 0.0f : (float)(sum / count);
            float absolute = fabsf(amplitude);
            max_amplitude = absolute > max_amplitude ? absolute : max_amplitude; // faster than fmaxf
            task->vertices[(size_t)row * vertices_per_side + column] = is_solid ? task->solid_value : amplitude;
        }
    }
    task->max_amplitudes[thread_index] = max_amplitude;
}

float simulationWriteVertices(const Simulation* simulation, ThreadPool* pool, int thread_count, float* vertices, int vertices_per_side, float solid_value) {
    WriteVerticesTask task = {simulation, vertices, vertices_per_side, solid_value, {}};
    threadPoolRun(pool, thread_count, writeVerticesTask, &task);
    float max_amplitude = 0.0f;
    for (float amplitude : task.max_amplitudes) max_amplitude = fmaxf(max_amplitude, amplitude);
    return max_amplitude;
}

struct WriteQuantityTask {
    const Simulation* simulation;
    Quantity quantity;
    float* averages;
    float average_weight;
    float* vertices;
    int vertices_per_side;
    float solid_value;
    float max_values[MAX_THREADS];
};

static void writeQuantityTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    WriteQuantityTask* task = (WriteQuantityTask*)data;
    const Simulation* simulation = task->simulation;
    const int vertices_per_side = task->vertices_per_side, n = simulation->cells_per_side, stride = simulation->stride;
    const int cells_per_vertex = n / vertices_per_side, first_column = simulation->first_column;
    const int first_row = vertices_per_side * thread_index / thread_count, last_row = vertices_per_side * (thread_index + 1) / thread_count;
    float max_value = 0.0f;
    float sums[MAX_CELLS_PER_SIDE], values[MAX_CELLS_PER_SIDE + 2];
    int counts[MAX_CELLS_PER_SIDE]; // the stack of the threads is small, see threadPoolInitialize
    for (int row = first_row; row < last_row; row++) {
        memset(sums, 0, vertices_per_side * sizeof(float));
        memset(counts, 0, vertices_per_side * sizeof(int));
        for (int domain_row = row * cells_per_vertex + 1; domain_row <= (row + 1) * cells_per_vertex; domain_row++) {
            const int grid_row = domain_row + simulation->first_row, first_cell = grid_row * stride + first_column; // the columns start at 1
            const Real* u = simulation->fields.displacement + first_cell;
            if (task->quantity == QUANTITY_ENERGY) {
                // Half of the energy of each flux belongs to each of its two cells. What is
                // stored in the boundaries is not included
                const Real* v = simulation->fields.velocity + first_cell;
                const double* mass = simulation->mass + first_cell;
                const int lower_row = simulation->is_periodic[1] && grid_row == 1 ? n : grid_row - 1;
                const int upper_row = simulation->is_periodic[1] && grid_row == n ? 1 : grid_row + 1;
                const Real* below = simulation->fields.displacement + lower_row * stride + first_column;
                const Real* above = simulation->fields.displacement + upper_row * stride + first_column;
                const int before_first = simulation->is_periodic[0] ? n : 0, after_last = simulation->is_periodic[0] ? 1 : n + 1;
                for (int j = simulation->row_first_run[grid_row]; j < simulation->row_first_run[grid_row + 1]; j++) {
                    const RegularRun* run = &simulation->regular_runs[j];
                    const int first = run->first_cell - first_cell;
                    const float density = (float)mass[first], coefficient = 0.5f * (float)run->coefficient;
                    const int last = first + run->cell_count - 1;
                    for (int i = first; i <= last; i++) {
                        const float left = (float)(u[i - 1] - u[i]), right = (float)(u[i + 1] - u[i]);
                        const float bottom = (float)(below[i] - u[i]), top = (float)(above[i] - u[i]), velocity = (float)v[i];
                        values[i] = 0.5f * density * (velocity * velocity + coefficient * (left * left + right * right + bottom * bottom + top * top));
                    }
                    // The ones with a neighbor at the other side of the domain
                    const int edge_cells[2] = {1, n}, neighbors_across[2] = {n, 1};
                    for (int k = 0; k < 2 && simulation->is_periodic[0]; k++) {
                        const int i = edge_cells[k];
                        if (i < first || i > last) continue;
                        const int inner = k == 0 ? i + 1 : i - 1;
                        const float side = (float)(u[neighbors_across[k]] - u[i]), other_side = (float)(u[inner] - u[i]);
                        const float bottom = (float)(below[i] - u[i]), top = (float)(above[i] - u[i]), velocity = (float)v[i];
                        values[i] = 0.5f * density * (velocity * velocity + coefficient * (side * side + other_side * other_side + bottom * bottom + top * top));
                    }
                }
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_first_irregular[grid_row + 1]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const int i = irregular->cell - first_cell;
                    const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                    const Real neighbors[4] = {u[left], u[right], below[i], above[i]};
                    const Real corners[4] = {below[left], below[right], above[left], above[right]};
                    double sum = 0.0;
                    for (int k = 0; k < 4; k++) {
                        const double difference = neighbors[k] - u[i], corner_difference = corners[k] - u[i];
                        sum += irregular->neighbor_coefficients[k] * difference * difference + irregular->corner_coefficients[k] * corner_difference * corner_difference;
                    }
                    // The mass of a cut cell is not its density, the one of a neighbor is closer.
                    // Dividing also the fluxes by the mass would give huge values in tiny cells
                    double density = mass[i];
                    const int neighbor_cells[4] = {i - 1, i + 1, i - stride, i + stride};
                    for (int neighbor : neighbor_cells) density = fmax(density, simulation->mass[first_cell + neighbor]);
                    values[i] = (float)fmax(0.5 * density * v[i] * v[i] + 0.25 * mass[i] * sum, 0.0);
                }
            }
            const uint8_t* has_fluid = simulation->has_fluid + first_cell;
            const uint8_t* center_is_solid = simulation->center_is_solid + first_cell;
            for (int column = 0, i = 1; column < vertices_per_side; column++) {
                for (int j = 0; j < cells_per_vertex; j++, i++) {
                    if (!has_fluid[i] || center_is_solid[i]) continue;
                    sums[column] += task->quantity == QUANTITY_ENERGY ? values[i] : (float)(u[i] * u[i]);
                    counts[column]++;
                }
            }
        }
        float* averages = task->averages + (size_t)row * vertices_per_side;
        float* vertices = task->vertices + (size_t)row * vertices_per_side;
        for (int column = 0; column < vertices_per_side; column++) {
            float value = task->solid_value;
            if (2 * counts[column] >= cells_per_vertex * cells_per_vertex) {
                value = sums[column] / (float)counts[column];
                if (task->quantity == QUANTITY_ENERGY) {
                    averages[column] = value;
                } else {
                    if (task->average_weight < 1.0f) value = averages[column] + task->average_weight * (value - averages[column]);
                    averages[column] = value;
                    value = task->quantity == QUANTITY_INTENSITY ? 2.0f * value : sqrtf(2.0f * value);
                }
                max_value = value > max_value ? value : max_value;
            }
            vertices[column] = value;
        }
    }
    task->max_values[thread_index] = max_value;
}

float simulationWriteQuantity(const Simulation* simulation, ThreadPool* pool, int thread_count, Quantity quantity, float* averages, float average_weight,
                              float* vertices, int vertices_per_side, float solid_value) {
    WriteQuantityTask task = {simulation, quantity, averages, average_weight, vertices, vertices_per_side, solid_value, {}};
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
    float max_value = 0.0f;
    for (float value : task.max_values) max_value = fmaxf(max_value, value);
    return max_value;
}

struct AverageFlowTask {
    const Simulation* simulation;
    float* flows;
    float average_weight;
    float* vertices;
    int vertices_per_side;
    float solid_value;
    float max_values[MAX_THREADS];
};

static void averageFlowTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    AverageFlowTask* task = (AverageFlowTask*)data;
    const Simulation* simulation = task->simulation;
    const int vertices_per_side = task->vertices_per_side, n = simulation->cells_per_side, stride = simulation->stride;
    const int cells_per_vertex = n / vertices_per_side, first_column = simulation->first_column;
    const int first_row = vertices_per_side * thread_index / thread_count, last_row = vertices_per_side * (thread_index + 1) / thread_count;
    const float cells_in_vertex = (float)(cells_per_vertex * cells_per_vertex);
    float max_value = 0.0f;
    float flows_x[MAX_CELLS_PER_SIDE + 2], flows_y[MAX_CELLS_PER_SIDE + 2], sums_x[MAX_CELLS_PER_SIDE], sums_y[MAX_CELLS_PER_SIDE];
    int counts[MAX_CELLS_PER_SIDE];
    for (int row = first_row; row < last_row; row++) {
        memset(sums_x, 0, vertices_per_side * sizeof(float));
        memset(sums_y, 0, vertices_per_side * sizeof(float));
        memset(counts, 0, vertices_per_side * sizeof(int));
        for (int domain_row = row * cells_per_vertex + 1; domain_row <= (row + 1) * cells_per_vertex; domain_row++) {
            const int grid_row = domain_row + simulation->first_row, first_cell = grid_row * stride + first_column; // the columns start at 1
            const int lower_row = simulation->is_periodic[1] && grid_row == 1 ? n : grid_row - 1;
            const int upper_row = simulation->is_periodic[1] && grid_row == n ? 1 : grid_row + 1;
            const int before_first = simulation->is_periodic[0] ? n : 0, after_last = simulation->is_periodic[0] ? 1 : n + 1;
            const int lower = (lower_row - grid_row) * stride, upper = (upper_row - grid_row) * stride;
            const Real *u = simulation->fields.displacement + first_cell, *v = simulation->fields.velocity + first_cell;
            const double* mass = simulation->mass + first_cell;
            memset(flows_x, 0, (n + 2) * sizeof(float));
            memset(flows_y, 0, (n + 2) * sizeof(float));
            // With the energy of simulationWriteQuantity, a cell gives k * (u - u') * (v + v') / 2 to each neighbor,
            // where k is the coefficient of the flux by the mass. Half of the way is in each cell
            for (int j = simulation->row_first_run[grid_row]; j < simulation->row_first_run[grid_row + 1]; j++) {
                const RegularRun* run = &simulation->regular_runs[j];
                const int first = run->first_cell - first_cell, last = first + run->cell_count - 1;
                const float factor = (float)(0.25 * simulation->cell_size * mass[first] * run->coefficient);
                for (int i = first; i <= last; i++) {
                    flows_x[i] = factor * (float)((u[i] - u[i + 1]) * (v[i] + v[i + 1]) - (u[i] - u[i - 1]) * (v[i] + v[i - 1]));
                    flows_y[i] = factor * (float)((u[i] - u[i + upper]) * (v[i] + v[i + upper]) - (u[i] - u[i + lower]) * (v[i] + v[i + lower]));
                }
                // The ones with a neighbor at the other side of the domain
                for (int i = 1; i <= n && simulation->is_periodic[0]; i += n - 1) {
                    if (i < first || i > last) continue;
                    const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                    flows_x[i] = factor * (float)((u[i] - u[right]) * (v[i] + v[right]) - (u[i] - u[left]) * (v[i] + v[left]));
                }
            }
            for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_first_irregular[grid_row + 1]; j++) {
                const IrregularCell* irregular = &simulation->irregular_cells[j];
                const int i = irregular->cell - first_cell;
                const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                const int neighbors[4] = {left, right, i + lower, i + upper}, corners[4] = {left + lower, right + lower, left + upper, right + upper};
                double powers[4], corner_powers[4];
                for (int k = 0; k < 4; k++) {
                    powers[k] = irregular->neighbor_coefficients[k] * (u[i] - u[neighbors[k]]) * (v[i] + v[neighbors[k]]);
                    corner_powers[k] = irregular->corner_coefficients[k] * (u[i] - u[corners[k]]) * (v[i] + v[corners[k]]);
                }
                const double factor = 0.25 * simulation->cell_size * mass[i];
                flows_x[i] = (float)(factor * (powers[1] - powers[0] + corner_powers[1] + corner_powers[3] - corner_powers[0] - corner_powers[2]));
                flows_y[i] = (float)(factor * (powers[3] - powers[2] + corner_powers[2] + corner_powers[3] - corner_powers[0] - corner_powers[1]));
            }
            const uint8_t* has_fluid = simulation->has_fluid + first_cell;
            const uint8_t* center_is_solid = simulation->center_is_solid + first_cell;
            for (int column = 0, i = 1; column < vertices_per_side; column++) {
                for (int j = 0; j < cells_per_vertex; j++, i++) {
                    sums_x[column] += flows_x[i];
                    sums_y[column] += flows_y[i];
                    counts[column] += has_fluid[i] && !center_is_solid[i];
                }
            }
        }
        float* flows = task->flows + 2 * (size_t)row * vertices_per_side;
        float* vertices = task->vertices ? task->vertices + (size_t)row * vertices_per_side : nullptr;
        for (int column = 0; column < vertices_per_side; column++) {
            float x = sums_x[column] / cells_in_vertex, y = sums_y[column] / cells_in_vertex;
            if (task->average_weight < 1.0f) {
                x = flows[2 * column] + task->average_weight * (x - flows[2 * column]);
                y = flows[2 * column + 1] + task->average_weight * (y - flows[2 * column + 1]);
            }
            flows[2 * column] = x;
            flows[2 * column + 1] = y;
            if (!vertices) continue;
            const bool is_solid = 2 * counts[column] < cells_per_vertex * cells_per_vertex;
            const float strength = sqrtf(x * x + y * y);
            vertices[column] = is_solid ? task->solid_value : strength;
            if (!is_solid && strength > max_value) max_value = strength;
        }
    }
    task->max_values[thread_index] = max_value;
}

float simulationAverageFlow(const Simulation* simulation, ThreadPool* pool, int thread_count, float* flows, float average_weight,
                            float* vertices, int vertices_per_side, float solid_value) {
    AverageFlowTask task = {simulation, flows, average_weight, vertices, vertices_per_side, solid_value, {}};
    threadPoolRun(pool, thread_count, averageFlowTask, &task);
    float max_value = 0.0f;
    for (float value : task.max_values) max_value = fmaxf(max_value, value);
    return max_value;
}

int simulationBoundaryVertices(const Simulation* simulation, MemoryArena* scratch, int vertices_per_side, int* vertices, Vector2* offsets) {
    const size_t scratch_start = scratch->used;
    const int cells_per_vertex = simulation->cells_per_side / vertices_per_side;
    int* positions = memoryArenaPushArray<int>(scratch, (size_t)vertices_per_side * vertices_per_side); // in the result, plus 1
    int* counts = memoryArenaPushArrayUncleared<int>(scratch, simulation->boundary_point_count);
    int vertex_count = 0;
    for (int i = 0; i < simulation->boundary_point_count; i++) {
        const BoundaryPoint* point = &simulation->boundary_points[i];
        const int column = point->cell % simulation->cells_per_side, row = point->cell / simulation->cells_per_side;
        const int vertex = row / cells_per_vertex * vertices_per_side + column / cells_per_vertex;
        if (positions[vertex] == 0) {
            vertices[vertex_count] = vertex;
            offsets[vertex_count] = {};
            counts[vertex_count] = 0;
            positions[vertex] = ++vertex_count;
        }
        const int position = positions[vertex] - 1;
        offsets[position].x += (column % cells_per_vertex + 0.5 + point->x) / cells_per_vertex - 0.5;
        offsets[position].y += (row % cells_per_vertex + 0.5 + point->y) / cells_per_vertex - 0.5;
        counts[position]++;
    }
    for (int i = 0; i < vertex_count; i++) offsets[i] = {offsets[i].x / counts[i], offsets[i].y / counts[i]};
    scratch->used = scratch_start;
    return vertex_count;
}
