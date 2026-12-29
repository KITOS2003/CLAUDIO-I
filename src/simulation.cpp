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

// Rows of the temporaries of the time step, for each field
static const int BUFFERED_STAGES = 4; // the inputs of stages 1, 2 and 3, and the result
static const int RING_ROWS = 4;  // per thread, a power of two
static const int LIMIT_ROWS = 8; // per limit between two bands, half at each side
static const int MIN_STREAMING_THREADS = 5; // less can't use all the bandwidth of the memory
static const int MIN_BAND_ROWS = LIMIT_ROWS; // so that two limits never share rows

// Columns that a block leaves to the next one, for each row and field: two of the
// inputs of stages 1, 2 and 3, and three of the result. In whole cache lines.
static const int BLOCK_EDGE_INPUTS = 2;
static const int BLOCK_EDGE_RESULTS = 3;
static const int BLOCK_EDGE_STRIDE = 32;
static const int MIN_BLOCK_COLUMNS = 16;

size_t simulationArenaSize(int cells_per_side, int max_thread_count) {
    size_t cells = (size_t)(cells_per_side + 2) * (cells_per_side + 2);
    size_t row_buffers = (size_t)max_thread_count * BUFFERED_STAGES * 2 * (RING_ROWS + LIMIT_ROWS) * (cells_per_side + 32) * sizeof(Real);
    row_buffers += (size_t)(cells_per_side + 2) * BLOCK_EDGE_STRIDE * sizeof(Real);
    return row_buffers + cells * (4 * sizeof(Real) + sizeof(double) + 2 + sizeof(IrregularCell) + sizeof(RegularRun) + sizeof(CellRun) + sizeof(BoundarySource)
        + BEAM_VALUES_PER_CELL * sizeof(Real)) + cells / CELLS_PER_BEAM_RUN * sizeof(BeamRun) + 1024 * 1024;
}

size_t simulationScratchSize(int cells_per_side) {
    size_t cells = (size_t)(cells_per_side + 2) * (cells_per_side + 2);
    return cells * 232 + 256 * 1024 * 1024; // the second part is for the curves, that can have many copies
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
    double* spare_mass; // only in cells with fluid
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
    const int stride = simulation->stride;
    const int rows_per_group = 8;
    int first_row, last_row;

    while (threadPoolNextItems(&task->next_cleared, stride, rows_per_group, &first_row, &last_row)) {
        const size_t first = (size_t)first_row * stride, count = (size_t)(last_row - first_row) * stride;
        SimulationFields* all_fields[] = {&simulation->fields, &simulation->next_fields};
        for (SimulationFields* fields : all_fields) {
            memset(fields->displacement + first, 0, count * sizeof(Real));
            memset(fields->velocity + first, 0, count * sizeof(Real));
        }
        memset(simulation->mass + first, 0, count * sizeof(double));
        memset(simulation->has_fluid + first, 0, count);
        memcpy(simulation->center_is_solid + first, cells->center_is_solid + first, count);
        memset(states + first, 0, count);
        memset(is_irregular + first, 0, count);
        for (size_t i = first; i < first + count; i++) main_conditions[i] = -1;
    }
    threadPoolBarrier(pool);

    // Classify the cells
    while (threadPoolNextItems(&task->next_classified, n, rows_per_group, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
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
                simulation->has_fluid[cell] = !is_eliminated;
            }
        }
    }
    threadPoolBarrier(pool);

    // Mass. Cut cells can have little mass compared with their fluxes, which
    // would require a tiny time step. In that case they take some mass from their
    // neighbors. The total is conserved, so the error is of second order. Next to
    // a Dirichlet boundary mass has little effect and can simply be added.
    double* mass = simulation->mass;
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
                double available = 0.0;
                for (int i = 0; i < 4; i++) {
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
            int run_count = 0, irregular_count = 0, source_count = 0, fluid_run_count = 0;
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
            // Row 0 of the grid is row 1 of the arrays. The last one is only a total
            if (row + 2 <= n + 1) {
                simulation->row_first_run[row + 2] = run_count;
                simulation->row_first_irregular[row + 2] = irregular_count;
                simulation->row_first_fluid_run[row + 2] = fluid_run_count;
                task->row_first_source[row + 2] = source_count;
            }
        }
    }
    threadPoolBarrier(pool);
    if (thread_index == 0) {
        int* all_first[] = {simulation->row_first_run, simulation->row_first_irregular, simulation->row_first_fluid_run, task->row_first_source};
        for (int* row_first : all_first) {
            for (int row = 2; row <= n + 1; row++) row_first[row] += row_first[row - 1];
        }
        simulation->regular_run_count = simulation->row_first_run[n + 1];
        simulation->irregular_cell_count = simulation->row_first_irregular[n + 1];
        simulation->fluid_run_count = simulation->row_first_fluid_run[n + 1];
        simulation->source_count = task->row_first_source[n + 1];
        simulation->regular_runs = memoryArenaPushArray<RegularRun>(task->arena, simulation->regular_run_count);
        simulation->irregular_cells = memoryArenaPushArray<IrregularCell>(task->arena, simulation->irregular_cell_count);
        simulation->sources = memoryArenaPushArray<BoundarySource>(task->arena, simulation->source_count);
        simulation->fluid_runs = memoryArenaPushArray<CellRun>(task->arena, simulation->fluid_run_count);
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
            RegularRun* regular_run = simulation->regular_runs + simulation->row_first_run[row + 1] - 1;
            CellRun* fluid_run = simulation->fluid_runs + simulation->row_first_fluid_run[row + 1] - 1;
            IrregularCell* irregular = simulation->irregular_cells + simulation->row_first_irregular[row + 1];
            int source_index = task->row_first_source[row + 1];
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
                if (states[cell - 1] != CELL_FLUID) (++fluid_run)->first_cell = cell;
                fluid_run->cell_count++;

                const double x = -1.0 + (column + 0.5) * simulation->cell_size;
                for (int i = 0; i < near_count; i++) {
                    const Pulse* pulse = &scene->pulses[near_pulses[i].pulse];
                    const double dx = x - near_pulses[i].center.x, dy = y - near_pulses[i].center.y;
                    if (fabs(dx) > max_distance * pulse->radius) continue;
                    simulation->fields.displacement[cell] += pulse->height * exp(-(dx * dx + dy * dy) / (pulse->radius * pulse->radius));
                }

                if (!is_irregular[cell]) {
                    bool continues_run = states[cell - 1] == CELL_FLUID && !is_irregular[cell - 1] && task->media[cell - 1] == task->media[cell];
                    if (!continues_run) *++regular_run = {cell, 0, (Real)(simulation->regular_coefficient / task->densities[task->media[cell]])};
                    regular_run->cell_count++;
                    continue;
                }

                CellFluxes fluxes;
                computeCellFluxes(&fluxes, scene, cells, states, main_conditions, column, row);
                double mass = simulation->mass[cell];
                double factor = stiffness_factor / mass;
                double diagonal = fluxes.diagonal * factor;
                double damping = scene->damping + fluxes.absorption * scene->wave_speed * inverse_cell_size / mass;
                double row_sum = diagonal;
                irregular->cell = cell;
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
        }
    }
    task->max_stiffness[thread_index] = max_stiffness;
    task->max_damping[thread_index] = max_damping;
}

bool simulationInitialize(Simulation* simulation, MemoryArena* arena, MemoryArena* scratch, ThreadPool* pool, int thread_count,
                          const Scene* scene, int cells_per_side, int max_thread_count, char* error, size_t error_size) {
    if (cells_per_side < MIN_CELLS_PER_SIDE) fatalError("the simulation needs at least %d cells per side", MIN_CELLS_PER_SIDE);
    if (!sceneValidate(scene, error, error_size)) return false;
    const size_t scratch_start = scratch->used;
    const int n = cells_per_side;
    const int stride = n + 2;
    const size_t cell_count = (size_t)stride * stride;

    *simulation = {};
    simulation->cells_per_side = n;
    simulation->stride = stride;
    simulation->cell_size = 2.0 / n;
    simulation->columns_per_block = 16384 / sizeof(Real); // measured, narrower ones are slower in the grids that fit
    simulation->uses_avx2 = __builtin_cpu_supports("avx2");
    {
        // Measured: streaming is faster when the start and the result of a step are
        // somewhat bigger than the cache
        size_t cache_size = lastLevelCacheSize();
        if (cache_size == 0) cache_size = 8 * 1024 * 1024;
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
    simulation->row_buffer_stride = (size_t)(stride + 15) & ~(size_t)15; // whole cache lines
    const size_t row_buffer_size = BUFFERED_STAGES * 2 * simulation->row_buffer_stride * max_thread_count;
    simulation->thread_rows = (Real*)memoryArenaPush(arena, row_buffer_size * RING_ROWS * sizeof(Real), 64);
    simulation->limit_rows = (Real*)memoryArenaPush(arena, row_buffer_size * LIMIT_ROWS * sizeof(Real), 64);
    simulation->block_edges = (Real*)memoryArenaPush(arena, (size_t)stride * BLOCK_EDGE_STRIDE * sizeof(Real), 64);
    simulation->has_fluid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    simulation->center_is_solid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    simulation->mass = memoryArenaPushArrayUncleared<double>(arena, cell_count);

    CutCells* cells = memoryArenaPushArray<CutCells>(scratch, 1);
    if (!cutCellsCompute(cells, scratch, pool, thread_count, scene, n)) {
        snprintf(error, error_size, "the shapes are too complex");
        scratch->used = scratch_start;
        return false;
    }
    simulation->has_slope_jumps = cells->stiffness != nullptr;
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
    task->states = memoryArenaPushArrayUncleared<uint8_t>(scratch, cell_count);
    task->main_conditions = memoryArenaPushArrayUncleared<int>(scratch, cell_count);
    task->is_irregular = memoryArenaPushArrayUncleared<uint8_t>(scratch, cell_count);
    task->spare_mass = memoryArenaPushArrayUncleared<double>(scratch, cell_count);
    task->media = memoryArenaPushArrayUncleared<uint8_t>(scratch, cell_count);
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
    task->row_first_source = memoryArenaPushArray<int>(scratch, n + 2);
    for (int i = 0; i < scene->pulse_count; i++) task->pulse_copy_count += repeaterPlaceCount(&scene->pulses[i].repeater);
    task->near_pulses = memoryArenaPushArray<PulseCopy>(scratch, (size_t)thread_count * task->pulse_copy_count);
    simulation->row_first_fluid_run = memoryArenaPushArray<int>(arena, n + 2);
    simulation->row_first_run = memoryArenaPushArray<int>(arena, n + 2);
    simulation->row_first_irregular = memoryArenaPushArray<int>(arena, n + 2);
    threadPoolRun(pool, thread_count, prepareTask, task);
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
        double max_eigenvalue = 0.5 * max_damping + sqrt(0.25 * max_damping * max_damping + max_stiffness);
        simulation->time_step = (max_damping > 0.0 ? 2.5 : 2.7) / max_eigenvalue;
    }

    // Beams: first count what they need, then write it
    bool has_beams = false;
    for (int i = 0; i < scene->pulse_count; i++) {
        simulation->beam_frequencies[i] = scene->pulses[i].angular_frequency;
        has_beams = has_beams || scene->pulses[i].angular_frequency > 0.0;
    }
    if (has_beams) simulation->row_first_beam_run = memoryArenaPushArray<int>(arena, n + 2);
    for (int pass = 0; pass < 2 && has_beams; pass++) {
        size_t run_count = 0, value_count = 0;
        for (int row = 1; row <= n; row++) {
            simulation->row_first_beam_run[row] = (int)run_count;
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
                            simulation->beam_runs[run_count] = {row * stride + first + 1, last - first + 1, i, (int)value_count};
                            for (int column = first; column <= last; column++) {
                                const double dx = -1.0 + (column + 0.5) * simulation->cell_size - center_x;
                                const double phase = wave_number * (c * dx + s * dy);
                                const double value = simulation->has_fluid[row * stride + column + 1] ? strength * exp(-(a * dx * dx + 2.0 * b * dx * dy + d * dy * dy)) : 0.0;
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
        simulation->row_first_beam_run[n + 1] = (int)run_count;
        if (pass == 1) break;
        if (value_count > BEAM_VALUES_PER_CELL * cell_count || run_count > cell_count / CELLS_PER_BEAM_RUN) {
            snprintf(error, error_size, "there are too many beams, or they are too wide");
            scratch->used = scratch_start;
            return false;
        }
        simulation->beam_runs = memoryArenaPushArray<BeamRun>(arena, run_count);
        simulation->beam_values = memoryArenaPushArrayUncleared<Real>(arena, value_count);
    }
    scratch->used = scratch_start;
    return true;
}

// The four stages of a step are computed in a single pass over the grid, because
// reading the memory of big grids is much slower than computing: when a row of a
// stage is ready, the previous row of the next stage is computed while its data is
// still in the cache.
//
// Every thread has a band of rows. Each stage needs the neighboring rows of the
// previous one, so in a first phase every stage does one row less than the
// previous one at each side of the band. What is missing around the limits between
// bands is computed in a second phase:
//
//     stage 3       1 1 1 1 2 2 2 2 2 2 1 1 1 1
//     stage 2     1 1 1 1 1 1 2 2 2 2 1 1 1 1 1 1
//     stage 1   1 1 1 1 1 1 1 1 2 2 1 1 1 1 1 1 1 1
//     stage 0   1 1 1 1 1 1 1 1 1|1 1 1 1 1 1 1 1 1
//                        band A | band B
//
// Only the start and the result of the step are complete grids. The inputs of
// stages 1, 2 and 3 are needed for three rows at a time, so every thread has a few
// rows for them that it uses again and again without leaving the cache. The rows
// around the limits have to survive until the second phase, where another thread
// may read them, so they are stored apart.
//
// Normally the processor reads from memory what it is going to overwrite. In grids
// that don't fit in the cache that takes a big part of the time, so the result is
// also computed in a few rows, and copied when complete with instructions that
// write directly to memory (streaming). In smaller grids that is slower.
//
// In big grids not even those few rows fit in the cache, so in the first phase bands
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
    bool is_finished;                 // written by thread 0 before a barrier, read by all after it
};

// What a thread needs to compute any row of any stage of a step
struct StepContext {
    const Simulation* simulation;
    double time_step;
    SimulationFields start, result;
    bool is_streaming;
    double boundary_values[4][MAX_BOUNDARY_CONDITIONS];
    Real beam_factors[4][MAX_PULSES][2]; // of the two values of each cell

    int first_row, last_row; // band of the thread, both included
    Real* ring_rows;
    Real* lower_limit_rows; // null if there is no other band there
    Real* upper_limit_rows;
};

// Row of the displacement (field 0) or the velocity (field 1) that a stage reads.
// Stage 4 is the result of the step while it is not complete, when streaming.
// Next to periodic edges, rows can be out of the grid.
static inline Real* stageInputRow(const StepContext* context, int stage, int field, int row) {
    const Simulation* simulation = context->simulation;
    const int n = simulation->cells_per_side;
    if (stage == 0) {
        if (simulation->is_periodic[1]) row = row < 1 ? row + n : row > n ? row - n : row;
        return (field == 0 ? context->start.displacement : context->start.velocity) + row * simulation->stride;
    }
    const int buffer = (stage - 1) * 2 + field;
    const int lower_slot = row - context->first_row + LIMIT_ROWS / 2;
    const int upper_slot = row - context->last_row - 1 + LIMIT_ROWS / 2;
    if (context->lower_limit_rows && lower_slot < LIMIT_ROWS) {
        return context->lower_limit_rows + (buffer * LIMIT_ROWS + lower_slot) * simulation->row_buffer_stride;
    }
    if (context->upper_limit_rows && upper_slot >= 0) {
        return context->upper_limit_rows + (buffer * LIMIT_ROWS + upper_slot) * simulation->row_buffer_stride;
    }
    // Out of the domain there are only zeros
    if (row < 1 || row > n) return context->start.displacement;
    return context->ring_rows + (buffer * RING_ROWS + row % RING_ROWS) * simulation->row_buffer_stride;
}

// Adds the slope of a stage (v, acceleration) to the result of the step, and
// computes the input of the next stage. The first stage initializes the result
// and the last one has no next stage.
static inline __attribute__((always_inline)) void accumulateStage(int i, bool is_first, bool is_last, Real weight, Real next_time, Real acceleration,
                                                                  const Real* __restrict start_u, const Real* __restrict start_v, const Real* __restrict v,
                                                                  Real* __restrict sum_u, Real* __restrict sum_v,
                                                                  Real* __restrict next_u, Real* __restrict next_v) {
    sum_u[i] = (is_first ? start_u[i] : sum_u[i]) + weight * v[i];
    sum_v[i] = (is_first ? start_v[i] : sum_v[i]) + weight * acceleration;
    if (is_last) return;
    next_u[i] = start_u[i] + next_time * v[i];
    next_v[i] = start_v[i] + next_time * acceleration;
}

static inline __attribute__((always_inline)) void computeStageRow(const StepContext* context, int stage, int row, int first_column, int last_column) {
    const Simulation* simulation = context->simulation;
    const int n = simulation->cells_per_side;
    const double stage_weights[4] = {1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0};
    const double next_times[4] = {0.5, 0.5, 1.0, 0.0};
    const Real weight = stage_weights[stage] * context->time_step;
    const Real next_time = next_times[stage] * context->time_step;

    // All of these are indexed by the column, starting at 1
    Real* u = stageInputRow(context, stage, 0, row);
    const Real* v = stageInputRow(context, stage, 1, row);
    const Real* below = stageInputRow(context, stage, 0, row - 1);
    const Real* above = stageInputRow(context, stage, 0, row + 1);
    Real* __restrict next_u = stage < 3 ? stageInputRow(context, stage + 1, 0, row) : nullptr;
    Real* __restrict next_v = stage < 3 ? stageInputRow(context, stage + 1, 1, row) : nullptr;

    const int grid_row = row < 1 ? row + n : row;
    const int first_cell = grid_row * simulation->stride;
    const Real* __restrict start_u = context->start.displacement + first_cell;
    const Real* __restrict start_v = context->start.velocity + first_cell;
    Real* result_u = context->result.displacement + first_cell;
    Real* result_v = context->result.velocity + first_cell;
    Real* __restrict sum_u = context->is_streaming ? stageInputRow(context, 4, 0, row) : result_u;
    Real* __restrict sum_v = context->is_streaming ? stageInputRow(context, 4, 1, row) : result_v;

    // What the previous block computed in this row. Rows around the limits are not
    // reused, they still have it.
    const bool is_reused = !(context->lower_limit_rows && row < context->first_row + LIMIT_ROWS / 2)
        && !(context->upper_limit_rows && row > context->last_row - LIMIT_ROWS / 2);
    const bool has_previous_block = is_reused && first_column > 1;
    const bool has_next_block = is_reused && last_column < n;
    Real* input_edges = simulation->block_edges + (size_t)grid_row * BLOCK_EDGE_STRIDE + stage * 2 * BLOCK_EDGE_INPUTS;
    Real* result_edges = simulation->block_edges + (size_t)grid_row * BLOCK_EDGE_STRIDE + 3 * 2 * BLOCK_EDGE_INPUTS;
    if (has_previous_block && stage < 3) {
        for (int i = 0; i < BLOCK_EDGE_INPUTS; i++) {
            next_u[first_column - BLOCK_EDGE_INPUTS + i] = input_edges[i];
            next_v[first_column - BLOCK_EDGE_INPUTS + i] = input_edges[BLOCK_EDGE_INPUTS + i];
        }
    }
    if (has_previous_block && stage == 0 && context->is_streaming) {
        for (int i = 0; i < BLOCK_EDGE_RESULTS; i++) {
            sum_u[first_column - BLOCK_EDGE_RESULTS + i] = result_edges[i];
            sum_v[first_column - BLOCK_EDGE_RESULTS + i] = result_edges[BLOCK_EDGE_RESULTS + i];
        }
    }

    if (simulation->is_periodic[0]) {
        u[0] = u[n];
        u[n + 1] = u[1];
    }

    const Real damping = simulation->damping;
    for (int run = simulation->row_first_run[grid_row]; run < simulation->row_first_run[grid_row + 1]; run++) {
        const Real coefficient = simulation->regular_runs[run].coefficient;
        const int run_start = simulation->regular_runs[run].first_cell - first_cell;
        const int run_end = run_start + simulation->regular_runs[run].cell_count;
        const int first = run_start > first_column ? run_start : first_column;
        const int last = run_end < last_column + 1 ? run_end : last_column + 1;
        // The same loop for the first, middle and last stages, so that the compiler
        // can vectorize each of them without conditions. It needs to know that what
        // is written never overlaps what is read (ivdep), or it does one cell at a time.
        #define REGULAR_CELLS(is_first, is_last)                                                                                        \
            _Pragma("GCC ivdep")                                                                                                        \
            for (int i = first; i < last; i++) {                                                                                        \
                Real acceleration = coefficient * (u[i - 1] + u[i + 1] + below[i] + above[i] - (Real)4 * u[i]) - damping * v[i];        \
                accumulateStage(i, is_first, is_last, weight, next_time, acceleration, start_u, start_v, v, sum_u, sum_v, next_u, next_v);\
            }
        if (stage == 0) {
            REGULAR_CELLS(true, false)
        } else if (stage < 3) {
            REGULAR_CELLS(false, false)
        } else {
            REGULAR_CELLS(false, true)
        }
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
            // The rows of other threads don't have a copy of the other periodic edge
            const int before = i == 1 && simulation->is_periodic[0] ? n : i - 1, after = i == n && simulation->is_periodic[0] ? 1 : i + 1;
            const Real* corners = irregular->corner_coefficients;
            acceleration += corners[0] * below[before] + corners[1] * below[after] + corners[2] * above[before] + corners[3] * above[after];
        }
        for (int k = 0; k < irregular->source_count; k++) {
            const BoundarySource* source = &simulation->sources[irregular->first_source + k];
            acceleration += source->coefficient * context->boundary_values[stage][source->boundary_condition];
        }
        accumulateStage(i, stage == 0, stage == 3, weight, next_time, acceleration, start_u, start_v, v, sum_u, sum_v, next_u, next_v);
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
            sum_v[i] += weight * acceleration;
            if (stage < 3) next_v[i] += next_time * acceleration;
        }
    }

    if (stage < 3) {
        for (int i = 0; has_next_block && i < BLOCK_EDGE_INPUTS; i++) {
            input_edges[i] = next_u[last_column + 1 - BLOCK_EDGE_INPUTS + i];
            input_edges[BLOCK_EDGE_INPUTS + i] = next_v[last_column + 1 - BLOCK_EDGE_INPUTS + i];
        }
        return;
    }
    if (!context->is_streaming) return;
    // The next columns are not complete, the next block will do it
    for (int i = 0; has_next_block && i < BLOCK_EDGE_RESULTS; i++) {
        result_edges[i] = sum_u[last_column + 1 + i];
        result_edges[BLOCK_EDGE_RESULTS + i] = sum_v[last_column + 1 + i];
    }
    for (int run = simulation->row_first_fluid_run[grid_row]; run < simulation->row_first_fluid_run[grid_row + 1]; run++) {
        const int run_start = simulation->fluid_runs[run].first_cell - first_cell;
        const int run_end = run_start + simulation->fluid_runs[run].cell_count;
        const int first = run_start > first_column ? run_start : first_column;
        const int last = run_end < last_column + 1 ? run_end : last_column + 1;
        for (int field = 0; field < 2; field++) {
            const Real* source = field == 0 ? sum_u : sum_v;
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

static void advanceTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    AdvanceTask* task = (AdvanceTask*)data;
    Simulation* simulation = task->simulation;
    const double time_step = task->time_step;
    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);

    const int first_row = task->band_starts[thread_index], last_row = task->band_starts[thread_index + 1] - 1;
    // Periodic edges are one more limit between bands, the first and the last
    const bool has_lower_limit = thread_index > 0 || simulation->is_periodic[1];
    const bool has_upper_limit = thread_index < thread_count - 1 || simulation->is_periodic[1];

    // Every thread has its own context, and all of them swap the fields in the same way
    StepContext context;
    context.simulation = simulation;
    context.time_step = time_step;
    context.is_streaming = task->is_streaming;
    context.start = simulation->fields;
    context.result = simulation->next_fields;
    context.first_row = first_row;
    context.last_row = last_row;
    {
        const size_t rows_size = BUFFERED_STAGES * 2 * simulation->row_buffer_stride;
        const int upper_limit = (thread_index + 1) % thread_count;
        context.ring_rows = simulation->thread_rows + thread_index * RING_ROWS * rows_size;
        context.lower_limit_rows = has_lower_limit ? simulation->limit_rows + thread_index * LIMIT_ROWS * rows_size : nullptr;
        context.upper_limit_rows = has_upper_limit ? simulation->limit_rows + upper_limit * LIMIT_ROWS * rows_size : nullptr;
    }
    const int n = simulation->cells_per_side;
    int block_count = 1;
    if (!simulation->is_periodic[0]) {
        const int columns_per_block = simulation->columns_per_block > MIN_BLOCK_COLUMNS ? simulation->columns_per_block : MIN_BLOCK_COLUMNS;
        block_count = n > columns_per_block ? (n + columns_per_block / 2) / columns_per_block : 1;
    }
    ComputeStageRowFunction* const compute_stage_row = simulation->uses_avx2 ? computeStageRowAvx2 : computeStageRowSse2;
    double time = simulation->time;

    for (int step = 1;; step++) {
        const double stage_times[4] = {0.0, 0.5, 0.5, 1.0};
        for (int stage = 0; stage < 4; stage++) {
            for (int i = 0; i < simulation->boundary_condition_count; i++) {
                const BoundaryCondition* condition = &simulation->boundary_conditions[i];
                double stage_time = time + stage_times[stage] * time_step;
                context.boundary_values[stage][i] = condition->offset
                    + condition->amplitude * sin(condition->angular_frequency * stage_time + condition->phase * M_PI / 180.0);
            }
            for (int i = 0; i < MAX_PULSES; i++) {
                const double phase = simulation->beam_frequencies[i] * (time + stage_times[stage] * time_step);
                const double growth = fmin(phase / (2.0 * M_PI * BEAM_START_PERIODS), 1.0), envelope = growth * growth * (3.0 - 2.0 * growth);
                context.beam_factors[stage][i][0] = envelope * cos(phase);
                context.beam_factors[stage][i][1] = envelope * sin(phase);
            }
        }

        for (int block = 0; block < block_count; block++) {
            const int block_start = 1 + (int)((int64_t)n * block / block_count), block_end = (int)((int64_t)n * (block + 1) / block_count);
            for (int front = first_row; front <= last_row + 3; front++) {
                for (int stage = 0; stage < 4; stage++) {
                    int row = front - stage;
                    int first = has_lower_limit ? first_row + stage : first_row, last = has_upper_limit ? last_row - stage : last_row;
                    if (row < first || row > last) continue;
                    compute_stage_row(&context, stage, row, block == 0 ? 1 : block_start - stage, block == block_count - 1 ? n : block_end - stage);
                }
            }
        }
        if (task->is_streaming) _mm_sfence(); // streamed data has its own order
        threadPoolBarrier(pool);

        if (has_lower_limit) {
            for (int stage = 1; stage < 4; stage++) {
                for (int row = first_row - stage; row < first_row + stage; row++) compute_stage_row(&context, stage, row, 1, n);
            }
        }
        if (thread_index == 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            double seconds = (double)(now.tv_sec - start_time.tv_sec) + (double)(now.tv_nsec - start_time.tv_nsec) * 1e-9;
            task->step_count = step;
            task->is_finished = step >= task->max_step_count || seconds >= task->max_seconds;
        }
        if (task->is_streaming) _mm_sfence();
        threadPoolBarrier(pool);

        SimulationFields previous_fields = context.start;
        context.start = context.result;
        context.result = previous_fields;
        time += time_step;
        if (task->is_finished) break;
    }

    // The other threads have already passed a barrier after reading these
    if (thread_index != 0) return;
    simulation->fields = context.start;
    simulation->next_fields = context.result;
    simulation->time = time;
}

int simulationAdvance(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds) {
    const int n = simulation->cells_per_side;
    if (thread_count > pool->thread_count) thread_count = pool->thread_count;
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (thread_count > n / MIN_BAND_ROWS) thread_count = n / MIN_BAND_ROWS;
    if (thread_count < 1) thread_count = 1;
    AdvanceTask task = {};
    task.simulation = simulation;
    task.time_step = time_step;
    task.max_step_count = max_step_count;
    task.max_seconds = max_seconds;
    task.is_streaming = n >= simulation->min_streaming_cells && thread_count >= MIN_STREAMING_THREADS;

    // Bands with a similar amount of work
    {
        const double irregular_cost = 4.0, row_cost = 8.0; // relative to a regular cell
        double total_work = n * row_cost + simulation->irregular_cell_count * irregular_cost;
        for (int i = 0; i < simulation->regular_run_count; i++) total_work += simulation->regular_runs[i].cell_count;
        double work = 0.0;
        int row = 1;
        task.band_starts[0] = 1;
        for (int band = 1; band < thread_count; band++) {
            const int min_start = task.band_starts[band - 1] + MIN_BAND_ROWS, max_start = n + 1 - (thread_count - band) * MIN_BAND_ROWS;
            while (row < min_start || (row < max_start && work < total_work * band / thread_count)) {
                work += row_cost + irregular_cost * (simulation->row_first_irregular[row + 1] - simulation->row_first_irregular[row]);
                for (int run = simulation->row_first_run[row]; run < simulation->row_first_run[row + 1]; run++) work += simulation->regular_runs[run].cell_count;
                row++;
            }
            task.band_starts[band] = row;
        }
        task.band_starts[thread_count] = n + 1;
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
                int cell = (row * cells_per_vertex + i + 1) * simulation->stride + column * cells_per_vertex + 1;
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
