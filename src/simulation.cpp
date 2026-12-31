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

// Moving shapes are placed for every two steps, that is twice as fast as doing it in each one and
// as exact while they are slow. The fastest point of a shape, relative to the waves:
static const double MAX_SLOW_SPEED = 0.2;
static const double DRAG_DELAY = 0.03; // of what is dragged, in the time that waves of speed 1 take
// What a moving Neumann boundary adds to a cell is proportional to its velocity, and could make it grow too
// much before the shape is placed again. This limits it with a minimum mass, only small cells reach it
static const double MAX_GROWTH = 4.0; // c / cell_size, divided by the steps of each placement
static const int MAX_UNCOVERED_FRACTION = 8; // of the cells, in a single step

// Length of the source of a beam, in wavelengths. What it sends backwards is
// exp(-(4 pi length)^2 / 2) = 3e-6 times the beam
static const double BEAM_SOURCE_LENGTH = 0.4;
static const double BEAM_START_PERIODS = 3.0; // it grows during this time. A sudden start sends waves everywhere
static const int BEAM_VALUES_PER_CELL = 4; // of the grid, for all the beams. One that covered all of it would need 2
static const int CELLS_PER_BEAM_RUN = 4;

static const double CHARGE_REACH = 4.5;     // in radii. There it is 2e-9 of the center
static const int CHARGE_VALUES_PER_SIDE = 64; // of the grid, for all the charges, in each thread
static const double CHARGE_FADE_DISTANCE = 0.25; // from the absorbing edges, see advanceTask
static const int STEPS_PER_FOLD = 64;      // see foldTrailTask
static const int CHARGE_ROWS = 12;          // see addCharges
static const int CHARGE_MOMENTS = 6;        // start, middle and end of the two steps of a pass
static const int MAX_CHARGES = 256;         // with their copies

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
static const double MAX_LAYER_ABSORPTION = 2.0; // c / cell_size

enum CellState {
    CELL_SOLID,
    CELL_FLUID,
    CELL_ELIMINATED, // mostly solid cell cut by a Dirichlet boundary
};

enum CellKind {
    KIND_SOLID,
    KIND_FULL,  // without any boundary, also in its faces
    KIND_MIXED,
};

struct CellFluxes {
    double neighbors[4]; // indexed by DomainEdge
    double corners[4];   // see IrregularCell
    double diagonal;
    double negative_sum; // of the negative ones of neighbors and corners, without sign
    double absorption;
    double absorbed_mass;
    bool is_fixed; // has a Dirichlet boundary
    // Of the ones that move
    Vector2 wall_velocity; // of Dirichlet boundaries, multiplied by their part of the diagonal
    double growth;         // of Neumann boundaries: area that they leave to the fluid per unit of time, divided by the cell size and multiplied by the density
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
static const int BAND_EDGE_ROWS = MAX_STAGES; // that a band reads from each of its neighbors
static const int MIN_STREAMING_THREADS = 5; // less can't use all the bandwidth of the memory
static const int MIN_BAND_ROWS = 8; // with less, most of the work would be repeated
static_assert(MIN_BAND_ROWS >= BAND_EDGE_ROWS);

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
    row_buffers += (size_t)max_thread_count * 2 * 2 * 2 * BAND_EDGE_ROWS * (side + 30) * sizeof(Real);
    row_buffers += 2 * LAYER_FIELDS * (2 * LAYER_CELLS + PACKED_LAYER_COLUMNS) * side * sizeof(Real) + 4 * side * (6 * sizeof(Real) + 16 * sizeof(LayerSource));
    row_buffers += (size_t)max_thread_count * ((CHARGE_VALUES_PER_SIDE + CHARGE_ROWS) * (side + 30) * sizeof(Real) + MAX_CHARGES * CHARGE_MOMENTS * 64);
    return row_buffers + cells * (4 * sizeof(Real) + sizeof(double) + 2 + sizeof(IrregularCell) + sizeof(RegularRun) + sizeof(CellRun) + sizeof(BoundarySource) + sizeof(BoundaryPoint) + sizeof(Vector2) + 12 * sizeof(Real) + 1
        + BEAM_VALUES_PER_CELL * sizeof(Real)) + cells / CELLS_PER_BEAM_RUN * sizeof(BeamRun) + 1024 * 1024;
}

size_t simulationScratchSize(int cells_per_side) {
    size_t cells = (size_t)(cells_per_side + 2) * (cells_per_side + 2);
    return cells * 290 + 256 * 1024 * 1024; // the second part is for the curves, that can have many copies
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
                              const int* main_surfaces, int column, int row) {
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
        int surface;
        double length, distance;
        Vector2 normal;   // as long as the piece, only in the ones inside of the cell
        Vector2 position; // from the center of the cell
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
            is_inside = is_inside && segment->upper_share >= 0.0;
            is_uniform = is_uniform && fabs(segment->mean * segment->inverse_mean - 1.0) < 1e-9 && fabs(segment->mean / segments[0]->mean - 1.0) < 1e-9;
        }
        double square_stiffness[4][4];
        if (is_uniform || !is_inside || !computeKinkedSquare(square_stiffness, segments[0], segments[1], segments[2], segments[3])) continue;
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
            pieces[piece_count++] = {edge_condition, aperture, 0.5, {}, {}};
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
        int surface = -1;
        if (crossing->first >= 0.0f) {
            distance = is_upper ? crossing->first : 1.0 - crossing->last;
            surface = is_upper ? crossing->first_surface : crossing->last_surface;
        }
        if (surface < 0 || scene->boundary_conditions[surfaceCondition(surface)].type != BOUNDARY_DIRICHLET) surface = main_surfaces[neighbor];
        pieces[piece_count++] = {surface, aperture, distance, {}, {(side == 1) * distance - (side == 0) * distance, (side == 3) * distance - (side == 2) * distance}};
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
            fragments[0].surface = main_surfaces[cell];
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
            if (length < 1e-9 || fragment->surface < 0) continue;
            double distance = (fragment->normal.x * fragment->position_sum.x + fragment->normal.y * fragment->position_sum.y)
                / (length * fragment->weight_sum);
            pieces[piece_count++] = {fragment->surface, length, distance, fragment->normal, {fragment->position_sum.x / fragment->weight_sum, fragment->position_sum.y / fragment->weight_sum}};
        }
    }

    for (int i = 0; i < piece_count; i++) {
        const BoundaryPiece* piece = &pieces[i];
        const int condition_index = surfaceCondition(piece->surface);
        const BoundaryCondition* condition = &scene->boundary_conditions[condition_index];
        double coefficient = 0.0;
        Vector2 velocity = {};
        const int moving_shape = surfaceMovingShape(piece->surface);
        if (moving_shape >= 0) {
            const Placement* placement = &cells->moving->placements[moving_shape];
            const double x = -1.0 + (column + 0.5 + piece->position.x) * 2.0 / n - placement->center.x - placement->offset.x;
            const double y = -1.0 + (row + 0.5 + piece->position.y) * 2.0 / n - placement->center.y - placement->offset.y;
            velocity = {placement->velocity.x - placement->angular_velocity * y, placement->velocity.y + placement->angular_velocity * x};
        }
        if (condition->type == BOUNDARY_DIRICHLET) {
            // Very small distances only pin the cell to the value of the boundary
            double distance = piece->distance > 1e-3 ? piece->distance : 1e-3;
            coefficient = stiffness * piece->length / distance;
            fluxes->diagonal += coefficient;
            fluxes->is_fixed = true;
            fluxes->wall_velocity = {fluxes->wall_velocity.x + coefficient * velocity.x, fluxes->wall_velocity.y + coefficient * velocity.y};
        } else if (condition->type == BOUNDARY_NEUMANN) {
            coefficient = stiffness * piece->length * 2.0 / n; // the value is a slope, measured in the units of the domain
            fluxes->growth += density * (piece->normal.x * velocity.x + piece->normal.y * velocity.y);
        } else if (condition->type == BOUNDARY_ABSORBING) {
            // The flux is proportional to the velocity in the boundary, which is
            // v - distance / c * u_tt. The second term acts as a negative mass.
            fluxes->absorption += piece->length * sqrt(stiffness * density);
            fluxes->absorbed_mass += piece->length * piece->distance * density;
        }
        bool is_homogeneous = condition->offset == 0.0 && condition->amplitude == 0.0;
        if (coefficient != 0.0 && !is_homogeneous) {
            fluxes->sources[fluxes->source_count++] = {condition_index, coefficient};
        }
    }
}

// A charge at some time. Its density in a cell or a face of the grid is the product of two values
struct ChargeMoment {
    int first_column, first_row, count; // of the values
    struct { Real x, y; } push;         // p in its center, multiplied by the size of a cell. See Charge
    const Real *column_centers, *column_faces, *row_centers, *row_faces; // the faces before the ones of the centers
};

struct PulseCopy {
    Vector2 center;
    int pulse;
};

// Cell where a moving shape was, and now there is fluid. Its values come from its neighbors
struct UncoveredCell {
    int cell; // of the grid
    int neighbors[4];
    double fluxes[4], flux_sum;
    double wall_values; // sum of the ones of Dirichlet boundaries by their fluxes
    Vector2 wall_velocity;
    double growth;
    double displacement, velocity;
    double trail_slopes[4]; // to each neighbor
};

// When something moves this is kept, to compute again only what changes. touched_tiles is null the first time
struct PrepareTask {
    Simulation* simulation;
    const uint8_t *traced_tiles, *touched_tiles; // see MovingGeometry
    bool is_moving;
    int steps_per_movement, steps_left; // before moving the shapes again
    int own_steps_per_movement;         // when nothing is dragged
    bool is_resting;                    // nothing will move until something is dragged
    double slowest_speed;               // of the waves in any medium
    Vector2 shifts[MAX_SHAPES], target_shifts[MAX_SHAPES]; // of the shapes that are dragged, at the end of the last movement
    // The ones that the waves push. Their velocities are at the middle of the last movement, that took previous_duration
    uint64_t free_shapes, held_shapes; // the second ones follow their target, as if they were not free
    Vector2 free_velocities[MAX_SHAPES];
    double previous_duration;
    MemoryArena* arena; // of the simulation, only used by thread 0
    const Scene* scene;
    CutCells* cells;

    uint8_t* cell_kinds;   // CellKind
    uint8_t* group_kinds;  // of the cells of each tile in each row. GROUP_MIXED if they need to be computed one by one
    uint8_t* states;
    int* main_surfaces;
    uint8_t* is_irregular;
    uint8_t* media; // index of the density of regular cells
    double densities[MAX_SHAPES + 1]; // different ones, divided by the stiffness, first the one outside of the lenses
    int density_count;
    double min_density;
    double *mass, *spare_mass; // only in cells with fluid. The second one is before sharing it
    double* density; // inside of each cell of the domain, the last time it was computed. Only when a lens moves
    // Of updateDragTask
    double inverse_square_speed;
    Real *drag_momenta, *previous_drag_ratios;
    double* drag_rows; // 6 (cells_per_side + 2) for each thread
    int *drag_next_starts, *drag_next_ends;
    // What the free lenses had of the momentum of the waves in the last movement
    Vector2 lens_momenta[MAX_SHAPES];
    uint64_t measured_shapes;
    double* taken_mass; // what cells without enough mass take from each neighbor, divided by the flux between both and by its spare mass
    int* row_first_source;
    // Only when something moves
    int* row_end_source;
    Vector2* wall_velocities; // of each irregular cell: how much the slope of u accelerates it, for each unit of time since wall_time
    Real* previous_layer; // three rows for each edge
    int* changed_cells; // of the domain, the ones that the last movement has covered or uncovered. In any order
    int changed_cell_count;
    IrregularCell* thread_irregular_cells; // a row for each thread
    BoundarySource* thread_sources;
    UncoveredCell* uncovered_cells;
    PulseCopy* near_pulses; // pulse_copy_count for each thread
    int pulse_copy_count;

    // Rows still to do in each part, see threadPoolNextItems
    int next_cleared, next_cleaned[2], next_kind, next_group, next_classified, next_weighed, next_taking, next_giving, next_counted, next_written;
    double max_stiffness[MAX_THREADS], max_damping[MAX_THREADS];
};

// Computes the equations of all the cells from their geometry, or only of the ones in touched
// tiles. Every part needs the previous one complete, and all of them go by rows.
static void prepareTask(ThreadPool* pool, int thread_index, int, void* data) {
    PrepareTask* task = (PrepareTask*)data;
    Simulation* simulation = task->simulation;
    const Scene* scene = task->scene;
    CutCells* cells = task->cells;
    uint8_t* states = task->states;
    uint8_t* is_irregular = task->is_irregular;
    int* main_surfaces = task->main_surfaces;
    const int n = simulation->cells_per_side;
    const int stride = cells->stride; // of the domain. The indices of the results have the layers too
    const int rows_per_group = TILE_CELLS;
    // Inside of a loop over columns, goes over the groups of cells that are already done
    #define SKIP_DONE_GROUPS if (column % TILE_CELLS == 0 && task->group_kinds[row * tiles_per_side + column / TILE_CELLS] != KIND_MIXED) { column += TILE_CELLS - 1; continue; }
    const uint8_t* kinds = task->cell_kinds;
    #define IS_FAR_FROM_BOUNDARIES (kinds[cell] == KIND_FULL && kinds[cell - 1] == KIND_FULL && kinds[cell + 1] == KIND_FULL && kinds[cell - stride] == KIND_FULL && kinds[cell + stride] == KIND_FULL \
        && (!cells->stiffness || (kinds[cell - stride - 1] == KIND_FULL && kinds[cell - stride + 1] == KIND_FULL && kinds[cell + stride - 1] == KIND_FULL && kinds[cell + stride + 1] == KIND_FULL)))
    // Of the first row of tiles, null if everything has to be computed
    const uint8_t* touched_tiles = task->touched_tiles;
    const int tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    int first, last; // columns to compute
    int first_row, last_row;

    while (!touched_tiles && threadPoolNextItems(&task->next_cleared, simulation->rows + 2, rows_per_group, &first_row, &last_row)) {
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
        memset(task->cell_kinds + first, KIND_MIXED, count);
        for (size_t i = first; i < first + count; i++) main_surfaces[i] = -1;
    }
    threadPoolBarrier(pool);

    // Clean the geometry. Cells with almost no fluid don't have any, and nothing crosses their faces
    while (threadPoolNextItems(&task->next_cleaned[0], n, rows_per_group, &first_row, &last_row)) {
        const uint8_t* row_tiles = task->traced_tiles ? task->traced_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) {
            for (int row = first_row; row < last_row; row++) {
                double *volume = cells->volume + (row + 1) * stride + 1, *cell_mass = cells->mass + (row + 1) * stride + 1;
                for (int column = first; column < last; column++) {
                    if (volume[column] < MIN_CELL_VOLUME) volume[column] = cell_mass[column] = 0.0;
                }
            }
        }
    }
    threadPoolBarrier(pool);
    for (int axis = 0; axis < 2 && thread_index == 0; axis++) {
        const int step = axis == 0 ? 1 : stride, line_step = axis == 0 ? stride : 1;
        for (int line = 1; line <= n && simulation->is_periodic[axis]; line++) {
            double *low = &cells->aperture[axis][line * line_step + step], *high = low + n * step;
            *low = *high = fmin(*low, *high);
        }
    }
    threadPoolBarrier(pool);
    while (threadPoolNextItems(&task->next_cleaned[1], n, rows_per_group, &first_row, &last_row)) {
        const uint8_t* row_tiles = task->traced_tiles ? task->traced_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) {
            for (int row = first_row; row < last_row; row++) {
                for (int column = first; column < last; column++) {
                    const int cell = (row + 1) * stride + column + 1, position[2] = {column, row}, steps[2] = {1, stride};
                    for (int axis = 0; axis < 2; axis++) {
                        // The faces of the edges are the same one if they are periodic
                        const int step = steps[axis], opposite = position[axis] == 0 ? cell + (n - 1) * step : cell - (n - 1) * step;
                        const bool is_first = position[axis] == 0, is_last = position[axis] == n - 1;
                        const bool has_solid = cells->volume[cell] == 0.0 || (is_first ? simulation->is_periodic[axis] && cells->volume[opposite] == 0.0 : cells->volume[cell - step] == 0.0);
                        if (has_solid) cells->aperture[axis][cell] = 0.0;
                        if (is_last && (cells->volume[cell] == 0.0 || (simulation->is_periodic[axis] && cells->volume[opposite] == 0.0))) cells->aperture[axis][cell + step] = 0.0;
                    }
                }
            }
        }
    }
    threadPoolBarrier(pool);

    // Most of the cells are far from everything. They are found in groups, and if they were already the
    // same there is nothing to do
    while (threadPoolNextItems(&task->next_kind, n, rows_per_group, &first_row, &last_row)) {
        const uint8_t* row_tiles = task->traced_tiles ? task->traced_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int row = first_row; row < last_row; row++) {
            for (int column = first; column < last; column++) {
                const int cell = (row + 1) * stride + column + 1;
                const bool is_full = cells->volume[cell] == 1.0 && cells->aperture[0][cell] == 1.0 && cells->aperture[0][cell + 1] == 1.0 && cells->aperture[1][cell] == 1.0 && cells->aperture[1][cell + stride] == 1.0;
                task->cell_kinds[cell] = cells->first_fragment[cell] >= 0 ? KIND_MIXED : is_full && cells->mass[cell] == 1.0 && (!cells->stiffness || cells->stiffness[cell] == 1.0) ? KIND_FULL : cells->volume[cell] == 0.0 ? KIND_SOLID : KIND_MIXED;
            }
        }
    }
    threadPoolBarrier(pool);
    while (threadPoolNextItems(&task->next_group, n, rows_per_group, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            for (int tile = 0; tile < tiles_per_side; tile++) {
                if (touched_tiles && !touched_tiles[first_row / TILE_CELLS * tiles_per_side + tile]) continue;
                const int column = tile * TILE_CELLS, cell = (row + 1) * stride + column + 1, grid_cell = simulationCell(simulation, column, row);
                uint8_t* group_kind = &task->group_kinds[row * tiles_per_side + tile];
                uint8_t kind = KIND_MIXED;
                if (column + TILE_CELLS <= n && task->cell_kinds[cell] != KIND_MIXED) {
                    // With the cells around them
                    uint64_t expected, around[3];
                    memset(&expected, task->cell_kinds[cell], sizeof(expected));
                    for (int i = 0; i < 3; i++) memcpy(&around[i], task->cell_kinds + cell + (i - 1) * stride, sizeof(uint64_t));
                    if (around[0] == expected && around[1] == expected && around[2] == expected && task->cell_kinds[cell - 1] == task->cell_kinds[cell]
                        && task->cell_kinds[cell + TILE_CELLS] == task->cell_kinds[cell]) kind = task->cell_kinds[cell];
                    // If the slope jumps in some lens the equations also have the corners
                    for (int i = -1; i <= 1 && cells->stiffness; i += 2) {
                        if (task->cell_kinds[cell + i * stride - 1] != kind || task->cell_kinds[cell + i * stride + TILE_CELLS] != kind) kind = KIND_MIXED;
                    }
                }
                const bool is_same = touched_tiles && *group_kind == kind;
                *group_kind = kind;
                if (kind == KIND_MIXED || is_same) continue;
                const bool is_full = kind == KIND_FULL;
                for (int i = 0; i < TILE_CELLS && touched_tiles; i++) {
                    if (simulation->has_fluid[grid_cell + i] != is_full) task->changed_cells[__atomic_fetch_add(&task->changed_cell_count, 1, __ATOMIC_RELAXED)] = cell + i;
                }
                memset(simulation->center_is_solid + grid_cell, !is_full, TILE_CELLS);
                memset(simulation->has_fluid + grid_cell, is_full, TILE_CELLS);
                memset(states + cell, is_full ? CELL_FLUID : CELL_SOLID, TILE_CELLS);
                memset(is_irregular + cell, 0, TILE_CELLS);
                memset(task->media + cell, 0, TILE_CELLS);
                for (int i = 0; i < TILE_CELLS; i++) {
                    main_surfaces[cell + i] = -1;
                    task->taken_mass[cell + i] = 0.0;
                    task->mass[cell + i] = is_full;
                    simulation->mass[grid_cell + i] = is_full;
                    task->spare_mass[cell + i] = is_full ? 1.0 - 4.0 * task->min_density / MAX_STIFFNESS_RATIO : 0.0;
                }
            }
        }
    }
    threadPoolBarrier(pool);

    // Classify the cells
    while (threadPoolNextItems(&task->next_classified, n, rows_per_group, &first_row, &last_row)) {
        const uint8_t* row_tiles = touched_tiles ? touched_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int row = first_row; row < last_row; row++) {
            for (int column = first; column < last; column++) {
                SKIP_DONE_GROUPS
                const int cell = (row + 1) * stride + column + 1, grid_cell = simulationCell(simulation, column, row);
                simulation->center_is_solid[grid_cell] = cells->center_is_solid[cell];
                states[cell] = CELL_SOLID;
                main_surfaces[cell] = -1;
                if (IS_FAR_FROM_BOUNDARIES) {
                    states[cell] = CELL_FLUID;
                } else {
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
                            main_surfaces[cell] = fragment->surface;
                        }
                    }
                    const int condition = surfaceCondition(main_surfaces[cell]);
                    bool is_eliminated = cells->center_is_solid[cell] && condition >= 0
                        && scene->boundary_conditions[condition].type == BOUNDARY_DIRICHLET;
                    if (cells->volume[cell] > 0.0) states[cell] = is_eliminated ? CELL_ELIMINATED : CELL_FLUID;
                }
                const bool has_fluid = states[cell] == CELL_FLUID;
                if (touched_tiles && simulation->has_fluid[grid_cell] != has_fluid) task->changed_cells[__atomic_fetch_add(&task->changed_cell_count, 1, __ATOMIC_RELAXED)] = cell;
                simulation->has_fluid[grid_cell] = has_fluid;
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
        const uint8_t* row_tiles = touched_tiles ? touched_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int row = first_row; row < last_row; row++) {
            for (int column = first; column < last; column++) {
                SKIP_DONE_GROUPS
                int cell = (row + 1) * stride + column + 1;
                is_irregular[cell] = false;
                task->taken_mass[cell] = mass[cell] = spare_mass[cell] = 0.0;
                if (states[cell] != CELL_FLUID) continue;
                if (IS_FAR_FROM_BOUNDARIES) {
                    mass[cell] = 1.0;
                    spare_mass[cell] = 1.0 - 4.0 * task->min_density / MAX_STIFFNESS_RATIO;
                    task->media[cell] = 0;
                    continue;
                }
                computeCellFluxes(&fluxes, scene, cells, states, main_surfaces, column, row);
                // The time step is already limited by the fastest medium
                double min_mass = fmax((fluxes.diagonal + fluxes.negative_sum) * task->min_density / MAX_STIFFNESS_RATIO, fluxes.absorption * sqrt(task->min_density) / MAX_ABSORPTION_RATIO);
                min_mass = fmax(min_mass, fabs(fluxes.growth) * sqrt(task->min_density) / (MAX_GROWTH * scene->wave_speed) * task->steps_per_movement);
                mass[cell] = cells->mass[cell] - fluxes.absorbed_mass;
                if (fluxes.is_fixed) mass[cell] = fmax(mass[cell], min_mass);
                spare_mass[cell] = mass[cell] - min_mass;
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
    // Each cell first decides what it needs from all of its neighbors, and then they give it. If
    // several ones ask the same neighbor for more than it has, they share it
    for (int turn = 0; turn < 2; turn++) {
        while (threadPoolNextItems(turn == 0 ? &task->next_taking : &task->next_giving, n, rows_per_group, &first_row, &last_row)) {
            CellFluxes fluxes;
            const uint8_t* row_tiles = touched_tiles ? touched_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
            for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int row = first_row; row < last_row; row++) {
                for (int column = first; column < last; column++) {
                    SKIP_DONE_GROUPS
                    int cell = (row + 1) * stride + column + 1;
                    if (states[cell] != CELL_FLUID) continue;
                    const bool lacks_mass = spare_mass[cell] < 0.0;
                    if (turn == 0 && !lacks_mass) continue;
                    if (turn == 1 && lacks_mass) {
                        mass[cell] -= spare_mass[cell];
                        continue;
                    }
                    const int neighbors[4] = {column > 0 ? cell - 1 : cell - 1 + n, column < n - 1 ? cell + 1 : cell + 1 - n,
                                              row > 0 ? cell - stride : cell + (n - 1) * stride, row < n - 1 ? cell + stride : cell - (n - 1) * stride};
                    if (turn == 1 && task->taken_mass[neighbors[0]] == 0.0 && task->taken_mass[neighbors[1]] == 0.0 && task->taken_mass[neighbors[2]] == 0.0 && task->taken_mass[neighbors[3]] == 0.0) continue;
                    computeCellFluxes(&fluxes, scene, cells, states, main_surfaces, column, row);
                    const bool is_domain_edge[4] = {column == 0, column == n - 1, row == 0, row == n - 1};
                    double available = 0.0, given = 0.0;
                    for (int i = 0; i < 4; i++) {
                        // The cells of the layers have their own mass
                        if (is_domain_edge[i] && scene->boundary_conditions[scene->edge_conditions[i]].type == BOUNDARY_ABSORBING) continue;
                        if (fluxes.neighbors[i] <= 0.0) continue;
                        available += fluxes.neighbors[i] * fmax(spare_mass[neighbors[i]], 0.0);
                        given += fluxes.neighbors[i] * task->taken_mass[neighbors[i]] * spare_mass[cell];
                    }
                    if (turn == 0) {
                        task->taken_mass[cell] = available > -spare_mass[cell] ? -spare_mass[cell] / available : 1.0;
                    } else if (given > 0.0) {
                        mass[cell] -= fmin(given, spare_mass[cell]);
                        is_irregular[cell] = true;
                    }
                }
            }
        }
        threadPoolBarrier(pool);
    }

    // Count what each row has, to know where to write it. Counts are stored in the
    // next row, so that adding them gives where each row starts.
    while (!task->is_moving && threadPoolNextItems(&task->next_counted, n, rows_per_group, &first_row, &last_row)) {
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
                computeCellFluxes(&fluxes, scene, cells, states, main_surfaces, column, row);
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
    if (thread_index == 0 && !touched_tiles) {
        const int rows = simulation->rows, first_top_row = simulation->first_row + n + 1;
        for (int row = 1; row <= rows; row++) {
            if (row <= simulation->first_row || row >= first_top_row) simulation->row_first_fluid_run[row + 1] = 1;
        }
        int* all_first[] = {simulation->row_first_run, simulation->row_first_irregular, simulation->row_first_fluid_run, task->row_first_source};
        for (int* row_first : all_first) {
            // If something moves the number of them changes, and every row has space for one in each cell
            for (int row = 1; row <= rows + 1 && task->is_moving; row++) row_first[row] = (row - 1) * n;
            for (int row = 2; row <= rows + 1 && !task->is_moving; row++) row_first[row] += row_first[row - 1];
        }
        simulation->regular_run_count = simulation->row_first_run[rows + 1];
        simulation->irregular_cell_count = simulation->row_first_irregular[rows + 1];
        simulation->fluid_run_count = simulation->row_first_fluid_run[rows + 1];
        simulation->source_count = task->row_first_source[rows + 1];
        simulation->regular_runs = memoryArenaPushArray<RegularRun>(task->arena, simulation->regular_run_count);
        simulation->irregular_cells = memoryArenaPushArray<IrregularCell>(task->arena, simulation->irregular_cell_count);
        if (task->is_moving) task->wall_velocities = memoryArenaPushArray<Vector2>(task->arena, simulation->irregular_cell_count);
        simulation->sources = memoryArenaPushArray<BoundarySource>(task->arena, simulation->source_count);
        simulation->fluid_runs = memoryArenaPushArray<CellRun>(task->arena, simulation->fluid_run_count);
        for (int row = 1; row <= rows; row++) {
            if (row <= simulation->first_row || row >= first_top_row) simulation->fluid_runs[simulation->row_first_fluid_run[row]] = {row * simulation->stride + 1, simulation->columns};
        }
        if (task->is_moving) {
            int** const all_ends[] = {&simulation->row_end_run, &simulation->row_end_irregular, &simulation->row_end_fluid_run};
            for (int** row_end : all_ends) *row_end = memoryArenaPushArray<int>(task->arena, rows + 2);
            for (int row = 1; row <= rows; row++) {
                const bool is_layer = row <= simulation->first_row || row >= first_top_row;
                simulation->row_end_run[row] = simulation->row_first_run[row];
                simulation->row_end_irregular[row] = simulation->row_first_irregular[row];
                simulation->row_end_fluid_run[row] = simulation->row_first_fluid_run[row] + is_layer;
            }
        } else {
            simulation->row_end_run = simulation->row_first_run + 1;
            simulation->row_end_irregular = simulation->row_first_irregular + 1;
            simulation->row_end_fluid_run = simulation->row_first_fluid_run + 1;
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
        // All of a row with some touched cell is written again. The equations of the others are copied
        const uint8_t* row_tiles = touched_tiles ? touched_tiles + first_row / TILE_CELLS * tiles_per_side : nullptr;
        {
            int tile = 0;
            if (!nextTouchedCells(row_tiles, 1, n, &tile, &first, &last)) continue;
        }
        for (int row = first_row; row < last_row; row++) {
            // Where to write the next one of each
            const int grid_row = row + simulation->first_row + 1, right_layer_columns = simulation->columns - simulation->first_column - n;
            RegularRun* regular_run = simulation->regular_runs + simulation->row_first_run[grid_row] - 1;
            CellRun* fluid_run = simulation->fluid_runs + simulation->row_first_fluid_run[grid_row] - 1;
            IrregularCell* irregular = simulation->irregular_cells + simulation->row_first_irregular[grid_row];
            int source_index = task->row_first_source[grid_row];
            const IrregularCell* previous_irregular = nullptr;
            const BoundarySource* previous_sources = nullptr;
            if (touched_tiles) {
                previous_irregular = task->thread_irregular_cells + (size_t)thread_index * n;
                previous_sources = task->thread_sources + (size_t)thread_index * n;
                const int count = simulation->row_end_irregular[grid_row] - simulation->row_first_irregular[grid_row];
                memcpy(task->thread_irregular_cells + (size_t)thread_index * n, irregular, count * sizeof(IrregularCell));
                memcpy(task->thread_sources + (size_t)thread_index * n, simulation->sources + source_index, (task->row_end_source[grid_row] - source_index) * sizeof(BoundarySource));
            }
            if (simulation->first_column > 0) *++fluid_run = {grid_row * simulation->stride + 1, simulation->first_column};
            // The copies of the pulses that reach this row
            const double y = -1.0 + (row + 0.5) * simulation->cell_size, max_distance = 10.5; // in radii. The exponential is 0 there, with float
            int near_count = 0;
            for (int i = 0; i < scene->pulse_count && !touched_tiles; i++) {
                const Pulse* pulse = &scene->pulses[i];
                for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater) && pulse->angular_frequency == 0.0 && !pulse->is_charge; copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&pulse->repeater, copy, &offset) || fabs(y - (pulse->center.y + offset.y)) > max_distance * pulse->radius) continue;
                    near_pulses[near_count++] = {{pulse->center.x + offset.x, pulse->center.y + offset.y}, i};
                }
            }
            for (int column = 0; column < n; column++) {
                int cell = (row + 1) * stride + column + 1;
                const uint8_t group_kind = touched_tiles && column % TILE_CELLS == 0 ? task->group_kinds[row * tiles_per_side + column / TILE_CELLS] : (uint8_t)KIND_MIXED;
                if (group_kind != KIND_MIXED) {
                    if (group_kind == KIND_FULL) {
                        const int grid_cell = simulationCell(simulation, column, row);
                        if (states[cell - 1] != CELL_FLUID) *++fluid_run = {grid_cell, 0};
                        if (states[cell - 1] != CELL_FLUID || is_irregular[cell - 1] || task->media[cell - 1] != 0) *++regular_run = {grid_cell, 0, (Real)(simulation->regular_coefficient / task->densities[0])};
                        fluid_run->cell_count += TILE_CELLS;
                        regular_run->cell_count += TILE_CELLS;
                    }
                    column += TILE_CELLS - 1;
                    continue;
                }
                const int grid_cell = simulationCell(simulation, column, row);
                simulation->mass[grid_cell] = states[cell] == CELL_FLUID ? task->mass[cell] : 0.0;
                if (states[cell] != CELL_FLUID) continue;
                if (states[cell - 1] != CELL_FLUID) *++fluid_run = {grid_cell, 0};
                fluid_run->cell_count++;

                const double x = -1.0 + (column + 0.5) * simulation->cell_size;
                for (int i = 0; i < near_count; i++) {
                    const Pulse* pulse = &scene->pulses[near_pulses[i].pulse];
                    const double dx = x - near_pulses[i].center.x, dy = y - near_pulses[i].center.y;
                    if (fabs(dx) > max_distance * pulse->radius) continue;
                    (simulation->is_integrated ? simulation->fields.velocity : simulation->fields.displacement)[grid_cell] += pulse->height * exp(-(dx * dx + dy * dy) / (pulse->radius * pulse->radius));
                }

                if (!is_irregular[cell]) {
                    bool continues_run = states[cell - 1] == CELL_FLUID && !is_irregular[cell - 1] && task->media[cell - 1] == task->media[cell];
                    if (!continues_run) *++regular_run = {grid_cell, 0, (Real)(simulation->regular_coefficient / task->densities[task->media[cell]])};
                    regular_run->cell_count++;
                    continue;
                }

                if (row_tiles && !row_tiles[column / TILE_CELLS]) {
                    while (previous_irregular->cell != grid_cell) previous_irregular++;
                    *irregular = *previous_irregular;
                    task->wall_velocities[irregular - simulation->irregular_cells] = {};
                    irregular->first_source = source_index;
                    for (int i = 0; i < irregular->source_count; i++) simulation->sources[source_index++] = previous_sources[previous_irregular->first_source - task->row_first_source[grid_row] + i];
                    irregular++;
                    continue;
                }
                CellFluxes fluxes;
                computeCellFluxes(&fluxes, scene, cells, states, main_surfaces, column, row);
                // There is space for one in each cell of the row, and few cells have any
                if (task->is_moving && source_index + fluxes.source_count > task->row_first_source[grid_row] + n) fluxes.source_count = 0;
                double mass = task->mass[cell];
                double factor = stiffness_factor / mass;
                double diagonal = fluxes.diagonal * factor;
                double damping = scene->damping + (fluxes.absorption * scene->wave_speed + fluxes.growth) * inverse_cell_size / mass;
                double row_sum = diagonal;
                irregular->cell = grid_cell;
                irregular->first_source = source_index;
                irregular->source_count = fluxes.source_count;
                irregular->diagonal = diagonal;
                irregular->damping = damping;
                if (task->is_moving) task->wall_velocities[irregular - simulation->irregular_cells] = {-fluxes.wall_velocity.x * factor, -fluxes.wall_velocity.y * factor};
                irregular->wall_push = 0;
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
                max_damping = fmax(max_damping, damping - fluxes.growth * inverse_cell_size / mass);
            }
            if (right_layer_columns > 0) *++fluid_run = {simulationCell(simulation, n, row), right_layer_columns};
            if (!task->is_moving) continue;
            task->row_end_source[grid_row] = source_index;
            simulation->row_end_run[grid_row] = (int)(regular_run - simulation->regular_runs) + 1;
            simulation->row_end_irregular[grid_row] = (int)(irregular - simulation->irregular_cells);
            simulation->row_end_fluid_run[grid_row] = (int)(fluid_run - simulation->fluid_runs) + 1;
        }
    }
    task->max_stiffness[thread_index] = max_stiffness;
    task->max_damping[thread_index] = max_damping;
    #undef SKIP_DONE_GROUPS
    #undef IS_FAR_FROM_BOUNDARIES
}

// The last cells of the domain, repeated in the layers. has_changed has the edges where some shape has moved,
// indexed by DomainEdge, and it is null the first time
static void computeLayers(PrepareTask* task, const bool* has_changed) {
    Simulation* simulation = task->simulation;
    const Scene* scene = task->scene;
    const CutCells* cells = task->cells;
    const int n = simulation->cells_per_side, stride = cells->stride;
    const int layer_cells[4] = {simulation->first_column, simulation->columns - simulation->first_column - n, simulation->first_row, simulation->rows - simulation->first_row - n};
    const double stiffness_factor = simulation->regular_coefficient;
    double corner_masses[4] = {}; // lower left, lower right, upper left, upper right. Zero if they are solid
    for (int side = 0; side < 4; side++) {
        if (layer_cells[side] == 0 || (has_changed && !has_changed[side])) continue;
        AbsorbingLayer* layer = &simulation->layers[side];
        const int along_axis = side < 2 ? 1 : 0, count = along_axis == 0 ? simulation->columns : simulation->rows;
        const int first_position = 1 + layer_cells[2 * along_axis], sides_along[2] = {2 * along_axis, 2 * along_axis + 1};
        Real** const arrays[] = {&layer->along, &layer->across, &layer->walls, &layer->factors, &layer->dampings};
        if (has_changed) {
            const Real* const previous[3] = {layer->along, layer->across, layer->walls};
            for (int i = 0; i < 3; i++) memcpy(task->previous_layer + (3 * side + i) * (simulation->stride + simulation->rows), previous[i], (count + 2) * sizeof(Real));
        }
        for (Real** array : arrays) {
            if (!has_changed) *array = memoryArenaPushArrayUncleared<Real>(task->arena, count + 2);
            memset(*array, 0, (count + 2) * sizeof(Real));
        }
        if (!has_changed) layer->sources = memoryArenaPushArray<LayerSource>(task->arena, 16 * (size_t)n);
        layer->source_count = 0;
        for (int i = 0; i < n; i++) {
            const int column = side < 2 ? (side == EDGE_LEFT ? 0 : n - 1) : i, row = side < 2 ? i : (side == EDGE_BOTTOM ? 0 : n - 1);
            const int cell = (row + 1) * stride + column + 1, position = first_position + i;
            if (task->states[cell] != CELL_FLUID) continue;
            CellFluxes fluxes;
            computeCellFluxes(&fluxes, scene, cells, task->states, task->main_surfaces, column, row);
            double walls = fluxes.diagonal;
            for (int j = 0; j < 4; j++) {
                walls -= fluxes.neighbors[j] + fluxes.corners[j];
                fluxes.neighbors[j] = fmax(fluxes.neighbors[j], 0.0);
            }
            const double across = fluxes.neighbors[side], along = fluxes.neighbors[sides_along[0]] + fluxes.neighbors[sides_along[1]];
            walls = fmax(walls, 0.0);
            double min_mass = fmax(2.0 * (along + 2.0 * across + walls) * task->min_density / (2.0 * MAX_STIFFNESS_RATIO), fluxes.absorption * sqrt(task->min_density) / MAX_ABSORPTION_RATIO);
            min_mass = fmax(min_mass, fabs(fluxes.growth) * sqrt(task->min_density) / (MAX_GROWTH * scene->wave_speed) * task->steps_per_movement);
            const double mass = fmax(cells->mass[cell] - fluxes.absorbed_mass, min_mass);
            if (mass <= 0.0) continue;
            layer->along[position] = (Real)fluxes.neighbors[sides_along[0]];
            layer->along[position + 1] = (Real)fluxes.neighbors[sides_along[1]];
            layer->across[position] = (Real)across;
            layer->walls[position] = (Real)walls;
            layer->factors[position] = (Real)(stiffness_factor / mass);
            layer->dampings[position] = (Real)(scene->damping + (fluxes.absorption * scene->wave_speed + fluxes.growth) / (simulation->cell_size * mass));
            layer->max_stiffness = fmax(layer->max_stiffness, stiffness_factor / mass * (2.0 * (along + 2.0 * across) + walls));
            for (int j = 0; j < fluxes.source_count; j++) layer->sources[layer->source_count++] = {position, fluxes.sources[j].boundary_condition, fluxes.sources[j].coefficient};
            if (side >= 2 && (i == 0 || i == n - 1)) corner_masses[2 * (side - 2) + (i > 0)] = mass;
        }
        // The other end, if both are the same
        if (simulation->is_periodic[along_axis]) layer->along[1] = layer->along[count + 1] = fmax(layer->along[1], layer->along[count + 1]);
    }
    for (int corner = 0; corner < 4; corner++) {
        const int side_x = corner % 2, side_y = 2 + corner / 2; // EDGE_LEFT or EDGE_RIGHT, EDGE_BOTTOM or EDGE_TOP
        if (layer_cells[side_x] == 0 || layer_cells[side_y] == 0 || (has_changed && !has_changed[side_y]) || corner_masses[corner] == 0.0) continue;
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

    // What the layers add to the fluxes is proportional to the open part of each face, or to the walls. Along the
    // edge it never disappears without a flux, and in a face that has been closed it would push its cells forever
    for (int side = 0; side < 4 && has_changed; side++) {
        if (layer_cells[side] == 0 || !has_changed[side]) continue;
        const AbsorbingLayer* layer = &simulation->layers[side];
        const bool is_horizontal = side >= 2;
        const int count = is_horizontal ? simulation->columns : simulation->rows;
        // By field: in the horizontal layers the faces at the left are the ones along the edge
        const Real* const present[LAYER_FIELDS] = {is_horizontal ? layer->along : layer->across, is_horizontal ? layer->across : layer->along, layer->walls};
        const int previous_rows[LAYER_FIELDS] = {is_horizontal ? 0 : 1, is_horizontal ? 1 : 0, 2};
        for (int field = 0; field < LAYER_FIELDS; field++) {
            const Real* previous = task->previous_layer + (3 * side + previous_rows[field]) * (simulation->stride + simulation->rows);
            Real* fluxes = simulation->fields.layer_fluxes[field];
            for (int position = is_horizontal ? 1 : simulation->first_row + 1; position <= (is_horizontal ? count + 1 : simulation->first_row + n); position++) {
                if (previous[position] == present[field][position]) continue;
                const Real factor = previous[position] > 0 ? present[field][position] / previous[position] : (Real)0;
                for (int i = 0; i <= LAYER_CELLS; i++) {
                    if (is_horizontal && i == LAYER_CELLS) break;
                    const int row = !is_horizontal ? position : side == EDGE_BOTTOM ? i + 1 : simulation->first_row + n + 1 + i;
                    const int column = is_horizontal ? position : side == EDGE_LEFT ? i + 1 : simulation->first_column + n + 1 + i + rightLayerShift(simulation);
                    fluxes[layerRowOffset(simulation, row) + column] *= factor;
                }
            }
        }
    }

    // Which cells have fluid. After a movement, the ones that did not have it start with the values of their neighbors
    // along the edge. They are never far from others that had it: shapes move less than a cell
    Real *u = simulation->fields.displacement, *v = simulation->fields.velocity;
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
            const int position = is_below || is_above ? column : row;
            const bool has_fluid = layer->factors[position] > 0;
            if (!has_changed || simulation->has_fluid[cell] == has_fluid) {
                simulation->has_fluid[cell] = has_fluid;
                continue;
            }
            const bool is_along_row = is_below || is_above;
            const int step = is_along_row ? 1 : simulation->stride, last_position = is_along_row ? simulation->columns : simulation->rows;
            double sums[2] = {};
            int count = 0;
            for (int j = -1; j <= 1 && has_fluid; j += 2) {
                if (position + j < 1 || position + j > last_position || simulation->has_fluid[cell + j * step] != 1) continue;
                sums[0] += u[cell + j * step];
                sums[1] += v[cell + j * step];
                count++;
            }
            u[cell] = count > 0 ? (Real)(sums[0] / count) : (Real)0;
            v[cell] = count > 0 ? (Real)(sums[1] / count) : (Real)0;
            simulation->next_fields.displacement[cell] = simulation->next_fields.velocity[cell] = 0;
            simulation->has_fluid[cell] = has_fluid ? 2 : 0;
        }
    }
    for (int row = 1; row <= simulation->rows && has_changed; row++) {
        for (int column = 1; column <= simulation->columns; column++) {
            const int cell = row * simulation->stride + column;
            if (simulation->has_fluid[cell] == 2) simulation->has_fluid[cell] = 1;
            if (row > simulation->first_row && row <= simulation->first_row + n && column == simulation->first_column) column += n;
        }
    }
}

// Returns how many there are, and only counts them if points is null
static int findBoundaryPoints(const PrepareTask* task, BoundaryPoint* points) {
    const CutCells* cells = task->cells;
    const int n = cells->cells_per_side, stride = cells->stride, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    int count = 0;
    for (int row = 0; row < n; row++) {
        for (int column = 0; column < n; column++) {
            if (column % TILE_CELLS == 0 && task->group_kinds[row * tiles_per_side + column / TILE_CELLS] != KIND_MIXED) {
                column += TILE_CELLS - 1;
                continue;
            }
            // The normals are as long as their fragments
            Vector2 normal = {}, position = {};
            double length_sum = 0.0;
            for (int i = cells->first_fragment[(row + 1) * stride + column + 1]; i >= 0; i = cells->fragments[i].next) {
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
            if (points) {
                const double distance = fmin(fmax((normal.x * position.x + normal.y * position.y) / (norm * length_sum), -0.7), 0.7);
                points[count] = {row * n + column, (float)(normal.x / norm * distance), (float)(normal.y / norm * distance)};
            }
            count++;
        }
    }
    return count;
}

void simulationUpdateBoundaryPoints(Simulation* simulation) {
    if (simulation->preparation) simulation->boundary_point_count = findBoundaryPoints(simulation->preparation, simulation->boundary_points);
}

// The part of the momentum of a cell that comes from the slope of u, see drag_fluxes
static Real slopeMomentum(const Simulation* simulation, int row, int column) {
    const size_t stride = simulation->stride, cell = row * stride + column;
    const Real *left = simulation->drag_fluxes[0], *bottom = simulation->drag_fluxes[1], *u = simulation->fields.displacement;
    const size_t before = simulation->is_periodic[0] && column == 1 ? cell + simulation->columns - 1 : cell - 1;
    const size_t after = simulation->is_periodic[0] && column == simulation->columns ? cell - simulation->columns + 1 : cell + 1;
    const size_t below = simulation->is_periodic[1] && row == 1 ? cell + (simulation->rows - 1) * stride : cell - stride;
    const size_t above = simulation->is_periodic[1] && row == simulation->rows ? cell - (simulation->rows - 1) * stride : cell + stride;
    Real slopes[4] = {u[cell] - u[before], u[after] - u[cell], u[cell] - u[below], u[above] - u[cell]};
    if (simulation->trail[0]) {
        const Real *trail_left = simulation->trail[0] + cell, *trail_bottom = simulation->trail[1] + cell;
        const Real trail_slopes[4] = {trail_left[0], trail_left[1], trail_bottom[0], trail_bottom[stride]};
        for (int i = 0; i < 4; i++) slopes[i] += trail_slopes[i];
    }
    return (Real)0.5 * (left[cell + 1] * slopes[1] + left[cell] * slopes[0] + bottom[cell + stride] * slopes[3] + bottom[cell] * slopes[2]);
}

struct DragTask {
    PrepareTask* preparation;
    bool keeps_momentum;
    int next_row[2];
};

// Before anything changes
static void measureDragTask(ThreadPool*, int, int, void* data) {
    DragTask* task = (DragTask*)data;
    PrepareTask* preparation = task->preparation;
    const Simulation* simulation = preparation->simulation;
    int first_row, last_row;
    while (threadPoolNextItems(&task->next_row[0], simulation->rows, TILE_CELLS, &first_row, &last_row)) {
        for (int row = first_row + 1; row <= last_row; row++) {
            if (simulation->drag_row_ends[row] == 0) continue;
            for (int column = simulation->drag_row_starts[row]; column <= simulation->drag_row_ends[row]; column++) {
                const size_t cell = (size_t)row * simulation->stride + column;
                preparation->previous_drag_ratios[cell] = simulation->drag_ratios[cell];
                preparation->drag_momenta[cell] = slopeMomentum(simulation, row, column);
            }
        }
    }
}

// Computes again what moving lenses drag, where they are now. In each place density * u_t + k (V . grad u) does not change, see
// drag_fluxes, so when a lens arrives the velocity does
static void updateDragTask(ThreadPool* pool, int thread_index, int, void* data) {
    DragTask* task = (DragTask*)data;
    PrepareTask* preparation = task->preparation;
    Simulation* simulation = preparation->simulation;
    const CutCells* cells = preparation->cells;
    const int n = simulation->cells_per_side, stride = simulation->stride, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    Real* v = simulation->fields.velocity;
    int first_row, last_row;
    double* row_values = preparation->drag_rows + (size_t)thread_index * 6 * (n + 2);
    while (threadPoolNextItems(&task->next_row[0], n, TILE_CELLS, &first_row, &last_row)) {
        const int tile_row = first_row / TILE_CELLS;
        int start = n, end = -1; // one tile more at each side
        for (int i = -1; i <= 1; i++) {
            const int other_row = simulation->is_periodic[1] ? (tile_row + i + tiles_per_side) % tiles_per_side : tile_row + i;
            if (other_row < 0 || other_row >= tiles_per_side) continue;
            for (int tile = 0; tile < tiles_per_side; tile++) {
                if (!cells->lens_tiles[other_row * tiles_per_side + tile]) continue;
                start = start < (tile - 1) * TILE_CELLS ? start : (tile - 1) * TILE_CELLS;
                end = end > (tile + 2) * TILE_CELLS - 1 ? end : (tile + 2) * TILE_CELLS - 1;
            }
        }
        if (simulation->is_periodic[0] && end >= 0 && (start < 0 || end >= n)) start = 0, end = n - 1;
        start = start > 0 ? start : 0;
        end = end < n - 1 ? end : n - 1;
        // Where there were some and now there are not, zeros
        int low = start, high = end;
        for (int row = first_row; row < last_row; row++) {
            const int grid_row = row + simulation->first_row + 1;
            preparation->drag_next_starts[grid_row] = start + simulation->first_column + 1;
            preparation->drag_next_ends[grid_row] = end >= 0 ? end + simulation->first_column + 1 : 0;
            if (simulation->drag_row_ends[grid_row] == 0) continue;
            const int previous_start = simulation->drag_row_starts[grid_row] - simulation->first_column - 1, previous_end = simulation->drag_row_ends[grid_row] - simulation->first_column - 1;
            low = low < previous_start ? low : previous_start;
            high = high > previous_end ? high : previous_end;
        }
        // k, k Vx and k Vy of the cells of two rows, from one before the first
        double* values[2][3];
        for (int i = 0; i < 6; i++) values[i / 3][i % 3] = row_values + i * (n + 2) + 1;
        // Each row needs the faces of the next one, and all of them need the row before
        for (int row = first_row - 1; row <= last_row; row++) {
            const int grid_row = row + simulation->first_row + 1;
            for (int i = 0; i < 3; i++) {
                double* swapped = values[0][i];
                values[0][i] = values[1][i];
                values[1][i] = swapped;
            }
            if (row == last_row && row != n) break;
            const int wrapped_row = simulation->is_periodic[1] ? (row + n) % n : row;
            for (int column = low - 1; column <= high + 1; column++) {
                for (int i = 0; i < 3; i++) values[1][i][column] = NAN; // without fluid
                const int wrapped_column = simulation->is_periodic[0] ? (column + n) % n : column;
                if (wrapped_row < 0 || wrapped_row >= n || wrapped_column < 0 || wrapped_column >= n) continue;
                if (!simulation->has_fluid[simulationCell(simulation, wrapped_column, wrapped_row)]) continue;
                const size_t cell = (size_t)(wrapped_row + 1) * cells->stride + wrapped_column + 1;
                for (int i = 0; i < 3; i++) values[1][i][column] = 0.0;
                if (cells->drag_density[cell] == 0.0f) continue;
                const Placement* placement = &cells->moving->placements[cells->moving_lens[cell] - 1];
                const double x = -1.0 + (wrapped_column + 0.5) * simulation->cell_size - placement->center.x - placement->offset.x, y = -1.0 + (wrapped_row + 0.5) * simulation->cell_size - placement->center.y - placement->offset.y;
                const double velocity_x = placement->velocity.x - placement->angular_velocity * y, velocity_y = placement->velocity.y + placement->angular_velocity * x;
                const double k = cells->drag_density[cell] / (1.0 - (velocity_x * velocity_x + velocity_y * velocity_y) * preparation->inverse_square_speed);
                values[1][0][column] = k;
                values[1][1][column] = k * velocity_x;
                values[1][2][column] = k * velocity_y;
            }
            if (row < first_row) continue;
            for (int column = low; column <= high + 1; column++) {
                const size_t cell = (size_t)grid_row * stride + column + simulation->first_column + 1;
                const double *k = values[1][0] + column, *kx = values[1][1] + column, *ky = values[1][2] + column;
                const double *lower_k = values[0][0] + column, *lower_kx = values[0][1] + column, *lower_ky = values[0][2] + column;
                const double face = 0.5 * (kx[0] + kx[-1]) / simulation->cell_size, lower_face = 0.5 * (ky[0] + lower_ky[0]) / simulation->cell_size;
                simulation->drag_fluxes[0][cell] = row == n || isnan(face) ? (Real)0 : (Real)face;
                if (column <= high) simulation->drag_fluxes[1][cell] = isnan(lower_face) ? (Real)0 : (Real)lower_face;
                const double sum = k[0] + k[-1] + lower_k[0] + lower_k[-1], x = kx[0] + kx[-1] + lower_kx[0] + lower_kx[-1], y = ky[0] + ky[-1] + lower_ky[0] + lower_ky[-1];
                const double factor = sum > 0.0 ? 1.0 / (16.0 * sum * simulation->cell_size * simulation->cell_size) : 0.0; // also if it is not a number
                simulation->drag_corners[0][cell] = sum > 0.0 ? (Real)(factor * x * x) : (Real)0;
                simulation->drag_corners[1][cell] = sum > 0.0 ? (Real)(factor * x * y) : (Real)0;
                simulation->drag_corners[2][cell] = sum > 0.0 ? (Real)(factor * y * y) : (Real)0;
                if (row == n || column > high) continue;
                const double mass = cells->mass[(size_t)(row + 1) * cells->stride + column + 1], extra_mass = k[0] - cells->drag_density[(size_t)(row + 1) * cells->stride + column + 1];
                const double ratio = isnan(k[0]) || mass <= 0.0 ? 0.0 : mass / (mass + extra_mass);
                simulation->drag_ratios[cell] = (Real)ratio;
                simulation->drag_inverse_masses[cell] = simulation->mass[cell] > 0.0 ? (Real)(ratio / simulation->mass[cell]) : (Real)0;
            }
        }
    }
    threadPoolBarrier(pool);
    while (threadPoolNextItems(&task->next_row[1], n, TILE_CELLS, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            const int grid_row = row + simulation->first_row + 1;
            const int next_start = preparation->drag_next_starts[grid_row], next_end = preparation->drag_next_ends[grid_row];
            const bool had_some = simulation->drag_row_ends[grid_row] > 0;
            const int first = had_some && simulation->drag_row_starts[grid_row] < next_start ? simulation->drag_row_starts[grid_row] : next_start;
            const int last = had_some && simulation->drag_row_ends[grid_row] > next_end ? simulation->drag_row_ends[grid_row] : next_end;
            for (int i = first; i <= last && task->keeps_momentum; i++) {
                const size_t cell = (size_t)grid_row * stride + i;
                const Real ratio = simulation->drag_ratios[cell];
                if (ratio == 0) continue;
                // Until now there was no drag in the cells that were out of the row
                const bool was_in_row = had_some && i >= simulation->drag_row_starts[grid_row] && i <= simulation->drag_row_ends[grid_row];
                const Real previous_ratio = was_in_row ? preparation->previous_drag_ratios[cell] : (Real)1, previous = was_in_row ? preparation->drag_momenta[cell] : (Real)0;
                if (previous_ratio == 0) continue; // without fluid until now
                v[cell] = ratio / previous_ratio * v[cell] + simulation->drag_inverse_masses[cell] * (previous - slopeMomentum(simulation, grid_row, i));
            }
            simulation->drag_row_starts[grid_row] = next_start;
            simulation->drag_row_ends[grid_row] = next_end;
        }
    }
}

// From the center of a cell to the ones of its four diagonal neighbors, in the order of the corners. Each path goes through the middle
// of the two that follow the faces, so that the slope of any function can go from the trail to the displacement, see foldTrailTask
static inline __attribute__((always_inline)) void trailCornerSlopes(double slopes[4], const Real* left_below, const Real* left, const Real* left_above, const Real* bottom, const Real* top, int i) {
    slopes[0] = -0.5 * ((left_below[i] + left[i]) + (bottom[i - 1] + bottom[i]));
    slopes[1] = 0.5 * ((left_below[i + 1] + left[i + 1]) - (bottom[i] + bottom[i + 1]));
    slopes[2] = 0.5 * ((top[i - 1] + top[i]) - (left_above[i] + left[i]));
    slopes[3] = 0.5 * ((left_above[i + 1] + left[i + 1]) + (top[i] + top[i + 1]));
}

// Where a charge leaves through an absorbing edge its field can't follow it, and that is like a sudden stop. It
// disappears little by little before, and what this sends is much weaker and longer
static double chargePresence(const Simulation* simulation, Vector2 position) {
    double presence = 1.0;
    for (int side = 0; side < 4 && simulation->has_layers; side++) {
        if (simulation->layers[side].factors == nullptr) continue;
        const double coordinate = side < 2 ? position.x : position.y, distance = side % 2 ? 1.0 - coordinate : 1.0 + coordinate;
        const double t = fmin(fmax(distance / CHARGE_FADE_DISTANCE, 0.0), 1.0);
        presence *= t * t * t * (10.0 + t * (6.0 * t - 15.0));
    }
    return presence;
}

// Fluxes between the cells of the domain, relative to the ones of a face outside of the lenses. Each level joins four cells of the
// previous one. All the arrays have one more cell in each side
struct FieldLevel {
    int cells_per_side;
    Real *left, *bottom, *diagonal, *inverse_diagonal; // the diagonal also has what goes to walls with a fixed value
    Real *solution, *source, *residual;
};

struct StillCharge {
    Vector2 position;
    double radius, charge;
};

// A cell next to a wall with a fixed value, and what goes between them
struct StaticWallCell {
    int cell, wall;
    Real flux;
};

struct StaticFieldTask {
    Simulation* simulation;
    const StillCharge* charges;
    int charge_count;
    FieldLevel levels[14];
    int level_count;
    Real *left, *bottom, *diagonal; // the exact fluxes. The ones of the first level have the corners in the faces
    Real *solution, *direction, *product;
    int next_row;
    double* row_sums; // the first one is for the walls
    Real* slopes[2];  // of what is added
    int* walls;       // which one each cell belongs to, from 1. With what is solid behind it. 0 out of them
    int wall_count;
    StaticWallCell* wall_cells;
    int* row_first_wall_cell;
    double *wall_diagonals, *wall_solutions, *wall_residuals, *wall_directions, *wall_products;
    char* cleared_memory;
    size_t cleared_size;
    double tolerance;
    int iteration_count;
};

// Field of a charge in empty space, that also is in the other places where periodic edges repeat it. With both of them periodic
// the total has to be 0, and there is an opposite charge spread everywhere
static Vector2 stillChargeField(const StillCharge* charge, const bool is_periodic[2], double x, double y) {
    const double square_radius = charge->radius * charge->radius;
    double distances[2] = {x - charge->position.x, y - charge->position.y};
    for (int i = 0; i < 2; i++) distances[i] -= is_periodic[i] ? 2.0 * floor(0.5 * distances[i] + 0.5) : 0.0;
    const double square = distances[0] * distances[0] + distances[1] * distances[1];
    if (square < 1e-20) return {};
    const double inside = square < 40.0 * square_radius ? exp(-square / square_radius) : 0.0;
    if (!is_periodic[0] && !is_periodic[1]) {
        const double factor = charge->charge * (1.0 - inside) / (2.0 * M_PI * square);
        return {factor * distances[0], factor * distances[1]};
    }
    // Infinite charges in a row: cot(pi z / 2) / 4. With both edges, some rows
    const int along = is_periodic[0] ? 0 : 1, image_count = is_periodic[0] && is_periodic[1] ? 5 : 0;
    const double sine = sin(0.5 * M_PI * distances[along]), cosine = cos(0.5 * M_PI * distances[along]);
    double field[2] = {};
    for (int image = -image_count; image <= image_count; image++) {
        const double across = 0.5 * M_PI * (distances[1 - along] + 2.0 * image), high_sine = sinh(across), high_cosine = cosh(across);
        const double factor = 0.25 / (high_sine * high_sine + sine * sine);
        field[along] += factor * sine * cosine;
        field[1 - along] += factor * high_sine * high_cosine;
    }
    if (image_count > 0) field[1 - along] -= 0.25 * distances[1 - along];
    for (int i = 0; i < 2; i++) field[i] = charge->charge * (field[i] - inside * distances[i] / (2.0 * M_PI * square));
    return {field[0], field[1]};
}

// Adds what each row has, always in the same order. Then the result does not depend on the threads
static double sumOfRows(ThreadPool* pool, const StaticFieldTask* task) {
    threadPoolBarrier(pool);
    double sum = 0.0;
    for (int row = 0; row <= task->simulation->cells_per_side; row++) sum += task->row_sums[row];
    threadPoolBarrier(pool);
    return sum;
}

// The cells around the domain have the ones of the other side if it is periodic, or zeros. Each thread does it with its rows
static void wrapRows(const Simulation* simulation, Real* values, int n, int first_row, int last_row) {
    const size_t stride = n + 2;
    for (int row = first_row; row <= last_row && simulation->is_periodic[0]; row++) {
        values[row * stride] = values[row * stride + n];
        values[row * stride + n + 1] = values[row * stride + 1];
    }
    if (!simulation->is_periodic[1]) return;
    if (first_row == 1 && last_row >= 1) memcpy(values + (n + 1) * stride, values + stride, stride * sizeof(Real));
    if (last_row == n && first_row <= n) memcpy(values, values + n * stride, stride * sizeof(Real));
}

// The static field of some charges, as the slope of the displacement plus the trail that gives it: E is that slope
// turned by 90 degrees and multiplied by the stiffness. First the one of empty space. With glass or conductors its forces on
// the cells are not zero, and the slope of some displacement compensates them: conjugate gradients with the same equations of the
// simulation, preconditioned by a multigrid cycle. Then nothing moves until the charges do.
//
// Nothing crosses a wall with a fixed value: along it the total slope is 0. First another displacement, only in the cells of the wall, takes
// away the slope between them. If it goes around some charge that can't be, and least squares spread what crosses it. Then each wall has
// one unknown value, such that its total force is 0
static void staticFieldTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    StaticFieldTask* task = (StaticFieldTask*)data;
    Simulation* simulation = task->simulation;
    const int n = simulation->cells_per_side;
    const size_t stride = n + 2, grid_stride = simulation->stride;
    const Real corner_scale = (Real)(1.0 / simulation->regular_coefficient);
    {
        const size_t start = task->cleared_size / 64 * thread_index / thread_count * 64, end = task->cleared_size / 64 * (thread_index + 1) / thread_count * 64;
        memset(task->cleared_memory + start, 0, end - start);
    }
    threadPoolBarrier(pool);
    const bool is_periodic = simulation->is_periodic[0] || simulation->is_periodic[1];
    int first_row, last_row;
    while (threadPoolNextItems(&task->next_row, n + 2, 16, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            const double y = -1.0 + (row - 0.5) * simulation->cell_size, half = 0.5 * simulation->cell_size;
            Real *left = task->slopes[0] + row * stride, *bottom = task->slopes[1] + row * stride;
            for (int i = 0; i < task->charge_count; i++) {
                const StillCharge* charge = &task->charges[i];
                const double scale = 1.0 / sqrt(simulation->regular_coefficient); // the size of a cell by 1 / c
                const double reach = 6.5 * charge->radius + simulation->cell_size, dy = y - charge->position.y;
                // Far from it all the charge is as in its center
                int first = 0, last = n + 1;
                if (!is_periodic) {
                    first = (int)fmin(fmax((charge->position.x - reach + 1.0) / simulation->cell_size, 0.0), n + 2.0);
                    last = fabs(dy) > reach ? first - 1 : (int)fmin(fmax((charge->position.x + reach + 1.0) / simulation->cell_size + 1.0, -1.0), n + 1.0);
                    const double factor = scale * charge->charge / (2.0 * M_PI), start_x = -1.0 - 0.5 * simulation->cell_size - charge->position.x, low = dy - half;
                    for (int part = 0; part < 2; part++) {
                        const int start = part == 0 ? 0 : last + 1 > first ? last + 1 : first, end = part == 0 ? first : n + 2;
                        #pragma GCC ivdep
                        for (int column = start; column < end; column++) {
                            const double x = start_x + column * simulation->cell_size, face_x = x - half;
                            left[column] -= (Real)(factor * dy / (face_x * face_x + dy * dy));
                            bottom[column] += (Real)(factor * x / (x * x + low * low));
                        }
                    }
                }
                for (int column = first; column <= last; column++) {
                    const double x = -1.0 + (column - 0.5) * simulation->cell_size;
                    left[column] -= (Real)(scale * stillChargeField(charge, simulation->is_periodic, x - half, y).y);
                    bottom[column] += (Real)(scale * stillChargeField(charge, simulation->is_periodic, x, y - half).x);
                }
            }
        }
    }
    threadPoolBarrier(pool);
    first_row = 1 + (int)((int64_t)n * thread_index / thread_count);
    last_row = (int)((int64_t)n * (thread_index + 1) / thread_count);
    const int first_wall_row = first_row == 1 ? 0 : first_row, last_wall_row = last_row == n ? n + 1 : last_row; // also the ones out of the domain
    for (int pass = task->wall_count > 0 ? 0 : 1; pass < 2; pass++) {
        const bool is_in_walls = pass == 0;
        // Matrices. The rows that a thread writes are its own, and the last one also the faces after them
        {
            FieldLevel* level = &task->levels[0];
            for (int row = first_wall_row; row <= last_wall_row; row++) {
                Real* const arrays[6] = {task->left, task->bottom, task->diagonal, level->left, level->bottom, level->diagonal};
                for (Real* values : arrays) memset(values + row * stride, 0, stride * sizeof(Real));
                memset(task->solution + row * stride, 0, stride * sizeof(Real));
            }
            threadPoolBarrier(pool);
            for (int row = first_row; row <= last_row && is_in_walls; row++) {
                for (size_t cell = row * stride + 1; cell <= row * stride + n; cell++) {
                    const int wall = task->walls[cell];
                    if (wall == 0) continue;
                    const size_t neighbors[4] = {cell - 1, cell + 1, cell - stride, cell + stride};
                    for (size_t neighbor : neighbors) task->diagonal[cell] += task->walls[neighbor] == wall;
                    task->left[cell] = level->left[cell] = task->walls[cell - 1] == wall;
                    task->bottom[cell] = level->bottom[cell] = task->walls[cell - stride] == wall;
                    if (cell == row * stride + n) task->left[cell + 1] = level->left[cell + 1] = task->walls[cell + 1] == wall;
                    if (row == n) task->bottom[cell + stride] = level->bottom[cell + stride] = task->walls[cell + stride] == wall;
                }
            }
            for (int row = first_row; row <= last_row && !is_in_walls; row++) {
                const int grid_row = row + simulation->first_row;
                const size_t first_cell = grid_row * grid_stride + simulation->first_column;
                Real *left = task->left + row * stride, *bottom = task->bottom + row * stride, *diagonal = task->diagonal + row * stride;
                Real *level_left = level->left + row * stride, *level_bottom = level->bottom + row * stride, *level_diagonal = level->diagonal + row * stride;
                for (int j = simulation->row_first_run[grid_row]; j < simulation->row_end_run[grid_row]; j++) {
                    const RegularRun* run = &simulation->regular_runs[j];
                    const int first = (int)(run->first_cell - first_cell), last = first + run->cell_count - 1;
                    const Real flux = (Real)(simulation->mass[run->first_cell] * run->coefficient) * corner_scale;
                    for (int i = first; i <= last; i++) {
                        left[i] = bottom[i] = level_left[i] = level_bottom[i] = flux;
                        diagonal[i] = 4 * flux;
                        if (row == n) bottom[i + stride] = level_bottom[i + stride] = flux;
                    }
                    if (last == n) left[n + 1] = level_left[n + 1] = flux;
                }
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const int i = (int)(irregular->cell - first_cell);
                    const Real scale = (Real)simulation->mass[irregular->cell] * corner_scale;
                    const Real *neighbors = irregular->neighbor_coefficients, *corners = irregular->corner_coefficients;
                    const Real sides[4] = {corners[0] + corners[2], corners[1] + corners[3], corners[0] + corners[1], corners[2] + corners[3]};
                    Real fluxes[4], level_fluxes[4], wall_flux = irregular->diagonal;
                    for (int k = 0; k < 4; k++) {
                        fluxes[k] = scale * neighbors[k];
                        level_fluxes[k] = scale * fmax(neighbors[k] + (Real)0.5 * sides[k], (Real)0);
                        wall_flux -= neighbors[k] + corners[k];
                    }
                    left[i] = fluxes[EDGE_LEFT];
                    bottom[i] = fluxes[EDGE_BOTTOM];
                    diagonal[i] = scale * irregular->diagonal;
                    level_left[i] = level_fluxes[EDGE_LEFT];
                    level_bottom[i] = level_fluxes[EDGE_BOTTOM];
                    level_diagonal[i] = wall_flux > (Real)1e-5 * irregular->diagonal ? scale * wall_flux : (Real)0; // the rest is added below
                    if (i == n) left[n + 1] = fluxes[EDGE_RIGHT], level_left[n + 1] = level_fluxes[EDGE_RIGHT];
                    if (row == n) bottom[i + stride] = fluxes[EDGE_TOP], level_bottom[i + stride] = level_fluxes[EDGE_TOP];
                }
            }
        }
        threadPoolBarrier(pool);
        for (int l = 0; l < task->level_count; l++) {
            const FieldLevel *level = &task->levels[l], *coarse = &task->levels[l + 1];
            const int side = level->cells_per_side, coarse_side = (side + 1) / 2;
            const size_t level_stride = side + 2, coarse_stride = coarse_side + 2;
            if (l + 1 < task->level_count) {
                // Half of the sum: the distance between the cells is twice as long
                for (int row = 1 + coarse_side * thread_index / thread_count; row <= coarse_side * (thread_index + 1) / thread_count; row++) {
                    for (int i = 1; i <= coarse_side + 1; i++) {
                        const int column = 2 * i - 1 < side + 1 ? 2 * i - 1 : side + 1;
                        const size_t cell = (2 * row - 1) * level_stride + column, above = 2 * row <= side ? level_stride : 0, right = column < side ? 1 : 0;
                        const size_t result = row * coarse_stride + i;
                        coarse->left[result] = (Real)0.5 * (level->left[cell] + (above ? level->left[cell + above] : (Real)0));
                        if (i > coarse_side) continue;
                        coarse->bottom[result] = (Real)0.5 * (level->bottom[cell] + (right ? level->bottom[cell + 1] : (Real)0));
                        coarse->diagonal[result] = (Real)0.5 * (level->diagonal[cell] + (right ? level->diagonal[cell + 1] : (Real)0) + (above ? level->diagonal[cell + above] + (right ? level->diagonal[cell + above + 1] : (Real)0) : (Real)0));
                        if (row < coarse_side) continue;
                        const size_t top = (side + 1) * level_stride + column;
                        coarse->bottom[result + coarse_stride] = (Real)0.5 * (level->bottom[top] + (right ? level->bottom[top + 1] : (Real)0));
                    }
                }
                threadPoolBarrier(pool);
            }
            for (int row = 1 + side * thread_index / thread_count; row <= side * (thread_index + 1) / thread_count; row++) {
                for (size_t cell = row * level_stride + 1; cell <= row * level_stride + side; cell++) {
                    level->diagonal[cell] += level->left[cell] + level->left[cell + 1] + level->bottom[cell] + level->bottom[cell + level_stride];
                    level->inverse_diagonal[cell] = level->diagonal[cell] > 0 ? 1 / level->diagonal[cell] : (Real)0;
                }
            }
            threadPoolBarrier(pool);
        }

        // The forces of the field of empty space, and how strong its fluxes are
        FieldLevel* finest = &task->levels[0];
        Real *residual = finest->source, *preconditioned = finest->solution, *direction = task->direction, *product = task->product, *solution = task->solution;
        for (int row = first_row; row <= last_row; row++) {
            double flux_sum = 0.0;
            const size_t grid_cell = (row + simulation->first_row) * grid_stride + simulation->first_column;
            const Real *slopes_left = task->slopes[0] + row * stride, *slopes_bottom = task->slopes[1] + row * stride;
            const Real *previous_left = simulation->static_slopes[0] + grid_cell, *previous_bottom = simulation->static_slopes[1] + grid_cell;
            const int* walls = task->walls + row * stride;
            const Real *left = task->left + row * stride, *bottom = task->bottom + row * stride;
            for (int i = 1; i <= n; i++) {
                residual[row * stride + i] = left[i + 1] * slopes_left[i + 1] - left[i] * slopes_left[i] + bottom[i + stride] * slopes_bottom[i + stride] - bottom[i] * slopes_bottom[i];
                // Where a wall ends they are not the ones of the field. With the ones that were there before, small changes need less precision
                if (is_in_walls || walls[i] == walls[i - 1]) flux_sum += left[i] * slopes_left[i] * slopes_left[i];
                if (is_in_walls || walls[i] == walls[(ptrdiff_t)i - (ptrdiff_t)stride]) flux_sum += bottom[i] * slopes_bottom[i] * slopes_bottom[i];
                flux_sum += left[i] * previous_left[i] * previous_left[i] + bottom[i] * previous_bottom[i] * previous_bottom[i];
            }
            const int grid_row = row + simulation->first_row;
            for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row] && simulation->has_slope_jumps && !is_in_walls; j++) {
                const IrregularCell* irregular = &simulation->irregular_cells[j];
                const int i = (int)(irregular->cell - grid_cell);
                double slopes[4], sum = 0.0;
                trailCornerSlopes(slopes, slopes_left - stride, slopes_left, slopes_left + stride, slopes_bottom, slopes_bottom + stride, i);
                for (int k = 0; k < 4; k++) sum += irregular->corner_coefficients[k] * slopes[k];
                residual[row * stride + i] += (Real)(simulation->mass[irregular->cell] * corner_scale * sum);
            }
            task->row_sums[row] = flux_sum;
        }
        const int wall_count = is_in_walls ? 0 : task->wall_count;
        if (thread_index == 0) task->row_sums[0] = 0.0;
        const double flux_sum = sumOfRows(pool, task);

        const Real relaxation = (Real)0.8;
        double previous_product = 0.0;
        for (int iteration = 0; iteration < 200 && flux_sum > 0.0; iteration++) {
            // A cycle, from the finest level to the coarsest one and back
            for (int turn = 0; turn < 2 * task->level_count - 1; turn++) {
                const bool goes_down = turn < task->level_count - 1, is_last = turn == task->level_count - 1;
                const FieldLevel* level = &task->levels[goes_down || is_last ? turn : 2 * task->level_count - 2 - turn];
                const int side = level->cells_per_side, level_first = 1 + side * thread_index / thread_count, level_last = side * (thread_index + 1) / thread_count;
                const size_t level_stride = side + 2;
                if (goes_down || is_last) {
                    for (int row = level_first; row <= level_last; row++) {
                        for (size_t cell = row * level_stride + 1; cell <= row * level_stride + side; cell++) level->solution[cell] = relaxation * level->inverse_diagonal[cell] * level->source[cell];
                    }
                } else {
                    const FieldLevel* coarse = level + 1;
                    const size_t coarse_stride = coarse->cells_per_side + 2;
                    for (int row = level_first; row <= level_last; row++) {
                        for (int i = 1; i <= side; i++) level->solution[row * level_stride + i] += coarse->solution[(row + 1) / 2 * coarse_stride + (i + 1) / 2];
                    }
                }
                wrapRows(simulation, level->solution, side, level_first, level_last);
                threadPoolBarrier(pool);
                for (int sweep = 0; sweep < (is_last ? 40 : 1); sweep++) {
                    for (int row = level_first; row <= level_last; row++) {
                        #pragma GCC ivdep
                        for (size_t cell = row * level_stride + 1; cell <= row * level_stride + side; cell++) {
                            const Real* x = level->solution + cell;
                            level->residual[cell] = level->source[cell] - (level->diagonal[cell] * x[0] - level->left[cell] * x[-1] - level->left[cell + 1] * x[1] - level->bottom[cell] * x[-(ptrdiff_t)level_stride] - level->bottom[cell + level_stride] * x[level_stride]);
                        }
                    }
                    threadPoolBarrier(pool);
                    if (goes_down) break;
                    for (int row = level_first; row <= level_last; row++) {
                        for (size_t cell = row * level_stride + 1; cell <= row * level_stride + side; cell++) level->solution[cell] += relaxation * level->inverse_diagonal[cell] * level->residual[cell];
                    }
                    wrapRows(simulation, level->solution, side, level_first, level_last);
                    threadPoolBarrier(pool);
                }
                if (!goes_down) continue;
                const FieldLevel* coarse = level + 1;
                const int coarse_side = coarse->cells_per_side;
                const size_t coarse_stride = coarse_side + 2;
                for (int row = 1 + coarse_side * thread_index / thread_count; row <= coarse_side * (thread_index + 1) / thread_count; row++) {
                    for (int i = 1; i <= coarse_side; i++) {
                        Real sum = 0;
                        for (int k = 0; k < 4; k++) {
                            const int fine_row = 2 * row - 1 + k / 2, column = 2 * i - 1 + k % 2;
                            if (fine_row <= side && column <= side) sum += level->residual[fine_row * level_stride + column];
                        }
                        coarse->source[row * coarse_stride + i] = sum;
                    }
                }
                threadPoolBarrier(pool);
            }
            for (int row = first_row; row <= last_row; row++) {
                double row_sum = 0.0;
                for (size_t cell = row * stride + 1; cell <= row * stride + n; cell++) row_sum += (double)residual[cell] * (double)preconditioned[cell];
                task->row_sums[row] = row_sum;
            }
            if (thread_index == 0) {
                task->row_sums[0] = 0.0;
                for (int i = 1; i <= wall_count; i++) task->row_sums[0] += task->wall_residuals[i] * task->wall_residuals[i] / task->wall_diagonals[i];
            }
            const double sum = sumOfRows(pool, task);
            if (thread_index == 0) task->iteration_count = iteration;
            // Twice the energy of the error, more or less
            if (!(sum > task->tolerance * flux_sum)) break;
            const Real ratio = iteration > 0 ? (Real)(sum / previous_product) : (Real)0;
            previous_product = sum;
            for (int row = first_row; row <= last_row; row++) {
                for (size_t cell = row * stride + 1; cell <= row * stride + n; cell++) direction[cell] = preconditioned[cell] + ratio * direction[cell];
            }
            wrapRows(simulation, direction, n, first_row, last_row);
            for (int i = 1; i <= wall_count && thread_index == 0; i++) task->wall_directions[i] = task->wall_residuals[i] / task->wall_diagonals[i] + (double)ratio * task->wall_directions[i];
            threadPoolBarrier(pool);
            if (thread_index == 0 && wall_count > 0) {
                for (int i = 1; i <= wall_count; i++) task->wall_products[i] = task->wall_diagonals[i] * task->wall_directions[i];
                for (int i = 0; i < task->row_first_wall_cell[n + 1]; i++) task->wall_products[task->wall_cells[i].wall] -= (double)task->wall_cells[i].flux * (double)direction[task->wall_cells[i].cell];
                task->row_sums[0] = 0.0;
                for (int i = 1; i <= wall_count; i++) task->row_sums[0] += task->wall_directions[i] * task->wall_products[i];
            }
            for (int row = first_row; row <= last_row; row++) {
                double row_sum = 0.0;
                const size_t row_start = row * stride;
                #pragma GCC ivdep
                for (size_t cell = row_start + 1; cell <= row_start + n; cell++) {
                    product[cell] = task->diagonal[cell] * direction[cell] - task->left[cell] * direction[cell - 1] - task->left[cell + 1] * direction[cell + 1] - task->bottom[cell] * direction[cell - stride] - task->bottom[cell + stride] * direction[cell + stride];
                }
                const int grid_row = row + simulation->first_row;
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row] && simulation->has_slope_jumps && !is_in_walls; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const size_t cell = row_start + irregular->cell - (grid_row * grid_stride + simulation->first_column);
                    const Real corners[4] = {direction[cell - stride - 1], direction[cell - stride + 1], direction[cell + stride - 1], direction[cell + stride + 1]};
                    for (int k = 0; k < 4; k++) product[cell] -= (Real)simulation->mass[irregular->cell] * corner_scale * irregular->corner_coefficients[k] * corners[k];
                }
                for (int i = wall_count > 0 ? task->row_first_wall_cell[row] : 0; wall_count > 0 && i < task->row_first_wall_cell[row + 1]; i++) {
                    product[task->wall_cells[i].cell] -= task->wall_cells[i].flux * (Real)task->wall_directions[task->wall_cells[i].wall];
                }
                for (size_t cell = row_start + 1; cell <= row_start + n; cell++) row_sum += (double)direction[cell] * (double)product[cell];
                task->row_sums[row] = row_sum;
            }
            const double direction_sum = sumOfRows(pool, task);
            if (!(direction_sum > 0.0)) break;
            const Real length = (Real)(sum / direction_sum);
            for (int row = first_row; row <= last_row; row++) {
                for (size_t cell = row * stride + 1; cell <= row * stride + n; cell++) {
                    solution[cell] += length * direction[cell];
                    residual[cell] -= length * product[cell];
                }
            }
            for (int i = 1; i <= wall_count && thread_index == 0; i++) {
                task->wall_solutions[i] += (double)length * task->wall_directions[i];
                task->wall_residuals[i] -= (double)length * task->wall_products[i];
            }
            threadPoolBarrier(pool);
        }

        // All of it to the slopes. The first and last threads also do the rows out of the domain, that are only used if it is periodic
        wrapRows(simulation, solution, n, first_row, last_row);
        threadPoolBarrier(pool);
        for (int row = first_wall_row; row <= last_wall_row; row++) {
            const bool is_row_out = (row == 0 || row == n + 1) && !simulation->is_periodic[1];
            for (int i = 0; i <= n + 1; i++) {
                const bool is_column_out = (i == 0 || i == n + 1) && !simulation->is_periodic[0];
                const size_t cell = row * stride + i;
                const size_t before = i > 0 ? cell - 1 : cell + n - 1, below = row > 0 ? cell - stride : cell + (n - 1) * stride;
                if (is_row_out || (is_column_out && i == 0)) task->slopes[0][cell] = 0;
                else task->slopes[0][cell] += solution[cell] - solution[before];
                if (is_column_out || (is_row_out && row == 0)) task->slopes[1][cell] = 0;
                else task->slopes[1][cell] += solution[cell] - solution[below];
            }
        }
        threadPoolBarrier(pool);
    }
    for (int row = first_wall_row; row <= last_wall_row; row++) {
        const size_t grid_cell = (row + simulation->first_row) * grid_stride + simulation->first_column;
        for (int i = 0; i <= n + 1; i++) {
            const int wall = task->walls[row * stride + i];
            for (int j = 0; j < 2; j++) simulation->static_slopes[j][grid_cell + i] += task->slopes[j][row * stride + i];
            // From the value of the wall
            if (wall > 0) simulation->static_displacement[grid_cell + i] += task->solution[row * stride + i] - (Real)task->wall_solutions[wall];
        }
    }
}

// Adds the static field of some charges to the one that there is. false if there is not enough memory
static bool addStaticField(Simulation* simulation, ThreadPool* pool, int thread_count, const StillCharge* charges, int charge_count) {
    if (charge_count == 0) return true;
    MemoryArena* scratch = simulation->scratch;
    const int n = simulation->cells_per_side;
    const size_t scratch_start = scratch->used, stride = n + 2, size = stride * stride, kept_count = simulation->irregular_cell_count;
    StaticFieldTask task = {};
    task.simulation = simulation;
    task.charges = charges;
    task.charge_count = charge_count;
    // What is added later where nothing moves is only shown, and it has to be fast
    task.tolerance = simulation->time > 0.0 && !simulation->preparation ? 1e-8 : USES_DOUBLE ? 1e-20 : 1e-11;
    size_t value_count = 8 * size;
    for (int side = n;; side = (side + 1) / 2) {
        task.levels[task.level_count++].cells_per_side = side;
        value_count += 7 * (size_t)(side + 2) * (side + 2);
        if (side <= 8) break;
    }
    task.cleared_size = (value_count * sizeof(Real) + 63) & ~(size_t)63;
    if (memoryArenaAvailable(scratch) < task.cleared_size + 2 * size * sizeof(int) + kept_count * sizeof(StaticWallCell) + 2 * stride * sizeof(double) + 5 * (kept_count + 1) * sizeof(double) + 4096) return false;
    task.cleared_memory = (char*)memoryArenaPushUncleared(scratch, task.cleared_size, 64);
    Real* next_values = (Real*)task.cleared_memory;
    Real** const fine_arrays[8] = {&task.left, &task.bottom, &task.diagonal, &task.solution, &task.direction, &task.product, &task.slopes[0], &task.slopes[1]};
    for (Real** values : fine_arrays) *values = next_values, next_values += size;
    for (int i = 0; i < task.level_count; i++) {
        FieldLevel* level = &task.levels[i];
        Real** const arrays[7] = {&level->left, &level->bottom, &level->diagonal, &level->inverse_diagonal, &level->solution, &level->source, &level->residual};
        for (Real** values : arrays) *values = next_values, next_values += (size_t)(level->cells_per_side + 2) * (level->cells_per_side + 2);
    }
    task.row_sums = memoryArenaPushArray<double>(scratch, stride);
    task.row_first_wall_cell = memoryArenaPushArray<int>(scratch, stride);
    task.walls = memoryArenaPushArray<int>(scratch, size);
    task.wall_cells = memoryArenaPushArrayUncleared<StaticWallCell>(scratch, kept_count);
    int wall_cell_count = 0;
    for (int row = 1; row <= n; row++) {
        const int grid_row = row + simulation->first_row;
        task.row_first_wall_cell[row] = wall_cell_count;
        for (int i = simulation->row_first_irregular[grid_row]; i < simulation->row_end_irregular[grid_row]; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            double flux = irregular->diagonal;
            for (int j = 0; j < 4; j++) flux -= (double)irregular->neighbor_coefficients[j] + (double)irregular->corner_coefficients[j];
            if (flux <= 1e-5 * (double)irregular->diagonal) continue;
            const int cell = (int)(row * stride) + irregular->cell - (grid_row * simulation->stride + simulation->first_column);
            task.wall_cells[wall_cell_count++] = {cell, 0, (Real)(flux * simulation->mass[irregular->cell] / simulation->regular_coefficient)};
        }
    }
    task.row_first_wall_cell[n + 1] = wall_cell_count;
    // The cells next to a wall are joined by the solid ones right behind it. With the same thickness everywhere what crosses it is spread better
    int* stack = memoryArenaPushArrayUncleared<int>(scratch, size);
    for (int i = 0; i < wall_cell_count; i++) {
        const int row = task.wall_cells[i].cell / (int)stride, column = task.wall_cells[i].cell % (int)stride;
        for (int j = 0; j < 25; j++) {
            int x = column + j % 5 - 2, y = row + j / 5 - 2;
            if (simulation->is_periodic[0]) x = x < 1 ? x + n : x > n ? x - n : x;
            if (simulation->is_periodic[1]) y = y < 1 ? y + n : y > n ? y - n : y;
            if (x < 1 || x > n || y < 1 || y > n) continue;
            if (!simulation->has_fluid[simulationCell(simulation, x - 1, y - 1)]) task.walls[y * (int)stride + x] = -1;
        }
        task.walls[task.wall_cells[i].cell] = -1;
    }
    for (int i = 0; i < wall_cell_count; i++) {
        if (task.walls[task.wall_cells[i].cell] == -1) {
            int stack_count = 1;
            stack[0] = task.wall_cells[i].cell;
            task.walls[stack[0]] = ++task.wall_count;
            while (stack_count > 0) {
                const int cell = stack[--stack_count], row = cell / (int)stride, column = cell % (int)stride;
                for (int j = 0; j < 4; j++) {
                    int x = column + (j == 0 ? -1 : j == 1), y = row + (j == 2 ? -1 : j == 3);
                    if (simulation->is_periodic[0]) x = x < 1 ? n : x > n ? 1 : x;
                    if (simulation->is_periodic[1]) y = y < 1 ? n : y > n ? 1 : y;
                    if (x < 1 || x > n || y < 1 || y > n) continue;
                    const int neighbor = y * (int)stride + x;
                    if (task.walls[neighbor] != -1) continue;
                    task.walls[neighbor] = task.wall_count;
                    stack[stack_count++] = neighbor;
                }
            }
        }
        task.wall_cells[i].wall = task.walls[task.wall_cells[i].cell];
    }
    for (int row = 1; row <= n && simulation->is_periodic[0]; row++) {
        task.walls[row * stride] = task.walls[row * stride + n];
        task.walls[row * stride + n + 1] = task.walls[row * stride + 1];
    }
    if (simulation->is_periodic[1]) {
        memcpy(task.walls, task.walls + n * stride, stride * sizeof(int));
        memcpy(task.walls + (n + 1) * stride, task.walls + stride, stride * sizeof(int));
    }
    double** const wall_arrays[5] = {&task.wall_diagonals, &task.wall_solutions, &task.wall_residuals, &task.wall_directions, &task.wall_products};
    for (double** values : wall_arrays) *values = memoryArenaPushArray<double>(scratch, task.wall_count + 1);
    for (int i = 0; i < wall_cell_count; i++) task.wall_diagonals[task.wall_cells[i].wall] += (double)task.wall_cells[i].flux;
    threadPoolRun(pool, thread_count < n ? thread_count : n, staticFieldTask, &task);
    simulation->static_iteration_count = task.iteration_count;
    scratch->used = scratch_start;
    return true;
}

// The static field goes to the trail, so that things that move notice it. The layers can't have static
// fields, and must not see the one that is at their edge
static void includeStaticField(Simulation* simulation) {
    const int n = simulation->cells_per_side, stride = simulation->stride, first_row = simulation->first_row, first_column = simulation->first_column;
    // Next to walls with a fixed value it has to be in the displacement
    Real *u = simulation->fields.displacement, *start_u = simulation->static_displacement;
    for (int row = 1; row <= n; row++) {
        for (int column = 1; column <= n; column++) {
            const int cell = (row + first_row) * stride + column + first_column;
            const Real value = start_u[cell];
            if (!simulation->displacement_is_kept[cell] || value == 0) continue;
            u[cell] += value;
            // The faces at both sides of the grid are the same if it is periodic
            for (int i = 0; i < 9; i++) {
                const int x = column + (i % 3 - 1) * n, y = row + (i / 3 - 1) * n;
                if ((x != column && !simulation->is_periodic[0]) || (y != row && !simulation->is_periodic[1])) continue;
                const int image = (y + first_row) * stride + x + first_column;
                const bool is_in_row = y >= 0 && y <= n + 1, is_in_column = x >= 0 && x <= n + 1;
                if (is_in_row && is_in_column) simulation->static_slopes[0][image] -= value, simulation->static_slopes[1][image] -= value;
                if (is_in_row && x + 1 >= 0 && x + 1 <= n + 1) simulation->static_slopes[0][image + 1] += value;
                if (is_in_column && y + 1 >= 0 && y + 1 <= n + 1) simulation->static_slopes[1][image + stride] += value;
            }
        }
    }
    for (int i = 0; i < n && simulation->has_layers; i++) {
        const int cell = simulationCell(simulation, 0, i), column_cell = simulationCell(simulation, i, 0), upper_cell = column_cell + n * stride;
        if (!simulation->is_periodic[0]) {
            simulation->edge_slopes[EDGE_LEFT][i] += simulation->static_slopes[0][cell] + start_u[cell] * simulation->displacement_is_kept[cell];
            simulation->edge_slopes[EDGE_RIGHT][i] += simulation->static_slopes[0][cell + n] - start_u[cell + n - 1] * simulation->displacement_is_kept[cell + n - 1];
        }
        if (!simulation->is_periodic[1]) {
            simulation->edge_slopes[EDGE_BOTTOM][i] += simulation->static_slopes[1][column_cell] + start_u[column_cell] * simulation->displacement_is_kept[column_cell];
            simulation->edge_slopes[EDGE_TOP][i] += simulation->static_slopes[1][upper_cell] - start_u[upper_cell - stride] * simulation->displacement_is_kept[upper_cell - stride];
        }
    }
    const size_t cell_count = (size_t)stride * (simulation->rows + 2);
    for (int i = 0; i < 2; i++) {
        for (size_t cell = 0; cell < cell_count; cell++) simulation->trail[i][cell] += simulation->static_slopes[i][cell];
        memset(simulation->static_slopes[i], 0, cell_count * sizeof(Real));
    }
    memset(start_u, 0, cell_count * sizeof(Real));
    for (int row = first_row > 0 ? first_row : 1; row <= first_row + n + 1 && row <= simulation->rows; row++) {
        simulation->trail_row_starts[row] = 1;
        simulation->trail_row_ends[row] = simulation->columns;
    }
}

// The equations keep the charge that fades at an absorbing edge where it was, or its opposite one, and its field stays there. The
// static field of what has appeared or disappeared along the way solves it. As it is static the waves don't notice
static void updateStaticField(Simulation* simulation, ThreadPool* pool, int thread_count) {
    if (!simulation->trail[0] || !simulation->has_layers || simulation->time <= simulation->static_time) return;
    const double start_time = simulation->static_time, end_time = simulation->time;
    StillCharge charges[256];
    int charge_count = 0;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        const double speed = hypot(charge->motion.velocity.x, charge->motion.velocity.y)
            + fabs(charge->motion.angular_velocity) * M_PI / 180.0 * (hypot(charge->position.x - charge->center.x, charge->position.y - charge->center.y) + hypot(charge->motion.center_offset.x, charge->motion.center_offset.y));
        const int part_count = (int)fmin(ceil((end_time - start_time) * speed / (0.5 * charge->radius)), 1e6);
        double previous_presence = 0.0;
        for (int part = 0; part <= part_count; part++) {
            const double time = start_time + (end_time - start_time) * part / fmax(part_count, 1.0);
            const Placement placement = motionPlacement(&charge->motion, charge->center, time);
            const double presence = chargePresence(simulation, placementPoint(&placement, charge->position)), change = presence - previous_presence;
            previous_presence = presence;
            if (part == 0 || change == 0.0) continue;
            const Placement middle = motionPlacement(&charge->motion, charge->center, time - 0.5 * (end_time - start_time) / part_count);
            charges[charge_count++] = {placementPoint(&middle, charge->position), charge->radius, change * charge->charge};
            if (charge_count < (int)ARRAY_COUNT(charges)) continue;
            addStaticField(simulation, pool, thread_count, charges, charge_count);
            charge_count = 0;
        }
    }
    addStaticField(simulation, pool, thread_count, charges, charge_count);
    simulation->static_time = end_time;
}

void simulationUpdateStaticField(Simulation* simulation, ThreadPool* pool, int thread_count) {
    // With things that move it is part of the simulation, see simulationAdvance
    if (!simulation->preparation) updateStaticField(simulation, pool, thread_count);
}

bool simulationInitialize(Simulation* simulation, MemoryArena* arena, MemoryArena* scratch, ThreadPool* pool, int thread_count,
                          const Scene* scene, int cells_per_side, int max_thread_count, char* error, size_t error_size, const GeometryStart* start) {
    if (cells_per_side < MIN_CELLS_PER_SIDE) fatalError("the simulation needs at least %d cells per side", MIN_CELLS_PER_SIDE);
    if (!sceneValidate(scene, error, error_size)) return false;
    const size_t scratch_start = scratch->used;
    const int n = cells_per_side;
    const int stride = n + 2; // of the domain
    const size_t domain_cell_count = (size_t)stride * stride;

    *simulation = {};
    simulation->scratch = scratch;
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
    size_t cache_size = lastLevelCacheSize();
    {
        // Measured: both are faster when the start and the result of a pass are
        // somewhat bigger than the cache
        if (cache_size == 0) cache_size = 8 * 1024 * 1024;
        simulation->steps_per_pass = n >= (int)sqrt(1.1 * cache_size / (4 * sizeof(Real))) ? 2 : 1;
        simulation->min_streaming_cells = (int)sqrt(1.25 * cache_size / (4 * sizeof(Real)));
        // Faster when two grids don't fit in the cache but one does. Later it also looks at how many cells have fluid
        simulation->updates_in_place = simulation->steps_per_pass == 2 && n <= (int)sqrt(1.1 * cache_size / (2 * sizeof(Real)));
    }
    simulation->damping = scene->damping;
    simulation->is_integrated = true;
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
    simulation->band_edges = (Real*)memoryArenaPushUncleared(arena, (size_t)max_thread_count * 2 * 2 * 2 * BAND_EDGE_ROWS * simulation->row_buffer_stride * sizeof(Real), 64);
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
    if (!cutCellsCompute(cells, scratch, pool, thread_count, scene, n, start)) {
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
            if (cells->moving) max_speed = fmax(max_speed, 1.0); // what covers it can go away
            for (int i = 0; i < scene->shape_count; i++) {
                if (scene->shapes[i].type == SHAPE_LENS && cells->moving && (cells->moving->movable_shapes >> i & 1)) max_speed = fmax(max_speed, scene->shapes[i].wave_speed / scene->wave_speed);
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
    PrepareTask* task = memoryArenaPushArray<PrepareTask>(scratch, 1);
    task->simulation = simulation;
    task->arena = arena;
    task->scene = scene;
    task->is_moving = cells->moving != nullptr;
    if (task->is_moving) {
        Scene* copy = memoryArenaPushArrayUncleared<Scene>(scratch, 1);
        memcpy(copy, scene, sizeof(Scene));
        task->scene = copy;
        task->row_end_source = memoryArenaPushArray<int>(scratch, simulation->rows + 2);
        task->changed_cells = memoryArenaPushArrayUncleared<int>(scratch, domain_cell_count);
        task->previous_layer = memoryArenaPushArrayUncleared<Real>(scratch, 12 * (size_t)(simulation->stride + simulation->rows));
        task->thread_irregular_cells = memoryArenaPushArrayUncleared<IrregularCell>(scratch, (size_t)max_thread_count * n);
        task->thread_sources = memoryArenaPushArrayUncleared<BoundarySource>(scratch, (size_t)max_thread_count * n);
        task->uncovered_cells = memoryArenaPushArrayUncleared<UncoveredCell>(scratch, domain_cell_count / MAX_UNCOVERED_FRACTION);
    }
    task->cells = cells;
    task->states = memoryArenaPushArrayUncleared<uint8_t>(scratch, domain_cell_count);
    task->cell_kinds = memoryArenaPushArrayUncleared<uint8_t>(scratch, domain_cell_count);
    task->group_kinds = memoryArenaPushArrayUncleared<uint8_t>(scratch, (size_t)n * ((n + TILE_CELLS - 1) / TILE_CELLS));
    task->main_surfaces = memoryArenaPushArrayUncleared<int>(scratch, domain_cell_count);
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
    task->taken_mass = memoryArenaPushArrayUncleared<double>(scratch, domain_cell_count);
    bool has_moving_lens = false;
    for (int i = 0; i < scene->shape_count; i++) has_moving_lens = has_moving_lens || (scene->shapes[i].type == SHAPE_LENS && cells->moving && (cells->moving->movable_shapes >> i & 1));
    if (has_moving_lens) task->density = memoryArenaPushArrayUncleared<double>(scratch, domain_cell_count);
    bool has_drag = false;
    for (int i = 0; i < scene->shape_count; i++) {
        const bool is_movable = cells->moving && (cells->moving->movable_shapes >> i & 1);
        has_drag = has_drag || (is_movable && scene->shapes[i].type == SHAPE_LENS && sceneLensDensity(scene, i) > 1.0);
    }
    task->inverse_square_speed = 1.0 / (scene->wave_speed * scene->wave_speed);
    if (has_drag) {
        for (Real*& fluxes : simulation->drag_fluxes) fluxes = memoryArenaPushArray<Real>(arena, cell_count);
        for (Real*& corners : simulation->drag_corners) corners = memoryArenaPushArray<Real>(arena, cell_count);
        simulation->drag_ratios = memoryArenaPushArray<Real>(arena, cell_count);
        simulation->drag_inverse_masses = memoryArenaPushArray<Real>(arena, cell_count);
        simulation->drag_row_starts = memoryArenaPushArray<int>(arena, simulation->rows + 2);
        simulation->drag_row_ends = memoryArenaPushArray<int>(arena, simulation->rows + 2);
        task->drag_momenta = memoryArenaPushArrayUncleared<Real>(scratch, cell_count);
        task->previous_drag_ratios = memoryArenaPushArrayUncleared<Real>(scratch, cell_count);
        task->drag_rows = memoryArenaPushArrayUncleared<double>(scratch, (size_t)max_thread_count * 6 * (n + 2));
        task->drag_next_starts = memoryArenaPushArrayUncleared<int>(scratch, simulation->rows + 2);
        task->drag_next_ends = memoryArenaPushArrayUncleared<int>(scratch, simulation->rows + 2);
    }
    task->row_first_source = memoryArenaPushArray<int>(scratch, simulation->rows + 2);
    for (int i = 0; i < scene->pulse_count; i++) task->pulse_copy_count += repeaterPlaceCount(&scene->pulses[i].repeater);
    task->near_pulses = memoryArenaPushArray<PulseCopy>(scratch, (size_t)thread_count * task->pulse_copy_count);
    simulation->row_first_fluid_run = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    simulation->row_first_run = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    simulation->row_first_irregular = memoryArenaPushArray<int>(arena, simulation->rows + 2);
    if (task->is_moving) {
        // Relative to the slowest medium
        double max_density = 1.0;
        for (int i = 0; i < task->density_count; i++) max_density = fmax(max_density, task->densities[i]);
        double max_speed = cells->moving->max_speed * sqrt(max_density) / scene->wave_speed, max_first_speed = max_speed;
        for (int i = 0; i < scene->shape_count; i++) {
            const Motion* motion = &scene->shapes[i].motion;
            if (motion->free_density == 0.0) continue;
            task->free_shapes |= (uint64_t)1 << i;
            task->free_velocities[i] = motion->velocity;
            max_first_speed = fmax(max_first_speed, hypot(motion->velocity.x, motion->velocity.y) * sqrt(max_density) / scene->wave_speed);
        }
        if (max_first_speed > MAX_SHAPE_SPEED * (1.0 + 1e-9)) {
            snprintf(error, error_size, "a shape moves at %.2f times the speed of the slowest waves, the maximum is %.2f", max_first_speed, MAX_SHAPE_SPEED);
            scratch->used = scratch_start;
            return false;
        }
        task->steps_per_movement = task->own_steps_per_movement = max_speed <= MAX_SLOW_SPEED ? 2 : 1;
        task->slowest_speed = scene->wave_speed / sqrt(max_density);
    }
    threadPoolRun(pool, thread_count, prepareTask, task);
    {
        // Measured: up to here it is always faster, and with a bit more it depends on the scene
        size_t fluid_cell_count = 0;
        for (int row = 1; row <= simulation->rows; row++) {
            for (int run = simulation->row_first_fluid_run[row]; run < simulation->row_end_fluid_run[row]; run++) fluid_cell_count += simulation->fluid_runs[run].cell_count;
        }
        simulation->updates_in_place = simulation->updates_in_place && (double)(fluid_cell_count * 2 * sizeof(Real)) <= 0.98 * (double)cache_size;
    }
    for (size_t i = 0; i < domain_cell_count && task->density; i++) task->density[i] = cells->volume[i] > 0.0 ? cells->mass[i] / cells->volume[i] : 0.0;
    if (simulation->drag_ratios) {
        DragTask drag_task = {task, false, {}};
        threadPoolRun(pool, thread_count, updateDragTask, &drag_task);
    }
    double max_layer_stiffness = 0.0;
    if (simulation->has_layers) {
        computeLayers(task, nullptr);
        for (const AbsorbingLayer& layer : simulation->layers) max_layer_stiffness = fmax(max_layer_stiffness, layer.max_stiffness);
        // The pulses that reach them
        for (int i = 0; i < scene->pulse_count; i++) {
            const Pulse* pulse = &scene->pulses[i];
            for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater) && pulse->angular_frequency == 0.0 && !pulse->is_charge; copy++) {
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
                        if (simulation->has_fluid[cell]) (simulation->is_integrated ? simulation->fields.velocity : simulation->fields.displacement)[cell] += pulse->height * exp(-(dx * dx + dy * dy));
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
        // What a moving shape will find is not known, but the masses have a minimum
        if (task->is_moving) {
            max_layer_stiffness = 2.0 * MAX_STIFFNESS_RATIO * simulation->regular_coefficient / task->min_density;
            max_stiffness = fmax(max_stiffness, 2.0 * MAX_STIFFNESS_RATIO * simulation->regular_coefficient / task->min_density);
            bool absorbs = false;
            for (int i = 0; i < scene->curve_count; i++) absorbs = absorbs || scene->boundary_conditions[scene->curves[i].boundary_condition].type == BOUNDARY_ABSORBING;
            if (absorbs) max_damping = fmax(max_damping, scene->damping + MAX_ABSORPTION_RATIO * scene->wave_speed / (simulation->cell_size * sqrt(task->min_density)));
        }
        // The layers turn some eigenvalues away from the imaginary axis. This is a bound of
        // what all the combinations of wave vectors and absorptions need
        if (simulation->has_layers) max_stiffness = fmax(max_stiffness, max_layer_stiffness + max_absorption * max_absorption);
        double max_eigenvalue = 0.5 * max_damping + sqrt(0.25 * max_damping * max_damping + max_stiffness);
        simulation->time_step = (max_damping > 0.0 || simulation->has_layers || task->is_moving ? 2.5 : 2.7) / max_eigenvalue;
    }

    // Charges
    for (int i = 0; i < scene->pulse_count; i++) {
        const Pulse* pulse = &scene->pulses[i];
        if (!pulse->is_charge || pulse->height == 0.0 || motionIsStill(&pulse->motion)) continue;
        if (!simulation->charges) simulation->charges = memoryArenaPushArray<Charge>(arena, MAX_CHARGES);
        const Vector2 center = scenePulseCenter(pulse);
        const Placement placement = motionPlacement(&pulse->motion, center, 0.0);
        for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater); copy++) {
            Vector2 offset;
            if (!repeaterOffset(&pulse->repeater, copy, &offset)) continue;
            const Vector2 position = {pulse->center.x + offset.x, pulse->center.y + offset.y};
            // Column centers, column faces, row centers and row faces, see advanceTask
            simulation->charge_value_count += 4 * CHARGE_MOMENTS * (2 * (size_t)ceil(CHARGE_REACH * pulse->radius / simulation->cell_size) + 3);
            if (simulation->charge_count == MAX_CHARGES || simulation->charge_value_count > (size_t)CHARGE_VALUES_PER_SIDE * simulation->stride) {
                snprintf(error, error_size, "there are too many charges, or they are too wide");
                scratch->used = scratch_start;
                return false;
            }
            simulation->charges[simulation->charge_count++] = {position, center, pulse->motion, pulse->radius, pulse->height};
            // They can go through many cells in a step, but not through all their width
            const double max_speed = hypot(pulse->motion.velocity.x, pulse->motion.velocity.y) + fabs(placement.angular_velocity) * hypot(position.x - placement.center.x, position.y - placement.center.y);
            if (max_speed > 0.0) simulation->time_step = fmin(simulation->time_step, 0.5 * pulse->radius / max_speed);
        }
    }
    int still_charge_count = 0; // all of them, also the ones that don't move
    for (int i = 0; i < scene->pulse_count; i++) still_charge_count += scene->pulses[i].is_charge && scene->pulses[i].height != 0.0 ? repeaterPlaceCount(&scene->pulses[i].repeater) : 0;
    if (still_charge_count > 0) {
        simulation->charge_value_count = (simulation->charge_value_count + 15) & ~(size_t)15;
        simulation->charge_values = (Real*)memoryArenaPushUncleared(arena, (simulation->charge_value_count + CHARGE_ROWS * simulation->row_buffer_stride) * max_thread_count * sizeof(Real), 64);
        simulation->charge_moments = memoryArenaPushArray<ChargeMoment>(arena, (size_t)simulation->charge_count * CHARGE_MOMENTS * max_thread_count);
        for (Real*& trail : simulation->trail) trail = memoryArenaPushArray<Real>(arena, cell_count);
        int** const row_arrays[4] = {&simulation->trail_row_starts, &simulation->trail_row_ends, &simulation->fold_row_starts, &simulation->fold_row_ends};
        for (int** rows : row_arrays) *rows = memoryArenaPushArray<int>(arena, simulation->rows + 2);
        simulation->displacement_is_kept = memoryArenaPushArray<uint8_t>(arena, cell_count);
        memset(simulation->displacement_is_kept, 1, cell_count);
        for (int row = 0; row < n; row++) memset(simulation->displacement_is_kept + simulationCell(simulation, 0, row), 0, n);
        for (int i = 0; i < simulation->irregular_cell_count; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            double flux_sum = 0.0; // the rest goes to walls with a fixed value
            for (int j = 0; j < 4; j++) flux_sum += (double)irregular->neighbor_coefficients[j] + (double)irregular->corner_coefficients[j];
            if (irregular->diagonal > flux_sum * (1.0 + 1e-5)) simulation->displacement_is_kept[irregular->cell] = 1;
        }
        // It is of the order of the charge, whatever its size
        double max_charge = 0.0;
        for (int i = 0; i < scene->pulse_count; i++) max_charge = scene->pulses[i].is_charge ? fmax(max_charge, fabs(scene->pulses[i].height)) : max_charge;
        simulation->max_displacement = (Real)(10.0 * max_charge);
        // Where a wall that moves has a fixed value is not known yet
        for (int i = 0; i < scene->shape_count; i++) {
            const Shape* shape = &scene->shapes[i];
            if (!cells->moving || !(cells->moving->movable_shapes >> i & 1) || shape->type == SHAPE_LENS) continue;
            for (int j = 0; j < shape->curve_count; j++) {
                if (scene->boundary_conditions[scene->curves[shape->first_curve + j].boundary_condition].type == BOUNDARY_DIRICHLET) simulation->max_displacement = (Real)INFINITY;
            }
        }
        simulation->steps_until_fold = STEPS_PER_FOLD;

        for (Real*& slopes : simulation->static_slopes) slopes = memoryArenaPushArray<Real>(arena, cell_count);
        simulation->static_displacement = memoryArenaPushArray<Real>(arena, cell_count);
        for (Real*& slopes : simulation->edge_slopes) slopes = memoryArenaPushArray<Real>(arena, n);
        if (!start) {
            const size_t charges_start = scratch->used;
            StillCharge* still_charges = memoryArenaPushArray<StillCharge>(scratch, still_charge_count);
            int count = 0;
            for (int i = 0; i < scene->pulse_count; i++) {
                const Pulse* pulse = &scene->pulses[i];
                if (!pulse->is_charge || pulse->height == 0.0) continue;
                const Placement placement = motionPlacement(&pulse->motion, scenePulseCenter(pulse), 0.0);
                for (int copy = 0; copy < repeaterPlaceCount(&pulse->repeater); copy++) {
                    Vector2 offset;
                    if (!repeaterOffset(&pulse->repeater, copy, &offset)) continue;
                    const Vector2 position = placementPoint(&placement, {pulse->center.x + offset.x, pulse->center.y + offset.y});
                    const double charge = pulse->height * chargePresence(simulation, position);
                    if (charge != 0.0) still_charges[count++] = {position, pulse->radius, charge};
                }
            }
            if (!addStaticField(simulation, pool, thread_count, still_charges, count)) {
                snprintf(error, error_size, "there is not enough memory for the field of the charges");
                scratch->used = scratch_start;
                return false;
            }
            scratch->used = charges_start;
        }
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
                                const double value = task->is_moving || simulation->has_fluid[simulationCell(simulation, column, row - 1)] ? strength * exp(-(a * dx * dx + 2.0 * b * dx * dy + d * dy * dy)) : 0.0;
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

    simulation->boundary_point_count = findBoundaryPoints(task, nullptr);
    simulation->boundary_points = memoryArenaPushArrayUncleared<BoundaryPoint>(arena, task->is_moving ? (size_t)n * n : simulation->boundary_point_count);
    findBoundaryPoints(task, simulation->boundary_points);
    if (simulation->trail[0] && task->is_moving) includeStaticField(simulation);
    if (task->is_moving) simulation->preparation = task;
    else scratch->used = scratch_start;
    return true;
}

bool simulationMakeMovable(Simulation* simulation, MemoryArena* arena, size_t arena_start, MemoryArena* scratch, size_t scratch_start, ThreadPool* pool, int thread_count,
                           const Scene* scene, uint64_t shapes, char* error, size_t error_size) {
    // Everything is computed again in the same place, and the waves are kept at the end of scratch
    GeometryStart start = {simulation->time, shapes, {}};
    Vector2 target_shifts[MAX_SHAPES] = {}, shifts[MAX_SHAPES] = {}, free_velocities[MAX_SHAPES] = {};
    uint64_t held_shapes = 0;
    double previous_duration = 0.0;
    if (const PrepareTask* preparation = simulation->preparation) {
        const MovingGeometry* moving = preparation->cells->moving;
        if (simulation->wall_time > 0.0) start.time = simulation->wall_time;
        start.movable_shapes |= moving->movable_shapes;
        memcpy(start.shifts, moving->shifts, sizeof(start.shifts));
        memcpy(shifts, preparation->shifts, sizeof(shifts));
        memcpy(target_shifts, preparation->target_shifts, sizeof(target_shifts));
        memcpy(free_velocities, preparation->free_velocities, sizeof(free_velocities));
        held_shapes = preparation->held_shapes;
        previous_duration = preparation->previous_duration;
    }
    const double time = simulation->time;
    const size_t cell_count = (size_t)simulation->stride * (simulation->rows + 2);
    const size_t flux_count = simulation->has_layers ? layerRowOffset(simulation, simulation->rows + 1) : 0;
    const size_t trail_count = simulation->trail[0] ? cell_count : 0, edge_count = simulation->trail[0] ? simulation->cells_per_side : 0;
    if (simulation->trail[0] && !simulation->preparation) {
        updateStaticField(simulation, pool, thread_count);
        includeStaticField(simulation);
    }
    const double static_time = simulation->static_time;
    const int steps_until_fold = simulation->steps_until_fold;
    const size_t kept_size = (2 * cell_count + LAYER_FIELDS * flux_count + 2 * trail_count + 4 * edge_count) * sizeof(Real) + cell_count, scratch_capacity = scratch->capacity;
    scratch->used = scratch_start;
    if (memoryArenaAvailable(scratch) < kept_size + 64) {
        snprintf(error, error_size, "there is not enough memory to drag a shape");
        return false;
    }
    scratch->capacity = (scratch->capacity - kept_size) & ~(size_t)63;
    Real* const kept_values = (Real*)(scratch->base + scratch->capacity);
    uint8_t* const had_fluid = (uint8_t*)(kept_values + 2 * cell_count + LAYER_FIELDS * flux_count + 2 * trail_count + 4 * edge_count);
    Real* const kept_trail = kept_values + 2 * cell_count + LAYER_FIELDS * flux_count;
    memcpy(kept_values, simulation->fields.displacement, cell_count * sizeof(Real));
    memcpy(kept_values + cell_count, simulation->fields.velocity, cell_count * sizeof(Real));
    for (int i = 0; i < LAYER_FIELDS && flux_count > 0; i++) memcpy(kept_values + 2 * cell_count + i * flux_count, simulation->fields.layer_fluxes[i], flux_count * sizeof(Real));
    for (int i = 0; i < 2 && trail_count > 0; i++) memcpy(kept_trail + i * trail_count, simulation->trail[i], trail_count * sizeof(Real));
    for (int i = 0; i < 4 && edge_count > 0; i++) memcpy(kept_trail + 2 * trail_count + i * edge_count, simulation->edge_slopes[i], edge_count * sizeof(Real));
    memcpy(had_fluid, simulation->has_fluid, cell_count);

    arena->used = arena_start;
    const bool is_valid = simulationInitialize(simulation, arena, scratch, pool, thread_count, scene, simulation->cells_per_side, simulation->max_thread_count, error, error_size, &start);
    scratch->capacity = scratch_capacity;
    if (!is_valid) return false;
    simulation->time = time;
    simulation->wall_time = start.time;
    for (int i = 0; i < 2 && trail_count > 0; i++) memcpy(simulation->trail[i], kept_trail + i * trail_count, trail_count * sizeof(Real));
    for (int i = 0; i < 4 && edge_count > 0; i++) memcpy(simulation->edge_slopes[i], kept_trail + 2 * trail_count + i * edge_count, edge_count * sizeof(Real));
    for (int row = 1; row <= simulation->rows && trail_count > 0; row++) {
        simulation->trail_row_starts[row] = 1; // it only takes a bit longer
        simulation->trail_row_ends[row] = simulation->columns;
    }
    simulation->steps_until_fold = steps_until_fold;
    simulation->static_time = static_time;
    memcpy(simulation->preparation->shifts, shifts, sizeof(shifts));
    memcpy(simulation->preparation->target_shifts, target_shifts, sizeof(target_shifts));
    memcpy(simulation->preparation->free_velocities, free_velocities, sizeof(free_velocities));
    simulation->preparation->held_shapes = held_shapes;
    simulation->preparation->previous_duration = previous_duration;
    // The curves of what moves have a bit less precision, and some cell can have fluid only now
    for (size_t cell = 0; cell < cell_count; cell++) {
        const size_t neighbors[4] = {cell - 1, cell + 1, cell - simulation->stride, cell + simulation->stride};
        double sums[2] = {};
        int count = 0;
        for (int i = 0; i < 4 && simulation->has_fluid[cell] && !had_fluid[cell]; i++) {
            if (!had_fluid[neighbors[i]]) continue;
            for (int j = 0; j < 2; j++) sums[j] += kept_values[j * cell_count + neighbors[i]];
            count++;
        }
        Real* const values[2] = {simulation->fields.displacement, simulation->fields.velocity};
        for (int j = 0; j < 2; j++) values[j][cell] = !simulation->has_fluid[cell] ? (Real)0 : count > 0 ? (Real)(sums[j] / count) : kept_values[j * cell_count + cell];
    }
    for (int i = 0; i < LAYER_FIELDS && flux_count > 0; i++) memcpy(simulation->fields.layer_fluxes[i], kept_values + 2 * cell_count + i * flux_count, flux_count * sizeof(Real));
    return true;
}

bool simulationIsMovable(const Simulation* simulation, int shape_index) {
    return simulation->preparation && (simulation->preparation->cells->moving->movable_shapes >> shape_index & 1);
}

void simulationDragShape(Simulation* simulation, int shape_index, Vector2 target_shift) {
    PrepareTask* preparation = simulation->preparation;
    Vector2* target = &preparation->target_shifts[shape_index];
    preparation->held_shapes |= (uint64_t)1 << shape_index;
    if (target->x == target_shift.x && target->y == target_shift.y) return;
    *target = target_shift;
    if (preparation->is_resting) preparation->steps_left = 0;
    preparation->is_resting = false;
}

void simulationReleaseShapes(Simulation* simulation) {
    if (simulation->preparation) simulation->preparation->held_shapes = 0;
}

void simulationShapeShifts(const Simulation* simulation, int shape_index, Vector2* shift, Vector2* target_shift) {
    *shift = simulation->preparation ? simulation->preparation->shifts[shape_index] : Vector2{};
    *target_shift = simulation->preparation ? simulation->preparation->target_shifts[shape_index] : Vector2{};
    if (simulation->preparation && (simulation->preparation->free_shapes & ~simulation->preparation->held_shapes) >> shape_index & 1) *target_shift = *shift;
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
// In grids a bit bigger than that, two of them don't fit in the cache but one does. Then the
// result is written over the start. A thread can do it with its own band: the last stage
// writes a row when all the others have finished with it. But the neighbors read the
// start of the rows next to theirs at any moment of the pass, so every thread leaves them a copy of its
// first and last rows after computing them (bandEdgeRow). In a pass of a single step the vector at the end of a
// run reads again the start of cells that are already done, so the result is computed in a row apart too.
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

// The weights of the values at the start, middle and end of the step in each stage, see above
static const double STAGE_WEIGHTS[4][3] = {{1.0, 0.0, 0.0}, {1.0 / 2.0, 1.0 / 2.0, 0.0}, {1.0 / 3.0, 2.0 / 3.0, 0.0}, {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0}};

// Value of a boundary, or its integral from the start
static double boundaryValue(const Simulation* simulation, const BoundaryCondition* condition, double time) {
    const double phase = condition->phase * M_PI / 180.0, frequency = condition->angular_frequency;
    if (!simulation->is_integrated) return condition->offset + condition->amplitude * sin(frequency * time + phase);
    // (cos(phase) - cos(frequency * time + phase)) / frequency, also without frequency
    const double half_turn = 0.5 * frequency * time, ratio = fabs(half_turn) > 1e-9 ? sin(half_turn) / half_turn : 1.0;
    return time * (condition->offset + condition->amplitude * ratio * sin(half_turn + phase));
}

void simulationStageValues(const Simulation* simulation, double time, double time_step, double boundary_values[4][MAX_BOUNDARY_CONDITIONS], Real beam_factors[4][MAX_PULSES][2]) {
    for (int i = 0; i < simulation->boundary_condition_count; i++) {
        double values[3];
        for (int moment = 0; moment < 3; moment++) values[moment] = boundaryValue(simulation, &simulation->boundary_conditions[i], time + 0.5 * moment * time_step);
        for (int stage = 0; stage < 4; stage++) {
            const double* weights = STAGE_WEIGHTS[stage];
            boundary_values[stage][i] = weights[0] * values[0] + weights[1] * values[1] + weights[2] * values[2];
        }
    }
    for (int i = 0; i < MAX_PULSES; i++) {
        const double frequency = simulation->beam_frequencies[i];
        if (frequency == 0.0) continue;
        double cosines[3], sines[3];
        for (int moment = 0; moment < 3; moment++) {
            const double phase = frequency * (time + 0.5 * moment * time_step), last_growing_phase = 2.0 * M_PI * BEAM_START_PERIODS;
            const double growing_phase = fmin(phase, last_growing_phase), growth = growing_phase / last_growing_phase, envelope = growth * growth * (3.0 - 2.0 * growth);
            if (!simulation->is_integrated) {
                cosines[moment] = envelope * cos(phase);
                sines[moment] = envelope * sin(phase);
                continue;
            }
            // By parts, with the derivatives of the envelope. Then it only oscillates
            const double c = cos(growing_phase), s = sin(growing_phase);
            const double first = 6.0 * growth * (1.0 - growth) / last_growing_phase, second = 6.0 * (1.0 - 2.0 * growth) / (last_growing_phase * last_growing_phase);
            const double second_at_start = 6.0 / (last_growing_phase * last_growing_phase), third = -2.0 * second_at_start / last_growing_phase;
            cosines[moment] = (envelope * s + first * c - second * s - third * c + third + sin(phase) - s) / frequency;
            sines[moment] = (-envelope * c + first * s + second * c - third * s - second_at_start - cos(phase) + c) / frequency;
        }
        for (int stage = 0; stage < 4; stage++) {
            const double* weights = STAGE_WEIGHTS[stage];
            beam_factors[stage][i][0] = weights[0] * cosines[0] + weights[1] * cosines[1] + weights[2] * cosines[2];
            beam_factors[stage][i][1] = weights[0] * sines[0] + weights[1] * sines[1] + weights[2] * sines[2];
        }
    }
}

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
    bool is_in_place;
    bool uses_result_rows; // the last stage writes there, and then they are copied
    int thread_index, thread_count, first_row, last_row; // of the band
    int band_edge_side; // the copies of the start of this pass, 0 or 1. The ones of its result go to the other
    // Combined for the nested stages, see above
    double boundary_values[MAX_STAGES][MAX_BOUNDARY_CONDITIONS];
    Real beam_factors[MAX_STAGES][MAX_PULSES][2]; // of the two values of each cell
    Real wall_times[MAX_STAGES]; // since the one of the moving walls
    ChargeMoment* charge_moments;
    double charge_weights[4][3], step_weights[3]; // of each moment of a step, until each stage and until its end
    Real* charge_rows;

    // The same in every row, for each stage
    Real steps[MAX_STAGES], step_dampings[MAX_STAGES];
    Real* ring_rows[MAX_STAGES][2 + LAYER_FIELDS]; // of its input, for each field. Then the ones of layer_fluxes
    int ring_row_masks[MAX_STAGES];
    Real* result_rows; // a row of each field, when streaming
    Real* block_edges; // of row 0, the band and the rows around it have their own
};

// Copies of the first BAND_EDGE_ROWS rows of a band and then of the last ones, in place. Bands have at least
// as many rows, and both can have some in common. The start and the result of a pass
// are in different sides, a thread may still be reading one while its neighbor writes the other.
static inline Real* bandEdgeRow(const Simulation* simulation, int side, int thread_index, int field, int index) {
    return simulation->band_edges + ((size_t)((thread_index * 2 + side) * 2 + field) * 2 * BAND_EDGE_ROWS + index) * simulation->row_buffer_stride;
}

static void storeBandEdges(const StepContext* context, int side) {
    const Simulation* simulation = context->simulation;
    for (int field = 0; field < 2; field++) {
        const Real* values = field == 0 ? context->start.displacement : context->start.velocity;
        for (int i = 0; i < 2 * BAND_EDGE_ROWS; i++) {
            const int row = i < BAND_EDGE_ROWS ? context->first_row + i : context->last_row + 1 - 2 * BAND_EDGE_ROWS + i;
            memcpy(bandEdgeRow(simulation, side, context->thread_index, field, i), values + (size_t)row * simulation->stride, (simulation->columns + 2) * sizeof(Real));
        }
    }
}

// Row of the displacement (field 0) or the velocity (field 1) that a stage reads.
// Next to periodic edges, rows can be out of the grid. Every row of the displacement
// that is read has a copy of the opposite cells if the left and right edges are periodic.
static inline Real* stageInputRow(const StepContext* context, int stage, int field, int row) {
    const Simulation* simulation = context->simulation;
    const int n = simulation->rows;
    if (stage == 0) {
        const bool is_before = row < context->first_row, is_after = row > context->last_row;
        if (context->is_in_place && (is_before || is_after) && (simulation->is_periodic[1] || (row >= 1 && row <= n))) {
            const int neighbor = (context->thread_index + (is_before ? context->thread_count - 1 : 1)) % context->thread_count;
            return bandEdgeRow(simulation, context->band_edge_side, neighbor, field, is_before ? 2 * BAND_EDGE_ROWS + row - context->first_row : row - context->last_row - 1);
        }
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

// Adds the currents of the charges, multiplied by the weight of each moment, to the left and the lower faces of a row of cells. A
// pass of two steps has to do the same operations as two passes, in the same order: then the result is the same to the last bit
static inline __attribute__((always_inline)) void addCurrents(const Simulation* simulation, const ChargeMoment* moments, const double* weights, int moment_count, int row, int first_column, int last_column,
                                                              Real* __restrict left, Real* __restrict bottom) {
    const int n = simulation->cells_per_side;
    for (int i = 0; i < simulation->charge_count; i++) {
        for (int moment = 0; moment < moment_count; moment++) {
            const ChargeMoment* charge = &moments[CHARGE_MOMENTS * i + moment];
            if (weights[moment] == 0.0) continue;
            const Real push_x = (Real)(weights[moment] * charge->push.x), push_y = (Real)(weights[moment] * charge->push.y);
            // With periodic edges it is also at both sides of the domain
            for (int image = 0; image < 9; image++) {
                const int columns_away = image % 3 - 1, rows_away = image / 3 - 1;
                if ((columns_away != 0 && !simulation->is_periodic[0]) || (rows_away != 0 && !simulation->is_periodic[1])) continue;
                const int start = charge->first_column + columns_away * n, j = row - charge->first_row - rows_away * n;
                if (j < 0 || j >= charge->count) continue;
                const int low = first_column > start ? first_column : start, high = last_column < start + charge->count - 1 ? last_column : start + charge->count - 1;
                const Real factor_x = push_x * charge->row_centers[j], factor_y = push_y * charge->row_faces[j];
                const Real *__restrict centers = charge->column_centers, *__restrict faces = charge->column_faces;
                for (int column = low; column <= high; column++) left[column] += factor_x * faces[column - start];
                for (int column = low; column <= high; column++) bottom[column] += factor_y * centers[column - start];
            }
        }
    }
}

// Cells of a row that have around some current of a charge, also in the corners. first and last only grow
static void findCurrents(const Simulation* simulation, const ChargeMoment* moments, int moment_count, int row, int* first, int* last) {
    const int n = simulation->cells_per_side;
    for (int i = 0; i < simulation->charge_count; i++) {
        for (int moment = 0; moment < moment_count; moment++) {
            const ChargeMoment* charge = &moments[CHARGE_MOMENTS * i + moment];
            for (int image = 0; image < 9; image++) {
                const int columns_away = image % 3 - 1, rows_away = image / 3 - 1;
                if ((columns_away != 0 && !simulation->is_periodic[0]) || (rows_away != 0 && !simulation->is_periodic[1])) continue;
                const int start = charge->first_column + columns_away * n, start_row = charge->first_row + rows_away * n;
                if (row < start_row - 1 || row > start_row + charge->count) continue;
                if (start + charge->count < 1 || start - 1 > simulation->columns) continue;
                *first = *first < start - 1 ? *first : start - 1;
                *last = *last > start + charge->count ? *last : start + charge->count;
            }
        }
    }
}

// Adds the slope that comes from the trail of the charges in some cells of a row, see Charge
static inline __attribute__((always_inline)) void addCharges(const StepContext* context, int stage, int row, int first_column, int last_column, Real* __restrict next_v) {
    const Simulation* simulation = context->simulation;
    const int n = simulation->cells_per_side, columns = simulation->columns, rows = simulation->rows;
    const int grid_row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const ChargeMoment* moments = context->charge_moments;
    int first = last_column + 1, last = first_column - 1;
    findCurrents(simulation, moments, stage < 4 ? 3 : CHARGE_MOMENTS, grid_row, &first, &last);
    if (simulation->trail_row_ends[grid_row] > 0) {
        first = first < simulation->trail_row_starts[grid_row] ? first : simulation->trail_row_starts[grid_row];
        last = last > simulation->trail_row_ends[grid_row] ? last : simulation->trail_row_ends[grid_row];
    }
    first = first > first_column ? first : first_column;
    last = last < last_column ? last : last_column;
    if (first > last) return;

    // The trail across the left and the lower faces of three rows, multiplied by the size of a cell
    Real *left_rows[3], *bottom_rows[3];
    const size_t value_count = last - first + 3;
    for (int i = simulation->has_slope_jumps || simulation->drag_ratios ? 0 : 1; i < 3; i++) {
        const int face_row = grid_row + i - 1;
        Real* sums[4]; // until the start of the step, and in it
        for (int j = 0; j < 4; j++) sums[j] = context->charge_rows + (4 * i + j) * simulation->row_buffer_stride;
        const size_t trail_start = (size_t)face_row * simulation->stride + first - 1;
        for (int j = 0; j < 2; j++) {
            memcpy(sums[j] + first - 1, simulation->trail[j] + trail_start, value_count * sizeof(Real));
            memset(sums[2 + j] + first - 1, 0, value_count * sizeof(Real));
        }
        if (stage >= 4) addCurrents(simulation, moments, context->step_weights, 3, face_row, first - 1, last + 1, sums[0], sums[1]);
        addCurrents(simulation, moments + (stage < 4 ? 0 : 3), context->charge_weights[stage % 4], 3, face_row, first - 1, last + 1, sums[2], sums[3]);
        for (int k = first - 1; k <= last + 1; k++) sums[0][k] += sums[2][k];
        for (int k = first - 1; k <= last + 1; k++) sums[1][k] += sums[3][k];
        left_rows[i] = sums[0];
        bottom_rows[i] = sums[1];
    }
    const Real *left = left_rows[1], *bottom = bottom_rows[1], *top = bottom_rows[2];
    const Real step = context->steps[stage];
    const int first_cell = grid_row * simulation->stride;
    for (int run = simulation->row_first_run[grid_row]; run < simulation->row_end_run[grid_row]; run++) {
        const Real step_coefficient = step * simulation->regular_runs[run].coefficient;
        const int run_start = simulation->regular_runs[run].first_cell - first_cell, run_end = run_start + simulation->regular_runs[run].cell_count;
        const int run_first = run_start > first ? run_start : first, run_last = run_end - 1 < last ? run_end - 1 : last;
        for (int i = run_first; i <= run_last; i++) next_v[i] += step_coefficient * ((left[i + 1] - left[i]) + (top[i] - bottom[i]));
    }
    for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
        const IrregularCell* irregular = &simulation->irregular_cells[j];
        const int i = irregular->cell - first_cell;
        if (i < first) continue;
        if (i > last) break;
        const Real* coefficients = irregular->neighbor_coefficients;
        Real acceleration = coefficients[EDGE_RIGHT] * left[i + 1] - coefficients[EDGE_LEFT] * left[i] + coefficients[EDGE_TOP] * top[i] - coefficients[EDGE_BOTTOM] * bottom[i];
        if (simulation->has_slope_jumps) {
            double slopes[4];
            trailCornerSlopes(slopes, left_rows[0], left, left_rows[2], bottom, top, i);
            for (int k = 0; k < 4; k++) acceleration += irregular->corner_coefficients[k] * (Real)slopes[k];
        }
        next_v[i] += step * acceleration;
    }

    // What moving lenses drag, that addDrag will multiply by the ratio. The momentum also changes with the current
    const int first_dragged = simulation->drag_ratios && first < simulation->drag_row_starts[grid_row] ? simulation->drag_row_starts[grid_row] : first;
    const int last_dragged = !simulation->drag_ratios ? 0 : last > simulation->drag_row_ends[grid_row] ? simulation->drag_row_ends[grid_row] : last;
    if (first_dragged <= last_dragged) {
        Real* currents[3]; // left, bottom and top
        for (int i = 0; i < 2; i++) {
            Real *const left_current = context->charge_rows + (6 + 4 * i) * simulation->row_buffer_stride, *const bottom_current = left_current + simulation->row_buffer_stride;
            memset(left_current + first - 1, 0, value_count * sizeof(Real));
            memset(bottom_current + first - 1, 0, value_count * sizeof(Real));
            addCurrents(simulation, moments + (stage < 4 ? 0 : 3), STAGE_WEIGHTS[stage % 4], 3, grid_row + i, first - 1, last + 1, left_current, bottom_current);
            if (i == 0) currents[0] = left_current;
            currents[1 + i] = bottom_current;
        }
        const size_t row_start = (size_t)first_cell, stride = simulation->stride;
        const Real *drag_left = simulation->drag_fluxes[0] + row_start, *drag_bottom = simulation->drag_fluxes[1] + row_start, *drag_top = drag_bottom + stride;
        const Real *xx = simulation->drag_corners[0] + row_start, *xy = simulation->drag_corners[1] + row_start, *yy = simulation->drag_corners[2] + row_start;
        const Real *ratios = simulation->drag_ratios + row_start, *inverse_masses = simulation->drag_inverse_masses + row_start;
        const Real *left_below = left_rows[0], *left_above = left_rows[2];
        for (int i = first_dragged; i <= last_dragged; i++) {
            if (ratios[i] == 0) continue;
            // As in addDrag, with the trail in place of the differences
            const Real x0 = left[i] + left_below[i], y0 = bottom[i] + bottom[i - 1], x1 = left[i + 1] + left_below[i + 1], y1 = bottom[i] + bottom[i + 1];
            const Real x2 = left[i] + left_above[i], y2 = top[i] + top[i - 1], x3 = left[i + 1] + left_above[i + 1], y3 = top[i] + top[i + 1];
            const size_t above = i + stride;
            Real force = (xx[i] + xy[i]) * x0 + (xy[i] + yy[i]) * y0;
            force += (xy[i + 1] - xx[i + 1]) * x1 + (yy[i + 1] - xy[i + 1]) * y1;
            force += (xx[above] - xy[above]) * x2 + (xy[above] - yy[above]) * y2;
            force -= (xx[above + 1] + xy[above + 1]) * x3 + (xy[above + 1] + yy[above + 1]) * y3;
            force -= (Real)0.5 * (drag_left[i] * currents[0][i] + drag_left[i + 1] * currents[0][i + 1] + drag_bottom[i] * currents[1][i] + drag_top[i] * currents[2][i]);
            next_v[i] += step * inverse_masses[i] / ratios[i] * force;
        }
    }

    // In the layers the slope is only part of the flux, see computeLayerCells
    for (int i = first; i <= last && simulation->has_layers; i++) {
        const bool is_in_row = grid_row > simulation->first_row && grid_row <= simulation->first_row + n;
        const int part = i <= simulation->first_column ? 0 : i <= simulation->first_column + n ? 1 : 2;
        if (is_in_row && part == 1) {
            i = simulation->first_column + n;
            continue;
        }
        const AbsorbingLayer* layer = &simulation->layers[!is_in_row ? (grid_row <= simulation->first_row ? EDGE_BOTTOM : EDGE_TOP) : part == 0 ? EDGE_LEFT : EDGE_RIGHT];
        const Real left_open = is_in_row ? (i == 1 && !simulation->is_periodic[0] ? (Real)0 : layer->across[grid_row]) : layer->along[i];
        const Real right_open = is_in_row ? (i == simulation->columns && !simulation->is_periodic[0] ? (Real)0 : layer->across[grid_row]) : layer->along[i + 1];
        const Real bottom_open = is_in_row ? layer->along[grid_row] : grid_row == 1 ? (Real)0 : layer->across[i];
        const Real top_open = is_in_row ? layer->along[grid_row + 1] : grid_row == rows ? (Real)0 : layer->across[i];
        const Real factor = layer->factors[is_in_row ? grid_row : i];
        Real slopes[4] = {left[i], left[i + 1], bottom[i], top[i]};
        if (is_in_row && i == simulation->first_column + n + 1) slopes[0] -= simulation->edge_slopes[EDGE_RIGHT][grid_row - simulation->first_row - 1];
        if (is_in_row && i == simulation->first_column) slopes[1] -= simulation->edge_slopes[EDGE_LEFT][grid_row - simulation->first_row - 1];
        if (part == 1 && grid_row == simulation->first_row + n + 1) slopes[2] -= simulation->edge_slopes[EDGE_TOP][i - simulation->first_column - 1];
        if (part == 1 && grid_row == simulation->first_row) slopes[3] -= simulation->edge_slopes[EDGE_BOTTOM][i - simulation->first_column - 1];
        const Real left_flux = left_open * slopes[0], bottom_flux = bottom_open * slopes[2];
        next_v[i] += step * factor * ((right_open * slopes[1] - left_flux) + (top_open * slopes[3] - bottom_flux));
        const Real absorption = simulation->column_absorptions[i], face_absorption = simulation->column_face_absorptions[i];
        const Real row_absorption = simulation->row_absorptions[grid_row], row_face_absorption = simulation->row_face_absorptions[grid_row];
        Real* results[2];
        for (int field = 0; field < 2; field++) {
            results[field] = stage == context->stage_count - 1 ? context->result.layer_fluxes[field] + layerRowOffset(simulation, grid_row) + i + (is_in_row && part == 2 ? rightLayerShift(simulation) : 0)
                : layerInputRow(context, stage + 1, field, row, part, i);
        }
        *results[0] += step * (row_absorption - face_absorption) * left_flux;
        *results[1] += step * (absorption - row_face_absorption) * bottom_flux;
        // The face after the last cell is the first one
        if (simulation->is_periodic[0] && i == columns && first == 1) *(results[0] + 1) = *(results[0] + 1 - columns);
    }
}

// What the charges leave during a pass, in the rows of a thread. The first and the last ones also do the rows out of the grid
static void storeTrail(const StepContext* context) {
    Simulation* simulation = (Simulation*)context->simulation;
    const int columns = simulation->columns, rows = simulation->rows;
    const int first_row = context->first_row == 1 ? 0 : context->first_row, last_row = context->last_row == rows ? rows + 1 : context->last_row;
    for (int row = first_row; row <= last_row; row++) {
        int first = columns + 1, last = 0;
        findCurrents(simulation, context->charge_moments, 3 * context->stage_count / 4, row, &first, &last);
        if (first > last) continue;
        first = first > 1 ? first : 1;
        last = last < columns ? last : columns;
        const size_t row_start = (size_t)row * simulation->stride;
        for (int step = 0; step < context->stage_count / 4; step++) {
            addCurrents(simulation, context->charge_moments + 3 * step, context->step_weights, 3, row, first - 1, last + 1, simulation->trail[0] + row_start, simulation->trail[1] + row_start);
        }
        if (simulation->trail_row_ends[row] == 0 || first < simulation->trail_row_starts[row]) simulation->trail_row_starts[row] = first;
        if (last > simulation->trail_row_ends[row]) simulation->trail_row_ends[row] = last;
    }
}

// Adds what moving lenses drag to some cells of a row, that have the rest already
static inline __attribute__((always_inline)) void addDrag(const StepContext* context, int stage, int row, int first_column, int last_column, const Real* __restrict start_v, Real* __restrict next_v) {
    const Simulation* simulation = context->simulation;
    const int rows = simulation->rows, grid_row = row < 1 ? row + rows : row > rows ? row - rows : row;
    if (simulation->drag_row_ends[grid_row] == 0) return;
    const int first = first_column > simulation->drag_row_starts[grid_row] ? first_column : simulation->drag_row_starts[grid_row];
    const int last = last_column < simulation->drag_row_ends[grid_row] ? last_column : simulation->drag_row_ends[grid_row];
    const Real *u = stageInputRow(context, stage, 0, row), *below = stageInputRow(context, stage, 0, row - 1), *above = stageInputRow(context, stage, 0, row + 1);
    const Real *v = stageInputRow(context, stage, 1, row), *v_below = stageInputRow(context, stage, 1, row - 1), *v_above = stageInputRow(context, stage, 1, row + 1);
    const size_t row_start = (size_t)grid_row * simulation->stride, stride = simulation->stride;
    const Real *left = simulation->drag_fluxes[0] + row_start, *bottom = simulation->drag_fluxes[1] + row_start, *top = bottom + stride;
    const Real *xx = simulation->drag_corners[0] + row_start, *xy = simulation->drag_corners[1] + row_start, *yy = simulation->drag_corners[2] + row_start;
    const Real *xx_above = xx + stride, *xy_above = xy + stride, *yy_above = yy + stride;
    const Real *ratios = simulation->drag_ratios + row_start, *inverse_masses = simulation->drag_inverse_masses + row_start;
    const Real step = context->steps[stage];
#pragma GCC ivdep
    for (int i = first; i <= last; i++) {
        // Slopes in the four corners, of the two pairs of cells in each direction
        const Real right = u[i + 1] - u[i], left_side = u[i] - u[i - 1], up = above[i] - u[i], down = u[i] - below[i];
        const Real x0 = left_side + (below[i] - below[i - 1]), y0 = down + (u[i - 1] - below[i - 1]);
        const Real x1 = right + (below[i + 1] - below[i]), y1 = down + (u[i + 1] - below[i + 1]);
        const Real x2 = left_side + (above[i] - above[i - 1]), y2 = up + (above[i - 1] - u[i - 1]);
        const Real x3 = right + (above[i + 1] - above[i]), y3 = up + (above[i + 1] - u[i + 1]);
        Real force = (xx[i] + xy[i]) * x0 + (xy[i] + yy[i]) * y0;
        force += (xy[i + 1] - xx[i + 1]) * x1 + (yy[i + 1] - xy[i + 1]) * y1;
        force += (xx_above[i] - xy_above[i]) * x2 + (xy_above[i] - yy_above[i]) * y2;
        force -= (xx_above[i + 1] + xy_above[i + 1]) * x3 + (xy_above[i + 1] + yy_above[i + 1]) * y3;
        force += (left[i] * v[i - 1] - left[i + 1] * v[i + 1]) + (bottom[i] * v_below[i] - top[i] * v_above[i]);
        next_v[i] = start_v[i] + (ratios[i] * (next_v[i] - start_v[i]) + step * inverse_masses[i] * force);
    }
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
    Real* __restrict next_u = stage < last_stage ? stageInputRow(context, stage + 1, 0, row) : context->uses_result_rows ? context->result_rows : result_u;
    Real* __restrict next_v = stage < last_stage ? stageInputRow(context, stage + 1, 1, row) : context->uses_result_rows ? context->result_rows + simulation->row_buffer_stride : result_v;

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

    for (int run = simulation->row_first_run[grid_row]; run < simulation->row_end_run[grid_row]; run++) {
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
    for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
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
        // Moving walls are only in the right place at wall_time. Before it and after it their value is not there
        // yet, or not any more
        if (simulation->preparation) acceleration += irregular->wall_push * context->wall_times[stage];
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

    if (simulation->trail[0]) addCharges(context, stage, row, first_column, last_column, next_v);
    if (simulation->drag_ratios) addDrag(context, stage, row, first_column, last_column, start_v, next_v);

    if (simulation->is_periodic[0]) {
        next_u[0] = next_u[columns];
        next_u[columns + 1] = next_u[1];
        if (simulation->drag_ratios) {
            next_v[0] = next_v[columns];
            next_v[columns + 1] = next_v[1];
        }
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
    if (!context->uses_result_rows) return;
    if (simulation->is_periodic[0]) {
        result_u[0] = next_u[0];
        result_u[columns + 1] = next_u[columns + 1];
        if (simulation->drag_ratios) {
            result_v[0] = next_v[0];
            result_v[columns + 1] = next_v[columns + 1];
        }
    }
    for (int run = simulation->row_first_fluid_run[grid_row]; run < simulation->row_end_fluid_run[grid_row]; run++) {
        const int run_start = simulation->fluid_runs[run].first_cell - first_cell;
        const int run_end = run_start + simulation->fluid_runs[run].cell_count;
        const int first = run_start > first_column ? run_start : first_column;
        const int last = run_end < last_column + 1 ? run_end : last_column + 1;
        for (int field = 0; field < 2; field++) {
            const Real* source = field == 0 ? next_u : next_v;
            Real* destination = field == 0 ? result_u : result_v;
            int i = first;
            if (!context->is_streaming) {
                if (first < last) memcpy(destination + first, source + first, (last - first) * sizeof(Real));
                continue;
            }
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

    // Every thread has its own context, and all of them swap the fields in the same way
    StepContext context;
    context.simulation = simulation;
    context.is_streaming = task->is_streaming;
    context.start = simulation->fields;
    context.result = simulation->next_fields;
    context.is_in_place = simulation->updates_in_place;
    context.thread_index = thread_index;
    context.thread_count = thread_count;
    context.first_row = first_row;
    context.last_row = last_row;
    context.band_edge_side = 0;
    if (context.is_in_place) {
        // The layers go on having two
        context.result.displacement = context.start.displacement;
        context.result.velocity = context.start.velocity;
        // The fields may have changed since the last call
        storeBandEdges(&context, 0);
        threadPoolBarrier(pool);
    }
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
    Real *const charge_values = simulation->charge_values + thread_index * (simulation->charge_value_count + CHARGE_ROWS * simulation->row_buffer_stride), *next_charge_value = charge_values;
    context.charge_moments = simulation->charge_moments + (size_t)thread_index * simulation->charge_count * CHARGE_MOMENTS;
    context.charge_rows = charge_values + simulation->charge_value_count;

    for (int step = 0, pass = 0;; pass++) {
        const int steps_left = task->max_step_count - step;
        const int pass_steps = steps_left < simulation->steps_per_pass ? steps_left : simulation->steps_per_pass;
        const int stage_count = 4 * pass_steps;
        context.stage_count = stage_count;
        context.uses_result_rows = context.is_streaming || (context.is_in_place && pass_steps == 1);
        step += pass_steps;
        for (int pass_step = 0; pass_step < pass_steps; pass_step++) {
            simulationStageValues(simulation, time, time_step, &context.boundary_values[4 * pass_step], &context.beam_factors[4 * pass_step]);
            // The density of a charge is the product of a function of the column and another one of the row
            for (int i = 0; i < CHARGE_MOMENTS / 2 * simulation->charge_count; i++) {
                const Charge* charge = &simulation->charges[i / 3];
                const int moment = i % 3;
                const Placement placement = motionPlacement(&charge->motion, charge->center, time + 0.5 * moment * time_step);
                const Vector2 position = placementPoint(&placement, charge->position), velocity = placementVelocity(&placement, charge->position);
                // Where a cell has its center in its index
                double column = (position.x + 1.0) / simulation->cell_size + 0.5, row = (position.y + 1.0) / simulation->cell_size + 0.5;
                const int n = simulation->cells_per_side;
                if (simulation->is_periodic[0]) column -= n * floor((column - 0.5) / n);
                if (simulation->is_periodic[1]) row -= n * floor((row - 0.5) / n);
                // Also far away they fit in an int
                column = fmin(fmax(column, -1e8), 1e8) + simulation->first_column;
                row = fmin(fmax(row, -1e8), 1e8) + simulation->first_row;
                const double radius = charge->radius / simulation->cell_size;
                const int reach = (int)ceil(CHARGE_REACH * radius);
                ChargeMoment* result = &context.charge_moments[CHARGE_MOMENTS * (i / 3) + 3 * pass_step + moment];
                result->first_column = (int)floor(column) - reach;
                result->first_row = (int)floor(row) - reach;
                result->count = 2 * reach + 3;
                const double factor = chargePresence(simulation, position) * charge->charge / (M_PI * charge->radius * charge->radius * sqrt(simulation->regular_coefficient));
                result->push = {(Real)(factor * velocity.y), (Real)(-factor * velocity.x)};
                if (i == 0 && pass_step == 0) next_charge_value = charge_values;
                Real* const tables[4] = {next_charge_value, next_charge_value + result->count, next_charge_value + 2 * result->count, next_charge_value + 3 * result->count};
                next_charge_value += 4 * result->count;
                for (int k = 0; k < result->count; k++) {
                    const double distances[4] = {result->first_column + k - column, result->first_column + k - 0.5 - column, result->first_row + k - row, result->first_row + k - 0.5 - row};
                    for (int table = 0; table < 4; table++) tables[table][k] = (Real)exp(-distances[table] * distances[table] / (radius * radius));
                }
                result->column_centers = tables[0];
                result->column_faces = tables[1];
                result->row_centers = tables[2];
                result->row_faces = tables[3];
            }
            for (int stage = 0; stage < 4; stage++) {
                const double* weights = STAGE_WEIGHTS[stage];
                context.wall_times[4 * pass_step + stage] = (Real)(time - simulation->wall_time + time_step * (0.5 * weights[1] + weights[2]));
            }
            time += time_step;
        }
        // What the current of a step has left until each stage, by the parabola of the three moments
        for (int moment = 0; moment < 3; moment++) {
            const double until_middle[3] = {5.0 / 24.0, 8.0 / 24.0, -1.0 / 24.0}, until_end[3] = {1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0};
            context.step_weights[moment] = time_step * until_end[moment];
            for (int stage = 0; stage < 4; stage++) context.charge_weights[stage][moment] = time_step * (STAGE_WEIGHTS[stage][1] * until_middle[moment] + STAGE_WEIGHTS[stage][2] * until_end[moment]);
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
        if (context.is_in_place) {
            context.band_edge_side ^= 1;
            storeBandEdges(&context, context.band_edge_side);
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
        if (simulation->trail[0]) {
            storeTrail(&context);
            threadPoolBarrier(pool);
        }

        SimulationFields previous_fields = context.start;
        context.start = context.result;
        context.result = previous_fields;
        if (task->is_finished[pass % 2]) break;
    }

    // The other threads don't read these again
    if (thread_index != 0) return;
    if (context.is_in_place) {
        // Both have the same grid here
        context.result.displacement = simulation->next_fields.displacement;
        context.result.velocity = simulation->next_fields.velocity;
    }
    simulation->fields = context.start;
    simulation->next_fields = context.result;
    simulation->time = time;
}

struct FoldTrailTask {
    Simulation* simulation;
    int next_row[2];
};

// Only the slope of the displacement plus the trail matters, so the slope of any function can go from one to the other. This
// takes what the displacement has over a limit, and then none of them grows forever nor loses precision. The trail only gets
// something where that changes. Not next to a wall with a fixed value, nor in the layers, where the displacement itself matters
static void foldTrailTask(ThreadPool* pool, int, int, void* data) {
    FoldTrailTask* task = (FoldTrailTask*)data;
    Simulation* simulation = task->simulation;
    const int columns = simulation->columns, rows = simulation->rows, stride = simulation->stride;
    const Real limit = simulation->max_displacement;
    Real* u = simulation->fields.displacement;
    const uint8_t* is_kept = simulation->displacement_is_kept;
    auto excess = [&](size_t cell) { return is_kept[cell] ? (Real)0 : u[cell] > limit ? u[cell] - limit : u[cell] < -limit ? u[cell] + limit : (Real)0; };
    int first_row, last_row;
    while (threadPoolNextItems(&task->next_row[0], rows + 2, 16, &first_row, &last_row)) {
        for (int row = first_row; row < last_row; row++) {
            // The rows and columns out of the grid are the ones of the other side if it is periodic
            const int wrapped_row = !simulation->is_periodic[1] ? row : row == 0 ? rows : row == rows + 1 ? 1 : row;
            const int lower_row = simulation->is_periodic[1] && wrapped_row == 1 ? rows : wrapped_row - 1;
            Real *left = simulation->trail[0] + (size_t)row * stride, *bottom = simulation->trail[1] + (size_t)row * stride;
            int first = columns + 1, last = 0;
            for (int i = 1; i <= columns && lower_row >= 0; i++) {
                const size_t cell = (size_t)wrapped_row * stride + i, below = (size_t)lower_row * stride + i;
                const Real own = excess(cell), below_excess = excess(below), left_excess = excess(i == 1 && simulation->is_periodic[0] ? cell + columns - 1 : cell - 1);
                if (own == below_excess && own == left_excess) continue;
                bottom[i] += own - below_excess;
                left[i] += own - left_excess;
                first = first < i ? first : i;
                last = i;
            }
            if (simulation->is_periodic[0]) {
                left[columns + 1] = left[1];
                bottom[columns + 1] = bottom[1];
                left[0] = left[columns];
                bottom[0] = bottom[columns];
                if (first == 1 || last == columns) first = 1, last = columns;
            }
            simulation->fold_row_starts[row] = first;
            simulation->fold_row_ends[row] = last;
        }
    }
    threadPoolBarrier(pool);
    while (threadPoolNextItems(&task->next_row[1], rows, 16, &first_row, &last_row)) {
        for (int row = first_row + 1; row <= last_row; row++) {
            for (size_t cell = (size_t)row * stride + 1; cell <= (size_t)row * stride + columns; cell++) u[cell] -= excess(cell);
            // The cells around those faces
            for (int face_row = row - 1; face_row <= row + 1; face_row++) {
                if (simulation->fold_row_ends[face_row] == 0) continue;
                const int start = simulation->fold_row_starts[face_row] - 1, end = simulation->fold_row_ends[face_row] + 1;
                if (simulation->trail_row_ends[row] == 0 || start < simulation->trail_row_starts[row]) simulation->trail_row_starts[row] = start > 1 ? start : 1;
                if (end > simulation->trail_row_ends[row]) simulation->trail_row_ends[row] = end < columns ? end : columns;
            }
        }
    }
}

struct ChangeDensityTask {
    PrepareTask* preparation;
    int next_row;
};

// When a lens moves, what does not change in each place is density * u_t: with it u and its flux across the boundary
// of the lens, stiffness * du/dn + density * u_t * (its velocity), are continuous. What it drags comes later, see updateDragTask
static void changeDensityTask(ThreadPool*, int, int, void* data) {
    ChangeDensityTask* task = (ChangeDensityTask*)data;
    PrepareTask* preparation = task->preparation;
    Simulation* simulation = preparation->simulation;
    const CutCells* cells = preparation->cells;
    const int n = simulation->cells_per_side, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    Real* v = simulation->fields.velocity;
    int first_row, last_row;
    while (threadPoolNextItems(&task->next_row, n, TILE_CELLS, &first_row, &last_row)) {
        const uint8_t* row_tiles = preparation->touched_tiles + first_row / TILE_CELLS * tiles_per_side;
        int first, last;
        for (int tile = 0; nextTouchedCells(row_tiles, 1, n, &tile, &first, &last);) for (int row = first_row; row < last_row; row++) {
            for (int column = first; column < last; column++) {
                const int cell = (row + 1) * cells->stride + column + 1;
                const double density = cells->volume[cell] > 0.0 ? cells->mass[cell] / cells->volume[cell] : 0.0, previous = preparation->density[cell];
                preparation->density[cell] = density;
                if (density == previous || density == 0.0 || previous == 0.0) continue;
                const Real factor = (Real)(previous / density);
                // The layers repeat the cells of the edges, and the corners the ones of the corners
                const int grid_row = row + simulation->first_row + 1, grid_column = column + simulation->first_column + 1;
                const int low_row = row == 0 ? 1 : grid_row, high_row = row == n - 1 ? simulation->rows : grid_row;
                const int low_column = column == 0 ? 1 : grid_column, high_column = column == n - 1 ? simulation->columns : grid_column;
                for (int i = low_row; i <= high_row; i++) {
                    for (int j = low_column; j <= high_column; j++) v[(size_t)i * simulation->stride + j] *= factor;
                }
            }
        }
    }
}

struct PushWallsTask {
    PrepareTask* preparation;
    int next_row;
};

// Moving walls are where they will be at wall_time. Before it, at the same place u has not arrived yet to
// the value of the wall, and it goes there as fast as the wall moves through the slope of u
static void pushWallsTask(ThreadPool*, int, int, void* data) {
    PushWallsTask* task = (PushWallsTask*)data;
    const PrepareTask* preparation = task->preparation;
    Simulation* simulation = preparation->simulation;
    const int n = simulation->cells_per_side, tiles_per_side = (n + TILE_CELLS - 1) / TILE_CELLS;
    const Real* u = simulation->fields.displacement;
    int first_row, last_row;
    while (threadPoolNextItems(&task->next_row, n, TILE_CELLS, &first_row, &last_row)) {
        int tile = 0, first, last;
        if (!nextTouchedCells(preparation->touched_tiles + first_row / TILE_CELLS * tiles_per_side, 1, n, &tile, &first, &last)) continue;
        for (int row = first_row + simulation->first_row + 1; row < last_row + simulation->first_row + 1; row++) {
            for (int i = simulation->row_first_irregular[row]; i < simulation->row_end_irregular[row]; i++) {
                const Vector2 velocity = preparation->wall_velocities[i];
                if (velocity.x == 0.0 && velocity.y == 0.0) continue;
                IrregularCell* irregular = &simulation->irregular_cells[i];
                const int cell = irregular->cell, column = cell % simulation->stride;
                int neighbors[4] = {cell - 1, cell + 1, cell - simulation->stride, cell + simulation->stride};
                if (simulation->is_periodic[0] && column == 1) neighbors[0] += n;
                if (simulation->is_periodic[0] && column == n) neighbors[1] -= n;
                if (simulation->is_periodic[1] && row == 1) neighbors[2] += n * simulation->stride;
                if (simulation->is_periodic[1] && row == n) neighbors[3] -= n * simulation->stride;
                double slopes[2] = {};
                for (int j = 0; j < 4; j++) {
                    if (irregular->neighbor_coefficients[j] <= 0) continue;
                    const double weight = irregular->neighbor_coefficients[j ^ 1] > 0 ? 0.5 : 1.0;
                    slopes[j / 2] += (j % 2 ? weight : -weight) * (u[neighbors[j]] - u[cell]) / simulation->cell_size;
                }
                irregular->wall_push = (Real)(velocity.x * slopes[0] + velocity.y * slopes[1]);
            }
        }
    }
}

// Interpolates a field between the centers of four cells. The position is in cells of the domain. NaN if some has no waves
static double fieldAt(const Simulation* simulation, const Real* field, Vector2 position) {
    const double x = position.x - 0.5, y = position.y - 0.5;
    const int column = (int)floor(x), row = (int)floor(y), n = simulation->cells_per_side;
    double sum = 0.0;
    for (int i = 0; i < 4; i++) {
        int cell_column = column + i % 2, cell_row = row + i / 2;
        if (simulation->is_periodic[0]) cell_column = (cell_column % n + n) % n;
        if (simulation->is_periodic[1]) cell_row = (cell_row % n + n) % n;
        const int grid_column = cell_column + simulation->first_column + 1, grid_row = cell_row + simulation->first_row + 1;
        if (grid_column < 1 || grid_column > simulation->columns || grid_row < 1 || grid_row > simulation->rows) return NAN;
        const int cell = grid_row * simulation->stride + grid_column;
        if (!simulation->has_fluid[cell]) return NAN;
        sum += (i % 2 ? x - column : column + 1 - x) * (i / 2 ? y - row : row + 1 - y) * field[cell];
    }
    return sum;
}

// Force of the waves over the free shapes, divided by their mass. It comes from their Lagrangian, L = density / 2 * u_t^2 -
// stiffness / 2 * |grad u|^2, that depends on where the shapes are. The momentum and the energy that the waves lose are the ones that
// the shapes get. Being n the normal of a wall, that goes out of the fluid, and V its velocity, for each unit of length it is
//
//     n L + (stiffness * du/dn + density * u_t * (V . n)) grad u
//
// It is measured in a contour a bit out of the wall, that moves with it: in the corners of the wall the slope is infinite. The momentum
// between both does not grow.
static void computeFreeAccelerations(Simulation* simulation, uint64_t shapes, Vector2* accelerations) {
    PrepareTask* task = simulation->preparation;
    const CutCells* cells = task->cells;
    const EdgeBuckets* buckets = cells->moving->buckets;
    const Scene* scene = task->scene;
    const int n = simulation->cells_per_side;
    const double cell_size = simulation->cell_size, square_speed = scene->wave_speed * scene->wave_speed;
    const double wall_distance = 2.0; // in cells, all the centers that are used are in the fluid
    const Real *u = simulation->fields.displacement, *v = simulation->fields.velocity;
    double areas[MAX_SHAPES] = {}; // negative if its curves go clockwise
    for (int i = buckets->fixed_edge_count; i < buckets->edge_count; i++) {
        const FlatEdge* edge = &buckets->moving_edges[i - buckets->fixed_edge_count];
        areas[surfaceMovingShape(edge->surface)] += 0.5 * (edge->start[0] * edge->end[1] - edge->end[0] * edge->start[1]);
    }
    for (int i = 0; i < scene->shape_count; i++) accelerations[i] = {};
    int contour_start = buckets->fixed_edge_count;
    for (int i = buckets->fixed_edge_count; i < buckets->edge_count; i++) {
        const FlatEdge* edge = &buckets->edges[i];
        const int first_edge = contour_start, shape_index = surfaceMovingShape(edge->surface);
        const bool is_last = i + 1 == buckets->edge_count || edge[1].contour != edge->contour || edge[1].start[0] != edge->end[0] || edge[1].start[1] != edge->end[1];
        if (is_last) contour_start = i + 1;
        if (!(shapes >> shape_index & 1)) continue;
        const Vector2 side = {edge->end[0] - edge->start[0], edge->end[1] - edge->start[1]};
        const double length = hypot(side.x, side.y);
        if (length == 0.0) continue;
        if (edge->shape_type == SHAPE_LENS) continue; // see below
        const double sign = (areas[shape_index] > 0.0 ? 1.0 : -1.0) * (edge->shape_type == SHAPE_CONTAINER ? -1.0 : 1.0);
        // Towards the fluid
        const Vector2 normal = {sign * side.y / length, -sign * side.x / length};
        const Vector2 velocity = cells->moving->placements[shape_index].velocity;
        // The edges are where they were at wall_time
        const double cells_moved = (simulation->time - simulation->wall_time) / cell_size;
        const Vector2 start = {edge->start[0] + cells_moved * velocity.x, edge->start[1] + cells_moved * velocity.y};
        // The turn to the next edge is an arc in the contour. Where the wall is concave it takes away what both edges have twice
        const FlatEdge* next = is_last ? &buckets->edges[first_edge] : edge + 1;
        const Vector2 next_side = {next->end[0] - next->start[0], next->end[1] - next->start[1]};
        const double turn = atan2(side.x * next_side.y - side.y * next_side.x, side.x * next_side.x + side.y * next_side.y);
        const int part_count = (int)ceil(length), arc_part_count = (int)ceil(wall_distance * fabs(turn));
        Vector2 force = {}; // the lengths are in cells
        for (int part = 0; part < part_count + arc_part_count; part++) {
            const bool is_arc = part >= part_count;
            const double t = is_arc ? 1.0 : (part + 0.5) / part_count, angle = is_arc ? turn * (part - part_count + 0.5) / arc_part_count : 0.0;
            const double part_length = is_arc ? sign * turn * wall_distance / arc_part_count : length / part_count;
            const Vector2 center = {start.x + t * side.x, start.y + t * side.y};
            if (center.x < 1e-6 || center.x > n - 1e-6 || center.y < 1e-6 || center.y > n - 1e-6) continue; // there is nothing there
            const Vector2 out = is_arc ? Vector2{cos(angle) * normal.x - sin(angle) * normal.y, sin(angle) * normal.x + cos(angle) * normal.y} : normal;
            const Vector2 point = {center.x + wall_distance * out.x, center.y + wall_distance * out.y};
            const double rate = fieldAt(simulation, v, point);
            Vector2 slope = {(fieldAt(simulation, u, {point.x + 0.5, point.y}) - fieldAt(simulation, u, {point.x - 0.5, point.y})) / cell_size,
                                   (fieldAt(simulation, u, {point.x, point.y + 0.5}) - fieldAt(simulation, u, {point.x, point.y - 0.5})) / cell_size};
            // Each face of the trail is half a cell before its center
            if (simulation->trail[0]) slope = {slope.x + fieldAt(simulation, simulation->trail[0], {point.x + 0.5, point.y}) / cell_size, slope.y + fieldAt(simulation, simulation->trail[1], {point.x, point.y + 0.5}) / cell_size};
            int position[2] = {(int)floor(point.x), (int)floor(point.y)};
            for (int axis = 0; axis < 2; axis++) position[axis] = simulation->is_periodic[axis] ? (position[axis] % n + n) % n : position[axis] < 0 ? 0 : position[axis] >= n ? n - 1 : position[axis];
            const int cell = (position[1] + 1) * cells->stride + position[0] + 1;
            if (isnan(rate + slope.x + slope.y) || cells->volume[cell] <= 0.0) continue; // next to another shape
            const double density = cells->mass[cell] / cells->volume[cell], stiffness = square_speed * (cells->stiffness ? cells->stiffness[cell] / cells->volume[cell] : 1.0);
            const double lagrangian = 0.5 * density * rate * rate - 0.5 * stiffness * (slope.x * slope.x + slope.y * slope.y);
            const double flux = stiffness * (slope.x * out.x + slope.y * out.y) + density * rate * (velocity.x * out.x + velocity.y * out.y);
            force = {force.x - part_length * (lagrangian * out.x + flux * slope.x), force.y - part_length * (lagrangian * out.y + flux * slope.y)};
        }
        const double inverse_mass = 1.0 / (fabs(areas[shape_index]) * cell_size * scene->shapes[shape_index].motion.free_density);
        accelerations[shape_index] = {accelerations[shape_index].x + inverse_mass * force.x, accelerations[shape_index].y + inverse_mass * force.y};
    }
    // A lens has a surface with some width, see moving_lens. The force is what the Lagrangian of the waves changes there when it moves.
    // With what it drags the waves depend on its velocity too: they have a part of the momentum of the lens, that has to change with it
    const uint64_t measured_shapes = task->measured_shapes;
    task->measured_shapes = 0;
    for (int shape_index = 0; shape_index < scene->shape_count; shape_index++) {
        if (!(shapes >> shape_index & 1) || scene->shapes[shape_index].type != SHAPE_LENS || areas[shape_index] == 0.0) continue;
        const Placement* placement = &cells->moving->placements[shape_index];
        const int tiles_per_side = cells->moving->tiles_per_side, cells_stride = cells->stride;
        const double square_velocity = (placement->velocity.x * placement->velocity.x + placement->velocity.y * placement->velocity.y) / square_speed, square_gamma = 1.0 / (1.0 - square_velocity);
        Vector2 force = {}, momentum = {};
        for (int tile = 0; tile < tiles_per_side * tiles_per_side; tile++) {
            if (!cells->lens_tiles[tile]) continue;
            const int first_row = tile / tiles_per_side * TILE_CELLS, first_column = tile % tiles_per_side * TILE_CELLS;
            for (int row = first_row; row < first_row + TILE_CELLS && row < n; row++) for (int column = first_column; column < first_column + TILE_CELLS && column < n; column++) {
                const int cell = (row + 1) * cells_stride + column + 1, own = simulationCell(simulation, column, row);
                if (cells->moving_lens[cell] != shape_index + 1 || cells->volume[cell] <= 0.0) continue;
                // Left, right, below and above
                const int offsets[4] = {-1, 1, -cells_stride, cells_stride}, grid_offsets[4] = {-1, 1, -simulation->stride, simulation->stride};
                const bool is_edge[4] = {column == 0, column == n - 1, row == 0, row == n - 1};
                double slopes[2] = {}, density_slopes[2] = {}, drag_slopes[2] = {}, inverse_slopes[2] = {}, squares[2] = {};
                const double volume = cells->volume[cell], inverse_stiffness = cells->stiffness ? volume / cells->stiffness[cell] : 1.0;
                bool is_valid = true;
                for (int side = 0; side < 4; side++) {
                    const int wrap = is_edge[side] ? (n - 1) * (side % 2 ? -1 : 1) : 0;
                    if (is_edge[side] && !simulation->is_periodic[side / 2]) {
                        is_valid = false;
                        break;
                    }
                    const int neighbor = is_edge[side] ? cell + wrap * (side < 2 ? 1 : cells_stride) : cell + offsets[side];
                    const int other = is_edge[side] ? own + wrap * (side < 2 ? 1 : simulation->stride) : own + grid_offsets[side];
                    if (!simulation->has_fluid[other] || cells->volume[neighbor] <= 0.0) {
                        is_valid = false;
                        break;
                    }
                    const double sign = side % 2 ? 0.5 : -0.5, other_volume = cells->volume[neighbor], trail_slope = simulation->trail[0] ? (double)simulation->trail[side / 2][side == 1 ? own + 1 : side == 3 ? own + simulation->stride : own] : 0.0;
                    const double difference = ((double)(u[other] - u[own]) + (side % 2 ? trail_slope : -trail_slope)) / cell_size;
                    const double other_inverse = cells->stiffness ? other_volume / cells->stiffness[neighbor] : 1.0, face_stiffness = 2.0 / (inverse_stiffness + other_inverse);
                    slopes[side / 2] += sign * difference;
                    density_slopes[side / 2] += sign * (cells->mass[neighbor] / other_volume - cells->mass[cell] / volume) / cell_size;
                    drag_slopes[side / 2] += sign * (cells->drag_density[neighbor] / other_volume - cells->drag_density[cell] / volume) / cell_size;
                    inverse_slopes[side / 2] += sign * (other_inverse - inverse_stiffness) / cell_size;
                    squares[side / 2] += 0.5 * face_stiffness * face_stiffness * difference * difference;
                }
                if (!is_valid) continue;
                const double rate = v[own], dragged_rate = rate + placement->velocity.x * slopes[0] + placement->velocity.y * slopes[1], excess = cells->drag_density[cell] / volume;
                double parts[2];
                for (int axis = 0; axis < 2; axis++) {
                    parts[axis] = -0.5 * density_slopes[axis] * rate * rate - 0.5 * square_speed * inverse_slopes[axis] * (squares[0] + squares[1])
                        + 0.5 * drag_slopes[axis] * (rate * rate - square_gamma * dragged_rate * dragged_rate);
                }
                force = {force.x + parts[0], force.y + parts[1]};
                const double along = excess * square_gamma * dragged_rate, extra = excess * square_gamma * square_gamma * dragged_rate * dragged_rate / square_speed;
                momentum = {momentum.x + along * slopes[0] + extra * placement->velocity.x, momentum.y + along * slopes[1] + extra * placement->velocity.y};
            }
        }
        const double inverse_mass = 1.0 / (fabs(areas[shape_index]) * scene->shapes[shape_index].motion.free_density); // without the area of a cell, that is in both
        if (measured_shapes >> shape_index & 1 && task->previous_duration > 0.0) {
            const Vector2 previous = task->lens_momenta[shape_index];
            force = {force.x - (momentum.x - previous.x) / task->previous_duration, force.y - (momentum.y - previous.y) / task->previous_duration};
        }
        task->lens_momenta[shape_index] = momentum;
        task->measured_shapes |= (uint64_t)1 << shape_index;
        accelerations[shape_index] = {inverse_mass * force.x, inverse_mass * force.y};
    }
}

// Takes the moving shapes to where they will be at the middle of the next steps. What is around them is
// computed again, and the cells that they cover or uncover are put right.
static void moveShapes(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step) {
    PrepareTask* task = simulation->preparation;
    CutCells* cells = task->cells;
    const Scene* scene = task->scene;
    const int n = simulation->cells_per_side, stride = cells->stride;
    MovingGeometry* moving = cells->moving;
    // Until now, with what is left of the last movement
    const uint64_t free_shapes = task->free_shapes & ~task->held_shapes;
    const double max_free_speed = MAX_SHAPE_SPEED * task->slowest_speed;
    Vector2 accelerations[MAX_SHAPES];
    if (free_shapes) computeFreeAccelerations(simulation, free_shapes, accelerations);
    for (int i = 0; i < scene->shape_count && free_shapes; i++) {
        if (!(free_shapes >> i & 1)) continue;
        Vector2* velocity = &task->free_velocities[i];
        *velocity = {velocity->x + 0.5 * task->previous_duration * accelerations[i].x, velocity->y + 0.5 * task->previous_duration * accelerations[i].y};
    }
    task->steps_per_movement = task->own_steps_per_movement;
    bool is_dragging = false;
    for (int pass = 0; pass < 2; pass++) {
        // What is dragged goes to its target slower as it gets near, and never faster than what any shape can
        for (int i = 0; i < scene->shape_count; i++) {
            const Vector2 left = {task->target_shifts[i].x - task->shifts[i].x, task->target_shifts[i].y - task->shifts[i].y};
            const double distance = hypot(left.x, left.y), duration = task->steps_per_movement * time_step;
            moving->shift_velocities[i] = {};
            if (free_shapes >> i & 1) {
                is_dragging = true;
                Vector2 velocity = {task->free_velocities[i].x + 0.5 * duration * accelerations[i].x, task->free_velocities[i].y + 0.5 * duration * accelerations[i].y};
                const double speed = hypot(velocity.x, velocity.y);
                if (speed > max_free_speed) velocity = {velocity.x * max_free_speed / speed, velocity.y * max_free_speed / speed};
                moving->shift_velocities[i] = velocity;
                if (speed > MAX_SLOW_SPEED * task->slowest_speed) task->steps_per_movement = 1;
                continue;
            }
            if (distance == 0.0) continue;
            is_dragging = true;
            const double max_speed = fmax(MAX_SHAPE_SPEED * task->slowest_speed - moving->own_speeds[i], 0.0);
            const bool is_last = distance < 0.01 * simulation->cell_size;
            const double speed = fmin(distance / (is_last ? duration : fmax(DRAG_DELAY / scene->wave_speed, 2.0 * time_step)), max_speed);
            moving->shift_velocities[i] = {speed * left.x / distance, speed * left.y / distance};
            if (moving->own_speeds[i] + speed > MAX_SLOW_SPEED * task->slowest_speed) task->steps_per_movement = 1;
        }
        if (task->steps_per_movement == task->own_steps_per_movement) break; // with other duration, again
    }
    const double duration = task->steps_per_movement * time_step;
    simulation->wall_time = simulation->time + 0.5 * duration;
    task->previous_duration = duration;
    for (int i = 0; i < scene->shape_count; i++) {
        if (task->free_shapes >> i & 1) task->free_velocities[i] = moving->shift_velocities[i];
    }
    for (int i = 0; i < scene->shape_count && is_dragging; i++) {
        const Vector2 velocity = moving->shift_velocities[i], previous = task->shifts[i], target = task->target_shifts[i];
        moving->shifts[i] = {previous.x + 0.5 * duration * velocity.x, previous.y + 0.5 * duration * velocity.y};
        task->shifts[i] = {previous.x + duration * velocity.x, previous.y + duration * velocity.y};
        // Without rounding errors
        if (!(free_shapes >> i & 1) && hypot(target.x - task->shifts[i].x, target.y - task->shifts[i].y) < 1e-6 * simulation->cell_size) task->shifts[i] = target;
    }
    if (!is_dragging) memcpy(moving->shifts, task->shifts, sizeof(moving->shifts));

    cutCellsMove(cells, pool, thread_count, scene, simulation->wall_time);
    task->traced_tiles = cells->moving->tiles[0];
    task->touched_tiles = cells->moving->tiles[1];
    if (!memchr(task->touched_tiles, 1, (size_t)moving->tiles_per_side * moving->tiles_per_side)) {
        task->is_resting = !is_dragging && moving->max_speed == 0.0 && task->free_shapes == 0;
        return;
    }
    simulation->movement_count++;
    if (simulation->drag_ratios) {
        DragTask drag_task = {task, true, {}};
        threadPoolRun(pool, thread_count, measureDragTask, &drag_task);
    }
    task->changed_cell_count = task->next_cleaned[0] = task->next_cleaned[1] = task->next_kind = task->next_group = task->next_classified = task->next_weighed = task->next_taking = task->next_giving = task->next_written = 0;
    threadPoolRun(pool, thread_count, prepareTask, task);
    if (task->density) {
        ChangeDensityTask change_task = {task, 0};
        threadPoolRun(pool, thread_count, changeDensityTask, &change_task);
    }

    // There are few of these cells
    Real *u = simulation->fields.displacement, *v = simulation->fields.velocity;
    const double cell_size = simulation->cell_size, inverse_square_speed = 1.0 / (scene->wave_speed * scene->wave_speed);
    int uncovered_count = 0;
    const int max_uncovered_count = (int)((size_t)stride * stride / MAX_UNCOVERED_FRACTION);
    const uint8_t just_uncovered = 2; // in has_fluid, only here
    for (int i = 0; i < task->changed_cell_count; i++) {
        const int cell = simulationCell(simulation, task->changed_cells[i] % stride - 1, task->changed_cells[i] / stride - 1);
        if (simulation->has_fluid[cell]) {
            simulation->has_fluid[cell] = just_uncovered;
            continue;
        }
        // What a covered cell had is not lost: the equations of the cells with a moving wall have already moved it, see growth
        u[cell] = v[cell] = 0;
        simulation->next_fields.displacement[cell] = simulation->next_fields.velocity[cell] = 0;
    }
    for (int changed = 0; changed < task->changed_cell_count; changed++) {
        const int cell = task->changed_cells[changed], column = cell % stride - 1, row = cell / stride - 1;
        const int grid_cell = simulationCell(simulation, column, row);
        if (!simulation->has_fluid[grid_cell] || uncovered_count == max_uncovered_count) continue;
        // The edges without layers are the ones of the grid
        int neighbors[4] = {grid_cell - 1, grid_cell + 1, grid_cell - simulation->stride, grid_cell + simulation->stride};
        if (simulation->is_periodic[0] && column == 0) neighbors[0] += n;
        if (simulation->is_periodic[0] && column == n - 1) neighbors[1] -= n;
        if (simulation->is_periodic[1] && row == 0) neighbors[2] += n * simulation->stride;
        if (simulation->is_periodic[1] && row == n - 1) neighbors[3] -= n * simulation->stride;
        UncoveredCell* uncovered = &task->uncovered_cells[uncovered_count++];
        *uncovered = {};
        CellFluxes fluxes;
        computeCellFluxes(&fluxes, scene, cells, task->states, task->main_surfaces, column, row);
        uncovered->cell = grid_cell;
        uncovered->flux_sum = fluxes.diagonal;
        uncovered->wall_velocity = fluxes.wall_velocity;
        uncovered->growth = fluxes.growth;
        for (int i = 0; i < fluxes.source_count; i++) {
            const BoundaryCondition* condition = &scene->boundary_conditions[fluxes.sources[i].boundary_condition];
            uncovered->wall_values += fluxes.sources[i].coefficient * boundaryValue(simulation, condition, simulation->time);
        }
        // First only with the neighbors that already had fluid
        double sum = fluxes.diagonal;
        for (int i = 0; i < 4; i++) {
            uncovered->neighbors[i] = neighbors[i];
            uncovered->fluxes[i] = fmax(fluxes.neighbors[i], 0.0);
            if (simulation->trail[0]) uncovered->trail_slopes[i] = (i % 2 ? 1.0 : -1.0) * simulation->trail[i / 2][grid_cell + (i == 1 ? 1 : i == 3 ? simulation->stride : 0)];
            sum -= fluxes.neighbors[i] + fluxes.corners[i];
            if (uncovered->fluxes[i] == 0.0) continue;
            if (simulation->has_fluid[neighbors[i]] == just_uncovered) continue;
            sum += uncovered->fluxes[i];
            uncovered->displacement += uncovered->fluxes[i] * (u[neighbors[i]] + uncovered->trail_slopes[i]);
            uncovered->velocity += uncovered->fluxes[i] * v[neighbors[i]];
        }
        uncovered->flux_sum = fmax(uncovered->flux_sum, 1e-9);
        uncovered->displacement = sum > 1e-9 ? (uncovered->displacement + uncovered->wall_values) / sum : 0.0;
        uncovered->velocity = sum > 1e-9 ? uncovered->velocity / sum : 0.0;
    }
    for (int i = 0; i < uncovered_count; i++) {
        const UncoveredCell* uncovered = &task->uncovered_cells[i];
        u[uncovered->cell] = (Real)uncovered->displacement;
        v[uncovered->cell] = (Real)uncovered->velocity;
    }
    for (int i = 0; i < task->changed_cell_count; i++) {
        uint8_t* has_fluid = &simulation->has_fluid[simulationCell(simulation, task->changed_cells[i] % stride - 1, task->changed_cells[i] / stride - 1)];
        *has_fluid = *has_fluid != 0;
    }
    // The values that agree with the boundary. They can depend on other uncovered cells, but
    // always less than on the rest, and this is enough
    for (int sweep = 0; sweep < 8; sweep++) {
        for (int i = 0; i < uncovered_count; i++) {
            UncoveredCell* uncovered = &task->uncovered_cells[i];
            double u_sum = uncovered->wall_values, v_sum = 0.0;
            Vector2 slope = {};
            const double center_u = u[uncovered->cell];
            for (int j = 0; j < 4; j++) {
                const double flux = uncovered->fluxes[j];
                if (flux == 0.0) continue;
                u_sum += flux * (u[uncovered->neighbors[j]] + uncovered->trail_slopes[j]);
                v_sum += flux * v[uncovered->neighbors[j]];
                const double difference = (j % 2 ? 1.0 : -1.0) * (u[uncovered->neighbors[j]] - center_u) / cell_size;
                const double weight = uncovered->fluxes[j ^ 1] > 0.0 ? 0.5 : 1.0;
                if (j < 2) slope.x += weight * difference;
                else slope.y += weight * difference;
            }
            // How fast u changes in a point where a wall passes, if it does not change in the wall
            const double wall_rate = -uncovered->wall_velocity.x * slope.x - uncovered->wall_velocity.y * slope.y;
            u_sum -= 0.5 * duration * wall_rate + cell_size * inverse_square_speed * uncovered->growth * v[uncovered->cell];
            uncovered->displacement = u_sum / uncovered->flux_sum;
            if (uncovered->wall_velocity.x != 0.0 || uncovered->wall_velocity.y != 0.0) uncovered->velocity = (v_sum + wall_rate) / uncovered->flux_sum;
        }
        for (int i = 0; i < uncovered_count; i++) {
            const UncoveredCell* uncovered = &task->uncovered_cells[i];
            u[uncovered->cell] = (Real)uncovered->displacement;
            v[uncovered->cell] = (Real)uncovered->velocity;
        }
    }
    if (simulation->drag_ratios) {
        DragTask drag_task = {task, true, {}};
        threadPoolRun(pool, thread_count, updateDragTask, &drag_task);
    }
    if (simulation->has_layers) {
        const uint8_t* tiles = task->touched_tiles;
        const int tiles_per_side = cells->moving->tiles_per_side;
        bool has_changed[4] = {};
        for (int i = 0; i < tiles_per_side; i++) {
            has_changed[EDGE_LEFT] |= tiles[i * tiles_per_side] != 0;
            has_changed[EDGE_RIGHT] |= tiles[i * tiles_per_side + tiles_per_side - 1] != 0;
            has_changed[EDGE_BOTTOM] |= tiles[i] != 0;
            has_changed[EDGE_TOP] |= tiles[(tiles_per_side - 1) * tiles_per_side + i] != 0;
        }
        if (has_changed[0] || has_changed[1] || has_changed[2] || has_changed[3]) computeLayers(task, has_changed);
    }
    PushWallsTask push_task = {task, 0};
    threadPoolRun(pool, thread_count, pushWallsTask, &push_task);
}

static int advanceSteps(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds) {
    const int columns = simulation->columns, rows = simulation->rows;
    if (thread_count > rows / MIN_BAND_ROWS) thread_count = rows / MIN_BAND_ROWS;
    if (thread_count < 1) thread_count = 1;
    AdvanceTask task = {};
    task.simulation = simulation;
    task.time_step = time_step;
    task.max_step_count = max_step_count;
    task.max_seconds = max_seconds;
    task.is_streaming = !simulation->updates_in_place && columns >= simulation->min_streaming_cells && thread_count >= MIN_STREAMING_THREADS;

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
                const int first_run = simulation->row_first_fluid_run[row], last_run = simulation->row_end_fluid_run[row] - 1;
                if (first_run > last_run) continue;
                const int span = simulation->fluid_runs[last_run].first_cell + simulation->fluid_runs[last_run].cell_count - simulation->fluid_runs[first_run].first_cell;
                const bool is_layer_row = row <= simulation->first_row || row > simulation->first_row + simulation->cells_per_side;
                work += (layer_cost - 1.0) * (is_layer_row ? columns : columns - simulation->cells_per_side);
                work += row_cost + span + irregular_cost * (simulation->row_end_irregular[row] - simulation->row_first_irregular[row]);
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
            Real* v = simulation->fields.velocity + (size_t)row * simulation->stride;
            if (!simulation->drag_ratios) continue;
            v[0] = v[columns];
            v[columns + 1] = v[1];
        }
    }
    threadPoolRun(pool, thread_count, advanceTask, &task);
    return task.step_count;
}

int simulationAdvance(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds) {
    if (thread_count > pool->thread_count) thread_count = pool->thread_count;
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (max_step_count < 1) max_step_count = 1;
    if (!simulation->preparation && !simulation->trail[0]) return advanceSteps(simulation, pool, thread_count, time_step, max_step_count, max_seconds);
    // If the shapes move once for every two steps, it is the same two when they are not asked for together, so
    // that the result does not depend on it. The same with the trail
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    PrepareTask* preparation = simulation->preparation;
    for (int step_count = 0;;) {
        if (simulation->trail[0] && simulation->steps_until_fold == 0) {
            FoldTrailTask fold_task = {simulation, {}};
            threadPoolRun(pool, thread_count, foldTrailTask, &fold_task);
            simulation->steps_until_fold = STEPS_PER_FOLD;
            if (preparation) {
                updateStaticField(simulation, pool, thread_count);
                includeStaticField(simulation);
            }
        }
        if (preparation && preparation->steps_left == 0) {
            if (!preparation->is_resting) moveShapes(simulation, pool, thread_count, time_step);
            preparation->steps_left = preparation->is_resting ? max_step_count - step_count : preparation->steps_per_movement;
        }
        int wanted_steps = max_step_count - step_count;
        if (preparation && preparation->steps_left < wanted_steps) wanted_steps = preparation->steps_left;
        if (simulation->trail[0] && simulation->steps_until_fold < wanted_steps) wanted_steps = simulation->steps_until_fold;
        clock_gettime(CLOCK_MONOTONIC, &now);
        const double seconds_left = max_seconds - ((double)(now.tv_sec - start.tv_sec) + (double)(now.tv_nsec - start.tv_nsec) * 1e-9);
        const int done_steps = advanceSteps(simulation, pool, thread_count, time_step, wanted_steps, !preparation || preparation->is_resting ? seconds_left : INFINITY);
        if (preparation) preparation->steps_left -= done_steps;
        if (simulation->trail[0]) simulation->steps_until_fold -= done_steps;
        step_count += done_steps;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (step_count == max_step_count || (double)(now.tv_sec - start.tv_sec) + (double)(now.tv_nsec - start.tv_nsec) * 1e-9 >= max_seconds) return step_count;
    }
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
    const Real* wave = simulationWave(simulation);
    float max_amplitude = 0.0f;
    for (int row = first_row; row < last_row; row++) {
        for (int column = 0; column < vertices_per_side; column++) {
            double sum = 0.0;
            int count = 0;
            for (int i = 0; i < cells_per_vertex; i++) {
                int cell = simulationCell(simulation, column * cells_per_vertex, row * cells_per_vertex + i);
                for (int j = 0; j < cells_per_vertex; j++, cell++) {
                    if (!simulation->has_fluid[cell] || simulation->center_is_solid[cell]) continue;
                    sum += wave[cell];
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
    float* electric_field; // if it isn't null only this is written
};

// The slopes of the trail from each cell of a row to the ones around it, that are added to the differences of the displacement.
// Without charges they are zeros
struct TrailRows {
    const Real *left_below, *left, *left_above, *bottom, *top; // as in addCharges
};

static TrailRows trailRows(const Simulation* simulation, Real* const slopes[2], int row) {
    static const Real zeros[MAX_CELLS_PER_SIDE + 2 * LAYER_CELLS + 2] = {};
    if (!slopes[0]) return {zeros + 1, zeros + 1, zeros + 1, zeros + 1, zeros + 1};
    const size_t stride = simulation->stride;
    const Real *left = slopes[0] + row * stride + simulation->first_column, *bottom = slopes[1] + row * stride + simulation->first_column;
    return {left - stride, left, left + stride, bottom, bottom + stride};
}

static void writeQuantityTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    WriteQuantityTask* task = (WriteQuantityTask*)data;
    const Simulation* simulation = task->simulation;
    const int vertices_per_side = task->vertices_per_side, n = simulation->cells_per_side, stride = simulation->stride;
    const int cells_per_vertex = n / vertices_per_side, first_column = simulation->first_column;
    const int first_row = vertices_per_side * thread_index / thread_count, last_row = vertices_per_side * (thread_index + 1) / thread_count;
    float max_value = 0.0f;
    float sums[MAX_CELLS_PER_SIDE], values[MAX_CELLS_PER_SIDE + 2], horizontal[MAX_CELLS_PER_SIDE + 2], vertical[MAX_CELLS_PER_SIDE + 2];
    int counts[MAX_CELLS_PER_SIDE]; // the stack of the threads is small, see threadPoolInitialize
    for (int row = first_row; row < last_row; row++) {
        float* field = task->electric_field ? task->electric_field + 2 * (size_t)row * vertices_per_side : nullptr;
        if (field) memset(field, 0, 2 * vertices_per_side * sizeof(float));
        memset(sums, 0, vertices_per_side * sizeof(float));
        memset(counts, 0, vertices_per_side * sizeof(int));
        for (int domain_row = row * cells_per_vertex + 1; domain_row <= (row + 1) * cells_per_vertex; domain_row++) {
            const int grid_row = domain_row + simulation->first_row, first_cell = grid_row * stride + first_column; // the columns start at 1
            const Real *u = simulation->fields.displacement + first_cell, *wave = simulationWave(simulation) + first_cell;
            const bool is_electric = task->quantity == QUANTITY_ELECTRIC_FIELD;
            if (task->quantity == QUANTITY_ENERGY || is_electric) {
                // Half of the energy of each flux belongs to each of its two cells. What is
                // stored in the boundaries is not included
                // The electric field is the slope turned by 90 degrees, multiplied by c / epsilon
                const Real* v = simulation->fields.velocity + first_cell;
                const float field_factor = (float)(0.5 / sqrt(simulation->regular_coefficient));
                const double* mass = simulation->mass + first_cell;
                const int lower_row = simulation->is_periodic[1] && grid_row == 1 ? n : grid_row - 1;
                const int upper_row = simulation->is_periodic[1] && grid_row == n ? 1 : grid_row + 1;
                const Real* below = simulation->fields.displacement + lower_row * stride + first_column;
                const Real* above = simulation->fields.displacement + upper_row * stride + first_column;
                const int before_first = simulation->is_periodic[0] ? n : 0, after_last = simulation->is_periodic[0] ? 1 : n + 1;
                const TrailRows trail = trailRows(simulation, simulation->trail, grid_row), start = trailRows(simulation, simulation->static_slopes, grid_row);
                for (int j = simulation->row_first_run[grid_row]; j < simulation->row_end_run[grid_row]; j++) {
                    const RegularRun* run = &simulation->regular_runs[j];
                    const int first = run->first_cell - first_cell;
                    const float density = (float)mass[first], coefficient = 0.5f * (float)run->coefficient, field_coefficient = field_factor * density * (float)run->coefficient;
                    const int last = first + run->cell_count - 1;
                    for (int i = first; i <= last; i++) {
                        const float left = (float)(u[i - 1] - u[i] - (trail.left[i] + start.left[i])), right = (float)(u[i + 1] - u[i] + (trail.left[i + 1] + start.left[i + 1]));
                        const float bottom = (float)(below[i] - u[i] - (trail.bottom[i] + start.bottom[i])), top = (float)(above[i] - u[i] + (trail.top[i] + start.top[i])), velocity = (float)v[i];
                        horizontal[i] = field_coefficient * (top - bottom);
                        vertical[i] = field_coefficient * (left - right);
                        values[i] = is_electric ? sqrtf(horizontal[i] * horizontal[i] + vertical[i] * vertical[i])
                                                : 0.5f * density * (velocity * velocity + coefficient * (left * left + right * right + bottom * bottom + top * top));
                    }
                    // The ones with a neighbor at the other side of the domain
                    const int edge_cells[2] = {1, n}, neighbors_across[2] = {n, 1};
                    for (int k = 0; k < 2 && simulation->is_periodic[0]; k++) {
                        const int i = edge_cells[k];
                        if (i < first || i > last) continue;
                        const int inner = k == 0 ? i + 1 : i - 1;
                        const float side = (float)(u[neighbors_across[k]] - u[i] + (k == 0 ? -(trail.left[i] + start.left[i]) : (trail.left[i + 1] + start.left[i + 1]))), other_side = (float)(u[inner] - u[i] + (k == 0 ? (trail.left[i + 1] + start.left[i + 1]) : -(trail.left[i] + start.left[i])));
                        const float bottom = (float)(below[i] - u[i] - (trail.bottom[i] + start.bottom[i])), top = (float)(above[i] - u[i] + (trail.top[i] + start.top[i])), velocity = (float)v[i];
                        horizontal[i] = field_coefficient * (top - bottom);
                        vertical[i] = field_coefficient * (k == 0 ? side - other_side : other_side - side);
                        values[i] = is_electric ? sqrtf(horizontal[i] * horizontal[i] + vertical[i] * vertical[i])
                                                : 0.5f * density * (velocity * velocity + coefficient * (side * side + other_side * other_side + bottom * bottom + top * top));
                    }
                }
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const int i = irregular->cell - first_cell;
                    const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                    const Real neighbors[4] = {u[left], u[right], below[i], above[i]};
                    const Real corners[4] = {below[left], below[right], above[left], above[right]};
                    const double slopes[4] = {-(trail.left[i] + start.left[i]), (trail.left[i + 1] + start.left[i + 1]), -(trail.bottom[i] + start.bottom[i]), (trail.top[i] + start.top[i])};
                    double corner_slopes[4], start_corner_slopes[4], sum = 0.0;
                    trailCornerSlopes(corner_slopes, trail.left_below, trail.left, trail.left_above, trail.bottom, trail.top, i);
                    trailCornerSlopes(start_corner_slopes, start.left_below, start.left, start.left_above, start.bottom, start.top, i);
                    for (int k = 0; k < 4; k++) {
                        const double difference = neighbors[k] - u[i] + slopes[k], corner_difference = corners[k] - u[i] + corner_slopes[k] + start_corner_slopes[k];
                        sum += irregular->neighbor_coefficients[k] * difference * difference + irregular->corner_coefficients[k] * corner_difference * corner_difference;
                    }
                    if (is_electric) {
                        const Real *fluxes = irregular->neighbor_coefficients, *corner_fluxes = irregular->corner_coefficients;
                        double differences[4], corner_differences[4], slope[2];
                        for (int k = 0; k < 4; k++) {
                            differences[k] = neighbors[k] - u[i] + slopes[k];
                            corner_differences[k] = corners[k] - u[i] + corner_slopes[k] + start_corner_slopes[k];
                        }
                        const bool has_corners = corner_fluxes[0] != 0 || corner_fluxes[1] != 0 || corner_fluxes[2] != 0 || corner_fluxes[3] != 0;
                        const double highest = fmax(fmax(fluxes[0], fluxes[1]), fmax(fluxes[2], fluxes[3]));
                        for (int axis = 0; axis < 2; axis++) {
                            const double before = fluxes[2 * axis], after = fluxes[2 * axis + 1];
                            slope[axis] = after * differences[2 * axis + 1] - before * differences[2 * axis];
                            // In a cut cell only what is open counts
                            if (!has_corners && before + after > 0.0) slope[axis] *= 2.0 * highest / (before + after);
                        }
                        slope[0] += corner_fluxes[1] * corner_differences[1] + corner_fluxes[3] * corner_differences[3] - corner_fluxes[0] * corner_differences[0] - corner_fluxes[2] * corner_differences[2];
                        slope[1] += corner_fluxes[2] * corner_differences[2] + corner_fluxes[3] * corner_differences[3] - corner_fluxes[0] * corner_differences[0] - corner_fluxes[1] * corner_differences[1];
                        horizontal[i] = (float)(field_factor * mass[i] * slope[1]);
                        vertical[i] = (float)(-field_factor * mass[i] * slope[0]);
                        values[i] = hypotf(horizontal[i], vertical[i]);
                        continue;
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
                    sums[column] += task->quantity == QUANTITY_ENERGY || is_electric ? values[i] : (float)(wave[i] * wave[i]);
                    counts[column]++;
                    if (field) field[2 * column] += horizontal[i], field[2 * column + 1] += vertical[i];
                }
            }
        }
        for (int column = 0; field && column < vertices_per_side; column++) {
            const float factor = 2 * counts[column] < cells_per_vertex * cells_per_vertex ? 0.0f : 1.0f / (float)counts[column];
            field[2 * column] *= factor;
            field[2 * column + 1] *= factor;
        }
        if (field) continue;
        float* averages = task->averages + (size_t)row * vertices_per_side;
        float* vertices = task->vertices + (size_t)row * vertices_per_side;
        for (int column = 0; column < vertices_per_side; column++) {
            const bool is_solid = 2 * counts[column] < cells_per_vertex * cells_per_vertex;
            float value = is_solid ? 0.0f : sums[column] / (float)counts[column];
            if (task->quantity == QUANTITY_ENERGY || task->quantity == QUANTITY_ELECTRIC_FIELD) {
                averages[column] = value;
            } else {
                if (task->average_weight < 1.0f) value = averages[column] + task->average_weight * (value - averages[column]);
                averages[column] = value;
                value = task->quantity == QUANTITY_INTENSITY ? 2.0f * value : sqrtf(2.0f * value);
            }
            max_value = !is_solid && value > max_value ? value : max_value;
            vertices[column] = is_solid ? task->solid_value : value;
        }
    }
    task->max_values[thread_index] = max_value;
}

float simulationWriteQuantity(const Simulation* simulation, ThreadPool* pool, int thread_count, Quantity quantity, float* averages, float average_weight,
                              float* vertices, int vertices_per_side, float solid_value) {
    WriteQuantityTask task = {simulation, quantity, averages, average_weight, vertices, vertices_per_side, solid_value, {}, nullptr};
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
    float max_value = 0.0f;
    for (float value : task.max_values) max_value = fmaxf(max_value, value);
    return max_value;
}

void simulationElectricField(const Simulation* simulation, ThreadPool* pool, int thread_count, float* electric_field, int vertices_per_side) {
    WriteQuantityTask task = {simulation, QUANTITY_ELECTRIC_FIELD, nullptr, 1.0f, nullptr, vertices_per_side, 0.0f, {}, electric_field};
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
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
            const TrailRows trail = trailRows(simulation, simulation->trail, grid_row), start = trailRows(simulation, simulation->static_slopes, grid_row);
            memset(flows_x, 0, (n + 2) * sizeof(float));
            memset(flows_y, 0, (n + 2) * sizeof(float));
            // With the energy of simulationWriteQuantity, a cell gives k * (u - u') * (v + v') / 2 to each neighbor,
            // where k is the coefficient of the flux by the mass. Half of the way is in each cell
            for (int j = simulation->row_first_run[grid_row]; j < simulation->row_end_run[grid_row]; j++) {
                const RegularRun* run = &simulation->regular_runs[j];
                const int first = run->first_cell - first_cell, last = first + run->cell_count - 1;
                const float factor = (float)(0.25 * simulation->cell_size * mass[first] * run->coefficient);
                for (int i = first; i <= last; i++) {
                    flows_x[i] = factor * (float)((u[i] - u[i + 1] - (trail.left[i + 1] + start.left[i + 1])) * (v[i] + v[i + 1]) - (u[i] - u[i - 1] + (trail.left[i] + start.left[i])) * (v[i] + v[i - 1]));
                    flows_y[i] = factor * (float)((u[i] - u[i + upper] - (trail.top[i] + start.top[i])) * (v[i] + v[i + upper]) - (u[i] - u[i + lower] + (trail.bottom[i] + start.bottom[i])) * (v[i] + v[i + lower]));
                }
                // The ones with a neighbor at the other side of the domain
                for (int i = 1; i <= n && simulation->is_periodic[0]; i += n - 1) {
                    if (i < first || i > last) continue;
                    const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                    flows_x[i] = factor * (float)((u[i] - u[right] - (trail.left[i + 1] + start.left[i + 1])) * (v[i] + v[right]) - (u[i] - u[left] + (trail.left[i] + start.left[i])) * (v[i] + v[left]));
                }
            }
            for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
                const IrregularCell* irregular = &simulation->irregular_cells[j];
                const int i = irregular->cell - first_cell;
                const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                const int neighbors[4] = {left, right, i + lower, i + upper}, corners[4] = {left + lower, right + lower, left + upper, right + upper};
                const double slopes[4] = {-(trail.left[i] + start.left[i]), (trail.left[i + 1] + start.left[i + 1]), -(trail.bottom[i] + start.bottom[i]), (trail.top[i] + start.top[i])};
                double powers[4], corner_powers[4], corner_slopes[4], start_corner_slopes[4];
                trailCornerSlopes(corner_slopes, trail.left_below, trail.left, trail.left_above, trail.bottom, trail.top, i);
                    trailCornerSlopes(start_corner_slopes, start.left_below, start.left, start.left_above, start.bottom, start.top, i);
                for (int k = 0; k < 4; k++) {
                    powers[k] = irregular->neighbor_coefficients[k] * (u[i] - u[neighbors[k]] - slopes[k]) * (v[i] + v[neighbors[k]]);
                    corner_powers[k] = irregular->corner_coefficients[k] * (u[i] - u[corners[k]] - corner_slopes[k] - start_corner_slopes[k]) * (v[i] + v[corners[k]]);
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
    // The points are sorted by row, so only the vertices of the last one can have more
    int* positions = memoryArenaPushArray<int>(scratch, vertices_per_side); // in the result, plus 1
    int* counts = memoryArenaPushArrayUncleared<int>(scratch, simulation->boundary_point_count);
    int vertex_count = 0, last_row = -1, first_of_row = 0;
    for (int i = 0; i < simulation->boundary_point_count; i++) {
        const BoundaryPoint* point = &simulation->boundary_points[i];
        const int column = point->cell % simulation->cells_per_side, row = point->cell / simulation->cells_per_side;
        const int vertex_row = row / cells_per_vertex, vertex_column = column / cells_per_vertex;
        if (vertex_row != last_row) first_of_row = vertex_count;
        last_row = vertex_row;
        if (positions[vertex_column] <= first_of_row) {
            vertices[vertex_count] = vertex_row * vertices_per_side + vertex_column;
            offsets[vertex_count] = {};
            counts[vertex_count] = 0;
            positions[vertex_column] = ++vertex_count;
        }
        const int position = positions[vertex_column] - 1;
        offsets[position].x += (column % cells_per_vertex + 0.5 + point->x) / cells_per_vertex - 0.5;
        offsets[position].y += (row % cells_per_vertex + 0.5 + point->y) / cells_per_vertex - 0.5;
        counts[position]++;
    }
    for (int i = 0; i < vertex_count; i++) offsets[i] = {offsets[i].x / counts[i], offsets[i].y / counts[i]};
    scratch->used = scratch_start;
    return vertex_count;
}
