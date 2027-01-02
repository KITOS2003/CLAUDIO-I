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

static const double CHARGE_REACH = 3.5;     // in radii. There it is 5e-6 of the center. Measured: it changes the paths as much as the rounding of floats
static const int CHARGE_VALUES_PER_SIDE = 2400, CHARGE_EXTRA_VALUES = 32; // for each cell of a side, and for each charge, at each instant
static const double CHARGE_FADE_DISTANCE = 0.25; // from the absorbing edges, see simulationChargePresence
static const int MAX_WEIGHT_PLACES = 1024; // see ChargeWeights
static const int MAX_CHARGES = MAX_TOTAL_COPIES;
static const int MIN_FADED_CHARGES = 512; // that fit, see writeFadedCharges
static const int MAX_UNCORRECTED_CHARGES = 256; // see updateStaticField
static const double MAX_FADED_PART = 1.0 / 16.0; // of a charge, before the field that it leaves at an absorbing edge is taken away

// Waves that arrive at an absorbing edge go on in a layer of hidden cells, a perfectly matched
// layer. There the direction x across the edge is stretched by s = 1 + absorption / (shift + i w):
//
//     (i w)^2 sx sy u = d/dx (sy / sx du/dx) + d/dy (sx / sy du/dy)
//
// so waves of any direction and frequency decrease without being reflected. Only the grid
// reflects something: less than 0.2% up to 60 degrees and 0.7% at 75. In time, each flux f has
// something added that starts at zero:
//
//     g_t = (absorption along the face - absorption across it) f - (shift + absorption across it) g
//
// Without the shift the stretch of what doesn't change in time would be infinite, and the waves left a static electric
// field at the edges that grew during a long time. With it the static fields go out, but more of them arrives to the
// end of the layer. There a wall absorbs what arrives straight, or a constant magnetic field would stay forever.
//
// The left side of the equation, with j_t = wave - shift * j and k_t = j - shift * k:
//
//     i w sx sy wave = wave_t + (ax + ay) (wave - shift * j) + ax ay (j - shift * k)
//
// The means in time of j and k are the same as the ones of g. Then sx or sy is exactly equal at both sides where
// nothing crosses the faces across the edge. With other means the waves grow there.
//
// This is only right if nothing changes across the edge, so the last cells of the domain are
// repeated in all the layer. The absorption is absorption(t) = MAX_LAYER_ABSORPTION * t^1.5
// from the edge, t = 0, to the end of the layer. With more, time steps would be smaller.
static const double MAX_LAYER_ABSORPTION = 2.0; // c / cell_size
static const double LAYER_SHIFT = 0.5; // c / half of the side of the domain. With less the static fields last more, with more the magnetic field that is left is bigger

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
    double square_sum;   // of the forces of the conducting squares, without signs
    bool has_squares;
    bool is_fixed; // has a Dirichlet boundary
    // Of the ones that move
    Vector2 wall_velocity; // of Dirichlet boundaries, multiplied by their part of the diagonal
    double growth;         // of Neumann boundaries: area that they leave to the fluid per unit of time, divided by the cell size and multiplied by the density
    BoundarySource sources[16];
    int source_count;
};

static const int MAX_STEPS_PER_PASS = 16; // each time that the grid is read, see leapfrogTask
static const int THREAD_ROWS = 6; // of the grid, that each thread has apart. Its stack is small
static const int FORCE_MOMENTS = MAX_STEPS_PER_PASS + 1; // where the charges are when they are pushed
static const int WORK_MOMENTS = MAX_STEPS_PER_PASS + 2;  // at the instant of the wave, for what shows their current
static const int MOMENT_SLOTS = MAX_STEPS_PER_PASS + 3;
static const int SHOWN_MOMENTS = MAX_STEPS_PER_PASS; // the currents between the wave and the slopes, that simulationAdvance leaves for what is shown
static_assert(PACKED_LAYER_COLUMNS >= 2 * (LAYER_CELLS + 2));

// Whole cache lines
static size_t threadRowStride(const Simulation* simulation) {
    return (size_t)(simulation->stride + 15) & ~(size_t)15;
}

size_t simulationArenaSize(int cells_per_side) {
    const size_t side = cells_per_side + 2 * LAYER_CELLS + 2, cells = side * side;
    // Of the layers, and of the charges at each step of a pass and when they are shown
    const size_t charge_values = (size_t)CHARGE_VALUES_PER_SIDE * side + MAX_CHARGES * CHARGE_EXTRA_VALUES;
    const size_t charge_buffers = charge_values * (MOMENT_SLOTS * sizeof(Real) + 3 * sizeof(double) / 4 + 2 * sizeof(int)) + (size_t)MAX_CHARGES * (MOMENT_SLOTS * 96 + MAX_THREADS * 32 + 1024 + 320 + sizeof(StillCharge))
        + (MAX_PULSES * 20000 + 48 * side) * 8 * sizeof(Real);
    const size_t row_buffers = LAYER_VALUES * (2 * LAYER_CELLS + PACKED_LAYER_COLUMNS) * side * sizeof(Real) + 4 * side * (6 * sizeof(Real) + 16 * sizeof(LayerSource))
        + (size_t)MAX_THREADS * THREAD_ROWS * (side + 16) * sizeof(Real) + charge_buffers;
    return row_buffers + cells * (2 * sizeof(Real) + sizeof(double) + 3 + sizeof(IrregularCell) + sizeof(RegularRun) + sizeof(CellRun) + sizeof(BoundarySource) + sizeof(BoundaryPoint) + sizeof(Vector2) + 12 * sizeof(Real) + 2
        + BEAM_VALUES_PER_CELL * sizeof(Real)) + cells / CELLS_PER_BEAM_RUN * sizeof(BeamRun) + 3 * 1024 * 1024; // the last part is also for ChargeCores
}

size_t simulationScratchSize(int cells_per_side) {
    size_t cells = (size_t)(cells_per_side + 2) * (cells_per_side + 2);
    return cells * 340 + 256 * 1024 * 1024; // the second part is for the curves, that can have many copies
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

static inline void invertMatrix(const double matrix[3][3], double inverse[3][3]) {
    const auto& m = matrix;
    const double determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            const int a = (j + 1) % 3, b = (j + 2) % 3, c = (i + 1) % 3, d = (i + 2) % 3;
            inverse[i][j] = (m[a][c] * m[b][d] - m[a][d] * m[b][c]) / determinant;
        }
    }
}

static void conductingSquareMatrices(const ConductingSquare* square, double capacities[3][3], double conductances[3][3]) {
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) capacities[i][j] = conductances[i][j] = 0.0;
    for (int side = 0; side < 2; side++) {
        const double rate = square->rates[side];
        capacities[side][side] = square->weights[side];
        capacities[side][2] = capacities[2][side] = square->mixed[side];
        capacities[2][2] += square->along[side];
        conductances[side][side] = rate * square->weights[side];
        conductances[side][2] = conductances[2][side] = rate * square->mixed[side];
        conductances[2][2] += rate * square->along[side];
    }
}

// The square between four centers, from what there is in its sides: bottom, top, left and right. false if it is not two media with a straight surface
// between them, or none of them conducts.
//
// Being E uniform at each side, the force on a corner is E along the path between the middles of the two sides of the square that touch it. Where the surface crosses a
// side it goes through the crossing and not through its middle, so that what is at one side only pushes the corners of that side: then the surface charge is right with constant
// currents and without them. The forces for each unit of each state are the columns of B, and the energy of the states W
static bool computeConductingSquare(ConductingSquare* square, const Medium* media, const SegmentMedia* const segments[4]) {
    int sides[2] = {segments[0]->lower, -1};
    for (int i = 0; i < 4; i++) {
        if (segments[i]->lower_part < 0.0f) return false;
        const int ends[2] = {segments[i]->lower, segments[i]->upper};
        for (int medium : ends) {
            if (medium == sides[0] || medium == sides[1]) continue;
            if (sides[1] >= 0) return false;
            sides[1] = medium;
        }
    }
    if (sides[1] < 0 || (media[sides[0]].conductivity == 0.0 && media[sides[1]].conductivity == 0.0)) return false;
    *square = {};
    const int corners[4] = {segments[0]->lower, segments[0]->upper, segments[1]->lower, segments[1]->upper};
    for (int i = 0; i < 4; i++) square->corner_sides[i] = corners[i] != sides[0];
    if (square->corner_sides[0] == square->corner_sides[3] && square->corner_sides[1] == square->corner_sides[2]) return false;
    double lower_shares[2][4], upper_shares[2][4]; // of each side of the square, what belongs to each of its two corners
    for (int i = 0; i < 4; i++) {
        const bool is_cut = segments[i]->lower != segments[i]->upper;
        const double lower_part = is_cut ? (double)segments[i]->lower_part : 1.0;
        square->parts[i] = (segments[i]->lower == sides[0] ? lower_part : 0.0) + (is_cut && segments[i]->upper == sides[0] ? 1.0 - lower_part : 0.0);
        for (int side = 0; side < 2; side++) {
            const double part = side == 0 ? square->parts[i] : 1.0 - square->parts[i];
            lower_shares[side][i] = !is_cut ? 0.5 * part : segments[i]->lower == sides[side] ? part : 0.0;
            upper_shares[side][i] = part - lower_shares[side][i];
        }
    }
    const Vector2 difference = {square->parts[3] - square->parts[2], square->parts[1] - square->parts[0]};
    const double length = hypot(difference.x, difference.y);
    if (!(length > 1e-6)) return false;
    const Vector2 normal = square->normal = {difference.x / length, difference.y / length}, tangent = {-normal.y, normal.x};

    // H at the corners for a slope along the surface, and for one across it that only is in one side
    double along_values[4], across_values[2][4];
    for (int i = 0; i < 4; i++) along_values[i] = tangent.x * (i % 2 ? 0.5 : -0.5) + tangent.y * (i / 2 ? 0.5 : -0.5);
    for (int side = 0; side < 2; side++) {
        double parts[4];
        for (int i = 0; i < 4; i++) parts[i] = (side == 0 ? square->parts[i] : 1.0 - square->parts[i]) * (i < 2 ? normal.x : normal.y);
        // With a curved surface they don't add up to zero around the square, and the error is divided between the four
        const double error = 0.25 * (parts[0] + parts[3] - parts[1] - parts[2]);
        const double values[4] = {0.0, parts[0] - error, parts[2] + error, parts[0] + parts[3] - 2.0 * error};
        for (int i = 0; i < 4; i++) across_values[side][i] = values[i] - 0.25 * (values[1] + values[2] + values[3]);
    }
    for (int side = 0; side < 2; side++) {
        const double stiffness = square->stiffness[side] = media[sides[side]].stiffness;
        square->rates[side] = media[sides[side]].conductivity * stiffness;
        const double *low = lower_shares[side], *high = upper_shares[side];
        square->forces[0][side] = stiffness * (-tangent.y * low[0] - tangent.x * low[2]);
        square->forces[1][side] = stiffness * (-tangent.y * high[0] + tangent.x * low[3]);
        square->forces[2][side] = stiffness * (tangent.y * low[1] - tangent.x * high[2]);
        square->forces[3][side] = stiffness * (tangent.y * high[1] + tangent.x * high[3]);
    }
    double low[4], high[4];
    for (int i = 0; i < 4; i++) low[i] = lower_shares[0][i] + lower_shares[1][i], high[i] = upper_shares[0][i] + upper_shares[1][i];
    square->forces[0][2] = -normal.y * low[0] - normal.x * low[2];
    square->forces[1][2] = -normal.y * high[0] + normal.x * low[3];
    square->forces[2][2] = normal.y * low[1] - normal.x * high[2];
    square->forces[3][2] = normal.y * high[1] + normal.x * high[3];
    for (int side = 0; side < 2; side++) {
        const Vector2 push = media[sides[side]].push;
        square->media[side] = (uint8_t)sides[side];
        square->pushes[side][0] = (push.x * tangent.x + push.y * tangent.y) / square->stiffness[side];
        square->pushes[side][1] = push.x * normal.x + push.y * normal.y;
        double weight = 0.0, mixed = 0.0, along = 0.0;
        for (int i = 0; i < 4; i++) {
            weight += square->forces[i][side] * along_values[i];
            mixed += square->forces[i][side] * across_values[side][i] / square->stiffness[side];
            along += square->forces[i][2] * across_values[side][i] / square->stiffness[side];
        }
        // Where only a corner is cut they can be almost zero
        square->weights[side] = fmax(weight, 1e-4 * square->stiffness[side]);
        square->mixed[side] = mixed;
        square->along[side] = fmax(along, 1.01 * mixed * mixed / square->weights[side] + 1e-4 / square->stiffness[side]);
    }
    return true;
}

// Forces without the time, when nothing conducts: B W^-1 B^T
static void conductingSquareStiffness(const ConductingSquare* square, double stiffness[4][4]) {
    double capacities[3][3], conductances[3][3], inverse[3][3];
    conductingSquareMatrices(square, capacities, conductances);
    invertMatrix(capacities, inverse);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            stiffness[i][j] = 0.0;
            for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) stiffness[i][j] += square->forces[i][k] * inverse[k][l] * square->forces[j][l];
        }
    }
}

// The states and what H in the corners adds to them in some time. Exact if H does not change, with any conductivity. To go back it would grow, and
// with a negative time it only is twice the present minus what it would advance, that is right for short times and never grows
static void computeSquareStep(const ConductingSquare* square, double duration, SquareStep* step) {
    double capacities[3][3], conductances[3][3], inverse[3][3], decay[3][3] = {}, largest = 0.0;
    conductingSquareMatrices(square, capacities, conductances);
    invertMatrix(capacities, inverse);
    for (int i = 0; i < 3; i++) {
        double sum = 0.0;
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) decay[i][j] -= inverse[i][k] * conductances[k][j];
            sum += fabs(decay[i][j]);
        }
        largest = fmax(largest, sum);
    }
    int doubling_count = 0;
    double short_duration = fabs(duration);
    while (largest * short_duration > 0.25) short_duration *= 0.5, doubling_count++;
    // Of a short time: the exponential and its integral, with their series
    double keeps[3][3] = {}, integral[3][3] = {}, term[3][3] = {}, product[3][3];
    for (int i = 0; i < 3; i++) keeps[i][i] = term[i][i] = 1.0, integral[i][i] = short_duration;
    for (int order = 1; order < 12; order++) {
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
            product[i][j] = 0.0;
            for (int k = 0; k < 3; k++) product[i][j] += term[i][k] * decay[k][j] * short_duration / order;
        }
        memcpy(term, product, sizeof(term));
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) keeps[i][j] += term[i][j], integral[i][j] += term[i][j] * short_duration / (order + 1);
    }
    for (int doubling = 0; doubling < doubling_count; doubling++) {
        double square_keeps[3][3];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
            product[i][j] = integral[i][j], square_keeps[i][j] = 0.0;
            for (int k = 0; k < 3; k++) product[i][j] += keeps[i][k] * integral[k][j], square_keeps[i][j] += keeps[i][k] * keeps[k][j];
        }
        memcpy(integral, product, sizeof(integral));
        memcpy(keeps, square_keeps, sizeof(keeps));
    }
    const double sign = duration < 0.0 ? -1.0 : 1.0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) step->keeps[i][j] = (Real)(duration < 0.0 ? 2.0 * (i == j) - keeps[i][j] : keeps[i][j]);
        for (int corner = 0; corner < 4; corner++) {
            double sum = 0.0;
            for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) sum += integral[i][j] * inverse[j][k] * square->forces[corner][k];
            step->drives[i][corner] = (Real)(sign * sum);
        }
        for (int side = 0; side < 2; side++) {
            double added = 0.0;
            // What the electromotive field of this side takes from W times the states in each unit of time
            const double* push = square->pushes[side];
            const double losses[2] = {square->rates[side] * (square->weights[side] * push[0] + square->mixed[side] * push[1]), square->rates[side] * (square->mixed[side] * push[0] + square->along[side] * push[1])};
            for (int j = 0; j < 3; j++) added -= integral[i][j] * (inverse[j][side] * losses[0] + inverse[j][2] * losses[1]);
            step->added[side][i] = (Real)(sign * added);
        }
    }
}

// Only when the duration is another one
static void prepareConductors(Simulation* simulation, ConductorDuration index, double duration) {
    if (!simulation->has_conductors || simulation->conductor_durations[index] == duration) return;
    simulation->conductor_durations[index] = duration;
    for (int axis = 0; axis < 2; axis++) {
        for (int i = 0; i < simulation->row_first_conducting_run[axis][simulation->rows + 2]; i++) {
            const double exponent = (double)simulation->conducting_runs[axis][i].rate * fabs(duration), added = -expm1(-exponent) / exponent, kept = exp(-exponent);
            const double target = (double)simulation->conducting_runs[axis][i].target;
            simulation->conducting_run_steps[index][axis][i] = {(Real)((duration < 0.0 ? 2.0 - kept : kept) / added), (Real)added, (Real)((duration < 0.0 ? -exponent : exponent) * target)};
        }
    }
    for (int i = 0; i < simulation->square_count; i++) computeSquareStep(&simulation->squares[i], duration, &simulation->square_steps[index][i]);
}

// Fluxes through the faces and the boundary of a cell, in units where the
// distance between cells is 1. All of them are exact for linear functions.
static void computeCellFluxes(CellFluxes* fluxes, const Scene* scene, const CutCells* cells, const uint8_t* states,
                              const int* main_surfaces, int column, int row, bool has_own_squares = true) {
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
        if (cells->segment_media[0]) {
            const SegmentMedia* const media[4] = {&cells->segment_media[0][square[1]], &cells->segment_media[0][square[3]], &cells->segment_media[1][square[2]], &cells->segment_media[1][square[3]]};
            ConductingSquare conducting;
            if (has_own_squares && computeConductingSquare(&conducting, cells->media, media)) {
                double square_stiffness[4][4];
                conductingSquareStiffness(&conducting, square_stiffness);
                for (double value : square_stiffness[3 - corner]) fluxes->square_sum += fabs(value);
                fluxes->has_squares = is_kinked[corner] = true;
                continue;
            }
            // In the ones that are more complex each face has the mean of what it has
            if (media[0]->conductivity > 0.0f || media[1]->conductivity > 0.0f || media[2]->conductivity > 0.0f || media[3]->conductivity > 0.0f) continue;
        }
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
    double strength;                    // density in its center
    const Real *column_centers, *column_faces, *row_centers, *row_faces; // the faces before the ones of the centers
};

// The electric field along its velocity that a charge carries with it, for QUANTITY_WORK. With s along the velocity and t across it, from its center, it
// is the one of a Gaussian that always had that velocity:
//
//     q s / (pi e r^2 (g + 1)) * integral from 0 to 1 of exp(-m (s^2 + t^2 / w^2) / r^2) dz,   w = 1 + (g - 1) z,   m = (1 - z) (g + w) / (g + 1)
//
// g is 1 / sqrt(1 - v^2 / c^2), and e the permittivity. Without velocity it is the one of Coulomb, and it disappears towards the speed of the waves. Faster
// charges carry nothing. Its work on the charge adds up to 0: without it the map has the same sum.
static const int OWN_FIELD_NODES = 4; // of the integral, Gauss-Legendre. In the work the error is less than 2e-3 of the highest value of a charge, and 1e-4 for slow ones
struct OwnField {
    double column, row;                 // of the center, as the indices of the cells of the grid
    double factor;                      // of its work for each s in cells, divided by the density in the center. 0 if it has none
    double squares[OWN_FIELD_NODES][3]; // the exponent is -(x^2, 2 x y, y^2) multiplied by these, in cells
    double weights[OWN_FIELD_NODES], ratio_changes[OWN_FIELD_NODES]; // see subtractOwnWork
    Vector2 direction;
};

// A charge that may touch a row, and how many domains away through periodic edges
struct RowCharge {
    int16_t charge;
    int8_t columns_away, rows_away;
};
static_assert(sizeof(RowCharge) == 4 && MAX_CHARGES <= 32767);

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
    double face_slopes[4]; // to each neighbor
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
        memset(simulation->fields.displacement + grid_first, 0, grid_count * sizeof(Real));
        memset(simulation->fields.velocity + grid_first, 0, grid_count * sizeof(Real));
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
                bool is_surface = false; // of a conductor, that can have the same density and stiffness as what is outside
                const int segment_cells[4] = {cell, cell + 1, cell, cell + stride};
                for (int i = 0; i < 4 && cells->segment_media[0]; i++) {
                    const SegmentMedia* segment = &cells->segment_media[i / 2][segment_cells[i]];
                    is_surface = is_surface || segment->lower != segment->upper || segment->lower_part < 0.0f;
                }
                task->cell_kinds[cell] = cells->first_fragment[cell] >= 0 || is_surface ? KIND_MIXED : is_full && cells->mass[cell] == 1.0 && (!cells->stiffness || cells->stiffness[cell] == 1.0) ? KIND_FULL : cells->volume[cell] == 0.0 ? KIND_SOLID : KIND_MIXED;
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
                double min_mass = fmax((fluxes.diagonal + fluxes.negative_sum + 0.5 * fluxes.square_sum) * task->min_density / MAX_STIFFNESS_RATIO, fluxes.absorption * sqrt(task->min_density) / MAX_ABSORPTION_RATIO);
                min_mass = fmax(min_mass, fabs(fluxes.growth) * sqrt(task->min_density) / (MAX_GROWTH * scene->wave_speed) * task->steps_per_movement);
                mass[cell] = cells->mass[cell] - fluxes.absorbed_mass;
                if (fluxes.is_fixed) mass[cell] = fmax(mass[cell], min_mass);
                spare_mass[cell] = mass[cell] - min_mass;
                int medium = 0;
                const double stiffness = cells->stiffness ? cells->stiffness[cell] / cells->volume[cell] : 1.0;
                while (medium < task->density_count && fabs(mass[cell] / (stiffness * task->densities[medium]) - 1.0) >= 1e-9) medium++;
                task->media[cell] = (uint8_t)medium;
                bool is_regular = medium < task->density_count && fluxes.absorption == 0.0 && !fluxes.is_fixed && fluxes.source_count == 0 && !fluxes.has_squares;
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
                    simulation->fields.velocity[grid_cell] += pulse->height * exp(-(dx * dx + dy * dy) / (pulse->radius * pulse->radius));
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
                double row_sum = diagonal + fluxes.square_sum * factor;
                irregular->has_squares = fluxes.has_squares;
                irregular->cell = grid_cell;
                irregular->first_source = source_index;
                irregular->source_count = fluxes.source_count;
                irregular->diagonal = diagonal;
                irregular->damping = damping;
                if (task->is_moving) task->wall_velocities[irregular - simulation->irregular_cells] = {-fluxes.wall_velocity.x * factor, -fluxes.wall_velocity.y * factor};
                irregular->wall_push = irregular->battery_force = 0;
                irregular->battery_medium = irregular->wall_medium = 0;
                double wall_flux = fluxes.diagonal;
                for (int i = 0; i < 4; i++) wall_flux -= fluxes.neighbors[i] + fluxes.corners[i];
                irregular->wall_coefficient = wall_flux > 1e-5 * fluxes.diagonal ? (Real)(wall_flux * factor) : (Real)0;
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
            computeCellFluxes(&fluxes, scene, cells, task->states, task->main_surfaces, column, row, false);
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
        const Real* const present[LAYER_FIELDS] = {is_horizontal ? layer->along : layer->across, is_horizontal ? layer->across : layer->along, layer->walls, is_horizontal ? layer->across : layer->along + 1};
        const int previous_rows[LAYER_FIELDS] = {is_horizontal ? 0 : 1, is_horizontal ? 1 : 0, 2, is_horizontal ? 1 : 0};
        for (int field = 0; field < LAYER_FIELDS; field++) {
            const Real* previous = task->previous_layer + (3 * side + previous_rows[field]) * (simulation->stride + simulation->rows) + (field == 3 && !is_horizontal ? 1 : 0);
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

// The faces and the squares of the lenses that conduct. The layers have the same as the last cells of the domain. false if there is not enough memory
static void computeBatteryFactors(const Simulation* simulation, double time, BatteryFactors* factors) {
    for (int i = 0; i < simulation->medium_count; i++) {
        const int switch_shape = simulation->medium_switches[i];
        if (switch_shape != 0 && !(simulation->applied_switches >> (switch_shape - 1) & 1)) {
            factors->values[i] = 0;
            continue;
        }
        const auto* wave = &simulation->battery_waves[i];
        const double growth = wave->rise_time > 0.0 ? fmin(fmax(time / wave->rise_time, 0.0), 1.0) : 1.0;
        factors->values[i] = (Real)(growth * growth * (3.0 - 2.0 * growth) * cos(wave->frequency * time + wave->phase));
    }
}

// An open switch conducts so little that it is nothing, but without a division by 0 anywhere
const double OPEN_SWITCH_SHARE = 1e-20;

static inline bool runConducts(const ConductingRun* run) {
    return run->switch_medium == 0 || (double)run->rate > 1e-10 * ((double)run->switch_rate + (double)run->other_rate);
}

// The ones that have changed
static void applySwitches(Simulation* simulation) {
    if (simulation->applied_switches == simulation->closed_switches) return;
    simulation->applied_switches = simulation->closed_switches;
    double shares[MAX_SHAPES + 1];
    for (int i = 0; i < simulation->medium_count; i++) {
        const int shape = simulation->medium_switches[i];
        shares[i] = shape == 0 || (simulation->closed_switches >> (shape - 1) & 1) ? 1.0 : OPEN_SWITCH_SHARE;
        simulation->conductor_rates[i] = shares[i] * simulation->closed_rates[i];
        simulation->conductivities[i] = shares[i] * simulation->closed_conductivities[i];
    }
    for (int axis = 0; axis < 2; axis++) {
        for (int i = 0; i < simulation->row_first_conducting_run[axis][simulation->rows + 2]; i++) {
            ConductingRun* run = &simulation->conducting_runs[axis][i];
            if (run->switch_medium == 0) continue;
            const double share = shares[run->switch_medium], rate = (double)run->other_rate + share * (double)run->switch_rate;
            run->rate = (Real)rate;
            run->target = (Real)(((double)run->other_push + share * (double)run->switch_push) / rate);
        }
    }
    for (int i = 0; i < simulation->square_count; i++) {
        ConductingSquare* square = &simulation->squares[i];
        for (int side = 0; side < 2; side++) if (simulation->medium_switches[square->media[side]] != 0) square->rates[side] = simulation->conductor_rates[square->media[side]];
    }
    for (int i = 0; i < simulation->irregular_cell_count; i++) {
        IrregularCell* irregular = &simulation->irregular_cells[i];
        if (irregular->wall_rate != 0 && simulation->medium_switches[irregular->wall_medium] != 0) irregular->wall_rate = (Real)simulation->conductor_rates[irregular->wall_medium];
    }
    for (double& duration : simulation->conductor_durations) duration = 0.0;
}

void simulationSetSwitch(Simulation* simulation, int shape, bool is_closed) {
    if (!(simulation->switches >> shape & 1)) return;
    const uint64_t bit = (uint64_t)1 << shape;
    simulation->closed_switches = is_closed ? simulation->closed_switches | bit : simulation->closed_switches & ~bit;
}

static bool findConductors(PrepareTask* task) {
    Simulation* simulation = task->simulation;
    const CutCells* cells = task->cells;
    const int n = simulation->cells_per_side, stride = cells->stride;
    MemoryArena* arena = task->arena;
    const auto centerMedium = [=](int column, int row) -> int { // from 0
        const SegmentMedia* first = &cells->segment_media[0][(row + 1) * stride + 1];
        return column < n - 1 ? first[column + 1].lower : first[column].upper;
    };
    simulation->conductor_cells = memoryArenaPushArray<uint8_t>(arena, (size_t)n * n);
    simulation->conductor_shapes = memoryArenaPushArray<uint8_t>(arena, (size_t)n * n);
    for (int cell = 0; cell < n * n; cell++) {
        const int index = centerMedium(cell % n, cell / n);
        const Medium* medium = &cells->media[index];
        if (medium->conductivity > 0.0) simulation->conductor_cells[cell] = (uint8_t)index, simulation->conductor_rates[index] = medium->conductivity * medium->stiffness, simulation->conductivities[index] = medium->conductivity, simulation->electromotive_fields[index] = {medium->push.y, -medium->push.x};
        simulation->has_batteries = simulation->has_batteries || medium->push.x != 0.0 || medium->push.y != 0.0;
        if (medium->conductivity > 0.0) {
            const int column = cell % n;
            const SegmentMedia* segment = &cells->segment_media[0][(cell / n + 1) * stride + 1 + (column < n - 1 ? column + 1 : column)];
            simulation->conductor_shapes[cell] = column < n - 1 ? segment->lower_shape : segment->upper_shape;
        }
    }
    memcpy(simulation->closed_rates, simulation->conductor_rates, sizeof(simulation->closed_rates));
    memcpy(simulation->closed_conductivities, simulation->conductivities, sizeof(simulation->closed_conductivities));
    for (int i = 0; i < cells->medium_count; i++) {
        simulation->medium_switches[i] = cells->media[i].switch_shape;
        if (cells->media[i].switch_shape != 0) simulation->switches |= (uint64_t)1 << (cells->media[i].switch_shape - 1);
    }
    simulation->closed_switches = simulation->applied_switches = simulation->switches;
    for (int i = 0; i < cells->medium_count; i++) simulation->battery_waves[i] = {cells->media[i].frequency, cells->media[i].phase, cells->media[i].rise_time};
    simulation->medium_count = cells->medium_count;
    computeBatteryFactors(simulation, simulation->time, &simulation->battery_factors);
    simulation->shown_battery_factors = simulation->battery_factors;
    // From the electromotive field to a slope
    const double push_scale = 1.0 / sqrt(simulation->regular_coefficient);
    for (int i = 0; i < simulation->irregular_cell_count; i++) {
        IrregularCell* irregular = &simulation->irregular_cells[i];
        const int column = irregular->cell % simulation->stride - simulation->first_column - 1, row = irregular->cell / simulation->stride - simulation->first_row - 1;
        if (irregular->wall_coefficient != 0 && column >= 0 && column < n && row >= 0 && row < n) irregular->wall_rate = (Real)simulation->conductor_rates[simulation->conductor_cells[(size_t)row * n + column]], irregular->wall_medium = simulation->conductor_cells[(size_t)row * n + column];
        // With a linear displacement what the walls push is the opposite of all the rest. Next to another medium the rest isn't here, and then it has no target
        if (irregular->wall_rate != 0 && simulation->has_batteries) {
            const int medium_index = simulation->conductor_cells[(size_t)row * n + column];
            bool is_alone = true;
            for (int i = 0; i < 9; i++) {
                const int other_column = column + i % 3 - 1, other_row = row + i / 3 - 1;
                if (other_column < 0 || other_column >= n || other_row < 0 || other_row >= n || task->states[(size_t)(other_row + 1) * stride + other_column + 1] != CELL_FLUID) continue;
                is_alone = is_alone && simulation->conductor_cells[(size_t)other_row * n + other_column] == medium_index;
            }
            const Medium* medium = &cells->media[medium_index];
            const double x = -medium->push.x * push_scale / medium->stiffness, y = -medium->push.y * push_scale / medium->stiffness;
            const Real *neighbors = irregular->neighbor_coefficients, *corners = irregular->corner_coefficients;
            const double sum = x * ((double)neighbors[EDGE_RIGHT] - (double)neighbors[EDGE_LEFT]) + y * ((double)neighbors[EDGE_TOP] - (double)neighbors[EDGE_BOTTOM])
                + x * ((double)corners[1] + (double)corners[3] - (double)corners[0] - (double)corners[2]) + y * ((double)corners[2] + (double)corners[3] - (double)corners[0] - (double)corners[1]);
            irregular->wall_target = is_alone ? (Real)sum : (Real)0;
        }
    }
    for (int axis = 0; axis < 2; axis++) {
        simulation->row_first_conducting_run[axis] = memoryArenaPushArray<int>(arena, simulation->rows + 3);
        for (int pass = 0; pass < 2; pass++) {
            int count = 0;
            for (int grid_row = 1; grid_row <= simulation->rows + 1; grid_row++) {
                simulation->row_first_conducting_run[axis][grid_row] = count;
                double previous_rate = 0.0, previous_target = 0.0, previous_switch_rate = 0.0;
                int previous_medium = 0, previous_switch = 0;
                for (int grid_column = 1; grid_column <= simulation->columns + 1; grid_column++) {
                    // Of the two axes, the one across the face and the one along it
                    int position[2] = {grid_column - simulation->first_column - 1, grid_row - simulation->first_row - 1};
                    position[1 - axis] = position[1 - axis] < 0 ? 0 : position[1 - axis] > n - 1 ? n - 1 : position[1 - axis];
                    double rate, push, switch_rate, switch_push; // the pushes are multiplied by the conductivity
                    int medium_index, switch_medium;
                    if ((position[axis] > 0 && position[axis] < n) || (simulation->is_periodic[axis] && position[axis] >= 0 && position[axis] <= n)) {
                        const int cell = (position[1] + 1) * stride + position[0] + 1;
                        const double permittivity = cells->segment_stiffness[axis][cell].inverse_mean;
                        rate = permittivity > 0.0 ? (double)cells->segment_media[axis][cell].conductivity / permittivity : 0.0;
                        push = (double)cells->segment_media[axis][cell].push;
                        medium_index = cells->segment_media[axis][cell].push_medium;
                        switch_medium = cells->segment_media[axis][cell].switch_medium;
                        switch_rate = permittivity > 0.0 ? (double)cells->segment_media[axis][cell].switch_conductivity / permittivity : 0.0;
                        switch_push = (double)cells->segment_media[axis][cell].switch_push;
                    } else {
                        position[axis] = position[axis] < 1 ? 0 : n - 1;
                        medium_index = centerMedium(position[0], position[1]);
                        const Medium* medium = &cells->media[medium_index];
                        rate = medium->conductivity * medium->stiffness;
                        push = medium->conductivity * (axis == 0 ? medium->push.x : medium->push.y);
                        switch_medium = medium->switch_shape != 0 ? medium_index : 0;
                        switch_rate = switch_medium != 0 ? rate : 0.0;
                        switch_push = switch_medium != 0 ? push : 0.0;
                    }
                    const double target = rate > 0.0 && push != 0.0 ? -push * push_scale / rate : 0.0;
                    if (target == 0.0) medium_index = 0;
                    if (rate > 0.0 && (rate != previous_rate || target != previous_target || medium_index != previous_medium || switch_medium != previous_switch || switch_rate != previous_switch_rate)) {
                        if (pass == 1) {
                            simulation->conducting_runs[axis][count] = {grid_row * simulation->stride + grid_column, 0, (Real)rate, (Real)target, medium_index, switch_medium,
                                (Real)switch_rate, (Real)(rate - switch_rate > 1e-6 * rate ? rate - switch_rate : 0.0), (Real)(-switch_push * push_scale), (Real)(-(push - switch_push) * push_scale)};
                        }
                        count++;
                    }
                    if (rate > 0.0 && pass == 1) simulation->conducting_runs[axis][count - 1].face_count++;
                    previous_rate = rate;
                    previous_target = target;
                    previous_medium = medium_index;
                    previous_switch = switch_medium;
                    previous_switch_rate = switch_rate;
                }
            }
            simulation->row_first_conducting_run[axis][simulation->rows + 2] = count;
            if (pass == 1) break;
            if (memoryArenaAvailable(arena) < count * (sizeof(ConductingRun) + CONDUCTOR_DURATION_COUNT * sizeof(ConductingRunStep)) + 1024) return false;
            simulation->conducting_runs[axis] = memoryArenaPushArray<ConductingRun>(arena, count);
            for (auto& steps : simulation->conducting_run_steps) steps[axis] = memoryArenaPushArray<ConductingRunStep>(arena, count);
        }
    }
    simulation->row_first_square = memoryArenaPushArray<int>(arena, simulation->rows + 3);
    for (int pass = 0; pass < 2; pass++) {
        int count = 0;
        for (int grid_row = 1; grid_row <= simulation->rows + 1; grid_row++) {
            simulation->row_first_square[grid_row] = count;
            const int row = grid_row - simulation->first_row - 1, lower_row = row > 0 ? row - 1 : n - 1;
            if (row < 0 || row >= n || (row == 0 && !simulation->is_periodic[1])) continue;
            for (int column = simulation->is_periodic[0] ? 0 : 1; column < n; column++) {
                const int left = column > 0 ? column - 1 : n - 1;
                const int square[4] = {(lower_row + 1) * stride + left + 1, (lower_row + 1) * stride + column + 1, (row + 1) * stride + left + 1, (row + 1) * stride + column + 1};
                const SegmentMedia* const segments[4] = {&cells->segment_media[0][square[1]], &cells->segment_media[0][square[3]], &cells->segment_media[1][square[2]], &cells->segment_media[1][square[3]]};
                bool is_inside = segments[0]->lower != segments[0]->upper || segments[1]->lower != segments[1]->upper || segments[2]->lower != segments[2]->upper || segments[3]->lower != segments[3]->upper;
                for (int i = 0; i < 4 && is_inside; i++) is_inside = task->states[square[i]] == CELL_FLUID && cells->volume[square[i]] > 1.0 - 1e-9; // the same as in computeCellFluxes
                ConductingSquare found;
                if (!is_inside || !computeConductingSquare(&found, cells->media, segments)) continue;
                if (pass == 1) {
                    found.row = grid_row;
                    found.column = column + simulation->first_column + 1;
                    for (auto& push : found.pushes) push[0] *= push_scale, push[1] *= push_scale;
                    simulation->squares[count] = found;
                    {
                        // Between the two sides that the surface crosses. A part of a side is from its lower end if that corner is in the first side
                        const int lower_corners[4] = {0, 2, 0, 1}, upper_corners[4] = {1, 3, 2, 3};
                        Vector2 crossings[4];
                        int crossing_count = 0;
                        for (int i = 0; i < 4; i++) {
                            if (found.corner_sides[lower_corners[i]] == found.corner_sides[upper_corners[i]]) continue;
                            const double place = found.corner_sides[lower_corners[i]] == 0 ? found.parts[i] : 1.0 - found.parts[i];
                            crossings[crossing_count++] = i < 2 ? Vector2{place, (double)i} : Vector2{i - 2.0, place};
                        }
                        if (crossing_count == 2) simulation->square_lengths[count] = (float)(hypot(crossings[1].x - crossings[0].x, crossings[1].y - crossings[0].y) * simulation->cell_size);
                    }
                    SquareForces* forces = &simulation->square_forces[count];
                    for (int i = 0; i < 4; i++) {
                        forces->corners[i] = simulationCell(simulation, i % 2 ? column : left, i / 2 ? row : lower_row);
                        for (int j = 0; j < 3; j++) forces->values[i][j] = (Real)(found.forces[i][j] * simulation->regular_coefficient / simulation->mass[forces->corners[i]]);
                    }
                }
                count++;
            }
        }
        simulation->row_first_square[simulation->rows + 2] = simulation->square_count = count;
        if (pass == 1 && simulation->has_batteries) {
            // The path of the electric field around a corner ends where the surface crosses the side of its square. If what is at the other side of it is too complex to be a square, its path
            // ends at the middle, and the part between both is in neither of them or in both. The electromotive field of that part would be a small battery in short circuit around the corner, with
            // a current that never stops. So the field that is the opposite of it is added there
            for (int i = 0; i < count; i++) {
                const ConductingSquare* square = &simulation->squares[i];
                const SquareForces* forces = &simulation->square_forces[i];
                const int lower_corners[4] = {0, 2, 0, 1}, upper_corners[4] = {1, 3, 2, 3};
                for (int side = 0; side < 4; side++) {
                    const int lower = lower_corners[side], upper = upper_corners[side];
                    if (square->corner_sides[lower] == square->corner_sides[upper]) continue;
                    const double lower_part = square->corner_sides[lower] == 0 ? square->parts[side] : 1.0 - square->parts[side];
                    // The other square that has the same side
                    const int opposite_lower = lower_corners[side ^ 1], opposite_upper = upper_corners[side ^ 1];
                    bool is_shared = false;
                    for (int j = 0; j < 3 && !is_shared; j++) {
                        int row = square->row + j - 1;
                        if (simulation->is_periodic[1]) row = row < 1 ? row + simulation->rows : row > simulation->rows ? row - simulation->rows : row;
                        for (int k = simulation->row_first_square[row]; k < simulation->row_first_square[row + 1] && !is_shared; k++) {
                            is_shared = simulation->square_forces[k].corners[opposite_lower] == forces->corners[lower] && simulation->square_forces[k].corners[opposite_upper] == forces->corners[upper];
                        }
                    }
                    if (is_shared) continue;
                    for (int j = 0; j < 2; j++) {
                        const int corner = j ? upper : lower, medium = square->corner_sides[corner], cell = forces->corners[corner], grid_row = cell / simulation->stride;
                        const double along = square->pushes[medium][0] * square->stiffness[medium], across = square->pushes[medium][1], excess = (j ? 1.0 - lower_part : lower_part) - 0.5;
                        const double push = side < 2 ? along * square->normal.x + across * square->normal.y : across * square->normal.x - along * square->normal.y;
                        if (push == 0.0) continue;
                        const double sign = side == 0 || side == 2 ? 1.0 : -1.0;
                        // The path around the cell at the other side of the surface also goes through that part, in the opposite direction
                        int other_row = grid_row + (side == 0 ? -1 : side == 1 ? 1 : 0), other_column = cell % simulation->stride + (side == 2 ? -1 : side == 3 ? 1 : 0);
                        if (simulation->is_periodic[1]) other_row = other_row < 1 ? simulation->rows : other_row > simulation->rows ? 1 : other_row;
                        if (simulation->is_periodic[0]) other_column = other_column < 1 ? simulation->columns : other_column > simulation->columns ? 1 : other_column;
                        const int domain_row = other_row - simulation->first_row - 1, domain_column = other_column - simulation->first_column - 1;
                        const bool has_other = domain_row >= 0 && domain_row < n && domain_column >= 0 && domain_column < n && simulation->conductor_cells[(size_t)domain_row * n + domain_column] != square->media[medium];
                        for (int is_other = 0; is_other < 1 + has_other; is_other++) {
                            const int row = is_other ? other_row : grid_row, forced_cell = is_other ? other_row * simulation->stride + other_column : cell;
                            for (int k = simulation->row_first_irregular[row]; k < simulation->row_end_irregular[row]; k++) {
                                if (simulation->irregular_cells[k].cell != forced_cell) continue;
                                IrregularCell* irregular = &simulation->irregular_cells[k];
                                const Real force = (Real)((is_other ? -sign : sign) * excess * push * simulation->regular_coefficient / simulation->mass[forced_cell]);
                                const auto *wave = &simulation->battery_waves[irregular->battery_medium], *own_wave = &simulation->battery_waves[square->media[medium]];
                                // Of two batteries that change in time in another way only the strongest one counts
                                if (irregular->battery_force != 0 && wave->frequency == own_wave->frequency && wave->phase == own_wave->phase && wave->rise_time == own_wave->rise_time
                                    && simulation->medium_switches[irregular->battery_medium] == simulation->medium_switches[square->media[medium]]) irregular->battery_force += force;
                                else if (fabs((double)force) > fabs((double)irregular->battery_force)) irregular->battery_force = force, irregular->battery_medium = square->media[medium];
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (pass == 1) break;
        if (memoryArenaAvailable(arena) < count * (sizeof(ConductingSquare) + sizeof(SquareForces) + CONDUCTOR_DURATION_COUNT * sizeof(SquareStep) + 6 * sizeof(Real) + 2 * sizeof(float)) + 1024) return false;
        simulation->squares = memoryArenaPushArray<ConductingSquare>(arena, count);
        simulation->square_forces = memoryArenaPushArray<SquareForces>(arena, count);
        for (SquareStep*& steps : simulation->square_steps) steps = memoryArenaPushArray<SquareStep>(arena, count);
        simulation->square_states = (Real(*)[3])memoryArenaPushArray<Real>(arena, 3 * (size_t)count);
        simulation->static_square_states = (Real(*)[3])memoryArenaPushArray<Real>(arena, 3 * (size_t)count);
        simulation->square_charges = memoryArenaPushArray<float>(arena, count);
        simulation->square_lengths = memoryArenaPushArray<float>(arena, count);
    }
    return true;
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
    const Real *slopes_left = simulation->slopes[0] + cell, *slopes_bottom = simulation->slopes[1] + cell;
    const Real face_slopes[4] = {slopes_left[0], slopes_left[1], slopes_bottom[0], slopes_bottom[stride]};
    for (int i = 0; i < 4; i++) slopes[i] += face_slopes[i];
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
// of the two that follow the faces
template <typename T> static inline __attribute__((always_inline)) void cornerSlopes(double slopes[4], const T* left_below, const T* left, const T* left_above, const T* bottom, const T* top, int i) {
    slopes[0] = -0.5 * ((left_below[i] + left[i]) + (bottom[i - 1] + bottom[i]));
    slopes[1] = 0.5 * ((left_below[i + 1] + left[i + 1]) - (bottom[i] + bottom[i + 1]));
    slopes[2] = 0.5 * ((top[i - 1] + top[i]) - (left_above[i] + left[i]));
    slopes[3] = 0.5 * ((left_above[i + 1] + left[i + 1]) + (top[i] + top[i + 1]));
}

// From the sides of a square, where the sum around it may not be zero, to its corners
template <typename T> static inline __attribute__((always_inline)) void squareCorners(T bottom, T top, T left, T right, T corners[4]) {
    const T error = (T)0.25 * (bottom + right - top - left);
    corners[0] = 0;
    corners[1] = bottom - error;
    corners[2] = left + error;
    corners[3] = bottom + right - 2 * error;
}

double simulationChargePresence(const Simulation* simulation, Vector2 position) {
    double presence = 1.0;
    for (int side = 0; side < 4 && simulation->has_layers; side++) {
        if (simulation->layers[side].factors == nullptr) continue;
        const double coordinate = side < 2 ? position.x : position.y, distance = side % 2 ? 1.0 - coordinate : 1.0 + coordinate;
        const double t = fmin(fmax(distance / CHARGE_FADE_DISTANCE, 0.0), 1.0);
        presence *= t * t * t * (10.0 + t * (6.0 * t - 15.0));
    }
    return presence;
}

// A cell next to a wall with a fixed value, and what goes between them
struct StaticWallCell {
    int cell, wall;
    Real flux;
};

// What part of a charge is in each column of squares around it, and then in each row
struct BoxParts {
    int span, first_column, first_row;
    double* values;
};

// In empty space the field of each charge is known. The correction is what obstacles and lenses change, that has to be solved
enum StaticFieldPart {
    STATIC_FIELD_ALL,
    STATIC_FIELD_EMPTY_SPACE,
    STATIC_FIELD_CORRECTION,
};

// Of a conducting square: what its corners give to its states, and the forces that they have for that
struct StaticSquare {
    size_t corners[4]; // in the arrays of the task, without the copies of periodic edges
    double drives[3][4], stiffness[4][4];
};

struct StaticFieldTask {
    Simulation* simulation;
    StaticSquare* squares; // null without conductors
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
    double (*square_states)[3];
    char* cleared_memory;
    size_t cleared_size;
    double* column_values; // 10 arrays for each thread, see addPeriodicFieldOfRow
    BoxParts* box_parts;   // null if the field of each charge is added. See addBoxCharges
    StaticFieldPart part;
    double tolerance;
    int iteration_count;
};

// The squares that touch a row of cells of the domain, from 1, and the first one of the two corners with which they do it
struct StaticSquareRow {
    int first, end, first_corner;
};

static StaticSquareRow staticSquaresOfRow(const Simulation* simulation, int row, bool is_above) {
    const int square_row = simulation->first_row + (!is_above ? row : simulation->is_periodic[1] && row == simulation->cells_per_side ? 1 : row + 1);
    return {simulation->row_first_square[square_row], simulation->row_first_square[square_row + 1], is_above ? 0 : 2};
}

// What H would be in the corners of a square, from the slopes around it
static void staticSquareCorners(const StaticFieldTask* task, int index, double corners[4]) {
    const size_t* cells = task->squares[index].corners;
    squareCorners((double)task->slopes[0][cells[1]], (double)task->slopes[0][cells[3]], (double)task->slopes[1][cells[2]], (double)task->slopes[1][cells[3]], corners);
}

// Field of a charge in empty space
static Vector2 stillChargeField(const StillCharge* charge, double x, double y) {
    const double distance_x = x - charge->position.x, distance_y = y - charge->position.y, square = distance_x * distance_x + distance_y * distance_y;
    if (square < 1e-20) return {};
    const double square_radius = charge->radius * charge->radius, inside = square < 40.0 * square_radius ? exp(-square / square_radius) : 0.0;
    const double factor = charge->charge * (1.0 - inside) / (2.0 * M_PI * square);
    return {factor * distance_x, factor * distance_y};
}

static double periodicDistance(double distance, bool is_periodic) {
    return is_periodic ? distance - 2.0 * floor(0.5 * distance + 0.5) : distance;
}

// Of some columns, for a charge: the distance to it, and the two functions of it in addPeriodicFieldOfRow
struct PeriodicColumns {
    double *distances, *sines, *cosines;
};

// Adds a component of the field of a charge to the points of a row, by a scale. The charge also is in the other places where periodic edges repeat it.
// With both of them periodic the total has to be 0, and there is an opposite charge spread everywhere. sums is only for this function
//
// Infinite charges in a row are cot(pi z / 2) / 4: with a and b the distances along the row and across it by pi / 2, the field along it is
// sin a cos a / (4 (sinh^2 b + sin^2 a)), and across it the same with sinh b cosh b. With both edges, some rows. What depends on the column is already calculated
static inline __attribute__((always_inline)) void addPeriodicFieldOfRow(const StillCharge* charge, const bool is_periodic[2], int component, const PeriodicColumns* columns, double y, int count, double scale, double* __restrict sums, Real* __restrict values) {
    const bool is_along_x = is_periodic[0], is_along = component == (is_along_x ? 0 : 1);
    const int image_count = !is_periodic[0] || !is_periodic[1] ? 0 : USES_DOUBLE ? 5 : 3; // what the rest add is under 1e-15 or 1e-9
    const double distance_y = periodicDistance(y - charge->position.y, is_periodic[1]), square_radius = charge->radius * charge->radius;
    const double *__restrict distances = columns->distances, *__restrict sines = columns->sines, *__restrict cosines = columns->cosines;
    const double across_all = image_count > 0 && !is_along ? -0.25 * distance_y : 0.0;
    for (int i = 0; i < count; i++) sums[i] = across_all;
    for (int image = -image_count; image <= image_count; image++) {
        const double angle = 0.5 * M_PI * (distance_y + 2.0 * image), sine = is_along_x ? sinh(angle) : sin(angle), cosine = is_along_x ? cosh(angle) : cos(angle);
        // The component in x has the functions of the column above, and the one in y the ones of the row
        if (component == 0) for (int i = 0; i < count; i++) sums[i] += 0.25 * sines[i] * cosines[i] / (sines[i] * sines[i] + sine * sine);
        else for (int i = 0; i < count; i++) sums[i] += 0.25 * sine * cosine / (sines[i] * sines[i] + sine * sine);
    }
    if (distance_y * distance_y < 40.0 * square_radius) {
        for (int i = 0; i < count; i++) {
            const double square = distances[i] * distances[i] + distance_y * distance_y;
            if (square < 1e-20) sums[i] = 0.0;
            else if (square < 40.0 * square_radius) sums[i] -= exp(-square / square_radius) * (component == 0 ? distances[i] : distance_y) / (2.0 * M_PI * square);
        }
    }
    for (int i = 0; i < count; i++) values[i] += (Real)(scale * charge->charge * sums[i]);
}

__attribute__((target("avx2"))) static void addPeriodicFieldAvx2(const StillCharge* charge, const bool is_periodic[2], int component, const PeriodicColumns* columns, double y, int count, double scale, double* sums, Real* values) {
    addPeriodicFieldOfRow(charge, is_periodic, component, columns, y, count, scale, sums, values);
}

static void addPeriodicFieldSse2(const StillCharge* charge, const bool is_periodic[2], int component, const PeriodicColumns* columns, double y, int count, double scale, double* sums, Real* values) {
    addPeriodicFieldOfRow(charge, is_periodic, component, columns, y, count, scale, sums, values);
}

// With many charges in a periodic domain their fields would take much longer than the rest. But the solver finds the field that has no forces from any one
// with the right charge in each square between four centers of cells, that is what the slopes around it add up to, and with an average of 0. This is the
// simplest: in each row the left slopes are all equal, and the lower ones add up the charge from the left
static void addBoxCharges(StaticFieldTask* task, double* row_charges, int first_row, int last_row) {
    const Simulation* simulation = task->simulation;
    const int n = simulation->cells_per_side;
    const double scale = 1.0 / (sqrt(simulation->regular_coefficient) * simulation->cell_size);
    for (int row = first_row; row < last_row; row++) {
        memset(row_charges, 0, n * sizeof(double));
        for (int i = 0; i < task->charge_count; i++) {
            const BoxParts* box = &task->box_parts[i];
            const int row_index = row - 1 - box->first_row, wrapped_row = row_index < 0 ? row_index + n : row_index, span = box->span;
            if (wrapped_row >= span) continue;
            const double *__restrict parts = box->values, charge = task->charges[i].charge * parts[span + wrapped_row];
            const int start = box->first_column, count = start + span > n ? n - start : span;
            for (int j = 0; j < count; j++) row_charges[start + j] += charge * parts[j];
            for (int j = count; j < span; j++) row_charges[start + j - n] += charge * parts[j];
        }
        double mean = 0.0, sum = 0.0, sum_mean = 0.0;
        for (int column = 0; column < n; column++) mean += row_charges[column] / n;
        for (int column = 0; column < n; column++) {
            sum += row_charges[column] - mean;
            row_charges[column] = sum;
            sum_mean += sum / n;
        }
        Real *left = task->slopes[0] + (size_t)row * (n + 2), *bottom = task->slopes[1] + (size_t)row * (n + 2);
        for (int column = 0; column < n; column++) {
            left[column + 1] = (Real)(scale * task->row_sums[row]);
            bottom[column + 1] = (Real)(scale * (row_charges[column] - sum_mean));
        }
    }
}

// Adds what each row has, always in the same order. Then the result does not depend on the threads
static double sumOfRows(ThreadPool* pool, const StaticFieldTask* task) {
    threadPoolBarrier(pool);
    double sum = 0.0;
    for (int row = 0; row <= task->simulation->cells_per_side; row++) sum += task->row_sums[row];
    threadPoolBarrier(pool);
    return sum;
}

void fieldWrapRows(const bool is_periodic[2], Real* values, int n, int first_row, int last_row) {
    const size_t stride = n + 2;
    for (int row = first_row; row <= last_row && is_periodic[0]; row++) {
        values[row * stride] = values[row * stride + n];
        values[row * stride + n + 1] = values[row * stride + 1];
    }
    if (!is_periodic[1]) return;
    if (first_row == 1 && last_row >= 1) memcpy(values + (n + 1) * stride, values + stride, stride * sizeof(Real));
    if (last_row == n && first_row <= n) memcpy(values, values + n * stride, stride * sizeof(Real));
}

void fieldLevelsPrepare(ThreadPool* pool, int thread_index, int thread_count, FieldLevel* levels, int level_count) {
    for (int l = 0; l < level_count; l++) {
        const FieldLevel *level = &levels[l], *coarse = &levels[l + 1];
        const int side = level->cells_per_side, coarse_side = (side + 1) / 2;
        const size_t level_stride = side + 2, coarse_stride = coarse_side + 2;
        if (l + 1 < level_count) {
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
}

void fieldLevelsCycle(ThreadPool* pool, int thread_index, int thread_count, const bool is_periodic[2], const FieldLevel* levels, int level_count) {
    const Real relaxation = (Real)0.8;
    for (int turn = 0; turn < 2 * level_count - 1; turn++) {
        const bool goes_down = turn < level_count - 1, is_last = turn == level_count - 1;
        const FieldLevel* level = &levels[goes_down || is_last ? turn : 2 * level_count - 2 - turn];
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
        fieldWrapRows(is_periodic, level->solution, side, level_first, level_last);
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
            fieldWrapRows(is_periodic, level->solution, side, level_first, level_last);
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
}

// The static field of some charges, as the slope that gives it: E is that slope
// turned by 90 degrees and multiplied by the stiffness. First the one of empty space. With glass or conductors its forces on
// the cells are not zero, and the slope of some displacement compensates them: conjugate gradients with the same equations of the
// simulation, preconditioned by a multigrid cycle. Then nothing moves until the charges do.
//
// In the lenses that conduct there is no field, their charges have already moved: what crosses their faces is 0, and at the surface there only is the displacement across it at
// the side that doesn't conduct, that is the surface charge. Without conductors_are_screened they are like any other lens.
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
    // The current of a charge moves what is inside of each square between four centers of cells. For the field to have the same, and not leave
    // the difference where the charge starts, it is the average in each side of the squares: with the two points of Gauss
    const double side_points[2] = {-0.5 * simulation->cell_size / sqrt(3.0), 0.5 * simulation->cell_size / sqrt(3.0)};
    if (task->box_parts) {
        while (threadPoolNextItems(&task->next_row, task->charge_count, 1, &first_row, &last_row)) {
            const StillCharge* charge = &task->charges[first_row];
            BoxParts* box = &task->box_parts[first_row];
            double* parts = box->values;
            memset(parts, 0, 2 * box->span * sizeof(double));
            for (int axis = 0; axis < 2; axis++, parts += box->span) {
                // Square 0 ends in the center of the first cell
                const double center = ((axis == 0 ? charge->position.x : charge->position.y) + 1.0) / simulation->cell_size + 0.5, radius = charge->radius / simulation->cell_size;
                const int first = (int)floor(center - 6.5 * radius), last = (int)ceil(center + 6.5 * radius);
                double before = -0.5;
                (axis == 0 ? box->first_column : box->first_row) = first - n * (int)floor((double)first / n);
                for (int i = first; i <= last; i++) {
                    const double after = i < last ? 0.5 * erf((i + 1 - center) / radius) : 0.5;
                    parts[(i - first) % n] += after - before; // a very wide one goes around
                    before = after;
                }
            }
        }
        threadPoolBarrier(pool);
        if (thread_index == 0) {
            double total = 0.0, sum = 0.0, mean = 0.0;
            for (int i = 0; i < task->charge_count; i++) total += task->charges[i].charge;
            for (int row = 1; row <= n; row++) {
                for (int i = 0; i < task->charge_count; i++) {
                    const BoxParts* box = &task->box_parts[i];
                    const int row_index = row - 1 - box->first_row, wrapped_row = row_index < 0 ? row_index + n : row_index;
                    if (wrapped_row < box->span) sum -= task->charges[i].charge * box->values[box->span + wrapped_row] / n;
                }
                sum += total / ((double)n * n); // the opposite charge that is spread everywhere
                task->row_sums[row] = sum;
                mean += sum / n;
            }
            for (int row = 1; row <= n; row++) task->row_sums[row] -= mean;
        }
        threadPoolBarrier(pool);
        first_row = 1 + (int)((int64_t)n * thread_index / thread_count);
        last_row = (int)((int64_t)n * (thread_index + 1) / thread_count);
        addBoxCharges(task, task->column_values + 10 * stride * thread_index, first_row, last_row + 1);
        fieldWrapRows(simulation->is_periodic, task->slopes[0], n, first_row, last_row);
        fieldWrapRows(simulation->is_periodic, task->slopes[1], n, first_row, last_row);
        threadPoolBarrier(pool);
    }
    const auto addRowToStatic = [=](int row, const Real* __restrict left, const Real* __restrict bottom, Real sign) {
        // Without the faces that are out of the domain
        const bool is_row_out = (row == 0 || row == n + 1) && !simulation->is_periodic[1], is_column_out = !simulation->is_periodic[0];
        const size_t grid_cell = (row + simulation->first_row) * grid_stride + simulation->first_column;
        Real *__restrict static_left = simulation->static_slopes[0] + grid_cell, *__restrict static_bottom = simulation->static_slopes[1] + grid_cell;
        for (int i = is_column_out; i <= n + 1 && !is_row_out; i++) static_left[i] += sign * left[i];
        for (int i = is_column_out; i <= n + 1 - is_column_out && !(is_row_out && row == 0); i++) static_bottom[i] += sign * bottom[i];
    };
    // Alone it is added row by row, writing two other grids takes longer than the rest. Then slopes only has a row for each thread
    const bool is_empty_space_only = task->part == STATIC_FIELD_EMPTY_SPACE;
    // With periodic edges each part also calculates its columns
    const int part_rows = is_periodic ? (n + 1) / thread_count + 1 : 16;
    while (!task->box_parts && threadPoolNextItems(&task->next_row, n + 2, part_rows, &first_row, &last_row)) {
        for (int i = 0; i < task->charge_count && is_periodic; i++) {
            const StillCharge* charge = &task->charges[i];
            const double scale = 1.0 / sqrt(simulation->regular_coefficient), half = 0.5 * simulation->cell_size; // the size of a cell by 1 / c
            double* const values = task->column_values + 10 * stride * thread_index;
            const auto addPeriodicField = simulation->uses_avx2 ? addPeriodicFieldAvx2 : addPeriodicFieldSse2;
            PeriodicColumns columns_there[3]; // the two points of the lower sides of the squares, and the centers of the cells
            for (int k = 0; k < 3; k++) columns_there[k] = {values + 3 * k * stride, values + (3 * k + 1) * stride, values + (3 * k + 2) * stride};
            for (int column = 0; column <= n + 1; column++) {
                const double x = -1.0 + (column - 0.5) * simulation->cell_size;
                for (int k = 0; k < 3; k++) {
                    const PeriodicColumns* columns = &columns_there[k];
                    const double distance = periodicDistance((k < 2 ? x - half + side_points[k] : x) - charge->position.x, simulation->is_periodic[0]), angle = 0.5 * M_PI * distance;
                    columns->distances[column] = distance;
                    columns->sines[column] = simulation->is_periodic[0] ? sin(angle) : sinh(angle);
                    columns->cosines[column] = simulation->is_periodic[0] ? cos(angle) : cosh(angle);
                }
            }
            for (int row = first_row; row < last_row; row++) {
                const double y = -1.0 + (row - 0.5) * simulation->cell_size;
                Real *left = task->slopes[0] + (is_empty_space_only ? thread_index : row) * stride, *bottom = task->slopes[1] + (is_empty_space_only ? thread_index : row) * stride;
                if (is_empty_space_only) memset(left, 0, stride * sizeof(Real)), memset(bottom, 0, stride * sizeof(Real));
                for (int k = 0; k < 2; k++) {
                    addPeriodicField(charge, simulation->is_periodic, 1, &columns_there[k], y, n + 2, -0.5 * scale, values + 9 * stride, left);
                    addPeriodicField(charge, simulation->is_periodic, 0, &columns_there[2], y - half + side_points[k], n + 2, 0.5 * scale, values + 9 * stride, bottom);
                }
                if (is_empty_space_only) addRowToStatic(row, left, bottom, (Real)1);
            }
        }
        for (int row = first_row; row < last_row && !is_periodic; row++) {
            const double y = -1.0 + (row - 0.5) * simulation->cell_size, half = 0.5 * simulation->cell_size;
            Real *left = task->slopes[0] + (is_empty_space_only ? thread_index : row) * stride, *bottom = task->slopes[1] + (is_empty_space_only ? thread_index : row) * stride;
            if (is_empty_space_only) memset(left, 0, stride * sizeof(Real)), memset(bottom, 0, stride * sizeof(Real));
            for (int i = 0; i < task->charge_count; i++) {
                const StillCharge* charge = &task->charges[i];
                const double scale = 1.0 / sqrt(simulation->regular_coefficient); // the size of a cell by 1 / c
                const double reach = 6.5 * charge->radius + simulation->cell_size, dy = y - charge->position.y;
                // Far from it all the charge is as in its center
                const int first = (int)fmin(fmax((charge->position.x - reach + 1.0) / simulation->cell_size, 0.0), n + 2.0);
                const int last = fabs(dy) > reach ? first - 1 : (int)fmin(fmax((charge->position.x + reach + 1.0) / simulation->cell_size + 1.0, -1.0), n + 1.0);
                const double factor = 0.5 * scale * charge->charge / (2.0 * M_PI), start_x = -1.0 - 0.5 * simulation->cell_size - charge->position.x, low = dy - half;
                for (int part = 0; part < 2; part++) {
                    const int start = part == 0 ? 0 : last + 1 > first ? last + 1 : first, end = part == 0 ? first : n + 2;
                    #pragma GCC ivdep
                    for (int column = start; column < end; column++) {
                        const double x = start_x + column * simulation->cell_size, square = x * x;
                        const double first_x = x - half + side_points[0], second_x = x - half + side_points[1], first_y = low + side_points[0], second_y = low + side_points[1];
                        left[column] -= (Real)(factor * dy * (1.0 / (first_x * first_x + dy * dy) + 1.0 / (second_x * second_x + dy * dy)));
                        bottom[column] += (Real)(factor * x * (1.0 / (square + first_y * first_y) + 1.0 / (square + second_y * second_y)));
                    }
                }
                for (int column = first; column <= last; column++) {
                    const double x = -1.0 + (column - 0.5) * simulation->cell_size;
                    for (double point : side_points) {
                        left[column] -= (Real)(0.5 * scale * stillChargeField(charge, x - half + point, y).y);
                        bottom[column] += (Real)(0.5 * scale * stillChargeField(charge, x, y - half + point).x);
                    }
                }
            }
            if (is_empty_space_only) addRowToStatic(row, left, bottom, (Real)1);
        }
    }
    if (is_empty_space_only) return;
    threadPoolBarrier(pool);
    first_row = 1 + (int)((int64_t)n * thread_index / thread_count);
    last_row = (int)((int64_t)n * (thread_index + 1) / thread_count);
    const int first_wall_row = first_row == 1 ? 0 : first_row, last_wall_row = last_row == n ? n + 1 : last_row; // also the ones out of the domain
    for (int row = first_wall_row; row <= last_wall_row && task->part == STATIC_FIELD_CORRECTION; row++) addRowToStatic(row, task->slopes[0] + row * stride, task->slopes[1] + row * stride, (Real)-1);
    threadPoolBarrier(pool);
    // First in empty space, if the field is not the one of the charges yet
    for (int pass = task->box_parts ? -1 : 0; pass < 2; pass++) {
        const bool is_empty_space = pass == -1, is_in_walls = pass == 0, is_in_cells = pass == 1;
        if (is_in_walls && task->wall_count == 0) continue;
        // What is left the last one solves
        const double tolerance = is_empty_space ? 1e3 * task->tolerance : task->tolerance;
        // Matrices. The rows that a thread writes are its own, and the last one also the faces after them
        {
            FieldLevel* level = &task->levels[0];
            for (int row = first_wall_row; row <= last_wall_row; row++) {
                Real* const arrays[6] = {task->left, task->bottom, task->diagonal, level->left, level->bottom, level->diagonal};
                for (Real* values : arrays) memset(values + row * stride, 0, stride * sizeof(Real));
                memset(task->solution + row * stride, 0, stride * sizeof(Real));
                if (!is_empty_space) continue;
                for (size_t cell = row * stride; cell < (row + 1) * stride; cell++) {
                    task->left[cell] = task->bottom[cell] = level->left[cell] = level->bottom[cell] = 1;
                    task->diagonal[cell] = 4;
                }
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
            for (int row = first_row; row <= last_row && is_in_cells; row++) {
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
        if (task->squares && is_in_cells) {
            FieldLevel* level = &task->levels[0];
            for (int turn = 0; turn < 2; turn++) {
                // First nothing goes to the diagonals through the conductors, and then their faces are closed
                for (int row = first_row; row <= last_row && simulation->conductors_are_screened; row++) {
                    for (int part = 0; part < 3; part++) {
                        // The left faces, the lower ones and the upper ones
                        if (turn == 1 && part == 2 && row < n) continue;
                        const int axis = part == 0 ? 0 : 1, face_row = part < 2 ? row : row + 1, grid_row = simulation->first_row + (simulation->is_periodic[1] && face_row > n ? 1 : face_row);
                        for (int j = simulation->row_first_conducting_run[axis][grid_row]; j < simulation->row_first_conducting_run[axis][grid_row + 1]; j++) {
                            const ConductingRun* run = &simulation->conducting_runs[axis][j];
                            for (int k = 0; k < run->face_count && runConducts(run); k++) {
                                const int i = (int)(run->first_face + k - grid_row * grid_stride) - simulation->first_column;
                                if (i < 1 || i > (axis == 0 ? n + 1 : n)) continue;
                                Real* const faces = (axis == 0 ? task->left : task->bottom) + face_row * stride;
                                if (turn == 1) {
                                    faces[i] = (axis == 0 ? level->left : level->bottom)[face_row * stride + i] = 0;
                                    continue;
                                }
                                if (i <= n) task->diagonal[row * stride + i] -= faces[i];
                                if (axis == 0 && i > 1) task->diagonal[row * stride + i - 1] -= faces[i];
                            }
                        }
                    }
                }
                threadPoolBarrier(pool);
            }
            // The levels only need something similar
            for (int row = first_row; row <= last_row; row++) {
                for (int is_above = 0; is_above < 2; is_above++) {
                    const StaticSquareRow squares = staticSquaresOfRow(simulation, row, is_above);
                    for (int i = squares.first; i < squares.end; i++) {
                        const StaticSquare* square = &task->squares[i];
                        const int a = squares.first_corner, b = a + 1;
                        level->left[square->corners[b]] += (Real)fmax(-square->stiffness[a][b], 0.0);
                        for (int corner = 2; corner < 4 && !is_above; corner++) level->bottom[square->corners[corner]] += (Real)fmax(-square->stiffness[corner][corner - 2], 0.0);
                    }
                }
                if (simulation->is_periodic[0]) level->left[row * stride + n + 1] = level->left[row * stride + 1];
            }
            threadPoolBarrier(pool);
            if (thread_index == 0 && simulation->is_periodic[1]) memcpy(level->bottom + (n + 1) * stride, level->bottom + stride, stride * sizeof(Real));
            threadPoolBarrier(pool);
        }
        fieldLevelsPrepare(pool, thread_index, thread_count, task->levels, task->level_count);

        // The forces of the field of empty space, and how strong its fluxes are
        FieldLevel* finest = &task->levels[0];
        Real *residual = finest->source, *preconditioned = finest->solution, *direction = task->direction, *product = task->product, *solution = task->solution;
        for (int row = first_row; row <= last_row; row++) {
            double flux_sum = 0.0;
            const size_t grid_cell = (row + simulation->first_row) * grid_stride + simulation->first_column;
            const Real *slopes_left = task->slopes[0] + row * stride, *slopes_bottom = task->slopes[1] + row * stride;
            const Real *previous_left = simulation->slopes[0] + grid_cell, *previous_bottom = simulation->slopes[1] + grid_cell;
            const int* walls = task->walls + row * stride;
            const Real *left = task->left + row * stride, *bottom = task->bottom + row * stride;
            for (int i = 1; i <= n; i++) {
                residual[row * stride + i] = left[i + 1] * slopes_left[i + 1] - left[i] * slopes_left[i] + bottom[i + stride] * slopes_bottom[i + stride] - bottom[i] * slopes_bottom[i];
                // Where a wall ends they are not the ones of the field. With the ones that were there before, small changes need less precision
                if (!is_in_cells || walls[i] == walls[i - 1]) flux_sum += left[i] * slopes_left[i] * slopes_left[i];
                if (!is_in_cells || walls[i] == walls[(ptrdiff_t)i - (ptrdiff_t)stride]) flux_sum += bottom[i] * slopes_bottom[i] * slopes_bottom[i];
                flux_sum += left[i] * previous_left[i] * previous_left[i] + bottom[i] * previous_bottom[i] * previous_bottom[i];
            }
            const int grid_row = row + simulation->first_row;
            for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row] && simulation->has_slope_jumps && is_in_cells; j++) {
                const IrregularCell* irregular = &simulation->irregular_cells[j];
                const int i = (int)(irregular->cell - grid_cell);
                double slopes[4], sum = 0.0;
                cornerSlopes(slopes, slopes_left - stride, slopes_left, slopes_left + stride, slopes_bottom, slopes_bottom + stride, i);
                for (int k = 0; k < 4; k++) sum += irregular->corner_coefficients[k] * slopes[k];
                residual[row * stride + i] += (Real)(simulation->mass[irregular->cell] * corner_scale * sum);
            }
            for (int is_above = 0; is_above < 2 && task->squares && is_in_cells; is_above++) {
                const StaticSquareRow squares = staticSquaresOfRow(simulation, row, is_above);
                for (int j = squares.first; j < squares.end; j++) {
                    const StaticSquare* square = &task->squares[j];
                    double corners[4];
                    staticSquareCorners(task, j, corners);
                    for (int corner = squares.first_corner; corner < squares.first_corner + 2; corner++) {
                        double force = 0.0;
                        for (int k = 0; k < 4; k++) force += square->stiffness[corner][k] * corners[k];
                        residual[square->corners[corner]] -= (Real)force;
                        flux_sum += 0.5 * force * corners[corner];
                    }
                }
            }
            task->row_sums[row] = flux_sum;
        }
        const int wall_count = is_in_cells ? task->wall_count : 0;
        if (thread_index == 0) task->row_sums[0] = 0.0;
        const double flux_sum = sumOfRows(pool, task);

        double previous_product = 0.0;
        for (int iteration = 0; iteration < 200 && flux_sum > 0.0; iteration++) {
            fieldLevelsCycle(pool, thread_index, thread_count, simulation->is_periodic, task->levels, task->level_count);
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
            if (!(sum > tolerance * flux_sum)) break;
            const Real ratio = iteration > 0 ? (Real)(sum / previous_product) : (Real)0;
            previous_product = sum;
            for (int row = first_row; row <= last_row; row++) {
                for (size_t cell = row * stride + 1; cell <= row * stride + n; cell++) direction[cell] = preconditioned[cell] + ratio * direction[cell];
            }
            fieldWrapRows(simulation->is_periodic, direction, n, first_row, last_row);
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
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row] && simulation->has_slope_jumps && is_in_cells; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const size_t cell = row_start + irregular->cell - (grid_row * grid_stride + simulation->first_column);
                    const Real corners[4] = {direction[cell - stride - 1], direction[cell - stride + 1], direction[cell + stride - 1], direction[cell + stride + 1]};
                    for (int k = 0; k < 4; k++) product[cell] -= (Real)simulation->mass[irregular->cell] * corner_scale * irregular->corner_coefficients[k] * corners[k];
                }
                for (int is_above = 0; is_above < 2 && task->squares && is_in_cells; is_above++) {
                    const StaticSquareRow squares = staticSquaresOfRow(simulation, row, is_above);
                    for (int j = squares.first; j < squares.end; j++) {
                        const StaticSquare* square = &task->squares[j];
                        for (int corner = squares.first_corner; corner < squares.first_corner + 2; corner++) {
                            double force = 0.0;
                            for (int k = 0; k < 4; k++) force += square->stiffness[corner][k] * (double)direction[square->corners[k]];
                            product[square->corners[corner]] += (Real)force;
                        }
                    }
                }
                for (int i = wall_count > 0 ? task->row_first_wall_cell[row] : 0; wall_count > 0 && i < task->row_first_wall_cell[row + 1]; i++) {
                    product[task->wall_cells[i].cell] -= task->wall_cells[i].flux * (Real)task->wall_directions[task->wall_cells[i].wall];
                }
                for (size_t cell = row_start + 1; cell <= row_start + n; cell++) row_sum += (double)direction[cell] * (double)product[cell];
                task->row_sums[row] = row_sum;
            }
            const double direction_sum = sumOfRows(pool, task);
            // While it converges the length is below 3. A closed box has the same field with any constant added to the solution, and when only rounding
            // is left the direction is that constant, with almost no fluxes
            if (!(direction_sum > 0.0) || (sum < 1e3 * tolerance * flux_sum && sum > 3.0 * direction_sum)) break;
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
        fieldWrapRows(simulation->is_periodic, solution, n, first_row, last_row);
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
    if (task->squares) {
        for (int row = first_row; row <= last_row; row++) {
            const StaticSquareRow squares = staticSquaresOfRow(simulation, row, false);
            for (int i = squares.first; i < squares.end; i++) {
                double corners[4];
                staticSquareCorners(task, i, corners);
                for (int j = 0; j < 3; j++) {
                    task->square_states[i][j] = 0.0;
                    for (int k = 0; k < 4; k++) task->square_states[i][j] += task->squares[i].drives[j][k] * corners[k];
                    simulation->static_square_states[i][j] += (Real)task->square_states[i][j];
                }
            }
        }
        threadPoolBarrier(pool);
        // In the sides that the surface crosses, what the squares have
        for (int row = first_row; row <= last_row && simulation->conductors_are_screened; row++) {
            for (int axis = 0; axis < 2; axis++) {
                const int grid_row = row + simulation->first_row;
                for (int j = simulation->row_first_conducting_run[axis][grid_row]; j < simulation->row_first_conducting_run[axis][grid_row + 1]; j++) {
                    const ConductingRun* run = &simulation->conducting_runs[axis][j];
                    for (int k = 0; k < run->face_count && runConducts(run); k++) {
                        const int i = (int)(run->first_face + k - grid_row * grid_stride) - simulation->first_column;
                        if (i >= 1 && i <= n + 1) task->slopes[axis][row * stride + i] = 0;
                    }
                }
            }
            for (int is_above = 0; is_above < 2; is_above++) {
                const StaticSquareRow squares = staticSquaresOfRow(simulation, row, is_above);
                for (int i = squares.first; i < squares.end; i++) {
                    const ConductingSquare* square = &simulation->squares[i];
                    const double* state = task->square_states[i];
                    for (int side = is_above ? 0 : 1; side < (is_above ? 1 : 4); side++) {
                        const double part = square->parts[side], across = part * state[0] + (1.0 - part) * state[1], along = (part / square->stiffness[0] + (1.0 - part) / square->stiffness[1]) * state[2];
                        if (part <= 0.0 || part >= 1.0) continue;
                        const size_t face = task->squares[i].corners[side == 0 ? 1 : side == 2 ? 2 : 3];
                        task->slopes[side / 2][face] += (Real)(0.5 * (side < 2 ? along * square->normal.x - across * square->normal.y : along * square->normal.y + across * square->normal.x)); // each side is in two squares
                    }
                }
            }
        }
        threadPoolBarrier(pool);
        if (thread_index == 0 && simulation->conductors_are_screened && !simulation->is_periodic[1]) {
            // The last faces are not in any row of cells
            const int grid_row = n + 1 + simulation->first_row;
            for (int j = simulation->row_first_conducting_run[1][grid_row]; j < simulation->row_first_conducting_run[1][grid_row + 1]; j++) {
                const ConductingRun* run = &simulation->conducting_runs[1][j];
                for (int k = 0; k < run->face_count && runConducts(run); k++) {
                    const int i = (int)(run->first_face + k - grid_row * grid_stride) - simulation->first_column;
                    if (i >= 1 && i <= n) task->slopes[1][(n + 1) * stride + i] = 0;
                }
            }
        }
        for (Real* slopes : task->slopes) fieldWrapRows(simulation->is_periodic, slopes, n, first_row, last_row);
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
static bool addStaticField(Simulation* simulation, ThreadPool* pool, int thread_count, const StillCharge* charges, int charge_count, StaticFieldPart part, double shown_tolerance = 1e-8) {
    if (charge_count == 0) return true;
    MemoryArena* scratch = simulation->scratch;
    const int n = simulation->cells_per_side;
    const size_t scratch_start = scratch->used, stride = n + 2, size = stride * stride, kept_count = simulation->irregular_cell_count;
    const bool has_periodic_edges = simulation->is_periodic[0] || simulation->is_periodic[1];
    StaticFieldTask task = {};
    task.simulation = simulation;
    task.charges = charges;
    task.charge_count = charge_count;
    task.part = part;
    // What is added later where nothing moves is only shown, and it has to be fast
    task.tolerance = simulation->time > 0.0 && !simulation->preparation ? shown_tolerance : USES_DOUBLE ? 1e-20 : 1e-11;
    if (part == STATIC_FIELD_EMPTY_SPACE) {
        task.cleared_size = (2 * stride * thread_count * sizeof(Real) + 63) & ~(size_t)63;
        const size_t column_size = has_periodic_edges ? 10 * stride * thread_count * sizeof(double) : 0;
        if (memoryArenaAvailable(scratch) < task.cleared_size + column_size + 128) return false;
        task.cleared_memory = (char*)memoryArenaPushUncleared(scratch, task.cleared_size, 64);
        for (int i = 0; i < 2; i++) task.slopes[i] = (Real*)task.cleared_memory + i * stride * thread_count;
        if (has_periodic_edges) task.column_values = memoryArenaPushArrayUncleared<double>(scratch, 10 * stride * thread_count);
        threadPoolRun(pool, thread_count < n ? thread_count : n, staticFieldTask, &task);
        simulation->has_static_slopes = true;
        scratch->used = scratch_start;
        return true;
    }
    size_t value_count = 8 * size;
    for (int side = n;; side = (side + 1) / 2) {
        task.levels[task.level_count++].cells_per_side = side;
        value_count += 7 * (size_t)(side + 2) * (side + 2);
        if (side <= 8) break;
    }
    task.cleared_size = (value_count * sizeof(Real) + 63) & ~(size_t)63;
    const size_t needed_size = task.cleared_size + 2 * size * sizeof(int) + kept_count * sizeof(StaticWallCell) + 2 * stride * sizeof(double) + 5 * (kept_count + 1) * sizeof(double) + (has_periodic_edges ? 10 * stride * thread_count * sizeof(double) : 0)
        + simulation->square_count * (sizeof(StaticSquare) + 3 * sizeof(double)) + 4096;
    if (memoryArenaAvailable(scratch) < needed_size) return false;
    // Each charge takes as long as an iteration, more or less, and without the field of each one some ten more are needed
    size_t part_count = 0;
    for (int i = 0; i < charge_count; i++) part_count += 2 * (size_t)fmin(2.0 * ceil(6.5 * charges[i].radius / simulation->cell_size) + 2.0, n);
    if (simulation->is_periodic[0] && simulation->is_periodic[1] && charge_count > 16 && memoryArenaAvailable(scratch) >= needed_size + part_count * sizeof(double) + charge_count * sizeof(BoxParts) + 64) {
        task.box_parts = memoryArenaPushArray<BoxParts>(scratch, charge_count);
        double* next_parts = memoryArenaPushArrayUncleared<double>(scratch, part_count);
        for (int i = 0; i < charge_count; i++) {
            task.box_parts[i].span = (int)fmin(2.0 * ceil(6.5 * charges[i].radius / simulation->cell_size) + 2.0, n);
            task.box_parts[i].values = next_parts;
            next_parts += 2 * task.box_parts[i].span;
        }
    }
    task.cleared_memory = (char*)memoryArenaPushUncleared(scratch, task.cleared_size, 64);
    Real* next_values = (Real*)task.cleared_memory;
    Real** const fine_arrays[8] = {&task.left, &task.bottom, &task.diagonal, &task.solution, &task.direction, &task.product, &task.slopes[0], &task.slopes[1]};
    for (Real** values : fine_arrays) *values = next_values, next_values += size;
    for (int i = 0; i < task.level_count; i++) {
        FieldLevel* level = &task.levels[i];
        Real** const arrays[7] = {&level->left, &level->bottom, &level->diagonal, &level->inverse_diagonal, &level->solution, &level->source, &level->residual};
        for (Real** values : arrays) *values = next_values, next_values += (size_t)(level->cells_per_side + 2) * (level->cells_per_side + 2);
    }
    if (has_periodic_edges) task.column_values = memoryArenaPushArrayUncleared<double>(scratch, 10 * stride * thread_count);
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
    if (simulation->has_conductors) {
        task.squares = memoryArenaPushArray<StaticSquare>(scratch, simulation->square_count);
        task.square_states = (double(*)[3])memoryArenaPushArray<double>(scratch, 3 * (size_t)simulation->square_count);
        for (int i = 0; i < simulation->square_count; i++) {
            const ConductingSquare* square = &simulation->squares[i];
            StaticSquare* result = &task.squares[i];
            for (int j = 0; j < 4; j++) {
                const int cell = simulation->square_forces[i].corners[j];
                result->corners[j] = (cell / simulation->stride - simulation->first_row) * stride + cell % simulation->stride - simulation->first_column;
            }
            double capacities[3][3], conductances[3][3], inverse[3][3] = {};
            conductingSquareMatrices(square, capacities, conductances);
            bool conducts[2];
            for (int side = 0; side < 2; side++) {
                const int switch_shape = simulation->medium_switches[square->media[side]];
                conducts[side] = square->rates[side] > 0.0 && (switch_shape == 0 || (simulation->applied_switches >> (switch_shape - 1) & 1));
            }
            const bool is_screened = simulation->conductors_are_screened && (conducts[0] || conducts[1]);
            if (!is_screened) invertMatrix(capacities, inverse);
            for (int side = 0; side < 2 && is_screened; side++) inverse[side][side] = conducts[side] ? 0.0 : 1.0 / square->weights[side];
            for (int j = 0; j < 3; j++) for (int k = 0; k < 4; k++) for (int l = 0; l < 3; l++) result->drives[j][k] += inverse[j][l] * square->forces[k][l];
            for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) for (int l = 0; l < 3; l++) result->stiffness[j][k] += square->forces[j][l] * result->drives[l][k];
        }
    }
    double** const wall_arrays[5] = {&task.wall_diagonals, &task.wall_solutions, &task.wall_residuals, &task.wall_directions, &task.wall_products};
    for (double** values : wall_arrays) *values = memoryArenaPushArray<double>(scratch, task.wall_count + 1);
    for (int i = 0; i < wall_cell_count; i++) task.wall_diagonals[task.wall_cells[i].wall] += (double)task.wall_cells[i].flux;
    threadPoolRun(pool, thread_count < n ? thread_count : n, staticFieldTask, &task);
    simulation->static_iteration_count = task.iteration_count;
    simulation->has_static_slopes = true;
    scratch->used = scratch_start;
    return true;
}

// The static field goes to the slopes, that are all the electric field. The layers can't have static
// fields, and must not see the one that is at their edge
static void includeStaticField(Simulation* simulation) {
    const int n = simulation->cells_per_side, stride = simulation->stride, first_row = simulation->first_row, first_column = simulation->first_column;
    // The walls with a fixed value need the displacement too
    Real *u = simulation->fields.displacement, *start_u = simulation->static_displacement;
    for (int row = 1; row <= n; row++) {
        for (int column = 1; column <= n; column++) {
            const int cell = (row + first_row) * stride + column + first_column;
            if (simulation->displacement_is_kept[cell]) u[cell] += start_u[cell];
        }
    }
    for (int i = 0; i < n && simulation->has_layers; i++) {
        const int cell = simulationCell(simulation, 0, i), column_cell = simulationCell(simulation, i, 0), upper_cell = column_cell + n * stride;
        if (!simulation->is_periodic[0]) {
            simulation->edge_slopes[EDGE_LEFT][i] += simulation->static_slopes[0][cell];
            simulation->edge_slopes[EDGE_RIGHT][i] += simulation->static_slopes[0][cell + n];
        }
        if (!simulation->is_periodic[1]) {
            simulation->edge_slopes[EDGE_BOTTOM][i] += simulation->static_slopes[1][column_cell];
            simulation->edge_slopes[EDGE_TOP][i] += simulation->static_slopes[1][upper_cell];
        }
    }
    const size_t cell_count = (size_t)stride * (simulation->rows + 2);
    for (int i = 0; i < 2; i++) {
        for (size_t cell = 0; cell < cell_count; cell++) simulation->slopes[i][cell] += simulation->static_slopes[i][cell];
        memset(simulation->static_slopes[i], 0, cell_count * sizeof(Real));
    }
    for (int i = 0; i < simulation->square_count; i++) {
        for (int j = 0; j < 3; j++) simulation->square_states[i][j] += simulation->static_square_states[i][j], simulation->static_square_states[i][j] = 0;
    }
    simulation->has_static_slopes = false;
    memset(start_u, 0, cell_count * sizeof(Real));
}

// The equations keep the charge that fades at an absorbing edge where it was, or its opposite one, and its field stays there. The
// static field of what has appeared or disappeared along the way solves it. As it is static the waves don't notice
//
// To show it each frame needs it, and the correction is slow. It is solved for what has faded since the last time, and if it isn't exact only when it
// takes a small part of the time. Until then it has the field of empty space, that is almost all
static void updateStaticField(Simulation* simulation, ThreadPool* pool, int thread_count, bool is_exact) {
    if (simulation->free_charge_count > 0) return; // the steps do it, see writeFadedCharges
    if (!simulation->static_slopes[0] || !simulation->has_layers) return;
    const double start_time = simulation->static_time, end_time = simulation->time;
    static StillCharge charges[4096];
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
            const double presence = simulationChargePresence(simulation, placementPoint(&placement, charge->position)), change = presence - previous_presence;
            previous_presence = presence;
            if (part == 0 || change == 0.0) continue;
            const Placement middle = motionPlacement(&charge->motion, charge->center, time - 0.5 * (end_time - start_time) / part_count);
            charges[charge_count++] = {placementPoint(&middle, charge->position), charge->radius, change * charge->charge};
            if (charge_count < (int)ARRAY_COUNT(charges)) continue;
            addStaticField(simulation, pool, thread_count, charges, charge_count, STATIC_FIELD_ALL);
            charge_count = 0;
        }
    }
    simulation->static_time = fmax(start_time, end_time);
    if (simulation->is_uniform) {
        addStaticField(simulation, pool, thread_count, charges, charge_count, STATIC_FIELD_EMPTY_SPACE);
        return;
    }
    if (charge_count > MAX_UNCORRECTED_CHARGES) {
        addStaticField(simulation, pool, thread_count, charges, charge_count, STATIC_FIELD_ALL);
        return;
    }
    const bool is_full = simulation->uncorrected_charge_count + charge_count > MAX_UNCORRECTED_CHARGES;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    const double start_seconds = (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
    if (simulation->uncorrected_charge_count == 0 && !is_exact && charge_count > 0) simulation->last_correction_end = start_seconds; // since something fades
    const bool is_due = simulation->uncorrected_charge_count > 0 && (is_exact || is_full || start_seconds > simulation->last_correction_end
        + (charge_count == 0 ? 8.0 : 40.0) * simulation->last_correction_seconds); // better when nothing is fading, then it is the last one
    if (is_due) {
        addStaticField(simulation, pool, thread_count, simulation->uncorrected_charges, simulation->uncorrected_charge_count, STATIC_FIELD_CORRECTION, is_exact ? 1e-8 : 1e-6);
        simulation->uncorrected_charge_count = 0;
        clock_gettime(CLOCK_MONOTONIC, &now);
        const double end_seconds = (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
        simulation->last_correction_end = end_seconds;
        simulation->last_correction_seconds = end_seconds - start_seconds;
    }
    addStaticField(simulation, pool, thread_count, charges, charge_count, is_exact ? STATIC_FIELD_ALL : STATIC_FIELD_EMPTY_SPACE);
    // The ones that are close together are almost the same for what is solved, and each one takes its time
    for (int i = 0; i < charge_count && !is_exact; i++) {
        StillCharge* other = simulation->uncorrected_charges;
        const StillCharge *charge = &charges[i], *end = other + simulation->uncorrected_charge_count;
        while (other < end && (other->radius != charge->radius || other->charge * charge->charge < 0.0
            || hypot(other->position.x - charge->position.x, other->position.y - charge->position.y) > 0.5 * charge->radius)) other++;
        if (other == end) {
            *other = *charge;
            simulation->uncorrected_charge_count++;
            continue;
        }
        other->charge += charge->charge;
        const double part = charge->charge / other->charge;
        other->position = {other->position.x + part * (charge->position.x - other->position.x), other->position.y + part * (charge->position.y - other->position.y)};
    }
}

void simulationUpdateStaticField(Simulation* simulation, ThreadPool* pool, int thread_count, bool is_exact) {
    updateStaticField(simulation, pool, thread_count, is_exact);
}

// The weights of the charges of a radius in the centers of the cells around them and in the faces, when they are in some places inside of a cell. Each
// one with the coefficients of its Taylor series in the distance, relative to the radius
struct ChargeWeights {
    double radius;
    int count, stride, place_count;
    Real* values; // for each place 4 rows of the centers and 4 of the faces
};

static void prepareChargeWeights(Simulation* simulation, MemoryArena* arena) {
    ChargeWeights* const all_weights = memoryArenaPushArray<ChargeWeights>(arena, MAX_PULSES);
    int weights_count = 0;
    for (int c = 0; c < simulation->charge_count; c++) {
        Charge* charge = &simulation->charges[c];
        for (int i = 0; i < weights_count && !charge->weights; i++) if (all_weights[i].radius == charge->radius) charge->weights = &all_weights[i];
        if (charge->weights) continue;
        ChargeWeights* weights = &all_weights[weights_count++];
        charge->weights = weights;
        const double radius = charge->radius / simulation->cell_size;
        const int reach = (int)ceil(CHARGE_REACH * radius), count = 2 * reach + 3;
        *weights = {charge->radius, count, (count + 7) & ~7, (int)fmin(ceil(256.0 / radius), MAX_WEIGHT_PLACES)};
        weights->values = (Real*)memoryArenaPushUncleared(arena, (size_t)(weights->place_count + 1) * 8 * weights->stride * sizeof(Real), 64);
        for (int place = 0; place <= weights->place_count; place++) {
            Real* const centers = weights->values + (size_t)place * 8 * weights->stride;
            Real* const faces = centers + 4 * weights->stride;
            double previous[4] = {};
            for (int k = -1; k < count; k++) {
                const double cells = k - reach - (double)place / weights->place_count, x = cells / radius, value = exp(-x * x);
                const double series[4] = {value, -2.0 * x * value, (2.0 * x * x - 1.0) * value, x * (2.0 - 4.0 / 3.0 * x * x) * value};
                // With the averages in the faces the electric field has exactly the charge that moves, and nothing stays behind. With the values
                // in their centers the trail grows with the distance
                const double integral[4] = {0.5 * sqrt(M_PI) * radius * erf(x), radius * series[0], radius * series[1] / 2.0, radius * series[2] / 3.0};
                for (int j = 0; j < 4; j++) {
                    if (k >= 0) centers[j * weights->stride + k] = (Real)series[j], faces[j * weights->stride + k] = (Real)(integral[j] - previous[j]);
                    previous[j] = integral[j];
                }
            }
        }
    }
}

// The charges are as wide as some cells, and two of them that go through each other hardly notice it. To each pair this adds the force between two Gaussians of a smaller
// radius, the core, minus the one between theirs, that the fields already have: with r^2 / (radius_1^2 + radius_2^2) = s and c = 1 / ratio^2,
//     charge_1 * charge_2 / (2 pi r) * (exp(-s) - exp(-c s))
// It goes to zero at a few radii. CHARGES_SINGLE_STEPS doesn't have it. It doesn't need the fields, so between two pushes the charges feel it in each step. It is instantaneous and only electric, as if they were slow and out of the lenses
struct ChargeCores {
    double square_ratio; // c
    int sub_steps;       // in each time step
    double velocity_age; // from the time of the velocities, as what this force changes, to the one of the positions
    // In order of the square of the domain where they are in the last push
    int side;
    int* first_charges; // of each square, the last one is the end
    int count;
    int *order, *squares; // index in Simulation.charges, and square
    Vector2 *shifts, *starts; // what the periodic edges add to the position, and where they were at the start of a step
    double *x, *y, *charges, *square_radii; // charges with what the absorbing edges leave of them, radius^2
    // (exp(-s) - exp(-c s)) / s with its two derivatives, and its integral from each s, in equidistant places
    double (*table)[4];
};

static const double CORE_REACH = 10.0; // of s, there the force is 5e-5 of the one between two points
static const int CORE_TABLE_SIZE = 4096, MAX_CORE_SQUARES = 64, MAX_CORE_SUB_STEPS = 16;

// In the squares, when the fields push them. In one thread, to have the same order with any number of them
static void sortCores(Simulation* simulation, double time_step) {
    ChargeCores* cores = simulation->cores;
    double max_radius = 0.0, min_radius = INFINITY, max_speed = 0.0, max_charge = 0.0, min_mass = INFINITY;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        if (charge->motion.free_mass == 0.0) continue;
        max_radius = fmax(max_radius, charge->radius);
        min_radius = fmin(min_radius, charge->radius);
        max_speed = fmax(max_speed, hypot(charge->velocity.x, charge->velocity.y));
        max_charge = fmax(max_charge, fabs(charge->charge));
        min_mass = fmin(min_mass, charge->motion.free_mass);
    }
    // Until the next push each one goes through a quarter of its radius at most
    const double reach = sqrt(2.0 * CORE_REACH) * max_radius + 0.5 * max_radius;
    const int side = cores->side = 2.0 / reach < 3.0 ? 1 : (int)fmin(2.0 / reach, MAX_CORE_SQUARES);
    // Two that meet don't go through more than a third of their cores at once, and the oscillation of two in the same place has some 20 parts
    const double core = sqrt(2.0 / cores->square_ratio) * min_radius, frequency = max_charge * sqrt((cores->square_ratio - 1.0) / (2.0 * M_PI * min_radius * min_radius * min_mass));
    cores->sub_steps = (int)fmin(fmax(ceil(time_step * fmax(2.0 * max_speed / (0.35 * core), frequency / 0.3)), 1.0), MAX_CORE_SUB_STEPS);
    memset(cores->first_charges, 0, (side * side + 2) * sizeof(int));
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < simulation->charge_count; i++) {
            const Charge* charge = &simulation->charges[i];
            if (charge->motion.free_mass == 0.0) continue;
            const Vector2 position = {periodicDistance(charge->position.x, simulation->is_periodic[0]), periodicDistance(charge->position.y, simulation->is_periodic[1])};
            const int square = (int)fmin(fmax(0.5 * (position.y + 1.0) * side, 0.0), side - 1.0) * side + (int)fmin(fmax(0.5 * (position.x + 1.0) * side, 0.0), side - 1.0);
            if (pass == 0) {
                cores->first_charges[square + 2]++;
                continue;
            }
            const int place = cores->first_charges[square + 1]++;
            cores->order[place] = i;
            cores->squares[place] = square;
            cores->shifts[place] = {position.x - charge->position.x, position.y - charge->position.y};
            cores->charges[place] = charge->charge * charge->presence;
            cores->square_radii[place] = charge->radius * charge->radius;
        }
        for (int square = 2; square < side * side + 2 && pass == 0; square++) cores->first_charges[square] += cores->first_charges[square - 1];
    }
}

static void startCores(Simulation* simulation, MemoryArena* arena, double ratio) {
    ChargeCores* cores = simulation->cores = memoryArenaPushArray<ChargeCores>(arena, 1);
    const int count = cores->count = simulation->free_charge_count;
    cores->square_ratio = 1.0 / (ratio * ratio);
    cores->first_charges = memoryArenaPushArray<int>(arena, MAX_CORE_SQUARES * MAX_CORE_SQUARES + 2);
    cores->order = memoryArenaPushArray<int>(arena, 2 * count);
    cores->squares = cores->order + count;
    cores->shifts = memoryArenaPushArray<Vector2>(arena, 2 * count);
    cores->starts = cores->shifts + count;
    cores->x = memoryArenaPushArray<double>(arena, 4 * count);
    cores->y = cores->x + count;
    cores->charges = cores->y + count;
    cores->square_radii = cores->charges + count;
    cores->table = (double(*)[4])memoryArenaPushArray<double>(arena, 4 * (CORE_TABLE_SIZE + 1));
    const double c = cores->square_ratio, spacing = CORE_REACH / CORE_TABLE_SIZE;
    for (int i = CORE_TABLE_SIZE; i >= 0; i--) {
        const double s = i * spacing;
        double* values = cores->table[i];
        if (c * s < 0.5) {
            // Its series, the differences are too small for the other way
            double power = 1.0, factorial = 1.0, c_power = 1.0;
            values[0] = values[1] = values[2] = 0.0;
            double powers[3] = {0.0, 0.0, 1.0}; // s^(n - 3), s^(n - 2) and s^(n - 1), when they are not below zero
            for (int n = 1; n < 20; n++) {
                factorial *= -n;
                c_power *= c;
                const double factor = (1.0 - c_power) / factorial;
                values[0] += factor * powers[2];
                values[1] += factor * (n - 1) * powers[1];
                values[2] += factor * (n - 1) * (n - 2) * powers[0];
                power *= s;
                powers[0] = powers[1], powers[1] = powers[2], powers[2] = power;
            }
        } else {
            const double wide = exp(-s), narrow = exp(-c * s);
            values[0] = (wide - narrow) / s;
            values[1] = (c * narrow - wide - values[0]) / s;
            values[2] = (wide - c * c * narrow - 2.0 * values[1]) / s;
        }
        // With the values and the derivatives at both sides
        const double* next = cores->table[i + 1];
        values[3] = i == CORE_TABLE_SIZE ? 0.0 : next[3] + spacing * (0.5 * (values[0] + next[0]) + spacing * (0.1 * (values[1] - next[1]) + spacing / 120.0 * (values[2] + next[2])));
    }
    sortCores(simulation, simulation->time_step);
}

static void placeCores(const Simulation* simulation, int first, int last, double duration) {
    ChargeCores* cores = simulation->cores;
    for (int i = first; i < last; i++) {
        const Charge* charge = &simulation->charges[cores->order[i]];
        cores->x[i] = charge->position.x + duration * charge->velocity.x + cores->shifts[i].x;
        cores->y[i] = charge->position.y + duration * charge->velocity.y + cores->shifts[i].y;
    }
}

// Of the rest of them on one, from the places of placeCores. energy can be null, and it is half of the one of each pair
static Vector2 coreForce(const Simulation* simulation, int index, double* energy) {
    const ChargeCores* cores = simulation->cores;
    const int side = cores->side, column = cores->squares[index] % side, row = cores->squares[index] / side, reach = side == 1 ? 0 : 1;
    const double x = cores->x[index], y = cores->y[index], charge = cores->charges[index], square_radius = cores->square_radii[index];
    const double period_x = simulation->is_periodic[0] ? 2.0 : 0.0, period_y = simulation->is_periodic[1] ? 2.0 : 0.0, scale = CORE_TABLE_SIZE / CORE_REACH;
    Vector2 force = {};
    double energy_sum = 0.0;
    for (int i = -reach; i <= reach; i++) {
        for (int j = -reach; j <= reach; j++) {
            int other_row = row + i, other_column = column + j;
            if (simulation->is_periodic[1]) other_row = (other_row + side) % side;
            if (simulation->is_periodic[0]) other_column = (other_column + side) % side;
            if (other_row < 0 || other_row >= side || other_column < 0 || other_column >= side) continue;
            const int square = other_row * side + other_column, end = cores->first_charges[square + 1];
            for (int start = cores->first_charges[square]; start < end; start += 64) {
                // Most of them are too far
                double distances_x[64], distances_y[64], squares[64];
                const int count = end - start < 64 ? end - start : 64;
                for (int k = 0; k < count; k++) {
                    double distance_x = x - cores->x[start + k], distance_y = y - cores->y[start + k];
                    distance_x -= distance_x > 1.0 ? period_x : distance_x < -1.0 ? -period_x : 0.0;
                    distance_y -= distance_y > 1.0 ? period_y : distance_y < -1.0 ? -period_y : 0.0;
                    distances_x[k] = distance_x, distances_y[k] = distance_y;
                    squares[k] = (distance_x * distance_x + distance_y * distance_y) / (square_radius + cores->square_radii[start + k]);
                }
                for (int k = 0; k < count; k++) {
                    if (!(squares[k] < CORE_REACH) || start + k == index) continue;
                    const double place = squares[k] * scale;
                    const int closest = (int)(place + 0.5);
                    const double* values = cores->table[closest];
                    const double t = (place - closest) / scale;
                    const double factor = charge * cores->charges[start + k] / (2.0 * M_PI * (square_radius + cores->square_radii[start + k])) * (values[0] + t * (values[1] + 0.5 * t * values[2]));
                    force = {force.x + factor * distances_x[k], force.y + factor * distances_y[k]};
                    if (energy) energy_sum += charge * cores->charges[start + k] / (4.0 * M_PI) * (values[3] - t * (values[0] + t * (0.5 * values[1] + t / 6.0 * values[2])));
                }
            }
        }
    }
    if (energy) *energy = 0.5 * energy_sum;
    return force;
}

// How many steps the charges that the fields push can go in a straight line. As with the steps of the waves there is a limit to be stable: the
// plasma frequency, that is the one of the density where each charge is. For a set of charges the matrix of what each one does to the others
// has the integrals of the products of their densities, and its eigenvalues are at most the largest sum of a row. The charges can get closer
// later, so it is calculated again as they move. The time step is already stable for all of them in the same place
static void choosePushInterval(Simulation* simulation, double time_step) {
    double max_speed = sqrt(simulation->regular_coefficient) * simulation->cell_size, min_radius = INFINITY;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        if (charge->motion.free_mass == 0.0) continue;
        max_speed = fmax(max_speed, hypot(charge->velocity.x, charge->velocity.y));
        min_radius = fmin(min_radius, charge->radius);
    }
    // Measured: when they or the waves go through more of their radius, the error is over the one of the grid
    double max_interval = fmin(0.25 * min_radius / (time_step * max_speed), MAX_STEPS_PER_PASS);
    // The density is only calculated again when it can be another one. It would have to be 16 times larger to be unstable
    simulation->stiffness_reach -= simulation->push_interval * time_step * max_speed;
    if (max_interval >= 2.0 && simulation->stiffness_reach <= 0.0) {
        simulation->stiffness_reach = min_radius;
        MemoryArena* scratch = simulation->scratch;
        const size_t scratch_start = scratch->used;
        int count = 0;
        double max_radius = 0.0;
        for (int i = 0; i < simulation->charge_count; i++) {
            if (simulation->charges[i].motion.free_mass == 0.0) continue;
            max_radius = fmax(max_radius, simulation->charges[i].radius);
            count++;
        }
        // In order of the square of the domain where they are, as wide as the distance where they still do something to each other. The ones outside
        // of it are in the closest one
        const double max_reach = sqrt(24.0) * max_radius;
        const int side = 2.0 / max_reach < 3.0 ? 1 : (int)fmin(2.0 / max_reach, 64.0);
        int* const first_charges = memoryArenaPushArray<int>(scratch, side * side + 2);
        double* const values = memoryArenaPushArray<double>(scratch, 6 * (size_t)count);
        double *const x = values, *const y = values + count, *const square_radii = values + 2 * count, *const strengths = values + 3 * count, *const stiffnesses = values + 4 * count, *const squares = values + 5 * count;
        for (int pass = 0; pass < 2; pass++) {
            for (int i = 0; i < simulation->charge_count; i++) {
                const Charge* charge = &simulation->charges[i];
                if (charge->motion.free_mass == 0.0) continue;
                const double charge_x = periodicDistance(charge->position.x, simulation->is_periodic[0]), charge_y = periodicDistance(charge->position.y, simulation->is_periodic[1]);
                const int square = (int)fmin(fmax(0.5 * (charge_y + 1.0) * side, 0.0), side - 1.0) * side + (int)fmin(fmax(0.5 * (charge_x + 1.0) * side, 0.0), side - 1.0);
                if (pass == 0) {
                    first_charges[square + 2]++;
                    continue;
                }
                const int place = first_charges[square + 1]++;
                x[place] = charge_x, y[place] = charge_y;
                square_radii[place] = charge->radius * charge->radius;
                strengths[place] = charge->charge * charge->charge / charge->motion.free_mass;
            }
            for (int square = 2; square < side * side + 2 && pass == 0; square++) first_charges[square] += first_charges[square - 1];
        }
        const double period_x = simulation->is_periodic[0] ? 2.0 : INFINITY, period_y = simulation->is_periodic[1] ? 2.0 : INFINITY;
        for (int square = 0; square < side * side; square++) for (int neighbor = 0; neighbor < (side == 1 ? 1 : 9); neighbor++) {
            int column = square % side + (side == 1 ? 0 : neighbor % 3 - 1), row = square / side + (side == 1 ? 0 : neighbor / 3 - 1);
            if (simulation->is_periodic[0]) column = (column + side) % side;
            if (simulation->is_periodic[1]) row = (row + side) % side;
            if (column < 0 || column >= side || row < 0 || row >= side || row * side + column > square) continue; // each pair once
            const int first = first_charges[row * side + column], end = first_charges[row * side + column + 1];
            for (int i = first_charges[square]; i < first_charges[square + 1]; i++) {
                const int last = end - 1 < i ? end - 1 : i;
                for (int j = first; j <= last; j++) {
                    const double distance_x = fabs(x[i] - x[j]), distance_y = fabs(y[i] - y[j]), other_x = period_x - distance_x, other_y = period_y - distance_y;
                    const double closest_x = distance_x < other_x ? distance_x : other_x, closest_y = distance_y < other_y ? distance_y : other_y;
                    squares[j] = closest_x * closest_x + closest_y * closest_y;
                }
                for (int j = first; j <= last; j++) {
                    const double square_radius = square_radii[i] + square_radii[j];
                    if (squares[j] > 12.0 * square_radius) continue;
                    const double overlap = exp(-squares[j] / square_radius) / (M_PI * square_radius);
                    stiffnesses[i] += strengths[j] * overlap;
                    if (j < i) stiffnesses[j] += strengths[i] * overlap;
                }
            }
        }
        simulation->max_plasma_stiffness = 0.0;
        for (int i = 0; i < count; i++) simulation->max_plasma_stiffness = fmax(simulation->max_plasma_stiffness, stiffnesses[i]);
        scratch->used = scratch_start;
    }
    // With some margin, it is also what makes it precise
    if (max_interval >= 2.0) max_interval = fmin(max_interval, 0.5 / (sqrt(simulation->max_plasma_stiffness) * time_step));
    simulation->push_interval = max_interval < 1.0 ? 1 : (int)max_interval;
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
    bool has_moving_shapes = start && start->movable_shapes != 0;
    for (int i = 0; i < scene->shape_count; i++) has_moving_shapes = has_moving_shapes || !motionIsStill(&scene->shapes[i].motion);
    if (has_moving_shapes && !MOVING_SHAPES_ENABLED) {
        snprintf(error, error_size, "shapes that move are disabled for now");
        return false;
    }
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
    simulation->uses_avx2 = __builtin_cpu_supports("avx2");
    simulation->damping = scene->damping;
    simulation->has_relativistic_charges = scene->charges_are_relativistic != 0;
    simulation->is_integrated = true;
    simulation->boundary_condition_count = scene->boundary_condition_count;
    memcpy(simulation->boundary_conditions, scene->boundary_conditions, sizeof(scene->boundary_conditions));

    for (int axis = 0; axis < 2; axis++) {
        simulation->is_periodic[axis] = scene->boundary_conditions[scene->edge_conditions[2 * axis]].type == BOUNDARY_PERIODIC;
    }

    // The big arrays are filled by the threads in prepareTask
    simulation->fields.displacement = memoryArenaPushArrayUncleared<Real>(arena, cell_count);
    simulation->fields.velocity = memoryArenaPushArrayUncleared<Real>(arena, cell_count);
    for (Real*& slopes : simulation->slopes) slopes = memoryArenaPushArray<Real>(arena, cell_count);
    for (Real*& slopes : simulation->edge_slopes) slopes = memoryArenaPushArray<Real>(arena, n);
    simulation->max_thread_count = max_thread_count;
    simulation->thread_rows = (Real*)memoryArenaPushUncleared(arena, (size_t)max_thread_count * THREAD_ROWS * threadRowStride(simulation) * sizeof(Real), 64);
    simulation->has_fluid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    simulation->center_is_solid = memoryArenaPushArrayUncleared<uint8_t>(arena, cell_count);
    simulation->mass = memoryArenaPushArrayUncleared<double>(arena, cell_count);
    if (simulation->has_layers) {
        simulation->layer_shift = LAYER_SHIFT * scene->wave_speed;
        simulation->layer_end_factor = simulation->cell_size / scene->wave_speed;
        const size_t flux_count = layerRowOffset(simulation, simulation->rows + 1);
        for (Real*& fluxes : simulation->fields.layer_fluxes) fluxes = memoryArenaPushArray<Real>(arena, flux_count);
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
    if (cells->segment_media[0]) {
        simulation->has_conductors = true;
        simulation->conductors_are_screened = !scene->conductors_start_unscreened;
        if (!findConductors(task)) {
            snprintf(error, error_size, "there is not enough memory for the surface of the conductors");
            scratch->used = scratch_start;
            return false;
        }
        for (int i = 0; i < scene->shape_count; i++) {
            simulation->switch_times[i] = scene->shapes[i].switch_time > 0.0 ? scene->shapes[i].switch_time : INFINITY;
            if (scene->shapes[i].starts_open) simulationSetSwitch(simulation, i, false);
        }
        applySwitches(simulation);
        computeBatteryFactors(simulation, simulation->time, &simulation->battery_factors);
        simulation->shown_battery_factors = simulation->battery_factors;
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
                        if (simulation->has_fluid[cell]) simulation->fields.velocity[cell] += pulse->height * exp(-(dx * dx + dy * dy));
                    }
                }
            }
        }
    }
    {
        // The time step comes from a bound of the eigenvalues, starting with the
        // Gershgorin circle of a regular cell. The leapfrog is stable up to 2. The layers and the walls that absorb need some margin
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
        simulation->time_step = (max_damping > 0.0 || simulation->has_layers || task->is_moving ? 1.8 : 1.94) / max_eigenvalue;
    }

    // Charges
    double plasma_stiffness = 0.0;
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
            // Column centers, column faces, row centers and row faces, see computeChargeMoments
            const size_t first_value = simulation->charge_value_count;
            simulation->charge_value_count += 4 * (2 * (size_t)ceil(CHARGE_REACH * pulse->radius / simulation->cell_size) + 3);
            if (simulation->charge_count == MAX_CHARGES || simulation->charge_value_count > (size_t)CHARGE_VALUES_PER_SIDE * simulation->stride + MAX_CHARGES * CHARGE_EXTRA_VALUES) {
                snprintf(error, error_size, "there are too many charges, or they are too wide");
                scratch->used = scratch_start;
                return false;
            }
            Charge* charge = &simulation->charges[simulation->charge_count++];
            *charge = {position, center, pulse->motion, pulse->radius, pulse->height, i, copy};
            charge->velocity = pulse->motion.velocity;
            if (simulation->has_relativistic_charges && pulse->motion.free_mass > 0.0) {
                const double x = charge->velocity.x / scene->wave_speed, y = charge->velocity.y / scene->wave_speed, factor = 1.0 / sqrt(1.0 - x * x - y * y);
                charge->proper_velocity = {factor * charge->velocity.x, factor * charge->velocity.y};
            }
            charge->presence = charge->static_presence = simulationChargePresence(simulation, placementPoint(&placement, position));
            charge->faded_charge = -1;
            charge->first_value = first_value;
            // They can go through many cells in a step, but not through all their width
            double max_speed = hypot(pulse->motion.velocity.x, pulse->motion.velocity.y) + fabs(placement.angular_velocity) * hypot(position.x - placement.center.x, position.y - placement.center.y);
            if (pulse->motion.free_mass > 0.0) {
                max_speed = simulation->has_relativistic_charges ? scene->wave_speed : fmax(1.5 * max_speed, 2.0 * scene->wave_speed); // later they can be faster
                simulation->free_charge_count++;
                // With its own field it oscillates at the frequency of a plasma. The square of its density has this integral
                plasma_stiffness += pulse->height * pulse->height / (2.0 * M_PI * pulse->radius * pulse->radius * pulse->motion.free_mass);
            }
            if (max_speed > 0.0) simulation->time_step = fmin(simulation->time_step, 0.5 * pulse->radius / max_speed);
        }
    }
    if (simulation->free_charge_count > 0) {
        // At most they add up to the eigenvalues of the waves
        simulation->time_step /= sqrt(1.0 + plasma_stiffness * simulation->time_step * simulation->time_step / (1.8 * 1.8));
        simulation->max_faded_charges = 2 * simulation->charge_count > MIN_FADED_CHARGES ? 2 * simulation->charge_count : MIN_FADED_CHARGES;
        simulation->faded_charges = memoryArenaPushArray<StillCharge>(arena, simulation->max_faded_charges);
        simulation->charge_method = CHARGES_CONSTANT_VELOCITY;
        choosePushInterval(simulation, simulation->time_step);
        if (scene->collision_core > 0.0 && scene->collision_core < 1.0 && simulation->free_charge_count > 1) startCores(simulation, arena, scene->collision_core);
    }
    int still_charge_count = 0; // all of them, also the ones that don't move
    for (int i = 0; i < scene->pulse_count; i++) still_charge_count += scene->pulses[i].is_charge && scene->pulses[i].height != 0.0 ? repeaterPlaceCount(&scene->pulses[i].repeater) : 0;
    if (still_charge_count > 0) {
        simulation->charge_value_count = (simulation->charge_value_count + 15) & ~(size_t)15;
        simulation->charge_values = (Real*)memoryArenaPushUncleared(arena, simulation->charge_value_count * MOMENT_SLOTS * sizeof(Real), 64);
        simulation->charge_moments = memoryArenaPushArray<ChargeMoment>(arena, (size_t)simulation->charge_count * MOMENT_SLOTS);
        simulation->own_fields = memoryArenaPushArray<OwnField>(arena, simulation->charge_count);
        // In a pass none goes farther than half of its radius in each step, and its columns can touch the domain from three places
        for (int i = 0; i < simulation->charge_count; i++) {
            const double radius = simulation->charges[i].radius / simulation->cell_size, rows_of_pass = 2.0 * ceil(CHARGE_REACH * radius) + 3.0 + 0.5 * MAX_STEPS_PER_PASS * radius + 8.0;
            simulation->max_row_charges += 3 * (size_t)fmin(rows_of_pass, 3.0 * (simulation->rows + 1));
        }
        simulation->row_charges = (RowCharge*)memoryArenaPushUncleared(arena, simulation->max_row_charges * sizeof(RowCharge), 64);
        simulation->upper_sides = (struct UpperSide*)memoryArenaPushUncleared(arena, (size_t)max_thread_count * (simulation->charge_count * 32 + 128), 64);
        simulation->row_first_charge = memoryArenaPushArray<int>(arena, simulation->rows + 3);
        simulation->row_forces = (struct ForceOfRow*)memoryArenaPushUncleared(arena, simulation->charge_value_count / 4 * 3 * sizeof(double), 64);
        prepareChargeWeights(simulation, arena);
        simulation->displacement_is_kept = memoryArenaPushArray<uint8_t>(arena, cell_count);
        memset(simulation->displacement_is_kept, 1, cell_count);
        for (int row = 0; row < n; row++) memset(simulation->displacement_is_kept + simulationCell(simulation, 0, row), 0, n);
        for (int i = 0; i < simulation->irregular_cell_count; i++) {
            if (simulation->irregular_cells[i].wall_coefficient != 0) simulation->displacement_is_kept[simulation->irregular_cells[i].cell] = 1;
        }
        for (Real*& slopes : simulation->static_slopes) slopes = memoryArenaPushArray<Real>(arena, cell_count);
        simulation->static_displacement = memoryArenaPushArray<Real>(arena, cell_count);
        simulation->still_charges = memoryArenaPushArray<StillCharge>(arena, still_charge_count);
        simulation->uncorrected_charges = memoryArenaPushArray<StillCharge>(arena, MAX_UNCORRECTED_CHARGES);
        simulation->is_uniform = simulation->irregular_cell_count == 0 && !simulation->has_conductors;
        for (int edge : scene->edge_conditions) {
            const BoundaryType type = scene->boundary_conditions[edge].type;
            simulation->is_uniform = simulation->is_uniform && (type == BOUNDARY_ABSORBING || type == BOUNDARY_PERIODIC);
        }
        for (int row = 1; row <= n && simulation->is_uniform; row++) {
            for (int i = simulation->row_first_run[row + simulation->first_row]; i < simulation->row_end_run[row + simulation->first_row]; i++) {
                const RegularRun* run = &simulation->regular_runs[i];
                const double flux = simulation->mass[run->first_cell] * (double)run->coefficient / simulation->regular_coefficient;
                simulation->is_uniform = simulation->is_uniform && fabs(flux - 1.0) < 1e-6;
            }
        }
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
                    const double charge = pulse->height * simulationChargePresence(simulation, position);
                    if (charge != 0.0) still_charges[count++] = {position, pulse->radius, charge};
                    if (motionIsStill(&pulse->motion)) simulation->still_charges[simulation->still_charge_count++] = {position, pulse->radius, charge};
                }
            }
            if (!addStaticField(simulation, pool, thread_count, still_charges, count, STATIC_FIELD_ALL)) {
                snprintf(error, error_size, "there is not enough memory for the field of the charges");
                scratch->used = scratch_start;
                return false;
            }
            scratch->used = charges_start;
        }
    }

    // In big grids the time is almost all of reading memory. In each step a pass works in two rows, of the wave and the two slopes, and in the tables
    // of the charges that there are in them, that are others in each step. All of it has to stay in the cache. Measured from 1024 to 8192 cells,
    // with the tables counted twice: otherwise it takes up to 4 times longer
    {
        double step_size = 2.0 * 3.0 * simulation->stride * sizeof(Real);
        for (int i = 0; i < simulation->charge_count; i++) {
            const double count = simulation->charges[i].weights->count;
            step_size += 2.0 * count / simulation->rows * 2.0 * count * sizeof(Real); // the mean of all the rows
        }
        const double max_steps = pool->cache_size > 0 ? 0.875 * (double)pool->cache_size / step_size : MAX_STEPS_PER_PASS;
        simulation->steps_per_pass = (int)fmin(fmax(max_steps, 1.0), MAX_STEPS_PER_PASS);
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
    if (simulation->static_slopes[0]) includeStaticField(simulation);
    simulation->conductors_are_screened = true;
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
    const size_t slope_count = cell_count, edge_count = simulation->cells_per_side;
    if (simulation->static_slopes[0] && !simulation->preparation) {
        updateStaticField(simulation, pool, thread_count, true);
        includeStaticField(simulation);
    }
    const double static_time = simulation->static_time;
    const size_t kept_size = (2 * cell_count + LAYER_VALUES * flux_count + 2 * slope_count + 4 * edge_count) * sizeof(Real) + cell_count, scratch_capacity = scratch->capacity;
    scratch->used = scratch_start;
    if (memoryArenaAvailable(scratch) < kept_size + 64) {
        snprintf(error, error_size, "there is not enough memory to drag a shape");
        return false;
    }
    scratch->capacity = (scratch->capacity - kept_size) & ~(size_t)63;
    Real* const kept_values = (Real*)(scratch->base + scratch->capacity);
    uint8_t* const had_fluid = (uint8_t*)(kept_values + 2 * cell_count + LAYER_VALUES * flux_count + 2 * slope_count + 4 * edge_count);
    Real* const kept_slopes = kept_values + 2 * cell_count + LAYER_VALUES * flux_count;
    memcpy(kept_values, simulation->fields.displacement, cell_count * sizeof(Real));
    memcpy(kept_values + cell_count, simulation->fields.velocity, cell_count * sizeof(Real));
    for (int i = 0; i < LAYER_VALUES && flux_count > 0; i++) memcpy(kept_values + 2 * cell_count + i * flux_count, simulation->fields.layer_fluxes[i], flux_count * sizeof(Real));
    for (int i = 0; i < 2; i++) memcpy(kept_slopes + i * slope_count, simulation->slopes[i], slope_count * sizeof(Real));
    for (int i = 0; i < 4; i++) memcpy(kept_slopes + 2 * slope_count + i * edge_count, simulation->edge_slopes[i], edge_count * sizeof(Real));
    memcpy(had_fluid, simulation->has_fluid, cell_count);

    arena->used = arena_start;
    const bool is_valid = simulationInitialize(simulation, arena, scratch, pool, thread_count, scene, simulation->cells_per_side, simulation->max_thread_count, error, error_size, &start);
    scratch->capacity = scratch_capacity;
    if (!is_valid) return false;
    simulation->time = time;
    simulation->wall_time = start.time;
    for (int i = 0; i < 2; i++) memcpy(simulation->slopes[i], kept_slopes + i * slope_count, slope_count * sizeof(Real));
    for (int i = 0; i < 4; i++) memcpy(simulation->edge_slopes[i], kept_slopes + 2 * slope_count + i * edge_count, edge_count * sizeof(Real));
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
    for (int i = 0; i < LAYER_VALUES && flux_count > 0; i++) memcpy(simulation->fields.layer_fluxes[i], kept_values + 2 * cell_count + i * flux_count, flux_count * sizeof(Real));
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

// Value of a boundary, or its integral from the start
static double boundaryValue(const Simulation* simulation, const BoundaryCondition* condition, double time) {
    const double phase = condition->phase * M_PI / 180.0, frequency = condition->angular_frequency;
    if (!simulation->is_integrated) return condition->offset + condition->amplitude * sin(frequency * time + phase);
    // (cos(phase) - cos(frequency * time + phase)) / frequency, also without frequency
    const double half_turn = 0.5 * frequency * time, ratio = fabs(half_turn) > 1e-9 ? sin(half_turn) / half_turn : 1.0;
    return time * (condition->offset + condition->amplitude * ratio * sin(half_turn + phase));
}

void simulationSourceValues(const Simulation* simulation, double time, double boundary_values[MAX_BOUNDARY_CONDITIONS], Real beam_factors[MAX_PULSES][2]) {
    for (int i = 0; i < simulation->boundary_condition_count; i++) boundary_values[i] = boundaryValue(simulation, &simulation->boundary_conditions[i], time);
    for (int i = 0; i < MAX_PULSES; i++) {
        const double frequency = simulation->beam_frequencies[i];
        if (frequency == 0.0) continue;
        const double phase = frequency * time, last_growing_phase = 2.0 * M_PI * BEAM_START_PERIODS;
        const double growing_phase = fmin(phase, last_growing_phase), growth = growing_phase / last_growing_phase, envelope = growth * growth * (3.0 - 2.0 * growth);
        if (!simulation->is_integrated) {
            beam_factors[i][0] = (Real)(envelope * cos(phase));
            beam_factors[i][1] = (Real)(envelope * sin(phase));
            continue;
        }
        // By parts, with the derivatives of the envelope. Then it only oscillates
        const double c = cos(growing_phase), s = sin(growing_phase);
        const double first = 6.0 * growth * (1.0 - growth) / last_growing_phase, second = 6.0 * (1.0 - 2.0 * growth) / (last_growing_phase * last_growing_phase);
        const double second_at_start = 6.0 / (last_growing_phase * last_growing_phase), third = -2.0 * second_at_start / last_growing_phase;
        beam_factors[i][0] = (Real)((envelope * s + first * c - second * s - third * c + third + sin(phase) - s) / frequency);
        beam_factors[i][1] = (Real)((-envelope * c + first * s + second * c - third * s - second_at_start - cos(phase) + c) / frequency);
    }
}

// Each charge says which rows it touches in some instants, that are the ones in charge_moments from first_slot. Then the rows don't have to look for
// them. In each row they are in their order, the sums are always the same
static void findRowCharges(ThreadPool* pool, int thread_index, int thread_count, Simulation* simulation, int first_slot, int slot_count) {
    if (simulation->charge_count == 0) return;
    const int n = simulation->cells_per_side, row_count = simulation->rows + 1;
    int* const row_first = simulation->row_first_charge;
    const int start_row = 1 + row_count * thread_index / thread_count, end_row = 1 + row_count * (thread_index + 1) / thread_count;
    memset(row_first + (thread_index == 0 ? 0 : start_row + 1), 0, (end_row - start_row + (thread_index == 0 ? 2 : 0)) * sizeof(int));
    // First how many there are, then where they go
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < simulation->charge_count; i++) {
            int low_column = INT32_MAX, high_column = INT32_MIN, low_row = INT32_MAX, high_row = INT32_MIN;
            for (int slot = first_slot; slot < first_slot + slot_count; slot++) {
                const ChargeMoment* moment = &simulation->charge_moments[(size_t)slot * simulation->charge_count + i];
                low_column = moment->first_column < low_column ? moment->first_column : low_column;
                low_row = moment->first_row < low_row ? moment->first_row : low_row;
                high_column = moment->first_column + moment->count - 1 > high_column ? moment->first_column + moment->count - 1 : high_column;
                high_row = moment->first_row + moment->count - 1 > high_row ? moment->first_row + moment->count - 1 : high_row;
            }
            // One that goes through a periodic edge is at both sides of the domain, and not in the rows between them
            int gap_start = INT32_MAX, gap_end = INT32_MAX;
            if (simulation->is_periodic[1] && high_row - low_row >= n) {
                int low_end = INT32_MIN, high_start = INT32_MAX;
                for (int slot = first_slot; slot < first_slot + slot_count; slot++) {
                    const ChargeMoment* moment = &simulation->charge_moments[(size_t)slot * simulation->charge_count + i];
                    if (moment->first_row - low_row < n / 2) low_end = moment->first_row + moment->count > low_end ? moment->first_row + moment->count : low_end;
                    else high_start = moment->first_row < high_start ? moment->first_row : high_start;
                }
                if (low_end < high_start && high_start < INT32_MAX) gap_start = low_end, gap_end = high_start;
            }
            for (int image = 0; image < 9; image++) {
                const int columns_away = image % 3 - 1, rows_away = image / 3 - 1;
                if ((columns_away != 0 && !simulation->is_periodic[0]) || (rows_away != 0 && !simulation->is_periodic[1])) continue;
                if (low_column + columns_away * n > simulation->columns + 1 || high_column + columns_away * n < 0) continue;
                const int first = low_row + rows_away * n, last = high_row + rows_away * n;
                for (int row = first < start_row ? start_row : first; row <= last && row < end_row; row++) {
                    if (row - rows_away * n >= gap_start && row - rows_away * n < gap_end) continue;
                    if (pass == 0) row_first[row + 1]++; // only this thread has it
                    else simulation->row_charges[row_first[row]++] = {(int16_t)i, (int8_t)columns_away, (int8_t)rows_away};
                }
            }
        }
        if (pass == 1) break;
        if (thread_count > 1) threadPoolBarrier(pool);
        if (thread_index == 0) {
            for (int row = 1; row <= row_count + 1; row++) row_first[row] += row_first[row - 1];
            if ((size_t)row_first[row_count + 1] > simulation->max_row_charges) fatalError("the charges go too far in %d steps", slot_count);
        }
        if (thread_count > 1) threadPoolBarrier(pool);
    }
    // Filling them moved each start to the next one
    if (thread_count > 1) threadPoolBarrier(pool);
    for (int row = row_count + 1; row > 0 && thread_index == 0; row--) row_first[row] = row_first[row - 1];
    if (thread_count > 1) threadPoolBarrier(pool);
}

// Adds the currents of the charges in one instant, multiplied by a time, to the left and the lower faces of a row of cells
template <typename T> static inline __attribute__((always_inline)) void addCurrents(const Simulation* simulation, const ChargeMoment* moments, double duration, int row, int first_column, int last_column,
                                                                                    T* __restrict left, T* __restrict bottom) {
    const int n = simulation->cells_per_side;
    for (int i = simulation->row_first_charge ? simulation->row_first_charge[row] : 0; simulation->row_first_charge && i < simulation->row_first_charge[row + 1]; i++) {
        const RowCharge* place = &simulation->row_charges[i];
        const ChargeMoment* charge = &moments[place->charge];
        const int start = charge->first_column + place->columns_away * n, j = row - charge->first_row - place->rows_away * n;
        if (j < 0 || j >= charge->count) continue; // it does in another step
        const int low = first_column > start ? first_column : start, high = last_column < start + charge->count - 1 ? last_column : start + charge->count - 1;
        const Real factor_x = (Real)(duration * charge->push.x) * charge->row_centers[j], factor_y = (Real)(duration * charge->push.y) * charge->row_faces[j];
        const Real *__restrict centers = charge->column_centers, *__restrict faces = charge->column_faces;
        for (int column = low; column <= high; column++) left[column] += (T)(factor_x * faces[column - start]);
        for (int column = low; column <= high; column++) bottom[column] += (T)(factor_y * centers[column - start]);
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
            // Each face is half a cell before its center
            slope = {slope.x + fieldAt(simulation, simulation->slopes[0], {point.x + 0.5, point.y}) / cell_size, slope.y + fieldAt(simulation, simulation->slopes[1], {point.x, point.y + 0.5}) / cell_size};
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
                    const double sign = side % 2 ? 0.5 : -0.5, other_volume = cells->volume[neighbor], face_slope = (double)simulation->slopes[side / 2][side == 1 ? own + 1 : side == 3 ? own + simulation->stride : own];
                    const double difference = ((double)(u[other] - u[own]) + (side % 2 ? face_slope : -face_slope)) / cell_size;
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
[[maybe_unused]] static void moveShapes(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step) {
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
            uncovered->face_slopes[i] = (i % 2 ? 1.0 : -1.0) * simulation->slopes[i / 2][grid_cell + (i == 1 ? 1 : i == 3 ? simulation->stride : 0)];
            sum -= fluxes.neighbors[i] + fluxes.corners[i];
            if (uncovered->fluxes[i] == 0.0) continue;
            if (simulation->has_fluid[neighbors[i]] == just_uncovered) continue;
            sum += uncovered->fluxes[i];
            uncovered->displacement += uncovered->fluxes[i] * (u[neighbors[i]] + uncovered->face_slopes[i]);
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
                u_sum += flux * (u[uncovered->neighbors[j]] + uncovered->face_slopes[j]);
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

// The main loop is a leapfrog. In each step the wave goes from one instant to the next one with the slopes of the middle, and then
// the slopes go from there to the middle of the next step with the new wave:
//
//     v += time_step * (div(stiffness * slope) / density + sources)      slope += time_step * (grad(v) + p)
//
// Each one is written over its previous values, that nothing needs again. What is proportional to v has the average
// of both instants.
//
// Reading the memory of big grids is much slower than computing, so a pass over the grid does several steps. The rows of
// each step go two behind the ones of the previous step, that are still in the cache. The threads can't do that across the limits
// of their bands. First each one leaves there the rows that need some of its neighbors, two more in each step, and when
// it and the thread before have finished they do what is left around the first row of their band. Each thread only waits for the ones of the bands
// at both sides, also in the next passes, and if one is late sometimes the others don't notice:
//
//     step 3   | . . . . . . A A A . . . . . . |
//     step 2   | . . . . A A A A A A A . . . . |
//     step 1   | . . A A A A A A A A A A A . . |
//     step 0   | A A A A A A A A A A A A A A A |

static const int MIN_BAND_ROWS = 8; // for one step in each pass, and 4 more for each of the others

// How many passes a thread has done in its band, and around its first row. In their own cache lines because others wait reading them
struct alignas(64) PassProgress {
    int band_count, edge_count;
};

static void waitForPasses(const int* count, int pass_count) {
    // Like threadPoolBarrier
    for (int spin_count = 0; __atomic_load_n(count, __ATOMIC_ACQUIRE) < pass_count; spin_count++) {
        if (spin_count < 4000) __builtin_ia32_pause();
        else sched_yield();
    }
}

struct LeapfrogTask {
    Simulation* simulation;
    double time_step;
    bool computes_forces; // in this pass, see computeForcesOfRow
    int last_slot; // of charge_moments, with the last step of the previous pass. -1 if there isn't any
    int max_step_count;
    double max_seconds;
    int steps_per_pass;
    int band_starts[MAX_THREADS + 1]; // first row of the band of each thread
    int step_count;                   // result
    // Of each step of a pass, in its middle
    double boundary_values[MAX_STEPS_PER_PASS][MAX_BOUNDARY_CONDITIONS];
    Real beam_factors[MAX_STEPS_PER_PASS][MAX_PULSES][2];
    BatteryFactors battery_factors[MAX_STEPS_PER_PASS][3]; // at the start of the step of the wave, in its middle and at its end. The last one is the middle of the step of the slopes, and the first one of the previous one
    // Written by thread 0 before a barrier and read by all after it. In advanceChargesTask, after even and odd steps: thread 0 may already be in the next one
    bool is_finished[2];
    int next_barrier_pass;           // of leapfrogTask, where all of them wait and thread 0 decides if they go on
    PassProgress progress[MAX_THREADS];
    // Of shiftSlopesTask
    Real shift;
    int next_row; // also the next charge, see advanceChargesTask
    int next_pushed_charge;
    double charges_time; // before the step
    bool has_charges[MAX_CELLS_PER_SIDE + 2 * LAYER_CELLS + 1]; // rows with some that the fields push
};

// time is the one of the wave before the step
static void computeStepBatteryFactors(LeapfrogTask* task, int step, double time) {
    // The cells without a battery read the first one
    for (int i = 0; i < 3; i++) task->battery_factors[step][i].values[0] = 1;
    for (int i = 0; i < 3 && task->simulation->has_conductors; i++) computeBatteryFactors(task->simulation, time + 0.5 * i * task->time_step, &task->battery_factors[step][i]);
}

// ---- Charges that the fields push ----

Vector2 simulationChargePosition(const Simulation* simulation, const Charge* charge, double time, Vector2* velocity) {
    if (charge->motion.free_mass > 0.0) {
        const double duration = time - (simulation->time + simulation->slope_lead);
        *velocity = charge->velocity;
        return {charge->position.x + duration * charge->velocity.x, charge->position.y + duration * charge->velocity.y};
    }
    const Placement placement = motionPlacement(&charge->motion, charge->center, time);
    *velocity = placementVelocity(&placement, charge->position);
    return placementPoint(&placement, charge->position);
}

Vector2 simulationProperVelocity(const Simulation* simulation, const Charge* charge) {
    const Vector2 start = simulation->has_relativistic_charges ? charge->proper_velocity : charge->velocity;
    if (!simulation->has_pushed) return start;
    // The last push left it half of an interval after the slopes of then. Right before a push it is a whole interval since it
    const double time_step = 2.0 * simulation->velocity_age / simulation->previous_push_interval;
    const int steps = simulation->steps_since_push == 0 ? simulation->previous_push_interval : simulation->steps_since_push;
    const double duration = steps * time_step - simulation->slope_lead - simulation->velocity_age, factor = duration / charge->motion.free_mass;
    const double turn = charge->magnetic_field / (sqrt(simulation->regular_coefficient) * simulation->cell_size);
    const double core_factor = simulation->cores ? (simulation->cores->velocity_age - simulation->slope_lead) / charge->motion.free_mass : 0.0;
    return {start.x + factor * (charge->force.x + turn * charge->velocity.y) + core_factor * charge->core_force.x, start.y + factor * (charge->force.y - turn * charge->velocity.x) + core_factor * charge->core_force.y};
}

bool simulationFreeCharge(const Simulation* simulation, int pulse, int copy, Vector2* position, Vector2* velocity) {
    // They are in the order of the scene
    int first = 0, end = simulation->charge_count;
    while (first < end) {
        const int middle = (first + end) / 2;
        const Charge* charge = &simulation->charges[middle];
        if (charge->pulse < pulse || (charge->pulse == pulse && charge->copy < copy)) first = middle + 1;
        else end = middle;
    }
    const Charge* charge = &simulation->charges[first];
    if (first == simulation->charge_count || charge->pulse != pulse || charge->copy != copy || charge->motion.free_mass == 0.0) return false;
    *position = simulationChargePosition(simulation, charge, simulation->time, velocity);
    return true;
}

// The weights of a charge in the cells around it only depend on its place inside of a cell: from the closest place of ChargeWeights and three derivatives,
// that for all of them are at the same distance. The error is under 1e-10
static inline __attribute__((always_inline)) void moveWeightsOfCells(const Real* __restrict weights, int stride, int count, Real distance, Real* __restrict values) {
    for (int i = 0; i < count; i++) values[i] = weights[i] + distance * (weights[stride + i] + distance * (weights[2 * stride + i] + distance * weights[3 * stride + i]));
}

__attribute__((target("avx2"))) static void moveWeightsAvx2(const Real* weights, int stride, int count, Real distance, Real* values) {
    moveWeightsOfCells(weights, stride, count, distance, values);
}

// The density of a charge is the product of a function of the column and another one of the row
static void computeChargeMoment(const Simulation* simulation, int index, Vector2 position, Vector2 velocity, int slot) {
    const Charge* charge = &simulation->charges[index];
    Real* const values = simulation->charge_values + (size_t)slot * simulation->charge_value_count + charge->first_value;
    const int n = simulation->cells_per_side;
    // Where a cell has its center in its index
    double column = (position.x + 1.0) / simulation->cell_size + 0.5, row = (position.y + 1.0) / simulation->cell_size + 0.5;
    if (simulation->is_periodic[0]) column -= n * floor((column - 0.5) / n);
    if (simulation->is_periodic[1]) row -= n * floor((row - 0.5) / n);
    // Also far away they fit in an int
    column = fmin(fmax(column, -1e8), 1e8) + simulation->first_column;
    row = fmin(fmax(row, -1e8), 1e8) + simulation->first_row;
    const double radius = charge->radius / simulation->cell_size;
    const int reach = (int)ceil(CHARGE_REACH * radius);
    ChargeMoment* result = &simulation->charge_moments[(size_t)slot * simulation->charge_count + index];
    result->first_column = (int)floor(column) - reach;
    result->first_row = (int)floor(row) - reach;
    result->count = 2 * reach + 3;
    result->strength = simulationChargePresence(simulation, position) * charge->charge / (M_PI * charge->radius * charge->radius);
    const double factor = result->strength / sqrt(simulation->regular_coefficient);
    result->push = {(Real)(factor * velocity.y), (Real)(-factor * velocity.x)};
    Real* const tables[4] = {values, values + result->count, values + 2 * result->count, values + 3 * result->count};
    const ChargeWeights* weights = charge->weights;
    for (int axis = 0; axis < 2; axis++) {
        const double place = axis == 0 ? column - floor(column) : row - floor(row);
        const int i = (int)(place * weights->place_count + 0.5);
        const Real distance = (Real)(((double)i / weights->place_count - place) / radius);
        const Real* const values_there = weights->values + (size_t)i * 8 * weights->stride;
        for (int part = 0; part < 2; part++) {
            const Real* const start = values_there + part * 4 * weights->stride;
            if (simulation->uses_avx2) moveWeightsAvx2(start, weights->stride, result->count, distance, tables[2 * axis + part]);
            else moveWeightsOfCells(start, weights->stride, result->count, distance, tables[2 * axis + part]);
        }
    }
    result->column_centers = tables[0];
    result->column_faces = tables[1];
    result->row_centers = tables[2];
    result->row_faces = tables[3];
}

static void computeOwnFields(const Simulation* simulation) {
    static const double NODES[2] = {0.3399810435848563, 0.8611363115940526}, WEIGHTS[2] = {0.6521451548625461, 0.3478548451374538};
    const int n = simulation->cells_per_side;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        const ChargeMoment* moment = &simulation->charge_moments[(size_t)WORK_MOMENTS * simulation->charge_count + i];
        OwnField* own = &simulation->own_fields[i];
        Vector2 velocity;
        const Vector2 position = simulationChargePosition(simulation, charge, simulation->time, &velocity);
        const double speed = hypot(velocity.x, velocity.y), radius = charge->radius / simulation->cell_size;
        own->factor = 0.0;
        if (speed == 0.0 || moment->strength == 0.0) continue;
        // As in computeChargeMoment, that has the same whole part
        const double column = (position.x + 1.0) / simulation->cell_size + 0.5, row = (position.y + 1.0) / simulation->cell_size + 0.5;
        const int center_column = moment->first_column + (moment->count - 3) / 2, center_row = moment->first_row + (moment->count - 3) / 2;
        own->column = center_column + (column - floor(column));
        own->row = center_row + (row - floor(row));
        // The medium around its center. In a conductor what its currents add is not its own field
        double coefficient = simulation->regular_coefficient, stiffness = 1.0;
        {
            const int cell_column = (int)floor(own->column + 0.5), cell_row = (int)floor(own->row + 0.5);
            const int domain_column = cell_column - simulation->first_column, domain_row = cell_row - simulation->first_row;
            if (domain_column >= 1 && domain_column <= n && domain_row >= 1 && domain_row <= n) {
                const int cell = cell_row * simulation->stride + cell_column;
                double flux = 0.0;
                for (int j = simulation->row_first_run[cell_row]; j < simulation->row_end_run[cell_row]; j++) {
                    const RegularRun* run = &simulation->regular_runs[j];
                    if (cell >= run->first_cell && cell < run->first_cell + run->cell_count) flux = run->coefficient;
                }
                for (int j = simulation->row_first_irregular[cell_row]; j < simulation->row_end_irregular[cell_row]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    for (int k = 0; k < 4 && irregular->cell == cell; k++) flux = fmax(flux, irregular->neighbor_coefficients[k]);
                }
                if (flux > 0.0) coefficient = flux, stiffness = simulation->mass[cell] * flux / simulation->regular_coefficient;
            }
        }
        const double square_ratio = speed * speed / (coefficient * simulation->cell_size * simulation->cell_size);
        if (square_ratio >= 1.0) continue;
        const double ratio = 1.0 / sqrt(1.0 - square_ratio);
        own->direction = {velocity.x / speed, velocity.y / speed};
        // Its charge is the density in the center multiplied by pi r^2
        own->factor = moment->strength * stiffness * simulation->cell_size * speed / (ratio + 1.0);
        const double x = own->direction.x, y = own->direction.y;
        for (int j = 0; j < OWN_FIELD_NODES; j++) {
            const double place = 0.5 + (j % 2 ? 0.5 : -0.5) * NODES[j / 2], w = 1.0 + (ratio - 1.0) * place, along = (1.0 - place) * (ratio + w) / ((ratio + 1.0) * radius * radius), across = along / (w * w);
            own->squares[j][0] = along * x * x + across * y * y;
            own->squares[j][1] = (along - across) * x * y;
            own->squares[j][2] = along * y * y + across * x * x;
            own->weights[j] = 0.5 * WEIGHTS[j / 2];
            own->ratio_changes[j] = exp(-2.0 * own->squares[j][0]);
        }
    }
}

static void computeChargeMoments(const Simulation* simulation, double time, int slot) {
    for (int i = 0; i < simulation->charge_count; i++) {
        Vector2 velocity;
        const Vector2 position = simulationChargePosition(simulation, &simulation->charges[i], time, &velocity);
        computeChargeMoment(simulation, i, position, velocity, slot);
    }
}

// The sum of weights * (values + others) in some columns. The compiler doesn't find by itself how to do it with vectors. The order of
// the additions is always the same, with any size of them in the processor
typedef Real RealVector __attribute__((vector_size(32), aligned(sizeof(Real)), may_alias));
template <bool HAS_OTHERS> static inline __attribute__((always_inline)) double sumOfProducts(const Real* weights, const Real* values, const Real* others, int first, int last) {
    const int LANES = sizeof(RealVector) / sizeof(Real);
    #define PRODUCTS(i) (*(const RealVector*)(weights + (i)) * (HAS_OTHERS ? *(const RealVector*)(values + (i)) + *(const RealVector*)(others + (i)) : *(const RealVector*)(values + (i))))
    RealVector sums[2] = {};
    int i = first;
    for (; i + 2 * LANES - 1 <= last; i += 2 * LANES) sums[0] += PRODUCTS(i), sums[1] += PRODUCTS(i + LANES);
    if (i + LANES - 1 <= last) sums[0] += PRODUCTS(i), i += LANES;
    #undef PRODUCTS
    Real rest = 0;
    for (; i <= last; i++) rest += weights[i] * (HAS_OTHERS ? values[i] + others[i] : values[i]);
    sums[0] += sums[1];
    double sum = (double)rest;
    for (int lane = 0; lane < LANES; lane++) sum += (double)sums[0][lane];
    return sum;
}

// The force of the electric field on a charge is minus the change of the energy of the waves when it moves, divided by the distance. So each face
// counts as much as the current of the charge changes its slope, and the energy that the charge gets is the one that the waves lose, also in
// cut cells and in lenses. Both forces are averages in all its width, and it also feels its own field: that is what it loses when it radiates
// What the cells of a row had in their upper side, that is the lower one of the next row
struct UpperSide {
    int row, start, first, last;
    double part;
};
static_assert(sizeof(UpperSide) <= 32);

template <bool HAS_STATIC_SLOPES> static inline __attribute__((always_inline)) void addElectricForceOfRow(const Simulation* simulation, const ChargeMoment* charge, int row, int j, int columns_away, UpperSide* top, double* force_x, double* force_y) {
    const int rows = simulation->rows, columns = simulation->columns, last_index = charge->count - 2;
    if (j < 0 || j > last_index) return;
    const size_t stride = simulation->stride;
    const Real *column_centers = charge->column_centers, *column_faces = charge->column_faces;
    const int start = charge->first_column + columns_away * simulation->cells_per_side;
    const int first_column = start > 1 ? start : 1, last_column = start + last_index < columns ? start + last_index : columns;
    if (first_column > last_column) return;
    double sum_x = 0.0, sum_y = 0.0;
    const size_t row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride, above = simulation->is_periodic[1] && row == rows ? stride : row_start + stride;
    const Real *left = simulation->slopes[0] + row_start, *bottom = simulation->slopes[1] + row_start, *above_row = simulation->slopes[1] + above;
    const Real *static_left = simulation->static_slopes[0] + row_start, *static_bottom = simulation->static_slopes[1] + row_start, *static_top = simulation->static_slopes[1] + above;
    const Real row_center = charge->row_centers[j], row_face = charge->row_faces[j], next_row_face = charge->row_faces[j + 1];
    for (int j_run = simulation->row_first_run[row]; j_run < simulation->row_end_run[row]; j_run++) {
        const RegularRun* run = &simulation->regular_runs[j_run];
        const int run_first = (int)(run->first_cell - row_start), run_last = run_first + run->cell_count - 1;
        const int first = run_first > first_column ? run_first : first_column, last = run_last < last_column ? run_last : last_column;
        if (first > last) continue;
        // Each side between two cells of the run counts for both of them
        const Real *centers = column_centers - start, *faces = column_faces - start;
        const double bottom_part = top->row == row - 1 && top->start == start && top->first == first && top->last == last ? top->part : sumOfProducts<HAS_STATIC_SLOPES>(centers, bottom, static_bottom, first, last);
        const double left_part = sumOfProducts<HAS_STATIC_SLOPES>(faces, left, static_left, first, last);
        const double top_part = sumOfProducts<HAS_STATIC_SLOPES>(centers, above_row, static_top, first, last);
        *top = {row, start, first, last, top_part};
        const double part_x = (double)row_face * bottom_part + (double)next_row_face * top_part;
        const Real first_left = HAS_STATIC_SLOPES ? left[first] + static_left[first] : left[first], last_left = HAS_STATIC_SLOPES ? left[last + 1] + static_left[last + 1] : left[last + 1];
        const double part_y = 2.0 * left_part - (double)(faces[first] * first_left) + (double)(faces[last + 1] * last_left);
        const double flux = simulation->mass[run->first_cell] * (double)run->coefficient;
        sum_x += flux * part_x;
        sum_y += flux * (double)row_center * part_y;
    }
    for (int j_cell = simulation->row_first_irregular[row]; j_cell < simulation->row_end_irregular[row]; j_cell++) {
        const IrregularCell* irregular = &simulation->irregular_cells[j_cell];
        const int i = (int)(irregular->cell - row_start), k = i - start;
        if (i < first_column || i > last_column) continue;
        const Real *fluxes = irregular->neighbor_coefficients, *corners = irregular->corner_coefficients;
        const double mass = simulation->mass[irregular->cell];
        double cell_x = 0.0, cell_y = 0.0;
        cell_x += (double)fluxes[EDGE_BOTTOM] * (double)(bottom[i] + static_bottom[i]) * (double)(row_face * column_centers[k]);
        cell_x += (double)fluxes[EDGE_TOP] * (double)(above_row[i] + static_top[i]) * (double)(next_row_face * column_centers[k]);
        cell_y += (double)fluxes[EDGE_LEFT] * (double)(left[i] + static_left[i]) * (double)(row_center * column_faces[k]);
        cell_y += (double)fluxes[EDGE_RIGHT] * (double)(left[i + 1] + static_left[i + 1]) * (double)(row_center * column_faces[k + 1]);
        if (corners[0] != 0 || corners[1] != 0 || corners[2] != 0 || corners[3] != 0) {
            // Around the cell: the slopes, and what a current along each axis adds to them
            double lefts[3][3], bottoms[2][3], left_weights[3][3], bottom_weights[2][3];
            const size_t near_rows[3] = {below, row_start, above};
            const double zeros[3] = {};
            for (int y = 0; y < 3; y++) {
                for (int x = 0; x < 3; x++) {
                    const size_t cell = near_rows[y] + i + x - 1;
                    const int column_index = k + x - 1, row_index = j + y - 1;
                    const bool is_inside = column_index >= 0 && column_index <= last_index + 1 && row_index >= 0 && row_index <= last_index + 1;
                    lefts[y][x] = (double)simulation->slopes[0][cell] + (double)simulation->static_slopes[0][cell];
                    left_weights[y][x] = is_inside ? (double)charge->row_centers[row_index] * (double)column_faces[column_index] : 0.0;
                    if (y == 0) continue;
                    bottoms[y - 1][x] = (double)simulation->slopes[1][cell] + (double)simulation->static_slopes[1][cell];
                    bottom_weights[y - 1][x] = is_inside ? (double)charge->row_faces[row_index] * (double)column_centers[column_index] : 0.0;
                }
            }
            double slopes[4], weights_x[4], weights_y[4];
            cornerSlopes(slopes, lefts[0], lefts[1], lefts[2], bottoms[0], bottoms[1], 1);
            cornerSlopes(weights_x, zeros, zeros, zeros, bottom_weights[0], bottom_weights[1], 1);
            cornerSlopes(weights_y, left_weights[0], left_weights[1], left_weights[2], zeros, zeros, 1);
            for (int corner = 0; corner < 4; corner++) {
                cell_x += (double)corners[corner] * slopes[corner] * weights_x[corner];
                cell_y += (double)corners[corner] * slopes[corner] * weights_y[corner];
            }
        }
        sum_x += mass * cell_x;
        sum_y += mass * cell_y;
    }
    for (int i = simulation->has_conductors ? simulation->row_first_square[row] : 0; simulation->has_conductors && i < simulation->row_first_square[row + 1]; i++) {
        // What a current along each axis adds to its sides, by the energy that it gives
        const int k = simulation->squares[i].column - start;
        if (k < 0 || k > last_index) continue;
        const SquareForces* forces = &simulation->square_forces[i];
        const double bottom = j > 0 ? (double)charge->row_centers[j - 1] * (double)column_faces[k] : 0.0, top = (double)row_center * (double)column_faces[k];
        const double left = k > 0 ? (double)row_face * (double)column_centers[k - 1] : 0.0, right = (double)row_face * (double)column_centers[k];
        double weights_x[4], weights_y[4];
        squareCorners(0.0, 0.0, left, right, weights_x);
        squareCorners(bottom, top, 0.0, 0.0, weights_y);
        for (int corner = 0; corner < 4; corner++) {
            double push = 0.0;
            for (int l = 0; l < 3; l++) push += (double)forces->values[corner][l] * ((double)simulation->square_states[i][l] + (double)simulation->static_square_states[i][l]);
            push *= 2.0 * simulation->mass[forces->corners[corner]];
            sum_x += push * weights_x[corner];
            sum_y += push * weights_y[corner];
        }
    }
    const double factor = 0.5 * charge->strength * simulation->cell_size * simulation->cell_size / sqrt(simulation->regular_coefficient);
    *force_x += factor * sum_x;
    *force_y -= factor * sum_y;
}

// The average of the wave in the charge, multiplied by it
static inline __attribute__((always_inline)) void addMagneticFieldOfRow(const Simulation* simulation, const ChargeMoment* charge, int row, int j, int columns_away, double* magnetic_field) {
    if (j < 0 || j >= charge->count) return;
    const int start = charge->first_column + columns_away * simulation->cells_per_side;
    const int first = start > 1 ? start : 1, last = start + charge->count - 1 < simulation->columns ? start + charge->count - 1 : simulation->columns;
    const double sum = sumOfProducts<false>(charge->column_centers - start, simulation->fields.velocity + (size_t)row * simulation->stride, nullptr, first, last);
    *magnetic_field += sum * (double)charge->row_centers[j] * charge->strength * simulation->cell_size * simulation->cell_size;
}

// What a row of cells does to a charge. The rows are added always in the same order, also if they are calculated in another one
struct ForceOfRow {
    double x, y, magnetic_field;
};

static inline int rowOfCharge(const Simulation* simulation, const ChargeMoment* charge, int j) {
    const int row = charge->first_row + j;
    return !simulation->is_periodic[1] ? row : row < 1 ? row + simulation->rows : row > simulation->rows ? row - simulation->rows : row;
}

template <bool HAS_STATIC_SLOPES> static inline __attribute__((always_inline)) Vector2 electricForceOfCells(const Simulation* simulation, const ChargeMoment* charge) {
    Vector2 force = {};
    UpperSide tops[3] = {};
    for (int j = 0; j < charge->count; j++) {
        const int row = rowOfCharge(simulation, charge, j);
        if (row < 1 || row > simulation->rows) continue;
        double x = 0.0, y = 0.0;
        for (int away = -1; away <= 1; away++) if (away == 0 || simulation->is_periodic[0]) addElectricForceOfRow<HAS_STATIC_SLOPES>(simulation, charge, row, j, away, &tops[away + 1], &x, &y);
        force = {force.x + x, force.y + y};
    }
    return force;
}

static inline __attribute__((always_inline)) double magneticFieldOfCells(const Simulation* simulation, const ChargeMoment* charge) {
    double magnetic_field = 0.0;
    for (int j = 0; j < charge->count; j++) {
        const int row = rowOfCharge(simulation, charge, j);
        if (row < 1 || row > simulation->rows) continue;
        double part = 0.0;
        for (int away = -1; away <= 1; away++) if (away == 0 || simulation->is_periodic[0]) addMagneticFieldOfRow(simulation, charge, row, j, away, &part);
        magnetic_field += part;
    }
    return magnetic_field;
}

template <bool HAS_STATIC_SLOPES> static Vector2 electricForceSse2(const Simulation* simulation, const ChargeMoment* charge) {
    return electricForceOfCells<HAS_STATIC_SLOPES>(simulation, charge);
}

template <bool HAS_STATIC_SLOPES> __attribute__((target("avx2"))) static Vector2 electricForceAvx2(const Simulation* simulation, const ChargeMoment* charge) {
    return electricForceOfCells<HAS_STATIC_SLOPES>(simulation, charge);
}

static Vector2 electricForce(const Simulation* simulation, const ChargeMoment* charge) {
    if (simulation->has_static_slopes) return simulation->uses_avx2 ? electricForceAvx2<true>(simulation, charge) : electricForceSse2<true>(simulation, charge);
    return simulation->uses_avx2 ? electricForceAvx2<false>(simulation, charge) : electricForceSse2<false>(simulation, charge);
}

__attribute__((target("avx2"))) static double magneticFieldAvx2(const Simulation* simulation, const ChargeMoment* charge) {
    return magneticFieldOfCells(simulation, charge);
}

static double magneticFieldOnCharge(const Simulation* simulation, const ChargeMoment* charge) {
    return simulation->uses_avx2 ? magneticFieldAvx2(simulation, charge) : magneticFieldOfCells(simulation, charge);
}

// The same for all the charges that touch a row, when the last step before a push has just left it and its neighbors. It is still in the cache, then
// the grid is not read again to push them. The slots are the ones of the wave and of the slopes. A row is only of one thread
template <bool HAS_STATIC_SLOPES> static inline __attribute__((always_inline)) void computeForcesOfRowCells(const Simulation* simulation, int wave_slot, int slope_slot, int row, UpperSide* tops) {
    const int n = simulation->cells_per_side;
    for (int i = simulation->row_first_charge[row]; i < simulation->row_first_charge[row + 1]; i++) {
        const RowCharge* place = &simulation->row_charges[i];
        const Charge* charge = &simulation->charges[place->charge];
        if (charge->motion.free_mass == 0.0) continue;
        ForceOfRow* const forces = simulation->row_forces + charge->first_value / 4;
        const ChargeMoment* slope_moment = &simulation->charge_moments[(size_t)slope_slot * simulation->charge_count + place->charge];
        const ChargeMoment* wave_moment = &simulation->charge_moments[(size_t)wave_slot * simulation->charge_count + place->charge];
        const int slope_j = row - slope_moment->first_row - place->rows_away * n, wave_j = row - wave_moment->first_row - place->rows_away * n;
        if (slope_j >= 0 && slope_j < slope_moment->count) addElectricForceOfRow<HAS_STATIC_SLOPES>(simulation, slope_moment, row, slope_j, place->columns_away, &tops[place->charge], &forces[slope_j].x, &forces[slope_j].y);
        if (wave_j >= 0 && wave_j < wave_moment->count) addMagneticFieldOfRow(simulation, wave_moment, row, wave_j, place->columns_away, &forces[wave_j].magnetic_field);
    }
}

template <bool HAS_STATIC_SLOPES> __attribute__((target("avx2"))) static void computeForcesOfRowAvx2(const Simulation* simulation, int wave_slot, int slope_slot, int row, UpperSide* tops) {
    computeForcesOfRowCells<HAS_STATIC_SLOPES>(simulation, wave_slot, slope_slot, row, tops);
}

static void computeForcesOfRow(const Simulation* simulation, int wave_slot, int slope_slot, int row, UpperSide* tops) {
    if (simulation->uses_avx2) simulation->has_static_slopes ? computeForcesOfRowAvx2<true>(simulation, wave_slot, slope_slot, row, tops) : computeForcesOfRowAvx2<false>(simulation, wave_slot, slope_slot, row, tops);
    else simulation->has_static_slopes ? computeForcesOfRowCells<true>(simulation, wave_slot, slope_slot, row, tops) : computeForcesOfRowCells<false>(simulation, wave_slot, slope_slot, row, tops);
}

// The equations keep what a charge loses at an absorbing edge there, see updateStaticField. If the fields push something it has to be
// taken away soon, and always at the same steps. This writes down what has changed since the last time
static void writeFadedCharges(Simulation* simulation) {
    for (int i = 0; i < simulation->charge_count && simulation->has_layers; i++) {
        Charge* charge = &simulation->charges[i];
        Vector2 velocity;
        const Vector2 position = simulationChargePosition(simulation, charge, simulation->time + simulation->slope_lead, &velocity);
        const double presence = simulationChargePresence(simulation, position), change = (presence - charge->presence) * charge->charge;
        if (change == 0.0) continue;
        charge->presence = presence;
        if (charge->faded_charge < 0 || hypot(position.x - charge->fade_start.x, position.y - charge->fade_start.y) > 0.5 * charge->radius) {
            // With all of them full the last one gets the rest
            if (simulation->faded_charge_count < simulation->max_faded_charges) simulation->faded_charges[simulation->faded_charge_count++] = {position, charge->radius, 0.0};
            charge->faded_charge = simulation->faded_charge_count - 1;
            charge->fade_start = position;
        }
        StillCharge* faded = &simulation->faded_charges[charge->faded_charge];
        faded->charge += change;
        // Where the most of it was
        const double weight = faded->charge != 0.0 ? fmin(fabs(change / faded->charge), 1.0) : 1.0;
        faded->position.x += weight * (position.x - faded->position.x);
        faded->position.y += weight * (position.y - faded->position.y);
    }
}

// Each time takes as long as many steps
static bool fadedChargesAreDue(const Simulation* simulation) {
    if (simulation->faded_charge_count == 0) return false;
    if (simulation->faded_charge_count > simulation->max_faded_charges / 2) return true;
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        const double change = fabs(charge->presence - charge->static_presence);
        if (change > MAX_FADED_PART || (change > 1e-4 && (charge->presence == 0.0 || charge->presence == 1.0))) return true;
    }
    return false;
}

static void takeFadedChargesAway(Simulation* simulation, ThreadPool* pool, int thread_count) {
    addStaticField(simulation, pool, thread_count, simulation->faded_charges, simulation->faded_charge_count, simulation->is_uniform ? STATIC_FIELD_EMPTY_SPACE : STATIC_FIELD_ALL);
    simulation->has_row_forces = false;
    simulation->faded_charge_count = 0;
    for (int i = 0; i < simulation->charge_count; i++) {
        simulation->charges[i].static_presence = simulation->charges[i].presence;
        simulation->charges[i].faded_charge = -1;
    }
}

// From the momentum, if it is relativistic. More than the highest speed would skip cells, the time step leaves some margin over the first one
static void setChargeVelocity(Charge* charge, double wave_speed, bool is_relativistic, double max_speed) {
    Vector2 velocity = charge->velocity;
    if (is_relativistic) {
        const Vector2 proper = charge->proper_velocity;
        const double factor = sqrt(1.0 + (proper.x * proper.x + proper.y * proper.y) / (wave_speed * wave_speed));
        velocity = {proper.x / factor, proper.y / factor};
    }
    const double speed = hypot(velocity.x, velocity.y), allowed_speed = fmin(MAX_CHARGE_SPEED * wave_speed, max_speed);
    if (speed > allowed_speed) velocity = {velocity.x * allowed_speed / speed, velocity.y * allowed_speed / speed};
    charge->velocity = velocity;
}

// Boris push: half of the electric force, all the rotation of the magnetic one, and the other half. The rotation doesn't change the speed
// With relativity it is the same with the momentum, and it turns slower. The Gaussian doesn't contract: for the waves it is a charge like any other, and
// the energy stays the same
static void pushCharge(Charge* charge, double time_step, double wave_speed, bool is_relativistic, double max_speed = INFINITY) {
    const Vector2 start = is_relativistic ? charge->proper_velocity : charge->velocity;
    const double half_step = 0.5 * time_step / charge->motion.free_mass;
    Vector2 velocity = {start.x + half_step * charge->force.x, start.y + half_step * charge->force.y};
    const double middle_factor = is_relativistic ? sqrt(1.0 + (velocity.x * velocity.x + velocity.y * velocity.y) / (wave_speed * wave_speed)) : 1.0;
    const double turn = half_step * charge->magnetic_field / wave_speed / middle_factor, sine = 2.0 * turn / (1.0 + turn * turn);
    const Vector2 middle = {velocity.x + turn * velocity.y, velocity.y - turn * velocity.x};
    velocity = {velocity.x + sine * middle.y + half_step * charge->force.x, velocity.y - sine * middle.x + half_step * charge->force.y};
    if (is_relativistic) charge->proper_velocity = velocity;
    charge->velocity = velocity;
    setChargeVelocity(charge, wave_speed, is_relativistic, max_speed < INFINITY ? max_speed : 0.5 * charge->radius / time_step);
    velocity = charge->velocity;
    charge->position = {charge->position.x + time_step * velocity.x, charge->position.y + time_step * velocity.y};
}

// A step of some cells of a layer, all of them in the same row and the same part of it. Each cell has what is added to its lower face and
// to its upper one, and then no row needs the ones of others. What is added has the times of the wave
static inline __attribute__((always_inline)) void leapfrogLayerCells(const LeapfrogTask* task, Real* thread_rows, int step, int row, int first_column, int last_column) {
    if (first_column > last_column) return;
    const Simulation* simulation = task->simulation;
    const int rows = simulation->rows, n = simulation->cells_per_side, count = last_column - first_column + 1;
    const size_t stride = simulation->stride, row_start = row * stride + first_column;
    const size_t above = simulation->is_periodic[1] && row == rows ? stride + first_column : row_start + stride;
    const bool is_in_domain = row > simulation->first_row && row <= simulation->first_row + n, is_left = first_column <= simulation->first_column;
    const AbsorbingLayer* layer = &simulation->layers[!is_in_domain ? (row <= simulation->first_row ? EDGE_BOTTOM : EDGE_TOP) : is_left ? EDGE_LEFT : EDGE_RIGHT];
    const Real time_step = (Real)task->time_step, half_step = (Real)(0.5 * task->time_step), shift = (Real)simulation->layer_shift;
    const Real *__restrict u = simulation->fields.displacement + row_start;
    Real* __restrict v = simulation->fields.velocity + row_start;
    Real* added[LAYER_VALUES];
    for (int field = 0; field < LAYER_VALUES; field++) added[field] = simulation->fields.layer_fluxes[field] + layerRowOffset(simulation, row) + first_column + (is_in_domain && !is_left ? rightLayerShift(simulation) : 0);

    // Slopes across the left faces, one more than cells, the lower ones and the upper ones
    const size_t row_stride = threadRowStride(simulation);
    Real *__restrict left_slopes = thread_rows, *__restrict bottom_slopes = thread_rows + row_stride, *__restrict top_slopes = thread_rows + 2 * row_stride;
    memcpy(left_slopes, simulation->slopes[0] + row_start, (count + 1) * sizeof(Real));
    memcpy(bottom_slopes, simulation->slopes[1] + row_start, count * sizeof(Real));
    memcpy(top_slopes, simulation->slopes[1] + above, count * sizeof(Real));
    // The layers don't see the static field that there is at their edge
    const int domain_row = row - simulation->first_row - 1;
    if (is_in_domain && is_left) left_slopes[count] -= simulation->edge_slopes[EDGE_LEFT][domain_row];
    if (is_in_domain && !is_left) left_slopes[0] -= simulation->edge_slopes[EDGE_RIGHT][domain_row];
    for (int i = 0; i < n && domain_row == n; i++) bottom_slopes[simulation->first_column + i] -= simulation->edge_slopes[EDGE_TOP][i];
    for (int i = 0; i < n && domain_row == -1; i++) top_slopes[simulation->first_column + i] -= simulation->edge_slopes[EDGE_BOTTOM][i];

    // The fluxes across the faces at the left
    const Real row_absorption = simulation->row_absorptions[row];
    {
        const Real* __restrict face_absorptions = simulation->column_face_absorptions + first_column;
        const Real* __restrict fluxes = is_in_domain ? nullptr : layer->along + first_column;
        const Real across = layer->across[is_in_domain ? row : 0];
        Real* __restrict left_added = added[0];
        for (int i = 0; i <= count; i++) {
            const Real flux = (is_in_domain ? across : fluxes[i]) * left_slopes[i], previous = left_added[i], half_absorption = half_step * (shift + face_absorptions[i]);
            const Real next = ((1 - half_absorption) * previous + time_step * (row_absorption - face_absorptions[i]) * flux) / (1 + half_absorption);
            left_added[i] = next;
            left_slopes[i] = flux + (Real)0.5 * (previous + next);
        }
        // The wall at the end of the layer is in the damping of the last cells
        if (is_in_domain) left_slopes[is_left ? 0 : count] = left_added[is_left ? 0 : count] = 0;
    }

    // The walls that oscillate are the same with the difference to their value
    Real* __restrict wall_sources = thread_rows + 3 * row_stride;
    memset(wall_sources, 0, count * sizeof(Real));
    for (int j = 0; j < layer->source_count; j++) {
        const LayerSource* source = &layer->sources[j];
        if (is_in_domain && source->position != row) continue;
        const int first = is_in_domain ? 0 : source->position - first_column, last = is_in_domain ? count - 1 : first;
        if (first < 0 || last >= count) continue;
        const Real flux = (Real)(source->coefficient * task->boundary_values[step][source->boundary_condition]);
        for (int i = first; i <= last; i++) wall_sources[i] += flux;
    }

    const Real *__restrict absorptions = simulation->column_absorptions + first_column;
    const Real lower_absorption = simulation->row_face_absorptions[row], upper_absorption = row == rows ? (Real)0 : simulation->row_face_absorptions[row + 1];
    const Real lower_kept = (1 - half_step * (shift + lower_absorption)) / (1 + half_step * (shift + lower_absorption)), lower_step = time_step / (1 + half_step * (shift + lower_absorption));
    const Real upper_kept = (1 - half_step * (shift + upper_absorption)) / (1 + half_step * (shift + upper_absorption)), upper_step = time_step / (1 + half_step * (shift + upper_absorption));
    const Real side_bottom = layer->along[is_in_domain ? row : 0], side_top = layer->along[is_in_domain ? row + 1 : 0], side_walls = layer->walls[is_in_domain ? row : 0];
    const Real side_factor = layer->factors[is_in_domain ? row : 0], side_damping = layer->dampings[is_in_domain ? row : 0];
    const Real has_bottom = row > 1, has_top = row < rows, is_end_row = row == 1 || row == rows;
    // The wall at the end of the layer, in the last cells
    const Real end_factor = (Real)simulation->layer_end_factor;
    const Real left_end = simulation->first_column > 0 && !is_in_domain ? layer->along[2] : (Real)0, right_end = simulation->columns > simulation->first_column + n && !is_in_domain ? layer->along[simulation->columns] : (Real)0;
    const Real *__restrict across = layer->across + (is_in_domain ? 0 : first_column), *__restrict walls = layer->walls + (is_in_domain ? 0 : first_column);
    const Real *__restrict factors = layer->factors + (is_in_domain ? 0 : first_column), *__restrict dampings = layer->dampings + (is_in_domain ? 0 : first_column);
    Real *__restrict bottom_added = added[1], *__restrict wall_added = added[2], *__restrict top_added = added[3], *__restrict integrals = added[4], *__restrict second_integrals = added[5];
    const Real shift_kept = (1 - half_step * shift) / (1 + half_step * shift), shift_step = time_step / (1 + half_step * shift), half_shift_step = (Real)0.5 * shift_step;
#pragma GCC ivdep
    for (int i = 0; i < count; i++) {
        const Real bottom = (is_in_domain ? side_bottom : has_bottom * across[i]) * bottom_slopes[i], top = (is_in_domain ? side_top : has_top * across[i]) * top_slopes[i];
        const Real wall = (is_in_domain ? side_walls : walls[i]) * u[i] - wall_sources[i], absorption = absorptions[i];
        const Real next_bottom = lower_kept * bottom_added[i] + lower_step * (absorption - lower_absorption) * bottom;
        const Real next_top = upper_kept * top_added[i] + upper_step * (absorption - upper_absorption) * top;
        const Real next_wall = shift_kept * wall_added[i] + shift_step * (absorption + row_absorption) * wall;
        // The integrals at the end have a part of the new wave, that goes to the other side of the equation
        const Real integral = shift_kept * integrals[i] + half_shift_step * v[i], second = shift_kept * second_integrals[i] + half_shift_step * (integrals[i] + integral);
        const Real both = absorption * row_absorption, returned = (absorption + row_absorption) * shift - both, second_returned = both * shift;
        const Real implicit = half_step * half_shift_step * (returned + half_shift_step * second_returned);
        const Real force = (left_slopes[i + 1] - left_slopes[i]) + (top - bottom) - wall + (Real)0.5 * ((top_added[i] + next_top) - (bottom_added[i] + next_bottom) - (wall_added[i] + next_wall));
        const Real end = is_in_domain ? (Real)0 : is_end_row * across[i] + (i == 0 ? left_end : 0) + (i == count - 1 ? right_end : 0);
        const Real damping = half_step * (absorption + row_absorption + (is_in_domain ? side_damping : dampings[i]) + end_factor * (is_in_domain ? side_factor : factors[i]) * end);
        v[i] = ((1 - damping) * v[i] + time_step * (is_in_domain ? side_factor : factors[i]) * force + half_step * (returned * (integrals[i] + integral) + second_returned * (second_integrals[i] + second))) / (1 + damping - implicit);
        bottom_added[i] = next_bottom;
        top_added[i] = next_top;
        wall_added[i] = next_wall;
        integrals[i] = integral + half_shift_step * v[i];
        second_integrals[i] = second + half_shift_step * half_shift_step * v[i];
    }
}

// The same for the left or the right layer, in a row of the domain. There is no absorption along the other axis, and then the formula has much less: the
// result is the same to the last bit. There are two of these in each row, and with so few cells the general one takes twice as long
static inline __attribute__((always_inline)) void leapfrogSideCells(const LeapfrogTask* task, int step, int row, bool is_left) {
    const Simulation* simulation = task->simulation;
    const int first_column = is_left ? 1 : simulation->first_column + simulation->cells_per_side + 1, domain_row = row - simulation->first_row - 1;
    const size_t stride = simulation->stride, row_start = row * stride + first_column;
    const size_t above = simulation->is_periodic[1] && row == simulation->rows ? stride + first_column : row_start + stride;
    const size_t added_start = layerRowOffset(simulation, row) + first_column + (is_left ? 0 : rightLayerShift(simulation));
    const AbsorbingLayer* layer = &simulation->layers[is_left ? EDGE_LEFT : EDGE_RIGHT];
    const Real time_step = (Real)task->time_step, half_step = (Real)(0.5 * task->time_step), shift = (Real)simulation->layer_shift;
    const Real *__restrict u = simulation->fields.displacement + row_start, *__restrict slopes = simulation->slopes[0] + row_start;
    const Real *__restrict bottom_slopes = simulation->slopes[1] + row_start, *__restrict top_slopes = simulation->slopes[1] + above;
    Real* __restrict v = simulation->fields.velocity + row_start;
    Real* const* fluxes = simulation->fields.layer_fluxes;
    Real *__restrict left_added = fluxes[0] + added_start, *__restrict bottom_added = fluxes[1] + added_start, *__restrict wall_added = fluxes[2] + added_start, *__restrict top_added = fluxes[3] + added_start, *__restrict integrals = fluxes[4] + added_start;
    const Real shift_kept = (1 - half_step * shift) / (1 + half_step * shift), shift_step = time_step / (1 + half_step * shift), half_shift_step = (Real)0.5 * shift_step;

    // The wall at the end of the layer is in the damping of the last cell. The other end is the edge of the domain, that doesn't absorb, and the layers don't see the static field that there is there
    Real left[LAYER_CELLS + 1];
    {
        const Real* __restrict face_absorptions = simulation->column_face_absorptions + first_column;
        const Real across = layer->across[row];
        const int first = is_left ? 0 : 1, end = is_left ? 0 : LAYER_CELLS, edge = is_left ? LAYER_CELLS : 0;
#pragma GCC ivdep
        for (int i = first; i < first + LAYER_CELLS; i++) {
            const Real flux = across * slopes[i], previous = left_added[i], half_absorption = half_step * (shift + face_absorptions[i]);
            const Real next = ((1 - half_absorption) * previous - time_step * face_absorptions[i] * flux) / (1 + half_absorption);
            left_added[i] = next;
            left[i] = flux + (Real)0.5 * (previous + next);
        }
        left[end] = left_added[end] = 0;
        left[edge] = across * (slopes[edge] - simulation->edge_slopes[is_left ? EDGE_LEFT : EDGE_RIGHT][domain_row]);
    }
    Real wall_source = 0;
    for (int j = 0; j < layer->source_count; j++) {
        const LayerSource* source = &layer->sources[j];
        if (source->position == row) wall_source += (Real)(source->coefficient * task->boundary_values[step][source->boundary_condition]);
    }
    const Real* __restrict absorptions = simulation->column_absorptions + first_column;
    Real end_dampings[LAYER_CELLS] = {};
    end_dampings[is_left ? 0 : LAYER_CELLS - 1] = (Real)simulation->layer_end_factor * layer->factors[row] * layer->across[row];
    const Real side_bottom = layer->along[row], side_top = layer->along[row + 1], side_walls = layer->walls[row], factor = layer->factors[row], side_damping = layer->dampings[row];
#pragma GCC ivdep
    for (int i = 0; i < LAYER_CELLS; i++) {
        const Real bottom = side_bottom * bottom_slopes[i], top = side_top * top_slopes[i], wall = side_walls * u[i] - wall_source, absorption = absorptions[i], shifted_absorption = shift_step * absorption;
        const Real next_bottom = shift_kept * bottom_added[i] + shifted_absorption * bottom, next_top = shift_kept * top_added[i] + shifted_absorption * top, next_wall = shift_kept * wall_added[i] + shifted_absorption * wall;
        const Real integral = shift_kept * integrals[i] + half_shift_step * v[i], returned = half_step * shift * absorption;
        const Real force = (left[i + 1] - left[i]) + (top - bottom) - wall + (Real)0.5 * ((top_added[i] + next_top) - (bottom_added[i] + next_bottom) - (wall_added[i] + next_wall));
        const Real damping = half_step * (absorption + side_damping + end_dampings[i]);
        v[i] = ((1 - damping) * v[i] + time_step * (factor * force) + returned * (integrals[i] + integral)) / (1 + damping - returned * half_shift_step);
        integrals[i] = integral + half_shift_step * v[i];
        bottom_added[i] = next_bottom;
        top_added[i] = next_top;
        wall_added[i] = next_wall;
    }
}

static inline __attribute__((always_inline)) void leapfrogWaveRow(const LeapfrogTask* task, Real* thread_rows, int step, int row) {
    const Simulation* simulation = task->simulation;
    const int columns = simulation->columns, rows = simulation->rows, n = simulation->cells_per_side;
    if (simulation->is_periodic[1]) row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const size_t stride = simulation->stride, row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride, above = simulation->is_periodic[1] && row == rows ? stride : row_start + stride;
    const Real time_step = (Real)task->time_step, half_step = (Real)(0.5 * task->time_step);
    Real* __restrict v = simulation->fields.velocity + row_start;
    const Real *u = simulation->fields.displacement + row_start, *left = simulation->slopes[0] + row_start, *bottom = simulation->slopes[1] + row_start, *top = simulation->slopes[1] + above;
    const double half_damping = 0.5 * task->time_step * simulation->damping;
    const Real kept = (Real)((1.0 - half_damping) / (1.0 + half_damping)), regular_step = (Real)(task->time_step / (1.0 + half_damping));
    for (int run = simulation->row_first_run[row]; run < simulation->row_end_run[row]; run++) {
        const RegularRun* regular = &simulation->regular_runs[run];
        const Real factor = regular_step * regular->coefficient;
        const int first = (int)(regular->first_cell - row_start), last = first + regular->cell_count - 1;
#pragma GCC ivdep
        for (int i = first; i <= last; i++) v[i] = kept * v[i] + factor * ((left[i + 1] - left[i]) + (top[i] - bottom[i]));
    }
    for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
        const IrregularCell* irregular = &simulation->irregular_cells[j];
        const int i = (int)(irregular->cell - row_start);
        const Real *coefficients = irregular->neighbor_coefficients, *corners = irregular->corner_coefficients;
        Real acceleration = coefficients[EDGE_RIGHT] * left[i + 1] - coefficients[EDGE_LEFT] * left[i] + coefficients[EDGE_TOP] * top[i] - coefficients[EDGE_BOTTOM] * bottom[i] - irregular->wall_coefficient * u[i] + irregular->battery_force * task->battery_factors[step][1].values[irregular->battery_medium];
        if (simulation->has_slope_jumps) {
            double slopes[4];
            cornerSlopes(slopes, simulation->slopes[0] + below, left, simulation->slopes[0] + above, bottom, top, i);
            for (int k = 0; k < 4; k++) acceleration += corners[k] * (Real)slopes[k];
        }
        for (int k = 0; k < irregular->source_count; k++) {
            const BoundarySource* source = &simulation->sources[irregular->first_source + k];
            acceleration += (Real)(source->coefficient * task->boundary_values[step][source->boundary_condition]);
        }
        if (irregular->wall_rate != 0) {
            // What is between the cell and a wall with a fixed value is a slope too, and decays like the others. Its displacement is changed so that it has it
            double sources = 0.0;
            for (int k = 0; k < irregular->source_count; k++) {
                const BoundarySource* source = &simulation->sources[irregular->first_source + k];
                sources += source->coefficient * task->boundary_values[step][source->boundary_condition];
            }
            const double wall = (double)irregular->wall_coefficient, previous = (double)irregular->wall_slope, whole = wall * (double)u[i] - sources, exponent = (double)irregular->wall_rate * task->time_step;
            const double slope = exp(-exponent) * previous - expm1(-exponent) * ((whole - previous) / exponent + (double)irregular->wall_target * (double)task->battery_factors[step][0].values[irregular->wall_medium]);
            acceleration -= (Real)(slope - whole);
            simulation->irregular_cells[j].wall_slope = (Real)slope;
            simulation->fields.displacement[irregular->cell] = (Real)((slope + sources) / wall);
        }
        const Real damping = half_step * irregular->damping;
        v[i] = ((1 - damping) * v[i] + time_step * acceleration) / (1 + damping);
    }
    for (int run = simulation->row_first_beam_run ? simulation->row_first_beam_run[row] : 0; simulation->row_first_beam_run && run < simulation->row_first_beam_run[row + 1]; run++) {
        const BeamRun* beam = &simulation->beam_runs[run];
        const Real* __restrict values = simulation->beam_values + beam->first_value;
        const Real cosine = time_step * task->beam_factors[step][beam->pulse][0], sine = time_step * task->beam_factors[step][beam->pulse][1];
        Real* __restrict pushed = simulation->fields.velocity + beam->first_cell;
        for (int k = 0; k < beam->cell_count; k++) pushed[k] += cosine * values[2 * k] + sine * values[2 * k + 1];
    }
    for (int part = 0; part < 2 && simulation->has_conductors; part++) {
        // The squares below this row touch it with their upper corners, and the ones above with the lower ones
        const int square_row = part == 0 ? row : simulation->is_periodic[1] && row == rows ? 1 : row + 1, first_corner = part == 0 ? 2 : 0;
        for (int i = simulation->row_first_square[square_row]; i < simulation->row_first_square[square_row + 1]; i++) {
            const SquareForces* forces = &simulation->square_forces[i];
            const Real* state = simulation->square_states[i];
            for (int corner = first_corner; corner < first_corner + 2; corner++) {
                const Real* values = forces->values[corner];
                simulation->fields.velocity[forces->corners[corner]] -= regular_step * (values[0] * state[0] + values[1] * state[1] + values[2] * state[2]);
            }
        }
    }
    if (simulation->has_layers) {
        const bool is_in_domain = row > simulation->first_row && row <= simulation->first_row + n;
        if (!is_in_domain) leapfrogLayerCells(task, thread_rows, step, row, 1, columns);
        if (is_in_domain && simulation->first_column > 0) leapfrogSideCells(task, step, row, true);
        if (is_in_domain && columns > simulation->first_column + n) leapfrogSideCells(task, step, row, false);
    }
    // Copies of the cells of the other side
    if (simulation->is_periodic[0]) v[0] = v[columns], v[columns + 1] = v[1];
}

// The state of a conducting square after some time, with the wave and the currents in its middle
static inline __attribute__((always_inline)) void advanceSquare(const Simulation* simulation, const ChargeMoment* moments, const BatteryFactors* battery_factors, ConductorDuration duration, int index, const Real* state, Real* result) {
    const SquareStep* step = &simulation->square_steps[duration][index];
    const int* cells = simulation->square_forces[index].corners;
    const Real* v = simulation->fields.velocity;
    Real corners[4] = {0, v[cells[1]] - v[cells[0]], v[cells[2]] - v[cells[0]], v[cells[3]] - v[cells[0]]};
    const int row = simulation->squares[index].row, column = simulation->squares[index].column, lower_row = row > 1 ? row - 1 : simulation->rows, left_column = column > 1 ? column - 1 : simulation->columns;
    if (simulation->row_first_charge && (simulation->row_first_charge[row] < simulation->row_first_charge[row + 1] || simulation->row_first_charge[lower_row] < simulation->row_first_charge[lower_row + 1])) {
        Real sides[4] = {}, added[4], unused = 0;
        addCurrents(simulation, moments, 1.0, lower_row, column, column, &sides[0] - column, &unused - column);
        addCurrents(simulation, moments, 1.0, row, column, column, &sides[1] - column, &sides[3] - column);
        addCurrents(simulation, moments, 1.0, row, left_column, left_column, &unused - left_column, &sides[2] - left_column);
        squareCorners(sides[0], sides[1], sides[2], sides[3], added);
        for (int i = 0; i < 4; i++) corners[i] += added[i];
    }
    Real next[3];
    const Real first_factor = battery_factors->values[simulation->squares[index].media[0]], second_factor = battery_factors->values[simulation->squares[index].media[1]];
    for (int i = 0; i < 3; i++) {
        next[i] = (step->added[0][i] * first_factor + step->added[1][i] * second_factor) + step->keeps[i][0] * state[0] + step->keeps[i][1] * state[1] + step->keeps[i][2] * state[2];
        for (int j = 1; j < 4; j++) next[i] += step->drives[i][j] * corners[j];
    }
    for (int i = 0; i < 3; i++) result[i] = next[i];
}

// Adds to the slopes of a row what they change in some time, with the wave and the currents in its middle. The steps of the conductors have to be the ones of it
static inline __attribute__((always_inline)) void advanceSlopes(const Simulation* simulation, const ChargeMoment* moments, const BatteryFactors* battery_factors, double duration, ConductorDuration conductor_duration, int row) {
    const int columns = simulation->columns, rows = simulation->rows;
    if (simulation->is_periodic[1]) row = row < 1 ? row + rows : row > rows ? row - rows : row;
    const size_t stride = simulation->stride, row_start = row * stride, below = simulation->is_periodic[1] && row == 1 ? rows * stride : row_start - stride;
    const Real step = (Real)duration;
    const Real *__restrict v = simulation->fields.velocity + row_start, *__restrict lower_v = simulation->fields.velocity + below;
    Real* __restrict u = simulation->fields.displacement + row_start;
    Real *__restrict left = simulation->slopes[0] + row_start, *__restrict bottom = simulation->slopes[1] + row_start;
    const auto multiplyConductors = [=](bool is_before) __attribute__((always_inline)) {
        for (int axis = 0; axis < 2; axis++) {
            for (int j = simulation->row_first_conducting_run[axis][row]; j < simulation->row_first_conducting_run[axis][row + 1]; j++) {
                const ConductingRun* run = &simulation->conducting_runs[axis][j];
                const ConductingRunStep* run_step = &simulation->conducting_run_steps[conductor_duration][axis][j];
                const Real factor = is_before ? run_step->before : run_step->after;
                Real* __restrict slopes = simulation->slopes[axis] + run->first_face;
                if (is_before && run_step->added != 0) {
                    const Real added = run_step->added * battery_factors->values[run->medium];
                    for (int i = 0; i < run->face_count; i++) slopes[i] = slopes[i] * factor + added;
                    continue;
                }
                for (int i = 0; i < run->face_count; i++) slopes[i] *= factor;
            }
        }
    };
    if (simulation->has_conductors) multiplyConductors(true);
    for (int i = 1; i <= columns + 1; i++) {
        left[i] += step * (v[i] - v[i - 1]);
        bottom[i] += step * (v[i] - lower_v[i]);
    }
    addCurrents(simulation, moments, duration, row, 1, columns + 1, left, bottom);
    if (simulation->has_conductors) {
        multiplyConductors(false);
        for (int i = simulation->row_first_square[row]; i < simulation->row_first_square[row + 1]; i++) advanceSquare(simulation, moments, battery_factors, conductor_duration, i, simulation->square_states[i], simulation->square_states[i]);
    }
    if (simulation->is_periodic[0]) left[0] = left[columns], left[columns + 1] = left[1], bottom[0] = bottom[columns], bottom[columns + 1] = bottom[1];
    if (row > rows) return;
    // The displacement only matters next to walls with a fixed value and in the layers
    for (int j = simulation->row_first_irregular[row]; j < simulation->row_end_irregular[row]; j++) {
        const IrregularCell* irregular = &simulation->irregular_cells[j];
        if (irregular->wall_coefficient != 0) u[irregular->cell - row_start] += step * v[irregular->cell - row_start];
    }
    if (!simulation->has_layers) return;
    const bool is_in_domain = row > simulation->first_row && row <= simulation->first_row + simulation->cells_per_side;
    for (int i = 1, last = is_in_domain ? simulation->first_column : columns; i <= last; i++) u[i] += step * v[i];
    for (int i = simulation->first_column + simulation->cells_per_side + 1; i <= columns && is_in_domain; i++) u[i] += step * v[i];
}

// The same code compiled for different processors. Without fused multiply-add,
// which rounds in a different way, so the results are identical.
typedef void LeapfrogRowFunction(const LeapfrogTask* task, Real* thread_rows, int step, int row, bool is_wave);

static inline __attribute__((always_inline)) void leapfrogRow(const LeapfrogTask* task, Real* thread_rows, int step, int row, bool is_wave) {
    const Simulation* simulation = task->simulation;
    const ChargeMoment* moments = simulation->charge_moments + (size_t)step * simulation->charge_count;
    if (is_wave) leapfrogWaveRow(task, thread_rows, step, row);
    else advanceSlopes(simulation, moments, &task->battery_factors[step][2], task->time_step, CONDUCTOR_STEP, row);
}

static void leapfrogRowSse2(const LeapfrogTask* task, Real* thread_rows, int step, int row, bool is_wave) {
    leapfrogRow(task, thread_rows, step, row, is_wave);
}

__attribute__((target("avx2"))) static void leapfrogRowAvx2(const LeapfrogTask* task, Real* thread_rows, int step, int row, bool is_wave) {
    leapfrogRow(task, thread_rows, step, row, is_wave);
}

// The charges that the fields push, in the steps of a pass. In each one their current goes in a straight line from where they start to where they end
static void advanceCores(ThreadPool* pool, int thread_index, int thread_count, LeapfrogTask* task, int steps, double wave_speed) {
    Simulation* simulation = task->simulation;
    ChargeCores* cores = simulation->cores;
    const int first = (int)((int64_t)cores->count * thread_index / thread_count), last = (int)((int64_t)cores->count * (thread_index + 1) / thread_count), sub_steps = cores->sub_steps;
    const double sub_step = task->time_step / sub_steps;
    for (int i = 0; i < steps * sub_steps; i++) {
        const double duration = (i == 0 ? cores->velocity_age : 0.5 * sub_step) + 0.5 * sub_step;
        placeCores(simulation, first, last, 0.0);
        threadPoolBarrier(pool);
        for (int j = first; j < last; j++) {
            const int index = cores->order[j];
            Charge* charge = &simulation->charges[index];
            if (i % sub_steps == 0) cores->starts[j] = charge->position;
            charge->core_force = coreForce(simulation, j, nullptr);
            if (charge->core_force.x != 0.0 || charge->core_force.y != 0.0) {
                const double factor = duration / charge->motion.free_mass;
                Vector2* velocity = simulation->has_relativistic_charges ? &charge->proper_velocity : &charge->velocity;
                *velocity = {velocity->x + factor * charge->core_force.x, velocity->y + factor * charge->core_force.y};
                setChargeVelocity(charge, wave_speed, simulation->has_relativistic_charges, 0.5 * charge->radius / task->time_step);
            }
            charge->position = {charge->position.x + sub_step * charge->velocity.x, charge->position.y + sub_step * charge->velocity.y};
            if (i % sub_steps != sub_steps - 1) continue;
            const Vector2 velocity = {(charge->position.x - cores->starts[j].x) / task->time_step, (charge->position.y - cores->starts[j].y) / task->time_step};
            computeChargeMoment(simulation, index, {charge->position.x - simulation->slope_lead * velocity.x, charge->position.y - simulation->slope_lead * velocity.y}, velocity, i / sub_steps);
        }
        threadPoolBarrier(pool);
    }
    if (thread_index == 0) cores->velocity_age = 0.5 * sub_step;
}

// Computes the currents of the next steps. The charges that the fields push do it with the time step of a whole interval, and between two pushes they go in a straight line. It is a leapfrog too: the forces
// where they are, at the time of the slopes, and the velocities in the middle of the intervals. The steps are up to the next push
static int advanceCharges(ThreadPool* pool, int thread_index, int thread_count, LeapfrogTask* task, int max_steps) {
    Simulation* simulation = task->simulation;
    const double wave_speed = sqrt(simulation->regular_coefficient) * simulation->cell_size;
    const int interval = simulation->push_interval, steps_since_push = simulation->steps_since_push;
    const bool has_free_charges = simulation->free_charge_count > 0;
    // Up to the next push in similar passes: with some of very few steps the grid would be read more times
    const int steps_to_push = interval - steps_since_push, pass_count = (steps_to_push + max_steps - 1) / max_steps;
    const int steps = has_free_charges ? (steps_to_push + pass_count - 1) / pass_count : max_steps;
    const bool computes_forces = has_free_charges && steps_since_push + steps == interval; // for the next push
    const double half_interval = 0.5 * interval * task->time_step, duration = simulation->velocity_age + half_interval;
    int first, last;
    if (thread_index == 0) task->next_row = 0;
    threadPoolBarrier(pool);
    while (threadPoolNextItems(&task->next_row, simulation->charge_count, 1, &first, &last)) {
        Charge* charge = &simulation->charges[first];
        const bool is_free = charge->motion.free_mass > 0.0;
        if (is_free && steps_since_push == 0) {
            double magnetic_field = 0.0;
            if (simulation->has_row_forces) {
                const ForceOfRow* forces = simulation->row_forces + charge->first_value / 4;
                charge->force = {};
                for (int j = 0; j < charge->weights->count; j++) {
                    charge->force = {charge->force.x + forces[j].x, charge->force.y + forces[j].y};
                    magnetic_field += forces[j].magnetic_field;
                }
            } else {
                const ChargeMoment* moment = &simulation->charge_moments[(size_t)FORCE_MOMENTS * simulation->charge_count + first];
                computeChargeMoment(simulation, first, charge->position, charge->velocity, FORCE_MOMENTS);
                charge->force = electricForce(simulation, moment);
                // The last current was there too
                if (task->last_slot < 0) computeChargeMoment(simulation, first, {charge->position.x - simulation->slope_lead * charge->velocity.x, charge->position.y - simulation->slope_lead * charge->velocity.y}, charge->velocity, FORCE_MOMENTS);
                magnetic_field = magneticFieldOnCharge(simulation, task->last_slot < 0 ? moment : &simulation->charge_moments[(size_t)task->last_slot * simulation->charge_count + first]);
            }
            // The wave is a bit earlier than the slopes: first where the charge was then, and what it changes since that along the path as in the last interval
            charge->magnetic_field = magnetic_field + (simulation->has_pushed ? simulation->slope_lead / (simulation->previous_push_interval * task->time_step) * (magnetic_field - charge->previous_magnetic_field) : 0.0);
            charge->previous_magnetic_field = magnetic_field;
            const Vector2 position = charge->position;
            pushCharge(charge, duration, wave_speed, simulation->has_relativistic_charges, 0.5 * charge->radius / task->time_step);
            charge->position = position;
        }
        if (is_free && simulation->cores) continue; // below
        double time = simulation->time;
        for (int step = 0; step < steps; step++) {
            time += task->time_step;
            Vector2 velocity = charge->velocity, position;
            if (is_free) {
                charge->position = {charge->position.x + task->time_step * velocity.x, charge->position.y + task->time_step * velocity.y};
                position = {charge->position.x - simulation->slope_lead * velocity.x, charge->position.y - simulation->slope_lead * velocity.y};
            } else position = simulationChargePosition(simulation, charge, time, &velocity);
            computeChargeMoment(simulation, first, position, velocity, step);
        }
        if (computes_forces && is_free) {
            computeChargeMoment(simulation, first, charge->position, charge->velocity, steps);
            memset(simulation->row_forces + charge->first_value / 4, 0, charge->weights->count * sizeof(ForceOfRow));
        } else if (computes_forces) simulation->charge_moments[(size_t)steps * simulation->charge_count + first] = simulation->charge_moments[(size_t)(steps - 1) * simulation->charge_count + first];
    }
    threadPoolBarrier(pool);
    if (simulation->cores) {
        if (thread_index == 0 && steps_since_push == 0) {
            if (!simulation->has_pushed) simulation->cores->velocity_age = simulation->velocity_age;
            sortCores(simulation, task->time_step);
        }
        threadPoolBarrier(pool);
        advanceCores(pool, thread_index, thread_count, task, steps, wave_speed);
        for (int i = simulation->cores->count * thread_index / thread_count; i < simulation->cores->count * (thread_index + 1) / thread_count && computes_forces; i++) {
            const Charge* charge = &simulation->charges[simulation->cores->order[i]];
            computeChargeMoment(simulation, simulation->cores->order[i], charge->position, charge->velocity, steps);
            memset(simulation->row_forces + charge->first_value / 4, 0, charge->weights->count * sizeof(ForceOfRow));
        }
        threadPoolBarrier(pool);
    }
    findRowCharges(pool, thread_index, thread_count, simulation, 0, computes_forces ? steps + 1 : steps);
    if (thread_index == 0) {
        for (int step = 0; step < steps; step++) {
            simulationSourceValues(simulation, simulation->time + 0.5 * task->time_step, task->boundary_values[step], task->beam_factors[step]);
            computeStepBatteryFactors(task, step, simulation->time);
            simulation->time += task->time_step;
        }
        task->computes_forces = computes_forces;
        simulation->has_row_forces = computes_forces; // when the pass ends
        task->last_slot = steps - 1;
        if (has_free_charges && steps_since_push == 0) simulation->velocity_age = half_interval, simulation->previous_push_interval = interval, simulation->has_pushed = true;
        simulation->steps_since_push = has_free_charges ? (steps_since_push + steps) % interval : 0;
        // Always at the same steps, also if they are asked for in other parts
        if (has_free_charges && simulation->steps_since_push == 0) {
            writeFadedCharges(simulation);
            if (!simulation->has_fixed_push_interval) choosePushInterval(simulation, task->time_step);
        }
    }
    threadPoolBarrier(pool);
    return steps;
}

static void leapfrogTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    LeapfrogTask* task = (LeapfrogTask*)data;
    Simulation* simulation = task->simulation;
    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);
    Real* const thread_rows = simulation->thread_rows + (size_t)thread_index * THREAD_ROWS * threadRowStride(simulation);
    LeapfrogRowFunction* const compute_row = simulation->uses_avx2 ? leapfrogRowAvx2 : leapfrogRowSse2;
    const int rows = simulation->rows, start = task->band_starts[thread_index], end = task->band_starts[thread_index + 1];
    const bool has_neighbor_below = thread_index > 0 || simulation->is_periodic[1], has_neighbor_above = thread_index < thread_count - 1 || simulation->is_periodic[1];
    PassProgress* const progress = &task->progress[thread_index];
    const PassProgress *const below = &task->progress[thread_index > 0 ? thread_index - 1 : thread_count - 1], *const above = &task->progress[thread_index < thread_count - 1 ? thread_index + 1 : 0];
    // Without charges each thread has its own sources, because not all of them are in the same pass
    const bool has_charges = simulation->charge_count > 0, pushes_charges = simulation->free_charge_count > 0;
    LeapfrogTask own_task; // only what the rows need
    own_task.simulation = simulation;
    own_task.time_step = task->time_step;
    LeapfrogTask* const row_task = has_charges ? task : &own_task;
    double time = simulation->time;
    for (int step_count = 0, pass = 0;; pass++) {
        const int steps_left = task->max_step_count - step_count;
        int steps = steps_left < task->steps_per_pass ? steps_left : task->steps_per_pass;
        if (has_charges) steps = advanceCharges(pool, thread_index, thread_count, task, steps);
        step_count += steps;
        for (int step = 0; step < steps && !has_charges; step++) {
            simulationSourceValues(simulation, time + 0.5 * task->time_step, row_task->boundary_values[step], row_task->beam_factors[step]);
            computeStepBatteryFactors(row_task, step, time);
            time += task->time_step;
        }
        const bool computes_forces = has_charges && task->computes_forces;
        UpperSide* const tops = has_charges ? simulation->upper_sides + (size_t)thread_index * ((simulation->charge_count * 32 + 127) / 128 * 128 / sizeof(UpperSide)) : nullptr;
        if (computes_forces) memset(tops, 0, simulation->charge_count * sizeof(UpperSide));
        if (has_neighbor_above) waitForPasses(&above->edge_count, pass);
        for (int front = start; front < end + 2 * steps + 2; front++) {
            for (int step = 0; step < steps; step++) {
                const int row = front - 2 * step;
                const int first_wave = has_neighbor_below ? start + 2 * step : 1, last_wave = has_neighbor_above ? end - 1 - 2 * step : rows;
                if (row >= first_wave && row <= last_wave) compute_row(row_task, thread_rows, step, row, true);
                const int first_slope = has_neighbor_below ? start + 1 + 2 * step : 1, last_slope = has_neighbor_above ? end - 2 - 2 * step : rows + 1;
                if (row - 1 >= first_slope && row - 1 <= last_slope) compute_row(row_task, thread_rows, step, row - 1, false);
                // The row before is finished, and also the ones at both sides of it
                if (computes_forces && step == steps - 1 && row - 2 >= (has_neighbor_below ? first_slope + 1 : 1) && row - 1 <= last_slope) computeForcesOfRow(simulation, steps - 1, steps, row - 2, tops);
            }
        }
        __atomic_store_n(&progress->band_count, pass + 1, __ATOMIC_RELEASE);
        if (has_neighbor_below) {
            waitForPasses(&below->band_count, pass + 1);
            for (int step = 0; step < steps; step++) {
                for (int row = start - 2 * step; row < start + 2 * step; row++) compute_row(row_task, thread_rows, step, row, true);
                for (int row = start - 1 - 2 * step; row <= start + 2 * step; row++) compute_row(row_task, thread_rows, step, row, false);
            }
            for (int row = start - 2 * steps; row < start + 2 * steps && computes_forces; row++) computeForcesOfRow(simulation, steps - 1, steps, row < 1 ? row + rows : row, tops);
            __atomic_store_n(&progress->edge_count, pass + 1, __ATOMIC_RELEASE);
        }
        if (pass < task->next_barrier_pass) continue;
        threadPoolBarrier(pool);
        if (thread_index == 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            const double seconds = (double)(now.tv_sec - start_time.tv_sec) + (double)(now.tv_nsec - start_time.tv_nsec) * 1e-9, passes_left = (task->max_seconds - seconds) / seconds * (pass + 1);
            task->step_count = step_count;
            if (!has_charges) simulation->time = time;
            // Another one has to fit in the time
            task->is_finished[0] = step_count >= task->max_step_count || (pushes_charges && simulation->steps_since_push == 0 && fadedChargesAreDue(simulation)) || passes_left <= 1.0;
            // Without charges, up to half of what fits before looking at the clock again
            const int max_passes = (task->max_step_count - step_count + task->steps_per_pass - 1) / task->steps_per_pass;
            task->next_barrier_pass = pass + (has_charges ? 1 : (int)fmax(fmin(0.5 * passes_left, max_passes), 1.0));
        }
        threadPoolBarrier(pool);
        if (task->is_finished[0]) break;
    }
}

// The steps when the fields push some charge. Its current needs the wave of the same step, so all the rows go together. The velocity is at the
// times of the wave and the position at the ones of the slopes:
//     the electric force where it is, and the wave before the step
//     the wave, in the rows that have charges
//     the wave after it: the magnetic force is the average. The new velocity, and the new position
//     the rest of the wave, and the slopes with the current in the middle of the way. Together the grid is only read once
static void advanceChargesTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    LeapfrogTask* task = (LeapfrogTask*)data;
    Simulation* simulation = task->simulation;
    struct timespec start_time;
    clock_gettime(CLOCK_MONOTONIC, &start_time);
    Real* const thread_rows = simulation->thread_rows + (size_t)thread_index * THREAD_ROWS * threadRowStride(simulation);
    LeapfrogRowFunction* const compute_row = simulation->uses_avx2 ? leapfrogRowAvx2 : leapfrogRowSse2;
    const int start = task->band_starts[thread_index], end = task->band_starts[thread_index + 1];
    const ChargeMoment* force_moments = simulation->charge_moments + (size_t)FORCE_MOMENTS * simulation->charge_count;
    const double wave_speed = sqrt(simulation->regular_coefficient) * simulation->cell_size;
    int first, last;
    for (int step = 1;; step++) {
        if (thread_index == 0) {
            simulationSourceValues(simulation, simulation->time + 0.5 * task->time_step, task->boundary_values[0], task->beam_factors[0]);
            computeStepBatteryFactors(task, 0, simulation->time);
            task->next_row = task->next_pushed_charge = 0;
            memset(task->has_charges, 0, simulation->rows + 1);
            task->charges_time = simulation->time;
        }
        threadPoolBarrier(pool);
        while (threadPoolNextItems(&task->next_row, simulation->charge_count, 1, &first, &last)) {
            Charge* charge = &simulation->charges[first];
            if (charge->motion.free_mass == 0.0) continue;
            computeChargeMoment(simulation, first, charge->position, charge->velocity, FORCE_MOMENTS);
            charge->force = electricForce(simulation, &force_moments[first]);
            charge->magnetic_field = 0.5 * magneticFieldOnCharge(simulation, &force_moments[first]);
        }
        threadPoolBarrier(pool);
        if (thread_index == 0) {
            for (int i = 0; i < simulation->charge_count; i++) {
                for (int j = 0; j < force_moments[i].count && simulation->charges[i].motion.free_mass > 0.0; j++) {
                    int row = force_moments[i].first_row + j;
                    if (simulation->is_periodic[1]) row -= simulation->rows * (int)floor((row - 1.0) / simulation->rows);
                    if (row >= 1 && row <= simulation->rows) task->has_charges[row] = true;
                }
            }
        }
        threadPoolBarrier(pool);
        for (int row = start; row < end; row++) if (task->has_charges[row]) compute_row(task, thread_rows, 0, row, true);
        threadPoolBarrier(pool);
        while (threadPoolNextItems(&task->next_pushed_charge, simulation->charge_count, 1, &first, &last)) {
            Charge* charge = &simulation->charges[first];
            const double time = task->charges_time + task->time_step, duration = time - (time + simulation->slope_lead);
            Vector2 velocity, position;
            if (charge->motion.free_mass > 0.0) {
                charge->magnetic_field += 0.5 * magneticFieldOnCharge(simulation, &force_moments[first]);
                pushCharge(charge, task->time_step, wave_speed, simulation->has_relativistic_charges);
                velocity = charge->velocity;
                position = {charge->position.x + duration * velocity.x, charge->position.y + duration * velocity.y};
            } else position = simulationChargePosition(simulation, charge, time, &velocity);
            computeChargeMoment(simulation, first, position, velocity, 0);
        }
        threadPoolBarrier(pool);
        if (thread_index == 0) {
            simulation->time += task->time_step;
            findRowCharges(nullptr, 0, 1, simulation, 0, 1);
            writeFadedCharges(simulation);
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            const double seconds = (double)(now.tv_sec - start_time.tv_sec) + (double)(now.tv_nsec - start_time.tv_nsec) * 1e-9;
            task->step_count = step;
            task->is_finished[step % 2] = step >= task->max_step_count || fadedChargesAreDue(simulation) || seconds / step * (step + 1) >= task->max_seconds;
        }
        threadPoolBarrier(pool);
        // The wave of a row needs the slopes of the previous one, that one and the next one as they were. The first and the last ones wait for the other threads
        for (int row = start; row < end; row++) {
            if (!task->has_charges[row]) compute_row(task, thread_rows, 0, row, true);
            if (row - 1 > start) compute_row(task, thread_rows, 0, row - 1, false);
        }
        threadPoolBarrier(pool);
        compute_row(task, thread_rows, 0, start, false);
        if (end - 1 > start) compute_row(task, thread_rows, 0, end - 1, false);
        if (thread_index == thread_count - 1 && !simulation->is_periodic[1]) compute_row(task, thread_rows, 0, end, false);
        if (task->is_finished[step % 2]) break;
    }
}

static void shiftSlopesTask(ThreadPool*, int, int, void* data) {
    LeapfrogTask* task = (LeapfrogTask*)data;
    const Simulation* simulation = task->simulation;
    int first, last;
    // There is one row more of faces
    while (threadPoolNextItems(&task->next_row, simulation->is_periodic[1] ? simulation->rows : simulation->rows + 1, 16, &first, &last)) {
        for (int row = first + 1; row <= last; row++) advanceSlopes(simulation, simulation->charge_moments, &task->battery_factors[0][2], task->time_step, CONDUCTOR_OTHER, row);
    }
}

// Takes the slopes to some time after the wave, or before it
static void setSlopeLead(Simulation* simulation, ThreadPool* pool, int thread_count, double lead) {
    if (simulation->slope_lead == lead) return;
    simulation->has_row_forces = false;
    static LeapfrogTask task;
    task = {};
    task.simulation = simulation;
    task.time_step = lead - simulation->slope_lead;
    computeChargeMoments(simulation, simulation->time + 0.5 * (lead + simulation->slope_lead), 0);
    computeBatteryFactors(simulation, simulation->time + 0.5 * (lead + simulation->slope_lead), &task.battery_factors[0][2]);
    findRowCharges(nullptr, 0, 1, simulation, 0, 1);
    for (int row = 0; row <= simulation->rows + 1 && simulation->is_periodic[0]; row++) {
        Real* v = simulation->fields.velocity + (size_t)row * simulation->stride;
        v[0] = v[simulation->columns], v[simulation->columns + 1] = v[1];
    }
    prepareConductors(simulation, CONDUCTOR_OTHER, task.time_step);
    threadPoolRun(pool, thread_count, shiftSlopesTask, &task);
    for (int i = 0; i < simulation->charge_count; i++) {
        Charge* charge = &simulation->charges[i];
        if (charge->motion.free_mass > 0.0) charge->position = {charge->position.x + task.time_step * charge->velocity.x, charge->position.y + task.time_step * charge->velocity.y};
    }
    simulation->slope_lead = lead;
    if (!simulation->has_pushed) simulation->velocity_age = lead;
    if (simulation->free_charge_count > 0) writeFadedCharges(simulation);
}

void simulationSynchronize(Simulation* simulation, ThreadPool* pool, int thread_count) {
    setSlopeLead(simulation, pool, thread_count < simulation->max_thread_count ? thread_count : simulation->max_thread_count, 0.0);
}

static int advanceSteps(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds) {
    const int rows = simulation->rows, columns = simulation->columns;
    if (thread_count > pool->thread_count) thread_count = pool->thread_count;
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (thread_count > rows / MIN_BAND_ROWS) thread_count = rows / MIN_BAND_ROWS;
    if (thread_count < 1) thread_count = 1;
    setSlopeLead(simulation, pool, thread_count, 0.5 * time_step);
    applySwitches(simulation);
    prepareConductors(simulation, CONDUCTOR_STEP, time_step);
    prepareConductors(simulation, CONDUCTOR_SHOWN, -simulation->slope_lead);
    static LeapfrogTask task;
    task = {};
    task.simulation = simulation;
    task.time_step = time_step;
    task.max_step_count = max_step_count < 1 ? 1 : max_step_count;
    task.max_seconds = max_seconds;
    task.last_slot = -1;

    // Bands with a similar amount of work. Relative to a regular cell, measured
    {
        const bool computes_forces = simulation->free_charge_count > 0 && simulation->charge_method == CHARGES_CONSTANT_VELOCITY;
        const double charge_cell_cost = 0.35 + (computes_forces ? 0.35 / simulation->push_interval : 0.0), charge_row_cost = 15.0 + (computes_forces ? 30.0 / simulation->push_interval : 0.0);
        static double charge_work[MAX_CELLS_PER_SIDE + 2 * LAYER_CELLS + 2];
        memset(charge_work, 0, (rows + 2) * sizeof(double));
        for (int i = 0; i < simulation->charge_count; i++) {
            const Charge* charge = &simulation->charges[i];
            Vector2 velocity;
            const double y = simulationChargePosition(simulation, charge, simulation->time + simulation->slope_lead, &velocity).y, reach = CHARGE_REACH * charge->radius / simulation->cell_size;
            const double center = fmin(fmax((y + 1.0) / simulation->cell_size + 0.5, -1e8), 1e8) + simulation->first_row;
            const int first_place = (int)floor(center - reach), count = 2 * (int)ceil(reach) + 3;
            const int first = simulation->is_periodic[1] ? first_place - rows * (int)floor((double)first_place / rows) : first_place;
            // Only where it starts and ends, and then they are added up
            for (int away = simulation->is_periodic[1] ? -2 : 0; away <= 0; away++) {
                const int start = first + away * rows, end = start + count, first_row = start > 1 ? start : 1, end_row = end < rows + 1 ? end : rows + 1;
                if (first_row >= end_row) continue;
                charge_work[first_row] += charge_row_cost + charge_cell_cost * count;
                charge_work[end_row] -= charge_row_cost + charge_cell_cost * count;
            }
        }
        for (int row = 1; row <= rows; row++) charge_work[row] += charge_work[row - 1];
        const double irregular_cost = 12.0, layer_cost = 4.0, side_layer_cost = 8.0, beam_cost = 1.0, row_cost = 150.0;
        // In each step a band loses two rows at every side that it shares, and the edges between bands are done later. The first and the last one
        // only share one side, so with the same rows they would have more to do before the others can go on
        const int pass_steps = simulation->steps_per_pass < task.max_step_count ? simulation->steps_per_pass : task.max_step_count;
        double total_work = 0.0, side_work = 0.0; // what is left for later at each side of a band
        for (int round = 0; round < 2; round++) {
            // The first one only adds everything
            int band = 1;
            double work = 0.0;
            task.band_starts[0] = 1;
            for (int row = 1; row <= rows; row++) {
                if (round == 1 && band < thread_count) {
                    const int min_start = task.band_starts[band - 1] + MIN_BAND_ROWS, max_start = rows + 1 - (thread_count - band) * MIN_BAND_ROWS;
                    if (row >= max_start || (row >= min_start && work >= (total_work - 2.0 * (thread_count - 1) * side_work) * band / thread_count + (2 * band - 1) * side_work)) task.band_starts[band++] = row;
                }
                // Solid cells between others take almost as long as them. The slopes are computed in all of them
                const int first_run = simulation->row_first_fluid_run[row], last_run = simulation->row_end_fluid_run[row] - 1;
                const int span = first_run > last_run ? 0 : simulation->fluid_runs[last_run].first_cell + simulation->fluid_runs[last_run].cell_count - simulation->fluid_runs[first_run].first_cell;
                const bool is_layer_row = row <= simulation->first_row || row > simulation->first_row + simulation->cells_per_side;
                work += is_layer_row ? (layer_cost - 1.0) * columns : (side_layer_cost - 1.0) * (columns - simulation->cells_per_side);
                if (simulation->row_first_beam_run && simulation->row_first_beam_run[row] < simulation->row_first_beam_run[row + 1]) {
                    // Two values for each cell, one after the other
                    const BeamRun *first_beam = &simulation->beam_runs[simulation->row_first_beam_run[row]], *last_beam = &simulation->beam_runs[simulation->row_first_beam_run[row + 1] - 1];
                    work += beam_cost * (0.5 * (double)(last_beam->first_value - first_beam->first_value) + last_beam->cell_count);
                }
                work += charge_work[row];
                work += row_cost + 0.5 * span + 0.5 * columns + irregular_cost * (simulation->row_end_irregular[row] - simulation->row_first_irregular[row]);
            }
            total_work = work;
            // At most half of a band
            if (!simulation->is_periodic[1] && thread_count > 1) side_work = fmin(pass_steps - 1, 0.25 * rows / thread_count) * work / rows;
        }
        task.band_starts[thread_count] = rows + 1;
    }
    task.steps_per_pass = simulation->steps_per_pass < MAX_STEPS_PER_PASS ? simulation->steps_per_pass : MAX_STEPS_PER_PASS;
    for (int band = 0; band < thread_count && (thread_count > 1 || simulation->is_periodic[1]); band++) {
        // The edges take two rows for each step at every side that is shared
        const bool has_one_side = !simulation->is_periodic[1] && (band == 0 || band == thread_count - 1);
        const int max_steps = (task.band_starts[band + 1] - task.band_starts[band] - 4) / (has_one_side ? 2 : 4);
        if (task.steps_per_pass > max_steps) task.steps_per_pass = max_steps;
    }
    if (simulation->free_charge_count == 0) threadPoolRun(pool, thread_count, leapfrogTask, &task);
    else {
        int step_count = 0;
        struct timespec start_time, now;
        clock_gettime(CLOCK_MONOTONIC, &start_time);
        for (double seconds = 0.0; step_count == 0 || (step_count < max_step_count && seconds < max_seconds);) {
            // It also stops when some charge has faded
            task.max_step_count = max_step_count - step_count < 1 ? 1 : max_step_count - step_count;
            task.max_seconds = max_seconds - seconds;
            memset(task.progress, 0, sizeof(task.progress));
            task.next_barrier_pass = 0;
            threadPoolRun(pool, thread_count, simulation->charge_method == CHARGES_SINGLE_STEPS ? advanceChargesTask : leapfrogTask, &task);
            step_count += task.step_count;
            if (simulation->steps_since_push == 0 && fadedChargesAreDue(simulation)) takeFadedChargesAway(simulation, pool, thread_count);
            clock_gettime(CLOCK_MONOTONIC, &now);
            // Another step may not fit
            seconds = ((double)(now.tv_sec - start_time.tv_sec) + (double)(now.tv_nsec - start_time.tv_nsec) * 1e-9) * (step_count + 1) / step_count;
        }
        task.step_count = step_count;
    }
    computeChargeMoments(simulation, simulation->time + 0.5 * simulation->slope_lead, SHOWN_MOMENTS);
    computeBatteryFactors(simulation, simulation->time, &simulation->battery_factors);
    computeBatteryFactors(simulation, simulation->time + 0.5 * simulation->slope_lead, &simulation->shown_battery_factors);
    findRowCharges(nullptr, 0, 1, simulation, SHOWN_MOMENTS, 1);
    return task.step_count;
}

int simulationAdvance(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds) {
    if (simulation->switches == 0) return advanceSteps(simulation, pool, thread_count, time_step, max_step_count, max_seconds);
    // The switches that change by themselves do it between two steps, the closest ones
    struct timespec start_time, now;
    clock_gettime(CLOCK_MONOTONIC, &start_time);
    int step_count = 0;
    for (double seconds = 0.0; step_count == 0 || (step_count < max_step_count && seconds < max_seconds);) {
        int wanted_count = max_step_count - step_count;
        for (int i = 0; i < MAX_SHAPES; i++) {
            if (!(simulation->switches >> i & 1)) continue;
            double steps_left = (simulation->switch_times[i] - simulation->time) / time_step;
            if (steps_left < 0.5) {
                simulationSetSwitch(simulation, i, !(simulation->closed_switches >> i & 1));
                simulation->switch_times[i] = steps_left = INFINITY;
            }
            if (steps_left < wanted_count) wanted_count = (int)ceil(steps_left - 0.5 + 1e-9);
        }
        if (wanted_count < 1) wanted_count = 1;
        const int done_count = advanceSteps(simulation, pool, thread_count, time_step, wanted_count, max_seconds - seconds);
        step_count += done_count;
        if (done_count < wanted_count) break;
        clock_gettime(CLOCK_MONOTONIC, &now);
        seconds = (double)(now.tv_sec - start_time.tv_sec) + (double)(now.tv_nsec - start_time.tv_nsec) * 1e-9;
    }
    return step_count;
}

// ---- What can be shown ----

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
    float* vectors; // the electric field or the current. If it isn't null only this is written
    bool is_displacement; // instead of the electric field
    // The parts of QUANTITY_WORK: the heat, or others with other shares, or the work on the charges. They can be added to what averages has
    bool is_heat, is_added, is_subtracted;
    float shares[2];
};

int simulationShownCharges(const Simulation* simulation, StillCharge* charges) {
    for (int i = 0; i < simulation->still_charge_count; i++) charges[i] = simulation->still_charges[i];
    for (int i = 0; i < simulation->charge_count; i++) {
        const Charge* charge = &simulation->charges[i];
        Vector2 velocity;
        const Vector2 position = simulationChargePosition(simulation, charge, simulation->time, &velocity);
        charges[simulation->still_charge_count + i] = {position, charge->radius, charge->charge * simulationChargePresence(simulation, position)};
    }
    return simulation->still_charge_count + simulation->charge_count;
}

void simulationFaceFluxes(const Simulation* simulation, float* left, float* bottom) {
    const int n = simulation->cells_per_side;
    memset(left, 0, (size_t)n * n * sizeof(float));
    memset(bottom, 0, (size_t)n * n * sizeof(float));
    for (int row = 0; row < n; row++) {
        const int first_cell = simulationCell(simulation, 0, row), grid_row = row + simulation->first_row + 1;
        float *row_left = left + (size_t)row * n, *row_bottom = bottom + (size_t)row * n;
        for (int i = simulation->row_first_run[grid_row]; i < simulation->row_end_run[grid_row]; i++) {
            const RegularRun* run = &simulation->regular_runs[i];
            const float flux = (float)(simulation->mass[run->first_cell] * (double)run->coefficient / simulation->regular_coefficient);
            for (int j = run->first_cell - first_cell; j < run->first_cell - first_cell + run->cell_count; j++) row_left[j] = row_bottom[j] = flux;
        }
        for (int i = simulation->row_first_irregular[grid_row]; i < simulation->row_end_irregular[grid_row]; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            const double scale = simulation->mass[irregular->cell] / simulation->regular_coefficient;
            const Real *neighbors = irregular->neighbor_coefficients, *corners = irregular->corner_coefficients;
            const int column = irregular->cell - first_cell;
            row_left[column] = (float)(scale * fmax((double)neighbors[EDGE_LEFT] + 0.5 * ((double)corners[0] + (double)corners[2]), 0.0));
            row_bottom[column] = (float)(scale * fmax((double)neighbors[EDGE_BOTTOM] + 0.5 * ((double)corners[0] + (double)corners[1]), 0.0));
        }
    }
    for (int i = 0; i < simulation->square_count; i++) {
        // Half of each side is in the next square
        const ConductingSquare* square = &simulation->squares[i];
        const int row = square->row - simulation->first_row - 1, column = square->column - simulation->first_column - 1, below = row > 0 ? row - 1 : n - 1, before = column > 0 ? column - 1 : n - 1;
        float* const faces[4] = {left + (size_t)below * n + column, left + (size_t)row * n + column, bottom + (size_t)row * n + before, bottom + (size_t)row * n + column};
        for (int side = 0; side < 4; side++) *faces[side] += (float)(0.5 / (square->parts[side] / square->stiffness[0] + (1.0 - square->parts[side]) / square->stiffness[1]));
    }
}

void simulationReadSlopes(const Simulation* simulation, int row, float* left, float* bottom) {
    const int n = simulation->cells_per_side, rows = simulation->rows, first_column = simulation->first_column;
    if (simulation->is_periodic[1]) row = row < 1 ? row + n : row > n ? row - n : row;
    memset(left, 0, (n + 2) * sizeof(float));
    memset(bottom, 0, (n + 2) * sizeof(float));
    if (row < 1 || row > rows) return;
    const size_t stride = simulation->stride, row_start = row * stride + first_column, below = simulation->is_periodic[1] && row == 1 ? rows * stride + first_column : row_start - stride;
    const Real *v = simulation->fields.velocity + row_start, *lower_v = simulation->fields.velocity + below, lead = (Real)simulation->slope_lead;
    const Real *left_slopes = simulation->slopes[0] + row_start, *bottom_slopes = simulation->slopes[1] + row_start;
    for (int i = 1; i <= n + 1; i++) left[i] = (float)(left_slopes[i] - lead * (v[i] - v[i - 1]));
    for (int i = 0; i <= n + 1; i++) bottom[i] = (float)(bottom_slopes[i] - lead * (v[i] - lower_v[i]));
    if (simulation->slope_lead != 0.0) addCurrents(simulation, simulation->charge_moments + (size_t)SHOWN_MOMENTS * simulation->charge_count, -simulation->slope_lead, row, first_column, first_column + n + 1, left - first_column, bottom - first_column);
    for (int axis = 0; axis < 2 && simulation->has_conductors && simulation->slope_lead != 0.0; axis++) {
        float* values = (axis == 0 ? left : bottom) - (ptrdiff_t)row_start;
        for (int i = simulation->row_first_conducting_run[axis][row]; i < simulation->row_first_conducting_run[axis][row + 1]; i++) {
            const ConductingRun* run = &simulation->conducting_runs[axis][i];
            const ConductingRunStep* step = &simulation->conducting_run_steps[CONDUCTOR_SHOWN][axis][i];
            const int first = run->first_face > (int)row_start ? run->first_face : (int)row_start, end = run->first_face + run->face_count < (int)row_start + n + 2 ? run->first_face + run->face_count : (int)row_start + n + 2;
            for (int face = first; face < end; face++) values[face] = (float)step->after * (values[face] + (float)((step->before - 1) * simulation->slopes[axis][face] + step->added * simulation->shown_battery_factors.values[run->medium]));
            // The first column is a copy of the last one
            if (simulation->is_periodic[0] && end == (int)row_start + n + 2) values[row_start] = values[row_start + n];
        }
    }
    for (int i = 0; i <= n + 1 && simulation->static_slopes[0]; i++) {
        left[i] += (float)simulation->static_slopes[0][row_start + i];
        bottom[i] += (float)simulation->static_slopes[1][row_start + i];
    }
}

// The same for the conducting squares that touch a row of cells, one after the other. For each one: the cell of the row that it touches, its energy
// for each unit of c^2, and the electric field in the side where the center of the cell is, as its slope multiplied by the stiffness
struct ShownSquareCell {
    int cell;
    double energy;
    Vector2 flux;
    double heat; // see ShownSlopes.shares
    double side_heats[2];
    const ConductingSquare* square;
};

static void shownSquareState(const Simulation* simulation, int index, Real state[3]) {
    for (int i = 0; i < 3; i++) state[i] = simulation->square_states[index][i];
    if (simulation->slope_lead != 0.0) advanceSquare(simulation, simulation->charge_moments + (size_t)SHOWN_MOMENTS * simulation->charge_count, &simulation->shown_battery_factors, CONDUCTOR_SHOWN, index, state, state);
    for (int i = 0; i < 3; i++) state[i] += simulation->static_square_states[index][i];
}

static bool nextShownSquareCell(const Simulation* simulation, int row, const float shares[2], int* next, ShownSquareCell* result) {
    const int upper_row = simulation->is_periodic[1] && row == simulation->rows ? 1 : row + 1;
    const int lower_count = 2 * (simulation->row_first_square[row + 1] - simulation->row_first_square[row]), upper_count = 2 * (simulation->row_first_square[upper_row + 1] - simulation->row_first_square[upper_row]);
    if (*next >= lower_count + upper_count) return false;
    const bool is_lower = *next < lower_count;
    const int place = is_lower ? *next : *next - lower_count, index = simulation->row_first_square[is_lower ? row : upper_row] + place / 2, corner = (is_lower ? 2 : 0) + place % 2;
    const ConductingSquare* square = &simulation->squares[index];
    Real state[3];
    shownSquareState(simulation, index, state);
    const int side = square->corner_sides[corner];
    const double along = square->stiffness[side] * (double)state[side], across = (double)state[2];
    result->cell = simulation->square_forces[index].corners[corner];
    result->flux = {across * square->normal.x - along * square->normal.y, across * square->normal.y + along * square->normal.x};
    result->energy = result->heat = 0.0;
    result->square = square;
    for (int i = 0; i < 2; i++) {
        const double energy = 0.5 * ((square->weights[i] * (double)state[i] + 2.0 * square->mixed[i] * across) * (double)state[i] + square->along[i] * across * across);
        result->energy += energy;
        const double push_share = (double)shares[1] * (double)simulation->battery_factors.values[square->media[i]];
        const double first = (double)shares[0] * (double)state[i] + push_share * square->pushes[i][0], second = (double)shares[0] * across + push_share * square->pushes[i][1];
        result->side_heats[i] = square->rates[i] * ((square->weights[i] * first + 2.0 * square->mixed[i] * second) * first + square->along[i] * second * second);
        result->heat += result->side_heats[i];
    }
    (*next)++;
    return true;
}

// The slopes around the cells of a row, that move up with it
struct ShownSlopes {
    float* values[3][2];
    int row; // 0 before the first one
    // They are multiplied so that what would be the electric energy is conductivity * (shares[0] * E + shares[1] * electromotive_field)^2. With 1 and 1 it is the heat, and the rest
    // of what the currents exchange is the difference between two of them
    bool is_heat;
    float shares[2];
    const float *left_below, *left, *left_above, *bottom, *top;
};

static void initializeShownSlopes(ShownSlopes* slopes, const Simulation* simulation, int thread_index) {
    slopes->is_heat = false;
    slopes->shares[0] = slopes->shares[1] = 1.0f;
    const size_t stride = threadRowStride(simulation);
    for (int i = 0; i < 6; i++) slopes->values[i / 2][i % 2] = (float*)(simulation->thread_rows + ((size_t)thread_index * THREAD_ROWS + i) * stride);
    slopes->row = 0;
}

static void moveShownSlopes(ShownSlopes* slopes, const Simulation* simulation, int row) {
    // Row i goes in the values i % 3
    for (int i = slopes->row == row - 1 && slopes->row > 0 ? row + 1 : row - 1; i <= row + 1; i++) {
        simulationReadSlopes(simulation, i, slopes->values[i % 3][0], slopes->values[i % 3][1]);
        for (int axis = 0; axis < 2 && slopes->is_heat; axis++) {
            float* values = slopes->values[i % 3][axis];
            const int grid_row = simulation->is_periodic[1] ? (i + simulation->rows - 1) % simulation->rows + 1 : i, n = simulation->cells_per_side;
            int next = 0;
            for (int j = simulation->row_first_conducting_run[axis][grid_row]; j < simulation->row_first_conducting_run[axis][grid_row + 1]; j++) {
                const ConductingRun* run = &simulation->conducting_runs[axis][j];
                const int start = run->first_face - grid_row * simulation->stride - simulation->first_column, first = start > next ? start : next, end = start + run->face_count < n + 2 ? start + run->face_count : n + 2;
                for (; next < first && next < n + 2; next++) values[next] = 0.0f;
                const float factor = sqrtf(2.0f * (float)run->rate), added = -slopes->shares[1] * (float)(run->target * simulation->battery_factors.values[run->medium]);
                for (; next < end; next++) values[next] = (slopes->shares[0] * values[next] + added) * factor;
            }
            for (; next < n + 2; next++) values[next] = 0.0f;
        }
    }
    slopes->row = row;
    slopes->left_below = slopes->values[(row + 2) % 3][0];
    slopes->left = slopes->values[row % 3][0];
    slopes->left_above = slopes->values[(row + 1) % 3][0];
    slopes->bottom = slopes->values[row % 3][1];
    slopes->top = slopes->values[(row + 1) % 3][1];
}

// In a row of cells that starts at (x, y) from the center of the charge. Each exponential is the one of the previous cell multiplied by a ratio, that is also
// multiplied by another one each time
static inline __attribute__((always_inline)) void subtractOwnWorkOfCells(const OwnField* own, double x, double y, double density, int count, const Real* __restrict centers, const uint8_t* __restrict has_fluid, float* __restrict values) {
    typedef double Nodes __attribute__((vector_size(OWN_FIELD_NODES * sizeof(double))));
    Nodes powers, ratios, ratio_changes;
    for (int i = 0; i < OWN_FIELD_NODES; i++) {
        const double* squares = own->squares[i];
        powers[i] = own->weights[i] * exp(-(squares[0] * x * x + 2.0 * squares[1] * x * y + squares[2] * y * y));
        ratios[i] = exp(-(squares[0] * (2.0 * x + 1.0) + 2.0 * squares[1] * y));
        ratio_changes[i] = own->ratio_changes[i];
    }
    const double first_along = x * own->direction.x + y * own->direction.y;
    for (int i = 0; i < count; i++) {
        const double sum = (powers[0] + powers[1]) + (powers[2] + powers[3]);
        powers *= ratios;
        ratios *= ratio_changes;
        if (has_fluid[i]) values[i] -= (float)(density * centers[i] * (first_along + i * own->direction.x) * sum);
    }
}

static void subtractOwnWork(const OwnField* own, double x, double y, double density, int count, const Real* centers, const uint8_t* has_fluid, float* values) {
    subtractOwnWorkOfCells(own, x, y, density, count, centers, has_fluid, values);
}

__attribute__((target("avx2"))) static void subtractOwnWorkAvx2(const OwnField* own, double x, double y, double density, int count, const Real* centers, const uint8_t* has_fluid, float* values) {
    subtractOwnWorkOfCells(own, x, y, density, count, centers, has_fluid, values);
}

static void writeQuantityTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    ShownSlopes slopes;
    WriteQuantityTask* task = (WriteQuantityTask*)data;
    const Simulation* simulation = task->simulation;
    initializeShownSlopes(&slopes, simulation, thread_index);
    const int vertices_per_side = task->vertices_per_side, n = simulation->cells_per_side, stride = simulation->stride;
    slopes.is_heat = task->is_heat;
    memcpy(slopes.shares, task->shares, sizeof(slopes.shares));
    const int cells_per_vertex = n / vertices_per_side, first_column = simulation->first_column;
    const int first_row = vertices_per_side * thread_index / thread_count, last_row = vertices_per_side * (thread_index + 1) / thread_count;
    float max_value = 0.0f;
    float sums[MAX_CELLS_PER_SIDE], values[MAX_CELLS_PER_SIDE + 2], horizontal[MAX_CELLS_PER_SIDE + 2], vertical[MAX_CELLS_PER_SIDE + 2];
    int counts[MAX_CELLS_PER_SIDE]; // the stack of the threads is small, see threadPoolInitialize
    for (int row = first_row; row < last_row; row++) {
        float* field = task->vectors ? task->vectors + 2 * (size_t)row * vertices_per_side : nullptr;
        if (field) memset(field, 0, 2 * vertices_per_side * sizeof(float));
        memset(sums, 0, vertices_per_side * sizeof(float));
        memset(counts, 0, vertices_per_side * sizeof(int));
        for (int domain_row = row * cells_per_vertex + 1; domain_row <= (row + 1) * cells_per_vertex; domain_row++) {
            const int grid_row = domain_row + simulation->first_row, first_cell = grid_row * stride + first_column; // the columns start at 1
            const Real* wave = simulationWave(simulation) + first_cell;
            const uint8_t* has_fluid = simulation->has_fluid + first_cell;
            const uint8_t* center_is_solid = simulation->center_is_solid + first_cell;
            const bool is_work_on_charges = task->quantity == QUANTITY_WORK && !task->is_heat, is_current = task->quantity == QUANTITY_CURRENT, is_charge = task->quantity == QUANTITY_CHARGE;
            const bool is_electric = task->quantity == QUANTITY_ELECTRIC_FIELD || is_current || is_work_on_charges;
            const bool is_energy = task->quantity == QUANTITY_ENERGY || task->quantity == QUANTITY_AVERAGE_ENERGY || task->is_heat;
            if (is_energy || is_electric) {
                // Half of the energy of each flux belongs to each of its two cells. What is
                // stored in the boundaries is not included
                // The electric field is the slope turned by 90 degrees, multiplied by c / epsilon
                const Real* v = simulation->fields.velocity + first_cell;
                const float field_factor = (float)(0.5 / sqrt(simulation->regular_coefficient));
                const double* mass = simulation->mass + first_cell;
                moveShownSlopes(&slopes, simulation, grid_row);
                const float *left = slopes.left, *bottom = slopes.bottom, *top = slopes.top;
                for (int j = simulation->row_first_run[grid_row]; j < simulation->row_end_run[grid_row]; j++) {
                    const RegularRun* run = &simulation->regular_runs[j];
                    const int first = run->first_cell - first_cell;
                    const float density = (float)mass[first], magnetic_part = task->is_heat ? 0.0f : 1.0f, coefficient = 0.5f * (float)run->coefficient, field_coefficient = field_factor * (task->is_displacement ? (float)simulation->regular_coefficient : density * (float)run->coefficient);
                    const int last = first + run->cell_count - 1;
                    for (int i = first; i <= last; i++) {
                        const float velocity = (float)v[i];
                        horizontal[i] = field_coefficient * (top[i] + bottom[i]);
                        vertical[i] = -field_coefficient * (left[i + 1] + left[i]);
                        values[i] = is_electric ? sqrtf(horizontal[i] * horizontal[i] + vertical[i] * vertical[i])
                                                : 0.5f * density * (magnetic_part * velocity * velocity + coefficient * (left[i] * left[i] + left[i + 1] * left[i + 1] + bottom[i] * bottom[i] + top[i] * top[i]));
                    }
                }
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const int i = irregular->cell - first_cell;
                    const double differences[4] = {-left[i], left[i + 1], -bottom[i], top[i]};
                    double corner_differences[4], sum = 0.0;
                    cornerSlopes(corner_differences, slopes.left_below, left, slopes.left_above, bottom, top, i);
                    for (int k = 0; k < 4; k++) sum += irregular->neighbor_coefficients[k] * differences[k] * differences[k] + irregular->corner_coefficients[k] * corner_differences[k] * corner_differences[k];
                    if (is_electric) {
                        const Real *fluxes = irregular->neighbor_coefficients, *corner_fluxes = irregular->corner_coefficients;
                        double slope[2];
                        const bool has_corners = irregular->has_squares || corner_fluxes[0] != 0 || corner_fluxes[1] != 0 || corner_fluxes[2] != 0 || corner_fluxes[3] != 0;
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
                    values[i] = (float)fmax((task->is_heat ? 0.0 : 0.5 * density * v[i] * v[i]) + 0.25 * mass[i] * sum, 0.0);
                }
                ShownSquareCell part;
                for (int next = 0; simulation->has_conductors && nextShownSquareCell(simulation, grid_row, slopes.shares, &next, &part);) {
                    const int i = part.cell - first_cell;
                    if (is_energy) values[i] += (float)(0.25 * simulation->regular_coefficient * (task->is_heat ? part.heat : part.energy));
                    if (!is_electric) continue;
                    horizontal[i] += (float)(0.5 * field_factor * simulation->regular_coefficient * part.flux.y);
                    vertical[i] -= (float)(0.5 * field_factor * simulation->regular_coefficient * part.flux.x);
                    values[i] = hypotf(horizontal[i], vertical[i]);
                }
            }
            if (task->is_displacement) {
                // The ones of the runs have it already
                for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
                    const IrregularCell* irregular = &simulation->irregular_cells[j];
                    const int i = irregular->cell - first_cell;
                    if (i < 1 || i > n) continue;
                    const int conductor = simulation->has_conductors ? simulation->conductor_cells[(size_t)(domain_row - 1) * n + i - 1] : 0;
                    const Real* fluxes = irregular->neighbor_coefficients;
                    const double highest = fmax(fmax(fluxes[0], fluxes[1]), fmax(fluxes[2], fluxes[3]));
                    const double stiffness = conductor ? simulation->conductor_rates[conductor] / simulation->conductivities[conductor] : highest > 0.0 ? simulation->mass[irregular->cell] * highest / simulation->regular_coefficient : 1.0;
                    horizontal[i] /= (float)stiffness;
                    vertical[i] /= (float)stiffness;
                }
            }
            if (is_charge) {
                // Around each corner of the grid, and each cell has the mean of its four. The ones with a surface or a solid have none, NaN
                moveShownSlopes(&slopes, simulation, grid_row);
                const float charge_factor = (float)(sqrt(simulation->regular_coefficient) / simulation->cell_size);
                for (int side = 0; side < 2; side++) {
                    float* corners = side ? vertical : horizontal;
                    const int upper_row = domain_row + side == n + 1 && simulation->is_periodic[1] ? 1 : domain_row + side, lower_row = upper_row == 1 && simulation->is_periodic[1] ? n : upper_row - 1;
                    const float *left_below = side ? slopes.left : slopes.left_below, *left = side ? slopes.left_above : slopes.left, *bottom = side ? slopes.top : slopes.bottom;
                    for (int i = 1; i <= n + 1; i++) {
                        const int right_column = i == n + 1 && simulation->is_periodic[0] ? 1 : i, left_column = right_column == 1 && simulation->is_periodic[0] ? n : right_column - 1;
                        corners[i] = NAN;
                        if (lower_row < 1 || upper_row > n || left_column < 1 || right_column > n) continue;
                        const int cells[4] = {simulationCell(simulation, left_column - 1, lower_row - 1), simulationCell(simulation, right_column - 1, lower_row - 1), simulationCell(simulation, left_column - 1, upper_row - 1), simulationCell(simulation, right_column - 1, upper_row - 1)};
                        bool is_inside = true;
                        for (int cell : cells) is_inside = is_inside && simulation->has_fluid[cell] && !simulation->center_is_solid[cell];
                        if (is_inside && simulation->has_conductors) {
                            const uint8_t *lower = simulation->conductor_cells + (size_t)(lower_row - 1) * n - 1, *upper = simulation->conductor_cells + (size_t)(upper_row - 1) * n - 1;
                            is_inside = lower[left_column] == lower[right_column] && lower[left_column] == upper[left_column] && lower[left_column] == upper[right_column];
                        }
                        if (is_inside) corners[i] = charge_factor * ((left_below[i] - left[i]) + (bottom[i] - bottom[i - 1]));
                    }
                    for (int j = simulation->has_conductors ? simulation->row_first_square[upper_row + simulation->first_row] : 0; simulation->has_conductors && j < simulation->row_first_square[upper_row + simulation->first_row + 1]; j++) {
                        const int column = simulation->squares[j].column - first_column;
                        corners[column] = NAN;
                        if (column == 1) corners[n + 1] = NAN;
                    }
                }
                for (int i = 1; i <= n; i++) {
                    const float cell_corners[4] = {horizontal[i], horizontal[i + 1], vertical[i], vertical[i + 1]};
                    float sum = 0.0f;
                    int count = 0;
                    for (float corner : cell_corners) {
                        if (!isnan(corner)) sum += corner, count++;
                    }
                    values[i] = count > 0 ? sum / (float)count : 0.0f;
                }
            }
            if (is_current) {
                const uint8_t* conductors = simulation->has_conductors ? simulation->conductor_cells + (size_t)(domain_row - 1) * n - 1 : nullptr;
                for (int i = 1; i <= n; i++) {
                    const float conductivity = conductors && has_fluid[i] ? (float)simulation->conductivities[conductors[i]] : 0.0f;
                    const double battery_factor = conductivity > 0.0f ? (double)simulation->battery_factors.values[conductors[i]] : 0.0;
                    const Vector2 electromotive = conductivity > 0.0f ? Vector2{battery_factor * simulation->electromotive_fields[conductors[i]].x, battery_factor * simulation->electromotive_fields[conductors[i]].y} : Vector2{};
                    horizontal[i] = conductivity > 0.0f ? conductivity * (horizontal[i] + (float)electromotive.x) : 0.0f;
                    vertical[i] = conductivity > 0.0f ? conductivity * (vertical[i] + (float)electromotive.y) : 0.0f;
                }
            }
            if (is_work_on_charges || is_current) {
                memset(values, 0, sizeof(values));
                for (int k = 0; k < simulation->charge_count; k++) {
                    const ChargeMoment* charge = &simulation->charge_moments[(size_t)WORK_MOMENTS * simulation->charge_count + k];
                    const int last_image = simulation->is_periodic[1] ? 1 : 0;
                    for (int rows_away = -last_image, j = grid_row - charge->first_row + last_image * n; j >= 0 && rows_away <= last_image; rows_away++, j -= n) {
                        if (j >= charge->count) continue;
                        // Its push is the current turned
                        const double factor = sqrt(simulation->regular_coefficient) * charge->row_centers[j];
                        const float current_x = (float)(-factor * charge->push.y), current_y = (float)(factor * charge->push.x);
                        for (int columns_away = simulation->is_periodic[0] ? -1 : 0; columns_away <= (simulation->is_periodic[0] ? 1 : 0); columns_away++) {
                            const int start = charge->first_column - first_column + columns_away * n, low = start > 1 ? start : 1, high = start + charge->count - 1 < n ? start + charge->count - 1 : n;
                            for (int i = low; i <= high && is_current; i++) {
                                horizontal[i] += (float)charge->column_centers[i - start] * current_x;
                                vertical[i] += (float)charge->column_centers[i - start] * current_y;
                            }
                            for (int i = low; i <= high && is_work_on_charges; i++) {
                                if (has_fluid[i]) values[i] += (float)charge->column_centers[i - start] * (current_x * horizontal[i] + current_y * vertical[i]);
                            }
                            const OwnField* own = &simulation->own_fields[k];
                            if (!is_work_on_charges || own->factor == 0.0 || low > high) continue;
                            const double x = low + first_column - columns_away * n - own->column, y = grid_row - rows_away * n - own->row, density = charge->strength * charge->row_centers[j] * own->factor;
                            (simulation->uses_avx2 ? subtractOwnWorkAvx2 : subtractOwnWork)(own, x, y, density, high - low + 1, charge->column_centers + low - start, has_fluid + low, values + low);
                        }
                    }
                }
                for (int i = 1; i <= n && is_current; i++) values[i] = sqrtf(horizontal[i] * horizontal[i] + vertical[i] * vertical[i]);
            }
            for (int column = 0, i = 1; column < vertices_per_side; column++) {
                for (int j = 0; j < cells_per_vertex; j++, i++) {
                    if (!has_fluid[i] || center_is_solid[i]) continue;
                    sums[column] += is_energy || is_electric || is_charge ? values[i] : (float)(wave[i] * wave[i]);
                    counts[column]++;
                    if (field) field[2 * column] += horizontal[i], field[2 * column + 1] += vertical[i];
                }
            }
        }
        for (int column = 0; field && column < vertices_per_side; column++) {
            const float factor = 2 * counts[column] < cells_per_vertex * cells_per_vertex ? 0.0f : 1.0f / (float)counts[column];
            field[2 * column] *= factor;
            field[2 * column + 1] *= factor;
            max_value = fmaxf(max_value, hypotf(field[2 * column], field[2 * column + 1]));
        }
        if (field) continue;
        float* averages = task->averages + (size_t)row * vertices_per_side;
        float* vertices = task->vertices + (size_t)row * vertices_per_side;
        for (int column = 0; column < vertices_per_side; column++) {
            const bool is_solid = 2 * counts[column] < cells_per_vertex * cells_per_vertex;
            float value = is_solid ? 0.0f : sums[column] / (float)counts[column];
            if (task->is_added && !is_solid) value = averages[column] + (task->is_subtracted ? -value : value);
            if (task->quantity == QUANTITY_ENERGY || task->quantity == QUANTITY_ELECTRIC_FIELD || task->quantity == QUANTITY_CURRENT || task->quantity == QUANTITY_WORK || task->quantity == QUANTITY_CHARGE) {
                averages[column] = value;
            } else {
                if (task->average_weight < 1.0f) value = averages[column] + task->average_weight * (value - averages[column]);
                averages[column] = value;
                if (task->quantity == QUANTITY_AVERAGE_AMPLITUDE) value = sqrtf(2.0f * value);
            }
            max_value = !is_solid && fabsf(value) > max_value ? fabsf(value) : max_value;
            vertices[column] = is_solid ? task->solid_value : value;
        }
    }
    task->max_values[thread_index] = max_value;
}

float simulationWriteQuantity(const Simulation* simulation, ThreadPool* pool, int thread_count, Quantity quantity, float* averages, float average_weight,
                              float* vertices, int vertices_per_side, float solid_value) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (quantity == QUANTITY_WORK || quantity == QUANTITY_CURRENT) computeChargeMoments(simulation, simulation->time, WORK_MOMENTS);
    if (quantity == QUANTITY_WORK) computeOwnFields(simulation);
    WriteQuantityTask task = {simulation, quantity, averages, average_weight, vertices, vertices_per_side, solid_value, {}, nullptr, false, quantity == QUANTITY_WORK && simulation->has_conductors, false, false, {1.0f, 1.0f}};
    // Without batteries E * J is the heat. With them, (E + e) * E = (E + e / 2)^2 - (e / 2)^2
    const bool has_batteries = task.is_heat && simulation->has_batteries;
    if (has_batteries) task.shares[1] = 0.5f;
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
    if (has_batteries) {
        task.shares[0] = 0.0f;
        task.is_added = task.is_subtracted = true;
        threadPoolRun(pool, thread_count, writeQuantityTask, &task);
    }
    if (task.is_heat && simulation->charge_count > 0) {
        task.is_heat = task.is_subtracted = false;
        task.is_added = true;
        threadPoolRun(pool, thread_count, writeQuantityTask, &task);
    }
    float max_value = 0.0f;
    for (float value : task.max_values) max_value = fmaxf(max_value, value);
    return max_value;
}

void simulationElectricField(const Simulation* simulation, ThreadPool* pool, int thread_count, float* electric_field, int vertices_per_side) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    WriteQuantityTask task = {simulation, QUANTITY_ELECTRIC_FIELD, nullptr, 1.0f, nullptr, vertices_per_side, 0.0f, {}, electric_field, false, false, false, false, {}};
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
}

void simulationCurrent(const Simulation* simulation, ThreadPool* pool, int thread_count, float* current, int vertices_per_side) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    computeChargeMoments(simulation, simulation->time, WORK_MOMENTS);
    WriteQuantityTask task = {simulation, QUANTITY_CURRENT, nullptr, 1.0f, nullptr, vertices_per_side, 0.0f, {}, current, false, false, false, false, {}};
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
}

float simulationDisplacement(const Simulation* simulation, ThreadPool* pool, int thread_count, float* displacement, int vertices_per_side) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    WriteQuantityTask task = {simulation, QUANTITY_ELECTRIC_FIELD, nullptr, 1.0f, nullptr, vertices_per_side, 0.0f, {}, displacement, true, false, false, false, {}};
    threadPoolRun(pool, thread_count, writeQuantityTask, &task);
    float max_value = 0.0f;
    for (float value : task.max_values) max_value = fmaxf(max_value, value);
    return max_value;
}

struct SquareChargesTask {
    Simulation* simulation;
    int next_row;
};

static void squareChargesTask(ThreadPool*, int thread_index, int, void* data) {
    SquareChargesTask* task = (SquareChargesTask*)data;
    Simulation* simulation = task->simulation;
    const float charge_scale = (float)(sqrt(simulation->regular_coefficient) * simulation->cell_size);
    ShownSlopes slopes;
    initializeShownSlopes(&slopes, simulation, thread_index);
    int first_row, last_row;
    while (threadPoolNextItems(&task->next_row, simulation->cells_per_side, TILE_CELLS, &first_row, &last_row)) {
        for (int grid_row = simulation->first_row + first_row + 1; grid_row <= simulation->first_row + last_row; grid_row++) {
            const int first = simulation->row_first_square[grid_row], end = simulation->row_first_square[grid_row + 1];
            if (first == end) continue;
            moveShownSlopes(&slopes, simulation, grid_row);
            for (int i = first; i < end; i++) {
                const int column = simulation->squares[i].column - simulation->first_column;
                simulation->square_charges[i] = charge_scale * ((slopes.left_below[column] - slopes.left[column]) + (slopes.bottom[column] - slopes.bottom[column - 1]));
            }
        }
    }
}

void simulationUpdateSquareCharges(Simulation* simulation, ThreadPool* pool, int thread_count) {
    if (!simulation->has_conductors) return;
    SquareChargesTask task = {simulation, 0};
    threadPoolRun(pool, thread_count < simulation->max_thread_count ? thread_count : simulation->max_thread_count, squareChargesTask, &task);
}

float simulationConductorSurfaceCharge(const Simulation* simulation, const float* densities, int vertices_per_side, Vector2 point, Vector2 normal) {
    if (!simulation->has_conductors || !(fabs(point.x) <= 1.0) || !(fabs(point.y) <= 1.0)) return NAN;
    const int n = simulation->cells_per_side;
    const auto wrapped = [=](double place, int axis) { return simulation->is_periodic[axis] ? place - 2.0 * floor(0.5 * (place + 1.0)) : place; };
    // The normal towards what conducts more, to leave out the other side of something thin
    double rates[2];
    for (int side = 0; side < 2; side++) {
        const double distance = (side ? 1.0 : -1.0) * simulation->cell_size, x = wrapped(point.x + distance * normal.x, 0), y = wrapped(point.y + distance * normal.y, 1);
        const int column = (int)fmin(fmax((x + 1.0) * 0.5 * n, 0.0), n - 1.0), row = (int)fmin(fmax((y + 1.0) * 0.5 * n, 0.0), n - 1.0);
        rates[side] = simulation->conductor_rates[simulation->conductor_cells[(size_t)row * n + column]];
    }
    if (rates[0] > rates[1]) normal = {-normal.x, -normal.y};
    // The charge and the length of the squares, with the same weights along the surface. So it has no effect how the surface divides them
    const double width = 2.0, x = (point.x + 1.0) * 0.5 * n, y = (point.y + 1.0) * 0.5 * n; // in cells
    const int reach = 6;
    double charge = 0.0, length = 0.0, weight_sum = 0.0;
    bool is_surface = false;
    for (int row_index = (int)ceil(y - reach); row_index <= (int)floor(y + reach); row_index++) {
        const int row = simulation->is_periodic[1] ? (row_index + n) % n : row_index;
        if (row < 0 || row >= n) continue;
        const int grid_row = row + simulation->first_row + 1, end = simulation->row_first_square[grid_row + 1];
        for (int image = simulation->is_periodic[0] ? -1 : 0; image <= (simulation->is_periodic[0] ? 1 : 0); image++) {
            const double first_column = x - reach - image * n;
            int low = simulation->row_first_square[grid_row], high = end;
            while (low < high) {
                const int middle = (low + high) / 2;
                if (simulation->squares[middle].column - simulation->first_column - 1 < first_column) low = middle + 1;
                else high = middle;
            }
            for (int i = low; i < end; i++) {
                const ConductingSquare* square = &simulation->squares[i];
                const double distance_x = square->column - simulation->first_column - 1 + image * n - x, distance_y = row_index - y;
                if (distance_x > reach) break;
                const double direction = (square->rates[0] > square->rates[1] ? 1.0 : -1.0) * (square->normal.x * normal.x + square->normal.y * normal.y);
                if (rates[0] != rates[1] && direction < 0.5) continue;
                const double weight = exp(-(distance_x * distance_x + distance_y * distance_y) / (2.0 * width * width));
                charge += weight * simulation->square_charges[i];
                length += weight * simulation->square_lengths[i];
                weight_sum += weight;
                is_surface = is_surface || (fabs(distance_x) <= 1.0 && fabs(distance_y) <= 1.0);
            }
        }
    }
    if (!is_surface || length == 0.0) return NAN;
    double density = 0.0;
    for (int side = 0; side < 2; side++) {
        const double distance = (side ? 4.0 : -4.0) / vertices_per_side, side_x = wrapped(point.x + distance * normal.x, 0), side_y = wrapped(point.y + distance * normal.y, 1);
        const int column = (int)fmin(fmax((side_x + 1.0) * 0.5 * vertices_per_side, 0.0), vertices_per_side - 1.0), row = (int)fmin(fmax((side_y + 1.0) * 0.5 * vertices_per_side, 0.0), vertices_per_side - 1.0);
        density += 0.5 * densities[(size_t)row * vertices_per_side + column];
    }
    return (float)((charge - weight_sum * density * simulation->cell_size * simulation->cell_size) / length);
}

float simulationSolidSurfaceCharge(const Simulation* simulation, const float* displacement, int vertices_per_side, Vector2 point, Vector2 normal) {
    if (!(fabs(point.x) <= 1.0) || !(fabs(point.y) <= 1.0)) return NAN;
    const int n = simulation->cells_per_side;
    const double size = 2.0 / vertices_per_side;
    double across[2] = {}; // at each side
    bool has_fluid[2] = {};
    for (int side = 0; side < 2; side++) {
        // Far enough for the cells of the surface not to count, and from three places, with a parabola, to what there would be in it. With less if there is something else so close
        double values[3];
        int media[3];
        int count = 0;
        for (; count < 3; count++) {
            const double distance = (side ? 2.0 : -2.0) * (count + 1) * size;
            double place[2] = {point.x + distance * normal.x, point.y + distance * normal.y};
            for (int axis = 0; axis < 2; axis++) {
                if (simulation->is_periodic[axis]) place[axis] -= 2.0 * floor(0.5 * (place[axis] + 1.0));
            }
            if (!(fabs(place[0]) < 1.0) || !(fabs(place[1]) < 1.0)) break;
            const int cell_column = (int)fmin((place[0] + 1.0) * 0.5 * n, n - 1.0), cell_row = (int)fmin((place[1] + 1.0) * 0.5 * n, n - 1.0), cell = simulationCell(simulation, cell_column, cell_row);
            if (!simulation->has_fluid[cell] || simulation->center_is_solid[cell]) break;
            media[count] = simulation->has_conductors ? simulation->conductor_cells[(size_t)cell_row * n + cell_column] : 0;
            if (media[count] != media[0]) break;
            const double column = fmin(fmax((place[0] + 1.0) / size - 0.5, 0.0), vertices_per_side - 1.0), row = fmin(fmax((place[1] + 1.0) / size - 0.5, 0.0), vertices_per_side - 1.0);
            const int left = (int)column, bottom = (int)row, right = left + (left < vertices_per_side - 1), top = bottom + (bottom < vertices_per_side - 1);
            const double s = column - left, t = row - bottom;
            const float *lower = displacement + 2 * (size_t)bottom * vertices_per_side, *upper = displacement + 2 * (size_t)top * vertices_per_side;
            double components[2];
            for (int i = 0; i < 2; i++) components[i] = (1.0 - t) * ((1.0 - s) * lower[2 * left + i] + s * lower[2 * right + i]) + t * ((1.0 - s) * upper[2 * left + i] + s * upper[2 * right + i]);
            values[count] = components[0] * normal.x + components[1] * normal.y;
        }
        has_fluid[side] = count > 0;
        if (count > 0) across[side] = count == 3 ? 3.0 * values[0] - 3.0 * values[1] + values[2] : count == 2 ? 2.0 * values[0] - values[1] : values[0];
    }
    return has_fluid[0] || has_fluid[1] ? (float)(across[1] - across[0]) : NAN;
}

struct FieldEnergyTask {
    const Simulation* simulation;
    bool is_heat;
    float share; // of the electromotive field, see ShownSlopes
    double row_sums[2][MAX_CELLS_PER_SIDE]; // added in order, they don't depend on the threads
    bool has_shape_sums;
    double shape_sums[MAX_THREADS][MAX_SHAPES + 1]; // of the heat, the first one is what is of none
};

// Of a cell of the domain, or of one next to it. 0 if there is none
static int conductorShapeNear(const Simulation* simulation, int column, int row) {
    const int n = simulation->cells_per_side, places[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    for (const int* place : places) {
        const int x = column + place[0], y = row + place[1];
        if (x >= 0 && x < n && y >= 0 && y < n && simulation->conductor_shapes[(size_t)y * n + x] != 0) return simulation->conductor_shapes[(size_t)y * n + x];
    }
    return 0;
}

static void fieldEnergyTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    FieldEnergyTask* task = (FieldEnergyTask*)data;
    const Simulation* simulation = task->simulation;
    const int n = simulation->cells_per_side;
    ShownSlopes slopes;
    initializeShownSlopes(&slopes, simulation, thread_index);
    slopes.is_heat = task->is_heat;
    if (task->is_heat) slopes.shares[1] = task->share;
    float squares[MAX_CELLS_PER_SIDE + 2];
    double* shape_sums = task->shape_sums[thread_index];
    memset(shape_sums, 0, sizeof(task->shape_sums[0]));
    for (int row = n * thread_index / thread_count; row < n * (thread_index + 1) / thread_count; row++) {
        const int grid_row = row + 1 + simulation->first_row, first_cell = grid_row * simulation->stride + simulation->first_column; // the columns start at 1
        const Real* v = simulation->fields.velocity + first_cell;
        const double* mass = simulation->mass + first_cell;
        double electric = 0.0, magnetic = 0.0;
        moveShownSlopes(&slopes, simulation, grid_row);
        const float *left = slopes.left, *bottom = slopes.bottom, *top = slopes.top;
        // As in writeQuantityTask, but all of it: in cut cells with their mass
        for (int i = simulation->row_first_run[grid_row]; i < simulation->row_end_run[grid_row]; i++) {
            const RegularRun* run = &simulation->regular_runs[i];
            const int first = run->first_cell - first_cell, last = first + run->cell_count - 1;
            double electric_sum = 0.0, magnetic_sum = 0.0;
            for (int j = first; j <= last; j++) squares[j] = left[j] * left[j] + left[j + 1] * left[j + 1] + bottom[j] * bottom[j] + top[j] * top[j];
            for (int j = first; j <= last; j++) electric_sum += (double)squares[j], magnetic_sum += (double)v[j] * (double)v[j];
            electric += 0.25 * mass[first] * (double)run->coefficient * electric_sum;
            for (int j = first; j <= last && task->has_shape_sums; j++) if (squares[j] != 0.0f) shape_sums[conductorShapeNear(simulation, j - 1, row)] += 0.25 * mass[first] * (double)run->coefficient * (double)squares[j];
            magnetic += 0.5 * mass[first] * magnetic_sum;
        }
        for (int i = simulation->row_first_irregular[grid_row]; i < simulation->row_end_irregular[grid_row]; i++) {
            const IrregularCell* irregular = &simulation->irregular_cells[i];
            const int j = irregular->cell - first_cell;
            const double differences[4] = {left[j], left[j + 1], bottom[j], top[j]};
            double corners[4], sum = 0.0;
            cornerSlopes(corners, slopes.left_below, left, slopes.left_above, bottom, top, j);
            for (int k = 0; k < 4; k++) sum += (double)irregular->neighbor_coefficients[k] * differences[k] * differences[k] + (double)irregular->corner_coefficients[k] * corners[k] * corners[k];
            electric += 0.25 * mass[j] * sum;
            if (task->has_shape_sums && sum != 0.0) shape_sums[conductorShapeNear(simulation, j - 1, row)] += 0.25 * mass[j] * sum;
            magnetic += 0.5 * mass[j] * (double)v[j] * (double)v[j];
        }
        ShownSquareCell part;
        for (int next = 0; simulation->has_conductors && nextShownSquareCell(simulation, grid_row, slopes.shares, &next, &part);) {
            electric += 0.25 * simulation->regular_coefficient * (task->is_heat ? part.heat : part.energy);
            if (!task->has_shape_sums) continue;
            // Each side is of the shape that one of its corners has
            const int square_index = (int)(part.square - simulation->squares);
            for (int side = 0; side < 2; side++) {
                int shape = 0;
                for (int i = 0; i < 4 && shape == 0; i++) {
                    const int cell = simulation->square_forces[square_index].corners[i];
                    if (part.square->corner_sides[i] == side) shape = simulation->conductor_shapes[(size_t)(cell / simulation->stride - simulation->first_row - 1) * n + cell % simulation->stride - simulation->first_column - 1];
                }
                shape_sums[shape] += 0.25 * simulation->regular_coefficient * part.side_heats[side];
            }
        }
        task->row_sums[0][row] = electric;
        task->row_sums[1][row] = magnetic;
    }
}

void simulationFieldEnergy(const Simulation* simulation, ThreadPool* pool, int thread_count, double* electric, double* magnetic) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    static FieldEnergyTask task;
    task.simulation = simulation;
    task.is_heat = task.has_shape_sums = false;
    threadPoolRun(pool, thread_count, fieldEnergyTask, &task);
    double sums[2] = {};
    for (int i = 0; i < 2; i++) {
        for (int row = 0; row < simulation->cells_per_side; row++) sums[i] += task.row_sums[i][row];
    }
    *electric = sums[0] * simulation->cell_size * simulation->cell_size;
    *magnetic = sums[1] * simulation->cell_size * simulation->cell_size;
}

// Of conductivity * (E + share * electromotive_field)^2
static double sumConductorPower(const Simulation* simulation, ThreadPool* pool, int thread_count, float share, double* shape_powers = nullptr) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    static FieldEnergyTask task;
    task.simulation = simulation;
    task.is_heat = true;
    task.share = share;
    task.has_shape_sums = shape_powers != nullptr;
    threadPoolRun(pool, thread_count, fieldEnergyTask, &task);
    double sum = 0.0;
    for (int row = 0; row < simulation->cells_per_side; row++) sum += task.row_sums[0][row];
    for (int i = 0; i < MAX_SHAPES && shape_powers; i++) {
        shape_powers[i] = 0.0;
        for (int thread = 0; thread < thread_count; thread++) shape_powers[i] += task.shape_sums[thread][i + 1] * simulation->cell_size * simulation->cell_size;
    }
    return sum * simulation->cell_size * simulation->cell_size;
}

double simulationHeatPower(const Simulation* simulation, ThreadPool* pool, int thread_count) {
    return simulation->has_conductors ? sumConductorPower(simulation, pool, thread_count, 1.0f) : 0.0;
}

double simulationBatteryPower(const Simulation* simulation, ThreadPool* pool, int thread_count) {
    // (E + e) * e = ((E + 3 e / 2)^2 - (E + e / 2)^2) / 2
    if (!simulation->has_batteries) return 0.0;
    double corners = 0.0; // what battery_force gives to the waves
    for (int i = 0; i < simulation->irregular_cell_count; i++) {
        const IrregularCell* irregular = &simulation->irregular_cells[i];
        if (irregular->battery_force != 0) corners += simulation->mass[irregular->cell] * (double)irregular->battery_force * (double)simulation->battery_factors.values[irregular->battery_medium] * (double)simulation->fields.velocity[irregular->cell];
    }
    return 0.5 * (sumConductorPower(simulation, pool, thread_count, 1.5f) - sumConductorPower(simulation, pool, thread_count, 0.5f)) + corners * simulation->cell_size * simulation->cell_size;
}

void simulationElementPowers(const Simulation* simulation, ThreadPool* pool, int thread_count, double* heats, double* batteries) {
    memset(heats, 0, MAX_SHAPES * sizeof(double));
    memset(batteries, 0, MAX_SHAPES * sizeof(double));
    if (!simulation->has_conductors) return;
    sumConductorPower(simulation, pool, thread_count, 1.0f, heats);
    if (!simulation->has_batteries) return;
    // See simulationBatteryPower
    double others[MAX_SHAPES];
    sumConductorPower(simulation, pool, thread_count, 1.5f, batteries);
    sumConductorPower(simulation, pool, thread_count, 0.5f, others);
    for (int i = 0; i < MAX_SHAPES; i++) batteries[i] = 0.5 * (batteries[i] - others[i]);
    const int n = simulation->cells_per_side;
    for (int i = 0; i < simulation->irregular_cell_count; i++) {
        const IrregularCell* irregular = &simulation->irregular_cells[i];
        if (irregular->battery_force == 0) continue;
        const int column = irregular->cell % simulation->stride - simulation->first_column - 1, row = irregular->cell / simulation->stride - simulation->first_row - 1;
        int shape = 0;
        for (int j = 0; j < 25 && shape == 0; j++) {
            const int x = column + (j + 2) % 5 - 2, y = row + (j / 5 + 2) % 5 - 2; // first its own
            if (x >= 0 && x < n && y >= 0 && y < n && simulation->conductor_cells[(size_t)y * n + x] == irregular->battery_medium) shape = simulation->conductor_shapes[(size_t)y * n + x];
        }
        if (shape > 0) batteries[shape - 1] += simulation->mass[irregular->cell] * (double)irregular->battery_force * (double)simulation->battery_factors.values[irregular->battery_medium] * (double)simulation->fields.velocity[irregular->cell] * simulation->cell_size * simulation->cell_size;
    }
}

// ---- Meters ----

double simulationAreaCharge(const Simulation* simulation, Vector2 corner, Vector2 opposite) {
    const int n = simulation->cells_per_side;
    const auto cellOf = [=](double x) { return (int)fmin(fmax(floor((x + 1.0) / simulation->cell_size), 0.0), n - 1.0) + 1; };
    const int first_column = cellOf(fmin(corner.x, opposite.x)), last_column = cellOf(fmax(corner.x, opposite.x)), first_row = cellOf(fmin(corner.y, opposite.y)), last_row = cellOf(fmax(corner.y, opposite.y));
    float left[MAX_CELLS_PER_SIDE + 2], bottom[MAX_CELLS_PER_SIDE + 2];
    double sum = 0.0;
    for (int row = first_row; row <= last_row; row++) {
        simulationReadSlopes(simulation, row + simulation->first_row, left, bottom);
        if (row > first_row) sum += (double)bottom[last_column] - (double)bottom[first_column];
        for (int column = first_column + 1; column <= last_column && row == first_row; column++) sum += (double)left[column];
        for (int column = first_column + 1; column <= last_column && row == last_row; column++) sum -= (double)left[column];
    }
    return sum * sqrt(simulation->regular_coefficient) * simulation->cell_size;
}

double simulationAreaFlux(const Simulation* simulation, Vector2 corner, Vector2 opposite) {
    const int n = simulation->cells_per_side;
    const auto placeOf = [=](double x) { return fmin(fmax((x + 1.0) / simulation->cell_size, 0.0), (double)n); };
    const double left = placeOf(fmin(corner.x, opposite.x)), right = placeOf(fmax(corner.x, opposite.x)), low = placeOf(fmin(corner.y, opposite.y)), high = placeOf(fmax(corner.y, opposite.y));
    const Real* wave = simulationWave(simulation);
    double sum = 0.0;
    for (int row = (int)low; row < n && row < high; row++) {
        const double height = fmin(high, row + 1.0) - fmax(low, row);
        double row_sum = 0.0;
        for (int column = (int)left; column < n && column < right; column++) {
            const int cell = simulationCell(simulation, column, row);
            row_sum += (fmin(right, column + 1.0) - fmax(left, column)) * simulation->mass[cell] * (double)wave[cell];
        }
        sum += height * row_sum;
    }
    return sum * simulation->cell_size / sqrt(simulation->regular_coefficient); // the area of a cell by the inverse of the speed of light
}

// Goes from one point of a grid to another in steps of one, as close as possible to the straight line. false at the end
struct GridWalk {
    int x, y, end_x, end_y, count_x, count_y, done_x, done_y;
};

static bool nextGridStep(GridWalk* walk, int* step_x, int* step_y) {
    if (walk->done_x == walk->count_x && walk->done_y == walk->count_y) return false;
    const bool is_horizontal = walk->done_y == walk->count_y || (walk->done_x < walk->count_x && (2 * walk->done_x + 1) * (int64_t)walk->count_y <= (2 * walk->done_y + 1) * (int64_t)walk->count_x);
    *step_x = is_horizontal ? (walk->end_x > walk->x ? 1 : -1) : 0;
    *step_y = is_horizontal ? 0 : (walk->end_y > walk->y ? 1 : -1);
    (is_horizontal ? walk->done_x : walk->done_y)++;
    return true;
}

// The one around a corner of the cells of the domain, that is the lower left one of this cell. -1 if it is not a ConductingSquare
static int findConductingSquare(const Simulation* simulation, int column, int row) {
    if (!simulation->has_conductors || column < 0 || row < 0 || column >= simulation->cells_per_side || row >= simulation->cells_per_side) return -1;
    const int grid_row = row + simulation->first_row + 1, grid_column = column + simulation->first_column + 1;
    for (int i = simulation->row_first_square[grid_row]; i < simulation->row_first_square[grid_row + 1]; i++) if (simulation->squares[i].column == grid_column) return i;
    return -1;
}

double simulationVoltage(const Simulation* simulation, Vector2 start, Vector2 end) {
    const int n = simulation->cells_per_side;
    const auto cornerOf = [=](double x) { return (int)fmin(fmax(round((x + 1.0) / simulation->cell_size), 1.0), n - 1.0); };
    GridWalk walk = {cornerOf(start.x), cornerOf(start.y), cornerOf(end.x), cornerOf(end.y)};
    walk.count_x = abs(walk.end_x - walk.x), walk.count_y = abs(walk.end_y - walk.y);
    float left[MAX_CELLS_PER_SIDE + 2], bottom[MAX_CELLS_PER_SIDE + 2];
    int read_row = -1, step_x, step_y;
    double sum = 0.0;
    while (nextGridStep(&walk, &step_x, &step_y)) {
        // The face that the step crosses is the left one or the lower one of this cell
        const int column = step_x < 0 ? walk.x - 1 : walk.x, row = step_y < 0 ? walk.y - 1 : walk.y, axis = step_x != 0 ? 1 : 0;
        const int squares[2] = {findConductingSquare(simulation, column, row), findConductingSquare(simulation, column + (axis == 1), row + (axis == 0))};
        double part = 0.0; // towards the right or up
        for (int i = 0; i < 2; i++) {
            if (squares[i] < 0) continue;
            // The forces of the corners are the opposite of the integrals between the sides that touch them. From them, the one from the center to each side
            const ConductingSquare* square = &simulation->squares[squares[i]];
            Real state[3];
            shownSquareState(simulation, squares[i], state);
            double forces[4];
            for (int j = 0; j < 4; j++) forces[j] = square->forces[j][0] * (double)state[0] + square->forces[j][1] * (double)state[1] + square->forces[j][2] * (double)state[2];
            const double to_bottom = -forces[0], to_right = to_bottom - forces[1], to_top = to_right - forces[3], center = 0.25 * (to_bottom + to_right + to_top);
            part += i == 0 ? (axis == 1 ? to_right : to_top) - center : center - (axis == 1 ? 0.0 : to_bottom);
        }
        const int missing = (squares[0] < 0) + (squares[1] < 0);
        if (missing > 0) {
            if (read_row != row) simulationReadSlopes(simulation, row + simulation->first_row + 1, left, bottom);
            read_row = row;
            // What the fluxes have doesn't count the squares
            const int cell = simulationCell(simulation, column, row), grid_row = row + simulation->first_row + 1;
            double stiffness = 0.0;
            for (int i = simulation->row_first_run[grid_row]; i < simulation->row_end_run[grid_row]; i++) {
                const RegularRun* run = &simulation->regular_runs[i];
                if (cell >= run->first_cell && cell < run->first_cell + run->cell_count) stiffness = (double)run->coefficient;
            }
            for (int i = simulation->row_first_irregular[grid_row]; i < simulation->row_end_irregular[grid_row]; i++) {
                const IrregularCell* irregular = &simulation->irregular_cells[i];
                const Real* corners = irregular->corner_coefficients;
                if (irregular->cell == cell) stiffness = (double)irregular->neighbor_coefficients[axis == 1 ? EDGE_BOTTOM : EDGE_LEFT] + (double)corners[0] + (double)corners[axis == 1 ? 1 : 2];
            }
            stiffness *= simulation->mass[cell] / simulation->regular_coefficient;
            part += stiffness * (axis == 1 ? (double)bottom[column + 1] : -(double)left[column + 1]);
        }
        sum += (step_x + step_y) * part;
        walk.x += step_x, walk.y += step_y;
    }
    return sum * sqrt(simulation->regular_coefficient) * simulation->cell_size;
}

double simulationLineCurrent(const Simulation* simulation, Vector2 start, Vector2 end, double* total) {
    const int n = simulation->cells_per_side;
    const auto cellOf = [=](double x) { return (int)fmin(fmax(floor((x + 1.0) / simulation->cell_size), 0.0), n - 1.0); };
    GridWalk walk = {cellOf(start.x), cellOf(start.y), cellOf(end.x), cellOf(end.y)};
    walk.count_x = abs(walk.end_x - walk.x), walk.count_y = abs(walk.end_y - walk.y);
    *total = ((double)simulationWave(simulation)[simulationCell(simulation, walk.x, walk.y)] - (double)simulationWave(simulation)[simulationCell(simulation, walk.end_x, walk.end_y)]) * sqrt(simulation->regular_coefficient) * simulation->cell_size;
    float left[MAX_CELLS_PER_SIDE + 2], bottom[MAX_CELLS_PER_SIDE + 2];
    int read_row = -1, step_x, step_y;
    double sum = 0.0;
    while (simulation->has_conductors && nextGridStep(&walk, &step_x, &step_y)) {
        // What goes through the side of the squares between both centers, that is the left or the lower face of this cell. Half of it is of the square at each side
        const int column = step_x > 0 ? walk.x + 1 : walk.x, row = step_y > 0 ? walk.y + 1 : walk.y, axis = step_x != 0 ? 0 : 1;
        const int squares[2] = {findConductingSquare(simulation, column, row), findConductingSquare(simulation, column + (axis == 1), row + (axis == 0))};
        double part = 0.0;
        for (int i = 0; i < 2; i++) {
            if (squares[i] < 0) continue;
            const ConductingSquare* square = &simulation->squares[squares[i]];
            Real state[3];
            shownSquareState(simulation, squares[i], state);
            // The first square is under the side or at its left
            const double first_part = square->parts[axis == 0 ? (i == 0 ? 1 : 0) : (i == 0 ? 3 : 2)];
            for (int j = 0; j < 2; j++) {
                const double factor = (double)simulation->battery_factors.values[square->media[j]];
                const double along = square->stiffness[j] * ((double)state[j] + factor * square->pushes[j][0]), across = (double)state[2] + factor * square->pushes[j][1];
                const double slope = axis == 0 ? across * square->normal.x - along * square->normal.y : across * square->normal.y + along * square->normal.x;
                part += 0.5 * (j == 0 ? first_part : 1.0 - first_part) * square->rates[j] / square->stiffness[j] * slope;
            }
        }
        const int missing = (squares[0] < 0) + (squares[1] < 0), face = simulationCell(simulation, column, row), grid_row = row + simulation->first_row + 1;
        for (int i = simulation->row_first_conducting_run[axis][grid_row]; i < simulation->row_first_conducting_run[axis][grid_row + 1] && missing > 0; i++) {
            const ConductingRun* run = &simulation->conducting_runs[axis][i];
            if (face < run->first_face || face >= run->first_face + run->face_count) continue;
            if (read_row != row) simulationReadSlopes(simulation, grid_row, left, bottom);
            read_row = row;
            part += 0.5 * missing * (double)run->rate * ((double)(axis == 0 ? left : bottom)[column + 1] - (double)run->target * (double)simulation->battery_factors.values[run->medium]);
        }
        sum -= (step_x + step_y) * part;
        walk.x += step_x, walk.y += step_y;
    }
    sum *= sqrt(simulation->regular_coefficient) * simulation->cell_size;

    // The moving charges, that are Gaussians
    const double length = hypot(end.x - start.x, end.y - start.y);
    for (int i = 0; i < simulation->charge_count && length > 0.0; i++) {
        const Charge* charge = &simulation->charges[i];
        const Vector2 along = {(end.x - start.x) / length, (end.y - start.y) / length};
        Vector2 velocity;
        const Vector2 position = simulationChargePosition(simulation, charge, simulation->time, &velocity);
        const double across = velocity.y * along.x - velocity.x * along.y;
        for (int j = 0; j < 9; j++) {
            if ((j % 3 != 1 && !simulation->is_periodic[0]) || (j / 3 != 1 && !simulation->is_periodic[1])) continue;
            double x = position.x, y = position.y;
            if (simulation->is_periodic[0]) x += 2.0 * (j % 3 - 1) - 2.0 * floor(0.5 * (x + 1.0));
            if (simulation->is_periodic[1]) y += 2.0 * (j / 3 - 1) - 2.0 * floor(0.5 * (y + 1.0));
            const double place = (x - start.x) * along.x + (y - start.y) * along.y, distance = (y - start.y) * along.x - (x - start.x) * along.y, radius = charge->radius;
            if (fabs(distance) > 6.0 * radius) continue;
            sum += charge->charge * across * exp(-distance * distance / (radius * radius)) / (sqrt(M_PI) * radius) * 0.5 * (erf((length - place) / radius) + erf(place / radius));
        }
    }
    return sum;
}

struct ConductorChargesTask {
    const Simulation* simulation;
    const StillCharge* charges;
    int charge_count, side;
    double background; // in each square
    Real* result;
};

static void conductorChargesTask(ThreadPool*, int thread_index, int thread_count, void* data) {
    const ConductorChargesTask* task = (const ConductorChargesTask*)data;
    const Simulation* simulation = task->simulation;
    const int n = simulation->cells_per_side, side = task->side, first_result_row = side * thread_index / thread_count, end_result_row = side * (thread_index + 1) / thread_count;
    const double charge_scale = sqrt(simulation->regular_coefficient) * simulation->cell_size;
    memset(task->result + (size_t)first_result_row * side, 0, (size_t)(end_result_row - first_result_row) * side * sizeof(Real));
    ShownSlopes slopes;
    initializeShownSlopes(&slopes, simulation, thread_index);
    int counts[MAX_CELLS_PER_SIDE + 1]; // of the squares before each one that touch a conductor
    for (int row = simulation->is_periodic[1] ? 0 : 1; row < n; row++) {
        int result_row = (2 * row * side + n) / (2 * n);
        if (result_row == side) {
            if (!simulation->is_periodic[1]) continue;
            result_row = 0;
        }
        if (result_row < first_result_row || result_row >= end_result_row) continue;
        const uint8_t *cells = simulation->conductor_cells + (size_t)row * n, *lower_cells = simulation->conductor_cells + (size_t)(row > 0 ? row - 1 : n - 1) * n;
        counts[0] = 0;
        for (int column = 0; column < n; column++) {
            const int before = column > 0 ? column - 1 : n - 1;
            counts[column + 1] = counts[column] + ((column > 0 || simulation->is_periodic[0]) && (cells[column] | cells[before] | lower_cells[column] | lower_cells[before]) != 0);
        }
        if (counts[n] == 0) continue;
        moveShownSlopes(&slopes, simulation, row + 1 + simulation->first_row);
        Real* result = task->result + (size_t)result_row * side;
        const auto resultColumn = [=](int column) {
            const int result_column = (2 * column * side + n) / (2 * n);
            return result_column < side ? result_column : simulation->is_periodic[0] ? 0 : -1;
        };
        for (int column = 0; column < n; column++) {
            if (counts[column + 1] == counts[column] || resultColumn(column) < 0) continue;
            const double turn = (double)slopes.left_below[column + 1] + (double)slopes.bottom[column + 1] - (double)slopes.left[column + 1] - (double)slopes.bottom[column];
            result[resultColumn(column)] += (Real)(charge_scale * turn + task->background);
        }
        for (int i = 0; i < task->charge_count; i++) {
            const StillCharge* charge = &task->charges[i];
            const double radius = charge->radius / simulation->cell_size, x = (charge->position.x + 1.0) / simulation->cell_size, y = (charge->position.y + 1.0) / simulation->cell_size, reach = 4.0 * radius + 1.0;
            double distance = row - y;
            if (simulation->is_periodic[1]) distance -= n * round(distance / n);
            if (charge->charge == 0.0 || fabs(distance) > reach) continue;
            const double part = 0.5 * charge->charge * (erf((distance + 0.5) / radius) - erf((distance - 0.5) / radius));
            for (int j = (int)ceil(x - reach); j <= (int)floor(x + reach); j++) {
                const int column = simulation->is_periodic[0] ? j - n * (int)floor((double)j / n) : j;
                if (column < 0 || column >= n || counts[column + 1] == counts[column] || resultColumn(column) < 0) continue;
                result[resultColumn(column)] -= (Real)(part * 0.5 * (erf((j - x + 0.5) / radius) - erf((j - x - 0.5) / radius)));
            }
        }
    }
}

void simulationConductorCharges(const Simulation* simulation, ThreadPool* pool, int thread_count, const StillCharge* charges, int charge_count, int side, Real* result) {
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
    if (thread_count > side) thread_count = side;
    ConductorChargesTask task = {simulation, charges, charge_count, side, 0.0, result};
    // Periodic domains have the opposite of all the charge spread everywhere
    for (int i = 0; i < charge_count && simulation->is_periodic[0] && simulation->is_periodic[1]; i++) task.background += charges[i].charge / ((double)simulation->cells_per_side * simulation->cells_per_side);
    threadPoolRun(pool, thread_count, conductorChargesTask, &task);
}

struct CoreEnergyTask {
    const Simulation* simulation;
    double* energies;
};

static void coreEnergyTask(ThreadPool* pool, int thread_index, int thread_count, void* data) {
    const CoreEnergyTask* task = (const CoreEnergyTask*)data;
    const int count = task->simulation->cores->count, first = (int)((int64_t)count * thread_index / thread_count), last = (int)((int64_t)count * (thread_index + 1) / thread_count);
    placeCores(task->simulation, first, last, -task->simulation->slope_lead); // at the time of the wave
    threadPoolBarrier(pool);
    for (int i = first; i < last; i++) coreForce(task->simulation, i, &task->energies[i]);
}

double simulationCoreEnergy(const Simulation* simulation, ThreadPool* pool, int thread_count) {
    if (!simulation->cores) return 0.0;
    static double energies[MAX_CHARGES];
    static CoreEnergyTask task;
    task = {simulation, energies};
    threadPoolRun(pool, thread_count < simulation->max_thread_count ? thread_count : simulation->max_thread_count, coreEnergyTask, &task);
    double sum = 0.0;
    for (int i = 0; i < simulation->cores->count; i++) sum += energies[i];
    return sum;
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
    ShownSlopes slopes;
    AverageFlowTask* task = (AverageFlowTask*)data;
    const Simulation* simulation = task->simulation;
    initializeShownSlopes(&slopes, simulation, thread_index);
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
            const Real* v = simulation->fields.velocity + first_cell;
            moveShownSlopes(&slopes, simulation, grid_row);
            const float *left_slopes = slopes.left, *bottom_slopes = slopes.bottom, *top_slopes = slopes.top;
            const double* mass = simulation->mass + first_cell;
            memset(flows_x, 0, (n + 2) * sizeof(float));
            memset(flows_y, 0, (n + 2) * sizeof(float));
            // With the energy of simulationWriteQuantity, a cell gives k * (u - u') * (v + v') / 2 to each neighbor,
            // where k is the coefficient of the flux by the mass. Half of the way is in each cell
            for (int j = simulation->row_first_run[grid_row]; j < simulation->row_end_run[grid_row]; j++) {
                const RegularRun* run = &simulation->regular_runs[j];
                const int first = run->first_cell - first_cell, last = first + run->cell_count - 1;
                const float factor = (float)(0.25 * simulation->cell_size * mass[first] * run->coefficient);
                for (int i = first; i <= last; i++) {
                    flows_x[i] = -factor * (left_slopes[i + 1] * (float)(v[i] + v[i + 1]) + left_slopes[i] * (float)(v[i] + v[i - 1]));
                    flows_y[i] = -factor * (top_slopes[i] * (float)(v[i] + v[i + upper]) + bottom_slopes[i] * (float)(v[i] + v[i + lower]));
                }
                // The ones with a neighbor at the other side of the domain
                for (int i = 1; i <= n && simulation->is_periodic[0]; i += n - 1) {
                    if (i < first || i > last) continue;
                    const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                    flows_x[i] = -factor * (left_slopes[i + 1] * (float)(v[i] + v[right]) + left_slopes[i] * (float)(v[i] + v[left]));
                }
            }
            for (int j = simulation->row_first_irregular[grid_row]; j < simulation->row_end_irregular[grid_row]; j++) {
                const IrregularCell* irregular = &simulation->irregular_cells[j];
                const int i = irregular->cell - first_cell;
                const int left = i > 1 ? i - 1 : before_first, right = i < n ? i + 1 : after_last;
                const int neighbors[4] = {left, right, i + lower, i + upper}, corners[4] = {left + lower, right + lower, left + upper, right + upper};
                const double differences[4] = {-left_slopes[i], left_slopes[i + 1], -bottom_slopes[i], top_slopes[i]};
                double powers[4], corner_powers[4], corner_differences[4];
                cornerSlopes(corner_differences, slopes.left_below, left_slopes, slopes.left_above, bottom_slopes, top_slopes, i);
                for (int k = 0; k < 4; k++) {
                    powers[k] = irregular->neighbor_coefficients[k] * -differences[k] * (v[i] + v[neighbors[k]]);
                    corner_powers[k] = irregular->corner_coefficients[k] * -corner_differences[k] * (v[i] + v[corners[k]]);
                }
                const double factor = 0.25 * simulation->cell_size * mass[i];
                flows_x[i] = (float)(factor * (powers[1] - powers[0] + corner_powers[1] + corner_powers[3] - corner_powers[0] - corner_powers[2]));
                flows_y[i] = (float)(factor * (powers[3] - powers[2] + corner_powers[2] + corner_powers[3] - corner_powers[0] - corner_powers[1]));
            }
            ShownSquareCell part;
            for (int next = 0; simulation->has_conductors && nextShownSquareCell(simulation, grid_row, slopes.shares, &next, &part);) {
                const int i = part.cell - first_cell;
                const double factor = -0.25 * simulation->cell_size * simulation->regular_coefficient * (double)v[i];
                flows_x[i] += (float)(factor * part.flux.x);
                flows_y[i] += (float)(factor * part.flux.y);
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
    if (thread_count > simulation->max_thread_count) thread_count = simulation->max_thread_count;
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
