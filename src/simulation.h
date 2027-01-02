#pragma once

#include "memory_arena.h"
#include "scene.h"
#include "thread_pool.h"

#include <stdint.h>

struct GeometryStart; // see cut_cells.h

// Solves density * u_tt = div(stiffness * grad(u)) - damping * density * u_t with the
// cut cell method. c^2 = stiffness / density, and both are constant in each medium.
//
// In the boundary of a lens u and stiffness * du/dn are continuous. Normally only the
// density changes, so the slope is continuous too. It needs no condition there: the fluxes between cells don't change, and the mass of
// the cells it crosses comes from the exact part of them at each side. With the
// speed of the center of each cell instead, the boundary would be a staircase and
// the error of first order.
//
// If the stiffness changes too, u has a kink in the boundary, and the difference
// between two centers at different sides is not the slope of any of them. The fluxes
// are computed in the squares between four centers. In the ones that the boundary
// crosses they also depend on the diagonal differences, and are exact for any function
// that is linear at each side with the right kink (see computeKinkedSquare).
//
// The balance of every cell reads  mass * u_tt = -K u + sources, where K only
// contains fluxes between neighbors and through the boundary. K is symmetric and
// positive and mass is diagonal and positive, so the energy can't grow no matter
// how small the cut cells are. Far from the boundary this is exactly the
// centered second order discretization of the laplacian.

// Numbers of the main loop. Its speed is limited by the memory in big grids, and
// float needs half. Its rounding is smaller than the error of the discretization
// up to about 2048 cells per side. The geometry is always computed with double.
// To use double also in the main loop: ./build.sh release double
#ifndef USES_DOUBLE
#define USES_DOUBLE 0
#endif
#if USES_DOUBLE
typedef double Real;
#else
typedef float Real;
#endif

// Cell whose equation is not the regular one. The coefficients include all the
// constant factors: c^2, cell size and mass.
struct IrregularCell {
    int cell;
    int first_source, source_count;
    Real neighbor_coefficients[4];   // indexed by DomainEdge
    Real corner_coefficients[4];     // lower left, lower right, upper left and upper right. Zero except where the slope jumps
    Real diagonal;                   // sum of all fluxes that leave the cell
    Real damping;
    Real wall_coefficient;           // the part of diagonal that goes to walls with a fixed value
    Real wall_target;                // the same as in ConductingRun, for wall_slope
    Real wall_rate, wall_slope;      // in a lens that conducts, how fast what those walls push decays, and what it was in the last step
    bool has_squares; // it also gets the forces of some ConductingSquare
    Real battery_force; // acceleration, only next to the corners of a battery. See findConductors
    uint8_t battery_medium, wall_medium; // of battery_force and of wall_target, see BatteryFactors
    Real wall_push; // acceleration for each unit of time since wall_time, only next to a moving Dirichlet boundary
};

// Closest point of the boundary to the center of a cell that it crosses, relative to it and in
// cells. Only used to draw the obstacles.
struct BoundaryPoint {
    int cell;
    float x, y;
};

struct BoundarySource {
    int boundary_condition;
    double coefficient;
};

struct CellRun {
    int first_cell, cell_count;
};

// Cells of a single medium far from any boundary.
struct RegularRun {
    int first_cell, cell_count;
    Real coefficient; // c^2 / cell_size^2
};

// Cells of a row inside of the source of a beam.
struct BeamRun {
    int first_cell, cell_count;
    int pulse;       // index in the scene
    int first_value; // two for each cell, that multiply the cosine and the sine of the phase
};

// A copy of a charge. Being J the current that it carries, its density times its velocity, Maxwell's equations for the wave H
// are  slope_t = grad(H) + p  and  density * H_t = div(stiffness * slope)  with p = (J_y, -J_x) / c. The slope is the electric displacement
// turned by 90 degrees, and multiplied by the stiffness it is the electric field.
struct Charge {
    Vector2 position, center; // at the start, its own and the one of all its copies
    Motion motion;
    double radius, charge;
    int pulse, copy; // of the scene
    // Only of the ones that the fields push. Their position is the one of now, at the instant of the slopes, and the velocity is at the one of the wave
    Vector2 velocity;
    Vector2 proper_velocity; // the momentum divided by the mass. Only with has_relativistic_charges
    Vector2 force; // of the electric field, multiplied by the charge like the next one
    double magnetic_field;
    Vector2 core_force; // of the other charges, see ChargeCores
    // In scenes that have some, how much of it an absorbing edge leaves, see chargePresence, and the one of faded_charges that is still open
    double previous_magnetic_field; // of the previous push. Only with CHARGES_CONSTANT_VELOCITY
    size_t first_value; // in charge_values, for each instant
    const struct ChargeWeights* weights;
    double presence, static_presence; // the second one is what static_slopes has
    int faded_charge;
    Vector2 fade_start;
};

struct StillCharge {
    Vector2 position;
    double radius, charge;
};

// Of the layers behind the absorbing edges, see simulation.cpp. What they add to the flux
// from the left, to the one from below, to the one that goes to walls and to the one to above.
const int LAYER_FIELDS = 4;
const int LAYER_VALUES = LAYER_FIELDS + 2; // and j and k, integrals of the wave
const int LAYER_CELLS = 12;          // thickness of the layers behind the absorbing edges
const int PACKED_LAYER_COLUMNS = 32; // of the left and right layers together, with the faces at both sides

// The wave is the velocity: the magnetic field when its slopes are the electric displacement, see Charge. The displacement is its integral in time,
// from 0 at the start, that is only right where it is needed: next to walls with a fixed value and in the layers. The sources are integrated too,
// see simulationSourceValues.
struct SimulationFields {
    Real* displacement;
    Real* velocity;
    Real* layer_fluxes[LAYER_VALUES]; // see layerRowOffset. Null without layers
};

// Oscillating walls that go on inside of a layer
struct LayerSource {
    int position; // along the edge
    int boundary_condition;
    double coefficient;
};

// All the cells of a layer that are at the same position along its edge are equal. The
// position is the column or the row of the grid, starting at 1.
struct AbsorbingLayer {
    Real* along;    // flux between a position and the previous one
    Real* across;   // flux between cells of the same position
    Real* walls;    // flux to Dirichlet boundaries
    Real* factors;  // c^2 / (cell_size^2 * mass), 0 in the solid
    Real* dampings;
    LayerSource* sources;
    int source_count;
    double max_stiffness;
};

// Lenses that conduct have a current J = conductivity * E, and the slopes inside of them decay at a rate of conductivity / slope_ratio. Nothing else is needed for the
// charge that appears in their surface: it is the sum of the slopes around the squares between four centers, that only changes with the currents.
//
// A face whose two centers have all the same between them, or that is too complex for a ConductingSquare. The rate is the one of the means
struct ConductingRun {
    int first_face, face_count;
    Real rate;
    Real target; // the slope that it goes to, 0 except in batteries: the one whose electric field is the opposite of the electromotive one. It is multiplied by the factor of its medium
    int medium;  // of the target, see BatteryFactors
    // Of the switch that is in the face, and the rest: the rate, and the target multiplied by it. Only if switch_medium is not 0
    int switch_medium;
    Real switch_rate, other_rate, switch_push, other_push;
};
// To advance them some time. The slopes are multiplied by the first one before adding what comes from the waves and the charges, as if they were not in a
// conductor, and by the second one after it. Together it is the exact exponential, with any conductivity
struct ConductingRunStep {
    Real before, after;
    Real added; // after multiplying by before, to go to the target
};

// What the electromotive field of each medium is multiplied by at some instant
struct BatteryFactors {
    Real values[MAX_SHAPES + 1];
};

// A square between the centers of four cells that the surface of a conductor crosses. The charge there makes the electric displacement across it jump, and the slopes
// between the centers don't say how much there is at each side. So it has its own state: the slope along the surface at each side, that is the displacement across
// it, and the electric field along it, that is the same in both.
//
//     W state_t = -R state + B^T H        and the force on the waves of the corners is  -B state
//
// with W = W0 + W1 and R = rate0 W0 + rate1 W1, one of each side. Both parts of W are positive, so the energy can only decrease, no matter how small the
// parts are or how much they conduct
struct ConductingSquare {
    int row, column;         // of its upper right corner, in the grid
    Vector2 normal;          // towards the first side
    uint8_t corner_sides[4]; // lower left, lower right, upper left and upper right, like all the corners
    double parts[4];         // of the sides of the square, that are in the first side: bottom, top, left and right
    double stiffness[2], rates[2];
    uint8_t media[2];        // of each side, see BatteryFactors
    double pushes[2][2];     // the electromotive field of each side, as its own two states: R acts on the states plus this
    double forces[4][3];     // B
    double weights[2], mixed[2], along[2]; // W0 = [weight, mixed; mixed, along] in its own two states
};
struct SquareForces {
    int corners[4]; // cells
    Real values[4][3]; // B with c^2, the cell size and the mass of each one
};
struct SquareStep {
    Real keeps[3][3], drives[3][4], added[2][3]; // the last one is of the electromotive field of each side
};
// For the steps, to go back from the slopes to the time of the wave, and any other one
enum ConductorDuration { CONDUCTOR_STEP, CONDUCTOR_SHOWN, CONDUCTOR_OTHER, CONDUCTOR_DURATION_COUNT };

// How the charges that the fields push advance
enum ChargeMethod {
    CHARGES_CONSTANT_VELOCITY, // they are pushed each push_interval steps, and between them their velocity doesn't change
    CHARGES_SINGLE_STEPS,      // pushed in each step. The grid is read once for each one, much slower in big grids. For tests
};

struct Simulation {
    int cells_per_side;
    // The grid also has the layers, that are out of the domain. All its arrays have one extra
    // cell in each side, simulationCell returns the index of a cell of the domain
    int columns, rows;
    int first_column, first_row; // of the domain: cells of the left and the lower layers
    int stride;
    double cell_size;
    double time;
    double time_step; // biggest stable one, with some margin
    double damping;
    double regular_coefficient; // outside of the lenses
    bool is_periodic[2];
    bool has_slope_jumps; // some corner coefficients are not zero
    bool is_integrated;   // see SimulationFields. Only some tests of exact solutions change it

    // Only change the speed, the result is the same
    bool uses_avx2;
    int steps_per_pass; // each time that the grid is read, see simulation.cpp

    BoundaryCondition boundary_conditions[MAX_BOUNDARY_CONDITIONS];
    int boundary_condition_count;

    // Zero in cells without fluid
    SimulationFields fields;
    // Across the left and the lower face of each cell, multiplied by its size. The rows and columns out of the grid have the ones of the other side if
    // it is periodic. They are the electric displacement turned by 90 degrees
    Real* slopes[2];
    double slope_lead; // how much later than the wave are the displacement and the slopes, see simulationAdvance
    int max_thread_count;
    Real* thread_rows; // see THREAD_ROWS

    uint8_t* has_fluid;       // the cell is part of the simulation
    uint8_t* center_is_solid; // the value of the cell is an extrapolation, or it is in a layer

    bool has_layers;
    AbsorbingLayer layers[4]; // indexed by DomainEdge. Without cells if the edge is not absorbing
    // How fast the layers absorb what crosses them, by column and by row of the grid. In
    // the centers of the cells, and in their left or lower faces
    Real *column_absorptions, *column_face_absorptions;
    Real *row_absorptions, *row_face_absorptions;
    double layer_shift;
    double layer_end_factor; // of the wall at the end of the layers that absorbs
    double* mass;             // relative to a full cell outside of the lenses

    RegularRun* regular_runs;
    int regular_run_count;
    IrregularCell* irregular_cells;
    int irregular_cell_count;
    // Beams come from a small region that pushes the cells with the acceleration
    //     exp(-x^2 / (2 length^2) - y^2 / radius^2) * cos(k x - frequency * t)
    // with x in the direction of the beam. What a source sends in each direction is its Fourier
    // transform at the wave vector of that direction. The one of this is a Gaussian around
    // (k, 0), so the beam has a Gaussian profile, and the opposite (-k, 0) gets almost nothing.
    double beam_frequencies[MAX_PULSES]; // 0 if the pulse is not a beam
    BeamRun* beam_runs;
    Real* beam_values;
    int* row_first_beam_run; // null without beams
    Charge* charges;
    int charge_count;
    StillCharge* still_charges; // the ones that never move, apart from charges. With what an absorbing edge leaves of them
    int still_charge_count;
    int free_charge_count; // that the fields push, see advanceCharges
    ChargeMethod charge_method;
    int push_interval, previous_push_interval, steps_since_push; // of CHARGES_CONSTANT_VELOCITY
    double max_plasma_stiffness, stiffness_reach; // how far they can go until it is calculated again, see choosePushInterval
    bool has_fixed_push_interval; // for tests. If not, it changes with the charges
    bool has_pushed;
    double velocity_age; // from the time of the velocities to the one of the slopes at the next push
    StillCharge* faded_charges; // what has appeared or disappeared at the absorbing edges and is not yet in static_slopes. Only in scenes with some of them
    int faded_charge_count, max_faded_charges;
    bool has_relativistic_charges;
    struct ChargeCores* cores; // null without Scene.collision_core
    size_t charge_value_count; // numbers in charge_values for each instant
    Real* charge_values;       // see computeChargeMoments
    struct ChargeMoment* charge_moments; // of all the charges, for each step of a pass
    struct OwnField* own_fields;         // of all the charges, only for QUANTITY_WORK
    struct RowCharge* row_charges;       // the ones that touch each row of the grid, see findRowCharges
    size_t max_row_charges;
    struct UpperSide* upper_sides;       // for each thread, of all the charges. See computeForcesOfRow
    int* row_first_charge;               // in row_charges. The last one is the end
    struct ForceOfRow* row_forces;       // of each charge, for its next push. See computeForcesOfRow
    bool has_row_forces;
    uint8_t* displacement_is_kept; // where it is right. Only with charges, like the next ones
    // The slopes have the static field of the charges since the start, and nothing moves it. What fades at absorbing edges leaves another one, that
    // does not push anything either: it is only here, until static_time, and it is only read to show it. static_displacement is the part of it that
    // is the slope of something, next to walls with a fixed value
    Real* static_slopes[2];
    bool has_static_slopes; // if not they are zeros
    Real* static_displacement;
    double static_time;
    int static_iteration_count; // of the last time
    bool is_uniform; // without obstacles or lenses, that change the static field
    struct StillCharge* uncorrected_charges; // see updateStaticField
    int uncorrected_charge_count;
    double last_correction_end, last_correction_seconds; // of the clock
    MemoryArena* scratch; // the one of simulationInitialize
    Real* edge_slopes[4]; // of the ones in slopes, what the layers must not see: across each edge of the domain
    BoundarySource* sources;
    int source_count;
    BoundaryPoint* boundary_points; // sorted by cell
    int boundary_point_count;
    CellRun* fluid_runs; // regular and irregular cells together
    int fluid_run_count;
    // Runs and irregular cells are sorted. The ones of row i of the grid, from 1 to
    // rows, start in row_first and end in row_end.
    int* row_first_fluid_run;
    int* row_first_run;
    int* row_first_irregular;
    int* row_end_fluid_run;
    int* row_end_run;
    int* row_end_irregular;

    // A lens that moves drags the waves inside, like glass does with light (Fizeau). Being s its stiffness, V its velocity and the
    // waves outside of speed 1, the Lagrangian of the waves is exact for that:
    //     s / 2 * (u_t^2 - |grad u|^2) + k / 2 * (u_t + V . grad u)^2     with k = (density - s) / (1 - V^2)
    // The rest of the equations have the case where V only is in the shape. What is left is added in the rows that have some, see
    // addDrag. Only for lenses that are slower than what is outside. All null without them
    Real* drag_fluxes[2];  // k V across the left and the lower face, divided by the size of a cell
    Real* drag_corners[3]; // k V V in the lower left corner: xx, xy and yy, divided by the square of two cells
    Real *drag_ratios, *drag_inverse_masses; // the mass without it divided by the one with it, that is the inverse of the second one. 0 without fluid
    int *drag_row_starts, *drag_row_ends;    // columns. The end is 0 without them

    bool has_conductors; // the rest is null without them
    ConductingRun* conducting_runs[2]; // of the left and of the lower faces, like the slopes
    ConductingRunStep* conducting_run_steps[CONDUCTOR_DURATION_COUNT][2];
    int* row_first_conducting_run[2];
    uint8_t* conductor_cells; // of the domain: 0 if the center doesn't conduct, and for the rest different numbers in lenses that are not equal
    double conductor_rates[MAX_SHAPES + 1], conductivities[MAX_SHAPES + 1];
    bool has_batteries;
    Vector2 electromotive_fields[MAX_SHAPES + 1]; // without the factors
    // Of each medium: how its electromotive field changes in time, see Shape
    int medium_count;
    int medium_switches[MAX_SHAPES + 1]; // one more than the index of the shape, 0 if it is not a switch
    double closed_rates[MAX_SHAPES + 1], closed_conductivities[MAX_SHAPES + 1];
    uint8_t* conductor_shapes; // of the cells in conductor_cells, one more than the index of the shape that is over the others
    // Of the shapes. The next step has the ones of closed_switches, see simulationSetSwitch. The times are INFINITY without one
    uint64_t switches, closed_switches, applied_switches;
    double switch_times[MAX_SHAPES];
    struct BatteryWave { double frequency, phase, rise_time; } battery_waves[MAX_SHAPES + 1];
    BatteryFactors battery_factors;       // at the instant of the wave
    BatteryFactors shown_battery_factors; // between it and the one of the slopes
    ConductingSquare* squares;
    float *square_charges, *square_lengths; // see simulationUpdateSquareCharges. The lengths are the ones of the surface in them
    SquareForces* square_forces;
    SquareStep* square_steps[CONDUCTOR_DURATION_COUNT];
    Real (*square_states)[3];
    Real (*static_square_states)[3]; // of static_slopes
    int* row_first_square;
    int square_count;
    double conductor_durations[CONDUCTOR_DURATION_COUNT]; // what the steps are for. 0 if they are not calculated
    bool conductors_are_screened; // in the next static field

    struct PrepareTask* preparation; // null if nothing moves
    int movement_count; // of the ones that have changed something
    double wall_time; // when the moving shapes are where the equations have them
};

// What can be shown of the waves
enum Quantity {
    QUANTITY_WAVE,              // see simulationWave
    QUANTITY_AVERAGE_AMPLITUDE, // of the oscillation: the square root of twice the average of the square of the wave
    QUANTITY_ENERGY,            // density of energy, relative to the density outside of the lenses
    QUANTITY_AVERAGE_ENERGY,
    QUANTITY_ENERGY_FLOW,       // energy that crosses each unit of length per unit of time, on average
    QUANTITY_ELECTRIC_FIELD,    // how strong it is. The wave is the magnetic field out of the plane
    QUANTITY_POTENTIAL,         // electric, see potential.h. The functions of the simulation don't have it
    QUANTITY_CURRENT,           // how strong it is, for each unit of length across it: the one of the lenses that conduct and the one of the moving charges
    QUANTITY_WORK,              // E * J, what the electric field gives to the currents for each unit of area and of time: the heat of the lenses that conduct, the work on the charges, and the
                                // opposite of what the batteries give, that is negative in them unless they are being charged. Without the field that each charge carries with it, see OwnField, and without the force of ChargeCores
    QUANTITY_CHARGE,            // for each unit of area: div D, whatever it comes from. Without what is in the surfaces of the conductors, that has no thickness, see simulationConductorSurfaceCharge
    QUANTITY_COUNT,
};

// Index in the arrays of a cell of the domain, from (0, 0)
static inline int simulationCell(const Simulation* simulation, int column, int row) {
    return (row + simulation->first_row + 1) * simulation->stride + column + simulation->first_column + 1;
}

static inline const Real* simulationWave(const Simulation* simulation) {
    return simulation->fields.velocity;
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

const double MAX_SHAPE_SPEED = 0.5; // of moving shapes, relative to the waves. More has not been tested, and from 1 the waves could not get away

const int MIN_CELLS_PER_SIDE = 8;
const int MAX_CELLS_PER_SIDE = 8192;

// The values of the boundary conditions at an instant, and what multiplies the two values that each beam has in a cell. Only
// of the pulses that are beams. They are the integrals from the start if is_integrated
void simulationSourceValues(const Simulation* simulation, double time, double boundary_values[MAX_BOUNDARY_CONDITIONS], Real beam_factors[MAX_PULSES][2]);

// Upper bound of what simulationInitialize needs from each arena.
size_t simulationArenaSize(int cells_per_side);
size_t simulationScratchSize(int cells_per_side);

// The fields start with the pulses of the scene, at rest. scratch is restored, unless some
// shape moves: then the simulation goes on using part of it.
// thread_count is only for this call, steps can use up to max_thread_count.
// Until they work with the new equations. Without them simulationInitialize does not accept scenes with shapes that move.
const bool MOVING_SHAPES_ENABLED = false;

// If the scene is not valid it returns false and writes a message to error.
bool simulationInitialize(Simulation* simulation, MemoryArena* arena, MemoryArena* scratch, ThreadPool* pool, int thread_count,
                          const Scene* scene, int cells_per_side, int max_thread_count, char* error, size_t error_size, const GeometryStart* start = nullptr);

// Shapes that are dragged go towards where they are told, added to their motion and never faster than MAX_SHAPE_SPEED.
// They have to be movable: the ones with a motion are, and simulationMakeMovable adds others without losing the waves. The
// arenas go back to what they had used before simulationInitialize, with the same scene. If it fails there is no simulation.
bool simulationMakeMovable(Simulation* simulation, MemoryArena* arena, size_t arena_start, MemoryArena* scratch, size_t scratch_start, ThreadPool* pool, int thread_count,
                           const Scene* scene, uint64_t shapes, char* error, size_t error_size);
bool simulationIsMovable(const Simulation* simulation, int shape_index);
void simulationDragShape(Simulation* simulation, int shape_index, Vector2 target_shift);
void simulationReleaseShapes(Simulation* simulation); // the ones that the waves push go on with the velocity they had. The others go on to their targets
void simulationShapeShifts(const Simulation* simulation, int shape_index, Vector2* shift, Vector2* target_shift);

// Steps of a leapfrog, up to max_step_count or until max_seconds have passed.
// The time is only checked every steps_per_pass steps, and it stops if as many would not fit. Returns how many were done, at least one. time_step must not be greater than
// simulation->time_step. The result does not depend on the number of threads.
//
// It leaves the displacement and the slopes half of a step later than the wave. simulationSynchronize takes them to its instant, for tests that read or
// change them, and what is shown already takes it into account.
void simulationSynchronize(Simulation* simulation, ThreadPool* pool, int thread_count);
int simulationAdvance(Simulation* simulation, ThreadPool* pool, int thread_count, double time_step, int max_step_count, double max_seconds);

// Averages the cells of every vertex. Vertices in the solid get solid_value.
// Returns the maximum absolute value of the others.
float simulationWriteVertices(const Simulation* simulation, ThreadPool* pool, int thread_count, float* vertices, int vertices_per_side, float solid_value);

// Where a copy of a charge that the fields push is at the instant of the wave. false if there is none
bool simulationFreeCharge(const Simulation* simulation, int pulse, int copy, Vector2* position, Vector2* velocity);

// Velocity of a charge that the fields push at the instant of the wave, with relativity its momentum divided by its mass. The one of Charge is the one of
// the middle of an interval between pushes
Vector2 simulationProperVelocity(const Simulation* simulation, const Charge* charge);

// Finds the boundary points where moving shapes are now. Without them it does nothing.
void simulationUpdateBoundaryPoints(Simulation* simulation);

// Vertices with some boundary point, and their closest position in the boundary, relative to them
// and in vertices. Returns how many there are, never more than boundary_point_count.
int simulationBoundaryVertices(const Simulation* simulation, MemoryArena* scratch, int vertices_per_side, int* vertices, Vector2* offsets);

// The same as simulationWriteVertices for the averages and the energy. averages has the average of the square of the
// wave in each vertex, and before using it the current one is added with
// average_weight, from 0 to 1 (then the previous ones are not read). While something covers a vertex it has no waves. For the energy, the
// electric field, the current, the work and the charge it is only a copy of the result. Returns the highest value, without sign.
float simulationWriteQuantity(const Simulation* simulation, ThreadPool* pool, int thread_count, Quantity quantity, float* averages, float average_weight,
                              float* vertices, int vertices_per_side, float solid_value);
// Before anything that uses the energy or the electric field: with charges that go through absorbing edges, part of it is only
// computed when it is needed. Without them it does nothing. It uses what is free in the scratch arena of simulationInitialize
void simulationUpdateStaticField(Simulation* simulation, ThreadPool* pool, int thread_count, bool is_exact);
// Energy of the force between the cores of the charges, see ChargeCores
double simulationCoreEnergy(const Simulation* simulation, ThreadPool* pool, int thread_count);
// Energy of the fields in the domain at this moment, in the units of the one of the charges. The electric one has the field of each charge alone, that
// is there although nothing pushes it
void simulationFieldEnergy(const Simulation* simulation, ThreadPool* pool, int thread_count, double* electric, double* magnetic);
// Energy per unit of time that the currents of the lenses that conduct turn into heat, at this moment
double simulationHeatPower(const Simulation* simulation, ThreadPool* pool, int thread_count);
double simulationBatteryPower(const Simulation* simulation, ThreadPool* pool, int thread_count); // what the batteries give to the currents, negative if they are being charged
// Electric field of every vertex at this moment, with its x and y components together. It is 0 in what the solid covers
void simulationElectricField(const Simulation* simulation, ThreadPool* pool, int thread_count, float* electric_field, int vertices_per_side);
void simulationCurrent(const Simulation* simulation, ThreadPool* pool, int thread_count, float* current, int vertices_per_side); // the same for the current
// What each shape that conducts turns into heat, and what it gives if it is a battery, in each unit of time. Both have MAX_SHAPES
void simulationElementPowers(const Simulation* simulation, ThreadPool* pool, int thread_count, double* heats, double* batteries);
// Charge in a rectangle between two corners: what comes out of it of the electric displacement. Its sides can't cross solids. The corners go to the closest centers of cells
double simulationAreaCharge(const Simulation* simulation, Vector2 corner, Vector2 opposite);
// Magnetic flux across it. What it decreases in each unit of time is the voltage around it, counterclockwise
double simulationAreaFlux(const Simulation* simulation, Vector2 corner, Vector2 opposite);
// From the next step on. Nothing happens if the shape is not a switch
void simulationSetSwitch(Simulation* simulation, int shape, bool is_closed);
// Integral of the electric field from start to end, through the faces of the cells that are closest to the line: what a voltmeter shows with the first end in start. If the magnetic
// field changes it depends on the path. The ends go to the closest corner of a cell
double simulationVoltage(const Simulation* simulation, Vector2 start, Vector2 end);
// Current that crosses the line, positive towards the left of who goes along it: the one of the lenses that conduct and the one of the moving charges. total also has the
// displacement current, that goes on between the plates of a capacitor. It is only right if the line doesn't cross solids. The ends go to the closest center of a cell
double simulationLineCurrent(const Simulation* simulation, Vector2 start, Vector2 end, double* total);
float simulationDisplacement(const Simulation* simulation, ThreadPool* pool, int thread_count, float* displacement, int vertices_per_side); // and for D, the permittivity multiplied by the electric field. Returns the strongest one
// Charge for each unit of length at a point of the surface of an obstacle or an edge, from the result of simulationDisplacement: D across it, since there is none in the solid. If it is
// thinner than some cells it is the sum of its two sides. The normal can go to any side. NaN out of the domain, and if there is solid at both sides
float simulationSolidSurfaceCharge(const Simulation* simulation, const float* displacement, int vertices_per_side, Vector2 point, Vector2 normal);
// The charge in the squares that the surfaces of conductors cross, and the same for each unit of length at a point of one. What is there for each unit of area doesn't count: densities is
// the result of simulationWriteQuantity with QUANTITY_CHARGE. NaN where there is no surface, and where the squares are not simple
void simulationUpdateSquareCharges(Simulation* simulation, ThreadPool* pool, int thread_count);
float simulationConductorSurfaceCharge(const Simulation* simulation, const float* densities, int vertices_per_side, Vector2 point, Vector2 normal);
// Energy flow of every vertex, with its x and y components together. The current one is added to
// flows like in the averages of simulationWriteQuantity. What the solid covers counts as no flow, so the
// integral of the flow along a line is all the energy that crosses it. Unless vertices is null, it
// also writes there how strong the flow is, and returns the maximum.
float simulationAverageFlow(const Simulation* simulation, ThreadPool* pool, int thread_count, float* flows, float average_weight,
                            float* vertices, int vertices_per_side, float solid_value);

// ---- For other ways to show the fields, see potential.h and electric_lines.h ----

// All the slopes of a row of the grid, multiplied by the size of a cell, at the instant of the wave, with the static field that is only
// shown. The columns of the domain start at 1, like its rows after first_row, and left has one more
void simulationReadSlopes(const Simulation* simulation, int row, float* left, float* bottom);
// Position and velocity of a charge at some time. For the ones that the fields push it has to be near the one of the simulation
Vector2 simulationChargePosition(const Simulation* simulation, const Charge* charge, double time, Vector2* velocity);
// Where a charge leaves through an absorbing edge its field can't follow it, and that is like a sudden stop. It
// disappears little by little before, and what this sends is much weaker and longer
double simulationChargePresence(const Simulation* simulation, Vector2 position);
// All the charges at the instant of the wave, with what the absorbing edges leave of each one, that can be 0. Returns how many, at most MAX_TOTAL_COPIES
int simulationShownCharges(const Simulation* simulation, StillCharge* charges);
// How open the left and the lower face of each cell of the domain are, by the stiffness: 1 outside of the lenses, and 0 next to solids. Where the
// slope jumps, the diagonal fluxes are shared out between the faces
void simulationFaceFluxes(const Simulation* simulation, float* left, float* bottom);
// The charge of the lenses that conduct at the instant of the wave, almost all of it in their surface, without the one of the charges of simulationShownCharges, that are
// charges. Each value is what there is closest to a corner of a grid with some side, from the lower left corner of the domain and without the last ones
void simulationConductorCharges(const Simulation* simulation, ThreadPool* pool, int thread_count, const StillCharge* charges, int charge_count, int side, Real* result);

// Fluxes between the cells of the domain, relative to the ones of a face outside of the lenses. Each level joins four cells of the
// previous one. All the arrays have one more cell in each side
struct FieldLevel {
    int cells_per_side;
    Real *left, *bottom, *diagonal, *inverse_diagonal; // the diagonal also has what goes to walls with a fixed value
    Real *solution, *source, *residual;
};

// The cells around the domain have the ones of the other side if it is periodic. Each thread does it with its rows
void fieldWrapRows(const bool is_periodic[2], Real* values, int n, int first_row, int last_row);
// All the threads of a task call them. The first level has its fluxes, and in the diagonal only what goes to walls. This adds the rest and makes the other levels
void fieldLevelsPrepare(ThreadPool* pool, int thread_index, int thread_count, FieldLevel* levels, int level_count);
// A cycle, from the finest level to the coarsest one and back: an approximate solution of the first level for its source
void fieldLevelsCycle(ThreadPool* pool, int thread_index, int thread_count, const bool is_periodic[2], const FieldLevel* levels, int level_count);
