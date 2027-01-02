#pragma once

#include <stddef.h>
#include <stdint.h>

struct Vector2 {
    double x, y;
};

enum BoundaryType {
    BOUNDARY_DIRICHLET, // u = value
    BOUNDARY_NEUMANN,   // du/dn = value, with n pointing out of the fluid
    BOUNDARY_ABSORBING, // du/dn = -(1/c) du/dt, waves leave (exact at normal incidence)
    BOUNDARY_PERIODIC,  // only for opposite edges of the domain
};

// value(t) = offset + amplitude * sin(angular_frequency * t + phase)
// phase is in degrees, like all the angles of a scene.
struct BoundaryCondition {
    BoundaryType type;
    double offset, amplitude, angular_frequency, phase;
    char name[32]; // unique and without spaces
};

enum CurveType {
    CURVE_LINE,             // x0 y0 x1 y1
    CURVE_QUADRATIC_BEZIER, // x0 y0 ... x2 y2
    CURVE_CUBIC_BEZIER,     // x0 y0 ... x3 y3
    CURVE_ELLIPSE,          // center_x center_y radius_x radius_y rotation, t is the angle
    CURVE_PARABOLA,         // vertex_x vertex_y curvature rotation, t is x: y = curvature * x^2
    CURVE_CUSTOM,           // any function, only available from the code
};

struct Curve {
    CurveType type;
    double parameters[8];
    Vector2 (*evaluate)(const double* parameters, double t); // only for CURVE_CUSTOM
    double t_start, t_end;
    int boundary_condition;
};

enum ShapeType {
    SHAPE_OBSTACLE,  // the inside is solid
    SHAPE_CONTAINER, // the outside is solid. With several, only what is outside of all of them
    SHAPE_LENS,      // the waves have other speed inside. Where several overlap, the one of the last
};

enum ShapeForm {
    FORM_FREE,
    FORM_RECTANGLE, // four lines, with the corners counterclockwise
    FORM_CIRCLE,    // a whole ellipse with equal radii
    FORM_MIRROR,    // a symmetric parabola and the three lines of its back
    FORM_BICONVEX,  // two equal circular arcs, the usual section of a lens
    FORM_GRATING,   // a line of rectangles with the same distance between them, the first and the last longer
};

// The places of the copies when there are several rows
enum RepeaterPattern {
    PATTERN_GRID,       // square, rectangular or oblique, depending on the steps
    PATTERN_TRIANGULAR, // odd rows are moved half a step
    PATTERN_HONEYCOMB,  // triangular without one of every three
    PATTERN_KAGOME,     // triangular without one of every four
};

// Copies of an object along a line, or in several rows. The object is the first one, and
// always stays in its place. With 64 bits there is no padding, scenes are compared with memcmp
struct Repeater {
    Vector2 step;  // from each copy to the next one of its row
    int64_t count; // in each row, 1 if it is not repeated
    Vector2 row_step;   // from each row to the next one
    int64_t row_count;  // 0 if they are only a line
    int64_t pattern;    // RepeaterPattern
    double disorder;    // each copy moves at random up to this fraction of the step
    int64_t seed;       // other one, other random places
};

// Closed contour: every curve starts where the previous one ends. Only gratings have several,
// of 4 lines each one.
// The whole shape, with all its copies, turns around a point that goes with it. At the start of the
// simulation it is where it was drawn. Without a frequency it moves at a constant velocity, with it
// this is the velocity at the start of an oscillation along a line. Zeros if it does not move.
struct Motion {
    Vector2 velocity;
    double angular_frequency;
    double angular_velocity; // degrees per unit of time, counterclockwise
    Vector2 center_offset;   // from the center of the shape, see sceneShapeCenter, to the point it turns around
    // If it is not 0 the waves push it: it is its mass for each unit of area, relative to the medium outside of
    // the lenses. Then the velocity is only the first one, and the rest are zeros
    double free_density;
    // The same for a charge: if it is not 0 the electric and the magnetic field push it, with the Lorentz force, and this is all its mass
    double free_mass;
};

// Where a motion has taken something at some time, and how fast it goes there
struct Placement {
    Vector2 center, offset; // the center at the start, and how far it is from it now
    double cosine, sine;    // of the angle
    Vector2 velocity;
    double angular_velocity; // in radians
};

struct Shape {
    ShapeType type;
    int first_curve, curve_count;
    ShapeForm form; // the editor keeps it, sceneValidate checks it
    Repeater repeater;
    double rotation; // how much it has been rotated, in degrees. Only for free forms that are not a whole ellipse, the others have their own
    double wave_speed; // only for lenses, 0 in the others
    // Of a lens, 0 in the others: slope of u in the normal direction of its boundary, inside divided
    // by outside. 1 is a membrane with other mass, or light with its electric field out of the
    // plane. The square of the refractive index is light with its magnetic field out of the plane.
    // With sound it is the density, relative to the one outside.
    double slope_ratio;
    // Of a lens: inside of it there is a current of this by the electric field. 0 is an insulator. The unit is such that what is in the electric
    // displacement decays at a rate of conductivity / slope_ratio
    double conductivity;
    // Of a lens that conducts, 0 in the others: a battery. Besides the electric field something else pushes its charges, as if there was this one too, so the current is
    // conductivity * (E + electromotive_field). The direction is in degrees, from the one of the shape (see sceneShapeRotation), from the negative end to the positive one
    double electromotive_field, electromotive_direction;
    // It is multiplied by cos(frequency * time + phase), with the phase in degrees, and while it starts also by something that goes up smoothly from 0 to 1. With 0 in all
    // of them it is always there, from the start
    double electromotive_frequency, electromotive_phase, electromotive_rise_time;
    // Of a lens that conducts. While a switch is open it doesn't: it is an insulator with the same permittivity. It can be opened and closed at any moment, see
    // simulationSetSwitch. And if switch_time is more than 0 it changes by itself then
    int is_switch, starts_open; // 0 or 1
    double switch_time;
    Motion motion;
};

struct Rectangle {
    Vector2 center;
    double width, height, rotation;
};

struct Mirror {
    Vector2 vertex;
    double focus;     // distance from the vertex
    double width;     // of the opening. Its depth is width^2 / (16 focus)
    double thickness; // behind the vertex
    double rotation;  // direction where it opens, in degrees
};

struct Biconvex {
    Vector2 center;
    double height, thickness; // the thickness, in the direction of its axis, is not greater
    double rotation;          // of its axis, in degrees
};

// A wall with slits. Of a single one, the spacing is only two times its width
struct Grating {
    Vector2 center;
    int slit_count;
    double slit_width, spacing; // the spacing is between the centers of the slits
    double length, thickness;   // of all of it. The thickness is in the direction of its axis
    double rotation;            // of its axis, in degrees
};

// Part of the initial state or, with a frequency, the source of a beam: from its
// center, a wave goes only in its direction with the profile
// height * exp(-(distance to the axis / radius)^2). Other waves go through it.
//
// It can also be an electric charge that moves in the plane, with the density
// height * exp(-(distance / radius)^2) / (pi radius^2). Then u is the magnetic field, out of the plane, of the
// waves and of the current. Neumann boundaries are perfect conductors, and glass is a lens
// with a slope ratio equal to the square of its refractive index.
struct Pulse {
    Vector2 center;
    double radius, height;
    Repeater repeater;
    double angular_frequency; // 0 if it is not a beam
    double direction;         // of a beam, in degrees
    double focus_distance;    // from the center to where the beam is narrowest. 0 if it is there, without converging
    int64_t is_charge;        // 64 bits without padding
    Motion motion;            // of a charge. It can be faster than the waves
};

enum DomainEdge { EDGE_LEFT, EDGE_RIGHT, EDGE_BOTTOM, EDGE_TOP };

const int MAX_BOUNDARY_CONDITIONS = 32;
const int MAX_SHAPES = 64;
const int MAX_CURVES = 512;
const int MAX_PULSES = 16;
const double MAX_CHARGE_SPEED = 10.0; // relative to the waves outside of the lenses
const double MIN_COLLISION_CORE = 0.125;
const double MAX_RELATIVISTIC_SPEED = 0.9999; // the first one of dynamic charges, with charges_are_relativistic
const double MIN_FREE_MASS = 1e-6, MAX_FREE_MASS = 1e12;
const double MAX_CONDUCTIVITY = 1e6;
const double MAX_ELECTROMOTIVE_FIELD = 1e4;
const double MAX_ELECTROMOTIVE_FREQUENCY = 1e3;
const int MAX_SLITS = 60;
const int MAX_COPIES = 2500;        // of a repeater, with the places that its pattern leaves empty
const int MAX_TOTAL_COPIES = 10000; // of all of them

// The domain is the square [-1, 1] x [-1, 1]. Shapes may overlap each other and
// the edges of the domain. Walls thinner than two cells are not resolved.
struct Scene {
    double wave_speed;
    double damping; // adds -damping * du/dt to the equation
    // Dynamic charges are wide and collide softly. With a core they push each other as if their radius was this part of it, and with the waves nothing changes.
    // From MIN_COLLISION_CORE to 1, and 0 is the same as 1
    double collision_core;
    BoundaryCondition boundary_conditions[MAX_BOUNDARY_CONDITIONS];
    int boundary_condition_count;
    int edge_conditions[4]; // indexed by DomainEdge
    int charges_are_relativistic; // 0 or 1. The dynamic ones have the momentum of relativity, with the speed of light outside of the lenses
    // 0 or 1. The charges that there are at the start have already moved the ones of the lenses that conduct, and there is no field inside of them. With 1
    // that only starts then
    int64_t conductors_start_unscreened; // 64 bits without padding
    Shape shapes[MAX_SHAPES];
    int shape_count;
    Curve curves[MAX_CURVES];
    int curve_count;
    Pulse pulses[MAX_PULSES]; // and beams and charges
    int pulse_count;
};

Curve curveLine(Vector2 start, Vector2 end);
Curve curveQuadraticBezier(Vector2 p0, Vector2 p1, Vector2 p2);
Curve curveCubicBezier(Vector2 p0, Vector2 p1, Vector2 p2, Vector2 p3);
Curve curveEllipseArc(Vector2 center, double radius_x, double radius_y, double rotation, double start_angle, double end_angle);
// y = curvature * x^2 for x from x_start to x_end, then rotated and moved to vertex.
Curve curveParabolaArc(Vector2 vertex, double rotation, double curvature, double x_start, double x_end);

Vector2 curveEvaluate(const Curve* curve, double t);
Vector2 curveDerivative(const Curve* curve, double t);

// Several shapes and pulses, with a bit for each index
struct SceneItems {
    uint64_t shapes, pulses;
};
static_assert(MAX_SHAPES <= 64 && MAX_PULSES <= 64);

// Returns false and explains why in error if the scene can't be simulated.
bool sceneValidate(const Scene* scene, char* error, size_t error_size);

// Returns the index of the new condition. Without a name it gets a default one.
int sceneAddBoundaryCondition(Scene* scene, BoundaryCondition condition);
void sceneBeginShape(Scene* scene, ShapeType type); // adds curves to the last shape
void sceneSetShapeType(Scene* scene, int shape_index, ShapeType type); // new lenses start with a refractive index of 1.5 and a continuous slope
void sceneAddCurve(Scene* scene, int boundary_condition, Curve curve);
void sceneAddEllipse(Scene* scene, ShapeType type, int boundary_condition, Vector2 center, double radius_x, double radius_y, double rotation);
void sceneAddCircle(Scene* scene, ShapeType type, int boundary_condition, Vector2 center, double radius);
void sceneAddRectangle(Scene* scene, ShapeType type, int boundary_condition, Rectangle rectangle);
void sceneAddMirror(Scene* scene, ShapeType type, int boundary_condition, Mirror mirror);
void sceneAddBiconvex(Scene* scene, ShapeType type, int boundary_condition, Biconvex biconvex);
void sceneAddGrating(Scene* scene, ShapeType type, int boundary_condition, Grating grating);
void sceneAddPulse(Scene* scene, Vector2 center, double radius, double height);
void sceneAddBeam(Scene* scene, Vector2 center, double radius, double height, double direction, double angular_frequency);
void sceneAddCharge(Scene* scene, Vector2 center, double radius, double charge, Motion motion);
// Diffraction doesn't let a beam converge further than this
double beamMaxFocusDistance(double radius, double wave_number);
// Radius of a converging beam at its focus. Further distances than the maximum count as it.
double beamFocusRadius(double radius, double focus_distance, double wave_number);

// Editing. Indices of curves are relative to their shape. Adding or removing
// curves makes the form of the shape free.
void sceneInsertCurve(Scene* scene, int shape_index, int curve_index, Curve curve);
void sceneRemoveCurve(Scene* scene, int shape_index, int curve_index);
void sceneRemoveShape(Scene* scene, int shape_index);
void sceneTranslateShape(Scene* scene, int shape_index, Vector2 offset);
// Around center, with the rotation in degrees. Does nothing to custom curves.
void sceneRotateAndScaleShape(Scene* scene, int shape_index, Vector2 center, double rotation, double scale);
void sceneTranslateItems(Scene* scene, SceneItems items, Vector2 offset);
void sceneRotateAndScaleItems(Scene* scene, SceneItems items, Vector2 center, double rotation, double scale);
void sceneRemoveItems(Scene* scene, SceneItems items);
// Box that contains them. Without items, low is greater than high. With a rotation, in
// degrees, the axes of the box and the coordinates of its corners are rotated.
void sceneItemsBounds(const Scene* scene, SceneItems items, Vector2* low, Vector2* high, double rotation = 0.0, bool is_only_first = false); // of the copies
// copy will have only the items, and all the boundary conditions.
void sceneCopyItems(Scene* copy, const Scene* scene, SceneItems items);
// Adds everything in copy, that can come from another scene. Boundary conditions
// are matched by name, the ones that don't exist are added. Without space for all
// of it returns false and changes nothing.
bool scenePasteItems(Scene* scene, const Scene* copy, Vector2 offset, SceneItems* pasted);
// How many places a repeater has. Some patterns leave a few empty: then repeaterOffset returns
// false. offset is the distance to the first copy, without the random part if is_exact.
int repeaterPlaceCount(const Repeater* repeater);
bool repeaterOffset(const Repeater* repeater, int copy, Vector2* offset, bool is_exact = false);
bool motionIsStill(const Motion* motion);
Placement motionPlacement(const Motion* motion, Vector2 shape_center, double time);
Vector2 placementPoint(const Placement* placement, Vector2 point); // where a point of the shape is
Vector2 placementVelocity(const Placement* placement, Vector2 point); // of that point of the shape
Vector2 placementInversePoint(const Placement* placement, Vector2 position); // the point of the shape that is there
int repeaterCopyCount(const Repeater* repeater); // without the empty places
Vector2 repeaterCenter(const Repeater* repeater); // of the whole set, from the first copy
// Box of all the offsets, with its axes rotated
void repeaterBounds(const Repeater* repeater, double rotation, Vector2* low, Vector2* high);
void repeaterSetStep(Repeater* repeater, Vector2 step); // turns and resizes the rows too
// Step between rows that makes the pattern regular: squares, or equilateral triangles
Vector2 repeaterRegularRowStep(const Repeater* repeater);
// Of a single shape or pulse. Changing it keeps the center of all the copies.
Repeater sceneGetRepeater(const Scene* scene, SceneItems item);
void sceneSetRepeater(Scene* scene, SceneItems item, Repeater repeater);
// Keeps the rotation it has, that will not come from its curves anymore. Not for gratings, with several contours.
void sceneFreeForm(Scene* scene, int shape_index);
// Of all its copies. It keeps its place in the shape when it is moved, rotated or resized
Vector2 sceneShapeCenter(const Scene* scene, int shape_index);
Vector2 scenePulseCenter(const Pulse* pulse); // also of all its copies
// The same motion for all the shapes and charges, turning around the same point
void sceneSetMotion(Scene* scene, SceneItems items, Motion motion, Vector2 turning_point);
// Turns every copy in its place, around a center that is given for the first one.
void sceneRotateCopies(Scene* scene, int shape_index, Vector2 center, double rotation);
// Only for shapes with that form. The lines keep their boundary conditions.
Rectangle sceneGetRectangle(const Scene* scene, int shape_index);
void sceneSetRectangle(Scene* scene, int shape_index, Rectangle rectangle);
Mirror sceneGetMirror(const Scene* scene, int shape_index);
void sceneSetMirror(Scene* scene, int shape_index, Mirror mirror);
bool sceneIsMirror(const Scene* scene, int shape_index); // its curves are the ones of a mirror, with any form
Biconvex sceneGetBiconvex(const Scene* scene, int shape_index);
void sceneSetBiconvex(Scene* scene, int shape_index, Biconvex biconvex);
bool sceneIsBiconvex(const Scene* scene, int shape_index);
Grating sceneGetGrating(const Scene* scene, int shape_index);
// The scene must have space for the curves of the new slits, 4 for each one
void sceneSetGrating(Scene* scene, int shape_index, Grating grating);
bool sceneIsGrating(const Scene* scene, int shape_index);
double gratingMinLength(const Grating* grating); // what the slits need
// Turns each wall into a rectangle, in the places after the grating. Without space returns false and changes nothing.
bool sceneSeparateGrating(Scene* scene, int shape_index, SceneItems* walls);
// Index in the shape of the curve that starts where another one ends
int shapeNextCurve(const Shape* shape, int curve_index);
// From the center of a biconvex lens to where it focuses the rays close to its axis.
// Negative if it spreads them, infinite if it does nothing.
double sceneFocalDistance(const Scene* scene, int shape_index);
// How far a wave gets into a lens that conducts until it has 1 / e of its height, and how long its charges take to go to its surface. Infinite in insulators
double sceneSkinDepth(const Scene* scene, int shape_index, double angular_frequency);
double sceneRelaxationTime(const Scene* scene, int shape_index);
double sceneShapeRotation(const Scene* scene, int shape_index); // in degrees, of any form
Vector2 sceneElectromotiveField(const Scene* scene, int shape_index); // as the electric field
double sceneLensDensity(const Scene* scene, int shape_index); // relative to the one outside: the square of its refractive index
bool sceneIsEllipse(const Scene* scene, int shape_index); // a single curve, that is a whole ellipse
void sceneTurnIntoCircle(Scene* scene, int shape_index); // only for whole ellipses, keeps the area
// Lines and Bezier curves have free ends, they can be moved without changing the
// rest of the curve. This moves the free ends of a shape so that its curves are
// joined again after changing one of them.
void sceneJoinCurves(Scene* scene, int shape_index, int changed_curve);
bool curveHasFreeEnds(const Curve* curve);
int curvePointCount(const Curve* curve); // of lines and Bezier curves
// Line or Bezier curve that best matches a part of any curve, exact when possible.
Curve curveApproximate(const Curve* curve, CurveType type, double t_start, double t_end);
