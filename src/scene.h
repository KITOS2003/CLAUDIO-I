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
};

// Equidistant copies of an object along a line. The object is the first one.
struct Repeater {
    Vector2 step; // from each copy to the next one
    int64_t count; // 1 if it is not repeated. With 64 bits there is no padding, scenes are compared with memcmp
};

// Closed contour: every curve starts where the previous one ends.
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

// Part of the initial state or, with a frequency, the source of a beam: from its
// center, a wave goes only in its direction with the profile
// height * exp(-(distance to the axis / radius)^2). Other waves go through it.
struct Pulse {
    Vector2 center;
    double radius, height;
    Repeater repeater;
    double angular_frequency; // 0 if it is not a beam
    double direction;         // of a beam, in degrees
};

enum DomainEdge { EDGE_LEFT, EDGE_RIGHT, EDGE_BOTTOM, EDGE_TOP };

const int MAX_BOUNDARY_CONDITIONS = 32;
const int MAX_SHAPES = 64;
const int MAX_CURVES = 512;
const int MAX_PULSES = 16;
const int MAX_COPIES = 100; // of a repeater

// The domain is the square [-1, 1] x [-1, 1]. Shapes may overlap each other and
// the edges of the domain. Walls thinner than two cells are not resolved.
struct Scene {
    double wave_speed;
    double damping; // adds -damping * du/dt to the equation
    BoundaryCondition boundary_conditions[MAX_BOUNDARY_CONDITIONS];
    int boundary_condition_count;
    int edge_conditions[4]; // indexed by DomainEdge
    Shape shapes[MAX_SHAPES];
    int shape_count;
    Curve curves[MAX_CURVES];
    int curve_count;
    Pulse pulses[MAX_PULSES]; // and beams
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
void sceneAddPulse(Scene* scene, Vector2 center, double radius, double height);
void sceneAddBeam(Scene* scene, Vector2 center, double radius, double height, double direction, double angular_frequency);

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
void sceneItemsBounds(const Scene* scene, SceneItems items, Vector2* low, Vector2* high, double rotation = 0.0);
// copy will have only the items, and all the boundary conditions.
void sceneCopyItems(Scene* copy, const Scene* scene, SceneItems items);
// Adds everything in copy, that can come from another scene. Boundary conditions
// are matched by name, the ones that don't exist are added. Without space for all
// of it returns false and changes nothing.
bool scenePasteItems(Scene* scene, const Scene* copy, Vector2 offset, SceneItems* pasted);
// Of a single shape or pulse. Changing it keeps the center of all the copies.
Repeater sceneGetRepeater(const Scene* scene, SceneItems item);
void sceneSetRepeater(Scene* scene, SceneItems item, Repeater repeater);
// Keeps the rotation it has, that will not come from its curves anymore.
void sceneFreeForm(Scene* scene, int shape_index);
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
// From the center of a biconvex lens to where it focuses the rays close to its axis.
// Negative if it spreads them, infinite if it does nothing.
double sceneFocalDistance(const Scene* scene, int shape_index);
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
