#pragma once

#include <stddef.h>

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
    SHAPE_CONTAINER, // the outside is solid
};

// Closed contour: every curve starts where the previous one ends.
struct Shape {
    ShapeType type;
    int first_curve, curve_count;
};

struct Pulse {
    Vector2 center;
    double radius, height;
};

enum DomainEdge { EDGE_LEFT, EDGE_RIGHT, EDGE_BOTTOM, EDGE_TOP };

const int MAX_BOUNDARY_CONDITIONS = 32;
const int MAX_SHAPES = 64;
const int MAX_CURVES = 512;
const int MAX_PULSES = 16;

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
    Pulse pulses[MAX_PULSES]; // initial state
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

// Returns false and explains why in error if the scene can't be simulated.
bool sceneValidate(const Scene* scene, char* error, size_t error_size);

// Returns the index of the new condition. Without a name it gets a default one.
int sceneAddBoundaryCondition(Scene* scene, BoundaryCondition condition);
void sceneBeginShape(Scene* scene, ShapeType type); // adds curves to the last shape
void sceneAddCurve(Scene* scene, int boundary_condition, Curve curve);
void sceneAddEllipse(Scene* scene, ShapeType type, int boundary_condition, Vector2 center, double radius_x, double radius_y, double rotation);
void sceneAddPulse(Scene* scene, Vector2 center, double radius, double height);

// Editing. Indices of curves are relative to their shape.
void sceneInsertCurve(Scene* scene, int shape_index, int curve_index, Curve curve);
void sceneRemoveCurve(Scene* scene, int shape_index, int curve_index);
void sceneRemoveShape(Scene* scene, int shape_index);
void sceneTranslateShape(Scene* scene, int shape_index, Vector2 offset);
// Around center, with the rotation in degrees. Does nothing to custom curves.
void sceneRotateAndScaleShape(Scene* scene, int shape_index, Vector2 center, double rotation, double scale);
// Lines and Bezier curves have free ends, they can be moved without changing the
// rest of the curve. This moves the free ends of a shape so that its curves are
// joined again after changing one of them.
void sceneJoinCurves(Scene* scene, int shape_index, int changed_curve);
bool curveHasFreeEnds(const Curve* curve);
int curvePointCount(const Curve* curve); // of lines and Bezier curves
// Line or Bezier curve that best matches a part of any curve, exact when possible.
Curve curveApproximate(const Curve* curve, CurveType type, double t_start, double t_end);
