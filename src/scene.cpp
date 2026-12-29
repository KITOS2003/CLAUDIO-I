#include "scene.h"
#include "base.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static const double RADIANS_PER_DEGREE = M_PI / 180.0;

Curve curveLine(Vector2 start, Vector2 end) {
    return {CURVE_LINE, {start.x, start.y, end.x, end.y}, nullptr, 0.0, 1.0, 0};
}

Curve curveQuadraticBezier(Vector2 p0, Vector2 p1, Vector2 p2) {
    return {CURVE_QUADRATIC_BEZIER, {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y}, nullptr, 0.0, 1.0, 0};
}

Curve curveCubicBezier(Vector2 p0, Vector2 p1, Vector2 p2, Vector2 p3) {
    return {CURVE_CUBIC_BEZIER, {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y}, nullptr, 0.0, 1.0, 0};
}

Curve curveEllipseArc(Vector2 center, double radius_x, double radius_y, double rotation, double start_angle, double end_angle) {
    return {CURVE_ELLIPSE, {center.x, center.y, radius_x, radius_y, rotation}, nullptr, start_angle, end_angle, 0};
}

Curve curveParabolaArc(Vector2 vertex, double rotation, double curvature, double x_start, double x_end) {
    return {CURVE_PARABOLA, {vertex.x, vertex.y, curvature, rotation}, nullptr, x_start, x_end, 0};
}

Vector2 curveEvaluate(const Curve* curve, double t) {
    const double* p = curve->parameters;
    const double s = 1.0 - t;
    switch (curve->type) {
        case CURVE_LINE: return {s * p[0] + t * p[2], s * p[1] + t * p[3]};
        case CURVE_QUADRATIC_BEZIER: {
            double b0 = s * s, b1 = 2.0 * s * t, b2 = t * t;
            return {b0 * p[0] + b1 * p[2] + b2 * p[4], b0 * p[1] + b1 * p[3] + b2 * p[5]};
        }
        case CURVE_CUBIC_BEZIER: {
            double b0 = s * s * s, b1 = 3.0 * s * s * t, b2 = 3.0 * s * t * t, b3 = t * t * t;
            return {b0 * p[0] + b1 * p[2] + b2 * p[4] + b3 * p[6], b0 * p[1] + b1 * p[3] + b2 * p[5] + b3 * p[7]};
        }
        case CURVE_ELLIPSE: {
            double x = p[2] * cos(t * RADIANS_PER_DEGREE), y = p[3] * sin(t * RADIANS_PER_DEGREE);
            double c = cos(p[4] * RADIANS_PER_DEGREE), d = sin(p[4] * RADIANS_PER_DEGREE);
            return {p[0] + x * c - y * d, p[1] + x * d + y * c};
        }
        case CURVE_PARABOLA: {
            double y = p[2] * t * t;
            double c = cos(p[3] * RADIANS_PER_DEGREE), d = sin(p[3] * RADIANS_PER_DEGREE);
            return {p[0] + t * c - y * d, p[1] + t * d + y * c};
        }
        case CURVE_CUSTOM: return curve->evaluate(p, t);
    }
    return {};
}

Vector2 curveDerivative(const Curve* curve, double t) {
    const double* p = curve->parameters;
    const double s = 1.0 - t;
    switch (curve->type) {
        case CURVE_LINE: return {p[2] - p[0], p[3] - p[1]};
        case CURVE_QUADRATIC_BEZIER: {
            double b0 = 2.0 * s, b1 = 2.0 * t;
            return {b0 * (p[2] - p[0]) + b1 * (p[4] - p[2]), b0 * (p[3] - p[1]) + b1 * (p[5] - p[3])};
        }
        case CURVE_CUBIC_BEZIER: {
            double b0 = 3.0 * s * s, b1 = 6.0 * s * t, b2 = 3.0 * t * t;
            return {b0 * (p[2] - p[0]) + b1 * (p[4] - p[2]) + b2 * (p[6] - p[4]), b0 * (p[3] - p[1]) + b1 * (p[5] - p[3]) + b2 * (p[7] - p[5])};
        }
        case CURVE_ELLIPSE: {
            double x = -p[2] * sin(t * RADIANS_PER_DEGREE) * RADIANS_PER_DEGREE, y = p[3] * cos(t * RADIANS_PER_DEGREE) * RADIANS_PER_DEGREE;
            double c = cos(p[4] * RADIANS_PER_DEGREE), d = sin(p[4] * RADIANS_PER_DEGREE);
            return {x * c - y * d, x * d + y * c};
        }
        case CURVE_PARABOLA: {
            double slope = 2.0 * p[2] * t;
            double c = cos(p[3] * RADIANS_PER_DEGREE), d = sin(p[3] * RADIANS_PER_DEGREE);
            return {c - slope * d, d + slope * c};
        }
        case CURVE_CUSTOM: {
            double step = 1e-6 * (curve->t_end - curve->t_start);
            Vector2 low = curve->evaluate(p, t - step), high = curve->evaluate(p, t + step);
            return {(high.x - low.x) / (2.0 * step), (high.y - low.y) / (2.0 * step)};
        }
    }
    return {};
}

bool sceneValidate(const Scene* scene, char* error, size_t error_size) {
    const double max_coordinate = 10.0; // far outside of the domain curves only waste memory
    if (!(scene->wave_speed >= 1e-3 && scene->wave_speed <= 1e3)) {
        snprintf(error, error_size, "the wave speed must be between 0.001 and 1000");
        return false;
    }
    if (!(scene->damping >= 0.0 && scene->damping <= 1e3)) {
        snprintf(error, error_size, "the damping must be between 0 and 1000");
        return false;
    }

    for (int i = 0; i < scene->boundary_condition_count; i++) {
        const BoundaryCondition* condition = &scene->boundary_conditions[i];
        bool is_finite = isfinite(condition->offset) && isfinite(condition->amplitude) && isfinite(condition->angular_frequency) && isfinite(condition->phase);
        if (!is_finite) {
            snprintf(error, error_size, "boundary '%s' has invalid values", condition->name);
            return false;
        }
        if (!condition->name[0] || strpbrk(condition->name, " \t\r\n#")) {
            snprintf(error, error_size, "the name of boundary %d is empty or has spaces or #", i + 1);
            return false;
        }
        for (int j = 0; j < i; j++) {
            if (strcmp(condition->name, scene->boundary_conditions[j].name) != 0) continue;
            snprintf(error, error_size, "there are two boundaries called '%s'", condition->name);
            return false;
        }
    }
    for (int i = 0; i < 4; i++) {
        if (scene->edge_conditions[i] < 0 || scene->edge_conditions[i] >= scene->boundary_condition_count) {
            snprintf(error, error_size, "an edge of the domain has no boundary");
            return false;
        }
    }
    for (int axis = 0; axis < 2; axis++) {
        bool low = scene->boundary_conditions[scene->edge_conditions[2 * axis]].type == BOUNDARY_PERIODIC;
        bool high = scene->boundary_conditions[scene->edge_conditions[2 * axis + 1]].type == BOUNDARY_PERIODIC;
        if (low == high) continue;
        snprintf(error, error_size, "periodic boundaries must be used in both opposite edges");
        return false;
    }
    for (int i = 0; i < scene->pulse_count; i++) {
        const Pulse* pulse = &scene->pulses[i];
        if (pulse->radius > 0.0 && isfinite(pulse->radius) && isfinite(pulse->height) && isfinite(pulse->center.x) && isfinite(pulse->center.y)) continue;
        snprintf(error, error_size, "pulse %d needs a positive radius", i + 1);
        return false;
    }

    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (shape->curve_count == 0) {
            snprintf(error, error_size, "shape %d has no curves", i + 1);
            return false;
        }
        for (int j = 0; j < shape->curve_count; j++) {
            const Curve* curve = &scene->curves[shape->first_curve + j];
            const Curve* next = &scene->curves[shape->first_curve + (j + 1) % shape->curve_count];
            if (curve->boundary_condition < 0 || curve->boundary_condition >= scene->boundary_condition_count) {
                snprintf(error, error_size, "curve %d of shape %d has no boundary", j + 1, i + 1);
                return false;
            }
            if (scene->boundary_conditions[curve->boundary_condition].type == BOUNDARY_PERIODIC) {
                snprintf(error, error_size, "periodic boundaries are only allowed at the edges of the domain (shape %d)", i + 1);
                return false;
            }
            if (curve->type == CURVE_ELLIPSE && !(curve->parameters[2] > 0.0 && curve->parameters[3] > 0.0)) {
                snprintf(error, error_size, "the radii of curve %d of shape %d must be positive", j + 1, i + 1);
                return false;
            }
            if (curve->type == CURVE_ELLIPSE && !(fabs(curve->t_end - curve->t_start) <= 360.0)) {
                snprintf(error, error_size, "curve %d of shape %d covers more than 360 degrees", j + 1, i + 1);
                return false;
            }
            for (int k = 0; k <= 16; k++) {
                Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / 16.0);
                if (fabs(point.x) <= max_coordinate && fabs(point.y) <= max_coordinate) continue; // false for NaN
                snprintf(error, error_size, "curve %d of shape %d is too far from the domain", j + 1, i + 1);
                return false;
            }
            Vector2 end = curveEvaluate(curve, curve->t_end), next_start = curveEvaluate(next, next->t_start);
            if (hypot(end.x - next_start.x, end.y - next_start.y) > 1e-6) {
                snprintf(error, error_size, "shape %d is not closed: curve %d does not end where curve %d starts", i + 1, j + 1,
                         (j + 1) % shape->curve_count + 1);
                return false;
            }
        }
    }
    return true;
}

int sceneAddBoundaryCondition(Scene* scene, BoundaryCondition condition) {
    if (scene->boundary_condition_count == MAX_BOUNDARY_CONDITIONS) fatalError("the scene has too many boundary conditions");
    int index = scene->boundary_condition_count++;
    if (!condition.name[0]) snprintf(condition.name, sizeof(condition.name), "boundary_%d", index + 1);
    scene->boundary_conditions[index] = condition;
    return index;
}

void sceneBeginShape(Scene* scene, ShapeType type) {
    if (scene->shape_count == MAX_SHAPES) fatalError("the scene has too many shapes");
    scene->shapes[scene->shape_count++] = {type, scene->curve_count, 0};
}

void sceneAddCurve(Scene* scene, int boundary_condition, Curve curve) {
    if (scene->shape_count == 0) fatalError("sceneAddCurve needs a previous call to sceneBeginShape");
    if (scene->curve_count == MAX_CURVES) fatalError("the scene has too many curves");
    curve.boundary_condition = boundary_condition;
    scene->curves[scene->curve_count++] = curve;
    scene->shapes[scene->shape_count - 1].curve_count++;
}

void sceneAddEllipse(Scene* scene, ShapeType type, int boundary_condition, Vector2 center, double radius_x, double radius_y, double rotation) {
    sceneBeginShape(scene, type);
    sceneAddCurve(scene, boundary_condition, curveEllipseArc(center, radius_x, radius_y, rotation, 0.0, 360.0));
}

void sceneAddPulse(Scene* scene, Vector2 center, double radius, double height) {
    if (scene->pulse_count == MAX_PULSES) fatalError("the scene has too many pulses");
    scene->pulses[scene->pulse_count++] = {center, radius, height};
}

void sceneInsertCurve(Scene* scene, int shape_index, int curve_index, Curve curve) {
    if (scene->curve_count == MAX_CURVES) fatalError("the scene has too many curves");
    int position = scene->shapes[shape_index].first_curve + curve_index;
    memmove(&scene->curves[position + 1], &scene->curves[position], (scene->curve_count - position) * sizeof(Curve));
    scene->curves[position] = curve;
    scene->curve_count++;
    scene->shapes[shape_index].curve_count++;
    for (int i = shape_index + 1; i < scene->shape_count; i++) scene->shapes[i].first_curve++;
}

void sceneRemoveCurve(Scene* scene, int shape_index, int curve_index) {
    int position = scene->shapes[shape_index].first_curve + curve_index;
    scene->curve_count--;
    memmove(&scene->curves[position], &scene->curves[position + 1], (scene->curve_count - position) * sizeof(Curve));
    scene->shapes[shape_index].curve_count--;
    for (int i = shape_index + 1; i < scene->shape_count; i++) scene->shapes[i].first_curve--;
}

void sceneRemoveShape(Scene* scene, int shape_index) {
    while (scene->shapes[shape_index].curve_count > 0) sceneRemoveCurve(scene, shape_index, 0);
    scene->shape_count--;
    memmove(&scene->shapes[shape_index], &scene->shapes[shape_index + 1], (scene->shape_count - shape_index) * sizeof(Shape));
}

void sceneTranslateShape(Scene* scene, int shape_index, Vector2 offset) {
    const Shape* shape = &scene->shapes[shape_index];
    for (int i = 0; i < shape->curve_count; i++) {
        Curve* curve = &scene->curves[shape->first_curve + i];
        // The center of an ellipse and the vertex of a parabola are the first point
        int point_count = curveHasFreeEnds(curve) ? curvePointCount(curve) : 1;
        for (int j = 0; j < point_count; j++) {
            curve->parameters[2 * j] += offset.x;
            curve->parameters[2 * j + 1] += offset.y;
        }
    }
}

void sceneRotateAndScaleShape(Scene* scene, int shape_index, Vector2 center, double rotation, double scale) {
    const Shape* shape = &scene->shapes[shape_index];
    const double c = scale * cos(rotation * RADIANS_PER_DEGREE), d = scale * sin(rotation * RADIANS_PER_DEGREE);
    for (int i = 0; i < shape->curve_count; i++) {
        Curve* curve = &scene->curves[shape->first_curve + i];
        if (curve->type == CURVE_CUSTOM) continue;
        double* p = curve->parameters;
        int point_count = curveHasFreeEnds(curve) ? curvePointCount(curve) : 1;
        for (int j = 0; j < point_count; j++) {
            double x = p[2 * j] - center.x, y = p[2 * j + 1] - center.y;
            p[2 * j] = center.x + c * x - d * y;
            p[2 * j + 1] = center.y + d * x + c * y;
        }
        if (curve->type == CURVE_ELLIPSE) {
            p[2] *= scale;
            p[3] *= scale;
            p[4] = remainder(p[4] + rotation, 360.0);
        } else if (curve->type == CURVE_PARABOLA) {
            p[2] /= scale;
            p[3] = remainder(p[3] + rotation, 360.0);
            curve->t_start *= scale;
            curve->t_end *= scale;
        }
    }
}

void sceneJoinCurves(Scene* scene, int shape_index, int changed_curve) {
    const Shape* shape = &scene->shapes[shape_index];
    for (int i = 0; i < shape->curve_count; i++) {
        int next_index = (i + 1) % shape->curve_count;
        Curve* curve = &scene->curves[shape->first_curve + i];
        Curve* next = &scene->curves[shape->first_curve + next_index];
        bool moves_end = curveHasFreeEnds(curve) && (!curveHasFreeEnds(next) || i != changed_curve);
        if (moves_end || (i == next_index && curveHasFreeEnds(curve))) {
            Vector2 point = curveEvaluate(next, next->t_start);
            int last = curvePointCount(curve) - 1;
            curve->parameters[2 * last] = point.x;
            curve->parameters[2 * last + 1] = point.y;
        } else if (curveHasFreeEnds(next)) {
            Vector2 point = curveEvaluate(curve, curve->t_end);
            next->parameters[0] = point.x;
            next->parameters[1] = point.y;
        }
    }
}

bool curveHasFreeEnds(const Curve* curve) {
    return curve->type == CURVE_LINE || curve->type == CURVE_QUADRATIC_BEZIER || curve->type == CURVE_CUBIC_BEZIER;
}

int curvePointCount(const Curve* curve) {
    return curve->type == CURVE_LINE ? 2 : curve->type == CURVE_QUADRATIC_BEZIER ? 3 : 4;
}

Curve curveApproximate(const Curve* curve, CurveType type, double t_start, double t_end) {
    // The control points of a cubic follow from the ends and their derivatives
    double scale = (t_end - t_start) / 3.0;
    Vector2 p0 = curveEvaluate(curve, t_start), p3 = curveEvaluate(curve, t_end);
    Vector2 d0 = curveDerivative(curve, t_start), d3 = curveDerivative(curve, t_end);
    Vector2 p1 = {p0.x + d0.x * scale, p0.y + d0.y * scale}, p2 = {p3.x - d3.x * scale, p3.y - d3.y * scale};
    Curve result;
    if (type == CURVE_LINE) {
        result = curveLine(p0, p3);
    } else if (type == CURVE_QUADRATIC_BEZIER) {
        Vector2 middle = {(3.0 * (p1.x + p2.x) - p0.x - p3.x) * 0.25, (3.0 * (p1.y + p2.y) - p0.y - p3.y) * 0.25};
        result = curveQuadraticBezier(p0, middle, p3);
    } else {
        result = curveCubicBezier(p0, p1, p2, p3);
    }
    result.boundary_condition = curve->boundary_condition;
    return result;
}
