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

bool motionIsStill(const Motion* motion) {
    return motion->velocity.x == 0.0 && motion->velocity.y == 0.0 && motion->angular_velocity == 0.0 && motion->free_density == 0.0 && motion->free_mass == 0.0;
}

Placement motionPlacement(const Motion* motion, Vector2 shape_center, double time) {
    const double frequency = motion->angular_frequency, angular_velocity = motion->angular_velocity * RADIANS_PER_DEGREE, angle = angular_velocity * time;
    const bool is_free = motion->free_density > 0.0 || motion->free_mass > 0.0;
    const double duration = is_free ? 0.0 : frequency > 0.0 ? sin(frequency * time) / frequency : time, speed = is_free ? 0.0 : frequency > 0.0 ? cos(frequency * time) : 1.0;
    Placement placement;
    placement.center = {shape_center.x + motion->center_offset.x, shape_center.y + motion->center_offset.y};
    placement.offset = {motion->velocity.x * duration, motion->velocity.y * duration};
    placement.cosine = cos(angle);
    placement.sine = sin(angle);
    placement.velocity = {motion->velocity.x * speed, motion->velocity.y * speed};
    placement.angular_velocity = angular_velocity;
    return placement;
}

Vector2 placementPoint(const Placement* placement, Vector2 point) {
    const double x = point.x - placement->center.x, y = point.y - placement->center.y;
    return {placement->center.x + placement->offset.x + placement->cosine * x - placement->sine * y, placement->center.y + placement->offset.y + placement->sine * x + placement->cosine * y};
}

Vector2 placementVelocity(const Placement* placement, Vector2 point) {
    const double x = point.x - placement->center.x, y = point.y - placement->center.y;
    return {placement->velocity.x - placement->angular_velocity * (placement->sine * x + placement->cosine * y), placement->velocity.y + placement->angular_velocity * (placement->cosine * x - placement->sine * y)};
}

Vector2 placementInversePoint(const Placement* placement, Vector2 position) {
    const double x = position.x - placement->center.x - placement->offset.x, y = position.y - placement->center.y - placement->offset.y;
    return {placement->center.x + placement->cosine * x + placement->sine * y, placement->center.y - placement->sine * x + placement->cosine * y};
}

int repeaterPlaceCount(const Repeater* repeater) {
    return (int)(repeater->count * (repeater->row_count > 1 ? repeater->row_count : 1));
}

bool repeaterOffset(const Repeater* repeater, int copy, Vector2* offset, bool is_exact) {
    const int column = copy % (int)repeater->count, row = copy / (int)repeater->count;
    const double place = repeater->pattern != PATTERN_GRID && row % 2 == 1 ? column + 0.5 : column;
    *offset = {place * repeater->step.x + row * repeater->row_step.x, place * repeater->step.y + row * repeater->row_step.y};
    if (repeater->disorder > 0.0 && copy > 0 && !is_exact) {
        // Only depends on the column and the row, so that more copies don't move the others.
        // Uniform in a disc
        uint64_t state = (uint64_t)repeater->seed * 0x9E3779B97F4A7C15u + ((uint64_t)row << 32 | (uint64_t)column);
        double random[2];
        for (double& value : random) {
            state += 0x9E3779B97F4A7C15u;
            uint64_t mixed = (state ^ state >> 30) * 0xBF58476D1CE4E5B9u;
            mixed = (mixed ^ mixed >> 27) * 0x94D049BB133111EBu;
            value = (double)((mixed ^ mixed >> 31) >> 11) / 9007199254740992.0;
        }
        const double distance = repeater->disorder * hypot(repeater->step.x, repeater->step.y) * sqrt(random[0]);
        offset->x += distance * cos(2.0 * M_PI * random[1]);
        offset->y += distance * sin(2.0 * M_PI * random[1]);
    }
    // In the coordinates of the triangular lattice, whose second axis goes to the upper right
    const int diagonal = column - row / 2;
    if (repeater->pattern == PATTERN_HONEYCOMB) return ((diagonal - row) % 3 + 3) % 3 != 1;
    if (repeater->pattern == PATTERN_KAGOME) return diagonal % 2 == 0 || row % 2 == 0;
    return true;
}

int repeaterCopyCount(const Repeater* repeater) {
    int count = 0;
    Vector2 offset;
    for (int copy = 0; copy < repeaterPlaceCount(repeater); copy++) count += repeaterOffset(repeater, copy, &offset, true);
    return count;
}

Vector2 repeaterCenter(const Repeater* repeater) {
    const bool has_rows = repeater->row_count > 1;
    const double columns = 0.5 * (double)(repeater->count - 1) + (has_rows && repeater->pattern != PATTERN_GRID ? 0.25 : 0.0);
    const double rows = has_rows ? 0.5 * (double)(repeater->row_count - 1) : 0.0;
    return {columns * repeater->step.x + rows * repeater->row_step.x, columns * repeater->step.y + rows * repeater->row_step.y};
}

void repeaterBounds(const Repeater* repeater, double rotation, Vector2* low, Vector2* high) {
    const double c = cos(rotation * RADIANS_PER_DEGREE), d = sin(rotation * RADIANS_PER_DEGREE);
    *low = *high = {0.0, 0.0};
    for (int copy = 1; copy < repeaterPlaceCount(repeater); copy++) {
        Vector2 offset;
        if (!repeaterOffset(repeater, copy, &offset)) continue;
        const double x = c * offset.x + d * offset.y, y = c * offset.y - d * offset.x;
        *low = {fmin(low->x, x), fmin(low->y, y)};
        *high = {fmax(high->x, x), fmax(high->y, y)};
    }
}

void repeaterSetStep(Repeater* repeater, Vector2 step) {
    const Vector2 before = repeater->step, row = repeater->row_step;
    const double square = before.x * before.x + before.y * before.y;
    if (square > 0.0) {
        const double c = (step.x * before.x + step.y * before.y) / square, d = (step.y * before.x - step.x * before.y) / square;
        repeater->row_step = {c * row.x - d * row.y, d * row.x + c * row.y};
    }
    repeater->step = step;
}

Vector2 repeaterRegularRowStep(const Repeater* repeater) {
    const double height = repeater->pattern == PATTERN_GRID ? 1.0 : 0.5 * sqrt(3.0);
    return {-height * repeater->step.y, height * repeater->step.x};
}

static bool repeaterValidate(const Repeater* repeater, const char* object, int number, char* error, size_t error_size) {
    const bool has_rows = repeater->row_count > 1;
    if (repeater->count >= (has_rows ? 2 : 1) && repeater->count <= MAX_COPIES && isfinite(repeater->step.x) && isfinite(repeater->step.y)
        && (repeater->count == 1 || hypot(repeater->step.x, repeater->step.y) > 1e-6)) {
        const bool has_valid_rows = repeater->row_count >= 0 && (!has_rows || (repeater->row_count <= MAX_COPIES / repeater->count
            && isfinite(repeater->row_step.x) && isfinite(repeater->row_step.y) && hypot(repeater->row_step.x, repeater->row_step.y) > 1e-6));
        if (has_valid_rows && repeater->pattern >= PATTERN_GRID && repeater->pattern <= PATTERN_KAGOME && repeater->disorder >= 0.0 && repeater->disorder <= 1.0) return true;
        snprintf(error, error_size, "the rows of the repeater of %s %d need a distance, a disorder from 0 to 1, and no more than %d places in total", object, number, MAX_COPIES);
        return false;
    }
    snprintf(error, error_size, "the repeater of %s %d needs a distance and from 1 to %d copies", object, number, MAX_COPIES);
    return false;
}

bool sceneValidate(const Scene* scene, char* error, size_t error_size) {
    if (scene->collision_core != 0.0 && !(scene->collision_core >= MIN_COLLISION_CORE && scene->collision_core <= 1.0)) {
        snprintf(error, error_size, "the collision core has to be between %g and 1", MIN_COLLISION_CORE);
        return false;
    }
    const double max_coordinate = 10.0; // far outside of the domain curves only waste memory
    if (!(scene->wave_speed >= 1e-3 && scene->wave_speed <= 1e3)) {
        snprintf(error, error_size, "the speed of light (wave_speed) must be between 0.001 and 1000");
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
    int total_copies = 0;
    for (int i = 0; i < scene->pulse_count; i++) {
        const Pulse* pulse = &scene->pulses[i];
        if (!repeaterValidate(&pulse->repeater, "pulse", i + 1, error, error_size)) return false;
        total_copies += repeaterPlaceCount(&pulse->repeater);
        if (!(pulse->angular_frequency >= 0.0 && isfinite(pulse->angular_frequency) && isfinite(pulse->direction))) {
            snprintf(error, error_size, "beam %d needs a positive frequency", i + 1);
            return false;
        }
        if (!(pulse->focus_distance >= 0.0 && isfinite(pulse->focus_distance))) {
            snprintf(error, error_size, "the focus of beam %d must be in front of it", i + 1);
            return false;
        }
        const Motion* motion = &pulse->motion;
        const bool has_motion = !motionIsStill(motion) || motion->angular_frequency != 0.0 || motion->center_offset.x != 0.0 || motion->center_offset.y != 0.0;
        if (has_motion) {
            const double radius = hypot(motion->center_offset.x, motion->center_offset.y) + hypot(repeaterCenter(&pulse->repeater).x, repeaterCenter(&pulse->repeater).y);
            const double speed = hypot(motion->velocity.x, motion->velocity.y) + fabs(motion->angular_velocity) * RADIANS_PER_DEGREE * radius;
            if (!pulse->is_charge || motion->free_density != 0.0 || !(motion->angular_frequency >= 0.0 && isfinite(motion->angular_frequency)) || !isfinite(speed)) {
                snprintf(error, error_size, "the motion of pulse %d has invalid values, or it is not a charge", i + 1);
                return false;
            }
            if (motion->free_mass != 0.0 && (!(motion->free_mass >= MIN_FREE_MASS && motion->free_mass <= MAX_FREE_MASS) || motion->angular_frequency != 0.0 || motion->angular_velocity != 0.0)) {
                snprintf(error, error_size, "charge %d is dynamic: it needs a mass between %g and %g, and it can't turn or go back and forth", i + 1, MIN_FREE_MASS, MAX_FREE_MASS);
                return false;
            }
            if (speed > MAX_CHARGE_SPEED * scene->wave_speed * (1.0 + 1e-9)) {
                snprintf(error, error_size, "charge %d moves at %.3g times the speed of light, the maximum is %.3g", i + 1, speed / scene->wave_speed, MAX_CHARGE_SPEED);
                return false;
            }
            if (scene->charges_are_relativistic && motion->free_mass > 0.0 && speed > MAX_RELATIVISTIC_SPEED * scene->wave_speed * (1.0 + 1e-9)) {
                snprintf(error, error_size, "charge %d is relativistic and starts at %.4g times the speed of light, the maximum is %g", i + 1, speed / scene->wave_speed, MAX_RELATIVISTIC_SPEED);
                return false;
            }
        }
        if (pulse->is_charge && pulse->angular_frequency != 0.0) {
            snprintf(error, error_size, "charge %d can't be a beam", i + 1);
            return false;
        }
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
        if (!repeaterValidate(&shape->repeater, "shape", i + 1, error, error_size)) return false;
        const Motion* motion = &shape->motion;
        if (!isfinite(motion->velocity.x) || !isfinite(motion->velocity.y) || !isfinite(motion->center_offset.x) || !isfinite(motion->center_offset.y) || !isfinite(motion->angular_velocity) || !(motion->angular_frequency >= 0.0 && isfinite(motion->angular_frequency)) || motion->free_mass != 0.0) {
            snprintf(error, error_size, "the motion of shape %d has invalid values", i + 1);
            return false;
        }
        if (!(motion->free_density == 0.0 || (motion->free_density >= 1.0 && motion->free_density <= 1e12)) || (motion->free_density > 0.0 && (motion->angular_frequency != 0.0 || motion->angular_velocity != 0.0))) {
            snprintf(error, error_size, "shape %d is pushed by the waves: it needs a density between 1 and 1e12, and it can't turn or go back and forth", i + 1);
            return false;
        }
        total_copies += repeaterPlaceCount(&shape->repeater);
        if (total_copies > MAX_TOTAL_COPIES) {
            snprintf(error, error_size, "all the repeaters together have more than %d places", MAX_TOTAL_COPIES);
            return false;
        }
        // The fastest one limits the time step of everything
        if (shape->type == SHAPE_LENS && !(shape->wave_speed >= 1e-3 * scene->wave_speed && shape->wave_speed <= 10.0 * scene->wave_speed)) {
            snprintf(error, error_size, "the speed of light in lens %d must be between 0.001 and 10 times the one outside", i + 1);
            return false;
        }
        if (shape->type == SHAPE_LENS && !(shape->slope_ratio >= 0.01 && shape->slope_ratio <= 100.0)) {
            snprintf(error, error_size, "the permittivity (slope) of lens %d must be between 0.01 and 100", i + 1);
            return false;
        }
        if (!(shape->conductivity >= 0.0 && shape->conductivity <= (shape->type == SHAPE_LENS ? MAX_CONDUCTIVITY : 0.0))) {
            snprintf(error, error_size, "the conductivity of shape %d must be between 0 and %g, and only lenses have one", i + 1, MAX_CONDUCTIVITY);
            return false;
        }
        if (!(shape->electromotive_frequency >= 0.0 && shape->electromotive_frequency <= MAX_ELECTROMOTIVE_FREQUENCY && shape->electromotive_rise_time >= 0.0 && isfinite(shape->electromotive_rise_time) && isfinite(shape->electromotive_phase))) {
            snprintf(error, error_size, "the frequency of the battery of shape %d must be between 0 and %g, and its rise time can't be negative", i + 1, MAX_ELECTROMOTIVE_FREQUENCY);
            return false;
        }
        if ((shape->is_switch && shape->conductivity == 0.0) || (shape->starts_open && !shape->is_switch) || !(shape->switch_time >= 0.0 && isfinite(shape->switch_time)) || (shape->switch_time > 0.0 && !shape->is_switch)) {
            snprintf(error, error_size, "shape %d can't be a switch: only lenses that conduct can, and the time when it changes can't be negative", i + 1);
            return false;
        }
        if (!(shape->electromotive_field >= 0.0 && shape->electromotive_field <= (shape->conductivity > 0.0 ? MAX_ELECTROMOTIVE_FIELD : 0.0) && isfinite(shape->electromotive_direction))) {
            snprintf(error, error_size, "the electromotive field of shape %d must be between 0 and %g, and only lenses that conduct have one", i + 1, MAX_ELECTROMOTIVE_FIELD);
            return false;
        }
        Vector2 first_offset, last_offset; // corners of the box of all of them
        repeaterBounds(&shape->repeater, 0.0, &first_offset, &last_offset);
        if (shape->form == FORM_RECTANGLE) {
            const Curve* sides = &scene->curves[shape->first_curve];
            bool is_rectangle = shape->curve_count == 4;
            for (int j = 0; j < 4 && is_rectangle; j++) is_rectangle = sides[j].type == CURVE_LINE;
            if (is_rectangle) {
                Vector2 bottom = curveDerivative(&sides[0], 0.0), right = curveDerivative(&sides[1], 0.0), top = curveDerivative(&sides[2], 0.0);
                double area = hypot(bottom.x, bottom.y) * hypot(right.x, right.y);
                is_rectangle = hypot(bottom.x + top.x, bottom.y + top.y) < 1e-6 && fabs(bottom.x * right.x + bottom.y * right.y) <= 1e-4 * area
                    && bottom.x * right.y - bottom.y * right.x > 0.0;
            }
            if (!is_rectangle) {
                snprintf(error, error_size, "shape %d is not a rectangle of 4 lines with its corners counterclockwise", i + 1);
                return false;
            }
        }
        if (shape->form == FORM_MIRROR && !sceneIsMirror(scene, i)) {
            snprintf(error, error_size, "shape %d is not a mirror, that is a symmetric parabola and the three lines of its back", i + 1);
            return false;
        }
        if (shape->form == FORM_BICONVEX && !sceneIsBiconvex(scene, i)) {
            snprintf(error, error_size, "shape %d is not biconvex, that is two equal circular arcs", i + 1);
            return false;
        }
        if (shape->form == FORM_GRATING && !sceneIsGrating(scene, i)) {
            snprintf(error, error_size, "shape %d is not a grating, that is a line of rectangles with from 1 to %d equal slits between them", i + 1, MAX_SLITS);
            return false;
        }
        if (shape->form == FORM_CIRCLE) {
            const double* p = scene->curves[shape->first_curve].parameters;
            if (!sceneIsEllipse(scene, i) || !(fabs(p[2] - p[3]) <= 1e-6 * fabs(p[2]))) {
                snprintf(error, error_size, "shape %d is not a circle, that is a whole ellipse with equal radii", i + 1);
                return false;
            }
        }
        for (int j = 0; j < shape->curve_count; j++) {
            const Curve* curve = &scene->curves[shape->first_curve + j];
            const Curve* next = &scene->curves[shape->first_curve + shapeNextCurve(shape, j)];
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
                if (point.x + first_offset.x >= -max_coordinate && point.y + first_offset.y >= -max_coordinate && point.x + last_offset.x <= max_coordinate
                    && point.y + last_offset.y <= max_coordinate) continue; // false for NaN
                snprintf(error, error_size, "curve %d of shape %d is too far from the domain", j + 1, i + 1);
                return false;
            }
            Vector2 end = curveEvaluate(curve, curve->t_end), next_start = curveEvaluate(next, next->t_start);
            if (hypot(end.x - next_start.x, end.y - next_start.y) > 1e-6) {
                snprintf(error, error_size, "shape %d is not closed: curve %d does not end where curve %d starts", i + 1, j + 1,
                         shapeNextCurve(shape, j) + 1);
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
    scene->shapes[scene->shape_count++] = {type, scene->curve_count, 0, FORM_FREE, {{0.0, 0.0}, 1}, 0.0, type == SHAPE_LENS ? scene->wave_speed / 1.5 : 0.0, type == SHAPE_LENS ? 1.0 : 0.0};
}

void sceneSetShapeType(Scene* scene, int shape_index, ShapeType type) {
    Shape* shape = &scene->shapes[shape_index];
    if (type == shape->type) return;
    shape->type = type;
    shape->wave_speed = type == SHAPE_LENS ? scene->wave_speed / 1.5 : 0.0;
    shape->slope_ratio = type == SHAPE_LENS ? 1.0 : 0.0;
    shape->conductivity = shape->electromotive_field = shape->electromotive_direction = shape->electromotive_frequency = shape->electromotive_phase = shape->electromotive_rise_time = shape->switch_time = 0.0;
    shape->is_switch = shape->starts_open = 0;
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

void sceneAddCircle(Scene* scene, ShapeType type, int boundary_condition, Vector2 center, double radius) {
    sceneAddEllipse(scene, type, boundary_condition, center, radius, radius, 0.0);
    scene->shapes[scene->shape_count - 1].form = FORM_CIRCLE;
}

void sceneAddBiconvex(Scene* scene, ShapeType type, int boundary_condition, Biconvex biconvex) {
    sceneBeginShape(scene, type);
    for (int i = 0; i < 2; i++) sceneAddCurve(scene, boundary_condition, curveEllipseArc({}, 1.0, 1.0, 0.0, 0.0, 180.0));
    scene->shapes[scene->shape_count - 1].form = FORM_BICONVEX;
    sceneSetBiconvex(scene, scene->shape_count - 1, biconvex);
}

Biconvex sceneGetBiconvex(const Scene* scene, int shape_index) {
    const Curve* arcs = &scene->curves[scene->shapes[shape_index].first_curve];
    const double *p = arcs[0].parameters, *q = arcs[1].parameters, half_angle = arcs[0].t_end * RADIANS_PER_DEGREE;
    Biconvex biconvex = {{0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])}, 2.0 * p[2] * sin(half_angle), 4.0 * p[2] * pow(sin(0.5 * half_angle), 2.0), remainder(p[4], 360.0)};
    // Without the rounding errors around zero, that are ugly to read
    double* const values[3] = {&biconvex.center.x, &biconvex.center.y, &biconvex.rotation};
    for (double* value : values) *value = fabs(*value) < 1e-12 ? 0.0 : *value;
    return biconvex;
}

void sceneSetBiconvex(Scene* scene, int shape_index, Biconvex biconvex) {
    const double height = biconvex.height, thickness = fmin(biconvex.thickness, height);
    const double radius = (height * height + thickness * thickness) / (4.0 * thickness), half_angle = 2.0 * atan(thickness / height) / RADIANS_PER_DEGREE;
    const double c = cos(biconvex.rotation * RADIANS_PER_DEGREE), d = sin(biconvex.rotation * RADIANS_PER_DEGREE);
    for (int i = 0; i < 2; i++) {
        Curve* arc = &scene->curves[scene->shapes[shape_index].first_curve + i];
        const int boundary_condition = arc->boundary_condition;
        const double x = (i == 0 ? 1.0 : -1.0) * (0.5 * thickness - radius), middle = 180.0 * i;
        *arc = curveEllipseArc({biconvex.center.x + c * x, biconvex.center.y + d * x}, radius, radius, biconvex.rotation, middle - half_angle, middle + half_angle);
        arc->boundary_condition = boundary_condition;
    }
}

bool sceneIsBiconvex(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    const Curve* arcs = &scene->curves[shape->first_curve];
    if (shape->curve_count != 2 || arcs[0].type != CURVE_ELLIPSE || arcs[1].type != CURVE_ELLIPSE) return false;
    const double *p = arcs[0].parameters, *q = arcs[1].parameters, angle = arcs[0].t_end, tolerance = 1e-6;
    if (!(p[2] > 0.0 && angle > 0.0 && angle <= 90.0 + tolerance && fabs(arcs[0].t_start + angle) < tolerance)) return false;
    if (!(fabs(arcs[1].t_start - 180.0 + angle) < tolerance && fabs(arcs[1].t_end - 180.0 - angle) < tolerance && fabs(remainder(p[4] - q[4], 360.0)) < tolerance)) return false;
    if (!(fabs(p[3] - p[2]) <= tolerance * p[2] && fabs(q[2] - p[2]) <= tolerance * p[2] && fabs(q[3] - p[2]) <= tolerance * p[2])) return false;
    // The centers of the arcs are in the axis
    const double distance = 2.0 * p[2] * cos(angle * RADIANS_PER_DEGREE), rotation = p[4] * RADIANS_PER_DEGREE;
    return hypot(q[0] - p[0] - distance * cos(rotation), q[1] - p[1] - distance * sin(rotation)) < tolerance;
}

double sceneFocalDistance(const Scene* scene, int shape_index) {
    const Biconvex biconvex = sceneGetBiconvex(scene, shape_index);
    const double index = scene->wave_speed / scene->shapes[shape_index].wave_speed, thickness = biconvex.thickness;
    const double radius = scene->curves[scene->shapes[shape_index].first_curve].parameters[2];
    const double power = (index - 1.0) * (2.0 / radius - (index - 1.0) * thickness / (index * radius * radius)); // equation of the lensmaker
    if (fabs(power) < 1e-6) return INFINITY;
    // It is measured from the principal plane, that is not in the center
    return 1.0 / power + 0.5 * thickness - (index - 1.0) * thickness / (power * index * radius);
}

double sceneSkinDepth(const Scene* scene, int shape_index, double angular_frequency) {
    const Shape* shape = &scene->shapes[shape_index];
    const double ratio = shape->conductivity / (shape->slope_ratio * angular_frequency);
    // The square root of a number close to 1, minus 1
    const double square = 0.5 * ratio * ratio / (1.0 + sqrt(1.0 + ratio * ratio));
    return square > 0.0 ? shape->wave_speed / (angular_frequency * sqrt(square)) : INFINITY;
}

double sceneRelaxationTime(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    return shape->conductivity > 0.0 ? shape->slope_ratio / shape->conductivity : INFINITY;
}

double sceneShapeRotation(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    if (shape->form == FORM_RECTANGLE) return sceneGetRectangle(scene, shape_index).rotation;
    if (shape->form == FORM_MIRROR) return sceneGetMirror(scene, shape_index).rotation;
    if (shape->form == FORM_BICONVEX) return sceneGetBiconvex(scene, shape_index).rotation;
    if (shape->form == FORM_GRATING) return sceneGetGrating(scene, shape_index).rotation;
    if (sceneIsEllipse(scene, shape_index)) return scene->curves[shape->first_curve].parameters[4];
    return shape->rotation;
}

Vector2 sceneElectromotiveField(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    if (shape->electromotive_field == 0.0) return {};
    const double angle = (sceneShapeRotation(scene, shape_index) + shape->electromotive_direction) * RADIANS_PER_DEGREE;
    return {shape->electromotive_field * cos(angle), shape->electromotive_field * sin(angle)};
}

double sceneLensDensity(const Scene* scene, int shape_index) {
    const double index = scene->wave_speed / scene->shapes[shape_index].wave_speed;
    return index * index;
}

bool sceneIsEllipse(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    const Curve* curve = &scene->curves[shape->first_curve];
    return shape->curve_count == 1 && curve->type == CURVE_ELLIPSE && fabs(fabs(curve->t_end - curve->t_start) - 360.0) < 1e-9;
}

void sceneTurnIntoCircle(Scene* scene, int shape_index) {
    double* p = scene->curves[scene->shapes[shape_index].first_curve].parameters;
    if (p[2] != p[3]) p[2] = p[3] = sqrt(p[2] * p[3]);
    scene->shapes[shape_index].form = FORM_CIRCLE;
}

void sceneAddRectangle(Scene* scene, ShapeType type, int boundary_condition, Rectangle rectangle) {
    sceneBeginShape(scene, type);
    for (int i = 0; i < 4; i++) sceneAddCurve(scene, boundary_condition, curveLine({}, {}));
    scene->shapes[scene->shape_count - 1].form = FORM_RECTANGLE;
    sceneSetRectangle(scene, scene->shape_count - 1, rectangle);
}

Rectangle sceneGetRectangle(const Scene* scene, int shape_index) {
    const Curve* sides = &scene->curves[scene->shapes[shape_index].first_curve];
    const double *a = sides[0].parameters, *b = sides[1].parameters, *c = sides[2].parameters;
    Rectangle rectangle = {{0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1])}, hypot(b[0] - a[0], b[1] - a[1]), hypot(c[0] - b[0], c[1] - b[1]),
                           atan2(b[1] - a[1], b[0] - a[0]) / RADIANS_PER_DEGREE};
    // Without the rounding errors around zero, that are ugly to read
    double* const values[3] = {&rectangle.center.x, &rectangle.center.y, &rectangle.rotation};
    for (double* value : values) *value = fabs(*value) < 1e-12 ? 0.0 : *value;
    return rectangle;
}

void sceneSetRectangle(Scene* scene, int shape_index, Rectangle rectangle) {
    Curve* sides = &scene->curves[scene->shapes[shape_index].first_curve];
    const double c = cos(rectangle.rotation * RADIANS_PER_DEGREE), d = sin(rectangle.rotation * RADIANS_PER_DEGREE);
    const double signs[4][2] = {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}};
    for (int i = 0; i < 4; i++) {
        double x = signs[i][0] * rectangle.width, y = signs[i][1] * rectangle.height;
        double* start = sides[i].parameters;
        double* previous_end = &sides[(i + 3) % 4].parameters[2];
        start[0] = previous_end[0] = rectangle.center.x + c * x - d * y;
        start[1] = previous_end[1] = rectangle.center.y + d * x + c * y;
    }
}

void sceneAddMirror(Scene* scene, ShapeType type, int boundary_condition, Mirror mirror) {
    sceneBeginShape(scene, type);
    sceneAddCurve(scene, boundary_condition, curveParabolaArc({}, 0.0, 1.0, -1.0, 1.0));
    for (int i = 0; i < 3; i++) sceneAddCurve(scene, boundary_condition, curveLine({}, {}));
    scene->shapes[scene->shape_count - 1].form = FORM_MIRROR;
    sceneSetMirror(scene, scene->shape_count - 1, mirror);
}

Mirror sceneGetMirror(const Scene* scene, int shape_index) {
    const Curve* curves = &scene->curves[scene->shapes[shape_index].first_curve];
    const double *p = curves[0].parameters, *back = curves[2].parameters;
    Mirror mirror = {{p[0], p[1]}, 0.25 / p[2], curves[0].t_end - curves[0].t_start, 0.0, remainder(p[3] + 90.0, 360.0)};
    const double x = p[0] - 0.5 * (back[0] + back[2]), y = p[1] - 0.5 * (back[1] + back[3]);
    mirror.thickness = x * cos(mirror.rotation * RADIANS_PER_DEGREE) + y * sin(mirror.rotation * RADIANS_PER_DEGREE);
    // Without the rounding errors around zero, that are ugly to read
    double* const values[3] = {&mirror.vertex.x, &mirror.vertex.y, &mirror.rotation};
    for (double* value : values) *value = fabs(*value) < 1e-12 ? 0.0 : *value;
    return mirror;
}

void sceneSetMirror(Scene* scene, int shape_index, Mirror mirror) {
    Curve* curves = &scene->curves[scene->shapes[shape_index].first_curve];
    const int boundary_condition = curves[0].boundary_condition;
    curves[0] = curveParabolaArc(mirror.vertex, mirror.rotation - 90.0, 0.25 / mirror.focus, -0.5 * mirror.width, 0.5 * mirror.width);
    curves[0].boundary_condition = boundary_condition;
    // Corners of the back, first the one after the end of the parabola
    const double c = cos(mirror.rotation * RADIANS_PER_DEGREE), d = sin(mirror.rotation * RADIANS_PER_DEGREE);
    for (int i = 0; i < 2; i++) {
        const double y = i == 0 ? -0.5 * mirror.width : 0.5 * mirror.width;
        double *end = &curves[1 + i].parameters[2], *start = curves[2 + i].parameters;
        end[0] = start[0] = mirror.vertex.x - c * mirror.thickness - d * y;
        end[1] = start[1] = mirror.vertex.y - d * mirror.thickness + c * y;
    }
    sceneJoinCurves(scene, shape_index, 0); // the other two ends are the ones of the parabola
}

bool sceneIsMirror(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    const Curve* curves = &scene->curves[shape->first_curve];
    if (shape->curve_count != 4 || curves[0].type != CURVE_PARABOLA) return false;
    for (int i = 1; i < 4; i++) {
        if (curves[i].type != CURVE_LINE) return false;
    }
    if (!(curves[0].parameters[2] > 0.0 && curves[0].t_end > 0.0 && fabs(curves[0].t_start + curves[0].t_end) < 1e-6)) return false;
    const Mirror mirror = sceneGetMirror(scene, shape_index);
    if (!(mirror.thickness > 0.0)) return false;
    // The parabola is right, and scenes are always closed. Only the back is left
    const double c = cos(mirror.rotation * RADIANS_PER_DEGREE), d = sin(mirror.rotation * RADIANS_PER_DEGREE);
    for (int i = 0; i < 2; i++) {
        const double y = i == 0 ? -0.5 * mirror.width : 0.5 * mirror.width;
        const double* corner = curves[2 + i].parameters;
        if (!(hypot(corner[0] - (mirror.vertex.x - c * mirror.thickness - d * y), corner[1] - (mirror.vertex.y - d * mirror.thickness + c * y)) < 1e-6)) return false;
    }
    return true;
}

// Of a wall, counterclockwise. Without rotation the slits are over each other and the first wall is the lowest one
static Vector2 gratingCorner(const Grating* grating, int wall, int corner) {
    const double first_slit = -0.5 * (grating->slit_count - 1) * grating->spacing;
    const bool is_right = corner == 1 || corner == 2, is_top = corner >= 2;
    const double x = is_right ? 0.5 * grating->thickness : -0.5 * grating->thickness;
    double y = 0.0;
    if (is_top) y = wall == grating->slit_count ? 0.5 * grating->length : first_slit + wall * grating->spacing - 0.5 * grating->slit_width;
    else y = wall == 0 ? -0.5 * grating->length : first_slit + (wall - 1) * grating->spacing + 0.5 * grating->slit_width;
    const double c = cos(grating->rotation * RADIANS_PER_DEGREE), d = sin(grating->rotation * RADIANS_PER_DEGREE);
    return {grating->center.x + c * x - d * y, grating->center.y + d * x + c * y};
}

void sceneAddGrating(Scene* scene, ShapeType type, int boundary_condition, Grating grating) {
    sceneBeginShape(scene, type);
    for (int i = 0; i < 8; i++) sceneAddCurve(scene, boundary_condition, curveLine({}, {}));
    scene->shapes[scene->shape_count - 1].form = FORM_GRATING;
    sceneSetGrating(scene, scene->shape_count - 1, grating);
}

Grating sceneGetGrating(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    const Curve *first = &scene->curves[shape->first_curve], *second = first + 4, *last = first + shape->curve_count - 4;
    const double *a = first[0].parameters, *b = first[2].parameters, *c = second[0].parameters, *d = last[0].parameters, *e = last[2].parameters;
    Grating grating = {};
    grating.center = {0.5 * (a[0] + e[0]), 0.5 * (a[1] + e[1])};
    grating.slit_count = shape->curve_count / 4 - 1;
    grating.slit_width = hypot(c[2] - b[0], c[3] - b[1]);
    grating.spacing = grating.slit_count > 1 ? hypot(d[0] - c[0], d[1] - c[1]) / (grating.slit_count - 1) : 2.0 * grating.slit_width;
    grating.length = hypot(e[0] - a[2], e[1] - a[3]);
    grating.thickness = hypot(a[2] - a[0], a[3] - a[1]);
    grating.rotation = atan2(a[3] - a[1], a[2] - a[0]) / RADIANS_PER_DEGREE;
    // Without the rounding errors around zero, that are ugly to read
    double* const values[3] = {&grating.center.x, &grating.center.y, &grating.rotation};
    for (double* value : values) *value = fabs(*value) < 1e-12 ? 0.0 : *value;
    return grating;
}

void sceneSetGrating(Scene* scene, int shape_index, Grating grating) {
    Shape* shape = &scene->shapes[shape_index];
    const int added = 4 * (grating.slit_count + 1) - shape->curve_count;
    if (scene->curve_count + added > MAX_CURVES) fatalError("the scene has too many curves");
    if (added != 0) {
        // The last wall is always the same one, and the new ones have the boundaries of the one before it
        const int last = shape->first_curve + shape->curve_count - 4;
        memmove(&scene->curves[last + added], &scene->curves[last], (scene->curve_count - last) * sizeof(Curve));
        for (int i = last; i < last + added; i++) scene->curves[i] = scene->curves[i - 4];
        scene->curve_count += added;
        shape->curve_count += added;
        for (int i = shape_index + 1; i < scene->shape_count; i++) scene->shapes[i].first_curve += added;
    }
    for (int i = 0; i < shape->curve_count; i++) {
        const Vector2 start = gratingCorner(&grating, i / 4, i % 4), end = gratingCorner(&grating, i / 4, (i + 1) % 4);
        double* p = scene->curves[shape->first_curve + i].parameters;
        p[0] = start.x;
        p[1] = start.y;
        p[2] = end.x;
        p[3] = end.y;
    }
}

bool sceneIsGrating(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    if (shape->curve_count % 4 != 0 || shape->curve_count < 8 || shape->curve_count > 4 * (MAX_SLITS + 1)) return false;
    for (int i = 0; i < shape->curve_count; i++) {
        if (scene->curves[shape->first_curve + i].type != CURVE_LINE) return false;
    }
    const Grating grating = sceneGetGrating(scene, shape_index);
    if (!(grating.thickness > 0.0 && grating.slit_width > 0.0 && grating.spacing > grating.slit_width && grating.length > gratingMinLength(&grating))) return false;
    for (int i = 0; i < shape->curve_count; i++) {
        const double* p = scene->curves[shape->first_curve + i].parameters;
        const Vector2 corner = gratingCorner(&grating, i / 4, i % 4);
        if (!(hypot(p[0] - corner.x, p[1] - corner.y) < 1e-6)) return false;
    }
    return true;
}

double gratingMinLength(const Grating* grating) {
    return (grating->slit_count - 1) * grating->spacing + grating->slit_width;
}

bool sceneSeparateGrating(Scene* scene, int shape_index, SceneItems* walls) {
    const Shape grating = scene->shapes[shape_index];
    const Vector2 center = sceneShapeCenter(scene, shape_index);
    const int count = grating.curve_count / 4;
    int total_copies = count * repeaterPlaceCount(&grating.repeater);
    for (int i = 0; i < scene->shape_count; i++) total_copies += i == shape_index ? 0 : repeaterPlaceCount(&scene->shapes[i].repeater);
    for (int i = 0; i < scene->pulse_count; i++) total_copies += repeaterPlaceCount(&scene->pulses[i].repeater);
    if (scene->shape_count + count - 1 > MAX_SHAPES || total_copies > MAX_TOTAL_COPIES) return false;
    memmove(&scene->shapes[shape_index + count], &scene->shapes[shape_index + 1], (scene->shape_count - shape_index - 1) * sizeof(Shape));
    scene->shape_count += count - 1;
    *walls = {};
    for (int i = 0; i < count; i++) {
        Shape* wall = &scene->shapes[shape_index + i];
        *wall = grating;
        wall->form = FORM_RECTANGLE;
        wall->first_curve = grating.first_curve + 4 * i;
        wall->curve_count = 4;
        walls->shapes |= (uint64_t)1 << (shape_index + i);
    }
    if (!motionIsStill(&grating.motion)) sceneSetMotion(scene, *walls, grating.motion, {center.x + grating.motion.center_offset.x, center.y + grating.motion.center_offset.y});
    return true;
}

int shapeNextCurve(const Shape* shape, int curve_index) {
    if (shape->form == FORM_GRATING) return curve_index % 4 == 3 ? curve_index - 3 : curve_index + 1;
    return (curve_index + 1) % shape->curve_count;
}

void sceneAddPulse(Scene* scene, Vector2 center, double radius, double height) {
    if (scene->pulse_count == MAX_PULSES) fatalError("the scene has too many pulses");
    scene->pulses[scene->pulse_count++] = {center, radius, height, {{0.0, 0.0}, 1}, 0.0, 0.0, 0.0};
}

void sceneAddBeam(Scene* scene, Vector2 center, double radius, double height, double direction, double angular_frequency) {
    sceneAddPulse(scene, center, radius, height);
    Pulse* pulse = &scene->pulses[scene->pulse_count - 1];
    pulse->direction = direction;
    pulse->angular_frequency = angular_frequency;
}

void sceneAddCharge(Scene* scene, Vector2 center, double radius, double charge, Motion motion) {
    sceneAddPulse(scene, center, radius, charge);
    scene->pulses[scene->pulse_count - 1].is_charge = 1;
    scene->pulses[scene->pulse_count - 1].motion = motion;
}

double beamMaxFocusDistance(double radius, double wave_number) {
    return 0.25 * wave_number * radius * radius;
}

double beamFocusRadius(double radius, double focus_distance, double wave_number) {
    // Of the two Gaussian beams with this radius at this distance of the focus, the one that converges more
    const double distance = fmin(focus_distance, beamMaxFocusDistance(radius, wave_number)), spread = 2.0 * distance / wave_number;
    const double square = radius * radius;
    return sqrt(2.0 * spread * spread / (square + sqrt(fmax(square * square - 4.0 * spread * spread, 0.0))));
}

void sceneFreeForm(Scene* scene, int shape_index) {
    Shape* shape = &scene->shapes[shape_index];
    if (shape->form == FORM_GRATING) return;
    shape->rotation = sceneShapeRotation(scene, shape_index);
    const bool has_arcs = shape->form == FORM_BICONVEX;
    shape->form = FORM_FREE;
    // Arcs can't follow the points next to them. Two Bezier curves are almost the same
    for (int i = 1; i >= 0 && has_arcs && scene->curve_count < MAX_CURVES; i--) {
        const Curve arc = scene->curves[shape->first_curve + i];
        const double middle = 0.5 * (arc.t_start + arc.t_end), half_angle = (middle - arc.t_start) * RADIANS_PER_DEGREE;
        Curve halves[2];
        for (int j = 0; j < 2; j++) {
            const double start = j == 0 ? arc.t_start : middle, end = j == 0 ? middle : arc.t_end;
            const Vector2 a = curveEvaluate(&arc, start), b = curveEvaluate(&arc, end), da = curveDerivative(&arc, start), db = curveDerivative(&arc, end);
            const double length = 4.0 / 3.0 * tan(0.25 * half_angle) / RADIANS_PER_DEGREE; // of the closest curve to an arc
            halves[j] = curveCubicBezier(a, {a.x + length * da.x, a.y + length * da.y}, {b.x - length * db.x, b.y - length * db.y}, b);
            halves[j].boundary_condition = arc.boundary_condition;
        }
        scene->curves[shape->first_curve + i] = halves[0];
        sceneInsertCurve(scene, shape_index, i + 1, halves[1]);
    }
    if (has_arcs) sceneJoinCurves(scene, shape_index, 0);
}

void sceneInsertCurve(Scene* scene, int shape_index, int curve_index, Curve curve) {
    if (scene->curve_count == MAX_CURVES) fatalError("the scene has too many curves");
    sceneFreeForm(scene, shape_index);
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
    scene->shapes[shape_index].form = FORM_FREE;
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
    Shape* shape = &scene->shapes[shape_index];
    const double c = scale * cos(rotation * RADIANS_PER_DEGREE), d = scale * sin(rotation * RADIANS_PER_DEGREE);
    if (shape->form == FORM_FREE && !sceneIsEllipse(scene, shape_index)) shape->rotation = remainder(shape->rotation + rotation, 360.0);
    Vector2* const steps[2] = {&shape->repeater.step, &shape->repeater.row_step};
    for (Vector2* step : steps) *step = {c * step->x - d * step->y, d * step->x + c * step->y};
    // It goes in the same direction with respect to the shape. Its size doesn't change how fast it is
    Motion* motion = &shape->motion;
    const Vector2 offset = motion->center_offset;
    motion->center_offset = {c * offset.x - d * offset.y, d * offset.x + c * offset.y};
    if (rotation != 0.0) motion->velocity = {(c * motion->velocity.x - d * motion->velocity.y) / scale, (d * motion->velocity.x + c * motion->velocity.y) / scale};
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

void sceneTranslateItems(Scene* scene, SceneItems items, Vector2 offset) {
    for (int i = 0; i < scene->shape_count; i++) {
        if (items.shapes >> i & 1) sceneTranslateShape(scene, i, offset);
    }
    for (int i = 0; i < scene->pulse_count; i++) {
        if (!(items.pulses >> i & 1)) continue;
        scene->pulses[i].center.x += offset.x;
        scene->pulses[i].center.y += offset.y;
    }
}

void sceneRotateAndScaleItems(Scene* scene, SceneItems items, Vector2 center, double rotation, double scale) {
    for (int i = 0; i < scene->shape_count; i++) {
        if (items.shapes >> i & 1) sceneRotateAndScaleShape(scene, i, center, rotation, scale);
    }
    const double c = scale * cos(rotation * RADIANS_PER_DEGREE), d = scale * sin(rotation * RADIANS_PER_DEGREE);
    for (int i = 0; i < scene->pulse_count; i++) {
        if (!(items.pulses >> i & 1)) continue;
        Pulse* pulse = &scene->pulses[i];
        double x = pulse->center.x - center.x, y = pulse->center.y - center.y;
        pulse->center = {center.x + c * x - d * y, center.y + d * x + c * y};
        pulse->radius *= scale;
        pulse->focus_distance *= scale;
        if (pulse->angular_frequency > 0.0 && rotation != 0.0) pulse->direction = remainder(pulse->direction + rotation, 360.0);
        Motion* motion = &pulse->motion;
        const Vector2 offset = motion->center_offset;
        motion->center_offset = {c * offset.x - d * offset.y, d * offset.x + c * offset.y};
        if (rotation != 0.0) motion->velocity = {(c * motion->velocity.x - d * motion->velocity.y) / scale, (d * motion->velocity.x + c * motion->velocity.y) / scale};
        Vector2* const steps[2] = {&pulse->repeater.step, &pulse->repeater.row_step};
        for (Vector2* step : steps) *step = {c * step->x - d * step->y, d * step->x + c * step->y};
    }
}

Repeater sceneGetRepeater(const Scene* scene, SceneItems item) {
    if (item.shapes) return scene->shapes[__builtin_ctzll(item.shapes)].repeater;
    return scene->pulses[__builtin_ctzll(item.pulses)].repeater;
}

void sceneSetRepeater(Scene* scene, SceneItems item, Repeater repeater) {
    Repeater* current = item.shapes ? &scene->shapes[__builtin_ctzll(item.shapes)].repeater : &scene->pulses[__builtin_ctzll(item.pulses)].repeater;
    if (repeater.count <= 1) repeater = {{0.0, 0.0}, 1};
    const Vector2 before = repeaterCenter(current), after = repeaterCenter(&repeater);
    sceneTranslateItems(scene, item, {before.x - after.x, before.y - after.y});
    *current = repeater;
}

void sceneRotateCopies(Scene* scene, int shape_index, Vector2 center, double rotation) {
    Shape* shape = &scene->shapes[shape_index];
    const Repeater repeater = shape->repeater;
    const Motion motion = shape->motion;
    sceneRotateAndScaleShape(scene, shape_index, center, rotation, 1.0);
    shape->repeater = repeater;
    if (repeater.count > 1) shape->motion = motion; // all of them move together, that has not been rotated
}

Vector2 sceneShapeCenter(const Scene* scene, int shape_index) {
    const Shape* shape = &scene->shapes[shape_index];
    // With other axes the box of something that is not symmetric would have its center in another place
    const double rotation = shape->form == FORM_MIRROR ? sceneGetMirror(scene, shape_index).rotation : shape->rotation;
    Vector2 low, high;
    sceneItemsBounds(scene, {(uint64_t)1 << shape_index, 0}, &low, &high, rotation, true);
    const double x = 0.5 * (low.x + high.x), y = 0.5 * (low.y + high.y), c = cos(rotation * RADIANS_PER_DEGREE), d = sin(rotation * RADIANS_PER_DEGREE);
    const Vector2 copies_center = repeaterCenter(&shape->repeater);
    return {c * x - d * y + copies_center.x, d * x + c * y + copies_center.y};
}

Vector2 scenePulseCenter(const Pulse* pulse) {
    const Vector2 copies_center = repeaterCenter(&pulse->repeater);
    return {pulse->center.x + copies_center.x, pulse->center.y + copies_center.y};
}

void sceneSetMotion(Scene* scene, SceneItems items, Motion motion, Vector2 turning_point) {
    if (motion.free_density > 0.0 || motion.free_mass > 0.0) motion.angular_frequency = motion.angular_velocity = 0.0;
    if (motion.velocity.x == 0.0 && motion.velocity.y == 0.0) motion.angular_frequency = 0.0;
    for (int i = 0; i < scene->shape_count + scene->pulse_count; i++) {
        const int pulse = i - scene->shape_count;
        if (pulse < 0 ? !(items.shapes >> i & 1) : !(items.pulses >> pulse & 1) || !scene->pulses[pulse].is_charge) continue;
        const Vector2 center = pulse < 0 ? sceneShapeCenter(scene, i) : scenePulseCenter(&scene->pulses[pulse]);
        motion.center_offset = {turning_point.x - center.x, turning_point.y - center.y};
        // Without rounding errors, around its center it is zero
        if (motion.angular_velocity == 0.0 || hypot(motion.center_offset.x, motion.center_offset.y) < 1e-9) motion.center_offset = {};
        (pulse < 0 ? scene->shapes[i].motion : scene->pulses[pulse].motion) = motion;
        // Each kind has its own way of being pushed
        if (pulse >= 0) scene->pulses[pulse].motion.free_density = 0.0;
        else scene->shapes[i].motion.free_mass = 0.0;
    }
}

void sceneRemoveItems(Scene* scene, SceneItems items) {
    // From the last one, the indices of the others don't change
    for (int i = scene->shape_count - 1; i >= 0; i--) {
        if (items.shapes >> i & 1) sceneRemoveShape(scene, i);
    }
    for (int i = scene->pulse_count - 1; i >= 0; i--) {
        if (!(items.pulses >> i & 1)) continue;
        scene->pulse_count--;
        memmove(&scene->pulses[i], &scene->pulses[i + 1], (scene->pulse_count - i) * sizeof(Pulse));
    }
}

void sceneItemsBounds(const Scene* scene, SceneItems items, Vector2* low, Vector2* high, double rotation, bool is_only_first) {
    const double c = cos(rotation * RADIANS_PER_DEGREE), d = sin(rotation * RADIANS_PER_DEGREE);
    *low = {INFINITY, INFINITY};
    *high = {-INFINITY, -INFINITY};
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (!(items.shapes >> i & 1)) continue;
        Vector2 first_offset = {}, last_offset = {};
        if (!is_only_first) repeaterBounds(&shape->repeater, rotation, &first_offset, &last_offset);
        for (int j = 0; j < shape->curve_count; j++) {
            const Curve* curve = &scene->curves[shape->first_curve + j];
            const int segment_count = 32;
            for (int k = 0; k <= segment_count; k++) {
                const Vector2 point = curveEvaluate(curve, curve->t_start + (curve->t_end - curve->t_start) * k / segment_count);
                const double x = c * point.x + d * point.y, y = c * point.y - d * point.x;
                *low = {fmin(low->x, x + first_offset.x), fmin(low->y, y + first_offset.y)};
                *high = {fmax(high->x, x + last_offset.x), fmax(high->y, y + last_offset.y)};
            }
        }
    }
    for (int i = 0; i < scene->pulse_count; i++) {
        if (!(items.pulses >> i & 1)) continue;
        const Pulse* pulse = &scene->pulses[i];
        Vector2 first_offset = {}, last_offset = {};
        if (!is_only_first) repeaterBounds(&pulse->repeater, rotation, &first_offset, &last_offset);
        const double x = c * pulse->center.x + d * pulse->center.y, y = c * pulse->center.y - d * pulse->center.x;
        *low = {fmin(low->x, x + first_offset.x - pulse->radius), fmin(low->y, y + first_offset.y - pulse->radius)};
        *high = {fmax(high->x, x + last_offset.x + pulse->radius), fmax(high->y, y + last_offset.y + pulse->radius)};
    }
}

void sceneCopyItems(Scene* copy, const Scene* scene, SceneItems items) {
    memset(copy, 0, sizeof(Scene));
    memcpy(copy->boundary_conditions, scene->boundary_conditions, sizeof(copy->boundary_conditions));
    copy->boundary_condition_count = scene->boundary_condition_count;
    for (int i = 0; i < scene->shape_count; i++) {
        const Shape* shape = &scene->shapes[i];
        if (!(items.shapes >> i & 1)) continue;
        sceneBeginShape(copy, shape->type);
        copy->shapes[copy->shape_count - 1].form = shape->form;
        copy->shapes[copy->shape_count - 1].repeater = shape->repeater;
        copy->shapes[copy->shape_count - 1].rotation = shape->rotation;
        copy->shapes[copy->shape_count - 1].wave_speed = shape->wave_speed;
        copy->shapes[copy->shape_count - 1].slope_ratio = shape->slope_ratio;
        copy->shapes[copy->shape_count - 1].conductivity = shape->conductivity;
        copy->shapes[copy->shape_count - 1].electromotive_field = shape->electromotive_field;
        copy->shapes[copy->shape_count - 1].electromotive_direction = shape->electromotive_direction;
        copy->shapes[copy->shape_count - 1].electromotive_frequency = shape->electromotive_frequency;
        copy->shapes[copy->shape_count - 1].electromotive_phase = shape->electromotive_phase;
        copy->shapes[copy->shape_count - 1].electromotive_rise_time = shape->electromotive_rise_time;
        copy->shapes[copy->shape_count - 1].is_switch = shape->is_switch;
        copy->shapes[copy->shape_count - 1].starts_open = shape->starts_open;
        copy->shapes[copy->shape_count - 1].switch_time = shape->switch_time;
        copy->shapes[copy->shape_count - 1].motion = shape->motion;
        for (int j = 0; j < shape->curve_count; j++) {
            const Curve* curve = &scene->curves[shape->first_curve + j];
            sceneAddCurve(copy, curve->boundary_condition, *curve);
        }
    }
    for (int i = 0; i < scene->pulse_count; i++) {
        if (items.pulses >> i & 1) copy->pulses[copy->pulse_count++] = scene->pulses[i];
    }
}

bool scenePasteItems(Scene* scene, const Scene* copy, Vector2 offset, SceneItems* pasted) {
    *pasted = {};
    if (scene->shape_count + copy->shape_count > MAX_SHAPES || scene->curve_count + copy->curve_count > MAX_CURVES
        || scene->pulse_count + copy->pulse_count > MAX_PULSES) return false;

    int conditions[MAX_BOUNDARY_CONDITIONS]; // in scene, of the ones of copy
    const int previous_condition_count = scene->boundary_condition_count;
    for (int i = 0; i < copy->boundary_condition_count; i++) {
        bool is_used = false;
        for (int j = 0; j < copy->curve_count; j++) is_used = is_used || copy->curves[j].boundary_condition == i;
        conditions[i] = -1;
        if (!is_used) continue;
        BoundaryCondition condition = copy->boundary_conditions[i];
        bool name_exists = false;
        for (int j = 0; j < scene->boundary_condition_count; j++) {
            const BoundaryCondition* existing = &scene->boundary_conditions[j];
            if (strcmp(existing->name, condition.name) != 0) continue;
            name_exists = true;
            // Shapes can't be periodic. While names are being edited there can be
            // repeated ones, then the one with the same index is preferred.
            if (existing->type != BOUNDARY_PERIODIC && (conditions[i] < 0 || j == i)) conditions[i] = j;
        }
        if (conditions[i] >= 0) continue;
        if (scene->boundary_condition_count == MAX_BOUNDARY_CONDITIONS) {
            scene->boundary_condition_count = previous_condition_count;
            return false;
        }
        for (int number = 2; name_exists; number++) {
            snprintf(condition.name, sizeof(condition.name), "%.18s_%d", copy->boundary_conditions[i].name, number);
            name_exists = false;
            for (int j = 0; j < scene->boundary_condition_count; j++) name_exists = name_exists || strcmp(scene->boundary_conditions[j].name, condition.name) == 0;
        }
        conditions[i] = sceneAddBoundaryCondition(scene, condition);
    }

    for (int i = 0; i < copy->shape_count; i++) {
        const Shape* shape = &copy->shapes[i];
        pasted->shapes |= (uint64_t)1 << scene->shape_count;
        sceneBeginShape(scene, shape->type);
        scene->shapes[scene->shape_count - 1].form = shape->form;
        scene->shapes[scene->shape_count - 1].repeater = shape->repeater;
        scene->shapes[scene->shape_count - 1].rotation = shape->rotation;
        scene->shapes[scene->shape_count - 1].wave_speed = shape->wave_speed;
        scene->shapes[scene->shape_count - 1].slope_ratio = shape->slope_ratio;
        scene->shapes[scene->shape_count - 1].conductivity = shape->conductivity;
        scene->shapes[scene->shape_count - 1].electromotive_field = shape->electromotive_field;
        scene->shapes[scene->shape_count - 1].electromotive_direction = shape->electromotive_direction;
        scene->shapes[scene->shape_count - 1].electromotive_frequency = shape->electromotive_frequency;
        scene->shapes[scene->shape_count - 1].electromotive_phase = shape->electromotive_phase;
        scene->shapes[scene->shape_count - 1].electromotive_rise_time = shape->electromotive_rise_time;
        scene->shapes[scene->shape_count - 1].is_switch = shape->is_switch;
        scene->shapes[scene->shape_count - 1].starts_open = shape->starts_open;
        scene->shapes[scene->shape_count - 1].switch_time = shape->switch_time;
        scene->shapes[scene->shape_count - 1].motion = shape->motion;
        for (int j = 0; j < shape->curve_count; j++) {
            const Curve* curve = &copy->curves[shape->first_curve + j];
            sceneAddCurve(scene, conditions[curve->boundary_condition], *curve);
        }
    }
    for (int i = 0; i < copy->pulse_count; i++) {
        pasted->pulses |= (uint64_t)1 << scene->pulse_count;
        scene->pulses[scene->pulse_count++] = copy->pulses[i];
    }
    sceneTranslateItems(scene, *pasted, offset);
    return true;
}

void sceneJoinCurves(Scene* scene, int shape_index, int changed_curve) {
    const Shape* shape = &scene->shapes[shape_index];
    for (int i = 0; i < shape->curve_count; i++) {
        int next_index = shapeNextCurve(shape, i);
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
