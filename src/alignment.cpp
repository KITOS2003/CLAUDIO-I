#include "alignment.h"

#include <math.h>

static const double DEGREES_PER_RADIAN = 180.0 / M_PI;

AlignmentFrame alignmentFrame(const Scene* scene, SceneItems items) {
    AlignmentFrame frame = {};
    const int item_count = __builtin_popcountll(items.shapes) + __builtin_popcountll(items.pulses);
    if (item_count == 0) return frame;
    frame.point_count = 1;
    if (item_count == 1 && items.pulses) {
        frame.points[0] = scene->pulses[__builtin_ctzll(items.pulses)].center;
        return frame;
    }
    if (item_count == 1) {
        const int shape_index = __builtin_ctzll(items.shapes);
        const Shape* shape = &scene->shapes[shape_index];
        const Curve* curves = &scene->curves[shape->first_curve];
        if (shape->form == FORM_RECTANGLE) {
            Rectangle rectangle = sceneGetRectangle(scene, shape_index);
            frame.points[0] = rectangle.center;
            frame.axes[0] = rectangle.rotation;
            frame.axes[1] = rectangle.rotation + 90.0;
            frame.axis_count = 2;
            frame.facing_axis = rectangle.width > rectangle.height;
            return frame;
        }
        if (sceneIsEllipse(scene, shape_index)) {
            const double* p = curves[0].parameters;
            frame.points[0] = {p[0], p[1]};
            if (shape->form == FORM_CIRCLE || p[2] == p[3]) return frame;
            frame.axes[0] = p[4];
            frame.axes[1] = p[4] + 90.0;
            frame.axis_count = 2;
            frame.facing_axis = p[2] > p[3];
            const double focus = sqrt(fabs(p[2] * p[2] - p[3] * p[3])), angle = frame.axes[p[2] > p[3] ? 0 : 1] / DEGREES_PER_RADIAN;
            frame.points[1] = {p[0] + focus * cos(angle), p[1] + focus * sin(angle)};
            frame.points[2] = {p[0] - focus * cos(angle), p[1] - focus * sin(angle)};
            frame.point_count = 3;
            return frame;
        }
        const Curve* parabola = nullptr;
        int parabola_count = 0;
        for (int i = 0; i < shape->curve_count; i++) {
            if (curves[i].type != CURVE_PARABOLA || fabs(curves[i].parameters[2]) < 1e-6) continue;
            parabola = &curves[i];
            parabola_count++;
        }
        if (parabola_count == 1) {
            const double* p = parabola->parameters;
            frame.axes[0] = p[3] + (p[2] > 0.0 ? 90.0 : -90.0);
            frame.axis_count = 1;
            frame.is_mirror = true;
            const double focus = 0.25 / fabs(p[2]), angle = frame.axes[0] / DEGREES_PER_RADIAN;
            frame.points[0] = {p[0], p[1]};
            frame.points[1] = {p[0] + focus * cos(angle), p[1] + focus * sin(angle)};
            frame.point_count = 2;
            return frame;
        }
    }
    Vector2 low, high;
    sceneItemsBounds(scene, items, &low, &high);
    frame.points[0] = {0.5 * (low.x + high.x), 0.5 * (low.y + high.y)};
    return frame;
}

Vector2 alignmentPosition(Vector2 a, Vector2 b, double angle, double proportion, bool is_left) {
    const double dx = b.x - a.x, dy = b.y - a.y, distance = hypot(dx, dy);
    // Law of cosines. The height comes from the area, that is exact when it is flat
    const double cosine = cos(angle / DEGREES_PER_RADIAN), sine = sin(angle / DEGREES_PER_RADIAN);
    const double distance_b = distance / sqrt(fmax(proportion * proportion + 1.0 - 2.0 * proportion * cosine, 1e-12));
    const double distance_a = proportion * distance_b;
    const double along = 0.5 * (distance_a * distance_a - distance_b * distance_b + distance * distance) / (distance * distance);
    const double height = (is_left ? 1.0 : -1.0) * distance_a * distance_b * sine / (distance * distance);
    return {a.x + along * dx - height * dy, a.y + along * dy + height * dx};
}

double alignmentAngle(Vector2 a, Vector2 b, Vector2 position) {
    const Vector2 to_a = {a.x - position.x, a.y - position.y}, to_b = {b.x - position.x, b.y - position.y};
    return atan2(fabs(to_a.x * to_b.y - to_a.y * to_b.x), to_a.x * to_b.x + to_a.y * to_b.y) * DEGREES_PER_RADIAN;
}

void alignmentFace(Scene* scene, SceneItems items, Vector2 a, Vector2 b) {
    const AlignmentFrame frame = alignmentFrame(scene, items);
    if (frame.axis_count == 0) return;
    const Vector2 position = frame.points[0];
    const double distance_a = hypot(a.x - position.x, a.y - position.y), distance_b = hypot(b.x - position.x, b.y - position.y);
    if (distance_a < 1e-9 || distance_b < 1e-9) return;
    Vector2 middle = {(a.x - position.x) / distance_a + (b.x - position.x) / distance_b, (a.y - position.y) / distance_a + (b.y - position.y) / distance_b};
    // Between them both sides are the same
    const bool is_between = hypot(middle.x, middle.y) < 1e-6;
    if (is_between) middle = {a.y - b.y, b.x - a.x};
    const double angle = atan2(middle.y, middle.x) * DEGREES_PER_RADIAN;
    const double rotation = remainder(angle - frame.axes[frame.facing_axis], frame.is_mirror && !is_between ? 360.0 : 180.0);
    sceneRotateAndScaleItems(scene, items, position, rotation, 1.0);
}

bool alignmentShareAxis(Scene* scene, SceneItems items, SceneItems reference, bool turns, double tolerance, double* angle) {
    const AlignmentFrame frame = alignmentFrame(scene, items), other = alignmentFrame(scene, reference);
    const Vector2 to_other = {other.points[0].x - frame.points[0].x, other.points[0].y - frame.points[0].y};
    double closest = tolerance;
    bool is_found = false;
    Vector2 direction = {};
    for (int i = 0; i < other.axis_count; i++) {
        const Vector2 axis = {cos(other.axes[i] / DEGREES_PER_RADIAN), sin(other.axes[i] / DEGREES_PER_RADIAN)};
        const double distance = fabs(axis.x * to_other.y - axis.y * to_other.x);
        if (distance >= closest) continue;
        closest = distance;
        is_found = true;
        direction = axis;
        *angle = other.axes[i];
    }
    if (!is_found) return false;
    const double along = direction.x * to_other.x + direction.y * to_other.y;
    const Vector2 position = {other.points[0].x - along * direction.x, other.points[0].y - along * direction.y};
    sceneTranslateItems(scene, items, {position.x - frame.points[0].x, position.y - frame.points[0].y});
    if (!turns || frame.axis_count == 0) return true;
    double rotation;
    if (frame.is_mirror && fabs(along) > 1e-6) rotation = remainder(*angle + (along < 0.0 ? 180.0 : 0.0) - frame.axes[0], 360.0);
    else rotation = remainder(*angle - frame.axes[0], frame.is_mirror ? 180.0 : 90.0); // to the closest one
    sceneRotateAndScaleItems(scene, items, position, rotation, 1.0);
    return true;
}

void alignmentSnap(Scene* scene, SceneItems items, const SceneItems* references, int reference_count, bool turns, double tolerance, AlignmentGuides* guides) {
    *guides = {};
    AlignmentFrame frame = alignmentFrame(scene, items);
    if (frame.point_count == 0) return;

    // Angle between two references
    if (reference_count == 2) {
        const Vector2 a = alignmentFrame(scene, references[0]).points[0], b = alignmentFrame(scene, references[1]).points[0];
        Vector2 position = frame.points[0];
        const double distance_a = hypot(a.x - position.x, a.y - position.y), distance_b = hypot(b.x - position.x, b.y - position.y);
        if (hypot(b.x - a.x, b.y - a.y) < 1e-6 || distance_a < 1e-6 || distance_b < 1e-6) return;
        const double angle = alignmentAngle(a, b, position), round_angle = round(angle / 15.0) * 15.0, proportion = distance_a / distance_b;
        const bool is_left = (b.x - a.x) * (position.y - a.y) - (b.y - a.y) * (position.x - a.x) >= 0.0;
        // Both things are better than the closest of them
        const double options[3][2] = {{round_angle, 1.0}, {angle, 1.0}, {round_angle, proportion}};
        double closest = tolerance;
        for (int i = 0; i < 3; i++) {
            if (options[i][0] < 1.0 || (i > 0 && guides->has_point)) continue;
            const Vector2 option = alignmentPosition(a, b, options[i][0], options[i][1], is_left);
            const double distance = hypot(option.x - frame.points[0].x, option.y - frame.points[0].y);
            if (distance >= closest) continue;
            closest = distance;
            position = option;
            guides->has_point = i == 0;
            guides->is_same_distance = i < 2;
        }
        sceneTranslateItems(scene, items, {position.x - frame.points[0].x, position.y - frame.points[0].y});
        if (turns) alignmentFace(scene, items, a, b);
        guides->angle = alignmentAngle(a, b, position);
        guides->point = position;
        guides->lines[0][0] = guides->lines[1][0] = position;
        guides->lines[0][1] = a;
        guides->lines[1][1] = b;
        guides->line_count = 2;
        return;
    }

    AlignmentFrame others[MAX_SHAPES + MAX_PULSES + 1];
    int other_count = 0;
    if (reference_count == 1) {
        others[other_count++] = alignmentFrame(scene, references[0]);
    } else {
        others[other_count++].point_count = 1; // center of the domain
        others[0].axis_count = 0;
        others[0].points[0] = {0.0, 0.0};
        for (int i = 0; i < scene->shape_count; i++) {
            if (!(items.shapes >> i & 1)) others[other_count++] = alignmentFrame(scene, {(uint64_t)1 << i, 0});
        }
        for (int i = 0; i < scene->pulse_count; i++) {
            if (!(items.pulses >> i & 1)) others[other_count++] = alignmentFrame(scene, {0, (uint64_t)1 << i});
        }
    }
    const double line_length = 4.0; // more than the domain

    double axis_angle = 0.0;
    const bool shares_axis = reference_count == 1 && alignmentShareAxis(scene, items, references[0], turns, tolerance, &axis_angle);
    const Vector2 axis = {cos(axis_angle / DEGREES_PER_RADIAN), sin(axis_angle / DEGREES_PER_RADIAN)};
    if (shares_axis) {
        frame = alignmentFrame(scene, items);
        const Vector2 point = others[0].points[0];
        guides->lines[0][0] = {point.x - line_length * axis.x, point.y - line_length * axis.y};
        guides->lines[0][1] = {point.x + line_length * axis.x, point.y + line_length * axis.y};
        guides->line_count = 1;
    }

    // Two points together, moving only along the axis if there is one
    {
        double closest = tolerance;
        Vector2 offset = {};
        for (int i = 0; i < other_count; i++) {
            for (int j = 0; j < others[i].point_count; j++) {
                for (int k = 0; k < frame.point_count; k++) {
                    const Vector2 to_other = {others[i].points[j].x - frame.points[k].x, others[i].points[j].y - frame.points[k].y};
                    if (hypot(to_other.x, to_other.y) >= closest) continue;
                    if (shares_axis && fabs(axis.x * to_other.y - axis.y * to_other.x) > 1e-9) continue;
                    closest = hypot(to_other.x, to_other.y);
                    offset = to_other;
                    guides->point = others[i].points[j];
                    guides->has_point = true;
                }
            }
        }
        if (guides->has_point) sceneTranslateItems(scene, items, offset);
        if (guides->has_point || shares_axis) return;
    }

    // Up to two lines, the second one moving along the first
    Vector2 position = frame.points[0], first_direction = {};
    for (int line = 0; line < 2; line++) {
        double closest = tolerance;
        Vector2 offset = {}, direction = {}, point = {};
        bool is_found = false;
        for (int i = 0; i < other_count; i++) {
            // Its axes, or without them horizontal, vertical and the axes of the items
            const AlignmentFrame* other = &others[i];
            double angles[4] = {0.0, 90.0, frame.axes[0], frame.axes[1]};
            for (int j = 0; j < other->axis_count; j++) angles[j] = other->axes[j];
            const int angle_count = other->axis_count > 0 ? other->axis_count : 2 + frame.axis_count;
            for (int j = 0; j < angle_count; j++) {
                const Vector2 along = {cos(angles[j] / DEGREES_PER_RADIAN), sin(angles[j] / DEGREES_PER_RADIAN)};
                const Vector2 to_other = {other->points[0].x - position.x, other->points[0].y - position.y};
                const double side = along.x * to_other.y - along.y * to_other.x; // distance to the left
                Vector2 option = {-along.y * side, along.x * side};
                if (line == 1) {
                    const double sine = along.x * first_direction.y - along.y * first_direction.x;
                    if (fabs(sine) < 0.1) continue;
                    option = {first_direction.x * side / sine, first_direction.y * side / sine};
                }
                const double distance = hypot(option.x, option.y);
                if (distance >= closest) continue;
                closest = distance;
                offset = option;
                direction = along;
                point = other->points[0];
                is_found = true;
            }
        }
        if (!is_found) break;
        sceneTranslateItems(scene, items, offset);
        position = {position.x + offset.x, position.y + offset.y};
        if (line == 0) first_direction = direction;
        guides->lines[line][0] = {point.x - line_length * direction.x, point.y - line_length * direction.y};
        guides->lines[line][1] = {point.x + line_length * direction.x, point.y + line_length * direction.y};
        guides->line_count = line + 1;
    }
}
