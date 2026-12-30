#include "alignment.h"

#include <math.h>

static const double DEGREES_PER_RADIAN = 180.0 / M_PI;

AlignmentFrame alignmentFrame(const Scene* scene, SceneItems items, int copy) {
    AlignmentFrame frame = {};
    const int item_count = __builtin_popcountll(items.shapes) + __builtin_popcountll(items.pulses);
    if (item_count == 0) return frame;
    frame.point_count = 1;
    const int shape_index = item_count == 1 && items.shapes ? __builtin_ctzll(items.shapes) : -1;
    const Shape* shape = shape_index >= 0 ? &scene->shapes[shape_index] : nullptr;
    const Repeater repeater = item_count == 1 ? sceneGetRepeater(scene, items) : Repeater{{0.0, 0.0}, 1};
    const Vector2 to_center = repeaterCenter(&repeater);

    const Curve* parabola = nullptr;
    int parabola_count = 0;
    for (int i = 0; shape && i < shape->curve_count; i++) {
        const Curve* curve = &scene->curves[shape->first_curve + i];
        if (curve->type != CURVE_PARABOLA || fabs(curve->parameters[2]) < 1e-6) continue;
        parabola = curve;
        parabola_count++;
    }

    if (item_count == 1 && items.pulses) {
        const Pulse* pulse = &scene->pulses[__builtin_ctzll(items.pulses)];
        frame.points[0] = pulse->center;
        if (pulse->angular_frequency > 0.0) {
            frame.axes[0] = pulse->direction;
            frame.axis_count = 1;
            frame.is_mirror = true;
            if (pulse->focus_distance > 0.0) {
                const double angle = pulse->direction / DEGREES_PER_RADIAN;
                frame.points[1] = {pulse->center.x + pulse->focus_distance * cos(angle), pulse->center.y + pulse->focus_distance * sin(angle)};
                frame.point_count = 2;
            }
        }
    } else if (shape && shape->form == FORM_RECTANGLE) {
        Rectangle rectangle = sceneGetRectangle(scene, shape_index);
        frame.points[0] = rectangle.center;
        frame.axes[0] = rectangle.rotation;
        frame.axes[1] = rectangle.rotation + 90.0;
        frame.axis_count = 2;
        frame.facing_axis = rectangle.width > rectangle.height;
    } else if (shape && shape->form == FORM_GRATING) {
        const Grating grating = sceneGetGrating(scene, shape_index);
        frame.points[0] = grating.center;
        frame.axes[0] = grating.rotation;
        frame.axes[1] = grating.rotation + 90.0;
        frame.axis_count = 2;
    } else if (shape && sceneIsEllipse(scene, shape_index)) {
        const double* p = scene->curves[shape->first_curve].parameters;
        frame.points[0] = {p[0], p[1]};
        if (shape->form != FORM_CIRCLE && p[2] != p[3]) {
            frame.axes[0] = p[4];
            frame.axes[1] = p[4] + 90.0;
            frame.axis_count = 2;
            frame.facing_axis = p[2] > p[3];
            const double focus = sqrt(fabs(p[2] * p[2] - p[3] * p[3])), angle = frame.axes[p[2] > p[3] ? 0 : 1] / DEGREES_PER_RADIAN;
            frame.points[1] = {p[0] + focus * cos(angle), p[1] + focus * sin(angle)};
            frame.points[2] = {p[0] - focus * cos(angle), p[1] - focus * sin(angle)};
            frame.point_count = 3;
        }
    } else if (shape && shape->form == FORM_BICONVEX) {
        const Biconvex biconvex = sceneGetBiconvex(scene, shape_index);
        frame.points[0] = biconvex.center;
        frame.axes[0] = biconvex.rotation;
        frame.axes[1] = biconvex.rotation + 90.0;
        frame.axis_count = 2;
        const double focus = shape->type == SHAPE_LENS ? sceneFocalDistance(scene, shape_index) : INFINITY, angle = biconvex.rotation / DEGREES_PER_RADIAN;
        if (fabs(focus) < 10.0) {
            frame.points[1] = {biconvex.center.x + focus * cos(angle), biconvex.center.y + focus * sin(angle)};
            frame.points[2] = {biconvex.center.x - focus * cos(angle), biconvex.center.y - focus * sin(angle)};
            frame.point_count = 3;
        }
    } else if (parabola_count == 1) {
        const double* p = parabola->parameters;
        frame.axes[0] = p[3] + (p[2] > 0.0 ? 90.0 : -90.0);
        frame.axis_count = 1;
        frame.is_mirror = true;
        const double focus = 0.25 / fabs(p[2]), angle = frame.axes[0] / DEGREES_PER_RADIAN;
        frame.points[0] = {p[0], p[1]};
        frame.points[1] = {p[0] + focus * cos(angle), p[1] + focus * sin(angle)};
        frame.point_count = 2;
    } else {
        // Of a box that is rotated with the shape, or its center would move when rotating it
        const double rotation = shape ? shape->rotation : 0.0, c = cos(rotation / DEGREES_PER_RADIAN), d = sin(rotation / DEGREES_PER_RADIAN);
        Vector2 low, high;
        sceneItemsBounds(scene, items, &low, &high, rotation, item_count == 1);
        const double x = 0.5 * (low.x + high.x), y = 0.5 * (low.y + high.y);
        frame.points[0] = {c * x - d * y, d * x + c * y};
    }

    // Repeaters have their own axes: along the copies and across, through their center
    if (repeater.count > 1 && copy >= 0) {
        Vector2 offset;
        repeaterOffset(&repeater, copy, &offset);
        for (int i = 0; i < frame.point_count; i++) frame.points[i] = {frame.points[i].x + offset.x, frame.points[i].y + offset.y};
    } else if (repeater.count > 1) {
        frame.points[0] = {frame.points[0].x + to_center.x, frame.points[0].y + to_center.y};
        frame.point_count = 1;
        frame.axes[0] = atan2(repeater.step.y, repeater.step.x) * DEGREES_PER_RADIAN;
        frame.axes[1] = frame.axes[0] + 90.0;
        frame.axis_count = 2;
        frame.facing_axis = 1;
        frame.is_mirror = false;
    }
    return frame;
}

double alignmentOrientation(const Scene* scene, SceneItems item) {
    const AlignmentFrame frame = alignmentFrame(scene, item);
    double orientation = 0.0;
    if (frame.axis_count > 0) {
        orientation = remainder(frame.axes[0], 360.0);
    } else if (item.shapes) {
        const int shape_index = __builtin_ctzll(item.shapes);
        const Shape* shape = &scene->shapes[shape_index];
        orientation = sceneIsEllipse(scene, shape_index) ? scene->curves[shape->first_curve].parameters[4] : shape->rotation;
    }
    return fabs(orientation) < 1e-9 ? 0.0 : orientation;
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

double alignmentMiddleAngle(Vector2 a, Vector2 b, Vector2 position) {
    const double distance_a = fmax(hypot(a.x - position.x, a.y - position.y), 1e-12), distance_b = fmax(hypot(b.x - position.x, b.y - position.y), 1e-12);
    const Vector2 middle = {(a.x - position.x) / distance_a + (b.x - position.x) / distance_b, (a.y - position.y) / distance_a + (b.y - position.y) / distance_b};
    if (hypot(middle.x, middle.y) < 1e-6) return atan2(b.x - a.x, a.y - b.y) * DEGREES_PER_RADIAN;
    return atan2(middle.y, middle.x) * DEGREES_PER_RADIAN;
}

void alignmentFace(Scene* scene, SceneItems items, Vector2 a, Vector2 b) {
    const AlignmentFrame frame = alignmentFrame(scene, items);
    if (frame.axis_count == 0) return;
    const Vector2 position = frame.points[0];
    if (hypot(a.x - position.x, a.y - position.y) < 1e-9 || hypot(b.x - position.x, b.y - position.y) < 1e-9) return;
    // Between them both sides are the same
    const bool has_side = frame.is_mirror && alignmentAngle(a, b, position) < 179.9999;
    const double rotation = remainder(alignmentMiddleAngle(a, b, position) - frame.axes[frame.facing_axis], has_side ? 360.0 : 180.0);
    sceneRotateAndScaleItems(scene, items, position, rotation, 1.0);
}

// Of one copy of a repeater. Drawn shapes, that have no axes, use the ones they were drawn with.
static AlignmentFrame copyFrame(const Scene* scene, SceneItems item, int copy) {
    AlignmentFrame frame = alignmentFrame(scene, item, copy);
    const int shape_index = item.shapes ? __builtin_ctzll(item.shapes) : -1;
    if (frame.axis_count == 0 && shape_index >= 0 && !sceneIsEllipse(scene, shape_index)) {
        frame.axes[0] = scene->shapes[shape_index].rotation;
        frame.axes[1] = frame.axes[0] + 90.0;
        frame.axis_count = 2;
    }
    return frame;
}

AlignedRotation alignmentRotation(const Scene* scene, SceneItems items, const SceneItems* references, int reference_count, double rotation, double step, double tolerance, int copy) {
    AlignedRotation result = {rotation, 0.0, nullptr};
    const AlignmentFrame frame = copy >= 0 ? copyFrame(scene, items, copy) : alignmentFrame(scene, items);
    if (frame.axis_count == 0) return result;
    const Vector2 position = frame.points[0];

    double directions[9];
    const char* descriptions[9];
    int direction_count = 0;
    Vector2 centers[2] = {};
    for (int i = 0; i < reference_count; i++) centers[i] = alignmentFrame(scene, references[i]).points[0];
    if (reference_count == 2) {
        directions[direction_count] = alignmentMiddleAngle(centers[0], centers[1], position);
        descriptions[direction_count++] = "halfway between 1 and 2";
    }
    for (int i = 0; i < reference_count; i++) {
        const AlignmentFrame other = alignmentFrame(scene, references[i]);
        for (int j = 0; j < other.axis_count; j++) {
            directions[direction_count] = other.axes[j];
            descriptions[direction_count++] = i == 0 ? "parallel to 1" : "parallel to 2";
        }
        if (hypot(centers[i].x - position.x, centers[i].y - position.y) < 1e-6) continue;
        directions[direction_count] = atan2(centers[i].y - position.y, centers[i].x - position.x) * DEGREES_PER_RADIAN;
        descriptions[direction_count++] = i == 0 ? "towards 1" : "towards 2";
    }
    const int reference_direction_count = direction_count;
    if (copy >= 0) {
        const AlignmentFrame set = alignmentFrame(scene, items);
        for (int i = 0; i < 2; i++) {
            directions[direction_count] = set.axes[i];
            descriptions[direction_count++] = i == 0 ? "along the copies" : "across the copies";
        }
    }
    if (step > 0.0 && reference_direction_count > 0) {
        const double axis = frame.axes[reference_count == 2 ? frame.facing_axis : 0];
        result.rotation = rotation = round((axis + rotation - directions[0]) / step) * step + directions[0] - axis;
        tolerance = 1e-6;
    }

    double closest = tolerance;
    for (int i = 0; i < direction_count; i++) {
        for (int j = 0; j < frame.axis_count; j++) {
            const double correction = remainder(directions[i] - frame.axes[j] - rotation, 180.0);
            if (fabs(correction) >= closest) continue;
            closest = fabs(correction);
            result = {rotation + correction, directions[i], descriptions[i]};
        }
    }
    return result;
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

// Position between two references near another one: with a round angle, at the same
// distance, or both. Returns the same position if there is none nearer than tolerance.
static Vector2 snapBetween(Vector2 a, Vector2 b, Vector2 position, double tolerance, AlignmentGuides* guides) {
    const double distance_a = hypot(a.x - position.x, a.y - position.y), distance_b = hypot(b.x - position.x, b.y - position.y);
    if (hypot(b.x - a.x, b.y - a.y) < 1e-6 || distance_a < 1e-6 || distance_b < 1e-6) return position;
    const double angle = alignmentAngle(a, b, position), round_angle = round(angle / 15.0) * 15.0, proportion = distance_a / distance_b;
    const bool is_left = (b.x - a.x) * (position.y - a.y) - (b.y - a.y) * (position.x - a.x) >= 0.0;
    // Both things are better than the closest of them
    const double options[3][2] = {{round_angle, 1.0}, {angle, 1.0}, {round_angle, proportion}};
    double closest = tolerance;
    Vector2 result = position;
    for (int i = 0; i < 3; i++) {
        if (options[i][0] < 1.0 || (i > 0 && guides->has_point)) continue;
        const Vector2 option = alignmentPosition(a, b, options[i][0], options[i][1], is_left);
        const double distance = hypot(option.x - position.x, option.y - position.y);
        if (distance >= closest) continue;
        closest = distance;
        result = option;
        guides->has_point = i == 0;
        guides->is_same_distance = i < 2;
    }
    guides->angle = alignmentAngle(a, b, result);
    guides->point = result;
    guides->lines[0][0] = guides->lines[1][0] = result;
    guides->lines[0][1] = a;
    guides->lines[1][1] = b;
    guides->line_count = 2;
    return result;
}

// The reference, or without it the center of the domain and everything that is not in items.
static int otherFrames(const Scene* scene, SceneItems items, const SceneItems* reference, AlignmentFrame* others) {
    if (reference) {
        others[0] = alignmentFrame(scene, *reference);
        return 1;
    }
    int other_count = 1;
    others[0] = {};
    others[0].point_count = 1;
    for (int i = 0; i < scene->shape_count; i++) {
        if (!(items.shapes >> i & 1)) others[other_count++] = alignmentFrame(scene, {(uint64_t)1 << i, 0});
    }
    for (int i = 0; i < scene->pulse_count; i++) {
        if (!(items.pulses >> i & 1)) others[other_count++] = alignmentFrame(scene, {0, (uint64_t)1 << i});
    }
    return other_count;
}

// What is aligned of something that is moving. Its points move weight times the displacement.
struct MovingFrame {
    AlignmentFrame frame;
    double weight;
};

// Lines in some directions through a point that doesn't move, for the first frame.
struct FixedLines {
    Vector2 point;
    double angles[6];
    int count;
};

// Displacement that puts two points together, or else that puts the frames on one or
// two lines. With an axis, in degrees, they only move along it.
static Vector2 closestDisplacement(const MovingFrame* moving, int moving_count, const AlignmentFrame* others, int other_count, const FixedLines* fixed_lines,
                                   const double* axis, double tolerance, AlignmentGuides* guides) {
    Vector2 first_direction = {};
    if (axis) first_direction = {cos(*axis / DEGREES_PER_RADIAN), sin(*axis / DEGREES_PER_RADIAN)};
    Vector2 displacement = {};
    {
        double closest = tolerance;
        for (int m = 0; m < moving_count; m++) {
            for (int i = 0; i < other_count; i++) {
                for (int j = 0; j < others[i].point_count; j++) {
                    for (int k = 0; k < moving[m].frame.point_count; k++) {
                        const Vector2 point = moving[m].frame.points[k], other = others[i].points[j];
                        const Vector2 to_other = {other.x - point.x, other.y - point.y};
                        const double distance = hypot(to_other.x, to_other.y);
                        if (distance >= closest || (axis && fabs(first_direction.x * to_other.y - first_direction.y * to_other.x) > 1e-9)) continue;
                        closest = distance;
                        displacement = {to_other.x / moving[m].weight, to_other.y / moving[m].weight};
                        guides->point = other;
                        guides->has_point = true;
                    }
                }
            }
        }
        if (guides->has_point) return displacement;
    }

    // The second line is found moving along the first one
    for (int line = axis ? 1 : 0; line < 2; line++) {
        double closest = tolerance;
        Vector2 offset = {}, direction = {}, line_point = {};
        bool is_found = false;
        for (int m = 0; m < moving_count; m++) {
            const AlignmentFrame* frame = &moving[m].frame;
            const double weight = moving[m].weight;
            const Vector2 position = {frame->points[0].x + weight * displacement.x, frame->points[0].y + weight * displacement.y};
            const bool has_fixed_lines = fixed_lines && m == 0;
            for (int i = 0; i < other_count + (has_fixed_lines ? 1 : 0); i++) {
                // Its axes, or without them horizontal, vertical and the axes of what is moving
                const double default_angles[4] = {0.0, 90.0, frame->axes[0], frame->axes[1]};
                const double* angles = default_angles;
                int angle_count = 2 + frame->axis_count;
                Vector2 point;
                if (i == other_count) {
                    point = fixed_lines->point;
                    angles = fixed_lines->angles;
                    angle_count = fixed_lines->count;
                } else {
                    point = others[i].points[0];
                    if (others[i].axis_count > 0) {
                        angles = others[i].axes;
                        angle_count = others[i].axis_count;
                    }
                }
                for (int j = 0; j < angle_count; j++) {
                    const Vector2 along = {cos(angles[j] / DEGREES_PER_RADIAN), sin(angles[j] / DEGREES_PER_RADIAN)};
                    const double side = along.x * (point.y - position.y) - along.y * (point.x - position.x); // distance to the left
                    Vector2 option = {-along.y * side, along.x * side};
                    if (line == 1) {
                        const double sine = along.x * first_direction.y - along.y * first_direction.x;
                        if (fabs(sine) < 0.1) continue;
                        option = {first_direction.x * side / sine, first_direction.y * side / sine};
                    }
                    const double distance = hypot(option.x, option.y);
                    if (distance >= closest) continue;
                    closest = distance;
                    offset = {option.x / weight, option.y / weight};
                    direction = along;
                    line_point = point;
                    is_found = true;
                }
            }
        }
        if (!is_found) break;
        displacement = {displacement.x + offset.x, displacement.y + offset.y};
        if (line == 0) first_direction = direction;
        const double length = 4.0; // more than the domain
        guides->lines[line][0] = {line_point.x - length * direction.x, line_point.y - length * direction.y};
        guides->lines[line][1] = {line_point.x + length * direction.x, line_point.y + length * direction.y};
        guides->line_count = line + 1;
    }
    return displacement;
}

void alignmentSnap(Scene* scene, SceneItems items, const SceneItems* references, int reference_count, bool turns, double tolerance, AlignmentGuides* guides) {
    *guides = {};
    const Vector2 position = alignmentFrame(scene, items).points[0];
    if (!(items.shapes | items.pulses)) return;

    if (reference_count == 2) {
        const Vector2 a = alignmentFrame(scene, references[0]).points[0], b = alignmentFrame(scene, references[1]).points[0];
        const Vector2 aligned = snapBetween(a, b, position, tolerance, guides);
        if (guides->line_count == 0) return;
        sceneTranslateItems(scene, items, {aligned.x - position.x, aligned.y - position.y});
        if (turns) alignmentFace(scene, items, a, b);
        return;
    }

    AlignmentFrame others[MAX_SHAPES + MAX_PULSES + 1];
    const int other_count = otherFrames(scene, items, reference_count == 1 ? references : nullptr, others);
    double axis = 0.0;
    const bool shares_axis = reference_count == 1 && alignmentShareAxis(scene, items, references[0], turns, tolerance, &axis);
    if (shares_axis) {
        const Vector2 point = others[0].points[0], along = {cos(axis / DEGREES_PER_RADIAN), sin(axis / DEGREES_PER_RADIAN)};
        const double length = 4.0; // more than the domain
        guides->lines[0][0] = {point.x - length * along.x, point.y - length * along.y};
        guides->lines[0][1] = {point.x + length * along.x, point.y + length * along.y};
        guides->line_count = 1;
    }
    const MovingFrame moving = {alignmentFrame(scene, items), 1.0};
    sceneTranslateItems(scene, items, closestDisplacement(&moving, 1, others, other_count, nullptr, shares_axis ? &axis : nullptr, tolerance, guides));
}

void alignmentSnapBase(Scene* scene, const Scene* previous, SceneItems item, const SceneItems* references, int reference_count, double tolerance, AlignmentGuides* guides) {
    *guides = {};
    MovingFrame moving = {alignmentFrame(scene, item, 0), 1.0};
    const Vector2 position = moving.frame.points[0];
    Vector2 displacement;
    if (reference_count == 2) {
        const Vector2 a = alignmentFrame(scene, references[0]).points[0], b = alignmentFrame(scene, references[1]).points[0];
        const Vector2 aligned = snapBetween(a, b, position, tolerance, guides);
        displacement = {aligned.x - position.x, aligned.y - position.y};
    } else {
        moving.frame.axis_count = 0; // references without axes only have horizontal and vertical lines
        AlignmentFrame other = {};
        if (reference_count == 1) other = alignmentFrame(scene, references[0]);
        const AlignmentFrame set = alignmentFrame(previous, item);
        FixedLines lines;
        lines.point = alignmentFrame(previous, item, 0).points[0];
        lines.angles[0] = set.axes[0];
        lines.angles[1] = set.axes[1];
        lines.count = 2;
        displacement = closestDisplacement(&moving, 1, &other, reference_count, &lines, nullptr, tolerance, guides);
    }
    sceneTranslateItems(scene, item, displacement);
}

void alignmentSnapStep(Scene* scene, const Scene* previous, SceneItems item, const SceneItems* references, int reference_count, double tolerance, AlignmentGuides* guides) {
    *guides = {};
    Repeater* repeater = item.shapes ? &scene->shapes[__builtin_ctzll(item.shapes)].repeater : &scene->pulses[__builtin_ctzll(item.pulses)].repeater;
    if (repeater->count < 2) return;
    const int last = (int)repeater->count - 1;
    // Exactly where the pattern says, without the random part
    const double disorder = repeater->disorder;
    repeater->disorder = 0.0;
    // The center moves half of what the last copy does. With more rows it is only the last copy of the first one
    const bool has_rows = repeater->row_count > 1;
    MovingFrame moving[2] = {{alignmentFrame(scene, item, last), 1.0}, {alignmentFrame(scene, item), 0.5}};
    repeater->disorder = disorder;
    if (has_rows) moving[1] = moving[0];
    Vector2 displacement;
    if (reference_count == 2) {
        const Vector2 a = alignmentFrame(scene, references[0]).points[0], b = alignmentFrame(scene, references[1]).points[0];
        const Vector2 center = moving[1].frame.points[0], aligned = snapBetween(a, b, center, tolerance, guides);
        displacement = {(aligned.x - center.x) / moving[1].weight, (aligned.y - center.y) / moving[1].weight};
    } else {
        for (MovingFrame& part : moving) {
            part.frame.point_count = 1;
            part.frame.axis_count = 0;
        }
        const AlignmentFrame first = copyFrame(scene, item, 0);
        FixedLines lines;
        lines.point = first.points[0];
        lines.count = 0;
        lines.angles[lines.count++] = alignmentFrame(previous, item).axes[0];
        for (int i = 0; i < first.axis_count; i++) {
            lines.angles[lines.count++] = first.axes[i];
            if (first.axis_count == 1) lines.angles[lines.count++] = first.axes[i] + 90.0;
        }
        AlignmentFrame other = {};
        if (reference_count == 1) {
            other = alignmentFrame(scene, references[0]);
            for (int i = 0; i < other.axis_count; i++) lines.angles[lines.count++] = other.axes[i];
            const Vector2 to_other = {other.points[0].x - lines.point.x, other.points[0].y - lines.point.y};
            if (hypot(to_other.x, to_other.y) > 1e-6) lines.angles[lines.count++] = atan2(to_other.y, to_other.x) * DEGREES_PER_RADIAN;
        }
        displacement = closestDisplacement(moving, 2, &other, reference_count, &lines, nullptr, tolerance, guides);
    }
    const Vector2 step = {repeater->step.x + displacement.x / last, repeater->step.y + displacement.y / last};
    if (hypot(step.x, step.y) > 1e-3) repeaterSetStep(repeater, step);
}
