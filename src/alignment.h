#pragma once

#include "scene.h"

// Exact positions of shapes and pulses with respect to others, for the editor.

// What can be aligned of a shape, a pulse or a group.
struct AlignmentFrame {
    Vector2 points[3]; // the center, or the vertex of a mirror, and then the foci
    int point_count; // 0 if there is nothing
    double axes[2]; // degrees, they go through the first point
    int axis_count;
    int facing_axis; // perpendicular to the longest side
    bool is_mirror; // has a single axis, that points to where it opens
};

struct AlignmentGuides {
    Vector2 lines[2][2]; // to draw them
    int line_count;
    Vector2 point; // of two that are together
    bool has_point;
    double angle; // with two references, in degrees
    bool is_same_distance; // to the two references
};

AlignmentFrame alignmentFrame(const Scene* scene, SceneItems items);

// Moves the items to the closest alignment, if it is nearer than tolerance.
// Without references they are aligned with everything else, and never turned.
// With one, with its points and axes. With two, the angle between the lines from
// the items to them is a multiple of 15 degrees or the distances are equal.
void alignmentSnap(Scene* scene, SceneItems items, const SceneItems* references, int reference_count, bool turns, double tolerance, AlignmentGuides* guides);

// Moves the items to the closest axis of reference, and turns theirs to be
// parallel to it. Mirrors face the reference. Returns false if it is not nearer
// than tolerance. angle is the one of the axis.
bool alignmentShareAxis(Scene* scene, SceneItems items, SceneItems reference, bool turns, double tolerance, double* angle);

// Point where the lines to a and b form an angle, in degrees, and whose distance
// to a is proportion times the one to b. If is_left, it is at the left going from a to b.
Vector2 alignmentPosition(Vector2 a, Vector2 b, double angle, double proportion, bool is_left);
double alignmentAngle(Vector2 a, Vector2 b, Vector2 position); // the opposite, from 0 to 180

// Turns the items to face halfway between a and b: a flat side reflects one to the other.
void alignmentFace(Scene* scene, SceneItems items, Vector2 a, Vector2 b);
