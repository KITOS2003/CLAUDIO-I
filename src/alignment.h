#pragma once

#include "scene.h"

// Exact positions of shapes and pulses with respect to others, for the editor.

// What can be aligned of a shape, a pulse or a group.
struct AlignmentFrame {
    Vector2 points[3]; // the center, or the vertex of a mirror, and then the foci. Of a repeater, only the center of all the copies
    int point_count; // 0 if there is nothing
    double axes[2]; // degrees, they go through the first point. The first one of a repeater follows its copies
    int axis_count;
    int facing_axis; // perpendicular to the longest side
    bool is_mirror; // has a single axis, that points to where it opens. Beams too, to where they go
};

struct AlignmentGuides {
    Vector2 lines[2][2]; // to draw them
    int line_count;
    Vector2 point; // of two that are together
    bool has_point;
    double angle; // with two references, in degrees
    bool is_same_distance; // to the two references
};

// Of a repeater it is the one of the whole set, or with the index of a copy the one of that copy.
AlignmentFrame alignmentFrame(const Scene* scene, SceneItems items, int copy = -1);

// Angle that a shape or a pulse keeps while it is edited, in degrees: 0 as it was created.
// Of a repeater, the one of its line.
double alignmentOrientation(const Scene* scene, SceneItems item);

// Moves the items to the closest alignment, if it is nearer than tolerance.
// Without references they are aligned with everything else, and never turned.
// With one, with its points and axes. With two, the angle between the lines from
// the items to them is a multiple of 15 degrees or the distances are equal.
void alignmentSnap(Scene* scene, SceneItems items, const SceneItems* references, int reference_count, bool turns, double tolerance, AlignmentGuides* guides);

// Repeaters that are edited are only aligned with themselves and with the references.
// Previous is the scene before the change.
// Moving the first copy: it stays on the line of the copies, or moves across it.
void alignmentSnapBase(Scene* scene, const Scene* previous, SceneItems item, const SceneItems* references, int reference_count, double tolerance, AlignmentGuides* guides);
// Changing the step, without moving the first copy: the line keeps its direction or
// follows the axes of the first copy. The last copy and the center go to the references.
void alignmentSnapStep(Scene* scene, const Scene* previous, SceneItems item, const SceneItems* references, int reference_count, double tolerance, AlignmentGuides* guides);

// Moves the items to the closest axis of reference, and turns theirs to be
// parallel to it. Mirrors face the reference. Returns false if it is not nearer
// than tolerance. angle is the one of the axis.
bool alignmentShareAxis(Scene* scene, SceneItems items, SceneItems reference, bool turns, double tolerance, double* angle);

// Point where the lines to a and b form an angle, in degrees, and whose distance
// to a is proportion times the one to b. If is_left, it is at the left going from a to b.
Vector2 alignmentPosition(Vector2 a, Vector2 b, double angle, double proportion, bool is_left);
double alignmentAngle(Vector2 a, Vector2 b, Vector2 position); // the opposite, from 0 to 180

// Direction halfway between a and b seen from position. When it is in the middle of
// both, one of the two that are perpendicular to them.
double alignmentMiddleAngle(Vector2 a, Vector2 b, Vector2 position);

// Corrects a rotation of the items around their first point, in degrees, so that one
// of their axes is parallel to the ones of a reference, points to it or is halfway
// between two of them. With a step, in degrees, the angle from the reference is a multiple
// of it. Otherwise it only changes if it is closer than tolerance, in degrees.
struct AlignedRotation {
    double rotation;
    double direction; // of the axis that is aligned
    const char* description; // null if it is not aligned
};
// With a copy of a repeater, it is the rotation of each copy in its place, and they
// are also aligned with their own line.
AlignedRotation alignmentRotation(const Scene* scene, SceneItems items, const SceneItems* references, int reference_count, double rotation, double step, double tolerance, int copy = -1);

// Turns the items to face halfway between a and b: a flat side reflects one to the other.
void alignmentFace(Scene* scene, SceneItems items, Vector2 a, Vector2 b);
