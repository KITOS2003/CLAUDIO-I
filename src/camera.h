#pragma once

#include "linear_algebra.h"

// The grid lies in the xy plane, spanning [-1, 1] in both axes. z points up.
struct Camera {
    Vector3 position;
    float yaw;   // radians around z, 0 looks towards +x
    float pitch; // radians, positive looks up
    float vertical_field_of_view;
};

struct CameraAxes {
    Vector3 forward, right, up;
};

CameraAxes cameraAxes(const Camera* camera);

// Camera that circles around the grid, always looking at its center.
Camera cameraOrbitAtTime(double time);

// These produce Vulkan clip space: y points down, depth goes from 0 to 1.
Matrix4 cameraViewProjection(const Camera* camera, float aspect_ratio);

// 2D view of size width x height. With zoom 1 and center (0, 0) it fits the grid.
struct TopDownView {
    float center_x, center_y;
    float zoom;
};
float topDownPixelsPerUnit(const TopDownView* view, float width, float height);
Matrix4 topDownViewProjection(const TopDownView* view, float width, float height);
