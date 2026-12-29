#include "camera.h"

#include <math.h>

CameraAxes cameraAxes(const Camera* camera) {
    CameraAxes axes;
    float cos_yaw = cosf(camera->yaw), sin_yaw = sinf(camera->yaw);
    float cos_pitch = cosf(camera->pitch), sin_pitch = sinf(camera->pitch);
    axes.forward = {cos_yaw * cos_pitch, sin_yaw * cos_pitch, sin_pitch};
    axes.right = {sin_yaw, -cos_yaw, 0.0f};
    axes.up = vectorCross(axes.right, axes.forward);
    return axes;
}

Camera cameraOrbitAtTime(double time) {
    const float distance = 2.9f;
    const float height = 1.7f;
    float angle = (float)fmod(time * 0.15, 2.0 * M_PI) - 2.0f;

    Camera camera;
    camera.position = {distance * cosf(angle), distance * sinf(angle), height};
    camera.yaw = angle + (float)M_PI;
    camera.pitch = -atan2f(height + 0.1f, distance);
    camera.vertical_field_of_view = 0.8f;
    return camera;
}

Matrix4 cameraViewProjection(const Camera* camera, float aspect_ratio) {
    const float near_plane = 0.01f;
    const float far_plane = 50.0f;
    CameraAxes axes = cameraAxes(camera);

    Vector3 rows[3] = {axes.right, vectorScale(axes.up, -1.0f), axes.forward};
    Matrix4 view = {};
    for (int row = 0; row < 3; row++) {
        view.elements[0][row] = rows[row].x;
        view.elements[1][row] = rows[row].y;
        view.elements[2][row] = rows[row].z;
        view.elements[3][row] = -vectorDot(rows[row], camera->position);
    }
    view.elements[3][3] = 1.0f;

    float focal_length = 1.0f / tanf(camera->vertical_field_of_view * 0.5f);
    Matrix4 projection = {};
    projection.elements[0][0] = focal_length / aspect_ratio;
    projection.elements[1][1] = focal_length;
    projection.elements[2][2] = far_plane / (far_plane - near_plane);
    projection.elements[2][3] = 1.0f;
    projection.elements[3][2] = -near_plane * far_plane / (far_plane - near_plane);

    return matrixMultiply(&projection, &view);
}

float topDownPixelsPerUnit(const TopDownView* view, float width, float height) {
    const float margin = 0.94f;
    return 0.5f * margin * view->zoom * (width < height ? width : height);
}

Matrix4 topDownViewProjection(const TopDownView* view, float width, float height) {
    float pixels_per_unit = topDownPixelsPerUnit(view, width, height);
    float scale_x = 2.0f * pixels_per_unit / width, scale_y = -2.0f * pixels_per_unit / height;
    Matrix4 result = {};
    result.elements[0][0] = scale_x;
    result.elements[1][1] = scale_y;
    result.elements[3][0] = -view->center_x * scale_x;
    result.elements[3][1] = -view->center_y * scale_y;
    result.elements[3][2] = 0.5f;
    result.elements[3][3] = 1.0f;
    return result;
}
