#pragma once

struct Vector3 {
    float x, y, z;
};

// Column major, like GLSL: elements[column][row]
struct Matrix4 {
    float elements[4][4];
};

Vector3 vectorAdd(Vector3 a, Vector3 b);
Vector3 vectorScale(Vector3 vector, float scale);
float vectorDot(Vector3 a, Vector3 b);
Vector3 vectorCross(Vector3 a, Vector3 b);

Matrix4 matrixMultiply(const Matrix4* a, const Matrix4* b);
