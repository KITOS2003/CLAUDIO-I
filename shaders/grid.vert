#version 450

// The mesh has no vertex buffer. It is divided in square blocks, and each one is
// drawn using all the vertices, one of every 2, 4 or 8. Every instance is a triangle
// strip between two consecutive rows of a block, with vertices alternating between
// both rows. gl_InstanceIndex has, starting from the lowest bits:
//     6 bits: row in the block
//     12 bits: block
//     5 x 2 bits: level of the block and of the ones at its left, right, bottom and
//     top. The distance between used vertices is 2 to the power of the level.

layout(std430, set = 0, binding = 0) readonly buffer Amplitudes {
    float amplitudes[];
};

// See shaders/occlusion.comp
layout(std430, set = 0, binding = 1) readonly buffer Occlusions {
    float occlusions[];
};

layout(push_constant) uniform PushConstants {
    mat4 view_projection;
    uint grid_size;
    float height_scale;               // 0 in 2D mode
    float amplitude_range;            // amplitude shown with the most intense color
    float ambient_occlusion_strength; // 0 disables it
    uint vertices_per_occlusion;      // distance between the points with occlusion
    uint occlusion_size;              // points with occlusion per side
};

layout(location = 0) out vec3 vertex_color;

const float SOLID_AMPLITUDE = 1e30; // must match src/renderer.h
const int BLOCK_SIZE = 64;          // must match src/renderer.cpp

float heightAt(ivec2 point) {
    float amplitude = amplitudes[point.y * int(grid_size) + point.x];
    return amplitude == SOLID_AMPLITUDE ? 0.0 : amplitude * height_scale;
}

void main() {
    ivec2 point;
    {
        int row = gl_InstanceIndex & 63, block = (gl_InstanceIndex >> 6) & 4095;
        int level = (gl_InstanceIndex >> 18) & 3;
        ivec4 neighbor_steps = ivec4(1) << ((ivec4(gl_InstanceIndex) >> ivec4(20, 22, 24, 26)) & 3);
        ivec2 local = ivec2(gl_VertexIndex >> 1, row + (gl_VertexIndex & 1)) << level;

        // The edges only use vertices that the neighbor also has, to not leave cracks
        ivec2 edge = local;
        if (local.x == 0) edge.y &= -neighbor_steps.x;
        if (local.x == BLOCK_SIZE) edge.y &= -neighbor_steps.y;
        if (local.y == 0) edge.x &= -neighbor_steps.z;
        if (local.y == BLOCK_SIZE) edge.x &= -neighbor_steps.w;

        int blocks_per_side = (int(grid_size) - 2) / BLOCK_SIZE + 1;
        point = min(ivec2(block % blocks_per_side, block / blocks_per_side) * BLOCK_SIZE + edge, ivec2(grid_size - 1));
    }
    float spacing = 2.0 / float(grid_size); // vertices are at the center of their cells
    float amplitude = amplitudes[point.y * int(grid_size) + point.x];
    float height = heightAt(point);

    // Diverging palette: blue is negative, white is zero, red is positive
    vec3 color = vec3(0.10, 0.11, 0.12);
    if (amplitude != SOLID_AMPLITUDE) {
        const vec3 zero_color = vec3(0.88, 0.88, 0.86);
        float t = clamp(amplitude / amplitude_range, -1.0, 1.0);
        vec3 middle_color  = t < 0.0 ? vec3(0.12, 0.38, 0.75) : vec3(0.86, 0.25, 0.10);
        vec3 extreme_color = t < 0.0 ? vec3(0.01, 0.05, 0.28) : vec3(0.28, 0.01, 0.02);
        t = abs(t);
        color = t < 0.5 ? mix(zero_color, middle_color, t * 2.0) : mix(middle_color, extreme_color, t * 2.0 - 1.0);
    }

    // Blend the ambient occlusion of the closest points. It changes abruptly at
    // the boundaries, so only points on the same side are used if there are any.
    if (ambient_occlusion_strength > 0.0) {
        int step_size = int(vertices_per_occlusion);
        ivec2 first = point / step_size;
        ivec2 last = min(first + 1, ivec2(occlusion_size - 1));
        ivec2 first_vertex = first * step_size;
        ivec2 last_vertex = min(last * step_size, ivec2(grid_size - 1));
        vec2 position = vec2(point - first_vertex) / vec2(max(last_vertex - first_vertex, ivec2(1)));
        float same_side_sum = 0.0, same_side_weight = 0.0, sum = 0.0;
        for (int i = 0; i < 4; i++) {
            bvec2 is_last = bvec2((i & 1) != 0, (i & 2) != 0);
            vec2 weights = mix(1.0 - position, position, is_last);
            float weight = weights.x * weights.y;
            if (weight == 0.0) continue;
            ivec2 other = mix(first, last, is_last);
            ivec2 other_vertex = mix(first_vertex, last_vertex, is_last);
            float occlusion = occlusions[other.y * int(occlusion_size) + other.x];
            bool is_solid = amplitudes[other_vertex.y * int(grid_size) + other_vertex.x] == SOLID_AMPLITUDE;
            sum += weight * occlusion;
            if (is_solid != (amplitude == SOLID_AMPLITUDE)) continue;
            same_side_sum += weight * occlusion;
            same_side_weight += weight;
        }
        color *= exp(-ambient_occlusion_strength * (same_side_weight > 0.0 ? same_side_sum / same_side_weight : sum));
    }

    vertex_color = color;
    gl_Position = view_projection * vec4((vec2(point) + 0.5) * spacing - 1.0, height, 1.0);
}
