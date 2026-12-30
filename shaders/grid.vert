#version 450
#extension GL_GOOGLE_include_directive : require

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
    uint palette;
    float color_curvature;            // 0 for a linear scale, see src/renderer.h
    vec3 camera_position;
    float solid_height;
    float light_strength;             // 0 in 2D mode
};

// The edges of the obstacles are inside of the triangles between solid and fluid, so the
// colors of both go to the fragment shader
layout(location = 0) centroid out vec3 wave_color;
layout(location = 1) flat out vec3 solid_color;
layout(location = 2) centroid out float solidness; // solid if it is at least 1
layout(location = 3) out vec3 normal; // of the waves
layout(location = 4) out vec3 position;
layout(location = 5) out float occlusion_shade;

#define PALETTE_COLOR(red, green, blue) vec3(red, green, blue)
const vec3 palette_colors[] = vec3[](
#include "../src/palettes.h"
);

const float SOLID_AMPLITUDE = 1.2676506002282294e30; // 2 to the power of 100, must match src/renderer.h
const int BLOCK_SIZE = 64;          // must match src/renderer.cpp

float amplitudeAt(ivec2 point) {
    return amplitudes[point.y * int(grid_size) + point.x];
}

// Where the boundary is, from the vertex. Only for the ones at the boundary, that have some of these bits
vec2 boundaryOffset(uint bits) {
    return (vec2(bits & 2047u, bits >> 11) - 1024.0) / 1000.0;
}

void main() {
    ivec2 point;
    int step_size;
    {
        int row = gl_InstanceIndex & 63, block = (gl_InstanceIndex >> 6) & 4095;
        int level = (gl_InstanceIndex >> 18) & 3;
        step_size = 1 << level;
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
    float amplitude = amplitudeAt(point);
    bool is_solid = amplitude >= SOLID_AMPLITUDE;
    bool is_boundary = false;
    vec2 offset = vec2(0.0);
    if (is_solid) {
        uint bits = floatBitsToUint(amplitude) & 0x7fffffu;
        amplitude = 0.0;
        if (bits != 0u) {
            // In the boundary. The wave there is the one around it
            is_boundary = true;
            offset = boundaryOffset(bits);
            int count = 0;
            for (int i = 0; i < 9; i++) {
                float neighbor = amplitudeAt(clamp(point + ivec2(i % 3, i / 3) - 1, ivec2(0), ivec2(grid_size - 1)));
                if (neighbor >= SOLID_AMPLITUDE) continue;
                amplitude += neighbor;
                count++;
            }
            amplitude /= float(max(count, 1));
        }
    }
    float height = is_solid ? solid_height : amplitude * height_scale;

    normal = vec3(0.0, 0.0, 1.0);
    if (height_scale > 0.0 && !is_solid) {
        // The next vertices to a wall are moved to its base, or it would not be vertical
        float heights[9];
        vec2 base = vec2(0.0);
        int base_count = 0;
        for (int i = 0; i < 9; i++) {
            ivec2 direction = ivec2(i % 3, i / 3) - 1;
            float neighbor = amplitudeAt(clamp(point + direction * step_size, ivec2(0), ivec2(grid_size - 1)));
            heights[i] = neighbor >= SOLID_AMPLITUDE ? height : neighbor * height_scale;
            if (neighbor < SOLID_AMPLITUDE || solid_height == 0.0) continue;
            uint bits = floatBitsToUint(neighbor) & 0x7fffffu;
            if (bits == 0u) continue;
            base += vec2(direction * step_size) + boundaryOffset(bits);
            base_count++;
        }
        if (base_count > 0) offset = 0.95 * base / float(base_count);
        normal = normalize(vec3(heights[3] - heights[5], heights[1] - heights[7], 2.0 * spacing * float(step_size)));
    }
    position = vec3((vec2(point) + 0.5 + offset) * spacing - 1.0, height);

    // It is 1 in the boundary and more inside, so it is also right along an edge of the mesh from
    // the fluid to the inside. Walls are solid everywhere
    solidness = is_boundary ? 1.0 : is_solid ? 2.0 : 0.0;
    if (solid_height > 0.0) solidness *= 10000.0;

    // Must match paletteColor in src/interface.cpp
    {
        uint first_color = palette * PALETTE_COLOR_COUNT;
        solid_color = palette_colors[first_color];
        float t = clamp(amplitude / amplitude_range, -1.0, 1.0);
        if (color_curvature > 0.0) t = asinh(color_curvature * t) / asinh(color_curvature);
        float color_position = 2.0 * t + 2.0;
        uint interval = min(uint(color_position), 3);
        wave_color = mix(palette_colors[first_color + 1 + interval], palette_colors[first_color + 2 + interval], color_position - float(interval));
    }

    // Blend the ambient occlusion of the closest points. It changes abruptly at
    // the boundaries, so only points on the same side are used if there are any.
    occlusion_shade = 1.0;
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
            bool other_is_solid = amplitudeAt(other_vertex) >= SOLID_AMPLITUDE;
            sum += weight * occlusion;
            if (other_is_solid != is_solid) continue;
            same_side_sum += weight * occlusion;
            same_side_weight += weight;
        }
        occlusion_shade = exp(-ambient_occlusion_strength * (same_side_weight > 0.0 ? same_side_sum / same_side_weight : sum));
    }

    gl_Position = view_projection * vec4(position, 1.0);
}
