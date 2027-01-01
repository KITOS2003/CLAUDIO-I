#version 450
#extension GL_GOOGLE_include_directive : require

layout(location = 0) centroid in vec3 wave_color;
layout(location = 1) flat in vec3 solid_color;
layout(location = 2) centroid in float solidness;
layout(location = 3) in vec3 normal;
layout(location = 4) in vec3 position;
layout(location = 5) in float occlusion_shade;
layout(location = 0) out vec4 output_color;

// Must match src/renderer.cpp
layout(push_constant) uniform PushConstants {
    layout(offset = 64) uint grid_size;
    layout(offset = 88) uint palette;
    layout(offset = 96) vec3 camera_position;
    float solid_height;
    float light_strength;
    uint shown_lines;
    float line_shift;
};

// Field lines in the lower 16 bits and equipotential ones in the others, see linePhase in src/potential.h. Then the tiles of src/electric_lines.h
layout(std430, set = 0, binding = 3) readonly buffer Phases {
    uint phases[];
};

#define PALETTE_COLOR(red, green, blue) vec3(red, green, blue)
const vec3 palette_colors[] = vec3[](
#include "../src/palettes.h"
);

const float LINE_HALF_WIDTH = 0.65; // in pixels

const uint MAX_LINE_TILES = 128u, TILE_CHARGES = 4u;
const float TURN = 6.2831853;

vec2 wrapPhase(vec2 value) {
    return value - floor(value + 0.5);
}

// Turns from one place to another around the origin
float turnsBetween(vec2 a, vec2 b) {
    return atan(a.x * b.y - a.y * b.x, dot(a, b)) / TURN;
}

// How much of the pixel each of the two lines covers
vec2 lineCoverage() {
    vec2 place = (position.xy + 1.0) * 0.5 * float(grid_size) - 0.5 - line_shift;
    vec2 along_x = dFdx(place), along_y = dFdy(place);
    ivec2 first = clamp(ivec2(floor(place)), ivec2(0), ivec2(int(grid_size) - 2));
    place = clamp(place - vec2(first), 0.0, 1.0);
    vec2 corners[4];
    bvec2 is_valid[4];
    for (int i = 0; i < 4; i++) {
        uint bits = phases[uint(first.y + (i >> 1)) * grid_size + uint(first.x + (i & 1))];
        uvec2 values = uvec2(bits & 65535u, bits >> 16);
        corners[i] = vec2(values) / 65535.0;
        is_valid[i] = lessThan(values, uvec2(65535u));
    }
    vec2 result = vec2(0.0);
    for (int k = 0; k < 2; k++) {
        if ((shown_lines >> k & 1u) == 0u) continue;
        // The values only have sense without their whole part, so they are the closest ones to a corner that has one. Corners in the solid continue the others
        int start = is_valid[0][k] ? 0 : is_valid[1][k] ? 1 : is_valid[2][k] ? 2 : 3;
        if (!is_valid[start][k]) continue;
        float values[4];
        for (int i = 0; i < 4; i++) values[i] = corners[i][k] - corners[start][k];
        // Around the closest charges the lines turn too fast to interpolate them. Their part is exact, and only the rest is interpolated
        float charge_value = 0.0;
        vec2 charge_gradient = vec2(0.0);
        uint tiles_per_side = min(grid_size / 4u, MAX_LINE_TILES), tile_size = grid_size / tiles_per_side;
        uvec2 tile = min(uvec2(first) / tile_size, uvec2(tiles_per_side - 1u));
        uint tile_start = grid_size * grid_size + 3u * TILE_CHARGES * (tile.y * tiles_per_side + tile.x);
        for (uint j = 0u; j < TILE_CHARGES && k == 0; j++) {
            vec3 charge = uintBitsToFloat(uvec3(phases[tile_start + 3u * j], phases[tile_start + 3u * j + 1u], phases[tile_start + 3u * j + 2u]));
            if (charge.z == 0.0) break;
            vec2 from_charge = vec2(first) - charge.xy, from_start = from_charge + vec2(start & 1, start >> 1), here = from_charge + place;
            for (int i = 0; i < 4; i++) values[i] -= charge.z * turnsBetween(from_start, from_charge + vec2(i & 1, i >> 1));
            charge_value += charge.z * turnsBetween(from_start, here);
            charge_gradient += charge.z / TURN * vec2(-here.y, here.x) / max(dot(here, here), 1e-8);
        }
        for (int i = 0; i < 4; i++) values[i] = is_valid[i][k] ? wrapPhase(vec2(values[i])).x : 0.0;
        for (int i = 0; i < 4; i++) {
            if (is_valid[i][k]) continue;
            bool has_x = is_valid[i ^ 1][k], has_y = is_valid[i ^ 2][k];
            if (has_x && has_y && is_valid[i ^ 3][k]) values[i] = values[i ^ 1] + values[i ^ 2] - values[i ^ 3];
            else if (has_x || has_y) values[i] = has_x ? values[i ^ 1] : values[i ^ 2];
        }
        float steepest = max(max(abs(values[1] - values[0]), abs(values[3] - values[2])), max(abs(values[2] - values[0]), abs(values[3] - values[1])));
        vec2 gradient = vec2(mix(values[1] - values[0], values[3] - values[2], place.y), mix(values[2] - values[0], values[3] - values[1], place.x)) + charge_gradient;
        float value = corners[start][k] + charge_value + mix(mix(values[0], values[1], place.x), mix(values[2], values[3], place.x), place.y);
        float per_pixel = length(vec2(dot(gradient, along_x), dot(gradient, along_y)));
        if (per_pixel < 1e-7) continue;
        float coverage = clamp(LINE_HALF_WIDTH + 0.5 - abs(wrapPhase(vec2(value)).x) / per_pixel, 0.0, 1.0);
        // They fade away where they are too close to be seen, or to be known, and where there is almost no field. The ones of a charge go on until they touch
        float charge_part = min(length(charge_gradient) / length(gradient), 1.0);
        coverage *= 1.0 - smoothstep(mix(0.12, 0.35, charge_part), mix(0.3, 0.7, charge_part), per_pixel);
        coverage *= 1.0 - smoothstep(0.3, 0.45, steepest);
        coverage *= smoothstep(0.5, 1.5, length(gradient) * float(grid_size));
        result[k] = coverage;
    }
    return result;
}

void main() {
    vec3 across = cross(dFdx(position), dFdy(position));
    bool is_solid = solidness > 0.9999;
    vec3 surface_color = wave_color;
    if (shown_lines != 0u) {
        vec2 coverage = lineCoverage();
        bool is_dark = dot(palette_colors[palette * PALETTE_COLOR_COUNT + 3], vec3(0.3, 0.6, 0.1)) < 0.4; // what has no field
        surface_color = mix(surface_color, is_dark ? vec3(0.15, 0.75, 0.25) : vec3(0.0, 0.22, 0.06), 0.85 * coverage.y);
        surface_color = mix(surface_color, is_dark ? vec3(0.8) : vec3(0.015), 0.85 * coverage.x);
    }
    vec3 color = (is_solid ? solid_color : surface_color) * occlusion_shade;
    if (light_strength > 0.0) {
        const vec3 light = normalize(vec3(-0.45, -0.35, 0.82));
        vec3 view = normalize(camera_position - position);
        vec3 unit_normal = is_solid ? normalize(across + vec3(0.0, 0.0, 1e-20)) : normalize(normal);
        if (is_solid && dot(unit_normal, view) < 0.0) unit_normal = -unit_normal;
        // A flat surface keeps the color of the palette
        float diffuse = 0.4 + 0.6 * max(dot(unit_normal, light), 0.0) / light.z;
        float shine = pow(max(dot(unit_normal, normalize(light + view)), 0.0), 70.0) * (is_solid ? 0.03 : 0.25) * occlusion_shade;
        color = mix(color, color * diffuse + shine, light_strength);
    }

    // Linear to sRGB, the image is presented without conversions
    color = min(color, 1.0);
    vec3 low = color * 12.92;
    vec3 high = 1.055 * pow(color, vec3(1.0 / 2.4)) - 0.055;
    output_color = vec4(mix(high, low, lessThanEqual(color, vec3(0.0031308))), 1.0);
}
