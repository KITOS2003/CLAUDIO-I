#version 450

layout(location = 0) centroid in vec3 wave_color;
layout(location = 1) flat in vec3 solid_color;
layout(location = 2) centroid in float solidness;
layout(location = 3) in vec3 normal;
layout(location = 4) in vec3 position;
layout(location = 5) in float occlusion_shade;
layout(location = 0) out vec4 output_color;

// Must match src/renderer.cpp
layout(push_constant) uniform PushConstants {
    layout(offset = 96) vec3 camera_position;
    float solid_height;
    float light_strength;
};

void main() {
    vec3 across = cross(dFdx(position), dFdy(position));
    bool is_solid = solidness > 0.9999;
    vec3 color = (is_solid ? solid_color : wave_color) * occlusion_shade;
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
