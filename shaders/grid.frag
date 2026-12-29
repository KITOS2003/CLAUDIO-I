#version 450

layout(location = 0) in vec3 vertex_color;
layout(location = 0) out vec4 output_color;

void main() {
    // Linear to sRGB, the image is presented without conversions
    vec3 low = vertex_color * 12.92;
    vec3 high = 1.055 * pow(vertex_color, vec3(1.0 / 2.4)) - 0.055;
    output_color = vec4(mix(high, low, lessThanEqual(vertex_color, vec3(0.0031308))), 1.0);
}
