#version 450
layout(push_constant) uniform Camera {
    vec4 eye;
    vec4 right;
    vec4 down;
    vec4 forward;
    vec4 projection;  // x/y focal scales, near, far
} cam;
layout(location = 0) flat out vec3 color;

const vec2 corners[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));

void main() {
    bool roof = gl_InstanceIndex == 1;
    vec2 halfSize = roof ? vec2(2, 1) : vec2(4, 3);
    // Offset the upper rectangle so opposite camera angles cannot look identical.
    vec2 center = roof ? vec2(0.5, 0.25) : vec2(0);
    vec3 world = vec3(center + corners[gl_VertexIndex] * halfSize, roof ? 1.0 : 0.0);
    vec3 v = world - cam.eye.xyz;
    float z = dot(v, cam.forward.xyz);
    float n = cam.projection.z;
    float f = cam.projection.w;
    vec2 xy = vec2(dot(v, cam.right.xyz), dot(v, cam.down.xyz));
    gl_Position = vec4(xy * cam.projection.xy, f * (z - n) / (f - n), z);
    color = roof ? vec3(1, 0, 0) : vec3(0, 1, 0);
}
