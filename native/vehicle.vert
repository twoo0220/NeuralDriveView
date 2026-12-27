#version 450
layout(push_constant) uniform Camera {
    vec4 eye, right, down, forward, projection;
} cam;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in uint surface;
layout(location=0) out vec3 n;
layout(location=1) out vec3 toEye;
layout(location=2) flat out uint material;
layout(location=3) out vec3 world;

void main() {
    vec3 v = position - cam.eye.xyz;
    float z = dot(v,cam.forward.xyz);
    vec2 xy = vec2(dot(v,cam.right.xyz), dot(v,cam.down.xyz));
    float nearZ = cam.projection.z, farZ = cam.projection.w;
    gl_Position = vec4(xy*cam.projection.xy, farZ*(z-nearZ)/(farZ-nearZ), z);
    toEye = -v;
    n = normal;
    material = surface;
    world = position;
}
