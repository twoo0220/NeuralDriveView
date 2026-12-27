#version 450
layout(push_constant) uniform Camera {
    vec4 eye, right, down, forward, projection;
} cam;
layout(location=0) out vec3 world;
layout(location=1) flat out int material;
layout(location=2) out float distanceToEye;

const vec2 corners[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));

void main() {
    vec2 uv = corners[gl_VertexIndex];
    int i = gl_InstanceIndex;
    if (i == 0) {
        world = vec3(uv * 85.0, 0);
        material = 0;
    } else {
        // Four sides and one cap per roadside marker.
        int post = (i-1) / 5;
        int face = (i-1) % 5;
        vec2 base = vec2(float(post / 2 - 8) * 4.0, post%2 == 0 ? -5.8 : 5.8);
        float h = post%2 == 0 ? 0.85 : 1.2;
        float r = 0.085;
        if (face == 4) {
            world = vec3(base + uv*r, h);
        } else {
            vec2 side = face < 2 ? vec2(uv.x, 1) : vec2(1, uv.x);
            world = vec3(base + side * (face%2 == 0 ? r : -r), (uv.y+1)*h*.5);
        }
        material = 1 + face;
    }
    vec3 v = world - cam.eye.xyz;
    float z = dot(v,cam.forward.xyz);
    vec2 xy = vec2(dot(v,cam.right.xyz),dot(v,cam.down.xyz));
    float n = cam.projection.z, f = cam.projection.w;
    gl_Position = vec4(xy*cam.projection.xy, f*(z-n)/(f-n), z);
    distanceToEye = z;
}
