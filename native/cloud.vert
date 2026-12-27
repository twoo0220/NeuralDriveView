#version 450
layout(push_constant) uniform Camera {
    vec4 eye, right, down, forward, projection;
} cam;
layout(location=0) in vec3 position;
layout(location=1) in vec4 rgb;
layout(location=0) out vec3 color;
void main() {
    vec3 v = position - cam.eye.xyz;
    float z = dot(v,cam.forward.xyz);
    vec2 xy = vec2(dot(v,cam.right.xyz), dot(v,cam.down.xyz));
    float n = cam.projection.z, f = cam.projection.w;
    gl_Position = vec4(xy*cam.projection.xy, f*(z-n)/(f-n), z);
    gl_PointSize = 5.;
    color = mix(rgb.rgb/12.92, pow((rgb.rgb+.055)/1.055,vec3(2.4)), greaterThan(rgb.rgb,vec3(.04045)));
}
