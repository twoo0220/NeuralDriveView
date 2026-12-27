#version 450
layout(location=0) in vec3 color;
layout(location=0) out vec4 pixel;
void main() {
    vec2 d = gl_PointCoord - .5;
    if (dot(d,d) > .25) discard;
    pixel = vec4(color,1.);
}
