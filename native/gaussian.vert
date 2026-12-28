#version 450
#extension GL_GOOGLE_include_directive : require
#include "vehicle_shadow.glsl"
layout(push_constant) uniform View {
    vec4 eye, right, down, forward, projection;
    vec4 viewport;
    vec4 vehicle;
} cam;

// See native/gaussian.h. One sorted index is supplied per four-vertex instance.
struct Gaussian {
    vec4 centerOpacity;
    vec4 rotation;
    vec4 sigmaConfidence;
    vec4 colorSeconds;
};
layout(std430,set=0,binding=0) readonly buffer Scene { Gaussian splats[]; };
#ifndef NDV_ORDERED
layout(location=0) in uint index;
#endif
layout(location=0) out vec2 offsetSigma;
layout(location=1) flat out vec4 tint;

vec3 rotate(vec4 q, vec3 v) {
    return v + 2.*cross(q.xyz, cross(q.xyz,v) + q.w*v);
}

void main() {
#ifdef NDV_ORDERED
    // CUDA already gathered the visible prefix in draw order.
    uint index = uint(gl_InstanceIndex);
#endif
    Gaussian g = splats[index & 0x7fffffffu];
    vec3 p = g.centerOpacity.xyz - cam.eye.xyz;
    float z = dot(p,cam.forward.xyz);
    float n = cam.projection.z, f = cam.projection.w;
    vec2 cameraXY = vec2(dot(p,cam.right.xyz), dot(p,cam.down.xyz));
    // Perspective linearization breaks down far outside the view cone at small z.
    // Reject centres outside a padded frustum before evaluating the Jacobian.
    if (z <= n || z >= f || any(greaterThan(abs(cameraXY*cam.projection.xy),vec2(1.35*z)))) {
        gl_Position = vec4(0,0,2,1);
        return;
    }
    vec2 xy = cameraXY/z;
    // Derivatives of perspective projection in pixels per metre.
    vec2 focal = .5*cam.projection.xy*cam.viewport.xy;
    vec3 dx = (cam.right.xyz-xy.x*cam.forward.xyz)*(focal.x/z);
    vec3 dy = (cam.down.xyz-xy.y*cam.forward.xyz)*(focal.y/z);
    vec4 qi = normalize(g.rotation)*vec4(-1,-1,-1,1);
    vec3 a = rotate(qi,dx)*g.sigmaConfidence.xyz;
    vec3 b = rotate(qi,dy)*g.sigmaConfidence.xyz;
    // Cholesky factor of J R diag(sigma^2) R^T J^T + 0.25 I.
    float l00 = sqrt(dot(a,a)+.25);
    float l10 = dot(a,b)/l00;
    float l11 = sqrt(max(.25,dot(b,b)+.25-l10*l10));
    offsetSigma = vec2((gl_VertexIndex & 1)*2-1, (gl_VertexIndex & 2)-1)*3.;
    vec2 delta = mat2(l00,l10,0.,l11)*offsetSigma;
    vec2 ndc = xy*cam.projection.xy + 2.*delta/cam.viewport.xy;
    gl_Position = vec4(ndc*z, f*(z-n)/(f-n), z);
    tint = vec4(g.colorSeconds.rgb,g.centerOpacity.w*g.sigmaConfidence.w);
    // The high index bit marks motion. Preserve the 64-byte scene format.
    if ((index & 0x80000000u) != 0u) tint.a = -tint.a;
    // Approximate contact darkening on the road, in the moving vehicle frame.
    vec2 heading = cam.vehicle.zw;
    if (dot(heading,heading) > .5 && abs(g.centerOpacity.z) < .25) {
        vec2 d = g.centerOpacity.xy - cam.vehicle.xy;
        vec2 local = vec2(dot(d,heading),dot(d,vec2(-heading.y,heading.x)));
        tint.rgb *= mix(roadLight(local),1.,smoothstep(.07,.25,abs(g.centerOpacity.z)));
    }
}
