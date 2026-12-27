#version 450
layout(set=0,binding=0) uniform sampler2D layers[5];
layout(push_constant) uniform Blend { float weight; } blend;
layout(location=0) out vec4 pixel;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 a = texelFetch(layers[0],p,0);
    vec4 b = texelFetch(layers[1],p,0);
    vec4 ma = texelFetch(layers[2],p,0);
    vec4 mb = texelFetch(layers[3],p,0);
    gl_FragDepth = texelFetch(layers[4],p,0).r;
    // Both views use the same orbit pose. Do not cross-fade either
    // silhouette when an object changes position between observations.
    if (max(ma.r,mb.r) > .02 || gl_FragDepth < 1.) {
        pixel = a;
        return;
    }
    float gap = 8.*abs(ma.g/max(ma.a,.01)-mb.g/max(mb.a,.01));
    float occlusion = smoothstep(.15,.38,gap)*smoothstep(.35,.8,min(ma.a,mb.a));
    pixel = mix(a,b,blend.weight*(1.-occlusion));
}
