#version 450
layout(location=0) in vec3 world;
layout(location=1) flat in int material;
layout(location=2) in float distanceToEye;
layout(location=0) out vec4 pixel;

float line(float d, float thickness) {
    float edge = max(fwidth(d)*.5, .001);
    return 1.0-smoothstep(thickness-edge, thickness+edge, abs(d));
}

void main() {
    vec2 p = world.xy;
    vec3 fog = vec3(.075, .13, .21);
    vec3 cyan = vec3(.055, .85, .91);
    vec3 amber = vec3(1., .51, .08);
    vec3 col;
    if (material == 0) {
        vec2 grid = abs(fract(p+.5)-.5);
        float y = abs(p.y);
        col = mix(vec3(.027,.045,.075), vec3(.013,.024,.045), step(5.4,y));
        col += vec3(.023,.033,.045)*max(line(grid.x,.009),line(grid.y,.009));
        float dash = line(y-1.8,.052)*step(.42,fract((p.x+1.)/4.));
        col = mix(col,vec3(.56,.66,.76), dash);
        col = mix(col,amber,line(y-5.25,.055));
        // Reference rings at 3 and 5 metres.
        float ring = length(p);
        col = mix(col,cyan,.38*max(line(ring-3.,.018),line(ring-5.,.018)));
        // Soft analytic contact shadows in the same vehicle-centred space as the mesh.
        vec2 q = max(abs(p - vec2(.15,-.12))-vec2(1.8,.57),0.);
        float body = 1.-smoothstep(.12,.84,length(q));
        vec2 wheel = (abs(p)-vec2(1.38,.82))/vec2(.45,.24);
        float tire = 1.-smoothstep(.15,1.,length(wheel));
        col *= (1.-.84*body)*(1.-.93*tire);
    } else {
        col = vec3(.25,.34,.45)*(material < 3 ? .8 : .55);
        if (world.z > (world.y > 0 ? .95 : .6)) col = world.y > 0 ? amber : cyan;
    }
    pixel = vec4(mix(col,fog,smoothstep(12.,55.,distanceToEye)),1.);
}
