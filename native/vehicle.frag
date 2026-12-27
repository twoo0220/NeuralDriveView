#version 450
layout(location=0) in vec3 n;
layout(location=1) in vec3 toEye;
layout(location=2) flat in uint material;
layout(location=3) in vec3 world;
layout(location=0) out vec4 pixel;
#ifdef NDV_LAYER
layout(location=1) out vec4 surface;
#endif

void main() {
    vec3 V = normalize(toEye);
    vec3 N = normalize(n);
    if (dot(N,V) < 0.) N = -N;
    vec3 L = normalize(vec3(-.5,.4,.82));
    vec3 R = reflect(-V,N);
    float diffuse = max(0.,dot(N,L));
    float fresnel = pow(1.-clamp(dot(N,V),0.,1.),4.);
    float glint = pow(max(dot(R,L),0.),60.);
    vec3 sky = mix(vec3(.018,.033,.06),vec3(.45,.7,.98),smoothstep(-.12,.9,R.z));
    sky += .25*exp(-abs(R.z-.14)*24.);
    vec3 light = vec3(.26,.32,.41) + .52*diffuse + .14*N.z;
    vec3 paint = vec3(.69,.79,.9)*light + .35*glint + (.12+.4*fresnel)*sky;
    vec3 color;
    // Material ids match Surface in vehicle.cpp. Tinted glass is opaque for depth testing.
    switch (material) {
        case 0u: color = paint; break;
        case 1u: color = vec3(.008,.019,.033) + sky*(.14+.52*fresnel) + .36*glint; break;
        case 2u: color = vec3(.023,.031,.045)*light + .035*sky; break;
        case 3u: color = vec3(.015,.018,.023)*light; break;
        case 4u: color = vec3(.37,.46,.55)*light + .5*sky + .45*glint; break;
        case 5u: color = vec3(1.,.014,.007); break;
        case 6u: color = vec3(.78,.97,1.); break;
        default: color = vec3(.5,.6,.69)*light; break;
    }
    float seamWidth = max(fwidth(world.x),.012);
    if (material == 0u && abs(world.y) > .79 && world.z < 1.) {
        vec2 wheel = vec2(abs(world.x)-1.38, world.z-.345);
        float arch = smoothstep(.346,.38,length(wheel));
        float seam = min(abs(world.x+.49),abs(abs(world.x)-1.035));
        float panel = smoothstep(0.,seamWidth,seam);
        color *= (.20+.80*arch)*(.45+.55*panel);
    }
    if (material < 5u) color *= .65+.35*smoothstep(.04,.48,world.z);
    pixel = vec4(color,1.);
#ifdef NDV_LAYER
    surface = vec4(1.,0.,0.,1.);
#endif
}
