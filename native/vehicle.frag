#version 450
layout(location=0) in vec3 n;
layout(location=1) in vec3 toEye;
layout(location=2) flat in uint material;
layout(location=3) in vec3 world;
layout(location=0) out vec4 pixel;
#ifdef NDV_LAYER
layout(location=1) out vec4 surface;
#endif

// Signed distances on the shell keep glazing, lights and shut lines flush
// at grazing angles. Use one footprint, computed before material branches.
float fill(float d, float aa) {
    return 1.-smoothstep(-aa,aa,d);
}
float panel(vec2 p, vec2 halfSize, float radius) {
    vec2 d=abs(p)-halfSize+radius;
    return length(max(d,vec2(0.)))+min(max(d.x,d.y),0.)-radius;
}

// Analytic sky, horizon and ground reflection in the vehicle frame.
vec3 environment(vec3 r) {
    float h=r.z+.05*r.x-.075*r.y;
    vec3 sky=mix(vec3(.86,.93,1.),vec3(.13,.32,.57),smoothstep(.02,.94,h));
    vec3 ground=mix(vec3(.16,.17,.19),vec3(.018,.029,.046),smoothstep(-.7,.015,h));
    return mix(ground,sky,smoothstep(.015,.11,h))+
           vec3(.36,.39,.42)*exp(-abs(h-.18)*21.);
}

vec3 rear(vec3 base, float y, float z, float aa) {
    float lamp=z-.79-.038*smoothstep(.48,.88,y);
    float outside=max(y-.867,abs(lamp)-.035-.042*smoothstep(.36,.60,y));
    vec3 lens=vec3(.058,.006,.009)+vec3(.19,.012,.009)*smoothstep(.35,.72,y);
    base=mix(base,vec3(.009,.014,.021),fill(outside-.012,aa));
    base=mix(base,lens,fill(outside,aa));
    float led=min(abs(lamp-.012)-.013,max(.48-y,abs(lamp+.038)-.012));
    base=mix(base,vec3(1.,.011,.006),fill(max(led,y-.848),aa));
    base+=vec3(.33,.035,.014)*fill(max(abs(lamp-.012)-.004,y-.846),aa);
    // Licence recess, lower diffuser and corner reflectors.
    float recess=panel(vec2(y,z-.563),vec2(.336,.102),.04);
    base*=.55+.45*smoothstep(-.038,.018,recess);
    float plate=panel(vec2(y,z-.557),vec2(.243,.062),.013);
    base=mix(base,vec3(.019,.027,.043),fill(plate-.011,aa));
    base=mix(base,vec3(.54,.60,.65),fill(plate,aa));
    base=mix(base,vec3(.022,.032,.046),fill(z-.33-.07*smoothstep(.38,.8,y),aa));
    return mix(base,vec3(.52,.008,.005),fill(panel(vec2(y-.67,z-.415),vec2(.107,.013),.012),aa));
}

vec3 front(vec3 base, float y, float z, float aa) {
    vec2 p=vec2(y-.602,z-.748-.105*(y-.602));
    float lamp=panel(p,vec2(.245,.055),.035);
    base=mix(base,vec3(.018,.04,.067),fill(lamp,aa));
    float strip=min(abs(p.y-.021)-.012,max(abs(p.x-.196)-.012,abs(p.y)-.028));
    base=mix(base,vec3(.74,.94,1.),fill(max(strip,lamp+.01),aa));
    float vent=panel(vec2(y,z-.374),vec2(.57-.55*(z-.37),.091),.048);
    float flank=panel(vec2(y-.711,z-.501),vec2(.054,.118),.041);
    return mix(base,vec3(.011,.018,.027),fill(min(vent,flank),aa));
}

void main() {
    vec3 V=normalize(toEye);
    vec3 N=normalize(n);
    if (dot(N,V)<0.) N=-N;
    vec3 L=normalize(vec3(-.47,.36,.81));
    vec3 R=reflect(-V,N);
    float diffuse=max(0.,dot(N,L));
    float fresnel=pow(1.-clamp(dot(N,V),0.,1.),4.);
    float spec=max(0.,dot(R,L));
    vec3 sky=environment(R);
    vec3 light=vec3(.22,.27,.34)+.37*diffuse+.19*N.z;
    float y=abs(world.y), z=world.z, x=world.x+1.38;
    vec3 footprint=fwidth(world);
    float aa=clamp(.44*max(footprint.x,max(footprint.y,footprint.z)),.002,.024);
    vec3 paint=vec3(.53,.66,.79)*light+(.15+.32*fresnel)*sky+
               .19*pow(spec,16.)+.57*pow(spec,96.);
    vec3 glass=vec3(.004,.015,.026)+sky*(.065+.34*fresnel)+.36*pow(spec,110.);
    vec3 trim=vec3(.018,.027,.041)*light+.028*sky;
    vec3 color;
    // Surface ids match vehicle.cpp. Tinted glass always writes opaque depth.
    switch (material) {
        case 0u: {
            color=paint;
            if (z>1.46) {
                float roof=panel(vec2(x-.91,world.y),vec2(.698,.555),.185);
                color=mix(paint,trim,fill(roof-.024,aa));
                color=mix(color,glass,fill(roof,aa)*smoothstep(.011,.011+2.*aa,abs(x-.88)));
            } else if (x<-.50) {
                color=rear(paint,y,z,aa);
            } else if (x>3.19) {
                color=front(paint,y,z,aa);
            } else if (y>.78) {
                float arch=length(vec2(abs(world.x)-1.38,z-.345));
                color*=.65+.35*smoothstep(.369,.41,arch);
                color=mix(color,trim,fill(arch-.365,aa));
                float seam=min(abs(x-.89),min(abs(x+.30-.34*(.97-z)),abs(x-2.33+.12*(.97-z))));
                color*=1.-.58*fill(seam-.005,aa)*smoothstep(.29,.36,z);
                float handle=panel(vec2(min(abs(x+.085),abs(x-1.11)),z-.846),vec2(.086,.014),.014);
                color=mix(color,trim,fill(handle,aa));
            }
            break;
        }
        case 1u: {
            float h=z-1.02;
            // Across the corner the window boundary depends on both
            // longitudinal and lateral position. Follow the tapered cabin.
            float side=y-(.85-.345*h);
            float rearEdge=x+.69-1.48*h-.57*h*h;
            float frontEdge=2.48-1.38*h-.63*h*h-x;
            float corner=min(rearEdge,frontEdge)+1.6*side;
            float pillar=min(corner+.24,(x<.9 ? .24 : .125)-corner);
            float frame=min(h,.44-h);
            color=mix(glass,trim,fill(frame-.017,aa));
            color=mix(color,trim,fill(-pillar-.034,aa));
            color=mix(color,paint,fill(-pillar,aa));
            if (corner>.24)
                color=mix(color,trim,fill(abs(x-.89)-.065,aa));
            break;
        }
        case 2u: color=trim; break;
        case 3u: color=vec3(.016,.018,.022)*(.39+.44*diffuse)+.009*sky; break;
        case 4u: color=vec3(.42,.51,.62)*light+.38*sky+.40*pow(spec,42.); break;
        case 5u: color=vec3(1.,.01,.006); break;
        case 6u: color=x<1.974 ? sky*.39 : (z>1.066 ? paint : trim); break;
        default: color=paint; break;
    }
    color*=.58+.42*smoothstep(0.,.48,z);
    pixel=vec4(color,1.);
#ifdef NDV_LAYER
    surface=vec4(1.,0.,0.,1.);
#endif
}
