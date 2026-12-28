// Metres from the axle midpoint. The broad penumbra is offset away from
// the paint shader's key light. Contact stays fixed to the four wheels.
float roadLight(vec2 local) {
    vec2 p=abs(local);
    if (p.x>3.2 || p.y>1.75) return 1.;
    vec2 offset=max(abs(local-vec2(.16,-.12))-vec2(1.82,.54),vec2(0.));
    float penumbra=1.-smoothstep(.09,.99,length(offset));
    vec2 under=max(p-vec2(1.93,.58),vec2(0.));
    float chassis=1.-smoothstep(.06,.57,length(under));
    vec2 contact=(p-vec2(1.38,.82))/vec2(.32,.216);
    float tire=1.-smoothstep(.34,1.,length(contact));
    return (1.-.43*penumbra)*(1.-.68*chassis)*(1.-.92*tire);
}
