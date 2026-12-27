#version 450
layout(location=0) in vec2 offsetSigma;
layout(location=1) flat in vec4 tint;
layout(location=0) out vec4 pixel;
#ifdef NDV_LAYER
layout(location=1) out vec4 surface;
#endif

void main() {
    float r2 = dot(offsetSigma,offsetSigma);
    if (r2 > 9.) discard;
    float alpha = abs(tint.a)*exp(-.5*r2);
    pixel = vec4(tint.rgb*alpha,alpha);
#ifdef NDV_LAYER
    // Accumulate visible motion coverage and log depth in the same order.
    float depth = log2(1.+1./gl_FragCoord.w)/8.;
    surface = vec4(tint.a < 0. ? alpha : 0., depth*alpha, 0., alpha);
#endif
}
