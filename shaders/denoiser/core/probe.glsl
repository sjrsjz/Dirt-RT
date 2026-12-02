#ifndef DIRT_MOMENT_PROBE_GLSL
#define DIRT_MOMENT_PROBE_GLSL

#include "/denoiser/core/state.glsl"

bool momentMatchedProbeEnabled() {
    return MOMENT_SPECULAR_LAMBDA > 0.0 && MOMENT_HISTORY_CAP > 1
        && any(greaterThan(resolution_global, uvec2(1)));
}

// The two moment packets occupy disjoint rectangles in the lighting ping-pong.
ivec2 momentProbeHistoryOffset(ivec2 probeSize) {
    return resolution_global.x > 1u ? ivec2(probeSize.x, 0) : ivec2(0, probeSize.y);
}

float momentSignalResponse(MomentState current, MomentState old, float strength) {
    if (strength <= 0.0) return 0.0;
    vec4 difference = current.mean - old.mean;
    vec2 numerator = strength * vec2(0.75, 0.25)
        * vec2(difference.w * difference.w, dot(difference.xyz, difference.xyz));
    vec2 variance = momentGateVariance(current) + momentGateVariance(old);
    if ((numerator.x > 0.0 && variance.x == 0.0)
            || (numerator.y > 0.0 && variance.y == 0.0)) return 1.0;
    float t = (numerator.x > 0.0 ? numerator.x / variance.x : 0.0)
        + (numerator.y > 0.0 ? numerator.y / variance.y : 0.0);
    if (t < 0.01) return t * (1.0 + t * (-0.5 + t * (1.0 / 6.0 - t / 24.0)));
    return 1.0 - exp(-t);
}

#endif
