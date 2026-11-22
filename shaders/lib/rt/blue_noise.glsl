#ifndef RT_BLUE_NOISE_GLSL
#define RT_BLUE_NOISE_GLSL

#define BLUE_NOISE_RT_BINDING
#include "/lib/common/blue_noise.glsl"
#undef BLUE_NOISE_RT_BINDING

const uvec2 RT_BLUE_NOISE_FRAME_ROTATION =
    uvec2(0xc13fa9a9u, 0x91e10da5u);

uint rtBlueNoisePassIndex() {
#if defined(FIRST_LOBE_DIFFUSE)
    return 0u;
#elif defined(FIRST_LOBE_REFLECTION)
    return 1u;
#elif defined(FIRST_LOBE_REFRACTION)
    return 2u;
#else
    return 3u;
#endif
}

// Each pass/dimension pair owns one independent 64x64 RG tile. A global
// Cranley-Patterson/Weyl rotation changes the sample every frame without
// destroying the screen-space blue-noise structure inside a frame.
vec2 rtBlueNoise2D(uvec2 pixel, uint dimensionPair) {
    uint slot = (rtBlueNoisePassIndex() * 2u + dimensionPair) & 7u;
    uvec2 phase = cam.frameId * RT_BLUE_NOISE_FRAME_ROTATION;
    vec2 rotation = vec2(phase >> 8u) * (1.0 / 16777216.0);
    return fract(screenBlueNoise(pixel, slot) + rotation);
}

#endif
