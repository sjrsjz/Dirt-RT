#ifndef DIRT_MOMENT_FULL_GUIDE_GLSL
#define DIRT_MOMENT_FULL_GUIDE_GLSL

#include "/denoiser/core/geometry.glsl"

#if MOMENT_SPECULAR
uniform usampler2D colortex3;
#else
uniform sampler2D momentDiffuseDepthSampler;
#endif

uvec4 momentLoadFullGuide(ivec2 p) {
#if MOMENT_SPECULAR
    return texelFetch(colortex3, p, 0);
#else
    return uvec4(floatBitsToUint(texelFetch(momentDiffuseDepthSampler, p, 0).x), 0u, 0u, 0u);
#endif
}

float momentFullDepth(ivec2 p) {
    return uintBitsToFloat(momentLoadFullGuide(p).x);
}

vec3 momentFullPlane(ivec2 p, ivec2 size) {
    float z = momentCoordinate(momentFullDepth(p));
    float l = momentCoordinate(momentFullDepth(max(p - ivec2(1, 0), ivec2(0))));
    float r = momentCoordinate(momentFullDepth(min(p + ivec2(1, 0), size - 1)));
    float u = momentCoordinate(momentFullDepth(max(p - ivec2(0, 1), ivec2(0))));
    float d = momentCoordinate(momentFullDepth(min(p + ivec2(0, 1), size - 1)));
    return vec3(z, momentMinmod(z - l, r - z), momentMinmod(z - u, d - z));
}

#endif
