#ifndef DIRT_MOMENT_LOBE_HISTORY_GLSL
#define DIRT_MOMENT_LOBE_HISTORY_GLSL

#include "/denoiser/core/geometry.glsl"

uniform usampler2D momentLobeASampler;
uniform usampler2D momentLobeBSampler;

uint momentLobeFrameTag(int frame) {
    return (uint(frame) & 0xffffu) ^ 0x9bc6u;
}

uint momentPackLobeHistory(float roughness, int frame) {
    uint value = roughness >= 0.0 ? momentPackRoughness(roughness) & 0xffffu : 0xffffu;
    return value | (momentLobeFrameTag(frame) << 16u);
}

float momentReadLobeHistory(ivec2 p, int frame) {
    uint word = (frame & 1) == 0
        ? texelFetch(momentLobeASampler, p, 0).x
        : texelFetch(momentLobeBSampler, p, 0).x;
    if ((word >> 16u) != momentLobeFrameTag(frame) || (word & 0xffffu) == 0xffffu)
        return -1.0;
    return momentRoughness(word);
}

#endif
