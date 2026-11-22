#ifndef DIRT_RT_BLUE_NOISE_GLSL
#define DIRT_RT_BLUE_NOISE_GLSL

#ifdef BLUE_NOISE_RT_BINDING
// Vulkanite sorts custom texture names and binds this one first in set 2.
layout(set = 2, binding = 0)
#endif
uniform sampler2D aaaRtBlueNoise;

vec2 screenBlueNoise(uvec2 pixel, uint slot) {
    const uint tileSize = 64u;
    const uint columns = 4u;
    uvec2 spatialOffset = uvec2(slot * 37u, slot * 17u);
    uvec2 localPixel = (pixel + spatialOffset) & (tileSize - 1u);
    uvec2 tile = uvec2(slot & (columns - 1u), slot / columns);
    ivec2 atlasPixel = ivec2(localPixel + tile * tileSize);
    vec2 encoded = texelFetch(aaaRtBlueNoise, atlasPixel, 0).rg;
    return encoded * (255.0 / 256.0) + (0.5 / 256.0);
}

#endif
