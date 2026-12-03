#ifndef DIRT_RT_VOLUME_FOG_SHADOW_GLSL
#define DIRT_RT_VOLUME_FOG_SHADOW_GLSL

#include "/lib/buffers/frame_data.glsl"

const int FOG_SHADOW_WIDTH = 512;
const int FOG_SHADOW_FINE_CELL = 4;
const int FOG_SHADOW_COARSE_CELL = 16;
const int FOG_SHADOW_FINE_WIDTH = FOG_SHADOW_WIDTH / FOG_SHADOW_FINE_CELL;
const int FOG_SHADOW_COARSE_WIDTH = FOG_SHADOW_WIDTH / FOG_SHADOW_COARSE_CELL;
const ivec2 FOG_SHADOW_BOUNDS_SIZE = ivec2(FOG_SHADOW_FINE_WIDTH,
    FOG_SHADOW_FINE_WIDTH + FOG_SHADOW_COARSE_WIDTH);
const float FOG_SHADOW_DIAMETER = VOLUMETRIC_FOG_DISTANCE * 2.0625;
const float FOG_SHADOW_TEXEL = FOG_SHADOW_DIAMETER / float(FOG_SHADOW_WIDTH);
const float FOG_SHADOW_NEAR = 384.0;
const float FOG_SHADOW_TRACE_LENGTH = FOG_SHADOW_NEAR + VOLUMETRIC_FOG_DISTANCE + 1.0;
const uint FOG_SHADOW_READY = 0x53465348u;

// 56-byte header followed by one FP32 nearest depth per atlas texel.
layout(std430, set = 3, binding = 8)
#ifndef FOG_SHADOW_WRITE
readonly
#endif
buffer SolarFogShadowAtlas {
    vec4 projectX;
    vec4 projectY;
    vec4 projectZ;
    uvec2 frame;
    float depth[];
} fogShadowAtlas;

int fogShadowIndex(ivec2 pixel) {
    return pixel.y * FOG_SHADOW_WIDTH + pixel.x;
}

ivec2 fogShadowBoundsTexel(ivec2 cell, int cellSize) {
    return cell + ivec2(0, cellSize == FOG_SHADOW_COARSE_CELL ? FOG_SHADOW_FINE_WIDTH : 0);
}

// Test whether the orthographic light column crosses the camera's local
// fog domain. Expand it to cover the entire point-sampled texel.
bool fogShadowColumnInView(vec3 relativeOrigin, vec3 sun) {
    float margin = FOG_SHADOW_TEXEL;
    float radius = VOLUMETRIC_FOG_DISTANCE + margin;
    float axialRangeSquared = radius * radius - dot(relativeOrigin, relativeOrigin);
    if (axialRangeSquared <= 0.0) return false;
    float axialRange = sqrt(axialRangeSquared);

    mat4 rows = transpose(rtViewProjection);
    vec3 clipW = rows[3].xyz;
    mat4x3 planes = mat4x3(rows[0].xyz - clipW, rows[1].xyz - clipW,
        -rows[0].xyz - clipW, -rows[1].xyz - clipW);
    vec4 planeLengths = vec4(length(planes[0]), length(planes[1]),
        length(planes[2]), length(planes[3]));
    vec4 slack = margin * planeLengths - relativeOrigin * planes;
    vec4 rate = sun * planes;
    bvec4 parallel = lessThanEqual(abs(rate), vec4(1e-7));
    if (any(lessThan(mix(vec4(0.0), slack, parallel), vec4(-1e-4)))) return false;
    vec4 ends = slack / mix(rate, vec4(1.0), parallel);
    vec4 enter = mix(vec4(-axialRange), ends, lessThan(rate, vec4(-1e-7)));
    vec4 exitAt = mix(vec4(axialRange), ends, greaterThan(rate, vec4(1e-7)));
    float first = max(-axialRange, max(max(enter.x, enter.y), max(enter.z, enter.w)));
    float last = min(axialRange, min(min(exitAt.x, exitAt.y), min(exitAt.z, exitAt.w)));
    return first <= last;
}

#endif
