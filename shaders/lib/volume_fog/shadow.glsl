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
// Analytical 1D RTWSM focus scale and world-space hysteresis snapping (blocks).
const float FOG_SHADOW_WARP_SCALE = 6.0;
const float FOG_SHADOW_SNAP_STEP = 2.0;
const float FOG_SHADOW_SNAP_HYSTERESIS = 3.0;
const float FOG_SHADOW_NEAR = 384.0;
// Leave one block between the last fog sample and the sunward ray origins.
const float FOG_SUNWARD_LIMIT = FOG_SHADOW_NEAR - 1.0;
const float FOG_SHADOW_TRACE_LENGTH = FOG_SHADOW_NEAR + VOLUMETRIC_FOG_DISTANCE + 1.0;
const uint FOG_SHADOW_READY = 0x53465348u;

// 96-byte header followed by one FP32 nearest depth per atlas texel.
// projectX / projectY store (unit axis, -centerOffset); warpX / warpY store
// rotation-invariant asinh/sinh RTWSM parameters (scale, fa, span, 1/span).
layout(std430, set = 3, binding = 8)
#ifndef FOG_SHADOW_WRITE
readonly
#endif
buffer SolarFogShadowAtlas {
    vec4 projectX;
    vec4 projectY;
    vec4 projectZ;
    vec4 warpX;
    vec4 warpY;
    vec2 warpCenter;
    uvec2 frame;
    float depth[];
} fogShadowAtlas;

int fogShadowIndex(ivec2 pixel) {
    return pixel.y * FOG_SHADOW_WIDTH + pixel.x;
}

ivec2 fogShadowBoundsTexel(ivec2 cell, int cellSize) {
    return cell + ivec2(0, cellSize == FOG_SHADOW_COARSE_CELL ? FOG_SHADOW_FINE_WIDTH : 0);
}

vec4 fogMakeWarpAxis(float minVal, float maxVal, float scale) {
    float fa = asinh(minVal / scale);
    float fb = asinh(maxVal / scale);
    float span = max(fb - fa, 1e-4);
    return vec4(scale, fa, span, 1.0 / span);
}

// Forward separable 1D RTWSM warp: sun-plane blocks relative to warpCenter -> [0, 1]^2 UV.
vec2 fogWarpCoord(vec2 linearXY, vec4 wx, vec4 wy) {
    return vec2(
        (asinh(linearXY.x / wx.x) - wx.y) * wx.w,
        (asinh(linearXY.y / wy.x) - wy.y) * wy.w
    );
}

// Exact analytical inverse RTWSM warp: [0, 1]^2 UV -> sun-plane blocks relative to warpCenter.
vec2 fogUnwarpCoord(vec2 uv, vec4 wx, vec4 wy) {
    return vec2(
        wx.x * sinh(wx.y + uv.x * wx.z),
        wy.x * sinh(wy.y + uv.y * wy.z)
    );
}

// Keep the RTWSM warp frozen in world space across camera rotation, TAA jitter,
// and local movement within a 2*FOG_SHADOW_SNAP_HYSTERESIS window.
void fogComputeStableShadowWarp(vec2 solarCamera, out vec2 warpCenter,
        out vec4 warpX, out vec4 warpY) {
    bool prevValid = all(equal(solarFogWarpFrame, uvec2(uint(frame_id - 1), FOG_SHADOW_READY)));
    vec2 prevCenter = solarFogWarpCenter;
    vec2 snapped = round(solarCamera / FOG_SHADOW_SNAP_STEP) * FOG_SHADOW_SNAP_STEP;

    if (!prevValid || any(greaterThan(abs(solarCamera - prevCenter), vec2(16.0)))) {
        warpCenter = snapped;
    } else {
        warpCenter = prevCenter;
        vec2 delta = solarCamera - prevCenter;
        if (abs(delta.x) > FOG_SHADOW_SNAP_HYSTERESIS) warpCenter.x = snapped.x;
        if (abs(delta.y) > FOG_SHADOW_SNAP_HYSTERESIS) warpCenter.y = snapped.y;
    }

    // Fixed symmetric rotation-invariant domain around warpCenter so turning the
    // camera or TAA sub-pixel jitter never shifts any shadow texel in world space.
    float bound = VOLUMETRIC_FOG_DISTANCE + FOG_SHADOW_SNAP_HYSTERESIS + 1.0;
    vec4 axisWarp = fogMakeWarpAxis(-bound, bound, FOG_SHADOW_WARP_SCALE);
    warpX = axisWarp;
    warpY = axisWarp;
}

// Behind the camera's sun plane the fog ends on the original hemisphere.
// Towards the sun the same columns cover a cylinder up to the view limit.
// Expand both radii by the warped texel footprint for conservative culling.
bool fogShadowColumnInView(vec3 relativeOrigin, vec3 sun, float margin) {
    float radius = VOLUMETRIC_FOG_DISTANCE + margin;
    float radialSquared = dot(relativeOrigin, relativeOrigin);
    if (radialSquared >= radius * radius) return false;
    float axialMin = -sqrt(max(radius * radius - radialSquared, 0.0));
    float outerRadius = FOG_SUNWARD_LIMIT + margin;
    float axialMax = sqrt(max(outerRadius * outerRadius - radialSquared, 0.0));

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
    vec4 enter = mix(vec4(axialMin), ends, lessThan(rate, vec4(-1e-7)));
    vec4 exitAt = mix(vec4(axialMax), ends, greaterThan(rate, vec4(1e-7)));
    float first = max(axialMin, max(max(enter.x, enter.y), max(enter.z, enter.w)));
    float last = min(axialMax, min(min(exitAt.x, exitAt.y), min(exitAt.z, exitAt.w)));
    return first <= last;
}

#endif
