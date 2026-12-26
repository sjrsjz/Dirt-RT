#version 430 core

layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(32, 32, 1);

#include "/lib/constants.glsl"
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/volume_fog/shadow.glsl"

layout(rg32f) uniform writeonly image2D solarFogShadowBounds;
shared vec2 pairBounds[64];
shared vec2 fineBounds[16];

vec2 mergeFogShadowBounds(vec2 a, vec2 b) {
    return vec2(min(a.x, b.x), max(a.y, b.y));
}
#endif

void main() {
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    ivec2 group = ivec2(gl_WorkGroupID.xy);
    uint lane = gl_LocalInvocationIndex;
    uvec2 current = uvec2(uint(frame_id), FOG_SHADOW_READY);
    bool ready = all(equal(fogShadowAtlas.frame, current))
        && all(equal(imageSize(solarFogShadowBounds), FOG_SHADOW_BOUNDS_SIZE));
    if (lane == 0u && all(equal(group, ivec2(0)))) {
        // A frame without an atlas writes no half-res history, even if the
        // atmosphere is ready to composite extinction.
        bool prevSun = all(equal(solarShadowImageFrame, uvec2(uint(frame_id - 1), FOG_SHADOW_READY)));
        solarFogPrevFrame = prevSun ? solarFogFrame : uvec2(0u);
        solarShadowImageFrame = ready ? current : uvec2(uint(frame_id), 0u);
        if (ready) {
            solarFogWarpCenter = fogShadowAtlas.warpCenter;
            solarFogWarpFrame = current;
        }
    }
    if (!ready || any(greaterThanEqual(group, ivec2(FOG_SHADOW_COARSE_WIDTH)))) return;

    // Each workgroup reduces one 16-by-16 tile. Each lane first reads a 2-by-2 quad.
    ivec2 pixel = group * FOG_SHADOW_COARSE_CELL + ivec2(gl_LocalInvocationID.xy) * 2;
    int index = fogShadowIndex(pixel);
    vec2 a = vec2(fogShadowAtlas.depth[index], fogShadowAtlas.depth[index + 1]);
    vec2 b = vec2(fogShadowAtlas.depth[index + FOG_SHADOW_WIDTH],
        fogShadowAtlas.depth[index + FOG_SHADOW_WIDTH + 1]);
    vec2 low = min(a, b);
    vec2 high = max(a, b);
    pairBounds[lane] = vec2(min(low.x, low.y), max(high.x, high.y));
    barrier();

    if (lane < 16u) {
        ivec2 localCell = ivec2(lane & 3u, lane >> 2u);
        int first = localCell.y * 16 + localCell.x * 2;
        vec2 bounds = mergeFogShadowBounds(
            mergeFogShadowBounds(pairBounds[first], pairBounds[first + 1]),
            mergeFogShadowBounds(pairBounds[first + 8], pairBounds[first + 9]));
        fineBounds[lane] = bounds;
        ivec2 cell = group * (FOG_SHADOW_COARSE_CELL / FOG_SHADOW_FINE_CELL) + localCell;
        imageStore(solarFogShadowBounds, fogShadowBoundsTexel(cell, FOG_SHADOW_FINE_CELL),
            vec4(bounds, 0.0, 0.0));
    }
    barrier();

    if (lane == 0u) {
        vec2 bounds = fineBounds[0];
        for (int i = 1; i < 16; ++i)
            bounds = mergeFogShadowBounds(bounds, fineBounds[i]);
        imageStore(solarFogShadowBounds, fogShadowBoundsTexel(group, FOG_SHADOW_COARSE_CELL),
            vec4(bounds, 0.0, 0.0));
    }
#endif
}
