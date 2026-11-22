#version 430 core

layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(64, 64, 1);

#include "/lib/constants.glsl"
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/volume_fog/shadow.glsl"

layout(r32f) uniform writeonly image2D solarFogShadow;
#endif

void main() {
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    uvec2 current = uvec2(uint(frame_id), FOG_SHADOW_READY);
    bool ready = all(equal(fogShadowAtlas.frame, current))
        && all(equal(imageSize(solarFogShadow), ivec2(FOG_SHADOW_WIDTH)));
    if (all(equal(pixel, ivec2(0))))
        solarShadowImageFrame = ready ? current : uvec2(uint(frame_id), 0u);
    if (!ready || any(greaterThanEqual(pixel, ivec2(FOG_SHADOW_WIDTH)))) return;

    imageStore(solarFogShadow, pixel, vec4(fogShadowAtlas.depth[fogShadowIndex(pixel)]));
#endif
}
