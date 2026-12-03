#version 430 core

layout(local_size_x = 8, local_size_y = 8) in;
// Iris applies this scale before dividing by the compute workgroup size.
const vec2 workGroupsRender = vec2(0.5, 0.5);

#include "/lib/constants.glsl"
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/buffers/gbuffer.glsl"
#include "/lib/volume_fog/integrate.glsl"
#include "/lib/common/blue_noise.glsl"

layout(rgba16f) uniform writeonly image2D solarFogHalf;
uniform vec2 resolution;
#endif

void main() {
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    ivec2 halfPixel = ivec2(gl_GlobalInvocationID.xy);
    bool ready = world_type_global == WORLD_OVERWORLD && eye_medium_global == 0u
        && atmosphereLuts.ready == ATMOSPHERE_READY
        && all(equal(resolution_global, uvec2(resolution)));
    if (all(equal(halfPixel, ivec2(0))))
        solarFogFrame = uvec2(uint(frame_id), ready ? SOLAR_FOG_READY : 0u);
    if (!ready || !fogSunAvailable() || any(greaterThanEqual(halfPixel, imageSize(solarFogHalf)))) return;

    uvec2 pixel = min(uvec2(halfPixel) * 2u + 1u, resolution_global - 1u);
    float distance = fogViewLength(readPrimaryDistance(pixel));
    vec3 direction = reconstructPrimaryRay(pixel);
    vec3 incident = integrateFogSun(direction, distance,
        screenBlueNoise(uvec2(halfPixel), 0u).r);
    imageStore(solarFogHalf, halfPixel, vec4(incident, distance));
#endif
}
