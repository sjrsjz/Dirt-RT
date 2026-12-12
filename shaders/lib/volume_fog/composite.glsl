#ifndef DIRT_RT_VOLUME_FOG_COMPOSITE_GLSL
#define DIRT_RT_VOLUME_FOG_COMPOSITE_GLSL

#include "/lib/buffers/frame_data.glsl"
#include "/lib/atmosphere/integrate.glsl"
#include "/lib/volume_fog/integrate.glsl"
#include "/lib/common/blue_noise.glsl"

uniform usampler2D solarFogHalfSampler;
uniform usampler2D solarFogHalfBSampler;

bool fogFrameReady() {
    return world_type_global == WORLD_OVERWORLD && eye_medium_global == 0u
        && all(equal(solarFogFrame, uvec2(uint(frame_id), SOLAR_FOG_READY)));
}

vec4 fetchCurrentFogHalf(bool readA, ivec2 coord) {
    uvec4 encoded = readA ? texelFetch(solarFogHalfSampler, coord, 0)
                          : texelFetch(solarFogHalfBSampler, coord, 0);
    vec3 incident;
    float surfaceDistance, shaftToSurfaceUnused;
    unpackSolarFogHalf(encoded, incident, surfaceDistance, shaftToSurfaceUnused);
    return vec4(incident, surfaceDistance);
}

vec3 sampleFogSun(uvec2 pixel, vec3 direction, float distance) {
    if (!fogSunAvailable()) return vec3(0.0);

    bool readA = (uint(frame_id) & 1u) == 0u;
    // The compute pass follows the bottom-right full-resolution ray in each
    // 2x2 tile. Clamp the footprint to cover odd render-target dimensions.
    vec2 position = (vec2(pixel) - 1.0) * 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 f = fract(position);
    ivec2 last = textureSize(solarFogHalfSampler, 0) - 1;
    vec4 a = fetchCurrentFogHalf(readA, clamp(base, ivec2(0), last));
    vec4 b = fetchCurrentFogHalf(readA, clamp(base + ivec2(1, 0), ivec2(0), last));
    vec4 c = fetchCurrentFogHalf(readA, clamp(base + ivec2(0, 1), ivec2(0), last));
    vec4 d = fetchCurrentFogHalf(readA, clamp(base + ivec2(1, 1), ivec2(0), last));
    vec4 spatial = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y),
        (1.0 - f.x) * f.y, f.x * f.y);

    // After clipping to the fog range, a distant surface and sky have the
    // same integration endpoint. Nearer surfaces reject long background rays.
    vec4 error = abs(vec4(a.a, b.a, c.a, d.a) - distance);
    float tolerance = max(0.5, 0.06 * distance);
    vec4 depthWeight = max(1.0 - error / tolerance, vec4(0.0));
    vec4 weights = spatial * depthWeight * depthWeight;
    float total = dot(weights, vec4(1.0));
    if (total > 1e-4) return (a.rgb * weights.x + b.rgb * weights.y
        + c.rgb * weights.z + d.rgb * weights.w) / total;

    float edgePhase = fract(screenBlueNoise(pixel, 1u).r
        + float(uint(frame_id) & 255u) * 0.61803398875);
    return integrateFogSunEdge(direction, distance, edgePhase);
}

vec3 applySolarFog(vec3 clearRadiance, AtmosphereAerial nearAir,
        uvec2 pixel, vec3 direction, float distance) {
    float depth = fogSegmentOpticalDepth(camPos.y, direction.y, distance, atmosphereLuts.rain);
    if (depth <= 1e-6) return clearRadiance;
    float opacity = fogOpacity(depth);
    float transmittance = 1.0 - opacity;

    vec3 sunlight = sampleFogSun(pixel, direction, distance)
        * (SKY_SUN_IRRADIANCE * FOG_SINGLE_SCATTER_ALBEDO
            * fogPhase(dot(direction, atmosphereLuts.sunDirection)) * opacity);
    // Reweight the clear-air prefix by the mean fog transmittance through the
    // near segment. The surface, sky and any far air see the full fog depth.
    float meanTransmittance = opacity / depth;
    vec3 airCorrection = (meanTransmittance - transmittance) * nearAir.radiance;
    return transmittance * clearRadiance + airCorrection
        + exp(-0.5 * nearAir.opticalDepth) * sunlight;
}

vec3 compositeFogSurface(vec3 radiance, uvec2 pixel, vec3 direction, float distance) {
    float length = fogViewLength(distance);
    AtmosphereAerial allAir = sampleCameraAtmosphere(camPos.y, direction, distance);
    AtmosphereAerial nearAir = distance > length
        ? sampleCameraAtmosphere(camPos.y, direction, length) : allAir;
    vec3 clear = exp(-allAir.opticalDepth) * radiance + allAir.radiance;
    return applySolarFog(clear, nearAir, pixel, direction, length);
}

vec3 compositeFogSky(vec3 radiance, uvec2 pixel, vec3 direction) {
    AtmosphereAerial nearAir = sampleClearAirPath(camPos.y, direction, VOLUMETRIC_FOG_DISTANCE);
    return applySolarFog(radiance, nearAir, pixel, direction, VOLUMETRIC_FOG_DISTANCE);
}

vec3 evaluateFogSunlightOnly(uvec2 pixel, vec3 direction, float primaryDistance) {
    float length = fogViewLength(primaryDistance);
    float depth = fogSegmentOpticalDepth(camPos.y, direction.y, length, atmosphereLuts.rain);
    if (depth <= 1e-6) return vec3(0.0);
    float opacity = fogOpacity(depth);
    AtmosphereAerial nearAir = primaryDistance < 0.0
        ? sampleClearAirPath(camPos.y, direction, VOLUMETRIC_FOG_DISTANCE)
        : sampleCameraAtmosphere(camPos.y, direction, length);
    vec3 sunlight = sampleFogSun(pixel, direction, length)
        * (SKY_SUN_IRRADIANCE * FOG_SINGLE_SCATTER_ALBEDO
            * fogPhase(dot(direction, atmosphereLuts.sunDirection)) * opacity);
    return exp(-0.5 * nearAir.opticalDepth) * sunlight;
}

float evaluateFogShaftDepth(vec3 direction, float primaryDistance, out bool hasShaft) {
    hasShaft = false;
    float length = fogViewLength(primaryDistance);
    FogSunRay ray;
    if (!prepareFogSunRay(direction, length, ray)) return length;
    vec2 litSpan;
    float reprojDepth;
    if (!fogFindShaftSpan(ray, length, litSpan, reprojDepth)) return length;
    hasShaft = true;
    return reprojDepth;
}

#endif
