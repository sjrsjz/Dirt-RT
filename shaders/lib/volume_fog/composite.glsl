#ifndef DIRT_RT_VOLUME_FOG_COMPOSITE_GLSL
#define DIRT_RT_VOLUME_FOG_COMPOSITE_GLSL

#include "/lib/buffers/frame_data.glsl"
#include "/lib/atmosphere/integrate.glsl"
#include "/lib/volume_fog/integrate.glsl"
#include "/lib/common/blue_noise.glsl"

uniform sampler2D solarFogHalfSampler;

bool fogFrameReady() {
    return world_type_global == WORLD_OVERWORLD && eye_medium_global == 0u
        && all(equal(solarFogFrame, uvec2(uint(frame_id), SOLAR_FOG_READY)));
}

vec3 sampleFogSun(uvec2 pixel, vec3 direction, float distance) {
    if (!fogSunAvailable()) return vec3(0.0);

    // The compute pass follows the bottom-right full-resolution ray in each
    // 2x2 tile. Clamp the footprint to cover odd render-target dimensions.
    vec2 position = (vec2(pixel) - 1.0) * 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 f = fract(position);
    ivec2 last = textureSize(solarFogHalfSampler, 0) - 1;
    vec4 a = texelFetch(solarFogHalfSampler, clamp(base, ivec2(0), last), 0);
    vec4 b = texelFetch(solarFogHalfSampler, clamp(base + ivec2(1, 0), ivec2(0), last), 0);
    vec4 c = texelFetch(solarFogHalfSampler, clamp(base + ivec2(0, 1), ivec2(0), last), 0);
    vec4 d = texelFetch(solarFogHalfSampler, clamp(base + ivec2(1, 1), ivec2(0), last), 0);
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

    return integrateFogSunEdge(direction, distance, screenBlueNoise(pixel, 1u).r);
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

#endif
