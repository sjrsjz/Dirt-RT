#version 430 core

#include "/lib/constants.glsl"

layout(local_size_x = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

#ifdef ATMOSPHERE_LUT
#define ATMOSPHERE_LUT_BUILD
#include "/lib/atmosphere/luts.glsl"
#include "/lib/atmosphere/sun.glsl"

uniform vec3 sunPosition;
uniform mat4 gbufferModelViewInverse;
uniform vec3 cameraPosition;
uniform float rainStrength;
uniform float far;
uniform ivec2 eyeBrightnessSmooth;
#endif

void main() {
#ifdef ATMOSPHERE_LUT
    vec3 sun = worldSunDirection(sunPosition, gbufferModelViewInverse);
    if (any(isnan(sun)) || dot(sun, sun) < 0.5) sun = vec3(0.0, 1.0, 0.0);
    float height = atmosphereAltitude(cameraPosition.y);
    float rain = clamp(rainStrength, 0.0, 1.0);
    float distanceKm = clamp(far * 1.5, 128.0, RT_MAX_TRACE_DISTANCE) * ATMOSPHERE_KM_PER_BLOCK;

    bool rebuildMedium = atmosphereLuts.ready != ATMOSPHERE_READY || rain != atmosphereLuts.rain;
    // With sun-relative azimuth only the elevation and observer height change the integral.
    bool rebuildSky = rebuildMedium || height != atmosphereLuts.skyHeight
        || abs(sun.y - atmosphereLuts.bakedSunCosine) > 1e-6;
    bool rebuildAerial = rebuildSky || distanceKm != atmosphereLuts.aerialDistance;

    atmosphereLuts.sunDirection = sun;
    atmosphereLuts.skyHeight = height;
    atmosphereLuts.rain = rain;
    atmosphereLuts.aerialDistance = distanceKm;
    // Approximate local visibility for inscatter in enclosed spaces and caves.
    atmosphereLuts.skyVisibility = smoothstep(0.25, 1.0, float(eyeBrightnessSmooth.y) / 240.0);
    if (rebuildSky) atmosphereLuts.bakedSunCosine = sun.y;
    atmosphereLuts.rebuildMedium = uint(rebuildMedium);
    atmosphereLuts.rebuildSky = uint(rebuildSky);
    atmosphereLuts.rebuildAerial = uint(rebuildAerial);
#endif
}
