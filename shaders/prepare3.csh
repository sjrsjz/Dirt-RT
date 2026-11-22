#version 430 core

#include "/lib/constants.glsl"

layout(local_size_x = 8, local_size_y = 4) in;
const ivec3 workGroups = ivec3(4, 8, 1);

#ifdef ATMOSPHERE_LUT
#define ATMOSPHERE_LUT_BUILD
#include "/lib/atmosphere/luts.glsl"

// Hillaire's isotropic approximation for the base medium, attenuated by all media.
void integrateMultiscatterDirection(float height, vec3 direction, vec3 sun,
        out vec3 luminance, out vec3 transfer) {
    float viewCosine = direction.y;
    float sunViewCosine = dot(direction, sun);
    bool hitsGround = viewCosine < atmosphereHorizon(height);
    float distanceKm = hitsGround ? atmosphereGroundDistance(height, viewCosine)
        : atmosphereTopDistance(height, viewCosine);
    float sunProjection = (ATMOSPHERE_RADIUS + height) * sun.y;
    vec3 transmittance = vec3(1.0);
    luminance = vec3(0.0);
    transfer = vec3(0.0);

    const int steps = 20;
    float startKm = 0.0;
    for (int i = 1; i <= steps; ++i) {
        float fraction = float(i) / float(steps);
        float endKm = distanceKm * fraction * fraction;
        float midpoint = 0.5 * (startKm + endKm);
        float heightAtSample = clamp(atmosphereRayAltitude(height, viewCosine, midpoint), 0.0, ATMOSPHERE_HEIGHT);
        float sunCosine = (sunProjection + midpoint * sunViewCosine) / (ATMOSPHERE_RADIUS + heightAtSample);
        AtmosphereMedium medium = atmosphereMedium(heightAtSample, atmosphereLuts.rain);
        vec3 stepDepth = medium.extinction * (endKm - startKm);
        vec3 stepTransmittance = exp(-stepDepth);
        vec3 scatter = transmittance * (medium.rayleigh + medium.mie)
            * atmosphereStepWeight(stepDepth, stepTransmittance, endKm - startKm);
        luminance += scatter * sampleAtmosphereTransmittance(heightAtSample, sunCosine)
            * ATMOSPHERE_ISOTROPIC_PHASE;
        transfer += scatter;
        transmittance *= stepTransmittance;
        startKm = endKm;
    }
    if (hitsGround) {
        float sunAtGround = (sunProjection + distanceKm * sunViewCosine) / ATMOSPHERE_RADIUS;
        luminance += transmittance * sampleAtmosphereTransmittance(0.0, sunAtGround)
            * (ATMOSPHERE_GROUND_ALBEDO / PI) * max(sunAtGround, 0.0);
    }
}

// Conservative two-stream fluxes for the broad wet layer. Direct-beam loss
// feeds the upward and downward streams, and wet transport couples them.
// The upper boundary has no incoming diffuse flux and the bottom is black.
vec3 wetDiffuseRadiance(float height, float sunCosine) {
    float rain = atmosphereLuts.rain;
    if (rain <= 0.0 || sunCosine <= 0.0) return vec3(0.0);

    float strength = atmosphereWetStrength(rain);
    float total = strength * atmosphereWetColumn(0.0);
    float above = clamp(strength * atmosphereWetColumn(height), 0.0, total);
    float inverseSunCosine = 1.0 / max(sunCosine, 1e-4);
    float removed = 1.0 - exp(-above * inverseSunCosine);
    float removedTotal = 1.0 - exp(-total * inverseSunCosine);
    // First angular moment of the forward lobe and the Eddington stream angle.
    float backscatter = 0.5 * (1.0 - ATMOSPHERE_WET_G * sunCosine);
    const float exchange = 0.8660254 * (1.0 - ATMOSPHERE_WET_G);
    float reflected = (exchange * total + (backscatter - exchange * sunCosine) * removedTotal)
        / (1.0 + exchange * total);
    float down = (1.0 - backscatter + exchange * sunCosine) * removed
        - exchange * above * (1.0 - reflected);
    float up = down + reflected - removed;

    float entryHeight = max(height, 3.0 * ATMOSPHERE_WET_FALLOFF);
    vec3 incident = sampleAtmosphereTransmission(entryHeight, sunCosine).rgb;
    return incident * (max(down + up, 0.0) * sunCosine * (0.5 / PI));
}
#endif

void main() {
#ifdef ATMOSPHERE_LUT
    if (atmosphereLuts.rebuildMedium == 0u) return;
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    vec2 uv = vec2(texel) / vec2(ATMOSPHERE_MULTISCATTER_SIZE - 1);
    float height = ATMOSPHERE_HEIGHT * uv.y * uv.y;
    float sunCosine = 2.0 * uv.x - 1.0;
    vec3 sun = vec3(sqrt(max(0.0, 1.0 - sunCosine * sunCosine)), sunCosine, 0.0);

    const int directionCount = 64;
    const float goldenAngle = 2.39996323;
    vec3 baseRadiance = vec3(0.0);
    vec3 feedback = vec3(0.0);
    for (int i = 0; i < directionCount; ++i) {
        float y = 1.0 - 2.0 * (float(i) + 0.5) / float(directionCount);
        float azimuth = goldenAngle * float(i);
        float r = sqrt(1.0 - y * y);
        vec3 direction = vec3(r * cos(azimuth), y, r * sin(azimuth));
        vec3 radiance, transfer;
        integrateMultiscatterDirection(height, direction, sun, radiance, transfer);
        baseRadiance += radiance;
        feedback += transfer;
    }
    vec3 multiple = (baseRadiance / float(directionCount))
        / max(1.0 - feedback / float(directionCount), vec3(0.01))
        + wetDiffuseRadiance(height, sunCosine);
    atmosphereLuts.multiscatter[atmosphereIndex(texel, ATMOSPHERE_MULTISCATTER_SIZE)]
        = packAtmosphereRgb(multiple);
#endif
}
