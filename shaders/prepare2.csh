#version 430 core

#include "/lib/constants.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(32, 8, 1);

#ifdef ATMOSPHERE_LUT
#define ATMOSPHERE_LUT_BUILD
#include "/lib/atmosphere/luts.glsl"

float integrateWetLeg(float height, float viewCosine, float closest, float signedLength) {
    if (signedLength == 0.0) return 0.0;
    const int steps = 24;
    float start = 0.0;
    float integral = 0.0;
    // Each leg starts at the lowest point of the ray. The quadratic spacing
    // resolves the dense low layer on long paths and grazing rays.
    for (int i = 1; i <= steps; ++i) {
        float f = float(i) / float(steps);
        float end = f * f;
        float sampleKm = closest + signedLength * (0.5 * (start + end));
        float sampleHeight = atmosphereRayAltitude(height, viewCosine, sampleKm);
        integral += (end - start) * atmosphereWetProfile(sampleHeight);
        start = end;
    }
    return abs(signedLength) * integral;
}
#endif

void main() {
#ifdef ATMOSPHERE_LUT
    if (atmosphereLuts.rebuildMedium == 0u) return;
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    vec2 uv = vec2(texel) / vec2(ATMOSPHERE_TRANSMITTANCE_SIZE - 1);
    float topRho = atmosphereTopRho();
    float rho = uv.y * topRho;
    float height = rho * rho / (sqrt(ATMOSPHERE_RADIUS * ATMOSPHERE_RADIUS + rho * rho) + ATMOSPHERE_RADIUS);
    float distanceKm = mix(ATMOSPHERE_HEIGHT - height, rho + topRho, uv.x);
    float shell = (ATMOSPHERE_HEIGHT - height) * (2.0 * ATMOSPHERE_RADIUS + ATMOSPHERE_HEIGHT + height);
    float viewCosine = distanceKm > 0.0 ? clamp((shell - distanceKm * distanceKm)
        / (2.0 * (ATMOSPHERE_RADIUS + height) * distanceKm), -1.0, 1.0) : 1.0;

    const int steps = 48;
    float stepKm = distanceKm / float(steps);
    vec3 opticalDepth = vec3(0.0);
    for (int i = 0; i < steps; ++i) {
        float sampleHeight = atmosphereRayAltitude(height, viewCosine, (float(i) + 0.5) * stepKm);
        opticalDepth += atmosphereBaseMedium(sampleHeight, atmosphereLuts.rain).extinction * stepKm;
    }
    float wetDepth = 0.0;
    if (atmosphereLuts.rain > 0.0) {
        float closest = clamp(-(ATMOSPHERE_RADIUS + height) * viewCosine, 0.0, distanceKm);
        wetDepth = atmosphereWetStrength(atmosphereLuts.rain)
            * (integrateWetLeg(height, viewCosine, closest, -closest)
                + integrateWetLeg(height, viewCosine, closest, distanceKm - closest));
    }
    vec3 transmittance = exp(-opticalDepth);
    atmosphereLuts.transmittance[atmosphereIndex(texel, ATMOSPHERE_TRANSMITTANCE_SIZE)]
        = uvec2(packHalf2x16(transmittance.rg), packHalf2x16(vec2(transmittance.b, wetDepth)));
#endif
}
