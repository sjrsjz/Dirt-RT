#ifndef DIRT_RT_ATMOSPHERE_INTEGRATE_GLSL
#define DIRT_RT_ATMOSPHERE_INTEGRATE_GLSL

#include "/lib/atmosphere/luts.glsl"

vec3 atmosphereLightSource(AtmosphereMedium medium, float height, float lightCosine,
        vec3 phase) {
    // Even the top shell cannot see the light at this zenith angle. Scattering
    // beyond this solar depression is negligible for the two-light model.
    if (lightCosine < -0.2) return vec3(0.0);
    vec3 direct = sampleAtmosphereTransmittance(height, lightCosine);
    vec3 multiple = sampleAtmosphereMultiscatter(height, lightCosine);
    return direct * (medium.rayleigh * phase.x + medium.mie * phase.y + medium.droplets * phase.z)
        + multiple * atmosphereScattering(medium);
}

struct AtmosphereRay {
    float height;
    float viewCosine;
    float sunRadiusProjection;
    float sunViewCosine;
    vec3 sunPhase;
    vec3 moonPhase;
};

AtmosphereRay makeAtmosphereRay(float height, float viewCosine, float sunCosine,
        float sunViewCosine) {
    return AtmosphereRay(height, viewCosine, (ATMOSPHERE_RADIUS + height) * sunCosine,
        sunViewCosine, atmospherePhase(sunViewCosine), atmospherePhase(-sunViewCosine));
}

AtmosphereMedium sampleAtmosphereRayMedium(AtmosphereRay ray, float distanceKm,
        out float height, out float sunCosine) {
    height = clamp(atmosphereRayAltitude(ray.height, ray.viewCosine, distanceKm),
        0.0, ATMOSPHERE_HEIGHT);
    sunCosine = (ray.sunRadiusProjection + distanceKm * ray.sunViewCosine)
        / (ATMOSPHERE_RADIUS + height);
    return atmosphereMedium(height, atmosphereLuts.rain);
}

vec3 atmosphereRaySource(AtmosphereRay ray, AtmosphereMedium medium, float height, float sunCosine) {
    return SKY_SUN_IRRADIANCE * atmosphereLightSource(medium, height, sunCosine, ray.sunPhase)
        + SKY_MOON_IRRADIANCE * atmosphereLightSource(medium, height, -sunCosine, ray.moonPhase);
}

void integrateAtmosphereStep(AtmosphereRay ray, float startKm, float endKm,
        inout AtmosphereAerial integral) {
    float height, sunCosine;
    AtmosphereMedium medium = sampleAtmosphereRayMedium(ray, 0.5 * (startKm + endKm),
        height, sunCosine);
    float stepKm = endKm - startKm;
    vec3 stepDepth = medium.extinction * stepKm;
    vec3 source = atmosphereRaySource(ray, medium, height, sunCosine);
    integral.radiance += exp(-integral.opticalDepth)
        * atmosphereStepWeight(stepDepth, exp(-stepDepth), stepKm) * source;
    integral.opticalDepth += stepDepth;
}

AtmosphereAerial integrateAtmosphereRay(AtmosphereRay ray, float lengthKm, int steps) {
    AtmosphereAerial integral = AtmosphereAerial(vec3(0.0), vec3(0.0));
    float startKm = 0.0;
    for (int i = 1; i <= steps; ++i) {
        float fraction = float(i) / float(steps);
        float endKm = lengthKm * fraction * fraction;
        integrateAtmosphereStep(ray, startKm, endKm, integral);
        startKm = endKm;
    }
    return integral;
}

AtmosphereAerial integrateAtmosphereSegment(float worldY, vec3 direction, float distanceKm) {
    vec3 sun = atmosphereLuts.sunDirection;
    AtmosphereRay ray = makeAtmosphereRay(atmosphereAltitude(worldY), direction.y,
        sun.y, clamp(dot(direction, sun), -1.0, 1.0));
    return integrateAtmosphereRay(ray, distanceKm, 2);
}

AtmosphereAerial sampleClearAirPath(float worldY, vec3 direction, float distanceBlocks) {
    float distanceKm = clamp(distanceBlocks, 0.0, RT_MAX_TRACE_DISTANCE) * ATMOSPHERE_KM_PER_BLOCK;
    float limit = atmosphereLuts.aerialDistance;
    // The volume follows Iris's view distance. RT can occasionally hit farther
    // geometry, for example on a long diagonal or with a vertical view.
    AtmosphereAerial aerial = sampleAtmosphereAerial(direction, distanceKm);
    if (distanceKm > limit) {
        AtmosphereAerial tail = integrateAtmosphereSegment(
            worldY + direction.y * (limit / ATMOSPHERE_KM_PER_BLOCK), direction, distanceKm - limit);
        aerial.radiance += exp(-aerial.opticalDepth) * tail.radiance;
        aerial.opticalDepth += tail.opticalDepth;
    }
    return aerial;
}

AtmosphereAerial sampleCameraAtmosphere(float worldY, vec3 direction, float distanceBlocks) {
    AtmosphereAerial aerial = sampleClearAirPath(worldY, direction, distanceBlocks);
    aerial.radiance *= atmosphereLuts.skyVisibility;
    return aerial;
}

// Off-camera light transport uses extinction for its actual ray segment.
// The aerial volume describes inscatter along viewer and refracted viewer rays.
vec3 atmosphereSegmentTransmittance(float worldY, float zenithCosine, float distanceBlocks) {
    float distanceKm = max(distanceBlocks, 0.0) * ATMOSPHERE_KM_PER_BLOCK;
    float height = atmosphereRayAltitude(atmosphereAltitude(worldY), zenithCosine, 0.5 * distanceKm);
    return exp(-atmosphereMedium(height, atmosphereLuts.rain).extinction * distanceKm);
}

#endif
