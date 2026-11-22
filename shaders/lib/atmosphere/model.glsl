#ifndef DIRT_RT_ATMOSPHERE_MODEL_GLSL
#define DIRT_RT_ATMOSPHERE_MODEL_GLSL

#include "/lib/constants.glsl"

// Hillaire (EGSR 2020), https://sebh.github.io/publications/egsr2020.pdf
// Geometry and coefficients use km. The virtual planet's surface is below
// the buildable Overworld, including terrain below sea level.
const float ATMOSPHERE_RADIUS = 6360.0;
const float ATMOSPHERE_HEIGHT = 100.0;
const float ATMOSPHERE_GROUND_Y = -128.0;
const float ATMOSPHERE_KM_PER_BLOCK = 0.001;
const float ATMOSPHERE_GROUND_ALBEDO = 0.12;
const float ATMOSPHERE_ISOTROPIC_PHASE = 0.25 / PI;
const float ATMOSPHERE_WET_ALBEDO = 0.999;
const float ATMOSPHERE_WET_G = 0.82;
const float ATMOSPHERE_WET_EXTINCTION = 13.8; // km^-1 coefficient for roughly 12 zenith optical depths
const float ATMOSPHERE_WET_RISE = 0.6;
const float ATMOSPHERE_WET_FALLOFF = 1.6;

float atmosphereWetStrength(float rain) {
    return ATMOSPHERE_WET_EXTINCTION * smoothstep(0.0, 1.0, rain);
}

float atmosphereWetProfile(float height) {
    // Broad droplet layer whose density rises above the surface and then decays.
    height = max(height, 0.0);
    float rise = 1.0 - exp(-height / ATMOSPHERE_WET_RISE);
    return exp(-height / ATMOSPHERE_WET_FALLOFF) * rise * rise * rise;
}

float atmosphereWetColumn(float height) {
    // Vertical integral of the profile from height to the top of the layer.
    const vec4 rates = 1.0 / ATMOSPHERE_WET_FALLOFF + vec4(0.0, 1.0, 2.0, 3.0) / ATMOSPHERE_WET_RISE;
    return dot(vec4(1.0, -3.0, 3.0, -1.0), exp(-height * rates) / rates);
}

float atmosphereAltitude(float worldY) {
    return clamp((worldY - ATMOSPHERE_GROUND_Y) * ATMOSPHERE_KM_PER_BLOCK,
        0.0, ATMOSPHERE_HEIGHT);
}

float atmosphereHorizon(float height) {
    float radius = ATMOSPHERE_RADIUS + height;
    return -sqrt(height * (2.0 * ATMOSPHERE_RADIUS + height)) / radius;
}

float atmosphereTopDistance(float height, float zenithCosine) {
    float b = (ATMOSPHERE_RADIUS + height) * zenithCosine;
    float shell = (ATMOSPHERE_HEIGHT - height)
        * (2.0 * ATMOSPHERE_RADIUS + ATMOSPHERE_HEIGHT + height);
    float root = sqrt(max(b * b + shell, 0.0));
    // Use the conjugate for short, outward paths to preserve precision.
    return b > 0.0 ? shell / (root + b) : root - b;
}

float atmosphereGroundDistance(float height, float zenithCosine) {
    float b = (ATMOSPHERE_RADIUS + height) * zenithCosine;
    float shell = height * (2.0 * ATMOSPHERE_RADIUS + height);
    return shell / max(sqrt(max(b * b - shell, 0.0)) - b, 1e-6);
}

float atmosphereRayAltitude(float height, float zenithCosine, float distanceKm) {
    float radius = ATMOSPHERE_RADIUS + height;
    float delta = distanceKm * (distanceKm + 2.0 * radius * zenithCosine);
    // The radial difference remains accurate even on sub-block segments.
    return height + delta / (sqrt(radius * radius + delta) + radius);
}

struct AtmosphereMedium {
    vec3 rayleigh;
    float mie;
    float droplets;
    vec3 extinction;
};

AtmosphereMedium atmosphereBaseMedium(float height, float rain) {
    height = max(height, 0.0);
    vec3 rayleigh = vec3(0.005802, 0.013558, 0.0331) * exp(-height / 8.0);
    float mie = 0.003996 * mix(1.0, 8.0, rain) * exp(-height / 1.2);
    vec3 ozone = vec3(0.000650, 0.001881, 0.000085)
        * max(0.0, 1.0 - abs(height - 25.0) / 15.0);
    return AtmosphereMedium(rayleigh, mie, 0.0, rayleigh + mie * (1.0 / 0.9) + ozone);
}

AtmosphereMedium atmosphereMedium(float height, float rain) {
    AtmosphereMedium medium = atmosphereBaseMedium(height, rain);
    if (rain > 0.0) {
        float wet = atmosphereWetStrength(rain) * atmosphereWetProfile(height);
        medium.droplets = wet * ATMOSPHERE_WET_ALBEDO;
        medium.extinction += wet;
    }
    return medium;
}

vec3 atmosphereScattering(AtmosphereMedium medium) {
    return medium.rayleigh + medium.mie + medium.droplets;
}

float atmosphereHenyeyGreenstein(float cosine, float g) {
    float inverseRoot = inversesqrt(1.0 + g * g - 2.0 * g * cosine);
    return ATMOSPHERE_ISOTROPIC_PHASE * (1.0 - g * g) * inverseRoot * inverseRoot * inverseRoot;
}

vec3 atmospherePhase(float cosine) {
    return vec3((3.0 / (16.0 * PI)) * (1.0 + cosine * cosine),
        atmosphereHenyeyGreenstein(cosine, 0.8), atmosphereHenyeyGreenstein(cosine, ATMOSPHERE_WET_G));
}

// (1 - exp(-tau)) / tau tends to one in thin air.
vec3 atmosphereStepWeight(vec3 opticalDepth, vec3 transmittance, float stepKm) {
    return stepKm * mix((1.0 - transmittance) / max(opticalDepth, vec3(1e-6)),
        1.0 - 0.5 * opticalDepth, lessThan(opticalDepth, vec3(0.002)));
}

#endif
