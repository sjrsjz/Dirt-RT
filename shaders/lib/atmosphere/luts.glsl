#ifndef DIRT_RT_ATMOSPHERE_LUTS_GLSL
#define DIRT_RT_ATMOSPHERE_LUTS_GLSL

#include "/lib/atmosphere/model.glsl"

const uint ATMOSPHERE_READY = 0x41544D57u;
const ivec2 ATMOSPHERE_TRANSMITTANCE_SIZE = ivec2(256, 64);
const ivec2 ATMOSPHERE_MULTISCATTER_SIZE = ivec2(32, 32);
const ivec3 ATMOSPHERE_SKY_SIZE = ivec3(128, 64, 3);
const ivec3 ATMOSPHERE_AERIAL_SIZE = ivec3(48, 32, 24);
const float ATMOSPHERE_SKY_HEIGHT_STEP = 0.512;

// Keep the fixed allocation at bufferObject.7 in sync with this std430 layout.
layout(std430, set = 3, binding = 7)
#ifndef ATMOSPHERE_LUT_BUILD
readonly
#endif
buffer AtmosphereLuts {
    vec3 sunDirection;
    float skyHeight;
    float rain;
    float aerialDistance;
    float skyVisibility;
    float bakedSunCosine;
    uint ready;
    uint rebuildMedium;
    uint rebuildSky;
    uint rebuildAerial;
    // FP16 base transmittance in RGB and grey droplet optical depth in A.
    uvec2 transmittance[ATMOSPHERE_TRANSMITTANCE_SIZE.x * ATMOSPHERE_TRANSMITTANCE_SIZE.y];
    uvec2 multiscatter[ATMOSPHERE_MULTISCATTER_SIZE.x * ATMOSPHERE_MULTISCATTER_SIZE.y];
    uvec2 sky[ATMOSPHERE_SKY_SIZE.x * ATMOSPHERE_SKY_SIZE.y * ATMOSPHERE_SKY_SIZE.z];
    uvec4 aerial[ATMOSPHERE_AERIAL_SIZE.x * ATMOSPHERE_AERIAL_SIZE.y * ATMOSPHERE_AERIAL_SIZE.z];
} atmosphereLuts;

uvec2 packAtmosphereRgb(vec3 value) {
    return uvec2(packHalf2x16(value.rg), packHalf2x16(vec2(value.b, 0.0)));
}

vec3 unpackAtmosphereRgb(uvec2 words) {
    return vec3(unpackHalf2x16(words.x), unpackHalf2x16(words.y).x);
}

int atmosphereIndex(ivec2 coord, ivec2 size) {
    return coord.y * size.x + coord.x;
}

int atmosphereLayerIndex(ivec3 coord, ivec3 size) {
    return coord.z * size.x * size.y + atmosphereIndex(coord.xy, size.xy);
}

struct AtmosphereBilinear {
    ivec4 index;
    vec2 weight;
};

AtmosphereBilinear atmosphereBilinear(vec2 uv, ivec2 size) {
    vec2 p = clamp(uv, 0.0, 1.0) * vec2(size - 1);
    ivec2 lower = ivec2(p);
    ivec2 upper = min(lower + 1, size - 1);
    return AtmosphereBilinear(ivec4(
        atmosphereIndex(lower, size), atmosphereIndex(ivec2(upper.x, lower.y), size),
        atmosphereIndex(ivec2(lower.x, upper.y), size), atmosphereIndex(upper, size)),
        fract(p));
}

vec3 atmosphereInterpolate(vec3 a, vec3 b, vec3 c, vec3 d, vec2 w) {
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// Bruneton's transmittance parameterization concentrates texels around grazing
// rays and ensures every entry describes an unoccluded ray to the top shell.
float atmosphereTopRho() {
    return sqrt(ATMOSPHERE_HEIGHT * (2.0 * ATMOSPHERE_RADIUS + ATMOSPHERE_HEIGHT));
}

vec2 atmosphereTransmittanceUv(float height, float cosine) {
    float rho = sqrt(height * (2.0 * ATMOSPHERE_RADIUS + height));
    float minDistance = ATMOSPHERE_HEIGHT - height;
    float maxDistance = rho + atmosphereTopRho();
    float distanceKm = atmosphereTopDistance(height, cosine);
    return vec2((distanceKm - minDistance) / (maxDistance - minDistance),
        rho / atmosphereTopRho());
}

vec4 unpackAtmosphereTransmission(uvec2 words) {
    return vec4(unpackHalf2x16(words.x), unpackHalf2x16(words.y));
}

vec4 sampleAtmosphereTransmission(float height, float cosine) {
    if (cosine < atmosphereHorizon(height)) return vec4(0.0);
    AtmosphereBilinear f = atmosphereBilinear(atmosphereTransmittanceUv(height, cosine),
        ATMOSPHERE_TRANSMITTANCE_SIZE);
    vec4 a = unpackAtmosphereTransmission(atmosphereLuts.transmittance[f.index.x]);
    vec4 b = unpackAtmosphereTransmission(atmosphereLuts.transmittance[f.index.y]);
    vec4 c = unpackAtmosphereTransmission(atmosphereLuts.transmittance[f.index.z]);
    vec4 d = unpackAtmosphereTransmission(atmosphereLuts.transmittance[f.index.w]);
    return mix(mix(a, b, f.weight.x), mix(c, d, f.weight.x), f.weight.y);
}

vec3 sampleAtmosphereTransmittance(float height, float cosine) {
    vec4 medium = sampleAtmosphereTransmission(height, cosine);
    // Store the neutral wet term as optical depth to retain grazing-ray precision.
    return medium.rgb * exp(-medium.a);
}

vec3 sampleAtmosphereMultiscatter(float height, float sunCosine) {
    vec2 uv = vec2(sunCosine * 0.5 + 0.5, sqrt(height / ATMOSPHERE_HEIGHT));
    AtmosphereBilinear f = atmosphereBilinear(uv, ATMOSPHERE_MULTISCATTER_SIZE);
    return atmosphereInterpolate(
        unpackAtmosphereRgb(atmosphereLuts.multiscatter[f.index.x]),
        unpackAtmosphereRgb(atmosphereLuts.multiscatter[f.index.y]),
        unpackAtmosphereRgb(atmosphereLuts.multiscatter[f.index.z]),
        unpackAtmosphereRgb(atmosphereLuts.multiscatter[f.index.w]), f.weight);
}

vec2 atmosphereDirectionUv(float height, vec3 direction) {
    vec2 sunHorizontal = atmosphereLuts.sunDirection.xz;
    float projection = dot(sunHorizontal, sunHorizontal) * dot(direction.xz, direction.xz);
    float azimuthCosine = dot(sunHorizontal, direction.xz) * inversesqrt(max(projection, 1e-12));
    float horizon = atmosphereHorizon(height);
    float fromHorizon = direction.y - horizon;
    float range = fromHorizon >= 0.0 ? 1.0 - horizon : 1.0 + horizon;
    return vec2(acos(clamp(azimuthCosine, -1.0, 1.0)) / PI,
        0.5 + 0.5 * sign(fromHorizon) * sqrt(clamp(abs(fromHorizon) / range, 0.0, 1.0)));
}

vec2 atmosphereDirectionCosines(float height, vec2 uv, float sunCosine) {
    float horizon = atmosphereHorizon(height);
    float fromHorizon = 2.0 * uv.y - 1.0;
    float range = fromHorizon >= 0.0 ? 1.0 - horizon : 1.0 + horizon;
    float zenithCosine = horizon + range * fromHorizon * abs(fromHorizon);
    float azimuthCosine = cos(PI * uv.x);
    float sunViewCosine = zenithCosine * sunCosine + azimuthCosine
        * sqrt(max((1.0 - zenithCosine * zenithCosine) * (1.0 - sunCosine * sunCosine), 0.0));
    return vec2(zenithCosine, clamp(sunViewCosine, -1.0, 1.0));
}

float atmosphereSkyLayerHeight(int layer) {
    return clamp(atmosphereLuts.skyHeight + float(layer - 1) * ATMOSPHERE_SKY_HEIGHT_STEP,
        0.0, ATMOSPHERE_HEIGHT);
}

vec3 sampleAtmosphereSkyLayer(int layer, vec2 uv) {
    AtmosphereBilinear f = atmosphereBilinear(uv, ATMOSPHERE_SKY_SIZE.xy);
    ivec4 indices = f.index + ivec4(layer * ATMOSPHERE_SKY_SIZE.x * ATMOSPHERE_SKY_SIZE.y);
    return atmosphereInterpolate(
        unpackAtmosphereRgb(atmosphereLuts.sky[indices.x]),
        unpackAtmosphereRgb(atmosphereLuts.sky[indices.y]),
        unpackAtmosphereRgb(atmosphereLuts.sky[indices.z]),
        unpackAtmosphereRgb(atmosphereLuts.sky[indices.w]), f.weight);
}

vec3 sampleAtmosphereSky(float worldY, vec3 direction) {
    float height = atmosphereAltitude(worldY);
    vec2 uv = atmosphereDirectionUv(height, direction);
    float centerHeight = atmosphereLuts.skyHeight;
    if (abs(height - centerHeight) < 0.0005) return sampleAtmosphereSkyLayer(1, uv);
    int neighboringLayer = height < centerHeight ? 0 : 2;
    float layerSpan = max(abs(atmosphereSkyLayerHeight(neighboringLayer) - centerHeight), 1e-6);
    float weight = clamp(abs(height - centerHeight) / layerSpan, 0.0, 1.0);
    vec3 neighbor = sampleAtmosphereSkyLayer(neighboringLayer, uv);
    if (weight >= 1.0) return neighbor;
    return mix(sampleAtmosphereSkyLayer(1, uv), neighbor, weight);
}

struct AtmosphereAerial {
    vec3 radiance;
    vec3 opticalDepth;
};

AtmosphereAerial sampleAtmosphereAerialLayer(AtmosphereBilinear f, int layer) {
    ivec4 indices = f.index + ivec4(layer * ATMOSPHERE_AERIAL_SIZE.x * ATMOSPHERE_AERIAL_SIZE.y);
    uvec4 a = atmosphereLuts.aerial[indices.x];
    uvec4 b = atmosphereLuts.aerial[indices.y];
    uvec4 c = atmosphereLuts.aerial[indices.z];
    uvec4 d = atmosphereLuts.aerial[indices.w];
    return AtmosphereAerial(
        atmosphereInterpolate(unpackAtmosphereRgb(a.xy), unpackAtmosphereRgb(b.xy),
            unpackAtmosphereRgb(c.xy), unpackAtmosphereRgb(d.xy), f.weight),
        atmosphereInterpolate(unpackAtmosphereRgb(a.zw), unpackAtmosphereRgb(b.zw),
            unpackAtmosphereRgb(c.zw), unpackAtmosphereRgb(d.zw), f.weight));
}

AtmosphereAerial sampleAtmosphereAerial(vec3 direction, float distanceKm) {
    vec2 uv = atmosphereDirectionUv(atmosphereLuts.skyHeight, direction);
    AtmosphereBilinear f = atmosphereBilinear(uv, ATMOSPHERE_AERIAL_SIZE.xy);
    float unitDistance = clamp(distanceKm / atmosphereLuts.aerialDistance, 0.0, 1.0);
    float maxLayer = float(ATMOSPHERE_AERIAL_SIZE.z - 1);
    int layer = min(int(sqrt(unitDistance) * maxLayer), ATMOSPHERE_AERIAL_SIZE.z - 2);
    float z = float(layer) / maxLayer;
    float nextZ = float(layer + 1) / maxLayer;
    float weight = clamp((unitDistance - z * z) / (nextZ * nextZ - z * z), 0.0, 1.0);
    AtmosphereAerial a = sampleAtmosphereAerialLayer(f, layer);
    AtmosphereAerial b = sampleAtmosphereAerialLayer(f, layer + 1);
    return AtmosphereAerial(mix(a.radiance, b.radiance, weight),
        mix(a.opticalDepth, b.opticalDepth, weight));
}

#endif
