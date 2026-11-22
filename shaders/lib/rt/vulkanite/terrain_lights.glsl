#ifndef DIRT_RT_TERRAIN_LIGHTS_GLSL
#define DIRT_RT_TERRAIN_LIGHTS_GLSL

#include "/lib/rt/vulkanite/light_bvh.glsl"

bool terrainLightInRange(float distance) {
    return distance > 0.002 && distance < RT_MAX_TRACE_DISTANCE;
}

bool terrainLightInHemisphere(vec3 wi, vec3 geometricNormal, vec3 samplingNormal) {
    return dot(wi, geometricNormal) > 0.0 && dot(wi, samplingNormal) > 0.0;
}

bool sampleDirectTerrainLight(vec3 origin, vec3 geometricNormal, vec3 samplingNormal, bool inWater,
    out vec3 wi, out vec3 radiance, out float pdf) {
    VltLightSample light;
    vec3 xi = vec3(getRandom(), getRandom(), getRandom());
    if (!vltSampleTerrainLight(origin, xi, light) || isinf(light.pdf)) return false;

    vec3 offset = light.position - origin;
    float distance = length(offset);
    if (!terrainLightInRange(distance)) return false;
    wi = offset / distance;
    if (!terrainLightInHemisphere(wi, geometricNormal, samplingNormal)) return false;

    // Match the BSDF continuation's first-hit visibility, including cutouts.
    // Transmission through another surface is a separate path vertex.
    float tolerance = max(0.002, distance * 2e-6);
    float coneWidth = rtCurrentConeWidth;
    vec3 hitPosition, hitDirection;
    float t = raycastMin(origin, wi, hitPosition, hitDirection, !inWater, false, false,
        0.0, min(distance + tolerance, RT_MAX_TRACE_DISTANCE));
    rtCurrentConeWidth = coneWidth;
    if (t < 0.0 || abs(t - distance) > tolerance) return false;

    uint geometry, entityTexture, primitive;
    payload_unpackQuadIDs(tmp_Payload.data, geometry, entityTexture, primitive);
    if (geometry != light.geometry || (primitive >> 1u) != (light.primitive >> 1u)) return false;

    int blockID;
    payload_unpackShadow(tmp_Payload.data, blockID);
    rtCurrentConeWidth = fma(t, rtCurrentConeSpread, coneWidth);
    Material emitter = evaluateMaterial(tmp_Payload, origin, wi, 1u);
    rtCurrentConeWidth = coneWidth;
    vec3 transmittance = inWater ? waterVolumeTransmittance(t)
        : outsideMediumTransmittance(t, origin.y, wi.y);
    radiance = materialFromEvaluated(emitter, blockID).light * transmittance;
    pdf = light.pdf;
    return any(greaterThan(radiance, vec3(0.0))) && !any(isnan(radiance)) && !any(isinf(radiance));
}

float terrainLightHitPdf(vec3 origin, vec3 hit, float distance, vec3 wi,
    vec3 geometricNormal, vec3 samplingNormal, Payload hitPayload) {
    if (!terrainLightInRange(distance)
            || !terrainLightInHemisphere(wi, geometricNormal, samplingNormal)) return 0.0;
    uint geometry, entityTexture, primitive;
    payload_unpackQuadIDs(hitPayload.data, geometry, entityTexture, primitive);
    float pdf = vltTerrainLightPdf(origin, hit, geometry, primitive);
    return (pdf > 0.0 && !isinf(pdf)) ? pdf : 0.0;
}

#endif
