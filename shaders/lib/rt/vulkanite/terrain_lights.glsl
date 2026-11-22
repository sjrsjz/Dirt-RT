#ifndef DIRT_RT_TERRAIN_LIGHTS_GLSL
#define DIRT_RT_TERRAIN_LIGHTS_GLSL

#include "/lib/rt/vulkanite/light_bvh.glsl"

bool terrainLightInRange(float distance) {
    return distance > 0.002 && distance < RT_MAX_TRACE_DISTANCE;
}

bool terrainLightInHemisphere(vec3 wi, vec3 geometricNormal, vec3 samplingNormal) {
    return dot(wi, geometricNormal) > 0.0 && dot(wi, samplingNormal) > 0.0;
}

vec3 evaluateTerrainEmitter(SurfaceRayPayload hit, SurfaceGeometry surface,
        vec3 origin, vec3 direction) {
    if (surface.blockID == BLOCK_PORTAL) {
        Material portal = evaluateMaterial(hit, surface, origin, direction, 1u);
        return materialFromEvaluated(portal, BLOCK_PORTAL).light;
    }
    if (surface.entityTexture >= 0) return vec3(0.0);

    // The emission channel is a semantic texel. Shading the emitter as a
    // receiver would also fetch filtered roughness and normal-map taps.
    ivec2 size = textureSize(blockTex, 0);
    float alpha = rtFetchAtlasSemanticTexel(blockTexSpecular, surface.uv, surface.atlas, size).a;
    float emission = labPbrEmissionStrength(alpha);
    if (emission <= 0.0) return vec3(0.0);

    vec3 normal = surface.normal;
    vec3 tangent = normalize(surface.tangent - normal * dot(normal, surface.tangent));
    RtTextureFootprint footprint = surfaceTextureFootprint(hit, surface, origin, direction, tangent, 1u);
    RtTextureFilter filterValue = rtPrepareTextureFilter(size, surface.atlas, footprint, true);
    vec3 albedo = rtSampleAnisotropic(blockTex, surface.uv, surface.atlas, size, filterValue, true).rgb;
    return pow(albedo * surface.tint, vec3(2.2)) * emission;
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
    SurfaceRayPayload hit = traceSurfaceRay(origin, wi, 0.0,
        min(distance + tolerance, RT_MAX_TRACE_DISTANCE), false);
    float emitterConeWidth = rtCurrentConeWidth;
    rtCurrentConeWidth = coneWidth;
    float t = hit.distance;
    if (t < 0.0 || abs(t - distance) > tolerance) return false;

    if (hit.geometry != light.geometry || (hit.primitive >> 1u) != (light.primitive >> 1u)) return false;

    rtCurrentConeWidth = emitterConeWidth;
    SurfaceGeometry surface = loadSurfaceGeometry(hit);
    vec3 emission = evaluateTerrainEmitter(hit, surface, origin, wi);
    rtCurrentConeWidth = coneWidth;
    vec3 transmittance = inWater ? waterVolumeTransmittance(t)
        : outsideMediumTransmittance(t, origin.y, wi.y);
    radiance = emission * transmittance;
    pdf = light.pdf;
    return any(greaterThan(radiance, vec3(0.0))) && !any(isnan(radiance)) && !any(isinf(radiance));
}

float terrainLightHitPdf(vec3 origin, vec3 hit, float distance, vec3 wi,
    vec3 geometricNormal, vec3 samplingNormal, SurfaceRayPayload intersection) {
    if (!terrainLightInRange(distance)
            || !terrainLightInHemisphere(wi, geometricNormal, samplingNormal)) return 0.0;
    float pdf = vltTerrainLightPdf(origin, hit, intersection.geometry, intersection.primitive);
    return (pdf > 0.0 && !isinf(pdf)) ? pdf : 0.0;
}

#endif
