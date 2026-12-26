#ifndef DIRT_RT_TERRAIN_LIGHTS_GLSL
#define DIRT_RT_TERRAIN_LIGHTS_GLSL

#include "/lib/rt/vulkanite/light_bvh.glsl"

bool terrainLightInRange(float distance) {
    // Match the shadow ray's lower bound in the reverse MIS evaluation.
    #ifdef RADIANCE_CACHE_TRACE
    const float minDistance = 0.002 + RADIANCE_CACHE_SURFACE_EPSILON;
    #else
    const float minDistance = 0.002;
    #endif
    return distance > minDistance && distance < rtTraceDistance();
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
    RtTextureFilter filterValue = rtPrepareTextureFilter(size, surface.atlas, footprint, true, 1);
    vec4 albedoSample = rtSampleAnisotropic(blockTex, surface.uv, surface.atlas, size, filterValue, true);
    if (albedoSample.a < 0.1) return vec3(0.0);
    return pow(albedoSample.rgb * surface.tint, vec3(2.2)) * emission;
}

bool sampleTerrainLightCandidate(vec3 origin, vec3 geometricNormal, vec3 samplingNormal,
    out VltLightSample light, out vec3 wi, out float distance) {
    vec3 xi = vec3(getRandom(), getRandom(), getRandom());
    if (!vltSampleTerrainLight(origin, geometricNormal, xi, light) || isinf(light.pdf)) return false;

    vec3 offset = light.position - origin;
    distance = length(offset);
    if (!terrainLightInRange(distance)) return false;
    wi = offset / distance;
    return terrainLightInHemisphere(wi, geometricNormal, samplingNormal);
}

bool traceTerrainLight(vec3 origin, VltLightSample light, vec3 wi, float distance,
    bool inWater, out vec3 radiance) {
    // Match the BSDF continuation's first-hit visibility (group 0 stops on
    // opaque, cutouts, and transmissive surfaces), but terminate on the first
    // occluder before the emitter and skip the closest-hit shader.
    float tolerance = max(0.002, distance * 2e-6);
    float shadowTMax = distance - tolerance;
    if (shadowTMax <= 0.0) return false;

    #if DEBUG_TERRAIN_DI != 2
    float coneWidth = rtCurrentConeWidth;
    surfaceRay.barycentrics = packSurfaceTraceCone(coneWidth, rtCurrentConeSpread, false);
    surfaceRay.distance = 0.0;
    const uint shadowFlags = gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT;
    #ifdef RADIANCE_CACHE_TRACE
    float shadowTMin = RADIANCE_CACHE_SURFACE_EPSILON;
    if (shadowTMax <= shadowTMin) return false;
    #else
    const float shadowTMin = 0.0;
    #endif
    traceRayEXT(acc, shadowFlags, 0xFF, 0, 0, 0, origin, shadowTMin, wi, shadowTMax, 6);
    if (surfaceRay.distance >= 0.0) return false;
    #endif

    #if DEBUG_TERRAIN_DI == 0
    SurfaceRayPayload hit = SurfaceRayPayload(light.barycentrics, distance,
        light.geometry, light.primitive);
    SurfaceGeometry surface = loadSurfaceGeometry(hit);
    #ifdef RADIANCE_CACHE_TRACE
    // Match the probe's uniform ray when a jittered point lies in solid geometry.
    if (dot(surface.normal, wi) > 0.0 && !isTransmissiveBlock(surface.blockID)) return false;
    #endif
    rtCurrentConeWidth = fma(distance, rtCurrentConeSpread, coneWidth);
    vec3 emission = evaluateTerrainEmitter(hit, surface, origin, wi);
    rtCurrentConeWidth = coneWidth;
    #else
    // Keep the sampled direction, PDF, medium and downstream lighting live.
    vec3 emission = vec3(1.0);
    #endif
    vec3 transmittance = inWater ? waterVolumeTransmittance(distance)
        : outsideMediumTransmittance(distance, origin.y, wi.y);
    radiance = emission * transmittance;
    return any(greaterThan(radiance, vec3(0.0))) && !any(isnan(radiance)) && !any(isinf(radiance));
}

float terrainLightHitPdf(vec3 origin, vec3 hit, float distance, vec3 wi,
    vec3 geometricNormal, vec3 samplingNormal, SurfaceRayPayload intersection) {
    if (!terrainLightInRange(distance)
            || !terrainLightInHemisphere(wi, geometricNormal, samplingNormal)) return 0.0;
    float pdf = vltTerrainLightPdf(origin, geometricNormal, hit, intersection.geometry, intersection.primitive);
    return (pdf > 0.0 && !isinf(pdf)) ? pdf : 0.0;
}

#endif
