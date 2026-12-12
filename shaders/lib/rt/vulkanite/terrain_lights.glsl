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
    traceRayEXT(acc, shadowFlags, 0xFF, 0, 0, 0, origin, 0.0, wi, shadowTMax, 6);
    if (surfaceRay.distance >= 0.0) return false;
    #endif

    #if DEBUG_TERRAIN_DI == 0
    SurfaceRayPayload hit = SurfaceRayPayload(light.barycentrics, distance,
        light.geometry, light.primitive);
    rtCurrentConeWidth = fma(distance, rtCurrentConeSpread, coneWidth);
    SurfaceGeometry surface = loadSurfaceGeometry(hit);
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

bool sampleDirectTerrainLight(vec3 origin, vec3 geometricNormal, vec3 samplingNormal, bool inWater,
    out vec3 wi, out vec3 radiance, out float pdf) {
    VltLightSample light;
    float distance;
    if (!sampleTerrainLightCandidate(origin, geometricNormal, samplingNormal, light, wi, distance))
        return false;
    pdf = light.pdf;
    return traceTerrainLight(origin, light, wi, distance, inWater, radiance);
}

#if !defined(RADIANCE_CACHE_TRACE) && defined(FIRST_LOBE_DIFFUSE) && TERRAIN_DI_RIS_CANDIDATES > 0
bool sampleGuidedTerrainLight(vec3 origin, vec3 geometricNormal, vec3 samplingNormal, bool inWater,
    GuideInfo guide, out vec3 wi, out vec3 radiance, out float pdf) {
#if TERRAIN_DI_RIS_CANDIDATES > 1
    float strength = clamp(TERRAIN_DI_RIS_STRENGTH * guide.prob, 0.0, 1.0);
    if (strength > 0.0) {
        VltLightSample selected;
        float sum = 0.0, selectedScore = 0.0;
        for (int i = 0; i < TERRAIN_DI_RIS_CANDIDATES; ++i) {
            VltLightSample light;
            vec3 direction;
            float distance;
            if (!sampleTerrainLightCandidate(origin, geometricNormal, samplingNormal,
                    light, direction, distance)) continue;
            float density = maxent_guiding_pdf(direction, guide.axis, guide.kappa);
            float score = mix(1.0, clamp(2.0 * PI * density, 0.25, 4.0), strength);
            sum += score;
            if (getRandom() * sum < score) {
                selected = light;
                selectedScore = score;
            }
        }
        if (selectedScore <= 0.0) return false;
        vec3 offset = selected.position - origin;
        float distance = length(offset);
        wi = offset / distance;
        if (!traceTerrainLight(origin, selected, wi, distance, inWater, radiance)) return false;
        // Keep the original LightBVH PDF for both sides of MIS. Invalid
        // candidates contribute zero and still count toward the draw budget.
        pdf = selected.pdf;
        radiance *= sum / (float(TERRAIN_DI_RIS_CANDIDATES) * selectedScore);
        return true;
    }
#endif
    return sampleDirectTerrainLight(origin, geometricNormal, samplingNormal, inWater, wi, radiance, pdf);
}
#elif defined(FIRST_LOBE_REFLECTION) && TERRAIN_DI_RIS_CANDIDATES > 0
bool sampleGuidedSpecularTerrainLight(vec3 origin, vec3 geometricNormal, vec3 macroNormal,
    vec3 wo, float roughness, bool inWater, GuideInfo guide,
    out vec3 wi, out vec3 directIncident) {
    wi = macroNormal;
    directIncident = vec3(0.0);

    float NoV = dot(macroNormal, wo);
    if (NoV <= 1e-5) return false;
    float rough = max(roughness, 1e-4);
    float viewDenominator = NoV + GGX_smithRoot(NoV, rough);
    float strength = clamp(TERRAIN_DI_RIS_STRENGTH * guide.prob, 0.0, 1.0);

    VltLightSample selected;
    float sum = 0.0;
    float selectedPdfNDF = 0.0;
    float selectedGuideFactor = 1.0;
    float selectedScore = 0.0;

    for (int i = 0; i < TERRAIN_DI_RIS_CANDIDATES; ++i) {
        VltLightSample light;
        vec3 direction;
        float distance;
        if (!sampleTerrainLightCandidate(origin, geometricNormal, macroNormal,
                light, direction, distance)) continue;
        float pdfNDF = evaluateSpecularVndfPdf(wo, direction, macroNormal, rough, viewDenominator);
        if (!(pdfNDF > 0.0) || isnan(pdfNDF) || isinf(pdfNDF)) continue;
        float guideFactor = 1.0;
        if (strength > 0.0) {
            float density = maxent_guiding_pdf(direction, guide.axis, guide.kappa);
            guideFactor = mix(1.0, clamp(2.0 * PI * density, 0.25, 4.0), strength);
        }
        float score = pdfNDF * guideFactor;
        sum += score;
        if (getRandom() * sum < score) {
            selected = light;
            selectedPdfNDF = pdfNDF;
            selectedGuideFactor = guideFactor;
            selectedScore = score;
        }
    }
    if (!(selectedScore > 0.0)) return false;

    vec3 offset = selected.position - origin;
    float distance = length(offset);
    wi = offset / distance;
    vec3 radiance;
    if (!traceTerrainLight(origin, selected, wi, distance, inWater, radiance)) return false;

    // Keep the original LightBVH PDF for MIS consistency with depth-1 emitter hits.
    // Because selectedScore == selectedPdfNDF * selectedGuideFactor, pdfNDF cancels
    // algebraically against the RIS weight (sum / (M * selectedScore)), preventing
    // division by tiny out-of-lobe pdfNDF values while staying strictly unbiased.
    float proposalPdf = primaryGuideMixturePdf(guide, selectedPdfNDF, wi);
    float misWeight = balanceHeuristic(selected.pdf, proposalPdf);
    float weight = (misWeight / max(selected.pdf * selectedGuideFactor, 1e-20))
        * (sum / float(TERRAIN_DI_RIS_CANDIDATES));
    directIncident = max(vec3(0.0), radiance * weight);
    return !any(isnan(directIncident)) && !any(isinf(directIncident));
}
#endif

float terrainLightHitPdf(vec3 origin, vec3 hit, float distance, vec3 wi,
    vec3 geometricNormal, vec3 samplingNormal, SurfaceRayPayload intersection) {
    if (!terrainLightInRange(distance)
            || !terrainLightInHemisphere(wi, geometricNormal, samplingNormal)) return 0.0;
    float pdf = vltTerrainLightPdf(origin, geometricNormal, hit, intersection.geometry, intersection.primitive);
    return (pdf > 0.0 && !isinf(pdf)) ? pdf : 0.0;
}

#endif
