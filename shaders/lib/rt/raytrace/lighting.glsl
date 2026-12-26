#ifndef DIRT_RT_RAYTRACE_LIGHTING_GLSL
#define DIRT_RT_RAYTRACE_LIGHTING_GLSL

// Sun NEE and sparse-radiance-cache lighting evaluation.

#if !defined(RADIANCE_CACHE_TRACE) && !defined(PRIMARY_DI_PASS)
void markRadianceCacheGeometryHit(uvec2 pixel, vec3 hitPosition,
        vec3 geometryNormal) {
    uvec2 tileMask = uvec2(RADIANCE_CACHE_MARK_TILE_SIZE - 1u);
    if (any(notEqual(pixel & tileMask, uvec2(0u)))) return;
    vec3 cameraPosition = cam.viewInverse[3].xyz;
    vec3 cacheCoord = radianceCacheWorldToVoxel(hitPosition, cameraPosition);
    if (!isRadianceCacheSampleInBounds(cacheCoord)) return;
    vec3 solidPosition = hitPosition
        - geometryNormal * RADIANCE_CACHE_SURFACE_EPSILON;
    vec3 airPosition = hitPosition
        + geometryNormal * RADIANCE_CACHE_SURFACE_EPSILON;
    ivec3 solidBrick = radianceCacheWorldBrick(
        radianceCacheWorldVoxel(solidPosition));
    ivec3 airBrick = radianceCacheWorldBrick(
        radianceCacheWorldVoxel(airPosition));
    markRadianceCacheBlockHasGeometry(solidBrick, cameraPosition);
    if (any(notEqual(airBrick, solidBrick)))
        markRadianceCacheBlockHasGeometry(airBrick, cameraPosition);
}
#endif

// ===========================================================================
// NEE: Direct Sunlight
// ===========================================================================

#ifdef DIRT_RT_TRACE_SUN
bool traceSunVisibility(vec3 origin, vec3 direction, int medium, out vec3 transmittance) {
    sunShadowRay.cone = vec2(rtCurrentConeWidth, rtCurrentConeSpread);
    sunShadowRay.state = packSunShadowState(0.0, medium != 0);
    sunShadowRay.transmission = packSunShadowTransmission(vec3(1.0), medium);
    // Group 1 performs coverage and dielectric transmission. Any accepted
    // intersection blocks the disc, so surface shading can be skipped.
    const uint flags = gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT;
    traceRayEXT(acc, flags, 0xFF, 1, 0, 1, origin, 0.0, direction, rtTraceDistance(), 7);
    if ((sunShadowRay.state & RT_SHADOW_MISSED) == 0u) {
        transmittance = vec3(0.0);
        return false;
    }
    transmittance = unpackUnorm4x8(sunShadowRay.transmission).rgb;
    return true;
}

bool sampleDirectSun(vec3 ro, vec3 geometryNormal, vec3 shadingNormal,
    vec3 lightDir, int medium, vec2 xi,
    out vec3 wi, out vec3 Li, out float lightPdf) {
    wi = -lightDir;
    Li = vec3(0.0);
    lightPdf = 1.0 / sunSolidAngle();
    vec3 X, Y, Z;
    XYZ(lightDir, X, Y, Z);
    float r1 = xi.x;
    float alpha = xi.y * 2.0 * PI;
    float cosbeta = 1.0 - r1 * (1.0 - cosD_S);
    vec3 sampleDir = cosbeta * Y + sqrt(1.0 - cosbeta * cosbeta) * (cos(alpha) * X + sin(alpha) * Z);

    wi = -sampleDir;
    // Reject directions that no surface lobe can consume before paying for
    // an RT visibility traversal.
    if (dot(wi, geometryNormal) <= 0.0
            || dot(wi, shadingNormal) <= 0.0) return false;

    #ifndef RADIANCE_CACHE_TRACE
    ro += (dot(lightDir, geometryNormal) > 0.15 ? lightDir : geometryNormal) * 0.001;
    #endif
    #ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut && wi.y < atmosphereHorizon(atmosphereAltitude(ro.y))) return false;
    #endif

    vec3 transmittance;
    if (!traceSunVisibility(ro, wi, medium, transmittance)) return false;

    // NEE owns only the solar disc. Atmospheric scattering remains in the
    // BSDF-sampled no-disc environment and is therefore never double counted.
    Li = sampleSkySunDisc(ro.y, wi, lightDir).xyz * transmittance;
    return !any(isnan(Li)) && !any(isinf(Li));
}

#if defined(FIRST_LOBE_DIFFUSE)
vec3 primaryDiffuseLightSample(vec3 wi, vec3 Li, float lightPdf, GuideInfo guide,
    vec3 view, vec3 macroNormal, float alpha) {
    float proposalPdf = primaryGuideMixturePdf(guide, 1.0 / (2.0 * PI), wi);
    float misWeight = balanceHeuristic(lightPdf, proposalPdf);
    #if EON_ENABLED
    float weight = misWeight / max(lightPdf, 1e-20);
    #else
    float Fd = evaluateDisneyDiffuseFactor(view, wi, macroNormal, alpha);
    float weight = Fd * misWeight / max(PI * lightPdf, 1e-20);
    #endif
    return max(vec3(0.0), Li * weight);
}
#endif

#if !defined(PRIMARY_DI_PASS) && !defined(RADIANCE_CACHE_TRACE)
// Only evaluate lobes missing from the incident caches. The light sample
// precedes stochastic lobe termination, so its competitor includes P(lobe).
vec3 continuationSun(vec3 point, vec3 ng, vec3 ns, vec3 wo, vec3 lightDir,
        int medium, material surf, float eta, LobeProbs lobes,
        bool diffuse, bool specular, bool canContinue) {
    vec3 wi, Li;
    float pdf;
    if (!sampleDirectSun(point, ng, ns, lightDir, medium,
            vec2(getRandom(), getRandom()), wi, Li, pdf)) return vec3(0.0);
    vec3 response = vec3(0.0);
    vec3 f;
    float q;
    if (diffuse && evaluateSurfaceDiffuseBRDF(wo, wi, ns, ng,
            surf.Cd * (1.0 - clamp(surf.S.y, 0.0, 1.0)), surf.R.x, f, q))
        response += f * balanceHeuristic(pdf, canContinue ? lobes.P_diff * q : 0.0);
    if (specular && evaluateSpecularBRDF(wo, wi, ns, surf.Cs, surf.S.x,
            surf.S.y, eta, surf.R.x, f, q))
        response += f * balanceHeuristic(pdf, canContinue ? lobes.P_spec * q : 0.0);
    vec3 value = response * (Li / pdf);
    return any(isnan(value)) || any(isinf(value)) ? vec3(0.0) : max(value, vec3(0.0));
}
#endif
#endif // DIRT_RT_TRACE_SUN

bool loadSecondaryRadianceCache(
    vec3 surfacePosition,
    vec3 geometryNormal,
    out RadianceCache cache
) {
    cache = emptyCache();
    vec3 samplePosition = surfacePosition
            + geometryNormal * RADIANCE_CACHE_SURFACE_EPSILON;
    vec3 currentCameraPosition = cam.viewInverse[3].xyz;
    vec3 voxelCoord = radianceCacheWorldToVoxel(
            samplePosition, currentCameraPosition);
    if (!isRadianceCacheSampleInBounds(voxelCoord)) return false;

    RadianceCacheAddress address = findRadianceCacheAddress(samplePosition);
    if (!radianceCacheResolvedPoolAddressHasHistory(address, cam.frameId)) return false;
    cache = loadRadianceCachePlanesResolved(
            address, RC_FILTERED);
    return radianceCacheValueValid(cache);
}

vec3 evaluateCachedDiffuseLighting(
    RadianceCache cache,
    vec3 macroNormal, vec3 geometryNormal, float y,
    LobeProbs lobes
) {
    // diffWeight already contains diffuseAlbedo / P_diff.
    return radianceCacheDiffuseIncident(cache, macroNormal, geometryNormal, y) * lobes.diffWeight;
}

vec3 evaluateCachedRoughSpecularLighting(
    RadianceCache cache,
    vec3 rd_i,
    vec3 macroNormal, vec3 geometryNormal, float y,
    material surf,
    LobeProbs lobes
) {
    // Broad GGX is approximated by a cosine convolution around its dominant
    // direction, then modulated by the integrated GGX DFG response.
    vec3 dominantDirection = GetSpecularDominantDirection(
            macroNormal, rd_i, sqrt(clamp(surf.R.x, 0.0, 1.0)));
    vec3 incidentResponse = rcIndirectIncident(cache.moments, dominantDirection);
    float eta = 1.0 / transportIorFromMaterial(surf);
    vec3 specularAlbedo = evaluateSpecularAlbedo(surf, rd_i, macroNormal, eta);
    vec3 reflected = incidentResponse * specularAlbedo;
    // The disc is absent from the 9DOF field. Apply GGX directly to its
    // integrated irradiance, without a second DFG factor or BSDF MIS.
    vec3 wi = skySunDirection();
    if (dot(geometryNormal, wi) > 0.0 && dot(macroNormal, wi) > 0.0
            && any(greaterThan(cache.sunTransmittance, vec3(0.0)))) {
        vec3 fNoL;
        float pdf;
        // Deeper paths can qualify by cascaded roughness at a smooth hit.
        // Use the half-angle of the disc as a floor for the half-vector width.
        float alpha = max(surf.R.x, 0.5 * S_R);
        if (evaluateSpecularBRDF(-rd_i, wi, macroNormal, surf.Cs, surf.S.x,
                surf.S.y, eta, alpha, fNoL, pdf))
            reflected += fNoL * rcSolarIrradiance(cache.sunTransmittance, y, wi);
    }
    return reflected / max(lobes.P_spec, 1e-5);
}


#endif // DIRT_RT_RAYTRACE_LIGHTING_GLSL
