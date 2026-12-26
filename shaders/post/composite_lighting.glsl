#version 430 core

// ===========================================================================
// 最终光照解码与合成 (Composite Lighting)
// ===========================================================================
// 解码降噪后的漫反射与镜面光照矩，结合 PSR 折射、直接光、自发光与体积雾输出至 colortex0。
// 天空判定：distance < 0.0。
// ===========================================================================

#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/buffers/radiance_cache.glsl"
#include "/lib/common.glsl"
#include "/lib/sky.glsl"
#include "/lib/lighting/radiance_cache_sun.glsl"
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/volume_fog/composite.glsl"
#endif
#include "/lib/lighting/maxent.glsl"
#include "/lib/lighting/specular_maxent.glsl"
#include "/lib/lighting/diffuse_maxent.glsl"

/* RENDERTARGETS: 0 */
layout(location = 0) out vec4 fragColor;

#include "/denoiser/debug/lighting_views.glsl"

vec3 projectDiffuseLighting(MaxEntEncoding encoded, vec3 normal, vec3 Ng,
        vec3 primaryRay, float ggxAlpha, vec3 diffuseAlbedo) {
    bool hemisphere = useHemisphereDiffuseDecoderAt(
        gl_FragCoord.x, float(resolution_global.x));
    return projectDiffuseLighting(encoded, normal, Ng, primaryRay,
        ggxAlpha, diffuseAlbedo, hemisphere);
}

#include "/post/resolve_refraction.glsl"

void main() {
    uvec2 xy = uvec2(gl_FragCoord.xy);
    ivec2 pix = ivec2(gl_FragCoord.xy);
    fragColor = vec4(0.0, 0.0, 0.0, 1.0);

    // Primary visibility remains authoritative. The diffuse domain may be sky
    // behind water/glass even though the primary pixel itself is a surface.
    uvec4 primaryGeometryWords = readPrimaryGeometryWords(xy);
    float primaryDistance = uintBitsToFloat(primaryGeometryWords.w);
    float surfaceMask = primaryDistance >= 0.0 ? 1.0 : 0.0;
    vec3 pixelPrimaryRay = reconstructPrimaryRay(xy);
#if DEBUG_VIEW == DEBUG_VIEW_OUTPUT_COMPOSITE
    // Derivatives must be evaluated before nonuniform sky/surface control
    // flow, otherwise the solar footprint is undefined at silhouettes.
    vec3 primaryRayDx = dFdx(pixelPrimaryRay);
    vec3 primaryRayDy = dFdy(pixelPrimaryRay);
#endif

    #if DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_NOISE_ONLY_CURRENT_WEIGHT
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugNoiseOnlyCurrentWeight(debugReadDiffuseNoiseOnlyCurrentWeight(xy));
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_NOISE_ONLY_CURRENT_WEIGHT
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugNoiseOnlyCurrentWeight(debugReadSpecularNoiseOnlyCurrentWeight(xy));
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_PREPARED_MONTE_CARLO_VARIANCE
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugMonteCarloVariance(
            debugReadDiffusePreparedMonteCarloStandardDeviation(xy));
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_FILTERED_MONTE_CARLO_VARIANCE
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugMonteCarloVariance(debugReadDiffuseFilteredMonteCarloStandardDeviation(xy));
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_PREPARED_MONTE_CARLO_VARIANCE
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugMonteCarloVariance(
            debugReadSpecularPreparedMonteCarloStandardDeviation(xy));
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_FILTERED_MONTE_CARLO_VARIANCE
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugMonteCarloVariance(debugReadSpecularFilteredMonteCarloStandardDeviation(xy));
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_ESTIMATOR_VARIANCE || DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_ESTIMATOR_VARIANCE
    vec4 gateMomentUnused;
    float gateSigma, gateAlphaUnused;
    debugReadGateState(xy, gateMomentUnused, gateSigma, gateAlphaUnused);
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : debugMonteCarloVariance(gateSigma);
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_CURRENT_WEIGHT || DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_CURRENT_WEIGHT
    vec4 gateMomentUnused;
    float gateSigmaUnused, gateAlpha;
    debugReadGateState(xy, gateMomentUnused, gateSigmaUnused, gateAlpha);
    fragColor.xyz = surfaceMask < 0.5 ? vec3(0.0)
        : (gateAlpha < 0.0 ? vec3(1.0, 0.0, 1.0)
            : jetColormap(clamp(gateAlpha, 0.0, 1.0)));
    return;
    #endif

    #if DEBUG_VIEW == DEBUG_VIEW_VOLUME_FOG_SUNLIGHT
    #if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    fragColor.xyz = fogFrameReady()
        ? evaluateFogSunlightOnly(xy, pixelPrimaryRay, primaryDistance)
        : vec3(1.0, 0.0, 1.0);
    #else
    fragColor.xyz = vec3(1.0, 0.0, 1.0);
    #endif
    return;
    #elif DEBUG_VIEW == DEBUG_VIEW_VOLUME_FOG_DEPTH
    #if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    if (!fogFrameReady()) {
        fragColor.xyz = vec3(1.0, 0.0, 1.0);
    } else {
        bool hasShaft;
        float shaftDepth = evaluateFogShaftDepth(pixelPrimaryRay, primaryDistance, hasShaft);
        float normDepth = log2(1.0 + max(shaftDepth, 0.0))
            / log2(1.0 + FOG_SUNWARD_LIMIT);
        fragColor.xyz = hasShaft
            ? jetColormap(clamp(normDepth, 0.0, 1.0))
            : vec3(0.03);
    }
    #else
    fragColor.xyz = vec3(1.0, 0.0, 1.0);
    #endif
    return;
    #endif

    #if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_FINAL_VIRTUAL_NORMAL
    if (surfaceMask < 0.5) {
        fragColor.xyz = vec3(0.0);
        return;
    }
    vec3 virtualNormal;
    bool virtualNormalValid = debugFinalDenoisedVirtualNormal(
        pix, virtualNormal);
    fragColor.xyz = virtualNormalValid
        ? virtualNormal * 0.5 + 0.5 : vec3(1.0, 0.0, 1.0);
    return;
    #endif

    #if DEBUG_VIEW >= DEBUG_VIEW_MOTION_MATCH_STATUS && DEBUG_VIEW <= DEBUG_VIEW_MOTION_PRIMARY_SCREEN
    // Sky pixels do not contain a surface motion record.
    if (surfaceMask < 0.5) {
        fragColor.xyz = vec3(0.0);
        return;
    }
    #endif

    // Sky has no surface-domain denoiser, material, cache, or motion record.
    // Only diagnostics with an explicit sky meaning produce a non-black value.
    if (surfaceMask < 0.5) {
        #if DEBUG_VIEW == DEBUG_VIEW_OUTPUT_COMPOSITE
        vec3 emisVal, rdVal, absorptionVal;
        vec3 transAlbedo_unused, lightVal_unused;
        readMiscTransport(GEO_N_MISC, xy, transAlbedo_unused, emisVal);
        rdVal = pixelPrimaryRay;
        readLightAbs(GEO_N_LIGHTABS, xy, lightVal_unused, absorptionVal);

        setSkyVars(world_type_global);
        vec3 incomingSun = -skySunDirection();
        vec3 sky = sampleSky(camPos.y, rdVal, incomingSun);
        // The ray buffer is intentionally sampled on its native grid rather
        // than assuming texel centres. Derivatives describe that grid's pixel
        // footprint and are used only to area-filter the finite solar disc.
        vec3 pointSunDisc = sampleSkySunDisc(camPos.y, rdVal, incomingSun);
        vec3 filteredSunDisc = sampleSkySunDiscFiltered(
            camPos.y,
            rdVal,
            incomingSun,
            primaryRayDx,
            primaryRayDy);
        sky = max(sky - pointSunDisc + filteredSunDisc, vec3(0.0));
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
        if (fogFrameReady()) sky = compositeFogSky(sky, xy, rdVal);
#endif
        fragColor.xyz = absorptionVal * sky + emisVal;
        #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_MEDIUM_EMISSION
        vec3 transmissionAlbedoUnused;
        readMiscTransport(GEO_N_MISC, xy, transmissionAlbedoUnused, fragColor.xyz);
        #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_ABSORPTION_TRANSMITTANCE
        vec3 surfaceLightUnused;
        readLightAbs(GEO_N_LIGHTABS, xy, surfaceLightUnused, fragColor.xyz);
        #else
        fragColor.xyz = vec3(0.0);
        #endif
        writeDiffuseLightRTSky(xy);
        return;
    }

    // =========================================================================
    // 分支 2: 表面像素 — 跳过 Geo0，读 Geo1 + 所有光照
    // =========================================================================
    vec3 geometryNormal, specAlbedo, diffAlbedo, transAlbedo, emisVal, lightVal, absorptionVal, rdVal;
    float rough;
    geometryNormal = decodeNormalU(primaryGeometryWords.x);
    rough = unpackHalf2x16(primaryGeometryWords.y).x;
    vec3 textureNormal = decodeNormalU(primaryGeometryWords.z);
    readAlbedosPath(GEO_N_ALBEDOS, xy, specAlbedo, diffAlbedo);
    readMiscTransport(GEO_N_MISC, xy, transAlbedo, emisVal);
    rdVal = pixelPrimaryRay;
    readLightAbs(GEO_N_LIGHTABS, xy, lightVal, absorptionVal);
    vec3 primaryCs, primaryCd;
    vec2 primaryS;
    readPrimaryMaterial(xy, primaryCs, primaryCd, primaryS);

    MaxEntEncoding diffuse = readDiffuseFiltered(xy);
    PSRResolveData psr = readPSRResolve(xy);
    SpecularMaxEnt reflectionMaxEnt;
    float reflectionVirtualDistanceUnused, reflectionDebugWeightUnused;
    readReflMaxEnt(xy, reflectionMaxEnt, reflectionVirtualDistanceUnused,
        reflectionDebugWeightUnused);

    bool reusedScreen;
    vec3 refractionLighting = resolvePSRRefraction(psr, diffuse, reusedScreen);

    float primaryIor = primaryTransmissionIor(primaryS.y);
    float primaryEtaRatio = eye_medium_global != 0u
        ? primaryIor : (1.0 / primaryIor);
    vec3 specularLighting = projectSpecularMaxEnt(reflectionMaxEnt,
        rdVal, textureNormal, geometryNormal, rough,
        primaryCs, primaryS, primaryEtaRatio);
    vec3 diffuseLighting = projectDiffuseLighting(
        diffuse, textureNormal, geometryNormal, rdVal, rough, diffAlbedo);

    // MaxEnt 漫反射投影使用微法线；EON 开启时同时恢复粗糙漫反射响应。

    // ---------------------------------------------------------------------
    // Final lighting decomposition (0-7).
    // ---------------------------------------------------------------------
    #if DEBUG_VIEW == DEBUG_VIEW_OUTPUT_COMPOSITE
    vec3 surfaceRadiance = diffuseLighting + refractionLighting * transAlbedo
        + specularLighting + lightVal;
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    if (fogFrameReady()) {
        fragColor.xyz = compositeFogSurface(surfaceRadiance, xy, rdVal, primaryDistance);
    } else
#endif
    {
        fragColor.xyz = absorptionVal * surfaceRadiance + emisVal;
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_DIFFUSE_LIGHTING
    // Material-applied diffuse transport. First-hit NEE is already included.
    fragColor.xyz = diffuseLighting;

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_SPECULAR_LIGHTING
    fragColor.xyz = specularLighting;

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_REFRACTION_LIGHTING
    fragColor.xyz = refractionLighting * transAlbedo;

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_DIFFUSE_IRRADIANCE
    // Diffuse projection without the material diffuse-albedo multiplier.
    fragColor.xyz = projectDiffuseLighting(
        diffuse, textureNormal, geometryNormal, rdVal, rough, vec3(1.0));

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_PRIMARY_SURFACE_LIGHT
    fragColor.xyz = lightVal;

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_MEDIUM_EMISSION
    fragColor.xyz = emisVal;

    #elif DEBUG_VIEW == DEBUG_VIEW_OUTPUT_ABSORPTION_TRANSMITTANCE
    fragColor.xyz = absorptionVal;

    // ---------------------------------------------------------------------
    // Primary material and geometry (10-13).
    // ---------------------------------------------------------------------
    #elif DEBUG_VIEW == DEBUG_VIEW_MATERIAL_SHADING_NORMAL
    fragColor.xyz = textureNormal * 0.5 + 0.5;

    #elif DEBUG_VIEW == DEBUG_VIEW_MATERIAL_DIFFUSE_ALBEDO
    fragColor.xyz = diffAlbedo;

    #elif DEBUG_VIEW == DEBUG_VIEW_MATERIAL_SPECULAR_ALBEDO
    // Reflection material multiplier produced by the primary material model.
    fragColor.xyz = specAlbedo;

    #elif DEBUG_VIEW == DEBUG_VIEW_MATERIAL_GGX_ALPHA
    fragColor.xyz = vec3(rough);

    // ---------------------------------------------------------------------
    // Diffuse denoiser (20-25). Views 23-25 return before this branch.
    // ---------------------------------------------------------------------
    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_TEMPORAL_HISTORY_SIGNAL
    {
        MomentState raw = momentRead(diffuseBuffer.data[addr(DIF_N_HIST, xy)]);
        MaxEntEncoding temporalHistory = MaxEntEncoding(raw.mean, raw.chroma);
        fragColor.xyz = projectDiffuseLighting(temporalHistory, geometryNormal,
            geometryNormal, rdVal, rough, vec3(1.0));
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_FINAL_NORMALIZED_FIRST_MOMENT
    // 2*abs(E[R*u]/max(E[R], |E[R*u]|)); this is directionality, not RGB light.
    fragColor.xyz = 2.0 * abs(diffuse.maxEntY.xyz / max(max(diffuse.maxEntY.w, length(diffuse.maxEntY.xyz)), 1e-6));

    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_KISH_EFFECTIVE_SAMPLES
    fragColor.xyz = debugKishEffectiveSamples(momentNeff(momentRead(
        diffuseBuffer.data[addr(DIF_N_HIST, xy)]).q));

    #elif DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_FILTERED_CURRENT
    {
        vec4 gateMoment;
        float gateSigmaUnused, gateAlphaUnused;
        debugReadGateState(xy, gateMoment, gateSigmaUnused, gateAlphaUnused);
        MaxEntEncoding gateSignal;
        gateSignal.maxEntY = gateMoment;
        gateSignal.CoCg = vec2(0.0);
        fragColor.xyz = gateSigmaUnused < 0.0 ? vec3(1.0, 0.0, 1.0)
            : projectDiffuseLighting(gateSignal, geometryNormal, geometryNormal, rdVal,
                rough, vec3(1.0));
    }

    // ---------------------------------------------------------------------
    // Specular denoiser (30-38). Views 33 and 36-38 return above.
    // ---------------------------------------------------------------------
    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_SAMPLED_DIRECTION
    fragColor.xyz = debugReadReflectionSampleDirection(xy) * 0.5 + 0.5;

    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_CURRENT_TRACKING_HIT_DISTANCE
    {
        uvec3 debugSignalWords;
        float trackingHitDistance, resolvedHistoryContribution;
        debugReadSpecularTemporalState(xy, debugSignalWords, trackingHitDistance, resolvedHistoryContribution);
        fragColor.xyz = trackingHitDistance >= VPROJDIST_SKY * 0.99 ? vec3(1.0) : jetColormap(logDistNorm(trackingHitDistance));
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_TEMPORAL_HISTORY_SIGNAL
    // Committed Raw RT temporal history, projected without the spatial result.
    {
        uvec3 debugSignalWords;
        float trackingHitDistance, resolvedHistoryContribution;
        debugReadSpecularTemporalState(xy, debugSignalWords, trackingHitDistance, resolvedHistoryContribution);
        fragColor.xyz = projectSpecularMaxEnt(
            unpackSpecularMaxEnt(debugSignalWords), rdVal, textureNormal,
            geometryNormal, rough, primaryCs, primaryS, primaryEtaRatio);
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_KISH_EFFECTIVE_SAMPLES
    {
        uvec4 history = reflectBuffer.data[addr(SPEC_N_HISTLIGHT, xy)];
        fragColor.xyz = debugKishEffectiveSamples(momentNeff(momentRead(history).q));
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_RESOLVED_HISTORY_CONTRIBUTION
    // Exact history coefficient used by the Raw RT temporal commit: 1-alpha.
    {
        uvec3 debugSignalWords;
        float trackingHitDistance, resolvedHistoryContribution;
        debugReadSpecularTemporalState(xy, debugSignalWords, trackingHitDistance, resolvedHistoryContribution);
        fragColor.xyz = jetColormap(clamp(resolvedHistoryContribution, 0.0, 1.0));
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_FILTERED_CURRENT
    {
        vec4 gateMoment;
        float gateSigmaUnused, gateAlphaUnused;
        debugReadGateState(xy, gateMoment, gateSigmaUnused, gateAlphaUnused);
        SpecularMaxEnt gateSignal;
        gateSignal.maxEntY = gateMoment;
        gateSignal.CoCg = vec2(0.0);
        fragColor.xyz = gateSigmaUnused < 0.0 ? vec3(1.0, 0.0, 1.0)
            : projectSpecularMaxEnt(gateSignal, rdVal, textureNormal,
                geometryNormal, rough, primaryCs, primaryS, primaryEtaRatio);
    }

    // ---------------------------------------------------------------------
    // Refraction and PSR (40-41).
    // ---------------------------------------------------------------------
    #elif DEBUG_VIEW == DEBUG_VIEW_REFRACTION_PSR_ROUTE
    // Green marks endpoint reuse, blue marks sky, and orange marks current-pixel fallback.
    {
        fragColor.xyz = psr.environment ? vec3(0.0, 0.35, 1.0)
            : reusedScreen ? vec3(0.0, 1.0, 0.0)
            : psr.endpointValid ? vec3(1.0, 0.35, 0.0)
            : vec3(0.0);
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_REFRACTION_VIRTUAL_ENDPOINT_DISTANCE
    {
        float d = length(psr.endpointRelative);
        fragColor.xyz = psr.environment ? vec3(1.0)
            : jetColormap(logDistNorm(d));
    }

    // ---------------------------------------------------------------------
    // Path guiding and radiance cache (50-55).
    // ---------------------------------------------------------------------
    #elif DEBUG_VIEW == DEBUG_VIEW_PATH_GUIDE_FINAL_DIRECTION
    {
        MomentState guide = momentRead(readDiffuseDenoisedCurrentRaw(xy));
        vec4 guideY = guide.mean;
        bool guideValid = momentValid(guide) && guideY.w > 1e-8;
        if (!guideValid) {
            fragColor.xyz = vec3(0.0);
        } else {
            vec3 dir = guideY.xyz / max(length(guideY.xyz), 1e-6);
            fragColor.xyz = dir * 0.5 + 0.5;
        }
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_RADIANCE_CACHE_SURFACE_HISTORY_SAMPLE
    // Nearest-voxel history-cache irradiance at the visible surface.
    {
        setSkyVars(world_type_global);
        vec3 relativePos;
        float distance;
        readPrimaryPosition(xy, relativePos, distance);
        vec3 surfaceWorldPos = camPos + relativePos;
        vec3 cacheSamplePos = surfaceWorldPos
                + geometryNormal * RADIANCE_CACHE_SURFACE_EPSILON;
        vec3 cacheCoord = radianceCacheWorldToVoxel(cacheSamplePos, camPos);
        if (isRadianceCacheSampleInBounds(cacheCoord)) {
            RadianceCache cache = sampleRadianceCacheHist(cacheCoord, camPos);
            fragColor.xyz = radianceCacheValueValid(cache)
                ? radianceCacheDiffuseIncident(cache, textureNormal, geometryNormal, surfaceWorldPos.y)
                : vec3(0.0);
        } else {
            fragColor.xyz = vec3(0.0);
        }
        fragColor.xyz += lightVal;
    }

    #elif DEBUG_VIEW >= DEBUG_VIEW_RADIANCE_CACHE_CURRENT_IRRADIANCE && DEBUG_VIEW <= DEBUG_VIEW_RADIANCE_CACHE_FILTERED_IRRADIANCE
    {
        setSkyVars(world_type_global);
        vec3 relativePos;
        float distance;
        readPrimaryPosition(xy, relativePos, distance);
        vec3 worldPos = camPos + relativePos
            + geometryNormal * RADIANCE_CACHE_SURFACE_EPSILON;
        RadianceCacheAddress address = findRadianceCacheAddress(worldPos);
        if (!validateRadianceCacheAddress(address)) {
            fragColor.xyz = vec3(1.0, 0.0, 1.0);
        } else {
            #if DEBUG_VIEW == DEBUG_VIEW_RADIANCE_CACHE_CURRENT_IRRADIANCE
                RadianceCache cache = loadRadianceCachePlanes(address,
                    RC_CURRENT);
                fragColor.xyz = radianceCacheValueValid(cache)
                    ? radianceCacheDiffuseIncident(cache, textureNormal, geometryNormal, worldPos.y)
                    : vec3(0.0);
            #elif DEBUG_VIEW == DEBUG_VIEW_RADIANCE_CACHE_FILTERED_NO_SUN
                RadianceCache cache = loadRadianceCachePlanes(address, RC_FILTERED);
                fragColor.xyz = radianceCacheValueValid(cache)
                    ? rcIndirectIncident(cache.moments, textureNormal) : vec3(0.0);
            #elif DEBUG_VIEW == DEBUG_VIEW_RADIANCE_CACHE_HISTORY_SAMPLE_COUNT
                RadianceCache cache = loadRadianceCachePlanes(address,
                    RC_FILTERED);
                fragColor.xyz = jetColormap(clamp(cache.nEff
                    / max(float(RADIANCE_CACHE_FILTER_MAX_HIST), 1.0), 0.0, 1.0));
            #else
                RadianceCache cache = loadRadianceCachePlanes(address,
                    RC_FILTERED);
                fragColor.xyz = radianceCacheValueValid(cache)
                    ? radianceCacheDiffuseIncident(cache, textureNormal, geometryNormal, worldPos.y)
                    : vec3(0.0);
            #endif
        }
    }

    // ---------------------------------------------------------------------
    // Entity and screen-space motion (60-62).
    // ---------------------------------------------------------------------
    #elif DEBUG_VIEW == DEBUG_VIEW_MOTION_MATCH_STATUS
    {
        vec3 surfaceMotion;
        float motionClass;
        readSurfaceMotion(xy, surfaceMotion, motionClass);

        // Gray: static scene. Green: entity matched to the previous frame.
        // Failure colors: red=no key, orange=vertex count, cyan=topology,
        // blue=non-finite or excessive world motion.
        if (motionClass > 1.5) {
            fragColor.xyz = vec3(0.18);
        } else if (motionClass > 0.5) {
            fragColor.xyz = vec3(0.0, 1.0, 0.0);
        } else if (motionClass > -0.5) {
            fragColor.xyz = vec3(1.0, 0.0, 0.0);
        } else if (motionClass > -1.5) {
            fragColor.xyz = vec3(1.0, 0.35, 0.0);
        } else if (motionClass > -2.5) {
            fragColor.xyz = vec3(0.0, 1.0, 1.0);
        } else {
            fragColor.xyz = vec3(0.0, 0.2, 1.0);
        }
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_MOTION_ENTITY_WORLD
    {
        vec3 surfaceMotion;
        float motionClass;
        readSurfaceMotion(xy, surfaceMotion, motionClass);

        if (motionClass > 1.5) {
            fragColor.xyz = vec3(0.0);
        } else if (motionClass < 0.5) {
            fragColor.xyz = vec3(1.0, 0.0, 1.0);
        } else {
            // Neutral gray is zero. +/-0.0625 block/frame reaches the range ends.
            fragColor.xyz = clamp(vec3(0.5) + surfaceMotion * 8.0, 0.0, 1.0);
        }
    }

    #elif DEBUG_VIEW == DEBUG_VIEW_MOTION_PRIMARY_SCREEN
    {
        vec3 surfaceMotion;
        float motionClass;
        readSurfaceMotion(xy, surfaceMotion, motionClass);

        if (motionClass < 0.5) {
            fragColor.xyz = vec3(1.0, 0.0, 1.0);
        } else {
            vec3 relativePos;
            float distance;
            readPrimaryPosition(xy, relativePos, distance);
            vec3 previousRelativePos = relativePos
                + camPos - prevRaytracingCamPos - surfaceMotion;
            vec4 previousClip = rtPrevViewProjection
                * vec4(previousRelativePos, 1.0);
            if (abs(previousClip.w) < 1e-6) {
                fragColor.xyz = vec3(1.0, 0.0, 1.0);
            } else {
                vec2 currentUv = (vec2(xy) + 0.5) / vec2(resolution_global);
                vec2 previousUv = previousClip.xy / previousClip.w * 0.5 + 0.5;
                vec2 velocityPixels = (currentUv - previousUv)
                    * vec2(resolution_global);
                // R/G: signed X/Y at 16 px/frame. B: magnitude.
                fragColor.xyz = vec3(
                    0.5 + 0.5 * clamp(velocityPixels.x / 16.0, -1.0, 1.0),
                    0.5 + 0.5 * clamp(velocityPixels.y / 16.0, -1.0, 1.0),
                    clamp(length(velocityPixels) / 16.0, 0.0, 1.0));
            }
        }
    }

    #endif
}
