#ifndef DIRT_RT_RAYTRACE_PATH_TRACE_GLSL
#define DIRT_RT_RAYTRACE_PATH_TRACE_GLSL

#if RADIANCE_CACHE_SCREEN_L1 && EON_ENABLED
#define DIRT_RT_USE_SCREEN_DIFFUSE_CACHE
#include "/denoiser/history/screen_diffuse_cache.glsl"
#include "/lib/lighting/diffuse_maxent.glsl"
#endif

// ray1/ray2 forward paths; secondary vertices may select any surface lobe.
// ray3 primary refraction uses the endpoint traversal in refraction.glsl.

// -----------------------------------------------------------------------------------
// Core: Forward Path Tracing
// -----------------------------------------------------------------------------------
void updatePathMedium(material boundarySurface, bool nowInside,
        inout int mediumBlockID, inout vec3 mediumTint,
        inout float mediumExtinctionWeight) {
    if (nowInside) {
        mediumBlockID = transportBlockFromMaterial(boundarySurface);
        mediumTint = boundarySurface.Cd;
        mediumExtinctionWeight =
            transportExtinctionWeightFromMaterial(boundarySurface);
    } else {
        mediumBlockID = 0;
        mediumTint = vec3(1.0);
        mediumExtinctionWeight = 0.0;
    }
}

void Trace(uvec2 xy, vec3 ro, vec3 rd, vec3 lightDir) {
    uint isEyeInWater = cam.flags & 3u;
    bool inside = isEyeInWater != 0u;
    int activeMediumBlockID = isEyeInWater == 1u ? BLOCK_WATER : 0;
    vec3 activeMediumTint = vec3(1.0);
    float activeMediumExtinctionWeight = 0.0;
    bool sunAboveHorizon = true;
    #ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) {
        // Conservatively account for sun disc radius and bounce altitude so
        // night frames skip sun NEE setup before RNG/tangent-frame work.
        sunAboveHorizon = (-lightDir.y) >= atmosphereHorizon(atmosphereAltitude(max(ro.y + 64.0, 0.0))) - 0.02;
    }
    #endif

    vec3 ro_i, rd_i, throughput;
    vec3 L_indirect = vec3(0.0);
    vec3 firstScatterDirection;
    float cascadedRoughness2;
    float lastBsdfStrategyPdf;
    bool lastBsdfDelta;
    bool lastNeeCompatible;
    #ifdef TERRAIN_LIGHT_BVH
    bool lastTerrainNee = false;
    vec3 terrainGeometryNormal = vec3(0.0);
    vec3 terrainSamplingNormal = vec3(0.0);
    #endif

    #if defined(FIRST_LOBE_DIFFUSE)
    MaxEntEncoding primaryDirect = init_maxent();
    #else
    vec3 primaryGeometryNormal, primaryMacroNormal;
    SpecularMaxEnt primaryDirect = emptySpecularMaxEnt();
    vec3 firstQLiResponse;
    float reflectionHitDistance = 0.0;
    uint reflectionVirtualNormal = 0u;
    #endif

    {
        FirstBounceData fb;
        material surf;
        loadPrimarySurfaceGBuffer(xy, ro, rd, fb, surf);

        #if defined(FIRST_LOBE_DIFFUSE)
        // PSR reprojects into an opaque diffuse domain behind the primary interface.
        if (fb.t > -0.5 && surf.S.y > 1e-4) {
            vec3 backgroundRay = fb.rd_i;
            rtCurrentConeWidth = 0.0;
            SurfaceRayPayload hit = traceSurfaceRay(ro, backgroundRay, 0.0, RT_MAX_TRACE_DISTANCE, true);
            if (hit.distance < -0.5) {
                fb.t = -1.0;
            } else {
                vec3 backgroundHit = ro + backgroundRay * hit.distance;
                vec4 motion = getPrimarySurfaceMotion(hit);
                SurfaceGeometry geometry = loadSurfaceGeometry(hit);
                Material backgroundMat = evaluateMaterial(hit, geometry, ro, backgroundRay, 0u);
                vec3 backgroundNormal = faceforward(geometry.normal, geometry.normal, backgroundRay);
                surf = materialFromEvaluated(backgroundMat, geometry.blockID);
                markRadianceCacheGeometryHit(xy, backgroundHit, backgroundNormal);

                fb.p = backgroundHit;
                fb.t = hit.distance;
                fb.macro_n = backgroundMat.macroNormal;
                fb.geometry_n = backgroundNormal;
                fb.roughness = surf.R.x;
                fb.diffuseAlbedo = evaluateDiffuseAlbedo(surf, backgroundRay, fb.macro_n);
                fb.surfaceMotion = motion.xyz;
                fb.motionValid = motion.w;
            }
        }
        #endif

        if (fb.t < -0.5) {
            #if defined(FIRST_LOBE_DIFFUSE)
            writeDiffuseLightRT(xy, init_maxent(), 0.0);
            writeDiffuseSurfaceInvalid(xy);
            invalidatePreparedDiffuseHistory(xy, cam.frameId);
            #else
            writeReflMaxEntSample(xy, emptySpecularMaxEnt(), 0.0, rd, 0u);
            #endif
            return;
        }

        rtCurrentConeWidth = fb.t * rtCurrentConeSpread;
        vec3 geometryNormal = fb.geometry_n;
        vec3 macroNormal = fb.macro_n;
        float surfaceIor = transportIorFromMaterial(surf);
        float eta = inside ? surfaceIor : 1.0 / surfaceIor;
        GuideInfo guide = emptyGuideInfo();
        #if defined(FIRST_LOBE_DIFFUSE)
        // Publish geometry before tracing lighting. Its history/motion fields can die here.
        writeDiffuseSurface(xy, geometryNormal, fb.t);
        if (eye_medium_global == isEyeInWater && cam.world_type == uint(world_type_global)) {
            RtCameraMatrices camera = buildRtCameraMatrices(vec2(gl_LaunchSizeEXT.xy));
            prepareDiffuseDenoisedSurfaceReprojection(xy, fb.p - ro, geometryNormal,
                ro - prevRaytracingCamPos - fb.surfaceMotion, fb.motionValid,
                cam.frameId, rtViewProjection, camera.rayDirections, vec2(gl_LaunchSizeEXT.xy));
        } else {
            invalidatePreparedDiffuseHistory(xy, cam.frameId);
        }
        LobeProbs lobes = computeLobeProbs(surf, fb.rd_i, macroNormal, eta);
        bool canSampleSun = lobes.P_diff > 1e-8;
        if (canSampleSun)
            guide = computeMaxEntGuide(xy, cam.frameId, geometryNormal, PATH_GUIDING_STRENGTH);
        #else
        primaryGeometryNormal = geometryNormal;
        primaryMacroNormal = macroNormal;
        bool canSampleSun = !isDeltaSpecular(surf.R.x);
        if (canSampleSun)
            guide = computeSpecularMaxEntGuide(xy, geometryNormal, SPECULAR_PATH_GUIDING_STRENGTH);
        #endif

        // Direct lighting needs the proposal PDFs, but no sampled outgoing ray.
        lastNeeCompatible = !isDarkened && canSampleSun;
        if (lastNeeCompatible && sunAboveHorizon) {
            vec3 sunWi, sunLi;
            float lightPdf;
            vec3 shadingNormal = macroNormal;
            #if defined(FIRST_LOBE_DIFFUSE) && EON_ENABLED
            shadingNormal = geometryNormal;
            #endif
            if (sampleDirectSun(fb.p, geometryNormal, shadingNormal, lightDir, inside,
                    rtBlueNoise2D(xy, 1u), sunWi, sunLi, lightPdf)) {
                #if defined(FIRST_LOBE_DIFFUSE)
                vec3 incident = primaryDiffuseLightSample(sunWi, sunLi, lightPdf,
                    guide, -fb.rd_i, macroNormal, surf.R.x);
                if (!any(isnan(incident)) && !any(isinf(incident)))
                    primaryDirect = radiance_to_maxent(clamp(incident, 0.0, 32000.0), sunWi);
                #else
                vec3 fSpecTimesNoL;
                float pdfNDF;
                if (evaluateSpecularBRDF(-fb.rd_i, sunWi, macroNormal,
                        surf.Cs, surf.S.x, surf.S.y, eta, surf.R.x, fSpecTimesNoL, pdfNDF)) {
                    float proposalPdf = primaryGuideMixturePdf(guide, pdfNDF, sunWi);
                    float misWeight = balanceHeuristic(lightPdf, proposalPdf);
                    vec3 sunIncident = max(vec3(0.0), sunLi *
                        (pdfNDF * misWeight / max(lightPdf, 1e-20)));
                    if (!any(isnan(sunIncident)) && !any(isinf(sunIncident))) {
                        SpecularMaxEnt sunSignal = specularMaxEntFromRgbDirection(
                            clamp(sunIncident, vec3(0.0), vec3(32000.0)), sunWi);
                        primaryDirect.maxEntY += sunSignal.maxEntY;
                        primaryDirect.CoCg += sunSignal.CoCg;
                    }
                }
                #endif
            }
        }

        #if defined(FIRST_LOBE_DIFFUSE) && defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
        lastTerrainNee = isEyeInWater <= 1u && lobes.P_diff > 1e-8 && vltTerrainLightCount() != 0u;
        if (lastTerrainNee) {
            terrainGeometryNormal = geometryNormal;
            #if EON_ENABLED
            terrainSamplingNormal = geometryNormal;
            #else
            terrainSamplingNormal = macroNormal;
            #endif
            vec3 wi, Li;
            float lightPdf;
            if (sampleGuidedTerrainLight(fb.p + geometryNormal * 0.001,
                    geometryNormal, terrainSamplingNormal, isEyeInWater == 1u, guide, wi, Li, lightPdf)) {
                vec3 incident = primaryDiffuseLightSample(wi, Li, lightPdf,
                    guide, -fb.rd_i, macroNormal, surf.R.x);
                if (!any(isnan(incident)) && !any(isinf(incident))) {
                    MaxEntEncoding light = radiance_to_maxent(clamp(incident, 0.0, 32000.0), wi);
                    primaryDirect.CoCg += light.CoCg;
                    primaryDirect.maxEntY += light.maxEntY;
                }
            }
        }
        #elif defined(FIRST_LOBE_REFLECTION) && defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
        lastTerrainNee = canSampleSun && isEyeInWater <= 1u && dot(macroNormal, -fb.rd_i) > 1e-5
            && vltTerrainLightCount() != 0u;
        if (lastTerrainNee) {
            terrainGeometryNormal = geometryNormal;
            terrainSamplingNormal = macroNormal;
            vec3 wi, terrainIncident;
            if (sampleGuidedSpecularTerrainLight(fb.p + geometryNormal * 0.001,
                    geometryNormal, macroNormal, -fb.rd_i, surf.R.x,
                    isEyeInWater == 1u, guide, wi, terrainIncident)) {
                SpecularMaxEnt terrainSignal = specularMaxEntFromRgbDirection(
                    clamp(terrainIncident, vec3(0.0), vec3(32000.0)), wi);
                primaryDirect.maxEntY += terrainSignal.maxEntY;
                primaryDirect.CoCg += terrainSignal.CoCg;
            }
        }
        #endif

        #if defined(FIRST_LOBE_DIFFUSE)
        handleFirstBounce_Diffuse(fb.rd_i, macroNormal, geometryNormal, surf, lobes,
            guide, rtBlueNoise2D(xy, 0u), throughput, rd_i, lastBsdfStrategyPdf);
        lastBsdfDelta = false;
        cascadedRoughness2 = 1.0;
        #else
        vec3 microNormal = macroNormal;
        handleFirstBounce_Reflection(fb.rd_i, macroNormal, geometryNormal, microNormal,
            surf, eta, guide, rtBlueNoise2D(xy, 0u), throughput, rd_i,
            firstQLiResponse, lastBsdfStrategyPdf, lastBsdfDelta);
        cascadedRoughness2 = surf.R.x * surf.R.x;
        #endif
        firstScatterDirection = rd_i;
        ro_i = fb.p + geometryNormal * 0.001;
    }

    float fireflyCap = FIREFLY_SUPPRESSION_MULTIPLIER * div_avgExposure;

    // ===== SECONDARY LOOP =====
    if (max(throughput.r, max(throughput.g, throughput.b)) > 0.0
            && !any(isnan(throughput)) && !any(isinf(throughput))) {
        #ifdef DIRT_RT_USE_SCREEN_DIFFUSE_CACHE
        bool useScreenDiffuseCache = isEyeInWater <= 1u && isEyeInWater == eye_medium_global
                && cam.world_type == uint(world_type_global);
        #endif
        #if defined(FIRST_LOBE_DIFFUSE) && defined(DIRT_RT_USE_SCREEN_DIFFUSE_CACHE)
        useScreenDiffuseCache = useScreenDiffuseCache && MaxRay > 2;
        // Refresh the history with fully traced samples so L2 artifacts can decay.
        bool refreshDiffuseHistory = useScreenDiffuseCache && randcore4() < (1.0 / 16.0);
        #else
        const bool refreshDiffuseHistory = false;
        #endif

        // Track whether we arrived via specular (not just current lobe).
        // Primary specular → secondary surface should be cache-eligible at bounce 2.
        bool arrivedViaSpecular = false;
        #if defined(FIRST_LOBE_REFLECTION)
        arrivedViaSpecular = true;
        #endif
        for (int depth = 1; depth < MaxRay; depth++) {
            // --- Ray cast ---
            SurfaceRayPayload hit = traceSurfaceRay(ro_i, rd_i);
            float t2 = hit.distance;

            // Distance of the actual noisy specular sample. This replaces the
            // unrelated extra ray previously traced along a fitted direction.
            #if defined(FIRST_LOBE_REFLECTION)
            if (depth == 1) reflectionHitDistance = t2 > -0.5 ? t2 : VPROJDIST_SKY;
            #endif

            // --- Miss -> sky ---
            if (t2 < -0.5) {
                vec3 sky = sampleSkyNoSun(ro_i.y, rd_i, lightDir).xyz;
                vec3 sunDisc = sampleSkySunDisc(
                    ro_i.y, rd_i, lightDir).xyz;
                float discWeight = 1.0;
                float lightPdf = sunDirectionPdf(rd_i, lightDir);
                if (lastNeeCompatible && !lastBsdfDelta
                        && lightPdf > 0.0) {
                    discWeight = depth == 1
                        ? balanceHeuristic(lastBsdfStrategyPdf, lightPdf)
                        : powerHeuristic(lastBsdfStrategyPdf, lightPdf);
                }
                sky += sunDisc * discWeight;
                if (any(isnan(sky)) || any(isinf(sky))) sky = vec3(0.0);
                vec3 skyContrib = throughput * sky;
                if (depth >= 2) {
                    float lum = dot(skyContrib, vec3(0.2126, 0.7152, 0.0722));
                    skyContrib *= fireflyCap / max(lum, fireflyCap);
                }
                L_indirect += skyContrib;
                break;
            }

            // --- Material ---
            vec3 ro_o = ro_i + rd_i * t2;
            SurfaceGeometry geometry = loadSurfaceGeometry(hit);
            vec3 geomN = geometry.normal;
            #if defined(FIRST_LOBE_REFLECTION)
            if (depth == 1 && lastBsdfDelta && t2 > 0.0) {
                vec3 hitNormal = geomN;
                // Undo the same reflections used by the delta continuation.
                if (dot(reflect(rd, primaryMacroNormal), primaryGeometryNormal) < 0.0)
                    hitNormal = reflect(hitNormal, primaryGeometryNormal);
                reflectionVirtualNormal = packSpecularVirtualNormal(reflect(hitNormal, primaryMacroNormal));
            }
            #endif
            Material surfaceMat = evaluateMaterial(hit, geometry, ro_i, rd_i, uint(depth));
            vec3 geometryNormal = faceforward(geomN, geomN, rd_i);
            #if defined(FIRST_LOBE_DIFFUSE)
            markRadianceCacheGeometryHit(xy, ro_o, geometryNormal);
            #endif
            vec3 macroNormal = surfaceMat.macroNormal;
            material surf = materialFromEvaluated(surfaceMat, geometry.blockID);
            float surfaceIor2 = transportIorFromMaterial(surf);
            float n_i2 = inside ? surfaceIor2 : 1.0;
            float n_o2 = inside ? 1.0 : surfaceIor2;
            float rs2 = n_i2 / n_o2;
            bool surfaceInside = inside;

            // --- Medium ---
            MediumResult medium = evalMedium(t2, rd_i, ro_i.y, inside,
                activeMediumBlockID, activeMediumTint,
                activeMediumExtinctionWeight, isEyeInWater == 2u);
            // Segment emission is accumulated before applying this segment's
            // transmittance.  Surface terms and all following bounces use the
            // attenuated throughput.
            vec3 bounceEmission = throughput * medium.emission;
            throughput *= medium.absorption;
            float emissionWeight = 1.0;
            #ifdef TERRAIN_LIGHT_BVH
            if (lastTerrainNee && any(greaterThan(surf.light, vec3(0.0)))) {
                float lightPdf = terrainLightHitPdf(ro_i, ro_o, t2, rd_i,
                    terrainGeometryNormal, terrainSamplingNormal, hit);
                if (lightPdf > 0.0) emissionWeight = depth == 1
                    ? balanceHeuristic(lastBsdfStrategyPdf, lightPdf)
                    : powerHeuristic(lastBsdfStrategyPdf, lightPdf);
            }
            lastTerrainNee = false;
            #endif
            bounceEmission += throughput * surf.light * emissionWeight;
            if (depth >= 2) {
                float lum = dot(bounceEmission, vec3(0.2126, 0.7152, 0.0722));
                bounceEmission *= fireflyCap / max(lum, fireflyCap);
            }
            L_indirect += bounceEmission;

            // --- Lobe probabilities ---
            LobeProbs lobes = computeLobeProbs(surf, rd_i, macroNormal, rs2);

            bool cachedDiffuse = false;
            #ifdef DIRT_RT_USE_SCREEN_DIFFUSE_CACHE
            if (depth == 1 && useScreenDiffuseCache && !refreshDiffuseHistory
                    && surf.S.y <= 1e-4 && lobes.P_diff > 1e-8) {
                vec4 surfaceMotion = getPrimarySurfaceMotion(hit);
                if (surfaceMotion.w >= 0.5) {
                    vec3 previousPosition = ro_o - prevRaytracingCamPos - surfaceMotion.xyz;
                    MaxEntEncoding incident;
                    if (readScreenDiffuseCache(previousPosition, geometryNormal,
                            cam.frameId, isEyeInWater, incident)) {
                        bool hemisphere = useHemisphereDiffuseDecoderAt(
                            float(xy.x) + 0.5, float(resolution_global.x));
                        vec3 diffuseLighting = projectDiffuseLighting(incident, macroNormal,
                            geometryNormal, rd_i, surf.R.x,
                            evaluateDiffuseAlbedo(surf, rd_i, macroNormal), hemisphere);
                        cachedDiffuse = !any(isnan(diffuseLighting)) && !any(isinf(diffuseLighting));
                        if (cachedDiffuse)
                            L_indirect += throughput * diffuseLighting;
                    }
                }
            }
            #endif
            #if defined(FIRST_LOBE_REFLECTION)
            // Include reflected-only air surfaces in the normal tile-sampled requests.
            if (depth == 1 && !surfaceInside && !cachedDiffuse && surf.S.y <= 1e-4)
                markRadianceCacheGeometryHit(xy, ro_o, geometryNormal);
            #endif

            // --- Sun NEE ---
            // Finish NEE before generating the next BSDF ray and its throughput.
            // Lobe selection is solely a continuation strategy and must not
            // decide whether direct lighting exists at this vertex.
            // L1 already includes the diffuse response to direct light.
            bool hasDiffuseSunNee = lobes.P_diff > 1e-8 && !cachedDiffuse;
            bool hasSpecularSunNee = lobes.P_spec > 1e-8
                    && !isDeltaSpecular(surf.R.x);
            if (!isDarkened && sunAboveHorizon && (hasDiffuseSunNee || hasSpecularSunNee)) {
                vec3 sunWi, sunLi;
                float lightPdf;
                vec3 sunL = vec3(0.0);
                if (sampleDirectSun(ro_o, geometryNormal, macroNormal,
                        lightDir, surfaceInside,
                        sunWi, sunLi, lightPdf)) {
                    if (hasDiffuseSunNee) {
                        vec3 diffuseColor = surf.Cd
                                * (1.0 - clamp(surf.S.y, 0.0, 1.0));
                        vec3 fDiffuseTimesNoL;
                        float pdfDiffuse;
                        if (evaluateSurfaceDiffuseBRDF(
                                -rd_i, sunWi, macroNormal, geometryNormal,
                                diffuseColor, surf.R.x,
                                fDiffuseTimesNoL, pdfDiffuse)) {
                            sunL += misLightContribution(
                                    fDiffuseTimesNoL, sunLi, lightPdf,
                                    lobes.P_diff * pdfDiffuse);
                        }
                    }

                    if (hasSpecularSunNee) {
                        vec3 fSpecTimesNoL;
                        float pdfNDF;
                        if (evaluateSpecularBRDF(
                                -rd_i, sunWi, macroNormal,
                                surf.Cs, surf.S.x, surf.S.y, rs2, surf.R.x,
                                fSpecTimesNoL, pdfNDF)) {
                            sunL += misLightContribution(
                                    fSpecTimesNoL, sunLi, lightPdf,
                                    lobes.P_spec * pdfNDF);
                        }
                    }
                }

                vec3 neeContrib = throughput * sunL;
                if (depth >= 2) {
                    float lum = dot(neeContrib, vec3(0.2126, 0.7152, 0.0722));
                    neeContrib *= fireflyCap / max(lum, fireflyCap);
                }
                L_indirect += neeContrib;
            }

            #if defined(FIRST_LOBE_REFLECTION) && defined(TERRAIN_LIGHT_BVH)
            bool sampleTerrain = depth == 1 && surfaceInside && activeMediumBlockID == BLOCK_WATER
                && surf.S.y <= 1e-4 && !cachedDiffuse
                && lobes.P_diff > 1e-8 && vltTerrainLightCount() != 0u;
            if (sampleTerrain) {
                float diffuseProbability = depth + 1 < MaxRay ? lobes.P_diff : 0.0;
                L_indirect += throughput * evalWaterTerrainDiffuse(ro_o, geometryNormal,
                    macroNormal, -rd_i, surf, diffuseProbability);
            }
            #endif

            // --- Secondary bounce: stochastic mixture ---
            float lobeSample = getRandom();
            int current_type = DIFFUSION;
            if (lobeSample < lobes.P_spec) current_type = REFLECTION;
            else if (lobeSample < lobes.P_spec + lobes.P_refr) current_type = REFRACTION;
            bool sampledDiffuseLobe = current_type == DIFFUSION;
            // The integrated L1 contribution was already added once at this vertex.
            if (cachedDiffuse && sampledDiffuseLobe) break;

            float nextCascadedRoughness2 = current_type == DIFFUSION
                ? 1.0 : cascadedRoughness2 + surf.R.x * surf.R.x;

            // --- Radiance-cache path termination ---
            // Checked before handleSecondaryBounce so cache hits skip BSDF sampling.
            // Query runs after NEE so direct sunlight is never replaced.
            int bounceNumber = depth + 1;
            float roughThreshold2 =
                RADIANCE_CACHE_ROUGH_SPECULAR_THRESHOLD
                    * RADIANCE_CACHE_ROUGH_SPECULAR_THRESHOLD;
            // Cache-eligible when:
            //   Diffuse + setting (≥3 avoids corner block artifacts), OR
            //   Specular lobe (roughness-based OR sharp after 1 secondary reflection), OR
            //   Arrived via specular — diffuse secondary surface after mirror reflection.
            bool diffuseEligible = sampledDiffuseLobe
                    && bounceNumber >= RADIANCE_CACHE_DIFFUSE_MIN_BOUNCE;
            bool specularLobeEligible = current_type == REFLECTION
                    && (nextCascadedRoughness2 >= roughThreshold2 || bounceNumber >= 3);
            bool viaSpecularEligible = arrivedViaSpecular && sampledDiffuseLobe;
            bool cacheEligible = !refreshDiffuseHistory && !inside
                    && (diffuseEligible || specularLobeEligible || viaSpecularEligible);
            if (cacheEligible) {
                RadianceCache cache;
                if (loadSecondaryRadianceCache(
                        ro_o, geometryNormal, cache)) {
                    vec3 cachedLighting = sampledDiffuseLobe
                        ? evaluateCachedDiffuseLighting(
                            cache, macroNormal, lobes) : evaluateCachedRoughSpecularLighting(
                            cache, rd_i, macroNormal, surf, lobes);
                    #if defined(TERRAIN_LIGHT_BVH) && RADIANCE_CACHE_TERRAIN_NEE
                    // The radiance cache excludes direct LightBVH emitters (mirroring
                    // direct sun separation), so add one explicit LightBVH NEE draw here.
                    if (vltTerrainLightCount() != 0u) {
                        vec3 wi, Li;
                        float lightPdf;
                        if (sampleDirectTerrainLight(ro_o + geometryNormal * 0.001,
                                geometryNormal, macroNormal, false, wi, Li, lightPdf)) {
                            vec3 terrainDirect = vec3(0.0);
                            if (sampledDiffuseLobe) {
                                vec3 diffuseColor = surf.Cd * (1.0 - clamp(surf.S.y, 0.0, 1.0));
                                vec3 fDiffuseTimesNoL;
                                float pdfDiffuseUnused;
                                if (evaluateSurfaceDiffuseBRDF(-rd_i, wi, macroNormal,
                                        geometryNormal, diffuseColor, surf.R.x,
                                        fDiffuseTimesNoL, pdfDiffuseUnused)) {
                                    terrainDirect = fDiffuseTimesNoL * Li
                                        / max(lobes.P_diff * lightPdf, 1e-20);
                                }
                            } else {
                                vec3 fSpecTimesNoL;
                                float pdfSpecUnused;
                                if (evaluateSpecularBRDF(-rd_i, wi, macroNormal,
                                        surf.Cs, surf.S.x, surf.S.y, rs2, surf.R.x,
                                        fSpecTimesNoL, pdfSpecUnused)) {
                                    terrainDirect = fSpecTimesNoL * Li
                                        / max(lobes.P_spec * lightPdf, 1e-20);
                                }
                            }
                            if (!any(isnan(terrainDirect)) && !any(isinf(terrainDirect)))
                                cachedLighting += max(terrainDirect, vec3(0.0));
                        }
                    }
                    #endif
                    vec3 cacheContrib = throughput * cachedLighting;
                    if (depth >= 2) {
                        float lum = dot(
                                cacheContrib,
                                vec3(0.2126, 0.7152, 0.0722));
                        cacheContrib *=
                            fireflyCap / max(lum, fireflyCap);
                    }
                    L_indirect += cacheContrib;
                    break;
                }
            }

            // The last vertex still contributes NEE and cached lighting above.
            // No subsequent trace will consume another BSDF sample.
            if (bounceNumber >= MaxRay) break;

            vec3 bsdf_weight;
            vec3 next_rd;
            float sampledStrategyPdf;
            bool sampledDeltaLobe;
            bool neeCompatible;
            handleSecondaryBounce(rd_i, ro_o, macroNormal, geometryNormal,
                surf, lobes, current_type, bsdf_weight, next_rd,
                sampledStrategyPdf, sampledDeltaLobe, neeCompatible, inside);
            if (current_type == REFRACTION && inside != surfaceInside) {
                updatePathMedium(surf, inside, activeMediumBlockID,
                    activeMediumTint, activeMediumExtinctionWeight);
            }

            #if defined(FIRST_LOBE_REFLECTION) && defined(TERRAIN_LIGHT_BVH)
            if (sampleTerrain && sampledDiffuseLobe) {
                lastTerrainNee = true;
                terrainGeometryNormal = geometryNormal;
                terrainSamplingNormal = macroNormal;
            }
            #endif

            // --- Throughput update ---
            throughput *= bsdf_weight;
            if (any(isnan(throughput)) || any(isinf(throughput))) {
                throughput = vec3(0.0);
                break;
            }
            if (max(throughput.r, max(throughput.g, throughput.b)) <= 0.0) break;
            cascadedRoughness2 = nextCascadedRoughness2;

            // --- Russian Roulette ---
            if (depth >= 2) {
                float p = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.95);
                if (getRandom() >= p) break;
                throughput /= p;
            }

            // --- Advance ---
            ro_i = ro_o + geometryNormal * ((current_type == REFRACTION) ? -0.001 : 0.001);
            rd_i = next_rd;
            arrivedViaSpecular = (current_type == REFLECTION);
            lastBsdfStrategyPdf = sampledStrategyPdf;
            lastBsdfDelta = sampledDeltaLobe;
            lastNeeCompatible = neeCompatible;
        }
    }

    if (any(isnan(L_indirect)) || any(isinf(L_indirect)))
        L_indirect = vec3(0.0);

    #if defined(FIRST_LOBE_DIFFUSE)
    writeDiffuseOutput(xy, firstScatterDirection, L_indirect, primaryDirect);
    #else
    writeReflectionOutput(xy, firstScatterDirection, reflectionHitDistance,
        L_indirect, primaryDirect, firstQLiResponse, reflectionVirtualNormal);
    #endif
}

#endif // DIRT_RT_RAYTRACE_PATH_TRACE_GLSL
