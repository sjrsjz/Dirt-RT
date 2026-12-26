#ifndef DIRT_RT_RAYTRACE_PATH_TRACE_GLSL
#define DIRT_RT_RAYTRACE_PATH_TRACE_GLSL

#if RADIANCE_CACHE_SCREEN_L1
#include "/denoiser/history/screen_specular_cache.glsl"
#if EON_ENABLED
#include "/denoiser/history/screen_diffuse_cache.glsl"
#include "/lib/lighting/diffuse_maxent.glsl"
#endif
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

// With only two bounces the reflected hit is terminal. Keep its L2 fallback.
int firstReflectionL2Depth(float primaryAlpha) {
    return MaxRay > 2 && primaryAlpha < RADIANCE_CACHE_FIRST_REFLECTION_THRESHOLD ? 2 : 1;
}

void Trace(uvec2 xy, vec3 ro, vec3 rd, vec3 lightDir) {
    uint isEyeInWater = cam.flags & 3u;
    bool inside = isEyeInWater != 0u;
    int activeMediumBlockID = isEyeInWater == 1u ? BLOCK_WATER : 0;
    vec3 activeMediumTint = vec3(1.0);
    float activeMediumExtinctionWeight = 0.0;

    vec3 ro_i, rd_i, throughput;
    vec3 L_indirect = vec3(0.0);
    vec3 firstScatterDirection;
    float cascadedRoughness2;
    int firstL2Depth = 1;
    float lastBsdfStrategyPdf;
    bool lastBsdfDelta;
    bool lastNeeCompatible;
    #if defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
    bool lastTerrainNee = false;
    vec3 terrainGeometryNormal = vec3(0.0);
    vec3 terrainSamplingNormal = vec3(0.0);
    #endif

    #ifdef FIRST_LOBE_REFLECTION
    vec3 primaryGeometryNormal, primaryMacroNormal;
    vec3 firstQLiResponse;
    float reflectionInvHit = -1.0;
    uint reflectionVirtualNormal = 0u;
    #endif

    {
        FirstBounceData fb;
        material surf;
        loadPrimarySurfaceGBuffer(xy, ro, rd, fb, surf);

        #if defined(FIRST_LOBE_DIFFUSE)
        // PSR reprojects into an opaque diffuse domain behind the primary interface.
        bool substituted = surf.S.y > 1e-4;
        if (fb.t > -0.5 && substituted) {
            vec3 backgroundRay = fb.rd_i;
            rtCurrentConeWidth = max(fb.t, 0.0) * rtCurrentConeSpread;
            int primaryBlock = transportBlockFromMaterial(surf);
            if (primaryBlock != 0) {
                inside = !inside;
                updatePathMedium(surf, inside, activeMediumBlockID,
                    activeMediumTint, activeMediumExtinctionWeight);
            }
            vec3 stepOrigin = fb.p - fb.geometry_n * 0.00025;
            float traveled = fb.t;
            SurfaceRayPayload hit;
            hit.distance = -1.0;
            bool foundOpaque = false;
            for (int i = 0; i < MAX_REFRACTIVE_BOUNCES; i++) {
                float remaining = max(rtTraceDistance() - traveled, 0.0);
                if (remaining <= 0.0) break;
                hit = traceSurfaceRay(stepOrigin, backgroundRay, 0.0, remaining, false);
                if (hit.distance < -0.5) break;
                SurfaceGeometry stepGeo = loadSurfaceGeometry(hit);
                if (!isTransmissiveBlock(stepGeo.blockID)) {
                    foundOpaque = true;
                    break;
                }
                vec3 hitPos = stepOrigin + backgroundRay * hit.distance;
                vec3 stepNormal = faceforward(stepGeo.normal, stepGeo.normal, backgroundRay);
                inside = !inside;
                if (inside) {
                    if (stepGeo.blockID == BLOCK_WATER) {
                        activeMediumBlockID = BLOCK_WATER;
                        activeMediumTint = vec3(1.0);
                        activeMediumExtinctionWeight = 0.0;
                    } else {
                        Material stepMat = evaluateMaterial(hit, stepGeo, stepOrigin, backgroundRay, 0u);
                        material stepSurf = materialFromEvaluated(stepMat, stepGeo.blockID);
                        updatePathMedium(stepSurf, true, activeMediumBlockID,
                            activeMediumTint, activeMediumExtinctionWeight);
                    }
                } else {
                    activeMediumBlockID = 0;
                    activeMediumTint = vec3(1.0);
                    activeMediumExtinctionWeight = 0.0;
                }
                traveled += hit.distance;
                stepOrigin = hitPos - stepNormal * 0.00025;
            }
            if (!foundOpaque && hit.distance >= -0.5) {
                float remaining = max(rtTraceDistance() - traveled, 0.0);
                if (remaining > 0.0) {
                    hit = traceSurfaceRay(stepOrigin, backgroundRay, 0.0, remaining, true);
                    foundOpaque = hit.distance >= -0.5;
                }
            }
            if (!foundOpaque) {
                fb.t = -1.0;
            } else {
                vec3 backgroundHit = stepOrigin + backgroundRay * hit.distance;
                float backgroundDistance = dot(backgroundHit - ro, backgroundRay);
                vec4 motion = getPrimarySurfaceMotion(hit);
                SurfaceGeometry geometry = loadSurfaceGeometry(hit);
                Material backgroundMat = evaluateMaterial(hit, geometry, stepOrigin, backgroundRay, 0u);
                vec3 backgroundNormal = faceforward(geometry.normal, geometry.normal, backgroundRay);
                surf = materialFromEvaluated(backgroundMat, geometry.blockID);
                if (!inside)
                    markRadianceCacheGeometryHit(xy, backgroundHit, backgroundNormal);

                fb.p = backgroundHit;
                fb.t = backgroundDistance;
                // Use the same decoded normals as the separate DI pass for MIS.
                fb.macro_n = decodeNormalU(encodeNormalU(backgroundMat.macroNormal));
                fb.geometry_n = decodeNormalU(encodeNormalU(backgroundNormal));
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
            writeReflMaxEntSample(xy, emptySpecularMaxEnt(), -1.0, rd, 0u);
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
        writeDiffuseSurfaceDI(xy, geometryNormal, macroNormal, fb.t,
            surf.R.x, canSampleSun, substituted,
            inside && activeMediumBlockID == BLOCK_WATER, lobes.P_spec);
        if (canSampleSun)
            guide = computeMaxEntGuide(xy, cam.frameId, geometryNormal, PATH_GUIDING_STRENGTH);
        #else
        primaryGeometryNormal = geometryNormal;
        primaryMacroNormal = macroNormal;
        bool canSampleSun = !isDeltaSpecular(surf.R.x) && dot(macroNormal, -fb.rd_i) > 1e-5;
        if (canSampleSun)
            guide = computeSpecularMaxEntGuide(xy, geometryNormal, SPECULAR_PATH_GUIDING_STRENGTH);
        #endif

        // ray7 evaluates NEE. Keep the matching BSDF weights even when
        // the independent light sample is occluded or rejected.
        lastNeeCompatible = !isDarkened && canSampleSun;
        #if defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
        lastTerrainNee = canSampleSun && isEyeInWater <= 1u && vltTerrainLightCount() != 0u;
        terrainGeometryNormal = geometryNormal;
        #if defined(FIRST_LOBE_DIFFUSE) && EON_ENABLED
        terrainSamplingNormal = geometryNormal;
        #else
        terrainSamplingNormal = macroNormal;
        #endif
        #endif

        #if defined(FIRST_LOBE_DIFFUSE)
        handleFirstBounce_Diffuse(fb.rd_i, macroNormal, geometryNormal, surf, lobes,
            guide, rtBlueNoise2D(xy, 0u), throughput, rd_i, lastBsdfStrategyPdf);
        lastBsdfDelta = false;
        cascadedRoughness2 = 1.0;
        #else
        vec3 microNormal = macroNormal;
        firstL2Depth = firstReflectionL2Depth(surf.R.x);
        handleFirstBounce_Reflection(fb.rd_i, macroNormal, geometryNormal, microNormal,
            surf, eta, guide, rtBlueNoise2D(xy, 0u), throughput, rd_i,
            firstQLiResponse, lastBsdfStrategyPdf, lastBsdfDelta);
        cascadedRoughness2 = surf.R.x * surf.R.x;
        #endif
        firstScatterDirection = rd_i;
        ro_i = fb.p + geometryNormal * 0.001;
    }

    float fireflyCap = FIREFLY_SUPPRESSION_MULTIPLIER * div_avgExposure;
    // Keep the extra solar path restricted to daylight in the Overworld.
    bool sunActive = !isDarkened && int(cam.world_type) == WORLD_OVERWORLD;
    #ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut)
        sunActive = sunActive && -lightDir.y >= atmosphereHorizon(
            atmosphereAltitude(max(ro.y + 64.0, 0.0))) - 0.02;
    #endif

    // ===== SECONDARY LOOP =====
    if (max(throughput.r, max(throughput.g, throughput.b)) > 0.0
            && !any(isnan(throughput)) && !any(isinf(throughput))) {
        #if RADIANCE_CACHE_SCREEN_L1
        bool useScreenCache = isEyeInWater <= 1u && isEyeInWater == eye_medium_global
                && cam.world_type == uint(world_type_global);
        #endif
        #if defined(FIRST_LOBE_DIFFUSE) && RADIANCE_CACHE_SCREEN_L1 && EON_ENABLED
        useScreenCache = useScreenCache && MaxRay > 2;
        // Refresh the history with fully traced samples so L2 artifacts can decay.
        bool refreshDiffuseHistory = useScreenCache && randcore4() < (1.0 / 16.0);
        #else
        const bool refreshDiffuseHistory = false;
        #endif

        // Track the incoming lobe separately from the first reflection's L2 gate.
        bool arrivedViaSpecular = false;
        #if defined(FIRST_LOBE_REFLECTION)
        arrivedViaSpecular = true;
        #endif
        for (int depth = 1; depth < MaxRay; depth++) {
            // --- Ray cast ---
            SurfaceRayPayload hit = traceSurfaceRay(ro_i, rd_i);
            float t2 = hit.distance;

            // Inverse distance 1 / (d + d0) of the actual noisy specular sample
            // (0.0 for sky hits, -1.0 when no continuation ray is traced).
            #if defined(FIRST_LOBE_REFLECTION)
            if (depth == 1)
                reflectionInvHit = t2 > -0.5 ? 1.0 / (max(t2, 0.0) + SPECULAR_INV_HIT_OFFSET) : 0.0;
            #endif

            // --- Miss -> sky ---
            if (t2 < -0.5) {
                vec3 sky = sampleSkyNoSun(ro_i.y, rd_i, lightDir).xyz;
                vec3 sunDisc = sampleSkySunDisc(
                    ro_i.y, rd_i, lightDir).xyz;
                float discWeight = 1.0;
                if (lastNeeCompatible && !lastBsdfDelta) {
                    float lightPdf = sunDirectionPdf(rd_i, lightDir);
                    if (lightPdf > 0.0)
                        discWeight = balanceHeuristic(lastBsdfStrategyPdf, lightPdf);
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
            #if defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
            if (depth == 1 && lastTerrainNee && any(greaterThan(surf.light, vec3(0.0)))) {
                float lightPdf = terrainLightHitPdf(ro_i, ro_o, t2, rd_i,
                    terrainGeometryNormal, terrainSamplingNormal, hit);
                if (lightPdf > 0.0)
                    emissionWeight = balanceHeuristic(lastBsdfStrategyPdf, lightPdf);
            }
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
            bool cachedSpecular = false;
            #if RADIANCE_CACHE_SCREEN_L1
            bool wantDiffuse = EON_ENABLED != 0 && lobes.P_diff > 1e-8;
            bool wantSpecular = lobes.P_spec > 1e-8 && screenSpecularEligible(surf.R.x);
            #if defined(FIRST_LOBE_REFLECTION) || !EON_ENABLED
            // Break screen-to-screen feedback without perturbing the BSDF RNG.
            if (wantSpecular && ((hashMaxEntMaterialWord(xy.x + xy.y * gl_LaunchSizeEXT.x)
                    + cam.frameId) & 15u) == 0u) wantSpecular = false;
            #endif
            if (depth == 1 && useScreenCache && !refreshDiffuseHistory
                    && surf.S.y <= 1e-4 && (wantDiffuse || wantSpecular)) {
                vec4 surfaceMotion = getPrimarySurfaceMotion(hit);
                if (surfaceMotion.w >= 0.5) {
                    vec3 previousPosition = ro_o - prevRaytracingCamPos - surfaceMotion.xyz;
                    #if EON_ENABLED
                    MaxEntEncoding incident;
                    if (wantDiffuse && readScreenDiffuseCache(previousPosition, geometryNormal,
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
                    #endif
                    vec3 reflected;
                    if (wantSpecular && readScreenSpecularCache(previousPosition,
                            geometryNormal, macroNormal, -rd_i, uint(getMaxEntMaterialID(geometry)),
                            surf.R.x, surf.Cs, cam.frameId, reflected)) {
                        // Integrated before lobe selection, just like diffuse L1.
                        L_indirect += throughput * reflected;
                        cachedSpecular = true;
                    }
                }
            }
            #endif
            #if defined(FIRST_LOBE_REFLECTION)
            // Keep one tile-sampled request at the first eligible reflected hit.
            if (depth == firstL2Depth && !surfaceInside && !cachedDiffuse && surf.S.y <= 1e-4)
                markRadianceCacheGeometryHit(xy, ro_o, geometryNormal);
            #endif

            // --- Secondary bounce: stochastic mixture ---
            float lobeSample = getRandom();
            int current_type = DIFFUSION;
            if (lobeSample < lobes.P_spec) current_type = REFLECTION;
            else if (lobeSample < lobes.P_spec + lobes.P_refr) current_type = REFRACTION;
            bool sampledDiffuseLobe = current_type == DIFFUSION;
            float nextCascadedRoughness2 = current_type == DIFFUSION
                ? 1.0 : cascadedRoughness2 + surf.R.x * surf.R.x;

            // --- Radiance-cache path termination ---
            // Checked before handleSecondaryBounce so cache hits skip BSDF sampling.
            // L2 includes direct incident light. Misses continue with BSDF sampling.
            int bounceNumber = depth + 1;
            float roughThreshold2 =
                RADIANCE_CACHE_ROUGH_SPECULAR_THRESHOLD
                    * RADIANCE_CACHE_ROUGH_SPECULAR_THRESHOLD;
            // A diffuse first bounce sets cascaded roughness to one. It must
            // not erase a narrow solar reflection at the next surface.
            bool trySun = sunActive && (depth == 1
                || (surfaceInside && activeMediumBlockID == BLOCK_WATER));
            bool diffuse = !cachedDiffuse && lobes.P_diff > 1e-8;
            bool glossy = !cachedSpecular && lobes.P_spec > 1e-8 && !isDeltaSpecular(surf.R.x);
            bool allowL2 = depth >= firstL2Depth && !refreshDiffuseHistory && !surfaceInside;
            bool diffuseL2 = allowL2 && diffuse
                && (arrivedViaSpecular || bounceNumber >= RADIANCE_CACHE_DIFFUSE_MIN_BOUNCE);
            bool specularL2 = allowL2 && glossy
                && surf.R.x * surf.R.x + (trySun ? 0.0 : cascadedRoughness2) >= roughThreshold2;
            bool selectedL2 = sampledDiffuseLobe ? diffuseL2 : current_type == REFLECTION && specularL2;
            // Determine coverage before any stochastic path exit. Both
            // levels include sunlight in each lobe they already resolved.
            RadianceCache cache;
            bool hasL2 = (selectedL2 || (trySun && (diffuseL2 || specularL2)))
                && loadSecondaryRadianceCache(ro_o, geometryNormal, cache);
            bool sunDiffuse = trySun && diffuse && !(hasL2 && diffuseL2);
            bool sunSpecular = trySun && glossy && !(hasL2 && specularL2);
            // Consume the 27 coefficients before any shadow traversal for
            // the other lobe, so they need not survive traceRayEXT.
            if (hasL2 && selectedL2) {
                vec3 cachedLighting = sampledDiffuseLobe
                    ? evaluateCachedDiffuseLighting(cache, macroNormal, geometryNormal, ro_o.y, lobes)
                    : evaluateCachedRoughSpecularLighting(cache, rd_i, macroNormal,
                        geometryNormal, ro_o.y, surf, lobes);
                vec3 cacheContrib = throughput * cachedLighting;
                if (depth >= 2) {
                    float lum = dot(cacheContrib, vec3(0.2126, 0.7152, 0.0722));
                    cacheContrib *= fireflyCap / max(lum, fireflyCap);
                }
                L_indirect += cacheContrib;
            }
            if (sunDiffuse || sunSpecular) {
                vec3 direct = throughput * continuationSun(ro_o, geometryNormal, macroNormal,
                    -rd_i, lightDir, activeMediumBlockID, surf, rs2, lobes,
                    sunDiffuse, sunSpecular, bounceNumber < MaxRay);
                if (depth >= 2) {
                    float lum = dot(direct, vec3(0.2126, 0.7152, 0.0722));
                    direct *= fireflyCap / max(lum, fireflyCap);
                }
                L_indirect += direct;
            }
            if (cachedDiffuse && sampledDiffuseLobe) break;
            if (cachedSpecular && current_type == REFLECTION) break;
            if (hasL2 && selectedL2) break;

            if (bounceNumber >= MaxRay) break;

            vec3 bsdf_weight;
            vec3 next_rd;
            handleSecondaryBounce(rd_i, ro_o, macroNormal, geometryNormal,
                surf, lobes, current_type, bsdf_weight, next_rd, inside, lastBsdfStrategyPdf);
            lastBsdfDelta = lastBsdfStrategyPdf <= 0.0;
            lastNeeCompatible = sampledDiffuseLobe ? sunDiffuse : current_type == REFLECTION && sunSpecular;
            if (current_type == REFRACTION && inside != surfaceInside) {
                updatePathMedium(surf, inside, activeMediumBlockID,
                    activeMediumTint, activeMediumExtinctionWeight);
            }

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
        }
    }

    if (any(isnan(L_indirect)) || any(isinf(L_indirect)))
        L_indirect = vec3(0.0);

    #if defined(FIRST_LOBE_DIFFUSE)
    writeDiffuseOutput(xy, firstScatterDirection, L_indirect);
    #else
    writeReflectionOutput(xy, firstScatterDirection, reflectionInvHit,
        L_indirect, firstQLiResponse, reflectionVirtualNormal);
    #endif
}

#endif // DIRT_RT_RAYTRACE_PATH_TRACE_GLSL
