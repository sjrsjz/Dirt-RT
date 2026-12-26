#ifndef DIRT_RT_PRIMARY_DI_GLSL
#define DIRT_RT_PRIMARY_DI_GLSL

// ray4 has now published the current projection. An off-screen air-side
// endpoint (e.g. underwater looking out through Snell's window) can use the
// radiance cache; underwater endpoints keep endpointShaded = false so
// resolvePSRRefraction falls back to the straight-through diffuse buffer.
void shadeOffscreenWaterEndpoint(uvec2 xy, vec3 origin) {
    PSRResolveData p = readPSRResolve(xy);
    if (!p.endpointValid || p.environment || p.endpointMedium != 0) return;
    vec4 clip = rtViewProjection * vec4(p.endpointRelative, 1.0);
    if (clip.w > 1e-6 && all(greaterThanEqual(clip.xy, vec2(-clip.w)))
            && all(lessThan(clip.xy, vec2(clip.w)))) return;

    vec3 point = origin + p.endpointRelative;
    RadianceCache cache;
    if (!loadSecondaryRadianceCache(point, p.geometryNormal, cache)) return;
    p.surfaceLight += p.diffuseAlbedo * radianceCacheDiffuseIncident(
        cache, p.macroNormal, p.geometryNormal, point.y);
    p.endpointShaded = true;
    writePSRTransport(xy, p);
}

// ray7 runs after both continuations. The two signals keep independent
// guide PDFs and responses even when sharing an emitter and visibility.
struct DirectSurface {
    vec3 position;
    vec3 ng;
    vec3 ns;
    vec3 wo;
    float alpha;
    float viewDenominator;
    bool diffuse;
    bool specular;
    float specShare;
};

float directSpecularPdf(DirectSurface s, vec3 wi) {
    if (!s.specular) return 0.0;
    float pdf = evaluateSpecularVndfPdf(s.wo, wi, s.ns, max(s.alpha, 1e-4), s.viewDenominator);
    return pdf > 0.0 && !isinf(pdf) ? pdf : 0.0;
}

vec3 directSamplingNormal(DirectSurface s) {
    // EON uses the whole geometric hemisphere. The specular PDF still
    // vanishes below the shading normal.
    #if EON_ENABLED
    if (s.diffuse) return s.ng;
    #endif
    return s.ns;
}

void addPrimaryDirect(DirectSurface s, GuideInfo diffuseGuide, GuideInfo specGuide,
        vec3 wi, vec3 Li, float lightPdf, float pdfNDF,
        inout MaxEntEncoding diffuseLight, inout SpecularMaxEnt specLight) {
    if (s.diffuse) {
        vec3 incident = primaryDiffuseLightSample(wi, Li, lightPdf, diffuseGuide, s.wo, s.ns, s.alpha);
        if (!any(isnan(incident)) && !any(isinf(incident))) {
            MaxEntEncoding signal = radiance_to_maxent(clamp(incident, 0.0, 32000.0), wi);
            diffuseLight.maxEntY += signal.maxEntY;
            diffuseLight.CoCg += signal.CoCg;
        }
    }
    if (pdfNDF > 0.0) {
        // Keep the q*Li convention of the deferred reflection decoder.
        float proposalPdf = primaryGuideMixturePdf(specGuide, pdfNDF, wi);
        float misWeight = balanceHeuristic(lightPdf, proposalPdf);
        vec3 incident = Li * (pdfNDF * misWeight / max(lightPdf, 1e-20));
        if (!any(isnan(incident)) && !any(isinf(incident))) {
            SpecularMaxEnt signal = specularMaxEntFromRgbDirection(clamp(incident, 0.0, 32000.0), wi);
            specLight.maxEntY += signal.maxEntY;
            specLight.CoCg += signal.CoCg;
        }
    }
}

#if defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
float directGuideScore(GuideInfo guide, vec3 wi) {
    float strength = clamp(TERRAIN_DI_RIS_STRENGTH * guide.prob, 0.0, 1.0);
    if (strength <= 0.0) return 1.0;
    float density = maxent_guiding_pdf(wi, guide.axis, guide.kappa);
    return mix(1.0, clamp(2.0 * PI * density, 0.25, 4.0), strength);
}

float jointCandidateScore(float diffuseScore, float specScore, float specShare) {
    // Scale q to the uniform hemisphere density. The material share only
    // affects selection, never the physical response or either MIS PDF.
    return mix(diffuseScore, 2.0 * PI * specScore, specShare);
}

void sampleJointTerrain(DirectSurface s, GuideInfo diffuseGuide, GuideInfo specGuide,
        bool inWater, inout MaxEntEncoding diffuseLight, inout SpecularMaxEnt specLight) {
    vec3 origin = s.position + s.ng * 0.001;
    vec3 samplingNormal = directSamplingNormal(s);
    VltLightSample selected;
    float sum = 0.0;
    float selectedScore = 0.0;
    float selectedPdfNDF = 0.0;
    for (int i = 0; i < TERRAIN_DI_RIS_CANDIDATES; ++i) {
        VltLightSample candidate;
        vec3 wi;
        float distance;
        if (!sampleTerrainLightCandidate(origin, s.ng, samplingNormal, candidate, wi, distance))
            continue;
        float q = directSpecularPdf(s, wi);
        if (!s.diffuse && q == 0.0) continue;
        #if TERRAIN_DI_RIS_CANDIDATES == 1
        selected = candidate;
        selectedPdfNDF = q;
        selectedScore = sum = 1.0;
        #else
        float d = s.diffuse ? directGuideScore(diffuseGuide, wi) : 0.0;
        float r = q > 0.0 ? q * directGuideScore(specGuide, wi) : 0.0;
        float score = jointCandidateScore(d, r, s.specShare);
        sum += score;
        if (getRandom() * sum < score) {
            selected = candidate;
            selectedPdfNDF = q;
            selectedScore = score;
        }
        #endif
    }
    if (!(selectedScore > 0.0)) return;
    vec3 delta = selected.position - origin;
    float distance = length(delta);
    vec3 wi = delta / distance;
    vec3 Li;
    if (!traceTerrainLight(origin, selected, wi, distance, inWater, Li)) return;
    // Compensate both lobes by the same reciprocal selection probability.
    // Invalid candidates count towards M. The BSDF hit uses the original
    // LightBVH density, so the light side must keep that same density.
    Li *= sum / (float(TERRAIN_DI_RIS_CANDIDATES) * selectedScore);
    addPrimaryDirect(s, diffuseGuide, specGuide, wi, Li, selected.pdf,
        selectedPdfNDF, diffuseLight, specLight);
}
#endif

void tracePrimaryDI(uvec2 xy, vec3 ro, vec3 rd, vec3 lightDir) {
    uvec4 primary = readPrimaryGeometryWords(xy);
    uvec4 endpoint = diffuseBuffer.data[addr(DIF_N_SURFACE, xy)];
    float transmission = unpackHalf2x16(geomBuffer.data[addr(GEO_N_PRIMARY_MAT, xy)].w).y;
    bool substituted = transmission > 1e-4;
    if (transmission >= 0.999 && transmission < 1.5)
        shadeOffscreenWaterEndpoint(xy, ro);
    bool hasDiffuse = (endpoint.x & 0x8000u) != 0u;
    bool diffuseInWater = (endpoint.x & 0x4000u) != 0u;
    uint eyeMedium = cam.flags & 3u;
    MaxEntEncoding diffuseLight = init_maxent();
    SpecularMaxEnt specLight = emptySpecularMaxEnt();
    // When PSR puts diffuse behind a transparent primary, keep separate
    // visibility tests at the two real positions. Neither path is retraced.
    int surfaceCount = substituted && hasDiffuse ? 2 : 1;
    for (int i = 0; i < surfaceCount; ++i) {
        bool background = i != 0;
        DirectSurface s;
        float t = uintBitsToFloat(background ? endpoint.w : primary.w);
        s.position = ro + rd * t;
        s.ng = decodeNormalU(background ? endpoint.y : primary.x);
        s.ns = decodeNormalU(background ? endpoint.z : primary.z);
        s.wo = -rd;
        s.alpha = unpackHalf2x16(background ? (endpoint.x & 0x3fffu) : primary.y).x;
        float NoV = dot(s.ns, s.wo);
        s.diffuse = hasDiffuse && (background == substituted);
        s.specular = !background && !isDeltaSpecular(s.alpha) && NoV > 1e-5;
        if (!s.diffuse && !s.specular) continue;
        s.viewDenominator = NoV + GGX_smithRoot(NoV, max(s.alpha, 1e-4));
        // Keep support for both channels even for almost-black materials.
        s.specShare = !s.specular ? 0.0 : !s.diffuse ? 1.0
            : clamp(uintBitsToFloat(endpoint.y), 0.05, 0.95);
        rtCurrentConeWidth = t * rtCurrentConeSpread;
        GuideInfo diffuseGuide = emptyGuideInfo();
        GuideInfo specGuide = emptyGuideInfo();
        if (s.diffuse) diffuseGuide = computeMaxEntGuide(xy, cam.frameId, s.ng, PATH_GUIDING_STRENGTH);
        if (s.specular) specGuide = computeSpecularMaxEntGuide(xy, s.ng, SPECULAR_PATH_GUIDING_STRENGTH);
        bool surfaceInWater = background ? diffuseInWater : (eyeMedium == 1u);
        if (!isDarkened) {
            vec3 wi, Li;
            float lightPdf;
            if (sampleDirectSun(s.position, s.ng, directSamplingNormal(s), lightDir,
                    surfaceInWater ? BLOCK_WATER : 0, rtBlueNoise2D(xy, 1u), wi, Li, lightPdf))
                addPrimaryDirect(s, diffuseGuide, specGuide, wi, Li, lightPdf,
                    directSpecularPdf(s, wi), diffuseLight, specLight);
        }
        #if defined(TERRAIN_LIGHT_BVH) && TERRAIN_DI_RIS_CANDIDATES > 0
        if (eyeMedium <= 1u && vltTerrainLightCount() != 0u)
            sampleJointTerrain(s, diffuseGuide, specGuide, surfaceInWater, diffuseLight, specLight);
        #endif
    }

    if (diffuseLight.maxEntY.w > 0.0) {
        MomentState gi = momentRead(readDiffuseLightRTRaw(xy));
        diffuseLight.maxEntY += gi.mean;
        diffuseLight.CoCg += gi.chroma;
        writeDiffuseLightRT(xy, diffuseLight, diffuseLight.maxEntY.w);
    }
    if (specLight.maxEntY.w > 0.0) {
        uvec4 words = reflectBuffer.data[addr(SPEC_N_LIGHT, xy)];
        SpecularMaxEnt gi = unpackSpecularMaxEnt(words.xyz);
        specLight.maxEntY += gi.maxEntY;
        specLight.CoCg += gi.CoCg;
        // Leave the actual reflection distance and virtual normal untouched.
        reflectBuffer.data[addr(SPEC_N_LIGHT, xy)] = uvec4(packSpecularMaxEnt(specLight), words.w);
    }
}
#endif
