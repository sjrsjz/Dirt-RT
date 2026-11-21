#ifndef DIRT_RT_LIB_RT_RAYTRACE_GUIDING_GLSL
#define DIRT_RT_LIB_RT_RAYTRACE_GUIDING_GLSL

// Reprojected incident-light proposals and their complete mixture PDFs.

// ===========================================================================
// MaxEnt Path Guiding
// ===========================================================================

GuideInfo makeScreenGuide(vec4 moment, float coverage, vec3 geometryNormal,
        float strengthMultiplier, float probabilityLimit) {
    float directionalLength = length(moment.xyz);
    if (!(moment.w > 0.0) || !(directionalLength > 1e-8)
            || any(isnan(moment)) || any(isinf(moment)))
        return emptyGuideInfo();

    float rho = directionalLength / max(moment.w, directionalLength);
    GuideInfo guide;
    guide.axis = moment.xyz / directionalLength;
    guide.kappa = min(rho, 0.999);
    guide.prob = min(strengthMultiplier * rho * coverage, probabilityLimit);
    guide.lowerMass = maxent_guiding_lower_mass(guide.kappa,
        dot(guide.axis, geometryNormal));
    guide.valid = guide.prob > 0.0;
    return guide;
}

GuideInfo computeMaxEntGuide(uvec2 pixel, uint currentFrameId,
        vec3 geometryNormal, float strengthMultiplier) {
    if (strengthMultiplier <= 0.0) return emptyGuideInfo();

    vec4 guideY;
    vec2 guideChroma;
    float validCoverage;
    if (!readDiffuseDenoisedReprojectionForFrame(pixel, currentFrameId,
            guideY, guideChroma, validCoverage))
        return emptyGuideInfo();
    return makeScreenGuide(guideY, validCoverage, geometryNormal,
        strengthMultiplier, 0.999);
}

// ray0 owns the current primary surface, the Vulkanite camera, and a barrier
// before continuation tracing. It therefore performs the surface-history
// reprojection once and publishes the result in the existing N4 scratch.
void prepareSpecularDenoisedSurfaceReprojection(uvec2 currentPixel,
        vec3 currentSurfacePosition, vec3 currentGeometryNormal,
        uint currentMaterialID, vec3 cameraDelta, float motionValid,
        mat4 historyViewProjection, mat4 currentViewProjection) {
    if (motionValid < 0.5) {
        writeMaxEntSpecularPreparedSurfaceDenoisedInvalid(currentPixel);
        return;
    }

    vec4 previousClip = historyViewProjection
        * vec4(currentSurfacePosition + cameraDelta, 1.0);
    if (previousClip.w <= 1e-8 || any(isnan(previousClip))
            || any(isinf(previousClip))) {
        writeMaxEntSpecularPreparedSurfaceDenoisedInvalid(currentPixel);
        return;
    }
    vec3 projected = previousClip.xyz / previousClip.w * 0.5 + 0.5;
    if (projected.z < 0.0 || projected.z > 1.0
            || any(lessThan(projected.xy, vec2(0.0)))
            || any(greaterThan(projected.xy, vec2(1.0)))) {
        writeMaxEntSpecularPreparedSurfaceDenoisedInvalid(currentPixel);
        return;
    }

    ivec2 size = ivec2(resolution_global);
    vec2 pixelPosition = projected.xy * vec2(size);
    ivec2 origin = ivec2(floor(pixelPosition));
    vec2 f = fract(pixelPosition);
    vec4 bilinear = vec4((1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    SpecularMaxEnt signalSum = emptySpecularMaxEnt();
    float sumWeight = 0.0;
    float depthThreshold = MAXENT_SPECULAR_TEMPORAL_DISOCCLUSION_THRESHOLD
        * max(length(currentSurfacePosition), 1.0);
    uint expectedMaterial = specularHistoryMaterialSignature(
        currentMaterialID);

    for (int i = 0; i < 4; ++i) {
        ivec2 p = origin + ivec2(i & 1, i >> 1);
        if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size)))
            continue;

        uvec2 historyPixel = uvec2(p);
        uvec4 geometryWords = reflectBuffer.data[
            addr(SPEC_N_HISTGEO, historyPixel)];
        uvec4 rawWords = reflectBuffer.data[
            addr(SPEC_N_HISTLIGHT, historyPixel)];
        float historyDistance = uintBitsToFloat(geometryWords.x);
        if (!(historyDistance > 0.0) || isinf(historyDistance)
                || !momentValid(momentRead(rawWords))) continue;

        vec3 historyNormal;
        uint historyMaterial;
        unpackMaxEntHistoryNormalMaterial(geometryWords.z,
            historyNormal, historyMaterial);
        if (historyMaterial != expectedMaterial
                || dot(currentGeometryNormal, historyNormal) <= 0.0)
            continue;

        vec3 historyWorld = prevRaytracingCamPos
            + decodeNormalU(geometryWords.y) * historyDistance;
        vec3 historyPosition = historyWorld - prevRaytracingCamPos;
        vec3 historyPositionCurrent = historyPosition - cameraDelta;
        if (abs(dot(historyPositionCurrent - currentSurfacePosition,
                currentGeometryNormal)) > depthThreshold)
            continue;

        vec4 currentClip = currentViewProjection
            * vec4(historyPositionCurrent, 1.0);
        if (currentClip.w <= 1e-8 || any(isnan(currentClip))
                || any(isinf(currentClip)))
            continue;
        vec2 currentHistoryPixel = (currentClip.xy / currentClip.w
            * 0.5 + 0.5) * vec2(size);
        if (any(greaterThan(abs(currentHistoryPixel - vec2(currentPixel)),
                vec2(MAXENT_SPECULAR_TEMPORAL_REPROJECTION_RADIUS + 1e-5))))
            continue;

        SpecularMaxEnt tap;
        if (!readMaxEntSpecularDenoisedHistory(historyPixel, tap))
            continue;

        float w = bilinear[i];
        signalSum.maxEntY += tap.maxEntY * w;
        signalSum.CoCg += tap.CoCg * w;
        sumWeight += w;
    }

    if (sumWeight <= 1e-6) {
        writeMaxEntSpecularPreparedSurfaceDenoisedInvalid(currentPixel);
        return;
    }
    float inverseWeight = 1.0 / sumWeight;
    signalSum.maxEntY *= inverseWeight;
    signalSum.CoCg *= inverseWeight;
    writeMaxEntSpecularPreparedSurfaceDenoised(currentPixel,
        signalSum, sumWeight);
}

GuideInfo computeSpecularMaxEntGuide(uvec2 pixel, vec3 geometryNormal,
        float strengthMultiplier) {
    SpecularMaxEnt signal;
    float validCoverage;
    if (strengthMultiplier <= 0.0
            || !readMaxEntSpecularPreparedSurfaceDenoised(
                pixel, signal, validCoverage))
        return emptyGuideInfo();
    return makeScreenGuide(signal.maxEntY, validCoverage, geometryNormal,
        strengthMultiplier, 0.75);
}

// For a direction in the geometric hemisphere, rejected spherical samples
// add beta * lowerMass to the probability of the native proposal.
float primaryGuideMixturePdf(GuideInfo guide, float basePdf, vec3 direction) {
    if (guide.prob <= 0.0) return basePdf;
    // Keep the native probability accurate for large guide probabilities.
    precise float baseProbability = 1.0 - guide.prob + guide.prob * guide.lowerMass;
    return baseProbability * basePdf
        + guide.prob * maxent_guiding_pdf(direction, guide.axis, guide.kappa);
}

// A below-surface guide draw switches to an independent native draw.
bool sampleScreenGuide(GuideInfo guide, vec3 geometryNormal, inout vec2 xi,
        out vec3 direction) {
    direction = geometryNormal;
    if (guide.prob <= 0.0 || getRandom() >= guide.prob) return false;
    direction = sample_maxent_guiding(guide.axis, guide.kappa, xi);
    if (dot(geometryNormal, direction) > 0.0) return true;
    float u = getRandom();
    float v = getRandom();
    xi = vec2(u, v);
    return false;
}

vec3 sampleDiffuseWithGuide(vec3 geometryNormal, vec3 shadingNormal,
        GuideInfo guide, vec2 xi, out float sampledPdf) {
    vec3 direction;
    if (!sampleScreenGuide(guide, geometryNormal, xi, direction)) {
#if EON_ENABLED
        // Incident moments cover the full geometric hemisphere.
        direction = SampleUniformHemisphere(geometryNormal, xi);
#else
        direction = SampleUniformHemisphere(shadingNormal, xi);
#endif
    }

    sampledPdf = 0.0;
    if (dot(geometryNormal, direction) <= 0.0) return direction;
#if !EON_ENABLED
    if (dot(shadingNormal, direction) <= 0.0) return direction;
#endif
    sampledPdf = primaryGuideMixturePdf(guide, 1.0 / (2.0 * PI), direction);
    return direction;
}

#endif // DIRT_RT_LIB_RT_RAYTRACE_GUIDING_GLSL
