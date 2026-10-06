#ifndef MAXENT_DENOISER_VARIANCE_PREPARE_GLSL
#define MAXENT_DENOISER_VARIANCE_PREPARE_GLSL

#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/lighting/denoiser/variance_model.glsl"
#include "/lib/lighting/denoiser/virtual_projection.glsl"
#include "/lib/math/statistics.glsl"

// Domain-neutral variance-preparation algorithm shared by diffuse and reflection.
//
// Source signal:
//   maxEntY      = (E[Y * direction], E[Y])
//   CoCg         = chroma paired with E[Y]
//   rootMeanY2   = temporal root second moment sqrt(E[Y^2])
//   historyEffectiveSamples = Kish effective temporal sample count N_eff
//
// Outputs are returned through the including domain adapter. In ordinary mode,
// standardDeviation stores sqrt(local Bures estimator variance): observation
// variance divided by the center temporal N_eff. Gate preparation estimates
// V_mc from the temporal raw-moment estimator after adding the current sample,
// then emits independent Raw RT with its observation sigma (N_eff=1); resolve
// divides that preserved observation scale by the accepted temporal N_eff.
// The stored
// E[Y^2] supplies the radial term; the alpha=1 g^-3 joint closure supplies the
// otherwise unidentified R^2-weighted angular moments. The resulting scalar is
// matched to maxentLightSampleDistanceSq and remains finite at kappa=0 and 1.
//
// Known per-pixel temporal observation variances are reconstructed in space;
// different pixels' mean lighting is never counted as temporal noise. If the
// entire accepted neighborhood lacks a known variance, the short-history
// fallback first reconstructs the linear temporal fields
// E[Y u], E[Y], and E[Y^2] in space and only then evaluates the closure. This
// order uses between-pixel directional spread as a warmup proxy only.
// Kish N_eff is reconstructed separately from the same weights and applies the
// finite-sample correction. The signal's upper metadata half stores constructed
// radial virtual distance, not reflection hit distance.

struct DenoiserVarianceSource {
    vec4 maxEntY;
    vec2 CoCg;
    float rootMeanY2;
    float historyEffectiveSamples;
    float hitDistance;
};

struct DenoiserVarianceGeometry {
    vec3 geometryNormal;
    vec3 primaryRay;
    float surfaceDistance;
    float virtualScale;
    float signalRoughness;
    bool valid;
};

DenoiserVarianceSource denoiserVarianceEmptySource() {
    DenoiserVarianceSource source;
    source.maxEntY = vec4(0.0);
    source.CoCg = vec2(0.0);
    source.rootMeanY2 = 0.0;
    source.historyEffectiveSamples = 1.0;
    source.hitDistance = 0.0;
    return source;
}

uvec4 denoiserVariancePackSpatialGeometry(uvec4 primaryWords, DenoiserVarianceGeometry geometry, float effectiveSamples) {
    uint packedRoughnessSamples = packHalf2x16(vec2(geometry.signalRoughness, effectiveSamples));
    return uvec4(primaryWords.w, encodeNormalU(geometry.geometryNormal), 0u,
        packedRoughnessSamples);
}

// Required adapter callbacks. Raw storage and image bindings remain outside this file.
uvec4 denoiserVarianceLoadPrimaryGeometryWords(ivec2 pixel);
DenoiserVarianceGeometry denoiserVarianceLoadGeometry(ivec2 pixel);
DenoiserVarianceSource denoiserVarianceLoadSource(ivec2 pixel);
#ifdef MAXENT_VARIANCE_GATE_PREPARE
DenoiserVarianceSource denoiserVarianceLoadCurrentSource(ivec2 pixel);
#endif
void denoiserVarianceStorePrepared(ivec2 pixel, DenoiserMaxEntSignal signal,
        uvec4 primaryGeometryWords, DenoiserVarianceGeometry geometry, float effectiveSamples);
void denoiserVarianceStoreInvalid(ivec2 pixel);
void denoiserVarianceDebugWrite(ivec2 pixel, float standardDeviation);

float denoiserVarianceSanitizeNonnegative(float value) {
    return isnan(value) || isinf(value) ? 0.0 : max(value, 0.0);
}

vec4 denoiserVarianceFiniteMean(vec4 meanState) {
    return any(isnan(meanState)) || any(isinf(meanState)) ? vec4(0.0) : meanState;
}

DenoiserVarianceSource denoiserVarianceSanitizeSource(DenoiserVarianceSource source) {
    bool momentsValid = denoiserVarianceMomentsValid(source.maxEntY, source.rootMeanY2)
        && statisticsValidEffectiveSampleCount(source.historyEffectiveSamples);
    source.maxEntY = denoiserVarianceFiniteMean(source.maxEntY);
    if (any(isnan(source.CoCg)) || any(isinf(source.CoCg))) source.CoCg = vec2(0.0);
    if (!momentsValid) source.rootMeanY2 = DENOISER_UNKNOWN_UNCERTAINTY;
    if (!statisticsValidEffectiveSampleCount(source.historyEffectiveSamples))
        source.historyEffectiveSamples = 1.0;
    source.hitDistance = clamp(denoiserVarianceSanitizeNonnegative(source.hitDistance),
            0.0, DENOISER_SPATIAL_FP16_MAX);
    return source;
}

#include "/lib/lighting/denoiser/variance_tile.glsl"

void denoiserVariancePrepare() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    uvec2 localPixel = gl_LocalInvocationID.xy;
    uint lane = gl_LocalInvocationIndex;
    ivec2 imageSize = ivec2(resolution_global);
    ivec2 imageMax = imageSize - 1;
    float spatialOnlySamples = MAXENT_VARIANCE_SPATIAL_ONLY_SAMPLES;
    float varianceTransitionEnd = spatialOnlySamples + max(MAXENT_VARIANCE_TRANSITION_SAMPLES, 1e-3);

    uint centerX = localPixel.x + MAXENT_VARIANCE_HALO;
    uint centerY = localPixel.y + MAXENT_VARIANCE_HALO;
    uint centerIndex = centerY * MAXENT_VARIANCE_SHARED_WIDTH + centerX;
    ivec2 centerPixel = ivec2(pixel);
    ivec2 clampedCenter = clamp(centerPixel, ivec2(0), imageMax);
    bool centerInBounds = all(equal(centerPixel, clampedCenter));
    uvec4 centerGeometryWords = denoiserVarianceLoadPrimaryGeometryWords(clampedCenter);
    DenoiserVarianceGeometry centerGeometry = denoiserVarianceLoadGeometry(clampedCenter);
    bool centerValid = centerInBounds && centerGeometry.valid;
    float surfaceRejectionScale = denoiserSpatialDistanceRejectionScale(
            centerGeometry.surfaceDistance, float(imageSize.y));
    float centerPlaneOffset = centerGeometry.surfaceDistance
            * dot(centerGeometry.geometryNormal, centerGeometry.primaryRay);
    DenoiserVarianceSource centerSource = centerValid
        ? denoiserVarianceLoadSource(clampedCenter) : denoiserVarianceEmptySource();
    centerSource = denoiserVarianceSanitizeSource(centerSource);
    denoiserVarianceWriteTile(centerIndex, centerGeometry, centerSource, centerValid);

    // Interior invocations publish their temporal moment states; cooperative
    // loads only have to fill the three-pixel halo.
    ivec2 tileOrigin = ivec2(gl_WorkGroupID.xy * MAXENT_VARIANCE_TILE_SIZE) - ivec2(MAXENT_VARIANCE_HALO);
    for (uint index = lane; index < MAXENT_VARIANCE_SHARED_AREA; index += MAXENT_VARIANCE_TILE_SIZE * MAXENT_VARIANCE_TILE_SIZE) {
        uint tileX = index % MAXENT_VARIANCE_SHARED_WIDTH;
        uint tileY = index / MAXENT_VARIANCE_SHARED_WIDTH;
        bool interior = tileX >= MAXENT_VARIANCE_HALO && tileX < MAXENT_VARIANCE_HALO + MAXENT_VARIANCE_TILE_SIZE
            && tileY >= MAXENT_VARIANCE_HALO && tileY < MAXENT_VARIANCE_HALO + MAXENT_VARIANCE_TILE_SIZE;
        if (!interior) denoiserVarianceLoadTile(index, tileOrigin + ivec2(tileX, tileY), imageMax);
    }
    barrier();

    float preparedMonteCarloVariance = DENOISER_UNKNOWN_UNCERTAINTY;
    if (centerValid) {
        float spatialVariance = denoiserVariancePreparedSpatialMonteCarloVariance(
            centerX, centerY, centerGeometry, centerPlaneOffset, surfaceRejectionScale);
        float temporalVariance = denoiserMonteCarloVarianceFromTemporalMoments(
            centerSource.maxEntY, centerSource.rootMeanY2, centerSource.historyEffectiveSamples);
        float temporalTrust = smoothstep(spatialOnlySamples, varianceTransitionEnd, centerSource.historyEffectiveSamples);
        bool spatialKnown = denoiserVarianceKnown(spatialVariance);
        bool temporalKnown = denoiserVarianceKnown(temporalVariance);
#ifdef MAXENT_VARIANCE_GATE_PREPARE
        // Pool known per-pixel V_mc after each donor's temporal finite-sample
        // correction. Only neighborhoods without known donors use the pooled
        // raw-moment warmup proxy. Fall back to the center's temporal estimate
        // when both spatial estimates are unknown.
        preparedMonteCarloVariance = spatialKnown
            ? spatialVariance : temporalVariance;
#else
        preparedMonteCarloVariance = spatialKnown && temporalKnown
            ? mix(spatialVariance, temporalVariance, temporalTrust)
            : (spatialKnown ? spatialVariance : temporalVariance);
#endif
    }

    if (!centerInBounds) return;
    if (!centerValid) {
        denoiserVarianceStoreInvalid(centerPixel);
        return;
    }

    DenoiserMaxEntSignal outputSignal;
#ifdef MAXENT_VARIANCE_GATE_PREPARE
    // The gate filters an independent current-frame RT estimator. V_mc comes
    // from temporal raw moments; its light rejection uses observation variance
    // (the N_eff=1 case), while sigma is propagated separately as the
    // uncertainty of the spatial estimator.
    // CoCg.x carries sqrt(V_mc); the gate filters V_mc with its own accepted
    // weights without converting it to estimator variance.
    DenoiserVarianceSource currentSource = denoiserVarianceSanitizeSource(
        denoiserVarianceLoadCurrentSource(clampedCenter));
    float observationSigma = denoiserVarianceToSigma(preparedMonteCarloVariance);
    outputSignal.maxEntY = currentSource.maxEntY;
    // x is filtered by the gate for its N=1 rejection scale; y preserves the
    // unfiltered center observation sigma for temporal variance propagation.
    outputSignal.CoCg = vec2(observationSigma, observationSigma);
    outputSignal.standardDeviation = observationSigma;
    outputSignal.virtualDistance = centerGeometry.surfaceDistance
        + centerGeometry.virtualScale * currentSource.hitDistance;
    float outputEffectiveSamples = 1.0;
#else
    // Convert the chosen observation variance exactly once using the center's
    // temporal count, independently of the spatial reconstruction weights.
    float standardDeviation = denoiserVarianceKnown(preparedMonteCarloVariance)
        ? denoiserVarianceToSigma(preparedMonteCarloVariance
            / max(centerSource.historyEffectiveSamples, 1.0))
        : DENOISER_UNKNOWN_UNCERTAINTY;
    outputSignal.maxEntY = centerSource.maxEntY;
    outputSignal.CoCg = centerSource.CoCg;
    outputSignal.standardDeviation = standardDeviation;
    outputSignal.virtualDistance = centerGeometry.surfaceDistance
        + centerGeometry.virtualScale * centerSource.hitDistance;
    float outputEffectiveSamples = centerSource.historyEffectiveSamples;
#endif

    denoiserVarianceDebugWrite(centerPixel, outputSignal.standardDeviation);
    denoiserVarianceStorePrepared(centerPixel, outputSignal, centerGeometryWords,
        centerGeometry, outputEffectiveSamples);
}

#endif // MAXENT_DENOISER_VARIANCE_PREPARE_GLSL
