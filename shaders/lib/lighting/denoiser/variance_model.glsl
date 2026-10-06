#ifndef MAXENT_DENOISER_VARIANCE_MODEL_GLSL
#define MAXENT_DENOISER_VARIANCE_MODEL_GLSL

#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/math/statistics.glsl"

// Scalar observation-variance closure matched to
// maxentLightSampleDistanceSq(). It consumes linear temporal moments and
// returns V_mc. Consumers divide by estimator N_eff exactly once.
bool denoiserVarianceMomentsValid(vec4 m, float rms) {
    if (any(isnan(m)) || any(isinf(m)) || !(m.w >= 0.0)
            || !(rms >= 0.0) || isnan(rms) || isinf(rms)
            || rms > DENOISER_SPATIAL_FP16_MAX
            || any(greaterThan(abs(m), vec4(DENOISER_SPATIAL_FP16_MAX)))) return false;
    if (m.w == 0.0) return rms == 0.0 && all(equal(m.xyz, vec3(0.0)));
    float tolerance = max(0.002 * m.w, 1.1920928955078125e-7);
    return rms + tolerance >= m.w && length(m.xyz) <= m.w + tolerance;
}

float denoiserVarianceBiasedBuresG3Moment(vec4 meanState,
        float rootMeanY2) {
    if (!denoiserVarianceMomentsValid(meanState, rootMeanY2))
        return DENOISER_UNKNOWN_UNCERTAINTY;
    float meanY = max(meanState.w, 0.0);
    if (meanY == 0.0) return 0.0;

    rootMeanY2 = max(rootMeanY2, meanY);
    float meanY2 = rootMeanY2 * rootMeanY2;
    float kappaSquared = clamp(dot(meanState.xyz, meanState.xyz)
        / (meanY * meanY), 0.0, 1.0);
    float radialVariance = (rootMeanY2 - meanY)
        * (rootMeanY2 + meanY);
    float angularScale = 3.0 * (1.0 - kappaSquared)
        / (3.0 + kappaSquared);
    return (radialVariance + angularScale * meanY2)
        / (4.0 * meanY);
}

float denoiserMonteCarloVarianceFromTemporalMoments(vec4 meanState,
        float rootMeanY2, float historyEffectiveSamples) {
    float biased = denoiserVarianceBiasedBuresG3Moment(
        meanState, rootMeanY2);
    if (!denoiserVarianceKnown(biased)
            || !statisticsValidEffectiveSampleCount(historyEffectiveSamples))
        return DENOISER_UNKNOWN_UNCERTAINTY;
    if (historyEffectiveSamples <= 1.0)
        return meanState.w == 0.0 && rootMeanY2 == 0.0
            ? 0.0 : DENOISER_UNKNOWN_UNCERTAINTY;
    float variance = statisticsObservationVarianceFromBiasedCentralMoment(
        biased, historyEffectiveSamples);
    return denoiserVarianceKnown(variance)
        ? variance : DENOISER_UNKNOWN_UNCERTAINTY;
}

#endif // MAXENT_DENOISER_VARIANCE_MODEL_GLSL
