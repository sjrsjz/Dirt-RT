#ifndef MAXENT_DENOISER_TEMPORAL_RESPONSE_GLSL
#define MAXENT_DENOISER_TEMPORAL_RESPONSE_GLSL

#include "/lib/lighting/denoiser/internal_constants.glsl"
#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/lighting/denoiser/light_difference.glsl"
#include "/lib/math/statistics.glsl"

// The denoiser mean remains the linear state m=(E[R u],E[R]). Differences use
// its 2x2 PSD Bures geometry. Variance preparation uses the alpha=1 g^-3 family
// only as an explicit closure for missing R^2-weighted angular moments;
// lighting reconstruction remains independent of this filtering policy.
// These functions define the shared diffuse/specular temporal response.

float maxentTemporalAccumulationAlpha(float alphaFloor, float historyEffectiveSamples) {
    alphaFloor = isnan(alphaFloor) || isinf(alphaFloor)
        ? 1.0 : clamp(alphaFloor, 0.0, 1.0);
    if (!statisticsValidEffectiveSampleCount(historyEffectiveSamples)) return 1.0;
    // Kish accumulation supplies the noise-only update rate. Geometry
    // reprojection may only raise it.
    return max(alphaFloor,
        statisticsIncrementalCurrentWeight(historyEffectiveSamples));
}

// Compare the independently filtered current-frame estimator C_G with the
// reprojected final filtered history H. Both sigmas already describe their
// estimator variances in the same local light metric. Under the explicit
// current/history independence assumption,
//
//     V_delta = V_G + V_H.
//
// The same continuous variance-normalized response as the previous gate is
// retained. No hypothesis-test threshold, observed-difference variance,
// intrinsic variance, or endpoint covariance term is introduced here.

float maxentTemporalResponseAlpha(float alphaFloor,
        vec4 currentMoment, float currentEstimatorStandardDeviation,
        vec4 historyMoment, float historyEstimatorStandardDeviation,
        float temporalHistoryEffectiveSamples,
        out float noiseOnlyCurrentWeight) {
    float beta = maxentTemporalAccumulationAlpha(alphaFloor, temporalHistoryEffectiveSamples);
    noiseOnlyCurrentWeight = beta;
    // Make the disabled response an exact identity. This bypasses every gate
    // statistic, including unknown sigma and light-distance evaluation.
    if (!(MAXENT_TEMPORAL_RESPONSE_DISTANCE_SCALE > 0.0)) return beta;
    if (!denoiserSigmaKnown(currentEstimatorStandardDeviation)
            || !denoiserSigmaKnown(historyEstimatorStandardDeviation))
        return beta;
    if (any(isnan(currentMoment))
            || any(isinf(currentMoment))
            || any(isnan(historyMoment)) || any(isinf(historyMoment))
            || !statisticsValidEffectiveSampleCount(temporalHistoryEffectiveSamples))
        return beta;

    float currentVariance = currentEstimatorStandardDeviation * currentEstimatorStandardDeviation;
    float historyVariance = historyEstimatorStandardDeviation * historyEstimatorStandardDeviation;
    float differenceVariance = currentVariance + historyVariance;
    float distanceSq = maxentLightSampleDistanceSq(currentMoment, historyMoment);
    float scaledDistance = MAXENT_TEMPORAL_RESPONSE_DISTANCE_SCALE * distanceSq;
    float responseDenominator = differenceVariance + scaledDistance;
    float responseAlpha = responseDenominator > 0.0
        ? mix(1.0, beta, differenceVariance / responseDenominator)
        : beta;
    return 1.0;//clamp(responseAlpha, beta, 1.0);
}

#endif // MAXENT_DENOISER_TEMPORAL_RESPONSE_GLSL
