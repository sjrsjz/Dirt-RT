#ifndef MAXENT_RESULT_DENOISER_FILTER_GLSL
#define MAXENT_RESULT_DENOISER_FILTER_GLSL

#include "/lib/lighting/denoiser/result/constants.glsl"
#include "/lib/lighting/denoiser/spatial_filter_common.glsl"

// Unified diffuse/specular result filter. Its sigma is estimator uncertainty;
// its correlation model belongs only to the six-pass result chain.
struct DenoiserResultAccumulator {
    vec4 maxEntY;
    vec2 CoCg;
    DenoiserSpatialVarianceAccumulator uncertainty;
    float weight;
    float virtualDistance;
    float virtualWeight;
};

float denoiserResultCorrelationForStep(int stepRadius) {
    if (stepRadius <= 1)
        return MAXENT_RESULT_CORRELATION_STEP_1;
    if (stepRadius <= 2)
        return MAXENT_RESULT_CORRELATION_STEP_2;
    if (stepRadius <= 4)
        return MAXENT_RESULT_CORRELATION_STEP_4;
    if (stepRadius <= 8)
        return MAXENT_RESULT_CORRELATION_STEP_8;
    if (stepRadius <= 16)
        return MAXENT_RESULT_CORRELATION_STEP_16;
    return MAXENT_RESULT_CORRELATION_STEP_32;
}

DenoiserResultAccumulator denoiserResultBegin(
        DenoiserMaxEntSignal center) {
    DenoiserResultAccumulator accum;
    accum.maxEntY = center.maxEntY;
    accum.CoCg = center.CoCg;
    accum.uncertainty = DenoiserSpatialVarianceAccumulator(
        0.0, 0.0, 0.0, 0.0);
    denoiserSpatialAccumulateVariance(
        accum.uncertainty, center.standardDeviation, 1.0);
    accum.weight = 1.0;
    accum.virtualDistance = center.virtualDistance;
    accum.virtualWeight = 1.0;
    return accum;
}

void denoiserResultAccumulate(inout DenoiserResultAccumulator accum,
        DenoiserMaxEntSignal neighbor, float weight,
        float virtualDistanceWeight) {
    accum.maxEntY += neighbor.maxEntY * weight;
    accum.CoCg += neighbor.CoCg * weight;
    denoiserSpatialAccumulateVariance(
        accum.uncertainty, neighbor.standardDeviation, weight);
    accum.weight += weight;
    accum.virtualDistance += neighbor.virtualDistance
        * virtualDistanceWeight;
    accum.virtualWeight += virtualDistanceWeight;
}

DenoiserMaxEntSignal denoiserResultResolve(
        DenoiserResultAccumulator accum, int stepRadius) {
    float invWeight = 1.0 / accum.weight;
    DenoiserMaxEntSignal outputSignal;
    outputSignal.maxEntY = accum.maxEntY * invWeight;
    outputSignal.CoCg = accum.CoCg * invWeight;
    outputSignal.standardDeviation = denoiserResolveEstimatorSigma(
        DenoiserEstimatorVarianceAccumulator(
            accum.uncertainty.independentVariance,
            accum.uncertainty.weightedSigma,
            accum.uncertainty.knownWeight,
            accum.weight,
            accum.uncertainty.unknownSquaredWeight),
        denoiserResultCorrelationForStep(stepRadius));
    outputSignal.virtualDistance = accum.virtualDistance
        / accum.virtualWeight;
    return denoiserSanitizeMaxEntSignal(outputSignal);
}

#endif // MAXENT_RESULT_DENOISER_FILTER_GLSL
