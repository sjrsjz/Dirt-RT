#ifndef MAXENT_GATE_DENOISER_FILTER_GLSL
#define MAXENT_GATE_DENOISER_FILTER_GLSL

#include "/lib/lighting/denoiser/gate/constants.glsl"
#include "/lib/lighting/denoiser/spatial_filter_common.glsl"

#ifndef MAXENT_GATE_STAGE
#error "MAXENT_GATE_STAGE must be 0, 1, or 2"
#endif

// Unified diffuse/specular gate filter. CoCg.x is observation sigma for
// rejection; standardDeviation is the filtered gate estimator uncertainty.
// Its REBLUR-style 1/1/2 correlation model is isolated from the result
// denoiser.
struct DenoiserGateAccumulator {
    vec4 maxEntY;
    float observationVariance;
    float centerObservationSigma;
    float observationKnownWeight;
    DenoiserSpatialVarianceAccumulator uncertainty;
    float weight;
    float virtualDistance;
    float virtualWeight;
};

float denoiserGateCorrelation() {
#if MAXENT_GATE_STAGE == 0
    return MAXENT_GATE_PRE_OVERLAP_CORRELATION;
#elif MAXENT_GATE_STAGE == 1
    return MAXENT_GATE_BLUR_OVERLAP_CORRELATION;
#elif MAXENT_GATE_STAGE == 2
    return MAXENT_GATE_POST_OVERLAP_CORRELATION;
#else
#error "MAXENT_GATE_STAGE must be 0, 1, or 2"
#endif
}

DenoiserGateAccumulator denoiserGateBegin(
        DenoiserMaxEntSignal center) {
    DenoiserGateAccumulator accum;
    accum.maxEntY = center.maxEntY;
    accum.observationVariance = denoiserSigmaKnown(center.CoCg.x)
        ? center.CoCg.x * center.CoCg.x : 0.0;
    accum.centerObservationSigma = center.CoCg.y;
    accum.observationKnownWeight =
        denoiserSigmaKnown(center.CoCg.x) ? 1.0 : 0.0;
    accum.uncertainty = DenoiserSpatialVarianceAccumulator(
        0.0, 0.0, 0.0, 0.0);
    denoiserSpatialAccumulateVariance(
        accum.uncertainty, center.standardDeviation, 1.0);
    accum.weight = 1.0;
    accum.virtualDistance = center.virtualDistance;
    accum.virtualWeight = 1.0;
    return accum;
}

void denoiserGateAccumulate(inout DenoiserGateAccumulator accum,
        DenoiserMaxEntSignal neighbor, float weight,
        float virtualDistanceWeight) {
    accum.maxEntY += neighbor.maxEntY * weight;
    if (denoiserSigmaKnown(neighbor.CoCg.x)) {
        accum.observationVariance +=
            weight * neighbor.CoCg.x * neighbor.CoCg.x;
        accum.observationKnownWeight += weight;
    }
    denoiserSpatialAccumulateVariance(
        accum.uncertainty, neighbor.standardDeviation, weight);
    accum.weight += weight;
    accum.virtualDistance += neighbor.virtualDistance
        * virtualDistanceWeight;
    accum.virtualWeight += virtualDistanceWeight;
}

DenoiserMaxEntSignal denoiserGateResolve(
        DenoiserGateAccumulator accum) {
    float invWeight = 1.0 / accum.weight;
    DenoiserMaxEntSignal outputSignal;
    outputSignal.maxEntY = accum.maxEntY * invWeight;
    outputSignal.CoCg = accum.observationKnownWeight > 0.0
        ? vec2(sqrt(max(accum.observationVariance
            / accum.observationKnownWeight, 0.0)),
            accum.centerObservationSigma)
        : vec2(DENOISER_UNKNOWN_UNCERTAINTY,
            accum.centerObservationSigma);
    outputSignal.standardDeviation = denoiserResolveEstimatorSigma(
        DenoiserEstimatorVarianceAccumulator(
            accum.uncertainty.independentVariance,
            accum.uncertainty.weightedSigma,
            accum.uncertainty.knownWeight,
            accum.weight,
            accum.uncertainty.unknownSquaredWeight),
        denoiserGateCorrelation());
    outputSignal.virtualDistance = accum.virtualDistance
        / accum.virtualWeight;
    return denoiserSanitizeMaxEntSignal(outputSignal);
}

#endif // MAXENT_GATE_DENOISER_FILTER_GLSL
