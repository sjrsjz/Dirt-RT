#ifndef MAXENT_DENOISER_SPATIAL_FILTER_COMMON_GLSL
#define MAXENT_DENOISER_SPATIAL_FILTER_COMMON_GLSL

#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/lighting/denoiser/light_difference.glsl"
#include "/lib/lighting/denoiser/geometry.glsl"
#include "/lib/lighting/denoiser/virtual_projection.glsl"
#include "/lib/math/statistics.glsl"

// Mechanics shared by both filters. This file contains no gate/result policy
// and never selects a correlation model.
struct DenoiserSpatialVarianceAccumulator {
    float independentVariance;
    float weightedSigma;
    float knownWeight;
    float unknownSquaredWeight;
};

void denoiserSpatialAccumulateVariance(
        inout DenoiserSpatialVarianceAccumulator variance,
        float sigma, float weight) {
    if (sigma >= 0.0) {
        float weightedSigma = weight * sigma;
        variance.independentVariance += weightedSigma * weightedSigma;
        variance.weightedSigma += weightedSigma;
        variance.knownWeight += weight;
    } else {
        variance.unknownSquaredWeight += weight * weight;
    }
}

vec3 denoiserSpatialVirtualWorldPosition(
        vec3 primaryRay, float virtualDistance) {
    return primaryRay * virtualDistance;
}

float denoiserSpatialVirtualRejectionScale(
        float centerGgxAlpha, float centerVirtualDistance) {
    if (centerVirtualDistance <= 0.0) return 0.0;
    float planeTolerance = float(MAXENT_SPATIAL_PLANE_DISTANCE_TOLERANCE);
    return (1.0 - centerGgxAlpha)
        / max(planeTolerance * centerVirtualDistance, 1e-5);
}

vec3 denoiserSpatialVirtualNormal(
        vec3 tangentX, vec3 tangentY, vec3 fallback) {
    return denoiserSpatialSafeDirection(cross(tangentX, tangentY), fallback);
}

float denoiserSpatialVirtualPlaneDepthExponent(
        vec3 centerVirtualPosition, vec3 centerVirtualNormal,
        vec3 samplePrimaryRay, float sampleVirtualDistance,
        float virtualRejectionScale) {
    vec3 sampleVirtualPosition = denoiserSpatialVirtualWorldPosition(
        samplePrimaryRay, sampleVirtualDistance);
    vec3 virtualDelta = sampleVirtualPosition - centerVirtualPosition;
    return virtualRejectionScale
        * abs(dot(centerVirtualNormal, virtualDelta));
}

float denoiserSpatialFilterWeight(float lightDistanceSq,
        DenoiserMaxEntSignal sampleSignal,
        float centerRejectionSigma, float sampleRejectionSigma,
        vec3 samplePrimaryRay, float surfaceGeometryExponent,
        float kernelWeight, float phiLuminance,
        float virtualDistanceAlpha, vec3 centerVirtualPosition,
        vec3 centerVirtualNormal, float virtualRejectionScale,
        out float virtualDistanceWeight) {
    float signalExponent = surfaceGeometryExponent;
    signalExponent += denoiserSpatialVirtualPlaneDepthExponent(
        centerVirtualPosition, centerVirtualNormal, samplePrimaryRay,
        sampleSignal.virtualDistance, virtualRejectionScale);
    if (centerRejectionSigma >= 0.0 && sampleRejectionSigma >= 0.0) {
        float differenceVariance =
            centerRejectionSigma * centerRejectionSigma
            + sampleRejectionSigma * sampleRejectionSigma;
        signalExponent += phiLuminance
            * sqrt(lightDistanceSq / max(differenceVariance, 1e-20));
    }
    virtualDistanceWeight = kernelWeight * virtualDistanceAlpha
        * exp(-surfaceGeometryExponent / max(virtualDistanceAlpha, 1e-5));
    return kernelWeight * exp(-signalExponent);
}

#endif // MAXENT_DENOISER_SPATIAL_FILTER_COMMON_GLSL
