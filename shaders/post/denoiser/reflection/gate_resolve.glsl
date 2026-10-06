#version 430 core

// Purpose: resolve the three-stage independent-current gate, commit reflection
// raw temporal moments, and prepare the single main spatial stream.
layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba32ui) uniform writeonly uimage2D colorimg5;

#define REFLECT_BUFFER
#include "/post/denoiser/reflection/common.glsl"
#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/lighting/denoiser/virtual_projection.glsl"
#include "/lib/lighting/denoiser/temporal_response.glsl"

uniform usampler2D colortex4;
uniform usampler2D colortex6;

void main() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(pixel, resolution_global))) return;
    ivec2 texel = ivec2(pixel);

    MaxEntGeometry geometry = maxentLoadGeometry(pixel);
    uvec4 gateWords = texelFetch(colortex4, texel, 0);
    if (!geometry.valid || !denoiserSpatialSignalWordsValid(gateWords)) {
        imageStore(colorimg5, texel, denoiserInvalidMaxEntSignalWords());
        reflectBuffer.data[addr(SPEC_N_HISTGEO, pixel)] = uvec4(0u);
        reflectBuffer.data[addr(SPEC_N_HISTLIGHT, pixel)] = uvec4(0u);
        debugWriteSpecularNoiseOnlyCurrentWeight(pixel, -1.0);
        debugWriteSpecularGateStateInvalid(pixel);
        debugWriteSpecularTemporalStateInvalid(pixel);
        return;
    }

    DenoiserMaxEntSignal gateCurrent = denoiserUnpackMaxEntSignal(gateWords);
    float observationSigma = denoiserGateObservationSigmaForRawEstimate(gateCurrent);
    MaxEntSpecularInput noisy = maxentUnpackSpecularInput(
        texelFetch(colortex6, texel, 0));
    MaxEntSpecularHistory reprojected = readMaxEntSpecularHistory(pixel);

    SpecularMaxEnt historyDenoised = emptySpecularMaxEnt();
    float historyDenoisedSigma = DENOISER_UNKNOWN_UNCERTAINTY;
    float historyDenoisedEffectiveSamples = 0.0;
    float reprojectionAlphaFloor = 1.0;
    float currentTrackingHitDistance = noisy.hitDistance;
    bool hasHistory = statisticsValidEffectiveSampleCount(
            reprojected.historyEffectiveSamples)
        && readMaxEntSpecularDenoisedReprojection(pixel, historyDenoised,
            historyDenoisedSigma, historyDenoisedEffectiveSamples,
            reprojectionAlphaFloor, currentTrackingHitDistance);

    float currentAlpha = 1.0;
    float noiseOnlyCurrentWeight = -1.0;
    if (hasHistory) {
        currentAlpha = maxentTemporalResponseAlpha(
            reprojectionAlphaFloor,
            gateCurrent.maxEntY, gateCurrent.standardDeviation,
            historyDenoised.maxEntY, historyDenoisedSigma,
            reprojected.historyEffectiveSamples, noiseOnlyCurrentWeight);
    }
    debugWriteSpecularNoiseOnlyCurrentWeight(pixel, noiseOnlyCurrentWeight);
    debugWriteSpecularGateState(pixel, gateCurrent.maxEntY,
        gateCurrent.standardDeviation, currentAlpha);

    MaxEntSpecularHistory committed;
    committed.surfacePosition = geometry.position;
    committed.geometryNormal = geometry.normal;
    committed.roughness = geometry.roughness;
    committed.materialID = maxentReflectionHistoryMaterialID(geometry.materialID);
    committed.hitDistance = currentTrackingHitDistance;
    if (hasHistory) {
        committed.signal = maxentMixMaxEnt(reprojected.signal,
            noisy.signal, currentAlpha);
        committed.rootMeanY2 = sqrt(mix(
            reprojected.rootMeanY2 * reprojected.rootMeanY2,
            noisy.signal.maxEntY.w * noisy.signal.maxEntY.w,
            currentAlpha));
        committed.historyEffectiveSamples =
            statisticsKishUpdateEffectiveSampleCount(
                reprojected.historyEffectiveSamples, currentAlpha);
    } else {
        committed.signal = noisy.signal;
        committed.rootMeanY2 = abs(noisy.signal.maxEntY.w);
        committed.historyEffectiveSamples = 1.0;
        committed.hitDistance = noisy.hitDistance;
    }
    writeMaxEntSpecularTemporalHistory(pixel, committed);
    debugWriteSpecularTemporalState(pixel, packSpecularMaxEnt(committed.signal),
        committed.hitDistance, 1.0 - currentAlpha);

    DenoiserMaxEntSignal mainInput;
    mainInput.maxEntY = committed.signal.maxEntY;
    mainInput.CoCg = committed.signal.CoCg;
    mainInput.standardDeviation = denoiserSigmaKnown(observationSigma)
        ? observationSigma * inversesqrt(max(
            committed.historyEffectiveSamples, 1.0))
        : DENOISER_UNKNOWN_UNCERTAINTY;
    vec3 primaryRay = reconstructPrimaryRay(pixel);
    float virtualScale = denoiserSpatialSpecularVirtualScale(primaryRay,
        geometry.normal, geometry.roughness);
    mainInput.virtualDistance = geometry.distance
        + virtualScale * committed.hitDistance;
    imageStore(colorimg5, texel, denoiserPackMaxEntSignal(mainInput));
}
