#version 430 core

// Purpose: turn the three-stage independent-current gate estimate into one
// temporal response decision, commit the raw moments, and prepare the single
// main spatial stream.
// Reads: colortex5 gate current, reprojected raw history, current RT,
//        and reprojected filtered history.
// Writes: colorimg4 main input and the accepted diffuse raw history.
layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba32ui) uniform writeonly uimage2D colorimg4;

#define DIFFUSE_BUFFER
#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/lighting/denoiser/temporal_response.glsl"
#include "/lib/math/statistics.glsl"

uniform usampler2D colortex5;

void main() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(pixel, uvec2(resolution_global)))) return;
    ivec2 texel = ivec2(pixel);

    uvec4 gateWords = texelFetch(colortex5, texel, 0);
    vec3 currentPosition;
    float currentDistance;
    readDiffusePrimaryGeometry(pixel, currentPosition, currentDistance);
    if (currentDistance < 0.0 || !denoiserSpatialSignalWordsValid(gateWords)) {
        imageStore(colorimg4, texel, denoiserInvalidMaxEntSignalWords());
        diffuseBuffer.data[addr(DIF_N_HIST, pixel)] = uvec4(0u);
        diffuseBuffer.data[addr(DIF_N_SWAP, pixel)] = uvec4(0u);
        writeDiffuseHistGeoInvalid(pixel);
        debugWriteDiffuseNoiseOnlyCurrentWeight(pixel, -1.0);
        debugWriteDiffuseGateStateInvalid(pixel);
        return;
    }

    DenoiserMaxEntSignal gateCurrent = denoiserUnpackMaxEntSignal(gateWords);
    float observationSigma = denoiserGateObservationSigmaForRawEstimate(gateCurrent);

    MaxEntEncoding currentRaw;
    float currentRootMeanY2;
    readDiffuseLightRT(pixel, currentRaw, currentRootMeanY2);

    MaxEntEncoding reprojectedRaw;
    float historyEffectiveSamples, historyRootMeanY2;
    readDiffuseSwap(pixel, reprojectedRaw, historyEffectiveSamples,
        historyRootMeanY2);

    vec4 historyDenoisedMoment;
    vec2 historyDenoisedCoCg;
    float historyDenoisedSigma, historyDenoisedEffectiveSamples;
    float validCoverage;
    bool hasHistory = readDiffuseDenoisedReprojection(pixel,
        historyDenoisedMoment, historyDenoisedCoCg,
        historyDenoisedSigma, historyDenoisedEffectiveSamples, validCoverage)
        && statisticsValidEffectiveSampleCount(historyEffectiveSamples)
        && !any(isnan(reprojectedRaw.maxEntY))
        && !any(isinf(reprojectedRaw.maxEntY))
        && !any(isnan(reprojectedRaw.CoCg))
        && !any(isinf(reprojectedRaw.CoCg));

    float currentAlpha = 1.0;
    float noiseOnlyCurrentWeight = -1.0;
    if (hasHistory) {
        currentAlpha = maxentTemporalResponseAlpha(
            1.0 - clamp(validCoverage, 0.0, 1.0),
            gateCurrent.maxEntY, gateCurrent.standardDeviation,
            historyDenoisedMoment, historyDenoisedSigma,
            historyEffectiveSamples, noiseOnlyCurrentWeight);
    }
    debugWriteDiffuseNoiseOnlyCurrentWeight(pixel, noiseOnlyCurrentWeight);
    debugWriteDiffuseGateState(pixel, gateCurrent.maxEntY,
        gateCurrent.standardDeviation, currentAlpha);

    MaxEntEncoding committedRaw;
    float committedRootMeanY2;
    float committedEffectiveSamples;
    if (hasHistory) {
        committedRaw = mix_maxent(reprojectedRaw, currentRaw, currentAlpha);
        committedRootMeanY2 = sqrt(mix(
            historyRootMeanY2 * historyRootMeanY2,
            currentRootMeanY2 * currentRootMeanY2, currentAlpha));
        committedEffectiveSamples = statisticsKishUpdateEffectiveSampleCount(
            historyEffectiveSamples, currentAlpha);
    } else {
        committedRaw = currentRaw;
        committedRootMeanY2 = currentRootMeanY2;
        committedEffectiveSamples = 1.0;
    }

    DenoiserMaxEntSignal mainInput;
    mainInput.maxEntY = committedRaw.maxEntY;
    mainInput.CoCg = committedRaw.CoCg;
    mainInput.standardDeviation = denoiserSigmaKnown(observationSigma)
        ? observationSigma * inversesqrt(max(committedEffectiveSamples, 1.0))
        : DENOISER_UNKNOWN_UNCERTAINTY;
    mainInput.virtualDistance = currentDistance;
    imageStore(colorimg4, texel, denoiserPackMaxEntSignal(mainInput));

    writeDiffuseHist(pixel, committedRaw, committedEffectiveSamples,
        committedRootMeanY2);
    writeDiffuseHistGeo(pixel, currentPosition,
        readDiffuseGeometryNormal(pixel), committedEffectiveSamples);
    // Current-frame refraction consumes SWAP after the final resolve; until
    // then this record keeps the accepted raw metadata available to resolve.
    writeDiffuseSwap(pixel, committedRaw, committedEffectiveSamples,
        committedRootMeanY2);
}
