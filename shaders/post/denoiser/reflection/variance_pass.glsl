// Purpose: estimate reflection V_mc and seed the independent-current gate.
// Dispatch: 16x16.
// Reads: staged temporal SSBO moments, colortex6 Raw RT and primary geometry.
// Ordinary mode reads colortex4 moments instead of the staged history.
// Writes: colortex3 geometry, colorimg4 gate seed (colorimg5 in ordinary mode).
// Persistent side effects: prepared specular Monte Carlo-variance diagnostic only.
// Invalid representation: negative standardDeviation in signal metadata and negative geometry distance.

layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba32ui) uniform writeonly uimage2D colorimg3;
#ifdef MAXENT_VARIANCE_GATE_PREPARE
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
#define DENOISER_VARIANCE_OUTPUT_IMAGE colorimg4
#else
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#define DENOISER_VARIANCE_OUTPUT_IMAGE colorimg5
#endif
uniform usampler2D colortex4;
uniform usampler2D colortex6;

#define REFLECT_BUFFER
#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/lighting/maxent.glsl"
#include "/lib/lighting/denoiser/variance_prepare.glsl"

uvec4 denoiserVarianceLoadPrimaryGeometryWords(ivec2 pixel) { return readPrimaryGeometryWords(uvec2(pixel)); }

DenoiserVarianceGeometry denoiserVarianceLoadGeometry(ivec2 pixel) {
    uvec4 words = denoiserVarianceLoadPrimaryGeometryWords(pixel);
    DenoiserVarianceGeometry geometry;
    float ggxAlpha = clamp(unpackHalf2x16(words.y).x, 0.0, 1.0);
    geometry.primaryRay = reconstructPrimaryRay(uvec2(pixel));
    vec3 geometryNormal = decodeNormalU(words.x);
    geometry.geometryNormal = geometryNormal;
    geometry.surfaceDistance = uintBitsToFloat(words.w);
    geometry.signalRoughness = sqrt(ggxAlpha);
    geometry.virtualScale = denoiserSpatialSpecularVirtualScale(geometry.primaryRay, geometryNormal, geometry.signalRoughness);
    geometry.valid = geometry.surfaceDistance >= 0.0 && !isnan(geometry.surfaceDistance) && !isinf(geometry.surfaceDistance);
    return geometry;
}

#ifdef MAXENT_VARIANCE_GATE_PREPARE
DenoiserVarianceSource denoiserVarianceLoadCurrentSource(ivec2 pixel) {
    uvec4 words = texelFetch(colortex6, pixel, 0);
    SpecularMaxEnt currentSignal = unpackSpecularMaxEnt(words.xyz);
    DenoiserVarianceSource source;
    source.maxEntY = currentSignal.maxEntY;
    source.CoCg = currentSignal.CoCg;
    source.rootMeanY2 = abs(currentSignal.maxEntY.w);
    source.historyEffectiveSamples = 1.0;
    source.hitDistance = max(unpackHalf2x16(words.w).x, 0.0);
    return source;
}
#endif

DenoiserVarianceSource denoiserVarianceLoadSource(ivec2 pixel) {
#ifdef MAXENT_VARIANCE_GATE_PREPARE
    MaxEntSpecularHistory history = readMaxEntSpecularHistory(uvec2(pixel));
    DenoiserVarianceSource source;
    source.maxEntY = history.signal.maxEntY;
    source.CoCg = history.signal.CoCg;
    source.rootMeanY2 = history.rootMeanY2;
    source.historyEffectiveSamples = history.historyEffectiveSamples;
    DenoiserVarianceSource current = denoiserVarianceLoadCurrentSource(pixel);
    source.hitDistance = current.hitDistance;
    bool historyValid = statisticsValidEffectiveSampleCount(
            source.historyEffectiveSamples)
        && denoiserVarianceMomentsValid(source.maxEntY, source.rootMeanY2);
    if (!historyValid) return current;
    // Add the independent current observation to the reprojected temporal
    // estimator. With beta=1/(1+N_eff), the Kish update below is exactly
    // N_eff' = N_eff + 1, so the moments and their finite-sample correction
    // describe the same estimator.
    float proposalAlpha = statisticsIncrementalCurrentWeight(
        source.historyEffectiveSamples);
    source.maxEntY = mix(source.maxEntY, current.maxEntY, proposalAlpha);
    source.CoCg = mix(source.CoCg, current.CoCg, proposalAlpha);
    source.rootMeanY2 = sqrt(mix(
        source.rootMeanY2 * source.rootMeanY2,
        current.rootMeanY2 * current.rootMeanY2, proposalAlpha));
    source.historyEffectiveSamples = statisticsKishUpdateEffectiveSampleCount(
        source.historyEffectiveSamples, proposalAlpha);
#else
    uvec4 words = texelFetch(colortex4, pixel, 0);
    SpecularMaxEnt signal = unpackSpecularMaxEnt(words.xyz);
    DenoiserVarianceSource source;
    source.maxEntY = signal.maxEntY;
    source.CoCg = signal.CoCg;
    vec2 rootMeanY2EffectiveSamples = unpackHalf2x16(words.w);
    source.rootMeanY2 = rootMeanY2EffectiveSamples.x;
    source.historyEffectiveSamples = rootMeanY2EffectiveSamples.y;
    source.hitDistance = max(unpackHalf2x16(
        texelFetch(colortex6, pixel, 0).w).x, 0.0);
#endif
    return source;
}

void denoiserVarianceStorePrepared(ivec2 pixel, DenoiserMaxEntSignal signal,
        uvec4 primaryGeometryWords, DenoiserVarianceGeometry geometry, float effectiveSamples) {
    imageStore(colorimg3, pixel, denoiserVariancePackSpatialGeometry(primaryGeometryWords, geometry, effectiveSamples));
    imageStore(DENOISER_VARIANCE_OUTPUT_IMAGE, pixel, denoiserPackMaxEntSignal(signal));
}

void denoiserVarianceStoreInvalid(ivec2 pixel) {
    uvec4 invalidSignal = denoiserInvalidMaxEntSignalWords();
    imageStore(colorimg3, pixel, uvec4(floatBitsToUint(-1.0), 0u, 0u, 0u));
    imageStore(DENOISER_VARIANCE_OUTPUT_IMAGE, pixel, invalidSignal);
    denoiserVarianceDebugWrite(pixel, -1.0);
}

void denoiserVarianceDebugWrite(ivec2 pixel, float standardDeviation) {
#if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_PREPARED_MONTE_CARLO_VARIANCE
    debugWriteSpecularPreparedMonteCarloStandardDeviation(uvec2(pixel), standardDeviation);
#endif
}

void main() { denoiserVariancePrepare(); }
