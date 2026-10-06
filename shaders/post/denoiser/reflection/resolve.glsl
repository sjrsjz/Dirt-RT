#version 430 core

// Purpose: publish the final reflection spatial estimate. Raw temporal state
// was committed by gate_resolve.glsl before the main six-pass filter.
layout(local_size_x = 16, local_size_y = 16) in;

#define REFLECT_BUFFER
#include "/post/denoiser/reflection/common.glsl"
#include "/lib/lighting/denoiser/signal.glsl"
#include "/lib/lighting/denoiser/virtual_projection.glsl"

uniform usampler2D colortex5;

void main() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(pixel, resolution_global))) return;

    uvec4 filteredWords = texelFetch(colortex5, ivec2(pixel), 0);
    MaxEntGeometry geometry = maxentLoadGeometry(pixel);
    MaxEntSpecularHistory committed = readMaxEntSpecularHistory(pixel);
    if (!geometry.valid || !denoiserSpatialSignalWordsValid(filteredWords)
            || !statisticsValidEffectiveSampleCount(
                committed.historyEffectiveSamples)) {
        debugWriteSpecularTemporalStateInvalid(pixel);
        reflectBuffer.data[addr(SPEC_N_HISTGEO, pixel)] = uvec4(0u);
        reflectBuffer.data[addr(SPEC_N_HISTLIGHT, pixel)] = uvec4(0u);
        writeMaxEntSpecularDenoisedHistoryInvalid(pixel);
        writeReflMaxEnt(pixel, emptySpecularMaxEnt(), 0.0, 0.0);
        return;
    }

    DenoiserMaxEntSignal filteredSignal =
        denoiserUnpackMaxEntSignal(filteredWords);
    SpecularMaxEnt filtered;
    filtered.maxEntY = filteredSignal.maxEntY;
    filtered.CoCg = filteredSignal.CoCg;
    writeMaxEntSpecularDenoisedHistory(pixel, filtered,
        filteredSignal.standardDeviation, 1.0);

    vec3 primaryRay = reconstructPrimaryRay(pixel);
    float virtualScale = denoiserSpatialSpecularVirtualScale(primaryRay,
        geometry.normal, geometry.roughness);
    float resolvedVirtualDistance = geometry.distance
        + virtualScale * committed.hitDistance;
    writeReflMaxEnt(pixel, filtered, resolvedVirtualDistance, 1.0);
}
