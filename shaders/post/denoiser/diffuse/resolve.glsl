#version 430 core
// Purpose: publish the final diffuse spatial estimate. The gate-resolve pass
// has already committed raw moments with the same temporal alpha.
layout(local_size_x = 16, local_size_y = 16) in;
#define DIFFUSE_BUFFER

#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/lighting/denoiser/signal.glsl"

uniform usampler2D colortex4;

void main() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(pixel, uvec2(resolution_global)))) return;
    ivec2 texel = ivec2(pixel);
    uvec4 filteredWords = texelFetch(colortex4, texel, 0);
    if (!denoiserSpatialSignalWordsValid(filteredWords)) {
        writeDiffuseDenoisedCurrentRaw(pixel, filteredWords);
        diffuseBuffer.data[addr(DIF_N_HIST, pixel)] = uvec4(0u);
        diffuseBuffer.data[addr(DIF_N_SWAP, pixel)] = uvec4(0u);
        writeDiffuseHistGeoInvalid(pixel);
        return;
    }

    DenoiserMaxEntSignal filtered = denoiserUnpackMaxEntSignal(filteredWords);
    MaxEntEncoding committedRaw;
    float committedEffectiveSamples, committedRootMeanY2;
    readDiffuseSwap(pixel, committedRaw, committedEffectiveSamples,
        committedRootMeanY2);
    if (!statisticsValidEffectiveSampleCount(committedEffectiveSamples)) {
        uvec4 invalidWords = denoiserInvalidMaxEntSignalWords();
        writeDiffuseDenoisedCurrentRaw(pixel, invalidWords);
        diffuseBuffer.data[addr(DIF_N_HIST, pixel)] = uvec4(0u);
        diffuseBuffer.data[addr(DIF_N_SWAP, pixel)] = uvec4(0u);
        writeDiffuseHistGeoInvalid(pixel);
        return;
    }

    writeDiffuseDenoisedCurrentRaw(pixel, filteredWords, 1.0);
    MaxEntEncoding filteredEncoding;
    filteredEncoding.maxEntY = filtered.maxEntY;
    filteredEncoding.CoCg = filtered.CoCg;
    // Refraction consumes the filtered SWAP value later in this frame. Its
    // temporal metadata stays paired with the already-committed raw history.
    writeDiffuseSwap(pixel, filteredEncoding, committedEffectiveSamples,
        committedRootMeanY2);
}
