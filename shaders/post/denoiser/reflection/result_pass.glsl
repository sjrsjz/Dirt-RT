// Purpose: one reflection result-denoiser iteration.
// Dispatch: 16x16 for steps 1/2/4, otherwise 8x8.
// Reads: colortex3 geometry and colortex4/5 lighting.
// Writes: opposite colortex4/5 lighting, including the final step.
// Persistent side effects: none; reflection history is published only by resolve.glsl.
// Metadata: sigma=-1 invalid; sigma=-2 is usable light with unknown variance.

#ifndef DENOISER_SPATIAL_PHI_LUMINANCE
#error "DENOISER_SPATIAL_PHI_LUMINANCE must be configured by the pass"
#endif
#ifndef MAXENT_RESULT_STEP
#error "MAXENT_RESULT_STEP must be configured by the pass"
#endif

#ifdef MAXENT_RESULT_SMALL_KERNEL
layout(local_size_x = 16, local_size_y = 16) in;
#else
layout(local_size_x = 8, local_size_y = 8) in;
#endif

#include "/lib/common.glsl"
#include "/lib/buffers/debug_buffer.glsl"
#ifdef MAXENT_RESULT_SMALL_KERNEL
#define DENOISER_SPATIAL_SMALL_KERNEL
#endif
#include "/lib/lighting/denoiser/result/filter.glsl"

uniform usampler2D colortex3;
#ifdef MAXENT_RESULT_WRITE_ALTERNATE
uniform usampler2D colortex5;
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
#else
uniform usampler2D colortex4;
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#endif

ivec2 denoiserSpatialImageSize() { return textureSize(colortex3, 0); }
uvec4 denoiserSpatialLoadGeometryWords(ivec2 pixel) { return texelFetch(colortex3, pixel, 0); }

uvec4 denoiserSpatialLoadSignalWords(ivec2 pixel) {
#ifdef MAXENT_RESULT_WRITE_ALTERNATE
    return texelFetch(colortex5, pixel, 0);
#else
    return texelFetch(colortex4, pixel, 0);
#endif
}

void denoiserSpatialStoreSignalWords(ivec2 pixel, uvec4 words) {
#ifdef MAXENT_RESULT_WRITE_ALTERNATE
    imageStore(colorimg4, pixel, words);
#else
    imageStore(colorimg5, pixel, words);
#endif
}

void denoiserSpatialStore(ivec2 pixel, DenoiserMaxEntSignal signal) {
    denoiserSpatialStoreSignalWords(pixel, denoiserPackMaxEntSignalTrusted(signal));
#if MAXENT_RESULT_STEP == 32 && DEBUG_VIEW == DEBUG_VIEW_SPECULAR_FILTERED_MONTE_CARLO_VARIANCE
    debugWriteSpecularFilteredMonteCarloStandardDeviation(uvec2(pixel), signal.standardDeviation);
#endif
}

void denoiserSpatialStoreInvalid(ivec2 pixel) {
    uvec4 invalidWords = denoiserInvalidMaxEntSignalWords();
    denoiserSpatialStoreSignalWords(pixel, invalidWords);
#if MAXENT_RESULT_STEP == 32 && DEBUG_VIEW == DEBUG_VIEW_SPECULAR_FILTERED_MONTE_CARLO_VARIANCE
    debugWriteSpecularFilteredMonteCarloStandardDeviation(uvec2(pixel), -1.0);
#endif
}

#define DENOISER_SPATIAL_STEP MAXENT_RESULT_STEP
#ifdef MAXENT_RESULT_SMALL_KERNEL
#include "/lib/lighting/denoiser/result/small.glsl"
#else
#include "/lib/lighting/denoiser/result/large.glsl"

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    DenoiserMaxEntSignal signal;
    if (!denoiserResultFilterLarge(pixel, signal)) {
        if (any(greaterThanEqual(gl_GlobalInvocationID.xy, resolution_global))) return;
        denoiserSpatialStoreInvalid(pixel);
        return;
    }
    denoiserSpatialStore(pixel, signal);
}
#endif
