// Purpose: one reflection gate-denoiser stage in the REBLUR 1/1/2 chain.
// Dispatch: 8x8 for all three g_Special8 stages.
// Reads: colortex3 geometry and one colortex4/5 gate signal.
// Writes: the opposite colortex4/5 gate signal.
// Persistent side effects: none.
// Metadata: sigma=-1 invalid; sigma=-2 is usable light with unknown variance.

#ifndef DENOISER_SPATIAL_PHI_LUMINANCE
#error "DENOISER_SPATIAL_PHI_LUMINANCE must be configured by the pass"
#endif
#ifndef MAXENT_GATE_RADIUS_SCALE
#error "MAXENT_GATE_RADIUS_SCALE must be configured by the pass"
#endif

layout(local_size_x = 8, local_size_y = 8) in;

#include "/lib/common.glsl"
#include "/lib/lighting/denoiser/gate/filter.glsl"

uniform usampler2D colortex3;
#ifdef MAXENT_GATE_WRITE_ALTERNATE
uniform usampler2D colortex5;
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
#else
uniform usampler2D colortex4;
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#endif

ivec2 denoiserSpatialImageSize() { return textureSize(colortex3, 0); }
uvec4 denoiserSpatialLoadGeometryWords(ivec2 pixel) { return texelFetch(colortex3, pixel, 0); }

uvec4 denoiserSpatialLoadSignalWords(ivec2 pixel) {
#ifdef MAXENT_GATE_WRITE_ALTERNATE
    return texelFetch(colortex5, pixel, 0);
#else
    return texelFetch(colortex4, pixel, 0);
#endif
}

void denoiserSpatialStoreSignalWords(ivec2 pixel, uvec4 words) {
#ifdef MAXENT_GATE_WRITE_ALTERNATE
    imageStore(colorimg4, pixel, words);
#else
    imageStore(colorimg5, pixel, words);
#endif
}

void denoiserSpatialStore(ivec2 pixel, DenoiserMaxEntSignal signal) {
    denoiserSpatialStoreSignalWords(pixel, denoiserPackMaxEntSignalTrusted(signal));
}

void denoiserSpatialStoreInvalid(ivec2 pixel) {
    uvec4 invalidWords = denoiserInvalidMaxEntSignalWords();
    denoiserSpatialStoreSignalWords(pixel, invalidWords);
}

#include "/lib/lighting/denoiser/gate/large.glsl"

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    DenoiserMaxEntSignal signal;
    if (!denoiserGateFilterLarge(pixel, signal)) {
        if (any(greaterThanEqual(gl_GlobalInvocationID.xy, resolution_global))) return;
        denoiserSpatialStoreInvalid(pixel);
        return;
    }
    denoiserSpatialStore(pixel, signal);
}
