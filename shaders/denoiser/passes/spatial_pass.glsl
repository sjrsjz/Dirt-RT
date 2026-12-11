#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"

#if MOMENT_SPECULAR && MOMENT_PROBE
#include "/denoiser/core/probe.glsl"
#if MOMENT_SPECULAR_PROBE_MODE == 0
#define MOMENT_PAIRED_PROBE
#endif
#endif

layout(local_size_x = 16, local_size_y = 16) in;
#if MOMENT_PROBE
const vec2 workGroupsRender = vec2(0.25, 0.25);
uniform usampler2D momentProbeGuideSampler;
#else
#include "/denoiser/core/full_guide.glsl"
#endif

#if MOMENT_SPECULAR && MOMENT_PROBE && MOMENT_LEVEL == 6
#include "/denoiser/debug/debug_buffer.glsl"
#if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_FILTERED_CURRENT || DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_ESTIMATOR_VARIANCE
#include "/denoiser/core/full_guide.glsl"
#endif
uniform usampler2D colortex4;
#define MOMENT_SIGNAL_TEXTURE colortex4
layout(r32ui) uniform writeonly uimage2D momentResponse;
#elif MOMENT_READ_4
uniform usampler2D colortex4;
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#define MOMENT_SIGNAL_TEXTURE colortex4
#define MOMENT_SIGNAL_OUTPUT colorimg5
#else
uniform usampler2D colortex5;
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
#define MOMENT_SIGNAL_TEXTURE colortex5
#define MOMENT_SIGNAL_OUTPUT colorimg4
#endif

uvec4 momentLoadGuide(ivec2 p) {
#if MOMENT_PROBE
    return texelFetch(momentProbeGuideSampler, p, 0);
#else
    return momentLoadFullGuide(p);
#endif
}

uvec4 momentLoadSignal(ivec2 p) {
    return texelFetch(MOMENT_SIGNAL_TEXTURE, p, 0);
}

#if MOMENT_SPECULAR && MOMENT_PROBE
uvec4 momentLoadProbeHistory(ivec2 p, ivec2 size) {
    return momentLoadSignal(p + momentProbeHistoryOffset(size));
}
#endif

#include "/denoiser/core/spatial.glsl"

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = ivec2(resolution_global);
#if MOMENT_PROBE
    size = (size + 3) / 4;
#endif
    if (!momentInside(p, size)) return;
#if MOMENT_SPECULAR && MOMENT_PROBE
    if (!momentMatchedProbeEnabled()) return;
#endif
#if MOMENT_SPECULAR && MOMENT_PROBE && MOMENT_LEVEL == 6
    uvec4 guide = momentLoadGuide(p);
#ifdef MOMENT_PAIRED_PROBE
    MomentProbePair signal = momentSpatialFilter(p, size, guide);
    MomentState current = momentRead(momentPack(signal.current));
    MomentState old = momentRead(momentPack(signal.history));
#else
    MomentState current = momentRead(momentSpatialFilter(p, size));
    // Only the leading rectangle is filtered in this mode. The history
    // reduction from composite67 stays in the other colortex4 rectangle.
    MomentState old = momentRead(momentLoadProbeHistory(p, size));
#endif
    vec2 matching = unpackHalf2x16(guide.y);
    vec2 response = vec2(0.0);
    if (matching.x > 0.0 && current.q > 0.0 && old.q > 0.0) {
        float lighting = momentSignalResponse(current, old, MOMENT_SPECULAR_LAMBDA);
        response = vec2(lighting + (1.0 - lighting) * (1.0 - matching.y), matching.x);
    }
    imageStore(momentResponse, p, uvec4(packHalf2x16(response)));

#if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_FILTERED_CURRENT || DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_ESTIMATOR_VARIANCE
    float sigma = current.q > 0.0
        ? sqrt(dot(momentGateVariance(current), vec2(0.75, 0.25))) : -1.0;
    ivec2 fullSize = ivec2(resolution_global);
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 t = 4 * p + ivec2(i, j);
            if (!momentInside(t, fullSize)) continue;
            debugWriteSpecularGateState(uvec2(t), current.mean,
                momentFullDepth(t) > 0.0 ? sigma : -1.0, 0.0);
        }
    }
#endif
#elif defined(MOMENT_PAIRED_PROBE)
    MomentProbePair signal = momentSpatialFilter(p, size, momentLoadGuide(p));
    imageStore(MOMENT_SIGNAL_OUTPUT, p, momentPack(signal.current));
    imageStore(MOMENT_SIGNAL_OUTPUT, p + momentProbeHistoryOffset(size), momentPack(signal.history));
#else
    imageStore(MOMENT_SIGNAL_OUTPUT, p, momentSpatialFilter(p, size));
#endif
}
