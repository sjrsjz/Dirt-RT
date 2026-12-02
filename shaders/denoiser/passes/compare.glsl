#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/full_guide.glsl"
#include "/denoiser/core/probe.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(0.25, 0.25);
uniform usampler2D colortex5;
uniform usampler2D momentProbeGuideSampler;
layout(r32ui) uniform writeonly uimage2D momentResponse;

void main() {
    ivec2 size = ivec2(resolution_global);
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (!momentInside(p, (size + 3) / 4)) return;

    float strength = MOMENT_DIFFUSE_LAMBDA;
    uvec4 guideWords = texelFetch(momentProbeGuideSampler, p, 0);
    MomentProbeGuide guide = momentReadProbeGuide(guideWords, p);
    MomentState current = momentRead(texelFetch(colortex5, p, 0));
#if DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_FILTERED_CURRENT || DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_ESTIMATOR_VARIANCE
    float sigma = current.q > 0.0
        ? sqrt(dot(momentGateVariance(current), vec2(0.75, 0.25))) : -1.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 t = 4 * p + ivec2(i, j);
            if (!momentInside(t, size)) continue;
            float supportedSigma = momentFullDepth(t) > 0.0 ? sigma : -1.0;
            debugWriteDiffuseGateState(uvec2(t), current.mean, supportedSigma, 0.0);
        }
    }
#endif
    if (guide.coverage <= 0.0 || current.q <= 0.0 || strength <= 0.0) {
        imageStore(momentResponse, p, uvec4(0u));
        return;
    }

    vec3 plane = momentFullPlane(guide.representative, size);
    MomentSum history = momentBeginSum();
    float geometryMass = 0.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 tap = 4 * p + ivec2(i, j);
            if (!momentInside(tap, size)) continue;
            float z = momentFullDepth(tap);
            if (z <= 0.0) continue;
            float weight = exp(-momentPlaneDistance(plane, guide.representative, tap, z));
            geometryMass += weight;
            float coverage = readDiffuseReprojectionCoverage(uvec2(tap), uint(frame_id));
            MomentState old = momentRead(readDiffuseDenoisedCurrentRaw(uvec2(tap)));
            if (coverage <= 0.0 || !momentValid(old)) continue;
            weight *= coverage;
            momentAdd(history, old, weight);
        }
    }

    vec2 response = vec2(0.0);
    if (history.mass > 1e-8) {
        MomentState old = momentRead(momentPack(momentAverage(history)));
        response.x = momentSignalResponse(current, old, strength);
        response.y = clamp(history.mass / max(geometryMass, 1e-20), 0.0, 1.0);
    }
    imageStore(momentResponse, p, uvec4(packHalf2x16(response)));
}
