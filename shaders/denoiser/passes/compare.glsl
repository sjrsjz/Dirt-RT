#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/full_guide.glsl"
#if MOMENT_SPECULAR
#ifdef MOMENT_SPECULAR_RESPONSE_CURVE
#include "/denoiser/core/lobe.glsl"
#endif
#endif

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(0.25, 0.25);
uniform usampler2D colortex5;
uniform usampler2D momentProbeGuideSampler;
layout(r32ui) uniform writeonly uimage2D momentResponse;

float momentSignalResponse(MomentState current, MomentState old, float strength) {
    if (strength <= 0.0) return 0.0;
    vec4 difference = current.mean - old.mean;
    vec2 numerator = strength * vec2(0.75, 0.25)
        * vec2(difference.w * difference.w, dot(difference.xyz, difference.xyz));
    vec2 variance = momentGateVariance(current) + momentGateVariance(old);
    if ((numerator.x > 0.0 && variance.x == 0.0)
            || (numerator.y > 0.0 && variance.y == 0.0)) return 1.0;
    float t = (numerator.x > 0.0 ? numerator.x / variance.x : 0.0)
        + (numerator.y > 0.0 ? numerator.y / variance.y : 0.0);
    if (t < 0.01) return t * (1.0 + t * (-0.5 + t * (1.0 / 6.0 - t / 24.0)));
    return 1.0 - exp(-t);
}

MomentState momentResponseHistory(uvec2 p, out float coverage, out float compatibility) {
#if MOMENT_SPECULAR
    vec4 meta = uintBitsToFloat(reflectBuffer.data[addr(SPEC_N_MOMENT_REPROJECTION, p)]);
    coverage = meta.x;
    compatibility = meta.z;
    return momentRead(reflectBuffer.data[addr(SPEC_N_LIGHT, p)]);
#else
    coverage = readDiffuseReprojectionCoverage(p, uint(frame_id));
    compatibility = 1.0;
    return momentRead(readDiffuseDenoisedCurrentRaw(p));
#endif
}

void main() {
    ivec2 size = ivec2(resolution_global);
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (!momentInside(p, (size + 3) / 4)) return;

#if MOMENT_SPECULAR
    float strength = MOMENT_SPECULAR_LAMBDA;
#else
    float strength = MOMENT_DIFFUSE_LAMBDA;
#endif
    uvec4 guideWords = texelFetch(momentProbeGuideSampler, p, 0);
    MomentProbeGuide guide = momentReadProbeGuide(guideWords, p);
    MomentState current = momentRead(texelFetch(colortex5, p, 0));
#if (MOMENT_SPECULAR && (DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_FILTERED_CURRENT || DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_ESTIMATOR_VARIANCE)) || (!MOMENT_SPECULAR && (DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_FILTERED_CURRENT || DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_ESTIMATOR_VARIANCE))
    float sigma = current.q > 0.0
        ? sqrt(dot(momentGateVariance(current), vec2(0.75, 0.25))) : -1.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 t = 4 * p + ivec2(i, j);
            if (!momentInside(t, size)) continue;
            float supportedSigma = momentFullDepth(t) > 0.0 ? sigma : -1.0;
#if MOMENT_SPECULAR
            debugWriteSpecularGateState(uvec2(t), current.mean, supportedSigma, 0.0);
#else
            debugWriteDiffuseGateState(uvec2(t), current.mean, supportedSigma, 0.0);
#endif
        }
    }
#endif
    if (guide.coverage <= 0.0 || current.q <= 0.0 || strength <= 0.0) {
        imageStore(momentResponse, p, uvec4(0u));
        return;
    }

    vec3 plane = momentFullPlane(guide.representative, size);
    MomentSum history = momentBeginSum();
    float geometryMass = 0.0, roughnessMass = 0.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 tap = 4 * p + ivec2(i, j);
            if (!momentInside(tap, size)) continue;
            float z = momentFullDepth(tap);
            if (z <= 0.0) continue;
            float weight = exp(-momentPlaneDistance(plane, guide.representative, tap, z));
            geometryMass += weight;
            float coverage, compatibility;
            MomentState old = momentResponseHistory(uvec2(tap), coverage, compatibility);
            if (coverage <= 0.0 || !momentValid(old)) continue;
            weight *= coverage;
            momentAdd(history, old, weight);
            roughnessMass += weight * compatibility;
        }
    }

    vec2 response = vec2(0.0);
    if (history.mass > 1e-8) {
#if MOMENT_SPECULAR
#ifdef MOMENT_SPECULAR_RESPONSE_CURVE
        strength *= momentResponseRoughnessGain(momentRoughness(guideWords.z));
#endif
#endif
        MomentState old = momentRead(momentPack(momentAverage(history)));
        response.x = momentSignalResponse(current, old, strength);
#if MOMENT_SPECULAR
        float widthRetention = clamp(roughnessMass / history.mass, 0.0, 1.0);
        response.x += (1.0 - response.x) * (1.0 - widthRetention);
#endif
        response.y = clamp(history.mass / max(geometryMass, 1e-20), 0.0, 1.0);
    }
    imageStore(momentResponse, p, uvec4(packHalf2x16(response)));
}
