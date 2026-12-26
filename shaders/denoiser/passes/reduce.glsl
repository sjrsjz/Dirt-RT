#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/full_guide.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
const vec2 workGroupsRender = vec2(0.25, 0.25);
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
layout(rgba32ui) uniform writeonly uimage2D momentProbeGuide;
#if MOMENT_SPECULAR
#include "/denoiser/core/probe.glsl"
#if MOMENT_SPECULAR_PROBE_MODE != 0
uniform usampler2D colortex5;
#endif
uniform usampler2D colortex6;
#endif

void main() {
    ivec2 size = ivec2(resolution_global);
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 probeSize = (size + 3) / 4;
    if (!momentInside(p, probeSize)) return;
#if MOMENT_SPECULAR
    if (!momentMatchedProbeEnabled()) return;
    ivec2 historyTexel = p + momentProbeHistoryOffset(probeSize);
#endif

    ivec2 origin = 4 * p;
    ivec2 representative = origin;
    float best = 1e20, depth = 0.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 t = origin + ivec2(i, j);
            if (!momentInside(t, size)) continue;
            float z = momentFullDepth(t);
            if (z <= 0.0) continue;
            vec2 d = vec2(i, j) - 1.5;
            float rank = dot(d, d);
            if (rank < best) {
                best = rank;
                representative = t;
                depth = z;
            }
        }
    }

    if (depth <= 0.0) {
        imageStore(colorimg4, p, uvec4(0u));
        imageStore(momentProbeGuide, p, uvec4(0u));
#if MOMENT_SPECULAR
        imageStore(colorimg4, historyTexel, uvec4(0u));
#endif
        return;
    }

    vec3 plane = momentFullPlane(representative, size);
    MomentSum sum = momentBeginSum();
    float independentQ2 = 0.0;
#if MOMENT_SPECULAR
    MomentSum history = momentBeginSum();
    float geometryMass = 0.0, retentionMass = 0.0;
#endif
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 t = origin + ivec2(i, j);
            if (!momentInside(t, size)) continue;
            float z = momentFullDepth(t);
            if (z <= 0.0) continue;
            float w = exp(-momentPlaneDistance(plane, representative, t, z));
#if MOMENT_SPECULAR
            geometryMass += w;
            MomentState raw = momentRead(texelFetch(colortex6, t, 0));
            bool rawValid = momentValid(raw);
            uvec4 reprojection = reflectBuffer.data[addr(SPEC_N_MOMENT_REPROJECTION, uvec2(t))];
            float coverage = uintBitsToFloat(reprojection.x);
            float historyWeight = 0.0;
            if (coverage > 0.0 && (MOMENT_SPECULAR_PROBE_MODE != 0 || rawValid)) {
#if MOMENT_SPECULAR_PROBE_MODE == 0
                // composite66 stages reprojected temporal history in N0.
                MomentState old = momentRead(reflectBuffer.data[addr(SPEC_N_LIGHT, uvec2(t))]);
                float qIncrease = uintBitsToFloat(reprojection.w);
#else
                MomentState old = momentRead(texelFetch(colortex5, t, 0));
                float qIncrease = unpackHalf2x16(reprojection.y).y;
#endif
                if (momentValid(old)) {
                    historyWeight = w * coverage;
                    // Keep the corrected q until momentAverage bounds the probe packet.
                    old.q += qIncrease;
                    momentAdd(history, old, historyWeight);
                    retentionMass += historyWeight * unpackHalf2x16(reprojection.z).x;
                }
            }
            if (!rawValid) continue;
#if MOMENT_SPECULAR_PROBE_MODE == 0
            if (historyWeight <= 0.0) continue;
            w = historyWeight;
#endif
#else
            MomentState raw = momentRead(readDiffuseLightRTRaw(uvec2(t)));
            if (!momentValid(raw)) continue;
#endif
            momentAdd(sum, raw, w);
            float weightedQ = w * raw.q;
            independentQ2 += weightedQ * weightedQ;
        }
    }
    MomentState current = momentAverage(sum);
    // Current taps are distinct RawRT samples. Normalize over valid weight only.
    // A tile with negligible support stays empty, including its q.
    if (sum.mass > 1e-20)
        current.q = min(sqrt(independentQ2) / sum.mass, 1.0);
    float guideMass = sum.mass;
    uint metadata = 0u;
#if MOMENT_SPECULAR
    if (history.mass > 1e-8) {
        float support = clamp(history.mass / max(geometryMass, 1e-20), 0.0, 1.0);
        float retention = clamp(retentionMass / history.mass, 0.0, 1.0);
        metadata = packHalf2x16(vec2(support, retention));
    }
#if MOMENT_SPECULAR_PROBE_MODE == 0
    guideMass = geometryMass;
    if ((metadata & 0xffffu) == 0u)
        current = momentEmpty();
#endif
    imageStore(colorimg4, historyTexel,
        (metadata & 0xffffu) != 0u ? momentPack(momentAverage(history)) : uvec4(0u));
#endif
    imageStore(colorimg4, p, momentPack(current));
    imageStore(momentProbeGuide, p, momentPackProbeGuide(p, representative, depth,
        guideMass / 16.0, metadata));
}
