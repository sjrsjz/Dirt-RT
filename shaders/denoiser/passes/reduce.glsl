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
#include "/denoiser/core/lobe.glsl"
#include "/denoiser/history/lobe_history.glsl"
layout(r32ui) uniform writeonly uimage2D momentLobeA;
layout(r32ui) uniform writeonly uimage2D momentLobeB;

void momentSaveLobe(ivec2 p, float roughness) {
    uvec4 word = uvec4(momentPackLobeHistory(roughness, frame_id));
    if ((frame_id & 1) == 0)
        imageStore(momentLobeA, p, word);
    else
        imageStore(momentLobeB, p, word);
}
#endif

MomentState momentProbeRaw(uvec2 pixel) {
#if MOMENT_SPECULAR
    SpecularMaxEnt raw = unpackSpecularMaxEnt(reflectBuffer.data[addr(SPEC_N_LIGHT, pixel)].xyz);
    return MomentState(raw.maxEntY, raw.CoCg, raw.maxEntY.w, 1.0);
#else
    return momentRead(readDiffuseLightRTRaw(pixel));
#endif
}

void main() {
    ivec2 size = ivec2(resolution_global);
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (!momentInside(p, (size + 3) / 4)) return;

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
        momentSaveLobe(p, -1.0);
#endif
        return;
    }

    vec3 plane = momentFullPlane(representative, size);
    MomentSum sum = momentBeginSum();
    float independentQ2 = 0.0;
#if MOMENT_SPECULAR
    MomentLobeSum lobe = MomentLobeSum(0.0, 0.0, 0.0, vec3(0.0), 0.0);
#endif
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            ivec2 t = origin + ivec2(i, j);
            if (!momentInside(t, size)) continue;
            uvec4 guide = momentLoadFullGuide(t);
            float z = uintBitsToFloat(guide.x);
            if (z <= 0.0) continue;
            MomentState raw = momentProbeRaw(uvec2(t));
            if (!momentValid(raw)) continue;
            float w = exp(-momentPlaneDistance(plane, representative, t, z));
            momentAdd(sum, raw, w);
            float weightedQ = w * raw.q;
            independentQ2 += weightedQ * weightedQ;
#if MOMENT_SPECULAR
            momentAddLobe(lobe, decodeNormalU(guide.y), momentRoughness(guide.z), w);
#endif
        }
    }
    MomentState current = momentAverage(sum);
    current.q = sqrt(independentQ2) / max(sum.mass, 1e-20);
    uint axisWord = 0u;
    float roughness = 1.0;
#if MOMENT_SPECULAR
    vec3 axis;
    momentFinishLobe(lobe, axis, roughness);
    axisWord = encodeNormalU(axis);
    momentSaveLobe(p, sum.mass > 0.0 ? roughness : -1.0);
#endif
    imageStore(colorimg4, p, momentPack(current));
    imageStore(momentProbeGuide, p, momentPackProbeGuide(p, representative, depth,
        sum.mass / 16.0, axisWord, roughness));
}
