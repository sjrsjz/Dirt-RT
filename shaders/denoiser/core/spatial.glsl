// The entry selects one optical channel and one scale at compile time.
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/lib/common/oct_encode.glsl"
#if MOMENT_SPECULAR && !MOMENT_PROBE
#include "/denoiser/core/specular_guide.glsl"
#endif

struct MomentTapPair {
    vec2 offset;
    vec2 gate;
    float mass;
    float loading;
};

#if MOMENT_PROBE
#include "/denoiser/models/spatial_probe_model.glsl"
#else
#include "/denoiser/models/spatial_full_model.glsl"
#endif
#if MOMENT_LEVEL >= 4
uniform usampler2D momentFilterTable;
#endif

struct MomentSpatialGuide {
    vec3 plane;
    ivec2 representative;
#if MOMENT_SPECULAR && !MOMENT_PROBE
    vec3 axis;
    float roughness;
    float sharpness;
#endif
};

struct MomentSpatialSum {
    vec4 mean;
    vec2 chroma;
    float second;
    float diagonal;
    float sharedQ;
    float mass;
};

// Pool raw moments with weights proportional to scaled effective sample count.
// The pooled q^2 regularizes the population estimate only.
vec2 momentSpatialPopulation(MomentState a, MomentState b) {
    float u = a.q * a.q, v = momentSpatialDonorScale * (b.q * b.q);
    float inv = 1.0 / max(u + v, 1e-30);
    float wa = v * inv, wb = u * inv, priorQ2 = (u * v) * inv;
    vec4 mean = wa * a.mean + wb * b.mean;
    float second = wa * (a.rms * a.rms) + wb * (b.rms * b.rms);
    float y2 = mean.w * mean.w;
    float y = (1.0 - priorQ2) * max(second - y2, 0.0)
        + priorQ2 * (momentSpatialPrior * momentSpatialPrior) * y2;
    return vec2(y, max(y + y2 - dot(mean.xyz, mean.xyz), 0.0));
}

float momentSpatialLightDistance(MomentState center, MomentState s, vec2 gate) {
    // The receiver alone sets the scale of the residual.
    vec2 variance = (2.0 * center.q * center.q) * momentSpatialPopulation(center, s);
    vec2 scale = gate * inversesqrt(max(variance, vec2(1e-20)));
    vec4 residual = clamp((center.mean - s.mean) * vec4(vec3(scale.y), scale.x),
        vec4(-80.0), vec4(80.0));
    // Compute normalized residuals in FP16 and accumulate moments in FP32.
    f16vec4 h = f16vec4(residual);
    float16_t d2 = h.w * h.w;
    d2 = float16_t(fma(h.x, h.x, d2));
    d2 = float16_t(fma(h.y, h.y, d2));
    d2 = float16_t(fma(h.z, h.z, d2));
    return min(float(d2), 6400.0);
}

void momentAccumulateSpatialTap(inout MomentSpatialSum sum, MomentState s,
        float distance, float mass, float factor) {
    float w = mass * exp(-distance);
    if (w >= 6.103515625e-5) w = float(float16_t(w));
#if MOMENT_LEVEL == 1 && !MOMENT_PROBE
    // Level 1 receives raw temporal sample counts: inverse-q^2 BLUE precision scaling
    // stays identity on equal-spp regions while suppressing 1-spp outliers within 3x3.
    // Use inversesqrt(q^2) so NVIDIA OCG maps to MUFU.RSQ and keeps spec_L1 <= 48 VGPR.
    float invQ = inversesqrt(s.q * s.q);
    float weightedQ = w * invQ;
    w = weightedQ * invQ;
#else
    float weightedQ = w * s.q;
#endif
    sum.mean += w * s.mean;
    sum.chroma += w * s.chroma;
    sum.second += w * (s.rms * s.rms);
    sum.mass += w;
    sum.sharedQ += factor * weightedQ;
    sum.diagonal += weightedQ * weightedQ * max(1.0 - factor * factor, 0.0);
}

#ifdef MOMENT_PAIRED_PROBE
struct MomentProbePair {
    MomentState current;
    MomentState history;
};

struct MomentProbePairSum {
    MomentSpatialSum current;
    MomentSpatialSum history;
};

MomentProbePair momentLoadProbePair(ivec2 p, ivec2 size) {
    return MomentProbePair(momentRead(momentLoadSignal(p)), momentRead(momentLoadProbeHistory(p, size)));
}

#define MOMENT_SPATIAL_SUM MomentProbePairSum
#define MOMENT_SPATIAL_CENTER MomentProbePair
#else
#define MOMENT_SPATIAL_SUM MomentSpatialSum
#define MOMENT_SPATIAL_CENTER MomentState
#endif

void momentSpatialTap(inout MOMENT_SPATIAL_SUM sum, MOMENT_SPATIAL_CENTER center,
        MomentSpatialGuide g, ivec2 t, ivec2 size, MomentTapPair pair) {
    if (!momentInside(t, size)) return;
    uvec4 words = momentLoadGuide(t);
#if MOMENT_PROBE
    MomentProbeGuide sampleGuide = momentReadProbeGuide(words, t);
    if (sampleGuide.coverage <= 0.0) return;
    float depth = sampleGuide.depth;
    ivec2 representative = sampleGuide.representative;
#else
    float depth = uintBitsToFloat(words.x);
    ivec2 representative = t;
#endif
    if (depth <= 0.0) return;
    float geometry = momentPlaneDistance(g.plane, g.representative, representative, depth);
#ifdef MOMENT_PAIRED_PROBE
    MomentProbePair s = momentLoadProbePair(t, size);
    if (s.current.q <= 0.0 || s.history.q <= 0.0) return;
    momentAccumulateSpatialTap(sum.current, s.current,
        geometry + momentSpatialLightDistance(center.current, s.current, pair.gate), pair.mass, pair.loading);
    momentAccumulateSpatialTap(sum.history, s.history,
        geometry + momentSpatialLightDistance(center.history, s.history, pair.gate), pair.mass, pair.loading);
#else
    MomentState s = momentRead(momentLoadSignal(t));
    if (s.q <= 0.0) return;
    float distance = momentSpatialLightDistance(center, s, pair.gate);
#if MOMENT_SPECULAR && !MOMENT_PROBE
    distance += momentAngularDistance(g.sharpness, g.axis - decodeNormalU(words.y));
    distance += MOMENT_ROUGHNESS_GATE * abs(g.roughness - momentRoughness(words.z));
#endif
    momentAccumulateSpatialTap(sum, s, distance + geometry, pair.mass, pair.loading);
#endif
}

void momentSpatialPair(inout MOMENT_SPATIAL_SUM sum, MOMENT_SPATIAL_CENTER center,
        MomentSpatialGuide guide, ivec2 p, ivec2 size, mat2 rotation, MomentTapPair pair) {
#if MOMENT_LEVEL >= 4
    ivec2 offset = ivec2(roundEven(rotation * pair.offset));
#else
    ivec2 offset = ivec2(pair.offset);
#endif
    momentSpatialTap(sum, center, guide, p + offset, size, pair);
    momentSpatialTap(sum, center, guide, p - offset, size, pair);
}

void momentFilterTaps(inout MOMENT_SPATIAL_SUM sum, MOMENT_SPATIAL_CENTER center,
        MomentSpatialGuide guide, ivec2 p, ivec2 size) {
    // Reuse the decoded center. All non-center taps are distinct after rounding.
#ifdef MOMENT_PAIRED_PROBE
    momentAccumulateSpatialTap(sum.current, center.current, 0.0, momentCenterMass, momentCenterLoading);
    momentAccumulateSpatialTap(sum.history, center.history, 0.0, momentCenterMass, momentCenterLoading);
#else
    momentAccumulateSpatialTap(sum, center, 0.0, momentCenterMass, momentCenterLoading);
#endif
#if MOMENT_LEVEL >= 4
    ivec2 cell = p;
#if !MOMENT_PROBE && MOMENT_LEVEL < 6
    cell >>= 1;
#endif
    uint code = texelFetch(momentFilterTable, cell & 255, 0)[MOMENT_LEVEL - 4];
#if !MOMENT_PROBE && MOMENT_LEVEL == 4
    code = (code + ((uint(frame_id) * 0x9e3779b9u) >> 24u)) & 255u;
#elif !MOMENT_PROBE && MOMENT_LEVEL == 5
    code = (code + ((uint(frame_id) * 0x6a09e667u) >> 24u)) & 255u;
#endif
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    mat2 rotation = mat2(cs, sn, -sn, cs);
#else
    mat2 rotation = mat2(1.0);
#endif
    momentSpatialPair(sum, center, guide, p, size, rotation, momentPair0);
    momentSpatialPair(sum, center, guide, p, size, rotation, momentPair1);
    momentSpatialPair(sum, center, guide, p, size, rotation, momentPair2);
    momentSpatialPair(sum, center, guide, p, size, rotation, momentPair3);
}

#undef MOMENT_SPATIAL_CENTER
#undef MOMENT_SPATIAL_SUM

vec3 momentSpatialPlane(MomentProbeGuide c, ivec2 p, ivec2 size) {
    ivec2 l = max(p - ivec2(1, 0), ivec2(0));
    ivec2 r = min(p + ivec2(1, 0), size - 1);
    ivec2 u = max(p - ivec2(0, 1), ivec2(0));
    ivec2 d = min(p + ivec2(0, 1), size - 1);
    float z = momentCoordinate(c.depth);
#if MOMENT_PROBE
    MomentProbeGuide left = momentReadProbeGuide(momentLoadGuide(l), l);
    MomentProbeGuide right = momentReadProbeGuide(momentLoadGuide(r), r);
    MomentProbeGuide up = momentReadProbeGuide(momentLoadGuide(u), u);
    MomentProbeGuide down = momentReadProbeGuide(momentLoadGuide(d), d);
    return vec3(z, momentMinmod(
        left.coverage > 0.0 ? (z - momentCoordinate(left.depth))
            / max(float(c.representative.x - left.representative.x), 1.0) : 0.0,
        right.coverage > 0.0 ? (momentCoordinate(right.depth) - z)
            / max(float(right.representative.x - c.representative.x), 1.0) : 0.0),
        momentMinmod(
        up.coverage > 0.0 ? (z - momentCoordinate(up.depth))
            / max(float(c.representative.y - up.representative.y), 1.0) : 0.0,
        down.coverage > 0.0 ? (momentCoordinate(down.depth) - z)
            / max(float(down.representative.y - c.representative.y), 1.0) : 0.0));
#else
    return vec3(z, momentMinmod(z - momentCoordinate(uintBitsToFloat(momentLoadGuide(l).x)),
        momentCoordinate(uintBitsToFloat(momentLoadGuide(r).x)) - z),
        momentMinmod(z - momentCoordinate(uintBitsToFloat(momentLoadGuide(u).x)),
        momentCoordinate(uintBitsToFloat(momentLoadGuide(d).x)) - z));
#endif
}

MomentState momentFinishSpatial(MomentSpatialSum sum, MomentState center) {
    if (sum.mass <= 1e-15) return center;
    float inverse = 1.0 / sum.mass;
    return MomentState(sum.mean * inverse, sum.chroma * inverse,
        sqrt(max(sum.second * inverse, 0.0)),
        min(sqrt(max(sum.diagonal + sum.sharedQ * sum.sharedQ, 0.0)) * inverse, 1.0));
}

#ifdef MOMENT_PAIRED_PROBE
MomentProbePair momentSpatialFilter(ivec2 p, ivec2 size, uvec4 words) {
    MomentProbePair emptyPair = MomentProbePair(momentEmpty(), momentEmpty());
    MomentProbeGuide c = momentReadProbeGuide(words, p);
    if (c.coverage <= 0.0 || c.depth <= 0.0) return emptyPair;
    MomentProbePair center = momentLoadProbePair(p, size);
    if (center.current.q <= 0.0 || center.history.q <= 0.0) return emptyPair;

    MomentSpatialGuide guide = MomentSpatialGuide(momentSpatialPlane(c, p, size), c.representative);
    MomentSpatialSum zero = MomentSpatialSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0, 0.0);
    MomentProbePairSum sum = MomentProbePairSum(zero, zero);
    momentFilterTaps(sum, center, guide, p, size);
    return MomentProbePair(momentFinishSpatial(sum.current, center.current),
        momentFinishSpatial(sum.history, center.history));
}
#else
uvec4 momentSpatialFilter(ivec2 p, ivec2 size) {
    uvec4 words = momentLoadGuide(p);
#if MOMENT_PROBE
    MomentProbeGuide c = momentReadProbeGuide(words, p);
#else
    MomentProbeGuide c = MomentProbeGuide(p, uintBitsToFloat(words.x), 1.0);
#endif
    if (c.coverage <= 0.0 || c.depth <= 0.0) return uvec4(0u);
    MomentState center = momentRead(momentLoadSignal(p));
    if (center.q <= 0.0) return uvec4(0u);

    MomentSpatialGuide guide;
    guide.plane = momentSpatialPlane(c, p, size);
    guide.representative = c.representative;
#if MOMENT_SPECULAR && !MOMENT_PROBE
    guide.axis = decodeNormalU(words.y);
    guide.roughness = momentRoughness(words.z);
    float scatter = unpackHalf2x16(words.z).y;
    guide.sharpness = MOMENT_SPECULAR_DIRECTION_SCALE *
        momentSpecularFootprintSharpness(p, size, guide.roughness, scatter, momentSpatialKernelVariance);
#endif
    MomentSpatialSum sum = MomentSpatialSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0, 0.0);
    momentFilterTaps(sum, center, guide, p, size);
    return momentPack(momentFinishSpatial(sum, center));
}
#endif
