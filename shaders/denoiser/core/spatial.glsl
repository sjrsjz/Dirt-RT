// The entry selects one optical channel and one scale at compile time.
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/lib/common/oct_encode.glsl"
#if MOMENT_SPECULAR && !MOMENT_PROBE
#include "/denoiser/core/specular_guide.glsl"
#endif

vec2 momentSpatialPopulation(MomentState s);
const float momentSpatialInverseQEpsilon = 1e-8;

struct MomentSpatialGuide {
    vec3 plane;
    ivec2 representative;
    float tapVarianceScale;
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

float momentSpatialLightDistance(MomentState center, vec2 centerPopulation,
        MomentState s, vec2 gate, float tapVarianceScale) {
    // Only the receiving pixel sets the sampling scale for spatial rejection.
    vec2 variance = (center.q * center.q) *
        fma(vec2(tapVarianceScale), momentSpatialPopulation(s), centerPopulation);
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

float momentSpatialConfidence(float centerQ, float tapQ) {
    // A shared receiver scale cancels on normalization and keeps the center weight at its original scale.
    return (centerQ * centerQ + momentSpatialInverseQEpsilon)
        / (tapQ * tapQ + momentSpatialInverseQEpsilon);
}

float momentAccumulateSpatialTap(inout MomentSpatialSum sum, MomentState s,
        float distance, float mass, float factor, float confidence) {
    float w = mass * exp(-distance);
    if (w >= 6.103515625e-5) w = float(float16_t(w));
    w *= confidence;
    sum.mean += w * s.mean;
    sum.chroma += w * s.chroma;
    sum.second += w * (s.rms * s.rms);
    sum.mass += w;
    float weightedQ = w * s.q;
    sum.sharedQ += factor * weightedQ;
    sum.diagonal += weightedQ * weightedQ * max(1.0 - factor * factor, 0.0);
    return weightedQ;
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

vec2 momentSpatialTap(inout MomentProbePairSum sum, MomentProbePair center,
        mat2 centerPopulation, MomentSpatialGuide guide, ivec2 p, ivec2 offset,
        ivec2 size, float mass, vec2 gate, float factor, bool centerTap) {
    ivec2 tap = p + offset;
    if (!momentInside(tap, size) || mass <= 0.0) return vec2(0.0);
    MomentProbeGuide sampleGuide = momentReadProbeGuide(momentLoadGuide(tap), tap);
    if (sampleGuide.coverage <= 0.0 || sampleGuide.depth <= 0.0) return vec2(0.0);
    MomentProbePair samplePair = momentLoadProbePair(tap, size);
    if (samplePair.current.q <= 0.0 || samplePair.history.q <= 0.0) return vec2(0.0);

    float geometry = momentPlaneDistance(guide.plane, guide.representative,
        sampleGuide.representative, sampleGuide.depth);
    float currentDistance = momentSpatialLightDistance(center.current, centerPopulation[0],
        samplePair.current, gate, guide.tapVarianceScale);
    float historyDistance = momentSpatialLightDistance(center.history, centerPopulation[1],
        samplePair.history, gate, guide.tapVarianceScale);
    float currentConfidence = centerTap ? 1.0 : momentSpatialConfidence(center.current.q, samplePair.current.q);
    float historyConfidence = centerTap ? 1.0 : momentSpatialConfidence(center.history.q, samplePair.history.q);
    vec2 weightedQ;
    weightedQ.x = momentAccumulateSpatialTap(sum.current, samplePair.current,
        currentDistance + geometry, mass, factor, currentConfidence);
    weightedQ.y = momentAccumulateSpatialTap(sum.history, samplePair.history,
        historyDistance + geometry, mass, factor, historyConfidence);
    return weightedQ;
}

void momentAddProbeDiagonal(inout MomentProbePairSum sum, vec2 covariance) {
    sum.current.diagonal += covariance.x;
    sum.history.diagonal += covariance.y;
}
#else
float momentSpatialTap(inout MomentSpatialSum sum, MomentState center,
        vec2 centerPopulation, MomentSpatialGuide g, ivec2 p, ivec2 offset,
        ivec2 size, float mass, vec2 gate, float factor, bool centerTap) {
    ivec2 t = p + offset;
    if (!momentInside(t, size) || mass <= 0.0) return 0.0;

    uvec4 words = momentLoadGuide(t);
#if MOMENT_PROBE
    MomentProbeGuide sampleGuide = momentReadProbeGuide(words, t);
    float depth = sampleGuide.depth;
    if (sampleGuide.coverage <= 0.0) return 0.0;
    ivec2 representative = sampleGuide.representative;
#else
    float depth = uintBitsToFloat(words.x);
    ivec2 representative = t;
#endif
    if (depth <= 0.0) return 0.0;
    MomentState s = momentRead(momentLoadSignal(t));
    if (s.q <= 0.0) return 0.0;

    float distance = momentSpatialLightDistance(center, centerPopulation, s, gate, g.tapVarianceScale);
    distance += momentPlaneDistance(g.plane, g.representative, representative, depth);
#if MOMENT_SPECULAR && !MOMENT_PROBE
    if (!centerTap) {
        distance += momentAngularDistance(g.sharpness, g.axis - decodeNormalU(words.y));
        distance += MOMENT_ROUGHNESS_GATE * abs(g.roughness - momentRoughness(words.z));
    }
#endif
    float confidence = centerTap ? 1.0 : momentSpatialConfidence(center.q, s.q);
    return momentAccumulateSpatialTap(sum, s, distance, mass, factor, confidence);
}

#if MOMENT_PROBE
void momentAddProbeDiagonal(inout MomentSpatialSum sum, float covariance) {
    sum.diagonal += covariance;
}
#endif
#endif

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

#if MOMENT_LEVEL >= 4
uniform usampler2D momentFilterTable;
#endif
#if MOMENT_PROBE
#include "/denoiser/models/spatial_probe_model.glsl"
#else
#include "/denoiser/models/spatial_full_model.glsl"
#endif

vec2 momentSpatialPopulation(MomentState s) {
    return momentGatePopulation(s, momentSpatialPrior);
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

    MomentSpatialGuide guide = MomentSpatialGuide(momentSpatialPlane(c, p, size), c.representative,
        momentSpatialTapVarianceScale);
    MomentSpatialSum zero = MomentSpatialSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0, 0.0);
    MomentProbePairSum sum = MomentProbePairSum(zero, zero);
    mat2 centerPopulation = momentSpatialCenterVarianceScale * mat2(momentSpatialPopulation(center.current),
        momentSpatialPopulation(center.history));
    momentFilterTaps(sum, center, centerPopulation, guide, p, size);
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
    guide.tapVarianceScale = momentSpatialTapVarianceScale;
#if MOMENT_SPECULAR && !MOMENT_PROBE
    guide.axis = decodeNormalU(words.y);
    guide.roughness = momentRoughness(words.z);
    float scatter = unpackHalf2x16(words.z).y;
    guide.sharpness = MOMENT_SPECULAR_DIRECTION_SCALE *
        momentSpecularFootprintSharpness(p, size, guide.roughness, scatter, momentSpatialKernelVariance);
#endif
    MomentSpatialSum sum = MomentSpatialSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0, 0.0);
    vec2 centerPopulation = momentSpatialCenterVarianceScale * momentSpatialPopulation(center);
    momentFilterTaps(sum, center, centerPopulation, guide, p, size);
    return momentPack(momentFinishSpatial(sum, center));
}
#endif
