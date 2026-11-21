// The entry selects one optical channel and one scale at compile time.
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/lib/common/oct_encode.glsl"

#if !MOMENT_PROBE && !MOMENT_SPECULAR
const float momentDiffuseGatePrior = 1.370231628;
#endif

struct MomentSpatialGuide {
    vec3 plane;
    ivec2 representative;
#if MOMENT_SPECULAR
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

float momentSpatialTap(inout MomentSpatialSum sum, MomentState center,
        vec2 centerVariance, MomentSpatialGuide g, ivec2 p, ivec2 offset,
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

#if !MOMENT_PROBE && !MOMENT_SPECULAR
    // Scale both populations by the confidence of the receiving pixel.
    vec2 neighborPopulation = momentGatePopulation(s, momentDiffuseGatePrior);
    vec2 variance = (center.q * center.q) * (centerVariance + neighborPopulation);
#else
    vec2 variance = centerVariance + momentGateVariance(s);
#endif
    vec2 scale = gate * inversesqrt(max(variance, vec2(1e-20)));
    vec4 residual = clamp((center.mean - s.mean) * vec4(vec3(scale.y), scale.x),
        vec4(-80.0), vec4(80.0));
    // Native FP16 normalized distance mirrors the split demo. Accumulate
    // moments and covariance in FP32.
    f16vec4 h = f16vec4(residual);
    float16_t d2 = h.w * h.w;
    d2 = h.x * h.x + d2;
    d2 = h.y * h.y + d2;
    d2 = h.z * h.z + d2;
    float distance = min(sqrt(float(d2)), 80.0);
    distance += momentPlaneDistance(g.plane, g.representative, representative, depth);
#if MOMENT_SPECULAR
    if (!centerTap) {
        distance += momentAngularDistance(g.sharpness, g.axis - decodeNormalU(words.y));
        distance += MOMENT_ROUGHNESS_GATE * abs(g.roughness - momentRoughness(words.z));
    }
#endif
    float w = mass * exp(-distance);
    if (w >= 6.103515625e-5) w = float(float16_t(w));
    sum.mean += w * s.mean;
    sum.chroma += w * s.chroma;
    sum.second += w * (s.rms * s.rms);
    sum.mass += w;
    float weightedQ = w * s.q;
    sum.sharedQ += factor * weightedQ;
    sum.diagonal += weightedQ * weightedQ * max(1.0 - factor * factor, 0.0);
    return weightedQ;
}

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
#if !MOMENT_PROBE && !MOMENT_SPECULAR
#include "/denoiser/models/spatial_diffuse_model.glsl"
#else
#include "/denoiser/models/spatial_model.glsl"
#endif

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
#if MOMENT_SPECULAR
    guide.axis = decodeNormalU(words.y);
    guide.roughness = momentRoughness(words.z);
    guide.sharpness = momentSharpness(words.z);
#endif
    MomentSpatialSum sum = MomentSpatialSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0, 0.0);
#if !MOMENT_PROBE && !MOMENT_SPECULAR
    vec2 variance = momentGatePopulation(center, momentDiffuseGatePrior);
#else
    vec2 variance = momentGateVariance(center);
#endif
    momentFilterTaps(sum, center, variance, guide, p, size);
    if (sum.mass <= 1e-15) return momentPack(center);

    float inverse = 1.0 / sum.mass;
    return momentPack(MomentState(sum.mean * inverse, sum.chroma * inverse,
        sqrt(max(sum.second * inverse, 0.0)),
        min(sqrt(max(sum.diagonal + sum.sharedQ * sum.sharedQ, 0.0)) * inverse, 1.0)));
}
