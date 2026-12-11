#ifndef DIRT_MOMENT_STATE_GLSL
#define DIRT_MOMENT_STATE_GLSL

// Native Dirt RT moment order: E[Y direction] in xyz, E[Y] in w.
// The last FP16 pair is sqrt(E[Y^2]) and q = 1/sqrt(Neff).
struct MomentState {
    vec4 mean;
    vec2 chroma;
    float rms;
    float q;
};

MomentState momentEmpty() {
    return MomentState(vec4(0.0), vec2(0.0), 0.0, 0.0);
}

bool momentValid(MomentState s) {
    return s.q > 0.0 && s.q <= 1.0 && s.mean.w >= 0.0 && s.rms >= 0.0
        && !any(isnan(s.mean)) && !any(isinf(s.mean))
        && !any(isnan(s.chroma)) && !any(isinf(s.chroma)) && !isinf(s.rms);
}

MomentState momentRead(uvec4 words) {
    vec2 stats = unpackHalf2x16(words.w);
    return MomentState(vec4(unpackHalf2x16(words.x), unpackHalf2x16(words.y)),
        unpackHalf2x16(words.z), stats.x, stats.y);
}

uvec4 momentPack(MomentState s) {
    if (!momentValid(s)) return uvec4(0u);
    vec4 mean = clamp(s.mean, vec4(-65504.0), vec4(65504.0));
    uint yz = packHalf2x16(mean.zw);
    float y = unpackHalf2x16(yz).y;
    float rms = min(max(s.rms, y), 65504.0);
    return uvec4(packHalf2x16(mean.xy), yz,
        packHalf2x16(clamp(s.chroma, vec2(-65504.0), vec2(65504.0))),
        packHalf2x16(vec2(rms, max(s.q, 5.96046447754e-8))));
}

float momentNeff(float q) {
    return q > 0.0 ? 1.0 / (q * q) : 0.0;
}

vec2 momentGatePopulation(MomentState s, float prior) {
    float q2 = s.q * s.q;
    float y2 = s.mean.w * s.mean.w;
    float population = (1.0 - q2) * max(s.rms * s.rms - y2, 0.0)
        + q2 * prior * prior * y2;
    return max(vec2(population,
        population + y2 - dot(s.mean.xyz, s.mean.xyz)), vec2(0.0));
}

vec2 momentGateVariance(MomentState s) {
    float luminance = momentGatePopulation(s, 1.8594836).x;
    // Independently packed FP16 moments can overshoot the luminance bound.
    float angular = max(s.mean.w * s.mean.w - dot(s.mean.xyz, s.mean.xyz), 0.0);
    return (s.q * s.q) * vec2(luminance, luminance + angular);
}

// qMass applies only to reconstructed samples with unknown overlap. Temporal
// innovations and the raw 4x4 reduction sum squared weighted q values instead.
struct MomentSum {
    vec4 mean;
    vec2 chroma;
    float second;
    float qMass;
    float mass;
};

MomentSum momentBeginSum() {
    return MomentSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0);
}

void momentAdd(inout MomentSum s, MomentState x, float w) {
    s.mean += w * x.mean;
    s.chroma += w * x.chroma;
    s.second += w * (x.rms * x.rms);
    s.qMass += w * x.q;
    s.mass += w;
}

MomentState momentAverage(MomentSum s) {
    if (s.mass <= 1e-20) return momentEmpty();
    float inverse = 1.0 / s.mass;
    return MomentState(s.mean * inverse, s.chroma * inverse,
        sqrt(max(s.second * inverse, 0.0)), min(s.qMass * inverse, 1.0));
}

MomentState momentMix(MomentState a, MomentState b, float alpha) {
    return MomentState(mix(a.mean, b.mean, alpha), mix(a.chroma, b.chroma, alpha),
        sqrt(max(mix(a.rms * a.rms, b.rms * b.rms, alpha), 0.0)),
        mix(a.q, b.q, alpha));
}

float momentTemporalAlpha(float currentQ, float oldQ, float coverage, float cap) {
    if (coverage <= 1e-6 || oldQ <= 0.0 || cap <= 1.0) return 1.0;
    float floorQ = inversesqrt(cap);
    float qc = max(currentQ, floorQ);
    float qh = max(oldQ, floorQ);
    if (coverage < 1.0 - 1e-6) {
        float geometricQ = qc * sqrt((1.0 - coverage) / max(coverage, 1e-20));
        qh = max(qh, min(geometricQ, 1.0));
    }

    float vc = qc * qc;
    float vh = qh * qh;
    float alpha = vh / (vc + vh);
    float target = floorQ * floorQ;
    if (vc * alpha * alpha + vh * (1.0 - alpha) * (1.0 - alpha) < target) {
        float discriminant = (vc + vh) * target - vc * vh;
        alpha = min((vh + sqrt(max(discriminant, 0.0))) / (vc + vh), 1.0);
    }
    return alpha;
}

MomentState momentTemporal(MomentState current, MomentState old, float alpha) {
    if (alpha >= 1.0) return current;
    vec2 weightedQ = vec2((1.0 - alpha) * old.q, alpha * current.q);
    return MomentState(
        mix(old.mean, current.mean, alpha),
        mix(old.chroma, current.chroma, alpha),
        sqrt(max(mix(old.rms * old.rms, current.rms * current.rms, alpha), 0.0)),
        sqrt(dot(weightedQ, weightedQ)));
}

#endif
