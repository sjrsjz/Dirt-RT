#ifndef DIRT_RT_SCREEN_SPECULAR_CACHE_GLSL
#define DIRT_RT_SCREEN_SPECULAR_CACHE_GLSL

#include "/denoiser/buffers/specular_buffer.glsl"

bool screenSpecularEligible(float alpha) {
    return RADIANCE_CACHE_SCREEN_SPECULAR_THRESHOLD > 0.0
        && alpha >= RADIANCE_CACHE_SCREEN_SPECULAR_THRESHOLD && !isDeltaSpecular(alpha);
}

// Integral of the GGX VNDF reflection PDF above the shading hemisphere.
// At normal incidence it is 1/(1+alpha^2). The remaining probability
// produces below-surface draws and is absent from the stored q*Li signal.
float screenVndfMass(float NoV, float alpha) {
    float a2 = alpha * alpha;
    float b = NoV * (1.0 - a2);
    return (b + (2.0 * a2 + b * b) * inversesqrt(4.0 * a2 + b * b))
        / (NoV + GGX_smithRoot(NoV, alpha));
}

// Uniform illumination response of this renderer's height-correlated GGX.
// Fit of unit Fresnel and sqrt(Schlick bias) for alpha >= .30, NoV >= .10.
// tools/audit_screen_specular_cache.py checks against solid-angle quadrature.
vec3 screenGgxEnvironment(float v, float a, vec3 f0) {
    vec4 x = vec4(1.0, v, v * v, v * v * v);
    vec3 y = vec3(1.0, a, a * a);
    float energy = dot(y, vec3(
        dot(x, vec4(0.962032, -0.546657, 1.844198, -1.010600)),
        dot(x, vec4(-0.022895, -0.647262, -2.424732, 1.769769)),
        dot(x, vec4(-0.059167, -0.258362, 2.062182, -1.372208))));
    float biasRoot = dot(y, vec3(
        dot(x, vec4(0.570457, -0.705004, -0.232073, 0.372652)),
        dot(x, vec4(-0.709098, 0.458578, 1.427150, -1.172891)),
        dot(x, vec4(0.337248, -0.202952, -0.798525, 0.659386))));
    return f0 * energy + (1.0 - f0) * (biasRoot * biasRoot);
}

// N3 stores q_old * Li. Interpolate between a broad environment and
// a directional source. Only the latter needs a pointwise q_new/q_old.
// N1 stores the geometric normal, so reject strong normal maps.
bool resolveScreenSpecular(SpecularMaxEnt signal, vec3 previousWo, vec3 wo,
        vec3 ng, vec3 ns, float previousAlpha, float alpha, vec3 f0, out vec3 lighting) {
    lighting = vec3(0.0);
    float previousNoV = dot(ns, previousWo);
    float NoV = dot(ns, wo);
    if (min(previousNoV, NoV) < 0.1 || dot(ns, ng) < 0.9
            || dot(previousWo, wo) < 1.0 - 2.0 * alpha * alpha) return false;
    if (!(signal.maxEntY.w > 1e-8)) return false;
    vec3 mean = signal.maxEntY.xyz / signal.maxEntY.w;
    float meanNoL = min(dot(ns, mean), 1.0);
    if (!(meanNoL > 1e-4) || dot(ng, mean) <= 0.0) return false;
    vec3 total = specularMaxEntTotalRgb(signal);
    vec3 broad = vec3(0.0);
    float directional = 1.0;
    if (alpha >= 0.30) {
        // Approximate the first-moment length of uniform light under q_old.
        float base = 1.0 / (1.0 + previousAlpha) + 0.02;
        directional = smoothstep(base, 1.0, length(mean));
        broad = screenGgxEnvironment(NoV, alpha, f0) / screenVndfMass(previousNoV, previousAlpha);
        if (directional == 0.0) {
            lighting = total * broad;
            return !any(isnan(lighting)) && !any(isinf(lighting));
        }
    }
    vec3 wi = normalize(mean);
    float oldDen = previousNoV + GGX_smithRoot(previousNoV, previousAlpha);
    float rootV = GGX_smithRoot(NoV, alpha);
    float oldQ = evaluateSpecularVndfPdf(previousWo, wi, ns, previousAlpha, oldDen);
    float newQ = evaluateSpecularVndfPdf(wo, wi, ns, alpha, NoV + rootV);
    if (!(oldQ > 0.0 && newQ >= 0.5 * oldQ && newQ <= 2.0 * oldQ)) return false;

    float visibility = GGX_G2(NoV, dot(ns, wi), alpha);
    vec3 F = reflectanceColor(f0, sqrt(max(0.0, 0.5 + 0.5 * dot(wo, wi)))).rgb;
    lighting = total * mix(broad, F * (visibility * newQ / oldQ), directional);
    return !any(isnan(lighting)) && !any(isinf(lighting));
}

bool readScreenSpecularCache(vec3 positionInHistory, vec3 ng, vec3 ns, vec3 wo,
        uint materialID, float alpha, vec3 f0, uint currentFrame, out vec3 lighting) {
    lighting = vec3(0.0);
    // ray4 publishes the current camera only after ray1 and ray2 finish.
    if (uint(frame_id) != currentFrame - 1u) return false;
    vec4 clip = rtViewProjection * vec4(positionInHistory, 1.0);
    if (!(clip.w > 1e-8) || any(isnan(clip)) || any(isinf(clip))) return false;
    vec3 uvz = clip.xyz / clip.w * 0.5 + 0.5;
    if (any(lessThan(uvz, vec3(0.0))) || any(greaterThanEqual(uvz.xy, vec2(1.0)))
            || uvz.z > 1.0) return false;
    // One nearest filtered donor. Blending four different q_old measures
    // before view correction would discard their separate view directions.
    uvec2 p = uvec2(uvz.xy * vec2(resolution_global));
    uvec4 history = reflectBuffer.data[addr(SPEC_N_HISTGEO, p)];
    float distance = uintBitsToFloat(history.x);
    if (!(distance > 0.0) || isinf(distance)) return false;
    vec3 normal;
    uint signature;
    unpackMaxEntHistoryNormalMaterial(history.z, normal, signature);
    if (signature != specularHistoryMaterialSignature(materialID) || dot(ng, normal) < 0.95)
        return false;
    float perceptual = unpackHalf2x16(history.w).y;
    float oldAlpha = perceptual * perceptual;
    if (!(abs(oldAlpha - alpha) <= 0.1 * alpha + 0.001)
            || oldAlpha + 0.001 < RADIANCE_CACHE_SCREEN_SPECULAR_THRESHOLD) return false;
    vec3 ray = decodeNormalU(history.y);
    vec2 pitch = 2.0 * clip.w
        / max(abs(rtProjectionParams.xy) * vec2(resolution_global), vec2(1e-8));
    float tolerance = max(0.001, 0.5 * max(pitch.x, pitch.y));
    if (abs(dot(ng, ray * distance - positionInHistory)) > tolerance) return false;
    SpecularMaxEnt signal;
    if (!readMaxEntSpecularDenoisedHistory(p, signal)) return false;
    return resolveScreenSpecular(signal, -ray, wo, ng, ns, oldAlpha, alpha, f0, lighting);
}

#endif
