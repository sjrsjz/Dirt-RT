#ifndef MAXENT_ENCODE_GLSL
#define MAXENT_ENCODE_GLSL

#include "/lib/lighting/maxent.glsl"
#include "/lib/lighting/hemisphere_g4.glsl"

// ===========================================================================
// MaxEnt light encoding — application-layer encode/decode/project/compose
//
// These are higher-level utilities built on top of the core MaxEnt math library
// (maxent.glsl). They handle:
//   - RGB-to-MaxEnt encoding (radiance_to_maxent)
//   - Irradiance reconstruction (project_maxent_irradiance)
//   - MaxEntEncoding composition (mix, init, scale, accumulate)
//   - MaxEntEncoding ⇄ packed vec3 (for SSBO/texture I/O)
// ===========================================================================

struct MaxEntEncoding {
    vec4 maxEntY;
    vec2 CoCg;
};

MaxEntEncoding radiance_to_maxent(vec3 color, vec3 dir)
{
    MaxEntEncoding result;
    float Y = dot(color, vec3(0.25, 0.5, 0.25));
    float Co = 0.5 * color.r - 0.5 * color.b;
    float Cg = -0.25 * color.r + 0.5 * color.g - 0.25 * color.b;
    result.CoCg = vec2(Co, Cg);
    result.maxEntY = vec4(dir * Y, Y);
    return result;
}

vec3 maxent_total_rgb(MaxEntEncoding encoded) {
    float y = encoded.maxEntY.w;
    float t = y - encoded.CoCg.y;
    return vec3(t + encoded.CoCg.x, y + encoded.CoCg.y, t - encoded.CoCg.x);
}

vec3 project_maxent_irradiance(MaxEntEncoding encoded, vec3 N)
{
    float total_omega = encoded.maxEntY.w;
    if (total_omega <= 1e-10) return vec3(0.0);

    float irradiance = maxent_irradiance(encoded.maxEntY, N);
    float attenuation = irradiance / total_omega;

    return max(maxent_total_rgb(encoded) * attenuation, vec3(0.0));
}

// Decoder-only feasibility handling. Never project the stored/filterable
// moments: their linear interpolation and estimator statistics stay intact.
// Returns irradiance before material albedo and the Lambertian 1/pi.
float maxent_hemisphere_irradiance(vec4 encoded, vec3 Ng, vec3 Ns) {
    float omega = encoded.w;
    if (omega <= 1e-8 || any(isnan(encoded)) || any(isinf(encoded)))
        return 0.0;
    vec3 mean = encoded.xyz / omega;
    float signedB = dot(mean, Ng);
    vec3 tangent = mean - signedB * Ng;
    float b = max(signedB, 0.0);
    // Project only the query state onto the closed hemisphere moment cone.
    // A hard sphere fallback at b=1e-4 caused large brightness steps while
    // reprojected history converged. Stored/filterable moments stay linear.
    mean = tangent + b * Ng;
    float magnitude = length(mean);
    // Match EON's FP16 directional-atom tolerance. Normalize moments that
    // round outside the unit ball instead of feeding them to the inverse.
    if (magnitude >= 1.0 - 2e-3)
        return omega * max(dot(mean / magnitude, Ns), 0.0);
    float d = sqrt(max(1.0 - dot(tangent, tangent), 1e-12));
    float relativeHeight = b / d;
    if (relativeHeight >= 0.002)
        return omega * hemisphere_g4_cosine_response(mean, Ng, Ns);
    // The elementary interior expression is ill-conditioned in FP32 near
    // b=0. Use its analytic horizon limit with a small normal-moment term;
    // this preserves the aligned response b and the first-moment symmetry.
    float grazing = hemisphere_g4_horizon_response(tangent, Ng, Ns)
        + b * max(dot(Ng, Ns), 0.0);
    if (relativeHeight <= 0.0005)
        return omega * clamp(grazing, 0.0, 1.0);
    float interior = hemisphere_g4_cosine_response(mean, Ng, Ns);
    float blend = smoothstep(0.0005, 0.002, relativeHeight);
    return omega * clamp(mix(grazing, interior, blend), 0.0, 1.0);
}

vec3 project_hemisphere_irradiance(MaxEntEncoding encoded, vec3 Ng, vec3 Ns) {
    float omega = encoded.maxEntY.w;
    if (omega <= 1e-8) return vec3(0.0);
    float response = maxent_hemisphere_irradiance(encoded.maxEntY, Ng, Ns) / omega;
    float t = omega - encoded.CoCg.y;
    vec3 totalRgb = vec3(t + encoded.CoCg.x, omega + encoded.CoCg.y,
        t - encoded.CoCg.x);
    return max(totalRgb, vec3(0.0)) * response;
}

// MaxEnt composition primitives
MaxEntEncoding mix_maxent(MaxEntEncoding a, MaxEntEncoding b, float s) {
    MaxEntEncoding result;
    result.maxEntY = mix(a.maxEntY, b.maxEntY, s);
    result.CoCg = mix(a.CoCg, b.CoCg, s);
    return result;
}

MaxEntEncoding init_maxent() {
    MaxEntEncoding result;
    result.maxEntY = vec4(0.0);
    result.CoCg = vec2(0.0);
    return result;
}

MaxEntEncoding scale_maxent(MaxEntEncoding A, float x) {
    MaxEntEncoding tmp;
    tmp.CoCg = A.CoCg * x;
    tmp.maxEntY = A.maxEntY * x;
    return tmp;
}

void accumulate_maxent(inout MaxEntEncoding accum, MaxEntEncoding b, float scale) {
    accum.maxEntY += b.maxEntY * scale;
    accum.CoCg += b.CoCg * scale;
}

// MaxEntEncoding ⇄ packed vec3 (for 3-float SSBO/texture storage)
vec3 packMaxEnt(MaxEntEncoding encoded) {
    float s0 = uintBitsToFloat(packHalf2x16(vec2(encoded.maxEntY.x, encoded.maxEntY.y)));
    float s1 = uintBitsToFloat(packHalf2x16(vec2(encoded.maxEntY.z, encoded.maxEntY.w)));
    float s2 = uintBitsToFloat(packHalf2x16(vec2(encoded.CoCg.x, encoded.CoCg.y)));
    return vec3(s0, s1, s2);
}

MaxEntEncoding unpackMaxEnt(float s0, float s1, float s2) {
    MaxEntEncoding encoded;
    vec2 v0 = unpackHalf2x16(floatBitsToUint(s0));
    vec2 v1 = unpackHalf2x16(floatBitsToUint(s1));
    vec2 v2 = unpackHalf2x16(floatBitsToUint(s2));
    encoded.maxEntY = vec4(v0.x, v0.y, v1.x, v1.y);
    encoded.CoCg = v2;
    return encoded;
}

MaxEntEncoding unpackMaxEnt(vec3 s) {
    return unpackMaxEnt(s.x, s.y, s.z);
}

#endif // MAXENT_ENCODE_GLSL
