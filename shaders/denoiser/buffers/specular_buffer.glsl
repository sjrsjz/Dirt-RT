#ifndef BUFFERS_SPECULAR_BUFFER_GLSL
#define BUFFERS_SPECULAR_BUFFER_GLSL

#include "/lib/buffers/addr.glsl"
#include "/denoiser/debug/debug_buffer.glsl"
#include "/lib/common/pack_half.glsl"
#include "/denoiser/core/state.glsl"
#include "/lib/common/oct_encode.glsl"

// Reflection has no current-frame position plane. Primary position is
// reconstructed from the compact G-buffer. Before continuation tracing, ray0
// uses N4 for the surface-reprojected guiding proposal. After tracing,
// reflection reprojection reuses N4 for coverage, packed hit distance and
// filtered history q increment, material roughness retention, and raw history q increment.
#define SPEC_N_LIGHT     0u
#define SPEC_N_HISTGEO   1u
#define SPEC_N_HISTLIGHT 2u
#define SPEC_N_HISTMETA  3u
#define SPEC_N_MOMENT_REPROJECTION 4u
#define SPEC_N_PREPARED_SURFACE_DENOISED 4u

// Inverse hit distance representation u = 1 / (d + d0):
//   u < 0.0  : invalid / no reflection ray traced
//   u == 0.0 : environment / sky hit (d -> infinity)
//   u > 0.0  : finite geometry hit at d = max(1/u - d0, 0)
const float SPECULAR_INV_HIT_OFFSET = 0.25;
const float SPECULAR_INV_HIT_SKY_THRESHOLD =
    1.0 / (min(VPROJDIST_SKY, 65504.0) * 0.99 + SPECULAR_INV_HIT_OFFSET);

bool specularInvHitValid(float invHit) {
    return invHit >= 0.0 && !isnan(invHit) && !isinf(invHit);
}

bool specularInvHitEnvironment(float invHit) {
    return invHit >= 0.0 && invHit <= SPECULAR_INV_HIT_SKY_THRESHOLD;
}

float specularEncodeInvHit(float hitDistance) {
    if (!(hitDistance > 0.0) || isinf(hitDistance)) return -1.0;
    if (hitDistance >= min(VPROJDIST_SKY, 65504.0) * 0.99) return 0.0;
    return 1.0 / (hitDistance + SPECULAR_INV_HIT_OFFSET);
}

float specularDecodeHitDistance(float invHit) {
    if (!specularInvHitValid(invHit)) return 0.0;
    if (invHit <= SPECULAR_INV_HIT_SKY_THRESHOLD) return VPROJDIST_SKY;
    return max(1.0 / invHit - SPECULAR_INV_HIT_OFFSET, 0.0);
}

// The four-parameter MaxEnt state stores the energy-weighted first directional moment in xyz and
// total luminance energy in w. CoCg is deliberately scalar/angularly shared.
struct SpecularMaxEnt {
    vec4 maxEntY;
    vec2 CoCg;
};

// Version the reflection history whenever its stored lighting measure or
// temporal estimator changes. Ray tracing uses the same signature to reject
// stale guide taps before sampling them.
uint specularHistoryMaterialSignature(uint materialID) {
    return materialID ^ 0x5c01u;
}

uint packMaxEntHistoryNormalMaterial(vec3 n, uint materialID) {
    n = normalize(n);
    vec2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0)
        p = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0),
            greaterThanEqual(p, vec2(0.0)));
    uint oct8 = packSnorm4x8(vec4(p, 0.0, 0.0)) & 0xffffu;
    return oct8 | ((materialID & 0xffffu) << 16u);
}

uint packSpecularVirtualNormal(vec3 n) {
    n = normalize(n);
    vec2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0)
        p = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0),
            greaterThanEqual(p, vec2(0.0)));
    uint word = packSnorm4x8(vec4(p, 0.0, 0.0)) & 0xffffu;
    // SNORM8 encodes the cardinal axes exactly. Reserve zero for a miss
    // and use the unused -128 byte pair for the positive Z direction.
    return word == 0u ? 0x8080u : word;
}

vec3 unpackSpecularVirtualNormal(uint word) {
    vec2 f = word == 0x8080u ? vec2(0.0) : unpackSnorm4x8(word).xy;
    vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0),
            greaterThanEqual(n.xy, vec2(0.0)));
    return normalize(n);
}

void unpackMaxEntHistoryNormalMaterial(uint word, out vec3 n,
        out uint materialID) {
    vec2 f = unpackSnorm4x8(word & 0xffffu).xy;
    n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0),
            greaterThanEqual(n.xy, vec2(0.0)));
    n = normalize(n);
    materialID = word >> 16u;
}

SpecularMaxEnt emptySpecularMaxEnt() {
    SpecularMaxEnt s;
    s.maxEntY = vec4(0.0);
    s.CoCg = vec2(0.0);
    return s;
}

SpecularMaxEnt sanitizeSpecularMaxEnt(SpecularMaxEnt s) {
    if (any(isnan(s.maxEntY)) || any(isinf(s.maxEntY)) ||
            any(isnan(s.CoCg)) || any(isinf(s.CoCg)))
        return emptySpecularMaxEnt();
    // Storage sanitation is componentwise only. Directional/chroma feasibility is a decoder concern and must not
    // alter the linear encoder or latent moments.
    s.maxEntY = clamp(s.maxEntY, vec4(-65504.0), vec4(65504.0));
    s.CoCg = clamp(s.CoCg, vec2(-65504.0), vec2(65504.0));
    return s;
}

SpecularMaxEnt specularMaxEntFromRgbDirection(vec3 color, vec3 direction) {
    color = max(color, vec3(0.0));
    SpecularMaxEnt s;
    float Y = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float l2 = dot(direction, direction);
    vec3 d = l2 > 1e-20 ? direction * inversesqrt(l2) : vec3(0.0);
    s.maxEntY = vec4(d * Y, Y);
    s.CoCg = vec2(0.5 * color.r - 0.5 * color.b,
        -0.25 * color.r + 0.5 * color.g - 0.25 * color.b);
    return s;
}

// Exact inverse of the Rec.709 Y + CoCg transform used by
// specularMaxEntFromRgbDirection(). This is not the conventional YCoCg
// inverse, whose Y row is (0.25, 0.5, 0.25).
vec3 specularRec709YCoCgToRgb(float Y, vec2 CoCg) {
    float Co = CoCg.x;
    float Cg = CoCg.y;
    return vec3(
        Y + 0.8596 * Co - 1.4304 * Cg,
        Y - 0.1404 * Co + 0.5696 * Cg,
        Y - 1.1404 * Co - 1.4304 * Cg);
}

vec3 specularMaxEntTotalRgb(SpecularMaxEnt s) {
    return max(specularRec709YCoCgToRgb(s.maxEntY.w, s.CoCg),
        vec3(0.0));
}

uvec3 packSpecularMaxEnt(SpecularMaxEnt s) {
    s = sanitizeSpecularMaxEnt(s);
    return uvec3(packHalf2x16(s.maxEntY.xy),
        packHalf2x16(s.maxEntY.zw), packHalf2x16(s.CoCg));
}

SpecularMaxEnt unpackSpecularMaxEnt(uvec3 p) {
    SpecularMaxEnt s;
    vec2 xy = unpackHalf2x16(p.x);
    vec2 zw = unpackHalf2x16(p.y);
    s.maxEntY = vec4(xy, zw);
    s.CoCg = unpackHalf2x16(p.z);
    return sanitizeSpecularMaxEnt(s);
}

// N=0 stores MaxEnt Y and CoCg. The raw metadata packs ray hit distance and
// the virtual plane normal. Reprojection replaces N=0 with the previous raw
// temporal moments in current pixel coordinates. Publication writes final
// light, virtual distance and display validity.
void writeReflMaxEnt(uvec2 xy, SpecularMaxEnt signal,
        float hitDistance, float debugWeight) {
    uvec3 p = packSpecularMaxEnt(signal);
    uint metadata = packHalf2x16(clamp(vec2(hitDistance, debugWeight),
        vec2(-65504.0), vec2(65504.0)));
    reflectBuffer.data[addr(SPEC_N_LIGHT, xy)] = uvec4(p, metadata);
}

void writeReflMaxEntSample(uvec2 xy, SpecularMaxEnt signal,
        float invHit, vec3 sampledDirection, uint virtualNormal) {
    uvec3 p = packSpecularMaxEnt(signal);
    float encoded = (isnan(invHit) || isinf(invHit) || invHit < 0.0)
        ? -1.0 : clamp(invHit, 0.0, 1.0 / SPECULAR_INV_HIT_OFFSET);
    uint metadata = (packHalf2x16(vec2(encoded, 0.0)) & 0xffffu)
        | (virtualNormal << 16u);
    reflectBuffer.data[addr(SPEC_N_LIGHT, xy)] = uvec4(p, metadata);
    debugWriteReflectionSampleDirection(xy, sampledDirection);
}

void readReflMaxEntSample(uvec2 xy, out SpecularMaxEnt signal,
        out float invHit, out uint virtualNormal) {
    uvec4 words = reflectBuffer.data[addr(SPEC_N_LIGHT, xy)];
    signal = unpackSpecularMaxEnt(words.xyz);
    invHit = unpackHalf2x16(words.w & 0xffffu).x;
    virtualNormal = words.w >> 16u;
}

void readReflMaxEnt(uvec2 xy, out SpecularMaxEnt signal,
        out float hitDistance, out float debugWeight) {
    uvec4 p = reflectBuffer.data[addr(SPEC_N_LIGHT, xy)];
    signal = unpackSpecularMaxEnt(p.xyz);
    vec2 hd = unpackHalf2x16(p.w);
    hitDistance = max(hd.x, 0.0);
    debugWeight = hd.y;
}

// N1: primary surface geometry plus FP16 inverse hit distance and roughness.
// N2: raw temporal moments. N3: complete filtered moments for the next
// frame's response detector and path guide.
void writeMomentSpecularTemporalHistory(uvec2 xy, uvec4 words,
        vec3 position, vec3 normal, uint material, float invHit, float roughness) {
    if (words.w == 0u) {
        reflectBuffer.data[addr(SPEC_N_HISTGEO, xy)] = uvec4(0u);
        reflectBuffer.data[addr(SPEC_N_HISTLIGHT, xy)] = uvec4(0u);
        return;
    }
    float distance = length(position);
    vec3 direction = distance > 1e-8 ? position / distance : vec3(0.0, 0.0, -1.0);
    float encodedInvHit = specularInvHitValid(invHit)
        ? clamp(invHit, 0.0, 1.0 / SPECULAR_INV_HIT_OFFSET) : -1.0;
    reflectBuffer.data[addr(SPEC_N_HISTGEO, xy)] = uvec4(floatBitsToUint(distance),
        encodeNormalU(direction), packMaxEntHistoryNormalMaterial(normal, material),
        pack2HalfClampedU(encodedInvHit, clamp(roughness, 0.0, 1.0)));
    reflectBuffer.data[addr(SPEC_N_HISTLIGHT, xy)] = words;
}

bool readMaxEntSpecularDenoisedHistory(uvec2 xy, out SpecularMaxEnt signal) {
    MomentState state = momentRead(reflectBuffer.data[addr(SPEC_N_HISTMETA, xy)]);
    signal = SpecularMaxEnt(state.mean, state.chroma);
    return momentValid(state);
}

// Guiding needs the reprojected mean and its geometric support. The post
// reprojector gathers full moments from its own accepted raw/filtered taps.
void writeMaxEntSpecularPreparedSurfaceDenoised(uvec2 xy,
        SpecularMaxEnt signal, float coverage) {
    reflectBuffer.data[addr(SPEC_N_PREPARED_SURFACE_DENOISED, xy)] =
        uvec4(packSpecularMaxEnt(signal), floatBitsToUint(clamp(coverage, 0.0, 1.0)));
}

void writeMaxEntSpecularPreparedSurfaceDenoisedInvalid(uvec2 xy) {
    reflectBuffer.data[addr(SPEC_N_PREPARED_SURFACE_DENOISED, xy)] = uvec4(0u);
}

bool readMaxEntSpecularPreparedSurfaceDenoised(uvec2 xy,
        out SpecularMaxEnt signal, out float validCoverage) {
    uvec4 words = reflectBuffer.data[addr(SPEC_N_PREPARED_SURFACE_DENOISED, xy)];
    signal = unpackSpecularMaxEnt(words.xyz);
    validCoverage = uintBitsToFloat(words.w);
    return validCoverage > 0.0 && validCoverage <= 1.0;
}

#endif
