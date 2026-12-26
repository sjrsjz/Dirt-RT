#ifndef DIRT_MOMENT_GEOMETRY_GLSL
#define DIRT_MOMENT_GEOMETRY_GLSL

float momentCoordinate(float viewZ) {
    return viewZ > 0.0 ? 1.0 / max(viewZ, 1e-4) : 0.0;
}

bool momentInside(ivec2 p, ivec2 size) {
    return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, size));
}

float momentMinmod(float a, float b) {
    return a * b > 0.0 ? (abs(a) < abs(b) ? a : b) : 0.0;
}

float momentPlaneDistance(vec3 plane, ivec2 center, ivec2 tap, float viewZ) {
    float residual = abs(momentCoordinate(viewZ) - plane.x - dot(plane.yz, vec2(tap - center)));
    return min(residual / max(0.003 * abs(plane.x), 1e-8), 80.0);
}

// Preserve near-mirror roughness in the low half and reserve the high half
// for the measured angular standard deviation.
uint momentPackRoughness(float r, float scatter) {
    return packHalf2x16(vec2(clamp(r, 0.0, 1.0) * 1024.0, scatter));
}

float momentRoughness(uint words) {
    return unpackHalf2x16(words & 0x7fffu).x * (1.0 / 1024.0);
}

float momentAngularDistance(float sharpness, vec3 delta) {
    float distance = 0.5 * dot(delta, delta);
    return sharpness < 0.0 ? (distance == 0.0 ? 0.0 : 1e30) : sharpness * distance;
}

float momentDominantFactor(float noV, float roughness) {
    float a = 0.298475 * log(39.4115 - 39.0029 * roughness);
    return clamp(pow(1.0 - noV, 10.8649) * (1.0 - a) + a, 0.0, 1.0);
}

vec3 momentDominantDirection(vec3 normal, vec3 ray, float roughness) {
    float factor = momentDominantFactor(clamp(abs(dot(normal, ray)), 0.0, 1.0), roughness);
    return normalize(mix(normal, reflect(ray, normal), factor));
}

struct MomentProbeGuide {
    ivec2 representative;
    float depth;
    float coverage;
};

uvec4 momentPackProbeGuide(ivec2 p, ivec2 representative, float depth,
        float coverage, uint metadata) {
    uvec2 offset = uvec2(representative - 4 * p);
    return uvec4(floatBitsToUint(depth), metadata, offset.x | (offset.y << 2u),
        floatBitsToUint(coverage));
}

MomentProbeGuide momentReadProbeGuide(uvec4 words, ivec2 p) {
    ivec2 offset = ivec2(words.z & 3u, words.z >> 2u);
    return MomentProbeGuide(4 * p + offset, uintBitsToFloat(words.x),
        uintBitsToFloat(words.w));
}

#endif
