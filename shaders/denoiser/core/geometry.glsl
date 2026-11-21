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

// Keep significant bits for near-mirror roughness and cache its inverse.
uint momentPackRoughness(float r) {
    r = clamp(r, 0.0, 1.0);
    float scaledInverse = r > 0.0 ? 1.0 / (max(r, 3.16227766016838e-8) * 1024.0) : 0.0;
    return packHalf2x16(vec2(r * 1024.0, scaledInverse)) & 0x7fff7fffu;
}

float momentRoughness(uint words) {
    return unpackHalf2x16(words & 0x7fffu).x * (1.0 / 1024.0);
}

float momentSharpness(uint words) {
    float inverse = unpackHalf2x16(words & 0x7fff0000u).y * 1024.0;
    float inverse2 = inverse * inverse;
    return min(inverse2 * inverse2, 1e30) - 1.0;
}

float momentAngularDistance(float sharpness, vec3 delta) {
    float distance = 0.5 * dot(delta, delta);
    return sharpness < 0.0 ? (distance == 0.0 ? 0.0 : 1e30) : sharpness * distance;
}

float momentDominantFactor(float noV, float roughness) {
    float a = 0.298475 * log(39.4115 - 39.0029 * roughness);
    return clamp(pow(1.0 - noV, 10.8649) * (1.0 - a) + a, 0.0, 1.0);
}

struct MomentProbeGuide {
    ivec2 representative;
    float depth;
    float coverage;
};

uvec4 momentPackProbeGuide(ivec2 p, ivec2 representative, float depth,
        float coverage, uint axis, float roughness) {
    uvec2 offset = uvec2(representative - 4 * p);
    uint x = ((offset.x & 1u) << 15u) | ((offset.x & 2u) << 30u);
    return uvec4(floatBitsToUint(depth), axis, momentPackRoughness(roughness) | x,
        floatBitsToUint(coverage) | (offset.y << 30u));
}

MomentProbeGuide momentReadProbeGuide(uvec4 words, ivec2 p) {
    int x = int(((words.z >> 15u) & 1u) | ((words.z >> 30u) & 2u));
    float coverage = uintBitsToFloat(words.w & 0x3fffffffu);
    return MomentProbeGuide(4 * p + ivec2(x, int(words.w >> 30u)),
        uintBitsToFloat(words.x), coverage);
}

#endif
