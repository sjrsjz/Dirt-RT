#ifndef DIRT_RT_GEOMETRY_ACCESS_GLSL
#define DIRT_RT_GEOMETRY_ACCESS_GLSL

#include "/lib/settings.glsl"
#include "/lib/rt/data.glsl"

#if defined(VULKANITE_DH) && RT_DH
#define DIRT_RT_DH
#include "/lib/rt/vulkanite/distant_horizons.glsl"
#endif
#include "/lib/rt/payload_pack.glsl"

layout(std430, set = 1, binding = 0) readonly buffer Quads {
    Quad quads[];
} geometryBuffers[];

// Read just the fields needed by the current stage through the same 40-byte
// Vulkanite vertex layout. The primitive indexes one of the quad's two triangles.
#define RT_QUAD_VERTEX(slot, quadIndex, corner) \
    geometryBuffers[nonuniformEXT(slot)].quads[quadIndex].vertices[corner]

vec3 rtHitWeights(vec2 barycentrics) {
    return vec3(1.0 - barycentrics.x - barycentrics.y, barycentrics);
}

vec2 rtDecodeVertexUV(uint word) {
    return vec2(word & 0xffffu, word >> 16u) * (1.0 / 65536.0);
}

int rtBlockID(uint tag) {
    return bitfieldExtract(int(tag), 0, 16);
}

int rtEntityTextureIndex(uint tag) {
    return rtBlockID(tag) == -2 ? bitfieldExtract(int(tag), 16, 16) - 1 : -1;
}

mat3x2 rtTriangleUVs(uint slot, uint quadIndex, uint firstCorner) {
    return mat3x2(
        rtDecodeVertexUV(RT_QUAD_VERTEX(slot, quadIndex, 0u).colorAndUV.y),
        rtDecodeVertexUV(RT_QUAD_VERTEX(slot, quadIndex, firstCorner).colorAndUV.y),
        rtDecodeVertexUV(RT_QUAD_VERTEX(slot, quadIndex, firstCorner + 1u).colorAndUV.y));
}

vec4 rtTriangleAtlas(uint slot, uint quadIndex, uint firstCorner, mat3x2 uv, bool entity) {
    vec2 low = min(uv[0], min(uv[1], uv[2]));
    vec2 high = max(uv[0], max(uv[1], uv[2]));
    if (entity) {
        // Both triangles in a skin quad use the entire island.
        uint otherCorner = firstCorner == 1u ? 3u : 1u;
        vec2 otherUV = rtDecodeVertexUV(RT_QUAD_VERTEX(slot, quadIndex, otherCorner).colorAndUV.y);
        low = min(low, otherUV);
        high = max(high, otherUV);
    }
    return vec4(low, high - low);
}

vec3 rtDecodeVertexDirection(uint word) {
    return vec3(bitfieldExtract(int(word), 0, 8), bitfieldExtract(int(word), 8, 8),
        bitfieldExtract(int(word), 16, 8));
}

vec3 rtHitNormal(uint slot, uint quadIndex, uint firstCorner, vec3 weights) {
    vec3 n0 = rtDecodeVertexDirection(RT_QUAD_VERTEX(slot, quadIndex, 0u).tangentAndNormal.y);
    vec3 n1 = rtDecodeVertexDirection(RT_QUAD_VERTEX(slot, quadIndex, firstCorner).tangentAndNormal.y);
    vec3 n2 = rtDecodeVertexDirection(RT_QUAD_VERTEX(slot, quadIndex, firstCorner + 1u).tangentAndNormal.y);
    return normalize(n0 * weights.x + n1 * weights.y + n2 * weights.z);
}

vec3 rtHitTangent(uint slot, uint quadIndex, uint firstCorner, vec3 weights) {
    vec3 t0 = rtDecodeVertexDirection(RT_QUAD_VERTEX(slot, quadIndex, 0u).tangentAndNormal.x);
    vec3 t1 = rtDecodeVertexDirection(RT_QUAD_VERTEX(slot, quadIndex, firstCorner).tangentAndNormal.x);
    vec3 t2 = rtDecodeVertexDirection(RT_QUAD_VERTEX(slot, quadIndex, firstCorner + 1u).tangentAndNormal.x);
    return normalize(t0 * weights.x + t1 * weights.y + t2 * weights.z);
}

vec3 rtTexturePlaneNormal(vec3 gradientU, vec3 gradientV, vec3 fallback) {
    vec3 n = cross(gradientU, gradientV);
    return dot(n, n) > 1e-20 ? normalize(n) : fallback;
}

#endif // DIRT_RT_GEOMETRY_ACCESS_GLSL
