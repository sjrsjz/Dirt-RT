#ifndef DIRT_RT_HIT_FOOTPRINT_GLSL
#define DIRT_RT_HIT_FOOTPRINT_GLSL

#include "/lib/rt/geometry_access.glsl"

// Vulkanite stores chunk positions as fixed point and entity positions as
// IEEE FP16 bit patterns.
vec3 rtDecodeObjectPosition(uvec2 position, bool entity) {
    if (entity)
        return vec3(unpackHalf2x16(position.x), unpackHalf2x16(position.y).x);
    return vec3(position.x & 0xffffu, position.x >> 16u, position.y & 0xffffu)
        * (1.0 / 2048.0) - 8.0;
}

void rtHitTextureGradients(uint slot, uint quadIndex, uint firstCorner, mat2 deltaUV,
        bool entity, out vec3 gradientU, out vec3 gradientV) {
    vec3 p0 = rtDecodeObjectPosition(RT_QUAD_VERTEX(slot, quadIndex, 0u).position, entity);
    vec3 p1 = rtDecodeObjectPosition(RT_QUAD_VERTEX(slot, quadIndex, firstCorner).position, entity);
    vec3 p2 = rtDecodeObjectPosition(RT_QUAD_VERTEX(slot, quadIndex, firstCorner + 1u).position, entity);

    // Vulkanite bakes orientation into the vertices and writes a translation
    // for each TLAS instance. The stored edges are already world-oriented.
    vec3 edge1 = p1 - p0;
    vec3 edge2 = p2 - p0;
    vec3 twiceAreaNormal = cross(edge1, edge2);
    float inverseAreaSquared = 1.0 / max(dot(twiceAreaNormal, twiceAreaNormal), 1e-20);
    vec3 reciprocal1 = cross(edge2, twiceAreaNormal) * inverseAreaSquared;
    vec3 reciprocal2 = cross(twiceAreaNormal, edge1) * inverseAreaSquared;
    gradientU = reciprocal1 * deltaUV[0].x + reciprocal2 * deltaUV[1].x;
    gradientV = reciprocal1 * deltaUV[0].y + reciprocal2 * deltaUV[1].y;
}

#endif // DIRT_RT_HIT_FOOTPRINT_GLSL
