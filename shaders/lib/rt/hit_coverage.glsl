#ifndef DIRT_RT_HIT_COVERAGE_GLSL
#define DIRT_RT_HIT_COVERAGE_GLSL

#include "/lib/rt/geometry_access.glsl"
#include "/lib/rt/mipmap.glsl"

layout(binding = 3) uniform sampler2D blockTex;
layout(binding = 6) uniform sampler2D entityTextures[256];

vec4 sampleCoverageTexture(sampler2D textureSampler, vec2 uv, vec4 atlas,
        bool wrapWithinAtlasBox, float coneWidth) {
    ivec2 size = textureSize(textureSampler, 0);
    float maxLod = wrapWithinAtlasBox
        ? rtMaxSpriteLod(size, atlas)
        : rtEntitySafeLod(size, atlas);
    // Estimate isotropic mip level from the ray-cone width and sprite density.
    // Avoids vertex-position fetches, dUV/dP Jacobians, and multi-tap aniso in any-hit.
    vec2 spriteTexels = max(atlas.zw * vec2(size), vec2(1.0));
    float coneTexels = coneWidth * max(spriteTexels.x, spriteTexels.y);
    float lod = clamp(log2(max(coneTexels, 1.0)), 0.0, maxLod);
    if (wrapWithinAtlasBox) {
        vec2 invExtent = 1.0 / max(atlas.zw, vec2(1e-12));
        vec2 local = fract((uv - atlas.xy) * invExtent);
        vec2 inset = min(0.5 * exp2(ceil(lod)) / vec2(size), 0.5 * atlas.zw);
        vec2 sampleUV = clamp(atlas.xy + local * atlas.zw,
            atlas.xy + inset, atlas.xy + atlas.zw - inset);
        return textureLod(textureSampler, sampleUV, lod);
    }
    vec4 bounds = rtEntityFilterBounds(size, atlas, lod);
    return textureLod(textureSampler, clamp(uv, bounds.xy, bounds.zw), lod);
}

vec4 sampleHitCoverage(uint slot, uint quadIndex, uint firstCorner, uint blockTag,
        vec2 barycentrics, float coneWidth) {
    int entityTexture = rtEntityTextureIndex(blockTag);
    bool entity = entityTexture >= 0;
    vec3 weights = rtHitWeights(barycentrics);
    mat3x2 uv = rtTriangleUVs(slot, quadIndex, firstCorner);
    vec2 uvHit = uv * weights;
    vec4 atlas = rtTriangleAtlas(slot, quadIndex, firstCorner, uv, entity);
    if (entity) {
        return sampleCoverageTexture(entityTextures[nonuniformEXT(entityTexture)],
            uvHit, atlas, false, coneWidth);
    }
    return sampleCoverageTexture(blockTex, uvHit, atlas, true, coneWidth);
}

#endif // DIRT_RT_HIT_COVERAGE_GLSL
