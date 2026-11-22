#ifndef DIRT_RT_HIT_COVERAGE_GLSL
#define DIRT_RT_HIT_COVERAGE_GLSL

#include "/lib/rt/hit_footprint.glsl"
#include "/lib/rt/mipmap.glsl"

layout(binding = 3) uniform sampler2D blockTex;
layout(binding = 6) uniform sampler2D entityTextures[256];

vec4 sampleCoverageTexture(sampler2D textureSampler, vec2 uv, vec4 atlas,
        bool wrapWithinAtlasBox, float coneWidth, vec3 planeNormal,
        vec3 gradientU, vec3 gradientV, uint slot, uint quadIndex, uint firstCorner, vec3 weights) {
    ivec2 size = textureSize(textureSampler, 0);
    vec3 rayDirection = gl_WorldRayDirectionEXT;
    float cosine = max(abs(dot(rayDirection, planeNormal)), 1e-4);
    float majorWorld = coneWidth / cosine;
    vec3 texelGradU = gradientU * float(size.x);
    vec3 texelGradV = gradientV * float(size.y);
    float texelsSquared = majorWorld * majorWorld
        * (dot(texelGradU, texelGradU) + dot(texelGradV, texelGradV));
    // With at most one texel of support, any cone orientation selects one
    // mip-0 tap. Avoid the tangent fetch and full ellipse in this case.
    RtTextureFilter filterValue = RtTextureFilter(vec2(0.0), 0.0, 1);
    if (texelsSquared > 1.0) {
        vec3 minorDirection = cross(rayDirection, planeNormal);
        vec3 tangent = dot(minorDirection, minorDirection) < 1e-12
            ? rtHitTangent(slot, quadIndex, firstCorner, weights) : vec3(0.0);
        RtTextureFootprint footprint = rtSecondaryTextureFootprint(coneWidth,
            rayDirection, planeNormal, tangent, gradientU, gradientV);
        filterValue = rtPrepareTextureFilter(size, atlas, footprint, wrapWithinAtlasBox);
    }
    return rtSampleAnisotropic(textureSampler, uv, atlas, size, filterValue, wrapWithinAtlasBox);
}

vec4 sampleHitCoverage(uint slot, uint quadIndex, uint firstCorner, uint blockTag,
        vec2 barycentrics, float coneWidth) {
    int entityTexture = rtEntityTextureIndex(blockTag);
    bool entity = entityTexture >= 0;
    vec3 weights = rtHitWeights(barycentrics);
    mat3x2 uv = rtTriangleUVs(slot, quadIndex, firstCorner);
    vec2 uvHit = uv * weights;
    vec4 atlas = rtTriangleAtlas(slot, quadIndex, firstCorner, uv, entity);
    vec3 gradientU, gradientV;
    rtHitTextureGradients(slot, quadIndex, firstCorner, mat2(uv[1] - uv[0], uv[2] - uv[0]),
        entity, gradientU, gradientV);
    vec3 planeNormal = cross(gradientU, gradientV);
    if (dot(planeNormal, planeNormal) > 1e-20) {
        planeNormal = normalize(planeNormal);
    } else {
        planeNormal = rtHitNormal(slot, quadIndex, firstCorner, weights);
    }
    if (entity) {
        return sampleCoverageTexture(entityTextures[nonuniformEXT(entityTexture)], uvHit, atlas,
            false, coneWidth, planeNormal, gradientU, gradientV, slot, quadIndex, firstCorner, weights);
    }
    return sampleCoverageTexture(blockTex, uvHit, atlas, true, coneWidth,
        planeNormal, gradientU, gradientV, slot, quadIndex, firstCorner, weights);
}

#endif // DIRT_RT_HIT_COVERAGE_GLSL
