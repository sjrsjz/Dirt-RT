#ifndef DIRT_RT_ENTITY_PBR_GLSL
#define DIRT_RT_ENTITY_PBR_GLSL

#include "/lib/rt/mipmap.glsl"

layout(set = 0, binding = 8) uniform texture2D vltEntityPbrImages[];
layout(set = 0, binding = 9) uniform sampler vltEntityPbrSampler;
layout(std430, set = 0, binding = 10) readonly buffer VltEntityPbrIndices {
    uint slots[256];
} vltEntityPbrIndices;

// The albedo slot indexes a pair of one-based normal and specular map indices.
// Zero leaves the corresponding default material value in place.
uvec2 vltEntityPbrMapIndices(uint slot) {
    uint indices = vltEntityPbrIndices.slots[slot];
    return uvec2(indices & 0xffffu, indices >> 16u);
}

// Construct the nonuniform sampler at the texture instruction.
#define VLT_ENTITY_PBR_MAP(index) nonuniformEXT(sampler2D(vltEntityPbrImages[(index) - 1u], vltEntityPbrSampler))

vec4 rtSampleEntityPbrMap(uint mapIndex, vec2 uv, vec4 atlas,
        ivec2 size, RtTextureFilter filterValue) {
    vec4 bounds = rtEntityFilterBounds(size, atlas, filterValue.lod);
    if (filterValue.taps == 1)
        return textureLod(VLT_ENTITY_PBR_MAP(mapIndex),
            clamp(uv, bounds.xy, bounds.zw), filterValue.lod);

    float invTapCount = 1.0 / float(filterValue.taps);
    vec4 result = vec4(0.0);
    for (int tap = 0; tap < filterValue.taps; ++tap) {
        float offset = (float(tap) + 0.5) * invTapCount - 0.5;
        vec2 sampleUV = clamp(uv + filterValue.axis * offset, bounds.xy, bounds.zw);
        result += textureLod(VLT_ENTITY_PBR_MAP(mapIndex), sampleUV, filterValue.lod);
    }
    return result * invTapCount;
}

void rtSampleEntityPbr(uint slot, vec2 uv, vec4 atlas, RtTextureFootprint footprint,
        ivec2 baseSize, RtTextureFilter baseFilter, inout vec4 mappedNormal, inout vec4 specular) {
    uvec2 maps = vltEntityPbrMapIndices(slot);
    #if DEBUG_RT_FORCE_GEOMETRY_NORMAL == 0
    if (maps.x != 0u) {
        ivec2 size = textureSize(VLT_ENTITY_PBR_MAP(maps.x), 0);
        RtTextureFilter filterValue = all(equal(size, baseSize)) ? baseFilter
            : rtPrepareTextureFilter(size, atlas, footprint, false);
        mappedNormal = rtSampleEntityPbrMap(maps.x, uv, atlas, size, filterValue);
    }
    #endif
    if (maps.y != 0u) {
        ivec2 size = textureSize(VLT_ENTITY_PBR_MAP(maps.y), 0);
        RtTextureFilter filterValue = all(equal(size, baseSize)) ? baseFilter
            : rtPrepareTextureFilter(size, atlas, footprint, false);
        float smoothness = rtSampleEntityPbrMap(maps.y, uv, atlas, size, filterValue).r;
        vec4 semantic = texelFetch(VLT_ENTITY_PBR_MAP(maps.y),
            rtAtlasSemanticTexel(uv, atlas, size, false), 0);
        specular = rtResolveLabPbrSpecular(smoothness, semantic);
    }
}

#undef VLT_ENTITY_PBR_MAP
#endif
