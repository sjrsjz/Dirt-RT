#version 460 core
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_ARB_shader_texture_lod : enable

#include "/lib/rt/payload.glsl"
#include "/lib/rt/volume_extinction.glsl"
#include "/lib/rt/hit_coverage.glsl"

layout(location = 7) rayPayloadInEXT SunShadowPayload shadow;
hitAttributeEXT vec2 baryCoord;

void main() {
    uint slot = rtGeometrySlot(rtGeometryKey(uint(gl_InstanceCustomIndexEXT), uint(gl_GeometryIndexEXT)));
    uint primitive = uint(gl_PrimitiveID);
    uint quadIndex = primitive >> 1u;
    uint firstCorner = 1u + (primitive & 1u);
    float t = gl_HitTEXT;
    int blockID;
    vec4 albedo;
    #ifdef DIRT_RT_DH
    if ((uint(gl_InstanceCustomIndexEXT) & VLT_DH_FLAG) != 0u) {
        VltDhHit dh = vltDhLoad(uint(gl_InstanceCustomIndexEXT), primitive, baryCoord);
        if (vltDhCovered(gl_WorldRayOriginEXT + t * gl_WorldRayDirectionEXT, dh.normal)) {
            ignoreIntersectionEXT;
            return;
        }
        albedo = dh.color;
        blockID = dh.materialId == VLT_DH_WATER ? BLOCK_WATER : 0;
    } else
    #endif
    {
        uint blockTag = RT_QUAD_VERTEX(slot, quadIndex, 0u).blockAndMidBlock.x;
        blockID = rtBlockID(blockTag);
        albedo = sampleHitCoverage(slot, quadIndex, firstCorner, blockTag,
            baryCoord, shadow.cone.x + t * shadow.cone.y);
    }
    if (albedo.a < 0.1) {
        ignoreIntersectionEXT;
        return;
    }

    if (isTransmissiveBlock(blockID)) {
        bool inside = (shadow.state & RT_SHADOW_INSIDE) != 0u;
        int medium;
        vec3 transmittance = unpackSunShadowTransmission(shadow.transmission, medium);
        if (inside) {
            float previousDistance = unpackHalf2x16(shadow.state).x;
            transmittance = applyVolumeExtinction(transmittance,
                clamp(t - previousDistance, 0.0, 100.0), albedo, medium);
        }
        shadow.transmission = packSunShadowTransmission(transmittance, blockID);
        shadow.state = packSunShadowState(t, !inside);
        ignoreIntersectionEXT;
    }
}
