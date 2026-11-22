#version 460 core
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_ARB_shader_texture_lod : enable

#include "/lib/rt/payload.glsl"
#include "/lib/rt/hit_coverage.glsl"

layout(location = 6) rayPayloadInEXT SurfaceRayPayload payload;
hitAttributeEXT vec2 baryCoord;

void main() {
    uint geometry = rtGeometryKey(uint(gl_InstanceCustomIndexEXT), uint(gl_GeometryIndexEXT));
    uint slot = rtGeometrySlot(geometry);
    uint primitive = uint(gl_PrimitiveID);
    uint quadIndex = primitive >> 1u;
    uint firstCorner = 1u + (primitive & 1u);
    uint blockTag = RT_QUAD_VERTEX(slot, quadIndex, 0u).blockAndMidBlock.x;
    if (surfaceTraceSkipsTransmissive(payload.barycentrics) && isTransmissiveBlock(rtBlockID(blockTag))) {
        ignoreIntersectionEXT;
        return;
    }

    float coneWidth = abs(payload.barycentrics.x) + gl_HitTEXT * payload.barycentrics.y;
    vec4 albedo = sampleHitCoverage(slot, quadIndex, firstCorner, blockTag,
        baryCoord, coneWidth);
    if (albedo.a < 0.1) ignoreIntersectionEXT;
}
