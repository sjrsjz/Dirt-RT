#version 460 core
#extension GL_EXT_ray_tracing : require

#include "/lib/rt/payload.glsl"

layout(location = 6) rayPayloadInEXT SurfaceRayPayload payload;
hitAttributeEXT vec2 baryCoord;

void main() {
    payload.distance = gl_HitTEXT;
    payload.geometry = rtGeometryKey(uint(gl_InstanceCustomIndexEXT), uint(gl_GeometryIndexEXT));
    payload.primitive = uint(gl_PrimitiveID);
    payload.barycentrics = baryCoord;
}
