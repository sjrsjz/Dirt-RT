#version 460 core
#extension GL_EXT_ray_tracing : require

#include "/lib/rt/payload.glsl"

layout(location = 6) rayPayloadInEXT SurfaceRayPayload payload;

void main() {
    payload.distance = -1.0;
}
