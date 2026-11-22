#version 460 core
#extension GL_EXT_ray_tracing : require

#include "/lib/rt/payload.glsl"

layout(location = 7) rayPayloadInEXT SunShadowPayload shadow;

void main() {
    shadow.state |= RT_SHADOW_MISSED;
}
