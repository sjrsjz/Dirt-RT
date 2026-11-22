#ifndef PAYLOAD_GLSL
#define PAYLOAD_GLSL

#include "/lib/rt/payload_pack.glsl"

// Five words. Until closest-hit, barycentrics carries the input ray cone.
struct SurfaceRayPayload {
    vec2 barycentrics;
    float distance;
    uint geometry;
    uint primitive;
};

// The miss shader marks visibility. An accepted opaque or cutout hit needs
// neither a closest-hit shader nor an update to the payload.
struct SunShadowPayload {
    vec2 cone;
    uint state;
    uint transmission;
};

#endif // PAYLOAD_GLSL
