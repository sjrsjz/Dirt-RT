#ifndef DIRT_MOMENT_SPECULAR_GEOMETRY_GLSL
#define DIRT_MOMENT_SPECULAR_GEOMETRY_GLSL

// Primary surface geometry used by mirror reprojection and publication.
#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"

struct MaxEntGeometry {
    vec3 position;
    vec3 normal;
    float distance;
    float roughness;
    uint materialID;
    bool valid;
};

MaxEntGeometry maxentLoadGeometry(uvec2 pixel) {
    uvec4 words = readPrimaryGeometryWords(pixel);
    MaxEntGeometry g;
    float ggxAlpha;
    int materialID;
    unpackPrimaryGeometry(words, pixel, g.position, g.distance, g.normal,
        ggxAlpha, materialID);
    g.roughness = sqrt(clamp(ggxAlpha, 0.0, 1.0));
    g.materialID = uint(max(materialID, 0));
    g.valid = g.distance >= 0.0 && !isnan(g.distance)
        && !isinf(g.distance);
    return g;
}

vec3 maxentSafeNormalize(vec3 v, vec3 fallback) {
    float l2 = dot(v, v);
    return l2 > 1e-20 ? v * inversesqrt(l2) : fallback;
}

vec2 maxentProjectPrevious(vec4 previousRelativePosition) {
    vec4 clip = rtPrevViewProjection * previousRelativePosition;
    if (clip.w <= 1e-8 || any(isnan(clip)) || any(isinf(clip)))
        return vec2(-2.0);
    return clip.xy / clip.w * 0.5 + 0.5;
}

vec2 maxentProjectPrevious(vec3 currentRelativePosition, vec3 cameraDelta) {
    return maxentProjectPrevious(vec4(currentRelativePosition + cameraDelta, 1.0));
}

float maxentSpecLobeTanHalfAngle(float roughness, float volumeFraction) {
    roughness = clamp(roughness, 0.0, 1.0);
    volumeFraction = clamp(volumeFraction, 0.0, 1.0);
    return roughness * roughness * volumeFraction /
        max(1.0 - volumeFraction, 1e-6);
}

#endif // DIRT_MOMENT_SPECULAR_GEOMETRY_GLSL
