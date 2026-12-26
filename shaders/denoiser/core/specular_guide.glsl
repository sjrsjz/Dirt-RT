#ifndef DIRT_MOMENT_SPECULAR_GUIDE_GLSL
#define DIRT_MOMENT_SPECULAR_GUIDE_GLSL

#include "/lib/buffers/frame_data.glsl"

float momentViewAngularVariance(ivec2 pixel, ivec2 size) {
    vec2 pixelToClip = 2.0 / vec2(size);
    // Match the pixel-center RT grid used by reconstructPrimaryRay.
    vec2 clip = (vec2(pixel) + 0.5) * pixelToClip - 1.0;
    vec3 ray = (rtInverseViewProjection * vec4(clip, 0.0, 1.0)).xyz;
    vec3 dx = rtInverseViewProjection[0].xyz * pixelToClip.x;
    vec3 dy = rtInverseViewProjection[1].xyz * pixelToClip.y;
    float inverseLength2 = 1.0 / dot(ray, ray);
    vec2 projection = vec2(dot(ray, dx), dot(ray, dy));

    // Differentiate the normalized ray. Fixed-normal reflection preserves
    // both derivative lengths.
    float trace = inverseLength2 * (dot(dx, dx) + dot(dy, dy)
        - inverseLength2 * dot(projection, projection));
    return max(0.5 * trace, 0.0);
}

float momentSpecularLobeVariance(float roughness, float pixelVariance) {
    float r2 = roughness * roughness;
    float r4 = r2 * r2;
    return fma(1.0 - r4, pixelVariance, r4);
}

// Bhattacharyya overlap of two pixel-regularized spherical Gaussian reflection lobes.
float momentSpecularLobeOverlap(vec3 axisA, float varA, vec3 axisB, float varB) {
    float sumVar = max(varA + varB, 1e-20);
    float widthMatch = 2.0 * sqrt(max(varA * varB, 0.0)) / sumVar;
    vec3 delta = axisA - axisB;
    return widthMatch * exp(-min(0.25 * dot(delta, delta) / sumVar, 80.0));
}

float momentSpecularFootprintSharpness(ivec2 p, ivec2 size, float roughness,
        float scatter, float kernelVariance) {
    float r2 = roughness * roughness;
    float r4 = r2 * r2;
    float projectedVariance = momentViewAngularVariance(p, size) * (kernelVariance + 1.0 / 3.0);
    float footprintVariance = fma(scatter, scatter, projectedVariance);
    float material = 1.0 - r4;
    float width = fma(material, footprintVariance, r4);
    return width > 0.0 ? material / width : -1.0;
}

#endif
