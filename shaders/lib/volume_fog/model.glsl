#ifndef DIRT_RT_VOLUME_FOG_MODEL_GLSL
#define DIRT_RT_VOLUME_FOG_MODEL_GLSL

#include "/lib/constants.glsl"

const float FOG_BASE_Y = 63.0;
const float FOG_SCALE_HEIGHT = 24.0;
const float FOG_SINGLE_SCATTER_ALBEDO = 0.9;
const float FOG_PHASE_G = 0.65;

float fogExtinctionAt(float worldY, float rain) {
    return VOLUMETRIC_FOG_EXTINCTION * mix(1.0, 3.0, rain)
        * exp(-max(worldY - FOG_BASE_Y, 0.0) / FOG_SCALE_HEIGHT);
}

// Extinction is constant below sea level and falls exponentially above it.
// Split a segment at that boundary and integrate each part in world units.
float fogSegmentOpticalDepth(float worldY, float directionY, float distance, float rain) {
    float endY = worldY + distance * directionY;
    float lowY = min(worldY, endY);
    float highY = max(worldY, endY);
    float heightDifference = highY - lowY;
    if (heightDifference < 1e-3) {
        return distance * fogExtinctionAt(0.5 * (worldY + endY), rain);
    }
    float below = clamp((FOG_BASE_Y - lowY) / heightDifference, 0.0, 1.0);
    float aboveLowY = max(lowY, FOG_BASE_Y);
    float aboveHeight = max(highY - aboveLowY, 0.0);
    float delta = aboveHeight / FOG_SCALE_HEIGHT;
    float mean = delta < 0.002 ? 1.0 - 0.5 * delta : (1.0 - exp(-delta)) / delta;
    return distance * (below * fogExtinctionAt(FOG_BASE_Y, rain)
        + (1.0 - below) * fogExtinctionAt(aboveLowY, rain) * mean);
}

float fogLightTransmittance(float worldY, float directionY, float rain) {
    return exp(-fogSegmentOpticalDepth(worldY, directionY, VOLUMETRIC_FOG_DISTANCE, rain));
}

float fogOpacity(float opticalDepth) {
    return opticalDepth < 0.002
        ? opticalDepth * (1.0 - 0.5 * opticalDepth) : 1.0 - exp(-opticalDepth);
}

float fogPhase(float cosine) {
    float g2 = FOG_PHASE_G * FOG_PHASE_G;
    float inverseRoot = inversesqrt(1.0 + g2 - 2.0 * FOG_PHASE_G * clamp(cosine, -1.0, 1.0));
    return ((1.0 - g2) / (4.0 * PI)) * inverseRoot * inverseRoot * inverseRoot;
}

#endif
