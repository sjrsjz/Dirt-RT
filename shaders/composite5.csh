#version 430 core

layout(local_size_x = 8, local_size_y = 8) in;
// Iris applies this scale before dividing by the compute workgroup size.
const vec2 workGroupsRender = vec2(0.5, 0.5);

#include "/lib/constants.glsl"
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/buffers/gbuffer.glsl"
#include "/lib/volume_fog/integrate.glsl"
#include "/lib/common/blue_noise.glsl"

layout(rgba32ui) uniform uimage2D solarFogHalf;
layout(rgba32ui) uniform uimage2D solarFogHalfB;
uniform vec2 resolution;

const float FOG_TAA_MAX_BLEND = 0.88;

uvec4 fetchFogHistoryTexel(bool readB, ivec2 coord) {
    return readB ? imageLoad(solarFogHalfB, coord)
                 : imageLoad(solarFogHalf, coord);
}

float evaluateFogHistoryTapWeight(float spatialWeight, float histSurfaceDist,
        float histShaftToSurface, float expectedSurfaceDist, float curShaftToSurface) {
    // Reject history pixels that missed any lit shaft surface.
    if (histShaftToSurface < 0.0) return 0.0;

    // Reject across primary geometry discontinuities (camera-motion compensated).
    float distError = abs(histSurfaceDist - expectedSurfaceDist);
    float distTol = max(1.5, 0.12 * expectedSurfaceDist);
    float distWeight = max(1.0 - distError / distTol, 0.0);

    // Reject across shaft-surface to geometry-surface distance jumps
    // (translation-invariant along the ray; catches overlapping shaft edges and occluders).
    float gapError = abs(histShaftToSurface - curShaftToSurface);
    float gapTol = max(1.5, 0.12 * min(curShaftToSurface, histShaftToSurface));
    float gapWeight = max(1.0 - gapError / gapTol, 0.0);

    return spatialWeight * (distWeight * distWeight) * (gapWeight * gapWeight);
}

bool reprojectFogHistory(bool readB, ivec2 halfSize, vec3 direction,
        float reprojDepth, float surfaceDistance, float shaftToSurface,
        out vec3 historyIncident, out float blendWeight) {
    historyIncident = vec3(0.0);
    blendWeight = 0.0;

    vec3 camDelta = camPos - prevRaytracingCamPos;
    vec3 prevRelativePos = direction * reprojDepth + camDelta;
    vec4 prevClip = rtPrevViewProjection * vec4(prevRelativePos, 1.0);
    if (prevClip.w <= 1e-6 || any(isnan(prevClip)) || any(isinf(prevClip))) return false;

    vec2 prevUV = prevClip.xy / prevClip.w * 0.5 + 0.5;
    if (any(lessThan(prevUV, vec2(0.0))) || any(greaterThan(prevUV, vec2(1.0)))) return false;

    // Match composite5's half-res pixel center (2 * halfPixel + 1 + 0.5 in full-res coords).
    vec2 prevHalfPos = (prevUV * vec2(resolution_global) - 1.5) * 0.5;
    ivec2 base = ivec2(floor(prevHalfPos));
    vec2 f = fract(prevHalfPos);
    ivec2 last = halfSize - 1;

    vec3 incA, incB, incC, incD;
    float surfA, surfB, surfC, surfD;
    float gapA, gapB, gapC, gapD;
    unpackSolarFogHalf(fetchFogHistoryTexel(readB, clamp(base, ivec2(0), last)), incA, surfA, gapA);
    unpackSolarFogHalf(fetchFogHistoryTexel(readB, clamp(base + ivec2(1, 0), ivec2(0), last)), incB, surfB, gapB);
    unpackSolarFogHalf(fetchFogHistoryTexel(readB, clamp(base + ivec2(0, 1), ivec2(0), last)), incC, surfC, gapC);
    unpackSolarFogHalf(fetchFogHistoryTexel(readB, clamp(base + ivec2(1, 1), ivec2(0), last)), incD, surfD, gapD);

    float expectedSurfaceDist = min(length(direction * surfaceDistance + camDelta), VOLUMETRIC_FOG_DISTANCE);

    float wA = evaluateFogHistoryTapWeight((1.0 - f.x) * (1.0 - f.y), surfA, gapA, expectedSurfaceDist, shaftToSurface);
    float wB = evaluateFogHistoryTapWeight(f.x * (1.0 - f.y),         surfB, gapB, expectedSurfaceDist, shaftToSurface);
    float wC = evaluateFogHistoryTapWeight((1.0 - f.x) * f.y,         surfC, gapC, expectedSurfaceDist, shaftToSurface);
    float wD = evaluateFogHistoryTapWeight(f.x * f.y,                 surfD, gapD, expectedSurfaceDist, shaftToSurface);

    float total = wA + wB + wC + wD;
    if (total <= 1e-4) return false;

    historyIncident = (incA * wA + incB * wB + incC * wC + incD * wD) / total;
    if (any(isnan(historyIncident)) || any(isinf(historyIncident))) return false;

    blendWeight = FOG_TAA_MAX_BLEND * clamp(total, 0.0, 1.0);
    return true;
}
#endif

void main() {
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    ivec2 halfPixel = ivec2(gl_GlobalInvocationID.xy);
    bool ready = world_type_global == WORLD_OVERWORLD && eye_medium_global == 0u
        && atmosphereLuts.ready == ATMOSPHERE_READY
        && all(equal(resolution_global, uvec2(resolution)));
    if (all(equal(halfPixel, ivec2(0))))
        solarFogFrame = uvec2(uint(frame_id), ready ? SOLAR_FOG_READY : 0u);
    ivec2 halfSize = imageSize(solarFogHalf);
    if (!ready || !fogSunAvailable() || any(greaterThanEqual(halfPixel, halfSize))) return;

    uvec2 pixel = min(uvec2(halfPixel) * 2u + 1u, resolution_global - 1u);
    float distance = fogViewLength(readPrimaryDistance(pixel));
    vec3 direction = reconstructPrimaryRay(pixel);

    // Spatio-temporal blue noise phase (golden-ratio temporal offset).
    float baseBlue = screenBlueNoise(uvec2(halfPixel), 0u).r;
    float phase = fract(baseBlue + float(uint(frame_id) & 255u) * 0.61803398875);

    float reprojDepth;
    bool hasShaft;
    vec3 incident = integrateFogSun(direction, distance, phase, reprojDepth, hasShaft);
    float shaftToSurface = hasShaft ? max(distance - reprojDepth, 0.0) : -1.0;

    bool writeA = (uint(frame_id) & 1u) == 0u;
    bool historyValid = all(equal(solarFogPrevFrame, uvec2(uint(frame_id - 1), SOLAR_FOG_READY)));
    if (hasShaft && historyValid) {
        vec3 historyIncident;
        float blendWeight;
        if (reprojectFogHistory(writeA, halfSize, direction, reprojDepth, distance,
                shaftToSurface, historyIncident, blendWeight)) {
            incident = mix(incident, historyIncident, blendWeight);
        }
    }

    uvec4 outValue = packSolarFogHalf(incident, distance, shaftToSurface);
    if (writeA)
        imageStore(solarFogHalf, halfPixel, outValue);
    else
        imageStore(solarFogHalfB, halfPixel, outValue);
#endif
}
