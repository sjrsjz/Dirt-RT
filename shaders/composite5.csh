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

const float FOG_HISTORY_LIMIT = 12.0;

uvec4 fetchFogHistoryTexel(bool readB, ivec2 coord) {
    return readB ? imageLoad(solarFogHalfB, coord)
                 : imageLoad(solarFogHalf, coord);
}

// Return the temporal mean and its effective frame count. Confidence scales
// the history blend itself so a long history cannot override a poor match.
vec4 accumulateFogHistory(bool readB, ivec2 halfSize, vec3 direction,
        float reprojDepth, float surfaceDistance, float shaftToSurface, vec3 current) {
    vec4 fresh = vec4(current, 1.0);
    vec3 camDelta = camPos - prevRaytracingCamPos;
    vec3 prevRelativePos = direction * reprojDepth + camDelta;
    vec4 prevClip = rtPrevViewProjection * vec4(prevRelativePos, 1.0);
    if (prevClip.w <= 1e-6 || any(isnan(prevClip)) || any(isinf(prevClip))) return fresh;

    vec2 prevUV = prevClip.xy / prevClip.w * 0.5 + 0.5;
    if (any(lessThan(prevUV, vec2(0.0))) || any(greaterThan(prevUV, vec2(1.0)))) return fresh;
    vec2 resolutionF = vec2(resolution_global);
    vec2 prevHalfPos = (prevUV * resolutionF - 1.5) * 0.5;
    ivec2 base = ivec2(floor(prevHalfPos));
    vec2 f = fract(prevHalfPos);

    vec3 prevEndpoint = direction * surfaceDistance + camDelta;
    float prevDistance = length(prevEndpoint);
    float expectedSurface = fogViewLength(prevEndpoint / max(prevDistance, 1e-6), prevDistance);
    float prevShaftDist = length(prevRelativePos);
    float sigmaPos = max(0.35, 0.015 * prevShaftDist);
    float sigmaSurface = max(0.5, 0.05 * expectedSurface);
    const float sigmaView = 0.10; // chord length, approximately 5.7 degrees

    // Bilinear reconstruction already restricts lateral position to one
    // half-res texel. Compare radial position along the reprojected ray,
    // so subpixel jitter does not masquerade as shaft or camera motion.
    vec3 viewError = (prevRelativePos / prevShaftDist - direction) / sigmaView;
    float viewError2 = dot(viewError, viewError);
    vec4 history = vec4(0.0);
    float confidence = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        vec2 spatial = mix(1.0 - f, f, vec2(offset));
        ivec2 coord = clamp(base + offset, ivec2(0), halfSize - 1);
        uvec4 encoded = fetchFogHistoryTexel(readB, coord);
        vec2 depths = uintBitsToFloat(encoded.zw);
        vec4 sampleValue = fogIncidentHistory(encoded);
        if (depths.y < 0.0 || depths.y > depths.x || sampleValue.a < 1.0
                || any(isnan(depths)) || any(isinf(depths))
                || any(isnan(sampleValue)) || any(isinf(sampleValue))) continue;

        float posError = (depths.x - depths.y - prevShaftDist) / sigmaPos;
        float surfaceError = (depths.x - expectedSurface) / sigmaSurface;
        float sigmaGap = max(0.75, 0.08 * min(depths.y, shaftToSurface));
        float gapError = (depths.y - shaftToSurface) / sigmaGap;
        float error2 = posError * posError + viewError2
            + surfaceError * surfaceError + gapError * gapError;
        float weight = spatial.x * spatial.y * exp(-0.5 * error2);
        history += sampleValue * weight;
        confidence += weight;
    }
    if (!(confidence > 1e-6)) return fresh;
    history /= confidence;
    float n = min(history.a, FOG_HISTORY_LIMIT - 1.0);
    float blend = clamp(confidence, 0.0, 1.0) * n / (n + 1.0);
    return vec4(mix(current, history.rgb, blend), 1.0 / (1.0 - blend));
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
    vec3 direction = reconstructPrimaryRay(pixel);
    float distance = fogViewLength(direction, readPrimaryDistance(pixel));

    // Spatio-temporal blue noise phase (golden-ratio temporal offset).
    float baseBlue = screenBlueNoise(uvec2(halfPixel), 0u).r;
    float phase = fract(baseBlue + float(uint(frame_id) & 255u) * 0.61803398875);

    float reprojDepth;
    bool hasShaft;
    vec3 incident = integrateFogSun(direction, distance, phase, reprojDepth, hasShaft);
    float shaftToSurface = hasShaft ? max(distance - reprojDepth, 0.0) : -1.0;

    bool writeA = (uint(frame_id) & 1u) == 0u;
    bool historyValid = all(equal(solarFogPrevFrame, uvec2(uint(frame_id - 1), SOLAR_FOG_READY)));
    vec4 temporal = vec4(incident, hasShaft ? 1.0 : 0.0);
    if (hasShaft && historyValid) {
        temporal = accumulateFogHistory(writeA, halfSize, direction, reprojDepth,
            distance, shaftToSurface, incident);
    }

    uvec4 outValue = packSolarFogHalf(temporal.rgb, temporal.a, distance, shaftToSurface);
    if (writeA)
        imageStore(solarFogHalf, halfPixel, outValue);
    else
        imageStore(solarFogHalfB, halfPixel, outValue);
#endif
}
