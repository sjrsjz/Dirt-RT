#version 430 core

layout(local_size_x = 8, local_size_y = 8) in;
const vec2 workGroupsRender = vec2(0.5, 0.5);

#include "/lib/constants.glsl"
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/volume_fog/integrate.glsl"

layout(rgba32ui) uniform uimage2D solarFogHalf;
layout(rgba32ui) uniform uimage2D solarFogHalfB;

uvec4 readFogTemporal(bool readA, ivec2 pixel) {
    return readA ? imageLoad(solarFogHalf, pixel) : imageLoad(solarFogHalfB, pixel);
}

vec3 filterFogShaft(bool readA, ivec2 pixel, ivec2 size, uvec4 center) {
    vec3 incident = fogIncidentHistory(center).rgb;
    vec2 depths = uintBitsToFloat(center.zw);
    if (depths.y < 0.0) return incident;

    // Homogeneous screen-space direction toward the sun vanishing point.
    // Avoid dividing by clip.w so offscreen and grazing suns work too.
    vec4 sun = rtViewProjection * vec4(atmosphereLuts.sunDirection, 0.0);
    vec2 ndcPixels = 2.0 * (2.0 * vec2(pixel) + 1.5) - vec2(resolution_global);
    vec2 axis = sun.xy * vec2(resolution_global) - sun.w * ndcPixels;
    float major = max(abs(axis.x), abs(axis.y));
    if (major < 1e-5) return incident;
    axis /= major; // One distinct texel per step even on a diagonal.

    const float sigma = 1.5; // half-resolution pixels
    vec2 depthSigma = max(vec2(0.5, 1.0), depths * vec2(0.035, 0.15));
    vec3 sum = incident;
    float total = 1.0;
    for (int i = -3; i <= 3; ++i) {
        if (i == 0) continue;
        ivec2 offset = ivec2(round(float(i) * axis));
        ivec2 tap = pixel + offset;
        if (any(lessThan(tap, ivec2(0))) || any(greaterThanEqual(tap, size))) continue;
        uvec4 value = readFogTemporal(readA, tap);
        vec2 tapDepths = uintBitsToFloat(value.zw);
        if (tapDepths.y < 0.0) continue;
        vec2 delta = (tapDepths - depths) / depthSigma;
        float r2 = dot(vec2(offset), vec2(offset)) / (sigma * sigma);
        float w = exp(-0.5 * (r2 + dot(delta, delta)));
        sum += w * fogIncidentHistory(value).rgb;
        total += w;
    }
    return sum / total;
}
#endif

void main() {
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(solarFogHalf);
    if (any(greaterThanEqual(pixel, size)) || !fogSunAvailable()
            || any(notEqual(solarFogFrame, uvec2(uint(frame_id), SOLAR_FOG_READY)))) return;

    // composite5 consumed the previous history. Reuse it for display only,
    // preserving the unfiltered temporal estimate for the next frame.
    bool readA = (uint(frame_id) & 1u) == 0u;
    uvec4 center = readFogTemporal(readA, pixel);
    vec3 filtered = filterFogShaft(readA, pixel, size, center);
    uvec4 display = uvec4(packHalf2x16(filtered.rg), packHalf2x16(vec2(filtered.b, 0.0)), center.zw);
    if (readA) imageStore(solarFogHalfB, pixel, display);
    else imageStore(solarFogHalf, pixel, display);
#endif
}
