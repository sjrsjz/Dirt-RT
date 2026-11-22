#ifndef DIRT_RT_VOLUME_FOG_INTEGRATE_GLSL
#define DIRT_RT_VOLUME_FOG_INTEGRATE_GLSL

#include "/lib/atmosphere/luts.glsl"
#include "/lib/volume_fog/model.glsl"
#include "/lib/volume_fog/shadow.glsl"
#include "/lib/common/blue_noise.glsl"

uniform sampler2D solarFogShadowSampler;

const int FOG_VIEW_STEPS = 8;
const int FOG_EDGE_STEPS = 4;
const uint SOLAR_FOG_READY = 0x53464F47u;

bool fogSunAvailable() {
    return all(equal(solarShadowImageFrame, uvec2(uint(frame_id), FOG_SHADOW_READY)));
}

float fogShadowBilinear(vec4 depths, vec2 texelFraction, float receiverDepth) {
    vec4 lit = step(vec4(receiverDepth), depths);
    return mix(mix(lit.w, lit.z, texelFraction.x),
        mix(lit.x, lit.y, texelFraction.x), texelFraction.y);
}

float fogShadowTap(vec2 uv, vec2 size, float receiverDepth) {
    return fogShadowBilinear(textureGather(solarFogShadowSampler, uv), fract(uv * size - 0.5), receiverDepth);
}

float fogSunVisibility(vec3 point, vec2 size, vec2 uvPerBlock, float depthPerBlock) {
    if (point.z <= 0.0) return 1.0;
    if (point.z >= 1.0 || any(lessThanEqual(point.xy, vec2(0.0)))
            || any(greaterThanEqual(point.xy, vec2(1.0)))) return 0.0;

    float receiver = point.z - 0.05 * depthPerBlock;
    vec4 center = textureGather(solarFogShadowSampler, point.xy);
    ivec2 base = ivec2(floor(point.xy * size - 0.5));
    ivec2 low = max(base - 2, ivec2(0));
    ivec2 high = min(base + 3, ivec2(size) - 1);
    vec4 outer = vec4(texelFetch(solarFogShadowSampler, low, 0).r,
        texelFetch(solarFogShadowSampler, ivec2(high.x, low.y), 0).r,
        texelFetch(solarFogShadowSampler, high, 0).r,
        texelFetch(solarFogShadowSampler, ivec2(low.x, high.y), 0).r);
    vec4 blockedCenter = 1.0 - step(vec4(receiver), center);
    vec4 blockedOuter = 1.0 - step(vec4(receiver), outer);
    float count = dot(blockedCenter + blockedOuter, vec4(1.0));
    if (count == 0.0 || count == 8.0) return 1.0 - 0.125 * count;

    float blocker = (dot(center, blockedCenter) + dot(outer, blockedOuter)) / count;
    float gap = max((point.z - blocker) / depthPerBlock, 0.0);
    vec2 radius = min(gap * EARTH_SUN_ANGULAR_RADIUS_TAN * uvPerBlock, 4.0 / size);
    if (max(radius.x * size.x, radius.y * size.y) < 0.75)
        return fogShadowBilinear(center, fract(point.xy * size - 0.5), receiver);

    // Four fixed samples match the second moment of a uniform solar disc.
    vec2 offset = 0.5 * radius;
    return 0.25 * (fogShadowTap(point.xy + offset, size, receiver)
        + fogShadowTap(point.xy - offset, size, receiver)
        + fogShadowTap(point.xy + vec2(-offset.x, offset.y), size, receiver)
        + fogShadowTap(point.xy + vec2(offset.x, -offset.y), size, receiver));
}

float fogViewLength(float primaryDistance) {
    return primaryDistance < 0.0 ? VOLUMETRIC_FOG_DISTANCE
        : min(primaryDistance, VOLUMETRIC_FOG_DISTANCE);
}

// Return disk visibility and light transmittance averaged with the camera
// path's scattering weight. Full-resolution composition applies actual opacity.
vec3 integrateFogSun(vec3 direction, float distance, int steps, float phase) {
    if (distance <= 0.0 || !fogSunAvailable()) return vec3(0.0);
    vec3 sun = atmosphereLuts.sunDirection;
    float originY = camPos.y;
    float rain = atmosphereLuts.rain;
    vec3 airStart = sampleAtmosphereTransmittance(atmosphereAltitude(originY), sun.y);
    vec3 airEnd = sampleAtmosphereTransmittance(atmosphereAltitude(originY + direction.y * distance), sun.y);
    if (dot(airStart + airEnd, vec3(1.0)) <= 1e-7) return vec3(0.0);

    vec4 projectX = fogShadowAtlas.projectX;
    vec4 projectY = fogShadowAtlas.projectY;
    vec4 projectZ = fogShadowAtlas.projectZ;
    vec3 origin = vec3(projectX.w, projectY.w, projectZ.w);
    vec3 ray = vec3(dot(projectX.xyz, direction), dot(projectY.xyz, direction), dot(projectZ.xyz, direction));
    vec2 size = vec2(FOG_SHADOW_WIDTH);
    vec2 uvPerBlock = vec2(1.0 / FOG_SHADOW_DIAMETER);
    float depthPerBlock = 1.0 / FOG_SHADOW_TRACE_LENGTH;

    float stepLength = distance / float(steps);
    float stepHeight = direction.y * stepLength;
    float front = 1.0;
    float weightSum = 0.0;
    vec3 lightSum = vec3(0.0);
    for (int i = 0; i < steps; ++i) {
        float y = originY + float(i) * stepHeight;
        float opacity = fogOpacity(fogSegmentOpticalDepth(y, direction.y, stepLength, rain));
        float weight = front * opacity;
        front *= 1.0 - opacity;
        weightSum += weight;
        if (weight <= 1e-7) continue;

        // Rotate the spatially blue-noise phase between strata. The analytic
        // segment weights still cover exactly the path ending at the surface.
        float jitter = fract(phase + float(i) * 0.61803398875);
        float sampleIndex = float(i) + jitter;
        float visibility = fogSunVisibility(origin + ray * (stepLength * sampleIndex), size, uvPerBlock, depthPerBlock);
        if (visibility <= 0.0) continue;

        float sunTransmittance = fogLightTransmittance(y + jitter * stepHeight, sun.y, rain);
        lightSum += mix(airStart, airEnd, sampleIndex / float(steps))
            * (weight * visibility * sunTransmittance);
    }
    return lightSum / max(weightSum, 1e-7);
}

#endif
