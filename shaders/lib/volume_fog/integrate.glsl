#ifndef DIRT_RT_VOLUME_FOG_INTEGRATE_GLSL
#define DIRT_RT_VOLUME_FOG_INTEGRATE_GLSL

#include "/lib/atmosphere/luts.glsl"
#include "/lib/volume_fog/model.glsl"
#include "/lib/volume_fog/shadow.glsl"
#include "/lib/math/hash.glsl"

uniform sampler2D solarFogShadowBoundsSampler;

const int FOG_EDGE_STEPS = 4;
const int FOG_REFINEMENT_BUDGET = 6;
const float FOG_REFINEMENT_THRESHOLD = 1.0 / 128.0;
const uint SOLAR_FOG_READY = 0x53464F47u;

struct FogSunRay {
    vec3 lightOrigin;
    vec3 lightDirection;
    vec3 airStart;
    vec3 airEnd;
    float worldY;
    float vertical;
    float sunY;
    float rain;
    float inverseDistance;
    float viewWeight;
};

struct FogUnresolvedInterval {
    vec2 span;
    float weight;
    int cellSize;
};

struct FogSunIntegral {
    vec3 light;
    vec4 pendingStarts;
    vec4 pendingEnds;
    vec4 pendingWeights;
    vec4 pendingSizes;
    vec4 fallbackPositions;
    float fallbackWeight;
    float phase;
    int fallbackCount;
};

bool fogSunAvailable() {
    return all(equal(solarShadowImageFrame, uvec2(uint(frame_id), FOG_SHADOW_READY)));
}

float fogViewLength(float primaryDistance) {
    return primaryDistance < 0.0 ? VOLUMETRIC_FOG_DISTANCE
        : min(primaryDistance, VOLUMETRIC_FOG_DISTANCE);
}

bool prepareFogSunRay(vec3 direction, float distance, out FogSunRay ray) {
    if (distance <= 0.0 || !fogSunAvailable()) return false;

    ray.worldY = camPos.y;
    ray.vertical = direction.y;
    ray.sunY = atmosphereLuts.sunDirection.y;
    ray.rain = atmosphereLuts.rain;
    ray.viewWeight = fogOpacity(fogSegmentOpticalDepth(ray.worldY, ray.vertical, distance, ray.rain));
    if (ray.viewWeight <= 1e-7) return false;

    ray.airStart = sampleAtmosphereTransmittance(atmosphereAltitude(ray.worldY), ray.sunY);
    ray.airEnd = sampleAtmosphereTransmittance(
        atmosphereAltitude(ray.worldY + ray.vertical * distance), ray.sunY);
    if (dot(ray.airStart + ray.airEnd, vec3(1.0)) <= 1e-7) return false;

    vec4 projectX = fogShadowAtlas.projectX;
    vec4 projectY = fogShadowAtlas.projectY;
    vec4 projectZ = fogShadowAtlas.projectZ;
    // XY is in atlas texels. Z uses the same units as the blocker depths.
    ray.lightOrigin = vec3(vec2(projectX.w, projectY.w) * FOG_SHADOW_WIDTH,
        projectZ.w - 0.05 / FOG_SHADOW_TRACE_LENGTH);
    ray.lightDirection = vec3(vec2(dot(projectX.xyz, direction), dot(projectY.xyz, direction))
        * FOG_SHADOW_WIDTH, dot(projectZ.xyz, direction));
    ray.inverseDistance = 1.0 / distance;
    return true;
}

float fogShadowDepth(ivec2 pixel) {
    return fogShadowAtlas.depth[fogShadowIndex(pixel)];
}

bool fogSunVisible(FogSunRay ray, float distance) {
    vec3 point = fma(ray.lightDirection, vec3(distance), ray.lightOrigin);
    ivec2 pixel = clamp(ivec2(point.xy), ivec2(0), ivec2(FOG_SHADOW_WIDTH - 1));
    return point.z <= fogShadowDepth(pixel);
}

vec3 fogSunIncident(FogSunRay ray, float distance) {
    float worldY = ray.worldY + ray.vertical * distance;
    return mix(ray.airStart, ray.airEnd, distance * ray.inverseDistance)
        * fogLightTransmittance(worldY, ray.sunY, ray.rain);
}

float fogViewTransmittance(FogSunRay ray, float distance) {
    return exp(-fogSegmentOpticalDepth(ray.worldY, ray.vertical, distance, ray.rain));
}

float fogIntervalOpacity(FogSunRay ray, vec2 span) {
    return fogOpacity(fogSegmentOpticalDepth(ray.worldY + ray.vertical * span.x,
        ray.vertical, span.y - span.x, ray.rain));
}

void fogAccumulateLit(FogSunRay ray, vec2 span, inout vec3 light) {
    if (span.y <= span.x) return;
    // Subdivide a long bright run only where the sun-side transmittance can vary with height.
    int steps = clamp(int(ceil(abs(ray.vertical) * (span.y - span.x)
        / (0.5 * FOG_SCALE_HEIGHT))), 1, 8);
    float stepLength = (span.y - span.x) / float(steps);
    float front = fogViewTransmittance(ray, span.x);
    for (int i = 0; i < steps; ++i) {
        float start = span.x + float(i) * stepLength;
        float opacity = fogIntervalOpacity(ray, vec2(start, start + stepLength));
        light += (front * opacity) * fogSunIncident(ray, start + 0.5 * stepLength);
        front *= 1.0 - opacity;
    }
}

void fogAccumulateFallback(vec2 span, float weight, inout FogSunIntegral integral) {
    if (weight <= 0.0) return;
    // Keep four weighted samples of the unresolved union, independent of its interval count.
    integral.fallbackWeight += weight;
    float probability = weight / integral.fallbackWeight;
    ++integral.fallbackCount;
    vec4 draw = hash42(vec2(integral.phase, float(integral.fallbackCount)));
    bvec4 replace = lessThan(draw, vec4(probability));
    // Conditional on replacement, draw / probability is uniform within the span.
    vec4 positions = mix(vec4(span.x), vec4(span.y), min(draw / probability, 1.0));
    integral.fallbackPositions = mix(integral.fallbackPositions, positions, replace);
}

// Keep the four candidates in vectors so selecting a slot uses register masks.
bvec4 fogStrongestInterval(vec4 weight) {
    float best = max(max(weight.x, weight.y), max(weight.z, weight.w));
    bvec4 ties = equal(weight, vec4(best));
    return bvec4(ties.x, !ties.x && ties.y, !ties.x && !ties.y && ties.z,
        !ties.x && !ties.y && !ties.z);
}

FogUnresolvedInterval fogReadInterval(FogSunIntegral integral, bvec4 slot) {
    vec4 mask = vec4(slot);
    return FogUnresolvedInterval(vec2(dot(integral.pendingStarts, mask),
        dot(integral.pendingEnds, mask)), dot(integral.pendingWeights, mask),
        int(dot(integral.pendingSizes, mask)));
}

void fogQueueInterval(FogSunRay ray, vec2 span, int cellSize, inout FogSunIntegral integral) {
    // This weight is T(a) - T(b), evaluated without subtracting nearly equal transmittances.
    float weight = fogViewTransmittance(ray, span.x) * fogIntervalOpacity(ray, span);
    bvec4 weakest = fogStrongestInterval(-integral.pendingWeights);
    FogUnresolvedInterval displaced = fogReadInterval(integral, weakest);
    if (weight > displaced.weight) {
        integral.pendingStarts = mix(integral.pendingStarts, vec4(span.x), weakest);
        integral.pendingEnds = mix(integral.pendingEnds, vec4(span.y), weakest);
        integral.pendingWeights = mix(integral.pendingWeights, vec4(weight), weakest);
        integral.pendingSizes = mix(integral.pendingSizes, vec4(float(cellSize)), weakest);
        span = displaced.span;
        weight = displaced.weight;
    }
    fogAccumulateFallback(span, weight, integral);
}

// Split at the cell's minimum and maximum blocker depth. At a leaf, both coincide.
void fogClassifySpan(FogSunRay ray, vec2 span, vec2 bounds, out vec2 lit, out vec2 unresolved) {
    lit = vec2(span.x);
    unresolved = lit;
    vec2 z = fma(vec2(ray.lightDirection.z), span, vec2(ray.lightOrigin.z));
    if (max(z.x, z.y) <= bounds.x) {
        lit = span;
        return;
    }
    if (min(z.x, z.y) > bounds.y) return;
    if (z.x == z.y) {
        unresolved = span;
        return;
    }
    vec2 crossings = clamp((bounds - ray.lightOrigin.z) / ray.lightDirection.z, span.x, span.y);
    if (z.x < z.y) {
        lit.y = crossings.x;
        unresolved = crossings;
    } else {
        lit = vec2(crossings.x, span.y);
        unresolved = crossings.yx;
    }
}

// A projected camera ray stays within the 512-by-512 atlas up to the fog distance.
void fogTraverseCells(FogSunRay ray, vec2 span, int cellSize, inout FogSunIntegral integral) {
    float inverseSize = 1.0 / float(cellSize);
    vec2 origin = ray.lightOrigin.xy * inverseSize;
    vec2 velocity = ray.lightDirection.xy * inverseSize;
    vec2 position = fma(velocity, vec2(span.x), origin);
    bvec2 backward = lessThan(velocity, vec2(0.0));
    bvec2 parallel = lessThanEqual(abs(velocity), vec2(1e-8));
    // A ray starting on a boundary owns the cell it enters.
    ivec2 cell = ivec2(mix(floor(position), ceil(position) - 1.0, backward));
    vec2 stride = mix(sign(velocity), vec2(0.0), parallel);
    vec2 inverseVelocity = 1.0 / mix(velocity, vec2(1.0), parallel);
    vec2 boundary = vec2(cell) + max(stride, vec2(0.0));
    vec2 next = mix((boundary - origin) * inverseVelocity, vec2(span.y), parallel);
    int nextCellSize = cellSize == FOG_SHADOW_COARSE_CELL ? FOG_SHADOW_FINE_CELL : 1;

    vec2 litRun = vec2(span.x);
    float start = span.x;
    while (start < span.y) {
        float end = min(span.y, min(next.x, next.y));
        if (end > start) {
            vec2 bounds = cellSize == 1 ? vec2(fogShadowDepth(cell))
                : texelFetch(solarFogShadowBoundsSampler, fogShadowBoundsTexel(cell, cellSize), 0).rg;
            vec2 lit, unresolved;
            fogClassifySpan(ray, vec2(start, end), bounds, lit, unresolved);
            if (lit.y > lit.x) {
                if (lit.x != litRun.y) {
                    fogAccumulateLit(ray, litRun, integral.light);
                    litRun.x = lit.x;
                }
                litRun.y = lit.y;
            }
            if (unresolved.y > unresolved.x)
                fogQueueInterval(ray, unresolved, nextCellSize, integral);
            start = end;
        }
        if (end >= span.y) break;

        // Crossing a corner advances both axes. Zero-length intervals need no depth lookup.
        bvec2 crossed = lessThanEqual(next, next.yx);
        cell += ivec2(mix(vec2(0.0), stride, crossed));
        next += mix(vec2(0.0), abs(inverseVelocity), crossed);
    }
    fogAccumulateLit(ray, litRun, integral.light);
}

// Return incident sunlight averaged by the full camera path's scattering weight.
vec3 integrateFogSun(vec3 direction, float distance, float phase) {
    FogSunRay ray;
    if (!prepareFogSunRay(direction, distance, ray)) return vec3(0.0);

    FogSunIntegral integral;
    integral.light = vec3(0.0);
    integral.pendingStarts = vec4(0.0);
    integral.pendingEnds = vec4(0.0);
    integral.pendingWeights = vec4(0.0);
    integral.pendingSizes = vec4(1.0);
    integral.fallbackPositions = vec4(0.0);
    integral.fallbackWeight = 0.0;
    integral.phase = phase;
    integral.fallbackCount = 0;
    fogTraverseCells(ray, vec2(0.0, distance), FOG_SHADOW_COARSE_CELL, integral);
    for (int refinement = 0; refinement < FOG_REFINEMENT_BUDGET; ++refinement) {
        float pendingWeight = dot(integral.pendingWeights, vec4(1.0));
        if (pendingWeight <= ray.viewWeight * FOG_REFINEMENT_THRESHOLD) break;
        bvec4 strongest = fogStrongestInterval(integral.pendingWeights);
        FogUnresolvedInterval interval = fogReadInterval(integral, strongest);
        integral.pendingWeights = mix(integral.pendingWeights, vec4(0.0), strongest);
        fogTraverseCells(ray, interval.span, interval.cellSize, integral);
    }
    for (int i = 0; i < 4; ++i) {
        fogAccumulateFallback(
            vec2(integral.pendingStarts[i], integral.pendingEnds[i]),
            integral.pendingWeights[i], integral);
    }
    if (integral.fallbackWeight > 0.0) {
        float weight = 0.25 * integral.fallbackWeight;
        for (int i = 0; i < 4; ++i) {
            float position = integral.fallbackPositions[i];
            if (fogSunVisible(ray, position))
                integral.light += weight * fogSunIncident(ray, position);
        }
    }
    return integral.light / ray.viewWeight;
}

vec3 integrateFogSunEdge(vec3 direction, float distance, float phase) {
    FogSunRay ray;
    if (!prepareFogSunRay(direction, distance, ray)) return vec3(0.0);

    float stepLength = distance / float(FOG_EDGE_STEPS);
    float front = 1.0;
    vec3 light = vec3(0.0);
    for (int i = 0; i < FOG_EDGE_STEPS; ++i) {
        float start = float(i) * stepLength;
        float opacity = fogIntervalOpacity(ray, vec2(start, start + stepLength));
        float jitter = fract(phase + float(i) * 0.61803398875);
        float position = start + jitter * stepLength;
        if (fogSunVisible(ray, position))
            light += (front * opacity) * fogSunIncident(ray, position);
        front *= 1.0 - opacity;
    }
    return light / ray.viewWeight;
}

#endif
