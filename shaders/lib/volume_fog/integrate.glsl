#ifndef DIRT_RT_VOLUME_FOG_INTEGRATE_GLSL
#define DIRT_RT_VOLUME_FOG_INTEGRATE_GLSL

#include "/lib/atmosphere/luts.glsl"
#include "/lib/volume_fog/model.glsl"
#include "/lib/volume_fog/shadow.glsl"

uniform sampler2D solarFogShadowBoundsSampler;

const int FOG_MARCH_STEPS = 16;
const int FOG_EDGE_STEPS = 6;
const uint SOLAR_FOG_READY = 0x53464F47u;

struct FogSunRay {
    vec3 lightOrigin;
    vec3 lightDirection;
    vec4 warpX;
    vec4 warpY;
    vec3 airStart;
    vec3 airEnd;
    float worldY;
    float vertical;
    float sunY;
    float rain;
    float inverseDistance;
    float viewWeight;
};

bool fogSunAvailable() {
    return all(equal(solarShadowImageFrame, uvec2(uint(frame_id), FOG_SHADOW_READY)));
}

// The RTWSM footprint grows with distance * sin(theta), not distance.
// Extend only sunward rays. The atlas has less depth behind the camera.
float fogViewLimit(vec3 direction) {
    float mu = max(dot(direction, atmosphereLuts.sunDirection), 0.0);
    const float minSin = VOLUMETRIC_FOG_DISTANCE / FOG_SUNWARD_LIMIT;
    return VOLUMETRIC_FOG_DISTANCE * inversesqrt(max(1.0 - mu * mu, minSin * minSin));
}

float fogViewLength(vec3 direction, float primaryDistance) {
    if (primaryDistance >= 0.0 && primaryDistance <= VOLUMETRIC_FOG_DISTANCE)
        return primaryDistance;
    float limit = fogViewLimit(direction);
    return primaryDistance < 0.0 ? limit : min(primaryDistance, limit);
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
    // XY is in linear sun-plane blocks relative to warpCenter; Z matches blocker depths.
    ray.lightOrigin = vec3(projectX.w, projectY.w, projectZ.w - 0.05 / FOG_SHADOW_TRACE_LENGTH);
    ray.lightDirection = vec3(dot(projectX.xyz, direction),
        dot(projectY.xyz, direction), dot(projectZ.xyz, direction));
    ray.warpX = fogShadowAtlas.warpX;
    ray.warpY = fogShadowAtlas.warpY;
    ray.inverseDistance = 1.0 / distance;
    return true;
}

float fogShadowDepth(ivec2 pixel) {
    return fogShadowAtlas.depth[fogShadowIndex(pixel)];
}

bool fogSunVisible(FogSunRay ray, float distance) {
    vec3 point = fma(ray.lightDirection, vec3(distance), ray.lightOrigin);
    vec2 uv = fogWarpCoord(point.xy, ray.warpX, ray.warpY);
    ivec2 pixel = clamp(ivec2(floor(uv * float(FOG_SHADOW_WIDTH))),
        ivec2(0), ivec2(FOG_SHADOW_WIDTH - 1));
    return point.z <= fogShadowDepth(pixel);
}

vec2 fogGridEdge(FogSunRay ray, ivec2 edgeIndex, float invGridWidth) {
    vec2 uv = clamp(vec2(edgeIndex) * invGridWidth, vec2(0.0), vec2(1.0));
    return fogUnwarpCoord(uv, ray.warpX, ray.warpY);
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

// Clip a ray interval against a cell's max blocker depth (or exact leaf depth).
// Any portion with z > maxDepth is guaranteed shadowed.
vec2 fogClipPotentiallyLit(FogSunRay ray, vec2 span, float maxDepth) {
    vec2 z = fma(vec2(ray.lightDirection.z), span, vec2(ray.lightOrigin.z));
    if (min(z.x, z.y) > maxDepth) return vec2(span.x);
    if (max(z.x, z.y) <= maxDepth || abs(ray.lightDirection.z) <= 1e-8) return span;
    float crossing = clamp((maxDepth - ray.lightOrigin.z) / ray.lightDirection.z, span.x, span.y);
    return z.x < z.y ? vec2(span.x, crossing) : vec2(crossing, span.y);
}

// Clip a ray interval against a cell's min blocker depth (or exact leaf depth).
// Any portion with z <= minDepth is guaranteed lit.
vec2 fogClipPotentiallyShadowed(FogSunRay ray, vec2 span, float minDepth) {
    vec2 z = fma(vec2(ray.lightDirection.z), span, vec2(ray.lightOrigin.z));
    if (max(z.x, z.y) <= minDepth) return vec2(span.x);
    if (min(z.x, z.y) > minDepth || abs(ray.lightDirection.z) <= 1e-8) return span;
    float crossing = clamp((minDepth - ray.lightOrigin.z) / ray.lightDirection.z, span.x, span.y);
    return z.x > z.y ? vec2(span.x, crossing) : vec2(crossing, span.y);
}

// Exact leaf-level (1x1 warped texel) rectilinear 2D DDA over a fine-cell span.
// findShadow=false finds lit (z <= depth); findShadow=true finds shadowed (z > depth).
bool fogFindLeafBoundary(FogSunRay ray, vec2 span, bool forward, bool findShadow, out float hitT) {
    hitT = forward ? span.y : span.x;
    if (span.y <= span.x) return false;

    const float invGrid = 1.0 / float(FOG_SHADOW_WIDTH);
    float tStart = forward ? span.x : span.y;
    float dirSign = forward ? 1.0 : -1.0;
    vec2 velocity = ray.lightDirection.xy * dirSign;
    vec2 origin = fma(ray.lightDirection.xy, vec2(tStart), ray.lightOrigin.xy);
    float totalLen = span.y - span.x;

    bvec2 backward = lessThan(velocity, vec2(0.0));
    bvec2 parallel = lessThanEqual(abs(velocity), vec2(1e-8));
    vec2 startGrid = fogWarpCoord(origin, ray.warpX, ray.warpY) * float(FOG_SHADOW_WIDTH);
    ivec2 cell = clamp(ivec2(mix(floor(startGrid), ceil(startGrid) - 1.0, backward)),
        ivec2(0), ivec2(FOG_SHADOW_WIDTH - 1));
    ivec2 stepCell = ivec2(mix(sign(velocity), vec2(0.0), parallel));
    ivec2 edgeOffset = max(stepCell, ivec2(0));
    vec2 inverseVelocity = 1.0 / mix(velocity, vec2(1.0), parallel);
    vec2 boundary = fogGridEdge(ray, cell + edgeOffset, invGrid);
    vec2 next = mix((boundary - origin) * inverseVelocity, vec2(totalLen), parallel);

    float s = 0.0;
    for (int iter = 0; iter < 16 && s < totalLen; ++iter) {
        float e = min(totalLen, min(next.x, next.y));
        if (e > s) {
            vec2 seg = forward ? vec2(tStart + s, tStart + e)
                               : vec2(tStart - e, tStart - s);
            float leafDepth = fogShadowDepth(cell);
            vec2 match = findShadow ? fogClipPotentiallyShadowed(ray, seg, leafDepth)
                                    : fogClipPotentiallyLit(ray, seg, leafDepth);
            if (match.y > match.x) {
                hitT = forward ? match.x : match.y;
                return true;
            }
            s = e;
        }
        if (e >= totalLen) break;
        bvec2 crossed = lessThanEqual(next, next.yx);
        cell += ivec2(mix(vec2(0.0), vec2(stepCell), crossed));
        if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, ivec2(FOG_SHADOW_WIDTH))))
            break;
        vec2 nextBoundary = fogGridEdge(ray, cell + edgeOffset, invGrid);
        vec2 updatedNext = mix((nextBoundary - origin) * inverseVelocity, vec2(totalLen), parallel);
        next = mix(next, updatedNext, crossed);
    }
    return false;
}

// Fine-level (4x4 warped block) rectilinear 2D DDA over a coarse-cell span.
bool fogFindFineBoundary(FogSunRay ray, vec2 span, bool forward, bool findShadow, out float hitT) {
    hitT = forward ? span.y : span.x;
    if (span.y <= span.x) return false;

    const float invGrid = 1.0 / float(FOG_SHADOW_FINE_WIDTH);
    float tStart = forward ? span.x : span.y;
    float dirSign = forward ? 1.0 : -1.0;
    vec2 velocity = ray.lightDirection.xy * dirSign;
    vec2 origin = fma(ray.lightDirection.xy, vec2(tStart), ray.lightOrigin.xy);
    float totalLen = span.y - span.x;

    bvec2 backward = lessThan(velocity, vec2(0.0));
    bvec2 parallel = lessThanEqual(abs(velocity), vec2(1e-8));
    vec2 startGrid = fogWarpCoord(origin, ray.warpX, ray.warpY) * float(FOG_SHADOW_FINE_WIDTH);
    ivec2 cell = clamp(ivec2(mix(floor(startGrid), ceil(startGrid) - 1.0, backward)),
        ivec2(0), ivec2(FOG_SHADOW_FINE_WIDTH - 1));
    ivec2 stepCell = ivec2(mix(sign(velocity), vec2(0.0), parallel));
    ivec2 edgeOffset = max(stepCell, ivec2(0));
    vec2 inverseVelocity = 1.0 / mix(velocity, vec2(1.0), parallel);
    vec2 boundary = fogGridEdge(ray, cell + edgeOffset, invGrid);
    vec2 next = mix((boundary - origin) * inverseVelocity, vec2(totalLen), parallel);

    float s = 0.0;
    for (int iter = 0; iter < 16 && s < totalLen; ++iter) {
        float e = min(totalLen, min(next.x, next.y));
        if (e > s) {
            vec2 seg = forward ? vec2(tStart + s, tStart + e)
                               : vec2(tStart - e, tStart - s);
            vec2 bounds = texelFetch(solarFogShadowBoundsSampler,
                fogShadowBoundsTexel(cell, FOG_SHADOW_FINE_CELL), 0).rg;
            vec2 z = fma(vec2(ray.lightDirection.z), seg, vec2(ray.lightOrigin.z));
            if (findShadow ? (min(z.x, z.y) > bounds.y) : (max(z.x, z.y) <= bounds.x)) {
                hitT = forward ? seg.x : seg.y;
                return true;
            }
            vec2 sub = findShadow ? fogClipPotentiallyShadowed(ray, seg, bounds.x)
                                  : fogClipPotentiallyLit(ray, seg, bounds.y);
            if (sub.y > sub.x) {
                if (fogFindLeafBoundary(ray, sub, forward, findShadow, hitT)) return true;
            }
            s = e;
        }
        if (e >= totalLen) break;
        bvec2 crossed = lessThanEqual(next, next.yx);
        cell += ivec2(mix(vec2(0.0), vec2(stepCell), crossed));
        if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, ivec2(FOG_SHADOW_FINE_WIDTH))))
            break;
        vec2 nextBoundary = fogGridEdge(ray, cell + edgeOffset, invGrid);
        vec2 updatedNext = mix((nextBoundary - origin) * inverseVelocity, vec2(totalLen), parallel);
        next = mix(next, updatedNext, crossed);
    }
    return false;
}

// Coarse-level (16x16 warped block) -> Fine (4x4) -> Leaf (1x1) exact rectilinear 2D DDA.
bool fogFindExactBoundary(FogSunRay ray, vec2 span, bool forward, bool findShadow, out float hitT) {
    hitT = forward ? span.y : span.x;
    if (span.y <= span.x) return false;

    const float invGrid = 1.0 / float(FOG_SHADOW_COARSE_WIDTH);
    float tStart = forward ? span.x : span.y;
    float dirSign = forward ? 1.0 : -1.0;
    vec2 velocity = ray.lightDirection.xy * dirSign;
    vec2 origin = fma(ray.lightDirection.xy, vec2(tStart), ray.lightOrigin.xy);
    float totalLen = span.y - span.x;

    bvec2 backward = lessThan(velocity, vec2(0.0));
    bvec2 parallel = lessThanEqual(abs(velocity), vec2(1e-8));
    vec2 startGrid = fogWarpCoord(origin, ray.warpX, ray.warpY) * float(FOG_SHADOW_COARSE_WIDTH);
    ivec2 cell = clamp(ivec2(mix(floor(startGrid), ceil(startGrid) - 1.0, backward)),
        ivec2(0), ivec2(FOG_SHADOW_COARSE_WIDTH - 1));
    ivec2 stepCell = ivec2(mix(sign(velocity), vec2(0.0), parallel));
    ivec2 edgeOffset = max(stepCell, ivec2(0));
    vec2 inverseVelocity = 1.0 / mix(velocity, vec2(1.0), parallel);
    vec2 boundary = fogGridEdge(ray, cell + edgeOffset, invGrid);
    vec2 next = mix((boundary - origin) * inverseVelocity, vec2(totalLen), parallel);

    float s = 0.0;
    for (int iter = 0; iter < 64 && s < totalLen; ++iter) {
        float e = min(totalLen, min(next.x, next.y));
        if (e > s) {
            vec2 seg = forward ? vec2(tStart + s, tStart + e)
                               : vec2(tStart - e, tStart - s);
            vec2 bounds = texelFetch(solarFogShadowBoundsSampler,
                fogShadowBoundsTexel(cell, FOG_SHADOW_COARSE_CELL), 0).rg;
            vec2 z = fma(vec2(ray.lightDirection.z), seg, vec2(ray.lightOrigin.z));
            if (findShadow ? (min(z.x, z.y) > bounds.y) : (max(z.x, z.y) <= bounds.x)) {
                hitT = forward ? seg.x : seg.y;
                return true;
            }
            vec2 sub = findShadow ? fogClipPotentiallyShadowed(ray, seg, bounds.x)
                                  : fogClipPotentiallyLit(ray, seg, bounds.y);
            if (sub.y > sub.x) {
                if (fogFindFineBoundary(ray, sub, forward, findShadow, hitT)) return true;
            }
            s = e;
        }
        if (e >= totalLen) break;
        bvec2 crossed = lessThanEqual(next, next.yx);
        cell += ivec2(mix(vec2(0.0), vec2(stepCell), crossed));
        if (any(lessThan(cell, ivec2(0))) || any(greaterThanEqual(cell, ivec2(FOG_SHADOW_COARSE_WIDTH))))
            break;
        vec2 nextBoundary = fogGridEdge(ray, cell + edgeOffset, invGrid);
        vec2 updatedNext = mix((nextBoundary - origin) * inverseVelocity, vec2(totalLen), parallel);
        next = mix(next, updatedNext, crossed);
    }
    return false;
}

// Find the exact leaf-accurate integration span [litSpan.x, litSpan.y] and
// two-sided first shaft boundary depth for temporal reprojection:
//   - Camera in shadow -> first entry surface (shadow -> lit)
//   - Camera in sunlight -> first exit surface (lit -> shadow), or distance if unobstructed
bool fogFindShaftSpan(FogSunRay ray, float distance, out vec2 litSpan, out float reprojDepth) {
    reprojDepth = distance;
    float tProbe = min(1e-4, 0.5 * distance);
    bool cameraLit = fogSunVisible(ray, tProbe);

    if (!cameraLit) {
        float tEntry;
        if (!fogFindExactBoundary(ray, vec2(0.0, distance), true, false, tEntry)) {
            litSpan = vec2(distance);
            return false;
        }
        float tExit;
        if (!fogFindExactBoundary(ray, vec2(tEntry, distance), false, false, tExit)) {
            litSpan = vec2(tEntry);
            return false;
        }
        litSpan = vec2(tEntry, max(tEntry, tExit));
        reprojDepth = tEntry;
        return litSpan.y > litSpan.x;
    }

    // Camera is inside the lit volume: find the first exit surface (lit -> shadow).
    float tFirstShadow;
    if (!fogFindExactBoundary(ray, vec2(tProbe, distance), true, true, tFirstShadow)) {
        litSpan = vec2(0.0, distance);
        reprojDepth = distance;
        return true;
    }

    // Still cover secondary shafts behind the first shadow during raymarching.
    float tLastLit;
    if (fogFindExactBoundary(ray, vec2(tFirstShadow, distance), false, false, tLastLit)
            && tLastLit > tFirstShadow) {
        litSpan = vec2(0.0, tLastLit);
    } else {
        litSpan = vec2(0.0, tFirstShadow);
    }

    if (tFirstShadow >= 0.05) {
        reprojDepth = tFirstShadow;
        return litSpan.y > litSpan.x;
    }

    // Camera sits within 5cm of a shadow plane looking into shadow.
    float tNextEntry;
    if (fogFindExactBoundary(ray, vec2(min(tFirstShadow + 1e-3, distance), distance), true, false, tNextEntry)) {
        reprojDepth = tNextEntry;
    } else {
        reprojDepth = max(tFirstShadow, min(0.05, distance));
    }
    return litSpan.y > litSpan.x;
}

vec3 fogBlueNoiseMarch(FogSunRay ray, vec2 litSpan, int steps, float phase) {
    float spanLen = litSpan.y - litSpan.x;
    float invSteps = 1.0 / float(steps);
    float front = fogViewTransmittance(ray, litSpan.x);
    vec3 light = vec3(0.0);
    float start = litSpan.x;
    for (int i = 0; i < steps; ++i) {
        // Mild near-dense quadratic warp (2x denser near shaft entry, unbiased via exact interval opacity).
        float u1 = float(i + 1) * invSteps;
        float end = litSpan.x + spanLen * (0.5 * u1 + 0.5 * u1 * u1);
        float opacity = fogIntervalOpacity(ray, vec2(start, end));
        float sampleT = mix(start, end, phase);
        if (fogSunVisible(ray, sampleT))
            light += (front * opacity) * fogSunIncident(ray, sampleT);
        front *= 1.0 - opacity;
        start = end;
    }
    return light / ray.viewWeight;
}

uvec4 packSolarFogHalf(vec3 incident, float historyLength, float surfaceDistance, float shaftToSurface) {
    vec3 safeIncident = max(incident, vec3(0.0));
    return uvec4(
        packHalf2x16(safeIncident.rg),
        packHalf2x16(vec2(safeIncident.b, historyLength)),
        floatBitsToUint(surfaceDistance),
        floatBitsToUint(shaftToSurface)
    );
}

vec4 fogIncidentHistory(uvec4 encoded) {
    return vec4(unpackHalf2x16(encoded.x), unpackHalf2x16(encoded.y));
}

// Return incident sunlight averaged by the full camera path's scattering weight,
// plus deterministic two-sided shaft-surface depth and hit flag for temporal reprojection.
vec3 integrateFogSun(vec3 direction, float distance, float phase,
        out float reprojDepth, out bool hasShaft) {
    reprojDepth = distance;
    hasShaft = false;
    FogSunRay ray;
    if (!prepareFogSunRay(direction, distance, ray)) return vec3(0.0);

    vec2 litSpan;
    if (!fogFindShaftSpan(ray, distance, litSpan, reprojDepth)) return vec3(0.0);

    hasShaft = true;
    return fogBlueNoiseMarch(ray, litSpan, FOG_MARCH_STEPS, phase);
}

vec3 integrateFogSunEdge(vec3 direction, float distance, float phase) {
    FogSunRay ray;
    if (!prepareFogSunRay(direction, distance, ray)) return vec3(0.0);

    vec2 litSpan;
    float reprojDepthUnused;
    if (!fogFindShaftSpan(ray, distance, litSpan, reprojDepthUnused)) return vec3(0.0);
    return fogBlueNoiseMarch(ray, litSpan, FOG_EDGE_STEPS, phase);
}

#endif
