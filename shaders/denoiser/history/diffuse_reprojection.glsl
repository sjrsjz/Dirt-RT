#ifndef DENOISER_DIFFUSE_REPROJECTION_GLSL
#define DENOISER_DIFFUSE_REPROJECTION_GLSL

#include "/denoiser/core/state.glsl"
#include "/denoiser/history/reprojection_confidence.glsl"

#ifndef MAXENT_DIFFUSE_TEMPORAL_DEPTH_SCALE
#define MAXENT_DIFFUSE_TEMPORAL_DEPTH_SCALE 1.0
#endif

#ifndef MAXENT_DIFFUSE_TEMPORAL_REPROJECTION_RADIUS
#define MAXENT_DIFFUSE_TEMPORAL_REPROJECTION_RADIUS 1.5
#endif

#ifndef MAXENT_TEMPORAL_GEOMETRY_EPSILON
#define MAXENT_TEMPORAL_GEOMETRY_EPSILON 1e-5
#endif

struct DiffuseTemporalFootprint {
    vec3 origin;
    vec3 geometryNormal;
    vec3 tangent;
    vec3 bitangent;
    vec2 plane0;
    vec2 plane1;
    vec2 plane2;
    vec2 plane3;
    float depthHalfExtent;
    float planeEdgeEpsilon;
};

float diffuseTemporalCross2(vec2 a, vec2 b) {
    return a.x * b.y - a.y * b.x;
}

bool diffuseTemporalPlanePoint(vec2 pixel, vec3 currentPosition,
        vec3 surfaceNormal, vec3 cameraDelta,
        mat3 currentRayDirections, vec2 currentResolution,
        out vec3 historySpacePoint) {
    vec2 ndc = pixel / max(currentResolution, vec2(1.0)) * 2.0 - 1.0;
    vec3 rayDirection = normalize(currentRayDirections * vec3(ndc, 1.0));
    float denominator = dot(surfaceNormal, rayDirection);
    if (abs(denominator) < 1e-6) return false;

    float rayDistance = dot(surfaceNormal, currentPosition) / denominator;
    if (!(rayDistance > 0.0) || isinf(rayDistance))
        return false;

    historySpacePoint = rayDirection * rayDistance + cameraDelta;
    return !any(isnan(historySpacePoint))
        && !any(isinf(historySpacePoint));
}

bool buildDiffuseTemporalFootprint(uvec2 currentPixel,
        vec3 currentPosition, vec3 surfaceNormal, vec3 cameraDelta,
        mat3 currentRayDirections, vec2 currentResolution,
        out DiffuseTemporalFootprint footprint) {
    float normalLengthSquared = dot(surfaceNormal, surfaceNormal);
    if (normalLengthSquared < 1e-8) return false;

    footprint.geometryNormal = surfaceNormal
        * inversesqrt(normalLengthSquared);
    if (footprint.geometryNormal.z < -0.999999) {
        footprint.tangent = vec3(0.0, -1.0, 0.0);
        footprint.bitangent = vec3(-1.0, 0.0, 0.0);
    } else {
        float a = 1.0 / (1.0 + footprint.geometryNormal.z);
        float c = -footprint.geometryNormal.x
            * footprint.geometryNormal.y * a;
        footprint.tangent = vec3(
            1.0 - footprint.geometryNormal.x
                * footprint.geometryNormal.x * a,
            c, -footprint.geometryNormal.x);
        footprint.bitangent = vec3(c,
            1.0 - footprint.geometryNormal.y
                * footprint.geometryNormal.y * a,
            -footprint.geometryNormal.y);
    }

    float radius = max(
        float(MAXENT_DIFFUSE_TEMPORAL_REPROJECTION_RADIUS), 0.5);
    vec2 pixelCenter = vec2(currentPixel) + 0.5;
    vec2 pixelMin = pixelCenter - radius;
    vec2 pixelMax = pixelCenter + radius;
    vec3 corner0, corner1, corner2, corner3;
    if (!diffuseTemporalPlanePoint(vec2(pixelMin.x, pixelMin.y),
            currentPosition, footprint.geometryNormal, cameraDelta,
            currentRayDirections, currentResolution,
            corner0)) return false;
    if (!diffuseTemporalPlanePoint(vec2(pixelMax.x, pixelMin.y),
            currentPosition, footprint.geometryNormal, cameraDelta,
            currentRayDirections, currentResolution,
            corner1)) return false;
    if (!diffuseTemporalPlanePoint(vec2(pixelMax.x, pixelMax.y),
            currentPosition, footprint.geometryNormal, cameraDelta,
            currentRayDirections, currentResolution,
            corner2)) return false;
    if (!diffuseTemporalPlanePoint(vec2(pixelMin.x, pixelMax.y),
            currentPosition, footprint.geometryNormal, cameraDelta,
            currentRayDirections, currentResolution,
            corner3)) return false;

    footprint.origin = currentPosition + cameraDelta;
    footprint.plane0 = vec2(
        dot(corner0 - footprint.origin, footprint.tangent),
        dot(corner0 - footprint.origin, footprint.bitangent));
    footprint.plane1 = vec2(
        dot(corner1 - footprint.origin, footprint.tangent),
        dot(corner1 - footprint.origin, footprint.bitangent));
    footprint.plane2 = vec2(
        dot(corner2 - footprint.origin, footprint.tangent),
        dot(corner2 - footprint.origin, footprint.bitangent));
    footprint.plane3 = vec2(
        dot(corner3 - footprint.origin, footprint.tangent),
        dot(corner3 - footprint.origin, footprint.bitangent));

    float footprintDiameter = max(
        length(footprint.plane2 - footprint.plane0),
        length(footprint.plane3 - footprint.plane1));
    footprint.depthHalfExtent = footprintDiameter
        * MAXENT_DIFFUSE_TEMPORAL_DEPTH_SCALE;
    footprint.planeEdgeEpsilon = MAXENT_TEMPORAL_GEOMETRY_EPSILON
        * max(footprintDiameter, 1.0);
    return true;
}

bool diffuseTemporalFootprintContains(vec3 historyPosition,
        DiffuseTemporalFootprint footprint) {
    vec3 historyDelta = historyPosition - footprint.origin;
    if (abs(dot(historyDelta, footprint.geometryNormal))
            > footprint.depthHalfExtent) return false;

    vec2 planePoint = vec2(
        dot(historyDelta, footprint.tangent),
        dot(historyDelta, footprint.bitangent));
    float edge0 = diffuseTemporalCross2(
        footprint.plane1 - footprint.plane0,
        planePoint - footprint.plane0);
    float edge1 = diffuseTemporalCross2(
        footprint.plane2 - footprint.plane1,
        planePoint - footprint.plane1);
    float edge2 = diffuseTemporalCross2(
        footprint.plane3 - footprint.plane2,
        planePoint - footprint.plane2);
    float edge3 = diffuseTemporalCross2(
        footprint.plane0 - footprint.plane3,
        planePoint - footprint.plane3);
    float epsilon = footprint.planeEdgeEpsilon;
    bool positive = edge0 >= -epsilon && edge1 >= -epsilon
        && edge2 >= -epsilon && edge3 >= -epsilon;
    bool negative = edge0 <= epsilon && edge1 <= epsilon
        && edge2 <= epsilon && edge3 <= epsilon;
    return positive || negative;
}

float diffuseTemporalHistoryArea(uvec2 pixel, vec3 position, vec3 normal,
        mat3 rays, vec2 currentSize, mat4 historyProjection,
        vec4 historyClip, vec2 historySize) {
    vec2 ndc = (vec2(pixel) + 0.5) / currentSize * 2.0 - 1.0;
    vec3 ray = rays * vec3(ndc, 1.0);
    float incidence = dot(normal, ray);
    if (abs(incidence) <= 1e-6 * length(ray)) return 1.0;

    // Differentiate X = ray * dot(normal, position) / dot(normal, ray)
    // on the same opaque plane used to validate the history taps.
    vec2 slope = vec2(dot(normal, rays[0]), dot(normal, rays[1])) / incidence;
    vec4 dx = historyProjection * vec4(rays[0] - ray * slope.x, 0.0);
    vec4 dy = historyProjection * vec4(rays[1] - ray * slope.y, 0.0);
    vec2 historyNdc = historyClip.xy / historyClip.w;
    float projectiveScale = dot(normal, position) / (incidence * historyClip.w);
    vec2 pixelScale = projectiveScale * historySize / currentSize;
    dx.xy = (dx.xy - historyNdc * dx.w) * pixelScale;
    dy.xy = (dy.xy - historyNdc * dy.w) * pixelScale;
    return abs(diffuseTemporalCross2(dx.xy, dy.xy));
}

void invalidatePreparedDiffuseHistory(uvec2 pixel, uint currentFrameId) {
    writeDiffuseDenoisedReprojectionInvalidForFrame(pixel, currentFrameId);
    diffuseBuffer.data[addr(DIF_N_SWAP, pixel)] = uvec4(0u);
}

// ray1 owns the final diffuse surface after transmissive-background
// substitution. One accepted tap set reconstructs both raw and final-denoised
// histories. The current denoised parity and DIF_N_SWAP are then shared by path
// guiding and temporal. Publication replaces both with the filtered packet.
void prepareDiffuseDenoisedSurfaceReprojection(uvec2 currentPixel,
        vec3 currentPosition, vec3 currentGeometryNormal,
        vec3 cameraDelta, float motionValid, uint currentFrameId,
        mat4 historyViewProjection, mat3 currentRayDirections,
        vec2 currentResolution) {
    if (motionValid < 0.5) {
        invalidatePreparedDiffuseHistory(currentPixel, currentFrameId);
        return;
    }

    vec4 previousClip = historyViewProjection
        * vec4(currentPosition + cameraDelta, 1.0);
    if (previousClip.w <= 1e-8 || any(isnan(previousClip))
            || any(isinf(previousClip))) {
        invalidatePreparedDiffuseHistory(currentPixel, currentFrameId);
        return;
    }
    vec3 previousScreen = previousClip.xyz / previousClip.w
        * 0.5 + 0.5;
    if (previousScreen.z < 0.0 || previousScreen.z > 1.0
            || any(lessThan(previousScreen.xy, vec2(0.0)))
            || any(greaterThan(previousScreen.xy, vec2(1.0)))) {
        invalidatePreparedDiffuseHistory(currentPixel, currentFrameId);
        return;
    }

    DiffuseTemporalFootprint footprint;
    if (!buildDiffuseTemporalFootprint(currentPixel, currentPosition,
            currentGeometryNormal, cameraDelta, currentRayDirections,
            currentResolution, footprint)) {
        invalidatePreparedDiffuseHistory(currentPixel, currentFrameId);
        return;
    }

    vec2 previousCoordinate = previousScreen.xy
        * vec2(resolution_global) - 0.5;
    ivec2 previousBase = ivec2(floor(previousCoordinate));
    vec2 previousFraction = fract(previousCoordinate);
    MomentSum raw = momentBeginSum();
    MomentSum filtered = momentBeginSum();

    for (int tapIndex = 0; tapIndex < 4; ++tapIndex) {
        ivec2 offset = ivec2(tapIndex & 1, tapIndex >> 1);
        ivec2 tap = previousBase + offset;
        if (any(lessThan(tap, ivec2(0))) ||
                any(greaterThanEqual(tap, ivec2(resolution_global)))) continue;
        vec2 weights = mix(1.0 - previousFraction, previousFraction, vec2(offset));
        float w = weights.x * weights.y;
        if (w <= 0.0) continue;

        uvec2 historyPixel = uvec2(tap);
        uvec4 geometry = readDiffuseHistGeoRawForFrame(historyPixel, currentFrameId);
        float count;
        if (!unpackDiffusePreviousHistoryWeightForFrame(geometry.w, currentFrameId, count))
            continue;
        float distance = uintBitsToFloat(geometry.x);
        if (!(distance > 0.0) || isinf(distance)) continue;
        vec3 historyPosition = decodeDiffuseHistoryNormalU(geometry.y) * distance;
        if (!diffuseTemporalFootprintContains(historyPosition, footprint)) continue;

        MomentState r = momentRead(diffuseBuffer.data[addr(DIF_N_HIST, historyPixel)]);
        MomentState f = momentRead(readDiffuseDenoisedPreviousRawForFrame(historyPixel, currentFrameId));
        if (!momentValid(r) || !momentValid(f)) continue;
        momentAdd(raw, r, w);
        momentAdd(filtered, f, w);
    }

    if (raw.mass <= 1e-6) {
        invalidatePreparedDiffuseHistory(currentPixel, currentFrameId);
        return;
    }
    MomentState history = momentAverage(raw);
    MomentState filteredHistory = momentAverage(filtered);
    float qIncrease = 0.0;
#if MOMENT_HISTORY_CAP > 1
    vec2 historySize = vec2(resolution_global);
    float area = diffuseTemporalHistoryArea(currentPixel, currentPosition,
        footprint.geometryNormal, currentRayDirections, currentResolution,
        historyViewProjection, previousClip, historySize);
    qIncrease = history.q * (momentHistoryQScale(area, historySize) - 1.0);
#endif
    diffuseBuffer.data[addr(DIF_N_SWAP, currentPixel)] = momentPack(history);
    writeDiffuseDenoisedReprojectionForFrame(currentPixel, currentFrameId,
        filteredHistory, raw.mass, qIncrease);
}

#endif
