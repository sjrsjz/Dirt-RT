#ifndef DIRT_RT_SCREEN_DIFFUSE_CACHE_GLSL
#define DIRT_RT_SCREEN_DIFFUSE_CACHE_GLSL

#include "/denoiser/buffers/diffuse_buffer.glsl"

bool readScreenDiffuseCache(vec3 positionInHistory, vec3 geometryNormal,
        uint currentFrame, uint currentEyeMedium, out MaxEntEncoding incident) {
    incident = init_maxent();
    // This history stores incident lighting integrated in the previous eye
    // medium at the primary diffuse vertex. Match air or water explicitly.
    if (currentEyeMedium > 1u || currentEyeMedium != eye_medium_global) return false;
    vec4 clip = rtViewProjection * vec4(positionInHistory, 1.0);
    if (clip.w <= 1e-8 || any(isnan(clip)) || any(isinf(clip)))
        return false;
    vec3 projected = clip.xyz / clip.w * 0.5 + 0.5;
    if (any(lessThan(projected, vec3(0.0)))
            || any(greaterThanEqual(projected.xy, vec2(1.0)))
            || projected.z > 1.0)
        return false;

    // Pixel centers sit at (pixel + 0.5) / resolution; subtract 0.5 for texelFetch bilinear.
    vec2 position = projected.xy * vec2(resolution_global) - 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 fraction = fract(position);
    vec2 pitch = (2.0 * clip.w)
        / max(abs(rtProjectionParams.xy) * vec2(resolution_global), vec2(1e-8));
    float planeTolerance = max(0.001, 0.5 * max(pitch.x, pitch.y));

    float mass = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 tap = base + offset;
        if (any(lessThan(tap, ivec2(0)))
                || any(greaterThanEqual(tap, ivec2(resolution_global)))) continue;
        vec2 bilinear = mix(1.0 - fraction, fraction, vec2(offset));
        float weight = bilinear.x * bilinear.y;
        if (weight <= 0.0) continue;

        uvec2 p = uvec2(tap);
        uvec4 history = readDiffuseHistGeoRawForFrame(p, currentFrame);
        float historyWeight;
        if (!unpackDiffusePreviousHistoryWeightForFrame(history.w, currentFrame, historyWeight))
            continue;
        float distance = uintBitsToFloat(history.x);
        if (!(distance > 0.0) || isinf(distance)) continue;
        if (dot(geometryNormal, decodeDiffuseHistoryNormalU(history.z)) < 0.9)
            continue;
        vec3 previousPosition = decodeDiffuseHistoryNormalU(history.y) * distance;
        if (abs(dot(geometryNormal, previousPosition - positionInHistory)) > planeTolerance)
            continue;

        MomentState sampleState = momentRead(readDiffuseDenoisedPreviousRawForFrame(p, currentFrame));
        if (!momentValid(sampleState)) continue;
        incident.maxEntY += weight * sampleState.mean;
        incident.CoCg += weight * sampleState.chroma;
        mass += weight;
    }

    // Avoid stretching a sliver of matching history across an occlusion edge.
    if (mass < 0.5) return false;
    incident.maxEntY /= mass;
    incident.CoCg /= mass;
    return true;
}

#endif // DIRT_RT_SCREEN_DIFFUSE_CACHE_GLSL
