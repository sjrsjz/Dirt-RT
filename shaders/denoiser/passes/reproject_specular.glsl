#include "/denoiser/history/specular_geometry.glsl"
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/geometry.glsl"
#ifdef MOMENT_FAST_RESPONSE
#include "/denoiser/history/lobe_history.glsl"
#endif

layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
layout(rgba32ui) uniform writeonly uimage2D colorimg6;

struct MomentReflectionHistory {
    MomentState raw;
    MomentState filtered;
    float coverage;
    float hit;
    float roughness;
    float compatibility;
};

MomentReflectionHistory momentEmptyReflectionHistory() {
    return MomentReflectionHistory(momentEmpty(), momentEmpty(), 0.0, 0.0, 1.0, 1.0);
}

bool momentReflectionFootprint(uvec2 p, vec3 position) {
    vec4 clip = rtViewProjection * vec4(position, 1.0);
    if (!(clip.w > 1e-7) || any(isinf(clip))) return false;
    vec2 projected = (clip.xy / clip.w * 0.5 + 0.5) * vec2(resolution_global);
    return all(lessThanEqual(abs(projected - vec2(p)),
        vec2(MAXENT_SPECULAR_TEMPORAL_REPROJECTION_RADIUS + 1e-5)));
}

bool momentEnvironmentHit(float t) {
    return t >= min(VPROJDIST_SKY, 65504.0) * 0.99;
}

MomentReflectionHistory momentGatherReflection(vec2 uv, uvec2 pixel,
        MaxEntGeometry center, vec3 cameraDelta, float hit, bool virtualMotion,
        float effectiveRoughness) {
    if (!all(greaterThanEqual(uv, vec2(0.0))) || !all(lessThanEqual(uv, vec2(1.0))))
        return momentEmptyReflectionHistory();
    if (virtualMotion && hit <= 0.0) return momentEmptyReflectionHistory();

    vec2 position = uv * vec2(resolution_global);
    ivec2 base = ivec2(floor(position));
    vec2 f = fract(position);
    uint material = specularHistoryMaterialSignature(center.materialID);
    float depthThreshold = MAXENT_SPECULAR_TEMPORAL_DISOCCLUSION_THRESHOLD
        * max(center.distance, 1.0);
    MomentSum raw = momentBeginSum(), filtered = momentBeginSum();
    float hitMass = 0.0, roughnessMass = 0.0, compatibilityMass = 0.0;

    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1), t = base + offset;
        if (!momentInside(t, ivec2(resolution_global))) continue;
        vec2 bilinear = mix(1.0 - f, f, vec2(offset));
        float w = bilinear.x * bilinear.y;
        if (w <= 1e-8) continue;
        uvec2 xy = uvec2(t);
        uvec4 geometry = reflectBuffer.data[addr(SPEC_N_HISTGEO, xy)];
        float distance = uintBitsToFloat(geometry.x);
        if (!(distance > 0.0) || isinf(distance)) continue;
        vec3 normal;
        uint previousMaterial;
        unpackMaxEntHistoryNormalMaterial(geometry.z, normal, previousMaterial);
        if (previousMaterial != material || dot(center.normal, normal) <= 0.0) continue;
        vec3 historyPosition = decodeNormalU(geometry.y) * distance - cameraDelta;
        if (abs(dot(historyPosition - center.position, center.normal)) > depthThreshold)
            continue;
        if (!virtualMotion && !momentReflectionFootprint(pixel, historyPosition)) continue;

        vec2 tracking = unpackHalf2x16(geometry.w);
        if (any(isnan(tracking)) || any(isinf(tracking))) continue;
        if (virtualMotion && (tracking.x <= 0.0
                || momentEnvironmentHit(tracking.x) != momentEnvironmentHit(hit))) continue;
        MomentState r = momentRead(reflectBuffer.data[addr(SPEC_N_HISTLIGHT, xy)]);
        MomentState s = momentRead(reflectBuffer.data[addr(SPEC_N_HISTMETA, xy)]);
        if (!momentValid(r) || !momentValid(s)) continue;
        float compatibility = 1.0;
#ifdef MOMENT_FAST_RESPONSE
        if (effectiveRoughness >= 0.0 && MOMENT_ROUGHNESS_GATE > 0.0) {
            float previousRoughness = momentReadLobeHistory(t / 4, frame_id - 1);
            if (previousRoughness >= 0.0)
                compatibility = exp(-MOMENT_ROUGHNESS_GATE * abs(effectiveRoughness - previousRoughness));
        }
#endif
        momentAdd(raw, r, w);
        momentAdd(filtered, s, w);
        hitMass += w * tracking.x;
        roughnessMass += w * tracking.y;
        compatibilityMass += w * compatibility;
    }

    if (raw.mass <= 1e-6 || (virtualMotion && raw.mass < 0.999))
        return momentEmptyReflectionHistory();
    float inverse = 1.0 / raw.mass;
    return MomentReflectionHistory(momentAverage(raw), momentAverage(filtered),
        min(raw.mass, 1.0), hitMass * inverse, roughnessMass * inverse,
        clamp(compatibilityMass * inverse, 0.0, 1.0));
}

MomentReflectionHistory momentReprojectReflection(uvec2 pixel, MaxEntGeometry center, float hit) {
    vec3 motion;
    float valid;
    readSurfaceMotion(pixel, motion, valid);
    if (valid < 0.5 || MOMENT_HISTORY_CAP <= 1) return momentEmptyReflectionHistory();

    vec3 cameraDelta = camPos - prevRaytracingCamPos - motion;
    vec3 ray = maxentSafeNormalize(center.position, vec3(0.0, 0.0, -1.0));
    float noV = clamp(abs(dot(center.normal, ray)), 0.0, 1.0);
    float scale = momentDominantFactor(noV, center.roughness);
    float effectiveRoughness = -1.0;
#ifdef MOMENT_FAST_RESPONSE
    effectiveRoughness = momentReadLobeHistory(ivec2(pixel / 4u), frame_id);
#endif

    vec2 surfaceUv = maxentProjectPrevious(center.position, cameraDelta);
    MomentReflectionHistory surface = momentGatherReflection(surfaceUv, pixel,
        center, cameraDelta, hit, false, effectiveRoughness);
    vec2 virtualUv = maxentProjectPrevious(ray * (center.distance + hit * scale), cameraDelta);
    MomentReflectionHistory virt = momentGatherReflection(virtualUv, pixel,
        center, cameraDelta, hit, true, effectiveRoughness);

    // Use Dirt RT's surface and reflected virtual footprints. Camera motion
    // and hit-distance agreement act on history coverage, not on stored q.
    float gloss = exp2(-200.0 * center.roughness * center.roughness);
    float targetHit = surface.coverage > 0.0 ? mix(surface.hit, hit, gloss) : hit;
    float hitError = abs(virt.hit - targetHit)
        / max(center.distance + max(virt.hit, targetHit), 1e-5);
    float hitConfidence = mix(1.0, 1.0 - clamp(20.0 * gloss * hitError, 0.0, 1.0), gloss);
    if (virt.coverage > 0.0) {
        vec2 trackedUv = maxentProjectPrevious(ray * (center.distance + virt.hit * scale), cameraDelta);
        float uvError = length((trackedUv - virtualUv) * vec2(resolution_global));
        float lobeTan = max(maxentSpecLobeTanHalfAngle(center.roughness, 0.6),
            0.5 / max(float(resolution_global.x), 1.0));
        float radius = min(hit, virt.hit) * lobeTan
            * float(resolution_global.y) / max(center.distance, 1e-4);
        hitConfidence *= 1.0 - smoothstep(0.0, radius + 0.25, uvError);
    }
    if (center.roughness == 0.0) {
        virt.coverage *= hitConfidence;
        return virt;
    }

    vec3 previousRay = maxentSafeNormalize(center.position + cameraDelta, ray);
    float halfAngle = max(atan(maxentSpecLobeTanHalfAngle(center.roughness,
        MAXENT_SPECULAR_TEMPORAL_LOBE_FRACTION)), 1.5 / 255.0);
    float angularChange = acos(clamp(dot(ray, previousRay), -1.0, 1.0));
    float surfaceConfidence = 1.0 - smoothstep(0.0, halfAngle * max(noV, 0.01), angularChange);
    float virtualConfidence = (0.1 + 0.9 * exp(-8.0 * abs(virt.roughness - center.roughness)))
        * hitConfidence;
    float virtualAmount = virt.coverage > 0.0 ? scale * virt.coverage
        * min(virtualConfidence / max(surfaceConfidence, 1e-6), 1.0) : 0.0;
    float ws = surface.coverage > 0.0 ? 1.0 - virtualAmount : 0.0;
    float wv = virt.coverage > 0.0 ? virtualAmount : 0.0;
    if (ws + wv <= 1e-6) return momentEmptyReflectionHistory();

    float blend = wv / (ws + wv);
    float coverage = mix(surface.coverage * surfaceConfidence,
        virt.coverage * virtualConfidence, blend);
    return MomentReflectionHistory(momentMix(surface.raw, virt.raw, blend),
        momentMix(surface.filtered, virt.filtered, blend), coverage,
        mix(surface.hit, virt.hit, blend), mix(surface.roughness, virt.roughness, blend),
        mix(surface.compatibility, virt.compatibility, blend));
}

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(p, resolution_global))) return;
    MaxEntGeometry geometry = maxentLoadGeometry(p);
    SpecularMaxEnt noisy;
    float hitDistance, unused;
    readReflMaxEnt(p, noisy, hitDistance, unused);
    MomentState raw = geometry.valid ? MomentState(noisy.maxEntY, noisy.CoCg, noisy.maxEntY.w, 1.0)
        : momentEmpty();
    MomentReflectionHistory history = geometry.valid
        ? momentReprojectReflection(p, geometry, hitDistance) : momentEmptyReflectionHistory();

    imageStore(colorimg6, ivec2(p), momentPack(raw));
    imageStore(colorimg4, ivec2(p), momentPack(history.raw));
    reflectBuffer.data[addr(SPEC_N_LIGHT, p)] = momentPack(history.filtered);
    reflectBuffer.data[addr(SPEC_N_MOMENT_REPROJECTION, p)] =
        floatBitsToUint(vec4(history.coverage, hitDistance, history.compatibility, 0.0));
}
