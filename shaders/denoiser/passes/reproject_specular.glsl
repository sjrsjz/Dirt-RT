#include "/denoiser/history/specular_geometry.glsl"
#include "/denoiser/history/reprojection_confidence.glsl"
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/denoiser/core/specular_guide.glsl"
#include "/lib/pbr/ggx.glsl"
#if defined(MOMENT_FAST_RESPONSE) && MOMENT_SPECULAR_PROBE_MODE != 0
#include "/denoiser/core/probe.glsl"
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#endif

layout(local_size_x = 16, local_size_y = 16) in;
uniform usampler2D colortex3;
layout(rgba32ui) uniform writeonly uimage2D colorimg6;

struct MomentReflectionHistory {
    MomentState raw;
    MomentState filtered;
    float coverage;
    float invHit;
    float roughness;
    float compatibility;
};

struct MomentReflectionMapping {
    vec4 position; // Surface and virtual addresses in history pixels.
    mat2 weightedQ; // Surface and virtual columns, each with raw and filtered q.
};

MomentReflectionHistory momentEmptyReflectionHistory() {
    return MomentReflectionHistory(momentEmpty(), momentEmpty(), 0.0, -1.0, 1.0, 1.0);
}

bool momentReflectionFootprint(uvec2 p, vec3 position) {
    vec4 clip = rtViewProjection * vec4(position, 1.0);
    if (!(clip.w > 1e-7) || any(isinf(clip))) return false;
    vec2 projected = (clip.xy / clip.w * 0.5 + 0.5) * vec2(resolution_global) - 0.5;
    return all(lessThanEqual(abs(projected - vec2(p)),
        vec2(MAXENT_SPECULAR_TEMPORAL_REPROJECTION_RADIUS + 1e-5)));
}

bool momentDeltaReflection(float roughness) {
    return roughness <= sqrt(SPECULAR_DELTA_ALPHA);
}

MomentReflectionHistory momentGatherReflection(vec2 uv, uvec2 pixel,
        MaxEntGeometry center, vec3 tapRay, vec3 centerAxis,
        float centerVar, float pixelVariance, vec3 cameraDelta, float invHit,
        bool virtualMotion, float materialRoughness, vec3 previousVirtualPoint,
        vec3 virtualNormal) {
    if (!all(greaterThanEqual(uv, vec2(0.0))) || !all(lessThanEqual(uv, vec2(1.0))))
        return momentEmptyReflectionHistory();
    bool checkVirtual = virtualMotion && MAXENT_SPECULAR_TEMPORAL_VIRTUAL_REJECTION != 0;
    if (checkVirtual && !specularInvHitValid(invHit)) return momentEmptyReflectionHistory();
    bool mirror = checkVirtual && momentDeltaReflection(center.roughness);
    bool environment = specularInvHitEnvironment(invHit);
    float targetVirtualDepth = dot(previousVirtualPoint, virtualNormal);

    vec2 position = uv * vec2(resolution_global) - 0.5;
    // A matrix round trip can leave an exact RT pixel a few FP32 ULPs away.
    // Suppress the resulting tiny bilinear taps into neighboring history.
    vec2 nearest = round(position);
    vec2 roundoff = (4.0 * 1.192092896e-7) * vec2(resolution_global);
    position = mix(position, nearest, lessThanEqual(abs(position - nearest), roundoff));
    ivec2 base = ivec2(floor(position));
    vec2 f = fract(position);
    uint material = specularHistoryMaterialSignature(center.materialID);
    float depthThreshold = MAXENT_SPECULAR_TEMPORAL_DISOCCLUSION_THRESHOLD
        * max(center.distance, 1.0);
    MomentSum raw = momentBeginSum(), filtered = momentBeginSum();
    float invHitMass = 0.0, invHitWeight = 0.0, roughnessMass = 0.0, compatibilityMass = 0.0;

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
        vec3 previousRay = decodeNormalU(geometry.y);
        vec3 historyPosition = previousRay * distance - cameraDelta;
        if (abs(dot(historyPosition - center.position, center.normal)) > depthThreshold)
            continue;
        if (!virtualMotion && !momentReflectionFootprint(pixel, historyPosition)) continue;

        vec2 tracking = unpackHalf2x16(geometry.w);
        if (any(isnan(tracking)) || any(isinf(tracking))) continue;
        bool tapInvHitValid = specularInvHitValid(tracking.x);
        if (checkVirtual && (!tapInvHitValid
                || (mirror && specularInvHitEnvironment(tracking.x) != environment))) continue;
        // Evaluate tap lobe under tapRay (current ray for virtual motion, previous
        // ray at center.position for surface motion) so bilinear neighbor parallax
        // under stationary TAA jitter never falsely penalizes history taps.
        vec3 tapAxis = momentDominantDirection(normal, tapRay, tracking.y);
        float tapVar = momentSpecularLobeVariance(tracking.y, pixelVariance);
        float lobeOverlap = momentSpecularLobeOverlap(centerAxis, centerVar, tapAxis, tapVar);
        w *= lobeOverlap;
        if (w <= 1e-8) continue;
        if (mirror) {
            if (!momentDeltaReflection(tracking.y)) continue;
            if (!environment) {
                // Compare in the virtual hit plane. Nearby grazing rays may
                // have very different radial hit distances on this plane.
                float planeCosine = dot(previousRay, virtualNormal);
                if ((targetVirtualDepth - distance * planeCosine) * planeCosine <= 0.0) continue;
                float tapHit = specularDecodeHitDistance(tracking.x);
                float tapDepth = (distance + tapHit) * planeCosine;
                float depthScale = max(abs(tapDepth), abs(targetVirtualDepth));
                float error = abs(tapDepth - targetVirtualDepth);
                // Allow for the ray origin bias and FP16 inverse-hit rounding.
                float tolerance = 0.002 + 0.002 * depthScale;
                w *= 1.0 - smoothstep(tolerance, tolerance + 0.05 * depthScale, error);
                if (w <= 1e-8) continue;
            }
        }
        MomentState r = momentRead(reflectBuffer.data[addr(SPEC_N_HISTLIGHT, xy)]);
        if (!momentValid(r)) continue;
#if defined(MOMENT_FAST_RESPONSE) && MOMENT_SPECULAR_PROBE_MODE != 0
        MomentState s = momentRead(reflectBuffer.data[addr(SPEC_N_HISTMETA, xy)]);
        if (!momentValid(s)) continue;
        momentAdd(filtered, s, w);
#endif
        float compatibility = 1.0;
#ifdef MOMENT_FAST_RESPONSE
        if (MOMENT_ROUGHNESS_GATE > 0.0)
            compatibility = exp(-MOMENT_ROUGHNESS_GATE * abs(materialRoughness - tracking.y));
#endif
        momentAdd(raw, r, w);
        if (tapInvHitValid) {
            invHitMass += w * tracking.x;
            invHitWeight += w;
        }
        roughnessMass += w * tracking.y;
        compatibilityMass += w * compatibility;
    }

    if (raw.mass <= 1e-6 || (checkVirtual && !mirror && raw.mass < 0.999))
        return momentEmptyReflectionHistory();
    float inverse = 1.0 / raw.mass;
    float resolvedInvHit = invHitWeight > 1e-6 ? invHitMass / invHitWeight : -1.0;
    return MomentReflectionHistory(momentAverage(raw), momentAverage(filtered),
        min(raw.mass, 1.0), resolvedInvHit, roughnessMass * inverse,
        clamp(compatibilityMass * inverse, 0.0, 1.0));
}

MomentReflectionHistory momentReprojectReflection(uvec2 pixel, MaxEntGeometry center,
        float invHit, uint packedVirtualNormal, out MomentReflectionMapping mapping) {
    mapping = MomentReflectionMapping(vec4(-2.0), mat2(0.0));
    vec3 motion;
    float valid;
    readSurfaceMotion(pixel, motion, valid);
    if (valid < 0.5 || MOMENT_HISTORY_CAP <= 1) return momentEmptyReflectionHistory();

    vec3 cameraDelta = camPos - prevRaytracingCamPos - motion;
    vec3 ray = maxentSafeNormalize(center.position, vec3(0.0, 0.0, -1.0));
    // Match the FP16 perceptual roughness, SNORM8 history normal, and UNORM16
    // history ray lattices so stationary surfaces stay bit-exact at r = 0.
    float materialRoughness = unpackHalf2x16(pack2HalfClampedU(0.0, center.roughness)).y;
    vec3 matchedNormal;
    uint unusedMaterial;
    unpackMaxEntHistoryNormalMaterial(packMaxEntHistoryNormalMaterial(center.normal, 0u),
        matchedNormal, unusedMaterial);
    vec3 matchedRay = decodeNormalU(encodeNormalU(ray));
    float pixelVariance = momentViewAngularVariance(ivec2(pixel), ivec2(resolution_global));
    vec3 centerAxis = momentDominantDirection(matchedNormal, matchedRay, materialRoughness);
    float centerVar = momentSpecularLobeVariance(materialRoughness, pixelVariance);
    float hit = specularDecodeHitDistance(invHit);
    if (momentDeltaReflection(center.roughness)) {
        bool environment = specularInvHitEnvironment(invHit);
        vec3 virtualPoint = ray * (center.distance + hit) + cameraDelta;
        vec4 previousTarget = environment ? vec4(ray, 0.0) : vec4(virtualPoint, 1.0);
        vec3 virtualNormal = packedVirtualNormal != 0u ? unpackSpecularVirtualNormal(packedVirtualNormal)
            : maxentSafeNormalize(virtualPoint, ray);
        vec2 uv = maxentProjectPrevious(previousTarget);
        MomentReflectionHistory history = momentGatherReflection(uv, pixel,
            center, matchedRay, centerAxis, centerVar, pixelVariance,
            cameraDelta, invHit, true, materialRoughness, virtualPoint, virtualNormal);
        if (history.coverage > 0.0) {
            mapping.position.zw = uv * vec2(resolution_global);
            mapping.weightedQ[1] = vec2(history.raw.q, history.filtered.q);
        }
        return history;
    }

    float noV = clamp(abs(dot(center.normal, ray)), 0.0, 1.0);
    float scale = momentDominantFactor(noV, center.roughness);
    vec3 previousCenterRay = decodeNormalU(encodeNormalU(
        maxentSafeNormalize(center.position + cameraDelta, ray)));
    vec2 surfaceUv = maxentProjectPrevious(center.position, cameraDelta);
    MomentReflectionHistory surface = momentGatherReflection(surfaceUv, pixel,
        center, previousCenterRay, centerAxis, centerVar, pixelVariance,
        cameraDelta, invHit, false, materialRoughness, vec3(0.0), vec3(0.0));
    vec2 virtualUv = maxentProjectPrevious(ray * (center.distance + hit * scale), cameraDelta);
    MomentReflectionHistory virt = momentGatherReflection(virtualUv, pixel,
        center, matchedRay, centerAxis, centerVar, pixelVariance,
        cameraDelta, invHit, true, materialRoughness, vec3(0.0), vec3(0.0));

    // Lobe overlap is already folded into surface.coverage and virt.coverage.
    // Optional virtual hit-distance rejection further attenuates virt when virtual parallax shifts UV.
    float virtualConfidence = 1.0;
#if MAXENT_SPECULAR_TEMPORAL_VIRTUAL_REJECTION
    float virtualShift = length((virtualUv - surfaceUv) * vec2(resolution_global));
    float parallax = smoothstep(0.0, 0.25, virtualShift);
    float gloss = exp2(-200.0 * center.roughness * center.roughness);
    float targetInvHit = surface.coverage > 0.0 && specularInvHitValid(surface.invHit)
        ? (specularInvHitValid(invHit) ? mix(surface.invHit, invHit, gloss) : surface.invHit)
        : invHit;
    float targetHit = specularDecodeHitDistance(targetInvHit);
    float virtHit = specularDecodeHitDistance(virt.invHit);
    float hitError = abs(virtHit - targetHit)
        / max(center.distance + max(virtHit, targetHit), 1e-5);
    float hitConfidence = mix(1.0, 1.0 - clamp(20.0 * gloss * hitError, 0.0, 1.0), gloss * parallax);
    if (virt.coverage > 0.0 && specularInvHitValid(virt.invHit)) {
        vec2 trackedUv = maxentProjectPrevious(ray * (center.distance + virtHit * scale), cameraDelta);
        float uvError = length((trackedUv - virtualUv) * vec2(resolution_global));
        float lobeTan = max(maxentSpecLobeTanHalfAngle(center.roughness, 0.6),
            0.5 / max(float(resolution_global.x), 1.0));
        float radius = min(hit, virtHit) * lobeTan
            * float(resolution_global.y) / max(center.distance, 1e-4);
        hitConfidence *= 1.0 - smoothstep(0.0, radius + 0.25, uvError);
    }
    virtualConfidence = hitConfidence;
#endif
    float virtEffective = virt.coverage * virtualConfidence;
    float virtualAmount = virtEffective > 0.0
        ? scale * min(virtEffective / max(surface.coverage, 1e-6), 1.0)
        : 0.0;
    float ws = (1.0 - virtualAmount) * surface.coverage;
    float wv = virtualAmount * virtEffective;
    if (ws + wv <= 1e-6) return momentEmptyReflectionHistory();

    float blend = wv / (ws + wv);
    float coverage = mix(surface.coverage, virtEffective, blend);
    if (surface.coverage > 0.0)
        mapping.position.xy = surfaceUv * vec2(resolution_global);
    if (virt.coverage > 0.0)
        mapping.position.zw = virtualUv * vec2(resolution_global);
    mapping.weightedQ = mat2((1.0 - blend) * vec2(surface.raw.q, surface.filtered.q),
        blend * vec2(virt.raw.q, virt.filtered.q));
    float blendedInvHit = -1.0;
    bool sInvValid = specularInvHitValid(surface.invHit);
    bool vInvValid = specularInvHitValid(virt.invHit);
    if (sInvValid && vInvValid) blendedInvHit = mix(surface.invHit, virt.invHit, blend);
    else if (sInvValid) blendedInvHit = surface.invHit;
    else if (vInvValid) blendedInvHit = virt.invHit;
    return MomentReflectionHistory(momentMix(surface.raw, virt.raw, blend),
        momentMix(surface.filtered, virt.filtered, blend), coverage,
        blendedInvHit, mix(surface.roughness, virt.roughness, blend),
        mix(surface.compatibility, virt.compatibility, blend));
}

#if MOMENT_HISTORY_CAP > 1
shared vec4 reflectionHistoryPositions[gl_WorkGroupSize.y][gl_WorkGroupSize.x];
shared uvec2 reflectionHistoryGeometry[gl_WorkGroupSize.y][gl_WorkGroupSize.x];

vec2 momentReflectionHistoryPosition(ivec2 p, bool virtualMotion) {
    vec4 position = reflectionHistoryPositions[p.y][p.x];
    return virtualMotion ? position.zw : position.xy;
}

bool momentReflectionHistoryConnected(ivec2 p, uvec2 center, vec2 position,
        bool virtualMotion) {
    uvec2 neighbor = reflectionHistoryGeometry[p.y][p.x];
    // The low bits distinguish the delta and environment virtual maps.
    uint signatureMask = virtualMotion ? 0xffffffffu : 0xfffffffcu;
    float z = uintBitsToFloat(neighbor.x), centerZ = uintBitsToFloat(center.x);
    return all(greaterThanEqual(position, vec2(0.0))) && z > 0.0
        && ((neighbor.y ^ center.y) & signatureMask) == 0u
        && abs(z - centerZ) <= max(MAXENT_SPECULAR_TEMPORAL_DISOCCLUSION_THRESHOLD * centerZ, 1e-3);
}

float momentReflectionHistoryQScale(ivec2 p, bool virtualMotion) {
    uvec2 geometry = reflectionHistoryGeometry[p.y][p.x];
    // Coordinate-based quads also work on devices with different subgroup layouts.
    ivec2 px = p ^ ivec2(1, 0), py = p ^ ivec2(0, 1), pxy = p ^ ivec2(1, 1);
    vec2 x = momentReflectionHistoryPosition(px, virtualMotion);
    vec2 y = momentReflectionHistoryPosition(py, virtualMotion);
    if (!momentReflectionHistoryConnected(px, geometry, x, virtualMotion)
        || !momentReflectionHistoryConnected(py, geometry, y, virtualMotion)) return 1.0;

    vec2 center = momentReflectionHistoryPosition(p, virtualMotion);
    float area = determinant(mat2(x - center, y - center));
    vec2 xy = momentReflectionHistoryPosition(pxy, virtualMotion);
    if (momentReflectionHistoryConnected(pxy, geometry, xy, virtualMotion)) {
        float opposite = determinant(mat2(xy - y, xy - x));
        if (area * opposite < 0.0) return 1.0;
        area = 0.5 * (area + opposite);
    }
    return momentHistoryQScale(abs(area), vec2(resolution_global));
}
#endif

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    bool inBounds = all(lessThan(p, resolution_global));
    MomentReflectionMapping mapping = MomentReflectionMapping(vec4(-2.0), mat2(0.0));
    vec4 metadata = vec4(0.0, -1.0, 0.0, -1.0);
#if MOMENT_HISTORY_CAP > 1
    uvec2 geometryWord = uvec2(0u);
#endif
    if (inBounds) {
        MaxEntGeometry geometry = maxentLoadGeometry(p);
        SpecularMaxEnt noisy;
        float rawInvHit;
        uint virtualNormal;
        readReflMaxEntSample(p, noisy, rawInvHit, virtualNormal);
        float filteredInvHit = uintBitsToFloat(texelFetch(colortex3, ivec2(p), 0).w);
        MomentState raw = momentEmpty();
        MomentReflectionHistory history = momentEmptyReflectionHistory();
        if (geometry.valid) {
            raw = MomentState(noisy.maxEntY, noisy.CoCg, noisy.maxEntY.w, 1.0);
            history = momentReprojectReflection(p, geometry, filteredInvHit, virtualNormal, mapping);
#if MOMENT_HISTORY_CAP > 1
            float viewZ = -(mat3(rtModelView) * geometry.position).z;
            uint signature = (specularHistoryMaterialSignature(geometry.materialID) << 2u)
                | uint(momentDeltaReflection(geometry.roughness))
                | (uint(specularInvHitEnvironment(filteredInvHit)) << 1u);
            geometryWord = uvec2(floatBitsToUint(viewZ), signature);
#endif
        }
        metadata = vec4(history.coverage, filteredInvHit, history.compatibility, history.invHit);
        imageStore(colorimg6, ivec2(p), momentPack(raw));
        reflectBuffer.data[addr(SPEC_N_LIGHT, p)] = momentPack(history.raw);
#if defined(MOMENT_FAST_RESPONSE) && MOMENT_SPECULAR_PROBE_MODE != 0
        if (momentMatchedProbeEnabled())
            imageStore(colorimg5, ivec2(p), momentPack(history.filtered));
#endif
    }

    vec2 qIncrease = vec2(0.0);
#if MOMENT_HISTORY_CAP > 1
    ivec2 local = ivec2(gl_LocalInvocationID.xy);
    reflectionHistoryPositions[local.y][local.x] = mapping.position;
    reflectionHistoryGeometry[local.y][local.x] = geometryWord;
    barrier();
    if (mapping.weightedQ[0].x > 0.0)
        qIncrease += mapping.weightedQ[0] * (momentReflectionHistoryQScale(local, false) - 1.0);
    if (mapping.weightedQ[1].x > 0.0)
        qIncrease += mapping.weightedQ[1] * (momentReflectionHistoryQScale(local, true) - 1.0);
#endif
    if (!inBounds) return;
    reflectBuffer.data[addr(SPEC_N_MOMENT_REPROJECTION, p)] = uvec4(floatBitsToUint(metadata.x),
        packHalf2x16(vec2(metadata.y, qIncrease.y)),
        packHalf2x16(vec2(metadata.z, metadata.w)),
        floatBitsToUint(qIncrease.x));
}
