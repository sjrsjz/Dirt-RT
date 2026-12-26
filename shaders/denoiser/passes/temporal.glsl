#if MOMENT_SPECULAR
#include "/denoiser/history/specular_geometry.glsl"
#else
#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#endif
#include "/denoiser/core/state.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
#if MOMENT_SPECULAR
uniform usampler2D colortex6;
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#else
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
#endif

#ifdef MOMENT_FAST_RESPONSE
#include "/denoiser/core/full_guide.glsl"
#include "/denoiser/core/probe.glsl"
uniform usampler2D momentProbeGuideSampler;
uniform usampler2D momentResponseSampler;

float momentUpsampleResponse(ivec2 p, ivec2 size) {
#if MOMENT_SPECULAR
    if (!momentMatchedProbeEnabled()) return 0.0;
#else
    if (MOMENT_DIFFUSE_LAMBDA <= 0.0) return 0.0;
#endif
    vec2 position = (vec2(p) + 0.5) * 0.25 - 0.5;
    ivec2 base = ivec2(floor(position));
    vec2 f = fract(position);
    vec3 plane = momentFullPlane(p, size);
    float sum = 0.0, mass = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1), t = base + offset;
        if (!momentInside(t, (size + 3) / 4)) continue;
        MomentProbeGuide guide = momentReadProbeGuide(texelFetch(momentProbeGuideSampler, t, 0), t);
        vec2 response = unpackHalf2x16(texelFetch(momentResponseSampler, t, 0).x);
        if (guide.coverage <= 0.0 || response.y <= 0.0) continue;
        vec2 bilinear = mix(1.0 - f, f, vec2(offset));
        float w = bilinear.x * bilinear.y * guide.coverage * response.y
            * exp(-momentPlaneDistance(plane, p, guide.representative, guide.depth));
        sum += w * response.x;
        mass += w;
    }
    return mass > 1e-8 ? clamp(sum / mass, 0.0, 1.0) : 0.0;
}

#endif

void main() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(pixel, resolution_global))) return;
    ivec2 p = ivec2(pixel);
#if MOMENT_SPECULAR
    MomentState current = momentRead(texelFetch(colortex6, p, 0));
    MomentState old = momentRead(reflectBuffer.data[addr(SPEC_N_LIGHT, pixel)]);
    uvec4 guide = reflectBuffer.data[addr(SPEC_N_MOMENT_REPROJECTION, pixel)];
    vec2 reprojection = uintBitsToFloat(guide.xw);
    float currentInvHit = unpackHalf2x16(guide.y).x;
    float historyInvHit = unpackHalf2x16(guide.z).y;
#else
    float distance = uintBitsToFloat(diffuseBuffer.data[addr(DIF_N_SURFACE, pixel)].w);
    MomentState current = distance >= 0.0 && !isinf(distance)
        ? momentRead(readDiffuseLightRTRaw(pixel)) : momentEmpty();
    MomentState old = momentRead(readDiffuseSwapRaw(pixel));
    vec2 reprojection = readDiffuseReprojectionMetadata(pixel, uint(frame_id));
#endif

    bool valid = momentValid(current);
    float alpha = 1.0;
    if (valid && momentValid(old)) {
        // Reprojected packets store q <= 1. A shrunken footprint can have
        // fewer than one effective sample, so apply its FP32 correction here.
        old.q += reprojection.y;
        alpha = momentTemporalAlpha(current.q, old.q, clamp(reprojection.x, 0.0, 1.0),
            float(MOMENT_HISTORY_CAP));
    }
    float baseAlpha = alpha;
#ifdef MOMENT_FAST_RESPONSE
    if (valid && alpha < 1.0)
        alpha += (1.0 - alpha) * momentUpsampleResponse(p, ivec2(resolution_global));
#endif
    MomentState result = valid ? momentTemporal(current, old, alpha) : momentEmpty();
    uvec4 words = momentPack(result);

#if MOMENT_SPECULAR
    imageStore(colorimg5, p, words);
    if (valid) {
        MaxEntGeometry geometry = maxentLoadGeometry(pixel);
        float resolvedInvHit = currentInvHit;
        if (alpha < 1.0 && specularInvHitValid(historyInvHit)) {
            resolvedInvHit = specularInvHitValid(currentInvHit)
                ? mix(historyInvHit, currentInvHit, alpha)
                : historyInvHit;
        }
        writeMomentSpecularTemporalHistory(pixel, words, geometry.position,
            geometry.normal, specularHistoryMaterialSignature(geometry.materialID),
            resolvedInvHit, geometry.roughness);
        debugWriteSpecularTemporalState(pixel, words.xyz,
            specularDecodeHitDistance(resolvedInvHit), 1.0 - alpha);
    } else {
        reflectBuffer.data[addr(SPEC_N_HISTGEO, pixel)] = uvec4(0u);
        reflectBuffer.data[addr(SPEC_N_HISTLIGHT, pixel)] = uvec4(0u);
        debugWriteSpecularTemporalStateInvalid(pixel);
    }
    debugWriteSpecularNoiseOnlyCurrentWeight(pixel, valid ? baseAlpha : -1.0);
#if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_CURRENT_WEIGHT
    debugWriteSpecularGateState(pixel, vec4(0.0), 0.0, valid ? alpha : -1.0);
#elif !defined(MOMENT_FAST_RESPONSE)
    debugWriteSpecularGateStateInvalid(pixel);
#elif DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_FILTERED_CURRENT || DEBUG_VIEW == DEBUG_VIEW_SPECULAR_GATE_ESTIMATOR_VARIANCE
    if (!momentMatchedProbeEnabled()) debugWriteSpecularGateStateInvalid(pixel);
#endif
#if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_PREPARED_MONTE_CARLO_VARIANCE
    debugWriteSpecularPreparedMonteCarloStandardDeviation(pixel,
        valid ? sqrt(momentGatePopulation(result, 1.8594836).x) : -1.0);
#endif
#else
    imageStore(colorimg4, p, words);
    diffuseBuffer.data[addr(DIF_N_HIST, pixel)] = words;
    if (valid) {
        writeDiffuseHistGeo(pixel, reconstructPrimaryRelativePosition(pixel, distance),
            readDiffuseGeometryNormal(pixel), momentNeff(result.q));
    } else {
        writeDiffuseHistGeoInvalid(pixel);
    }
    debugWriteDiffuseNoiseOnlyCurrentWeight(pixel, valid ? baseAlpha : -1.0);
#if DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_GATE_CURRENT_WEIGHT
    debugWriteDiffuseGateState(pixel, vec4(0.0), 0.0, valid ? alpha : -1.0);
#elif !defined(MOMENT_FAST_RESPONSE)
    debugWriteDiffuseGateStateInvalid(pixel);
#endif
#if DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_PREPARED_MONTE_CARLO_VARIANCE
    debugWriteDiffusePreparedMonteCarloStandardDeviation(pixel,
        valid ? sqrt(momentGatePopulation(result, 1.8594836).x) : -1.0);
#endif
#endif
}
