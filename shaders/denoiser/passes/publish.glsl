#if MOMENT_SPECULAR
#include "/denoiser/history/specular_geometry.glsl"
#else
#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#endif
#include "/denoiser/core/state.glsl"
#include "/denoiser/core/geometry.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
#if MOMENT_SPECULAR
uniform usampler2D colortex5;
#else
uniform usampler2D colortex4;
#endif

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(p, resolution_global))) return;
#if MOMENT_SPECULAR
    uvec4 words = texelFetch(colortex5, ivec2(p), 0);
#else
    uvec4 words = texelFetch(colortex4, ivec2(p), 0);
#endif
    MomentState filtered = momentRead(words);
    if (filtered.q <= 0.0) words = uvec4(0u);
#if MOMENT_SPECULAR
    reflectBuffer.data[addr(SPEC_N_HISTMETA, p)] = words;
    MaxEntGeometry geometry = maxentLoadGeometry(p);
    float resolvedInvHit = unpackHalf2x16(reflectBuffer.data[addr(SPEC_N_HISTGEO, p)].w).x;
    float hit = specularDecodeHitDistance(resolvedInvHit);
    vec3 ray = maxentSafeNormalize(geometry.position, vec3(0.0, 0.0, -1.0));
    float virtualDistance = geometry.distance + hit * momentDominantFactor(
        clamp(abs(dot(ray, geometry.normal)), 0.0, 1.0), geometry.roughness);
    writeReflMaxEnt(p, SpecularMaxEnt(filtered.mean, filtered.chroma),
        filtered.q > 0.0 ? virtualDistance : 0.0, float(filtered.q > 0.0));
#if DEBUG_VIEW == DEBUG_VIEW_SPECULAR_FILTERED_MONTE_CARLO_VARIANCE
    debugWriteSpecularFilteredMonteCarloStandardDeviation(p,
        filtered.q > 0.0 ? filtered.q * sqrt(momentGatePopulation(filtered, 1.8594836).x) : -1.0);
#endif
#else
    writeDiffuseDenoisedCurrentRaw(p, words);
#if DEBUG_VIEW == DEBUG_VIEW_DIFFUSE_FILTERED_MONTE_CARLO_VARIANCE
    debugWriteDiffuseFilteredMonteCarloStandardDeviation(p,
        filtered.q > 0.0 ? filtered.q * sqrt(momentGatePopulation(filtered, 1.8594836).x) : -1.0);
#endif
#endif
}
