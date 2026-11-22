#version 430 core
// Reconstruct the near bloom levels, composite the low-frequency tail and tone map.
#include "/lib/buffers/frame_data.glsl"
#include "/lib/post_processing/bloom_reconstruction.glsl"
#include "/lib/post_processing/tonemap.glsl"
#include "/lib/debug/view_ids.glsl"

uniform sampler2D colortex0;
uniform sampler2D bloomBlur_Sampler;

/* RENDERTARGETS: 0 */
layout(location = 0) out vec4 fragColor;

vec3 reconstructBloom(ivec2 pixel, ivec2 screenSize) {
    ivec2 atlasSize = textureSize(bloomAtlas_Sampler, 0);
    ivec2 scratchSize = textureSize(bloomBlur_Sampler, 0);
    ivec2 coarseSize = bloomCoarseSize(atlasSize, scratchSize);
    vec2 screenUV = vec2(pixel) / vec2(screenSize);
    float weightSum;
    vec3 bloom = sumBloomLevels(screenUV, atlasSize, 0, BLOOM_FIRST_COARSE_LEVEL, weightSum);
    if (all(greaterThan(coarseSize, ivec2(0)))) {
        // Match the centered sampler to the native j/N lattice of the pyramid.
        vec2 coarseTexel = min(screenUV * vec2(coarseSize), vec2(coarseSize - 1));
        vec4 coarse = textureLod(bloomBlur_Sampler,
            (coarseTexel + 0.5) / vec2(scratchSize), 0.0);
        bloom += coarse.rgb;
        weightSum += coarse.a;
    }
    return bloomSafeFloat(bloom / max(weightSum, 1e-5));
}

void main() {
    ivec2 pix = ivec2(gl_FragCoord.xy);
    vec3 scene = bloomSafeFloat(texelFetch(colortex0, pix, 0).rgb);
#if DEBUG_VIEW_VARIANCE_DIAGNOSTIC
    // In particular, sigma=-2 is neutral gray. Exposing it as HDR turned it
    // into white speckles and made unknown uncertainty look like overflow.
    fragColor = vec4(linear_to_srgb(scene), 1.0);
    return;
#endif
    vec3 hdr = scene;
    if (BLOOM_MIX > 0.0) {
        vec3 bloom = reconstructBloom(pix, textureSize(colortex0, 0));
        hdr = mix(scene, bloom, BLOOM_MIX);
    }
    vec3 mapped = TonyMcMapface_Tiny(apply_shadow_toe(hdr * avgExposure, EXPOSURE_CURVE_K));
    fragColor = vec4(linear_to_srgb(mapped), 1.0);
    if (any(isnan(fragColor.xyz))) fragColor.xyz = vec3(0.0);
}
