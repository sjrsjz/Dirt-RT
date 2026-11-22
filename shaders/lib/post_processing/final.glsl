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

#if defined(HDR_MOD_INSTALLED) && defined(HDR_ENABLED)
uniform float HdrGamePeakBrightness;
uniform float HdrGamePaperWhiteBrightness;
uniform float HdrUIBrightness;

vec3 mapHdrSceneNits(vec3 exposed, float paperWhite, float peak) {
    float luminance = max(dot(exposed, vec3(0.2126, 0.7152, 0.0722)), 0.0);
    float shoulderInput = max(luminance, 1.0);
    float headroom = peak - paperWhite;
    float highlight = (shoulderInput - 1.0) * paperWhite;
    // Keep diffuse white at paper white and roll brighter values toward peak.
    float shoulderNits = min(peak, paperWhite + headroom * (highlight / max(headroom + highlight, 1e-6)));
    float scale = shoulderNits / shoulderInput;
    vec3 nits = exposed * scale;

    // Reduce saturation at the display boundary while preserving luminance.
    float lumaNits = luminance * scale;
    float maxChannel = max(max(nits.r, nits.g), nits.b);
    float chromaScale = clamp((peak - lumaNits) / max(maxChannel - lumaNits, 1e-6), 0.0, 1.0);
    return mix(vec3(lumaNits), nits, chromaScale);
}

vec3 encodeHdrScene(vec3 nits) {
    // HDR Mod decodes this extended sRGB signal and scales it by UI brightness.
    vec3 linear = nits / max(HdrUIBrightness, 1.0);
    return sign(linear) * srgb_encode_magnitude(abs(linear));
}
#endif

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
#if defined(HDR_MOD_INSTALLED) && defined(HDR_ENABLED)
    float peak = max(HdrGamePeakBrightness, 1.0);
    float paperWhite = clamp(HdrGamePaperWhiteBrightness, 1.0, peak);
#endif
#if DEBUG_VIEW_VARIANCE_DIAGNOSTIC
    // Preserve the diagnostic scale with display white as the reference.
    #if defined(HDR_MOD_INSTALLED) && defined(HDR_ENABLED)
    fragColor = vec4(encodeHdrScene(clamp(scene, 0.0, 1.0) * paperWhite), 1.0);
    #else
    fragColor = vec4(linear_to_srgb(scene), 1.0);
    #endif
    return;
#endif
    vec3 hdr = scene;
    if (BLOOM_MIX > 0.0) {
        vec3 bloom = reconstructBloom(pix, textureSize(colortex0, 0));
        hdr = mix(scene, bloom, BLOOM_MIX);
    }
    vec3 exposed = apply_shadow_toe(hdr * avgExposure, EXPOSURE_CURVE_K);
#if defined(HDR_MOD_INSTALLED) && defined(HDR_ENABLED)
    fragColor = vec4(encodeHdrScene(mapHdrSceneNits(exposed, paperWhite, peak)), 1.0);
#else
    fragColor = vec4(linear_to_srgb(TonyMcMapface_Tiny(exposed)), 1.0);
#endif
    if (any(isnan(fragColor.xyz))) fragColor.xyz = vec3(0.0);
}
