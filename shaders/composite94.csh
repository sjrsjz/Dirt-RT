#version 430 core

layout(local_size_x = 8, local_size_y = 8) in;
const vec2 workGroupsRender = vec2(0.25, 0.25);

#include "/lib/post_processing/bloom_reconstruction.glsl"
#include "/lib/debug/view_ids.glsl"

layout(rgba32f) uniform writeonly image2D bloomBlur;

void main() {
#if !DEBUG_VIEW_VARIANCE_DIAGNOSTIC
    if (BLOOM_MIX <= 0.0) return;
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 atlasSize = textureSize(bloomAtlas_Sampler, 0);
    ivec2 coarseSize = bloomCoarseSize(atlasSize, imageSize(bloomBlur));
    if (any(greaterThanEqual(pixel, coarseSize))) return;

    // The horizontal intermediate has reached its last consumer in pass 93.
    // Keep L0/L1 at full reconstruction quality for the core of the halo.
    float weightSum;
    vec3 sum = sumBloomLevels(vec2(pixel) / vec2(coarseSize), atlasSize,
        BLOOM_FIRST_COARSE_LEVEL, BLOOM_LEVEL_WEIGHT.length(), weightSum);
    imageStore(bloomBlur, pixel, vec4(sum, weightSum));
#endif
}
