#ifndef BLOOM_RECONSTRUCTION_GLSL
#define BLOOM_RECONSTRUCTION_GLSL

#include "/lib/post_processing/bloom.glsl"

uniform sampler2D bloomAtlas_Sampler;

const int BLOOM_FIRST_COARSE_LEVEL = 2;
const float BLOOM_LEVEL_WEIGHT[9] = float[9](
    1.0, 0.3535533906, 0.1924500897,
    0.125, 0.0894427191, 0.0680413817,
    0.0539949247, 0.0441941738, 0.0370370370);

ivec2 bloomCoarseSize(ivec2 atlasSize, ivec2 scratchSize) {
    return min(bloomSize(1, atlasSize), scratchSize);
}

// Pair the positive cubic B-spline taps into two bilinear offsets per axis.
// xy are the pair weights, zw are the offsets relative to floor(x).
vec4 bloomCubicPairs(float x) {
    float x2 = x * x;
    float x3 = x2 * x;
    float oneMinusX = 1.0 - x;
    float w0 = oneMinusX * oneMinusX * oneMinusX * (1.0 / 6.0);
    float w1 = (3.0 * x3 - 6.0 * x2 + 4.0) * (1.0 / 6.0);
    float w3 = x3 * (1.0 / 6.0);
    float pair0 = w0 + w1;
    float pair1 = 1.0 - pair0;
    return vec4(pair0, pair1,
        -1.0 + w1 / pair0, 1.0 + w3 / pair1);
}

vec3 sampleBloomCubic4(vec2 screenUV, ivec2 origin, ivec2 levelSize,
        vec2 invAtlasSize) {
    vec2 source = screenUV * vec2(levelSize);
    ivec2 base = ivec2(floor(source));
    vec2 f = fract(source);
    vec4 pairX = bloomCubicPairs(f.x);
    vec4 pairY = bloomCubicPairs(f.y);
    vec2 sampleX = pairX.zw + float(base.x);
    vec2 sampleY = pairY.zw + float(base.y);

    // Clamp inside the packed atlas rectangle before filtering. This exactly
    // reproduces repeated edge texels without leaking into an adjacent LOD.
    sampleX = clamp(sampleX, 0.0, float(levelSize.x - 1));
    sampleY = clamp(sampleY, 0.0, float(levelSize.y - 1));
    vec2 atlasOrigin = vec2(origin) + 0.5;

    vec3 row0 =
        textureLod(bloomAtlas_Sampler,
            (atlasOrigin + vec2(sampleX.x, sampleY.x)) * invAtlasSize,
            0.0).rgb * pairX.x
      + textureLod(bloomAtlas_Sampler,
            (atlasOrigin + vec2(sampleX.y, sampleY.x)) * invAtlasSize,
            0.0).rgb * pairX.y;
    vec3 row1 =
        textureLod(bloomAtlas_Sampler,
            (atlasOrigin + vec2(sampleX.x, sampleY.y)) * invAtlasSize,
            0.0).rgb * pairX.x
      + textureLod(bloomAtlas_Sampler,
            (atlasOrigin + vec2(sampleX.y, sampleY.y)) * invAtlasSize,
            0.0).rgb * pairX.y;
    return row0 * pairY.x + row1 * pairY.y;
}

vec3 sumBloomLevels(vec2 screenUV, ivec2 atlasSize, int firstLevel,
        int endLevel, out float weightSum) {
    vec2 invAtlasSize = 1.0 / vec2(atlasSize);
    weightSum = 0.0;
    vec3 sum = vec3(0.0);
    for (int level = firstLevel; level < endLevel; ++level) {
        ivec2 levelSize = bloomSize(level, atlasSize);
        if (any(lessThanEqual(levelSize, ivec2(0)))) continue;
        float weight = BLOOM_LEVEL_WEIGHT[level];
        sum += sampleBloomCubic4(screenUV, bloomOrigin(level, atlasSize),
            levelSize, invAtlasSize) * weight;
        weightSum += weight;
    }
    return sum;
}

vec3 reconstructBloomAtPixel(ivec2 pixel, ivec2 atlasSize) {
    float weightSum;
    vec3 sum = sumBloomLevels(vec2(pixel) / vec2(atlasSize), atlasSize,
        0, BLOOM_LEVEL_WEIGHT.length(), weightSum);
    return bloomSafeFloat(sum / max(weightSum, 1e-5));
}

#endif
