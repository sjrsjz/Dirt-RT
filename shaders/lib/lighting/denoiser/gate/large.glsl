#ifndef MAXENT_GATE_DENOISER_LARGE_GLSL
#define MAXENT_GATE_DENOISER_LARGE_GLSL

// Four-pass separable gate schedule. Stores are owned by the including compute
// pass. Both signal domains use an 8x8 workgroup for cooperative virtual-normal
// reconstruction.

#define DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE 8
#define DENOISER_SPATIAL_LARGE_TILE_SIZE (DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE + 2)
#define DENOISER_SPATIAL_LARGE_TILE_AREA (DENOISER_SPATIAL_LARGE_TILE_SIZE * DENOISER_SPATIAL_LARGE_TILE_SIZE)

// xyz is the decoded camera-relative virtual position; w is validity.
shared vec4 denoiserSpatialLargeTileVirtualPosition[DENOISER_SPATIAL_LARGE_TILE_AREA];

// Center plus +/-1..4 box-convolution taps, scaled to unit center weight.
// Unlike a truncated Gaussian followed by a large stride, these weights
// partition evenly into four sampling phases. The schedule is fixed;
// no changing random phase is introduced into the independent-current gate.
const float DENOISER_GATE_KERNEL_WEIGHT[5] = float[](
    1.0, 0.9, 0.6, 0.3, 0.1);

ivec2 denoiserGateKernelOffset(int tap) {
#if MAXENT_GATE_STAGE < 2
    const int stride = 1;
#else
    const int stride = MAXENT_GATE_WIDE_STRIDE_PIXELS;
#endif
#if MAXENT_GATE_STAGE == 0 || MAXENT_GATE_STAGE == 2
    return ivec2(tap * stride, 0);
#else
    return ivec2(0, tap * stride);
#endif
}

float denoiserGateKernelWeight(int tap) {
    return DENOISER_GATE_KERNEL_WEIGHT[abs(tap)];
}

bool denoiserGateLargeInBounds(ivec2 pixel, ivec2 size) {
    return all(greaterThanEqual(pixel, ivec2(0))) && all(lessThan(pixel, size));
}

vec4 denoiserGateLargePackVirtualPosition(
        ivec2 pixel, uvec4 signalWords) {
    vec3 position;
    if (!denoiserSpatialTryVirtualWorldPositionFromWords(
            pixel, signalWords, position))
        return vec4(0.0);
    return vec4(position, 1.0);
}

vec3 denoiserGateLargeReadVirtualPosition(uint tileIndex, vec3 fallback) {
    vec4 packedPosition = denoiserSpatialLargeTileVirtualPosition[tileIndex];
    return packedPosition.w > 0.0 ? packedPosition.xyz : fallback;
}

bool denoiserGateFilterLarge(ivec2 pixel,
        out DenoiserMaxEntSignal outputSignal) {
    ivec2 size = denoiserSpatialImageSize();
    uvec2 localID = gl_LocalInvocationID.xy;
    ivec2 tileOrigin = ivec2(gl_WorkGroupID.xy * uint(DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE)) - ivec2(1);

    uint centerIndex = (localID.y + 1u) * uint(DENOISER_SPATIAL_LARGE_TILE_SIZE) + localID.x + 1u;
    uvec4 centerSignalWords = denoiserInvalidMaxEntSignalWords();
    if (denoiserGateLargeInBounds(pixel, size)) {
        centerSignalWords = denoiserSpatialLoadSignalWords(pixel);
    }
    denoiserSpatialLargeTileVirtualPosition[centerIndex] =
        denoiserGateLargePackVirtualPosition(pixel, centerSignalWords);

    // The 8x8 interior is written exactly once by its owning invocation.
    // Cooperatively fetch only the 36 one-pixel halo entries.
    uint workgroupArea = uint(DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE * DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE);
    for (uint tileIndex = gl_LocalInvocationIndex;
        tileIndex < uint(DENOISER_SPATIAL_LARGE_TILE_AREA);
        tileIndex += workgroupArea) {
        uint tileX = tileIndex % uint(DENOISER_SPATIAL_LARGE_TILE_SIZE);
        uint tileY = tileIndex / uint(DENOISER_SPATIAL_LARGE_TILE_SIZE);
        bool interior = tileX >= 1u
                && tileX <= uint(DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE)
                && tileY >= 1u
                && tileY <= uint(DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE);
        if (interior) continue;

        ivec2 sourcePixel = tileOrigin + ivec2(tileX, tileY);
        vec4 packedPosition = vec4(0.0);
        if (denoiserGateLargeInBounds(sourcePixel, size)) {
            packedPosition = denoiserGateLargePackVirtualPosition(
                    sourcePixel,
                    denoiserSpatialLoadSignalWords(sourcePixel));
        }
        denoiserSpatialLargeTileVirtualPosition[tileIndex] = packedPosition;
    }

    barrier();
    outputSignal = denoiserEmptyMaxEntSignal();
    if (!denoiserGateLargeInBounds(pixel, size)) return false;

    if (!denoiserSpatialPreparedSignalWordsValid(centerSignalWords))
        return false;
    uvec4 centerGeometryWords = denoiserSpatialLoadGeometryWords(pixel);
    if (!denoiserSpatialGeometryWordsValid(centerGeometryWords))
        return false;
    DenoiserSpatialCenterGeometry centerGeometry =
        denoiserSpatialDecodeCenterGeometry(centerGeometryWords, pixel);

    DenoiserMaxEntSignal centerSignal = denoiserUnpackMaxEntSignalTrusted(centerSignalWords);
    if (!statisticsValidEffectiveSampleCount(centerGeometry.effectiveSamples))
        return false;
    float surfaceRejectionScale = denoiserSpatialDistanceRejectionScale(
        centerGeometry.surfaceDistance, float(size.y));
    float centerRejectionSigma = centerSignal.CoCg.x;
    MaxEntLightMetric centerMetric = maxentPrepareLightMetric(centerSignal.maxEntY);
    float virtualDistanceAlpha = centerGeometry.ggxAlpha;
    vec3 centerVirtualPosition =
        denoiserSpatialLargeTileVirtualPosition[centerIndex].xyz;
    float virtualRejectionScale = denoiserSpatialVirtualRejectionScale(
            centerGeometry.ggxAlpha, centerSignal.virtualDistance);
    uint rowStride = uint(DENOISER_SPATIAL_LARGE_TILE_SIZE);

    vec3 virtualTangentX = -denoiserGateLargeReadVirtualPosition(centerIndex - 1u, centerVirtualPosition);
    virtualTangentX += denoiserGateLargeReadVirtualPosition(centerIndex + 1u, centerVirtualPosition);
    vec3 virtualTangentY = -denoiserGateLargeReadVirtualPosition(centerIndex - rowStride, centerVirtualPosition);
    virtualTangentY += denoiserGateLargeReadVirtualPosition(centerIndex + rowStride, centerVirtualPosition);
    vec3 centerVirtualNormal = denoiserSpatialVirtualNormal(
        virtualTangentX, virtualTangentY, centerGeometry.primaryRay);
    float lightDifferenceScale = DENOISER_SPATIAL_PHI_LUMINANCE;

    DenoiserGateAccumulator accum = denoiserGateBegin(centerSignal);

    for (int tap = -4; tap <= 4; ++tap) {
        if (tap == 0) continue; // The center was accumulated by denoiserGateBegin.
        ivec2 samplePixel = pixel + denoiserGateKernelOffset(tap);
        if (!denoiserGateLargeInBounds(samplePixel, size)) continue;

        float kernelWeight = denoiserGateKernelWeight(tap);
#include "/lib/lighting/denoiser/gate/tap.glsl"
    }

    outputSignal = denoiserGateResolve(accum);
    return true;
}

#endif // MAXENT_GATE_DENOISER_LARGE_GLSL
