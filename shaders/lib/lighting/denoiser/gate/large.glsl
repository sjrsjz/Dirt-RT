#ifndef MAXENT_GATE_DENOISER_LARGE_GLSL
#define MAXENT_GATE_DENOISER_LARGE_GLSL

// REBLUR-style gate-filter schedule. Stores are owned by the including compute
// pass. Both signal domains use an 8x8 workgroup for cooperative virtual-normal
// reconstruction.

#define DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE 8
#define DENOISER_SPATIAL_LARGE_TILE_SIZE (DENOISER_SPATIAL_LARGE_WORKGROUP_SIZE + 2)
#define DENOISER_SPATIAL_LARGE_TILE_AREA (DENOISER_SPATIAL_LARGE_TILE_SIZE * DENOISER_SPATIAL_LARGE_TILE_SIZE)

// xyz is the decoded camera-relative virtual position; w is validity.
shared vec4 denoiserSpatialLargeTileVirtualPosition[DENOISER_SPATIAL_LARGE_TILE_AREA];

// Exact NRD g_Special8 coordinates. z is the normalized Gaussian radius used
// by NRD's GetGaussianWeight: exp(-0.66 * z^2).
const vec3 DENOISER_GATE_NRD_SPECIAL_8[8] = vec3[](
        vec3(-1.0, 0.0, 1.0),
        vec3(0.0, 1.0, 1.0),
        vec3(1.0, 0.0, 1.0),
        vec3(0.0, -1.0, 1.0),
        vec3(-0.3535533905932738, 0.3535533905932738, 0.5),
        vec3(0.3535533905932738, 0.3535533905932738, 0.5),
        vec3(0.3535533905932738, -0.3535533905932738, 0.5),
        vec3(-0.3535533905932738, -0.3535533905932738, 0.5));

float denoiserGateRotationAngle(ivec2 pixel) {
    // Independent pixel/frame/stage rotations break up coherent snapped-texel
    // patterns along geometry edges. g_Special8 has fourfold symmetry, so a
    // uniform angle in [0, 90 degrees) covers every distinct orientation.
    // Hash integers before conversion to retain phase precision at large frames.
    uint frameIndex = uint(max(frame_id, 0));
    uint rotationSeed = uint(pixel.x) * 0x9e3779b9u
        ^ uint(pixel.y) * 0x85ebca6bu
        ^ frameIndex * 0x27d4eb2du
        ^ uint(MAXENT_GATE_STAGE + 1) * 0xc2b2ae35u;
    float phase = float(whash(rotationSeed) >> 8u) * (1.0 / 16777216.0);
    return phase * (0.5 * PI);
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

    float rotationAngle = denoiserGateRotationAngle(pixel);
    float cs = cos(rotationAngle);
    float sn = sin(rotationAngle);
    float radiusPixels = MAXENT_GATE_BASE_RADIUS_PIXELS
        * float(MAXENT_GATE_RADIUS_SCALE);
    mat2 rotation = mat2(cs, -sn, sn, cs) * radiusPixels;

    for (int i = 0; i < 8; ++i) {
        vec3 kernelTap = DENOISER_GATE_NRD_SPECIAL_8[i];
        ivec2 samplePixel = pixel
            + ivec2(round(rotation * kernelTap.xy));
        if (!denoiserGateLargeInBounds(samplePixel, size)) continue;

        float kernelWeight = exp(-0.66 * kernelTap.z * kernelTap.z);
#include "/lib/lighting/denoiser/gate/tap.glsl"
    }

    outputSignal = denoiserGateResolve(accum);
    return true;
}

#endif // MAXENT_GATE_DENOISER_LARGE_GLSL
