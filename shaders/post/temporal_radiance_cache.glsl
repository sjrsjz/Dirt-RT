#version 430 core

// In-place sparse temporal EMA with exact Kish effective sample count (N_eff).
// Each pool voxel has one invocation, so no atomics or extra SSBO storage are needed.
#include "/lib/buffers/radiance_cache.glsl"
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
const ivec3 workGroups = ivec3(16, 16, 16);

RadianceCache smoothTemporalRadiance(RadianceCache current,
        RadianceCache previousFiltered) {
    bool currentValid = radianceCacheValueValid(current);
    bool previousValid = radianceCacheValueValid(previousFiltered);
    if (!currentValid) return previousValid ? previousFiltered : emptyCache();

    if (!previousValid) {
        current.nEff = 1.0;
        current.updateCount = 1u;
        return current;
    }

    // Exact Kish N_eff EMA:
    //   - Cold-start ramp-up uses exact arithmetic mean alpha = 1 / (N_prev + 1).
    //   - Steady-state uses alpha_min = 2 / (N_max + 1), whose exact Kish
    //     effective sample size 1 / sum(w_k^2) = (2 - alpha_min) / alpha_min == N_max.
    float maxNeff = max(float(RADIANCE_CACHE_FILTER_MAX_HIST), 1.0);
    float prevNeff = max(previousFiltered.nEff, 1.0);
    float alpha = max(1.0 / (prevNeff + 1.0), 2.0 / (maxNeff + 1.0));
    float oneMinusAlpha = 1.0 - alpha;
    float newNeff = 1.0 / (alpha * alpha + (oneMinusAlpha * oneMinusAlpha) / prevNeff);

    RadianceCache result;
    result.maxent.maxentR = mix(previousFiltered.maxent.maxentR, current.maxent.maxentR, alpha);
    result.maxent.maxentG = mix(previousFiltered.maxent.maxentG, current.maxent.maxentG, alpha);
    result.maxent.maxentB = mix(previousFiltered.maxent.maxentB, current.maxent.maxentB, alpha);
    result.nEff = newNeff;
    result.updateCount = previousFiltered.updateCount + 1u;
    return result;
}

void main() {
    uint linearIndex = gl_GlobalInvocationID.x
        + gl_GlobalInvocationID.y * 64u
        + gl_GlobalInvocationID.z * 4096u;
    ivec3 worldVoxel;
    RadianceCacheAddress address = radianceCacheAddressForPoolVoxel(
        linearIndex, camPos, worldVoxel);
    if (address.token >= RC_LOCKED_TOKEN) return;
    uint frameStamp = uint(frame_id);
    // The ray update visits only bricks pinned for the current frame.
    if (rcLoad(rcMetaAddress(address.slot, RC_META_PIN_FRAME)) != rcFrameTag(frameStamp)) return;
    bool hasHistory = radianceCacheResolvedPoolAddressHasHistory(
        address, frameStamp);
    if (hasHistory && !radianceCacheShouldUpdate(worldVoxel, frameStamp)) return;

    RadianceCache current = loadRadianceCachePlanesResolved(
        address, RC_PLANE_CURRENT_0, RC_PLANE_CURRENT_1);
    RadianceCache previousFiltered = hasHistory
        ? loadRadianceCachePlanesResolved(address, RC_PLANE_FILTERED_0, RC_PLANE_FILTERED_1)
        : emptyCache();

    RadianceCache filtered = smoothTemporalRadiance(current, previousFiltered);
    storeRadianceCachePlanesResolved(address, RC_PLANE_FILTERED_0, RC_PLANE_FILTERED_1,
        filtered);
}
