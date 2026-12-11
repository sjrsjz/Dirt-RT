#version 430 core

// In-place sparse temporal processing. Each pool voxel has exactly one
// invocation, so neither the RIS reservoir nor the radiance-field accumulator
// needs atomics or additional SSBO storage.
#include "/lib/buffers/radiance_cache.glsl"
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
const ivec3 workGroups = ivec3(16, 16, 16);

uint radianceCacheRisHash(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}
float radianceCacheRisRandom(ivec3 worldVoxel, uint frameStamp) {
    uvec3 v = uvec3(worldVoxel);
    uint seed = v.x * 0x8da6b343u ^ v.y * 0xd8163841u
        ^ v.z * 0xcb1ab31fu ^ frameStamp * 0x9e3779b9u;
    // Exact FP32 grid in [0,1): converting all 32 bits can round up to 1.
    return float(radianceCacheRisHash(seed) >> 8u) * (1.0 / 16777216.0);
}

float radianceCacheRisTarget(RadianceCache candidate) {
    // The cached sample already contains p_uniform / p_mixture. Luminance of
    // that vector contribution is therefore a valid scalar RIS target.
    float target = rgb_maxent_luminance(candidate.maxent).w;
    return (!isnan(target) && !isinf(target)) ? max(target, 0.0) : 0.0;
}

struct RadianceCacheRisReservoir {
    RadianceCache selected;
    float weightSum;
    float M;
    float selectedTarget;
};

void radianceCacheRisInit(out RadianceCacheRisReservoir r) {
    r.selected = emptyCache();
    r.weightSum = 0.0;
    r.M = 0.0;
    r.selectedTarget = 0.0;
}

void radianceCacheRisMerge(inout RadianceCacheRisReservoir r,
        RadianceCache candidate, float randomValue) {
    if (!radianceCacheValueValid(candidate)) return;

    float candidateM = min(candidate.M, max(float(RADIANCE_CACHE_MAX_HIST), 1.0));
    float target = radianceCacheRisTarget(candidate);
    float selectionWeight = target * candidate.W * candidateM;
    if (isnan(selectionWeight) || isinf(selectionWeight)) return;

    r.M += candidateM;
    // A black sample has zero selection probability but still contributes to
    // M, allowing an illuminated history reservoir to decay toward darkness.
    if (!(selectionWeight > 0.0) || !(target > 0.0)) return;

    float newWeightSum = r.weightSum + selectionWeight;
    if (isnan(newWeightSum) || isinf(newWeightSum)) return;
    if (randomValue * newWeightSum < selectionWeight) {
        r.selected = candidate;
        r.selectedTarget = target;
    }
    r.weightSum = newWeightSum;
}

RadianceCache radianceCacheRisFinalize(inout RadianceCacheRisReservoir r) {
    float maxM = max(float(RADIANCE_CACHE_MAX_HIST), 1.0);
    if (r.M > maxM) {
        float scale = maxM / r.M;
        r.weightSum *= scale;
        r.M = maxM;
    }

    float denominator = r.M * r.selectedTarget;
    if (!(r.weightSum > 0.0) || !(denominator > 0.0)) {
        // Zero-valued candidates are still samples. Preserve their M so a
        // later bright candidate is normalized by every preceding miss.
        RadianceCache black = emptyCache();
        if (r.M > 0.0) {
            black.W = 1.0;
            black.M = r.M;
        }
        return black;
    }
    float W = r.weightSum / denominator;
    if (!(W > 0.0) || isinf(W)) return emptyCache();

    RadianceCache result = r.selected;
    result.W = W;
    result.M = r.M;
    return result;
}

RadianceCache resampleTemporalRadiance(RadianceCache current,
        RadianceCache history, ivec3 worldVoxel, uint frameStamp) {
    RadianceCacheRisReservoir r;
    radianceCacheRisInit(r);

    // The first positive candidate is selected with probability one. A random
    // draw here is redundant, and a rounded value of one could lose it.
    float historyRandom = radianceCacheRisRandom(worldVoxel, frameStamp * 2u + 1u);
    radianceCacheRisMerge(r, current, 0.0);
    radianceCacheRisMerge(r, history, historyRandom);
    return radianceCacheRisFinalize(r);
}

RadianceCache smoothTemporalRadiance(RadianceCache current,
        RadianceCache previousFiltered) {
    bool currentValid = radianceCacheValueValid(current);
    bool previousValid = radianceCacheValueValid(previousFiltered);
    if (!currentValid) return previousValid ? previousFiltered : emptyCache();

    // CURRENT is a one-sample unbiased estimate of all four MaxEnt moments.
    // Canonicalize W into the moments before mixing or storing.
    current.maxent.maxentR *= current.W;
    current.maxent.maxentG *= current.W;
    current.maxent.maxentB *= current.W;
    current.W = 1.0;
    current.M = 1.0;
    if (!previousValid) return current;

    float maxHistory = max(float(RADIANCE_CACHE_FILTER_MAX_HIST), 1.0);
    float previousM = min(previousFiltered.M, max(maxHistory - 1.0, 0.0));
    float combinedM = previousM + 1.0;
    float alpha = 1.0 / combinedM;

    RadianceCache result;
    result.maxent.maxentR = mix(previousFiltered.maxent.maxentR * previousFiltered.W,
        current.maxent.maxentR, alpha);
    result.maxent.maxentG = mix(previousFiltered.maxent.maxentG * previousFiltered.W,
        current.maxent.maxentG, alpha);
    result.maxent.maxentB = mix(previousFiltered.maxent.maxentB * previousFiltered.W,
        current.maxent.maxentB, alpha);
    result.W = 1.0;
    result.M = combinedM;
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
    RadianceCache history = hasHistory
        ? loadRadianceCachePlanesResolved(address, RC_PLANE_HISTORY_0, RC_PLANE_HISTORY_1)
        : emptyCache();
    RadianceCache previousFiltered = hasHistory
        ? loadRadianceCachePlanesResolved(address, RC_PLANE_FILTERED_0, RC_PLANE_FILTERED_1)
        : emptyCache();

    RadianceCache reservoir = resampleTemporalRadiance(
        current, history, worldVoxel, frameStamp);
    // Do not feed the selected RIS sample into the MaxEnt field accumulator.
    // A temporal reservoir retains one direction for O(M) frames; averaging
    // that correlated selection makes |E[L*w]| / E[L] approach one and turns
    // a multi-directional field into an artificial sharp lobe. Accumulating
    // the raw per-frame moment estimate preserves every sampled direction and
    // is the unbiased estimator required by MaxEnt's nonlinear reconstruction.
    RadianceCache filtered = smoothTemporalRadiance(current, previousFiltered);

    storeRadianceCachePlanesResolved(address, RC_PLANE_HISTORY_0, RC_PLANE_HISTORY_1,
        reservoir);
    storeRadianceCachePlanesResolved(address, RC_PLANE_FILTERED_0, RC_PLANE_FILTERED_1,
        filtered);
}
