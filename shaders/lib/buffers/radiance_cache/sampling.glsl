#ifndef RADIANCE_CACHE_SAMPLING_GLSL
#define RADIANCE_CACHE_SAMPLING_GLSL

// Validated pool access and filtered cache sampling. Allocation must have finished before use.
// Included through radiance_cache.glsl; declaration order is intentional.

RadianceCacheAddress findRadianceCacheAddress(vec3 worldPos) {
    if (!rcFiniteWorldPosition(worldPos)) return invalidRadianceCacheAddress();
    ivec3 voxel = radianceCacheWorldVoxel(worldPos);
    ivec3 brick = radianceCacheWorldBrick(voxel);
    uint token = findRadianceCacheMapping(brick);
    if (token == RC_INVALID_TOKEN) return invalidRadianceCacheAddress();
    RadianceCacheAddress a;
    a.token = token; a.slot = token & RC_SLOT_MASK;
    a.localIndex = radianceCacheLocalIndex(voxel, brick);
    return a;
}
bool radianceCacheAddressStructurallyValid(RadianceCacheAddress a) {
    return a.token < RC_LOCKED_TOKEN
        && a.slot < uint(RADIANCE_CACHE_POOL_CAPACITY)
        && a.localIndex < RC_VOXELS_PER_BRICK;
}
bool validateRadianceCacheAddress(RadianceCacheAddress a) {
    return radianceCacheAddressStructurallyValid(a)
        && rcLoad(rcMetaAddress(a.slot, RC_META_TOKEN)) == a.token;
}
bool radianceCacheAddressHasHistory(RadianceCacheAddress a, uint frameStamp) {
    return validateRadianceCacheAddress(a)
        && rcLoad(rcMetaAddress(a.slot, RC_META_BIRTH_FRAME)) != rcFrameTag(frameStamp);
}
bool radianceCacheResolvedPoolAddressHasHistory(
        RadianceCacheAddress a, uint frameStamp) {
    // For addresses just resolved after the allocator barrier (e.g.
    // findRadianceCacheAddress or radianceCacheAddressForPoolVoxel), repeating
    // the RC_META_TOKEN load is wasteful. Structural bounds stay explicit.
    return radianceCacheAddressStructurallyValid(a)
        && rcLoad(rcMetaAddress(a.slot, RC_META_BIRTH_FRAME)) != rcFrameTag(frameStamp);
}
RadianceCache loadRadianceCachePlanesResolved(RadianceCacheAddress a, uint plane) {
    if (!radianceCacheAddressStructurallyValid(a)) return emptyCache();
    uint base = rcPayloadAddress(a.slot, plane, a.localIndex);
    return unpackRadianceCache(rcLoadVec4(base), rcLoadVec4(base + RC_PLANE_WORDS),
        rcLoadVec4(base + 2u * RC_PLANE_WORDS), rcLoadVec4(base + 3u * RC_PLANE_WORDS));
}
void storeRadianceCachePlanesResolved(RadianceCacheAddress a, uint plane, RadianceCache rc) {
    if (!radianceCacheAddressStructurallyValid(a)) return;
    PackedRadianceCache p = packRadianceCache(rc);
    uint base = rcPayloadAddress(a.slot, plane, a.localIndex);
    rcStoreVec4(base, p.word0);
    rcStoreVec4(base + RC_PLANE_WORDS, p.word1);
    rcStoreVec4(base + 2u * RC_PLANE_WORDS, p.word2);
    rcStoreVec4(base + 3u * RC_PLANE_WORDS, p.word3);
}
RadianceCache loadRadianceCachePlanes(RadianceCacheAddress a, uint plane) {
    if (!radianceCacheStorageAvailable() || !validateRadianceCacheAddress(a)) return emptyCache();
    return loadRadianceCachePlanesResolved(a, plane);
}
RadianceCacheAddress radianceCacheAddressForVoxel(uvec3 voxelCoord, vec3 cameraPosition) {
    if (any(greaterThanEqual(voxelCoord, uvec3(RADIANCE_CACHE_W, RADIANCE_CACHE_H, RADIANCE_CACHE_D))))
        return invalidRadianceCacheAddress();
    return findRadianceCacheAddress(radianceCacheVoxelWorldPos(voxelCoord, cameraPosition));
}
RadianceCacheAddress radianceCacheAddressForPoolVoxel(
    uint linearIndex, vec3 cameraPosition, out ivec3 worldVoxel) {
    worldVoxel = ivec3(0);
    if (linearIndex >= uint(RADIANCE_CACHE_POOL_CAPACITY) * RC_VOXELS_PER_BRICK
            || !radianceCacheReady()) return invalidRadianceCacheAddress();
    uint slot = linearIndex >> 6u;
    uint localIndex = linearIndex & 63u;
    uint token = rcLoad(rcMetaAddress(slot, RC_META_TOKEN));
    if (token >= RC_LOCKED_TOKEN || (token & RC_SLOT_MASK) != slot)
        return invalidRadianceCacheAddress();
    ivec3 worldBrick = ivec3(
        rcLoad(rcMetaAddress(slot, RC_META_KEY_X)),
        rcLoad(rcMetaAddress(slot, RC_META_KEY_Y)),
        rcLoad(rcMetaAddress(slot, RC_META_KEY_Z)));
    ivec3 relative = worldBrick - radianceCacheClipMinBrick(cameraPosition);
    if (any(lessThan(relative, ivec3(0))) || any(greaterThanEqual(relative,
            ivec3(RADIANCE_CACHE_BRICKS_X, RADIANCE_CACHE_BRICKS_Y,
                RADIANCE_CACHE_BRICKS_Z)))) return invalidRadianceCacheAddress();
    ivec3 local = ivec3(
        int(localIndex & 3u),
        int((localIndex >> 2u) & 3u),
        int((localIndex >> 4u) & 3u));
    worldVoxel = worldBrick * RADIANCE_CACHE_BRICK_SIZE + local;
    RadianceCacheAddress a;
    a.token = token; a.slot = slot; a.localIndex = localIndex;
    return a;
}
RadianceCache loadRadianceCacheHist(uvec3 voxelCoord, vec3 cameraPosition) {
    return loadRadianceCachePlanes(radianceCacheAddressForVoxel(voxelCoord, cameraPosition),
        RC_FILTERED);
}
RadianceCache sampleRadianceCacheHist(vec3 voxelCoord, vec3 cameraPosition) {
    ivec3 nearest = ivec3(floor(voxelCoord + 0.5));
    if (!isRadianceCacheCoordInBounds(nearest)) return emptyCache();
    return loadRadianceCacheHist(uvec3(nearest), cameraPosition);
}

#endif // RADIANCE_CACHE_SAMPLING_GLSL
