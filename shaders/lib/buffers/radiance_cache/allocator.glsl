#ifndef RADIANCE_CACHE_ALLOCATOR_GLSL
#define RADIANCE_CACHE_ALLOCATOR_GLSL

// Single-writer allocation, nearest-first admission, backward-shift deletion and CLOCK eviction.
// Included through radiance_cache.glsl; declaration order is intentional.

#if (RADIANCE_CACHE_BRICK_COUNT % 128) != 0 || RADIANCE_CACHE_BRICK_COUNT >= (1 << 20)
#error The request bitmap needs complete 128-bit groups and a 20-bit index with room for a sentinel.
#endif

uint rcNextGeneration(uint oldToken) {
    uint generation = oldToken < RC_LOCKED_TOKEN ? (oldToken >> 12u) : 0u;
    generation = (generation + 1u) & RC_GENERATION_MASK;
    return max(generation, 1u);
}
void rcEraseRadianceCacheMapping(uint erasedIndex, uint erasedToken) {
    if (erasedIndex >= uint(RADIANCE_CACHE_MAPPING_TABLE_SIZE)
            || rcLoad(rcMapAddress(erasedIndex, 3u)) != erasedToken) return;

    // Backward-shift deletion preserves the early-empty lookup invariant and
    // prevents camera motion from filling the table with tombstones. The loop
    // is bounded; an exceptionally long cluster falls back to one tombstone
    // rather than risking an unbounded allocator pass.
    uint mask = uint(RADIANCE_CACHE_MAPPING_TABLE_SIZE - 1);
    uint hole = erasedIndex;
    for (uint step = 1u; step <= uint(RADIANCE_CACHE_MAX_HASH_PROBES); ++step) {
        uint scan = (erasedIndex + step) & mask;
        uint token = rcLoad(rcMapAddress(scan, 3u));
        if (token == RC_INVALID_TOKEN) {
            rcStore(rcMapAddress(hole, 3u), RC_INVALID_TOKEN);
            return;
        }
        if (token >= RC_LOCKED_TOKEN) {
            rcStore(rcMapAddress(hole, 3u), RC_TOMBSTONE_TOKEN);
            return;
        }

        ivec3 key = ivec3(
            rcLoad(rcMapAddress(scan, 0u)),
            rcLoad(rcMapAddress(scan, 1u)),
            rcLoad(rcMapAddress(scan, 2u)));
        uint home = radianceCacheHash(key) & mask;
        uint scanDistance = (scan - home) & mask;
        uint holeDistance = (hole - home) & mask;
        if (holeDistance < scanDistance) {
            rcStore(rcMapAddress(hole, 0u), uint(key.x));
            rcStore(rcMapAddress(hole, 1u), uint(key.y));
            rcStore(rcMapAddress(hole, 2u), uint(key.z));
            rcStore(rcMapAddress(hole, 3u), token);
            uint movedSlot = token & RC_SLOT_MASK;
            if (movedSlot < uint(RADIANCE_CACHE_POOL_CAPACITY)
                    && rcLoad(rcMetaAddress(movedSlot, RC_META_TOKEN)) == token)
                rcStore(rcMetaAddress(movedSlot, RC_META_MAP_INDEX), hole);
            hole = scan;
        }
    }
    rcStore(rcMapAddress(hole, 3u), RC_TOMBSTONE_TOKEN);
}
void rcPinPoolSlot(uint slot, uint frameStamp) {
    rcStore(rcMetaAddress(slot, RC_META_PIN_FRAME), frameStamp);
}
void initializeRadianceCacheAllocator() {
    rcStore(RC_HEADER_NEXT_UNUSED_ADDR, 0u);
    rcStore(RC_HEADER_EVICTION_CURSOR_ADDR, 0u);
    rcStore(RC_HEADER_RESERVED_ADDR, 0u);
    rcStore(RC_HEADER_FAILED_ALLOCATIONS_ADDR, 0u);
    for (uint i = 0u; i < uint(RADIANCE_CACHE_MAPPING_TABLE_SIZE); ++i)
        rcStore(rcMapAddress(i, 3u), RC_INVALID_TOKEN);
    for (uint i = 0u; i < uint(RADIANCE_CACHE_POOL_CAPACITY); ++i) {
        rcStore(rcMetaAddress(i, RC_META_TOKEN), RC_INVALID_TOKEN);
        rcStore(rcMetaAddress(i, RC_META_REQUEST_SCRATCH), RC_INVALID_SLOT);
        rcStore(rcMetaAddress(i, RC_META_LRU_NEXT), RC_INVALID_SLOT);
        rcStore(rcMetaAddress(i, RC_META_BIRTH_FRAME), 0u);
        rcStore(rcMetaAddress(i, RC_META_PIN_FRAME), 0u);
    }
    rcStore(RC_HEADER_MAGIC_ADDR, RC_MAGIC);
}
bool allocateRadianceCacheBrick(ivec3 worldBrick, uint frameStamp) {
    uint mask = uint(RADIANCE_CACHE_MAPPING_TABLE_SIZE - 1);
    uint first = radianceCacheHash(worldBrick) & mask;
    uint insertionIndex = RC_INVALID_TOKEN;
    for (uint probe = 0u; probe < uint(RADIANCE_CACHE_MAX_HASH_PROBES); ++probe) {
        uint mapIndex = (first + probe) & mask;
        uint token = rcLoad(rcMapAddress(mapIndex, 3u));
        if (token == RC_TOMBSTONE_TOKEN && insertionIndex == RC_INVALID_TOKEN) insertionIndex = mapIndex;
        if (token == RC_INVALID_TOKEN) {
            if (insertionIndex == RC_INVALID_TOKEN) insertionIndex = mapIndex;
            break;
        }
    }
    if (insertionIndex == RC_INVALID_TOKEN) {
        rcStore(RC_HEADER_FAILED_ALLOCATIONS_ADDR, rcLoad(RC_HEADER_FAILED_ALLOCATIONS_ADDR) + 1u);
        return false;
    }
    uint slot;
    uint oldToken;
    uint nextUnused = rcLoad(RC_HEADER_NEXT_UNUSED_ADDR);
    if (nextUnused < uint(RADIANCE_CACHE_POOL_CAPACITY)) {
        slot = nextUnused;
        rcStore(RC_HEADER_NEXT_UNUSED_ADDR, nextUnused + 1u);
        oldToken = rcLoad(rcMetaAddress(slot, RC_META_TOKEN));
    } else {
        // Nearest-first admission has already pinned every page selected for
        // this frame. A CLOCK scan therefore only needs to find an unpinned
        // page; maintaining an exact linked LRU would add several serialized,
        // random SSBO writes for every resident request.
        slot = RC_INVALID_SLOT;
        uint capacityMask = uint(RADIANCE_CACHE_POOL_CAPACITY - 1);
        uint cursor = rcLoad(RC_HEADER_EVICTION_CURSOR_ADDR) & capacityMask;
        for (uint scan = 0u; scan < uint(RADIANCE_CACHE_POOL_CAPACITY); ++scan) {
            uint candidate = (cursor + scan) & capacityMask;
            if (rcLoad(rcMetaAddress(candidate, RC_META_PIN_FRAME)) != frameStamp) {
                slot = candidate;
                rcStore(RC_HEADER_EVICTION_CURSOR_ADDR,
                    (candidate + 1u) & capacityMask);
                break;
            }
        }
        if (slot >= uint(RADIANCE_CACHE_POOL_CAPACITY)) {
            rcStore(RC_HEADER_FAILED_ALLOCATIONS_ADDR,
                rcLoad(RC_HEADER_FAILED_ALLOCATIONS_ADDR) + 1u);
            return false;
        }
        oldToken = rcLoad(rcMetaAddress(slot, RC_META_TOKEN));
        uint oldMapIndex = rcLoad(rcMetaAddress(slot, RC_META_MAP_INDEX));
        if (oldToken < RC_LOCKED_TOKEN)
            rcEraseRadianceCacheMapping(oldMapIndex, oldToken);
    }
    uint newToken = (rcNextGeneration(oldToken) << 12u) | slot;
    rcStore(rcMetaAddress(slot, RC_META_KEY_X), uint(worldBrick.x));
    rcStore(rcMetaAddress(slot, RC_META_KEY_Y), uint(worldBrick.y));
    rcStore(rcMetaAddress(slot, RC_META_KEY_Z), uint(worldBrick.z));
    rcStore(rcMetaAddress(slot, RC_META_MAP_INDEX), insertionIndex);
    rcStore(rcMetaAddress(slot, RC_META_TOKEN), newToken);
    // ray5 overwrites every current voxel. Temporal treats both RIS and
    // filtered history as empty on this birth frame, so recycling never needs
    // a full payload clear.
    rcStore(rcMetaAddress(slot, RC_META_BIRTH_FRAME), frameStamp);
    rcStore(rcMetaAddress(slot, RC_META_PIN_FRAME), frameStamp);
    rcStore(rcMapAddress(insertionIndex, 0u), uint(worldBrick.x));
    rcStore(rcMapAddress(insertionIndex, 1u), uint(worldBrick.y));
    rcStore(rcMapAddress(insertionIndex, 2u), uint(worldBrick.z));
    rcStore(rcMapAddress(insertionIndex, 3u), newToken);
    return true;
}
ivec3 rcRequestWorldBrick(uint requestIndex, ivec3 minBrick) {
    uint x = requestIndex % uint(RADIANCE_CACHE_BRICKS_X);
    uint yz = requestIndex / uint(RADIANCE_CACHE_BRICKS_X);
    uint y = yz % uint(RADIANCE_CACHE_BRICKS_Y);
    uint z = yz / uint(RADIANCE_CACHE_BRICKS_Y);
    return minBrick + ivec3(x, y, z);
}
uint rcDistanceBucket(ivec3 worldBrick, vec3 cameraPosition) {
    vec3 brickCenter = (vec3(worldBrick) * float(RADIANCE_CACHE_BRICK_SIZE)
        + vec3(0.5 * float(RADIANCE_CACHE_BRICK_SIZE))) * VOXEL_SIZE;
    vec3 delta = abs(brickCenter - cameraPosition);
    float distanceInBricks = max(max(delta.x, delta.y), delta.z)
        / RADIANCE_CACHE_BRICK_WORLD_SIZE;
    float clampedBucket = min(floor(distanceInBricks),
        float(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT - 1));
    return uint(max(clampedBucket, 0.0));
}

uint rcResidentBucket(uint bucket) {
    return bucket - min(bucket, uint(RADIANCE_CACHE_RESIDENT_HYSTERESIS_BUCKETS));
}

uint rcClipRequestIndex(ivec3 worldBrick, ivec3 minBrick) {
    ivec3 relative = worldBrick - minBrick;
    if (any(lessThan(relative, ivec3(0)))
            || any(greaterThanEqual(relative, ivec3(
                RADIANCE_CACHE_BRICKS_X, RADIANCE_CACHE_BRICKS_Y,
                RADIANCE_CACHE_BRICKS_Z))))
        return RC_INVALID_SLOT;
    return uint(relative.x + relative.y * RADIANCE_CACHE_BRICKS_X
        + relative.z * RADIANCE_CACHE_BRICKS_X * RADIANCE_CACHE_BRICKS_Y);
}

void rcCheckResidentSlot(uint slot, ivec3 worldBrick, uint token,
        ivec3 minBrick, uint currentFrame, inout uint residentHitCount) {
    if (token >= RC_LOCKED_TOKEN) return;
    uint requestIndex = rcClipRequestIndex(worldBrick, minBrick);
    if (requestIndex == RC_INVALID_SLOT) return;
    uint wordAddr = RC_REQUEST_OFFSET + (requestIndex >> 5u);
    uint bitMask = 1u << (requestIndex & 31u);
    uint word = rcLoad(wordAddr);
    if ((word & bitMask) == 0u) return;
    rcStore(wordAddr, word & ~bitMask);
    rcPinPoolSlot(slot, currentFrame);
    ++residentHitCount;
}

void rcRecordMissingWord(uint wordIndex, uint bits, ivec3 minBrick,
        vec3 cameraPosition, inout uint firstMissWord, inout uint endMissWord,
        inout uint missingCount) {
    if (bits == 0u) return;
    if (missingCount == 0u) {
        for (uint b = 0u; b < uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT); b += 4u)
            rcStoreVec4(RC_MISSING_BUCKET_OFFSET + b, uvec4(0u));
    }
    firstMissWord = min(firstMissWord, wordIndex);
    endMissWord = wordIndex + 1u;
    while (bits != 0u) {
        uint bit = uint(findLSB(bits));
        bits &= bits - 1u;
        ivec3 worldBrick = rcRequestWorldBrick((wordIndex << 5u) + bit, minBrick);
        uint bucket = rcDistanceBucket(worldBrick, cameraPosition);
        uint missingAddress = RC_MISSING_BUCKET_OFFSET + bucket;
        rcStore(missingAddress, rcLoad(missingAddress) + 1u);
        ++missingCount;
    }
}

// Called by the one-invocation ray4 allocator pass.
// Scans resident pool metadata linearly against the 16 KB L1-resident request
// bitmap so resident bricks never probe the 256 KB hash table. Only genuinely
// missing bricks remain set for distance budgeting and allocation.
void processRadianceCacheAllocationRequests(vec3 cameraPosition, uint frameStamp) {
    if (!radianceCacheStorageAvailable()) return;
    if (!rcFiniteWorldPosition(cameraPosition)) {
        for (uint i = 0u; i < RC_REQUEST_WORDS; i += 4u)
            rcStoreVec4(RC_REQUEST_OFFSET + i, uvec4(0u));
        return;
    }
    if (rcLoad(RC_HEADER_MAGIC_ADDR) != RC_MAGIC) initializeRadianceCacheAllocator();
    uint currentFrame = rcFrameTag(frameStamp);
    ivec3 minBrick = radianceCacheClipMinBrick(cameraPosition);
    uint nextUnused = min(rcLoad(RC_HEADER_NEXT_UNUSED_ADDR),
        uint(RADIANCE_CACHE_POOL_CAPACITY));

    // Pass 1: Linearly stream resident pool metadata (4-way unrolled for MLP)
    // and clear matched bits in the 16 KB request bitmap while pinning hits.
    uint residentHitCount = 0u;
    uint slot = 0u;
    for (; slot + 3u < nextUnused; slot += 4u) {
        uint b0 = rcMetaAddress(slot, 0u);
        uint b1 = rcMetaAddress(slot + 1u, 0u);
        uint b2 = rcMetaAddress(slot + 2u, 0u);
        uint b3 = rcMetaAddress(slot + 3u, 0u);
        uvec4 k0 = rcLoadVec4(b0);
        uvec4 k1 = rcLoadVec4(b1);
        uvec4 k2 = rcLoadVec4(b2);
        uvec4 k3 = rcLoadVec4(b3);
        uint t0 = rcLoad(b0 + RC_META_TOKEN);
        uint t1 = rcLoad(b1 + RC_META_TOKEN);
        uint t2 = rcLoad(b2 + RC_META_TOKEN);
        uint t3 = rcLoad(b3 + RC_META_TOKEN);
        rcCheckResidentSlot(slot, ivec3(k0.xyz), t0, minBrick, currentFrame, residentHitCount);
        rcCheckResidentSlot(slot + 1u, ivec3(k1.xyz), t1, minBrick, currentFrame, residentHitCount);
        rcCheckResidentSlot(slot + 2u, ivec3(k2.xyz), t2, minBrick, currentFrame, residentHitCount);
        rcCheckResidentSlot(slot + 3u, ivec3(k3.xyz), t3, minBrick, currentFrame, residentHitCount);
    }
    for (; slot < nextUnused; ++slot) {
        uint base = rcMetaAddress(slot, 0u);
        uvec4 k = rcLoadVec4(base);
        uint t = rcLoad(base + RC_META_TOKEN);
        rcCheckResidentSlot(slot, ivec3(k.xyz), t, minBrick, currentFrame, residentHitCount);
    }

    // Pass 2: Any remaining set bit in RC_REQUEST_OFFSET is a missing brick.
    uint firstMissWord = RC_REQUEST_WORDS;
    uint endMissWord = 0u;
    uint missingCount = 0u;
    for (uint i = 0u; i < RC_REQUEST_WORDS; i += 4u) {
        uvec4 w4 = rcLoadVec4(RC_REQUEST_OFFSET + i);
        if ((w4.x | w4.y | w4.z | w4.w) == 0u) continue;
        rcRecordMissingWord(i, w4.x, minBrick, cameraPosition, firstMissWord, endMissWord, missingCount);
        rcRecordMissingWord(i + 1u, w4.y, minBrick, cameraPosition, firstMissWord, endMissWord, missingCount);
        rcRecordMissingWord(i + 2u, w4.z, minBrick, cameraPosition, firstMissWord, endMissWord, missingCount);
        rcRecordMissingWord(i + 3u, w4.w, minBrick, cameraPosition, firstMissWord, endMissWord, missingCount);
    }
    if (missingCount == 0u) return;

    // Pass 3: Oversubscribed frames compute nearest-first cutoff with resident
    // hysteresis and unpin far residents so admitted misses always have victims.
    if (residentHitCount + missingCount > uint(RADIANCE_CACHE_POOL_CAPACITY)) {
        for (uint b = 0u; b < uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT); b += 4u)
            rcStoreVec4(RC_DISTANCE_BUCKET_OFFSET + b,
                rcLoadVec4(RC_MISSING_BUCKET_OFFSET + b));
        for (uint s = 0u; s < nextUnused; ++s) {
            uint base = rcMetaAddress(s, 0u);
            if (rcLoad(base + RC_META_PIN_FRAME) != currentFrame) continue;
            ivec3 worldBrick = ivec3(rcLoadVec4(base).xyz);
            uint resBucket = rcResidentBucket(rcDistanceBucket(worldBrick, cameraPosition));
            rcStore(base + RC_META_REQUEST_SCRATCH, resBucket);
            uint distAddr = RC_DISTANCE_BUCKET_OFFSET + resBucket;
            rcStore(distAddr, rcLoad(distAddr) + 1u);
        }

        uint remaining = uint(RADIANCE_CACHE_POOL_CAPACITY);
        uint cutoff = uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT);
        for (uint b = 0u; b < uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT); ++b) {
            uint total = rcLoad(RC_DISTANCE_BUCKET_OFFSET + b);
            if (b < cutoff) {
                if (total >= remaining) cutoff = b;
                else remaining -= total;
            }
        }

        if (cutoff < uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT)) {
            uint missAtCutoff = rcLoad(RC_MISSING_BUCKET_OFFSET + cutoff);
            uint resAtCutoff = rcLoad(RC_DISTANCE_BUCKET_OFFSET + cutoff) - missAtCutoff;
            uint keepResAtCutoff = min(resAtCutoff, remaining);
            uint keepMissAtCutoff = remaining - keepResAtCutoff;
            for (uint s = 0u; s < nextUnused; ++s) {
                uint base = rcMetaAddress(s, 0u);
                if (rcLoad(base + RC_META_PIN_FRAME) != currentFrame) continue;
                uint resBucket = rcLoad(base + RC_META_REQUEST_SCRATCH);
                if (resBucket > cutoff) {
                    rcStore(base + RC_META_PIN_FRAME, 0u);
                } else if (resBucket == cutoff) {
                    if (keepResAtCutoff > 0u) --keepResAtCutoff;
                    else rcStore(base + RC_META_PIN_FRAME, 0u);
                }
            }
            rcStore(RC_MISSING_BUCKET_OFFSET + cutoff, min(missAtCutoff, keepMissAtCutoff));
            for (uint b = cutoff + 1u; b < uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT); ++b)
                rcStore(RC_MISSING_BUCKET_OFFSET + b, 0u);
        }
    }

    // Pass 4: Rate-limit physical allocations nearest-first and clear bitmap.
    uint allocationBudget = uint(RADIANCE_CACHE_MAX_ALLOCATIONS_PER_FRAME);
    uint totalAllowed = 0u;
    for (uint bucket = 0u; bucket < uint(RADIANCE_CACHE_DISTANCE_BUCKET_COUNT); ++bucket) {
        uint bucketAddress = RC_MISSING_BUCKET_OFFSET + bucket;
        uint allowed = min(rcLoad(bucketAddress), allocationBudget);
        rcStore(bucketAddress, allowed);
        allocationBudget -= allowed;
        totalAllowed += allowed;
    }

    for (uint wordIndex = firstMissWord; wordIndex < endMissWord; ++wordIndex) {
        uint bits = rcLoad(RC_REQUEST_OFFSET + wordIndex);
        if (bits == 0u) continue;
        rcStore(RC_REQUEST_OFFSET + wordIndex, 0u);
        if (totalAllowed == 0u) continue;
        while (bits != 0u) {
            uint bit = uint(findLSB(bits));
            bits &= bits - 1u;
            uint requestIndex = (wordIndex << 5u) + bit;
            ivec3 worldBrick = rcRequestWorldBrick(requestIndex, minBrick);
            uint bucket = rcDistanceBucket(worldBrick, cameraPosition);
            uint bucketAddress = RC_MISSING_BUCKET_OFFSET + bucket;
            uint allowed = rcLoad(bucketAddress);
            if (allowed != 0u && allocateRadianceCacheBrick(worldBrick, currentFrame)) {
                rcStore(bucketAddress, allowed - 1u);
                if (--totalAllowed == 0u) break;
            }
        }
    }
}

#endif // RADIANCE_CACHE_ALLOCATOR_GLSL
