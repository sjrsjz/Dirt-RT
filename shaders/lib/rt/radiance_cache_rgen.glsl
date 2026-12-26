// #version 460 core — declared by ray5.rgen.
#define RADIANCE_CACHE_TRACE
#define FIRST_LOBE_DIFFUSE
#include "/lib/rt/raytrace_rgen.glsl"

const float RC_TRACE_T_MIN = RADIANCE_CACHE_SURFACE_EPSILON;
const float RC_PROBE_JITTER_SCALE = 0.95;

RadianceCache samplePreviousRadianceCache(vec3 worldPos) {
    vec3 voxelCoord = radianceCacheWorldToVoxel(worldPos, prevRaytracingCamPos);
    if (!isRadianceCacheSampleInBounds(voxelCoord)) return emptyCache();
    RadianceCacheAddress address = findRadianceCacheAddress(worldPos);
    if (!radianceCacheResolvedPoolAddressHasHistory(address, cam.frameId)) return emptyCache();
    return loadRadianceCachePlanesResolved(address, RC_FILTERED);
}

vec3 sampleProbeJitter(ivec3 voxelCoord, uint updateIndex) {
    // Low-discrepancy 3D R3 jitter inside the voxel cell with safety margin.
    vec3 shift = hash33(vec3(voxelCoord));
    vec3 xi = fract(shift + float(updateIndex) * vec3(0.8191725134, 0.6710436067, 0.5497004779));
    return (xi - 0.5) * (RC_PROBE_JITTER_SCALE * VOXEL_SIZE);
}

vec3 sampleUniformSphereR2(ivec3 voxelCoord, uint updateIndex) {
    // Cranley-Patterson rotated 2D R2 low-discrepancy sequence on the full 4*pi sphere.
    // Strictly uniform (weight = 1.0), avoiding noisy low-sample self-guiding feedback.
    vec2 shift = hash33(vec3(voxelCoord) + vec3(17.0, 31.0, 53.0)).xy;
    vec2 xi = fract(shift + float(updateIndex) * vec2(0.7548776662, 0.5698402910));
    float cosTheta = 1.0 - 2.0 * xi.x;
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    float phi = 2.0 * PI * xi.y;
    return vec3(sinTheta * cos(phi), cosTheta, sinTheta * sin(phi));
}

// This cache represents an average over the sphere, not an integral.
// One uniform draw (density u) and one light draw (density p) give the
// same factor u/(u+p) on either side of balance MIS after normalization.
const float RC_SPHERE_PDF = 1.0 / (4.0 * PI);
float probeLightWeight(float lightPdf) {
    if (!(lightPdf > 0.0) || isinf(lightPdf)) return 1.0;
    return RC_SPHERE_PDF / (RC_SPHERE_PDF + lightPdf);
}

vec3 sampleProbeSun(vec3 origin) {
    vec3 wi = skySunDirection();
    if (isDarkened || !rcSunAboveHorizon(origin.y, wi)) return vec3(0.0);
    vec3 transmission;
    if (!traceSunVisibility(origin, wi, 0, transmission)) return vec3(0.0);
    return transmission;
}

void sampleProbeTerrain(vec3 origin, inout RcMoments moments) {
    #if defined(TERRAIN_LIGHT_BVH) && RADIANCE_CACHE_PROBE_NEE
    // A zero normal disables the conservative AABB hemisphere rejection.
    // Both selection and reverse lookup must see the same full sphere.
    VltLightSample light;
    if (!vltSampleTerrainLight(origin, vec3(0.0),
            vec3(getRandom(), getRandom(), getRandom()), light) || isinf(light.pdf)) return;
    vec3 delta = light.position - origin;
    float distance = length(delta);
    if (!terrainLightInRange(distance)) return;
    vec3 wi = delta / distance;
    vec3 Li;
    if (traceTerrainLight(origin, light, wi, distance, false, Li))
        accumulateRcIncident(moments, Li * probeLightWeight(light.pdf), wi);
    #endif
}

vec3 evaluateRadianceCacheHit(SurfaceRayPayload hit, vec3 rayOrigin, vec3 rayDirection) {
    SurfaceGeometry geometry = loadSurfaceGeometry(hit);
    vec3 payloadNormal = geometry.normal;
    int blockID = geometry.blockID;
    vec3 hitPos = rayOrigin + rayDirection * hit.distance;

    // A jittered voxel probe may still land inside solid blocks. Hitting an
    // opaque back face from inside is a valid zero-radiance occlusion sample.
    if (dot(payloadNormal, rayDirection) > 0.0 && !isTransmissiveBlock(blockID)) {
        return vec3(0.0);
    }

    Material evaluated = evaluateMaterial(hit, geometry, rayOrigin,
        rayDirection, 1u);
    vec3 geometryNormal = faceforward(payloadNormal, payloadNormal, rayDirection);
    vec3 macroNormal = evaluated.macroNormal;
    material surf = materialFromEvaluated(evaluated, blockID);

    // Query the air-side voxel at the hit point for recursive multi-bounce feedback.
    vec3 recursiveSamplePos = hitPos + geometryNormal * RADIANCE_CACHE_SURFACE_EPSILON;
    RadianceCache recursiveCache = samplePreviousRadianceCache(recursiveSamplePos);
    vec3 recursiveDiffuseIncident = radianceCacheValueValid(recursiveCache)
        ? radianceCacheDiffuseIncident(recursiveCache, macroNormal, geometryNormal, hitPos.y)
        : vec3(0.0);
    vec3 diffuseAlbedo = evaluateDiffuseAlbedo(surf, rayDirection, macroNormal);

    // Reflected sunlight is indirect at the probe and belongs in the moments.
    // Only emission at this hit overlaps the light proposal from the probe.
    vec3 diffuseRadiance = recursiveDiffuseIncident * diffuseAlbedo;
    vec3 surfaceEmission = surf.light;
    #if defined(TERRAIN_LIGHT_BVH) && RADIANCE_CACHE_PROBE_NEE
    if (any(greaterThan(surfaceEmission, vec3(0.0))) && terrainLightInRange(hit.distance)
            && vltTerrainLightCount() != 0u) {
        float pdf = vltTerrainLightPdf(rayOrigin, vec3(0.0), hitPos, hit.geometry, hit.primitive);
        surfaceEmission *= probeLightWeight(pdf);
    }
    #endif

    MediumResult medium = evalMedium(
            hit.distance,
            rayDirection,
            rayOrigin.y,
            false,
            0,
            vec3(1.0),
            0.0,
            false
        );

    return medium.absorption * (surfaceEmission + diffuseRadiance) + medium.emission;
}

void main() {
    vec3 currentCameraPosition = cam.viewInverse[3].xyz;
    uint linearIndex = gl_LaunchIDEXT.x
        + gl_LaunchIDEXT.y * gl_LaunchSizeEXT.x
        + gl_LaunchIDEXT.z * gl_LaunchSizeEXT.x * gl_LaunchSizeEXT.y;
    ivec3 worldVoxel;
    RadianceCacheAddress poolAddress = radianceCacheAddressForPoolVoxel(
        linearIndex, currentCameraPosition, worldVoxel);
    if (poolAddress.token >= RC_LOCKED_TOKEN) return;
    uint frameStamp = cam.frameId;
    if (rcLoad(rcMetaAddress(poolAddress.slot, RC_META_PIN_FRAME)) !=
            rcFrameTag(frameStamp)) return;
    bool hasHistory = radianceCacheResolvedPoolAddressHasHistory(
        poolAddress, frameStamp);
    if (hasHistory && !radianceCacheShouldUpdate(worldVoxel, frameStamp)) return;

    setFrame(cam.frameId);
    vec3 seedCoord = vec3(worldVoxel)
            + float(cam.frameId) * vec3(0.61803398875, 0.41421356237, 0.73205080757);
    wseed = floatBitsToUint(hash13(seedCoord));
    wseed3 = uvec3(
            floatBitsToUint(randcore4()),
            floatBitsToUint(randcore4()),
            floatBitsToUint(randcore4())
        );

    setSkyVars(int(cam.world_type));
    #if END_SKYBOX == 1
    isDarkened = world_type_global != WORLD_OVERWORLD && world_type_global != WORLD_THE_NETHER;
    #else
    isDarkened = world_type_global != WORLD_OVERWORLD
            && world_type_global != WORLD_THE_END
            && world_type_global != WORLD_THE_NETHER;
    #endif

    // Read only the monotonic update counter from the previous record.
    uint updateCount = hasHistory
        ? rcLoad(rcPayloadAddress(poolAddress.slot, RC_FILTERED + 1u, poolAddress.localIndex) + 2u)
        : 0u;

    vec3 probeCenter = (vec3(worldVoxel) + 0.5) * VOXEL_SIZE;
    vec3 probePosition = probeCenter + sampleProbeJitter(worldVoxel, updateCount);
    vec3 rayDirection = sampleUniformSphereR2(worldVoxel, updateCount);
    rtCurrentConeWidth = VOXEL_SIZE;
    rtCurrentConeSpread = 0.0;

    SurfaceRayPayload hit = traceSurfaceRay(probePosition, rayDirection,
        RC_TRACE_T_MIN, rtTraceDistance(), false);

    vec3 radiance = hit.distance < -0.5
        ? sampleSkyNoSun(probePosition.y, rayDirection, -skySunDirection())
        : evaluateRadianceCacheHit(hit, probePosition, rayDirection);

    RadianceCache result = emptyCache();
    result.sunTransmittance = sampleProbeSun(probePosition);
    sampleProbeTerrain(probePosition, result.moments);
    // Build the sphere moments after both visibility traces to reduce live state.
    accumulateRcIncident(result.moments, radiance, rayDirection);
    result.nEff = 1.0;
    result.updateCount = updateCount + 1u;
    storeRadianceCachePlanesResolved(
        poolAddress, RC_CURRENT, result);
}
