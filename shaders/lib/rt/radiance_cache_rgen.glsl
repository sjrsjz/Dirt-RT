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
    return loadRadianceCachePlanesResolved(address, RC_PLANE_FILTERED_0, RC_PLANE_FILTERED_1);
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
        ? radianceCacheDiffuseIncident(recursiveCache, macroNormal) : vec3(0.0);
    vec3 diffuseAlbedo = evaluateDiffuseAlbedo(surf, rayDirection, macroNormal);

    vec3 traceLightDir = -skySunDirection();
    vec3 directIncident = vec3(0.0);
    if (dot(geometryNormal, traceLightDir) < 0.0 && !isDarkened) {
        directIncident = evalDirectDiffuseIncident(
                hitPos,
                geometryNormal,
                macroNormal,
                rayDirection,
                traceLightDir,
                false
            );
    }

    vec3 surfaceEmission = surf.light;
    // When explicit L2 sampling is off, retain hit emission for both the
    // recursive probe feedback and the terminating path in ray1/ray2.
    #if defined(TERRAIN_LIGHT_BVH) && RADIANCE_CACHE_TERRAIN_NEE
    bool terrainBvhActive = vltTerrainLightCount() != 0u;
    if (terrainBvhActive) {
        // Mirror the sun-separation invariant: LightBVH emitters are evaluated
        // explicitly via NEE at every cache hit and cache-terminating vertex,
        // so exclude their direct self-emission here to prevent multi-bounce double counting.
        if (any(greaterThan(surfaceEmission, vec3(0.0)))
                && vltIsTerrainLightQuad(hit.geometry, hit.primitive)) {
            surfaceEmission = vec3(0.0);
        }

        vec3 wi, Li;
        float lightPdf;
        if (sampleDirectTerrainLight(hitPos + geometryNormal * 0.001,
                geometryNormal, macroNormal, false, wi, Li, lightPdf)) {
            float NoL = max(dot(macroNormal, wi), 0.0);
            vec3 terrainIncident = Li * (NoL / max(PI * lightPdf, 1e-20));
            if (!any(isnan(terrainIncident)) && !any(isinf(terrainIncident))) {
                directIncident += min(terrainIncident, vec3(32000.0));
            }
        }
    }
    #endif

    // Both terms are E/pi; apply the diffuse albedo exactly once.
    vec3 diffuseRadiance = (recursiveDiffuseIncident + directIncident) * diffuseAlbedo;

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

    // Read monotonic per-voxel update counter directly from RC_PLANE_FILTERED_1.z.
    uint updateCount = hasHistory
        ? rcLoad(rcPayloadAddress(poolAddress.slot, RC_PLANE_FILTERED_1, poolAddress.localIndex) + 2u)
        : 0u;

    vec3 probeCenter = (vec3(worldVoxel) + 0.5) * VOXEL_SIZE;
    vec3 probePosition = probeCenter + sampleProbeJitter(worldVoxel, updateCount);
    vec3 rayDirection = sampleUniformSphereR2(worldVoxel, updateCount);
    rtCurrentConeWidth = VOXEL_SIZE;
    rtCurrentConeSpread = 0.0;

    SurfaceRayPayload hit = traceSurfaceRay(probePosition, rayDirection,
        RC_TRACE_T_MIN, RT_MAX_TRACE_DISTANCE, false);

    vec3 radiance = hit.distance < -0.5
        ? sampleSkyNoSun(probePosition.y, rayDirection, -skySunDirection())
        : evaluateRadianceCacheHit(hit, probePosition, rayDirection);

    if (any(isnan(radiance)) || any(isinf(radiance))) radiance = vec3(0.0);
    radiance = clamp(radiance, vec3(0.0), vec3(32000.0));

    RadianceCache result;
    result.maxent = radiance_to_rgb_maxent(radiance, rayDirection);
    result.nEff = 1.0;
    result.updateCount = updateCount + 1u;
    storeRadianceCachePlanesResolved(
        poolAddress, RC_PLANE_CURRENT_0, RC_PLANE_CURRENT_1, result);
}
