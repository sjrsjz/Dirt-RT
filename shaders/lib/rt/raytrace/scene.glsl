#ifndef DIRT_RT_RAYTRACE_SCENE_GLSL
#define DIRT_RT_RAYTRACE_SCENE_GLSL

#if RT_ENTITY_PBR
#include "/lib/rt/vulkanite/entity_pbr.glsl"
#endif

// Ray traversal, material decoding and primary-space helpers.

SurfaceRayPayload traceSurfaceRay(vec3 origin, vec3 direction,
        float tMin, float tMax, bool skipTransmissive) {
    surfaceRay.barycentrics = packSurfaceTraceCone(rtCurrentConeWidth,
        rtCurrentConeSpread, skipTransmissive);
    uint flags = skipTransmissive ? gl_RayFlagsNoOpaqueEXT : gl_RayFlagsNoneEXT;
    traceRayEXT(acc, flags, 0xFF, 0, 0, 0, origin, tMin, direction, tMax, 6);
    if (surfaceRay.distance >= 0.0)
        rtCurrentConeWidth = fma(surfaceRay.distance, rtCurrentConeSpread, rtCurrentConeWidth);
    return surfaceRay;
}

SurfaceRayPayload traceSurfaceRay(vec3 origin, vec3 direction) {
    return traceSurfaceRay(origin, direction, 0.0, rtTraceDistance(), false);
}

vec4 getPrimarySurfaceMotion(SurfaceRayPayload hit) {
    if ((hit.geometry & ENTITY_INSTANCE_FLAG) == 0u) {
        // w=2 distinguishes static scene geometry from a tracked entity in
        // motion debug views. Temporal passes only test w >= 0.5.
        return vec4(0.0, 0.0, 0.0, 2.0);
    }

    vec2 bary = hit.barycentrics;
    float w0 = 1.0 - bary.x - bary.y;
    uint baseVertex = (hit.primitive >> 1u) * 4u;
    uint secondVertex = 1u + (hit.primitive & 1u);
    uint thirdVertex = secondVertex + 1u;
    vec4 m0 = vec4(entityMotionBuffer.vertices[baseVertex].deltaAndValid);
    vec4 m1 = vec4(entityMotionBuffer.vertices[baseVertex + secondVertex].deltaAndValid);
    vec4 m2 = vec4(entityMotionBuffer.vertices[baseVertex + thirdVertex].deltaAndValid);
    vec3 motion = m0.xyz * w0 + m1.xyz * bary.x + m2.xyz * bary.y;
    float valid = min(m0.w, min(m1.w, m2.w));
    return vec4(motion, valid);
}

struct material {
    vec3 Cs;
    vec3 Cd;
    vec2 S;
    vec4 R;
    vec3 light;
};

material newMaterial(vec3 Cs, vec3 Cd, vec2 S, vec4 R, vec3 light) {
    material a;
    a.Cs = Cs;
    a.Cd = Cd;
    a.S = S;
    a.R = R;
    a.light = light;
    return a;
}

struct SurfaceGeometry {
    vec2 uv;
    vec4 atlas;
    mat2 deltaUV;
    vec3 normal;
    vec3 tangent;
    vec3 tint;
    float skylight;
    float bitangentSign;
    int blockID;
    int entityTexture;
};

SurfaceGeometry loadSurfaceGeometry(SurfaceRayPayload hit) {
    #ifdef DIRT_RT_DH
    if ((hit.geometry & VLT_DH_FLAG) != 0u) {
        VltDhHit dh = vltDhLoad(hit.geometry, hit.primitive, hit.barycentrics);
        SurfaceGeometry surface;
        surface.normal = dh.normal;
        vec3 axis = abs(dh.normal.y) < 0.99 ? vec3(0,1,0) : vec3(1,0,0);
        surface.tangent = normalize(cross(axis, dh.normal));
        surface.bitangentSign = 1.0;
        surface.tint = dh.color.rgb;
        surface.skylight = dh.light.x;
        surface.blockID = dh.materialId == VLT_DH_WATER ? BLOCK_WATER : 0;
        surface.entityTexture = -1;
        // Preserve DH's independent material/tile identity for temporal material hashing.
        surface.atlas = vec4(-1.0, float(dh.materialId), float(dh.tile & 255u), float(dh.tile >> 8u));
        surface.uv = vec2(0);
        surface.deltaUV = mat2(0);
        return surface;
    }
    #endif
    uint slot = rtGeometrySlot(hit.geometry);
    uint quadIndex = hit.primitive >> 1u;
    uint firstCorner = 1u + (hit.primitive & 1u);
    uint blockTag = RT_QUAD_VERTEX(slot, quadIndex, 0u).blockAndMidBlock.x;
    vec3 weights = rtHitWeights(hit.barycentrics);
    mat3x2 uv = rtTriangleUVs(slot, quadIndex, firstCorner);
    vec3 color0 = unpackUnorm4x8(RT_QUAD_VERTEX(slot, quadIndex, 0u).colorAndUV.x).rgb;
    vec3 color1 = unpackUnorm4x8(RT_QUAD_VERTEX(slot, quadIndex, firstCorner).colorAndUV.x).rgb;
    vec3 color2 = unpackUnorm4x8(RT_QUAD_VERTEX(slot, quadIndex, firstCorner + 1u).colorAndUV.x).rgb;
    vec3 skylight = vec3(RT_QUAD_VERTEX(slot, quadIndex, 0u).lightAndMidUV.x >> 16u,
        RT_QUAD_VERTEX(slot, quadIndex, firstCorner).lightAndMidUV.x >> 16u,
        RT_QUAD_VERTEX(slot, quadIndex, firstCorner + 1u).lightAndMidUV.x >> 16u);

    SurfaceGeometry surface;
    surface.blockID = rtBlockID(blockTag);
    surface.entityTexture = rtEntityTextureIndex(blockTag);
    surface.uv = uv * weights;
    surface.atlas = rtTriangleAtlas(slot, quadIndex, firstCorner, uv, surface.entityTexture >= 0);
    surface.deltaUV = mat2(uv[1] - uv[0], uv[2] - uv[0]);
    surface.normal = rtHitNormal(slot, quadIndex, firstCorner, weights);
    surface.tangent = rtHitTangent(slot, quadIndex, firstCorner, weights);
    int signByte = bitfieldExtract(int(RT_QUAD_VERTEX(slot, quadIndex, 0u).tangentAndNormal.x), 24, 8);
    surface.bitangentSign = signByte > 0 ? 1.0 : -1.0;
    surface.tint = clamp(color0 * weights.x + color1 * weights.y + color2 * weights.z, 0.0, 1.0);
    surface.skylight = clamp(dot(skylight, weights) * (1.0 / 240.0), 0.0, 1.0);
    return surface;
}

RtTextureFootprint surfaceTextureFootprint(SurfaceRayPayload hit, SurfaceGeometry surface,
        vec3 rayOrigin, vec3 direction, vec3 tangent, uint bounce) {
    vec3 gradientU, gradientV;
    rtHitTextureGradients(rtGeometrySlot(hit.geometry), hit.primitive >> 1u, 1u + (hit.primitive & 1u),
        surface.deltaUV, surface.entityTexture >= 0, gradientU, gradientV);
    vec3 planeNormal = rtTexturePlaneNormal(gradientU, gradientV, surface.normal);
    if (bounce == 0u) {
        return rtPrimaryTextureFootprint(rayOrigin + direction * hit.distance,
            planeNormal, gradientU, gradientV, vec2(gl_LaunchIDEXT.xy) + vec2(0.5), vec2(gl_LaunchSizeEXT.xy),
            cam.corners[0], cam.corners[1], cam.corners[2], cam.corners[3],
            cam.viewInverse, rtTaaJitter(cam.frameId));
    }
    return rtSecondaryTextureFootprint(rtCurrentConeWidth, direction, planeNormal,
        tangent, gradientU, gradientV);
}

Material evaluateMaterial(SurfaceRayPayload hit, SurfaceGeometry surface,
        vec3 rayOrigin, vec3 direction, uint bounce) {
    vec3 normal = surface.normal;
    // Interpolated tangents can lose orthogonality to the geometric normal.
    vec3 tangent = normalize(surface.tangent - normal * dot(normal, surface.tangent));
    mat3 tbn = mat3(tangent, cross(tangent, normal) * surface.bitangentSign, normal);
    #ifdef DIRT_RT_DH
    if ((hit.geometry & VLT_DH_FLAG) != 0u) {
        uint id = uint(surface.atlas.y);
        vec4 base = vec4(pow(surface.tint, vec3(2.2)), 1.0);
        // EDhApiBlockMaterial is independent of block.properties and LabPBR atlas indices.
        vec4 spec = id == 4u ? vec4(0.45, 1.0, 0, 1) : vec4(0, 0.04, 0, 1);
        if (id == 6u || id == 15u) spec.a = 254.0 / 255.0;
        Material m = getMaterial(base, vec4(0.5, 0.5, 1.0, 1.0), spec, tbn,
            wetStrength_global, wetness_global, surface.skylight, normal);
        m.macroNormal = faceforward(normal, normal, direction);
        return m;
    }
    #endif
    RtTextureFootprint footprint = surfaceTextureFootprint(hit, surface, rayOrigin, direction,
        tangent, bounce);
    #if defined(RADIANCE_CACHE_TRACE)
    const int maxAnisoTaps = 1;
    #else
    int maxAnisoTaps = bounce == 0u ? 8 : (bounce == 1u ? 2 : 1);
    #endif
    vec4 albedo, specular, mappedNormal;
    if (surface.entityTexture >= 0) {
        int index = surface.entityTexture;
        ivec2 size = textureSize(entityTextures[nonuniformEXT(index)], 0);
        RtTextureFilter filterValue = rtPrepareTextureFilter(size, surface.atlas,
            footprint, false, maxAnisoTaps);
        albedo = rtSampleAnisotropic(entityTextures[nonuniformEXT(index)], surface.uv,
            surface.atlas, size, filterValue, false);
        specular = vec4(0.0, 0.04, 0.0, 1.0);
        mappedNormal = vec4(0.5, 0.5, 1.0, 1.0);
        #if RT_ENTITY_PBR && !defined(RADIANCE_CACHE_TRACE)
        rtSampleEntityPbr(uint(index), surface.uv, surface.atlas, footprint, size,
            filterValue, mappedNormal, specular);
        #endif
    } else {
        ivec2 size = textureSize(blockTex, 0);
        RtTextureFilter filterValue = rtPrepareTextureFilter(size, surface.atlas,
            footprint, true, maxAnisoTaps);
        vec2 uv = surface.uv;
        bool pomSideWall = false;
        vec2 pomSideNormalXY = vec2(0.0);
        #if POM_ENABLED == 1 && DEBUG_RT_FORCE_GEOMETRY_NORMAL == 0 && !defined(RADIANCE_CACHE_TRACE)
        if (bounce == 0u) {
            vec2 local = (uv - surface.atlas.xy) / surface.atlas.zw;
            uv = computeParallaxUV(blockTexNormal, local, surface.atlas, direction, tbn,
                filterValue.lod, pomSideWall, pomSideNormalXY);
        }
        #endif
        albedo = rtSampleAnisotropic(blockTex, uv, surface.atlas, size, filterValue, true);
        #if defined(RADIANCE_CACHE_TRACE)
        // Voxel radiance-cache probes only need diffuse albedo, emission, and macro orientation.
        specular = rtFetchAtlasSemanticTexel(blockTexSpecular, uv, surface.atlas, size);
        mappedNormal = vec4(0.5, 0.5, 1.0, 1.0);
        #else
        specular = rtSampleLabPbrSpecular(blockTexSpecular, uv, surface.atlas, size, filterValue);
        #if DEBUG_RT_FORCE_GEOMETRY_NORMAL == 1
        mappedNormal = vec4(0.5, 0.5, 1.0, 1.0);
        #else
        mappedNormal = pomSideWall
            ? vec4(pomSideNormalXY * 0.5 + 0.5, 1.0, 1.0)
            : rtSampleAnisotropic(blockTexNormal, uv, surface.atlas, size, filterValue, true);
        #endif
        #endif
    }

    albedo.rgb = pow(albedo.rgb * surface.tint, vec3(2.2));
    Material evaluated = getMaterial(albedo, mappedNormal, specular, tbn,
        wetStrength_global, wetness_global, surface.skylight, normal);
    vec3 orientedNormal = faceforward(normal, normal, direction);
    #if DEBUG_RT_FORCE_GEOMETRY_NORMAL == 1
    evaluated.macroNormal = orientedNormal;
    #else
    evaluated.macroNormal = constrainMappedNormal(evaluated.macroNormal, orientedNormal, -direction);
    #endif
    return evaluated;
}

// Convert Material (from getMaterial) to BSDF material struct
material materialFromEvaluated(Material mat, int blockID) {
    // Precompute block-type flags once (each was compared 3-5× before)
    bool isWater = blockID == BLOCK_WATER;
    bool isGlass = blockID == BLOCK_GLASS;
    bool isIce = blockID == BLOCK_ICE;
    bool isPortal = blockID == BLOCK_PORTAL;
    bool isTransmissive = isWater || isGlass || isIce;

    float metallic = mat.metallic;

    // albedo.a is coverage for alpha-tested geometry. The any-hit shader has
    // already rejected uncovered texels, so using the remaining filtered alpha
    // as physical transmission turns leaf/vine/lily-pad edges into glass.
    // Only explicitly classified blocks may enter the transmission branch.
    float opaqueFraction = isTransmissive ? 0.0 : 1.0;
    opaqueFraction = isPortal ? 0.25 : opaqueFraction;
    float roughness = (isWater || isPortal) ? 0.0 : mat.roughness;
    // For glass/ice this color is volume data, not an interface multiplier.
    // Transmission helpers below keep the dielectric boundary color-neutral
    // and Beer-Lambert applies the tint according to travelled distance.
    vec3 albedo = isWater ? vec3(1.0) : mat.albedo;
    vec3 emission = isPortal ? albedo * (1.0 - opaqueFraction) : mat.emission;
    float specSelector = isTransmissive
        ? 1.0 : mix(opaqueFraction, 1.0, metallic);
    float mediumClass = isWater ? 1.0 : (isGlass ? 2.0 : (isIce ? 3.0 : 0.0));
    // Values >= 1 carry the transmissive medium class. Every BSDF consumer
    // clamps S.y to [0,1], so this reuses the existing FP16 material word
    // without changing the physical transmission selector or adding a read.
    // Preserve the coverage/translucency weight in the otherwise-unused
    // fractional quarter of the FP16 medium code. Rounding still recovers the
    // integer class, while all BSDF selectors clamp the value to one.
    float extinctionWeight = (isGlass || isIce)
        ? clamp(mat.translucent, 0.0, 1.0) : 0.0;
    float transmissionCode = isTransmissive
        ? mediumClass + 0.25 * extinctionWeight
        : (1.0 - opaqueFraction);

    return newMaterial(clamp(mat.F0, 0.0, 1.0), albedo,
        vec2(specSelector, transmissionCode),
        vec4(roughness, opaqueFraction,
            mediumClass, mat.subsurface_scattering),
        emission);
}

int transportBlockFromMaterial(material surf) {
    if (surf.S.y < 0.999) return 0;
    int mediumClass = int(surf.S.y + 0.5);
    return mediumClass == 1 ? BLOCK_WATER
        : (mediumClass == 2 ? BLOCK_GLASS
        : (mediumClass == 3 ? BLOCK_ICE : 0));
}

float transportIorFromBlock(int blockID) {
    if (blockID == BLOCK_WATER) return REFRACTIVE_INDEX;
    if (blockID == BLOCK_ICE) return 1.31;
    if (blockID == BLOCK_GLASS) return GLASS_REFRACTIVE_INDEX;
    return 1.0;
}

float transportIorFromMaterial(material surf) {
    return transportIorFromBlock(transportBlockFromMaterial(surf));
}

float transportExtinctionWeightFromMaterial(material surf) {
    int mediumClass = int(surf.S.y + 0.5);
    return transportBlockFromMaterial(surf) == 0 ? 0.0
        : clamp((surf.S.y - float(mediumClass)) * 4.0, 0.0, 1.0);
}

vec3 evaluateTransmissionAlbedo(material surf) {
    // Explicit dielectric media acquire their color in the volume. Portal's
    // partial transmission is a surface effect and retains its authored tint.
    return transportBlockFromMaterial(surf) != 0 ? vec3(1.0) : surf.Cd;
}

// Identify the sampled sprite using the same precision as existing history.
uint hashMaxEntMaterialWord(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

int getMaxEntMaterialID(SurfaceGeometry surface) {
    vec4 atlas = vec4(unpackHalf2x16(packHalf2x16(surface.atlas.xy)),
        unpackHalf2x16(packHalf2x16(surface.atlas.zw)));
    uvec4 a = floatBitsToUint(atlas);
    uint h = hashMaxEntMaterialWord(a.x ^ (a.y * 0x9e3779b9u));
    h = hashMaxEntMaterialWord(h ^ a.z ^ (a.w * 0x85ebca6bu));

    h = hashMaxEntMaterialWord(h ^ (rtTransportClass(surface.blockID) * 0x27d4eb2du));
    return int(h & 0xffffu);
}

vec3 evaluateNonSpecularAlbedo(material surf, vec3 rd_i, vec3 macroNormal) {
    // Disney's diffuse/base-color lobe is not pre-multiplied by a view-angle
    // Fresnel term. Its grazing response is part of the Burley diffuse factor.
    return surf.Cd;
}

vec3 evaluateDiffuseAlbedo(material surf, vec3 rd_i, vec3 macroNormal) {
    return evaluateNonSpecularAlbedo(surf, rd_i, macroNormal)
        * (1.0 - clamp(surf.S.y, 0.0, 1.0));
}

// Exact GLSL port of NRD.hlsli's material-factor front end. The specular path consumes
// demodulated specular radiance, so both the fit and its deliberately biased
// stability floors are part of the denoiser contract, not optional tuning.
const float MAXENT_SPEC_NRD_EPS = 1e-6;
const float MAXENT_SPEC_NRD_MATERIAL_FACTOR_MIN_SCALE = 0.02;
const float MAXENT_SPEC_NRD_ROUGHNESS_FACTOR_MIN_SCALE = 0.1;

vec3 maxentNrdEnvironmentTermRtg(vec3 Rf0, float NoV,
    float perceptualRoughness) {
    // Ray Tracing Gems, Chapter 32, Equation 4. The official fit consumes
    // perceptual roughness and squares it internally to obtain GGX alpha.
    float m = clamp(perceptualRoughness * perceptualRoughness, 0.0, 1.0);

    vec4 X = vec4(1.0, NoV, NoV * NoV, NoV * NoV * NoV);
    vec4 Y = vec4(1.0, m, m * m, m * m * m);

    // Written explicitly to preserve HLSL mul(matrix, columnVector) semantics
    // and avoid a row/column-major transpose while porting the NRD constants.
    vec2 m1x = vec2(
            0.99044 * X.x - 1.28514 * X.y,
            1.29678 * X.x - 0.755907 * X.y);
    vec3 m2x = vec3(
            1.0 * X.x + 2.92338 * X.y + 59.4188 * X.w,
            20.3225 * X.x - 27.0302 * X.y + 222.592 * X.w,
            121.563 * X.x + 626.13 * X.y + 316.627 * X.w);
    vec2 m3x = vec2(
            0.0365463 * X.x + 3.32707 * X.y,
            9.0632 * X.x - 9.04756 * X.y);
    vec3 m4x = vec3(
            1.0 * X.x + 3.59685 * X.z - 1.36772 * X.w,
            9.04401 * X.x - 16.3174 * X.z + 9.22949 * X.w,
            5.56589 * X.x + 19.7886 * X.z - 20.2123 * X.w);

    float bias = dot(m1x, Y.xy)
            / max(dot(m2x, Y.xyw), MAXENT_SPEC_NRD_EPS);
    float scale = dot(m3x, Y.xy)
            / max(dot(m4x, Y.xyw), MAXENT_SPEC_NRD_EPS);
    return clamp(Rf0 * scale + vec3(bias), vec3(0.0), vec3(1.0));
}

vec3 evaluateSpecularAlbedo(
    material surf, vec3 rd_i, vec3 macroNormal, float etaRatio
) {
    float NoV = clamp(abs(dot(rd_i, macroNormal)), 0.0, 1.0);
    float transmissionSelector = clamp(surf.S.y, 0.0, 1.0);
    float etaDenominator = max(abs(1.0 + etaRatio), 1e-4);
    float dielectricF0 = (1.0 - etaRatio) / etaDenominator;
    dielectricF0 *= dielectricF0;

    // Match evaluateSurfaceFresnel(): opaque/metallic lobes use LabPBR F0,
    // while transmissive interfaces use IOR Fresnel.
    vec3 Rf0 = mix(surf.Cs * surf.S.x, vec3(dielectricF0),
            transmissionSelector);

    // Dirt RT stores GGX alpha; NRD_MaterialFactors takes perceptual roughness.
    float perceptualRoughness = sqrt(clamp(surf.R.x, 0.0, 1.0));
    vec3 specFactor = maxentNrdEnvironmentTermRtg(
            clamp(Rf0, vec3(0.0), vec3(1.0)), NoV, perceptualRoughness);

    // These two lines intentionally reproduce NRD_MaterialFactors exactly.
    // They bias very dark/rough reflectors, preventing unstable demodulation.
    specFactor *= mix(MAXENT_SPEC_NRD_ROUGHNESS_FACTOR_MIN_SCALE,
            1.0, perceptualRoughness);
    specFactor = mix(vec3(MAXENT_SPEC_NRD_MATERIAL_FACTOR_MIN_SCALE),
            vec3(1.0), specFactor);

    if (any(isnan(specFactor)) || any(isinf(specFactor)))
        return vec3(MAXENT_SPEC_NRD_MATERIAL_FACTOR_MIN_SCALE);
    return clamp(specFactor,
        vec3(MAXENT_SPEC_NRD_MATERIAL_FACTOR_MIN_SCALE), vec3(1.0));
}

// -----------------------------------------------------------------------------------
// Direct-lighting helpers are defined next to the sun sampler below.
// ---------------------------------------------------------------------------

vec3 GetSpecularDominantDirection(vec3 N, vec3 V, float R) {
    float f = (1.0 - R) * (sqrt(1.0 - R) + R);
    vec3 R0 = reflect(V, N);
    return normalize(mix(N, R0, f));
}


#endif // DIRT_RT_RAYTRACE_SCENE_GLSL
