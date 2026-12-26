#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/denoiser/core/specular_guide.glsl"
#include "/lib/pbr/ggx.glsl"

layout(local_size_x = 32, local_size_y = 8) in;
layout(r32f) uniform writeonly image2D momentDiffuseDepth;
layout(rgba32ui) uniform writeonly uimage2D colorimg3;
uniform usampler2D momentFilterTable;

const int guideRadius = 2;
const int guideTileWidth = 32 + 2 * guideRadius;
const int guideTileHeight = 8 + 2 * guideRadius;

// SoA 4-byte arrays with 32x8 warps: every warp reads/writes 32 consecutive
// lanes along X (0 bank conflicts) and total SMEM is 6.75 KB/CTA (6 CTAs/SM).
shared float tileCoord[guideTileHeight][guideTileWidth];
shared float tileDeficit[guideTileHeight][guideTileWidth];
shared float tileRoughness[guideTileHeight][guideTileWidth];
shared uint tileAxis[guideTileHeight][guideTileWidth];
shared float tileInvHit[guideTileHeight][guideTileWidth];

struct SpecularGuideSample {
    vec3 axis;
    float deficit;
    float depth;
    float coordinate;
    float roughness;
    float viewCosine;
    float invHit;
};

float momentGgxDeficit(float roughness) {
    float a = roughness * roughness;
    a *= a;
    if (a == 0.0) return 0.0;
    float k = (1.0 - a) / (1.0 + a);
    if (k < 0.25) {
        float power = k, firstMoment = 0.0;
        for (int j = 0; j < 6; ++j) {
            firstMoment += 2.0 * power / float((2*j + 1) * (2*j + 3));
            power *= k * k;
        }
        return clamp(1.0 - firstMoment, 0.0, 1.0);
    }
    float aMinusOne = a - 1.0;
    return clamp(2.0 * a * (aMinusOne - 4.0 * log(roughness)) /
        (aMinusOne * aMinusOne), 0.0, 1.0);
}

float momentInverseDeficitTexel(uint index) {
    uvec4 c = texelFetch(momentFilterTable, ivec2(index & 255u, 256u + (index >> 8u)), 0);
    return uintBitsToFloat(c.x | (c.y << 8u) | (c.z << 16u) | (c.w << 24u));
}

float momentGgxRoughness(float deficit) {
    if (deficit <= 0.0) return 0.0;
    if (deficit >= 1.0) return 1.0;
    if (deficit >= 0.25) {
        float x = (deficit - 0.25) * (1024.0 / 0.75);
        uint i = min(uint(x), 1023u);
        return mix(momentInverseDeficitTexel(5121u + i),
            momentInverseDeficitTexel(5122u + i), x - float(i));
    }
    float x = clamp((log2(deficit) + 160.0) * 32.0, 0.0, 5120.0);
    uint i = min(uint(x), 5119u);
    return mix(momentInverseDeficitTexel(i), momentInverseDeficitTexel(i + 1u), x - float(i));
}

SpecularGuideSample loadSpecularGuideSample(ivec2 p, ivec2 size) {
    SpecularGuideSample s = SpecularGuideSample(vec3(0.0), 0.0, 0.0, 0.0, 0.0, 0.0, -1.0);
    if (!momentInside(p, size)) return s;
    uvec4 primary = readPrimaryGeometryWords(uvec2(p));
    vec3 ray = reconstructPrimaryRay(uvec2(p));
    s.viewCosine = -(mat3(rtModelView) * ray).z;
    float distance = uintBitsToFloat(primary.w);
    if (!(distance >= 0.0) || isinf(distance)) return s;

    float roughness = sqrt(clamp(unpackHalf2x16(primary.y & 0xffffu).x, 0.0, 1.0));
    float depth = max(distance * s.viewCosine, 1e-4);
    s.depth = depth;
    s.coordinate = momentCoordinate(depth);
    s.roughness = roughness;
    s.axis = momentDominantDirection(decodeNormalU(primary.z), ray, roughness);
    s.deficit = momentGgxDeficit(roughness);
    s.invHit = unpackHalf2x16(reflectBuffer.data[addr(SPEC_N_LIGHT, uvec2(p))].w & 0xffffu).x;
    return s;
}

void storeSpecularTile(ivec2 slot, SpecularGuideSample s) {
    tileCoord[slot.y][slot.x] = s.coordinate;
    if (s.coordinate > 0.0) {
        tileDeficit[slot.y][slot.x] = s.deficit;
        tileRoughness[slot.y][slot.x] = s.roughness;
        tileAxis[slot.y][slot.x] = encodeNormalU(s.axis);
        tileInvHit[slot.y][slot.x] = s.invHit;
    }
}

float guideSlope(float center, float before, float after) {
    return momentMinmod(before > 0.0 ? center - before : 0.0,
        after > 0.0 ? after - center : 0.0);
}

uvec4 filterSpecularGuide(ivec2 p, ivec2 size, ivec2 tile, SpecularGuideSample center) {
    float coordinate = center.coordinate;
    if (coordinate <= 0.0) return uvec4(0u);

    vec2 slope = vec2(guideSlope(coordinate, tileCoord[tile.y][tile.x - 1],
        tileCoord[tile.y][tile.x + 1]),
        guideSlope(coordinate, tileCoord[tile.y - 1][tile.x],
        tileCoord[tile.y + 1][tile.x]));
    float invTolerance = 1.0 / max(0.003 * abs(coordinate), 1e-8);
    vec3 axis = center.axis;
    float roughness = center.roughness;
    float mass = 1.0, axisMass = 1.0 - center.deficit;
    vec3 axisDelta = vec3(0.0);
    float deficitDelta = 0.0, axisSecond = 0.0;
    bool deltaMirror = roughness <= sqrt(SPECULAR_DELTA_ALPHA);
    bool centerInvHitValid = specularInvHitValid(center.invHit);
    float invHitSum = centerInvHitValid ? center.invHit : 0.0;
    float invHitMass = centerInvHitValid ? 1.0 : 0.0;
    float invHitSigma = mix(0.5, 1.8, clamp(roughness * (1.0 / 0.35), 0.0, 1.0));
    float invHitSpatialScale = 0.5 / (invHitSigma * invHitSigma);
    for (int j = -guideRadius; j <= guideRadius; ++j) {
        for (int i = -guideRadius; i <= guideRadius; ++i) {
            if (i == 0 && j == 0) continue;
            float sCoord = tileCoord[tile.y + j][tile.x + i];
            if (sCoord <= 0.0) continue;
            float sRoughness = tileRoughness[tile.y + j][tile.x + i];
            vec3 sAxis = decodeNormalU(tileAxis[tile.y + j][tile.x + i]);
            float sDeficit = tileDeficit[tile.y + j][tile.x + i];
            float deltaRoughness = abs(sRoughness - roughness)
                / max(max(sRoughness, roughness), 1e-20);
            float edges = smoothstep(0.5, 0.8660254, dot(axis, sAxis))
                * (1.0 - smoothstep(0.5, 0.75, deltaRoughness));
            float residual = abs(sCoord - coordinate - dot(slope, vec2(i, j)));
            float geomWeight = edges * exp(-min(residual * invTolerance, 80.0));
            float r2 = float(i * i + j * j);
            float w = geomWeight * exp(-0.5 * r2);
            float wa = w * (1.0 - sDeficit);
            vec3 delta = sAxis - axis;
            axisDelta += wa * delta;
            axisSecond += wa * dot(delta, delta);
            axisMass += wa;
            deficitDelta += w * (sDeficit - center.deficit);
            mass += w;
            if (!deltaMirror) {
                float sInvHit = tileInvHit[tile.y + j][tile.x + i];
                if (specularInvHitValid(sInvHit)) {
                    float wh = geomWeight * exp(-invHitSpatialScale * r2);
                    invHitSum += wh * sInvHit;
                    invHitMass += wh;
                }
            }
        }
    }

    vec3 averageAxis = axis * axisMass + axisDelta;
    if (dot(averageAxis, averageAxis) > 1e-20) axis = normalize(averageAxis);
    if (deficitDelta != 0.0)
        roughness = momentGgxRoughness(clamp(center.deficit + deficitDelta / mass, 0.0, 1.0));
    float scatter = 0.0;
    if (axisMass > 0.0) {
        float inverseMass = 1.0 / axisMass;
        vec3 meanDelta = axisDelta * inverseMass;
        float trace = axisSecond * inverseMass - dot(meanDelta, meanDelta);
        // Remove the nominal camera drift of the truncated 5x5 Gaussian.
        const float gaussianVariance = (2.0 * exp(-0.5) + 8.0 * exp(-2.0))
            / (1.0 + 2.0 * exp(-0.5) + 2.0 * exp(-2.0));
        scatter = sqrt(max(trace - 2.0 * gaussianVariance * momentViewAngularVariance(p, size), 0.0));
    }
    float filteredInvHit = deltaMirror ? center.invHit
        : (invHitMass > 0.0 ? invHitSum / invHitMass : -1.0);
    return uvec4(floatBitsToUint(center.depth), encodeNormalU(axis),
        momentPackRoughness(roughness, scatter), floatBitsToUint(filteredInvHit));
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = ivec2(resolution_global);
    ivec2 local = ivec2(gl_LocalInvocationID.xy);
    ivec2 tileOrigin = p - local - guideRadius;
    ivec2 tile = local + guideRadius;

    // Each thread loads its own interior pixel and keeps center-only fields in registers.
    SpecularGuideSample center = loadSpecularGuideSample(p, size);
    storeSpecularTile(tile, center);

    // 176 halo texels (top 2x36, bottom 2x36, left/right 8x2 each) fit in one lane pass (<256).
    int halo = int(gl_LocalInvocationIndex);
    if (halo < 176) {
        ivec2 offset;
        if (halo < 72) {
            offset = ivec2(halo % guideTileWidth, halo / guideTileWidth);
        } else if (halo < 144) {
            int k = halo - 72;
            offset = ivec2(k % guideTileWidth, (guideTileHeight - guideRadius) + k / guideTileWidth);
        } else {
            int k = halo - 144;
            int side = (k & 2) != 0 ? (guideTileWidth - guideRadius + (k & 1)) : (k & 1);
            offset = ivec2(side, guideRadius + (k >> 2));
        }
        storeSpecularTile(offset, loadSpecularGuideSample(tileOrigin + offset, size));
    }
    barrier();
    if (!momentInside(p, size)) return;

    float diffuseDistance = uintBitsToFloat(diffuseBuffer.data[addr(DIF_N_SURFACE, uvec2(p))].w);
    // Diffuse uses the first opaque hit, possibly behind a transmissive
    // primary surface. Reflection always uses its own primary depth.
    float diffuseZ = diffuseDistance >= 0.0 && !isinf(diffuseDistance)
        ? max(diffuseDistance * center.viewCosine, 1e-4) : 0.0;
    imageStore(momentDiffuseDepth, p, vec4(diffuseZ));
    imageStore(colorimg3, p, filterSpecularGuide(p, size, tile, center));
}
