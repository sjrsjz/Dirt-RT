#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/denoiser/core/specular_guide.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
layout(r32f) uniform writeonly image2D momentDiffuseDepth;
layout(rgba32ui) uniform writeonly uimage2D colorimg3;
uniform usampler2D momentFilterTable;

const int guideRadius = 2;
const int guideTileSize = 16 + 2 * guideRadius;
struct SpecularGuideSample {
    vec4 axisDeficit;
    vec4 geometry; // viewZ, inverse viewZ, perceptual roughness, primary view cosine
};
shared SpecularGuideSample specularTile[guideTileSize][guideTileSize];

vec3 momentDominantDirection(vec3 normal, vec3 ray, float roughness) {
    float factor = momentDominantFactor(clamp(abs(dot(normal, ray)), 0.0, 1.0), roughness);
    return normalize(mix(normal, reflect(ray, normal), factor));
}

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
    SpecularGuideSample s = SpecularGuideSample(vec4(0.0), vec4(0.0));
    if (!momentInside(p, size)) return s;
    uvec4 primary = readPrimaryGeometryWords(uvec2(p));
    vec3 ray = reconstructPrimaryRay(uvec2(p));
    s.geometry.w = -(mat3(rtModelView) * ray).z;
    float distance = uintBitsToFloat(primary.w);
    if (!(distance >= 0.0) || isinf(distance)) return s;

    float roughness = sqrt(clamp(unpackHalf2x16(primary.y & 0xffffu).x, 0.0, 1.0));
    float depth = max(distance * s.geometry.w, 1e-4);
    s.geometry.xyz = vec3(depth, momentCoordinate(depth), roughness);
    s.axisDeficit = vec4(momentDominantDirection(decodeNormalU(primary.z), ray, roughness),
        momentGgxDeficit(roughness));
    return s;
}

float guideSlope(float center, float before, float after) {
    return momentMinmod(before > 0.0 ? center - before : 0.0,
        after > 0.0 ? after - center : 0.0);
}

uvec4 filterSpecularGuide(ivec2 p, ivec2 size, ivec2 tile, SpecularGuideSample center) {
    float coordinate = center.geometry.y;
    if (coordinate <= 0.0) return uvec4(0u);

    vec2 slope = vec2(guideSlope(coordinate, specularTile[tile.y][tile.x-1].geometry.y,
        specularTile[tile.y][tile.x+1].geometry.y),
        guideSlope(coordinate, specularTile[tile.y-1][tile.x].geometry.y,
        specularTile[tile.y+1][tile.x].geometry.y));
    float invTolerance = 1.0 / max(0.003 * abs(coordinate), 1e-8);
    vec3 axis = center.axisDeficit.xyz;
    float roughness = center.geometry.z;
    float mass = 1.0, axisMass = 1.0 - center.axisDeficit.w;
    vec3 axisDelta = vec3(0.0);
    float deficitDelta = 0.0, axisSecond = 0.0;
    for (int j = -guideRadius; j <= guideRadius; ++j) {
        for (int i = -guideRadius; i <= guideRadius; ++i) {
            if (i == 0 && j == 0) continue;
            SpecularGuideSample s = specularTile[tile.y+j][tile.x+i];
            if (s.geometry.y <= 0.0) continue;
            float deltaRoughness = abs(s.geometry.z - roughness)
                / max(max(s.geometry.z, roughness), 1e-20);
            float edges = smoothstep(0.5, 0.8660254, dot(axis, s.axisDeficit.xyz))
                * (1.0 - smoothstep(0.5, 0.75, deltaRoughness));
            float residual = abs(s.geometry.y - coordinate - dot(slope, vec2(i, j)));
            float w = edges * exp(-0.5 * float(i*i+j*j) - min(residual * invTolerance, 80.0));
            float wa = w * (1.0 - s.axisDeficit.w);
            vec3 delta = s.axisDeficit.xyz - axis;
            axisDelta += wa * delta;
            axisSecond += wa * dot(delta, delta);
            axisMass += wa;
            deficitDelta += w * (s.axisDeficit.w - center.axisDeficit.w);
            mass += w;
        }
    }

    vec3 averageAxis = axis * axisMass + axisDelta;
    if (dot(averageAxis, averageAxis) > 1e-20) axis = normalize(averageAxis);
    if (deficitDelta != 0.0)
        roughness = momentGgxRoughness(clamp(center.axisDeficit.w + deficitDelta / mass, 0.0, 1.0));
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
    return uvec4(floatBitsToUint(center.geometry.x), encodeNormalU(axis),
        momentPackRoughness(roughness, scatter), 0u);
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = ivec2(resolution_global);
    ivec2 local = ivec2(gl_LocalInvocationID.xy);
    ivec2 tileOrigin = p - local - guideRadius;
    for (int lane = int(gl_LocalInvocationIndex); lane < guideTileSize * guideTileSize; lane += 256) {
        ivec2 offset = ivec2(lane % guideTileSize, lane / guideTileSize);
        specularTile[offset.y][offset.x] = loadSpecularGuideSample(tileOrigin + offset, size);
    }
    barrier();
    if (!momentInside(p, size)) return;

    ivec2 tile = local + guideRadius;
    SpecularGuideSample center = specularTile[tile.y][tile.x];
    float diffuseDistance = uintBitsToFloat(diffuseBuffer.data[addr(DIF_N_SURFACE, uvec2(p))].w);
    // Diffuse uses the first opaque hit, possibly behind a transmissive
    // primary surface. Reflection always uses its own primary depth.
    float diffuseZ = diffuseDistance >= 0.0 && !isinf(diffuseDistance)
        ? max(diffuseDistance * center.geometry.w, 1e-4) : 0.0;
    imageStore(momentDiffuseDepth, p, vec4(diffuseZ));
    imageStore(colorimg3, p, filterSpecularGuide(p, size, tile, center));
}
