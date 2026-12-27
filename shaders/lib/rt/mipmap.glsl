#ifndef RT_MIPMAP_GLSL
#define RT_MIPMAP_GLSL

struct RtTextureFootprint {
    vec2 dx;
    vec2 dy;
};

struct RtTextureFilter {
    vec2 axis;
    float lod;
    int taps;
};

struct RtTextureEllipse {
    vec2 majorUv;
    float majorTexels;
    float minorTexels;
};

vec2 rtTaaJitter(uint frameId) {
#if TAA_ENABLED && DEBUG_VIEW == 0
    // 16-sample Halton(2, 3) cycle centered in [-0.5, 0.5] RT pixels.
    uint idx = (frameId & 15u) + 1u;
    float hx = 0.0, bx = 0.5;
    for (uint n = idx; n > 0u; n >>= 1u) {
        if ((n & 1u) != 0u) hx += bx;
        bx *= 0.5;
    }
    float hy = 0.0, by = 1.0 / 3.0;
    for (uint n = idx; n > 0u; n /= 3u) {
        hy += float(n % 3u) * by;
        by *= (1.0 / 3.0);
    }
    return vec2(hx, hy) - 0.5;
#else
    return vec2(0.0);
#endif
}

float rtPixelConeSpread(vec3 corner0, vec3 corner1, vec3 corner2,
        vec2 resolution) {
    vec2 safeResolution = max(resolution, vec2(1.0));
    float nearDistance = max(abs(corner0.z), 1e-4);
    vec2 nearPixelSize = vec2(
        length(corner1 - corner0) / safeResolution.x,
        length(corner2 - corner0) / safeResolution.y);
    return max(nearPixelSize.x, nearPixelSize.y) / nearDistance;
}

float rtMaxSpriteLod(ivec2 baseTextureSize, vec4 atlas) {
    ivec2 spriteTexelSize = max(ivec2(round(
        atlas.zw * vec2(baseTextureSize))), ivec2(1));
    return float(findMSB(min(spriteTexelSize.x, spriteTexelSize.y)));
}

RtTextureEllipse rtTextureEllipse(ivec2 baseTextureSize,
        vec2 gradientX, vec2 gradientY) {
    vec2 textureSize0 = vec2(baseTextureSize);
    vec2 texelX = gradientX * textureSize0;
    vec2 texelY = gradientY * textureSize0;

    // Eigen-decompose A*A^T in texel space, where A maps the unit screen
    // footprint to atlas texels. The singular values are the ellipse axes;
    // unlike max/min(length(dUVdx), length(dUVdy)), this remains correct when
    // the two gradients are sheared rather than aligned with the ellipse.
    float matrix00 = texelX.x * texelX.x + texelY.x * texelY.x;
    float matrix01 = texelX.x * texelX.y + texelY.x * texelY.y;
    float matrix11 = texelX.y * texelX.y + texelY.y * texelY.y;
    float trace = matrix00 + matrix11;
    float discriminant = sqrt(max((matrix00 - matrix11)
        * (matrix00 - matrix11) + 4.0 * matrix01 * matrix01, 0.0));
    float lambdaMajor = max(0.5 * (trace + discriminant), 0.0);
    float lambdaMinor = max(0.5 * (trace - discriminant), 0.0);

    vec2 majorDirectionTexels;
    if (abs(matrix01) > 1e-12) {
        majorDirectionTexels = normalize(vec2(matrix01,
            lambdaMajor - matrix00));
    } else {
        majorDirectionTexels = matrix00 >= matrix11
            ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    }

    RtTextureEllipse result;
    result.majorTexels = sqrt(lambdaMajor);
    result.minorTexels = sqrt(lambdaMinor);
    result.majorUv = majorDirectionTexels * result.majorTexels
        / textureSize0;
    return result;
}

float rtEntitySafeLod(ivec2 baseTextureSize, vec4 atlas) {
    ivec2 low = ivec2(round(atlas.xy * vec2(baseTextureSize)));
    ivec2 high = ivec2(round((atlas.xy + atlas.zw) * vec2(baseTextureSize)));
    // A mip cell must be wholly inside this face. Only levels at which all
    // four bounds remain integer texel edges satisfy that for an unpadded skin.
    int edges = low.x | low.y | high.x | high.y;
    int alignedLevel = edges != 0 ? max(findLSB(edges), 0) : 0;
    return min(float(alignedLevel), rtMaxSpriteLod(baseTextureSize, atlas));
}

// Manual finite-anisotropy filtering is required because Vulkanite currently
// creates the RT atlas sampler with maxAnisotropy=1. A gradient instruction by
// itself would therefore still choose the major-axis mip and reproduce the old
// grazing-angle blur. Split the long axis into up to eight isotropic samples,
// each evaluated at the short-axis mip.
RtTextureFilter rtPrepareTextureFilter(ivec2 baseTextureSize, vec4 atlas,
        RtTextureFootprint footprint, bool wrapWithinAtlasBox, int maxTaps) {
    vec2 texelX = footprint.dx * vec2(baseTextureSize);
    vec2 texelY = footprint.dy * vec2(baseTextureSize);
    float normSqX = dot(texelX, texelX);
    float normSqY = dot(texelY, texelY);
    // The Frobenius norm bounds the major axis. Here the full ellipse would
    // always select one sample at mip 0.
    if (normSqX + normSqY <= 1.0)
        return RtTextureFilter(vec2(0.0), 0.0, 1);

    float maxLod = wrapWithinAtlasBox
        ? rtMaxSpriteLod(baseTextureSize, atlas)
        : rtEntitySafeLod(baseTextureSize, atlas);
    if (maxTaps <= 1) {
        float isoTexels = sqrt(max(max(normSqX, normSqY), 1.0));
        return RtTextureFilter(vec2(0.0), clamp(log2(isoTexels), 0.0, maxLod), 1);
    }

    RtTextureEllipse ellipse = rtTextureEllipse(baseTextureSize,
        footprint.dx, footprint.dy);
    float minorLength = max(ellipse.minorTexels, 1.0);
    RtTextureFilter filterValue;
    filterValue.axis = ellipse.majorUv;
    filterValue.taps = int(ceil(clamp(ellipse.majorTexels / minorLength, 1.0, float(maxTaps))));
    // If the ellipse exceeds maxTaps:1, raise the per-tap mip so the long
    // direction remains band-limited instead of aliasing.
    float perTapLength = max(minorLength, ellipse.majorTexels / float(filterValue.taps));
    filterValue.lod = clamp(log2(perTapLength), 0.0, maxLod);
    return filterValue;
}

RtTextureFilter rtPrepareTextureFilter(ivec2 baseTextureSize, vec4 atlas,
        RtTextureFootprint footprint, bool wrapWithinAtlasBox) {
    return rtPrepareTextureFilter(baseTextureSize, atlas, footprint, wrapWithinAtlasBox, 8);
}

vec4 rtEntityFilterBounds(ivec2 baseTextureSize, vec4 atlas, float lod) {
    // Clamp the entire coarser trilinear footprint to the skin's island.
    vec2 inset = min(0.5 * exp2(ceil(lod)) / vec2(baseTextureSize), 0.5 * atlas.zw);
    return vec4(atlas.xy + inset, atlas.xy + atlas.zw - inset);
}

vec4 rtSampleAnisotropic(sampler2D textureSampler, vec2 uv, vec4 atlas,
        ivec2 baseTextureSize, RtTextureFilter filterValue, bool wrapWithinAtlasBox) {
    float invTapCount = 1.0 / float(filterValue.taps);
    vec4 result = vec4(0.0);
    if (wrapWithinAtlasBox) {
        vec2 invExtent = 1.0 / max(atlas.zw, vec2(1e-12));
        vec2 local = (uv - atlas.xy) * invExtent;
        if (filterValue.taps == 1)
            return textureLod(textureSampler, atlas.xy + fract(local) * atlas.zw, filterValue.lod);
        vec2 axis = filterValue.axis * invExtent;
        for (int tap = 0; tap < 8; ++tap) {
            if (tap >= filterValue.taps) break;
            float offset = (float(tap) + 0.5) * invTapCount - 0.5;
            vec2 sampleUV = atlas.xy + fract(local + axis * offset) * atlas.zw;
            result += textureLod(textureSampler, sampleUV, filterValue.lod);
        }
    } else {
        vec4 bounds = rtEntityFilterBounds(baseTextureSize, atlas, filterValue.lod);
        if (filterValue.taps == 1)
            return textureLod(textureSampler, clamp(uv, bounds.xy, bounds.zw), filterValue.lod);
        for (int tap = 0; tap < 8; ++tap) {
            if (tap >= filterValue.taps) break;
            float offset = (float(tap) + 0.5) * invTapCount - 0.5;
            vec2 sampleUV = clamp(uv + filterValue.axis * offset, bounds.xy, bounds.zw);
            result += textureLod(textureSampler, sampleUV, filterValue.lod);
        }
    }
    return result * invTapCount;
}

// LabPBR's G/B/A channels do not form one continuously filterable color:
// G contains conductor IDs, B switches between porosity and SSS at 64/65,
// and A=255 is a no-emission sentinel. Mip generation and bilinear filtering
// can turn two valid endpoint values into a third, unrelated material. Keep
// roughness (R) anisotropically filtered, but select the remaining semantic
// channels from one exact base-level texel. Camera jitter then resolves a
// sub-pixel material boundary stochastically instead of inventing a closure.
// R=255 is also a semantic endpoint: it means exactly zero GGX alpha. Preserve
// that endpoint from the same base-level texel so filtering cannot turn an
// authored delta reflector into a finite-width lobe.
ivec2 rtAtlasSemanticTexel(vec2 uv, vec4 atlas, ivec2 baseTextureSize, bool wrapWithinAtlasBox) {
    ivec2 spriteOrigin = ivec2(round(atlas.xy * vec2(baseTextureSize)));
    ivec2 spriteSize = max(ivec2(round(atlas.zw
        * vec2(baseTextureSize))), ivec2(1));
    vec2 safeExtent = max(atlas.zw, vec2(1e-12));
    vec2 local = (uv - atlas.xy) / safeExtent;
    local = wrapWithinAtlasBox ? fract(local) : clamp(local, 0.0, 1.0);
    ivec2 localTexel = min(ivec2(floor(local * vec2(spriteSize))),
        spriteSize - ivec2(1));
    ivec2 texel = spriteOrigin + localTexel;
    return wrapWithinAtlasBox ? texel : clamp(texel, ivec2(0), baseTextureSize - 1);
}

vec4 rtFetchAtlasSemanticTexel(sampler2D textureSampler, vec2 uv,
        vec4 atlas, ivec2 baseTextureSize) {
    return texelFetch(textureSampler, rtAtlasSemanticTexel(uv, atlas, baseTextureSize, true), 0);
}

vec4 rtResolveLabPbrSpecular(float filteredSmoothness, vec4 semantic) {
    // The two highest smoothness codes use the mirror path.
    float smoothness = semantic.r > (253.5 / 255.0) ? 1.0 : filteredSmoothness;
    return vec4(smoothness, semantic.gba);
}

vec4 rtSampleLabPbrSpecular(sampler2D textureSampler, vec2 uv,
        vec4 atlas, ivec2 baseTextureSize, RtTextureFilter filterValue) {
    // Check semantic endpoint first so mirror texels skip anisotropic specular taps.
    vec4 semantic = rtFetchAtlasSemanticTexel(
        textureSampler, uv, atlas, baseTextureSize);
    if (semantic.r > (253.5 / 255.0))
        return vec4(1.0, semantic.gba);
    vec4 filtered = rtSampleAnisotropic(textureSampler, uv, atlas,
        baseTextureSize, filterValue, true);
    return vec4(filtered.r, semantic.gba);
}

vec3 rtCameraRayDirection(vec2 pixel, vec2 launchSize,
        vec3 corner0, vec3 corner1, vec3 corner2, vec3 corner3,
        mat4 viewInverse) {
    vec2 p = pixel / max(launchSize, vec2(1.0));
    vec3 target = mix(mix(corner0, corner2, p.y),
        mix(corner1, corner3, p.y), p.x);
    return normalize((viewInverse * vec4(target, 0.0)).xyz);
}

vec3 rtIntersectDifferentialPlane(vec3 rayOrigin, vec3 rayDirection,
        vec3 planePoint, vec3 planeNormal) {
    float denominator = dot(planeNormal, rayDirection);
    float safeDenominator = abs(denominator) > 1e-7
        ? denominator : (denominator < 0.0 ? -1e-7 : 1e-7);
    float distance = dot(planeNormal, planePoint - rayOrigin)
        / safeDenominator;
    return rayOrigin + rayDirection * distance;
}

// Exact primary-ray footprint. Neighbouring camera rays are intersected with
// the tangent plane at the hit, then transformed by the triangle's dUV/dP
// Jacobian. The anisotropic sampler can therefore preserve the short axis of a
// grazing footprint instead of turning its long axis into an isotropic mip.
RtTextureFootprint rtPrimaryTextureFootprint(vec3 hitPosition, vec3 geometryNormal,
        vec3 gradientU, vec3 gradientV, vec2 pixel, vec2 launchSize,
        vec3 corner0, vec3 corner1, vec3 corner2, vec3 corner3,
        mat4 viewInverse, vec2 jitter) {
    vec3 rayOrigin = viewInverse[3].xyz;
    vec3 directionX = rtCameraRayDirection(pixel + jitter + vec2(1.0, 0.0),
        launchSize, corner0, corner1, corner2, corner3, viewInverse);
    vec3 directionY = rtCameraRayDirection(pixel + jitter + vec2(0.0, 1.0),
        launchSize, corner0, corner1, corner2, corner3, viewInverse);
    vec3 deltaX = rtIntersectDifferentialPlane(rayOrigin, directionX,
        hitPosition, geometryNormal) - hitPosition;
    vec3 deltaY = rtIntersectDifferentialPlane(rayOrigin, directionY,
        hitPosition, geometryNormal) - hitPosition;

    RtTextureFootprint result;
    result.dx = vec2(dot(gradientU, deltaX), dot(gradientV, deltaX));
    result.dy = vec2(dot(gradientU, deltaY), dot(gradientV, deltaY));
    return result;
}

// Secondary rays need propagated ray differentials to reconstruct an exact
// ellipse. The current payload does not carry them, so use a finite-anisotropy
// ray-cone footprint. Unlike the old 1/|N.V| isotropic LOD this does not blur
// both axes by the grazing-angle major axis, and it contains no bounce-count
// multiplier unrelated to the actual path.
RtTextureFootprint rtSecondaryTextureFootprint(float coneWidth, vec3 rayDirection,
        vec3 geometryNormal, vec3 tangent, vec3 gradientU,
        vec3 gradientV) {
    float minorWorld = max(coneWidth, 0.0);
    float cosine = max(abs(dot(rayDirection, geometryNormal)), 1e-4);
    float majorWorld = minorWorld / cosine;
    vec3 minorDirection = cross(rayDirection, geometryNormal);
    if (dot(minorDirection, minorDirection) < 1e-12)
        minorDirection = tangent;
    minorDirection = normalize(minorDirection);
    vec3 majorDirection = normalize(cross(geometryNormal, minorDirection));
    vec3 deltaMinor = minorDirection * minorWorld;
    vec3 deltaMajor = majorDirection * majorWorld;

    RtTextureFootprint result;
    result.dx = vec2(dot(gradientU, deltaMinor),
        dot(gradientV, deltaMinor));
    result.dy = vec2(dot(gradientU, deltaMajor),
        dot(gradientV, deltaMajor));
    return result;
}

#endif // RT_MIPMAP_GLSL
