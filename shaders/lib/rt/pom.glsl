#ifndef POM_GLSL
#define POM_GLSL

// ===========================================================================
// Discrete Texel-Grid 2D DDA Parallax Occlusion Mapping (POM)
// ===========================================================================
// Minecraft PBR height maps are discrete pixel-art grids rather than smooth
// continuous height fields. Marching exact texel boundaries with 2D Amanatides
// & Woo DDA uses single integer texelFetch calls, exits in 1 fetch on flat
// top-height surfaces, requires zero binary-search refinement, and recovers
// exact vertical side-wall normals on extruded relief edges.
// ===========================================================================

#ifndef POM_STEPS
#define POM_STEPS 32
#endif
#ifndef POM_DEPTH
#define POM_DEPTH 0.25
#endif

vec2 pom_getTexCoord(vec2 coord, vec4 atlas) {
    return atlas.xy + fract(coord) * atlas.zw;
}

// ===========================================================================
// Main entry point: computeParallaxUV
//
// Parameters:
//   heightTex    — LabPBR normal texture with height in .a channel [0, 1]
//   localUV      — fragment UV in local sprite space [0, 1]
//   atlasBox     — {origin.x, origin.y, width, height} in atlas space
//   viewDir      — world-space incoming ray direction (camera -> surface)
//   tbn          — tangent-to-world matrix
//   mipLevel     — texture LOD
//   hitSideWall  — [out] true if the ray struck a vertical texel side wall
//   sideNormalXY — [out] tangent-space XY normal of the struck side wall
//
// Returns: global atlas UV after discrete 2D DDA POM displacement.
// ===========================================================================
vec2 computeParallaxUV(
    sampler2D heightTex,
    vec2 localUV,
    vec4 atlasBox,
    vec3 viewDir,
    mat3 tbn,
    float mipLevel,
    out bool hitSideWall,
    out vec2 sideNormalXY
) {
    hitSideWall = false;
    sideNormalXY = vec2(0.0);

    vec3 V = normalize(transpose(tbn) * viewDir);
    if (V.z >= -1e-4) {
        return pom_getTexCoord(localUV, atlasBox);
    }

    ivec2 baseAtlasSize = textureSize(heightTex, 0);
    ivec2 baseSpriteSize = max(ivec2(round(atlasBox.zw * vec2(baseAtlasSize))), ivec2(1));
    int maxMip = findMSB(min(baseSpriteSize.x, baseSpriteSize.y));
    int fetchMip = clamp(int(floor(mipLevel + 0.5)), 0, maxMip);

    vec2 mipRes = vec2(textureSize(heightTex, fetchMip));
    ivec2 spriteOrigin = ivec2(round(atlasBox.xy * mipRes));
    ivec2 spriteSize = max(ivec2(round(atlasBox.zw * mipRes)), ivec2(1));
    if (spriteSize.x <= 1 && spriteSize.y <= 1) {
        return pom_getTexCoord(localUV, atlasBox);
    }

    vec2 wrappedLocal = fract(localUV);
    vec2 pos = wrappedLocal * vec2(spriteSize);
    ivec2 cell = clamp(ivec2(floor(pos)), ivec2(0), spriteSize - ivec2(1));

    // Fast exit: flat top-height texels terminate in 1 texelFetch.
    float h = texelFetch(heightTex, spriteOrigin + cell, fetchMip).a;
    if (h >= 1.0 - 1e-4) {
        return atlasBox.xy + wrappedLocal * atlasBox.zw;
    }

    // Ray displacement in texel units across a full [1 -> 0] normalized depth drop.
    vec2 rayTexel = (V.xy * (POM_DEPTH / -V.z)) * vec2(spriteSize);
    ivec2 stepDir = ivec2(rayTexel.x >= 0.0 ? 1 : -1, rayTexel.y >= 0.0 ? 1 : -1);
    vec2 absRay = abs(rayTexel);
    vec2 tDelta = vec2(
        absRay.x > 1e-8 ? 1.0 / absRay.x : 1e20,
        absRay.y > 1e-8 ? 1.0 / absRay.y : 1e20);
    vec2 nextBoundary = vec2(
        rayTexel.x >= 0.0 ? float(cell.x + 1) - pos.x : pos.x - float(cell.x),
        rayTexel.y >= 0.0 ? float(cell.y + 1) - pos.y : pos.y - float(cell.y));
    vec2 tMax = nextBoundary * tDelta;

    int maxSteps = max(POM_STEPS >> min(fetchMip, 3), 4);
    float tEnter = 0.0;
    vec2 hitPos = pos;

    for (int i = 0; i < maxSteps; ++i) {
        float tExit = min(min(tMax.x, tMax.y), 1.0);
        float zExit = 1.0 - tExit;

        // Top-face intersection inside the current texel cell.
        if (h >= zExit) {
            float tHit = clamp(1.0 - h, tEnter, tExit);
            hitPos = pos + tHit * rayTexel;
            return pom_getTexCoord(hitPos / vec2(spriteSize), atlasBox);
        }
        if (tExit >= 1.0) {
            hitPos = pos + rayTexel;
            return pom_getTexCoord(hitPos / vec2(spriteSize), atlasBox);
        }

        // Advance to the adjacent texel across the nearer grid boundary.
        bool stepX = tMax.x < tMax.y;
        if (stepX) {
            cell.x += stepDir.x;
            if (cell.x < 0) cell.x = spriteSize.x - 1;
            else if (cell.x >= spriteSize.x) cell.x = 0;
            tMax.x += tDelta.x;
        } else {
            cell.y += stepDir.y;
            if (cell.y < 0) cell.y = spriteSize.y - 1;
            else if (cell.y >= spriteSize.y) cell.y = 0;
            tMax.y += tDelta.y;
        }
        tEnter = tExit;

        h = texelFetch(heightTex, spriteOrigin + cell, fetchMip).a;
        if (h >= 1.0 - tEnter) {
            // Vertical side-wall intersection at the entered texel boundary.
            // Nudge slightly inside the entered cell so albedo/specular sample it cleanly.
            vec2 nudge = stepX ? vec2(float(stepDir.x) * 1e-3, 0.0)
                : vec2(0.0, float(stepDir.y) * 1e-3);
            hitPos = pos + tEnter * rayTexel + nudge;
            hitSideWall = true;
            // Keep a tiny positive tangent-space Z (~0.045) so dot(N, Ng) stays > 0.
            sideNormalXY = stepX ? vec2(-float(stepDir.x) * 0.999, 0.0)
                : vec2(0.0, -float(stepDir.y) * 0.999);
            return pom_getTexCoord(hitPos / vec2(spriteSize), atlasBox);
        }
    }

    hitPos = pos + tEnter * rayTexel;
    return pom_getTexCoord(hitPos / vec2(spriteSize), atlasBox);
}

#endif // POM_GLSL
