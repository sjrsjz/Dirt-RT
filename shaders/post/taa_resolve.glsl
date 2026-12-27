#version 430 core

// ===========================================================================
// Post-Process Temporal Anti-Aliasing (composite82.csh)
// ===========================================================================
// Runs on pure RT HDR (colortex0) right after composite_lighting.glsl and
// before raster overlay compositing (composite82.fsh), bloom (composite90..94),
// and final tonemapping (composite98.fsh).
// ===========================================================================

layout(local_size_x = 16, local_size_y = 16) in;

#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/constants.glsl"
#include "/lib/debug/view_ids.glsl"
#include "/lib/post_processing/taa_common.glsl"

uniform sampler2D colortex0;
uniform sampler2D taaHistoryA_Sampler;
uniform sampler2D taaHistoryB_Sampler;
layout(rgba16f) uniform writeonly image2D taaHistoryA;
layout(rgba16f) uniform writeonly image2D taaHistoryB;

#if TAA_ENABLED && DEBUG_VIEW == DEBUG_VIEW_OUTPUT_COMPOSITE

// 16x16 workgroup + 2-pixel halo on each side for 4x4 unjitter reconstruction.
shared vec3 tileYCoCg[20][20];
shared vec4 sharedUnjitterWX;
shared vec4 sharedUnjitterWY;
shared ivec2 sharedUnjitterBaseOffset;
shared float sharedGaussDist2[9];

vec3 loadCompressedYCoCg(ivec2 coord, ivec2 last, float exposure) {
    vec3 hdr = texelFetch(colortex0, clamp(coord, ivec2(0), last), 0).rgb;
    if (any(isnan(hdr)) || any(isinf(hdr))) hdr = vec3(0.0);
    return taaRgbToYCoCg(taaCompress(hdr, exposure));
}

void main() {
    ivec2 size = ivec2(resolution_global);
    ivec2 last = max(size - 1, ivec2(0));
    ivec2 groupOrigin = ivec2(gl_WorkGroupID.xy) * 16;
    ivec2 pix = ivec2(gl_GlobalInvocationID.xy);
    uint lane = gl_LocalInvocationIndex;

    float curExposure = max(avgExposure, 1e-4);

    // Cooperative load of 20x20 = 400 texels using 256 threads.
    for (uint idx = lane; idx < 400u; idx += 256u) {
        ivec2 localXY = ivec2(idx % 20u, idx / 20u);
        tileYCoCg[localXY.y][localXY.x] =
            loadCompressedYCoCg(groupOrigin + localXY - 2, last, curExposure);
    }

    if (lane == 0u) {
        vec2 jCur = rtTaaJitterCur;
        // Sample at (localPos - jCur) to align jittered grid back to unjittered center.
        vec2 shifted = -jCur;
        vec2 baseF = floor(shifted);
        vec2 frac = shifted - baseF;
        sharedUnjitterBaseOffset = ivec2(baseF);
        sharedUnjitterWX = taaCatmullRomWeights(frac.x);
        sharedUnjitterWY = taaCatmullRomWeights(frac.y);

        // Squared distance of each 3x3 jittered neighbor from the unjittered center.
        for (int i = 0; i < 9; ++i) {
            vec2 off = vec2(float(i % 3) - 1.0, float(i / 3) - 1.0) + jCur;
            sharedGaussDist2[i] = dot(off, off);
        }
    }
    barrier();

    if (any(greaterThanEqual(pix, size))) return;

    ivec2 localPos = ivec2(gl_LocalInvocationID.xy) + 2;
    vec2 res = vec2(size);
    vec2 invRes = 1.0 / res;

    // 1. Jitter-aware 3x3 neighborhood moments & tight min/max in YCoCg.
    vec3 aabbMin = vec3(1e30);
    vec3 aabbMax = vec3(-1e30);
    vec3 m1 = vec3(0.0);
    vec3 m2 = vec3(0.0);
    float wSum = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec3 s = tileYCoCg[localPos.y + j][localPos.x + i];
            aabbMin = min(aabbMin, s);
            aabbMax = max(aabbMax, s);
            float w = exp(-2.25 * sharedGaussDist2[(j + 1) * 3 + (i + 1)]);
            m1 += s * w;
            m2 += s * s * w;
            wSum += w;
        }
    }
    vec3 mean = m1 / max(wSum, 1e-6);
    vec3 variance = max(m2 / max(wSum, 1e-6) - mean * mean, vec3(0.0));
    vec3 stddev = sqrt(variance);

    // 2. 4x4 Catmull-Rom unjittered current reconstruction, clamped to 3x3 AABB
    //    so negative lobes cannot introduce ringing or negative energy.
    ivec2 basePos = localPos + sharedUnjitterBaseOffset;
    vec3 currYCoCg = vec3(0.0);
    for (int j = 0; j < 4; ++j) {
        vec3 row = vec3(0.0);
        ivec2 rowPos = ivec2(basePos.x - 1, basePos.y + j - 1);
        row += tileYCoCg[rowPos.y][rowPos.x + 0] * sharedUnjitterWX.x;
        row += tileYCoCg[rowPos.y][rowPos.x + 1] * sharedUnjitterWX.y;
        row += tileYCoCg[rowPos.y][rowPos.x + 2] * sharedUnjitterWX.z;
        row += tileYCoCg[rowPos.y][rowPos.x + 3] * sharedUnjitterWX.w;
        currYCoCg += row * sharedUnjitterWY[j];
    }
    currYCoCg = clamp(currYCoCg, aabbMin, aabbMax);
    vec3 currComp = max(taaYCoCgToRgb(currYCoCg), vec3(0.0));

    // 3. 3x3 closest-depth velocity dilation using exact RT primary depth & motion.
    ivec2 bestPix = pix;
    float bestDist = 1e30;
    bool hasSurface = false;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            ivec2 q = clamp(pix + ivec2(i, j), ivec2(0), last);
            float d = readPrimaryDistance(uvec2(q));
            if (d >= 0.0 && !isinf(d) && d < bestDist) {
                bestDist = d;
                bestPix = q;
                hasSurface = true;
            }
        }
    }

    vec3 camDelta = camPos - prevRaytracingCamPos;
    vec4 prevClip;
    vec2 motionAnchor;
    if (hasSurface) {
        vec3 surfMotion;
        float motionValid;
        readSurfaceMotion(uvec2(bestPix), surfMotion, motionValid);
        vec3 relPos = reconstructPrimaryRay(uvec2(bestPix)) * bestDist;
        vec3 prevRelPos = relPos + camDelta - (motionValid >= 0.5 ? surfMotion : vec3(0.0));
        prevClip = rtPrevViewProjection * vec4(prevRelPos, 1.0);
        motionAnchor = vec2(bestPix) + 0.5;
    } else {
        vec3 skyRay = reconstructPrimaryRay(uvec2(pix));
        prevClip = rtPrevViewProjection * vec4(skyRay, 0.0);
        motionAnchor = vec2(pix) + 0.5;
    }

    bool validHistory = frame_id > 1 && prevAvgExposure > 0.0
        && dot(camDelta, camDelta) < 256.0
        && prevClip.w > 1e-6 && !any(isnan(prevClip)) && !any(isinf(prevClip));

    vec2 historyUv = (vec2(pix) + 0.5) * invRes;
    float pixelSpeed = 0.0;
    if (validHistory) {
        vec2 prevUvJittered = prevClip.xy / prevClip.w * 0.5 + 0.5;
        vec2 deltaUv = (prevUvJittered + rtTaaJitterPrev * invRes)
            - (motionAnchor + rtTaaJitterCur) * invRes;
        // Suppress tiny FP32 matrix roundoff so stationary cameras hit exact texel centers.
        vec2 deltaPx = deltaUv * res;
        if (all(lessThanEqual(abs(deltaPx), vec2(2e-4)))) {
            deltaUv = vec2(0.0);
            deltaPx = vec2(0.0);
        }
        historyUv = (vec2(pix) + 0.5) * invRes + deltaUv;
        pixelSpeed = length(deltaPx);
        validHistory = all(greaterThanEqual(historyUv, vec2(0.0)))
            && all(lessThanEqual(historyUv, vec2(1.0)));
    }

    bool writeA = (uint(frame_id) & 1u) == 0u;
    vec3 resolvedComp = currComp;
    float accum = 1.0;

    if (validHistory) {
        vec4 prevSample = writeA
            ? taaSampleHistoryCatmullRom5(taaHistoryB_Sampler, historyUv, res, invRes)
            : taaSampleHistoryCatmullRom5(taaHistoryA_Sampler, historyUv, res, invRes);
        vec3 prevComp = max(prevSample.rgb, vec3(0.0));
        float prevAccum = max(prevSample.a, 0.0);

        if (!any(isnan(prevComp)) && !any(isinf(prevComp)) && prevAccum > 0.0) {
            // Re-expose history seamlessly when auto-exposure adapts between frames.
            if (abs(prevAvgExposure - curExposure) > 1e-5 * curExposure) {
                prevComp = taaCompress(taaDecompress(prevComp, prevAvgExposure), curExposure);
            }

            vec3 prevYCoCg = taaRgbToYCoCg(prevComp);
            // Relax variance box when stationary for full sub-pixel AA; tighten under motion.
            float motionT = smoothstep(0.05, 2.0, pixelSpeed);
            float gamma = mix(1.5, 0.9, motionT);
            vec3 varMin = clamp(mean - stddev * gamma, aabbMin, currYCoCg);
            vec3 varMax = clamp(mean + stddev * gamma, currYCoCg, aabbMax);
            vec3 clippedYCoCg = taaClipAabb(varMin, varMax, mean, prevYCoCg);
            vec3 clippedComp = max(taaYCoCgToRgb(clippedYCoCg), vec3(0.0));

            // Attenuate history length on large clips (disocclusion or sudden lighting step).
            float clipLumaDiff = abs(clippedYCoCg.x - prevYCoCg.x);
            float clipReset = smoothstep(0.05, 0.40, clipLumaDiff);

            float maxAccum = mix(16.0, 6.0, motionT);
            accum = min(prevAccum * (1.0 - 0.75 * clipReset) + 1.0, maxAccum);
            float alpha = clamp(1.0 / max(accum, 1.0), 1.0 / 16.0, 1.0);
            resolvedComp = mix(clippedComp, currComp, alpha);
        }
    }

    vec4 outData = vec4(clamp(resolvedComp, vec3(0.0), vec3(65504.0)), accum);
    if (writeA) imageStore(taaHistoryA, pix, outData);
    else imageStore(taaHistoryB, pix, outData);
}

#else

void main() {
    // Bypassed when TAA is disabled or a diagnostic debug view is active.
}

#endif
