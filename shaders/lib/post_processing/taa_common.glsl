#ifndef POST_PROCESSING_TAA_COMMON_GLSL
#define POST_PROCESSING_TAA_COMMON_GLSL

// Reversible exposure-normalized log-luminance compression for TAA working space.
// Compresses HDR highlights monotonically without saturating near 1.0 in FP16,
// preserving full dynamic range for downstream Bloom and HDR Mod output.
vec3 taaCompress(vec3 linearHdr, float exposure) {
    vec3 x = max(linearHdr, vec3(0.0)) * max(exposure, 1e-6);
    float l = dot(x, vec3(0.2126, 0.7152, 0.0722));
    float scale = l > 1e-4 ? log(1.0 + l) / l : 1.0 - 0.5 * l;
    return x * scale;
}

vec3 taaDecompress(vec3 compressed, float exposure) {
    vec3 c = max(compressed, vec3(0.0));
    float l = min(dot(c, vec3(0.2126, 0.7152, 0.0722)), 11.0);
    float scale = l > 1e-4 ? (exp(l) - 1.0) / l : 1.0 + 0.5 * l;
    return c * (scale / max(exposure, 1e-6));
}

vec3 taaRgbToYCoCg(vec3 c) {
    return vec3(
        0.25 * c.r + 0.5 * c.g + 0.25 * c.b,
        0.5 * c.r - 0.5 * c.b,
        -0.25 * c.r + 0.5 * c.g - 0.25 * c.b
    );
}

vec3 taaYCoCgToRgb(vec3 ycc) {
    float tmp = ycc.x - ycc.z;
    return vec3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y);
}

vec4 taaCatmullRomWeights(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return vec4(
        -0.5 * t3 + t2 - 0.5 * t,
         1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
         0.5 * t3 - 0.5 * t2
    );
}

// Five-tap Catmull-Rom bicubic history lookup using hardware bilinear taps
// (omitting the four tiny corner lobes and normalizing the remaining weight sum).
vec4 taaSampleHistoryCatmullRom5(sampler2D historySampler, vec2 uv, vec2 res, vec2 invRes) {
    vec2 texPos = uv * res;
    vec2 centerPos = floor(texPos - 0.5) + 0.5;
    vec2 f = texPos - centerPos;
    vec4 wx = taaCatmullRomWeights(f.x);
    vec4 wy = taaCatmullRomWeights(f.y);

    vec2 w12 = vec2(wx.y + wx.z, wy.y + wy.z);
    vec2 offset12 = vec2(wx.z, wy.z) / max(w12, vec2(1e-6));

    vec2 tc0 = clamp((centerPos - 1.0) * invRes, vec2(0.5) * invRes, vec2(1.0) - vec2(0.5) * invRes);
    vec2 tc12 = clamp((centerPos + offset12) * invRes, vec2(0.5) * invRes, vec2(1.0) - vec2(0.5) * invRes);
    vec2 tc3 = clamp((centerPos + 2.0) * invRes, vec2(0.5) * invRes, vec2(1.0) - vec2(0.5) * invRes);

    float wTop = w12.x * wy.x;
    float wLeft = wx.x * w12.y;
    float wCenter = w12.x * w12.y;
    float wRight = wx.w * w12.y;
    float wBottom = w12.x * wy.w;
    float wSum = wTop + wLeft + wCenter + wRight + wBottom;

    vec4 result =
        textureLod(historySampler, vec2(tc12.x, tc0.y), 0.0) * wTop +
        textureLod(historySampler, vec2(tc0.x, tc12.y), 0.0) * wLeft +
        textureLod(historySampler, vec2(tc12.x, tc12.y), 0.0) * wCenter +
        textureLod(historySampler, vec2(tc3.x, tc12.y), 0.0) * wRight +
        textureLod(historySampler, vec2(tc12.x, tc3.y), 0.0) * wBottom;
    return result / max(wSum, 1e-6);
}

// Clip history toward box center along the connecting ray (exact AABB intersection).
vec3 taaClipAabb(vec3 aabbMin, vec3 aabbMax, vec3 center, vec3 history) {
    vec3 halfExtent = max(0.5 * (aabbMax - aabbMin), vec3(1e-6));
    vec3 boxCenter = 0.5 * (aabbMin + aabbMax);
    vec3 origin = clamp(center, aabbMin, aabbMax);
    vec3 dir = history - origin;
    vec3 offset = history - boxCenter;
    vec3 ratio = abs(offset) / halfExtent;
    float maxRatio = max(ratio.x, max(ratio.y, ratio.z));
    if (maxRatio <= 1.0) return history;

    // Intersect ray (origin + t * dir) with [aabbMin, aabbMax].
    vec3 invDir = 1.0 / mix(dir, vec3(1.0), lessThan(abs(dir), vec3(1e-7)));
    vec3 t0 = (aabbMin - origin) * invDir;
    vec3 t1 = (aabbMax - origin) * invDir;
    vec3 tFar = max(t0, t1);
    float tHit = min(min(tFar.x, tFar.y), tFar.z);
    return origin + dir * clamp(tHit, 0.0, 1.0);
}

// Lightweight 5-tap contrast-adaptive sharpening in log-luma compressed space.
// Attenuates automatically on high-contrast edges and HDR highlights (>1.0)
// to prevent halos and ringing.
vec3 taaApplyCas(sampler2D taaSampler, ivec2 pix, ivec2 size, float strength) {
    vec3 c = max(texelFetch(taaSampler, pix, 0).rgb, vec3(0.0));
    if (strength <= 1e-4) return c;

    ivec2 last = size - 1;
    vec3 n = max(texelFetch(taaSampler, clamp(pix + ivec2(0, 1), ivec2(0), last), 0).rgb, vec3(0.0));
    vec3 s = max(texelFetch(taaSampler, clamp(pix + ivec2(0, -1), ivec2(0), last), 0).rgb, vec3(0.0));
    vec3 e = max(texelFetch(taaSampler, clamp(pix + ivec2(1, 0), ivec2(0), last), 0).rgb, vec3(0.0));
    vec3 w = max(texelFetch(taaSampler, clamp(pix + ivec2(-1, 0), ivec2(0), last), 0).rgb, vec3(0.0));

    const vec3 lumaW = vec3(0.2126, 0.7152, 0.0722);
    float lc = dot(c, lumaW);
    float ln = dot(n, lumaW);
    float ls = dot(s, lumaW);
    float le = dot(e, lumaW);
    float lw = dot(w, lumaW);

    float minL = min(lc, min(min(ln, ls), min(le, lw)));
    float maxL = max(lc, max(max(ln, ls), max(le, lw)));
    float softCeiling = max(maxL, 1.0);
    float headroom = min(minL, softCeiling - maxL) / max(softCeiling, 1e-4);
    float weight = -sqrt(clamp(headroom, 0.0, 1.0)) * mix(0.0, 0.20, clamp(strength, 0.0, 1.0));

    vec3 result = (c + weight * (n + s + e + w)) / (1.0 + 4.0 * weight);
    return max(result, vec3(0.0));
}

#endif // POST_PROCESSING_TAA_COMMON_GLSL
