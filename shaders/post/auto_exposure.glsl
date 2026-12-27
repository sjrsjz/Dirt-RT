#version 430 core

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
const ivec3 workGroups = ivec3(1, 1, 1);

#include "/lib/buffers/frame_data.glsl"
#include "/lib/common.glsl"
#include "/lib/settings.glsl"
#include "/lib/constants.glsl"
#include "/lib/atmosphere/sun.glsl"
#include "/lib/post_processing/bloom_reconstruction.glsl"
#include "/lib/post_processing/tonemap.glsl"
#include "/lib/debug/view_ids.glsl"

uniform int frameCounter;
uniform float frameTimeCounter;
uniform float rainStrength;
uniform float wetness;
uniform float viewWidth;
uniform float viewHeight;
uniform vec3 sunPosition;
uniform mat4 gbufferModelViewInverse;

const int NUM_SAMPLES = 128;

// 曝光曲线: f(x) = ln(k + e^x) - ln(1 + k)
// 应用于 tonemap 之前作为暗部压缩
#include "/lib/post_processing/exposure_response.glsl"

float exposureBloomLuma(vec2 uv) {
    ivec2 size = textureSize(bloomAtlas_Sampler, 0);
    vec2 texel = uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(texel));
    ivec2 last = size - 1;
    ivec2 lo = clamp(base, ivec2(0), last);
    ivec2 hi = clamp(base + 1, ivec2(0), last);
    vec2 fraction = fract(texel);

    // Recreate the four pixel values the old linear exposure sampler used.
    // Meter against the original nine-level reconstruction at these points.
    vec3 row0 = mix(reconstructBloomAtPixel(lo, size),
        reconstructBloomAtPixel(ivec2(hi.x, lo.y), size), fraction.x);
    vec3 row1 = mix(reconstructBloomAtPixel(ivec2(lo.x, hi.y), size),
        reconstructBloomAtPixel(hi, size), fraction.x);
    return luma(mix(row0, row1, fraction.y));
}

// One sample per invocation; two balanced reductions replace the serial
// texture loop and its invocation-local 128-element array.
shared vec2 exposureReduction[NUM_SAMPLES];

vec2 exposureReduce(vec2 value) {
    uint lane = gl_LocalInvocationIndex;
    exposureReduction[lane] = value;
    barrier();
    for (uint stride = uint(NUM_SAMPLES) / 2u; stride > 0u; stride >>= 1u) {
        if (lane < stride)
            exposureReduction[lane] += exposureReduction[lane + stride];
        barrier();
    }
    return exposureReduction[0];
}

void main() {
    uint lane = gl_LocalInvocationIndex;
    float i = float(lane);
    float theta = 2.3999632 * i;
    float radius = sqrt((i + 0.5) / float(NUM_SAMPLES));
    vec2 uv = vec2(0.5) + vec2(cos(theta), sin(theta)) * radius * 0.45;
    #if DEBUG_VIEW_VARIANCE_DIAGNOSTIC
    float logLuma = log2(1e-10);
    #else
    float logLuma = log2(max(exposureBloomLuma(uv), 1e-10));
    #endif
    vec2 moments = exposureReduce(vec2(logLuma, logLuma * logLuma)) / float(NUM_SAMPLES);
    float mean = moments.x;
    // A negative second central moment is roundoff, not positive variance.
    float variance = max(moments.y - mean * mean, 1e-4);
    float tolerance = max(float(AUTO_EXPOSURE_OUTLIER_TOLERANCE), 1e-4);
    float delta = logLuma - mean;
    float weight = exp2(-delta * delta * (LOG2_E / (tolerance * variance)));
    // All lanes must finish reading the first reduction before reusing it.
    barrier();
    vec2 weighted = exposureReduce(vec2(logLuma * weight, weight));
    if (lane != 0u) return;
    float final_log_luma = weighted.x / max(weighted.y, 1e-5);

    // --- Delta time & state updates ---
    dTime_global = max(frameTimeCounter - time_global, 0.0);
    time_global = frameTimeCounter;
    float mix0 = exp2(-0.09016844 * dTime_global);
    rainStrength_global = rainStrength;
    wetStrength_global = mix(rainStrength, wetStrength_global, mix0);
    wetness_global = mix(wetness, wetness_global, mix0);
    resolution_global = uvec2(viewWidth, viewHeight);

    float currentLuma = exp2(final_log_luma);

    // Pupil aperture is only the fast optical component of adaptation. It must
    // not clamp total exposure: doing that with a 2 mm lower limit forces a
    // 0.25x exposure floor and makes a clear outdoor scene about 20x brighter
    // than the previous 0.0125x safety floor. The slower neural component
    // supplies the remaining range while pupil limits still affect transients.
    const float MIN_TOTAL_EXPOSURE = 1.25e-2;
    const float MAX_TOTAL_EXPOSURE = 10.0;
    float targetExposure = clamp(
        calculateExposure(currentLuma),
        MIN_TOTAL_EXPOSURE,
        MAX_TOTAL_EXPOSURE);
    float targetPupilExposure = calculatePupilExposure(currentLuma);
    float targetNeuralExposure = targetExposure / max(targetPupilExposure, 1e-20);

    if (frameCounter <= 1) {
        pupilExposure = targetPupilExposure;
        neuralExposure = targetNeuralExposure;
    } else {
        pupilExposure = ensurePositive(pupilExposure, targetPupilExposure);
        neuralExposure = ensurePositive(neuralExposure, targetNeuralExposure);
        float pupilSpeed = (targetPupilExposure < pupilExposure) ? 6.0 : 1.5;
        float neuralSpeed = (targetNeuralExposure < neuralExposure) ? 1.2 : 0.35;
        pupilExposure = adaptExposureState(
            pupilExposure, targetPupilExposure, pupilSpeed);
        neuralExposure = adaptExposureState(
            neuralExposure, targetNeuralExposure, neuralSpeed);
    }
    // Save the exposure actually used by this frame's TAA before updating for next frame.
    prevAvgExposure = avgExposure;
    avgExposure = clamp(
        pupilExposure * neuralExposure,
        MIN_TOTAL_EXPOSURE,
        MAX_TOTAL_EXPOSURE);
    div_avgExposure = 1.0 / avgExposure;

    // --- Save camera matrices ---
    prevRaytracingCamPos = camPos;     // 光线追踪相机 (供下一帧时域 cameraDelta)
    // 从视空间转为世界空间的太阳方向 (供下一帧时域 sunDir)
    lightDir_global = worldSunDirection(sunPosition, gbufferModelViewInverse);
}
