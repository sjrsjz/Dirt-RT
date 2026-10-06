#ifndef MAXENT_GATE_DENOISER_CONSTANTS_GLSL
#define MAXENT_GATE_DENOISER_CONSTANTS_GLSL

// REBLUR's g_Special8 radius distribution is 1 / 1 / 2. Halve the former
// 25.2-pixel base radius to keep the eight-tap stages closer to geometry edges.
const float MAXENT_GATE_BASE_RADIUS_PIXELS = 12.6;

// Recursive constant-correlation closures fitted to homogeneous unit-noise
// variance using production GPU taps, integer snapping and pixel/frame/stage
// rotations. Adaptive rejection remains a structural approximation.
// Reproduce with tools/estimate_gate_pass_correlations.py.
const float MAXENT_GATE_PRE_OVERLAP_CORRELATION = 0.0;
const float MAXENT_GATE_BLUR_OVERLAP_CORRELATION = 0.01352586;
const float MAXENT_GATE_POST_OVERLAP_CORRELATION = 0.02282708;

#endif // MAXENT_GATE_DENOISER_CONSTANTS_GLSL
