#ifndef MAXENT_GATE_DENOISER_CONSTANTS_GLSL
#define MAXENT_GATE_DENOISER_CONSTANTS_GLSL

// Four separable nine-tap passes: H(1), V(1), H(4), V(4).
// The dense kernel is the convolution of two four-tap boxes and one
// three-tap box: [1,3,6,9,10,9,6,3,1]/48. Its four residue classes have
// equal total weight, so the wide pair cannot introduce a sampling comb.
// Combined support is +/-20 pixels with RMS radius 10.376 pixels.
const int MAXENT_GATE_WIDE_STRIDE_PIXELS = 4;

// Recursive constant-correlation closure for homogeneous unit raw noise.
// Orthogonal first passes have disjoint raw-row support. Repeated axes need
// the overlap of the dense kernel at the four-pixel stride.
// Adaptive geometry/light rejection remains a structural approximation.
// Reproduce with tools/estimate_gate_pass_correlations.py.
const float MAXENT_GATE_OVERLAP_CORRELATION[4] = float[](
    0.0, 0.0, 0.1059452438, 0.1059452438);

#endif // MAXENT_GATE_DENOISER_CONSTANTS_GLSL
