#ifndef MAXENT_DENOISER_INTERNAL_CONSTANTS_GLSL
#define MAXENT_DENOISER_INTERNAL_CONSTANTS_GLSL

// Fixed denoiser model and scheduling constants. These are not shader-pack options: changing them alters the
// estimator or provisional pipeline and therefore requires code-level validation.
// Historical calibration inputs, retained for reproducing the old scripts.
// The estimator-variance runtime no longer applies these rejection multipliers.
const float MAXENT_SPATIAL_REJECTION_CONFIDENCE_STEP_1 = 1.00000000;
const float MAXENT_SPATIAL_REJECTION_CONFIDENCE_STEP_2 = 2.88235658;
const float MAXENT_SPATIAL_REJECTION_CONFIDENCE_STEP_4 = 6.23648076;
const float MAXENT_SPATIAL_REJECTION_CONFIDENCE_STEP_8 = 12.61065131;
const float MAXENT_SPATIAL_REJECTION_CONFIDENCE_STEP_16 = 25.90473642;
const float MAXENT_SPATIAL_REJECTION_CONFIDENCE_STEP_32 = 52.46326890;

// Surface/virtual histories overlap: use this correlation for estimator variance
// and for the separately maintained raw-moment Kish count.
const float MAXENT_SPECULAR_BRANCH_CORRELATION = 1.0;

#endif // MAXENT_DENOISER_INTERNAL_CONSTANTS_GLSL
