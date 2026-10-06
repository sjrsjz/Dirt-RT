#version 430 core
#define DENOISER_SPATIAL_PHI_LUMINANCE MAXENT_SPATIAL_SPECULAR_LIGHT_FIELD_SENSITIVITY
#define MAXENT_RESULT_STEP 32
#include "/post/denoiser/reflection/result_pass.glsl"
