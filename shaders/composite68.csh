#version 430 core
#define DENOISER_SPATIAL_PHI_LUMINANCE MAXENT_SPATIAL_SPECULAR_LIGHT_FIELD_SENSITIVITY
#define MAXENT_GATE_STAGE 2
#include "/post/denoiser/reflection/gate_pass.glsl"
