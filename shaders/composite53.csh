#version 430 core
#define DENOISER_SPATIAL_PHI_LUMINANCE MAXENT_SPATIAL_DIFFUSE_LIGHT_FIELD_SENSITIVITY
#define MAXENT_GATE_STAGE 2
#include "/post/denoiser/diffuse/gate_pass.glsl"
