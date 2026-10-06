#version 430 core
#define DENOISER_SPATIAL_PHI_LUMINANCE MAXENT_SPATIAL_SPECULAR_LIGHT_FIELD_SENSITIVITY
#define MAXENT_GATE_STAGE 1
#define MAXENT_GATE_RADIUS_SCALE 1.0
#include "/post/denoiser/reflection/gate_pass.glsl"
