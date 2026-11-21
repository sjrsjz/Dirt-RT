// Scene and lighting buffer interfaces.

#include "/lib/common/pack_half.glsl"
#include "/lib/buffers/addr.glsl"
#include "/denoiser/debug/debug_buffer.glsl"
#include "/lib/buffers/gbuffer.glsl"
#include "/denoiser/buffers/diffuse_buffer.glsl"
#include "/lib/buffers/psr_buffer.glsl"
#include "/denoiser/buffers/specular_buffer.glsl"
#include "/lib/lighting/maxent_encode.glsl"
