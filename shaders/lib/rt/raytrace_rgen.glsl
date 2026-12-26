// #version 460 core is declared by each enclosing rayN.rgen entry. ray0 owns
// primary visibility, ray1..ray3 own continuations, and ray7 adds primary DI.
// This orchestration file is never compiled alone.
#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
#extension GL_EXT_ray_tracing : enable
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_ARB_shader_texture_lod : enable
#extension GL_EXT_scalar_block_layout : require


#include "/lib/rt/payload.glsl"
#include "/lib/rt/volume_extinction.glsl"
#include "/lib/rt/hit_footprint.glsl"
// constants.glsl includes settings.glsl — must precede pom.glsl for option overrides
#include "/lib/constants.glsl"
#include "/lib/rt/pom.glsl"
#include "/lib/rt/mipmap.glsl"
#include "/lib/sky.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/rt/camera_state.glsl"
#include "/denoiser/history/diffuse_reprojection.glsl"
#include "/lib/buffers/radiance_cache.glsl"
#include "/lib/lighting/radiance_cache_sun.glsl"
#include "/lib/pbr/material.glsl"
#include "/lib/common.glsl"
#if EON_ENABLED
#define EON_RT_CUSTOM_TEXTURES
#include "/lib/lighting/eon.glsl"
#undef EON_RT_CUSTOM_TEXTURES
#endif

// ray0 builds the primary-surface cache. Continuation entries define exactly
// one of FIRST_LOBE_DIFFUSE / FIRST_LOBE_REFLECTION / FIRST_LOBE_REFRACTION.
#if !defined(PRIMARY_GBUFFER_PASS) && !defined(FIRST_LOBE_DIFFUSE) && !defined(FIRST_LOBE_REFLECTION) && !defined(FIRST_LOBE_REFRACTION)
#define FIRST_LOBE_DIFFUSE
#endif


// ---------------------------------------------------------------------------
// PSR (Primary Surface Replacement) — refraction virtual-image reprojection
// ---------------------------------------------------------------------------
// Rough paths still trace an endpoint, but use the radiance cache instead of
// screen-space diffuse reuse.
const float PSR_ROUGHNESS_THRESHOLD = 0.15;
const float PSR_PATH_ROUGHNESS_THRESHOLD = 0.8;
const int MAX_REFRACTIVE_BOUNCES = 4; // max refractive surfaces to trace through before stopping

layout(binding = 1) uniform accelerationStructureEXT acc;
layout(binding = 3) uniform sampler2D blockTex;
layout(binding = 4) uniform sampler2D blockTexNormal;
layout(binding = 5) uniform sampler2D blockTexSpecular;
layout(binding = 6) uniform sampler2D entityTextures[256];
layout(location = 6) rayPayloadEXT SurfaceRayPayload surfaceRay;

#if defined(FIRST_LOBE_DIFFUSE) || defined(FIRST_LOBE_REFLECTION) || defined(RADIANCE_CACHE_TRACE)
#define DIRT_RT_TRACE_SUN
layout(location = 7) rayPayloadEXT SunShadowPayload sunShadowRay;
#endif

#include "/lib/rt/blue_noise.glsl"

struct EntityMotionVertex {
    f16vec4 deltaAndValid;
};

layout(std430, set = 0, binding = 2, scalar) readonly buffer EntityMotionBuffer {
    EntityMotionVertex vertices[];
} entityMotionBuffer;

bool isDarkened = false;
float rtCurrentConeWidth = 0.0;
float rtCurrentConeSpread = 0.0;

#include "/lib/rt/raytrace/scene.glsl"
#include "/lib/rt/raytrace/transport.glsl"
#ifdef TERRAIN_LIGHT_BVH
#if defined(FIRST_LOBE_DIFFUSE) || defined(FIRST_LOBE_REFLECTION) || defined(RADIANCE_CACHE_TRACE)
#include "/lib/rt/vulkanite/terrain_lights.glsl"
#endif
#endif
#include "/lib/rt/raytrace/lighting.glsl"
#include "/lib/rt/raytrace/gbuffer_io.glsl"
#include "/lib/rt/raytrace/primary_pass.glsl"
#if defined(PRIMARY_DI_PASS)
#include "/lib/rt/raytrace/primary_di.glsl"
#elif !defined(RADIANCE_CACHE_TRACE) && !defined(PRIMARY_GBUFFER_PASS) && !defined(FIRST_LOBE_REFRACTION)
#include "/lib/rt/raytrace/bounces.glsl"
#include "/lib/rt/raytrace/path_trace.glsl"
#endif

#if !defined(RADIANCE_CACHE_TRACE)

#if !defined(PRIMARY_GBUFFER_PASS)
// Continuation passes only need the primary-distance word to reject sky.
// Keep this before camera-ray reconstruction, RNG setup, setSkyVars(), and
// material decoding: all of those are dead work when ray0 reported a miss.
bool clearSkyContinuation(uvec2 pixel) {
    float primaryDistance = readPrimaryDistance(pixel);
    #if defined(FIRST_LOBE_REFRACTION)
    // Skip ~90% opaque pixels before camera-ray, RNG, sky, and full G-buffer
    // work; writing only REFR_N_META cuts opaque-pixel write bandwidth by 4x.
    if (primaryDistance < -0.5
            || unpackHalf2x16(geomBuffer.data[addr(GEO_N_PRIMARY_MAT, pixel)].w).y <= 1e-4) {
        writePSRResolveInvalid(pixel);
        return true;
    }
    return false;
    #else
    if (primaryDistance >= -0.5) return false;

    // ray1/2 clear both raw packets before ray7.
    #if defined(FIRST_LOBE_DIFFUSE) && !defined(PRIMARY_DI_PASS)
    diffuseBuffer.data[addr(DIF_N_LIGHT, pixel)] = uvec4(0u);
    writeDiffuseSurfaceInvalid(pixel);
    invalidatePreparedDiffuseHistory(pixel, cam.frameId);
    #elif defined(FIRST_LOBE_REFLECTION)
    reflectBuffer.data[addr(SPEC_N_LIGHT, pixel)] = uvec4(0u);
    #endif
    return true;
    #endif
}
#endif

void main() {
    uvec2 pixel = uvec2(gl_LaunchIDEXT.xy);
    #if !defined(PRIMARY_GBUFFER_PASS)
    if (clearSkyContinuation(pixel)) return;
    #endif

    vec2 px = vec2(gl_LaunchIDEXT.xy);
    vec2 taaJitter = rtTaaJitter(cam.frameId);
    vec3 origin = cam.viewInverse[3].xyz;
    vec3 direction = rtCameraRayDirection(px + vec2(0.5) + taaJitter, vec2(gl_LaunchSizeEXT.xy),
        cam.corners[0], cam.corners[1], cam.corners[2], cam.corners[3], cam.viewInverse);
    vec2 coneResolution = max(vec2(resolution_global),
        vec2(gl_LaunchSizeEXT.xy));
    rtCurrentConeWidth = 0.0;
    rtCurrentConeSpread = rtPixelConeSpread(cam.corners[0],
        cam.corners[1], cam.corners[2], coneResolution);

    setFrame(cam.frameId);
    int currentWorldType = int(cam.world_type);
    #if END_SKYBOX == 1
    isDarkened = currentWorldType != WORLD_OVERWORLD
        && currentWorldType != WORLD_THE_NETHER;
    #else
    isDarkened = currentWorldType != WORLD_OVERWORLD
        && currentWorldType != WORLD_THE_END
        && currentWorldType != WORLD_THE_NETHER;
    #endif

    wseed = floatBitsToUint(hash12(px + fract(cam.frameId * vec2(0.6180339887498949, 0.4142135623730950))));

    #ifdef PRIMARY_DI_PASS
    // Independent draws from the two GI continuations, even at one candidate.
    wseed ^= 0x924d31b7u;
    #endif
    vec3 seed0 = vec3(randcore4(), randcore4(), randcore4());
    wseed3.x = floatBitsToUint(seed0.x);
    wseed3.y = floatBitsToUint(seed0.y);
    wseed3.z = floatBitsToUint(seed0.z);

    setSkyVars(currentWorldType);
    #if defined(PRIMARY_GBUFFER_PASS)
    TracePrimaryGBuffer(pixel, origin, direction);
    #elif defined(PRIMARY_DI_PASS)
    tracePrimaryDI(pixel, origin, direction, -skySunDirection());
    #elif defined(FIRST_LOBE_REFRACTION)
    TraceRefractionPSR(pixel, origin, direction);
    #else
    Trace(pixel, origin, direction, -skySunDirection());
    #endif

}
#endif
